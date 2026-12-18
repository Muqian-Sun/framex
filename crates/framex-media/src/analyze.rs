//! In-process native SIMD audio analysis (`analyzeAudio`):
//! - FFmpeg (`rsmpeg` + `SwrContext`) decode to mono f32 PCM
//! - Per-frame RMS / Peak / dBFS amplitude aligned 1:1 with video frames
//! - Hann-windowed real-to-complex FFT (`realfft` / `rustfft` AVX/SSE/NEON SIMD)
//! - Web Audio `AnalyserNode`-style logarithmic frequency bands + dB normalization + temporal smoothing
//! - Bello et al. (2005) Spectral Flux half-wave rectified onset/beat detection + median-IBI BPM estimation

use std::ffi::CString;

use realfft::RealFftPlanner;
use rsmpeg::avcodec::AVCodecContext;
use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::avutil::AVChannelLayout;
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use rsmpeg::swresample::SwrContext;
use serde::{Deserialize, Serialize};

use crate::probe::MediaError;

const ANALYSIS_SAMPLE_RATE: u32 = 44_100;

#[derive(Debug, Clone)]
pub struct AudioAnalysisOptions {
    pub fps: f64,
    pub fft_size: usize,
    pub num_bands: usize,
    pub min_hz: f32,
    pub max_hz: f32,
    pub min_db: f32,
    pub max_db: f32,
    pub smoothing: f32,
    pub beat_sensitivity: f32,
    pub min_beat_gap_sec: f64,
    pub start_sec: f64,
    pub duration_sec: Option<f64>,
}

impl Default for AudioAnalysisOptions {
    fn default() -> Self {
        Self {
            fps: 30.0,
            fft_size: 1024,
            num_bands: 32,
            min_hz: 40.0,
            max_hz: 16_000.0,
            min_db: -70.0,
            max_db: -6.0,
            smoothing: 0.5,
            beat_sensitivity: 1.4,
            min_beat_gap_sec: 0.18,
            start_sec: 0.0,
            duration_sec: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAnalysisReport {
    pub path: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_sec: f64,
    pub fps: f64,
    pub total_frames: usize,
    pub fft_size: usize,
    pub num_bands: usize,
    /// Per-frame RMS amplitude in `[0.0, 1.0]`.
    pub rms: Vec<f32>,
    /// Per-frame peak absolute sample amplitude in `[0.0, 1.0]`.
    pub peak: Vec<f32>,
    /// Per-frame RMS level in dBFS (`20 * log10(rms)`).
    pub db: Vec<f32>,
    /// Per-frame normalized logarithmic frequency spectrum (`bands[frame][band]` in `[0.0, 1.0]`).
    pub bands: Vec<Vec<f32>>,
    /// Per-frame normalized Spectral Flux onset strength in `[0.0, 1.0]`.
    pub onset_strength: Vec<f32>,
    /// Detected beat/onset frame indices.
    pub beats: Vec<u32>,
    /// Detected beat/onset timestamps in seconds relative to `start_sec`.
    pub beat_times_sec: Vec<f64>,
    /// Estimated tempo in BPM (median inter-beat interval) when >= 3 beats are detected.
    pub estimated_bpm: Option<f64>,
}

struct DecodedMonoPcm {
    source_sample_rate: u32,
    source_channels: u32,
    analysis_sample_rate: u32,
    samples: Vec<f32>,
}

fn decode_audio_to_f32_mono(
    path: &str,
    start_sec: f64,
    duration_sec: Option<f64>,
) -> Result<DecodedMonoPcm, MediaError> {
    let cpath = CString::new(path).map_err(|_| MediaError::Audio(format!("invalid path: {path}")))?;
    let mut ictx = AVFormatContextInput::open(&cpath)
        .map_err(|e| MediaError::Audio(format!("cannot open audio '{path}': {e}")))?;

    let (stream_idx, dec_codec) = ictx
        .find_best_stream(ffi::AVMEDIA_TYPE_AUDIO)
        .map_err(|e| MediaError::Audio(format!("no audio stream in '{path}': {e}")))?
        .ok_or_else(|| MediaError::Audio(format!("no audio stream in '{path}'")))?;

    let (time_base, codecpar) = {
        let st = &ictx.streams()[stream_idx];
        (st.time_base, st.codecpar().clone())
    };

    let source_sample_rate = codecpar.sample_rate.max(1) as u32;
    let source_channels = codecpar.ch_layout.nb_channels.max(1) as u32;

    let mut dctx = AVCodecContext::new(&dec_codec);
    dctx.apply_codecpar(&codecpar)
        .map_err(|e| MediaError::Audio(format!("apply_codecpar failed: {e}")))?;
    dctx.open(None)
        .map_err(|e| MediaError::Audio(format!("open audio decoder failed: {e}")))?;

    let skip_target_sec = start_sec.max(0.0);
    if skip_target_sec > 0.001 && time_base.num > 0 && time_base.den > 0 {
        let ts = (skip_target_sec * (time_base.den as f64) / (time_base.num as f64)).round() as i64;
        let _ = ictx.seek(stream_idx as i32, ts, ffi::AVSEEK_FLAG_BACKWARD as i32);
    }

    let out_rate = ANALYSIS_SAMPLE_RATE;
    let out_layout = AVChannelLayout::from_nb_channels(1);
    let mut swr = SwrContext::new(
        &out_layout,
        ffi::AV_SAMPLE_FMT_FLT,
        out_rate as i32,
        &dctx.ch_layout,
        dctx.sample_fmt,
        dctx.sample_rate,
    )
    .map_err(|e| MediaError::Audio(format!("SwrContext::new failed: {e}")))?;
    swr.init()
        .map_err(|e| MediaError::Audio(format!("SwrContext::init failed: {e}")))?;

    let max_samples = duration_sec
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| (d * (out_rate as f64)).ceil() as usize);

    let mut out = Vec::with_capacity(max_samples.unwrap_or(out_rate as usize * 4));
    let mut tmp: Vec<f32> = Vec::new();
    let in_rate = dctx.sample_rate.max(1) as i64;

    let mut drain_frames = |dctx: &mut AVCodecContext, out: &mut Vec<f32>| -> Result<bool, MediaError> {
        loop {
            match dctx.receive_frame() {
                Ok(frame) => {
                    let frame_sec = if frame.pts != ffi::AV_NOPTS_VALUE && time_base.den > 0 {
                        (frame.pts as f64) * (time_base.num as f64) / (time_base.den as f64)
                    } else {
                        skip_target_sec + (out.len() as f64) / (out_rate as f64)
                    };
                    let nb_in = frame.nb_samples as i64;
                    let max_out_nb = unsafe {
                        ffi::av_rescale_rnd(
                            ffi::swr_get_delay(swr.as_mut_ptr(), in_rate) + nb_in,
                            out_rate as i64,
                            in_rate,
                            ffi::AV_ROUND_UP,
                        )
                    } as usize;
                    if max_out_nb == 0 {
                        continue;
                    }
                    if tmp.len() < max_out_nb {
                        tmp.resize(max_out_nb, 0.0);
                    }
                    let converted = unsafe {
                        let mut out_ptr = tmp.as_mut_ptr() as *mut u8;
                        ffi::swr_convert(
                            swr.as_mut_ptr(),
                            &mut out_ptr,
                            max_out_nb as i32,
                            (*frame.as_ptr()).extended_data as *mut *const u8,
                            frame.nb_samples,
                        )
                    };
                    if converted <= 0 {
                        continue;
                    }
                    let conv_n = converted as usize;
                    let frame_end_sec = frame_sec + (conv_n as f64) / (out_rate as f64);
                    if frame_end_sec <= skip_target_sec {
                        continue;
                    }
                    let skip_n = if frame_sec < skip_target_sec {
                        ((skip_target_sec - frame_sec) * (out_rate as f64)).round() as usize
                    } else {
                        0
                    }
                    .min(conv_n);

                    let avail = conv_n - skip_n;
                    let take_n = match max_samples {
                        Some(limit) => avail.min(limit.saturating_sub(out.len())),
                        None => avail,
                    };
                    out.extend_from_slice(&tmp[skip_n..skip_n + take_n]);
                    if let Some(limit) = max_samples {
                        if out.len() >= limit {
                            return Ok(true);
                        }
                    }
                }
                Err(RsmpegError::DecoderDrainError) | Err(RsmpegError::DecoderFlushedError) => {
                    return Ok(false);
                }
                Err(e) => return Err(MediaError::Audio(format!("audio decode failed: {e}"))),
            }
        }
    };

    loop {
        match ictx.read_packet() {
            Ok(Some(pkt)) => {
                if pkt.stream_index as usize != stream_idx {
                    continue;
                }
                if dctx.send_packet(Some(&pkt)).is_ok() && drain_frames(&mut dctx, &mut out)? {
                    break;
                }
            }
            Ok(None) => {
                let _ = dctx.send_packet(None);
                let _ = drain_frames(&mut dctx, &mut out)?;
                break;
            }
            Err(e) => return Err(MediaError::Audio(format!("read_packet failed: {e}"))),
        }
    }

    // Flush SwrContext internal delay buffer
    let rem = unsafe { ffi::swr_get_delay(swr.as_mut_ptr(), out_rate as i64) }.max(0) as usize;
    if rem > 0 {
        if tmp.len() < rem {
            tmp.resize(rem, 0.0);
        }
        let converted = unsafe {
            let mut out_ptr = tmp.as_mut_ptr() as *mut u8;
            ffi::swr_convert(
                swr.as_mut_ptr(),
                &mut out_ptr,
                rem as i32,
                std::ptr::null_mut(),
                0,
            )
        };
        if converted > 0 {
            let conv_n = converted as usize;
            let take_n = match max_samples {
                Some(limit) => conv_n.min(limit.saturating_sub(out.len())),
                None => conv_n,
            };
            out.extend_from_slice(&tmp[..take_n]);
        }
    }

    Ok(DecodedMonoPcm {
        source_sample_rate,
        source_channels,
        analysis_sample_rate: out_rate,
        samples: out,
    })
}

fn next_power_of_two_clamped(n: usize) -> usize {
    n.clamp(128, 16_384).next_power_of_two()
}

/// Analyzes an audio (or video with audio) file into frame-aligned RMS, peak, dBFS,
/// logarithmic FFT frequency bands (`realfft` SIMD), and Spectral Flux onset/beat frames.
pub fn analyze_audio(
    path: &str,
    opts: &AudioAnalysisOptions,
) -> Result<AudioAnalysisReport, MediaError> {
    if !opts.fps.is_finite() || opts.fps <= 0.0 {
        return Err(MediaError::Audio("fps must be finite and > 0".into()));
    }
    let pcm = decode_audio_to_f32_mono(path, opts.start_sec, opts.duration_sec)?;
    let sr = pcm.analysis_sample_rate as f64;
    let duration_sec = (pcm.samples.len() as f64) / sr;
    let total_frames = ((duration_sec * opts.fps).ceil() as usize).max(1);

    let fft_size = next_power_of_two_clamped(opts.fft_size);
    let num_bands = opts.num_bands.clamp(1, 256);
    let nyquist = (sr * 0.5) as f32;
    let min_hz = opts.min_hz.clamp(20.0, nyquist * 0.5);
    let max_hz = opts.max_hz.clamp(min_hz * 1.5, nyquist);
    let min_db = opts.min_db.min(-10.0);
    let max_db = opts.max_db.max(min_db + 6.0);
    let db_span = (max_db - min_db).max(1.0);
    let smoothing = opts.smoothing.clamp(0.0, 0.95);
    let beat_sensitivity = opts.beat_sensitivity.clamp(1.05, 5.0);
    let min_beat_gap_sec = opts.min_beat_gap_sec.max(0.05);

    // Precompute standard Hann window w[n] = 0.5 * (1 - cos(2*pi*n/(N-1)))
    let mut hann = vec![0.0f32; fft_size];
    let denom = (fft_size - 1) as f64;
    let mut win_sum = 0.0f64;
    for (i, w) in hann.iter_mut().enumerate() {
        let v = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / denom).cos());
        *w = v as f32;
        win_sum += v;
    }
    // Coherent gain normalization: a unit-amplitude sine wave produces magnitude ~1.0 (0 dBFS)
    let mag_norm = (2.0 / win_sum.max(1e-9)) as f32;

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);
    let mut time_buf = r2c.make_input_vec();
    let mut spec_buf = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let n_bins = spec_buf.len(); // fft_size / 2 + 1
    let hz_per_bin = (sr as f32) / (fft_size as f32);

    // Logarithmic band boundaries [lo_bin, hi_bin] across [min_hz, max_hz]
    let ratio = max_hz / min_hz;
    let mut band_bins: Vec<(usize, usize)> = Vec::with_capacity(num_bands);
    for b in 0..num_bands {
        let f0 = min_hz * ratio.powf((b as f32) / (num_bands as f32));
        let f1 = min_hz * ratio.powf(((b + 1) as f32) / (num_bands as f32));
        let lo = ((f0 / hz_per_bin).floor() as usize).clamp(1, n_bins - 1);
        let hi = ((f1 / hz_per_bin).ceil() as usize).clamp(lo, n_bins - 1);
        band_bins.push((lo, hi));
    }

    let mut rms_out = Vec::with_capacity(total_frames);
    let mut peak_out = Vec::with_capacity(total_frames);
    let mut db_out = Vec::with_capacity(total_frames);
    let mut bands_out: Vec<Vec<f32>> = Vec::with_capacity(total_frames);
    let mut prev_bands = vec![0.0f32; num_bands];
    let mut prev_log_mag = vec![0.0f32; n_bins];
    let mut raw_flux = vec![0.0f32; total_frames];
    let mut mag_buf = vec![0.0f32; n_bins];

    let n_samples = pcm.samples.len();
    let half_fft = (fft_size / 2) as isize;

    for f in 0..total_frames {
        let s0 = (((f as f64) / opts.fps) * sr).floor() as usize;
        let s1 = ((((f + 1) as f64) / opts.fps) * sr).ceil() as usize;
        let s0 = s0.min(n_samples);
        let s1 = s1.clamp(s0, n_samples);

        let mut sum_sq = 0.0f64;
        let mut pk = 0.0f32;
        if s1 > s0 {
            for &x in &pcm.samples[s0..s1] {
                let ax = x.abs();
                if ax > pk {
                    pk = ax;
                }
                sum_sq += (x as f64) * (x as f64);
            }
            let rms = (sum_sq / ((s1 - s0) as f64)).sqrt() as f32;
            rms_out.push(rms.clamp(0.0, 1.0));
            peak_out.push(pk.clamp(0.0, 1.0));
            db_out.push(20.0 * rms.max(1e-6).log10());
        } else {
            rms_out.push(0.0);
            peak_out.push(0.0);
            db_out.push(-120.0);
        }

        // Center Hann-windowed FFT frame on the midpoint of video frame `f`
        let center = ((((f as f64) + 0.5) / opts.fps) * sr).round() as isize;
        let start = center - half_fft;
        for i in 0..fft_size {
            let idx = start + (i as isize);
            let sample = if idx >= 0 && (idx as usize) < n_samples {
                pcm.samples[idx as usize]
            } else {
                0.0
            };
            time_buf[i] = sample * hann[i];
        }

        r2c.process_with_scratch(&mut time_buf, &mut spec_buf, &mut scratch)
            .map_err(|e| MediaError::Audio(format!("realfft failed: {e}")))?;

        let mut flux = 0.0f32;
        for k in 0..n_bins {
            let c = spec_buf[k];
            let m = c.re.hypot(c.im) * mag_norm;
            mag_buf[k] = m;
            if k >= 1 {
                // Log-compressed spectral flux (Bello et al. 2005 / librosa standard)
                let lm = (1.0 + 10.0 * m).ln();
                if f > 0 {
                    let diff = lm - prev_log_mag[k];
                    if diff > 0.0 {
                        flux += diff;
                    }
                }
                prev_log_mag[k] = lm;
            }
        }
        raw_flux[f] = flux;

        let mut frame_bands = Vec::with_capacity(num_bands);
        for (bi, &(lo, hi)) in band_bins.iter().enumerate() {
            let mut e_sum = 0.0f32;
            let count = (hi - lo + 1) as f32;
            for &m in &mag_buf[lo..=hi] {
                e_sum += m * m;
            }
            let band_rms = (e_sum / count).sqrt();
            let band_db = 20.0 * band_rms.max(1e-7).log10();
            let norm = ((band_db - min_db) / db_span).clamp(0.0, 1.0);
            let smoothed = if f == 0 {
                norm
            } else {
                prev_bands[bi] * smoothing + norm * (1.0 - smoothing)
            };
            prev_bands[bi] = smoothed;
            frame_bands.push(smoothed);
        }
        bands_out.push(frame_bands);
    }

    // Normalize Spectral Flux & pick onset/beat peaks with adaptive local-mean threshold
    let max_flux = raw_flux.iter().copied().fold(0.0f32, f32::max);
    let onset_strength: Vec<f32> = if max_flux > 1e-6 {
        raw_flux.iter().map(|&v| (v / max_flux).clamp(0.0, 1.0)).collect()
    } else {
        vec![0.0; total_frames]
    };

    let mut beats: Vec<u32> = Vec::new();
    let mut beat_times_sec: Vec<f64> = Vec::new();
    if max_flux > 0.05 && total_frames >= 3 {
        let half_win = ((0.25 * opts.fps).round() as usize).max(2);
        let floor_gate = max_flux * 0.12;
        let mut last_beat_sec = -1e9_f64;

        for f in 1..(total_frames - 1) {
            let v = raw_flux[f];
            if v < floor_gate || v < raw_flux[f - 1] || v <= raw_flux[f + 1] {
                continue;
            }
            let w0 = f.saturating_sub(half_win);
            let w1 = (f + half_win + 1).min(total_frames);
            let mean = raw_flux[w0..w1].iter().sum::<f32>() / ((w1 - w0) as f32);
            if v > mean * beat_sensitivity {
                let t_sec = (f as f64) / opts.fps;
                if t_sec - last_beat_sec >= min_beat_gap_sec {
                    beats.push(f as u32);
                    beat_times_sec.push(t_sec);
                    last_beat_sec = t_sec;
                }
            }
        }
    }

    let estimated_bpm = if beat_times_sec.len() >= 3 {
        let mut ibis: Vec<f64> = beat_times_sec
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| d > 0.15 && d < 2.0)
            .collect();
        if ibis.is_empty() {
            None
        } else {
            ibis.sort_by(|a, b| a.total_cmp(b));
            let median_ibi = ibis[ibis.len() / 2];
            let mut bpm = 60.0 / median_ibi;
            while bpm < 50.0 {
                bpm *= 2.0;
            }
            while bpm > 220.0 {
                bpm *= 0.5;
            }
            Some((bpm * 10.0).round() / 10.0)
        }
    } else {
        None
    };

    Ok(AudioAnalysisReport {
        path: path.to_string(),
        sample_rate: pcm.source_sample_rate,
        channels: pcm.source_channels,
        duration_sec,
        fps: opts.fps,
        total_frames,
        fft_size,
        num_bands,
        rms: rms_out,
        peak: peak_out,
        db: db_out,
        bands: bands_out,
        onset_strength,
        beats,
        beat_times_sec,
        estimated_bpm,
    })
}
