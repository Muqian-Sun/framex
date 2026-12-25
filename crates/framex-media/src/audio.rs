//! In-process multi-track audio decoding, 48 kHz stereo resampling/mixing, and AAC/Opus/PCM stream encoding via rsmpeg.

use std::ffi::CString;

use biquad::{Biquad, Coefficients, DirectForm1, Hertz, Type};
use framex_ir::{eval_number_at, AudioTrack, VideoCodec};
use rsmpeg::avcodec::{AVCodec, AVCodecContext};
use rsmpeg::avformat::{AVFormatContextInput, AVFormatContextOutput};
use rsmpeg::avutil::{AVChannelLayout, AVFrame, AVRational};
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use rsmpeg::swresample::SwrContext;

use crate::probe::MediaError;

/// Pre-mixed continuous stereo PCM buffer (interleaved f32 L,R,L,R... at `sample_rate`).
#[derive(Debug, Clone)]
pub struct MixedAudio {
    pub sample_rate: u32,
    pub total_samples: usize,
    /// Interleaved stereo samples (`length == total_samples * 2`).
    pub interleaved_f32: Vec<f32>,
}

impl MixedAudio {
    /// Encodes the mixed stereo f32 buffer as a standard 16-bit PCM RIFF/WAVE payload for browser preview playback.
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        let channels: u16 = 2;
        let bits_per_sample: u16 = 16;
        let n_i16 = self.interleaved_f32.len();
        let data_bytes = (n_i16 * 2) as u32;
        let byte_rate = self.sample_rate * (channels as u32) * ((bits_per_sample / 8) as u32);
        let block_align = channels * (bits_per_sample / 8);

        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in &self.interleaved_f32 {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Decodes and mixes all active AudioTracks for `[start_frame, start_frame + frame_count)` into stereo PCM.
pub fn mix_audio_tracks(
    tracks: &[AudioTrack],
    fps: f64,
    start_frame: u32,
    frame_count: u32,
    sample_rate: u32,
) -> Result<Option<MixedAudio>, MediaError> {
    if tracks.is_empty() {
        return Ok(None);
    }
    let slice_start_sec = (start_frame as f64) / fps;
    let slice_dur_sec = (frame_count as f64) / fps;
    let total_samples = ((slice_dur_sec * (sample_rate as f64)).round() as usize).max(1);
    let mut mix = vec![0.0f32; total_samples * 2];
    let mut any_audio = false;

    for track in tracks {
        let track_start_sec = (track.start_frame as f64) / fps;
        let rel_start_sec = track_start_sec - slice_start_sec;
        if rel_start_sec >= slice_dur_sec {
            continue;
        }
        let seek_extra = if rel_start_sec < 0.0 { -rel_start_sec } else { 0.0 };
        let rate = if track.playback_rate > 0.0 && track.playback_rate.is_finite() {
            track.playback_rate
        } else {
            1.0
        };
        let src_start_sec = track.trim_start_sec + seek_extra * rate;
        let dst_offset_samples = if rel_start_sec > 0.0 {
            (rel_start_sec * (sample_rate as f64)).round() as usize
        } else {
            0
        };
        if dst_offset_samples >= total_samples {
            continue;
        }
        let max_dur_sec = match track.duration_sec {
            Some(d) => {
                let rem = d - seek_extra;
                if rem <= 0.0 {
                    continue;
                }
                rem.min(slice_dur_sec - rel_start_sec.max(0.0))
            }
            None => slice_dur_sec - rel_start_sec.max(0.0),
        };
        let max_samples = (max_dur_sec * (sample_rate as f64)).round() as usize;
        if max_samples == 0 {
            continue;
        }

        let decoded = if track.loop_audio && seek_extra > 0.0 {
            // Compute phase modulo source cycle duration so late timeline slices (e.g. t=3600s)
            // seek/wrap directly without pre-allocating gigabytes of timeline-length PCM.
            let cycle_src_len = probe_audio_duration_sec(&track.path)
                .map(|d| (d - track.trim_start_sec).max(0.0));
            let phase_samples = (seek_extra * (sample_rate as f64)).round() as usize;

            let mut wrapped_tiled = None;
            if let Some(avail_src) = cycle_src_len {
                let cycle_dur_out = avail_src / rate;
                if cycle_dur_out > 0.001 {
                    let wrapped_out = seek_extra % cycle_dur_out;
                    let tail_src = track.trim_start_sec + wrapped_out * rate;
                    let mut acc = decode_track_to_f32_stereo(
                        &track.path,
                        tail_src,
                        max_samples,
                        sample_rate,
                        rate,
                    )?;
                    if acc.len() / 2 < max_samples {
                        let need = max_samples - acc.len() / 2;
                        let cyc = decode_track_to_f32_stereo(
                            &track.path,
                            track.trim_start_sec,
                            need,
                            sample_rate,
                            rate,
                        )?;
                        if !cyc.is_empty() {
                            while acc.len() / 2 < max_samples {
                                let take = (max_samples * 2 - acc.len()).min(cyc.len());
                                acc.extend_from_slice(&cyc[..take]);
                            }
                        }
                    }
                    wrapped_tiled = Some(acc);
                }
            }

            if let Some(buf) = wrapped_tiled {
                buf
            } else {
                // Unknown container duration fallback: decode one source pass bounded (no phase_samples pre-alloc).
                let max_single_pass = (sample_rate as usize).saturating_mul(600).max(max_samples);
                let raw = decode_track_to_f32_stereo(
                    &track.path,
                    track.trim_start_sec,
                    max_single_pass,
                    sample_rate,
                    rate,
                )?;
                let cycle_frames = raw.len() / 2;
                if cycle_frames == 0 {
                    Vec::new()
                } else {
                    let mut tiled = Vec::with_capacity(max_samples.min(sample_rate as usize * 30) * 2);
                    let mut pos = phase_samples % cycle_frames;
                    while tiled.len() / 2 < max_samples {
                        let take_frames = (cycle_frames - pos).min(max_samples - tiled.len() / 2);
                        tiled.extend_from_slice(&raw[pos * 2..(pos + take_frames) * 2]);
                        pos = 0;
                    }
                    tiled
                }
            }
        } else {
            let mut raw = decode_track_to_f32_stereo(
                &track.path,
                src_start_sec,
                max_samples,
                sample_rate,
                rate,
            )?;
            if track.loop_audio && !raw.is_empty() && raw.len() / 2 < max_samples {
                let single_len = raw.len();
                let target_len = max_samples * 2;
                raw.reserve(target_len.saturating_sub(single_len));
                while raw.len() < target_len {
                    let take = (target_len - raw.len()).min(single_len);
                    raw.extend_from_within(0..take);
                }
            }
            raw
        };
        if decoded.is_empty() {
            continue;
        }
        any_audio = true;

        let n_frames = (decoded.len() / 2).min(total_samples - dst_offset_samples);
        let fade_in_n = (track.fade_in_sec * (sample_rate as f64)).round() as usize;
        let fade_out_n = (track.fade_out_sec * (sample_rate as f64)).round() as usize;
        let phase_samples_global = (seek_extra * (sample_rate as f64)).round() as usize;
        let full_track_frames = track
            .duration_sec
            .map(|d| (d * (sample_rate as f64)).round() as usize)
            .unwrap_or_else(|| phase_samples_global.saturating_add(n_frames));

        let sr_f = sample_rate as f32;
        let max_cutoff = (sr_f * 0.45).max(100.0);
        let q = (track.filter_q as f32).clamp(0.1, 20.0);
        let init_frame = seek_extra * fps;

        let make_filter_pair = |ty: Type<f32>, hz_opt: &Option<framex_ir::AnimatedNumber>| -> Option<(DirectForm1<f32>, DirectForm1<f32>, f32)> {
            let spec = hz_opt.as_ref()?;
            let f0 = (eval_number_at(spec, init_frame, fps) as f32).clamp(20.0, max_cutoff);
            let coeffs = Coefficients::<f32>::from_params(
                ty,
                Hertz::from_hz(sr_f).ok()?,
                Hertz::from_hz(f0).ok()?,
                q,
            )
            .ok()?;
            Some((DirectForm1::<f32>::new(coeffs), DirectForm1::<f32>::new(coeffs), f0))
        };

        let mut lp_pair = make_filter_pair(Type::LowPass, &track.lowpass_hz);
        let mut hp_pair = make_filter_pair(Type::HighPass, &track.highpass_hz);

        // Process in 64-sample blocks (~1.33 ms @ 48 kHz) with per-sample linear ramping of
        // volume/pan and smooth DirectForm1 biquad coefficient retuning to prevent zipper noise.
        const BLOCK: usize = 64;
        let mut blk = 0usize;
        while blk < n_frames {
            let blk_end = (blk + BLOCK).min(n_frames);
            let blk_len = blk_end - blk;
            let f0 = (seek_extra + (blk as f64) / (sample_rate as f64)) * fps;
            let f1 = (seek_extra + (blk_end as f64) / (sample_rate as f64)) * fps;
            let f_mid = 0.5 * (f0 + f1);

            let vol0 = eval_number_at(&track.volume, f0, fps).max(0.0) as f32;
            let vol1 = eval_number_at(&track.volume, f1, fps).max(0.0) as f32;
            let pan0 = eval_number_at(&track.pan, f0, fps).clamp(-1.0, 1.0) as f32;
            let pan1 = eval_number_at(&track.pan, f1, fps).clamp(-1.0, 1.0) as f32;

            if let (Some(spec), Some((fl, fr, last_hz))) = (&track.lowpass_hz, &mut lp_pair) {
                let hz = (eval_number_at(spec, f_mid, fps) as f32).clamp(20.0, max_cutoff);
                if (hz - *last_hz).abs() > 0.5 {
                    if let (Ok(fs_h), Ok(f0_h)) = (Hertz::from_hz(sr_f), Hertz::from_hz(hz)) {
                        if let Ok(c) = Coefficients::<f32>::from_params(Type::LowPass, fs_h, f0_h, q) {
                            fl.update_coefficients(c);
                            fr.update_coefficients(c);
                            *last_hz = hz;
                        }
                    }
                }
            }
            if let (Some(spec), Some((fl, fr, last_hz))) = (&track.highpass_hz, &mut hp_pair) {
                let hz = (eval_number_at(spec, f_mid, fps) as f32).clamp(20.0, max_cutoff);
                if (hz - *last_hz).abs() > 0.5 {
                    if let (Ok(fs_h), Ok(f0_h)) = (Hertz::from_hz(sr_f), Hertz::from_hz(hz)) {
                        if let Ok(c) = Coefficients::<f32>::from_params(Type::HighPass, fs_h, f0_h, q) {
                            fl.update_coefficients(c);
                            fr.update_coefficients(c);
                            *last_hz = hz;
                        }
                    }
                }
            }

            let inv_len = 1.0 / (blk_len as f32);
            let pan_static = (pan1 - pan0).abs() <= 1e-6;
            let pan_center = pan_static && pan0.abs() <= 1e-5;
            let (static_gl, static_gr) = if pan_static && !pan_center {
                let x = if pan0 <= 0.0 {
                    (pan0 + 1.0) * std::f32::consts::FRAC_PI_2
                } else {
                    pan0 * std::f32::consts::FRAC_PI_2
                };
                (x.cos(), x.sin())
            } else {
                (1.0, 1.0)
            };
            let has_fade = (fade_in_n > 0 && blk < fade_in_n)
                || (fade_out_n > 0 && blk_end + fade_out_n >= n_frames);

            if lp_pair.is_none() && hp_pair.is_none() && pan_center && !has_fade {
                let dv = (vol1 - vol0) * inv_len;
                for k in 0..blk_len {
                    let i = blk + k;
                    let g = vol0 + dv * (k as f32);
                    let s = i * 2;
                    let d = (dst_offset_samples + i) * 2;
                    mix[d] += decoded[s] * g;
                    mix[d + 1] += decoded[s + 1] * g;
                }
            } else {
                for k in 0..blk_len {
                    let i = blk + k;
                    let t = (k as f32) * inv_len;
                    let mut l = decoded[i * 2];
                    let mut r = decoded[i * 2 + 1];

                    if let Some((fl, fr, _)) = &mut lp_pair {
                        l = fl.run(l);
                        r = fr.run(r);
                    }
                    if let Some((fl, fr, _)) = &mut hp_pair {
                        l = fl.run(l);
                        r = fr.run(r);
                    }

                    // Exact W3C Web Audio StereoPannerNode stereo panning law
                    let (pl, pr) = if pan_center {
                        (l, r)
                    } else if pan_static {
                        if pan0 <= 0.0 {
                            (l + r * static_gl, r * static_gr)
                        } else {
                            (l * static_gl, r + l * static_gr)
                        }
                    } else {
                        let pan = pan0 + (pan1 - pan0) * t;
                        if pan.abs() <= 1e-5 {
                            (l, r)
                        } else if pan <= 0.0 {
                            let x = (pan + 1.0) * std::f32::consts::FRAC_PI_2;
                            (l + r * x.cos(), r * x.sin())
                        } else {
                            let x = pan * std::f32::consts::FRAC_PI_2;
                            (l * x.cos(), r + l * x.sin())
                        }
                    };

                    let mut g = vol0 + (vol1 - vol0) * t;
                    let track_i = phase_samples_global + i;
                    if fade_in_n > 0 && track_i < fade_in_n {
                        g *= (track_i as f32) / (fade_in_n as f32);
                    }
                    if fade_out_n > 0 && track_i.saturating_add(fade_out_n) >= full_track_frames {
                        let rem = full_track_frames.saturating_sub(track_i);
                        g *= ((rem as f32) / (fade_out_n as f32)).clamp(0.0, 1.0);
                    }

                    let d = (dst_offset_samples + i) * 2;
                    mix[d] += pl * g;
                    mix[d + 1] += pr * g;
                }
            }
            blk = blk_end;
        }
    }

    if !any_audio {
        return Ok(None);
    }

    soft_limit_stereo_in_place(&mut mix);

    Ok(Some(MixedAudio {
        sample_rate,
        total_samples,
        interleaved_f32: mix,
    }))
}

/// Smooth `-1 dBFS` soft-knee peak limiter preventing harsh digital clipping above `0 dBFS`
/// while staying bit-exact (`|x| <= T`) below the knee threshold.
pub(crate) fn soft_limit_stereo_in_place(samples: &mut [f32]) {
    const THRESHOLD: f32 = 0.89125; // -1.0 dBFS
    const HEADROOM: f32 = 1.0 - THRESHOLD;
    for s in samples {
        let a = s.abs();
        if a > THRESHOLD {
            let compressed = THRESHOLD + HEADROOM * ((a - THRESHOLD) / HEADROOM).tanh();
            *s = s.signum() * compressed.min(1.0);
        }
    }
}

fn probe_audio_duration_sec(path: &str) -> Option<f64> {
    let cpath = CString::new(path).ok()?;
    let ictx = AVFormatContextInput::open(&cpath).ok()?;
    let (stream_idx, _) = ictx.find_best_stream(ffi::AVMEDIA_TYPE_AUDIO).ok()??;
    let st = &ictx.streams()[stream_idx];
    if st.duration != ffi::AV_NOPTS_VALUE && st.duration > 0 && st.time_base.den > 0 {
        Some((st.duration as f64) * (st.time_base.num as f64) / (st.time_base.den as f64))
    } else if ictx.duration != ffi::AV_NOPTS_VALUE && ictx.duration > 0 {
        Some((ictx.duration as f64) / (ffi::AV_TIME_BASE as f64))
    } else {
        None
    }
}

fn decode_track_to_f32_stereo(
    path: &str,
    start_sec: f64,
    max_samples: usize,
    out_rate: u32,
    playback_rate: f64,
) -> Result<Vec<f32>, MediaError> {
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

    let mut dctx = AVCodecContext::new(&dec_codec);
    dctx.apply_codecpar(&codecpar)
        .map_err(|e| MediaError::Audio(format!("apply_codecpar failed: {e}")))?;
    dctx.open(None)
        .map_err(|e| MediaError::Audio(format!("open audio decoder failed: {e}")))?;

    if start_sec > 0.001 && time_base.num > 0 && time_base.den > 0 {
        let ts = (start_sec * (time_base.den as f64) / (time_base.num as f64)).round() as i64;
        let _ = ictx.seek(stream_idx as i32, ts, ffi::AVSEEK_FLAG_BACKWARD as i32);
    }

    let eff_in_rate = ((dctx.sample_rate as f64) * playback_rate).round().max(1000.0) as i32;
    let out_layout = AVChannelLayout::from_nb_channels(2);
    let mut swr = SwrContext::new(
        &out_layout,
        ffi::AV_SAMPLE_FMT_FLT,
        out_rate as i32,
        &dctx.ch_layout,
        dctx.sample_fmt,
        eff_in_rate,
    )
    .map_err(|e| MediaError::Audio(format!("SwrContext::new failed: {e}")))?;
    swr.init()
        .map_err(|e| MediaError::Audio(format!("SwrContext::init failed: {e}")))?;

    // Cap upfront allocation so corrupted/large upper bounds never trigger an OOM reservation
    let prealloc_frames = max_samples.min((out_rate as usize).saturating_mul(30));
    let mut out = Vec::with_capacity(prealloc_frames.saturating_mul(2));
    let mut tmp: Vec<f32> = Vec::new();
    let skip_target_sec = start_sec;

    let mut drain_frames = |dctx: &mut AVCodecContext, out: &mut Vec<f32>| -> Result<bool, MediaError> {
        loop {
            match dctx.receive_frame() {
                Ok(frame) => {
                    let frame_sec = if frame.pts != ffi::AV_NOPTS_VALUE && time_base.den > 0 {
                        (frame.pts as f64) * (time_base.num as f64) / (time_base.den as f64)
                    } else {
                        skip_target_sec
                    };
                    let nb_in = frame.nb_samples as i64;
                    let max_out_nb = unsafe {
                        ffi::av_rescale_rnd(
                            ffi::swr_get_delay(swr.as_mut_ptr(), eff_in_rate as i64) + nb_in,
                            out_rate as i64,
                            eff_in_rate as i64,
                            ffi::AV_ROUND_UP,
                        )
                    } as usize;
                    if max_out_nb == 0 {
                        continue;
                    }
                    if tmp.len() < max_out_nb * 2 {
                        tmp.resize(max_out_nb * 2, 0.0);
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
                    // Trim samples earlier than exact `start_sec` after keyframe seek
                    let frame_end_sec = frame_sec + ((conv_n as f64) / (out_rate as f64)) * playback_rate;
                    if frame_end_sec <= skip_target_sec {
                        continue;
                    }
                    let skip_n = if frame_sec < skip_target_sec {
                        (((skip_target_sec - frame_sec) / playback_rate) * (out_rate as f64)).round() as usize
                    } else {
                        0
                    }
                    .min(conv_n);

                    let take_n = (conv_n - skip_n).min(max_samples.saturating_sub(out.len() / 2));
                    out.extend_from_slice(&tmp[skip_n * 2..(skip_n + take_n) * 2]);
                    if out.len() / 2 >= max_samples {
                        return Ok(true);
                    }
                }
                Err(RsmpegError::DecoderDrainError) | Err(RsmpegError::DecoderFlushedError) => {
                    return Ok(false);
                }
                Err(e) => return Err(MediaError::Audio(format!("audio receive_frame: {e}"))),
            }
        }
    };

    while let Some(pkt) = ictx
        .read_packet()
        .map_err(|e| MediaError::Audio(format!("read_packet: {e}")))?
    {
        if pkt.stream_index as usize != stream_idx {
            continue;
        }
        dctx.send_packet(Some(&pkt))
            .map_err(|e| MediaError::Audio(format!("send_packet: {e}")))?;
        if drain_frames(&mut dctx, &mut out)? {
            break;
        }
    }
    let _ = dctx.send_packet(None);
    let _ = drain_frames(&mut dctx, &mut out)?;

    // Flush SwrContext internal delay buffer so final track samples are preserved cleanly
    if out.len() / 2 < max_samples {
        let rem = unsafe { ffi::swr_get_delay(swr.as_mut_ptr(), out_rate as i64) }.max(0) as usize;
        let max_out_nb = rem.min(max_samples.saturating_sub(out.len() / 2));
        if max_out_nb > 0 {
            if tmp.len() < max_out_nb * 2 {
                tmp.resize(max_out_nb * 2, 0.0);
            }
            let flushed = unsafe {
                let mut out_ptr = tmp.as_mut_ptr() as *mut u8;
                ffi::swr_convert(
                    swr.as_mut_ptr(),
                    &mut out_ptr,
                    max_out_nb as i32,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if flushed > 0 {
                let take_n = (flushed as usize).min(max_samples.saturating_sub(out.len() / 2));
                out.extend_from_slice(&tmp[..take_n * 2]);
            }
        }
    }

    Ok(out)
}

pub struct AudioStreamWriter {
    pub stream_index: usize,
    pub codec_ctx: AVCodecContext,
    sample_fmt: ffi::AVSampleFormat,
    frame_size: usize,
    sample_rate: u32,
}

impl AudioStreamWriter {
    /// Returns true if the target video container/codec supports muxing audio streams.
    pub fn supports_audio(video_codec: VideoCodec) -> bool {
        !matches!(video_codec, VideoCodec::Gif | VideoCodec::Webp)
    }

    pub fn add_to_output(
        octx: &mut AVFormatContextOutput,
        video_codec: VideoCodec,
        sample_rate: u32,
        bitrate: u64,
    ) -> Result<Self, MediaError> {
        let (enc_name, target_fmt, eff_rate) = match video_codec {
            VideoCodec::Vp9 => ("libopus", ffi::AV_SAMPLE_FMT_FLT, 48000),
            VideoCodec::Prores4444 => ("pcm_s16le", ffi::AV_SAMPLE_FMT_S16, sample_rate),
            VideoCodec::H264 | VideoCodec::H265 => ("aac", ffi::AV_SAMPLE_FMT_FLTP, sample_rate),
            VideoCodec::Gif | VideoCodec::Webp => {
                return Err(MediaError::Audio(
                    "GIF and WebP containers do not support audio streams".into(),
                ));
            }
        };
        let cname = CString::new(enc_name).unwrap();
        let codec = AVCodec::find_encoder_by_name(&cname)
            .ok_or_else(|| MediaError::CodecUnavailable(enc_name.into()))?;

        let mut ctx = AVCodecContext::new(&codec);
        ctx.set_sample_rate(eff_rate as i32);
        let layout = AVChannelLayout::from_nb_channels(2);
        ctx.set_ch_layout(layout.into_inner());
        ctx.set_sample_fmt(target_fmt);
        ctx.set_time_base(AVRational { num: 1, den: eff_rate as i32 });
        if enc_name != "pcm_s16le" {
            ctx.set_bit_rate(bitrate as i64);
        }
        if (octx.oformat().flags & ffi::AVFMT_GLOBALHEADER as i32) != 0 {
            ctx.set_flags(ctx.flags | ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32);
        }
        ctx.open(None)
            .map_err(|e| MediaError::Audio(format!("open audio encoder '{enc_name}' failed: {e}")))?;

        let frame_size = if ctx.frame_size > 0 {
            ctx.frame_size as usize
        } else {
            1024
        };

        let mut st = octx.new_stream();
        st.set_codecpar(ctx.extract_codecpar());
        st.set_time_base(ctx.time_base);
        let stream_index = st.index as usize;

        Ok(Self {
            stream_index,
            codec_ctx: ctx,
            sample_fmt: target_fmt,
            frame_size,
            sample_rate: eff_rate,
        })
    }

    /// Returns the actual encoder sample rate required by the audio stream for `video_codec`.
    pub fn effective_sample_rate(video_codec: VideoCodec, requested: Option<u32>) -> u32 {
        match video_codec {
            VideoCodec::Vp9 | VideoCodec::Gif | VideoCodec::Webp => 48000,
            VideoCodec::Prores4444 | VideoCodec::H264 | VideoCodec::H265 => requested.unwrap_or(48000),
        }
    }

    /// Encodes and writes the entire pre-mixed stereo PCM buffer to the output container,
    /// reusing a single `AVFrame` across chunks to avoid per-frame allocations.
    pub fn write_all(
        &mut self,
        octx: &mut AVFormatContextOutput,
        audio: &MixedAudio,
    ) -> Result<(), MediaError> {
        let total = audio.total_samples;
        let mut cursor = 0usize;
        let mut pts: i64 = 0;

        let mut frame = AVFrame::new();
        let mut allocated_samples = 0usize;

        while cursor < total {
            let chunk = (total - cursor).min(self.frame_size);
            if chunk != allocated_samples || !frame.is_writable().unwrap_or(false) {
                unsafe {
                    ffi::av_frame_unref(frame.as_mut_ptr());
                }
                frame.set_nb_samples(chunk as i32);
                frame.set_format(self.sample_fmt);
                frame.set_sample_rate(self.sample_rate as i32);
                let layout = AVChannelLayout::from_nb_channels(2);
                frame.set_ch_layout(layout.into_inner());
                frame
                    .alloc_buffer()
                    .map_err(|e| MediaError::Audio(format!("audio frame alloc_buffer: {e}")))?;
                allocated_samples = chunk;
            }
            frame.set_pts(pts);

            unsafe {
                let f = frame.as_mut_ptr();
                if self.sample_fmt == ffi::AV_SAMPLE_FMT_FLTP {
                    let ch0 = std::slice::from_raw_parts_mut((*f).data[0] as *mut f32, chunk);
                    let ch1 = std::slice::from_raw_parts_mut((*f).data[1] as *mut f32, chunk);
                    for i in 0..chunk {
                        ch0[i] = audio.interleaved_f32[(cursor + i) * 2];
                        ch1[i] = audio.interleaved_f32[(cursor + i) * 2 + 1];
                    }
                } else if self.sample_fmt == ffi::AV_SAMPLE_FMT_FLT {
                    let dst = std::slice::from_raw_parts_mut((*f).data[0] as *mut f32, chunk * 2);
                    dst.copy_from_slice(&audio.interleaved_f32[cursor * 2..(cursor + chunk) * 2]);
                } else if self.sample_fmt == ffi::AV_SAMPLE_FMT_S16 {
                    let dst = std::slice::from_raw_parts_mut((*f).data[0] as *mut i16, chunk * 2);
                    for i in 0..chunk * 2 {
                        dst[i] = (audio.interleaved_f32[cursor * 2 + i] * 32767.0)
                            .round()
                            .clamp(-32768.0, 32767.0) as i16;
                    }
                }
            }

            self.codec_ctx
                .send_frame(Some(&frame))
                .map_err(|e| MediaError::Audio(format!("audio send_frame: {e}")))?;
            self.drain_packets(octx)?;

            cursor += chunk;
            pts += chunk as i64;
        }

        self.codec_ctx
            .send_frame(None)
            .map_err(|e| MediaError::Audio(format!("audio flush: {e}")))?;
        self.drain_packets(octx)?;
        Ok(())
    }

    fn drain_packets(&mut self, octx: &mut AVFormatContextOutput) -> Result<(), MediaError> {
        let enc_tb = self.codec_ctx.time_base;
        let st_tb = octx.streams()[self.stream_index].time_base;
        loop {
            match self.codec_ctx.receive_packet() {
                Ok(mut pkt) => {
                    pkt.set_stream_index(self.stream_index as i32);
                    pkt.rescale_ts(enc_tb, st_tb);
                    octx.interleaved_write_frame(&mut pkt)
                        .map_err(|e| MediaError::Audio(format!("interleaved_write_frame audio: {e}")))?;
                }
                Err(RsmpegError::EncoderDrainError) | Err(RsmpegError::EncoderFlushedError) => break,
                Err(e) => return Err(MediaError::Audio(format!("audio receive_packet: {e}"))),
            }
        }
        Ok(())
    }
}
