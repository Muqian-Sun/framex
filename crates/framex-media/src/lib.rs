//! framex-media: In-process FFmpeg 8 (rsmpeg) video/audio encoding, decoding, SIMD YUV conversion,
//! transparent WebM VP9 & ProRes 4444 alpha output, and lossless packet concatenation.

pub mod analyze;
pub mod audio;
pub mod concat;
pub mod convert;
pub mod decoder;
pub mod encoder;
pub mod inspect;
pub mod probe;

pub use analyze::{analyze_audio, AudioAnalysisOptions, AudioAnalysisReport};
pub use audio::{mix_audio_tracks, AudioStreamWriter, MixedAudio};
pub use concat::concat_and_mux;
pub use convert::{
    convert_rgba_to_packed_yuv, pack_yuv420_planes, packed_yuv_buffer_size, DirectYuvFormat,
    DirectYuvFrame,
};
pub use decoder::{DecodedRgbaFrame, VideoDecoderPool};
pub use encoder::{EncodedOutputInfo, VideoStreamEncoder};
pub use inspect::{inspect_media_ffmpeg, AudioStreamInfo, MediaInfo, VideoStreamInfo};
pub use probe::{has_encoder, probe_media_capabilities, resolve_encoder, HostMediaCapabilities, MediaError, ResolvedEncoder};

/// Silences verbose FFmpeg C library info logs (keeps errors only) so SDK IPC streams stay clean.
pub fn init_ffmpeg_logging() {
    unsafe {
        rsmpeg::ffi::av_log_set_level(rsmpeg::ffi::AV_LOG_ERROR as i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use framex_ir::*;
    use std::ffi::CString;
    use std::fs;
    use std::process::Command;
    use tempfile::tempdir;

    fn ffprobe_summary(path: &std::path::Path) -> String {
        let out = Command::new("ffprobe")
            .args([
                "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,pix_fmt,width,height,nb_frames,sample_rate:stream_tags=alpha_mode",
                "-of", "compact",
                path.to_str().unwrap(),
            ])
            .output()
            .expect("ffprobe must exist");
        assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn write_sine_wav(path: &std::path::Path, duration_sec: f64, sr: u32) {
        write_freq_wav(path, duration_sec, sr, 440.0, 12000.0);
    }

    fn write_freq_wav(path: &std::path::Path, duration_sec: f64, sr: u32, freq_hz: f64, amp: f64) {
        let n = (duration_sec * sr as f64).round() as usize;
        let data_bytes = (n * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&(sr * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let s = ((2.0 * std::f64::consts::PI * freq_hz * (i as f64) / (sr as f64)).sin() * amp) as i16;
            buf.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(path, buf).unwrap();
    }

    fn solid_rgba(w: u32, h: u32, r: u8, g: u8, b: u8, a: u8) -> Vec<u8> {
        let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = a;
        }
        buf
    }

    #[test]
    fn in_process_h264_audio_decode_alpha_and_lossless_concat_all_work() {
        let caps = probe_media_capabilities();
        assert!(caps.available_video_encoders.iter().any(|e| e == "libx264"));
        assert!(caps.available_video_encoders.iter().any(|e| e == "libvpx-vp9"));
        assert!(caps.available_video_encoders.iter().any(|e| e == "prores_ks"));

        let dir = tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        write_sine_wav(&wav, 1.0, 44100);

        let mixed = mix_audio_tracks(
            &[AudioTrack {
                path: wav.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(0.8),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: std::f64::consts::FRAC_1_SQRT_2,
                trim_start_sec: 0.0,
                duration_sec: None,
                fade_in_sec: 0.05,
                fade_out_sec: 0.05,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            30.0,
            0,
            30,
            48000,
        )
        .unwrap()
        .expect("expected mixed audio");
        assert_eq!(mixed.total_samples, 48000);

        // 1. Encode H.264 MP4 + mixed AAC audio + frameKey repeat_last_frame
        let mp4 = dir.path().join("h264.mp4");
        let spec = OutputSpec {
            output_path: mp4.to_string_lossy().into(),
            codec: VideoCodec::H264,
            encoder: EncoderPreference::Auto,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: Some(2_000_000),
            crf: None,
            gop: Some(15),
            preset: Some("ultrafast".into()),
            audio_bitrate: Some(128_000),
            audio_sample_rate: Some(48000),
        };
        let mut enc = VideoStreamEncoder::open(&spec, 320, 180, 30.0, 0, true, true, false).unwrap();
        for f in 0..20 {
            let frame = solid_rgba(320, 180, (f * 10) as u8, 80, 200, 255);
            enc.encode_rgba(f, &frame, 320, 180, false).unwrap();
        }
        for f in 20..30 {
            enc.repeat_last_frame(f).unwrap();
        }
        let info = enc.finish(Some(&mixed)).unwrap();
        assert!(info.bytes > 2000);
        let probe = ffprobe_summary(&mp4);
        assert!(probe.contains("codec_name=h264"), "probe={probe}");
        assert!(probe.contains("codec_name=aac"), "probe={probe}");
        assert!(probe.contains("sample_rate=48000"), "probe={probe}");

        // 2. Decode that H.264 MP4 back via VideoDecoderPool (1b)
        let mut pool = VideoDecoderPool::new(&[VideoAsset {
            id: "clip".into(),
            path: mp4.to_string_lossy().into(),
        }]);
        let df0 = pool.fetch_frame("clip", 0.0, VideoOverflow::Hold).unwrap().unwrap();
        let df15 = pool.fetch_frame("clip", 0.5, VideoOverflow::Hold).unwrap().unwrap();
        assert_eq!((df0.width, df0.height), (320, 180));
        // Frame 15 (r ~ 150) must be noticeably brighter in red than frame 0 (r ~ 0)
        assert!(df15.rgba[0] > df0.rgba[0] + 60, "r0={} r15={}", df0.rgba[0], df15.rgba[0]);

        // 3. Encode transparent WebM VP9 (yuva420p)
        let webm = dir.path().join("alpha.webm");
        let webm_spec = OutputSpec {
            output_path: webm.to_string_lossy().into(),
            codec: VideoCodec::Vp9,
            encoder: EncoderPreference::Software,
            alpha: true,
            width: None,
            height: None,
            crop: None,
            bitrate: Some(1_000_000),
            crf: None,
            gop: Some(15),
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut wenc = VideoStreamEncoder::open(&webm_spec, 160, 90, 30.0, 2, false, false, false).unwrap();
        let half_alpha = solid_rgba(160, 90, 255, 0, 128, 128);
        for f in 0..8 {
            wenc.encode_rgba(f, &half_alpha, 160, 90, true).unwrap();
        }
        wenc.finish(None).unwrap();
        let wp = ffprobe_summary(&webm);
        assert!(
            wp.contains("codec_name=vp9") && wp.to_ascii_lowercase().contains("alpha_mode=1"),
            "webm probe={wp}"
        );
        // Verify WebM VP9 genuinely preserved semi-transparency AND premultiplied RGB (r <= a) for Skia
        let mut wpool = VideoDecoderPool::new(&[VideoAsset {
            id: "w".into(),
            path: webm.to_string_lossy().into(),
        }]);
        let wf = wpool.fetch_frame("w", 0.0, VideoOverflow::Hold).unwrap().unwrap();
        assert!(
            wf.rgba[3] > 90 && wf.rgba[3] < 170,
            "expected preserved VP9 alpha near 128, got {}",
            wf.rgba[3]
        );
        assert!(
            wf.rgba[0] <= wf.rgba[3].saturating_add(4),
            "decoded alpha video must be premultiplied for Skia (r={}, a={})",
            wf.rgba[0],
            wf.rgba[3]
        );

        // 4. Encode transparent ProRes 4444 (.mov, yuva444p10le/12le)
        let mov = dir.path().join("alpha.mov");
        let mov_spec = OutputSpec {
            output_path: mov.to_string_lossy().into(),
            codec: VideoCodec::Prores4444,
            encoder: EncoderPreference::Software,
            alpha: true,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: None,
            gop: Some(15),
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut menc = VideoStreamEncoder::open(&mov_spec, 160, 90, 30.0, 2, false, false, false).unwrap();
        for f in 0..6 {
            menc.encode_rgba(f, &half_alpha, 160, 90, true).unwrap();
        }
        menc.finish(None).unwrap();
        let mp = ffprobe_summary(&mov);
        assert!(mp.contains("codec_name=prores") && mp.contains("yuva444p"), "mov probe={mp}");
        let mut mpool = VideoDecoderPool::new(&[VideoAsset {
            id: "m".into(),
            path: mov.to_string_lossy().into(),
        }]);
        let mf = mpool.fetch_frame("m", 0.0, VideoOverflow::Hold).unwrap().unwrap();
        assert!(
            mf.rgba[3] > 100 && mf.rgba[3] < 160,
            "expected preserved ProRes 4444 alpha near 128, got {}",
            mf.rgba[3]
        );
        assert!(
            mf.rgba[0] <= mf.rgba[3].saturating_add(4),
            "decoded ProRes alpha video must be premultiplied for Skia (r={}, a={})",
            mf.rgba[0],
            mf.rgba[3]
        );

        // 5. Lossless 2-chunk concat + continuous audio mux
        let c0 = dir.path().join("c0.mp4");
        let c1 = dir.path().join("c1.mp4");
        let merged = dir.path().join("merged.mp4");
        for (idx, cp) in [(&c0), (&c1)].iter().enumerate() {
            let cs = OutputSpec {
                output_path: cp.to_string_lossy().into(),
                codec: VideoCodec::H264,
                encoder: EncoderPreference::Software,
                alpha: false,
                width: None,
                height: None,
                crop: None,
                bitrate: Some(2_000_000),
                crf: None,
                gop: Some(15),
                preset: Some("ultrafast".into()),
                audio_bitrate: None,
                audio_sample_rate: None,
            };
            let mut ce = VideoStreamEncoder::open(&cs, 320, 180, 30.0, 2, false, false, true).unwrap();
            let frame = solid_rgba(320, 180, if idx == 0 { 40 } else { 220 }, 100, 150, 255);
            for f in 0..15 {
                ce.encode_rgba(f, &frame, 320, 180, false).unwrap();
            }
            ce.finish(None).unwrap();
        }
        let merged_bytes = concat_and_mux(&[c0, c1], &merged, &spec, Some(&mixed), 30.0, &[15, 15]).unwrap();
        assert!(merged_bytes > 2000);
        let mgp = ffprobe_summary(&merged);
        assert!(mgp.contains("nb_frames=30") && mgp.contains("codec_name=aac"), "merged probe={mgp}");
    }

    #[test]
    fn direct_prebuilt_yuv_and_hardware_decode_preserve_pixel_fidelity() {
        let dir = tempdir().unwrap();
        let w = 320u32;
        let h = 180u32;

        // 1. Test BOTH DirectYuvFormat::Yuv420p (Software libx264) and Auto (NV12 on HW / YUV420P on SW)
        for (tag, pref) in [("sw_yuv420p", EncoderPreference::Software), ("auto_hw", EncoderPreference::Auto)] {
            let out_mp4 = dir.path().join(format!("direct_{tag}.mp4"));
            let spec = OutputSpec {
                output_path: out_mp4.to_string_lossy().into(),
                codec: VideoCodec::H264,
                encoder: pref,
                alpha: false,
                width: None,
                height: None,
                crop: None,
                bitrate: Some(3_000_000),
                crf: None,
                gop: Some(15),
                preset: Some("ultrafast".into()),
                audio_bitrate: None,
                audio_sample_rate: None,
            };
            let mut enc = VideoStreamEncoder::open(&spec, w, h, 30.0, 2, false, false, false).unwrap();
            let direct_fmt = enc
                .direct_yuv_format(w, h)
                .expect("1:1 non-alpha H.264 encoder must accept direct packed YUV");
            let mut yuv_buf = vec![0u8; packed_yuv_buffer_size(w, h)];

            // Frame 0..5: strong vivid orange-red (220, 90, 40); Frame 5..10: vivid sky-blue (40, 170, 230)
            let orange = solid_rgba(w, h, 220, 90, 40, 255);
            let blue = solid_rgba(w, h, 40, 170, 230, 255);
            for f in 0..10 {
                let src = if f < 5 { &orange } else { &blue };
                convert_rgba_to_packed_yuv(src, w, h, direct_fmt, &mut yuv_buf).unwrap();
                enc.encode_prebuilt_yuv(f, &yuv_buf).unwrap();
            }
            let info = enc.finish(None).unwrap();
            assert!(info.bytes > 1000, "{tag} encoded bytes too small");

            // Decode with hardware acceleration enabled (Auto) AND with software decode forced
            let asset = vec![VideoAsset {
                id: "clip".into(),
                path: out_mp4.to_string_lossy().into(),
            }];
            let mut hw_pool = VideoDecoderPool::new(&asset);
            let mut sw_pool = VideoDecoderPool::new_with_hw(&asset, false);

            let hw_f0 = hw_pool.fetch_frame("clip", 0.0, VideoOverflow::Hold).unwrap().unwrap();
            let hw_f7 = hw_pool.fetch_frame("clip", 7.0 / 30.0, VideoOverflow::Hold).unwrap().unwrap();
            let sw_f0 = sw_pool.fetch_frame("clip", 0.0, VideoOverflow::Hold).unwrap().unwrap();
            let sw_f7 = sw_pool.fetch_frame("clip", 7.0 / 30.0, VideoOverflow::Hold).unwrap().unwrap();

            // Software pool must report no hardware decoder
            assert_eq!(sw_pool.active_hw_decoder("clip"), None);

            // On hosts with usable VideoToolbox (macOS) or CUDA (Linux GPU), hardware decode must activate!
            let caps = probe_media_capabilities();
            if caps.available_hardware_decoders.iter().any(|d| d == "videotoolbox") {
                assert_eq!(
                    hw_pool.active_hw_decoder("clip"),
                    Some("videotoolbox"),
                    "macOS VideoToolbox hardware decode must activate for H.264"
                );
            } else if cfg!(target_os = "linux")
                && caps.available_hardware_decoders.iter().any(|d| d == "cuda")
            {
                assert_eq!(
                    hw_pool.active_hw_decoder("clip"),
                    Some("cuda"),
                    "Linux CUDA NVDEC hardware decode must activate for H.264"
                );
            }

            // Check center pixel color fidelity against expected RGB (catches swapped U/V or broken Y plane!)
            let center = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
            for (label, f0, f7) in [("hw", &hw_f0, &hw_f7), ("sw", &sw_f0, &sw_f7)] {
                let (r0, g0, b0, a0) = (f0.rgba[center], f0.rgba[center + 1], f0.rgba[center + 2], f0.rgba[center + 3]);
                let (r7, g7, b7, a7) = (f7.rgba[center], f7.rgba[center + 1], f7.rgba[center + 2], f7.rgba[center + 3]);
                assert!(
                    r0 > 180 && g0 > 55 && g0 < 130 && b0 < 85 && a0 == 255,
                    "{tag}/{label} f0 orange mismatch: rgba=({r0},{g0},{b0},{a0})"
                );
                assert!(
                    r7 < 85 && g7 > 130 && g7 < 210 && b7 > 190 && a7 == 255,
                    "{tag}/{label} f7 blue mismatch: rgba=({r7},{g7},{b7},{a7})"
                );
            }

            // Hardware and software decoded frames must agree closely on RGB channels
            for ch in 0..3 {
                let d0 = hw_f0.rgba[center + ch].abs_diff(sw_f0.rgba[center + ch]);
                let d7 = hw_f7.rgba[center + ch].abs_diff(sw_f7.rgba[center + ch]);
                assert!(d0 <= 12 && d7 <= 12, "{tag} hw vs sw drift ch={ch}: d0={d0} d7={d7}");
            }
        }

        // 2. Verify zero-copy DirectYuvFrame + repeat_last_frame + zero-mmap VideoDecoderPool buffer reuse!
        let zc_mp4 = dir.path().join("zero_copy_avframe.mp4");
        let zc_spec = OutputSpec {
            output_path: zc_mp4.to_string_lossy().into(),
            codec: VideoCodec::H264,
            encoder: EncoderPreference::Auto,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: Some(3_000_000),
            crf: None,
            gop: Some(15),
            preset: Some("ultrafast".into()),
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut zc_enc = VideoStreamEncoder::open(&zc_spec, w, h, 30.0, 2, false, false, false).unwrap();
        let zc_fmt = zc_enc.direct_yuv_format(w, h).unwrap();
        let mut ring = [
            DirectYuvFrame::new(w, h, zc_fmt).unwrap(),
            DirectYuvFrame::new(w, h, zc_fmt).unwrap(),
            DirectYuvFrame::new(w, h, zc_fmt).unwrap(),
            DirectYuvFrame::new(w, h, zc_fmt).unwrap(),
        ];
        let green = solid_rgba(w, h, 40, 210, 90, 255);
        let purple = solid_rgba(w, h, 180, 60, 210, 255);
        for f in 0..16 {
            let slot = &mut ring[f % 4];
            let src = if f < 8 { &green } else { &purple };
            slot.fill_from_rgba(src, w, h).unwrap();
            zc_enc.encode_direct_frame(f as i64, slot).unwrap();
        }
        // Repeat last frame (purple) for 4 frames via retained atomic AVBufferRef
        for f in 16..20 {
            zc_enc.repeat_last_frame(f).unwrap();
        }
        let zc_info = zc_enc.finish(None).unwrap();
        assert!(zc_info.bytes > 1000);

        // Sequentially decode all 20 frames (dropping each returned frame before fetching next)
        // and assert VideoDecoderPool reuses <= 3 buffers instead of allocating 20 fresh buffers!
        let zc_assets = vec![VideoAsset {
            id: "zc".into(),
            path: zc_mp4.to_string_lossy().into(),
        }];
        let mut pool = VideoDecoderPool::new(&zc_assets);
        let center = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
        for f in 0..20 {
            let df = pool
                .fetch_frame("zc", (f as f64) / 30.0, VideoOverflow::Hold)
                .unwrap()
                .unwrap();
            if f == 2 {
                assert!(
                    df.rgba[center + 1] > 170 && df.rgba[center] < 90,
                    "expected green at frame 2, got ({},{},{})",
                    df.rgba[center],
                    df.rgba[center + 1],
                    df.rgba[center + 2]
                );
            }
            if f == 19 {
                assert!(
                    df.rgba[center] > 140 && df.rgba[center + 2] > 170 && df.rgba[center + 1] < 100,
                    "expected repeated purple at frame 19, got ({},{},{})",
                    df.rgba[center],
                    df.rgba[center + 1],
                    df.rgba[center + 2]
                );
            }
            drop(df);
        }
        let allocs = pool.buffer_alloc_count("zc");
        assert!(
            allocs >= 1 && allocs <= 3,
            "expected VideoDecoderPool to reuse buffers (<= 3 allocs across 20 frames), got {allocs}"
        );
    }

    #[test]
    fn p1_9_audio_envelope_stereo_pan_and_biquad_filters() {
        let dir = tempdir().unwrap();
        let wav_low = dir.path().join("tone_150hz.wav");
        let wav_high = dir.path().join("tone_4000hz.wav");
        write_freq_wav(&wav_low, 1.0, 48000, 150.0, 14000.0);
        write_freq_wav(&wav_high, 1.0, 48000, 4000.0, 14000.0);

        let rms_channel = |buf: &[f32], start: usize, end: usize, ch: usize| -> f64 {
            let mut sum = 0.0f64;
            let n = end - start;
            for i in start..end {
                let s = buf[i * 2 + ch] as f64;
                sum += s * s;
            }
            (sum / (n.max(1) as f64)).sqrt()
        };

        // 1. Dynamic volume envelope (ducking from 1.0 -> 0.1)
        let ducked = mix_audio_tracks(
            &[AudioTrack {
                path: wav_low.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::Interpolate {
                    input_range: vec![0.0, 10.0, 20.0, 30.0],
                    output_range: vec![1.0, 1.0, 0.1, 0.1],
                    easing: Easing::Linear,
                    extrapolate_left: Extrapolation::Clamp,
                    extrapolate_right: Extrapolation::Clamp,
                },
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: std::f64::consts::FRAC_1_SQRT_2,
                trim_start_sec: 0.0,
                duration_sec: None,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            30.0,
            0,
            30,
            48000,
        )
        .unwrap()
        .unwrap();
        let rms_early = rms_channel(&ducked.interleaved_f32, 2000, 14000, 0);
        let rms_late = rms_channel(&ducked.interleaved_f32, 34000, 46000, 0);
        assert!(
            rms_early > 0.18 && rms_late < rms_early * 0.15,
            "volume envelope must duck late segment: early={rms_early:.4}, late={rms_late:.4}"
        );

        // 2. Animated stereo pan: hard left (-1.0) in first third -> hard right (+1.0) in last third
        let panned = mix_audio_tracks(
            &[AudioTrack {
                path: wav_low.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(0.5),
                pan: AnimatedNumber::Interpolate {
                    input_range: vec![0.0, 9.0, 21.0, 30.0],
                    output_range: vec![-1.0, -1.0, 1.0, 1.0],
                    easing: Easing::Linear,
                    extrapolate_left: Extrapolation::Clamp,
                    extrapolate_right: Extrapolation::Clamp,
                },
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: std::f64::consts::FRAC_1_SQRT_2,
                trim_start_sec: 0.0,
                duration_sec: None,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            30.0,
            0,
            30,
            48000,
        )
        .unwrap()
        .unwrap();
        let early_l = rms_channel(&panned.interleaved_f32, 2000, 12000, 0);
        let early_r = rms_channel(&panned.interleaved_f32, 2000, 12000, 1);
        let late_l = rms_channel(&panned.interleaved_f32, 36000, 46000, 0);
        let late_r = rms_channel(&panned.interleaved_f32, 36000, 46000, 1);
        assert!(
            early_l > 0.15 && early_r < 0.005,
            "hard-left pan must isolate L channel: L={early_l:.4}, R={early_r:.4}"
        );
        assert!(
            late_r > 0.15 && late_l < 0.005,
            "hard-right pan must isolate R channel: L={late_l:.4}, R={late_r:.4}"
        );

        // 3. Lowpass filter @ 400 Hz: passes 150 Hz, strongly attenuates 4000 Hz (> 25 dB)
        let make_track = |p: &std::path::Path, lp: Option<f64>, hp: Option<f64>| AudioTrack {
            path: p.to_string_lossy().into(),
            start_frame: 0,
            volume: AnimatedNumber::constant(1.0),
            pan: AnimatedNumber::constant(0.0),
            lowpass_hz: lp.map(AnimatedNumber::constant),
            highpass_hz: hp.map(AnimatedNumber::constant),
            filter_q: std::f64::consts::FRAC_1_SQRT_2,
            trim_start_sec: 0.0,
            duration_sec: None,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            playback_rate: 1.0,
            loop_audio: false,
        };

        let raw_low = mix_audio_tracks(&[make_track(&wav_low, None, None)], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();
        let raw_high = mix_audio_tracks(&[make_track(&wav_high, None, None)], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();
        let lp_low = mix_audio_tracks(&[make_track(&wav_low, Some(400.0), None)], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();
        let lp_high = mix_audio_tracks(&[make_track(&wav_high, Some(400.0), None)], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();

        let r_raw_low = rms_channel(&raw_low.interleaved_f32, 4800, 44000, 0);
        let r_raw_high = rms_channel(&raw_high.interleaved_f32, 4800, 44000, 0);
        let r_lp_low = rms_channel(&lp_low.interleaved_f32, 4800, 44000, 0);
        let r_lp_high = rms_channel(&lp_high.interleaved_f32, 4800, 44000, 0);
        assert!(
            r_lp_low > r_raw_low * 0.85,
            "400Hz LPF must pass 150Hz sine: raw={r_raw_low:.4}, lp={r_lp_low:.4}"
        );
        assert!(
            r_lp_high < r_raw_high * 0.05,
            "400Hz LPF must attenuate 4kHz sine (>25 dB): raw={r_raw_high:.4}, lp={r_lp_high:.4}"
        );

        // 4. Highpass filter @ 2000 Hz: passes 4000 Hz, strongly attenuates 150 Hz (> 25 dB)
        let hp_low = mix_audio_tracks(&[make_track(&wav_low, None, Some(2000.0))], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();
        let hp_high = mix_audio_tracks(&[make_track(&wav_high, None, Some(2000.0))], 30.0, 0, 30, 48000)
            .unwrap()
            .unwrap();
        let r_hp_low = rms_channel(&hp_low.interleaved_f32, 4800, 44000, 0);
        let r_hp_high = rms_channel(&hp_high.interleaved_f32, 4800, 44000, 0);
        assert!(
            r_hp_high > r_raw_high * 0.80,
            "2kHz HPF must pass 4kHz sine: raw={r_raw_high:.4}, hp={r_hp_high:.4}"
        );
        assert!(
            r_hp_low < r_raw_low * 0.05,
            "2kHz HPF must attenuate 150Hz sine (>25 dB): raw={r_raw_low:.4}, hp={r_hp_low:.4}"
        );
    }

    #[test]
    fn m2_gif_and_webp_export_opaque_alpha_odd_dims_and_dedup() {
        let caps = probe_media_capabilities();
        assert!(caps.available_video_encoders.iter().any(|e| e == "gif"));
        assert!(caps.available_video_encoders.iter().any(|e| e == "webp"));

        let dir = tempdir().unwrap();

        // Build 2 distinct frames with odd dimensions (95x63) and transparent corner + opaque center:
        // Frame A: opaque red center (x in 20..75, y in 15..48), transparent outer border
        // Frame B: opaque green center, transparent outer border
        let make_sticker = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let (w, h) = (95usize, 63usize);
            let mut buf = vec![0u8; w * h * 4];
            for y in 15..48 {
                for x in 20..75 {
                    let i = (y * w + x) * 4;
                    buf[i] = r;
                    buf[i + 1] = g;
                    buf[i + 2] = b;
                    buf[i + 3] = 255;
                }
            }
            buf
        };
        let frame_red = make_sticker(240, 20, 20);
        let frame_green = make_sticker(20, 235, 20);

        // 1. Transparent odd-dim GIF with repeat_last_frame dedup!
        let gif_path = dir.path().join("sticker.gif");
        let gif_spec = OutputSpec {
            output_path: gif_path.to_string_lossy().into(),
            codec: VideoCodec::Gif,
            encoder: EncoderPreference::Auto,
            alpha: true,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: Some(10),
            gop: None,
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut genc = VideoStreamEncoder::open(&gif_spec, 95, 63, 10.0, 0, false, true, false).unwrap();
        assert_eq!(genc.encoder_name(), "gif");
        assert!(genc.direct_yuv_format(95, 63).is_none());
        genc.encode_rgba(0, &frame_red, 95, 63, false).unwrap();
        genc.repeat_last_frame(1).unwrap(); // dedup merges delay into frame 0!
        genc.encode_rgba(2, &frame_green, 95, 63, false).unwrap();
        let ginfo = genc.finish(None).unwrap();
        assert_eq!((ginfo.width, ginfo.height, ginfo.alpha), (95, 63, true));
        assert!(ginfo.bytes > 100);

        // Verify GIF magic bytes, exact 2 merged frames, doubled delay on frame 0, and transparent corner!
        let gif_bytes = fs::read(&gif_path).unwrap();
        assert!(gif_bytes.starts_with(b"GIF89a"), "expected GIF89a header");
        let mut dec_opts = gif::DecodeOptions::new();
        dec_opts.set_color_output(gif::ColorOutput::RGBA);
        let mut gdec = dec_opts.read_info(std::io::Cursor::new(&gif_bytes)).unwrap();
        assert_eq!((gdec.width(), gdec.height()), (95, 63));
        let gf0 = gdec.read_next_frame().unwrap().unwrap().clone();
        let gf1 = gdec.read_next_frame().unwrap().unwrap().clone();
        assert!(gdec.read_next_frame().unwrap().is_none(), "dedup should keep exactly 2 GIF frames");
        assert_eq!(gf0.delay, 20, "repeat_last_frame must merge 10cs+10cs=20cs delay");
        assert_eq!(gf1.delay, 10);
        // Corner (0, 0) must be transparent (alpha == 0); center (47, 31) must be opaque red / green!
        let mid = (31 * 95 + 47) * 4;
        assert_eq!(gf0.buffer[3], 0, "GIF alpha corner must be transparent");
        assert!(gf0.buffer[mid] > 200 && gf0.buffer[mid + 3] == 255, "GIF f0 center must be red");
        assert_eq!(gf1.buffer[3], 0, "GIF f1 alpha corner must be transparent");
        assert!(gf1.buffer[mid + 1] > 200 && gf1.buffer[mid + 3] == 255, "GIF f1 center must be green");

        // 2. Transparent & opaque odd-dim animated WebP via pure-Rust `webp-lossy` (lossless + lossy + repeat_last_frame dedup)
        for (tag, alpha, crf) in [("alpha_lossless", true, Some(0)), ("opaque_lossy", false, Some(15))] {
            let webp_path = dir.path().join(format!("anim_{tag}.webp"));
            let webp_spec = OutputSpec {
                output_path: webp_path.to_string_lossy().into(),
                codec: VideoCodec::Webp,
                encoder: EncoderPreference::Auto,
                alpha,
                width: None,
                height: None,
                crop: None,
                bitrate: None,
                crf,
                gop: None,
                preset: None,
                audio_bitrate: None,
                audio_sample_rate: None,
            };
            let mut wenc = VideoStreamEncoder::open(&webp_spec, 95, 63, 10.0, 2, false, true, false).unwrap();
            assert_eq!(wenc.encoder_name(), "webp");
            wenc.encode_rgba(0, &frame_red, 95, 63, false).unwrap();
            wenc.repeat_last_frame(1).unwrap(); // merges 100ms + 100ms = 200ms into frame 0!
            wenc.encode_rgba(2, &frame_green, 95, 63, false).unwrap();
            let winfo = wenc.finish(None).unwrap();
            assert_eq!((winfo.width, winfo.height, winfo.alpha), (95, 63, alpha));
            assert!(winfo.bytes > 100, "{tag} webp bytes={}", winfo.bytes);
            let webp_bytes = fs::read(&webp_path).unwrap();
            assert!(
                webp_bytes.len() > 24 && &webp_bytes[0..4] == b"RIFF" && &webp_bytes[8..12] == b"WEBP",
                "expected valid RIFF....WEBP header for {tag}"
            );
            // Parse RIFF chunks to assert ANIM + exact 2 ANMF chunks with merged durations [200ms, 100ms]
            let mut pos = 12usize;
            let mut saw_anim = false;
            let mut anmf_durations = Vec::new();
            while pos + 8 <= webp_bytes.len() {
                let tag4 = &webp_bytes[pos..pos + 4];
                let clen = u32::from_le_bytes(webp_bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if tag4 == b"ANIM" {
                    saw_anim = true;
                } else if tag4 == b"ANMF" && pos + 8 + 15 <= webp_bytes.len() {
                    let p = &webp_bytes[pos + 8..];
                    let dur_ms = u32::from_le_bytes([p[12], p[13], p[14], 0]);
                    anmf_durations.push(dur_ms);
                }
                pos += 8 + clen + (clen & 1);
            }
            assert!(saw_anim, "animated WebP must contain ANIM chunk for {tag}");
            assert_eq!(
                anmf_durations,
                vec![200, 100],
                "repeat_last_frame must extend WebP ANMF frame 0 duration to 200ms for {tag}"
            );
        }
    }

    #[test]
    fn m3_inspect_media_and_analyze_audio_fft_rms_and_beats() {
        let dir = tempdir().unwrap();

        // 1. Inspect MP4 (H.264 + AAC) and transparent WebM (VP9 alpha) and WAV (audio-only)
        let wav_440 = dir.path().join("sine440.wav");
        let wav_4000 = dir.path().join("sine4000.wav");
        let wav_beats = dir.path().join("beats120.wav");
        let wav_silent = dir.path().join("silent.wav");
        write_freq_wav(&wav_440, 1.0, 44_100, 440.0, 16000.0);
        write_freq_wav(&wav_4000, 1.0, 44_100, 4000.0, 16000.0);
        write_freq_wav(&wav_silent, 1.0, 44_100, 440.0, 0.0);

        // Synthesize a clean 120 BPM click track (3.0s, sharp 20ms bursts at 0.5s, 1.0s, 1.5s, 2.0s, 2.5s)
        {
            let sr = 44_100u32;
            let total = (3 * sr) as usize;
            let data_bytes = (total * 2) as u32;
            let mut buf = Vec::with_capacity(44 + data_bytes as usize);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&(sr * 2).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&data_bytes.to_le_bytes());
            let burst_len = (0.025 * sr as f64) as usize;
            let hit_starts: Vec<usize> = [0.5, 1.0, 1.5, 2.0, 2.5]
                .iter()
                .map(|t| (t * sr as f64) as usize)
                .collect();
            for i in 0..total {
                let mut sample = 0.0f64;
                for &hs in &hit_starts {
                    if i >= hs && i < hs + burst_len {
                        let env = 1.0 - ((i - hs) as f64) / (burst_len as f64);
                        // Broadband percussive click (180Hz + 1200Hz + 3600Hz)
                        let t = (i as f64) / (sr as f64);
                        let s = (2.0 * std::f64::consts::PI * 180.0 * t).sin()
                            + 0.7 * (2.0 * std::f64::consts::PI * 1200.0 * t).sin()
                            + 0.5 * (2.0 * std::f64::consts::PI * 3600.0 * t).sin();
                        sample = s * env * 12000.0;
                    }
                }
                buf.extend_from_slice(&(sample.clamp(-32767.0, 32767.0) as i16).to_le_bytes());
            }
            fs::write(&wav_beats, buf).unwrap();
        }

        // Encode tiny alpha WebM & H.264 MP4 with audio to inspect
        let mp4_path = dir.path().join("inspect.mp4");
        let webm_path = dir.path().join("inspect_alpha.webm");
        let frame_rgba = vec![120u8; 64 * 48 * 4];
        let mixed = mix_audio_tracks(
            &[AudioTrack {
                path: wav_440.to_string_lossy().into(),
                start_frame: 0,
                trim_start_sec: 0.0,
                duration_sec: Some(0.5),
                volume: AnimatedNumber::constant(0.8),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            30.0,
            0,
            15,
            48_000,
        )
        .unwrap()
        .unwrap();
        let wav_bytes = mixed.to_wav_bytes();
        assert!(wav_bytes.starts_with(b"RIFF") && &wav_bytes[8..12] == b"WAVE");
        assert!(wav_bytes.len() > 44);

        let mp4_spec = OutputSpec {
            output_path: mp4_path.to_string_lossy().into(),
            codec: VideoCodec::H264,
            encoder: EncoderPreference::Software,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: Some(28),
            gop: None,
            preset: Some("ultrafast".into()),
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut enc = VideoStreamEncoder::open(&mp4_spec, 64, 48, 30.0, 2, true, true, false).unwrap();
        for f in 0..15 {
            enc.encode_rgba(f, &frame_rgba, 64, 48, false).unwrap();
        }
        enc.finish(Some(&mixed)).unwrap();

        let webm_spec = OutputSpec {
            output_path: webm_path.to_string_lossy().into(),
            codec: VideoCodec::Vp9,
            encoder: EncoderPreference::Software,
            alpha: true,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: Some(32),
            gop: None,
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut wenc = VideoStreamEncoder::open(&webm_spec, 64, 48, 30.0, 2, false, false, false).unwrap();
        for f in 0..6 {
            wenc.encode_rgba(f, &frame_rgba, 64, 48, false).unwrap();
        }
        wenc.finish(None).unwrap();

        let mp4_info = inspect_media_ffmpeg(mp4_path.to_str().unwrap()).unwrap();
        assert_eq!(mp4_info.media_type, "video");
        let mv = mp4_info.video.as_ref().unwrap();
        assert_eq!((mv.width, mv.height, mv.has_alpha), (64, 48, false));
        assert!((mv.fps - 30.0).abs() < 0.5, "unexpected fps {}", mv.fps);
        let ma = mp4_info.audio.as_ref().unwrap();
        assert_eq!((ma.sample_rate, ma.channels), (48_000, 2));

        let webm_info = inspect_media_ffmpeg(webm_path.to_str().unwrap()).unwrap();
        assert_eq!(webm_info.media_type, "video");
        assert!(webm_info.video.as_ref().unwrap().has_alpha, "VP9 alpha_mode=1 must report has_alpha=true");

        let wav_info = inspect_media_ffmpeg(wav_440.to_str().unwrap()).unwrap();
        assert_eq!(wav_info.media_type, "audio");
        assert!(wav_info.video.is_none());
        assert_eq!(wav_info.audio.as_ref().unwrap().sample_rate, 44_100);
        assert!(inspect_media_ffmpeg("/nonexistent/file_xyz_m3.mp4").is_err());

        // 2. Analyze 440 Hz vs 4000 Hz sine waves with realfft
        let opts = AudioAnalysisOptions {
            fps: 30.0,
            fft_size: 1024,
            num_bands: 16,
            smoothing: 0.0,
            ..AudioAnalysisOptions::default()
        };
        let rep440 = analyze_audio(wav_440.to_str().unwrap(), &opts).unwrap();
        let rep4000 = analyze_audio(wav_4000.to_str().unwrap(), &opts).unwrap();
        assert_eq!(rep440.total_frames, 30);
        assert_eq!(rep440.bands.len(), 30);
        assert_eq!(rep440.bands[15].len(), 16);
        // 16000/32768 * 0.7071 ≈ 0.345 RMS
        assert!((rep440.rms[15] - 0.345).abs() < 0.05, "unexpected 440Hz RMS: {}", rep440.rms[15]);
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        };
        let bin440 = argmax(&rep440.bands[15]);
        let bin4000 = argmax(&rep4000.bands[15]);
        assert!(
            bin440 < bin4000 && bin440 <= 7 && bin4000 >= 10,
            "440Hz peak band ({bin440}) must be strictly below 4000Hz peak band ({bin4000})"
        );

        // 3. Beat / onset detection on 120 BPM click track + zero false beats on silence
        let beat_rep = analyze_audio(wav_beats.to_str().unwrap(), &opts).unwrap();
        assert!(
            beat_rep.beats.len() >= 4 && beat_rep.beats.len() <= 6,
            "expected ~5 beats on 120 BPM track, got {:?}",
            beat_rep.beats
        );
        // First beat at 0.5s = frame 15 (±2 frames)
        assert!(
            beat_rep.beats.iter().any(|&f| (f as i32 - 15).abs() <= 2),
            "expected beat near frame 15, got {:?}",
            beat_rep.beats
        );
        let bpm = beat_rep.estimated_bpm.expect("must estimate BPM on 120 BPM click track");
        assert!((bpm - 120.0).abs() <= 8.0, "expected ~120 BPM, got {bpm}");

        let sil_rep = analyze_audio(wav_silent.to_str().unwrap(), &opts).unwrap();
        assert!(sil_rep.rms.iter().all(|&r| r < 1e-4));
        assert!(sil_rep.beats.is_empty(), "silence must produce zero beats, got {:?}", sil_rep.beats);
    }

    #[test]
    fn m4_alpha_normalization_mixed_opaque_composite_sliced_loop_audio_and_no_vaapi() {
        // 1. Verify normalize_rgba_alpha handles all 4 straight/premul x alpha/opaque states accurately
        let mut buf_st_to_alpha = vec![100u8, 160, 200, 128];
        encoder::normalize_rgba_alpha(&mut buf_st_to_alpha, true, true);
        assert_eq!(buf_st_to_alpha, vec![100, 160, 200, 128], "straight->alpha must not double-unpremultiply");

        let mut buf_pm_to_alpha = vec![50u8, 80, 100, 128];
        encoder::normalize_rgba_alpha(&mut buf_pm_to_alpha, true, false);
        assert!((98..=102).contains(&buf_pm_to_alpha[0]) && (158..=162).contains(&buf_pm_to_alpha[1]));

        let mut buf_st_to_opaque = vec![200u8, 200, 200, 64];
        encoder::normalize_rgba_alpha(&mut buf_st_to_opaque, false, true);
        assert!(
            (48..=52).contains(&buf_st_to_opaque[0]) && buf_st_to_opaque[3] == 255,
            "straight->opaque must composite over black (~50), got {buf_st_to_opaque:?}"
        );

        // 2. Verify straight semi-transparent input encoded into opaque H.264 & opaque GIF composites over black (~50, not ~200)
        let dir = tempdir().unwrap();
        let straight_dim = solid_rgba(64, 48, 200, 200, 200, 64);
        let mp4_path = dir.path().join("mixed_opaque.mp4");
        let mp4_spec = OutputSpec {
            output_path: mp4_path.to_string_lossy().into(),
            codec: VideoCodec::H264,
            encoder: EncoderPreference::Software,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: Some(12),
            gop: None,
            preset: Some("ultrafast".into()),
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut mp4_enc = VideoStreamEncoder::open(&mp4_spec, 64, 48, 30.0, 2, false, false, false).unwrap();
        mp4_enc.encode_rgba(0, &straight_dim, 64, 48, true).unwrap();
        mp4_enc.finish(None).unwrap();
        let mut pool = VideoDecoderPool::new(&[VideoAsset {
            id: "o".into(),
            path: mp4_path.to_string_lossy().into(),
        }]);
        let df = pool.fetch_frame("o", 0.0, VideoOverflow::Hold).unwrap().unwrap();
        assert!(df.rgba[0] < 90, "opaque H.264 from straight alpha=64 must composite near 50, got {}", df.rgba[0]);

        let gif_path = dir.path().join("mixed_opaque.gif");
        let gif_spec = OutputSpec {
            output_path: gif_path.to_string_lossy().into(),
            codec: VideoCodec::Gif,
            encoder: EncoderPreference::Auto,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: None,
            gop: None,
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut g_enc = VideoStreamEncoder::open(&gif_spec, 64, 48, 10.0, 0, false, false, false).unwrap();
        g_enc.encode_rgba(0, &straight_dim, 64, 48, true).unwrap();
        g_enc.finish(None).unwrap();
        let mut gdec_opts = gif::DecodeOptions::new();
        gdec_opts.set_color_output(gif::ColorOutput::RGBA);
        let mut gdec = gdec_opts.read_info(std::io::Cursor::new(fs::read(&gif_path).unwrap())).unwrap();
        let gf = gdec.read_next_frame().unwrap().unwrap();
        assert!(gf.buffer[0] < 80 && gf.buffer[3] == 255, "opaque GIF from straight alpha=64 must composite near 50, got {:?}", &gf.buffer[..4]);

        // 3. Sliced loop_audio starting past 1x source duration (0.4s clip sliced at 0.8s..1.8s)
        let wav_short = dir.path().join("short_loop.wav");
        {
            let sr = 44100u32;
            let n = (sr as f64 * 0.4) as usize;
            let mut buf = Vec::with_capacity(44 + n * 2);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&((36 + n * 2) as u32).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&(sr * 2).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&((n * 2) as u32).to_le_bytes());
            for i in 0..n {
                let s = ((2.0 * std::f64::consts::PI * 330.0 * (i as f64) / (sr as f64)).sin() * 14000.0) as i16;
                buf.extend_from_slice(&s.to_le_bytes());
            }
            fs::write(&wav_short, buf).unwrap();
        }
        let looped = mix_audio_tracks(
            &[AudioTrack {
                path: wav_short.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(1.0),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                trim_start_sec: 0.0,
                duration_sec: Some(2.0),
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: true,
            }],
            30.0,
            24, // slice starts at 0.8s, strictly past the 0.4s source length!
            30,
            48000,
        )
        .unwrap()
        .unwrap();
        let seg_rms = |start: usize, end: usize| -> f64 {
            let mut sum = 0.0;
            for i in start..end {
                let v = looped.interleaved_f32[i * 2] as f64;
                sum += v * v;
            }
            (sum / ((end - start) as f64)).sqrt()
        };
        assert!(seg_rms(0, 12000) > 0.15, "early sliced loop audio must not be silent");
        assert!(seg_rms(20000, 36000) > 0.15, "mid sliced loop audio must not be silent");
        assert!(seg_rms(38000, 47500) > 0.15, "late sliced loop audio must not be silent");

        // 4. Probe must never advertise unimplemented VAAPI hardware encoders
        let caps = probe_media_capabilities();
        assert!(
            !caps.available_hardware_encoders.iter().any(|e| e.ends_with("_vaapi")),
            "unimplemented VAAPI encoders must not be advertised: {:?}",
            caps.available_hardware_encoders
        );
    }

    #[test]
    fn m5a_sliced_loop_audio_no_oom_global_fade_soft_limiter_gif_timing_vfr_and_rotation() {
        let dir = tempdir().unwrap();

        // 1. Late-slice looping audio at t=3600s (~172M samples offset) must wrap without OOM & keep tone
        let wav_loop = dir.path().join("short_loop_late.wav");
        {
            let sr = 44100u32;
            let n = (sr as f64 * 0.5) as usize;
            let mut buf = Vec::with_capacity(44 + n * 2);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&((36 + n * 2) as u32).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&(sr * 2).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&((n * 2) as u32).to_le_bytes());
            for i in 0..n {
                let s = ((2.0 * std::f64::consts::PI * 440.0 * (i as f64) / (sr as f64)).sin() * 16000.0) as i16;
                buf.extend_from_slice(&s.to_le_bytes());
            }
            fs::write(&wav_loop, buf).unwrap();
        }
        let late_looped = mix_audio_tracks(
            &[AudioTrack {
                path: wav_loop.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(1.0),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                trim_start_sec: 0.0,
                duration_sec: Some(4000.0),
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: true,
            }],
            30.0,
            3600 * 30, // t = 3600s!
            30,
            48000,
        )
        .unwrap()
        .unwrap();
        let late_rms: f64 = (late_looped
            .interleaved_f32
            .iter()
            .step_by(2)
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (late_looped.total_samples as f64))
            .sqrt();
        assert!(late_rms > 0.2, "late-slice looped audio must have full signal, got rms={late_rms}");

        // 2. Global fade_in/fade_out across mid-track slice must stay full-gain (not re-fade inside slice!)
        let wav_long = dir.path().join("long_fade.wav");
        {
            let sr = 48000u32;
            let n = sr as usize * 3;
            let mut buf = Vec::with_capacity(44 + n * 2);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&((36 + n * 2) as u32).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&(sr * 2).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&((n * 2) as u32).to_le_bytes());
            for _ in 0..n {
                buf.extend_from_slice(&16384i16.to_le_bytes()); // constant +0.5 DC for crisp gain check
            }
            fs::write(&wav_long, buf).unwrap();
        }
        let mid_slice = mix_audio_tracks(
            &[AudioTrack {
                path: wav_long.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(1.0),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                trim_start_sec: 0.0,
                duration_sec: Some(3.0),
                fade_in_sec: 0.5,
                fade_out_sec: 0.5,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            30.0,
            30, // [1.0s .. 2.0s], safely between fade_in [0..0.5s] and fade_out [2.5..3.0s]
            30,
            48000,
        )
        .unwrap()
        .unwrap();
        let edge_start = mid_slice.interleaved_f32[10].abs();
        let edge_end = mid_slice.interleaved_f32[(mid_slice.total_samples - 10) * 2].abs();
        assert!(
            edge_start > 0.35 && edge_end > 0.35,
            "mid-track slice must NOT re-apply slice-local fade_in/fade_out: start={edge_start}, end={edge_end}"
        );

        // 3. Soft-knee limiter preserves signals <= 0.89125 bit-exact and compresses peaks smoothly <= 1.0
        let mut lim = vec![0.5_f32, -0.89, 0.95, 1.2];
        audio::soft_limit_stereo_in_place(&mut lim);
        assert_eq!(lim[0], 0.5);
        assert_eq!(lim[1], -0.89);
        assert!(lim[2] > 0.90 && lim[2] < lim[3] && lim[3] < 1.0, "soft limiter invalid: {lim:?}");

        // 4. 30fps GIF cumulative timing: 30 frames must sum to exact 100 centiseconds (1.00s), not 90cs (+11%)
        let gif30_path = dir.path().join("cumul_30fps.gif");
        let gif_spec = OutputSpec {
            output_path: gif30_path.to_string_lossy().into(),
            codec: VideoCodec::Gif,
            encoder: EncoderPreference::Auto,
            alpha: false,
            width: None,
            height: None,
            crop: None,
            bitrate: None,
            crf: None,
            gop: None,
            preset: None,
            audio_bitrate: None,
            audio_sample_rate: None,
        };
        let mut genc = VideoStreamEncoder::open(&gif_spec, 16, 16, 30.0, 0, false, false, false).unwrap();
        let frame_px = solid_rgba(16, 16, 40, 120, 220, 255);
        for f in 0..30u32 {
            genc.encode_rgba(f as i64, &frame_px, 16, 16, false).unwrap();
        }
        genc.finish(None).unwrap();
        let mut gopts = gif::DecodeOptions::new();
        gopts.set_color_output(gif::ColorOutput::RGBA);
        let mut gdec = gopts.read_info(std::io::Cursor::new(fs::read(&gif30_path).unwrap())).unwrap();
        let mut total_cs: u32 = 0;
        while let Some(gf) = gdec.read_next_frame().unwrap() {
            total_cs += gf.delay as u32;
        }
        assert_eq!(total_cs, 100, "30 frames at 30fps must sum to 100cs (1.00s), got {total_cs}cs");

        // 5. RGBA 90-deg CW rotation swaps dims (4x2 -> 2x4) and maps column 0 (red) to top row
        let mut src = vec![0u8; 4 * 2 * 4];
        for y in 0..2u32 {
            for x in 0..4u32 {
                let idx = ((y * 4 + x) * 4) as usize;
                if x == 0 {
                    src[idx..idx + 4].copy_from_slice(&[255, 0, 0, 255]);
                } else {
                    src[idx..idx + 4].copy_from_slice(&[0, 0, 255, 255]);
                }
            }
        }
        let (rw, rh, rpx) = decoder::rotate_rgba_cw(&src, 4, 2, 90);
        assert_eq!((rw, rh), (2, 4));
        assert_eq!(&rpx[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rpx[(3 * 2 * 4)..(3 * 2 * 4 + 4)], &[0, 0, 255, 255]);

        // 6. VFR active-frame hold: create 2 frames at 0.0s (RED) and 1.0s (BLUE), query 0.5s -> must hold RED!
        let vfr_mp4 = dir.path().join("vfr_hold.mp4");
        {
            let cpath = CString::new(vfr_mp4.to_string_lossy().as_ref()).unwrap();
            let mut octx = rsmpeg::avformat::AVFormatContextOutput::create(&cpath).unwrap();
            let enc = rsmpeg::avcodec::AVCodec::find_encoder(rsmpeg::ffi::AV_CODEC_ID_H264).unwrap();
            let mut ctx = rsmpeg::avcodec::AVCodecContext::new(&enc);
            ctx.set_width(32);
            ctx.set_height(32);
            ctx.set_pix_fmt(rsmpeg::ffi::AV_PIX_FMT_YUV420P);
            ctx.set_time_base(rsmpeg::avutil::AVRational { num: 1, den: 1000 });
            ctx.set_framerate(rsmpeg::avutil::AVRational { num: 1, den: 1 });
            ctx.open(None).unwrap();
            {
                let mut st = octx.new_stream();
                st.set_codecpar(ctx.extract_codecpar());
                st.set_time_base(rsmpeg::avutil::AVRational { num: 1, den: 1000 });
            }
            octx.write_header(&mut None).unwrap();
            let out_tb = octx.streams()[0].time_base;

            for (pts_ms, rgb) in [(0i64, [240u8, 20, 20, 255]), (1000i64, [20u8, 20, 240, 255])] {
                let mut f = rsmpeg::avutil::AVFrame::new();
                f.set_width(32);
                f.set_height(32);
                f.set_format(rsmpeg::ffi::AV_PIX_FMT_YUV420P);
                f.alloc_buffer().unwrap();
                let px = solid_rgba(32, 32, rgb[0], rgb[1], rgb[2], rgb[3]);
                let mut conv = convert::FrameConverter::new(32, 32, rsmpeg::ffi::AV_PIX_FMT_YUV420P, None);
                conv.convert_into(&px, 32, 32, &mut f).unwrap();
                f.set_pts(unsafe {
                    rsmpeg::ffi::av_rescale_q(
                        pts_ms,
                        rsmpeg::avutil::AVRational { num: 1, den: 1000 },
                        rsmpeg::avutil::AVRational { num: 1, den: 1000 },
                    )
                });
                ctx.send_frame(Some(&f)).unwrap();
                while let Ok(mut pkt) = ctx.receive_packet() {
                    pkt.rescale_ts(ctx.time_base, out_tb);
                    pkt.set_stream_index(0);
                    let _ = octx.interleaved_write_frame(&mut pkt);
                }
            }
            ctx.send_frame(None).unwrap();
            while let Ok(mut pkt) = ctx.receive_packet() {
                pkt.rescale_ts(ctx.time_base, out_tb);
                pkt.set_stream_index(0);
                let _ = octx.interleaved_write_frame(&mut pkt);
            }
            octx.write_trailer().unwrap();
        }
        let mut vpool = VideoDecoderPool::new_with_hw(
            &[VideoAsset {
                id: "vfr".into(),
                path: vfr_mp4.to_string_lossy().into(),
            }],
            false,
        );
        let held = vpool.fetch_frame("vfr", 0.5, VideoOverflow::Hold).unwrap().unwrap();
        assert!(
            held.rgba[0] > 170 && held.rgba[2] < 80,
            "VFR at t=0.5s (between 0.0s red and 1.0s blue) must hold red frame, got {:?}",
            &held.rgba[..4]
        );
    }
}
