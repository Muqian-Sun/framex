//! In-process zero-reencode lossless packet concatenation + continuous mixed audio muxing for parallel CPU chunked rendering.

use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};

use framex_ir::{OutputSpec, VideoCodec};
use rsmpeg::avformat::{AVFormatContextInput, AVFormatContextOutput};
use rsmpeg::avutil::AVDictionary;
use rsmpeg::ffi;

use crate::audio::{AudioStreamWriter, MixedAudio};
use crate::encoder::fps_to_time_base;
use crate::probe::MediaError;

/// Concatenates chunked video files losslessly (`packet copy`, zero video re-encoding) and muxes continuous audio.
pub fn concat_and_mux(
    chunk_paths: &[PathBuf],
    output_path: &Path,
    spec: &OutputSpec,
    audio: Option<&MixedAudio>,
    fps: f64,
    chunk_frame_counts: &[u32],
) -> Result<u64, MediaError> {
    if chunk_paths.is_empty() {
        return Err(MediaError::Ffmpeg {
            context: "concat_and_mux",
            detail: "chunk_paths cannot be empty".into(),
        });
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let first_c = CString::new(chunk_paths[0].to_string_lossy().as_ref()).unwrap();
    let first_in = AVFormatContextInput::open(&first_c).map_err(|e| MediaError::Ffmpeg {
        context: "concat open first chunk",
        detail: e.to_string(),
    })?;
    let (first_codec_id, first_width, first_height, first_format, first_v_par, first_v_tb, first_v_fr) = {
        let (idx, _) = first_in
            .find_best_stream(ffi::AVMEDIA_TYPE_VIDEO)
            .map_err(|e| MediaError::Ffmpeg {
                context: "concat find_best_stream",
                detail: e.to_string(),
            })?
            .ok_or_else(|| MediaError::Ffmpeg {
                context: "concat",
                detail: "chunk 0 has no video stream".into(),
            })?;
        let st = &first_in.streams()[idx];
        let cp = st.codecpar();
        (
            cp.codec_id,
            cp.width,
            cp.height,
            cp.format,
            cp.clone(),
            st.time_base,
            st.avg_frame_rate,
        )
    };
    drop(first_in);

    let out_c = CString::new(output_path.to_string_lossy().as_ref()).unwrap();
    let mut octx = AVFormatContextOutput::create(&out_c).map_err(|e| MediaError::Ffmpeg {
        context: "concat create output",
        detail: e.to_string(),
    })?;

    let out_v_idx = {
        let mut vst = octx.new_stream();
        vst.set_codecpar(first_v_par);
        if spec.codec == VideoCodec::H265 {
            unsafe {
                (*vst.codecpar_mut().as_mut_ptr()).codec_tag = u32::from_le_bytes(*b"hvc1");
            }
        }
        if spec.codec == VideoCodec::Vp9 && spec.alpha {
            vst.set_metadata(Some(AVDictionary::new(c"alpha_mode", c"1", 0)));
        }
        vst.set_time_base(first_v_tb);
        vst.set_avg_frame_rate(first_v_fr);
        vst.index as usize
    };

    let mut audio_writer = if audio.is_some() {
        Some(AudioStreamWriter::add_to_output(
            &mut octx,
            spec.codec,
            spec.audio_sample_rate.unwrap_or(48000),
            spec.audio_bitrate.unwrap_or(320_000),
        )?)
    } else {
        None
    };

    let mut mux_opts: Option<AVDictionary> = None;
    if output_path.to_string_lossy().to_ascii_lowercase().ends_with(".mp4") {
        mux_opts = Some(AVDictionary::new(c"movflags", c"+faststart", 0));
    }
    octx.write_header(&mut mux_opts).map_err(|e| MediaError::Ffmpeg {
        context: "concat write_header",
        detail: e.to_string(),
    })?;

    let out_tb = octx.streams()[out_v_idx].time_base;
    let mut cumulative_frames: i64 = 0;
    let fps_tb = fps_to_time_base(fps);
    let mut last_written_dts: Option<i64> = None;

    for (chunk_i, chunk_path) in chunk_paths.iter().enumerate() {
        let cp = CString::new(chunk_path.to_string_lossy().as_ref()).unwrap();
        let mut ictx = AVFormatContextInput::open(&cp).map_err(|e| MediaError::Ffmpeg {
            context: "concat open chunk",
            detail: e.to_string(),
        })?;
        let (v_in_idx, _) = ictx
            .find_best_stream(ffi::AVMEDIA_TYPE_VIDEO)
            .map_err(|e| MediaError::Ffmpeg {
                context: "concat chunk find_best_stream",
                detail: e.to_string(),
            })?
            .ok_or_else(|| MediaError::Ffmpeg {
                context: "concat",
                detail: format!("chunk {chunk_i} has no video stream"),
            })?;
        let in_tb = {
            let st = &ictx.streams()[v_in_idx];
            let par = st.codecpar();
            if par.codec_id != first_codec_id
                || par.width != first_width
                || par.height != first_height
                || par.format != first_format
            {
                return Err(MediaError::Ffmpeg {
                    context: "concat stream mismatch",
                    detail: format!(
                        "chunk {chunk_i} codecpar mismatch vs chunk 0 (expected codec={first_codec_id} {first_width}x{first_height} fmt={first_format}, got codec={} {}x{} fmt={})",
                        par.codec_id, par.width, par.height, par.format
                    ),
                });
            }
            st.time_base
        };
        let offset_out_ts = unsafe { ffi::av_rescale_q(cumulative_frames, fps_tb, out_tb) };
        let mut first_dts_out: Option<i64> = None;

        while let Some(mut pkt) = ictx.read_packet().map_err(|e| MediaError::Ffmpeg {
            context: "concat read_packet",
            detail: e.to_string(),
        })? {
            if pkt.stream_index as usize != v_in_idx {
                continue;
            }
            pkt.rescale_ts(in_tb, out_tb);
            let base_shift = match first_dts_out {
                Some(b) => b,
                None => {
                    let first_ts = if pkt.dts != ffi::AV_NOPTS_VALUE {
                        pkt.dts
                    } else if pkt.pts != ffi::AV_NOPTS_VALUE {
                        pkt.pts
                    } else {
                        0
                    };
                    // Shift non-zero start timestamps back to 0 before adding offset_out_ts;
                    // preserve negative B-frame lead relative to 0 by only shifting when start > 0
                    // (Wait: if chunk starts at e.g. pts=-2000 from B-frame lead, shift by -first_ts so DTS starts >= offset_out_ts)
                    let shift = -first_ts;
                    first_dts_out = Some(shift);
                    shift
                }
            };
            let delta = offset_out_ts + base_shift;
            if pkt.pts != ffi::AV_NOPTS_VALUE {
                pkt.set_pts(pkt.pts + delta);
            }
            if pkt.dts != ffi::AV_NOPTS_VALUE {
                let mut adj_dts = pkt.dts + delta;
                if let Some(prev_dts) = last_written_dts {
                    if adj_dts <= prev_dts {
                        adj_dts = prev_dts + 1;
                    }
                }
                pkt.set_dts(adj_dts);
                if pkt.pts != ffi::AV_NOPTS_VALUE && pkt.pts < adj_dts {
                    pkt.set_pts(adj_dts);
                }
                last_written_dts = Some(adj_dts);
            }
            pkt.set_stream_index(out_v_idx as i32);
            pkt.set_pos(-1);
            octx.interleaved_write_frame(&mut pkt).map_err(|e| MediaError::Ffmpeg {
                context: "concat interleaved_write_frame",
                detail: e.to_string(),
            })?;
        }
        cumulative_frames += chunk_frame_counts[chunk_i] as i64;
    }

    if let (Some(mut aw), Some(mixed)) = (audio_writer.take(), audio) {
        aw.write_all(&mut octx, mixed)?;
    }

    octx.write_trailer().map_err(|e| MediaError::Ffmpeg {
        context: "concat write_trailer",
        detail: e.to_string(),
    })?;
    drop(octx);

    Ok(fs::metadata(output_path)?.len())
}
