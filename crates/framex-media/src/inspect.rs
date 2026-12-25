//! In-process media metadata inspection (`inspectMedia`) via FFmpeg 8 (`rsmpeg`).
//! Inspects video, audio, and still/animated containers (MP4, MOV, WebM, MKV, MP3, WAV, FLAC, etc.)
//! without shelling out to `ffprobe`.

use std::ffi::{CStr, CString};
use std::fs;

use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::ffi;
use serde::{Deserialize, Serialize};

use crate::probe::MediaError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoStreamInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec: String,
    pub pix_fmt: String,
    pub has_alpha: bool,
    pub bit_rate: Option<u64>,
    pub frame_count: Option<u64>,
    pub rotation_deg: i32,
    pub is_animated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioStreamInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub bit_rate: Option<u64>,
    pub duration_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    /// `"video"`, `"audio"`, or `"image"`.
    pub media_type: String,
    pub format_name: String,
    pub size_bytes: u64,
    pub duration_sec: Option<f64>,
    pub bit_rate: Option<u64>,
    pub video: Option<VideoStreamInfo>,
    pub audio: Option<AudioStreamInfo>,
}

fn cstr_opt(ptr: *const std::os::raw::c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(ptr).to_str().ok().map(String::from) }
    }
}

fn rational_to_f64(r: ffi::AVRational) -> Option<f64> {
    if r.den > 0 && r.num > 0 {
        Some((r.num as f64) / (r.den as f64))
    } else {
        None
    }
}

pub(crate) fn extract_stream_rotation(codecpar: *const ffi::AVCodecParameters) -> i32 {
    if codecpar.is_null() {
        return 0;
    }
    unsafe {
        let sd = ffi::av_packet_side_data_get(
            (*codecpar).coded_side_data,
            (*codecpar).nb_coded_side_data,
            ffi::AV_PKT_DATA_DISPLAYMATRIX,
        );
        if sd.is_null() || (*sd).data.is_null() || (*sd).size < 36 {
            return 0;
        }
        let rot = ffi::av_display_rotation_get((*sd).data as *const i32);
        if !rot.is_finite() {
            return 0;
        }
        // FFmpeg display matrix returns counter-clockwise degrees; normalize to clockwise [0, 360)
        let cw = ((-rot).round() as i32).rem_euclid(360);
        cw
    }
}

fn pix_fmt_has_alpha(pix_fmt: ffi::AVPixelFormat) -> bool {
    if pix_fmt == ffi::AV_PIX_FMT_NONE {
        return false;
    }
    unsafe {
        let desc = ffi::av_pix_fmt_desc_get(pix_fmt);
        if desc.is_null() {
            false
        } else {
            ((*desc).flags & (ffi::AV_PIX_FMT_FLAG_ALPHA as u64)) != 0
        }
    }
}

/// Inspects a local media file's container, video stream, and audio stream metadata via FFmpeg.
pub fn inspect_media_ffmpeg(path: &str) -> Result<MediaInfo, MediaError> {
    let meta = fs::metadata(path)?;
    let size_bytes = meta.len();

    let cpath = CString::new(path).map_err(|_| MediaError::Decode {
        path: path.into(),
        detail: "path contains null byte".into(),
    })?;
    let ictx = AVFormatContextInput::open(&cpath).map_err(|e| MediaError::Decode {
        path: path.into(),
        detail: format!("cannot open media: {e}"),
    })?;

    let format_name = unsafe {
        let ifmt = (*ictx.as_ptr()).iformat;
        if ifmt.is_null() {
            "unknown".to_string()
        } else {
            cstr_opt((*ifmt).name).unwrap_or_else(|| "unknown".to_string())
        }
    };

    let container_duration = if ictx.duration > 0 && ictx.duration != ffi::AV_NOPTS_VALUE {
        Some((ictx.duration as f64) / (ffi::AV_TIME_BASE as f64))
    } else {
        None
    };
    let container_bit_rate = if ictx.bit_rate > 0 {
        Some(ictx.bit_rate as u64)
    } else {
        None
    };

    let mut best_video_idx: Option<usize> = None;
    let mut fallback_pic_idx: Option<usize> = None;
    let mut best_audio_idx: Option<usize> = None;

    for (idx, st) in ictx.streams().iter().enumerate() {
        let ct = st.codecpar().codec_type;
        if ct == ffi::AVMEDIA_TYPE_VIDEO {
            let is_attached = (st.disposition & (ffi::AV_DISPOSITION_ATTACHED_PIC as i32)) != 0;
            if !is_attached && best_video_idx.is_none() {
                best_video_idx = Some(idx);
            } else if is_attached && fallback_pic_idx.is_none() {
                fallback_pic_idx = Some(idx);
            }
        } else if ct == ffi::AVMEDIA_TYPE_AUDIO && best_audio_idx.is_none() {
            best_audio_idx = Some(idx);
        }
    }

    let video_idx = best_video_idx.or(if best_audio_idx.is_none() {
        fallback_pic_idx
    } else {
        None
    });

    let mut stream_max_dur: Option<f64> = None;

    let video = video_idx.map(|idx| {
        let st = &ictx.streams()[idx];
        let par = st.codecpar();
        let fps = rational_to_f64(st.avg_frame_rate)
            .or_else(|| rational_to_f64(st.r_frame_rate))
            .unwrap_or(0.0);
        let codec = unsafe { cstr_opt(ffi::avcodec_get_name(par.codec_id)) }
            .unwrap_or_else(|| "unknown".to_string());
        let pix_fmt_id = par.format as ffi::AVPixelFormat;
        let pix_fmt = unsafe { cstr_opt(ffi::av_get_pix_fmt_name(pix_fmt_id)) }
            .unwrap_or_else(|| "unknown".to_string());
        let alpha_meta = st.metadata().and_then(|d| {
            d.get(c"alpha_mode", None, 0)
                .and_then(|e| e.value().to_str().ok().map(|s| s == "1"))
        });
        let has_alpha = pix_fmt_has_alpha(pix_fmt_id) || alpha_meta.unwrap_or(false);
        let st_dur = if st.duration > 0 && st.duration != ffi::AV_NOPTS_VALUE {
            rational_to_f64(st.time_base).map(|tb| (st.duration as f64) * tb)
        } else {
            None
        };
        if let Some(d) = st_dur {
            stream_max_dur = Some(stream_max_dur.map_or(d, |cur| cur.max(d)));
        }
        let eff_dur = st_dur.or(container_duration);
        let frame_count = if st.nb_frames > 0 {
            Some(st.nb_frames as u64)
        } else if let Some(d) = eff_dur {
            if fps > 0.0 && d > 0.0 {
                Some((d * fps).round().max(1.0) as u64)
            } else {
                None
            }
        } else {
            None
        };
        let rotation_deg = extract_stream_rotation(par.as_ptr());
        let is_still_codec = matches!(
            par.codec_id,
            ffi::AV_CODEC_ID_PNG
                | ffi::AV_CODEC_ID_MJPEG
                | ffi::AV_CODEC_ID_BMP
                | ffi::AV_CODEC_ID_TIFF
        );
        let is_animated = !is_still_codec && frame_count.map_or(true, |n| n > 1);
        VideoStreamInfo {
            width: par.width.max(0) as u32,
            height: par.height.max(0) as u32,
            fps,
            codec,
            pix_fmt,
            has_alpha,
            bit_rate: if par.bit_rate > 0 {
                Some(par.bit_rate as u64)
            } else {
                None
            },
            frame_count,
            rotation_deg,
            is_animated,
        }
    });

    let audio = best_audio_idx.map(|idx| {
        let st = &ictx.streams()[idx];
        let par = st.codecpar();
        let codec = unsafe { cstr_opt(ffi::avcodec_get_name(par.codec_id)) }
            .unwrap_or_else(|| "unknown".to_string());
        let st_dur = if st.duration > 0 && st.duration != ffi::AV_NOPTS_VALUE {
            rational_to_f64(st.time_base).map(|tb| (st.duration as f64) * tb)
        } else {
            None
        };
        if let Some(d) = st_dur {
            stream_max_dur = Some(stream_max_dur.map_or(d, |cur| cur.max(d)));
        }
        AudioStreamInfo {
            codec,
            sample_rate: par.sample_rate.max(0) as u32,
            channels: par.ch_layout.nb_channels.max(0) as u32,
            bit_rate: if par.bit_rate > 0 {
                Some(par.bit_rate as u64)
            } else {
                None
            },
            duration_sec: st_dur.or(container_duration),
        }
    });

    let duration_sec = container_duration.or(stream_max_dur);
    let media_type = match (&video, &audio) {
        (Some(v), None) if !v.is_animated => "image",
        (Some(_), _) => "video",
        (None, Some(_)) => "audio",
        (None, None) => "unknown",
    }
    .to_string();

    Ok(MediaInfo {
        path: path.to_string(),
        media_type,
        format_name,
        size_bytes,
        duration_sec,
        bit_rate: container_bit_rate,
        video,
        audio,
    })
}
