//! Hardware & software codec probing and cross-platform encoder resolution via in-process libavcodec.

use std::ffi::CString;

use framex_ir::{EncoderPreference, VideoCodec};
use rsmpeg::avcodec::AVCodec;
use rsmpeg::ffi;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("FFmpeg error in {context}: {detail}")]
    Ffmpeg { context: &'static str, detail: String },
    #[error("unsupported or unavailable codec '{0}'")]
    CodecUnavailable(String),
    #[error("pixel conversion failed: {0}")]
    Convert(String),
    #[error("audio error: {0}")]
    Audio(String),
    #[error("video decode error ({path}): {detail}")]
    Decode { path: String, detail: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostMediaCapabilities {
    pub cpu_cores: usize,
    pub os: String,
    pub arch: String,
    pub available_video_encoders: Vec<String>,
    pub available_hardware_encoders: Vec<String>,
    pub available_hardware_decoders: Vec<String>,
    pub available_audio_encoders: Vec<String>,
}

const KNOWN_HW_ENCODERS: &[&str] = &[
    "h264_videotoolbox",
    "hevc_videotoolbox",
    "h264_nvenc",
    "hevc_nvenc",
    "h264_qsv",
    "hevc_qsv",
    "h264_vaapi",
    "hevc_vaapi",
    "h264_amf",
    "hevc_amf",
    "h264_mf",
    "hevc_mf",
];

const KNOWN_SW_ENCODERS: &[&str] = &[
    "libx264",
    "libx265",
    "libvpx-vp9",
    "prores_ks",
    "libwebp_anim",
];
const KNOWN_AUDIO_ENCODERS: &[&str] = &["aac", "libopus", "pcm_s16le"];

pub fn has_encoder(name: &str) -> bool {
    CString::new(name)
        .ok()
        .and_then(|c| AVCodec::find_encoder_by_name(&c))
        .is_some()
}

#[cfg(target_os = "linux")]
fn linux_shared_lib_loadable(soname: &std::ffi::CStr) -> bool {
    const RTLD_LAZY: std::ffi::c_int = 1;
    unsafe extern "C" {
        fn dlopen(
            filename: *const std::ffi::c_char,
            flags: std::ffi::c_int,
        ) -> *mut std::ffi::c_void;
        fn dlclose(handle: *mut std::ffi::c_void) -> std::ffi::c_int;
    }
    unsafe {
        let handle = dlopen(soname.as_ptr(), RTLD_LAZY);
        if handle.is_null() {
            false
        } else {
            let _ = dlclose(handle);
            true
        }
    }
}

#[cfg(target_os = "linux")]
fn linux_has_drm_render_node() -> bool {
    std::fs::read_dir("/dev/dri")
        .ok()
        .map(|entries| {
            entries.filter_map(|e| e.ok()).any(|e| {
                e.file_name()
                    .to_str()
                    .map(|n| n.starts_with("renderD"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

/// Checks OS-level runtime prerequisites before invoking FFmpeg's `av_hwdevice_ctx_create`.
/// On bare headless Linux servers without VAAPI/CUDA driver libraries, BtbN FFmpeg's `implib-gen`
/// lazy stubs can abort the process (`SIGABRT`) if `libva-drm.so.2` is missing.
pub(crate) fn hw_device_prerequisites_met(dev_type: ffi::AVHWDeviceType) -> bool {
    #[cfg(target_os = "linux")]
    {
        if dev_type == ffi::AV_HWDEVICE_TYPE_CUDA {
            return linux_shared_lib_loadable(c"libcuda.so.1");
        }
        if dev_type == ffi::AV_HWDEVICE_TYPE_VAAPI || dev_type == ffi::AV_HWDEVICE_TYPE_QSV {
            return linux_has_drm_render_node()
                && linux_shared_lib_loadable(c"libva.so.2")
                && linux_shared_lib_loadable(c"libva-drm.so.2");
        }
    }
    let _ = dev_type;
    true
}

/// Checks if a hardware device type actually initializes on this host (not just compiled into FFmpeg).
fn hw_device_usable(dev_type: ffi::AVHWDeviceType) -> bool {
    if !hw_device_prerequisites_met(dev_type) {
        return false;
    }
    unsafe {
        let mut ctx: *mut ffi::AVBufferRef = std::ptr::null_mut();
        let ret = ffi::av_hwdevice_ctx_create(&mut ctx, dev_type, std::ptr::null(), std::ptr::null_mut(), 0);
        if !ctx.is_null() {
            ffi::av_buffer_unref(&mut ctx);
        }
        ret == 0
    }
}

pub fn probe_hw_encoder_usable(name: &str) -> bool {
    if !has_encoder(name) {
        return false;
    }
    if name.ends_with("_videotoolbox") {
        return cfg!(target_os = "macos") && hw_device_usable(ffi::AV_HWDEVICE_TYPE_VIDEOTOOLBOX);
    }
    if name.ends_with("_nvenc") {
        return hw_device_usable(ffi::AV_HWDEVICE_TYPE_CUDA);
    }
    if name.ends_with("_qsv") {
        return hw_device_usable(ffi::AV_HWDEVICE_TYPE_QSV);
    }
    if name.ends_with("_vaapi") {
        return hw_device_usable(ffi::AV_HWDEVICE_TYPE_VAAPI);
    }
    if name.ends_with("_amf") {
        return cfg!(target_os = "windows") && hw_device_usable(ffi::AV_HWDEVICE_TYPE_AMF);
    }
    if name.ends_with("_mf") {
        return cfg!(target_os = "windows") && hw_device_usable(ffi::AV_HWDEVICE_TYPE_D3D11VA);
    }
    false
}

pub fn probe_media_capabilities() -> HostMediaCapabilities {
    let available_hardware_encoders: Vec<String> = KNOWN_HW_ENCODERS
        .iter()
        .copied()
        .filter(|n| probe_hw_encoder_usable(n))
        .map(String::from)
        .collect();

    let mut available_video_encoders = available_hardware_encoders.clone();
    for sw in KNOWN_SW_ENCODERS {
        if has_encoder(sw) {
            available_video_encoders.push((*sw).to_string());
        }
    }
    // Pure-Rust animated GIF encoder (`gif` crate) is always available on every OS.
    available_video_encoders.push("gif".to_string());

    let available_audio_encoders: Vec<String> = KNOWN_AUDIO_ENCODERS
        .iter()
        .copied()
        .filter(|n| has_encoder(n))
        .map(String::from)
        .collect();

    let hw_dec_candidates: &[(&str, ffi::AVHWDeviceType)] = &[
        ("videotoolbox", ffi::AV_HWDEVICE_TYPE_VIDEOTOOLBOX),
        ("cuda", ffi::AV_HWDEVICE_TYPE_CUDA),
        ("vaapi", ffi::AV_HWDEVICE_TYPE_VAAPI),
        ("d3d11va", ffi::AV_HWDEVICE_TYPE_D3D11VA),
        ("qsv", ffi::AV_HWDEVICE_TYPE_QSV),
    ];
    let available_hardware_decoders: Vec<String> = hw_dec_candidates
        .iter()
        .filter(|(_, dt)| hw_device_usable(*dt))
        .map(|(name, _)| (*name).to_string())
        .collect();

    HostMediaCapabilities {
        cpu_cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        available_video_encoders,
        available_hardware_encoders,
        available_hardware_decoders,
        available_audio_encoders,
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedEncoder {
    pub name: String,
    pub pix_fmt: ffi::AVPixelFormat,
    pub is_hardware: bool,
    pub fallback_software: Option<String>,
}

/// Resolves the best encoder name and native pixel format for the requested VideoCodec & preference.
pub fn resolve_encoder(
    codec: VideoCodec,
    pref: &EncoderPreference,
    alpha: bool,
) -> Result<ResolvedEncoder, MediaError> {
    match codec {
        VideoCodec::Gif => {
            return Ok(ResolvedEncoder {
                name: "gif".to_string(),
                pix_fmt: ffi::AV_PIX_FMT_RGBA,
                is_hardware: false,
                fallback_software: None,
            });
        }
        VideoCodec::Webp => {
            if has_encoder("libwebp_anim") {
                return Ok(ResolvedEncoder {
                    name: "libwebp_anim".to_string(),
                    pix_fmt: ffi::AV_PIX_FMT_BGRA,
                    is_hardware: false,
                    fallback_software: None,
                });
            }
            return Err(MediaError::CodecUnavailable("libwebp_anim".into()));
        }
        _ => {}
    }

    if alpha {
        return match codec {
            VideoCodec::Vp9 => Ok(ResolvedEncoder {
                name: "libvpx-vp9".to_string(),
                pix_fmt: ffi::AV_PIX_FMT_YUVA420P,
                is_hardware: false,
                fallback_software: None,
            }),
            VideoCodec::Prores4444 => Ok(ResolvedEncoder {
                name: "prores_ks".to_string(),
                pix_fmt: ffi::AV_PIX_FMT_YUVA444P10LE,
                is_hardware: false,
                fallback_software: None,
            }),
            VideoCodec::H264 | VideoCodec::H265 => Err(MediaError::CodecUnavailable(
                "alpha output requires Vp9 (.webm), Prores4444 (.mov), Gif (.gif), or Webp (.webp)".into(),
            )),
            VideoCodec::Gif | VideoCodec::Webp => unreachable!(),
        };
    }

    if let EncoderPreference::Named { name } = pref {
        if !has_encoder(name) {
            return Err(MediaError::CodecUnavailable(name.clone()));
        }
        let is_hw = KNOWN_HW_ENCODERS.contains(&name.as_str());
        let pix_fmt = if prefers_nv12_input(name) {
            ffi::AV_PIX_FMT_NV12
        } else if name == "prores_ks" {
            ffi::AV_PIX_FMT_YUV444P10LE
        } else {
            ffi::AV_PIX_FMT_YUV420P
        };
        return Ok(ResolvedEncoder {
            name: name.clone(),
            pix_fmt,
            is_hardware: is_hw,
            fallback_software: None,
        });
    }

    let allow_hw = !matches!(pref, EncoderPreference::Software);
    let require_hw = matches!(pref, EncoderPreference::Hardware);

    match codec {
        VideoCodec::H264 => {
            if allow_hw {
                for hw in ["h264_videotoolbox", "h264_nvenc", "h264_qsv", "h264_amf", "h264_mf"] {
                    if probe_hw_encoder_usable(hw) {
                        let pix_fmt = if prefers_nv12_input(hw) {
                            ffi::AV_PIX_FMT_NV12
                        } else {
                            ffi::AV_PIX_FMT_YUV420P
                        };
                        return Ok(ResolvedEncoder {
                            name: hw.to_string(),
                            pix_fmt,
                            is_hardware: true,
                            fallback_software: if require_hw { None } else { Some("libx264".into()) },
                        });
                    }
                }
                if require_hw {
                    return Err(MediaError::CodecUnavailable(
                        "no usable hardware H.264 encoder found on this host".into(),
                    ));
                }
            }
            if has_encoder("libx264") {
                Ok(ResolvedEncoder {
                    name: "libx264".to_string(),
                    pix_fmt: ffi::AV_PIX_FMT_YUV420P,
                    is_hardware: false,
                    fallback_software: None,
                })
            } else {
                Err(MediaError::CodecUnavailable("libx264".into()))
            }
        }
        VideoCodec::H265 => {
            if allow_hw {
                for hw in ["hevc_videotoolbox", "hevc_nvenc", "hevc_qsv", "hevc_amf", "hevc_mf"] {
                    if probe_hw_encoder_usable(hw) {
                        let pix_fmt = if prefers_nv12_input(hw) {
                            ffi::AV_PIX_FMT_NV12
                        } else {
                            ffi::AV_PIX_FMT_YUV420P
                        };
                        return Ok(ResolvedEncoder {
                            name: hw.to_string(),
                            pix_fmt,
                            is_hardware: true,
                            fallback_software: if require_hw { None } else { Some("libx265".into()) },
                        });
                    }
                }
                if require_hw {
                    return Err(MediaError::CodecUnavailable(
                        "no usable hardware H.265 encoder found on this host".into(),
                    ));
                }
            }
            if has_encoder("libx265") {
                Ok(ResolvedEncoder {
                    name: "libx265".to_string(),
                    pix_fmt: ffi::AV_PIX_FMT_YUV420P,
                    is_hardware: false,
                    fallback_software: None,
                })
            } else {
                Err(MediaError::CodecUnavailable("libx265".into()))
            }
        }
        VideoCodec::Vp9 => Ok(ResolvedEncoder {
            name: "libvpx-vp9".to_string(),
            pix_fmt: ffi::AV_PIX_FMT_YUV420P,
            is_hardware: false,
            fallback_software: None,
        }),
        VideoCodec::Prores4444 => Ok(ResolvedEncoder {
            name: "prores_ks".to_string(),
            pix_fmt: ffi::AV_PIX_FMT_YUV444P10LE,
            is_hardware: false,
            fallback_software: None,
        }),
        VideoCodec::Gif | VideoCodec::Webp => unreachable!(),
    }
}

/// Hardware encoders whose native system-memory surface layout is semi-planar NV12.
fn prefers_nv12_input(encoder_name: &str) -> bool {
    encoder_name.ends_with("_videotoolbox")
        || encoder_name.ends_with("_nvenc")
        || encoder_name.ends_with("_qsv")
        || encoder_name.ends_with("_amf")
        || encoder_name.ends_with("_mf")
}
