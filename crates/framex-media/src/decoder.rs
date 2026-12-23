//! In-process external video decoder pool (`1b` nested video layers) with hardware decoding
//! (`AVHWDeviceContext`: VideoToolbox / CUDA-NVDEC / VAAPI / D3D11VA / QSV) + automatic software fallback,
//! SIMD NV12/YUV420P -> RGBA conversion, sequential streaming fast-path, accurate keyframe seek,
//! and `Hold`/`Loop`/`Transparent` overflow semantics.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use framex_ir::{VideoAsset, VideoOverflow};
use rsmpeg::avcodec::{AVCodec, AVCodecContext, AVCodecParameters};
use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::avutil::{AVFrame, AVHWDeviceContext, AVRational};
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use rsmpeg::swscale::SwsContext;

use crate::convert::try_convert_frame_to_rgba_simd;
use crate::probe::{hw_device_prerequisites_met, MediaError};

#[derive(Debug, Clone)]
pub struct DecodedRgbaFrame {
    pub width: u32,
    pub height: u32,
    pub pts_sec: f64,
    pub rgba: Arc<Vec<u8>>,
}

unsafe extern "C" fn select_hw_pix_fmt(
    ctx: *mut ffi::AVCodecContext,
    pix_fmts: *const ffi::AVPixelFormat,
) -> ffi::AVPixelFormat {
    unsafe {
        if !ctx.is_null() && !(*ctx).opaque.is_null() && !pix_fmts.is_null() {
            let desired = *((*ctx).opaque as *const ffi::AVPixelFormat);
            let mut p = pix_fmts;
            while *p != ffi::AV_PIX_FMT_NONE {
                if *p == desired {
                    return desired;
                }
                p = p.add(1);
            }
        }
        ffi::avcodec_default_get_format(ctx, pix_fmts)
    }
}

fn platform_hw_decode_candidates() -> &'static [(&'static str, ffi::AVHWDeviceType)] {
    #[cfg(target_os = "macos")]
    {
        &[("videotoolbox", ffi::AV_HWDEVICE_TYPE_VIDEOTOOLBOX)]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            ("cuda", ffi::AV_HWDEVICE_TYPE_CUDA),
            ("vaapi", ffi::AV_HWDEVICE_TYPE_VAAPI),
            ("qsv", ffi::AV_HWDEVICE_TYPE_QSV),
        ]
    }
    #[cfg(target_os = "windows")]
    {
        &[
            ("cuda", ffi::AV_HWDEVICE_TYPE_CUDA),
            ("d3d11va", ffi::AV_HWDEVICE_TYPE_D3D11VA),
            ("qsv", ffi::AV_HWDEVICE_TYPE_QSV),
        ]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        &[]
    }
}

fn codec_allows_hw_decode(codec_id: ffi::AVCodecID) -> bool {
    // Keep VP9 (WebM alpha BlockAdditions) and ProRes 4444 (10/12-bit alpha) on software decoders so alpha planes are never dropped
    codec_id != ffi::AV_CODEC_ID_VP9 && codec_id != ffi::AV_CODEC_ID_PRORES
}

fn find_codec_hw_pix_fmt(codec: &AVCodec, hw_type: ffi::AVHWDeviceType) -> Option<ffi::AVPixelFormat> {
    let mut idx = 0usize;
    while let Some(cfg) = codec.hw_config(idx) {
        if (cfg.methods & (ffi::AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX as i32)) != 0
            && cfg.device_type == hw_type
            && cfg.pix_fmt != ffi::AV_PIX_FMT_NONE
        {
            return Some(cfg.pix_fmt);
        }
        idx += 1;
    }
    None
}

fn open_software_decoder(
    dec_codec: &AVCodec,
    codecpar: &AVCodecParameters,
    path: &str,
) -> Result<AVCodecContext, MediaError> {
    let mut dctx = AVCodecContext::new(dec_codec);
    dctx.apply_codecpar(codecpar).map_err(|e| MediaError::Decode {
        path: path.into(),
        detail: format!("apply_codecpar: {e}"),
    })?;
    unsafe {
        (*dctx.as_mut_ptr()).thread_count = 0; // auto multi-threaded software decode
    }
    dctx.open(None).map_err(|e| MediaError::Decode {
        path: path.into(),
        detail: format!("decoder open: {e}"),
    })?;
    Ok(dctx)
}

fn try_open_hardware_decoder(
    dec_codec: &AVCodec,
    codecpar: &AVCodecParameters,
) -> Option<(AVCodecContext, Box<ffi::AVPixelFormat>, &'static str, ffi::AVPixelFormat)> {
    if !codec_allows_hw_decode(codecpar.codec_id) {
        return None;
    }
    for &(hw_name, hw_type) in platform_hw_decode_candidates() {
        if !hw_device_prerequisites_met(hw_type) {
            continue;
        }
        let Some(hw_pix_fmt) = find_codec_hw_pix_fmt(dec_codec, hw_type) else {
            continue;
        };
        let Ok(hw_dev) = AVHWDeviceContext::create(hw_type, None, None, 0) else {
            continue;
        };
        // Declared BEFORE `dctx` so if `open` fails, `dctx` drops before `hw_fmt_box`!
        let mut hw_fmt_box = Box::new(hw_pix_fmt);
        let mut dctx = AVCodecContext::new(dec_codec);
        if dctx.apply_codecpar(codecpar).is_err() {
            continue;
        }
        dctx.set_hw_device_ctx(hw_dev);
        unsafe {
            let p = dctx.as_mut_ptr();
            // Single-threaded surface submission avoids GPU pool exhaustion on CUDA/D3D11VA/VideoToolbox
            (*p).thread_count = 1;
            (*p).opaque = (&mut *hw_fmt_box as *mut ffi::AVPixelFormat).cast();
            (*p).get_format = Some(select_hw_pix_fmt);
        }
        if dctx.open(None).is_ok() {
            return Some((dctx, hw_fmt_box, hw_name, hw_pix_fmt));
        }
    }
    None
}

struct VideoStreamDecoder {
    path: String,
    ictx: AVFormatContextInput,
    stream_index: usize,
    time_base: AVRational,
    codecpar: AVCodecParameters,
    duration_sec: Option<f64>,
    // IMPORTANT: `dctx` MUST be declared before `_hw_fmt_opaque` so Rust drops `dctx` first!
    dctx: AVCodecContext,
    _hw_fmt_opaque: Option<Box<ffi::AVPixelFormat>>,
    hw_device_name: Option<&'static str>,
    hw_pix_fmt: Option<ffi::AVPixelFormat>,
    hw_frame_decoded: bool,
    sws: Option<SwsContext>,
    sws_key: (i32, i32, ffi::AVPixelFormat),
    // Recycled RGBA buffers eliminate repeated 31.6 MB Linux mmap/munmap page-fault storms on 4K nested video
    idle_rgba_bufs: Vec<Vec<u8>>,
    in_flight_rgba: Vec<Arc<Vec<u8>>>,
    buffer_allocs: usize,
    last_frame: Option<DecodedRgbaFrame>,
    eof: bool,
}

impl VideoStreamDecoder {
    fn open(path: &str, allow_hw_decode: bool) -> Result<Self, MediaError> {
        let cpath = CString::new(path).map_err(|_| MediaError::Decode {
            path: path.into(),
            detail: "invalid path".into(),
        })?;
        let ictx = AVFormatContextInput::open(&cpath).map_err(|e| MediaError::Decode {
            path: path.into(),
            detail: format!("open failed: {e}"),
        })?;

        let (stream_index, default_dec) = ictx
            .find_best_stream(ffi::AVMEDIA_TYPE_VIDEO)
            .map_err(|e| MediaError::Decode {
                path: path.into(),
                detail: format!("find_best_stream failed: {e}"),
            })?
            .ok_or_else(|| MediaError::Decode {
                path: path.into(),
                detail: "no video stream".into(),
            })?;

        let (time_base, codecpar, duration_sec) = {
            let st = &ictx.streams()[stream_index];
            let dur = if st.duration != ffi::AV_NOPTS_VALUE && st.duration > 0 && st.time_base.den > 0 {
                Some((st.duration as f64) * (st.time_base.num as f64) / (st.time_base.den as f64))
            } else if ictx.duration != ffi::AV_NOPTS_VALUE && ictx.duration > 0 {
                Some((ictx.duration as f64) / (ffi::AV_TIME_BASE as f64))
            } else {
                None
            };
            (st.time_base, st.codecpar().clone(), dur)
        };

        // Prefer libvpx-vp9 decoder for VP9 so WebM alpha planes (BlockAdditions) are decoded cleanly
        let dec_codec = if codecpar.codec_id == ffi::AV_CODEC_ID_VP9 {
            AVCodec::find_decoder_by_name(c"libvpx-vp9").unwrap_or(default_dec)
        } else {
            default_dec
        };

        let (dctx, hw_fmt_opaque, hw_device_name, hw_pix_fmt) = if allow_hw_decode {
            if let Some((ctx, boxed, name, pix_fmt)) = try_open_hardware_decoder(&dec_codec, &codecpar) {
                (ctx, Some(boxed), Some(name), Some(pix_fmt))
            } else {
                (open_software_decoder(&dec_codec, &codecpar, path)?, None, None, None)
            }
        } else {
            (open_software_decoder(&dec_codec, &codecpar, path)?, None, None, None)
        };

        Ok(Self {
            path: path.into(),
            ictx,
            stream_index,
            time_base,
            codecpar,
            duration_sec,
            dctx,
            _hw_fmt_opaque: hw_fmt_opaque,
            hw_device_name,
            hw_pix_fmt,
            hw_frame_decoded: false,
            sws: None,
            sws_key: (0, 0, ffi::AV_PIX_FMT_NONE),
            idle_rgba_bufs: Vec::new(),
            in_flight_rgba: Vec::new(),
            buffer_allocs: 0,
            last_frame: None,
            eof: false,
        })
    }

    /// Reclaims any previously returned RGBA buffer whose caller & Skia references have dropped (strong_count == 1).
    fn acquire_rgba_buf(&mut self, needed: usize) -> Vec<u8> {
        let mut i = self.in_flight_rgba.len();
        while i > 0 {
            i -= 1;
            if Arc::strong_count(&self.in_flight_rgba[i]) == 1 {
                let arc = self.in_flight_rgba.swap_remove(i);
                if let Ok(buf) = Arc::try_unwrap(arc) {
                    if buf.len() == needed && self.idle_rgba_bufs.len() < 10 {
                        self.idle_rgba_bufs.push(buf);
                    }
                }
            }
        }
        if let Some(pos) = self.idle_rgba_bufs.iter().position(|b| b.len() == needed) {
            return self.idle_rgba_bufs.swap_remove(pos);
        }
        self.buffer_allocs += 1;
        vec![0u8; needed]
    }

    fn fallback_to_software(&mut self) -> Result<(), MediaError> {
        let dec_codec = if self.codecpar.codec_id == ffi::AV_CODEC_ID_VP9 {
            AVCodec::find_decoder_by_name(c"libvpx-vp9")
                .or_else(|| AVCodec::find_decoder(self.codecpar.codec_id))
        } else {
            AVCodec::find_decoder(self.codecpar.codec_id)
        }
        .ok_or_else(|| MediaError::Decode {
            path: self.path.clone(),
            detail: "no software fallback decoder available".into(),
        })?;

        let sw_ctx = open_software_decoder(&dec_codec, &self.codecpar, &self.path)?;
        // Replace `self.dctx` FIRST so the old hw context closes before `_hw_fmt_opaque` is dropped!
        self.dctx = sw_ctx;
        self._hw_fmt_opaque = None;
        self.hw_device_name = None;
        self.hw_pix_fmt = None;
        self.hw_frame_decoded = false;
        self.sws = None;
        self.sws_key = (0, 0, ffi::AV_PIX_FMT_NONE);
        self.seek_to(0.0)?;
        Ok(())
    }

    fn active_hw_decoder(&self) -> Option<&'static str> {
        if self.hw_frame_decoded {
            self.hw_device_name
        } else {
            None
        }
    }

    fn seek_to(&mut self, target_sec: f64) -> Result<(), MediaError> {
        let ts = if self.time_base.num > 0 && self.time_base.den > 0 {
            (target_sec.max(0.0) * (self.time_base.den as f64) / (self.time_base.num as f64)).floor() as i64
        } else {
            0
        };
        let _ = self
            .ictx
            .seek(self.stream_index as i32, ts, ffi::AVSEEK_FLAG_BACKWARD as i32);
        self.dctx.flush_buffers();
        self.eof = false;
        self.last_frame = None;
        Ok(())
    }

    fn frame_to_rgba(
        &mut self,
        cpu_frame: &AVFrame,
        colorspace: ffi::AVColorSpace,
        color_range: ffi::AVColorRange,
    ) -> Result<Vec<u8>, MediaError> {
        let w = cpu_frame.width as u32;
        let h = cpu_frame.height as u32;
        let mut rgba = self.acquire_rgba_buf((w as usize) * (h as usize) * 4);

        // Fast SIMD path for standard 8-bit 4:2:0 decoded frames (NV12 from VideoToolbox/NVDEC or YUV420P from software)
        if try_convert_frame_to_rgba_simd(cpu_frame, colorspace, color_range, &mut rgba)? {
            return Ok(rgba);
        }

        // General SwsContext path (yuva420p, yuva444p12le, 10-bit p010le, RGB, odd dims, etc.)
        let fmt = cpu_frame.format;
        let key = (cpu_frame.width, cpu_frame.height, fmt);
        if self.sws.is_none() || self.sws_key != key {
            let sws = SwsContext::get_context(
                cpu_frame.width,
                cpu_frame.height,
                fmt,
                cpu_frame.width,
                cpu_frame.height,
                ffi::AV_PIX_FMT_RGBA,
                ffi::SWS_FAST_BILINEAR,
                None,
                None,
                None,
            )
            .ok_or_else(|| MediaError::Decode {
                path: self.path.clone(),
                detail: "SwsContext init failed".into(),
            })?;
            self.sws = Some(sws);
            self.sws_key = key;
        }

        let mut dst_ptrs: [*mut u8; 4] = [
            rgba.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ];
        let dst_strides: [i32; 4] = [(w * 4) as i32, 0, 0, 0];
        unsafe {
            let fp = cpu_frame.as_ptr();
            ffi::sws_scale(
                self.sws.as_mut().unwrap().as_mut_ptr(),
                (*fp).data.as_ptr() as *const *const u8,
                (*fp).linesize.as_ptr(),
                0,
                cpu_frame.height,
                dst_ptrs.as_mut_ptr(),
                dst_strides.as_ptr(),
            );
        }
        // FFmpeg sws_scale outputs straight RGBA; Skia Video layers read `AlphaType::Premul`.
        let src_has_alpha = unsafe {
            let desc = ffi::av_pix_fmt_desc_get(fmt);
            !desc.is_null() && ((*desc).flags & (ffi::AV_PIX_FMT_FLAG_ALPHA as u64)) != 0
        };
        if src_has_alpha {
            for px in rgba.chunks_exact_mut(4) {
                let a = px[3] as u16;
                if a == 0 {
                    px[0] = 0;
                    px[1] = 0;
                    px[2] = 0;
                } else if a < 255 {
                    px[0] = ((px[0] as u16 * a + 127) / 255) as u8;
                    px[1] = ((px[1] as u16 * a + 127) / 255) as u8;
                    px[2] = ((px[2] as u16 * a + 127) / 255) as u8;
                }
            }
        }
        Ok(rgba)
    }

    fn decode_next(&mut self) -> Result<Option<DecodedRgbaFrame>, MediaError> {
        let mut retried_sw = false;
        loop {
            match self.dctx.receive_frame() {
                Ok(frame) => {
                    let pts_raw = if frame.best_effort_timestamp != ffi::AV_NOPTS_VALUE {
                        frame.best_effort_timestamp
                    } else if frame.pts != ffi::AV_NOPTS_VALUE {
                        frame.pts
                    } else {
                        0
                    };
                    let pts_sec = if self.time_base.den > 0 {
                        (pts_raw as f64) * (self.time_base.num as f64) / (self.time_base.den as f64)
                    } else {
                        0.0
                    };

                    let (orig_cs, orig_range, is_hw_surface) = unsafe {
                        let fp = frame.as_ptr();
                        let is_hw = !(*fp).hw_frames_ctx.is_null()
                            || self.hw_pix_fmt.map(|f| frame.format == f).unwrap_or(false);
                        ((*fp).colorspace, (*fp).color_range, is_hw)
                    };

                    let mut sw_holder: Option<AVFrame> = None;
                    if is_hw_surface {
                        let mut sw_frame = AVFrame::new();
                        if let Err(e) = sw_frame.hwframe_transfer_data(&frame) {
                            if !self.hw_frame_decoded && !retried_sw {
                                retried_sw = true;
                                self.fallback_to_software()?;
                                continue;
                            }
                            return Err(MediaError::Decode {
                                path: self.path.clone(),
                                detail: format!("hwframe_transfer_data: {e}"),
                            });
                        }
                        self.hw_frame_decoded = true;
                        sw_holder = Some(sw_frame);
                    }

                    let cpu_frame = sw_holder.as_ref().unwrap_or(&frame);
                    let w = cpu_frame.width as u32;
                    let h = cpu_frame.height as u32;
                    let (eff_cs, eff_range) = unsafe {
                        let cp = cpu_frame.as_ptr();
                        let cs = if orig_cs != ffi::AVCOL_SPC_UNSPECIFIED {
                            orig_cs
                        } else {
                            (*cp).colorspace
                        };
                        let cr = if orig_range != ffi::AVCOL_RANGE_UNSPECIFIED {
                            orig_range
                        } else {
                            (*cp).color_range
                        };
                        (cs, cr)
                    };

                    let rgba = self.frame_to_rgba(cpu_frame, eff_cs, eff_range)?;
                    let rgba_arc = Arc::new(rgba);
                    if self.in_flight_rgba.len() < 16 {
                        self.in_flight_rgba.push(Arc::clone(&rgba_arc));
                    }
                    let decoded = DecodedRgbaFrame {
                        width: w,
                        height: h,
                        pts_sec,
                        rgba: rgba_arc,
                    };
                    self.last_frame = Some(decoded.clone());
                    return Ok(Some(decoded));
                }
                Err(RsmpegError::DecoderDrainError) => {
                    if self.eof {
                        return Ok(None);
                    }
                    let mut fed = false;
                    while let Some(pkt) = self.ictx.read_packet().map_err(|e| MediaError::Decode {
                        path: self.path.clone(),
                        detail: format!("read_packet: {e}"),
                    })? {
                        if pkt.stream_index as usize != self.stream_index {
                            continue;
                        }
                        if let Err(e) = self.dctx.send_packet(Some(&pkt)) {
                            if self.hw_device_name.is_some() && !self.hw_frame_decoded && !retried_sw {
                                retried_sw = true;
                                self.fallback_to_software()?;
                                fed = true;
                                break;
                            }
                            return Err(MediaError::Decode {
                                path: self.path.clone(),
                                detail: format!("send_packet: {e}"),
                            });
                        }
                        fed = true;
                        break;
                    }
                    if !fed {
                        self.eof = true;
                        let _ = self.dctx.send_packet(None);
                    }
                }
                Err(RsmpegError::DecoderFlushedError) => {
                    self.eof = true;
                    return Ok(None);
                }
                Err(e) => {
                    if self.hw_device_name.is_some() && !self.hw_frame_decoded && !retried_sw {
                        retried_sw = true;
                        self.fallback_to_software()?;
                        continue;
                    }
                    return Err(MediaError::Decode {
                        path: self.path.clone(),
                        detail: format!("receive_frame: {e}"),
                    });
                }
            }
        }
    }

    fn fetch(&mut self, requested_sec: f64, overflow: VideoOverflow) -> Result<Option<DecodedRgbaFrame>, MediaError> {
        let mut target = requested_sec.max(0.0);
        if let Some(dur) = self.duration_sec {
            if dur > 0.0 && target >= dur {
                match overflow {
                    VideoOverflow::Transparent => return Ok(None),
                    VideoOverflow::Loop => target %= dur,
                    VideoOverflow::Hold => target = (dur - 0.001).max(0.0),
                }
            }
        }

        // Fast path: already at or just past target (within 4 ms tolerance — accurate up to 120fps)
        if let Some(last) = &self.last_frame {
            if target < last.pts_sec - 0.005 || target > last.pts_sec + 1.5 {
                self.seek_to(target)?;
            } else if (target - last.pts_sec).abs() <= 0.004 {
                return Ok(Some(last.clone()));
            }
        } else if target > 0.5 {
            self.seek_to(target)?;
        }

        // Advance sequentially until we reach or cross `target`
        loop {
            if let Some(last) = &self.last_frame {
                if last.pts_sec >= target - 0.004 {
                    return Ok(Some(last.clone()));
                }
            }
            match self.decode_next()? {
                Some(frame) => {
                    if frame.pts_sec >= target - 0.004 {
                        return Ok(Some(frame));
                    }
                }
                None => {
                    // Reached EOF
                    return match overflow {
                        VideoOverflow::Transparent => Ok(None),
                        VideoOverflow::Hold => Ok(self.last_frame.clone()),
                        VideoOverflow::Loop => {
                            let dur = self
                                .last_frame
                                .as_ref()
                                .map(|f| f.pts_sec + 1.0 / 30.0)
                                .unwrap_or(1.0)
                                .max(0.033);
                            self.duration_sec = Some(dur);
                            let wrapped = requested_sec % dur;
                            self.seek_to(wrapped)?;
                            self.fetch(wrapped, VideoOverflow::Hold)
                        }
                    };
                }
            }
        }
    }
}

/// Thread-local pool of stateful in-process video decoders keyed by VideoAsset.id.
pub struct VideoDecoderPool {
    paths: HashMap<String, String>,
    decoders: HashMap<String, VideoStreamDecoder>,
    allow_hw_decode: bool,
}

impl VideoDecoderPool {
    pub fn new(assets: &[VideoAsset]) -> Self {
        Self::new_with_hw(assets, true)
    }

    pub fn new_with_hw(assets: &[VideoAsset], allow_hw_decode: bool) -> Self {
        let paths = assets.iter().map(|a| (a.id.clone(), a.path.clone())).collect();
        Self {
            paths,
            decoders: HashMap::new(),
            allow_hw_decode,
        }
    }

    pub fn fetch_frame(
        &mut self,
        asset_id: &str,
        source_time_sec: f64,
        overflow: VideoOverflow,
    ) -> Result<Option<DecodedRgbaFrame>, MediaError> {
        self.fetch_frame_for_stream(asset_id, asset_id, source_time_sec, overflow)
    }

    /// Fetches a frame using a dedicated per-stream decoder cursor (`stream_key`), so multiple
    /// layers referencing the same `asset_id` at different timestamps never seek-thrash each other.
    pub fn fetch_frame_for_stream(
        &mut self,
        stream_key: &str,
        asset_id: &str,
        source_time_sec: f64,
        overflow: VideoOverflow,
    ) -> Result<Option<DecodedRgbaFrame>, MediaError> {
        if !self.decoders.contains_key(stream_key) {
            let path = self.paths.get(asset_id).ok_or_else(|| MediaError::Decode {
                path: asset_id.into(),
                detail: "unknown video asset id".into(),
            })?;
            let dec = VideoStreamDecoder::open(path, self.allow_hw_decode)?;
            self.decoders.insert(stream_key.to_string(), dec);
        }
        self.decoders
            .get_mut(stream_key)
            .expect("decoder inserted")
            .fetch(source_time_sec, overflow)
    }

    /// Returns the active hardware decoder backend name (e.g. `"videotoolbox"`, `"cuda"`)
    /// once at least one hardware surface frame has been decoded for `asset_id`.
    pub fn active_hw_decoder(&self, asset_id: &str) -> Option<&'static str> {
        self.decoders.get(asset_id).and_then(|d| d.active_hw_decoder())
    }

    /// Returns how many full RGBA buffers have been heap-allocated for `asset_id` (proves zero-mmap reuse).
    pub fn buffer_alloc_count(&self, asset_id: &str) -> usize {
        self.decoders.get(asset_id).map(|d| d.buffer_allocs).unwrap_or(0)
    }
}
