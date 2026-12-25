//! In-process video + audio encoder via rsmpeg (hardware acceleration + auto software fallback + alpha formats + true frameKey dedup).

use std::ffi::CString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use framex_ir::{OutputSpec, VideoCodec};
use rsmpeg::avcodec::{AVCodec, AVCodecContext};
use rsmpeg::avformat::AVFormatContextOutput;
use rsmpeg::avutil::{AVDictionary, AVFrame, AVRational};
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use serde::{Deserialize, Serialize};

use crate::audio::{AudioStreamWriter, MixedAudio};
use crate::convert::{copy_packed_yuv_to_frame, DirectYuvFormat, DirectYuvFrame, FrameConverter};
use crate::probe::{resolve_encoder, MediaError, ResolvedEncoder};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodedOutputInfo {
    pub output_path: String,
    pub encoder: String,
    pub is_hardware: bool,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub alpha: bool,
}

pub struct VideoStreamEncoder {
    output_path: String,
    encoder_name: String,
    is_hardware: bool,
    width: u32,
    height: u32,
    alpha: bool,
    backend: EncoderBackend,
}

enum EncoderBackend {
    Ffmpeg(Box<FfmpegEncoderState>),
    Gif(Box<GifEncoderState>),
    Webp(Box<WebpEncoderState>),
}

struct FfmpegEncoderState {
    pix_fmt: ffi::AVPixelFormat,
    alpha: bool,
    has_crop: bool,
    octx: AVFormatContextOutput,
    video_stream_index: usize,
    video_ctx: AVCodecContext,
    video_frame: AVFrame,
    converter: FrameConverter,
    scratch_rgba: Vec<u8>,
    audio_writer: Option<AudioStreamWriter>,
    has_encoded_frame: bool,
}

struct GifEncoderState {
    width: u32,
    height: u32,
    alpha: bool,
    has_crop: bool,
    fps: f64,
    frame_idx: u64,
    emitted_cs: u64,
    speed: i32,
    encoder: gif::Encoder<BufWriter<File>>,
    pending_frame: Option<gif::Frame<'static>>,
    converter: FrameConverter,
    rgba_frame: Option<AVFrame>,
    scratch_rgba: Vec<u8>,
}

impl GifEncoderState {
    fn open(spec: &OutputSpec, target_w: u32, target_h: u32, fps: f64) -> Result<Self, MediaError> {
        let w16 = u16::try_from(target_w).map_err(|_| {
            MediaError::Convert(format!("GIF width exceeds 65535px: {target_w}"))
        })?;
        let h16 = u16::try_from(target_h).map_err(|_| {
            MediaError::Convert(format!("GIF height exceeds 65535px: {target_h}"))
        })?;
        let file = File::create(&spec.output_path)?;
        let bw = BufWriter::new(file);
        let mut encoder = gif::Encoder::new(bw, w16, h16, &[]).map_err(|e| MediaError::Ffmpeg {
            context: "gif::Encoder::new",
            detail: e.to_string(),
        })?;
        encoder
            .set_repeat(gif::Repeat::Infinite)
            .map_err(|e| MediaError::Ffmpeg {
                context: "gif::Encoder::set_repeat",
                detail: e.to_string(),
            })?;

        let speed = match spec.crf {
            Some(c) if c <= 12 => 5,
            Some(c) if c >= 30 => 20,
            _ => 10,
        };
        let converter = FrameConverter::new(target_w, target_h, ffi::AV_PIX_FMT_RGBA, spec.crop);
        Ok(Self {
            width: target_w,
            height: target_h,
            alpha: spec.alpha,
            has_crop: spec.crop.is_some(),
            fps: fps.max(0.1),
            frame_idx: 0,
            emitted_cs: 0,
            speed,
            encoder,
            pending_frame: None,
            converter,
            rgba_frame: None,
            scratch_rgba: vec![0u8; (target_w as usize) * (target_h as usize) * 4],
        })
    }

    fn next_delay_cs(&mut self) -> u16 {
        self.frame_idx += 1;
        let target_cs = ((self.frame_idx as f64) * 100.0 / self.fps).round() as u64;
        let delta = target_cs.saturating_sub(self.emitted_cs).clamp(1, 65_535);
        self.emitted_cs += delta;
        delta as u16
    }

    fn flush_pending(&mut self) -> Result<(), MediaError> {
        if let Some(frame) = self.pending_frame.take() {
            self.encoder
                .write_frame(&frame)
                .map_err(|e| MediaError::Ffmpeg {
                    context: "gif::Encoder::write_frame",
                    detail: e.to_string(),
                })?;
        }
        Ok(())
    }

    fn encode_rgba(
        &mut self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        rgba_is_straight: bool,
    ) -> Result<(), MediaError> {
        self.flush_pending()?;

        copy_or_scale_rgba(
            rgba,
            src_w,
            src_h,
            self.width,
            self.height,
            self.has_crop,
            &mut self.converter,
            &mut self.rgba_frame,
            &mut self.scratch_rgba,
        )?;

        normalize_rgba_alpha(&mut self.scratch_rgba, self.alpha, rgba_is_straight);

        let delay_cs = self.next_delay_cs();
        let mut gframe = gif::Frame::from_rgba_speed(
            self.width as u16,
            self.height as u16,
            &mut self.scratch_rgba,
            self.speed,
        );
        gframe.delay = delay_cs;
        gframe.dispose = if self.alpha {
            gif::DisposalMethod::Background
        } else {
            gif::DisposalMethod::Any
        };
        self.pending_frame = Some(gframe);
        Ok(())
    }

    fn repeat_last_frame(&mut self) -> Result<(), MediaError> {
        if self.pending_frame.is_none() {
            return Err(MediaError::Ffmpeg {
                context: "gif repeat_last_frame",
                detail: "no preceding frame available to repeat".into(),
            });
        }
        let step_cs = self.next_delay_cs();
        let pending = self.pending_frame.as_mut().expect("checked pending_frame");
        if pending.delay.saturating_add(step_cs) <= 60_000 {
            pending.delay += step_cs;
            return Ok(());
        }
        // Delay approaching u16 limit: emit current frame and start a fresh hold interval
        self.encoder
            .write_frame(pending)
            .map_err(|e| MediaError::Ffmpeg {
                context: "gif::Encoder::write_frame (repeat)",
                detail: e.to_string(),
            })?;
        pending.delay = step_cs;
        Ok(())
    }

    fn finish(mut self) -> Result<(), MediaError> {
        self.flush_pending()?;
        let mut bw = self.encoder.into_inner().map_err(|e| MediaError::Ffmpeg {
            context: "gif::Encoder::into_inner",
            detail: e.to_string(),
        })?;
        bw.flush()?;
        Ok(())
    }
}

fn copy_or_scale_rgba(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    has_crop: bool,
    converter: &mut FrameConverter,
    rgba_frame: &mut Option<AVFrame>,
    scratch_rgba: &mut Vec<u8>,
) -> Result<(), MediaError> {
    let needed = (dst_w as usize) * (dst_h as usize) * 4;
    if scratch_rgba.len() != needed {
        scratch_rgba.resize(needed, 0);
    }

    if !has_crop && src_w == dst_w && src_h == dst_h {
        if rgba.len() < needed {
            return Err(MediaError::Convert(format!(
                "RGBA input too small: got {}, need {needed}",
                rgba.len()
            )));
        }
        scratch_rgba.copy_from_slice(&rgba[..needed]);
        return Ok(());
    }

    if rgba_frame.is_none() {
        let mut f = AVFrame::new();
        f.set_width(dst_w as i32);
        f.set_height(dst_h as i32);
        f.set_format(ffi::AV_PIX_FMT_RGBA);
        f.alloc_buffer().map_err(|e| MediaError::Ffmpeg {
            context: "rgba_frame.alloc_buffer",
            detail: e.to_string(),
        })?;
        *rgba_frame = Some(f);
    }
    let frame = rgba_frame.as_mut().unwrap();
    frame.make_writable().map_err(|e| MediaError::Ffmpeg {
        context: "rgba_frame.make_writable",
        detail: e.to_string(),
    })?;
    converter.convert_into(rgba, src_w, src_h, frame)?;
    let row_bytes = (dst_w as usize) * 4;
    unsafe {
        let ptr = frame.as_ptr();
        let stride = (*ptr).linesize[0] as usize;
        let data = (*ptr).data[0];
        for row in 0..(dst_h as usize) {
            let src_row = std::slice::from_raw_parts(data.add(row * stride), row_bytes);
            scratch_rgba[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src_row);
        }
    }
    Ok(())
}

/// Normalizes RGBA8888 pixel buffer alpha representation in-place to match encoder expectations:
/// - `want_alpha == true`: ensures straight (non-premultiplied) RGBA.
/// - `want_alpha == false`: ensures opaque RGB premultiplied/composited over black with `a = 255`.
pub(crate) fn normalize_rgba_alpha(rgba: &mut [u8], want_alpha: bool, input_is_straight: bool) {
    match (want_alpha, input_is_straight) {
        (true, true) => {}
        (true, false) => {
            for px in rgba.chunks_exact_mut(4) {
                let a = px[3];
                if a == 0 {
                    px[0] = 0;
                    px[1] = 0;
                    px[2] = 0;
                } else if a < 255 {
                    let a16 = a as u16;
                    let half = a16 / 2;
                    px[0] = (((px[0] as u16) * 255 + half) / a16).min(255) as u8;
                    px[1] = (((px[1] as u16) * 255 + half) / a16).min(255) as u8;
                    px[2] = (((px[2] as u16) * 255 + half) / a16).min(255) as u8;
                }
            }
        }
        (false, true) => {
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
                px[3] = 255;
            }
        }
        (false, false) => {
            for px in rgba.chunks_exact_mut(4) {
                px[3] = 255;
            }
        }
    }
}

struct WebpEncoderState {
    output_path: String,
    width: u32,
    height: u32,
    fps: f64,
    alpha: bool,
    has_crop: bool,
    encoder: webp_lossy::AnimationEncoder,
    frame_count: u64,
    last_ts_ms: u32,
    converter: FrameConverter,
    rgba_frame: Option<AVFrame>,
    scratch_rgba: Vec<u8>,
}

impl WebpEncoderState {
    fn open(spec: &OutputSpec, target_w: u32, target_h: u32, fps: f64) -> Result<Self, MediaError> {
        let lossless = spec.crf == Some(0);
        let quality = match spec.crf {
            Some(crf) => (100.0 - (crf.min(51) as f32) * (100.0 / 51.0)).clamp(1.0, 100.0),
            None => 80.0,
        };
        let method = match spec.preset.as_deref() {
            Some("ultrafast" | "superfast" | "veryfast") => 1,
            Some("slow" | "slower" | "veryslow") => 4,
            _ => 2,
        };
        let cfg = webp_lossy::Config::new(quality).with_method(method);
        let mut anim_cfg = webp_lossy::AnimationConfig::default();
        anim_cfg.loop_count = 0;
        anim_cfg.frames = if lossless {
            webp_lossy::FrameKind::Lossless
        } else {
            webp_lossy::FrameKind::Lossy
        };
        let encoder =
            webp_lossy::AnimationEncoder::new(target_w, target_h, cfg, anim_cfg).map_err(|e| {
                MediaError::Ffmpeg {
                    context: "webp_lossy::AnimationEncoder::new",
                    detail: e.to_string(),
                }
            })?;
        let converter = FrameConverter::new(target_w, target_h, ffi::AV_PIX_FMT_RGBA, spec.crop);
        Ok(Self {
            output_path: spec.output_path.clone(),
            width: target_w,
            height: target_h,
            fps: fps.max(0.1),
            alpha: spec.alpha,
            has_crop: spec.crop.is_some(),
            encoder,
            frame_count: 0,
            last_ts_ms: 0,
            converter,
            rgba_frame: None,
            scratch_rgba: vec![0u8; (target_w as usize) * (target_h as usize) * 4],
        })
    }

    fn encode_rgba(
        &mut self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        rgba_is_straight: bool,
    ) -> Result<(), MediaError> {
        copy_or_scale_rgba(
            rgba,
            src_w,
            src_h,
            self.width,
            self.height,
            self.has_crop,
            &mut self.converter,
            &mut self.rgba_frame,
            &mut self.scratch_rgba,
        )?;

        normalize_rgba_alpha(&mut self.scratch_rgba, self.alpha, rgba_is_straight);

        let mut ts_ms = ((self.frame_count as f64) * 1000.0 / self.fps).round() as u32;
        if self.frame_count > 0 {
            ts_ms = ts_ms.max(self.last_ts_ms.saturating_add(1));
        }
        self.encoder
            .add_frame(&self.scratch_rgba, ts_ms)
            .map_err(|e| MediaError::Ffmpeg {
                context: "webp_lossy::AnimationEncoder::add_frame",
                detail: e.to_string(),
            })?;
        self.last_ts_ms = ts_ms;
        self.frame_count += 1;
        Ok(())
    }

    fn repeat_last_frame(&mut self) -> Result<(), MediaError> {
        if self.frame_count == 0 {
            return Err(MediaError::Ffmpeg {
                context: "webp repeat_last_frame",
                detail: "no preceding frame available to repeat".into(),
            });
        }
        // Advancing frame_count automatically extends the previous ANMF frame's duration on next add_frame / finish_at.
        self.frame_count += 1;
        Ok(())
    }

    fn finish(self) -> Result<(), MediaError> {
        let end_ms = (((self.frame_count as f64) * 1000.0 / self.fps).round() as u32)
            .max(self.last_ts_ms.saturating_add(1));
        let bytes = self.encoder.finish_at(end_ms).map_err(|e| MediaError::Ffmpeg {
            context: "webp_lossy::AnimationEncoder::finish_at",
            detail: e.to_string(),
        })?;
        fs::write(&self.output_path, &bytes)?;
        Ok(())
    }
}

impl VideoStreamEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        spec: &OutputSpec,
        src_width: u32,
        src_height: u32,
        fps: f64,
        threads: i32,
        faststart: bool,
        with_audio: bool,
        chunk_boundary_hints: bool,
    ) -> Result<Self, MediaError> {
        if let Some(parent) = Path::new(&spec.output_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let target_w = spec
            .width
            .unwrap_or_else(|| spec.crop.map(|c| c.width).unwrap_or(src_width));
        let target_h = spec
            .height
            .unwrap_or_else(|| spec.crop.map(|c| c.height).unwrap_or(src_height));

        if spec.codec == VideoCodec::Gif {
            let gif_state = GifEncoderState::open(spec, target_w, target_h, fps)?;
            return Ok(Self {
                output_path: spec.output_path.clone(),
                encoder_name: "gif".to_string(),
                is_hardware: false,
                width: target_w,
                height: target_h,
                alpha: spec.alpha,
                backend: EncoderBackend::Gif(Box::new(gif_state)),
            });
        }
        if spec.codec == VideoCodec::Webp {
            let webp_state = WebpEncoderState::open(spec, target_w, target_h, fps)?;
            return Ok(Self {
                output_path: spec.output_path.clone(),
                encoder_name: "webp".to_string(),
                is_hardware: false,
                width: target_w,
                height: target_h,
                alpha: spec.alpha,
                backend: EncoderBackend::Webp(Box::new(webp_state)),
            });
        }

        let resolved = resolve_encoder(spec.codec, &spec.encoder, spec.alpha)?;
        let cpath = CString::new(spec.output_path.as_str()).map_err(|_| MediaError::Ffmpeg {
            context: "output_path",
            detail: format!("invalid output path: {}", spec.output_path),
        })?;
        let mut octx = AVFormatContextOutput::create(&cpath).map_err(|e| MediaError::Ffmpeg {
            context: "AVFormatContextOutput::create",
            detail: e.to_string(),
        })?;

        let global_hdr = (octx.oformat().flags & ffi::AVFMT_GLOBALHEADER as i32) != 0;
        let (video_ctx, used_name, used_pix_fmt, is_hw) = open_video_codec_with_fallback(
            &resolved,
            spec,
            target_w,
            target_h,
            fps,
            threads,
            global_hdr,
            chunk_boundary_hints,
        )?;

        let video_stream_index = {
            let mut vstream = octx.new_stream();
            vstream.set_codecpar(video_ctx.extract_codecpar());
            // Tag H.265 as `hvc1` for QuickTime/Safari/macOS compatibility
            if spec.codec == VideoCodec::H265 {
                unsafe {
                    (*vstream.codecpar_mut().as_mut_ptr()).codec_tag = u32::from_le_bytes(*b"hvc1");
                }
            }
            if spec.codec == VideoCodec::Vp9 && spec.alpha {
                // Sets WebM/Matroska AlphaMode=1 so browsers & libvpx-vp9 decode BlockAdditional alpha planes
                vstream.set_metadata(Some(AVDictionary::new(c"alpha_mode", c"1", 0)));
            }
            vstream.set_time_base(video_ctx.time_base);
            vstream.set_avg_frame_rate(video_ctx.framerate);
            vstream.index as usize
        };

        let audio_writer = if with_audio && AudioStreamWriter::supports_audio(spec.codec) {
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
        if faststart && spec.output_path.to_ascii_lowercase().ends_with(".mp4") {
            mux_opts = Some(AVDictionary::new(c"movflags", c"+faststart", 0));
        }
        octx.write_header(&mut mux_opts)
            .map_err(|e| MediaError::Ffmpeg {
                context: "write_header",
                detail: e.to_string(),
            })?;

        let is_rgb_fmt = matches!(
            used_pix_fmt,
            ffi::AV_PIX_FMT_RGBA | ffi::AV_PIX_FMT_BGRA | ffi::AV_PIX_FMT_RGB24 | ffi::AV_PIX_FMT_BGR24
        );
        let mut video_frame = AVFrame::new();
        video_frame.set_width(target_w as i32);
        video_frame.set_height(target_h as i32);
        video_frame.set_format(used_pix_fmt);
        unsafe {
            let f = video_frame.as_mut_ptr();
            if is_rgb_fmt {
                (*f).colorspace = ffi::AVCOL_SPC_RGB;
                (*f).color_primaries = ffi::AVCOL_PRI_BT709;
                (*f).color_trc = ffi::AVCOL_TRC_IEC61966_2_1;
                (*f).color_range = ffi::AVCOL_RANGE_JPEG;
            } else {
                (*f).colorspace = ffi::AVCOL_SPC_BT709;
                (*f).color_primaries = ffi::AVCOL_PRI_BT709;
                (*f).color_trc = ffi::AVCOL_TRC_BT709;
                (*f).color_range = ffi::AVCOL_RANGE_MPEG;
            }
        }
        video_frame.alloc_buffer().map_err(|e| MediaError::Ffmpeg {
            context: "video_frame.alloc_buffer",
            detail: e.to_string(),
        })?;

        let converter = FrameConverter::new(target_w, target_h, used_pix_fmt, spec.crop);

        Ok(Self {
            output_path: spec.output_path.clone(),
            encoder_name: used_name,
            is_hardware: is_hw,
            width: target_w,
            height: target_h,
            alpha: spec.alpha,
            backend: EncoderBackend::Ffmpeg(Box::new(FfmpegEncoderState {
                pix_fmt: used_pix_fmt,
                alpha: spec.alpha,
                has_crop: spec.crop.is_some(),
                octx,
                video_stream_index,
                video_ctx,
                video_frame,
                converter,
                scratch_rgba: Vec::new(),
                audio_writer,
                has_encoded_frame: false,
            })),
        })
    }

    pub fn encoder_name(&self) -> &str {
        &self.encoder_name
    }

    pub fn is_hardware(&self) -> bool {
        self.is_hardware
    }

    /// Returns the `DirectYuvFormat` accepted directly from render worker threads when no crop/scale/alpha is required.
    pub fn direct_yuv_format(&self, src_w: u32, src_h: u32) -> Option<DirectYuvFormat> {
        let EncoderBackend::Ffmpeg(ff) = &self.backend else {
            return None;
        };
        if ff.has_crop
            || self.alpha
            || self.width != src_w
            || self.height != src_h
            || src_w % 2 != 0
            || src_h % 2 != 0
        {
            return None;
        }
        DirectYuvFormat::from_pix_fmt(ff.pix_fmt)
    }

    /// Zero-copy fast path: submits a worker-populated `DirectYuvFrame` directly to `avcodec_send_frame`
    /// with zero intermediate pixel memcpy, while retaining an atomic `AVBufferRef` reference for `repeat_last_frame`.
    pub fn encode_direct_frame(
        &mut self,
        pts: i64,
        frame: &mut DirectYuvFrame,
    ) -> Result<(), MediaError> {
        let EncoderBackend::Ffmpeg(ff) = &mut self.backend else {
            return Err(MediaError::Convert(
                "GIF/WebP encoder does not accept DirectYuvFrame".into(),
            ));
        };
        if frame.width() != self.width
            || frame.height() != self.height
            || frame.format().to_pix_fmt() != ff.pix_fmt
        {
            return Err(MediaError::Convert(format!(
                "DirectYuvFrame mismatch: encoder expects {}x{} fmt={}, got {}x{} fmt={}",
                self.width,
                self.height,
                ff.pix_fmt,
                frame.width(),
                frame.height(),
                frame.format().to_pix_fmt()
            )));
        }
        frame.inner.set_pts(pts);
        ff.video_ctx
            .send_frame(Some(&frame.inner))
            .map_err(|e| MediaError::Ffmpeg {
                context: "video send_frame (zero-copy AVFrame)",
                detail: e.to_string(),
            })?;
        // Retain a zero-copy atomic AVBufferRef in `ff.video_frame` so `repeat_last_frame` works seamlessly.
        unsafe {
            ffi::av_frame_unref(ff.video_frame.as_mut_ptr());
            let rc = ffi::av_frame_ref(ff.video_frame.as_mut_ptr(), frame.inner.as_ptr());
            if rc < 0 {
                return Err(MediaError::Ffmpeg {
                    context: "av_frame_ref (retain last frame)",
                    detail: format!("FFmpeg error code {rc}"),
                });
            }
        }
        ff.has_encoded_frame = true;
        ff.drain_video_packets()
    }

    /// Fast path: encodes a tightly packed NV12 or YUV420P buffer already converted via SIMD on a worker thread.
    pub fn encode_prebuilt_yuv(&mut self, pts: i64, packed_yuv: &[u8]) -> Result<(), MediaError> {
        let EncoderBackend::Ffmpeg(ff) = &mut self.backend else {
            return Err(MediaError::Convert(
                "GIF/WebP encoder does not accept prebuilt YUV".into(),
            ));
        };
        let fmt = DirectYuvFormat::from_pix_fmt(ff.pix_fmt).ok_or_else(|| {
            MediaError::Convert("encoder pixel format does not support direct prebuilt YUV".into())
        })?;
        ff.video_frame
            .make_writable()
            .map_err(|e| MediaError::Ffmpeg {
                context: "video_frame.make_writable",
                detail: e.to_string(),
            })?;
        copy_packed_yuv_to_frame(packed_yuv, self.width, self.height, fmt, &mut ff.video_frame)?;
        ff.video_frame.set_pts(pts);
        ff.video_ctx
            .send_frame(Some(&ff.video_frame))
            .map_err(|e| MediaError::Ffmpeg {
                context: "video send_frame (direct yuv)",
                detail: e.to_string(),
            })?;
        ff.has_encoded_frame = true;
        ff.drain_video_packets()
    }

    /// Converts RGBA directly into the encoder's pixel format (YUV/YUVA/BGRA/GIF/WebP) and encodes it.
    /// `rgba_is_straight` must be `true` when the buffer was read with `AlphaType::Unpremul`
    /// and `false` when premultiplied (`AlphaType::Premul`).
    pub fn encode_rgba(
        &mut self,
        pts: i64,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        rgba_is_straight: bool,
    ) -> Result<(), MediaError> {
        match &mut self.backend {
            EncoderBackend::Gif(gif_state) => {
                gif_state.encode_rgba(rgba, src_w, src_h, rgba_is_straight)
            }
            EncoderBackend::Webp(webp_state) => {
                webp_state.encode_rgba(rgba, src_w, src_h, rgba_is_straight)
            }
            EncoderBackend::Ffmpeg(ff) => {
                ff.video_frame
                    .make_writable()
                    .map_err(|e| MediaError::Ffmpeg {
                        context: "video_frame.make_writable",
                        detail: e.to_string(),
                    })?;
                if ff.alpha != rgba_is_straight {
                    let needed = (src_w as usize) * (src_h as usize) * 4;
                    if rgba.len() < needed {
                        return Err(MediaError::Convert(format!(
                            "RGBA input too small: got {}, need {needed}",
                            rgba.len()
                        )));
                    }
                    if ff.scratch_rgba.len() != needed {
                        ff.scratch_rgba.resize(needed, 0);
                    }
                    ff.scratch_rgba.copy_from_slice(&rgba[..needed]);
                    normalize_rgba_alpha(&mut ff.scratch_rgba, ff.alpha, rgba_is_straight);
                    ff.converter
                        .convert_into(&ff.scratch_rgba, src_w, src_h, &mut ff.video_frame)?;
                } else {
                    ff.converter
                        .convert_into(rgba, src_w, src_h, &mut ff.video_frame)?;
                }
                ff.video_frame.set_pts(pts);
                ff.video_ctx
                    .send_frame(Some(&ff.video_frame))
                    .map_err(|e| MediaError::Ffmpeg {
                        context: "video send_frame",
                        detail: e.to_string(),
                    })?;
                ff.has_encoded_frame = true;
                ff.drain_video_packets()
            }
        }
    }

    /// True `frameKey` dedup: skips BOTH Skia rasterization AND pixel conversion by resending the
    /// already-populated frame (or extending GIF frame delay with zero extra bytes!).
    pub fn repeat_last_frame(&mut self, pts: i64) -> Result<(), MediaError> {
        match &mut self.backend {
            EncoderBackend::Gif(gif_state) => gif_state.repeat_last_frame(),
            EncoderBackend::Webp(webp_state) => webp_state.repeat_last_frame(),
            EncoderBackend::Ffmpeg(ff) => {
                if !ff.has_encoded_frame {
                    return Err(MediaError::Ffmpeg {
                        context: "repeat_last_frame",
                        detail: "no preceding frame available to repeat".into(),
                    });
                }
                ff.video_frame.set_pts(pts);
                ff.video_ctx
                    .send_frame(Some(&ff.video_frame))
                    .map_err(|e| MediaError::Ffmpeg {
                        context: "video repeat send_frame",
                        detail: e.to_string(),
                    })?;
                ff.drain_video_packets()
            }
        }
    }

    pub fn finish(self, audio: Option<&MixedAudio>) -> Result<EncodedOutputInfo, MediaError> {
        match self.backend {
            EncoderBackend::Gif(gif_state) => {
                gif_state.finish()?;
            }
            EncoderBackend::Webp(webp_state) => {
                webp_state.finish()?;
            }
            EncoderBackend::Ffmpeg(mut ff) => {
                ff.video_ctx
                    .send_frame(None)
                    .map_err(|e| MediaError::Ffmpeg {
                        context: "video flush",
                        detail: e.to_string(),
                    })?;
                ff.drain_video_packets()?;

                if let (Some(mut aw), Some(mixed)) = (ff.audio_writer.take(), audio) {
                    aw.write_all(&mut ff.octx, mixed)?;
                }

                ff.octx.write_trailer().map_err(|e| MediaError::Ffmpeg {
                    context: "write_trailer",
                    detail: e.to_string(),
                })?;
                drop(ff.octx);
            }
        }

        let bytes = fs::metadata(&self.output_path)?.len();
        Ok(EncodedOutputInfo {
            output_path: self.output_path,
            encoder: self.encoder_name,
            is_hardware: self.is_hardware,
            width: self.width,
            height: self.height,
            bytes,
            alpha: self.alpha,
        })
    }
}

impl FfmpegEncoderState {
    fn drain_video_packets(&mut self) -> Result<(), MediaError> {
        let enc_tb = self.video_ctx.time_base;
        let st_tb = self.octx.streams()[self.video_stream_index].time_base;
        loop {
            match self.video_ctx.receive_packet() {
                Ok(mut pkt) => {
                    pkt.set_stream_index(self.video_stream_index as i32);
                    pkt.rescale_ts(enc_tb, st_tb);
                    self.octx
                        .interleaved_write_frame(&mut pkt)
                        .map_err(|e| MediaError::Ffmpeg {
                            context: "interleaved_write_frame video",
                            detail: e.to_string(),
                        })?;
                }
                Err(RsmpegError::EncoderDrainError) | Err(RsmpegError::EncoderFlushedError) => break,
                Err(e) => {
                    return Err(MediaError::Ffmpeg {
                        context: "video receive_packet",
                        detail: e.to_string(),
                    })
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn open_video_codec_with_fallback(
    resolved: &ResolvedEncoder,
    spec: &OutputSpec,
    width: u32,
    height: u32,
    fps: f64,
    threads: i32,
    global_hdr: bool,
    chunk_boundary_hints: bool,
) -> Result<(AVCodecContext, String, ffi::AVPixelFormat, bool), MediaError> {
    match try_open_video_codec(
        &resolved.name,
        resolved.pix_fmt,
        spec,
        width,
        height,
        fps,
        threads,
        global_hdr,
        chunk_boundary_hints,
    ) {
        Ok(ctx) => Ok((ctx, resolved.name.clone(), resolved.pix_fmt, resolved.is_hardware)),
        Err(hw_err) => {
            if let Some(sw_name) = &resolved.fallback_software {
                let sw_fmt = ffi::AV_PIX_FMT_YUV420P;
                let ctx = try_open_video_codec(
                    sw_name,
                    sw_fmt,
                    spec,
                    width,
                    height,
                    fps,
                    threads,
                    global_hdr,
                    chunk_boundary_hints,
                )?;
                Ok((ctx, sw_name.clone(), sw_fmt, false))
            } else {
                Err(hw_err)
            }
        }
    }
}

/// Express fps accurately as integer rational (including exact NTSC 23.976 / 29.97 / 59.94).
pub(crate) fn fps_to_time_base(fps: f64) -> AVRational {
    if (fps - 24000.0 / 1001.0).abs() < 1e-3 {
        AVRational { num: 1001, den: 24000 }
    } else if (fps - 30000.0 / 1001.0).abs() < 1e-3 {
        AVRational { num: 1001, den: 30000 }
    } else if (fps - 60000.0 / 1001.0).abs() < 1e-3 {
        AVRational { num: 1001, den: 60000 }
    } else if (fps - fps.round()).abs() < 1e-4 {
        AVRational {
            num: 1,
            den: fps.round().max(1.0) as i32,
        }
    } else {
        AVRational {
            num: 1000,
            den: (fps * 1000.0).round().max(1.0) as i32,
        }
    }
}

/// Safely calls `avcodec_open2` taking raw ownership of `AVDictionary` BEFORE FFI.
/// Works around an `rsmpeg 0.18` double-free bug where `AVCodecContext::open(Some(dict))` drops the
/// pre-call dictionary pointer if `avcodec_open2` modifies/frees it and then returns an error
/// (e.g. VideoToolbox `-12903` on small resolutions before falling back to libx264).
fn open_codec_safely(ctx: &mut AVCodecContext, opts: Option<AVDictionary>) -> Result<(), i32> {
    let mut dict_ptr: *mut ffi::AVDictionary = opts
        .map(|d| d.into_raw().as_ptr())
        .unwrap_or(std::ptr::null_mut());
    let ret = unsafe { ffi::avcodec_open2(ctx.as_mut_ptr(), std::ptr::null(), &mut dict_ptr) };
    if !dict_ptr.is_null() {
        unsafe {
            ffi::av_dict_free(&mut dict_ptr);
        }
    }
    if ret < 0 {
        Err(ret)
    } else {
        Ok(())
    }
}

fn default_target_bitrate(width: u32, height: u32) -> u64 {
    let pixels = (width as u64) * (height as u64);
    if pixels >= 3840 * 2160 {
        18_000_000
    } else if pixels >= 2560 * 1440 {
        12_000_000
    } else if pixels >= 1920 * 1080 {
        8_000_000
    } else if pixels >= 1280 * 720 {
        5_000_000
    } else {
        3_000_000
    }
}

/// Maps standard x264 CRF (0..=51, default ~23) to a calibrated bitrate when a hardware encoder
/// (e.g. Intel macOS VideoToolbox) does not support constant-quality QSCALE mode.
fn crf_to_calibrated_bitrate(crf: u32, base_bitrate: u64) -> u64 {
    let delta = 23.0 - (crf.min(51) as f64);
    let factor = 2.0_f64.powf(delta / 6.0);
    ((base_bitrate as f64) * factor).round().clamp(300_000.0, 120_000_000.0) as u64
}

#[allow(clippy::too_many_arguments)]
fn try_open_video_codec(
    name: &str,
    pix_fmt: ffi::AVPixelFormat,
    spec: &OutputSpec,
    width: u32,
    height: u32,
    fps: f64,
    threads: i32,
    global_hdr: bool,
    chunk_boundary_hints: bool,
) -> Result<AVCodecContext, MediaError> {
    let res = try_open_video_codec_inner(
        name,
        pix_fmt,
        spec,
        width,
        height,
        fps,
        threads,
        global_hdr,
        chunk_boundary_hints,
        true,
    );
    // On Intel macOS, VideoToolbox rejects constant-quality QSCALE (-22) while hardware ABR works;
    // retry VideoToolbox with CRF-calibrated bitrate before falling back to software.
    if res.is_err() && spec.crf.is_some() && name.ends_with("_videotoolbox") {
        return try_open_video_codec_inner(
            name,
            pix_fmt,
            spec,
            width,
            height,
            fps,
            threads,
            global_hdr,
            chunk_boundary_hints,
            false,
        );
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn try_open_video_codec_inner(
    name: &str,
    pix_fmt: ffi::AVPixelFormat,
    spec: &OutputSpec,
    width: u32,
    height: u32,
    fps: f64,
    threads: i32,
    global_hdr: bool,
    chunk_boundary_hints: bool,
    allow_vt_qscale: bool,
) -> Result<AVCodecContext, MediaError> {
    let cname = CString::new(name).unwrap();
    let codec = AVCodec::find_encoder_by_name(&cname)
        .ok_or_else(|| MediaError::CodecUnavailable(name.to_string()))?;

    let mut ctx = AVCodecContext::new(&codec);
    ctx.set_width(width as i32);
    ctx.set_height(height as i32);
    ctx.set_pix_fmt(pix_fmt);

    let tb = fps_to_time_base(fps);
    ctx.set_time_base(tb);
    ctx.set_framerate(AVRational { num: tb.den, den: tb.num });
    ctx.set_gop_size(spec.gop.unwrap_or(30) as i32);

    let is_rgb_fmt = matches!(
        pix_fmt,
        ffi::AV_PIX_FMT_RGBA | ffi::AV_PIX_FMT_BGRA | ffi::AV_PIX_FMT_RGB24 | ffi::AV_PIX_FMT_BGR24
    );
    unsafe {
        let p = ctx.as_mut_ptr();
        (*p).thread_count = threads;
        if is_rgb_fmt {
            (*p).colorspace = ffi::AVCOL_SPC_RGB;
            (*p).color_primaries = ffi::AVCOL_PRI_BT709;
            (*p).color_trc = ffi::AVCOL_TRC_IEC61966_2_1;
            (*p).color_range = ffi::AVCOL_RANGE_JPEG;
        } else {
            (*p).colorspace = ffi::AVCOL_SPC_BT709;
            (*p).color_primaries = ffi::AVCOL_PRI_BT709;
            (*p).color_trc = ffi::AVCOL_TRC_BT709;
            (*p).color_range = ffi::AVCOL_RANGE_MPEG;
        }
    }

    if global_hdr {
        ctx.set_flags(ctx.flags | ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32);
    }

    let mut opts: Option<AVDictionary> = None;
    let mut set_opt = |k: &str, v: &str| {
        let ck = CString::new(k).unwrap();
        let cv = CString::new(v).unwrap();
        opts = Some(match opts.take() {
            Some(d) => d.set(&ck, &cv, 0),
            None => AVDictionary::new(&ck, &cv, 0),
        });
    };

    let default_bitrate = default_target_bitrate(width, height);

    if name == "h264_videotoolbox" {
        if let Some(crf) = spec.crf {
            if allow_vt_qscale {
                let q = ((51 - crf.min(51)) * 100 / 51).clamp(1, 100) as i32;
                ctx.set_flags(ctx.flags | ffi::AV_CODEC_FLAG_QSCALE as i32);
                unsafe {
                    (*ctx.as_mut_ptr()).global_quality = q * ffi::FF_QP2LAMBDA as i32;
                }
            } else {
                ctx.set_bit_rate(crf_to_calibrated_bitrate(crf, default_bitrate) as i64);
            }
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
        }
        set_opt("profile", "high");
        set_opt("prio_speed", "1");
        if chunk_boundary_hints {
            set_opt("frames_before", "1");
            set_opt("frames_after", "1");
        }
    } else if name == "hevc_videotoolbox" {
        if let Some(crf) = spec.crf {
            if allow_vt_qscale {
                let q = ((51 - crf.min(51)) * 100 / 51).clamp(1, 100) as i32;
                ctx.set_flags(ctx.flags | ffi::AV_CODEC_FLAG_QSCALE as i32);
                unsafe {
                    (*ctx.as_mut_ptr()).global_quality = q * ffi::FF_QP2LAMBDA as i32;
                }
            } else {
                ctx.set_bit_rate(crf_to_calibrated_bitrate(crf, default_bitrate * 3 / 4) as i64);
            }
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate * 3 / 4) as i64);
        }
        set_opt("prio_speed", "1");
        if chunk_boundary_hints {
            set_opt("frames_before", "1");
            set_opt("frames_after", "1");
        }
    } else if name == "libx264" {
        let preset = spec.preset.as_deref().unwrap_or("fast");
        set_opt("preset", preset);
        set_opt("profile", "high");
        if let Some(crf) = spec.crf {
            set_opt("crf", &crf.to_string());
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
        }
    } else if name == "libx265" {
        let preset = spec.preset.as_deref().unwrap_or("fast");
        set_opt("preset", preset);
        if let Some(crf) = spec.crf {
            set_opt("crf", &crf.to_string());
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate * 3 / 4) as i64);
        }
    } else if name == "libvpx-vp9" {
        if let Some(crf) = spec.crf {
            ctx.set_bit_rate(0);
            set_opt("crf", &crf.min(63).to_string());
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(if spec.alpha { 6_000_000 } else { default_bitrate }) as i64);
        }
        set_opt("deadline", "realtime");
        set_opt("cpu-used", "6");
        set_opt("row-mt", "1");
        if spec.alpha {
            // Critical: prevents VP9 alternate reference frames from corrupting transparency
            set_opt("auto-alt-ref", "0");
        }
    } else if name == "prores_ks" {
        set_opt("profile", "4"); // 4444
        if spec.alpha {
            set_opt("alpha_bits", "16");
        }
        set_opt("qscale", "4");
    } else if name.ends_with("_nvenc") {
        set_opt("preset", spec.preset.as_deref().unwrap_or("p4"));
        if let Some(crf) = spec.crf {
            ctx.set_bit_rate(0);
            set_opt("rc", "vbr");
            set_opt("cq", &crf.min(51).to_string());
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
        }
    } else if name.ends_with("_qsv") {
        if let Some(crf) = spec.crf {
            set_opt("global_quality", &crf.min(51).to_string());
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
        }
    } else if name.ends_with("_amf") {
        if let Some(crf) = spec.crf {
            let qp = crf.min(51).to_string();
            set_opt("rc", "cqp");
            set_opt("qp_i", &qp);
            set_opt("qp_p", &qp);
            set_opt("qp_b", &qp);
        } else {
            ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
        }
    } else if let Some(crf) = spec.crf {
        ctx.set_bit_rate(crf_to_calibrated_bitrate(crf, default_bitrate) as i64);
    } else {
        ctx.set_bit_rate(spec.bitrate.unwrap_or(default_bitrate) as i64);
    }

    open_codec_safely(&mut ctx, opts).map_err(|rc| MediaError::Ffmpeg {
        context: "codec_ctx.open",
        detail: format!("encoder '{name}': avcodec_open2 failed with error code {rc}"),
    })?;
    Ok(ctx)
}
