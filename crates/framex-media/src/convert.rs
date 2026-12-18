//! Zero-copy SIMD RGBA -> AVFrame pixel conversion (yuvutils-rs NEON/AVX2 fast path + SwsContext for crop/scale/10-bit).

use framex_ir::CropSpec;
use rsmpeg::avutil::AVFrame;
use rsmpeg::ffi;
use rsmpeg::swscale::SwsContext;
use yuvutils_rs::{
    rgba_to_yuv420, rgba_to_yuv_nv12, yuv420_to_rgba, yuv_nv12_to_rgba, BufferStoreMut,
    YuvBiPlanarImage, YuvBiPlanarImageMut, YuvConversionMode, YuvPlanarImage, YuvPlanarImageMut,
    YuvRange, YuvStandardMatrix,
};

use crate::probe::MediaError;

/// Compact 4:2:0 YUV buffer format that worker threads can produce directly via SIMD (`1.5 bytes/px`, 62.5% smaller than RGBA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectYuvFormat {
    Nv12,
    Yuv420p,
}

impl DirectYuvFormat {
    pub fn from_pix_fmt(fmt: ffi::AVPixelFormat) -> Option<Self> {
        if fmt == ffi::AV_PIX_FMT_NV12 {
            Some(Self::Nv12)
        } else if fmt == ffi::AV_PIX_FMT_YUV420P {
            Some(Self::Yuv420p)
        } else {
            None
        }
    }

    pub fn to_pix_fmt(self) -> ffi::AVPixelFormat {
        match self {
            Self::Nv12 => ffi::AV_PIX_FMT_NV12,
            Self::Yuv420p => ffi::AV_PIX_FMT_YUV420P,
        }
    }
}

fn configure_bt709_frame(frame: &mut AVFrame, width: u32, height: u32, pix_fmt: ffi::AVPixelFormat) {
    frame.set_width(width as i32);
    frame.set_height(height as i32);
    frame.set_format(pix_fmt);
    unsafe {
        let f = frame.as_mut_ptr();
        (*f).colorspace = ffi::AVCOL_SPC_BT709;
        (*f).color_primaries = ffi::AVCOL_PRI_BT709;
        (*f).color_trc = ffi::AVCOL_TRC_BT709;
        (*f).color_range = ffi::AVCOL_RANGE_MPEG;
    }
}

/// Reusable, thread-transferable `AVFrame` backing a 4:2:0 (`NV12` / `YUV420P`) frame.
/// Render workers write SIMD-converted pixels directly into its aligned FFmpeg plane buffers,
/// and the encoder consumer submits it via `avcodec_send_frame` with ZERO intermediate memcpy.
pub struct DirectYuvFrame {
    pub(crate) inner: AVFrame,
    width: u32,
    height: u32,
    fmt: DirectYuvFormat,
}

// SAFETY: `DirectYuvFrame` has exclusive ownership of its `AVFrame` handle; moving it sequentially
// through a bounded channel (producer -> consumer -> producer) never shares `&mut` access concurrently,
// and FFmpeg's internal `AVBufferRef` reference counting is atomic.
unsafe impl Send for DirectYuvFrame {}

impl DirectYuvFrame {
    pub fn new(width: u32, height: u32, fmt: DirectYuvFormat) -> Result<Self, MediaError> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(MediaError::Convert(format!(
                "DirectYuvFrame requires even non-zero dimensions, got {width}x{height}"
            )));
        }
        let mut inner = AVFrame::new();
        configure_bt709_frame(&mut inner, width, height, fmt.to_pix_fmt());
        inner.alloc_buffer().map_err(|e| MediaError::Ffmpeg {
            context: "DirectYuvFrame::alloc_buffer",
            detail: e.to_string(),
        })?;
        Ok(Self {
            inner,
            width,
            height,
            fmt,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn format(&self) -> DirectYuvFormat {
        self.fmt
    }

    /// Converts RGBA8888 via NEON/AVX2 SIMD directly into this `AVFrame`'s plane buffers.
    /// If the encoder still retains a reference (e.g. x264 lookahead), unrefs and allocates fresh
    /// buffers without `av_frame_make_writable`'s redundant memcpy of the previous frame's pixels.
    pub fn fill_from_rgba(&mut self, rgba: &[u8], src_w: u32, src_h: u32) -> Result<(), MediaError> {
        if src_w != self.width || src_h != self.height {
            return Err(MediaError::Convert(format!(
                "DirectYuvFrame dimension mismatch: frame is {}x{}, got {}x{}",
                self.width, self.height, src_w, src_h
            )));
        }
        let rgba_needed = (src_w as usize) * (src_h as usize) * 4;
        if rgba.len() < rgba_needed {
            return Err(MediaError::Convert(format!(
                "RGBA input too small: got {}, need {rgba_needed}",
                rgba.len()
            )));
        }
        if !self.inner.is_writable().unwrap_or(false) {
            unsafe {
                ffi::av_frame_unref(self.inner.as_mut_ptr());
            }
            configure_bt709_frame(&mut self.inner, self.width, self.height, self.fmt.to_pix_fmt());
            self.inner.alloc_buffer().map_err(|e| MediaError::Ffmpeg {
                context: "DirectYuvFrame::realloc_buffer",
                detail: e.to_string(),
            })?;
        }
        match self.fmt {
            DirectYuvFormat::Nv12 => convert_simd_nv12(&rgba[..rgba_needed], src_w, src_h, &mut self.inner),
            DirectYuvFormat::Yuv420p => convert_simd_yuv420p(&rgba[..rgba_needed], src_w, src_h, &mut self.inner),
        }
    }

    /// Populates this `AVFrame` directly from GPU-converted planar Y, U, V planes (e.g. Skia
    /// `async_rescale_and_read_pixels_yuv420`), skipping CPU RGBA->YUV conversion completely.
    pub fn fill_from_yuv420_planes(
        &mut self,
        y_data: &[u8],
        y_stride: usize,
        u_data: &[u8],
        u_stride: usize,
        v_data: &[u8],
        v_stride: usize,
    ) -> Result<(), MediaError> {
        if !self.inner.is_writable().unwrap_or(false) {
            unsafe {
                ffi::av_frame_unref(self.inner.as_mut_ptr());
            }
            configure_bt709_frame(&mut self.inner, self.width, self.height, self.fmt.to_pix_fmt());
            self.inner.alloc_buffer().map_err(|e| MediaError::Ffmpeg {
                context: "DirectYuvFrame::realloc_buffer (yuv420)",
                detail: e.to_string(),
            })?;
        }
        let wu = self.width as usize;
        let hu = self.height as usize;
        let cw = wu / 2;
        let ch = hu / 2;
        if y_stride < wu
            || u_stride < cw
            || v_stride < cw
            || y_data.len() < y_stride * (hu - 1) + wu
            || u_data.len() < u_stride * (ch - 1) + cw
            || v_data.len() < v_stride * (ch - 1) + cw
        {
            return Err(MediaError::Convert("GPU YUV420 plane slice too small".into()));
        }
        unsafe {
            let f = self.inner.as_mut_ptr();
            copy_strided_plane(y_data, y_stride, (*f).data[0], (*f).linesize[0] as usize, wu, hu);
            match self.fmt {
                DirectYuvFormat::Yuv420p => {
                    copy_strided_plane(u_data, u_stride, (*f).data[1], (*f).linesize[1] as usize, cw, ch);
                    copy_strided_plane(v_data, v_stride, (*f).data[2], (*f).linesize[2] as usize, cw, ch);
                }
                DirectYuvFormat::Nv12 => {
                    interleave_uv_to_nv12(
                        u_data,
                        u_stride,
                        v_data,
                        v_stride,
                        (*f).data[1],
                        (*f).linesize[1] as usize,
                        cw,
                        ch,
                    );
                }
            }
        }
        Ok(())
    }
}

unsafe fn copy_strided_plane(
    src: &[u8],
    src_stride: usize,
    dst_ptr: *mut u8,
    dst_stride: usize,
    row_bytes: usize,
    rows: usize,
) {
    if src_stride == row_bytes && dst_stride == row_bytes {
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, row_bytes * rows) };
        dst.copy_from_slice(&src[..row_bytes * rows]);
    } else {
        for r in 0..rows {
            let dst_row = unsafe { std::slice::from_raw_parts_mut(dst_ptr.add(r * dst_stride), row_bytes) };
            let s_off = r * src_stride;
            dst_row.copy_from_slice(&src[s_off..s_off + row_bytes]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn interleave_uv_to_nv12(
    u_data: &[u8],
    u_stride: usize,
    v_data: &[u8],
    v_stride: usize,
    dst_uv_ptr: *mut u8,
    dst_uv_stride: usize,
    cw: usize,
    ch: usize,
) {
    for r in 0..ch {
        let u_row = &u_data[r * u_stride..r * u_stride + cw];
        let v_row = &v_data[r * v_stride..r * v_stride + cw];
        let dst_row = unsafe { std::slice::from_raw_parts_mut(dst_uv_ptr.add(r * dst_uv_stride), cw * 2) };
        let mut uc = u_row.chunks_exact(16);
        let mut vc = v_row.chunks_exact(16);
        let mut dc = dst_row.chunks_exact_mut(32);
        for ((u16, v16), d32) in (&mut uc).zip(&mut vc).zip(&mut dc) {
            for i in 0..16 {
                d32[i * 2] = u16[i];
                d32[i * 2 + 1] = v16[i];
            }
        }
        for ((&u, &v), d2) in uc
            .remainder()
            .iter()
            .zip(vc.remainder().iter())
            .zip(dc.into_remainder().chunks_exact_mut(2))
        {
            d2[0] = u;
            d2[1] = v;
        }
    }
}

/// Packs GPU-converted planar Y, U, V slices directly into a tightly packed NV12 or YUV420P buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_yuv420_planes(
    y_data: &[u8],
    y_stride: usize,
    u_data: &[u8],
    u_stride: usize,
    v_data: &[u8],
    v_stride: usize,
    w: u32,
    h: u32,
    fmt: DirectYuvFormat,
    dst_buf: &mut [u8],
) -> Result<(), MediaError> {
    let wu = w as usize;
    let hu = h as usize;
    let cw = wu / 2;
    let ch = hu / 2;
    let y_len = wu * hu;
    let needed = packed_yuv_buffer_size(w, h);
    if dst_buf.len() < needed {
        return Err(MediaError::Convert("packed YUV output too small".into()));
    }
    unsafe {
        copy_strided_plane(y_data, y_stride, dst_buf.as_mut_ptr(), wu, wu, hu);
        match fmt {
            DirectYuvFormat::Yuv420p => {
                let c_len = cw * ch;
                copy_strided_plane(u_data, u_stride, dst_buf[y_len..].as_mut_ptr(), cw, cw, ch);
                copy_strided_plane(
                    v_data,
                    v_stride,
                    dst_buf[y_len + c_len..].as_mut_ptr(),
                    cw,
                    cw,
                    ch,
                );
            }
            DirectYuvFormat::Nv12 => {
                interleave_uv_to_nv12(
                    u_data,
                    u_stride,
                    v_data,
                    v_stride,
                    dst_buf[y_len..].as_mut_ptr(),
                    wu,
                    cw,
                    ch,
                );
            }
        }
    }
    Ok(())
}

/// Exact packed byte length for a 4:2:0 frame (`w * h * 3 / 2`).
pub fn packed_yuv_buffer_size(w: u32, h: u32) -> usize {
    (w as usize) * (h as usize) * 3 / 2
}

/// SIMD RGBA8888 -> tightly packed NV12 or YUV420P directly inside render worker threads.
pub fn convert_rgba_to_packed_yuv(
    rgba: &[u8],
    w: u32,
    h: u32,
    fmt: DirectYuvFormat,
    dst_buf: &mut [u8],
) -> Result<(), MediaError> {
    if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
        return Err(MediaError::Convert(format!(
            "direct 4:2:0 YUV requires even non-zero dimensions, got {w}x{h}"
        )));
    }
    let rgba_needed = (w as usize) * (h as usize) * 4;
    let yuv_needed = packed_yuv_buffer_size(w, h);
    if rgba.len() < rgba_needed {
        return Err(MediaError::Convert(format!(
            "RGBA input too small: got {}, need {rgba_needed}",
            rgba.len()
        )));
    }
    if dst_buf.len() < yuv_needed {
        return Err(MediaError::Convert(format!(
            "packed YUV output too small: got {}, need {yuv_needed}",
            dst_buf.len()
        )));
    }

    let y_len = (w as usize) * (h as usize);
    match fmt {
        DirectYuvFormat::Nv12 => {
            let uv_len = y_len / 2;
            let (y_slice, rest) = dst_buf.split_at_mut(y_len);
            let uv_slice = &mut rest[..uv_len];
            let mut img = YuvBiPlanarImageMut {
                y_plane: BufferStoreMut::Borrowed(y_slice),
                y_stride: w,
                uv_plane: BufferStoreMut::Borrowed(uv_slice),
                uv_stride: w,
                width: w,
                height: h,
            };
            rgba_to_yuv_nv12(
                &mut img,
                &rgba[..rgba_needed],
                w * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt709,
                YuvConversionMode::Balanced,
            )
            .map_err(|e| MediaError::Convert(format!("packed rgba_to_yuv_nv12 failed: {e:?}")))
        }
        DirectYuvFormat::Yuv420p => {
            let c_len = y_len / 4;
            let (y_slice, rest) = dst_buf.split_at_mut(y_len);
            let (u_slice, rest2) = rest.split_at_mut(c_len);
            let v_slice = &mut rest2[..c_len];
            let mut img = YuvPlanarImageMut {
                y_plane: BufferStoreMut::Borrowed(y_slice),
                y_stride: w,
                u_plane: BufferStoreMut::Borrowed(u_slice),
                u_stride: w / 2,
                v_plane: BufferStoreMut::Borrowed(v_slice),
                v_stride: w / 2,
                width: w,
                height: h,
            };
            rgba_to_yuv420(
                &mut img,
                &rgba[..rgba_needed],
                w * 4,
                YuvRange::Limited,
                YuvStandardMatrix::Bt709,
                YuvConversionMode::Balanced,
            )
            .map_err(|e| MediaError::Convert(format!("packed rgba_to_yuv420 failed: {e:?}")))
        }
    }
}

/// Copies a tightly packed NV12 or YUV420P buffer into a writable `AVFrame`, handling stride padding when present.
pub fn copy_packed_yuv_to_frame(
    packed: &[u8],
    w: u32,
    h: u32,
    fmt: DirectYuvFormat,
    dst: &mut AVFrame,
) -> Result<(), MediaError> {
    let needed = packed_yuv_buffer_size(w, h);
    if packed.len() < needed {
        return Err(MediaError::Convert(format!(
            "packed YUV buffer too small: got {}, need {needed}",
            packed.len()
        )));
    }
    let wu = w as usize;
    let hu = h as usize;
    let ch = hu / 2;
    let cw = wu / 2;
    let y_len = wu * hu;

    unsafe {
        let f = dst.as_mut_ptr();
        let copy_plane = |src: &[u8], dst_ptr: *mut u8, dst_stride: usize, row_bytes: usize, rows: usize| {
            if dst_stride == row_bytes {
                let dst_slice = std::slice::from_raw_parts_mut(dst_ptr, row_bytes * rows);
                dst_slice.copy_from_slice(&src[..row_bytes * rows]);
            } else {
                for r in 0..rows {
                    let dst_row = std::slice::from_raw_parts_mut(dst_ptr.add(r * dst_stride), row_bytes);
                    let s_off = r * row_bytes;
                    dst_row.copy_from_slice(&src[s_off..s_off + row_bytes]);
                }
            }
        };

        let y_stride = (*f).linesize[0] as usize;
        copy_plane(&packed[..y_len], (*f).data[0], y_stride, wu, hu);

        match fmt {
            DirectYuvFormat::Nv12 => {
                let uv_stride = (*f).linesize[1] as usize;
                copy_plane(&packed[y_len..y_len + wu * ch], (*f).data[1], uv_stride, wu, ch);
            }
            DirectYuvFormat::Yuv420p => {
                let c_len = cw * ch;
                let u_stride = (*f).linesize[1] as usize;
                let v_stride = (*f).linesize[2] as usize;
                copy_plane(&packed[y_len..y_len + c_len], (*f).data[1], u_stride, cw, ch);
                copy_plane(&packed[y_len + c_len..y_len + 2 * c_len], (*f).data[2], v_stride, cw, ch);
            }
        }
    }
    Ok(())
}

/// SIMD YUV (NV12 / YUV420P) -> RGBA8888 fast path for decoded video frames (NEON / SSE4.1 / AVX2).
/// Returns `Ok(true)` if converted via SIMD, or `Ok(false)` if caller should use `SwsContext`.
pub fn try_convert_frame_to_rgba_simd(
    src: &AVFrame,
    colorspace: ffi::AVColorSpace,
    color_range: ffi::AVColorRange,
    dst_rgba: &mut [u8],
) -> Result<bool, MediaError> {
    let w = src.width;
    let h = src.height;
    if w <= 0 || h <= 0 || w % 2 != 0 || h % 2 != 0 {
        return Ok(false);
    }
    let wu = w as u32;
    let hu = h as u32;
    let rgba_needed = (wu as usize) * (hu as usize) * 4;
    if dst_rgba.len() < rgba_needed {
        return Ok(false);
    }

    let range = if color_range == ffi::AVCOL_RANGE_JPEG {
        YuvRange::Full
    } else {
        YuvRange::Limited
    };
    let matrix = match colorspace {
        ffi::AVCOL_SPC_BT709 => YuvStandardMatrix::Bt709,
        ffi::AVCOL_SPC_BT470BG | ffi::AVCOL_SPC_SMPTE170M => YuvStandardMatrix::Bt601,
        ffi::AVCOL_SPC_BT2020_NCL | ffi::AVCOL_SPC_BT2020_CL => YuvStandardMatrix::Bt2020,
        _ => {
            if wu >= 1280 || hu >= 720 {
                YuvStandardMatrix::Bt709
            } else {
                YuvStandardMatrix::Bt601
            }
        }
    };

    let fmt = src.format;
    unsafe {
        let f = src.as_ptr();
        if fmt == ffi::AV_PIX_FMT_NV12 {
            let y_stride = (*f).linesize[0];
            let uv_stride = (*f).linesize[1];
            if y_stride < w || uv_stride < w || (*f).data[0].is_null() || (*f).data[1].is_null() {
                return Ok(false);
            }
            let y_len = (y_stride as usize) * (hu as usize);
            let uv_len = (uv_stride as usize) * ((hu as usize) / 2);
            let y_plane = std::slice::from_raw_parts((*f).data[0], y_len);
            let uv_plane = std::slice::from_raw_parts((*f).data[1], uv_len);
            let img = YuvBiPlanarImage {
                y_plane,
                y_stride: y_stride as u32,
                uv_plane,
                uv_stride: uv_stride as u32,
                width: wu,
                height: hu,
            };
            return Ok(yuv_nv12_to_rgba(
                &img,
                &mut dst_rgba[..rgba_needed],
                wu * 4,
                range,
                matrix,
                YuvConversionMode::Balanced,
            )
            .is_ok());
        }

        if fmt == ffi::AV_PIX_FMT_YUV420P {
            let y_stride = (*f).linesize[0];
            let u_stride = (*f).linesize[1];
            let v_stride = (*f).linesize[2];
            let cw = w / 2;
            if y_stride < w
                || u_stride < cw
                || v_stride < cw
                || (*f).data[0].is_null()
                || (*f).data[1].is_null()
                || (*f).data[2].is_null()
            {
                return Ok(false);
            }
            let y_len = (y_stride as usize) * (hu as usize);
            let ch = (hu as usize) / 2;
            let u_len = (u_stride as usize) * ch;
            let v_len = (v_stride as usize) * ch;
            let y_plane = std::slice::from_raw_parts((*f).data[0], y_len);
            let u_plane = std::slice::from_raw_parts((*f).data[1], u_len);
            let v_plane = std::slice::from_raw_parts((*f).data[2], v_len);
            let img = YuvPlanarImage {
                y_plane,
                y_stride: y_stride as u32,
                u_plane,
                u_stride: u_stride as u32,
                v_plane,
                v_stride: v_stride as u32,
                width: wu,
                height: hu,
            };
            return Ok(yuv420_to_rgba(&img, &mut dst_rgba[..rgba_needed], wu * 4, range, matrix).is_ok());
        }
    }

    Ok(false)
}

pub struct FrameConverter {
    dst_w: u32,
    dst_h: u32,
    dst_fmt: ffi::AVPixelFormat,
    crop: Option<CropSpec>,
    sws: Option<SwsContext>,
    sws_src_dims: (u32, u32),
    crop_scratch: Vec<u8>,
}

impl FrameConverter {
    pub fn new(dst_w: u32, dst_h: u32, dst_fmt: ffi::AVPixelFormat, crop: Option<CropSpec>) -> Self {
        Self {
            dst_w,
            dst_h,
            dst_fmt,
            crop,
            sws: None,
            sws_src_dims: (0, 0),
            crop_scratch: Vec::new(),
        }
    }

    /// Converts RGBA8888 directly into `dst_frame` (which must already be allocated & writable with `dst_w x dst_h x dst_fmt`).
    pub fn convert_into(
        &mut self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        dst_frame: &mut AVFrame,
    ) -> Result<(), MediaError> {
        let (eff_rgba, eff_w, eff_h) = if let Some(crop) = self.crop {
            let cw = crop.width as usize;
            let ch = crop.height as usize;
            let needed = cw * ch * 4;
            if self.crop_scratch.len() != needed {
                self.crop_scratch.resize(needed, 0);
            }
            let src_stride = (src_w as usize) * 4;
            let dst_stride = cw * 4;
            for row in 0..ch {
                let s_off = ((crop.y as usize) + row) * src_stride + (crop.x as usize) * 4;
                let d_off = row * dst_stride;
                self.crop_scratch[d_off..d_off + dst_stride]
                    .copy_from_slice(&rgba[s_off..s_off + dst_stride]);
            }
            (self.crop_scratch.as_slice(), crop.width, crop.height)
        } else {
            (rgba, src_w, src_h)
        };

        // Zero-copy SIMD / direct fast path when dimensions match 1:1
        if eff_w == self.dst_w && eff_h == self.dst_h {
            if self.dst_fmt == ffi::AV_PIX_FMT_NV12 {
                return convert_simd_nv12(eff_rgba, eff_w, eff_h, dst_frame);
            }
            if self.dst_fmt == ffi::AV_PIX_FMT_YUV420P {
                return convert_simd_yuv420p(eff_rgba, eff_w, eff_h, dst_frame);
            }
            if self.dst_fmt == ffi::AV_PIX_FMT_YUVA420P {
                convert_simd_yuv420p(eff_rgba, eff_w, eff_h, dst_frame)?;
                copy_alpha_plane(eff_rgba, eff_w, eff_h, dst_frame);
                return Ok(());
            }
            if self.dst_fmt == ffi::AV_PIX_FMT_RGBA {
                copy_rgba_direct(eff_rgba, eff_w, eff_h, dst_frame);
                return Ok(());
            }
            if self.dst_fmt == ffi::AV_PIX_FMT_BGRA {
                copy_rgba_to_bgra(eff_rgba, eff_w, eff_h, dst_frame);
                return Ok(());
            }
        }

        // General SwsContext path (scaling, RGB->BGRA resize, or 10-bit ProRes 4444 yuva444p10le)
        let is_rgb_dst = matches!(
            self.dst_fmt,
            ffi::AV_PIX_FMT_RGBA | ffi::AV_PIX_FMT_BGRA | ffi::AV_PIX_FMT_RGB24 | ffi::AV_PIX_FMT_BGR24
        );
        if self.sws.is_none() || self.sws_src_dims != (eff_w, eff_h) {
            let sws = SwsContext::get_context(
                eff_w as i32,
                eff_h as i32,
                ffi::AV_PIX_FMT_RGBA,
                self.dst_w as i32,
                self.dst_h as i32,
                self.dst_fmt,
                ffi::SWS_FAST_BILINEAR,
                None,
                None,
                None,
            )
            .ok_or_else(|| MediaError::Convert("SwsContext::get_context returned null".into()))?;
            if !is_rgb_dst {
                // Configure BT.709 limited-range output colorspace on swscale for YUV destinations
                unsafe {
                    let mut inv_tbl: *const i32 = std::ptr::null();
                    let mut tbl: *const i32 = std::ptr::null();
                    let mut src_range = 1;
                    let mut dst_range = 0;
                    let mut brightness = 0;
                    let mut contrast = 1 << 16;
                    let mut saturation = 1 << 16;
                    let _ = ffi::sws_getColorspaceDetails(
                        sws.as_ptr() as *mut _,
                        &mut inv_tbl as *mut *const i32 as *mut *mut i32,
                        &mut src_range,
                        &mut tbl as *mut *const i32 as *mut *mut i32,
                        &mut dst_range,
                        &mut brightness,
                        &mut contrast,
                        &mut saturation,
                    );
                    let bt709 = ffi::sws_getCoefficients(ffi::SWS_CS_ITU709 as i32);
                    let _ = ffi::sws_setColorspaceDetails(
                        sws.as_ptr() as *mut _,
                        bt709,
                        1, // full-range RGBA input
                        bt709,
                        0, // limited-range TV YUV output
                        brightness,
                        contrast,
                        saturation,
                    );
                }
            }
            self.sws = Some(sws);
            self.sws_src_dims = (eff_w, eff_h);
        }

        let sws = self.sws.as_mut().expect("sws initialized");
        let src_ptrs: [*const u8; 4] = [eff_rgba.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let src_strides: [i32; 4] = [(eff_w * 4) as i32, 0, 0, 0];
        unsafe {
            let dst_ptr = dst_frame.as_mut_ptr();
            let h = ffi::sws_scale(
                sws.as_mut_ptr(),
                src_ptrs.as_ptr(),
                src_strides.as_ptr(),
                0,
                eff_h as i32,
                (*dst_ptr).data.as_mut_ptr(),
                (*dst_ptr).linesize.as_ptr(),
            );
            if h <= 0 {
                return Err(MediaError::Convert(format!("sws_scale returned {h}")));
            }
        }
        Ok(())
    }
}

fn convert_simd_nv12(rgba: &[u8], w: u32, h: u32, dst: &mut AVFrame) -> Result<(), MediaError> {
    unsafe {
        let f = dst.as_mut_ptr();
        let y_stride = (*f).linesize[0] as u32;
        let uv_stride = (*f).linesize[1] as u32;
        let y_len = (y_stride as usize) * (h as usize);
        let uv_len = (uv_stride as usize) * ((h as usize) / 2);
        let y_slice = std::slice::from_raw_parts_mut((*f).data[0], y_len);
        let uv_slice = std::slice::from_raw_parts_mut((*f).data[1], uv_len);

        let mut img = YuvBiPlanarImageMut {
            y_plane: BufferStoreMut::Borrowed(y_slice),
            y_stride,
            uv_plane: BufferStoreMut::Borrowed(uv_slice),
            uv_stride,
            width: w,
            height: h,
        };
        rgba_to_yuv_nv12(
            &mut img,
            rgba,
            w * 4,
            YuvRange::Limited,
            YuvStandardMatrix::Bt709,
            YuvConversionMode::Balanced,
        )
        .map_err(|e| MediaError::Convert(format!("rgba_to_yuv_nv12 failed: {e:?}")))
    }
}

fn convert_simd_yuv420p(rgba: &[u8], w: u32, h: u32, dst: &mut AVFrame) -> Result<(), MediaError> {
    unsafe {
        let f = dst.as_mut_ptr();
        let y_stride = (*f).linesize[0] as u32;
        let u_stride = (*f).linesize[1] as u32;
        let v_stride = (*f).linesize[2] as u32;
        let y_len = (y_stride as usize) * (h as usize);
        let c_h = (h as usize) / 2;
        let u_len = (u_stride as usize) * c_h;
        let v_len = (v_stride as usize) * c_h;
        let y_slice = std::slice::from_raw_parts_mut((*f).data[0], y_len);
        let u_slice = std::slice::from_raw_parts_mut((*f).data[1], u_len);
        let v_slice = std::slice::from_raw_parts_mut((*f).data[2], v_len);

        let mut img = YuvPlanarImageMut {
            y_plane: BufferStoreMut::Borrowed(y_slice),
            y_stride,
            u_plane: BufferStoreMut::Borrowed(u_slice),
            u_stride,
            v_plane: BufferStoreMut::Borrowed(v_slice),
            v_stride,
            width: w,
            height: h,
        };
        rgba_to_yuv420(
            &mut img,
            rgba,
            w * 4,
            YuvRange::Limited,
            YuvStandardMatrix::Bt709,
            YuvConversionMode::Balanced,
        )
        .map_err(|e| MediaError::Convert(format!("rgba_to_yuv420 failed: {e:?}")))
    }
}

fn copy_alpha_plane(rgba: &[u8], w: u32, h: u32, dst: &mut AVFrame) {
    unsafe {
        let f = dst.as_mut_ptr();
        let a_stride = (*f).linesize[3] as usize;
        let a_ptr = (*f).data[3];
        let wu = w as usize;
        let hu = h as usize;
        for row in 0..hu {
            let dst_row = std::slice::from_raw_parts_mut(a_ptr.add(row * a_stride), wu);
            let src_row = &rgba[row * wu * 4..(row + 1) * wu * 4];
            let mut dst_chunks = dst_row.chunks_exact_mut(16);
            let mut src_chunks = src_row.chunks_exact(64);
            for (d, s) in (&mut dst_chunks).zip(&mut src_chunks) {
                for i in 0..16 {
                    d[i] = s[i * 4 + 3];
                }
            }
            for (d, s) in dst_chunks
                .into_remainder()
                .iter_mut()
                .zip(src_chunks.remainder().chunks_exact(4))
            {
                *d = s[3];
            }
        }
    }
}

fn copy_rgba_direct(rgba: &[u8], w: u32, h: u32, dst: &mut AVFrame) {
    unsafe {
        let f = dst.as_mut_ptr();
        let dst_stride = (*f).linesize[0] as usize;
        let dst_ptr = (*f).data[0];
        let row_bytes = (w as usize) * 4;
        for row in 0..(h as usize) {
            let dst_row = std::slice::from_raw_parts_mut(dst_ptr.add(row * dst_stride), row_bytes);
            let src_row = &rgba[row * row_bytes..(row + 1) * row_bytes];
            dst_row.copy_from_slice(src_row);
        }
    }
}

fn copy_rgba_to_bgra(rgba: &[u8], w: u32, h: u32, dst: &mut AVFrame) {
    unsafe {
        let f = dst.as_mut_ptr();
        let dst_stride = (*f).linesize[0] as usize;
        let dst_ptr = (*f).data[0];
        let row_bytes = (w as usize) * 4;
        for row in 0..(h as usize) {
            let dst_row = std::slice::from_raw_parts_mut(dst_ptr.add(row * dst_stride), row_bytes);
            let src_row = &rgba[row * row_bytes..(row + 1) * row_bytes];
            for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            }
        }
    }
}
