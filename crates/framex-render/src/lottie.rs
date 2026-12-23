//! Cross-platform native Lottie vector renderer backed by vendored ThorVG 1.1.2 (`thorvg-sys`).
//!
//! Uses ThorVG's CPU SwCanvas (`TVG_COLORSPACE_ABGR8888`, premultiplied RGBA8888 on little-endian)
//! so Lottie renders identically across macOS, Linux, and Windows without requiring custom Skia
//! C++ source builds on macOS/Windows.

use std::ffi::{c_char, CStr};
use std::num::NonZeroUsize;
use std::ptr;
use std::sync::OnceLock;

use lru::LruCache;
use skia_safe::gpu::{Budgeted, DirectContext, Mipmapped};
use skia_safe::{AlphaType, ColorType, Data, Image, ImageInfo};
use thorvg_sys as sys;

static THORVG_INIT: OnceLock<Result<(), String>> = OnceLock::new();

/// Initializes ThorVG process-wide exactly once with 0 internal worker threads so ThorVG
/// executes synchronously on framex's own render threads without global init data races.
fn ensure_thorvg_init() -> Result<(), String> {
    THORVG_INIT
        .get_or_init(|| unsafe {
            let res = sys::tvg_engine_init(0);
            if res == sys::Tvg_Result::TVG_RESULT_SUCCESS {
                Ok(())
            } else {
                Err(format!("tvg_engine_init(0) failed: {res:?}"))
            }
        })
        .clone()
}

/// Validates raw Lottie JSON bytes up front (fail-closed) and returns `(nat_w, nat_h, total_frames, duration_sec)`.
pub fn validate_lottie_bytes(bytes: &[u8]) -> Result<(f32, f32, f32, f32), String> {
    if bytes.is_empty() {
        return Err("empty Lottie payload".to_string());
    }
    ensure_thorvg_init()?;
    let inst = LottieInstance::from_bytes(bytes)?;
    Ok((inst.nat_w, inst.nat_h, inst.total_frames, inst.duration_sec))
}

/// Per-thread stateful ThorVG Lottie rasterizer instance (non-Send, cached in `ThreadDrawState`).
pub struct LottieInstance {
    canvas: sys::Tvg_Canvas,
    anim: sys::Tvg_Animation,
    pic: sys::Tvg_Paint,
    buffer: Vec<u32>,
    buf_w: u32,
    buf_h: u32,
    /// Caches `(image, gpu_promoted)` keyed by `(w, h, frame_milli, is_gpu)`.
    /// GPU texture promotion is deferred until a frame is actually reused (2nd hit) so streaming
    /// unique animated frames never pay eager `texture_from_image` upload overhead.
    frame_cache: LruCache<(u32, u32, i32, bool), (Image, bool)>,
    pub nat_w: f32,
    pub nat_h: f32,
    pub total_frames: f32,
    pub duration_sec: f32,
}

impl LottieInstance {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        ensure_thorvg_init()?;
        if bytes.is_empty() || bytes.len() > u32::MAX as usize {
            return Err("invalid Lottie byte length".to_string());
        }
        let mime: &CStr = c"lottie";

        unsafe {
            let anim = sys::tvg_lottie_animation_new();
            if anim.is_null() {
                return Err("tvg_lottie_animation_new returned null".to_string());
            }
            let pic = sys::tvg_animation_get_picture(anim);
            if pic.is_null() {
                sys::tvg_animation_del(anim);
                return Err("tvg_animation_get_picture returned null".to_string());
            }

            let load_res = sys::tvg_picture_load_data(
                pic,
                bytes.as_ptr().cast::<c_char>(),
                bytes.len() as u32,
                mime.as_ptr(),
                ptr::null(),
                true,
            );
            if load_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                sys::tvg_animation_del(anim);
                return Err(format!("tvg_picture_load_data(lottie) failed: {load_res:?}"));
            }

            let mut nat_w = 0.0f32;
            let mut nat_h = 0.0f32;
            let _ = sys::tvg_picture_get_size(pic, &mut nat_w, &mut nat_h);
            let mut total_frames = 0.0f32;
            let _ = sys::tvg_animation_get_total_frame(anim, &mut total_frames);
            let mut duration_sec = 0.0f32;
            let _ = sys::tvg_animation_get_duration(anim, &mut duration_sec);

            if !(total_frames > 0.0 && total_frames.is_finite()) {
                sys::tvg_animation_del(anim);
                return Err(format!("Lottie animation has invalid total_frames={total_frames}"));
            }
            if !(nat_w > 0.0 && nat_h > 0.0 && nat_w.is_finite() && nat_h.is_finite()) {
                sys::tvg_animation_del(anim);
                return Err(format!("Lottie animation has invalid natural size {nat_w}x{nat_h}"));
            }

            // Disable dirty-region partial rendering (TVG_ENGINE_OPTION_NONE) so arbitrary frame seeks
            // and dynamic target resizing always produce crisp, full-frame raster output.
            let canvas = sys::tvg_swcanvas_create(sys::Tvg_Engine_Option::TVG_ENGINE_OPTION_NONE);
            if canvas.is_null() {
                sys::tvg_animation_del(anim);
                return Err("tvg_swcanvas_create returned null".to_string());
            }

            // `tvg_canvas_add` increments `pic` refcount (1 -> 2). Drop destroys `canvas` (2 -> 1)
            // and then deletes `anim` (1 -> 0 -> freed), keeping refcounts balanced to exact zero.
            let add_res = sys::tvg_canvas_add(canvas, pic);
            if add_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                sys::tvg_canvas_destroy(canvas);
                sys::tvg_animation_del(anim);
                return Err(format!("tvg_canvas_add failed: {add_res:?}"));
            }

            Ok(Self {
                canvas,
                anim,
                pic,
                buffer: Vec::new(),
                buf_w: 0,
                buf_h: 0,
                frame_cache: LruCache::new(NonZeroUsize::new(4).expect("non-zero")),
                nat_w,
                nat_h,
                total_frames,
                duration_sec,
            })
        }
    }

    /// Resolves `(source_time_sec, explicit_frame, overflow)` into a valid ThorVG frame index,
    /// returning `None` when `overflow == Transparent` and the requested frame is out of range.
    pub fn resolve_frame(
        &self,
        source_time_sec: f64,
        explicit_frame: Option<f32>,
        overflow: framex_ir::VideoOverflow,
    ) -> Option<f32> {
        let total = self.total_frames as f64;
        if total <= 0.0 {
            return None;
        }
        let raw_frame = match explicit_frame {
            Some(f) => f as f64,
            None => {
                let dur = self.duration_sec as f64;
                if dur > 1e-6 {
                    (source_time_sec / dur) * total
                } else {
                    0.0
                }
            }
        };
        let max_valid = (total - 1.0).max(0.0);
        match overflow {
            framex_ir::VideoOverflow::Hold => Some(raw_frame.clamp(0.0, max_valid) as f32),
            framex_ir::VideoOverflow::Loop => {
                let wrapped = raw_frame.rem_euclid(total);
                Some(wrapped.min(max_valid) as f32)
            }
            framex_ir::VideoOverflow::Transparent => {
                if raw_frame >= 0.0 && raw_frame < total {
                    Some(raw_frame.min(max_valid) as f32)
                } else {
                    None
                }
            }
        }
    }

    /// Rasterizes `frame` into a premultiplied RGBA8888 Skia `Image` of size `target_w x target_h`.
    pub fn render_to_image(&mut self, target_w: u32, target_h: u32, frame: f32) -> Option<Image> {
        self.render_to_image_gpu(target_w, target_h, frame, None)
    }

    /// Rasterizes `frame` with LRU frame caching (keyed by quantized 0.001-frame units matching
    /// ThorVG's frame epsilon) and optional GPU texture promotion so held/low-fps Lottie layers
    /// skip repeated ThorVG rasterization and PCIe uploads.
    pub fn render_to_image_gpu(
        &mut self,
        target_w: u32,
        target_h: u32,
        frame: f32,
        gpu_ctx: Option<&mut DirectContext>,
    ) -> Option<Image> {
        let w = target_w.clamp(1, 4096);
        let h = target_h.clamp(1, 4096);
        let needed = (w as usize).checked_mul(h as usize)?;
        let clamped_f = frame.clamp(0.0, (self.total_frames - 1.0).max(0.0));
        let frame_milli = (clamped_f * 1000.0).round() as i32;
        let is_gpu = gpu_ctx.is_some();
        let cache_key = (w, h, frame_milli, is_gpu);

        if let Some((cached, promoted)) = self.frame_cache.get_mut(&cache_key) {
            if !*promoted {
                if let Some(ctx) = gpu_ctx {
                    if let Some(tex) = skia_safe::gpu::ganesh::images::texture_from_image(
                        ctx,
                        cached,
                        Mipmapped::Yes,
                        Budgeted::Yes,
                    )
                    .or_else(|| {
                        skia_safe::gpu::ganesh::images::texture_from_image(
                            ctx,
                            cached,
                            Mipmapped::No,
                            Budgeted::Yes,
                        )
                    }) {
                        *cached = tex;
                        *promoted = true;
                    }
                }
            }
            return Some(cached.clone());
        }

        unsafe {
            if self.buf_w != w || self.buf_h != h || self.buffer.len() != needed {
                self.buffer.resize(needed, 0u32);
                self.buf_w = w;
                self.buf_h = h;
                let tgt_res = sys::tvg_swcanvas_set_target(
                    self.canvas,
                    self.buffer.as_mut_ptr(),
                    w,
                    w,
                    h,
                    sys::Tvg_Colorspace::TVG_COLORSPACE_ABGR8888,
                );
                if tgt_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                    return None;
                }
                let sz_res = sys::tvg_picture_set_size(self.pic, w as f32, h as f32);
                if sz_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                    return None;
                }
            }

            // `TVG_RESULT_INSUFFICIENT_CONDITION` simply means frame delta < 0.001 (unchanged).
            let _ = sys::tvg_animation_set_frame(self.anim, clamped_f);
            let _ = sys::tvg_canvas_update(self.canvas);
            let draw_res = sys::tvg_canvas_draw(self.canvas, true);
            if draw_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                return None;
            }
            let sync_res = sys::tvg_canvas_sync(self.canvas);
            if sync_res != sys::Tvg_Result::TVG_RESULT_SUCCESS {
                return None;
            }
        }

        // Convert premultiplied `u32` (0xAABBGGRR) to RGBA8888 bytes cleanly on any endianness.
        let byte_len = needed * 4;
        let data = if cfg!(target_endian = "little") {
            let bytes = unsafe {
                std::slice::from_raw_parts(self.buffer.as_ptr().cast::<u8>(), byte_len)
            };
            Data::new_copy(bytes)
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &px in &self.buffer {
                bytes.extend_from_slice(&px.to_le_bytes());
            }
            Data::new_copy(&bytes)
        };

        let info = ImageInfo::new(
            (w as i32, h as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );
        let raster_img = skia_safe::images::raster_from_data(&info, data, (w as usize) * 4)?;
        self.frame_cache.put(cache_key, (raster_img.clone(), false));
        Some(raster_img)
    }
}

impl Drop for LottieInstance {
    fn drop(&mut self) {
        unsafe {
            if !self.canvas.is_null() {
                let _ = sys::tvg_canvas_destroy(self.canvas);
            }
            if !self.anim.is_null() {
                let _ = sys::tvg_animation_del(self.anim);
            }
        }
    }
}
