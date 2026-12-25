//! Thread-safe Arc-shared asset pool (decoded images, SVG data, custom fonts) and byte-budgeted LRU layer cache.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use framex_ir::{
    Diagnostic, ImageSequenceAsset, LayerKind, LayerNode, PaintFill, SceneDocument,
    ShaderUniformValue, SkslShaderSpec, StrokeSpec, VideoOverflow,
};
use lru::LruCache;
use skia_safe::runtime_effect::uniform::Type as SkUniformType;
use skia_safe::textlayout::{FontCollection, TypefaceFontProvider};
use skia_safe::{
    codec, surfaces, AlphaType, Codec, ColorSpace, ColorType, Data, EncodedOrigin, FontMgr, Image,
    ImageInfo, RuntimeEffect,
};
use thiserror::Error;

use crate::lottie::validate_lottie_bytes;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("I/O error reading asset '{path}': {source}")]
    AssetIo {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to decode image asset '{id}' ({path})")]
    ImageDecode { id: String, path: String },
    #[error("failed to load Lottie asset '{id}' ({path}): {detail}")]
    LottieLoad {
        id: String,
        path: String,
        detail: String,
    },
    #[error("failed to load font '{family}' ({path})")]
    FontLoad { family: String, path: String },
    #[error("failed to initialize Skia surface ({width}x{height})")]
    SurfaceInit { width: u32, height: u32 },
    #[error("failed to read pixels from Skia surface")]
    ReadPixels,
    #[error("failed to encode PNG")]
    PngEncode,
    #[error("SkSL compile error at '{path}': {detail}")]
    SkslCompile { path: String, detail: String },
    #[error("GPU backend unavailable: {0}")]
    GpuUnavailable(String),
}

/// Immutable decoded RGBA8888 premultiplied image shared via `Arc` across all worker threads.
#[derive(Debug)]
pub struct SharedRgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Zero-copy `AsRef<[u8]> + Send + 'static` adapter so Skia `Data::new_with_owner` can share
/// `Arc<Vec<u8>>` pixel buffers across CPU/Metal/Vulkan without duplicating 31.6 MB 4K frames.
pub(crate) struct ArcBytes(pub Arc<Vec<u8>>);

impl AsRef<[u8]> for ArcBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

struct ArcSharedImage(Arc<SharedRgbaImage>);

impl AsRef<[u8]> for ArcSharedImage {
    fn as_ref(&self) -> &[u8] {
        self.0.pixels.as_slice()
    }
}

impl SharedRgbaImage {
    pub fn byte_len(&self) -> usize {
        self.pixels.len()
    }

    pub fn to_skia_image(self: &Arc<Self>) -> Option<Image> {
        let info = ImageInfo::new(
            (self.width as i32, self.height as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );
        let data = Data::new_with_owner(ArcSharedImage(Arc::clone(self)));
        skia_safe::images::raster_from_data(&info, data, (self.width as usize) * 4)
    }
}

/// Decoded multi-frame animated raster image (GIF / animated WebP) via Skia `Codec`.
#[derive(Debug)]
pub struct AnimatedRasterAsset {
    pub width: u32,
    pub height: u32,
    pub frames: Vec<Arc<SharedRgbaImage>>,
    /// Cumulative end timestamp in seconds for each frame (`cumulative_sec.len() == frames.len()`).
    pub cumulative_sec: Vec<f64>,
    pub total_duration_sec: f64,
}

impl AnimatedRasterAsset {
    pub fn frame_index_at(&self, source_time_sec: f64, overflow: VideoOverflow) -> Option<usize> {
        if self.frames.is_empty() {
            return None;
        }
        if self.frames.len() == 1 || self.total_duration_sec <= 1e-6 {
            return Some(0);
        }
        let t = match overflow {
            VideoOverflow::Loop => source_time_sec.rem_euclid(self.total_duration_sec),
            VideoOverflow::Hold => {
                if source_time_sec >= self.total_duration_sec {
                    return Some(self.frames.len() - 1);
                }
                source_time_sec.max(0.0)
            }
            VideoOverflow::Transparent => {
                if source_time_sec < 0.0 || source_time_sec >= self.total_duration_sec {
                    return None;
                }
                source_time_sec
            }
        };
        let idx = self
            .cumulative_sec
            .partition_point(|&end_sec| end_sec <= t + 1e-9);
        Some(idx.min(self.frames.len() - 1))
    }
}

#[derive(Debug)]
pub enum StoredImageAsset {
    Raster(Arc<SharedRgbaImage>),
    Animated(Arc<AnimatedRasterAsset>),
    Svg(Arc<Vec<u8>>),
}

/// Decoded external video frame passed from `framex-media` into `framex-render`.
#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8888 premultiplied pixels (4 bytes/pixel).
    pub rgba: Arc<Vec<u8>>,
}

/// Cached baked bitmap for a `cache_key` layer along with its local-space logical origin & bake scale.
#[derive(Debug)]
pub struct CachedLayerEntry {
    pub origin_x: f32,
    pub origin_y: f32,
    pub scale: f32,
    pub image: Arc<SharedRgbaImage>,
}

/// Byte-budgeted LRU cache for baked `cache_key` static layers, shared across all render threads.
pub struct SharedLayerCache {
    inner: Mutex<LayerCacheInner>,
}

struct LayerCacheInner {
    budget_bytes: usize,
    used_bytes: usize,
    hits: u64,
    misses: u64,
    lru: LruCache<String, Arc<CachedLayerEntry>>,
}

impl SharedLayerCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(4096).expect("non-zero");
        Self {
            inner: Mutex::new(LayerCacheInner {
                budget_bytes: budget_bytes.max(16 * 1024 * 1024),
                used_bytes: 0,
                hits: 0,
                misses: 0,
                lru: LruCache::new(cap),
            }),
        }
    }

    pub fn ensure_min_budget(&self, min_bytes: usize) {
        let mut guard = self.inner.lock().expect("layer cache poisoned");
        let target = min_bytes.max(16 * 1024 * 1024);
        if target > guard.budget_bytes {
            guard.budget_bytes = target;
        }
    }

    pub fn get(&self, key: &str) -> Option<Arc<CachedLayerEntry>> {
        let mut guard = self.inner.lock().expect("layer cache poisoned");
        if let Some(val) = guard.lru.get(key).cloned() {
            guard.hits += 1;
            Some(val)
        } else {
            guard.misses += 1;
            None
        }
    }

    pub fn insert(&self, key: String, entry: Arc<CachedLayerEntry>) {
        let bytes = entry.image.byte_len();
        let mut guard = self.inner.lock().expect("layer cache poisoned");
        if bytes > guard.budget_bytes {
            return;
        }
        if let Some(old) = guard.lru.put(key, entry) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old.image.byte_len());
        }
        guard.used_bytes += bytes;
        while guard.used_bytes > guard.budget_bytes {
            if let Some((_, evicted)) = guard.lru.pop_lru() {
                guard.used_bytes = guard.used_bytes.saturating_sub(evicted.image.byte_len());
            } else {
                break;
            }
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        let guard = self.inner.lock().expect("layer cache poisoned");
        (guard.hits, guard.misses)
    }
}

/// Thread-safe byte-budgeted LRU cache for streaming `ImageSequence` frames (on-demand decode,
/// avoiding eagerly loading hundreds of sequence frames into RAM).
pub struct SharedImageSequenceCache {
    inner: Mutex<SeqCacheInner>,
}

struct SeqCacheInner {
    budget_bytes: usize,
    used_bytes: usize,
    hits: u64,
    misses: u64,
    lru: LruCache<(String, usize), Arc<SharedRgbaImage>>,
}

impl SharedImageSequenceCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(2048).expect("non-zero");
        Self {
            inner: Mutex::new(SeqCacheInner {
                budget_bytes: budget_bytes.max(32 * 1024 * 1024),
                used_bytes: 0,
                hits: 0,
                misses: 0,
                lru: LruCache::new(cap),
            }),
        }
    }

    pub fn ensure_min_budget(&self, min_bytes: usize) {
        let mut guard = self.inner.lock().expect("sequence cache poisoned");
        let target = min_bytes.max(32 * 1024 * 1024);
        if target > guard.budget_bytes {
            guard.budget_bytes = target;
        }
    }

    pub fn get(&self, asset_id: &str, index: usize) -> Option<Arc<SharedRgbaImage>> {
        let mut guard = self.inner.lock().expect("sequence cache poisoned");
        let key = (asset_id.to_string(), index);
        if let Some(val) = guard.lru.get(&key).cloned() {
            guard.hits += 1;
            Some(val)
        } else {
            guard.misses += 1;
            None
        }
    }

    pub fn insert(&self, asset_id: String, index: usize, img: Arc<SharedRgbaImage>) {
        let bytes = img.byte_len();
        let mut guard = self.inner.lock().expect("sequence cache poisoned");
        if bytes > guard.budget_bytes {
            return;
        }
        let key = (asset_id, index);
        if let Some(old) = guard.lru.put(key, img) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old.byte_len());
        }
        guard.used_bytes += bytes;
        while guard.used_bytes > guard.budget_bytes {
            if let Some((_, evicted)) = guard.lru.pop_lru() {
                guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_len());
            } else {
                break;
            }
        }
    }

    pub fn stats(&self) -> (u64, u64, usize) {
        let guard = self.inner.lock().expect("sequence cache poisoned");
        (guard.hits, guard.misses, guard.used_bytes)
    }
}

/// Decodes an encoded image file (PNG/JPEG/WebP/etc.) into premultiplied RGBA8888 pixels.
fn decode_raster_file(path: &str, id: &str) -> Result<SharedRgbaImage, RenderError> {
    let bytes = fs::read(path).map_err(|source| RenderError::AssetIo {
        path: path.to_string(),
        source,
    })?;
    decode_raster_bytes(&bytes, path, id)
}

/// Decodes a local raster image (PNG/JPEG/WebP/GIF/BMP/ICO) into oriented premultiplied sRGB RGBA8888 pixels.
pub fn decode_image_file_rgba(path: &str) -> Result<SharedRgbaImage, RenderError> {
    decode_raster_file(path, path)
}

fn open_skia_codec(data: Data) -> Option<Codec<'static>> {
    use skia_safe::codec::{
        bmp_decoder, gif_decoder, ico_decoder, jpeg_decoder, png_decoder, webp_decoder,
    };
    let decoders = [
        jpeg_decoder::decoder(),
        png_decoder::decoder(),
        webp_decoder::decoder(),
        gif_decoder::decoder(),
        bmp_decoder::decoder(),
        ico_decoder::decoder(),
    ];
    Codec::from_data_with_decoders(data.clone(), &decoders).or_else(|| Codec::from_data(data))
}

fn decode_raster_bytes(bytes: &[u8], path: &str, id: &str) -> Result<SharedRgbaImage, RenderError> {
    let data = Data::new_copy(bytes);
    if let Some(mut sk_codec) = open_skia_codec(data.clone()) {
        let dims = sk_codec.dimensions();
        if dims.width > 0 && dims.height > 0 {
            let w = dims.width as u32;
            let h = dims.height as u32;
            let row_bytes = (w as usize) * 4;
            let alpha_ty = if sk_codec.info().alpha_type() == AlphaType::Opaque {
                AlphaType::Opaque
            } else {
                AlphaType::Premul
            };
            let raw_info = ImageInfo::new(
                dims,
                ColorType::RGBA8888,
                alpha_ty,
                Some(ColorSpace::new_srgb()),
            );
            let mut raw_pixels = vec![0u8; row_bytes * (h as usize)];
            let res = sk_codec.get_pixels_with_options(&raw_info, &mut raw_pixels, row_bytes, None);
            if matches!(res, codec::Result::Success | codec::Result::IncompleteInput) {
                let origin = sk_codec.origin();
                if origin == EncodedOrigin::TopLeft {
                    return Ok(SharedRgbaImage {
                        width: w,
                        height: h,
                        pixels: raw_pixels,
                    });
                }
                let (dst_w, dst_h) = if origin.swaps_width_height() { (h, w) } else { (w, h) };
                if let Some(raw_img) =
                    skia_safe::images::raster_from_data(&raw_info, Data::new_copy(&raw_pixels), row_bytes)
                {
                    let dst_info = ImageInfo::new(
                        (dst_w as i32, dst_h as i32),
                        ColorType::RGBA8888,
                        AlphaType::Premul,
                        Some(ColorSpace::new_srgb()),
                    );
                    if let Some(mut surf) = surfaces::raster(&dst_info, None, None) {
                        let canvas = surf.canvas();
                        canvas.clear(skia_safe::Color::TRANSPARENT);
                        let mat = origin.to_matrix((dst_w as i32, dst_h as i32));
                        canvas.concat(&mat);
                        canvas.draw_image(&raw_img, (0.0, 0.0), None);
                        let mut pixels = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
                        if surf.read_pixels(&dst_info, &mut pixels, (dst_w as usize) * 4, (0, 0)) {
                            return Ok(SharedRgbaImage {
                                width: dst_w,
                                height: dst_h,
                                pixels,
                            });
                        }
                    }
                }
            }
        }
    }

    let img = skia_safe::Image::from_encoded(data).ok_or_else(|| RenderError::ImageDecode {
        id: id.to_string(),
        path: path.to_string(),
    })?;
    let w = img.width() as u32;
    let h = img.height() as u32;
    let info = ImageInfo::new(
        (w as i32, h as i32),
        ColorType::RGBA8888,
        AlphaType::Premul,
        Some(ColorSpace::new_srgb()),
    );
    let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
    if !img.read_pixels(
        &info,
        &mut pixels,
        (w as usize) * 4,
        (0, 0),
        skia_safe::image::CachingHint::Disallow,
    ) {
        return Err(RenderError::ImageDecode {
            id: id.to_string(),
            path: path.to_string(),
        });
    }
    Ok(SharedRgbaImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Decodes an encoded image (PNG/JPEG/WebP/GIF) via Skia's native `Codec`.
/// Automatically detects multi-frame animated GIF and animated WebP assets.
fn decode_image_asset_bytes(
    bytes: &[u8],
    path: &str,
    id: &str,
) -> Result<StoredImageAsset, RenderError> {
    let data = Data::new_copy(bytes);
    if let Some(mut sk_codec) = open_skia_codec(data) {
        let frame_count = sk_codec.get_frame_count();
        if frame_count > 1 {
            let dims = sk_codec.dimensions();
            if dims.width > 0 && dims.height > 0 {
                let w = dims.width as u32;
                let h = dims.height as u32;
                let row_bytes = (w as usize) * 4;
                let byte_len = row_bytes * (h as usize);
                let info = ImageInfo::new(
                    (w as i32, h as i32),
                    ColorType::RGBA8888,
                    AlphaType::Premul,
                    Some(ColorSpace::new_srgb()),
                );

                let mut frames: Vec<Arc<SharedRgbaImage>> = Vec::with_capacity(frame_count);
                let mut cumulative_sec: Vec<f64> = Vec::with_capacity(frame_count);
                let mut total_sec = 0.0f64;

                for i in 0..frame_count {
                    let fi = sk_codec.get_frame_info(i);
                    let mut pixels = vec![0u8; byte_len];
                    let mut opts = codec::Options {
                        frame_index: i,
                        ..Default::default()
                    };
                    if let Some(info_i) = fi {
                        if info_i.required_frame != codec::NO_FRAME {
                            let req = info_i.required_frame as usize;
                            if let Some(prev) = frames.get(req) {
                                pixels.copy_from_slice(&prev.pixels);
                                opts.prior_frame = Some(req);
                            }
                        }
                    }
                    let res = sk_codec.get_pixels_with_options(
                        &info,
                        &mut pixels,
                        row_bytes,
                        Some(&opts),
                    );
                    if !matches!(res, codec::Result::Success | codec::Result::IncompleteInput) {
                        return Err(RenderError::ImageDecode {
                            id: id.to_string(),
                            path: path.to_string(),
                        });
                    }
                    // Standard browser/GIF convention: duration <= 0ms defaults to 100ms (0.1s).
                    let dur_ms = fi.map(|f| f.duration).unwrap_or(100);
                    let dur_sec = if dur_ms <= 0 {
                        0.1
                    } else {
                        (dur_ms as f64) / 1000.0
                    };
                    total_sec += dur_sec;
                    cumulative_sec.push(total_sec);
                    frames.push(Arc::new(SharedRgbaImage {
                        width: w,
                        height: h,
                        pixels,
                    }));
                }

                return Ok(StoredImageAsset::Animated(Arc::new(AnimatedRasterAsset {
                    width: w,
                    height: h,
                    frames,
                    cumulative_sec,
                    total_duration_sec: total_sec,
                })));
            }
        }
    }
    let decoded = decode_raster_bytes(bytes, path, id)?;
    Ok(StoredImageAsset::Raster(Arc::new(decoded)))
}

/// Immutable asset pool loaded once per render job and shared via `Arc` across all threads.
pub struct AssetPool {
    pub images: HashMap<String, StoredImageAsset>,
    pub image_sequences: HashMap<String, ImageSequenceAsset>,
    pub lotties: HashMap<String, Arc<Vec<u8>>>,
    pub fonts: Vec<(String, Arc<Vec<u8>>)>,
    pub layer_cache: SharedLayerCache,
    pub sequence_cache: SharedImageSequenceCache,
}

impl AssetPool {
    pub fn load(scene: &SceneDocument, cache_budget_mb: usize) -> Result<Arc<Self>, RenderError> {
        let mut images = HashMap::with_capacity(scene.images.len());
        for asset in &scene.images {
            let bytes = fs::read(&asset.path).map_err(|source| RenderError::AssetIo {
                path: asset.path.clone(),
                source,
            })?;
            let is_svg = asset.path.to_ascii_lowercase().ends_with(".svg")
                || bytes
                    .iter()
                    .take(256)
                    .copied()
                    .collect::<Vec<_>>()
                    .windows(4)
                    .any(|w| w == b"<svg");
            if is_svg {
                images.insert(asset.id.clone(), StoredImageAsset::Svg(Arc::new(bytes)));
            } else {
                let stored = decode_image_asset_bytes(&bytes, &asset.path, &asset.id)?;
                images.insert(asset.id.clone(), stored);
            }
        }

        // Image sequences are NOT eagerly decoded — only descriptors are stored here and individual
        // frames are streamed on demand through `sequence_cache` (bounded byte-budget LRU).
        let mut image_sequences = HashMap::with_capacity(scene.image_sequences.len());
        for seq in &scene.image_sequences {
            image_sequences.insert(seq.id.clone(), seq.clone());
        }

        let mut lotties = HashMap::with_capacity(scene.lotties.len());
        for lot in &scene.lotties {
            let bytes = fs::read(&lot.path).map_err(|source| RenderError::AssetIo {
                path: lot.path.clone(),
                source,
            })?;
            validate_lottie_bytes(&bytes).map_err(|detail| RenderError::LottieLoad {
                id: lot.id.clone(),
                path: lot.path.clone(),
                detail,
            })?;
            lotties.insert(lot.id.clone(), Arc::new(bytes));
        }

        let mut fonts = Vec::with_capacity(scene.fonts.len());
        let fm = FontMgr::new();
        for font in &scene.fonts {
            let bytes = fs::read(&font.path).map_err(|source| RenderError::AssetIo {
                path: font.path.clone(),
                source,
            })?;
            // Validate font parses cleanly up-front (fail-closed)
            if fm.new_from_data(Data::new_copy(&bytes), None).is_none() {
                return Err(RenderError::FontLoad {
                    family: font.family.clone(),
                    path: font.path.clone(),
                });
            }
            fonts.push((font.family.clone(), Arc::new(bytes)));
        }

        let budget_bytes = cache_budget_mb.saturating_mul(1024 * 1024);
        Ok(Arc::new(Self {
            images,
            image_sequences,
            lotties,
            fonts,
            layer_cache: SharedLayerCache::new(budget_bytes),
            sequence_cache: SharedImageSequenceCache::new(budget_bytes),
        }))
    }

    /// Raises internal cache budgets dynamically when reused across larger operations (e.g. inspect -> render).
    pub fn ensure_min_budget(&self, min_budget_mb: usize) {
        let bytes = min_budget_mb.saturating_mul(1024 * 1024);
        self.layer_cache.ensure_min_budget(bytes);
        self.sequence_cache.ensure_min_budget(bytes);
    }

    /// Loads (or retrieves from byte-budgeted LRU cache) one frame of a declared `ImageSequence`.
    pub fn load_sequence_frame(&self, asset_id: &str, index: usize) -> Option<Arc<SharedRgbaImage>> {
        if let Some(hit) = self.sequence_cache.get(asset_id, index) {
            return Some(hit);
        }
        let seq = self.image_sequences.get(asset_id)?;
        let path = seq.resolve_path(index)?;
        let decoded = decode_raster_file(&path, asset_id).ok()?;
        let arc = Arc::new(decoded);
        self.sequence_cache
            .insert(asset_id.to_string(), index, Arc::clone(&arc));
        Some(arc)
    }

    /// Creates a thread-local Skia FontCollection registering all custom scene fonts + system fallback.
    pub fn build_font_collection(&self) -> FontCollection {
        let mut fc = FontCollection::new();
        let sys_fm = FontMgr::new();
        if !self.fonts.is_empty() {
            let mut provider = TypefaceFontProvider::new();
            for (family, bytes) in &self.fonts {
                if let Some(tf) = sys_fm.new_from_data(Data::new_copy(bytes.as_slice()), None) {
                    provider.register_typeface(tf, Some(family.as_str()));
                }
            }
            fc.set_asset_font_manager(Some(provider.into()));
        }
        fc.set_default_font_manager(sys_fm, None);
        fc
    }
}

/// Fail-closed validation of every SkSL `RuntimeEffect` shader declared in a `SceneDocument`.
pub fn validate_scene_sksl(scene: &SceneDocument) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut compiled: HashMap<String, Result<RuntimeEffect, String>> = HashMap::new();

    fn check_spec(
        spec: &SkslShaderSpec,
        path: &str,
        is_layer_filter: bool,
        compiled: &mut HashMap<String, Result<RuntimeEffect, String>>,
        diags: &mut Vec<Diagnostic>,
    ) {
        if spec.sksl.trim().is_empty() {
            return;
        }
        if !compiled.contains_key(&spec.sksl) {
            let res = RuntimeEffect::make_for_shader(&spec.sksl, None);
            compiled.insert(spec.sksl.clone(), res);
        }
        match compiled.get(&spec.sksl).unwrap() {
            Err(err) => {
                diags.push(Diagnostic::new(
                    format!("{path}.sksl"),
                    "SKSL_COMPILE_ERROR",
                    err.trim().to_string(),
                ));
            }
            Ok(effect) => {
                if is_layer_filter && effect.find_child(&spec.child_name).is_none() {
                    diags.push(Diagnostic::new(
                        format!("{path}.child_name"),
                        "SKSL_MISSING_CHILD_SHADER",
                        format!(
                            "layer filter SkSL shader must declare `uniform shader {};`",
                            spec.child_name
                        ),
                    ));
                }
                if is_layer_filter && spec.image_uniforms.contains_key(&spec.child_name) {
                    diags.push(Diagnostic::new(
                        format!("{path}.image_uniforms.{}", spec.child_name),
                        "SKSL_CHILD_NAME_COLLISION",
                        format!(
                            "image_uniforms key '{}' collides with layer filter child_name",
                            spec.child_name
                        ),
                    ));
                }
                for uname in spec.image_uniforms.keys() {
                    if effect.find_child(uname).is_none() {
                        diags.push(Diagnostic::new(
                            format!("{path}.image_uniforms.{uname}"),
                            "SKSL_MISSING_CHILD_SHADER",
                            format!("SkSL shader does not declare `uniform shader {uname};`"),
                        ));
                    }
                }

                let check_builtin = |name: &str, expected: SkUniformType, expected_name: &str, diags: &mut Vec<Diagnostic>| {
                    if let Some(u) = effect.find_uniform(name) {
                        if u.count() != 1 || u.ty() != expected {
                            diags.push(Diagnostic::new(
                                format!("{path}.sksl"),
                                "SKSL_UNIFORM_TYPE_MISMATCH",
                                format!("built-in uniform '{name}' must be non-array `{expected_name}`"),
                            ));
                        }
                    }
                };
                check_builtin("u_time", SkUniformType::Float, "float", diags);
                check_builtin("u_frame", SkUniformType::Float, "float", diags);
                check_builtin("u_resolution", SkUniformType::Float2, "float2", diags);

                let mut seen_uniforms = HashSet::new();
                for (uname, uval) in &spec.uniforms {
                    if !seen_uniforms.insert(uname.as_str()) {
                        continue;
                    }
                    match effect.find_uniform(uname) {
                        None => {
                            diags.push(Diagnostic::new(
                                format!("{path}.uniforms.{uname}"),
                                "SKSL_UNKNOWN_UNIFORM",
                                format!("SkSL shader does not declare uniform '{uname}'"),
                            ));
                        }
                        Some(u) => {
                            let (expected_ty, expected_label) = match uval {
                                ShaderUniformValue::Float { .. } => (SkUniformType::Float, "float"),
                                ShaderUniformValue::Vec2 { .. } => (SkUniformType::Float2, "float2"),
                                ShaderUniformValue::Vec3 { .. } => (SkUniformType::Float3, "float3"),
                                ShaderUniformValue::Vec4 { .. } | ShaderUniformValue::Color { .. } => {
                                    (SkUniformType::Float4, "float4")
                                }
                                ShaderUniformValue::Int { .. } => (SkUniformType::Int, "int"),
                            };
                            if u.count() != 1 || u.ty() != expected_ty {
                                diags.push(Diagnostic::new(
                                    format!("{path}.uniforms.{uname}"),
                                    "SKSL_UNIFORM_TYPE_MISMATCH",
                                    format!(
                                        "SkSL uniform '{uname}' type mismatch: expected `{expected_label}`, shader declares {:?} (count={})",
                                        u.ty(),
                                        u.count()
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    fn walk_fill(
        fill: &Option<PaintFill>,
        path: &str,
        compiled: &mut HashMap<String, Result<RuntimeEffect, String>>,
        diags: &mut Vec<Diagnostic>,
    ) {
        if let Some(PaintFill::Sksl(spec)) = fill {
            check_spec(spec, path, false, compiled, diags);
        }
    }

    fn walk_stroke(
        stroke: &Option<StrokeSpec>,
        path: &str,
        compiled: &mut HashMap<String, Result<RuntimeEffect, String>>,
        diags: &mut Vec<Diagnostic>,
    ) {
        if let Some(st) = stroke {
            walk_fill(&st.fill, &format!("{path}.fill"), compiled, diags);
        }
    }

    fn walk_layer(
        layer: &LayerNode,
        path: &str,
        compiled: &mut HashMap<String, Result<RuntimeEffect, String>>,
        diags: &mut Vec<Diagnostic>,
    ) {
        if let Some(f) = &layer.filter {
            if let Some(sh) = &f.shader {
                check_spec(sh, &format!("{path}.filter.shader"), true, compiled, diags);
            }
        }
        if let Some(m) = &layer.matte {
            walk_layer(&m.layer, &format!("{path}.matte.layer"), compiled, diags);
        }
        match &layer.kind {
            LayerKind::Group { children, .. } => {
                for (i, ch) in children.iter().enumerate() {
                    walk_layer(ch, &format!("{path}.children[{i}]"), compiled, diags);
                }
            }
            LayerKind::Layout {
                fill,
                stroke,
                children,
                ..
            } => {
                walk_fill(fill, &format!("{path}.fill"), compiled, diags);
                walk_stroke(stroke, &format!("{path}.stroke"), compiled, diags);
                for (i, ch) in children.iter().enumerate() {
                    walk_layer(ch, &format!("{path}.children[{i}]"), compiled, diags);
                }
            }
            LayerKind::Rect { fill, stroke, .. }
            | LayerKind::Circle { fill, stroke, .. }
            | LayerKind::Polygon { fill, stroke, .. }
            | LayerKind::Path { fill, stroke, .. } => {
                walk_fill(fill, &format!("{path}.fill"), compiled, diags);
                walk_stroke(stroke, &format!("{path}.stroke"), compiled, diags);
            }
            LayerKind::Text { stroke, runs, .. } => {
                walk_stroke(stroke, &format!("{path}.stroke"), compiled, diags);
                for (i, r) in runs.iter().enumerate() {
                    walk_stroke(&r.stroke, &format!("{path}.runs[{i}].stroke"), compiled, diags);
                }
            }
            LayerKind::MeshWarp { fill, .. } => {
                walk_fill(fill, &format!("{path}.fill"), compiled, diags);
            }
            _ => {}
        }
    }

    for (i, layer) in scene.layers.iter().enumerate() {
        walk_layer(layer, &format!("scene.layers[{i}]"), &mut compiled, &mut diags);
    }
    diags
}

/// Metadata extracted from static images, SVGs, and animated GIF / animated WebP files via Skia.
#[derive(Debug, Clone)]
pub struct ImageInspectInfo {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub has_alpha: bool,
    pub is_animated: bool,
    pub frame_count: u64,
    pub duration_sec: Option<f64>,
    pub fps: f64,
}

/// Inspects a local image/GIF/WebP/SVG file via Skia (`Codec` / `svg::Dom`).
/// Returns `Ok(None)` when the file is not an image format (e.g., MP4/WebM/WAV/MP3) so the caller
/// can hand off to FFmpeg without error.
pub fn inspect_image_file(path: &str) -> Result<Option<ImageInspectInfo>, RenderError> {
    let bytes = fs::read(path).map_err(|source| RenderError::AssetIo {
        path: path.into(),
        source,
    })?;
    if bytes.is_empty() {
        return Ok(None);
    }

    // 1. SVG detection (extension or XML/SVG prefix)
    let is_svg_ext = path.to_ascii_lowercase().ends_with(".svg");
    let trimmed = bytes
        .iter()
        .position(|&b| !b.is_ascii_whitespace())
        .map(|i| &bytes[i..])
        .unwrap_or(&bytes);
    if is_svg_ext || trimmed.starts_with(b"<svg") || trimmed.starts_with(b"<?xml") {
        let fm = FontMgr::new();
        if let Ok(dom) = skia_safe::svg::Dom::from_bytes(&bytes, fm) {
            let root = dom.root();
            let sz = root.intrinsic_size();
            let vb = root.view_box();
            let (w, h) = if sz.width > 0.0 && sz.height > 0.0 {
                (sz.width.round() as u32, sz.height.round() as u32)
            } else if let Some(r) = vb {
                (r.width().round().max(1.0) as u32, r.height().round().max(1.0) as u32)
            } else {
                (0, 0)
            };
            return Ok(Some(ImageInspectInfo {
                width: w,
                height: h,
                format: "svg".to_string(),
                has_alpha: true,
                is_animated: false,
                frame_count: 1,
                duration_sec: None,
                fps: 0.0,
            }));
        }
    }

    // 2. Raster & animated raster (PNG, JPEG, GIF, WebP, BMP, ICO) via Skia Codec
    let data = Data::new_copy(&bytes);
    let Some(mut codec) = Codec::from_data(data) else {
        return Ok(None);
    };
    let info = codec.info();
    let width = info.width().max(0) as u32;
    let height = info.height().max(0) as u32;
    let has_alpha = info.alpha_type() != AlphaType::Opaque;
    let format = format!("{:?}", codec.encoded_format()).to_ascii_lowercase();
    let frame_count = codec.get_frame_count().max(1);
    let is_animated = frame_count > 1;
    let (duration_sec, fps) = if is_animated {
        let mut total_ms = 0.0f64;
        for i in 0..frame_count {
            let d = codec.get_frame_info(i).map(|fi| fi.duration).unwrap_or(100);
            total_ms += if d <= 0 { 100.0 } else { d as f64 };
        }
        let dur = total_ms / 1000.0;
        let est_fps = if dur > 1e-6 {
            (frame_count as f64) / dur
        } else {
            0.0
        };
        (Some(dur), est_fps)
    } else {
        (None, 0.0)
    };

    Ok(Some(ImageInspectInfo {
        width,
        height,
        format,
        has_alpha,
        is_animated,
        frame_count: frame_count as u64,
        duration_sec,
        fps,
    }))
}

/// Fail-closed validation of declared Lottie JSON assets on disk via ThorVG.
pub fn validate_scene_lotties(scene: &SceneDocument) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for (i, lot) in scene.lotties.iter().enumerate() {
        let p = format!("scene.lotties[{i}]");
        if let Ok(bytes) = fs::read(&lot.path) {
            if let Err(detail) = validate_lottie_bytes(&bytes) {
                diags.push(Diagnostic::new(
                    p,
                    "INVALID_LOTTIE_ASSET",
                    format!("lottie asset '{}' failed to parse: {detail}", lot.id),
                ));
            }
        }
    }
    diags
}
