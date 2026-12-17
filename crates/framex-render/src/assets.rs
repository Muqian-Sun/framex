//! Thread-safe Arc-shared asset pool (decoded images, SVG data, custom fonts) and byte-budgeted LRU layer cache.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use framex_ir::{
    Diagnostic, ImageSequenceAsset, LayerKind, LayerNode, PaintFill, SceneDocument, SkslShaderSpec,
};
use lru::LruCache;
use skia_safe::textlayout::{FontCollection, TypefaceFontProvider};
use skia_safe::{AlphaType, ColorType, Data, FontMgr, Image, ImageInfo, RuntimeEffect};
use thiserror::Error;

use crate::lottie::validate_lottie_bytes;
use crate::scene3d::{load_model_3d_file, LoadedModel3d};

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
    #[error("failed to load 3D model asset '{id}' ({path}): {detail}")]
    Model3dLoad {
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

#[derive(Debug)]
pub enum StoredImageAsset {
    Raster(Arc<SharedRgbaImage>),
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
    budget_bytes: usize,
    inner: Mutex<LayerCacheInner>,
}

struct LayerCacheInner {
    used_bytes: usize,
    hits: u64,
    misses: u64,
    lru: LruCache<String, Arc<CachedLayerEntry>>,
}

impl SharedLayerCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(4096).expect("non-zero");
        Self {
            budget_bytes: budget_bytes.max(16 * 1024 * 1024),
            inner: Mutex::new(LayerCacheInner {
                used_bytes: 0,
                hits: 0,
                misses: 0,
                lru: LruCache::new(cap),
            }),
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
        if bytes > self.budget_bytes {
            return;
        }
        let mut guard = self.inner.lock().expect("layer cache poisoned");
        if let Some(old) = guard.lru.put(key, entry) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old.image.byte_len());
        }
        guard.used_bytes += bytes;
        while guard.used_bytes > self.budget_bytes {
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
    budget_bytes: usize,
    inner: Mutex<SeqCacheInner>,
}

struct SeqCacheInner {
    used_bytes: usize,
    hits: u64,
    misses: u64,
    lru: LruCache<(String, usize), Arc<SharedRgbaImage>>,
}

impl SharedImageSequenceCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(2048).expect("non-zero");
        Self {
            budget_bytes: budget_bytes.max(32 * 1024 * 1024),
            inner: Mutex::new(SeqCacheInner {
                used_bytes: 0,
                hits: 0,
                misses: 0,
                lru: LruCache::new(cap),
            }),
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
        if bytes > self.budget_bytes {
            return;
        }
        let mut guard = self.inner.lock().expect("sequence cache poisoned");
        let key = (asset_id, index);
        if let Some(old) = guard.lru.put(key, img) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old.byte_len());
        }
        guard.used_bytes += bytes;
        while guard.used_bytes > self.budget_bytes {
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

fn decode_raster_bytes(bytes: &[u8], path: &str, id: &str) -> Result<SharedRgbaImage, RenderError> {
    let data = Data::new_copy(bytes);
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
        None,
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

/// Immutable asset pool loaded once per render job and shared via `Arc` across all threads.
pub struct AssetPool {
    pub images: HashMap<String, StoredImageAsset>,
    pub image_sequences: HashMap<String, ImageSequenceAsset>,
    pub lotties: HashMap<String, Arc<Vec<u8>>>,
    pub models_3d: HashMap<String, Arc<LoadedModel3d>>,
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
                let decoded = decode_raster_bytes(&bytes, &asset.path, &asset.id)?;
                images.insert(asset.id.clone(), StoredImageAsset::Raster(Arc::new(decoded)));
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

        let mut models_3d = HashMap::with_capacity(scene.models_3d.len());
        for m3 in &scene.models_3d {
            let loaded = load_model_3d_file(&m3.path, &m3.id)?;
            models_3d.insert(m3.id.clone(), Arc::new(loaded));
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
            models_3d,
            fonts,
            layer_cache: SharedLayerCache::new(budget_bytes),
            sequence_cache: SharedImageSequenceCache::new(budget_bytes),
        }))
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
                for uname in spec.image_uniforms.keys() {
                    if effect.find_child(uname).is_none() {
                        diags.push(Diagnostic::new(
                            format!("{path}.image_uniforms.{uname}"),
                            "SKSL_MISSING_CHILD_SHADER",
                            format!("SkSL shader does not declare `uniform shader {uname};`"),
                        ));
                    }
                }
                let mut seen_uniforms = HashSet::new();
                for uname in spec.uniforms.keys() {
                    if seen_uniforms.insert(uname.as_str()) && effect.find_uniform(uname).is_none() {
                        diags.push(Diagnostic::new(
                            format!("{path}.uniforms.{uname}"),
                            "SKSL_UNKNOWN_UNIFORM",
                            format!("SkSL shader does not declare uniform '{uname}'"),
                        ));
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
            LayerKind::Rect { fill, .. }
            | LayerKind::Circle { fill, .. }
            | LayerKind::Polygon { fill, .. }
            | LayerKind::Path { fill, .. }
            | LayerKind::MeshWarp { fill, .. } => {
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
