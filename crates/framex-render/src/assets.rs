//! Thread-safe Arc-shared asset pool (decoded images, SVG data, custom fonts) and byte-budgeted LRU layer cache.

use std::collections::HashMap;
use std::fs;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use framex_ir::SceneDocument;
use lru::LruCache;
use skia_safe::textlayout::{FontCollection, TypefaceFontProvider};
use skia_safe::{AlphaType, ColorType, Data, FontMgr, Image, ImageInfo};
use thiserror::Error;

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
    #[error("failed to load font '{family}' ({path})")]
    FontLoad { family: String, path: String },
    #[error("failed to initialize Skia surface ({width}x{height})")]
    SurfaceInit { width: u32, height: u32 },
    #[error("failed to read pixels from Skia surface")]
    ReadPixels,
    #[error("failed to encode PNG")]
    PngEncode,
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

/// Immutable asset pool loaded once per render job and shared via `Arc` across all threads.
pub struct AssetPool {
    pub images: HashMap<String, StoredImageAsset>,
    pub fonts: Vec<(String, Arc<Vec<u8>>)>,
    pub layer_cache: SharedLayerCache,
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
                let data = Data::new_copy(&bytes);
                let img = skia_safe::Image::from_encoded(data).ok_or_else(|| {
                    RenderError::ImageDecode {
                        id: asset.id.clone(),
                        path: asset.path.clone(),
                    }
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
                        id: asset.id.clone(),
                        path: asset.path.clone(),
                    });
                }
                images.insert(
                    asset.id.clone(),
                    StoredImageAsset::Raster(Arc::new(SharedRgbaImage {
                        width: w,
                        height: h,
                        pixels,
                    })),
                );
            }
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

        Ok(Arc::new(Self {
            images,
            fonts,
            layer_cache: SharedLayerCache::new(cache_budget_mb * 1024 * 1024),
        }))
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
