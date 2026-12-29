//! framex-engine: Dual-track CPU/GPU orchestrator, 4-stage overlapped pipeline
//! (sequential video prefetch -> GPU/CPU Skia render -> parallel SIMD YUV -> decoupled multi-output encoders),
//! true frameKey dedup, CPU chunked lossless concat, persistent AssetPool reuse, and still/grid QC.

pub mod captions;
pub mod code_highlight;
pub mod preview;

pub use captions::{parse_captions, CaptionCue, CaptionWord, ParsedCaptions};
pub use code_highlight::{highlight_code, HighlightedCode, HighlightedLine, HighlightedToken};
pub use framex_media::{
    analyze_audio, AudioAnalysisOptions, AudioAnalysisReport, AudioStreamInfo, MediaInfo,
    VideoStreamInfo,
};
pub use preview::{run_preview_server, PreviewReadyInfo};

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use base64::Engine as _;
use crossbeam_channel::bounded;
use framex_ir::*;
use framex_media::{
    concat_and_mux, convert_rgba_to_packed_yuv, init_ffmpeg_logging, inspect_media_ffmpeg,
    mix_audio_tracks, pack_yuv420_planes, packed_yuv_buffer_size, probe_media_capabilities,
    resolve_encoder, AudioStreamWriter, DirectYuvFormat, DirectYuvFrame, EncodedOutputInfo,
    HostMediaCapabilities, MediaError, MixedAudio, VideoDecoderPool, VideoStreamEncoder,
};
use framex_render::{
    compose_grid_png, decode_image_file_rgba, encode_rgba_png, fit_text_size, inspect_image_file,
    inspect_scene_layout, measure_text_metrics, probe_gpu, validate_scene_lotties,
    validate_scene_sksl, ActiveBackend, AssetPool, DecodedVideoFrame, RenderError, RenderSession,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("validation failed with {} error(s)", .0.len())]
    Validation(Vec<Diagnostic>),
    #[error("render error: {0}")]
    Render(#[from] RenderError),
    #[error("media error: {0}")]
    Media(#[from] MediaError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("engine error: {0}")]
    Other(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostProbeReport {
    pub engine_version: String,
    pub protocol_version: u32,
    pub gpu_available: bool,
    pub gpu_backend: String,
    pub gpu_device: Option<String>,
    pub gpu_detail: String,
    pub media: HostMediaCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StillResult {
    pub output_path: String,
    pub frame: u32,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StillBytesResult {
    pub frame: u32,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub png_base64: String,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageDiffReport {
    pub width: u32,
    pub height: u32,
    pub identical: bool,
    pub ssim: f64,
    pub psnr_db: Option<f64>,
    pub max_channel_diff: u8,
    pub mean_abs_diff: f64,
    pub diff_pixel_ratio: f64,
    pub diff_output_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridResult {
    pub output_path: String,
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub backend: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub done: u32,
    pub total: u32,
    pub fps: f64,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderResult {
    pub scene_id: String,
    pub frames_rendered: u32,
    pub dedup_hits: u32,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub chunks: usize,
    pub workers: usize,
    pub elapsed_sec: f64,
    pub fps: f64,
    pub outputs: Vec<EncodedOutputInfo>,
}

/// Optional warm asset cache carried across requests in persistent `--sdk-session` mode so
/// AI Agents running `inspectLayout -> grid -> still -> render -> preview` skip repeated decoding.
pub struct SessionAssetCache {
    entries: lru::LruCache<String, Arc<AssetPool>>,
    hits: u64,
    misses: u64,
}

impl Default for SessionAssetCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionAssetCache {
    pub fn new() -> Self {
        Self {
            entries: lru::LruCache::new(NonZeroUsize::new(4).expect("non-zero")),
            hits: 0,
            misses: 0,
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn get_or_load(
        &mut self,
        scene: &SceneDocument,
        cache_budget_mb: usize,
    ) -> Result<Arc<AssetPool>, RenderError> {
        let key = asset_fingerprint(scene);
        if let Some(pool) = self.entries.get(&key) {
            self.hits += 1;
            pool.ensure_min_budget(cache_budget_mb);
            return Ok(Arc::clone(pool));
        }
        self.misses += 1;
        let pool = AssetPool::load(scene, cache_budget_mb)?;
        self.entries.put(key, Arc::clone(&pool));
        Ok(pool)
    }
}

fn file_stamp(path: &str) -> (u128, u64) {
    match fs::metadata(path) {
        Ok(m) => {
            let mtime_ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (mtime_ns, m.len())
        }
        Err(_) => (0, 0),
    }
}

fn asset_fingerprint(scene: &SceneDocument) -> String {
    let mut parts = Vec::with_capacity(
        scene.images.len() + scene.image_sequences.len() + scene.lotties.len() + scene.fonts.len(),
    );
    for img in &scene.images {
        let (ns, len) = file_stamp(&img.path);
        parts.push(format!("i:{}={}@{}:{}", img.id, img.path, ns, len));
    }
    for seq in &scene.image_sequences {
        let first = seq.resolve_path(0).unwrap_or_default();
        let last = seq.resolve_path(seq.frame_count().saturating_sub(1)).unwrap_or_default();
        let (f_ns, f_len) = file_stamp(&first);
        let (l_ns, l_len) = file_stamp(&last);
        parts.push(format!(
            "seq:{}={}#{}@{}:{}#{}@{}:{}",
            seq.id,
            seq.frame_count(),
            first,
            f_ns,
            f_len,
            last,
            l_ns,
            l_len
        ));
    }
    for lot in &scene.lotties {
        let (ns, len) = file_stamp(&lot.path);
        parts.push(format!("lot:{}={}@{}:{}", lot.id, lot.path, ns, len));
    }
    for font in &scene.fonts {
        let (ns, len) = file_stamp(&font.path);
        parts.push(format!("f:{}={}@{}:{}", font.family, font.path, ns, len));
    }
    parts.join("|")
}

pub fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub fn probe_host() -> HostProbeReport {
    init_ffmpeg_logging();
    let gpu = probe_gpu();
    let media = probe_media_capabilities();
    HostProbeReport {
        engine_version: engine_version().to_string(),
        protocol_version: PROTOCOL_VERSION,
        gpu_available: gpu.available,
        gpu_backend: gpu.backend.as_str().to_string(),
        gpu_device: gpu.device_name,
        gpu_detail: gpu.detail,
        media,
    }
}

pub fn validate_document(scene: &SceneDocument, check_files: bool) -> Vec<Diagnostic> {
    let mut diags = validate_scene(scene, check_files);
    diags.extend(validate_scene_sksl(scene));
    if check_files {
        diags.extend(validate_scene_lotties(scene));
    }
    diags
}

#[allow(clippy::too_many_arguments)]
pub fn measure_text(
    fonts: &[FontAsset],
    text: &str,
    runs: &[TextRunSpec],
    max_width: Option<f32>,
    line_height: Option<f32>,
    font_family: &str,
    font_size: f32,
    font_weight: i32,
    italic: bool,
    letter_spacing: f32,
    max_lines: Option<usize>,
    ellipsis: Option<&str>,
) -> Result<TextMetrics, EngineError> {
    let mut diags = Vec::new();
    if !font_size.is_finite() || font_size <= 0.0 {
        diags.push(Diagnostic::new(
            "measure_text.font_size",
            "INVALID_FONT_SIZE",
            "font_size must be finite and > 0",
        ));
    }
    if let Some(mw) = max_width {
        if !mw.is_finite() || mw <= 0.0 {
            diags.push(Diagnostic::new(
                "measure_text.max_width",
                "INVALID_MAX_WIDTH",
                "max_width must be finite and > 0",
            ));
        }
    }
    if let Some(lh) = line_height {
        if !lh.is_finite() || lh <= 0.0 {
            diags.push(Diagnostic::new(
                "measure_text.line_height",
                "INVALID_LINE_HEIGHT",
                "line_height must be finite and > 0",
            ));
        }
    }
    for (i, font) in fonts.iter().enumerate() {
        if !Path::new(&font.path).exists() {
            diags.push(Diagnostic::new(
                format!("measure_text.fonts[{i}]"),
                "MISSING_ASSET_FILE",
                format!("font file does not exist: {}", font.path),
            ));
        }
    }
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    Ok(measure_text_metrics(
        fonts,
        text,
        runs,
        max_width,
        line_height,
        font_family,
        font_size,
        font_weight,
        italic,
        letter_spacing,
        max_lines,
        ellipsis,
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_text(
    fonts: &[FontAsset],
    text: &str,
    target_width: f32,
    target_height: Option<f32>,
    min_font_size: f32,
    max_font_size: f32,
    font_family: &str,
    font_weight: i32,
    italic: bool,
    letter_spacing: f32,
    line_height_ratio: Option<f32>,
    max_lines: Option<usize>,
    ellipsis: Option<&str>,
) -> Result<FitTextResult, EngineError> {
    let mut diags = Vec::new();
    if !target_width.is_finite() || target_width <= 0.0 {
        diags.push(Diagnostic::new(
            "fit_text.target_width",
            "INVALID_TARGET_SIZE",
            "target_width must be finite and > 0",
        ));
    }
    if let Some(th) = target_height {
        if !th.is_finite() || th <= 0.0 {
            diags.push(Diagnostic::new(
                "fit_text.target_height",
                "INVALID_TARGET_SIZE",
                "target_height must be finite and > 0",
            ));
        }
    }
    if !min_font_size.is_finite()
        || !max_font_size.is_finite()
        || min_font_size <= 0.0
        || max_font_size < min_font_size
    {
        diags.push(Diagnostic::new(
            "fit_text.font_size_range",
            "INVALID_FONT_SIZE",
            "require 0 < min_font_size <= max_font_size",
        ));
    }
    for (i, font) in fonts.iter().enumerate() {
        if !Path::new(&font.path).exists() {
            diags.push(Diagnostic::new(
                format!("fit_text.fonts[{i}]"),
                "MISSING_ASSET_FILE",
                format!("font file does not exist: {}", font.path),
            ));
        }
    }
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    Ok(fit_text_size(
        fonts,
        text,
        target_width,
        target_height,
        min_font_size,
        max_font_size,
        font_family,
        font_weight,
        italic,
        letter_spacing,
        line_height_ratio,
        max_lines,
        ellipsis,
    )?)
}

pub fn inspect_layout_with_cache(
    scene: &SceneDocument,
    frames: &[u32],
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<LayoutInspectResult, EngineError> {
    let diags = validate_document(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    for &f in frames {
        if f >= scene.total_frames {
            return Err(EngineError::Other(format!(
                "frame {f} out of bounds [0, {})",
                scene.total_frames
            )));
        }
    }
    let assets = match asset_cache {
        Some(cache) => cache.get_or_load(scene, 64)?,
        None => AssetPool::load(scene, 64)?,
    };
    Ok(inspect_scene_layout(scene, frames, &assets))
}

/// Inspects any local video, audio, static image, SVG, or animated GIF / WebP file in-process.
/// Images/SVGs/animated GIF & WebP are inspected via Skia `Codec` (exact animated frame count,
/// duration, alpha); video & audio containers are inspected via FFmpeg 8 (`rsmpeg`).
pub fn inspect_media(path: &str) -> Result<MediaInfo, EngineError> {
    init_ffmpeg_logging();
    let meta = fs::metadata(path)?;
    let size_bytes = meta.len();

    if let Some(img) = inspect_image_file(path)? {
        let media_type = if img.is_animated { "image" } else { "image" }.to_string();
        return Ok(MediaInfo {
            path: path.to_string(),
            media_type,
            format_name: img.format.clone(),
            size_bytes,
            duration_sec: img.duration_sec,
            bit_rate: None,
            video: Some(VideoStreamInfo {
                width: img.width,
                height: img.height,
                fps: img.fps,
                codec: img.format,
                pix_fmt: if img.has_alpha { "rgba" } else { "rgb24" }.to_string(),
                has_alpha: img.has_alpha,
                bit_rate: None,
                frame_count: Some(img.frame_count),
                rotation_deg: 0,
                is_animated: img.is_animated,
            }),
            audio: None,
        });
    }

    Ok(inspect_media_ffmpeg(path)?)
}

/// Analyzes an audio (or video-with-audio) file into frame-aligned RMS, peak, dBFS,
/// logarithmic FFT frequency bands (`realfft` SIMD), and Spectral Flux onset/beat frames.
pub fn analyze_audio_file(
    path: &str,
    opts: &AudioAnalysisOptions,
) -> Result<AudioAnalysisReport, EngineError> {
    init_ffmpeg_logging();
    Ok(analyze_audio(path, opts)?)
}

type FrameSamples = Vec<(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)>;

pub(crate) fn evaluate_frame_samples(
    scene: &SceneDocument,
    frame: u32,
    mut vpool: Option<&mut VideoDecoderPool>,
) -> Result<FrameSamples, MediaError> {
    let n = frame_motion_blur_samples(scene, frame);
    let mut out = Vec::with_capacity(n as usize);
    for k in 0..n {
        let eval = if n <= 1 {
            evaluate_frame(scene, frame)
        } else {
            evaluate_frame_sample(scene, frame, k, n)
        };
        let vframes = match vpool.as_deref_mut() {
            Some(pool) => fetch_video_frames_for_eval(&eval, pool)?,
            None => HashMap::new(),
        };
        out.push((eval, vframes));
    }
    Ok(out)
}

fn fetch_video_frames_for_eval(
    eval: &EvaluatedFrame,
    pool: &mut VideoDecoderPool,
) -> Result<HashMap<VideoFrameKey, DecodedVideoFrame>, MediaError> {
    let reqs = collect_video_requests(eval);
    let mut map = HashMap::with_capacity(reqs.len());
    for req in reqs {
        if map.contains_key(&req.key) {
            continue;
        }
        if let Some(df) = pool.fetch_frame_for_stream(
            &req.stream_key,
            &req.key.asset_id,
            req.source_time_sec,
            req.key.overflow,
        )? {
            map.insert(
                req.key,
                DecodedVideoFrame {
                    width: df.width,
                    height: df.height,
                    rgba: df.rgba,
                },
            );
        }
    }
    Ok(map)
}

pub fn render_still(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
    output_path: &str,
) -> Result<StillResult, EngineError> {
    render_still_with_cache(scene, frame, scale, backend, output_path, None)
}

fn render_still_png_inner(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<(Vec<u8>, u32, u32, String, Option<String>, f64), EngineError> {
    init_ffmpeg_logging();
    let t0 = Instant::now();
    let diags = validate_document(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    if frame >= scene.total_frames {
        return Err(EngineError::Other(format!(
            "frame {frame} out of bounds [0, {})",
            scene.total_frames
        )));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(EngineError::Other(format!("invalid scale {scale}")));
    }

    let assets = match asset_cache {
        Some(cache) => cache.get_or_load(scene, 256)?,
        None => AssetPool::load(scene, 256)?,
    };
    let mut session = RenderSession::new(scene.width, scene.height, scale, backend, assets)?;
    let mut vpool = VideoDecoderPool::new(&scene.videos);
    let samples = evaluate_frame_samples(scene, frame, Some(&mut vpool))?;
    let unpremul = scene.background.is_none();

    let png = session.render_samples_and_consume(&samples, unpremul, |rgba, w, h| {
        encode_rgba_png(rgba, w, h, unpremul)
    })??;
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok((
        png,
        session.pixel_width(),
        session.pixel_height(),
        session.active_backend().as_str().to_string(),
        session.fallback_reason().map(String::from),
        elapsed_ms,
    ))
}

pub fn render_still_with_cache(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
    output_path: &str,
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<StillResult, EngineError> {
    let (png, width, height, backend_name, fallback_reason, elapsed_ms) =
        render_still_png_inner(scene, frame, scale, backend, asset_cache)?;

    let out = Path::new(output_path);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out, &png)?;

    Ok(StillResult {
        output_path: output_path.to_string(),
        frame,
        width,
        height,
        bytes: png.len() as u64,
        backend: backend_name,
        fallback_reason,
        elapsed_ms,
    })
}

pub fn render_still_bytes(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
) -> Result<StillBytesResult, EngineError> {
    render_still_bytes_with_cache(scene, frame, scale, backend, None)
}

pub fn render_still_bytes_with_cache(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<StillBytesResult, EngineError> {
    let (png, width, height, backend_name, fallback_reason, elapsed_ms) =
        render_still_png_inner(scene, frame, scale, backend, asset_cache)?;
    let bytes = png.len() as u64;
    let png_base64 = base64::engine::general_purpose::STANDARD.encode(&png);
    Ok(StillBytesResult {
        frame,
        width,
        height,
        bytes,
        png_base64,
        backend: backend_name,
        fallback_reason,
        elapsed_ms,
    })
}

/// Compares two raster images (PNG/JPEG/WebP) via SSIM, PSNR (`iqa`), pixel diff statistics,
/// and optional highlighted diff heatmap PNG output.
pub fn compare_images(
    path_a: &str,
    path_b: &str,
    diff_output_path: Option<&str>,
    channel_threshold: u8,
) -> Result<ImageDiffReport, EngineError> {
    let a = decode_image_file_rgba(path_a)?;
    let b = decode_image_file_rgba(path_b)?;
    if (a.width, a.height) != (b.width, b.height) {
        return Err(EngineError::Other(format!(
            "compare_images dimension mismatch: '{}' is {}x{} while '{}' is {}x{}",
            path_a, a.width, a.height, path_b, b.width, b.height
        )));
    }
    let width = a.width;
    let height = a.height;
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut max_channel_diff = 0u8;
    let mut abs_diff_sum = 0u64;
    let mut diff_pixels = 0u64;
    let mut heatmap = if diff_output_path.is_some() {
        Vec::with_capacity(pixel_count * 4)
    } else {
        Vec::new()
    };

    for (pa, pb) in a.pixels.chunks_exact(4).zip(b.pixels.chunks_exact(4)) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        let da = pa[3].abs_diff(pb[3]);
        let px_max = dr.max(dg).max(db).max(da);
        if px_max > max_channel_diff {
            max_channel_diff = px_max;
        }
        abs_diff_sum += (dr as u64) + (dg as u64) + (db as u64) + (da as u64);
        let differs = px_max > channel_threshold;
        if differs {
            diff_pixels += 1;
        }
        if diff_output_path.is_some() {
            if differs {
                let mag = (px_max as u16).saturating_mul(4).min(255) as u8;
                let g = (255u8.saturating_sub(mag)).max(24);
                heatmap.extend_from_slice(&[255, g, 0, 255]);
            } else {
                let luma = ((0.299 * (pa[0] as f32)
                    + 0.587 * (pa[1] as f32)
                    + 0.114 * (pa[2] as f32))
                    * 0.3)
                    .clamp(0.0, 255.0) as u8;
                heatmap.extend_from_slice(&[luma, luma, luma, 255]);
            }
        }
    }

    let written_diff = if let Some(out_path) = diff_output_path {
        let png = encode_rgba_png(&heatmap, width, height, false)?;
        let out = Path::new(out_path);
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(out, &png)?;
        Some(out_path.to_string())
    } else {
        None
    };

    let img_a = iqa::Image::rgba8(width, height, a.pixels)
        .map_err(|e| EngineError::Other(format!("compare_images iqa buffer error: {e}")))?;
    let img_b = iqa::Image::rgba8(width, height, b.pixels)
        .map_err(|e| EngineError::Other(format!("compare_images iqa buffer error: {e}")))?;

    let ssim = iqa::ssim(&img_a, &img_b, iqa::SsimOptions::default())
        .map_err(|e| EngineError::Other(format!("compare_images ssim failed: {e}")))?;
    let raw_psnr = iqa::psnr(&img_a, &img_b, iqa::PsnrOptions::default())
        .map_err(|e| EngineError::Other(format!("compare_images psnr failed: {e}")))?;
    let psnr_db = if raw_psnr.is_finite() {
        Some(raw_psnr)
    } else {
        None
    };
    let denom_px = (pixel_count.max(1)) as f64;
    Ok(ImageDiffReport {
        width,
        height,
        identical: max_channel_diff == 0,
        ssim,
        psnr_db,
        max_channel_diff,
        mean_abs_diff: (abs_diff_sum as f64) / (denom_px * 4.0),
        diff_pixel_ratio: (diff_pixels as f64) / denom_px,
        diff_output_path: written_diff,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn render_grid(
    scene: &SceneDocument,
    frames: &[u32],
    cols: u32,
    tile_width: Option<u32>,
    tile_height: Option<u32>,
    padding: u32,
    background: ColorRgba,
    backend: BackendPreference,
    output_path: &str,
) -> Result<GridResult, EngineError> {
    render_grid_with_cache(
        scene,
        frames,
        cols,
        tile_width,
        tile_height,
        padding,
        background,
        backend,
        output_path,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_grid_with_cache(
    scene: &SceneDocument,
    frames: &[u32],
    cols: u32,
    tile_width: Option<u32>,
    tile_height: Option<u32>,
    padding: u32,
    background: ColorRgba,
    backend: BackendPreference,
    output_path: &str,
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<GridResult, EngineError> {
    init_ffmpeg_logging();
    let t0 = Instant::now();
    let diags = validate_document(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    if frames.is_empty() {
        return Err(EngineError::Other("grid frames list cannot be empty".into()));
    }
    for &f in frames {
        if f >= scene.total_frames {
            return Err(EngineError::Other(format!(
                "grid frame {f} out of bounds [0, {})",
                scene.total_frames
            )));
        }
    }

    let tw = tile_width.unwrap_or((scene.width / 2).max(1));
    if tw == 0 || tile_height == Some(0) {
        return Err(EngineError::Other(
            "grid tile_width and tile_height must be > 0".into(),
        ));
    }
    let scale = match tile_height {
        Some(th_req) => ((tw as f64) / (scene.width as f64)).min((th_req as f64) / (scene.height as f64)),
        None => (tw as f64) / (scene.width as f64),
    };
    let rendered_w = ((scene.width as f64) * scale).round().max(1.0) as u32;
    let rendered_h = ((scene.height as f64) * scale).round().max(1.0) as u32;
    let th = tile_height.unwrap_or(rendered_h);
    let assets = match asset_cache {
        Some(cache) => cache.get_or_load(scene, 256)?,
        None => AssetPool::load(scene, 256)?,
    };

    if backend != BackendPreference::Cpu {
        let _ = probe_gpu();
    }
    let (mut tiles, actual_backend): (Vec<(u32, Vec<u8>)>, String) = if backend == BackendPreference::Gpu {
        let mut session = RenderSession::new(scene.width, scene.height, scale, backend, assets)?;
        let mut vpool = VideoDecoderPool::new(&scene.videos);
        let bname = session.active_backend().as_str().to_string();
        let mut tiles = Vec::with_capacity(frames.len());
        for &f in frames {
            let samples = evaluate_frame_samples(scene, f, Some(&mut vpool))?;
            let rgba = session.render_samples_to_rgba(&samples, false)?;
            tiles.push((f, rgba));
        }
        (tiles, bname)
    } else {
        // Reuse one RenderSession (FontCollection + Paragraph/Path caches) and VideoDecoderPool
        // per Rayon worker thread instead of re-initializing Skia on every tile!
        let results: Result<Vec<(u32, Vec<u8>)>, EngineError> = frames
            .par_iter()
            .map_init(
                || {
                    let sess = RenderSession::new(
                        scene.width,
                        scene.height,
                        scale,
                        BackendPreference::Cpu,
                        assets.clone(),
                    )
                    .map_err(|e| e.to_string());
                    let vpool = VideoDecoderPool::new(&scene.videos);
                    (sess, vpool)
                },
                |(sess_res, vpool), &f| {
                    let session = match sess_res {
                        Ok(s) => s,
                        Err(msg) => {
                            return Err(EngineError::Other(format!(
                                "grid worker RenderSession init failed: {msg}"
                            )));
                        }
                    };
                    let samples = evaluate_frame_samples(scene, f, Some(vpool))?;
                    let rgba = session.render_samples_to_rgba(&samples, false)?;
                    Ok((f, rgba))
                },
            )
            .collect();
        (results?, ActiveBackend::Cpu.as_str().to_string())
    };

    if rendered_w != tw || rendered_h != th {
        let off_x = ((tw.saturating_sub(rendered_w)) / 2) as usize;
        let off_y = ((th.saturating_sub(rendered_h)) / 2) as usize;
        let bg_px = [background.r, background.g, background.b, background.a];
        let copy_w = (rendered_w as usize).min(tw as usize);
        let copy_h = (rendered_h as usize).min(th as usize);
        for (_, rgba) in &mut tiles {
            let mut padded = vec![0u8; (tw as usize) * (th as usize) * 4];
            for px in padded.chunks_exact_mut(4) {
                px.copy_from_slice(&bg_px);
            }
            for row in 0..copy_h {
                let src_start = row * (rendered_w as usize) * 4;
                let dst_start = ((off_y + row) * (tw as usize) + off_x) * 4;
                if src_start + copy_w * 4 <= rgba.len() && dst_start + copy_w * 4 <= padded.len() {
                    padded[dst_start..dst_start + copy_w * 4]
                        .copy_from_slice(&rgba[src_start..src_start + copy_w * 4]);
                }
            }
            *rgba = padded;
        }
    }

    let (png, gw, gh) = compose_grid_png(&tiles, tw, th, cols, padding, background)?;
    let out = Path::new(output_path);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out, &png)?;

    Ok(GridResult {
        output_path: output_path.to_string(),
        frames: frames.len(),
        width: gw,
        height: gh,
        bytes: png.len() as u64,
        backend: actual_backend,
        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    })
}

fn build_dedup_plan(scene: &SceneDocument, start: u32, count: u32) -> (Vec<bool>, u32) {
    let mut is_dedup = vec![false; count as usize];
    let mut hits = 0u32;
    if let Some(keys) = &scene.frame_keys {
        let mut prev: Option<&str> = None;
        for i in 0..count {
            let cur = keys[(start + i) as usize].as_deref();
            if i > 0 && cur.is_some() && cur == prev {
                is_dedup[i as usize] = true;
                hits += 1;
            }
            prev = cur;
        }
    }
    (is_dedup, hits)
}

fn choose_default_workers(cpu_cores: usize, any_hw_encoder: bool) -> usize {
    if any_hw_encoder {
        if cpu_cores <= 2 {
            cpu_cores.max(2)
        } else {
            (cpu_cores / 2).clamp(2, 4)
        }
    } else {
        cpu_cores.clamp(1, 16)
    }
}

/// Balances multi-chunk CPU thread budget so total Skia workers + x264 encoder threads stay near `cpu_cores`
/// instead of oversubscribing L3 cache on headless Linux/Windows servers.
fn choose_chunk_thread_budget(
    cpu_cores: usize,
    requested_workers: Option<usize>,
    effective_chunks: usize,
) -> (usize, i32) {
    let cores_per_chunk = ((cpu_cores + effective_chunks - 1) / effective_chunks).max(2);
    let workers_per_chunk = match requested_workers {
        Some(w) => (w / effective_chunks).max(1),
        None => (cores_per_chunk / 2).clamp(1, 3),
    };
    let threads_per_chunk = cores_per_chunk as i32;
    (workers_per_chunk, threads_per_chunk)
}

/// Partitions `[start_frame, start_frame + frame_count)` into `effective_chunks` contiguous ranges balanced by
/// render weight (unique frames = 10, dedup frames = 1) and aligned onto unique keyframes so clustered `frameKey`
/// holds (e.g. static intro/outro/slides) speed up wall-clock rendering instead of skewing one chunk.
fn partition_chunks_weighted(
    is_dedup: &[bool],
    start_frame: u32,
    effective_chunks: usize,
) -> Vec<(usize, u32, u32)> {
    let n = is_dedup.len();
    if effective_chunks <= 1 || n <= 1 {
        return vec![(0, start_frame, n as u32)];
    }

    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0u64);
    for &dedup in is_dedup {
        let w = if dedup { 1u64 } else { 10u64 };
        prefix.push(prefix[prefix.len() - 1] + w);
    }
    let total_w = prefix[n];
    let min_chunk = (n / effective_chunks).min(15).max(1);

    let mut ranges = Vec::with_capacity(effective_chunks);
    let mut cursor = 0usize;
    for c in 0..effective_chunks {
        if c == effective_chunks - 1 {
            ranges.push((c, start_frame + (cursor as u32), (n - cursor) as u32));
            break;
        }
        let rem = effective_chunks - 1 - c;
        let lo = cursor + min_chunk;
        let hi = n - rem * min_chunk;
        let target_w = total_w * ((c + 1) as u64) / (effective_chunks as u64);

        let mut cut = lo;
        let mut best_diff = prefix[lo].abs_diff(target_w);
        for cand in (lo + 1)..=hi {
            let diff = prefix[cand].abs_diff(target_w);
            if diff < best_diff {
                best_diff = diff;
                cut = cand;
            }
        }

        // Avoid cutting in the middle of a dedup run so the next chunk begins on a real rendered keyframe
        // and preserves the maximum number of dedup hits.
        if is_dedup[cut] {
            let mut snapped: Option<(u64, usize)> = None;
            let max_step = (cut - lo).max(hi - cut);
            for d in 1..=max_step {
                if cut + d <= hi && !is_dedup[cut + d] {
                    let cand = cut + d;
                    let diff = prefix[cand].abs_diff(target_w);
                    if snapped.map(|s| diff < s.0).unwrap_or(true) {
                        snapped = Some((diff, cand));
                    }
                }
                if cut >= lo + d && !is_dedup[cut - d] {
                    let cand = cut - d;
                    let diff = prefix[cand].abs_diff(target_w);
                    if snapped.map(|s| diff < s.0).unwrap_or(true) {
                        snapped = Some((diff, cand));
                    }
                }
                if snapped.is_some() {
                    break;
                }
            }
            if let Some((_, cand)) = snapped {
                cut = cand;
            }
        }

        ranges.push((c, start_frame + (cursor as u32), (cut - cursor) as u32));
        cursor = cut;
    }
    ranges
}

pub fn render_video<F>(
    scene: &SceneDocument,
    options: &RenderOptions,
    on_progress: Option<F>,
) -> Result<RenderResult, EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    render_video_with_cache(scene, options, on_progress, None)
}

pub fn render_video_with_cache<F>(
    scene: &SceneDocument,
    options: &RenderOptions,
    on_progress: Option<F>,
    asset_cache: Option<&mut SessionAssetCache>,
) -> Result<RenderResult, EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    render_video_with_cache_with_cancel(scene, options, on_progress, asset_cache, None)
}

pub fn render_video_with_cache_with_cancel<F>(
    scene: &SceneDocument,
    options: &RenderOptions,
    on_progress: Option<F>,
    asset_cache: Option<&mut SessionAssetCache>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<RenderResult, EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    init_ffmpeg_logging();
    let t0 = Instant::now();
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(EngineError::Other("render cancelled".into()));
    }
    if options.backend != BackendPreference::Cpu {
        let _ = probe_gpu();
    }

    let mut diags = validate_document(scene, true);
    diags.extend(validate_render_options(scene, options));
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }

    let start_frame = options.start_frame.unwrap_or(0);
    let end_frame = options.end_frame.unwrap_or(scene.total_frames - 1);
    let frame_count = end_frame - start_frame + 1;
    let pixel_w = ((scene.width as f64) * options.scale).round() as u32;
    let pixel_h = ((scene.height as f64) * options.scale).round() as u32;
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let budget_mb = options.cache_budget_mb.unwrap_or(512);
    let assets = match asset_cache {
        Some(cache) => cache.get_or_load(scene, budget_mb)?,
        None => AssetPool::load(scene, budget_mb)?,
    };

    // Mix effective audio tracks once per distinct output sample rate (prevents pitch/sync drift
    // when multi-output combines e.g. 44.1 kHz MP4 and 48 kHz Opus WebM).
    let mut mixed_audio_by_rate: HashMap<u32, MixedAudio> = HashMap::new();
    if !options.muted {
        let eff_tracks = collect_effective_audio_tracks(scene);
        if !eff_tracks.is_empty() {
            for out in &options.outputs {
                if !AudioStreamWriter::supports_audio(out.codec) {
                    continue;
                }
                let sr = AudioStreamWriter::effective_sample_rate(out.codec, out.audio_sample_rate);
                if !mixed_audio_by_rate.contains_key(&sr) {
                    if let Some(mixed) =
                        mix_audio_tracks(&eff_tracks, scene.fps, start_frame, frame_count, sr)?
                    {
                        mixed_audio_by_rate.insert(sr, mixed);
                    }
                }
            }
        }
    }

    // Determine whether any output uses hardware acceleration or non-chunkable animated image formats
    let any_hw_encoder = options.outputs.iter().any(|o| {
        resolve_encoder(o.codec, &o.encoder, o.alpha)
            .map(|r| r.is_hardware)
            .unwrap_or(false)
    });
    let any_non_chunkable = options
        .outputs
        .iter()
        .any(|o| matches!(o.codec, VideoCodec::Gif | VideoCodec::Webp));

    // Decide chunking:
    // - Disabled when any output is GIF or animated WebP (cannot be packet-concatenated losslessly)
    // - Explicit chunks >= 2 otherwise honored (clamped to min 15 frames/chunk)
    // - Auto chunks for pure-CPU software encoding on >= 4 cores & >= 60 frames (scales linearly across 720p..4K!)
    let requested_chunks = if any_non_chunkable {
        1
    } else {
        match options.chunks {
            Some(c) => c.max(1),
            None => {
                if !any_hw_encoder && frame_count >= 60 && cpu_cores >= 4 {
                    // Avoid chunk/concat overhead on very short low-res clips (< 90 frames at <= 720p)
                    let pixels = (pixel_w as u64) * (pixel_h as u64);
                    if pixels <= 1280 * 720 && frame_count < 90 {
                        1
                    } else {
                        (cpu_cores / 4).min((frame_count as usize) / 30).clamp(2, 8)
                    }
                } else {
                    1
                }
            }
        }
    };
    let effective_chunks = requested_chunks.min(((frame_count as usize) / 15).max(1));

    let default_workers = choose_default_workers(cpu_cores, any_hw_encoder);
    let total_workers = options.workers.unwrap_or(default_workers).max(1);

    let on_prog_ref = on_progress.as_ref();

    let (outputs, dedup_hits, active_backend, fallback_reason) = if effective_chunks == 1 {
        match render_single_slice(
            scene,
            &assets,
            &options.outputs,
            options.scale,
            start_frame,
            frame_count,
            options.backend,
            total_workers,
            0, // auto FFmpeg threads for single slice
            true,
            &mixed_audio_by_rate,
            false,
            t0,
            on_prog_ref,
            cancel,
        ) {
            Ok((outs, hits, b, fb)) => (outs, hits, b, fb),
            Err(e) => {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    for out in &options.outputs {
                        let _ = fs::remove_file(&out.output_path);
                    }
                }
                return Err(e);
            }
        }
    } else {
        // Multi-chunk parallel encoding + lossless packet concat + continuous audio mux
        let tmp = tempdir()?;
        let (global_dedup, _) = build_dedup_plan(scene, start_frame, frame_count);
        let ranges = partition_chunks_weighted(&global_dedup, start_frame, effective_chunks);

        let (workers_per_chunk, threads_per_chunk) =
            choose_chunk_thread_budget(cpu_cores, options.workers, effective_chunks);
        let global_done = Arc::new(AtomicU32::new(0));
        let chunk_frame_counts: Vec<u32> = ranges.iter().map(|r| r.2).collect();
        let empty_audio: HashMap<u32, MixedAudio> = HashMap::new();

        // Prepare temporary chunk output paths [output_idx][chunk_idx]
        let mut chunk_paths_by_output: Vec<Vec<PathBuf>> =
            vec![vec![PathBuf::new(); effective_chunks]; options.outputs.len()];
        let mut chunk_specs: Vec<Vec<OutputSpec>> = Vec::with_capacity(effective_chunks);
        for c in 0..effective_chunks {
            let mut specs_c = Vec::with_capacity(options.outputs.len());
            for (o_idx, out) in options.outputs.iter().enumerate() {
                let ext = Path::new(&out.output_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("mp4");
                let cp = tmp.path().join(format!("o{o_idx}_c{c:03}.{ext}"));
                chunk_paths_by_output[o_idx][c] = cp.clone();
                let mut cloned = out.clone();
                cloned.output_path = cp.to_string_lossy().into_owned();
                specs_c.push(cloned);
            }
            chunk_specs.push(specs_c);
        }

        let slice_results: Result<Vec<(Vec<EncodedOutputInfo>, u32, String, Option<String>)>, EngineError> =
            ranges
                .par_iter()
                .map(|&(c, s, len)| {
                    if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        return Err(EngineError::Other("render cancelled".into()));
                    }
                    let gd = global_done.clone();
                    let prev_local = AtomicU32::new(0);
                    let cb = |ev: ProgressEvent| {
                        let old = prev_local.swap(ev.done, Ordering::Relaxed);
                        let delta = ev.done.saturating_sub(old);
                        let sum = gd.fetch_add(delta, Ordering::Relaxed) + delta;
                        if let Some(f) = on_prog_ref {
                            let dt = t0.elapsed().as_secs_f64().max(0.001);
                            f(ProgressEvent {
                                done: sum.min(frame_count),
                                total: frame_count,
                                fps: (sum as f64) / dt,
                                backend: ev.backend,
                            });
                        }
                    };
                    render_single_slice(
                        scene,
                        &assets,
                        &chunk_specs[c],
                        options.scale,
                        s,
                        len,
                        options.backend,
                        workers_per_chunk,
                        threads_per_chunk,
                        false, // skip +faststart on temp chunks!
                        &empty_audio,
                        true,  // VideoToolbox frames_before/after hints
                        t0,
                        Some(&cb),
                        cancel,
                    )
                })
                .collect();

        let slices = slice_results?;
        if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err(EngineError::Other("render cancelled".into()));
        }
        let total_hits: u32 = slices.iter().map(|s| s.1).sum();
        let backend_name = slices[0].2.clone();
        let fb = slices.iter().find_map(|s| s.3.clone());

        // Lossless packet concat + continuous audio mux per output in parallel
        let final_outputs: Result<Vec<EncodedOutputInfo>, EngineError> = options
            .outputs
            .par_iter()
            .enumerate()
            .map(|(o_idx, out)| {
                let sr = AudioStreamWriter::effective_sample_rate(out.codec, out.audio_sample_rate);
                let audio_ref = mixed_audio_by_rate.get(&sr);
                let bytes = concat_and_mux(
                    &chunk_paths_by_output[o_idx],
                    Path::new(&out.output_path),
                    out,
                    audio_ref,
                    scene.fps,
                    &chunk_frame_counts,
                )?;
                let sample_info = &slices[0].0[o_idx];
                Ok(EncodedOutputInfo {
                    output_path: out.output_path.clone(),
                    encoder: sample_info.encoder.clone(),
                    is_hardware: sample_info.is_hardware,
                    width: sample_info.width,
                    height: sample_info.height,
                    bytes,
                    alpha: out.alpha,
                })
            })
            .collect();

        (final_outputs?, total_hits, backend_name, fb)
    };

    let elapsed = t0.elapsed().as_secs_f64();
    Ok(RenderResult {
        scene_id: scene.id.clone(),
        frames_rendered: frame_count,
        dedup_hits,
        pixel_width: pixel_w,
        pixel_height: pixel_h,
        backend: active_backend,
        fallback_reason,
        chunks: effective_chunks,
        workers: total_workers,
        elapsed_sec: (elapsed * 100.0).round() / 100.0,
        fps: (((frame_count as f64) / elapsed.max(0.001)) * 100.0).round() / 100.0,
        outputs,
    })
}

enum FrameSlot {
    /// True zero-copy path: Worker writes SIMD NV12/YUV420P straight into aligned FFmpeg `AVFrame`
    /// planes and consumer calls `avcodec_send_frame` with ZERO intermediate memcpy.
    DirectFrame(DirectYuvFrame),
    /// Compact packed YUV or RGBA byte buffer (used for multi-output, crop, scale, or alpha).
    Bytes(Vec<u8>),
}

enum MultiEncMsg {
    Frame { pts: i64, buf: Arc<Vec<u8>> },
    Repeat { pts: i64 },
}

/// Dispatches ordered frames to either a single in-thread encoder (zero overhead) or
/// independent per-output encoder threads (eliminates frame-level barrier between fast HW and slow SW/VP9 encoders).
struct MultiEncoderSink<'scope, 'env> {
    single: Option<(VideoStreamEncoder, Option<&'env MixedAudio>)>,
    channels: Vec<crossbeam_channel::Sender<MultiEncMsg>>,
    handles: Vec<std::thread::ScopedJoinHandle<'scope, Result<EncodedOutputInfo, MediaError>>>,
    in_flight_arcs: Vec<Arc<Vec<u8>>>,
    idle_bufs: Vec<Vec<u8>>,
}

impl<'scope, 'env> MultiEncoderSink<'scope, 'env> {
    fn new(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        encoders: Vec<VideoStreamEncoder>,
        outputs: &'env [OutputSpec],
        audio_by_rate: &'env HashMap<u32, MixedAudio>,
        pixel_w: u32,
        pixel_h: u32,
        is_direct_yuv: bool,
        rgba_is_straight: bool,
    ) -> Self {
        if encoders.len() == 1 {
            let enc = encoders.into_iter().next().unwrap();
            let sr = AudioStreamWriter::effective_sample_rate(
                outputs[0].codec,
                outputs[0].audio_sample_rate,
            );
            let audio_ref = audio_by_rate.get(&sr);
            return Self {
                single: Some((enc, audio_ref)),
                channels: Vec::new(),
                handles: Vec::new(),
                in_flight_arcs: Vec::new(),
                idle_bufs: Vec::new(),
            };
        }

        let mut channels = Vec::with_capacity(encoders.len());
        let mut handles = Vec::with_capacity(encoders.len());
        for (idx, mut enc) in encoders.into_iter().enumerate() {
            let (tx, rx) = bounded::<MultiEncMsg>(8);
            let sr = AudioStreamWriter::effective_sample_rate(
                outputs[idx].codec,
                outputs[idx].audio_sample_rate,
            );
            let audio_ref = audio_by_rate.get(&sr);
            let handle = scope.spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        MultiEncMsg::Frame { pts, buf } => {
                            if is_direct_yuv {
                                enc.encode_prebuilt_yuv(pts, &buf)?;
                            } else {
                                enc.encode_rgba(pts, &buf, pixel_w, pixel_h, rgba_is_straight)?;
                            }
                        }
                        MultiEncMsg::Repeat { pts } => {
                            enc.repeat_last_frame(pts)?;
                        }
                    }
                }
                enc.finish(audio_ref)
            });
            channels.push(tx);
            handles.push(handle);
        }

        Self {
            single: None,
            channels,
            handles,
            in_flight_arcs: Vec::new(),
            idle_bufs: Vec::new(),
        }
    }

    fn reclaim_or_alloc(&mut self, len: usize) -> Vec<u8> {
        let mut i = self.in_flight_arcs.len();
        while i > 0 {
            i -= 1;
            if Arc::strong_count(&self.in_flight_arcs[i]) == 1 {
                let arc = self.in_flight_arcs.swap_remove(i);
                if let Ok(buf) = Arc::try_unwrap(arc) {
                    if buf.len() == len && self.idle_bufs.len() < 12 {
                        self.idle_bufs.push(buf);
                    }
                }
            }
        }
        if let Some(pos) = self.idle_bufs.iter().position(|b| b.len() == len) {
            return self.idle_bufs.swap_remove(pos);
        }
        vec![0u8; len]
    }

    fn collect_worker_error(&mut self) -> MediaError {
        drop(std::mem::take(&mut self.channels));
        for h in std::mem::take(&mut self.handles) {
            match h.join() {
                Ok(Err(e)) => return e,
                Ok(Ok(_)) => {}
                Err(_) => {
                    return MediaError::Ffmpeg {
                        context: "multi_encoder worker",
                        detail: "encoder worker thread panicked".into(),
                    };
                }
            }
        }
        MediaError::Ffmpeg {
            context: "multi_encoder worker",
            detail: "encoder worker thread terminated early".into(),
        }
    }

    /// Submits one ordered frame slot and returns a reusable `FrameSlot` back to the producer ring pool.
    fn submit_slot(
        &mut self,
        pts: i64,
        mut slot: FrameSlot,
        pixel_w: u32,
        pixel_h: u32,
        is_direct_yuv: bool,
        rgba_is_straight: bool,
    ) -> Result<FrameSlot, MediaError> {
        if let Some((enc, _)) = &mut self.single {
            match &mut slot {
                FrameSlot::DirectFrame(frame) => enc.encode_direct_frame(pts, frame)?,
                FrameSlot::Bytes(buf) => {
                    if is_direct_yuv {
                        enc.encode_prebuilt_yuv(pts, buf)?;
                    } else {
                        enc.encode_rgba(pts, buf, pixel_w, pixel_h, rgba_is_straight)?;
                    }
                }
            }
            return Ok(slot);
        }

        // Multi-output: wrap bytes in Arc (0 copy across outputs!) and return a reclaimed buffer to producer
        match slot {
            FrameSlot::Bytes(buf) => {
                let len = buf.len();
                let arc = Arc::new(buf);
                let mut send_failed = false;
                for ch in &self.channels {
                    if ch
                        .send(MultiEncMsg::Frame {
                            pts,
                            buf: Arc::clone(&arc),
                        })
                        .is_err()
                    {
                        send_failed = true;
                        break;
                    }
                }
                if send_failed {
                    return Err(self.collect_worker_error());
                }
                if self.in_flight_arcs.len() < 24 {
                    self.in_flight_arcs.push(arc);
                }
                Ok(FrameSlot::Bytes(self.reclaim_or_alloc(len)))
            }
            FrameSlot::DirectFrame(_) => Err(MediaError::Convert(
                "DirectFrame slot unexpected in multi-output mode".into(),
            )),
        }
    }

    fn repeat_last_frame(&mut self, pts: i64) -> Result<(), MediaError> {
        if let Some((enc, _)) = &mut self.single {
            return enc.repeat_last_frame(pts);
        }
        let mut send_failed = false;
        for ch in &self.channels {
            if ch.send(MultiEncMsg::Repeat { pts }).is_err() {
                send_failed = true;
                break;
            }
        }
        if send_failed {
            return Err(self.collect_worker_error());
        }
        Ok(())
    }

    fn finish(self) -> Result<Vec<EncodedOutputInfo>, MediaError> {
        if let Some((enc, audio_ref)) = self.single {
            return Ok(vec![enc.finish(audio_ref)?]);
        }
        // Drop all senders so encoder threads flush and write trailers in parallel
        drop(self.channels);
        let mut out = Vec::with_capacity(self.handles.len());
        for h in self.handles {
            let info = h.join().map_err(|_| MediaError::Ffmpeg {
                context: "multi_encoder join",
                detail: "encoder worker thread panicked".into(),
            })??;
            out.push(info);
        }
        Ok(out)
    }
}

type PreparedFrame = (u32, FrameSamples);

#[cfg(test)]
static TEST_CPU_STALL_OFFSET0_MS: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_CPU_STALL_HITS: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_FORCE_ASYNC_YUV_NONE: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static TEST_ASYNC_YUV_NONE_HITS: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_SIMD_STALL_OFFSET0_MS: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_SIMD_STALL_HITS: AtomicU32 = AtomicU32::new(0);

#[allow(clippy::too_many_arguments)]
fn render_single_slice<F>(
    scene: &SceneDocument,
    assets: &Arc<AssetPool>,
    outputs: &[OutputSpec],
    scale: f64,
    start_frame: u32,
    frame_count: u32,
    backend_pref: BackendPreference,
    workers: usize,
    ffmpeg_threads: i32,
    faststart: bool,
    audio_by_rate: &HashMap<u32, MixedAudio>,
    chunk_boundary_hints: bool,
    t0: Instant,
    on_progress: Option<&F>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<(Vec<EncodedOutputInfo>, u32, String, Option<String>), EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    let (is_dedup, dedup_hits) = build_dedup_plan(scene, start_frame, frame_count);
    let needs_unpremul = outputs.iter().any(|o| o.alpha);
    let pixel_w = ((scene.width as f64) * scale).round() as u32;
    let pixel_h = ((scene.height as f64) * scale).round() as u32;

    // Open all output encoders for this slice
    let mut encoders: Vec<VideoStreamEncoder> = outputs
        .iter()
        .map(|spec| {
            let sr = AudioStreamWriter::effective_sample_rate(spec.codec, spec.audio_sample_rate);
            let has_audio =
                AudioStreamWriter::supports_audio(spec.codec) && audio_by_rate.contains_key(&sr);
            VideoStreamEncoder::open(
                spec,
                pixel_w,
                pixel_h,
                scene.fps,
                ffmpeg_threads,
                faststart,
                has_audio,
                chunk_boundary_hints,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let render_offsets: Vec<u32> = (0..frame_count).filter(|&i| !is_dedup[i as usize]).collect();

    // Cached process-wide GPU probe (zero repeated EGL/Vulkan create+destroy overhead)
    let will_try_gpu = backend_pref != BackendPreference::Cpu && probe_gpu().available;
    let use_overlapped = render_offsets.len() >= 6;

    if !use_overlapped {
        let mut session =
            RenderSession::new(scene.width, scene.height, scale, backend_pref, assets.clone())?;
        let active_backend_str = session.active_backend().as_str().to_string();
        let fallback_reason = session.fallback_reason().map(String::from);
        let mut vpool = VideoDecoderPool::new(&scene.videos);
        for i in 0..frame_count {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(EngineError::Other("render cancelled".into()));
            }
            if is_dedup[i as usize] {
                for enc in &mut encoders {
                    enc.repeat_last_frame(i as i64)?;
                }
            } else {
                let samples = evaluate_frame_samples(scene, start_frame + i, Some(&mut vpool))?;
                let enc_res: Result<(), MediaError> = session.render_samples_and_consume(
                    &samples,
                    needs_unpremul,
                    |rgba, w, h| {
                        if encoders.len() == 1 {
                            encoders[0].encode_rgba(i as i64, rgba, w, h, needs_unpremul)
                        } else {
                            encoders.par_iter_mut().try_for_each(|enc| {
                                enc.encode_rgba(i as i64, rgba, w, h, needs_unpremul)
                            })
                        }
                    },
                )?;
                enc_res?;
            }
            if let Some(cb) = on_progress {
                if (i + 1) % 15 == 0 || i + 1 == frame_count {
                    let dt = t0.elapsed().as_secs_f64().max(0.001);
                    cb(ProgressEvent {
                        done: i + 1,
                        total: frame_count,
                        fps: ((i + 1) as f64) / dt,
                        backend: active_backend_str.clone(),
                    });
                }
            }
        }
        let infos: Result<Vec<EncodedOutputInfo>, MediaError> = encoders
            .into_iter()
            .enumerate()
            .map(|(idx, enc)| {
                let sr = AudioStreamWriter::effective_sample_rate(
                    outputs[idx].codec,
                    outputs[idx].audio_sample_rate,
                );
                enc.finish(audio_by_rate.get(&sr))
            })
            .collect();
        return Ok((infos?, dedup_hits, active_backend_str, fallback_reason));
    }

    // Overlapped Pipeline:
    // - Optional Stage 1 (when nested videos exist): Dedicated sequential Video Prefetcher thread
    //   so every video frame is decoded strictly ONCE (eliminates N× redundant decode on multi-worker CPU
    //   and overlaps HW video decode + YUV->RGBA against GPU rendering!).
    // - Stage 2 + 3:
    //   - On GPU with direct YUV output: Decouple GPU Render+Readback (1 GPU thread) from Parallel
    //     CPU SIMD RGBA->YUV conversion (2..=4 CPU threads), eliminating GPU thread stalls on SIMD!
    //   - On CPU (or RGBA output): N parallel CPU worker threads render via zero-copy `peek_pixels()`
    //     and SIMD-write directly into `DirectYuvFrame` ring pool.
    // - Stage 4: Ordered Consumer + independent per-output encoder threads (for multi-output).
    let direct_yuv_fmt: Option<DirectYuvFormat> = if !needs_unpremul && !encoders.is_empty() {
        encoders[0]
            .direct_yuv_format(pixel_w, pixel_h)
            .filter(|&fmt0| {
                encoders
                    .iter()
                    .skip(1)
                    .all(|e| e.direct_yuv_format(pixel_w, pixel_h) == Some(fmt0))
            })
    } else {
        None
    };
    let use_zero_copy_avframe = encoders.len() == 1 && direct_yuv_fmt.is_some();
    let decouple_gpu_simd = will_try_gpu && direct_yuv_fmt.is_some();
    let has_videos = !scene.videos.is_empty();

    let producer_count = if will_try_gpu {
        1
    } else {
        workers.min(render_offsets.len()).max(1)
    };
    let simd_worker_count = if decouple_gpu_simd {
        workers.clamp(2, 4)
    } else {
        0
    };

    let frame_bytes = if direct_yuv_fmt.is_some() {
        packed_yuv_buffer_size(pixel_w, pixel_h)
    } else {
        (pixel_w as usize) * (pixel_h as usize) * 4
    };
    let effective_inflight = producer_count.max(simd_worker_count);
    let pool_size = (effective_inflight * 2 + 4).min(12);

    let (free_tx, free_rx) = bounded::<FrameSlot>(pool_size);
    let (done_tx, done_rx) = bounded::<Result<(u32, FrameSlot), EngineError>>(pool_size);
    for _ in 0..pool_size {
        let slot = if use_zero_copy_avframe {
            FrameSlot::DirectFrame(DirectYuvFrame::new(
                pixel_w,
                pixel_h,
                direct_yuv_fmt.unwrap(),
            )?)
        } else {
            FrameSlot::Bytes(vec![0u8; frame_bytes])
        };
        let _ = free_tx.send(slot);
    }

    let next_idx = AtomicU32::new(0);
    let aborted = AtomicBool::new(false);
    let reported_backend: Mutex<Option<(String, Option<String>)>> = Mutex::new(None);
    let is_aborted = || aborted.load(Ordering::Relaxed) || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    let infos: Vec<EncodedOutputInfo> = std::thread::scope(|scope| -> Result<Vec<EncodedOutputInfo>, EngineError> {
        // Optional Stage 1: Dedicated Sequential Video Prefetcher (only when scene declares video assets)
        let work_rx_opt = if has_videos {
            let cap = (producer_count * 2 + 2).min(8);
            let (work_tx, work_rx) = bounded::<PreparedFrame>(cap);
            let done_tx_err = done_tx.clone();
            let aborted_ref = &aborted;
            let render_offsets_ref = &render_offsets;
            scope.spawn(move || {
                let mut vpool = VideoDecoderPool::new(&scene.videos);
                for &offset in render_offsets_ref {
                    if aborted_ref.load(Ordering::Relaxed) || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        break;
                    }
                    let samples = match evaluate_frame_samples(scene, start_frame + offset, Some(&mut vpool)) {
                        Ok(s) => s,
                        Err(e) => {
                            aborted_ref.store(true, Ordering::Relaxed);
                            let _ = done_tx_err.send(Err(e.into()));
                            break;
                        }
                    };
                    if work_tx.send((offset, samples)).is_err() {
                        break;
                    }
                }
            });
            Some(work_rx)
        } else {
            None
        };

        if decouple_gpu_simd {
            // GPU Fast Path (triple-buffered GPU async YUV420 shader readback — 62.5% less PCIe bandwidth
            // and ZERO CPU RGBA->YUV conversion!), with automatic seamless fallback to decoupled
            // sync RGBA readback -> parallel CPU SIMD workers if any driver rejects async YUV readback.
            let yuv_fmt = direct_yuv_fmt.expect("direct_yuv_fmt checked");
            let rgba_pool_size = (simd_worker_count + 3).min(8);
            let rgba_bytes = (pixel_w as usize) * (pixel_h as usize) * 4;
            let (rgba_free_tx, rgba_free_rx) = bounded::<Vec<u8>>(rgba_pool_size);
            let (rgba_done_tx, rgba_done_rx) = bounded::<(u32, Vec<u8>)>(rgba_pool_size);

            // Spawn GPU Render + Async YUV420 Readback thread
            {
                let assets = assets.clone();
                let aborted_ref = &aborted;
                let render_offsets_ref = &render_offsets;
                let reported_backend_ref = &reported_backend;
                let done_tx_gpu = done_tx.clone();
                let free_rx_gpu = free_rx.clone();
                let work_rx_gpu = work_rx_opt;
                let mut rgba_free_tx_init = Some(rgba_free_tx.clone());

                scope.spawn(move || {
                    let mut fallback_vpool: Option<VideoDecoderPool> = None;
                    let mut session = match RenderSession::new(
                        scene.width,
                        scene.height,
                        scale,
                        backend_pref,
                        assets,
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            aborted_ref.store(true, Ordering::Relaxed);
                            let _ = done_tx_gpu.send(Err(e.into()));
                            return;
                        }
                    };
                    *reported_backend_ref.lock().unwrap() = Some((
                        session.active_backend().as_str().to_string(),
                        session.fallback_reason().map(String::from),
                    ));

                    let mut use_async_yuv = session.supports_async_gpu_yuv();
                    let ring_depth = if use_async_yuv {
                        session.enable_ring_buffers(3).max(1)
                    } else {
                        1
                    };

                    // Failed async offsets are recovered IMMEDIATELY upon fallback transition so
                    // consumer reorder buffer `pending` can never stall waiting for an earlier frame.
                    let mut async_failed_offsets: Vec<u32> = Vec::new();

                    let drain_ready = |session: &mut RenderSession,
                                       sync_wait: bool,
                                       use_async_yuv: &mut bool,
                                       failed_offsets: &mut Vec<u32>|
                     -> Result<usize, EngineError> {
                        session.poll_async_yuv420(sync_wait, |tag, frame_opt| {
                            #[cfg(test)]
                            let frame_opt = if tag == 0
                                && TEST_FORCE_ASYNC_YUV_NONE.load(Ordering::Relaxed)
                            {
                                TEST_ASYNC_YUV_NONE_HITS.fetch_add(1, Ordering::Relaxed);
                                None
                            } else {
                                frame_opt
                            };
                            let Some(yuv) = frame_opt else {
                                *use_async_yuv = false;
                                failed_offsets.push(tag);
                                return Ok(());
                            };
                            let Ok(mut slot) = free_rx_gpu.recv() else {
                                return Ok(());
                            };
                            let (y_data, y_stride) = yuv.y_plane();
                            let (u_data, u_stride) = yuv.u_plane();
                            let (v_data, v_stride) = yuv.v_plane();
                            let pack_res = match &mut slot {
                                FrameSlot::DirectFrame(frame) => frame.fill_from_yuv420_planes(
                                    y_data, y_stride, u_data, u_stride, v_data, v_stride,
                                ),
                                FrameSlot::Bytes(buf) => pack_yuv420_planes(
                                    y_data, y_stride, u_data, u_stride, v_data, v_stride, pixel_w,
                                    pixel_h, yuv_fmt, buf,
                                ),
                            };
                            pack_res?;
                            let _ = done_tx_gpu.send(Ok((tag, slot)));
                            Ok(())
                        })
                    };

                    let mut ensure_fallback_pool = || {
                        // Drop `rgba_free_tx_init` immediately after populating so `rgba_free_rx`
                        // closes cleanly if all SIMD workers exit on consumer abort.
                        if let Some(tx) = rgba_free_tx_init.take() {
                            for _ in 0..rgba_pool_size {
                                let _ = tx.send(vec![0u8; rgba_bytes]);
                            }
                        }
                    };

                    let flush_and_recover_failed =
                        |session: &mut RenderSession,
                         use_async_yuv: &mut bool,
                         failed_offsets: &mut Vec<u32>,
                         fallback_vpool: &mut Option<VideoDecoderPool>,
                         ensure_pool: &mut dyn FnMut()|
                         -> Result<bool, EngineError> {
                            if session.async_in_flight() > 0 {
                                drain_ready(session, true, use_async_yuv, failed_offsets)?;
                            }
                            if failed_offsets.is_empty() {
                                return Ok(true);
                            }
                            failed_offsets.sort_unstable();
                            ensure_pool();
                            let vpool = fallback_vpool
                                .get_or_insert_with(|| VideoDecoderPool::new(&scene.videos));
                            for off in failed_offsets.drain(..) {
                                if aborted_ref.load(Ordering::Relaxed) {
                                    return Ok(false);
                                }
                                let samples =
                                    evaluate_frame_samples(scene, start_frame + off, Some(vpool))?;
                                let Ok(mut rgba_buf) = rgba_free_rx.recv() else {
                                    return Ok(false);
                                };
                                session.render_samples_into_rgba_buf(
                                    &samples,
                                    needs_unpremul,
                                    &mut rgba_buf,
                                )?;
                                if rgba_done_tx.send((off, rgba_buf)).is_err() {
                                    return Ok(false);
                                }
                            }
                            Ok(true)
                        };

                    let mut process_one =
                        |session: &mut RenderSession,
                         offset: u32,
                         samples: &FrameSamples|
                         -> Result<bool, EngineError> {
                            if use_async_yuv {
                                // Drain any already-completed async readbacks before enqueuing
                                drain_ready(session, false, &mut use_async_yuv, &mut async_failed_offsets)?;
                                let mut empty_polls = 0u32;
                                while use_async_yuv && session.async_in_flight() >= ring_depth {
                                    if aborted_ref.load(Ordering::Relaxed) {
                                        return Ok(false);
                                    }
                                    let got = drain_ready(
                                        session,
                                        false,
                                        &mut use_async_yuv,
                                        &mut async_failed_offsets,
                                    )?;
                                    if got == 0 {
                                        empty_polls += 1;
                                        if empty_polls <= 8 {
                                            std::thread::yield_now();
                                        } else {
                                            std::thread::sleep(std::time::Duration::from_micros(100));
                                        }
                                    } else {
                                        empty_polls = 0;
                                    }
                                }
                                if use_async_yuv {
                                    if session.enqueue_async_yuv420_samples(offset, samples).is_ok() {
                                        // Non-blocking poll in case driver completed immediately
                                        drain_ready(
                                            session,
                                            false,
                                            &mut use_async_yuv,
                                            &mut async_failed_offsets,
                                        )?;
                                        if use_async_yuv {
                                            return Ok(true);
                                        }
                                        // Driver rejected an async readback mid-flight: flush and
                                        // re-render failed earlier frames immediately before moving on!
                                        return flush_and_recover_failed(
                                            session,
                                            &mut use_async_yuv,
                                            &mut async_failed_offsets,
                                            &mut fallback_vpool,
                                            &mut ensure_fallback_pool,
                                        );
                                    }
                                    use_async_yuv = false;
                                }
                                // Async YUV turned off before enqueueing `offset`: flush & recover any
                                // failed earlier frames NOW so consumer never deadlocks waiting for them!
                                if !flush_and_recover_failed(
                                    session,
                                    &mut use_async_yuv,
                                    &mut async_failed_offsets,
                                    &mut fallback_vpool,
                                    &mut ensure_fallback_pool,
                                )? {
                                    return Ok(false);
                                }
                            }

                            // Sync RGBA (or motion-blur multi-sample accumulation) -> parallel CPU SIMD path
                            ensure_fallback_pool();
                            let Ok(mut rgba_buf) = rgba_free_rx.recv() else {
                                return Ok(false);
                            };
                            session.render_samples_into_rgba_buf(samples, needs_unpremul, &mut rgba_buf)?;
                            Ok(rgba_done_tx.send((offset, rgba_buf)).is_ok())
                        };

                    let mut loop_res: Result<(), EngineError> = Ok(());
                    if let Some(work_rx) = work_rx_gpu {
                        while !aborted_ref.load(Ordering::Relaxed)
                            && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                        {
                            let Ok((offset, samples)) = work_rx.recv() else {
                                break;
                            };
                            match process_one(&mut session, offset, &samples) {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(e) => {
                                    loop_res = Err(e);
                                    break;
                                }
                            }
                            drop(samples);
                        }
                    } else {
                        for &offset in render_offsets_ref {
                            if aborted_ref.load(Ordering::Relaxed)
                                || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                            {
                                break;
                            }
                            let samples = evaluate_frame_samples(scene, start_frame + offset, None)
                                .expect("video-free evaluate_frame_samples cannot fail");
                            match process_one(&mut session, offset, &samples) {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(e) => {
                                    loop_res = Err(e);
                                    break;
                                }
                            }
                        }
                    }

                    // Flush all remaining in-flight GPU async YUV readbacks and recover any tail failures
                    if loop_res.is_ok() && !aborted_ref.load(Ordering::Relaxed) {
                        loop_res = flush_and_recover_failed(
                            &mut session,
                            &mut use_async_yuv,
                            &mut async_failed_offsets,
                            &mut fallback_vpool,
                            &mut ensure_fallback_pool,
                        )
                        .map(|_| ());
                    }

                    if let Err(e) = loop_res {
                        aborted_ref.store(true, Ordering::Relaxed);
                        let _ = done_tx_gpu.send(Err(e));
                    }
                });
            }

            // Spawn Parallel CPU SIMD conversion workers (idle/zero-cost when GPU async YUV succeeds!)
            // CRITICAL: Acquire `FrameSlot` from `free_rx` BEFORE pulling `(offset, rgba_buf)` from
            // `rgba_done_rx` so the worker receiving `next_write` always holds a slot (deadlock-free!).
            for _ in 0..simd_worker_count {
                let rgba_done_rx = rgba_done_rx.clone();
                let rgba_free_tx = rgba_free_tx.clone();
                let free_rx = free_rx.clone();
                let done_tx = done_tx.clone();
                let aborted_ref = &aborted;

                scope.spawn(move || {
                    while !aborted_ref.load(Ordering::Relaxed) {
                        let Ok(mut slot) = free_rx.recv() else {
                            break;
                        };
                        if aborted_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let Ok((offset, rgba_buf)) = rgba_done_rx.recv() else {
                            break;
                        };
                        #[cfg(test)]
                        {
                            let stall_ms = TEST_SIMD_STALL_OFFSET0_MS.load(Ordering::Relaxed);
                            if stall_ms > 0 && offset == 0 {
                                TEST_SIMD_STALL_HITS.fetch_add(1, Ordering::Relaxed);
                                std::thread::sleep(std::time::Duration::from_millis(stall_ms as u64));
                            }
                        }
                        let conv_res = match &mut slot {
                            FrameSlot::DirectFrame(frame) => {
                                frame.fill_from_rgba(&rgba_buf, pixel_w, pixel_h)
                            }
                            FrameSlot::Bytes(buf) => {
                                convert_rgba_to_packed_yuv(&rgba_buf, pixel_w, pixel_h, yuv_fmt, buf)
                            }
                        };
                        let _ = rgba_free_tx.send(rgba_buf);
                        match conv_res {
                            Ok(()) => {
                                if done_tx.send(Ok((offset, slot))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                aborted_ref.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                        }
                    }
                });
            }
            drop(rgba_free_tx);
            drop(rgba_done_rx);
        } else {
            // Standard CPU multi-worker (or GPU RGBA multi-output/alpha) producers.
            // CRITICAL: Acquire `FrameSlot` from `free_rx` BEFORE claiming a frame offset (`next_idx`
            // or `work_rx`). Otherwise a worker holding `next_write` can stall before `free_rx.recv()`
            // while sibling workers fill all `pool_size` slots into consumer `pending` -> permanent deadlock.
            for p_idx in 0..producer_count {
                let free_rx = free_rx.clone();
                let done_tx = done_tx.clone();
                let assets = assets.clone();
                let next_idx = &next_idx;
                let aborted = &aborted;
                let render_offsets = &render_offsets;
                let reported_backend = &reported_backend;
                let work_rx_clone = work_rx_opt.clone();

                scope.spawn(move || {
                    let pref = if p_idx == 0 {
                        backend_pref
                    } else {
                        BackendPreference::Cpu
                    };
                    let mut session = match RenderSession::new(
                        scene.width,
                        scene.height,
                        scale,
                        pref,
                        assets.clone(),
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            aborted.store(true, Ordering::Relaxed);
                            let _ = done_tx.send(Err(e.into()));
                            return;
                        }
                    };
                    if p_idx == 0 {
                        *reported_backend.lock().unwrap() = Some((
                            session.active_backend().as_str().to_string(),
                            session.fallback_reason().map(String::from),
                        ));
                    }
                    while !aborted.load(Ordering::Relaxed)
                        && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        let Ok(mut slot) = free_rx.recv() else {
                            break;
                        };
                        if aborted.load(Ordering::Relaxed)
                            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                        {
                            break;
                        }
                        let (offset, samples) = if let Some(wrx) = &work_rx_clone {
                            let Ok((off, s)) = wrx.recv() else {
                                break;
                            };
                            (off, s)
                        } else {
                            let k = next_idx.fetch_add(1, Ordering::Relaxed) as usize;
                            if k >= render_offsets.len() {
                                break;
                            }
                            let off = render_offsets[k];
                            let s = evaluate_frame_samples(scene, start_frame + off, None)
                                .expect("video-free evaluate_frame_samples cannot fail");
                            (off, s)
                        };
                        #[cfg(test)]
                        {
                            let stall_ms = TEST_CPU_STALL_OFFSET0_MS.load(Ordering::Relaxed);
                            if stall_ms > 0 && offset == 0 {
                                TEST_CPU_STALL_HITS.fetch_add(1, Ordering::Relaxed);
                                std::thread::sleep(std::time::Duration::from_millis(stall_ms as u64));
                            }
                        }

                        let render_res: Result<Result<(), MediaError>, RenderError> =
                            session.render_samples_and_consume(&samples, needs_unpremul, |px, w, h| {
                                match &mut slot {
                                    FrameSlot::DirectFrame(frame) => frame.fill_from_rgba(px, w, h),
                                    FrameSlot::Bytes(buf) => {
                                        if let Some(yuv_fmt) = direct_yuv_fmt {
                                            convert_rgba_to_packed_yuv(px, w, h, yuv_fmt, buf)
                                        } else {
                                            buf.copy_from_slice(px);
                                            Ok(())
                                        }
                                    }
                                }
                            });
                        drop(samples);
                        match render_res {
                            Ok(Ok(())) => {
                                if done_tx.send(Ok((offset, slot))).is_err() {
                                    break;
                                }
                            }
                            Ok(Err(e)) => {
                                aborted.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                            Err(e) => {
                                aborted.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                        }
                    }
                });
            }
            drop(work_rx_opt);
        }
        drop(done_tx);

        // Stage 4: Ordered Encoder Consumer (single in-thread or independent multi-output encoder threads)
        let mut sink = MultiEncoderSink::new(
            scope,
            encoders,
            outputs,
            audio_by_rate,
            pixel_w,
            pixel_h,
            direct_yuv_fmt.is_some(),
            needs_unpremul,
        );

        let mut pending: BTreeMap<u32, FrameSlot> = BTreeMap::new();
        let mut next_write: u32 = 0;

        while next_write < frame_count {
            if is_aborted() {
                aborted.store(true, Ordering::Relaxed);
                drop(done_rx);
                drop(free_tx);
                return Err(EngineError::Other("render cancelled".into()));
            }
            match done_rx.recv() {
                Ok(Ok((offset, slot))) => {
                    if is_aborted() {
                        aborted.store(true, Ordering::Relaxed);
                        drop(done_rx);
                        drop(free_tx);
                        return Err(EngineError::Other("render cancelled".into()));
                    }
                    pending.insert(offset, slot);
                    while let Some(slot) = pending.remove(&next_write) {
                        let recycled = match sink.submit_slot(
                            next_write as i64,
                            slot,
                            pixel_w,
                            pixel_h,
                            direct_yuv_fmt.is_some(),
                            needs_unpremul,
                        ) {
                            Ok(s) => s,
                            Err(e) => {
                                aborted.store(true, Ordering::Relaxed);
                                drop(done_rx);
                                drop(free_tx);
                                return Err(e.into());
                            }
                        };
                        let _ = free_tx.send(recycled);
                        next_write += 1;

                        while next_write < frame_count && is_dedup[next_write as usize] {
                            if let Err(e) = sink.repeat_last_frame(next_write as i64) {
                                aborted.store(true, Ordering::Relaxed);
                                drop(done_rx);
                                drop(free_tx);
                                return Err(e.into());
                            }
                            next_write += 1;
                        }

                        if let Some(cb) = on_progress {
                            if next_write % 15 == 0 || next_write == frame_count {
                                let b = reported_backend
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .map(|x| x.0.clone())
                                    .unwrap_or_else(|| "cpu".to_string());
                                let dt = t0.elapsed().as_secs_f64().max(0.001);
                                cb(ProgressEvent {
                                    done: next_write,
                                    total: frame_count,
                                    fps: (next_write as f64) / dt,
                                    backend: b,
                                });
                            }
                        }
                    }
                }
                Ok(Err(e)) => {
                    aborted.store(true, Ordering::Relaxed);
                    drop(done_rx);
                    drop(free_tx);
                    return Err(e);
                }
                Err(_) => {
                    aborted.store(true, Ordering::Relaxed);
                    drop(free_tx);
                    return Err(EngineError::Other(
                        "render producer channel closed before all frames completed".into(),
                    ));
                }
            }
        }
        drop(free_tx);
        drop(done_rx);

        Ok(sink.finish()?)
    })?;

    let (active_backend_str, fallback_reason) = reported_backend
        .into_inner()
        .unwrap()
        .unwrap_or_else(|| ("cpu".to_string(), None));

    Ok((infos, dedup_hits, active_backend_str, fallback_reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn make_test_scene(video_asset: Option<VideoAsset>, transparent: bool) -> SceneDocument {
        let mut layers = vec![LayerNode {
            id: "moving-card".into(),
            from: 0,
            duration: 30,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::Interpolate {
                    input_range: vec![0.0, 20.0],
                    output_range: vec![20.0, 140.0],
                    easing: Easing::ExpoOut,
                    extrapolate_left: Extrapolation::Clamp,
                    extrapolate_right: Extrapolation::Clamp,
                },
                y: AnimatedNumber::constant(40.0),
                ..Default::default()
            },
            blend_mode: BlendMode::SrcOver,
            filter: None,
            clip: None,
            matte: None,
            motion_blur: None,
            receive_light: true,
            layout: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(120.0),
                height: AnimatedNumber::constant(90.0),
                radius: AnimatedNumber::constant(16.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                }),
                stroke: None,
            },
        }];

        let mut videos = vec![];
        if let Some(va) = video_asset {
            videos.push(va.clone());
            layers.insert(
                0,
                LayerNode {
                    id: "pip-video".into(),
                    from: 0,
                    duration: 30,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(10.0),
                        y: AnimatedNumber::constant(10.0),
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Video {
                        asset_id: va.id,
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(90.0),
                        fit: FitMode::Cover,
                        radius: AnimatedNumber::constant(12.0),
                        corner_radii: None,
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: 1.0,
                    },
                },
            );
        }

        // Last 10 frames hold constant -> 9 dedup hits
        let mut frame_keys: Vec<Option<String>> = vec![None; 30];
        for f in 20..30 {
            frame_keys[f] = Some("hold".into());
        }

        SceneDocument {
            id: "engine-e2e".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 30,
            background: if transparent {
                None
            } else {
                Some(ColorRgba::new(10, 15, 28, 255))
            },
            layers,
            frame_keys: Some(frame_keys),
            videos,
            ..Default::default()
        }
    }

    #[test]
    fn end_to_end_multi_output_alpha_nested_video_chunked_cpu_and_gpu() {
        let dir = tempdir().unwrap();

        // 1. Render a source clip first (CPU chunked = 2)
        let base_scene = make_test_scene(None, false);
        let src_mp4 = dir.path().join("source.mp4");
        let res1 = render_video::<fn(ProgressEvent)>(
            &base_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(2),
                chunks: Some(2),
                muted: true,
                cache_budget_mb: Some(64),
                outputs: vec![OutputSpec {
                    output_path: src_mp4.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: Some(2_000_000),
                    crf: None,
                    gop: Some(15),
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None,
        )
        .unwrap();
        assert_eq!(res1.chunks, 2);
        assert_eq!(res1.frames_rendered, 30);
        assert_eq!(res1.dedup_hits, 9);
        assert_eq!(res1.backend, "cpu");

        // 2. Embed `source.mp4` as nested Video layer + output BOTH cropped H.264 AND transparent WebM VP9 in one pass!
        let pip_scene = make_test_scene(
            Some(VideoAsset {
                id: "bgclip".into(),
                path: src_mp4.to_string_lossy().into(),
            }),
            true,
        );
        let grid_png = dir.path().join("grid.png");
        let gres = render_grid(
            &pip_scene,
            &[0, 10, 20, 29],
            2,
            None,
            None,
            12,
            ColorRgba::new(20, 20, 20, 255),
            BackendPreference::Auto,
            grid_png.to_str().unwrap(),
        )
        .unwrap();
        assert_eq!(gres.frames, 4);
        assert!(gres.bytes > 2000);

        let main_mp4 = dir.path().join("pip_main.mp4");
        let crop_mp4 = dir.path().join("pip_square.mp4");
        let alpha_webm = dir.path().join("pip_alpha.webm");
        let res2 = render_video::<fn(ProgressEvent)>(
            &pip_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Auto,
                workers: Some(2),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: Some(64),
                outputs: vec![
                    OutputSpec {
                        output_path: main_mp4.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Auto,
                        alpha: false,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: Some(2_000_000),
                        crf: None,
                        gop: Some(15),
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: crop_mp4.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Software,
                        alpha: false,
                        width: Some(160),
                        height: Some(160),
                        crop: Some(CropSpec { x: 70, y: 0, width: 180, height: 180 }),
                        bitrate: Some(1_500_000),
                        crf: None,
                        gop: Some(15),
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: alpha_webm.to_string_lossy().into(),
                        codec: VideoCodec::Vp9,
                        encoder: EncoderPreference::Software,
                        alpha: true,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: Some(1_500_000),
                        crf: None,
                        gop: Some(15),
                        preset: None,
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                ],
            },
            None,
        )
        .unwrap();

        assert_eq!(res2.outputs.len(), 3);
        assert_eq!(res2.dedup_hits, 9);
        #[cfg(target_os = "macos")]
        assert_eq!(res2.backend, "metal", "macOS Auto should select Metal GPU");

        let probe_sq = Command::new("ffprobe")
            .args(["-v", "error", "-show_entries", "stream=width,height,codec_name", "-of", "compact", crop_mp4.to_str().unwrap()])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&probe_sq.stdout);
        assert!(s.contains("width=160|height=160"), "square probe={s}");
    }

    #[test]
    fn same_video_asset_at_different_timestamps_renders_distinct_frames() {
        let dir = tempdir().unwrap();
        // Create a 20-frame clip: frames 0..10 are bright red, frames 10..20 are bright blue
        let src_scene = SceneDocument {
            id: "two-color-clip".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 20,
            background: Some(ColorRgba::BLACK),
            layers: vec![
                LayerNode {
                    id: "red-half".into(),
                    from: 0,
                    duration: 10,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec::default(),
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(320.0),
                        height: AnimatedNumber::constant(180.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(235, 30, 30, 255)),
                        }),
                        stroke: None,
                    },
                },
                LayerNode {
                    id: "blue-half".into(),
                    from: 10,
                    duration: 10,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec::default(),
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(320.0),
                        height: AnimatedNumber::constant(180.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(30, 60, 235, 255)),
                        }),
                        stroke: None,
                    },
                },
            ],
            ..Default::default()
        };
        let clip_mp4 = dir.path().join("two_color.mp4");
        render_video::<fn(ProgressEvent)>(
            &src_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(2),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: Some(32),
                outputs: vec![OutputSpec {
                    output_path: clip_mp4.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: None,
                    crf: Some(18),
                    gop: Some(5),
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None,
        )
        .unwrap();

        // Now place the SAME video asset twice side-by-side: left at t=0.05s (red), right at t=0.50s (blue)
        let dual_scene = SceneDocument {
            id: "dual-instance".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 5,
            background: Some(ColorRgba::BLACK),
            videos: vec![VideoAsset {
                id: "shared".into(),
                path: clip_mp4.to_string_lossy().into(),
            }],
            layers: vec![
                LayerNode {
                    id: "left-vid".into(),
                    from: 0,
                    duration: 5,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec::default(),
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Video {
                        asset_id: "shared".into(),
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(180.0),
                        fit: FitMode::Fill,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: 0.05,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: 1.0,
                    },
                },
                LayerNode {
                    id: "right-vid".into(),
                    from: 0,
                    duration: 5,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(160.0),
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Video {
                        asset_id: "shared".into(),
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(180.0),
                        fit: FitMode::Fill,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: 0.50,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: 1.0,
                    },
                },
            ],
            ..Default::default()
        };

        let assets = AssetPool::load(&dual_scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let mut vpool = VideoDecoderPool::new(&dual_scene.videos);
        let eval = evaluate_frame(&dual_scene, 0);
        let vframes = fetch_video_frames_for_eval(&eval, &mut vpool).unwrap();
        let rgba = session.render_to_rgba(&eval, &vframes, false).unwrap();

        let left_px = (90 * 320 + 80) * 4;
        let right_px = (90 * 320 + 240) * 4;
        assert!(
            rgba[left_px] > 180 && rgba[left_px + 2] < 80,
            "left instance should be red, got ({},{},{})",
            rgba[left_px],
            rgba[left_px + 1],
            rgba[left_px + 2]
        );
        assert!(
            rgba[right_px + 2] > 180 && rgba[right_px] < 80,
            "right instance should be blue, got ({},{},{})",
            rgba[right_px],
            rgba[right_px + 1],
            rgba[right_px + 2]
        );
    }

    #[test]
    fn default_worker_scheduler_overlaps_low_core_gpu_nodes() {
        assert_eq!(choose_default_workers(2, true), 2);
        assert_eq!(choose_default_workers(4, true), 2);
        assert_eq!(choose_default_workers(8, true), 4);
        assert_eq!(choose_default_workers(12, true), 4);
        assert_eq!(choose_default_workers(8, false), 8);
        assert_eq!(choose_default_workers(32, false), 16);

        let report = probe_host();
        assert!(!report.engine_version.is_empty());
        assert_eq!(report.protocol_version, PROTOCOL_VERSION);
        #[cfg(target_os = "macos")]
        assert!(
            report.media.available_hardware_decoders.iter().any(|d| d == "videotoolbox"),
            "expected videotoolbox hw decoder on macOS, got {:?}",
            report.media.available_hardware_decoders
        );

        // Verify weighted chunk partitioning balances clustered dedup holds (e.g. 20% static outro)
        let mut dedup_180 = vec![false; 180];
        for i in 145..180 {
            dedup_180[i] = true;
        }
        let ranges = partition_chunks_weighted(&dedup_180, 0, 2);
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].1, 0);
        assert_eq!(ranges[0].2 + ranges[1].2, 180);
        // Chunk 0 must take fewer total frames (< 82) so unique frames are balanced (~74 vs ~71)
        assert!(
            ranges[0].2 <= 80 && ranges[0].2 >= 68,
            "expected balanced unique-frame split near 74, got {:?}",
            ranges
        );
        // Chunk 1 must start on a unique keyframe, never inside the dedup run
        assert!(!dedup_180[ranges[1].1 as usize]);

        // Verify chunk thread budget avoids 18-thread oversubscription on 8-core hosts
        let (w_per_chunk, t_per_chunk) = choose_chunk_thread_budget(8, None, 2);
        assert_eq!(w_per_chunk, 2);
        assert_eq!(t_per_chunk, 4);
    }

    static TEST_HOOK_LOCK: Mutex<()> = Mutex::new(());

    struct TestHookResetGuard;
    impl Drop for TestHookResetGuard {
        fn drop(&mut self) {
            TEST_CPU_STALL_OFFSET0_MS.store(0, Ordering::Relaxed);
            TEST_FORCE_ASYNC_YUV_NONE.store(false, Ordering::Relaxed);
            TEST_SIMD_STALL_OFFSET0_MS.store(0, Ordering::Relaxed);
        }
    }

    fn make_deadlock_test_scene(total_frames: u32) -> SceneDocument {
        SceneDocument {
            id: "deadlock-regression".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames,
            background: Some(ColorRgba::new(12, 18, 32, 255)),
            layers: vec![LayerNode {
                id: "box".into(),
                from: 0,
                duration: total_frames,
                visible: true,
                cache_key: None,
                transform: TransformSpec {
                    x: AnimatedNumber::Interpolate {
                        input_range: vec![0.0, (total_frames - 1) as f64],
                        output_range: vec![10.0, 200.0],
                        easing: Easing::Linear,
                        extrapolate_left: Extrapolation::Clamp,
                        extrapolate_right: Extrapolation::Clamp,
                    },
                    y: AnimatedNumber::constant(40.0),
                    ..Default::default()
                },
                blend_mode: BlendMode::SrcOver,
                filter: None,
                clip: None,
                matte: None,
                motion_blur: None,
                receive_light: true,
            layout: None,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(80.0),
                    height: AnimatedNumber::constant(80.0),
                    radius: AnimatedNumber::constant(8.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                    }),
                    stroke: None,
                },
            }],
            ..Default::default()
        }
    }

    #[test]
    fn multi_worker_cpu_pipeline_does_not_deadlock_when_frame0_stalls() {
        let _lock = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TestHookResetGuard;
        TEST_CPU_STALL_HITS.store(0, Ordering::Relaxed);
        TEST_CPU_STALL_OFFSET0_MS.store(120, Ordering::Relaxed);

        let dir = tempdir().unwrap();
        let out_mp4 = dir.path().join("cpu_no_deadlock.mp4");
        let scene = make_deadlock_test_scene(40);
        // Warm up FontMgr/fontconfig cache outside the deadlock timer (cold Linux CI with
        // fonts-noto-cjk in unoptimized debug builds can take >5s just on first FontMgr::new).
        let warm_assets = AssetPool::load(&scene, 16).unwrap();
        let _warm_session = RenderSession::new(32, 32, 1.0, BackendPreference::Cpu, warm_assets).unwrap();

        let opts = RenderOptions {
            scale: 1.0,
            start_frame: None,
            end_frame: None,
            backend: BackendPreference::Cpu,
            workers: Some(4),
            chunks: Some(1),
            muted: true,
            cache_budget_mb: Some(32),
            outputs: vec![OutputSpec {
                output_path: out_mp4.to_string_lossy().into(),
                codec: VideoCodec::H264,
                encoder: EncoderPreference::Software,
                alpha: false,
                width: None,
                height: None,
                crop: None,
                bitrate: None,
                crf: Some(23),
                gop: Some(15),
                preset: Some("ultrafast".into()),
                audio_bitrate: None,
                audio_sample_rate: None,
            }],
        };

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = render_video::<fn(ProgressEvent)>(&scene, &opts, None);
            let _ = tx.send(res);
        });

        let res = rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .unwrap_or_else(|e| {
                panic!(
                    "DEADLOCK: CPU multi-worker pipeline hung when frame 0 stalled (stall_hits={}): {e}",
                    TEST_CPU_STALL_HITS.load(Ordering::Relaxed)
                )
            })
            .unwrap();
        assert!(
            TEST_CPU_STALL_HITS.load(Ordering::Relaxed) >= 1,
            "stall hook must have fired"
        );
        assert_eq!(res.frames_rendered, 40);
        assert!(out_mp4.metadata().unwrap().len() > 0);
    }

    #[test]
    fn gpu_async_yuv_fallback_and_simd_stall_do_not_deadlock() {
        if !probe_gpu().available {
            return;
        }
        let _lock = TEST_HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TestHookResetGuard;
        TEST_ASYNC_YUV_NONE_HITS.store(0, Ordering::Relaxed);
        TEST_SIMD_STALL_HITS.store(0, Ordering::Relaxed);
        TEST_FORCE_ASYNC_YUV_NONE.store(true, Ordering::Relaxed);
        TEST_SIMD_STALL_OFFSET0_MS.store(120, Ordering::Relaxed);

        let dir = tempdir().unwrap();
        let out_mp4 = dir.path().join("gpu_fallback_no_deadlock.mp4");
        let scene = make_deadlock_test_scene(40);
        let warm_assets = AssetPool::load(&scene, 16).unwrap();
        let _warm_session = RenderSession::new(32, 32, 1.0, BackendPreference::Auto, warm_assets).unwrap();

        let opts = RenderOptions {
            scale: 1.0,
            start_frame: None,
            end_frame: None,
            backend: BackendPreference::Auto,
            workers: Some(4),
            chunks: Some(1),
            muted: true,
            cache_budget_mb: Some(32),
            outputs: vec![OutputSpec {
                output_path: out_mp4.to_string_lossy().into(),
                codec: VideoCodec::H264,
                encoder: EncoderPreference::Software,
                alpha: false,
                width: None,
                height: None,
                crop: None,
                bitrate: None,
                crf: Some(23),
                gop: Some(15),
                preset: Some("ultrafast".into()),
                audio_bitrate: None,
                audio_sample_rate: None,
            }],
        };

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = render_video::<fn(ProgressEvent)>(&scene, &opts, None);
            let _ = tx.send(res);
        });

        let res = rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .unwrap_or_else(|e| {
                panic!(
                    "DEADLOCK: GPU async YUV fallback or SIMD worker pool hung (async_none_hits={}, simd_stall_hits={}): {e}",
                    TEST_ASYNC_YUV_NONE_HITS.load(Ordering::Relaxed),
                    TEST_SIMD_STALL_HITS.load(Ordering::Relaxed),
                )
            })
            .unwrap();
        assert!(
            TEST_ASYNC_YUV_NONE_HITS.load(Ordering::Relaxed) >= 1,
            "async YUV None injection must have fired"
        );
        assert!(
            TEST_SIMD_STALL_HITS.load(Ordering::Relaxed) >= 1,
            "SIMD offset-0 stall hook must have fired"
        );
        assert_eq!(res.frames_rendered, 40);

        // Verify no frames were dropped during async->fallback recovery
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                out_mp4.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let nb = String::from_utf8_lossy(&probe.stdout).trim().to_string();
        assert_eq!(nb, "40", "expected 40 encoded frames after async fallback, got {nb}");
    }

    #[test]
    fn p1_8_shutter_angle_motion_blur_scene_and_per_layer() {
        // Two fast-moving 20x30 white bars moving 80 px/frame from x=20 (f=0) to x=260 (f=3):
        // top bar at y=20, bottom bar at y=110. At integer frame 1, both sit at x=[100..120).
        let fast_x = AnimatedNumber::Interpolate {
            input_range: vec![0.0, 3.0],
            output_range: vec![20.0, 260.0],
            easing: Easing::Linear,
            extrapolate_left: Extrapolation::Clamp,
            extrapolate_right: Extrapolation::Clamp,
        };
        let make_bar = |id: &str, y: f64, mb: Option<MotionBlurSpec>| LayerNode {
            id: id.into(),
            from: 0,
            duration: 10,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: fast_x.clone(),
                y: AnimatedNumber::constant(y),
                ..Default::default()
            },
            blend_mode: BlendMode::SrcOver,
            filter: None,
            clip: None,
            matte: None,
            motion_blur: mb,
            receive_light: true,
            layout: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(20.0),
                height: AnimatedNumber::constant(30.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::WHITE),
                }),
                stroke: None,
            },
        };

        let make_scene = |scene_mb: Option<MotionBlurSpec>, top_mb: Option<MotionBlurSpec>| SceneDocument {
            id: "mb-test".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 10,
            background: Some(ColorRgba::BLACK),
            camera: None,
            motion_blur: scene_mb,
            layers: vec![make_bar("top", 20.0, top_mb), make_bar("bottom", 110.0, None)],
            ..Default::default()
        };

        let px_r = |rgba: &[u8], x: u32, y: u32| -> u8 { rgba[((y * 320 + x) * 4) as usize] };

        // 1. No motion blur: frame 1 has sharp white [100..120), pure black at trail x=85 & x=130
        let sharp_scene = make_scene(None, None);
        assert!(!scene_has_motion_blur(&sharp_scene));
        let a_sharp = AssetPool::load(&sharp_scene, 32).unwrap();
        let mut s_sharp = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_sharp).unwrap();
        let samples_sharp = evaluate_frame_samples(&sharp_scene, 1, None).unwrap();
        assert_eq!(samples_sharp.len(), 1);
        let px_sharp = s_sharp.render_samples_to_rgba(&samples_sharp, false).unwrap();
        assert_eq!(px_r(&px_sharp, 85, 35), 0);
        assert_eq!(px_r(&px_sharp, 110, 35), 255);
        assert_eq!(px_r(&px_sharp, 130, 35), 0);

        // 2. Per-layer selective motion blur on TOP bar only: top bar streaks into x=85 & x=130,
        // while bottom bar stays razor-sharp (0 at x=85 & x=130, 255 at x=110)!
        let mb = MotionBlurSpec {
            samples: 16,
            shutter_angle: 180.0,
            shutter_phase: -90.0,
        };
        let selective_scene = make_scene(None, Some(mb));
        assert!(scene_has_motion_blur(&selective_scene));
        let a_sel = AssetPool::load(&selective_scene, 32).unwrap();
        let mut s_sel = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_sel).unwrap();
        let samples_sel = evaluate_frame_samples(&selective_scene, 1, None).unwrap();
        assert_eq!(samples_sel.len(), 16);
        let px_sel = s_sel.render_samples_to_rgba(&samples_sel, false).unwrap();

        let top_trail_l = px_r(&px_sel, 85, 35);
        let top_trail_r = px_r(&px_sel, 130, 35);
        assert!(
            top_trail_l > 20 && top_trail_l < 235 && top_trail_r > 20 && top_trail_r < 235,
            "per-layer motion blur must create intermediate trail on top bar: L={top_trail_l}, R={top_trail_r}"
        );
        assert_eq!(px_r(&px_sel, 85, 125), 0, "unblurred bottom bar must stay sharp at x=85");
        assert_eq!(px_r(&px_sel, 110, 125), 255, "unblurred bottom bar must stay crisp white at x=110");
        assert_eq!(px_r(&px_sel, 130, 125), 0, "unblurred bottom bar must stay sharp at x=130");

        // 3. Scene-level motion blur blurs BOTH bars AND renders end-to-end through overlapped pipeline!
        let global_scene = make_scene(Some(mb), None);
        let a_glob = AssetPool::load(&global_scene, 32).unwrap();
        let mut s_glob = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_glob).unwrap();
        let samples_glob = evaluate_frame_samples(&global_scene, 1, None).unwrap();
        let px_glob = s_glob.render_samples_to_rgba(&samples_glob, false).unwrap();
        let bot_trail_l = px_r(&px_glob, 85, 125);
        let bot_trail_r = px_r(&px_glob, 130, 125);
        assert!(
            bot_trail_l > 20 && bot_trail_l < 235 && bot_trail_r > 20 && bot_trail_r < 235,
            "scene motion blur must streak bottom bar too: L={bot_trail_l}, R={bot_trail_r}"
        );

        let dir = tempdir().unwrap();
        let mp4 = dir.path().join("mb_e2e.mp4");
        let res = render_video::<fn(ProgressEvent)>(
            &global_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Auto,
                workers: Some(2),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: Some(32),
                outputs: vec![OutputSpec {
                    output_path: mp4.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: Some(2_000_000),
                    crf: None,
                    gop: Some(5),
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None,
        )
        .unwrap();
        assert_eq!(res.frames_rendered, 10);
        assert!(res.outputs[0].bytes > 1000);
    }

    #[test]
    fn m2_multi_output_mp4_gif_webp_and_animated_webp_input_roundtrip() {
        let dir = tempdir().unwrap();
        let mp4_path = dir.path().join("combo.mp4");
        let gif_path = dir.path().join("combo.gif");
        let webp_path = dir.path().join("combo.webp");

        // Transparent 120x80 scene at 10 fps (6 frames = 0.6s):
        // frames 0..3 = red center square, frames 3..6 = green center square (with transparent border!).
        let scene = SceneDocument {
            id: "m2_combo".into(),
            width: 120,
            height: 80,
            fps: 10.0,
            total_frames: 6,
            background: None,
            layers: vec![
                LayerNode {
                    id: "red_half".into(),
                    from: 0,
                    duration: 3,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(30.0),
                        y: AnimatedNumber::constant(20.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(60.0),
                        height: AnimatedNumber::constant(40.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(240, 20, 20, 255)),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                },
                LayerNode {
                    id: "green_half".into(),
                    from: 3,
                    duration: 3,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(30.0),
                        y: AnimatedNumber::constant(20.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(60.0),
                        height: AnimatedNumber::constant(40.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(20, 235, 20, 255)),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // 1. Render MP4 + transparent GIF + lossless transparent animated WebP in ONE pass!
        let res = render_video::<fn(ProgressEvent)>(
            &scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(2),
                chunks: Some(2), // must gracefully force single-slice because GIF/WebP cannot concat!
                muted: true,
                cache_budget_mb: Some(32),
                outputs: vec![
                    OutputSpec {
                        output_path: mp4_path.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Software,
                        alpha: false,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: Some(1_000_000),
                        crf: None,
                        gop: Some(6),
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: gif_path.to_string_lossy().into(),
                        codec: VideoCodec::Gif,
                        encoder: EncoderPreference::Auto,
                        alpha: true,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: None,
                        crf: None,
                        gop: None,
                        preset: None,
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: webp_path.to_string_lossy().into(),
                        codec: VideoCodec::Webp,
                        encoder: EncoderPreference::Auto,
                        alpha: true,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: None,
                        crf: Some(0),
                        gop: None,
                        preset: None,
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                ],
            },
            None,
        )
        .unwrap();

        assert_eq!(res.chunks, 1, "GIF/WebP output must disable chunk concat");
        assert_eq!(res.outputs.len(), 3);
        assert!(res.outputs[0].bytes > 500 && res.outputs[1].bytes > 100 && res.outputs[2].bytes > 100);
        assert_eq!(res.outputs[1].encoder, "gif");
        assert_eq!(res.outputs[2].encoder, "webp");

        // 2. Roundtrip: feed the exported animated WebP back as LayerKind::Image and verify
        //    Skia Codec decodes all frames with transparency + frame timing!
        let replay_scene = SceneDocument {
            id: "webp_roundtrip".into(),
            width: 120,
            height: 80,
            fps: 10.0,
            total_frames: 6,
            background: None,
            images: vec![ImageAsset {
                id: "webp_in".into(),
                path: webp_path.to_string_lossy().into(),
            }],
            layers: vec![LayerNode {
                id: "webp_layer".into(),
                from: 0,
                duration: 6,
                kind: LayerKind::Image {
                    asset_id: "webp_in".into(),
                    width: AnimatedNumber::constant(120.0),
                    height: AnimatedNumber::constant(80.0),
                    fit: FitMode::Fill,
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    src_rect: None,
                    sprite_sheet: None,
                    trim_start_sec: 0.0,
                    playback_rate: 1.0,
                    overflow: VideoOverflow::Loop,
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let replay_assets = AssetPool::load(&replay_scene, 32).unwrap();
        let mut sess = RenderSession::new(120, 80, 1.0, BackendPreference::Cpu, replay_assets).unwrap();
        let px0 = sess
            .render_to_rgba(&evaluate_frame(&replay_scene, 0), &HashMap::new(), true)
            .unwrap();
        let px4 = sess
            .render_to_rgba(&evaluate_frame(&replay_scene, 4), &HashMap::new(), true)
            .unwrap();

        let center = (40 * 120 + 60) * 4;
        // Corner (2, 2) must preserve transparency (alpha == 0) from exported animated WebP!
        assert_eq!(px0[3], 0, "animated WebP roundtrip corner must stay transparent");
        assert!(
            px0[center] > 200 && px0[center + 1] < 40 && px0[center + 3] == 255,
            "animated WebP frame 0 center must be red: {:?}",
            &px0[center..center + 4]
        );
        assert!(
            px4[center + 1] > 200 && px4[center] < 40 && px4[center + 3] == 255,
            "animated WebP frame 4 center must be green: {:?}",
            &px4[center..center + 4]
        );
    }

    #[test]
    fn m3_inspect_captions_highlight_and_live_http_preview_server() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let dir = tempdir().unwrap();

        // 1. inspect_media on PNG + SVG + animated WebP
        let png_path = dir.path().join("icon.png");
        let rgba = vec![200u8; 40 * 30 * 4];
        let png_bytes = encode_rgba_png(&rgba, 40, 30, false).unwrap();
        fs::write(&png_path, png_bytes).unwrap();
        let png_info = inspect_media(png_path.to_str().unwrap()).unwrap();
        assert_eq!(png_info.media_type, "image");
        assert_eq!(png_info.format_name, "png");
        let pv = png_info.video.unwrap();
        assert_eq!((pv.width, pv.height, pv.is_animated), (40, 30, false));

        let svg_path = dir.path().join("badge.svg");
        fs::write(&svg_path, r#"<svg xmlns="http://www.w3.org/2000/svg" width="128" height="64"><rect width="128" height="64" fill="red"/></svg>"#).unwrap();
        let svg_info = inspect_media(svg_path.to_str().unwrap()).unwrap();
        assert_eq!(svg_info.format_name, "svg");
        assert_eq!((svg_info.video.as_ref().unwrap().width, svg_info.video.as_ref().unwrap().height), (128, 64));

        // 2. parse_captions: SRT + WebVTT (with inline karaoke timestamps) + Whisper JSON + CJK + pagination
        let srt = "1\n00:00:00,500 --> 00:00:02,500\nHello world from Framex engine\n\n2\n00:00:03,000 --> 00:00:05,000\n你好世界！\n";
        let srt_parsed = parse_captions(None, Some(srt), Some("auto"), Some(3), None, 0.0).unwrap();
        assert_eq!(srt_parsed.format, "srt");
        assert_eq!(srt_parsed.cue_count, 4, "max_words=3 splits 5-word EN into 3+2 and 4-char CJK into 3+1: {srt_parsed:?}");
        assert_eq!(srt_parsed.cues[0].words.len(), 3);
        assert_eq!(srt_parsed.cues[1].words.len(), 2);
        // CJK cue tokenized per Han character with trailing punctuation attached (`你好世` + `界！`)
        assert_eq!(srt_parsed.cues[2].text, "你好世");
        assert_eq!(srt_parsed.cues[2].words.len(), 3);
        assert_eq!(srt_parsed.cues[3].text, "界！");
        assert_eq!(srt_parsed.cues[3].words.len(), 1);

        let vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nHello <00:00:02.000>world <00:00:03.200>again\n";
        let vtt_parsed = parse_captions(None, Some(vtt), Some("auto"), None, None, 0.0).unwrap();
        assert_eq!(vtt_parsed.format, "vtt");
        assert_eq!(vtt_parsed.cues.len(), 1);
        assert_eq!(vtt_parsed.cues[0].words.len(), 3);
        assert!((vtt_parsed.cues[0].words[1].start_sec - 2.0).abs() < 1e-6);
        assert!((vtt_parsed.cues[0].words[2].start_sec - 3.2).abs() < 1e-6);

        let whisper = r#"{"segments":[{"start":0.0,"end":2.0,"text":"Rust renders fast","words":[{"word":"Rust","start":0.0,"end":0.6},{"word":"renders","start":0.6,"end":1.3},{"word":"fast","start":1.3,"end":2.0}]}]}"#;
        let wh_parsed = parse_captions(None, Some(whisper), Some("auto"), None, None, 0.5).unwrap();
        assert_eq!(wh_parsed.format, "whisper");
        assert_eq!(wh_parsed.cues[0].words.len(), 3);
        assert!((wh_parsed.cues[0].words[0].start_sec - 0.5).abs() < 1e-6);
        assert!((wh_parsed.cues[0].words[2].end_sec - 2.5).abs() < 1e-6);

        // 3. highlight_code: TypeScript + Rust + Dracula theme with distinct token colors
        let ts_hl = highlight_code("export const speed: number = 42;\n// fast\n", "ts", "Dracula").unwrap();
        assert_eq!(ts_hl.language, "TypeScript");
        assert_eq!(ts_hl.theme, "Dracula");
        assert_eq!(ts_hl.line_count, 2);
        let distinct_colors: std::collections::HashSet<(u8, u8, u8)> = ts_hl.lines[0]
            .tokens
            .iter()
            .map(|t| (t.color.r, t.color.g, t.color.b))
            .collect();
        assert!(distinct_colors.len() >= 3, "TypeScript syntax highlighting must produce >=3 distinct token colors, got {:?}", ts_hl.lines[0].tokens);

        let rs_hl = highlight_code("fn main() { println!(\"ok\"); }\n", "rust", "OneHalfDark").unwrap();
        assert_eq!(rs_hl.language, "Rust");
        assert!(rs_hl.lines[0].tokens.len() >= 3);

        // 4. Live localhost HTTP preview server (`tiny_http`) E2E: GET /, /api/meta, /api/frame/0, /api/layout/0, POST /api/shutdown
        let scene = SceneDocument {
            id: "M3PreviewTest".into(),
            width: 160,
            height: 90,
            fps: 10.0,
            total_frames: 4,
            background: Some(ColorRgba::new(15, 23, 42, 255)),
            layers: vec![LayerNode {
                id: "box1".into(),
                from: 0,
                duration: 4,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(80.0),
                    height: AnimatedNumber::constant(40.0),
                    radius: AnimatedNumber::constant(8.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                    }),
                    stroke: None,
                },
                ..Default::default()
            }],
            ..Default::default()
        };

        let (tx, rx) = crossbeam_channel::bounded::<PreviewReadyInfo>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let scene_bg = scene.clone();
        let handle = std::thread::spawn(move || {
            run_preview_server(
                &scene_bg,
                "127.0.0.1",
                0,
                0.5,
                BackendPreference::Cpu,
                None,
                stop_bg,
                |info| {
                    let _ = tx.send(info.clone());
                },
            )
            .unwrap()
        });

        let ready = rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
        assert!(ready.port > 0);

        let http_req = |method: &str, path: &str| -> (String, Vec<u8>) {
            let mut stream = TcpStream::connect(("127.0.0.1", ready.port)).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
            stream.write_all(req.as_bytes()).unwrap();
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).unwrap();
            let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
            let hdr = String::from_utf8_lossy(&raw[..split]).to_string();
            let body = raw[split + 4..].to_vec();
            (hdr, body)
        };

        let (h_html, b_html) = http_req("GET", "/");
        assert!(h_html.contains("200 OK") && String::from_utf8_lossy(&b_html).contains("framex Studio"));

        let (h_meta, b_meta) = http_req("GET", "/api/meta");
        assert!(h_meta.contains("200 OK"));
        let meta_json: serde_json::Value = serde_json::from_slice(&b_meta).unwrap();
        assert_eq!(meta_json["scene_id"], "M3PreviewTest");
        assert_eq!(meta_json["width"], 160);

        let (h_png, b_png) = http_req("GET", "/api/frame/0?scale=0.5");
        assert!(h_png.contains("200 OK") && h_png.contains("image/png"));
        assert!(b_png.starts_with(b"\x89PNG\r\n\x1a\n"), "preview /api/frame/0 must return valid PNG bytes");

        let (h_lay, b_lay) = http_req("GET", "/api/layout/0");
        assert!(h_lay.contains("200 OK"));
        let lay_json: serde_json::Value = serde_json::from_slice(&b_lay).unwrap();
        assert_eq!(lay_json["frames"][0]["nodes"][0]["id"], "box1");

        let (h_shut, _) = http_req("POST", "/api/shutdown");
        assert!(h_shut.contains("200 OK"));
        let final_info = handle.join().unwrap();
        assert_eq!(final_info.port, ready.port);
    }

    #[test]
    fn m4_session_cache_cross_stage_reuse_captions_lt_gt_and_mixed_webp_alpha() {
        let dir = tempdir().unwrap();
        let img_path = dir.path().join("swatch.png");
        {
            // Minimal valid PNG rendered via framex-render still or raw RGBA PNG helper
            let mut tmp_scene = make_test_scene(None, false);
            tmp_scene.width = 32;
            tmp_scene.height = 32;
            tmp_scene.total_frames = 2;
            tmp_scene.frame_keys = None;
            render_still_with_cache(&tmp_scene, 0, 1.0, BackendPreference::Cpu, img_path.to_str().unwrap(), None)
                .unwrap();
        }

        // 1. SessionAssetCache cross-stage hit test: inspect_layout(64) -> still(256) -> grid(256) -> render(512)
        //    must load AssetPool only ONCE (misses == 1, hits >= 3), then invalidate on same-second file overwrite!
        let cached_scene = SceneDocument {
            id: "M4SessionCache".into(),
            width: 64,
            height: 64,
            fps: 10.0,
            total_frames: 4,
            background: Some(ColorRgba::BLACK),
            images: vec![ImageAsset {
                id: "sw".into(),
                path: img_path.to_string_lossy().into(),
            }],
            layers: vec![LayerNode {
                id: "img1".into(),
                from: 0,
                duration: 4,
                kind: LayerKind::Image {
                    asset_id: "sw".into(),
                    width: AnimatedNumber::constant(32.0),
                    height: AnimatedNumber::constant(32.0),
                    fit: FitMode::Contain,
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    src_rect: None,
                    sprite_sheet: None,
                    trim_start_sec: 0.0,
                    playback_rate: 1.0,
                    overflow: VideoOverflow::Hold,
                },
                ..Default::default()
            }],
            ..Default::default()
        };

        let mut cache = SessionAssetCache::new();
        inspect_layout_with_cache(&cached_scene, &[0], Some(&mut cache)).unwrap();
        assert_eq!(cache.stats(), (0, 1));
        render_still_with_cache(
            &cached_scene,
            0,
            1.0,
            BackendPreference::Cpu,
            dir.path().join("st.png").to_str().unwrap(),
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.stats(), (1, 1));
        render_grid_with_cache(
            &cached_scene,
            &[0, 1],
            2,
            Some(32),
            None,
            4,
            ColorRgba::BLACK,
            BackendPreference::Cpu,
            dir.path().join("gr.png").to_str().unwrap(),
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.stats(), (2, 1));
        let mp4_out = dir.path().join("sc.mp4");
        render_video_with_cache(
            &cached_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(1),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: Some(512),
                outputs: vec![OutputSpec {
                    output_path: mp4_out.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: None,
                    crf: Some(23),
                    gop: None,
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None::<fn(ProgressEvent)>,
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.stats(), (3, 1), "inspect -> still -> grid -> render must hit SessionAssetCache 3 times with 1 load");

        // Same-second overwrite changing file size must miss cache
        let mut altered = make_test_scene(None, false);
        altered.width = 48;
        altered.height = 48;
        altered.total_frames = 2;
        altered.frame_keys = None;
        render_still_with_cache(&altered, 0, 1.0, BackendPreference::Cpu, img_path.to_str().unwrap(), None).unwrap();
        inspect_layout_with_cache(&cached_scene, &[0], Some(&mut cache)).unwrap();
        assert_eq!(cache.stats(), (3, 2), "modified asset file must invalidate SessionAssetCache even within same second");

        // 2. Captions parser preserves literal `<...>` while stripping markup & parsing karaoke tags
        let vtt = "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n<b>Check:</b> x < 5 and y > 2 <00:00:01.000><v Alice>ok\n";
        let cap = parse_captions(None, Some(vtt), Some("vtt"), None, None, 0.0).unwrap();
        assert!(
            cap.cues[0].text.contains("x < 5 and y > 2"),
            "literal angle brackets must be preserved, got: {:?}",
            cap.cues[0].text
        );
        assert!(!cap.cues[0].text.contains("<b>") && !cap.cues[0].text.contains("<v"));

        // 3. End-to-end semi-transparent lossless WebP + opaque MP4 multi-output render (no double unpremul)
        let alpha_scene = SceneDocument {
            id: "M4SemiAlphaWebP".into(),
            width: 64,
            height: 64,
            fps: 10.0,
            total_frames: 2,
            background: None,
            layers: vec![LayerNode {
                id: "semi".into(),
                from: 0,
                duration: 2,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(64.0),
                    height: AnimatedNumber::constant(64.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(100, 160, 200, 128)),
                    }),
                    stroke: None,
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let webp_out = dir.path().join("semi.webp");
        let mixed_mp4 = dir.path().join("mixed_opaque.mp4");
        render_video::<fn(ProgressEvent)>(
            &alpha_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(1),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: None,
                outputs: vec![
                    OutputSpec {
                        output_path: webp_out.to_string_lossy().into(),
                        codec: VideoCodec::Webp,
                        encoder: EncoderPreference::Auto,
                        alpha: true,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: None,
                        crf: Some(0), // lossless!
                        gop: None,
                        preset: None,
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: mixed_mp4.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Software,
                        alpha: false,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: None,
                        crf: Some(14),
                        gop: None,
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                ],
            },
            None,
        )
        .unwrap();
        // Decode WebP back via AssetPool::load (Skia Premul): input straight (100, 160, 200, 128) -> premul (~50, 80, 100, 128).
        // Double-unpremul bug previously blew G/B up to (100, 128, 128, 128)!
        let verify_scene = SceneDocument {
            id: "VerifyWebP".into(),
            width: 64,
            height: 64,
            fps: 10.0,
            total_frames: 1,
            images: vec![ImageAsset {
                id: "wp".into(),
                path: webp_out.to_string_lossy().into(),
            }],
            ..Default::default()
        };
        let pool = AssetPool::load(&verify_scene, 32).unwrap();
        let px = match pool.images.get("wp").unwrap() {
            framex_render::assets::StoredImageAsset::Animated(a) => &a.frames[0].pixels,
            framex_render::assets::StoredImageAsset::Raster(r) => &r.pixels,
            framex_render::assets::StoredImageAsset::Svg(_) => panic!("unexpected svg"),
        };
        let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
        assert!(
            (124..=132).contains(&a) && (44..=56).contains(&r) && (72..=88).contains(&g) && (92..=108).contains(&b),
            "decoded premul WebP pixel must be ~(50, 80, 100, 128) without double-unpremul blowout, got ({r}, {g}, {b}, {a})"
        );
        // Verify opaque MP4 in mixed render composited over black (~(50, 80, 100)) instead of straight (100, 160, 200)
        let mut mp4_pool = VideoDecoderPool::new(&[VideoAsset {
            id: "m".into(),
            path: mixed_mp4.to_string_lossy().into(),
        }]);
        let df = mp4_pool.fetch_frame("m", 0.0, VideoOverflow::Hold).unwrap().unwrap();
        assert!(
            df.rgba[2] < 130,
            "mixed-alpha opaque MP4 blue channel must composite near ~100, not ~200: {:?}",
            &df.rgba[..4]
        );

        // 4. Cancellation abort check
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let cancelled_mp4 = dir.path().join("cancelled.mp4");
        let cancel_res = render_video_with_cache_with_cancel(
            &alpha_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(1),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: None,
                outputs: vec![OutputSpec {
                    output_path: cancelled_mp4.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: None,
                    crf: Some(23),
                    gop: None,
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None::<fn(ProgressEvent)>,
            None,
            Some(&cancel_flag),
        );
        assert!(
            !cancelled_mp4.exists() && cancel_res.is_err(),
            "pre-cancelled render must abort before finishing output: {cancel_res:?}"
        );
    }

    #[test]
    fn m5a_cjk_pagination_grid_letterbox_preview_range_and_shutdown_token() {
        let dir = tempfile::tempdir().unwrap();

        // 1. CJK paginate_cues must not count phantom spaces between CJK characters
        let cjk_cues = parse_captions(
            None,
            Some("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n你好世界测试\n"),
            Some("vtt"),
            None,
            Some(6), // exact 6 CJK chars must stay in 1 cue (previously split to 3+3!)
            0.0,
        )
        .unwrap();
        assert_eq!(cjk_cues.cues.len(), 1, "6 CJK chars with max_chars=6 must stay 1 cue, got {cjk_cues:?}");
        assert_eq!(cjk_cues.cues[0].text, "你好世界测试");

        // 2. render_grid zero tile dimensions fail cleanly + aspect-preserving letterboxing
        let grid_scene = SceneDocument {
            id: "GridLetterbox".into(),
            width: 64,
            height: 32,
            fps: 10.0,
            total_frames: 2,
            background: Some(ColorRgba::BLACK),
            layers: vec![LayerNode {
                id: "sq".into(),
                from: 0,
                duration: 2,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(64.0),
                    height: AnimatedNumber::constant(32.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(255, 80, 40, 255)),
                    }),
                    stroke: None,
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let bad_tw = render_grid(
            &grid_scene,
            &[0],
            1,
            Some(0),
            Some(40),
            0,
            ColorRgba::BLACK,
            BackendPreference::Cpu,
            dir.path().join("bad_tw.png").to_str().unwrap(),
        );
        assert!(bad_tw.is_err(), "tile_width=0 must fail cleanly");
        let bad_th = render_grid(
            &grid_scene,
            &[0],
            1,
            Some(40),
            Some(0),
            0,
            ColorRgba::BLACK,
            BackendPreference::Cpu,
            dir.path().join("bad_th.png").to_str().unwrap(),
        );
        assert!(bad_th.is_err(), "tile_height=0 must fail cleanly");

        let letterbox_png = dir.path().join("letterbox_40x40.png");
        let lres = render_grid(
            &grid_scene,
            &[0],
            1,
            Some(40),
            Some(40),
            0,
            ColorRgba::new(10, 20, 30, 255),
            BackendPreference::Cpu,
            letterbox_png.to_str().unwrap(),
        )
        .unwrap();
        assert_eq!(lres.width, 40);
        assert_eq!(lres.height, 40);
        assert!(lres.bytes > 100);

        // 3. Preview HTTP server: WAV HTTP Range 206 + X-Framex-Token shutdown
        let wav_prev = dir.path().join("preview_tone.wav");
        {
            let sr = 48000u32;
            let n = sr as usize / 2;
            let mut buf = Vec::with_capacity(44 + n * 2);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&((36 + n * 2) as u32).to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&sr.to_le_bytes());
            buf.extend_from_slice(&(sr * 2).to_le_bytes());
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&16u16.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&((n * 2) as u32).to_le_bytes());
            for _ in 0..n {
                buf.extend_from_slice(&1000i16.to_le_bytes());
            }
            fs::write(&wav_prev, buf).unwrap();
        }
        let prev_scene = SceneDocument {
            id: "PrevM5A".into(),
            width: 64,
            height: 64,
            fps: 10.0,
            total_frames: 4,
            background: Some(ColorRgba::BLACK),
            audio_tracks: vec![AudioTrack {
                path: wav_prev.to_string_lossy().into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(1.0),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                trim_start_sec: 0.0,
                duration_sec: None,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            layers: vec![],
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = crossbeam_channel::bounded::<PreviewReadyInfo>(1);
        let prev_thread_scene = prev_scene.clone();
        let stop_srv = Arc::clone(&stop);
        let srv_handle = std::thread::spawn(move || {
            run_preview_server(&prev_thread_scene, "127.0.0.1", 0, 1.0, BackendPreference::Cpu, None, stop_srv, |info| {
                let _ = tx.send(info.clone());
            })
        });
        let ready = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(!ready.shutdown_token.is_empty(), "shutdown_token must be non-empty");
        let addr = format!("{}:{}", ready.host, ready.port);
        // Range request on /api/audio
        let mut s_range = std::net::TcpStream::connect(&addr).unwrap();
        std::io::Write::write_all(
            &mut s_range,
            b"GET /api/audio HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-43\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        let mut resp_buf = Vec::new();
        std::io::Read::read_to_end(&mut s_range, &mut resp_buf).unwrap();
        let resp_str = String::from_utf8_lossy(&resp_buf);
        assert!(resp_str.contains("206 Partial Content"), "expected 206 Range response, got:\n{resp_str}");
        assert!(resp_buf.windows(4).any(|w| w == b"RIFF"), "expected RIFF header inside byte range 0-43");

        // Wrong shutdown token must return 403
        let mut s_bad_tok = std::net::TcpStream::connect(&addr).unwrap();
        std::io::Write::write_all(
            &mut s_bad_tok,
            b"POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nX-Framex-Token: wrong\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        let mut bad_buf = String::new();
        std::io::Read::read_to_string(&mut s_bad_tok, &mut bad_buf).unwrap();
        assert!(bad_buf.contains("403"), "mismatched shutdown token must fail 403: {bad_buf}");

        // Matching token shuts down cleanly
        let mut s_ok = std::net::TcpStream::connect(&addr).unwrap();
        let req_ok = format!(
            "POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nX-Framex-Token: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ready.shutdown_token
        );
        std::io::Write::write_all(&mut s_ok, req_ok.as_bytes()).unwrap();
        srv_handle.join().unwrap().unwrap();
    }

    #[test]
    fn m5b_still_bytes_and_compare_images_ssim_psnr_heatmap() {
        let dir = tempdir().unwrap();
        let make_scene = |rect_x: f64| SceneDocument {
            id: "M5BCompare".into(),
            width: 64,
            height: 64,
            fps: 10.0,
            total_frames: 2,
            background: Some(ColorRgba::new(15, 23, 42, 255)),
            layers: vec![LayerNode {
                id: "box".into(),
                from: 0,
                duration: 2,
                transform: TransformSpec {
                    x: AnimatedNumber::constant(rect_x),
                    y: AnimatedNumber::constant(16.0),
                    ..Default::default()
                },
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(24.0),
                    height: AnimatedNumber::constant(24.0),
                    radius: AnimatedNumber::constant(4.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                    }),
                    stroke: None,
                },
                ..Default::default()
            }],
            ..Default::default()
        };

        let bytes_res = render_still_bytes(&make_scene(8.0), 0, 1.0, BackendPreference::Cpu).unwrap();
        assert_eq!((bytes_res.width, bytes_res.height), (64, 64));
        let decoded_png = base64::engine::general_purpose::STANDARD
            .decode(&bytes_res.png_base64)
            .unwrap();
        assert!(decoded_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(decoded_png.len() as u64, bytes_res.bytes);

        let a_png = dir.path().join("a.png");
        let b_png = dir.path().join("b.png");
        let c_png = dir.path().join("c_small.png");
        let diff_png = dir.path().join("heatmap.png");
        render_still_with_cache(&make_scene(8.0), 0, 1.0, BackendPreference::Cpu, a_png.to_str().unwrap(), None).unwrap();
        render_still_with_cache(&make_scene(24.0), 0, 1.0, BackendPreference::Cpu, b_png.to_str().unwrap(), None).unwrap();
        render_still_with_cache(&make_scene(8.0), 0, 0.5, BackendPreference::Cpu, c_png.to_str().unwrap(), None).unwrap();

        let same = compare_images(a_png.to_str().unwrap(), a_png.to_str().unwrap(), None, 0).unwrap();
        assert!(same.identical);
        assert!(same.ssim > 0.9999, "identical ssim={}", same.ssim);
        assert!(same.psnr_db.is_none());
        assert_eq!(same.diff_pixel_ratio, 0.0);

        let diff = compare_images(
            a_png.to_str().unwrap(),
            b_png.to_str().unwrap(),
            Some(diff_png.to_str().unwrap()),
            0,
        )
        .unwrap();
        assert!(!diff.identical);
        assert!(diff.ssim > 0.0 && diff.ssim < 1.0, "expected partial ssim, got {}", diff.ssim);
        assert!(diff.psnr_db.is_some_and(|p| p > 0.0 && p.is_finite()));
        assert!(diff.max_channel_diff > 50);
        assert!(diff.diff_pixel_ratio > 0.0);
        assert!(diff_png.is_file() && fs::metadata(&diff_png).unwrap().len() > 100);

        let mismatch = compare_images(a_png.to_str().unwrap(), c_png.to_str().unwrap(), None, 0);
        assert!(mismatch.is_err(), "dimension mismatch must error");
    }
}
