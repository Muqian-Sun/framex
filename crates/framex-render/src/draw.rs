//! Full Skia 2D vector, text layout, image/SVG, video-frame, filter, clip, and tight-bounds cacheLayer renderer.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use framex_ir::*;
use lru::LruCache;
use skia_safe::canvas::{SaveLayerRec, SrcRectConstraint};
use skia_safe::font_style::{Slant, Weight, Width};
use skia_safe::gpu::{Budgeted, DirectContext, Mipmapped};
use skia_safe::runtime_effect::{ChildPtr, RuntimeShaderBuilder};
use skia_safe::textlayout::{
    FontCollection, Paragraph, ParagraphBuilder, ParagraphStyle, TextAlign as SkTextAlign,
    TextDecoration as SkTextDecoration, TextShadow, TextStyle,
};
use skia_safe::vertices::VertexMode;
use skia_safe::{
    color_filters, dash_path_effect, gradient, image_filters, paint, surfaces, svg, utils,
    AlphaType, BlendMode as SkBlendMode, BlurStyle, Canvas, ClipOp, Color, Color4f, ColorFilter,
    ColorMatrix, ColorType, Data, FontMgr, FontStyle, Image, ImageInfo, MaskFilter, Matrix, Paint,
    Path, PathBuilder, PathMeasure, Point, RRect, Rect, RuntimeEffect, SamplingOptions, Size,
    TileMode, Vertices, M44,
};

use crate::assets::{
    AnimatedRasterAsset, ArcBytes, AssetPool, CachedLayerEntry, DecodedVideoFrame, SharedRgbaImage,
    StoredImageAsset,
};
use crate::layout::{effective_text_max_width, solve_layout_tree, ComputedLayoutBox, SolvedLayoutTree};
use crate::lottie::LottieInstance;

#[derive(Debug, Clone, Copy)]
struct Mat4([f32; 16]);

impl Mat4 {
    #[inline]
    const fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn translate(x: f32, y: f32, z: f32) -> Self {
        Self([
            1.0, 0.0, 0.0, x,
            0.0, 1.0, 0.0, y,
            0.0, 0.0, 1.0, z,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn scale(sx: f32, sy: f32, sz: f32) -> Self {
        Self([
            sx, 0.0, 0.0, 0.0,
            0.0, sy, 0.0, 0.0,
            0.0, 0.0, sz, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_x(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, c, -s, 0.0,
            0.0, s, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_y(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            c, 0.0, s, 0.0,
            0.0, 1.0, 0.0, 0.0,
            -s, 0.0, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_z(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            c, -s, 0.0, 0.0,
            s, c, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn skew(sx_deg: f32, sy_deg: f32) -> Self {
        Self([
            1.0, sx_deg.to_radians().tan(), 0.0, 0.0,
            sy_deg.to_radians().tan(), 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn perspective(d: f32) -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, -1.0 / d, 1.0,
        ])
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            let r4 = r * 4;
            for c in 0..4 {
                out[r4 + c] = a[r4] * b[c]
                    + a[r4 + 1] * b[4 + c]
                    + a[r4 + 2] * b[8 + c]
                    + a[r4 + 3] * b[12 + c];
            }
        }
        Self(out)
    }

    #[inline]
    fn mul_vec4(&self, x: f32, y: f32, z: f32, w: f32) -> [f32; 4] {
        let m = &self.0;
        [
            m[0] * x + m[1] * y + m[2] * z + m[3] * w,
            m[4] * x + m[5] * y + m[6] * z + m[7] * w,
            m[8] * x + m[9] * y + m[10] * z + m[11] * w,
            m[12] * x + m[13] * y + m[14] * z + m[15] * w,
        ]
    }

    #[inline]
    fn to_m44(&self) -> M44 {
        M44::row_major(&self.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct Light25dCtx {
    dir: [f32; 3],
    ambient: f32,
    diffuse: f32,
    specular: f32,
    shininess: f32,
    color_rgb: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
struct FrameDrawCtx {
    frame_time: f64,
    fps: f64,
    scene_w: u32,
    scene_h: u32,
    scale: f32,
    cam_view: Mat4,
    cam_proj: Mat4,
    cam_has_3d: bool,
    parent_rigid: Mat4,
    parent_proj: Mat4,
    cam_focus_z: f32,
    cam_aperture: f32,
    cam_max_dof_blur: f32,
    light_25d: Option<Light25dCtx>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StrokeCacheKey {
    color: ColorRgba,
    width_bits: u32,
    cap: u8,
    join: u8,
    dash_bits: Vec<u32>,
    dash_offset_bits: u32,
}

impl StrokeCacheKey {
    fn from_eval(s: &EvaluatedStroke) -> Self {
        Self {
            color: s.color,
            width_bits: s.width.to_bits(),
            cap: match s.cap {
                StrokeCap::Butt => 0,
                StrokeCap::Round => 1,
                StrokeCap::Square => 2,
            },
            join: match s.join {
                StrokeJoin::Miter => 0,
                StrokeJoin::Round => 1,
                StrokeJoin::Bevel => 2,
            },
            dash_bits: s.dash.iter().map(|d| d.to_bits()).collect(),
            dash_offset_bits: s.dash_offset.to_bits(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShadowCacheKey {
    offset_x_bits: u32,
    offset_y_bits: u32,
    blur_bits: u32,
    color: ColorRgba,
}

impl ShadowCacheKey {
    fn from_eval(sh: &EvaluatedShadow) -> Self {
        Self {
            offset_x_bits: sh.offset_x.to_bits(),
            offset_y_bits: sh.offset_y.to_bits(),
            blur_bits: sh.blur.to_bits(),
            color: sh.color,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TextRunCacheKey {
    text: String,
    font_family: String,
    font_size_bits: u32,
    font_weight: i32,
    italic: bool,
    color: ColorRgba,
    background_color: Option<ColorRgba>,
    decoration: TextDecoration,
    letter_spacing_bits: u32,
    stroke: Option<StrokeCacheKey>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ParagraphCacheKey {
    text: String,
    runs: Vec<TextRunCacheKey>,
    max_width_bits: Option<u32>,
    line_height_bits: Option<u32>,
    font_family: String,
    font_size_bits: u32,
    font_weight: i32,
    italic: bool,
    color: ColorRgba,
    background_color: Option<ColorRgba>,
    decoration: TextDecoration,
    align: u8,
    letter_spacing_bits: u32,
    stroke: Option<StrokeCacheKey>,
    shadow: Option<ShadowCacheKey>,
    max_lines: Option<usize>,
    ellipsis: Option<String>,
}

pub(crate) struct CachedParagraph {
    pub(crate) stroke: Option<Paragraph>,
    pub(crate) fill: Paragraph,
}

pub(crate) struct ParagraphParams<'a> {
    pub text: &'a str,
    pub runs: &'a [EvaluatedTextRun],
    pub max_width: Option<f32>,
    pub line_height: Option<f32>,
    pub font_family: &'a str,
    pub font_size: f32,
    pub font_weight: i32,
    pub italic: bool,
    pub color: ColorRgba,
    pub background_color: Option<ColorRgba>,
    pub decoration: TextDecoration,
    pub align: TextAlign,
    pub letter_spacing: f32,
    pub stroke: Option<&'a EvaluatedStroke>,
    pub shadow: Option<&'a EvaluatedShadow>,
    pub max_lines: Option<usize>,
    pub ellipsis: Option<&'a str>,
}

/// Per-thread Skia resource cache (non-Send Skia handles derived from the Arc-shared AssetPool).
pub struct ThreadDrawState {
    pub font_collection: FontCollection,
    pub font_mgr: FontMgr,
    raster_images: HashMap<String, Image>,
    animated_images: LruCache<(String, usize), (Image, bool)>,
    svg_doms: HashMap<String, svg::Dom>,
    lotties: HashMap<String, LottieInstance>,
    cached_layers: LruCache<String, (Arc<CachedLayerEntry>, Image)>,
    sequence_images: LruCache<(String, usize), (Image, bool)>,
    parsed_paths: LruCache<String, Path>,
    paragraphs: LruCache<ParagraphCacheKey, CachedParagraph>,
    compiled_effects: LruCache<String, RuntimeEffect>,
}

impl ThreadDrawState {
    pub fn new(assets: &AssetPool) -> Self {
        let mut raster_images = HashMap::new();
        for (id, stored) in &assets.images {
            match stored {
                StoredImageAsset::Raster(shared) => {
                    if let Some(img) = shared.to_skia_image() {
                        raster_images.insert(id.clone(), img);
                    }
                }
                StoredImageAsset::Animated(anim) => {
                    if let Some(first) = anim.frames.first() {
                        if let Some(img) = first.to_skia_image() {
                            raster_images.insert(id.clone(), img);
                        }
                    }
                }
                StoredImageAsset::Svg(_) => {}
            }
        }
        Self {
            font_collection: assets.build_font_collection(),
            font_mgr: FontMgr::new(),
            raster_images,
            animated_images: LruCache::new(NonZeroUsize::new(64).expect("non-zero")),
            svg_doms: HashMap::new(),
            lotties: HashMap::new(),
            cached_layers: LruCache::new(NonZeroUsize::new(64).expect("non-zero")),
            sequence_images: LruCache::new(NonZeroUsize::new(16).expect("non-zero")),
            parsed_paths: LruCache::new(NonZeroUsize::new(256).expect("non-zero")),
            paragraphs: LruCache::new(NonZeroUsize::new(256).expect("non-zero")),
            compiled_effects: LruCache::new(NonZeroUsize::new(64).expect("non-zero")),
        }
    }

    /// Uploads static raster image assets once into resident GPU textures for Ganesh rendering.
    pub fn promote_assets_to_gpu(&mut self, gpu_ctx: &mut DirectContext) {
        for img in self.raster_images.values_mut() {
            if let Some(tex) = skia_safe::gpu::ganesh::images::texture_from_image(
                gpu_ctx,
                img,
                Mipmapped::Yes,
                Budgeted::Yes,
            )
            .or_else(|| {
                skia_safe::gpu::ganesh::images::texture_from_image(
                    gpu_ctx,
                    img,
                    Mipmapped::No,
                    Budgeted::Yes,
                )
            }) {
                *img = tex;
            }
        }
    }

    pub(crate) fn get_svg_dom(&mut self, id: &str, assets: &AssetPool) -> Option<&mut svg::Dom> {
        if !self.svg_doms.contains_key(id) {
            if let Some(StoredImageAsset::Svg(bytes)) = assets.images.get(id) {
                if let Ok(dom) = svg::Dom::from_bytes(bytes.as_slice(), self.font_mgr.clone()) {
                    self.svg_doms.insert(id.to_string(), dom);
                }
            }
        }
        self.svg_doms.get_mut(id)
    }

    fn get_lottie(&mut self, id: &str, assets: &AssetPool) -> Option<&mut LottieInstance> {
        if !self.lotties.contains_key(id) {
            if let Some(bytes) = assets.lotties.get(id) {
                if let Ok(inst) = LottieInstance::from_bytes(bytes.as_slice()) {
                    self.lotties.insert(id.to_string(), inst);
                }
            }
        }
        self.lotties.get_mut(id)
    }

    fn get_or_load_sequence_image(
        &mut self,
        asset_id: &str,
        idx: usize,
        assets: &AssetPool,
        gpu_ctx: Option<&mut DirectContext>,
    ) -> Option<Image> {
        // On CPU, `SharedRgbaImage::to_skia_image()` is already zero-copy (`Data::new_with_owner`),
        // so go directly through `assets.sequence_cache` to share budget & LRU stats across threads.
        // On GPU, promote to a resident Ganesh texture lazily on 2nd hit (held/looped frames) so
        // streaming 1-shot sequence frames avoid eager upload allocation overhead.
        let Some(ctx) = gpu_ctx else {
            let shared = assets.load_sequence_frame(asset_id, idx)?;
            return shared.to_skia_image();
        };
        let key = (asset_id.to_string(), idx);
        if let Some((cached, promoted)) = self.sequence_images.get_mut(&key) {
            if !*promoted {
                let tex = maybe_promote_to_gpu(cached.clone(), Some(ctx));
                *cached = tex;
                *promoted = true;
            }
            return Some(cached.clone());
        }
        let shared = assets.load_sequence_frame(asset_id, idx)?;
        let sk_img = shared.to_skia_image()?;
        self.sequence_images.put(key, (sk_img.clone(), false));
        Some(sk_img)
    }

    fn get_or_load_animated_image(
        &mut self,
        asset_id: &str,
        idx: usize,
        anim: &AnimatedRasterAsset,
        gpu_ctx: Option<&mut DirectContext>,
    ) -> Option<Image> {
        let shared = anim.frames.get(idx)?;
        let Some(ctx) = gpu_ctx else {
            return shared.to_skia_image();
        };
        let key = (asset_id.to_string(), idx);
        if let Some((cached, promoted)) = self.animated_images.get_mut(&key) {
            if !*promoted {
                let tex = maybe_promote_to_gpu(cached.clone(), Some(ctx));
                *cached = tex;
                *promoted = true;
            }
            return Some(cached.clone());
        }
        let sk_img = shared.to_skia_image()?;
        self.animated_images.put(key, (sk_img.clone(), false));
        Some(sk_img)
    }

    fn get_or_parse_svg_path(&mut self, d: &str) -> Option<Path> {
        if let Some(p) = self.parsed_paths.get(d) {
            return Some(p.clone());
        }
        let parsed = utils::parse_path::from_svg(d)?;
        self.parsed_paths.put(d.to_string(), parsed.clone());
        Some(parsed)
    }

    fn get_or_compile_sksl(&mut self, sksl: &str) -> Option<RuntimeEffect> {
        if let Some(eff) = self.compiled_effects.get(sksl) {
            return Some(eff.clone());
        }
        let eff = RuntimeEffect::make_for_shader(sksl, None).ok()?;
        self.compiled_effects.put(sksl.to_string(), eff.clone());
        Some(eff)
    }
}

fn maybe_promote_to_gpu(img: Image, gpu_ctx: Option<&mut DirectContext>) -> Image {
    if let Some(ctx) = gpu_ctx {
        skia_safe::gpu::ganesh::images::texture_from_image(
            ctx,
            &img,
            Mipmapped::Yes,
            Budgeted::Yes,
        )
        .or_else(|| {
            skia_safe::gpu::ganesh::images::texture_from_image(
                ctx,
                &img,
                Mipmapped::No,
                Budgeted::Yes,
            )
        })
        .unwrap_or(img)
    } else {
        img
    }
}

#[inline]
fn to_sk_color(c: ColorRgba) -> Color {
    Color::from_argb(c.a, c.r, c.g, c.b)
}

#[inline]
fn to_sk_blend(mode: BlendMode) -> SkBlendMode {
    match mode {
        BlendMode::SrcOver => SkBlendMode::SrcOver,
        BlendMode::Clear => SkBlendMode::Clear,
        BlendMode::Src => SkBlendMode::Src,
        BlendMode::Dst => SkBlendMode::Dst,
        BlendMode::DstOver => SkBlendMode::DstOver,
        BlendMode::SrcIn => SkBlendMode::SrcIn,
        BlendMode::DstIn => SkBlendMode::DstIn,
        BlendMode::SrcOut => SkBlendMode::SrcOut,
        BlendMode::DstOut => SkBlendMode::DstOut,
        BlendMode::SrcATop => SkBlendMode::SrcATop,
        BlendMode::DstATop => SkBlendMode::DstATop,
        BlendMode::Xor => SkBlendMode::Xor,
        BlendMode::Multiply => SkBlendMode::Multiply,
        BlendMode::Screen => SkBlendMode::Screen,
        BlendMode::Overlay => SkBlendMode::Overlay,
        BlendMode::Darken => SkBlendMode::Darken,
        BlendMode::Lighten => SkBlendMode::Lighten,
        BlendMode::ColorDodge => SkBlendMode::ColorDodge,
        BlendMode::ColorBurn => SkBlendMode::ColorBurn,
        BlendMode::HardLight => SkBlendMode::HardLight,
        BlendMode::SoftLight => SkBlendMode::SoftLight,
        BlendMode::Difference => SkBlendMode::Difference,
        BlendMode::Exclusion => SkBlendMode::Exclusion,
        BlendMode::Plus => SkBlendMode::Plus,
        BlendMode::Modulate => SkBlendMode::Modulate,
    }
}

#[inline]
fn to_sk_tile_mode(mode: ImageTileMode) -> TileMode {
    match mode {
        ImageTileMode::Repeat => TileMode::Repeat,
        ImageTileMode::Clamp => TileMode::Clamp,
        ImageTileMode::Mirror => TileMode::Mirror,
        ImageTileMode::Decal => TileMode::Decal,
    }
}

/// Builds a configured Skia `RuntimeShaderBuilder` with auto-bound `u_time` / `u_frame` / `u_resolution`,
/// user uniforms, and optional image asset child shaders.
fn build_sksl_shader_builder(
    spec: &EvaluatedSkslShader,
    fctx: FrameDrawCtx,
    res_w: f32,
    res_h: f32,
    state: &mut ThreadDrawState,
) -> Option<RuntimeShaderBuilder> {
    let effect = state.get_or_compile_sksl(&spec.sksl)?;
    let has_time = effect.find_uniform("u_time").is_some();
    let has_frame = effect.find_uniform("u_frame").is_some();
    let has_res = effect.find_uniform("u_resolution").is_some();

    let mut builder = RuntimeShaderBuilder::new(effect);
    if has_time {
        let t = (fctx.frame_time / fctx.fps.max(1e-6)) as f32;
        let _ = builder.set_uniform_float("u_time", &[t]);
    }
    if has_frame {
        let _ = builder.set_uniform_float("u_frame", &[fctx.frame_time as f32]);
    }
    if has_res {
        let _ = builder.set_uniform_float("u_resolution", &[res_w, res_h]);
    }
    for (name, val) in &spec.uniforms {
        match val {
            EvaluatedShaderUniform::Float(v) => {
                let _ = builder.set_uniform_float(name, &[*v]);
            }
            EvaluatedShaderUniform::Vec2(v) => {
                let _ = builder.set_uniform_float(name, v);
            }
            EvaluatedShaderUniform::Vec3(v) => {
                let _ = builder.set_uniform_float(name, v);
            }
            EvaluatedShaderUniform::Vec4(v) => {
                let _ = builder.set_uniform_float(name, v);
            }
            EvaluatedShaderUniform::Int(v) => {
                let _ = builder.set_uniform_int(name, &[*v]);
            }
        }
    }
    let sampling = SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::None);
    for (uname, asset_id) in &spec.image_uniforms {
        if let Some(img) = state.raster_images.get(asset_id) {
            if let Some(sh) = img.to_shader((TileMode::Clamp, TileMode::Clamp), sampling, None) {
                let _ = builder.set_child(uname, Some(ChildPtr::Shader(sh)));
            }
        }
    }
    Some(builder)
}

/// Builds a Skia `ColorMatrix` combining exposure, contrast, saturation, W3C SVG hueRotate,
/// additive brightness, and an optional raw 4x5 matrix.
fn build_color_adjust_filter(ca: &EvaluatedColorAdjust) -> ColorFilter {
    let mut cm = ColorMatrix::default();

    if ca.exposure.abs() > 1e-4 {
        let gain = 2.0_f32.powf(ca.exposure);
        let mut m = ColorMatrix::default();
        m.set_scale(gain, gain, gain, 1.0);
        cm.post_concat(&m);
    }

    if (ca.contrast - 1.0).abs() > 1e-4 {
        let c = ca.contrast;
        let t = 0.5 * (1.0 - c);
        let mut m = ColorMatrix::default();
        m.set_scale(c, c, c, 1.0);
        m.post_translate(t, t, t, 0.0);
        cm.post_concat(&m);
    }

    if (ca.saturation - 1.0).abs() > 1e-4 {
        let mut m = ColorMatrix::default();
        m.set_saturation(ca.saturation.max(0.0));
        cm.post_concat(&m);
    }

    if ca.hue_rotate_deg.abs() > 1e-4 {
        // W3C Filter Effects Level 1 / SVG 1.1 exact `feColorMatrix type="hueRotate"` matrix
        let rad = ca.hue_rotate_deg.to_radians();
        let cos = rad.cos();
        let sin = rad.sin();
        let mut m = ColorMatrix::default();
        m.set_row_major(&[
            0.213 + 0.787 * cos - 0.213 * sin,
            0.715 - 0.715 * cos - 0.715 * sin,
            0.072 - 0.072 * cos + 0.928 * sin,
            0.0,
            0.0,
            0.213 - 0.213 * cos + 0.143 * sin,
            0.715 + 0.285 * cos + 0.140 * sin,
            0.072 - 0.072 * cos - 0.283 * sin,
            0.0,
            0.0,
            0.213 - 0.213 * cos - 0.787 * sin,
            0.715 - 0.715 * cos + 0.715 * sin,
            0.072 + 0.928 * cos + 0.072 * sin,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ]);
        cm.post_concat(&m);
    }

    if ca.brightness.abs() > 1e-4 {
        cm.post_translate(ca.brightness, ca.brightness, ca.brightness, 0.0);
    }

    if let Some(raw) = &ca.matrix {
        let mut m = ColorMatrix::default();
        m.set_row_major(raw);
        cm.post_concat(&m);
    }

    color_filters::matrix(&cm, None)
}

fn make_fill_paint(
    fill: &EvaluatedFill,
    fctx: FrameDrawCtx,
    res_w: f32,
    res_h: f32,
    state: &mut ThreadDrawState,
) -> Paint {
    let mut paint = Paint::default();
    paint.set_anti_alias(true);
    paint.set_style(paint::Style::Fill);
    match fill {
        EvaluatedFill::Solid(c) => {
            paint.set_color(to_sk_color(*c));
        }
        EvaluatedFill::LinearGradient {
            x0,
            y0,
            x1,
            y1,
            stops,
        } => {
            let colors: Vec<Color4f> = stops.iter().map(|s| Color4f::from(to_sk_color(s.color))).collect();
            let pos: Vec<f32> = stops.iter().map(|s| s.offset).collect();
            let gc = gradient::Colors::new(&colors, Some(pos.as_slice()), TileMode::Clamp, None);
            let grad = gradient::Gradient::new(gc, gradient::Interpolation::default());
            if let Some(sh) = gradient::shaders::linear_gradient(
                (Point::new(*x0, *y0), Point::new(*x1, *y1)),
                &grad,
                None,
            ) {
                paint.set_shader(sh);
            }
        }
        EvaluatedFill::RadialGradient {
            cx,
            cy,
            radius,
            stops,
        } => {
            let colors: Vec<Color4f> = stops.iter().map(|s| Color4f::from(to_sk_color(s.color))).collect();
            let pos: Vec<f32> = stops.iter().map(|s| s.offset).collect();
            let gc = gradient::Colors::new(&colors, Some(pos.as_slice()), TileMode::Clamp, None);
            let grad = gradient::Gradient::new(gc, gradient::Interpolation::default());
            if let Some(sh) = gradient::shaders::radial_gradient(
                (Point::new(*cx, *cy), (*radius).max(0.001)),
                &grad,
                None,
            ) {
                paint.set_shader(sh);
            }
        }
        EvaluatedFill::SweepGradient { cx, cy, stops } => {
            let colors: Vec<Color4f> = stops.iter().map(|s| Color4f::from(to_sk_color(s.color))).collect();
            let pos: Vec<f32> = stops.iter().map(|s| s.offset).collect();
            let gc = gradient::Colors::new(&colors, Some(pos.as_slice()), TileMode::Clamp, None);
            let grad = gradient::Gradient::new(gc, gradient::Interpolation::default());
            if let Some(sh) = gradient::shaders::sweep_gradient(
                Point::new(*cx, *cy),
                (0.0, 360.0),
                &grad,
                None,
            ) {
                paint.set_shader(sh);
            }
        }
        EvaluatedFill::ImagePattern {
            asset_id,
            tile_x,
            tile_y,
            scale_x,
            scale_y,
            offset_x,
            offset_y,
            rotation_deg,
        } => {
            if let Some(img) = state.raster_images.get(asset_id) {
                let mut mat = Matrix::new_identity();
                mat.post_scale((*scale_x, *scale_y), None);
                if rotation_deg.abs() > 1e-4 {
                    mat.post_rotate(*rotation_deg, None);
                }
                if offset_x.abs() > 1e-4 || offset_y.abs() > 1e-4 {
                    mat.post_translate((*offset_x, *offset_y));
                }
                let sampling =
                    SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear);
                if let Some(sh) = img.to_shader(
                    (to_sk_tile_mode(*tile_x), to_sk_tile_mode(*tile_y)),
                    sampling,
                    Some(&mat),
                ) {
                    paint.set_shader(sh);
                }
            }
        }
        EvaluatedFill::Sksl(spec) => {
            if let Some(builder) = build_sksl_shader_builder(spec, fctx, res_w, res_h, state) {
                if let Some(sh) = builder.make_shader(&Matrix::new_identity()) {
                    paint.set_shader(sh);
                }
            }
        }
    }
    paint
}

fn make_rrect(
    rect: Rect,
    radius: f32,
    corner_radii: Option<EvaluatedCornerRadii>,
) -> Option<RRect> {
    if let Some(cr) = corner_radii {
        let tl = cr.top_left.max(0.0);
        let tr = cr.top_right.max(0.0);
        let br = cr.bottom_right.max(0.0);
        let bl = cr.bottom_left.max(0.0);
        if tl > 0.0 || tr > 0.0 || br > 0.0 || bl > 0.0 {
            let radii = [
                skia_safe::Vector::new(tl, tl),
                skia_safe::Vector::new(tr, tr),
                skia_safe::Vector::new(br, br),
                skia_safe::Vector::new(bl, bl),
            ];
            return Some(RRect::new_rect_radii(rect, &radii));
        }
        return None;
    }
    if radius > 0.0 {
        Some(RRect::new_rect_xy(rect, radius, radius))
    } else {
        None
    }
}

fn make_stroke_paint(stroke: &EvaluatedStroke) -> Option<Paint> {
    if stroke.width <= 0.0 {
        return None;
    }
    let mut paint = Paint::default();
    paint.set_anti_alias(true);
    paint.set_style(paint::Style::Stroke);
    paint.set_color(to_sk_color(stroke.color));
    apply_stroke_props(&mut paint, stroke);
    Some(paint)
}

fn make_stroke_paint_ctx(
    stroke: &EvaluatedStroke,
    fctx: FrameDrawCtx,
    res_w: f32,
    res_h: f32,
    state: &mut ThreadDrawState,
) -> Option<Paint> {
    if stroke.width <= 0.0 {
        return None;
    }
    let mut paint = if let Some(fill) = &stroke.fill {
        make_fill_paint(fill, fctx, res_w, res_h, state)
    } else {
        let mut p = Paint::default();
        p.set_color(to_sk_color(stroke.color));
        p
    };
    paint.set_anti_alias(true);
    paint.set_style(paint::Style::Stroke);
    apply_stroke_props(&mut paint, stroke);
    Some(paint)
}

fn apply_stroke_props(paint: &mut Paint, stroke: &EvaluatedStroke) {
    paint.set_stroke_width(stroke.width);
    paint.set_stroke_cap(match stroke.cap {
        StrokeCap::Butt => paint::Cap::Butt,
        StrokeCap::Round => paint::Cap::Round,
        StrokeCap::Square => paint::Cap::Square,
    });
    paint.set_stroke_join(match stroke.join {
        StrokeJoin::Miter => paint::Join::Miter,
        StrokeJoin::Round => paint::Join::Round,
        StrokeJoin::Bevel => paint::Join::Bevel,
    });
    if stroke.dash.len() >= 2 {
        if let Some(pe) = dash_path_effect::new(&stroke.dash, stroke.dash_offset) {
            paint.set_path_effect(pe);
        }
    }
}

/// Evaluates position `(x, y)` and optional tangent angle `angle_deg` along an SVG motion path
/// using Skia's native `PathMeasure::pos_tan` across all contours.
pub(crate) fn resolve_motion_path(
    mp: &EvaluatedMotionPath,
    state: &mut ThreadDrawState,
) -> Option<(f32, f32, f32)> {
    let path = state.get_or_parse_svg_path(&mp.d)?;
    let mut total_len = 0.0f32;
    {
        let mut pm = PathMeasure::new(&path, false, None);
        loop {
            total_len += pm.length();
            if !pm.next_contour() {
                break;
            }
        }
    }
    if total_len <= 1e-5 {
        return None;
    }
    let target_dist = mp.progress.clamp(0.0, 1.0) * total_len;
    let mut pm = PathMeasure::new(&path, false, None);
    let mut cursor = 0.0f32;
    let mut last_sample: Option<(f32, f32, f32)> = None;
    loop {
        let clen = pm.length();
        let next_cursor = cursor + clen;
        if clen > 0.0 {
            let local_dist = (target_dist - cursor).clamp(0.0, clen);
            if let Some((pos, tan)) = pm.pos_tan(local_dist) {
                let angle = if mp.auto_rotate {
                    tan.y.atan2(tan.x).to_degrees() + mp.rotation_offset_deg
                } else {
                    0.0
                };
                last_sample = Some((pos.x, pos.y, angle));
                if target_dist <= next_cursor + 1e-4 {
                    return last_sample;
                }
            }
        }
        cursor = next_cursor;
        if !pm.next_contour() {
            break;
        }
    }
    last_sample
}

/// Extracts sub-path segment `[trim_start, trim_end]` shifted by `trim_offset` across all contours
/// using Skia's native `PathMeasure`.
fn trim_skia_path(path: &Path, trim_start: f32, trim_end: f32, trim_offset: f32) -> Path {
    let a = trim_start.min(trim_end).clamp(0.0, 1.0);
    let b = trim_start.max(trim_end).clamp(0.0, 1.0);
    if a <= 1e-4 && b >= 1.0 - 1e-4 && trim_offset.abs() <= 1e-4 {
        return path.clone();
    }
    if (b - a) <= 1e-5 {
        return Path::new();
    }

    // Pass 1: measure total length across all contours
    let mut total_len = 0.0f32;
    {
        let mut pm = PathMeasure::new(path, false, None);
        loop {
            total_len += pm.length();
            if !pm.next_contour() {
                break;
            }
        }
    }
    if total_len <= 1e-5 {
        return Path::new();
    }

    // Compute 1 or 2 normalized intervals in [0.0, 1.0] after wrapping `trim_offset`
    let span = (b - a).min(1.0);
    let start_n = (a + trim_offset).rem_euclid(1.0);
    let end_n = start_n + span;
    let mut intervals = [(0.0f32, 0.0f32); 2];
    let n_intervals = if end_n <= 1.0 + 1e-5 {
        intervals[0] = (start_n * total_len, end_n.min(1.0) * total_len);
        1
    } else {
        intervals[0] = (start_n * total_len, total_len);
        intervals[1] = (0.0, (end_n - 1.0).min(1.0) * total_len);
        2
    };

    // Pass 2: extract matching segments across contours
    let mut pb = PathBuilder::default();
    for &(seg_start, seg_end) in &intervals[..n_intervals] {
        let mut pm = PathMeasure::new(path, false, None);
        let mut cursor = 0.0f32;
        loop {
            let clen = pm.length();
            let c_end = cursor + clen;
            if clen > 0.0 && seg_end > cursor && seg_start < c_end {
                let local_s = (seg_start - cursor).max(0.0);
                let local_e = (seg_end - cursor).min(clen);
                if local_e > local_s {
                    pm.get_segment(local_s, local_e, &mut pb, true);
                }
            }
            cursor = c_end;
            if !pm.next_contour() {
                break;
            }
        }
    }
    pb.detach()
}

fn default_corner_pin_src(
    layer: &EvaluatedLayer,
    fctx: FrameDrawCtx,
    state: &mut ThreadDrawState,
    layout_size: Option<(f32, f32)>,
) -> [Point; 4] {
    let rect = match &layer.kind {
        EvaluatedLayerKind::Rect { width, height, .. }
        | EvaluatedLayerKind::Image { width, height, .. }
        | EvaluatedLayerKind::ImageSequence { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. }
        | EvaluatedLayerKind::Lottie { width, height, .. } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            Rect::from_wh(w, h)
        }
        EvaluatedLayerKind::Layout(_) => {
            let (w, h) = layout_size.unwrap_or((fctx.scene_w as f32, fctx.scene_h as f32));
            Rect::from_wh(w, h)
        }
        EvaluatedLayerKind::Circle { radius, .. } => {
            if let Some((w, h)) = layout_size {
                Rect::from_wh(w, h)
            } else {
                Rect::from_ltrb(-*radius, -*radius, *radius, *radius)
            }
        }
        _ => compute_layer_local_bounds(layer, state, 0.0, layout_size)
            .unwrap_or_else(|| Rect::from_wh(fctx.scene_w as f32, fctx.scene_h as f32)),
    };
    [
        Point::new(rect.left, rect.top),
        Point::new(rect.right, rect.top),
        Point::new(rect.right, rect.bottom),
        Point::new(rect.left, rect.bottom),
    ]
}

fn fast_layer_sample_bounds(layer: &EvaluatedLayer, layout_size: Option<(f32, f32)>) -> Rect {
    if let Some((w, h)) = layout_size {
        return Rect::from_wh(w, h);
    }
    match &layer.kind {
        EvaluatedLayerKind::Rect { width, height, .. }
        | EvaluatedLayerKind::Image { width, height, .. }
        | EvaluatedLayerKind::ImageSequence { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. }
        | EvaluatedLayerKind::Lottie { width, height, .. } => Rect::from_wh(*width, *height),
        EvaluatedLayerKind::Circle { radius, .. } => {
            Rect::from_ltrb(-*radius, -*radius, *radius, *radius)
        }
        EvaluatedLayerKind::Text {
            max_width,
            font_size,
            ..
        } => {
            if let Some(mw) = max_width {
                Rect::from_wh(*mw, (*font_size * 1.2).max(16.0))
            } else {
                Rect::from_xywh(
                    layer.transform.anchor_x - 40.0,
                    layer.transform.anchor_y - 20.0,
                    80.0,
                    40.0,
                )
            }
        }
        EvaluatedLayerKind::Polygon { points, .. } if !points.is_empty() => {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for pt in points {
                min_x = min_x.min(pt.x);
                min_y = min_y.min(pt.y);
                max_x = max_x.max(pt.x);
                max_y = max_y.max(pt.y);
            }
            Rect::from_ltrb(min_x, min_y, max_x, max_y)
        }
        EvaluatedLayerKind::MeshWarp { mesh, .. } => {
            let pts: &[Point2] = match mesh {
                EvaluatedMeshWarpMode::CoonsPatch { cubics, .. } => cubics.as_slice(),
                EvaluatedMeshWarpMode::Grid { points, .. } => points.as_slice(),
            };
            if pts.is_empty() {
                Rect::from_xywh(layer.transform.anchor_x, layer.transform.anchor_y, 1.0, 1.0)
            } else {
                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for pt in pts {
                    min_x = min_x.min(pt.x);
                    min_y = min_y.min(pt.y);
                    max_x = max_x.max(pt.x);
                    max_y = max_y.max(pt.y);
                }
                Rect::from_ltrb(min_x, min_y, max_x, max_y)
            }
        }
        _ => Rect::from_xywh(
            layer.transform.anchor_x - 40.0,
            layer.transform.anchor_y - 40.0,
            80.0,
            80.0,
        ),
    }
}

/// Builds `(has_3d, model_rigid_without_persp, model_full_with_persp)` for a layer transform
/// around 3D anchor `(anchor_x, anchor_y, anchor_z)` with an optional parent layout slot offset
/// and optional resolved MotionPath `(pos_x, pos_y, tangent_angle_deg)`.
fn build_layer_matrices_with_offset(
    t: &EvaluatedTransform,
    slot_offset: (f32, f32),
    motion_path_sample: Option<(f32, f32, f32)>,
) -> (bool, Mat4, Mat4) {
    let (mp_dx, mp_dy, mp_rot) = match motion_path_sample {
        Some((px, py, deg)) => (px - t.anchor_x, py - t.anchor_y, deg),
        None => (0.0, 0.0, 0.0),
    };
    let tx = t.x + slot_offset.0 + mp_dx;
    let ty = t.y + slot_offset.1 + mp_dy;
    let eff_rot = t.rotation_deg + mp_rot;
    let has_3d = t.perspective > 1e-2
        || t.rotate_x_deg.abs() > 1e-4
        || t.rotate_y_deg.abs() > 1e-4
        || t.z.abs() > 1e-4
        || t.anchor_z.abs() > 1e-4;
    let has_skew = t.skew_x_deg.abs() > 1e-4 || t.skew_y_deg.abs() > 1e-4;
    let has_2d =
        eff_rot.abs() > 1e-4 || (t.scale_x - 1.0).abs() > 1e-4 || (t.scale_y - 1.0).abs() > 1e-4;

    if !has_3d && !has_skew && !has_2d {
        let m = Mat4::translate(tx, ty, 0.0);
        return (false, m, m);
    }

    let mut inner = Mat4::identity();
    if has_3d {
        if t.rotate_y_deg.abs() > 1e-4 {
            inner = inner.mul(&Mat4::rotate_y(t.rotate_y_deg));
        }
        if t.rotate_x_deg.abs() > 1e-4 {
            inner = inner.mul(&Mat4::rotate_x(t.rotate_x_deg));
        }
    }
    if eff_rot.abs() > 1e-4 {
        inner = inner.mul(&Mat4::rotate_z(eff_rot));
    }
    if has_skew {
        inner = inner.mul(&Mat4::skew(t.skew_x_deg, t.skew_y_deg));
    }
    if (t.scale_x - 1.0).abs() > 1e-4 || (t.scale_y - 1.0).abs() > 1e-4 {
        inner = inner.mul(&Mat4::scale(t.scale_x, t.scale_y, 1.0));
    }
    if t.anchor_x.abs() > 1e-4 || t.anchor_y.abs() > 1e-4 || t.anchor_z.abs() > 1e-4 {
        inner = inner.mul(&Mat4::translate(-t.anchor_x, -t.anchor_y, -t.anchor_z));
    }

    let pre = Mat4::translate(tx + t.anchor_x, ty + t.anchor_y, 0.0);
    let post_z = Mat4::translate(0.0, 0.0, t.z + t.anchor_z);
    let rigid = pre.mul(&post_z).mul(&inner);
    let full = if t.perspective > 1e-2 {
        pre.mul(&Mat4::perspective(t.perspective))
            .mul(&post_z)
            .mul(&inner)
    } else {
        rigid
    };
    (has_3d, rigid, full)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_layer_matrix(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    fctx: FrameDrawCtx,
    state: &mut ThreadDrawState,
    model_proj: &Mat4,
    layer_has_3d: bool,
    slot_offset: (f32, f32),
    motion_path_sample: Option<(f32, f32, f32)>,
    layout_size: Option<(f32, f32)>,
) {
    let t = &layer.transform;
    if layer_has_3d {
        canvas.concat_44(&model_proj.to_m44());
    } else {
        let (mp_dx, mp_dy, mp_rot) = match motion_path_sample {
            Some((px, py, deg)) => (px - t.anchor_x, py - t.anchor_y, deg),
            None => (0.0, 0.0, 0.0),
        };
        let eff_rot = t.rotation_deg + mp_rot;
        canvas.translate((t.x + slot_offset.0 + mp_dx, t.y + slot_offset.1 + mp_dy));
        let has_skew = t.skew_x_deg.abs() > 1e-4 || t.skew_y_deg.abs() > 1e-4;
        let has_2d = eff_rot.abs() > 1e-4
            || (t.scale_x - 1.0).abs() > 1e-4
            || (t.scale_y - 1.0).abs() > 1e-4;
        if has_skew || has_2d {
            canvas.translate((t.anchor_x, t.anchor_y));
            if eff_rot.abs() > 1e-4 {
                canvas.rotate(eff_rot, None);
            }
            if has_skew {
                canvas.skew((t.skew_x_deg.to_radians().tan(), t.skew_y_deg.to_radians().tan()));
            }
            if (t.scale_x - 1.0).abs() > 1e-4 || (t.scale_y - 1.0).abs() > 1e-4 {
                canvas.scale((t.scale_x, t.scale_y));
            }
            canvas.translate((-t.anchor_x, -t.anchor_y));
        }
    }

    if let Some(cp) = &t.corner_pin {
        let src_pts = match &cp.src {
            Some(s) => [
                Point::new(s[0].x, s[0].y),
                Point::new(s[1].x, s[1].y),
                Point::new(s[2].x, s[2].y),
                Point::new(s[3].x, s[3].y),
            ],
            None => default_corner_pin_src(layer, fctx, state, layout_size),
        };
        let dst_pts = [
            Point::new(cp.dst[0].x, cp.dst[0].y),
            Point::new(cp.dst[1].x, cp.dst[1].y),
            Point::new(cp.dst[2].x, cp.dst[2].y),
            Point::new(cp.dst[3].x, cp.dst[3].y),
        ];
        if let Some(mat) = Matrix::from_poly_to_poly(&src_pts, &dst_pts) {
            canvas.concat(&mat);
        }
    }
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes `(cam_has_3d, cam_view_without_persp, cam_proj_with_persp)` for `scene.camera`.
/// Unifies 2D pan/zoom/roll with true pinhole multiplane parallax (`z != 0`), `look_at`, and `fov_deg`.
fn build_camera_matrices(cam: &EvaluatedCamera, scene_h: u32) -> (bool, Mat4, Mat4) {
    let persp_d = match cam.fov_deg {
        Some(fov) => {
            let half_h = (scene_h as f32).max(1.0) * 0.5;
            let rad = fov.clamp(5.0, 175.0).to_radians() * 0.5;
            (half_h / rad.tan().max(1e-4)).max(1.0)
        }
        None => cam.perspective,
    };

    if let Some(at) = cam.look_at {
        let d_cam = if persp_d > 1e-2 { persp_d } else { 1000.0 };
        let eye = [cam.pivot_x + cam.x, cam.pivot_y + cam.y, d_cam + cam.z];
        let back_raw = [eye[0] - at.x, eye[1] - at.y, eye[2] - at.z];
        let back = norm3(back_raw);
        let up_ref = if back[0].abs() < 1e-4 && back[2].abs() < 1e-4 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let right = norm3(cross3(up_ref, back));
        let down = norm3(cross3(back, right));

        let tx = -dot3(right, eye);
        let ty = -dot3(down, eye);
        let tz = -dot3(back, eye) + d_cam;
        let look_mat = Mat4([
            right[0], right[1], right[2], tx,
            down[0], down[1], down[2], ty,
            back[0], back[1], back[2], tz,
            0.0, 0.0, 0.0, 1.0,
        ]);

        let mut orient = Mat4::identity();
        if cam.rotate_y_deg.abs() > 1e-4 {
            orient = orient.mul(&Mat4::rotate_y(-cam.rotate_y_deg));
        }
        if cam.rotate_x_deg.abs() > 1e-4 {
            orient = orient.mul(&Mat4::rotate_x(-cam.rotate_x_deg));
        }
        if cam.rotation_deg.abs() > 1e-4 {
            orient = orient.mul(&Mat4::rotate_z(-cam.rotation_deg));
        }
        if (cam.zoom - 1.0).abs() > 1e-4 {
            orient = orient.mul(&Mat4::scale(cam.zoom, cam.zoom, 1.0));
        }
        let view_space = orient.mul(&look_mat);
        let view = Mat4::translate(cam.pivot_x, cam.pivot_y, 0.0).mul(&view_space);
        let proj = if persp_d > 1e-2 {
            Mat4::translate(cam.pivot_x, cam.pivot_y, 0.0)
                .mul(&Mat4::perspective(persp_d))
                .mul(&view_space)
        } else {
            view
        };
        return (true, view, proj);
    }

    let has_3d = cam.fov_deg.is_some()
        || persp_d > 1e-2
        || cam.rotate_x_deg.abs() > 1e-4
        || cam.rotate_y_deg.abs() > 1e-4
        || cam.z.abs() > 1e-4;
    let has_2d = cam.x.abs() > 1e-4
        || cam.y.abs() > 1e-4
        || cam.rotation_deg.abs() > 1e-4
        || (cam.zoom - 1.0).abs() > 1e-4;

    if !has_3d && !has_2d {
        return (false, Mat4::identity(), Mat4::identity());
    }

    let mut cam_space = Mat4::identity();
    if cam.z.abs() > 1e-4 {
        cam_space = cam_space.mul(&Mat4::translate(0.0, 0.0, -cam.z));
    }
    if cam.rotate_y_deg.abs() > 1e-4 {
        cam_space = cam_space.mul(&Mat4::rotate_y(-cam.rotate_y_deg));
    }
    if cam.rotate_x_deg.abs() > 1e-4 {
        cam_space = cam_space.mul(&Mat4::rotate_x(-cam.rotate_x_deg));
    }
    if cam.rotation_deg.abs() > 1e-4 {
        cam_space = cam_space.mul(&Mat4::rotate_z(-cam.rotation_deg));
    }
    if (cam.zoom - 1.0).abs() > 1e-4 {
        cam_space = cam_space.mul(&Mat4::scale(cam.zoom, cam.zoom, 1.0));
    }
    cam_space = cam_space.mul(&Mat4::translate(-cam.pivot_x - cam.x, -cam.pivot_y - cam.y, 0.0));

    let pre = Mat4::translate(cam.pivot_x, cam.pivot_y, 0.0);
    let view = pre.mul(&cam_space);
    let proj = if has_3d && persp_d > 1e-2 {
        pre.mul(&Mat4::perspective(persp_d)).mul(&cam_space)
    } else {
        view
    };
    (has_3d, view, proj)
}

fn draw_layers_ordered(
    canvas: &Canvas,
    layers: &[EvaluatedLayer],
    preserve_3d: bool,
    fctx: FrameDrawCtx,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    if !preserve_3d || layers.len() <= 1 {
        for layer in layers {
            draw_layer(
                canvas,
                layer,
                fctx,
                None,
                assets,
                state,
                video_frames,
                gpu_ctx.as_deref_mut(),
            );
        }
        return;
    }

    let mut order: Vec<(usize, i64)> = Vec::with_capacity(layers.len());
    for (idx, layer) in layers.iter().enumerate() {
        let mp_sample = layer
            .transform
            .motion_path
            .as_ref()
            .and_then(|mp| resolve_motion_path(mp, state));
        let (_, rigid, _) = build_layer_matrices_with_offset(&layer.transform, (0.0, 0.0), mp_sample);
        let bounds = fast_layer_sample_bounds(layer, None);
        let cx = (bounds.left + bounds.right) * 0.5;
        let cy = (bounds.top + bounds.bottom) * 0.5;
        let vm = fctx.cam_view.mul(&fctx.parent_rigid).mul(&rigid);
        let v = vm.mul_vec4(cx, cy, 0.0, 1.0);
        // Quantize to 1e-4 units so the sort key defines a strict total order (drift-sort safe).
        let z_key = if v[2].is_finite() {
            (v[2] as f64 * 1e4).round() as i64
        } else {
            i64::MIN
        };
        order.push((idx, z_key));
    }
    order.sort_by_key(|&(idx, z_key)| (z_key, idx));

    for (idx, _) in order {
        draw_layer(
            canvas,
            &layers[idx],
            fctx,
            None,
            assets,
            state,
            video_frames,
            gpu_ctx.as_deref_mut(),
        );
    }
}

pub fn draw_evaluated_frame(
    canvas: &Canvas,
    eval: &EvaluatedFrame,
    scale: f32,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    let (cam_has_3d, cam_view, cam_proj, cam_focus_z, cam_aperture, cam_max_dof_blur) =
        if let Some(cam) = &eval.camera {
            let (has_3d, view, proj) = build_camera_matrices(cam, eval.height);
            (
                has_3d,
                view,
                proj,
                cam.focus_z,
                cam.aperture,
                cam.max_dof_blur,
            )
        } else {
            (false, Mat4::identity(), Mat4::identity(), 0.0, 0.0, 32.0)
        };

    let light_25d = eval.light_25d.as_ref().map(|l| Light25dCtx {
        dir: norm3([l.direction.x, l.direction.y, l.direction.z]),
        ambient: l.ambient,
        diffuse: l.diffuse,
        specular: l.specular,
        shininess: l.shininess,
        color_rgb: [
            (l.color.r as f32) / 255.0,
            (l.color.g as f32) / 255.0,
            (l.color.b as f32) / 255.0,
        ],
    });

    let fctx = FrameDrawCtx {
        frame_time: eval.frame_time,
        fps: eval.fps,
        scene_w: eval.width,
        scene_h: eval.height,
        scale,
        cam_view,
        cam_proj,
        cam_has_3d,
        parent_rigid: Mat4::identity(),
        parent_proj: Mat4::identity(),
        cam_focus_z,
        cam_aperture,
        cam_max_dof_blur,
        light_25d,
    };
    canvas.save();
    canvas.reset_matrix();
    match eval.background {
        Some(bg) => canvas.clear(to_sk_color(bg)),
        None => canvas.clear(Color::TRANSPARENT),
    };
    canvas.scale((scale, scale));
    if eval.camera.is_some() {
        canvas.concat_44(&cam_proj.to_m44());
    }

    draw_layers_ordered(
        canvas,
        &eval.layers,
        eval.preserve_3d,
        fctx,
        assets,
        state,
        video_frames,
        gpu_ctx.as_deref_mut(),
    );

    canvas.restore();
}

#[allow(clippy::too_many_arguments)]
fn draw_layer(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    fctx: FrameDrawCtx,
    layout_slot: Option<(ComputedLayoutBox, Option<&SolvedLayoutTree>)>,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    // Solve any top-level Flexbox/Grid Layout subtree once so tight bounds, cache_key, and filters know exact dimensions.
    let owned_tree = if layout_slot.is_none() {
        if let EvaluatedLayerKind::Layout(container) = &layer.kind {
            Some(solve_layout_tree(
                layer,
                container,
                fctx.scene_w as f32,
                fctx.scene_h as f32,
                state,
                assets,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let active_tree: Option<&SolvedLayoutTree> = layout_slot
        .and_then(|(_, st)| st)
        .or(owned_tree.as_ref());
    let layout_size: Option<(f32, f32)> = layout_slot
        .map(|(b, _)| (b.width, b.height))
        .or_else(|| active_tree.map(|t| (t.root.width, t.root.height)));
    let slot_offset: (f32, f32) = layout_slot.map(|(b, _)| (b.x, b.y)).unwrap_or((0.0, 0.0));
    let motion_path_sample = layer
        .transform
        .motion_path
        .as_ref()
        .and_then(|mp| resolve_motion_path(mp, state));

    let (layer_has_3d, model_rigid, model_proj) =
        build_layer_matrices_with_offset(&layer.transform, slot_offset, motion_path_sample);
    let any_3d = fctx.cam_has_3d || layer_has_3d;
    let combined_rigid = fctx.cam_view.mul(&fctx.parent_rigid).mul(&model_rigid);
    let combined_proj = fctx.cam_proj.mul(&fctx.parent_proj).mul(&model_proj);

    let bounds = fast_layer_sample_bounds(layer, layout_size);
    let cx = (bounds.left + bounds.right) * 0.5;
    let cy = (bounds.top + bounds.bottom) * 0.5;

    if any_3d {
        // Near-plane homogeneous W guard prevents projective flip/explosion behind camera.
        let cw = combined_proj.mul_vec4(cx, cy, 0.0, 1.0)[3];
        if cw <= 0.01 {
            return;
        }
        let corners = [
            (bounds.left, bounds.top),
            (bounds.right, bounds.top),
            (bounds.right, bounds.bottom),
            (bounds.left, bounds.bottom),
        ];
        let mut any_visible_w = false;
        for (px, py) in corners {
            if combined_proj.mul_vec4(px, py, 0.0, 1.0)[3] > 0.005 {
                any_visible_w = true;
                break;
            }
        }
        if !any_visible_w {
            return;
        }

        if layer.transform.backface_culling {
            let p0 = combined_proj.mul_vec4(cx, cy, 0.0, 1.0);
            let pu = combined_proj.mul_vec4(cx + 1.0, cy, 0.0, 1.0);
            let pv = combined_proj.mul_vec4(cx, cy + 1.0, 0.0, 1.0);
            if p0[3] > 1e-4 && pu[3] > 1e-4 && pv[3] > 1e-4 {
                let x0 = p0[0] / p0[3];
                let y0 = p0[1] / p0[3];
                let ux = pu[0] / pu[3] - x0;
                let uy = pu[1] / pu[3] - y0;
                let vx = pv[0] / pv[3] - x0;
                let vy = pv[1] / pv[3] - y0;
                let det = ux * vy - uy * vx;
                if det <= 1e-6 {
                    return;
                }
            }
        }
    }

    // Per-layer Depth-of-Field blur from view-space Z distance to focal plane.
    let z_cam = combined_rigid.mul_vec4(cx, cy, 0.0, 1.0)[2];
    let dof_blur = if fctx.cam_aperture > 1e-5 {
        ((z_cam - fctx.cam_focus_z).abs() * fctx.cam_aperture).min(fctx.cam_max_dof_blur)
    } else {
        0.0
    };

    // Per-layer 2.5D Blinn-Phong lighting modulation when `scene.light_25d` is active.
    let light_filter = if layer.receive_light {
        fctx.light_25d.and_then(|light| {
            let p0 = combined_rigid.mul_vec4(cx, cy, 0.0, 1.0);
            let pu = combined_rigid.mul_vec4(cx + 1.0, cy, 0.0, 1.0);
            let pv = combined_rigid.mul_vec4(cx, cy + 1.0, 0.0, 1.0);
            let tx = norm3([pu[0] - p0[0], pu[1] - p0[1], pu[2] - p0[2]]);
            let ty = norm3([pv[0] - p0[0], pv[1] - p0[1], pv[2] - p0[2]]);
            let mut n = norm3(cross3(tx, ty));
            if n[2] < 0.0 && !layer.transform.backface_culling {
                n = [-n[0], -n[1], -n[2]];
            }
            let ndotl = dot3(n, light.dir).max(0.0);
            let h = norm3([light.dir[0], light.dir[1], light.dir[2] + 1.0]);
            let spec = dot3(n, h).max(0.0).powf(light.shininess) * light.specular;
            let mr = (light.ambient + light.diffuse * ndotl * light.color_rgb[0]).clamp(0.0, 3.0);
            let mg = (light.ambient + light.diffuse * ndotl * light.color_rgb[1]).clamp(0.0, 3.0);
            let mb = (light.ambient + light.diffuse * ndotl * light.color_rgb[2]).clamp(0.0, 3.0);
            let ar = spec * light.color_rgb[0];
            let ag = spec * light.color_rgb[1];
            let ab = spec * light.color_rgb[2];
            if (mr - 1.0).abs() <= 1e-3
                && (mg - 1.0).abs() <= 1e-3
                && (mb - 1.0).abs() <= 1e-3
                && ar.abs() <= 1e-3
                && ag.abs() <= 1e-3
                && ab.abs() <= 1e-3
            {
                None
            } else {
                let mut cm = ColorMatrix::default();
                cm.set_row_major(&[
                    mr, 0.0, 0.0, 0.0, ar,
                    0.0, mg, 0.0, 0.0, ag,
                    0.0, 0.0, mb, 0.0, ab,
                    0.0, 0.0, 0.0, 1.0, 0.0,
                ]);
                Some(color_filters::matrix(&cm, None))
            }
        })
    } else {
        None
    };

    let child_fctx = FrameDrawCtx {
        parent_rigid: fctx.parent_rigid.mul(&model_rigid),
        parent_proj: fctx.parent_proj.mul(&model_proj),
        ..fctx
    };

    canvas.save();
    apply_layer_matrix(
        canvas,
        layer,
        child_fctx,
        state,
        &model_proj,
        layer_has_3d,
        slot_offset,
        motion_path_sample,
        layout_size,
    );

    // Check cross-thread shared LRU cacheLayer first (baked in local space at tight bounds,
    // preserving both this layer's animated transform and any parent Group transform!).
    // Skip baking when `backdrop_blur` is active on this layer or any descendant since frosted
    // glass depends on live background pixels.
    if !layer_subtree_has_backdrop_blur(layer) {
        if let Some(cache_key) = &layer.cache_key {
        let scaled_key = format!("{cache_key}@{:.3}", fctx.scale);
        if state.cached_layers.peek(&scaled_key).is_none() {
            if let Some(entry) = assets.layer_cache.get(&scaled_key) {
                if let Some(sk_img) = entry.image.to_skia_image() {
                    let img = maybe_promote_to_gpu(sk_img, gpu_ctx.as_deref_mut());
                    state.cached_layers.put(scaled_key.clone(), (entry, img));
                }
            } else {
                // Compute tight local bounds so small cached cards/badges allocate tiny bitmaps
                // instead of full 31.6 MB 4K canvases. Bake camera-independent content cleanly;
                // dynamic DoF blur and 2.5D lighting are applied at draw time below.
                let bounds = compute_layer_local_bounds(layer, state, 0.0, layout_size).filter(|b| {
                    let bw = b.width();
                    let bh = b.height();
                    bw > 0.0
                        && bh > 0.0
                        && bw <= (fctx.scene_w as f32) * 2.0
                        && bh <= (fctx.scene_h as f32) * 2.0
                });
                let (origin_x, origin_y, pw, ph) = if let Some(b) = bounds {
                    let ox = b.left.floor();
                    let oy = b.top.floor();
                    let w = ((b.right.ceil() - ox) * fctx.scale).ceil().max(1.0) as u32;
                    let h = ((b.bottom.ceil() - oy) * fctx.scale).ceil().max(1.0) as u32;
                    (ox, oy, w, h)
                } else {
                    let w = ((fctx.scene_w as f32) * fctx.scale).round().max(1.0) as u32;
                    let h = ((fctx.scene_h as f32) * fctx.scale).round().max(1.0) as u32;
                    (0.0, 0.0, w, h)
                };

                let info = ImageInfo::new(
                    (pw as i32, ph as i32),
                    ColorType::RGBA8888,
                    AlphaType::Premul,
                    None,
                );
                if let Some(mut off) = surfaces::raster(&info, None, None) {
                    let off_canvas = off.canvas();
                    off_canvas.clear(Color::TRANSPARENT);
                    off_canvas.scale((fctx.scale, fctx.scale));
                    off_canvas.translate((-origin_x, -origin_y));
                    draw_layer_with_matte(
                        off_canvas,
                        layer,
                        child_fctx,
                        1.0,
                        BlendMode::SrcOver,
                        0.0,
                        None,
                        layout_size,
                        active_tree,
                        assets,
                        state,
                        video_frames,
                        None,
                    );
                    if let Some(pixmap) = off.peek_pixels() {
                        if let Some(bytes) = pixmap.bytes() {
                            let shared = Arc::new(SharedRgbaImage {
                                width: pw,
                                height: ph,
                                pixels: bytes.to_vec(),
                            });
                            let entry = Arc::new(CachedLayerEntry {
                                origin_x,
                                origin_y,
                                scale: fctx.scale,
                                image: shared,
                            });
                            if let Some(sk_img) = entry.image.to_skia_image() {
                                let img = maybe_promote_to_gpu(sk_img, gpu_ctx.as_deref_mut());
                                state
                                    .cached_layers
                                    .put(scaled_key.clone(), (Arc::clone(&entry), img));
                            }
                            assets.layer_cache.insert(scaled_key.clone(), entry);
                        }
                    }
                }
            }
        }
        if let Some((entry, sk_img)) = state.cached_layers.get(&scaled_key) {
            let mut p = Paint::default();
            p.set_anti_alias(true);
            p.set_blend_mode(to_sk_blend(layer.blend_mode));
            p.set_alpha_f(layer.transform.opacity.clamp(0.0, 1.0));
            let mut dyn_filter = None;
            if let Some(lf) = light_filter {
                dyn_filter = image_filters::color_filter(lf, dyn_filter, None);
            }
            if dof_blur > 0.01 {
                // Compensate for `canvas.scale(1/entry.scale)` so DoF blur matches logical pixel radius.
                let s = dof_blur * entry.scale;
                dyn_filter = image_filters::blur((s, s), None, dyn_filter, None);
            }
            if let Some(df) = dyn_filter {
                p.set_image_filter(df);
            }
            let sampling = SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear);
            canvas.save();
            canvas.translate((entry.origin_x, entry.origin_y));
            canvas.scale((1.0 / entry.scale, 1.0 / entry.scale));
            canvas.draw_image_with_sampling_options(sk_img, (0.0, 0.0), sampling, Some(&p));
            canvas.restore();
            canvas.restore();
            return;
        }
        }
    }

    draw_layer_with_matte(
        canvas,
        layer,
        child_fctx,
        layer.transform.opacity,
        layer.blend_mode,
        dof_blur,
        light_filter,
        layout_size,
        active_tree,
        assets,
        state,
        video_frames,
        gpu_ctx,
    );
    canvas.restore();
}

#[inline]
fn blend_preserves_transparent_src(mode: BlendMode) -> bool {
    !matches!(
        mode,
        BlendMode::Clear
            | BlendMode::Src
            | BlendMode::SrcIn
            | BlendMode::DstIn
            | BlendMode::SrcOut
            | BlendMode::DstATop
            | BlendMode::Modulate
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_layer_with_matte(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    fctx: FrameDrawCtx,
    effective_opacity: f32,
    effective_blend: BlendMode,
    dof_blur: f32,
    light_filter: Option<ColorFilter>,
    layout_size: Option<(f32, f32)>,
    solved_tree: Option<&SolvedLayoutTree>,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    let Some(matte) = &layer.matte else {
        draw_layer_local_content(
            canvas,
            layer,
            fctx,
            effective_opacity,
            effective_blend,
            dof_blur,
            light_filter,
            layout_size,
            solved_tree,
            assets,
            state,
            video_frames,
            gpu_ctx,
        );
        return;
    };

    // Bound both matte isolation layers tightly to the host layer's local bounds whenever the
    // outer blend mode leaves transparent source pixels as a no-op (avoids allocating 2x full-4K
    // 31.6 MB offscreen surfaces for small matted cards/badges!).
    let matte_bounds = if blend_preserves_transparent_src(effective_blend) {
        compute_layer_local_bounds(layer, state, dof_blur, layout_size)
    } else {
        None
    };

    // Isolate host layer so DstIn / DstOut matte compositing only affects this layer,
    // while carrying the host layer's opacity & blend mode when restoring back onto the scene.
    let mut outer_paint = Paint::default();
    outer_paint.set_alpha_f(effective_opacity.clamp(0.0, 1.0));
    outer_paint.set_blend_mode(to_sk_blend(effective_blend));
    let outer_rec = match &matte_bounds {
        Some(b) => SaveLayerRec::default().bounds(b).paint(&outer_paint),
        None => SaveLayerRec::default().paint(&outer_paint),
    };
    canvas.save_layer(&outer_rec);

    draw_layer_local_content(
        canvas,
        layer,
        fctx,
        1.0,
        BlendMode::SrcOver,
        dof_blur,
        light_filter,
        layout_size,
        solved_tree,
        assets,
        state,
        video_frames,
        gpu_ctx.as_deref_mut(),
    );

    let mut matte_paint = Paint::default();
    match matte.mode {
        MatteMode::Alpha => {
            matte_paint.set_blend_mode(SkBlendMode::DstIn);
        }
        MatteMode::AlphaInverted => {
            matte_paint.set_blend_mode(SkBlendMode::DstOut);
        }
        MatteMode::Luma => {
            matte_paint.set_blend_mode(SkBlendMode::DstIn);
            matte_paint.set_color_filter(ColorFilter::luma());
        }
        MatteMode::LumaInverted => {
            matte_paint.set_blend_mode(SkBlendMode::DstOut);
            matte_paint.set_color_filter(ColorFilter::luma());
        }
    }
    let matte_rec = match &matte_bounds {
        Some(b) => SaveLayerRec::default().bounds(b).paint(&matte_paint),
        None => SaveLayerRec::default().paint(&matte_paint),
    };
    canvas.save_layer(&matte_rec);
    if let Some(ml) = &matte.layer {
        draw_layer(canvas, ml, fctx, None, assets, state, video_frames, gpu_ctx);
    }
    canvas.restore(); // composites matte into host layer
    canvas.restore(); // composites matted host layer into scene
}

pub(crate) fn compute_layer_local_bounds(
    layer: &EvaluatedLayer,
    state: &mut ThreadDrawState,
    extra_blur: f32,
    layout_size: Option<(f32, f32)>,
) -> Option<Rect> {
    let stroke_pad = |s: &Option<EvaluatedStroke>| s.as_ref().map_or(0.0, |st| st.width * 0.5 + 2.0);
    let mut base = match &layer.kind {
        EvaluatedLayerKind::Rect { width, height, stroke, .. } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            let p = stroke_pad(stroke);
            Rect::from_ltrb(-p, -p, w + p, h + p)
        }
        EvaluatedLayerKind::Layout(c) => {
            let (w, h) = layout_size?;
            let p = stroke_pad(&c.stroke);
            Rect::from_ltrb(-p, -p, w + p, h + p)
        }
        EvaluatedLayerKind::Circle { radius, stroke, .. } => {
            let p = stroke_pad(stroke);
            if let Some((w, h)) = layout_size {
                Rect::from_ltrb(-p, -p, w + p, h + p)
            } else {
                let r = *radius + p;
                Rect::from_ltrb(-r, -r, r, r)
            }
        }
        EvaluatedLayerKind::Image { width, height, .. }
        | EvaluatedLayerKind::ImageSequence { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. }
        | EvaluatedLayerKind::Lottie { width, height, .. } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            Rect::from_wh(w, h)
        }
        EvaluatedLayerKind::MeshWarp { mesh, .. } => {
            let pts: &[Point2] = match mesh {
                EvaluatedMeshWarpMode::CoonsPatch { cubics, .. } => cubics.as_slice(),
                EvaluatedMeshWarpMode::Grid { points, .. } => points.as_slice(),
            };
            if pts.is_empty() {
                return None;
            }
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for pt in pts {
                min_x = min_x.min(pt.x);
                min_y = min_y.min(pt.y);
                max_x = max_x.max(pt.x);
                max_y = max_y.max(pt.y);
            }
            Rect::from_ltrb(min_x, min_y, max_x, max_y)
        }
        EvaluatedLayerKind::Polygon { points, stroke, .. } => {
            if points.is_empty() {
                return None;
            }
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for pt in points {
                min_x = min_x.min(pt.x);
                min_y = min_y.min(pt.y);
                max_x = max_x.max(pt.x);
                max_y = max_y.max(pt.y);
            }
            let p = stroke_pad(stroke);
            Rect::from_ltrb(min_x - p, min_y - p, max_x + p, max_y + p)
        }
        EvaluatedLayerKind::Path { d, stroke, .. } => {
            let path = state.get_or_parse_svg_path(d)?;
            let b = path.compute_tight_bounds();
            let p = stroke_pad(stroke);
            Rect::from_ltrb(b.left - p, b.top - p, b.right + p, b.bottom + p)
        }
        EvaluatedLayerKind::Text {
            text,
            runs,
            max_width,
            line_height,
            font_family,
            font_size,
            font_weight,
            italic,
            color,
            background_color,
            decoration,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
            ellipsis,
        } => {
            let eff_mw = effective_text_max_width(layout_size, *max_width);
            if eff_mw.is_none() && *align != TextAlign::Left {
                return None;
            }
            let cached = get_or_build_paragraph(
                state,
                &ParagraphParams {
                    text,
                    runs,
                    max_width: eff_mw,
                    line_height: *line_height,
                    font_family,
                    font_size: *font_size,
                    font_weight: *font_weight,
                    italic: *italic,
                    color: *color,
                    background_color: *background_color,
                    decoration: *decoration,
                    align: *align,
                    letter_spacing: *letter_spacing,
                    stroke: stroke.as_ref(),
                    shadow: shadow.as_ref(),
                    max_lines: *max_lines,
                    ellipsis: ellipsis.as_deref(),
                },
            );
            let w = eff_mw
                .unwrap_or_else(|| cached.fill.max_intrinsic_width())
                .max(cached.fill.longest_line())
                .ceil()
                + 4.0;
            let h = cached.fill.height().ceil() + 4.0;
            let mut p = stroke_pad(stroke);
            if let Some(sh) = shadow {
                p = p.max(sh.blur * 3.5 + sh.offset_x.abs().max(sh.offset_y.abs()) + 4.0);
            }
            Rect::from_ltrb(-p, -p, w + p, h + p)
        }
        EvaluatedLayerKind::Group { .. } => return None,
    };

    // Expand generously for blur, DoF, outline, SkSL displacement, and drop shadow so halos never clip
    let total_blur = layer.blur_sigma.hypot(extra_blur);
    let mut extra_pad = if total_blur > 0.01 {
        total_blur * 3.5 + 4.0
    } else {
        0.0
    };
    if let Some(ol) = &layer.outline {
        extra_pad += ol.width + ol.blur * 3.5 + 4.0;
    }
    if let Some(sh) = &layer.shader {
        if sh.sample_radius > 0.0 {
            extra_pad += sh.sample_radius + 4.0;
        }
    }
    let mut left = base.left - extra_pad;
    let mut top = base.top - extra_pad;
    let mut right = base.right + extra_pad;
    let mut bottom = base.bottom + extra_pad;
    if let Some(sh) = &layer.shadow {
        let sh_pad = sh.blur * 3.5 + 4.0;
        left = left.min(base.left + sh.offset_x - sh_pad - extra_pad);
        top = top.min(base.top + sh.offset_y - sh_pad - extra_pad);
        right = right.max(base.right + sh.offset_x + sh_pad + extra_pad);
        bottom = bottom.max(base.bottom + sh.offset_y + sh_pad + extra_pad);
    }
    base = Rect::from_ltrb(left, top, right, bottom);
    Some(base)
}

fn layer_subtree_has_backdrop_blur(layer: &EvaluatedLayer) -> bool {
    if layer.backdrop_blur > 0.01 {
        return true;
    }
    match &layer.kind {
        EvaluatedLayerKind::Group { children, .. } => {
            children.iter().any(layer_subtree_has_backdrop_blur)
        }
        EvaluatedLayerKind::Layout(c) => c.children.iter().any(layer_subtree_has_backdrop_blur),
        _ => false,
    }
}

/// Applies CSS `backdrop-filter: blur(sigma)` glassmorphism directly onto the live canvas
/// clipped to the layer's exact shape (including per-corner `RRect` radii), BEFORE opening
/// any offscreen `save_layer` for the layer's own foreground fill/border/children.
fn draw_backdrop_blur(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    effective_opacity: f32,
    effective_blend: BlendMode,
    layout_size: Option<(f32, f32)>,
    solved_tree: Option<&SolvedLayoutTree>,
    state: &mut ThreadDrawState,
) {
    let sigma = layer.backdrop_blur;
    if sigma <= 0.01 {
        return;
    }
    let Some(blur) = image_filters::blur((sigma, sigma), TileMode::Clamp, None, None) else {
        return;
    };

    canvas.save();
    let clip_bounds: Option<Rect> = match &layer.kind {
        EvaluatedLayerKind::Rect {
            width,
            height,
            radius,
            corner_radii,
            ..
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            if w <= 0.0 || h <= 0.0 {
                canvas.restore();
                return;
            }
            let rect = Rect::from_wh(w, h);
            if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                canvas.clip_rrect(rr, ClipOp::Intersect, true);
            } else {
                canvas.clip_rect(rect, ClipOp::Intersect, true);
            }
            Some(rect)
        }
        EvaluatedLayerKind::Layout(c) => {
            let Some(tree) = solved_tree else {
                canvas.restore();
                return;
            };
            let (w, h) = (tree.root.width, tree.root.height);
            if w <= 0.0 || h <= 0.0 {
                canvas.restore();
                return;
            }
            let rect = Rect::from_wh(w, h);
            if let Some(rr) = make_rrect(rect, c.radius, c.corner_radii) {
                canvas.clip_rrect(rr, ClipOp::Intersect, true);
            } else {
                canvas.clip_rect(rect, ClipOp::Intersect, true);
            }
            Some(rect)
        }
        EvaluatedLayerKind::Circle { radius, .. } => {
            let (cx, cy, r) = if let Some((lw, lh)) = layout_size {
                let eff_r = if *radius > 0.0 { *radius } else { lw.min(lh) * 0.5 };
                (lw * 0.5, lh * 0.5, eff_r)
            } else {
                (0.0, 0.0, *radius)
            };
            if r <= 0.0 {
                canvas.restore();
                return;
            }
            let path = Path::circle((cx, cy), r, None);
            canvas.clip_path(&path, ClipOp::Intersect, true);
            Some(Rect::from_ltrb(cx - r, cy - r, cx + r, cy + r))
        }
        EvaluatedLayerKind::Polygon { points, closed, .. } => {
            if points.len() < 3 {
                canvas.restore();
                return;
            }
            let sk_pts: Vec<Point> = points.iter().map(|p| Point::new(p.x, p.y)).collect();
            let path = Path::polygon(&sk_pts, *closed, None, None);
            let b = path.compute_tight_bounds();
            canvas.clip_path(&path, ClipOp::Intersect, true);
            Some(b)
        }
        EvaluatedLayerKind::Path { d, .. } => {
            let Some(path) = state.get_or_parse_svg_path(d) else {
                canvas.restore();
                return;
            };
            let b = path.compute_tight_bounds();
            canvas.clip_path(&path, ClipOp::Intersect, true);
            Some(b)
        }
        EvaluatedLayerKind::Image {
            width,
            height,
            radius,
            corner_radii,
            ..
        }
        | EvaluatedLayerKind::ImageSequence {
            width,
            height,
            radius,
            corner_radii,
            ..
        }
        | EvaluatedLayerKind::Video {
            width,
            height,
            radius,
            corner_radii,
            ..
        }
        | EvaluatedLayerKind::Lottie {
            width,
            height,
            radius,
            corner_radii,
            ..
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            if w <= 0.0 || h <= 0.0 {
                canvas.restore();
                return;
            }
            let rect = Rect::from_wh(w, h);
            if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                canvas.clip_rrect(rr, ClipOp::Intersect, true);
            } else {
                canvas.clip_rect(rect, ClipOp::Intersect, true);
            }
            Some(rect)
        }
        _ => compute_layer_local_bounds(layer, state, 0.0, layout_size),
    };

    let mut bd_paint = Paint::default();
    bd_paint.set_alpha_f(effective_opacity.clamp(0.0, 1.0));
    bd_paint.set_blend_mode(to_sk_blend(effective_blend));
    let rec = match &clip_bounds {
        Some(b) => SaveLayerRec::default()
            .bounds(b)
            .paint(&bd_paint)
            .backdrop(&blur)
            .backdrop_tile_mode(TileMode::Clamp),
        None => SaveLayerRec::default()
            .paint(&bd_paint)
            .backdrop(&blur)
            .backdrop_tile_mode(TileMode::Clamp),
    };
    canvas.save_layer(&rec);
    canvas.restore();
    canvas.restore();
}

#[allow(clippy::too_many_arguments)]
fn draw_layer_local_content(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    fctx: FrameDrawCtx,
    effective_opacity: f32,
    effective_blend: BlendMode,
    dof_blur: f32,
    light_filter: Option<ColorFilter>,
    layout_size: Option<(f32, f32)>,
    solved_tree: Option<&SolvedLayoutTree>,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    // Animated & invertible clip mask (ClipOp::Intersect or ClipOp::Difference)
    if let Some(clip) = &layer.clip {
        match clip {
            EvaluatedClip::Rect {
                x,
                y,
                width,
                height,
                radius,
                corner_radii,
                invert,
            } => {
                let op = if *invert {
                    ClipOp::Difference
                } else {
                    ClipOp::Intersect
                };
                if *width <= 0.0 || *height <= 0.0 {
                    if !*invert {
                        canvas.clip_rect(Rect::from_wh(0.0, 0.0), ClipOp::Intersect, false);
                    }
                } else {
                    let rect = Rect::from_xywh(*x, *y, *width, *height);
                    if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                        canvas.clip_rrect(rr, op, true);
                    } else {
                        canvas.clip_rect(rect, op, true);
                    }
                }
            }
            EvaluatedClip::Circle {
                cx,
                cy,
                radius,
                invert,
            } => {
                let op = if *invert {
                    ClipOp::Difference
                } else {
                    ClipOp::Intersect
                };
                if *radius <= 0.0 {
                    if !*invert {
                        canvas.clip_rect(Rect::from_wh(0.0, 0.0), ClipOp::Intersect, false);
                    }
                } else {
                    let path = Path::circle((*cx, *cy), *radius, None);
                    canvas.clip_path(&path, op, true);
                }
            }
            EvaluatedClip::SvgPath { d, invert } => {
                let op = if *invert {
                    ClipOp::Difference
                } else {
                    ClipOp::Intersect
                };
                if let Some(path) = state.get_or_parse_svg_path(d) {
                    canvas.clip_path(&path, op, true);
                }
            }
        }
    }

    if layer.backdrop_blur > 0.01 {
        draw_backdrop_blur(
            canvas,
            layer,
            effective_opacity,
            effective_blend,
            layout_size,
            solved_tree,
            state,
        );
    }

    let total_blur = layer.blur_sigma.hypot(dof_blur);
    let has_advanced_filter = layer.color_adjust.is_some()
        || layer.outline.is_some()
        || layer.shader.is_some()
        || light_filter.is_some();

    // Fast path for simple Rect/Circle drop shadows using Skia's built-in MaskFilter::blur
    // (disabled when color_adjust / outline / SkSL shader filters / light_25d / DoF / backdrop_blur are active).
    let fast_shape_shadow = layer.shadow.is_some()
        && layer.backdrop_blur <= 0.01
        && !has_advanced_filter
        && total_blur <= 0.01
        && effective_opacity >= 0.999
        && effective_blend == BlendMode::SrcOver
        && matches!(
            layer.kind,
            EvaluatedLayerKind::Rect { fill: Some(_), .. }
                | EvaluatedLayerKind::Circle { fill: Some(_), .. }
        );

    let needs_save_layer = effective_opacity < 0.999
        || effective_blend != BlendMode::SrcOver
        || total_blur > 0.01
        || has_advanced_filter
        || (layer.shadow.is_some() && !fast_shape_shadow);

    if fast_shape_shadow {
        if let Some(sh) = &layer.shadow {
            let mut sp = Paint::default();
            sp.set_anti_alias(true);
            sp.set_color(to_sk_color(sh.color));
            if sh.blur > 0.01 {
                if let Some(mf) = MaskFilter::blur(BlurStyle::Normal, sh.blur, true) {
                    sp.set_mask_filter(mf);
                }
            }
            match &layer.kind {
                EvaluatedLayerKind::Rect {
                    width,
                    height,
                    radius,
                    corner_radii,
                    ..
                } => {
                    let (w, h) = layout_size.unwrap_or((*width, *height));
                    let rect = Rect::from_xywh(sh.offset_x, sh.offset_y, w, h);
                    if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                        canvas.draw_rrect(rr, &sp);
                    } else {
                        canvas.draw_rect(rect, &sp);
                    }
                }
                EvaluatedLayerKind::Circle { radius, .. } => {
                    if let Some((lw, lh)) = layout_size {
                        let r = if *radius > 0.0 { *radius } else { lw.min(lh) * 0.5 };
                        canvas.draw_circle((lw * 0.5 + sh.offset_x, lh * 0.5 + sh.offset_y), r, &sp);
                    } else {
                        canvas.draw_circle((sh.offset_x, sh.offset_y), *radius, &sp);
                    }
                }
                _ => {}
            }
        }
    }

    // Compute tight local bounds lazily: only when save_layer, SkSL fill/shader, or MeshWarp
    // actually needs bounds (avoids double ParagraphCacheKey allocation + SVG bounds on every plain layer!).
    let needs_bounds_for_fill = matches!(
        &layer.kind,
        EvaluatedLayerKind::Polygon {
            fill: Some(EvaluatedFill::Sksl(_)),
            ..
        } | EvaluatedLayerKind::Polygon {
            stroke: Some(EvaluatedStroke {
                fill: Some(EvaluatedFill::Sksl(_)),
                ..
            }),
            ..
        } | EvaluatedLayerKind::Path {
            fill: Some(EvaluatedFill::Sksl(_)),
            ..
        } | EvaluatedLayerKind::Path {
            stroke: Some(EvaluatedStroke {
                fill: Some(EvaluatedFill::Sksl(_)),
                ..
            }),
            ..
        } | EvaluatedLayerKind::MeshWarp { .. }
    );
    let tight_bounds = if needs_save_layer || needs_bounds_for_fill {
        compute_layer_local_bounds(layer, state, dof_blur, layout_size)
    } else {
        None
    };
    let (res_w, res_h) = match &tight_bounds {
        Some(b) if b.width() > 0.0 && b.height() > 0.0 => (b.width(), b.height()),
        _ => (fctx.scene_w as f32, fctx.scene_h as f32),
    };

    if needs_save_layer {
        let mut layer_paint = Paint::default();
        layer_paint.set_alpha_f(effective_opacity.clamp(0.0, 1.0));
        layer_paint.set_blend_mode(to_sk_blend(effective_blend));

        // Composable Skia ImageFilter graph: ColorAdjust -> Light2.5D -> Blur/DoF -> Dilate Outline -> SkSL Shader -> DropShadow
        let mut img_filter = None;
        if let Some(ca) = &layer.color_adjust {
            let cf = build_color_adjust_filter(ca);
            img_filter = image_filters::color_filter(cf, img_filter, None);
        }
        if let Some(lf) = light_filter {
            img_filter = image_filters::color_filter(lf, img_filter, None);
        }
        if total_blur > 0.01 {
            img_filter = image_filters::blur((total_blur, total_blur), None, img_filter, None);
        }
        if let Some(ol) = &layer.outline {
            let mut dilated = image_filters::dilate((ol.width, ol.width), img_filter.clone(), None);
            if ol.blur > 0.01 {
                dilated = image_filters::blur((ol.blur, ol.blur), None, dilated, None);
            }
            if let Some(tint_cf) = color_filters::blend(to_sk_color(ol.color), SkBlendMode::SrcIn) {
                let colored = image_filters::color_filter(tint_cf, dilated, None);
                img_filter = image_filters::merge([colored, img_filter], None);
            }
        }
        if let Some(sksl) = &layer.shader {
            if let Some(builder) = build_sksl_shader_builder(sksl, fctx, res_w, res_h, state) {
                if let Some(rf) = image_filters::runtime_shader_with_options(
                    &builder,
                    sksl.sample_radius,
                    &sksl.child_name,
                    img_filter.clone(),
                    false,
                ) {
                    img_filter = Some(rf);
                }
            }
        }
        if let Some(sh) = &layer.shadow {
            img_filter = image_filters::drop_shadow(
                (sh.offset_x, sh.offset_y),
                (sh.blur, sh.blur),
                to_sk_color(sh.color),
                None,
                img_filter,
                None,
            );
        }
        if let Some(f) = img_filter {
            layer_paint.set_image_filter(f);
        }
        let rec = match &tight_bounds {
            Some(b) => SaveLayerRec::default().bounds(b).paint(&layer_paint),
            None => SaveLayerRec::default().paint(&layer_paint),
        };
        canvas.save_layer(&rec);
    }

    match &layer.kind {
        EvaluatedLayerKind::Group {
            children,
            preserve_3d,
        } => {
            draw_layers_ordered(
                canvas,
                children,
                *preserve_3d,
                fctx,
                assets,
                state,
                video_frames,
                gpu_ctx.as_deref_mut(),
            );
        }
        EvaluatedLayerKind::Rect {
            width,
            height,
            radius,
            corner_radii,
            fill,
            stroke,
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            let rect = Rect::from_wh(w, h);
            if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                if let Some(f) = fill {
                    let p = make_fill_paint(f, fctx, w, h, state);
                    canvas.draw_rrect(rr, &p);
                }
                if let Some(s) = stroke
                    .as_ref()
                    .and_then(|st| make_stroke_paint_ctx(st, fctx, w, h, state))
                {
                    canvas.draw_rrect(rr, &s);
                }
            } else {
                if let Some(f) = fill {
                    let p = make_fill_paint(f, fctx, w, h, state);
                    canvas.draw_rect(rect, &p);
                }
                if let Some(s) = stroke
                    .as_ref()
                    .and_then(|st| make_stroke_paint_ctx(st, fctx, w, h, state))
                {
                    canvas.draw_rect(rect, &s);
                }
            }
        }
        EvaluatedLayerKind::Circle {
            radius,
            fill,
            stroke,
        } => {
            let (cx, cy, r) = if let Some((lw, lh)) = layout_size {
                let eff_r = if *radius > 0.0 { *radius } else { lw.min(lh) * 0.5 };
                (lw * 0.5, lh * 0.5, eff_r)
            } else {
                (0.0, 0.0, *radius)
            };
            let d = (r * 2.0).max(1.0);
            if let Some(f) = fill {
                let p = make_fill_paint(f, fctx, d, d, state);
                canvas.draw_circle((cx, cy), r, &p);
            }
            if let Some(s) = stroke
                .as_ref()
                .and_then(|st| make_stroke_paint_ctx(st, fctx, d, d, state))
            {
                canvas.draw_circle((cx, cy), r, &s);
            }
        }
        EvaluatedLayerKind::Polygon {
            points,
            closed,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
        } => {
            if points.len() >= 2 {
                let sk_pts: Vec<Point> = points.iter().map(|p| Point::new(p.x, p.y)).collect();
                let raw_path = Path::polygon(&sk_pts, *closed, None, None);
                let path = trim_skia_path(&raw_path, *trim_start, *trim_end, *trim_offset);
                if let Some(f) = fill {
                    let p = make_fill_paint(f, fctx, res_w, res_h, state);
                    canvas.draw_path(&path, &p);
                }
                if let Some(s) = stroke
                    .as_ref()
                    .and_then(|st| make_stroke_paint_ctx(st, fctx, res_w, res_h, state))
                {
                    canvas.draw_path(&path, &s);
                }
            }
        }
        EvaluatedLayerKind::Path {
            d,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
        } => {
            if let Some(raw_path) = state.get_or_parse_svg_path(d) {
                let path = trim_skia_path(&raw_path, *trim_start, *trim_end, *trim_offset);
                if let Some(f) = fill {
                    let p = make_fill_paint(f, fctx, res_w, res_h, state);
                    canvas.draw_path(&path, &p);
                }
                if let Some(s) = stroke
                    .as_ref()
                    .and_then(|st| make_stroke_paint_ctx(st, fctx, res_w, res_h, state))
                {
                    canvas.draw_path(&path, &s);
                }
            }
        }
        EvaluatedLayerKind::Text {
            text,
            runs,
            max_width,
            line_height,
            font_family,
            font_size,
            font_weight,
            italic,
            color,
            background_color,
            decoration,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
            ellipsis,
        } => {
            let eff_mw = effective_text_max_width(layout_size, *max_width);
            let has_shader_stroke = stroke.as_ref().is_some_and(|s| s.fill.is_some())
                || runs.iter().any(|r| r.stroke.as_ref().is_some_and(|s| s.fill.is_some()));
            let params = ParagraphParams {
                text,
                runs,
                max_width: eff_mw,
                line_height: *line_height,
                font_family,
                font_size: *font_size,
                font_weight: *font_weight,
                italic: *italic,
                color: *color,
                background_color: *background_color,
                decoration: *decoration,
                align: *align,
                letter_spacing: *letter_spacing,
                stroke: stroke.as_ref(),
                shadow: shadow.as_ref(),
                max_lines: *max_lines,
                ellipsis: ellipsis.as_deref(),
            };
            if has_shader_stroke {
                let stroke_para = build_shader_stroke_paragraph(state, &params, fctx, res_w, res_h);
                stroke_para.paint(canvas, (0.0, 0.0));
                let fill_para = build_paragraph_pass(&state.font_collection, &params, false, false);
                fill_para.paint(canvas, (0.0, 0.0));
            } else {
                let cached = get_or_build_paragraph(state, &params);
                if let Some(stroke_para) = &cached.stroke {
                    stroke_para.paint(canvas, (0.0, 0.0));
                }
                cached.fill.paint(canvas, (0.0, 0.0));
            }
        }
        EvaluatedLayerKind::Image {
            asset_id,
            width,
            height,
            fit,
            radius,
            corner_radii,
            src_rect,
            sprite_sheet,
            source_time_sec,
            overflow,
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            canvas.save();
            let rect = Rect::from_wh(w, h);
            if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                canvas.clip_rrect(rr, ClipOp::Intersect, true);
            } else {
                canvas.clip_rect(rect, ClipOp::Intersect, true);
            }
            match assets.images.get(asset_id) {
                Some(StoredImageAsset::Animated(anim)) => {
                    if let Some(frame_idx) = anim.frame_index_at(*source_time_sec, *overflow) {
                        if let Some(img) = state.get_or_load_animated_image(
                            asset_id,
                            frame_idx,
                            anim,
                            gpu_ctx.as_deref_mut(),
                        ) {
                            let crop = resolve_image_src_rect(
                                &img,
                                src_rect.as_ref(),
                                sprite_sheet.as_ref(),
                            );
                            draw_fitted_image(canvas, &img, w, h, *fit, crop);
                        }
                    }
                }
                Some(StoredImageAsset::Raster(_)) => {
                    if let Some(img) = state.raster_images.get(asset_id) {
                        let crop =
                            resolve_image_src_rect(img, src_rect.as_ref(), sprite_sheet.as_ref());
                        draw_fitted_image(canvas, img, w, h, *fit, crop);
                    }
                }
                Some(StoredImageAsset::Svg(_)) => {
                    if let Some(dom) = state.get_svg_dom(asset_id, assets) {
                        dom.set_container_size(Size::new(w, h));
                        dom.render(canvas);
                    }
                }
                None => {}
            }
            canvas.restore();
        }
        EvaluatedLayerKind::ImageSequence {
            asset_id,
            width,
            height,
            fit,
            radius,
            corner_radii,
            frame_index,
            src_rect,
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            if let Some(idx) = *frame_index {
                if let Some(img) = state.get_or_load_sequence_image(
                    asset_id,
                    idx,
                    assets,
                    gpu_ctx.as_deref_mut(),
                ) {
                    canvas.save();
                    let rect = Rect::from_wh(w, h);
                    if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                        canvas.clip_rrect(rr, ClipOp::Intersect, true);
                    } else {
                        canvas.clip_rect(rect, ClipOp::Intersect, true);
                    }
                    let crop = resolve_image_src_rect(&img, src_rect.as_ref(), None);
                    draw_fitted_image(canvas, &img, w, h, *fit, crop);
                    canvas.restore();
                }
            }
        }
        EvaluatedLayerKind::Video {
            asset_id,
            width,
            height,
            fit,
            radius,
            corner_radii,
            source_time_sec,
            overflow,
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            let key = VideoFrameKey::new(asset_id.clone(), *source_time_sec, *overflow);
            if let Some(vf) = video_frames.get(&key) {
                let info = ImageInfo::new(
                    (vf.width as i32, vf.height as i32),
                    ColorType::RGBA8888,
                    AlphaType::Premul,
                    None,
                );
                let data = Data::new_with_owner(ArcBytes(Arc::clone(&vf.rgba)));
                if let Some(img) = skia_safe::images::raster_from_data(&info, data, (vf.width as usize) * 4) {
                    canvas.save();
                    let rect = Rect::from_wh(w, h);
                    if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                        canvas.clip_rrect(rr, ClipOp::Intersect, true);
                    } else {
                        canvas.clip_rect(rect, ClipOp::Intersect, true);
                    }
                    draw_fitted_image(canvas, &img, w, h, *fit, None);
                    canvas.restore();
                }
            }
        }
        EvaluatedLayerKind::MeshWarp {
            asset_id,
            src_rect,
            fill,
            color_blend_mode,
            mesh,
        } => {
            draw_mesh_warp(
                canvas,
                asset_id.as_deref(),
                src_rect.as_ref(),
                fill.as_ref(),
                *color_blend_mode,
                mesh,
                fctx,
                res_w,
                res_h,
                state,
            );
        }
        EvaluatedLayerKind::Lottie {
            asset_id,
            width,
            height,
            fit,
            radius,
            corner_radii,
            source_time_sec,
            explicit_frame,
            overflow,
        } => {
            let (w, h) = layout_size.unwrap_or((*width, *height));
            if w > 0.0 && h > 0.0 {
                if let Some(inst) = state.get_lottie(asset_id, assets) {
                    if let Some(lottie_frame) =
                        inst.resolve_frame(*source_time_sec, *explicit_frame, *overflow)
                    {
                        let (tw, th) = match fit {
                            FitMode::Fill => (
                                (w * fctx.scale).ceil().clamp(1.0, 4096.0) as u32,
                                (h * fctx.scale).ceil().clamp(1.0, 4096.0) as u32,
                            ),
                            FitMode::Contain => {
                                let s = (w / inst.nat_w).min(h / inst.nat_h) * fctx.scale;
                                (
                                    (inst.nat_w * s).ceil().clamp(1.0, 4096.0) as u32,
                                    (inst.nat_h * s).ceil().clamp(1.0, 4096.0) as u32,
                                )
                            }
                            FitMode::Cover => {
                                let s = (w / inst.nat_w).max(h / inst.nat_h) * fctx.scale;
                                (
                                    (inst.nat_w * s).ceil().clamp(1.0, 4096.0) as u32,
                                    (inst.nat_h * s).ceil().clamp(1.0, 4096.0) as u32,
                                )
                            }
                        };
                        if let Some(img) =
                            inst.render_to_image_gpu(tw, th, lottie_frame, gpu_ctx.as_deref_mut())
                        {
                            canvas.save();
                            let rect = Rect::from_wh(w, h);
                            if let Some(rr) = make_rrect(rect, *radius, *corner_radii) {
                                canvas.clip_rrect(rr, ClipOp::Intersect, true);
                            } else {
                                canvas.clip_rect(rect, ClipOp::Intersect, true);
                            }
                            draw_fitted_image(canvas, &img, w, h, *fit, None);
                            canvas.restore();
                        }
                    }
                }
            }
        }
        EvaluatedLayerKind::Layout(container) => {
            if let Some(tree) = solved_tree {
                let (w, h) = (tree.root.width, tree.root.height);
                let rect = Rect::from_wh(w, h);
                if let Some(rr) = make_rrect(rect, container.radius, container.corner_radii) {
                    if let Some(f) = &container.fill {
                        let p = make_fill_paint(f, fctx, w.max(1.0), h.max(1.0), state);
                        canvas.draw_rrect(rr, &p);
                    }
                    if let Some(s) = container.stroke.as_ref().and_then(|st| {
                        make_stroke_paint_ctx(st, fctx, w.max(1.0), h.max(1.0), state)
                    }) {
                        canvas.draw_rrect(rr, &s);
                    }
                } else {
                    if let Some(f) = &container.fill {
                        let p = make_fill_paint(f, fctx, w.max(1.0), h.max(1.0), state);
                        canvas.draw_rect(rect, &p);
                    }
                    if let Some(s) = container.stroke.as_ref().and_then(|st| {
                        make_stroke_paint_ctx(st, fctx, w.max(1.0), h.max(1.0), state)
                    }) {
                        canvas.draw_rect(rect, &s);
                    }
                }

                if container.clip_content {
                    canvas.save();
                    if let Some(rr) = make_rrect(rect, container.radius, container.corner_radii) {
                        canvas.clip_rrect(rr, ClipOp::Intersect, true);
                    } else {
                        canvas.clip_rect(rect, ClipOp::Intersect, true);
                    }
                }

                for (child, child_solved) in container.children.iter().zip(&tree.children) {
                    draw_layer(
                        canvas,
                        child,
                        fctx,
                        Some((child_solved.rect, child_solved.subtree.as_ref())),
                        assets,
                        state,
                        video_frames,
                        gpu_ctx.as_deref_mut(),
                    );
                }

                if container.clip_content {
                    canvas.restore();
                }
            }
        }
    }

    if needs_save_layer {
        canvas.restore();
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_mesh_warp(
    canvas: &Canvas,
    asset_id: Option<&str>,
    src_rect: Option<&EvaluatedSourceRect>,
    fill: Option<&EvaluatedFill>,
    color_blend_mode: BlendMode,
    mesh: &EvaluatedMeshWarpMode,
    fctx: FrameDrawCtx,
    res_w: f32,
    res_h: f32,
    state: &mut ThreadDrawState,
) {
    let mut paint = Paint::default();
    paint.set_anti_alias(true);
    let mut has_shader = false;
    let mut has_source = false;
    let mut uv_rect = Rect::from_wh(res_w.max(1.0), res_h.max(1.0));

    if let Some(aid) = asset_id {
        if let Some(img) = state.raster_images.get(aid) {
            let sampling =
                SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear);
            if let Some(sh) = img.to_shader((TileMode::Clamp, TileMode::Clamp), sampling, None) {
                paint.set_shader(sh);
                has_shader = true;
                has_source = true;
                uv_rect = match src_rect {
                    Some(r) if r.width > 0.0 && r.height > 0.0 => {
                        Rect::from_xywh(r.x, r.y, r.width, r.height)
                    }
                    _ => Rect::from_wh(img.width() as f32, img.height() as f32),
                };
            }
        }
    } else if let Some(f) = fill {
        paint = make_fill_paint(f, fctx, res_w, res_h, state);
        has_shader = paint.shader().is_some();
        has_source = true;
    } else {
        paint.set_color(Color::WHITE);
    }

    match mesh {
        EvaluatedMeshWarpMode::CoonsPatch {
            cubics,
            colors,
            tex_coords,
        } => {
            let sk_cubics: [Point; 12] = std::array::from_fn(|i| Point::new(cubics[i].x, cubics[i].y));
            let sk_colors: Option<[Color; 4]> =
                colors.map(|cs| std::array::from_fn(|i| to_sk_color(cs[i])));
            let sk_tex: Option<[Point; 4]> = if let Some(tc) = tex_coords {
                Some(std::array::from_fn(|i| Point::new(tc[i].x, tc[i].y)))
            } else if asset_id.is_some() {
                Some([
                    Point::new(uv_rect.left, uv_rect.top),
                    Point::new(uv_rect.right, uv_rect.top),
                    Point::new(uv_rect.right, uv_rect.bottom),
                    Point::new(uv_rect.left, uv_rect.bottom),
                ])
            } else {
                None
            };
            let mode = if !has_source && sk_colors.is_some() {
                SkBlendMode::Dst
            } else {
                to_sk_blend(color_blend_mode)
            };
            canvas.draw_patch(&sk_cubics, sk_colors.as_ref(), sk_tex.as_ref(), mode, &paint);
        }
        EvaluatedMeshWarpMode::Grid {
            cols,
            rows,
            points,
            colors,
        } => {
            let cols_u = (*cols).max(1) as usize;
            let rows_u = (*rows).max(1) as usize;
            let stride = cols_u + 1;
            let expected = stride * (rows_u + 1);
            if points.len() != expected || expected > u16::MAX as usize {
                return;
            }

            let mut positions = Vec::with_capacity(expected);
            let mut texs = Vec::with_capacity(expected);
            for r in 0..=rows_u {
                let v = (r as f32) / (rows_u as f32);
                let ty = uv_rect.top + v * uv_rect.height();
                for c in 0..=cols_u {
                    let u = (c as f32) / (cols_u as f32);
                    let tx = uv_rect.left + u * uv_rect.width();
                    let pt = &points[r * stride + c];
                    positions.push(Point::new(pt.x, pt.y));
                    texs.push(Point::new(tx, ty));
                }
            }

            let (sk_colors, mode): (Vec<Color>, SkBlendMode) = if let Some(cs) = colors {
                if cs.len() != expected {
                    return;
                }
                let cols_vec = cs.iter().map(|c| to_sk_color(*c)).collect();
                let m = if has_source {
                    to_sk_blend(color_blend_mode)
                } else {
                    SkBlendMode::Dst
                };
                (cols_vec, m)
            } else if has_shader {
                (vec![Color::WHITE; expected], SkBlendMode::Modulate)
            } else {
                (vec![paint.color(); expected], SkBlendMode::Dst)
            };

            let mut indices = Vec::with_capacity(cols_u * rows_u * 6);
            for r in 0..rows_u {
                for c in 0..cols_u {
                    let i00 = (r * stride + c) as u16;
                    let i10 = i00 + 1;
                    let i01 = ((r + 1) * stride + c) as u16;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                }
            }

            let verts = Vertices::new_copy(
                VertexMode::Triangles,
                &positions,
                &texs,
                &sk_colors,
                Some(&indices),
            );
            canvas.draw_vertices(&verts, mode, &paint);
        }
    }
}

fn resolve_image_src_rect(
    img: &Image,
    src_rect: Option<&EvaluatedSourceRect>,
    sprite_sheet: Option<&EvaluatedSpriteSheet>,
) -> Option<Rect> {
    if let Some(r) = src_rect {
        if r.width > 0.0 && r.height > 0.0 {
            return Some(Rect::from_xywh(r.x, r.y, r.width, r.height));
        }
    }
    if let Some(ss) = sprite_sheet {
        let cols = ss.cols.max(1);
        let rows = ss.rows.max(1);
        let cw = (img.width() as f32) / (cols as f32);
        let ch = (img.height() as f32) / (rows as f32);
        let col = ss.cell_index % cols;
        let row = (ss.cell_index / cols).min(rows - 1);
        return Some(Rect::from_xywh((col as f32) * cw, (row as f32) * ch, cw, ch));
    }
    None
}

fn draw_fitted_image(
    canvas: &Canvas,
    img: &Image,
    dst_w: f32,
    dst_h: f32,
    fit: FitMode,
    src_rect: Option<Rect>,
) {
    let (iw, ih) = match &src_rect {
        Some(r) => (r.width(), r.height()),
        None => (img.width() as f32, img.height() as f32),
    };
    if iw <= 0.0 || ih <= 0.0 || dst_w <= 0.0 || dst_h <= 0.0 {
        return;
    }
    let dst = match fit {
        FitMode::Fill => Rect::from_wh(dst_w, dst_h),
        FitMode::Contain => {
            let s = (dst_w / iw).min(dst_h / ih);
            let w = iw * s;
            let h = ih * s;
            Rect::from_xywh((dst_w - w) * 0.5, (dst_h - h) * 0.5, w, h)
        }
        FitMode::Cover => {
            let s = (dst_w / iw).max(dst_h / ih);
            let w = iw * s;
            let h = ih * s;
            Rect::from_xywh((dst_w - w) * 0.5, (dst_h - h) * 0.5, w, h)
        }
    };
    // Use SrcRectConstraint::Strict when cropping sprite sheets to prevent adjacent-cell bleed
    let sampling = if src_rect.is_some() {
        SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::None)
    } else {
        SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear)
    };
    let src_arg = src_rect.as_ref().map(|r| (r, SrcRectConstraint::Strict));
    let mut paint = Paint::default();
    paint.set_anti_alias(true);
    canvas.draw_image_rect_with_sampling_options(img, src_arg, dst, sampling, &paint);
}

fn to_sk_decoration(dec: TextDecoration) -> SkTextDecoration {
    match dec {
        TextDecoration::None => SkTextDecoration::NO_DECORATION,
        TextDecoration::Underline => SkTextDecoration::UNDERLINE,
        TextDecoration::LineThrough => SkTextDecoration::LINE_THROUGH,
        TextDecoration::Overline => SkTextDecoration::OVERLINE,
    }
}

pub(crate) fn get_or_build_paragraph<'a>(
    state: &'a mut ThreadDrawState,
    params: &ParagraphParams<'_>,
) -> &'a CachedParagraph {
    let key = ParagraphCacheKey {
        text: params.text.to_string(),
        runs: params
            .runs
            .iter()
            .map(|r| TextRunCacheKey {
                text: r.text.clone(),
                font_family: r.font_family.clone(),
                font_size_bits: r.font_size.to_bits(),
                font_weight: r.font_weight,
                italic: r.italic,
                color: r.color,
                background_color: r.background_color,
                decoration: r.decoration,
                letter_spacing_bits: r.letter_spacing.to_bits(),
                stroke: r.stroke.as_ref().map(StrokeCacheKey::from_eval),
            })
            .collect(),
        max_width_bits: params.max_width.map(f32::to_bits),
        line_height_bits: params.line_height.map(f32::to_bits),
        font_family: params.font_family.to_string(),
        font_size_bits: params.font_size.to_bits(),
        font_weight: params.font_weight,
        italic: params.italic,
        color: params.color,
        background_color: params.background_color,
        decoration: params.decoration,
        align: match params.align {
            TextAlign::Left => 0,
            TextAlign::Center => 1,
            TextAlign::Right => 2,
        },
        letter_spacing_bits: params.letter_spacing.to_bits(),
        stroke: params.stroke.map(StrokeCacheKey::from_eval),
        shadow: params.shadow.map(ShadowCacheKey::from_eval),
        max_lines: params.max_lines,
        ellipsis: params.ellipsis.map(str::to_string),
    };

    if !state.paragraphs.contains(&key) {
        let built = build_cached_paragraph(&state.font_collection, params);
        state.paragraphs.put(key.clone(), built);
    }
    state.paragraphs.get(&key).expect("paragraph inserted")
}

pub(crate) fn build_paragraph_for_measure(
    fc: &FontCollection,
    params: &ParagraphParams<'_>,
) -> Paragraph {
    build_paragraph_pass(fc, params, false, true)
}

fn layout_paragraph_width(para: &mut Paragraph, max_width: Option<f32>, align: TextAlign) {
    match (max_width, align) {
        (Some(w), _) => para.layout(w),
        (None, TextAlign::Left) => para.layout(10_000.0),
        (None, _) => {
            para.layout(10_000.0);
            let intrinsic = para.max_intrinsic_width().ceil().max(1.0);
            para.layout(intrinsic);
        }
    }
}

fn build_paragraph_pass(
    fc: &FontCollection,
    params: &ParagraphParams<'_>,
    stroke_pass: bool,
    draw_bg: bool,
) -> Paragraph {
    let mut pstyle = ParagraphStyle::new();
    pstyle.set_text_align(match params.align {
        TextAlign::Left => SkTextAlign::Left,
        TextAlign::Center => SkTextAlign::Center,
        TextAlign::Right => SkTextAlign::Right,
    });
    if let Some(ml) = params.max_lines {
        pstyle.set_max_lines(Some(ml));
    }
    if let Some(el) = params.ellipsis {
        pstyle.set_ellipsis(el);
    }

    let mut builder = ParagraphBuilder::new(&pstyle, fc);
    if params.runs.is_empty() {
        let mut ts = TextStyle::new();
        ts.set_font_families(&[params.font_family]);
        ts.set_font_size(params.font_size);
        ts.set_font_style(FontStyle::new(
            Weight::from(params.font_weight),
            Width::NORMAL,
            if params.italic {
                Slant::Italic
            } else {
                Slant::Upright
            },
        ));
        if params.letter_spacing.abs() > 1e-4 {
            ts.set_letter_spacing(params.letter_spacing);
        }
        if let Some(lh) = params.line_height {
            ts.set_height(lh / params.font_size.max(1.0));
            ts.set_height_override(true);
        }
        if draw_bg {
            if let Some(bg) = params.background_color {
                let mut bg_paint = Paint::default();
                bg_paint.set_color(to_sk_color(bg));
                ts.set_background_paint(&bg_paint);
            }
        }
        if stroke_pass {
            if let Some(sp) = params.stroke.and_then(make_stroke_paint) {
                ts.set_foreground_paint(&sp);
            } else {
                ts.set_color(Color::TRANSPARENT);
            }
        } else {
            ts.set_color(to_sk_color(params.color));
            if params.decoration != TextDecoration::None {
                ts.set_decoration_type(to_sk_decoration(params.decoration));
                ts.set_decoration_color(to_sk_color(params.color));
            }
            if let Some(sh) = params.shadow {
                ts.add_shadow(TextShadow::new(
                    to_sk_color(sh.color),
                    (sh.offset_x, sh.offset_y),
                    sh.blur as f64,
                ));
            }
        }
        builder.push_style(&ts);
        builder.add_text(params.text);
    } else {
        for r in params.runs {
            let mut ts = TextStyle::new();
            ts.set_font_families(&[r.font_family.as_str()]);
            ts.set_font_size(r.font_size);
            ts.set_font_style(FontStyle::new(
                Weight::from(r.font_weight),
                Width::NORMAL,
                if r.italic {
                    Slant::Italic
                } else {
                    Slant::Upright
                },
            ));
            if r.letter_spacing.abs() > 1e-4 {
                ts.set_letter_spacing(r.letter_spacing);
            }
            if let Some(lh) = params.line_height {
                ts.set_height(lh / r.font_size.max(1.0));
                ts.set_height_override(true);
            }
            if draw_bg {
                if let Some(bg) = r.background_color {
                    let mut bg_paint = Paint::default();
                    bg_paint.set_color(to_sk_color(bg));
                    ts.set_background_paint(&bg_paint);
                }
            }
            if stroke_pass {
                if let Some(sp) = r.stroke.as_ref().and_then(make_stroke_paint) {
                    ts.set_foreground_paint(&sp);
                } else {
                    ts.set_color(Color::TRANSPARENT);
                }
            } else {
                ts.set_color(to_sk_color(r.color));
                if r.decoration != TextDecoration::None {
                    ts.set_decoration_type(to_sk_decoration(r.decoration));
                    ts.set_decoration_color(to_sk_color(r.color));
                }
                if let Some(sh) = params.shadow {
                    ts.add_shadow(TextShadow::new(
                        to_sk_color(sh.color),
                        (sh.offset_x, sh.offset_y),
                        sh.blur as f64,
                    ));
                }
            }
            builder.push_style(&ts);
            builder.add_text(&r.text);
            builder.pop();
        }
    }
    let mut para = builder.build();
    layout_paragraph_width(&mut para, params.max_width, params.align);
    para
}

fn build_cached_paragraph(fc: &FontCollection, params: &ParagraphParams<'_>) -> CachedParagraph {
    let has_stroke = params.stroke.is_some() || params.runs.iter().any(|r| r.stroke.is_some());
    CachedParagraph {
        stroke: if has_stroke {
            Some(build_paragraph_pass(fc, params, true, true))
        } else {
            None
        },
        fill: build_paragraph_pass(fc, params, false, !has_stroke),
    }
}

/// Builds a one-off stroke pass paragraph supporting gradient / pattern / SkSL `stroke.fill`.
fn build_shader_stroke_paragraph(
    state: &mut ThreadDrawState,
    params: &ParagraphParams<'_>,
    fctx: FrameDrawCtx,
    res_w: f32,
    res_h: f32,
) -> Paragraph {
    let mut pstyle = ParagraphStyle::new();
    pstyle.set_text_align(match params.align {
        TextAlign::Left => SkTextAlign::Left,
        TextAlign::Center => SkTextAlign::Center,
        TextAlign::Right => SkTextAlign::Right,
    });
    if let Some(ml) = params.max_lines {
        pstyle.set_max_lines(Some(ml));
    }
    if let Some(el) = params.ellipsis {
        pstyle.set_ellipsis(el);
    }

    let plain_paint = params
        .stroke
        .and_then(|st| make_stroke_paint_ctx(st, fctx, res_w, res_h, state));
    let run_paints: Vec<Option<Paint>> = params
        .runs
        .iter()
        .map(|r| {
            r.stroke
                .as_ref()
                .and_then(|st| make_stroke_paint_ctx(st, fctx, res_w, res_h, state))
        })
        .collect();

    let mut builder = ParagraphBuilder::new(&pstyle, &state.font_collection);
    if params.runs.is_empty() {
        let mut ts = TextStyle::new();
        ts.set_font_families(&[params.font_family]);
        ts.set_font_size(params.font_size);
        ts.set_font_style(FontStyle::new(
            Weight::from(params.font_weight),
            Width::NORMAL,
            if params.italic {
                Slant::Italic
            } else {
                Slant::Upright
            },
        ));
        if params.letter_spacing.abs() > 1e-4 {
            ts.set_letter_spacing(params.letter_spacing);
        }
        if let Some(lh) = params.line_height {
            ts.set_height(lh / params.font_size.max(1.0));
            ts.set_height_override(true);
        }
        if let Some(bg) = params.background_color {
            let mut bg_paint = Paint::default();
            bg_paint.set_color(to_sk_color(bg));
            ts.set_background_paint(&bg_paint);
        }
        if let Some(sp) = &plain_paint {
            ts.set_foreground_paint(sp);
        } else {
            ts.set_color(Color::TRANSPARENT);
        }
        builder.push_style(&ts);
        builder.add_text(params.text);
    } else {
        for (r, sp_opt) in params.runs.iter().zip(&run_paints) {
            let mut ts = TextStyle::new();
            ts.set_font_families(&[r.font_family.as_str()]);
            ts.set_font_size(r.font_size);
            ts.set_font_style(FontStyle::new(
                Weight::from(r.font_weight),
                Width::NORMAL,
                if r.italic {
                    Slant::Italic
                } else {
                    Slant::Upright
                },
            ));
            if r.letter_spacing.abs() > 1e-4 {
                ts.set_letter_spacing(r.letter_spacing);
            }
            if let Some(lh) = params.line_height {
                ts.set_height(lh / r.font_size.max(1.0));
                ts.set_height_override(true);
            }
            if let Some(bg) = r.background_color {
                let mut bg_paint = Paint::default();
                bg_paint.set_color(to_sk_color(bg));
                ts.set_background_paint(&bg_paint);
            }
            if let Some(sp) = sp_opt {
                ts.set_foreground_paint(sp);
            } else {
                ts.set_color(Color::TRANSPARENT);
            }
            builder.push_style(&ts);
            builder.add_text(&r.text);
            builder.pop();
        }
    }
    let mut para = builder.build();
    layout_paragraph_width(&mut para, params.max_width, params.align);
    para
}
