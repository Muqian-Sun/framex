//! Full Skia 2D vector, text layout, image/SVG, video-frame, filter, clip, and tight-bounds cacheLayer renderer.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use framex_ir::*;
use lru::LruCache;
use skia_safe::canvas::SaveLayerRec;
use skia_safe::font_style::{Slant, Weight, Width};
use skia_safe::gpu::{Budgeted, DirectContext, Mipmapped};
use skia_safe::textlayout::{
    FontCollection, Paragraph, ParagraphBuilder, ParagraphStyle, TextAlign as SkTextAlign,
    TextShadow, TextStyle,
};
use skia_safe::{
    dash_path_effect, gradient, image_filters, paint, surfaces, svg, utils, AlphaType,
    BlendMode as SkBlendMode, BlurStyle, Canvas, ClipOp, Color, Color4f, ColorType, Data, FontMgr,
    FontStyle, Image, ImageInfo, MaskFilter, Paint, Path, Point, RRect, Rect, SamplingOptions,
    Size, TileMode,
};

use crate::assets::{
    ArcBytes, AssetPool, CachedLayerEntry, DecodedVideoFrame, SharedRgbaImage, StoredImageAsset,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StrokeCacheKey {
    color: ColorRgba,
    width_bits: u32,
    cap: u8,
    join: u8,
    dash_bits: Vec<u32>,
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
    fn from_spec(sh: &DropShadowSpec) -> Self {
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
    color: ColorRgba,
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
    color: ColorRgba,
    align: u8,
    letter_spacing_bits: u32,
    stroke: Option<StrokeCacheKey>,
    shadow: Option<ShadowCacheKey>,
    max_lines: Option<usize>,
}

struct CachedParagraph {
    stroke: Option<Paragraph>,
    fill: Paragraph,
}

/// Per-thread Skia resource cache (non-Send Skia handles derived from the Arc-shared AssetPool).
pub struct ThreadDrawState {
    pub font_collection: FontCollection,
    pub font_mgr: FontMgr,
    raster_images: HashMap<String, Image>,
    svg_doms: HashMap<String, svg::Dom>,
    cached_layers: HashMap<String, (Arc<CachedLayerEntry>, Image)>,
    parsed_paths: LruCache<String, Path>,
    paragraphs: LruCache<ParagraphCacheKey, CachedParagraph>,
}

impl ThreadDrawState {
    pub fn new(assets: &AssetPool) -> Self {
        let mut raster_images = HashMap::new();
        for (id, stored) in &assets.images {
            if let StoredImageAsset::Raster(shared) = stored {
                if let Some(img) = shared.to_skia_image() {
                    raster_images.insert(id.clone(), img);
                }
            }
        }
        Self {
            font_collection: assets.build_font_collection(),
            font_mgr: FontMgr::new(),
            raster_images,
            svg_doms: HashMap::new(),
            cached_layers: HashMap::new(),
            parsed_paths: LruCache::new(NonZeroUsize::new(256).expect("non-zero")),
            paragraphs: LruCache::new(NonZeroUsize::new(256).expect("non-zero")),
        }
    }

    /// Uploads static raster image assets once into resident GPU textures for Ganesh rendering.
    pub fn promote_assets_to_gpu(&mut self, gpu_ctx: &mut DirectContext) {
        for img in self.raster_images.values_mut() {
            if let Some(tex) = skia_safe::gpu::ganesh::images::texture_from_image(
                gpu_ctx,
                img,
                Mipmapped::No,
                Budgeted::Yes,
            ) {
                *img = tex;
            }
        }
    }

    fn get_svg_dom(&mut self, id: &str, assets: &AssetPool) -> Option<&mut svg::Dom> {
        if !self.svg_doms.contains_key(id) {
            if let Some(StoredImageAsset::Svg(bytes)) = assets.images.get(id) {
                if let Ok(dom) = svg::Dom::from_bytes(bytes.as_slice(), self.font_mgr.clone()) {
                    self.svg_doms.insert(id.to_string(), dom);
                }
            }
        }
        self.svg_doms.get_mut(id)
    }

    fn get_or_parse_svg_path(&mut self, d: &str) -> Option<Path> {
        if let Some(p) = self.parsed_paths.get(d) {
            return Some(p.clone());
        }
        let parsed = utils::parse_path::from_svg(d)?;
        self.parsed_paths.put(d.to_string(), parsed.clone());
        Some(parsed)
    }
}

fn maybe_promote_to_gpu(img: Image, gpu_ctx: Option<&mut DirectContext>) -> Image {
    if let Some(ctx) = gpu_ctx {
        skia_safe::gpu::ganesh::images::texture_from_image(
            ctx,
            &img,
            Mipmapped::No,
            Budgeted::Yes,
        )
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
    }
}

fn make_fill_paint(fill: &EvaluatedFill) -> Paint {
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
    }
    paint
}

fn make_stroke_paint(stroke: &EvaluatedStroke) -> Option<Paint> {
    if stroke.width <= 0.0 {
        return None;
    }
    let mut paint = Paint::default();
    paint.set_anti_alias(true);
    paint.set_style(paint::Style::Stroke);
    paint.set_color(to_sk_color(stroke.color));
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
        if let Some(pe) = dash_path_effect::new(&stroke.dash, 0.0) {
            paint.set_path_effect(pe);
        }
    }
    Some(paint)
}

#[inline]
fn apply_transform(canvas: &Canvas, t: &EvaluatedTransform) {
    canvas.translate((t.x, t.y));
    if t.rotation_deg.abs() > 1e-4 || (t.scale_x - 1.0).abs() > 1e-4 || (t.scale_y - 1.0).abs() > 1e-4 {
        canvas.translate((t.anchor_x, t.anchor_y));
        if t.rotation_deg.abs() > 1e-4 {
            canvas.rotate(t.rotation_deg, None);
        }
        if (t.scale_x - 1.0).abs() > 1e-4 || (t.scale_y - 1.0).abs() > 1e-4 {
            canvas.scale((t.scale_x, t.scale_y));
        }
        canvas.translate((-t.anchor_x, -t.anchor_y));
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
    canvas.save();
    canvas.reset_matrix();
    match eval.background {
        Some(bg) => canvas.clear(to_sk_color(bg)),
        None => canvas.clear(Color::TRANSPARENT),
    };
    canvas.scale((scale, scale));

    for layer in &eval.layers {
        draw_layer(
            canvas,
            layer,
            eval.width,
            eval.height,
            scale,
            assets,
            state,
            video_frames,
            gpu_ctx.as_deref_mut(),
        );
    }

    canvas.restore();
}

#[allow(clippy::too_many_arguments)]
fn draw_layer(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    scene_w: u32,
    scene_h: u32,
    scale: f32,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    canvas.save();
    apply_transform(canvas, &layer.transform);

    // Check cross-thread shared LRU cacheLayer first (baked in local space at tight bounds,
    // preserving both this layer's animated transform and any parent Group transform!)
    if let Some(cache_key) = &layer.cache_key {
        let scaled_key = format!("{cache_key}@{scale:.3}");
        if !state.cached_layers.contains_key(&scaled_key) {
            if let Some(entry) = assets.layer_cache.get(&scaled_key) {
                if let Some(sk_img) = entry.image.to_skia_image() {
                    let img = maybe_promote_to_gpu(sk_img, gpu_ctx.as_deref_mut());
                    state.cached_layers.insert(scaled_key.clone(), (entry, img));
                }
            } else {
                // Compute tight local bounds so small cached cards/badges allocate tiny bitmaps
                // instead of full 31.6 MB 4K canvases.
                let bounds = compute_layer_local_bounds(layer, state).filter(|b| {
                    let bw = b.width();
                    let bh = b.height();
                    bw > 0.0
                        && bh > 0.0
                        && bw <= (scene_w as f32) * 2.0
                        && bh <= (scene_h as f32) * 2.0
                });
                let (origin_x, origin_y, pw, ph) = if let Some(b) = bounds {
                    let ox = b.left.floor();
                    let oy = b.top.floor();
                    let w = ((b.right.ceil() - ox) * scale).ceil().max(1.0) as u32;
                    let h = ((b.bottom.ceil() - oy) * scale).ceil().max(1.0) as u32;
                    (ox, oy, w, h)
                } else {
                    let w = ((scene_w as f32) * scale).round().max(1.0) as u32;
                    let h = ((scene_h as f32) * scale).round().max(1.0) as u32;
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
                    off_canvas.scale((scale, scale));
                    off_canvas.translate((-origin_x, -origin_y));
                    draw_layer_local_content(
                        off_canvas,
                        layer,
                        scene_w,
                        scene_h,
                        scale,
                        1.0,
                        BlendMode::SrcOver,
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
                                scale,
                                image: shared,
                            });
                            if let Some(sk_img) = entry.image.to_skia_image() {
                                let img = maybe_promote_to_gpu(sk_img, gpu_ctx.as_deref_mut());
                                state
                                    .cached_layers
                                    .insert(scaled_key.clone(), (Arc::clone(&entry), img));
                            }
                            assets.layer_cache.insert(scaled_key.clone(), entry);
                        }
                    }
                }
            }
        }
        if let Some((entry, sk_img)) = state.cached_layers.get(&scaled_key) {
            let mut p = Paint::default();
            p.set_blend_mode(to_sk_blend(layer.blend_mode));
            p.set_alpha_f(layer.transform.opacity.clamp(0.0, 1.0));
            canvas.save();
            canvas.translate((entry.origin_x, entry.origin_y));
            canvas.scale((1.0 / entry.scale, 1.0 / entry.scale));
            canvas.draw_image(sk_img, (0.0, 0.0), Some(&p));
            canvas.restore();
            canvas.restore();
            return;
        }
    }

    draw_layer_local_content(
        canvas,
        layer,
        scene_w,
        scene_h,
        scale,
        layer.transform.opacity,
        layer.blend_mode,
        assets,
        state,
        video_frames,
        gpu_ctx,
    );
    canvas.restore();
}

fn compute_layer_local_bounds(layer: &EvaluatedLayer, state: &mut ThreadDrawState) -> Option<Rect> {
    let stroke_pad = |s: &Option<EvaluatedStroke>| s.as_ref().map_or(0.0, |st| st.width * 0.5 + 2.0);
    let mut base = match &layer.kind {
        EvaluatedLayerKind::Rect { width, height, stroke, .. } => {
            let p = stroke_pad(stroke);
            Rect::from_ltrb(-p, -p, *width + p, *height + p)
        }
        EvaluatedLayerKind::Circle { radius, stroke, .. } => {
            let r = *radius + stroke_pad(stroke);
            Rect::from_ltrb(-r, -r, r, r)
        }
        EvaluatedLayerKind::Image { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. } => Rect::from_wh(*width, *height),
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
            color,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
        } => {
            let cached = get_or_build_paragraph(
                state,
                text,
                runs,
                *max_width,
                *line_height,
                font_family,
                *font_size,
                *font_weight,
                *color,
                *align,
                *letter_spacing,
                stroke.as_ref(),
                shadow.as_ref(),
                *max_lines,
            );
            let w = max_width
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

    // Expand generously for blur sigma and drop shadow so filter halos are never clipped
    let blur_pad = if layer.blur_sigma > 0.01 {
        layer.blur_sigma * 3.5 + 4.0
    } else {
        0.0
    };
    let mut left = base.left - blur_pad;
    let mut top = base.top - blur_pad;
    let mut right = base.right + blur_pad;
    let mut bottom = base.bottom + blur_pad;
    if let Some(sh) = &layer.shadow {
        let sh_pad = sh.blur * 3.5 + 4.0;
        left = left.min(base.left + sh.offset_x - sh_pad);
        top = top.min(base.top + sh.offset_y - sh_pad);
        right = right.max(base.right + sh.offset_x + sh_pad);
        bottom = bottom.max(base.bottom + sh.offset_y + sh_pad);
    }
    base = Rect::from_ltrb(left, top, right, bottom);
    Some(base)
}

#[allow(clippy::too_many_arguments)]
fn draw_layer_local_content(
    canvas: &Canvas,
    layer: &EvaluatedLayer,
    scene_w: u32,
    scene_h: u32,
    scale: f32,
    effective_opacity: f32,
    effective_blend: BlendMode,
    assets: &AssetPool,
    state: &mut ThreadDrawState,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    // Clip mask
    if let Some(clip) = &layer.clip {
        match clip {
            ClipSpec::Rect {
                x,
                y,
                width,
                height,
                radius,
            } => {
                let rect = Rect::from_xywh(*x, *y, *width, *height);
                if *radius > 0.0 {
                    let rr = RRect::new_rect_xy(rect, *radius, *radius);
                    canvas.clip_rrect(rr, ClipOp::Intersect, true);
                } else {
                    canvas.clip_rect(rect, ClipOp::Intersect, true);
                }
            }
            ClipSpec::Circle { cx, cy, radius } => {
                let path = Path::circle((*cx, *cy), *radius, None);
                canvas.clip_path(&path, ClipOp::Intersect, true);
            }
            ClipSpec::SvgPath { d } => {
                if let Some(path) = state.get_or_parse_svg_path(d) {
                    canvas.clip_path(&path, ClipOp::Intersect, true);
                }
            }
        }
    }

    // Fast path for Rect/Circle drop shadows using Skia's built-in MaskFilter::blur (analytical 9-patch RRect blur,
    // avoiding full offscreen save_layer allocation + 2D convolution on CPU!).
    let fast_shape_shadow = layer.shadow.is_some()
        && layer.blur_sigma <= 0.01
        && effective_opacity >= 0.999
        && effective_blend == BlendMode::SrcOver
        && matches!(
            layer.kind,
            EvaluatedLayerKind::Rect { fill: Some(_), .. }
                | EvaluatedLayerKind::Circle { fill: Some(_), .. }
        );

    // Composite layer when opacity < 1, non-default blend mode, blur, or general drop shadow is active
    let needs_save_layer = effective_opacity < 0.999
        || effective_blend != BlendMode::SrcOver
        || layer.blur_sigma > 0.01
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
                EvaluatedLayerKind::Rect { width, height, radius, .. } => {
                    let rect = Rect::from_xywh(sh.offset_x, sh.offset_y, *width, *height);
                    if *radius > 0.0 {
                        canvas.draw_rrect(RRect::new_rect_xy(rect, *radius, *radius), &sp);
                    } else {
                        canvas.draw_rect(rect, &sp);
                    }
                }
                EvaluatedLayerKind::Circle { radius, .. } => {
                    canvas.draw_circle((sh.offset_x, sh.offset_y), *radius, &sp);
                }
                _ => {}
            }
        }
    }

    if needs_save_layer {
        let mut layer_paint = Paint::default();
        layer_paint.set_alpha_f(effective_opacity.clamp(0.0, 1.0));
        layer_paint.set_blend_mode(to_sk_blend(effective_blend));

        let mut img_filter = None;
        if layer.blur_sigma > 0.01 {
            img_filter = image_filters::blur((layer.blur_sigma, layer.blur_sigma), None, None, None);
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
        let tight_bounds = compute_layer_local_bounds(layer, state);
        let rec = match &tight_bounds {
            Some(b) => SaveLayerRec::default().bounds(b).paint(&layer_paint),
            None => SaveLayerRec::default().paint(&layer_paint),
        };
        canvas.save_layer(&rec);
    }

    match &layer.kind {
        EvaluatedLayerKind::Group { children } => {
            for ch in children {
                draw_layer(
                    canvas,
                    ch,
                    scene_w,
                    scene_h,
                    scale,
                    assets,
                    state,
                    video_frames,
                    gpu_ctx.as_deref_mut(),
                );
            }
        }
        EvaluatedLayerKind::Rect {
            width,
            height,
            radius,
            fill,
            stroke,
        } => {
            let rect = Rect::from_wh(*width, *height);
            if *radius > 0.0 {
                let rr = RRect::new_rect_xy(rect, *radius, *radius);
                if let Some(f) = fill {
                    canvas.draw_rrect(rr, &make_fill_paint(f));
                }
                if let Some(s) = stroke.as_ref().and_then(make_stroke_paint) {
                    canvas.draw_rrect(rr, &s);
                }
            } else {
                if let Some(f) = fill {
                    canvas.draw_rect(rect, &make_fill_paint(f));
                }
                if let Some(s) = stroke.as_ref().and_then(make_stroke_paint) {
                    canvas.draw_rect(rect, &s);
                }
            }
        }
        EvaluatedLayerKind::Circle {
            radius,
            fill,
            stroke,
        } => {
            if let Some(f) = fill {
                canvas.draw_circle((0.0, 0.0), *radius, &make_fill_paint(f));
            }
            if let Some(s) = stroke.as_ref().and_then(make_stroke_paint) {
                canvas.draw_circle((0.0, 0.0), *radius, &s);
            }
        }
        EvaluatedLayerKind::Polygon {
            points,
            closed,
            fill,
            stroke,
        } => {
            if points.len() >= 2 {
                let sk_pts: Vec<Point> = points.iter().map(|p| Point::new(p.x, p.y)).collect();
                let path = Path::polygon(&sk_pts, *closed, None, None);
                if let Some(f) = fill {
                    canvas.draw_path(&path, &make_fill_paint(f));
                }
                if let Some(s) = stroke.as_ref().and_then(make_stroke_paint) {
                    canvas.draw_path(&path, &s);
                }
            }
        }
        EvaluatedLayerKind::Path { d, fill, stroke } => {
            if let Some(path) = state.get_or_parse_svg_path(d) {
                if let Some(f) = fill {
                    canvas.draw_path(&path, &make_fill_paint(f));
                }
                if let Some(s) = stroke.as_ref().and_then(make_stroke_paint) {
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
            color,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
        } => {
            let cached = get_or_build_paragraph(
                state,
                text,
                runs,
                *max_width,
                *line_height,
                font_family,
                *font_size,
                *font_weight,
                *color,
                *align,
                *letter_spacing,
                stroke.as_ref(),
                shadow.as_ref(),
                *max_lines,
            );
            if let Some(stroke_para) = &cached.stroke {
                stroke_para.paint(canvas, (0.0, 0.0));
            }
            cached.fill.paint(canvas, (0.0, 0.0));
        }
        EvaluatedLayerKind::Image {
            asset_id,
            width,
            height,
            fit,
            radius,
        } => {
            canvas.save();
            let rect = Rect::from_wh(*width, *height);
            if *radius > 0.0 {
                canvas.clip_rrect(RRect::new_rect_xy(rect, *radius, *radius), ClipOp::Intersect, true);
            } else {
                canvas.clip_rect(rect, ClipOp::Intersect, true);
            }
            if let Some(img) = state.raster_images.get(asset_id) {
                draw_fitted_image(canvas, img, *width, *height, *fit);
            } else if let Some(dom) = state.get_svg_dom(asset_id, assets) {
                dom.set_container_size(Size::new(*width, *height));
                dom.render(canvas);
            }
            canvas.restore();
        }
        EvaluatedLayerKind::Video {
            asset_id,
            width,
            height,
            fit,
            radius,
            source_time_sec,
            overflow,
        } => {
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
                    let rect = Rect::from_wh(*width, *height);
                    if *radius > 0.0 {
                        canvas.clip_rrect(
                            RRect::new_rect_xy(rect, *radius, *radius),
                            ClipOp::Intersect,
                            true,
                        );
                    } else {
                        canvas.clip_rect(rect, ClipOp::Intersect, true);
                    }
                    draw_fitted_image(canvas, &img, *width, *height, *fit);
                    canvas.restore();
                }
            }
        }
    }

    if needs_save_layer {
        canvas.restore();
    }
}

fn draw_fitted_image(canvas: &Canvas, img: &Image, dst_w: f32, dst_h: f32, fit: FitMode) {
    let iw = img.width() as f32;
    let ih = img.height() as f32;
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
    let sampling = SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear);
    canvas.draw_image_rect_with_sampling_options(img, None, dst, sampling, &Paint::default());
}

#[allow(clippy::too_many_arguments)]
fn get_or_build_paragraph<'a>(
    state: &'a mut ThreadDrawState,
    text: &str,
    runs: &[EvaluatedTextRun],
    max_width: Option<f32>,
    line_height: Option<f32>,
    font_family: &str,
    font_size: f32,
    font_weight: i32,
    color: ColorRgba,
    align: TextAlign,
    letter_spacing: f32,
    stroke: Option<&EvaluatedStroke>,
    shadow: Option<&DropShadowSpec>,
    max_lines: Option<usize>,
) -> &'a CachedParagraph {
    let key = ParagraphCacheKey {
        text: text.to_string(),
        runs: runs
            .iter()
            .map(|r| TextRunCacheKey {
                text: r.text.clone(),
                font_family: r.font_family.clone(),
                font_size_bits: r.font_size.to_bits(),
                font_weight: r.font_weight,
                color: r.color,
                letter_spacing_bits: r.letter_spacing.to_bits(),
                stroke: r.stroke.as_ref().map(StrokeCacheKey::from_eval),
            })
            .collect(),
        max_width_bits: max_width.map(f32::to_bits),
        line_height_bits: line_height.map(f32::to_bits),
        font_family: font_family.to_string(),
        font_size_bits: font_size.to_bits(),
        font_weight,
        color,
        align: match align {
            TextAlign::Left => 0,
            TextAlign::Center => 1,
            TextAlign::Right => 2,
        },
        letter_spacing_bits: letter_spacing.to_bits(),
        stroke: stroke.map(StrokeCacheKey::from_eval),
        shadow: shadow.map(ShadowCacheKey::from_spec),
        max_lines,
    };

    if !state.paragraphs.contains(&key) {
        let built = build_cached_paragraph(
            &state.font_collection,
            text,
            runs,
            max_width,
            line_height,
            font_family,
            font_size,
            font_weight,
            color,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
        );
        state.paragraphs.put(key.clone(), built);
    }
    state.paragraphs.get(&key).expect("paragraph inserted")
}

#[allow(clippy::too_many_arguments)]
fn build_cached_paragraph(
    fc: &FontCollection,
    text: &str,
    runs: &[EvaluatedTextRun],
    max_width: Option<f32>,
    line_height: Option<f32>,
    font_family: &str,
    font_size: f32,
    font_weight: i32,
    color: ColorRgba,
    align: TextAlign,
    letter_spacing: f32,
    stroke: Option<&EvaluatedStroke>,
    shadow: Option<&DropShadowSpec>,
    max_lines: Option<usize>,
) -> CachedParagraph {
    let layout_width = max_width.unwrap_or(10_000.0);

    let build_paragraph = |stroke_pass: bool| {
        let mut pstyle = ParagraphStyle::new();
        pstyle.set_text_align(match align {
            TextAlign::Left => SkTextAlign::Left,
            TextAlign::Center => SkTextAlign::Center,
            TextAlign::Right => SkTextAlign::Right,
        });
        if let Some(ml) = max_lines {
            pstyle.set_max_lines(Some(ml));
        }

        let mut builder = ParagraphBuilder::new(&pstyle, fc);
        if runs.is_empty() {
            let mut ts = TextStyle::new();
            ts.set_font_families(&[font_family]);
            ts.set_font_size(font_size);
            ts.set_font_style(FontStyle::new(
                Weight::from(font_weight),
                Width::NORMAL,
                Slant::Upright,
            ));
            if letter_spacing.abs() > 1e-4 {
                ts.set_letter_spacing(letter_spacing);
            }
            if let Some(lh) = line_height {
                ts.set_height(lh / font_size.max(1.0));
                ts.set_height_override(true);
            }
            if stroke_pass {
                if let Some(sp) = stroke.and_then(make_stroke_paint) {
                    ts.set_foreground_paint(&sp);
                } else {
                    ts.set_color(Color::TRANSPARENT);
                }
            } else {
                ts.set_color(to_sk_color(color));
                if let Some(sh) = shadow {
                    ts.add_shadow(TextShadow::new(
                        to_sk_color(sh.color),
                        (sh.offset_x, sh.offset_y),
                        sh.blur as f64,
                    ));
                }
            }
            builder.push_style(&ts);
            builder.add_text(text);
        } else {
            for r in runs {
                let mut ts = TextStyle::new();
                ts.set_font_families(&[r.font_family.as_str()]);
                ts.set_font_size(r.font_size);
                ts.set_font_style(FontStyle::new(
                    Weight::from(r.font_weight),
                    Width::NORMAL,
                    Slant::Upright,
                ));
                if r.letter_spacing.abs() > 1e-4 {
                    ts.set_letter_spacing(r.letter_spacing);
                }
                if let Some(lh) = line_height {
                    ts.set_height(lh / r.font_size.max(1.0));
                    ts.set_height_override(true);
                }
                if stroke_pass {
                    if let Some(sp) = r.stroke.as_ref().and_then(make_stroke_paint) {
                        ts.set_foreground_paint(&sp);
                    } else {
                        ts.set_color(Color::TRANSPARENT);
                    }
                } else {
                    ts.set_color(to_sk_color(r.color));
                    if let Some(sh) = shadow {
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
        para.layout(layout_width);
        para
    };

    let has_stroke = stroke.is_some() || runs.iter().any(|r| r.stroke.is_some());
    CachedParagraph {
        stroke: if has_stroke { Some(build_paragraph(true)) } else { None },
        fill: build_paragraph(false),
    }
}
