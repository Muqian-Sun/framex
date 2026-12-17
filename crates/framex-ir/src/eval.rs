//! Pure deterministic per-frame scene evaluation.

use crate::motion::{interpolate, spring};
use crate::scene::*;

#[derive(Debug, Clone)]
pub struct EvaluatedCornerPin {
    pub src: Option<[Point2; 4]>,
    pub dst: [Point2; 4],
}

#[derive(Debug, Clone)]
pub struct EvaluatedTransform {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub skew_x_deg: f32,
    pub skew_y_deg: f32,
    pub rotation_deg: f32,
    pub rotate_x_deg: f32,
    pub rotate_y_deg: f32,
    pub perspective: f32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub opacity: f32,
    pub corner_pin: Option<EvaluatedCornerPin>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedShadow {
    pub offset_x: f32,
    pub offset_y: f32,
    pub blur: f32,
    pub color: ColorRgba,
}

#[derive(Debug, Clone)]
pub struct EvaluatedColorAdjust {
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub hue_rotate_deg: f32,
    pub exposure: f32,
    pub matrix: Option<[f32; 20]>,
}

impl EvaluatedColorAdjust {
    pub fn is_identity(&self) -> bool {
        self.matrix.is_none()
            && self.brightness.abs() <= 1e-4
            && (self.contrast - 1.0).abs() <= 1e-4
            && (self.saturation - 1.0).abs() <= 1e-4
            && self.hue_rotate_deg.abs() <= 1e-4
            && self.exposure.abs() <= 1e-4
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatedOutline {
    pub width: f32,
    pub color: ColorRgba,
    pub blur: f32,
}

#[derive(Debug, Clone)]
pub enum EvaluatedShaderUniform {
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Int(i32),
}

#[derive(Debug, Clone)]
pub struct EvaluatedSkslShader {
    pub sksl: String,
    pub child_name: String,
    pub sample_radius: f32,
    pub uniforms: Vec<(String, EvaluatedShaderUniform)>,
    pub image_uniforms: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub enum EvaluatedClip {
    Rect {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        radius: f32,
        invert: bool,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
        invert: bool,
    },
    SvgPath {
        d: String,
        invert: bool,
    },
}

#[derive(Debug, Clone)]
pub struct EvaluatedMatte {
    pub mode: MatteMode,
    pub layer: Option<Box<EvaluatedLayer>>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedStroke {
    pub color: ColorRgba,
    pub width: f32,
    pub cap: StrokeCap,
    pub join: StrokeJoin,
    pub dash: Vec<f32>,
    pub dash_offset: f32,
}

#[derive(Debug, Clone)]
pub struct EvaluatedGradientStop {
    pub offset: f32,
    pub color: ColorRgba,
}

#[derive(Debug, Clone)]
pub enum EvaluatedFill {
    Solid(ColorRgba),
    LinearGradient {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        stops: Vec<EvaluatedGradientStop>,
    },
    RadialGradient {
        cx: f32,
        cy: f32,
        radius: f32,
        stops: Vec<EvaluatedGradientStop>,
    },
    SweepGradient {
        cx: f32,
        cy: f32,
        stops: Vec<EvaluatedGradientStop>,
    },
    ImagePattern {
        asset_id: String,
        tile_x: ImageTileMode,
        tile_y: ImageTileMode,
        scale_x: f32,
        scale_y: f32,
        offset_x: f32,
        offset_y: f32,
        rotation_deg: f32,
    },
    Sksl(EvaluatedSkslShader),
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluatedSourceRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluatedSpriteSheet {
    pub cols: u32,
    pub rows: u32,
    pub cell_index: u32,
}

#[derive(Debug, Clone)]
pub struct EvaluatedTextRun {
    pub text: String,
    pub font_family: String,
    pub font_size: f32,
    pub font_weight: i32,
    pub color: ColorRgba,
    pub letter_spacing: f32,
    pub stroke: Option<EvaluatedStroke>,
}

#[derive(Debug, Clone)]
pub enum EvaluatedLayerKind {
    Group {
        children: Vec<EvaluatedLayer>,
    },
    Rect {
        width: f32,
        height: f32,
        radius: f32,
        fill: Option<EvaluatedFill>,
        stroke: Option<EvaluatedStroke>,
    },
    Circle {
        radius: f32,
        fill: Option<EvaluatedFill>,
        stroke: Option<EvaluatedStroke>,
    },
    Polygon {
        points: Vec<Point2>,
        closed: bool,
        trim_start: f32,
        trim_end: f32,
        trim_offset: f32,
        fill: Option<EvaluatedFill>,
        stroke: Option<EvaluatedStroke>,
    },
    Path {
        d: String,
        trim_start: f32,
        trim_end: f32,
        trim_offset: f32,
        fill: Option<EvaluatedFill>,
        stroke: Option<EvaluatedStroke>,
    },
    Text {
        text: String,
        runs: Vec<EvaluatedTextRun>,
        max_width: Option<f32>,
        line_height: Option<f32>,
        font_family: String,
        font_size: f32,
        font_weight: i32,
        color: ColorRgba,
        align: TextAlign,
        letter_spacing: f32,
        stroke: Option<EvaluatedStroke>,
        shadow: Option<EvaluatedShadow>,
        max_lines: Option<usize>,
    },
    Image {
        asset_id: String,
        width: f32,
        height: f32,
        fit: FitMode,
        radius: f32,
        src_rect: Option<EvaluatedSourceRect>,
        sprite_sheet: Option<EvaluatedSpriteSheet>,
    },
    ImageSequence {
        asset_id: String,
        width: f32,
        height: f32,
        fit: FitMode,
        radius: f32,
        frame_index: Option<usize>,
        src_rect: Option<EvaluatedSourceRect>,
    },
    Video {
        asset_id: String,
        width: f32,
        height: f32,
        fit: FitMode,
        radius: f32,
        source_time_sec: f64,
        overflow: VideoOverflow,
    },
}

#[derive(Debug, Clone)]
pub struct EvaluatedLayer {
    pub id: String,
    pub cache_key: Option<String>,
    pub transform: EvaluatedTransform,
    pub blend_mode: BlendMode,
    pub blur_sigma: f32,
    pub shadow: Option<EvaluatedShadow>,
    pub color_adjust: Option<EvaluatedColorAdjust>,
    pub outline: Option<EvaluatedOutline>,
    pub shader: Option<EvaluatedSkslShader>,
    pub clip: Option<EvaluatedClip>,
    pub matte: Option<EvaluatedMatte>,
    pub kind: EvaluatedLayerKind,
}

#[derive(Debug, Clone)]
pub struct EvaluatedFrame {
    pub frame: u32,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub background: Option<ColorRgba>,
    pub layers: Vec<EvaluatedLayer>,
}

pub fn eval_number(spec: &AnimatedNumber, local_frame: u32, fps: f64) -> f64 {
    match spec {
        AnimatedNumber::Constant { value } => *value,
        AnimatedNumber::Interpolate {
            input_range,
            output_range,
            easing,
            extrapolate_left,
            extrapolate_right,
        } => interpolate(
            local_frame as f64,
            input_range,
            output_range,
            *easing,
            *extrapolate_left,
            *extrapolate_right,
        )
        .unwrap_or(0.0),
        AnimatedNumber::Spring {
            from,
            to,
            delay,
            config,
        } => spring(local_frame as f64, fps, *from, *to, *delay, *config).unwrap_or(*from),
        AnimatedNumber::Samples { values } => {
            if values.is_empty() {
                0.0
            } else {
                let idx = (local_frame as usize).min(values.len() - 1);
                values[idx]
            }
        }
    }
}

pub fn eval_color(spec: &AnimatedColor, local_frame: u32) -> ColorRgba {
    match spec {
        AnimatedColor::Solid { color } => *color,
        AnimatedColor::Keyframes {
            frames,
            colors,
            easing,
        } => {
            if frames.is_empty() || colors.is_empty() {
                return ColorRgba::TRANSPARENT;
            }
            let f = local_frame as f64;
            if f <= frames[0] {
                return colors[0];
            }
            let last = frames.len() - 1;
            if f >= frames[last] {
                return colors[last];
            }
            for i in 0..last {
                if f >= frames[i] && f <= frames[i + 1] {
                    let t = easing.apply((f - frames[i]) / (frames[i + 1] - frames[i]));
                    return colors[i].lerp(colors[i + 1], t);
                }
            }
            colors[last]
        }
        AnimatedColor::Samples { colors } => {
            if colors.is_empty() {
                ColorRgba::TRANSPARENT
            } else {
                colors[(local_frame as usize).min(colors.len() - 1)]
            }
        }
    }
}

pub fn eval_string(spec: &AnimatedString, local_frame: u32) -> String {
    match spec {
        AnimatedString::Static { value } => value.clone(),
        AnimatedString::Samples { values } => {
            if values.is_empty() {
                String::new()
            } else {
                values[(local_frame as usize).min(values.len() - 1)].clone()
            }
        }
    }
}

fn eval_gradient_stops(stops: &[GradientStop], local_frame: u32, fps: f64) -> Vec<EvaluatedGradientStop> {
    stops
        .iter()
        .map(|s| EvaluatedGradientStop {
            offset: (eval_number(&s.offset, local_frame, fps) as f32).clamp(0.0, 1.0),
            color: eval_color(&s.color, local_frame),
        })
        .collect()
}

fn eval_sksl(spec: &SkslShaderSpec, local_frame: u32, fps: f64) -> EvaluatedSkslShader {
    let mut uniforms: Vec<(String, EvaluatedShaderUniform)> = spec
        .uniforms
        .iter()
        .map(|(k, v)| {
            let ev = match v {
                ShaderUniformValue::Float { value } => {
                    EvaluatedShaderUniform::Float(eval_number(value, local_frame, fps) as f32)
                }
                ShaderUniformValue::Vec2 { x, y } => EvaluatedShaderUniform::Vec2([
                    eval_number(x, local_frame, fps) as f32,
                    eval_number(y, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Vec3 { x, y, z } => EvaluatedShaderUniform::Vec3([
                    eval_number(x, local_frame, fps) as f32,
                    eval_number(y, local_frame, fps) as f32,
                    eval_number(z, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Vec4 { x, y, z, w } => EvaluatedShaderUniform::Vec4([
                    eval_number(x, local_frame, fps) as f32,
                    eval_number(y, local_frame, fps) as f32,
                    eval_number(z, local_frame, fps) as f32,
                    eval_number(w, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Color { value } => {
                    let c = eval_color(value, local_frame);
                    EvaluatedShaderUniform::Vec4([
                        (c.r as f32) / 255.0,
                        (c.g as f32) / 255.0,
                        (c.b as f32) / 255.0,
                        (c.a as f32) / 255.0,
                    ])
                }
                ShaderUniformValue::Int { value } => EvaluatedShaderUniform::Int(*value),
            };
            (k.clone(), ev)
        })
        .collect();
    uniforms.sort_by(|a, b| a.0.cmp(&b.0));

    let mut image_uniforms: Vec<(String, String)> = spec
        .image_uniforms
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    image_uniforms.sort_by(|a, b| a.0.cmp(&b.0));

    EvaluatedSkslShader {
        sksl: spec.sksl.clone(),
        child_name: spec.child_name.clone(),
        sample_radius: spec.sample_radius.max(0.0),
        uniforms,
        image_uniforms,
    }
}

fn eval_fill(fill: &Option<PaintFill>, local_frame: u32, fps: f64) -> Option<EvaluatedFill> {
    fill.as_ref().map(|f| match f {
        PaintFill::Solid { color } => EvaluatedFill::Solid(eval_color(color, local_frame)),
        PaintFill::LinearGradient { x0, y0, x1, y1, stops } => EvaluatedFill::LinearGradient {
            x0: eval_number(x0, local_frame, fps) as f32,
            y0: eval_number(y0, local_frame, fps) as f32,
            x1: eval_number(x1, local_frame, fps) as f32,
            y1: eval_number(y1, local_frame, fps) as f32,
            stops: eval_gradient_stops(stops, local_frame, fps),
        },
        PaintFill::RadialGradient { cx, cy, radius, stops } => EvaluatedFill::RadialGradient {
            cx: eval_number(cx, local_frame, fps) as f32,
            cy: eval_number(cy, local_frame, fps) as f32,
            radius: eval_number(radius, local_frame, fps).max(0.0) as f32,
            stops: eval_gradient_stops(stops, local_frame, fps),
        },
        PaintFill::SweepGradient { cx, cy, stops } => EvaluatedFill::SweepGradient {
            cx: eval_number(cx, local_frame, fps) as f32,
            cy: eval_number(cy, local_frame, fps) as f32,
            stops: eval_gradient_stops(stops, local_frame, fps),
        },
        PaintFill::ImagePattern {
            asset_id,
            tile_x,
            tile_y,
            scale_x,
            scale_y,
            offset_x,
            offset_y,
            rotation_deg,
        } => EvaluatedFill::ImagePattern {
            asset_id: asset_id.clone(),
            tile_x: *tile_x,
            tile_y: *tile_y,
            scale_x: eval_number(scale_x, local_frame, fps) as f32,
            scale_y: eval_number(scale_y, local_frame, fps) as f32,
            offset_x: eval_number(offset_x, local_frame, fps) as f32,
            offset_y: eval_number(offset_y, local_frame, fps) as f32,
            rotation_deg: eval_number(rotation_deg, local_frame, fps) as f32,
        },
        PaintFill::Sksl(spec) => EvaluatedFill::Sksl(eval_sksl(spec, local_frame, fps)),
    })
}

fn eval_stroke(stroke: &Option<StrokeSpec>, local_frame: u32, fps: f64) -> Option<EvaluatedStroke> {
    stroke.as_ref().map(|s| EvaluatedStroke {
        color: eval_color(&s.color, local_frame),
        width: eval_number(&s.width, local_frame, fps).max(0.0) as f32,
        cap: s.cap,
        join: s.join,
        dash: s.dash.clone(),
        dash_offset: eval_number(&s.dash_offset, local_frame, fps) as f32,
    })
}

fn eval_shadow(shadow: &Option<DropShadowSpec>, local_frame: u32, fps: f64) -> Option<EvaluatedShadow> {
    shadow.as_ref().map(|sh| EvaluatedShadow {
        offset_x: eval_number(&sh.offset_x, local_frame, fps) as f32,
        offset_y: eval_number(&sh.offset_y, local_frame, fps) as f32,
        blur: eval_number(&sh.blur, local_frame, fps).max(0.0) as f32,
        color: eval_color(&sh.color, local_frame),
    })
}

fn eval_clip(clip: &Option<ClipSpec>, local_frame: u32, fps: f64) -> Option<EvaluatedClip> {
    clip.as_ref().map(|c| match c {
        ClipSpec::Rect {
            x,
            y,
            width,
            height,
            radius,
            invert,
        } => EvaluatedClip::Rect {
            x: eval_number(x, local_frame, fps) as f32,
            y: eval_number(y, local_frame, fps) as f32,
            width: eval_number(width, local_frame, fps).max(0.0) as f32,
            height: eval_number(height, local_frame, fps).max(0.0) as f32,
            radius: eval_number(radius, local_frame, fps).max(0.0) as f32,
            invert: *invert,
        },
        ClipSpec::Circle {
            cx,
            cy,
            radius,
            invert,
        } => EvaluatedClip::Circle {
            cx: eval_number(cx, local_frame, fps) as f32,
            cy: eval_number(cy, local_frame, fps) as f32,
            radius: eval_number(radius, local_frame, fps).max(0.0) as f32,
            invert: *invert,
        },
        ClipSpec::SvgPath { d, invert } => EvaluatedClip::SvgPath {
            d: eval_string(d, local_frame),
            invert: *invert,
        },
    })
}

fn eval_source_rect(src: &Option<SourceRectSpec>, local_frame: u32, fps: f64) -> Option<EvaluatedSourceRect> {
    src.as_ref().map(|r| EvaluatedSourceRect {
        x: eval_number(&r.x, local_frame, fps) as f32,
        y: eval_number(&r.y, local_frame, fps) as f32,
        width: eval_number(&r.width, local_frame, fps).max(0.0) as f32,
        height: eval_number(&r.height, local_frame, fps).max(0.0) as f32,
    })
}

fn resolve_sequence_frame_index(raw_idx: i64, total: usize, overflow: VideoOverflow) -> Option<usize> {
    if total == 0 {
        return None;
    }
    let total_i = total as i64;
    match overflow {
        VideoOverflow::Hold => Some(raw_idx.clamp(0, total_i - 1) as usize),
        VideoOverflow::Loop => Some(raw_idx.rem_euclid(total_i) as usize),
        VideoOverflow::Transparent => {
            if raw_idx >= 0 && raw_idx < total_i {
                Some(raw_idx as usize)
            } else {
                None
            }
        }
    }
}

fn eval_layer(
    layer: &LayerNode,
    global_frame: u32,
    fps: f64,
    sequences: &[ImageSequenceAsset],
) -> Option<EvaluatedLayer> {
    if !layer.visible {
        return None;
    }
    if global_frame < layer.from || global_frame >= layer.from.saturating_add(layer.duration) {
        return None;
    }
    let lf = global_frame - layer.from;
    let opacity = eval_number(&layer.transform.opacity, lf, fps).clamp(0.0, 1.0) as f32;
    if opacity <= 0.0001 {
        return None;
    }

    let corner_pin = layer.transform.corner_pin.as_ref().map(|cp| EvaluatedCornerPin {
        src: cp.src.clone(),
        dst: [
            Point2 {
                x: eval_number(&cp.dst[0].x, lf, fps) as f32,
                y: eval_number(&cp.dst[0].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number(&cp.dst[1].x, lf, fps) as f32,
                y: eval_number(&cp.dst[1].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number(&cp.dst[2].x, lf, fps) as f32,
                y: eval_number(&cp.dst[2].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number(&cp.dst[3].x, lf, fps) as f32,
                y: eval_number(&cp.dst[3].y, lf, fps) as f32,
            },
        ],
    });

    let transform = EvaluatedTransform {
        x: eval_number(&layer.transform.x, lf, fps) as f32,
        y: eval_number(&layer.transform.y, lf, fps) as f32,
        z: eval_number(&layer.transform.z, lf, fps) as f32,
        scale_x: eval_number(&layer.transform.scale_x, lf, fps) as f32,
        scale_y: eval_number(&layer.transform.scale_y, lf, fps) as f32,
        skew_x_deg: eval_number(&layer.transform.skew_x_deg, lf, fps) as f32,
        skew_y_deg: eval_number(&layer.transform.skew_y_deg, lf, fps) as f32,
        rotation_deg: eval_number(&layer.transform.rotation_deg, lf, fps) as f32,
        rotate_x_deg: eval_number(&layer.transform.rotate_x_deg, lf, fps) as f32,
        rotate_y_deg: eval_number(&layer.transform.rotate_y_deg, lf, fps) as f32,
        perspective: eval_number(&layer.transform.perspective, lf, fps).max(0.0) as f32,
        anchor_x: eval_number(&layer.transform.anchor_x, lf, fps) as f32,
        anchor_y: eval_number(&layer.transform.anchor_y, lf, fps) as f32,
        opacity,
        corner_pin,
    };

    let (blur_sigma, shadow, color_adjust, outline, shader) = match &layer.filter {
        Some(f) => {
            let ca = f.color_adjust.as_ref().map(|c| EvaluatedColorAdjust {
                brightness: eval_number(&c.brightness, lf, fps) as f32,
                contrast: eval_number(&c.contrast, lf, fps) as f32,
                saturation: eval_number(&c.saturation, lf, fps) as f32,
                hue_rotate_deg: eval_number(&c.hue_rotate_deg, lf, fps) as f32,
                exposure: eval_number(&c.exposure, lf, fps) as f32,
                matrix: c.matrix,
            });
            let ol = f.outline.as_ref().and_then(|o| {
                let w = eval_number(&o.width, lf, fps).max(0.0) as f32;
                if w <= 0.01 {
                    None
                } else {
                    Some(EvaluatedOutline {
                        width: w,
                        color: eval_color(&o.color, lf),
                        blur: eval_number(&o.blur, lf, fps).max(0.0) as f32,
                    })
                }
            });
            let sh = f.shader.as_ref().map(|s| eval_sksl(s, lf, fps));
            (
                eval_number(&f.blur_sigma, lf, fps).max(0.0) as f32,
                eval_shadow(&f.shadow, lf, fps),
                ca.filter(|c| !c.is_identity()),
                ol,
                sh,
            )
        }
        None => (0.0, None, None, None, None),
    };

    let matte = layer.matte.as_ref().map(|m| EvaluatedMatte {
        mode: m.mode,
        layer: eval_layer(&m.layer, global_frame, fps, sequences).map(Box::new),
    });

    let kind = match &layer.kind {
        LayerKind::Group { children } => EvaluatedLayerKind::Group {
            children: children
                .iter()
                .filter_map(|ch| eval_layer(ch, global_frame, fps, sequences))
                .collect(),
        },
        LayerKind::Rect {
            width,
            height,
            radius,
            fill,
            stroke,
        } => EvaluatedLayerKind::Rect {
            width: eval_number(width, lf, fps).max(0.0) as f32,
            height: eval_number(height, lf, fps).max(0.0) as f32,
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
            fill: eval_fill(fill, lf, fps),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Circle { radius, fill, stroke } => EvaluatedLayerKind::Circle {
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
            fill: eval_fill(fill, lf, fps),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Polygon {
            points,
            closed,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
        } => EvaluatedLayerKind::Polygon {
            points: points
                .iter()
                .map(|p| Point2 {
                    x: eval_number(&p.x, lf, fps) as f32,
                    y: eval_number(&p.y, lf, fps) as f32,
                })
                .collect(),
            closed: *closed,
            trim_start: (eval_number(trim_start, lf, fps) as f32).clamp(0.0, 1.0),
            trim_end: (eval_number(trim_end, lf, fps) as f32).clamp(0.0, 1.0),
            trim_offset: eval_number(trim_offset, lf, fps) as f32,
            fill: eval_fill(fill, lf, fps),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Path {
            d,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
        } => EvaluatedLayerKind::Path {
            d: eval_string(d, lf),
            trim_start: (eval_number(trim_start, lf, fps) as f32).clamp(0.0, 1.0),
            trim_end: (eval_number(trim_end, lf, fps) as f32).clamp(0.0, 1.0),
            trim_offset: eval_number(trim_offset, lf, fps) as f32,
            fill: eval_fill(fill, lf, fps),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Text {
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
        } => EvaluatedLayerKind::Text {
            text: eval_string(text, lf),
            runs: runs
                .iter()
                .map(|r| EvaluatedTextRun {
                    text: eval_string(&r.text, lf),
                    font_family: r.font_family.clone(),
                    font_size: r.font_size,
                    font_weight: r.font_weight,
                    color: eval_color(&r.color, lf),
                    letter_spacing: r.letter_spacing,
                    stroke: eval_stroke(&r.stroke, lf, fps),
                })
                .collect(),
            max_width: *max_width,
            line_height: *line_height,
            font_family: font_family.clone(),
            font_size: *font_size,
            font_weight: *font_weight,
            color: eval_color(color, lf),
            align: *align,
            letter_spacing: *letter_spacing,
            stroke: eval_stroke(stroke, lf, fps),
            shadow: eval_shadow(shadow, lf, fps),
            max_lines: *max_lines,
        },
        LayerKind::Image {
            asset_id,
            width,
            height,
            fit,
            radius,
            src_rect,
            sprite_sheet,
        } => EvaluatedLayerKind::Image {
            asset_id: asset_id.clone(),
            width: eval_number(width, lf, fps).max(0.0) as f32,
            height: eval_number(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
            src_rect: eval_source_rect(src_rect, lf, fps),
            sprite_sheet: sprite_sheet.as_ref().map(|ss| {
                let cols = ss.cols.max(1);
                let rows = ss.rows.max(1);
                let max_cells = cols.saturating_mul(rows).max(1);
                let idx = (eval_number(&ss.cell_index, lf, fps).floor().max(0.0) as u32)
                    .min(max_cells - 1);
                EvaluatedSpriteSheet {
                    cols,
                    rows,
                    cell_index: idx,
                }
            }),
        },
        LayerKind::ImageSequence {
            asset_id,
            width,
            height,
            fit,
            radius,
            fps: seq_fps,
            frame_index,
            overflow,
            src_rect,
        } => {
            let total = sequences
                .iter()
                .find(|s| s.id == *asset_id)
                .map(|s| s.frame_count())
                .unwrap_or(0);
            let raw_idx = match frame_index {
                Some(anim_idx) => eval_number(anim_idx, lf, fps).floor() as i64,
                None => {
                    let eff_fps = seq_fps.unwrap_or(fps);
                    (((lf as f64) / fps) * eff_fps).floor() as i64
                }
            };
            EvaluatedLayerKind::ImageSequence {
                asset_id: asset_id.clone(),
                width: eval_number(width, lf, fps).max(0.0) as f32,
                height: eval_number(height, lf, fps).max(0.0) as f32,
                fit: *fit,
                radius: eval_number(radius, lf, fps).max(0.0) as f32,
                frame_index: resolve_sequence_frame_index(raw_idx, total, *overflow),
                src_rect: eval_source_rect(src_rect, lf, fps),
            }
        }
        LayerKind::Video {
            asset_id,
            width,
            height,
            fit,
            radius,
            trim_start_sec,
            playback_rate,
            overflow,
            ..
        } => EvaluatedLayerKind::Video {
            asset_id: asset_id.clone(),
            width: eval_number(width, lf, fps).max(0.0) as f32,
            height: eval_number(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
            source_time_sec: *trim_start_sec + ((lf as f64) / fps) * *playback_rate,
            overflow: *overflow,
        },
    };

    Some(EvaluatedLayer {
        id: layer.id.clone(),
        cache_key: layer.cache_key.clone(),
        transform,
        blend_mode: layer.blend_mode,
        blur_sigma,
        shadow,
        color_adjust,
        outline,
        shader,
        clip: eval_clip(&layer.clip, lf, fps),
        matte,
        kind,
    })
}

pub fn evaluate_frame(scene: &SceneDocument, frame: u32) -> EvaluatedFrame {
    let layers = scene
        .layers
        .iter()
        .filter_map(|l| eval_layer(l, frame, scene.fps, &scene.image_sequences))
        .collect();
    EvaluatedFrame {
        frame,
        fps: scene.fps,
        width: scene.width,
        height: scene.height,
        background: scene.background,
        layers,
    }
}

/// Unique lookup key for a decoded video frame, distinguishing multiple instances of the
/// same `asset_id` when they are positioned at different timestamps or overflow policies.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VideoFrameKey {
    pub asset_id: String,
    pub time_us: i64,
    pub overflow: VideoOverflow,
}

impl VideoFrameKey {
    pub fn new(asset_id: impl Into<String>, source_time_sec: f64, overflow: VideoOverflow) -> Self {
        Self {
            asset_id: asset_id.into(),
            time_us: (source_time_sec.max(0.0) * 1_000_000.0).round() as i64,
            overflow,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoFrameRequest {
    pub stream_key: String,
    pub key: VideoFrameKey,
    pub source_time_sec: f64,
}

/// Collects all video layer demands required to draw a frame, preserving per-layer stream cursors.
pub fn collect_video_requests(eval: &EvaluatedFrame) -> Vec<VideoFrameRequest> {
    fn walk(layers: &[EvaluatedLayer], out: &mut Vec<VideoFrameRequest>) {
        for l in layers {
            if let Some(m) = &l.matte {
                if let Some(ml) = &m.layer {
                    walk(std::slice::from_ref(ml.as_ref()), out);
                }
            }
            match &l.kind {
                EvaluatedLayerKind::Video {
                    asset_id,
                    source_time_sec,
                    overflow,
                    ..
                } => out.push(VideoFrameRequest {
                    stream_key: l.id.clone(),
                    key: VideoFrameKey::new(asset_id.clone(), *source_time_sec, *overflow),
                    source_time_sec: *source_time_sec,
                }),
                EvaluatedLayerKind::Group { children } => walk(children, out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(&eval.layers, &mut out);
    out
}

/// Collects synthetic AudioTracks derived from Video layers that have `include_audio = true`.
pub fn collect_effective_audio_tracks(scene: &SceneDocument) -> Vec<AudioTrack> {
    let mut tracks = scene.audio_tracks.clone();
    let video_paths: std::collections::HashMap<&str, &str> = scene
        .videos
        .iter()
        .map(|v| (v.id.as_str(), v.path.as_str()))
        .collect();

    fn walk(
        layers: &[LayerNode],
        fps: f64,
        video_paths: &std::collections::HashMap<&str, &str>,
        out: &mut Vec<AudioTrack>,
    ) {
        for l in layers {
            if !l.visible {
                continue;
            }
            match &l.kind {
                LayerKind::Video {
                    asset_id,
                    trim_start_sec,
                    playback_rate,
                    overflow,
                    include_audio,
                    audio_volume,
                    ..
                } if *include_audio => {
                    if let Some(&path) = video_paths.get(asset_id.as_str()) {
                        out.push(AudioTrack {
                            path: path.to_string(),
                            start_frame: l.from,
                            volume: *audio_volume,
                            trim_start_sec: *trim_start_sec,
                            duration_sec: Some((l.duration as f64) / fps),
                            fade_in_sec: 0.0,
                            fade_out_sec: 0.0,
                            playback_rate: *playback_rate,
                            loop_audio: *overflow == VideoOverflow::Loop,
                        });
                    }
                }
                LayerKind::Group { children } => walk(children, fps, video_paths, out),
                _ => {}
            }
        }
    }
    walk(&scene.layers, scene.fps, &video_paths, &mut tracks);
    tracks
}
