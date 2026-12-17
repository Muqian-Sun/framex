//! Pure deterministic per-frame scene evaluation.

use std::collections::HashSet;

use crate::motion::{interpolate, spring};
use crate::scene::*;

#[derive(Debug, Clone)]
pub struct EvaluatedCamera {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub zoom: f32,
    pub rotation_deg: f32,
    pub rotate_x_deg: f32,
    pub rotate_y_deg: f32,
    pub perspective: f32,
    pub pivot_x: f32,
    pub pivot_y: f32,
    pub look_at: Option<Point3>,
    pub fov_deg: Option<f32>,
    pub focus_z: f32,
    pub aperture: f32,
    pub max_dof_blur: f32,
}

#[derive(Debug, Clone)]
pub struct EvaluatedLight25d {
    pub direction: Point3,
    pub ambient: f32,
    pub diffuse: f32,
    pub specular: f32,
    pub shininess: f32,
    pub color: ColorRgba,
}

#[derive(Debug, Clone)]
pub enum EvaluatedMeshWarpMode {
    CoonsPatch {
        cubics: [Point2; 12],
        colors: Option<[ColorRgba; 4]>,
        tex_coords: Option<[Point2; 4]>,
    },
    Grid {
        cols: u32,
        rows: u32,
        points: Vec<Point2>,
        colors: Option<Vec<ColorRgba>>,
    },
}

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
    pub anchor_z: f32,
    pub opacity: f32,
    pub backface_culling: bool,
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
pub struct EvaluatedCamera3d {
    pub position: Point3,
    pub target: Point3,
    pub up: Point3,
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
}

#[derive(Debug, Clone)]
pub enum EvaluatedLight3d {
    Directional {
        direction: Point3,
        color: ColorRgba,
        intensity: f32,
    },
    Point {
        position: Point3,
        color: ColorRgba,
        intensity: f32,
        range: f32,
    },
}

#[derive(Debug, Clone)]
pub struct EvaluatedTransform3d {
    pub position: Point3,
    pub rotation_deg: Point3,
    pub scale: Point3,
    pub pivot: Point3,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EvaluatedTexture3d {
    Image(String),
    Video {
        key: VideoFrameKey,
        source_time_us: i64,
    },
}

impl EvaluatedTexture3d {
    pub fn source_time_sec(&self) -> f64 {
        match self {
            Self::Image(_) => 0.0,
            Self::Video { source_time_us, .. } => (*source_time_us as f64) / 1_000_000.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatedMaterial3d {
    pub base_color: ColorRgba,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: ColorRgba,
    pub emissive_intensity: f32,
    pub opacity: f32,
    pub double_sided: bool,
    pub texture: Option<EvaluatedTexture3d>,
    pub uv_scale: [f32; 2],
}

#[derive(Debug, Clone)]
pub enum EvaluatedGeometry3d {
    Box {
        width: f32,
        height: f32,
        depth: f32,
        radius: f32,
    },
    Sphere {
        radius: f32,
        sectors: u32,
        stacks: u32,
    },
    Cylinder {
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        sectors: u32,
    },
    Torus {
        radius: f32,
        tube_radius: f32,
        radial_segments: u32,
        tubular_segments: u32,
    },
    Plane {
        width: f32,
        height: f32,
    },
    Extrude {
        d: String,
        depth: f32,
        bevel: f32,
        center: bool,
        curve_scale: f32,
    },
}

#[derive(Debug, Clone)]
pub enum EvaluatedNode3dKind {
    Group,
    Mesh {
        geometry: EvaluatedGeometry3d,
        material: EvaluatedMaterial3d,
        front_material: Option<EvaluatedMaterial3d>,
    },
    Model {
        asset_id: String,
        animation_index: Option<usize>,
        animation_time_sec: f64,
        loop_animation: bool,
        material_override: Option<EvaluatedMaterial3d>,
    },
}

#[derive(Debug, Clone)]
pub struct EvaluatedNode3d {
    pub id: String,
    pub transform: EvaluatedTransform3d,
    pub kind: EvaluatedNode3dKind,
    pub children: Vec<EvaluatedNode3d>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedScene3d {
    pub width: f32,
    pub height: f32,
    pub camera: EvaluatedCamera3d,
    pub ambient_color: ColorRgba,
    pub ambient_intensity: f32,
    pub environment_intensity: f32,
    pub lights: Vec<EvaluatedLight3d>,
    pub contact_shadow: Option<ContactShadowSpec>,
    pub msaa: u32,
    pub nodes: Vec<EvaluatedNode3d>,
}

#[derive(Debug, Clone)]
pub enum EvaluatedLayerKind {
    Group {
        children: Vec<EvaluatedLayer>,
        preserve_3d: bool,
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
    MeshWarp {
        asset_id: Option<String>,
        src_rect: Option<EvaluatedSourceRect>,
        fill: Option<EvaluatedFill>,
        color_blend_mode: BlendMode,
        mesh: EvaluatedMeshWarpMode,
    },
    Lottie {
        asset_id: String,
        width: f32,
        height: f32,
        fit: FitMode,
        radius: f32,
        source_time_sec: f64,
        explicit_frame: Option<f32>,
        overflow: VideoOverflow,
    },
    Scene3d(Box<EvaluatedScene3d>),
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
    pub receive_light: bool,
    pub kind: EvaluatedLayerKind,
}

#[derive(Debug, Clone)]
pub struct EvaluatedFrame {
    pub frame: u32,
    /// Exact fractional frame time (equals `frame as f64` outside motion blur sub-frames).
    pub frame_time: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub background: Option<ColorRgba>,
    pub camera: Option<EvaluatedCamera>,
    pub preserve_3d: bool,
    pub light_25d: Option<EvaluatedLight25d>,
    pub layers: Vec<EvaluatedLayer>,
}

pub fn eval_number(spec: &AnimatedNumber, local_frame: u32, fps: f64) -> f64 {
    eval_number_at(spec, local_frame as f64, fps)
}

pub fn eval_number_at(spec: &AnimatedNumber, local_frame: f64, fps: f64) -> f64 {
    match spec {
        AnimatedNumber::Constant { value } => *value,
        AnimatedNumber::Interpolate {
            input_range,
            output_range,
            easing,
            extrapolate_left,
            extrapolate_right,
        } => interpolate(
            local_frame,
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
        } => spring(local_frame, fps, *from, *to, *delay, *config).unwrap_or(*from),
        AnimatedNumber::Samples { values } => {
            if values.is_empty() {
                0.0
            } else {
                let max_idx = (values.len() - 1) as f64;
                let clamped = local_frame.clamp(0.0, max_idx);
                let lo = clamped.floor() as usize;
                let hi = (lo + 1).min(values.len() - 1);
                let frac = clamped - (lo as f64);
                values[lo] + (values[hi] - values[lo]) * frac
            }
        }
    }
}

pub fn eval_color(spec: &AnimatedColor, local_frame: u32) -> ColorRgba {
    eval_color_at(spec, local_frame as f64)
}

pub fn eval_color_at(spec: &AnimatedColor, local_frame: f64) -> ColorRgba {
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
            let f = local_frame;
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
                let max_idx = (colors.len() - 1) as f64;
                let clamped = local_frame.clamp(0.0, max_idx);
                let lo = clamped.floor() as usize;
                let hi = (lo + 1).min(colors.len() - 1);
                let frac = clamped - (lo as f64);
                if frac <= 1e-6 || lo == hi {
                    colors[lo]
                } else {
                    colors[lo].lerp(colors[hi], frac)
                }
            }
        }
    }
}

pub fn eval_string(spec: &AnimatedString, local_frame: u32) -> String {
    eval_string_at(spec, local_frame as f64)
}

pub fn eval_string_at(spec: &AnimatedString, local_frame: f64) -> String {
    match spec {
        AnimatedString::Static { value } => value.clone(),
        AnimatedString::Samples { values } => {
            if values.is_empty() {
                String::new()
            } else {
                let idx = (local_frame.floor().max(0.0) as usize).min(values.len() - 1);
                values[idx].clone()
            }
        }
    }
}

fn eval_gradient_stops(stops: &[GradientStop], local_frame: f64, fps: f64) -> Vec<EvaluatedGradientStop> {
    stops
        .iter()
        .map(|s| EvaluatedGradientStop {
            offset: (eval_number_at(&s.offset, local_frame, fps) as f32).clamp(0.0, 1.0),
            color: eval_color_at(&s.color, local_frame),
        })
        .collect()
}

fn eval_sksl(spec: &SkslShaderSpec, local_frame: f64, fps: f64) -> EvaluatedSkslShader {
    let mut uniforms: Vec<(String, EvaluatedShaderUniform)> = spec
        .uniforms
        .iter()
        .map(|(k, v)| {
            let ev = match v {
                ShaderUniformValue::Float { value } => {
                    EvaluatedShaderUniform::Float(eval_number_at(value, local_frame, fps) as f32)
                }
                ShaderUniformValue::Vec2 { x, y } => EvaluatedShaderUniform::Vec2([
                    eval_number_at(x, local_frame, fps) as f32,
                    eval_number_at(y, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Vec3 { x, y, z } => EvaluatedShaderUniform::Vec3([
                    eval_number_at(x, local_frame, fps) as f32,
                    eval_number_at(y, local_frame, fps) as f32,
                    eval_number_at(z, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Vec4 { x, y, z, w } => EvaluatedShaderUniform::Vec4([
                    eval_number_at(x, local_frame, fps) as f32,
                    eval_number_at(y, local_frame, fps) as f32,
                    eval_number_at(z, local_frame, fps) as f32,
                    eval_number_at(w, local_frame, fps) as f32,
                ]),
                ShaderUniformValue::Color { value } => {
                    let c = eval_color_at(value, local_frame);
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

fn eval_fill(fill: &Option<PaintFill>, local_frame: f64, fps: f64) -> Option<EvaluatedFill> {
    fill.as_ref().map(|f| match f {
        PaintFill::Solid { color } => EvaluatedFill::Solid(eval_color_at(color, local_frame)),
        PaintFill::LinearGradient { x0, y0, x1, y1, stops } => EvaluatedFill::LinearGradient {
            x0: eval_number_at(x0, local_frame, fps) as f32,
            y0: eval_number_at(y0, local_frame, fps) as f32,
            x1: eval_number_at(x1, local_frame, fps) as f32,
            y1: eval_number_at(y1, local_frame, fps) as f32,
            stops: eval_gradient_stops(stops, local_frame, fps),
        },
        PaintFill::RadialGradient { cx, cy, radius, stops } => EvaluatedFill::RadialGradient {
            cx: eval_number_at(cx, local_frame, fps) as f32,
            cy: eval_number_at(cy, local_frame, fps) as f32,
            radius: eval_number_at(radius, local_frame, fps).max(0.0) as f32,
            stops: eval_gradient_stops(stops, local_frame, fps),
        },
        PaintFill::SweepGradient { cx, cy, stops } => EvaluatedFill::SweepGradient {
            cx: eval_number_at(cx, local_frame, fps) as f32,
            cy: eval_number_at(cy, local_frame, fps) as f32,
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
            scale_x: eval_number_at(scale_x, local_frame, fps) as f32,
            scale_y: eval_number_at(scale_y, local_frame, fps) as f32,
            offset_x: eval_number_at(offset_x, local_frame, fps) as f32,
            offset_y: eval_number_at(offset_y, local_frame, fps) as f32,
            rotation_deg: eval_number_at(rotation_deg, local_frame, fps) as f32,
        },
        PaintFill::Sksl(spec) => EvaluatedFill::Sksl(eval_sksl(spec, local_frame, fps)),
    })
}

fn eval_stroke(stroke: &Option<StrokeSpec>, local_frame: f64, fps: f64) -> Option<EvaluatedStroke> {
    stroke.as_ref().map(|s| EvaluatedStroke {
        color: eval_color_at(&s.color, local_frame),
        width: eval_number_at(&s.width, local_frame, fps).max(0.0) as f32,
        cap: s.cap,
        join: s.join,
        dash: s.dash.clone(),
        dash_offset: eval_number_at(&s.dash_offset, local_frame, fps) as f32,
    })
}

fn eval_shadow(shadow: &Option<DropShadowSpec>, local_frame: f64, fps: f64) -> Option<EvaluatedShadow> {
    shadow.as_ref().map(|sh| EvaluatedShadow {
        offset_x: eval_number_at(&sh.offset_x, local_frame, fps) as f32,
        offset_y: eval_number_at(&sh.offset_y, local_frame, fps) as f32,
        blur: eval_number_at(&sh.blur, local_frame, fps).max(0.0) as f32,
        color: eval_color_at(&sh.color, local_frame),
    })
}

fn eval_clip(clip: &Option<ClipSpec>, local_frame: f64, fps: f64) -> Option<EvaluatedClip> {
    clip.as_ref().map(|c| match c {
        ClipSpec::Rect {
            x,
            y,
            width,
            height,
            radius,
            invert,
        } => EvaluatedClip::Rect {
            x: eval_number_at(x, local_frame, fps) as f32,
            y: eval_number_at(y, local_frame, fps) as f32,
            width: eval_number_at(width, local_frame, fps).max(0.0) as f32,
            height: eval_number_at(height, local_frame, fps).max(0.0) as f32,
            radius: eval_number_at(radius, local_frame, fps).max(0.0) as f32,
            invert: *invert,
        },
        ClipSpec::Circle {
            cx,
            cy,
            radius,
            invert,
        } => EvaluatedClip::Circle {
            cx: eval_number_at(cx, local_frame, fps) as f32,
            cy: eval_number_at(cy, local_frame, fps) as f32,
            radius: eval_number_at(radius, local_frame, fps).max(0.0) as f32,
            invert: *invert,
        },
        ClipSpec::SvgPath { d, invert } => EvaluatedClip::SvgPath {
            d: eval_string_at(d, local_frame),
            invert: *invert,
        },
    })
}

fn eval_source_rect(src: &Option<SourceRectSpec>, local_frame: f64, fps: f64) -> Option<EvaluatedSourceRect> {
    src.as_ref().map(|r| EvaluatedSourceRect {
        x: eval_number_at(&r.x, local_frame, fps) as f32,
        y: eval_number_at(&r.y, local_frame, fps) as f32,
        width: eval_number_at(&r.width, local_frame, fps).max(0.0) as f32,
        height: eval_number_at(&r.height, local_frame, fps).max(0.0) as f32,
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

/// Computes the clamped fractional frame timestamp for temporal sample `sample_idx` of `total_samples`.
pub fn compute_subframe_time(
    base_frame: u32,
    sample_idx: u32,
    total_samples: u32,
    mb: MotionBlurSpec,
    total_frames: u32,
) -> f64 {
    let n = total_samples.max(1) as f64;
    let frac = ((sample_idx as f64) + 0.5) / n;
    let t = (base_frame as f64)
        + (mb.shutter_phase / 360.0)
        + frac * (mb.shutter_angle / 360.0);
    let max_f = total_frames.saturating_sub(1) as f64;
    t.clamp(0.0, max_f)
}

/// Returns `true` if the scene has scene-level or any per-layer motion blur configured.
pub fn scene_has_motion_blur(scene: &SceneDocument) -> bool {
    if scene.motion_blur.is_some() {
        return true;
    }
    fn walk(layers: &[LayerNode]) -> bool {
        for l in layers {
            if !l.visible {
                continue;
            }
            if l.motion_blur.is_some() {
                return true;
            }
            if let Some(m) = &l.matte {
                if walk(std::slice::from_ref(m.layer.as_ref())) {
                    return true;
                }
            }
            if let LayerKind::Group { children, .. } = &l.kind {
                if walk(children) {
                    return true;
                }
            }
        }
        false
    }
    walk(&scene.layers)
}

/// Returns the number of temporal sub-frame samples needed for `frame` (`1` = no motion blur).
pub fn frame_motion_blur_samples(scene: &SceneDocument, frame: u32) -> u32 {
    if let Some(mb) = scene.motion_blur {
        return mb.samples.clamp(2, 32);
    }
    fn walk(layers: &[LayerNode], frame: u32) -> u32 {
        let mut best = 1u32;
        for l in layers {
            if !l.visible || frame < l.from || frame >= l.from.saturating_add(l.duration) {
                continue;
            }
            if let Some(mb) = l.motion_blur {
                best = best.max(mb.samples.clamp(2, 32));
            }
            if let Some(m) = &l.matte {
                best = best.max(walk(std::slice::from_ref(m.layer.as_ref()), frame));
            }
            if let LayerKind::Group { children, .. } = &l.kind {
                best = best.max(walk(children, frame));
            }
        }
        best
    }
    walk(&scene.layers, frame)
}

#[derive(Debug, Clone, Copy)]
struct EvalTimeCtx {
    base_frame: u32,
    sample_idx: u32,
    total_samples: u32,
    total_frames: u32,
    fps: f64,
    inherited_mb: Option<MotionBlurSpec>,
}

impl EvalTimeCtx {
    fn effective_time(&self, mb_override: Option<MotionBlurSpec>) -> f64 {
        if self.total_samples <= 1 {
            return self.base_frame as f64;
        }
        match mb_override.or(self.inherited_mb) {
            Some(mb) => compute_subframe_time(
                self.base_frame,
                self.sample_idx,
                self.total_samples,
                mb,
                self.total_frames,
            ),
            None => self.base_frame as f64,
        }
    }
}

fn eval_point3_at(pt: &AnimatedPoint3, t: f64, fps: f64) -> Point3 {
    Point3::new(
        eval_number_at(&pt.x, t, fps) as f32,
        eval_number_at(&pt.y, t, fps) as f32,
        eval_number_at(&pt.z, t, fps) as f32,
    )
}

fn eval_camera(cam: &CameraSpec, t: f64, fps: f64, width: u32, height: u32) -> EvaluatedCamera {
    let pivot_x = cam
        .pivot_x
        .as_ref()
        .map(|p| eval_number_at(p, t, fps) as f32)
        .unwrap_or((width as f32) * 0.5);
    let pivot_y = cam
        .pivot_y
        .as_ref()
        .map(|p| eval_number_at(p, t, fps) as f32)
        .unwrap_or((height as f32) * 0.5);
    EvaluatedCamera {
        x: eval_number_at(&cam.x, t, fps) as f32,
        y: eval_number_at(&cam.y, t, fps) as f32,
        z: eval_number_at(&cam.z, t, fps) as f32,
        zoom: (eval_number_at(&cam.zoom, t, fps) as f32).max(1e-4),
        rotation_deg: eval_number_at(&cam.rotation_deg, t, fps) as f32,
        rotate_x_deg: eval_number_at(&cam.rotate_x_deg, t, fps) as f32,
        rotate_y_deg: eval_number_at(&cam.rotate_y_deg, t, fps) as f32,
        perspective: (eval_number_at(&cam.perspective, t, fps) as f32).max(0.0),
        pivot_x,
        pivot_y,
        look_at: cam.look_at.as_ref().map(|p| eval_point3_at(p, t, fps)),
        fov_deg: cam
            .fov_deg
            .as_ref()
            .map(|f| (eval_number_at(f, t, fps) as f32).clamp(1.0, 179.0)),
        focus_z: eval_number_at(&cam.focus_z, t, fps) as f32,
        aperture: (eval_number_at(&cam.aperture, t, fps) as f32).max(0.0),
        max_dof_blur: cam.max_dof_blur.max(0.0),
    }
}

fn eval_light_25d(light: &Light25dSpec, t: f64, fps: f64) -> EvaluatedLight25d {
    EvaluatedLight25d {
        direction: eval_point3_at(&light.direction, t, fps),
        ambient: eval_number_at(&light.ambient, t, fps).max(0.0) as f32,
        diffuse: eval_number_at(&light.diffuse, t, fps).max(0.0) as f32,
        specular: eval_number_at(&light.specular, t, fps).max(0.0) as f32,
        shininess: eval_number_at(&light.shininess, t, fps).max(1.0) as f32,
        color: eval_color_at(&light.color, t),
    }
}

fn eval_material_3d(
    mat: &Material3dSpec,
    lf: f64,
    fps: f64,
    video_ids: &HashSet<&str>,
) -> EvaluatedMaterial3d {
    let texture = mat.texture_asset_id.as_ref().map(|aid| {
        if video_ids.contains(aid.as_str()) {
            let source_time_sec = (mat.video_trim_start_sec + (lf / fps) * mat.video_playback_rate).max(0.0);
            let source_time_us = (source_time_sec * 1_000_000.0).round() as i64;
            EvaluatedTexture3d::Video {
                key: VideoFrameKey::new(aid.clone(), source_time_sec, mat.video_overflow),
                source_time_us,
            }
        } else {
            EvaluatedTexture3d::Image(aid.clone())
        }
    });
    EvaluatedMaterial3d {
        base_color: eval_color_at(&mat.base_color, lf),
        metallic: eval_number_at(&mat.metallic, lf, fps).clamp(0.0, 1.0) as f32,
        roughness: eval_number_at(&mat.roughness, lf, fps).clamp(0.04, 1.0) as f32,
        emissive: eval_color_at(&mat.emissive, lf),
        emissive_intensity: eval_number_at(&mat.emissive_intensity, lf, fps).max(0.0) as f32,
        opacity: eval_number_at(&mat.opacity, lf, fps).clamp(0.0, 1.0) as f32,
        double_sided: mat.double_sided,
        texture,
        uv_scale: mat.uv_scale,
    }
}

fn eval_node_3d(
    node: &Node3dSpec,
    lf: f64,
    fps: f64,
    video_ids: &HashSet<&str>,
) -> Option<EvaluatedNode3d> {
    if !node.visible {
        return None;
    }
    let transform = EvaluatedTransform3d {
        position: eval_point3_at(&node.transform.position, lf, fps),
        rotation_deg: eval_point3_at(&node.transform.rotation_deg, lf, fps),
        scale: eval_point3_at(&node.transform.scale, lf, fps),
        pivot: eval_point3_at(&node.transform.pivot, lf, fps),
    };
    let kind = match &node.kind {
        Node3dKind::Group => EvaluatedNode3dKind::Group,
        Node3dKind::Mesh {
            geometry,
            material,
            front_material,
        } => {
            let ev_geom = match geometry {
                Geometry3dSpec::Box {
                    width,
                    height,
                    depth,
                    radius,
                } => EvaluatedGeometry3d::Box {
                    width: eval_number_at(width, lf, fps).max(0.0) as f32,
                    height: eval_number_at(height, lf, fps).max(0.0) as f32,
                    depth: eval_number_at(depth, lf, fps).max(0.0) as f32,
                    radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
                },
                Geometry3dSpec::Sphere {
                    radius,
                    sectors,
                    stacks,
                } => EvaluatedGeometry3d::Sphere {
                    radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
                    sectors: (*sectors).max(3),
                    stacks: (*stacks).max(2),
                },
                Geometry3dSpec::Cylinder {
                    radius_top,
                    radius_bottom,
                    height,
                    sectors,
                } => EvaluatedGeometry3d::Cylinder {
                    radius_top: eval_number_at(radius_top, lf, fps).max(0.0) as f32,
                    radius_bottom: eval_number_at(radius_bottom, lf, fps).max(0.0) as f32,
                    height: eval_number_at(height, lf, fps).max(0.0) as f32,
                    sectors: (*sectors).max(3),
                },
                Geometry3dSpec::Torus {
                    radius,
                    tube_radius,
                    radial_segments,
                    tubular_segments,
                } => EvaluatedGeometry3d::Torus {
                    radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
                    tube_radius: eval_number_at(tube_radius, lf, fps).max(0.0) as f32,
                    radial_segments: (*radial_segments).max(3),
                    tubular_segments: (*tubular_segments).max(3),
                },
                Geometry3dSpec::Plane { width, height } => EvaluatedGeometry3d::Plane {
                    width: eval_number_at(width, lf, fps).max(0.0) as f32,
                    height: eval_number_at(height, lf, fps).max(0.0) as f32,
                },
                Geometry3dSpec::Extrude {
                    d,
                    depth,
                    bevel,
                    center,
                    curve_scale,
                } => EvaluatedGeometry3d::Extrude {
                    d: eval_string_at(d, lf),
                    depth: eval_number_at(depth, lf, fps).max(0.001) as f32,
                    bevel: eval_number_at(bevel, lf, fps).max(0.0) as f32,
                    center: *center,
                    curve_scale: *curve_scale,
                },
            };
            EvaluatedNode3dKind::Mesh {
                geometry: ev_geom,
                material: eval_material_3d(material, lf, fps, video_ids),
                front_material: front_material
                    .as_ref()
                    .map(|fm| eval_material_3d(fm, lf, fps, video_ids)),
            }
        }
        Node3dKind::Model {
            asset_id,
            animation_index,
            animation_time_sec,
            playback_rate,
            loop_animation,
            material_override,
        } => {
            let anim_t = match animation_time_sec {
                Some(spec) => eval_number_at(spec, lf, fps).max(0.0),
                None => ((lf.max(0.0) / fps) * *playback_rate).max(0.0),
            };
            EvaluatedNode3dKind::Model {
                asset_id: asset_id.clone(),
                animation_index: *animation_index,
                animation_time_sec: anim_t,
                loop_animation: *loop_animation,
                material_override: material_override
                    .as_ref()
                    .map(|mo| eval_material_3d(mo, lf, fps, video_ids)),
            }
        }
    };
    Some(EvaluatedNode3d {
        id: node.id.clone(),
        transform,
        kind,
        children: node
            .children
            .iter()
            .filter_map(|c| eval_node_3d(c, lf, fps, video_ids))
            .collect(),
    })
}

fn eval_layer(
    layer: &LayerNode,
    ctx: EvalTimeCtx,
    sequences: &[ImageSequenceAsset],
    video_ids: &HashSet<&str>,
) -> Option<EvaluatedLayer> {
    if !layer.visible {
        return None;
    }
    if ctx.base_frame < layer.from || ctx.base_frame >= layer.from.saturating_add(layer.duration) {
        return None;
    }
    let eff_mb = layer.motion_blur.or(ctx.inherited_mb);
    let eff_t = ctx.effective_time(eff_mb);
    let lf = eff_t - (layer.from as f64);
    let fps = ctx.fps;
    let child_ctx = EvalTimeCtx {
        inherited_mb: eff_mb,
        ..ctx
    };

    let opacity = eval_number_at(&layer.transform.opacity, lf, fps).clamp(0.0, 1.0) as f32;
    if opacity <= 0.0001 {
        return None;
    }

    let corner_pin = layer.transform.corner_pin.as_ref().map(|cp| EvaluatedCornerPin {
        src: cp.src.clone(),
        dst: [
            Point2 {
                x: eval_number_at(&cp.dst[0].x, lf, fps) as f32,
                y: eval_number_at(&cp.dst[0].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number_at(&cp.dst[1].x, lf, fps) as f32,
                y: eval_number_at(&cp.dst[1].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number_at(&cp.dst[2].x, lf, fps) as f32,
                y: eval_number_at(&cp.dst[2].y, lf, fps) as f32,
            },
            Point2 {
                x: eval_number_at(&cp.dst[3].x, lf, fps) as f32,
                y: eval_number_at(&cp.dst[3].y, lf, fps) as f32,
            },
        ],
    });

    let transform = EvaluatedTransform {
        x: eval_number_at(&layer.transform.x, lf, fps) as f32,
        y: eval_number_at(&layer.transform.y, lf, fps) as f32,
        z: eval_number_at(&layer.transform.z, lf, fps) as f32,
        scale_x: eval_number_at(&layer.transform.scale_x, lf, fps) as f32,
        scale_y: eval_number_at(&layer.transform.scale_y, lf, fps) as f32,
        skew_x_deg: eval_number_at(&layer.transform.skew_x_deg, lf, fps) as f32,
        skew_y_deg: eval_number_at(&layer.transform.skew_y_deg, lf, fps) as f32,
        rotation_deg: eval_number_at(&layer.transform.rotation_deg, lf, fps) as f32,
        rotate_x_deg: eval_number_at(&layer.transform.rotate_x_deg, lf, fps) as f32,
        rotate_y_deg: eval_number_at(&layer.transform.rotate_y_deg, lf, fps) as f32,
        perspective: eval_number_at(&layer.transform.perspective, lf, fps).max(0.0) as f32,
        anchor_x: eval_number_at(&layer.transform.anchor_x, lf, fps) as f32,
        anchor_y: eval_number_at(&layer.transform.anchor_y, lf, fps) as f32,
        anchor_z: eval_number_at(&layer.transform.anchor_z, lf, fps) as f32,
        opacity,
        backface_culling: layer.transform.backface_culling,
        corner_pin,
    };

    let (blur_sigma, shadow, color_adjust, outline, shader) = match &layer.filter {
        Some(f) => {
            let ca = f.color_adjust.as_ref().map(|c| EvaluatedColorAdjust {
                brightness: eval_number_at(&c.brightness, lf, fps) as f32,
                contrast: eval_number_at(&c.contrast, lf, fps) as f32,
                saturation: eval_number_at(&c.saturation, lf, fps) as f32,
                hue_rotate_deg: eval_number_at(&c.hue_rotate_deg, lf, fps) as f32,
                exposure: eval_number_at(&c.exposure, lf, fps) as f32,
                matrix: c.matrix,
            });
            let ol = f.outline.as_ref().and_then(|o| {
                let w = eval_number_at(&o.width, lf, fps).max(0.0) as f32;
                if w <= 0.01 {
                    None
                } else {
                    Some(EvaluatedOutline {
                        width: w,
                        color: eval_color_at(&o.color, lf),
                        blur: eval_number_at(&o.blur, lf, fps).max(0.0) as f32,
                    })
                }
            });
            let sh = f.shader.as_ref().map(|s| eval_sksl(s, lf, fps));
            (
                eval_number_at(&f.blur_sigma, lf, fps).max(0.0) as f32,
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
        layer: eval_layer(&m.layer, child_ctx, sequences, video_ids).map(Box::new),
    });

    let kind = match &layer.kind {
        LayerKind::Group {
            children,
            preserve_3d,
        } => EvaluatedLayerKind::Group {
            children: children
                .iter()
                .filter_map(|ch| eval_layer(ch, child_ctx, sequences, video_ids))
                .collect(),
            preserve_3d: *preserve_3d,
        },
        LayerKind::Rect {
            width,
            height,
            radius,
            fill,
            stroke,
        } => EvaluatedLayerKind::Rect {
            width: eval_number_at(width, lf, fps).max(0.0) as f32,
            height: eval_number_at(height, lf, fps).max(0.0) as f32,
            radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
            fill: eval_fill(fill, lf, fps),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Circle { radius, fill, stroke } => EvaluatedLayerKind::Circle {
            radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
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
                    x: eval_number_at(&p.x, lf, fps) as f32,
                    y: eval_number_at(&p.y, lf, fps) as f32,
                })
                .collect(),
            closed: *closed,
            trim_start: (eval_number_at(trim_start, lf, fps) as f32).clamp(0.0, 1.0),
            trim_end: (eval_number_at(trim_end, lf, fps) as f32).clamp(0.0, 1.0),
            trim_offset: eval_number_at(trim_offset, lf, fps) as f32,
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
            d: eval_string_at(d, lf),
            trim_start: (eval_number_at(trim_start, lf, fps) as f32).clamp(0.0, 1.0),
            trim_end: (eval_number_at(trim_end, lf, fps) as f32).clamp(0.0, 1.0),
            trim_offset: eval_number_at(trim_offset, lf, fps) as f32,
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
            text: eval_string_at(text, lf),
            runs: runs
                .iter()
                .map(|r| EvaluatedTextRun {
                    text: eval_string_at(&r.text, lf),
                    font_family: r.font_family.clone(),
                    font_size: r.font_size,
                    font_weight: r.font_weight,
                    color: eval_color_at(&r.color, lf),
                    letter_spacing: r.letter_spacing,
                    stroke: eval_stroke(&r.stroke, lf, fps),
                })
                .collect(),
            max_width: *max_width,
            line_height: *line_height,
            font_family: font_family.clone(),
            font_size: *font_size,
            font_weight: *font_weight,
            color: eval_color_at(color, lf),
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
            width: eval_number_at(width, lf, fps).max(0.0) as f32,
            height: eval_number_at(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
            src_rect: eval_source_rect(src_rect, lf, fps),
            sprite_sheet: sprite_sheet.as_ref().map(|ss| {
                let cols = ss.cols.max(1);
                let rows = ss.rows.max(1);
                let max_cells = cols.saturating_mul(rows).max(1);
                let idx = (eval_number_at(&ss.cell_index, lf, fps).floor().max(0.0) as u32)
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
                Some(anim_idx) => eval_number_at(anim_idx, lf, fps).floor() as i64,
                None => {
                    let eff_fps = seq_fps.unwrap_or(fps);
                    ((lf.max(0.0) / fps) * eff_fps).floor() as i64
                }
            };
            EvaluatedLayerKind::ImageSequence {
                asset_id: asset_id.clone(),
                width: eval_number_at(width, lf, fps).max(0.0) as f32,
                height: eval_number_at(height, lf, fps).max(0.0) as f32,
                fit: *fit,
                radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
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
            width: eval_number_at(width, lf, fps).max(0.0) as f32,
            height: eval_number_at(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
            source_time_sec: (*trim_start_sec + (lf / fps) * *playback_rate).max(0.0),
            overflow: *overflow,
        },
        LayerKind::MeshWarp {
            asset_id,
            src_rect,
            fill,
            color_blend_mode,
            mesh,
        } => {
            let eval_mesh = match mesh {
                MeshWarpMode::CoonsPatch {
                    cubics,
                    colors,
                    tex_coords,
                } => {
                    let ev_cubics: [Point2; 12] = std::array::from_fn(|i| Point2 {
                        x: eval_number_at(&cubics[i].x, lf, fps) as f32,
                        y: eval_number_at(&cubics[i].y, lf, fps) as f32,
                    });
                    let ev_colors = colors.as_ref().map(|cs| {
                        std::array::from_fn(|i| eval_color_at(&cs[i], lf))
                    });
                    EvaluatedMeshWarpMode::CoonsPatch {
                        cubics: ev_cubics,
                        colors: ev_colors,
                        tex_coords: tex_coords.clone(),
                    }
                }
                MeshWarpMode::Grid {
                    cols,
                    rows,
                    points,
                    colors,
                } => EvaluatedMeshWarpMode::Grid {
                    cols: *cols,
                    rows: *rows,
                    points: points
                        .iter()
                        .map(|p| Point2 {
                            x: eval_number_at(&p.x, lf, fps) as f32,
                            y: eval_number_at(&p.y, lf, fps) as f32,
                        })
                        .collect(),
                    colors: colors
                        .as_ref()
                        .map(|cs| cs.iter().map(|c| eval_color_at(c, lf)).collect()),
                },
            };
            EvaluatedLayerKind::MeshWarp {
                asset_id: asset_id.clone(),
                src_rect: eval_source_rect(src_rect, lf, fps),
                fill: eval_fill(fill, lf, fps),
                color_blend_mode: *color_blend_mode,
                mesh: eval_mesh,
            }
        }
        LayerKind::Lottie {
            asset_id,
            width,
            height,
            fit,
            radius,
            trim_start_sec,
            playback_rate,
            frame: explicit_frame,
            overflow,
        } => EvaluatedLayerKind::Lottie {
            asset_id: asset_id.clone(),
            width: eval_number_at(width, lf, fps).max(0.0) as f32,
            height: eval_number_at(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number_at(radius, lf, fps).max(0.0) as f32,
            source_time_sec: (*trim_start_sec + (lf / fps) * *playback_rate).max(0.0),
            explicit_frame: explicit_frame
                .as_ref()
                .map(|ef| eval_number_at(ef, lf, fps) as f32),
            overflow: *overflow,
        },
        LayerKind::Scene3d {
            width,
            height,
            camera,
            ambient_color,
            ambient_intensity,
            environment_intensity,
            lights,
            contact_shadow,
            msaa,
            nodes,
        } => EvaluatedLayerKind::Scene3d(Box::new(EvaluatedScene3d {
            width: eval_number_at(width, lf, fps).max(0.0) as f32,
            height: eval_number_at(height, lf, fps).max(0.0) as f32,
            camera: EvaluatedCamera3d {
                position: eval_point3_at(&camera.position, lf, fps),
                target: eval_point3_at(&camera.target, lf, fps),
                up: camera.up,
                fov_deg: eval_number_at(&camera.fov_deg, lf, fps).clamp(1.0, 179.0) as f32,
                near: camera.near.max(1e-3),
                far: camera.far.max(camera.near + 1.0),
            },
            ambient_color: eval_color_at(ambient_color, lf),
            ambient_intensity: eval_number_at(ambient_intensity, lf, fps).max(0.0) as f32,
            environment_intensity: eval_number_at(environment_intensity, lf, fps).max(0.0) as f32,
            lights: lights
                .iter()
                .map(|l3| match l3 {
                    Light3dSpec::Directional {
                        direction,
                        color,
                        intensity,
                    } => EvaluatedLight3d::Directional {
                        direction: eval_point3_at(direction, lf, fps),
                        color: eval_color_at(color, lf),
                        intensity: eval_number_at(intensity, lf, fps).max(0.0) as f32,
                    },
                    Light3dSpec::Point {
                        position,
                        color,
                        intensity,
                        range,
                    } => EvaluatedLight3d::Point {
                        position: eval_point3_at(position, lf, fps),
                        color: eval_color_at(color, lf),
                        intensity: eval_number_at(intensity, lf, fps).max(0.0) as f32,
                        range: eval_number_at(range, lf, fps).max(0.01) as f32,
                    },
                })
                .collect(),
            contact_shadow: *contact_shadow,
            msaa: *msaa,
            nodes: nodes
                .iter()
                .filter_map(|n| eval_node_3d(n, lf, fps, video_ids))
                .collect(),
        })),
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
        receive_light: layer.receive_light,
        kind,
    })
}

pub fn evaluate_frame(scene: &SceneDocument, frame: u32) -> EvaluatedFrame {
    evaluate_frame_sample(scene, frame, 0, 1)
}

/// Evaluates one temporal sub-frame sample (`sample_idx` of `total_samples`) for `base_frame`.
/// Supports both scene-level motion blur (blurs camera + all layers) and selective per-layer motion blur.
pub fn evaluate_frame_sample(
    scene: &SceneDocument,
    base_frame: u32,
    sample_idx: u32,
    total_samples: u32,
) -> EvaluatedFrame {
    let ctx = EvalTimeCtx {
        base_frame,
        sample_idx,
        total_samples,
        total_frames: scene.total_frames,
        fps: scene.fps,
        inherited_mb: scene.motion_blur,
    };
    let cam_t = ctx.effective_time(None);
    let camera = scene
        .camera
        .as_ref()
        .map(|c| eval_camera(c, cam_t, scene.fps, scene.width, scene.height));
    let light_25d = scene
        .light_25d
        .as_ref()
        .map(|l| eval_light_25d(l, cam_t, scene.fps));
    let video_ids: HashSet<&str> = scene.videos.iter().map(|v| v.id.as_str()).collect();
    let layers = scene
        .layers
        .iter()
        .filter_map(|l| eval_layer(l, ctx, &scene.image_sequences, &video_ids))
        .collect();
    EvaluatedFrame {
        frame: base_frame,
        frame_time: cam_t,
        fps: scene.fps,
        width: scene.width,
        height: scene.height,
        background: scene.background,
        camera,
        preserve_3d: scene.preserve_3d,
        light_25d,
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
    fn walk_mat(layer_id: &str, node_id: &str, slot: &str, mat: &EvaluatedMaterial3d, out: &mut Vec<VideoFrameRequest>) {
        if let Some(tex @ EvaluatedTexture3d::Video { key, .. }) = &mat.texture {
            out.push(VideoFrameRequest {
                stream_key: format!("{layer_id}::{node_id}::{slot}"),
                key: key.clone(),
                source_time_sec: tex.source_time_sec(),
            });
        }
    }
    fn walk_nodes3d(layer_id: &str, nodes: &[EvaluatedNode3d], out: &mut Vec<VideoFrameRequest>) {
        for n in nodes {
            match &n.kind {
                EvaluatedNode3dKind::Mesh {
                    material,
                    front_material,
                    ..
                } => {
                    walk_mat(layer_id, &n.id, "mat", material, out);
                    if let Some(fm) = front_material {
                        walk_mat(layer_id, &n.id, "front", fm, out);
                    }
                }
                EvaluatedNode3dKind::Model {
                    material_override: Some(mo),
                    ..
                } => {
                    walk_mat(layer_id, &n.id, "override", mo, out);
                }
                _ => {}
            }
            walk_nodes3d(layer_id, &n.children, out);
        }
    }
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
                EvaluatedLayerKind::Group { children, .. } => walk(children, out),
                EvaluatedLayerKind::Scene3d(s3d) => walk_nodes3d(&l.id, &s3d.nodes, out),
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
                            volume: AnimatedNumber::constant(*audio_volume),
                            pan: AnimatedNumber::constant(0.0),
                            lowpass_hz: None,
                            highpass_hz: None,
                            filter_q: std::f64::consts::FRAC_1_SQRT_2,
                            trim_start_sec: *trim_start_sec,
                            duration_sec: Some((l.duration as f64) / fps),
                            fade_in_sec: 0.0,
                            fade_out_sec: 0.0,
                            playback_rate: *playback_rate,
                            loop_audio: *overflow == VideoOverflow::Loop,
                        });
                    }
                }
                LayerKind::Group { children, .. } => walk(children, fps, video_paths, out),
                _ => {}
            }
        }
    }
    walk(&scene.layers, scene.fps, &video_paths, &mut tracks);
    tracks
}
