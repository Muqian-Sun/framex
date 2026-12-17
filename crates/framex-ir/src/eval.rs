//! Pure deterministic per-frame scene evaluation.

use crate::motion::{interpolate, spring};
use crate::scene::*;

#[derive(Debug, Clone)]
pub struct EvaluatedTransform {
    pub x: f32,
    pub y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rotation_deg: f32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub opacity: f32,
}

#[derive(Debug, Clone)]
pub struct EvaluatedStroke {
    pub color: ColorRgba,
    pub width: f32,
    pub cap: StrokeCap,
    pub join: StrokeJoin,
    pub dash: Vec<f32>,
}

#[derive(Debug, Clone)]
pub enum EvaluatedFill {
    Solid(ColorRgba),
    LinearGradient {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        stops: Vec<GradientStop>,
    },
    RadialGradient {
        cx: f32,
        cy: f32,
        radius: f32,
        stops: Vec<GradientStop>,
    },
    SweepGradient {
        cx: f32,
        cy: f32,
        stops: Vec<GradientStop>,
    },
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
        fill: Option<EvaluatedFill>,
        stroke: Option<EvaluatedStroke>,
    },
    Path {
        d: String,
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
        shadow: Option<DropShadowSpec>,
        max_lines: Option<usize>,
    },
    Image {
        asset_id: String,
        width: f32,
        height: f32,
        fit: FitMode,
        radius: f32,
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
    pub shadow: Option<DropShadowSpec>,
    pub clip: Option<ClipSpec>,
    pub kind: EvaluatedLayerKind,
}

#[derive(Debug, Clone)]
pub struct EvaluatedFrame {
    pub frame: u32,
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

fn eval_fill(fill: &Option<PaintFill>, local_frame: u32) -> Option<EvaluatedFill> {
    fill.as_ref().map(|f| match f {
        PaintFill::Solid { color } => EvaluatedFill::Solid(eval_color(color, local_frame)),
        PaintFill::LinearGradient { x0, y0, x1, y1, stops } => EvaluatedFill::LinearGradient {
            x0: *x0,
            y0: *y0,
            x1: *x1,
            y1: *y1,
            stops: stops.clone(),
        },
        PaintFill::RadialGradient { cx, cy, radius, stops } => EvaluatedFill::RadialGradient {
            cx: *cx,
            cy: *cy,
            radius: *radius,
            stops: stops.clone(),
        },
        PaintFill::SweepGradient { cx, cy, stops } => EvaluatedFill::SweepGradient {
            cx: *cx,
            cy: *cy,
            stops: stops.clone(),
        },
    })
}

fn eval_stroke(stroke: &Option<StrokeSpec>, local_frame: u32, fps: f64) -> Option<EvaluatedStroke> {
    stroke.as_ref().map(|s| EvaluatedStroke {
        color: eval_color(&s.color, local_frame),
        width: eval_number(&s.width, local_frame, fps).max(0.0) as f32,
        cap: s.cap,
        join: s.join,
        dash: s.dash.clone(),
    })
}

fn eval_layer(layer: &LayerNode, global_frame: u32, fps: f64) -> Option<EvaluatedLayer> {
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

    let transform = EvaluatedTransform {
        x: eval_number(&layer.transform.x, lf, fps) as f32,
        y: eval_number(&layer.transform.y, lf, fps) as f32,
        scale_x: eval_number(&layer.transform.scale_x, lf, fps) as f32,
        scale_y: eval_number(&layer.transform.scale_y, lf, fps) as f32,
        rotation_deg: eval_number(&layer.transform.rotation_deg, lf, fps) as f32,
        anchor_x: eval_number(&layer.transform.anchor_x, lf, fps) as f32,
        anchor_y: eval_number(&layer.transform.anchor_y, lf, fps) as f32,
        opacity,
    };

    let (blur_sigma, shadow) = match &layer.filter {
        Some(f) => (
            eval_number(&f.blur_sigma, lf, fps).max(0.0) as f32,
            f.shadow.clone(),
        ),
        None => (0.0, None),
    };

    let kind = match &layer.kind {
        LayerKind::Group { children } => EvaluatedLayerKind::Group {
            children: children
                .iter()
                .filter_map(|ch| eval_layer(ch, global_frame, fps))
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
            fill: eval_fill(fill, lf),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Circle { radius, fill, stroke } => EvaluatedLayerKind::Circle {
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
            fill: eval_fill(fill, lf),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Polygon {
            points,
            closed,
            fill,
            stroke,
        } => EvaluatedLayerKind::Polygon {
            points: points.clone(),
            closed: *closed,
            fill: eval_fill(fill, lf),
            stroke: eval_stroke(stroke, lf, fps),
        },
        LayerKind::Path { d, fill, stroke } => EvaluatedLayerKind::Path {
            d: d.clone(),
            fill: eval_fill(fill, lf),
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
            shadow: shadow.clone(),
            max_lines: *max_lines,
        },
        LayerKind::Image {
            asset_id,
            width,
            height,
            fit,
            radius,
        } => EvaluatedLayerKind::Image {
            asset_id: asset_id.clone(),
            width: eval_number(width, lf, fps).max(0.0) as f32,
            height: eval_number(height, lf, fps).max(0.0) as f32,
            fit: *fit,
            radius: eval_number(radius, lf, fps).max(0.0) as f32,
        },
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
        clip: layer.clip.clone(),
        kind,
    })
}

pub fn evaluate_frame(scene: &SceneDocument, frame: u32) -> EvaluatedFrame {
    let layers = scene
        .layers
        .iter()
        .filter_map(|l| eval_layer(l, frame, scene.fps))
        .collect();
    EvaluatedFrame {
        frame,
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
