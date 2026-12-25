//! Strict fail-closed validation of SceneDocument and RenderOptions with exact node/field diagnostics.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::motion::Easing;
use crate::scene::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    pub path: String,
    pub code: String,
    pub message: String,
}

impl Diagnostic {
    pub fn new(path: impl Into<String>, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            code: code.into(),
            message: message.into(),
        }
    }
}

pub fn validate_scene(scene: &SceneDocument, check_files: bool) -> Vec<Diagnostic> {
    let mut diags = Vec::new();

    if scene.id.trim().is_empty() {
        diags.push(Diagnostic::new("scene.id", "EMPTY_ID", "scene.id cannot be empty"));
    }
    if scene.width == 0 || scene.height == 0 {
        diags.push(Diagnostic::new(
            "scene.dimensions",
            "INVALID_DIMENSIONS",
            format!("width and height must be > 0, got {}x{}", scene.width, scene.height),
        ));
    }
    if !(scene.fps > 0.0 && scene.fps.is_finite()) {
        diags.push(Diagnostic::new(
            "scene.fps",
            "INVALID_FPS",
            format!("fps must be finite and > 0, got {}", scene.fps),
        ));
    }
    if scene.total_frames == 0 {
        diags.push(Diagnostic::new(
            "scene.total_frames",
            "INVALID_TOTAL_FRAMES",
            "total_frames must be > 0",
        ));
    }
    if let Some(keys) = &scene.frame_keys {
        if keys.len() != scene.total_frames as usize {
            diags.push(Diagnostic::new(
                "scene.frame_keys",
                "FRAME_KEYS_LENGTH_MISMATCH",
                format!(
                    "frame_keys length ({}) must match total_frames ({})",
                    keys.len(),
                    scene.total_frames
                ),
            ));
        }
    }

    if let Some(cam) = &scene.camera {
        validate_camera(cam, "scene.camera", &mut diags);
    }
    if let Some(light) = &scene.light_25d {
        validate_anim_point3(&light.direction, "scene.light_25d.direction", &mut diags);
        validate_anim_num(&light.ambient, "scene.light_25d.ambient", &mut diags);
        validate_anim_num(&light.diffuse, "scene.light_25d.diffuse", &mut diags);
        validate_anim_num(&light.specular, "scene.light_25d.specular", &mut diags);
        validate_anim_num(&light.shininess, "scene.light_25d.shininess", &mut diags);
        validate_anim_color(&light.color, "scene.light_25d.color", &mut diags);
    }
    if let Some(mb) = &scene.motion_blur {
        validate_motion_blur(mb, "scene.motion_blur", &mut diags);
    }

    let mut image_ids = HashSet::new();
    for (i, img) in scene.images.iter().enumerate() {
        let p = format!("scene.images[{i}]");
        if img.id.trim().is_empty() {
            diags.push(Diagnostic::new(&p, "EMPTY_ASSET_ID", "image asset id cannot be empty"));
        } else if !image_ids.insert(img.id.as_str()) {
            diags.push(Diagnostic::new(
                &p,
                "DUPLICATE_ASSET_ID",
                format!("duplicate image asset id '{}'", img.id),
            ));
        }
        if check_files && !Path::new(&img.path).exists() {
            diags.push(Diagnostic::new(
                &p,
                "MISSING_ASSET_FILE",
                format!("image file does not exist: {}", img.path),
            ));
        }
    }

    let mut image_seq_ids = HashSet::new();
    for (i, seq) in scene.image_sequences.iter().enumerate() {
        let p = format!("scene.image_sequences[{i}]");
        if seq.id.trim().is_empty() {
            diags.push(Diagnostic::new(
                &p,
                "EMPTY_ASSET_ID",
                "image_sequence asset id cannot be empty",
            ));
        } else if !image_seq_ids.insert(seq.id.as_str()) {
            diags.push(Diagnostic::new(
                &p,
                "DUPLICATE_ASSET_ID",
                format!("duplicate image_sequence asset id '{}'", seq.id),
            ));
        }
        let n = seq.frame_count();
        if n == 0 {
            diags.push(Diagnostic::new(
                &p,
                "EMPTY_IMAGE_SEQUENCE",
                "image_sequence requires non-empty paths or path_template with count > 0",
            ));
        } else {
            if seq.paths.is_empty() {
                if let Some(tpl) = &seq.path_template {
                    if format_sequence_template(tpl, seq.start_number).is_none() {
                        diags.push(Diagnostic::new(
                            format!("{p}.path_template"),
                            "INVALID_SEQUENCE_TEMPLATE",
                            format!("path_template '{tpl}' must contain a %d or %0Nd placeholder"),
                        ));
                    }
                }
            }
            if check_files {
                if !seq.paths.is_empty() {
                    for (idx, fp) in seq.paths.iter().enumerate() {
                        if !Path::new(fp).exists() {
                            diags.push(Diagnostic::new(
                                format!("{p}.paths[{idx}]"),
                                "MISSING_ASSET_FILE",
                                format!("image_sequence frame file does not exist: {fp}"),
                            ));
                            break;
                        }
                    }
                } else {
                    for idx in [0usize, n.saturating_sub(1)] {
                        if let Some(fp) = seq.resolve_path(idx) {
                            if !Path::new(&fp).exists() {
                                diags.push(Diagnostic::new(
                                    format!("{p}[{idx}]"),
                                    "MISSING_ASSET_FILE",
                                    format!("image_sequence frame file does not exist: {fp}"),
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut video_ids = HashSet::new();
    for (i, vid) in scene.videos.iter().enumerate() {
        let p = format!("scene.videos[{i}]");
        if vid.id.trim().is_empty() {
            diags.push(Diagnostic::new(&p, "EMPTY_ASSET_ID", "video asset id cannot be empty"));
        } else if !video_ids.insert(vid.id.as_str()) {
            diags.push(Diagnostic::new(
                &p,
                "DUPLICATE_ASSET_ID",
                format!("duplicate video asset id '{}'", vid.id),
            ));
        }
        if check_files && !Path::new(&vid.path).exists() {
            diags.push(Diagnostic::new(
                &p,
                "MISSING_ASSET_FILE",
                format!("video file does not exist: {}", vid.path),
            ));
        }
    }

    let mut lottie_ids = HashSet::new();
    for (i, lot) in scene.lotties.iter().enumerate() {
        let p = format!("scene.lotties[{i}]");
        if lot.id.trim().is_empty() {
            diags.push(Diagnostic::new(&p, "EMPTY_ASSET_ID", "lottie asset id cannot be empty"));
        } else if !lottie_ids.insert(lot.id.as_str()) {
            diags.push(Diagnostic::new(
                &p,
                "DUPLICATE_ASSET_ID",
                format!("duplicate lottie asset id '{}'", lot.id),
            ));
        }
        if check_files && !Path::new(&lot.path).exists() {
            diags.push(Diagnostic::new(
                &p,
                "MISSING_ASSET_FILE",
                format!("lottie file does not exist: {}", lot.path),
            ));
        }
    }

    for (i, font) in scene.fonts.iter().enumerate() {
        let p = format!("scene.fonts[{i}]");
        if font.family.trim().is_empty() {
            diags.push(Diagnostic::new(&p, "EMPTY_FONT_FAMILY", "font family cannot be empty"));
        }
        if check_files && !Path::new(&font.path).exists() {
            diags.push(Diagnostic::new(
                &p,
                "MISSING_ASSET_FILE",
                format!("font file does not exist: {}", font.path),
            ));
        }
    }

    for (i, audio) in scene.audio_tracks.iter().enumerate() {
        let p = format!("scene.audio_tracks[{i}]");
        validate_anim_num(&audio.volume, &format!("{p}.volume"), &mut diags);
        if let AnimatedNumber::Constant { value } = audio.volume {
            if value < 0.0 {
                diags.push(Diagnostic::new(&p, "INVALID_VOLUME", "audio volume must be >= 0"));
            }
        }
        validate_anim_num(&audio.pan, &format!("{p}.pan"), &mut diags);
        if let AnimatedNumber::Constant { value } = audio.pan {
            if !value.is_finite() || !(-1.0..=1.0).contains(&value) {
                diags.push(Diagnostic::new(
                    format!("{p}.pan"),
                    "INVALID_PAN",
                    "audio pan must be finite and in [-1.0, 1.0]",
                ));
            }
        }
        if let Some(dur_sec) = audio.duration_sec {
            if !dur_sec.is_finite() || dur_sec <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{p}.duration_sec"),
                    "INVALID_DURATION",
                    "audio duration_sec must be finite and > 0",
                ));
            }
        }
        if let Some(lp) = &audio.lowpass_hz {
            validate_anim_num(lp, &format!("{p}.lowpass_hz"), &mut diags);
            if let AnimatedNumber::Constant { value } = *lp {
                if value <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.lowpass_hz"),
                        "INVALID_FILTER_FREQ",
                        "lowpass_hz must be > 0",
                    ));
                }
            }
        }
        if let Some(hp) = &audio.highpass_hz {
            validate_anim_num(hp, &format!("{p}.highpass_hz"), &mut diags);
            if let AnimatedNumber::Constant { value } = *hp {
                if value <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.highpass_hz"),
                        "INVALID_FILTER_FREQ",
                        "highpass_hz must be > 0",
                    ));
                }
            }
        }
        if !audio.filter_q.is_finite() || audio.filter_q <= 0.0 {
            diags.push(Diagnostic::new(
                format!("{p}.filter_q"),
                "INVALID_FILTER_Q",
                "audio filter_q must be finite and > 0",
            ));
        }
        if audio.trim_start_sec < 0.0 || !audio.trim_start_sec.is_finite() {
            diags.push(Diagnostic::new(&p, "INVALID_TRIM", "trim_start_sec must be >= 0"));
        }
        if audio.fade_in_sec < 0.0 || !audio.fade_in_sec.is_finite()
            || audio.fade_out_sec < 0.0 || !audio.fade_out_sec.is_finite()
        {
            diags.push(Diagnostic::new(&p, "INVALID_FADE", "fade_in_sec and fade_out_sec must be >= 0"));
        }
        if audio.playback_rate <= 0.0 || !audio.playback_rate.is_finite() {
            diags.push(Diagnostic::new(&p, "INVALID_PLAYBACK_RATE", "audio playback_rate must be > 0"));
        }
        if check_files && !Path::new(&audio.path).exists() {
            diags.push(Diagnostic::new(
                &p,
                "MISSING_ASSET_FILE",
                format!("audio file does not exist: {}", audio.path),
            ));
        }
    }

    let mut seen_layer_ids = HashSet::new();
    for (i, layer) in scene.layers.iter().enumerate() {
        validate_layer(
            layer,
            &format!("scene.layers[{i}]"),
            &image_ids,
            &image_seq_ids,
            &video_ids,
            &lottie_ids,
            &mut seen_layer_ids,
            &mut diags,
        );
    }

    diags
}

fn validate_anim_num(val: &AnimatedNumber, path: &str, diags: &mut Vec<Diagnostic>) {
    match val {
        AnimatedNumber::Constant { value } => {
            if !value.is_finite() {
                diags.push(Diagnostic::new(path, "NON_FINITE_NUMBER", "number must be finite"));
            }
        }
        AnimatedNumber::Interpolate {
            input_range,
            output_range,
            easing,
            ..
        } => {
            if let Easing::CubicBezier { x1, y1, x2, y2 } = easing {
                if !x1.is_finite()
                    || !y1.is_finite()
                    || !x2.is_finite()
                    || !y2.is_finite()
                    || !(0.0..=1.0).contains(x1)
                    || !(0.0..=1.0).contains(x2)
                {
                    diags.push(Diagnostic::new(
                        format!("{path}.easing"),
                        "INVALID_CUBIC_BEZIER",
                        "cubic_bezier requires finite control points with x1, x2 in [0.0, 1.0]",
                    ));
                }
            }
            if input_range.len() < 2 || input_range.len() != output_range.len() {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_INTERPOLATE_RANGE",
                    "input_range and output_range must match with length >= 2",
                ));
            } else if input_range.iter().any(|v| !v.is_finite())
                || output_range.iter().any(|v| !v.is_finite())
            {
                diags.push(Diagnostic::new(
                    path,
                    "NON_FINITE_NUMBER",
                    "interpolate input_range and output_range must be finite",
                ));
            } else {
                for i in 1..input_range.len() {
                    if input_range[i] <= input_range[i - 1] {
                        diags.push(Diagnostic::new(
                            path,
                            "NON_INCREASING_RANGE",
                            "interpolate input_range must be strictly increasing",
                        ));
                        break;
                    }
                }
            }
        }
        AnimatedNumber::Spring {
            from,
            to,
            delay,
            config,
        } => {
            if !from.is_finite()
                || !to.is_finite()
                || !delay.is_finite()
                || !config.mass.is_finite()
                || !config.stiffness.is_finite()
                || !config.damping.is_finite()
            {
                diags.push(Diagnostic::new(
                    path,
                    "NON_FINITE_NUMBER",
                    "spring parameters must be finite",
                ));
            } else if config.mass <= 0.0 || config.stiffness <= 0.0 || config.damping < 0.0 {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_SPRING_CONFIG",
                    "spring requires mass > 0, stiffness > 0, damping >= 0",
                ));
            }
        }
        AnimatedNumber::Samples { values } => {
            if values.is_empty() {
                diags.push(Diagnostic::new(path, "EMPTY_SAMPLES", "samples cannot be empty"));
            } else if values.iter().any(|v| !v.is_finite()) {
                diags.push(Diagnostic::new(
                    path,
                    "NON_FINITE_NUMBER",
                    "samples values must be finite",
                ));
            }
        }
    }
}

fn validate_anim_color(val: &AnimatedColor, path: &str, diags: &mut Vec<Diagnostic>) {
    match val {
        AnimatedColor::Solid { .. } => {}
        AnimatedColor::Keyframes {
            frames,
            colors,
            easing,
        } => {
            if let Easing::CubicBezier { x1, y1, x2, y2 } = easing {
                if !x1.is_finite()
                    || !y1.is_finite()
                    || !x2.is_finite()
                    || !y2.is_finite()
                    || !(0.0..=1.0).contains(x1)
                    || !(0.0..=1.0).contains(x2)
                {
                    diags.push(Diagnostic::new(
                        format!("{path}.easing"),
                        "INVALID_CUBIC_BEZIER",
                        "cubic_bezier requires finite control points with x1, x2 in [0.0, 1.0]",
                    ));
                }
            }
            if frames.len() < 2 || frames.len() != colors.len() {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_COLOR_KEYFRAMES",
                    "color keyframes require matching frames/colors with length >= 2",
                ));
            } else if frames.iter().any(|f| !f.is_finite()) {
                diags.push(Diagnostic::new(
                    path,
                    "NON_FINITE_NUMBER",
                    "color keyframe frames must be finite",
                ));
            } else {
                for i in 1..frames.len() {
                    if frames[i] <= frames[i - 1] {
                        diags.push(Diagnostic::new(
                            path,
                            "NON_INCREASING_RANGE",
                            "color keyframe frames must be strictly increasing",
                        ));
                        break;
                    }
                }
            }
        }
        AnimatedColor::Samples { colors } => {
            if colors.is_empty() {
                diags.push(Diagnostic::new(path, "EMPTY_SAMPLES", "color samples cannot be empty"));
            }
        }
    }
}

fn validate_anim_str(val: &AnimatedString, path: &str, non_empty: bool, diags: &mut Vec<Diagnostic>) {
    match val {
        AnimatedString::Static { value } => {
            if non_empty && value.trim().is_empty() {
                diags.push(Diagnostic::new(path, "EMPTY_SVG_PATH", "string value cannot be empty"));
            }
        }
        AnimatedString::Samples { values } => {
            if values.is_empty() {
                diags.push(Diagnostic::new(path, "EMPTY_SAMPLES", "string samples cannot be empty"));
            } else if non_empty && values.iter().all(|v| v.trim().is_empty()) {
                diags.push(Diagnostic::new(path, "EMPTY_SVG_PATH", "svg path samples cannot all be empty"));
            }
        }
    }
}

fn validate_sksl(
    spec: &SkslShaderSpec,
    path: &str,
    image_ids: &HashSet<&str>,
    diags: &mut Vec<Diagnostic>,
) {
    if spec.sksl.trim().is_empty() {
        diags.push(Diagnostic::new(
            format!("{path}.sksl"),
            "EMPTY_SKSL",
            "SkSL shader source cannot be empty",
        ));
    }
    if !spec.sample_radius.is_finite() || spec.sample_radius < 0.0 {
        diags.push(Diagnostic::new(
            format!("{path}.sample_radius"),
            "INVALID_SAMPLE_RADIUS",
            "sample_radius must be finite and >= 0",
        ));
    }
    for (name, val) in &spec.uniforms {
        let up = format!("{path}.uniforms.{name}");
        match val {
            ShaderUniformValue::Float { value } => validate_anim_num(value, &up, diags),
            ShaderUniformValue::Vec2 { x, y } => {
                validate_anim_num(x, &format!("{up}.x"), diags);
                validate_anim_num(y, &format!("{up}.y"), diags);
            }
            ShaderUniformValue::Vec3 { x, y, z } => {
                validate_anim_num(x, &format!("{up}.x"), diags);
                validate_anim_num(y, &format!("{up}.y"), diags);
                validate_anim_num(z, &format!("{up}.z"), diags);
            }
            ShaderUniformValue::Vec4 { x, y, z, w } => {
                validate_anim_num(x, &format!("{up}.x"), diags);
                validate_anim_num(y, &format!("{up}.y"), diags);
                validate_anim_num(z, &format!("{up}.z"), diags);
                validate_anim_num(w, &format!("{up}.w"), diags);
            }
            ShaderUniformValue::Color { value } => validate_anim_color(value, &up, diags),
            ShaderUniformValue::Int { .. } => {}
        }
    }
    for (uname, asset_id) in &spec.image_uniforms {
        if !image_ids.contains(asset_id.as_str()) {
            diags.push(Diagnostic::new(
                format!("{path}.image_uniforms.{uname}"),
                "UNKNOWN_IMAGE_ASSET",
                format!("shader image uniform '{uname}' references unknown image asset '{asset_id}'"),
            ));
        }
    }
}

fn validate_shadow(shadow: &Option<DropShadowSpec>, path: &str, diags: &mut Vec<Diagnostic>) {
    if let Some(sh) = shadow {
        validate_anim_num(&sh.offset_x, &format!("{path}.offset_x"), diags);
        validate_anim_num(&sh.offset_y, &format!("{path}.offset_y"), diags);
        validate_anim_num(&sh.blur, &format!("{path}.blur"), diags);
        validate_anim_color(&sh.color, &format!("{path}.color"), diags);
    }
}

fn validate_source_rect(src: &Option<SourceRectSpec>, path: &str, diags: &mut Vec<Diagnostic>) {
    if let Some(r) = src {
        validate_anim_num(&r.x, &format!("{path}.x"), diags);
        validate_anim_num(&r.y, &format!("{path}.y"), diags);
        validate_anim_num(&r.width, &format!("{path}.width"), diags);
        validate_anim_num(&r.height, &format!("{path}.height"), diags);
    }
}

fn validate_paint_fill(
    fill: &Option<PaintFill>,
    path: &str,
    image_ids: &HashSet<&str>,
    diags: &mut Vec<Diagnostic>,
) {
    let Some(fill) = fill else {
        return;
    };
    match fill {
        PaintFill::Solid { color } => validate_anim_color(color, path, diags),
        PaintFill::LinearGradient { x0, y0, x1, y1, stops } => {
            validate_anim_num(x0, &format!("{path}.x0"), diags);
            validate_anim_num(y0, &format!("{path}.y0"), diags);
            validate_anim_num(x1, &format!("{path}.x1"), diags);
            validate_anim_num(y1, &format!("{path}.y1"), diags);
            validate_gradient_stops(stops, path, diags);
        }
        PaintFill::RadialGradient { cx, cy, radius, stops } => {
            validate_anim_num(cx, &format!("{path}.cx"), diags);
            validate_anim_num(cy, &format!("{path}.cy"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_gradient_stops(stops, path, diags);
        }
        PaintFill::SweepGradient { cx, cy, stops } => {
            validate_anim_num(cx, &format!("{path}.cx"), diags);
            validate_anim_num(cy, &format!("{path}.cy"), diags);
            validate_gradient_stops(stops, path, diags);
        }
        PaintFill::ImagePattern {
            asset_id,
            scale_x,
            scale_y,
            offset_x,
            offset_y,
            rotation_deg,
            ..
        } => {
            if !image_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_IMAGE_ASSET",
                    format!("image_pattern asset '{asset_id}' is not declared in scene.images"),
                ));
            }
            validate_anim_num(scale_x, &format!("{path}.scale_x"), diags);
            validate_anim_num(scale_y, &format!("{path}.scale_y"), diags);
            validate_anim_num(offset_x, &format!("{path}.offset_x"), diags);
            validate_anim_num(offset_y, &format!("{path}.offset_y"), diags);
            validate_anim_num(rotation_deg, &format!("{path}.rotation_deg"), diags);
        }
        PaintFill::Sksl(spec) => validate_sksl(spec, path, image_ids, diags),
    }
}

fn validate_gradient_stops(stops: &[GradientStop], path: &str, diags: &mut Vec<Diagnostic>) {
    if stops.len() < 2 {
        diags.push(Diagnostic::new(
            path,
            "INVALID_GRADIENT_STOPS",
            "gradient requires at least 2 stops",
        ));
    }
    for (i, s) in stops.iter().enumerate() {
        validate_anim_num(&s.offset, &format!("{path}.stops[{i}].offset"), diags);
        if let AnimatedNumber::Constant { value } = s.offset {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                diags.push(Diagnostic::new(
                    format!("{path}.stops[{i}].offset"),
                    "INVALID_GRADIENT_OFFSET",
                    "gradient stop offset must be within [0.0, 1.0]",
                ));
            }
        }
        validate_anim_color(&s.color, &format!("{path}.stops[{i}].color"), diags);
    }
}

fn validate_corner_radii(
    radii: &Option<CornerRadiiSpec>,
    path: &str,
    diags: &mut Vec<Diagnostic>,
) {
    if let Some(r) = radii {
        for (label, val) in [
            ("top_left", &r.top_left),
            ("top_right", &r.top_right),
            ("bottom_right", &r.bottom_right),
            ("bottom_left", &r.bottom_left),
        ] {
            let p = format!("{path}.{label}");
            validate_anim_num(val, &p, diags);
            if let AnimatedNumber::Constant { value } = *val {
                if value < 0.0 {
                    diags.push(Diagnostic::new(
                        p,
                        "INVALID_CORNER_RADIUS",
                        "corner radius must be >= 0",
                    ));
                }
            }
        }
    }
}

fn validate_stroke(
    stroke: &Option<StrokeSpec>,
    path: &str,
    image_ids: &HashSet<&str>,
    diags: &mut Vec<Diagnostic>,
) {
    if let Some(s) = stroke {
        validate_anim_color(&s.color, &format!("{path}.color"), diags);
        validate_paint_fill(&s.fill, &format!("{path}.fill"), image_ids, diags);
        validate_anim_num(&s.width, &format!("{path}.width"), diags);
        if !s.dash.is_empty()
            && (s.dash.len() % 2 != 0 || s.dash.iter().any(|d| !d.is_finite() || *d <= 0.0))
        {
            diags.push(Diagnostic::new(
                format!("{path}.dash"),
                "INVALID_STROKE_DASH",
                "stroke.dash must have even length with finite intervals > 0",
            ));
        }
        validate_anim_num(&s.dash_offset, &format!("{path}.dash_offset"), diags);
    }
}

fn validate_anim_point3(pt: &AnimatedPoint3, path: &str, diags: &mut Vec<Diagnostic>) {
    validate_anim_num(&pt.x, &format!("{path}.x"), diags);
    validate_anim_num(&pt.y, &format!("{path}.y"), diags);
    validate_anim_num(&pt.z, &format!("{path}.z"), diags);
}

fn validate_camera(cam: &CameraSpec, path: &str, diags: &mut Vec<Diagnostic>) {
    validate_anim_num(&cam.x, &format!("{path}.x"), diags);
    validate_anim_num(&cam.y, &format!("{path}.y"), diags);
    validate_anim_num(&cam.z, &format!("{path}.z"), diags);
    validate_anim_num(&cam.zoom, &format!("{path}.zoom"), diags);
    if let AnimatedNumber::Constant { value } = cam.zoom {
        if value <= 0.0 {
            diags.push(Diagnostic::new(
                format!("{path}.zoom"),
                "INVALID_CAMERA_ZOOM",
                "camera zoom must be > 0",
            ));
        }
    }
    validate_anim_num(&cam.rotation_deg, &format!("{path}.rotation_deg"), diags);
    validate_anim_num(&cam.rotate_x_deg, &format!("{path}.rotate_x_deg"), diags);
    validate_anim_num(&cam.rotate_y_deg, &format!("{path}.rotate_y_deg"), diags);
    validate_anim_num(&cam.perspective, &format!("{path}.perspective"), diags);
    if let AnimatedNumber::Constant { value } = cam.perspective {
        if value < 0.0 {
            diags.push(Diagnostic::new(
                format!("{path}.perspective"),
                "INVALID_PERSPECTIVE",
                "camera perspective must be >= 0",
            ));
        }
    }
    if let Some(px) = &cam.pivot_x {
        validate_anim_num(px, &format!("{path}.pivot_x"), diags);
    }
    if let Some(py) = &cam.pivot_y {
        validate_anim_num(py, &format!("{path}.pivot_y"), diags);
    }
    if let Some(la) = &cam.look_at {
        validate_anim_point3(la, &format!("{path}.look_at"), diags);
    }
    if let Some(fov) = &cam.fov_deg {
        validate_anim_num(fov, &format!("{path}.fov_deg"), diags);
        if let AnimatedNumber::Constant { value } = *fov {
            if !value.is_finite() || value <= 1.0 || value >= 179.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.fov_deg"),
                    "INVALID_CAMERA_FOV",
                    "camera fov_deg must be in (1.0, 179.0)",
                ));
            }
        }
    }
    validate_anim_num(&cam.focus_z, &format!("{path}.focus_z"), diags);
    validate_anim_num(&cam.aperture, &format!("{path}.aperture"), diags);
    if let AnimatedNumber::Constant { value } = cam.aperture {
        if value < 0.0 {
            diags.push(Diagnostic::new(
                format!("{path}.aperture"),
                "INVALID_CAMERA_DOF",
                "camera aperture must be >= 0",
            ));
        }
    }
    if !cam.max_dof_blur.is_finite() || cam.max_dof_blur < 0.0 {
        diags.push(Diagnostic::new(
            format!("{path}.max_dof_blur"),
            "INVALID_CAMERA_DOF",
            "camera max_dof_blur must be finite and >= 0",
        ));
    }
}

fn validate_motion_blur(mb: &MotionBlurSpec, path: &str, diags: &mut Vec<Diagnostic>) {
    if mb.samples < 2 || mb.samples > 32 {
        diags.push(Diagnostic::new(
            format!("{path}.samples"),
            "INVALID_MOTION_BLUR",
            format!("motion_blur samples must be in 2..=32, got {}", mb.samples),
        ));
    }
    if !mb.shutter_angle.is_finite() || mb.shutter_angle <= 0.0 || mb.shutter_angle > 360.0 {
        diags.push(Diagnostic::new(
            format!("{path}.shutter_angle"),
            "INVALID_MOTION_BLUR",
            format!("shutter_angle must be in (0, 360], got {}", mb.shutter_angle),
        ));
    }
    if !mb.shutter_phase.is_finite() || mb.shutter_phase < -360.0 || mb.shutter_phase > 360.0 {
        diags.push(Diagnostic::new(
            format!("{path}.shutter_phase"),
            "INVALID_MOTION_BLUR",
            format!("shutter_phase must be in [-360, 360], got {}", mb.shutter_phase),
        ));
    }
}

fn validate_layout_length(
    len: &LayoutLength,
    path: &str,
    allow_negative: bool,
    diags: &mut Vec<Diagnostic>,
) {
    match len {
        LayoutLength::Auto => {}
        LayoutLength::Px { value } | LayoutLength::Percent { value } => {
            validate_anim_num(value, path, diags);
            if !allow_negative {
                if let AnimatedNumber::Constant { value: v } = *value {
                    if v < 0.0 {
                        diags.push(Diagnostic::new(
                            path,
                            "INVALID_LAYOUT_LENGTH",
                            "layout length must be >= 0",
                        ));
                    }
                }
            }
        }
    }
}

fn validate_layout_edges(
    edges: &LayoutEdges,
    path: &str,
    allow_negative: bool,
    diags: &mut Vec<Diagnostic>,
) {
    validate_layout_length(&edges.top, &format!("{path}.top"), allow_negative, diags);
    validate_layout_length(&edges.right, &format!("{path}.right"), allow_negative, diags);
    validate_layout_length(&edges.bottom, &format!("{path}.bottom"), allow_negative, diags);
    validate_layout_length(&edges.left, &format!("{path}.left"), allow_negative, diags);
}

fn validate_layout_track(track: &LayoutTrack, path: &str, diags: &mut Vec<Diagnostic>) {
    match track {
        LayoutTrack::Auto | LayoutTrack::MinContent | LayoutTrack::MaxContent => {}
        LayoutTrack::Px { value } | LayoutTrack::Percent { value } => {
            if !value.is_finite() || *value < 0.0 {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_LAYOUT_TRACK",
                    "grid track length/percent must be finite and >= 0",
                ));
            }
        }
        LayoutTrack::Fr { value } => {
            if !value.is_finite() || *value <= 0.0 {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_LAYOUT_TRACK",
                    "grid track fr value must be finite and > 0",
                ));
            }
        }
        LayoutTrack::MinMax { min, max } => {
            match min {
                LayoutTrackMin::Px { value } | LayoutTrackMin::Percent { value }
                    if !value.is_finite() || *value < 0.0 =>
                {
                    diags.push(Diagnostic::new(
                        format!("{path}.min"),
                        "INVALID_LAYOUT_TRACK",
                        "grid minmax min bound must be finite and >= 0",
                    ));
                }
                _ => {}
            }
            match max {
                LayoutTrackMax::Px { value } | LayoutTrackMax::Percent { value }
                    if !value.is_finite() || *value < 0.0 =>
                {
                    diags.push(Diagnostic::new(
                        format!("{path}.max"),
                        "INVALID_LAYOUT_TRACK",
                        "grid minmax max bound must be finite and >= 0",
                    ));
                }
                LayoutTrackMax::Fr { value } if !value.is_finite() || *value <= 0.0 => {
                    diags.push(Diagnostic::new(
                        format!("{path}.max"),
                        "INVALID_LAYOUT_TRACK",
                        "grid minmax fr max bound must be finite and > 0",
                    ));
                }
                _ => {}
            }
        }
    }
}

fn validate_grid_line(line: &GridLineSpec, path: &str, diags: &mut Vec<Diagnostic>) {
    for (label, p) in [("start", line.start), ("end", line.end)] {
        match p {
            GridPlacementSpec::Auto => {}
            GridPlacementSpec::Line { index } if index == 0 => {
                diags.push(Diagnostic::new(
                    format!("{path}.{label}"),
                    "INVALID_GRID_PLACEMENT",
                    "grid line index cannot be 0 (CSS grid lines are 1-based or negative)",
                ));
            }
            GridPlacementSpec::Span { count } if count == 0 => {
                diags.push(Diagnostic::new(
                    format!("{path}.{label}"),
                    "INVALID_GRID_PLACEMENT",
                    "grid span count must be >= 1",
                ));
            }
            _ => {}
        }
    }
}

fn validate_layout_item(item: &LayoutItemSpec, path: &str, diags: &mut Vec<Diagnostic>) {
    validate_layout_length(&item.width, &format!("{path}.width"), false, diags);
    validate_layout_length(&item.height, &format!("{path}.height"), false, diags);
    validate_layout_length(&item.min_width, &format!("{path}.min_width"), false, diags);
    validate_layout_length(&item.max_width, &format!("{path}.max_width"), false, diags);
    validate_layout_length(&item.min_height, &format!("{path}.min_height"), false, diags);
    validate_layout_length(&item.max_height, &format!("{path}.max_height"), false, diags);
    validate_layout_edges(&item.margin, &format!("{path}.margin"), true, diags);
    validate_layout_length(&item.flex_basis, &format!("{path}.flex_basis"), false, diags);
    validate_layout_edges(&item.inset, &format!("{path}.inset"), true, diags);
    if !item.flex_grow.is_finite() || item.flex_grow < 0.0 {
        diags.push(Diagnostic::new(
            format!("{path}.flex_grow"),
            "INVALID_FLEX_VALUE",
            "flex_grow must be finite and >= 0",
        ));
    }
    if !item.flex_shrink.is_finite() || item.flex_shrink < 0.0 {
        diags.push(Diagnostic::new(
            format!("{path}.flex_shrink"),
            "INVALID_FLEX_VALUE",
            "flex_shrink must be finite and >= 0",
        ));
    }
    if let Some(ar) = item.aspect_ratio {
        if !ar.is_finite() || ar <= 0.0 {
            diags.push(Diagnostic::new(
                format!("{path}.aspect_ratio"),
                "INVALID_ASPECT_RATIO",
                "aspect_ratio must be finite and > 0",
            ));
        }
    }
    validate_grid_line(&item.grid_column, &format!("{path}.grid_column"), diags);
    validate_grid_line(&item.grid_row, &format!("{path}.grid_row"), diags);
}

fn validate_layer<'a>(
    layer: &'a LayerNode,
    path: &str,
    image_ids: &HashSet<&str>,
    image_seq_ids: &HashSet<&str>,
    video_ids: &HashSet<&str>,
    lottie_ids: &HashSet<&str>,
    seen_layer_ids: &mut HashSet<&'a str>,
    diags: &mut Vec<Diagnostic>,
) {
    let trimmed_id = layer.id.trim();
    if trimmed_id.is_empty() {
        diags.push(Diagnostic::new(path, "EMPTY_LAYER_ID", "layer.id cannot be empty"));
    } else if !seen_layer_ids.insert(trimmed_id) {
        diags.push(Diagnostic::new(
            path,
            "DUPLICATE_LAYER_ID",
            format!("duplicate layer id '{}'", layer.id),
        ));
    }
    if layer.duration == 0 {
        diags.push(Diagnostic::new(
            format!("{path}.duration"),
            "ZERO_DURATION",
            "layer.duration must be > 0",
        ));
    }
    validate_anim_num(&layer.transform.x, &format!("{path}.transform.x"), diags);
    validate_anim_num(&layer.transform.y, &format!("{path}.transform.y"), diags);
    validate_anim_num(&layer.transform.z, &format!("{path}.transform.z"), diags);
    validate_anim_num(&layer.transform.scale_x, &format!("{path}.transform.scale_x"), diags);
    validate_anim_num(&layer.transform.scale_y, &format!("{path}.transform.scale_y"), diags);
    validate_anim_num(&layer.transform.skew_x_deg, &format!("{path}.transform.skew_x_deg"), diags);
    validate_anim_num(&layer.transform.skew_y_deg, &format!("{path}.transform.skew_y_deg"), diags);
    validate_anim_num(
        &layer.transform.rotation_deg,
        &format!("{path}.transform.rotation_deg"),
        diags,
    );
    validate_anim_num(
        &layer.transform.rotate_x_deg,
        &format!("{path}.transform.rotate_x_deg"),
        diags,
    );
    validate_anim_num(
        &layer.transform.rotate_y_deg,
        &format!("{path}.transform.rotate_y_deg"),
        diags,
    );
    validate_anim_num(&layer.transform.perspective, &format!("{path}.transform.perspective"), diags);
    if let AnimatedNumber::Constant { value } = layer.transform.perspective {
        if value < 0.0 {
            diags.push(Diagnostic::new(
                format!("{path}.transform.perspective"),
                "INVALID_PERSPECTIVE",
                "perspective distance must be >= 0",
            ));
        }
    }
    validate_anim_num(&layer.transform.anchor_x, &format!("{path}.transform.anchor_x"), diags);
    validate_anim_num(&layer.transform.anchor_y, &format!("{path}.transform.anchor_y"), diags);
    validate_anim_num(&layer.transform.anchor_z, &format!("{path}.transform.anchor_z"), diags);
    validate_anim_num(&layer.transform.opacity, &format!("{path}.transform.opacity"), diags);
    if let Some(cp) = &layer.transform.corner_pin {
        if let Some(src) = &cp.src {
            for (i, pt) in src.iter().enumerate() {
                if !pt.x.is_finite() || !pt.y.is_finite() {
                    diags.push(Diagnostic::new(
                        format!("{path}.transform.corner_pin.src[{i}]"),
                        "NON_FINITE_NUMBER",
                        "corner_pin src coordinates must be finite",
                    ));
                }
            }
        }
        for (i, pt) in cp.dst.iter().enumerate() {
            validate_anim_num(&pt.x, &format!("{path}.transform.corner_pin.dst[{i}].x"), diags);
            validate_anim_num(&pt.y, &format!("{path}.transform.corner_pin.dst[{i}].y"), diags);
        }
    }
    if let Some(mp) = &layer.transform.motion_path {
        validate_anim_str(&mp.d, &format!("{path}.transform.motion_path.d"), true, diags);
        validate_anim_num(&mp.progress, &format!("{path}.transform.motion_path.progress"), diags);
        if !mp.rotation_offset_deg.is_finite() {
            diags.push(Diagnostic::new(
                format!("{path}.transform.motion_path.rotation_offset_deg"),
                "NON_FINITE_NUMBER",
                "motion_path rotation_offset_deg must be finite",
            ));
        }
    }

    if let Some(f) = &layer.filter {
        validate_anim_num(&f.blur_sigma, &format!("{path}.filter.blur_sigma"), diags);
        validate_anim_num(&f.backdrop_blur, &format!("{path}.filter.backdrop_blur"), diags);
        if let AnimatedNumber::Constant { value } = f.backdrop_blur {
            if value < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.filter.backdrop_blur"),
                    "INVALID_BACKDROP_BLUR",
                    "backdrop_blur must be >= 0",
                ));
            }
        }
        validate_shadow(&f.shadow, &format!("{path}.filter.shadow"), diags);
        if let Some(ca) = &f.color_adjust {
            validate_anim_num(&ca.brightness, &format!("{path}.filter.color_adjust.brightness"), diags);
            validate_anim_num(&ca.contrast, &format!("{path}.filter.color_adjust.contrast"), diags);
            validate_anim_num(&ca.saturation, &format!("{path}.filter.color_adjust.saturation"), diags);
            validate_anim_num(&ca.hue_rotate_deg, &format!("{path}.filter.color_adjust.hue_rotate_deg"), diags);
            validate_anim_num(&ca.exposure, &format!("{path}.filter.color_adjust.exposure"), diags);
            if let Some(mat) = &ca.matrix {
                if mat.iter().any(|v| !v.is_finite()) {
                    diags.push(Diagnostic::new(
                        format!("{path}.filter.color_adjust.matrix"),
                        "NON_FINITE_NUMBER",
                        "color_adjust matrix entries must all be finite",
                    ));
                }
            }
        }
        if let Some(ol) = &f.outline {
            validate_anim_num(&ol.width, &format!("{path}.filter.outline.width"), diags);
            validate_anim_color(&ol.color, &format!("{path}.filter.outline.color"), diags);
            validate_anim_num(&ol.blur, &format!("{path}.filter.outline.blur"), diags);
        }
        if let Some(sh) = &f.shader {
            validate_sksl(sh, &format!("{path}.filter.shader"), image_ids, diags);
        }
    }
    if let Some(clip) = &layer.clip {
        match clip {
            ClipSpec::Rect {
                x,
                y,
                width,
                height,
                radius,
                corner_radii,
                ..
            } => {
                validate_anim_num(x, &format!("{path}.clip.x"), diags);
                validate_anim_num(y, &format!("{path}.clip.y"), diags);
                validate_anim_num(width, &format!("{path}.clip.width"), diags);
                validate_anim_num(height, &format!("{path}.clip.height"), diags);
                validate_anim_num(radius, &format!("{path}.clip.radius"), diags);
                validate_corner_radii(corner_radii, &format!("{path}.clip.corner_radii"), diags);
                if let (AnimatedNumber::Constant { value: w }, AnimatedNumber::Constant { value: h }) =
                    (width, height)
                {
                    if *w <= 0.0 || *h <= 0.0 {
                        diags.push(Diagnostic::new(
                            format!("{path}.clip"),
                            "INVALID_CLIP",
                            "rect clip width and height must be > 0",
                        ));
                    }
                }
            }
            ClipSpec::Circle { cx, cy, radius, .. } => {
                validate_anim_num(cx, &format!("{path}.clip.cx"), diags);
                validate_anim_num(cy, &format!("{path}.clip.cy"), diags);
                validate_anim_num(radius, &format!("{path}.clip.radius"), diags);
                if let AnimatedNumber::Constant { value: r } = radius {
                    if *r <= 0.0 {
                        diags.push(Diagnostic::new(
                            format!("{path}.clip"),
                            "INVALID_CLIP",
                            "circle clip radius must be > 0",
                        ));
                    }
                }
            }
            ClipSpec::SvgPath { d, .. } => {
                validate_anim_str(d, &format!("{path}.clip"), true, diags);
            }
        }
    }
    if let Some(matte) = &layer.matte {
        validate_layer(
            &matte.layer,
            &format!("{path}.matte.layer"),
            image_ids,
            image_seq_ids,
            video_ids,
            lottie_ids,
            seen_layer_ids,
            diags,
        );
    }
    if let Some(mb) = &layer.motion_blur {
        validate_motion_blur(mb, &format!("{path}.motion_blur"), diags);
    }
    if let Some(li) = &layer.layout {
        validate_layout_item(li, &format!("{path}.layout"), diags);
    }

    match &layer.kind {
        LayerKind::Group { children, .. } => {
            for (i, ch) in children.iter().enumerate() {
                validate_layer(
                    ch,
                    &format!("{path}.children[{i}]"),
                    image_ids,
                    image_seq_ids,
                    video_ids,
                    lottie_ids,
                    seen_layer_ids,
                    diags,
                );
            }
        }
        LayerKind::Rect { width, height, radius, corner_radii, fill, stroke } => {
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
        }
        LayerKind::Circle { radius, fill, stroke } => {
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
        }
        LayerKind::Polygon {
            points,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
            ..
        } => {
            if points.len() < 2 {
                diags.push(Diagnostic::new(
                    format!("{path}.points"),
                    "TOO_FEW_POINTS",
                    "polygon/polyline requires at least 2 points",
                ));
            }
            for (i, pt) in points.iter().enumerate() {
                validate_anim_num(&pt.x, &format!("{path}.points[{i}].x"), diags);
                validate_anim_num(&pt.y, &format!("{path}.points[{i}].y"), diags);
            }
            validate_anim_num(trim_start, &format!("{path}.trim_start"), diags);
            validate_anim_num(trim_end, &format!("{path}.trim_end"), diags);
            validate_anim_num(trim_offset, &format!("{path}.trim_offset"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
        }
        LayerKind::Path {
            d,
            trim_start,
            trim_end,
            trim_offset,
            fill,
            stroke,
        } => {
            validate_anim_str(d, &format!("{path}.d"), true, diags);
            validate_anim_num(trim_start, &format!("{path}.trim_start"), diags);
            validate_anim_num(trim_end, &format!("{path}.trim_end"), diags);
            validate_anim_num(trim_offset, &format!("{path}.trim_offset"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
        }
        LayerKind::Text {
            max_width,
            line_height,
            font_size,
            color,
            background_color,
            letter_spacing,
            runs,
            stroke,
            shadow,
            max_lines,
            ..
        } => {
            if !font_size.is_finite() || *font_size <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.font_size"),
                    "INVALID_FONT_SIZE",
                    "font_size must be finite and > 0",
                ));
            }
            if let Some(mw) = max_width {
                if !mw.is_finite() || *mw <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.max_width"),
                        "INVALID_MAX_WIDTH",
                        "max_width must be finite and > 0",
                    ));
                }
            }
            if let Some(lh) = line_height {
                if !lh.is_finite() || *lh <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.line_height"),
                        "INVALID_LINE_HEIGHT",
                        "line_height must be finite and > 0",
                    ));
                }
            }
            if !letter_spacing.is_finite() {
                diags.push(Diagnostic::new(
                    format!("{path}.letter_spacing"),
                    "NON_FINITE_NUMBER",
                    "letter_spacing must be finite",
                ));
            }
            if matches!(max_lines, Some(0)) {
                diags.push(Diagnostic::new(
                    format!("{path}.max_lines"),
                    "INVALID_MAX_LINES",
                    "max_lines must be >= 1",
                ));
            }
            validate_anim_color(color, &format!("{path}.color"), diags);
            if let Some(bg) = background_color {
                validate_anim_color(bg, &format!("{path}.background_color"), diags);
            }
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
            validate_shadow(shadow, &format!("{path}.shadow"), diags);
            for (i, r) in runs.iter().enumerate() {
                if !r.font_size.is_finite() || r.font_size <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.runs[{i}].font_size"),
                        "INVALID_FONT_SIZE",
                        "run font_size must be finite and > 0",
                    ));
                }
                if !r.letter_spacing.is_finite() {
                    diags.push(Diagnostic::new(
                        format!("{path}.runs[{i}].letter_spacing"),
                        "NON_FINITE_NUMBER",
                        "run letter_spacing must be finite",
                    ));
                }
                validate_anim_color(&r.color, &format!("{path}.runs[{i}].color"), diags);
                if let Some(rbg) = &r.background_color {
                    validate_anim_color(rbg, &format!("{path}.runs[{i}].background_color"), diags);
                }
                validate_stroke(&r.stroke, &format!("{path}.runs[{i}].stroke"), image_ids, diags);
            }
        }
        LayerKind::Image {
            asset_id,
            width,
            height,
            radius,
            corner_radii,
            src_rect,
            sprite_sheet,
            trim_start_sec,
            playback_rate,
            ..
        } => {
            if !image_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_IMAGE_ASSET",
                    format!("image asset '{asset_id}' is not declared in scene.images"),
                ));
            }
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
            validate_source_rect(src_rect, &format!("{path}.src_rect"), diags);
            if let Some(ss) = sprite_sheet {
                if ss.cols == 0 || ss.rows == 0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.sprite_sheet"),
                        "INVALID_SPRITE_SHEET",
                        "sprite_sheet cols and rows must be > 0",
                    ));
                }
                validate_anim_num(&ss.cell_index, &format!("{path}.sprite_sheet.cell_index"), diags);
            }
            if !trim_start_sec.is_finite() || *trim_start_sec < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.trim_start_sec"),
                    "INVALID_TRIM",
                    "image trim_start_sec must be finite and >= 0",
                ));
            }
            if !playback_rate.is_finite() || *playback_rate <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.playback_rate"),
                    "INVALID_PLAYBACK_RATE",
                    "image playback_rate must be finite and > 0",
                ));
            }
        }
        LayerKind::ImageSequence {
            asset_id,
            width,
            height,
            radius,
            corner_radii,
            fps,
            frame_index,
            src_rect,
            ..
        } => {
            if !image_seq_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_IMAGE_SEQUENCE_ASSET",
                    format!("image_sequence asset '{asset_id}' is not declared in scene.image_sequences"),
                ));
            }
            if let Some(sfps) = fps {
                if !sfps.is_finite() || *sfps <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.fps"),
                        "INVALID_FPS",
                        "image_sequence fps must be finite and > 0",
                    ));
                }
            }
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
            if let Some(fi) = frame_index {
                validate_anim_num(fi, &format!("{path}.frame_index"), diags);
            }
            validate_source_rect(src_rect, &format!("{path}.src_rect"), diags);
        }
        LayerKind::Video {
            asset_id,
            width,
            height,
            radius,
            corner_radii,
            trim_start_sec,
            playback_rate,
            audio_volume,
            ..
        } => {
            if !video_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_VIDEO_ASSET",
                    format!("video asset '{asset_id}' is not declared in scene.videos"),
                ));
            }
            if !trim_start_sec.is_finite() || *trim_start_sec < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.trim_start_sec"),
                    "INVALID_TRIM",
                    "trim_start_sec must be finite and >= 0",
                ));
            }
            if *playback_rate <= 0.0 || !playback_rate.is_finite() {
                diags.push(Diagnostic::new(
                    format!("{path}.playback_rate"),
                    "INVALID_PLAYBACK_RATE",
                    "playback_rate must be > 0",
                ));
            }
            if !audio_volume.is_finite() || *audio_volume < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.audio_volume"),
                    "INVALID_VOLUME",
                    "video audio_volume must be finite and >= 0",
                ));
            }
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
        }
        LayerKind::MeshWarp {
            asset_id,
            src_rect,
            fill,
            mesh,
            ..
        } => {
            if let Some(aid) = asset_id {
                if !image_ids.contains(aid.as_str()) {
                    diags.push(Diagnostic::new(
                        format!("{path}.asset_id"),
                        "UNKNOWN_IMAGE_ASSET",
                        format!("mesh_warp asset '{aid}' is not declared in scene.images"),
                    ));
                }
            }
            validate_source_rect(src_rect, &format!("{path}.src_rect"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            match mesh {
                MeshWarpMode::CoonsPatch {
                    cubics,
                    colors,
                    tex_coords,
                } => {
                    for (i, pt) in cubics.iter().enumerate() {
                        validate_anim_num(&pt.x, &format!("{path}.mesh.cubics[{i}].x"), diags);
                        validate_anim_num(&pt.y, &format!("{path}.mesh.cubics[{i}].y"), diags);
                    }
                    if let Some(cs) = colors {
                        for (i, c) in cs.iter().enumerate() {
                            validate_anim_color(c, &format!("{path}.mesh.colors[{i}]"), diags);
                        }
                    }
                    if let Some(tc) = tex_coords {
                        for (i, pt) in tc.iter().enumerate() {
                            if !pt.x.is_finite() || !pt.y.is_finite() {
                                diags.push(Diagnostic::new(
                                    format!("{path}.mesh.tex_coords[{i}]"),
                                    "NON_FINITE_NUMBER",
                                    "mesh tex_coords must be finite",
                                ));
                            }
                        }
                    }
                }
                MeshWarpMode::Grid {
                    cols,
                    rows,
                    points,
                    colors,
                } => {
                    if *cols == 0 || *rows == 0 {
                        diags.push(Diagnostic::new(
                            format!("{path}.mesh"),
                            "INVALID_MESH_GRID",
                            "mesh grid cols and rows must be >= 1",
                        ));
                    } else {
                        let expected = ((*cols as usize) + 1).saturating_mul((*rows as usize) + 1);
                        if expected > u16::MAX as usize {
                            diags.push(Diagnostic::new(
                                format!("{path}.mesh"),
                                "MESH_GRID_TOO_LARGE",
                                format!("mesh grid vertex count ({expected}) exceeds u16::MAX"),
                            ));
                        }
                        if points.len() != expected {
                            diags.push(Diagnostic::new(
                                format!("{path}.mesh.points"),
                                "MESH_POINTS_LENGTH_MISMATCH",
                                format!(
                                    "mesh grid points length ({}) must equal (cols+1)*(rows+1) ({expected})",
                                    points.len()
                                ),
                            ));
                        }
                        if let Some(cs) = colors {
                            if cs.len() != expected {
                                diags.push(Diagnostic::new(
                                    format!("{path}.mesh.colors"),
                                    "MESH_COLORS_LENGTH_MISMATCH",
                                    format!(
                                        "mesh grid colors length ({}) must equal (cols+1)*(rows+1) ({expected})",
                                        cs.len()
                                    ),
                                ));
                            }
                        }
                    }
                    for (i, pt) in points.iter().enumerate() {
                        validate_anim_num(&pt.x, &format!("{path}.mesh.points[{i}].x"), diags);
                        validate_anim_num(&pt.y, &format!("{path}.mesh.points[{i}].y"), diags);
                    }
                    if let Some(cs) = colors {
                        for (i, c) in cs.iter().enumerate() {
                            validate_anim_color(c, &format!("{path}.mesh.colors[{i}]"), diags);
                        }
                    }
                }
            }
        }
        LayerKind::Lottie {
            asset_id,
            width,
            height,
            radius,
            corner_radii,
            trim_start_sec,
            playback_rate,
            frame,
            ..
        } => {
            if !lottie_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_LOTTIE_ASSET",
                    format!("lottie asset '{asset_id}' is not declared in scene.lotties"),
                ));
            }
            if !trim_start_sec.is_finite() || *trim_start_sec < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.trim_start_sec"),
                    "INVALID_TRIM",
                    "lottie trim_start_sec must be finite and >= 0",
                ));
            }
            if !playback_rate.is_finite() || *playback_rate <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.playback_rate"),
                    "INVALID_PLAYBACK_RATE",
                    "lottie playback_rate must be finite and > 0",
                ));
            }
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
            if let Some(f) = frame {
                validate_anim_num(f, &format!("{path}.frame"), diags);
            }
        }
        LayerKind::Layout {
            width,
            height,
            padding,
            row_gap,
            column_gap,
            grid_template_columns,
            grid_template_rows,
            radius,
            corner_radii,
            fill,
            stroke,
            children,
            ..
        } => {
            validate_layout_length(width, &format!("{path}.width"), false, diags);
            validate_layout_length(height, &format!("{path}.height"), false, diags);
            validate_layout_edges(padding, &format!("{path}.padding"), false, diags);
            validate_anim_num(row_gap, &format!("{path}.row_gap"), diags);
            validate_anim_num(column_gap, &format!("{path}.column_gap"), diags);
            for (i, tr) in grid_template_columns.iter().enumerate() {
                validate_layout_track(tr, &format!("{path}.grid_template_columns[{i}]"), diags);
            }
            for (i, tr) in grid_template_rows.iter().enumerate() {
                validate_layout_track(tr, &format!("{path}.grid_template_rows[{i}]"), diags);
            }
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_corner_radii(corner_radii, &format!("{path}.corner_radii"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), image_ids, diags);
            validate_stroke(stroke, &format!("{path}.stroke"), image_ids, diags);
            for (i, ch) in children.iter().enumerate() {
                validate_layer(
                    ch,
                    &format!("{path}.children[{i}]"),
                    image_ids,
                    image_seq_ids,
                    video_ids,
                    lottie_ids,
                    seen_layer_ids,
                    diags,
                );
            }
        }
    }
}

pub fn validate_render_options(scene: &SceneDocument, opts: &RenderOptions) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    if !(opts.scale > 0.0 && opts.scale.is_finite()) {
        diags.push(Diagnostic::new("options.scale", "INVALID_SCALE", "scale must be > 0"));
    }
    let start = opts.start_frame.unwrap_or(0);
    let end = opts.end_frame.unwrap_or(scene.total_frames.saturating_sub(1));
    if scene.total_frames > 0 && (start > end || end >= scene.total_frames) {
        diags.push(Diagnostic::new(
            "options.frame_range",
            "INVALID_FRAME_RANGE",
            format!(
                "invalid frame range [{start}, {end}] for total_frames={}",
                scene.total_frames
            ),
        ));
    }
    if opts.outputs.is_empty() {
        diags.push(Diagnostic::new(
            "options.outputs",
            "EMPTY_OUTPUTS",
            "at least one OutputSpec is required",
        ));
    }

    let base_w = ((scene.width as f64) * opts.scale).round() as u32;
    let base_h = ((scene.height as f64) * opts.scale).round() as u32;

    let mut seen_paths = HashSet::new();
    for (i, out) in opts.outputs.iter().enumerate() {
        let p = format!("options.outputs[{i}]");
        if out.output_path.trim().is_empty() {
            diags.push(Diagnostic::new(&p, "EMPTY_OUTPUT_PATH", "output_path cannot be empty"));
        } else if !seen_paths.insert(out.output_path.as_str()) {
            diags.push(Diagnostic::new(
                &p,
                "DUPLICATE_OUTPUT_PATH",
                format!("duplicate output_path '{}'", out.output_path),
            ));
        }

        if out.bitrate.is_some() && out.crf.is_some() {
            diags.push(Diagnostic::new(
                &p,
                "CONFLICTING_QUALITY_FLAGS",
                "bitrate and crf are mutually exclusive",
            ));
        }

        if let Some(crop) = &out.crop {
            if crop.width == 0
                || crop.height == 0
                || crop.x.checked_add(crop.width).is_none_or(|r| r > base_w)
                || crop.y.checked_add(crop.height).is_none_or(|b| b > base_h)
            {
                diags.push(Diagnostic::new(
                    format!("{p}.crop"),
                    "CROP_OUT_OF_BOUNDS",
                    format!(
                        "crop {}x{}+{},{} exceeds rendered frame {}x{}",
                        crop.width, crop.height, crop.x, crop.y, base_w, base_h
                    ),
                ));
            }
        }

        if let Some(sr) = out.audio_sample_rate {
            if !(8_000..=192_000).contains(&sr) {
                diags.push(Diagnostic::new(
                    format!("{p}.audio_sample_rate"),
                    "INVALID_AUDIO_SAMPLE_RATE",
                    format!("audio_sample_rate must be in [8000, 192000], got {sr}"),
                ));
            }
        }

        let target_w = out.width.unwrap_or_else(|| out.crop.map(|c| c.width).unwrap_or(base_w));
        let target_h = out.height.unwrap_or_else(|| out.crop.map(|c| c.height).unwrap_or(base_h));
        let requires_even = !matches!(out.codec, VideoCodec::Gif | VideoCodec::Webp);
        if target_w == 0
            || target_h == 0
            || (requires_even && (target_w % 2 != 0 || target_h % 2 != 0))
        {
            diags.push(Diagnostic::new(
                &p,
                "ODD_OUTPUT_DIMENSIONS",
                if requires_even {
                    format!("output dimensions must be positive even integers, got {target_w}x{target_h}")
                } else {
                    format!("output dimensions must be positive integers, got {target_w}x{target_h}")
                },
            ));
        }

        let lower = out.output_path.to_ascii_lowercase();
        match out.codec {
            VideoCodec::Gif => {
                if !lower.ends_with(".gif") {
                    diags.push(Diagnostic::new(
                        &p,
                        "INVALID_CONTAINER",
                        "GIF output requires .gif file extension",
                    ));
                }
                if target_w > u16::MAX as u32 || target_h > u16::MAX as u32 {
                    diags.push(Diagnostic::new(
                        &p,
                        "INVALID_DIMENSIONS",
                        format!("GIF dimensions exceed 65535px limit: {target_w}x{target_h}"),
                    ));
                }
            }
            VideoCodec::Webp => {
                if !lower.ends_with(".webp") {
                    diags.push(Diagnostic::new(
                        &p,
                        "INVALID_CONTAINER",
                        "WebP output requires .webp file extension",
                    ));
                }
            }
            _ => {}
        }

        if out.alpha {
            match out.codec {
                VideoCodec::Vp9 => {
                    if !lower.ends_with(".webm") && !lower.ends_with(".mkv") {
                        diags.push(Diagnostic::new(
                            &p,
                            "INVALID_ALPHA_CONTAINER",
                            "VP9 alpha output requires .webm or .mkv container",
                        ));
                    }
                }
                VideoCodec::Prores4444 => {
                    if !lower.ends_with(".mov") {
                        diags.push(Diagnostic::new(
                            &p,
                            "INVALID_ALPHA_CONTAINER",
                            "ProRes 4444 alpha output requires .mov container",
                        ));
                    }
                }
                VideoCodec::Gif | VideoCodec::Webp => {}
                VideoCodec::H264 | VideoCodec::H265 => {
                    diags.push(Diagnostic::new(
                        &p,
                        "UNSUPPORTED_ALPHA_CODEC",
                        "alpha output requires codec Vp9 (.webm), Prores4444 (.mov), Gif (.gif), or Webp (.webp)",
                    ));
                }
            }
        }
    }

    diags
}
