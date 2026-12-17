//! Strict fail-closed validation of SceneDocument and RenderOptions with exact node/field diagnostics.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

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
        if audio.volume < 0.0 || !audio.volume.is_finite() {
            diags.push(Diagnostic::new(&p, "INVALID_VOLUME", "audio volume must be >= 0"));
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

    for (i, layer) in scene.layers.iter().enumerate() {
        validate_layer(
            layer,
            &format!("scene.layers[{i}]"),
            &image_ids,
            &video_ids,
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
            ..
        } => {
            if input_range.len() < 2 || input_range.len() != output_range.len() {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_INTERPOLATE_RANGE",
                    "input_range and output_range must match with length >= 2",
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
        AnimatedNumber::Spring { config, .. } => {
            if config.mass <= 0.0 || config.stiffness <= 0.0 || config.damping < 0.0 {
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
            }
        }
    }
}

fn validate_anim_color(val: &AnimatedColor, path: &str, diags: &mut Vec<Diagnostic>) {
    match val {
        AnimatedColor::Solid { .. } => {}
        AnimatedColor::Keyframes { frames, colors, .. } => {
            if frames.len() < 2 || frames.len() != colors.len() {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_COLOR_KEYFRAMES",
                    "color keyframes require matching frames/colors with length >= 2",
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

fn validate_paint_fill(fill: &Option<PaintFill>, path: &str, diags: &mut Vec<Diagnostic>) {
    let Some(fill) = fill else {
        return;
    };
    match fill {
        PaintFill::Solid { color } => validate_anim_color(color, path, diags),
        PaintFill::LinearGradient { stops, .. }
        | PaintFill::RadialGradient { stops, .. }
        | PaintFill::SweepGradient { stops, .. } => {
            if stops.len() < 2 {
                diags.push(Diagnostic::new(
                    path,
                    "INVALID_GRADIENT_STOPS",
                    "gradient requires at least 2 stops",
                ));
            }
            for (i, s) in stops.iter().enumerate() {
                if !s.offset.is_finite() || s.offset < 0.0 || s.offset > 1.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.stops[{i}].offset"),
                        "INVALID_GRADIENT_OFFSET",
                        "gradient stop offset must be within [0.0, 1.0]",
                    ));
                }
            }
        }
    }
}

fn validate_stroke(stroke: &Option<StrokeSpec>, path: &str, diags: &mut Vec<Diagnostic>) {
    if let Some(s) = stroke {
        validate_anim_color(&s.color, &format!("{path}.color"), diags);
        validate_anim_num(&s.width, &format!("{path}.width"), diags);
    }
}

fn validate_layer(
    layer: &LayerNode,
    path: &str,
    image_ids: &HashSet<&str>,
    video_ids: &HashSet<&str>,
    diags: &mut Vec<Diagnostic>,
) {
    if layer.id.trim().is_empty() {
        diags.push(Diagnostic::new(path, "EMPTY_LAYER_ID", "layer.id cannot be empty"));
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
    validate_anim_num(&layer.transform.scale_x, &format!("{path}.transform.scale_x"), diags);
    validate_anim_num(&layer.transform.scale_y, &format!("{path}.transform.scale_y"), diags);
    validate_anim_num(
        &layer.transform.rotation_deg,
        &format!("{path}.transform.rotation_deg"),
        diags,
    );
    validate_anim_num(&layer.transform.anchor_x, &format!("{path}.transform.anchor_x"), diags);
    validate_anim_num(&layer.transform.anchor_y, &format!("{path}.transform.anchor_y"), diags);
    validate_anim_num(&layer.transform.opacity, &format!("{path}.transform.opacity"), diags);

    if let Some(f) = &layer.filter {
        validate_anim_num(&f.blur_sigma, &format!("{path}.filter.blur_sigma"), diags);
    }
    if let Some(clip) = &layer.clip {
        match clip {
            ClipSpec::Rect { width, height, .. } => {
                if !width.is_finite() || !height.is_finite() || *width <= 0.0 || *height <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.clip"),
                        "INVALID_CLIP",
                        "rect clip width and height must be > 0",
                    ));
                }
            }
            ClipSpec::Circle { radius, .. } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.clip"),
                        "INVALID_CLIP",
                        "circle clip radius must be > 0",
                    ));
                }
            }
            ClipSpec::SvgPath { d } => {
                if d.trim().is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{path}.clip"),
                        "EMPTY_SVG_PATH",
                        "svg_path clip d cannot be empty",
                    ));
                }
            }
        }
    }

    match &layer.kind {
        LayerKind::Group { children } => {
            for (i, ch) in children.iter().enumerate() {
                validate_layer(ch, &format!("{path}.children[{i}]"), image_ids, video_ids, diags);
            }
        }
        LayerKind::Rect { width, height, radius, fill, stroke } => {
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), diags);
            validate_stroke(stroke, &format!("{path}.stroke"), diags);
        }
        LayerKind::Circle { radius, fill, stroke } => {
            validate_anim_num(radius, &format!("{path}.radius"), diags);
            validate_paint_fill(fill, &format!("{path}.fill"), diags);
            validate_stroke(stroke, &format!("{path}.stroke"), diags);
        }
        LayerKind::Polygon { points, fill, stroke, .. } => {
            if points.len() < 2 {
                diags.push(Diagnostic::new(
                    format!("{path}.points"),
                    "TOO_FEW_POINTS",
                    "polygon/polyline requires at least 2 points",
                ));
            }
            validate_paint_fill(fill, &format!("{path}.fill"), diags);
            validate_stroke(stroke, &format!("{path}.stroke"), diags);
        }
        LayerKind::Path { d, fill, stroke } => {
            if d.trim().is_empty() {
                diags.push(Diagnostic::new(
                    format!("{path}.d"),
                    "EMPTY_SVG_PATH",
                    "path d cannot be empty",
                ));
            }
            validate_paint_fill(fill, &format!("{path}.fill"), diags);
            validate_stroke(stroke, &format!("{path}.stroke"), diags);
        }
        LayerKind::Text { font_size, color, runs, stroke, .. } => {
            if *font_size <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.font_size"),
                    "INVALID_FONT_SIZE",
                    "font_size must be > 0",
                ));
            }
            validate_anim_color(color, &format!("{path}.color"), diags);
            validate_stroke(stroke, &format!("{path}.stroke"), diags);
            for (i, r) in runs.iter().enumerate() {
                if r.font_size <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{path}.runs[{i}].font_size"),
                        "INVALID_FONT_SIZE",
                        "run font_size must be > 0",
                    ));
                }
                validate_anim_color(&r.color, &format!("{path}.runs[{i}].color"), diags);
                validate_stroke(&r.stroke, &format!("{path}.runs[{i}].stroke"), diags);
            }
        }
        LayerKind::Image { asset_id, width, height, radius, .. } => {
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
        }
        LayerKind::Video {
            asset_id,
            width,
            height,
            radius,
            trim_start_sec,
            playback_rate,
            ..
        } => {
            if !video_ids.contains(asset_id.as_str()) {
                diags.push(Diagnostic::new(
                    format!("{path}.asset_id"),
                    "UNKNOWN_VIDEO_ASSET",
                    format!("video asset '{asset_id}' is not declared in scene.videos"),
                ));
            }
            if *trim_start_sec < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{path}.trim_start_sec"),
                    "INVALID_TRIM",
                    "trim_start_sec must be >= 0",
                ));
            }
            if *playback_rate <= 0.0 || !playback_rate.is_finite() {
                diags.push(Diagnostic::new(
                    format!("{path}.playback_rate"),
                    "INVALID_PLAYBACK_RATE",
                    "playback_rate must be > 0",
                ));
            }
            validate_anim_num(width, &format!("{path}.width"), diags);
            validate_anim_num(height, &format!("{path}.height"), diags);
            validate_anim_num(radius, &format!("{path}.radius"), diags);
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
            if crop.width == 0 || crop.height == 0 || crop.x + crop.width > base_w || crop.y + crop.height > base_h {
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

        let target_w = out.width.unwrap_or_else(|| out.crop.map(|c| c.width).unwrap_or(base_w));
        let target_h = out.height.unwrap_or_else(|| out.crop.map(|c| c.height).unwrap_or(base_h));
        if target_w == 0 || target_h == 0 || target_w % 2 != 0 || target_h % 2 != 0 {
            diags.push(Diagnostic::new(
                &p,
                "ODD_OUTPUT_DIMENSIONS",
                format!("output dimensions must be positive even integers, got {target_w}x{target_h}"),
            ));
        }

        if out.alpha {
            let lower = out.output_path.to_ascii_lowercase();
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
                VideoCodec::H264 | VideoCodec::H265 => {
                    diags.push(Diagnostic::new(
                        &p,
                        "UNSUPPORTED_ALPHA_CODEC",
                        "alpha video output requires codec Vp9 (.webm) or Prores4444 (.mov)",
                    ));
                }
            }
        }
    }

    diags
}
