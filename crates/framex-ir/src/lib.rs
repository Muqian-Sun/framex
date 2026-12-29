//! framex-ir: Internal SDK <-> Runtime Scene IR schema, fail-closed validation, and deterministic frame evaluation.

pub mod eval;
pub mod motion;
pub mod scene;
pub mod validate;

pub use eval::*;
pub use motion::*;
pub use scene::*;
pub use validate::*;

/// Returns the JSON Schema (Draft 2020-12) for `SceneDocument` generated from the authoritative Rust IR types.
pub fn scene_document_schema() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(SceneDocument))
        .expect("SceneDocument JSON schema serialization must succeed")
}

/// Encode a ProtocolRequest to compact MessagePack bytes (framed by FRMX magic header).
pub fn encode_request(req: &ProtocolRequest) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(PROTOCOL_MAGIC);
    rmp_serde::encode::write_named(&mut out, req)?;
    Ok(out)
}

/// Decode a framed MessagePack ProtocolRequest (also accepts JSON when prefixed with `{` for diagnostics).
pub fn decode_request(bytes: &[u8]) -> Result<ProtocolRequest, String> {
    if bytes.starts_with(PROTOCOL_MAGIC) {
        let req: ProtocolRequest = rmp_serde::from_slice(&bytes[PROTOCOL_MAGIC.len()..])
            .map_err(|e| format!("failed to decode MessagePack request: {e}"))?;
        if req.magic != "FRMX" || req.version != PROTOCOL_VERSION {
            return Err(format!(
                "unsupported protocol magic/version: {}/{} (expected FRMX/{})",
                req.magic, req.version, PROTOCOL_VERSION
            ));
        }
        return Ok(req);
    }
    if bytes.first() == Some(&b'{') {
        let req: ProtocolRequest = serde_json::from_slice(bytes)
            .map_err(|e| format!("failed to decode JSON request: {e}"))?;
        if req.magic != "FRMX" || req.version != PROTOCOL_VERSION {
            return Err(format!(
                "unsupported protocol magic/version: {}/{} (expected FRMX/{})",
                req.magic, req.version, PROTOCOL_VERSION
            ));
        }
        return Ok(req);
    }
    Err("invalid framex-runtime payload: direct CLI invocation is disabled; invoke via official framex SDK".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolate_and_spring_closed_form_are_deterministic() {
        let v = interpolate(15.0, &[0.0, 30.0], &[100.0, 400.0], Easing::Linear, Extrapolation::Clamp, Extrapolation::Clamp).unwrap();
        assert!((v - 250.0).abs() < 1e-6);

        let clamped = interpolate(99.0, &[0.0, 30.0], &[0.0, 1.0], Easing::ExpoOut, Extrapolation::Clamp, Extrapolation::Clamp).unwrap();
        assert_eq!(clamped, 1.0);

        // Underdamped spring overshoots 1.0 and settles near 1.0
        let peak = (0..60)
            .map(|f| spring(f as f64, 30.0, 0.0, 1.0, 0.0, SpringConfig { damping: 10.0, stiffness: 180.0, mass: 1.0, overshoot_clamping: false }).unwrap())
            .fold(0.0_f64, f64::max);
        assert!(peak > 1.02, "underdamped spring should overshoot, got {peak}");

        // Clamped spring never exceeds 1.0
        let peak_clamped = (0..60)
            .map(|f| spring(f as f64, 30.0, 0.0, 1.0, 0.0, SpringConfig { damping: 10.0, stiffness: 180.0, mass: 1.0, overshoot_clamping: true }).unwrap())
            .fold(0.0_f64, f64::max);
        assert!(peak_clamped <= 1.0);

        // Critically damped & overdamped settle cleanly to 1.0
        let crit = spring(120.0, 30.0, 0.0, 1.0, 0.0, SpringConfig { damping: 20.0, stiffness: 100.0, mass: 1.0, overshoot_clamping: false }).unwrap();
        let over = spring(180.0, 30.0, 0.0, 1.0, 0.0, SpringConfig { damping: 30.0, stiffness: 100.0, mass: 1.0, overshoot_clamping: false }).unwrap();
        assert!((crit - 1.0).abs() < 1e-3);
        assert!((over - 1.0).abs() < 1e-3);
    }

    #[test]
    fn validation_fails_closed_on_odd_dims_bad_alpha_and_missing_assets() {
        let scene = SceneDocument {
            id: "bad".into(),
            width: 1081,
            height: 1920,
            fps: 30.0,
            total_frames: 30,
            background: None,
            camera: None,
            preserve_3d: false,
            light_25d: None,
            motion_blur: None,
            fonts: vec![],
            images: vec![],
            image_sequences: vec![],
            videos: vec![],
            lotties: vec![],
            audio_tracks: vec![],
            frame_keys: Some(vec![None; 10]), // mismatch
            layers: vec![
                LayerNode {
                    id: "img1".into(),
                    from: 0,
                    duration: 30,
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
                    kind: LayerKind::Image {
                        asset_id: "missing_img".into(),
                        width: AnimatedNumber::constant(100.0),
                        height: AnimatedNumber::constant(100.0),
                        fit: FitMode::Contain,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        src_rect: None,
                        sprite_sheet: None,
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Loop,
                    },
                },
                LayerNode {
                    id: "vid1".into(),
                    from: 0,
                    duration: 30,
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
                        asset_id: "missing_vid".into(),
                        width: AnimatedNumber::constant(100.0),
                        height: AnimatedNumber::constant(100.0),
                        fit: FitMode::Cover,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: 1.0,
                    },
                },
            ],
        };

        let s_diags = validate_scene(&scene, false);
        assert!(s_diags.iter().any(|d| d.code == "FRAME_KEYS_LENGTH_MISMATCH"));
        assert!(s_diags.iter().any(|d| d.code == "UNKNOWN_IMAGE_ASSET"));
        assert!(s_diags.iter().any(|d| d.code == "UNKNOWN_VIDEO_ASSET"));

        let opts = RenderOptions {
            scale: 1.0,
            start_frame: None,
            end_frame: None,
            backend: BackendPreference::Auto,
            workers: None,
            chunks: None,
            muted: false,
            cache_budget_mb: None,
            outputs: vec![
                OutputSpec {
                    output_path: "/tmp/out.mp4".into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Auto,
                    alpha: true, // invalid alpha for H264
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: Some(10_000_000),
                    crf: Some(18), // conflict
                    gop: None,
                    preset: None,
                    audio_bitrate: None,
                    audio_sample_rate: None,
                },
            ],
        };
        let o_diags = validate_render_options(&scene, &opts);
        assert!(o_diags.iter().any(|d| d.code == "ODD_OUTPUT_DIMENSIONS"));
        assert!(o_diags.iter().any(|d| d.code == "CONFLICTING_QUALITY_FLAGS"));
        assert!(o_diags.iter().any(|d| d.code == "UNSUPPORTED_ALPHA_CODEC"));
    }

    #[test]
    fn msgpack_protocol_roundtrip_and_rejects_raw_payload() {
        let req = ProtocolRequest {
            magic: "FRMX".into(),
            version: PROTOCOL_VERSION,
            sdk_name: "framex-ts".into(),
            sdk_version: "0.1.0".into(),
            command: RuntimeCommand::Probe,
        };
        let bytes = encode_request(&req).unwrap();
        let decoded = decode_request(&bytes).unwrap();
        assert_eq!(decoded.sdk_name, "framex-ts");
        assert!(decode_request(b"plain text cli junk").is_err());
    }

    #[test]
    fn sequence_template_and_p0_validation_work() {
        assert_eq!(
            format_sequence_template("/tmp/frame_%04d.png", 7).as_deref(),
            Some("/tmp/frame_0007.png")
        );
        assert_eq!(
            format_sequence_template("/tmp/100%%_f_%d.webp", 12).as_deref(),
            Some("/tmp/100%_f_12.webp")
        );
        assert_eq!(format_sequence_template("/tmp/no_placeholder.png", 1), None);

        let seq = ImageSequenceAsset {
            id: "anim".into(),
            paths: vec![],
            path_template: Some("/tmp/f_%03d.png".into()),
            start_number: 1,
            count: 5,
        };
        assert_eq!(seq.frame_count(), 5);
        assert_eq!(seq.resolve_path(0).as_deref(), Some("/tmp/f_001.png"));
        assert_eq!(seq.resolve_path(4).as_deref(), Some("/tmp/f_005.png"));
        assert_eq!(seq.resolve_path(5), None);
    }

    #[test]
    fn p1_subframe_eval_and_validation_work() {
        // Sub-frame interpolation works for Interpolate and Samples
        let interp = AnimatedNumber::Interpolate {
            input_range: vec![0.0, 10.0],
            output_range: vec![0.0, 100.0],
            easing: Easing::Linear,
            extrapolate_left: Extrapolation::Clamp,
            extrapolate_right: Extrapolation::Clamp,
        };
        assert!((eval_number_at(&interp, 2.5, 30.0) - 25.0).abs() < 1e-6);

        let samples = AnimatedNumber::Samples {
            values: vec![10.0, 20.0, 40.0],
        };
        assert!((eval_number_at(&samples, 0.5, 30.0) - 15.0).abs() < 1e-6);
        assert!((eval_number_at(&samples, 1.25, 30.0) - 25.0).abs() < 1e-6);

        // Fail-closed validation catches P1 schema errors
        let bad_p1 = SceneDocument {
            id: "bad_p1".into(),
            width: 320,
            height: 240,
            fps: 30.0,
            total_frames: 30,
            background: Some(ColorRgba::BLACK),
            camera: Some(CameraSpec {
                zoom: AnimatedNumber::constant(0.0),
                perspective: AnimatedNumber::constant(-10.0),
                ..CameraSpec::default()
            }),
            preserve_3d: false,
            light_25d: None,
            motion_blur: Some(MotionBlurSpec {
                samples: 1,
                shutter_angle: 400.0,
                shutter_phase: 0.0,
            }),
            fonts: vec![],
            images: vec![],
            image_sequences: vec![],
            videos: vec![],
            lotties: vec![],
            audio_tracks: vec![AudioTrack {
                path: "/nonexistent.wav".into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(-0.5),
                pan: AnimatedNumber::constant(0.0),
                lowpass_hz: Some(AnimatedNumber::constant(0.0)),
                highpass_hz: None,
                filter_q: 0.0,
                trim_start_sec: 0.0,
                duration_sec: None,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            frame_keys: None,
            layers: vec![
                LayerNode {
                    id: "bad_mesh".into(),
                    from: 0,
                    duration: 30,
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
                    kind: LayerKind::MeshWarp {
                        asset_id: None,
                        src_rect: None,
                        fill: None,
                        color_blend_mode: BlendMode::Modulate,
                        mesh: MeshWarpMode::Grid {
                            cols: 2,
                            rows: 2,
                            points: vec![AnimatedPoint2::constant(0.0, 0.0); 4], // should be 9
                            colors: None,
                        },
                    },
                },
                LayerNode {
                    id: "bad_lottie".into(),
                    from: 0,
                    duration: 30,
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
                    kind: LayerKind::Lottie {
                        asset_id: "missing_lot".into(),
                        width: AnimatedNumber::constant(100.0),
                        height: AnimatedNumber::constant(100.0),
                        fit: FitMode::Contain,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        frame: None,
                        overflow: VideoOverflow::Loop,
                    },
                },
            ],
        };
        let diags = validate_scene(&bad_p1, false);
        assert!(diags.iter().any(|d| d.code == "INVALID_CAMERA_ZOOM"));
        assert!(diags.iter().any(|d| d.code == "INVALID_PERSPECTIVE"));
        assert!(diags.iter().any(|d| d.code == "INVALID_MOTION_BLUR"));
        assert!(diags.iter().any(|d| d.code == "INVALID_VOLUME"));
        assert!(diags.iter().any(|d| d.code == "INVALID_FILTER_FREQ"));
        assert!(diags.iter().any(|d| d.code == "INVALID_FILTER_Q"));
        assert!(diags.iter().any(|d| d.code == "MESH_POINTS_LENGTH_MISMATCH"));
        assert!(diags.iter().any(|d| d.code == "UNKNOWN_LOTTIE_ASSET"));
    }

    #[test]
    fn m1_layout_validation_catches_invalid_tracks_lengths_and_placements() {
        let bad_layout = SceneDocument {
            id: "bad_layout".into(),
            width: 320,
            height: 240,
            fps: 30.0,
            total_frames: 10,
            background: Some(ColorRgba::BLACK),
            layers: vec![LayerNode {
                id: "grid_root".into(),
                from: 0,
                duration: 10,
                kind: LayerKind::Layout {
                    display: LayoutDisplay::Grid,
                    width: LayoutLength::px(-50.0),
                    height: LayoutLength::Auto,
                    padding: LayoutEdges::uniform_px(-4.0),
                    row_gap: AnimatedNumber::constant(0.0),
                    column_gap: AnimatedNumber::constant(0.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::NoWrap,
                    justify_content: LayoutAlignContent::Normal,
                    align_items: LayoutAlignItems::Normal,
                    justify_items: LayoutAlignItems::Normal,
                    align_content: LayoutAlignContent::Normal,
                    grid_template_columns: vec![LayoutTrack::Fr { value: 0.0 }],
                    grid_template_rows: vec![],
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: None,
                    stroke: None,
                    clip_content: false,
                    children: vec![LayerNode {
                        id: "bad_child".into(),
                        from: 0,
                        duration: 10,
                        layout: Some(LayoutItemSpec {
                            flex_grow: -1.0,
                            aspect_ratio: Some(0.0),
                            grid_column: GridLineSpec {
                                start: GridPlacementSpec::Line { index: 0 },
                                end: GridPlacementSpec::Span { count: 0 },
                            },
                            ..Default::default()
                        }),
                        kind: LayerKind::Rect {
                            width: AnimatedNumber::constant(10.0),
                            height: AnimatedNumber::constant(10.0),
                            radius: AnimatedNumber::constant(0.0),
                            corner_radii: None,
                            fill: None,
                            stroke: None,
                        },
                        ..Default::default()
                    }],
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let diags = validate_scene(&bad_layout, false);
        assert!(diags.iter().any(|d| d.code == "INVALID_LAYOUT_LENGTH"));
        assert!(diags.iter().any(|d| d.code == "INVALID_LAYOUT_TRACK"));
        assert!(diags.iter().any(|d| d.code == "INVALID_FLEX_VALUE"));
        assert!(diags.iter().any(|d| d.code == "INVALID_ASPECT_RATIO"));
        assert!(diags.iter().any(|d| d.code == "INVALID_GRID_PLACEMENT"));
    }

    #[test]
    fn m2_validation_catches_bad_motion_path_backdrop_corner_radii_stroke_fill_and_allows_odd_gif_webp() {
        let scene = SceneDocument {
            id: "m2_val".into(),
            width: 101,
            height: 75,
            fps: 24.0,
            total_frames: 24,
            background: None,
            layers: vec![LayerNode {
                id: "glass_card".into(),
                from: 0,
                duration: 24,
                transform: TransformSpec {
                    motion_path: Some(MotionPathSpec {
                        d: AnimatedString::static_str("   "),
                        progress: AnimatedNumber::constant(f64::NAN),
                        auto_rotate: true,
                        rotation_offset_deg: f32::INFINITY,
                    }),
                    ..Default::default()
                },
                filter: Some(LayerFilter {
                    backdrop_blur: AnimatedNumber::constant(-5.0),
                    ..Default::default()
                }),
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(80.0),
                    height: AnimatedNumber::constant(40.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: Some(CornerRadiiSpec {
                        top_left: AnimatedNumber::constant(-2.0),
                        top_right: AnimatedNumber::constant(0.0),
                        bottom_right: AnimatedNumber::constant(8.0),
                        bottom_left: AnimatedNumber::constant(0.0),
                    }),
                    fill: None,
                    stroke: Some(StrokeSpec {
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        fill: Some(PaintFill::LinearGradient {
                            x0: AnimatedNumber::constant(0.0),
                            y0: AnimatedNumber::constant(0.0),
                            x1: AnimatedNumber::constant(80.0),
                            y1: AnimatedNumber::constant(0.0),
                            stops: vec![GradientStop {
                                offset: AnimatedNumber::constant(0.0),
                                color: AnimatedColor::solid(ColorRgba::WHITE),
                            }],
                        }),
                        width: AnimatedNumber::constant(3.0),
                        cap: StrokeCap::Round,
                        join: StrokeJoin::Round,
                        dash: vec![],
                        dash_offset: AnimatedNumber::constant(0.0),
                    }),
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let diags = validate_scene(&scene, false);
        assert!(diags.iter().any(|d| d.code == "EMPTY_SVG_PATH"), "diags={diags:?}");
        assert!(diags.iter().any(|d| d.code == "NON_FINITE_NUMBER"), "diags={diags:?}");
        assert!(diags.iter().any(|d| d.code == "INVALID_BACKDROP_BLUR"), "diags={diags:?}");
        assert!(diags.iter().any(|d| d.code == "INVALID_CORNER_RADIUS"), "diags={diags:?}");
        assert!(diags.iter().any(|d| d.code == "INVALID_GRADIENT_STOPS"), "diags={diags:?}");

        // Odd dimensions & alpha are allowed for GIF and WebP, rejected for bad extensions and H264.
        let good_opts = RenderOptions {
            scale: 1.0,
            start_frame: None,
            end_frame: None,
            backend: BackendPreference::Auto,
            workers: None,
            chunks: None,
            muted: false,
            cache_budget_mb: None,
            outputs: vec![
                OutputSpec {
                    output_path: "/tmp/out.gif".into(),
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
                    output_path: "/tmp/out.webp".into(),
                    codec: VideoCodec::Webp,
                    encoder: EncoderPreference::Auto,
                    alpha: true,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: None,
                    crf: Some(15),
                    gop: None,
                    preset: None,
                    audio_bitrate: None,
                    audio_sample_rate: None,
                },
            ],
        };
        let good_diags = validate_render_options(&scene, &good_opts);
        assert!(good_diags.is_empty(), "expected clean odd-dim alpha gif/webp validation, got {good_diags:?}");

        let bad_ext_opts = RenderOptions {
            outputs: vec![
                OutputSpec {
                    output_path: "/tmp/wrong.mp4".into(),
                    codec: VideoCodec::Gif,
                    encoder: EncoderPreference::Auto,
                    alpha: false,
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
                    output_path: "/tmp/wrong2.mp4".into(),
                    codec: VideoCodec::Webp,
                    encoder: EncoderPreference::Auto,
                    alpha: false,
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
            ],
            ..good_opts
        };
        let bad_ext_diags = validate_render_options(&scene, &bad_ext_opts);
        assert_eq!(
            bad_ext_diags.iter().filter(|d| d.code == "INVALID_CONTAINER").count(),
            2,
            "expected INVALID_CONTAINER for wrong gif/webp extensions, got {bad_ext_diags:?}"
        );
    }

    #[test]
    fn m3_protocol_commands_roundtrip_with_defaults() {
        let cmds = vec![
            serde_json::json!({ "op": "inspect_media", "path": "/tmp/demo.mp4" }),
            serde_json::json!({ "op": "analyze_audio", "path": "/tmp/music.wav" }),
            serde_json::json!({ "op": "parse_captions", "content": "1\n00:00:00,000 --> 00:00:01,000\nHi\n" }),
            serde_json::json!({ "op": "highlight_code", "code": "const x: number = 1;", "language": "ts" }),
        ];
        for cmd in cmds {
            let req_val = serde_json::json!({
                "magic": "FRMX",
                "version": PROTOCOL_VERSION,
                "sdk_name": "test",
                "sdk_version": "0.1.0",
                "command": cmd,
            });
            let req: ProtocolRequest = serde_json::from_value(req_val).expect("parse json request");
            let packed = encode_request(&req).expect("encode msgpack");
            let decoded = decode_request(&packed).expect("decode msgpack");
            match decoded.command {
                RuntimeCommand::InspectMedia { path } => assert_eq!(path, "/tmp/demo.mp4"),
                RuntimeCommand::AnalyzeAudio { fps, fft_size, num_bands, min_hz, max_hz, smoothing, beat_sensitivity, .. } => {
                    assert_eq!(fps, 30.0);
                    assert_eq!(fft_size, 1024);
                    assert_eq!(num_bands, 32);
                    assert_eq!(min_hz, 40.0);
                    assert_eq!(max_hz, 16_000.0);
                    assert!((smoothing - 0.5).abs() < 1e-6);
                    assert!((beat_sensitivity - 1.4).abs() < 1e-6);
                }
                RuntimeCommand::ParseCaptions { content, offset_sec, .. } => {
                    assert!(content.unwrap().contains("Hi"));
                    assert_eq!(offset_sec, 0.0);
                }
                RuntimeCommand::HighlightCode { code, language, theme } => {
                    assert!(code.contains("const x"));
                    assert_eq!(language, "ts");
                    assert_eq!(theme, "OneHalfDark");
                }
                other => panic!("unexpected command: {other:?}"),
            }
        }
    }

    #[test]
    fn m4_validation_rejects_nan_inf_and_invalid_ranges() {
        let mut scene = SceneDocument {
            id: "m4_nan_test".into(),
            width: 640,
            height: 360,
            fps: 30.0,
            total_frames: 30,
            background: Some(ColorRgba::BLACK),
            camera: None,
            preserve_3d: false,
            light_25d: None,
            motion_blur: None,
            fonts: vec![],
            images: vec![],
            image_sequences: vec![],
            videos: vec![VideoAsset {
                id: "v1".into(),
                path: "/tmp/dummy.mp4".into(),
            }],
            lotties: vec![],
            audio_tracks: vec![AudioTrack {
                path: "/tmp/dummy.wav".into(),
                start_frame: 0,
                volume: AnimatedNumber::constant(1.0),
                pan: AnimatedNumber::constant(1.5), // out of [-1, 1]
                lowpass_hz: None,
                highpass_hz: None,
                filter_q: 0.707,
                trim_start_sec: 0.0,
                duration_sec: Some(f64::NAN),
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                playback_rate: 1.0,
                loop_audio: false,
            }],
            frame_keys: None,
            layers: vec![
                LayerNode {
                    id: "bad_interp".into(),
                    from: 0,
                    duration: 30,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::Interpolate {
                            input_range: vec![0.0, f64::NAN, 10.0],
                            output_range: vec![0.0, 50.0, 100.0],
                            easing: Easing::CubicBezier {
                                x1: 1.5,
                                y1: 0.0,
                                x2: 0.5,
                                y2: 1.0,
                            },
                            extrapolate_left: Extrapolation::Clamp,
                            extrapolate_right: Extrapolation::Clamp,
                        },
                        y: AnimatedNumber::Spring {
                            from: 0.0,
                            to: f64::INFINITY,
                            delay: 0.0,
                            config: SpringConfig::default(),
                        },
                        opacity: AnimatedNumber::Samples {
                            values: vec![1.0, f64::NAN],
                        },
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
                    layout: None,
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str("hi"),
                        runs: vec![],
                        max_width: Some(-10.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: f32::NAN,
                        font_weight: 400,
                        italic: false,
                        color: AnimatedColor::Solid {
                            color: ColorRgba::WHITE,
                        },
                        background_color: None,
                        decoration: TextDecoration::None,
                        align: TextAlign::Left,
                        letter_spacing: f32::NAN,
                        stroke: None,
                        shadow: None,
                        max_lines: Some(0),
                        ellipsis: None,
                    },
                },
                LayerNode {
                    id: "bad_vid".into(),
                    from: 0,
                    duration: 30,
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
                        asset_id: "v1".into(),
                        width: AnimatedNumber::constant(320.0),
                        height: AnimatedNumber::constant(180.0),
                        fit: FitMode::Contain,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: f64::NAN,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: -0.5,
                    },
                },
            ],
        };
        let diags = validate_scene(&scene, false);
        let codes: std::collections::HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in [
            "INVALID_PAN",
            "INVALID_DURATION",
            "INVALID_CUBIC_BEZIER",
            "NON_FINITE_NUMBER",
            "INVALID_FONT_SIZE",
            "INVALID_MAX_WIDTH",
            "INVALID_MAX_LINES",
            "INVALID_TRIM",
            "INVALID_VOLUME",
        ] {
            assert!(
                codes.contains(expected),
                "expected diagnostic {expected}, got {diags:?}"
            );
        }

        // Valid scene passes cleanly
        scene.audio_tracks.clear();
        scene.layers.clear();
        assert!(validate_scene(&scene, false).is_empty());
    }

    #[test]
    fn m5a_layout_motion_blur_duplicate_id_crop_overflow_and_stroke_dash() {
        let layout_scene = SceneDocument {
            id: "m5a_layout_mb".into(),
            width: 320,
            height: 240,
            fps: 30.0,
            total_frames: 10,
            background: Some(ColorRgba::BLACK),
            camera: None,
            preserve_3d: false,
            light_25d: None,
            motion_blur: None,
            fonts: vec![],
            images: vec![],
            image_sequences: vec![],
            videos: vec![],
            lotties: vec![],
            audio_tracks: vec![],
            frame_keys: None,
            layers: vec![LayerNode {
                id: "flex_root".into(),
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
                kind: LayerKind::Layout {
                    display: LayoutDisplay::Flex,
                    width: LayoutLength::Px {
                        value: AnimatedNumber::constant(320.0),
                    },
                    height: LayoutLength::Px {
                        value: AnimatedNumber::constant(240.0),
                    },
                    padding: LayoutEdges::default(),
                    row_gap: AnimatedNumber::constant(0.0),
                    column_gap: AnimatedNumber::constant(0.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::NoWrap,
                    justify_content: LayoutAlignContent::Normal,
                    align_items: LayoutAlignItems::Stretch,
                    justify_items: LayoutAlignItems::Normal,
                    align_content: LayoutAlignContent::Normal,
                    grid_template_columns: vec![],
                    grid_template_rows: vec![],
                    clip_content: false,
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: None,
                    stroke: None,
                    children: vec![
                        LayerNode {
                            id: "dup_child".into(),
                            from: 0,
                            duration: 10,
                            visible: true,
                            cache_key: None,
                            transform: TransformSpec::default(),
                            blend_mode: BlendMode::SrcOver,
                            filter: None,
                            clip: None,
                            matte: None,
                            motion_blur: Some(MotionBlurSpec {
                                samples: 6,
                                shutter_angle: 180.0,
                                shutter_phase: -90.0,
                            }),
                            receive_light: true,
                            layout: None,
                            kind: LayerKind::Rect {
                                width: AnimatedNumber::constant(40.0),
                                height: AnimatedNumber::constant(40.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: Some(PaintFill::Solid {
                                    color: AnimatedColor::Solid {
                                        color: ColorRgba::WHITE,
                                    },
                                }),
                                stroke: Some(StrokeSpec {
                                    color: AnimatedColor::Solid {
                                        color: ColorRgba::WHITE,
                                    },
                                    fill: None,
                                    width: AnimatedNumber::constant(2.0),
                                    cap: StrokeCap::Butt,
                                    join: StrokeJoin::Miter,
                                    dash: vec![4.0, 2.0, 1.0], // odd length -> invalid
                                    dash_offset: AnimatedNumber::constant(0.0),
                                }),
                            },
                        },
                        LayerNode {
                            id: "dup_child".into(),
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
                                width: AnimatedNumber::constant(20.0),
                                height: AnimatedNumber::constant(20.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: None,
                                stroke: None,
                            },
                        },
                    ],
                },
            }],
        };

        assert!(scene_has_motion_blur(&layout_scene));
        assert_eq!(frame_motion_blur_samples(&layout_scene, 0), 6);

        let diags = validate_scene(&layout_scene, false);
        let codes: std::collections::HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains("DUPLICATE_LAYER_ID"), "got {diags:?}");
        assert!(codes.contains("INVALID_STROKE_DASH"), "got {diags:?}");

        let ro = RenderOptions {
            scale: 1.0,
            start_frame: None,
            end_frame: None,
            backend: BackendPreference::Auto,
            workers: None,
            chunks: None,
            muted: false,
            cache_budget_mb: None,
            outputs: vec![OutputSpec {
                output_path: "/tmp/out.mp4".into(),
                codec: VideoCodec::H264,
                encoder: EncoderPreference::Auto,
                alpha: false,
                width: None,
                height: None,
                crop: Some(CropSpec {
                    x: u32::MAX - 4,
                    y: 0,
                    width: 16,
                    height: 16,
                }),
                bitrate: None,
                crf: None,
                gop: None,
                preset: None,
                audio_bitrate: None,
                audio_sample_rate: Some(1234),
            }],
        };
        let rdiags = validate_render_options(&layout_scene, &ro);
        let rcodes: std::collections::HashSet<&str> = rdiags.iter().map(|d| d.code.as_str()).collect();
        assert!(rcodes.contains("CROP_OUT_OF_BOUNDS"), "got {rdiags:?}");
        assert!(rcodes.contains("INVALID_AUDIO_SAMPLE_RATE"), "got {rdiags:?}");
    }

    #[test]
    fn m5b_scene_document_schema_matches_committed_file_and_roundtrips() {
        let schema_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/scene-document.schema.json");
        let generated = serde_json::to_string_pretty(&scene_document_schema()).unwrap() + "\n";
        let committed = std::fs::read_to_string(&schema_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", schema_path.display()));
        assert_eq!(
            committed, generated,
            "schemas/scene-document.schema.json is out of sync with SceneDocument; regenerate it"
        );

        let schema_json: serde_json::Value = serde_json::from_str(&committed).unwrap();
        assert_eq!(schema_json["title"], "SceneDocument");
        assert!(schema_json["$defs"].is_object());

        for cmd in [
            RuntimeCommand::Schema,
            RuntimeCommand::StillBytes {
                scene: SceneDocument::default(),
                frame: 2,
                scale: 0.5,
                backend: BackendPreference::Cpu,
            },
            RuntimeCommand::CompareImages {
                path_a: "a.png".into(),
                path_b: "b.png".into(),
                diff_output_path: Some("diff.png".into()),
                channel_threshold: 4,
            },
        ] {
            let req = ProtocolRequest {
                magic: "FRMX".into(),
                version: PROTOCOL_VERSION,
                sdk_name: "test".into(),
                sdk_version: "0.3.0".into(),
                command: cmd,
            };
            let bytes = encode_request(&req).unwrap();
            let decoded = decode_request(&bytes).unwrap();
            assert_eq!(decoded.version, PROTOCOL_VERSION);
        }
    }
}
