//! framex-render: Dual-track (CPU zero-copy + GPU Metal/Vulkan) Skia 2D rendering core.

pub mod assets;
pub mod backend;
pub mod draw;
mod egl_headless;
pub mod layout;
pub mod lottie;

pub use assets::{
    decode_image_file_rgba, inspect_image_file, validate_scene_lotties, validate_scene_sksl,
    AssetPool, CachedLayerEntry, DecodedVideoFrame, ImageInspectInfo, RenderError,
    SharedImageSequenceCache, SharedLayerCache, SharedRgbaImage,
};
pub use backend::{probe_gpu, ActiveBackend, AsyncYuvFrame, GpuProbeInfo, RenderSession};
pub use layout::{fit_text_size, inspect_scene_layout, measure_text_metrics};

use framex_ir::ColorRgba;
use skia_safe::textlayout::{FontCollection, ParagraphBuilder, ParagraphStyle, TextStyle};
use skia_safe::{
    png_encoder, surfaces, AlphaType, Color, ColorType, Data, FontMgr, ImageInfo, Paint, Rect,
};

fn fast_png_options() -> png_encoder::Options {
    let mut opts = png_encoder::Options::default();
    opts.filter_flags = png_encoder::FilterFlag::SUB;
    opts.z_lib_level = 3;
    opts
}

/// Encodes an RGBA8888 pixel buffer to PNG bytes using Skia's native libpng encoder with ZERO input copy.
pub fn encode_rgba_png(
    rgba: &[u8],
    width: u32,
    height: u32,
    unpremul: bool,
) -> Result<Vec<u8>, RenderError> {
    let info = ImageInfo::new(
        (width as i32, height as i32),
        ColorType::RGBA8888,
        if unpremul {
            AlphaType::Unpremul
        } else {
            AlphaType::Premul
        },
        None,
    );
    // SAFETY: `data` and `img` are strictly dropped before `rgba` borrow ends at function return.
    let data = unsafe { Data::new_bytes(rgba) };
    let img = skia_safe::images::raster_from_data(&info, data, (width as usize) * 4)
        .ok_or(RenderError::PngEncode)?;
    let encoded = png_encoder::encode_image(None, &img, &fast_png_options())
        .ok_or(RenderError::PngEncode)?;
    let out = encoded.as_bytes().to_vec();
    drop(img);
    Ok(out)
}

/// Composites rendered tile RGBA buffers into a labeled QC contact sheet PNG (`f=<N>` badges).
pub fn compose_grid_png(
    tiles: &[(u32, Vec<u8>)],
    tile_w: u32,
    tile_h: u32,
    cols: u32,
    padding: u32,
    background: ColorRgba,
) -> Result<(Vec<u8>, u32, u32), RenderError> {
    let cols = cols.max(1);
    let rows = ((tiles.len() as u32) + cols - 1) / cols;
    let grid_w = cols * tile_w + (cols + 1) * padding;
    let grid_h = rows * tile_h + (rows + 1) * padding;

    let info = ImageInfo::new(
        (grid_w as i32, grid_h as i32),
        ColorType::RGBA8888,
        AlphaType::Premul,
        None,
    );
    let mut surface = surfaces::raster(&info, None, None).ok_or(RenderError::SurfaceInit {
        width: grid_w,
        height: grid_h,
    })?;
    let canvas = surface.canvas();
    canvas.clear(Color::from_argb(
        background.a,
        background.r,
        background.g,
        background.b,
    ));

    let mut fc = FontCollection::new();
    fc.set_default_font_manager(FontMgr::new(), None);

    let tile_info = ImageInfo::new(
        (tile_w as i32, tile_h as i32),
        ColorType::RGBA8888,
        AlphaType::Premul,
        None,
    );
    let mut badge_bg = Paint::default();
    badge_bg.set_color(Color::from_argb(175, 0, 0, 0));

    for (idx, (frame_num, rgba)) in tiles.iter().enumerate() {
        let r = (idx as u32) / cols;
        let c = (idx as u32) % cols;
        let gx = (padding + c * (tile_w + padding)) as f32;
        let gy = (padding + r * (tile_h + padding)) as f32;

        // SAFETY: `data` and `img` drop at the end of this iteration while `rgba` remains live.
        let data = unsafe { Data::new_bytes(rgba) };
        if let Some(img) = skia_safe::images::raster_from_data(&tile_info, data, (tile_w as usize) * 4) {
            canvas.draw_image(&img, (gx, gy), None);
        }

        // Frame badge
        canvas.draw_rect(Rect::from_xywh(gx + 8.0, gy + 8.0, 94.0, 28.0), &badge_bg);
        let pstyle = ParagraphStyle::new();
        let mut pb = ParagraphBuilder::new(&pstyle, &fc);
        let mut ts = TextStyle::new();
        ts.set_color(Color::WHITE);
        ts.set_font_size(16.0);
        pb.push_style(&ts);
        pb.add_text(format!("f={frame_num}"));
        let mut para = pb.build();
        para.layout(90.0);
        para.paint(canvas, (gx + 14.0, gy + 12.0));
    }

    let pixmap = surface.peek_pixels().ok_or(RenderError::ReadPixels)?;
    let mut png = Vec::with_capacity(((grid_w as usize) * (grid_h as usize)) / 4);
    if !png_encoder::encode(&pixmap, &mut png, &fast_png_options()) {
        return Err(RenderError::PngEncode);
    }
    Ok((png, grid_w, grid_h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use framex_ir::*;
    use std::collections::HashMap;

    fn sample_scene(transparent: bool) -> SceneDocument {
        SceneDocument {
            id: "render-test".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 10,
            background: if transparent {
                None
            } else {
                Some(ColorRgba::new(10, 20, 30, 255))
            },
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
            layers: vec![
                LayerNode {
                    id: "cached-card".into(),
                    from: 0,
                    duration: 10,
                    visible: true,
                    cache_key: Some("card-bg".into()),
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(20.0),
                        y: AnimatedNumber::constant(20.0),
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: Some(LayerFilter {
                        blur_sigma: AnimatedNumber::constant(0.0),
                        shadow: Some(DropShadowSpec {
                            offset_x: AnimatedNumber::constant(0.0),
                            offset_y: AnimatedNumber::constant(4.0),
                            blur: AnimatedNumber::constant(8.0),
                            color: AnimatedColor::solid(ColorRgba::new(0, 0, 0, 128)),
                        }),
                        ..Default::default()
                    }),
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(280.0),
                        height: AnimatedNumber::constant(140.0),
                        radius: AnimatedNumber::constant(16.0),
                        corner_radii: None,
                        fill: Some(PaintFill::LinearGradient {
                            x0: AnimatedNumber::constant(0.0),
                            y0: AnimatedNumber::constant(0.0),
                            x1: AnimatedNumber::constant(280.0),
                            y1: AnimatedNumber::constant(140.0),
                            stops: vec![
                                GradientStop {
                                    offset: AnimatedNumber::constant(0.0),
                                    color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                                },
                                GradientStop {
                                    offset: AnimatedNumber::constant(1.0),
                                    color: AnimatedColor::solid(ColorRgba::new(99, 102, 241, 255)),
                                },
                            ],
                        }),
                        stroke: None,
                    },
                },
                LayerNode {
                    id: "label".into(),
                    from: 0,
                    duration: 10,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(40.0),
                        y: AnimatedNumber::constant(64.0),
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
                        text: AnimatedString::static_str("framex 中文测试"),
                        runs: vec![],
                        max_width: Some(240.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 24.0,
                        font_weight: 700,
                        italic: false,
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        background_color: None,
                        decoration: TextDecoration::None,
                        align: TextAlign::Left,
                        letter_spacing: 0.0,
                        stroke: None,
                        shadow: None,
                        max_lines: None,
                        ellipsis: None,
                    },
                },
            ],
        }
    }

    #[test]
    fn cpu_zero_copy_cache_layer_and_transparent_alpha_work() {
        let scene = sample_scene(true);
        let assets = AssetPool::load(&scene, 64).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();
        assert_eq!(session.active_backend(), ActiveBackend::Cpu);

        let eval0 = evaluate_frame(&scene, 0);
        let px0 = session.render_to_rgba(&eval0, &HashMap::new(), true).unwrap();
        // Corner (0, 0) must remain fully transparent (alpha == 0)
        assert_eq!(px0[3], 0, "corner pixel must be transparent");
        // Inside card (160, 90) must be opaque
        let mid = (90 * 320 + 160) * 4;
        assert_eq!(px0[mid + 3], 255, "card center pixel must be opaque");

        // Second session (simulating another worker thread sharing Arc<AssetPool>) must hit shared LRU cache!
        let mut session2 = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();
        let eval1 = evaluate_frame(&scene, 1);
        let _px1 = session2.render_to_rgba(&eval1, &HashMap::new(), false).unwrap();
        let (hits, misses) = assets.layer_cache.stats();
        assert_eq!(misses, 1, "cache_key layer should only be baked once");
        assert_eq!(hits, 1, "second worker session must hit shared Arc LRU cache");

        let png = encode_rgba_png(&px0, 320, 180, true).unwrap();
        assert!(png.starts_with(b"\x89PNG"));
    }

    #[test]
    fn cached_layer_inside_translated_group_preserves_parent_transform_and_uses_tight_bounds() {
        let scene = SceneDocument {
            id: "group-cache".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 4,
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
                id: "grp".into(),
                from: 0,
                duration: 4,
                visible: true,
                cache_key: None,
                transform: TransformSpec {
                    x: AnimatedNumber::Interpolate {
                        input_range: vec![0.0, 3.0],
                        output_range: vec![10.0, 160.0],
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
                kind: LayerKind::Group {
                    preserve_3d: false,
                    children: vec![LayerNode {
                        id: "badge".into(),
                        from: 0,
                        duration: 4,
                        visible: true,
                        cache_key: Some("small-badge".into()),
                        transform: TransformSpec::default(),
                        blend_mode: BlendMode::SrcOver,
                        filter: None,
                        clip: None,
                        matte: None,
                        motion_blur: None,
                        receive_light: true,
            layout: None,
                        kind: LayerKind::Rect {
                            width: AnimatedNumber::constant(40.0),
                            height: AnimatedNumber::constant(30.0),
                            radius: AnimatedNumber::constant(0.0),
                            corner_radii: None,
                            fill: Some(PaintFill::Solid {
                                color: AnimatedColor::solid(ColorRgba::new(255, 0, 0, 255)),
                            }),
                            stroke: None,
                        },
                    }],
                },
            }],
        };

        let assets = AssetPool::load(&scene, 64).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();

        // Frame 0: group at x=10, y=40 -> red rect spans x=[10, 50), y=[40, 70)
        let px0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let p_old = (55 * 320 + 25) * 4;
        let p_new = (55 * 320 + 175) * 4;
        assert_eq!(px0[p_old], 255, "frame 0 badge should be at x=25");
        assert_eq!(px0[p_new], 0, "frame 0 x=175 should be black");

        // Tight bounds check: baked image should be ~40x30, NOT full 320x180!
        let cached = assets.layer_cache.get("small-badge@1.000").expect("badge cached");
        assert!(cached.image.width <= 48 && cached.image.height <= 38, "expected tight cache bounds, got {}x{}", cached.image.width, cached.image.height);

        // Frame 3: group moved to x=160, y=40 -> cached red rect MUST move to x=[160, 200)!
        let px3 = session.render_to_rgba(&evaluate_frame(&scene, 3), &HashMap::new(), false).unwrap();
        assert_eq!(px3[p_old], 0, "frame 3 old x=25 should now be black");
        assert_eq!(px3[p_new], 255, "frame 3 cached badge must follow parent group to x=175");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_gpu_backend_renders_offscreen_on_macos() {
        let scene = sample_scene(false);
        let assets = AssetPool::load(&scene, 64).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Gpu, assets).unwrap();
        assert_eq!(session.active_backend(), ActiveBackend::Metal);
        let eval = evaluate_frame(&scene, 0);
        let px = session.render_to_rgba(&eval, &HashMap::new(), false).unwrap();
        // Corner (0, 0) should be background (10, 20, 30, 255)
        assert_eq!(&px[0..4], &[10, 20, 30, 255]);
        // Center of gradient card should not be background
        let mid = (90 * 320 + 160) * 4;
        assert_ne!(&px[mid..mid + 3], &[10, 20, 30]);

        // Also verify double-buffered GPU async YUV420 shader readback!
        assert!(session.supports_async_gpu_yuv());
        assert!(session.enable_ring_buffers(2) >= 2);
        session.enqueue_async_yuv420(0, &eval, &HashMap::new()).unwrap();
        session.enqueue_async_yuv420(1, &eval, &HashMap::new()).unwrap();
        let mut got = 0usize;
        session
            .poll_async_yuv420::<RenderError, _>(true, |_tag, frame| {
                let yuv = frame.expect("Metal GPU async YUV420 readback must succeed");
                let (y, ys) = yuv.y_plane();
                let (u, us) = yuv.u_plane();
                let (v, vs) = yuv.v_plane();
                assert!(ys >= 320 && us >= 160 && vs >= 160);
                // Corner (0,0) is dark bg (10,20,30) -> low luma Y < 45; center card is bright cyan-indigo -> high luma Y > 110
                assert!(y[0] < 45, "corner luma should be dark, got {}", y[0]);
                assert!(y[90 * ys + 160] > 110, "card center luma should be bright, got {}", y[90 * ys + 160]);
                assert!(u.len() >= 90 * us && v.len() >= 90 * vs);
                got += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(got, 2);
    }

    fn empty_scene(width: u32, height: u32, total_frames: u32, layers: Vec<LayerNode>) -> SceneDocument {
        SceneDocument {
            id: "p0-test".into(),
            width,
            height,
            fps: 30.0,
            total_frames,
            background: Some(ColorRgba::BLACK),
            layers,
            ..Default::default()
        }
    }

    fn px_at(buf: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * width + x) * 4) as usize;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    }

    #[test]
    fn p0_1_perspective_3d_skew_and_corner_pin() {
        // 1. Corner Pin warps a 100x100 red rect onto trapezoid [(100,20),(220,40),(260,160),(60,140)]
        let pin_layer = LayerNode {
            id: "pinned".into(),
            from: 0,
            duration: 10,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                corner_pin: Some(CornerPinSpec {
                    src: None,
                    dst: [
                        AnimatedPoint2::constant(100.0, 20.0),
                        AnimatedPoint2::constant(220.0, 40.0),
                        AnimatedPoint2::constant(260.0, 160.0),
                        AnimatedPoint2::constant(60.0, 140.0),
                    ],
                }),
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
                width: AnimatedNumber::constant(100.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(240, 20, 20, 255)),
                }),
                stroke: None,
            },
        };
        let scene = empty_scene(320, 180, 10, vec![pin_layer]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let rgba = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();

        // Inside trapezoid center (160, 90) must be bright red
        assert!(px_at(&rgba, 320, 160, 90)[0] > 200);
        // Original un-warped top-left (10, 10) must be black background
        assert_eq!(px_at(&rgba, 320, 10, 10)[0], 0);
        // Outside left slant (65, 30) must be black, bottom-right inside (240, 150) must be red
        assert_eq!(px_at(&rgba, 320, 65, 30)[0], 0);
        assert!(px_at(&rgba, 320, 240, 150)[0] > 200);

        // 2. 3D perspective + rotate_y=55 foreshortens horizontal extent compared to flat 2D
        let mut flat_layer = LayerNode {
            id: "card3d".into(),
            from: 0,
            duration: 10,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::constant(60.0),
                y: AnimatedNumber::constant(40.0),
                anchor_x: AnimatedNumber::constant(100.0),
                anchor_y: AnimatedNumber::constant(50.0),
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
                width: AnimatedNumber::constant(200.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(0, 220, 0, 255)),
                }),
                stroke: None,
            },
        };
        let scene_flat = empty_scene(320, 180, 10, vec![flat_layer.clone()]);
        flat_layer.transform.perspective = AnimatedNumber::constant(350.0);
        flat_layer.transform.rotate_y_deg = AnimatedNumber::constant(55.0);
        flat_layer.transform.skew_x_deg = AnimatedNumber::constant(10.0);
        let scene_3d = empty_scene(320, 180, 10, vec![flat_layer]);

        let a_flat = AssetPool::load(&scene_flat, 32).unwrap();
        let mut s_flat = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_flat).unwrap();
        let px_flat = s_flat.render_to_rgba(&evaluate_frame(&scene_flat, 0), &HashMap::new(), false).unwrap();

        let a_3d = AssetPool::load(&scene_3d, 32).unwrap();
        let mut s_3d = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_3d).unwrap();
        let px_3d = s_3d.render_to_rgba(&evaluate_frame(&scene_3d, 0), &HashMap::new(), false).unwrap();

        let green_flat = px_flat.chunks_exact(4).filter(|p| p[1] > 150).count();
        let green_3d = px_3d.chunks_exact(4).filter(|p| p[1] > 150).count();
        assert!(
            green_3d > 1000 && green_3d < green_flat * 8 / 10,
            "3D perspective+rotateY must visibly foreshorten card: flat={green_flat}, 3d={green_3d}"
        );
        // Right edge (255, 90) is green in flat 2D, but pulled inward under 55deg Y-rotation
        assert!(px_at(&px_flat, 320, 255, 90)[1] > 150);
        assert_eq!(px_at(&px_3d, 320, 255, 90)[1], 0);
    }

    #[test]
    fn p0_2_inverted_animated_clip_and_alpha_luma_matte() {
        // 1. Inverted animated circle clip punches an expanding hole in a red rect
        let clip_layer = LayerNode {
            id: "holed".into(),
            from: 0,
            duration: 10,
            visible: true,
            cache_key: None,
            transform: TransformSpec::default(),
            blend_mode: BlendMode::SrcOver,
            filter: None,
            clip: Some(ClipSpec::Circle {
                cx: AnimatedNumber::constant(160.0),
                cy: AnimatedNumber::constant(90.0),
                radius: AnimatedNumber::Interpolate {
                    input_range: vec![0.0, 5.0],
                    output_range: vec![20.0, 60.0],
                    easing: Easing::Linear,
                    extrapolate_left: Extrapolation::Clamp,
                    extrapolate_right: Extrapolation::Clamp,
                },
                invert: true,
            }),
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
                    color: AnimatedColor::solid(ColorRgba::new(230, 30, 30, 255)),
                }),
                stroke: None,
            },
        };
        let scene = empty_scene(320, 180, 10, vec![clip_layer]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f5 = session.render_to_rgba(&evaluate_frame(&scene, 5), &HashMap::new(), false).unwrap();

        // Center (160, 90) punched out to black on both frames; corner (10, 10) remains red
        assert_eq!(px_at(&f0, 320, 160, 90)[0], 0);
        assert!(px_at(&f0, 320, 10, 10)[0] > 200);
        // (195, 90) is 35px from center: red at f=0 (r=20), punched out at f=5 (r=60)!
        assert!(px_at(&f0, 320, 195, 90)[0] > 200);
        assert_eq!(px_at(&f5, 320, 195, 90)[0], 0);

        // 2. Luma Matte vs LumaInverted Matte (opaque matte: left=white luma=1, right=black luma=0)
        let make_luma_matte_scene = |mode: MatteMode| {
            let matte_group = LayerNode {
                id: "matte-grp".into(),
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
                kind: LayerKind::Group {
                    preserve_3d: false,
                    children: vec![
                        LayerNode {
                            id: "white-left".into(),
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
                                width: AnimatedNumber::constant(160.0),
                                height: AnimatedNumber::constant(180.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: Some(PaintFill::Solid {
                                    color: AnimatedColor::solid(ColorRgba::WHITE),
                                }),
                                stroke: None,
                            },
                        },
                        LayerNode {
                            id: "black-right".into(),
                            from: 0,
                            duration: 10,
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
                            kind: LayerKind::Rect {
                                width: AnimatedNumber::constant(160.0),
                                height: AnimatedNumber::constant(180.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: Some(PaintFill::Solid {
                                    color: AnimatedColor::solid(ColorRgba::BLACK),
                                }),
                                stroke: None,
                            },
                        },
                    ],
                },
            };
            empty_scene(
                320,
                180,
                10,
                vec![LayerNode {
                    id: "blue-matted".into(),
                    from: 0,
                    duration: 10,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec::default(),
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: Some(MatteSpec {
                        mode,
                        layer: Box::new(matte_group),
                    }),
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(320.0),
                        height: AnimatedNumber::constant(180.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(20, 60, 240, 255)),
                        }),
                        stroke: None,
                    },
                }],
            )
        };

        let sl = make_luma_matte_scene(MatteMode::Luma);
        let al = AssetPool::load(&sl, 32).unwrap();
        let mut ses_l = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, al).unwrap();
        let pl = ses_l.render_to_rgba(&evaluate_frame(&sl, 0), &HashMap::new(), false).unwrap();
        assert!(px_at(&pl, 320, 60, 90)[2] > 200, "Luma matte must keep white-lit left half");
        assert_eq!(px_at(&pl, 320, 260, 90)[2], 0, "Luma matte must hide black right half");

        let sli = make_luma_matte_scene(MatteMode::LumaInverted);
        let ali = AssetPool::load(&sli, 32).unwrap();
        let mut ses_li = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, ali).unwrap();
        let pli = ses_li.render_to_rgba(&evaluate_frame(&sli, 0), &HashMap::new(), false).unwrap();
        assert_eq!(px_at(&pli, 320, 60, 90)[2], 0, "LumaInverted must hide white left half");
        assert!(px_at(&pli, 320, 260, 90)[2] > 200, "LumaInverted must keep black right half");
    }

    #[test]
    fn p0_3_sprite_sheet_crop_and_streaming_image_sequence_lru() {
        let dir = tempfile::tempdir().unwrap();

        // Build a 64x64 2x2 sprite sheet PNG: TL=red, TR=green, BL=blue, BR=yellow
        let mut atlas_rgba = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            for x in 0..64 {
                let c: [u8; 4] = match (x >= 32, y >= 32) {
                    (false, false) => [240, 10, 10, 255],
                    (true, false) => [10, 240, 10, 255],
                    (false, true) => [10, 10, 240, 255],
                    (true, true) => [240, 240, 10, 255],
                };
                let idx = (y * 64 + x) * 4;
                atlas_rgba[idx..idx + 4].copy_from_slice(&c);
            }
        }
        let atlas_path = dir.path().join("atlas.png");
        std::fs::write(&atlas_path, encode_rgba_png(&atlas_rgba, 64, 64, false).unwrap()).unwrap();

        // Build 3 streaming sequence PNGs: seq_001.png (red), seq_002.png (green), seq_003.png (blue)
        let seq_colors: [[u8; 4]; 3] = [
            [235, 20, 20, 255],
            [20, 235, 20, 255],
            [20, 20, 235, 255],
        ];
        for (i, col) in seq_colors.iter().enumerate() {
            let mut buf = vec![0u8; 32 * 32 * 4];
            for px in buf.chunks_exact_mut(4) {
                px.copy_from_slice(col);
            }
            let p = dir.path().join(format!("seq_{:03}.png", i + 1));
            std::fs::write(&p, encode_rgba_png(&buf, 32, 32, false).unwrap()).unwrap();
        }

        let mut scene = empty_scene(
            160,
            80,
            4,
            vec![
                LayerNode {
                    id: "sprite".into(),
                    from: 0,
                    duration: 4,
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
                        asset_id: "atlas".into(),
                        width: AnimatedNumber::constant(80.0),
                        height: AnimatedNumber::constant(80.0),
                        fit: FitMode::Fill,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Loop,
                        src_rect: None,
                        sprite_sheet: Some(SpriteSheetSpec {
                            cols: 2,
                            rows: 2,
                            cell_index: AnimatedNumber::Samples {
                                values: vec![0.0, 1.0, 2.0, 3.0],
                            },
                        }),
                    },
                },
                LayerNode {
                    id: "seq".into(),
                    from: 0,
                    duration: 4,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(80.0),
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    matte: None,
                    motion_blur: None,
                    receive_light: true,
            layout: None,
                    kind: LayerKind::ImageSequence {
                        asset_id: "anim_seq".into(),
                        width: AnimatedNumber::constant(80.0),
                        height: AnimatedNumber::constant(80.0),
                        fit: FitMode::Fill,
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fps: None,
                        frame_index: None,
                        overflow: VideoOverflow::Loop,
                        src_rect: None,
                    },
                },
            ],
        );
        scene.images.push(ImageAsset {
            id: "atlas".into(),
            path: atlas_path.to_string_lossy().into(),
        });
        scene.image_sequences.push(ImageSequenceAsset {
            id: "anim_seq".into(),
            paths: vec![],
            path_template: Some(dir.path().join("seq_%03d.png").to_string_lossy().into()),
            start_number: 1,
            count: 3,
        });

        let assets = AssetPool::load(&scene, 32).unwrap();
        // Streaming proof: ZERO sequence frames decoded eagerly during AssetPool::load!
        assert_eq!(assets.sequence_cache.stats(), (0, 0, 0));

        let mut session = RenderSession::new(160, 80, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f1 = session.render_to_rgba(&evaluate_frame(&scene, 1), &HashMap::new(), false).unwrap();
        let f2 = session.render_to_rgba(&evaluate_frame(&scene, 2), &HashMap::new(), false).unwrap();
        let f3 = session.render_to_rgba(&evaluate_frame(&scene, 3), &HashMap::new(), false).unwrap();

        // Sprite cells: 0=red, 1=green, 2=blue, 3=yellow
        assert!(px_at(&f0, 160, 40, 40)[0] > 200 && px_at(&f0, 160, 40, 40)[1] < 40);
        assert!(px_at(&f1, 160, 40, 40)[1] > 200 && px_at(&f1, 160, 40, 40)[0] < 40);
        assert!(px_at(&f2, 160, 40, 40)[2] > 200 && px_at(&f2, 160, 40, 40)[0] < 40);
        assert!(px_at(&f3, 160, 40, 40)[0] > 200 && px_at(&f3, 160, 40, 40)[1] > 200 && px_at(&f3, 160, 40, 40)[2] < 40);

        // Sequence frames (Loop over 3 frames): 0=red, 1=green, 2=blue, 3=red (LRU cache hit!)
        assert!(px_at(&f0, 160, 120, 40)[0] > 200);
        assert!(px_at(&f1, 160, 120, 40)[1] > 200);
        assert!(px_at(&f2, 160, 120, 40)[2] > 200);
        assert!(px_at(&f3, 160, 120, 40)[0] > 200);

        let (hits, misses, used_bytes) = assets.sequence_cache.stats();
        assert_eq!(misses, 3, "each unique sequence frame decoded once");
        assert_eq!(hits, 1, "looped frame 3 must hit LRU cache");
        assert!(used_bytes > 0);
    }

    #[test]
    fn p0_4_sksl_shader_color_adjust_dilate_outline_and_validation() {
        // 1. Morphological white die-cut outline (dilate width=6) around a red 40x40 square at (140, 70)
        let outlined = LayerNode {
            id: "diecut".into(),
            from: 0,
            duration: 5,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::constant(140.0),
                y: AnimatedNumber::constant(70.0),
                ..Default::default()
            },
            blend_mode: BlendMode::SrcOver,
            filter: Some(LayerFilter {
                outline: Some(OutlineFilterSpec {
                    width: AnimatedNumber::constant(6.0),
                    color: AnimatedColor::solid(ColorRgba::WHITE),
                    blur: AnimatedNumber::constant(0.0),
                }),
                ..Default::default()
            }),
            clip: None,
            matte: None,
            motion_blur: None,
            receive_light: true,
            layout: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(40.0),
                height: AnimatedNumber::constant(40.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(235, 25, 25, 255)),
                }),
                stroke: None,
            },
        };
        let scene_ol = empty_scene(320, 180, 5, vec![outlined]);
        let a_ol = AssetPool::load(&scene_ol, 32).unwrap();
        let mut s_ol = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_ol).unwrap();
        let px_ol = s_ol.render_to_rgba(&evaluate_frame(&scene_ol, 0), &HashMap::new(), false).unwrap();
        // Inside center (160, 90): red; 3px outside edge (183, 90): white outline; far (210, 90): black
        assert!(px_at(&px_ol, 320, 160, 90)[0] > 200 && px_at(&px_ol, 320, 160, 90)[1] < 50);
        let edge = px_at(&px_ol, 320, 183, 90);
        assert!(edge[0] > 200 && edge[1] > 200 && edge[2] > 200, "expected white die-cut outline, got {edge:?}");
        assert_eq!(px_at(&px_ol, 320, 210, 90)[0], 0);

        // 2. ColorAdjust saturation=0 turns pure red into neutral gray (R==G==B)
        // + SkSL LayerFilter swaps R and B channels (with uniform gain)
        let mut uniforms = HashMap::new();
        uniforms.insert(
            "u_gain".to_string(),
            ShaderUniformValue::Float {
                value: AnimatedNumber::constant(1.0),
            },
        );
        let sksl_layer = LayerNode {
            id: "sksl-rb-swap".into(),
            from: 0,
            duration: 5,
            visible: true,
            cache_key: None,
            transform: TransformSpec::default(),
            blend_mode: BlendMode::SrcOver,
            filter: Some(LayerFilter {
                shader: Some(SkslShaderSpec {
                    sksl: "uniform shader image; uniform float u_gain; half4 main(float2 p) { half4 c = image.eval(p); return half4(c.b * u_gain, c.g, c.r * u_gain, c.a); }".into(),
                    child_name: "image".into(),
                    sample_radius: 0.0,
                    uniforms,
                    image_uniforms: HashMap::new(),
                }),
                ..Default::default()
            }),
            clip: None,
            matte: None,
            motion_blur: None,
            receive_light: true,
            layout: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(120.0),
                height: AnimatedNumber::constant(120.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(240, 10, 10, 255)),
                }),
                stroke: None,
            },
        };
        let desat_layer = LayerNode {
            id: "desat".into(),
            from: 0,
            duration: 5,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::constant(160.0),
                ..Default::default()
            },
            blend_mode: BlendMode::SrcOver,
            filter: Some(LayerFilter {
                color_adjust: Some(ColorAdjustSpec {
                    saturation: AnimatedNumber::constant(0.0),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            clip: None,
            matte: None,
            motion_blur: None,
            receive_light: true,
            layout: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(120.0),
                height: AnimatedNumber::constant(120.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(240, 20, 20, 255)),
                }),
                stroke: None,
            },
        };
        let scene_fx = empty_scene(320, 180, 5, vec![sksl_layer, desat_layer]);
        assert!(validate_scene_sksl(&scene_fx).is_empty(), "valid SkSL must pass validation");
        let a_fx = AssetPool::load(&scene_fx, 32).unwrap();
        let mut s_fx = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_fx).unwrap();
        let px_fx = s_fx.render_to_rgba(&evaluate_frame(&scene_fx, 0), &HashMap::new(), false).unwrap();

        let swapped = px_at(&px_fx, 320, 60, 60);
        assert!(swapped[2] > 200 && swapped[0] < 30, "SkSL must swap red->blue, got {swapped:?}");
        let gray = px_at(&px_fx, 320, 220, 60);
        assert!(
            gray[0] > 30 && (gray[0] as i32 - gray[1] as i32).abs() <= 2 && (gray[1] as i32 - gray[2] as i32).abs() <= 2,
            "saturation=0 must produce neutral gray, got {gray:?}"
        );

        // 3. Fail-closed SkSL validation catches compile error & missing child shader
        let bad_sksl_scene = empty_scene(
            100,
            100,
            5,
            vec![LayerNode {
                id: "bad-sksl".into(),
                from: 0,
                duration: 5,
                visible: true,
                cache_key: None,
                transform: TransformSpec::default(),
                blend_mode: BlendMode::SrcOver,
                filter: Some(LayerFilter {
                    shader: Some(SkslShaderSpec {
                        sksl: "not valid sksl syntax {{{".into(),
                        child_name: "image".into(),
                        sample_radius: 0.0,
                        uniforms: HashMap::new(),
                        image_uniforms: HashMap::new(),
                    }),
                    ..Default::default()
                }),
                clip: None,
                matte: None,
                motion_blur: None,
                receive_light: true,
            layout: None,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(50.0),
                    height: AnimatedNumber::constant(50.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                    }),
                    stroke: None,
                },
            }],
        );
        let diags = validate_scene_sksl(&bad_sksl_scene);
        assert!(diags.iter().any(|d| d.code == "SKSL_COMPILE_ERROR"));
    }

    #[test]
    fn p0_5_dynamic_path_trim_and_dash_offset() {
        // Horizontal line from x=20 to x=300 (length=280): trim_end=0.5 stops at x=160!
        let trimmed_path = LayerNode {
            id: "trim-line".into(),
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
            kind: LayerKind::Path {
                d: AnimatedString::Samples {
                    values: vec![
                        "M 20 50 L 300 50".into(),
                        "M 20 120 L 300 120".into(),
                    ],
                },
                trim_start: AnimatedNumber::constant(0.0),
                trim_end: AnimatedNumber::constant(0.5),
                trim_offset: AnimatedNumber::constant(0.0),
                fill: None,
                stroke: Some(StrokeSpec {
                    color: AnimatedColor::solid(ColorRgba::new(255, 255, 255, 255)),
                    fill: None,
                    width: AnimatedNumber::constant(10.0),
                    cap: StrokeCap::Butt,
                    join: StrokeJoin::Miter,
                    dash: vec![],
                    dash_offset: AnimatedNumber::constant(0.0),
                }),
            },
        };

        // Dashed line (dash=[20, 20]): frame 0 dash_offset=0 (x=50 is in gap [40,60)),
        // frame 1 dash_offset=20 (shifts phase so x=50 is in solid dash!)
        let dashed_line = LayerNode {
            id: "dash-line".into(),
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
            kind: LayerKind::Path {
                d: AnimatedString::static_str("M 20 155 L 300 155"),
                trim_start: AnimatedNumber::constant(0.0),
                trim_end: AnimatedNumber::constant(1.0),
                trim_offset: AnimatedNumber::constant(0.0),
                fill: None,
                stroke: Some(StrokeSpec {
                    color: AnimatedColor::solid(ColorRgba::new(0, 240, 255, 255)),
                    fill: None,
                    width: AnimatedNumber::constant(10.0),
                    cap: StrokeCap::Butt,
                    join: StrokeJoin::Miter,
                    dash: vec![20.0, 20.0],
                    dash_offset: AnimatedNumber::Samples {
                        values: vec![0.0, 20.0],
                    },
                }),
            },
        };

        let scene = empty_scene(320, 180, 10, vec![trimmed_path, dashed_line]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f1 = session.render_to_rgba(&evaluate_frame(&scene, 1), &HashMap::new(), false).unwrap();

        // Trim at frame 0 (y=50): x=100 drawn, x=240 trimmed away!
        assert!(px_at(&f0, 320, 100, 50)[0] > 200);
        assert_eq!(px_at(&f0, 320, 240, 50)[0], 0);
        // Dynamic SVG path `d` moved from y=50 to y=120 at frame 1!
        assert_eq!(px_at(&f1, 320, 100, 50)[0], 0);
        assert!(px_at(&f1, 320, 100, 120)[0] > 200);
        assert_eq!(px_at(&f1, 320, 240, 120)[0], 0);

        // Dash offset shift at y=155, x=50 (starts at x=20: [20..40) on, [40..60) off at offset=0; inverted at offset=20)
        assert_eq!(px_at(&f0, 320, 50, 155)[2], 0, "x=50 must be in dash gap at dash_offset=0");
        assert!(px_at(&f1, 320, 50, 155)[2] > 200, "x=50 must be lit after dash_offset=20 shift");
    }

    #[test]
    fn p1_6_mesh_warp_coons_patch_and_grid_deformation() {
        let dir = tempfile::tempdir().unwrap();
        // 64x64 two-tone texture: left half (x < 32) pure red, right half (x >= 32) pure blue
        let mut tex_rgba = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            for x in 0..64 {
                let c: [u8; 4] = if x < 32 {
                    [240, 15, 15, 255]
                } else {
                    [15, 15, 240, 255]
                };
                let idx = (y * 64 + x) * 4;
                tex_rgba[idx..idx + 4].copy_from_slice(&c);
            }
        }
        let tex_path = dir.path().join("split.png");
        std::fs::write(&tex_path, encode_rgba_png(&tex_rgba, 64, 64, false).unwrap()).unwrap();

        // 1. Coons Patch with top edge strongly bowed downward so (160, 40) falls OUTSIDE the patch
        let coons_layer = LayerNode {
            id: "coons".into(),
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
            kind: LayerKind::MeshWarp {
                asset_id: Some("split".into()),
                src_rect: None,
                fill: None,
                color_blend_mode: BlendMode::Modulate,
                mesh: MeshWarpMode::CoonsPatch {
                    cubics: [
                        AnimatedPoint2::constant(40.0, 20.0),   // TL
                        AnimatedPoint2::constant(100.0, 140.0), // top c1 (bowed down!)
                        AnimatedPoint2::constant(220.0, 140.0), // top c2 (bowed down!)
                        AnimatedPoint2::constant(280.0, 20.0),  // TR
                        AnimatedPoint2::constant(280.0, 66.0),  // right c1
                        AnimatedPoint2::constant(280.0, 113.0), // right c2
                        AnimatedPoint2::constant(280.0, 160.0), // BR
                        AnimatedPoint2::constant(200.0, 160.0), // bottom c1
                        AnimatedPoint2::constant(120.0, 160.0), // bottom c2
                        AnimatedPoint2::constant(40.0, 160.0),  // BL
                        AnimatedPoint2::constant(40.0, 113.0),  // left c1
                        AnimatedPoint2::constant(40.0, 66.0),   // left c2
                    ],
                    colors: None,
                    tex_coords: None,
                },
            },
        };
        let mut scene_coons = empty_scene(320, 180, 10, vec![coons_layer]);
        scene_coons.images.push(ImageAsset {
            id: "split".into(),
            path: tex_path.to_string_lossy().into(),
        });
        let a_coons = AssetPool::load(&scene_coons, 32).unwrap();
        let mut s_coons = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_coons).unwrap();
        let px_coons = s_coons
            .render_to_rgba(&evaluate_frame(&scene_coons, 0), &HashMap::new(), false)
            .unwrap();

        // Top-center (160, 40) must be black background because top cubic bowed downward
        assert_eq!(px_at(&px_coons, 320, 160, 40)[0], 0);
        assert_eq!(px_at(&px_coons, 320, 160, 40)[2], 0);
        // Lower-left inside patch (110, 135) must map to RED texture half; lower-right (210, 135) to BLUE
        let left_c = px_at(&px_coons, 320, 110, 135);
        let right_c = px_at(&px_coons, 320, 210, 135);
        assert!(left_c[0] > 200 && left_c[2] < 40, "expected red Coons left, got {left_c:?}");
        assert!(right_c[2] > 200 && right_c[0] < 40, "expected blue Coons right, got {right_c:?}");

        // 2. 2x2 Grid Warp: center vertex (idx 4) animates right from x=160 (f=0) to x=240 (f=5),
        // pulling the red/blue UV seam past x=200!
        let center_x = AnimatedNumber::Interpolate {
            input_range: vec![0.0, 5.0],
            output_range: vec![160.0, 240.0],
            easing: Easing::Linear,
            extrapolate_left: Extrapolation::Clamp,
            extrapolate_right: Extrapolation::Clamp,
        };
        let grid_layer = LayerNode {
            id: "grid".into(),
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
            kind: LayerKind::MeshWarp {
                asset_id: Some("split".into()),
                src_rect: None,
                fill: None,
                color_blend_mode: BlendMode::Modulate,
                mesh: MeshWarpMode::Grid {
                    cols: 2,
                    rows: 2,
                    points: vec![
                        AnimatedPoint2::constant(40.0, 20.0),
                        AnimatedPoint2::constant(160.0, 20.0),
                        AnimatedPoint2::constant(280.0, 20.0),
                        AnimatedPoint2::constant(40.0, 90.0),
                        AnimatedPoint2 {
                            x: center_x,
                            y: AnimatedNumber::constant(90.0),
                        },
                        AnimatedPoint2::constant(280.0, 90.0),
                        AnimatedPoint2::constant(40.0, 160.0),
                        AnimatedPoint2::constant(160.0, 160.0),
                        AnimatedPoint2::constant(280.0, 160.0),
                    ],
                    colors: None,
                },
            },
        };
        let mut scene_grid = empty_scene(320, 180, 10, vec![grid_layer]);
        scene_grid.images.push(ImageAsset {
            id: "split".into(),
            path: tex_path.to_string_lossy().into(),
        });
        let a_grid = AssetPool::load(&scene_grid, 32).unwrap();
        let mut s_grid = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_grid).unwrap();
        let g0 = s_grid.render_to_rgba(&evaluate_frame(&scene_grid, 0), &HashMap::new(), false).unwrap();
        let g5 = s_grid.render_to_rgba(&evaluate_frame(&scene_grid, 5), &HashMap::new(), false).unwrap();

        let probe0 = px_at(&g0, 320, 200, 90);
        let probe5 = px_at(&g5, 320, 200, 90);
        assert!(probe0[2] > 200 && probe0[0] < 40, "at f=0 (200,90) must be blue, got {probe0:?}");
        assert!(probe5[0] > 200 && probe5[2] < 40, "at f=5 (200,90) must warp into red, got {probe5:?}");
    }

    #[test]
    fn p1_7_cross_platform_thorvg_lottie_rendering_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        // Minimal valid Lottie v5.5.2 (200x200, 30fps, 30 frames): orange 40x40 square slides x=30 -> x=170
        let lottie_json = r#"{
            "v": "5.5.2",
            "fr": 30,
            "ip": 0,
            "op": 30,
            "w": 200,
            "h": 200,
            "nm": "sliding_box",
            "ddd": 0,
            "assets": [],
            "layers": [{
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "box",
                "sr": 1,
                "ks": {
                    "o": { "a": 0, "k": 100 },
                    "r": { "a": 0, "k": 0 },
                    "p": {
                        "a": 1,
                        "k": [
                            { "t": 0, "s": [30, 100, 0], "e": [170, 100, 0], "i": { "x": 1, "y": 1 }, "o": { "x": 0, "y": 0 } },
                            { "t": 29, "s": [170, 100, 0] }
                        ]
                    },
                    "a": { "a": 0, "k": [0, 0, 0] },
                    "s": { "a": 0, "k": [100, 100, 100] }
                },
                "ao": 0,
                "shapes": [{
                    "ty": "gr",
                    "it": [
                        { "ty": "rc", "d": 1, "s": { "a": 0, "k": [40, 40] }, "p": { "a": 0, "k": [0, 0] }, "r": { "a": 0, "k": 0 } },
                        { "ty": "fl", "c": { "a": 0, "k": [0.95, 0.45, 0.05, 1] }, "o": { "a": 0, "k": 100 } },
                        { "ty": "tr", "p": { "a": 0, "k": [0, 0] }, "a": { "a": 0, "k": [0, 0] }, "s": { "a": 0, "k": [100, 100] }, "r": { "a": 0, "k": 0 }, "o": { "a": 0, "k": 100 } }
                    ]
                }],
                "ip": 0,
                "op": 30,
                "st": 0
            }]
        }"#;
        let lot_path = dir.path().join("slide.json");
        std::fs::write(&lot_path, lottie_json).unwrap();

        let bad_lot_path = dir.path().join("broken.json");
        std::fs::write(&bad_lot_path, "{ not valid lottie }").unwrap();

        let mut bad_scene = empty_scene(200, 200, 30, vec![]);
        bad_scene.lotties.push(LottieAsset {
            id: "broken".into(),
            path: bad_lot_path.to_string_lossy().into(),
        });
        let bad_diags = validate_scene_lotties(&bad_scene);
        assert!(
            bad_diags.iter().any(|d| d.code == "INVALID_LOTTIE_ASSET"),
            "malformed Lottie JSON must fail validation, got {bad_diags:?}"
        );

        let mut scene = empty_scene(
            200,
            200,
            30,
            vec![LayerNode {
                id: "lot1".into(),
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
                    asset_id: "slide".into(),
                    width: AnimatedNumber::constant(200.0),
                    height: AnimatedNumber::constant(200.0),
                    fit: FitMode::Contain,
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    trim_start_sec: 0.0,
                    playback_rate: 1.0,
                    frame: None,
                    overflow: VideoOverflow::Hold,
                },
            }],
        );
        scene.lotties.push(LottieAsset {
            id: "slide".into(),
            path: lot_path.to_string_lossy().into(),
        });
        assert!(validate_scene_lotties(&scene).is_empty());

        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(200, 200, 1.0, BackendPreference::Cpu, assets).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f29 = session.render_to_rgba(&evaluate_frame(&scene, 29), &HashMap::new(), false).unwrap();

        // Frame 0: square centered at (30, 100) -> orange there, black at (170, 100)
        let f0_left = px_at(&f0, 200, 30, 100);
        let f0_right = px_at(&f0, 200, 170, 100);
        assert!(f0_left[0] > 200 && f0_left[1] > 80 && f0_left[2] < 40, "f0 left={f0_left:?}");
        assert_eq!(f0_right[0], 0, "f0 right must be black, got {f0_right:?}");

        // Frame 29: square moved to (170, 100) -> black at (30, 100), orange at (170, 100)
        let f29_left = px_at(&f29, 200, 30, 100);
        let f29_right = px_at(&f29, 200, 170, 100);
        assert_eq!(f29_left[0], 0, "f29 left must be black, got {f29_left:?}");
        assert!(f29_right[0] > 200 && f29_right[1] > 80 && f29_right[2] < 40, "f29 right={f29_right:?}");

        // Explicit frame override on frame 0 jumps directly to frame 29
        if let LayerKind::Lottie { frame, .. } = &mut scene.layers[0].kind {
            *frame = Some(AnimatedNumber::constant(29.0));
        }
        let f0_override = session
            .render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false)
            .unwrap();
        assert!(px_at(&f0_override, 200, 170, 100)[0] > 200);
        assert_eq!(px_at(&f0_override, 200, 30, 100)[0], 0);
    }

    #[test]
    fn p1_8_scene_camera_pan_zoom_and_3d_tilt() {
        let box_layer = LayerNode {
            id: "center-box".into(),
            from: 0,
            duration: 10,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::constant(140.0),
                y: AnimatedNumber::constant(70.0),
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
                width: AnimatedNumber::constant(40.0),
                height: AnimatedNumber::constant(40.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(20, 235, 40, 255)),
                }),
                stroke: None,
            },
        };

        let mut scene = empty_scene(320, 180, 10, vec![box_layer]);
        scene.camera = Some(CameraSpec {
            x: AnimatedNumber::Samples {
                values: vec![0.0, 100.0, 0.0, 0.0],
            },
            zoom: AnimatedNumber::Samples {
                values: vec![1.0, 1.0, 2.5, 1.0],
            },
            rotate_y_deg: AnimatedNumber::Samples {
                values: vec![0.0, 0.0, 0.0, 60.0],
            },
            perspective: AnimatedNumber::constant(350.0),
            ..CameraSpec::default()
        });

        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f1 = session.render_to_rgba(&evaluate_frame(&scene, 1), &HashMap::new(), false).unwrap();
        let f2 = session.render_to_rgba(&evaluate_frame(&scene, 2), &HashMap::new(), false).unwrap();
        let f3 = session.render_to_rgba(&evaluate_frame(&scene, 3), &HashMap::new(), false).unwrap();

        // f0: identity camera -> green at (160, 90), black at (160, 55) and (60, 90)
        assert!(px_at(&f0, 320, 160, 90)[1] > 200);
        assert_eq!(px_at(&f0, 320, 160, 55)[1], 0);
        assert_eq!(px_at(&f0, 320, 60, 90)[1], 0);

        // f1: camera panned right +100 -> world box shifts left to x=[40..80]
        assert!(px_at(&f1, 320, 60, 90)[1] > 200, "camera pan right must shift box left to (60,90)");
        assert_eq!(px_at(&f1, 320, 160, 90)[1], 0);

        // f2: camera zoomed 2.5x -> box expands to 100x100 covering y=[40..140], so (160, 55) is green!
        assert!(px_at(&f2, 320, 160, 55)[1] > 200, "camera zoom 2.5x must enlarge box to (160,55)");

        // f3: camera yawed 60deg -> green area visibly foreshortened vs f0
        let area_f0 = f0.chunks_exact(4).filter(|p| p[1] > 180).count();
        let area_f3 = f3.chunks_exact(4).filter(|p| p[1] > 180).count();
        assert!(
            area_f3 > 300 && area_f3 < area_f0 * 7 / 10,
            "camera 3D rotate_y must foreshorten scene: f0={area_f0}, f3={area_f3}"
        );
    }

    #[test]
    fn u16_motion_blur_accum_matches_exact_integer_division_for_all_sample_counts() {
        for n in 2u32..=32 {
            let max_acc = (255 * n) as usize;
            let accum: Vec<u16> = (0..=max_acc).map(|v| v as u16).collect();
            let mut dst = vec![0u8; accum.len()];
            backend::finalize_u16_accum(&accum, n, false, &mut dst);
            let half = n / 2;
            for (v, &got) in dst.iter().enumerate() {
                let expected = (((v as u32) + half) / n).min(255) as u8;
                assert_eq!(got, expected, "mismatch for n={n}, acc={v}: got={got}, expected={expected}");
            }
        }
    }

    #[test]
    fn gpu_f16_motion_blur_matches_cpu_exact_accum_opaque_and_transparent() {
        if !probe_gpu().available {
            return;
        }
        let make_mb_scene = |transparent: bool, samples: u32| {
            let mut scene = empty_scene(
                320,
                180,
                10,
                vec![LayerNode {
                    id: "mover".into(),
                    from: 0,
                    duration: 10,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::Interpolate {
                            input_range: vec![0.0, 5.0],
                            output_range: vec![20.0, 220.0],
                            easing: Easing::Linear,
                            extrapolate_left: Extrapolation::Clamp,
                            extrapolate_right: Extrapolation::Clamp,
                        },
                        y: AnimatedNumber::constant(50.0),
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
                        width: AnimatedNumber::constant(48.0),
                        height: AnimatedNumber::constant(80.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(240, 140, 40, 220)),
                        }),
                        stroke: None,
                    },
                }],
            );
            scene.background = if transparent {
                None
            } else {
                Some(ColorRgba::new(10, 20, 36, 255))
            };
            scene.motion_blur = Some(MotionBlurSpec {
                samples,
                shutter_angle: 180.0,
                shutter_phase: -90.0,
            });
            scene
        };

        for (transparent, samples_n) in [(false, 8u32), (true, 7u32)] {
            let scene = make_mb_scene(transparent, samples_n);
            let assets = AssetPool::load(&scene, 32).unwrap();
            let mut cpu = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();
            let mut gpu = RenderSession::new(320, 180, 1.0, BackendPreference::Gpu, assets).unwrap();
            assert_ne!(gpu.active_backend(), ActiveBackend::Cpu);

            let samples: Vec<(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)> = (0..samples_n)
                .map(|k| (evaluate_frame_sample(&scene, 2, k, samples_n), HashMap::new()))
                .collect();

            let px_cpu = cpu.render_samples_to_rgba(&samples, transparent).unwrap();
            let px_gpu = gpu.render_samples_to_rgba(&samples, transparent).unwrap();
            assert_eq!(px_cpu.len(), px_gpu.len());

            let mut max_diff = 0i32;
            let mut trail_pixels = 0usize;
            for (c, g) in px_cpu.chunks_exact(4).zip(px_gpu.chunks_exact(4)) {
                if (!transparent && c[0] > 40 && c[0] < 200)
                    || (transparent && c[3] > 20 && c[3] < 200)
                {
                    trail_pixels += 1;
                }
                for ch in 0..4 {
                    max_diff = max_diff.max((c[ch] as i32 - g[ch] as i32).abs());
                }
            }
            assert!(trail_pixels > 200, "expected motion blur trail pixels, got {trail_pixels}");
            assert!(
                max_diff <= 3,
                "GPU F16 motion blur diverged from CPU (transparent={transparent}, n={samples_n}): max_diff={max_diff}"
            );

            // Also verify async YUV420 readback works directly with multi-sample GPU motion blur!
            if !transparent && gpu.supports_async_gpu_yuv() {
                gpu.enable_ring_buffers(2);
                gpu.enqueue_async_yuv420_samples(42, &samples).unwrap();
                let mut got_yuv = false;
                gpu.poll_async_yuv420::<RenderError, _>(true, |tag, frame_opt| {
                    assert_eq!(tag, 42);
                    let yuv = frame_opt.expect("expected valid async YUV420 frame");
                    let (y, ys) = yuv.y_plane();
                    assert!(ys >= 320 && y.len() >= ys * 180);
                    got_yuv = true;
                    Ok(())
                })
                .unwrap();
                assert!(got_yuv, "GPU async YUV420 motion blur callback must fire");
            }
        }
    }

    #[test]
    fn p2_1_multiplane_camera_pan_parallax_and_look_at() {
        let make_sq = |id: &str, cx: f64, cy: f64, z: f64, color: ColorRgba| LayerNode {
            id: id.into(),
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(cx - 10.0),
                y: AnimatedNumber::constant(cy - 10.0),
                z: AnimatedNumber::constant(z),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(20.0),
                height: AnimatedNumber::constant(20.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(color),
                }),
                stroke: None,
            },
            ..Default::default()
        };

        let mut scene = empty_scene(
            320,
            180,
            10,
            vec![
                make_sq("bg", 160.0, 30.0, -350.0, ColorRgba::new(235, 30, 30, 255)),
                make_sq("mid", 160.0, 90.0, 0.0, ColorRgba::new(30, 235, 30, 255)),
                make_sq("fg", 160.0, 120.0, 175.0, ColorRgba::new(30, 80, 235, 255)),
            ],
        );
        scene.camera = Some(CameraSpec {
            x: AnimatedNumber::constant(60.0),
            perspective: AnimatedNumber::constant(350.0),
            ..CameraSpec::default()
        });

        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let px = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();

        // With pivot=(160, 90), d=350, pan=+60:
        // bg (cy=30, z=-350 => 0.5x): (130, 60); mid (cy=90, z=0 => 1.0x): (100, 90); fg (cy=120, z=+175 => 2.0x): (40, 150)!
        assert!(px_at(&px, 320, 130, 60)[0] > 200, "bg should shift 0.5x to (130,60)");
        assert_eq!(px_at(&px, 320, 100, 60)[0], 0, "bg should NOT move 1.0x to x=100");
        assert!(px_at(&px, 320, 100, 90)[1] > 200, "mid should shift 1.0x to x=100");
        assert!(px_at(&px, 320, 40, 150)[2] > 200, "fg should shift 2.0x to x=40");
        assert_eq!(px_at(&px, 320, 100, 150)[2], 0, "fg should NOT stay at x=100");

        // look_at aims center of view at off-center target (260, 90, 0)
        let target_box = make_sq("tgt", 260.0, 90.0, 0.0, ColorRgba::new(250, 220, 20, 255));
        let mut look_scene = empty_scene(320, 180, 10, vec![target_box]);
        look_scene.camera = Some(CameraSpec {
            perspective: AnimatedNumber::constant(500.0),
            look_at: Some(AnimatedPoint3::constant(260.0, 90.0, 0.0)),
            ..CameraSpec::default()
        });
        let a_look = AssetPool::load(&look_scene, 32).unwrap();
        let mut s_look = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_look).unwrap();
        let px_look = s_look.render_to_rgba(&evaluate_frame(&look_scene, 0), &HashMap::new(), false).unwrap();
        let c = px_at(&px_look, 320, 160, 90);
        assert!(c[0] > 200 && c[1] > 180, "look_at must bring (260,90) into viewport center (160,90), got {c:?}");
    }

    #[test]
    fn p2_2_preserve_3d_depth_crossover_anchor_z_and_backface_card_flip() {
        // 1. Dynamic Z crossover with scene.preserve_3d = true
        let red_card = LayerNode {
            id: "red".into(),
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(110.0),
                y: AnimatedNumber::constant(40.0),
                z: AnimatedNumber::Samples { values: vec![-100.0, 100.0] },
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(100.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(235, 25, 25, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };
        let blue_card = LayerNode {
            id: "blue".into(),
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(110.0),
                y: AnimatedNumber::constant(40.0),
                z: AnimatedNumber::Samples { values: vec![100.0, -100.0] },
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(100.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(25, 60, 240, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };
        let mut scene = empty_scene(320, 180, 10, vec![red_card, blue_card]);
        scene.preserve_3d = true;
        scene.camera = Some(CameraSpec {
            perspective: AnimatedNumber::constant(600.0),
            ..CameraSpec::default()
        });
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let f0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let f1 = session.render_to_rgba(&evaluate_frame(&scene, 1), &HashMap::new(), false).unwrap();
        assert!(px_at(&f0, 320, 160, 90)[2] > 200, "f0 blue (+100) must occlude red (-100)");
        assert!(px_at(&f1, 320, 160, 90)[0] > 200, "f1 red (+100) must cross over in front of blue (-100)");

        // 2. Two-sided 180-deg card flip with backface_culling + anchor_z
        let front = LayerNode {
            id: "front".into(),
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(110.0),
                y: AnimatedNumber::constant(40.0),
                anchor_x: AnimatedNumber::constant(50.0),
                anchor_y: AnimatedNumber::constant(50.0),
                anchor_z: AnimatedNumber::constant(0.0),
                perspective: AnimatedNumber::constant(500.0),
                rotate_y_deg: AnimatedNumber::Samples { values: vec![0.0, 180.0] },
                backface_culling: true,
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(100.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(20, 230, 50, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };
        let back = LayerNode {
            id: "back".into(),
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(110.0),
                y: AnimatedNumber::constant(40.0),
                anchor_x: AnimatedNumber::constant(50.0),
                anchor_y: AnimatedNumber::constant(50.0),
                anchor_z: AnimatedNumber::constant(0.0),
                perspective: AnimatedNumber::constant(500.0),
                rotate_y_deg: AnimatedNumber::Samples { values: vec![180.0, 360.0] },
                backface_culling: true,
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(100.0),
                height: AnimatedNumber::constant(100.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(235, 25, 220, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };
        let flip_scene = empty_scene(320, 180, 10, vec![front, back]);
        let a_flip = AssetPool::load(&flip_scene, 32).unwrap();
        let mut s_flip = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_flip).unwrap();
        let ff0 = s_flip.render_to_rgba(&evaluate_frame(&flip_scene, 0), &HashMap::new(), false).unwrap();
        let ff1 = s_flip.render_to_rgba(&evaluate_frame(&flip_scene, 1), &HashMap::new(), false).unwrap();
        assert!(px_at(&ff0, 320, 160, 90)[1] > 200 && px_at(&ff0, 320, 160, 90)[0] < 40, "f0 front must be green");
        assert!(px_at(&ff1, 320, 160, 90)[0] > 200 && px_at(&ff1, 320, 160, 90)[2] > 180, "f1 back must be magenta");
    }

    #[test]
    fn p2_3_camera_dof_rack_focus_and_25d_surface_lighting() {
        // 1. Camera DoF: sharp focus on z=200 plane, out-of-focus blur on z=-200
        let in_focus = LayerNode {
            id: "sharp".into(),
            duration: 5,
            transform: TransformSpec {
                x: AnimatedNumber::constant(60.0),
                y: AnimatedNumber::constant(50.0),
                z: AnimatedNumber::constant(200.0),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(40.0),
                height: AnimatedNumber::constant(80.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid { color: AnimatedColor::solid(ColorRgba::WHITE) }),
                stroke: None,
            },
            ..Default::default()
        };
        let out_focus = LayerNode {
            id: "blurry".into(),
            duration: 5,
            transform: TransformSpec {
                x: AnimatedNumber::constant(220.0),
                y: AnimatedNumber::constant(50.0),
                z: AnimatedNumber::constant(-200.0),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(40.0),
                height: AnimatedNumber::constant(80.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid { color: AnimatedColor::solid(ColorRgba::WHITE) }),
                stroke: None,
            },
            ..Default::default()
        };
        let mut dof_scene = empty_scene(320, 180, 5, vec![in_focus, out_focus]);
        dof_scene.camera = Some(CameraSpec {
            perspective: AnimatedNumber::constant(0.0), // ortho for clean coordinate checks
            focus_z: AnimatedNumber::constant(200.0),
            aperture: AnimatedNumber::constant(0.05),
            max_dof_blur: 24.0,
            ..CameraSpec::default()
        });
        let a_dof = AssetPool::load(&dof_scene, 32).unwrap();
        let mut s_dof = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_dof).unwrap();
        let px_dof = s_dof.render_to_rgba(&evaluate_frame(&dof_scene, 0), &HashMap::new(), false).unwrap();
        // Right outside sharp edge x=103 -> black (0); right outside blurred edge x=264 -> bright blur halo!
        assert_eq!(px_at(&px_dof, 320, 104, 90)[0], 0, "in-focus z=200 must have crisp edge");
        assert!(px_at(&px_dof, 320, 264, 90)[0] > 20, "out-of-focus z=-200 must spill blur halo");

        // 2. 2.5D directional light: card facing right light (+X) is brighter than card tilted away (-X)
        let make_lit = |id: &str, x: f64, ry: f64| LayerNode {
            id: id.into(),
            duration: 5,
            transform: TransformSpec {
                x: AnimatedNumber::constant(x),
                y: AnimatedNumber::constant(50.0),
                anchor_x: AnimatedNumber::constant(40.0),
                anchor_y: AnimatedNumber::constant(40.0),
                perspective: AnimatedNumber::constant(600.0),
                rotate_y_deg: AnimatedNumber::constant(ry),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(80.0),
                height: AnimatedNumber::constant(80.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(160, 160, 160, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };
        let mut lit_scene = empty_scene(320, 180, 5, vec![make_lit("lit", 40.0, 45.0), make_lit("dim", 200.0, -45.0)]);
        lit_scene.light_25d = Some(Light25dSpec {
            direction: AnimatedPoint3::constant(0.85, 0.0, 0.5),
            ambient: AnimatedNumber::constant(0.35),
            diffuse: AnimatedNumber::constant(0.85),
            specular: AnimatedNumber::constant(0.0),
            ..Default::default()
        });
        let a_lit = AssetPool::load(&lit_scene, 32).unwrap();
        let mut s_lit = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, a_lit).unwrap();
        let px_lit = s_lit.render_to_rgba(&evaluate_frame(&lit_scene, 0), &HashMap::new(), false).unwrap();
        let c_facing = px_at(&px_lit, 320, 80, 90)[0];
        let c_away = px_at(&px_lit, 320, 240, 90)[0];
        assert!(
            c_facing > c_away + 40,
            "card normal tilted toward light must be much brighter than tilted away: facing={c_facing}, away={c_away}"
        );
    }

    #[test]
    fn m1_taffy_flexbox_column_with_wrapped_text_zero_overlap() {
        let card = LayerNode {
            id: "flex_card".into(),
            from: 0,
            duration: 5,
            transform: TransformSpec {
                x: AnimatedNumber::constant(20.0),
                y: AnimatedNumber::constant(20.0),
                ..Default::default()
            },
            kind: LayerKind::Layout {
                display: LayoutDisplay::Flex,
                width: LayoutLength::px(200.0),
                height: LayoutLength::Auto,
                padding: LayoutEdges::uniform_px(16.0),
                row_gap: AnimatedNumber::constant(12.0),
                column_gap: AnimatedNumber::constant(0.0),
                flex_direction: FlexDirection::Column,
                flex_wrap: FlexWrap::NoWrap,
                justify_content: LayoutAlignContent::Normal,
                align_items: LayoutAlignItems::FlexStart,
                justify_items: LayoutAlignItems::Normal,
                align_content: LayoutAlignContent::Normal,
                grid_template_columns: vec![],
                grid_template_rows: vec![],
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(30, 41, 59, 255)),
                }),
                stroke: None,
                clip_content: false,
                children: vec![
                    LayerNode {
                        id: "wrapped_title".into(),
                        from: 0,
                        duration: 5,
                        kind: LayerKind::Text {
                            text: AnimatedString::static_str(
                                "Auto Layout Engine Wrapped Multi-Line Heading Text",
                            ),
                            runs: vec![],
                            max_width: None,
                            line_height: None,
                            font_family: "sans-serif".into(),
                            font_size: 20.0,
                            font_weight: 700,
                            italic: false,
                            color: AnimatedColor::solid(ColorRgba::WHITE),
                            background_color: None,
                            decoration: TextDecoration::None,
                            align: TextAlign::Left,
                            letter_spacing: 0.0,
                            stroke: None,
                            shadow: None,
                            max_lines: None,
                            ellipsis: None,
                        },
                        ..Default::default()
                    },
                    LayerNode {
                        id: "status_badge".into(),
                        from: 0,
                        duration: 5,
                        kind: LayerKind::Rect {
                            width: AnimatedNumber::constant(120.0),
                            height: AnimatedNumber::constant(28.0),
                            radius: AnimatedNumber::constant(0.0),
                            corner_radii: None,
                            fill: Some(PaintFill::Solid {
                                color: AnimatedColor::solid(ColorRgba::new(34, 197, 94, 255)),
                            }),
                            stroke: None,
                        },
                        ..Default::default()
                    },
                ],
            },
            ..Default::default()
        };

        let scene = empty_scene(320, 260, 5, vec![card]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let report = inspect_scene_layout(&scene, &[0], &assets);
        let nodes = &report.frames[0].nodes;
        let card_n = nodes.iter().find(|n| n.id == "flex_card").unwrap();
        let text_n = nodes.iter().find(|n| n.id == "wrapped_title").unwrap();
        let badge_n = nodes.iter().find(|n| n.id == "status_badge").unwrap();

        assert!(
            text_n.height > 40.0,
            "wrapped text must measure multiple lines tall: {text_n:?}"
        );
        assert!(
            text_n.width <= 169.0,
            "wrapped text must stay within inner width 168px: {text_n:?}"
        );
        assert!(
            (badge_n.y - (text_n.y + text_n.height + 12.0)).abs() <= 1.0,
            "badge must sit cleanly below wrapped text with 12px gap: text={text_n:?}, badge={badge_n:?}"
        );
        assert!(
            (card_n.height - (16.0 + text_n.height + 12.0 + 28.0 + 16.0)).abs() <= 1.5,
            "auto-height flex card must wrap children + padding + gap: card={card_n:?}, text={text_n:?}"
        );
        assert!(
            report.frames[0].warnings.is_empty(),
            "clean flex card should emit zero warnings: {:?}",
            report.frames[0].warnings
        );

        let mut session = RenderSession::new(320, 260, 1.0, BackendPreference::Cpu, assets).unwrap();
        let px = session
            .render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false)
            .unwrap();
        let badge_cx = (badge_n.x + 60.0).round() as u32;
        let badge_cy = (badge_n.y + 14.0).round() as u32;
        let gap_cy = (text_n.y + text_n.height + 6.0).round() as u32;

        let badge_px = px_at(&px, 320, badge_cx, badge_cy);
        let gap_px = px_at(&px, 320, badge_cx, gap_cy);
        let outside_px = px_at(&px, 320, 5, 5);
        assert!(
            badge_px[1] > 170 && badge_px[0] < 60,
            "badge center must render solid green at computed flex y={badge_cy}: {badge_px:?}"
        );
        assert!(
            gap_px[0] < 60 && gap_px[1] < 70 && gap_px[2] > 35 && gap_px[2] < 90,
            "12px gap strip between text and badge must remain slate card background (zero overlap): {gap_px:?}"
        );
        assert_eq!(outside_px[0], 0);
        assert_eq!(outside_px[1], 0);
        assert_eq!(outside_px[2], 0);
    }

    #[test]
    fn m1_taffy_css_grid_2x2_clip_content_and_sksl_validation() {
        let cell = |id: &str, color: ColorRgba| LayerNode {
            id: id.into(),
            from: 0,
            duration: 5,
            kind: LayerKind::Rect {
                // Zero intrinsic size -> purely driven by CSS Grid `1fr` tracks!
                width: AnimatedNumber::constant(0.0),
                height: AnimatedNumber::constant(0.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(color),
                }),
                stroke: None,
            },
            ..Default::default()
        };

        let overflow_abs = LayerNode {
            id: "clipped_badge".into(),
            from: 0,
            duration: 5,
            layout: Some(LayoutItemSpec {
                position: LayoutPosition::Absolute,
                inset: LayoutEdges {
                    top: LayoutLength::px(20.0),
                    left: LayoutLength::px(250.0),
                    ..Default::default()
                },
                ..Default::default()
            }),
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(60.0),
                height: AnimatedNumber::constant(40.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(255, 255, 255, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };

        let grid = LayerNode {
            id: "grid_2x2".into(),
            from: 0,
            duration: 5,
            transform: TransformSpec {
                x: AnimatedNumber::constant(20.0),
                y: AnimatedNumber::constant(20.0),
                ..Default::default()
            },
            kind: LayerKind::Layout {
                display: LayoutDisplay::Grid,
                width: LayoutLength::px(260.0),
                height: LayoutLength::px(180.0),
                padding: LayoutEdges::uniform_px(10.0),
                row_gap: AnimatedNumber::constant(20.0),
                column_gap: AnimatedNumber::constant(20.0),
                flex_direction: FlexDirection::Row,
                flex_wrap: FlexWrap::NoWrap,
                justify_content: LayoutAlignContent::Normal,
                align_items: LayoutAlignItems::Normal,
                justify_items: LayoutAlignItems::Normal,
                align_content: LayoutAlignContent::Normal,
                grid_template_columns: vec![LayoutTrack::Fr { value: 1.0 }, LayoutTrack::Fr { value: 1.0 }],
                grid_template_rows: vec![LayoutTrack::Fr { value: 1.0 }, LayoutTrack::Fr { value: 1.0 }],
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(15, 23, 42, 255)),
                }),
                stroke: None,
                clip_content: true,
                children: vec![
                    cell("c0", ColorRgba::new(240, 30, 30, 255)),
                    cell("c1", ColorRgba::new(30, 230, 50, 255)),
                    cell("c2", ColorRgba::new(30, 90, 245, 255)),
                    cell("c3", ColorRgba::new(245, 210, 20, 255)),
                    overflow_abs,
                ],
            },
            ..Default::default()
        };

        let scene = empty_scene(320, 240, 5, vec![grid]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 240, 1.0, BackendPreference::Cpu, assets).unwrap();
        let px = session
            .render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false)
            .unwrap();

        // Exact 2x2 grid quadrant centers: cols [30..140] & [160..270], rows [30..100] & [120..190]
        let tl = px_at(&px, 320, 85, 65);
        let tr = px_at(&px, 320, 215, 65);
        let bl = px_at(&px, 320, 85, 155);
        let br = px_at(&px, 320, 215, 155);
        let gap = px_at(&px, 320, 150, 110);
        let clipped_out = px_at(&px, 320, 295, 55);

        assert!(tl[0] > 210 && tl[1] < 50 && tl[2] < 50, "TL cell must be red: {tl:?}");
        assert!(tr[1] > 200 && tr[0] < 50 && tr[2] < 70, "TR cell must be green: {tr:?}");
        assert!(bl[2] > 210 && bl[0] < 50, "BL cell must be blue: {bl:?}");
        assert!(br[0] > 210 && br[1] > 180 && br[2] < 50, "BR cell must be yellow: {br:?}");
        assert_eq!(gap, [15, 23, 42, 255], "center gap must show container fill: {gap:?}");
        assert_eq!(
            clipped_out,
            [0, 0, 0, 255],
            "clip_content must clip overflowing absolute badge outside right edge: {clipped_out:?}"
        );

        // Validate SkSL inside Layout.fill fails closed
        let bad_sksl_scene = empty_scene(
            320,
            240,
            5,
            vec![LayerNode {
                id: "bad_layout_sksl".into(),
                from: 0,
                duration: 5,
                kind: LayerKind::Layout {
                    display: LayoutDisplay::Flex,
                    width: LayoutLength::px(100.0),
                    height: LayoutLength::px(100.0),
                    padding: LayoutEdges::zero(),
                    row_gap: AnimatedNumber::constant(0.0),
                    column_gap: AnimatedNumber::constant(0.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::NoWrap,
                    justify_content: LayoutAlignContent::Normal,
                    align_items: LayoutAlignItems::Normal,
                    justify_items: LayoutAlignItems::Normal,
                    align_content: LayoutAlignContent::Normal,
                    grid_template_columns: vec![],
                    grid_template_rows: vec![],
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Sksl(SkslShaderSpec {
                        sksl: "not valid sksl syntax !!!".into(),
                        child_name: "image".into(),
                        sample_radius: 0.0,
                        uniforms: HashMap::new(),
                        image_uniforms: HashMap::new(),
                    })),
                    stroke: None,
                    clip_content: false,
                    children: vec![],
                },
                ..Default::default()
            }],
        );
        let sksl_diags = validate_scene_sksl(&bad_sksl_scene);
        assert!(
            sksl_diags.iter().any(|d| d.code == "SKSL_COMPILE_ERROR"),
            "invalid SkSL on Layout.fill must fail closed: {sksl_diags:?}"
        );
    }

    #[test]
    fn m1_text_extras_measure_fit_text_and_layout_diagnostics() {
        // 1. measure_text_metrics: unconstrained vs wrapped vs max_lines truncation
        let sample = "Framex Native Layout Engine Headline Typography Test";
        let m_unconstrained = measure_text_metrics(
            &[],
            sample,
            &[],
            None,
            None,
            "sans-serif",
            28.0,
            700,
            false,
            0.0,
            None,
            None,
        )
        .unwrap();
        let m_wrapped = measure_text_metrics(
            &[],
            sample,
            &[],
            Some(160.0),
            None,
            "sans-serif",
            28.0,
            700,
            false,
            0.0,
            None,
            None,
        )
        .unwrap();
        let m_trunc = measure_text_metrics(
            &[],
            sample,
            &[],
            Some(160.0),
            None,
            "sans-serif",
            28.0,
            700,
            false,
            0.0,
            Some(1),
            Some("..."),
        )
        .unwrap();
        assert_eq!(m_unconstrained.line_count, 1);
        assert!(m_wrapped.line_count >= 2, "must wrap at 160px: {m_wrapped:?}");
        assert!(m_wrapped.height > m_unconstrained.height * 1.5);
        assert!(
            m_trunc.did_exceed_max_lines && m_trunc.line_count == 1,
            "max_lines=1 must detect truncation: {m_trunc:?}"
        );

        // 2. fit_text_size: single-line & multi-line binary search
        let fit_single = fit_text_size(
            &[],
            "Breaking News Title",
            180.0,
            None,
            8.0,
            120.0,
            "sans-serif",
            700,
            false,
            0.0,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(fit_single.fits, "single-line fit should succeed: {fit_single:?}");
        assert!(fit_single.metrics.max_intrinsic_width <= 180.5);
        let slightly_bigger = measure_text_metrics(
            &[],
            "Breaking News Title",
            &[],
            None,
            None,
            "sans-serif",
            fit_single.font_size + 2.0,
            700,
            false,
            0.0,
            None,
            None,
        )
        .unwrap();
        assert!(
            slightly_bigger.max_intrinsic_width > 180.0,
            "fit_text should find tight maximum size: fit={:.2}, bigger_w={:.2}",
            fit_single.font_size,
            slightly_bigger.max_intrinsic_width
        );

        let fit_multi = fit_text_size(
            &[],
            sample,
            160.0,
            Some(70.0),
            8.0,
            72.0,
            "sans-serif",
            600,
            false,
            0.0,
            Some(1.2),
            Some(3),
            Some("..."),
        )
        .unwrap();
        assert!(fit_multi.fits, "multi-line fit should succeed: {fit_multi:?}");
        assert!(fit_multi.metrics.height <= 70.5 && !fit_multi.metrics.did_exceed_max_lines);

        // 3. Pixel check: italic + underline + background_color highlight pill
        let make_text_scene = |dec: TextDecoration, bg: Option<ColorRgba>| {
            empty_scene(
                320,
                120,
                5,
                vec![LayerNode {
                    id: "styled_txt".into(),
                    from: 0,
                    duration: 5,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(20.0),
                        y: AnimatedNumber::constant(20.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str("Highlight Pill"),
                        runs: vec![],
                        max_width: Some(260.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 32.0,
                        font_weight: 700,
                        italic: true,
                        color: AnimatedColor::solid(ColorRgba::new(20, 20, 20, 255)),
                        background_color: bg.map(AnimatedColor::solid),
                        decoration: dec,
                        align: TextAlign::Left,
                        letter_spacing: 0.0,
                        stroke: None,
                        shadow: None,
                        max_lines: None,
                        ellipsis: None,
                    },
                    ..Default::default()
                }],
            )
        };
        let sc_plain = make_text_scene(TextDecoration::None, None);
        let sc_styled = make_text_scene(
            TextDecoration::Underline,
            Some(ColorRgba::new(250, 204, 21, 255)),
        );
        let sc_underline_only = make_text_scene(TextDecoration::Underline, None);

        let a_plain = AssetPool::load(&sc_plain, 32).unwrap();
        let a_styled = AssetPool::load(&sc_styled, 32).unwrap();
        let a_ul = AssetPool::load(&sc_underline_only, 32).unwrap();

        let mut s_plain = RenderSession::new(320, 120, 1.0, BackendPreference::Cpu, a_plain).unwrap();
        let mut s_styled = RenderSession::new(320, 120, 1.0, BackendPreference::Cpu, a_styled).unwrap();
        let mut s_ul = RenderSession::new(320, 120, 1.0, BackendPreference::Cpu, a_ul).unwrap();

        let px_plain = s_plain.render_to_rgba(&evaluate_frame(&sc_plain, 0), &HashMap::new(), false).unwrap();
        let px_styled = s_styled.render_to_rgba(&evaluate_frame(&sc_styled, 0), &HashMap::new(), false).unwrap();
        let px_ul = s_ul.render_to_rgba(&evaluate_frame(&sc_underline_only, 0), &HashMap::new(), false).unwrap();

        let yellow_px = px_styled
            .chunks_exact(4)
            .filter(|p| p[0] > 200 && p[1] > 170 && p[2] < 60)
            .count();
        assert!(
            yellow_px > 500,
            "background_color highlight pill must render yellow pixels behind text: got {yellow_px}"
        );
        let ul_diff_px = px_plain
            .chunks_exact(4)
            .zip(px_ul.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            ul_diff_px > 40,
            "TextDecoration::Underline must draw visible underline pixels: diff={ul_diff_px}"
        );

        // 4. inspect_scene_layout emits TEXT_TRUNCATED, CONTENT_OVERFLOW, and OUT_OF_CANVAS
        let diag_scene = empty_scene(
            320,
            180,
            5,
            vec![
                LayerNode {
                    id: "trunc_txt".into(),
                    from: 0,
                    duration: 5,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(10.0),
                        y: AnimatedNumber::constant(10.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str(sample),
                        runs: vec![],
                        max_width: Some(120.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 24.0,
                        font_weight: 600,
                        italic: false,
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        background_color: None,
                        decoration: TextDecoration::None,
                        align: TextAlign::Left,
                        letter_spacing: 0.0,
                        stroke: None,
                        shadow: None,
                        max_lines: Some(1),
                        ellipsis: Some("...".into()),
                    },
                    ..Default::default()
                },
                LayerNode {
                    id: "small_box".into(),
                    from: 0,
                    duration: 5,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(10.0),
                        y: AnimatedNumber::constant(60.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Layout {
                        display: LayoutDisplay::Flex,
                        width: LayoutLength::px(100.0),
                        height: LayoutLength::px(50.0),
                        padding: LayoutEdges::zero(),
                        row_gap: AnimatedNumber::constant(0.0),
                        column_gap: AnimatedNumber::constant(0.0),
                        flex_direction: FlexDirection::Row,
                        flex_wrap: FlexWrap::NoWrap,
                        justify_content: LayoutAlignContent::Normal,
                        align_items: LayoutAlignItems::FlexStart,
                        justify_items: LayoutAlignItems::Normal,
                        align_content: LayoutAlignContent::Normal,
                        grid_template_columns: vec![],
                        grid_template_rows: vec![],
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: None,
                        stroke: None,
                        clip_content: false,
                        children: vec![LayerNode {
                            id: "oversized_child".into(),
                            from: 0,
                            duration: 5,
                            layout: Some(LayoutItemSpec {
                                flex_shrink: 0.0,
                                ..Default::default()
                            }),
                            kind: LayerKind::Rect {
                                width: AnimatedNumber::constant(140.0),
                                height: AnimatedNumber::constant(80.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: Some(PaintFill::Solid {
                                    color: AnimatedColor::solid(ColorRgba::WHITE),
                                }),
                                stroke: None,
                            },
                            ..Default::default()
                        }],
                    },
                    ..Default::default()
                },
                LayerNode {
                    id: "offscreen_rect".into(),
                    from: 0,
                    duration: 5,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(290.0),
                        y: AnimatedNumber::constant(20.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(80.0),
                        height: AnimatedNumber::constant(40.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::WHITE),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                },
            ],
        );
        let a_diag = AssetPool::load(&diag_scene, 32).unwrap();
        let rep = inspect_scene_layout(&diag_scene, &[0], &a_diag);
        let ws = &rep.frames[0].warnings;
        assert!(
            ws.iter().any(|w| w.code == "TEXT_TRUNCATED" && w.layer_id == "trunc_txt"),
            "must report TEXT_TRUNCATED: {ws:?}"
        );
        assert!(
            ws.iter().any(|w| w.code == "CONTENT_OVERFLOW" && w.layer_id == "oversized_child"),
            "must report CONTENT_OVERFLOW: {ws:?}"
        );
        assert!(
            ws.iter().any(|w| w.code == "OUT_OF_CANVAS" && w.layer_id == "offscreen_rect"),
            "must report OUT_OF_CANVAS: {ws:?}"
        );
    }

    #[test]
    fn m2_backdrop_blur_glassmorphism_and_per_corner_radii() {
        // Split high-contrast background: left half bright red (x < 160), right half bright blue (x >= 160).
        // Frosted glass card straddles the seam at (100, 30) size 120x120 with backdrop_blur=14 and
        // asymmetric corner_radii=[40, 0, 40, 0] (rounded TL/BR, sharp TR/BL).
        let scene = empty_scene(
            320,
            180,
            4,
            vec![
                LayerNode {
                    id: "bg_left".into(),
                    from: 0,
                    duration: 4,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(180.0),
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
                    id: "bg_right".into(),
                    from: 0,
                    duration: 4,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(160.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(180.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(20, 20, 240, 255)),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                },
                LayerNode {
                    id: "glass_card".into(),
                    from: 0,
                    duration: 4,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(100.0),
                        y: AnimatedNumber::constant(30.0),
                        ..Default::default()
                    },
                    filter: Some(LayerFilter {
                        backdrop_blur: AnimatedNumber::constant(14.0),
                        ..Default::default()
                    }),
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(120.0),
                        height: AnimatedNumber::constant(120.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: Some(CornerRadiiSpec {
                            top_left: AnimatedNumber::constant(40.0),
                            top_right: AnimatedNumber::constant(0.0),
                            bottom_right: AnimatedNumber::constant(40.0),
                            bottom_left: AnimatedNumber::constant(0.0),
                        }),
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(255, 255, 255, 50)),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                },
            ],
        );

        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets).unwrap();
        let rgba = session
            .render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false)
            .unwrap();

        // 1. Backdrop blur across the x=160 seam: pixels 4px left/right of seam MUST blend red & blue!
        let seam_left = px_at(&rgba, 320, 156, 90);
        let seam_right = px_at(&rgba, 320, 164, 90);
        assert!(
            seam_left[2] > 90 && seam_right[0] > 90,
            "backdrop_blur must bleed red & blue across seam inside glass card: left={seam_left:?}, right={seam_right:?}"
        );

        // 2. Above the glass card (y=10), the seam stays completely crisp and unblurred.
        let top_left_seam = px_at(&rgba, 320, 156, 10);
        let top_right_seam = px_at(&rgba, 320, 164, 10);
        assert!(top_left_seam[0] > 220 && top_left_seam[2] < 30, "top_left_seam={top_left_seam:?}");
        assert!(top_right_seam[2] > 220 && top_right_seam[0] < 30, "top_right_seam={top_right_seam:?}");

        // 3. Asymmetric per-corner radii [40, 0, 40, 0]:
        // TL (104, 34) is clipped outside 40px arc -> crisp red (low green);
        // TR (216, 34) is inside sharp 0px corner -> frosted over blue (elevated green from white tint);
        // BR (216, 146) is clipped outside 40px arc -> crisp blue (low green);
        // BL (104, 146) is inside sharp 0px corner -> frosted over red (elevated green from white tint).
        let tl = px_at(&rgba, 320, 104, 34);
        let tr = px_at(&rgba, 320, 216, 34);
        let br = px_at(&rgba, 320, 216, 146);
        let bl = px_at(&rgba, 320, 104, 146);
        assert!(tl[0] > 220 && tl[1] < 35, "TL 40px rounded corner must stay unclipped red: {tl:?}");
        assert!(tr[1] > 45 && tr[2] > 180, "TR 0px sharp corner must be frosted: {tr:?}");
        assert!(br[2] > 220 && br[1] < 35, "BR 40px rounded corner must stay unclipped blue: {br:?}");
        assert!(bl[1] > 45 && bl[0] > 180, "BL 0px sharp corner must be frosted: {bl:?}");
    }

    #[test]
    fn m2_gradient_stroke_motion_path_auto_rotate_and_sksl_stroke_validation() {
        // 1. Hollow Rect with horizontal LinearGradient stroke (red -> blue)
        let grad_rect = LayerNode {
            id: "grad_stroke".into(),
            from: 0,
            duration: 10,
            transform: TransformSpec {
                x: AnimatedNumber::constant(20.0),
                y: AnimatedNumber::constant(20.0),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(120.0),
                height: AnimatedNumber::constant(60.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: None,
                stroke: Some(StrokeSpec {
                    color: AnimatedColor::solid(ColorRgba::WHITE),
                    fill: Some(PaintFill::LinearGradient {
                        x0: AnimatedNumber::constant(0.0),
                        y0: AnimatedNumber::constant(0.0),
                        x1: AnimatedNumber::constant(120.0),
                        y1: AnimatedNumber::constant(0.0),
                        stops: vec![
                            GradientStop {
                                offset: AnimatedNumber::constant(0.0),
                                color: AnimatedColor::solid(ColorRgba::new(250, 15, 15, 255)),
                            },
                            GradientStop {
                                offset: AnimatedNumber::constant(1.0),
                                color: AnimatedColor::solid(ColorRgba::new(15, 15, 250, 255)),
                            },
                        ],
                    }),
                    width: AnimatedNumber::constant(12.0),
                    cap: StrokeCap::Butt,
                    join: StrokeJoin::Miter,
                    dash: vec![],
                    dash_offset: AnimatedNumber::constant(0.0),
                }),
            },
            ..Default::default()
        };

        // 2. 60x10 green bar anchored at its center (30, 5) moving along diagonal path
        //    "M 160 40 L 280 160" (45 deg diagonal!) at progress=0.5 -> lands at (220, 100) rotated +45 deg!
        let mover = LayerNode {
            id: "path_mover".into(),
            from: 0,
            duration: 10,
            transform: TransformSpec {
                anchor_x: AnimatedNumber::constant(30.0),
                anchor_y: AnimatedNumber::constant(5.0),
                motion_path: Some(MotionPathSpec {
                    d: AnimatedString::static_str("M 160 40 L 280 160"),
                    progress: AnimatedNumber::Interpolate {
                        input_range: vec![0.0, 2.0],
                        output_range: vec![0.0, 1.0],
                        easing: Easing::Linear,
                        extrapolate_left: Extrapolation::Clamp,
                        extrapolate_right: Extrapolation::Clamp,
                    },
                    auto_rotate: true,
                    rotation_offset_deg: 0.0,
                }),
                ..Default::default()
            },
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(60.0),
                height: AnimatedNumber::constant(10.0),
                radius: AnimatedNumber::constant(0.0),
                corner_radii: None,
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(20, 240, 20, 255)),
                }),
                stroke: None,
            },
            ..Default::default()
        };

        let scene = empty_scene(320, 180, 10, vec![grad_rect, mover]);
        let assets = AssetPool::load(&scene, 32).unwrap();
        let mut session = RenderSession::new(320, 180, 1.0, BackendPreference::Cpu, assets.clone()).unwrap();

        // Frame 1: progress = 0.5 -> midpoint (220, 100), tangent = +45 deg
        let f1 = session
            .render_to_rgba(&evaluate_frame(&scene, 1), &HashMap::new(), false)
            .unwrap();

        // Gradient stroke left edge (20, 50) must be red; right edge (140, 50) must be blue; interior (80, 50) black
        let left_s = px_at(&f1, 320, 20, 50);
        let right_s = px_at(&f1, 320, 140, 50);
        let center_s = px_at(&f1, 320, 80, 50);
        assert!(left_s[0] > 210 && left_s[2] < 40, "left gradient stroke must be red: {left_s:?}");
        assert!(right_s[2] > 210 && right_s[0] < 40, "right gradient stroke must be blue: {right_s:?}");
        assert_eq!(center_s[0], 0, "hollow rect interior must remain black: {center_s:?}");

        // MotionPath center (220, 100) AND +45 deg diagonal arm (235, 115) must be green;
        // unrotated horizontal point (242, 100) must be black!
        let mp_center = px_at(&f1, 320, 220, 100);
        let mp_diag = px_at(&f1, 320, 235, 115);
        let mp_horiz = px_at(&f1, 320, 242, 100);
        assert!(mp_center[1] > 200, "motion path center (220,100) must be green: {mp_center:?}");
        assert!(mp_diag[1] > 200, "motion path auto_rotate +45deg arm (235,115) must be green: {mp_diag:?}");
        assert!(mp_horiz[1] < 20, "unrotated horizontal point (242,100) must be black: {mp_horiz:?}");

        // Frame 2: progress = 1.0 -> endpoint (280, 160) must be green, midpoint (220, 100) now black
        let f2 = session
            .render_to_rgba(&evaluate_frame(&scene, 2), &HashMap::new(), false)
            .unwrap();
        assert!(px_at(&f2, 320, 280, 160)[1] > 200, "progress=1.0 endpoint must be green");
        assert!(px_at(&f2, 320, 220, 100)[1] < 20, "old midpoint must be black at progress=1.0");

        // inspect_scene_layout reflects MotionPath offset at frame 1 (x = 220 - 30 = 190, y = 100 - 5 = 95)
        let rep = inspect_scene_layout(&scene, &[1], &assets);
        let node = rep.frames[0].nodes.iter().find(|n| n.id == "path_mover").unwrap();
        assert!((node.x - 190.0).abs() < 1.0 && (node.y - 95.0).abs() < 1.0, "node={node:?}");

        // validate_scene_sksl catches invalid SkSL inside stroke.fill
        let bad_sksl_scene = empty_scene(
            128,
            128,
            2,
            vec![LayerNode {
                id: "bad_stroke_sksl".into(),
                from: 0,
                duration: 2,
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(50.0),
                    height: AnimatedNumber::constant(50.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: None,
                    stroke: Some(StrokeSpec {
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        fill: Some(PaintFill::Sksl(SkslShaderSpec {
                            sksl: "not valid sksl syntax ???".into(),
                            child_name: "image".into(),
                            sample_radius: 0.0,
                            uniforms: HashMap::new(),
                            image_uniforms: HashMap::new(),
                        })),
                        width: AnimatedNumber::constant(4.0),
                        cap: StrokeCap::Round,
                        join: StrokeJoin::Round,
                        dash: vec![],
                        dash_offset: AnimatedNumber::constant(0.0),
                    }),
                },
                ..Default::default()
            }],
        );
        let sksl_diags = validate_scene_sksl(&bad_sksl_scene);
        assert!(
            sksl_diags.iter().any(|d| d.code == "SKSL_COMPILE_ERROR"),
            "invalid SkSL inside stroke.fill must fail validation: {sksl_diags:?}"
        );
    }

    #[test]
    fn m2_animated_gif_input_decoding_and_playback() {
        let dir = tempfile::tempdir().unwrap();
        let gif_path = dir.path().join("anim.gif");
        {
            let file = std::fs::File::create(&gif_path).unwrap();
            let mut enc = gif::Encoder::new(file, 32, 32, &[]).unwrap();
            enc.set_repeat(gif::Repeat::Infinite).unwrap();

            // Frame 0: solid red for 100ms (delay=10 centiseconds)
            let mut red = vec![0u8; 32 * 32 * 4];
            for px in red.chunks_exact_mut(4) {
                px.copy_from_slice(&[240, 20, 20, 255]);
            }
            let mut f0 = gif::Frame::from_rgba_speed(32, 32, &mut red, 10);
            f0.delay = 10;
            enc.write_frame(&f0).unwrap();

            // Frame 1: solid green for 100ms (delay=10 centiseconds)
            let mut green = vec![0u8; 32 * 32 * 4];
            for px in green.chunks_exact_mut(4) {
                px.copy_from_slice(&[20, 240, 20, 255]);
            }
            let mut f1 = gif::Frame::from_rgba_speed(32, 32, &mut green, 10);
            f1.delay = 10;
            enc.write_frame(&f1).unwrap();
        }

        // Scene at 20 fps -> frame 0 = 0.00s (red), frame 2 = 0.10s (green), frame 4 = 0.20s (loops back to red!)
        let mut scene = empty_scene(
            64,
            64,
            6,
            vec![LayerNode {
                id: "gif_layer".into(),
                from: 0,
                duration: 6,
                kind: LayerKind::Image {
                    asset_id: "anim_gif".into(),
                    width: AnimatedNumber::constant(64.0),
                    height: AnimatedNumber::constant(64.0),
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
        );
        scene.fps = 20.0;
        scene.images.push(ImageAsset {
            id: "anim_gif".into(),
            path: gif_path.to_string_lossy().into(),
        });

        let assets = AssetPool::load(&scene, 32).unwrap();
        assert!(
            matches!(assets.images.get("anim_gif"), Some(assets::StoredImageAsset::Animated(_))),
            "multi-frame GIF must decode into StoredImageAsset::Animated"
        );
        let mut session = RenderSession::new(64, 64, 1.0, BackendPreference::Cpu, assets).unwrap();
        let px0 = session.render_to_rgba(&evaluate_frame(&scene, 0), &HashMap::new(), false).unwrap();
        let px2 = session.render_to_rgba(&evaluate_frame(&scene, 2), &HashMap::new(), false).unwrap();
        let px4 = session.render_to_rgba(&evaluate_frame(&scene, 4), &HashMap::new(), false).unwrap();

        let c0 = px_at(&px0, 64, 32, 32);
        let c2 = px_at(&px2, 64, 32, 32);
        let c4 = px_at(&px4, 64, 32, 32);
        assert!(c0[0] > 200 && c0[1] < 40, "GIF frame 0 (0.00s) must be red: {c0:?}");
        assert!(c2[1] > 200 && c2[0] < 40, "GIF frame 2 (0.10s) must be green: {c2:?}");
        assert!(c4[0] > 200 && c4[1] < 40, "GIF frame 4 (0.20s) must loop back to red: {c4:?}");
    }

    #[test]
    fn m4_preserve_3d_sort_transitivity_cache_dof_scale_parity_and_taffy_text_max_width() {
        // 1. 60 layers: non-monotonic 7e-5 chain + 0.00420 vs 0.00412 epsilon trap must sort strictly by (z_key, idx)
        let mut layers_3d = Vec::with_capacity(60);
        for i in 0..60 {
            let z = match i {
                0 => 0.00420_f32,
                1 => 0.00412_f32,
                _ => (((i * 29) % 58) as f32) * 7e-5,
            };
            layers_3d.push(LayerNode {
                id: format!("p3d_{i}"),
                from: 0,
                duration: 2,
                transform: TransformSpec {
                    x: AnimatedNumber::constant(20.0),
                    y: AnimatedNumber::constant(20.0),
                    z: AnimatedNumber::constant(z as f64),
                    ..Default::default()
                },
                kind: LayerKind::Rect {
                    width: AnimatedNumber::constant(40.0),
                    height: AnimatedNumber::constant(40.0),
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: Some(PaintFill::Solid {
                        color: AnimatedColor::solid(ColorRgba::new(if i == 0 { 250 } else { 10 }, 50, 50, 255)),
                    }),
                    stroke: None,
                },
                ..Default::default()
            });
        }
        let mut scene_3d = empty_scene(100, 100, 2, layers_3d);
        scene_3d.preserve_3d = true;
        scene_3d.camera = Some(CameraSpec {
            x: AnimatedNumber::constant(0.0),
            y: AnimatedNumber::constant(0.0),
            z: AnimatedNumber::constant(0.0),
            zoom: AnimatedNumber::constant(1.0),
            rotation_deg: AnimatedNumber::constant(0.0),
            rotate_x_deg: AnimatedNumber::constant(0.0),
            rotate_y_deg: AnimatedNumber::constant(0.0),
            perspective: AnimatedNumber::constant(1000.0),
            pivot_x: None,
            pivot_y: None,
            look_at: None,
            fov_deg: Some(AnimatedNumber::constant(45.0)),
            focus_z: AnimatedNumber::constant(0.0),
            aperture: AnimatedNumber::constant(0.0),
            max_dof_blur: 0.0,
        });
        let assets_3d = AssetPool::load(&scene_3d, 32).unwrap();
        let mut sess_3d = RenderSession::new(100, 100, 1.0, BackendPreference::Cpu, assets_3d).unwrap();
        let px_3d = sess_3d
            .render_to_rgba(&evaluate_frame(&scene_3d, 0), &HashMap::new(), false)
            .unwrap();
        // Layer i=0 has z=0.00420 (z_key=42), strictly in front of i=1 (z=0.00412, z_key=41), so painted last (red=250)
        let center_3d = px_at(&px_3d, 100, 40, 40);
        assert!(center_3d[0] > 200, "frontmost preserve_3d layer must paint last: {center_3d:?}");

        // 2. cache_key + dof_blur at scale=2.0 must match uncached rendering (logical px blur radius)
        let make_dof_scene = |cache_key: Option<&str>| {
            let mut s = empty_scene(
                120,
                120,
                2,
                vec![LayerNode {
                    id: "dof_card".into(),
                    from: 0,
                    duration: 2,
                    cache_key: cache_key.map(str::to_string),
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(30.0),
                        y: AnimatedNumber::constant(30.0),
                        z: AnimatedNumber::constant(-150.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(60.0),
                        height: AnimatedNumber::constant(60.0),
                        radius: AnimatedNumber::constant(0.0),
                        corner_radii: None,
                        fill: Some(PaintFill::Solid {
                            color: AnimatedColor::solid(ColorRgba::new(0, 200, 255, 255)),
                        }),
                        stroke: None,
                    },
                    ..Default::default()
                }],
            );
            s.camera = Some(CameraSpec {
                x: AnimatedNumber::constant(0.0),
                y: AnimatedNumber::constant(0.0),
                z: AnimatedNumber::constant(0.0),
                zoom: AnimatedNumber::constant(1.0),
                rotation_deg: AnimatedNumber::constant(0.0),
                rotate_x_deg: AnimatedNumber::constant(0.0),
                rotate_y_deg: AnimatedNumber::constant(0.0),
                perspective: AnimatedNumber::constant(1000.0),
                pivot_x: None,
                pivot_y: None,
                look_at: None,
                fov_deg: None,
                focus_z: AnimatedNumber::constant(0.0),
                aperture: AnimatedNumber::constant(0.08),
                max_dof_blur: 24.0,
            });
            s
        };
        let uncached_scene = make_dof_scene(None);
        let cached_scene = make_dof_scene(Some("dof_card_cached"));
        let a_unc = AssetPool::load(&uncached_scene, 32).unwrap();
        let a_cac = AssetPool::load(&cached_scene, 32).unwrap();
        let mut s_unc = RenderSession::new(120, 120, 2.0, BackendPreference::Cpu, a_unc).unwrap();
        let mut s_cac = RenderSession::new(120, 120, 2.0, BackendPreference::Cpu, a_cac).unwrap();
        let px_unc = s_unc
            .render_to_rgba(&evaluate_frame(&uncached_scene, 0), &HashMap::new(), false)
            .unwrap();
        let px_cac = s_cac
            .render_to_rgba(&evaluate_frame(&cached_scene, 0), &HashMap::new(), false)
            .unwrap();
        // Verify non-vacuously that the cyan card and its blurred DoF halo actually rendered at scale=2.0 (240px wide)
        let center_unc = px_at(&px_unc, 240, 120, 120);
        assert!(center_unc[2] > 120, "expected cyan DoF card center at (120, 120), got {center_unc:?}");
        let halo_unc = px_at(&px_unc, 240, 50, 120)[2];
        assert!(
            halo_unc > 20 && halo_unc < 200,
            "expected blurred cyan DoF halo at (50, 120), got blue={halo_unc}"
        );
        // Compare blurred halo pixels right outside the rect edge at scale=2.0 (240px wide)
        let mut max_diff = 0i32;
        for (a, b) in px_unc.iter().zip(px_cac.iter()) {
            max_diff = max_diff.max((*a as i32 - *b as i32).abs());
        }
        assert!(
            max_diff <= 12,
            "cached vs uncached dof_blur at scale=2.0 diverged (max channel diff = {max_diff})"
        );

        // 3. Text max_width inside a wider flex slot must wrap consistently in layout, inspect, and draw
        let layout_scene = empty_scene(
            420,
            240,
            2,
            vec![LayerNode {
                id: "flex_box".into(),
                from: 0,
                duration: 2,
                transform: TransformSpec {
                    x: AnimatedNumber::constant(10.0),
                    y: AnimatedNumber::constant(10.0),
                    ..Default::default()
                },
                kind: LayerKind::Layout {
                    display: LayoutDisplay::Flex,
                    width: LayoutLength::Px {
                        value: AnimatedNumber::constant(400.0),
                    },
                    height: LayoutLength::Auto,
                    padding: LayoutEdges::default(),
                    row_gap: AnimatedNumber::constant(0.0),
                    column_gap: AnimatedNumber::constant(0.0),
                    flex_direction: FlexDirection::Column,
                    flex_wrap: FlexWrap::NoWrap,
                    justify_content: LayoutAlignContent::Normal,
                    align_items: LayoutAlignItems::FlexStart,
                    justify_items: LayoutAlignItems::Normal,
                    align_content: LayoutAlignContent::Normal,
                    grid_template_columns: vec![],
                    grid_template_rows: vec![],
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: None,
                    stroke: None,
                    clip_content: false,
                    children: vec![LayerNode {
                        id: "wrapped_text".into(),
                        from: 0,
                        duration: 2,
                        kind: LayerKind::Text {
                            text: AnimatedString::static_str(
                                "This long sentence must wrap at max_width 110 inside a 400px flex slot",
                            ),
                            runs: vec![],
                            max_width: Some(110.0),
                            line_height: None,
                            font_family: "sans-serif".into(),
                            font_size: 20.0,
                            font_weight: 400,
                            italic: false,
                            color: AnimatedColor::solid(ColorRgba::WHITE),
                            background_color: None,
                            decoration: TextDecoration::None,
                            align: TextAlign::Left,
                            letter_spacing: 0.0,
                            stroke: None,
                            shadow: None,
                            max_lines: None,
                            ellipsis: None,
                        },
                        ..Default::default()
                    }],
                },
                ..Default::default()
            }],
        );
        let a_lay = AssetPool::load(&layout_scene, 32).unwrap();
        let rep = inspect_scene_layout(&layout_scene, &[0], &a_lay);
        let text_node = rep.frames[0]
            .nodes
            .iter()
            .find(|n| n.id == "wrapped_text")
            .unwrap();
        assert!(
            text_node.width <= 112.0 && text_node.height > 40.0,
            "wrapped_text must wrap within max_width=110 inside 400px flex container: {text_node:?}"
        );
        let mut s_lay = RenderSession::new(420, 240, 1.0, BackendPreference::Cpu, a_lay).unwrap();
        let px_lay = s_lay
            .render_to_rgba(&evaluate_frame(&layout_scene, 0), &HashMap::new(), false)
            .unwrap();
        // Verify nothing was drawn past x=140 (because max_width=110 wrapped the text!)
        let right_half_nonblack = (0..240).any(|y| {
            (150..410).any(|x| {
                let p = px_at(&px_lay, 420, x, y);
                p[0] > 10 || p[1] > 10 || p[2] > 10
            })
        });
        assert!(!right_half_nonblack, "wrapped text painted past max_width=110 inside 400px slot");
    }

    #[test]
    fn m5a_sksl_uniform_types_exif_orientation_text_stroke_bg_layout_svg_and_backdrop_cache() {
        // 1. validate_scene_sksl catches uniform type mismatches and child_name collision
        let bad_sksl_scene = SceneDocument {
            layers: vec![LayerNode {
                id: "sksl_bad".into(),
                from: 0,
                duration: 2,
                filter: Some(LayerFilter {
                    shader: Some(SkslShaderSpec {
                        sksl: "uniform shader content; uniform float u_resolution; uniform vec4 u_tint; half4 main(float2 coord) { return content.eval(coord) * u_tint.r + half4(u_resolution); }".into(),
                        child_name: "content".into(),
                        uniforms: HashMap::from([(
                            "u_tint".into(),
                            ShaderUniformValue::Float {
                                value: AnimatedNumber::constant(1.0),
                            },
                        )]),
                        image_uniforms: HashMap::from([("content".into(), "img1".into())]),
                        sample_radius: 0.0,
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..empty_scene(64, 64, 2, vec![])
        };
        let sksl_diags = validate_scene_sksl(&bad_sksl_scene);
        let sksl_codes: std::collections::HashSet<&str> =
            sksl_diags.iter().map(|d| d.code.as_str()).collect();
        assert!(sksl_codes.contains("SKSL_CHILD_NAME_COLLISION"), "{sksl_diags:?}");
        assert!(
            sksl_diags
                .iter()
                .any(|d| d.code == "SKSL_UNIFORM_TYPE_MISMATCH" && d.path.ends_with(".sksl")),
            "expected built-in uniform type mismatch on .sksl, got {sksl_diags:?}"
        );
        assert!(
            sksl_diags
                .iter()
                .any(|d| d.code == "SKSL_UNIFORM_TYPE_MISMATCH" && d.path.ends_with(".uniforms.u_tint")),
            "expected user uniform type mismatch on .uniforms.u_tint, got {sksl_diags:?}"
        );

        // 2. EXIF RightTop (90 deg CW) JPEG decodes upright with swapped dimensions (16x8 -> 8x16) and top half RED
        let dir = tempfile::tempdir().unwrap();
        let exif_jpg = dir.path().join("exif_rot90.jpg");
        {
            let info = ImageInfo::new((16, 8), ColorType::RGBA8888, AlphaType::Premul, None);
            let mut surf = surfaces::raster(&info, None, None).unwrap();
            let c = surf.canvas();
            c.clear(Color::from_rgb(0, 0, 255));
            let mut rp = Paint::default();
            rp.set_color(Color::from_rgb(255, 0, 0));
            c.draw_rect(Rect::from_xywh(0.0, 0.0, 8.0, 8.0), &rp);
            let snap = surf.image_snapshot();
            let encoded = skia_safe::jpeg_encoder::encode_image(
                None,
                &snap,
                &skia_safe::jpeg_encoder::Options::default(),
            )
            .unwrap();
            let raw = encoded.as_bytes();
            assert_eq!(&raw[0..2], &[0xFF, 0xD8]);
            // Minimal big-endian TIFF EXIF APP1 payload (36 bytes total, len=34) with Orientation (0x0112) = 6 (RightTop)
            let app1: [u8; 36] = [
                0xFF, 0xE1, 0x00, 0x22, b'E', b'x', b'i', b'f', 0x00, 0x00, b'M', b'M', 0x00, 0x2A,
                0x00, 0x00, 0x00, 0x08, 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01,
                0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            ];
            let mut out = Vec::with_capacity(raw.len() + app1.len());
            out.extend_from_slice(&raw[0..2]);
            out.extend_from_slice(&app1);
            out.extend_from_slice(&raw[2..]);
            std::fs::write(&exif_jpg, out).unwrap();
        }
        let mut exif_scene = empty_scene(32, 32, 2, vec![]);
        exif_scene.images.push(ImageAsset {
            id: "exif_img".into(),
            path: exif_jpg.to_string_lossy().into(),
        });
        let exif_pool = AssetPool::load(&exif_scene, 16).unwrap();
        match exif_pool.images.get("exif_img").unwrap() {
            assets::StoredImageAsset::Raster(r) => {
                assert_eq!((r.width, r.height), (8, 16), "90-deg EXIF JPEG must swap dims to 8x16");
                let top_px = px_at(&r.pixels, 8, 4, 2);
                let bot_px = px_at(&r.pixels, 8, 4, 13);
                assert!(
                    top_px[0] > 180 && top_px[2] < 80,
                    "top half after RightTop rotation must be red, got {top_px:?}"
                );
                assert!(
                    bot_px[2] > 180 && bot_px[0] < 80,
                    "bottom half after RightTop rotation must be blue, got {bot_px:?}"
                );
            }
            other => panic!("expected raster asset, got {}", std::any::type_name_of_val(other)),
        }

        // 3. Text with background_color + stroke keeps background behind stroke (outer stroke remains visible)
        // AND TextAlign::Center with max_width=None draws visibly inside canvas [0..200]
        let txt_scene = empty_scene(
            200,
            100,
            2,
            vec![
                LayerNode {
                    id: "txt_bg_stroke".into(),
                    from: 0,
                    duration: 2,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(20.0),
                        y: AnimatedNumber::constant(10.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str("HI"),
                        runs: vec![],
                        max_width: Some(120.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 40.0,
                        font_weight: 700,
                        italic: false,
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        background_color: Some(AnimatedColor::solid(ColorRgba::new(0, 0, 220, 255))),
                        decoration: TextDecoration::None,
                        align: TextAlign::Left,
                        letter_spacing: 0.0,
                        stroke: Some(StrokeSpec {
                            color: AnimatedColor::solid(ColorRgba::new(240, 20, 20, 255)),
                            fill: None,
                            width: AnimatedNumber::constant(8.0),
                            cap: StrokeCap::Round,
                            join: StrokeJoin::Round,
                            dash: vec![],
                            dash_offset: AnimatedNumber::constant(0.0),
                        }),
                        shadow: None,
                        max_lines: None,
                        ellipsis: None,
                    },
                    ..Default::default()
                },
                LayerNode {
                    id: "txt_center_unbounded".into(),
                    from: 0,
                    duration: 2,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(20.0),
                        y: AnimatedNumber::constant(60.0),
                        ..Default::default()
                    },
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str("OK"),
                        runs: vec![],
                        max_width: None,
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 24.0,
                        font_weight: 700,
                        italic: false,
                        color: AnimatedColor::solid(ColorRgba::new(20, 240, 80, 255)),
                        background_color: None,
                        decoration: TextDecoration::None,
                        align: TextAlign::Center,
                        letter_spacing: 0.0,
                        stroke: None,
                        shadow: None,
                        max_lines: None,
                        ellipsis: None,
                    },
                    ..Default::default()
                },
            ],
        );
        let txt_pool = AssetPool::load(&txt_scene, 16).unwrap();
        let mut txt_sess = RenderSession::new(200, 100, 1.0, BackendPreference::Cpu, txt_pool).unwrap();
        let txt_px = txt_sess
            .render_to_rgba(&evaluate_frame(&txt_scene, 0), &HashMap::new(), false)
            .unwrap();
        let red_stroke_visible = (10..55).any(|y| {
            (20..120).any(|x| {
                let p = px_at(&txt_px, 200, x, y);
                p[0] > 180 && p[2] < 80
            })
        });
        assert!(
            red_stroke_visible,
            "red outer text stroke must remain visible when background_color is set"
        );
        let green_center_visible = (55..95).any(|y| {
            (15..120).any(|x| {
                let p = px_at(&txt_px, 200, x, y);
                p[1] > 180 && p[0] < 80
            })
        });
        assert!(
            green_center_visible,
            "TextAlign::Center without max_width must render visibly inside [0..200]"
        );

        // 4. Auto-sized SVG in Flex layout resolves intrinsic 90x45 size instead of 0x0
        let svg_path = dir.path().join("box.svg");
        std::fs::write(
            &svg_path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="90" height="45"><rect width="90" height="45" fill="#FF0000"/></svg>"##,
        )
        .unwrap();
        let mut svg_scene = empty_scene(
            200,
            100,
            2,
            vec![LayerNode {
                id: "flex_svg".into(),
                from: 0,
                duration: 2,
                kind: LayerKind::Layout {
                    display: LayoutDisplay::Flex,
                    width: LayoutLength::Px {
                        value: AnimatedNumber::constant(200.0),
                    },
                    height: LayoutLength::Px {
                        value: AnimatedNumber::constant(100.0),
                    },
                    padding: LayoutEdges::default(),
                    row_gap: AnimatedNumber::constant(0.0),
                    column_gap: AnimatedNumber::constant(0.0),
                    flex_direction: FlexDirection::Row,
                    flex_wrap: FlexWrap::NoWrap,
                    justify_content: LayoutAlignContent::Normal,
                    align_items: LayoutAlignItems::FlexStart,
                    justify_items: LayoutAlignItems::Normal,
                    align_content: LayoutAlignContent::Normal,
                    grid_template_columns: vec![],
                    grid_template_rows: vec![],
                    radius: AnimatedNumber::constant(0.0),
                    corner_radii: None,
                    fill: None,
                    stroke: None,
                    clip_content: false,
                    children: vec![LayerNode {
                        id: "svg_item".into(),
                        from: 0,
                        duration: 2,
                        kind: LayerKind::Image {
                            asset_id: "svg_box".into(),
                            width: AnimatedNumber::constant(0.0),
                            height: AnimatedNumber::constant(0.0),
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
                },
                ..Default::default()
            }],
        );
        svg_scene.images.push(ImageAsset {
            id: "svg_box".into(),
            path: svg_path.to_string_lossy().into(),
        });
        let svg_pool = AssetPool::load(&svg_scene, 16).unwrap();
        let svg_rep = inspect_scene_layout(&svg_scene, &[0], &svg_pool);
        let svg_node = svg_rep.frames[0]
            .nodes
            .iter()
            .find(|n| n.id == "svg_item")
            .unwrap();
        assert!(
            (svg_node.width - 90.0).abs() < 1.0 && (svg_node.height - 45.0).abs() < 1.0,
            "auto-sized SVG in flex container must resolve intrinsic 90x45, got {svg_node:?}"
        );

        // 5. Parent Group with cache_key must NOT disable descendant backdrop_blur
        let bd_scene = empty_scene(
            100,
            100,
            2,
            vec![
                LayerNode {
                    id: "bg_split".into(),
                    from: 0,
                    duration: 2,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(50.0),
                        height: AnimatedNumber::constant(100.0),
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
                    id: "cached_parent".into(),
                    from: 0,
                    duration: 2,
                    cache_key: Some("grp_with_backdrop".into()),
                    kind: LayerKind::Group {
                        preserve_3d: false,
                        children: vec![LayerNode {
                            id: "glass_child".into(),
                            from: 0,
                            duration: 2,
                            transform: TransformSpec {
                                x: AnimatedNumber::constant(30.0),
                                y: AnimatedNumber::constant(20.0),
                                ..Default::default()
                            },
                            filter: Some(LayerFilter {
                                backdrop_blur: AnimatedNumber::constant(12.0),
                                ..Default::default()
                            }),
                            kind: LayerKind::Rect {
                                width: AnimatedNumber::constant(40.0),
                                height: AnimatedNumber::constant(60.0),
                                radius: AnimatedNumber::constant(0.0),
                                corner_radii: None,
                                fill: Some(PaintFill::Solid {
                                    color: AnimatedColor::solid(ColorRgba::new(255, 255, 255, 40)),
                                }),
                                stroke: None,
                            },
                            ..Default::default()
                        }],
                    },
                    ..Default::default()
                },
            ],
        );
        let bd_pool = AssetPool::load(&bd_scene, 16).unwrap();
        let mut bd_sess = RenderSession::new(100, 100, 1.0, BackendPreference::Cpu, bd_pool).unwrap();
        let bd_px = bd_sess
            .render_to_rgba(&evaluate_frame(&bd_scene, 0), &HashMap::new(), false)
            .unwrap();
        // Just to the right of x=50 inside the glass card (x=54, y=50): blurred red light must bleed across x=50
        let bleed = px_at(&bd_px, 100, 54, 50);
        assert!(
            bleed[0] > bleed[2] + 20,
            "descendant backdrop_blur under cached parent must blur background red across seam: {bleed:?}"
        );
    }
}
