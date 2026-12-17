//! framex-render: Dual-track (CPU zero-copy + GPU Metal/Vulkan) Skia 2D rendering core.

pub mod assets;
pub mod backend;
pub mod draw;
mod egl_headless;

pub use assets::{
    AssetPool, CachedLayerEntry, DecodedVideoFrame, RenderError, SharedLayerCache, SharedRgbaImage,
};
pub use backend::{probe_gpu, ActiveBackend, AsyncYuvFrame, GpuProbeInfo, RenderSession};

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
            fonts: vec![],
            images: vec![],
            videos: vec![],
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
                            offset_x: 0.0,
                            offset_y: 4.0,
                            blur: 8.0,
                            color: ColorRgba::new(0, 0, 0, 128),
                        }),
                    }),
                    clip: None,
                    kind: LayerKind::Rect {
                        width: AnimatedNumber::constant(280.0),
                        height: AnimatedNumber::constant(140.0),
                        radius: AnimatedNumber::constant(16.0),
                        fill: Some(PaintFill::LinearGradient {
                            x0: 0.0,
                            y0: 0.0,
                            x1: 280.0,
                            y1: 140.0,
                            stops: vec![
                                GradientStop { offset: 0.0, color: ColorRgba::new(56, 189, 248, 255) },
                                GradientStop { offset: 1.0, color: ColorRgba::new(99, 102, 241, 255) },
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
                    kind: LayerKind::Text {
                        text: AnimatedString::static_str("framex 中文测试"),
                        runs: vec![],
                        max_width: Some(240.0),
                        line_height: None,
                        font_family: "sans-serif".into(),
                        font_size: 24.0,
                        font_weight: 700,
                        color: AnimatedColor::solid(ColorRgba::WHITE),
                        align: TextAlign::Left,
                        letter_spacing: 0.0,
                        stroke: None,
                        shadow: None,
                        max_lines: None,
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
            fonts: vec![],
            images: vec![],
            videos: vec![],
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
                kind: LayerKind::Group {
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
                        kind: LayerKind::Rect {
                            width: AnimatedNumber::constant(40.0),
                            height: AnimatedNumber::constant(30.0),
                            radius: AnimatedNumber::constant(0.0),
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
}
