//! framex-render: Dual-track (CPU zero-copy + GPU Metal/Vulkan) Skia 2D rendering core.

pub mod assets;
pub mod backend;
pub mod draw;
mod egl_headless;

pub use assets::{AssetPool, DecodedVideoFrame, RenderError, SharedLayerCache, SharedRgbaImage};
pub use backend::{probe_gpu, ActiveBackend, GpuProbeInfo, RenderSession};

use framex_ir::ColorRgba;
use skia_safe::textlayout::{FontCollection, ParagraphBuilder, ParagraphStyle, TextStyle};
use skia_safe::{
    png_encoder, surfaces, AlphaType, Color, ColorType, Data, FontMgr, ImageInfo, Paint, Rect,
};

/// Encodes an RGBA8888 pixel buffer to PNG bytes using Skia's native libpng encoder.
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
    let img = skia_safe::images::raster_from_data(&info, Data::new_copy(rgba), (width as usize) * 4)
        .ok_or(RenderError::PngEncode)?;
    let data = png_encoder::encode_image(None, &img, &png_encoder::Options::default())
        .ok_or(RenderError::PngEncode)?;
    Ok(data.as_bytes().to_vec())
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

        let data = Data::new_copy(rgba);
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
    let bytes = pixmap.bytes().ok_or(RenderError::ReadPixels)?;
    let png = encode_rgba_png(bytes, grid_w, grid_h, false)?;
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
    }
}
