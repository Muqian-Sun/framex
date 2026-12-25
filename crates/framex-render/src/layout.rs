//! W3C Flexbox / CSS Grid auto-layout solver (`taffy 0.17.0`), Skia text measurement (`measureText` / `fitText`),
//! and AI-Agent layout overflow/truncation diagnostics (`inspectLayout`).

use std::fs;

use framex_ir::*;
use skia_safe::textlayout::{FontCollection, TypefaceFontProvider};
use skia_safe::{Data, FontMgr};
use taffy::prelude::*;
use taffy::style_helpers;

use crate::assets::{AssetPool, RenderError, StoredImageAsset};
use crate::draw::{
    build_paragraph_for_measure, compute_layer_local_bounds, get_or_build_paragraph,
    resolve_motion_path, ParagraphParams, ThreadDrawState,
};

#[derive(Debug, Clone, Copy)]
pub struct ComputedLayoutBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

pub(crate) fn effective_text_max_width(
    layout_size: Option<(f32, f32)>,
    max_width: Option<f32>,
) -> Option<f32> {
    match (layout_size.map(|s| s.0.max(1.0)), max_width) {
        (Some(lw), Some(mw)) => Some(lw.min(mw).max(1.0)),
        (Some(lw), None) => Some(lw),
        (None, Some(mw)) => Some(mw.max(1.0)),
        (None, None) => None,
    }
}

/// Solved layout tree mirroring an `EvaluatedLayoutContainer` subtree index-for-index.
#[derive(Debug, Clone)]
pub struct SolvedLayoutTree {
    pub root: ComputedLayoutBox,
    pub children: Vec<SolvedLayoutChild>,
}

#[derive(Debug, Clone)]
pub struct SolvedLayoutChild {
    pub rect: ComputedLayoutBox,
    /// Populated iff the corresponding child is itself an `EvaluatedLayerKind::Layout`.
    pub subtree: Option<SolvedLayoutTree>,
}

enum BuiltTreeNode {
    Leaf(NodeId),
    Container {
        node_id: NodeId,
        children: Vec<BuiltTreeNode>,
    },
}

fn to_dimension(len: EvaluatedLayoutLength) -> Dimension {
    match len {
        EvaluatedLayoutLength::Auto => Dimension::AUTO,
        EvaluatedLayoutLength::Px(v) => Dimension::length(v),
        EvaluatedLayoutLength::Percent(v) => Dimension::percent(v / 100.0),
    }
}

fn to_lpa(len: EvaluatedLayoutLength) -> LengthPercentageAuto {
    match len {
        EvaluatedLayoutLength::Auto => LengthPercentageAuto::AUTO,
        EvaluatedLayoutLength::Px(v) => LengthPercentageAuto::length(v),
        EvaluatedLayoutLength::Percent(v) => LengthPercentageAuto::percent(v / 100.0),
    }
}

fn to_lp_or_zero(len: EvaluatedLayoutLength) -> LengthPercentage {
    match len {
        EvaluatedLayoutLength::Auto => LengthPercentage::ZERO,
        EvaluatedLayoutLength::Px(v) => LengthPercentage::length(v.max(0.0)),
        EvaluatedLayoutLength::Percent(v) => LengthPercentage::percent(v.max(0.0) / 100.0),
    }
}

fn to_padding_rect(e: EvaluatedLayoutEdges) -> taffy::Rect<LengthPercentage> {
    taffy::Rect {
        top: to_lp_or_zero(e.top),
        right: to_lp_or_zero(e.right),
        bottom: to_lp_or_zero(e.bottom),
        left: to_lp_or_zero(e.left),
    }
}

fn to_lpa_rect(e: EvaluatedLayoutEdges) -> taffy::Rect<LengthPercentageAuto> {
    taffy::Rect {
        top: to_lpa(e.top),
        right: to_lpa(e.right),
        bottom: to_lpa(e.bottom),
        left: to_lpa(e.left),
    }
}

fn to_flex_direction(d: framex_ir::FlexDirection) -> taffy::FlexDirection {
    match d {
        framex_ir::FlexDirection::Row => taffy::FlexDirection::Row,
        framex_ir::FlexDirection::Column => taffy::FlexDirection::Column,
        framex_ir::FlexDirection::RowReverse => taffy::FlexDirection::RowReverse,
        framex_ir::FlexDirection::ColumnReverse => taffy::FlexDirection::ColumnReverse,
    }
}

fn to_flex_wrap(w: framex_ir::FlexWrap) -> taffy::FlexWrap {
    match w {
        framex_ir::FlexWrap::NoWrap => taffy::FlexWrap::NoWrap,
        framex_ir::FlexWrap::Wrap => taffy::FlexWrap::Wrap,
        framex_ir::FlexWrap::WrapReverse => taffy::FlexWrap::WrapReverse,
    }
}

fn to_align_items(a: LayoutAlignItems) -> AlignItems {
    match a {
        LayoutAlignItems::Normal => AlignItems::NORMAL,
        LayoutAlignItems::Start => AlignItems::START,
        LayoutAlignItems::End => AlignItems::END,
        LayoutAlignItems::FlexStart => AlignItems::FLEX_START,
        LayoutAlignItems::FlexEnd => AlignItems::FLEX_END,
        LayoutAlignItems::Center => AlignItems::CENTER,
        LayoutAlignItems::Baseline => AlignItems::BASELINE,
        LayoutAlignItems::Stretch => AlignItems::STRETCH,
    }
}

fn to_align_content(a: LayoutAlignContent) -> AlignContent {
    match a {
        LayoutAlignContent::Normal => AlignContent::NORMAL,
        LayoutAlignContent::Start => AlignContent::START,
        LayoutAlignContent::End => AlignContent::END,
        LayoutAlignContent::FlexStart => AlignContent::FLEX_START,
        LayoutAlignContent::FlexEnd => AlignContent::FLEX_END,
        LayoutAlignContent::Center => AlignContent::CENTER,
        LayoutAlignContent::Stretch => AlignContent::STRETCH,
        LayoutAlignContent::SpaceBetween => AlignContent::SPACE_BETWEEN,
        LayoutAlignContent::SpaceEvenly => AlignContent::SPACE_EVENLY,
        LayoutAlignContent::SpaceAround => AlignContent::SPACE_AROUND,
    }
}

fn to_grid_placement(p: GridPlacementSpec) -> GridPlacement {
    match p {
        GridPlacementSpec::Auto => GridPlacement::Auto,
        GridPlacementSpec::Line { index } => style_helpers::line(index),
        GridPlacementSpec::Span { count } => style_helpers::span(count),
    }
}

fn to_grid_line(g: GridLineSpec) -> taffy::Line<GridPlacement> {
    taffy::Line {
        start: to_grid_placement(g.start),
        end: to_grid_placement(g.end),
    }
}

fn to_grid_track<S: taffy::CheapCloneStr>(t: LayoutTrack) -> GridTemplateComponent<S> {
    let f: TrackSizingFunction = match t {
        LayoutTrack::Auto => style_helpers::auto(),
        LayoutTrack::Px { value } => style_helpers::length(value),
        LayoutTrack::Percent { value } => style_helpers::percent(value / 100.0),
        // CSS Grid `1fr` equivalent to `minmax(0, Nfr)` so equal columns remain strictly equal
        LayoutTrack::Fr { value } => style_helpers::flex(value),
        LayoutTrack::MinContent => style_helpers::min_content(),
        LayoutTrack::MaxContent => style_helpers::max_content(),
        LayoutTrack::MinMax { min, max } => {
            let min_fn: MinTrackSizingFunction = match min {
                LayoutTrackMin::Auto => style_helpers::auto(),
                LayoutTrackMin::MinContent => style_helpers::min_content(),
                LayoutTrackMin::MaxContent => style_helpers::max_content(),
                LayoutTrackMin::Px { value } => style_helpers::length(value),
                LayoutTrackMin::Percent { value } => style_helpers::percent(value / 100.0),
            };
            let max_fn: MaxTrackSizingFunction = match max {
                LayoutTrackMax::Auto => style_helpers::auto(),
                LayoutTrackMax::MinContent => style_helpers::min_content(),
                LayoutTrackMax::MaxContent => style_helpers::max_content(),
                LayoutTrackMax::Px { value } => style_helpers::length(value),
                LayoutTrackMax::Percent { value } => style_helpers::percent(value / 100.0),
                LayoutTrackMax::Fr { value } => style_helpers::fr(value),
            };
            style_helpers::minmax(min_fn, max_fn)
        }
    };
    GridTemplateComponent::Single(f)
}

fn apply_item_style(style: &mut Style, item: Option<&EvaluatedLayoutItem>) {
    let Some(it) = item else {
        return;
    };
    if !matches!(it.width, EvaluatedLayoutLength::Auto) {
        style.size.width = to_dimension(it.width);
    }
    if !matches!(it.height, EvaluatedLayoutLength::Auto) {
        style.size.height = to_dimension(it.height);
    }
    style.min_size = taffy::Size {
        width: to_lpa(it.min_width),
        height: to_lpa(it.min_height),
    };
    style.max_size = taffy::Size {
        width: to_lpa(it.max_width),
        height: to_lpa(it.max_height),
    };
    style.margin = to_lpa_rect(it.margin);
    style.flex_grow = it.flex_grow;
    style.flex_shrink = it.flex_shrink;
    style.flex_basis = to_dimension(it.flex_basis);
    style.align_self = it.align_self.map(to_align_items);
    style.justify_self = it.justify_self.map(to_align_items);
    style.position = match it.position {
        LayoutPosition::Relative => Position::Relative,
        LayoutPosition::Absolute => Position::Absolute,
    };
    style.inset = to_lpa_rect(it.inset);
    style.aspect_ratio = it.aspect_ratio;
    style.grid_column = to_grid_line(it.grid_column);
    style.grid_row = to_grid_line(it.grid_row);
}

fn build_container_style(
    layer: &EvaluatedLayer,
    c: &EvaluatedLayoutContainer,
    is_root: bool,
) -> Style {
    let mut style = Style {
        display: match c.display {
            LayoutDisplay::Flex => Display::Flex,
            LayoutDisplay::Grid => Display::Grid,
        },
        // Every Layout container establishes a containing block for `position: absolute` children
        position: Position::Relative,
        size: taffy::Size {
            width: to_dimension(c.width),
            height: to_dimension(c.height),
        },
        padding: to_padding_rect(c.padding),
        gap: taffy::Size {
            width: LengthPercentage::length(c.column_gap.max(0.0)),
            height: LengthPercentage::length(c.row_gap.max(0.0)),
        },
        flex_direction: to_flex_direction(c.flex_direction),
        flex_wrap: to_flex_wrap(c.flex_wrap),
        justify_content: to_align_content(c.justify_content),
        align_items: to_align_items(c.align_items),
        justify_items: to_align_items(c.justify_items),
        align_content: to_align_content(c.align_content),
        grid_template_columns: c.grid_template_columns.iter().copied().map(to_grid_track).collect(),
        grid_template_rows: c.grid_template_rows.iter().copied().map(to_grid_track).collect(),
        ..Style::DEFAULT
    };
    if c.clip_content {
        style.overflow = taffy::Point {
            x: taffy::Overflow::Hidden,
            y: taffy::Overflow::Hidden,
        };
    }
    if !is_root {
        apply_item_style(&mut style, layer.layout.as_ref());
    } else if let Some(it) = layer.layout.as_ref() {
        // Root container may also honor min/max/aspect_ratio constraints if provided
        style.min_size = taffy::Size {
            width: to_lpa(it.min_width),
            height: to_lpa(it.min_height),
        };
        style.max_size = taffy::Size {
            width: to_lpa(it.max_width),
            height: to_lpa(it.max_height),
        };
        style.aspect_ratio = it.aspect_ratio;
    }
    style
}

fn build_leaf_style(layer: &EvaluatedLayer) -> Style {
    let mut style = Style {
        position: Position::Relative,
        ..Style::DEFAULT
    };
    // Inherit intrinsic dimensions from explicit layer width/height when `layout.width/height` is Auto.
    // Leaving width/height == 0.0 keeps `Dimension::AUTO`, allowing Grid `1fr` or Flex `stretch`/`flex_grow` to size it!
    match &layer.kind {
        EvaluatedLayerKind::Rect { width, height, .. }
        | EvaluatedLayerKind::Image { width, height, .. }
        | EvaluatedLayerKind::ImageSequence { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. }
        | EvaluatedLayerKind::Lottie { width, height, .. } => {
            if *width > 0.0 {
                style.size.width = Dimension::length(*width);
            }
            if *height > 0.0 {
                style.size.height = Dimension::length(*height);
            }
        }
        EvaluatedLayerKind::Circle { radius, .. } => {
            if *radius > 0.0 {
                let d = *radius * 2.0;
                style.size.width = Dimension::length(d);
                style.size.height = Dimension::length(d);
            }
        }
        _ => {}
    }
    apply_item_style(&mut style, layer.layout.as_ref());
    style
}

fn build_taffy_subtree<'a>(
    taffy: &mut TaffyTree<&'a EvaluatedLayer>,
    layer: &'a EvaluatedLayer,
    is_root: bool,
) -> BuiltTreeNode {
    match &layer.kind {
        EvaluatedLayerKind::Layout(c) => {
            let mut built_children = Vec::with_capacity(c.children.len());
            let mut child_ids = Vec::with_capacity(c.children.len());
            for ch in &c.children {
                let built = build_taffy_subtree(taffy, ch, false);
                let id = match &built {
                    BuiltTreeNode::Leaf(nid) => *nid,
                    BuiltTreeNode::Container { node_id, .. } => *node_id,
                };
                child_ids.push(id);
                built_children.push(built);
            }
            let style = build_container_style(layer, c, is_root);
            let node_id = taffy
                .new_with_children(style, &child_ids)
                .expect("taffy container allocation");
            BuiltTreeNode::Container {
                node_id,
                children: built_children,
            }
        }
        _ => {
            let style = build_leaf_style(layer);
            let node_id = taffy
                .new_leaf_with_context(style, layer)
                .expect("taffy leaf allocation");
            BuiltTreeNode::Leaf(node_id)
        }
    }
}

fn extract_box(taffy: &TaffyTree<&EvaluatedLayer>, node_id: NodeId) -> ComputedLayoutBox {
    let l = taffy.layout(node_id).expect("computed taffy layout");
    ComputedLayoutBox {
        x: l.location.x,
        y: l.location.y,
        width: l.size.width.max(0.0),
        height: l.size.height.max(0.0),
    }
}

fn extract_solved_tree(
    taffy: &TaffyTree<&EvaluatedLayer>,
    node: &BuiltTreeNode,
) -> SolvedLayoutTree {
    match node {
        BuiltTreeNode::Container { node_id, children } => {
            let root = extract_box(taffy, *node_id);
            let solved_children = children
                .iter()
                .map(|ch| match ch {
                    BuiltTreeNode::Leaf(nid) => SolvedLayoutChild {
                        rect: extract_box(taffy, *nid),
                        subtree: None,
                    },
                    BuiltTreeNode::Container { node_id: cid, .. } => {
                        let rect = extract_box(taffy, *cid);
                        let subtree = extract_solved_tree(taffy, ch);
                        SolvedLayoutChild {
                            rect,
                            subtree: Some(subtree),
                        }
                    }
                })
                .collect();
            SolvedLayoutTree {
                root,
                children: solved_children,
            }
        }
        BuiltTreeNode::Leaf(nid) => SolvedLayoutTree {
            root: extract_box(taffy, *nid),
            children: Vec::new(),
        },
    }
}

fn measure_leaf_layer(
    layer: &EvaluatedLayer,
    known_dimensions: taffy::Size<Option<f32>>,
    available_space: taffy::Size<AvailableSpace>,
    state: &mut ThreadDrawState,
    assets: &AssetPool,
) -> taffy::Size<f32> {
    if let (Some(w), Some(h)) = (known_dimensions.width, known_dimensions.height) {
        return taffy::Size {
            width: w.max(0.0),
            height: h.max(0.0),
        };
    }

    match &layer.kind {
        EvaluatedLayerKind::Text {
            text,
            runs,
            max_width,
            line_height,
            font_family,
            font_size,
            font_weight,
            italic,
            color,
            background_color,
            decoration,
            align,
            letter_spacing,
            stroke,
            shadow,
            max_lines,
            ellipsis,
        } => {
            let make_params = |mw: Option<f32>| ParagraphParams {
                text,
                runs,
                max_width: mw,
                line_height: *line_height,
                font_family,
                font_size: *font_size,
                font_weight: *font_weight,
                italic: *italic,
                color: *color,
                background_color: *background_color,
                decoration: *decoration,
                align: *align,
                letter_spacing: *letter_spacing,
                stroke: stroke.as_ref(),
                shadow: shadow.as_ref(),
                max_lines: *max_lines,
                ellipsis: ellipsis.as_deref(),
            };

            if known_dimensions.width.is_none()
                && matches!(available_space.width, AvailableSpace::MinContent)
            {
                let probe_w = {
                    let cached = get_or_build_paragraph(state, &make_params(*max_width));
                    let mut min_w = cached.fill.min_intrinsic_width().ceil();
                    if let Some(mw) = *max_width {
                        min_w = min_w.min(mw);
                    }
                    min_w.max(1.0)
                };
                let cached = get_or_build_paragraph(state, &make_params(Some(probe_w)));
                return taffy::Size {
                    width: probe_w,
                    height: known_dimensions
                        .height
                        .unwrap_or_else(|| cached.fill.height().ceil()),
                };
            }

            let avail_w = match known_dimensions.width {
                Some(w) => Some(w.max(1.0)),
                None => match available_space.width {
                    AvailableSpace::Definite(w) => Some(w.max(1.0)),
                    AvailableSpace::MaxContent => None,
                    AvailableSpace::MinContent => unreachable!(),
                },
            };
            let layout_w = match (avail_w, *max_width) {
                (Some(a), Some(m)) => Some(a.min(m).max(1.0)),
                (Some(a), None) => Some(a),
                (None, Some(m)) => Some(m.max(1.0)),
                (None, None) => None,
            };
            let cached = get_or_build_paragraph(state, &make_params(layout_w));
            let natural_w = if layout_w.is_none() {
                cached.fill.max_intrinsic_width().ceil()
            } else {
                cached.fill.longest_line().ceil()
            };
            let natural_h = cached.fill.height().ceil();
            taffy::Size {
                width: known_dimensions.width.unwrap_or(natural_w).max(0.0),
                height: known_dimensions.height.unwrap_or(natural_h).max(0.0),
            }
        }
        EvaluatedLayerKind::Rect { width, height, .. }
        | EvaluatedLayerKind::ImageSequence { width, height, .. }
        | EvaluatedLayerKind::Video { width, height, .. }
        | EvaluatedLayerKind::Lottie { width, height, .. } => taffy::Size {
            width: known_dimensions.width.unwrap_or(*width).max(0.0),
            height: known_dimensions.height.unwrap_or(*height).max(0.0),
        },
        EvaluatedLayerKind::Image {
            asset_id,
            width,
            height,
            ..
        } => {
            let intrinsic = match assets.images.get(asset_id) {
                Some(StoredImageAsset::Raster(r)) => Some((r.width as f32, r.height as f32)),
                Some(StoredImageAsset::Animated(a)) => Some((a.width as f32, a.height as f32)),
                Some(StoredImageAsset::Svg(_)) => state.get_svg_dom(asset_id, assets).and_then(|dom| {
                    let root = dom.root();
                    let sz = root.intrinsic_size();
                    if sz.width > 0.0 && sz.height > 0.0 {
                        Some((sz.width, sz.height))
                    } else {
                        root.view_box().and_then(|vb| {
                            if vb.width() > 0.0 && vb.height() > 0.0 {
                                Some((vb.width(), vb.height()))
                            } else {
                                None
                            }
                        })
                    }
                }),
                None => None,
            };
            let (iw, ih) = match (*width > 0.0, *height > 0.0, intrinsic) {
                (true, true, _) => (*width, *height),
                (true, false, Some((aw, ah))) if aw > 0.0 && ah > 0.0 => (*width, *width * (ah / aw)),
                (false, true, Some((aw, ah))) if aw > 0.0 && ah > 0.0 => (*height * (aw / ah), *height),
                (false, false, Some((aw, ah))) => (aw, ah),
                _ => (*width, *height),
            };
            taffy::Size {
                width: known_dimensions.width.unwrap_or(iw).max(0.0),
                height: known_dimensions.height.unwrap_or(ih).max(0.0),
            }
        }
        EvaluatedLayerKind::Circle { radius, .. } => {
            let d = (*radius * 2.0).max(0.0);
            taffy::Size {
                width: known_dimensions.width.unwrap_or(d).max(0.0),
                height: known_dimensions.height.unwrap_or(d).max(0.0),
            }
        }
        _ => {
            let (bw, bh) = compute_layer_local_bounds(layer, state, 0.0, None)
                .map(|b| (b.width().max(0.0), b.height().max(0.0)))
                .unwrap_or((0.0, 0.0));
            taffy::Size {
                width: known_dimensions.width.unwrap_or(bw).max(0.0),
                height: known_dimensions.height.unwrap_or(bh).max(0.0),
            }
        }
    }
}

/// Solves an entire `EvaluatedLayoutContainer` subtree (including nested Flex/Grid containers)
/// in a single `taffy 0.17.0` pass using exact Skia paragraph measurement for Text leaves.
pub fn solve_layout_tree(
    root_layer: &EvaluatedLayer,
    _container: &EvaluatedLayoutContainer,
    available_w: f32,
    available_h: f32,
    state: &mut ThreadDrawState,
    assets: &AssetPool,
) -> SolvedLayoutTree {
    let mut taffy: TaffyTree<&EvaluatedLayer> = TaffyTree::new();
    let built = build_taffy_subtree(&mut taffy, root_layer, true);
    let root_id = match &built {
        BuiltTreeNode::Container { node_id, .. } => *node_id,
        BuiltTreeNode::Leaf(nid) => *nid,
    };
    let avail = taffy::Size {
        width: AvailableSpace::Definite(available_w.max(0.0)),
        height: AvailableSpace::Definite(available_h.max(0.0)),
    };
    let _ = taffy.compute_layout_with_measure(root_id, avail, |inputs, _node_id, ctx, style| {
        taffy::compute_leaf_layout(
            inputs,
            style,
            |_, _| 0.0,
            |known_dimensions, available_space| {
                let Some(layer) = ctx.as_deref() else {
                    return taffy::Size::ZERO;
                };
                measure_leaf_layer(layer, known_dimensions, available_space, state, assets)
            },
        )
    });
    extract_solved_tree(&taffy, &built)
}

/// Builds a standalone Skia `FontCollection` from declared `FontAsset`s plus system fallback.
pub fn build_font_collection_from_assets(fonts: &[FontAsset]) -> Result<FontCollection, RenderError> {
    let mut fc = FontCollection::new();
    let sys_fm = FontMgr::new();
    if !fonts.is_empty() {
        let mut provider = TypefaceFontProvider::new();
        for font in fonts {
            let bytes = fs::read(&font.path).map_err(|source| RenderError::AssetIo {
                path: font.path.clone(),
                source,
            })?;
            let tf = sys_fm
                .new_from_data(Data::new_copy(&bytes), None)
                .ok_or_else(|| RenderError::FontLoad {
                    family: font.family.clone(),
                    path: font.path.clone(),
                })?;
            provider.register_typeface(tf, Some(font.family.as_str()));
        }
        fc.set_asset_font_manager(Some(provider.into()));
    }
    fc.set_default_font_manager(sys_fm, None);
    Ok(fc)
}

#[allow(clippy::too_many_arguments)]
pub fn measure_text_metrics_with_fc(
    fc: &FontCollection,
    text: &str,
    runs: &[EvaluatedTextRun],
    max_width: Option<f32>,
    line_height: Option<f32>,
    font_family: &str,
    font_size: f32,
    font_weight: i32,
    italic: bool,
    letter_spacing: f32,
    max_lines: Option<usize>,
    ellipsis: Option<&str>,
) -> TextMetrics {
    let params = ParagraphParams {
        text,
        runs,
        max_width,
        line_height,
        font_family,
        font_size,
        font_weight,
        italic,
        color: ColorRgba::WHITE,
        background_color: None,
        decoration: TextDecoration::None,
        align: TextAlign::Left,
        letter_spacing,
        stroke: None,
        shadow: None,
        max_lines,
        ellipsis,
    };
    let para = build_paragraph_for_measure(fc, &params);
    TextMetrics {
        width: para.longest_line().max(0.0),
        height: para.height().max(0.0),
        max_intrinsic_width: para.max_intrinsic_width().max(0.0),
        min_intrinsic_width: para.min_intrinsic_width().max(0.0),
        line_count: para.line_number(),
        did_exceed_max_lines: para.did_exceed_max_lines(),
    }
}

/// Measures Skia text metrics with exact font shaping, wrapping, and truncation detection.
#[allow(clippy::too_many_arguments)]
pub fn measure_text_metrics(
    fonts: &[FontAsset],
    text: &str,
    runs: &[TextRunSpec],
    max_width: Option<f32>,
    line_height: Option<f32>,
    font_family: &str,
    font_size: f32,
    font_weight: i32,
    italic: bool,
    letter_spacing: f32,
    max_lines: Option<usize>,
    ellipsis: Option<&str>,
) -> Result<TextMetrics, RenderError> {
    let fc = build_font_collection_from_assets(fonts)?;
    let eval_runs: Vec<EvaluatedTextRun> = runs
        .iter()
        .map(|r| EvaluatedTextRun {
            text: eval_string_at(&r.text, 0.0),
            font_family: r.font_family.clone(),
            font_size: r.font_size,
            font_weight: r.font_weight,
            italic: r.italic,
            color: eval_color_at(&r.color, 0.0),
            background_color: r.background_color.as_ref().map(|c| eval_color_at(c, 0.0)),
            decoration: r.decoration,
            letter_spacing: r.letter_spacing,
            stroke: None,
        })
        .collect();
    Ok(measure_text_metrics_with_fc(
        &fc,
        text,
        &eval_runs,
        max_width,
        line_height,
        font_family,
        font_size,
        font_weight,
        italic,
        letter_spacing,
        max_lines,
        ellipsis,
    ))
}

/// Binary-searches the largest `font_size` in `[min_font_size, max_font_size]` that fits inside
/// `target_width` (single-line by default, or multi-line when `target_height` / `max_lines` is set).
#[allow(clippy::too_many_arguments)]
pub fn fit_text_size(
    fonts: &[FontAsset],
    text: &str,
    target_width: f32,
    target_height: Option<f32>,
    min_font_size: f32,
    max_font_size: f32,
    font_family: &str,
    font_weight: i32,
    italic: bool,
    letter_spacing: f32,
    line_height_ratio: Option<f32>,
    max_lines: Option<usize>,
    ellipsis: Option<&str>,
) -> Result<FitTextResult, RenderError> {
    let fc = build_font_collection_from_assets(fonts)?;
    let multiline = target_height.is_some() || max_lines.is_some();

    let eval_size = |sz: f32| -> (TextMetrics, bool) {
        let lh = line_height_ratio.map(|r| sz * r);
        let mw = if multiline { Some(target_width) } else { None };
        let m = measure_text_metrics_with_fc(
            &fc,
            text,
            &[],
            mw,
            lh,
            font_family,
            sz,
            font_weight,
            italic,
            letter_spacing,
            max_lines,
            ellipsis,
        );
        let fits = if multiline {
            !m.did_exceed_max_lines
                && m.width <= target_width + 0.5
                && target_height.map(|th| m.height <= th + 0.5).unwrap_or(true)
        } else {
            m.max_intrinsic_width <= target_width + 0.5 && m.line_count <= 1
        };
        (m, fits)
    };

    let (min_m, min_fits) = eval_size(min_font_size);
    if !min_fits {
        return Ok(FitTextResult {
            font_size: min_font_size,
            metrics: min_m,
            fits: false,
        });
    }
    let (max_m, max_fits) = eval_size(max_font_size);
    if max_fits {
        return Ok(FitTextResult {
            font_size: max_font_size,
            metrics: max_m,
            fits: true,
        });
    }

    let mut lo = min_font_size;
    let mut hi = max_font_size;
    let mut best_size = min_font_size;
    let mut best_metrics = min_m;
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        let (m, ok) = eval_size(mid);
        if ok {
            best_size = mid;
            best_metrics = m;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(FitTextResult {
        font_size: best_size,
        metrics: best_metrics,
        fits: true,
    })
}

fn layer_kind_name(kind: &EvaluatedLayerKind) -> &'static str {
    match kind {
        EvaluatedLayerKind::Group { .. } => "group",
        EvaluatedLayerKind::Rect { .. } => "rect",
        EvaluatedLayerKind::Circle { .. } => "circle",
        EvaluatedLayerKind::Polygon { .. } => "polygon",
        EvaluatedLayerKind::Path { .. } => "path",
        EvaluatedLayerKind::Text { .. } => "text",
        EvaluatedLayerKind::Image { .. } => "image",
        EvaluatedLayerKind::ImageSequence { .. } => "image_sequence",
        EvaluatedLayerKind::Video { .. } => "video",
        EvaluatedLayerKind::MeshWarp { .. } => "mesh_warp",
        EvaluatedLayerKind::Lottie { .. } => "lottie",
        EvaluatedLayerKind::Layout(c) => match c.display {
            LayoutDisplay::Flex => "layout_flex",
            LayoutDisplay::Grid => "layout_grid",
        },
    }
}

/// Evaluates layout geometry & emits AI-Agent self-healing warnings (`TEXT_TRUNCATED`, `CONTENT_OVERFLOW`, `OUT_OF_CANVAS`).
pub fn inspect_scene_layout(
    scene: &SceneDocument,
    frames: &[u32],
    assets: &AssetPool,
) -> LayoutInspectResult {
    let mut state = ThreadDrawState::new(assets);
    let target_frames: Vec<u32> = if frames.is_empty() {
        if scene.total_frames > 0 {
            vec![0]
        } else {
            vec![]
        }
    } else {
        frames.to_vec()
    };

    let scene_w = scene.width as f32;
    let scene_h = scene.height as f32;
    let mut reports = Vec::with_capacity(target_frames.len());

    for &frame in &target_frames {
        let eval = evaluate_frame(scene, frame);
        let mut nodes = Vec::new();
        let mut warnings = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn walk_inspect(
            layer: &EvaluatedLayer,
            parent_origin: (f32, f32),
            parent_clipped: bool,
            slot: Option<(ComputedLayoutBox, Option<&SolvedLayoutTree>)>,
            scene_w: f32,
            scene_h: f32,
            state: &mut ThreadDrawState,
            assets: &AssetPool,
            nodes: &mut Vec<LayoutNodeRect>,
            warnings: &mut Vec<LayoutWarning>,
        ) -> (f32, f32, f32, f32) {
            let owned_tree = if slot.is_none() {
                if let EvaluatedLayerKind::Layout(c) = &layer.kind {
                    Some(solve_layout_tree(layer, c, scene_w, scene_h, state, assets))
                } else {
                    None
                }
            } else {
                None
            };
            let active_tree = slot.and_then(|(_, st)| st).or(owned_tree.as_ref());
            let slot_off = slot.map(|(b, _)| (b.x, b.y)).unwrap_or((0.0, 0.0));
            let (mp_dx, mp_dy) = layer
                .transform
                .motion_path
                .as_ref()
                .and_then(|mp| resolve_motion_path(mp, state))
                .map(|(px, py, _)| (px - layer.transform.anchor_x, py - layer.transform.anchor_y))
                .unwrap_or((0.0, 0.0));
            let abs_x = parent_origin.0 + slot_off.0 + layer.transform.x + mp_dx;
            let abs_y = parent_origin.1 + slot_off.1 + layer.transform.y + mp_dy;

            let (w, h) = match &layer.kind {
                EvaluatedLayerKind::Layout(_) => {
                    let b = slot
                        .map(|(r, _)| r)
                        .or_else(|| active_tree.map(|t| t.root))
                        .unwrap_or(ComputedLayoutBox {
                            x: 0.0,
                            y: 0.0,
                            width: 0.0,
                            height: 0.0,
                        });
                    (b.width, b.height)
                }
                EvaluatedLayerKind::Rect { width, height, .. }
                | EvaluatedLayerKind::Image { width, height, .. }
                | EvaluatedLayerKind::ImageSequence { width, height, .. }
                | EvaluatedLayerKind::Video { width, height, .. }
                | EvaluatedLayerKind::Lottie { width, height, .. } => slot
                    .map(|(b, _)| (b.width, b.height))
                    .unwrap_or((*width, *height)),
                EvaluatedLayerKind::Circle { radius, .. } => slot
                    .map(|(b, _)| (b.width, b.height))
                    .unwrap_or((*radius * 2.0, *radius * 2.0)),
                EvaluatedLayerKind::Text {
                    text,
                    runs,
                    max_width,
                    line_height,
                    font_family,
                    font_size,
                    font_weight,
                    italic,
                    color,
                    background_color,
                    decoration,
                    align,
                    letter_spacing,
                    stroke,
                    shadow,
                    max_lines,
                    ellipsis,
                } => {
                    let eff_mw = effective_text_max_width(
                        slot.map(|(b, _)| (b.width, b.height)),
                        *max_width,
                    );
                    let params = ParagraphParams {
                        text,
                        runs,
                        max_width: eff_mw,
                        line_height: *line_height,
                        font_family,
                        font_size: *font_size,
                        font_weight: *font_weight,
                        italic: *italic,
                        color: *color,
                        background_color: *background_color,
                        decoration: *decoration,
                        align: *align,
                        letter_spacing: *letter_spacing,
                        stroke: stroke.as_ref(),
                        shadow: shadow.as_ref(),
                        max_lines: *max_lines,
                        ellipsis: ellipsis.as_deref(),
                    };
                    let cached = get_or_build_paragraph(state, &params);
                    let para_w = cached.fill.longest_line().max(0.0);
                    let para_h = cached.fill.height().max(0.0);
                    let box_w = slot.map(|(b, _)| b.width).unwrap_or(para_w);
                    let box_h = slot.map(|(b, _)| b.height).unwrap_or(para_h);

                    if cached.fill.did_exceed_max_lines() {
                        warnings.push(LayoutWarning {
                            layer_id: layer.id.clone(),
                            code: "TEXT_TRUNCATED".into(),
                            message: format!(
                                "text layer '{}' exceeded max_lines ({:?}) and was truncated",
                                layer.id, max_lines
                            ),
                            rect: [abs_x, abs_y, box_w, box_h],
                        });
                    } else if let Some((b, _)) = slot {
                        if para_h > b.height + 1.5 || para_w > b.width + 1.5 {
                            warnings.push(LayoutWarning {
                                layer_id: layer.id.clone(),
                                code: "TEXT_TRUNCATED".into(),
                                message: format!(
                                    "text layer '{}' measured ({:.1}x{:.1}) exceeds allocated layout box ({:.1}x{:.1})",
                                    layer.id, para_w, para_h, b.width, b.height
                                ),
                                rect: [abs_x, abs_y, para_w.max(b.width), para_h.max(b.height)],
                            });
                        }
                    }
                    (box_w, box_h)
                }
                _ => compute_layer_local_bounds(layer, state, 0.0, None)
                    .map(|b| (b.width().max(0.0), b.height().max(0.0)))
                    .unwrap_or((0.0, 0.0)),
            };

            let (rect_x, rect_y) = if matches!(layer.kind, EvaluatedLayerKind::Circle { .. }) && slot.is_none() {
                (abs_x - w * 0.5, abs_y - h * 0.5)
            } else {
                (abs_x, abs_y)
            };

            let clipped_self = parent_clipped || layer.clip.is_some();
            nodes.push(LayoutNodeRect {
                id: layer.id.clone(),
                kind: layer_kind_name(&layer.kind).to_string(),
                x: rect_x,
                y: rect_y,
                width: w,
                height: h,
                clipped: clipped_self,
            });

            if !parent_clipped
                && w > 0.0
                && h > 0.0
                && (rect_x < -1.0
                    || rect_y < -1.0
                    || rect_x + w > scene_w + 1.0
                    || rect_y + h > scene_h + 1.0)
            {
                warnings.push(LayoutWarning {
                    layer_id: layer.id.clone(),
                    code: "OUT_OF_CANVAS".into(),
                    message: format!(
                        "layer '{}' rect ({:.1},{:.1} {:.1}x{:.1}) extends outside canvas ({:.0}x{:.0})",
                        layer.id, rect_x, rect_y, w, h, scene_w, scene_h
                    ),
                    rect: [rect_x, rect_y, w, h],
                });
            }

            match &layer.kind {
                EvaluatedLayerKind::Layout(c) => {
                    if let Some(tree) = active_tree {
                        let child_clipped = clipped_self || c.clip_content;
                        for (ch, ch_solved) in c.children.iter().zip(&tree.children) {
                            let (cx, cy, cw, ch_h) = walk_inspect(
                                ch,
                                (abs_x, abs_y),
                                child_clipped,
                                Some((ch_solved.rect, ch_solved.subtree.as_ref())),
                                scene_w,
                                scene_h,
                                state,
                                assets,
                                nodes,
                                warnings,
                            );
                            let rel_x = cx - abs_x;
                            let rel_y = cy - abs_y;
                            if cw > 0.0
                                && ch_h > 0.0
                                && (rel_x < -1.0
                                    || rel_y < -1.0
                                    || rel_x + cw > w + 1.0
                                    || rel_y + ch_h > h + 1.0)
                            {
                                warnings.push(LayoutWarning {
                                    layer_id: ch.id.clone(),
                                    code: "CONTENT_OVERFLOW".into(),
                                    message: format!(
                                        "child '{}' ({:.1}..{:.1}, {:.1}..{:.1}) overflows layout container '{}' ({:.1}x{:.1})",
                                        ch.id,
                                        rel_x,
                                        rel_x + cw,
                                        rel_y,
                                        rel_y + ch_h,
                                        layer.id,
                                        w,
                                        h
                                    ),
                                    rect: [cx, cy, cw, ch_h],
                                });
                            }
                        }
                    }
                }
                EvaluatedLayerKind::Group { children, .. } => {
                    for ch in children {
                        walk_inspect(
                            ch,
                            (abs_x, abs_y),
                            clipped_self,
                            None,
                            scene_w,
                            scene_h,
                            state,
                            assets,
                            nodes,
                            warnings,
                        );
                    }
                }
                _ => {}
            }

            (rect_x, rect_y, w, h)
        }

        for layer in &eval.layers {
            walk_inspect(
                layer,
                (0.0, 0.0),
                false,
                None,
                scene_w,
                scene_h,
                &mut state,
                assets,
                &mut nodes,
                &mut warnings,
            );
        }

        reports.push(FrameLayoutReport {
            frame,
            nodes,
            warnings,
        });
    }

    LayoutInspectResult { frames: reports }
}
