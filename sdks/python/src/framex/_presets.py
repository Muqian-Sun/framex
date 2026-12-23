"""High-level Agent preset components built directly on native framex IR primitives:

- Captions (karaoke / highlight pill / typewriter / plain)
- Syntax-highlighted CodeBlock (`syntect` + `two-face` runs, window chrome, focus lines, reveal)
- Data Charts (`bar`, `horizontal_bar`, `line`, `area`, `donut`, `pie`) using:
    * Paul Heckbert "Nice Numbers for Graph Labels" (Graphics Gems, 1990)
    * Fritsch-Carlson Monotone Cubic Hermite Spline (SIAM J. Numer. Anal. 17(2), 1980)
- Audio Visualizer (`bars`, `mirror_bars`, `waveform`, `circular`) driven by `analyze_audio()`
"""

from __future__ import annotations

import math
from typing import Any, Sequence

DEFAULT_CHART_PALETTE = [
    "#38BDF8",
    "#A855F7",
    "#22C55E",
    "#F59E0B",
    "#EC4899",
    "#14B8A6",
    "#6366F1",
    "#EF4444",
]


def _heckbert_nice_num(rng: float, round_val: bool) -> float:
    safe = max(abs(rng), 1e-12)
    exp = math.floor(math.log10(safe))
    f = safe / (10.0**exp)
    if round_val:
        if f < 1.5:
            nf = 1.0
        elif f < 3.0:
            nf = 2.0
        elif f < 7.0:
            nf = 5.0
        else:
            nf = 10.0
    else:
        if f <= 1.0:
            nf = 1.0
        elif f <= 2.0:
            nf = 2.0
        elif f <= 5.0:
            nf = 5.0
        else:
            nf = 10.0
    return nf * (10.0**exp)


def heckbert_nice_ticks(min_val: float, max_val: float, max_ticks: int = 5) -> dict[str, Any]:
    """Paul Heckbert, 'Nice Numbers for Graph Labels', Graphics Gems (1990)."""
    lo = float(min_val) if math.isfinite(min_val) else 0.0
    hi = float(max_val) if math.isfinite(max_val) else 1.0
    if hi < lo:
        lo, hi = hi, lo
    if abs(hi - lo) < 1e-9:
        lo = min(0.0, lo)
        hi = lo + 1.0 if hi == lo else hi
    count = max(2, int(round(max_ticks)))
    rng = _heckbert_nice_num(hi - lo, False)
    step = _heckbert_nice_num(rng / (count - 1), True)
    nice_min = math.floor(lo / step) * step
    nice_max = math.ceil(hi / step) * step
    ticks: list[float] = []
    eps = step * 1e-6
    v = nice_min
    while v <= nice_max + eps and len(ticks) <= 32:
        clean = 0.0 if abs(v) < eps else float(f"{v:.10g}")
        ticks.append(clean)
        v += step
    return {"min": nice_min, "max": nice_max, "step": step, "ticks": ticks}


def monotone_cubic_svg_path(points: Sequence[tuple[float, float]]) -> str:
    """Fritsch & Carlson (1980) Monotone Piecewise Cubic Hermite Spline as an SVG path."""
    n = len(points)
    if n == 0:
        return ""
    if n == 1:
        return f"M {points[0][0]:.2f} {points[0][1]:.2f}"
    if n == 2:
        return f"M {points[0][0]:.2f} {points[0][1]:.2f} L {points[1][0]:.2f} {points[1][1]:.2f}"

    dx = [points[i + 1][0] - points[i][0] for i in range(n - 1)]
    dy = [points[i + 1][1] - points[i][1] for i in range(n - 1)]
    d = [dy[i] / dx[i] if abs(dx[i]) > 1e-9 else 0.0 for i in range(n - 1)]

    m = [0.0] * n
    m[0] = d[0]
    m[-1] = d[-1]
    for i in range(1, n - 1):
        m[i] = 0.0 if d[i - 1] * d[i] <= 0.0 else 0.5 * (d[i - 1] + d[i])

    for i in range(n - 1):
        dk = d[i]
        if abs(dk) < 1e-9:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            alpha = m[i] / dk
            beta = m[i + 1] / dk
            mag2 = alpha * alpha + beta * beta
            if mag2 > 9.0:
                tau = 3.0 / math.sqrt(mag2)
                m[i] = tau * alpha * dk
                m[i + 1] = tau * beta * dk

    cmds = [f"M {points[0][0]:.2f} {points[0][1]:.2f}"]
    for i in range(n - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        h = dx[i] / 3.0
        cp1x = x0 + h
        cp1y = y0 + m[i] * h
        cp2x = x1 - h
        cp2y = y1 - m[i + 1] * h
        cmds.append(f"C {cp1x:.2f} {cp1y:.2f} {cp2x:.2f} {cp2y:.2f} {x1:.2f} {y1:.2f}")
    return " ".join(cmds)


def _rgba_to_css(c: dict[str, int], opacity_mul: float = 1.0) -> str:
    a = max(0.0, min(1.0, (c.get("a", 255) / 255.0) * opacity_mul))
    return f"rgba({c.get('r', 255)},{c.get('g', 255)},{c.get('b', 255)},{a:.3f})"


def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch[0])
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _fmt_tick(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if abs(v) >= 10_000:
        return f"{v / 1_000:.1f}k"
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def emit_captions_preset(seq: Any, cues_input: Any, **kwargs: Any) -> None:
    cues = cues_input["cues"] if isinstance(cues_input, dict) and "cues" in cues_input else list(cues_input)
    if not cues:
        return

    fps = float(kwargs.pop("fps", seq.fps))
    mode = str(kwargs.pop("mode", "karaoke"))
    font_family = str(kwargs.pop("font_family", "sans-serif"))
    font_size = float(kwargs.pop("font_size", 44.0))
    font_weight = int(kwargs.pop("font_weight", 800))
    line_height = kwargs.pop("line_height", None)
    align = str(kwargs.pop("align", "center"))
    max_width = float(kwargs.pop("width", 900.0))
    color = kwargs.pop("color", "#E2E8F0")
    spoken_color = kwargs.pop("spoken_color", "#FFFFFF")
    active_color = kwargs.pop("active_color", "#FACC15")
    active_bg = kwargs.pop("active_bg", "#2563EB")
    box_fill = kwargs.pop("box_fill", None)
    box_padding_x = float(kwargs.pop("box_padding_x", 20.0))
    box_padding_y = float(kwargs.pop("box_padding_y", 12.0))
    box_radius = float(kwargs.pop("box_radius", 14.0))
    stroke = kwargs.pop("stroke", None)
    text_shadow = kwargs.pop("text_shadow", None)
    base_id = kwargs.pop("id", None)
    seq_dur = int(seq.duration_frames)

    def _word_gap(words: list[dict[str, Any]], idx: int) -> str:
        if idx == 0:
            return ""
        prev_t = str(words[idx - 1]["text"])
        cur_t = str(words[idx]["text"])
        return "" if (prev_t and cur_t and _is_cjk_char(prev_t[-1]) and _is_cjk_char(cur_t[0])) else " "

    for ci, cue in enumerate(cues):
        cue_start = max(0, round(float(cue["start_sec"]) * fps))
        cue_end = min(seq_dur, max(cue_start + 1, round(float(cue["end_sec"]) * fps)))
        if cue_start >= seq_dur or cue_end <= cue_start:
            continue
        words = list(cue.get("words") or [])
        if not words:
            words = [{"text": cue["text"], "start_sec": cue["start_sec"], "end_sec": cue["end_sec"]}]

        def _emit_runs(rel_start: int, rel_end: int, active_idx: int) -> None:
            dur = rel_end - rel_start
            if dur <= 0:
                return
            runs: list[dict[str, Any]] = []
            for wi, w in enumerate(words):
                if mode == "typewriter" and wi > active_idx:
                    break
                gap = _word_gap(words, wi)
                if gap:
                    runs.append(
                        {
                            "text": gap,
                            "font_family": font_family,
                            "font_size": font_size,
                            "font_weight": font_weight,
                            "color": color,
                        }
                    )
                is_active = wi == active_idx
                is_spoken = wi < active_idx
                w_bg = None
                if mode == "karaoke":
                    w_col = active_color if is_active else (spoken_color if is_spoken else color)
                elif mode == "highlight":
                    w_col = "#FFFFFF" if is_active else (spoken_color if is_spoken else color)
                    w_bg = active_bg if is_active else None
                elif mode == "typewriter":
                    w_col = active_color if is_active else spoken_color
                else:
                    w_col = spoken_color
                run_obj: dict[str, Any] = {
                    "text": w["text"],
                    "font_family": font_family,
                    "font_size": font_size,
                    "font_weight": font_weight,
                    "color": w_col,
                }
                if w_bg is not None:
                    run_obj["background_color"] = w_bg
                if stroke is not None:
                    run_obj["stroke"] = stroke
                runs.append(run_obj)

            layer_id = f"{base_id}_c{ci}_w{active_idx}" if base_id else None
            with seq.sub_sequence(rel_start, dur) as sub:
                if box_fill is not None:
                    ai = "center" if align == "center" else ("flex_end" if align == "right" else "flex_start")
                    with sub.flex(
                        id=layer_id,
                        width=max_width,
                        direction="column",
                        align_items=ai,
                        padding=(box_padding_y, box_padding_x),
                        fill=box_fill,
                        radius=box_radius,
                        **kwargs,
                    ) as f:
                        f.text(
                            runs=runs,
                            max_width=max_width - box_padding_x * 2.0,
                            line_height=line_height,
                            font_family=font_family,
                            font_size=font_size,
                            font_weight=font_weight,
                            align=align,
                            text_shadow=text_shadow,
                        )
                else:
                    sub.text(
                        id=layer_id,
                        runs=runs,
                        max_width=max_width,
                        line_height=line_height,
                        font_family=font_family,
                        font_size=font_size,
                        font_weight=font_weight,
                        align=align,
                        text_shadow=text_shadow,
                        **kwargs,
                    )

        if mode == "plain" or len(words) == 1:
            _emit_runs(cue_start, cue_end, 0)
            continue

        for wi, w in enumerate(words):
            w_start = cue_start if wi == 0 else max(cue_start, min(cue_end, round(float(w["start_sec"]) * fps)))
            w_end = (
                max(w_start, min(cue_end, round(float(words[wi + 1]["start_sec"]) * fps)))
                if wi + 1 < len(words)
                else cue_end
            )
            if w_end > w_start:
                _emit_runs(w_start, w_end, wi)


def emit_code_block_preset(seq: Any, highlighted: dict[str, Any], *, anim: Any, easing: Any, **kwargs: Any) -> None:
    width = float(kwargs.pop("width"))
    font_size = float(kwargs.pop("font_size", 18.0))
    line_height_mul = float(kwargs.pop("line_height", 1.5))
    line_step = font_size * line_height_mul
    padding = float(kwargs.pop("padding", 20.0))
    show_chrome = bool(kwargs.pop("show_window_chrome", True))
    chrome_h = 38.0 if show_chrome else 0.0
    show_line_numbers = bool(kwargs.pop("show_line_numbers", True))
    font_family = str(kwargs.pop("font_family", "monospace"))
    radius = float(kwargs.pop("radius", 14.0))
    title = kwargs.pop("title", None)
    lines = highlighted["lines"]
    auto_h = chrome_h + padding * 2.0 + max(1, len(lines)) * line_step
    height = float(kwargs.pop("height", math.ceil(auto_h)))
    bg = kwargs.pop("background", _rgba_to_css(highlighted["background"]))
    border_color = kwargs.pop("border_color", "rgba(255,255,255,0.12)")
    focus_set = set(kwargs.pop("highlight_lines", None) or [])
    has_focus = len(focus_set) > 0
    highlight_fill = kwargs.pop("highlight_fill", "rgba(56,189,248,0.14)")
    highlight_accent = kwargs.pop("highlight_accent", "#38BDF8")
    dim_opacity = float(kwargs.pop("dim_opacity", 0.36))
    reveal_mode = str(kwargs.pop("reveal_mode", "none"))
    reveal_dur = max(1, int(kwargs.pop("reveal_duration_frames", min(seq.duration_frames, max(12, len(lines) * 4)))))
    card_shadow = kwargs.pop("shadow", {"offset_x": 0, "offset_y": 16, "blur": 32, "color": "rgba(0,0,0,0.45)"})

    gutter_w = max(32.0, len(str(len(lines))) * font_size * 0.72 + 16.0) if show_line_numbers else 0.0
    code_x = padding + gutter_w
    code_max_w = max(40.0, width - code_x - padding)

    with seq.group(**kwargs) as g:
        g.rect(
            width=width,
            height=height,
            radius=radius,
            fill=bg,
            stroke={"color": border_color, "width": 1.5},
            shadow=card_shadow,
        )
        if show_chrome:
            g.rect(width=width, height=chrome_h, radius=(radius, radius, 0, 0), fill="rgba(255,255,255,0.04)")
            g.circle(x=18, y=chrome_h * 0.5, radius=5.5, fill="#FF5F56")
            g.circle(x=36, y=chrome_h * 0.5, radius=5.5, fill="#FFBD2E")
            g.circle(x=54, y=chrome_h * 0.5, radius=5.5, fill="#27C93F")
            g.text(
                x=74,
                y=chrome_h * 0.5 - 8,
                text=str(title if title is not None else highlighted.get("language", "Code")),
                max_width=max(60.0, width - 90.0),
                font_family="sans-serif",
                font_size=13,
                font_weight=600,
                color="rgba(226,232,240,0.72)",
            )

        n_lines = max(1, len(lines))
        for i, line in enumerate(lines):
            ly = chrome_h + padding + i * line_step
            is_focused = (not has_focus) or (line["line_number"] in focus_set)
            base_alpha = 1.0 if is_focused else dim_opacity

            line_opacity: Any = base_alpha
            line_clip: dict[str, Any] | None = None
            if reveal_mode == "lines":
                if seq.duration_frames > 1:
                    f0 = min(seq.duration_frames - 2, round((i / n_lines) * reveal_dur))
                    f1 = max(f0 + 1, min(seq.duration_frames - 1, f0 + 5))
                    line_opacity = anim.interpolate([f0, f1], [0.0, base_alpha], easing=easing.cubic_out)
            elif reveal_mode == "typewriter":
                if seq.duration_frames > 1:
                    f0 = min(seq.duration_frames - 2, round((i / n_lines) * reveal_dur))
                    f1 = max(f0 + 1, min(seq.duration_frames - 1, round(((i + 1) / n_lines) * reveal_dur)))
                    line_clip = {
                        "kind": "rect",
                        "x": 0.0,
                        "y": -4.0,
                        "width": anim.interpolate([f0, f1], [0.0, code_max_w + 8.0], easing=easing.linear),
                        "height": line_step + 8.0,
                    }

            if has_focus and line["line_number"] in focus_set:
                g.rect(x=0, y=ly - 2, width=width, height=line_step, fill=highlight_fill)
                g.rect(x=0, y=ly - 2, width=4, height=line_step, fill=highlight_accent)

            if show_line_numbers:
                g.text(
                    x=padding,
                    y=ly,
                    text=str(line["line_number"]),
                    max_width=gutter_w - 10.0,
                    font_family=font_family,
                    font_size=font_size,
                    color="rgba(148,163,184,0.55)",
                    align="right",
                    opacity=line_opacity,
                )

            tokens = line["tokens"]
            if tokens:
                runs = [
                    {
                        "text": tok["text"],
                        "font_family": font_family,
                        "font_size": font_size,
                        "font_weight": 700 if tok.get("bold") else 400,
                        "italic": bool(tok.get("italic", False)),
                        "decoration": "underline" if tok.get("underline") else "none",
                        "color": _rgba_to_css(tok["color"]),
                    }
                    for tok in tokens
                ]
            else:
                runs = [
                    {
                        "text": " ",
                        "font_family": font_family,
                        "font_size": font_size,
                        "color": _rgba_to_css(highlighted["foreground"]),
                    }
                ]

            g.text(
                x=code_x,
                y=ly,
                runs=runs,
                max_width=code_max_w,
                font_family=font_family,
                font_size=font_size,
                opacity=line_opacity,
                clip=line_clip,
            )


def emit_chart_preset(seq: Any, *, chart_type: str, width: float, height: float, anim: Any, easing: Any, **kwargs: Any) -> None:
    padding = float(kwargs.pop("padding", 28.0))
    title = kwargs.pop("title", None)
    title_h = 34.0 if title else 0.0
    palette = list(kwargs.pop("palette", None) or DEFAULT_CHART_PALETTE)
    font_family = str(kwargs.pop("font_family", "sans-serif"))
    font_size = float(kwargs.pop("font_size", 13.0))
    label_color = kwargs.pop("label_color", "#CBD5E1")
    grid_color = kwargs.pop("grid_color", "rgba(148,163,184,0.18)")
    axis_color = kwargs.pop("axis_color", "rgba(148,163,184,0.45)")
    background = kwargs.pop("background", None)
    radius = float(kwargs.pop("radius", 16.0))
    show_grid = bool(kwargs.pop("show_grid", True))
    show_values = bool(kwargs.pop("show_values", True))
    smooth = bool(kwargs.pop("smooth", True))
    inner_radius_ratio = float(kwargs.pop("inner_radius_ratio", 0.58))
    raw_data = kwargs.pop("data", None)
    raw_labels = kwargs.pop("labels", None)
    raw_series = kwargs.pop("series", None)
    default_anim = min(24, max(1, int(seq.duration_frames * 0.6)))
    anim_frames = max(1, min(max(1, seq.duration_frames - 1), int(kwargs.pop("animate_frames", default_anim))))

    if raw_data is not None:
        data = list(raw_data)
    elif raw_series:
        s0 = raw_series[0]
        data = [
            {
                "label": raw_labels[i] if raw_labels and i < len(raw_labels) else f"#{i + 1}",
                "value": float(v),
                "color": palette[i % len(palette)],
            }
            for i, v in enumerate(s0["values"])
        ]
    else:
        data = []

    series_list = (
        list(raw_series)
        if raw_series
        else [{"name": title or "Series", "values": [float(d["value"]) for d in data], "color": palette[0]}]
    )
    labels = list(raw_labels) if raw_labels is not None else [str(d["label"]) for d in data]

    with seq.group(**kwargs) as g:
        if background is not None:
            g.rect(width=width, height=height, radius=radius, fill=background)
        if title:
            g.text(
                x=padding,
                y=padding * 0.7,
                text=str(title),
                max_width=width - padding * 2.0,
                font_family=font_family,
                font_size=font_size + 5.0,
                font_weight=700,
                color="#F8FAFC",
            )

        if chart_type in ("donut", "pie"):
            total = sum(max(0.0, float(d["value"])) for d in data)
            if total <= 0.0:
                return
            plot_top = padding + title_h
            avail_h = max(60.0, height - plot_top - padding)
            legend_w = min(180.0, width * 0.34)
            avail_w = max(60.0, width - padding * 2.0 - legend_w)
            outer_r = min(avail_w, avail_h) * 0.46
            inner_r = 0.0 if chart_type == "pie" else outer_r * max(0.15, min(0.85, inner_radius_ratio))
            cx = padding + avail_w * 0.5
            cy = plot_top + avail_h * 0.5

            angle = -math.pi / 2.0
            for i, item in enumerate(data):
                frac = max(0.0, float(item["value"])) / total
                if frac <= 0.0:
                    continue
                sweep = min(math.pi * 2.0 - 1e-4, frac * math.pi * 2.0)
                a0, a1 = angle, angle + sweep
                angle = a1
                large_arc = 1 if sweep > math.pi else 0
                ox0, oy0 = cx + outer_r * math.cos(a0), cy + outer_r * math.sin(a0)
                ox1, oy1 = cx + outer_r * math.cos(a1), cy + outer_r * math.sin(a1)
                col = item.get("color") or palette[i % len(palette)]
                if inner_r > 0.5:
                    ix1, iy1 = cx + inner_r * math.cos(a1), cy + inner_r * math.sin(a1)
                    ix0, iy0 = cx + inner_r * math.cos(a0), cy + inner_r * math.sin(a0)
                    d_path = (
                        f"M {ox0:.2f} {oy0:.2f} A {outer_r:.2f} {outer_r:.2f} 0 {large_arc} 1 {ox1:.2f} {oy1:.2f} "
                        f"L {ix1:.2f} {iy1:.2f} A {inner_r:.2f} {inner_r:.2f} 0 {large_arc} 0 {ix0:.2f} {iy0:.2f} Z"
                    )
                else:
                    d_path = (
                        f"M {cx:.2f} {cy:.2f} L {ox0:.2f} {oy0:.2f} "
                        f"A {outer_r:.2f} {outer_r:.2f} 0 {large_arc} 1 {ox1:.2f} {oy1:.2f} Z"
                    )
                f0 = round((i / max(1, len(data))) * (anim_frames * 0.4))
                f1 = max(f0 + 1, anim_frames)
                g.path(
                    d=d_path,
                    fill=col,
                    anchor_x=cx,
                    anchor_y=cy,
                    scale_x=anim.interpolate([f0, f1], [0.05, 1.0], easing=easing.cubic_out),
                    scale_y=anim.interpolate([f0, f1], [0.05, 1.0], easing=easing.cubic_out),
                    opacity=anim.interpolate([f0, max(f0 + 1, min(f1, f0 + 6))], [0.0, 1.0]),
                )
                lx = padding + avail_w + 14.0
                ly = plot_top + 12.0 + i * (font_size + 14.0)
                g.rect(x=lx, y=ly + 2.0, width=12, height=12, radius=3, fill=col)
                g.text(
                    x=lx + 18.0,
                    y=ly,
                    text=f"{item['label']} ({round(frac * 100)}%)",
                    max_width=max(40.0, legend_w - 22.0),
                    font_family=font_family,
                    font_size=font_size,
                    color=label_color,
                )
            return

        if chart_type == "horizontal_bar":
            if not data:
                return
            max_val = max([max(0.0, float(d["value"])) for d in data] + [1e-6])
            scale = heckbert_nice_ticks(0.0, max_val, 4)
            left_gutter = min(130.0, width * 0.28)
            right_gutter = 56.0 if show_values else 16.0
            plot_x = padding + left_gutter
            plot_y = padding + title_h + 8.0
            plot_w = max(40.0, width - plot_x - padding - right_gutter)
            plot_h = max(40.0, height - plot_y - padding - 26.0)
            span = max(1e-6, scale["max"] - scale["min"])

            if show_grid:
                for tv in scale["ticks"]:
                    tx = plot_x + ((tv - scale["min"]) / span) * plot_w
                    g.rect(x=tx, y=plot_y, width=1, height=plot_h, fill=grid_color)
                    g.text(
                        x=tx - 22.0,
                        y=plot_y + plot_h + 6.0,
                        text=_fmt_tick(tv),
                        max_width=44,
                        font_family=font_family,
                        font_size=font_size - 1.0,
                        color=label_color,
                        align="center",
                    )

            slot_h = plot_h / len(data)
            bar_h = max(6.0, slot_h * 0.62)
            for i, item in enumerate(data):
                by = plot_y + i * slot_h + (slot_h - bar_h) * 0.5
                val = max(0.0, float(item["value"]))
                target_w = max(2.0, ((val - scale["min"]) / span) * plot_w)
                f0 = round((i / max(1, len(data))) * (anim_frames * 0.35))
                f1 = max(f0 + 1, anim_frames)
                w_anim = anim.interpolate([f0, f1], [0.0, target_w], easing=easing.cubic_out)
                g.text(
                    x=padding,
                    y=by + bar_h * 0.5 - font_size * 0.55,
                    text=str(item["label"]),
                    max_width=left_gutter - 10.0,
                    font_family=font_family,
                    font_size=font_size,
                    color=label_color,
                    align="right",
                )
                br = min(8.0, bar_h * 0.35)
                g.rect(
                    x=plot_x,
                    y=by,
                    width=w_anim,
                    height=bar_h,
                    radius=(0.0, br, br, 0.0),
                    fill=item.get("color") or palette[i % len(palette)],
                )
                if show_values:
                    g.text(
                        x=plot_x + target_w + 8.0,
                        y=by + bar_h * 0.5 - font_size * 0.55,
                        text=_fmt_tick(val),
                        max_width=right_gutter - 8.0,
                        font_family=font_family,
                        font_size=font_size - 1.0,
                        font_weight=600,
                        color="#F8FAFC",
                        opacity=anim.interpolate([max(0, f1 - 5), f1], [0.0, 1.0]),
                    )
            return

        # Cartesian vertical plot: bar / line / area
        all_vals = [float(v) for s in series_list for v in s["values"]]
        if not all_vals:
            return
        raw_min = min(0.0, min(all_vals))
        raw_max = max(max(all_vals), raw_min + 1e-6)
        y_scale = heckbert_nice_ticks(raw_min, raw_max, 5)
        y_span = max(1e-6, y_scale["max"] - y_scale["min"])

        left_gutter = 52.0
        bottom_gutter = 32.0
        plot_x = padding + left_gutter
        plot_y = padding + title_h + 10.0
        plot_w = max(40.0, width - plot_x - padding)
        plot_h = max(40.0, height - plot_y - padding - bottom_gutter)

        def _map_y(val: float) -> float:
            return plot_y + plot_h - ((val - y_scale["min"]) / y_span) * plot_h

        if show_grid:
            for tv in y_scale["ticks"]:
                ty = _map_y(tv)
                g.rect(x=plot_x, y=ty, width=plot_w, height=1, fill=grid_color)
                g.text(
                    x=padding,
                    y=ty - font_size * 0.55,
                    text=_fmt_tick(tv),
                    max_width=left_gutter - 8.0,
                    font_family=font_family,
                    font_size=font_size - 1.0,
                    color=label_color,
                    align="right",
                )

        g.rect(x=plot_x, y=plot_y, width=1.5, height=plot_h, fill=axis_color)
        g.rect(x=plot_x, y=plot_y + plot_h, width=plot_w, height=1.5, fill=axis_color)

        if chart_type == "bar":
            count = max(1, len(data))
            slot_w = plot_w / count
            bar_w = max(6.0, slot_w * 0.6)
            base_y = _map_y(max(0.0, y_scale["min"]))
            for i, item in enumerate(data):
                bx = plot_x + i * slot_w + (slot_w - bar_w) * 0.5
                val = float(item["value"])
                top_y = _map_y(val)
                bar_h = max(2.0, abs(base_y - top_y))
                f0 = round((i / count) * (anim_frames * 0.35))
                f1 = max(f0 + 1, anim_frames)
                cur_h = anim.interpolate([f0, f1], [0.0, bar_h], easing=easing.cubic_out)
                cur_y = anim.interpolate([f0, f1], [base_y, min(top_y, base_y)], easing=easing.cubic_out)
                top_r = min(8.0, bar_w * 0.35)
                g.rect(
                    x=bx,
                    y=cur_y,
                    width=bar_w,
                    height=cur_h,
                    radius=(top_r, top_r, 0.0, 0.0),
                    fill=item.get("color") or palette[i % len(palette)],
                )
                g.text(
                    x=plot_x + i * slot_w,
                    y=plot_y + plot_h + 8.0,
                    text=str(item["label"]),
                    max_width=slot_w,
                    font_family=font_family,
                    font_size=font_size - 1.0,
                    color=label_color,
                    align="center",
                )
                if show_values:
                    g.text(
                        x=plot_x + i * slot_w,
                        y=max(plot_y - 16.0, top_y - font_size - 6.0),
                        text=_fmt_tick(val),
                        max_width=slot_w,
                        font_family=font_family,
                        font_size=font_size - 1.0,
                        font_weight=600,
                        color="#F8FAFC",
                        align="center",
                        opacity=anim.interpolate([max(0, f1 - 5), f1], [0.0, 1.0]),
                    )
            return

        # Line / Area with Fritsch-Carlson Monotone Cubic Spline
        n_pts = max([len(s["values"]) for s in series_list] + [1])
        for li, lbl in enumerate(labels):
            lx = plot_x + (li / (n_pts - 1)) * plot_w if n_pts > 1 else plot_x + plot_w * 0.5
            g.text(
                x=lx - 36.0,
                y=plot_y + plot_h + 8.0,
                text=lbl,
                max_width=72,
                font_family=font_family,
                font_size=font_size - 1.0,
                color=label_color,
                align="center",
            )

        for si, s in enumerate(series_list):
            vals = [float(v) for v in s["values"]]
            if not vals:
                continue
            col = s.get("color") or palette[si % len(palette)]
            pts = [
                (
                    plot_x + (i / (len(vals) - 1)) * plot_w if len(vals) > 1 else plot_x + plot_w * 0.5,
                    _map_y(v),
                )
                for i, v in enumerate(vals)
            ]
            line_d = (
                monotone_cubic_svg_path(pts)
                if smooth
                else " ".join(f"{'M' if i == 0 else 'L'} {x:.2f} {y:.2f}" for i, (x, y) in enumerate(pts))
            )
            if chart_type == "area" and len(pts) >= 2:
                base_y = _map_y(y_scale["min"])
                area_d = f"{line_d} L {pts[-1][0]:.2f} {base_y:.2f} L {pts[0][0]:.2f} {base_y:.2f} Z"
                g.path(
                    d=area_d,
                    fill=col,
                    opacity=anim.interpolate([0, anim_frames], [0.0, 0.25], easing=easing.cubic_out),
                    clip={
                        "kind": "rect",
                        "x": plot_x,
                        "y": plot_y,
                        "width": anim.interpolate([0, anim_frames], [0.0, plot_w], easing=easing.cubic_out),
                        "height": plot_h + 2.0,
                    },
                )
            g.path(
                d=line_d,
                stroke={"color": col, "width": 3.0, "cap": "round", "join": "round"},
                trim_end=anim.interpolate([0, anim_frames], [0.0, 1.0], easing=easing.cubic_out),
            )
            for i, (px, py) in enumerate(pts):
                pf = round((i / max(1, len(pts) - 1)) * anim_frames)
                g.circle(
                    x=px,
                    y=py,
                    radius=anim.interpolate([pf, max(pf + 1, min(seq.duration_frames - 1, pf + 5))], [0.0, 4.5], easing=easing.cubic_out),
                    fill=col,
                    stroke={"color": "#0F172A", "width": 2.0},
                )


def emit_audio_visualizer_preset(
    seq: Any,
    analysis: dict[str, Any],
    *,
    width: float,
    height: float,
    anim: Any,
    **kwargs: Any,
) -> None:
    style = str(kwargs.pop("style", "bars"))
    fill = kwargs.pop("fill", "#38BDF8")
    min_h = float(kwargs.pop("min_bar_height", 4.0))
    start_off = int(kwargs.pop("start_frame_offset", 0))
    bar_count_opt = kwargs.pop("bar_count", None)
    gap = float(kwargs.pop("gap", 3.0 if style == "waveform" else 4.0))
    radius_opt = kwargs.pop("radius", None)
    inner_r_opt = kwargs.pop("inner_radius", None)

    bands = analysis.get("bands") or []
    rms = analysis.get("rms") or []
    dur = int(seq.duration_frames)
    src_frames = len(bands)
    if src_frames == 0 or dur <= 0:
        return

    def _sample_band(frame_idx: int, band_idx: int, bar_count: int) -> float:
        f = max(0, min(src_frames - 1, start_off + frame_idx))
        row = bands[f]
        if not row:
            return 0.0
        idx = max(0, min(len(row) - 1, int((band_idx / max(1, bar_count)) * len(row))))
        return max(0.0, min(1.0, float(row[idx])))

    with seq.group(**kwargs) as g:
        if style == "waveform":
            count = max(4, int(bar_count_opt if bar_count_opt is not None else 48))
            bar_w = max(2.0, (width - gap * (count - 1)) / count)
            cy = height * 0.5
            r = float(radius_opt) if radius_opt is not None else bar_w * 0.5
            for b in range(count):
                heights: list[float] = []
                ys: list[float] = []
                for f in range(dur):
                    idx = max(0, min(len(rms) - 1, start_off + f - count // 2 + b)) if rms else 0
                    amp = max(0.0, min(1.0, float(rms[idx]))) if rms else 0.0
                    h = min_h + amp * max(1.0, height - min_h)
                    heights.append(h)
                    ys.append(cy - h * 0.5)
                g.rect(x=b * (bar_w + gap), y=anim.samples(ys), width=bar_w, height=anim.samples(heights), radius=r, fill=fill)
            return

        bar_count = max(2, int(bar_count_opt if bar_count_opt is not None else analysis.get("num_bands", 32)))
        if style == "circular":
            cx, cy = width * 0.5, height * 0.5
            inner_r = float(inner_r_opt) if inner_r_opt is not None else min(width, height) * 0.25
            max_len = max(8.0, min(width, height) * 0.5 - inner_r - 4.0)
            bar_w = max(2.0, ((2.0 * math.pi * inner_r) / bar_count) * 0.58)
            r = float(radius_opt) if radius_opt is not None else bar_w * 0.5
            for b in range(bar_count):
                deg = (b / bar_count) * 360.0
                lens = [min_h + _sample_band(f, b, bar_count) * max_len for f in range(dur)]
                ys = [cy - inner_r - ln for ln in lens]
                g.rect(
                    x=cx - bar_w * 0.5,
                    y=anim.samples(ys),
                    width=bar_w,
                    height=anim.samples(lens),
                    anchor_x=bar_w * 0.5,
                    anchor_y=anim.samples([inner_r + ln for ln in lens]),
                    rotation=deg,
                    radius=r,
                    fill=fill,
                )
            return

        bar_w = max(2.0, (width - gap * (bar_count - 1)) / bar_count)
        r = float(radius_opt) if radius_opt is not None else min(bar_w * 0.5, 6.0)
        for b in range(bar_count):
            heights = [min_h + _sample_band(f, b, bar_count) * max(1.0, height - min_h) for f in range(dur)]
            ys = [(height - h) * 0.5 if style == "mirror_bars" else height - h for h in heights]
            g.rect(
                x=b * (bar_w + gap),
                y=anim.samples(ys),
                width=bar_w,
                height=anim.samples(heights),
                radius=r if style == "mirror_bars" else (r, r, 0.0, 0.0),
                fill=fill,
            )
