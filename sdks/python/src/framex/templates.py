"""Production-ready Python scene templates mirroring `@framex/sdk`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._runtime import FramexSession
from .composition import (
    ColorInput,
    Composition,
    Easing,
    analyze_audio,
    anim,
    highlight_code,
    parse_captions,
)
from .types import TemplateSummary


def list_templates() -> list[TemplateSummary]:
    return [
        {
            "name": "explainer_slide",
            "description": "Clean dark editorial slide with kicker, bold headline, subtitle, and staggered bullet cards.",
            "default_width": 1920,
            "default_height": 1080,
            "default_fps": 30,
            "default_duration_frames": 150,
            "is_async": False,
        },
        {
            "name": "code_walkthrough",
            "description": "Syntax-highlighted window card with line focus, typing/line reveal animation, and slide header.",
            "default_width": 1920,
            "default_height": 1080,
            "default_fps": 30,
            "default_duration_frames": 180,
            "is_async": False,
        },
        {
            "name": "metrics_dashboard",
            "description": "Executive KPI strip above an animated bar/line/area/donut chart powered by Heckbert ticks.",
            "default_width": 1920,
            "default_height": 1080,
            "default_fps": 30,
            "default_duration_frames": 150,
            "is_async": False,
        },
        {
            "name": "vertical_karaoke",
            "description": "9:16 short-form video with word-level karaoke captions and optional audio-reactive spectrum.",
            "default_width": 1080,
            "default_height": 1920,
            "default_fps": 30,
            "default_duration_frames": 150,
            "is_async": False,
        },
        {
            "name": "lower_third_overlay",
            "description": "Broadcast-ready transparent lower-third nameplate overlay with smooth enter and slide exit.",
            "default_width": 1920,
            "default_height": 1080,
            "default_fps": 30,
            "default_duration_frames": 120,
            "is_async": False,
        },
    ]


def explainer_slide(
    *,
    title: str,
    subtitle: str | None = None,
    kicker: str | None = None,
    bullets: Sequence[str] = (),
    footer: str | None = None,
    id: str = "ExplainerSlide",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    duration_frames: int = 150,
    background: ColorInput = "#0B1020",
    card_color: ColorInput = "#111827",
    accent_color: ColorInput = "#38BDF8",
    text_color: ColorInput = "#F8FAFC",
    muted_color: ColorInput = "#94A3B8",
    font_family: str = "sans-serif",
    session: FramexSession | None = None,
) -> Composition:
    comp = Composition(id, width, height, fps, duration_frames, background=background, session=session)
    pad_x = round(width * 0.06)
    content_w = width - pad_x * 2
    enter_f = min(20, max(8, int(duration_frames * 0.2)))

    with comp.sequence(0, duration_frames) as s:
        s.rect(
            x=0,
            y=0,
            width=width,
            height=height,
            fill={"linear": {"x0": 0, "y0": 0, "x1": width, "y1": height, "stops": [[0, background], [1, "#0F172A"]]}},
        )
        with s.flex(
            x=0,
            y=0,
            width=width,
            height=height,
            padding=(64, pad_x, 72, pad_x),
            gap=24,
            direction="column",
            justify_content="space_between",
        ) as root:
            with root.flex(width=content_w, direction="column", gap=18) as header:
                if kicker:
                    with header.flex(direction="row", align_items="center", gap=12) as krow:
                        krow.rect(width=32, height=4, radius=2, fill=accent_color)
                        krow.text(
                            text=kicker,
                            font_family=font_family,
                            font_size=max(18, round(height * 0.02)),
                            font_weight=700,
                            color=accent_color,
                            opacity=anim.interpolate([0, 10], [0, 1], easing=Easing.cubic_out),
                        )

                header.text(
                    text=title,
                    max_width=content_w,
                    font_family=font_family,
                    font_size=max(36, round(height * 0.058)),
                    font_weight=700,
                    color=text_color,
                    opacity=anim.interpolate([0, enter_f], [0, 1], easing=Easing.cubic_out),
                    y=anim.interpolate([0, enter_f], [20, 0], easing=Easing.cubic_out),
                )

                if subtitle:
                    header.text(
                        text=subtitle,
                        max_width=content_w,
                        font_family=font_family,
                        font_size=max(20, round(height * 0.026)),
                        color=muted_color,
                        opacity=anim.interpolate([4, min(duration_frames - 1, enter_f + 6)], [0, 1], easing=Easing.cubic_out),
                    )

            if bullets:
                with root.flex(width=content_w, direction="column", gap=16) as lst:
                    for idx, line in enumerate(bullets):
                        delay = min(max(0, duration_frames - 16), 8 + idx * 6)
                        end = min(duration_frames - 1, delay + 14)
                        with lst.flex(
                            width=content_w,
                            padding=(20, 26),
                            gap=18,
                            direction="row",
                            align_items="center",
                            radius=16,
                            fill=card_color,
                            stroke={"color": "rgba(148, 163, 184, 0.22)", "width": 1.5},
                            opacity=anim.interpolate([delay, end], [0, 1], easing=Easing.cubic_out),
                            y=anim.interpolate([delay, end], [18, 0], easing=Easing.cubic_out),
                        ) as row:
                            row.rect(width=10, height=28, radius=5, fill=accent_color)
                            row.text(
                                text=line,
                                max_width=content_w - 96,
                                font_family=font_family,
                                font_size=max(20, round(height * 0.026)),
                                color=text_color,
                            )

            if footer:
                root.text(
                    text=footer,
                    max_width=content_w,
                    font_family=font_family,
                    font_size=max(16, round(height * 0.018)),
                    color=muted_color,
                )

        s.rect(
            x=0,
            y=height - 6,
            width=anim.interpolate([0, max(1, duration_frames - 1)], [0, width]),
            height=6,
            fill=accent_color,
        )
    return comp


def code_walkthrough(
    *,
    code: str,
    language: str = "py",
    theme: str = "OneHalfDark",
    title: str | None = None,
    subtitle: str | None = None,
    highlight_lines: Sequence[int] | None = None,
    reveal_mode: str = "lines",
    id: str = "CodeWalkthrough",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    duration_frames: int = 180,
    background: ColorInput = "#090D16",
    accent_color: ColorInput = "#A855F7",
    text_color: ColorInput = "#F8FAFC",
    muted_color: ColorInput = "#94A3B8",
    font_family: str = "sans-serif",
    code_font_family: str = "monospace",
    code_font_size: float | None = None,
    session: FramexSession | None = None,
) -> Composition:
    highlighted = highlight_code(code, language=language, theme=theme, session=session)
    comp = Composition(id, width, height, fps, duration_frames, background=background, session=session)
    pad_x = round(width * 0.055)
    top_header = 156 if (title or subtitle) else 72
    code_w = width - pad_x * 2
    code_h = max(240, height - top_header - 64)

    with comp.sequence(0, duration_frames) as s:
        if title:
            s.text(
                x=pad_x,
                y=44,
                text=title,
                max_width=code_w,
                font_family=font_family,
                font_size=max(30, round(height * 0.044)),
                font_weight=700,
                color=text_color,
                opacity=anim.interpolate([0, 14], [0, 1], easing=Easing.cubic_out),
            )
        if subtitle:
            s.text(
                x=pad_x,
                y=102,
                text=subtitle,
                max_width=code_w,
                font_family=font_family,
                font_size=max(18, round(height * 0.022)),
                color=muted_color,
                opacity=anim.interpolate([4, 18], [0, 1], easing=Easing.cubic_out),
            )

        s.code_block(
            highlighted,
            x=pad_x,
            y=top_header,
            width=code_w,
            height=code_h,
            title=title or f"snippet.{language}",
            show_window_chrome=True,
            show_line_numbers=True,
            highlight_lines=list(highlight_lines) if highlight_lines is not None else None,
            highlight_accent=accent_color,
            reveal_mode=reveal_mode,
            reveal_duration_frames=min(duration_frames, max(20, int(duration_frames * 0.55))),
            font_family=code_font_family,
            font_size=code_font_size if code_font_size is not None else max(16, round(height * 0.02)),
            radius=16,
            opacity=anim.interpolate([0, 12], [0, 1], easing=Easing.cubic_out),
        )
    return comp


def metrics_dashboard(
    *,
    title: str,
    subtitle: str | None = None,
    kpis: Sequence[Mapping[str, Any]] = (),
    chart: Mapping[str, Any],
    id: str = "MetricsDashboard",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    duration_frames: int = 150,
    background: ColorInput = "#090D16",
    card_color: ColorInput = "#111827",
    accent_color: ColorInput = "#38BDF8",
    text_color: ColorInput = "#F8FAFC",
    muted_color: ColorInput = "#94A3B8",
    font_family: str = "sans-serif",
    session: FramexSession | None = None,
) -> Composition:
    comp = Composition(id, width, height, fps, duration_frames, background=background, session=session)
    pad_x = round(width * 0.045)
    content_w = width - pad_x * 2
    kpi_gap = 20
    has_kpis = len(kpis) > 0
    header_bottom = 138 if subtitle else 104
    kpi_h = 148 if has_kpis else 0
    chart_y = header_bottom + (kpi_h + 28 if has_kpis else 20)
    chart_h = max(260, height - chart_y - 48)

    with comp.sequence(0, duration_frames) as s:
        s.text(
            x=pad_x,
            y=36,
            text=title,
            max_width=content_w,
            font_family=font_family,
            font_size=max(30, round(height * 0.042)),
            font_weight=700,
            color=text_color,
            opacity=anim.interpolate([0, 12], [0, 1], easing=Easing.cubic_out),
        )
        if subtitle:
            s.text(
                x=pad_x,
                y=92,
                text=subtitle,
                max_width=content_w,
                font_family=font_family,
                font_size=max(18, round(height * 0.02)),
                color=muted_color,
            )

        if has_kpis:
            kpi_w = (content_w - kpi_gap * (len(kpis) - 1)) / len(kpis)
            with s.flex(
                x=pad_x,
                y=header_bottom,
                width=content_w,
                height=kpi_h,
                direction="row",
                gap=kpi_gap,
            ) as row:
                for idx, kpi in enumerate(kpis):
                    d0 = min(max(0, duration_frames - 12), idx * 5)
                    with row.flex(
                        width=kpi_w,
                        height=kpi_h,
                        padding=(20, 24),
                        gap=8,
                        direction="column",
                        justify_content="space_between",
                        radius=16,
                        fill=card_color,
                        stroke={"color": "rgba(148, 163, 184, 0.2)", "width": 1.5},
                        opacity=anim.interpolate([d0, min(duration_frames - 1, d0 + 12)], [0, 1], easing=Easing.cubic_out),
                    ) as card:
                        card.text(
                            text=str(kpi["label"]),
                            max_width=kpi_w - 48,
                            font_family=font_family,
                            font_size=18,
                            color=muted_color,
                        )
                        card.text(
                            text=str(kpi["value"]),
                            max_width=kpi_w - 48,
                            font_family=font_family,
                            font_size=40,
                            font_weight=700,
                            color=text_color,
                        )
                        if kpi.get("delta"):
                            card.text(
                                text=str(kpi["delta"]),
                                max_width=kpi_w - 48,
                                font_family=font_family,
                                font_size=18,
                                font_weight=600,
                                color=kpi.get("delta_color", accent_color),
                            )

        s.chart(
            type=str(chart.get("type", "bar")),
            x=pad_x,
            y=chart_y,
            width=content_w,
            height=chart_h,
            title=chart.get("title"),
            data=chart.get("data"),
            labels=chart.get("labels"),
            series=chart.get("series"),
            palette=chart.get("palette"),
            background=card_color,
            radius=18,
            font_family=font_family,
            show_values=bool(chart.get("show_values", True)),
            show_grid=bool(chart.get("show_grid", True)),
            animate_frames=min(45, max(12, int(duration_frames * 0.35))),
        )
    return comp


def vertical_karaoke(
    *,
    title: str | None = None,
    cues: Any = None,
    captions_text: str | None = None,
    captions_path: str | Path | None = None,
    captions_format: str = "auto",
    mode: str = "karaoke",
    audio_path: str | Path | None = None,
    include_visualizer: bool = True,
    id: str = "VerticalKaraoke",
    width: int = 1080,
    height: int = 1920,
    fps: float = 30.0,
    duration_frames: int | None = None,
    background: ColorInput = "#0A0A14",
    accent_color: ColorInput = "#22C55E",
    text_color: ColorInput = "#F8FAFC",
    spoken_color: ColorInput = "#38BDF8",
    font_family: str = "sans-serif",
    font_size: float | None = None,
    session: FramexSession | None = None,
) -> Composition:
    resolved_cues = cues
    if resolved_cues is None and (captions_text is not None or captions_path is not None):
        resolved_cues = parse_captions(
            content=captions_text,
            path=captions_path,
            format=captions_format,
            session=session,
        )
    if resolved_cues is None:
        resolved_cues = []

    inferred_sec = 0.0
    if isinstance(resolved_cues, Mapping) and "duration_sec" in resolved_cues:
        inferred_sec = float(resolved_cues["duration_sec"])
    elif isinstance(resolved_cues, Sequence):
        for c in resolved_cues:
            inferred_sec = max(inferred_sec, float(c["end_sec"]))

    audio_report = None
    if audio_path is not None and include_visualizer:
        audio_report = analyze_audio(audio_path, fps=fps, num_bands=28, session=session)
        inferred_sec = max(inferred_sec, float(audio_report["duration_sec"]))

    dur_frames = int(duration_frames) if duration_frames is not None else max(60, math.ceil(inferred_sec * fps))
    comp = Composition(id, width, height, fps, dur_frames, background=background, session=session)
    if audio_path is not None:
        comp.audio(audio_path)

    pad_x = round(width * 0.06)
    inner_w = width - pad_x * 2

    with comp.sequence(0, dur_frames) as s:
        s.rect(
            x=0,
            y=0,
            width=width,
            height=height,
            fill={"linear": {"x0": 0, "y0": 0, "x1": 0, "y1": height, "stops": [[0, background], [1, "#111827"]]}},
        )
        if title:
            with s.flex(
                x=pad_x,
                y=round(height * 0.08),
                width=inner_w,
                padding=(16, 28),
                radius=999,
                fill="rgba(15, 23, 42, 0.85)",
                stroke={"color": accent_color, "width": 2},
                justify_content="center",
                align_items="center",
            ) as pill:
                pill.text(
                    text=title,
                    max_width=inner_w - 64,
                    font_family=font_family,
                    font_size=max(24, round(width * 0.032)),
                    font_weight=700,
                    color=text_color,
                    align="center",
                )

        if audio_report is not None:
            s.audio_visualizer(
                audio_report,
                style="mirror_bars",
                x=pad_x,
                y=round(height * 0.3),
                width=inner_w,
                height=round(height * 0.2),
                bar_count=28,
                fill=accent_color,
                radius=6,
            )

        s.captions(
            resolved_cues,
            mode=mode,
            fps=fps,
            x=pad_x,
            y=round(height * 0.64),
            width=inner_w,
            font_family=font_family,
            font_size=font_size if font_size is not None else max(36, round(width * 0.052)),
            font_weight=700,
            align="center",
            color=text_color,
            spoken_color=spoken_color,
            active_color=accent_color,
        )
    return comp


def lower_third_overlay(
    *,
    name: str,
    role: str | None = None,
    badge: str | None = None,
    id: str = "LowerThirdOverlay",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    duration_frames: int = 120,
    background: ColorInput | None = None,
    panel_color: ColorInput = "rgba(15, 23, 42, 0.92)",
    accent_color: ColorInput = "#38BDF8",
    text_color: ColorInput = "#F8FAFC",
    muted_color: ColorInput = "#CBD5E1",
    font_family: str = "sans-serif",
    margin_left: int = 72,
    margin_bottom: int = 72,
    session: FramexSession | None = None,
) -> Composition:
    comp = Composition(id, width, height, fps, duration_frames, background=background, session=session)
    card_w = min(760, width - margin_left * 2)
    card_h = 124 if (role or badge) else 88
    card_y = height - margin_bottom - card_h

    in_f = min(18, max(6, int(duration_frames * 0.18)))
    out_start = max(in_f + 2, duration_frames - min(18, max(6, int(duration_frames * 0.18))))
    last_f = max(out_start + 1, duration_frames - 1)
    slide_x = anim.interpolate(
        [0, in_f, out_start, last_f],
        [margin_left - 48, margin_left, margin_left, margin_left - 48],
        easing=Easing.cubic_out,
    )
    fade = anim.interpolate([0, in_f, out_start, last_f], [0, 1, 1, 0], easing=Easing.cubic_in_out)

    with comp.sequence(0, duration_frames) as s:
        with s.flex(
            x=slide_x,
            y=card_y,
            width=card_w,
            height=card_h,
            padding=(18, 28),
            gap=18,
            direction="row",
            align_items="center",
            radius=16,
            fill=panel_color,
            stroke={"color": "rgba(148, 163, 184, 0.28)", "width": 1.5},
            opacity=fade,
        ) as row:
            row.rect(width=8, height=card_h - 36, radius=4, fill=accent_color)
            with row.flex(direction="column", gap=6) as col:
                col.text(
                    text=name,
                    max_width=card_w - 96,
                    font_family=font_family,
                    font_size=34,
                    font_weight=700,
                    color=text_color,
                )
                if role or badge:
                    subline = " · ".join(p for p in (role, badge) if p)
                    col.text(
                        text=subline,
                        max_width=card_w - 96,
                        font_family=font_family,
                        font_size=20,
                        color=muted_color,
                    )
    return comp


def build_template(template_name: str, /, **kwargs: Any) -> Composition:
    builders: dict[str, Any] = {
        "explainer_slide": explainer_slide,
        "code_walkthrough": code_walkthrough,
        "metrics_dashboard": metrics_dashboard,
        "vertical_karaoke": vertical_karaoke,
        "lower_third_overlay": lower_third_overlay,
    }
    fn = builders.get(template_name)
    if fn is None:
        raise ValueError(f"Unknown framex template: {template_name}")
    return fn(**kwargs)
