"""Ergonomic Python SDK mirroring @framex/sdk: Composition, SequenceBuilder, Easing, anim.*."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Sequence

from ._runtime import FramexSession, _invoke_engine
from .types import (
    BackendPreference,
    FitTextResult,
    GridResult,
    HostProbeReport,
    LayoutInspectResult,
    OutputInput,
    ProgressEvent,
    RenderResult,
    StillResult,
    TextMetrics,
    ValidateResult,
)

ColorInput = str | dict[str, int]
NumberOrAnim = int | float | dict[str, Any] | Callable[[int], float]
StringOrAnim = str | dict[str, Any] | Callable[[int], str]


class Easing:
    linear: dict[str, Any] = {"type": "linear"}
    quad_in: dict[str, Any] = {"type": "quad_in"}
    quad_out: dict[str, Any] = {"type": "quad_out"}
    quad_in_out: dict[str, Any] = {"type": "quad_in_out"}
    cubic_in: dict[str, Any] = {"type": "cubic_in"}
    cubic_out: dict[str, Any] = {"type": "cubic_out"}
    cubic_in_out: dict[str, Any] = {"type": "cubic_in_out"}
    expo_out: dict[str, Any] = {"type": "expo_out"}
    back_out: dict[str, Any] = {"type": "back_out"}

    @staticmethod
    def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> dict[str, Any]:
        return {"type": "cubic_bezier", "x1": x1, "y1": y1, "x2": x2, "y2": y2}


class anim:
    @staticmethod
    def constant(value: float) -> dict[str, Any]:
        return {"kind": "constant", "value": float(value)}

    @staticmethod
    def interpolate(
        input_range: Sequence[float],
        output_range: Sequence[float],
        *,
        easing: dict[str, Any] | None = None,
        extrapolate_left: str = "clamp",
        extrapolate_right: str = "clamp",
    ) -> dict[str, Any]:
        return {
            "kind": "interpolate",
            "input_range": [float(v) for v in input_range],
            "output_range": [float(v) for v in output_range],
            "easing": easing or Easing.linear,
            "extrapolate_left": extrapolate_left,
            "extrapolate_right": extrapolate_right,
        }

    @staticmethod
    def spring(
        *,
        from_: float = 0.0,
        to: float = 1.0,
        delay: float = 0.0,
        damping: float = 10.0,
        stiffness: float = 100.0,
        mass: float = 1.0,
        overshoot_clamping: bool = False,
    ) -> dict[str, Any]:
        return {
            "kind": "spring",
            "from": float(from_),
            "to": float(to),
            "delay": float(delay),
            "config": {
                "damping": float(damping),
                "stiffness": float(stiffness),
                "mass": float(mass),
                "overshoot_clamping": overshoot_clamping,
            },
        }

    @staticmethod
    def samples(values: Sequence[float]) -> dict[str, Any]:
        return {"kind": "samples", "values": [float(v) for v in values]}

    @staticmethod
    def color_keyframes(
        frames: Sequence[float],
        colors: Sequence[ColorInput],
        *,
        easing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "kind": "keyframes",
            "frames": [float(f) for f in frames],
            "colors": [parse_color(c) for c in colors],
            "easing": easing or Easing.linear,
        }

    @staticmethod
    def string_samples(values: Sequence[str]) -> dict[str, Any]:
        return {"kind": "samples", "values": [str(v) for v in values]}


_RGBA_RE = re.compile(r"^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$", re.I)


def parse_color(value: ColorInput) -> dict[str, int]:
    if isinstance(value, dict):
        return {
            "r": int(value["r"]),
            "g": int(value["g"]),
            "b": int(value["b"]),
            "a": int(value.get("a", 255)),
        }
    s = value.strip()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            return {"r": int(h[0] * 2, 16), "g": int(h[1] * 2, 16), "b": int(h[2] * 2, 16), "a": 255}
        if len(h) == 6:
            return {"r": int(h[0:2], 16), "g": int(h[2:4], 16), "b": int(h[4:6], 16), "a": 255}
        if len(h) == 8:
            return {
                "r": int(h[0:2], 16),
                "g": int(h[2:4], 16),
                "b": int(h[4:6], 16),
                "a": int(h[6:8], 16),
            }
    m = _RGBA_RE.match(s)
    if m:
        return {
            "r": round(float(m.group(1))),
            "g": round(float(m.group(2))),
            "b": round(float(m.group(3))),
            "a": round(float(m.group(4)) * 255) if m.group(4) is not None else 255,
        }
    raise ValueError(f"Unsupported color value: {value!r}")


def _to_anim_num(val: NumberOrAnim | None, fallback: float, duration: int) -> dict[str, Any]:
    if val is None:
        return anim.constant(fallback)
    if isinstance(val, (int, float)):
        return anim.constant(float(val))
    if callable(val):
        return {"kind": "samples", "values": [float(val(f)) for f in range(duration)]}
    return val


def _to_anim_color(val: ColorInput | dict[str, Any] | None, fallback: dict[str, int]) -> dict[str, Any]:
    if val is None:
        return {"kind": "solid", "color": fallback}
    if isinstance(val, dict) and "kind" in val:
        return val
    return {"kind": "solid", "color": parse_color(val)}


def _to_anim_str(val: StringOrAnim | None, duration: int) -> dict[str, Any]:
    if val is None:
        return {"kind": "static", "value": ""}
    if isinstance(val, str):
        return {"kind": "static", "value": val}
    if callable(val):
        return {"kind": "samples", "values": [str(val(f)) for f in range(duration)]}
    return val


def _to_anim_point(pt: Any, duration: int) -> dict[str, Any]:
    if isinstance(pt, dict):
        return {
            "x": _to_anim_num(pt.get("x", 0.0), 0.0, duration),
            "y": _to_anim_num(pt.get("y", 0.0), 0.0, duration),
        }
    return {
        "x": _to_anim_num(pt[0], 0.0, duration),
        "y": _to_anim_num(pt[1], 0.0, duration),
    }


def _to_anim_point3(pt: Any, fallback: tuple[float, float, float], duration: int) -> dict[str, Any]:
    if pt is None:
        return {
            "x": anim.constant(fallback[0]),
            "y": anim.constant(fallback[1]),
            "z": anim.constant(fallback[2]),
        }
    if isinstance(pt, dict):
        return {
            "x": _to_anim_num(pt.get("x", fallback[0]), fallback[0], duration),
            "y": _to_anim_num(pt.get("y", fallback[1]), fallback[1], duration),
            "z": _to_anim_num(pt.get("z", fallback[2]), fallback[2], duration),
        }
    return {
        "x": _to_anim_num(pt[0], fallback[0], duration),
        "y": _to_anim_num(pt[1], fallback[1], duration),
        "z": _to_anim_num(pt[2], fallback[2], duration),
    }


def _to_layout_length(v: Any, duration: int, *, default_auto: bool = True) -> dict[str, Any]:
    if v is None:
        return {"unit": "auto"} if default_auto else {"unit": "px", "value": anim.constant(0.0)}
    if isinstance(v, str):
        s = v.strip()
        if s == "auto":
            return {"unit": "auto"}
        if s.endswith("%"):
            return {"unit": "percent", "value": anim.constant(float(s[:-1]))}
        if s.endswith("px"):
            return {"unit": "px", "value": anim.constant(float(s[:-2]))}
        return {"unit": "px", "value": anim.constant(float(s))}
    if isinstance(v, dict) and "unit" in v:
        return v
    return {"unit": "px", "value": _to_anim_num(v, 0.0, duration)}


def _to_layout_edges(e: Any, duration: int, *, default_auto: bool = False) -> dict[str, Any]:
    fallback = {"unit": "auto"} if default_auto else {"unit": "px", "value": anim.constant(0.0)}
    if e is None:
        return {"top": fallback, "right": fallback, "bottom": fallback, "left": fallback}
    if isinstance(e, (list, tuple)):
        if len(e) == 2:
            vy = _to_layout_length(e[0], duration, default_auto=default_auto)
            vx = _to_layout_length(e[1], duration, default_auto=default_auto)
            return {"top": vy, "right": vx, "bottom": vy, "left": vx}
        return {
            "top": _to_layout_length(e[0], duration, default_auto=default_auto),
            "right": _to_layout_length(e[1], duration, default_auto=default_auto),
            "bottom": _to_layout_length(e[2], duration, default_auto=default_auto),
            "left": _to_layout_length(e[3], duration, default_auto=default_auto),
        }
    if isinstance(e, dict) and "unit" not in e and "kind" not in e:
        base = _to_layout_length(e["all"], duration, default_auto=default_auto) if "all" in e else fallback
        vx = _to_layout_length(e["x"], duration, default_auto=default_auto) if "x" in e else base
        vy = _to_layout_length(e["y"], duration, default_auto=default_auto) if "y" in e else base
        return {
            "top": _to_layout_length(e["top"], duration, default_auto=default_auto) if "top" in e else vy,
            "right": _to_layout_length(e["right"], duration, default_auto=default_auto) if "right" in e else vx,
            "bottom": _to_layout_length(e["bottom"], duration, default_auto=default_auto) if "bottom" in e else vy,
            "left": _to_layout_length(e["left"], duration, default_auto=default_auto) if "left" in e else vx,
        }
    u = _to_layout_length(e, duration, default_auto=default_auto)
    return {"top": u, "right": u, "bottom": u, "left": u}


def _parse_track_min(tok: str) -> dict[str, Any]:
    s = tok.strip()
    if s == "auto":
        return {"unit": "auto"}
    if s in ("min-content", "min_content"):
        return {"unit": "min_content"}
    if s in ("max-content", "max_content"):
        return {"unit": "max_content"}
    if s.endswith("%"):
        return {"unit": "percent", "value": float(s[:-1])}
    return {"unit": "px", "value": float(s[:-2] if s.endswith("px") else s)}


def _parse_track_max(tok: str) -> dict[str, Any]:
    s = tok.strip()
    if s == "auto":
        return {"unit": "auto"}
    if s in ("min-content", "min_content"):
        return {"unit": "min_content"}
    if s in ("max-content", "max_content"):
        return {"unit": "max_content"}
    if s.endswith("fr"):
        return {"unit": "fr", "value": float(s[:-2])}
    if s.endswith("%"):
        return {"unit": "percent", "value": float(s[:-1])}
    return {"unit": "px", "value": float(s[:-2] if s.endswith("px") else s)}


def _parse_track_list_str(raw: str) -> list[dict[str, Any]]:
    tokens: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in raw.strip():
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch.isspace() and depth == 0:
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        tokens.append("".join(cur))

    out: list[dict[str, Any]] = []
    for tok in tokens:
        s = tok.strip()
        m_rep = re.fullmatch(r"repeat\(\s*(\d+)\s*,\s*(.+)\)", s, re.IGNORECASE)
        if m_rep:
            n = int(m_rep.group(1))
            inner = _parse_track_list_str(m_rep.group(2))
            for _ in range(n):
                out.extend(inner)
            continue
        m_mm = re.fullmatch(r"minmax\(\s*([^,]+)\s*,\s*([^)]+)\s*\)", s, re.IGNORECASE)
        if m_mm:
            out.append({"unit": "min_max", "min": _parse_track_min(m_mm.group(1)), "max": _parse_track_max(m_mm.group(2))})
            continue
        if s == "auto":
            out.append({"unit": "auto"})
        elif s in ("min-content", "min_content"):
            out.append({"unit": "min_content"})
        elif s in ("max-content", "max_content"):
            out.append({"unit": "max_content"})
        elif s.endswith("fr"):
            out.append({"unit": "fr", "value": float(s[:-2])})
        elif s.endswith("%"):
            out.append({"unit": "percent", "value": float(s[:-1])})
        else:
            out.append({"unit": "px", "value": float(s[:-2] if s.endswith("px") else s)})
    return out


def _to_layout_tracks(tracks: Any) -> list[dict[str, Any]]:
    if tracks is None:
        return []
    items = [tracks] if isinstance(tracks, (int, float, str, dict)) else list(tracks)
    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, (int, float)):
            out.append({"unit": "px", "value": float(item)})
        elif isinstance(item, str):
            out.extend(_parse_track_list_str(item))
        else:
            out.append(item)
    return out


def _parse_grid_placement(tok: str) -> dict[str, Any]:
    s = tok.strip().lower()
    if not s or s == "auto":
        return {"kind": "auto"}
    m = re.fullmatch(r"span\s+(\d+)", s)
    if m:
        return {"kind": "span", "count": int(m.group(1))}
    return {"kind": "line", "index": int(s)}


def _to_grid_line(v: Any) -> dict[str, Any]:
    if v is None:
        return {"start": {"kind": "auto"}, "end": {"kind": "auto"}}
    if isinstance(v, int):
        return {"start": {"kind": "line", "index": v}, "end": {"kind": "auto"}}
    if isinstance(v, str):
        parts = v.split("/")
        if len(parts) == 2:
            return {"start": _parse_grid_placement(parts[0]), "end": _parse_grid_placement(parts[1])}
        return {"start": _parse_grid_placement(v), "end": {"kind": "auto"}}
    return v


def _to_layout_item(item: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if item is None:
        return None
    return {
        "width": _to_layout_length(item.get("width"), duration, default_auto=True),
        "height": _to_layout_length(item.get("height"), duration, default_auto=True),
        "min_width": _to_layout_length(item.get("min_width"), duration, default_auto=True),
        "max_width": _to_layout_length(item.get("max_width"), duration, default_auto=True),
        "min_height": _to_layout_length(item.get("min_height"), duration, default_auto=True),
        "max_height": _to_layout_length(item.get("max_height"), duration, default_auto=True),
        "margin": _to_layout_edges(item.get("margin"), duration, default_auto=False),
        "flex_grow": float(item.get("flex_grow", 0.0)),
        "flex_shrink": float(item.get("flex_shrink", 1.0)),
        "flex_basis": _to_layout_length(item.get("flex_basis"), duration, default_auto=True),
        "align_self": item.get("align_self"),
        "justify_self": item.get("justify_self"),
        "position": str(item.get("position", "relative")),
        "inset": _to_layout_edges(item.get("inset"), duration, default_auto=True),
        "aspect_ratio": float(item["aspect_ratio"]) if item.get("aspect_ratio") is not None else None,
        "grid_column": _to_grid_line(item.get("grid_column")),
        "grid_row": _to_grid_line(item.get("grid_row")),
    }


def _to_corner_pin(cp: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if cp is None:
        return None
    src = cp.get("src")
    norm_src = None
    if src is not None:
        norm_src = [
            {"x": float(p["x"]), "y": float(p["y"])} if isinstance(p, dict) else {"x": float(p[0]), "y": float(p[1])}
            for p in src
        ]
    dst = [_to_anim_point(p, duration) for p in cp["dst"]]
    return {"src": norm_src, "dst": dst}


def _to_shader_uniform(val: Any, duration: int) -> dict[str, Any]:
    if isinstance(val, (list, tuple)):
        if len(val) == 2:
            return {"type": "vec2", "x": _to_anim_num(val[0], 0.0, duration), "y": _to_anim_num(val[1], 0.0, duration)}
        if len(val) == 3:
            return {
                "type": "vec3",
                "x": _to_anim_num(val[0], 0.0, duration),
                "y": _to_anim_num(val[1], 0.0, duration),
                "z": _to_anim_num(val[2], 0.0, duration),
            }
        return {
            "type": "vec4",
            "x": _to_anim_num(val[0], 0.0, duration),
            "y": _to_anim_num(val[1], 0.0, duration),
            "z": _to_anim_num(val[2], 0.0, duration),
            "w": _to_anim_num(val[3], 0.0, duration),
        }
    if isinstance(val, dict):
        if "type" in val:
            return val
        if "color" in val:
            return {"type": "color", "value": _to_anim_color(val["color"], {"r": 255, "g": 255, "b": 255, "a": 255})}
        if "int" in val:
            return {"type": "int", "value": int(val["int"])}
    return {"type": "float", "value": _to_anim_num(val, 0.0, duration)}


def _to_sksl_shader(spec: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if spec is None:
        return None
    raw_uniforms = spec.get("uniforms") or {}
    uniforms = {k: _to_shader_uniform(v, duration) for k, v in raw_uniforms.items()}
    return {
        "sksl": str(spec["sksl"]),
        "child_name": str(spec.get("child_name", "image")),
        "sample_radius": float(spec.get("sample_radius", 0.0)),
        "uniforms": uniforms,
        "image_uniforms": dict(spec.get("image_uniforms") or {}),
    }


def _to_color_adjust(ca: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if ca is None:
        return None
    mat = ca.get("matrix")
    return {
        "brightness": _to_anim_num(ca.get("brightness", 0.0), 0.0, duration),
        "contrast": _to_anim_num(ca.get("contrast", 1.0), 1.0, duration),
        "saturation": _to_anim_num(ca.get("saturation", 1.0), 1.0, duration),
        "hue_rotate_deg": _to_anim_num(ca.get("hue_rotate", ca.get("hue_rotate_deg", 0.0)), 0.0, duration),
        "exposure": _to_anim_num(ca.get("exposure", 0.0), 0.0, duration),
        "matrix": [float(x) for x in mat] if mat is not None else None,
    }


def _to_outline(ol: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if ol is None:
        return None
    return {
        "width": _to_anim_num(ol["width"], 0.0, duration),
        "color": _to_anim_color(ol["color"], {"r": 255, "g": 255, "b": 255, "a": 255}),
        "blur": _to_anim_num(ol.get("blur", 0.0), 0.0, duration),
    }


def _to_clip(clip: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if clip is None:
        return None
    kind = clip["kind"]
    invert = bool(clip.get("invert", False))
    if kind == "rect":
        return {
            "kind": "rect",
            "x": _to_anim_num(clip.get("x", 0.0), 0.0, duration),
            "y": _to_anim_num(clip.get("y", 0.0), 0.0, duration),
            "width": _to_anim_num(clip["width"], 0.0, duration),
            "height": _to_anim_num(clip["height"], 0.0, duration),
            "radius": _to_anim_num(clip.get("radius", 0.0), 0.0, duration),
            "invert": invert,
        }
    if kind == "circle":
        return {
            "kind": "circle",
            "cx": _to_anim_num(clip.get("cx", 0.0), 0.0, duration),
            "cy": _to_anim_num(clip.get("cy", 0.0), 0.0, duration),
            "radius": _to_anim_num(clip["radius"], 0.0, duration),
            "invert": invert,
        }
    return {
        "kind": "svg_path",
        "d": _to_anim_str(clip["d"], duration),
        "invert": invert,
    }


def _to_source_rect(src: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if src is None:
        return None
    return {
        "x": _to_anim_num(src.get("x", 0.0), 0.0, duration),
        "y": _to_anim_num(src.get("y", 0.0), 0.0, duration),
        "width": _to_anim_num(src["width"], 0.0, duration),
        "height": _to_anim_num(src["height"], 0.0, duration),
    }


def _to_sprite_sheet(ss: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if ss is None:
        return None
    return {
        "cols": int(ss["cols"]),
        "rows": int(ss["rows"]),
        "cell_index": _to_anim_num(ss.get("cell_index", 0.0), 0.0, duration),
    }


def _to_paint_fill(fill: Any, duration: int) -> dict[str, Any] | None:
    if fill is None:
        return None
    if isinstance(fill, dict) and "linear" in fill:
        g = fill["linear"]
        return {
            "kind": "linear_gradient",
            "x0": _to_anim_num(g["x0"], 0.0, duration),
            "y0": _to_anim_num(g["y0"], 0.0, duration),
            "x1": _to_anim_num(g["x1"], 0.0, duration),
            "y1": _to_anim_num(g["y1"], 0.0, duration),
            "stops": [
                {
                    "offset": _to_anim_num(o, 0.0, duration),
                    "color": _to_anim_color(c, {"r": 255, "g": 255, "b": 255, "a": 255}),
                }
                for o, c in g["stops"]
            ],
        }
    if isinstance(fill, dict) and "radial" in fill:
        g = fill["radial"]
        return {
            "kind": "radial_gradient",
            "cx": _to_anim_num(g["cx"], 0.0, duration),
            "cy": _to_anim_num(g["cy"], 0.0, duration),
            "radius": _to_anim_num(g["radius"], 0.0, duration),
            "stops": [
                {
                    "offset": _to_anim_num(o, 0.0, duration),
                    "color": _to_anim_color(c, {"r": 255, "g": 255, "b": 255, "a": 255}),
                }
                for o, c in g["stops"]
            ],
        }
    if isinstance(fill, dict) and "sweep" in fill:
        g = fill["sweep"]
        return {
            "kind": "sweep_gradient",
            "cx": _to_anim_num(g["cx"], 0.0, duration),
            "cy": _to_anim_num(g["cy"], 0.0, duration),
            "stops": [
                {
                    "offset": _to_anim_num(o, 0.0, duration),
                    "color": _to_anim_color(c, {"r": 255, "g": 255, "b": 255, "a": 255}),
                }
                for o, c in g["stops"]
            ],
        }
    if isinstance(fill, dict) and "image" in fill:
        im = fill["image"]
        return {
            "kind": "image_pattern",
            "asset_id": str(im["asset_id"]),
            "tile_x": str(im.get("tile_x", "repeat")),
            "tile_y": str(im.get("tile_y", "repeat")),
            "scale_x": _to_anim_num(im.get("scale_x", 1.0), 1.0, duration),
            "scale_y": _to_anim_num(im.get("scale_y", 1.0), 1.0, duration),
            "offset_x": _to_anim_num(im.get("offset_x", 0.0), 0.0, duration),
            "offset_y": _to_anim_num(im.get("offset_y", 0.0), 0.0, duration),
            "rotation_deg": _to_anim_num(im.get("rotation", 0.0), 0.0, duration),
        }
    if isinstance(fill, dict) and "sksl" in fill:
        spec = _to_sksl_shader(fill["sksl"], duration)
        assert spec is not None
        return {"kind": "sksl", **spec}
    return {"kind": "solid", "color": _to_anim_color(fill, {"r": 255, "g": 255, "b": 255, "a": 255})}


def _to_stroke(stroke: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if stroke is None:
        return None
    return {
        "color": _to_anim_color(stroke["color"], {"r": 255, "g": 255, "b": 255, "a": 255}),
        "width": _to_anim_num(stroke.get("width", 1.0), 1.0, duration),
        "cap": stroke.get("cap", "round"),
        "join": stroke.get("join", "round"),
        "dash": [float(d) for d in stroke.get("dash", [])],
        "dash_offset": _to_anim_num(stroke.get("dash_offset", 0.0), 0.0, duration),
    }


def _to_shadow(shadow: dict[str, Any] | None, duration: int) -> dict[str, Any] | None:
    if shadow is None:
        return None
    return {
        "offset_x": _to_anim_num(shadow.get("offset_x", 0.0), 0.0, duration),
        "offset_y": _to_anim_num(shadow.get("offset_y", 0.0), 0.0, duration),
        "blur": _to_anim_num(shadow.get("blur", 0.0), 0.0, duration),
        "color": _to_anim_color(shadow["color"], {"r": 0, "g": 0, "b": 0, "a": 255}),
    }


def _to_motion_blur(mb: dict[str, Any] | bool | None) -> dict[str, Any] | None:
    if mb is None or mb is False:
        return None
    if mb is True:
        return {"samples": 8, "shutter_angle": 180.0, "shutter_phase": -90.0}
    return {
        "samples": int(mb.get("samples", 8)),
        "shutter_angle": float(mb.get("shutter_angle", 180.0)),
        "shutter_phase": float(mb.get("shutter_phase", -90.0)),
    }


def _to_mesh_warp_mode(mesh: dict[str, Any], duration: int) -> dict[str, Any]:
    mode = str(mesh["mode"])
    if mode == "coons_patch":
        cubics = [_to_anim_point(pt, duration) for pt in mesh["cubics"]]
        raw_colors = mesh.get("colors")
        colors = (
            [_to_anim_color(c, {"r": 255, "g": 255, "b": 255, "a": 255}) for c in raw_colors]
            if raw_colors is not None
            else None
        )
        raw_tc = mesh.get("tex_coords")
        tex_coords = (
            [
                {"x": float(p["x"]), "y": float(p["y"])} if isinstance(p, dict) else {"x": float(p[0]), "y": float(p[1])}
                for p in raw_tc
            ]
            if raw_tc is not None
            else None
        )
        return {
            "mode": "coons_patch",
            "cubics": cubics,
            "colors": colors,
            "tex_coords": tex_coords,
        }
    raw_colors = mesh.get("colors")
    colors = (
        [_to_anim_color(c, {"r": 255, "g": 255, "b": 255, "a": 255}) for c in raw_colors]
        if raw_colors is not None
        else None
    )
    return {
        "mode": "grid",
        "cols": int(mesh["cols"]),
        "rows": int(mesh["rows"]),
        "points": [_to_anim_point(pt, duration) for pt in mesh["points"]],
        "colors": colors,
    }


class SequenceBuilder:
    def __init__(self, layers: list[dict[str, Any]], from_frame: int, duration: int, next_id: Callable[[], str]) -> None:
        self._layers = layers
        self._from = from_frame
        self._duration = duration
        self._next_id = next_id

    def __enter__(self) -> SequenceBuilder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def _build_matte(self, matte: dict[str, Any] | None) -> dict[str, Any] | None:
        if matte is None:
            return None
        mode = str(matte.get("mode", "alpha"))
        if "layer" in matte:
            return {"mode": mode, "layer": matte["layer"]}
        build_fn = matte["build"]
        matte_layers: list[dict[str, Any]] = []
        build_fn(SequenceBuilder(matte_layers, self._from, self._duration, self._next_id))
        if len(matte_layers) == 1:
            layer = matte_layers[0]
        else:
            layer = self._common()
            layer["kind"] = {"type": "group", "children": matte_layers}
        return {"mode": mode, "layer": layer}

    def _common(
        self,
        *,
        id: str | None = None,
        x: NumberOrAnim = 0.0,
        y: NumberOrAnim = 0.0,
        z: NumberOrAnim = 0.0,
        scale_x: NumberOrAnim = 1.0,
        scale_y: NumberOrAnim = 1.0,
        skew_x: NumberOrAnim = 0.0,
        skew_y: NumberOrAnim = 0.0,
        rotation: NumberOrAnim = 0.0,
        rotate_x: NumberOrAnim = 0.0,
        rotate_y: NumberOrAnim = 0.0,
        perspective: NumberOrAnim = 0.0,
        anchor_x: NumberOrAnim = 0.0,
        anchor_y: NumberOrAnim = 0.0,
        anchor_z: NumberOrAnim = 0.0,
        opacity: NumberOrAnim = 1.0,
        backface_culling: bool = False,
        receive_light: bool = True,
        layout: dict[str, Any] | None = None,
        corner_pin: dict[str, Any] | None = None,
        blend_mode: str = "src_over",
        blur: NumberOrAnim | None = None,
        shadow: dict[str, Any] | None = None,
        color_adjust: dict[str, Any] | None = None,
        outline: dict[str, Any] | None = None,
        shader: dict[str, Any] | None = None,
        clip: dict[str, Any] | None = None,
        matte: dict[str, Any] | None = None,
        motion_blur: dict[str, Any] | bool | None = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        flt = None
        if any(v is not None for v in (blur, shadow, color_adjust, outline, shader)):
            flt = {
                "blur_sigma": _to_anim_num(blur, 0.0, self._duration),
                "shadow": _to_shadow(shadow, self._duration),
                "color_adjust": _to_color_adjust(color_adjust, self._duration),
                "outline": _to_outline(outline, self._duration),
                "shader": _to_sksl_shader(shader, self._duration),
            }
        return {
            "id": id or self._next_id(),
            "from": self._from,
            "duration": self._duration,
            "visible": True,
            "cache_key": cache_key,
            "transform": {
                "x": _to_anim_num(x, 0.0, self._duration),
                "y": _to_anim_num(y, 0.0, self._duration),
                "z": _to_anim_num(z, 0.0, self._duration),
                "scale_x": _to_anim_num(scale_x, 1.0, self._duration),
                "scale_y": _to_anim_num(scale_y, 1.0, self._duration),
                "skew_x_deg": _to_anim_num(skew_x, 0.0, self._duration),
                "skew_y_deg": _to_anim_num(skew_y, 0.0, self._duration),
                "rotation_deg": _to_anim_num(rotation, 0.0, self._duration),
                "rotate_x_deg": _to_anim_num(rotate_x, 0.0, self._duration),
                "rotate_y_deg": _to_anim_num(rotate_y, 0.0, self._duration),
                "perspective": _to_anim_num(perspective, 0.0, self._duration),
                "anchor_x": _to_anim_num(anchor_x, 0.0, self._duration),
                "anchor_y": _to_anim_num(anchor_y, 0.0, self._duration),
                "anchor_z": _to_anim_num(anchor_z, 0.0, self._duration),
                "opacity": _to_anim_num(opacity, 1.0, self._duration),
                "backface_culling": bool(backface_culling),
                "corner_pin": _to_corner_pin(corner_pin, self._duration),
            },
            "blend_mode": blend_mode,
            "filter": flt,
            "clip": _to_clip(clip, self._duration),
            "matte": self._build_matte(matte),
            "motion_blur": _to_motion_blur(motion_blur),
            "receive_light": bool(receive_light),
            "layout": _to_layout_item(layout, self._duration),
        }

    def rect(
        self,
        *,
        width: NumberOrAnim = 0.0,
        height: NumberOrAnim = 0.0,
        radius: NumberOrAnim = 0.0,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "rect",
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def circle(
        self,
        *,
        radius: NumberOrAnim,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "circle",
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def polygon(
        self,
        *,
        points: Sequence[Any],
        closed: bool = False,
        trim_start: NumberOrAnim = 0.0,
        trim_end: NumberOrAnim = 1.0,
        trim_offset: NumberOrAnim = 0.0,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        norm_pts = [_to_anim_point(pt, self._duration) for pt in points]
        node = self._common(**common)
        node["kind"] = {
            "type": "polygon",
            "points": norm_pts,
            "closed": bool(closed),
            "trim_start": _to_anim_num(trim_start, 0.0, self._duration),
            "trim_end": _to_anim_num(trim_end, 1.0, self._duration),
            "trim_offset": _to_anim_num(trim_offset, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def path(
        self,
        *,
        d: StringOrAnim,
        trim_start: NumberOrAnim = 0.0,
        trim_end: NumberOrAnim = 1.0,
        trim_offset: NumberOrAnim = 0.0,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "path",
            "d": _to_anim_str(d, self._duration),
            "trim_start": _to_anim_num(trim_start, 0.0, self._duration),
            "trim_end": _to_anim_num(trim_end, 1.0, self._duration),
            "trim_offset": _to_anim_num(trim_offset, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def text(
        self,
        *,
        text: StringOrAnim = "",
        runs: list[dict[str, Any]] | None = None,
        max_width: float | None = None,
        line_height: float | None = None,
        font_family: str = "sans-serif",
        font_size: float = 32.0,
        font_weight: int = 400,
        italic: bool = False,
        color: ColorInput | dict[str, Any] = "#FFFFFF",
        background_color: ColorInput | dict[str, Any] | None = None,
        decoration: str = "none",
        align: str = "left",
        letter_spacing: float = 0.0,
        stroke: dict[str, Any] | None = None,
        text_shadow: dict[str, Any] | None = None,
        max_lines: int | None = None,
        ellipsis: str | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        ir_runs = [
            {
                "text": _to_anim_str(r["text"], self._duration),
                "font_family": r["font_family"],
                "font_size": float(r["font_size"]),
                "font_weight": int(r.get("font_weight", 400)),
                "italic": bool(r.get("italic", False)),
                "color": _to_anim_color(r["color"], {"r": 255, "g": 255, "b": 255, "a": 255}),
                "background_color": (
                    _to_anim_color(r["background_color"], {"r": 0, "g": 0, "b": 0, "a": 0})
                    if r.get("background_color") is not None
                    else None
                ),
                "decoration": str(r.get("decoration", "none")),
                "letter_spacing": float(r.get("letter_spacing", 0.0)),
                "stroke": _to_stroke(r.get("stroke"), self._duration),
            }
            for r in (runs or [])
        ]
        node["kind"] = {
            "type": "text",
            "text": _to_anim_str(text, self._duration),
            "runs": ir_runs,
            "max_width": float(max_width) if max_width is not None else None,
            "line_height": float(line_height) if line_height is not None else None,
            "font_family": font_family,
            "font_size": float(font_size),
            "font_weight": int(font_weight),
            "italic": bool(italic),
            "color": _to_anim_color(color, {"r": 255, "g": 255, "b": 255, "a": 255}),
            "background_color": (
                _to_anim_color(background_color, {"r": 0, "g": 0, "b": 0, "a": 0})
                if background_color is not None
                else None
            ),
            "decoration": decoration,
            "align": align,
            "letter_spacing": float(letter_spacing),
            "stroke": _to_stroke(stroke, self._duration),
            "shadow": _to_shadow(text_shadow, self._duration),
            "max_lines": max_lines,
            "ellipsis": ellipsis,
        }
        self._layers.append(node)
        return self

    def image(
        self,
        *,
        asset_id: str,
        width: NumberOrAnim = 0.0,
        height: NumberOrAnim = 0.0,
        fit: str = "contain",
        radius: NumberOrAnim = 0.0,
        src_rect: dict[str, Any] | None = None,
        sprite_sheet: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "image",
            "asset_id": asset_id,
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "fit": fit,
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "src_rect": _to_source_rect(src_rect, self._duration),
            "sprite_sheet": _to_sprite_sheet(sprite_sheet, self._duration),
        }
        self._layers.append(node)
        return self

    def image_sequence(
        self,
        *,
        asset_id: str,
        width: NumberOrAnim = 0.0,
        height: NumberOrAnim = 0.0,
        fit: str = "contain",
        radius: NumberOrAnim = 0.0,
        fps: float | None = None,
        frame_index: NumberOrAnim | None = None,
        overflow: str = "hold",
        src_rect: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "image_sequence",
            "asset_id": asset_id,
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "fit": fit,
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "fps": float(fps) if fps is not None else None,
            "frame_index": _to_anim_num(frame_index, 0.0, self._duration) if frame_index is not None else None,
            "overflow": overflow,
            "src_rect": _to_source_rect(src_rect, self._duration),
        }
        self._layers.append(node)
        return self

    def video(
        self,
        *,
        asset_id: str,
        width: NumberOrAnim = 0.0,
        height: NumberOrAnim = 0.0,
        fit: str = "cover",
        radius: NumberOrAnim = 0.0,
        trim_start_sec: float = 0.0,
        playback_rate: float = 1.0,
        overflow: str = "hold",
        include_audio: bool = False,
        audio_volume: float = 1.0,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "video",
            "asset_id": asset_id,
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "fit": fit,
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "trim_start_sec": float(trim_start_sec),
            "playback_rate": float(playback_rate),
            "overflow": overflow,
            "include_audio": include_audio,
            "audio_volume": float(audio_volume),
        }
        self._layers.append(node)
        return self

    def mesh_warp(
        self,
        *,
        mesh: dict[str, Any],
        asset_id: str | None = None,
        src_rect: dict[str, Any] | None = None,
        fill: Any = None,
        color_blend_mode: str = "modulate",
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "mesh_warp",
            "asset_id": asset_id,
            "src_rect": _to_source_rect(src_rect, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "color_blend_mode": color_blend_mode,
            "mesh": _to_mesh_warp_mode(mesh, self._duration),
        }
        self._layers.append(node)
        return self

    def lottie(
        self,
        *,
        asset_id: str,
        width: NumberOrAnim = 0.0,
        height: NumberOrAnim = 0.0,
        fit: str = "contain",
        radius: NumberOrAnim = 0.0,
        trim_start_sec: float = 0.0,
        playback_rate: float = 1.0,
        frame: NumberOrAnim | None = None,
        overflow: str = "hold",
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "lottie",
            "asset_id": asset_id,
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "fit": fit,
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "trim_start_sec": float(trim_start_sec),
            "playback_rate": float(playback_rate),
            "frame": _to_anim_num(frame, 0.0, self._duration) if frame is not None else None,
            "overflow": overflow,
        }
        self._layers.append(node)
        return self

    def group(
        self,
        build_children: Callable[[SequenceBuilder], None] | None = None,
        *,
        preserve_3d: bool = False,
        **common: Any,
    ) -> SequenceBuilder:
        """Creates a nested Group layer. Usable either as `with s.group(x=...) as g:` or `s.group(fn, x=...)`."""
        children: list[dict[str, Any]] = []
        node = self._common(**common)
        node["kind"] = {"type": "group", "children": children, "preserve_3d": bool(preserve_3d)}
        self._layers.append(node)
        child_seq = SequenceBuilder(children, self._from, self._duration, self._next_id)
        if build_children is not None:
            build_children(child_seq)
            return self
        return child_seq

    def flex(
        self,
        build_children: Callable[[SequenceBuilder], None] | None = None,
        *,
        width: Any = None,
        height: Any = None,
        padding: Any = None,
        gap: NumberOrAnim | None = None,
        row_gap: NumberOrAnim | None = None,
        column_gap: NumberOrAnim | None = None,
        direction: str = "row",
        wrap: str = "no_wrap",
        justify_content: str = "normal",
        align_items: str = "normal",
        align_content: str = "normal",
        radius: NumberOrAnim = 0.0,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        clip_content: bool = False,
        **common: Any,
    ) -> SequenceBuilder:
        """Creates a W3C Flexbox layout container (`with s.flex(direction='column', gap=16) as f:`)."""
        children: list[dict[str, Any]] = []
        node = self._common(**common)
        rg = row_gap if row_gap is not None else (gap if gap is not None else 0.0)
        cg = column_gap if column_gap is not None else (gap if gap is not None else 0.0)
        node["kind"] = {
            "type": "layout",
            "display": "flex",
            "width": _to_layout_length(width, self._duration, default_auto=True),
            "height": _to_layout_length(height, self._duration, default_auto=True),
            "padding": _to_layout_edges(padding, self._duration, default_auto=False),
            "row_gap": _to_anim_num(rg, 0.0, self._duration),
            "column_gap": _to_anim_num(cg, 0.0, self._duration),
            "flex_direction": direction,
            "flex_wrap": wrap,
            "justify_content": justify_content,
            "align_items": align_items,
            "justify_items": "normal",
            "align_content": align_content,
            "grid_template_columns": [],
            "grid_template_rows": [],
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
            "clip_content": bool(clip_content),
            "children": children,
        }
        self._layers.append(node)
        child_seq = SequenceBuilder(children, self._from, self._duration, self._next_id)
        if build_children is not None:
            build_children(child_seq)
            return self
        return child_seq

    def grid(
        self,
        build_children: Callable[[SequenceBuilder], None] | None = None,
        *,
        width: Any = None,
        height: Any = None,
        padding: Any = None,
        gap: NumberOrAnim | None = None,
        row_gap: NumberOrAnim | None = None,
        column_gap: NumberOrAnim | None = None,
        columns: Any = None,
        rows: Any = None,
        justify_content: str = "normal",
        align_items: str = "normal",
        justify_items: str = "normal",
        align_content: str = "normal",
        radius: NumberOrAnim = 0.0,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        clip_content: bool = False,
        **common: Any,
    ) -> SequenceBuilder:
        """Creates a W3C CSS Grid layout container (`with s.grid(columns='1fr 1fr', gap=16) as g:`)."""
        children: list[dict[str, Any]] = []
        node = self._common(**common)
        rg = row_gap if row_gap is not None else (gap if gap is not None else 0.0)
        cg = column_gap if column_gap is not None else (gap if gap is not None else 0.0)
        node["kind"] = {
            "type": "layout",
            "display": "grid",
            "width": _to_layout_length(width, self._duration, default_auto=True),
            "height": _to_layout_length(height, self._duration, default_auto=True),
            "padding": _to_layout_edges(padding, self._duration, default_auto=False),
            "row_gap": _to_anim_num(rg, 0.0, self._duration),
            "column_gap": _to_anim_num(cg, 0.0, self._duration),
            "flex_direction": "row",
            "flex_wrap": "no_wrap",
            "justify_content": justify_content,
            "align_items": align_items,
            "justify_items": justify_items,
            "align_content": align_content,
            "grid_template_columns": _to_layout_tracks(columns),
            "grid_template_rows": _to_layout_tracks(rows),
            "radius": _to_anim_num(radius, 0.0, self._duration),
            "fill": _to_paint_fill(fill, self._duration),
            "stroke": _to_stroke(stroke, self._duration),
            "clip_content": bool(clip_content),
            "children": children,
        }
        self._layers.append(node)
        child_seq = SequenceBuilder(children, self._from, self._duration, self._next_id)
        if build_children is not None:
            build_children(child_seq)
            return self
        return child_seq


class Composition:
    def __init__(
        self,
        id: str,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        *,
        background: ColorInput | None = None,
        session: FramexSession | None = None,
    ) -> None:
        self._session = session
        self._layer_seq = 0
        self._doc: dict[str, Any] = {
            "id": id,
            "width": int(width),
            "height": int(height),
            "fps": float(fps),
            "total_frames": int(total_frames),
            "background": parse_color(background) if background is not None else None,
            "camera": None,
            "preserve_3d": False,
            "light_25d": None,
            "motion_blur": None,
            "fonts": [],
            "images": [],
            "image_sequences": [],
            "videos": [],
            "lotties": [],
            "audio_tracks": [],
            "frame_keys": None,
            "layers": [],
        }

    def background(self, color: ColorInput | None) -> Composition:
        self._doc["background"] = parse_color(color) if color is not None else None
        return self

    def preserve_3d(self, enabled: bool = True) -> Composition:
        self._doc["preserve_3d"] = bool(enabled)
        return self

    def light_25d(
        self,
        *,
        direction: Any = (-0.4, -0.6, 1.0),
        ambient: NumberOrAnim = 0.65,
        diffuse: NumberOrAnim = 0.45,
        specular: NumberOrAnim = 0.25,
        shininess: NumberOrAnim = 24.0,
        color: ColorInput | dict[str, Any] = "#FFFFFF",
        enabled: bool = True,
    ) -> Composition:
        if not enabled:
            self._doc["light_25d"] = None
            return self
        dur = int(self._doc["total_frames"])
        self._doc["light_25d"] = {
            "direction": _to_anim_point3(direction, (-0.4, -0.6, 1.0), dur),
            "ambient": _to_anim_num(ambient, 0.65, dur),
            "diffuse": _to_anim_num(diffuse, 0.45, dur),
            "specular": _to_anim_num(specular, 0.25, dur),
            "shininess": _to_anim_num(shininess, 24.0, dur),
            "color": _to_anim_color(color, {"r": 255, "g": 255, "b": 255, "a": 255}),
        }
        return self

    def camera(
        self,
        *,
        x: NumberOrAnim = 0.0,
        y: NumberOrAnim = 0.0,
        z: NumberOrAnim = 0.0,
        zoom: NumberOrAnim = 1.0,
        rotation: NumberOrAnim = 0.0,
        rotate_x: NumberOrAnim = 0.0,
        rotate_y: NumberOrAnim = 0.0,
        perspective: NumberOrAnim = 1000.0,
        pivot_x: NumberOrAnim | None = None,
        pivot_y: NumberOrAnim | None = None,
        look_at: Any = None,
        fov: NumberOrAnim | None = None,
        focus_z: NumberOrAnim = 0.0,
        focus_distance: NumberOrAnim | None = None,
        aperture: NumberOrAnim = 0.0,
        max_dof_blur: float = 32.0,
        enabled: bool = True,
    ) -> Composition:
        if not enabled:
            self._doc["camera"] = None
            return self
        dur = int(self._doc["total_frames"])
        self._doc["camera"] = {
            "x": _to_anim_num(x, 0.0, dur),
            "y": _to_anim_num(y, 0.0, dur),
            "z": _to_anim_num(z, 0.0, dur),
            "zoom": _to_anim_num(zoom, 1.0, dur),
            "rotation_deg": _to_anim_num(rotation, 0.0, dur),
            "rotate_x_deg": _to_anim_num(rotate_x, 0.0, dur),
            "rotate_y_deg": _to_anim_num(rotate_y, 0.0, dur),
            "perspective": _to_anim_num(perspective, 1000.0, dur),
            "pivot_x": _to_anim_num(pivot_x, 0.0, dur) if pivot_x is not None else None,
            "pivot_y": _to_anim_num(pivot_y, 0.0, dur) if pivot_y is not None else None,
            "look_at": _to_anim_point3(look_at, (0.0, 0.0, 0.0), dur) if look_at is not None else None,
            "fov_deg": _to_anim_num(fov, 45.0, dur) if fov is not None else None,
            "focus_z": _to_anim_num(focus_distance if focus_distance is not None else focus_z, 0.0, dur),
            "aperture": _to_anim_num(aperture, 0.0, dur),
            "max_dof_blur": float(max_dof_blur),
        }
        return self

    def motion_blur(
        self,
        *,
        samples: int = 8,
        shutter_angle: float = 180.0,
        shutter_phase: float = -90.0,
        enabled: bool = True,
    ) -> Composition:
        if not enabled:
            self._doc["motion_blur"] = None
        else:
            self._doc["motion_blur"] = {
                "samples": int(samples),
                "shutter_angle": float(shutter_angle),
                "shutter_phase": float(shutter_phase),
            }
        return self

    def font(self, family: str, file_path: str | Path) -> Composition:
        self._doc["fonts"].append({"family": family, "path": str(Path(file_path).resolve())})
        return self

    def image(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["images"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
        return self

    def image_sequence(
        self,
        asset_id: str,
        paths: Sequence[str | Path] | None = None,
        *,
        path_template: str | Path | None = None,
        start_number: int = 0,
        count: int = 0,
    ) -> Composition:
        if paths is not None:
            self._doc["image_sequences"].append(
                {"id": asset_id, "paths": [str(Path(p).resolve()) for p in paths]}
            )
        elif path_template is not None:
            self._doc["image_sequences"].append(
                {
                    "id": asset_id,
                    "paths": [],
                    "path_template": str(Path(path_template).resolve()),
                    "start_number": int(start_number),
                    "count": int(count),
                }
            )
        else:
            raise ValueError("image_sequence requires either `paths` or `path_template` + `count`")
        return self

    def video(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["videos"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
        return self

    def lottie(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["lotties"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
        return self

    def audio(
        self,
        file_path: str | Path,
        *,
        start_frame: int = 0,
        volume: NumberOrAnim = 1.0,
        pan: NumberOrAnim = 0.0,
        lowpass_hz: NumberOrAnim | None = None,
        highpass_hz: NumberOrAnim | None = None,
        filter_q: float = 0.7071067811865476,
        trim_start_sec: float = 0.0,
        duration_sec: float | None = None,
        fade_in_sec: float = 0.0,
        fade_out_sec: float = 0.0,
        playback_rate: float = 1.0,
        loop_audio: bool = False,
    ) -> Composition:
        dur = int(self._doc["total_frames"])
        self._doc["audio_tracks"].append(
            {
                "path": str(Path(file_path).resolve()),
                "start_frame": int(start_frame),
                "volume": _to_anim_num(volume, 1.0, dur),
                "pan": _to_anim_num(pan, 0.0, dur),
                "lowpass_hz": _to_anim_num(lowpass_hz, 0.0, dur) if lowpass_hz is not None else None,
                "highpass_hz": _to_anim_num(highpass_hz, 0.0, dur) if highpass_hz is not None else None,
                "filter_q": float(filter_q),
                "trim_start_sec": float(trim_start_sec),
                "duration_sec": float(duration_sec) if duration_sec is not None else None,
                "fade_in_sec": float(fade_in_sec),
                "fade_out_sec": float(fade_out_sec),
                "playback_rate": float(playback_rate),
                "loop_audio": bool(loop_audio),
            }
        )
        return self

    def frame_keys(self, fn_or_list: Callable[[int], str | None] | Sequence[str | None]) -> Composition:
        if callable(fn_or_list):
            self._doc["frame_keys"] = [fn_or_list(f) for f in range(self._doc["total_frames"])]
        else:
            self._doc["frame_keys"] = list(fn_or_list)
        return self

    def sequence(self, from_frame: int, duration: int) -> SequenceBuilder:
        def _next_id() -> str:
            self._layer_seq += 1
            return f"layer_{self._layer_seq}"

        return SequenceBuilder(self._doc["layers"], int(from_frame), int(duration), _next_id)

    def to_scene_document(self) -> dict[str, Any]:
        return self._doc

    def validate(self, *, session: FramexSession | None = None) -> ValidateResult:
        return _invoke_engine(  # type: ignore[return-value]
            {"op": "validate", "scene": self._doc},
            session=session or self._session,
        )

    def measure_text(
        self,
        text: str = "",
        *,
        runs: Sequence[dict[str, Any]] | None = None,
        fonts: Sequence[dict[str, Any]] | None = None,
        max_width: float | None = None,
        line_height: float | None = None,
        font_family: str = "sans-serif",
        font_size: float = 32.0,
        font_weight: int = 400,
        italic: bool = False,
        letter_spacing: float = 0.0,
        max_lines: int | None = None,
        ellipsis: str | None = None,
        session: FramexSession | None = None,
    ) -> TextMetrics:
        all_fonts = list(self._doc["fonts"]) + list(fonts or [])
        return measure_text(
            text,
            runs=runs,
            fonts=all_fonts,
            max_width=max_width,
            line_height=line_height,
            font_family=font_family,
            font_size=font_size,
            font_weight=font_weight,
            italic=italic,
            letter_spacing=letter_spacing,
            max_lines=max_lines,
            ellipsis=ellipsis,
            session=session or self._session,
        )

    def fit_text(
        self,
        text: str,
        *,
        target_width: float,
        target_height: float | None = None,
        min_font_size: float = 8.0,
        max_font_size: float = 256.0,
        fonts: Sequence[dict[str, Any]] | None = None,
        font_family: str = "sans-serif",
        font_weight: int = 400,
        italic: bool = False,
        letter_spacing: float = 0.0,
        line_height_ratio: float | None = None,
        max_lines: int | None = None,
        ellipsis: str | None = None,
        session: FramexSession | None = None,
    ) -> FitTextResult:
        all_fonts = list(self._doc["fonts"]) + list(fonts or [])
        return fit_text(
            text,
            target_width=target_width,
            target_height=target_height,
            min_font_size=min_font_size,
            max_font_size=max_font_size,
            fonts=all_fonts,
            font_family=font_family,
            font_weight=font_weight,
            italic=italic,
            letter_spacing=letter_spacing,
            line_height_ratio=line_height_ratio,
            max_lines=max_lines,
            ellipsis=ellipsis,
            session=session or self._session,
        )

    def inspect_layout(
        self,
        frames: Sequence[int] | None = None,
        *,
        session: FramexSession | None = None,
    ) -> LayoutInspectResult:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "inspect_layout",
                "scene": self._doc,
                "frames": [int(f) for f in (frames if frames is not None else [0])],
            },
            session=session or self._session,
        )

    def still(
        self,
        output_path: str | Path,
        *,
        frame: int = 0,
        scale: float = 1.0,
        backend: BackendPreference = "auto",
        session: FramexSession | None = None,
    ) -> StillResult:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "still",
                "scene": self._doc,
                "frame": int(frame),
                "scale": float(scale),
                "backend": backend,
                "output_path": str(Path(output_path).resolve()),
            },
            session=session or self._session,
        )

    def grid(
        self,
        output_path: str | Path,
        frames: Sequence[int],
        *,
        cols: int = 4,
        tile_width: int | None = None,
        tile_height: int | None = None,
        padding: int = 16,
        background: ColorInput = "#1A1A1A",
        backend: BackendPreference = "auto",
        session: FramexSession | None = None,
    ) -> GridResult:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "grid",
                "scene": self._doc,
                "frames": [int(f) for f in frames],
                "cols": int(cols),
                "tile_width": tile_width,
                "tile_height": tile_height,
                "padding": int(padding),
                "background": parse_color(background),
                "backend": backend,
                "output_path": str(Path(output_path).resolve()),
            },
            session=session or self._session,
        )

    def render(
        self,
        outputs: Sequence[OutputInput | dict[str, Any]],
        *,
        scale: float = 1.0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        backend: BackendPreference = "auto",
        workers: int | None = None,
        chunks: int | None = None,
        muted: bool = False,
        cache_budget_mb: int | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        session: FramexSession | None = None,
    ) -> RenderResult:
        norm_outputs = []
        for o in outputs:
            enc = o.get("encoder", {"mode": "auto"})
            if isinstance(enc, str):
                enc = {"mode": enc} if enc in ("auto", "hardware", "software") else {"mode": "named", "name": enc}
            norm_outputs.append(
                {
                    "output_path": str(Path(o["path"]).resolve()),
                    "codec": o.get("codec", "h264"),
                    "encoder": enc,
                    "alpha": bool(o.get("alpha", False)),
                    "width": o.get("width"),
                    "height": o.get("height"),
                    "crop": o.get("crop"),
                    "bitrate": o.get("bitrate"),
                    "crf": o.get("crf"),
                    "gop": o.get("gop"),
                    "preset": o.get("preset"),
                    "audio_bitrate": o.get("audio_bitrate"),
                    "audio_sample_rate": o.get("audio_sample_rate"),
                }
            )
        options = {
            "scale": float(scale),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "backend": backend,
            "workers": workers,
            "chunks": chunks,
            "muted": muted,
            "cache_budget_mb": cache_budget_mb,
            "outputs": norm_outputs,
        }
        return _invoke_engine(  # type: ignore[return-value]
            {"op": "render", "scene": self._doc, "options": options},
            session=session or self._session,
            on_progress=on_progress,  # type: ignore[arg-type]
        )


def measure_text(
    text: str = "",
    *,
    runs: Sequence[dict[str, Any]] | None = None,
    fonts: Sequence[dict[str, Any]] | None = None,
    max_width: float | None = None,
    line_height: float | None = None,
    font_family: str = "sans-serif",
    font_size: float = 32.0,
    font_weight: int = 400,
    italic: bool = False,
    letter_spacing: float = 0.0,
    max_lines: int | None = None,
    ellipsis: str | None = None,
    session: FramexSession | None = None,
) -> TextMetrics:
    ir_runs = [
        {
            "text": {"kind": "static", "value": str(r["text"])},
            "font_family": str(r["font_family"]),
            "font_size": float(r["font_size"]),
            "font_weight": int(r.get("font_weight", 400)),
            "italic": bool(r.get("italic", False)),
            "color": {"kind": "solid", "color": {"r": 255, "g": 255, "b": 255, "a": 255}},
            "background_color": None,
            "decoration": "none",
            "letter_spacing": float(r.get("letter_spacing", 0.0)),
            "stroke": None,
        }
        for r in (runs or [])
    ]
    ir_fonts = [{"family": str(f["family"]), "path": str(Path(f["path"]).resolve())} for f in (fonts or [])]
    return _invoke_engine(  # type: ignore[return-value]
        {
            "op": "measure_text",
            "fonts": ir_fonts,
            "text": text,
            "runs": ir_runs,
            "max_width": float(max_width) if max_width is not None else None,
            "line_height": float(line_height) if line_height is not None else None,
            "font_family": font_family,
            "font_size": float(font_size),
            "font_weight": int(font_weight),
            "italic": bool(italic),
            "letter_spacing": float(letter_spacing),
            "max_lines": max_lines,
            "ellipsis": ellipsis,
        },
        session=session,
    )


def fit_text(
    text: str,
    *,
    target_width: float,
    target_height: float | None = None,
    min_font_size: float = 8.0,
    max_font_size: float = 256.0,
    fonts: Sequence[dict[str, Any]] | None = None,
    font_family: str = "sans-serif",
    font_weight: int = 400,
    italic: bool = False,
    letter_spacing: float = 0.0,
    line_height_ratio: float | None = None,
    max_lines: int | None = None,
    ellipsis: str | None = None,
    session: FramexSession | None = None,
) -> FitTextResult:
    ir_fonts = [{"family": str(f["family"]), "path": str(Path(f["path"]).resolve())} for f in (fonts or [])]
    return _invoke_engine(  # type: ignore[return-value]
        {
            "op": "fit_text",
            "fonts": ir_fonts,
            "text": text,
            "target_width": float(target_width),
            "target_height": float(target_height) if target_height is not None else None,
            "min_font_size": float(min_font_size),
            "max_font_size": float(max_font_size),
            "font_family": font_family,
            "font_weight": int(font_weight),
            "italic": bool(italic),
            "letter_spacing": float(letter_spacing),
            "line_height_ratio": float(line_height_ratio) if line_height_ratio is not None else None,
            "max_lines": max_lines,
            "ellipsis": ellipsis,
        },
        session=session,
    )


def probe(
    *,
    session: FramexSession | None = None,
) -> HostProbeReport:
    return _invoke_engine(  # type: ignore[return-value]
        {"op": "probe"},
        session=session,
    )
