"""Ergonomic Python SDK mirroring @framex/sdk: Composition, SequenceBuilder, Easing, anim.*."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Sequence

from ._runtime import FramexSession, _invoke_engine
from .types import (
    BackendPreference,
    GridResult,
    HostProbeReport,
    OutputInput,
    ProgressEvent,
    ProjectedPoint2d,
    RenderResult,
    StillResult,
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


def _to_static_point3(pt: Any, fallback: tuple[float, float, float]) -> dict[str, float]:
    if pt is None:
        return {"x": fallback[0], "y": fallback[1], "z": fallback[2]}
    if isinstance(pt, dict):
        return {"x": float(pt["x"]), "y": float(pt["y"]), "z": float(pt["z"])}
    return {"x": float(pt[0]), "y": float(pt[1]), "z": float(pt[2])}


def _to_material3d(mat: dict[str, Any] | None, duration: int) -> dict[str, Any]:
    src = mat or {}
    uv = src.get("uv_scale", (1.0, 1.0))
    return {
        "base_color": _to_anim_color(src.get("base_color"), {"r": 255, "g": 255, "b": 255, "a": 255}),
        "metallic": _to_anim_num(src.get("metallic", 0.0), 0.0, duration),
        "roughness": _to_anim_num(src.get("roughness", 0.45), 0.45, duration),
        "emissive": _to_anim_color(src.get("emissive"), {"r": 0, "g": 0, "b": 0, "a": 255}),
        "emissive_intensity": _to_anim_num(src.get("emissive_intensity", 0.0), 0.0, duration),
        "opacity": _to_anim_num(src.get("opacity", 1.0), 1.0, duration),
        "double_sided": bool(src.get("double_sided", False)),
        "texture_asset_id": src.get("texture_asset_id"),
        "video_trim_start_sec": float(src.get("video_trim_start_sec", 0.0)),
        "video_playback_rate": float(src.get("video_playback_rate", 1.0)),
        "video_overflow": str(src.get("video_overflow", "hold")),
        "uv_scale": [float(uv[0]), float(uv[1])],
    }


def _to_geometry3d(g: dict[str, Any], duration: int) -> dict[str, Any]:
    shape = str(g["shape"])
    if shape == "box":
        return {
            "shape": "box",
            "width": _to_anim_num(g["width"], 1.0, duration),
            "height": _to_anim_num(g["height"], 1.0, duration),
            "depth": _to_anim_num(g["depth"], 1.0, duration),
            "radius": _to_anim_num(g.get("radius", 0.0), 0.0, duration),
        }
    if shape == "sphere":
        return {
            "shape": "sphere",
            "radius": _to_anim_num(g["radius"], 1.0, duration),
            "sectors": int(g.get("sectors", 32)),
            "stacks": int(g.get("stacks", 20)),
        }
    if shape == "cylinder":
        return {
            "shape": "cylinder",
            "radius_top": _to_anim_num(g["radius_top"], 1.0, duration),
            "radius_bottom": _to_anim_num(g["radius_bottom"], 1.0, duration),
            "height": _to_anim_num(g["height"], 2.0, duration),
            "sectors": int(g.get("sectors", 32)),
        }
    if shape == "torus":
        return {
            "shape": "torus",
            "radius": _to_anim_num(g["radius"], 1.0, duration),
            "tube_radius": _to_anim_num(g["tube_radius"], 0.35, duration),
            "radial_segments": int(g.get("radial_segments", 32)),
            "tubular_segments": int(g.get("tubular_segments", 20)),
        }
    if shape == "plane":
        return {
            "shape": "plane",
            "width": _to_anim_num(g["width"], 2.0, duration),
            "height": _to_anim_num(g["height"], 2.0, duration),
        }
    if shape == "extrude":
        return {
            "shape": "extrude",
            "d": _to_anim_str(g["d"], duration),
            "depth": _to_anim_num(g.get("depth", 0.4), 0.4, duration),
            "bevel": _to_anim_num(g.get("bevel", 0.0), 0.0, duration),
            "center": bool(g.get("center", True)),
            "curve_scale": float(g.get("curve_scale", 0.02)),
        }
    raise ValueError(f"Unsupported 3D geometry shape: {shape!r}")


def _to_node3d(n: dict[str, Any], idx: int, duration: int) -> dict[str, Any]:
    raw_scale = n.get("scale")
    if isinstance(raw_scale, (int, float)) or callable(raw_scale) or (isinstance(raw_scale, dict) and "kind" in raw_scale):
        scale_in: Any = (raw_scale, raw_scale, raw_scale)
    else:
        scale_in = raw_scale
    transform = {
        "position": _to_anim_point3(n.get("position"), (0.0, 0.0, 0.0), duration),
        "rotation_deg": _to_anim_point3(n.get("rotation"), (0.0, 0.0, 0.0), duration),
        "scale": _to_anim_point3(scale_in, (1.0, 1.0, 1.0), duration),
        "pivot": _to_anim_point3(n.get("pivot"), (0.0, 0.0, 0.0), duration),
    }
    kind_name = n.get("kind")
    if kind_name == "model" or ("asset_id" in n and "geometry" not in n):
        at = n.get("animation_time_sec")
        mo = n.get("material_override")
        kind: dict[str, Any] = {
            "kind": "model",
            "asset_id": str(n["asset_id"]),
            "animation_index": int(n["animation_index"]) if n.get("animation_index") is not None else None,
            "animation_time_sec": _to_anim_num(at, 0.0, duration) if at is not None else None,
            "playback_rate": float(n.get("playback_rate", 1.0)),
            "loop_animation": bool(n.get("loop_animation", True)),
            "material_override": _to_material3d(mo, duration) if mo is not None else None,
        }
    elif "geometry" in n:
        fm = n.get("front_material")
        kind = {
            "kind": "mesh",
            "geometry": _to_geometry3d(n["geometry"], duration),
            "material": _to_material3d(n.get("material"), duration),
            "front_material": _to_material3d(fm, duration) if fm is not None else None,
        }
    else:
        kind = {"kind": "group"}
    return {
        "id": str(n.get("id") or f"node3d_{idx + 1}"),
        "visible": bool(n.get("visible", True)),
        "transform": transform,
        "kind": kind,
        "children": [_to_node3d(ch, ci, duration) for ci, ch in enumerate(n.get("children") or [])],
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
        }

    def rect(
        self,
        *,
        width: NumberOrAnim,
        height: NumberOrAnim,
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
        color: ColorInput | dict[str, Any] = "#FFFFFF",
        align: str = "left",
        letter_spacing: float = 0.0,
        stroke: dict[str, Any] | None = None,
        text_shadow: dict[str, Any] | None = None,
        max_lines: int | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        ir_runs = [
            {
                "text": _to_anim_str(r["text"], self._duration),
                "font_family": r["font_family"],
                "font_size": float(r["font_size"]),
                "font_weight": int(r.get("font_weight", 400)),
                "color": _to_anim_color(r["color"], {"r": 255, "g": 255, "b": 255, "a": 255}),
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
            "color": _to_anim_color(color, {"r": 255, "g": 255, "b": 255, "a": 255}),
            "align": align,
            "letter_spacing": float(letter_spacing),
            "stroke": _to_stroke(stroke, self._duration),
            "shadow": _to_shadow(text_shadow, self._duration),
            "max_lines": max_lines,
        }
        self._layers.append(node)
        return self

    def image(
        self,
        *,
        asset_id: str,
        width: NumberOrAnim,
        height: NumberOrAnim,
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
        width: NumberOrAnim,
        height: NumberOrAnim,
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
        width: NumberOrAnim,
        height: NumberOrAnim,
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
        width: NumberOrAnim,
        height: NumberOrAnim,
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

    def scene_3d(
        self,
        *,
        width: NumberOrAnim,
        height: NumberOrAnim,
        nodes: Sequence[dict[str, Any]],
        camera: dict[str, Any] | None = None,
        ambient_color: ColorInput | dict[str, Any] = "#FFFFFF",
        ambient_intensity: NumberOrAnim = 0.35,
        environment_intensity: NumberOrAnim = 0.65,
        lights: Sequence[dict[str, Any]] | None = None,
        contact_shadow: dict[str, Any] | bool | None = None,
        msaa: int = 4,
        **common: Any,
    ) -> SequenceBuilder:
        cam_in = camera or {}
        cam_spec = {
            "position": _to_anim_point3(cam_in.get("position"), (0.0, 0.0, 5.0), self._duration),
            "target": _to_anim_point3(cam_in.get("target"), (0.0, 0.0, 0.0), self._duration),
            "up": _to_static_point3(cam_in.get("up"), (0.0, 1.0, 0.0)),
            "fov_deg": _to_anim_num(cam_in.get("fov", cam_in.get("fov_deg", 45.0)), 45.0, self._duration),
            "near": float(cam_in.get("near", 0.05)),
            "far": float(cam_in.get("far", 200.0)),
        }
        if lights is None:
            norm_lights = [
                {
                    "kind": "directional",
                    "direction": _to_anim_point3((0.5, 0.8, 0.7), (0.5, 0.8, 0.7), self._duration),
                    "color": _to_anim_color("#FFFFFF", {"r": 255, "g": 255, "b": 255, "a": 255}),
                    "intensity": anim.constant(1.15),
                },
                {
                    "kind": "directional",
                    "direction": _to_anim_point3((-0.6, 0.35, -0.5), (-0.6, 0.35, -0.5), self._duration),
                    "color": _to_anim_color("#BAE6FD", {"r": 186, "g": 230, "b": 253, "a": 255}),
                    "intensity": anim.constant(0.45),
                },
            ]
        else:
            norm_lights = []
            for l3 in lights:
                if l3.get("kind") == "point":
                    norm_lights.append(
                        {
                            "kind": "point",
                            "position": _to_anim_point3(l3.get("position"), (0.0, 2.0, 2.0), self._duration),
                            "color": _to_anim_color(l3.get("color"), {"r": 255, "g": 255, "b": 255, "a": 255}),
                            "intensity": _to_anim_num(l3.get("intensity", 1.0), 1.0, self._duration),
                            "range": _to_anim_num(l3.get("range", 20.0), 20.0, self._duration),
                        }
                    )
                else:
                    norm_lights.append(
                        {
                            "kind": "directional",
                            "direction": _to_anim_point3(l3.get("direction"), (0.0, 1.0, 1.0), self._duration),
                            "color": _to_anim_color(l3.get("color"), {"r": 255, "g": 255, "b": 255, "a": 255}),
                            "intensity": _to_anim_num(l3.get("intensity", 1.0), 1.0, self._duration),
                        }
                    )
        cs_spec = None
        if contact_shadow is True:
            cs_spec = {}
        elif isinstance(contact_shadow, dict):
            cs_spec = {
                "y": float(contact_shadow.get("y", 0.0)),
                "opacity": float(contact_shadow.get("opacity", 0.35)),
                "scale": float(contact_shadow.get("scale", 8.0)),
                "blur": float(contact_shadow.get("blur", 1.5)),
                "max_height": float(contact_shadow.get("max_height", 6.0)),
                "color": parse_color(contact_shadow.get("color", "#000000")),
            }

        node = self._common(**common)
        node["kind"] = {
            "type": "scene3d",
            "width": _to_anim_num(width, 0.0, self._duration),
            "height": _to_anim_num(height, 0.0, self._duration),
            "camera": cam_spec,
            "ambient_color": _to_anim_color(ambient_color, {"r": 255, "g": 255, "b": 255, "a": 255}),
            "ambient_intensity": _to_anim_num(ambient_intensity, 0.35, self._duration),
            "environment_intensity": _to_anim_num(environment_intensity, 0.65, self._duration),
            "lights": norm_lights,
            "contact_shadow": cs_spec,
            "msaa": int(msaa),
            "nodes": [_to_node3d(n, idx, self._duration) for idx, n in enumerate(nodes)],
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
            "models_3d": [],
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

    def model_3d(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["models_3d"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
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


def probe(
    *,
    session: FramexSession | None = None,
) -> HostProbeReport:
    return _invoke_engine(  # type: ignore[return-value]
        {"op": "probe"},
        session=session,
    )


def project_3d(
    point: Any,
    camera: dict[str, Any] | None = None,
    viewport: dict[str, float] | None = None,
) -> ProjectedPoint2d:
    """Projects a 3D world point onto 2D Scene3d layer pixel coordinates matching the native 3D camera."""
    cam = camera or {}
    vp = viewport or {"width": 1920.0, "height": 1080.0}
    p3 = _to_static_point3(point, (0.0, 0.0, 0.0))
    eye = _to_static_point3(cam.get("position"), (0.0, 0.0, 5.0))
    target = _to_static_point3(cam.get("target"), (0.0, 0.0, 0.0))
    up = _to_static_point3(cam.get("up"), (0.0, 1.0, 0.0))
    fov = max(1.0, min(179.0, float(cam.get("fov", cam.get("fov_deg", 45.0)))))
    near = max(1e-3, float(cam.get("near", 0.05)))
    far = max(near + 1.0, float(cam.get("far", 200.0)))

    def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def _norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
        l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-6 else (0.0, 0.0, 1.0)

    e = (eye["x"], eye["y"], eye["z"])
    t = (target["x"], target["y"], target["z"])
    u0 = (up["x"], up["y"], up["z"])
    pv = (p3["x"], p3["y"], p3["z"])

    f = _norm(_sub(t, e))
    s = _cross(f, u0)
    if _dot(s, s) <= 1e-8:
        s = _cross(f, (0.0, 0.0, 1.0))
        if _dot(s, s) <= 1e-8:
            s = (1.0, 0.0, 0.0)
    s = _norm(s)
    u = _cross(s, f)

    vx = _dot(s, pv) - _dot(s, e)
    vy = _dot(u, pv) - _dot(u, e)
    vz = -_dot(f, pv) + _dot(f, e)

    vw = float(vp.get("width", 1920.0))
    vh = float(vp.get("height", 1080.0))
    vx0 = float(vp.get("x", 0.0))
    vy0 = float(vp.get("y", 0.0))
    aspect = max(1e-4, vw / max(1e-4, vh))
    f_proj = 1.0 / max(1e-4, math.tan(math.radians(fov) * 0.5))
    denom = near - far
    cx = (f_proj / aspect) * vx
    cy = f_proj * vy
    cz = (far / denom) * vz + (far * near) / denom
    cw = -vz

    if cw <= 1e-4:
        return {"x": vx0, "y": vy0, "depth": 1.0, "visible": False}
    x_ndc = cx / cw
    y_ndc = cy / cw
    z_ndc = cz / cw
    return {
        "x": vx0 + (x_ndc * 0.5 + 0.5) * vw,
        "y": vy0 + (0.5 - y_ndc * 0.5) * vh,
        "depth": z_ndc,
        "visible": cw > near and cz >= 0.0 and z_ndc <= 1.0,
    }
