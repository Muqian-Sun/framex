"""Ergonomic Python SDK mirroring @framex/sdk: Composition, SequenceBuilder, Easing, anim.*."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Sequence

from .runtime import FramexSession, invoke_runtime
from .types import (
    BackendPreference,
    GridResult,
    HostProbeReport,
    OutputInput,
    ProgressEvent,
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


def _to_paint_fill(fill: Any) -> dict[str, Any] | None:
    if fill is None:
        return None
    if isinstance(fill, dict) and "linear" in fill:
        g = fill["linear"]
        return {
            "kind": "linear_gradient",
            "x0": float(g["x0"]),
            "y0": float(g["y0"]),
            "x1": float(g["x1"]),
            "y1": float(g["y1"]),
            "stops": [{"offset": float(o), "color": parse_color(c)} for o, c in g["stops"]],
        }
    if isinstance(fill, dict) and "radial" in fill:
        g = fill["radial"]
        return {
            "kind": "radial_gradient",
            "cx": float(g["cx"]),
            "cy": float(g["cy"]),
            "radius": float(g["radius"]),
            "stops": [{"offset": float(o), "color": parse_color(c)} for o, c in g["stops"]],
        }
    if isinstance(fill, dict) and "sweep" in fill:
        g = fill["sweep"]
        return {
            "kind": "sweep_gradient",
            "cx": float(g["cx"]),
            "cy": float(g["cy"]),
            "stops": [{"offset": float(o), "color": parse_color(c)} for o, c in g["stops"]],
        }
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
    }


def _to_shadow(shadow: dict[str, Any] | None) -> dict[str, Any] | None:
    if shadow is None:
        return None
    return {
        "offset_x": float(shadow.get("offset_x", 0.0)),
        "offset_y": float(shadow.get("offset_y", 0.0)),
        "blur": float(shadow["blur"]),
        "color": parse_color(shadow["color"]),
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

    def _common(
        self,
        *,
        id: str | None = None,
        x: NumberOrAnim = 0.0,
        y: NumberOrAnim = 0.0,
        scale_x: NumberOrAnim = 1.0,
        scale_y: NumberOrAnim = 1.0,
        rotation: NumberOrAnim = 0.0,
        anchor_x: NumberOrAnim = 0.0,
        anchor_y: NumberOrAnim = 0.0,
        opacity: NumberOrAnim = 1.0,
        blend_mode: str = "src_over",
        blur: NumberOrAnim | None = None,
        shadow: dict[str, Any] | None = None,
        clip: dict[str, Any] | None = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        flt = None
        if blur is not None or shadow is not None:
            flt = {
                "blur_sigma": _to_anim_num(blur, 0.0, self._duration),
                "shadow": _to_shadow(shadow),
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
                "scale_x": _to_anim_num(scale_x, 1.0, self._duration),
                "scale_y": _to_anim_num(scale_y, 1.0, self._duration),
                "rotation_deg": _to_anim_num(rotation, 0.0, self._duration),
                "anchor_x": _to_anim_num(anchor_x, 0.0, self._duration),
                "anchor_y": _to_anim_num(anchor_y, 0.0, self._duration),
                "opacity": _to_anim_num(opacity, 1.0, self._duration),
            },
            "blend_mode": blend_mode,
            "filter": flt,
            "clip": clip,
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
            "fill": _to_paint_fill(fill),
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
            "fill": _to_paint_fill(fill),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def polygon(
        self,
        *,
        points: Sequence[dict[str, float] | tuple[float, float] | Sequence[float]],
        closed: bool = False,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        norm_pts = []
        for pt in points:
            if isinstance(pt, dict):
                norm_pts.append({"x": float(pt["x"]), "y": float(pt["y"])})
            else:
                norm_pts.append({"x": float(pt[0]), "y": float(pt[1])})
        node = self._common(**common)
        node["kind"] = {
            "type": "polygon",
            "points": norm_pts,
            "closed": bool(closed),
            "fill": _to_paint_fill(fill),
            "stroke": _to_stroke(stroke, self._duration),
        }
        self._layers.append(node)
        return self

    def path(
        self,
        *,
        d: str,
        fill: Any = None,
        stroke: dict[str, Any] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        node = self._common(**common)
        node["kind"] = {
            "type": "path",
            "d": d,
            "fill": _to_paint_fill(fill),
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
            "shadow": _to_shadow(text_shadow),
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

    def group(
        self,
        build_children: Callable[[SequenceBuilder], None] | None = None,
        **common: Any,
    ) -> SequenceBuilder:
        """Creates a nested Group layer. Usable either as `with s.group(x=...) as g:` or `s.group(fn, x=...)`."""
        children: list[dict[str, Any]] = []
        node = self._common(**common)
        node["kind"] = {"type": "group", "children": children}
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
        runtime_path: str | Path | None = None,
        session: FramexSession | None = None,
    ) -> None:
        self._runtime_path = runtime_path
        self._session = session
        self._layer_seq = 0
        self._doc: dict[str, Any] = {
            "id": id,
            "width": int(width),
            "height": int(height),
            "fps": float(fps),
            "total_frames": int(total_frames),
            "background": parse_color(background) if background is not None else None,
            "fonts": [],
            "images": [],
            "videos": [],
            "audio_tracks": [],
            "frame_keys": None,
            "layers": [],
        }

    def background(self, color: ColorInput | None) -> Composition:
        self._doc["background"] = parse_color(color) if color is not None else None
        return self

    def font(self, family: str, file_path: str | Path) -> Composition:
        self._doc["fonts"].append({"family": family, "path": str(Path(file_path).resolve())})
        return self

    def image(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["images"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
        return self

    def video(self, asset_id: str, file_path: str | Path) -> Composition:
        self._doc["videos"].append({"id": asset_id, "path": str(Path(file_path).resolve())})
        return self

    def audio(
        self,
        file_path: str | Path,
        *,
        start_frame: int = 0,
        volume: float = 1.0,
        trim_start_sec: float = 0.0,
        duration_sec: float | None = None,
        fade_in_sec: float = 0.0,
        fade_out_sec: float = 0.0,
        playback_rate: float = 1.0,
        loop_audio: bool = False,
    ) -> Composition:
        self._doc["audio_tracks"].append(
            {
                "path": str(Path(file_path).resolve()),
                "start_frame": int(start_frame),
                "volume": float(volume),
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
        return invoke_runtime(  # type: ignore[return-value]
            {"op": "validate", "scene": self._doc},
            runtime_path=self._runtime_path,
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
        return invoke_runtime(  # type: ignore[return-value]
            {
                "op": "still",
                "scene": self._doc,
                "frame": int(frame),
                "scale": float(scale),
                "backend": backend,
                "output_path": str(Path(output_path).resolve()),
            },
            runtime_path=self._runtime_path,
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
        return invoke_runtime(  # type: ignore[return-value]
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
            runtime_path=self._runtime_path,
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
        return invoke_runtime(  # type: ignore[return-value]
            {"op": "render", "scene": self._doc, "options": options},
            runtime_path=self._runtime_path,
            session=session or self._session,
            on_progress=on_progress,  # type: ignore[arg-type]
        )


def probe(
    runtime_path: str | Path | None = None,
    *,
    session: FramexSession | None = None,
) -> HostProbeReport:
    return invoke_runtime(  # type: ignore[return-value]
        {"op": "probe"},
        runtime_path=runtime_path,
        session=session,
    )
