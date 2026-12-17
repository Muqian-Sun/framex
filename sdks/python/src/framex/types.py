"""Strict TypedDict & Literal types matching Rust `framex-ir` protocol v1 for AI Agents & static checkers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

BlendMode = Literal[
    "src_over",
    "clear",
    "src",
    "dst",
    "dst_over",
    "src_in",
    "dst_in",
    "src_out",
    "dst_out",
    "src_a_top",
    "dst_a_top",
    "xor",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "color_dodge",
    "color_burn",
    "hard_light",
    "soft_light",
    "difference",
    "exclusion",
    "plus",
    "modulate",
]

MatteMode = Literal["alpha", "alpha_inverted", "luma", "luma_inverted"]
ImageTileMode = Literal["repeat", "clamp", "mirror", "decal"]

Extrapolation = Literal["clamp", "extend", "identity"]
StrokeCap = Literal["butt", "round", "square"]
StrokeJoin = Literal["miter", "round", "bevel"]
TextAlign = Literal["left", "center", "right"]
FitMode = Literal["contain", "cover", "fill"]
VideoOverflow = Literal["hold", "loop", "transparent"]
VideoCodec = Literal["h264", "h265", "vp9", "prores4444"]
BackendPreference = Literal["auto", "gpu", "cpu"]


class ColorRgba(TypedDict):
    r: int
    g: int
    b: int
    a: int


class Point2(TypedDict):
    x: float
    y: float


class Point3(TypedDict):
    x: float
    y: float
    z: float


class ProjectedPoint2d(TypedDict):
    x: float
    y: float
    depth: float
    visible: bool


class CropSpec(TypedDict):
    x: int
    y: int
    width: int
    height: int


class OutputInput(TypedDict, total=False):
    path: str | Path
    codec: VideoCodec
    encoder: str | dict[str, str]
    alpha: bool
    width: int | None
    height: int | None
    crop: CropSpec | None
    bitrate: int | None
    crf: int | None
    gop: int | None
    preset: str | None
    audio_bitrate: int | None
    audio_sample_rate: int | None


class ProgressEvent(TypedDict):
    done: int
    total: int
    fps: float
    backend: str


class HostMediaCapabilities(TypedDict):
    cpu_cores: int
    os: str
    arch: str
    available_video_encoders: list[str]
    available_hardware_encoders: list[str]
    available_hardware_decoders: list[str]
    available_audio_encoders: list[str]


class HostProbeReport(TypedDict):
    engine_version: str
    protocol_version: int
    gpu_available: bool
    gpu_backend: str
    gpu_device: str | None
    gpu_detail: str
    media: HostMediaCapabilities


class ValidateResult(TypedDict):
    valid: bool
    diagnostics: list[dict[str, str]]


class StillResult(TypedDict):
    output_path: str
    frame: int
    width: int
    height: int
    bytes: int
    backend: str
    fallback_reason: str | None
    elapsed_ms: float


class GridResult(TypedDict):
    output_path: str
    frames: int
    width: int
    height: int
    bytes: int
    backend: str
    elapsed_ms: float


class EncodedOutputInfo(TypedDict):
    output_path: str
    encoder: str
    is_hardware: bool
    width: int
    height: int
    bytes: int
    alpha: bool


class RenderResult(TypedDict):
    scene_id: str
    frames_rendered: int
    dedup_hits: int
    pixel_width: int
    pixel_height: int
    backend: str
    fallback_reason: str | None
    chunks: int
    workers: int
    elapsed_sec: float
    fps: float
    outputs: list[EncodedOutputInfo]
