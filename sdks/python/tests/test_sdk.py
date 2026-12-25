"""End-to-end integration tests for the official Python framex SDK."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import framex
from framex import (
    Composition,
    Easing,
    FramexError,
    FramexSession,
    anim,
    probe,
)


def write_sine_wav(path: Path, duration_sec: float = 1.0, sr: int = 44100) -> None:
    n = round(duration_sec * sr)
    data_bytes = n * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 2,
        2,
        16,
        b"data",
        data_bytes,
    )
    samples = bytearray(data_bytes)
    for i in range(n):
        v = round(math.sin(2.0 * math.pi * 440.0 * i / sr) * 12000.0)
        struct.pack_into("<h", samples, i * 2, v)
    path.write_bytes(header + bytes(samples))


class TestFramexPythonSdk(unittest.TestCase):
    def test_public_sdk_hides_engine_internals(self) -> None:
        self.assertFalse(hasattr(framex, "resolve_runtime_binary"))
        self.assertFalse(hasattr(framex, "runtime"))
        self.assertFalse(hasattr(FramexSession, "invoke"))
        self.assertNotIn("runtime_path", inspect.signature(Composition.__init__).parameters)
        self.assertNotIn("runtime_path", inspect.signature(FramexSession.__init__).parameters)
        self.assertNotIn("runtime_path", inspect.signature(probe).parameters)

    def test_private_runtime_rejects_direct_cli(self) -> None:
        from framex._runtime import _resolve_engine_binary

        binary = _resolve_engine_binary()
        proc = subprocess.run([str(binary), "probe"], capture_output=True, text=True, check=False)
        self.assertNotEqual(proc.returncode, 0)
        data = json.loads(proc.stdout.strip())
        self.assertFalse(data["ok"])
        self.assertEqual(data["code"], "SDK_ONLY_RUNTIME")

    def test_full_closed_loop_probe_validate_still_grid_render(self) -> None:
        host = probe()
        self.assertEqual(host["protocol_version"], 1)
        self.assertIn("libx264", host["media"]["available_video_encoders"])

        with tempfile.TemporaryDirectory(prefix="framex-py-test-") as td:
            tmp = Path(td)

            # 1. Fail-closed validation check
            bad = Composition("bad", 320, 180, 30, 10)
            with bad.sequence(0, 10) as s:
                s.video(asset_id="missing_vid", width=100, height=100)
            with self.assertRaises(FramexError) as ctx:
                bad.validate()
            self.assertEqual(ctx.exception.code, "VALIDATION_FAILED")
            self.assertTrue(any(d.code == "UNKNOWN_VIDEO_ASSET" for d in ctx.exception.diagnostics))

            # 2. Render source clip (CPU chunked = 2)
            wav_path = tmp / "tone.wav"
            write_sine_wav(wav_path, 1.0)
            clip_path = tmp / "clip.mp4"

            src = Composition("SrcClip", 320, 180, 30, 30, background="#0F172A")
            with src.sequence(0, 30) as s:
                s.rect(
                    x=anim.interpolate([0, 29], [10, 180], easing=Easing.expo_out),
                    y=40,
                    width=120,
                    height=100,
                    radius=16,
                    fill="#38BDF8",
                )
            src.validate()
            sres = src.render(
                [{"path": clip_path, "codec": "h264", "encoder": "software", "preset": "ultrafast"}],
                backend="cpu",
                chunks=2,
                workers=2,
            )
            self.assertEqual(sres["chunks"], 2)
            self.assertEqual(sres["backend"], "cpu")

            # 3. Main transparent composition with nested video + audio + sampled curve + dedup
            main = (
                Composition("PyMain", 640, 360, 30, 30, background=None)
                .video("pip", clip_path)
                .audio(wav_path, start_frame=0, volume=0.85, fade_in_sec=0.05)
                .frame_keys(lambda f: "hold" if f >= 20 else None)
            )
            with main.sequence(0, 30) as s:
                s.rect(
                    cache_key="py-card",
                    x=20,
                    y=20,
                    width=600,
                    height=320,
                    radius=20,
                    fill={
                        "linear": {
                            "x0": 0,
                            "y0": 0,
                            "x1": 600,
                            "y1": 320,
                            "stops": [(0.0, "#090F1D"), (1.0, "#1E293B")],
                        }
                    },
                )
                s.video(asset_id="pip", x=40, y=70, width=260, height=150, radius=14, fit="cover")
                s.text(
                    text=lambda lf: f"Python SDK · 帧 {lf}",
                    x=330,
                    y=anim.spring(from_=140, to=90, damping=16, stiffness=180),
                    font_size=30,
                    font_weight=700,
                    color="#F8FAFC",
                    max_width=260,
                )

            still_png = tmp / "still.png"
            st = main.still(still_png, frame=12)
            self.assertEqual(st["width"], 640)
            self.assertTrue(still_png.is_file() and st["bytes"] > 1000)

            grid_png = tmp / "grid.png"
            gr = main.grid(grid_png, [0, 10, 20, 29], cols=2)
            self.assertEqual(gr["frames"], 4)
            self.assertTrue(grid_png.is_file() and gr["bytes"] > 2000)

            out_mp4 = tmp / "main.mp4"
            out_webm = tmp / "alpha.webm"
            events: list[dict] = []
            rres = main.render(
                [
                    {"path": out_mp4, "codec": "h264", "bitrate": 3_000_000},
                    {"path": out_webm, "codec": "vp9", "alpha": True, "bitrate": 1_500_000},
                ],
                backend="auto",
                on_progress=events.append,
            )
            self.assertEqual(rres["frames_rendered"], 30)
            self.assertEqual(rres["dedup_hits"], 9)
            self.assertEqual(len(rres["outputs"]), 2)
            self.assertTrue(len(events) >= 1)
            self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 2000)
            self.assertTrue(out_webm.is_file() and out_webm.stat().st_size > 1000)

    def test_persistent_session_group_polygon_and_crf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-session-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                host = probe(session=session)
                self.assertEqual(host["protocol_version"], 1)

                # Validation error inside session must NOT kill the warm session
                bad = Composition("bad-s", 320, 180, 30, 10, session=session)
                with bad.sequence(0, 10) as s:
                    s.polygon(points=[(0, 0)], closed=True, fill="#FFFFFF")
                with self.assertRaises(FramexError) as ctx:
                    bad.validate()
                self.assertEqual(ctx.exception.code, "VALIDATION_FAILED")
                self.assertTrue(any(d.code == "TOO_FEW_POINTS" for d in ctx.exception.diagnostics))

                # Session stays alive for subsequent polygon + group + cached layer + CRF render
                comp = Composition("SessionScene", 640, 360, 30, 20, background="#0B1120", session=session)
                with comp.sequence(0, 20) as s:
                    with s.group(
                        x=anim.interpolate([0, 19], [20, 200], easing=Easing.expo_out),
                        y=40,
                    ) as g:
                        g.rect(cache_key="grp-card", width=220, height=120, radius=16, fill="#1E293B")
                        g.polygon(
                            points=[(20, 90), (60, 25), (100, 90)],
                            closed=True,
                            fill="#38BDF8",
                        )
                        g.text(
                            text=anim.string_samples([f"Step {i}" for i in range(20)]),
                            x=115,
                            y=42,
                            font_size=24,
                            color="#F8FAFC",
                        )

                comp.validate()
                st = comp.still(tmp / "s_still.png", frame=10)
                self.assertEqual(st["width"], 640)
                gr = comp.grid(tmp / "s_grid.png", [0, 6, 12, 19], cols=2)
                self.assertEqual(gr["frames"], 4)
                out_crf = tmp / "crf_out.mp4"
                res = comp.render(
                    [{"path": out_crf, "codec": "h264", "encoder": "auto", "crf": 23}],
                    backend="auto",
                )
                self.assertEqual(res["frames_rendered"], 20)
                self.assertTrue(out_crf.is_file() and out_crf.stat().st_size > 1500)

    def test_p0_25d_matte_sequence_sksl_and_trim_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-p0-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                # Generate 2 PNG frames via still() for sprite/sequence inputs
                p1 = tmp / "f_001.png"
                p2 = tmp / "f_002.png"
                Composition("s1", 64, 64, 30, 2, background="#EF4444", session=session).still(p1, frame=0)
                Composition("s2", 64, 64, 30, 2, background="#22C55E", session=session).still(p2, frame=0)

                # Fail-closed SkSL compile error check
                bad = Composition("bad-sksl", 320, 180, 30, 6, session=session)
                with bad.sequence(0, 6) as s:
                    s.rect(width=100, height=100, fill="#FFFFFF", shader={"sksl": "invalid {{ sksl"})
                with self.assertRaises(FramexError) as ctx:
                    bad.validate()
                self.assertTrue(any(d.code == "SKSL_COMPILE_ERROR" for d in ctx.exception.diagnostics))

                comp = (
                    Composition("PyP0Showcase", 640, 360, 30, 12, background="#090F1D", session=session)
                    .image("sheet", p1)
                    .image_sequence("frames", path_template=tmp / "f_%03d.png", start_number=1, count=2)
                )
                with comp.sequence(0, 12) as s:
                    s.rect(
                        x=40,
                        y=40,
                        width=200,
                        height=120,
                        radius=16,
                        anchor_x=100,
                        anchor_y=60,
                        perspective=600,
                        rotate_y=anim.interpolate([0, 11], [-25, 25]),
                        skew_x=6,
                        fill={
                            "linear": {
                                "x0": 0,
                                "y0": 0,
                                "x1": anim.interpolate([0, 11], [100, 200]),
                                "y1": 120,
                                "stops": [(0.0, "#38BDF8"), (1.0, "#6366F1")],
                            }
                        },
                        outline={"width": 3, "color": "#FFFFFF"},
                        color_adjust={"contrast": 1.1, "saturation": 1.15},
                        shadow={"offset_x": anim.interpolate([0, 11], [-8, 8]), "offset_y": 10, "blur": 16, "color": "rgba(0,0,0,0.45)"},
                        shader={
                            "sksl": "uniform shader image; uniform float u_tint; half4 main(float2 p) { half4 c = image.eval(p); return half4(c.r, c.g, clamp(c.b + u_tint * c.a, 0.0, 1.0), c.a); }",
                            "uniforms": {"u_tint": anim.interpolate([0, 11], [0.0, 0.25])},
                        },
                    )
                    s.rect(
                        width=240,
                        height=140,
                        corner_pin={"dst": [(340, 30), (590, 50), (610, 190), (320, 170)]},
                        clip={"kind": "circle", "cx": 120, "cy": 70, "radius": anim.interpolate([0, 11], [10, 45]), "invert": True},
                        matte={"mode": "luma", "build": lambda m: m.rect(width=240, height=140, fill="#FFFFFF")},
                        fill={"image": {"asset_id": "sheet", "tile_x": "repeat", "tile_y": "repeat", "scale_x": 0.5, "scale_y": 0.5}},
                    )
                    s.image(
                        asset_id="sheet",
                        x=40,
                        y=220,
                        width=100,
                        height=100,
                        sprite_sheet={"cols": 2, "rows": 2, "cell_index": lambda f: f % 4},
                    )
                    s.image_sequence(asset_id="frames", x=160, y=220, width=100, height=100, overflow="loop")
                    s.path(
                        d=lambda f: f"M 300 {250 + f * 2} L 600 {250 - f * 2}",
                        trim_start=0.0,
                        trim_end=anim.interpolate([0, 11], [0.2, 1.0]),
                        stroke={"color": "#34D399", "width": 6, "dash": [14, 10], "dash_offset": anim.interpolate([0, 11], [0, 48])},
                    )
                    s.polygon(
                        points=[(300, 310), (anim.interpolate([0, 11], [420, 480]), 280), (600, 310)],
                        closed=False,
                        trim_end=anim.interpolate([0, 11], [0.3, 1.0]),
                        stroke={"color": "#F59E0B", "width": 4},
                    )

                comp.validate()
                out_mp4 = tmp / "p0_py.mp4"
                res = comp.render(
                    [{"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"}],
                    backend="auto",
                )
                self.assertEqual(res["frames_rendered"], 12)
                self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 1500)

    def test_p1_mesh_warp_lottie_camera_motion_blur_and_audio_dsp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-p1-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                tex_path = tmp / "tex.png"
                Composition("tex", 64, 64, 30, 2, background="#38BDF8", session=session).still(tex_path, frame=0)
                wav_path = tmp / "tone.wav"
                write_sine_wav(wav_path, 1.0, 48000)

                lottie_path = tmp / "slide.json"
                lottie_path.write_text(
                    json.dumps(
                        {
                            "v": "5.5.2",
                            "fr": 30,
                            "ip": 0,
                            "op": 30,
                            "w": 160,
                            "h": 160,
                            "nm": "py_lot",
                            "ddd": 0,
                            "assets": [],
                            "layers": [
                                {
                                    "ddd": 0,
                                    "ind": 1,
                                    "ty": 4,
                                    "nm": "box",
                                    "sr": 1,
                                    "ks": {
                                        "o": {"a": 0, "k": 100},
                                        "r": {"a": 0, "k": 0},
                                        "p": {
                                            "a": 1,
                                            "k": [
                                                {"t": 0, "s": [30, 80, 0], "e": [130, 80, 0], "i": {"x": 1, "y": 1}, "o": {"x": 0, "y": 0}},
                                                {"t": 29, "s": [130, 80, 0]},
                                            ],
                                        },
                                        "a": {"a": 0, "k": [0, 0, 0]},
                                        "s": {"a": 0, "k": [100, 100, 100]},
                                    },
                                    "ao": 0,
                                    "shapes": [
                                        {
                                            "ty": "gr",
                                            "it": [
                                                {"ty": "rc", "d": 1, "s": {"a": 0, "k": [36, 36]}, "p": {"a": 0, "k": [0, 0]}, "r": {"a": 0, "k": 4}},
                                                {"ty": "fl", "c": {"a": 0, "k": [0.98, 0.45, 0.08, 1]}, "o": {"a": 0, "k": 100}},
                                                {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}},
                                            ],
                                        }
                                    ],
                                    "ip": 0,
                                    "op": 30,
                                    "st": 0,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

                bad_lottie = tmp / "bad.json"
                bad_lottie.write_text("{ broken lottie }", encoding="utf-8")
                bad_comp = Composition("bad-lot", 320, 180, 30, 6, session=session).lottie("bad", bad_lottie)
                with self.assertRaises(FramexError) as ctx:
                    bad_comp.validate()
                self.assertTrue(any(d.code == "INVALID_LOTTIE_ASSET" for d in ctx.exception.diagnostics))

                comp = (
                    Composition("PyP1Showcase", 640, 360, 30, 12, background="#0B1120", session=session)
                    .image("tex", tex_path)
                    .lottie("badge", lottie_path)
                    .camera(
                        x=anim.interpolate([0, 11], [-20, 20]),
                        zoom=anim.interpolate([0, 11], [1.0, 1.15]),
                        rotate_y=anim.interpolate([0, 11], [-6, 6]),
                        perspective=900,
                    )
                    .motion_blur(samples=6, shutter_angle=180.0, shutter_phase=-90.0)
                    .audio(
                        wav_path,
                        volume=anim.interpolate([0, 6, 11], [0.9, 0.2, 0.8]),
                        pan=anim.interpolate([0, 11], [-1.0, 1.0]),
                        lowpass_hz=anim.interpolate([0, 11], [500, 6000]),
                        highpass_hz=100,
                    )
                )
                with comp.sequence(0, 12) as s:
                    s.mesh_warp(
                        asset_id="tex",
                        mesh={
                            "mode": "coons_patch",
                            "cubics": [
                                (40, 40),
                                (120, anim.interpolate([0, 11], [10, 90])),
                                (200, anim.interpolate([0, 11], [90, 10])),
                                (280, 40),
                                (280, 90),
                                (280, 140),
                                (280, 190),
                                (200, 190),
                                (120, 190),
                                (40, 190),
                                (40, 140),
                                (40, 90),
                            ],
                        },
                    )
                    s.mesh_warp(
                        fill="#EC4899",
                        mesh={
                            "mode": "grid",
                            "cols": 2,
                            "rows": 2,
                            "points": [
                                (340, 40), (460, 40), (580, 40),
                                (340, 115), (anim.interpolate([0, 11], [430, 510]), 115), (580, 115),
                                (340, 190), (460, 190), (580, 190),
                            ],
                        },
                    )
                    s.lottie(asset_id="badge", x=240, y=200, width=140, height=140, overflow="loop")
                    s.rect(
                        x=anim.interpolate([0, 11], [40, 560]),
                        y=310,
                        width=40,
                        height=24,
                        fill="#FACC15",
                        motion_blur=True,
                    )

                comp.validate()
                out_mp4 = tmp / "p1_py.mp4"
                res = comp.render(
                    [{"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"}],
                    backend="auto",
                )
                self.assertEqual(res["frames_rendered"], 12)
                self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 2000)

    def test_multiplane_25d_preserve3d_dof_and_light25d(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-25d-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                comp = (
                    Composition("PyMultiplane25d", 640, 360, 30, 10, background="#090F1D", session=session)
                    .preserve_3d(True)
                    .light_25d(direction=(-0.4, -0.6, 1.0), ambient=0.65, diffuse=0.45)
                    .camera(x=anim.interpolate([0, 9], [-20, 20]), perspective=800, focus_z=0, aperture=0.01)
                )
                with comp.sequence(0, 10) as s:
                    s.rect(
                        x=250,
                        y=80,
                        z=-80,
                        width=140,
                        height=180,
                        anchor_x=70,
                        anchor_y=90,
                        rotate_y=anim.interpolate([0, 9], [0, 180]),
                        backface_culling=True,
                        fill="#22C55E",
                    )
                    s.rect(
                        x=250,
                        y=80,
                        z=-80,
                        width=140,
                        height=180,
                        anchor_x=70,
                        anchor_y=90,
                        rotate_y=anim.interpolate([0, 9], [180, 360]),
                        backface_culling=True,
                        fill="#EC4899",
                    )
                comp.validate()
                out_mp4 = tmp / "py_25d.mp4"
                res = comp.render(
                    [{"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"}]
                )
                self.assertEqual(res["frames_rendered"], 10)
                self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 1000)

    def test_m1_taffy_layout_text_extras_measure_fit_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-m1-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                m = framex.measure_text(
                    "Framex Native Taffy Layout Engine Headline",
                    font_size=28,
                    font_weight=700,
                    max_width=160,
                    session=session,
                )
                self.assertGreaterEqual(m["line_count"], 2)
                self.assertGreater(m["height"], 40.0)

                fitted = framex.fit_text(
                    "Auto-Fit Hero Headline",
                    target_width=220.0,
                    min_font_size=10.0,
                    max_font_size=96.0,
                    font_weight=700,
                    session=session,
                )
                self.assertTrue(fitted["fits"])
                self.assertLessEqual(fitted["metrics"]["max_intrinsic_width"], 220.5)

                comp = Composition("PyM1Layout", 640, 360, 30, 8, background="#0F172A", session=session)
                with comp.sequence(0, 8) as s:
                    with s.flex(
                        id="root_flex",
                        x=24,
                        y=24,
                        width=592,
                        height=312,
                        direction="column",
                        padding=(16, 20),
                        gap=14,
                        radius=16,
                        fill="#1E293B",
                    ) as f:
                        f.text(
                            id="hero_title",
                            text="Auto-Fit Hero Headline",
                            font_size=fitted["font_size"],
                            font_weight=700,
                            italic=True,
                            decoration="underline",
                            color="#0F172A",
                            background_color="#FACC15",
                        )
                        with f.grid(
                            id="kpi_grid",
                            width="100%",
                            columns="repeat(2, 1fr)",
                            rows="1fr 1fr",
                            gap=12,
                            layout={"flex_grow": 1},
                        ) as g:
                            g.rect(id="card_span", fill="#38BDF8", radius=10, layout={"grid_column": "1 / span 2"})
                            g.rect(id="card_l", fill="#22C55E", radius=10)
                            g.rect(id="card_r", fill="#EC4899", radius=10)

                comp.validate()
                report = comp.inspect_layout([0])
                nodes = {n["id"]: n for n in report["frames"][0]["nodes"]}
                self.assertGreater(nodes["card_span"]["width"], nodes["card_l"]["width"] * 1.8)
                self.assertGreater(nodes["card_r"]["x"], nodes["card_l"]["x"] + nodes["card_l"]["width"] + 10.0)
                self.assertEqual(len(report["frames"][0]["warnings"]), 0)

                still_out = tmp / "py_m1_layout.png"
                st = comp.still(still_out, frame=0)
                self.assertTrue(still_out.is_file() and st["bytes"] > 1500)

                bad_comp = Composition("PyM1Diag", 320, 180, 30, 4, background="#000000", session=session)
                with bad_comp.sequence(0, 4) as s:
                    s.text(
                        id="trunc_lbl",
                        x=10,
                        y=10,
                        text="Very Long Headline That Exceeds Single Line Max Lines",
                        max_width=120,
                        font_size=24,
                        max_lines=1,
                        ellipsis="...",
                    )
                    with s.flex(id="tiny_box", x=10, y=60, width=80, height=40) as f:
                        f.rect(id="big_child", width=120, height=60, fill="#FFF", layout={"flex_shrink": 0})
                    s.rect(id="off_rect", x=300, y=10, width=60, height=30, fill="#F00")
                diag_rep = bad_comp.inspect_layout([0])
                codes = {w["code"] for w in diag_rep["frames"][0]["warnings"]}
                self.assertIn("TEXT_TRUNCATED", codes)
                self.assertIn("CONTENT_OVERFLOW", codes)
                self.assertIn("OUT_OF_CANVAS", codes)

    def test_m2_series_transitions_glass_motion_path_and_gif_webp_io(self) -> None:
        from framex import Transition

        with tempfile.TemporaryDirectory(prefix="framex-py-m2-") as td:
            tmp = Path(td)
            wav_path = tmp / "tone.wav"
            write_sine_wav(wav_path, 1.5)

            with FramexSession() as session:
                # 1. series cursor accumulation with offsets + per-scene audio
                ser = Composition("PyM2Series", 160, 100, 10, 30, background="#000", session=session).series(
                    [
                        {
                            "duration": 10,
                            "audio": {"path": wav_path},
                            "build": lambda s: s.rect(id="s0", width=40, height=40, fill="#F00"),
                        },
                        {
                            "duration": 10,
                            "offset": -2,
                            "audio": {"path": wav_path},
                            "build": lambda s: s.rect(id="s1", width=40, height=40, fill="#0F0"),
                        },
                        {
                            "duration": 10,
                            "offset": 2,
                            "build": lambda s: s.rect(id="s2", width=40, height=40, fill="#00F"),
                        },
                    ]
                )
                ser_doc = ser.to_scene_document()
                self.assertEqual(ser_doc["layers"][0]["from"], 0)
                self.assertEqual(ser_doc["layers"][1]["from"], 8)
                self.assertEqual(ser_doc["layers"][2]["from"], 20)
                self.assertEqual(ser_doc["audio_tracks"][1]["start_frame"], 8)

                # 2. transition_series (all 6 transitions + audio crossfade) + backdrop_blur +
                #    per-corner radius + gradient stroke + motion_path + multi-output MP4/GIF/WebP
                def _build_sc1(s: Any) -> None:
                    s.rect(x=10, y=10, width=110, height=140, fill="#EF4444")
                    s.rect(x=120, y=10, width=110, height=140, fill="#3B82F6")
                    s.rect(
                        id="glass_card",
                        x=60,
                        y=35,
                        width=120,
                        height=90,
                        radius=(28, 0, 28, 0),
                        backdrop_blur=12,
                        fill="rgba(255,255,255,0.22)",
                        stroke={
                            "width": 4,
                            "fill": {
                                "linear": {
                                    "x0": 0,
                                    "y0": 0,
                                    "x1": 120,
                                    "y1": 0,
                                    "stops": [(0, "#FDE047"), (1, "#EC4899")],
                                }
                            },
                        },
                    )

                def _build_sc2(s: Any) -> None:
                    s.rect(
                        x=10,
                        y=10,
                        width=220,
                        height=140,
                        fill="#10B981",
                        radius={"top_left": 20, "bottom_right": 20},
                    )
                    s.rect(
                        id="mp_dot",
                        width=24,
                        height=10,
                        anchor_x=12,
                        anchor_y=5,
                        motion_path={
                            "d": "M 30 30 Q 120 140 210 30",
                            "progress": anim.interpolate([0, 9], [0, 1]),
                            "auto_rotate": True,
                        },
                        fill="#FACC15",
                    )

                comp = Composition("PyM2Transitions", 240, 160, 10, 46, background=None, session=session).transition_series(
                    [
                        {
                            "id": "sc1",
                            "duration": 10,
                            "audio": {"path": wav_path, "volume": 0.5},
                            "transition": Transition.fade(4),
                            "build": _build_sc1,
                        },
                        {
                            "id": "sc2",
                            "duration": 10,
                            "audio": {"path": wav_path, "volume": 0.5},
                            "transition": Transition.slide(4, "from_right"),
                            "build": _build_sc2,
                        },
                        {
                            "id": "sc3",
                            "duration": 10,
                            "transition": Transition.wipe(4, "from_left"),
                            "build": lambda s: s.rect(x=10, y=10, width=220, height=140, fill="#6366F1"),
                        },
                        {
                            "id": "sc4",
                            "duration": 10,
                            "transition": Transition.flip(4, "from_right"),
                            "build": lambda s: s.rect(x=10, y=10, width=220, height=140, fill="#F59E0B"),
                        },
                        {
                            "id": "sc5",
                            "duration": 10,
                            "transition": Transition.clock_wipe(4),
                            "build": lambda s: s.rect(x=10, y=10, width=220, height=140, fill="#EC4899"),
                        },
                        {
                            "id": "sc6",
                            "duration": 10,
                            "transition": Transition.zoom(4),
                            "build": lambda s: s.rect(x=10, y=10, width=220, height=140, fill="#14B8A6"),
                        },
                        {
                            "id": "sc7",
                            "duration": 10,
                            "build": lambda s: s.rect(x=10, y=10, width=220, height=140, fill="#8B5CF6"),
                        },
                    ]
                )
                doc = comp.to_scene_document()
                self.assertEqual(len(doc["audio_tracks"]), 2)
                self.assertAlmostEqual(doc["audio_tracks"][0]["fade_out_sec"], 0.4, places=5)
                self.assertEqual(doc["audio_tracks"][1]["start_frame"], 6)
                self.assertAlmostEqual(doc["audio_tracks"][1]["fade_in_sec"], 0.4, places=5)
                self.assertAlmostEqual(doc["audio_tracks"][1]["fade_out_sec"], 0.4, places=5)

                comp.validate()
                out_mp4 = tmp / "py_m2.mp4"
                out_gif = tmp / "py_m2.gif"
                out_webp = tmp / "py_m2.webp"
                res = comp.render(
                    [
                        {"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"},
                        {"path": out_gif, "codec": "gif", "alpha": True},
                        {"path": out_webp, "codec": "webp", "alpha": True, "crf": 15},
                    ],
                    backend="cpu",
                )
                self.assertEqual(res["frames_rendered"], 46)
                self.assertEqual(len(res["outputs"]), 3)
                self.assertTrue(out_gif.read_bytes().startswith(b"GIF89a"))
                wb = out_webp.read_bytes()
                self.assertTrue(wb[:4] == b"RIFF" and wb[8:12] == b"WEBP")
                self.assertGreater(out_mp4.stat().st_size, 1000)

                # 3. Roundtrip animated GIF + WebP back as Image layers
                replay = (
                    Composition("PyM2Replay", 240, 160, 10, 10, background="#0F172A", session=session)
                    .image("in_gif", out_gif)
                    .image("in_webp", out_webp)
                )
                with replay.sequence(0, 10) as s:
                    s.image(asset_id="in_gif", width=120, height=160, trim_start_sec=0.1, playback_rate=1.0, overflow="loop")
                    s.image(asset_id="in_webp", x=120, width=120, height=160, overflow="loop")
                replay.validate()
                st_out = tmp / "py_replay.png"
                st = replay.still(st_out, frame=5)
                self.assertTrue(st_out.is_file() and st["bytes"] > 800)

    def test_m3_media_audio_captions_highlight_presets_and_preview(self) -> None:
        import urllib.request

        with tempfile.TemporaryDirectory(prefix="framex-py-m3-") as td:
            tmp = Path(td)

            # 0. Heckbert Nice Numbers & Fritsch-Carlson Monotone Cubic Spline
            axis = framex.heckbert_nice_ticks(0, 87, 5)
            self.assertEqual(axis["min"], 0)
            self.assertEqual(axis["step"], 20)
            spline = framex.monotone_cubic_svg_path([(0, 100), (50, 100), (100, 0), (150, 0)])
            self.assertTrue(spline.startswith("M 0.00 100.00 C ") and "150.00 0.00" in spline)

            wav_path = tmp / "tone.wav"
            write_sine_wav(wav_path, 1.0)

            with FramexSession() as session:
                # 1. inspect_media + analyze_audio
                wav_info = framex.inspect_media(wav_path, session=session)
                self.assertEqual(wav_info["media_type"], "audio")
                self.assertEqual(wav_info["audio"]["sample_rate"], 44100)  # type: ignore[index]

                analysis = framex.analyze_audio(wav_path, fps=10, num_bands=16, smoothing=0.0, session=session)
                self.assertEqual(analysis["total_frames"], 10)
                self.assertEqual(len(analysis["bands"][5]), 16)
                self.assertGreater(analysis["rms"][5], 0.15)

                # 2. parse_captions (WebVTT inline karaoke timestamps)
                vtt = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nFramex <00:00:00.300>renders <00:00:00.650>fast\n"
                caps = framex.parse_captions(content=vtt, format="auto", session=session)
                self.assertEqual(caps["format"], "vtt")
                self.assertEqual(len(caps["cues"][0]["words"]), 3)

                # 3. highlight_code (Python + Dracula)
                hl = framex.highlight_code("def render(fps: int = 60) -> int:\n    return fps * 2\n", language="py", theme="Dracula", session=session)
                self.assertEqual(hl["language"], "Python")
                self.assertEqual(hl["theme"], "Dracula")
                self.assertEqual(hl["line_count"], 2)
                self.assertGreaterEqual(len(hl["lines"][0]["tokens"]), 3)

                # 4. Compose ALL 4 presets (code_block, chart, audio_visualizer, captions) + audio
                comp = (
                    Composition("PyM3Dashboard", 640, 360, 10, 10, background="#0B1120", session=session)
                    .audio(wav_path, start_frame=0, duration_sec=1.0, volume=0.4)
                )
                with comp.sequence(0, 10) as s:
                    s.code_block(hl, id="code_card", x=16, y=16, width=300, title="render.py", highlight_lines=[1], reveal_mode="lines")
                    s.chart(
                        id="bar_chart",
                        type="bar",
                        x=332,
                        y=16,
                        width=292,
                        height=156,
                        title="FPS",
                        background="#111827",
                        data=[
                            {"label": "M1", "value": 34},
                            {"label": "M2", "value": 50},
                            {"label": "M3", "value": 60},
                        ],
                    )
                    s.chart(
                        id="hbar_chart",
                        type="horizontal_bar",
                        x=16,
                        y=184,
                        width=220,
                        height=112,
                        data=[{"label": "CPU", "value": 50}, {"label": "GPU", "value": 95}],
                    )
                    s.audio_visualizer(analysis, id="eq_bars", style="bars", x=252, y=188, width=180, height=96, bar_count=16, fill="#22C55E")
                    s.audio_visualizer(analysis, id="eq_wave", style="waveform", x=444, y=188, width=176, height=96, bar_count=20, fill="#F59E0B")
                    s.captions(caps, id="sub", mode="karaoke", x=40, y=304, width=560, font_size=22, box_fill="rgba(15,23,42,0.8)")

                comp.validate()
                out_mp4 = tmp / "m3_py.mp4"
                res = comp.render(
                    [{"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"}],
                    backend="cpu",
                )
                self.assertEqual(res["frames_rendered"], 10)
                mp4_info = framex.inspect_media(out_mp4, session=session)
                self.assertEqual(mp4_info["media_type"], "video")
                self.assertEqual(mp4_info["video"]["width"], 640)  # type: ignore[index]

                # 5. Live localhost interactive Studio preview() server E2E
                with comp.preview(port=0, scale=0.5, backend="cpu") as srv:
                    self.assertGreater(srv.port, 0)
                    self.assertTrue(srv.has_audio)
                    with urllib.request.urlopen(f"{srv.url}/", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        self.assertIn("framex Studio", r.read().decode("utf-8"))
                    with urllib.request.urlopen(f"{srv.url}/api/meta", timeout=5) as r:
                        meta = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(meta["scene_id"], "PyM3Dashboard")
                    with urllib.request.urlopen(f"{srv.url}/api/frame/4?scale=0.5", timeout=5) as r:
                        png_bytes = r.read()
                        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                    with urllib.request.urlopen(f"{srv.url}/api/layout/4", timeout=5) as r:
                        lay = json.loads(r.read().decode("utf-8"))
                        self.assertGreater(len(lay["frames"][0]["nodes"]), 0)
                    with urllib.request.urlopen(f"{srv.url}/api/audio", timeout=5) as r:
                        wav_bytes = r.read()
                        self.assertTrue(wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE")

    def test_m4_session_recovery_stderr_drain_and_code_block_edge_durations(self) -> None:
        import os
        from framex._runtime import _StderrDrain

        # 1. _StderrDrain handles >256 KiB stderr without pipe deadlock and bounds stored tail
        r_fd, w_fd = os.pipe()
        with os.fdopen(r_fd, "rb") as r_stream:
            drain = _StderrDrain(r_stream)
            payload = (b"X" * 1023 + b"\n") * 260
            with os.fdopen(w_fd, "wb") as w_stream:
                w_stream.write(payload)
            drain.join(timeout=3.0)
            drained = drain.text()
            self.assertGreater(len(drained), 32_000)
            self.assertLessEqual(len(drained.encode("utf-8")), 65_536)

        with tempfile.TemporaryDirectory(prefix="framex-py-m4-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                # 2. Exception in on_progress must reset session cleanly without poisoning next call
                comp15 = Composition("PyM4Abort", 64, 64, 30, 15, background="#000000", session=session)
                with comp15.sequence(0, 15) as s:
                    s.rect(x=0, y=0, width=32, height=32, fill="#38BDF8")

                def _boom(_ev: Any) -> None:
                    raise ValueError("user callback boom")

                with self.assertRaisesRegex(ValueError, "user callback boom"):
                    comp15.render(
                        [{"path": tmp / "abort.mp4", "codec": "h264", "encoder": "software", "preset": "ultrafast"}],
                        backend="cpu",
                        on_progress=_boom,
                    )
                host = probe(session=session)
                self.assertIn("engine_version", host)

                # 3. code_block reveal_mode="lines" / "typewriter" works on 1-frame and 3-frame scenes
                hl = framex.highlight_code("a = 1\nb = 2\nc = 3\n", language="py", session=session)
                for n_frames in (1, 3):
                    for mode in ("lines", "typewriter"):
                        cb_comp = Composition(
                            f"PyM4Code_{n_frames}_{mode}",
                            320,
                            180,
                            30,
                            n_frames,
                            background="#0B1120",
                            session=session,
                        )
                        with cb_comp.sequence(0, n_frames) as s:
                            s.code_block(
                                hl,
                                x=10,
                                y=10,
                                width=300,
                                reveal_mode=mode,
                                reveal_duration_frames=50,
                            )
                        val = cb_comp.validate()
                        self.assertTrue(val["valid"], val)
                        st = cb_comp.still(tmp / f"cb_{n_frames}_{mode}.png", frame=0)
                        self.assertGreater(st["bytes"], 500)

    def test_m5a_hardening_and_cancellation(self) -> None:
        import os
        import threading
        import urllib.request
        from framex._runtime import _resolve_engine_binary
        from framex.composition import _to_anim_num

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Missing explicit _FRAMEX_ENGINE_PATH must fail closed
            prev_env = os.environ.get("_FRAMEX_ENGINE_PATH")
            os.environ["_FRAMEX_ENGINE_PATH"] = str(tmp / "nonexistent-runtime")
            try:
                with self.assertRaises(FramexError) as ctx:
                    _resolve_engine_binary()
                self.assertEqual(ctx.exception.code, "ENGINE_NOT_FOUND")
            finally:
                if prev_env is None:
                    os.environ.pop("_FRAMEX_ENGINE_PATH", None)
                else:
                    os.environ["_FRAMEX_ENGINE_PATH"] = prev_env

            # 2. sub_sequence returns parent even when dur=0; bool rejected; parse_color clamped; invalid transition dir
            comp = Composition("PyM5A", 320, 180, 30, 60, background="#0F172A")
            with comp.sequence(0, 10) as seq:
                ret = seq.sub_sequence(10, 0, lambda sub: sub.rect(width=10, height=10))
                self.assertIs(ret, seq)

            with self.assertRaises(TypeError):
                _to_anim_num(True, 0.0, 10)

            self.assertEqual(framex.parse_color("rgba(300, -5, 128, 1.5)"), {"r": 255, "g": 0, "b": 128, "a": 255})
            self.assertEqual(framex.parse_color({"r": -1, "g": 260, "b": 42, "a": 999}), {"r": 0, "g": 255, "b": 42, "a": 255})

            with self.assertRaises(ValueError):
                Composition("BadDir", 320, 180, 30, 60).transition_series(
                    [
                        {"duration": 30, "build": lambda s: s.rect(width=10, height=10), "transition": {"kind": "slide", "duration": 5, "direction": "diagonal"}},
                        {"duration": 30, "build": lambda s: s.rect(width=10, height=10)},
                    ]
                )

            # 3. Pre-set & in-flight cancel_event, timeout, and session recovery
            with FramexSession() as session:
                pre_ev = threading.Event()
                pre_ev.set()
                with self.assertRaises(FramexError) as ctx_pre:
                    probe(session=session, cancel_event=pre_ev)
                self.assertEqual(ctx_pre.exception.code, "ABORTED")

                heavy = Composition("PyM5ACancel", 960, 540, 30, 120, background="#0F172A", session=session).motion_blur(
                    samples=6
                )
                with heavy.sequence(0, 120) as s:
                    s.rect(
                        x=anim.interpolate([0, 119], [20, 600]),
                        y=40,
                        width=300,
                        height=200,
                        fill="#38BDF8",
                        blur=18,
                    )

                ev = threading.Event()
                with self.assertRaises(FramexError) as ctx_abort:
                    heavy.render(
                        [{"path": str(tmp / "abort.mp4"), "codec": "h264", "encoder": "software", "preset": "slow"}],
                        backend="cpu",
                        workers=1,
                        chunks=1,
                        cancel_event=ev,
                        on_progress=lambda _p: ev.set(),
                    )
                self.assertEqual(ctx_abort.exception.code, "ABORTED")

                with self.assertRaises(FramexError) as ctx_to:
                    heavy.render(
                        [{"path": str(tmp / "timeout.mp4"), "codec": "h264", "encoder": "software", "preset": "slow"}],
                        backend="cpu",
                        workers=1,
                        chunks=1,
                        timeout=0.001,
                    )
                self.assertEqual(ctx_to.exception.code, "TIMEOUT")

                recovered = probe(session=session)
                self.assertEqual(recovered["engine_version"], "0.3.0")

                # 4. PreviewHandle.close() shuts down cleanly using X-Framex-Token
                prev_comp = Composition("PyM5APrev", 320, 180, 30, 10, background="#0F172A", session=session)
                with prev_comp.sequence(0, 10) as s:
                    s.rect(x=20, y=20, width=100, height=60, fill="#38BDF8")
                with prev_comp.preview(host="127.0.0.1", port=0, scale=0.25, backend="cpu") as prev:
                    with urllib.request.urlopen(f"{prev.url}/api/meta", timeout=2.0) as resp:
                        self.assertEqual(resp.status, 200)

    def test_m5b_schema_doctor_from_doc_validate_still_bytes_compare_async_and_templates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-m5b-") as td:
            tmp = Path(td)
            with FramexSession() as session:
                # 1. Live scene_schema matches schemas/scene-document.schema.json
                live_schema = framex.scene_schema(session=session)
                self.assertEqual(live_schema.get("title"), "SceneDocument")
                schema_file = Path(__file__).resolve().parents[3] / "schemas" / "scene-document.schema.json"
                committed = json.loads(schema_file.read_text(encoding="utf-8"))
                self.assertEqual(live_schema, committed)

                # 2. doctor() checks native binary, probe, and ffmpeg encoders
                doc_report = framex.doctor(session=session)
                self.assertTrue(doc_report["ok"])
                self.assertEqual(doc_report["engine_version"], "0.3.0")
                self.assertTrue(doc_report["ffmpeg_ok"])
                self.assertIsNotNone(doc_report["binary_path"])
                self.assertTrue(any(c["name"] == "native_binary" and c["ok"] for c in doc_report["checks"]))

                # 3. from_scene_document deep-clones and prevents layer_<n> collisions across nested trees
                seed = Composition("SeedPy", 320, 180, 30, 30, background="#0F172A")
                with seed.sequence(0, 30) as s:
                    with s.group() as g:
                        g.rect(id="layer_12", width=80, height=40, fill="#38BDF8")
                raw_doc = seed.to_scene_document()

                imported = Composition.from_scene_document(raw_doc, session=session)
                with imported.sequence(0, 30) as s:
                    s.circle(x=100, y=80, radius=20, fill="#A855F7")
                imported_doc = imported.to_scene_document()
                self.assertEqual(len(raw_doc["layers"]), 1)
                self.assertEqual(len(imported_doc["layers"]), 2)
                self.assertEqual(imported_doc["layers"][1]["id"], "layer_13")

                # 4. validate(raise_on_error=False) returns dict diagnostics cleanly
                bad = Composition("InvalidPy", 320, 180, 30, 10, session=session)
                with bad.sequence(0, 10) as s:
                    s.image(asset_id="missing_img", width=40, height=40)
                with self.assertRaises(FramexError) as ctx_v:
                    bad.validate()
                self.assertEqual(ctx_v.exception.code, "VALIDATION_FAILED")

                val_report = bad.validate(raise_on_error=False)
                self.assertFalse(val_report["valid"])
                self.assertGreater(len(val_report["diagnostics"]), 0)
                self.assertIsInstance(val_report["diagnostics"][0], dict)
                self.assertIn("code", val_report["diagnostics"][0])

                # 5. still_bytes & compare_images (identical + diff + heatmap)
                comp_a = Composition("PyDiffA", 320, 180, 30, 10, background="#0F172A", session=session)
                with comp_a.sequence(0, 10) as s:
                    s.rect(x=40, y=40, width=120, height=80, radius=12, fill="#38BDF8")
                comp_b = Composition("PyDiffB", 320, 180, 30, 10, background="#0F172A", session=session)
                with comp_b.sequence(0, 10) as s:
                    s.rect(x=40, y=40, width=120, height=80, radius=12, fill="#F43F5E")

                sb = comp_a.still_bytes(frame=0, scale=1.0, backend="cpu")
                self.assertEqual(sb["width"], 320)
                self.assertEqual(sb["height"], 180)
                self.assertTrue(sb["png"].startswith(b"\x89PNG\r\n\x1a\n"))

                png_a = tmp / "a.png"
                png_b = tmp / "b.png"
                diff_png = tmp / "diff.png"
                comp_a.still(png_a, frame=0, backend="cpu")
                comp_b.still(png_b, frame=0, backend="cpu")

                same = framex.compare_images(png_a, png_a, session=session)
                self.assertTrue(same["identical"])
                self.assertGreaterEqual(same["ssim"], 0.9999)
                self.assertIsNone(same["psnr_db"])

                diff = framex.compare_images(png_a, png_b, diff_output_path=diff_png, session=session)
                self.assertFalse(diff["identical"])
                self.assertLess(diff["ssim"], 0.99)
                self.assertIsNotNone(diff["psnr_db"])
                self.assertGreater(diff["diff_pixel_ratio"], 0.0)
                self.assertTrue(diff_png.exists())

                # 6. All 5 templates list, validate, and render still_bytes
                self.assertEqual(len(framex.list_templates()), 5)
                templates = [
                    framex.build_template(
                        "explainer_slide",
                        title="Framex M5-B",
                        kicker="RELEASE",
                        subtitle="Agent-native rendering SDK",
                        bullets=["Live Schema", "In-Memory PNG", "AsyncIO"],
                        footer="framex 0.3.0",
                        session=session,
                    ),
                    framex.build_template(
                        "code_walkthrough",
                        code='comp = framex.explainer_slide(title="Hi")',
                        language="py",
                        title="Quickstart",
                        highlight_lines=[1],
                        session=session,
                    ),
                    framex.build_template(
                        "metrics_dashboard",
                        title="Render KPIs",
                        kpis=[
                            {"label": "FPS", "value": "142", "delta": "+18%"},
                            {"label": "SSIM", "value": "0.999", "delta": "Exact"},
                        ],
                        chart={
                            "type": "bar",
                            "data": [{"label": "CPU", "value": 42}, {"label": "GPU", "value": 142}],
                        },
                        session=session,
                    ),
                    framex.build_template(
                        "vertical_karaoke",
                        title="Framex Captions",
                        captions_text="1\n00:00:00,000 --> 00:00:02,000\nRender faster in Rust.\n",
                        captions_format="srt",
                        session=session,
                    ),
                    framex.build_template(
                        "lower_third_overlay",
                        name="Framex Studio",
                        role="Rust + Skia Engine",
                        badge="v0.3.0",
                        session=session,
                    ),
                ]
                for tpl in templates:
                    self.assertTrue(tpl.validate()["valid"])
                    tpl_sb = tpl.still_bytes(frame=10, scale=0.25, backend="cpu")
                    self.assertGreater(len(tpl_sb["png"]), 100)

            # 7. AsyncFramexSession + AsyncComposition + async helpers
            async def _run_async_checks() -> None:
                async with framex.AsyncFramexSession() as asess:
                    ap = await framex.async_probe(session=asess)
                    self.assertEqual(ap["engine_version"], "0.3.0")
                    ad = await framex.async_doctor(session=asess)
                    self.assertTrue(ad["ok"])
                    asch = await framex.async_scene_schema(session=asess)
                    self.assertEqual(asch.get("title"), "SceneDocument")

                    acomp = framex.AsyncComposition("PyAsync", 320, 180, 30, 10, background="#0F172A", session=asess)
                    with acomp.sequence(0, 10) as s:
                        s.rect(x=20, y=20, width=120, height=80, radius=10, fill="#38BDF8")
                    avr = await acomp.validate()
                    self.assertTrue(avr["valid"])
                    asb = await acomp.still_bytes(frame=0, scale=1.0, backend="cpu")
                    self.assertTrue(asb["png"].startswith(b"\x89PNG\r\n\x1a\n"))

            asyncio.run(_run_async_checks())


if __name__ == "__main__":
    unittest.main()
