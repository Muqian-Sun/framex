"""End-to-end integration tests for the official Python framex SDK."""

from __future__ import annotations

import inspect
import json
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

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

    def test_phase_ab_25d_multiplane_scene3d_obj_and_project3d(self) -> None:
        with tempfile.TemporaryDirectory(prefix="framex-py-3d-") as td:
            tmp = Path(td)
            obj_path = tmp / "pyramid.obj"
            obj_path.write_text(
                "\n".join(
                    [
                        "v 0.0 1.0 0.0",
                        "v -0.9 -0.6 0.9",
                        "v 0.9 -0.6 0.9",
                        "v 0.0 -0.6 -0.9",
                        "f 1 2 3",
                        "f 1 3 4",
                        "f 1 4 2",
                        "f 2 4 3",
                    ]
                ),
                encoding="utf-8",
            )
            bad_glb = tmp / "corrupt.glb"
            bad_glb.write_bytes(b"glTF\x02\x00\x00\x00\x10\x00\x00\x00bad!")

            center_2d = framex.project_3d(
                (0.0, 0.0, 0.0),
                camera={"position": (0.0, 0.0, 5.0), "target": (0.0, 0.0, 0.0), "fov": 45.0},
                viewport={"width": 640.0, "height": 360.0},
            )
            self.assertTrue(center_2d["visible"])
            self.assertAlmostEqual(center_2d["x"], 320.0, places=3)
            self.assertAlmostEqual(center_2d["y"], 180.0, places=3)

            with FramexSession() as session:
                bad_comp = Composition("bad3d", 320, 180, 30, 5, session=session).model_3d("bad", bad_glb)
                with self.assertRaises(FramexError) as ctx:
                    bad_comp.validate()
                self.assertTrue(any(d.code == "INVALID_MODEL3D_ASSET" for d in ctx.exception.diagnostics))

                comp = (
                    Composition("PyPhaseAB3d", 640, 360, 30, 10, background="#090F1D", session=session)
                    .model_3d("pyr", obj_path)
                    .preserve_3d(True)
                    .light_25d(direction=(-0.4, -0.6, 1.0), ambient=0.65, diffuse=0.45)
                    .camera(x=anim.interpolate([0, 9], [-20, 20]), perspective=800, focus_z=0, aperture=0.01)
                )
                with comp.sequence(0, 10) as s:
                    s.rect(
                        x=40,
                        y=80,
                        z=-80,
                        width=130,
                        height=180,
                        anchor_x=65,
                        anchor_y=90,
                        rotate_y=anim.interpolate([0, 9], [0, 180]),
                        backface_culling=True,
                        fill="#22C55E",
                    )
                    s.scene_3d(
                        x=160,
                        y=0,
                        width=480,
                        height=360,
                        camera={"position": (0.0, 0.5, 4.8), "target": (0.0, 0.0, 0.0), "fov": 42.0},
                        contact_shadow=True,
                        nodes=[
                            {
                                "id": "pyr_node",
                                "kind": "model",
                                "asset_id": "pyr",
                                "rotation": (0.0, anim.interpolate([0, 9], [0.0, 90.0]), 0.0),
                                "material_override": {"base_color": "#38BDF8", "metallic": 0.7, "roughness": 0.25},
                            }
                        ],
                    )
                comp.validate()
                out_mp4 = tmp / "py_3d.mp4"
                res = comp.render(
                    [{"path": out_mp4, "codec": "h264", "encoder": "software", "preset": "ultrafast"}]
                )
                self.assertEqual(res["frames_rendered"], 10)
                self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 2000)


if __name__ == "__main__":
    unittest.main()
