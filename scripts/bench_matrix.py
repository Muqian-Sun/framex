"""Multi-resolution & Agent-workflow benchmark suite for framex (720p / 1080p / 1440p / 4K)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from framex import Composition, Easing, FramexSession, anim, probe, project_3d


def build_standard_scene(
    name: str,
    width: int,
    height: int,
    total_frames: int,
    *,
    dedup_tail: bool = False,
) -> Composition:
    comp = Composition(name, width, height, 30, total_frames, background="#090F1D")
    if dedup_tail:
        hold_from = int(total_frames * 0.8)
        comp.frame_keys(lambda f: "hold" if f >= hold_from else None)
    sx = width / 1920.0
    sy = height / 1080.0
    with comp.sequence(0, total_frames) as s:
        s.rect(
            cache_key="bg-panel",
            x=80 * sx,
            y=80 * sy,
            width=1760 * sx,
            height=920 * sy,
            radius=32 * sx,
            fill={
                "linear": {
                    "x0": 0,
                    "y0": 0,
                    "x1": 1760 * sx,
                    "y1": 920 * sy,
                    "stops": [(0.0, "#0F172A"), (1.0, "#1E293B")],
                }
            },
            stroke={"color": "rgba(56,189,248,0.35)", "width": max(1.0, 2 * sx)},
        )
        s.rect(
            x=anim.interpolate([0, max(1, total_frames - 1)], [140 * sx, 1180 * sx], easing=Easing.expo_out),
            y=anim.spring(from_=420 * sy, to=220 * sy, damping=16, stiffness=170),
            width=520 * sx,
            height=300 * sy,
            radius=24 * sx,
            fill="#38BDF8",
            shadow={"offset_y": 12 * sy, "blur": 24 * sx, "color": "rgba(56,189,248,0.35)"},
        )
        s.text(
            text="framex Multi-Resolution Benchmark · 全画质性能测试",
            x=160 * sx,
            y=150 * sy,
            font_size=52 * sx,
            font_weight=700,
            color="#F8FAFC",
            max_width=1520 * sx,
        )
    return comp


def build_text_heavy_scene(total_frames: int = 150) -> Composition:
    """Typical AI Agent explainer/slide scene: many static CJK+EN text layers, strokes, SVG paths, cached badges."""
    comp = Composition("TextHeavy1080p", 1920, 1080, 30, total_frames, background="#0B1120")
    star_d = "M 50 5 L 61 38 L 96 38 L 68 59 L 79 92 L 50 72 L 21 92 L 32 59 L 4 38 L 39 38 Z"
    with comp.sequence(0, total_frames) as s:
        # Small cached decorative cards (tests tight-bounds cache vs full-canvas 1080p/4K surface)
        for i in range(6):
            s.rect(
                cache_key=f"badge_{i}",
                x=100 + (i % 3) * 580,
                y=260 + (i // 3) * 320,
                width=520,
                height=260,
                radius=24,
                fill="#1E293B",
                stroke={"color": "rgba(56,189,248,0.45)", "width": 2},
                shadow={"offset_y": 8, "blur": 18, "color": "rgba(0,0,0,0.4)"},
            )
            s.path(
                d=star_d,
                x=124 + (i % 3) * 580,
                y=280 + (i // 3) * 320,
                scale_x=0.45,
                scale_y=0.45,
                fill="#38BDF8",
            )
            s.text(
                text=f"核心指标 #{i + 1} · Native Rust + Skia 零浏览器渲染管线分析",
                x=180 + (i % 3) * 580,
                y=288 + (i // 3) * 320,
                font_size=26,
                font_weight=700,
                color="#F8FAFC",
                max_width=410,
                stroke={"color": "#0F172A", "width": 2},
            )
            s.text(
                text="面向 AI Agent 代码生成视频工作流：进程内 FFmpeg 8、SIMD YUV 转换与确定性动画求值。",
                x=130 + (i % 3) * 580,
                y=368 + (i // 3) * 320,
                font_size=21,
                font_weight=400,
                color="#CBD5E1",
                max_width=460,
            )
        # Animated progress header
        s.text(
            text="AI Agent Explainer Video · 1080p Text & Vector Heavy",
            x=100,
            y=anim.spring(from_=110, to=84, damping=18, stiffness=180),
            font_size=54,
            font_weight=700,
            color="#F8FAFC",
            max_width=1720,
            stroke={"color": "#0284C7", "width": 3},
        )
        s.rect(
            x=100,
            y=940,
            width=anim.interpolate([0, total_frames - 1], [60, 1720], easing=Easing.expo_out),
            height=20,
            radius=10,
            fill="#34D399",
        )
    return comp


def build_heavy_blur_scene(width: int, height: int, total_frames: int = 120) -> Composition:
    comp = Composition("HeavyBlur", width, height, 30, total_frames, background="#060913")
    sx = width / 1920.0
    sy = height / 1080.0
    with comp.sequence(0, total_frames) as s:
        s.circle(
            x=anim.interpolate([0, total_frames - 1], [400 * sx, 1500 * sx], easing=Easing.cubic_in_out),
            y=480 * sy,
            radius=280 * sx,
            fill="#38BDF8",
            blur=48 * sx,
            opacity=0.85,
        )
        s.circle(
            x=anim.interpolate([0, total_frames - 1], [1500 * sx, 420 * sx], easing=Easing.cubic_in_out),
            y=600 * sy,
            radius=260 * sx,
            fill="#A855F7",
            blur=56 * sx,
            opacity=0.8,
        )
        s.rect(
            x=240 * sx,
            y=200 * sy,
            width=1440 * sx,
            height=680 * sy,
            radius=36 * sx,
            fill="rgba(15,23,42,0.72)",
            stroke={"color": "rgba(255,255,255,0.22)", "width": max(1.0, 2 * sx)},
            shadow={"offset_y": 24 * sy, "blur": 44 * sx, "color": "rgba(0,0,0,0.55)"},
        )
        s.text(
            text="Heavy Gaussian Blur & Glow · GPU vs CPU",
            x=340 * sx,
            y=460 * sy,
            font_size=58 * sx,
            font_weight=700,
            color="#F8FAFC",
            max_width=1240 * sx,
        )
    return comp


def build_pip_scene(src_clip: Path, width: int, height: int, total_frames: int = 120) -> Composition:
    comp = Composition("NestedPiP", width, height, 30, total_frames, background="#090F1D").video("clip", src_clip)
    sx = width / 1920.0
    sy = height / 1080.0
    with comp.sequence(0, total_frames) as s:
        s.video(
            asset_id="clip",
            x=80 * sx,
            y=80 * sy,
            width=1160 * sx,
            height=652 * sy,
            radius=20 * sx,
            fit="cover",
        )
        s.rect(
            x=1290 * sx,
            y=80 * sy,
            width=550 * sx,
            height=920 * sy,
            radius=24 * sx,
            fill="#111827",
            stroke={"color": "rgba(56,189,248,0.35)", "width": max(1.0, 2 * sx)},
        )
        s.text(
            text="Nested Video PiP Benchmark · 视频嵌套合成测试",
            x=1330 * sx,
            y=140 * sy,
            font_size=40 * sx,
            font_weight=700,
            color="#F8FAFC",
            max_width=470 * sx,
        )
    return comp


def build_motion_blur_scene(
    name: str,
    width: int,
    height: int,
    total_frames: int,
    *,
    samples: int = 8,
    session: FramexSession | None = None,
) -> Composition:
    comp = Composition(name, width, height, 30, total_frames, background="#090F1D", session=session).motion_blur(
        samples=samples
    )
    sx = width / 1920.0
    sy = height / 1080.0
    with comp.sequence(0, total_frames) as s:
        for i in range(4):
            s.rect(
                x=anim.interpolate([0, max(1, total_frames - 1)], [(100 + i * 80) * sx, (1400 - i * 60) * sx], easing=Easing.cubic_in_out),
                y=(140 + i * 210) * sy,
                width=360 * sx,
                height=150 * sy,
                radius=24 * sx,
                fill="#38BDF8" if i % 2 == 0 else "#A855F7",
            )
    return comp


def build_matte_cards_scene(
    width: int,
    height: int,
    total_frames: int = 60,
    *,
    session: FramexSession | None = None,
) -> Composition:
    comp = Composition("MatteCards", width, height, 30, total_frames, background="#090F1D", session=session)
    sx = width / 1920.0
    sy = height / 1080.0
    with comp.sequence(0, total_frames) as s:
        for i in range(4):
            s.rect(
                x=(120 + (i % 2) * 900) * sx,
                y=(140 + (i // 2) * 460) * sy,
                width=420 * sx,
                height=240 * sy,
                radius=20 * sx,
                fill="#38BDF8" if i % 2 == 0 else "#F43F5E",
                matte={
                    "mode": "luma" if i % 2 == 0 else "alpha",
                    "build": lambda m, idx=i: m.circle(
                        x=210 * sx,
                        y=120 * sy,
                        radius=anim.interpolate([0, max(1, total_frames - 1)], [40 * sx, 140 * sx]),
                        fill="#FFFFFF",
                    ),
                },
            )
    return comp


def build_sksl_filter_scene(
    total_frames: int = 90,
    *,
    session: FramexSession | None = None,
) -> Composition:
    sksl = (
        "uniform shader image; uniform float u_time; uniform float u_amp; "
        "half4 main(float2 p) { "
        "float wave = sin(p.y * 0.04 + u_time * 6.0) * u_amp; "
        "half4 c = image.eval(float2(p.x + wave, p.y)); "
        "return half4(c.r, c.g * 0.95, clamp(c.b + 0.08 * c.a, 0.0, 1.0), c.a); "
        "}"
    )
    comp = Composition("SkslWave1080p", 1920, 1080, 30, total_frames, background="#090F1D", session=session)
    with comp.sequence(0, total_frames) as s:
        s.rect(
            x=240,
            y=180,
            width=1440,
            height=720,
            radius=32,
            fill={
                "linear": {
                    "x0": 0,
                    "y0": 0,
                    "x1": 1440,
                    "y1": 720,
                    "stops": [(0.0, "#0EA5E9"), (1.0, "#8B5CF6")],
                }
            },
            shader={"sksl": sksl, "sample_radius": 14.0, "uniforms": {"u_amp": 10.0}},
        )
    return comp


def build_multiplane_25d_scene(
    width: int,
    height: int,
    total_frames: int = 90,
    *,
    session: FramexSession | None = None,
) -> Composition:
    sx = width / 1920.0
    sy = height / 1080.0
    n_end = max(1, total_frames - 1)
    comp = (
        Composition("Multiplane25D", width, height, 30, total_frames, background="#070B14", session=session)
        .preserve_3d(True)
        .light_25d(
            direction=(-0.35, -0.45, 0.82),
            ambient=0.38,
            diffuse=0.72,
            specular=0.30,
            shininess=28.0,
        )
        .camera(
            x=anim.interpolate([0, n_end], [-120.0 * sx, 120.0 * sx]),
            rotate_y=anim.interpolate([0, n_end], [-8.0, 8.0]),
            fov=48.0,
            focus_z=0.0,
            aperture=0.015,
            max_dof_blur=14.0,
        )
    )
    z_depths = [-420.0 * sx, -220.0 * sx, -220.0 * sx, 0.0, 140.0 * sx, 140.0 * sx]
    colors = ["#1E293B", "#0EA5E9", "#8B5CF6", "#38BDF8", "#F43F5E", "#10B981"]
    with comp.sequence(0, total_frames) as s:
        for idx in range(6):
            cx = (260 + idx * 270) * sx
            cy = (360 if idx % 2 == 0 else 440) * sy
            s.rect(
                x=cx,
                y=cy,
                z=z_depths[idx],
                width=260 * sx,
                height=340 * sy,
                radius=24 * sx,
                anchor_x=130 * sx,
                anchor_y=170 * sy,
                rotate_y=anim.interpolate([0, n_end], [-25.0, 25.0]) if idx != 3 else anim.interpolate([0, n_end], [0.0, 180.0]),
                backface_culling=(idx == 3),
                cache_key=f"m25d-card-{width}-{idx}",
                fill=colors[idx],
            )
        s.text(
            text="framex 2.5D Multiplane · DoF & Parallax",
            x=120 * sx,
            y=90 * sy,
            z=0.0,
            font_size=54 * sx,
            font_weight=700,
            color="#F8FAFC",
            receive_light=False,
        )
    return comp


def build_scene3d_showcase(
    width: int,
    height: int,
    total_frames: int = 90,
    *,
    session: FramexSession | None = None,
) -> Composition:
    sx = width / 1920.0
    sy = height / 1080.0
    n_end = max(1, total_frames - 1)
    comp = Composition("Scene3dPbr", width, height, 30, total_frames, background="#090F1D", session=session)
    cam_pos = (anim.interpolate([0, n_end], [-1.4, 1.4]), 0.65, 4.4)
    cam_target = (0.0, 0.0, 0.0)
    proj = project_3d(
        (0.0, 1.05, 0.0),
        camera={"position": (0.0, 0.65, 4.4), "target": cam_target, "fov": 42.0},
        viewport={"width": float(width), "height": float(height)},
    )
    with comp.sequence(0, total_frames) as s:
        s.scene_3d(
            width=width,
            height=height,
            msaa=4,
            camera={"position": cam_pos, "target": cam_target, "fov": 42.0},
            lights=[
                {"kind": "directional", "direction": (0.5, 0.8, 0.7), "color": "#FFFFFF", "intensity": 2.1},
                {"kind": "point", "position": (-2.2, 1.5, 2.5), "color": "#38BDF8", "intensity": 2.4, "range": 10.0},
            ],
            contact_shadow={"y": -1.15, "opacity": 0.45, "blur": 1.6, "scale": 6.0},
            nodes=[
                {
                    "id": "device_slab",
                    "kind": "mesh",
                    "position": (0.0, 0.0, 0.0),
                    "rotation": (8.0, anim.interpolate([0, n_end], [-24.0, 24.0]), 0.0),
                    "geometry": {"shape": "box", "width": 1.7, "height": 1.1, "depth": 0.16, "radius": 0.08},
                    "material": {"base_color": "#1E293B", "metallic": 0.85, "roughness": 0.22},
                    "front_material": {
                        "base_color": "#0EA5E9",
                        "metallic": 0.15,
                        "roughness": 0.25,
                        "emissive": "#38BDF8",
                        "emissive_intensity": 0.35,
                    },
                },
                {
                    "id": "pbr_sphere",
                    "kind": "mesh",
                    "position": (-1.75, -0.15, 0.25),
                    "geometry": {"shape": "sphere", "radius": 0.58, "sectors": 32, "stacks": 20},
                    "material": {"base_color": "#F59E0B", "metallic": 0.92, "roughness": 0.18},
                },
                {
                    "id": "pbr_torus",
                    "kind": "mesh",
                    "position": (1.75, -0.1, 0.2),
                    "rotation": (25.0, anim.interpolate([0, n_end], [0.0, 120.0]), 0.0),
                    "geometry": {"shape": "torus", "radius": 0.52, "tube_radius": 0.16, "radial_segments": 28, "tubular_segments": 16},
                    "material": {"base_color": "#EC4899", "metallic": 0.75, "roughness": 0.25},
                },
                {
                    "id": "svg_extrude",
                    "kind": "mesh",
                    "position": (0.0, 0.98, 0.1),
                    "rotation": (10.0, anim.interpolate([0, n_end], [-18.0, 18.0]), 0.0),
                    "geometry": {
                        "shape": "extrude",
                        "d": "M 0 0 L 80 0 L 80 80 L 0 80 Z M 24 24 L 24 56 L 56 56 L 56 24 Z",
                        "depth": 0.24,
                        "bevel": 0.03,
                        "center": True,
                        "curve_scale": 0.008,
                    },
                    "material": {"base_color": "#22C55E", "metallic": 0.4, "roughness": 0.3},
                },
            ],
        )
        s.text(
            text="Native True 3D PBR",
            x=max(20.0, proj["x"] - 140.0 * sx),
            y=max(20.0, proj["y"] - 90.0 * sy),
            font_size=36 * sx,
            font_weight=700,
            color="#F8FAFC",
        )
    return comp


def run_case(label: str, fn: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = fn()
    wall = round(time.perf_counter() - t0, 3)
    entry = {"case": label, "wall_sec": wall, **res}
    print(
        f"{label:24s} | wall={wall:5.2f}s | engine={res.get('elapsed_sec', res.get('elapsed_ms', 0)/1000.0):5.2f}s "
        f"| fps={res.get('fps', 0):6.2f} | backend={res.get('backend','-'):6s} "
        f"| enc={res.get('encoder','-'):18s} | chunks={res.get('chunks',1)} w={res.get('workers',0)}",
        flush=True,
    )
    return entry


def main() -> None:
    host = probe()
    print(
        f"HOST: {host['media']['os']}/{host['media']['arch']} cores={host['media']['cpu_cores']} "
        f"gpu={host['gpu_backend']}({host['gpu_device']}) "
        f"hw_enc={host['media']['available_hardware_encoders']} "
        f"hw_dec={host['media']['available_hardware_decoders']}",
        flush=True,
    )
    has_gpu = bool(host["gpu_available"])
    has_hw_enc = bool(host["media"]["available_hardware_encoders"])

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="framex-bench-matrix-") as td:
        tmp = Path(td)

        # 1. 720p pure CPU
        c720 = build_standard_scene("B720", 1280, 720, 150)
        results.append(
            run_case(
                "720p_cpu_x264",
                lambda: _summarize_render(
                    c720.render(
                        [{"path": tmp / "720p_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )

        # 2. 1080p pure CPU
        c1080 = build_standard_scene("B1080", 1920, 1080, 150)
        results.append(
            run_case(
                "1080p_cpu_x264",
                lambda: _summarize_render(
                    c1080.render(
                        [{"path": tmp / "1080p_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )

        # 3. 1080p text-heavy explainer (Agent bread-and-butter)
        ctext = build_text_heavy_scene(150)
        results.append(
            run_case(
                "1080p_text_heavy_cpu",
                lambda: _summarize_render(
                    ctext.render(
                        [{"path": tmp / "1080p_text.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )

        # 4. 1080p auto GPU + HW encoder
        if has_gpu or has_hw_enc:
            results.append(
                run_case(
                    "1080p_auto_gpu_hw",
                    lambda: _summarize_render(
                        c1080.render(
                            [{"path": tmp / "1080p_hw.mp4", "codec": "h264", "encoder": "auto"}],
                            backend="auto",
                        )
                    ),
                )
            )

        # 5. 1080p heavy blur (CPU vs GPU)
        cblur = build_heavy_blur_scene(1920, 1080, 120)
        results.append(
            run_case(
                "1080p_blur_cpu",
                lambda: _summarize_render(
                    cblur.render(
                        [{"path": tmp / "1080p_blur_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )
        if has_gpu:
            results.append(
                run_case(
                    "1080p_blur_gpu",
                    lambda: _summarize_render(
                        cblur.render(
                            [{"path": tmp / "1080p_blur_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                            backend="auto",
                        )
                    ),
                )
            )

        # 6. 1080p Nested Video PiP (CPU multi-worker vs GPU)
        src_clip = tmp / "1080p_cpu.mp4"
        cpip = build_pip_scene(src_clip, 1920, 1080, 120)
        results.append(
            run_case(
                "1080p_pip_cpu",
                lambda: _summarize_render(
                    cpip.render(
                        [{"path": tmp / "1080p_pip_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )
        if has_gpu or has_hw_enc:
            results.append(
                run_case(
                    "1080p_pip_gpu",
                    lambda: _summarize_render(
                        cpip.render(
                            [{"path": tmp / "1080p_pip_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                            backend="auto",
                        )
                    ),
                )
            )

        # 7. 1440p pure CPU
        c1440 = build_standard_scene("B1440", 2560, 1440, 120)
        results.append(
            run_case(
                "1440p_cpu_x264",
                lambda: _summarize_render(
                    c1440.render(
                        [{"path": tmp / "1440p_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        backend="cpu",
                    )
                ),
            )
        )

        # 8. 4K pure CPU & GPU
        c4k = build_standard_scene("B4K", 1920, 1080, 120)
        results.append(
            run_case(
                "4k_cpu_x264",
                lambda: _summarize_render(
                    c4k.render(
                        [{"path": tmp / "4k_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                        scale=2,
                        backend="cpu",
                    )
                ),
            )
        )
        if has_gpu or has_hw_enc:
            results.append(
                run_case(
                    "4k_auto_gpu_hw",
                    lambda: _summarize_render(
                        c4k.render(
                            [{"path": tmp / "4k_hw.mp4", "codec": "h264", "encoder": "auto"}],
                            scale=2,
                            backend="auto",
                        )
                    ),
                )
            )

        # 9. Multi-output heterogeneous (1080p auto + 720x720 cropped software)
        results.append(
            run_case(
                "1080p_multi_out",
                lambda: _summarize_render(
                    c1080.render(
                        [
                            {"path": tmp / "mo_1080.mp4", "codec": "h264", "encoder": "auto"},
                            {
                                "path": tmp / "mo_sq.mp4",
                                "codec": "h264",
                                "encoder": "software",
                                "preset": "fast",
                                "crop": {"x": 420, "y": 0, "width": 1080, "height": 1080},
                                "width": 720,
                                "height": 720,
                            },
                        ],
                        backend="auto",
                    )
                ),
            )
        )

        # 10. Agent QC grid (6 frames): cold subprocess vs warm FramexSession
        results.append(
            run_case(
                "agent_grid_6f_cold",
                lambda: ctext.grid(tmp / "qc_grid.png", [0, 30, 60, 90, 120, 149], cols=3),
            )
        )
        with FramexSession() as session:
            # Warmup probe once (typical Agent startup)
            probe(session=session)
            ctext.validate(session=session)
            results.append(
                run_case(
                    "agent_grid_6f_session",
                    lambda: ctext.grid(
                        tmp / "qc_grid_warm.png", [0, 30, 60, 90, 120, 149], cols=3, session=session
                    ),
                )
            )
            results.append(
                run_case(
                    "agent_still_session",
                    lambda: ctext.still(tmp / "qc_still_warm.png", frame=60, session=session),
                )
            )

            # 11. P0/P1 Motion Blur (GPU F16 async YUV vs CPU u16), 4K Tight-Bounds Mattes & SkSL
            mb1080 = build_motion_blur_scene("MB1080", 1920, 1080, 60, samples=8, session=session)
            results.append(
                run_case(
                    "1080p_mb_8x_cpu",
                    lambda: _summarize_render(
                        mb1080.render(
                            [{"path": tmp / "mb1080_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                            backend="cpu",
                        )
                    ),
                )
            )
            if has_gpu or has_hw_enc:
                results.append(
                    run_case(
                        "1080p_mb_8x_gpu",
                        lambda: _summarize_render(
                            mb1080.render(
                                [{"path": tmp / "mb1080_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                                backend="auto",
                            )
                        ),
                    )
                )
                mb4k = build_motion_blur_scene("MB4K", 1920, 1080, 30, samples=8, session=session)
                results.append(
                    run_case(
                        "4k_mb_8x_gpu",
                        lambda: _summarize_render(
                            mb4k.render(
                                [{"path": tmp / "mb4k_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                                scale=2,
                                backend="auto",
                            )
                        ),
                    )
                )

            mat4k = build_matte_cards_scene(1920, 1080, 60, session=session)
            results.append(
                run_case(
                    "4k_matte_cards_cpu",
                    lambda: _summarize_render(
                        mat4k.render(
                            [{"path": tmp / "mat4k_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                            scale=2,
                            backend="cpu",
                        )
                    ),
                )
            )

            sksl_comp = build_sksl_filter_scene(90, session=session)
            results.append(
                run_case(
                    "1080p_sksl_filter",
                    lambda: _summarize_render(
                        sksl_comp.render(
                            [{"path": tmp / "sksl.mp4", "codec": "h264", "encoder": "auto"}],
                            backend="auto",
                        )
                    ),
                )
            )

            # 12. Phase A 2.5D Multiplane & Phase B True 3D Scene3d PBR
            m25d = build_multiplane_25d_scene(1920, 1080, 90, session=session)
            results.append(
                run_case(
                    "1080p_25d_multi_cpu",
                    lambda: _summarize_render(
                        m25d.render(
                            [{"path": tmp / "m25d_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                            backend="cpu",
                        )
                    ),
                )
            )
            if has_gpu or has_hw_enc:
                results.append(
                    run_case(
                        "1080p_25d_multi_gpu",
                        lambda: _summarize_render(
                            m25d.render(
                                [{"path": tmp / "m25d_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                                backend="auto",
                            )
                        ),
                    )
                )

            s3d_1080 = build_scene3d_showcase(1920, 1080, 90, session=session)
            results.append(
                run_case(
                    "1080p_scene3d_pbr_cpu",
                    lambda: _summarize_render(
                        s3d_1080.render(
                            [{"path": tmp / "s3d_1080_cpu.mp4", "codec": "h264", "encoder": "software", "preset": "fast"}],
                            backend="cpu",
                        )
                    ),
                )
            )
            if has_gpu or has_hw_enc:
                results.append(
                    run_case(
                        "1080p_scene3d_pbr_gpu",
                        lambda: _summarize_render(
                            s3d_1080.render(
                                [{"path": tmp / "s3d_1080_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                                backend="auto",
                            )
                        ),
                    )
                )
                s3d_4k = build_scene3d_showcase(3840, 2160, 30, session=session)
                results.append(
                    run_case(
                        "4k_scene3d_pbr_gpu",
                        lambda: _summarize_render(
                            s3d_4k.render(
                                [{"path": tmp / "s3d_4k_gpu.mp4", "codec": "h264", "encoder": "auto"}],
                                backend="auto",
                            )
                        ),
                    )
                )

    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"host": host, "results": results}, indent=2))


def _summarize_render(res: dict[str, Any]) -> dict[str, Any]:
    encs = "+".join(o["encoder"] for o in res["outputs"])
    return {
        "elapsed_sec": res["elapsed_sec"],
        "fps": res["fps"],
        "backend": res["backend"],
        "chunks": res["chunks"],
        "workers": res["workers"],
        "encoder": encs,
        "bytes": sum(o["bytes"] for o in res["outputs"]),
    }


if __name__ == "__main__":
    main()
