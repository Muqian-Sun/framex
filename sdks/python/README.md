# framex (Python SDK)

Official Python SDK for the **framex** programmatic video rendering engine, designed for **AI Agent** and code-driven video generation workflows with a self-contained native core.

## Quick Start

```python
from framex import Composition, Easing, FramexSession, anim, probe

with FramexSession() as session:
    host = probe(session=session)
    comp = (
        Composition("AgentVideo", 1920, 1080, 30, 120, background="#090F1D", session=session)
        .motion_blur(samples=8)
    )
    with comp.sequence(0, 120) as s:
        s.rect(
            x=anim.interpolate([0, 119], [120, 1280], easing=Easing.expo_out),
            y=340,
            width=480,
            height=280,
            radius=28,
            fill="#38BDF8",
        )
        s.text(
            text="Hello from framex",
            x=120,
            y=160,
            font_size=64,
            font_weight=700,
            color="#F8FAFC",
        )

    comp.validate()
    comp.still("frame0.png", frame=0)
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}])
```

## Public API

- `Composition`, `SequenceBuilder`, `Transition` — declarative scenes, `series` & `transition_series` (built-in `fade`/`slide`/`wipe`/`flip`/`clock_wipe`/`zoom` with automatic audio crossfade), pure-Rust W3C Flexbox (`flex`) & CSS Grid (`grid`) auto-layout (`taffy`) with Skia-measured text wrapping, CSS text decorations (`italic`, `decoration`, `background_color`, `ellipsis`), `backdrop_blur` glassmorphism, per-corner `radius=(tl, tr, br, bl)`, gradient/SkSL `stroke.fill`, SVG `motion_path` with tangent `auto_rotate`, animated GIF / WebP input & transparent export, true 2.5D multiplane (`preserve_3d`, `camera` `look_at`/`fov`/`focus_z`/`aperture` DoF, `anchor_z`, `backface_culling`, `light_25d`), Corner Pin, Mattes, SkSL shaders, Mesh Warp, ThorVG Lottie, Motion Blur, and multi-track Audio DSP
- `measure_text`, `fit_text`, `comp.inspect_layout` — exact Skia text shaping metrics, single/multi-line auto-fit font sizing, and sub-millisecond layout overflow/truncation diagnostics (`TEXT_TRUNCATED`, `CONTENT_OVERFLOW`, `OUT_OF_CANVAS`)
- `inspect_media`, `analyze_audio`, `parse_captions`, `highlight_code`, `comp.preview` — in-process media metadata probe, SIMD `realfft` per-frame RMS/FFT/beat analysis, SRT/WebVTT/Whisper caption parsing, pure-Rust `syntect`+`two-face` syntax highlighting (100+ languages), built-in Agent presets (`s.captions`, `s.code_block`, `s.chart`, `s.audio_visualizer`), and zero-bundler local Studio preview with live layout overlay & synced audio
- `FramexSession` — warm persistent rendering session for fast `probe -> validate -> still -> grid -> render` loops
- `anim`, `Easing`, `parse_color` — deterministic interpolation, analytical spring curves, color keyframes, and per-frame Python callbacks
- `probe` — inspect host GPU backends, CPU cores, and hardware/software media codecs
- `FramexError`, `Diagnostic` — structured fail-closed validation and render diagnostics
