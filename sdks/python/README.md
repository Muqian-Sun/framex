<div align="center">

# framex (Python SDK)

**Official Python SDK for the [framex](https://github.com/Muqian-Sun/framex) cross-platform Rust + Skia + FFmpeg 8 programmatic video engine.**

[![Release](https://img.shields.io/github/v/release/Muqian-Sun/framex?color=38BDF8)](https://github.com/Muqian-Sun/framex/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/Muqian-Sun/framex/tree/main/sdks/python)
[![Typing: Typed](https://img.shields.io/badge/typing-py.typed-22C55E)](https://github.com/Muqian-Sun/framex/blob/main/sdks/python/src/framex/py.typed)
[![License: GPL v3+](https://img.shields.io/github/license/Muqian-Sun/framex?color=22C55E)](https://github.com/Muqian-Sun/framex/blob/main/LICENSE)

[Documentation](https://github.com/Muqian-Sun/framex/blob/main/README.md) · [中文文档](https://github.com/Muqian-Sun/framex/blob/main/README.zh-CN.md) · [Releases](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0)

</div>

---

Each platform wheel embeds the self-contained native `framex-runtime` engine binary and FFmpeg 8 shared libraries directly inside the package and exposes a clean, typed Python API without leaking raw binary paths, CLI flags, or IPC wire details.

## Installation

### Prerequisites

- **Python `>= 3.10`** (`msgpack>=1.0.8` is installed automatically)
- **FFmpeg 8 shared libraries (bundled in `v0.3.0+`)**: Prebuilt `v0.3.0` wheels already embed the required FFmpeg 8 shared libraries (end users do not need a separate FFmpeg install; `v0.2.0` required host-installed FFmpeg 8). Manual FFmpeg 8 dev libraries are only needed when building from source, and `fonts-noto-cjk` is recommended on headless Linux servers for CJK text.

### Install Prebuilt Wheel (`v0.3.0`)

```bash
# macOS (Apple Silicon arm64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-macosx_11_0_arm64.whl

# Linux (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-manylinux_2_35_x86_64.whl

# Windows (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-win_amd64.whl
```

For unsupported architectures (macOS Intel `x86_64`, Linux `arm64`) or local development, see [Building from Source](https://github.com/Muqian-Sun/framex/blob/main/README.md#building-from-source) and install in editable mode with `python -m pip install -e .`.

---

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
        with s.flex(
            x=120,
            y=160,
            width=1680,
            padding=48,
            direction="column",
            gap=28,
            radius=28,
            fill="#0F172A",
            stroke={"color": "rgba(56,189,248,0.35)", "width": 2},
        ) as card:
            card.text(
                text=f"Hello from framex ({host['gpu_backend']})",
                font_size=56,
                font_weight=700,
                color="#F8FAFC",
            )
            card.rect(
                width=anim.interpolate([0, 119], [160, 1584], easing=Easing.expo_out),
                height=28,
                radius=14,
                fill="#38BDF8",
            )

    comp.validate()
    layout = comp.inspect_layout([0, 60, 119])
    assert not any(f["warnings"] for f in layout["frames"])
    comp.still("frame0.png", frame=0)
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}])
```

To inspect frames and mixed audio interactively in a browser without any bundler:

```python
with comp.preview(open=True) as studio:
    print("Studio:", studio.url)
    input("Press Enter to stop...")
```

---

## API Overview

| Category | Public Symbols |
| --- | --- |
| **Session & Composition** | `FramexSession`, `AsyncFramexSession`, `Composition`, `AsyncComposition`, `SequenceBuilder`, `PreviewHandle` |
| **Layers & Auto-Layout** | `s.rect`, `s.circle`, `s.polygon`, `s.path`, `s.text`, `s.image`, `s.image_sequence`, `s.video`, `s.mesh_warp`, `s.lottie`, `s.group`, `s.flex`, `s.grid`, `s.sub_sequence` |
| **Timeline & Transitions** | `comp.sequence`, `comp.series`, `comp.transition_series`, `Composition.from_scene_document`, `Transition` (`none`, `fade`, `slide`, `wipe`, `flip`, `clock_wipe`, `zoom`) |
| **Templates & Presets** | `explainer_slide`, `code_walkthrough`, `metrics_dashboard`, `vertical_karaoke`, `lower_third_overlay`, `list_templates`, `build_template`, `s.captions`, `s.code_block`, `s.chart`, `s.audio_visualizer`, `heckbert_nice_ticks`, `monotone_cubic_svg_path` |
| **Inspection & Output** | `doctor`, `probe`, `scene_schema`, `compare_images`, `inspect_media`, `analyze_audio`, `parse_captions`, `highlight_code`, `measure_text`, `fit_text`, `comp.validate(raise_on_error=...)`, `comp.inspect_layout`, `comp.still`, `comp.still_bytes`, `comp.grid`, `comp.render`, `comp.preview` (+ `async_*` helpers) |
| **Animation & Color** | `anim` (`constant`, `interpolate`, `spring`, `samples`, `color_keyframes`, `string_samples`), `Easing` (`linear`, `quad_*`, `cubic_*`, `expo_out`, `back_out`, `cubic_bezier`), `parse_color` |
| **Errors & TypedDicts** | `FramexError`, `Diagnostic`, `SceneDocument`, `LayerNode`, `RenderResult`, `HostProbeReport`, `DoctorReport`, `StillBytesResult`, `ImageDiffReport`, `MediaInfo`, `AudioAnalysisReport`, `ParsedCaptions`, `HighlightedCode`, `LayoutInspectResult`, `TextMetrics`, `FitTextResult`, `TemplateSummary`, `PreviewInfo` |

---

## Examples & Testing

- Runnable showcase: [examples/showcase.py](./examples/showcase.py)
- Run unit tests (after building `framex-runtime` or installing a release wheel):

```bash
python -m pip install -e .
python -W error -m unittest discover -s tests -v
```

## License

Licensed under the **GNU General Public License v3.0 or later** — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
