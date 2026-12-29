<div align="center">

# framex

**High-performance native Rust + Skia + FFmpeg 8 programmatic video rendering engine for AI Agents and code-driven video workflows.**

[![CI](https://github.com/Muqian-Sun/framex/actions/workflows/ci.yml/badge.svg)](https://github.com/Muqian-Sun/framex/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Muqian-Sun/framex?color=38BDF8)](https://github.com/Muqian-Sun/framex/releases)
[![License: GPL v3+](https://img.shields.io/github/license/Muqian-Sun/framex?color=22C55E)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](./sdks/python)
[![TypeScript](https://img.shields.io/badge/typescript-Node%2020%2B-3178C6?logo=typescript&logoColor=white)](./sdks/typescript)
![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-64748B)

**English** · [简体中文](./README.zh-CN.md)

[Why framex](#why-framex) · [Features](#features) · [Installation](#installation) · [Quick Start](#quick-start) · [Platforms and Formats](#platforms-and-formats) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Building from Source](#building-from-source)

</div>

---

## Why framex

**framex** replaces Headless Chromium and Remotion-style browser pipelines with an in-process native Rust rendering engine (`skia-safe` + `rsmpeg` FFmpeg 8 FFI + `taffy` + `thorvg-sys`) encapsulated cleanly inside official **Python (`framex`)** and **TypeScript (`@framex/sdk`)** SDKs. No browser runtime, no DOM serialization overhead, and no raw binary paths or wire protocols exposed to user code or AI Agents.

| Capability | Browser-Based Pipelines | framex |
| --- | --- | --- |
| **Rendering Core** | Headless Chromium + DOM/Canvas + external FFmpeg pipe | In-process Rust + Skia + FFmpeg 8 FFI + SIMD YUV (`yuvutils-rs`) |
| **Agent Iteration Loop** | Cold browser launch per preview or render | Persistent warm `FramexSession` across `probe → validate → inspectLayout → still → grid → render` |
| **GPU & Headless Linux** | Often requires X11/Xvfb or falls back to slow software GL | Auto-probed Metal / Vulkan / Headless EGL (zero X11/Wayland) with seamless CPU multi-core fallback |
| **Layout Self-Healing** | Manual visual inspection of screenshots | Native `taffy` Flexbox/Grid + `measureText` / `fitText` + sub-millisecond `inspectLayout` overflow/truncation warnings |
| **Agent Tooling & Presets** | External libraries + webpack/Vite bundler needed for preview | Built-in `inspectMedia`, `analyzeAudio` (FFT/BPM), `parseCaptions`, `highlightCode`, `chart`, `audioVisualizer`, and zero-bundler `preview()` |
| **Export Pipeline** | Sequential passes per format | Single-pass simultaneous multi-output (`MP4`, `WebM`, `ProRes 4444`, transparent `GIF` / `WebP`) with `frameKeys` deduplication |

---

## Features

- **W3C Auto-Layout & Typography**
  - Pure-Rust **Flexbox** (`flex`) and **CSS Grid** (`grid`) containers via `taffy` (percentage, pixel, `fr`, `minmax`, and `repeat` tracks, `clipContent`, Skia-shaped multiline text wrapping).
  - Rich text spans (`runs`), `italic`, `underline` / `line_through` / `overline`, pill `backgroundColor`, `stroke`, `textShadow`, and `ellipsis` truncation.
  - Exact Skia `measureText` / binary-search `fitText` plus `inspectLayout` returning node bounding boxes and `TEXT_TRUNCATED`, `CONTENT_OVERFLOW`, and `OUT_OF_CANVAS` diagnostics for automated Agent repair.

- **Timeline, Transitions & 2.5D Compositing**
  - Declarative `series` and overlapping `transitionSeries` (`fade`, `slide`, `wipe`, `flip` with 2.5D backface culling, `clockWipe`, `zoom`, `none`) with automatic audio crossfade.
  - Deterministic `anim.interpolate`, closed-form analytical `anim.spring`, color keyframes, string samples, and per-frame SDK callbacks.
  - Unified 2.5D multiplane `camera` (`lookAt`, `fov`, depth-of-field `focusZ` / `aperture`), `preserve3d` depth sorting, `anchorZ`, `backfaceCulling`, Blinn-Phong `light25d`, `skewX` / `skewY`, 4-point perspective `cornerPin`, `meshWarp` (12-point Coons Patch & `cols×rows` grid), and SVG `motionPath` with tangent `autoRotate`.

- **Effects, Vector, Lottie & Audio DSP**
  - Native `backdropBlur` glassmorphism (`SaveLayerRec::backdrop`), independent per-corner radii `[tl, tr, br, bl]`, gradient/image-pattern/SkSL strokes (`stroke.fill`), and animatable invertible clips (Rect, Circle, SVG Path).
  - Alpha, Luma, and Inverted Mattes; fail-closed SkSL `RuntimeEffect` fragment shaders (`u_time`, `u_frame`, `u_resolution`, image uniforms); color matrix adjustments; morphological outlines; Gaussian blur; drop shadows; 25 blend modes.
  - Cross-platform ThorVG Lottie (`lottie`) with frame-level LRU cache; SVG path trimming (`trimStart` / `trimEnd` / `trimOffset`) & dash phase animation; Sprite Sheets, streaming LRU `imageSequence`, and animated GIF/WebP input decoding.
  - Shutter-angle Motion Blur (2–32 sub-samples), nested video PiP, and 48 kHz multi-track stereo audio mixing with dynamic volume envelopes, stereo `pan`, and real-time `biquad` lowpass/highpass filters.

- **AI Agent Tooling, MCP & Zero-Bundler Studio**
  - **Official MCP Server (`@framex/mcp-server`) & Agent Skill ([`skills/framex/SKILL.md`](./skills/framex/SKILL.md))**: 13 MCP tools (`framex_doctor`, `framex_scene_schema`, `framex_list_templates`, `framex_build_template`, `framex_validate_scene`, `framex_inspect_layout`, `framex_render_still` returning native MCP `image/png` blocks, `framex_compare_images` with SSIM/PSNR + diff heatmap, `framex_render_video`, and media/caption/code helpers).
  - **Live Scene JSON Schema ([`schemas/scene-document.schema.json`](./schemas/scene-document.schema.json)) & 5 Production Templates**: Generated directly from Rust `framex-ir` (`sceneSchema` / `scene_schema`), plus `explainer_slide`, `code_walkthrough`, `metrics_dashboard`, `vertical_karaoke`, and `lower_third_overlay` (`buildTemplate` / `build_template`), `stillBytes` / `still_bytes` in-memory PNG output, `compareImages` / `compare_images`, `doctor`, `Composition.fromSceneDocument`, non-throwing `validate`, and Python `AsyncFramexSession` / `AsyncComposition`.
  - `inspectMedia`, `analyzeAudio` (SIMD `realfft` + BPM), `parseCaptions` & `s.captions`, `highlightCode` & `s.codeBlock` (100+ languages), `s.chart` & `s.audioVisualizer`, and zero-bundler interactive `comp.preview()`.

- **Dual-Track GPU/CPU Acceleration**
  - **GPU path**: macOS Metal, Linux Vulkan → Headless EGL (zero X11/Wayland, auto-discovers container NVIDIA GLVND), and Windows Vulkan (filtering out software rasterizers like `llvmpipe`), with 3-buffer async YUV420 shader readback, VRAM `RGBAF16` motion blur accumulation, and hardware encode/decode.
  - **CPU path**: Tight-bounds local-space LRU layer caching & mattes, `Paragraph` & SVG `Path` thread caches, fixed-point `u16` motion blur, zero-copy `peek_pixels()` into SIMD `AVFrame` ring buffers, `mimalloc`, and `frameKeys` deduplicated chunked lossless `libx264` concatenation.

---

## Installation

Prebuilt self-contained packages (bundling the native `framex-runtime` engine and FFmpeg 8 shared libraries inside each SDK) are published on [GitHub Releases (`v0.3.0`)](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0) alongside `SHA256SUMS.txt`.

### Prerequisites

1. **Runtime**: **Python `>= 3.10`** or **Node.js `>= 20`** (tested on Node 22 in CI).
2. **FFmpeg 8 shared libraries (no manual install required for end users in `v0.3.0+`)**: Prebuilt `v0.3.0` wheels and tarballs are fully self-contained and bundle the required FFmpeg 8 shared libraries inside each package (`v0.2.0` required host-installed FFmpeg 8). Manual FFmpeg 8 dev libraries are only needed when [building from source](#building-from-source). On headless Linux servers, installing `fonts-noto-cjk` is recommended for CJK text rendering.

### Python SDK (`framex`)

Install the prebuilt wheel matching your OS and architecture from [Release `v0.3.0`](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0):

```bash
# macOS (Apple Silicon arm64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-macosx_11_0_arm64.whl

# Linux (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-manylinux_2_35_x86_64.whl

# Windows (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-win_amd64.whl
```

### TypeScript SDK (`@framex/sdk`)

Install the prebuilt tarball matching your OS and architecture from [Release `v0.3.0`](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0):

```bash
# macOS (Apple Silicon arm64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-macos-arm64.tgz

# Linux (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-linux-x86_64.tgz

# Windows (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-windows-x86_64.tgz
```

> **Note:** macOS Intel (`x86_64`) and Linux `arm64` are supported by [building from source](#building-from-source).

---

## Quick Start

Both SDKs share a symmetrical declarative API centered around `FramexSession` for fast `validate → inspectLayout → grid → render` iteration.

### Python (`framex`)

```python
from framex import Composition, Easing, FramexSession, anim

with FramexSession() as session:
    comp = (
        Composition("Demo", 1920, 1080, 30, 120, background="#090F1D", session=session)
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
                text="framex · Native Rust Video Engine",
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

    comp.validate()                                                # 1. Fail-closed static + shader/Lottie checks
    layout = comp.inspect_layout([0, 60, 119])                     # 2. Sub-millisecond overflow/truncation check
    assert not any(f["warnings"] for f in layout["frames"])
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)         # 3. Contact-sheet visual QC (~0.3s)
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}]) # 4. Hardware/CPU full-speed render
```

### TypeScript (`@framex/sdk`)

```ts
import { Composition, Easing, FramexSession, anim } from '@framex/sdk';

const session = new FramexSession();
try {
  const comp = new Composition({
    id: 'Demo',
    width: 1920,
    height: 1080,
    fps: 30,
    totalFrames: 120,
    background: '#090F1D',
    session,
  })
    .motionBlur({ samples: 8 })
    .sequence(0, 120, (s) => {
      s.flex(
        {
          x: 120,
          y: 160,
          width: 1680,
          padding: 48,
          direction: 'column',
          gap: 28,
          radius: 28,
          fill: '#0F172A',
          stroke: { color: 'rgba(56,189,248,0.35)', width: 2 },
        },
        (card) => {
          card.text({
            text: 'framex · Native Rust Video Engine',
            fontSize: 56,
            fontWeight: 700,
            color: '#F8FAFC',
          });
          card.rect({
            width: anim.interpolate([0, 119], [160, 1584], { easing: Easing.expoOut }),
            height: 28,
            radius: 14,
            fill: '#38BDF8',
          });
        },
      );
    });

  await comp.validate();
  const layout = await comp.inspectLayout([0, 60, 119]);
  if (layout.frames.some((f) => f.warnings.length > 0)) {
    throw new Error('Unexpected layout warnings');
  }
  await comp.grid('qc_grid.png', [0, 30, 60, 90, 119], { cols: 3 });
  await comp.render({ outputs: [{ path: 'out.mp4', codec: 'h264', crf: 20 }] });
} finally {
  await session.close();
}
```

<details>
<summary><strong>More Examples: Transitions, Agent Presets &amp; Interactive Studio Preview</strong></summary>

#### 1. Overlapping Scene Transitions (`transition_series`)

```python
from framex import Composition, FramexSession, Transition

with FramexSession() as session:
    # Two 60-frame scenes overlapping by 15 frames = 105 total frames
    comp = Composition("Transitions", 1920, 1080, 30, 105, background="#090F1D", session=session).transition_series(
        [
            {
                "id": "intro",
                "duration": 60,
                "transition": Transition.slide(15, direction="from_right"),
                "build": lambda s: s.text(text="Scene 1 · Intro", x=160, y=480, font_size=72, font_weight=700, color="#F8FAFC"),
            },
            {
                "id": "outro",
                "duration": 60,
                "build": lambda s: s.text(text="Scene 2 · Metrics", x=160, y=480, font_size=72, font_weight=700, color="#38BDF8"),
            },
        ]
    )
    comp.validate()
    comp.render([{"path": "transitions.mp4", "codec": "h264", "crf": 20}])
```

#### 2. Built-in Agent Presets (`code_block` & `chart`)

```python
from framex import Composition, FramexSession, highlight_code

with FramexSession() as session:
    hl = highlight_code("fn render(fps: u32) -> u32 {\n    fps * 2\n}\n", language="rust", theme="Dracula", session=session)
    comp = Composition("Presets", 1920, 1080, 30, 90, background="#0B1120", session=session)
    with comp.sequence(0, 90) as s:
        s.code_block(hl, x=100, y=220, width=820, title="engine.rs", highlight_lines=[2], reveal_mode="lines")
        s.chart(
            type="bar",
            x=980,
            y=220,
            width=840,
            height=480,
            title="4K Render Throughput (fps)",
            background="#111827",
            data=[
                {"label": "Linux CI (4 vCPU)", "value": 34.3},
                {"label": "Colab T4 (EGL)", "value": 53.7},
                {"label": "Apple M2 (Metal)", "value": 73.2},
            ],
        )
    comp.validate()
    comp.render([{"path": "presets.mp4", "codec": "h264", "crf": 20}])
```

#### 3. Zero-Bundler Local Studio (`comp.preview()`)

```python
with comp.preview(open=True) as studio:
    print(f"Studio running at {studio.url} ({studio.backend})")
    input("Press Enter to stop...")
```

</details>

- Full examples: [sdks/python/examples/showcase.py](./sdks/python/examples/showcase.py) · [sdks/typescript/examples/showcase.ts](./sdks/typescript/examples/showcase.ts)
- Package docs: [Python SDK README](./sdks/python/README.md) · [TypeScript SDK README](./sdks/typescript/README.md)

---

## Platforms and Formats

### Host Platforms

| Platform | GPU Raster Backends | Hardware Encoders / Decoders | Prebuilt Release (`v0.3.0`) |
| --- | --- | --- | --- |
| **macOS Apple Silicon (`arm64`)** | Metal → CPU | VideoToolbox (`h264`, `hevc`) / HW decode | `.whl` + `.tgz` |
| **macOS Intel (`x86_64`)** | Metal → CPU | VideoToolbox / HW decode | Build from source |
| **Linux (`x86_64`)** | Vulkan → Headless EGL → CPU | NVENC, VAAPI, QSV / CUDA, VAAPI, QSV | `.whl` + `.tgz` |
| **Windows (`x86_64`)** | Vulkan → CPU | NVENC, QSV, AMF, MediaFoundation / D3D11VA, CUDA, QSV | `.whl` + `.tgz` |

> **Headless Linux GPU Auto-Discovery:** On Linux, `framex` probes `Vulkan → Headless EGL → CPU` automatically. Inside container environments such as Google Colab or NVIDIA Docker where a Vulkan ICD (`10_nvidia.json`) may be absent, `framex` discovers `/usr/lib64-nvidia/libEGL_nvidia.so.0` and enables **Headless EGL GPU** rendering with zero X11 or Wayland dependencies. Software Vulkan drivers such as `llvmpipe` are automatically rejected in favor of multi-core Skia CPU.

### Output Codecs & Alpha Support

| Codec ID | Typical Container | Alpha Channel | Encoder Path |
| --- | --- | --- | --- |
| `h264` | `.mp4` | No | Hardware (`_videotoolbox`, `_nvenc`, `_qsv`, `_amf`, `_mf`) → `libx264` |
| `h265` | `.mp4` / `.mov` | No | Hardware (`hevc_videotoolbox`, `hevc_nvenc`, `hevc_qsv`, `hevc_amf`, `hevc_mf`) → `libx265` |
| `vp9` | `.webm` | Yes (`yuva420p`) | `libvpx-vp9` |
| `prores4444` | `.mov` | Yes (`yuva444p10le`) | `prores_ks` |
| `gif` | `.gif` | Yes (delay-merged dedup) | Pure-Rust `gif` (zero FFmpeg dependency) |
| `webp` | `.webp` | Yes (VP8 / VP8L lossless) | Pure-Rust `webp-lossy` SIMD (zero FFmpeg dependency) |

Audio encoders: `aac`, `libopus`, `pcm_s16le`.

---

## Benchmarks

### Headline Highlights

| Scenario | Platform & Config | Measured Time | Throughput | Notes |
| --- | --- | ---: | ---: | --- |
| **720p Standard** (150 frames) | macOS x86_64 i7 (CPU `libx264`) | **0.80 s** | **186.40 fps** | 6.2× real-time |
| **1080p Auto GPU + HW Enc** (150 frames) | macOS x86_64 i7 + Radeon Pro 5300M (`metal` / `h264_videotoolbox`) | **1.31 s** | **114.60 fps** | 3-buffer async GPU YUV420 readback |
| **4K CPU-Only CI** (90 frames, `3840×2160`) | Linux 4 vCPU Ubuntu 24.04 (`x264 fast`, `chunks=2`) | **2.63 s** | **34.27 fps** | Exceeds real-time 4K@30fps on 4 vCPUs without a GPU |
| **4K GPU + HEVC HW Enc** (180 frames) | Apple Silicon M2 8-core (`metal` / `hevc_videotoolbox`) | **2.46 s** | **73.2 fps** | Reaches 99% of M2 HEVC hardware ceiling (`74.0 fps`) |
| **4K Headless Cloud GPU** (180 frames) | Linux Colab (8 vCPU + Tesla T4, `hevc_nvenc`) | **3.35 s** | **53.72 fps** | Nearly 2× real-time 4K@30fps; 2.80× speedup on heavy blur |
| **4K 8× Motion Blur** (30 frames) | macOS x86_64 (`metal` VRAM `RGBAF16` / `h264_videotoolbox`) | **0.93 s** | **32.42 fps** | 12.19× faster than per-frame CPU readback |
| **Agent Warm Session QC** (`still` / 6-frame `grid`) | `FramexSession` (1080p text-heavy) | **0.13 s / 0.34 s** | — | Eliminates cold startup across iterative QC loops |

<details>
<summary><strong>Detailed Benchmark Matrices &amp; Reproduction Commands</strong></summary>

#### 1. Linux & Windows Cloud CI / Colab 4K (`3840×2160`)

| Platform & Instance | Mode | Elapsed | Throughput | Projected 3000 Frames | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Linux CI** (4 vCPU Ubuntu 24.04, no GPU, 90f) | `x264 fast` (`chunks=2`) | **2.63 s** | **34.27 fps** | ~1.5 min | Exceeds real-time 4K@30fps on 4 vCPUs |
| **Windows CI** (4 vCPU Server x64 MSVC, no GPU, 90f) | `x264 fast` (`chunks=2`) | **2.66 s** | **33.84 fps** | ~1.5 min | Exceeds real-time 4K@30fps on 4 vCPUs |
| **Linux Colab** (8 vCPU Xeon, Remotion-equivalent quality, 180f) | `x264 slow` (`auto chunks=2`) | **7.99 s** | **22.52 fps** | ~2.2 min | **6.26× faster** than Remotion (`3.6 fps`) on the same Xeon |
| **Linux Colab T4** (8 vCPU + Tesla T4, 180f) | HEVC NVENC (CPU-4w / **Headless EGL GPU**) | **3.10 s / 3.35 s** | **58.13 / 53.72 fps** | ~52–56 s | Nearly **2× real-time 4K@30fps** |
| **Linux Colab T4** (8 vCPU + Tesla T4, 180f) | 4K Heavy Blur & Glow (CPU-4w vs **Headless EGL GPU**) | 11.92 s → **4.26 s** | 15.10 → **42.22 fps** | ~71 s | **2.80× speedup** via Headless EGL GPU |
| **Linux Colab T4** (8 vCPU + Tesla T4, 180f) | 4K Nested PiP (`NVDEC` + **EGL GPU** + `NVENC`) | 11.62 s → **8.14 s** | 15.49 → **22.10 fps** | ~2.3 min | **42.7% faster** than CPU path |

#### 2. macOS Apple Silicon (M2 · 8-core / 16 GB RAM · 4K 180 frames)

| Mode | Elapsed | Throughput | Projected 3000 Frames | Notes |
| --- | ---: | ---: | ---: | --- |
| **Pure CPU** (`libx264 fast`, `chunks=2`) | **4.23 s** | **42.56–43.99 fps** | ~70 s | Zero-copy `AVFrame` + lossless chunked concat |
| **CPU-4w + H.264 VideoToolbox** (zero-copy NV12) | **3.54 s** | **50.83 fps** | ~59 s | 98.3% of M2 H.264 HW ceiling (`51.7 fps`) |
| **Metal GPU + HEVC VideoToolbox** (zero-copy NV12) | **2.46 s** | **73.2 fps** | ~41 s | 99% of M2 HEVC HW ceiling (`74.0 fps`) |
| **Single-Pass Dual Heterogeneous Output** (Metal + 4K VT + 1080p x264) | **3.60 s** | **49.97 fps** | ~60 s | GPU + Media Engine + CPU running concurrently |

#### 3. Full-Resolution & Effects Matrix (`scripts/bench_matrix.py`, macOS x86_64 · 12-thread i7 + Radeon Pro 5300M)

| Scenario | Kernel Time | Throughput | Backend / Encoder | Highlight |
| --- | ---: | ---: | --- | --- |
| **720p pure CPU** (150f) | **0.80 s** | **186.40 fps** | `cpu` / `libx264` | 6.2× real-time short-clip rendering |
| **1080p text-heavy explainer** (150f) | **1.77 s** | **84.98 fps** | `cpu` / `libx264` | `Paragraph` cache + lazy bounds + tight `cacheLayer` |
| **1080p auto GPU + HW enc** (150f) | **1.31 s** | **114.60 fps** | `metal` / `h264_videotoolbox` | 3-buffer async GPU YUV420 readback |
| **1080p heavy blur & glow** (120f) | **1.36 s** | **88.33 fps** | `metal` / `h264_videotoolbox` | **2.07× faster** than pure CPU (`42.61 fps`) |
| **1080p SkSL displacement shader** (90f) | **0.98 s** | **91.94 fps** | `metal` / `h264_videotoolbox` | Compiled `RuntimeEffect` cache + GPU pipeline |
| **1080p ThorVG Lottie (60fps)** (120f) | **0.84 s** | **142.19 fps** | `metal` / `h264_videotoolbox` | Frame-level LRU + lazy GPU texture upload |
| **1080p 8× shutter motion blur** (60f) | **0.83 s** | **72.31 fps** | `metal` / `h264_videotoolbox` | VRAM `RGBAF16` accumulation (**7.15×** over CPU readback) |
| **4K 8× shutter motion blur** (30f) | **0.93 s** | **32.42 fps** | `metal` / `h264_videotoolbox` | Exceeds 4K@30fps real-time (**12.19×** over per-frame readback) |
| **4K 4× Alpha/Luma Matte cards** (60f) | **1.26 s / 2.86 s** | **47.74 / 20.94 fps** | `metal` / `cpu` | Tight-bounds matte isolation (**2.10×** pure CPU speedup) |
| **Agent warm session (`still` / `grid` 6f)** | **0.13 s / 0.34 s** | — | `FramexSession` | Sub-second visual QC iteration loop |
| **1080p 2.5D multiplane + DoF + lighting** (90f) | **1.03 s / 1.70 s** | **87.46 / 52.84 fps** | `metal` / `cpu` | Unified pinhole parallax + `preserve3d` + Blinn-Phong |

Reproduce locally after installing or building the Python SDK:

```bash
python scripts/ci_bench.py       # Cross-platform 4K CPU smoke benchmark
python scripts/bench_matrix.py   # Full multi-resolution & effects matrix
```

</details>

---

## Architecture

```mermaid
flowchart LR
    SDK["Python & TypeScript SDKs (framex / @framex/sdk)"] -->|"Framed MessagePack IPC (FRMX v1)"| RT["framex-runtime (Bundled Native Binary)"]
    RT --> ENG["framex-engine (4-Stage Pipeline + SessionAssetCache)"]
    ENG --> IR["framex-ir (Scene IR, Validation, Animation Eval)"]
    ENG --> REN["framex-render (Skia Metal/Vulkan/EGL/CPU, Taffy, ThorVG)"]
    ENG --> MED["framex-media (FFmpeg 8 FFI, SIMD YUV, Audio DSP, GIF/WebP)"]
    ENG --> OUT["Outputs: MP4 / WebM / ProRes / GIF / WebP / PNG / Studio Preview"]
```

### Workspace Structure

| Path | Role |
| --- | --- |
| [`crates/framex-ir`](./crates/framex-ir) | Scene IR schema, `FRMX` v1 MessagePack protocol, fail-closed validation, deterministic `interpolate` & analytical `spring` evaluation |
| [`crates/framex-render`](./crates/framex-render) | Dual-track Skia GPU (Metal / Vulkan / Headless EGL) & CPU rasterizer, `taffy` Flexbox/Grid solver, `measureText`/`fitText`/`inspectLayout`, ThorVG Lottie, SkSL shaders, 2.5D multiplane, Mattes, Corner Pin, Mesh Warp |
| [`crates/framex-media`](./crates/framex-media) | In-process FFmpeg 8 (`rsmpeg`) I/O, HW encoder/decoder probing, SIMD RGBA→YUV (`yuvutils-rs`), pure-Rust `gif` & `webp-lossy` encoders, 48 kHz audio mixer & `biquad` DSP, `inspectMedia`, SIMD `realfft` `analyzeAudio` |
| [`crates/framex-engine`](./crates/framex-engine) | Overlapped render pipeline, `frameKeys` deduplication, chunked lossless concat, persistent `SessionAssetCache`, `still`/`grid`, `parseCaptions` (`subtp`), `highlightCode` (`syntect` + `two-face`), `tiny_http` Studio `preview()` |
| [`crates/framex-runtime`](./crates/framex-runtime) | Private native engine entry point (`--sdk-ipc` / `--sdk-session`, `mimalloc` allocator), bundled inside SDK packages |
| [`sdks/python`](./sdks/python) | Official Python SDK (`framex`, sync + `AsyncFramexSession` / `AsyncComposition`) |
| [`sdks/typescript`](./sdks/typescript) | Official TypeScript SDK (`@framex/sdk`) |
| [`sdks/mcp-server`](./sdks/mcp-server) | Official Model Context Protocol server (`@framex/mcp-server`) |
| [`schemas`](./schemas/scene-document.schema.json) | Live JSON Schema Draft 2020-12 generated from Rust `framex-ir` |
| [`skills/framex`](./skills/framex/SKILL.md) | AI Agent `SKILL.md` guide for MCP, Python, and TypeScript workflows |
| [`scripts`](./scripts) | CI smoke benchmark, multi-resolution benchmark suite, and wheel/artifact verification scripts |

---

## Building from Source

Building from source is only required for contributors or unsupported prebuilt architectures (e.g. macOS Intel `x86_64`, Linux `arm64`).

<details>
<summary><strong>OS Prerequisites: Rust, Node.js, Python &amp; FFmpeg 8 Shared Dev Libraries (mirrors CI)</strong></summary>

- **macOS**
  ```bash
  brew install ffmpeg@8 pkg-config
  FF8_PREFIX="$(brew --prefix ffmpeg@8)"
  export PATH="$FF8_PREFIX/bin:$PATH"
  export PKG_CONFIG_PATH="$FF8_PREFIX/lib/pkgconfig"
  export RUSTFLAGS="-L native=$FF8_PREFIX/lib -C link-arg=-Wl,-rpath,$FF8_PREFIX/lib"
  ```

- **Linux (Ubuntu 22.04 / 24.04)**
  ```bash
  sudo apt-get update
  sudo apt-get install -y pkg-config clang libclang-dev libvulkan1 libfreetype-dev libfontconfig1-dev libegl-dev libgl-dev libgles-dev libwayland-dev fonts-noto-cjk
  curl -fsSL https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-shared-8.1.tar.xz -o /tmp/ff8.tar.xz
  sudo mkdir -p /opt/ffmpeg8
  sudo tar -xJf /tmp/ff8.tar.xz --strip-components=1 -C /opt/ffmpeg8
  for pc in /opt/ffmpeg8/lib/pkgconfig/*.pc; do sudo sed -i 's|^prefix=.*|prefix=/opt/ffmpeg8|' "$pc"; done
  export PATH="/opt/ffmpeg8/bin:$PATH"
  export PKG_CONFIG_PATH="/opt/ffmpeg8/lib/pkgconfig"
  export LD_LIBRARY_PATH="/opt/ffmpeg8/lib"
  export RUSTFLAGS="-C link-arg=-Wl,--as-needed -C link-arg=-Wl,-rpath,/opt/ffmpeg8/lib"
  ```

- **Windows (MSVC + PowerShell)**
  ```powershell
  $url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip"
  Invoke-WebRequest -Uri $url -OutFile "C:\ff8.zip"
  Expand-Archive -Path "C:\ff8.zip" -DestinationPath "C:\ff8_unpack" -Force
  $inner = Get-ChildItem -Path "C:\ff8_unpack" -Directory | Select-Object -First 1
  Move-Item -Path $inner.FullName -Destination "C:\ffmpeg8"
  $env:PATH = "C:\ffmpeg8\bin;$env:PATH"
  $env:FFMPEG_LIBS_DIR = "C:\ffmpeg8\lib"
  $env:FFMPEG_INCLUDE_DIR = "C:\ffmpeg8\include"
  $env:FFMPEG_LINK_MODE = "dynamic"
  # Ensure LLVM/libclang is installed and LIBCLANG_PATH points to LLVM\bin if needed by bindgen
  ```

</details>

### Build & Test Commands

```bash
# 1. Rust workspace & private runtime binary
cargo test --workspace
cargo build --release -p framex-runtime

# 2. TypeScript SDK & MCP Server (sdks/typescript, sdks/mcp-server)
cd sdks/typescript
npm ci && npm run typecheck && npm run build && npm test

cd ../mcp-server
npm ci && npm run typecheck && npm run build && npm test

# 3. Python SDK (sdks/python)
cd ../python
python -m pip install -e .
python -W error -m unittest discover -s tests -v
```

---

## Contributing and License

Issues and pull requests are welcome. Before opening a PR, run the Rust workspace tests, TypeScript SDK test suite, and Python SDK unit tests (CI validates all three on macOS Apple Silicon, Ubuntu 22.04 headless, and Windows MSVC).

Licensed under the **GNU General Public License v3.0 or later** — see [LICENSE](./LICENSE) and third-party / FFmpeg notices in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
