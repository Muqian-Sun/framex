<div align="center">

# framex

**面向 AI Agent 与代码驱动视频工作流的高性能原生 Rust + Skia + FFmpeg 8 程序化视频渲染引擎。**

[![CI](https://github.com/Muqian-Sun/framex/actions/workflows/ci.yml/badge.svg)](https://github.com/Muqian-Sun/framex/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Muqian-Sun/framex?color=38BDF8)](https://github.com/Muqian-Sun/framex/releases)
[![License: GPL v3+](https://img.shields.io/github/license/Muqian-Sun/framex?color=22C55E)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](./sdks/python)
[![TypeScript](https://img.shields.io/badge/typescript-Node%2020%2B-3178C6?logo=typescript&logoColor=white)](./sdks/typescript)
![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-64748B)

[English](./README.md) · **简体中文**

[为什么选择 framex](#为什么选择-framex) · [核心特性](#核心特性) · [安装指南](#安装指南) · [快速上手](#快速上手) · [平台与格式支持](#平台与格式支持) · [性能基准](#性能基准) · [系统架构](#系统架构) · [从源码构建](#从源码构建)

</div>

---

## 为什么选择 framex

**framex** 以进程内原生 Rust 渲染引擎（`skia-safe` + `rsmpeg` FFmpeg 8 FFI + `taffy` + `thorvg-sys`）彻底替代 Headless Chromium 与 Remotion 类浏览器管线，并将引擎完整封装在官方 **Python SDK (`framex`)** 与 **TypeScript SDK (`@framex/sdk`)** 内部——不向用户代码或 AI Agent 暴露任何底层二进制路径、CLI 参数或通信协议。

| 维度 | 传统浏览器渲染管线 | framex |
| --- | --- | --- |
| **渲染内核** | Headless Chromium + DOM/Canvas + 外部 FFmpeg 管道 | 进程内 Rust + Skia + FFmpeg 8 FFI + SIMD YUV (`yuvutils-rs`) |
| **Agent 迭代闭环** | 每次预览/出片冷启动浏览器进程 | 常驻热会话 `FramexSession`，串联 `probe → validate → inspectLayout → still → grid → render` |
| **GPU 与无头 Linux** | 常依赖 X11/Xvfb，容器内易退化为慢速软光栅 | 自动探测 Metal / Vulkan / Headless EGL（零 X11/Wayland）并无缝降级多核 CPU |
| **排版自检与自愈** | 依赖人工或视觉模型逐张看截图排错 | 原生 `taffy` Flexbox/Grid + `measureText` / `fitText` + 毫秒级 `inspectLayout` 溢出/截断告警 |
| **Agent 预设与预览** | 需额外拼装第三方库及 Webpack/Vite 打包工具 | 内置 `inspectMedia`、`analyzeAudio`（FFT/BPM）、`parseCaptions`、`highlightCode`、`chart`、`audioVisualizer` 及零打包 `preview()` |
| **多格式导出管线** | 按输出格式逐遍渲染 | 单遍多规格并发输出（`MP4`、`WebM`、`ProRes 4444`、透明 `GIF` / `WebP`）并支持 `frameKeys` 帧去重 |

---

## 核心特性

- **W3C 自动排版与文字精密测量**
  - 基于纯 Rust `taffy` 引擎提供 **Flexbox (`flex`)** 与 **CSS Grid (`grid`)** 容器布局（支持百分比、像素、`fr`、`minmax`、`repeat` 轨道、`clipContent` 及 Skia 真实字形自动换行）。
  - 支持富文本分段（`runs`）、`italic`、下划线/删除线/上划线（`decoration`）、胶囊背景高亮（`backgroundColor`）、描边、`textShadow` 与 `ellipsis` 省略号。
  - 提供 Skia 精确测量 `measureText`、二分自适应字号 `fitText`，以及面向 Agent 自动排错的 `inspectLayout`（输出节点边界框与 `TEXT_TRUNCATED`、`CONTENT_OVERFLOW`、`OUT_OF_CANVAS` 告警）。

- **时间线编排、转场与 2.5D 多平面合成**
  - 声明式 `series` 与重叠转场 `transitionSeries`（内置 `fade`、`slide`、`wipe`、2.5D 背面剔除 `flip`、`clockWipe`、`zoom`、`none`），自动生成跨转场音频交叉淡化。
  - 确定性关键帧插值 `anim.interpolate`、解析闭式弹簧 `anim.spring`、颜色关键帧、字符串采样及逐帧 SDK 回调。
  - 统一 2.5D 多平面针孔相机 `camera`（支持 `lookAt`、`fov`、景深对焦模糊 DoF `focusZ` / `aperture`）、`preserve3d` 深度排序、`anchorZ`、`backfaceCulling`、Blinn-Phong 表面光照 `light25d`、`skewX` / `skewY`、四点透视 `cornerPin`、`meshWarp`（12 控制点 Coons Patch 与 `cols×rows` 网格变形）以及沿 SVG 路径切线旋转的 `motionPath`。

- **特效、矢量、Lottie 与音频 DSP**
  - 原生 `backdropBlur` 毛玻璃（`SaveLayerRec::backdrop`）、四角独立圆角 `[tl, tr, br, bl]`、渐变/纹理/SkSL 描边（`stroke.fill`）以及动画可反转裁剪（Rect / Circle / SVG Path）。
  - Alpha / Luma / Inverted Mattes 遮罩、校验期 fail-closed 编译检查的 SkSL `RuntimeEffect` 片元着色器（支持 `u_time`、`u_frame`、`u_resolution` 与图像 uniform）、色彩矩阵调色、形态学描边、高斯模糊、投影及 25 种混合模式。
  - 跨平台 ThorVG Lottie（`lottie`，带帧级 LRU 缓存）、SVG 路径修剪（`trimStart` / `trimEnd` / `trimOffset`）与虚线相位动画、Sprite Sheet、流式 LRU `imageSequence`，以及动图 GIF / Animated WebP 原生输入解码。
  - 快门角度运动模糊（2–32 子采样）、嵌套视频画中画，以及 48 kHz 多轨立体声混音（动态音量包络、立体声 `pan` 与实时 `biquad` 低通/高通滤波器）。

- **AI Agent 工具链、MCP 服务与零打包 Studio**
  - **官方 MCP Server（`@framex/mcp-server`）与 Agent 技能（[`skills/framex/SKILL.md`](./skills/framex/SKILL.md)）**：暴露 13 个工具（`framex_doctor`、`framex_scene_schema`、`framex_list_templates`、`framex_build_template`、`framex_validate_scene`、`framex_inspect_layout`、内存直出并附带原生 `image/png` 块的 `framex_render_still`、计算 SSIM/PSNR 与差异热图 PNG 的 `framex_compare_images`、`framex_render_video` 等）。
  - **实时 Scene JSON Schema（[`schemas/scene-document.schema.json`](./schemas/scene-document.schema.json)）与 5 套高完成度模板**：直接由 Rust `framex-ir` 派生（`sceneSchema` / `scene_schema`），内置 `explainer_slide`、`code_walkthrough`、`metrics_dashboard`、`vertical_karaoke`、`lower_third_overlay`（`buildTemplate` / `build_template`），新增 `stillBytes` / `still_bytes`、`compareImages` / `compare_images`、`doctor`、`Composition.fromSceneDocument`、非抛错 `validate` 与 Python 原生异步封装 `AsyncFramexSession` / `AsyncComposition`。
  - 内置 `inspectMedia`、`analyzeAudio`（SIMD `realfft` / BPM）、`parseCaptions` 与 `s.captions`、`highlightCode` 与 `s.codeBlock`、`s.chart` 与 `s.audioVisualizer` 以及零打包本地交互 `comp.preview()`。

- **双轨 GPU/CPU 加速与单遍多路输出**
  - **GPU 路径**：macOS Metal、Linux Vulkan → Headless EGL（零 X11/Wayland，自动发现容器内 NVIDIA GLVND）与 Windows Vulkan（自动过滤 `llvmpipe` 等软光栅），支持三缓冲异步 YUV420 着色器回读、VRAM 内 `RGBAF16` 运动模糊累加及硬件编解码。
  - **CPU 路径**：紧包围盒局部空间 LRU 图层缓存与 Matte 隔离、`Paragraph` 与 SVG `Path` 线程缓存、定点 `u16` 运动模糊累加、`peek_pixels()` 零拷贝直写 SIMD `AVFrame` 环形池、`mimalloc` 内存分配，以及基于 `frameKeys` 去重的分片无损 `libx264` 拼接。

---

## 安装指南

预编译的自包含 SDK 安装包（已将原生 `framex-runtime` 引擎与 FFmpeg 8 共享库完整打包封装于各平台包内）发布于 [GitHub Releases (`v0.3.0`)](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0)，同页附带 `SHA256SUMS.txt` 校验文件。

### 前置依赖

1. **语言运行时**：**Python `>= 3.10`** 或 **Node.js `>= 20`**（CI 实测于 Node 22）。
2. **FFmpeg 8 共享库（终端用户无需手动安装）**：从 `v0.3.0` 起，各平台 `.whl` 与 `.tgz` 均已**内置全量自包含**封装 FFmpeg 8 共享库（`v0.2.0` 仍需宿主预先配置 FFmpeg 8）；仅在[从源码构建](#从源码构建)时才需要本地开发库。无头 Linux 服务器建议安装 `fonts-noto-cjk` 以正常渲染中文文本。

### Python SDK (`framex`)

从 [Release `v0.3.0`](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0) 安装对应平台预编译 wheel：

```bash
# macOS (Apple Silicon arm64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-macosx_11_0_arm64.whl

# Linux (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-manylinux_2_35_x86_64.whl

# Windows (x86_64)
pip install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-0.3.0-py3-none-win_amd64.whl
```

### TypeScript SDK (`@framex/sdk`)

从 [Release `v0.3.0`](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0) 安装对应平台预编译 tarball：

```bash
# macOS (Apple Silicon arm64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-macos-arm64.tgz

# Linux (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-linux-x86_64.tgz

# Windows (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-windows-x86_64.tgz
```

> **提示：** macOS Intel (`x86_64`) 与 Linux `arm64` 用户请参考 [从源码构建](#从源码构建)。

---

## 快速上手

两套 SDK 提供对称的声明式 API，围绕 `FramexSession` 热会话完成 `validate → inspectLayout → grid → render` 高速迭代闭环。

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

    comp.validate()                                                # 1. Fail-closed 静态 + 着色器/Lottie 校验
    layout = comp.inspect_layout([0, 60, 119])                     # 2. 毫秒级排版溢出与文本截断自检
    assert not any(f["warnings"] for f in layout["frames"])
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)         # 3. 约 0.3s 输出审图拼图供视觉检查
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}]) # 4. 硬件/多核满速成片输出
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
<summary><strong>更多示例：转场编排、Agent 内置预设与本地交互预览</strong></summary>

#### 1. 重叠镜头转场 (`transition_series`)

```python
from framex import Composition, FramexSession, Transition

with FramexSession() as session:
    # 两段 60 帧场景重叠 15 帧 = 总长 105 帧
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

#### 2. 内置 Agent 预设 (`code_block` 与 `chart`)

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

#### 3. 零打包本地交互 Studio (`comp.preview()`)

```python
with comp.preview(open=True) as studio:
    print(f"Studio running at {studio.url} ({studio.backend})")
    input("Press Enter to stop...")
```

</details>

- 完整示例：[sdks/python/examples/showcase.py](./sdks/python/examples/showcase.py) · [sdks/typescript/examples/showcase.ts](./sdks/typescript/examples/showcase.ts)
- SDK 文档：[Python SDK README](./sdks/python/README.md) · [TypeScript SDK README](./sdks/typescript/README.md)

---

## 平台与格式支持

### 宿主平台矩阵

| 平台 | GPU 光栅后端 | 硬件编码 / 解码 | 预编译发布包 (`v0.3.0`) |
| --- | --- | --- | --- |
| **macOS Apple Silicon (`arm64`)** | Metal → CPU | VideoToolbox (`h264`, `hevc`) / 硬件解码 | `.whl` + `.tgz` |
| **macOS Intel (`x86_64`)** | Metal → CPU | VideoToolbox / 硬件解码 | 源码构建 |
| **Linux (`x86_64`)** | Vulkan → Headless EGL → CPU | NVENC、VAAPI、QSV / CUDA、VAAPI、QSV | `.whl` + `.tgz` |
| **Windows (`x86_64`)** | Vulkan → CPU | NVENC、QSV、AMF、MediaFoundation / D3D11VA、CUDA、QSV | `.whl` + `.tgz` |

> **Linux 无头 GPU 自动探测：** Linux 端按 `Vulkan → Headless EGL → CPU` 自动探测。在 Google Colab 或 NVIDIA Docker 等未挂载完整 Vulkan ICD（缺少 `10_nvidia.json`）的容器环境中，`framex` 会自动发现 `/usr/lib64-nvidia/libEGL_nvidia.so.0` 并零配置启用 **Headless EGL GPU** 渲染，无需 X11 或 Wayland；同时自动过滤 `llvmpipe` 等软件 Vulkan 光栅器，回落至高并发 Skia CPU 渲染。

### 输出编码与透明通道支持

| 编解码标识 (`codec`) | 常见封装格式 | 透明通道 (`alpha`) | 编码路径 |
| --- | --- | --- | --- |
| `h264` | `.mp4` | 不支持 | 硬件（`_videotoolbox`、`_nvenc`、`_qsv`、`_amf`、`_mf`）→ `libx264` |
| `h265` | `.mp4` / `.mov` | 不支持 | 硬件（`hevc_videotoolbox`、`hevc_nvenc`、`hevc_qsv`、`hevc_amf`、`hevc_mf`）→ `libx265` |
| `vp9` | `.webm` | 支持（`yuva420p`） | `libvpx-vp9` |
| `prores4444` | `.mov` | 支持（`yuva444p10le`） | `prores_ks` |
| `gif` | `.gif` | 支持（重复帧合并延时） | 纯 Rust `gif`（零 FFmpeg 依赖） |
| `webp` | `.webp` | 支持（VP8 / VP8L 无损） | 纯 Rust `webp-lossy` SIMD（零 FFmpeg 依赖） |

音频编码器支持：`aac`、`libopus`、`pcm_s16le`。

---

## 性能基准

### 核心实测摘要

| 场景 | 平台与配置 | 实测耗时 | 实测吞吐 | 说明 |
| --- | --- | ---: | ---: | --- |
| **720p 标准场景**（150 帧） | macOS x86_64 i7（纯 CPU `libx264`） | **0.80 s** | **186.40 fps** | 6.2× 实时 |
| **1080p 自动 GPU + 硬编**（150 帧） | macOS x86_64 i7 + Radeon Pro 5300M（`metal` / `h264_videotoolbox`） | **1.31 s** | **114.60 fps** | 三缓冲异步 GPU YUV420 直出 |
| **4K 纯 CPU 云端 CI**（90 帧，`3840×2160`） | Linux 4 vCPU Ubuntu 24.04（`x264 fast`，`chunks=2`） | **2.63 s** | **34.27 fps** | 4 核无 GPU Linux 超越实时 4K@30fps |
| **4K GPU + HEVC 硬编**（180 帧） | Apple Silicon M2 8 核（`metal` / `hevc_videotoolbox`） | **2.46 s** | **73.2 fps** | 达 M2 HEVC 硬件上限（`74.0 fps`）的 99% |
| **4K 无头云端 GPU**（180 帧） | Linux Colab（8 vCPU + Tesla T4，`hevc_nvenc`） | **3.35 s** | **53.72 fps** | 接近 2× 实时 4K@30fps；重度模糊光效提速 2.80× |
| **4K 8× 快门运动模糊**（30 帧） | macOS x86_64（`metal` VRAM `RGBAF16` / `h264_videotoolbox`） | **0.93 s** | **32.42 fps** | 较每帧 CPU 回读提速 12.19× |
| **Agent 热会话审图**（`still` / 6 帧 `grid`） | `FramexSession`（1080p 文本密集场景） | **0.13 s / 0.34 s** | — | 消除 `validate → still → grid → render` 冷启动开销 |

<details>
<summary><strong>完整实测矩阵与本地复现命令</strong></summary>

#### 1. Linux & Windows 云端 CI / Colab 4K (`3840×2160`) 实测

| 平台与实例配置 | 模式 | 耗时（实测） | 吞吐（实测） | 推算 3000 帧 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| **Linux CI**（4 vCPU Ubuntu 24.04 无 GPU，90 帧） | `x264 fast` (`chunks=2`) | **2.63 s** | **34.27 fps** | ~1.5 min | 4 核无 GPU Linux 超越实时 4K@30fps |
| **Windows CI**（4 vCPU Server x64 MSVC 无 GPU，90 帧） | `x264 fast` (`chunks=2`) | **2.66 s** | **33.84 fps** | ~1.5 min | 4 核无 GPU Windows 超越实时 4K@30fps |
| **Linux Colab**（8 vCPU Xeon，同 Remotion 画质，180 帧） | `x264 slow` (`auto chunks=2`) | **7.99 s** | **22.52 fps** | ~2.2 min | 较同款 Xeon 上 Remotion (`3.6 fps`) 快 **6.26×** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **HEVC NVENC** (CPU-4w / **Headless EGL GPU**) | **3.10 s / 3.35 s** | **58.13 / 53.72 fps** | ~52–56 s | 接近 **2× 实时 4K@30fps** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 重度模糊光效** (CPU-4w vs **Headless EGL GPU**) | 11.92 s → **4.26 s** | 15.10 → **42.22 fps** | ~71 s | **Headless EGL GPU 较 4 核 CPU 提速 2.80×** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 嵌套画中画** (`NVDEC` + **EGL GPU** + `NVENC`) | 11.62 s → **8.14 s** | 15.49 → **22.10 fps** | ~2.3 min | **全链路 NVIDIA GPU 较 CPU 再快 42.7%** |

#### 2. macOS Apple Silicon（M2 · 8 核 / 16GB RAM · 4K 180 帧）

| 模式 | 180 帧耗时 | 吞吐 | 推算 3000 帧 | 说明 |
| --- | ---: | ---: | ---: | --- |
| **无 GPU 纯 CPU** (`libx264 fast`, `chunks=2`) | **4.23 s** | **42.56–43.99 fps** | ~70 s | 零拷贝 `AVFrame` + 分片无损拼接 |
| **CPU-4w + H.264 VideoToolbox** (零拷贝 NV12) | **3.54 s** | **50.83 fps** | ~59 s | 达 M2 H.264 硬件上限 (`51.7 fps`) 的 98.3% |
| **Metal GPU + HEVC VideoToolbox** (零拷贝 NV12) | **2.46 s** | **73.2 fps** | ~41 s | 达 M2 HEVC 硬件上限 (`74.0 fps`) 的 99% |
| **单遍双路异构并发** (Metal + 4K VT + 1080p x264) | **3.60 s** | **49.97 fps** | ~60 s | GPU + Media Engine + CPU 三路并行 |

#### 3. 全画质与特效矩阵（`scripts/bench_matrix.py`，macOS x86_64 · 12 线程 i7 + Radeon Pro 5300M）

| 场景 | 耗时（内核） | 吞吐 | 后端 / 编码器 | 亮点 |
| --- | ---: | ---: | --- | --- |
| **720p 纯 CPU** (150 帧) | **0.80 s** | **186.40 fps** | `cpu` / `libx264` | 6.2× 实时，极速短片渲染 |
| **1080p 文本密集讲解片** (150 帧) | **1.77 s** | **84.98 fps** | `cpu` / `libx264` | `Paragraph` 缓存 + 惰性包围盒 + 紧 `cacheLayer` |
| **1080p 自动 GPU + 硬编** (150 帧) | **1.31 s** | **114.60 fps** | `metal` / `h264_videotoolbox` | 三缓冲异步 GPU YUV420 直出 |
| **1080p 重度模糊光效** (120 帧) | **1.36 s** | **88.33 fps** | `metal` / `h264_videotoolbox` | 较纯 CPU (`42.61 fps`) 提速 **2.07×** |
| **1080p SkSL 位移着色器** (90 帧) | **0.98 s** | **91.94 fps** | `metal` / `h264_videotoolbox` | `RuntimeEffect` 编译缓存 + GPU 管线 |
| **1080p ThorVG Lottie (60fps)** (120 帧) | **0.84 s** | **142.19 fps** | `metal` / `h264_videotoolbox` | 帧级 LRU + 懒 GPU 纹理提升 |
| **1080p 8× 快门运动模糊** (60 帧) | **0.83 s** | **72.31 fps** | `metal` / `h264_videotoolbox` | VRAM `RGBAF16` 累加，较 CPU 回读提速 **7.15×** |
| **4K 8× 快门运动模糊** (30 帧) | **0.93 s** | **32.42 fps** | `metal` / `h264_videotoolbox` | 超越 4K@30fps 实时，较每帧回读提速 **12.19×** |
| **4K 4× Alpha/Luma Matte 卡片** (60 帧) | **1.26 s / 2.86 s** | **47.74 / 20.94 fps** | `metal` / `cpu` | 紧包围盒遮罩隔离，纯 CPU 提速 **2.10×** |
| **Agent 热会话审图 (`still` / `grid` 6 帧)** | **0.13 s / 0.34 s** | — | `FramexSession` | 毫秒级迭代自检闭环 |
| **1080p 2.5D 多平面视差 + DoF + 光照** (90 帧) | **1.03 s / 1.70 s** | **87.46 / 52.84 fps** | `metal` / `cpu` | 统一针孔视差 + `preserve3d` 排序 + Blinn-Phong |

安装或源码构建 Python SDK 后，可在本地复现全部测试：

```bash
python scripts/ci_bench.py       # 跨平台 4K CPU 冒烟基准测试
python scripts/bench_matrix.py   # 全画质与特效基准矩阵
```

</details>

---

## 系统架构

```mermaid
flowchart LR
    SDK["Python / TypeScript SDK (framex / @framex/sdk)"] -->|"Framed MessagePack IPC (FRMX v1)"| RT["framex-runtime (内置原生引擎二进制)"]
    RT --> ENG["framex-engine (四阶段流水线 + SessionAssetCache)"]
    ENG --> IR["framex-ir (场景 IR、Fail-Closed 校验、动画求值)"]
    ENG --> REN["framex-render (Skia Metal/Vulkan/EGL/CPU、Taffy、ThorVG)"]
    ENG --> MED["framex-media (FFmpeg 8 FFI、SIMD YUV、音频 DSP、GIF/WebP)"]
    ENG --> OUT["输出: MP4 / WebM / ProRes / GIF / WebP / PNG / Studio 预览"]
```

### 工作区目录结构

| 路径 | 职责 |
| --- | --- |
| [`crates/framex-ir`](./crates/framex-ir) | 场景 IR Schema、`FRMX` v1 MessagePack 协议、fail-closed 校验、确定性 `interpolate` 与解析闭式 `spring` 求值 |
| [`crates/framex-render`](./crates/framex-render) | 双轨 Skia GPU（Metal / Vulkan / Headless EGL）与 CPU 光栅器、`taffy` Flexbox/Grid 排版、`measureText`/`fitText`/`inspectLayout`、ThorVG Lottie、SkSL 着色器、2.5D 多平面合成、Matte、Corner Pin 与 Mesh Warp |
| [`crates/framex-media`](./crates/framex-media) | 进程内 FFmpeg 8（`rsmpeg`）编解码与封装、硬件编解码能力探测、SIMD RGBA→YUV（`yuvutils-rs`）、纯 Rust `gif` 与 `webp-lossy` 编码、48 kHz 混音与 `biquad` DSP、`inspectMedia`、SIMD `realfft` `analyzeAudio` |
| [`crates/framex-engine`](./crates/framex-engine) | 四阶段重叠流水线、`frameKeys` 帧去重、CPU 分片无损拼接、常驻 `SessionAssetCache`、`still`/`grid`、`parseCaptions`（`subtp`）、`highlightCode`（`syntect` + `two-face`）、`tiny_http` 本地 Studio `preview()` |
| [`crates/framex-runtime`](./crates/framex-runtime) | 私有原生引擎入口（`--sdk-ipc` / `--sdk-session`，`mimalloc` 分配器），打包封装于 SDK 内部 |
| [`sdks/python`](./sdks/python) | 官方 Python SDK（`framex`，支持同步与 `AsyncFramexSession` / `AsyncComposition`） |
| [`sdks/typescript`](./sdks/typescript) | 官方 TypeScript SDK（`@framex/sdk`） |
| [`sdks/mcp-server`](./sdks/mcp-server) | 官方 Model Context Protocol 服务端（`@framex/mcp-server`） |
| [`schemas`](./schemas/scene-document.schema.json) | 由 Rust `framex-ir` 实时生成的 JSON Schema Draft 2020-12 |
| [`skills/framex`](./skills/framex/SKILL.md) | 面向 MCP、Python 与 TypeScript 的 AI Agent `SKILL.md` 指南 |
| [`scripts`](./scripts) | CI 冒烟基准、全画质基准矩阵与 wheel/产物验证脚本 |

---

## 从源码构建

仅在参与引擎开发或使用未提供预编译包的架构（如 macOS Intel `x86_64`、Linux `arm64`）时才需要从源码构建。

<details>
<summary><strong>各操作系统依赖准备：Rust、Node.js、Python 与 FFmpeg 8 共享开发库（与 CI 对齐）</strong></summary>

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
  # 如 bindgen 需要，请确保已安装 LLVM/libclang 且 LIBCLANG_PATH 指向 LLVM\bin
  ```

</details>

### 构建与测试命令

```bash
# 1. Rust 工作区测试与引擎二进制编译
cargo test --workspace
cargo build --release -p framex-runtime

# 2. TypeScript SDK 与 MCP Server (sdks/typescript, sdks/mcp-server)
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

## 贡献与开源许可

欢迎提交 Issue 与 Pull Request。提交前请确保本地通过 Rust 工作区测试、TypeScript SDK 测试与 Python SDK 单元测试（CI 会在 macOS Apple Silicon、Ubuntu 22.04 无头环境及 Windows MSVC 上执行全量验证）。

本项目依据 **GNU General Public License v3.0 or later** 开源发布，详见 [LICENSE](./LICENSE) 与第三方及 FFmpeg 源码声明 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
