# framex

跨平台（macOS / Linux / Windows）、无 GPU 与 GPU 双轨自适应的高性能原生 Rust 程序化视频渲染引擎，面向 **AI Agent / 代码驱动视频生成** 工作流，彻底替代 Remotion / Headless Chromium，在 **720p / 1080p / 1440p / 4K 全画质** 与各类动效负载下实现原生满速渲染。

- **纯 SDK 对外封装（内核完全私有）**：原生 Rust + Skia + FFmpeg 8 渲染内核严格私有封装于官方 **TypeScript SDK (`@framex/sdk`)** 与 **Python SDK (`framex`)** 内部，不向 AI Agent 或最终用户暴露任何底层二进制路径、CLI 命令行或传输协议；内置 **`FramexSession`** 常驻热会话复用引擎状态与资产池，消除 Agent `probe → validate → still → grid → render` 迭代冷启动。
- **零 Chromium · 进程内 FFmpeg 8 FFI**：引擎内部基于 `skia-safe` + `thorvg-sys`（跨平台 Lottie）+ `biquad`（音频 DSP）+ `yuvutils-rs`（ARM NEON / x86 AVX2 SIMD）+ `rsmpeg` 进程内直连 `libavcodec` / `libavformat` / `libswscale` / `libswresample`，在 **720p / 1080p / 1440p / 4K 全画质** 彻底消除浏览器与跨进程管道开销。
- **有 GPU 吃满 GPU，无 GPU 吃满全核 CPU**：
  - **有 GPU**：macOS Metal / Linux **Vulkan → Headless EGL（零 X11/Wayland，自动发现容器 NVIDIA GLVND）** / Windows Vulkan 硬件离屏光栅化（自动过滤 `llvmpipe` 等软光栅）+ **三缓冲 GPU 异步 YUV420 着色器直出回读**（PCIe 回读带宽直降 62.5%，免 CPU RGBA→YUV）+ **VRAM 内 `RGBAF16` 运动模糊累加直连异步 YUV420**（4K 8× 运动模糊提速 **12×**）+ 独立顺序视频预解码 + VideoToolbox / NVENC / QSV / AMF / MediaFoundation 硬件编码（支持 `crf` / 码率与原生 NV12）+ 硬件解码；驱动异常自动无感降级 CPU。
  - **无 GPU**：`Arc` 全局共享素材 + 紧包围盒局部空间 LRU `cacheLayer` & 紧包围盒 Matte 离屏隔离 + 线程级 `Paragraph` 排版缓存 & SVG `Path` 缓存 + `u16` 定点位移零分配运动模糊累加 + `peek_pixels()` 零拷贝读取 + Worker 线程内 SIMD 直写零拷贝 `AVFrame` 环形池 + 独立顺序视频预解码 + 全局 `mimalloc` + 去重加权均衡分片 `libx264` 与进程内无损合流 + 多路输出独立编码线程。
- **完整影视级 2D / 2.5D 合成、自动排版与多媒体能力**：
  - **声明式多镜头剪辑与转场（`series` / `transitionSeries`）**：内置 `Transition.fade` / `slide` / `wipe` / `flip`（真 2.5D 背面剔除翻页） / `clockWipe`（SVG 扇形时钟扫过） / `zoom` / `none`，支持多镜头重叠拼接并自动生成**跨转场音频交叉淡化（Audio Crossfade）**。
  - **纯 Rust W3C Flexbox / CSS Grid 自动排版 & 文字测量自愈**：内置 `taffy` 布局引擎（`flex` / `grid` 容器、百分比/像素/弹性 `fr`/`minmax`/`repeat` 轨道、嵌套容器、`clipContent`、基于 Skia 真实字形塑形的自动换行测量），支持斜体、下划线/删除线/上划线、文本背景胶囊高亮与 `ellipsis` 省略号；提供 `measureText` / `fitText`（单行 & 多行二分自适应字号）以及面向 AI Agent 自检修复的 `inspectLayout`（毫秒级输出节点坐标与 `TEXT_TRUNCATED` / `CONTENT_OVERFLOW` / `OUT_OF_CANVAS` 告警）。
  - **真 2.5D 多平面合成 & 形变**：统一针孔多平面视差相机（`camera` 平移/缩放/3D 倾角/`lookAt`/`fov` + **景深对焦模糊 DoF** `focusZ`/`aperture`）、`preserve3d` 动态相机空间深度排序、3D 锚点 `anchorZ`、`backfaceCulling` 双面翻转卡片背面剔除、`light25d` Blinn-Phong 表面光照，以及斜切（`skewX/Y`）、四点透视 **Corner Pin**、**Mesh Warp**（Coons Patch 12 控制点曲面 & 任意 `cols×rows` 网格变形）。
  - **玻璃拟态、遮罩、特效与着色器**：原生 **`backdropBlur` 毛玻璃（Skia `SaveLayerRec::backdrop`）**、四角独立圆角（`radius: [tl, tr, br, bl]`）、渐变/纹理/SkSL 描边（`stroke.fill`）、动画可反转裁剪（Rect/Circle/SVG Path）、**Alpha / Luma / Inverted Mattes**、**SkSL `RuntimeEffect`** 自定义片元着色器（支持 `u_time`/`u_frame`/`u_resolution` 与图像 uniform，校验期 fail-closed 编译检查）、色彩矩阵调色（`brightness/contrast/saturation/hueRotate/exposure/matrix`）、形态学描边（`outline`）、高斯模糊、投影、25 种混合模式。
  - **动态矢量、路径运动、Lottie 与动图**：原生 **`MotionPath`**（基于 Skia `PathMeasure::pos_tan` 沿 SVG 曲线自动定位与切线旋转）、SVG 动态路径与 **路径修剪（`trimStart/End/Offset`）** + 虚线相位动画、**ThorVG 原生跨平台 Lottie**（带帧级 LRU 缓存与按需 GPU 纹理提升）、Sprite Sheet 裁剪、字节预算 LRU 流式 **ImageSequence**，以及 **动图 GIF / Animated WebP 原生输入解码与透明导出**。
  - **影视快门运动模糊 & 音频 DSP**：全局或按图层选择性 **Shutter-Angle Motion Blur**（2–32 子采样，支持快门角度/相位）、嵌套视频画中画 + 多轨 48 kHz 立体声混音（动态音量包络、W3C 立体声声像 `pan`、实时动态 `biquad` 低通/高通滤波器）、单遍多规格并发输出（MP4 / WebM / ProRes / GIF / WebP）、透明通道视频与动图（**WebM VP9 `yuva420p`** + **ProRes 4444 `.mov`** + **透明 GIF / 透明 Animated WebP**）。
  - **媒体分析、字幕卡拉 OK、Agent 组件预设与本地预览**：进程内 **`inspectMedia`**（视频/音频/图片/SVG/动图元信息探测）、SIMD **`analyzeAudio`**（`realfft` 逐帧 RMS / 对数频带频谱 / Spectral Flux 节拍与 BPM 检测）、**`parseCaptions` + `captions`**（`subtp` 原生解析 SRT / WebVTT 含行内时间戳 / Whisper JSON + CJK 分词分页与卡拉 OK 胶囊高亮）、**`highlightCode` + `codeBlock`**（纯 Rust `syntect` + `two-face` 100+ 语言与 30+ 主题代码卡片）、**`chart`**（Heckbert 刻度 + Fritsch-Carlson 单调三次样条柱状/折线/面积/环饼图）、**`audioVisualizer`**（频谱柱/镜像柱/波形/环形），以及零打包内置 **`comp.preview()`** 本地交互 Studio（内存直出 PNG 帧 + 同步混音试听 + 实时 `inspectLayout` 边界框与溢出告警叠加）。

---

## AI Agent 快速上手（`FramexSession` 热会话闭环）

### Python SDK (`framex`)

```python
from framex import Composition, Easing, FramexSession, anim

with FramexSession() as session:
    comp = (
        Composition("Demo", 1920, 1080, 30, 120, background="#090F1D", session=session)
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
            shadow={"offset_y": 14, "blur": 28, "color": "rgba(56,189,248,0.35)"},
        )
        s.text(
            text="framex · Native Rust + Skia + FFmpeg 8",
            x=120,
            y=160,
            font_size=56,
            font_weight=700,
            color="#F8FAFC",
        )

    comp.validate()                                                # 1. Fail-closed 静态 + SkSL/Lottie 校验
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)         # 2. ~0.3s 生成审图拼图供 Agent 视觉自检
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}]) # 3. 硬件/多核满速出片
```

### TypeScript SDK (`@framex/sdk`)

```ts
import { Composition, Easing, FramexSession, anim } from '@framex/sdk';

const session = new FramexSession();
try {
  const comp = new Composition({
    id: 'Demo', width: 1920, height: 1080, fps: 30, totalFrames: 120,
    background: '#090F1D', session,
  })
    .motionBlur({ samples: 8 })
    .sequence(0, 120, (s) => {
      s.rect({
        x: anim.interpolate([0, 119], [120, 1280], { easing: Easing.expoOut }),
        y: 340, width: 480, height: 280, radius: 28, fill: '#38BDF8',
      });
      s.text({
        text: 'framex · Native Rust + Skia + FFmpeg 8',
        x: 120, y: 160, fontSize: 56, fontWeight: 700, color: '#F8FAFC',
      });
    });

  await comp.validate();
  await comp.grid('qc_grid.png', [0, 30, 60, 90, 119], { cols: 3 });
  await comp.render({ outputs: [{ path: 'out.mp4', codec: 'h264', crf: 20 }] });
} finally {
  await session.close();
}
```

---

## 全画质与多端实测性能

### 1. Linux & Windows 云端 CI / 实机 4K (`3840×2160`) 实测

| 平台与实例配置 | 模式 | 耗时（实测） | 吞吐（实测） | 推算 3000 帧 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| **Linux CI**（4 vCPU Ubuntu 24.04 无 GPU，90 帧） | `x264 fast` (`chunks=2`) | **2.63 s** | **34.27 fps** | ~1.5 min | 4 核无 GPU Linux 超越实时 4K@30fps |
| **Windows CI**（4 vCPU Server x64 MSVC 无 GPU，90 帧） | `x264 fast` (`chunks=2`) | **2.66 s** | **33.84 fps** | ~1.5 min | 4 核无 GPU Windows 超越实时 4K@30fps |
| **Linux Colab**（8 vCPU Xeon，同 Remotion 画质，180 帧） | `x264 slow` (`auto chunks=2`) | **7.99 s** | **22.52 fps** | ~2.2 min | 较同款 Xeon 上 Remotion (`3.6 fps`) 快 **6.26×** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **HEVC NVENC** (CPU-4w / **Headless EGL GPU**) | **3.10 s / 3.35 s** | **58.13 / 53.72 fps** | ~52–56 s | 接近 **2× 实时 4K@30fps** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 重度模糊光效** (CPU-4w vs **Headless EGL GPU**) | 11.92 s → **4.26 s** | 15.10 → **42.22 fps** | ~71 s | **Headless EGL GPU 较 4 核 CPU 提速 2.80×** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 嵌套画中画** (`NVDEC` + **EGL GPU** + `NVENC`) | 11.62 s → **8.14 s** | 15.49 → **22.10 fps** | ~2.3 min | **全链路 NVIDIA GPU 较 CPU 再快 42.7%** |

### 2. macOS Apple Silicon（M2 · 8 核 / 16GB RAM · 4K 180 帧）

| 模式 | 180 帧耗时 | 吞吐 | 推算 3000 帧 | 说明 |
| --- | ---: | ---: | ---: | --- |
| **无 GPU 纯 CPU** (`libx264 fast`, `chunks=2`) | **4.23 s** | **42.56–43.99 fps** | ~70 s | 零拷贝 `AVFrame` + 分片无损拼接 |
| **CPU-4w + H.264 VideoToolbox** (零拷贝 NV12) | **3.54 s** | **50.83 fps** | ~59 s | 达 M2 H.264 硬件上限 (`51.7 fps`) 的 98.3% |
| **Metal GPU + HEVC VideoToolbox** (零拷贝 NV12) | **2.46 s** | **73.2 fps** | ~41 s | 达 M2 HEVC 硬件上限 (`74.0 fps`) 的 99% |
| **单遍双路异构并发** (Metal + 4K VT + 1080p x264) | **3.60 s** | **49.97 fps** | ~60 s | GPU + Media Engine + CPU 三路并行 |

### 3. 全画质 + P0/P1 专项矩阵（macOS x86_64 · 12 线程 i7 + Radeon Pro 5300M）

| 场景（`scripts/bench_matrix.py`） | 耗时（内核） | 吞吐 | 后端 / 编码器 | 亮点 |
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
| **1080p 真 2.5D 多平面视差 + DoF + 光照** (90 帧) | **1.03 s / 1.70 s** | **87.46 / 52.84 fps** | `metal` / `cpu` | 统一针孔视差 + `preserve3d` 排序 + Blinn-Phong |
| **1080p 真 3D PBR 场景 (4× MSAA + 接触阴影)** (90 帧) | **2.91 s / 3.29 s** | **30.90 / 27.36 fps** | `metal` / `cpu` | L1 `32×32` Z-Buffer + GGX PBR + IBL + SVG 3D 挤出 |
| **4K 真 3D PBR 场景 (4× MSAA + 接触阴影)** (30 帧) | **3.34 s** | **8.98 fps** | `metal` / `h264_videotoolbox` | 紧包围盒裁剪 + 零外部依赖原生 3D 光栅 |

> 注：Linux 端按 `Vulkan → Headless EGL → CPU` 自动探测。在 Google Colab / NVIDIA Docker 等未挂载完整 Vulkan ICD 且缺失 `10_nvidia.json` 的容器里，`framex` 自动发现 `/usr/lib64-nvidia/libEGL_nvidia.so.0` 并零配置点亮 **Headless EGL GPU**（无 X11/Wayland 需求）。

---

## 贡献者本地源码构建与测试

> 注：终端开发者与 AI Agent 仅需直接安装 `@framex/sdk` 或 `framex` 包（底层原生引擎已自包含封装）；以下仅用于引擎内核源码贡献者开发与验证。

```bash
cargo test --workspace
cargo build --release
```

### TypeScript SDK (`sdks/typescript`)

```bash
cd sdks/typescript && npm install && npm run typecheck && npm run build && npm test
```

完整示例见 [sdks/typescript/examples/showcase.ts](sdks/typescript/examples/showcase.ts)。

### Python SDK (`sdks/python`)

```bash
cd sdks/python && python -m pip install -e . && python -W error -m unittest discover -s tests -v
```

全画质 + P0/P1 基准矩阵：

```bash
python scripts/bench_matrix.py
```

完整示例见 [sdks/python/examples/showcase.py](sdks/python/examples/showcase.py)。

## 开源许可

本项目以 **GNU GPL v3.0 or later** 开源发布，详见 [LICENSE](LICENSE)。
