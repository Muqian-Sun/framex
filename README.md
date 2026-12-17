# framex

跨平台（macOS / Linux / Windows）、无 GPU 与 GPU 双轨自适应的高性能原生 Rust 视频渲染引擎。

- **SDK-Only 契约（面向 AI Agent）**：对外仅允许通过官方 **TypeScript SDK (`@framex/sdk`)** 与 **Python SDK (`framex`)** 调用；私有引擎二进制 `framex-runtime` 支持单次 `--sdk-ipc` 与常驻 **`--sdk-session`（`FramexSession` 复用热进程与资产池，消除 Agent `validate → still → grid → render` 迭代冷启动）**，经 `FRMX` 协议握手 + MessagePack 二进制通信，拒绝裸命令行直调。
- **零 Chromium · 进程内 FFmpeg 8 FFI**：基于 `skia-safe` + `yuvutils-rs`（ARM NEON / x86 AVX2 SIMD）+ `rsmpeg` 进程内直连 `libavcodec` / `libavformat` / `libswscale` / `libswresample`，在 **720p / 1080p / 1440p / 4K 全画质** 彻底消除浏览器与跨进程管道瓶颈。
- **有 GPU 吃满 GPU，无 GPU 吃满全核 CPU**：
  - **有 GPU**：macOS Metal / Linux **Vulkan → Headless EGL（零 X11/Wayland，自动发现容器 NVIDIA GLVND）** / Windows Vulkan 硬件 GPU 离屏光栅化（自动过滤 `llvmpipe` 等软光栅）+ **三缓冲 GPU 异步 YUV420 着色器直出回读**（PCIe 回读带宽直降 62.5%，免 CPU RGBA→YUV）+ 独立顺序视频预解码线程 + VideoToolbox / NVENC / QSV / AMF / MediaFoundation 硬件编码（支持 `crf` / 码率与原生 NV12）+ 硬件解码；驱动异常自动无感降级 CPU。
  - **无 GPU**：`Arc` 全局共享素材 + 紧包围盒局部空间 LRU `cacheLayer` + 线程级 `Paragraph` 排版缓存 & SVG `Path` 缓存 + `peek_pixels()` 零拷贝读取 + Worker 线程内 SIMD 直写零拷贝 `AVFrame` 环形池（0 中间拷贝）+ 独立顺序视频预解码（消除多核 N× 重复解码）+ 全局 `mimalloc` + 去重加权均衡分片 `libx264` 与进程内无损合流 + 多路输出独立编码线程。
- **完整多媒体能力**：画风零耦合的 Skia 2D 特效（高斯模糊、阴影、混合模式、SVG、CJK 富文本）、外部视频素材嵌套（硬件解码 + 零 `mmap` 缓冲复用 + Skia `Data::new_with_owner` 零拷贝 + 多轨 48 kHz 立体声混音）、单遍多规格并发输出、透明通道视频（**WebM VP9 `yuva420p`** + **ProRes 4444 `.mov`**）。

## 4K (`3840×2160`) 多端实测性能

### macOS（本机 Apple M2 · 8 核 / 16GB RAM · 180 帧）

| 模式 | 180 帧耗时（实测） | 吞吐（实测） | 推算 3000 帧（100s） | 说明 |
| --- | ---: | ---: | ---: | --- |
| **无 GPU 纯 CPU** (`libx264 fast`, `chunks=2`, 空闲负载) | **4.23 s** | **42.56–43.99 fps** | ~70 s | 零拷贝 `AVFrame` + 分片无损拼接 |
| **CPU-4w + H.264 VideoToolbox** (零拷贝 NV12) | **3.54 s** | **50.83 fps** | ~59 s | 达 M2 H.264 硬件上限 (`51.7 fps`) 的 98.3% |
| **CPU-4w / Metal GPU + HEVC VideoToolbox** (零拷贝 NV12) | **2.46–2.48 s** | **72.5–73.2 fps** | ~41 s | 达 M2 HEVC 硬件上限 (`74.0 fps`) 的 99% |
| **单遍双路异构并发** (Metal GPU + 4K VT + 1080p x264) | **3.60 s** | **49.97 fps** | ~60 s | GPU + Media Engine + CPU 三路并行 |
| **4K 嵌套画中画** (4K H.264 VT 硬解 + SIMD + Metal + 4K HEVC VT) | **12.80 s** | **14.07 fps** | ~3.5 min | 端到端 4K 硬解→合成→4K 硬编（高负载下实测） |
| **Agent 审图拼图 (`grid`, 6 帧 SDK 端到端)** | **0.31–0.56 s** | — | — | 内核耗时 `251–486 ms` |

### Linux & Windows 云端实机（FFmpeg 8.1 + `mimalloc` + 零拷贝 `AVFrame`）

| 平台与实例配置 | 模式 | 耗时（实测） | 吞吐（实测） | 推算 3000 帧 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| **Linux Colab**（8 vCPU Xeon，纯 CPU，180 帧） | `x264 fast` (`auto chunks=2`) | **7.33 s** | **24.54 fps** | ~2.0 min | 零拷贝 `AVFrame` + AVX2 SIMD + `mimalloc` |
| **Linux Colab**（8 vCPU Xeon，纯 CPU，180 帧） | `x264 fast + 20% dedup` | **7.15 s** | **25.19 fps** | ~2.0 min | 去重加权均衡分片生效（优化前 `7.60s`） |
| **Linux Colab**（8 vCPU Xeon，同 Remotion 画质，180 帧） | `x264 slow` (`auto chunks=2`) | **7.99 s** | **22.52 fps** | ~2.2 min | 较同款 Xeon 上 Remotion (`3.6 fps`) 快 **6.26×** |
| **Linux Colab**（8 vCPU Xeon，6 帧） | `grid` 审图拼图（SDK 端到端） | **0.26 s** | — | — | 内核 `243 ms` |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **HEVC NVENC** (CPU-4w / **Headless EGL GPU**) | **3.10 s / 3.35 s** | **58.13 / 53.72 fps** | ~52–56 s | 轻量矢量达近 **2× 实时 4K@30fps**，HEVC 体积仅 `0.69–0.71 MB` |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 重度模糊光效** (CPU-4w vs **Headless EGL GPU**) | 11.92 s → **4.26 s** | 15.10 → **42.22 fps** | ~71 s | **Headless EGL 真 GPU 点亮，较 4 核 CPU 暴涨 2.80×** |
| **Linux Colab T4**（8 vCPU + Tesla T4，180 帧） | **4K 嵌套画中画** (`CUDA NVDEC` + **EGL GPU** + `HEVC NVENC`) | 11.62 s → **8.14 s** | 15.49 → **22.10 fps** | ~2.3 min | **全链路 NVIDIA GPU（NVDEC + EGL + NVENC）较 CPU 再快 42.7%** |
| **Linux CI**（4 vCPU Ubuntu 24.04 裸机无 GPU，90 帧） | `x264 fast` (`chunks=2, 4w`) | **3.53 s** | **25.50 fps** | ~2.0 min | 实测自动过滤 Mesa `llvmpipe` 软光栅，保持多核 CPU 满速 |
| **Windows CI**（4 vCPU Server x64 MSVC 无 GPU，90 帧） | `x264 fast` (`chunks=2, 4w`) | **2.85 s** | **31.52 fps** | ~1.6 min | 无 GPU 4 核 Windows 超越实时 4K@30fps |

> 注：Linux 端按 `Vulkan → Headless EGL → CPU` 自动探测。在 Google Colab / NVIDIA Docker 等未挂载完整 Vulkan ICD 且缺失 `10_nvidia.json` 的容器里，`framex` 自动发现 `/usr/lib64-nvidia/libEGL_nvidia.so.0` 并零配置点亮 **Headless EGL GPU**（实测识别 `Tesla T4/PCIe/SSE2`，无 X11/Wayland 需求）。

## 构建内核

```bash
cargo test --workspace
cargo build --release -p framex-runtime
```

## TypeScript SDK (`sdks/typescript`)

```bash
cd sdks/typescript && npm install && npm run typecheck && npm run build && npm test
```

完整示例见 [sdks/typescript/examples/showcase.ts](sdks/typescript/examples/showcase.ts)（支持 `new FramexSession()` 常驻会话复用）。

## Python SDK (`sdks/python`)

```bash
cd sdks/python && uv venv && uv pip install -e . && .venv/bin/python -W error -m unittest discover -s tests -v
```

全画质基准测试（720p / 1080p / 1440p / 4K / 文本密集 / 重模糊 / 画中画 / 多路输出 / Agent `FramexSession` 审图）：

```bash
python scripts/bench_matrix.py
```

完整示例见 [sdks/python/examples/showcase.py](sdks/python/examples/showcase.py)。
