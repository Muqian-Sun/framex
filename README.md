# framex

跨平台（macOS / Linux / Windows）、无 GPU 与 GPU 双轨自适应的高性能原生 Rust 视频渲染引擎。

- **SDK-Only 契约**：对外仅允许通过官方 **TypeScript SDK (`@framex/sdk`)** 与 **Python SDK (`framex`)** 调用；私有引擎二进制 `framex-runtime` 由 SDK 自动拉起并经 `FRMX` 协议握手 + MessagePack 二进制通信，拒绝裸命令行直调。
- **零 Chromium · 进程内 FFmpeg 8 FFI**：基于 `skia-safe` + `yuvutils-rs`（ARM NEON / x86 AVX2 SIMD）+ `rsmpeg` 进程内直连 `libavcodec` / `libavformat` / `libswscale` / `libswresample`，彻底消除浏览器与跨进程管道瓶颈。
- **有 GPU 吃满 GPU，无 GPU 吃满全核 CPU**：
  - **有 GPU**：macOS Metal / Linux & Windows Vulkan 硬件 GPU 离屏光栅化（自动过滤 `llvmpipe` 等软 Vulkan）+ VideoToolbox / NVENC / VAAPI / QSV / MediaFoundation 硬件编码（原生 NV12 布局）+ VideoToolbox / CUDA NVDEC / VAAPI / D3D11VA / QSV 硬件解码；驱动异常自动无感降级 CPU。
  - **无 GPU**：`Arc` 全局共享素材与有界 LRU `cacheLayer` + `peek_pixels()` 零拷贝读取 + Worker 线程内并行 SIMD 直出紧凑 YUV（4K 通道体积直降 62.5%：31.6 MB → 11.9 MB）+ 全核分片并行 `libx264` 与进程内无损合流。
- **完整多媒体能力**：画风零耦合的 Skia 2D 特效（高斯模糊、阴影、混合模式、SVG、CJK 富文本）、外部视频素材嵌套（硬件解码 + SIMD NV12/YUV420P 转 RGBA + 画中画 + 多轨 48 kHz 立体声混音）、单遍多规格并发输出、透明通道视频（**WebM VP9 `yuva420p`** + **ProRes 4444 `.mov`**）。

## 4K (`3840×2160`, 180 帧) 多端实测性能

### macOS（本机 Apple M2 · 8 核 / 16GB RAM）

| 模式 | 180 帧耗时（实测） | 吞吐（实测） | 推算 3000 帧（100s） | 说明 |
| --- | ---: | ---: | ---: | --- |
| **无 GPU 纯 CPU** (`libx264 fast`, `chunks=2`, 4w，空闲负载) | **4.23 s** | **42.56 fps** | ~70 s | 全程零 GPU，进程内 SIMD YUV + 分片无损拼接 |
| **CPU-4w + H.264 VideoToolbox** (Worker 内 NV12 SIMD) | **3.54 s** | **50.83 fps** | ~59 s | 达 M2 H.264 硬件上限 (`51.7 fps`) 的 98.3% |
| **CPU-4w / Metal GPU + HEVC VideoToolbox** (Worker 内 NV12 SIMD) | **2.46–2.48 s** | **72.5–73.2 fps** | ~41 s | 达 M2 HEVC 硬件上限 (`74.0 fps`) 的 99% |
| **单遍双路异构并发** (Metal GPU + 4K VT + 1080p x264) | **3.60 s** | **49.97 fps** | ~60 s | GPU + Media Engine + CPU 三路并行 |
| **4K 嵌套画中画** (4K H.264 VT 硬解 + SIMD + Metal + 4K HEVC VT) | **12.80 s** | **14.07 fps** | ~3.5 min | 端到端 4K 硬解→合成→4K 硬编（高系统负载下实测） |
| **Agent 审图拼图 (`grid`, 6 帧 SDK 端到端)** | **0.31–0.56 s** | — | — | 内核耗时 `251–486 ms` |

### Linux（Google Colab 云端实机 · Ubuntu 24.04 x86_64 + FFmpeg 8.1）

| 实例配置 | 模式 | 180 帧耗时（实测） | 吞吐（实测） | 推算 3000 帧 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| **Colab 8 vCPU Xeon**（纯 CPU，无 GPU 路径） | `x264 fast` (`auto chunks=2`) | **7.37 s** | **24.41 fps** | ~2.0 min | Worker 内 AVX2 SIMD YUV（较优化前 `8.45s` 再提速 14.6%） |
| **Colab 8 vCPU Xeon**（纯 CPU，同 Remotion 画质） | `x264 slow` (`auto chunks=2`) | **8.23 s** | **21.88 fps** | ~2.3 min | 较同款 Xeon 上 Remotion (`3.6 fps`) 快 **6.1×** |
| **Colab 8 vCPU Xeon** | `grid` 6 帧审图拼图 | **0.29 s** | — | — | 内核 `268 ms` |
| **Colab T4 High-RAM**（8 vCPU + Tesla T4） | **H.264 / HEVC NVENC** (NV12 SIMD) | **3.11 s** | **57.93 fps** | ~52 s | 接近 **2× 实时 4K@30fps**；HEVC 体积仅 `0.69 MB` |
| **Colab T4 High-RAM**（8 vCPU + Tesla T4） | **4K 嵌套画中画** (CUDA NVDEC + HEVC NVENC) | **14.62 s** | **12.32 fps** | ~4.1 min | 实测点亮 `cuda` 硬解 + AVX2 SIMD + `hevc_nvenc` |
| **Colab T4 标准版**（仅 2 vCPU + Tesla T4，优化前基线） | 纯 CPU `x264 fast` vs HEVC NVENC | 29.72 s → 7.07 s | 6.06 → 25.47 fps | ~2.0 min | 低核场景自动启用 2-worker 重叠调度 |

> 注：Google Colab 容器仅挂载了 NVIDIA CUDA / NVENC / NVDEC / GLX 库，未暴露完整 NVIDIA Vulkan ICD（`vk_icdGetInstanceProcAddr` 缺失），因此上述 Colab GPU 实测中 `framex` 自动验证了 Vulkan 降级路径（无报错平滑回退多核 CPU Skia + AVX2 SIMD + NVENC `57.93 fps`）。完整 Linux Vulkan 离屏 GPU 压测需在装有完整 NVIDIA/AMD Vulkan 驱动的裸机或容器环境中实测。

## 构建内核

```bash
cargo test --workspace
cargo build --release -p framex-runtime
```

## TypeScript SDK (`sdks/typescript`)

```bash
cd sdks/typescript && npm install && npm run typecheck && npm test
```

完整示例见 [sdks/typescript/examples/showcase.ts](sdks/typescript/examples/showcase.ts)。

## Python SDK (`sdks/python`)

```bash
cd sdks/python && uv venv && uv pip install -e . && .venv/bin/python -W error -m unittest discover -s tests -v
```

完整示例见 [sdks/python/examples/showcase.py](sdks/python/examples/showcase.py)。
