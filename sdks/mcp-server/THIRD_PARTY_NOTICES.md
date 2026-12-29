# Third-Party Notices

This distribution of **framex** (`framex` for Python, `@framex/sdk` for Node.js/TypeScript, and `@framex/mcp-server` for MCP Agents) bundles or connects to the compiled native `framex-runtime` engine alongside dynamically linked media libraries.

**framex** itself is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)** — see `LICENSE`.

---

## Bundled & Linked GPL / Copyleft Components

Prebuilt binary wheels (`.whl`) and tarballs (`.tgz`) bundle the following FFmpeg 8 shared libraries and codecs (exact version depends on release target):

- **FFmpeg 8.0.1** (macOS release packages, built from official release tarball `https://ffmpeg.org/releases/ffmpeg-8.0.1.tar.xz` with `--enable-gpl`) and **FFmpeg 8.1 GPL Shared** (Linux and Windows release packages, from `https://github.com/BtbN/FFmpeg-Builds`)
  - License: **GNU General Public License v3.0 or later (GPL-3.0-or-later)** (because `--enable-gpl` and GPL codecs such as libx264/libx265 are enabled alongside compatible components)
  - Upstream: https://ffmpeg.org / https://github.com/BtbN/FFmpeg-Builds
- **x264 (`libx264`)**
  - License: **GNU General Public License v2.0 or later (GPL-2.0-or-later)**
  - Upstream: https://www.videolan.org/developers/x264.html
- **x265 (`libx265`)**
  - License: **GNU General Public License v2.0 or later (GPL-2.0-or-later)**
  - Upstream: https://www.videolan.org/developers/x265.html

### Corresponding Source Notice (GPL v3 §6)

Source code for framex is available at https://github.com/Muqian-Sun/framex.

Corresponding source archives and exact build scripts/configurations (`.github/workflows/release.yml` and `scripts/bundle_runtime.py`) for the FFmpeg builds bundled in framex releases are available from:
- framex repository: https://github.com/Muqian-Sun/framex
- FFmpeg upstream releases: https://ffmpeg.org/releases/
- BtbN FFmpeg-Builds: https://github.com/BtbN/FFmpeg-Builds

---

## Permissive Third-Party Components

`framex-runtime` and its bundled codecs also incorporate or link the following permissively licensed components:

- **libvpx** — BSD 3-Clause License (https://www.webmproject.org)
- **libopus** — BSD 3-Clause License (https://opus-codec.org)
- **Skia / skia-safe** — BSD 3-Clause / MIT (https://skia.org)
- **ThorVG / thorvg-sys** — MIT License (https://www.thorvg.org)
- **taffy** — MIT License (https://github.com/DioxusLabs/taffy)
- **syntect / two-face** — MIT / Apache-2.0 Licenses
- **yuvutils-rs** — BSD 3-Clause / Apache-2.0 Licenses
- **gif** — MIT / Apache-2.0 Licenses
- **webp-lossy** — MIT / Apache-2.0 Licenses
- **mimalloc** — MIT License
- **schemars** — MIT License (JSON Schema Draft 2020-12 generation)
- **iqa** — MIT / Apache-2.0 Licenses (SSIM / PSNR perceptual comparison)
- **base64** — MIT / Apache-2.0 Licenses
- **tiny_http / crossbeam / rayon / serde / rmp-serde** — MIT / Apache-2.0 Licenses
- **@modelcontextprotocol/sdk** & **zod** (in `@framex/mcp-server`) — MIT License
