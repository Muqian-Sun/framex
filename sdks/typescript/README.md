<div align="center">

# @framex/sdk (TypeScript SDK)

**Official TypeScript SDK for the [framex](https://github.com/Muqian-Sun/framex) cross-platform Rust + Skia + FFmpeg 8 programmatic video engine.**

[![Release](https://img.shields.io/github/v/release/Muqian-Sun/framex?color=38BDF8)](https://github.com/Muqian-Sun/framex/releases)
[![TypeScript](https://img.shields.io/badge/typescript-Node%2020%2B-3178C6?logo=typescript&logoColor=white)](https://github.com/Muqian-Sun/framex/tree/main/sdks/typescript)
[![ESM](https://img.shields.io/badge/module-ESM-F59E0B)](https://github.com/Muqian-Sun/framex/blob/main/sdks/typescript/package.json)
[![License: GPL v3+](https://img.shields.io/github/license/Muqian-Sun/framex?color=22C55E)](https://github.com/Muqian-Sun/framex/blob/main/LICENSE)

[Documentation](https://github.com/Muqian-Sun/framex/blob/main/README.md) · [中文文档](https://github.com/Muqian-Sun/framex/blob/main/README.zh-CN.md) · [Releases](https://github.com/Muqian-Sun/framex/releases/tag/v0.3.0)

</div>

---

Each platform tarball embeds the self-contained native `framex-runtime` engine binary and FFmpeg 8 shared libraries directly inside `@framex/sdk` and exposes a strict ESM TypeScript API without leaking raw binary paths, CLI flags, or IPC wire details.

## Installation

### Prerequisites

- **Node.js `>= 20`** (tested on Node 22 in CI; `@msgpack/msgpack` is installed automatically)
- **FFmpeg 8 shared libraries (bundled in `v0.3.0+`)**: Prebuilt `v0.3.0` tarballs already embed the required FFmpeg 8 shared libraries (end users do not need a separate FFmpeg install; `v0.2.0` required host-installed FFmpeg 8). Manual FFmpeg 8 dev libraries are only needed when building from source, and `fonts-noto-cjk` is recommended on headless Linux servers for CJK text.

### Install Prebuilt Tarball (`v0.3.0`)

```bash
# macOS (Apple Silicon arm64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-macos-arm64.tgz

# Linux (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-linux-x86_64.tgz

# Windows (x86_64)
npm install https://github.com/Muqian-Sun/framex/releases/download/v0.3.0/framex-sdk-0.3.0-windows-x86_64.tgz
```

For unsupported architectures (macOS Intel `x86_64`, Linux `arm64`) or local development, see [Building from Source](https://github.com/Muqian-Sun/framex/blob/main/README.md#building-from-source).

---

## Quick Start

```ts
import { Composition, Easing, FramexSession, anim, probe } from '@framex/sdk';

const session = new FramexSession();
try {
  const host = await probe({ session });
  const comp = new Composition({
    id: 'AgentVideo',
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
            text: `Hello from framex (${host.gpu_backend})`,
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
  await comp.still('frame0.png', { frame: 0 });
  await comp.grid('qc_grid.png', [0, 30, 60, 90, 119], { cols: 3 });
  await comp.render({ outputs: [{ path: 'out.mp4', codec: 'h264', crf: 20 }] });
} finally {
  await session.close();
}
```

To inspect frames and mixed audio interactively in a local Studio browser tab without any bundler:

```ts
const studio = await comp.preview({ open: true });
console.log('Studio:', studio.url);
// call `await studio.close()` when finished
```

---

## API Overview

| Category | Public Symbols |
| --- | --- |
| **Session & Composition** | `FramexSession`, `Composition`, `SequenceBuilder`, `PreviewHandle` |
| **Layers & Auto-Layout** | `s.rect`, `s.circle`, `s.polygon`, `s.path`, `s.text`, `s.image`, `s.imageSequence`, `s.video`, `s.meshWarp`, `s.lottie`, `s.group`, `s.flex`, `s.grid`, `s.subSequence` |
| **Timeline & Transitions** | `comp.sequence`, `comp.series`, `comp.transitionSeries`, `Composition.fromSceneDocument`, `Transition` (`none`, `fade`, `slide`, `wipe`, `flip`, `clockWipe`, `zoom`) |
| **Templates & Presets** | `explainerSlide`, `codeWalkthrough`, `metricsDashboard`, `verticalKaraoke`, `lowerThirdOverlay`, `listTemplates`, `buildTemplate`, `s.captions`, `s.codeBlock`, `s.chart`, `s.audioVisualizer`, `heckbertNiceTicks`, `monotoneCubicSvgPath` |
| **Inspection & Output** | `doctor`, `probe`, `sceneSchema`, `compareImages`, `inspectMedia`, `analyzeAudio`, `parseCaptions`, `highlightCode`, `measureText`, `fitText`, `comp.validate({ throwOnError })`, `comp.inspectLayout`, `comp.still`, `comp.stillBytes`, `comp.grid`, `comp.render`, `comp.preview` |
| **Animation & Color** | `anim` (`constant`, `interpolate`, `spring`, `samples`, `colorKeyframes`, `stringSamples`), `Easing` (`linear`, `quadIn`, `quadOut`, `quadInOut`, `cubicIn`, `cubicOut`, `cubicInOut`, `expoOut`, `backOut`, `cubicBezier`), `parseColor` |
| **Errors & Types** | `FramexError`, `Diagnostic`, `SceneDocument`, `RenderResult`, `HostProbeReport`, `DoctorReport`, `StillBytesResult`, `ImageDiffReport`, `MediaInfo`, `AudioAnalysisReport`, `ParsedCaptions`, `HighlightedCode`, `LayoutInspectResult`, `TextMetrics`, `FitTextResult`, `TemplateSummary`, `PreviewReadyInfo` |

---

## Examples & Testing

- Runnable showcase: [examples/showcase.ts](./examples/showcase.ts)
- Run typecheck, build, and tests (after building `framex-runtime` or installing a release tarball):

```bash
npm ci
npm run typecheck
npm run build
npm test
```

## License

Licensed under the **GNU General Public License v3.0 or later** — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
