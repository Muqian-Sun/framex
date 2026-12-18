# @framex/sdk (TypeScript SDK)

Official TypeScript SDK for the **framex** programmatic video rendering engine, designed for **AI Agent** and code-driven video generation workflows with a self-contained native core.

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
      s.rect({
        x: anim.interpolate([0, 119], [120, 1280], { easing: Easing.expoOut }),
        y: 340,
        width: 480,
        height: 280,
        radius: 28,
        fill: '#38BDF8',
      });
      s.text({
        text: 'Hello from framex',
        x: 120,
        y: 160,
        fontSize: 64,
        fontWeight: 700,
        color: '#F8FAFC',
      });
    });

  await comp.validate();
  await comp.still('frame0.png', { frame: 0 });
  await comp.grid('qc_grid.png', [0, 30, 60, 90, 119], { cols: 3 });
  await comp.render({ outputs: [{ path: 'out.mp4', codec: 'h264', crf: 20 }] });
} finally {
  await session.close();
}
```

## Public API

- `Composition`, `SequenceBuilder`, `Transition` — declarative scenes, `series` & `transitionSeries` (built-in `fade`/`slide`/`wipe`/`flip`/`clockWipe`/`zoom` with automatic audio crossfade), pure-Rust W3C Flexbox (`flex`) & CSS Grid (`grid`) auto-layout (`taffy`) with Skia-measured text wrapping, CSS text decorations (`italic`, `decoration`, `backgroundColor`, `ellipsis`), `backdropBlur` glassmorphism, per-corner `radius: [tl, tr, br, bl]`, gradient/SkSL `stroke.fill`, SVG `motionPath` with tangent `autoRotate`, animated GIF / WebP input & transparent export, true 2.5D multiplane (`preserve3d`, `camera` `lookAt`/`fov`/`focusZ`/`aperture` DoF, `anchorZ`, `backfaceCulling`, `light25d`), Corner Pin, Mattes, SkSL shaders, Mesh Warp, ThorVG Lottie, Motion Blur, and multi-track Audio DSP
- `measureText`, `fitText`, `comp.inspectLayout` — exact Skia text shaping metrics, single/multi-line auto-fit font sizing, and sub-millisecond layout overflow/truncation diagnostics (`TEXT_TRUNCATED`, `CONTENT_OVERFLOW`, `OUT_OF_CANVAS`)
- `inspectMedia`, `analyzeAudio`, `parseCaptions`, `highlightCode`, `comp.preview` — in-process media metadata probe, SIMD `realfft` per-frame RMS/FFT/beat analysis, SRT/WebVTT/Whisper caption parsing, pure-Rust `syntect`+`two-face` syntax highlighting (100+ languages), built-in Agent presets (`s.captions`, `s.codeBlock`, `s.chart`, `s.audioVisualizer`), and zero-bundler local Studio preview with live layout overlay & synced audio
- `FramexSession` — warm persistent rendering session for fast `probe -> validate -> still -> grid -> render` loops
- `anim`, `Easing`, `parseColor` — deterministic interpolation, analytical spring curves, color keyframes, and per-frame callbacks
- `probe` — inspect host GPU backends, CPU cores, and hardware/software media codecs
- `FramexError` — structured fail-closed validation and render diagnostics
