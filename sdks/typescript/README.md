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

- `Composition`, `SequenceBuilder` — declarative scenes, true 2.5D multiplane (`preserve3d`, `camera` `lookAt`/`fov`/`focusZ`/`aperture` DoF, `anchorZ`, `backfaceCulling`, `light25d`), Corner Pin, Mattes, SkSL shaders, Mesh Warp, ThorVG Lottie, Motion Blur, and multi-track Audio DSP
- Native True 3D (`scene3d`, `model3d`) — zero-dependency `.glb`/`.gltf` 2.0 (hierarchy, TRS/slerp keyframe animations, embedded textures) & `.obj` model loader, procedural PBR shapes (`box` with rounded screen UVs & `frontMaterial`, `sphere`, `cylinder`, `torus`, `plane`, SVG `extrude` with holes), live `Image`/`Video` 3D surface textures, 4× RGSS MSAA Cook-Torrance GGX PBR, studio IBL, and soft contact shadows
- `project3d` — exact 3D-to-2D screen projection helper matching `scene3d` camera math for attaching Skia 2D labels and callout graphics onto 3D objects
- `FramexSession` — warm persistent rendering session for fast `probe -> validate -> still -> grid -> render` loops
- `anim`, `Easing`, `parseColor` — deterministic interpolation, analytical spring curves, color keyframes, and per-frame callbacks
- `probe` — inspect host GPU backends, CPU cores, and hardware/software media codecs
- `FramexError` — structured fail-closed validation and render diagnostics
