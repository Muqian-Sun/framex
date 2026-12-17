# framex (Python SDK)

Official Python SDK for the **framex** programmatic video rendering engine, designed for **AI Agent** and code-driven video generation workflows with a self-contained native core.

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
        s.rect(
            x=anim.interpolate([0, 119], [120, 1280], easing=Easing.expo_out),
            y=340,
            width=480,
            height=280,
            radius=28,
            fill="#38BDF8",
        )
        s.text(
            text="Hello from framex",
            x=120,
            y=160,
            font_size=64,
            font_weight=700,
            color="#F8FAFC",
        )

    comp.validate()
    comp.still("frame0.png", frame=0)
    comp.grid("qc_grid.png", [0, 30, 60, 90, 119], cols=3)
    comp.render([{"path": "out.mp4", "codec": "h264", "crf": 20}])
```

## Public API

- `Composition`, `SequenceBuilder` — declarative scenes, true 2.5D multiplane (`preserve_3d`, `camera` `look_at`/`fov`/`focus_z`/`aperture` DoF, `anchor_z`, `backface_culling`, `light_25d`), Corner Pin, Mattes, SkSL shaders, Mesh Warp, ThorVG Lottie, Motion Blur, and multi-track Audio DSP
- Native True 3D (`scene_3d`, `model_3d`) — zero-dependency `.glb`/`.gltf` 2.0 (hierarchy, TRS/slerp keyframe animations, embedded textures) & `.obj` model loader, procedural PBR shapes (`box` with rounded screen UVs & `front_material`, `sphere`, `cylinder`, `torus`, `plane`, SVG `extrude` with holes), live `Image`/`Video` 3D surface textures, 4× RGSS MSAA Cook-Torrance GGX PBR, studio IBL, and soft contact shadows
- `project_3d` — exact 3D-to-2D screen projection helper matching `scene_3d` camera math for attaching Skia 2D labels and callout graphics onto 3D objects
- `FramexSession` — warm persistent rendering session for fast `probe -> validate -> still -> grid -> render` loops
- `anim`, `Easing`, `parse_color` — deterministic interpolation, analytical spring curves, color keyframes, and per-frame Python callbacks
- `probe` — inspect host GPU backends, CPU cores, and hardware/software media codecs
- `FramexError`, `Diagnostic` — structured fail-closed validation and render diagnostics
