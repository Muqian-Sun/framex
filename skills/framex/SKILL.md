---
name: framex
description: Build, validate, visually inspect, and render programmatic videos in Python, TypeScript, or MCP using framex.
---

# framex AI Agent Skill

Use **framex** whenever you need deterministic, code-driven video generation (explainer slides, syntax-highlighted code walkthroughs, animated data dashboards, vertical karaoke shorts, transparent lower-third overlays, motion graphics, or multi-format renders) without Headless Chromium.

## Core Principles

1. **Always reuse a `FramexSession` (`AsyncFramexSession` in Python / `FramexSession` in TypeScript)** across `doctor`, `probe`, `validate`, `inspect_layout`, `still_bytes`, `compare_images`, and `render` calls so fonts, decoded media, and GPU probes stay warm in memory.
2. **Never invoke `framex-runtime` directly** from the shell (`SDK_ONLY_RUNTIME`). Always go through `@framex/mcp-server`, `@framex/sdk`, or `framex`.
3. **Prefer Flex/Grid auto-layout (`flex`, `grid`) and `fitText` + `inspectLayout`** over guessing pixel coordinates manually.

## MCP-First Closed-Loop Workflow

When connected to `@framex/mcp-server`:

1. `framex_doctor` — verify binary resolution, runtime probe, FFmpeg encoders, and GPU availability once per task.
2. `framex_list_templates` / `framex_build_template` — start from one of the 5 built-in templates (`explainer_slide`, `code_walkthrough`, `metrics_dashboard`, `vertical_karaoke`, `lower_third_overlay`), OR call `framex_scene_schema` (referencing `schemas/scene-document.schema.json`) when crafting custom scenes.
3. `framex_validate_scene` — check asset references, animations, SkSL shaders, and IR constraints before rendering.
4. `framex_inspect_layout` — verify `warnings` is empty (`TEXT_TRUNCATED`, `CONTENT_OVERFLOW`, `OUT_OF_CANVAS`) at key frames (`[0, mid, end]`).
5. `framex_render_still` — render key frames in memory (`scale: 0.25–0.5` for fast iteration) and inspect the returned native PNG image block directly.
6. `framex_compare_images` — run IQA SSIM/PSNR + diff heatmap checks against reference frames when iterating visually.
7. `framex_render_video` — export the final master (`h264`, `h265`, `vp9`, `prores4444` alpha, `gif`, `webp`).

## SDK Quick Reference

### TypeScript (`@framex/sdk`)

```ts
import { Composition, FramexSession, compareImages, doctor, explainerSlide } from '@framex/sdk';

const session = new FramexSession();
try {
  const health = await doctor({ session });
  if (!health.ok) throw new Error('framex environment unhealthy');

  const comp = explainerSlide({
    title: 'Q4 Latency Drop',
    kicker: 'ENGINEERING',
    bullets: ['-62% p99 tail latency', 'Zero Chromium cold starts'],
    session,
  });

  const val = await comp.validate({ throwOnError: false });
  if (!val.valid) console.error(val.diagnostics);

  const preview = await comp.stillBytes({ frame: 15, scale: 0.5 });
  await comp.render({ outputs: [{ path: 'out.mp4', codec: 'h264' }] });
} finally {
  await session.close();
}
```

### Python (`framex` Sync & `asyncio`)

```python
import asyncio
import framex

async def main() -> None:
    async with framex.AsyncFramexSession() as session:
        health = await framex.async_doctor(session=session)
        assert health["ok"]

        sync_comp = framex.explainer_slide(
            title="Q4 Latency Drop",
            bullets=["-62% p99 tail latency", "In-memory still_bytes()"],
        )
        comp = framex.AsyncComposition.from_composition(sync_comp, session=session)
        val = await comp.validate(raise_on_error=False)
        assert val["valid"], val["diagnostics"]

        sb = await comp.still_bytes(frame=15, scale=0.5)
        assert sb["png"].startswith(b"\x89PNG\r\n\x1a\n")

asyncio.run(main())
```

## Common Pitfalls & Guardrails

- **Resuming raw JSON scenes**: Use `Composition.fromSceneDocument(doc)` / `Composition.from_scene_document(doc)` before adding layers so auto-generated `layer_<n>` IDs never collide with imported nested layers.
- **SSIM dimension constraint**: `compare_images` / `compareImages` computes 11x11 Gaussian SSIM and requires both images to share identical dimensions (`>= 11x11`).
- **Alpha overlays**: For transparent overlays (`lower_third_overlay`), keep `background: null` / `None` and export with `codec: 'prores4444'` (`.mov`), `codec: 'vp9'` (`.webm`), or `gif` / `webp` with `alpha: true`.
- **Headless Linux CJK fonts**: Ensure `fonts-noto-cjk` or custom `.font(...)` TTF/OTF registrations are present when rendering non-ASCII text.
