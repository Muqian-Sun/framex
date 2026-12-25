# @framex/mcp-server

Official Model Context Protocol (MCP) server exposing the **framex** GPU/CPU Rust video engine to AI Agents (Claude Desktop, Cursor, Codex, Antigravity, and custom MCP clients).

## Exposed Tools (13)

- `framex_doctor` — Verify engine binary, runtime probe, FFmpeg encoders, and GPU availability
- `framex_probe` — Probe GPU backend and media codecs
- `framex_scene_schema` — Fetch live JSON Schema Draft 2020-12 from Rust IR definitions
- `framex_list_templates` — List 5 production-ready scene templates (`explainer_slide`, `code_walkthrough`, `metrics_dashboard`, `vertical_karaoke`, `lower_third_overlay`)
- `framex_build_template` — Instantiate & validate a template into a `SceneDocument`
- `framex_validate_scene` — Validate any `SceneDocument` without throwing
- `framex_inspect_layout` — Inspect Flexbox/Grid rects and detect overflow/truncation/out-of-canvas warnings
- `framex_render_still` — Render a single frame to in-memory PNG bytes and return an MCP `image/png` block for direct visual inspection
- `framex_render_video` — Export H.264/H.265/VP9/ProRes 4444/GIF/WebP video
- `framex_compare_images` — Compare two rendered frames with IQA SSIM/PSNR + diff heatmap PNG
- `framex_inspect_media` — Inspect local video/audio/image/SVG/GIF/WebP metadata
- `framex_parse_captions` — Parse SRT, WebVTT, or Whisper JSON into word-timed cues
- `framex_highlight_code` — Syntax-highlight code via Rust `syntect` + `two-face`

## Usage (`stdio`)

```json
{
  "mcpServers": {
    "framex": {
      "command": "npx",
      "args": ["-y", "@framex/mcp-server"]
    }
  }
}
```

Or run directly from source in this repository:

```bash
cd sdks/mcp-server
npm install && npm run build
node dist/cli.js
```
