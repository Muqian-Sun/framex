import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { createFramexMcpServer } from '../src/index.js';

function parseTextJson(res: { content: Array<{ type: string; text?: string }> }): unknown {
  const first = res.content.find((c) => c.type === 'text');
  assert.ok(first && first.text, 'expected text content block');
  return JSON.parse(first.text);
}

test('framex MCP server: listTools, doctor, schema, templates, validate, inspect_layout, render_still image block, compare_images', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-mcp-test-'));
  const mcpHandle = createFramexMcpServer();
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
  const client = new Client({ name: 'framex-mcp-test-client', version: '0.3.0' });

  await Promise.all([mcpHandle.server.connect(serverTransport), client.connect(clientTransport)]);

  try {
    // 1. Tool discovery
    const listed = await client.listTools();
    const names = new Set(listed.tools.map((t) => t.name));
    for (const expected of [
      'framex_doctor',
      'framex_probe',
      'framex_scene_schema',
      'framex_list_templates',
      'framex_build_template',
      'framex_validate_scene',
      'framex_inspect_layout',
      'framex_render_still',
      'framex_render_video',
      'framex_compare_images',
      'framex_inspect_media',
      'framex_parse_captions',
      'framex_highlight_code',
    ]) {
      assert.ok(names.has(expected), `missing MCP tool: ${expected}`);
    }

    // 2. doctor + scene_schema summary + list_templates
    const docRes = (await client.callTool({ name: 'framex_doctor', arguments: {} })) as {
      content: Array<{ type: string; text?: string }>;
    };
    const docJson = parseTextJson(docRes) as { ok: boolean; engine_version: string };
    assert.equal(docJson.ok, true);
    assert.equal(docJson.engine_version, '0.3.0');

    const schemaRes = (await client.callTool({
      name: 'framex_scene_schema',
      arguments: { include_full: false },
    })) as { content: Array<{ type: string; text?: string }> };
    const schemaSummary = parseTextJson(schemaRes) as { title: string; defs_count: number };
    assert.equal(schemaSummary.title, 'SceneDocument');
    assert.ok(schemaSummary.defs_count > 10);

    const tplListRes = (await client.callTool({ name: 'framex_list_templates', arguments: {} })) as {
      content: Array<{ type: string; text?: string }>;
    };
    const tplList = parseTextJson(tplListRes) as Array<{ name: string }>;
    assert.equal(tplList.length, 5);

    // 3. Build template -> validate (valid + invalid) -> inspect_layout
    const builtRes = (await client.callTool({
      name: 'framex_build_template',
      arguments: {
        template: 'explainer_slide',
        params: {
          title: 'MCP Verification',
          bullets: ['Native PNG bytes', 'IQA SSIM/PSNR'],
        },
      },
    })) as { content: Array<{ type: string; text?: string }> };
    const built = parseTextJson(builtRes) as {
      validation: { valid: boolean };
      scene: Record<string, unknown>;
    };
    assert.equal(built.validation.valid, true);

    const validRes = (await client.callTool({
      name: 'framex_validate_scene',
      arguments: { scene: built.scene },
    })) as { content: Array<{ type: string; text?: string }> };
    assert.equal((parseTextJson(validRes) as { valid: boolean }).valid, true);

    const invalidScene = {
      ...built.scene,
      layers: [
        {
          id: 'bad_img',
          from: 0,
          duration: 10,
          transform: {},
          kind: {
            type: 'image',
            asset_id: 'does_not_exist',
            width: { kind: 'constant', value: 100 },
            height: { kind: 'constant', value: 100 },
          },
        },
      ],
    };
    const invalidRes = (await client.callTool({
      name: 'framex_validate_scene',
      arguments: { scene: invalidScene },
    })) as { content: Array<{ type: string; text?: string }> };
    const invalidJson = parseTextJson(invalidRes) as { valid: boolean; diagnostics: unknown[] };
    assert.equal(invalidJson.valid, false);
    assert.ok(invalidJson.diagnostics.length > 0);

    const layoutRes = (await client.callTool({
      name: 'framex_inspect_layout',
      arguments: { scene: built.scene, frames: [15] },
    })) as { content: Array<{ type: string; text?: string }> };
    const layoutJson = parseTextJson(layoutRes) as { frames: Array<{ nodes: unknown[] }> };
    assert.equal(layoutJson.frames.length, 1);
    assert.ok(layoutJson.frames[0]!.nodes.length > 0);

    // 4. framex_render_still returns text metadata AND native image/png content block
    const stillPathA = path.join(tmp, 'frame_a.png');
    const stillRes = (await client.callTool({
      name: 'framex_render_still',
      arguments: {
        scene: built.scene,
        frame: 15,
        scale: 0.25,
        backend: 'cpu',
        output_path: stillPathA,
      },
    })) as { content: Array<{ type: string; text?: string; data?: string; mimeType?: string }> };
    const stillMeta = parseTextJson(stillRes) as { width: number; height: number; output_path: string };
    assert.equal(stillMeta.width, 480);
    assert.equal(stillMeta.height, 270);
    assert.equal(stillMeta.output_path, path.resolve(stillPathA));
    assert.ok(fs.existsSync(stillPathA));

    const imgBlock = stillRes.content.find((c) => c.type === 'image');
    assert.ok(imgBlock, 'framex_render_still must return a native MCP image content block');
    assert.equal(imgBlock.mimeType, 'image/png');
    const decoded = Buffer.from(imgBlock.data ?? '', 'base64');
    assert.deepEqual(Array.from(decoded.subarray(0, 8)), [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

    // 5. Render altered scene and run framex_compare_images with heatmap attachment
    const builtBRes = (await client.callTool({
      name: 'framex_build_template',
      arguments: {
        template: 'explainer_slide',
        params: {
          title: 'MCP Altered',
          accentColor: '#F43F5E',
          bullets: ['Changed Title & Accent'],
        },
      },
    })) as { content: Array<{ type: string; text?: string }> };
    const sceneB = (parseTextJson(builtBRes) as { scene: Record<string, unknown> }).scene;
    const stillPathB = path.join(tmp, 'frame_b.png');
    await client.callTool({
      name: 'framex_render_still',
      arguments: { scene: sceneB, frame: 15, scale: 0.25, backend: 'cpu', output_path: stillPathB },
    });

    const diffPath = path.join(tmp, 'diff.png');
    const cmpRes = (await client.callTool({
      name: 'framex_compare_images',
      arguments: { path_a: stillPathA, path_b: stillPathB, diff_output_path: diffPath },
    })) as { content: Array<{ type: string; text?: string; data?: string; mimeType?: string }> };
    const cmpJson = parseTextJson(cmpRes) as { identical: boolean; ssim: number; psnr_db: number | null };
    assert.equal(cmpJson.identical, false);
    assert.ok(cmpJson.ssim < 1.0);
    assert.ok(cmpJson.psnr_db !== null);
    assert.ok(cmpRes.content.some((c) => c.type === 'image' && c.mimeType === 'image/png'));
  } finally {
    await Promise.all([client.close(), mcpHandle.close()]);
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
