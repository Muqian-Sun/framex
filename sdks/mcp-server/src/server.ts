import fs from 'node:fs';
import path from 'node:path';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { z } from 'zod';
import {
  Composition,
  FramexError,
  FramexSession,
  buildTemplate,
  compareImages,
  doctor,
  highlightCode,
  inspectMedia,
  listTemplates,
  parseCaptions,
  probe,
  sceneSchema,
  type BackendPreference,
  type SceneDocument,
  type TemplateName,
  type VideoCodec,
} from '@framex/sdk';

export interface FramexMcpServerHandle {
  server: McpServer;
  session: FramexSession;
  close(): Promise<void>;
}

const TEMPLATE_NAMES = [
  'explainer_slide',
  'code_walkthrough',
  'metrics_dashboard',
  'vertical_karaoke',
  'lower_third_overlay',
] as const;

function textResult(data: unknown) {
  return {
    content: [{ type: 'text' as const, text: JSON.stringify(data, null, 2) }],
  };
}

function errorResult(err: unknown) {
  if (err instanceof FramexError) {
    return {
      content: [
        {
          type: 'text' as const,
          text: JSON.stringify(
            {
              error: err.message,
              code: err.code,
              diagnostics: err.diagnostics,
            },
            null,
            2,
          ),
        },
      ],
      isError: true,
    };
  }
  const message = err instanceof Error ? err.message : String(err);
  return {
    content: [{ type: 'text' as const, text: JSON.stringify({ error: message }, null, 2) }],
    isError: true,
  };
}

function asSceneDocument(raw: Record<string, unknown>): SceneDocument {
  return raw as unknown as SceneDocument;
}

export function createFramexMcpServer(opts: { session?: FramexSession } = {}): FramexMcpServerHandle {
  const ownsSession = !opts.session;
  const session = opts.session ?? new FramexSession();

  const server = new McpServer({
    name: 'framex',
    version: '0.3.0',
  });

  server.registerTool(
    'framex_doctor',
    {
      description: 'Check native framex engine binary resolution, runtime probe, FFmpeg encoders, and GPU status.',
      inputSchema: {},
    },
    async () => {
      try {
        return textResult(await doctor({ session }));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_probe',
    {
      description: 'Probe host GPU backend, CPU cores, and available hardware/software FFmpeg codecs.',
      inputSchema: {},
    },
    async () => {
      try {
        return textResult(await probe({ session }));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_scene_schema',
    {
      description: 'Return the live JSON Schema Draft 2020-12 generated directly from the Rust SceneDocument IR.',
      inputSchema: {
        include_full: z.boolean().optional().default(true).describe('Return full JSON Schema or top-level summary.'),
      },
    },
    async ({ include_full }) => {
      try {
        const schema = await sceneSchema({ session });
        if (include_full) {
          return textResult(schema);
        }
        const defs = (schema.$defs ?? {}) as Record<string, unknown>;
        return textResult({
          $schema: schema.$schema,
          title: schema.title,
          type: schema.type,
          required: schema.required,
          properties: Object.keys((schema.properties ?? {}) as Record<string, unknown>),
          defs_count: Object.keys(defs).length,
          defs: Object.keys(defs),
        });
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_list_templates',
    {
      description: 'List built-in production scene templates with defaults and descriptions.',
      inputSchema: {},
    },
    async () => {
      try {
        return textResult(listTemplates());
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_build_template',
    {
      description: 'Construct and validate a SceneDocument from a built-in framex scene template.',
      inputSchema: {
        template: z.enum(TEMPLATE_NAMES).describe('Template name from framex_list_templates.'),
        params: z.record(z.string(), z.unknown()).describe('Template input parameters object.'),
      },
    },
    async ({ template, params }) => {
      try {
        const comp = await buildTemplate(template as TemplateName, {
          ...params,
          session,
        });
        const validation = await comp.validate({ throwOnError: false });
        return textResult({
          template,
          validation,
          scene: comp.toSceneDocument(),
        });
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_validate_scene',
    {
      description: 'Validate a framex SceneDocument against the Rust engine without throwing on validation errors.',
      inputSchema: {
        scene: z.record(z.string(), z.unknown()).describe('SceneDocument JSON matching framex_scene_schema.'),
      },
    },
    async ({ scene }) => {
      try {
        const comp = Composition.fromSceneDocument(asSceneDocument(scene), { session });
        return textResult(await comp.validate({ throwOnError: false }));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_inspect_layout',
    {
      description:
        'Compute Flexbox/Grid/layer rects at requested frames and return TEXT_TRUNCATED, CONTENT_OVERFLOW, and OUT_OF_CANVAS warnings.',
      inputSchema: {
        scene: z.record(z.string(), z.unknown()).describe('SceneDocument JSON.'),
        frames: z.array(z.number().int().nonnegative()).optional().default([0]).describe('Frame indices to inspect.'),
      },
    },
    async ({ scene, frames }) => {
      try {
        const comp = Composition.fromSceneDocument(asSceneDocument(scene), { session });
        return textResult(await comp.inspectLayout(frames));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_render_still',
    {
      description:
        'Render a single frame to PNG in memory (and optionally save to disk) and return both metadata and a native PNG image block for visual inspection.',
      inputSchema: {
        scene: z.record(z.string(), z.unknown()).describe('SceneDocument JSON.'),
        frame: z.number().int().nonnegative().optional().default(0),
        scale: z.number().positive().max(4).optional().default(1.0),
        backend: z.enum(['auto', 'gpu', 'cpu']).optional().default('auto'),
        output_path: z.string().optional().describe('Optional path to also write the rendered PNG file.'),
      },
    },
    async ({ scene, frame, scale, backend, output_path }) => {
      try {
        const comp = Composition.fromSceneDocument(asSceneDocument(scene), { session });
        const res = await comp.stillBytes({
          frame,
          scale,
          backend: backend as BackendPreference,
        });
        let savedPath: string | null = null;
        if (output_path) {
          savedPath = path.resolve(output_path);
          fs.mkdirSync(path.dirname(savedPath), { recursive: true });
          fs.writeFileSync(savedPath, res.png);
        }
        return {
          content: [
            {
              type: 'text' as const,
              text: JSON.stringify(
                {
                  frame: res.frame,
                  width: res.width,
                  height: res.height,
                  bytes: res.bytes,
                  backend: res.backend,
                  fallback_reason: res.fallback_reason,
                  elapsed_ms: res.elapsed_ms,
                  output_path: savedPath,
                },
                null,
                2,
              ),
            },
            {
              type: 'image' as const,
              data: res.png_base64,
              mimeType: 'image/png',
            },
          ],
        };
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_render_video',
    {
      description: 'Render a SceneDocument to an output video/animation file (h264, h265, vp9, prores4444, gif, webp).',
      inputSchema: {
        scene: z.record(z.string(), z.unknown()).describe('SceneDocument JSON.'),
        output_path: z.string().describe('Destination video file path.'),
        codec: z.enum(['h264', 'h265', 'vp9', 'prores4444', 'gif', 'webp']).optional().default('h264'),
        scale: z.number().positive().max(4).optional().default(1.0),
        backend: z.enum(['auto', 'gpu', 'cpu']).optional().default('auto'),
        crf: z.number().int().min(0).max(63).optional(),
        alpha: z.boolean().optional().default(false),
        muted: z.boolean().optional().default(false),
        start_frame: z.number().int().nonnegative().optional(),
        end_frame: z.number().int().positive().optional(),
      },
    },
    async ({ scene, output_path, codec, scale, backend, crf, alpha, muted, start_frame, end_frame }) => {
      try {
        const comp = Composition.fromSceneDocument(asSceneDocument(scene), { session });
        const resolvedOut = path.resolve(output_path);
        fs.mkdirSync(path.dirname(resolvedOut), { recursive: true });
        const res = await comp.render({
          scale,
          backend: backend as BackendPreference,
          muted,
          startFrame: start_frame,
          endFrame: end_frame,
          outputs: [
            {
              path: resolvedOut,
              codec: codec as VideoCodec,
              alpha,
              crf,
            },
          ],
        });
        return textResult(res);
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_compare_images',
    {
      description: 'Compare two rendered images with IQA SSIM/PSNR metrics and optional diff heatmap PNG.',
      inputSchema: {
        path_a: z.string().describe('Reference image path.'),
        path_b: z.string().describe('Candidate image path.'),
        diff_output_path: z.string().optional().describe('Optional path to write a red difference heatmap PNG.'),
        channel_threshold: z.number().int().min(0).max(255).optional().default(1),
        include_diff_image: z.boolean().optional().default(true),
      },
    },
    async ({ path_a, path_b, diff_output_path, channel_threshold, include_diff_image }) => {
      try {
        const resolvedDiff = diff_output_path ? path.resolve(diff_output_path) : undefined;
        if (resolvedDiff) {
          fs.mkdirSync(path.dirname(resolvedDiff), { recursive: true });
        }
        const report = await compareImages(path_a, path_b, {
          diffOutputPath: resolvedDiff,
          channelThreshold: channel_threshold,
          session,
        });
        const content: Array<
          | { type: 'text'; text: string }
          | { type: 'image'; data: string; mimeType: string }
        > = [{ type: 'text', text: JSON.stringify(report, null, 2) }];
        if (include_diff_image && report.diff_output_path && fs.existsSync(report.diff_output_path)) {
          content.push({
            type: 'image',
            data: fs.readFileSync(report.diff_output_path).toString('base64'),
            mimeType: 'image/png',
          });
        }
        return { content };
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_inspect_media',
    {
      description: 'Inspect media metadata (video, audio, static image, SVG, GIF/WebP) via native FFmpeg/framex-media.',
      inputSchema: {
        path: z.string().describe('Path to local media file.'),
      },
    },
    async ({ path: mediaPath }) => {
      try {
        return textResult(await inspectMedia(mediaPath, { session }));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_parse_captions',
    {
      description: 'Parse SRT, WebVTT (with inline karaoke timestamps), or Whisper JSON into word-timed cues.',
      inputSchema: {
        path: z.string().optional(),
        content: z.string().optional(),
        format: z.enum(['auto', 'srt', 'vtt', 'whisper']).optional().default('auto'),
        max_words_per_cue: z.number().int().positive().optional(),
        max_chars_per_cue: z.number().int().positive().optional(),
        offset_sec: z.number().optional().default(0),
      },
    },
    async (args) => {
      try {
        return textResult(
          await parseCaptions({
            path: args.path,
            content: args.content,
            format: args.format,
            maxWordsPerCue: args.max_words_per_cue,
            maxCharsPerCue: args.max_chars_per_cue,
            offsetSec: args.offset_sec,
            session,
          }),
        );
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  server.registerTool(
    'framex_highlight_code',
    {
      description: 'Syntax-highlight source code with native Rust syntect + two-face (100+ languages, 30+ themes).',
      inputSchema: {
        code: z.string(),
        language: z.string().optional().default('txt'),
        theme: z.string().optional().default('OneHalfDark'),
      },
    },
    async ({ code, language, theme }) => {
      try {
        return textResult(await highlightCode(code, { language, theme, session }));
      } catch (err) {
        return errorResult(err);
      }
    },
  );

  return {
    server,
    session,
    async close() {
      await server.close();
      if (ownsSession) {
        await session.close();
      }
    },
  };
}
