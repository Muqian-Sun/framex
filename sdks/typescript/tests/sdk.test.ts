import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync, spawnSync } from 'node:child_process';
import * as sdk from '../src/index.js';
import {
  anim,
  Composition,
  Easing,
  FramexError,
  FramexSession,
  probe,
  Transition,
  type ProgressEvent,
} from '../src/index.js';
import { _resolveEngineBinary } from '../src/runtime.js';

function writeWav(filePath: string, durationSec: number, sr = 44100): void {
  const n = Math.round(durationSec * sr);
  const dataBytes = n * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVEfmt ', 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < n; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / sr) * 12000), 44 + i * 2);
  }
  fs.writeFileSync(filePath, buf);
}

test('public @framex/sdk API does not expose engine internals or runtime paths', () => {
  const exportedKeys = new Set(Object.keys(sdk));
  for (const forbidden of [
    'resolveRuntimeBinary',
    '_resolveEngineBinary',
    'invokeRuntime',
    '_invokeEngine',
    'INTERNAL_INVOKE',
    'PROTOCOL_MAGIC',
    'PROTOCOL_VERSION',
  ]) {
    assert.equal(exportedKeys.has(forbidden), false, `unexpected internal export: ${forbidden}`);
  }
  assert.equal('invoke' in FramexSession.prototype, false, 'FramexSession must not expose raw invoke()');
});

test('private engine binary rejects direct CLI invocation (SDK-only contract)', () => {
  const bin = _resolveEngineBinary();
  const res = spawnSync(bin, ['render', 'foo.json'], { encoding: 'utf8' });
  assert.notEqual(res.status, 0);
  const parsed = JSON.parse(res.stdout.trim()) as { ok: boolean; code: string };
  assert.equal(parsed.ok, false);
  assert.equal(parsed.code, 'SDK_ONLY_RUNTIME');
});

test('TypeScript SDK full closed loop: probe -> validate -> still/grid -> render (multi-output, alpha, nested video, audio)', async () => {
  const host = await probe();
  assert.equal(host.protocol_version, 1);
  assert.ok(host.media.cpu_cores >= 1);
  assert.ok(host.media.available_video_encoders.includes('libx264'));

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-test-'));
  try {
    // 1. Validate catches errors fail-closed
    const bad = new Composition({ id: 'bad', width: 320, height: 180, fps: 30, totalFrames: 10 }).sequence(
      0,
      10,
      (s) => {
        s.image({ assetId: 'nonexistent', width: 50, height: 50 });
      },
    );
    await assert.rejects(
      () => bad.validate(),
      (err: unknown) => err instanceof FramexError && err.code === 'VALIDATION_FAILED' && err.diagnostics.length > 0,
    );

    // 2. Render source clip first (CPU chunked)
    const wavPath = path.join(tmp, 'voice.wav');
    writeWav(wavPath, 1.0);
    const clipPath = path.join(tmp, 'clip.mp4');

    const srcComp = new Composition({
      id: 'SourceClip',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 30,
      background: '#0F172A',
    }).sequence(0, 30, (s) => {
      s.rect({
        x: anim.interpolate([0, 29], [10, 180], { easing: Easing.expoOut }),
        y: 40,
        width: 120,
        height: 100,
        radius: 16,
        fill: '#38BDF8',
      });
    });
    await srcComp.validate();
    const srcRes = await srcComp.render({
      backend: 'cpu',
      chunks: 2,
      workers: 2,
      outputs: [{ path: clipPath, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
    });
    assert.equal(srcRes.chunks, 2);
    assert.equal(srcRes.backend, 'cpu');

    // 3. Compose main scene with nested video + audio + sampled JS curve + CJK text + frameKeys dedup
    const mainComp = new Composition({
      id: 'MainDemo',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 30,
      background: null, // transparent canvas for alpha output!
    })
      .video('pip', clipPath)
      .audio({ path: wavPath, startFrame: 0, volume: 0.9, fadeInSec: 0.05 })
      .frameKeys((f) => (f >= 20 ? 'hold' : null))
      .sequence(0, 30, (s) => {
        s.rect({
          cacheKey: 'card-bg',
          x: 20,
          y: 20,
          width: 600,
          height: 320,
          radius: 24,
          fill: {
            linear: {
              x0: 0,
              y0: 0,
              x1: 600,
              y1: 320,
              stops: [
                [0, '#0F172A'],
                [1, '#1E293B'],
              ],
            },
          },
          shadow: { offsetY: 6, blur: 16, color: 'rgba(0,0,0,0.45)' },
        });
        s.video({
          assetId: 'pip',
          x: 40,
          y: 60,
          width: 260,
          height: 150,
          radius: 14,
          fit: 'cover',
        });
        s.text({
          text: (lf) => `framex 进度 ${Math.min(100, Math.round((lf / 20) * 100))}%`,
          x: 330,
          y: anim.spring({ from: 140, to: 90, config: { damping: 16, stiffness: 180 } }),
          fontSize: 30,
          fontWeight: 700,
          color: '#F8FAFC',
          maxWidth: 260,
        });
      });

    const stillPath = path.join(tmp, 'still.png');
    const stillRes = await mainComp.still(stillPath, { frame: 10 });
    assert.equal(stillRes.width, 640);
    assert.ok(fs.existsSync(stillPath) && stillRes.bytes > 1000);

    const gridPath = path.join(tmp, 'grid.png');
    const gridRes = await mainComp.grid(gridPath, [0, 10, 20, 29], { cols: 2 });
    assert.equal(gridRes.frames, 4);
    assert.ok(fs.existsSync(gridPath) && gridRes.bytes > 2000);

    const outMp4 = path.join(tmp, 'main.mp4');
    const outSquare = path.join(tmp, 'square.mp4');
    const outWebm = path.join(tmp, 'overlay.webm');
    const outMov = path.join(tmp, 'overlay.mov');

    const progressEvents: ProgressEvent[] = [];
    const renderRes = await mainComp.render(
      {
        backend: 'auto',
        outputs: [
          { path: outMp4, codec: 'h264', bitrate: 3_000_000 },
          {
            path: outSquare,
            codec: 'h264',
            encoder: { mode: 'software' },
            preset: 'ultrafast',
            crop: { x: 140, y: 0, width: 360, height: 360 },
            width: 240,
            height: 240,
          },
          { path: outWebm, codec: 'vp9', alpha: true, bitrate: 1_500_000 },
          { path: outMov, codec: 'prores4444', alpha: true },
        ],
      },
      (ev) => progressEvents.push(ev),
    );

    assert.equal(renderRes.frames_rendered, 30);
    assert.equal(renderRes.dedup_hits, 9);
    assert.equal(renderRes.outputs.length, 4);
    assert.ok(progressEvents.length >= 1);

    const probeMain = execFileSync(
      'ffprobe',
      ['-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height', '-of', 'compact', outMp4],
      { encoding: 'utf8' },
    );
    assert.ok(probeMain.includes('codec_name=h264'));
    assert.ok(probeMain.includes('codec_name=aac'));

    const probeSq = execFileSync(
      'ffprobe',
      ['-v', 'error', '-show_entries', 'stream=width,height', '-of', 'compact', outSquare],
      { encoding: 'utf8' },
    );
    assert.ok(probeSq.includes('width=240|height=240'));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript FramexSession reuses warm runtime across validate error, still, grid, and CRF render', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-session-'));
  const session = new FramexSession();
  try {
    const host = await probe({ session });
    assert.equal(host.protocol_version, 1);

    // Validation error must not kill the persistent session
    const bad = new Composition({ id: 'bad-s', width: 320, height: 180, fps: 30, totalFrames: 10, session }).sequence(
      0,
      10,
      (s) => {
        s.polygon({ points: [{ x: 0, y: 0 }], closed: true, fill: '#FFFFFF' });
      },
    );
    await assert.rejects(
      () => bad.validate(),
      (err: unknown) => err instanceof FramexError && err.code === 'VALIDATION_FAILED',
    );

    const comp = new Composition({
      id: 'TsSessionDemo',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 20,
      background: '#0B1120',
      session,
    }).sequence(0, 20, (s) => {
      s.group({ x: anim.interpolate([0, 19], [20, 180], { easing: Easing.expoOut }), y: 40 }, (g) => {
        g.rect({ cacheKey: 'ts-grp-card', width: 220, height: 120, radius: 16, fill: '#1E293B' });
        g.polygon({
          points: [
            { x: 20, y: 90 },
            { x: 60, y: 25 },
            { x: 100, y: 90 },
          ],
          closed: true,
          fill: '#38BDF8',
        });
      });
    });

    await comp.validate();
    const st = await comp.still(path.join(tmp, 'still.png'), { frame: 10 });
    assert.equal(st.width, 640);
    const gr = await comp.grid(path.join(tmp, 'grid.png'), [0, 6, 12, 19], { cols: 2 });
    assert.equal(gr.frames, 4);
    const outCrf = path.join(tmp, 'crf.mp4');
    const res = await comp.render({
      outputs: [{ path: outCrf, codec: 'h264', encoder: { mode: 'auto' }, crf: 23 }],
    });
    assert.equal(res.frames_rendered, 20);
    assert.ok(fs.existsSync(outCrf) && fs.statSync(outCrf).size > 1500);
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK P0 #1-#5: 2.5D/CornerPin, Inverted Clip/Luma Matte, Sprite/ImageSequence, SkSL/Outline/ColorAdjust, Dynamic Path/Trim/DashOffset', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-p0-'));
  const session = new FramexSession();
  try {
    // Generate 2 small PNG frames via framex still so we have real image & sequence assets
    const genFrame = async (name: string, color: string): Promise<string> => {
      const p = path.join(tmp, name);
      const c = new Composition({ id: name, width: 64, height: 64, fps: 30, totalFrames: 2, background: color, session });
      await c.still(p, { frame: 0 });
      return p;
    };
    const f1 = await genFrame('seq_001.png', '#EF4444');
    const f2 = await genFrame('seq_002.png', '#22C55E');

    // Fail-closed SkSL validation check
    const badSksl = new Composition({ id: 'bad-sksl', width: 320, height: 180, fps: 30, totalFrames: 6, session }).sequence(0, 6, (s) => {
      s.rect({
        width: 100,
        height: 100,
        fill: '#FFFFFF',
        shader: { sksl: 'broken { sksl' },
      });
    });
    await assert.rejects(
      () => badSksl.validate(),
      (err: unknown) => err instanceof FramexError && err.diagnostics.some((d) => d.code === 'SKSL_COMPILE_ERROR'),
    );

    const comp = new Composition({
      id: 'TsP0Showcase',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 12,
      background: '#090F1D',
      session,
    })
      .image('sheet', f1)
      .imageSequence('frames', { pathTemplate: path.join(tmp, 'seq_%03d.png'), startNumber: 1, count: 2 })
      .sequence(0, 12, (s) => {
        // P0-1 + P0-4: 2.5D perspective + outline + colorAdjust + animated shadow + SkSL shader
        s.rect({
          x: 40,
          y: 40,
          width: 200,
          height: 120,
          radius: 16,
          anchorX: 100,
          anchorY: 60,
          perspective: 600,
          rotateY: anim.interpolate([0, 11], [-25, 25]),
          skewX: 6,
          fill: {
            linear: {
              x0: 0,
              y0: 0,
              x1: anim.interpolate([0, 11], [100, 200]),
              y1: 120,
              stops: [
                [0, '#38BDF8'],
                [1, '#6366F1'],
              ],
            },
          },
          outline: { width: 3, color: '#FFFFFF' },
          colorAdjust: { contrast: 1.1, saturation: 1.15 },
          shadow: {
            offsetX: anim.interpolate([0, 11], [-8, 8]),
            offsetY: 10,
            blur: 16,
            color: 'rgba(0,0,0,0.45)',
          },
          shader: {
            sksl: 'uniform shader image; uniform float u_tint; half4 main(float2 p) { half4 c = image.eval(p); return half4(c.r, c.g, clamp(c.b + u_tint * c.a, 0.0, 1.0), c.a); }',
            uniforms: { u_tint: anim.interpolate([0, 11], [0.0, 0.25]) },
          },
        });

        // P0-1 + P0-2: Corner Pin + Inverted Animated Clip + Luma Matte
        s.rect({
          width: 240,
          height: 140,
          cornerPin: {
            dst: [
              [340, 30],
              [590, 50],
              [610, 190],
              [320, 170],
            ],
          },
          clip: {
            kind: 'circle',
            cx: 120,
            cy: 70,
            radius: anim.interpolate([0, 11], [10, 45]),
            invert: true,
          },
          matte: {
            mode: 'luma',
            build: (m) => {
              m.rect({ width: 240, height: 140, fill: '#FFFFFF' });
            },
          },
          fill: { image: { assetId: 'sheet', tileX: 'repeat', tileY: 'repeat', scaleX: 0.5, scaleY: 0.5 } },
        });

        // P0-3: Sprite sheet crop + streaming ImageSequence
        s.image({
          assetId: 'sheet',
          x: 40,
          y: 220,
          width: 100,
          height: 100,
          spriteSheet: { cols: 2, rows: 2, cellIndex: (f) => f % 4 },
        });
        s.imageSequence({
          assetId: 'frames',
          x: 160,
          y: 220,
          width: 100,
          height: 100,
          overflow: 'loop',
        });

        // P0-5: Dynamic SVG path + Path Trim + animated dashOffset + animated Polygon
        s.path({
          d: (f) => `M 300 ${250 + f * 2} L 600 ${250 - f * 2}`,
          trimStart: 0,
          trimEnd: anim.interpolate([0, 11], [0.2, 1.0]),
          stroke: {
            color: '#34D399',
            width: 6,
            dash: [14, 10],
            dashOffset: anim.interpolate([0, 11], [0, 48]),
          },
        });
        s.polygon({
          points: [
            [300, 310],
            [anim.interpolate([0, 11], [420, 480]), 280],
            [600, 310],
          ],
          closed: false,
          trimEnd: anim.interpolate([0, 11], [0.3, 1.0]),
          stroke: { color: '#F59E0B', width: 4 },
        });
      });

    await comp.validate();
    const outMp4 = path.join(tmp, 'p0_ts.mp4');
    const res = await comp.render({
      outputs: [{ path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
    });
    assert.equal(res.frames_rendered, 12);
    assert.ok(fs.existsSync(outMp4) && fs.statSync(outMp4).size > 1500);
    // Reference f2 so linter/ts doesn't complain
    assert.ok(fs.existsSync(f2));
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK P1 #6-#9: MeshWarp (CoonsPatch & Grid), ThorVG Lottie, Camera + MotionBlur, Dynamic Audio DSP', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-p1-'));
  const session = new FramexSession();
  try {
    const texPath = path.join(tmp, 'tex.png');
    await new Composition({ id: 'tex', width: 64, height: 64, fps: 30, totalFrames: 2, background: '#38BDF8', session })
      .still(texPath, { frame: 0 });

    const wavPath = path.join(tmp, 'tone.wav');
    writeWav(wavPath, 1.0, 48000);

    const lottiePath = path.join(tmp, 'slide.json');
    fs.writeFileSync(
      lottiePath,
      JSON.stringify({
        v: '5.5.2',
        fr: 30,
        ip: 0,
        op: 30,
        w: 160,
        h: 160,
        nm: 'ts_lot',
        ddd: 0,
        assets: [],
        layers: [
          {
            ddd: 0,
            ind: 1,
            ty: 4,
            nm: 'box',
            sr: 1,
            ks: {
              o: { a: 0, k: 100 },
              r: { a: 0, k: 0 },
              p: {
                a: 1,
                k: [
                  { t: 0, s: [30, 80, 0], e: [130, 80, 0], i: { x: 1, y: 1 }, o: { x: 0, y: 0 } },
                  { t: 29, s: [130, 80, 0] },
                ],
              },
              a: { a: 0, k: [0, 0, 0] },
              s: { a: 0, k: [100, 100, 100] },
            },
            ao: 0,
            shapes: [
              {
                ty: 'gr',
                it: [
                  { ty: 'rc', d: 1, s: { a: 0, k: [36, 36] }, p: { a: 0, k: [0, 0] }, r: { a: 0, k: 4 } },
                  { ty: 'fl', c: { a: 0, k: [0.98, 0.45, 0.08, 1] }, o: { a: 0, k: 100 } },
                  { ty: 'tr', p: { a: 0, k: [0, 0] }, a: { a: 0, k: [0, 0] }, s: { a: 0, k: [100, 100] }, r: { a: 0, k: 0 }, o: { a: 0, k: 100 } },
                ],
              },
            ],
            ip: 0,
            op: 30,
            st: 0,
          },
        ],
      }),
    );

    const badLottiePath = path.join(tmp, 'bad.json');
    fs.writeFileSync(badLottiePath, '{ invalid json }');
    const badLotComp = new Composition({ id: 'bad-lot', width: 320, height: 180, fps: 30, totalFrames: 6, session })
      .lottie('bad', badLottiePath);
    await assert.rejects(
      () => badLotComp.validate(),
      (err: unknown) => err instanceof FramexError && err.diagnostics.some((d) => d.code === 'INVALID_LOTTIE_ASSET'),
    );

    const comp = new Composition({
      id: 'TsP1Showcase',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 12,
      background: '#0B1120',
      session,
    })
      .image('tex', texPath)
      .lottie('badge', lottiePath)
      .camera({
        x: anim.interpolate([0, 11], [-20, 20]),
        zoom: anim.interpolate([0, 11], [1.0, 1.15]),
        rotateY: anim.interpolate([0, 11], [-6, 6]),
        perspective: 900,
      })
      .motionBlur({ samples: 6, shutterAngle: 180, shutterPhase: -90 })
      .audio({
        path: wavPath,
        volume: anim.interpolate([0, 6, 11], [0.9, 0.2, 0.8]),
        pan: anim.interpolate([0, 11], [-1.0, 1.0]),
        lowpassHz: anim.interpolate([0, 11], [500, 6000]),
        highpassHz: 100,
      })
      .sequence(0, 12, (s) => {
        // P1-6a: Coons Patch curved banner
        s.meshWarp({
          assetId: 'tex',
          mesh: {
            mode: 'coons_patch',
            cubics: [
              [40, 40],
              [120, anim.interpolate([0, 11], [10, 90])],
              [200, anim.interpolate([0, 11], [90, 10])],
              [280, 40],
              [280, 90],
              [280, 140],
              [280, 190],
              [200, 190],
              [120, 190],
              [40, 190],
              [40, 140],
              [40, 90],
            ],
          },
        });
        // P1-6b: 2x2 Grid Warp
        s.meshWarp({
          fill: '#EC4899',
          mesh: {
            mode: 'grid',
            cols: 2,
            rows: 2,
            points: [
              [340, 40], [460, 40], [580, 40],
              [340, 115], [anim.interpolate([0, 11], [430, 510]), 115], [580, 115],
              [340, 190], [460, 190], [580, 190],
            ],
          },
        });
        // P1-7: Cross-platform ThorVG Lottie layer
        s.lottie({
          assetId: 'badge',
          x: 240,
          y: 200,
          width: 140,
          height: 140,
          overflow: 'loop',
        });
        // P1-8: Fast bar with explicit per-layer motionBlur spec
        s.rect({
          x: anim.interpolate([0, 11], [40, 560]),
          y: 310,
          width: 40,
          height: 24,
          fill: '#FACC15',
          motionBlur: true,
        });
      });

    await comp.validate();
    const outMp4 = path.join(tmp, 'p1_ts.mp4');
    const res = await comp.render({
      outputs: [{ path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
    });
    assert.equal(res.frames_rendered, 12);
    assert.ok(fs.existsSync(outMp4) && fs.statSync(outMp4).size > 2000);
    const probeOut = execFileSync(
      'ffprobe',
      ['-v', 'error', '-show_entries', 'stream=codec_type,codec_name', '-of', 'compact', outMp4],
      { encoding: 'utf8' },
    );
    assert.ok(probeOut.includes('codec_type=video') && probeOut.includes('codec_type=audio'));
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK Multiplane 2.5D: preserve3d, card flip, DoF, and light25d', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-25d-'));
  const session = new FramexSession();
  try {
    const comp = new Composition({
      id: 'TsMultiplane25d',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 12,
      background: '#090F1D',
      session,
    })
      .preserve3d(true)
      .light25d({ direction: [-0.4, -0.6, 1.0], ambient: 0.65, diffuse: 0.45, specular: 0.3 })
      .camera({
        x: anim.interpolate([0, 11], [-30, 30]),
        perspective: 800,
        focusZ: 0,
        aperture: 0.015,
      })
      .sequence(0, 12, (s) => {
        // Two-sided 2.5D card flip with backfaceCulling + anchorZ
        s.rect({
          x: 250,
          y: 80,
          z: -40,
          width: 140,
          height: 200,
          radius: 16,
          anchorX: 70,
          anchorY: 100,
          rotateY: anim.interpolate([0, 11], [0, 180]),
          backfaceCulling: true,
          fill: '#22C55E',
        });
        s.rect({
          x: 250,
          y: 80,
          z: -40,
          width: 140,
          height: 200,
          radius: 16,
          anchorX: 70,
          anchorY: 100,
          rotateY: anim.interpolate([0, 11], [180, 360]),
          backfaceCulling: true,
          fill: '#EC4899',
        });
      });

    await comp.validate();
    const stillOut = path.join(tmp, 'multiplane_25d_still.png');
    const st = await comp.still(stillOut, { frame: 6 });
    assert.ok(fs.existsSync(stillOut) && st.bytes > 1000);

    const outMp4 = path.join(tmp, 'multiplane_25d.mp4');
    const res = await comp.render({
      outputs: [{ path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
    });
    assert.equal(res.frames_rendered, 12);
    assert.ok(fs.existsSync(outMp4) && fs.statSync(outMp4).size > 1000);
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK M1: Taffy Flexbox & CSS Grid auto-layout, text extras, measureText/fitText, and inspectLayout', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m1-'));
  const session = new FramexSession();
  try {
    // 1. Standalone measureText & fitText
    const m = await sdk.measureText({
      text: 'Framex Native Taffy Layout Engine Headline',
      fontSize: 28,
      fontWeight: 700,
      maxWidth: 160,
      session,
    });
    assert.ok(m.line_count >= 2 && m.height > 40, `expected wrapped lines: ${JSON.stringify(m)}`);

    const fitted = await sdk.fitText({
      text: 'Auto-Fit Hero Headline',
      targetWidth: 220,
      minFontSize: 10,
      maxFontSize: 96,
      fontWeight: 700,
      session,
    });
    assert.equal(fitted.fits, true);
    assert.ok(fitted.font_size > 10 && fitted.metrics.max_intrinsic_width <= 220.5);

    // 2. Flex + Grid composition with text decorations, highlight pill & ellipsis
    const comp = new Composition({
      id: 'TsM1Layout',
      width: 640,
      height: 360,
      fps: 30,
      totalFrames: 10,
      background: '#0F172A',
      session,
    }).sequence(0, 10, (s) => {
      s.flex(
        {
          id: 'root_flex',
          x: 24,
          y: 24,
          width: 592,
          height: 312,
          direction: 'column',
          padding: [16, 20],
          gap: 14,
          radius: 16,
          fill: '#1E293B',
        },
        (f) => {
          f.text({
            id: 'hero_title',
            text: 'Auto-Fit Hero Headline',
            fontSize: fitted.font_size,
            fontWeight: 700,
            italic: true,
            decoration: 'underline',
            color: '#0F172A',
            backgroundColor: '#FACC15',
          });
          f.grid(
            {
              id: 'kpi_grid',
              width: '100%',
              columns: 'repeat(2, 1fr)',
              rows: '1fr 1fr',
              gap: 12,
              layout: { flexGrow: 1 },
            },
            (g) => {
              g.rect({ id: 'card_span', fill: '#38BDF8', radius: 10, layout: { gridColumn: '1 / span 2' } });
              g.rect({ id: 'card_l', fill: '#22C55E', radius: 10 });
              g.rect({ id: 'card_r', fill: '#EC4899', radius: 10 });
            },
          );
        },
      );
    });

    await comp.validate();
    const report = await comp.inspectLayout([0]);
    assert.equal(report.frames.length, 1);
    const nodes = report.frames[0]!.nodes;
    const spanCard = nodes.find((n) => n.id === 'card_span')!;
    const leftCard = nodes.find((n) => n.id === 'card_l')!;
    const rightCard = nodes.find((n) => n.id === 'card_r')!;
    assert.ok(spanCard.width > leftCard.width * 1.8, 'gridColumn span 2 must span both columns');
    assert.ok(rightCard.x > leftCard.x + leftCard.width + 10, 'gap=12 must separate left and right grid cards');
    assert.equal(report.frames[0]!.warnings.length, 0);

    const stillOut = path.join(tmp, 'm1_layout.png');
    const st = await comp.still(stillOut, { frame: 0 });
    assert.ok(fs.existsSync(stillOut) && st.bytes > 1500);

    // 3. Overflow & truncation diagnostic detection
    const badComp = new Composition({
      id: 'TsM1Diag',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 4,
      background: '#000000',
      session,
    }).sequence(0, 4, (s) => {
      s.text({
        id: 'trunc_lbl',
        x: 10,
        y: 10,
        text: 'Very Long Headline That Exceeds Single Line Max Lines',
        maxWidth: 120,
        fontSize: 24,
        maxLines: 1,
        ellipsis: '...',
      });
      s.flex({ id: 'tiny_box', x: 10, y: 60, width: 80, height: 40 }, (f) => {
        f.rect({ id: 'big_child', width: 120, height: 60, fill: '#FFF', layout: { flexShrink: 0 } });
      });
      s.rect({ id: 'off_rect', x: 300, y: 10, width: 60, height: 30, fill: '#F00' });
    });
    const diagRep = await badComp.inspectLayout([0]);
    const codes = new Set(diagRep.frames[0]!.warnings.map((w) => w.code));
    assert.ok(codes.has('TEXT_TRUNCATED'));
    assert.ok(codes.has('CONTENT_OVERFLOW'));
    assert.ok(codes.has('OUT_OF_CANVAS'));
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK M2: series, transitionSeries (audio crossfade), backdropBlur, per-corner radius, gradient stroke, motionPath, GIF/WebP I/O', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m2-'));
  const session = new FramexSession();
  try {
    const wavPath = path.join(tmp, 'tone.wav');
    writeWav(wavPath, 1.5);

    // 1. Verify `series` cursor accumulation with positive/negative offset & scene audio
    const serComp = new Composition({
      id: 'TsM2Series',
      width: 160,
      height: 100,
      fps: 10,
      totalFrames: 30,
      background: '#000',
      session,
    }).series([
      { duration: 10, audio: { path: wavPath }, build: (s) => s.rect({ id: 's0', width: 40, height: 40, fill: '#F00' }) },
      { duration: 10, offset: -2, audio: { path: wavPath }, build: (s) => s.rect({ id: 's1', width: 40, height: 40, fill: '#0F0' }) },
      { duration: 10, offset: 2, build: (s) => s.rect({ id: 's2', width: 40, height: 40, fill: '#00F' }) },
    ]);
    const serDoc = serComp.toSceneDocument();
    assert.equal(serDoc.layers[0]!.from, 0);
    assert.equal(serDoc.layers[1]!.from, 8);
    assert.equal(serDoc.layers[2]!.from, 20);
    assert.equal(serDoc.audio_tracks.length, 2);
    assert.equal(serDoc.audio_tracks[1]!.start_frame, 8);

    // 2. Full M2 transitionSeries (fade, slide, wipe, flip, clockWipe, zoom) + automatic audio crossfade
    //    + backdropBlur glass card + asymmetric corner_radii + gradient stroke + motionPath
    //    + simultaneous multi-output MP4 + transparent GIF + transparent WebP!
    // 7 scenes * 10 frames - 6 transitions * 4 frames = 70 - 24 = 46 frames!
    const comp = new Composition({
      id: 'TsM2TransitionSuite',
      width: 240,
      height: 160,
      fps: 10,
      totalFrames: 46,
      background: null,
      session,
    }).transitionSeries([
      {
        id: 'sc1',
        duration: 10,
        audio: { path: wavPath, volume: 0.5 },
        transition: Transition.fade(4),
        build: (s) => {
          s.rect({ x: 10, y: 10, width: 110, height: 140, fill: '#EF4444' });
          s.rect({ x: 120, y: 10, width: 110, height: 140, fill: '#3B82F6' });
          // Frosted glass card with asymmetric corners [28, 0, 28, 0] + gradient stroke
          s.rect({
            id: 'glass_card',
            x: 60,
            y: 35,
            width: 120,
            height: 90,
            radius: [28, 0, 28, 0],
            backdropBlur: 12,
            fill: 'rgba(255,255,255,0.22)',
            stroke: {
              width: 4,
              fill: {
                linear: {
                  x0: 0,
                  y0: 0,
                  x1: 120,
                  y1: 0,
                  stops: [
                    [0, '#FDE047'],
                    [1, '#EC4899'],
                  ],
                },
              },
            },
          });
        },
      },
      {
        id: 'sc2',
        duration: 10,
        audio: { path: wavPath, volume: 0.5 },
        transition: Transition.slide(4, 'from_right'),
        build: (s) => {
          s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#10B981', radius: { topLeft: 20, bottomRight: 20 } });
          s.rect({
            id: 'mp_dot',
            width: 24,
            height: 10,
            anchorX: 12,
            anchorY: 5,
            motionPath: {
              d: 'M 30 30 Q 120 140 210 30',
              progress: anim.interpolate([0, 9], [0, 1]),
              autoRotate: true,
            },
            fill: '#FACC15',
          });
        },
      },
      {
        id: 'sc3',
        duration: 10,
        transition: Transition.wipe(4, 'from_left'),
        build: (s) => s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#6366F1' }),
      },
      {
        id: 'sc4',
        duration: 10,
        transition: Transition.flip(4, 'from_right'),
        build: (s) => s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#F59E0B' }),
      },
      {
        id: 'sc5',
        duration: 10,
        transition: Transition.clockWipe(4),
        build: (s) => s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#EC4899' }),
      },
      {
        id: 'sc6',
        duration: 10,
        transition: Transition.zoom(4),
        build: (s) => s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#14B8A6' }),
      },
      {
        id: 'sc7',
        duration: 10,
        build: (s) => s.rect({ x: 10, y: 10, width: 220, height: 140, fill: '#8B5CF6' }),
      },
    ]);

    const doc = comp.toSceneDocument();
    // Automatic audio crossfade check: sc1 fadeOut = 4/10 = 0.4s; sc2 starts at frame 6 with fadeIn=0.4s & fadeOut=0.4s!
    assert.equal(doc.audio_tracks.length, 2);
    assert.ok(Math.abs((doc.audio_tracks[0]!.fade_out_sec ?? 0) - 0.4) < 1e-6);
    assert.equal(doc.audio_tracks[1]!.start_frame, 6);
    assert.ok(Math.abs((doc.audio_tracks[1]!.fade_in_sec ?? 0) - 0.4) < 1e-6);
    assert.ok(Math.abs((doc.audio_tracks[1]!.fade_out_sec ?? 0) - 0.4) < 1e-6);

    await comp.validate();

    const outMp4 = path.join(tmp, 'm2.mp4');
    const outGif = path.join(tmp, 'm2.gif');
    const outWebp = path.join(tmp, 'm2.webp');
    const res = await comp.render({
      backend: 'cpu',
      outputs: [
        { path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' },
        { path: outGif, codec: 'gif', alpha: true },
        { path: outWebp, codec: 'webp', alpha: true, crf: 15 },
      ],
    });
    assert.equal(res.frames_rendered, 46);
    assert.equal(res.outputs.length, 3);
    assert.ok(fs.readFileSync(outGif).subarray(0, 6).equals(Buffer.from('GIF89a')));
    const webpBuf = fs.readFileSync(outWebp);
    assert.ok(webpBuf.subarray(0, 4).equals(Buffer.from('RIFF')) && webpBuf.subarray(8, 12).equals(Buffer.from('WEBP')));
    assert.ok(fs.statSync(outMp4).size > 1000);

    // 3. Roundtrip animated GIF & animated WebP back as Image inputs!
    const replay = new Composition({
      id: 'TsM2Replay',
      width: 240,
      height: 160,
      fps: 10,
      totalFrames: 10,
      background: '#0F172A',
      session,
    })
      .image('in_gif', outGif)
      .image('in_webp', outWebp)
      .sequence(0, 10, (s) => {
        s.image({ assetId: 'in_gif', width: 120, height: 160, trimStartSec: 0.1, playbackRate: 1.0, overflow: 'loop' });
        s.image({ assetId: 'in_webp', x: 120, width: 120, height: 160, overflow: 'loop' });
      });
    await replay.validate();
    const replayStill = path.join(tmp, 'replay.png');
    const st = await replay.still(replayStill, { frame: 5 });
    assert.ok(fs.existsSync(replayStill) && st.bytes > 800);
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK M3: inspectMedia, analyzeAudio, parseCaptions, highlightCode, presets (captions/codeBlock/chart/audioVisualizer), and live preview()', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m3-'));
  const session = new FramexSession();
  try {
    // 0. Verify Heckbert Nice Numbers & Fritsch-Carlson Monotone Cubic Spline math helpers
    const axis = sdk.heckbertNiceTicks(0, 87, 5);
    assert.equal(axis.min, 0);
    assert.ok(axis.max >= 87 && axis.step === 20, `expected Heckbert step=20, got ${JSON.stringify(axis)}`);
    const spline = sdk.monotoneCubicSvgPath([
      [0, 100],
      [50, 100],
      [100, 0],
      [150, 0],
    ]);
    assert.ok(spline.startsWith('M 0.00 100.00 C ') && spline.includes('150.00 0.00'));
    // Fritsch-Carlson monotonicity guarantees zero overshoot on flat plateaus (control points stay within [0, 100])
    const cyMatches = [...spline.matchAll(/C [\d.-]+ ([\d.-]+) [\d.-]+ ([\d.-]+)/g)];
    assert.equal(cyMatches.length, 3);
    for (const m of cyMatches) {
      const y1 = Number(m[1]);
      const y2 = Number(m[2]);
      assert.ok(y1 >= -1e-3 && y1 <= 100.001 && y2 >= -1e-3 && y2 <= 100.001, `overshoot detected: ${spline}`);
    }

    // 1. Audio fixture -> inspectMedia + analyzeAudio (realfft SIMD)
    const wavPath = path.join(tmp, 'tone.wav');
    writeWav(wavPath, 1.0);
    const wavInfo = await sdk.inspectMedia(wavPath, { session });
    assert.equal(wavInfo.media_type, 'audio');
    assert.equal(wavInfo.audio?.sample_rate, 44100);

    const analysis = await sdk.analyzeAudio(wavPath, { fps: 10, numBands: 16, smoothing: 0, session });
    assert.equal(analysis.total_frames, 10);
    assert.equal(analysis.bands.length, 10);
    assert.equal(analysis.bands[5]!.length, 16);
    assert.ok(analysis.rms[5]! > 0.15, `expected audible RMS, got ${analysis.rms[5]}`);

    // 2. parseCaptions (WebVTT inline karaoke timestamps + pagination)
    const vtt =
      'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nFramex <00:00:00.300>renders <00:00:00.650>fast\n';
    const caps = await sdk.parseCaptions({ content: vtt, format: 'auto', session });
    assert.equal(caps.format, 'vtt');
    assert.equal(caps.cue_count, 1);
    assert.equal(caps.cues[0]!.words.length, 3);

    // 3. highlightCode (TypeScript + Dracula via pure-Rust syntect + two-face)
    const hl = await sdk.highlightCode('export const fps: number = 60;\nreturn fps * 2;\n', {
      language: 'ts',
      theme: 'Dracula',
      session,
    });
    assert.equal(hl.language, 'TypeScript');
    assert.equal(hl.theme, 'Dracula');
    assert.equal(hl.line_count, 2);
    assert.ok(hl.lines[0]!.tokens.length >= 3);

    // 4. Build full M3 dashboard composition using ALL 4 Agent presets + audio track
    const comp = new Composition({
      id: 'TsM3Dashboard',
      width: 640,
      height: 360,
      fps: 10,
      totalFrames: 10,
      background: '#0B1120',
      session,
    })
      .audio({ path: wavPath, startFrame: 0, durationSec: 1.0, volume: 0.4 })
      .sequence(0, 10, (s) => {
        s.codeBlock({
          id: 'code_card',
          highlighted: hl,
          x: 16,
          y: 16,
          width: 300,
          title: 'engine.ts',
          highlightLines: [1],
          revealMode: 'lines',
        });
        s.chart({
          id: 'area_chart',
          type: 'area',
          x: 332,
          y: 16,
          width: 292,
          height: 156,
          title: 'FPS',
          background: '#111827',
          labels: ['Q1', 'Q2', 'Q3', 'Q4'],
          series: [{ name: 'CPU', values: [18, 34, 48, 52], color: '#38BDF8' }],
        });
        s.chart({
          id: 'donut_chart',
          type: 'donut',
          x: 16,
          y: 184,
          width: 220,
          height: 112,
          data: [
            { label: 'Skia', value: 55 },
            { label: 'FFmpeg', value: 30 },
            { label: 'Audio', value: 15 },
          ],
        });
        s.audioVisualizer({
          id: 'eq_bars',
          analysis,
          style: 'mirror_bars',
          x: 252,
          y: 188,
          width: 180,
          height: 96,
          barCount: 16,
          fill: '#22C55E',
        });
        s.audioVisualizer({
          id: 'eq_circle',
          analysis,
          style: 'circular',
          x: 452,
          y: 182,
          width: 110,
          height: 110,
          barCount: 12,
          fill: '#F59E0B',
        });
        s.captions({
          id: 'sub',
          cues: caps,
          mode: 'highlight',
          x: 40,
          y: 304,
          width: 560,
          fontSize: 22,
          boxFill: 'rgba(15,23,42,0.8)',
        });
      });

    await comp.validate();
    const outMp4 = path.join(tmp, 'm3_ts.mp4');
    const res = await comp.render({
      backend: 'cpu',
      outputs: [{ path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
    });
    assert.equal(res.frames_rendered, 10);
    const mp4Info = await sdk.inspectMedia(outMp4, { session });
    assert.equal(mp4Info.media_type, 'video');
    assert.equal(mp4Info.video?.width, 640);
    assert.equal(mp4Info.video?.height, 360);

    // 5. Live localhost interactive Studio preview() server E2E
    const srv = await comp.preview({ port: 0, scale: 0.5, backend: 'cpu' });
    try {
      assert.ok(srv.port > 0 && srv.url.startsWith('http://127.0.0.1:'));
      assert.equal(srv.has_audio, true);
      const htmlResp = await fetch(`${srv.url}/`);
      assert.equal(htmlResp.status, 200);
      assert.ok((await htmlResp.text()).includes('framex Studio'));

      const metaResp = await fetch(`${srv.url}/api/meta`);
      assert.equal(metaResp.status, 200);
      const metaJson = (await metaResp.json()) as { scene_id: string; total_frames: number };
      assert.equal(metaJson.scene_id, 'TsM3Dashboard');
      assert.equal(metaJson.total_frames, 10);

      const frameResp = await fetch(`${srv.url}/api/frame/4?scale=0.5`);
      assert.equal(frameResp.status, 200);
      const pngBytes = Buffer.from(await frameResp.arrayBuffer());
      assert.ok(pngBytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])));

      const layoutResp = await fetch(`${srv.url}/api/layout/4`);
      assert.equal(layoutResp.status, 200);
      const layoutJson = (await layoutResp.json()) as { frames: Array<{ nodes: unknown[] }> };
      assert.ok(layoutJson.frames[0]!.nodes.length > 0);

      const audioResp = await fetch(`${srv.url}/api/audio`);
      assert.equal(audioResp.status, 200);
      const wavBuf = Buffer.from(await audioResp.arrayBuffer());
      assert.ok(wavBuf.subarray(0, 4).equals(Buffer.from('RIFF')) && wavBuf.subarray(8, 12).equals(Buffer.from('WAVE')));
    } finally {
      await srv.close();
    }
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('TypeScript SDK M4: onProgress recovery, codeBlock single shadow + short durations, and captions prop forwarding', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m4-'));
  const session = new FramexSession();
  try {
    // 1. onProgress exception rejects cleanly and resets session without wedging subsequent probe()
    const comp15 = new Composition({
      id: 'TsM4Abort',
      width: 64,
      height: 64,
      fps: 30,
      totalFrames: 15,
      background: '#000000',
      session,
    }).sequence(0, 15, (s) => {
      s.rect({ x: 0, y: 0, width: 32, height: 32, fill: '#38BDF8' });
    });

    await assert.rejects(
      comp15.render(
        {
          backend: 'cpu',
          outputs: [{ path: path.join(tmp, 'abort.mp4'), codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],
        },
        () => {
          throw new Error('ts callback boom');
        },
      ),
      /ts callback boom/,
    );
    const host = await sdk.probe({ session });
    assert.ok(host.engine_version.length > 0);

    // 2. codeBlock single shadow (card rect only, NOT outer group) + revealMode lines/typewriter on 1 & 3 frames
    const hl = await sdk.highlightCode('const a = 1;\nconst b = 2;\nconst c = 3;\n', { language: 'ts', session });
    for (const totalFrames of [1, 3]) {
      for (const revealMode of ['lines', 'typewriter'] as const) {
        const cbComp = new Composition({
          id: `TsM4Code_${totalFrames}_${revealMode}`,
          width: 320,
          height: 180,
          fps: 30,
          totalFrames,
          background: '#0B1120',
          session,
        }).sequence(0, totalFrames, (s) => {
          s.codeBlock({
            id: 'code_box',
            highlighted: hl,
            x: 10,
            y: 10,
            width: 300,
            shadow: { offsetX: 0, offsetY: 12, blur: 24, color: '#000000' },
            revealMode,
            revealDurationFrames: 50,
          });
        });
        const doc = cbComp.toSceneDocument();
        const grp = doc.layers[0]!;
        assert.equal(grp.kind.type, 'group');
        assert.equal(grp.filter?.shadow ?? null, null, 'codeBlock outer group must NOT apply duplicate shadow');
        if (grp.kind.type === 'group') {
          const cardRect = grp.kind.children[0]!;
          assert.ok(cardRect.filter?.shadow, 'codeBlock inner card rect must retain shadow');
        }
        const val = await cbComp.validate();
        assert.equal(val.valid, true);
        const st = await cbComp.still(path.join(tmp, `cb_${totalFrames}_${revealMode}.png`), { frame: 0 });
        assert.ok(st.bytes > 500);
      }
    }

    // 3. captions forwards blendMode & cacheKey onto emitted layer
    const caps = await sdk.parseCaptions({
      content: 'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world\n',
      format: 'vtt',
      session,
    });
    const capComp = new Composition({
      id: 'TsM4CapsProps',
      width: 320,
      height: 180,
      fps: 10,
      totalFrames: 10,
      background: '#000000',
      session,
    }).sequence(0, 10, (s) => {
      s.captions({
        id: 'cap',
        cues: caps,
        width: 300,
        blendMode: 'screen',
        cacheKey: 'cap_cache_key',
      });
    });
    const capLayer = capComp.toSceneDocument().layers[0]!;
    assert.equal(capLayer.blend_mode, 'screen');
    assert.equal(capLayer.cache_key, 'cap_cache_key');
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('m5a: fail-closed env path, parseColor clamp, AbortSignal/timeoutMs recovery, and preview token shutdown', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m5a-'));
  const session = new FramexSession();
  try {
    // 1. Missing _FRAMEX_ENGINE_PATH must fail closed even when target/release exists
    const prevEnv = process.env._FRAMEX_ENGINE_PATH;
    process.env._FRAMEX_ENGINE_PATH = path.join(tmp, 'does-not-exist-runtime');
    try {
      assert.throws(
        () => _resolveEngineBinary(),
        (err: unknown) => err instanceof FramexError && err.code === 'ENGINE_NOT_FOUND',
      );
    } finally {
      if (prevEnv === undefined) delete process.env._FRAMEX_ENGINE_PATH;
      else process.env._FRAMEX_ENGINE_PATH = prevEnv;
    }

    // 2. parseColor clamps out-of-range RGB and alpha
    assert.deepEqual(sdk.parseColor('rgba(300, -5, 128, 1.5)'), { r: 255, g: 0, b: 128, a: 255 });
    assert.deepEqual(sdk.parseColor({ r: -10, g: 260, b: 42.4, a: 500 }), { r: 0, g: 255, b: 42, a: 255 });

    // 3. Pre-aborted AbortSignal rejects ABORTED
    const preAc = new AbortController();
    preAc.abort();
    await assert.rejects(
      probe({ session, signal: preAc.signal }),
      (err: unknown) => err instanceof FramexError && err.code === 'ABORTED',
    );

    // 4. In-flight AbortSignal and timeoutMs cancel session call and session auto-recovers
    const heavyComp = new Composition({
      id: 'TsM5ACancel',
      width: 960,
      height: 540,
      fps: 30,
      totalFrames: 120,
      background: '#0F172A',
      session,
    })
      .motionBlur({ samples: 6 })
      .sequence(0, 120, (s) => {
        s.rect({
          x: anim.interpolate([0, 119], [20, 600]),
          y: 40,
          width: 300,
          height: 200,
          fill: '#38BDF8',
          blur: 18,
        });
      });

    const ac2 = new AbortController();
    await assert.rejects(
      heavyComp.render(
        {
          backend: 'cpu',
          workers: 1,
          chunks: 1,
          signal: ac2.signal,
          outputs: [{ path: path.join(tmp, 'aborted2.mp4'), codec: 'h264', encoder: { mode: 'software' }, preset: 'slow' }],
        },
        () => ac2.abort(),
      ),
      (err: unknown) => err instanceof FramexError && err.code === 'ABORTED',
    );

    await assert.rejects(
      heavyComp.render({
        backend: 'cpu',
        workers: 1,
        chunks: 1,
        timeoutMs: 1,
        outputs: [{ path: path.join(tmp, 'timed_out.mp4'), codec: 'h264', encoder: { mode: 'software' }, preset: 'slow' }],
      }),
      (err: unknown) => err instanceof FramexError && err.code === 'TIMEOUT',
    );

    const recovered = await probe({ session });
    assert.equal(recovered.engine_version, '0.3.0');

    // 5. PreviewHandle.close() shuts down cleanly with X-Framex-Token
    const prevComp = new Composition({
      id: 'TsM5APrev',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 10,
      background: '#0F172A',
      session,
    }).sequence(0, 10, (s) => {
      s.rect({ x: 20, y: 20, width: 100, height: 60, fill: '#38BDF8' });
    });
    const prev = await prevComp.preview({ host: '127.0.0.1', port: 0, scale: 0.25, backend: 'cpu' });
    const metaResp = await fetch(`${prev.url}/api/meta`);
    assert.equal(metaResp.status, 200);
    await prev.close();
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('m5b: sceneSchema, fromSceneDocument layerSeq safety, validate(throwOnError=false), stillBytes, compareImages, doctor, and templates', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'framex-ts-m5b-'));
  const session = new FramexSession();
  try {
    // 1. Live sceneSchema matches committed schema file
    const liveSchema = await sdk.sceneSchema({ session });
    assert.equal(liveSchema.title, 'SceneDocument');
    assert.ok(typeof liveSchema.$schema === 'string');
    const schemaFile = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      '../../../schemas/scene-document.schema.json',
    );
    const committed = JSON.parse(fs.readFileSync(schemaFile, 'utf8')) as Record<string, unknown>;
    assert.deepEqual(liveSchema, committed);

    // 2. doctor() reports healthy toolchain
    const docReport = await sdk.doctor({ session });
    assert.equal(docReport.ok, true);
    assert.equal(docReport.engine_version, '0.3.0');
    assert.equal(docReport.ffmpeg_ok, true);
    assert.ok(docReport.binary_path && fs.existsSync(docReport.binary_path));
    assert.ok(docReport.checks.some((c) => c.name === 'native_binary' && c.ok));

    // 3. Composition.fromSceneDocument clones & avoids layer_<n> ID collisions across nested trees
    const rawDoc = new Composition({
      id: 'RawSeed',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 30,
      background: '#0F172A',
    })
      .sequence(0, 30, (s) => {
        s.group({}, (g) => {
          g.rect({ id: 'layer_12', width: 80, height: 40, fill: '#38BDF8' });
        });
      })
      .toSceneDocument();

    const imported = Composition.fromSceneDocument(rawDoc, { session });
    imported.sequence(0, 30, (s) => {
      s.circle({ x: 100, y: 80, radius: 20, fill: '#A855F7' });
    });
    const importedDoc = imported.toSceneDocument();
    assert.equal(rawDoc.layers.length, 1);
    assert.equal(importedDoc.layers.length, 2);
    assert.equal(importedDoc.layers[1]!.id, 'layer_13');

    // 4. validate({ throwOnError: false }) returns structured diagnostics instead of throwing
    const badComp = new Composition({
      id: 'InvalidComp',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 10,
      session,
    }).sequence(0, 10, (s) => {
      s.image({ assetId: 'missing_asset', width: 50, height: 50 });
    });
    await assert.rejects(
      badComp.validate(),
      (err: unknown) => err instanceof FramexError && err.code === 'VALIDATION_FAILED',
    );
    const valReport = await badComp.validate({ throwOnError: false });
    assert.equal(valReport.valid, false);
    assert.ok(valReport.diagnostics.length > 0);

    // 5. stillBytes + compareImages (identical and diff with heatmap)
    const compA = new Composition({
      id: 'DiffA',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 10,
      background: '#0F172A',
      session,
    }).sequence(0, 10, (s) => {
      s.rect({ x: 40, y: 40, width: 120, height: 80, radius: 12, fill: '#38BDF8' });
    });
    const compB = new Composition({
      id: 'DiffB',
      width: 320,
      height: 180,
      fps: 30,
      totalFrames: 10,
      background: '#0F172A',
      session,
    }).sequence(0, 10, (s) => {
      s.rect({ x: 40, y: 40, width: 120, height: 80, radius: 12, fill: '#F43F5E' });
    });

    const bytesRes = await compA.stillBytes({ frame: 0, scale: 1, backend: 'cpu' });
    assert.equal(bytesRes.width, 320);
    assert.equal(bytesRes.height, 180);
    assert.ok(bytesRes.bytes > 100);
    assert.deepEqual(
      Array.from(bytesRes.png.subarray(0, 8)),
      [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
    );

    const pngA = path.join(tmp, 'a.png');
    const pngB = path.join(tmp, 'b.png');
    const diffPng = path.join(tmp, 'diff.png');
    await compA.still(pngA, { frame: 0, backend: 'cpu' });
    await compB.still(pngB, { frame: 0, backend: 'cpu' });

    const sameReport = await sdk.compareImages(pngA, pngA, { session });
    assert.equal(sameReport.identical, true);
    assert.ok(sameReport.ssim >= 0.9999);
    assert.equal(sameReport.psnr_db, null);

    const diffReport = await sdk.compareImages(pngA, pngB, { diffOutputPath: diffPng, session });
    assert.equal(diffReport.identical, false);
    assert.ok(diffReport.ssim < 0.99);
    assert.ok(typeof diffReport.psnr_db === 'number' && Number.isFinite(diffReport.psnr_db));
    assert.ok(diffReport.diff_pixel_ratio > 0);
    assert.equal(diffReport.diff_output_path, path.resolve(diffPng));
    assert.ok(fs.existsSync(diffPng));

    // 6. All 5 templates list, validate, and render stillBytes
    const catalog = sdk.listTemplates();
    assert.equal(catalog.length, 5);

    const builtTemplates = await Promise.all([
      sdk.buildTemplate('explainer_slide', {
        title: 'Framex M5-B',
        kicker: 'RELEASE',
        subtitle: 'Agent-native rendering SDK',
        bullets: ['Live Schema', 'In-Memory PNG', 'MCP Server'],
        footer: 'framex 0.3.0',
        session,
      }),
      sdk.buildTemplate('code_walkthrough', {
        code: 'const comp = sdk.explainerSlide({ title: "Hi" });',
        language: 'ts',
        title: 'Quickstart',
        highlightLines: [1],
        session,
      }),
      sdk.buildTemplate('metrics_dashboard', {
        title: 'Render KPIs',
        kpis: [
          { label: 'FPS', value: '142', delta: '+18%' },
          { label: 'SSIM', value: '0.999', delta: 'Exact' },
        ],
        chart: {
          type: 'bar',
          data: [
            { label: 'CPU', value: 42 },
            { label: 'GPU', value: 142 },
          ],
        },
        session,
      }),
      sdk.buildTemplate('vertical_karaoke', {
        title: 'Framex Captions',
        captionsText: '1\n00:00:00,000 --> 00:00:02,000\nRender faster in Rust.\n',
        captionsFormat: 'srt',
        session,
      }),
      sdk.buildTemplate('lower_third_overlay', {
        name: 'Framex Studio',
        role: 'Rust + Skia Engine',
        badge: 'v0.3.0',
        session,
      }),
    ]);

    for (const tplComp of builtTemplates) {
      const vr = await tplComp.validate();
      assert.equal(vr.valid, true);
      const sb = await tplComp.stillBytes({ frame: 10, scale: 0.25, backend: 'cpu' });
      assert.ok(sb.png.length > 100);
    }
  } finally {
    await session.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
