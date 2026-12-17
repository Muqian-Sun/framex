import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import {
  anim,
  Composition,
  Easing,
  FramexError,
  FramexSession,
  probe,
  resolveRuntimeBinary,
  type ProgressEvent,
} from '../src/index.js';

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

test('private framex-runtime rejects direct CLI invocation (SDK-only contract)', () => {
  const bin = resolveRuntimeBinary();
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
