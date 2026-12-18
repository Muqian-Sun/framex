/**
 * Internal IPC client & persistent FramexSession managing the encapsulated native engine.
 * Raw binary paths, IPC protocol constants, and transport invocation are kept private to the SDK.
 */

import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { spawn, type ChildProcessByStdio } from 'node:child_process';
import type { Readable, Writable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { encode } from '@msgpack/msgpack';
import type { Diagnostic, HostProbeReport, PreviewHandle, PreviewReadyInfo, ProgressEvent } from './types.js';

const PROTOCOL_MAGIC = 'FRMX';
const PROTOCOL_VERSION = 1;

/** Internal symbol used by Composition/probe to dispatch requests through FramexSession. */
export const INTERNAL_INVOKE = Symbol('framex.internalInvoke');

export class FramexError extends Error {
  readonly code: string;
  readonly diagnostics: Diagnostic[];

  constructor(code: string, message: string, diagnostics: Diagnostic[] = []) {
    super(
      diagnostics.length > 0
        ? `${code}: ${message}\n${diagnostics.map((d) => `  - [${d.code}] ${d.path}: ${d.message}`).join('\n')}`
        : `${code}: ${message}`,
    );
    this.name = 'FramexError';
    this.code = code;
    this.diagnostics = diagnostics;
  }
}

function ensureExecutable(filePath: string): void {
  if (process.platform === 'win32') return;
  try {
    const mode = fs.statSync(filePath).mode;
    if ((mode & 0o111) === 0) {
      fs.chmodSync(filePath, mode | 0o755);
    }
  } catch {
    // Best-effort permission normalization for bundled binaries
  }
}

/** @internal */
export function _resolveEngineBinary(): string {
  const candidates: string[] = [];
  const envPath = process.env._FRAMEX_ENGINE_PATH || process.env.FRAMEX_RUNTIME_PATH;
  if (envPath) candidates.push(path.resolve(envPath));

  const here = path.dirname(fileURLToPath(import.meta.url));
  const exe = process.platform === 'win32' ? 'framex-runtime.exe' : 'framex-runtime';
  candidates.push(
    path.resolve(here, '../bin', exe),
    path.resolve(here, '../../../target/release', exe),
    path.resolve(here, '../../../target/debug', exe),
  );

  for (const c of candidates) {
    if (fs.existsSync(c)) {
      ensureExecutable(c);
      return c;
    }
  }
  throw new FramexError(
    'ENGINE_NOT_FOUND',
    'Could not locate bundled framex native engine binary inside @framex/sdk.',
  );
}

function encodeEnvelope(command: Record<string, unknown>): Buffer {
  const envelope = {
    magic: PROTOCOL_MAGIC,
    version: PROTOCOL_VERSION,
    sdk_name: '@framex/sdk',
    sdk_version: '0.1.0',
    command,
  };
  const body = encode(envelope);
  const magicBytes = Buffer.from(PROTOCOL_MAGIC, 'ascii');
  return Buffer.concat([magicBytes, Buffer.from(body.buffer, body.byteOffset, body.byteLength)]);
}

interface PendingRequest {
  resolve: (value: any) => void;
  reject: (err: Error) => void;
  onProgress?: (ev: ProgressEvent) => void;
}

/**
 * Persistent warm rendering session for fast AI Agent iteration loops.
 * Eliminates repeated engine startup, GPU probing, and image/font asset decoding across
 * `probe -> validate -> still -> grid -> render`.
 */
export class FramexSession {
  private child: ChildProcessByStdio<Writable, Readable, Readable> | null = null;
  private stdoutBuf = '';
  private stderrBuf = '';
  private active: PendingRequest | null = null;
  private queueTail: Promise<void> = Promise.resolve();

  constructor() {}

  private ensureStarted(): ChildProcessByStdio<Writable, Readable, Readable> {
    if (this.child && this.child.exitCode === null && !this.child.killed) {
      return this.child;
    }
    const bin = _resolveEngineBinary();
    const child = spawn(bin, ['--sdk-session'], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.child = child;
    this.stdoutBuf = '';
    this.stderrBuf = '';

    const handleLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg: any;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        return;
      }
      const cur = this.active;
      if (!cur) return;
      if (msg.event === 'progress') {
        cur.onProgress?.({
          done: msg.done,
          total: msg.total,
          fps: msg.fps,
          backend: msg.backend,
        });
      } else if (msg.event === 'result' && msg.ok) {
        this.active = null;
        cur.resolve(msg.data);
      } else if (msg.event === 'error') {
        this.active = null;
        cur.reject(
          new FramexError(
            msg.code ?? 'ENGINE_ERROR',
            msg.message ?? 'unknown error',
            msg.diagnostics ?? [],
          ),
        );
      }
    };

    child.stdout.on('data', (chunk: Buffer) => {
      this.stdoutBuf += chunk.toString('utf8');
      let nl = this.stdoutBuf.indexOf('\n');
      while (nl >= 0) {
        const line = this.stdoutBuf.slice(0, nl);
        this.stdoutBuf = this.stdoutBuf.slice(nl + 1);
        handleLine(line);
        nl = this.stdoutBuf.indexOf('\n');
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      this.stderrBuf += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      const cur = this.active;
      this.active = null;
      this.child = null;
      cur?.reject(new FramexError('SPAWN_ERROR', `Failed to start framex native engine session: ${err.message}`));
    });

    child.on('close', (code) => {
      if (this.stdoutBuf.trim()) handleLine(this.stdoutBuf);
      const cur = this.active;
      this.active = null;
      if (this.child === child) this.child = null;
      if (cur) {
        cur.reject(
          new FramexError(
            'SESSION_CLOSED',
            `framex native engine session exited with code ${code}${this.stderrBuf ? `: ${this.stderrBuf.trim()}` : ''}`,
          ),
        );
      }
    });

    return child;
  }

  /** @internal */
  async [INTERNAL_INVOKE]<T>(
    command: Record<string, unknown>,
    opts: { onProgress?: (ev: ProgressEvent) => void } = {},
  ): Promise<T> {
    const run = async (): Promise<T> => {
      const child = this.ensureStarted();
      const payload = encodeEnvelope(command);
      const header = Buffer.alloc(4);
      header.writeUInt32BE(payload.byteLength, 0);
      const frame = Buffer.concat([header, payload]);

      return new Promise<T>((resolve, reject) => {
        this.active = { resolve, reject, onProgress: opts.onProgress };
        child.stdin.write(frame, (err) => {
          if (err && this.active) {
            const cur = this.active;
            this.active = null;
            cur.reject(new FramexError('SESSION_WRITE_ERROR', `Failed writing session request: ${err.message}`));
          }
        });
      });
    };

    const resultPromise = this.queueTail.then(run, run);
    this.queueTail = resultPromise.then(
      () => undefined,
      () => undefined,
    );
    return resultPromise;
  }

  async probe(): Promise<HostProbeReport> {
    return this[INTERNAL_INVOKE]<HostProbeReport>({ op: 'probe' });
  }

  async close(): Promise<void> {
    const child = this.child;
    this.child = null;
    if (!child) return;
    await new Promise<void>((resolve) => {
      let done = false;
      const finish = () => {
        if (!done) {
          done = true;
          resolve();
        }
      };
      child.once('close', finish);
      try {
        child.stdin.end();
      } catch {
        child.kill();
      }
      setTimeout(() => {
        if (!done) {
          child.kill();
          finish();
        }
      }, 2000).unref();
    });
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}

/** @internal */
export async function _invokeEngine<T>(
  command: Record<string, unknown>,
  opts: {
    session?: FramexSession;
    onProgress?: (ev: ProgressEvent) => void;
  } = {},
): Promise<T> {
  if (opts.session) {
    return opts.session[INTERNAL_INVOKE]<T>(command, { onProgress: opts.onProgress });
  }

  const bin = _resolveEngineBinary();
  const framed = encodeEnvelope(command);

  return new Promise<T>((resolve, reject) => {
    const child = spawn(bin, ['--sdk-ipc'], { stdio: ['pipe', 'pipe', 'pipe'] });
    let stdoutBuf = '';
    let stderrBuf = '';
    let settled = false;

    const handleLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg: any;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        return;
      }
      if (msg.event === 'progress') {
        opts.onProgress?.({
          done: msg.done,
          total: msg.total,
          fps: msg.fps,
          backend: msg.backend,
        });
      } else if (msg.event === 'result' && msg.ok) {
        settled = true;
        resolve(msg.data as T);
      } else if (msg.event === 'error') {
        settled = true;
        reject(new FramexError(msg.code ?? 'ENGINE_ERROR', msg.message ?? 'unknown error', msg.diagnostics ?? []));
      }
    };

    child.stdout.on('data', (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf8');
      let nl = stdoutBuf.indexOf('\n');
      while (nl >= 0) {
        const line = stdoutBuf.slice(0, nl);
        stdoutBuf = stdoutBuf.slice(nl + 1);
        handleLine(line);
        nl = stdoutBuf.indexOf('\n');
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      if (!settled) {
        settled = true;
        reject(new FramexError('SPAWN_ERROR', `Failed to start framex native engine: ${err.message}`));
      }
    });

    child.on('close', (code) => {
      if (stdoutBuf.trim()) handleLine(stdoutBuf);
      if (!settled) {
        settled = true;
        reject(
          new FramexError(
            'ENGINE_EXIT',
            `framex native engine exited with code ${code} without result${stderrBuf ? `: ${stderrBuf.trim()}` : ''}`,
          ),
        );
      }
    });

    child.stdin.end(framed);
  });
}

function openBrowserUrl(url: string): void {
  try {
    if (process.platform === 'darwin') {
      spawn('open', [url], { stdio: 'ignore', detached: true }).unref();
    } else if (process.platform === 'win32') {
      spawn('cmd', ['/c', 'start', '', url], { stdio: 'ignore', detached: true }).unref();
    } else {
      spawn('xdg-open', [url], { stdio: 'ignore', detached: true }).unref();
    }
  } catch {
    // Best-effort browser open
  }
}

/** @internal */
export async function _startPreview(
  command: Record<string, unknown>,
  opts: { open?: boolean } = {},
): Promise<PreviewHandle> {
  const bin = _resolveEngineBinary();
  const framed = encodeEnvelope(command);

  return new Promise<PreviewHandle>((resolve, reject) => {
    const child = spawn(bin, ['--sdk-ipc'], { stdio: ['pipe', 'pipe', 'pipe'] });
    let stdoutBuf = '';
    let stderrBuf = '';
    let readySettled = false;
    let closed = false;

    const closePromise = new Promise<void>((resClose) => {
      child.once('close', () => {
        closed = true;
        resClose();
      });
    });

    const handleLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg: any;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        return;
      }
      if (msg.event === 'preview_ready' && !readySettled) {
        readySettled = true;
        const info: PreviewReadyInfo = {
          url: msg.url,
          host: msg.host,
          port: msg.port,
          scene_id: msg.scene_id,
          width: msg.width,
          height: msg.height,
          fps: msg.fps,
          total_frames: msg.total_frames,
          backend: msg.backend,
          has_audio: Boolean(msg.has_audio),
        };
        if (opts.open) {
          openBrowserUrl(info.url);
        }
        const close = async (): Promise<void> => {
          if (closed) return;
          await new Promise<void>((resReq) => {
            const req = http.request(
              {
                hostname: info.host,
                port: info.port,
                path: '/api/shutdown',
                method: 'POST',
                timeout: 1500,
              },
              (resp) => {
                resp.resume();
                resp.on('end', () => resReq());
              },
            );
            req.on('error', () => resReq());
            req.on('timeout', () => {
              req.destroy();
              resReq();
            });
            req.end();
          });
          await Promise.race([
            closePromise,
            new Promise<void>((resT) =>
              setTimeout(() => {
                if (!closed) child.kill();
                resT();
              }, 2000).unref(),
            ),
          ]);
        };
        const handle: PreviewHandle = {
          ...info,
          close,
          async [Symbol.asyncDispose]() {
            await close();
          },
        };
        resolve(handle);
      } else if (msg.event === 'error' && !readySettled) {
        readySettled = true;
        reject(new FramexError(msg.code ?? 'ENGINE_ERROR', msg.message ?? 'preview error', msg.diagnostics ?? []));
      }
    };

    child.stdout.on('data', (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf8');
      let nl = stdoutBuf.indexOf('\n');
      while (nl >= 0) {
        const line = stdoutBuf.slice(0, nl);
        stdoutBuf = stdoutBuf.slice(nl + 1);
        handleLine(line);
        nl = stdoutBuf.indexOf('\n');
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      if (!readySettled) {
        readySettled = true;
        reject(new FramexError('SPAWN_ERROR', `Failed to start framex preview server: ${err.message}`));
      }
    });

    child.on('close', (code) => {
      if (stdoutBuf.trim()) handleLine(stdoutBuf);
      if (!readySettled) {
        readySettled = true;
        reject(
          new FramexError(
            'PREVIEW_EXIT',
            `framex preview server exited with code ${code} before becoming ready${stderrBuf ? `: ${stderrBuf.trim()}` : ''}`,
          ),
        );
      }
    });

    child.stdin.end(framed);
  });
}
