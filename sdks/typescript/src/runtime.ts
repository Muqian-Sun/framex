/**
 * Private IPC client & persistent FramexSession daemon driving the managed Rust `framex-runtime`
 * binary over framed MessagePack + NDJSON.
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcessByStdio } from 'node:child_process';
import type { Readable, Writable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { encode } from '@msgpack/msgpack';
import {
  PROTOCOL_MAGIC,
  PROTOCOL_VERSION,
  type Diagnostic,
  type HostProbeReport,
  type ProgressEvent,
} from './types.js';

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

export function resolveRuntimeBinary(explicitPath?: string): string {
  const candidates: string[] = [];
  if (explicitPath) candidates.push(path.resolve(explicitPath));
  if (process.env.FRAMEX_RUNTIME_PATH) candidates.push(path.resolve(process.env.FRAMEX_RUNTIME_PATH));

  const here = path.dirname(fileURLToPath(import.meta.url));
  const exe = process.platform === 'win32' ? 'framex-runtime.exe' : 'framex-runtime';
  candidates.push(
    path.resolve(here, '../bin', exe),
    path.resolve(here, '../../../target/release', exe),
    path.resolve(here, '../../../target/debug', exe),
  );

  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new FramexError(
    'RUNTIME_NOT_FOUND',
    `Could not locate framex-runtime binary. Checked:\n${candidates.join('\n')}`,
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
 * Persistent warm `framex-runtime --sdk-session` process for fast AI Agent iteration loops.
 * Eliminates repeated process startup, GPU probing, and image/font asset decoding across
 * `probe -> validate -> still -> grid -> render`.
 */
export class FramexSession {
  private readonly runtimePath?: string;
  private child: ChildProcessByStdio<Writable, Readable, Readable> | null = null;
  private stdoutBuf = '';
  private stderrBuf = '';
  private active: PendingRequest | null = null;
  private queueTail: Promise<void> = Promise.resolve();

  constructor(runtimePath?: string) {
    this.runtimePath = runtimePath;
  }

  private ensureStarted(): ChildProcessByStdio<Writable, Readable, Readable> {
    if (this.child && this.child.exitCode === null && !this.child.killed) {
      return this.child;
    }
    const bin = resolveRuntimeBinary(this.runtimePath);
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
            msg.code ?? 'RUNTIME_ERROR',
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
      cur?.reject(new FramexError('SPAWN_ERROR', `Failed to start framex-runtime session: ${err.message}`));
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
            `framex-runtime session exited with code ${code}${this.stderrBuf ? `: ${this.stderrBuf.trim()}` : ''}`,
          ),
        );
      }
    });

    return child;
  }

  async invoke<T>(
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
    return this.invoke<HostProbeReport>({ op: 'probe' });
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

export async function invokeRuntime<T>(
  command: Record<string, unknown>,
  opts: {
    runtimePath?: string;
    session?: FramexSession;
    onProgress?: (ev: ProgressEvent) => void;
  } = {},
): Promise<T> {
  if (opts.session) {
    return opts.session.invoke<T>(command, { onProgress: opts.onProgress });
  }

  const bin = resolveRuntimeBinary(opts.runtimePath);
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
        reject(new FramexError(msg.code ?? 'RUNTIME_ERROR', msg.message ?? 'unknown error', msg.diagnostics ?? []));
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
        reject(new FramexError('SPAWN_ERROR', `Failed to start framex-runtime: ${err.message}`));
      }
    });

    child.on('close', (code) => {
      if (stdoutBuf.trim()) handleLine(stdoutBuf);
      if (!settled) {
        settled = true;
        reject(
          new FramexError(
            'RUNTIME_EXIT',
            `framex-runtime exited with code ${code} without result${stderrBuf ? `: ${stderrBuf.trim()}` : ''}`,
          ),
        );
      }
    });

    child.stdin.end(framed);
  });
}
