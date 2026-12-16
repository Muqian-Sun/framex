/**
 * Private IPC client driving the managed Rust `framex-runtime` binary over framed MessagePack + NDJSON.
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { encode } from '@msgpack/msgpack';
import {
  PROTOCOL_MAGIC,
  PROTOCOL_VERSION,
  type Diagnostic,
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

export async function invokeRuntime<T>(
  command: Record<string, unknown>,
  opts: {
    runtimePath?: string;
    onProgress?: (ev: ProgressEvent) => void;
  } = {},
): Promise<T> {
  const bin = resolveRuntimeBinary(opts.runtimePath);
  const envelope = {
    magic: PROTOCOL_MAGIC,
    version: PROTOCOL_VERSION,
    sdk_name: '@framex/sdk',
    sdk_version: '0.1.0',
    command,
  };

  const body = encode(envelope);
  const magicBytes = Buffer.from(PROTOCOL_MAGIC, 'ascii');
  const framed = Buffer.concat([magicBytes, Buffer.from(body.buffer, body.byteOffset, body.byteLength)]);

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
