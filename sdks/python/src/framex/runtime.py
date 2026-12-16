"""Private IPC client driving the managed Rust `framex-runtime` binary via framed MessagePack + NDJSON."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import msgpack

PROTOCOL_MAGIC = b"FRMX"
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Diagnostic:
    path: str
    code: str
    message: str


class FramexError(RuntimeError):
    def __init__(self, code: str, message: str, diagnostics: list[Diagnostic] | None = None) -> None:
        self.code = code
        self.diagnostics = diagnostics or []
        detail = ""
        if self.diagnostics:
            lines = [f"  - [{d.code}] {d.path}: {d.message}" for d in self.diagnostics]
            detail = "\n" + "\n".join(lines)
        super().__init__(f"{code}: {message}{detail}")


def resolve_runtime_binary(explicit_path: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path).resolve())
    env_path = os.environ.get("FRAMEX_RUNTIME_PATH")
    if env_path:
        candidates.append(Path(env_path).resolve())

    here = Path(__file__).resolve().parent
    exe = "framex-runtime.exe" if sys.platform == "win32" else "framex-runtime"
    candidates.extend(
        [
            here / "bin" / exe,
            (here / "../../../../target/release" / exe).resolve(),
            (here / "../../../../target/debug" / exe).resolve(),
        ]
    )

    for c in candidates:
        if c.is_file():
            return c
    raise FramexError(
        "RUNTIME_NOT_FOUND",
        "Could not locate framex-runtime binary. Checked:\n" + "\n".join(str(c) for c in candidates),
    )


def invoke_runtime(
    command: dict[str, Any],
    *,
    runtime_path: str | Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    binary = resolve_runtime_binary(runtime_path)
    envelope = {
        "magic": "FRMX",
        "version": PROTOCOL_VERSION,
        "sdk_name": "framex-py",
        "sdk_version": "0.1.0",
        "command": command,
    }
    payload = PROTOCOL_MAGIC + msgpack.packb(envelope, use_bin_type=True)

    result_data: dict[str, Any] | None = None
    error_obj: FramexError | None = None

    with subprocess.Popen(
        [str(binary), "--sdk-ipc"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except BrokenPipeError:
            pass

        for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = msg.get("event")
            if ev == "progress":
                if on_progress is not None:
                    on_progress(
                        {
                            "done": msg["done"],
                            "total": msg["total"],
                            "fps": msg["fps"],
                            "backend": msg["backend"],
                        }
                    )
            elif ev == "result" and msg.get("ok"):
                result_data = msg["data"]
            elif ev == "error":
                diags = [
                    Diagnostic(path=d["path"], code=d["code"], message=d["message"])
                    for d in msg.get("diagnostics", [])
                ]
                error_obj = FramexError(
                    msg.get("code", "RUNTIME_ERROR"),
                    msg.get("message", "unknown error"),
                    diags,
                )

        stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        rc = proc.wait()

    if error_obj is not None:
        raise error_obj
    if result_data is not None:
        return result_data
    raise FramexError(
        "RUNTIME_EXIT",
        f"framex-runtime exited with code {rc} without result"
        + (f": {stderr_text}" if stderr_text else ""),
    )
