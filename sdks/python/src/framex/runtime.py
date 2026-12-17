"""Private IPC client & persistent FramexSession daemon driving `framex-runtime` via FRMX MessagePack + NDJSON."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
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


def _encode_envelope(command: dict[str, Any]) -> bytes:
    envelope = {
        "magic": "FRMX",
        "version": PROTOCOL_VERSION,
        "sdk_name": "framex-py",
        "sdk_version": "0.1.0",
        "command": command,
    }
    packed = msgpack.packb(envelope, use_bin_type=True)
    assert isinstance(packed, (bytes, bytearray))
    return PROTOCOL_MAGIC + bytes(packed)


def _parse_event_line(
    raw_line: bytes,
    on_progress: Callable[[dict[str, Any]], None] | None,
) -> tuple[str | None, Any]:
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line:
        return (None, None)
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        return (None, None)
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
        return ("progress", None)
    if ev == "result" and msg.get("ok"):
        return ("result", msg["data"])
    if ev == "error":
        diags = [
            Diagnostic(path=d["path"], code=d["code"], message=d["message"])
            for d in msg.get("diagnostics", [])
        ]
        return (
            "error",
            FramexError(
                msg.get("code", "RUNTIME_ERROR"),
                msg.get("message", "unknown error"),
                diags,
            ),
        )
    return (None, None)


class FramexSession:
    """Persistent warm `framex-runtime --sdk-session` process for fast Agent iteration loops.

    Eliminates repeated subprocess startup, GPU probing, and image/font asset decoding across
    `probe -> validate -> still -> grid -> render` calls.
    """

    def __init__(self, runtime_path: str | Path | None = None) -> None:
        self._runtime_path = runtime_path
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        binary = resolve_runtime_binary(self._runtime_path)
        self._proc = subprocess.Popen(
            [str(binary), "--sdk-session"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self._proc

    def invoke(
        self,
        command: dict[str, Any],
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        payload = _encode_envelope(command)
        frame = struct.pack(">I", len(payload)) + payload

        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            try:
                proc.stdin.write(frame)
                proc.stdin.flush()
            except OSError as exc:
                self._reset_locked()
                raise FramexError("SESSION_WRITE_ERROR", f"failed writing to framex session: {exc}") from exc

            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    rc = proc.wait()
                    self._reset_locked()
                    raise FramexError(
                        "SESSION_CLOSED",
                        f"framex-runtime session exited unexpectedly with code {rc}"
                        + (f": {stderr_text}" if stderr_text else ""),
                    )
                kind, data = _parse_event_line(raw_line, on_progress)
                if kind == "result":
                    return data
                if kind == "error":
                    raise data

    def probe(self) -> dict[str, Any]:
        return self.invoke({"op": "probe"})

    def _reset_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()

    def close(self) -> None:
        with self._lock:
            self._reset_locked()

    def __enter__(self) -> FramexSession:
        with self._lock:
            self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def invoke_runtime(
    command: dict[str, Any],
    *,
    runtime_path: str | Path | None = None,
    session: FramexSession | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if session is not None:
        return session.invoke(command, on_progress=on_progress)

    binary = resolve_runtime_binary(runtime_path)
    payload = _encode_envelope(command)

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
            kind, data = _parse_event_line(raw_line, on_progress)
            if kind == "result":
                result_data = data
            elif kind == "error":
                error_obj = data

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
