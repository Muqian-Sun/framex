"""Internal IPC client & persistent FramexSession managing the encapsulated native engine.

Raw binary paths, protocol framing, and low-level invocation remain private to the SDK.
"""

from __future__ import annotations

import atexit
import json
import os
import stat
import struct
import subprocess
import sys
import threading
import urllib.request
import weakref
import webbrowser
from collections import deque
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
from typing import Any, Callable

import msgpack

_PROTOCOL_MAGIC = b"FRMX"
_PROTOCOL_VERSION = 1
_MAX_STDERR_BYTES = 65_536
_CACHED_SDK_VERSION: str | None = None
_LIVE_HANDLES: weakref.WeakSet[Any] = weakref.WeakSet()


def _sdk_version() -> str:
    global _CACHED_SDK_VERSION
    if _CACHED_SDK_VERSION is None:
        try:
            _CACHED_SDK_VERSION = _pkg_version("framex")
        except PackageNotFoundError:
            _CACHED_SDK_VERSION = "0.2.0"
    return _CACHED_SDK_VERSION


def _cleanup_live_handles() -> None:
    for h in list(_LIVE_HANDLES):
        try:
            h.close()
        except Exception:
            pass


atexit.register(_cleanup_live_handles)


class _StderrDrain:
    """Continuously drains a child process's stderr into a bounded buffer to prevent pipe deadlocks."""

    def __init__(self, stream: Any, max_bytes: int = _MAX_STDERR_BYTES) -> None:
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self._thread.start()

    def _run(self, stream: Any) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                with self._lock:
                    self._chunks.append(chunk)
                    self._size += len(chunk)
                    while self._size > self._max_bytes and len(self._chunks) > 1:
                        removed = self._chunks.popleft()
                        self._size -= len(removed)
        except Exception:
            pass

    def join(self, timeout: float = 1.0) -> None:
        self._thread.join(timeout=timeout)

    def text(self) -> str:
        with self._lock:
            raw = b"".join(self._chunks)
        return raw.decode("utf-8", errors="replace").strip()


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


def _ensure_executable(path: Path) -> None:
    if sys.platform == "win32":
        return
    try:
        mode = path.stat().st_mode
        if (mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)) == 0:
            path.chmod(mode | 0o755)
    except OSError:
        pass


def _resolve_engine_binary() -> Path:
    candidates: list[Path] = []
    env_path = os.environ.get("_FRAMEX_ENGINE_PATH") or os.environ.get("FRAMEX_RUNTIME_PATH")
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
            _ensure_executable(c)
            return c
    raise FramexError(
        "ENGINE_NOT_FOUND",
        "Could not locate bundled framex native engine binary inside the framex package.",
    )


def _encode_envelope(command: dict[str, Any]) -> bytes:
    envelope = {
        "magic": "FRMX",
        "version": _PROTOCOL_VERSION,
        "sdk_name": "framex-py",
        "sdk_version": _sdk_version(),
        "command": command,
    }
    packed = msgpack.packb(envelope, use_bin_type=True)
    assert isinstance(packed, (bytes, bytearray))
    return _PROTOCOL_MAGIC + bytes(packed)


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
                msg.get("code", "ENGINE_ERROR"),
                msg.get("message", "unknown error"),
                diags,
            ),
        )
    return (None, None)


class FramexSession:
    """Persistent warm rendering session for fast Agent iteration loops.

    Eliminates repeated engine startup, GPU probing, and image/font asset decoding across
    `probe -> validate -> still -> grid -> render` calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_drain: _StderrDrain | None = None
        _LIVE_HANDLES.add(self)

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        binary = _resolve_engine_binary()
        proc = subprocess.Popen(
            [str(binary), "--sdk-session"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stderr is not None
        self._proc = proc
        self._stderr_drain = _StderrDrain(proc.stderr)
        return proc

    def _invoke(
        self,
        command: dict[str, Any],
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        payload = _encode_envelope(command)
        frame = struct.pack(">I", len(payload)) + payload

        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(frame)
                proc.stdin.flush()
            except OSError as exc:
                self._reset_locked()
                raise FramexError("SESSION_WRITE_ERROR", f"failed writing to framex session: {exc}") from exc

            try:
                while True:
                    raw_line = proc.stdout.readline()
                    if not raw_line:
                        rc = proc.wait()
                        if self._stderr_drain is not None:
                            self._stderr_drain.join(timeout=1.0)
                            stderr_text = self._stderr_drain.text()
                        else:
                            stderr_text = ""
                        self._reset_locked()
                        raise FramexError(
                            "SESSION_CLOSED",
                            f"framex native engine session exited unexpectedly with code {rc}"
                            + (f": {stderr_text}" if stderr_text else ""),
                        )
                    kind, data = _parse_event_line(raw_line, on_progress)
                    if kind == "result":
                        return data
                    if kind == "error":
                        raise data
            except FramexError:
                raise
            except BaseException:
                # Reset on callback exceptions or KeyboardInterrupt so no stale response leaks into next call
                self._reset_locked()
                raise

    def probe(self) -> dict[str, Any]:
        return self._invoke({"op": "probe"})

    def _reset_locked(self) -> None:
        proc = self._proc
        drain = self._stderr_drain
        self._proc = None
        self._stderr_drain = None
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
            if drain is not None:
                drain.join(timeout=1.0)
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


def _invoke_engine(
    command: dict[str, Any],
    *,
    session: FramexSession | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if session is not None:
        return session._invoke(command, on_progress=on_progress)

    binary = _resolve_engine_binary()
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
        stderr_drain = _StderrDrain(proc.stderr)
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except BrokenPipeError:
            pass

        try:
            for raw_line in proc.stdout:
                kind, data = _parse_event_line(raw_line, on_progress)
                if kind == "result":
                    result_data = data
                elif kind == "error":
                    error_obj = data
        except BaseException:
            proc.kill()
            proc.wait()
            stderr_drain.join(timeout=1.0)
            raise

        rc = proc.wait()
        stderr_drain.join(timeout=1.0)
        stderr_text = stderr_drain.text()

    if error_obj is not None:
        raise error_obj
    if result_data is not None:
        return result_data
    raise FramexError(
        "ENGINE_EXIT",
        f"framex native engine exited with code {rc} without result"
        + (f": {stderr_text}" if stderr_text else ""),
    )


class PreviewHandle:
    """Handle to a running local framex Studio preview server.

    Supports `with comp.preview() as srv:` context management and explicit `srv.close()`.
    """

    def __init__(
        self,
        info: dict[str, Any],
        proc: subprocess.Popen[bytes],
        stderr_drain: _StderrDrain,
    ) -> None:
        self.url: str = str(info["url"])
        self.host: str = str(info["host"])
        self.port: int = int(info["port"])
        self.scene_id: str = str(info["scene_id"])
        self.width: int = int(info["width"])
        self.height: int = int(info["height"])
        self.fps: float = float(info["fps"])
        self.total_frames: int = int(info["total_frames"])
        self.backend: str = str(info["backend"])
        self.has_audio: bool = bool(info.get("has_audio", False))
        self._proc: subprocess.Popen[bytes] | None = proc
        self._stderr_drain: _StderrDrain | None = stderr_drain
        self._lock = threading.Lock()
        _LIVE_HANDLES.add(self)

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            drain = self._stderr_drain
            self._proc = None
            self._stderr_drain = None
            if proc is None:
                return
            try:
                req = urllib.request.Request(f"{self.url}/api/shutdown", data=b"", method="POST")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    resp.read()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            finally:
                if drain is not None:
                    drain.join(timeout=1.0)
                if proc.stdout and not proc.stdout.closed:
                    proc.stdout.close()
                if proc.stderr and not proc.stderr.closed:
                    proc.stderr.close()

    def __enter__(self) -> PreviewHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _start_preview(command: dict[str, Any], *, open_browser: bool = False) -> PreviewHandle:
    binary = _resolve_engine_binary()
    payload = _encode_envelope(command)

    proc = subprocess.Popen(
        [str(binary), "--sdk-ipc"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stderr_drain = _StderrDrain(proc.stderr)
    try:
        proc.stdin.write(payload)
        proc.stdin.close()
    except BrokenPipeError:
        pass

    try:
        while True:
            raw_line = proc.stdout.readline()
            if not raw_line:
                rc = proc.wait()
                stderr_drain.join(timeout=1.0)
                stderr_text = stderr_drain.text()
                raise FramexError(
                    "PREVIEW_EXIT",
                    f"framex preview server exited with code {rc} before becoming ready"
                    + (f": {stderr_text}" if stderr_text else ""),
                )
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = msg.get("event")
            if ev == "preview_ready":
                handle = PreviewHandle(msg, proc, stderr_drain)
                if open_browser:
                    try:
                        webbrowser.open(handle.url)
                    except Exception:
                        pass
                return handle
            if ev == "error":
                diags = [
                    Diagnostic(path=d["path"], code=d["code"], message=d["message"])
                    for d in msg.get("diagnostics", [])
                ]
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise FramexError(msg.get("code", "ENGINE_ERROR"), msg.get("message", "preview error"), diags)
    except Exception:
        try:
            proc.kill()
            proc.wait()
        except Exception:
            pass
        finally:
            stderr_drain.join(timeout=1.0)
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
        raise
