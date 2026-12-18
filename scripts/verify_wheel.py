#!/usr/bin/env python3
"""Fail-closed verification for built self-contained framex Python wheels.

Checks:
1. Exactly one `.whl` exists in the target artifacts directory.
2. The wheel archive embeds the platform-matching `framex-runtime` binary
   either directly under `framex/bin/` or under `<dist>.data/purelib/framex/bin/`
   (setuptools layout when `--plat-name` marks `Root-Is-Purelib: false`),
   and its uncompressed size exceeds 1 MB.
3. `pip install --target <tmp>` unpacks the wheel cleanly into an isolated
   directory, and `python -I -S` resolves `_resolve_engine_binary()` strictly
   to that unpacked binary and completes `framex.probe()` with matching version.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MIN_BINARY_BYTES = 1_000_000


def _expected_exe() -> str:
    return "framex-runtime.exe" if sys.platform == "win32" else "framex-runtime"


def _is_embedded_runtime_entry(name: str, exe: str) -> bool:
    return name == f"framex/bin/{exe}" or name.endswith(f".data/purelib/framex/bin/{exe}")


def verify_wheel_archive(artifacts_dir: Path) -> Path:
    whls = sorted(artifacts_dir.glob("*.whl"))
    if len(whls) != 1:
        raise SystemExit(f"Expected exactly 1 wheel in {artifacts_dir}, found: {whls}")
    whl = whls[0].resolve()
    exe = _expected_exe()

    with zipfile.ZipFile(whl) as zf:
        entries = [i for i in zf.infolist() if _is_embedded_runtime_entry(i.filename, exe)]
        if len(entries) != 1:
            raise SystemExit(
                f"Expected exactly 1 embedded {exe} in {whl.name}, found {len(entries)}; "
                f"entries={zf.namelist()}"
            )
        entry = entries[0]
        if entry.file_size < MIN_BINARY_BYTES:
            raise SystemExit(
                f"Embedded runtime {entry.filename} in {whl.name} is suspiciously small: "
                f"{entry.file_size} bytes (< {MIN_BINARY_BYTES})"
            )
        print(f"Verified wheel archive: {whl.name} -> {entry.filename} ({entry.file_size} bytes)")
    return whl


def verify_wheel_install_smoke(whl: Path) -> None:
    exe = _expected_exe()
    with tempfile.TemporaryDirectory(prefix="framex-wheel-smoke-") as tmp_str:
        target_dir = Path(tmp_str).resolve()
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target_dir), str(whl)],
            check=True,
        )

        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() not in ("_FRAMEX_ENGINE_PATH", "FRAMEX_RUNTIME_PATH", "PYTHONPATH")
        }
        smoke_code = "\n".join(
            [
                "import sys",
                "from importlib.metadata import version",
                "from pathlib import Path",
                "target = Path(sys.argv[1]).resolve()",
                "exe = sys.argv[2]",
                "sys.path.insert(0, str(target))",
                "import framex",
                "import framex._runtime as rt",
                "pkg_file = Path(framex.__file__).resolve()",
                "assert pkg_file.is_relative_to(target), f'imported outside target: {pkg_file}'",
                "bin_path = rt._resolve_engine_binary()",
                "expected = (target / 'framex' / 'bin' / exe).resolve()",
                "assert bin_path == expected, f'resolved {bin_path} != {expected}'",
                "info = framex.probe()",
                "pkg_ver = version('framex')",
                "assert info['engine_version'] == pkg_ver, f'version mismatch: {info} vs {pkg_ver}'",
                "print('Verified isolated wheel smoke:', bin_path, pkg_ver, info.get('gpu_backend'))",
            ]
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", smoke_code, str(target_dir), exe],
            cwd=str(target_dir),
            env=env,
            check=True,
        )


def verify_artifacts_dir(artifacts_dir: Path) -> None:
    if not artifacts_dir.is_dir():
        raise SystemExit(f"Artifacts directory does not exist: {artifacts_dir}")
    entries = sorted(artifacts_dir.iterdir(), key=lambda p: p.name)
    non_files = [p.name for p in entries if not p.is_file()]
    if non_files:
        raise SystemExit(f"Unexpected non-file entries in {artifacts_dir}: {non_files}")
    suffixes = sorted(p.suffix for p in entries)
    if suffixes != [".tgz", ".whl"]:
        raise SystemExit(
            f"Expected exactly 1 .tgz and 1 .whl (zero standalone binary leak) in {artifacts_dir}, "
            f"found: {[p.name for p in entries]}"
        )
    for p in entries:
        size = p.stat().st_size
        if size < MIN_BINARY_BYTES:
            raise SystemExit(f"Artifact {p.name} is suspiciously small: {size} bytes (< {MIN_BINARY_BYTES})")
        print(f"  {p.name} ({size / (1024 * 1024):.2f} MiB, {size} bytes)")


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "--verify-artifacts-dir":
        verify_artifacts_dir(Path(argv[2]))
        return 0
    if len(argv) != 2:
        raise SystemExit(
            f"Usage: {argv[0]} <release-artifacts-dir> | --verify-artifacts-dir <release-artifacts-dir>"
        )
    artifacts_dir = Path(argv[1])
    whl = verify_wheel_archive(artifacts_dir)
    verify_wheel_install_smoke(whl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
