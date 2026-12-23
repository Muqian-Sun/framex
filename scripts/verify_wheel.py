#!/usr/bin/env python3
"""Fail-closed verification for built self-contained framex Python wheels & npm tarballs.

Checks:
1. Wheel / tgz archive embeds the platform-matching `framex-runtime(.exe)` (> 1 MB)
   AND all 5 core FFmpeg 8 shared libraries (`avcodec`, `avformat`, `avutil`,
   `swresample`, `swscale`) in the same `bin/` directory.
2. Installing `.whl` into an isolated `--target` temp directory with stripped
   `LD_LIBRARY_PATH` / `DYLD_*` / `_FRAMEX_ENGINE_PATH` resolves the binary to that
   directory, completes `probe()`, renders a 4-frame H.264 MP4, and verifies via
   `inspect_media()`.
3. `--verify-tgz`: installing `.tgz` via `npm install` into an isolated temp directory
   resolves `@framex/sdk` & its bundled `bin/framex-runtime(.exe)`, completes `probe()`,
   renders a 4-frame H.264 MP4, and verifies via `inspectMedia()`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

MIN_BINARY_BYTES = 1_000_000
CORE_FFMPEG_PREFIXES = ("avcodec", "avformat", "avutil", "swresample", "swscale")
STRIP_ENV_KEYS = (
    "_FRAMEX_ENGINE_PATH",
    "FRAMEX_RUNTIME_PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
)


def _expected_exe() -> str:
    return "framex-runtime.exe" if sys.platform == "win32" else "framex-runtime"


def _clean_smoke_env() -> dict[str, str]:
    strip = {k.upper() for k in STRIP_ENV_KEYS}
    return {k: v for k, v in os.environ.items() if k.upper() not in strip}


def _assert_core_ffmpeg_libs(bin_names: list[str], source_label: str) -> None:
    missing: list[str] = []
    for prefix in CORE_FFMPEG_PREFIXES:
        if sys.platform == "darwin":
            ok = any(n.startswith(f"lib{prefix}.") and n.endswith(".dylib") for n in bin_names)
        elif sys.platform.startswith("linux"):
            ok = any(n.startswith(f"lib{prefix}.so") for n in bin_names)
        elif sys.platform == "win32":
            ok = any(n.lower().startswith(f"{prefix}-") and n.lower().endswith(".dll") for n in bin_names)
        else:
            ok = False
        if not ok:
            missing.append(prefix)
    if missing:
        raise SystemExit(
            f"Missing bundled core FFmpeg shared libraries {missing} in {source_label}; "
            f"found bin entries={sorted(bin_names)}"
        )


def _is_embedded_runtime_entry(name: str, exe: str) -> bool:
    return name == f"framex/bin/{exe}" or name.endswith(f".data/purelib/framex/bin/{exe}")


def _extract_wheel_bin_basename(name: str) -> str | None:
    for marker in ("framex/bin/", ".data/purelib/framex/bin/"):
        if name.startswith(marker):
            rest = name[len(marker) :]
        elif marker in name and marker.startswith(".data/"):
            rest = name.split(marker, 1)[1]
        else:
            continue
        if rest and "/" not in rest:
            return rest
    return None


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
        bin_names = [b for name in zf.namelist() if (b := _extract_wheel_bin_basename(name)) is not None]
        _assert_core_ffmpeg_libs(bin_names, whl.name)
        print(
            f"Verified wheel archive: {whl.name} -> {entry.filename} "
            f"({entry.file_size} bytes, {len(bin_names)} bin files)"
        )
    return whl


def verify_wheel_install_smoke(whl: Path) -> None:
    exe = _expected_exe()
    with tempfile.TemporaryDirectory(prefix="framex-wheel-smoke-") as tmp_str:
        target_dir = Path(tmp_str).resolve()
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target_dir), str(whl)],
            check=True,
        )

        env = _clean_smoke_env()
        out_mp4 = (target_dir / "wheel_smoke.mp4").resolve()
        smoke_code = "\n".join(
            [
                "import sys",
                "from importlib.metadata import version",
                "from pathlib import Path",
                "target = Path(sys.argv[1]).resolve()",
                "exe = sys.argv[2]",
                "out_mp4 = Path(sys.argv[3]).resolve()",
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
                "comp = framex.Composition('WheelSmoke', 64, 64, 10, 4, background='#000000')",
                "with comp.sequence(0, 4) as s:",
                "    s.rect(x=0, y=0, width=32, height=32, fill='#38BDF8')",
                "comp.render(",
                "    [{'path': str(out_mp4), 'codec': 'h264', 'encoder': 'software', 'preset': 'ultrafast'}],",
                "    backend='cpu',",
                ")",
                "assert out_mp4.is_file() and out_mp4.stat().st_size > 100, f'missing rendered mp4: {out_mp4}'",
                "media = framex.inspect_media(str(out_mp4))",
                "assert media['media_type'] == 'video', f'unexpected media: {media}'",
                "assert media['video']['width'] == 64 and media['video']['height'] == 64, f'bad dims: {media}'",
                "print('Verified isolated wheel smoke:', bin_path, pkg_ver, info.get('gpu_backend'))",
            ]
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", smoke_code, str(target_dir), exe, str(out_mp4)],
            cwd=str(target_dir),
            env=env,
            check=True,
        )


def verify_tgz_archive(artifacts_dir: Path) -> Path:
    tgzs = sorted(artifacts_dir.glob("*.tgz"))
    if len(tgzs) != 1:
        raise SystemExit(f"Expected exactly 1 tgz in {artifacts_dir}, found: {tgzs}")
    tgz = tgzs[0].resolve()
    exe = _expected_exe()

    with tarfile.open(tgz, "r:gz") as tf:
        members = tf.getmembers()
        bin_names: list[str] = []
        runtime_member: tarfile.TarInfo | None = None
        for m in members:
            norm = m.name.lstrip("./")
            if norm.startswith("package/bin/"):
                rel = norm[len("package/bin/") :]
                if rel and "/" not in rel and m.isfile():
                    bin_names.append(rel)
                    if rel == exe:
                        runtime_member = m
        if runtime_member is None:
            raise SystemExit(f"Expected package/bin/{exe} in {tgz.name}; found bin entries={sorted(bin_names)}")
        if runtime_member.size < MIN_BINARY_BYTES:
            raise SystemExit(
                f"Embedded runtime {runtime_member.name} in {tgz.name} is suspiciously small: "
                f"{runtime_member.size} bytes (< {MIN_BINARY_BYTES})"
            )
        _assert_core_ffmpeg_libs(bin_names, tgz.name)
        print(
            f"Verified tgz archive: {tgz.name} -> {runtime_member.name} "
            f"({runtime_member.size} bytes, {len(bin_names)} bin files)"
        )
    return tgz


def verify_tgz_install_smoke(tgz: Path) -> None:
    exe = _expected_exe()
    npm_bin = shutil.which("npm.cmd" if sys.platform == "win32" else "npm") or shutil.which("npm")
    node_bin = shutil.which("node.exe" if sys.platform == "win32" else "node") or shutil.which("node")
    if not npm_bin or not node_bin:
        raise SystemExit("npm and node must be available on PATH for --verify-tgz")

    with tempfile.TemporaryDirectory(prefix="framex-tgz-smoke-") as tmp_str:
        target_dir = Path(tmp_str).resolve()
        (target_dir / "package.json").write_text(
            json.dumps({"name": "framex-tgz-smoke", "private": True, "type": "module"}),
            encoding="utf-8",
        )
        subprocess.run(
            [npm_bin, "install", "--no-audit", "--no-fund", "--silent", str(tgz)],
            cwd=str(target_dir),
            check=True,
        )

        out_mp4 = (target_dir / "tgz_smoke.mp4").resolve()
        smoke_mjs = target_dir / "smoke.mjs"
        smoke_mjs.write_text(
            "\n".join(
                [
                    "import assert from 'node:assert/strict';",
                    "import fs from 'node:fs';",
                    "import path from 'node:path';",
                    "import { fileURLToPath } from 'node:url';",
                    "import { Composition, inspectMedia, probe } from '@framex/sdk';",
                    "const targetDir = path.resolve(process.argv[2]);",
                    "const exe = process.argv[3];",
                    "const outMp4 = path.resolve(process.argv[4]);",
                    "const resolvedEntry = path.resolve(fileURLToPath(import.meta.resolve('@framex/sdk')));",
                    "const rel = path.relative(targetDir, resolvedEntry);",
                    "assert.ok(rel && !rel.startsWith('..') && !path.isAbsolute(rel), `imported outside target: ${resolvedEntry}`);",
                    "const expectedBin = path.join(targetDir, 'node_modules', '@framex', 'sdk', 'bin', exe);",
                    "assert.ok(fs.existsSync(expectedBin), `missing bundled binary: ${expectedBin}`);",
                    "const info = await probe();",
                    "assert.ok(info.engine_version && info.engine_version.length > 0, 'empty engine_version');",
                    "const comp = new Composition({",
                    "  id: 'TgzSmoke', width: 64, height: 64, fps: 10, totalFrames: 4, background: '#000000',",
                    "}).sequence(0, 4, (s) => {",
                    "  s.rect({ x: 0, y: 0, width: 32, height: 32, fill: '#38BDF8' });",
                    "});",
                    "await comp.render({",
                    "  backend: 'cpu',",
                    "  outputs: [{ path: outMp4, codec: 'h264', encoder: { mode: 'software' }, preset: 'ultrafast' }],",
                    "});",
                    "assert.ok(fs.existsSync(outMp4) && fs.statSync(outMp4).size > 100, `missing rendered mp4: ${outMp4}`);",
                    "const media = await inspectMedia(outMp4);",
                    "assert.equal(media.media_type, 'video');",
                    "assert.equal(media.video?.width, 64);",
                    "assert.equal(media.video?.height, 64);",
                    "console.log('Verified isolated tgz smoke:', expectedBin, info.engine_version, info.gpu_backend);",
                ]
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [node_bin, str(smoke_mjs), str(target_dir), exe, str(out_mp4)],
            cwd=str(target_dir),
            env=_clean_smoke_env(),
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
    if len(argv) == 3 and argv[1] == "--verify-tgz":
        tgz = verify_tgz_archive(Path(argv[2]))
        verify_tgz_install_smoke(tgz)
        return 0
    if len(argv) != 2:
        raise SystemExit(
            f"Usage: {argv[0]} <release-artifacts-dir> | --verify-tgz <release-artifacts-dir> | --verify-artifacts-dir <release-artifacts-dir>"
        )
    artifacts_dir = Path(argv[1])
    whl = verify_wheel_archive(artifacts_dir)
    verify_wheel_install_smoke(whl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
