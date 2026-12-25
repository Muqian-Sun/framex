#!/usr/bin/env python3
"""Bundle framex-runtime alongside its FFmpeg 8 shared libraries for self-contained SDK packages.

Supports:
- macOS: recursive non-system dylib resolution + @loader_path rewrite + ad-hoc codesign + otool audit
- Linux: FFmpeg shared library SONAME bundling + patchelf '$ORIGIN' + readelf/ldd audit
- Windows: FFmpeg DLL staging alongside framex-runtime.exe + core DLL audit
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
from collections import deque
from pathlib import Path

SYSTEM_MAC_PREFIXES = ("/System/", "/usr/lib/")
CORE_FFMPEG_PREFIXES = ("avcodec", "avformat", "avutil", "swresample", "swscale")


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> str:
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}")
    return res.stdout


def _make_writable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IWUSR)


def _clean_dest_dir(dest: Path) -> None:
    if not dest.exists():
        return
    for item in dest.iterdir():
        if not (item.is_file() or item.is_symlink()):
            continue
        name = item.name
        lower = name.lower()
        if (
            name in ("framex-runtime", "framex-runtime.exe")
            or lower.endswith(".dylib")
            or lower.endswith(".dll")
            or lower.endswith(".so")
            or ".so." in lower
        ):
            item.unlink()


def _parse_otool_deps(macho_path: Path) -> list[str]:
    id_lines = [ln.strip() for ln in _run(["otool", "-D", str(macho_path)]).splitlines() if ln.strip()]
    self_id = id_lines[1] if len(id_lines) >= 2 else None
    out = _run(["otool", "-L", str(macho_path)])
    lines = out.splitlines()[1:]  # skip "<path>:"
    if self_id is not None and lines and lines[0].strip().split(" (")[0] == self_id:
        lines = lines[1:]
    deps: list[str] = []
    for line in lines:
        dep = line.strip().split(" (")[0]
        if dep:
            deps.append(dep)
    return deps


def _read_mac_rpaths(macho_path: Path) -> list[str]:
    out = _run(["otool", "-l", str(macho_path)])
    rpaths: list[str] = []
    in_rpath = False
    for line in out.splitlines():
        stripped = line.strip()
        if stripped == "cmd LC_RPATH":
            in_rpath = True
        elif in_rpath and stripped.startswith("cmd "):
            in_rpath = False
        elif in_rpath:
            m = re.match(r"^path\s+(.+?)\s+\(offset\s+\d+\)$", stripped)
            if m:
                rpaths.append(m.group(1))
                in_rpath = False
    return rpaths


def _resolve_mac_dep(dep: str, referrer_dir: Path, ffmpeg_lib_dir: Path | None) -> Path | None:
    if dep.startswith(SYSTEM_MAC_PREFIXES):
        return None
    if dep.startswith("@loader_path/"):
        cand = (referrer_dir / dep[len("@loader_path/") :]).resolve()
        if cand.is_file():
            return cand
        raise RuntimeError(f"Missing @loader_path dependency {dep!r} referenced from {referrer_dir}")
    if dep.startswith("@rpath/"):
        rel = dep[len("@rpath/") :]
        candidates = []
        if ffmpeg_lib_dir is not None:
            candidates.append((ffmpeg_lib_dir / rel).resolve())
        candidates.append((referrer_dir / rel).resolve())
        for c in candidates:
            if c.is_file():
                return c
        raise RuntimeError(f"Could not resolve @rpath dependency {dep!r} referenced from {referrer_dir}")
    if dep.startswith("@executable_path/"):
        rel = dep[len("@executable_path/") :]
        if ffmpeg_lib_dir is not None and (ffmpeg_lib_dir / rel).is_file():
            return (ffmpeg_lib_dir / rel).resolve()
        raise RuntimeError(f"Could not resolve @executable_path dependency {dep!r}")
    p = Path(dep)
    if not p.is_file() and ffmpeg_lib_dir is not None:
        alt = ffmpeg_lib_dir / p.name
        if alt.is_file():
            p = alt
    if not p.is_file():
        raise RuntimeError(f"Missing non-system macOS dylib dependency: {dep}")
    return p.resolve()


def _bundle_macos(binary: Path, dest_dirs: list[Path], ffmpeg_lib_dir: Path | None) -> None:
    resolved_binary = binary.resolve()
    # Map resolved real dylib path -> (target basename, list of original reference strings seen)
    deps_by_real: dict[Path, str] = {}
    seen_files: set[Path] = set()
    queue: deque[Path] = deque([resolved_binary])

    while queue:
        cur = queue.popleft()
        if cur in seen_files:
            continue
        seen_files.add(cur)
        for ref in _parse_otool_deps(cur):
            target = _resolve_mac_dep(ref, cur.parent, ffmpeg_lib_dir)
            if target is None:
                continue
            bname = target.name
            for existing_path, existing_name in deps_by_real.items():
                if existing_name == bname and existing_path != target:
                    raise RuntimeError(f"macOS dylib basename collision for {bname}: {existing_path} vs {target}")
            if target not in deps_by_real:
                deps_by_real[target] = bname
                queue.append(target)

    for dest in dest_dirs:
        dest.mkdir(parents=True, exist_ok=True)
        _clean_dest_dir(dest)
        staged_bin = dest / "framex-runtime"
        shutil.copy2(resolved_binary, staged_bin)
        _make_writable(staged_bin)
        staged_bin.chmod(staged_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        staged_dylibs: list[Path] = []
        for real_path, bname in sorted(deps_by_real.items(), key=lambda kv: kv[1]):
            dst_lib = dest / bname
            shutil.copy2(real_path, dst_lib)
            _make_writable(dst_lib)
            dst_lib.chmod(dst_lib.stat().st_mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            staged_dylibs.append(dst_lib)

        # Rewrite install_name_tool references on the main binary
        bin_args: list[str] = []
        for ref in _parse_otool_deps(staged_bin):
            if ref.startswith(SYSTEM_MAC_PREFIXES):
                continue
            target = _resolve_mac_dep(ref, resolved_binary.parent, ffmpeg_lib_dir)
            if target is not None:
                new_ref = f"@loader_path/{deps_by_real[target]}"
                if ref != new_ref:
                    bin_args.extend(["-change", ref, new_ref])
        if bin_args:
            _run(["install_name_tool", *bin_args, str(staged_bin)])

        # Rewrite LC_ID_DYLIB and inter-dylib references on every bundled dylib
        real_by_bname = {bname: real_p for real_p, bname in deps_by_real.items()}
        for dst_lib in staged_dylibs:
            orig_dir = real_by_bname[dst_lib.name].parent
            args: list[str] = ["-id", f"@loader_path/{dst_lib.name}"]
            for ref in _parse_otool_deps(dst_lib):
                if ref.startswith(SYSTEM_MAC_PREFIXES):
                    continue
                target = _resolve_mac_dep(ref, orig_dir, ffmpeg_lib_dir)
                if target is not None:
                    new_ref = f"@loader_path/{deps_by_real[target]}"
                    if ref != new_ref:
                        args.extend(["-change", ref, new_ref])
            _run(["install_name_tool", *args, str(dst_lib)])

        # Delete any leaked non-@loader_path LC_RPATH entries before code signing
        for target_macho in [*staged_dylibs, staged_bin]:
            for rp in _read_mac_rpaths(target_macho):
                if rp != "@loader_path":
                    _run(["install_name_tool", "-delete_rpath", rp, str(target_macho)])

        # Sign dylibs first, then the main executable, and verify strict Mach-O load commands
        for target_macho in [*staged_dylibs, staged_bin]:
            _run(["codesign", "--force", "--sign", "-", str(target_macho)])

        for target_macho in [*staged_dylibs, staged_bin]:
            for ref in _parse_otool_deps(target_macho):
                if ref.startswith(SYSTEM_MAC_PREFIXES):
                    continue
                if not ref.startswith("@loader_path/"):
                    raise RuntimeError(
                        f"Fail-closed Mach-O audit failed on {target_macho}: non-self-contained ref {ref!r}"
                    )
                dep_file = dest / ref[len("@loader_path/") :]
                if not dep_file.is_file():
                    raise RuntimeError(f"Missing bundled dylib {dep_file} referenced by {target_macho}")
            bad_rpaths = [rp for rp in _read_mac_rpaths(target_macho) if rp != "@loader_path"]
            if bad_rpaths:
                raise RuntimeError(
                    f"Fail-closed Mach-O audit failed on {target_macho}: leaked LC_RPATH {bad_rpaths}"
                )
            _run(["codesign", "--verify", "--strict", str(target_macho)])

        for prefix in CORE_FFMPEG_PREFIXES:
            if not any(d.name.startswith(f"lib{prefix}.") for d in staged_dylibs):
                raise RuntimeError(f"Missing core FFmpeg dylib lib{prefix} in {dest}")
        print(f"[macOS] Staged framex-runtime + {len(staged_dylibs)} bundled dylibs into {dest}")


def _read_linux_needed(elf_path: Path) -> list[str]:
    out = _run(["readelf", "-d", str(elf_path)])
    needed: list[str] = []
    for line in out.splitlines():
        if "(NEEDED)" in line:
            m = re.search(r"Shared library:\s+\[([^\]]+)\]", line)
            if m:
                needed.append(m.group(1))
    return needed


def _read_linux_rpath(elf_path: Path) -> str | None:
    out = _run(["readelf", "-d", str(elf_path)])
    for line in out.splitlines():
        if "(RUNPATH)" in line or "(RPATH)" in line:
            m = re.search(r"Library (?:runpath|rpath):\s+\[([^\]]+)\]", line)
            if m:
                return m.group(1)
    return None


def _check_linux_max_glibc(elf_path: Path, max_ver: tuple[int, int] = (2, 35)) -> None:
    out = _run(["readelf", "--version-info", str(elf_path)])
    too_new: list[tuple[int, int]] = []
    for m in re.finditer(r"GLIBC_(\d+)\.(\d+)", out):
        ver = (int(m.group(1)), int(m.group(2)))
        if ver > max_ver and ver not in too_new:
            too_new.append(ver)
    if too_new:
        fmt_bad = ", ".join(f"{a}.{b}" for a, b in sorted(too_new))
        raise RuntimeError(
            f"ELF {elf_path} requires GLIBC symbol versions [{fmt_bad}] exceeding "
            f"manylinux_{max_ver[0]}_{max_ver[1]} ({max_ver[0]}.{max_ver[1]})"
        )


def _bundle_linux(binary: Path, dest_dirs: list[Path], ffmpeg_lib_dir: Path | None) -> None:
    if ffmpeg_lib_dir is None or not ffmpeg_lib_dir.is_dir():
        raise RuntimeError(f"Linux bundling requires valid --ffmpeg-lib-dir, got: {ffmpeg_lib_dir}")
    ff_dir = ffmpeg_lib_dir.resolve()
    resolved_binary = binary.resolve()

    # Discover all NEEDED shared libraries that reside inside ffmpeg_lib_dir
    bundled_by_soname: dict[str, Path] = {}
    queue: deque[Path] = deque([resolved_binary])
    seen: set[Path] = set()

    while queue:
        cur = queue.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        for soname in _read_linux_needed(cur):
            cand = ff_dir / soname
            if cand.exists():
                real = cand.resolve()
                if soname not in bundled_by_soname:
                    bundled_by_soname[soname] = real
                    queue.append(real)

    for prefix in CORE_FFMPEG_PREFIXES:
        if not any(s.startswith(f"lib{prefix}.so") for s in bundled_by_soname):
            raise RuntimeError(
                f"Did not find core FFmpeg library lib{prefix}.so* in {ff_dir}; found={sorted(bundled_by_soname)}"
            )

    for dest in dest_dirs:
        dest.mkdir(parents=True, exist_ok=True)
        _clean_dest_dir(dest)
        staged_bin = dest / "framex-runtime"
        shutil.copy2(resolved_binary, staged_bin)
        _make_writable(staged_bin)
        staged_bin.chmod(staged_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        staged_sos: list[Path] = []
        for soname, real_path in sorted(bundled_by_soname.items()):
            dst_so = dest / soname
            shutil.copy2(real_path, dst_so)
            _make_writable(dst_so)
            staged_sos.append(dst_so)

        for elf in [staged_bin, *staged_sos]:
            _run(["patchelf", "--set-rpath", "$ORIGIN", str(elf)])
            rp = _read_linux_rpath(elf)
            if rp != "$ORIGIN":
                raise RuntimeError(f"Expected $ORIGIN RUNPATH on {elf}, got {rp!r}")
            if ff_dir.as_posix() in (rp or ""):
                raise RuntimeError(f"Leaked FFmpeg build path in {elf} rpath: {rp}")
            _check_linux_max_glibc(elf, max_ver=(2, 35))

        # Verify ldd resolution with clean LD_LIBRARY_PATH (cannot find FFmpeg from outside $ORIGIN)
        clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        ldd_out = _run(["ldd", str(staged_bin)], env=clean_env)
        resolved_ldd: dict[str, Path] = {}
        for line in ldd_out.splitlines():
            if "not found" in line:
                raise RuntimeError(f"Unresolved shared library in {staged_bin}:\n{ldd_out}")
            if ff_dir.as_posix() in line:
                raise RuntimeError(f"Binary {staged_bin} still resolved into {ff_dir}:\n{ldd_out}")
            m = re.match(r"^\s*(\S+)\s+=>\s+(\S+)\s+\(", line)
            if m:
                resolved_ldd[m.group(1)] = Path(m.group(2)).resolve()
        for soname in bundled_by_soname:
            expected = (dest / soname).resolve()
            actual = resolved_ldd.get(soname)
            if actual != expected:
                raise RuntimeError(
                    f"Linux ldd resolution mismatch for {soname} in {staged_bin}: "
                    f"expected {expected}, got {actual}\n{ldd_out}"
                )
        print(f"[Linux] Staged framex-runtime + {len(staged_sos)} FFmpeg .so files ($ORIGIN) into {dest}")


def _bundle_windows(binary: Path, dest_dirs: list[Path], ffmpeg_lib_dir: Path | None) -> None:
    if ffmpeg_lib_dir is None or not ffmpeg_lib_dir.is_dir():
        raise RuntimeError(f"Windows bundling requires valid --ffmpeg-lib-dir (FFmpeg bin/), got: {ffmpeg_lib_dir}")
    dll_dir = ffmpeg_lib_dir.resolve()
    dlls = sorted(p for p in dll_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dll")
    for prefix in CORE_FFMPEG_PREFIXES:
        if not any(p.name.lower().startswith(f"{prefix}-") for p in dlls):
            raise RuntimeError(f"Missing core FFmpeg DLL {prefix}-*.dll in {dll_dir}")

    resolved_binary = binary.resolve()
    for dest in dest_dirs:
        dest.mkdir(parents=True, exist_ok=True)
        _clean_dest_dir(dest)
        shutil.copy2(resolved_binary, dest / "framex-runtime.exe")
        for dll in dlls:
            shutil.copy2(dll, dest / dll.name)
        print(f"[Windows] Staged framex-runtime.exe + {len(dlls)} FFmpeg DLLs into {dest}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Bundle framex-runtime with FFmpeg 8 shared libraries.")
    parser.add_argument("--binary", required=True, help="Path to compiled framex-runtime(.exe)")
    parser.add_argument("--dest", nargs="+", required=True, help="One or more destination bin directories")
    parser.add_argument("--ffmpeg-lib-dir", default=None, help="Directory holding FFmpeg shared libs/DLLs")
    args = parser.parse_args(argv)

    binary = Path(args.binary)
    if not binary.is_file():
        raise SystemExit(f"Engine binary not found: {binary}")
    dest_dirs = [Path(d) for d in args.dest]
    ffmpeg_dir = Path(args.ffmpeg_lib_dir) if args.ffmpeg_lib_dir else None

    if sys.platform == "darwin":
        _bundle_macos(binary, dest_dirs, ffmpeg_dir)
    elif sys.platform.startswith("linux"):
        _bundle_linux(binary, dest_dirs, ffmpeg_dir)
    elif sys.platform == "win32":
        _bundle_windows(binary, dest_dirs, ffmpeg_dir)
    else:
        raise SystemExit(f"Unsupported platform: {sys.platform}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
