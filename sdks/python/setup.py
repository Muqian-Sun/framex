from __future__ import annotations

from pathlib import Path
from setuptools import setup

BIN_DIR = Path(__file__).resolve().parent / "src" / "framex" / "bin"
HAS_BUNDLED_ENGINE = any(
    (BIN_DIR / name).is_file() for name in ("framex-runtime", "framex-runtime.exe")
)

cmdclass: dict[str, type] = {}

if HAS_BUNDLED_ENGINE:
    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        try:
            from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "Bundled framex-runtime binary detected in src/framex/bin, but neither "
                "setuptools.command.bdist_wheel nor wheel.bdist_wheel is available to emit a "
                "platform wheel tag."
            ) from exc

    class _PlatformWheel(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = _PlatformWheel

setup(cmdclass=cmdclass)
