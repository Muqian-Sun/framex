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
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

        class _PlatformWheel(_bdist_wheel):
            def finalize_options(self) -> None:
                super().finalize_options()
                self.root_is_pure = False

            def get_tag(self) -> tuple[str, str, str]:
                _, _, plat = super().get_tag()
                return ("py3", "none", plat)

        cmdclass["bdist_wheel"] = _PlatformWheel
    except ImportError:
        pass

setup(cmdclass=cmdclass)
