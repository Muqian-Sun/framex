"""Cross-platform CI probe & 4K CPU render smoke benchmark via official Python framex SDK."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from framex import Composition, Easing, anim, probe


def main() -> None:
    host = probe()
    print("CI_PROBE:", json.dumps(host), flush=True)

    comp = Composition("CI4K", 1920, 1080, 30, 90, background="#090F1D")
    with comp.sequence(0, 90) as s:
        s.rect(
            cache_key="bg",
            x=80,
            y=80,
            width=1760,
            height=920,
            radius=32,
            fill="#0F172A",
            stroke={"color": "rgba(56,189,248,0.35)", "width": 2},
        )
        s.rect(
            x=anim.interpolate([0, 89], [140, 1180], easing=Easing.expo_out),
            y=anim.spring(from_=420, to=220),
            width=520,
            height=300,
            radius=24,
            fill="#38BDF8",
            shadow={"offset_y": 12, "blur": 24, "color": "rgba(56,189,248,0.35)"},
        )
        s.text(
            text="framex CI 4K Benchmark",
            x=160,
            y=160,
            font_size=56,
            font_weight=700,
            color="#F8FAFC",
            max_width=1400,
        )

    with tempfile.TemporaryDirectory(prefix="framex-ci-4k-") as td:
        out = Path(td) / "ci_4k.mp4"
        res = comp.render(
            [
                {
                    "path": out,
                    "codec": "h264",
                    "encoder": "software",
                    "preset": "fast",
                    "bitrate": 18_000_000,
                }
            ],
            scale=2,
            backend="cpu",
        )
        out_bytes = res["outputs"][0]["bytes"]
        assert out_bytes > 50_000, f"unexpectedly small output: {out_bytes}"
        print(
            f"CI_4K_CPU: {res['elapsed_sec']}s | {res['fps']} fps | "
            f"backend={res['backend']} chunks={res['chunks']} workers={res['workers']} | "
            f"bytes={out_bytes}",
            flush=True,
        )


if __name__ == "__main__":
    main()
