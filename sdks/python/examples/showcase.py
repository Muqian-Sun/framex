from framex import Composition, Easing, anim, probe


def main() -> None:
    print("Host capabilities:", probe())

    comp = (
        Composition("PyShowcase", 1920, 1080, 30, 120, background="#090F1D")
        .frame_keys(lambda f: "outro-hold" if f >= 96 else None)
    )
    with comp.sequence(0, 120) as s:
        s.rect(
            cache_key="py-bg",
            x=80,
            y=80,
            width=1760,
            height=920,
            radius=32,
            fill={
                "linear": {
                    "x0": 0,
                    "y0": 0,
                    "x1": 1760,
                    "y1": 920,
                    "stops": [(0.0, "#0F172A"), (1.0, "#1E293B")],
                }
            },
            stroke={"color": "rgba(56,189,248,0.4)", "width": 2},
        )
        s.text(
            text="framex Python SDK · 原生 Rust 渲染引擎",
            x=160,
            y=anim.spring(from_=260, to=180, damping=16, stiffness=170),
            font_size=64,
            font_weight=700,
            color="#F8FAFC",
            max_width=1500,
        )
        s.rect(
            x=160,
            y=420,
            width=anim.interpolate([0, 95], [40, 1520], easing=Easing.expo_out),
            height=56,
            radius=16,
            fill="#34D399",
            shadow={"offset_y": 10, "blur": 24, "color": "rgba(52,211,153,0.35)"},
        )

    comp.validate()
    print("Grid QC:", comp.grid("out/py_grid.png", [0, 24, 48, 72, 96, 119], cols=3))
    print(
        "Render:",
        comp.render(
            [{"path": "out/py_showcase_4k.mp4", "codec": "h264", "bitrate": 18_000_000}],
            scale=2,
        ),
    )


if __name__ == "__main__":
    main()
