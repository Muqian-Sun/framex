import { anim, Composition, Easing, probe } from '../src/index.js';

async function main() {
  const host = await probe();
  console.log('Host capabilities:', host);

  const comp = new Composition({
    id: 'Showcase',
    width: 1920,
    height: 1080,
    fps: 30,
    totalFrames: 120,
    background: '#090F1D',
  })
    .frameKeys((f) => (f >= 96 ? 'outro-hold' : null))
    .sequence(0, 120, (s) => {
      s.rect({
        cacheKey: 'bg-panel',
        x: 80,
        y: 80,
        width: 1760,
        height: 920,
        radius: 32,
        fill: {
          linear: {
            x0: 0,
            y0: 0,
            x1: 1760,
            y1: 920,
            stops: [
              [0, '#0F172A'],
              [1, '#1E293B'],
            ],
          },
        },
        stroke: { color: 'rgba(56,189,248,0.4)', width: 2 },
      });

      s.text({
        text: 'framex · Cross-Platform GPU/CPU Rust Engine',
        x: 160,
        y: anim.spring({ from: 260, to: 180, config: { damping: 16, stiffness: 170 } }),
        fontSize: 64,
        fontWeight: 700,
        color: '#F8FAFC',
        maxWidth: 1500,
      });

      s.rect({
        x: 160,
        y: 420,
        width: anim.interpolate([0, 95], [40, 1520], { easing: Easing.expoOut }),
        height: 56,
        radius: 16,
        fill: '#38BDF8',
        shadow: { offsetY: 10, blur: 24, color: 'rgba(56,189,248,0.35)' },
      });
    });

  await comp.validate();
  console.log('Grid QC:', await comp.grid('out/showcase_grid.png', [0, 24, 48, 72, 96, 119], { cols: 3 }));
  console.log(
    'Render:',
    await comp.render({
      scale: 2,
      outputs: [{ path: 'out/showcase_4k.mp4', codec: 'h264', bitrate: 18_000_000 }],
    }),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
