/**
 * Production-ready scene templates for high-craft videos with zero boilerplate:
 *   - explainerSlide: Title + subtitle + animated bullet cards
 *   - codeWalkthrough: Syntax-highlighted window card with line focus & reveal
 *   - metricsDashboard: KPI summary strip + animated data chart
 *   - verticalKaraoke: 9:16 short-form captioned video (+ optional audio visualizer)
 *   - lowerThirdOverlay: Transparent lower-third broadcast nameplate
 */

import {
  Composition,
  Easing,
  analyzeAudio,
  anim,
  highlightCode,
  parseCaptions,
} from './composition.js';
import type { FramexSession } from './runtime.js';
import type { ChartDatum, ChartSeries, ChartType, CaptionStyleMode } from './presets.js';
import type { CaptionCue, ColorInput, ParsedCaptions } from './types.js';

export type TemplateName =
  | 'explainer_slide'
  | 'code_walkthrough'
  | 'metrics_dashboard'
  | 'vertical_karaoke'
  | 'lower_third_overlay';

export interface TemplateSummary {
  name: TemplateName;
  description: string;
  default_width: number;
  default_height: number;
  default_fps: number;
  default_duration_frames: number;
  async: boolean;
}

export interface TemplateBaseInput {
  id?: string;
  width?: number;
  height?: number;
  fps?: number;
  durationFrames?: number;
  session?: FramexSession;
  fontFamily?: string;
}

export interface ExplainerSlideInput extends TemplateBaseInput {
  title: string;
  subtitle?: string;
  kicker?: string;
  bullets?: string[];
  footer?: string;
  background?: ColorInput;
  cardColor?: ColorInput;
  accentColor?: ColorInput;
  textColor?: ColorInput;
  mutedColor?: ColorInput;
}

export interface CodeWalkthroughInput extends TemplateBaseInput {
  code: string;
  language?: string;
  theme?: string;
  title?: string;
  subtitle?: string;
  highlightLines?: number[];
  revealMode?: 'none' | 'lines' | 'typewriter';
  background?: ColorInput;
  accentColor?: ColorInput;
  textColor?: ColorInput;
  mutedColor?: ColorInput;
  codeFontFamily?: string;
  codeFontSize?: number;
}

export interface DashboardKpiInput {
  label: string;
  value: string;
  delta?: string;
  deltaColor?: ColorInput;
}

export interface MetricsDashboardInput extends TemplateBaseInput {
  title: string;
  subtitle?: string;
  kpis: DashboardKpiInput[];
  chart: {
    type?: ChartType;
    title?: string;
    data?: ChartDatum[];
    labels?: string[];
    series?: ChartSeries[];
    palette?: ColorInput[];
    showValues?: boolean;
    showGrid?: boolean;
  };
  background?: ColorInput;
  cardColor?: ColorInput;
  accentColor?: ColorInput;
  textColor?: ColorInput;
  mutedColor?: ColorInput;
}

export interface VerticalKaraokeInput extends TemplateBaseInput {
  title?: string;
  cues?: ParsedCaptions | CaptionCue[];
  captionsText?: string;
  captionsPath?: string;
  captionsFormat?: 'auto' | 'srt' | 'vtt' | 'whisper';
  mode?: CaptionStyleMode;
  audioPath?: string;
  includeVisualizer?: boolean;
  background?: ColorInput;
  accentColor?: ColorInput;
  textColor?: ColorInput;
  spokenColor?: ColorInput;
  fontSize?: number;
}

export interface LowerThirdInput extends TemplateBaseInput {
  name: string;
  role?: string;
  badge?: string;
  background?: ColorInput | null;
  panelColor?: ColorInput;
  accentColor?: ColorInput;
  textColor?: ColorInput;
  mutedColor?: ColorInput;
  marginLeft?: number;
  marginBottom?: number;
}

export interface TemplateInputMap {
  explainer_slide: ExplainerSlideInput;
  code_walkthrough: CodeWalkthroughInput;
  metrics_dashboard: MetricsDashboardInput;
  vertical_karaoke: VerticalKaraokeInput;
  lower_third_overlay: LowerThirdInput;
}

export function listTemplates(): TemplateSummary[] {
  return [
    {
      name: 'explainer_slide',
      description: 'Clean dark editorial slide with kicker, bold headline, subtitle, and staggered bullet cards.',
      default_width: 1920,
      default_height: 1080,
      default_fps: 30,
      default_duration_frames: 150,
      async: false,
    },
    {
      name: 'code_walkthrough',
      description: 'Syntax-highlighted window card with line focus, typing/line reveal animation, and slide header.',
      default_width: 1920,
      default_height: 1080,
      default_fps: 30,
      default_duration_frames: 180,
      async: true,
    },
    {
      name: 'metrics_dashboard',
      description: 'Executive KPI strip above an animated bar/line/area/donut chart powered by Heckbert ticks.',
      default_width: 1920,
      default_height: 1080,
      default_fps: 30,
      default_duration_frames: 150,
      async: false,
    },
    {
      name: 'vertical_karaoke',
      description: '9:16 short-form video with word-level karaoke captions and optional audio-reactive spectrum.',
      default_width: 1080,
      default_height: 1920,
      default_fps: 30,
      default_duration_frames: 150,
      async: true,
    },
    {
      name: 'lower_third_overlay',
      description: 'Broadcast-ready transparent lower-third nameplate overlay with spring enter and slide exit.',
      default_width: 1920,
      default_height: 1080,
      default_fps: 30,
      default_duration_frames: 120,
      async: false,
    },
  ];
}

export function explainerSlide(input: ExplainerSlideInput): Composition {
  const width = input.width ?? 1920;
  const height = input.height ?? 1080;
  const fps = input.fps ?? 30;
  const durationFrames = input.durationFrames ?? 150;
  const bg = input.background ?? '#0B1020';
  const card = input.cardColor ?? '#111827';
  const accent = input.accentColor ?? '#38BDF8';
  const text = input.textColor ?? '#F8FAFC';
  const muted = input.mutedColor ?? '#94A3B8';
  const font = input.fontFamily ?? 'sans-serif';
  const bullets = input.bullets ?? [];

  const comp = new Composition({
    id: input.id ?? 'ExplainerSlide',
    width,
    height,
    fps,
    totalFrames: durationFrames,
    background: bg,
    session: input.session,
  });

  const padX = Math.round(width * 0.06);
  const contentWidth = width - padX * 2;
  const enterFrames = Math.min(20, Math.max(8, Math.floor(durationFrames * 0.2)));

  comp.sequence(0, durationFrames, (s) => {
    s.rect({
      x: 0,
      y: 0,
      width,
      height,
      fill: {
        linear: {
          x0: 0,
          y0: 0,
          x1: width,
          y1: height,
          stops: [
            [0, bg],
            [1, '#0F172A'],
          ],
        },
      },
    });

    s.flex(
      {
        x: 0,
        y: 0,
        width,
        height,
        padding: [64, padX, 72, padX],
        gap: 24,
        direction: 'column',
        justifyContent: 'space_between',
      },
      (root) => {
        root.flex({ width: contentWidth, direction: 'column', gap: 18 }, (header) => {
          if (input.kicker) {
            header.flex({ direction: 'row', alignItems: 'center', gap: 12 }, (kRow) => {
              kRow.rect({ width: 32, height: 4, radius: 2, fill: accent });
              kRow.text({
                text: input.kicker,
                fontFamily: font,
                fontSize: Math.max(18, Math.round(height * 0.02)),
                fontWeight: 700,
                color: accent,
                opacity: anim.interpolate([0, 10], [0, 1], { easing: Easing.cubicOut }),
              });
            });
          }

          header.text({
            text: input.title,
            maxWidth: contentWidth,
            fontFamily: font,
            fontSize: Math.max(36, Math.round(height * 0.058)),
            fontWeight: 700,
            color: text,
            opacity: anim.interpolate([0, enterFrames], [0, 1], { easing: Easing.cubicOut }),
            y: anim.interpolate([0, enterFrames], [20, 0], { easing: Easing.cubicOut }),
          });

          if (input.subtitle) {
            header.text({
              text: input.subtitle,
              maxWidth: contentWidth,
              fontFamily: font,
              fontSize: Math.max(20, Math.round(height * 0.026)),
              color: muted,
              opacity: anim.interpolate([4, Math.min(durationFrames - 1, enterFrames + 6)], [0, 1], {
                easing: Easing.cubicOut,
              }),
            });
          }
        });

        if (bullets.length > 0) {
          root.flex({ width: contentWidth, direction: 'column', gap: 16 }, (list) => {
            bullets.forEach((line, idx) => {
              const delay = Math.min(Math.max(0, durationFrames - 16), 8 + idx * 6);
              const end = Math.min(durationFrames - 1, delay + 14);
              list.flex(
                {
                  width: contentWidth,
                  padding: [20, 26],
                  gap: 18,
                  direction: 'row',
                  alignItems: 'center',
                  radius: 16,
                  fill: card,
                  stroke: { color: 'rgba(148, 163, 184, 0.22)', width: 1.5 },
                  opacity: anim.interpolate([delay, end], [0, 1], { easing: Easing.cubicOut }),
                  y: anim.interpolate([delay, end], [18, 0], { easing: Easing.cubicOut }),
                },
                (row) => {
                  row.rect({ width: 10, height: 28, radius: 5, fill: accent });
                  row.text({
                    text: line,
                    maxWidth: contentWidth - 96,
                    fontFamily: font,
                    fontSize: Math.max(20, Math.round(height * 0.026)),
                    color: text,
                  });
                },
              );
            });
          });
        }

        if (input.footer) {
          root.text({
            text: input.footer,
            maxWidth: contentWidth,
            fontFamily: font,
            fontSize: Math.max(16, Math.round(height * 0.018)),
            color: muted,
          });
        }
      },
    );

    s.rect({
      x: 0,
      y: height - 6,
      width: anim.interpolate([0, Math.max(1, durationFrames - 1)], [0, width]),
      height: 6,
      fill: accent,
    });
  });

  return comp;
}

export async function codeWalkthrough(input: CodeWalkthroughInput): Promise<Composition> {
  const width = input.width ?? 1920;
  const height = input.height ?? 1080;
  const fps = input.fps ?? 30;
  const durationFrames = input.durationFrames ?? 180;
  const bg = input.background ?? '#090D16';
  const accent = input.accentColor ?? '#A855F7';
  const text = input.textColor ?? '#F8FAFC';
  const muted = input.mutedColor ?? '#94A3B8';
  const font = input.fontFamily ?? 'sans-serif';

  const highlighted = await highlightCode(input.code, {
    language: input.language ?? 'ts',
    theme: input.theme ?? 'OneHalfDark',
    session: input.session,
  });

  const comp = new Composition({
    id: input.id ?? 'CodeWalkthrough',
    width,
    height,
    fps,
    totalFrames: durationFrames,
    background: bg,
    session: input.session,
  });

  const padX = Math.round(width * 0.055);
  const topHeader = input.title || input.subtitle ? 156 : 72;
  const codeWidth = width - padX * 2;
  const codeHeight = Math.max(240, height - topHeader - 64);

  comp.sequence(0, durationFrames, (s) => {
    if (input.title) {
      s.text({
        x: padX,
        y: 44,
        text: input.title,
        maxWidth: codeWidth,
        fontFamily: font,
        fontSize: Math.max(30, Math.round(height * 0.044)),
        fontWeight: 700,
        color: text,
        opacity: anim.interpolate([0, 14], [0, 1], { easing: Easing.cubicOut }),
      });
    }
    if (input.subtitle) {
      s.text({
        x: padX,
        y: 102,
        text: input.subtitle,
        maxWidth: codeWidth,
        fontFamily: font,
        fontSize: Math.max(18, Math.round(height * 0.022)),
        color: muted,
        opacity: anim.interpolate([4, 18], [0, 1], { easing: Easing.cubicOut }),
      });
    }

    s.codeBlock({
      highlighted,
      x: padX,
      y: topHeader,
      width: codeWidth,
      height: codeHeight,
      title: input.title ?? `snippet.${input.language ?? 'txt'}`,
      showWindowChrome: true,
      showLineNumbers: true,
      highlightLines: input.highlightLines,
      highlightAccent: accent,
      revealMode: input.revealMode ?? 'lines',
      revealDurationFrames: Math.min(durationFrames, Math.max(20, Math.floor(durationFrames * 0.55))),
      fontFamily: input.codeFontFamily ?? 'monospace',
      fontSize: input.codeFontSize ?? Math.max(16, Math.round(height * 0.02)),
      radius: 16,
      opacity: anim.interpolate([0, 12], [0, 1], { easing: Easing.cubicOut }),
    });
  });

  return comp;
}

export function metricsDashboard(input: MetricsDashboardInput): Composition {
  const width = input.width ?? 1920;
  const height = input.height ?? 1080;
  const fps = input.fps ?? 30;
  const durationFrames = input.durationFrames ?? 150;
  const bg = input.background ?? '#090D16';
  const card = input.cardColor ?? '#111827';
  const accent = input.accentColor ?? '#38BDF8';
  const text = input.textColor ?? '#F8FAFC';
  const muted = input.mutedColor ?? '#94A3B8';
  const font = input.fontFamily ?? 'sans-serif';

  const comp = new Composition({
    id: input.id ?? 'MetricsDashboard',
    width,
    height,
    fps,
    totalFrames: durationFrames,
    background: bg,
    session: input.session,
  });

  const padX = Math.round(width * 0.045);
  const contentWidth = width - padX * 2;
  const kpiGap = 20;
  const kpis = input.kpis;
  const hasKpis = kpis.length > 0;
  const headerBottom = input.subtitle ? 138 : 104;
  const kpiHeight = hasKpis ? 148 : 0;
  const chartY = headerBottom + (hasKpis ? kpiHeight + 28 : 20);
  const chartHeight = Math.max(260, height - chartY - 48);

  comp.sequence(0, durationFrames, (s) => {
    s.text({
      x: padX,
      y: 36,
      text: input.title,
      maxWidth: contentWidth,
      fontFamily: font,
      fontSize: Math.max(30, Math.round(height * 0.042)),
      fontWeight: 700,
      color: text,
      opacity: anim.interpolate([0, 12], [0, 1], { easing: Easing.cubicOut }),
    });
    if (input.subtitle) {
      s.text({
        x: padX,
        y: 92,
        text: input.subtitle,
        maxWidth: contentWidth,
        fontFamily: font,
        fontSize: Math.max(18, Math.round(height * 0.02)),
        color: muted,
      });
    }

    if (hasKpis) {
      const kpiCardWidth = (contentWidth - kpiGap * (kpis.length - 1)) / kpis.length;
      s.flex(
        {
          x: padX,
          y: headerBottom,
          width: contentWidth,
          height: kpiHeight,
          direction: 'row',
          gap: kpiGap,
        },
        (row) => {
          kpis.forEach((kpi, idx) => {
            const d0 = Math.min(Math.max(0, durationFrames - 12), idx * 5);
            row.flex(
              {
                width: kpiCardWidth,
                height: kpiHeight,
                padding: [20, 24],
                gap: 8,
                direction: 'column',
                justifyContent: 'space_between',
                radius: 16,
                fill: card,
                stroke: { color: 'rgba(148, 163, 184, 0.2)', width: 1.5 },
                opacity: anim.interpolate([d0, Math.min(durationFrames - 1, d0 + 12)], [0, 1], {
                  easing: Easing.cubicOut,
                }),
              },
              (cardSeq) => {
                cardSeq.text({
                  text: kpi.label,
                  maxWidth: kpiCardWidth - 48,
                  fontFamily: font,
                  fontSize: 18,
                  color: muted,
                });
                cardSeq.text({
                  text: kpi.value,
                  maxWidth: kpiCardWidth - 48,
                  fontFamily: font,
                  fontSize: 40,
                  fontWeight: 700,
                  color: text,
                });
                if (kpi.delta) {
                  cardSeq.text({
                    text: kpi.delta,
                    maxWidth: kpiCardWidth - 48,
                    fontFamily: font,
                    fontSize: 18,
                    fontWeight: 600,
                    color: kpi.deltaColor ?? accent,
                  });
                }
              },
            );
          });
        },
      );
    }

    s.chart({
      type: input.chart.type ?? 'bar',
      x: padX,
      y: chartY,
      width: contentWidth,
      height: chartHeight,
      title: input.chart.title,
      data: input.chart.data,
      labels: input.chart.labels,
      series: input.chart.series,
      palette: input.chart.palette,
      background: card,
      radius: 18,
      fontFamily: font,
      showValues: input.chart.showValues ?? true,
      showGrid: input.chart.showGrid ?? true,
      animateFrames: Math.min(45, Math.max(12, Math.floor(durationFrames * 0.35))),
    });
  });

  return comp;
}

export async function verticalKaraoke(input: VerticalKaraokeInput): Promise<Composition> {
  const width = input.width ?? 1080;
  const height = input.height ?? 1920;
  const fps = input.fps ?? 30;
  const bg = input.background ?? '#0A0A14';
  const accent = input.accentColor ?? '#22C55E';
  const text = input.textColor ?? '#F8FAFC';
  const spoken = input.spokenColor ?? '#38BDF8';
  const font = input.fontFamily ?? 'sans-serif';

  let resolvedCues: ParsedCaptions | CaptionCue[] | undefined = input.cues;
  if (!resolvedCues && (input.captionsText !== undefined || input.captionsPath !== undefined)) {
    resolvedCues = await parseCaptions({
      content: input.captionsText,
      path: input.captionsPath,
      format: input.captionsFormat ?? 'auto',
      session: input.session,
    });
  }
  if (!resolvedCues) {
    resolvedCues = [];
  }

  let inferredSec = 0;
  if (Array.isArray(resolvedCues)) {
    for (const c of resolvedCues) {
      if (c.end_sec > inferredSec) inferredSec = c.end_sec;
    }
  } else {
    inferredSec = resolvedCues.duration_sec;
  }

  const audioReport =
    input.audioPath !== undefined && (input.includeVisualizer ?? true)
      ? await analyzeAudio(input.audioPath, { fps, numBands: 28, session: input.session })
      : null;
  if (audioReport && audioReport.duration_sec > inferredSec) {
    inferredSec = audioReport.duration_sec;
  }

  const durationFrames = input.durationFrames ?? Math.max(60, Math.ceil(inferredSec * fps));

  const comp = new Composition({
    id: input.id ?? 'VerticalKaraoke',
    width,
    height,
    fps,
    totalFrames: durationFrames,
    background: bg,
    session: input.session,
  });

  if (input.audioPath) {
    comp.audio({ path: input.audioPath });
  }

  const padX = Math.round(width * 0.06);
  const innerWidth = width - padX * 2;

  comp.sequence(0, durationFrames, (s) => {
    s.rect({
      x: 0,
      y: 0,
      width,
      height,
      fill: {
        linear: {
          x0: 0,
          y0: 0,
          x1: 0,
          y1: height,
          stops: [
            [0, bg],
            [1, '#111827'],
          ],
        },
      },
    });

    if (input.title) {
      s.flex(
        {
          x: padX,
          y: Math.round(height * 0.08),
          width: innerWidth,
          padding: [16, 28],
          radius: 999,
          fill: 'rgba(15, 23, 42, 0.85)',
          stroke: { color: accent, width: 2 },
          justifyContent: 'center',
          alignItems: 'center',
        },
        (pill) => {
          pill.text({
            text: input.title,
            maxWidth: innerWidth - 64,
            fontFamily: font,
            fontSize: Math.max(24, Math.round(width * 0.032)),
            fontWeight: 700,
            color: text,
            align: 'center',
          });
        },
      );
    }

    if (audioReport) {
      s.audioVisualizer({
        analysis: audioReport,
        style: 'mirror_bars',
        x: padX,
        y: Math.round(height * 0.3),
        width: innerWidth,
        height: Math.round(height * 0.2),
        barCount: 28,
        fill: accent,
        radius: 6,
      });
    }

    s.captions({
      cues: resolvedCues,
      mode: input.mode ?? 'karaoke',
      fps,
      x: padX,
      y: Math.round(height * 0.64),
      width: innerWidth,
      fontFamily: font,
      fontSize: input.fontSize ?? Math.max(36, Math.round(width * 0.052)),
      fontWeight: 700,
      align: 'center',
      color: text,
      spokenColor: spoken,
      activeColor: accent,
    });
  });

  return comp;
}

export function lowerThirdOverlay(input: LowerThirdInput): Composition {
  const width = input.width ?? 1920;
  const height = input.height ?? 1080;
  const fps = input.fps ?? 30;
  const durationFrames = input.durationFrames ?? 120;
  const panelColor = input.panelColor ?? 'rgba(15, 23, 42, 0.92)';
  const accent = input.accentColor ?? '#38BDF8';
  const text = input.textColor ?? '#F8FAFC';
  const muted = input.mutedColor ?? '#CBD5E1';
  const font = input.fontFamily ?? 'sans-serif';
  const marginLeft = input.marginLeft ?? 72;
  const marginBottom = input.marginBottom ?? 72;
  const cardWidth = Math.min(760, width - marginLeft * 2);
  const cardHeight = input.role || input.badge ? 124 : 88;
  const cardY = height - marginBottom - cardHeight;

  const comp = new Composition({
    id: input.id ?? 'LowerThirdOverlay',
    width,
    height,
    fps,
    totalFrames: durationFrames,
    background: input.background ?? null,
    session: input.session,
  });

  const inFrames = Math.min(18, Math.max(6, Math.floor(durationFrames * 0.18)));
  const outStart = Math.max(inFrames + 2, durationFrames - Math.min(18, Math.max(6, Math.floor(durationFrames * 0.18))));
  const slideX = anim.interpolate(
    [0, inFrames, outStart, Math.max(outStart + 1, durationFrames - 1)],
    [marginLeft - 48, marginLeft, marginLeft, marginLeft - 48],
    { easing: Easing.cubicOut },
  );
  const fade = anim.interpolate(
    [0, inFrames, outStart, Math.max(outStart + 1, durationFrames - 1)],
    [0, 1, 1, 0],
    { easing: Easing.cubicInOut },
  );

  comp.sequence(0, durationFrames, (s) => {
    s.flex(
      {
        x: slideX,
        y: cardY,
        width: cardWidth,
        height: cardHeight,
        padding: [18, 28],
        gap: 18,
        direction: 'row',
        alignItems: 'center',
        radius: 16,
        fill: panelColor,
        stroke: { color: 'rgba(148, 163, 184, 0.28)', width: 1.5 },
        opacity: fade,
      },
      (row) => {
        row.rect({ width: 8, height: cardHeight - 36, radius: 4, fill: accent });
        row.flex({ direction: 'column', gap: 6 }, (col) => {
          col.text({
            text: input.name,
            maxWidth: cardWidth - 96,
            fontFamily: font,
            fontSize: 34,
            fontWeight: 700,
            color: text,
          });
          if (input.role || input.badge) {
            const subline = [input.role, input.badge].filter(Boolean).join(' · ');
            col.text({
              text: subline,
              maxWidth: cardWidth - 96,
              fontFamily: font,
              fontSize: 20,
              color: muted,
            });
          }
        });
      },
    );
  });

  return comp;
}

export async function buildTemplate<T extends TemplateName>(
  name: T,
  input: TemplateInputMap[T],
): Promise<Composition>;
export async function buildTemplate(
  name: TemplateName,
  input: Record<string, unknown>,
): Promise<Composition>;
export async function buildTemplate(
  name: TemplateName,
  input: Record<string, unknown>,
): Promise<Composition> {
  switch (name) {
    case 'explainer_slide':
      return explainerSlide(input as unknown as ExplainerSlideInput);
    case 'code_walkthrough':
      return codeWalkthrough(input as unknown as CodeWalkthroughInput);
    case 'metrics_dashboard':
      return metricsDashboard(input as unknown as MetricsDashboardInput);
    case 'vertical_karaoke':
      return verticalKaraoke(input as unknown as VerticalKaraokeInput);
    case 'lower_third_overlay':
      return lowerThirdOverlay(input as unknown as LowerThirdInput);
    default:
      throw new Error(`Unknown framex template: ${String(name)}`);
  }
}
