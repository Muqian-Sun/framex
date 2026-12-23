/**
 * High-level Agent preset components built directly on native framex IR primitives:
 * - Captions (karaoke / pill highlight / typewriter / plain)
 * - Syntax-highlighted CodeBlock (syntect + two-face runs, window chrome, focus lines, reveal)
 * - Data Charts (bar / horizontal_bar / line / area / donut / pie) using:
 *     * Paul Heckbert "Nice Numbers for Graph Labels" (Graphics Gems, 1990)
 *     * Fritsch-Carlson Monotone Cubic Hermite Spline (SIAM J. Numer. Anal. 17(2), 1980)
 * - Audio Visualizer (bars / mirror_bars / waveform / circular) driven by realfft analyzeAudio()
 */

import type {
  AudioAnalysisReport,
  CaptionCue,
  CaptionWord,
  ColorInput,
  ColorRgba,
  HighlightedCode,
  ParsedCaptions,
  TextAlign,
} from './types.js';
import type { CommonLayerProps, FillInput, SequenceBuilder, StrokeInput } from './composition.js';
import { anim, Easing } from './composition.js';

// ---------------------------------------------------------------------------
// Standard Chart Math: Heckbert Nice Numbers (1990) & Fritsch-Carlson Spline (1980)
// ---------------------------------------------------------------------------

export interface NiceAxisScale {
  min: number;
  max: number;
  step: number;
  ticks: number[];
}

function heckbertNiceNum(range: number, round: boolean): number {
  const safe = Math.max(Math.abs(range), 1e-12);
  const exp = Math.floor(Math.log10(safe));
  const f = safe / Math.pow(10, exp);
  let nf: number;
  if (round) {
    if (f < 1.5) nf = 1;
    else if (f < 3) nf = 2;
    else if (f < 7) nf = 5;
    else nf = 10;
  } else {
    if (f <= 1) nf = 1;
    else if (f <= 2) nf = 2;
    else if (f <= 5) nf = 5;
    else nf = 10;
  }
  return nf * Math.pow(10, exp);
}

/** Paul Heckbert, "Nice Numbers for Graph Labels", Graphics Gems (1990). */
export function heckbertNiceTicks(minVal: number, maxVal: number, maxTicks = 5): NiceAxisScale {
  let lo = minVal;
  let hi = maxVal;
  if (!Number.isFinite(lo)) lo = 0;
  if (!Number.isFinite(hi)) hi = 1;
  if (hi < lo) [lo, hi] = [hi, lo];
  if (Math.abs(hi - lo) < 1e-9) {
    lo = Math.min(0, lo);
    hi = hi === lo ? lo + 1 : hi;
  }
  const count = Math.max(2, Math.round(maxTicks));
  const range = heckbertNiceNum(hi - lo, false);
  const step = heckbertNiceNum(range / (count - 1), true);
  const niceMin = Math.floor(lo / step) * step;
  const niceMax = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  const eps = step * 1e-6;
  for (let v = niceMin; v <= niceMax + eps; v += step) {
    const clean = Math.abs(v) < eps ? 0 : Number(v.toPrecision(10));
    ticks.push(clean);
    if (ticks.length > 32) break;
  }
  return { min: niceMin, max: niceMax, step, ticks };
}

/**
 * Fritsch & Carlson (1980) Monotone Piecewise Cubic Hermite Interpolation converted
 * directly to an overshoot-free SVG cubic Bezier path (`M ... C ...`).
 */
export function monotoneCubicSvgPath(points: Array<[number, number]>): string {
  const n = points.length;
  if (n === 0) return '';
  if (n === 1) return `M ${points[0]![0].toFixed(2)} ${points[0]![1].toFixed(2)}`;
  if (n === 2) {
    return `M ${points[0]![0].toFixed(2)} ${points[0]![1].toFixed(2)} L ${points[1]![0].toFixed(2)} ${points[1]![1].toFixed(2)}`;
  }

  const dx: number[] = new Array(n - 1);
  const dy: number[] = new Array(n - 1);
  const d: number[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    dx[i] = points[i + 1]![0] - points[i]![0];
    dy[i] = points[i + 1]![1] - points[i]![1];
    d[i] = Math.abs(dx[i]!) > 1e-9 ? dy[i]! / dx[i]! : 0;
  }

  const m: number[] = new Array(n);
  m[0] = d[0]!;
  m[n - 1] = d[n - 2]!;
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1]! * d[i]! <= 0) {
      m[i] = 0;
    } else {
      m[i] = 0.5 * (d[i - 1]! + d[i]!);
    }
  }

  // Fritsch-Carlson monotonicity constraint: alpha^2 + beta^2 <= 9
  for (let i = 0; i < n - 1; i++) {
    const dk = d[i]!;
    if (Math.abs(dk) < 1e-9) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const alpha = m[i]! / dk;
      const beta = m[i + 1]! / dk;
      const mag2 = alpha * alpha + beta * beta;
      if (mag2 > 9) {
        const tau = 3 / Math.sqrt(mag2);
        m[i] = tau * alpha * dk;
        m[i + 1] = tau * beta * dk;
      }
    }
  }

  const cmds: string[] = [`M ${points[0]![0].toFixed(2)} ${points[0]![1].toFixed(2)}`];
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = points[i]!;
    const [x1, y1] = points[i + 1]!;
    const h = dx[i]! / 3;
    const cp1x = x0 + h;
    const cp1y = y0 + m[i]! * h;
    const cp2x = x1 - h;
    const cp2y = y1 - m[i + 1]! * h;
    cmds.push(
      `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)} ${cp2x.toFixed(2)} ${cp2y.toFixed(2)} ${x1.toFixed(2)} ${y1.toFixed(2)}`,
    );
  }
  return cmds.join(' ');
}

function rgbaToCss(c: ColorRgba, opacityMul = 1): string {
  const a = Math.max(0, Math.min(1, (c.a / 255) * opacityMul));
  return `rgba(${c.r},${c.g},${c.b},${a.toFixed(3)})`;
}

function isCjkChar(ch: string): boolean {
  const cp = ch.codePointAt(0) ?? 0;
  return (
    (cp >= 0x3040 && cp <= 0x30ff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0xac00 && cp <= 0xd7af)
  );
}

// ---------------------------------------------------------------------------
// 1. Captions Preset (SRT / VTT / Whisper Karaoke, Highlight Pill, Typewriter, Plain)
// ---------------------------------------------------------------------------

export type CaptionStyleMode = 'karaoke' | 'highlight' | 'typewriter' | 'plain';

export interface CaptionsPresetInput extends CommonLayerProps {
  cues: ParsedCaptions | CaptionCue[];
  mode?: CaptionStyleMode;
  fps?: number;
  width?: number;
  fontFamily?: string;
  fontSize?: number;
  fontWeight?: number;
  lineHeight?: number;
  align?: TextAlign;
  color?: ColorInput;
  spokenColor?: ColorInput;
  activeColor?: ColorInput;
  activeBg?: ColorInput;
  boxFill?: FillInput;
  boxPaddingX?: number;
  boxPaddingY?: number;
  boxRadius?: number;
  stroke?: StrokeInput;
  textShadow?: CommonLayerProps['shadow'];
}

export function emitCaptionsPreset(seq: SequenceBuilder, props: CaptionsPresetInput): void {
  const {
    cues: rawCues,
    mode: rawMode,
    fps: rawFps,
    width: rawWidth,
    fontFamily: rawFontFamily,
    fontSize: rawFontSize,
    fontWeight: rawFontWeight,
    lineHeight,
    align: rawAlign,
    color: rawColor,
    spokenColor: rawSpokenColor,
    activeColor: rawActiveColor,
    activeBg: rawActiveBg,
    boxFill,
    boxPaddingX,
    boxPaddingY,
    boxRadius,
    stroke,
    textShadow,
    ...restLayerProps
  } = props;

  const cues: CaptionCue[] = Array.isArray(rawCues) ? rawCues : rawCues.cues;
  if (cues.length === 0) return;

  const fps = rawFps ?? seq.fps;
  const mode: CaptionStyleMode = rawMode ?? 'karaoke';
  const fontFamily = rawFontFamily ?? 'sans-serif';
  const fontSize = rawFontSize ?? 44;
  const fontWeight = rawFontWeight ?? 800;
  const align: TextAlign = rawAlign ?? 'center';
  const maxWidth = rawWidth ?? 900;
  const color = rawColor ?? '#E2E8F0';
  const spokenColor = rawSpokenColor ?? '#FFFFFF';
  const activeColor = rawActiveColor ?? '#FACC15';
  const activeBg = rawActiveBg ?? '#2563EB';
  const seqDur = seq.durationFrames;

  const commonBox: CommonLayerProps = {
    ...restLayerProps,
    x: restLayerProps.x ?? 0,
    y: restLayerProps.y ?? 0,
  };

  const wordGap = (words: CaptionWord[], idx: number): string => {
    if (idx === 0) return '';
    const prev = words[idx - 1]!.text;
    const cur = words[idx]!.text;
    const prevLast = prev.length > 0 ? prev[prev.length - 1]! : '';
    const curFirst = cur.length > 0 ? cur[0]! : '';
    return isCjkChar(prevLast) && isCjkChar(curFirst) ? '' : ' ';
  };

  for (let ci = 0; ci < cues.length; ci++) {
    const cue = cues[ci]!;
    const cueStart = Math.max(0, Math.round(cue.start_sec * fps));
    const cueEnd = Math.min(seqDur, Math.max(cueStart + 1, Math.round(cue.end_sec * fps)));
    if (cueStart >= seqDur || cueEnd <= cueStart) continue;

    const words: CaptionWord[] =
      cue.words.length > 0
        ? cue.words
        : [{ text: cue.text, start_sec: cue.start_sec, end_sec: cue.end_sec }];

    const emitRunsLayer = (relStart: number, relEnd: number, activeIdx: number) => {
      const dur = relEnd - relStart;
      if (dur <= 0) return;

      const runs: Array<{
        text: string;
        fontFamily: string;
        fontSize: number;
        fontWeight?: number;
        color: ColorInput;
        backgroundColor?: ColorInput;
        stroke?: StrokeInput;
      }> = [];

      for (let wi = 0; wi < words.length; wi++) {
        if (mode === 'typewriter' && wi > activeIdx) break;
        const gap = wordGap(words, wi);
        if (gap) {
          runs.push({ text: gap, fontFamily, fontSize, fontWeight, color });
        }
        const isActive = wi === activeIdx;
        const isSpoken = wi < activeIdx;
        let wColor: ColorInput = color;
        let wBg: ColorInput | undefined;
        if (mode === 'karaoke') {
          wColor = isActive ? activeColor : isSpoken ? spokenColor : color;
        } else if (mode === 'highlight') {
          wColor = isActive ? '#FFFFFF' : isSpoken ? spokenColor : color;
          wBg = isActive ? activeBg : undefined;
        } else if (mode === 'typewriter') {
          wColor = isActive ? activeColor : spokenColor;
        } else {
          wColor = spokenColor;
        }
        runs.push({
          text: words[wi]!.text,
          fontFamily,
          fontSize,
          fontWeight,
          color: wColor,
          backgroundColor: wBg,
          stroke: props.stroke,
        });
      }

      seq.subSequence(relStart, dur, (sub) => {
        if (props.boxFill !== undefined) {
          sub.flex(
            {
              ...commonBox,
              id: props.id ? `${props.id}_c${ci}_w${activeIdx}` : undefined,
              width: maxWidth,
              direction: 'column',
              alignItems: align === 'center' ? 'center' : align === 'right' ? 'flex_end' : 'flex_start',
              padding: [props.boxPaddingY ?? 12, props.boxPaddingX ?? 20],
              fill: props.boxFill,
              radius: props.boxRadius ?? 14,
            },
            (f) => {
              f.text({
                runs,
                maxWidth: maxWidth - (props.boxPaddingX ?? 20) * 2,
                lineHeight: props.lineHeight,
                fontFamily,
                fontSize,
                fontWeight,
                align,
                textShadow: props.textShadow,
              });
            },
          );
        } else {
          sub.text({
            ...commonBox,
            id: props.id ? `${props.id}_c${ci}_w${activeIdx}` : undefined,
            runs,
            maxWidth,
            lineHeight: props.lineHeight,
            fontFamily,
            fontSize,
            fontWeight,
            align,
            textShadow: props.textShadow,
          });
        }
      });
    };

    if (mode === 'plain' || words.length === 1) {
      emitRunsLayer(cueStart, cueEnd, 0);
      continue;
    }

    // Partition [cueStart, cueEnd) by word start frames (minimal layer count, O(words) not O(frames))
    for (let wi = 0; wi < words.length; wi++) {
      const wStart =
        wi === 0
          ? cueStart
          : Math.max(cueStart, Math.min(cueEnd, Math.round(words[wi]!.start_sec * fps)));
      const wEnd =
        wi + 1 < words.length
          ? Math.max(wStart, Math.min(cueEnd, Math.round(words[wi + 1]!.start_sec * fps)))
          : cueEnd;
      if (wEnd > wStart) {
        emitRunsLayer(wStart, wEnd, wi);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. CodeBlock Preset (syntect + two-face highlighted runs + chrome + line focus)
// ---------------------------------------------------------------------------

export interface CodeBlockPresetInput extends CommonLayerProps {
  highlighted: HighlightedCode;
  width: number;
  height?: number;
  title?: string;
  showWindowChrome?: boolean;
  showLineNumbers?: boolean;
  fontFamily?: string;
  fontSize?: number;
  lineHeight?: number;
  padding?: number;
  radius?: number;
  background?: ColorInput;
  borderColor?: ColorInput;
  highlightLines?: number[];
  highlightFill?: ColorInput;
  highlightAccent?: ColorInput;
  dimOpacity?: number;
  revealMode?: 'none' | 'lines' | 'typewriter';
  revealDurationFrames?: number;
}

export function emitCodeBlockPreset(seq: SequenceBuilder, props: CodeBlockPresetInput): void {
  const hl = props.highlighted;
  const width = props.width;
  const fontSize = props.fontSize ?? 18;
  const lineHeightMul = props.lineHeight ?? 1.5;
  const lineStepPx = fontSize * lineHeightMul;
  const padding = props.padding ?? 20;
  const showChrome = props.showWindowChrome ?? true;
  const chromeHeight = showChrome ? 38 : 0;
  const showLineNumbers = props.showLineNumbers ?? true;
  const fontFamily = props.fontFamily ?? 'monospace';
  const radius = props.radius ?? 14;
  const autoHeight = chromeHeight + padding * 2 + Math.max(1, hl.lines.length) * lineStepPx;
  const height = props.height ?? Math.ceil(autoHeight);
  const bg = props.background ?? rgbaToCss(hl.background);
  const borderColor = props.borderColor ?? 'rgba(255,255,255,0.12)';
  const focusSet = new Set(props.highlightLines ?? []);
  const hasFocus = focusSet.size > 0;
  const dimOpacity = props.dimOpacity ?? 0.36;
  const revealMode = props.revealMode ?? 'none';
  const revealDur = Math.max(1, props.revealDurationFrames ?? Math.min(seq.durationFrames, Math.max(12, hl.lines.length * 4)));
  const gutterWidth = showLineNumbers ? Math.max(32, String(hl.lines.length).length * fontSize * 0.72 + 16) : 0;
  const codeX = padding + gutterWidth;
  const codeMaxW = Math.max(40, width - codeX - padding);

  const { shadow: cardShadow, ...groupProps } = props;
  seq.group(
    {
      ...groupProps,
      id: props.id,
    },
    (g) => {
      // Card container
      g.rect({
        width,
        height,
        radius,
        fill: bg,
        stroke: { color: borderColor, width: 1.5 },
        shadow: cardShadow ?? { offsetX: 0, offsetY: 16, blur: 32, color: 'rgba(0,0,0,0.45)' },
      });

      // macOS window chrome header
      if (showChrome) {
        g.rect({
          width,
          height: chromeHeight,
          radius: [radius, radius, 0, 0],
          fill: 'rgba(255,255,255,0.04)',
        });
        g.circle({ x: 18, y: chromeHeight * 0.5, radius: 5.5, fill: '#FF5F56' });
        g.circle({ x: 36, y: chromeHeight * 0.5, radius: 5.5, fill: '#FFBD2E' });
        g.circle({ x: 54, y: chromeHeight * 0.5, radius: 5.5, fill: '#27C93F' });
        const titleTxt = props.title ?? hl.language;
        g.text({
          x: 74,
          y: chromeHeight * 0.5 - 8,
          text: titleTxt,
          maxWidth: Math.max(60, width - 90),
          fontFamily: 'sans-serif',
          fontSize: 13,
          fontWeight: 600,
          color: 'rgba(226,232,240,0.72)',
        });
      }

      // Code lines
      const nLines = Math.max(1, hl.lines.length);
      for (let i = 0; i < hl.lines.length; i++) {
        const line = hl.lines[i]!;
        const ly = chromeHeight + padding + i * lineStepPx;
        const isFocused = !hasFocus || focusSet.has(line.line_number);
        const baseAlpha = isFocused ? 1.0 : dimOpacity;

        let lineOpacity: number | ReturnType<typeof anim.interpolate> = baseAlpha;
        let lineClip: CommonLayerProps['clip'];
        if (revealMode === 'lines') {
          if (seq.durationFrames > 1) {
            const f0 = Math.min(seq.durationFrames - 2, Math.round((i / nLines) * revealDur));
            const f1 = Math.max(f0 + 1, Math.min(seq.durationFrames - 1, f0 + 5));
            lineOpacity = anim.interpolate([f0, f1], [0, baseAlpha], { easing: Easing.cubicOut });
          }
        } else if (revealMode === 'typewriter') {
          if (seq.durationFrames > 1) {
            const f0 = Math.min(seq.durationFrames - 2, Math.round((i / nLines) * revealDur));
            const f1 = Math.max(
              f0 + 1,
              Math.min(seq.durationFrames - 1, Math.round(((i + 1) / nLines) * revealDur)),
            );
            lineClip = {
              kind: 'rect',
              x: 0,
              y: -4,
              width: anim.interpolate([f0, f1], [0, codeMaxW + 8], { easing: Easing.linear }),
              height: lineStepPx + 8,
            };
          }
        }

        if (hasFocus && focusSet.has(line.line_number)) {
          g.rect({
            x: 0,
            y: ly - 2,
            width,
            height: lineStepPx,
            fill: props.highlightFill ?? 'rgba(56,189,248,0.14)',
          });
          g.rect({
            x: 0,
            y: ly - 2,
            width: 4,
            height: lineStepPx,
            fill: props.highlightAccent ?? '#38BDF8',
          });
        }

        if (showLineNumbers) {
          g.text({
            x: padding,
            y: ly,
            text: String(line.line_number),
            maxWidth: gutterWidth - 10,
            fontFamily,
            fontSize,
            color: 'rgba(148,163,184,0.55)',
            align: 'right',
            opacity: lineOpacity,
          });
        }

        const runs =
          line.tokens.length > 0
            ? line.tokens.map((tok) => ({
                text: tok.text,
                fontFamily,
                fontSize,
                fontWeight: tok.bold ? 700 : 400,
                italic: tok.italic,
                decoration: (tok.underline ? 'underline' : 'none') as 'underline' | 'none',
                color: rgbaToCss(tok.color),
              }))
            : [{ text: ' ', fontFamily, fontSize, color: rgbaToCss(hl.foreground) }];

        g.text({
          x: codeX,
          y: ly,
          runs,
          maxWidth: codeMaxW,
          fontFamily,
          fontSize,
          opacity: lineOpacity,
          clip: lineClip,
        });
      }
    },
  );
}

// ---------------------------------------------------------------------------
// 3. Chart Preset (Bar, Horizontal Bar, Line, Area, Donut, Pie)
// ---------------------------------------------------------------------------

export type ChartType = 'bar' | 'horizontal_bar' | 'line' | 'area' | 'donut' | 'pie';

export interface ChartDatum {
  label: string;
  value: number;
  color?: ColorInput;
}

export interface ChartSeries {
  name?: string;
  values: number[];
  color?: ColorInput;
}

export interface ChartPresetInput extends CommonLayerProps {
  type: ChartType;
  width: number;
  height: number;
  title?: string;
  data?: ChartDatum[];
  labels?: string[];
  series?: ChartSeries[];
  palette?: ColorInput[];
  background?: FillInput;
  radius?: number;
  padding?: number;
  gridColor?: ColorInput;
  axisColor?: ColorInput;
  labelColor?: ColorInput;
  fontFamily?: string;
  fontSize?: number;
  animateFrames?: number;
  smooth?: boolean;
  showValues?: boolean;
  showGrid?: boolean;
  innerRadiusRatio?: number;
}

const DEFAULT_CHART_PALETTE = [
  '#38BDF8',
  '#A855F7',
  '#22C55E',
  '#F59E0B',
  '#EC4899',
  '#14B8A6',
  '#6366F1',
  '#EF4444',
];

function fmtTick(v: number): string {
  if (Math.abs(v) >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (Math.abs(v) >= 10_000) return `${(v / 1_000).toFixed(1)}k`;
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
}

export function emitChartPreset(seq: SequenceBuilder, props: ChartPresetInput): void {
  const width = props.width;
  const height = props.height;
  const padding = props.padding ?? 28;
  const titleH = props.title ? 34 : 0;
  const palette = props.palette && props.palette.length > 0 ? props.palette : DEFAULT_CHART_PALETTE;
  const fontFamily = props.fontFamily ?? 'sans-serif';
  const fontSize = props.fontSize ?? 13;
  const labelColor = props.labelColor ?? '#CBD5E1';
  const gridColor = props.gridColor ?? 'rgba(148,163,184,0.18)';
  const axisColor = props.axisColor ?? 'rgba(148,163,184,0.45)';
  const showGrid = props.showGrid ?? true;
  const showValues = props.showValues ?? true;
  const smooth = props.smooth ?? true;
  const animFrames = Math.max(1, Math.min(seq.durationFrames - 1, props.animateFrames ?? Math.min(24, Math.max(1, Math.floor(seq.durationFrames * 0.6)))));

  const data: ChartDatum[] =
    props.data ??
    (props.series && props.series[0]
      ? props.series[0].values.map((v, i) => ({
          label: props.labels?.[i] ?? `#${i + 1}`,
          value: v,
          color: palette[i % palette.length],
        }))
      : []);

  const seriesList: ChartSeries[] =
    props.series && props.series.length > 0
      ? props.series
      : [{ name: props.title ?? 'Series', values: data.map((d) => d.value), color: palette[0] }];

  const labels = props.labels ?? data.map((d) => d.label);

  seq.group(
    {
      ...props,
      id: props.id,
    },
    (g) => {
      if (props.background !== undefined) {
        g.rect({
          width,
          height,
          radius: props.radius ?? 16,
          fill: props.background,
        });
      }
      if (props.title) {
        g.text({
          x: padding,
          y: padding * 0.7,
          text: props.title,
          maxWidth: width - padding * 2,
          fontFamily,
          fontSize: fontSize + 5,
          fontWeight: 700,
          color: '#F8FAFC',
        });
      }

      if (props.type === 'donut' || props.type === 'pie') {
        const total = data.reduce((s, d) => s + Math.max(0, d.value), 0);
        if (total <= 0) return;
        const plotTop = padding + titleH;
        const availH = Math.max(60, height - plotTop - padding);
        const legendW = Math.min(180, width * 0.34);
        const availW = Math.max(60, width - padding * 2 - legendW);
        const outerR = Math.min(availW, availH) * 0.46;
        const innerR =
          props.type === 'pie' ? 0 : outerR * Math.max(0.15, Math.min(0.85, props.innerRadiusRatio ?? 0.58));
        const cx = padding + availW * 0.5;
        const cy = plotTop + availH * 0.5;

        let angle = -Math.PI / 2;
        for (let i = 0; i < data.length; i++) {
          const item = data[i]!;
          const frac = Math.max(0, item.value) / total;
          if (frac <= 0) continue;
          const sweep = Math.min(Math.PI * 2 - 1e-4, frac * Math.PI * 2);
          const a0 = angle;
          const a1 = angle + sweep;
          angle = a1;
          const largeArc = sweep > Math.PI ? 1 : 0;
          const ox0 = cx + outerR * Math.cos(a0);
          const oy0 = cy + outerR * Math.sin(a0);
          const ox1 = cx + outerR * Math.cos(a1);
          const oy1 = cy + outerR * Math.sin(a1);
          const col = item.color ?? palette[i % palette.length]!;

          let dPath: string;
          if (innerR > 0.5) {
            const ix1 = cx + innerR * Math.cos(a1);
            const iy1 = cy + innerR * Math.sin(a1);
            const ix0 = cx + innerR * Math.cos(a0);
            const iy0 = cy + innerR * Math.sin(a0);
            dPath = `M ${ox0.toFixed(2)} ${oy0.toFixed(2)} A ${outerR.toFixed(2)} ${outerR.toFixed(2)} 0 ${largeArc} 1 ${ox1.toFixed(2)} ${oy1.toFixed(2)} L ${ix1.toFixed(2)} ${iy1.toFixed(2)} A ${innerR.toFixed(2)} ${innerR.toFixed(2)} 0 ${largeArc} 0 ${ix0.toFixed(2)} ${iy0.toFixed(2)} Z`;
          } else {
            dPath = `M ${cx.toFixed(2)} ${cy.toFixed(2)} L ${ox0.toFixed(2)} ${oy0.toFixed(2)} A ${outerR.toFixed(2)} ${outerR.toFixed(2)} 0 ${largeArc} 1 ${ox1.toFixed(2)} ${oy1.toFixed(2)} Z`;
          }

          const f0 = Math.round((i / Math.max(1, data.length)) * (animFrames * 0.4));
          const f1 = Math.max(f0 + 1, animFrames);
          g.path({
            d: dPath,
            fill: col,
            anchorX: cx,
            anchorY: cy,
            scaleX: anim.interpolate([f0, f1], [0.05, 1], { easing: Easing.cubicOut }),
            scaleY: anim.interpolate([f0, f1], [0.05, 1], { easing: Easing.cubicOut }),
            opacity: anim.interpolate([f0, Math.max(f0 + 1, Math.min(f1, f0 + 6))], [0, 1]),
          });

          // Legend row
          const lx = padding + availW + 14;
          const ly = plotTop + 12 + i * (fontSize + 14);
          g.rect({ x: lx, y: ly + 2, width: 12, height: 12, radius: 3, fill: col });
          g.text({
            x: lx + 18,
            y: ly,
            text: `${item.label} (${Math.round(frac * 100)}%)`,
            maxWidth: Math.max(40, legendW - 22),
            fontFamily,
            fontSize,
            color: labelColor,
          });
        }
        return;
      }

      if (props.type === 'horizontal_bar') {
        if (data.length === 0) return;
        const maxVal = Math.max(...data.map((d) => Math.max(0, d.value)), 1e-6);
        const scale = heckbertNiceTicks(0, maxVal, 4);
        const leftGutter = Math.min(130, width * 0.28);
        const rightGutter = showValues ? 56 : 16;
        const plotX = padding + leftGutter;
        const plotY = padding + titleH + 8;
        const plotW = Math.max(40, width - plotX - padding - rightGutter);
        const plotH = Math.max(40, height - plotY - padding - 26);

        if (showGrid) {
          for (const tv of scale.ticks) {
            const tx = plotX + ((tv - scale.min) / Math.max(1e-6, scale.max - scale.min)) * plotW;
            g.rect({ x: tx, y: plotY, width: 1, height: plotH, fill: gridColor });
            g.text({
              x: tx - 22,
              y: plotY + plotH + 6,
              text: fmtTick(tv),
              maxWidth: 44,
              fontFamily,
              fontSize: fontSize - 1,
              color: labelColor,
              align: 'center',
            });
          }
        }
        const slotH = plotH / data.length;
        const barH = Math.max(6, slotH * 0.62);
        for (let i = 0; i < data.length; i++) {
          const item = data[i]!;
          const by = plotY + i * slotH + (slotH - barH) * 0.5;
          const targetW = Math.max(2, ((Math.max(0, item.value) - scale.min) / Math.max(1e-6, scale.max - scale.min)) * plotW);
          const f0 = Math.round((i / Math.max(1, data.length)) * (animFrames * 0.35));
          const f1 = Math.max(f0 + 1, animFrames);
          const wAnim = anim.interpolate([f0, f1], [0, targetW], { easing: Easing.cubicOut });
          g.text({
            x: padding,
            y: by + barH * 0.5 - fontSize * 0.55,
            text: item.label,
            maxWidth: leftGutter - 10,
            fontFamily,
            fontSize,
            color: labelColor,
            align: 'right',
          });
          g.rect({
            x: plotX,
            y: by,
            width: wAnim,
            height: barH,
            radius: [0, Math.min(8, barH * 0.35), Math.min(8, barH * 0.35), 0],
            fill: item.color ?? palette[i % palette.length]!,
          });
          if (showValues) {
            g.text({
              x: plotX + targetW + 8,
              y: by + barH * 0.5 - fontSize * 0.55,
              text: fmtTick(item.value),
              maxWidth: rightGutter - 8,
              fontFamily,
              fontSize: fontSize - 1,
              fontWeight: 600,
              color: '#F8FAFC',
              opacity: anim.interpolate([Math.max(0, f1 - 5), f1], [0, 1]),
            });
          }
        }
        return;
      }

      // Cartesian vertical plot (bar, line, area)
      const allVals = seriesList.flatMap((s) => s.values);
      if (allVals.length === 0) return;
      const rawMin = props.type === 'bar' ? Math.min(0, ...allVals) : Math.min(0, ...allVals);
      const rawMax = Math.max(...allVals, rawMin + 1e-6);
      const yScale = heckbertNiceTicks(rawMin, rawMax, 5);
      const ySpan = Math.max(1e-6, yScale.max - yScale.min);

      const leftGutter = 52;
      const bottomGutter = 32;
      const plotX = padding + leftGutter;
      const plotY = padding + titleH + 10;
      const plotW = Math.max(40, width - plotX - padding);
      const plotH = Math.max(40, height - plotY - padding - bottomGutter);

      const mapY = (v: number): number => plotY + plotH - ((v - yScale.min) / ySpan) * plotH;

      // Grid lines + Y ticks (Heckbert Nice Numbers)
      if (showGrid) {
        for (const tv of yScale.ticks) {
          const ty = mapY(tv);
          g.rect({ x: plotX, y: ty, width: plotW, height: 1, fill: gridColor });
          g.text({
            x: padding,
            y: ty - fontSize * 0.55,
            text: fmtTick(tv),
            maxWidth: leftGutter - 8,
            fontFamily,
            fontSize: fontSize - 1,
            color: labelColor,
            align: 'right',
          });
        }
      }
      // Axes
      g.rect({ x: plotX, y: plotY, width: 1.5, height: plotH, fill: axisColor });
      g.rect({ x: plotX, y: plotY + plotH, width: plotW, height: 1.5, fill: axisColor });

      if (props.type === 'bar') {
        const count = Math.max(1, data.length);
        const slotW = plotW / count;
        const barW = Math.max(6, slotW * 0.6);
        const baseY = mapY(Math.max(0, yScale.min));
        for (let i = 0; i < data.length; i++) {
          const item = data[i]!;
          const bx = plotX + i * slotW + (slotW - barW) * 0.5;
          const topY = mapY(item.value);
          const barH = Math.max(2, Math.abs(baseY - topY));
          const f0 = Math.round((i / count) * (animFrames * 0.35));
          const f1 = Math.max(f0 + 1, animFrames);
          const curH = anim.interpolate([f0, f1], [0, barH], { easing: Easing.cubicOut });
          const curY = anim.interpolate([f0, f1], [baseY, Math.min(topY, baseY)], { easing: Easing.cubicOut });
          const topR = Math.min(8, barW * 0.35);
          g.rect({
            x: bx,
            y: curY,
            width: barW,
            height: curH,
            radius: [topR, topR, 0, 0],
            fill: item.color ?? palette[i % palette.length]!,
          });
          g.text({
            x: plotX + i * slotW,
            y: plotY + plotH + 8,
            text: item.label,
            maxWidth: slotW,
            fontFamily,
            fontSize: fontSize - 1,
            color: labelColor,
            align: 'center',
          });
          if (showValues) {
            g.text({
              x: plotX + i * slotW,
              y: Math.max(plotY - 16, topY - fontSize - 6),
              text: fmtTick(item.value),
              maxWidth: slotW,
              fontFamily,
              fontSize: fontSize - 1,
              fontWeight: 600,
              color: '#F8FAFC',
              align: 'center',
              opacity: anim.interpolate([Math.max(0, f1 - 5), f1], [0, 1]),
            });
          }
        }
        return;
      }

      // Line / Area chart with Fritsch-Carlson Monotone Cubic Spline
      const nPts = Math.max(...seriesList.map((s) => s.values.length), 1);
      for (let li = 0; li < labels.length; li++) {
        const lx = nPts > 1 ? plotX + (li / (nPts - 1)) * plotW : plotX + plotW * 0.5;
        g.text({
          x: lx - 36,
          y: plotY + plotH + 8,
          text: labels[li]!,
          maxWidth: 72,
          fontFamily,
          fontSize: fontSize - 1,
          color: labelColor,
          align: 'center',
        });
      }

      for (let si = 0; si < seriesList.length; si++) {
        const s = seriesList[si]!;
        if (s.values.length === 0) continue;
        const col = s.color ?? palette[si % palette.length]!;
        const pts: Array<[number, number]> = s.values.map((v, i) => [
          s.values.length > 1 ? plotX + (i / (s.values.length - 1)) * plotW : plotX + plotW * 0.5,
          mapY(v),
        ]);
        const lineD = smooth
          ? monotoneCubicSvgPath(pts)
          : pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`).join(' ');

        if (props.type === 'area' && pts.length >= 2) {
          const baseY = mapY(yScale.min);
          const areaD = `${lineD} L ${pts[pts.length - 1]![0].toFixed(2)} ${baseY.toFixed(2)} L ${pts[0]![0].toFixed(2)} ${baseY.toFixed(2)} Z`;
          g.path({
            d: areaD,
            fill: col,
            opacity: anim.interpolate([0, animFrames], [0, 0.25], { easing: Easing.cubicOut }),
            clip: {
              kind: 'rect',
              x: plotX,
              y: plotY,
              width: anim.interpolate([0, animFrames], [0, plotW], { easing: Easing.cubicOut }),
              height: plotH + 2,
            },
          });
        }

        g.path({
          d: lineD,
          stroke: { color: col, width: 3, cap: 'round', join: 'round' },
          trimEnd: anim.interpolate([0, animFrames], [0, 1], { easing: Easing.cubicOut }),
        });

        for (let i = 0; i < pts.length; i++) {
          const [px, py] = pts[i]!;
          const pf = Math.round((i / Math.max(1, pts.length - 1)) * animFrames);
          g.circle({
            x: px,
            y: py,
            radius: anim.interpolate([pf, Math.max(pf + 1, Math.min(seq.durationFrames - 1, pf + 5))], [0, 4.5], {
              easing: Easing.cubicOut,
            }),
            fill: col,
            stroke: { color: '#0F172A', width: 2 },
          });
        }
      }
    },
  );
}

// ---------------------------------------------------------------------------
// 4. Audio Visualizer Preset (bars, mirror_bars, waveform, circular)
// ---------------------------------------------------------------------------

export type AudioVisualizerStyle = 'bars' | 'mirror_bars' | 'waveform' | 'circular';

export interface AudioVisualizerPresetInput extends CommonLayerProps {
  analysis: AudioAnalysisReport;
  style?: AudioVisualizerStyle;
  width: number;
  height: number;
  barCount?: number;
  gap?: number;
  minBarHeight?: number;
  fill?: FillInput;
  radius?: number;
  startFrameOffset?: number;
  innerRadius?: number;
}

export function emitAudioVisualizerPreset(seq: SequenceBuilder, props: AudioVisualizerPresetInput): void {
  const analysis = props.analysis;
  const style: AudioVisualizerStyle = props.style ?? 'bars';
  const width = props.width;
  const height = props.height;
  const dur = seq.durationFrames;
  const startOff = props.startFrameOffset ?? 0;
  const fill: FillInput = props.fill ?? '#38BDF8';
  const minH = props.minBarHeight ?? 4;
  const srcFrames = analysis.bands.length;
  if (srcFrames === 0 || dur <= 0) return;

  const sampleBand = (frameIdx: number, bandIdx: number, barCount: number): number => {
    const f = Math.max(0, Math.min(srcFrames - 1, startOff + frameIdx));
    const row = analysis.bands[f]!;
    if (row.length === 0) return 0;
    const srcPos = (bandIdx / Math.max(1, barCount)) * row.length;
    const idx = Math.max(0, Math.min(row.length - 1, Math.floor(srcPos)));
    return Math.max(0, Math.min(1, row[idx]!));
  };

  seq.group(
    {
      ...props,
      id: props.id,
    },
    (g) => {
      if (style === 'waveform') {
        const count = Math.max(4, props.barCount ?? 48);
        const gap = props.gap ?? 3;
        const barW = Math.max(2, (width - gap * (count - 1)) / count);
        const cy = height * 0.5;
        const r = props.radius ?? barW * 0.5;
        for (let b = 0; b < count; b++) {
          const heights: number[] = [];
          const ys: number[] = [];
          for (let f = 0; f < dur; f++) {
            const idx = Math.max(0, Math.min(analysis.rms.length - 1, startOff + f - Math.floor(count / 2) + b));
            const amp = Math.max(0, Math.min(1, analysis.rms[idx] ?? 0));
            const h = minH + amp * Math.max(1, height - minH);
            heights.push(h);
            ys.push(cy - h * 0.5);
          }
          g.rect({
            x: b * (barW + gap),
            y: anim.samples(ys),
            width: barW,
            height: anim.samples(heights),
            radius: r,
            fill,
          });
        }
        return;
      }

      const barCount = Math.max(2, props.barCount ?? analysis.num_bands);
      if (style === 'circular') {
        const cx = width * 0.5;
        const cy = height * 0.5;
        const innerR = props.innerRadius ?? Math.min(width, height) * 0.25;
        const maxLen = Math.max(8, Math.min(width, height) * 0.5 - innerR - 4);
        const barW = Math.max(2, ((2 * Math.PI * innerR) / barCount) * 0.58);
        const r = props.radius ?? barW * 0.5;
        for (let b = 0; b < barCount; b++) {
          const deg = (b / barCount) * 360;
          const lens: number[] = [];
          const ys: number[] = [];
          for (let f = 0; f < dur; f++) {
            const v = sampleBand(f, b, barCount);
            const len = minH + v * maxLen;
            lens.push(len);
            ys.push(cy - innerR - len);
          }
          g.rect({
            x: cx - barW * 0.5,
            y: anim.samples(ys),
            width: barW,
            height: anim.samples(lens),
            anchorX: barW * 0.5,
            anchorY: anim.samples(lens.map((len) => innerR + len)),
            rotation: deg,
            radius: r,
            fill,
          });
        }
        return;
      }

      // 'bars' or 'mirror_bars'
      const gap = props.gap ?? 4;
      const barW = Math.max(2, (width - gap * (barCount - 1)) / barCount);
      const r = props.radius ?? Math.min(barW * 0.5, 6);
      for (let b = 0; b < barCount; b++) {
        const heights: number[] = [];
        const ys: number[] = [];
        for (let f = 0; f < dur; f++) {
          const v = sampleBand(f, b, barCount);
          const h = minH + v * Math.max(1, height - minH);
          heights.push(h);
          ys.push(style === 'mirror_bars' ? (height - h) * 0.5 : height - h);
        }
        g.rect({
          x: b * (barW + gap),
          y: anim.samples(ys),
          width: barW,
          height: anim.samples(heights),
          radius: style === 'mirror_bars' ? r : [r, r, 0, 0],
          fill,
        });
      }
    },
  );
}
