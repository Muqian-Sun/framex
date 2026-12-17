/**
 * Ergonomic TypeScript SDK authoring layer: Composition, SequenceBuilder, color parsing,
 * declarative animations (`anim.*`), and SDK-sampled dynamic curves.
 */

import path from 'node:path';
import { FramexSession, invokeRuntime } from './runtime.js';
import type {
  AnimatedColor,
  AnimatedNumber,
  AnimatedString,
  AudioTrack,
  BackendPreference,
  BlendMode,
  ClipSpec,
  ColorInput,
  ColorOrAnim,
  ColorRgba,
  DropShadowSpec,
  EasingSpec,
  Extrapolation,
  FitMode,
  GradientStop,
  GridResult,
  HostProbeReport,
  LayerFilter,
  LayerNode,
  NumberOrAnim,
  OutputSpec,
  PaintFill,
  Point2,
  ProgressEvent,
  RenderOptions,
  RenderResult,
  SceneDocument,
  SpringConfig,
  StillResult,
  StringOrAnim,
  StrokeCap,
  StrokeJoin,
  StrokeSpec,
  TextAlign,
  TextRunSpec,
  TransformSpec,
  VideoOverflow,
} from './types.js';

export const Easing = {
  linear: { type: 'linear' } as EasingSpec,
  quadIn: { type: 'quad_in' } as EasingSpec,
  quadOut: { type: 'quad_out' } as EasingSpec,
  quadInOut: { type: 'quad_in_out' } as EasingSpec,
  cubicIn: { type: 'cubic_in' } as EasingSpec,
  cubicOut: { type: 'cubic_out' } as EasingSpec,
  cubicInOut: { type: 'cubic_in_out' } as EasingSpec,
  expoOut: { type: 'expo_out' } as EasingSpec,
  backOut: { type: 'back_out' } as EasingSpec,
  cubicBezier: (x1: number, y1: number, x2: number, y2: number): EasingSpec => ({
    type: 'cubic_bezier',
    x1,
    y1,
    x2,
    y2,
  }),
};

export const anim = {
  constant: (value: number): AnimatedNumber => ({ kind: 'constant', value }),
  interpolate: (
    inputRange: number[],
    outputRange: number[],
    opts: {
      easing?: EasingSpec;
      extrapolateLeft?: Extrapolation;
      extrapolateRight?: Extrapolation;
    } = {},
  ): AnimatedNumber => ({
    kind: 'interpolate',
    input_range: inputRange,
    output_range: outputRange,
    easing: opts.easing ?? Easing.linear,
    extrapolate_left: opts.extrapolateLeft ?? 'clamp',
    extrapolate_right: opts.extrapolateRight ?? 'clamp',
  }),
  spring: (
    opts: { from?: number; to?: number; delay?: number; config?: SpringConfig } = {},
  ): AnimatedNumber => ({
    kind: 'spring',
    from: opts.from ?? 0,
    to: opts.to ?? 1,
    delay: opts.delay ?? 0,
    config: opts.config,
  }),
  samples: (values: number[]): AnimatedNumber => ({ kind: 'samples', values }),
  colorKeyframes: (frames: number[], colors: ColorInput[], easing?: EasingSpec): AnimatedColor => ({
    kind: 'keyframes',
    frames,
    colors: colors.map(parseColor),
    easing: easing ?? Easing.linear,
  }),
  stringSamples: (values: string[]): AnimatedString => ({ kind: 'samples', values }),
};

export function parseColor(input: ColorInput): ColorRgba {
  if (typeof input !== 'string') return input;
  const s = input.trim();
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return {
        r: parseInt(hex[0]! + hex[0]!, 16),
        g: parseInt(hex[1]! + hex[1]!, 16),
        b: parseInt(hex[2]! + hex[2]!, 16),
        a: 255,
      };
    }
    if (hex.length === 6) {
      return {
        r: parseInt(hex.slice(0, 2), 16),
        g: parseInt(hex.slice(2, 4), 16),
        b: parseInt(hex.slice(4, 6), 16),
        a: 255,
      };
    }
    if (hex.length === 8) {
      return {
        r: parseInt(hex.slice(0, 2), 16),
        g: parseInt(hex.slice(2, 4), 16),
        b: parseInt(hex.slice(4, 6), 16),
        a: parseInt(hex.slice(6, 8), 16),
      };
    }
  }
  const m = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/i.exec(s);
  if (m) {
    return {
      r: Math.round(Number(m[1])),
      g: Math.round(Number(m[2])),
      b: Math.round(Number(m[3])),
      a: m[4] !== undefined ? Math.round(Number(m[4]) * 255) : 255,
    };
  }
  throw new Error(`Unsupported color string: "${input}"`);
}

function toAnimNum(val: NumberOrAnim | undefined, fallback: number, duration: number): AnimatedNumber {
  if (val === undefined) return anim.constant(fallback);
  if (typeof val === 'number') return anim.constant(val);
  if (typeof val === 'function') {
    const values = new Array<number>(duration);
    for (let f = 0; f < duration; f++) values[f] = val(f);
    return { kind: 'samples', values };
  }
  return val;
}

function toAnimColor(val: ColorOrAnim | undefined, fallback: ColorRgba): AnimatedColor {
  if (val === undefined) return { kind: 'solid', color: fallback };
  if (typeof val === 'object' && 'kind' in val) return val;
  return { kind: 'solid', color: parseColor(val) };
}

function toAnimStr(val: StringOrAnim | undefined, duration: number): AnimatedString {
  if (val === undefined) return { kind: 'static', value: '' };
  if (typeof val === 'string') return { kind: 'static', value: val };
  if (typeof val === 'function') {
    const values = new Array<string>(duration);
    for (let f = 0; f < duration; f++) values[f] = val(f);
    return { kind: 'samples', values };
  }
  return val;
}

export interface CommonLayerProps {
  id?: string;
  x?: NumberOrAnim;
  y?: NumberOrAnim;
  scaleX?: NumberOrAnim;
  scaleY?: NumberOrAnim;
  rotation?: NumberOrAnim;
  anchorX?: NumberOrAnim;
  anchorY?: NumberOrAnim;
  opacity?: NumberOrAnim;
  blendMode?: BlendMode;
  blur?: NumberOrAnim;
  shadow?: { offsetX?: number; offsetY?: number; blur: number; color: ColorInput };
  clip?: ClipSpec;
  cacheKey?: string;
}

export type FillInput =
  | ColorOrAnim
  | { linear: { x0: number; y0: number; x1: number; y1: number; stops: Array<[number, ColorInput]> } }
  | { radial: { cx: number; cy: number; radius: number; stops: Array<[number, ColorInput]> } }
  | { sweep: { cx: number; cy: number; stops: Array<[number, ColorInput]> } };

export interface StrokeInput {
  color: ColorOrAnim;
  width: NumberOrAnim;
  cap?: StrokeCap;
  join?: StrokeJoin;
  dash?: number[];
}

function toPaintFill(fill: FillInput | undefined): PaintFill | null {
  if (fill === undefined) return null;
  if (typeof fill === 'object' && 'linear' in fill) {
    const stops: GradientStop[] = fill.linear.stops.map(([offset, c]) => ({ offset, color: parseColor(c) }));
    return { kind: 'linear_gradient', x0: fill.linear.x0, y0: fill.linear.y0, x1: fill.linear.x1, y1: fill.linear.y1, stops };
  }
  if (typeof fill === 'object' && 'radial' in fill) {
    const stops: GradientStop[] = fill.radial.stops.map(([offset, c]) => ({ offset, color: parseColor(c) }));
    return { kind: 'radial_gradient', cx: fill.radial.cx, cy: fill.radial.cy, radius: fill.radial.radius, stops };
  }
  if (typeof fill === 'object' && 'sweep' in fill) {
    const stops: GradientStop[] = fill.sweep.stops.map(([offset, c]) => ({ offset, color: parseColor(c) }));
    return { kind: 'sweep_gradient', cx: fill.sweep.cx, cy: fill.sweep.cy, stops };
  }
  return { kind: 'solid', color: toAnimColor(fill, { r: 255, g: 255, b: 255, a: 255 }) };
}

function toStroke(s: StrokeInput | undefined, duration: number): StrokeSpec | null {
  if (!s) return null;
  return {
    color: toAnimColor(s.color, { r: 255, g: 255, b: 255, a: 255 }),
    width: toAnimNum(s.width, 1, duration),
    cap: s.cap ?? 'round',
    join: s.join ?? 'round',
    dash: s.dash ?? [],
  };
}

function toShadow(sh: CommonLayerProps['shadow']): DropShadowSpec | null {
  if (!sh) return null;
  return {
    offset_x: sh.offsetX ?? 0,
    offset_y: sh.offsetY ?? 0,
    blur: sh.blur,
    color: parseColor(sh.color),
  };
}

export class SequenceBuilder {
  private readonly layers: LayerNode[];
  private readonly from: number;
  private readonly duration: number;
  private readonly nextId: () => string;

  constructor(layers: LayerNode[], from: number, duration: number, nextId: () => string) {
    this.layers = layers;
    this.from = from;
    this.duration = duration;
    this.nextId = nextId;
  }

  private buildCommon(props: CommonLayerProps): Omit<LayerNode, 'kind'> {
    const transform: TransformSpec = {
      x: toAnimNum(props.x, 0, this.duration),
      y: toAnimNum(props.y, 0, this.duration),
      scale_x: toAnimNum(props.scaleX, 1, this.duration),
      scale_y: toAnimNum(props.scaleY, 1, this.duration),
      rotation_deg: toAnimNum(props.rotation, 0, this.duration),
      anchor_x: toAnimNum(props.anchorX, 0, this.duration),
      anchor_y: toAnimNum(props.anchorY, 0, this.duration),
      opacity: toAnimNum(props.opacity, 1, this.duration),
    };
    const filter: LayerFilter | null =
      props.blur !== undefined || props.shadow !== undefined
        ? { blur_sigma: toAnimNum(props.blur, 0, this.duration), shadow: toShadow(props.shadow) }
        : null;
    return {
      id: props.id ?? this.nextId(),
      from: this.from,
      duration: this.duration,
      visible: true,
      cache_key: props.cacheKey ?? null,
      transform,
      blend_mode: props.blendMode ?? 'src_over',
      filter,
      clip: props.clip ?? null,
    };
  }

  rect(
    props: CommonLayerProps & {
      width: NumberOrAnim;
      height: NumberOrAnim;
      radius?: NumberOrAnim;
      fill?: FillInput;
      stroke?: StrokeInput;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'rect',
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        radius: toAnimNum(props.radius, 0, this.duration),
        fill: toPaintFill(props.fill),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  circle(props: CommonLayerProps & { radius: NumberOrAnim; fill?: FillInput; stroke?: StrokeInput }): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'circle',
        radius: toAnimNum(props.radius, 0, this.duration),
        fill: toPaintFill(props.fill),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  polygon(
    props: CommonLayerProps & { points: Point2[]; closed?: boolean; fill?: FillInput; stroke?: StrokeInput },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'polygon',
        points: props.points,
        closed: props.closed ?? false,
        fill: toPaintFill(props.fill),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  path(props: CommonLayerProps & { d: string; fill?: FillInput; stroke?: StrokeInput }): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'path',
        d: props.d,
        fill: toPaintFill(props.fill),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  text(
    props: CommonLayerProps & {
      text?: StringOrAnim;
      runs?: Array<{
        text: StringOrAnim;
        fontFamily: string;
        fontSize: number;
        fontWeight?: number;
        color: ColorOrAnim;
        letterSpacing?: number;
        stroke?: StrokeInput;
      }>;
      maxWidth?: number;
      lineHeight?: number;
      fontFamily?: string;
      fontSize?: number;
      fontWeight?: number;
      color?: ColorOrAnim;
      align?: TextAlign;
      letterSpacing?: number;
      stroke?: StrokeInput;
      textShadow?: CommonLayerProps['shadow'];
      maxLines?: number;
    },
  ): this {
    const runs: TextRunSpec[] = (props.runs ?? []).map((r) => ({
      text: toAnimStr(r.text, this.duration),
      font_family: r.fontFamily,
      font_size: r.fontSize,
      font_weight: r.fontWeight ?? 400,
      color: toAnimColor(r.color, { r: 255, g: 255, b: 255, a: 255 }),
      letter_spacing: r.letterSpacing ?? 0,
      stroke: toStroke(r.stroke, this.duration),
    }));
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'text',
        text: toAnimStr(props.text, this.duration),
        runs,
        max_width: props.maxWidth ?? null,
        line_height: props.lineHeight ?? null,
        font_family: props.fontFamily ?? 'sans-serif',
        font_size: props.fontSize ?? 32,
        font_weight: props.fontWeight ?? 400,
        color: toAnimColor(props.color, { r: 255, g: 255, b: 255, a: 255 }),
        align: props.align ?? 'left',
        letter_spacing: props.letterSpacing ?? 0,
        stroke: toStroke(props.stroke, this.duration),
        shadow: toShadow(props.textShadow),
        max_lines: props.maxLines ?? null,
      },
    });
    return this;
  }

  image(
    props: CommonLayerProps & {
      assetId: string;
      width: NumberOrAnim;
      height: NumberOrAnim;
      fit?: FitMode;
      radius?: NumberOrAnim;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'image',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: toAnimNum(props.radius, 0, this.duration),
      },
    });
    return this;
  }

  video(
    props: CommonLayerProps & {
      assetId: string;
      width: NumberOrAnim;
      height: NumberOrAnim;
      fit?: FitMode;
      radius?: NumberOrAnim;
      trimStartSec?: number;
      playbackRate?: number;
      overflow?: VideoOverflow;
      includeAudio?: boolean;
      audioVolume?: number;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'video',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'cover',
        radius: toAnimNum(props.radius, 0, this.duration),
        trim_start_sec: props.trimStartSec ?? 0,
        playback_rate: props.playbackRate ?? 1,
        overflow: props.overflow ?? 'hold',
        include_audio: props.includeAudio ?? false,
        audio_volume: props.audioVolume ?? 1,
      },
    });
    return this;
  }

  group(props: CommonLayerProps, buildChildren: (childSeq: SequenceBuilder) => void): this {
    const children: LayerNode[] = [];
    buildChildren(new SequenceBuilder(children, this.from, this.duration, this.nextId));
    this.layers.push({
      ...this.buildCommon(props),
      kind: { type: 'group', children },
    });
    return this;
  }
}

export class Composition {
  private readonly doc: SceneDocument;
  private readonly runtimePath?: string;
  private readonly session?: FramexSession;
  private layerSeq = 0;

  constructor(spec: {
    id: string;
    width: number;
    height: number;
    fps: number;
    totalFrames: number;
    background?: ColorInput | null;
    runtimePath?: string;
    session?: FramexSession;
  }) {
    this.runtimePath = spec.runtimePath;
    this.session = spec.session;
    this.doc = {
      id: spec.id,
      width: spec.width,
      height: spec.height,
      fps: spec.fps,
      total_frames: spec.totalFrames,
      background:
        spec.background === undefined || spec.background === null ? null : parseColor(spec.background),
      fonts: [],
      images: [],
      videos: [],
      audio_tracks: [],
      frame_keys: null,
      layers: [],
    };
  }

  background(color: ColorInput | null): this {
    this.doc.background = color === null ? null : parseColor(color);
    return this;
  }

  font(family: string, filePath: string): this {
    this.doc.fonts.push({ family, path: path.resolve(filePath) });
    return this;
  }

  image(id: string, filePath: string): this {
    this.doc.images.push({ id, path: path.resolve(filePath) });
    return this;
  }

  video(id: string, filePath: string): this {
    this.doc.videos.push({ id, path: path.resolve(filePath) });
    return this;
  }

  audio(track: {
    path: string;
    startFrame?: number;
    volume?: number;
    trimStartSec?: number;
    durationSec?: number;
    fadeInSec?: number;
    fadeOutSec?: number;
    playbackRate?: number;
    loopAudio?: boolean;
  }): this {
    const t: AudioTrack = {
      path: path.resolve(track.path),
      start_frame: track.startFrame ?? 0,
      volume: track.volume ?? 1,
      trim_start_sec: track.trimStartSec ?? 0,
      duration_sec: track.durationSec ?? null,
      fade_in_sec: track.fadeInSec ?? 0,
      fade_out_sec: track.fadeOutSec ?? 0,
      playback_rate: track.playbackRate ?? 1,
      loop_audio: track.loopAudio ?? false,
    };
    this.doc.audio_tracks.push(t);
    return this;
  }

  frameKeys(fnOrList: ((frame: number) => string | null) | Array<string | null>): this {
    if (typeof fnOrList === 'function') {
      const keys = new Array<string | null>(this.doc.total_frames);
      for (let f = 0; f < this.doc.total_frames; f++) keys[f] = fnOrList(f);
      this.doc.frame_keys = keys;
    } else {
      this.doc.frame_keys = fnOrList;
    }
    return this;
  }

  sequence(from: number, duration: number, build: (seq: SequenceBuilder) => void): this {
    const seq = new SequenceBuilder(this.doc.layers, from, duration, () => `layer_${++this.layerSeq}`);
    build(seq);
    return this;
  }

  toSceneDocument(): SceneDocument {
    return this.doc;
  }

  async validate(opts: { session?: FramexSession } = {}): Promise<{ valid: boolean; diagnostics: unknown[] }> {
    return invokeRuntime(
      { op: 'validate', scene: this.doc },
      { runtimePath: this.runtimePath, session: opts.session ?? this.session },
    );
  }

  async still(
    outputPath: string,
    opts: { frame?: number; scale?: number; backend?: BackendPreference; session?: FramexSession } = {},
  ): Promise<StillResult> {
    return invokeRuntime<StillResult>(
      {
        op: 'still',
        scene: this.doc,
        frame: opts.frame ?? 0,
        scale: opts.scale ?? 1,
        backend: opts.backend ?? 'auto',
        output_path: path.resolve(outputPath),
      },
      { runtimePath: this.runtimePath, session: opts.session ?? this.session },
    );
  }

  async grid(
    outputPath: string,
    frames: number[],
    opts: {
      cols?: number;
      tileWidth?: number;
      tileHeight?: number;
      padding?: number;
      background?: ColorInput;
      backend?: BackendPreference;
      session?: FramexSession;
    } = {},
  ): Promise<GridResult> {
    return invokeRuntime<GridResult>(
      {
        op: 'grid',
        scene: this.doc,
        frames,
        cols: opts.cols ?? 4,
        tile_width: opts.tileWidth ?? null,
        tile_height: opts.tileHeight ?? null,
        padding: opts.padding ?? 16,
        background: parseColor(opts.background ?? '#1A1A1A'),
        backend: opts.backend ?? 'auto',
        output_path: path.resolve(outputPath),
      },
      { runtimePath: this.runtimePath, session: opts.session ?? this.session },
    );
  }

  async render(
    opts: {
      scale?: number;
      startFrame?: number;
      endFrame?: number;
      backend?: BackendPreference;
      workers?: number;
      chunks?: number;
      muted?: boolean;
      cacheBudgetMb?: number;
      session?: FramexSession;
      outputs: Array<{
        path: string;
        codec?: OutputSpec['codec'];
        encoder?: OutputSpec['encoder'];
        alpha?: boolean;
        width?: number;
        height?: number;
        crop?: OutputSpec['crop'];
        bitrate?: number;
        crf?: number;
        gop?: number;
        preset?: string;
        audioBitrate?: number;
        audioSampleRate?: number;
      }>;
    },
    onProgress?: (ev: ProgressEvent) => void,
  ): Promise<RenderResult> {
    const renderOptions: RenderOptions = {
      scale: opts.scale ?? 1,
      start_frame: opts.startFrame ?? null,
      end_frame: opts.endFrame ?? null,
      backend: opts.backend ?? 'auto',
      workers: opts.workers ?? null,
      chunks: opts.chunks ?? null,
      muted: opts.muted ?? false,
      cache_budget_mb: opts.cacheBudgetMb ?? null,
      outputs: opts.outputs.map((o) => ({
        output_path: path.resolve(o.path),
        codec: o.codec ?? 'h264',
        encoder: o.encoder ?? { mode: 'auto' },
        alpha: o.alpha ?? false,
        width: o.width ?? null,
        height: o.height ?? null,
        crop: o.crop ?? null,
        bitrate: o.bitrate ?? null,
        crf: o.crf ?? null,
        gop: o.gop ?? null,
        preset: o.preset ?? null,
        audio_bitrate: o.audioBitrate ?? null,
        audio_sample_rate: o.audioSampleRate ?? null,
      })),
    };
    return invokeRuntime<RenderResult>(
      { op: 'render', scene: this.doc, options: renderOptions },
      { runtimePath: this.runtimePath, session: opts.session ?? this.session, onProgress },
    );
  }
}

export async function probe(opts?: string | { runtimePath?: string; session?: FramexSession }): Promise<HostProbeReport> {
  if (typeof opts === 'string') {
    return invokeRuntime<HostProbeReport>({ op: 'probe' }, { runtimePath: opts });
  }
  return invokeRuntime<HostProbeReport>({ op: 'probe' }, opts ?? {});
}
