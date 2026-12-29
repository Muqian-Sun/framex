/**
 * Ergonomic TypeScript SDK authoring layer: Composition, SequenceBuilder, color parsing,
 * declarative animations (`anim.*`), and SDK-sampled dynamic curves.
 */

import path from 'node:path';
import {
  FramexError,
  FramexSession,
  _invokeEngine,
  _resolveEngineBinary,
  _startPreview,
  type InvokeOptions,
} from './runtime.js';
import {
  emitAudioVisualizerPreset,
  emitCaptionsPreset,
  emitChartPreset,
  emitCodeBlockPreset,
  type AudioVisualizerPresetInput,
  type CaptionsPresetInput,
  type ChartPresetInput,
  type CodeBlockPresetInput,
} from './presets.js';
import type {
  AnimatedColor,
  AnimatedNumber,
  AnimatedPoint2,
  AnimatedPoint3,
  AnimatedString,
  AudioAnalysisReport,
  AudioTrack,
  BackendPreference,
  BlendMode,
  CameraSpec,
  ClipSpec,
  ColorAdjustSpec,
  ColorInput,
  ColorOrAnim,
  ColorRgba,
  CornerPinSpec,
  CornerRadiiSpec,
  Diagnostic,
  DoctorCheckItem,
  DoctorReport,
  DropShadowSpec,
  EasingSpec,
  Extrapolation,
  FitMode,
  FitTextResult,
  FlexDirection,
  FlexWrap,
  GradientStop,
  GridLineSpec,
  GridPlacementSpec,
  GridResult,
  HighlightedCode,
  HostProbeReport,
  ImageDiffReport,
  ImageTileMode,
  LayerFilter,
  LayerNode,
  LayoutAlignContent,
  LayoutAlignItems,
  LayoutEdges,
  LayoutInspectResult,
  LayoutItemSpec,
  LayoutLength,
  LayoutPosition,
  LayoutTrack,
  LayoutTrackMax,
  LayoutTrackMin,
  Light25dSpec,
  MatteMode,
  MatteSpec,
  MediaInfo,
  MeshWarpMode,
  MotionBlurSpec,
  MotionPathSpec,
  NumberOrAnim,
  OutlineFilterSpec,
  OutputSpec,
  PaintFill,
  ParsedCaptions,
  Point2,
  PreviewHandle,
  ProgressEvent,
  RenderOptions,
  RenderResult,
  SceneDocument,
  ShaderUniformValue,
  SkslShaderSpec,
  SourceRectSpec,
  SpringConfig,
  SpriteSheetSpec,
  StillBytesResult,
  StillResult,
  StringOrAnim,
  StrokeCap,
  StrokeJoin,
  StrokeSpec,
  TextAlign,
  TextDecoration,
  TextMetrics,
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

function clampByteChannel(v: number): number {
  if (!Number.isFinite(v)) {
    throw new Error(`Invalid color component: ${v}`);
  }
  return Math.max(0, Math.min(255, Math.round(v)));
}

export function parseColor(input: ColorInput): ColorRgba {
  if (typeof input !== 'string') {
    return {
      r: clampByteChannel(input.r),
      g: clampByteChannel(input.g),
      b: clampByteChannel(input.b),
      a: clampByteChannel(input.a),
    };
  }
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
  const m = /^rgba?\(\s*([-+]?[\d.]+)\s*,\s*([-+]?[\d.]+)\s*,\s*([-+]?[\d.]+)(?:\s*,\s*([-+]?[\d.]+))?\s*\)$/i.exec(s);
  if (m) {
    const alphaRaw = m[4] !== undefined ? Number(m[4]) : 1;
    if (!Number.isFinite(alphaRaw)) {
      throw new Error(`Unsupported color string: "${input}"`);
    }
    return {
      r: clampByteChannel(Number(m[1])),
      g: clampByteChannel(Number(m[2])),
      b: clampByteChannel(Number(m[3])),
      a: clampByteChannel(Math.max(0, Math.min(1, alphaRaw)) * 255),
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

export type Point2Input =
  | { x: NumberOrAnim; y: NumberOrAnim }
  | [NumberOrAnim, NumberOrAnim];

export interface CornerPinInput {
  src?: [Point2, Point2, Point2, Point2];
  dst: [Point2Input, Point2Input, Point2Input, Point2Input];
}

export interface MotionPathInput {
  d: StringOrAnim;
  progress: NumberOrAnim;
  autoRotate?: boolean;
  rotationOffset?: number;
}

export type RadiusInput =
  | NumberOrAnim
  | [NumberOrAnim, NumberOrAnim, NumberOrAnim, NumberOrAnim]
  | {
      topLeft?: NumberOrAnim;
      topRight?: NumberOrAnim;
      bottomRight?: NumberOrAnim;
      bottomLeft?: NumberOrAnim;
    };

export type TransitionDirection = 'from_left' | 'from_right' | 'from_top' | 'from_bottom';

export type TransitionSpec =
  | { kind: 'none'; duration: number }
  | { kind: 'fade'; duration: number; easing?: EasingSpec; fadeOutExiting?: boolean }
  | { kind: 'slide'; duration: number; direction: TransitionDirection; easing?: EasingSpec }
  | { kind: 'wipe'; duration: number; direction: TransitionDirection; easing?: EasingSpec }
  | {
      kind: 'flip';
      duration: number;
      direction: TransitionDirection;
      easing?: EasingSpec;
      perspective?: number;
    }
  | { kind: 'clock_wipe'; duration: number; easing?: EasingSpec; startAngleDeg?: number }
  | { kind: 'zoom'; duration: number; easing?: EasingSpec; scale?: number };

export const Transition = {
  none: (duration = 0): TransitionSpec => ({ kind: 'none', duration }),
  fade: (
    duration: number,
    opts: { easing?: EasingSpec; fadeOutExiting?: boolean } = {},
  ): TransitionSpec => ({
    kind: 'fade',
    duration,
    easing: opts.easing ?? Easing.cubicInOut,
    fadeOutExiting: opts.fadeOutExiting ?? false,
  }),
  slide: (
    duration: number,
    direction: TransitionDirection = 'from_right',
    opts: { easing?: EasingSpec } = {},
  ): TransitionSpec => ({
    kind: 'slide',
    duration,
    direction,
    easing: opts.easing ?? Easing.cubicInOut,
  }),
  wipe: (
    duration: number,
    direction: TransitionDirection = 'from_left',
    opts: { easing?: EasingSpec } = {},
  ): TransitionSpec => ({
    kind: 'wipe',
    duration,
    direction,
    easing: opts.easing ?? Easing.cubicInOut,
  }),
  flip: (
    duration: number,
    direction: TransitionDirection = 'from_right',
    opts: { easing?: EasingSpec; perspective?: number } = {},
  ): TransitionSpec => ({
    kind: 'flip',
    duration,
    direction,
    easing: opts.easing ?? Easing.cubicInOut,
    perspective: opts.perspective,
  }),
  clockWipe: (
    duration: number,
    opts: { easing?: EasingSpec; startAngleDeg?: number } = {},
  ): TransitionSpec => ({
    kind: 'clock_wipe',
    duration,
    easing: opts.easing ?? Easing.cubicInOut,
    startAngleDeg: opts.startAngleDeg ?? -90,
  }),
  zoom: (
    duration: number,
    opts: { easing?: EasingSpec; scale?: number } = {},
  ): TransitionSpec => ({
    kind: 'zoom',
    duration,
    easing: opts.easing ?? Easing.cubicInOut,
    scale: opts.scale ?? 1.15,
  }),
};

export interface SceneAudioInput {
  path: string;
  volume?: NumberOrAnim;
  pan?: NumberOrAnim;
  lowpassHz?: NumberOrAnim;
  highpassHz?: NumberOrAnim;
  filterQ?: number;
  trimStartSec?: number;
  durationSec?: number;
  fadeInSec?: number;
  fadeOutSec?: number;
  playbackRate?: number;
  loopAudio?: boolean;
}

export interface SeriesSceneInput {
  id?: string;
  duration: number;
  offset?: number;
  audio?: SceneAudioInput | SceneAudioInput[];
  build: (seq: SequenceBuilder) => void;
}

export interface TransitionSeriesSceneInput {
  id?: string;
  duration: number;
  audio?: SceneAudioInput | SceneAudioInput[];
  /** Optional transition applied between this scene and the following scene. */
  transition?: TransitionSpec;
  build: (seq: SequenceBuilder) => void;
}

export interface ShadowInput {
  offsetX?: NumberOrAnim;
  offsetY?: NumberOrAnim;
  blur: NumberOrAnim;
  color: ColorOrAnim;
}

export interface ColorAdjustInput {
  brightness?: NumberOrAnim;
  contrast?: NumberOrAnim;
  saturation?: NumberOrAnim;
  hueRotate?: NumberOrAnim;
  exposure?: NumberOrAnim;
  matrix?: number[];
}

export interface OutlineInput {
  width: NumberOrAnim;
  color: ColorOrAnim;
  blur?: NumberOrAnim;
}

export type ShaderUniformInput =
  | NumberOrAnim
  | [NumberOrAnim, NumberOrAnim]
  | [NumberOrAnim, NumberOrAnim, NumberOrAnim]
  | [NumberOrAnim, NumberOrAnim, NumberOrAnim, NumberOrAnim]
  | { color: ColorOrAnim }
  | { int: number }
  | ShaderUniformValue;

export interface SkslShaderInput {
  sksl: string;
  childName?: string;
  sampleRadius?: number;
  uniforms?: Record<string, ShaderUniformInput>;
  imageUniforms?: Record<string, string>;
}

export type ClipInput =
  | {
      kind: 'rect';
      x?: NumberOrAnim;
      y?: NumberOrAnim;
      width: NumberOrAnim;
      height: NumberOrAnim;
      radius?: RadiusInput;
      invert?: boolean;
    }
  | {
      kind: 'circle';
      cx?: NumberOrAnim;
      cy?: NumberOrAnim;
      radius: NumberOrAnim;
      invert?: boolean;
    }
  | { kind: 'svg_path'; d: StringOrAnim; invert?: boolean };

export type MatteInput =
  | { mode?: MatteMode; build: (matteSeq: SequenceBuilder) => void }
  | { mode?: MatteMode; layer: LayerNode };

export interface SourceRectInput {
  x?: NumberOrAnim;
  y?: NumberOrAnim;
  width: NumberOrAnim;
  height: NumberOrAnim;
}

export interface SpriteSheetInput {
  cols: number;
  rows: number;
  cellIndex: NumberOrAnim;
}

export interface MotionBlurInput {
  samples?: number;
  shutterAngle?: number;
  shutterPhase?: number;
}

export type Point3Input =
  | { x: NumberOrAnim; y: NumberOrAnim; z: NumberOrAnim }
  | [NumberOrAnim, NumberOrAnim, NumberOrAnim];

export interface CameraInput {
  x?: NumberOrAnim;
  y?: NumberOrAnim;
  z?: NumberOrAnim;
  zoom?: NumberOrAnim;
  rotation?: NumberOrAnim;
  rotateX?: NumberOrAnim;
  rotateY?: NumberOrAnim;
  perspective?: NumberOrAnim;
  pivotX?: NumberOrAnim;
  pivotY?: NumberOrAnim;
  lookAt?: Point3Input;
  fov?: NumberOrAnim;
  focusZ?: NumberOrAnim;
  focusDistance?: NumberOrAnim;
  aperture?: NumberOrAnim;
  maxDofBlur?: number;
}

export interface Light25dInput {
  direction?: Point3Input;
  ambient?: NumberOrAnim;
  diffuse?: NumberOrAnim;
  specular?: NumberOrAnim;
  shininess?: NumberOrAnim;
  color?: ColorOrAnim;
}

export type MeshWarpInput =
  | {
      mode: 'coons_patch';
      cubics: [
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
        Point2Input,
      ];
      colors?: [ColorOrAnim, ColorOrAnim, ColorOrAnim, ColorOrAnim];
      texCoords?: [Point2, Point2, Point2, Point2];
    }
  | {
      mode: 'grid';
      cols: number;
      rows: number;
      points: Point2Input[];
      colors?: ColorOrAnim[];
    };

export type LayoutLengthInput =
  | NumberOrAnim
  | 'auto'
  | `${number}%`
  | `${number}px`
  | LayoutLength;

export type LayoutEdgesInput =
  | LayoutLengthInput
  | [LayoutLengthInput, LayoutLengthInput]
  | [LayoutLengthInput, LayoutLengthInput, LayoutLengthInput, LayoutLengthInput]
  | {
      all?: LayoutLengthInput;
      x?: LayoutLengthInput;
      y?: LayoutLengthInput;
      top?: LayoutLengthInput;
      right?: LayoutLengthInput;
      bottom?: LayoutLengthInput;
      left?: LayoutLengthInput;
    };

export type LayoutTrackInput = number | string | LayoutTrack;
export type GridLineInput = number | string | GridLineSpec;

export interface LayoutItemInput {
  width?: LayoutLengthInput;
  height?: LayoutLengthInput;
  minWidth?: LayoutLengthInput;
  maxWidth?: LayoutLengthInput;
  minHeight?: LayoutLengthInput;
  maxHeight?: LayoutLengthInput;
  margin?: LayoutEdgesInput;
  flexGrow?: number;
  flexShrink?: number;
  flexBasis?: LayoutLengthInput;
  alignSelf?: LayoutAlignItems;
  justifySelf?: LayoutAlignItems;
  position?: LayoutPosition;
  inset?: LayoutEdgesInput;
  aspectRatio?: number;
  gridColumn?: GridLineInput;
  gridRow?: GridLineInput;
}

export interface CommonLayerProps {
  id?: string;
  x?: NumberOrAnim;
  y?: NumberOrAnim;
  z?: NumberOrAnim;
  scaleX?: NumberOrAnim;
  scaleY?: NumberOrAnim;
  skewX?: NumberOrAnim;
  skewY?: NumberOrAnim;
  rotation?: NumberOrAnim;
  rotateX?: NumberOrAnim;
  rotateY?: NumberOrAnim;
  perspective?: NumberOrAnim;
  anchorX?: NumberOrAnim;
  anchorY?: NumberOrAnim;
  anchorZ?: NumberOrAnim;
  opacity?: NumberOrAnim;
  backfaceCulling?: boolean;
  receiveLight?: boolean;
  layout?: LayoutItemInput;
  cornerPin?: CornerPinInput;
  motionPath?: MotionPathInput;
  blendMode?: BlendMode;
  blur?: NumberOrAnim;
  backdropBlur?: NumberOrAnim;
  shadow?: ShadowInput;
  colorAdjust?: ColorAdjustInput;
  outline?: OutlineInput;
  shader?: SkslShaderInput;
  clip?: ClipInput;
  matte?: MatteInput;
  motionBlur?: MotionBlurInput | boolean;
  cacheKey?: string;
}

export type FillInput =
  | ColorOrAnim
  | {
      linear: {
        x0: NumberOrAnim;
        y0: NumberOrAnim;
        x1: NumberOrAnim;
        y1: NumberOrAnim;
        stops: Array<[NumberOrAnim, ColorOrAnim]>;
      };
    }
  | {
      radial: {
        cx: NumberOrAnim;
        cy: NumberOrAnim;
        radius: NumberOrAnim;
        stops: Array<[NumberOrAnim, ColorOrAnim]>;
      };
    }
  | {
      sweep: {
        cx: NumberOrAnim;
        cy: NumberOrAnim;
        stops: Array<[NumberOrAnim, ColorOrAnim]>;
      };
    }
  | {
      image: {
        assetId: string;
        tileX?: ImageTileMode;
        tileY?: ImageTileMode;
        scaleX?: NumberOrAnim;
        scaleY?: NumberOrAnim;
        offsetX?: NumberOrAnim;
        offsetY?: NumberOrAnim;
        rotation?: NumberOrAnim;
      };
    }
  | { sksl: SkslShaderInput };

export interface StrokeInput {
  color?: ColorOrAnim;
  fill?: FillInput;
  width: NumberOrAnim;
  cap?: StrokeCap;
  join?: StrokeJoin;
  dash?: number[];
  dashOffset?: NumberOrAnim;
}

function toAnimPoint(pt: Point2Input, duration: number): AnimatedPoint2 {
  if (Array.isArray(pt)) {
    return { x: toAnimNum(pt[0], 0, duration), y: toAnimNum(pt[1], 0, duration) };
  }
  return { x: toAnimNum(pt.x, 0, duration), y: toAnimNum(pt.y, 0, duration) };
}

function toAnimPoint3(pt: Point3Input | undefined, fallback: [number, number, number], duration: number): AnimatedPoint3 {
  if (pt === undefined) {
    return {
      x: anim.constant(fallback[0]),
      y: anim.constant(fallback[1]),
      z: anim.constant(fallback[2]),
    };
  }
  if (Array.isArray(pt)) {
    return {
      x: toAnimNum(pt[0], fallback[0], duration),
      y: toAnimNum(pt[1], fallback[1], duration),
      z: toAnimNum(pt[2], fallback[2], duration),
    };
  }
  return {
    x: toAnimNum(pt.x, fallback[0], duration),
    y: toAnimNum(pt.y, fallback[1], duration),
    z: toAnimNum(pt.z, fallback[2], duration),
  };
}

function toCornerPin(cp: CornerPinInput | undefined, duration: number): CornerPinSpec | null {
  if (!cp) return null;
  return {
    src: cp.src ?? null,
    dst: [
      toAnimPoint(cp.dst[0], duration),
      toAnimPoint(cp.dst[1], duration),
      toAnimPoint(cp.dst[2], duration),
      toAnimPoint(cp.dst[3], duration),
    ],
  };
}

function toMotionPath(mp: MotionPathInput | undefined, duration: number): MotionPathSpec | null {
  if (!mp) return null;
  return {
    d: toAnimStr(mp.d, duration),
    progress: toAnimNum(mp.progress, 0, duration),
    auto_rotate: mp.autoRotate ?? true,
    rotation_offset_deg: mp.rotationOffset ?? 0,
  };
}

function splitRadius(
  val: RadiusInput | undefined,
  duration: number,
): { radius: AnimatedNumber; corner_radii: CornerRadiiSpec | null } {
  if (val === undefined) {
    return { radius: anim.constant(0), corner_radii: null };
  }
  if (Array.isArray(val)) {
    return {
      radius: anim.constant(0),
      corner_radii: {
        top_left: toAnimNum(val[0], 0, duration),
        top_right: toAnimNum(val[1], 0, duration),
        bottom_right: toAnimNum(val[2], 0, duration),
        bottom_left: toAnimNum(val[3], 0, duration),
      },
    };
  }
  if (typeof val === 'object' && val !== null && !('kind' in val)) {
    const obj = val as {
      topLeft?: NumberOrAnim;
      topRight?: NumberOrAnim;
      bottomRight?: NumberOrAnim;
      bottomLeft?: NumberOrAnim;
    };
    return {
      radius: anim.constant(0),
      corner_radii: {
        top_left: toAnimNum(obj.topLeft, 0, duration),
        top_right: toAnimNum(obj.topRight, 0, duration),
        bottom_right: toAnimNum(obj.bottomRight, 0, duration),
        bottom_left: toAnimNum(obj.bottomLeft, 0, duration),
      },
    };
  }
  return { radius: toAnimNum(val as NumberOrAnim, 0, duration), corner_radii: null };
}

function evalEasingLocal(easing: EasingSpec | undefined, rawT: number): number {
  const t = Math.max(0, Math.min(1, rawT));
  const e = easing ?? Easing.linear;
  switch (e.type) {
    case 'linear':
      return t;
    case 'quad_in':
      return t * t;
    case 'quad_out':
      return 1 - (1 - t) * (1 - t);
    case 'quad_in_out':
      return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    case 'cubic_in':
      return t * t * t;
    case 'cubic_out':
      return 1 - Math.pow(1 - t, 3);
    case 'cubic_in_out':
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    case 'expo_out':
      return t >= 1 ? 1 : 1 - Math.pow(2, -10 * t);
    case 'back_out': {
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
    }
    case 'cubic_bezier': {
      const sampleX = (u: number) =>
        3 * (1 - u) * (1 - u) * u * e.x1 + 3 * (1 - u) * u * u * e.x2 + u * u * u;
      const sampleY = (u: number) =>
        3 * (1 - u) * (1 - u) * u * e.y1 + 3 * (1 - u) * u * u * e.y2 + u * u * u;
      let lo = 0;
      let hi = 1;
      for (let i = 0; i < 20; i++) {
        const mid = 0.5 * (lo + hi);
        if (sampleX(mid) < t) lo = mid;
        else hi = mid;
      }
      return sampleY(0.5 * (lo + hi));
    }
  }
}

function buildClockWipePaths(
  width: number,
  height: number,
  sceneDuration: number,
  transDuration: number,
  easing: EasingSpec | undefined,
  startAngleDeg: number,
): AnimatedString {
  const cx = width * 0.5;
  const cy = height * 0.5;
  const radius = Math.hypot(width, height);
  const startRad = (startAngleDeg * Math.PI) / 180;
  const fullRect = `M 0 0 L ${width} 0 L ${width} ${height} L 0 ${height} Z`;
  const emptyPath = `M ${cx.toFixed(2)} ${cy.toFixed(2)} Z`;
  const samples = new Array<string>(sceneDuration);
  for (let f = 0; f < sceneDuration; f++) {
    if (f >= transDuration || transDuration <= 0) {
      samples[f] = fullRect;
      continue;
    }
    const p = evalEasingLocal(easing, f / transDuration);
    if (p <= 1e-4) {
      samples[f] = emptyPath;
    } else if (p >= 1 - 1e-4) {
      samples[f] = fullRect;
    } else {
      const theta = p * Math.PI * 2;
      const sx = cx + radius * Math.cos(startRad);
      const sy = cy + radius * Math.sin(startRad);
      const ex = cx + radius * Math.cos(startRad + theta);
      const ey = cy + radius * Math.sin(startRad + theta);
      const largeArc = p > 0.5 ? 1 : 0;
      samples[f] =
        `M ${cx.toFixed(2)} ${cy.toFixed(2)} ` +
        `L ${sx.toFixed(2)} ${sy.toFixed(2)} ` +
        `A ${radius.toFixed(2)} ${radius.toFixed(2)} 0 ${largeArc} 1 ${ex.toFixed(2)} ${ey.toFixed(2)} Z`;
    }
  }
  return { kind: 'samples', values: samples };
}

function toShaderUniform(val: ShaderUniformInput, duration: number): ShaderUniformValue {
  if (Array.isArray(val)) {
    if (val.length === 2) {
      return { type: 'vec2', x: toAnimNum(val[0], 0, duration), y: toAnimNum(val[1], 0, duration) };
    }
    if (val.length === 3) {
      return {
        type: 'vec3',
        x: toAnimNum(val[0], 0, duration),
        y: toAnimNum(val[1], 0, duration),
        z: toAnimNum(val[2], 0, duration),
      };
    }
    return {
      type: 'vec4',
      x: toAnimNum(val[0], 0, duration),
      y: toAnimNum(val[1], 0, duration),
      z: toAnimNum(val[2], 0, duration),
      w: toAnimNum(val[3], 0, duration),
    };
  }
  if (typeof val === 'object' && val !== null) {
    if ('type' in val) return val as ShaderUniformValue;
    if ('color' in val) {
      return {
        type: 'color',
        value: toAnimColor((val as { color: ColorOrAnim }).color, { r: 255, g: 255, b: 255, a: 255 }),
      };
    }
    if ('int' in val) {
      return { type: 'int', value: Math.trunc((val as { int: number }).int) };
    }
  }
  return { type: 'float', value: toAnimNum(val as NumberOrAnim, 0, duration) };
}

function toSkslShader(spec: SkslShaderInput | undefined, duration: number): SkslShaderSpec | null {
  if (!spec) return null;
  const uniforms: Record<string, ShaderUniformValue> = {};
  if (spec.uniforms) {
    for (const [k, v] of Object.entries(spec.uniforms)) {
      uniforms[k] = toShaderUniform(v, duration);
    }
  }
  return {
    sksl: spec.sksl,
    child_name: spec.childName ?? 'image',
    sample_radius: spec.sampleRadius ?? 0,
    uniforms,
    image_uniforms: spec.imageUniforms ?? {},
  };
}

function toColorAdjust(ca: ColorAdjustInput | undefined, duration: number): ColorAdjustSpec | null {
  if (!ca) return null;
  return {
    brightness: toAnimNum(ca.brightness, 0, duration),
    contrast: toAnimNum(ca.contrast, 1, duration),
    saturation: toAnimNum(ca.saturation, 1, duration),
    hue_rotate_deg: toAnimNum(ca.hueRotate, 0, duration),
    exposure: toAnimNum(ca.exposure, 0, duration),
    matrix: ca.matrix ?? null,
  };
}

function toOutline(ol: OutlineInput | undefined, duration: number): OutlineFilterSpec | null {
  if (!ol) return null;
  return {
    width: toAnimNum(ol.width, 0, duration),
    color: toAnimColor(ol.color, { r: 255, g: 255, b: 255, a: 255 }),
    blur: toAnimNum(ol.blur, 0, duration),
  };
}

function toClip(clip: ClipInput | undefined, duration: number): ClipSpec | null {
  if (!clip) return null;
  if (clip.kind === 'rect') {
    const r = splitRadius(clip.radius, duration);
    return {
      kind: 'rect',
      x: toAnimNum(clip.x, 0, duration),
      y: toAnimNum(clip.y, 0, duration),
      width: toAnimNum(clip.width, 0, duration),
      height: toAnimNum(clip.height, 0, duration),
      radius: r.radius,
      corner_radii: r.corner_radii,
      invert: clip.invert ?? false,
    };
  }
  if (clip.kind === 'circle') {
    return {
      kind: 'circle',
      cx: toAnimNum(clip.cx, 0, duration),
      cy: toAnimNum(clip.cy, 0, duration),
      radius: toAnimNum(clip.radius, 0, duration),
      invert: clip.invert ?? false,
    };
  }
  return {
    kind: 'svg_path',
    d: toAnimStr(clip.d, duration),
    invert: clip.invert ?? false,
  };
}

function toSourceRect(src: SourceRectInput | undefined, duration: number): SourceRectSpec | null {
  if (!src) return null;
  return {
    x: toAnimNum(src.x, 0, duration),
    y: toAnimNum(src.y, 0, duration),
    width: toAnimNum(src.width, 0, duration),
    height: toAnimNum(src.height, 0, duration),
  };
}

function toSpriteSheet(ss: SpriteSheetInput | undefined, duration: number): SpriteSheetSpec | null {
  if (!ss) return null;
  return {
    cols: ss.cols,
    rows: ss.rows,
    cell_index: toAnimNum(ss.cellIndex, 0, duration),
  };
}

function toPaintFill(fill: FillInput | undefined, duration: number): PaintFill | null {
  if (fill === undefined) return null;
  if (typeof fill === 'object' && fill !== null) {
    if ('linear' in fill) {
      const stops: GradientStop[] = fill.linear.stops.map(([offset, c]) => ({
        offset: toAnimNum(offset, 0, duration),
        color: toAnimColor(c, { r: 255, g: 255, b: 255, a: 255 }),
      }));
      return {
        kind: 'linear_gradient',
        x0: toAnimNum(fill.linear.x0, 0, duration),
        y0: toAnimNum(fill.linear.y0, 0, duration),
        x1: toAnimNum(fill.linear.x1, 0, duration),
        y1: toAnimNum(fill.linear.y1, 0, duration),
        stops,
      };
    }
    if ('radial' in fill) {
      const stops: GradientStop[] = fill.radial.stops.map(([offset, c]) => ({
        offset: toAnimNum(offset, 0, duration),
        color: toAnimColor(c, { r: 255, g: 255, b: 255, a: 255 }),
      }));
      return {
        kind: 'radial_gradient',
        cx: toAnimNum(fill.radial.cx, 0, duration),
        cy: toAnimNum(fill.radial.cy, 0, duration),
        radius: toAnimNum(fill.radial.radius, 0, duration),
        stops,
      };
    }
    if ('sweep' in fill) {
      const stops: GradientStop[] = fill.sweep.stops.map(([offset, c]) => ({
        offset: toAnimNum(offset, 0, duration),
        color: toAnimColor(c, { r: 255, g: 255, b: 255, a: 255 }),
      }));
      return {
        kind: 'sweep_gradient',
        cx: toAnimNum(fill.sweep.cx, 0, duration),
        cy: toAnimNum(fill.sweep.cy, 0, duration),
        stops,
      };
    }
    if ('image' in fill) {
      const im = fill.image;
      return {
        kind: 'image_pattern',
        asset_id: im.assetId,
        tile_x: im.tileX ?? 'repeat',
        tile_y: im.tileY ?? 'repeat',
        scale_x: toAnimNum(im.scaleX, 1, duration),
        scale_y: toAnimNum(im.scaleY, 1, duration),
        offset_x: toAnimNum(im.offsetX, 0, duration),
        offset_y: toAnimNum(im.offsetY, 0, duration),
        rotation_deg: toAnimNum(im.rotation, 0, duration),
      };
    }
    if ('sksl' in fill) {
      const spec = toSkslShader(fill.sksl, duration)!;
      return { kind: 'sksl', ...spec };
    }
  }
  return { kind: 'solid', color: toAnimColor(fill as ColorOrAnim, { r: 255, g: 255, b: 255, a: 255 }) };
}

function toStroke(s: StrokeInput | undefined, duration: number): StrokeSpec | null {
  if (!s) return null;
  return {
    color: toAnimColor(s.color, { r: 255, g: 255, b: 255, a: 255 }),
    fill: toPaintFill(s.fill, duration),
    width: toAnimNum(s.width, 1, duration),
    cap: s.cap ?? 'round',
    join: s.join ?? 'round',
    dash: s.dash ?? [],
    dash_offset: toAnimNum(s.dashOffset, 0, duration),
  };
}

function toShadow(sh: ShadowInput | undefined, duration: number): DropShadowSpec | null {
  if (!sh) return null;
  return {
    offset_x: toAnimNum(sh.offsetX, 0, duration),
    offset_y: toAnimNum(sh.offsetY, 0, duration),
    blur: toAnimNum(sh.blur, 0, duration),
    color: toAnimColor(sh.color, { r: 0, g: 0, b: 0, a: 255 }),
  };
}

function toMotionBlur(mb: MotionBlurInput | boolean | null | undefined): MotionBlurSpec | null {
  if (mb === undefined || mb === null || mb === false) return null;
  if (mb === true) {
    return { samples: 8, shutter_angle: 180, shutter_phase: -90 };
  }
  return {
    samples: mb.samples ?? 8,
    shutter_angle: mb.shutterAngle ?? 180,
    shutter_phase: mb.shutterPhase ?? -90,
  };
}

function toMeshWarpMode(mesh: MeshWarpInput, duration: number): MeshWarpMode {
  if (mesh.mode === 'coons_patch') {
    const cubics = mesh.cubics.map((pt) => toAnimPoint(pt, duration)) as [
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
      AnimatedPoint2,
    ];
    const colors = mesh.colors
      ? (mesh.colors.map((c) => toAnimColor(c, { r: 255, g: 255, b: 255, a: 255 })) as [
          AnimatedColor,
          AnimatedColor,
          AnimatedColor,
          AnimatedColor,
        ])
      : null;
    return {
      mode: 'coons_patch',
      cubics,
      colors,
      tex_coords: mesh.texCoords ?? null,
    };
  }
  return {
    mode: 'grid',
    cols: mesh.cols,
    rows: mesh.rows,
    points: mesh.points.map((pt) => toAnimPoint(pt, duration)),
    colors: mesh.colors
      ? mesh.colors.map((c) => toAnimColor(c, { r: 255, g: 255, b: 255, a: 255 }))
      : null,
  };
}

function toLayoutLength(v: LayoutLengthInput | undefined, duration: number, defaultAuto = true): LayoutLength {
  if (v === undefined) return defaultAuto ? { unit: 'auto' } : { unit: 'px', value: anim.constant(0) };
  if (v === 'auto') return { unit: 'auto' };
  if (typeof v === 'string') {
    const s = v.trim();
    if (s === 'auto') return { unit: 'auto' };
    if (s.endsWith('%')) {
      const n = Number.parseFloat(s.slice(0, -1));
      if (!Number.isFinite(n)) throw new Error(`Invalid percent layout length: ${v}`);
      return { unit: 'percent', value: anim.constant(n) };
    }
    const n = Number.parseFloat(s.endsWith('px') ? s.slice(0, -2) : s);
    if (!Number.isFinite(n)) throw new Error(`Invalid px layout length: ${v}`);
    return { unit: 'px', value: anim.constant(n) };
  }
  if (typeof v === 'object' && v !== null && 'unit' in v) {
    return v as LayoutLength;
  }
  return { unit: 'px', value: toAnimNum(v as NumberOrAnim, 0, duration) };
}

function toLayoutEdges(e: LayoutEdgesInput | undefined, duration: number, defaultAuto = false): LayoutEdges {
  const fallback: LayoutLength = defaultAuto
    ? { unit: 'auto' }
    : { unit: 'px', value: anim.constant(0) };
  if (e === undefined) return { top: fallback, right: fallback, bottom: fallback, left: fallback };
  if (Array.isArray(e)) {
    if (e.length === 2) {
      const vy = toLayoutLength(e[0], duration, defaultAuto);
      const vx = toLayoutLength(e[1], duration, defaultAuto);
      return { top: vy, right: vx, bottom: vy, left: vx };
    }
    return {
      top: toLayoutLength(e[0], duration, defaultAuto),
      right: toLayoutLength(e[1], duration, defaultAuto),
      bottom: toLayoutLength(e[2], duration, defaultAuto),
      left: toLayoutLength(e[3], duration, defaultAuto),
    };
  }
  if (
    typeof e === 'object' &&
    e !== null &&
    !('unit' in e) &&
    !('kind' in e)
  ) {
    const obj = e as {
      all?: LayoutLengthInput;
      x?: LayoutLengthInput;
      y?: LayoutLengthInput;
      top?: LayoutLengthInput;
      right?: LayoutLengthInput;
      bottom?: LayoutLengthInput;
      left?: LayoutLengthInput;
    };
    const base = obj.all !== undefined ? toLayoutLength(obj.all, duration, defaultAuto) : fallback;
    const vx = obj.x !== undefined ? toLayoutLength(obj.x, duration, defaultAuto) : base;
    const vy = obj.y !== undefined ? toLayoutLength(obj.y, duration, defaultAuto) : base;
    return {
      top: obj.top !== undefined ? toLayoutLength(obj.top, duration, defaultAuto) : vy,
      right: obj.right !== undefined ? toLayoutLength(obj.right, duration, defaultAuto) : vx,
      bottom: obj.bottom !== undefined ? toLayoutLength(obj.bottom, duration, defaultAuto) : vy,
      left: obj.left !== undefined ? toLayoutLength(obj.left, duration, defaultAuto) : vx,
    };
  }
  const u = toLayoutLength(e as LayoutLengthInput, duration, defaultAuto);
  return { top: u, right: u, bottom: u, left: u };
}

function parseTrackMin(tok: string): LayoutTrackMin {
  const s = tok.trim();
  if (s === 'auto') return { unit: 'auto' };
  if (s === 'min-content' || s === 'min_content') return { unit: 'min_content' };
  if (s === 'max-content' || s === 'max_content') return { unit: 'max_content' };
  if (s.endsWith('%')) return { unit: 'percent', value: Number.parseFloat(s.slice(0, -1)) };
  return { unit: 'px', value: Number.parseFloat(s.endsWith('px') ? s.slice(0, -2) : s) };
}

function parseTrackMax(tok: string): LayoutTrackMax {
  const s = tok.trim();
  if (s === 'auto') return { unit: 'auto' };
  if (s === 'min-content' || s === 'min_content') return { unit: 'min_content' };
  if (s === 'max-content' || s === 'max_content') return { unit: 'max_content' };
  if (s.endsWith('fr')) return { unit: 'fr', value: Number.parseFloat(s.slice(0, -2)) };
  if (s.endsWith('%')) return { unit: 'percent', value: Number.parseFloat(s.slice(0, -1)) };
  return { unit: 'px', value: Number.parseFloat(s.endsWith('px') ? s.slice(0, -2) : s) };
}

function parseTrackListString(raw: string): LayoutTrack[] {
  const out: LayoutTrack[] = [];
  // Split top-level whitespace outside parentheses
  const tokens: string[] = [];
  let cur = '';
  let depth = 0;
  for (const ch of raw.trim()) {
    if (ch === '(') depth++;
    else if (ch === ')') depth = Math.max(0, depth - 1);
    if (/\s/.test(ch) && depth === 0) {
      if (cur) {
        tokens.push(cur);
        cur = '';
      }
    } else {
      cur += ch;
    }
  }
  if (cur) tokens.push(cur);

  for (const tok of tokens) {
    const s = tok.trim();
    const rep = /^repeat\(\s*(\d+)\s*,\s*(.+)\)$/i.exec(s);
    if (rep) {
      const n = Number.parseInt(rep[1]!, 10);
      const inner = parseTrackListString(rep[2]!);
      for (let i = 0; i < n; i++) out.push(...inner);
      continue;
    }
    const mm = /^minmax\(\s*([^,]+)\s*,\s*([^)]+)\s*\)$/i.exec(s);
    if (mm) {
      out.push({ unit: 'min_max', min: parseTrackMin(mm[1]!), max: parseTrackMax(mm[2]!) });
      continue;
    }
    if (s === 'auto') out.push({ unit: 'auto' });
    else if (s === 'min-content' || s === 'min_content') out.push({ unit: 'min_content' });
    else if (s === 'max-content' || s === 'max_content') out.push({ unit: 'max_content' });
    else if (s.endsWith('fr')) out.push({ unit: 'fr', value: Number.parseFloat(s.slice(0, -2)) });
    else if (s.endsWith('%')) out.push({ unit: 'percent', value: Number.parseFloat(s.slice(0, -1)) });
    else out.push({ unit: 'px', value: Number.parseFloat(s.endsWith('px') ? s.slice(0, -2) : s) });
  }
  return out;
}

function toLayoutTracks(input: LayoutTrackInput | LayoutTrackInput[] | undefined): LayoutTrack[] {
  if (input === undefined) return [];
  const items = Array.isArray(input) ? input : [input];
  const out: LayoutTrack[] = [];
  for (const item of items) {
    if (typeof item === 'number') {
      out.push({ unit: 'px', value: item });
    } else if (typeof item === 'string') {
      out.push(...parseTrackListString(item));
    } else {
      out.push(item);
    }
  }
  return out;
}

function parseGridPlacement(tok: string): GridPlacementSpec {
  const s = tok.trim().toLowerCase();
  if (!s || s === 'auto') return { kind: 'auto' };
  const sp = /^span\s+(\d+)$/.exec(s);
  if (sp) return { kind: 'span', count: Number.parseInt(sp[1]!, 10) };
  return { kind: 'line', index: Number.parseInt(s, 10) };
}

function toGridLine(input: GridLineInput | undefined): GridLineSpec {
  if (input === undefined) return { start: { kind: 'auto' }, end: { kind: 'auto' } };
  if (typeof input === 'number') {
    return { start: { kind: 'line', index: input }, end: { kind: 'auto' } };
  }
  if (typeof input === 'string') {
    const parts = input.split('/');
    if (parts.length === 2) {
      return { start: parseGridPlacement(parts[0]!), end: parseGridPlacement(parts[1]!) };
    }
    return { start: parseGridPlacement(input), end: { kind: 'auto' } };
  }
  return {
    start: input.start ?? { kind: 'auto' },
    end: input.end ?? { kind: 'auto' },
  };
}

function toLayoutItem(item: LayoutItemInput | undefined, duration: number): LayoutItemSpec | null {
  if (!item) return null;
  return {
    width: toLayoutLength(item.width, duration, true),
    height: toLayoutLength(item.height, duration, true),
    min_width: toLayoutLength(item.minWidth, duration, true),
    max_width: toLayoutLength(item.maxWidth, duration, true),
    min_height: toLayoutLength(item.minHeight, duration, true),
    max_height: toLayoutLength(item.maxHeight, duration, true),
    margin: toLayoutEdges(item.margin, duration, false),
    flex_grow: item.flexGrow ?? 0,
    flex_shrink: item.flexShrink ?? 1,
    flex_basis: toLayoutLength(item.flexBasis, duration, true),
    align_self: item.alignSelf ?? null,
    justify_self: item.justifySelf ?? null,
    position: item.position ?? 'relative',
    inset: toLayoutEdges(item.inset, duration, true),
    aspect_ratio: item.aspectRatio ?? null,
    grid_column: toGridLine(item.gridColumn),
    grid_row: toGridLine(item.gridRow),
  };
}

export class SequenceBuilder {
  private readonly layers: LayerNode[];
  private readonly from: number;
  private readonly duration: number;
  private readonly nextId: () => string;
  readonly fps: number;

  constructor(layers: LayerNode[], from: number, duration: number, nextId: () => string, fps = 30) {
    this.layers = layers;
    this.from = from;
    this.duration = duration;
    this.nextId = nextId;
    this.fps = fps;
  }

  get durationFrames(): number {
    return this.duration;
  }

  /** Emits child layers scoped to a relative sub-interval `[relFrom, relFrom + subDuration)` within this sequence. */
  subSequence(relFrom: number, subDuration: number, build: (seq: SequenceBuilder) => void): this {
    const start = Math.max(0, Math.round(relFrom));
    const dur = Math.max(0, Math.min(this.duration - start, Math.round(subDuration)));
    if (dur > 0) {
      build(new SequenceBuilder(this.layers, this.from + start, dur, this.nextId, this.fps));
    }
    return this;
  }

  private buildMatte(matte: MatteInput | undefined): MatteSpec | null {
    if (!matte) return null;
    const mode: MatteMode = matte.mode ?? 'alpha';
    if ('layer' in matte) {
      return { mode, layer: matte.layer };
    }
    const matteLayers: LayerNode[] = [];
    matte.build(new SequenceBuilder(matteLayers, this.from, this.duration, this.nextId, this.fps));
    const layer: LayerNode =
      matteLayers.length === 1
        ? matteLayers[0]!
        : {
            ...this.buildCommon({}),
            kind: { type: 'group', children: matteLayers },
          };
    return { mode, layer };
  }

  private buildCommon(props: CommonLayerProps): Omit<LayerNode, 'kind'> {
    const transform: TransformSpec = {
      x: toAnimNum(props.x, 0, this.duration),
      y: toAnimNum(props.y, 0, this.duration),
      z: toAnimNum(props.z, 0, this.duration),
      scale_x: toAnimNum(props.scaleX, 1, this.duration),
      scale_y: toAnimNum(props.scaleY, 1, this.duration),
      skew_x_deg: toAnimNum(props.skewX, 0, this.duration),
      skew_y_deg: toAnimNum(props.skewY, 0, this.duration),
      rotation_deg: toAnimNum(props.rotation, 0, this.duration),
      rotate_x_deg: toAnimNum(props.rotateX, 0, this.duration),
      rotate_y_deg: toAnimNum(props.rotateY, 0, this.duration),
      perspective: toAnimNum(props.perspective, 0, this.duration),
      anchor_x: toAnimNum(props.anchorX, 0, this.duration),
      anchor_y: toAnimNum(props.anchorY, 0, this.duration),
      anchor_z: toAnimNum(props.anchorZ, 0, this.duration),
      opacity: toAnimNum(props.opacity, 1, this.duration),
      backface_culling: props.backfaceCulling ?? false,
      corner_pin: toCornerPin(props.cornerPin, this.duration),
      motion_path: toMotionPath(props.motionPath, this.duration),
    };
    const filter: LayerFilter | null =
      props.blur !== undefined ||
      props.backdropBlur !== undefined ||
      props.shadow !== undefined ||
      props.colorAdjust !== undefined ||
      props.outline !== undefined ||
      props.shader !== undefined
        ? {
            blur_sigma: toAnimNum(props.blur, 0, this.duration),
            backdrop_blur: toAnimNum(props.backdropBlur, 0, this.duration),
            shadow: toShadow(props.shadow, this.duration),
            color_adjust: toColorAdjust(props.colorAdjust, this.duration),
            outline: toOutline(props.outline, this.duration),
            shader: toSkslShader(props.shader, this.duration),
          }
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
      clip: toClip(props.clip, this.duration),
      matte: this.buildMatte(props.matte),
      motion_blur: toMotionBlur(props.motionBlur),
      receive_light: props.receiveLight ?? true,
      layout: toLayoutItem(props.layout, this.duration),
    };
  }

  rect(
    props: CommonLayerProps & {
      width?: NumberOrAnim;
      height?: NumberOrAnim;
      radius?: RadiusInput;
      fill?: FillInput;
      stroke?: StrokeInput;
    },
  ): this {
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'rect',
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        radius: r.radius,
        corner_radii: r.corner_radii,
        fill: toPaintFill(props.fill, this.duration),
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
        fill: toPaintFill(props.fill, this.duration),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  polygon(
    props: CommonLayerProps & {
      points: Point2Input[];
      closed?: boolean;
      trimStart?: NumberOrAnim;
      trimEnd?: NumberOrAnim;
      trimOffset?: NumberOrAnim;
      fill?: FillInput;
      stroke?: StrokeInput;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'polygon',
        points: props.points.map((pt) => toAnimPoint(pt, this.duration)),
        closed: props.closed ?? false,
        trim_start: toAnimNum(props.trimStart, 0, this.duration),
        trim_end: toAnimNum(props.trimEnd, 1, this.duration),
        trim_offset: toAnimNum(props.trimOffset, 0, this.duration),
        fill: toPaintFill(props.fill, this.duration),
        stroke: toStroke(props.stroke, this.duration),
      },
    });
    return this;
  }

  path(
    props: CommonLayerProps & {
      d: StringOrAnim;
      trimStart?: NumberOrAnim;
      trimEnd?: NumberOrAnim;
      trimOffset?: NumberOrAnim;
      fill?: FillInput;
      stroke?: StrokeInput;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'path',
        d: toAnimStr(props.d, this.duration),
        trim_start: toAnimNum(props.trimStart, 0, this.duration),
        trim_end: toAnimNum(props.trimEnd, 1, this.duration),
        trim_offset: toAnimNum(props.trimOffset, 0, this.duration),
        fill: toPaintFill(props.fill, this.duration),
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
        italic?: boolean;
        color: ColorOrAnim;
        backgroundColor?: ColorOrAnim;
        decoration?: TextDecoration;
        letterSpacing?: number;
        stroke?: StrokeInput;
      }>;
      maxWidth?: number;
      lineHeight?: number;
      fontFamily?: string;
      fontSize?: number;
      fontWeight?: number;
      italic?: boolean;
      color?: ColorOrAnim;
      backgroundColor?: ColorOrAnim;
      decoration?: TextDecoration;
      align?: TextAlign;
      letterSpacing?: number;
      stroke?: StrokeInput;
      textShadow?: CommonLayerProps['shadow'];
      maxLines?: number;
      ellipsis?: string;
    },
  ): this {
    const runs: TextRunSpec[] = (props.runs ?? []).map((r) => ({
      text: toAnimStr(r.text, this.duration),
      font_family: r.fontFamily,
      font_size: r.fontSize,
      font_weight: r.fontWeight ?? 400,
      italic: r.italic ?? false,
      color: toAnimColor(r.color, { r: 255, g: 255, b: 255, a: 255 }),
      background_color:
        r.backgroundColor !== undefined
          ? toAnimColor(r.backgroundColor, { r: 0, g: 0, b: 0, a: 0 })
          : null,
      decoration: r.decoration ?? 'none',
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
        italic: props.italic ?? false,
        color: toAnimColor(props.color, { r: 255, g: 255, b: 255, a: 255 }),
        background_color:
          props.backgroundColor !== undefined
            ? toAnimColor(props.backgroundColor, { r: 0, g: 0, b: 0, a: 0 })
            : null,
        decoration: props.decoration ?? 'none',
        align: props.align ?? 'left',
        letter_spacing: props.letterSpacing ?? 0,
        stroke: toStroke(props.stroke, this.duration),
        shadow: toShadow(props.textShadow, this.duration),
        max_lines: props.maxLines ?? null,
        ellipsis: props.ellipsis ?? null,
      },
    });
    return this;
  }

  image(
    props: CommonLayerProps & {
      assetId: string;
      width?: NumberOrAnim;
      height?: NumberOrAnim;
      fit?: FitMode;
      radius?: RadiusInput;
      srcRect?: SourceRectInput;
      spriteSheet?: SpriteSheetInput;
      trimStartSec?: number;
      playbackRate?: number;
      overflow?: VideoOverflow;
    },
  ): this {
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'image',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: r.radius,
        corner_radii: r.corner_radii,
        src_rect: toSourceRect(props.srcRect, this.duration),
        sprite_sheet: toSpriteSheet(props.spriteSheet, this.duration),
        trim_start_sec: props.trimStartSec ?? 0,
        playback_rate: props.playbackRate ?? 1,
        overflow: props.overflow ?? 'loop',
      },
    });
    return this;
  }

  imageSequence(
    props: CommonLayerProps & {
      assetId: string;
      width?: NumberOrAnim;
      height?: NumberOrAnim;
      fit?: FitMode;
      radius?: RadiusInput;
      fps?: number;
      frameIndex?: NumberOrAnim;
      overflow?: VideoOverflow;
      srcRect?: SourceRectInput;
    },
  ): this {
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'image_sequence',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: r.radius,
        corner_radii: r.corner_radii,
        fps: props.fps ?? null,
        frame_index: props.frameIndex !== undefined ? toAnimNum(props.frameIndex, 0, this.duration) : null,
        overflow: props.overflow ?? 'hold',
        src_rect: toSourceRect(props.srcRect, this.duration),
      },
    });
    return this;
  }

  video(
    props: CommonLayerProps & {
      assetId: string;
      width?: NumberOrAnim;
      height?: NumberOrAnim;
      fit?: FitMode;
      radius?: RadiusInput;
      trimStartSec?: number;
      playbackRate?: number;
      overflow?: VideoOverflow;
      includeAudio?: boolean;
      audioVolume?: number;
    },
  ): this {
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'video',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'cover',
        radius: r.radius,
        corner_radii: r.corner_radii,
        trim_start_sec: props.trimStartSec ?? 0,
        playback_rate: props.playbackRate ?? 1,
        overflow: props.overflow ?? 'hold',
        include_audio: props.includeAudio ?? false,
        audio_volume: props.audioVolume ?? 1,
      },
    });
    return this;
  }

  meshWarp(
    props: CommonLayerProps & {
      assetId?: string;
      srcRect?: SourceRectInput;
      fill?: FillInput;
      colorBlendMode?: BlendMode;
      mesh: MeshWarpInput;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'mesh_warp',
        asset_id: props.assetId ?? null,
        src_rect: toSourceRect(props.srcRect, this.duration),
        fill: toPaintFill(props.fill, this.duration),
        color_blend_mode: props.colorBlendMode ?? 'modulate',
        mesh: toMeshWarpMode(props.mesh, this.duration),
      },
    });
    return this;
  }

  lottie(
    props: CommonLayerProps & {
      assetId: string;
      width?: NumberOrAnim;
      height?: NumberOrAnim;
      fit?: FitMode;
      radius?: RadiusInput;
      trimStartSec?: number;
      playbackRate?: number;
      frame?: NumberOrAnim;
      overflow?: VideoOverflow;
    },
  ): this {
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'lottie',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: r.radius,
        corner_radii: r.corner_radii,
        trim_start_sec: props.trimStartSec ?? 0,
        playback_rate: props.playbackRate ?? 1,
        frame: props.frame !== undefined ? toAnimNum(props.frame, 0, this.duration) : null,
        overflow: props.overflow ?? 'hold',
      },
    });
    return this;
  }

  group(
    props: CommonLayerProps & { preserve3d?: boolean },
    buildChildren: (childSeq: SequenceBuilder) => void,
  ): this {
    const children: LayerNode[] = [];
    buildChildren(new SequenceBuilder(children, this.from, this.duration, this.nextId, this.fps));
    this.layers.push({
      ...this.buildCommon(props),
      kind: { type: 'group', children, preserve_3d: props.preserve3d ?? false },
    });
    return this;
  }

  /** W3C CSS Flexbox auto-layout container (powered by pure-Rust `taffy`). */
  flex(
    props: CommonLayerProps & {
      width?: LayoutLengthInput;
      height?: LayoutLengthInput;
      padding?: LayoutEdgesInput;
      gap?: NumberOrAnim;
      rowGap?: NumberOrAnim;
      columnGap?: NumberOrAnim;
      direction?: FlexDirection;
      wrap?: FlexWrap;
      justifyContent?: LayoutAlignContent;
      alignItems?: LayoutAlignItems;
      alignContent?: LayoutAlignContent;
      radius?: RadiusInput;
      fill?: FillInput;
      stroke?: StrokeInput;
      clipContent?: boolean;
    },
    buildChildren: (childSeq: SequenceBuilder) => void,
  ): this {
    const children: LayerNode[] = [];
    buildChildren(new SequenceBuilder(children, this.from, this.duration, this.nextId, this.fps));
    const rowGap = props.rowGap ?? props.gap;
    const colGap = props.columnGap ?? props.gap;
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'layout',
        display: 'flex',
        width: toLayoutLength(props.width, this.duration, true),
        height: toLayoutLength(props.height, this.duration, true),
        padding: toLayoutEdges(props.padding, this.duration, false),
        row_gap: toAnimNum(rowGap, 0, this.duration),
        column_gap: toAnimNum(colGap, 0, this.duration),
        flex_direction: props.direction ?? 'row',
        flex_wrap: props.wrap ?? 'no_wrap',
        justify_content: props.justifyContent ?? 'normal',
        align_items: props.alignItems ?? 'normal',
        justify_items: 'normal',
        align_content: props.alignContent ?? 'normal',
        grid_template_columns: [],
        grid_template_rows: [],
        radius: r.radius,
        corner_radii: r.corner_radii,
        fill: toPaintFill(props.fill, this.duration),
        stroke: toStroke(props.stroke, this.duration),
        clip_content: props.clipContent ?? false,
        children,
      },
    });
    return this;
  }

  /** W3C CSS Grid auto-layout container (powered by pure-Rust `taffy`). */
  grid(
    props: CommonLayerProps & {
      width?: LayoutLengthInput;
      height?: LayoutLengthInput;
      padding?: LayoutEdgesInput;
      gap?: NumberOrAnim;
      rowGap?: NumberOrAnim;
      columnGap?: NumberOrAnim;
      columns?: LayoutTrackInput | LayoutTrackInput[];
      rows?: LayoutTrackInput | LayoutTrackInput[];
      justifyContent?: LayoutAlignContent;
      alignItems?: LayoutAlignItems;
      justifyItems?: LayoutAlignItems;
      alignContent?: LayoutAlignContent;
      radius?: RadiusInput;
      fill?: FillInput;
      stroke?: StrokeInput;
      clipContent?: boolean;
    },
    buildChildren: (childSeq: SequenceBuilder) => void,
  ): this {
    const children: LayerNode[] = [];
    buildChildren(new SequenceBuilder(children, this.from, this.duration, this.nextId, this.fps));
    const rowGap = props.rowGap ?? props.gap;
    const colGap = props.columnGap ?? props.gap;
    const r = splitRadius(props.radius, this.duration);
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'layout',
        display: 'grid',
        width: toLayoutLength(props.width, this.duration, true),
        height: toLayoutLength(props.height, this.duration, true),
        padding: toLayoutEdges(props.padding, this.duration, false),
        row_gap: toAnimNum(rowGap, 0, this.duration),
        column_gap: toAnimNum(colGap, 0, this.duration),
        flex_direction: 'row',
        flex_wrap: 'no_wrap',
        justify_content: props.justifyContent ?? 'normal',
        align_items: props.alignItems ?? 'normal',
        justify_items: props.justifyItems ?? 'normal',
        align_content: props.alignContent ?? 'normal',
        grid_template_columns: toLayoutTracks(props.columns),
        grid_template_rows: toLayoutTracks(props.rows),
        radius: r.radius,
        corner_radii: r.corner_radii,
        fill: toPaintFill(props.fill, this.duration),
        stroke: toStroke(props.stroke, this.duration),
        clip_content: props.clipContent ?? false,
        children,
      },
    });
    return this;
  }

  /** Renders karaoke / pill-highlight / typewriter / plain captions from `parseCaptions()` cues. */
  captions(props: CaptionsPresetInput): this {
    emitCaptionsPreset(this, props);
    return this;
  }

  /** Renders a syntax-highlighted code card from `highlightCode()` output with chrome, line focus & reveal animation. */
  codeBlock(props: CodeBlockPresetInput): this {
    emitCodeBlockPreset(this, props);
    return this;
  }

  /** Renders animated data charts (`bar`, `horizontal_bar`, `line`, `area`, `donut`, `pie`). */
  chart(props: ChartPresetInput): this {
    emitChartPreset(this, props);
    return this;
  }

  /** Renders an audio-reactive equalizer / waveform / circular spectrum driven by `analyzeAudio()`. */
  audioVisualizer(props: AudioVisualizerPresetInput): this {
    emitAudioVisualizerPreset(this, props);
    return this;
  }
}

export class Composition {
  private doc: SceneDocument;
  private readonly session?: FramexSession;
  private layerSeq = 0;

  static fromSceneDocument(
    doc: SceneDocument,
    opts: { session?: FramexSession } = {},
  ): Composition {
    const cloned = structuredClone(doc);
    cloned.fonts = cloned.fonts ?? [];
    cloned.images = cloned.images ?? [];
    cloned.image_sequences = cloned.image_sequences ?? [];
    cloned.videos = cloned.videos ?? [];
    cloned.lotties = cloned.lotties ?? [];
    cloned.audio_tracks = cloned.audio_tracks ?? [];
    cloned.layers = cloned.layers ?? [];

    const maxLayerSeq = (nodes: LayerNode[]): number => {
      let max = 0;
      for (const node of nodes) {
        if (typeof node.id === 'string') {
          const m = /^layer_(\d+)$/.exec(node.id);
          if (m) {
            const parsed = Number.parseInt(m[1]!, 10);
            if (Number.isFinite(parsed) && parsed > max) {
              max = parsed;
            }
          }
        }
        if (node.matte?.layer) {
          const nested = maxLayerSeq([node.matte.layer]);
          if (nested > max) max = nested;
        }
        if (node.kind.type === 'group' || node.kind.type === 'layout') {
          const nested = maxLayerSeq(node.kind.children ?? []);
          if (nested > max) max = nested;
        }
      }
      return max;
    };

    const comp = new Composition({
      id: cloned.id,
      width: cloned.width,
      height: cloned.height,
      fps: cloned.fps,
      totalFrames: cloned.total_frames,
      session: opts.session,
    });
    comp.doc = cloned;
    comp.layerSeq = maxLayerSeq(cloned.layers);
    return comp;
  }

  constructor(spec: {
    id: string;
    width: number;
    height: number;
    fps: number;
    totalFrames: number;
    background?: ColorInput | null;
    session?: FramexSession;
  }) {
    this.session = spec.session;
    this.doc = {
      id: spec.id,
      width: spec.width,
      height: spec.height,
      fps: spec.fps,
      total_frames: spec.totalFrames,
      background:
        spec.background === undefined || spec.background === null ? null : parseColor(spec.background),
      camera: null,
      preserve_3d: false,
      light_25d: null,
      motion_blur: null,
      fonts: [],
      images: [],
      image_sequences: [],
      videos: [],
      lotties: [],
      audio_tracks: [],
      frame_keys: null,
      layers: [],
    };
  }

  background(color: ColorInput | null): this {
    this.doc.background = color === null ? null : parseColor(color);
    return this;
  }

  preserve3d(enabled = true): this {
    this.doc.preserve_3d = enabled;
    return this;
  }

  light25d(light: Light25dInput | null): this {
    if (light === null) {
      this.doc.light_25d = null;
      return this;
    }
    const dur = this.doc.total_frames;
    this.doc.light_25d = {
      direction: toAnimPoint3(light.direction, [-0.4, -0.6, 1.0], dur),
      ambient: toAnimNum(light.ambient, 0.65, dur),
      diffuse: toAnimNum(light.diffuse, 0.45, dur),
      specular: toAnimNum(light.specular, 0.25, dur),
      shininess: toAnimNum(light.shininess, 24.0, dur),
      color: toAnimColor(light.color, { r: 255, g: 255, b: 255, a: 255 }),
    };
    return this;
  }

  camera(cam: CameraInput | null): this {
    if (cam === null) {
      this.doc.camera = null;
      return this;
    }
    const dur = this.doc.total_frames;
    const spec: CameraSpec = {
      x: toAnimNum(cam.x, 0, dur),
      y: toAnimNum(cam.y, 0, dur),
      z: toAnimNum(cam.z, 0, dur),
      zoom: toAnimNum(cam.zoom, 1, dur),
      rotation_deg: toAnimNum(cam.rotation, 0, dur),
      rotate_x_deg: toAnimNum(cam.rotateX, 0, dur),
      rotate_y_deg: toAnimNum(cam.rotateY, 0, dur),
      perspective: toAnimNum(cam.perspective, 1000, dur),
      pivot_x: cam.pivotX !== undefined ? toAnimNum(cam.pivotX, 0, dur) : null,
      pivot_y: cam.pivotY !== undefined ? toAnimNum(cam.pivotY, 0, dur) : null,
      look_at: cam.lookAt !== undefined ? toAnimPoint3(cam.lookAt, [0, 0, 0], dur) : null,
      fov_deg: cam.fov !== undefined ? toAnimNum(cam.fov, 45, dur) : null,
      focus_z: toAnimNum(cam.focusZ ?? cam.focusDistance, 0, dur),
      aperture: toAnimNum(cam.aperture, 0, dur),
      max_dof_blur: cam.maxDofBlur ?? 32,
    };
    this.doc.camera = spec;
    return this;
  }

  motionBlur(mb: MotionBlurInput | boolean | null): this {
    this.doc.motion_blur = toMotionBlur(mb);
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

  imageSequence(
    id: string,
    spec:
      | string[]
      | { paths: string[] }
      | { pathTemplate: string; startNumber?: number; count: number },
  ): this {
    if (Array.isArray(spec)) {
      this.doc.image_sequences.push({ id, paths: spec.map((p) => path.resolve(p)) });
    } else if ('paths' in spec) {
      this.doc.image_sequences.push({ id, paths: spec.paths.map((p) => path.resolve(p)) });
    } else {
      this.doc.image_sequences.push({
        id,
        paths: [],
        path_template: path.resolve(spec.pathTemplate),
        start_number: spec.startNumber ?? 0,
        count: spec.count,
      });
    }
    return this;
  }

  video(id: string, filePath: string): this {
    this.doc.videos.push({ id, path: path.resolve(filePath) });
    return this;
  }

  lottie(id: string, filePath: string): this {
    this.doc.lotties.push({ id, path: path.resolve(filePath) });
    return this;
  }

  audio(track: {
    path: string;
    startFrame?: number;
    volume?: NumberOrAnim;
    pan?: NumberOrAnim;
    lowpassHz?: NumberOrAnim;
    highpassHz?: NumberOrAnim;
    filterQ?: number;
    trimStartSec?: number;
    durationSec?: number;
    fadeInSec?: number;
    fadeOutSec?: number;
    playbackRate?: number;
    loopAudio?: boolean;
  }): this {
    const dur = this.doc.total_frames;
    const t: AudioTrack = {
      path: path.resolve(track.path),
      start_frame: track.startFrame ?? 0,
      volume: toAnimNum(track.volume, 1, dur),
      pan: toAnimNum(track.pan, 0, dur),
      lowpass_hz: track.lowpassHz !== undefined ? toAnimNum(track.lowpassHz, 0, dur) : null,
      highpass_hz: track.highpassHz !== undefined ? toAnimNum(track.highpassHz, 0, dur) : null,
      filter_q: track.filterQ ?? Math.SQRT1_2,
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
    const seq = new SequenceBuilder(this.doc.layers, from, duration, () => `layer_${++this.layerSeq}`, this.doc.fps);
    build(seq);
    return this;
  }

  /**
   * Declarative sequential scene timeline (analogous to Remotion `<Series>`), auto-accumulating
   * start frames with optional per-scene `offset` and attached scene `audio` tracks.
   */
  series(items: SeriesSceneInput[], opts: { startFrame?: number } = {}): this {
    let cursor = opts.startFrame ?? 0;
    for (const item of items) {
      if (item.duration <= 0) {
        throw new Error(`series scene duration must be > 0, got ${item.duration}`);
      }
      const from = Math.max(0, cursor + (item.offset ?? 0));
      this.sequence(from, item.duration, item.build);
      if (item.audio) {
        const tracks = Array.isArray(item.audio) ? item.audio : [item.audio];
        for (const t of tracks) {
          this.audio({
            ...t,
            startFrame: from,
            durationSec: t.durationSec ?? item.duration / this.doc.fps,
          });
        }
      }
      cursor = from + item.duration;
    }
    return this;
  }

  /**
   * Declarative overlapping scene transition timeline (analogous to Remotion `<TransitionSeries>`),
   * supporting `Transition.fade`, `slide`, `wipe`, `flip`, `clockWipe`, `zoom`, and `none`
   * with automatic audio crossfade across transition overlaps.
   */
  transitionSeries(
    items: TransitionSeriesSceneInput[],
    opts: { startFrame?: number; audioCrossfade?: boolean } = {},
  ): this {
    const w = this.doc.width;
    const h = this.doc.height;
    const fps = this.doc.fps;
    const audioCrossfade = opts.audioCrossfade ?? true;

    const buildTransitionProps = (
      t: TransitionSpec,
      role: 'enter' | 'exit',
      sceneDuration: number,
    ): CommonLayerProps | null => {
      const d = t.duration;
      if (t.kind === 'none' || d <= 0) return null;
      const start = role === 'enter' ? 0 : sceneDuration - d;
      const end = role === 'enter' ? d : sceneDuration;
      const range = [start, end];

      switch (t.kind) {
        case 'fade': {
          const easing = t.easing ?? Easing.cubicInOut;
          if (role === 'enter') {
            return { opacity: anim.interpolate(range, [0, 1], { easing }) };
          }
          if (t.fadeOutExiting) {
            return { opacity: anim.interpolate(range, [1, 0], { easing }) };
          }
          return null;
        }
        case 'slide': {
          const easing = t.easing ?? Easing.cubicInOut;
          const [inX, inY, outX, outY]: [number, number, number, number] =
            t.direction === 'from_right'
              ? [w, 0, -w, 0]
              : t.direction === 'from_left'
                ? [-w, 0, w, 0]
                : t.direction === 'from_bottom'
                  ? [0, h, 0, -h]
                  : [0, -h, 0, h];
          if (role === 'enter') {
            return {
              x: inX !== 0 ? anim.interpolate(range, [inX, 0], { easing }) : 0,
              y: inY !== 0 ? anim.interpolate(range, [inY, 0], { easing }) : 0,
            };
          }
          return {
            x: outX !== 0 ? anim.interpolate(range, [0, outX], { easing }) : 0,
            y: outY !== 0 ? anim.interpolate(range, [0, outY], { easing }) : 0,
          };
        }
        case 'wipe': {
          if (role === 'exit') return null;
          const easing = t.easing ?? Easing.cubicInOut;
          if (t.direction === 'from_left') {
            return {
              clip: {
                kind: 'rect',
                x: 0,
                y: 0,
                width: anim.interpolate(range, [0, w], { easing }),
                height: h,
              },
            };
          }
          if (t.direction === 'from_right') {
            return {
              clip: {
                kind: 'rect',
                x: anim.interpolate(range, [w, 0], { easing }),
                y: 0,
                width: anim.interpolate(range, [0, w], { easing }),
                height: h,
              },
            };
          }
          if (t.direction === 'from_top') {
            return {
              clip: {
                kind: 'rect',
                x: 0,
                y: 0,
                width: w,
                height: anim.interpolate(range, [0, h], { easing }),
              },
            };
          }
          return {
            clip: {
              kind: 'rect',
              x: 0,
              y: anim.interpolate(range, [h, 0], { easing }),
              width: w,
              height: anim.interpolate(range, [0, h], { easing }),
            },
          };
        }
        case 'flip': {
          const easing = t.easing ?? Easing.cubicInOut;
          const perspective = t.perspective ?? Math.max(w, h) * 1.25;
          const base: CommonLayerProps = {
            anchorX: w * 0.5,
            anchorY: h * 0.5,
            perspective,
            backfaceCulling: true,
          };
          if (t.direction === 'from_right') {
            return {
              ...base,
              rotateY:
                role === 'enter'
                  ? anim.interpolate(range, [180, 0], { easing })
                  : anim.interpolate(range, [0, -180], { easing }),
            };
          }
          if (t.direction === 'from_left') {
            return {
              ...base,
              rotateY:
                role === 'enter'
                  ? anim.interpolate(range, [-180, 0], { easing })
                  : anim.interpolate(range, [0, 180], { easing }),
            };
          }
          if (t.direction === 'from_top') {
            return {
              ...base,
              rotateX:
                role === 'enter'
                  ? anim.interpolate(range, [180, 0], { easing })
                  : anim.interpolate(range, [0, -180], { easing }),
            };
          }
          return {
            ...base,
            rotateX:
              role === 'enter'
                ? anim.interpolate(range, [-180, 0], { easing })
                : anim.interpolate(range, [0, 180], { easing }),
          };
        }
        case 'clock_wipe': {
          if (role === 'exit') return null;
          return {
            clip: {
              kind: 'svg_path',
              d: buildClockWipePaths(
                w,
                h,
                sceneDuration,
                d,
                t.easing,
                t.startAngleDeg ?? -90,
              ),
            },
          };
        }
        case 'zoom': {
          const easing = t.easing ?? Easing.cubicInOut;
          const sc = t.scale ?? 1.15;
          if (role === 'enter') {
            const inv = 1 / Math.max(0.1, sc);
            return {
              anchorX: w * 0.5,
              anchorY: h * 0.5,
              scaleX: anim.interpolate(range, [inv, 1], { easing }),
              scaleY: anim.interpolate(range, [inv, 1], { easing }),
              opacity: anim.interpolate(range, [0, 1], { easing }),
            };
          }
          return {
            anchorX: w * 0.5,
            anchorY: h * 0.5,
            scaleX: anim.interpolate(range, [1, sc], { easing }),
            scaleY: anim.interpolate(range, [1, sc], { easing }),
          };
        }
      }
    };

    let cursor = opts.startFrame ?? 0;
    for (let i = 0; i < items.length; i++) {
      const item = items[i]!;
      if (item.duration <= 0) {
        throw new Error(`transitionSeries scene[${i}] duration must be > 0, got ${item.duration}`);
      }
      const prevTrans = i > 0 ? items[i - 1]!.transition : undefined;
      const nextTrans = i + 1 < items.length ? item.transition : undefined;
      const overlapIn = prevTrans && prevTrans.kind !== 'none' ? Math.max(0, prevTrans.duration) : 0;
      const overlapOut = nextTrans && nextTrans.kind !== 'none' ? Math.max(0, nextTrans.duration) : 0;
      if (overlapIn + overlapOut > item.duration) {
        throw new Error(
          `transitionSeries scene[${i}] duration (${item.duration}) is shorter than combined transition overlaps (${overlapIn} + ${overlapOut})`,
        );
      }

      const from = Math.max(0, cursor - overlapIn);
      const enterProps = prevTrans ? buildTransitionProps(prevTrans, 'enter', item.duration) : null;
      const exitProps = nextTrans ? buildTransitionProps(nextTrans, 'exit', item.duration) : null;

      this.sequence(from, item.duration, (s) => {
        const emitInner = (target: SequenceBuilder) => {
          if (enterProps) {
            target.group(
              { id: item.id ? `${item.id}_in` : undefined, ...enterProps },
              item.build,
            );
          } else {
            item.build(target);
          }
        };
        if (exitProps) {
          s.group(
            { id: item.id ? `${item.id}_out` : undefined, ...exitProps },
            emitInner,
          );
        } else {
          emitInner(s);
        }
      });

      if (item.audio) {
        const tracks = Array.isArray(item.audio) ? item.audio : [item.audio];
        const autoFadeIn = audioCrossfade && overlapIn > 0 ? overlapIn / fps : 0;
        const autoFadeOut = audioCrossfade && overlapOut > 0 ? overlapOut / fps : 0;
        for (const t of tracks) {
          this.audio({
            ...t,
            startFrame: from,
            durationSec: t.durationSec ?? item.duration / fps,
            fadeInSec: Math.max(t.fadeInSec ?? 0, autoFadeIn),
            fadeOutSec: Math.max(t.fadeOutSec ?? 0, autoFadeOut),
          });
        }
      }

      cursor = from + item.duration;
    }
    return this;
  }

  toSceneDocument(): SceneDocument {
    return this.doc;
  }

  async validate(
    opts: InvokeOptions & { throwOnError?: boolean } = {},
  ): Promise<{ valid: boolean; diagnostics: Diagnostic[] }> {
    try {
      return await _invokeEngine<{ valid: boolean; diagnostics: Diagnostic[] }>(
        { op: 'validate', scene: this.doc },
        { session: opts.session ?? this.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
      );
    } catch (err) {
      if (opts.throwOnError === false && err instanceof FramexError && err.code === 'VALIDATION_FAILED') {
        return { valid: false, diagnostics: err.diagnostics };
      }
      throw err;
    }
  }

  /** Measures text metrics using Skia shaping + fonts registered on this composition. */
  async measureText(opts: MeasureTextInput & InvokeOptions): Promise<TextMetrics> {
    return measureText({
      ...opts,
      fonts: [...this.doc.fonts, ...(opts.fonts ?? [])],
      session: opts.session ?? this.session,
    });
  }

  /** Binary-searches the largest fontSize fitting inside targetWidth (and optional targetHeight/maxLines). */
  async fitText(opts: FitTextInput & InvokeOptions): Promise<FitTextResult> {
    return fitText({
      ...opts,
      fonts: [...this.doc.fonts, ...(opts.fonts ?? [])],
      session: opts.session ?? this.session,
    });
  }

  /** Inspects computed Flexbox/Grid/layer rects and returns TEXT_TRUNCATED / CONTENT_OVERFLOW / OUT_OF_CANVAS warnings. */
  async inspectLayout(
    frames: number[] = [0],
    opts: InvokeOptions = {},
  ): Promise<LayoutInspectResult> {
    return _invokeEngine<LayoutInspectResult>(
      { op: 'inspect_layout', scene: this.doc, frames },
      { session: opts.session ?? this.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
    );
  }

  async still(
    outputPath: string,
    opts: { frame?: number; scale?: number; backend?: BackendPreference } & InvokeOptions = {},
  ): Promise<StillResult> {
    return _invokeEngine<StillResult>(
      {
        op: 'still',
        scene: this.doc,
        frame: opts.frame ?? 0,
        scale: opts.scale ?? 1,
        backend: opts.backend ?? 'auto',
        output_path: path.resolve(outputPath),
      },
      { session: opts.session ?? this.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
    );
  }

  /** Renders a single frame to in-memory PNG bytes without touching the filesystem. */
  async stillBytes(
    opts: { frame?: number; scale?: number; backend?: BackendPreference } & InvokeOptions = {},
  ): Promise<StillBytesResult & { png: Uint8Array }> {
    const res = await _invokeEngine<StillBytesResult>(
      {
        op: 'still_bytes',
        scene: this.doc,
        frame: opts.frame ?? 0,
        scale: opts.scale ?? 1,
        backend: opts.backend ?? 'auto',
      },
      { session: opts.session ?? this.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
    );
    return {
      ...res,
      png: Buffer.from(res.png_base64, 'base64'),
    };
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
    } & InvokeOptions = {},
  ): Promise<GridResult> {
    return _invokeEngine<GridResult>(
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
      { session: opts.session ?? this.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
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
    } & InvokeOptions,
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
    return _invokeEngine<RenderResult>(
      { op: 'render', scene: this.doc, options: renderOptions },
      {
        session: opts.session ?? this.session,
        signal: opts.signal,
        timeoutMs: opts.timeoutMs,
        onStderr: opts.onStderr,
        onProgress,
      },
    );
  }

  /** Starts a lightweight local interactive Studio preview server for this composition. */
  async preview(
    opts: { host?: string; port?: number; scale?: number; backend?: BackendPreference; open?: boolean } = {},
  ): Promise<PreviewHandle> {
    return _startPreview(
      {
        op: 'preview',
        scene: this.doc,
        host: opts.host ?? '127.0.0.1',
        port: opts.port ?? 0,
        scale: opts.scale ?? 0.5,
        backend: opts.backend ?? 'auto',
      },
      { open: opts.open ?? false },
    );
  }
}

export interface MeasureTextInput {
  text?: string;
  runs?: Array<{
    text: string;
    fontFamily: string;
    fontSize: number;
    fontWeight?: number;
    italic?: boolean;
    letterSpacing?: number;
  }>;
  fonts?: Array<{ family: string; path: string }>;
  maxWidth?: number;
  lineHeight?: number;
  fontFamily?: string;
  fontSize?: number;
  fontWeight?: number;
  italic?: boolean;
  letterSpacing?: number;
  maxLines?: number;
  ellipsis?: string;
}

export interface FitTextInput {
  text: string;
  targetWidth: number;
  targetHeight?: number;
  minFontSize?: number;
  maxFontSize?: number;
  fonts?: Array<{ family: string; path: string }>;
  fontFamily?: string;
  fontWeight?: number;
  italic?: boolean;
  letterSpacing?: number;
  lineHeightRatio?: number;
  maxLines?: number;
  ellipsis?: string;
}

export async function measureText(
  opts: MeasureTextInput & InvokeOptions,
): Promise<TextMetrics> {
  const runs: TextRunSpec[] = (opts.runs ?? []).map((r) => ({
    text: { kind: 'static', value: r.text },
    font_family: r.fontFamily,
    font_size: r.fontSize,
    font_weight: r.fontWeight ?? 400,
    italic: r.italic ?? false,
    color: { kind: 'solid', color: { r: 255, g: 255, b: 255, a: 255 } },
    background_color: null,
    decoration: 'none',
    letter_spacing: r.letterSpacing ?? 0,
    stroke: null,
  }));
  return _invokeEngine<TextMetrics>(
    {
      op: 'measure_text',
      fonts: (opts.fonts ?? []).map((f) => ({ family: f.family, path: path.resolve(f.path) })),
      text: opts.text ?? '',
      runs,
      max_width: opts.maxWidth ?? null,
      line_height: opts.lineHeight ?? null,
      font_family: opts.fontFamily ?? 'sans-serif',
      font_size: opts.fontSize ?? 32,
      font_weight: opts.fontWeight ?? 400,
      italic: opts.italic ?? false,
      letter_spacing: opts.letterSpacing ?? 0,
      max_lines: opts.maxLines ?? null,
      ellipsis: opts.ellipsis ?? null,
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

export async function fitText(
  opts: FitTextInput & InvokeOptions,
): Promise<FitTextResult> {
  return _invokeEngine<FitTextResult>(
    {
      op: 'fit_text',
      fonts: (opts.fonts ?? []).map((f) => ({ family: f.family, path: path.resolve(f.path) })),
      text: opts.text,
      target_width: opts.targetWidth,
      target_height: opts.targetHeight ?? null,
      min_font_size: opts.minFontSize ?? 8,
      max_font_size: opts.maxFontSize ?? 256,
      font_family: opts.fontFamily ?? 'sans-serif',
      font_weight: opts.fontWeight ?? 400,
      italic: opts.italic ?? false,
      letter_spacing: opts.letterSpacing ?? 0,
      line_height_ratio: opts.lineHeightRatio ?? null,
      max_lines: opts.maxLines ?? null,
      ellipsis: opts.ellipsis ?? null,
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

export async function probe(opts: InvokeOptions = {}): Promise<HostProbeReport> {
  return _invokeEngine<HostProbeReport>({ op: 'probe' }, opts);
}

/** Inspects video, audio, static image, SVG, or animated GIF / WebP metadata in-process. */
export async function inspectMedia(
  filePath: string,
  opts: InvokeOptions = {},
): Promise<MediaInfo> {
  return _invokeEngine<MediaInfo>({ op: 'inspect_media', path: path.resolve(filePath) }, opts);
}

export interface AnalyzeAudioInput extends InvokeOptions {
  fps?: number;
  fftSize?: number;
  numBands?: number;
  minHz?: number;
  maxHz?: number;
  minDb?: number;
  maxDb?: number;
  smoothing?: number;
  beatSensitivity?: number;
  minBeatGapSec?: number;
  startSec?: number;
  durationSec?: number;
}

/** Analyzes an audio (or video) file with SIMD realfft into frame-aligned RMS, frequency bands, and beat frames. */
export async function analyzeAudio(
  filePath: string,
  opts: AnalyzeAudioInput = {},
): Promise<AudioAnalysisReport> {
  return _invokeEngine<AudioAnalysisReport>(
    {
      op: 'analyze_audio',
      path: path.resolve(filePath),
      fps: opts.fps ?? 30,
      fft_size: opts.fftSize ?? 1024,
      num_bands: opts.numBands ?? 32,
      min_hz: opts.minHz ?? 40,
      max_hz: opts.maxHz ?? 16000,
      min_db: opts.minDb ?? -70,
      max_db: opts.maxDb ?? -6,
      smoothing: opts.smoothing ?? 0.5,
      beat_sensitivity: opts.beatSensitivity ?? 1.4,
      min_beat_gap_sec: opts.minBeatGapSec ?? 0.18,
      start_sec: opts.startSec ?? 0,
      duration_sec: opts.durationSec ?? null,
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

export interface ParseCaptionsInput extends InvokeOptions {
  path?: string;
  content?: string;
  format?: 'auto' | 'srt' | 'vtt' | 'whisper';
  maxWordsPerCue?: number;
  maxCharsPerCue?: number;
  offsetSec?: number;
}

/** Parses SRT, WebVTT (with inline karaoke timestamps), or Whisper JSON into timed word-level cues. */
export async function parseCaptions(opts: ParseCaptionsInput): Promise<ParsedCaptions> {
  return _invokeEngine<ParsedCaptions>(
    {
      op: 'parse_captions',
      path: opts.path !== undefined ? path.resolve(opts.path) : null,
      content: opts.content ?? null,
      format: opts.format ?? 'auto',
      max_words_per_cue: opts.maxWordsPerCue ?? null,
      max_chars_per_cue: opts.maxCharsPerCue ?? null,
      offset_sec: opts.offsetSec ?? 0,
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

/** Highlights source code via native Rust syntect + two-face (100+ languages, 30+ themes). */
export async function highlightCode(
  code: string,
  opts: { language?: string; theme?: string } & InvokeOptions = {},
): Promise<HighlightedCode> {
  return _invokeEngine<HighlightedCode>(
    {
      op: 'highlight_code',
      code,
      language: opts.language ?? 'txt',
      theme: opts.theme ?? 'OneHalfDark',
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

/** Returns the live JSON Schema Draft 2020-12 generated directly from the Rust IR definitions. */
export async function sceneSchema(opts: InvokeOptions = {}): Promise<Record<string, unknown>> {
  return _invokeEngine<Record<string, unknown>>({ op: 'schema' }, opts);
}

/** Compares two rendered images using IQA SSIM/PSNR and optional per-pixel difference heatmap output. */
export async function compareImages(
  pathA: string,
  pathB: string,
  opts: { diffOutputPath?: string; channelThreshold?: number } & InvokeOptions = {},
): Promise<ImageDiffReport> {
  return _invokeEngine<ImageDiffReport>(
    {
      op: 'compare_images',
      path_a: path.resolve(pathA),
      path_b: path.resolve(pathB),
      diff_output_path: opts.diffOutputPath !== undefined ? path.resolve(opts.diffOutputPath) : null,
      channel_threshold: opts.channelThreshold ?? 1,
    },
    { session: opts.session, signal: opts.signal, timeoutMs: opts.timeoutMs, onStderr: opts.onStderr },
  );
}

/** Inspects native engine binary resolution, runtime probe, FFmpeg encoders, and GPU availability. */
export async function doctor(opts: InvokeOptions = {}): Promise<DoctorReport> {
  const checks: DoctorCheckItem[] = [];
  let binaryPath: string | null = null;
  try {
    binaryPath = _resolveEngineBinary();
    checks.push({ name: 'native_binary', ok: true, detail: binaryPath });
  } catch (err) {
    checks.push({
      name: 'native_binary',
      ok: false,
      detail: err instanceof Error ? err.message : String(err),
    });
  }

  let report: HostProbeReport | null = null;
  if (binaryPath !== null) {
    try {
      report = await probe(opts);
      checks.push({
        name: 'engine_probe',
        ok: true,
        detail: `engine=${report.engine_version}, protocol=${report.protocol_version}, backend=${report.gpu_backend}`,
      });
    } catch (err) {
      checks.push({
        name: 'engine_probe',
        ok: false,
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  } else {
    checks.push({ name: 'engine_probe', ok: false, detail: 'skipped (missing native binary)' });
  }

  const ffmpegOk = (report?.media.available_video_encoders.length ?? 0) > 0;
  checks.push({
    name: 'ffmpeg_media',
    ok: ffmpegOk,
    detail: ffmpegOk
      ? `encoders=${report!.media.available_video_encoders.slice(0, 6).join(',')}`
      : 'no available video encoders reported',
  });

  if (report) {
    checks.push({
      name: 'gpu',
      ok: report.gpu_available,
      detail: report.gpu_device ? `${report.gpu_backend} (${report.gpu_device})` : report.gpu_backend,
    });
  }

  return {
    ok: binaryPath !== null && report !== null && ffmpegOk,
    sdk_name: '@framex/sdk',
    node_version: process.version,
    platform: process.platform,
    arch: process.arch,
    binary_path: binaryPath,
    engine_version: report?.engine_version ?? null,
    protocol_version: report?.protocol_version ?? null,
    gpu_available: report?.gpu_available ?? null,
    gpu_backend: report?.gpu_backend ?? null,
    gpu_device: report?.gpu_device ?? null,
    ffmpeg_ok: ffmpegOk,
    checks,
  };
}
