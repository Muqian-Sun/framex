/**
 * Ergonomic TypeScript SDK authoring layer: Composition, SequenceBuilder, color parsing,
 * declarative animations (`anim.*`), and SDK-sampled dynamic curves.
 */

import path from 'node:path';
import { FramexSession, _invokeEngine } from './runtime.js';
import type {
  AnimatedColor,
  AnimatedNumber,
  AnimatedPoint2,
  AnimatedPoint3,
  AnimatedString,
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
  Diagnostic,
  DropShadowSpec,
  EasingSpec,
  Extrapolation,
  FitMode,
  GradientStop,
  GridResult,
  HostProbeReport,
  ImageTileMode,
  LayerFilter,
  LayerNode,
  Light25dSpec,
  MatteMode,
  MatteSpec,
  MeshWarpMode,
  MotionBlurSpec,
  NumberOrAnim,
  OutlineFilterSpec,
  OutputSpec,
  PaintFill,
  Point2,
  ProgressEvent,
  RenderOptions,
  RenderResult,
  SceneDocument,
  ShaderUniformValue,
  SkslShaderSpec,
  SourceRectSpec,
  SpringConfig,
  SpriteSheetSpec,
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

export type Point2Input =
  | { x: NumberOrAnim; y: NumberOrAnim }
  | [NumberOrAnim, NumberOrAnim];

export interface CornerPinInput {
  src?: [Point2, Point2, Point2, Point2];
  dst: [Point2Input, Point2Input, Point2Input, Point2Input];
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
      radius?: NumberOrAnim;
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
  cornerPin?: CornerPinInput;
  blendMode?: BlendMode;
  blur?: NumberOrAnim;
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
  color: ColorOrAnim;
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
    return {
      kind: 'rect',
      x: toAnimNum(clip.x, 0, duration),
      y: toAnimNum(clip.y, 0, duration),
      width: toAnimNum(clip.width, 0, duration),
      height: toAnimNum(clip.height, 0, duration),
      radius: toAnimNum(clip.radius, 0, duration),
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

  private buildMatte(matte: MatteInput | undefined): MatteSpec | null {
    if (!matte) return null;
    const mode: MatteMode = matte.mode ?? 'alpha';
    if ('layer' in matte) {
      return { mode, layer: matte.layer };
    }
    const matteLayers: LayerNode[] = [];
    matte.build(new SequenceBuilder(matteLayers, this.from, this.duration, this.nextId));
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
    };
    const filter: LayerFilter | null =
      props.blur !== undefined ||
      props.shadow !== undefined ||
      props.colorAdjust !== undefined ||
      props.outline !== undefined ||
      props.shader !== undefined
        ? {
            blur_sigma: toAnimNum(props.blur, 0, this.duration),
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
        shadow: toShadow(props.textShadow, this.duration),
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
      srcRect?: SourceRectInput;
      spriteSheet?: SpriteSheetInput;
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
        src_rect: toSourceRect(props.srcRect, this.duration),
        sprite_sheet: toSpriteSheet(props.spriteSheet, this.duration),
      },
    });
    return this;
  }

  imageSequence(
    props: CommonLayerProps & {
      assetId: string;
      width: NumberOrAnim;
      height: NumberOrAnim;
      fit?: FitMode;
      radius?: NumberOrAnim;
      fps?: number;
      frameIndex?: NumberOrAnim;
      overflow?: VideoOverflow;
      srcRect?: SourceRectInput;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'image_sequence',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: toAnimNum(props.radius, 0, this.duration),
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
      width: NumberOrAnim;
      height: NumberOrAnim;
      fit?: FitMode;
      radius?: NumberOrAnim;
      trimStartSec?: number;
      playbackRate?: number;
      frame?: NumberOrAnim;
      overflow?: VideoOverflow;
    },
  ): this {
    this.layers.push({
      ...this.buildCommon(props),
      kind: {
        type: 'lottie',
        asset_id: props.assetId,
        width: toAnimNum(props.width, 0, this.duration),
        height: toAnimNum(props.height, 0, this.duration),
        fit: props.fit ?? 'contain',
        radius: toAnimNum(props.radius, 0, this.duration),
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
    buildChildren(new SequenceBuilder(children, this.from, this.duration, this.nextId));
    this.layers.push({
      ...this.buildCommon(props),
      kind: { type: 'group', children, preserve_3d: props.preserve3d ?? false },
    });
    return this;
  }
}

export class Composition {
  private readonly doc: SceneDocument;
  private readonly session?: FramexSession;
  private layerSeq = 0;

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
    const seq = new SequenceBuilder(this.doc.layers, from, duration, () => `layer_${++this.layerSeq}`);
    build(seq);
    return this;
  }

  toSceneDocument(): SceneDocument {
    return this.doc;
  }

  async validate(opts: { session?: FramexSession } = {}): Promise<{ valid: boolean; diagnostics: Diagnostic[] }> {
    return _invokeEngine(
      { op: 'validate', scene: this.doc },
      { session: opts.session ?? this.session },
    );
  }

  async still(
    outputPath: string,
    opts: { frame?: number; scale?: number; backend?: BackendPreference; session?: FramexSession } = {},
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
      { session: opts.session ?? this.session },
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
      { session: opts.session ?? this.session },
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
    return _invokeEngine<RenderResult>(
      { op: 'render', scene: this.doc, options: renderOptions },
      { session: opts.session ?? this.session, onProgress },
    );
  }
}

export async function probe(opts: { session?: FramexSession } = {}): Promise<HostProbeReport> {
  return _invokeEngine<HostProbeReport>({ op: 'probe' }, opts);
}
