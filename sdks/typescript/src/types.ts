/**
 * Strict TypeScript IR types matching Rust `framex-ir` protocol v1.
 */

export const PROTOCOL_MAGIC = 'FRMX';
export const PROTOCOL_VERSION = 1;

export interface ColorRgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

export type ColorInput = string | ColorRgba;

export type Extrapolation = 'clamp' | 'extend' | 'identity';

export type EasingSpec =
  | { type: 'linear' }
  | { type: 'quad_in' }
  | { type: 'quad_out' }
  | { type: 'quad_in_out' }
  | { type: 'cubic_in' }
  | { type: 'cubic_out' }
  | { type: 'cubic_in_out' }
  | { type: 'expo_out' }
  | { type: 'back_out' }
  | { type: 'cubic_bezier'; x1: number; y1: number; x2: number; y2: number };

export interface SpringConfig {
  damping?: number;
  stiffness?: number;
  mass?: number;
  overshoot_clamping?: boolean;
}

export type AnimatedNumber =
  | { kind: 'constant'; value: number }
  | {
      kind: 'interpolate';
      input_range: number[];
      output_range: number[];
      easing?: EasingSpec;
      extrapolate_left?: Extrapolation;
      extrapolate_right?: Extrapolation;
    }
  | { kind: 'spring'; from?: number; to?: number; delay?: number; config?: SpringConfig }
  | { kind: 'samples'; values: number[] };

export type NumberOrAnim = number | AnimatedNumber | ((localFrame: number) => number);

export type AnimatedColor =
  | { kind: 'solid'; color: ColorRgba }
  | { kind: 'keyframes'; frames: number[]; colors: ColorRgba[]; easing?: EasingSpec }
  | { kind: 'samples'; colors: ColorRgba[] };

export type ColorOrAnim = ColorInput | AnimatedColor;

export type AnimatedString =
  | { kind: 'static'; value: string }
  | { kind: 'samples'; values: string[] };

export type StringOrAnim = string | AnimatedString | ((localFrame: number) => string);

export interface TransformSpec {
  x: AnimatedNumber;
  y: AnimatedNumber;
  scale_x: AnimatedNumber;
  scale_y: AnimatedNumber;
  rotation_deg: AnimatedNumber;
  anchor_x: AnimatedNumber;
  anchor_y: AnimatedNumber;
  opacity: AnimatedNumber;
}

export type BlendMode =
  | 'src_over'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'darken'
  | 'lighten'
  | 'color_dodge'
  | 'color_burn'
  | 'hard_light'
  | 'soft_light'
  | 'difference'
  | 'exclusion'
  | 'plus';

export interface DropShadowSpec {
  offset_x: number;
  offset_y: number;
  blur: number;
  color: ColorRgba;
}

export interface LayerFilter {
  blur_sigma: AnimatedNumber;
  shadow?: DropShadowSpec | null;
}

export type ClipSpec =
  | { kind: 'rect'; x: number; y: number; width: number; height: number; radius?: number }
  | { kind: 'circle'; cx: number; cy: number; radius: number }
  | { kind: 'svg_path'; d: string };

export interface GradientStop {
  offset: number;
  color: ColorRgba;
}

export type PaintFill =
  | { kind: 'solid'; color: AnimatedColor }
  | { kind: 'linear_gradient'; x0: number; y0: number; x1: number; y1: number; stops: GradientStop[] }
  | { kind: 'radial_gradient'; cx: number; cy: number; radius: number; stops: GradientStop[] }
  | { kind: 'sweep_gradient'; cx: number; cy: number; stops: GradientStop[] };

export type StrokeCap = 'butt' | 'round' | 'square';
export type StrokeJoin = 'miter' | 'round' | 'bevel';

export interface StrokeSpec {
  color: AnimatedColor;
  width: AnimatedNumber;
  cap?: StrokeCap;
  join?: StrokeJoin;
  dash?: number[];
}

export type TextAlign = 'left' | 'center' | 'right';
export type FitMode = 'contain' | 'cover' | 'fill';
export type VideoOverflow = 'hold' | 'loop' | 'transparent';

export interface TextRunSpec {
  text: AnimatedString;
  font_family: string;
  font_size: number;
  font_weight?: number;
  color: AnimatedColor;
  letter_spacing?: number;
  stroke?: StrokeSpec | null;
}

export interface Point2 {
  x: number;
  y: number;
}

export type LayerKind =
  | { type: 'group'; children: LayerNode[] }
  | {
      type: 'rect';
      width: AnimatedNumber;
      height: AnimatedNumber;
      radius?: AnimatedNumber;
      fill?: PaintFill | null;
      stroke?: StrokeSpec | null;
    }
  | { type: 'circle'; radius: AnimatedNumber; fill?: PaintFill | null; stroke?: StrokeSpec | null }
  | { type: 'polygon'; points: Point2[]; closed?: boolean; fill?: PaintFill | null; stroke?: StrokeSpec | null }
  | { type: 'path'; d: string; fill?: PaintFill | null; stroke?: StrokeSpec | null }
  | {
      type: 'text';
      text?: AnimatedString;
      runs?: TextRunSpec[];
      max_width?: number | null;
      line_height?: number | null;
      font_family?: string;
      font_size?: number;
      font_weight?: number;
      color?: AnimatedColor;
      align?: TextAlign;
      letter_spacing?: number;
      stroke?: StrokeSpec | null;
      shadow?: DropShadowSpec | null;
      max_lines?: number | null;
    }
  | {
      type: 'image';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
    }
  | {
      type: 'video';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
      trim_start_sec?: number;
      playback_rate?: number;
      overflow?: VideoOverflow;
      include_audio?: boolean;
      audio_volume?: number;
    };

export interface LayerNode {
  id: string;
  from: number;
  duration: number;
  visible?: boolean;
  cache_key?: string | null;
  transform: TransformSpec;
  blend_mode?: BlendMode;
  filter?: LayerFilter | null;
  clip?: ClipSpec | null;
  kind: LayerKind;
}

export interface AudioTrack {
  path: string;
  start_frame?: number;
  volume?: number;
  trim_start_sec?: number;
  duration_sec?: number | null;
  fade_in_sec?: number;
  fade_out_sec?: number;
  playback_rate?: number;
  loop_audio?: boolean;
}

export interface SceneDocument {
  id: string;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  background: ColorRgba | null;
  fonts: Array<{ family: string; path: string }>;
  images: Array<{ id: string; path: string }>;
  videos: Array<{ id: string; path: string }>;
  audio_tracks: AudioTrack[];
  frame_keys: Array<string | null> | null;
  layers: LayerNode[];
}

export type VideoCodec = 'h264' | 'h265' | 'vp9' | 'prores4444';
export type EncoderPreference =
  | { mode: 'auto' }
  | { mode: 'hardware' }
  | { mode: 'software' }
  | { mode: 'named'; name: string };
export type BackendPreference = 'auto' | 'gpu' | 'cpu';

export interface CropSpec {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OutputSpec {
  output_path: string;
  codec?: VideoCodec;
  encoder?: EncoderPreference;
  alpha?: boolean;
  width?: number | null;
  height?: number | null;
  crop?: CropSpec | null;
  bitrate?: number | null;
  crf?: number | null;
  gop?: number | null;
  preset?: string | null;
  audio_bitrate?: number | null;
  audio_sample_rate?: number | null;
}

export interface RenderOptions {
  scale?: number;
  start_frame?: number | null;
  end_frame?: number | null;
  backend?: BackendPreference;
  workers?: number | null;
  chunks?: number | null;
  muted?: boolean;
  cache_budget_mb?: number | null;
  outputs: OutputSpec[];
}

export interface Diagnostic {
  path: string;
  code: string;
  message: string;
}

export interface HostProbeReport {
  engine_version: string;
  protocol_version: number;
  gpu_available: boolean;
  gpu_backend: string;
  gpu_device: string | null;
  gpu_detail: string;
  media: {
    cpu_cores: number;
    os: string;
    arch: string;
    available_video_encoders: string[];
    available_hardware_encoders: string[];
    available_hardware_decoders: string[];
    available_audio_encoders: string[];
  };
}

export interface ProgressEvent {
  done: number;
  total: number;
  fps: number;
  backend: string;
}

export interface StillResult {
  output_path: string;
  frame: number;
  width: number;
  height: number;
  bytes: number;
  backend: string;
  fallback_reason: string | null;
  elapsed_ms: number;
}

export interface GridResult {
  output_path: string;
  frames: number;
  width: number;
  height: number;
  bytes: number;
  backend: string;
  elapsed_ms: number;
}

export interface EncodedOutputInfo {
  output_path: string;
  encoder: string;
  is_hardware: boolean;
  width: number;
  height: number;
  bytes: number;
  alpha: boolean;
}

export interface RenderResult {
  scene_id: string;
  frames_rendered: number;
  dedup_hits: number;
  pixel_width: number;
  pixel_height: number;
  backend: string;
  fallback_reason: string | null;
  chunks: number;
  workers: number;
  elapsed_sec: number;
  fps: number;
  outputs: EncodedOutputInfo[];
}
