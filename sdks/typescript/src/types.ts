/**
 * Strict TypeScript IR types matching Rust `framex-ir` protocol v1.
 */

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

export interface AnimatedPoint2 {
  x: AnimatedNumber;
  y: AnimatedNumber;
}

export interface Point3 {
  x: number;
  y: number;
  z: number;
}

export interface AnimatedPoint3 {
  x: AnimatedNumber;
  y: AnimatedNumber;
  z: AnimatedNumber;
}

export interface Model3dAsset {
  id: string;
  path: string;
}

export interface CornerPinSpec {
  src?: [Point2, Point2, Point2, Point2] | null;
  dst: [AnimatedPoint2, AnimatedPoint2, AnimatedPoint2, AnimatedPoint2];
}

export interface TransformSpec {
  x: AnimatedNumber;
  y: AnimatedNumber;
  z?: AnimatedNumber;
  scale_x: AnimatedNumber;
  scale_y: AnimatedNumber;
  skew_x_deg?: AnimatedNumber;
  skew_y_deg?: AnimatedNumber;
  rotation_deg: AnimatedNumber;
  rotate_x_deg?: AnimatedNumber;
  rotate_y_deg?: AnimatedNumber;
  perspective?: AnimatedNumber;
  anchor_x: AnimatedNumber;
  anchor_y: AnimatedNumber;
  anchor_z?: AnimatedNumber;
  opacity: AnimatedNumber;
  backface_culling?: boolean;
  corner_pin?: CornerPinSpec | null;
}

export type BlendMode =
  | 'src_over'
  | 'clear'
  | 'src'
  | 'dst'
  | 'dst_over'
  | 'src_in'
  | 'dst_in'
  | 'src_out'
  | 'dst_out'
  | 'src_a_top'
  | 'dst_a_top'
  | 'xor'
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
  | 'plus'
  | 'modulate';

export interface DropShadowSpec {
  offset_x: AnimatedNumber;
  offset_y: AnimatedNumber;
  blur: AnimatedNumber;
  color: AnimatedColor;
}

export interface ColorAdjustSpec {
  brightness?: AnimatedNumber;
  contrast?: AnimatedNumber;
  saturation?: AnimatedNumber;
  hue_rotate_deg?: AnimatedNumber;
  exposure?: AnimatedNumber;
  matrix?: number[] | null;
}

export interface OutlineFilterSpec {
  width: AnimatedNumber;
  color: AnimatedColor;
  blur?: AnimatedNumber;
}

export type ShaderUniformValue =
  | { type: 'float'; value: AnimatedNumber }
  | { type: 'vec2'; x: AnimatedNumber; y: AnimatedNumber }
  | { type: 'vec3'; x: AnimatedNumber; y: AnimatedNumber; z: AnimatedNumber }
  | { type: 'vec4'; x: AnimatedNumber; y: AnimatedNumber; z: AnimatedNumber; w: AnimatedNumber }
  | { type: 'color'; value: AnimatedColor }
  | { type: 'int'; value: number };

export interface SkslShaderSpec {
  sksl: string;
  child_name?: string;
  sample_radius?: number;
  uniforms?: Record<string, ShaderUniformValue>;
  image_uniforms?: Record<string, string>;
}

export interface LayerFilter {
  blur_sigma: AnimatedNumber;
  shadow?: DropShadowSpec | null;
  color_adjust?: ColorAdjustSpec | null;
  outline?: OutlineFilterSpec | null;
  shader?: SkslShaderSpec | null;
}

export type ClipSpec =
  | {
      kind: 'rect';
      x: AnimatedNumber;
      y: AnimatedNumber;
      width: AnimatedNumber;
      height: AnimatedNumber;
      radius?: AnimatedNumber;
      invert?: boolean;
    }
  | {
      kind: 'circle';
      cx: AnimatedNumber;
      cy: AnimatedNumber;
      radius: AnimatedNumber;
      invert?: boolean;
    }
  | { kind: 'svg_path'; d: AnimatedString; invert?: boolean };

export type MatteMode = 'alpha' | 'alpha_inverted' | 'luma' | 'luma_inverted';

export interface MatteSpec {
  mode: MatteMode;
  layer: LayerNode;
}

export type ImageTileMode = 'repeat' | 'clamp' | 'mirror' | 'decal';

export interface GradientStop {
  offset: AnimatedNumber;
  color: AnimatedColor;
}

export type PaintFill =
  | { kind: 'solid'; color: AnimatedColor }
  | {
      kind: 'linear_gradient';
      x0: AnimatedNumber;
      y0: AnimatedNumber;
      x1: AnimatedNumber;
      y1: AnimatedNumber;
      stops: GradientStop[];
    }
  | {
      kind: 'radial_gradient';
      cx: AnimatedNumber;
      cy: AnimatedNumber;
      radius: AnimatedNumber;
      stops: GradientStop[];
    }
  | { kind: 'sweep_gradient'; cx: AnimatedNumber; cy: AnimatedNumber; stops: GradientStop[] }
  | {
      kind: 'image_pattern';
      asset_id: string;
      tile_x?: ImageTileMode;
      tile_y?: ImageTileMode;
      scale_x?: AnimatedNumber;
      scale_y?: AnimatedNumber;
      offset_x?: AnimatedNumber;
      offset_y?: AnimatedNumber;
      rotation_deg?: AnimatedNumber;
    }
  | ({ kind: 'sksl' } & SkslShaderSpec);

export type StrokeCap = 'butt' | 'round' | 'square';
export type StrokeJoin = 'miter' | 'round' | 'bevel';

export interface StrokeSpec {
  color: AnimatedColor;
  width: AnimatedNumber;
  cap?: StrokeCap;
  join?: StrokeJoin;
  dash?: number[];
  dash_offset?: AnimatedNumber;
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

export interface SourceRectSpec {
  x: AnimatedNumber;
  y: AnimatedNumber;
  width: AnimatedNumber;
  height: AnimatedNumber;
}

export interface SpriteSheetSpec {
  cols: number;
  rows: number;
  cell_index: AnimatedNumber;
}

export interface ImageSequenceAsset {
  id: string;
  paths?: string[];
  path_template?: string | null;
  start_number?: number;
  count?: number;
}

export interface LottieAsset {
  id: string;
  path: string;
}

export interface CameraSpec {
  x: AnimatedNumber;
  y: AnimatedNumber;
  z?: AnimatedNumber;
  zoom: AnimatedNumber;
  rotation_deg?: AnimatedNumber;
  rotate_x_deg?: AnimatedNumber;
  rotate_y_deg?: AnimatedNumber;
  perspective?: AnimatedNumber;
  pivot_x?: AnimatedNumber | null;
  pivot_y?: AnimatedNumber | null;
  look_at?: AnimatedPoint3 | null;
  fov_deg?: AnimatedNumber | null;
  focus_z?: AnimatedNumber;
  aperture?: AnimatedNumber;
  max_dof_blur?: number;
}

export interface Light25dSpec {
  direction?: AnimatedPoint3;
  ambient?: AnimatedNumber;
  diffuse?: AnimatedNumber;
  specular?: AnimatedNumber;
  shininess?: AnimatedNumber;
  color?: AnimatedColor;
}

export interface Camera3dSpec {
  position?: AnimatedPoint3;
  target?: AnimatedPoint3;
  up?: Point3;
  fov_deg?: AnimatedNumber;
  near?: number;
  far?: number;
}

export type Light3dSpec =
  | {
      kind: 'directional';
      direction: AnimatedPoint3;
      color?: AnimatedColor;
      intensity?: AnimatedNumber;
    }
  | {
      kind: 'point';
      position: AnimatedPoint3;
      color?: AnimatedColor;
      intensity?: AnimatedNumber;
      range?: AnimatedNumber;
    };

export interface ContactShadowSpec {
  y?: number;
  opacity?: number;
  scale?: number;
  blur?: number;
  max_height?: number;
  color?: ColorRgba;
}

export interface Transform3dSpec {
  position?: AnimatedPoint3;
  rotation_deg?: AnimatedPoint3;
  scale?: AnimatedPoint3;
  pivot?: AnimatedPoint3;
}

export interface Material3dSpec {
  base_color?: AnimatedColor;
  metallic?: AnimatedNumber;
  roughness?: AnimatedNumber;
  emissive?: AnimatedColor;
  emissive_intensity?: AnimatedNumber;
  opacity?: AnimatedNumber;
  double_sided?: boolean;
  texture_asset_id?: string | null;
  video_trim_start_sec?: number;
  video_playback_rate?: number;
  video_overflow?: VideoOverflow;
  uv_scale?: [number, number];
}

export type Geometry3dSpec =
  | {
      shape: 'box';
      width: AnimatedNumber;
      height: AnimatedNumber;
      depth: AnimatedNumber;
      radius?: AnimatedNumber;
    }
  | { shape: 'sphere'; radius: AnimatedNumber; sectors?: number; stacks?: number }
  | {
      shape: 'cylinder';
      radius_top: AnimatedNumber;
      radius_bottom: AnimatedNumber;
      height: AnimatedNumber;
      sectors?: number;
    }
  | {
      shape: 'torus';
      radius: AnimatedNumber;
      tube_radius: AnimatedNumber;
      radial_segments?: number;
      tubular_segments?: number;
    }
  | { shape: 'plane'; width: AnimatedNumber; height: AnimatedNumber }
  | {
      shape: 'extrude';
      d: AnimatedString;
      depth: AnimatedNumber;
      bevel?: AnimatedNumber;
      center?: boolean;
      curve_scale?: number;
    };

export type Node3dKind =
  | { kind: 'group' }
  | {
      kind: 'mesh';
      geometry: Geometry3dSpec;
      material?: Material3dSpec;
      front_material?: Material3dSpec | null;
    }
  | {
      kind: 'model';
      asset_id: string;
      animation_index?: number | null;
      animation_time_sec?: AnimatedNumber | null;
      playback_rate?: number;
      loop_animation?: boolean;
      material_override?: Material3dSpec | null;
    };

export interface Node3dSpec {
  id: string;
  visible?: boolean;
  transform?: Transform3dSpec;
  kind: Node3dKind;
  children?: Node3dSpec[];
}

export interface ProjectedPoint2d {
  x: number;
  y: number;
  depth: number;
  visible: boolean;
}

export interface MotionBlurSpec {
  samples?: number;
  shutter_angle?: number;
  shutter_phase?: number;
}

export type MeshWarpMode =
  | {
      mode: 'coons_patch';
      cubics: [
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
      colors?: [AnimatedColor, AnimatedColor, AnimatedColor, AnimatedColor] | null;
      tex_coords?: [Point2, Point2, Point2, Point2] | null;
    }
  | {
      mode: 'grid';
      cols: number;
      rows: number;
      points: AnimatedPoint2[];
      colors?: AnimatedColor[] | null;
    };

export type LayerKind =
  | { type: 'group'; children: LayerNode[]; preserve_3d?: boolean }
  | {
      type: 'rect';
      width: AnimatedNumber;
      height: AnimatedNumber;
      radius?: AnimatedNumber;
      fill?: PaintFill | null;
      stroke?: StrokeSpec | null;
    }
  | { type: 'circle'; radius: AnimatedNumber; fill?: PaintFill | null; stroke?: StrokeSpec | null }
  | {
      type: 'polygon';
      points: AnimatedPoint2[];
      closed?: boolean;
      trim_start?: AnimatedNumber;
      trim_end?: AnimatedNumber;
      trim_offset?: AnimatedNumber;
      fill?: PaintFill | null;
      stroke?: StrokeSpec | null;
    }
  | {
      type: 'path';
      d: AnimatedString;
      trim_start?: AnimatedNumber;
      trim_end?: AnimatedNumber;
      trim_offset?: AnimatedNumber;
      fill?: PaintFill | null;
      stroke?: StrokeSpec | null;
    }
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
      src_rect?: SourceRectSpec | null;
      sprite_sheet?: SpriteSheetSpec | null;
    }
  | {
      type: 'image_sequence';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
      fps?: number | null;
      frame_index?: AnimatedNumber | null;
      overflow?: VideoOverflow;
      src_rect?: SourceRectSpec | null;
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
    }
  | {
      type: 'mesh_warp';
      asset_id?: string | null;
      src_rect?: SourceRectSpec | null;
      fill?: PaintFill | null;
      color_blend_mode?: BlendMode;
      mesh: MeshWarpMode;
    }
  | {
      type: 'lottie';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
      trim_start_sec?: number;
      playback_rate?: number;
      frame?: AnimatedNumber | null;
      overflow?: VideoOverflow;
    }
  | {
      type: 'scene3d';
      width: AnimatedNumber;
      height: AnimatedNumber;
      camera?: Camera3dSpec;
      ambient_color?: AnimatedColor;
      ambient_intensity?: AnimatedNumber;
      environment_intensity?: AnimatedNumber;
      lights?: Light3dSpec[];
      contact_shadow?: ContactShadowSpec | null;
      msaa?: number;
      nodes?: Node3dSpec[];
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
  matte?: MatteSpec | null;
  motion_blur?: MotionBlurSpec | null;
  receive_light?: boolean;
  kind: LayerKind;
}

export interface AudioTrack {
  path: string;
  start_frame?: number;
  volume?: AnimatedNumber;
  pan?: AnimatedNumber;
  lowpass_hz?: AnimatedNumber | null;
  highpass_hz?: AnimatedNumber | null;
  filter_q?: number;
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
  camera?: CameraSpec | null;
  preserve_3d?: boolean;
  light_25d?: Light25dSpec | null;
  motion_blur?: MotionBlurSpec | null;
  fonts: Array<{ family: string; path: string }>;
  images: Array<{ id: string; path: string }>;
  image_sequences: ImageSequenceAsset[];
  videos: Array<{ id: string; path: string }>;
  lotties: LottieAsset[];
  models_3d?: Model3dAsset[];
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
