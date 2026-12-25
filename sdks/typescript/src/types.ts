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

export interface CornerPinSpec {
  src?: [Point2, Point2, Point2, Point2] | null;
  dst: [AnimatedPoint2, AnimatedPoint2, AnimatedPoint2, AnimatedPoint2];
}

export interface MotionPathSpec {
  d: AnimatedString;
  progress: AnimatedNumber;
  auto_rotate?: boolean;
  rotation_offset_deg?: number;
}

export interface CornerRadiiSpec {
  top_left: AnimatedNumber;
  top_right: AnimatedNumber;
  bottom_right: AnimatedNumber;
  bottom_left: AnimatedNumber;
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
  motion_path?: MotionPathSpec | null;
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
  backdrop_blur?: AnimatedNumber;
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
      corner_radii?: CornerRadiiSpec | null;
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
  fill?: PaintFill | null;
  width: AnimatedNumber;
  cap?: StrokeCap;
  join?: StrokeJoin;
  dash?: number[];
  dash_offset?: AnimatedNumber;
}

export type TextAlign = 'left' | 'center' | 'right';
export type TextDecoration = 'none' | 'underline' | 'line_through' | 'overline';
export type FitMode = 'contain' | 'cover' | 'fill';
export type VideoOverflow = 'hold' | 'loop' | 'transparent';

export type LayoutDisplay = 'flex' | 'grid';
export type FlexDirection = 'row' | 'column' | 'row_reverse' | 'column_reverse';
export type FlexWrap = 'no_wrap' | 'wrap' | 'wrap_reverse';
export type LayoutAlignItems =
  | 'normal'
  | 'start'
  | 'end'
  | 'flex_start'
  | 'flex_end'
  | 'center'
  | 'baseline'
  | 'stretch';
export type LayoutAlignContent =
  | 'normal'
  | 'start'
  | 'end'
  | 'flex_start'
  | 'flex_end'
  | 'center'
  | 'stretch'
  | 'space_between'
  | 'space_evenly'
  | 'space_around';
export type LayoutPosition = 'relative' | 'absolute';

export type LayoutLength =
  | { unit: 'auto' }
  | { unit: 'px'; value: AnimatedNumber }
  | { unit: 'percent'; value: AnimatedNumber };

export interface LayoutEdges {
  top?: LayoutLength;
  right?: LayoutLength;
  bottom?: LayoutLength;
  left?: LayoutLength;
}

export type LayoutTrackMin =
  | { unit: 'auto' }
  | { unit: 'min_content' }
  | { unit: 'max_content' }
  | { unit: 'px'; value: number }
  | { unit: 'percent'; value: number };

export type LayoutTrackMax =
  | { unit: 'auto' }
  | { unit: 'min_content' }
  | { unit: 'max_content' }
  | { unit: 'px'; value: number }
  | { unit: 'percent'; value: number }
  | { unit: 'fr'; value: number };

export type LayoutTrack =
  | { unit: 'auto' }
  | { unit: 'px'; value: number }
  | { unit: 'percent'; value: number }
  | { unit: 'fr'; value: number }
  | { unit: 'min_content' }
  | { unit: 'max_content' }
  | { unit: 'min_max'; min: LayoutTrackMin; max: LayoutTrackMax };

export type GridPlacementSpec =
  | { kind: 'auto' }
  | { kind: 'line'; index: number }
  | { kind: 'span'; count: number };

export interface GridLineSpec {
  start?: GridPlacementSpec;
  end?: GridPlacementSpec;
}

export interface LayoutItemSpec {
  width?: LayoutLength;
  height?: LayoutLength;
  min_width?: LayoutLength;
  max_width?: LayoutLength;
  min_height?: LayoutLength;
  max_height?: LayoutLength;
  margin?: LayoutEdges;
  flex_grow?: number;
  flex_shrink?: number;
  flex_basis?: LayoutLength;
  align_self?: LayoutAlignItems | null;
  justify_self?: LayoutAlignItems | null;
  position?: LayoutPosition;
  inset?: LayoutEdges;
  aspect_ratio?: number | null;
  grid_column?: GridLineSpec;
  grid_row?: GridLineSpec;
}

export interface TextRunSpec {
  text: AnimatedString;
  font_family: string;
  font_size: number;
  font_weight?: number;
  italic?: boolean;
  color: AnimatedColor;
  background_color?: AnimatedColor | null;
  decoration?: TextDecoration;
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
      corner_radii?: CornerRadiiSpec | null;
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
      italic?: boolean;
      color?: AnimatedColor;
      background_color?: AnimatedColor | null;
      decoration?: TextDecoration;
      align?: TextAlign;
      letter_spacing?: number;
      stroke?: StrokeSpec | null;
      shadow?: DropShadowSpec | null;
      max_lines?: number | null;
      ellipsis?: string | null;
    }
  | {
      type: 'image';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
      corner_radii?: CornerRadiiSpec | null;
      src_rect?: SourceRectSpec | null;
      sprite_sheet?: SpriteSheetSpec | null;
      trim_start_sec?: number;
      playback_rate?: number;
      overflow?: VideoOverflow;
    }
  | {
      type: 'image_sequence';
      asset_id: string;
      width: AnimatedNumber;
      height: AnimatedNumber;
      fit?: FitMode;
      radius?: AnimatedNumber;
      corner_radii?: CornerRadiiSpec | null;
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
      corner_radii?: CornerRadiiSpec | null;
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
      corner_radii?: CornerRadiiSpec | null;
      trim_start_sec?: number;
      playback_rate?: number;
      frame?: AnimatedNumber | null;
      overflow?: VideoOverflow;
    }
  | {
      type: 'layout';
      display?: LayoutDisplay;
      width?: LayoutLength;
      height?: LayoutLength;
      padding?: LayoutEdges;
      row_gap?: AnimatedNumber;
      column_gap?: AnimatedNumber;
      flex_direction?: FlexDirection;
      flex_wrap?: FlexWrap;
      justify_content?: LayoutAlignContent;
      align_items?: LayoutAlignItems;
      justify_items?: LayoutAlignItems;
      align_content?: LayoutAlignContent;
      grid_template_columns?: LayoutTrack[];
      grid_template_rows?: LayoutTrack[];
      radius?: AnimatedNumber;
      corner_radii?: CornerRadiiSpec | null;
      fill?: PaintFill | null;
      stroke?: StrokeSpec | null;
      clip_content?: boolean;
      children: LayerNode[];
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
  layout?: LayoutItemSpec | null;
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
  audio_tracks: AudioTrack[];
  frame_keys: Array<string | null> | null;
  layers: LayerNode[];
}

export type VideoCodec = 'h264' | 'h265' | 'vp9' | 'prores4444' | 'gif' | 'webp';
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

export interface TextMetrics {
  width: number;
  height: number;
  max_intrinsic_width: number;
  min_intrinsic_width: number;
  line_count: number;
  did_exceed_max_lines: boolean;
}

export interface FitTextResult {
  font_size: number;
  metrics: TextMetrics;
  fits: boolean;
}

export interface LayoutNodeRect {
  id: string;
  kind: string;
  x: number;
  y: number;
  width: number;
  height: number;
  clipped: boolean;
}

export interface LayoutWarning {
  layer_id: string;
  code: string;
  message: string;
  rect: [number, number, number, number];
}

export interface FrameLayoutReport {
  frame: number;
  nodes: LayoutNodeRect[];
  warnings: LayoutWarning[];
}

export interface LayoutInspectResult {
  frames: FrameLayoutReport[];
}

export interface VideoStreamInfo {
  width: number;
  height: number;
  fps: number;
  codec: string;
  pix_fmt: string;
  has_alpha: boolean;
  bit_rate: number | null;
  frame_count: number | null;
  rotation_deg: number;
  is_animated: boolean;
}

export interface AudioStreamInfo {
  codec: string;
  sample_rate: number;
  channels: number;
  bit_rate: number | null;
  duration_sec: number | null;
}

export interface MediaInfo {
  path: string;
  media_type: 'video' | 'audio' | 'image' | string;
  format_name: string;
  size_bytes: number;
  duration_sec: number | null;
  bit_rate: number | null;
  video: VideoStreamInfo | null;
  audio: AudioStreamInfo | null;
}

export interface AudioAnalysisReport {
  path: string;
  sample_rate: number;
  channels: number;
  duration_sec: number;
  fps: number;
  total_frames: number;
  fft_size: number;
  num_bands: number;
  rms: number[];
  peak: number[];
  db: number[];
  bands: number[][];
  onset_strength: number[];
  beats: number[];
  beat_times_sec: number[];
  estimated_bpm: number | null;
}

export interface CaptionWord {
  text: string;
  start_sec: number;
  end_sec: number;
}

export interface CaptionCue {
  index: number;
  start_sec: number;
  end_sec: number;
  text: string;
  words: CaptionWord[];
}

export interface ParsedCaptions {
  format: string;
  cue_count: number;
  duration_sec: number;
  cues: CaptionCue[];
}

export interface HighlightedToken {
  text: string;
  color: ColorRgba;
  bold: boolean;
  italic: boolean;
  underline: boolean;
}

export interface HighlightedLine {
  line_number: number;
  text: string;
  tokens: HighlightedToken[];
}

export interface HighlightedCode {
  language: string;
  theme: string;
  background: ColorRgba;
  foreground: ColorRgba;
  line_count: number;
  lines: HighlightedLine[];
}

export interface PreviewReadyInfo {
  url: string;
  host: string;
  port: number;
  scene_id: string;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  backend: string;
  has_audio: boolean;
}

export interface PreviewHandle extends PreviewReadyInfo {
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

export interface StillBytesResult {
  frame: number;
  width: number;
  height: number;
  bytes: number;
  png_base64: string;
  backend: string;
  fallback_reason: string | null;
  elapsed_ms: number;
}

export interface ImageDiffReport {
  width: number;
  height: number;
  identical: boolean;
  ssim: number;
  psnr_db: number | null;
  max_channel_diff: number;
  mean_abs_diff: number;
  diff_pixel_ratio: number;
  diff_output_path: string | null;
}

export interface DoctorCheckItem {
  name: string;
  ok: boolean;
  detail: string;
}

export interface DoctorReport {
  ok: boolean;
  sdk_name: string;
  node_version: string;
  platform: string;
  arch: string;
  binary_path: string | null;
  engine_version: string | null;
  protocol_version: number | null;
  gpu_available: boolean | null;
  gpu_backend: string | null;
  gpu_device: string | null;
  ffmpeg_ok: boolean;
  checks: DoctorCheckItem[];
}
