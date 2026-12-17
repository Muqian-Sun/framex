//! Native zero-dependency True 3D engine:
//! - Binary `.glb` / JSON `.gltf` 2.0 (hierarchy, TRS + slerp keyframe animation, embedded textures) & `.obj` loader
//! - Procedural PBR geometry (`Box` with rounded screen-mapped bevel, `Sphere`, `Cylinder`, `Torus`, `Plane`, SVG `Extrude`)
//! - L1-tile-binned (`64x64`) perspective-correct `Depth32Float` Z-buffered 4x RGSS MSAA Cook-Torrance GGX PBR rasterizer
//! - Analytic 3-lobe studio HDRI IBL + soft contact shadows + live 2D `Image` / `Video` surface textures.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use framex_ir::{
    ColorRgba, Diagnostic, EvaluatedGeometry3d, EvaluatedLight3d,
    EvaluatedMaterial3d, EvaluatedNode3d, EvaluatedNode3dKind, EvaluatedScene3d,
    EvaluatedTexture3d, Point3, SceneDocument, VideoFrameKey,
};
use lru::LruCache;
use rayon::prelude::*;
use serde::Deserialize;
use skia_safe::gpu::DirectContext;
use skia_safe::{path, utils, AlphaType, Canvas, ColorType, Data, Image, ImageInfo, Paint, Rect, SamplingOptions};

use crate::assets::{AssetPool, DecodedVideoFrame, RenderError, SharedRgbaImage, StoredImageAsset};

const TILE_SIZE: usize = 32;

// ---------------------------------------------------------------------------
// 3D Linear Math (Right-handed +X right, +Y up, +Z toward default camera)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    fn from_p3(p: Point3) -> Self {
        Self { x: p.x, y: p.y, z: p.z }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    fn mul_s(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    fn len_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            self.mul_s(1.0 / l)
        } else {
            Self::new(0.0, 0.0, 1.0)
        }
    }

    #[inline]
    fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }
}

#[inline]
fn fast_inv_sqrt(x: f32) -> f32 {
    let xhalf = 0.5 * x;
    let y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    let y = y * (1.5 - xhalf * y * y);
    y * (1.5 - xhalf * y * y)
}

#[inline]
fn fast_normalize(v: Vec3) -> Vec3 {
    let l2 = v.len_sq();
    if l2 > 1e-12 {
        v.mul_s(fast_inv_sqrt(l2))
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct Quat {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Quat {
    const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline]
    fn normalize(self) -> Self {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l > 1e-6 {
            let inv = 1.0 / l;
            Self {
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
                w: self.w * inv,
            }
        } else {
            Self::IDENTITY
        }
    }

    fn slerp(self, mut b: Self, t: f32) -> Self {
        let mut dot = self.x * b.x + self.y * b.y + self.z * b.z + self.w * b.w;
        if dot < 0.0 {
            b = Self {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
            dot = -dot;
        }
        if dot > 0.9995 {
            return Self {
                x: self.x + (b.x - self.x) * t,
                y: self.y + (b.y - self.y) * t,
                z: self.z + (b.z - self.z) * t,
                w: self.w + (b.w - self.w) * t,
            }
            .normalize();
        }
        let theta_0 = dot.clamp(-1.0, 1.0).acos();
        let theta = theta_0 * t;
        let sin_theta = theta.sin();
        let sin_theta_0 = theta_0.sin().max(1e-6);
        let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
        let s1 = sin_theta / sin_theta_0;
        Self {
            x: self.x * s0 + b.x * s1,
            y: self.y * s0 + b.y * s1,
            z: self.z * s0 + b.z * s1,
            w: self.w * s0 + b.w * s1,
        }
        .normalize()
    }

    fn to_mat4(self) -> Mat4 {
        let q = self.normalize();
        let xx = q.x * q.x;
        let yy = q.y * q.y;
        let zz = q.z * q.z;
        let xy = q.x * q.y;
        let xz = q.x * q.z;
        let yz = q.y * q.z;
        let wx = q.w * q.x;
        let wy = q.w * q.y;
        let wz = q.w * q.z;
        Mat4([
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0,
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0,
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }
}

/// Row-major 4x4 matrix operating on column vectors `[x, y, z, w]^T`.
#[derive(Debug, Clone, Copy)]
struct Mat4([f32; 16]);

impl Mat4 {
    const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);

    #[inline]
    fn from_cols_array(c: &[f32; 16]) -> Self {
        Self([
            c[0], c[4], c[8], c[12],
            c[1], c[5], c[9], c[13],
            c[2], c[6], c[10], c[14],
            c[3], c[7], c[11], c[15],
        ])
    }

    #[inline]
    fn translate(p: Vec3) -> Self {
        Self([
            1.0, 0.0, 0.0, p.x,
            0.0, 1.0, 0.0, p.y,
            0.0, 0.0, 1.0, p.z,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn scale(s: Vec3) -> Self {
        Self([
            s.x, 0.0, 0.0, 0.0,
            0.0, s.y, 0.0, 0.0,
            0.0, 0.0, s.z, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_x(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, c, -s, 0.0,
            0.0, s, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_y(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            c, 0.0, s, 0.0,
            0.0, 1.0, 0.0, 0.0,
            -s, 0.0, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    fn rotate_z(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self([
            c, -s, 0.0, 0.0,
            s, c, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let mut s = f.cross(up);
        if s.len_sq() <= 1e-8 {
            s = f.cross(Vec3::new(0.0, 0.0, 1.0));
            if s.len_sq() <= 1e-8 {
                s = Vec3::new(1.0, 0.0, 0.0);
            }
        }
        s = s.normalize();
        let u = s.cross(f);
        Self([
            s.x, s.y, s.z, -s.dot(eye),
            u.x, u.y, u.z, -u.dot(eye),
            -f.x, -f.y, -f.z, f.dot(eye),
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    fn perspective_rh_zo(fov_deg: f32, aspect: f32, near: f32, far: f32) -> Self {
        let t = (fov_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan().max(1e-4);
        let f = 1.0 / t;
        let denom = near - far;
        Self([
            f / aspect.max(1e-4), 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, far / denom, (far * near) / denom,
            0.0, 0.0, -1.0, 0.0,
        ])
    }

    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            let r4 = r * 4;
            for c in 0..4 {
                out[r4 + c] = a[r4] * b[c]
                    + a[r4 + 1] * b[4 + c]
                    + a[r4 + 2] * b[8 + c]
                    + a[r4 + 3] * b[12 + c];
            }
        }
        Self(out)
    }

    #[inline]
    fn mul_point(&self, p: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3::new(
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        )
    }

    #[inline]
    fn mul_vec4(&self, p: Vec3, w: f32) -> [f32; 4] {
        let m = &self.0;
        [
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3] * w,
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7] * w,
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11] * w,
            m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15] * w,
        ]
    }

    /// Computes inverse-transpose 3x3 normal matrix (`cofactor^T`) so non-uniform scaling keeps normals exact.
    fn normal_matrix3(&self) -> [f32; 9] {
        let m = &self.0;
        let c00 = m[5] * m[10] - m[6] * m[9];
        let c01 = -(m[4] * m[10] - m[6] * m[8]);
        let c02 = m[4] * m[9] - m[5] * m[8];

        let c10 = -(m[1] * m[10] - m[2] * m[9]);
        let c11 = m[0] * m[10] - m[2] * m[8];
        let c12 = -(m[0] * m[9] - m[1] * m[8]);

        let c20 = m[1] * m[6] - m[2] * m[5];
        let c21 = -(m[0] * m[6] - m[2] * m[4]);
        let c22 = m[0] * m[5] - m[1] * m[4];

        let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
        if det.abs() <= 1e-8 {
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        [c00, c01, c02, c10, c11, c12, c20, c21, c22]
    }
}

#[inline]
fn mul_normal3(nm: &[f32; 9], n: Vec3) -> Vec3 {
    Vec3::new(
        nm[0] * n.x + nm[1] * n.y + nm[2] * n.z,
        nm[3] * n.x + nm[4] * n.y + nm[5] * n.z,
        nm[6] * n.x + nm[7] * n.y + nm[8] * n.z,
    )
    .normalize()
}

// ---------------------------------------------------------------------------
// Loaded 3D Asset Representation (glTF 2.0 / .glb & Wavefront .obj)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ModelVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct ModelMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub double_sided: bool,
    pub texture_index: Option<usize>,
}

impl Default for ModelMaterial {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.45,
            emissive: [0.0, 0.0, 0.0],
            double_sided: false,
            texture_index: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelPrimitive {
    pub vertices: Vec<ModelVertex>,
    pub indices: Vec<u32>,
    pub material_index: Option<usize>,
    pub is_front_face: bool,
}

#[derive(Debug, Clone)]
pub struct ModelMesh {
    pub primitives: Vec<ModelPrimitive>,
}

#[derive(Debug, Clone)]
pub enum ModelNodeTransform {
    Trs {
        translation: [f32; 3],
        rotation: [f32; 4],
        scale: [f32; 3],
    },
    Matrix([f32; 16]),
}

#[derive(Debug, Clone)]
pub struct ModelNode {
    pub mesh: Option<usize>,
    pub children: Vec<usize>,
    pub transform: ModelNodeTransform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimInterp {
    Linear,
    Step,
    CubicSpline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimTargetPath {
    Translation,
    Rotation,
    Scale,
}

#[derive(Debug, Clone)]
pub struct ModelAnimChannel {
    pub node_index: usize,
    pub path: AnimTargetPath,
    pub interp: AnimInterp,
    pub inputs: Vec<f32>,
    pub outputs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ModelAnimation {
    pub duration_sec: f32,
    pub channels: Vec<ModelAnimChannel>,
}

#[derive(Debug)]
pub struct LoadedModel3d {
    pub meshes: Vec<ModelMesh>,
    pub nodes: Vec<ModelNode>,
    pub root_nodes: Vec<usize>,
    pub materials: Vec<ModelMaterial>,
    pub textures: Vec<Arc<SharedRgbaImage>>,
    pub animations: Vec<ModelAnimation>,
}

// ---------------------------------------------------------------------------
// glTF 2.0 / .glb & .obj Loaders + Validation
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct GltfRoot {
    asset: Option<GltfAssetHeader>,
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<GltfScene>,
    #[serde(default)]
    nodes: Vec<GltfNode>,
    #[serde(default)]
    meshes: Vec<GltfMesh>,
    #[serde(default)]
    accessors: Vec<GltfAccessor>,
    #[serde(default, rename = "bufferViews")]
    buffer_views: Vec<GltfBufferView>,
    #[serde(default)]
    buffers: Vec<GltfBuffer>,
    #[serde(default)]
    materials: Vec<GltfMaterial>,
    #[serde(default)]
    textures: Vec<GltfTexture>,
    #[serde(default)]
    images: Vec<GltfImage>,
    #[serde(default)]
    animations: Vec<GltfAnimation>,
}

#[derive(Debug, Deserialize)]
struct GltfAssetHeader {
    version: String,
}

#[derive(Debug, Deserialize)]
struct GltfScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct GltfNode {
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
    matrix: Option<[f32; 16]>,
}

#[derive(Debug, Deserialize)]
struct GltfMesh {
    #[serde(default)]
    primitives: Vec<GltfPrimitive>,
}

#[derive(Debug, Deserialize)]
struct GltfPrimitive {
    attributes: HashMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct GltfAccessor {
    #[serde(rename = "bufferView")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: String,
}

#[derive(Debug, Deserialize)]
struct GltfBufferView {
    buffer: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(rename = "byteStride")]
    byte_stride: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GltfBuffer {
    uri: Option<String>,
    #[serde(rename = "byteLength")]
    byte_length: usize,
}

#[derive(Debug, Deserialize)]
struct GltfMaterial {
    #[serde(rename = "pbrMetallicRoughness")]
    pbr_metallic_roughness: Option<GltfPbr>,
    #[serde(rename = "emissiveFactor")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(default, rename = "doubleSided")]
    double_sided: bool,
}

#[derive(Debug, Deserialize)]
struct GltfPbr {
    #[serde(rename = "baseColorFactor")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "metallicFactor")]
    metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor")]
    roughness_factor: Option<f32>,
    #[serde(rename = "baseColorTexture")]
    base_color_texture: Option<GltfTextureInfo>,
}

#[derive(Debug, Deserialize)]
struct GltfTextureInfo {
    index: usize,
}

#[derive(Debug, Deserialize)]
struct GltfTexture {
    source: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GltfImage {
    uri: Option<String>,
    #[serde(rename = "bufferView")]
    buffer_view: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GltfAnimation {
    #[serde(default)]
    channels: Vec<GltfAnimChannel>,
    #[serde(default)]
    samplers: Vec<GltfAnimSampler>,
}

#[derive(Debug, Deserialize)]
struct GltfAnimChannel {
    sampler: usize,
    target: GltfAnimTarget,
}

#[derive(Debug, Deserialize)]
struct GltfAnimTarget {
    node: Option<usize>,
    path: String,
}

#[derive(Debug, Deserialize)]
struct GltfAnimSampler {
    input: usize,
    output: usize,
    interpolation: Option<String>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for &b in input.as_bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn resolve_data_uri_or_file(uri: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let comma = rest.find(',').ok_or_else(|| "malformed data URI".to_string())?;
        let meta = &rest[..comma];
        let payload = &rest[comma + 1..];
        if meta.ends_with(";base64") {
            return decode_base64(payload);
        }
        return Ok(payload.as_bytes().to_vec());
    }
    let dir = base_dir.ok_or_else(|| format!("cannot resolve relative URI '{uri}' without file directory"))?;
    fs::read(dir.join(uri)).map_err(|e| format!("failed to read external URI '{uri}': {e}"))
}

fn decode_skia_image_bytes(bytes: &[u8]) -> Result<Arc<SharedRgbaImage>, String> {
    let data = Data::new_copy(bytes);
    let img = skia_safe::Image::from_encoded(data).ok_or_else(|| "failed to decode embedded texture".to_string())?;
    let w = img.width() as u32;
    let h = img.height() as u32;
    if w == 0 || h == 0 {
        return Err("empty texture image".to_string());
    }
    let info = ImageInfo::new((w as i32, h as i32), ColorType::RGBA8888, AlphaType::Premul, None);
    let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
    if !img.read_pixels(
        &info,
        &mut pixels,
        (w as usize) * 4,
        (0, 0),
        skia_safe::image::CachingHint::Disallow,
    ) {
        return Err("failed to read pixels from embedded texture".to_string());
    }
    Ok(Arc::new(SharedRgbaImage { width: w, height: h, pixels }))
}

fn accessor_components(ty: &str) -> Result<usize, String> {
    match ty {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        _ => Err(format!("unsupported glTF accessor type '{ty}'")),
    }
}

fn component_byte_size(ct: u32) -> Result<usize, String> {
    match ct {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err(format!("unsupported glTF componentType {ct}")),
    }
}

fn read_component_f32(slice: &[u8], ct: u32, normalized: bool) -> Result<f32, String> {
    match ct {
        5120 => {
            let v = slice[0] as i8;
            Ok(if normalized { (v as f32 / 127.0).max(-1.0) } else { v as f32 })
        }
        5121 => {
            let v = slice[0];
            Ok(if normalized { v as f32 / 255.0 } else { v as f32 })
        }
        5122 => {
            let v = i16::from_le_bytes([slice[0], slice[1]]);
            Ok(if normalized { (v as f32 / 32767.0).max(-1.0) } else { v as f32 })
        }
        5123 => {
            let v = u16::from_le_bytes([slice[0], slice[1]]);
            Ok(if normalized { v as f32 / 65535.0 } else { v as f32 })
        }
        5125 => {
            let v = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            Ok(if normalized { (v as f64 / 4294967295.0) as f32 } else { v as f32 })
        }
        5126 => Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        _ => Err(format!("unsupported glTF componentType {ct}")),
    }
}

fn read_accessor_f32(
    root: &GltfRoot,
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<(usize, Vec<f32>), String> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {acc_idx} out of bounds"))?;
    let n_comp = accessor_components(&acc.accessor_type)?;
    let comp_sz = component_byte_size(acc.component_type)?;
    let elem_sz = n_comp * comp_sz;

    let Some(bv_idx) = acc.buffer_view else {
        return Ok((n_comp, vec![0.0; acc.count * n_comp]));
    };
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {bv_idx} out of bounds"))?;
    let buf = buffers
        .get(bv.buffer)
        .ok_or_else(|| format!("buffer {} out of bounds", bv.buffer))?;
    let stride = bv.byte_stride.unwrap_or(elem_sz).max(elem_sz);
    let view_end = bv.byte_offset.checked_add(bv.byte_length).ok_or("bufferView overflow")?;
    if view_end > buf.len() {
        return Err(format!("bufferView {bv_idx} exceeds buffer length"));
    }

    let mut out = Vec::with_capacity(acc.count * n_comp);
    for i in 0..acc.count {
        let off = bv.byte_offset + acc.byte_offset + i * stride;
        if off + elem_sz > view_end {
            return Err(format!("accessor {acc_idx} element {i} exceeds bufferView bounds"));
        }
        for c in 0..n_comp {
            let coff = off + c * comp_sz;
            out.push(read_component_f32(&buf[coff..coff + comp_sz], acc.component_type, acc.normalized)?);
        }
    }
    Ok((n_comp, out))
}

fn read_accessor_indices(root: &GltfRoot, buffers: &[Vec<u8>], acc_idx: usize) -> Result<Vec<u32>, String> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| format!("index accessor {acc_idx} out of bounds"))?;
    if acc.accessor_type != "SCALAR" {
        return Err(format!("index accessor {acc_idx} must be SCALAR"));
    }
    let bv_idx = acc
        .buffer_view
        .ok_or_else(|| format!("index accessor {acc_idx} missing bufferView"))?;
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {bv_idx} out of bounds"))?;
    let buf = buffers
        .get(bv.buffer)
        .ok_or_else(|| format!("buffer {} out of bounds", bv.buffer))?;
    let comp_sz = component_byte_size(acc.component_type)?;
    let stride = bv.byte_stride.unwrap_or(comp_sz).max(comp_sz);
    let view_end = bv.byte_offset.checked_add(bv.byte_length).ok_or("bufferView overflow")?;
    if view_end > buf.len() {
        return Err(format!("bufferView {bv_idx} exceeds buffer length"));
    }

    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = bv.byte_offset + acc.byte_offset + i * stride;
        if off + comp_sz > view_end {
            return Err(format!("index accessor {acc_idx} exceeds bounds"));
        }
        let idx = match acc.component_type {
            5121 => buf[off] as u32,
            5123 => u16::from_le_bytes([buf[off], buf[off + 1]]) as u32,
            5125 => u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
            ct => return Err(format!("invalid index componentType {ct}")),
        };
        out.push(idx);
    }
    Ok(out)
}

fn fill_smooth_normals(vertices: &mut [ModelVertex], indices: &[u32]) {
    let mut accum = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vec3::new(vertices[i0].pos[0], vertices[i0].pos[1], vertices[i0].pos[2]);
        let p1 = Vec3::new(vertices[i1].pos[0], vertices[i1].pos[1], vertices[i1].pos[2]);
        let p2 = Vec3::new(vertices[i2].pos[0], vertices[i2].pos[1], vertices[i2].pos[2]);
        let fn_raw = p1.sub(p0).cross(p2.sub(p0));
        accum[i0] = accum[i0].add(fn_raw);
        accum[i1] = accum[i1].add(fn_raw);
        accum[i2] = accum[i2].add(fn_raw);
    }
    for (v, n) in vertices.iter_mut().zip(accum.into_iter()) {
        let nn = n.normalize();
        v.normal = [nn.x, nn.y, nn.z];
    }
}

fn parse_gltf_bytes(
    json_bytes: &[u8],
    bin_chunk: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<LoadedModel3d, String> {
    let root: GltfRoot = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("invalid glTF JSON: {e}"))?;
    if let Some(asset) = &root.asset {
        if !asset.version.starts_with('2') {
            return Err(format!("unsupported glTF version '{}' (expected 2.x)", asset.version));
        }
    }

    let mut buffers = Vec::with_capacity(root.buffers.len());
    for (i, b) in root.buffers.iter().enumerate() {
        let data = if let Some(uri) = &b.uri {
            resolve_data_uri_or_file(uri, base_dir)?
        } else if i == 0 {
            bin_chunk
                .ok_or_else(|| "glTF buffer[0] omits uri without GLB BIN chunk".to_string())?
                .to_vec()
        } else {
            return Err(format!("glTF buffer[{i}] has no uri"));
        };
        if data.len() < b.byte_length {
            return Err(format!(
                "glTF buffer[{i}] shorter ({}) than declared byteLength ({})",
                data.len(),
                b.byte_length
            ));
        }
        buffers.push(data);
    }

    // Decode textures referenced by images
    let mut decoded_images: Vec<Option<Arc<SharedRgbaImage>>> = Vec::with_capacity(root.images.len());
    for (i, img) in root.images.iter().enumerate() {
        let bytes = if let Some(bv_idx) = img.buffer_view {
            let bv = root
                .buffer_views
                .get(bv_idx)
                .ok_or_else(|| format!("image[{i}] bufferView {bv_idx} out of bounds"))?;
            let buf = buffers
                .get(bv.buffer)
                .ok_or_else(|| format!("image[{i}] buffer {} out of bounds", bv.buffer))?;
            let end = bv.byte_offset.checked_add(bv.byte_length).ok_or("bufferView overflow")?;
            if end > buf.len() {
                return Err(format!("image[{i}] bufferView exceeds buffer bounds"));
            }
            buf[bv.byte_offset..end].to_vec()
        } else if let Some(uri) = &img.uri {
            resolve_data_uri_or_file(uri, base_dir)?
        } else {
            return Err(format!("image[{i}] has neither bufferView nor uri"));
        };
        decoded_images.push(Some(decode_skia_image_bytes(&bytes)?));
    }

    let mut textures: Vec<Arc<SharedRgbaImage>> = Vec::new();
    let mut image_to_tex: HashMap<usize, usize> = HashMap::new();
    let mut tex_idx_map: Vec<Option<usize>> = Vec::with_capacity(root.textures.len());
    for tex in &root.textures {
        let mapped = tex.source.and_then(|src| {
            if let Some(&ti) = image_to_tex.get(&src) {
                Some(ti)
            } else if let Some(img) = decoded_images.get(src).and_then(|o| o.as_ref()) {
                let ti = textures.len();
                textures.push(Arc::clone(img));
                image_to_tex.insert(src, ti);
                Some(ti)
            } else {
                None
            }
        });
        tex_idx_map.push(mapped);
    }

    let materials: Vec<ModelMaterial> = root
        .materials
        .iter()
        .map(|m| {
            let pbr = m.pbr_metallic_roughness.as_ref();
            let tex_idx = pbr
                .and_then(|p| p.base_color_texture.as_ref())
                .and_then(|info| tex_idx_map.get(info.index).copied().flatten());
            ModelMaterial {
                base_color: pbr.and_then(|p| p.base_color_factor).unwrap_or([1.0, 1.0, 1.0, 1.0]),
                metallic: pbr.and_then(|p| p.metallic_factor).unwrap_or(1.0).clamp(0.0, 1.0),
                roughness: pbr.and_then(|p| p.roughness_factor).unwrap_or(1.0).clamp(0.04, 1.0),
                emissive: m.emissive_factor.unwrap_or([0.0, 0.0, 0.0]),
                double_sided: m.double_sided,
                texture_index: tex_idx,
            }
        })
        .collect();

    let mut meshes = Vec::with_capacity(root.meshes.len());
    for gm in &root.meshes {
        let mut prims = Vec::with_capacity(gm.primitives.len());
        for gp in &gm.primitives {
            let pos_idx = *gp
                .attributes
                .get("POSITION")
                .ok_or_else(|| "mesh primitive missing POSITION attribute".to_string())?;
            let (pos_c, pos_data) = read_accessor_f32(&root, &buffers, pos_idx)?;
            if pos_c != 3 {
                return Err("POSITION accessor must be VEC3".to_string());
            }
            let vcount = pos_data.len() / 3;
            let norm_data = if let Some(&ni) = gp.attributes.get("NORMAL") {
                let (nc, nd) = read_accessor_f32(&root, &buffers, ni)?;
                if nc == 3 && nd.len() == vcount * 3 { Some(nd) } else { None }
            } else {
                None
            };
            let uv_data = if let Some(&ti) = gp.attributes.get("TEXCOORD_0") {
                let (tc, td) = read_accessor_f32(&root, &buffers, ti)?;
                if tc == 2 && td.len() == vcount * 2 { Some(td) } else { None }
            } else {
                None
            };
            let col_data = if let Some(&ci) = gp.attributes.get("COLOR_0") {
                let (cc, cd) = read_accessor_f32(&root, &buffers, ci)?;
                if (cc == 3 || cc == 4) && cd.len() == vcount * cc {
                    Some((cc, cd))
                } else {
                    None
                }
            } else {
                None
            };

            let mut vertices = Vec::with_capacity(vcount);
            for vi in 0..vcount {
                let pos = [pos_data[vi * 3], pos_data[vi * 3 + 1], pos_data[vi * 3 + 2]];
                let normal = match &norm_data {
                    Some(n) => [n[vi * 3], n[vi * 3 + 1], n[vi * 3 + 2]],
                    None => [0.0, 0.0, 1.0],
                };
                let uv = match &uv_data {
                    Some(t) => [t[vi * 2], t[vi * 2 + 1]],
                    None => [0.0, 0.0],
                };
                let color = match &col_data {
                    Some((4, c)) => [c[vi * 4], c[vi * 4 + 1], c[vi * 4 + 2], c[vi * 4 + 3]],
                    Some((3, c)) => [c[vi * 3], c[vi * 3 + 1], c[vi * 3 + 2], 1.0],
                    _ => [1.0, 1.0, 1.0, 1.0],
                };
                vertices.push(ModelVertex { pos, normal, uv, color });
            }

            let raw_indices = match gp.indices {
                Some(ii) => read_accessor_indices(&root, &buffers, ii)?,
                None => (0..vcount as u32).collect(),
            };
            let mode = gp.mode.unwrap_or(4);
            let indices = match mode {
                4 => raw_indices,
                5 => {
                    let mut out = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
                    for i in 0..raw_indices.len().saturating_sub(2) {
                        if i % 2 == 0 {
                            out.extend_from_slice(&[raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]]);
                        } else {
                            out.extend_from_slice(&[raw_indices[i + 1], raw_indices[i], raw_indices[i + 2]]);
                        }
                    }
                    out
                }
                6 => {
                    let mut out = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
                    for i in 1..raw_indices.len().saturating_sub(1) {
                        out.extend_from_slice(&[raw_indices[0], raw_indices[i], raw_indices[i + 1]]);
                    }
                    out
                }
                other => return Err(format!("unsupported primitive mode {other}")),
            };
            for &idx in &indices {
                if idx as usize >= vertices.len() {
                    return Err(format!("triangle index {idx} exceeds vertex count {}", vertices.len()));
                }
            }
            if norm_data.is_none() {
                fill_smooth_normals(&mut vertices, &indices);
            }
            prims.push(ModelPrimitive {
                vertices,
                indices,
                material_index: gp.material,
                is_front_face: false,
            });
        }
        meshes.push(ModelMesh { primitives: prims });
    }

    let nodes: Vec<ModelNode> = root
        .nodes
        .iter()
        .map(|n| ModelNode {
            mesh: n.mesh,
            children: n.children.clone(),
            transform: match n.matrix {
                Some(mat) => ModelNodeTransform::Matrix(mat),
                None => ModelNodeTransform::Trs {
                    translation: n.translation.unwrap_or([0.0, 0.0, 0.0]),
                    rotation: n.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]),
                    scale: n.scale.unwrap_or([1.0, 1.0, 1.0]),
                },
            },
        })
        .collect();

    let root_nodes = if let Some(si) = root.scene {
        root.scenes.get(si).map(|s| s.nodes.clone()).unwrap_or_default()
    } else if let Some(s0) = root.scenes.first() {
        s0.nodes.clone()
    } else {
        let mut is_child = vec![false; nodes.len()];
        for n in &nodes {
            for &ch in &n.children {
                if ch < is_child.len() {
                    is_child[ch] = true;
                }
            }
        }
        (0..nodes.len()).filter(|&i| !is_child[i]).collect()
    };

    let mut animations = Vec::with_capacity(root.animations.len());
    for ga in &root.animations {
        let mut channels = Vec::new();
        let mut max_time = 0.0f32;
        for ch in &ga.channels {
            let Some(node_index) = ch.target.node else { continue };
            let target_path = match ch.target.path.as_str() {
                "translation" => AnimTargetPath::Translation,
                "rotation" => AnimTargetPath::Rotation,
                "scale" => AnimTargetPath::Scale,
                _ => continue,
            };
            let smp = ga
                .samplers
                .get(ch.sampler)
                .ok_or_else(|| format!("animation sampler {} out of bounds", ch.sampler))?;
            let (ic, inputs) = read_accessor_f32(&root, &buffers, smp.input)?;
            if ic != 1 || inputs.is_empty() {
                continue;
            }
            let (_, outputs) = read_accessor_f32(&root, &buffers, smp.output)?;
            if let Some(&last_t) = inputs.last() {
                if last_t.is_finite() {
                    max_time = max_time.max(last_t);
                }
            }
            let interp = match smp.interpolation.as_deref() {
                Some("STEP") => AnimInterp::Step,
                Some("CUBICSPLINE") => AnimInterp::CubicSpline,
                _ => AnimInterp::Linear,
            };
            channels.push(ModelAnimChannel {
                node_index,
                path: target_path,
                interp,
                inputs,
                outputs,
            });
        }
        animations.push(ModelAnimation {
            duration_sec: max_time,
            channels,
        });
    }

    Ok(LoadedModel3d {
        meshes,
        nodes,
        root_nodes,
        materials,
        textures,
        animations,
    })
}

fn parse_glb_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<LoadedModel3d, String> {
    if bytes.len() < 20 {
        return Err("GLB header too short".to_string());
    }
    if &bytes[0..4] != b"glTF" {
        return Err("invalid GLB magic header".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len > bytes.len() || total_len < 20 {
        return Err("GLB length exceeds file bytes".to_string());
    }

    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while offset + 8 <= total_len {
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;
        let chunk_end = offset.checked_add(chunk_len).ok_or("GLB chunk overflow")?;
        if chunk_end > total_len {
            return Err("GLB chunk extends past container length".to_string());
        }
        let payload = &bytes[offset..chunk_end];
        match chunk_type {
            0x4E4F534A if json_chunk.is_none() => json_chunk = Some(payload),
            0x004E4942 if bin_chunk.is_none() => bin_chunk = Some(payload),
            _ => {}
        }
        offset = chunk_end;
    }

    let json = json_chunk.ok_or_else(|| "GLB missing JSON chunk".to_string())?;
    parse_gltf_bytes(json, bin_chunk, base_dir)
}

fn parse_obj_str(text: &str) -> Result<LoadedModel3d, String> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut vertices: Vec<ModelVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut dedup: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut any_normal = false;

    let resolve_idx = |raw: &str, len: usize| -> Result<usize, String> {
        let v: i64 = raw.parse().map_err(|_| format!("invalid OBJ index '{raw}'"))?;
        let idx = if v > 0 { v - 1 } else { (len as i64) + v };
        if idx < 0 || (idx as usize) >= len {
            return Err(format!("OBJ index {v} out of range"));
        }
        Ok(idx as usize)
    };

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ v")?;
                let y: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ v")?;
                let z: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ v")?;
                positions.push([x, y, z]);
            }
            Some("vt") => {
                let u: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vt")?;
                let v: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                uvs.push([u, 1.0 - v]);
            }
            Some("vn") => {
                let x: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vn")?;
                let y: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vn")?;
                let z: f32 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vn")?;
                normals.push([x, y, z]);
            }
            Some("f") => {
                let mut poly_verts = Vec::new();
                for tok in parts {
                    let mut comps = tok.split('/');
                    let pi = resolve_idx(comps.next().unwrap_or(""), positions.len())?;
                    let ti = match comps.next() {
                        Some(s) if !s.is_empty() => resolve_idx(s, uvs.len())?,
                        _ => usize::MAX,
                    };
                    let ni = match comps.next() {
                        Some(s) if !s.is_empty() => {
                            any_normal = true;
                            resolve_idx(s, normals.len())?
                        }
                        _ => usize::MAX,
                    };
                    let key = (pi, ti, ni);
                    let out_idx = if let Some(&existing) = dedup.get(&key) {
                        existing
                    } else {
                        let vi = vertices.len() as u32;
                        vertices.push(ModelVertex {
                            pos: positions[pi],
                            normal: if ni != usize::MAX { normals[ni] } else { [0.0, 0.0, 1.0] },
                            uv: if ti != usize::MAX { uvs[ti] } else { [0.0, 0.0] },
                            color: [1.0, 1.0, 1.0, 1.0],
                        });
                        dedup.insert(key, vi);
                        vi
                    };
                    poly_verts.push(out_idx);
                }
                for i in 1..poly_verts.len().saturating_sub(1) {
                    indices.extend_from_slice(&[poly_verts[0], poly_verts[i], poly_verts[i + 1]]);
                }
            }
            _ => {}
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err("OBJ file contains no renderable faces".to_string());
    }
    if !any_normal {
        fill_smooth_normals(&mut vertices, &indices);
    }
    Ok(LoadedModel3d {
        meshes: vec![ModelMesh {
            primitives: vec![ModelPrimitive {
                vertices,
                indices,
                material_index: Some(0),
                is_front_face: false,
            }],
        }],
        nodes: vec![ModelNode {
            mesh: Some(0),
            children: Vec::new(),
            transform: ModelNodeTransform::Trs {
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            },
        }],
        root_nodes: vec![0],
        materials: vec![ModelMaterial::default()],
        textures: Vec::new(),
        animations: Vec::new(),
    })
}

pub fn load_model_3d_file(path: &str, id: &str) -> Result<LoadedModel3d, RenderError> {
    let bytes = fs::read(path).map_err(|source| RenderError::AssetIo {
        path: path.to_string(),
        source,
    })?;
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let res = if bytes.starts_with(b"glTF") || ext == "glb" {
        parse_glb_bytes(&bytes, p.parent())
    } else if ext == "gltf" || bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        parse_gltf_bytes(&bytes, None, p.parent())
    } else if ext == "obj" {
        std::str::from_utf8(&bytes)
            .map_err(|e| format!("OBJ UTF-8 decode failed: {e}"))
            .and_then(parse_obj_str)
    } else {
        Err(format!("unsupported 3D model format '{path}' (expected .glb, .gltf, or .obj)"))
    };
    res.map_err(|detail| RenderError::Model3dLoad {
        id: id.to_string(),
        path: path.to_string(),
        detail,
    })
}

/// Fail-closed validation of all `scene.models_3d` files on disk (used by `validate_document`).
pub fn validate_scene_models_3d(scene: &SceneDocument) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for (i, m) in scene.models_3d.iter().enumerate() {
        let p = format!("scene.models_3d[{i}]");
        if Path::new(&m.path).exists() {
            if let Err(err) = load_model_3d_file(&m.path, &m.id) {
                diags.push(Diagnostic::new(p, "INVALID_MODEL3D_ASSET", err.to_string()));
            }
        }
    }
    diags
}

// ---------------------------------------------------------------------------
// Procedural Geometry & SVG Path Extrusion (Ear Clipping + Chamfer Bevel)
// ---------------------------------------------------------------------------

fn build_box_primitives(w: f32, h: f32, d: f32, radius: f32) -> Vec<ModelPrimitive> {
    let hw = (w * 0.5).max(1e-4);
    let hh = (h * 0.5).max(1e-4);
    let hd = (d * 0.5).max(1e-4);
    let r = radius.clamp(0.0, hw.min(hh).min(hd) * 0.92);

    if r <= 1e-4 {
        let faces: [([f32; 3], [[f32; 3]; 4], bool); 6] = [
            // +Z Front (UV matches top-down 2D image/video orientation!)
            ([0.0, 0.0, 1.0], [[-hw, hh, hd], [hw, hh, hd], [hw, -hh, hd], [-hw, -hh, hd]], true),
            // -Z Back
            ([0.0, 0.0, -1.0], [[hw, hh, -hd], [-hw, hh, -hd], [-hw, -hh, -hd], [hw, -hh, -hd]], false),
            // +X Right
            ([1.0, 0.0, 0.0], [[hw, hh, hd], [hw, hh, -hd], [hw, -hh, -hd], [hw, -hh, hd]], false),
            // -X Left
            ([-1.0, 0.0, 0.0], [[-hw, hh, -hd], [-hw, hh, hd], [-hw, -hh, hd], [-hw, -hh, -hd]], false),
            // +Y Top
            ([0.0, 1.0, 0.0], [[-hw, hh, -hd], [hw, hh, -hd], [hw, hh, hd], [-hw, hh, hd]], false),
            // -Y Bottom
            ([0.0, -1.0, 0.0], [[-hw, -hh, hd], [hw, -hh, hd], [hw, -hh, -hd], [-hw, -hh, -hd]], false),
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        return faces
            .iter()
            .map(|(n, pts, is_front)| {
                let verts: Vec<ModelVertex> = (0..4)
                    .map(|i| ModelVertex {
                        pos: pts[i],
                        normal: *n,
                        uv: uvs[i],
                        color: [1.0, 1.0, 1.0, 1.0],
                    })
                    .collect();
                // Front-facing CCW triangle winding: TL(0), BL(3), BR(2) and TL(0), BR(2), TR(1)
                ModelPrimitive {
                    vertices: verts,
                    indices: vec![0, 3, 2, 0, 2, 1],
                    material_index: None,
                    is_front_face: *is_front,
                }
            })
            .collect();
    }

    // Beveled slab: flat front screen (+Z) with clean [0..1]x[0..1] UVs + rounded body
    let iw = (hw - r).max(1e-4);
    let ih = (hh - r).max(1e-4);
    let id = (hd - r).max(1e-4);

    let front = ModelPrimitive {
        vertices: vec![
            ModelVertex { pos: [-iw, ih, hd], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], color: [1.0; 4] },
            ModelVertex { pos: [iw, ih, hd], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], color: [1.0; 4] },
            ModelVertex { pos: [iw, -ih, hd], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], color: [1.0; 4] },
            ModelVertex { pos: [-iw, -ih, hd], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0], color: [1.0; 4] },
        ],
        indices: vec![0, 3, 2, 0, 2, 1],
        material_index: None,
        is_front_face: true,
    };

    // Rounded box shell mapped via clamped core sphere-grid
    let seg = 4usize;
    let ring_step = 4 * seg + 4;
    let total_steps = 2 * seg + 2;
    let mut body_verts = Vec::new();
    let mut body_idxs = Vec::new();

    // Helper for rounded-cuboid profile along unit directions mapped onto [-iw..iw]x[-ih..ih]x[-id..id]
    let rounded_pt = |dir: Vec3| -> (Vec3, Vec3, [f32; 2]) {
        let n = dir.normalize();
        let cx = n.x.signum() * (n.x.abs() > 0.5) as i32 as f32;
        let _ = cx;
        let p = Vec3::new(
            n.x.signum() * iw + n.x * r,
            n.y.signum() * ih + n.y * r,
            n.z.signum() * id + n.z * r,
        );
        (p, n, [(p.x / hw) * 0.5 + 0.5, 0.5 - (p.y / hh) * 0.5])
    };
    let _ = rounded_pt;

    // Explicit 6-panel rounded bevel + 8 octants using subdivided cube-sphere grid
    let res = 5usize;
    for face in 0..6 {
        let base_idx = body_verts.len() as u32;
        for j in 0..=res {
            let v = (j as f32) / (res as f32) * 2.0 - 1.0;
            for i in 0..=res {
                let u = (i as f32) / (res as f32) * 2.0 - 1.0;
                // Map [-1, 1]^2 smoothly onto corner fillet: core [-1..1] splits at 0
                let (nx, ny, nz) = match face {
                    0 => (u, -v, 1.0),    // +Z
                    1 => (-u, -v, -1.0),  // -Z
                    2 => (1.0, -v, -u),   // +X
                    3 => (-1.0, -v, u),   // -X
                    4 => (u, 1.0, v),     // +Y
                    _ => (u, -1.0, -v),   // -Y
                };
                // Smooth fillet normal between inner edge planes: evaluate closest inner box point
                let px_raw = match face {
                    0 => u * hw,
                    1 => -u * hw,
                    2 => hw,
                    3 => -hw,
                    _ => u * hw,
                };
                let py_raw = match face {
                    4 => hh,
                    5 => -hh,
                    _ => -v * hh,
                };
                let pz_raw = match face {
                    0 => hd,
                    1 => -hd,
                    2 => -u * hd,
                    3 => u * hd,
                    4 => v * hd,
                    _ => -v * hd,
                };
                let _ = (nx, ny, nz);
                let cx = px_raw.clamp(-iw, iw);
                let cy = py_raw.clamp(-ih, ih);
                let cz = pz_raw.clamp(-id, id);
                let dvec = Vec3::new(px_raw - cx, py_raw - cy, pz_raw - cz);
                let (pos, normal) = if dvec.len_sq() > 1e-10 {
                    let n = dvec.normalize();
                    (Vec3::new(cx + n.x * r, cy + n.y * r, cz + n.z * r), n)
                } else {
                    let fnm = match face {
                        0 => Vec3::new(0.0, 0.0, 1.0),
                        1 => Vec3::new(0.0, 0.0, -1.0),
                        2 => Vec3::new(1.0, 0.0, 0.0),
                        3 => Vec3::new(-1.0, 0.0, 0.0),
                        4 => Vec3::new(0.0, 1.0, 0.0),
                        _ => Vec3::new(0.0, -1.0, 0.0),
                    };
                    (Vec3::new(px_raw, py_raw, pz_raw), fnm)
                };
                // Skip exact flat interior of +Z face since `front` covers [-iw..iw]x[-ih..ih] cleanly
                body_verts.push(ModelVertex {
                    pos: [pos.x, pos.y, pos.z],
                    normal: [normal.x, normal.y, normal.z],
                    uv: [(i as f32) / (res as f32), (j as f32) / (res as f32)],
                    color: [1.0; 4],
                });
            }
        }
        let stride = res + 1;
        for j in 0..res {
            for i in 0..res {
                let i00 = base_idx + (j * stride + i) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + stride as u32;
                let i11 = i01 + 1;
                // Offset +Z slightly back (-1e-4) only under front screen inset, or draw front cleanly over it
                body_idxs.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
    }
    let _ = (ring_step, total_steps);
    let mut front_screen = front;
    for v in &mut front_screen.vertices {
        v.pos[2] += 2e-4;
    }
    vec![
        front_screen,
        ModelPrimitive {
            vertices: body_verts,
            indices: body_idxs,
            material_index: None,
            is_front_face: false,
        },
    ]
}

fn build_sphere_primitive(radius: f32, sectors: u32, stacks: u32) -> ModelPrimitive {
    let r = radius.max(1e-4);
    let sec = sectors.clamp(3, 128) as usize;
    let stk = stacks.clamp(2, 64) as usize;
    let mut vertices = Vec::with_capacity((sec + 1) * (stk + 1));
    let mut indices = Vec::with_capacity(sec * stk * 6);

    for i in 0..=stk {
        let v = (i as f32) / (stk as f32);
        let phi = v * PI; // 0 (top +Y) to PI (bottom -Y)
        let (sp, cp) = phi.sin_cos();
        for j in 0..=sec {
            let u = (j as f32) / (sec as f32);
            let theta = u * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            let nx = sp * st;
            let ny = cp;
            let nz = sp * ct;
            vertices.push(ModelVertex {
                pos: [nx * r, ny * r, nz * r],
                normal: [nx, ny, nz],
                uv: [u, v],
                color: [1.0; 4],
            });
        }
    }

    let stride = (sec + 1) as u32;
    for i in 0..stk as u32 {
        for j in 0..sec as u32 {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
        }
    }
    ModelPrimitive {
        vertices,
        indices,
        material_index: None,
        is_front_face: false,
    }
}

fn build_cylinder_primitive(r_top: f32, r_bot: f32, height: f32, sectors: u32) -> ModelPrimitive {
    let rt = r_top.max(0.0);
    let rb = r_bot.max(0.0);
    let hh = (height * 0.5).max(1e-4);
    let sec = sectors.clamp(3, 128) as usize;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Side surface
    let slope_y = (rb - rt) / (2.0 * hh);
    let base_side = vertices.len() as u32;
    for r in 0..=1 {
        let (y, rad, v) = if r == 0 { (hh, rt, 0.0) } else { (-hh, rb, 1.0) };
        for j in 0..=sec {
            let u = (j as f32) / (sec as f32);
            let theta = u * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            let n = Vec3::new(st, slope_y, ct).normalize();
            vertices.push(ModelVertex {
                pos: [st * rad, y, ct * rad],
                normal: [n.x, n.y, n.z],
                uv: [u, v],
                color: [1.0; 4],
            });
        }
    }
    let stride = (sec + 1) as u32;
    for j in 0..sec as u32 {
        let t0 = base_side + j;
        let b0 = t0 + stride;
        indices.extend_from_slice(&[t0, b0, b0 + 1, t0, b0 + 1, t0 + 1]);
    }

    // Top cap (+Y)
    if rt > 1e-5 {
        let center_idx = vertices.len() as u32;
        vertices.push(ModelVertex {
            pos: [0.0, hh, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            color: [1.0; 4],
        });
        for j in 0..=sec {
            let theta = ((j as f32) / (sec as f32)) * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            vertices.push(ModelVertex {
                pos: [st * rt, hh, ct * rt],
                normal: [0.0, 1.0, 0.0],
                uv: [0.5 + st * 0.5, 0.5 - ct * 0.5],
                color: [1.0; 4],
            });
        }
        for j in 0..sec as u32 {
            indices.extend_from_slice(&[center_idx, center_idx + 1 + j, center_idx + 2 + j]);
        }
    }

    // Bottom cap (-Y)
    if rb > 1e-5 {
        let center_idx = vertices.len() as u32;
        vertices.push(ModelVertex {
            pos: [0.0, -hh, 0.0],
            normal: [0.0, -1.0, 0.0],
            uv: [0.5, 0.5],
            color: [1.0; 4],
        });
        for j in 0..=sec {
            let theta = ((j as f32) / (sec as f32)) * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            vertices.push(ModelVertex {
                pos: [st * rb, -hh, ct * rb],
                normal: [0.0, -1.0, 0.0],
                uv: [0.5 + st * 0.5, 0.5 + ct * 0.5],
                color: [1.0; 4],
            });
        }
        for j in 0..sec as u32 {
            indices.extend_from_slice(&[center_idx, center_idx + 2 + j, center_idx + 1 + j]);
        }
    }

    ModelPrimitive {
        vertices,
        indices,
        material_index: None,
        is_front_face: false,
    }
}

fn build_torus_primitive(radius: f32, tube: f32, radial_seg: u32, tubular_seg: u32) -> ModelPrimitive {
    let r_maj = radius.max(1e-4);
    let r_min = tube.max(1e-4);
    let r_seg = radial_seg.clamp(3, 128) as usize;
    let t_seg = tubular_seg.clamp(3, 128) as usize;
    let mut vertices = Vec::with_capacity((r_seg + 1) * (t_seg + 1));
    let mut indices = Vec::with_capacity(r_seg * t_seg * 6);

    for j in 0..=t_seg {
        let v = (j as f32) / (t_seg as f32);
        let phi = v * 2.0 * PI;
        let (sp, cp) = phi.sin_cos();
        for i in 0..=r_seg {
            let u = (i as f32) / (r_seg as f32);
            let theta = u * 2.0 * PI;
            let (st, ct) = theta.sin_cos();
            let ring = r_maj + r_min * cp;
            let px = ring * ct;
            let py = r_min * sp;
            let pz = -ring * st;
            let nx = cp * ct;
            let ny = sp;
            let nz = -cp * st;
            vertices.push(ModelVertex {
                pos: [px, py, pz],
                normal: [nx, ny, nz],
                uv: [u, v],
                color: [1.0; 4],
            });
        }
    }
    let stride = (r_seg + 1) as u32;
    for j in 0..t_seg as u32 {
        for i in 0..r_seg as u32 {
            let a = j * stride + i;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    ModelPrimitive {
        vertices,
        indices,
        material_index: None,
        is_front_face: false,
    }
}

fn build_plane_primitive(w: f32, h: f32) -> ModelPrimitive {
    let hw = (w * 0.5).max(1e-4);
    let hh = (h * 0.5).max(1e-4);
    ModelPrimitive {
        vertices: vec![
            ModelVertex { pos: [-hw, hh, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], color: [1.0; 4] },
            ModelVertex { pos: [hw, hh, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], color: [1.0; 4] },
            ModelVertex { pos: [hw, -hh, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], color: [1.0; 4] },
            ModelVertex { pos: [-hw, -hh, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0], color: [1.0; 4] },
        ],
        indices: vec![0, 3, 2, 0, 2, 1],
        material_index: None,
        is_front_face: true,
    }
}

// --- 2D SVG Path Flattening + Hole Bridging + Ear-Clipping Extrusion ---

fn signed_area_2d(pts: &[[f32; 2]]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f32;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        a += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * a
}

fn point_in_poly_2d(pt: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi[1] > pt[1]) != (pj[1] > pt[1]))
            && (pt[0] < (pj[0] - pi[0]) * (pt[1] - pi[1]) / (pj[1] - pi[1] + 1e-12) + pi[0])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let cross = |o: [f32; 2], u: [f32; 2], v: [f32; 2]| (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0]);
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    c1 >= -1e-7 && c2 >= -1e-7 && c3 >= -1e-7
}

fn bridge_hole(outer: Vec<[f32; 2]>, hole: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if outer.len() < 3 || hole.len() < 3 {
        return outer;
    }
    // Find rightmost vertex M in CW hole
    let mut m_idx = 0usize;
    for i in 1..hole.len() {
        if hole[i][0] > hole[m_idx][0] {
            m_idx = i;
        }
    }
    let m = hole[m_idx];

    // Cast ray +X from m to find closest edge intersection in outer
    let mut best_x = f32::INFINITY;
    let mut cand_v = 0usize;
    let on = outer.len();
    for i in 0..on {
        let a = outer[i];
        let b = outer[(i + 1) % on];
        if (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]) {
            let t = (m[1] - a[1]) / (b[1] - a[1]);
            let ix = a[0] + t * (b[0] - a[0]);
            if ix >= m[0] && ix < best_x {
                best_x = ix;
                cand_v = if a[0] >= b[0] { i } else { (i + 1) % on };
            }
        }
    }
    if best_x.is_infinite() {
        let mut best_d2 = f32::INFINITY;
        for (i, &p) in outer.iter().enumerate() {
            let d2 = (p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                cand_v = i;
            }
        }
    }

    let p = outer[cand_v];
    // Reflex check inside triangle (m, (best_x, m.y), p) -> snap to closest interior reflex vertex if needed
    let mut visible_idx = cand_v;
    if best_x.is_finite() && (p[0] - best_x).abs() > 1e-6 {
        let i_pt = [best_x, m[1]];
        let mut min_dist2 = (p[0] - m[0]).powi(2) + (p[1] - m[1]).powi(2);
        for (i, &r) in outer.iter().enumerate() {
            if i == cand_v {
                continue;
            }
            let in_t = if p[1] >= m[1] {
                point_in_tri_2d(r, m, i_pt, p)
            } else {
                point_in_tri_2d(r, m, p, i_pt)
            };
            if in_t {
                let d2 = (r[0] - m[0]).powi(2) + (r[1] - m[1]).powi(2);
                if d2 < min_dist2 {
                    min_dist2 = d2;
                    visible_idx = i;
                }
            }
        }
    }

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=visible_idx]);
    for k in 0..=hole.len() {
        merged.push(hole[(m_idx + k) % hole.len()]);
    }
    merged.push(outer[visible_idx]);
    merged.extend_from_slice(&outer[visible_idx + 1..]);
    merged
}

fn ear_clip_triangulate(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut idx_list: Vec<usize> = (0..n).collect();
    if signed_area_2d(pts) < 0.0 {
        idx_list.reverse();
    }
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n * 2;
    let mut i = 0usize;
    while idx_list.len() > 3 && guard > 0 {
        guard -= 1;
        let len = idx_list.len();
        let prev = idx_list[(i + len - 1) % len];
        let curr = idx_list[i % len];
        let next = idx_list[(i + 1) % len];
        let a = pts[prev];
        let b = pts[curr];
        let c = pts[next];
        let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if cross > 1e-8 {
            let mut empty = true;
            for &other in &idx_list {
                if other == prev || other == curr || other == next {
                    continue;
                }
                let po = pts[other];
                let same_as_tri = ((po[0] - a[0]).abs() <= 1e-6 && (po[1] - a[1]).abs() <= 1e-6)
                    || ((po[0] - b[0]).abs() <= 1e-6 && (po[1] - b[1]).abs() <= 1e-6)
                    || ((po[0] - c[0]).abs() <= 1e-6 && (po[1] - c[1]).abs() <= 1e-6);
                if same_as_tri {
                    continue;
                }
                if point_in_tri_2d(po, a, b, c) {
                    empty = false;
                    break;
                }
            }
            if empty {
                tris.push([prev, curr, next]);
                idx_list.remove(i % len);
                i = i % idx_list.len();
                continue;
            }
        }
        i = (i + 1) % len;
    }
    if idx_list.len() == 3 {
        tris.push([idx_list[0], idx_list[1], idx_list[2]]);
    }
    tris
}

fn build_extrude_primitives(
    svg_d: &str,
    depth: f32,
    bevel: f32,
    center: bool,
    curve_scale: f32,
) -> Vec<ModelPrimitive> {
    let Some(sk_path) = utils::parse_path::from_svg(svg_d) else {
        return Vec::new();
    };
    let mut contours: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut cur: Vec<[f32; 2]> = Vec::new();
    let push_pt = |list: &mut Vec<[f32; 2]>, x: f32, y: f32| {
        let p = [x, -y]; // Flip SVG +Y down -> 3D +Y up
        if let Some(last) = list.last() {
            if (last[0] - p[0]).abs() <= 1e-4 && (last[1] - p[1]).abs() <= 1e-4 {
                return;
            }
        }
        list.push(p);
    };

    for (verb, pts) in path::Iter::new(&sk_path, false) {
        match verb {
            path::Verb::Move => {
                if cur.len() >= 3 {
                    contours.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                if let Some(p) = pts.first() {
                    push_pt(&mut cur, p.x, p.y);
                }
            }
            path::Verb::Line => {
                if pts.len() >= 2 {
                    push_pt(&mut cur, pts[1].x, pts[1].y);
                }
            }
            path::Verb::Quad => {
                if pts.len() >= 3 {
                    let (p0, p1, p2) = (pts[0], pts[1], pts[2]);
                    let steps = 10usize;
                    for s in 1..=steps {
                        let t = (s as f32) / (steps as f32);
                        let u = 1.0 - t;
                        let x = u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x;
                        let y = u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y;
                        push_pt(&mut cur, x, y);
                    }
                }
            }
            path::Verb::Cubic => {
                if pts.len() >= 4 {
                    let (p0, p1, p2, p3) = (pts[0], pts[1], pts[2], pts[3]);
                    let steps = 12usize;
                    for s in 1..=steps {
                        let t = (s as f32) / (steps as f32);
                        let u = 1.0 - t;
                        let x = u * u * u * p0.x + 3.0 * u * u * t * p1.x + 3.0 * u * t * t * p2.x + t * t * t * p3.x;
                        let y = u * u * u * p0.y + 3.0 * u * u * t * p1.y + 3.0 * u * t * t * p2.y + t * t * t * p3.y;
                        push_pt(&mut cur, x, y);
                    }
                }
            }
            path::Verb::Conic => {
                if pts.len() >= 3 {
                    let steps = 10usize;
                    let (p0, p1, p2) = (pts[0], pts[1], pts[2]);
                    for s in 1..=steps {
                        let t = (s as f32) / (steps as f32);
                        let u = 1.0 - t;
                        let x = u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x;
                        let y = u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y;
                        push_pt(&mut cur, x, y);
                    }
                }
            }
            path::Verb::Close => {
                if cur.len() >= 3 {
                    contours.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            path::Verb::Done => {}
        }
    }
    if cur.len() >= 3 {
        contours.push(cur);
    }

    // Remove closing duplicate vertex & tiny contours
    let mut clean_rings: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for mut ring in contours {
        if ring.len() >= 2 {
            let f = ring[0];
            let l = ring[ring.len() - 1];
            if (f[0] - l[0]).abs() <= 1e-4 && (f[1] - l[1]).abs() <= 1e-4 {
                ring.pop();
            }
        }
        if ring.len() < 3 || signed_area_2d(&ring).abs() <= 1e-6 {
            continue;
        }
        for p in &ring {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        }
        clean_rings.push(ring);
    }
    if clean_rings.is_empty() {
        return Vec::new();
    }

    let cx = if center { (min_x + max_x) * 0.5 } else { 0.0 };
    let cy = if center { (min_y + max_y) * 0.5 } else { 0.0 };
    let sc = curve_scale.max(1e-5);
    for ring in &mut clean_rings {
        for p in ring.iter_mut() {
            p[0] = (p[0] - cx) * sc;
            p[1] = (p[1] - cy) * sc;
        }
    }
    let span_x = ((max_x - min_x) * sc).max(1e-4);
    let span_y = ((max_y - min_y) * sc).max(1e-4);
    let uv_min_x = (min_x - cx) * sc;
    let uv_max_y = (max_y - cy) * sc;

    // Classify outer rings vs holes by nesting parity (even = outer, odd = hole)
    let mut parents = vec![Vec::<usize>::new(); clean_rings.len()];
    for i in 0..clean_rings.len() {
        let probe = clean_rings[i][0];
        let area_i = signed_area_2d(&clean_rings[i]).abs();
        for j in 0..clean_rings.len() {
            if i == j || signed_area_2d(&clean_rings[j]).abs() <= area_i {
                continue;
            }
            if point_in_poly_2d(probe, &clean_rings[j]) {
                parents[i].push(j);
            }
        }
    }

    let mut outers: Vec<(usize, Vec<[f32; 2]>, Vec<Vec<[f32; 2]>>)> = Vec::new();
    let mut ring_to_outer = vec![None::<usize>; clean_rings.len()];
    for (i, ring) in clean_rings.iter().enumerate() {
        if parents[i].len() % 2 == 0 {
            let mut r = ring.clone();
            if signed_area_2d(&r) < 0.0 {
                r.reverse();
            }
            ring_to_outer[i] = Some(outers.len());
            outers.push((i, r, Vec::new()));
        }
    }
    for (i, ring) in clean_rings.iter().enumerate() {
        if parents[i].len() % 2 == 1 {
            // Find immediate enclosing outer ring (largest depth among even parents)
            if let Some(&outer_ring_idx) = parents[i]
                .iter()
                .filter(|&&p| parents[p].len() % 2 == 0)
                .max_by_key(|&&p| parents[p].len())
            {
                if let Some(oi) = ring_to_outer[outer_ring_idx] {
                    let mut h = ring.clone();
                    if signed_area_2d(&h) > 0.0 {
                        h.reverse();
                    }
                    outers[oi].2.push(h);
                }
            }
        }
    }

    let hd = (depth * 0.5).max(1e-4);
    let bev = bevel.clamp(0.0, hd * 0.45);
    let mut front_verts = Vec::new();
    let mut front_idxs = Vec::new();
    let mut side_verts = Vec::new();
    let mut side_idxs = Vec::new();

    for (_, mut outer, holes) in outers {
        // Side walls for outer (CCW) and every hole (CW -> normals point inward into hole!)
        let mut all_side_rings = vec![outer.clone()];
        all_side_rings.extend(holes.iter().cloned());
        for ring in &all_side_rings {
            let n = ring.len();
            let z_front = hd - bev;
            let z_back = -hd + bev;
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let edge = [b[0] - a[0], b[1] - a[1]];
                let len = (edge[0] * edge[0] + edge[1] * edge[1]).sqrt().max(1e-6);
                let out_n = [edge[1] / len, -edge[0] / len, 0.0];
                let out_x = if bev > 1e-4 { bev } else { 0.0 };
                let a_wall = [a[0] + out_n[0] * out_x, a[1] + out_n[1] * out_x];
                let b_wall = [b[0] + out_n[0] * out_x, b[1] + out_n[1] * out_x];
                let base = side_verts.len() as u32;
                let pts4 = [
                    ([a_wall[0], a_wall[1], z_front], [0.0, 0.0]),
                    ([b_wall[0], b_wall[1], z_front], [1.0, 0.0]),
                    ([b_wall[0], b_wall[1], z_back], [1.0, 1.0]),
                    ([a_wall[0], a_wall[1], z_back], [0.0, 1.0]),
                ];
                for (p, uv) in pts4 {
                    side_verts.push(ModelVertex { pos: p, normal: out_n, uv, color: [1.0; 4] });
                }
                side_idxs.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);

                if bev > 1e-4 {
                    // Watertight outward chamfer connecting cap boundary (a, b, +-hd) to flared side walls
                    let fn_chamfer = Vec3::new(out_n[0], out_n[1], 1.0).normalize();
                    let b_in = [
                        ([a[0], a[1], hd], [0.0, 0.0]),
                        ([b[0], b[1], hd], [1.0, 0.0]),
                        ([b_wall[0], b_wall[1], z_front], [1.0, 1.0]),
                        ([a_wall[0], a_wall[1], z_front], [0.0, 1.0]),
                    ];
                    let fbase = side_verts.len() as u32;
                    for (p, uv) in b_in {
                        side_verts.push(ModelVertex {
                            pos: p,
                            normal: [fn_chamfer.x, fn_chamfer.y, fn_chamfer.z],
                            uv,
                            color: [1.0; 4],
                        });
                    }
                    side_idxs.extend_from_slice(&[fbase, fbase + 3, fbase + 2, fbase, fbase + 2, fbase + 1]);

                    let bn_chamfer = Vec3::new(out_n[0], out_n[1], -1.0).normalize();
                    let b_out = [
                        ([a_wall[0], a_wall[1], z_back], [0.0, 0.0]),
                        ([b_wall[0], b_wall[1], z_back], [1.0, 0.0]),
                        ([b[0], b[1], -hd], [1.0, 1.0]),
                        ([a[0], a[1], -hd], [0.0, 1.0]),
                    ];
                    let bbase = side_verts.len() as u32;
                    for (p, uv) in b_out {
                        side_verts.push(ModelVertex {
                            pos: p,
                            normal: [bn_chamfer.x, bn_chamfer.y, bn_chamfer.z],
                            uv,
                            color: [1.0; 4],
                        });
                    }
                    side_idxs.extend_from_slice(&[bbase, bbase + 3, bbase + 2, bbase, bbase + 2, bbase + 1]);
                }
            }
        }

        // Merge holes into outer polygon & triangulate caps
        for h in holes {
            outer = bridge_hole(outer, h);
        }
        let tris = ear_clip_triangulate(&outer);
        let f_off = front_verts.len() as u32;
        for &p in &outer {
            let u = ((p[0] - uv_min_x) / span_x).clamp(0.0, 1.0);
            let v = ((uv_max_y - p[1]) / span_y).clamp(0.0, 1.0);
            front_verts.push(ModelVertex {
                pos: [p[0], p[1], hd],
                normal: [0.0, 0.0, 1.0],
                uv: [u, v],
                color: [1.0; 4],
            });
        }
        for [a, b, c] in &tris {
            front_idxs.extend_from_slice(&[f_off + *a as u32, f_off + *b as u32, f_off + *c as u32]);
        }

        let b_off = side_verts.len() as u32;
        for &p in &outer {
            let u = ((p[0] - uv_min_x) / span_x).clamp(0.0, 1.0);
            let v = ((uv_max_y - p[1]) / span_y).clamp(0.0, 1.0);
            side_verts.push(ModelVertex {
                pos: [p[0], p[1], -hd],
                normal: [0.0, 0.0, -1.0],
                uv: [1.0 - u, v],
                color: [1.0; 4],
            });
        }
        for [a, b, c] in &tris {
            side_idxs.extend_from_slice(&[b_off + *a as u32, b_off + *c as u32, b_off + *b as u32]);
        }
    }

    vec![
        ModelPrimitive {
            vertices: side_verts,
            indices: side_idxs,
            material_index: None,
            is_front_face: false,
        },
        ModelPrimitive {
            vertices: front_verts,
            indices: front_idxs,
            material_index: None,
            is_front_face: true,
        },
    ]
}

// ---------------------------------------------------------------------------
// Per-Thread Cache (Rendered Layer Image + Extrude Geometry Cache)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ExtrudeCacheKey {
    d: String,
    depth_bits: u32,
    bevel_bits: u32,
    center: bool,
    curve_scale_bits: u32,
}

struct CachedRender3dEntry {
    hash: u64,
    hits: u32,
    dst_rect: Rect,
    image: Option<Image>,
}

pub struct Scene3dThreadCache {
    extrude_meshes: LruCache<ExtrudeCacheKey, Arc<Vec<ModelPrimitive>>>,
    renders: LruCache<(String, u32, u32), CachedRender3dEntry>,
    scratch: TileScratch,
    tile_bins: Vec<Vec<usize>>,
}

impl Scene3dThreadCache {
    pub fn new() -> Self {
        Self {
            extrude_meshes: LruCache::new(NonZeroUsize::new(32).expect("non-zero")),
            renders: LruCache::new(NonZeroUsize::new(4).expect("non-zero")),
            scratch: TileScratch::new(),
            tile_bins: Vec::new(),
        }
    }

    fn get_or_build_extrude(
        &mut self,
        d: &str,
        depth: f32,
        bevel: f32,
        center: bool,
        curve_scale: f32,
    ) -> Arc<Vec<ModelPrimitive>> {
        let key = ExtrudeCacheKey {
            d: d.to_string(),
            depth_bits: depth.to_bits(),
            bevel_bits: bevel.to_bits(),
            center,
            curve_scale_bits: curve_scale.to_bits(),
        };
        if let Some(cached) = self.extrude_meshes.get(&key) {
            return Arc::clone(cached);
        }
        let built = Arc::new(build_extrude_primitives(d, depth, bevel, center, curve_scale));
        self.extrude_meshes.put(key, Arc::clone(&built));
        built
    }
}

impl Default for Scene3dThreadCache {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Scene3d Hash (Deterministic Frame/Texture Cache Key)
// ---------------------------------------------------------------------------

fn hash_scene3d(s3d: &EvaluatedScene3d, px_w: u32, px_h: u32) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    px_w.hash(&mut h);
    px_h.hash(&mut h);
    let hp3 = |p: Point3, hasher: &mut std::collections::hash_map::DefaultHasher| {
        p.x.to_bits().hash(hasher);
        p.y.to_bits().hash(hasher);
        p.z.to_bits().hash(hasher);
    };
    hp3(s3d.camera.position, &mut h);
    hp3(s3d.camera.target, &mut h);
    hp3(s3d.camera.up, &mut h);
    s3d.camera.fov_deg.to_bits().hash(&mut h);
    s3d.camera.near.to_bits().hash(&mut h);
    s3d.camera.far.to_bits().hash(&mut h);
    s3d.ambient_color.hash(&mut h);
    s3d.ambient_intensity.to_bits().hash(&mut h);
    s3d.environment_intensity.to_bits().hash(&mut h);
    s3d.msaa.hash(&mut h);
    if let Some(cs) = &s3d.contact_shadow {
        true.hash(&mut h);
        cs.y.to_bits().hash(&mut h);
        cs.opacity.to_bits().hash(&mut h);
        cs.scale.to_bits().hash(&mut h);
        cs.blur.to_bits().hash(&mut h);
        cs.color.hash(&mut h);
    }
    for l in &s3d.lights {
        match l {
            EvaluatedLight3d::Directional { direction, color, intensity } => {
                0u8.hash(&mut h);
                hp3(*direction, &mut h);
                color.hash(&mut h);
                intensity.to_bits().hash(&mut h);
            }
            EvaluatedLight3d::Point { position, color, intensity, range } => {
                1u8.hash(&mut h);
                hp3(*position, &mut h);
                color.hash(&mut h);
                intensity.to_bits().hash(&mut h);
                range.to_bits().hash(&mut h);
            }
        }
    }
    fn hash_mat(m: &EvaluatedMaterial3d, h: &mut std::collections::hash_map::DefaultHasher) {
        m.base_color.hash(h);
        m.metallic.to_bits().hash(h);
        m.roughness.to_bits().hash(h);
        m.emissive.hash(h);
        m.emissive_intensity.to_bits().hash(h);
        m.opacity.to_bits().hash(h);
        m.double_sided.hash(h);
        m.texture.hash(h);
        m.uv_scale[0].to_bits().hash(h);
        m.uv_scale[1].to_bits().hash(h);
    }
    fn hash_nodes(nodes: &[EvaluatedNode3d], h: &mut std::collections::hash_map::DefaultHasher) {
        for n in nodes {
            n.id.hash(h);
            for p in [n.transform.position, n.transform.rotation_deg, n.transform.scale, n.transform.pivot] {
                p.x.to_bits().hash(h);
                p.y.to_bits().hash(h);
                p.z.to_bits().hash(h);
            }
            match &n.kind {
                EvaluatedNode3dKind::Group => 0u8.hash(h),
                EvaluatedNode3dKind::Mesh { geometry, material, front_material } => {
                    1u8.hash(h);
                    match geometry {
                        EvaluatedGeometry3d::Box { width, height, depth, radius } => {
                            0u8.hash(h);
                            width.to_bits().hash(h);
                            height.to_bits().hash(h);
                            depth.to_bits().hash(h);
                            radius.to_bits().hash(h);
                        }
                        EvaluatedGeometry3d::Sphere { radius, sectors, stacks } => {
                            1u8.hash(h);
                            radius.to_bits().hash(h);
                            sectors.hash(h);
                            stacks.hash(h);
                        }
                        EvaluatedGeometry3d::Cylinder { radius_top, radius_bottom, height, sectors } => {
                            2u8.hash(h);
                            radius_top.to_bits().hash(h);
                            radius_bottom.to_bits().hash(h);
                            height.to_bits().hash(h);
                            sectors.hash(h);
                        }
                        EvaluatedGeometry3d::Torus { radius, tube_radius, radial_segments, tubular_segments } => {
                            3u8.hash(h);
                            radius.to_bits().hash(h);
                            tube_radius.to_bits().hash(h);
                            radial_segments.hash(h);
                            tubular_segments.hash(h);
                        }
                        EvaluatedGeometry3d::Plane { width, height } => {
                            4u8.hash(h);
                            width.to_bits().hash(h);
                            height.to_bits().hash(h);
                        }
                        EvaluatedGeometry3d::Extrude { d, depth, bevel, center, curve_scale } => {
                            5u8.hash(h);
                            d.hash(h);
                            depth.to_bits().hash(h);
                            bevel.to_bits().hash(h);
                            center.hash(h);
                            curve_scale.to_bits().hash(h);
                        }
                    }
                    hash_mat(material, h);
                    if let Some(fm) = front_material {
                        true.hash(h);
                        hash_mat(fm, h);
                    }
                }
                EvaluatedNode3dKind::Model {
                    asset_id,
                    animation_index,
                    animation_time_sec,
                    loop_animation,
                    material_override,
                } => {
                    2u8.hash(h);
                    asset_id.hash(h);
                    animation_index.hash(h);
                    animation_time_sec.to_bits().hash(h);
                    loop_animation.hash(h);
                    if let Some(mo) = material_override {
                        true.hash(h);
                        hash_mat(mo, h);
                    }
                }
            }
            hash_nodes(&n.children, h);
        }
    }
    hash_nodes(&s3d.nodes, &mut h);
    h.finish()
}

// ---------------------------------------------------------------------------
// Rasterizer Pipeline (Triangle Setup, Near Clip, 64x64 Tile Binning, PBR)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TexSource<'a> {
    pixels: &'a [u8],
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
struct PbrPrecomp {
    r_rough: f32,
    a2: f32,
    k_smith: f32,
    diff_base: f32,
    a2e: f32,
    a4e: f32,
    box_gain: f32,
    a2r: f32,
    a4r: f32,
}

impl PbrPrecomp {
    fn new(metallic: f32, roughness: f32) -> Self {
        let r_rough = roughness.clamp(0.04, 1.0);
        let alpha = r_rough * r_rough;
        let a2 = alpha * alpha;
        let k_smith = ((r_rough + 1.0) * (r_rough + 1.0)) * 0.125;
        let diff_base = (1.0 - metallic) * (1.0 / PI);
        let a2e = alpha.max(0.025);
        let a4e = a2e * a2e;
        let box_gain = 1.8 - r_rough * 1.1;
        let a2r = (a2e * 1.45).min(1.0);
        let a4r = a2r * a2r;
        Self { r_rough, a2, k_smith, diff_base, a2e, a4e, box_gain, a2r, a4r }
    }
}

#[derive(Clone, Copy)]
struct ShadeMaterial {
    base_color: [f32; 4], // linear RGBA 0..1
    metallic: f32,
    emissive: [f32; 3],   // linear RGB
    double_sided: bool,
    unlit: bool,
    tex_index: Option<usize>,
    uv_scale: [f32; 2],
    contact_shadow: Option<([u8; 3], f32, f32)>,
    pbr: PbrPrecomp,
}

#[derive(Clone, Copy)]
enum ShadeLight {
    Directional {
        dir_to_light: Vec3,
        color_intensity: Vec3,
    },
    Point {
        pos: Vec3,
        color_intensity: Vec3,
        range: f32,
    },
}

#[derive(Clone, Copy)]
struct ClipVert {
    clip: [f32; 4],
    world: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    color: [f32; 4],
}

#[derive(Clone, Copy)]
struct ScreenTri {
    x0: f32, y0: f32, z0: f32, inv_w0: f32,
    x1: f32, y1: f32, z1: f32, inv_w1: f32,
    x2: f32, y2: f32, z2: f32, inv_w2: f32,
    inv_area: f32,
    w0: Vec3, w1: Vec3, w2: Vec3,
    n0: Vec3, n1: Vec3, n2: Vec3,
    uv0: [f32; 2], uv1: [f32; 2], uv2: [f32; 2],
    c0: [f32; 4], c1: [f32; 4], c2: [f32; 4],
    mat_idx: usize,
    is_transparent: bool,
    unit_vcol: bool,
    flat_normal: bool,
    min_px: i32,
    max_px: i32,
    min_py: i32,
    max_py: i32,
}

static SRGB_TO_LIN_LUT: OnceLock<[f32; 256]> = OnceLock::new();
static LIN_TO_SRGB_LUT: OnceLock<[u8; 4096]> = OnceLock::new();

#[inline]
fn srgb_to_linear_u8(v: u8) -> f32 {
    let lut = SRGB_TO_LIN_LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let x = (i as f32) * (1.0 / 255.0);
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    lut[v as usize]
}

#[inline]
fn srgb_color_linear(c: ColorRgba) -> [f32; 4] {
    [
        srgb_to_linear_u8(c.r),
        srgb_to_linear_u8(c.g),
        srgb_to_linear_u8(c.b),
        (c.a as f32) * (1.0 / 255.0),
    ]
}

#[inline]
fn linear_to_srgb_u8(lin: f32) -> u8 {
    let lut = LIN_TO_SRGB_LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = (i as f32) / 4095.0;
            let s = if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
        })
    });
    let idx = (lin.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
    lut[idx.min(4095)]
}

struct TileScratch {
    depth: Vec<f32>,
    color: Vec<[u8; 4]>,
}

impl TileScratch {
    fn new() -> Self {
        Self {
            depth: vec![1.0f32; TILE_SIZE * TILE_SIZE * 4],
            color: vec![[0u8; 4]; TILE_SIZE * TILE_SIZE * 4],
        }
    }
}

static ACTIVE_SCENE3D_CALLERS: AtomicUsize = AtomicUsize::new(0);

struct ActiveCallerGuard;
impl ActiveCallerGuard {
    fn enter() -> (Self, usize) {
        let prev = ACTIVE_SCENE3D_CALLERS.fetch_add(1, Ordering::Relaxed);
        (Self, prev)
    }
}
impl Drop for ActiveCallerGuard {
    fn drop(&mut self) {
        ACTIVE_SCENE3D_CALLERS.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    static TLS_TILE_SCRATCH: RefCell<TileScratch> = RefCell::new(TileScratch::new());
}

#[inline]
fn aces_filmic(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

fn build_node3d_mat4(t: &framex_ir::EvaluatedTransform3d) -> Mat4 {
    let pos = Vec3::from_p3(t.position);
    let piv = Vec3::from_p3(t.pivot);
    let scl = Vec3::from_p3(t.scale);
    let mut m = Mat4::translate(pos.add(piv));
    if t.rotation_deg.y.abs() > 1e-4 {
        m = m.mul(&Mat4::rotate_y(t.rotation_deg.y));
    }
    if t.rotation_deg.x.abs() > 1e-4 {
        m = m.mul(&Mat4::rotate_x(t.rotation_deg.x));
    }
    if t.rotation_deg.z.abs() > 1e-4 {
        m = m.mul(&Mat4::rotate_z(t.rotation_deg.z));
    }
    if (scl.x - 1.0).abs() > 1e-4 || (scl.y - 1.0).abs() > 1e-4 || (scl.z - 1.0).abs() > 1e-4 {
        m = m.mul(&Mat4::scale(scl));
    }
    if piv.len_sq() > 1e-8 {
        m = m.mul(&Mat4::translate(piv.mul_s(-1.0)));
    }
    m
}

fn sample_anim_vec3(ch: &ModelAnimChannel, time: f32) -> Option<Vec3> {
    let times = &ch.inputs;
    if times.is_empty() {
        return None;
    }
    let stride = if ch.interp == AnimInterp::CubicSpline { 9 } else { 3 };
    let val_at = |kf: usize| -> Vec3 {
        let base = if ch.interp == AnimInterp::CubicSpline { kf * 9 + 3 } else { kf * 3 };
        if base + 2 >= ch.outputs.len() {
            return Vec3::ZERO;
        }
        Vec3::new(ch.outputs[base], ch.outputs[base + 1], ch.outputs[base + 2])
    };
    let _ = stride;
    if time <= times[0] || times.len() == 1 {
        return Some(val_at(0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some(val_at(last));
    }
    let pos = times.partition_point(|&t| t <= time).clamp(1, last);
    let t0 = times[pos - 1];
    let t1 = times[pos];
    if ch.interp == AnimInterp::Step || (t1 - t0).abs() <= 1e-6 {
        return Some(val_at(pos - 1));
    }
    let frac = ((time - t0) / (t1 - t0)).clamp(0.0, 1.0);
    Some(val_at(pos - 1).lerp(val_at(pos), frac))
}

fn sample_anim_quat(ch: &ModelAnimChannel, time: f32) -> Option<Quat> {
    let times = &ch.inputs;
    if times.is_empty() {
        return None;
    }
    let q_at = |kf: usize| -> Quat {
        let base = if ch.interp == AnimInterp::CubicSpline { kf * 12 + 4 } else { kf * 4 };
        if base + 3 >= ch.outputs.len() {
            return Quat::IDENTITY;
        }
        Quat {
            x: ch.outputs[base],
            y: ch.outputs[base + 1],
            z: ch.outputs[base + 2],
            w: ch.outputs[base + 3],
        }
        .normalize()
    };
    if time <= times[0] || times.len() == 1 {
        return Some(q_at(0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some(q_at(last));
    }
    let pos = times.partition_point(|&t| t <= time).clamp(1, last);
    let t0 = times[pos - 1];
    let t1 = times[pos];
    if ch.interp == AnimInterp::Step || (t1 - t0).abs() <= 1e-6 {
        return Some(q_at(pos - 1));
    }
    let frac = ((time - t0) / (t1 - t0)).clamp(0.0, 1.0);
    Some(q_at(pos - 1).slerp(q_at(pos), frac))
}

#[inline]
fn lerp_clip_vert(a: &ClipVert, b: &ClipVert, t: f32) -> ClipVert {
    ClipVert {
        clip: [
            a.clip[0] + (b.clip[0] - a.clip[0]) * t,
            a.clip[1] + (b.clip[1] - a.clip[1]) * t,
            a.clip[2] + (b.clip[2] - a.clip[2]) * t,
            a.clip[3] + (b.clip[3] - a.clip[3]) * t,
        ],
        world: a.world.lerp(b.world, t),
        normal: a.normal.lerp(b.normal, t).normalize(),
        uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t],
        color: [
            a.color[0] + (b.color[0] - a.color[0]) * t,
            a.color[1] + (b.color[1] - a.color[1]) * t,
            a.color[2] + (b.color[2] - a.color[2]) * t,
            a.color[3] + (b.color[3] - a.color[3]) * t,
        ],
    }
}

/// Clips a triangle against the near plane `clip.z >= 0.0` (`perspective_rh_zo`) into 0, 1, or 2 triangles.
fn clip_near_plane(tri: [ClipVert; 3], out: &mut [[ClipVert; 3]; 2]) -> usize {
    let d0 = tri[0].clip[2];
    let d1 = tri[1].clip[2];
    let d2 = tri[2].clip[2];
    let inside = [d0 >= 0.0 && tri[0].clip[3] > 1e-5, d1 >= 0.0 && tri[1].clip[3] > 1e-5, d2 >= 0.0 && tri[2].clip[3] > 1e-5];
    let count = inside[0] as usize + inside[1] as usize + inside[2] as usize;
    if count == 0 {
        return 0;
    }
    if count == 3 {
        out[0] = tri;
        return 1;
    }

    let mut poly = [tri[0]; 4];
    let mut plen = 0usize;
    for i in 0..3 {
        let a = &tri[i];
        let b = &tri[(i + 1) % 3];
        let da = a.clip[2];
        let db = b.clip[2];
        let ina = da >= 0.0 && a.clip[3] > 1e-5;
        let inb = db >= 0.0 && b.clip[3] > 1e-5;
        if ina {
            poly[plen] = *a;
            plen += 1;
        }
        if ina != inb {
            let denom = da - db;
            let t = if denom.abs() > 1e-6 { (da / denom).clamp(0.0, 1.0) } else { 0.5 };
            poly[plen] = lerp_clip_vert(a, b, t);
            plen += 1;
        }
    }
    if plen < 3 {
        return 0;
    }
    out[0] = [poly[0], poly[1], poly[2]];
    if plen == 4 {
        out[1] = [poly[0], poly[2], poly[3]];
        2
    } else {
        1
    }
}

#[inline]
fn sample_texture_bilinear(tex: &TexSource<'_>, u: f32, v: f32, uv_scale: [f32; 2]) -> [f32; 4] {
    let uu = (u * uv_scale[0]).rem_euclid(1.0);
    let vv = (v * uv_scale[1]).rem_euclid(1.0);
    let w = tex.width as f32;
    let h = tex.height as f32;
    let fx = uu * w - 0.5;
    let fy = vv * h - 0.5;
    let x0 = (fx.floor() as i32).rem_euclid(tex.width as i32) as usize;
    let y0 = (fy.floor() as i32).rem_euclid(tex.height as i32) as usize;
    let x1 = (x0 + 1) % (tex.width as usize);
    let y1 = (y0 + 1) % (tex.height as usize);
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let stride = (tex.width as usize) * 4;

    let fetch = |x: usize, y: usize| -> [f32; 4] {
        let i = y * stride + x * 4;
        let a = tex.pixels[i + 3];
        if a == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let af = (a as f32) * (1.0 / 255.0);
        // Stored pixels are Premul; recover straight RGB cleanly before sRGB->linear
        let unpremul = |c: u8| -> u8 {
            if a == 255 { c } else { ((c as u16 * 255 + (a as u16 / 2)) / a as u16).min(255) as u8 }
        };
        [
            srgb_to_linear_u8(unpremul(tex.pixels[i])),
            srgb_to_linear_u8(unpremul(tex.pixels[i + 1])),
            srgb_to_linear_u8(unpremul(tex.pixels[i + 2])),
            af,
        ]
    };
    let c00 = fetch(x0, y0);
    let c10 = fetch(x1, y0);
    let c01 = fetch(x0, y1);
    let c11 = fetch(x1, y1);
    let mut out = [0.0f32; 4];
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    for k in 0..4 {
        out[k] = c00[k] * w00 + c10[k] * w10 + c01[k] * w01 + c11[k] * w11;
    }
    out
}

#[inline]
fn shade_pbr(
    world_pos: Vec3,
    n: Vec3,
    cam_pos: Vec3,
    albedo: [f32; 3],
    mat: &ShadeMaterial,
    lights: &[ShadeLight],
    ambient_rgb: Vec3,
    env_intensity: f32,
) -> [f32; 3] {
    let v = fast_normalize(cam_pos.sub(world_pos));
    let ndotv = n.dot(v).max(1e-4);
    let metallic = mat.metallic;
    let emissive = mat.emissive;
    let pbr = &mat.pbr;
    let r_rough = pbr.r_rough;
    let a2 = pbr.a2;
    let k_smith = pbr.k_smith;
    let diff_base = pbr.diff_base;

    let f0 = [
        0.04 + (albedo[0] - 0.04) * metallic,
        0.04 + (albedo[1] - 0.04) * metallic,
        0.04 + (albedo[2] - 0.04) * metallic,
    ];

    let mut lo = [0.0f32; 3];
    for l in lights {
        let (l_dir, radiance) = match *l {
            ShadeLight::Directional { dir_to_light, color_intensity } => (dir_to_light, color_intensity),
            ShadeLight::Point { pos, color_intensity, range } => {
                let d_vec = pos.sub(world_pos);
                let dist2 = d_vec.len_sq().max(1e-4);
                let inv_d = fast_inv_sqrt(dist2);
                let dist = dist2 * inv_d;
                let atten = (1.0 - (dist / range).powi(4)).max(0.0).powi(2) / (1.0 + dist2 * 0.25);
                (d_vec.mul_s(inv_d), color_intensity.mul_s(atten))
            }
        };
        let ndotl = n.dot(l_dir).max(0.0);
        if ndotl <= 1e-5 {
            continue;
        }
        let h = fast_normalize(v.add(l_dir));
        let ndoth = n.dot(h).max(0.0);
        let hdotv = h.dot(v).max(0.0);

        // GGX Normal Distribution
        let denom_d = ndoth * ndoth * (a2 - 1.0) + 1.0;
        let ndf = a2 / (PI * denom_d * denom_d + 1e-6);

        // Smith Geometry
        let gv = ndotv / (ndotv * (1.0 - k_smith) + k_smith);
        let gl = ndotl / (ndotl * (1.0 - k_smith) + k_smith);
        let g = gv * gl;

        let omh = 1.0 - hdotv;
        let omh2 = omh * omh;
        let f_term = omh2 * omh2 * omh;
        let spec_denom = (4.0 * ndotv * ndotl).max(1e-4);
        let spec_factor = (ndf * g) / spec_denom;

        let rad = [radiance.x, radiance.y, radiance.z];
        for c in 0..3 {
            let f = f0[c] + (1.0 - f0[c]) * f_term;
            let kd = (1.0 - f) * diff_base;
            lo[c] += (kd * albedo[c] + f * spec_factor) * rad[c] * ndotl;
        }
    }

    // Analytic 3-lobe Studio HDRI Environment IBL (hemisphere diffuse + rational GGX softbox/rim reflection)
    let mut ibl = [0.0f32; 3];
    if env_intensity > 1e-4 {
        const SOFTBOX_DIR: Vec3 = Vec3::new(0.4521601, 0.7536002, 0.4823041);
        const RIM_DIR: Vec3 = Vec3::new(-0.7282190, 0.3539953, -0.5866208);
        let hemi = (n.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let sky = [0.62, 0.72, 0.88];
        let ground = [0.10, 0.11, 0.14];
        let refl = n.mul_s(2.0 * n.dot(v)).sub(v);
        let c_box = refl.dot(SOFTBOX_DIR).max(0.0);
        let d_box = c_box * c_box * (pbr.a2e - 1.0) + 1.0;
        let box_spec = (pbr.a4e / (d_box * d_box)) * pbr.box_gain;

        let c_rim = refl.dot(RIM_DIR).max(0.0);
        let d_rim = c_rim * c_rim * (pbr.a2r - 1.0) + 1.0;
        let rim_spec = (pbr.a4r / (d_rim * d_rim)) * 0.85;

        let dome_up = (refl.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let env_spec = [
            0.14 + 0.36 * dome_up + box_spec * 1.05 + rim_spec * 0.45,
            0.16 + 0.40 * dome_up + box_spec * 0.98 + rim_spec * 0.72,
            0.20 + 0.48 * dome_up + box_spec * 0.92 + rim_spec * 1.05,
        ];
        let omv = 1.0 - ndotv;
        let omv2 = omv * omv;
        let fresnel_r = omv2 * omv2 * omv;
        for c in 0..3 {
            let f_max = f0[c].max(1.0 - r_rough);
            let f_env = f0[c] + (f_max - f0[c]) * fresnel_r;
            let irr = ground[c] + (sky[c] - ground[c]) * hemi;
            let diff_env = (1.0 - f_env) * (1.0 - metallic) * irr * albedo[c] * 0.55;
            ibl[c] = (diff_env + f_env * env_spec[c]) * env_intensity;
        }
    }

    let amb = [ambient_rgb.x, ambient_rgb.y, ambient_rgb.z];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let lin = lo[c] + ibl[c] + amb[c] * albedo[c] * (1.0 - 0.35 * metallic) + emissive[c];
        out[c] = aces_filmic(lin.max(0.0));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collect_render_mesh(
    prims: &[ModelPrimitive],
    world_mat: &Mat4,
    vp_mat: &Mat4,
    default_mat: &EvaluatedMaterial3d,
    front_mat_opt: Option<&EvaluatedMaterial3d>,
    override_mat_opt: Option<&EvaluatedMaterial3d>,
    model_mats: &[ModelMaterial],
    model_tex_base: usize,
    image_tex_indices: &HashMap<EvaluatedTexture3d, usize>,
    px_w: f32,
    px_h: f32,
    materials: &mut Vec<ShadeMaterial>,
    tris: &mut Vec<ScreenTri>,
    world_bounds: &mut (Vec3, Vec3, bool),
) {
    let n_mat = world_mat.normal_matrix3();
    for prim in prims {
        if prim.vertices.is_empty() || prim.indices.len() < 3 {
            continue;
        }
        // Choose material: front_material for `+Z` front face if set, else material_override, else model material, else default_mat
        let shade_mat = if prim.is_front_face {
            if let Some(fm) = front_mat_opt {
                eval_mat_to_shade(fm, image_tex_indices)
            } else {
                eval_mat_to_shade(default_mat, image_tex_indices)
            }
        } else if let Some(mo) = override_mat_opt {
            eval_mat_to_shade(mo, image_tex_indices)
        } else if let Some(mi) = prim.material_index.and_then(|i| model_mats.get(i)) {
            ShadeMaterial {
                base_color: [
                    mi.base_color[0],
                    mi.base_color[1],
                    mi.base_color[2],
                    mi.base_color[3],
                ],
                metallic: mi.metallic,
                emissive: mi.emissive,
                double_sided: mi.double_sided,
                unlit: false,
                tex_index: mi.texture_index.map(|ti| model_tex_base + ti),
                uv_scale: [1.0, 1.0],
                contact_shadow: None,
                pbr: PbrPrecomp::new(mi.metallic, mi.roughness),
            }
        } else {
            eval_mat_to_shade(default_mat, image_tex_indices)
        };
        if shade_mat.base_color[3] <= 1e-4 {
            continue;
        }
        let mat_idx = materials.len();
        materials.push(shade_mat);

        // Transform all vertices once per primitive
        let mut xformed = Vec::with_capacity(prim.vertices.len());
        for v in &prim.vertices {
            let p_local = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            let wp = world_mat.mul_point(p_local);
            world_bounds.0.x = world_bounds.0.x.min(wp.x);
            world_bounds.0.y = world_bounds.0.y.min(wp.y);
            world_bounds.0.z = world_bounds.0.z.min(wp.z);
            world_bounds.1.x = world_bounds.1.x.max(wp.x);
            world_bounds.1.y = world_bounds.1.y.max(wp.y);
            world_bounds.1.z = world_bounds.1.z.max(wp.z);
            world_bounds.2 = true;

            let clip = vp_mat.mul_vec4(wp, 1.0);
            let n = mul_normal3(&n_mat, Vec3::new(v.normal[0], v.normal[1], v.normal[2]));
            xformed.push(ClipVert {
                clip,
                world: wp,
                normal: n,
                uv: v.uv,
                color: v.color,
            });
        }

        let is_transparent = shade_mat.base_color[3] < 0.995;
        let mut clipped = [[xformed[0]; 3]; 2];
        for idx_tri in prim.indices.chunks_exact(3) {
            let (i0, i1, i2) = (idx_tri[0] as usize, idx_tri[1] as usize, idx_tri[2] as usize);
            if i0 >= xformed.len() || i1 >= xformed.len() || i2 >= xformed.len() {
                continue;
            }
            let n_clipped = clip_near_plane([xformed[i0], xformed[i1], xformed[i2]], &mut clipped);
            for ct in &clipped[..n_clipped] {
                let mut v0 = ct[0];
                let mut v1 = ct[1];
                let mut v2 = ct[2];
                let iw0 = 1.0 / v0.clip[3].max(1e-5);
                let iw1 = 1.0 / v1.clip[3].max(1e-5);
                let iw2 = 1.0 / v2.clip[3].max(1e-5);

                let x0 = (v0.clip[0] * iw0 * 0.5 + 0.5) * px_w;
                let y0 = (0.5 - v0.clip[1] * iw0 * 0.5) * px_h;
                let z0 = (v0.clip[2] * iw0).clamp(0.0, 1.0);
                let mut x1 = (v1.clip[0] * iw1 * 0.5 + 0.5) * px_w;
                let mut y1 = (0.5 - v1.clip[1] * iw1 * 0.5) * px_h;
                let mut z1 = (v1.clip[2] * iw1).clamp(0.0, 1.0);
                let mut x2 = (v2.clip[0] * iw2 * 0.5 + 0.5) * px_w;
                let mut y2 = (0.5 - v2.clip[1] * iw2 * 0.5) * px_h;
                let mut z2 = (v2.clip[2] * iw2).clamp(0.0, 1.0);

                // In top-down pixel coords, right-handed CCW triangles have signed area < 0.
                let mut area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
                if area.abs() <= 1e-4 {
                    continue;
                }
                if area > 0.0 {
                    if !shade_mat.double_sided {
                        continue;
                    }
                    std::mem::swap(&mut v1, &mut v2);
                    std::mem::swap(&mut x1, &mut x2);
                    std::mem::swap(&mut y1, &mut y2);
                    std::mem::swap(&mut z1, &mut z2);
                    v0.normal = v0.normal.mul_s(-1.0);
                    v1.normal = v1.normal.mul_s(-1.0);
                    v2.normal = v2.normal.mul_s(-1.0);
                    area = -area;
                }
                let (iw1_f, iw2_f) = (1.0 / v1.clip[3].max(1e-5), 1.0 / v2.clip[3].max(1e-5));

                let min_px = x0.min(x1).min(x2).floor() as i32;
                let max_px = x0.max(x1).max(x2).ceil() as i32;
                let min_py = y0.min(y1).min(y2).floor() as i32;
                let max_py = y0.max(y1).max(y2).ceil() as i32;
                if max_px < 0 || max_py < 0 || min_px >= px_w as i32 || min_py >= px_h as i32 {
                    continue;
                }
                let unit_vcol = v0.color == [1.0, 1.0, 1.0, 1.0]
                    && v1.color == [1.0, 1.0, 1.0, 1.0]
                    && v2.color == [1.0, 1.0, 1.0, 1.0];
                let flat_normal = (v0.normal.x - v1.normal.x).abs() <= 1e-5
                    && (v0.normal.y - v1.normal.y).abs() <= 1e-5
                    && (v0.normal.z - v1.normal.z).abs() <= 1e-5
                    && (v0.normal.x - v2.normal.x).abs() <= 1e-5
                    && (v0.normal.y - v2.normal.y).abs() <= 1e-5
                    && (v0.normal.z - v2.normal.z).abs() <= 1e-5;
                tris.push(ScreenTri {
                    x0, y0, z0, inv_w0: iw0,
                    x1, y1, z1, inv_w1: iw1_f,
                    x2, y2, z2, inv_w2: iw2_f,
                    inv_area: -1.0 / area,
                    w0: v0.world, w1: v1.world, w2: v2.world,
                    n0: v0.normal, n1: v1.normal, n2: v2.normal,
                    uv0: v0.uv, uv1: v1.uv, uv2: v2.uv,
                    c0: v0.color, c1: v1.color, c2: v2.color,
                    mat_idx,
                    is_transparent,
                    unit_vcol,
                    flat_normal,
                    min_px: min_px.max(0),
                    max_px: max_px.min((px_w as i32) - 1),
                    min_py: min_py.max(0),
                    max_py: max_py.min((px_h as i32) - 1),
                });
            }
        }
    }
}

fn eval_mat_to_shade(
    m: &EvaluatedMaterial3d,
    tex_map: &HashMap<EvaluatedTexture3d, usize>,
) -> ShadeMaterial {
    let e = srgb_color_linear(m.emissive);
    let mut bc = srgb_color_linear(m.base_color);
    bc[3] = (bc[3] * m.opacity).clamp(0.0, 1.0);
    ShadeMaterial {
        base_color: bc,
        metallic: m.metallic,
        emissive: [
            e[0] * m.emissive_intensity,
            e[1] * m.emissive_intensity,
            e[2] * m.emissive_intensity,
        ],
        double_sided: m.double_sided,
        unlit: false,
        tex_index: m.texture.as_ref().and_then(|t| tex_map.get(t).copied()),
        uv_scale: m.uv_scale,
        contact_shadow: None,
        pbr: PbrPrecomp::new(m.metallic, m.roughness),
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_nodes_collect(
    nodes: &[EvaluatedNode3d],
    parent_mat: &Mat4,
    vp_mat: &Mat4,
    px_w: f32,
    px_h: f32,
    assets: &AssetPool,
    cache: &mut Scene3dThreadCache,
    model_tex_bases: &HashMap<String, usize>,
    image_tex_indices: &HashMap<EvaluatedTexture3d, usize>,
    materials: &mut Vec<ShadeMaterial>,
    tris: &mut Vec<ScreenTri>,
    world_bounds: &mut (Vec3, Vec3, bool),
) {
    let fallback_mat = EvaluatedMaterial3d {
        base_color: ColorRgba::WHITE,
        metallic: 0.0,
        roughness: 0.45,
        emissive: ColorRgba::BLACK,
        emissive_intensity: 0.0,
        opacity: 1.0,
        double_sided: false,
        texture: None,
        uv_scale: [1.0, 1.0],
    };

    for node in nodes {
        let local_mat = build_node3d_mat4(&node.transform);
        let world_mat = parent_mat.mul(&local_mat);
        match &node.kind {
            EvaluatedNode3dKind::Group => {}
            EvaluatedNode3dKind::Mesh {
                geometry,
                material,
                front_material,
            } => match geometry {
                EvaluatedGeometry3d::Box { width, height, depth, radius } => {
                    let prims = build_box_primitives(*width, *height, *depth, *radius);
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        front_material.as_ref(),
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
                EvaluatedGeometry3d::Sphere { radius, sectors, stacks } => {
                    let prims = [build_sphere_primitive(*radius, *sectors, *stacks)];
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        None,
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
                EvaluatedGeometry3d::Cylinder { radius_top, radius_bottom, height, sectors } => {
                    let prims = [build_cylinder_primitive(*radius_top, *radius_bottom, *height, *sectors)];
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        None,
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
                EvaluatedGeometry3d::Torus { radius, tube_radius, radial_segments, tubular_segments } => {
                    let prims = [build_torus_primitive(*radius, *tube_radius, *radial_segments, *tubular_segments)];
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        None,
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
                EvaluatedGeometry3d::Plane { width, height } => {
                    let prims = [build_plane_primitive(*width, *height)];
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        front_material.as_ref(),
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
                EvaluatedGeometry3d::Extrude { d, depth, bevel, center, curve_scale } => {
                    let prims = cache.get_or_build_extrude(d, *depth, *bevel, *center, *curve_scale);
                    collect_render_mesh(
                        &prims,
                        &world_mat,
                        vp_mat,
                        material,
                        front_material.as_ref(),
                        None,
                        &[],
                        0,
                        image_tex_indices,
                        px_w,
                        px_h,
                        materials,
                        tris,
                        world_bounds,
                    );
                }
            },
            EvaluatedNode3dKind::Model {
                asset_id,
                animation_index,
                animation_time_sec,
                loop_animation,
                material_override,
            } => {
                if let Some(model) = assets.models_3d.get(asset_id) {
                    let tex_base = model_tex_bases.get(asset_id).copied().unwrap_or(0);
                    let anim_opt = if !model.animations.is_empty() {
                        let ai = animation_index.unwrap_or(0);
                        model.animations.get(ai)
                    } else {
                        None
                    };
                    let mut overrides: HashMap<usize, (Option<Vec3>, Option<Quat>, Option<Vec3>)> =
                        HashMap::new();
                    if let Some(anim) = anim_opt {
                        let t = if *loop_animation && anim.duration_sec > 1e-4 {
                            (*animation_time_sec as f32).rem_euclid(anim.duration_sec)
                        } else {
                            (*animation_time_sec as f32).clamp(0.0, anim.duration_sec.max(0.0))
                        };
                        for ch in &anim.channels {
                            let entry = overrides.entry(ch.node_index).or_insert((None, None, None));
                            match ch.path {
                                AnimTargetPath::Translation => entry.0 = sample_anim_vec3(ch, t),
                                AnimTargetPath::Rotation => entry.1 = sample_anim_quat(ch, t),
                                AnimTargetPath::Scale => entry.2 = sample_anim_vec3(ch, t),
                            }
                        }
                    }

                    #[allow(clippy::too_many_arguments)]
                    fn visit_gltf_node(
                        model: &LoadedModel3d,
                        node_idx: usize,
                        parent_m: &Mat4,
                        vp_mat: &Mat4,
                        px_w: f32,
                        px_h: f32,
                        tex_base: usize,
                        overrides: &HashMap<usize, (Option<Vec3>, Option<Quat>, Option<Vec3>)>,
                        fallback_mat: &EvaluatedMaterial3d,
                        material_override: Option<&EvaluatedMaterial3d>,
                        image_tex_indices: &HashMap<EvaluatedTexture3d, usize>,
                        materials: &mut Vec<ShadeMaterial>,
                        tris: &mut Vec<ScreenTri>,
                        world_bounds: &mut (Vec3, Vec3, bool),
                    ) {
                        let Some(mn) = model.nodes.get(node_idx) else { return };
                        let local_m = match &mn.transform {
                            ModelNodeTransform::Matrix(raw) if !overrides.contains_key(&node_idx) => {
                                Mat4::from_cols_array(raw)
                            }
                            other => {
                                let (dt, dr, ds) = match other {
                                    ModelNodeTransform::Trs { translation, rotation, scale } => (
                                        Vec3::new(translation[0], translation[1], translation[2]),
                                        Quat { x: rotation[0], y: rotation[1], z: rotation[2], w: rotation[3] },
                                        Vec3::new(scale[0], scale[1], scale[2]),
                                    ),
                                    ModelNodeTransform::Matrix(_) => {
                                        (Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, 1.0, 1.0))
                                    }
                                };
                                let ov = overrides.get(&node_idx);
                                let tr = ov.and_then(|o| o.0).unwrap_or(dt);
                                let ro = ov.and_then(|o| o.1).unwrap_or(dr);
                                let sc = ov.and_then(|o| o.2).unwrap_or(ds);
                                Mat4::translate(tr).mul(&ro.to_mat4()).mul(&Mat4::scale(sc))
                            }
                        };
                        let world_m = parent_m.mul(&local_m);
                        if let Some(mi) = mn.mesh {
                            if let Some(mesh) = model.meshes.get(mi) {
                                collect_render_mesh(
                                    &mesh.primitives,
                                    &world_m,
                                    vp_mat,
                                    fallback_mat,
                                    None,
                                    material_override,
                                    &model.materials,
                                    tex_base,
                                    image_tex_indices,
                                    px_w,
                                    px_h,
                                    materials,
                                    tris,
                                    world_bounds,
                                );
                            }
                        }
                        for &ch in &mn.children {
                            visit_gltf_node(
                                model,
                                ch,
                                &world_m,
                                vp_mat,
                                px_w,
                                px_h,
                                tex_base,
                                overrides,
                                fallback_mat,
                                material_override,
                                image_tex_indices,
                                materials,
                                tris,
                                world_bounds,
                            );
                        }
                    }

                    for &ri in &model.root_nodes {
                        visit_gltf_node(
                            model,
                            ri,
                            &world_mat,
                            vp_mat,
                            px_w,
                            px_h,
                            tex_base,
                            &overrides,
                            &fallback_mat,
                            material_override.as_ref(),
                            image_tex_indices,
                            materials,
                            tris,
                            world_bounds,
                        );
                    }
                }
            }
        }
        walk_nodes_collect(
            &node.children,
            &world_mat,
            vp_mat,
            px_w,
            px_h,
            assets,
            cache,
            model_tex_bases,
            image_tex_indices,
            materials,
            tris,
            world_bounds,
        );
    }
}

fn register_eval_tex<'a>(
    tex: &EvaluatedTexture3d,
    assets: &'a AssetPool,
    video_frames: &'a HashMap<VideoFrameKey, DecodedVideoFrame>,
    tex_sources: &mut Vec<TexSource<'a>>,
    tex_indices: &mut HashMap<EvaluatedTexture3d, usize>,
) {
    if tex_indices.contains_key(tex) {
        return;
    }
    match tex {
        EvaluatedTexture3d::Image(aid) => {
            if let Some(StoredImageAsset::Raster(shared)) = assets.images.get(aid) {
                let idx = tex_sources.len();
                tex_sources.push(TexSource {
                    pixels: &shared.pixels,
                    width: shared.width,
                    height: shared.height,
                });
                tex_indices.insert(tex.clone(), idx);
            }
        }
        EvaluatedTexture3d::Video { key, .. } => {
            if let Some(vf) = video_frames.get(key) {
                let idx = tex_sources.len();
                tex_sources.push(TexSource {
                    pixels: &vf.rgba,
                    width: vf.width,
                    height: vf.height,
                });
                tex_indices.insert(tex.clone(), idx);
            }
        }
    }
}

fn collect_node_textures<'a>(
    nodes: &[EvaluatedNode3d],
    assets: &'a AssetPool,
    video_frames: &'a HashMap<VideoFrameKey, DecodedVideoFrame>,
    tex_sources: &mut Vec<TexSource<'a>>,
    tex_indices: &mut HashMap<EvaluatedTexture3d, usize>,
    model_bases: &mut HashMap<String, usize>,
) {
    for n in nodes {
        match &n.kind {
            EvaluatedNode3dKind::Mesh { material, front_material, .. } => {
                if let Some(t) = &material.texture {
                    register_eval_tex(t, assets, video_frames, tex_sources, tex_indices);
                }
                if let Some(fm) = front_material {
                    if let Some(t) = &fm.texture {
                        register_eval_tex(t, assets, video_frames, tex_sources, tex_indices);
                    }
                }
            }
            EvaluatedNode3dKind::Model { asset_id, material_override, .. } => {
                if let Some(mo) = material_override {
                    if let Some(t) = &mo.texture {
                        register_eval_tex(t, assets, video_frames, tex_sources, tex_indices);
                    }
                }
                if !model_bases.contains_key(asset_id) {
                    if let Some(model) = assets.models_3d.get(asset_id) {
                        let base = tex_sources.len();
                        for img in &model.textures {
                            tex_sources.push(TexSource {
                                pixels: &img.pixels,
                                width: img.width,
                                height: img.height,
                            });
                        }
                        model_bases.insert(asset_id.clone(), base);
                    }
                }
            }
            EvaluatedNode3dKind::Group => {}
        }
        collect_node_textures(&n.children, assets, video_frames, tex_sources, tex_indices, model_bases);
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_tile(
    tile_x: usize,
    tile_y: usize,
    px_w: usize,
    px_h: usize,
    tri_indices: &[usize],
    tris: &[ScreenTri],
    materials: &[ShadeMaterial],
    textures: &[TexSource<'_>],
    cam_pos: Vec3,
    lights: &[ShadeLight],
    ambient_rgb: Vec3,
    env_intensity: f32,
    msaa: u32,
    scratch: &mut TileScratch,
    band_rgba: &mut [u8],
) {
    let x0_t = tile_x * TILE_SIZE;
    let y0_t = tile_y * TILE_SIZE;
    let tw = (px_w - x0_t).min(TILE_SIZE);
    let th = (px_h - y0_t).min(TILE_SIZE);
    if tw == 0 || th == 0 {
        return;
    }

    let mut ux0 = tw;
    let mut uy0 = th;
    let mut ux1 = 0usize;
    let mut uy1 = 0usize;
    for &ti in tri_indices {
        let t = &tris[ti];
        let xs_i = t.min_px.max(x0_t as i32);
        let xe_i = t.max_px.min((x0_t + tw - 1) as i32);
        let ys_i = t.min_py.max(y0_t as i32);
        let ye_i = t.max_py.min((y0_t + th - 1) as i32);
        if xs_i <= xe_i && ys_i <= ye_i {
            ux0 = ux0.min((xs_i as usize) - x0_t);
            ux1 = ux1.max((xe_i as usize) - x0_t);
            uy0 = uy0.min((ys_i as usize) - y0_t);
            uy1 = uy1.max((ye_i as usize) - y0_t);
        }
    }
    if ux0 > ux1 || uy0 > uy1 {
        return;
    }

    let bw = ux1 - ux0 + 1;
    let bh = uy1 - uy0 + 1;
    let n_spp: usize = if msaa == 4 { 4 } else { 1 };
    const RGSS_OFFSETS: [(f32, f32); 4] = [
        (-0.125, -0.375),
        (0.375, -0.125),
        (-0.375, 0.125),
        (0.125, 0.375),
    ];

    let used_samples = bw * bh * n_spp;
    scratch.depth[..used_samples].fill(1.0);
    scratch.color[..used_samples].fill([0u8; 4]);
    let depth_buf = &mut scratch.depth[..used_samples];
    let color_buf = &mut scratch.color[..used_samples];

    for &ti in tri_indices {
        let t = &tris[ti];
        let mat = &materials[t.mat_idx];
        let solid_untextured = mat.contact_shadow.is_none() && mat.tex_index.is_none() && t.unit_vcol;
        let xs_i = t.min_px.max(x0_t as i32);
        let xe_i = t.max_px.min((x0_t + tw - 1) as i32);
        let ys_i = t.min_py.max(y0_t as i32);
        let ye_i = t.max_py.min((y0_t + th - 1) as i32);
        if xs_i > xe_i || ys_i > ye_i {
            continue;
        }
        let x_start = (xs_i as usize) - x0_t;
        let x_end = (xe_i as usize) - x0_t;
        let y_start = (ys_i as usize) - y0_t;
        let y_end = (ye_i as usize) - y0_t;

        // Edge slopes for fast incremental inside test (positive inside for CCW right-handed tris in pixel space)
        let e0_dx = t.y2 - t.y1;
        let e0_dy = t.x1 - t.x2;
        let e1_dx = t.y0 - t.y2;
        let e1_dy = t.x2 - t.x0;
        let e2_dx = t.y1 - t.y0;
        let e2_dy = t.x0 - t.x1;

        let m0 = 0.375 * (e0_dx.abs() + e0_dy.abs()) + 1e-4;
        let m1 = 0.375 * (e1_dx.abs() + e1_dy.abs()) + 1e-4;
        let m2 = 0.375 * (e2_dx.abs() + e2_dy.abs()) + 1e-4;
        let dz_dx = (e0_dx * t.z0 + e1_dx * t.z1 + e2_dx * t.z2) * t.inv_area;
        let dz_dy = (e0_dy * t.z0 + e1_dy * t.z1 + e2_dy * t.z2) * t.inv_area;
        let dz_s = [
            dz_dx * RGSS_OFFSETS[0].0 + dz_dy * RGSS_OFFSETS[0].1,
            dz_dx * RGSS_OFFSETS[1].0 + dz_dy * RGSS_OFFSETS[1].1,
            dz_dx * RGSS_OFFSETS[2].0 + dz_dy * RGSS_OFFSETS[2].1,
            dz_dx * RGSS_OFFSETS[3].0 + dz_dy * RGSS_OFFSETS[3].1,
        ];

        let px_start = (x0_t + x_start) as f32 + 0.5;
        let mut e0_row = (px_start - t.x1) * e0_dx + ((y0_t + y_start) as f32 + 0.5 - t.y1) * e0_dy;
        let mut e1_row = (px_start - t.x2) * e1_dx + ((y0_t + y_start) as f32 + 0.5 - t.y2) * e1_dy;
        let mut e2_row = (px_start - t.x0) * e2_dx + ((y0_t + y_start) as f32 + 0.5 - t.y0) * e2_dy;

        for ly in y_start..=y_end {
            let py = (y0_t + ly) as f32 + 0.5;
            let row_base = (ly - uy0) * bw;
            let mut e0 = e0_row;
            let mut e1 = e1_row;
            let mut e2 = e2_row;
            e0_row += e0_dy;
            e1_row += e1_dy;
            e2_row += e2_dy;

            for lx in x_start..=x_end {
                let e0c = e0;
                let e1c = e1;
                let e2c = e2;
                e0 += e0_dx;
                e1 += e1_dx;
                e2 += e2_dx;

                let pix_slot = (row_base + (lx - ux0)) * n_spp;
                let mut cov_mask = 0u8;
                let mut z_vals = [1.0f32; 4];
                let (b0, b1, b2) = if n_spp == 1 {
                    if e0c < -1e-4 || e1c < -1e-4 || e2c < -1e-4 {
                        continue;
                    }
                    let b0 = (e0c * t.inv_area).max(0.0);
                    let b1 = (e1c * t.inv_area).max(0.0);
                    let b2 = (e2c * t.inv_area).max(0.0);
                    let z = b0 * t.z0 + b1 * t.z1 + b2 * t.z2;
                    if z >= depth_buf[pix_slot] {
                        continue;
                    }
                    cov_mask = 1;
                    z_vals[0] = z;
                    (b0, b1, b2)
                } else {
                    if e0c < -m0 || e1c < -m1 || e2c < -m2 {
                        continue;
                    }
                    if e0c >= m0 && e1c >= m1 && e2c >= m2 {
                        let b0 = e0c * t.inv_area;
                        let b1 = e1c * t.inv_area;
                        let b2 = e2c * t.inv_area;
                        let z_c = b0 * t.z0 + b1 * t.z1 + b2 * t.z2;
                        for s in 0..4 {
                            let zs = z_c + dz_s[s];
                            if zs < depth_buf[pix_slot + s] {
                                cov_mask |= 1 << s;
                                z_vals[s] = zs;
                            }
                        }
                        if cov_mask == 0 {
                            continue;
                        }
                        (b0, b1, b2)
                    } else {
                        let px = (x0_t + lx) as f32 + 0.5;
                        for s in 0..4 {
                            let se0 = e0c + RGSS_OFFSETS[s].0 * e0_dx + RGSS_OFFSETS[s].1 * e0_dy;
                            let se1 = e1c + RGSS_OFFSETS[s].0 * e1_dx + RGSS_OFFSETS[s].1 * e1_dy;
                            let se2 = e2c + RGSS_OFFSETS[s].0 * e2_dx + RGSS_OFFSETS[s].1 * e2_dy;
                            if se0 >= -1e-4 && se1 >= -1e-4 && se2 >= -1e-4 {
                                let sb0 = (se0 * t.inv_area).clamp(0.0, 1.0);
                                let sb1 = (se1 * t.inv_area).clamp(0.0, 1.0);
                                let sb2 = (se2 * t.inv_area).clamp(0.0, 1.0);
                                let zs = sb0 * t.z0 + sb1 * t.z1 + sb2 * t.z2;
                                if zs < depth_buf[pix_slot + s] {
                                    cov_mask |= 1 << s;
                                    z_vals[s] = zs;
                                }
                            }
                        }
                        if cov_mask == 0 {
                            continue;
                        }
                        let (s_px, s_py) = if cov_mask == 0b1111 {
                            (px, py)
                        } else {
                            let mut ax = 0.0f32;
                            let mut ay = 0.0f32;
                            let mut cnt = 0.0f32;
                            for (s, &(ox, oy)) in RGSS_OFFSETS.iter().enumerate() {
                                if (cov_mask & (1 << s)) != 0 {
                                    ax += px + ox;
                                    ay += py + oy;
                                    cnt += 1.0;
                                }
                            }
                            (ax / cnt, ay / cnt)
                        };
                        let se0 = ((s_px - t.x1) * e0_dx + (s_py - t.y1) * e0_dy) * t.inv_area;
                        let se1 = ((s_px - t.x2) * e1_dx + (s_py - t.y2) * e1_dy) * t.inv_area;
                        let se2 = ((s_px - t.x0) * e2_dx + (s_py - t.y0) * e2_dy) * t.inv_area;
                        (se0.max(0.0), se1.max(0.0), se2.max(0.0))
                    }
                };

                let pw0 = b0 * t.inv_w0;
                let pw1 = b1 * t.inv_w1;
                let pw2 = b2 * t.inv_w2;
                let pw_sum = (pw0 + pw1 + pw2).max(1e-8);
                let inv_pw = 1.0 / pw_sum;
                let a0 = pw0 * inv_pw;
                let a1 = pw1 * inv_pw;
                let a2 = pw2 * inv_pw;

                let (r8, g8, b8, au8) = if solid_untextured {
                    let albedo = [mat.base_color[0], mat.base_color[1], mat.base_color[2]];
                    let au8 = (mat.base_color[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    if au8 == 0 {
                        continue;
                    }
                    let srgb_linear_tone = if mat.unlit {
                        albedo
                    } else {
                        let world_p = Vec3::new(
                            t.w0.x * a0 + t.w1.x * a1 + t.w2.x * a2,
                            t.w0.y * a0 + t.w1.y * a1 + t.w2.y * a2,
                            t.w0.z * a0 + t.w1.z * a1 + t.w2.z * a2,
                        );
                        let normal = if t.flat_normal {
                            t.n0
                        } else {
                            fast_normalize(Vec3::new(
                                t.n0.x * a0 + t.n1.x * a1 + t.n2.x * a2,
                                t.n0.y * a0 + t.n1.y * a1 + t.n2.y * a2,
                                t.n0.z * a0 + t.n1.z * a1 + t.n2.z * a2,
                            ))
                        };
                        shade_pbr(
                            world_p,
                            normal,
                            cam_pos,
                            albedo,
                            mat,
                            lights,
                            ambient_rgb,
                            env_intensity,
                        )
                    };
                    let r8 = (((linear_to_srgb_u8(srgb_linear_tone[0]) as u16) * (au8 as u16) + 127) / 255) as u8;
                    let g8 = (((linear_to_srgb_u8(srgb_linear_tone[1]) as u16) * (au8 as u16) + 127) / 255) as u8;
                    let b8 = (((linear_to_srgb_u8(srgb_linear_tone[2]) as u16) * (au8 as u16) + 127) / 255) as u8;
                    (r8, g8, b8, au8)
                } else {
                    let u = t.uv0[0] * a0 + t.uv1[0] * a1 + t.uv2[0] * a2;
                    let v = t.uv0[1] * a0 + t.uv1[1] * a1 + t.uv2[1] * a2;
                    if let Some((cs_rgb, cs_op, blur_k)) = mat.contact_shadow {
                        let dx = u * 2.0 - 1.0;
                        let dy = v * 2.0 - 1.0;
                        let r2 = dx * dx + dy * dy;
                        if r2 >= 1.0 {
                            continue;
                        }
                        let omr = 1.0 - r2;
                        let a_f = cs_op * omr * omr * (1.0 - blur_k * r2);
                        if a_f < (1.0 / 255.0) {
                            continue;
                        }
                        let au = (a_f * 255.0 + 0.5).min(255.0) as u8;
                        let r = (((cs_rgb[0] as u16) * (au as u16) + 127) / 255) as u8;
                        let g = (((cs_rgb[1] as u16) * (au as u16) + 127) / 255) as u8;
                        let b = (((cs_rgb[2] as u16) * (au as u16) + 127) / 255) as u8;
                        (r, g, b, au)
                    } else {
                        let vcol = if t.unit_vcol {
                            [1.0, 1.0, 1.0, 1.0]
                        } else {
                            [
                                t.c0[0] * a0 + t.c1[0] * a1 + t.c2[0] * a2,
                                t.c0[1] * a0 + t.c1[1] * a1 + t.c2[1] * a2,
                                t.c0[2] * a0 + t.c1[2] * a1 + t.c2[2] * a2,
                                t.c0[3] * a0 + t.c1[3] * a1 + t.c2[3] * a2,
                            ]
                        };

                        let texel = mat
                            .tex_index
                            .and_then(|idx| textures.get(idx))
                            .map(|tx| sample_texture_bilinear(tx, u, v, mat.uv_scale))
                            .unwrap_or([1.0, 1.0, 1.0, 1.0]);

                        let alpha = (mat.base_color[3] * vcol[3] * texel[3]).clamp(0.0, 1.0);
                        if alpha <= 1e-4 {
                            continue;
                        }
                        let albedo = [
                            mat.base_color[0] * vcol[0] * texel[0],
                            mat.base_color[1] * vcol[1] * texel[1],
                            mat.base_color[2] * vcol[2] * texel[2],
                        ];
                        let srgb_linear_tone = if mat.unlit {
                            albedo
                        } else {
                            let world_p = Vec3::new(
                                t.w0.x * a0 + t.w1.x * a1 + t.w2.x * a2,
                                t.w0.y * a0 + t.w1.y * a1 + t.w2.y * a2,
                                t.w0.z * a0 + t.w1.z * a1 + t.w2.z * a2,
                            );
                            let normal = if t.flat_normal {
                                t.n0
                            } else {
                                fast_normalize(Vec3::new(
                                    t.n0.x * a0 + t.n1.x * a1 + t.n2.x * a2,
                                    t.n0.y * a0 + t.n1.y * a1 + t.n2.y * a2,
                                    t.n0.z * a0 + t.n1.z * a1 + t.n2.z * a2,
                                ))
                            };
                            shade_pbr(
                                world_p,
                                normal,
                                cam_pos,
                                albedo,
                                mat,
                                lights,
                                ambient_rgb,
                                env_intensity,
                            )
                        };
                        // Convert shaded linear 0..1 -> LUT sRGB u8 premultiplied
                        let au8 = (alpha * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        let r8 = (((linear_to_srgb_u8(srgb_linear_tone[0]) as u16) * (au8 as u16) + 127) / 255) as u8;
                        let g8 = (((linear_to_srgb_u8(srgb_linear_tone[1]) as u16) * (au8 as u16) + 127) / 255) as u8;
                        let b8 = (((linear_to_srgb_u8(srgb_linear_tone[2]) as u16) * (au8 as u16) + 127) / 255) as u8;
                        (r8, g8, b8, au8)
                    }
                };

                for s in 0..n_spp {
                    if (cov_mask & (1 << s)) == 0 {
                        continue;
                    }
                    let slot = pix_slot + s;
                    if !t.is_transparent {
                        depth_buf[slot] = z_vals[s];
                        color_buf[slot] = [r8, g8, b8, au8];
                    } else {
                        let inv_a = 255u16 - (au8 as u16);
                        let dst = &mut color_buf[slot];
                        dst[0] = (r8 as u16 + ((dst[0] as u16 * inv_a + 127) / 255)).min(255) as u8;
                        dst[1] = (g8 as u16 + ((dst[1] as u16 * inv_a + 127) / 255)).min(255) as u8;
                        dst[2] = (b8 as u16 + ((dst[2] as u16 * inv_a + 127) / 255)).min(255) as u8;
                        dst[3] = (au8 as u16 + ((dst[3] as u16 * inv_a + 127) / 255)).min(255) as u8;
                    }
                }
            }
        }
    }

    // Resolve MSAA samples directly into the active row band's union bounding sub-rect
    for ly in uy0..=uy1 {
        let row_off = (ly * px_w + x0_t) * 4;
        let buf_row = (ly - uy0) * bw;
        if n_spp == 1 {
            for lx in ux0..=ux1 {
                let sc = color_buf[buf_row + (lx - ux0)];
                let oi = row_off + lx * 4;
                band_rgba[oi..oi + 4].copy_from_slice(&sc);
            }
        } else {
            for lx in ux0..=ux1 {
                let slot = (buf_row + (lx - ux0)) * 4;
                let s0 = color_buf[slot];
                let s1 = color_buf[slot + 1];
                let s2 = color_buf[slot + 2];
                let s3 = color_buf[slot + 3];
                let oi = row_off + lx * 4;
                band_rgba[oi] = ((s0[0] as u16 + s1[0] as u16 + s2[0] as u16 + s3[0] as u16 + 2) >> 2) as u8;
                band_rgba[oi + 1] = ((s0[1] as u16 + s1[1] as u16 + s2[1] as u16 + s3[1] as u16 + 2) >> 2) as u8;
                band_rgba[oi + 2] = ((s0[2] as u16 + s1[2] as u16 + s2[2] as u16 + s3[2] as u16 + 2) >> 2) as u8;
                band_rgba[oi + 3] = ((s0[3] as u16 + s1[3] as u16 + s2[3] as u16 + s3[3] as u16 + 2) >> 2) as u8;
            }
        }
    }
}

/// Renders an evaluated `LayerKind::Scene3d` into a Skia `Image` and composites it onto `canvas`.
#[allow(clippy::too_many_arguments)]
pub fn draw_scene_3d(
    canvas: &Canvas,
    s3d: &EvaluatedScene3d,
    scale: f32,
    layer_id: &str,
    assets: &AssetPool,
    cache: &mut Scene3dThreadCache,
    video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    mut gpu_ctx: Option<&mut DirectContext>,
) {
    if s3d.width <= 0.0 || s3d.height <= 0.0 {
        return;
    }
    let px_w = ((s3d.width * scale).round().max(1.0) as u32).min(8192);
    let px_h = ((s3d.height * scale).round().max(1.0) as u32).min(8192);

    let key = (layer_id.to_string(), px_w, px_h);
    let frame_hash = hash_scene3d(s3d, px_w, px_h);

    let sampling = SamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::None);

    if let Some(entry) = cache.renders.get_mut(&key) {
        if entry.hash == frame_hash {
            entry.hits = entry.hits.saturating_add(1);
            if let Some(img) = &mut entry.image {
                if entry.hits == 2 {
                    if let Some(ctx) = gpu_ctx.as_deref_mut() {
                        if let Some(tex) = skia_safe::gpu::ganesh::images::texture_from_image(
                            ctx,
                            img,
                            skia_safe::gpu::Mipmapped::No,
                            skia_safe::gpu::Budgeted::Yes,
                        ) {
                            *img = tex;
                        }
                    }
                }
                canvas.draw_image_rect_with_sampling_options(img, None, entry.dst_rect, sampling, &Paint::default());
            }
            return;
        }
    }

    let cam_pos = Vec3::from_p3(s3d.camera.position);
    let cam_target = Vec3::from_p3(s3d.camera.target);
    let cam_up = Vec3::from_p3(s3d.camera.up);
    let view = Mat4::look_at_rh(cam_pos, cam_target, cam_up);
    let proj = Mat4::perspective_rh_zo(
        s3d.camera.fov_deg,
        (s3d.width / s3d.height.max(1e-4)).max(1e-4),
        s3d.camera.near,
        s3d.camera.far,
    );
    let vp_mat = proj.mul(&view);

    let mut tex_sources: Vec<TexSource<'_>> = Vec::new();
    let mut image_tex_indices: HashMap<EvaluatedTexture3d, usize> = HashMap::new();
    let mut model_tex_bases: HashMap<String, usize> = HashMap::new();
    collect_node_textures(
        &s3d.nodes,
        assets,
        video_frames,
        &mut tex_sources,
        &mut image_tex_indices,
        &mut model_tex_bases,
    );

    let mut materials: Vec<ShadeMaterial> = Vec::new();
    let mut tris: Vec<ScreenTri> = Vec::new();
    let mut world_bounds = (
        Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        false,
    );
    walk_nodes_collect(
        &s3d.nodes,
        &Mat4::IDENTITY,
        &vp_mat,
        px_w as f32,
        px_h as f32,
        assets,
        cache,
        &model_tex_bases,
        &image_tex_indices,
        &mut materials,
        &mut tris,
        &mut world_bounds,
    );

    // Optional analytic soft ground contact shadow plane at `y = cs.y` (zero texture overhead)
    let mut shadow_tris: Vec<ScreenTri> = Vec::new();
    if let (Some(cs), true) = (&s3d.contact_shadow, world_bounds.2) {
        let (bmin, bmax, _) = world_bounds;
        if bmin.y <= cs.y + cs.max_height {
            let height_above = (bmin.y - cs.y).max(0.0);
            let h_factor = (1.0 - height_above / cs.max_height.max(0.1)).clamp(0.0, 1.0);
            let eff_op = (cs.opacity * h_factor).clamp(0.0, 1.0);
            if eff_op > 1e-3 {
                let cx = (bmin.x + bmax.x) * 0.5;
                let cz = (bmin.z + bmax.z) * 0.5;
                let half_x = ((bmax.x - bmin.x) * 0.52 + cs.blur * 0.22)
                    .min(cs.scale * 0.5)
                    .max(0.35);
                let half_z = ((bmax.z - bmin.z) * 0.52 + cs.blur * 0.22)
                    .min(cs.scale * 0.5)
                    .max(0.35);
                let shadow_prim = ModelPrimitive {
                    vertices: vec![
                        ModelVertex { pos: [cx - half_x, cs.y, cz - half_z], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], color: [1.0; 4] },
                        ModelVertex { pos: [cx + half_x, cs.y, cz - half_z], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0], color: [1.0; 4] },
                        ModelVertex { pos: [cx + half_x, cs.y, cz + half_z], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0], color: [1.0; 4] },
                        ModelVertex { pos: [cx - half_x, cs.y, cz + half_z], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0], color: [1.0; 4] },
                    ],
                    indices: vec![0, 3, 2, 0, 2, 1],
                    material_index: Some(0),
                    is_front_face: false,
                };
                let smats = [ModelMaterial {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    metallic: 0.0,
                    roughness: 1.0,
                    emissive: [1.0, 1.0, 1.0],
                    double_sided: true,
                    texture_index: None,
                }];
                let fallback_s = EvaluatedMaterial3d {
                    base_color: ColorRgba::WHITE,
                    metallic: 0.0,
                    roughness: 1.0,
                    emissive: ColorRgba::WHITE,
                    emissive_intensity: 0.0,
                    opacity: 1.0,
                    double_sided: true,
                    texture: None,
                    uv_scale: [1.0, 1.0],
                };
                let mut dummy_bounds = (Vec3::ZERO, Vec3::ZERO, false);
                collect_render_mesh(
                    &[shadow_prim],
                    &Mat4::IDENTITY,
                    &vp_mat,
                    &fallback_s,
                    None,
                    None,
                    &smats,
                    0,
                    &image_tex_indices,
                    px_w as f32,
                    px_h as f32,
                    &mut materials,
                    &mut shadow_tris,
                    &mut dummy_bounds,
                );
                let cs_op = (eff_op * (cs.color.a as f32 / 255.0)).clamp(0.0, 1.0);
                let cs_blur = 0.15 * cs.blur.clamp(0.0, 2.5);
                for st in &mut shadow_tris {
                    st.is_transparent = true;
                    materials[st.mat_idx].unlit = true;
                    materials[st.mat_idx].contact_shadow = Some((
                        [cs.color.r, cs.color.g, cs.color.b],
                        cs_op,
                        cs_blur,
                    ));
                }
            }
        }
    }

    // Order triangles cleanly: opaque geometry (front-to-back for early-Z), then contact shadows (depth tested, no depth write),
    // then transparent meshes back-to-front.
    let mut ordered_tris = Vec::with_capacity(shadow_tris.len() + tris.len());
    ordered_tris.extend(tris);
    ordered_tris.extend(shadow_tris);

    let mut g_min_x = i32::MAX;
    let mut g_min_y = i32::MAX;
    let mut g_max_x = i32::MIN;
    let mut g_max_y = i32::MIN;
    for t in &ordered_tris {
        g_min_x = g_min_x.min(t.min_px);
        g_min_y = g_min_y.min(t.min_py);
        g_max_x = g_max_x.max(t.max_px);
        g_max_y = g_max_y.max(t.max_py);
    }
    if g_max_x < g_min_x || g_max_y < g_min_y {
        cache.renders.put(
            key,
            CachedRender3dEntry {
                hash: frame_hash,
                hits: 1,
                dst_rect: Rect::default(),
                image: None,
            },
        );
        return;
    }

    let crop_x0 = ((g_min_x.max(0) as usize) / TILE_SIZE) * TILE_SIZE;
    let crop_y0 = ((g_min_y.max(0) as usize) / TILE_SIZE) * TILE_SIZE;
    let crop_w = ((g_max_x as usize + 1).min(px_w as usize).saturating_sub(crop_x0)).max(1);
    let crop_h = ((g_max_y as usize + 1).min(px_h as usize).saturating_sub(crop_y0)).max(1);
    if crop_x0 > 0 || crop_y0 > 0 {
        let ox_f = crop_x0 as f32;
        let oy_f = crop_y0 as f32;
        let ox_i = crop_x0 as i32;
        let oy_i = crop_y0 as i32;
        let cw_i = crop_w as i32 - 1;
        let ch_i = crop_h as i32 - 1;
        for t in &mut ordered_tris {
            t.x0 -= ox_f;
            t.x1 -= ox_f;
            t.x2 -= ox_f;
            t.y0 -= oy_f;
            t.y1 -= oy_f;
            t.y2 -= oy_f;
            t.min_px = (t.min_px - ox_i).clamp(0, cw_i);
            t.max_px = (t.max_px - ox_i).clamp(0, cw_i);
            t.min_py = (t.min_py - oy_i).clamp(0, ch_i);
            t.max_py = (t.max_py - oy_i).clamp(0, ch_i);
        }
    }

    let tiles_x = (crop_w + TILE_SIZE - 1) / TILE_SIZE;
    let tiles_y = (crop_h + TILE_SIZE - 1) / TILE_SIZE;
    let num_tiles = tiles_x * tiles_y;
    let (tile_bins, tile_scratch, renders) = (
        &mut cache.tile_bins,
        &mut cache.scratch,
        &mut cache.renders,
    );
    if tile_bins.len() < num_tiles {
        tile_bins.resize_with(num_tiles, Vec::new);
    }
    let tile_bins = &mut tile_bins[..num_tiles];
    for b in tile_bins.iter_mut() {
        b.clear();
    }
    for (ti, tri) in ordered_tris.iter().enumerate() {
        let tx0 = (tri.min_px as usize) / TILE_SIZE;
        let tx1 = (tri.max_px as usize) / TILE_SIZE;
        let ty0 = (tri.min_py as usize) / TILE_SIZE;
        let ty1 = (tri.max_py as usize) / TILE_SIZE;
        for ty in ty0..=ty1.min(tiles_y - 1) {
            for tx in tx0..=tx1.min(tiles_x - 1) {
                tile_bins[ty * tiles_x + tx].push(ti);
            }
        }
    }
    for bin in tile_bins.iter_mut() {
        if bin.len() > 1 {
            bin.sort_by(|&a, &b| {
                let ta = &ordered_tris[a];
                let tb = &ordered_tris[b];
                let ka = if !ta.is_transparent {
                    0u8
                } else if materials[ta.mat_idx].unlit {
                    1u8
                } else {
                    2u8
                };
                let kb = if !tb.is_transparent {
                    0u8
                } else if materials[tb.mat_idx].unlit {
                    1u8
                } else {
                    2u8
                };
                ka.cmp(&kb).then_with(|| {
                    let za = ta.z0 + ta.z1 + ta.z2;
                    let zb = tb.z0 + tb.z1 + tb.z2;
                    if ka == 0 {
                        za.total_cmp(&zb)
                    } else if ka == 2 {
                        zb.total_cmp(&za)
                    } else {
                        a.cmp(&b)
                    }
                })
            });
        }
    }

    let lights: Vec<ShadeLight> = s3d
        .lights
        .iter()
        .map(|l| match l {
            EvaluatedLight3d::Directional { direction, color, intensity } => {
                let c = srgb_color_linear(*color);
                ShadeLight::Directional {
                    dir_to_light: Vec3::from_p3(*direction).normalize(),
                    color_intensity: Vec3::new(c[0] * intensity, c[1] * intensity, c[2] * intensity),
                }
            }
            EvaluatedLight3d::Point { position, color, intensity, range } => {
                let c = srgb_color_linear(*color);
                ShadeLight::Point {
                    pos: Vec3::from_p3(*position),
                    color_intensity: Vec3::new(c[0] * intensity, c[1] * intensity, c[2] * intensity),
                    range: *range,
                }
            }
        })
        .collect();
    let amb_lin = srgb_color_linear(s3d.ambient_color);
    let ambient_rgb = Vec3::new(
        amb_lin[0] * s3d.ambient_intensity,
        amb_lin[1] * s3d.ambient_intensity,
        amb_lin[2] * s3d.ambient_intensity,
    );

    let is_gpu = gpu_ctx.is_some();
    let (_caller_guard, prev_callers) = ActiveCallerGuard::enter();
    let pw = crop_w;
    let ph = crop_h;
    let mut out_rgba = vec![0u8; pw * ph * 4];
    let band_stride = pw * TILE_SIZE * 4;
    let use_rayon = (is_gpu || prev_callers == 0)
        && prev_callers < rayon::current_num_threads().max(1)
        && rayon::current_thread_index().is_none()
        && tiles_y >= 2;

    if use_rayon {
        let bins_ro: &[Vec<usize>] = tile_bins;
        out_rgba
            .par_chunks_mut(band_stride)
            .enumerate()
            .for_each(|(ty, band_rgba)| {
                TLS_TILE_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    for tx in 0..tiles_x {
                        let bin = &bins_ro[ty * tiles_x + tx];
                        if !bin.is_empty() {
                            rasterize_tile(
                                tx,
                                ty,
                                pw,
                                ph,
                                bin,
                                &ordered_tris,
                                &materials,
                                &tex_sources,
                                cam_pos,
                                &lights,
                                ambient_rgb,
                                s3d.environment_intensity,
                                s3d.msaa,
                                &mut scratch,
                                band_rgba,
                            );
                        }
                    }
                });
            });
    } else {
        for (ty, band_rgba) in out_rgba.chunks_mut(band_stride).enumerate() {
            for tx in 0..tiles_x {
                let bin = &tile_bins[ty * tiles_x + tx];
                if !bin.is_empty() {
                    rasterize_tile(
                        tx,
                        ty,
                        pw,
                        ph,
                        bin,
                        &ordered_tris,
                        &materials,
                        &tex_sources,
                        cam_pos,
                        &lights,
                        ambient_rgb,
                        s3d.environment_intensity,
                        s3d.msaa,
                        tile_scratch,
                        band_rgba,
                    );
                }
            }
        }
    }

    let cropped_dst = Rect::from_xywh(
        (crop_x0 as f32) * (s3d.width / (px_w as f32)),
        (crop_y0 as f32) * (s3d.height / (px_h as f32)),
        (crop_w as f32) * (s3d.width / (px_w as f32)),
        (crop_h as f32) * (s3d.height / (px_h as f32)),
    );
    let shared = Arc::new(SharedRgbaImage {
        width: crop_w as u32,
        height: crop_h as u32,
        pixels: out_rgba,
    });
    if let Some(sk_img) = shared.to_skia_image() {
        canvas.draw_image_rect_with_sampling_options(&sk_img, None, cropped_dst, sampling, &Paint::default());
        renders.put(
            key,
            CachedRender3dEntry {
                hash: frame_hash,
                hits: 1,
                dst_rect: cropped_dst,
                image: Some(sk_img),
            },
        );
    }
}
