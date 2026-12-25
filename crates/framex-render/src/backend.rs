//! Dual-track RenderSession: CPU raster (zero-copy peek_pixels) + GPU offscreen (macOS Metal / Linux & Windows Vulkan) with graceful fallback.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use framex_ir::{BackendPreference, EvaluatedFrame, VideoFrameKey};
use skia_safe::gpu::{SubmitInfo, SyncCpu};
use skia_safe::image::{AsyncReadResult, RescaleGamma, RescaleMode};
use skia_safe::{
    surfaces, AlphaType, BlendMode as SkBlendMode, Color, ColorType, IRect, ISize, ImageInfo,
    Paint, Surface, YUVColorSpace,
};

use crate::assets::{AssetPool, DecodedVideoFrame, RenderError};
use crate::draw::{draw_evaluated_frame, ThreadDrawState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBackend {
    Cpu,
    Metal,
    Vulkan,
    Egl,
}

impl ActiveBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            ActiveBackend::Cpu => "cpu",
            ActiveBackend::Metal => "metal",
            ActiveBackend::Vulkan => "vulkan",
            ActiveBackend::Egl => "egl",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuProbeInfo {
    pub available: bool,
    pub backend: ActiveBackend,
    pub device_name: Option<String>,
    pub detail: String,
}

static GPU_PROBE_CACHE: OnceLock<GpuProbeInfo> = OnceLock::new();

/// Probes whether a headless GPU rendering backend is available on this host.
/// Cached once per process so multi-chunk renders and persistent sessions never recreate/destroy
/// Vulkan/EGL probe contexts repeatedly.
pub fn probe_gpu() -> GpuProbeInfo {
    GPU_PROBE_CACHE.get_or_init(probe_gpu_uncached).clone()
}

fn probe_gpu_uncached() -> GpuProbeInfo {
    #[cfg(target_os = "macos")]
    {
        match metal::Device::system_default() {
            Some(dev) => {
                let name = dev.name().to_string();
                GpuProbeInfo {
                    available: true,
                    backend: ActiveBackend::Metal,
                    device_name: Some(name.clone()),
                    detail: format!("macOS Metal device '{name}' available"),
                }
            }
            None => GpuProbeInfo {
                available: false,
                backend: ActiveBackend::Cpu,
                device_name: None,
                detail: "no Metal GPU device found".to_string(),
            },
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let vk = probe_vulkan_headless();
        if vk.available {
            return vk;
        }
        #[cfg(target_os = "linux")]
        if let Some((name, detail)) = crate::egl_headless::probe_egl_headless() {
            return GpuProbeInfo {
                available: true,
                backend: ActiveBackend::Egl,
                device_name: Some(name),
                detail,
            };
        }
        vk
    }
}

#[cfg(not(target_os = "macos"))]
fn select_best_vulkan_physical_device(
    instance: &ash::Instance,
    devs: &[ash::vk::PhysicalDevice],
) -> Option<(ash::vk::PhysicalDevice, usize, String)> {
    use ash::vk;
    let mut best: Option<(u8, vk::PhysicalDevice, usize, String)> = None;
    for &dev in devs {
        unsafe {
            let props = instance.get_physical_device_properties(dev);
            let score: u8 = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::OTHER => 1,
                // Reject software Vulkan rasterizers (e.g. llvmpipe) so framex stays on fast multi-core Skia CPU
                _ => continue,
            };
            let qfs = instance.get_physical_device_queue_family_properties(dev);
            let Some(qf_idx) = qfs
                .iter()
                .position(|qf| qf.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            else {
                continue;
            };
            let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            if best.as_ref().map(|b| score > b.0).unwrap_or(true) {
                best = Some((score, dev, qf_idx, name));
            }
        }
    }
    best.map(|(_, dev, qf_idx, name)| (dev, qf_idx, name))
}

#[cfg(not(target_os = "macos"))]
fn probe_vulkan_headless() -> GpuProbeInfo {
    use ash::vk;
    unsafe {
        let Ok(entry) = ash::Entry::load() else {
            return GpuProbeInfo {
                available: false,
                backend: ActiveBackend::Cpu,
                device_name: None,
                detail: "Vulkan loader library not present (headless CPU mode)".to_string(),
            };
        };
        let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let Ok(instance) = entry.create_instance(&create_info, None) else {
            return GpuProbeInfo {
                available: false,
                backend: ActiveBackend::Cpu,
                device_name: None,
                detail: "Vulkan instance creation failed (headless CPU mode)".to_string(),
            };
        };
        let res = match instance.enumerate_physical_devices() {
            Ok(devs) => match select_best_vulkan_physical_device(&instance, &devs) {
                Some((_, _, name)) => GpuProbeInfo {
                    available: true,
                    backend: ActiveBackend::Vulkan,
                    device_name: Some(name.clone()),
                    detail: format!("Vulkan hardware GPU '{name}' available"),
                },
                None => GpuProbeInfo {
                    available: false,
                    backend: ActiveBackend::Cpu,
                    device_name: None,
                    detail: "no Vulkan hardware GPU found (software Vulkan ignored; headless CPU mode)"
                        .to_string(),
                },
            },
            _ => GpuProbeInfo {
                available: false,
                backend: ActiveBackend::Cpu,
                device_name: None,
                detail: "no Vulkan physical GPU found (headless CPU mode)".to_string(),
            },
        };
        instance.destroy_instance(None);
        res
    }
}

#[cfg(target_os = "macos")]
struct MetalGpuContext {
    _device: metal::Device,
    _queue: metal::CommandQueue,
    _backend: skia_safe::gpu::mtl::BackendContext,
    direct_context: skia_safe::gpu::DirectContext,
}

#[cfg(target_os = "macos")]
impl MetalGpuContext {
    fn new() -> Result<Self, RenderError> {
        use foreign_types_shared::ForeignType;
        let device = metal::Device::system_default()
            .ok_or_else(|| RenderError::GpuUnavailable("no Metal device".into()))?;
        let queue = device.new_command_queue();
        let backend = unsafe {
            skia_safe::gpu::mtl::BackendContext::new(
                device.as_ptr() as *const std::ffi::c_void,
                queue.as_ptr() as *const std::ffi::c_void,
            )
        };
        let direct_context = skia_safe::gpu::ganesh::mtl::direct_contexts::make_metal(&backend, None)
            .ok_or_else(|| RenderError::GpuUnavailable("Skia make_metal failed".into()))?;
        Ok(Self {
            _device: device,
            _queue: queue,
            _backend: backend,
            direct_context,
        })
    }

    fn create_surface(&mut self, width: u32, height: u32) -> Result<Surface, RenderError> {
        let info = ImageInfo::new(
            (width as i32, height as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );
        let mut rctx: skia_safe::gpu::RecordingContext = self.direct_context.clone().into();
        skia_safe::gpu::ganesh::surface_ganesh::render_target(
            &mut rctx,
            skia_safe::gpu::Budgeted::Yes,
            &info,
            None,
            skia_safe::gpu::SurfaceOrigin::TopLeft,
            None,
            false,
            false,
        )
        .ok_or(RenderError::SurfaceInit { width, height })
    }

    fn create_surface_f16(&mut self, width: u32, height: u32) -> Option<Surface> {
        let info = ImageInfo::new(
            (width as i32, height as i32),
            ColorType::RGBAF16,
            AlphaType::Premul,
            None,
        );
        let mut rctx: skia_safe::gpu::RecordingContext = self.direct_context.clone().into();
        skia_safe::gpu::ganesh::surface_ganesh::render_target(
            &mut rctx,
            skia_safe::gpu::Budgeted::Yes,
            &info,
            None,
            skia_safe::gpu::SurfaceOrigin::TopLeft,
            None,
            false,
            false,
        )
    }
}

#[cfg(not(target_os = "macos"))]
struct VulkanGpuContext {
    direct_context: skia_safe::gpu::DirectContext,
    device: ash::Device,
    instance: ash::Instance,
    _entry: ash::Entry,
}

#[cfg(not(target_os = "macos"))]
impl Drop for VulkanGpuContext {
    fn drop(&mut self) {
        // Release Skia context before destroying Vulkan device & instance
        self.direct_context.abandon();
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl VulkanGpuContext {
    fn new() -> Result<Self, RenderError> {
        use ash::vk::{self, Handle};
        unsafe {
            let entry = ash::Entry::load()
                .map_err(|e| RenderError::GpuUnavailable(format!("Vulkan loader unavailable: {e}")))?;
            let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry
                .create_instance(&create_info, None)
                .map_err(|e| RenderError::GpuUnavailable(format!("vkCreateInstance failed: {e}")))?;
            let phys_devs = instance
                .enumerate_physical_devices()
                .map_err(|e| RenderError::GpuUnavailable(format!("enumerate_physical_devices failed: {e}")))?;
            let (physical_device, queue_family_index, _dev_name) =
                select_best_vulkan_physical_device(&instance, &phys_devs).ok_or_else(|| {
                    RenderError::GpuUnavailable(
                        "no Vulkan hardware GPU with graphics queue found".into(),
                    )
                })?;
            let priorities = [1.0f32];
            let queue_info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index as u32)
                .queue_priorities(&priorities)];
            let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
            let device = instance
                .create_device(physical_device, &device_info, None)
                .map_err(|e| RenderError::GpuUnavailable(format!("vkCreateDevice failed: {e}")))?;
            let queue = device.get_device_queue(queue_family_index as u32, 0);

            #[allow(deprecated)]
            let direct_context = {
                let get_proc = |of: skia_safe::gpu::vk::GetProcOf| -> *const std::ffi::c_void {
                    match of {
                        skia_safe::gpu::vk::GetProcOf::Instance(inst, name) => entry
                            .get_instance_proc_addr(vk::Instance::from_raw(inst as usize as u64), name)
                            .map_or(std::ptr::null(), |f| f as *const std::ffi::c_void),
                        skia_safe::gpu::vk::GetProcOf::Device(dev, name) => instance
                            .get_device_proc_addr(vk::Device::from_raw(dev as usize as u64), name)
                            .map_or(std::ptr::null(), |f| f as *const std::ffi::c_void),
                    }
                };

                let backend_ctx = skia_safe::gpu::vk::BackendContext::new(
                    instance.handle().as_raw() as usize as skia_safe::gpu::vk::Instance,
                    physical_device.as_raw() as usize as skia_safe::gpu::vk::PhysicalDevice,
                    device.handle().as_raw() as usize as skia_safe::gpu::vk::Device,
                    (
                        queue.as_raw() as usize as skia_safe::gpu::vk::Queue,
                        queue_family_index,
                    ),
                    &get_proc,
                );
                skia_safe::gpu::ganesh::vk::direct_contexts::make_vulkan(&backend_ctx, None)
                    .ok_or_else(|| RenderError::GpuUnavailable("Skia make_vulkan failed".into()))?
            };

            Ok(Self {
                direct_context,
                device,
                instance,
                _entry: entry,
            })
        }
    }

    fn create_surface(&mut self, width: u32, height: u32) -> Result<Surface, RenderError> {
        let info = ImageInfo::new(
            (width as i32, height as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );
        let mut rctx: skia_safe::gpu::RecordingContext = self.direct_context.clone().into();
        skia_safe::gpu::ganesh::surface_ganesh::render_target(
            &mut rctx,
            skia_safe::gpu::Budgeted::Yes,
            &info,
            None,
            skia_safe::gpu::SurfaceOrigin::TopLeft,
            None,
            false,
            false,
        )
        .ok_or(RenderError::SurfaceInit { width, height })
    }

    fn create_surface_f16(&mut self, width: u32, height: u32) -> Option<Surface> {
        let info = ImageInfo::new(
            (width as i32, height as i32),
            ColorType::RGBAF16,
            AlphaType::Premul,
            None,
        );
        let mut rctx: skia_safe::gpu::RecordingContext = self.direct_context.clone().into();
        skia_safe::gpu::ganesh::surface_ganesh::render_target(
            &mut rctx,
            skia_safe::gpu::Budgeted::Yes,
            &info,
            None,
            skia_safe::gpu::SurfaceOrigin::TopLeft,
            None,
            false,
            false,
        )
    }
}

/// Borrowed planar BT.709-Limited YUV420 frame produced directly on the GPU via Skia async readback.
pub struct AsyncYuvFrame<'a> {
    res: &'a AsyncReadResult,
    pub width: u32,
    pub height: u32,
}

impl<'a> AsyncYuvFrame<'a> {
    pub fn y_plane(&self) -> (&'a [u8], usize) {
        let stride = self.res.row_bytes(0);
        let len = stride * (self.height as usize);
        let slice = unsafe { std::slice::from_raw_parts(self.res.data(0) as *const u8, len) };
        (slice, stride)
    }

    pub fn u_plane(&self) -> (&'a [u8], usize) {
        let stride = self.res.row_bytes(1);
        let len = stride * ((self.height as usize) / 2);
        let slice = unsafe { std::slice::from_raw_parts(self.res.data(1) as *const u8, len) };
        (slice, stride)
    }

    pub fn v_plane(&self) -> (&'a [u8], usize) {
        let stride = self.res.row_bytes(2);
        let len = stride * ((self.height as usize) / 2);
        let slice = unsafe { std::slice::from_raw_parts(self.res.data(2) as *const u8, len) };
        (slice, stride)
    }
}

/// Reusable per-thread render session supporting CPU zero-copy readback and GPU offscreen rendering
/// (including double-buffered GPU async YUV420 shader readback across Metal / Vulkan / EGL).
pub struct RenderSession {
    width: u32,
    height: u32,
    scale: f32,
    backend: ActiveBackend,
    fallback_reason: Option<String>,
    assets: Arc<AssetPool>,
    state: ThreadDrawState,
    // Declared BEFORE gpu contexts so async results & surfaces drop before the GPU context drops!
    async_completed: Arc<Mutex<VecDeque<(u32, Option<AsyncReadResult>)>>>,
    async_in_flight: usize,
    ring_cursor: usize,
    surfaces: Vec<Surface>,
    /// Lazily allocated GPU RGBAF16 offscreen accumulator for zero-readback GPU motion blur.
    mb_gpu_accum: Option<Surface>,
    mb_gpu_accum_failed: bool,
    #[cfg(target_os = "macos")]
    metal_ctx: Option<MetalGpuContext>,
    #[cfg(not(target_os = "macos"))]
    vulkan_ctx: Option<VulkanGpuContext>,
    #[cfg(target_os = "linux")]
    egl_ctx: Option<crate::egl_headless::EglGpuContext>,
    readback_buf: Vec<u8>,
    /// Lazily allocated CPU temporal accumulator (u16 supports up to 257 samples with 2x less RAM/bandwidth).
    mb_accum: Vec<u16>,
    /// Persistent finalized RGBA output buffer for zero-alloc `render_samples_and_consume`.
    mb_out_buf: Vec<u8>,
}

impl Drop for RenderSession {
    fn drop(&mut self) {
        if self.async_in_flight > 0 {
            if let Some(ctx) = self.direct_context_mut() {
                ctx.submit(SubmitInfo {
                    sync: SyncCpu::Yes,
                    ..Default::default()
                });
                ctx.check_async_work_completion();
            }
        }
        if let Ok(mut q) = self.async_completed.lock() {
            q.clear();
        }
        self.mb_gpu_accum = None;
        self.surfaces.clear();
    }
}

impl RenderSession {
    pub fn new(
        logical_width: u32,
        logical_height: u32,
        scale: f64,
        preference: BackendPreference,
        assets: Arc<AssetPool>,
    ) -> Result<Self, RenderError> {
        let pw = ((logical_width as f64) * scale).round().max(1.0) as u32;
        let ph = ((logical_height as f64) * scale).round().max(1.0) as u32;
        let mut state = ThreadDrawState::new(&assets);

        #[cfg(target_os = "macos")]
        if preference != BackendPreference::Cpu {
            match MetalGpuContext::new() {
                Ok(mut mctx) => match mctx.create_surface(pw, ph) {
                    Ok(surface) => {
                        state.promote_assets_to_gpu(&mut mctx.direct_context);
                        return Ok(Self {
                            width: pw,
                            height: ph,
                            scale: scale as f32,
                            backend: ActiveBackend::Metal,
                            fallback_reason: None,
                            assets,
                            state,
                            async_completed: Arc::new(Mutex::new(VecDeque::new())),
                            async_in_flight: 0,
                            ring_cursor: 0,
                            surfaces: vec![surface],
                            mb_gpu_accum: None,
                            mb_gpu_accum_failed: false,
                            metal_ctx: Some(mctx),
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                            mb_accum: Vec::new(),
                            mb_out_buf: Vec::new(),
                        });
                    }
                    Err(e) => {
                        let fallback_reason = Some(format!("Metal surface init failed: {e}"));
                        return Self::new_cpu(pw, ph, scale as f32, assets, state, fallback_reason);
                    }
                },
                Err(e) => {
                    let fallback_reason = Some(format!("Metal context init failed: {e}"));
                    return Self::new_cpu(pw, ph, scale as f32, assets, state, fallback_reason);
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        if preference != BackendPreference::Cpu {
            let vk_err = match VulkanGpuContext::new() {
                Ok(mut vctx) => match vctx.create_surface(pw, ph) {
                    Ok(surface) => {
                        state.promote_assets_to_gpu(&mut vctx.direct_context);
                        return Ok(Self {
                            width: pw,
                            height: ph,
                            scale: scale as f32,
                            backend: ActiveBackend::Vulkan,
                            fallback_reason: None,
                            assets,
                            state,
                            async_completed: Arc::new(Mutex::new(VecDeque::new())),
                            async_in_flight: 0,
                            ring_cursor: 0,
                            surfaces: vec![surface],
                            mb_gpu_accum: None,
                            mb_gpu_accum_failed: false,
                            vulkan_ctx: Some(vctx),
                            #[cfg(target_os = "linux")]
                            egl_ctx: None,
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                            mb_accum: Vec::new(),
                            mb_out_buf: Vec::new(),
                        });
                    }
                    Err(e) => format!("Vulkan surface init failed: {e}"),
                },
                Err(e) => format!("Vulkan init failed: {e}"),
            };

            #[cfg(target_os = "linux")]
            {
                match crate::egl_headless::EglGpuContext::new() {
                    Ok(mut ectx) => match ectx.create_surface(pw, ph) {
                        Ok(surface) => {
                            state.promote_assets_to_gpu(&mut ectx.direct_context);
                            return Ok(Self {
                                width: pw,
                                height: ph,
                                scale: scale as f32,
                                backend: ActiveBackend::Egl,
                                fallback_reason: None,
                                assets,
                                state,
                                async_completed: Arc::new(Mutex::new(VecDeque::new())),
                                async_in_flight: 0,
                                ring_cursor: 0,
                                surfaces: vec![surface],
                                mb_gpu_accum: None,
                                mb_gpu_accum_failed: false,
                                vulkan_ctx: None,
                                egl_ctx: Some(ectx),
                                readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                                mb_accum: Vec::new(),
                                mb_out_buf: Vec::new(),
                            });
                        }
                        Err(e) => {
                            return Self::new_cpu(
                                pw,
                                ph,
                                scale as f32,
                                assets,
                                state,
                                Some(format!("{vk_err}; EGL surface init failed: {e}")),
                            );
                        }
                    },
                    Err(e) => {
                        return Self::new_cpu(
                            pw,
                            ph,
                            scale as f32,
                            assets,
                            state,
                            Some(format!("{vk_err}; EGL init failed: {e}")),
                        );
                    }
                }
            }

            #[cfg(not(target_os = "linux"))]
            return Self::new_cpu(pw, ph, scale as f32, assets, state, Some(vk_err));
        }

        Self::new_cpu(pw, ph, scale as f32, assets, state, None)
    }

    fn new_cpu(
        pw: u32,
        ph: u32,
        scale: f32,
        assets: Arc<AssetPool>,
        state: ThreadDrawState,
        fallback_reason: Option<String>,
    ) -> Result<Self, RenderError> {
        let info = ImageInfo::new(
            (pw as i32, ph as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );
        let surface = surfaces::raster(&info, None, None)
            .ok_or(RenderError::SurfaceInit { width: pw, height: ph })?;
        Ok(Self {
            width: pw,
            height: ph,
            scale,
            backend: ActiveBackend::Cpu,
            fallback_reason,
            assets,
            state,
            async_completed: Arc::new(Mutex::new(VecDeque::new())),
            async_in_flight: 0,
            ring_cursor: 0,
            surfaces: vec![surface],
            mb_gpu_accum: None,
            mb_gpu_accum_failed: true,
            #[cfg(target_os = "macos")]
            metal_ctx: None,
            #[cfg(not(target_os = "macos"))]
            vulkan_ctx: None,
            #[cfg(target_os = "linux")]
            egl_ctx: None,
            readback_buf: Vec::new(),
            mb_accum: Vec::new(),
            mb_out_buf: Vec::new(),
        })
    }

    pub fn active_backend(&self) -> ActiveBackend {
        self.backend
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    pub fn pixel_width(&self) -> u32 {
        self.width
    }

    pub fn pixel_height(&self) -> u32 {
        self.height
    }

    pub fn supports_async_gpu_yuv(&self) -> bool {
        self.backend != ActiveBackend::Cpu && self.width % 2 == 0 && self.height % 2 == 0
    }

    pub fn async_in_flight(&self) -> usize {
        self.async_in_flight
    }

    /// Allocates additional GPU offscreen render targets (ping-pong / triple buffering) so the GPU
    /// can rasterize frame N+1..N+2 concurrently with async YUV420 shader conversion & PCIe readback of frame N.
    pub fn enable_ring_buffers(&mut self, target_count: usize) -> usize {
        if self.backend == ActiveBackend::Cpu {
            return self.surfaces.len();
        }
        let target = target_count.clamp(1, 4);
        let w = self.width;
        let h = self.height;
        while self.surfaces.len() < target {
            #[cfg(target_os = "macos")]
            let extra = self.metal_ctx.as_mut().and_then(|c| c.create_surface(w, h).ok());
            #[cfg(target_os = "linux")]
            let extra = self
                .vulkan_ctx
                .as_mut()
                .and_then(|c| c.create_surface(w, h).ok())
                .or_else(|| {
                    self.egl_ctx.as_mut().and_then(|c| {
                        c.make_current();
                        c.create_surface(w, h).ok()
                    })
                });
            #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
            let extra = self.vulkan_ctx.as_mut().and_then(|c| c.create_surface(w, h).ok());

            if let Some(s) = extra {
                self.surfaces.push(s);
            } else {
                break;
            }
        }
        self.surfaces.len()
    }

    fn direct_context_mut(&mut self) -> Option<&mut skia_safe::gpu::DirectContext> {
        #[cfg(target_os = "macos")]
        {
            self.metal_ctx.as_mut().map(|m| &mut m.direct_context)
        }
        #[cfg(target_os = "linux")]
        {
            self.vulkan_ctx
                .as_mut()
                .map(|v| &mut v.direct_context)
                .or_else(|| self.egl_ctx.as_mut().map(|e| &mut e.direct_context))
        }
        #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
        {
            self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context)
        }
    }

    /// Lazily allocates a GPU `RGBAF16` accumulation target for VRAM-resident motion blur.
    fn ensure_gpu_mb_accum(&mut self) -> bool {
        if self.backend == ActiveBackend::Cpu || self.mb_gpu_accum_failed {
            return false;
        }
        if self.mb_gpu_accum.is_some() {
            return true;
        }
        let w = self.width;
        let h = self.height;
        #[cfg(target_os = "macos")]
        let surf = self.metal_ctx.as_mut().and_then(|c| c.create_surface_f16(w, h));
        #[cfg(target_os = "linux")]
        let surf = self
            .vulkan_ctx
            .as_mut()
            .and_then(|c| c.create_surface_f16(w, h))
            .or_else(|| {
                self.egl_ctx.as_mut().and_then(|c| {
                    c.make_current();
                    c.create_surface_f16(w, h)
                })
            });
        #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
        let surf = self.vulkan_ctx.as_mut().and_then(|c| c.create_surface_f16(w, h));

        if let Some(s) = surf {
            self.mb_gpu_accum = Some(s);
            true
        } else {
            self.mb_gpu_accum_failed = true;
            false
        }
    }

    /// Accumulates `samples` (N >= 2) entirely on the GPU using a 16-bit half-float (`RGBAF16`)
    /// additive accumulator surface (`BlendMode::Plus` weighted by `1/N`) with ZERO per-sample
    /// PCIe readbacks. Leaves the averaged half-float result in `self.mb_gpu_accum`.
    fn accumulate_samples_on_gpu(
        &mut self,
        scratch_surface_idx: usize,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
    ) -> bool {
        if !self.ensure_gpu_mb_accum() {
            return false;
        }
        let n = samples.len();
        if n == 0 {
            return false;
        }
        let weight = 1.0f32 / (n as f32);
        let mut accum = match self.mb_gpu_accum.take() {
            Some(s) => s,
            None => return false,
        };

        {
            let ac = accum.canvas();
            ac.reset_matrix();
            ac.clear(Color::TRANSPARENT);
        }

        let mut add_paint = Paint::default();
        add_paint.set_blend_mode(SkBlendMode::Plus);
        add_paint.set_alpha_f(weight);

        for (eval, vframes) in samples {
            {
                #[cfg(target_os = "macos")]
                let mut gpu_ctx = self.metal_ctx.as_mut().map(|m| &mut m.direct_context);
                #[cfg(target_os = "linux")]
                let mut gpu_ctx = self
                    .vulkan_ctx
                    .as_mut()
                    .map(|v| &mut v.direct_context)
                    .or_else(|| {
                        self.egl_ctx.as_mut().map(|e| {
                            e.make_current();
                            &mut e.direct_context
                        })
                    });
                #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
                let mut gpu_ctx = self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context);

                let canvas = self.surfaces[scratch_surface_idx].canvas();
                draw_evaluated_frame(
                    canvas,
                    eval,
                    self.scale,
                    &self.assets,
                    &mut self.state,
                    vframes,
                    gpu_ctx.as_deref_mut(),
                );
            }
            let sample_img = self.surfaces[scratch_surface_idx].image_snapshot();
            accum.canvas().draw_image(&sample_img, (0.0, 0.0), Some(&add_paint));
        }

        self.mb_gpu_accum = Some(accum);
        true
    }

    /// Accumulates `samples` in `RGBAF16` VRAM and resolves onto `self.surfaces[surface_idx]`
    /// (RGBA8888) so GPU async YUV420 readback can run directly on the ring surface.
    fn render_samples_onto_gpu_surface(
        &mut self,
        surface_idx: usize,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
    ) -> bool {
        if !self.accumulate_samples_on_gpu(surface_idx, samples) {
            return false;
        }
        let resolved_img = match self.mb_gpu_accum.as_mut() {
            Some(accum) => accum.image_snapshot(),
            None => return false,
        };
        let mut copy_paint = Paint::default();
        copy_paint.set_blend_mode(SkBlendMode::Src);
        let dst_canvas = self.surfaces[surface_idx].canvas();
        dst_canvas.reset_matrix();
        dst_canvas.draw_image(&resolved_img, (0.0, 0.0), Some(&copy_paint));
        true
    }

    fn enqueue_surface_async_yuv420(&mut self, idx: usize, frame_tag: u32) {
        #[cfg(target_os = "linux")]
        if let Some(e) = &self.egl_ctx {
            e.make_current();
        }
        let completed = Arc::clone(&self.async_completed);
        let src_rect = IRect::from_wh(self.width as i32, self.height as i32);
        let dst_size = ISize::new(self.width as i32, self.height as i32);
        self.surfaces[idx].async_rescale_and_read_pixels_yuv420(
            YUVColorSpace::Rec709_Limited,
            None,
            src_rect,
            dst_size,
            RescaleGamma::Src,
            RescaleMode::Linear,
            move |res| {
                if let Ok(mut q) = completed.lock() {
                    q.push_back((frame_tag, res));
                }
            },
        );

        if let Some(ctx) = self.direct_context_mut() {
            ctx.submit(SubmitInfo {
                sync: SyncCpu::No,
                ..Default::default()
            });
        }
        self.async_in_flight += 1;
    }

    /// Draws `eval` onto the next GPU ring surface, schedules GPU-shader RGBA -> BT.709 YUV420
    /// async readback (62.5% less PCIe bandwidth than RGBA!), and submits non-blockingly.
    pub fn enqueue_async_yuv420(
        &mut self,
        frame_tag: u32,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    ) -> Result<(), RenderError> {
        if !self.supports_async_gpu_yuv() || self.async_in_flight >= self.surfaces.len() {
            return Err(RenderError::ReadPixels);
        }
        let idx = self.ring_cursor % self.surfaces.len();
        self.ring_cursor = self.ring_cursor.wrapping_add(1);

        {
            #[cfg(target_os = "macos")]
            let mut gpu_ctx = self.metal_ctx.as_mut().map(|m| &mut m.direct_context);
            #[cfg(target_os = "linux")]
            let mut gpu_ctx = self
                .vulkan_ctx
                .as_mut()
                .map(|v| &mut v.direct_context)
                .or_else(|| self.egl_ctx.as_mut().map(|e| &mut e.direct_context));
            #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
            let mut gpu_ctx = self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context);

            let canvas = self.surfaces[idx].canvas();
            draw_evaluated_frame(
                canvas,
                eval,
                self.scale,
                &self.assets,
                &mut self.state,
                video_frames,
                gpu_ctx.as_deref_mut(),
            );
        }

        self.enqueue_surface_async_yuv420(idx, frame_tag);
        Ok(())
    }

    /// Enqueues 1 or N motion-blur temporal samples onto the GPU async YUV420 readback ring.
    /// For N >= 2, accumulates all sub-frames in VRAM (`RGBAF16`) and performs a single GPU
    /// async YUV420 readback (zero per-sample PCIe roundtrips and zero CPU RGBA->YUV work).
    pub fn enqueue_async_yuv420_samples(
        &mut self,
        frame_tag: u32,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
    ) -> Result<(), RenderError> {
        if samples.is_empty()
            || !self.supports_async_gpu_yuv()
            || self.async_in_flight >= self.surfaces.len()
        {
            return Err(RenderError::ReadPixels);
        }
        if samples.len() == 1 {
            return self.enqueue_async_yuv420(frame_tag, &samples[0].0, &samples[0].1);
        }
        if !self.ensure_gpu_mb_accum() {
            return Err(RenderError::ReadPixels);
        }
        let idx = self.ring_cursor % self.surfaces.len();
        self.ring_cursor = self.ring_cursor.wrapping_add(1);
        if !self.render_samples_onto_gpu_surface(idx, samples) {
            return Err(RenderError::ReadPixels);
        }
        self.enqueue_surface_async_yuv420(idx, frame_tag);
        Ok(())
    }

    /// Polls (or waits when `sync_wait == true`) for completed GPU async YUV420 readbacks and
    /// hands each completed planar Y/U/V frame to `on_frame` while its GPU staging memory is live.
    pub fn poll_async_yuv420<E, F>(
        &mut self,
        sync_wait: bool,
        mut on_frame: F,
    ) -> Result<usize, E>
    where
        F: FnMut(u32, Option<AsyncYuvFrame<'_>>) -> Result<(), E>,
    {
        #[cfg(target_os = "linux")]
        if let Some(e) = &self.egl_ctx {
            e.make_current();
        }
        if let Some(ctx) = self.direct_context_mut() {
            if sync_wait {
                ctx.submit(SubmitInfo {
                    sync: SyncCpu::Yes,
                    ..Default::default()
                });
            }
            ctx.check_async_work_completion();
        }

        let ready: Vec<(u32, Option<AsyncReadResult>)> = {
            let mut q = self.async_completed.lock().unwrap();
            q.drain(..).collect()
        };
        let count = ready.len();
        self.async_in_flight = self.async_in_flight.saturating_sub(count);
        for (tag, res_opt) in ready {
            let frame_opt = res_opt.as_ref().and_then(|r| {
                if r.count() >= 3 {
                    Some(AsyncYuvFrame {
                        res: r,
                        width: self.width,
                        height: self.height,
                    })
                } else {
                    None
                }
            });
            on_frame(tag, frame_opt)?;
            drop(res_opt);
        }
        Ok(count)
    }

    /// Renders a frame and passes a borrowed RGBA8888 slice directly to `consumer`.
    /// On CPU backend with `unpremul == false`, this is **ZERO-COPY** straight from Skia's pixel store via `peek_pixels()`.
    pub fn render_and_consume<R, F>(
        &mut self,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
        unpremul: bool,
        consumer: F,
    ) -> Result<R, RenderError>
    where
        F: FnOnce(&[u8], u32, u32) -> R,
    {
        {
            #[cfg(target_os = "macos")]
            let mut gpu_ctx = self.metal_ctx.as_mut().map(|m| &mut m.direct_context);
            #[cfg(target_os = "linux")]
            let mut gpu_ctx = self
                .vulkan_ctx
                .as_mut()
                .map(|v| &mut v.direct_context)
                .or_else(|| self.egl_ctx.as_mut().map(|e| &mut e.direct_context));
            #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
            let mut gpu_ctx = self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context);

            let canvas = self.surfaces[0].canvas();
            draw_evaluated_frame(
                canvas,
                eval,
                self.scale,
                &self.assets,
                &mut self.state,
                video_frames,
                gpu_ctx.as_deref_mut(),
            );
        }

        // Fast zero-copy path on CPU raster surface when premultiplied RGBA8888 is acceptable
        if self.backend == ActiveBackend::Cpu && !unpremul {
            if let Some(pixmap) = self.surfaces[0].peek_pixels() {
                if let Some(bytes) = pixmap.bytes() {
                    if pixmap.row_bytes() == (self.width as usize) * 4 {
                        return Ok(consumer(bytes, self.width, self.height));
                    }
                }
            }
        }

        // GPU readback or Skia SIMD premul -> unpremul conversion for Alpha video/PNG
        let needed = (self.width as usize) * (self.height as usize) * 4;
        if self.readback_buf.len() != needed {
            self.readback_buf.resize(needed, 0);
        }
        let alpha_type = if unpremul {
            AlphaType::Unpremul
        } else {
            AlphaType::Premul
        };
        let info = ImageInfo::new(
            (self.width as i32, self.height as i32),
            ColorType::RGBA8888,
            alpha_type,
            None,
        );
        if !self.surfaces[0].read_pixels(
            &info,
            &mut self.readback_buf,
            (self.width as usize) * 4,
            (0, 0),
        ) {
            return Err(RenderError::ReadPixels);
        }
        Ok(consumer(&self.readback_buf, self.width, self.height))
    }

    /// Renders a frame directly into a caller-provided RGBA8888 buffer (avoids an extra memcpy
    /// when passing GPU-readback buffers to an async SIMD worker pool).
    pub fn render_into_rgba_buf(
        &mut self,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
        unpremul: bool,
        dst_buf: &mut Vec<u8>,
    ) -> Result<(u32, u32), RenderError> {
        {
            #[cfg(target_os = "macos")]
            let mut gpu_ctx = self.metal_ctx.as_mut().map(|m| &mut m.direct_context);
            #[cfg(target_os = "linux")]
            let mut gpu_ctx = self
                .vulkan_ctx
                .as_mut()
                .map(|v| &mut v.direct_context)
                .or_else(|| self.egl_ctx.as_mut().map(|e| &mut e.direct_context));
            #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
            let mut gpu_ctx = self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context);

            let canvas = self.surfaces[0].canvas();
            draw_evaluated_frame(
                canvas,
                eval,
                self.scale,
                &self.assets,
                &mut self.state,
                video_frames,
                gpu_ctx.as_deref_mut(),
            );
        }

        let needed = (self.width as usize) * (self.height as usize) * 4;
        if dst_buf.len() != needed {
            dst_buf.resize(needed, 0);
        }

        if self.backend == ActiveBackend::Cpu && !unpremul {
            if let Some(pixmap) = self.surfaces[0].peek_pixels() {
                if let Some(bytes) = pixmap.bytes() {
                    if pixmap.row_bytes() == (self.width as usize) * 4 {
                        dst_buf.copy_from_slice(bytes);
                        return Ok((self.width, self.height));
                    }
                }
            }
        }

        let alpha_type = if unpremul {
            AlphaType::Unpremul
        } else {
            AlphaType::Premul
        };
        let info = ImageInfo::new(
            (self.width as i32, self.height as i32),
            ColorType::RGBA8888,
            alpha_type,
            None,
        );
        if !self.surfaces[0].read_pixels(&info, dst_buf, (self.width as usize) * 4, (0, 0)) {
            return Err(RenderError::ReadPixels);
        }
        Ok((self.width, self.height))
    }

    /// Convenience helper returning owned RGBA bytes (used by still/grid).
    pub fn render_to_rgba(
        &mut self,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
        unpremul: bool,
    ) -> Result<Vec<u8>, RenderError> {
        let mut out = Vec::new();
        self.render_into_rgba_buf(eval, video_frames, unpremul, &mut out)?;
        Ok(out)
    }

    /// Renders 1 or N temporal sub-frame samples and averages them in premultiplied RGBA space
    /// (exact physical shutter integral for motion blur across CPU, Metal, Vulkan, and EGL).
    /// - When `samples.len() == 1`, dispatches straight to `render_into_rgba_buf` with zero overhead.
    /// - On GPU backends, accumulates all N samples in VRAM (`RGBAF16`) and performs a single readback.
    /// - On CPU (or drivers without `RGBAF16` RT), accumulates in SIMD-friendly `u16` buffers with
    ///   branchless power-of-two shift / exact 20-bit fixed-point reciprocal division.
    pub fn render_samples_into_rgba_buf(
        &mut self,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
        unpremul: bool,
        dst_buf: &mut Vec<u8>,
    ) -> Result<(u32, u32), RenderError> {
        if samples.is_empty() {
            return Err(RenderError::ReadPixels);
        }
        if samples.len() == 1 {
            return self.render_into_rgba_buf(&samples[0].0, &samples[0].1, unpremul, dst_buf);
        }

        let needed = (self.width as usize) * (self.height as usize) * 4;
        if dst_buf.len() != needed {
            dst_buf.resize(needed, 0);
        }

        // Fast VRAM-resident GPU accumulation path (1 readback per frame instead of N!).
        // Reads directly from the RGBAF16 accumulator so unpremultiplication happens at full
        // half-float precision without 8-bit premul quantization banding on transparent trails.
        if self.backend != ActiveBackend::Cpu && self.accumulate_samples_on_gpu(0, samples) {
            let alpha_type = if unpremul {
                AlphaType::Unpremul
            } else {
                AlphaType::Premul
            };
            let info = ImageInfo::new(
                (self.width as i32, self.height as i32),
                ColorType::RGBA8888,
                alpha_type,
                None,
            );
            if let Some(accum) = self.mb_gpu_accum.as_mut() {
                if accum.read_pixels(&info, dst_buf, (self.width as usize) * 4, (0, 0)) {
                    return Ok((self.width, self.height));
                }
            }
            return Err(RenderError::ReadPixels);
        }

        // CPU (or non-F16 fallback) path using compact u16 accumulators (2x less bandwidth, auto-SIMD)
        if self.mb_accum.len() != needed {
            self.mb_accum.resize(needed, 0);
        } else {
            self.mb_accum.fill(0);
        }

        let premul_info = ImageInfo::new(
            (self.width as i32, self.height as i32),
            ColorType::RGBA8888,
            AlphaType::Premul,
            None,
        );

        for (eval, vframes) in samples {
            {
                #[cfg(target_os = "macos")]
                let mut gpu_ctx = self.metal_ctx.as_mut().map(|m| &mut m.direct_context);
                #[cfg(target_os = "linux")]
                let mut gpu_ctx = self
                    .vulkan_ctx
                    .as_mut()
                    .map(|v| &mut v.direct_context)
                    .or_else(|| {
                        self.egl_ctx.as_mut().map(|e| {
                            e.make_current();
                            &mut e.direct_context
                        })
                    });
                #[cfg(all(not(target_os = "macos"), not(target_os = "linux")))]
                let mut gpu_ctx = self.vulkan_ctx.as_mut().map(|v| &mut v.direct_context);

                let canvas = self.surfaces[0].canvas();
                draw_evaluated_frame(
                    canvas,
                    eval,
                    self.scale,
                    &self.assets,
                    &mut self.state,
                    vframes,
                    gpu_ctx.as_deref_mut(),
                );
            }

            let mut accumulated_zero_copy = false;
            if self.backend == ActiveBackend::Cpu {
                if let Some(pixmap) = self.surfaces[0].peek_pixels() {
                    if let Some(bytes) = pixmap.bytes() {
                        if pixmap.row_bytes() == (self.width as usize) * 4 && bytes.len() == needed {
                            accum_u8_into_u16(&mut self.mb_accum, bytes);
                            accumulated_zero_copy = true;
                        }
                    }
                }
            }
            if !accumulated_zero_copy {
                if self.readback_buf.len() != needed {
                    self.readback_buf.resize(needed, 0);
                }
                if !self.surfaces[0].read_pixels(
                    &premul_info,
                    &mut self.readback_buf,
                    (self.width as usize) * 4,
                    (0, 0),
                ) {
                    return Err(RenderError::ReadPixels);
                }
                accum_u8_into_u16(&mut self.mb_accum, &self.readback_buf);
            }
        }

        let n = samples.len() as u32;
        finalize_u16_accum(&self.mb_accum, n, unpremul, dst_buf);
        Ok((self.width, self.height))
    }

    /// Renders 1 or N temporal samples and invokes `consumer` with the finalized RGBA slice,
    /// reusing an internal buffer to avoid per-frame multi-megabyte heap allocations.
    pub fn render_samples_and_consume<R, F>(
        &mut self,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
        unpremul: bool,
        consumer: F,
    ) -> Result<R, RenderError>
    where
        F: FnOnce(&[u8], u32, u32) -> R,
    {
        if samples.len() == 1 {
            return self.render_and_consume(&samples[0].0, &samples[0].1, unpremul, consumer);
        }
        let mut buf = std::mem::take(&mut self.mb_out_buf);
        let res = self.render_samples_into_rgba_buf(samples, unpremul, &mut buf);
        match res {
            Ok((w, h)) => {
                let out = consumer(&buf, w, h);
                self.mb_out_buf = buf;
                Ok(out)
            }
            Err(e) => {
                self.mb_out_buf = buf;
                Err(e)
            }
        }
    }

    /// Convenience helper returning owned RGBA bytes for 1 or N temporal samples.
    pub fn render_samples_to_rgba(
        &mut self,
        samples: &[(EvaluatedFrame, HashMap<VideoFrameKey, DecodedVideoFrame>)],
        unpremul: bool,
    ) -> Result<Vec<u8>, RenderError> {
        let mut out = Vec::new();
        self.render_samples_into_rgba_buf(samples, unpremul, &mut out)?;
        Ok(out)
    }
}

#[inline]
fn accum_u8_into_u16(accum: &mut [u16], src: &[u8]) {
    let mut a_chunks = accum.chunks_exact_mut(16);
    let mut s_chunks = src.chunks_exact(16);
    for (ac, sc) in a_chunks.by_ref().zip(s_chunks.by_ref()) {
        for i in 0..16 {
            ac[i] = ac[i].wrapping_add(sc[i] as u16);
        }
    }
    for (a, &s) in a_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder().iter())
    {
        *a = a.wrapping_add(s as u16);
    }
}

/// Bit-exact rounded division `((acc + n/2) / n).min(255)` for `n in 2..=32` using SIMD-friendly
/// bit-shift (powers of two) or 20-bit fixed-point reciprocal multiplication (eliminating scalar `div`).
pub(crate) fn finalize_u16_accum(accum: &[u16], n: u32, unpremul: bool, dst_buf: &mut [u8]) {
    debug_assert!(n >= 1);
    let half = n / 2;
    let is_pow2 = n.is_power_of_two();
    let shift = n.trailing_zeros();
    // Exact for all n <= 32 and acc <= 32 * 255 = 8160 (max error 8176/2^20 = 0.0078 < 1/32 = 0.03125)
    let recip20: u32 = if n <= 32 && !is_pow2 {
        ((1u32 << 20) + n - 1) / n
    } else {
        0
    };

    if !unpremul {
        if is_pow2 {
            let half16 = half as u16;
            let mut d_chunks = dst_buf.chunks_exact_mut(16);
            let mut a_chunks = accum.chunks_exact(16);
            for (dc, ac) in d_chunks.by_ref().zip(a_chunks.by_ref()) {
                for i in 0..16 {
                    dc[i] = ((ac[i].wrapping_add(half16)) >> shift).min(255) as u8;
                }
            }
            for (d, &a) in d_chunks
                .into_remainder()
                .iter_mut()
                .zip(a_chunks.remainder().iter())
            {
                *d = ((a.wrapping_add(half16)) >> shift).min(255) as u8;
            }
        } else if recip20 != 0 {
            let mut d_chunks = dst_buf.chunks_exact_mut(16);
            let mut a_chunks = accum.chunks_exact(16);
            for (dc, ac) in d_chunks.by_ref().zip(a_chunks.by_ref()) {
                for i in 0..16 {
                    let q = (((ac[i] as u32) + half) * recip20) >> 20;
                    dc[i] = q.min(255) as u8;
                }
            }
            for (d, &a) in d_chunks
                .into_remainder()
                .iter_mut()
                .zip(a_chunks.remainder().iter())
            {
                let q = (((a as u32) + half) * recip20) >> 20;
                *d = q.min(255) as u8;
            }
        } else {
            for (dst, &acc) in dst_buf.iter_mut().zip(accum.iter()) {
                *dst = (((acc as u32) + half) / n).min(255) as u8;
            }
        }
    } else {
        let div_n = |v: u16| -> u32 {
            if is_pow2 {
                (((v as u32) + half) >> shift).min(255)
            } else if recip20 != 0 {
                ((((v as u32) + half) * recip20) >> 20).min(255)
            } else {
                (((v as u32) + half) / n).min(255)
            }
        };
        for (dst_px, acc_px) in dst_buf.chunks_exact_mut(4).zip(accum.chunks_exact(4)) {
            let a = div_n(acc_px[3]);
            if a == 0 {
                dst_px.copy_from_slice(&[0, 0, 0, 0]);
            } else {
                // Unpremultiply directly from the full-precision sum `acc_rgb / acc_a` (exact
                // cancellation of `1/n`), avoiding 8-bit premul quantization banding on low-alpha trails.
                let acc_a = acc_px[3] as u32;
                let pr = (acc_px[0] as u32).min(acc_a);
                let pg = (acc_px[1] as u32).min(acc_a);
                let pb = (acc_px[2] as u32).min(acc_a);
                dst_px[0] = ((pr * 255 + acc_a / 2) / acc_a).min(255) as u8;
                dst_px[1] = ((pg * 255 + acc_a / 2) / acc_a).min(255) as u8;
                dst_px[2] = ((pb * 255 + acc_a / 2) / acc_a).min(255) as u8;
                dst_px[3] = a as u8;
            }
        }
    }
}
