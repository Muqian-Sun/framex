//! Dual-track RenderSession: CPU raster (zero-copy peek_pixels) + GPU offscreen (macOS Metal / Linux & Windows Vulkan) with graceful fallback.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use framex_ir::{BackendPreference, EvaluatedFrame, VideoFrameKey};
use skia_safe::gpu::{SubmitInfo, SyncCpu};
use skia_safe::image::{AsyncReadResult, RescaleGamma, RescaleMode};
use skia_safe::{surfaces, AlphaType, ColorType, IRect, ISize, ImageInfo, Surface, YUVColorSpace};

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
    #[cfg(target_os = "macos")]
    metal_ctx: Option<MetalGpuContext>,
    #[cfg(not(target_os = "macos"))]
    vulkan_ctx: Option<VulkanGpuContext>,
    #[cfg(target_os = "linux")]
    egl_ctx: Option<crate::egl_headless::EglGpuContext>,
    readback_buf: Vec<u8>,
    /// Lazily allocated temporal accumulator for cinema shutter-angle motion blur.
    mb_accum: Vec<u32>,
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
                            metal_ctx: Some(mctx),
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                            mb_accum: Vec::new(),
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
                            vulkan_ctx: Some(vctx),
                            #[cfg(target_os = "linux")]
                            egl_ctx: None,
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                            mb_accum: Vec::new(),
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
                                vulkan_ctx: None,
                                egl_ctx: Some(ectx),
                                readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
                                mb_accum: Vec::new(),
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
            #[cfg(target_os = "macos")]
            metal_ctx: None,
            #[cfg(not(target_os = "macos"))]
            vulkan_ctx: None,
            #[cfg(target_os = "linux")]
            egl_ctx: None,
            readback_buf: Vec::new(),
            mb_accum: Vec::new(),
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
                .or_else(|| self.egl_ctx.as_mut().and_then(|c| c.create_surface(w, h).ok()));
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

    /// Draws `eval` onto the next GPU ring surface, schedules GPU-shader RGBA -> BT.709 YUV420
    /// async readback (62.5% less PCIe bandwidth than RGBA!), and submits non-blockingly.
    pub fn enqueue_async_yuv420(
        &mut self,
        frame_tag: u32,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<VideoFrameKey, DecodedVideoFrame>,
    ) -> Result<(), RenderError> {
        if !self.supports_async_gpu_yuv() {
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

        let completed = Arc::clone(&self.async_completed);
        let src_rect = IRect::from_wh(self.width as i32, self.height as i32);
        let dst_size = ISize::new(self.width as i32, self.height as i32);
        self.surfaces[idx].async_rescale_and_read_pixels_yuv420(
            YUVColorSpace::Rec709_Limited,
            None,
            src_rect,
            dst_size,
            RescaleGamma::Src,
            RescaleMode::Nearest,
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

    /// Renders 1 or N temporal sub-frame samples and averages them in premultiplied RGBA8888 space
    /// (exact physical shutter integral for motion blur across CPU, Metal, Vulkan, and EGL).
    /// When `samples.len() == 1`, dispatches straight to `render_into_rgba_buf` with zero overhead.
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
                    vframes,
                    gpu_ctx.as_deref_mut(),
                );
            }

            let mut accumulated_zero_copy = false;
            if self.backend == ActiveBackend::Cpu {
                if let Some(pixmap) = self.surfaces[0].peek_pixels() {
                    if let Some(bytes) = pixmap.bytes() {
                        if pixmap.row_bytes() == (self.width as usize) * 4 && bytes.len() == needed {
                            for (acc, &px) in self.mb_accum.iter_mut().zip(bytes.iter()) {
                                *acc += px as u32;
                            }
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
                for (acc, &px) in self.mb_accum.iter_mut().zip(self.readback_buf.iter()) {
                    *acc += px as u32;
                }
            }
        }

        if dst_buf.len() != needed {
            dst_buf.resize(needed, 0);
        }
        let n = samples.len() as u32;
        let half = n / 2;
        if !unpremul {
            for (dst, &acc) in dst_buf.iter_mut().zip(self.mb_accum.iter()) {
                *dst = ((acc + half) / n).min(255) as u8;
            }
        } else {
            for (dst_px, acc_px) in dst_buf.chunks_exact_mut(4).zip(self.mb_accum.chunks_exact(4)) {
                let a = ((acc_px[3] + half) / n).min(255);
                if a == 0 {
                    dst_px.copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let pr = ((acc_px[0] + half) / n).min(a);
                    let pg = ((acc_px[1] + half) / n).min(a);
                    let pb = ((acc_px[2] + half) / n).min(a);
                    dst_px[0] = ((pr * 255 + a / 2) / a).min(255) as u8;
                    dst_px[1] = ((pg * 255 + a / 2) / a).min(255) as u8;
                    dst_px[2] = ((pb * 255 + a / 2) / a).min(255) as u8;
                    dst_px[3] = a as u8;
                }
            }
        }
        Ok((self.width, self.height))
    }

    /// Renders 1 or N temporal samples and invokes `consumer` with the finalized RGBA slice.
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
        let mut buf = Vec::new();
        let (w, h) = self.render_samples_into_rgba_buf(samples, unpremul, &mut buf)?;
        Ok(consumer(&buf, w, h))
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
