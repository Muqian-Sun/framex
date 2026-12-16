//! Dual-track RenderSession: CPU raster (zero-copy peek_pixels) + GPU offscreen (macOS Metal / Linux & Windows Vulkan) with graceful fallback.

use std::collections::HashMap;
use std::sync::Arc;

use framex_ir::{BackendPreference, EvaluatedFrame};
use skia_safe::{surfaces, AlphaType, ColorType, ImageInfo, Surface};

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

/// Probes whether a headless GPU rendering backend is available on this host.
pub fn probe_gpu() -> GpuProbeInfo {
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

/// Reusable per-thread render session supporting CPU zero-copy readback and GPU offscreen rendering.
pub struct RenderSession {
    width: u32,
    height: u32,
    scale: f32,
    backend: ActiveBackend,
    fallback_reason: Option<String>,
    assets: Arc<AssetPool>,
    state: ThreadDrawState,
    // Declared BEFORE gpu contexts so `surface` drops before the GPU context drops!
    surface: Surface,
    #[cfg(target_os = "macos")]
    metal_ctx: Option<MetalGpuContext>,
    #[cfg(not(target_os = "macos"))]
    vulkan_ctx: Option<VulkanGpuContext>,
    #[cfg(target_os = "linux")]
    egl_ctx: Option<crate::egl_headless::EglGpuContext>,
    readback_buf: Vec<u8>,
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
        let state = ThreadDrawState::new(&assets);

        #[cfg(target_os = "macos")]
        if preference != BackendPreference::Cpu {
            match MetalGpuContext::new() {
                Ok(mut mctx) => match mctx.create_surface(pw, ph) {
                    Ok(surface) => {
                        return Ok(Self {
                            width: pw,
                            height: ph,
                            scale: scale as f32,
                            backend: ActiveBackend::Metal,
                            fallback_reason: None,
                            assets,
                            state,
                            surface,
                            metal_ctx: Some(mctx),
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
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
                        return Ok(Self {
                            width: pw,
                            height: ph,
                            scale: scale as f32,
                            backend: ActiveBackend::Vulkan,
                            fallback_reason: None,
                            assets,
                            state,
                            surface,
                            vulkan_ctx: Some(vctx),
                            #[cfg(target_os = "linux")]
                            egl_ctx: None,
                            readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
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
                            return Ok(Self {
                                width: pw,
                                height: ph,
                                scale: scale as f32,
                                backend: ActiveBackend::Egl,
                                fallback_reason: None,
                                assets,
                                state,
                                surface,
                                vulkan_ctx: None,
                                egl_ctx: Some(ectx),
                                readback_buf: vec![0u8; (pw as usize) * (ph as usize) * 4],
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
            surface,
            #[cfg(target_os = "macos")]
            metal_ctx: None,
            #[cfg(not(target_os = "macos"))]
            vulkan_ctx: None,
            #[cfg(target_os = "linux")]
            egl_ctx: None,
            readback_buf: Vec::new(),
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

    /// Renders a frame and passes a borrowed RGBA8888 slice directly to `consumer`.
    /// On CPU backend with `unpremul == false`, this is **ZERO-COPY** straight from Skia's pixel store via `peek_pixels()`.
    pub fn render_and_consume<R, F>(
        &mut self,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<String, DecodedVideoFrame>,
        unpremul: bool,
        consumer: F,
    ) -> Result<R, RenderError>
    where
        F: FnOnce(&[u8], u32, u32) -> R,
    {
        {
            let canvas = self.surface.canvas();
            draw_evaluated_frame(
                canvas,
                eval,
                self.scale,
                &self.assets,
                &mut self.state,
                video_frames,
            );
        }

        #[cfg(target_os = "macos")]
        if let Some(mctx) = &mut self.metal_ctx {
            let _ = mctx.direct_context.flush_and_submit();
        }
        #[cfg(not(target_os = "macos"))]
        if let Some(vctx) = &mut self.vulkan_ctx {
            let _ = vctx.direct_context.flush_and_submit();
        }
        #[cfg(target_os = "linux")]
        if let Some(ectx) = &mut self.egl_ctx {
            let _ = ectx.direct_context.flush_and_submit();
        }

        // Fast zero-copy path on CPU raster surface when premultiplied RGBA8888 is acceptable
        if self.backend == ActiveBackend::Cpu && !unpremul {
            if let Some(pixmap) = self.surface.peek_pixels() {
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
        if !self
            .surface
            .read_pixels(&info, &mut self.readback_buf, (self.width as usize) * 4, (0, 0))
        {
            return Err(RenderError::ReadPixels);
        }
        Ok(consumer(&self.readback_buf, self.width, self.height))
    }

    /// Convenience helper returning owned RGBA bytes (used by still/grid).
    pub fn render_to_rgba(
        &mut self,
        eval: &EvaluatedFrame,
        video_frames: &HashMap<String, DecodedVideoFrame>,
        unpremul: bool,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_and_consume(eval, video_frames, unpremul, |px, _, _| px.to_vec())
    }
}
