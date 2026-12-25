//! Linux Headless EGL OpenGL/GLES GPU backend for Skia Ganesh (zero X11 / zero Wayland required).
//!
//! Dynamically loads `libEGL.so.1` or vendor `libEGL_nvidia.so.0` via `dlopen` so bare headless CPU
//! servers without EGL installed still start cleanly and run CPU mode. Enumerates hardware GPUs via
//! `EGL_EXT_device_enumeration` + `EGL_EXT_platform_device` (falling back to Mesa surfaceless) and
//! explicitly rejects software GL rasterizers (`llvmpipe`, `softpipe`, `swrast`, `SwiftShader`).

/// Returns `true` if a `GL_RENDERER` string belongs to a CPU software rasterizer that must be rejected
/// so `framex` stays on its faster multi-core Skia CPU pipeline instead of slow software GL.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn is_software_gl_renderer(renderer: &str) -> bool {
    let lower = renderer.to_ascii_lowercase();
    lower.is_empty()
        || lower.contains("llvmpipe")
        || lower.contains("softpipe")
        || lower.contains("swrast")
        || lower.contains("swiftshader")
        || lower.contains("mesa offscreen")
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::ffi::{c_char, c_void, CStr};
    use std::path::Path;
    use std::sync::Once;

    use khronos_egl as egl;
    use skia_safe::{AlphaType, ColorType, ImageInfo, Surface};

    use super::is_software_gl_renderer;
    use crate::assets::RenderError;

    static GLVND_INIT: Once = Once::new();

    const NVIDIA_EGL_VENDOR_LIBS: &[&str] = &[
        "/usr/lib64-nvidia/libEGL_nvidia.so.0",
        "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0",
        "/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0",
    ];

    /// On minimal NVIDIA GPU containers (e.g. Google Colab, Docker) `libEGL_nvidia.so.0` is mounted
    /// without `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, causing libglvnd to only see Mesa `llvmpipe`.
    /// When no vendor manifest is present and `__EGL_VENDOR_LIBRARY_FILENAMES` is unset, write a standard
    /// GLVND JSON manifest in the system temp dir and point libglvnd to it before EGL initializes.
    fn ensure_nvidia_glvnd_vendor_manifest() {
        GLVND_INIT.call_once(|| {
            if std::env::var_os("__EGL_VENDOR_LIBRARY_FILENAMES").is_some() {
                return;
            }
            if Path::new("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").is_file()
                || Path::new("/etc/glvnd/egl_vendor.d/10_nvidia.json").is_file()
            {
                return;
            }
            let Some(nv_lib) = NVIDIA_EGL_VENDOR_LIBS.iter().copied().find(|p| Path::new(p).exists()) else {
                return;
            };
            let pid = std::process::id();
            let manifest_path = std::env::temp_dir().join(format!("framex_10_nvidia_egl_{pid}.json"));
            let tmp_manifest = std::env::temp_dir().join(format!("framex_10_nvidia_egl_{pid}.json.tmp"));
            let content = format!(
                "{{\n  \"file_format_version\": \"1.0.0\",\n  \"ICD\": {{\n    \"library_path\": \"{nv_lib}\"\n  }}\n}}\n"
            );
            let needs_write = std::fs::read_to_string(&manifest_path)
                .map(|existing| existing != content)
                .unwrap_or(true);
            if needs_write {
                if std::fs::write(&tmp_manifest, &content).is_err()
                    || std::fs::rename(&tmp_manifest, &manifest_path).is_err()
                {
                    let _ = std::fs::remove_file(&tmp_manifest);
                    return;
                }
            }
            // SAFETY: Called via `Once` during `probe_gpu()` / session init on the main thread before
            // libglvnd initializes or worker threads read environment variables.
            unsafe {
                std::env::set_var("__EGL_VENDOR_LIBRARY_FILENAMES", &manifest_path);
            }
        });
    }

    const EGL_PLATFORM_DEVICE_EXT: egl::Enum = 0x313F;
    const EGL_PLATFORM_SURFACELESS_MESA: egl::Enum = 0x31DD;
    const GL_RENDERER: u32 = 0x1F01;

    const EGL_LIB_CANDIDATES: &[&str] = &[
        "libEGL.so.1",
        "libEGL_nvidia.so.0",
        "/usr/lib64-nvidia/libEGL_nvidia.so.0",
        "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0",
    ];

    const DESKTOP_GL_FALLBACK_LIBS: &[&str] = &[
        "libOpenGL.so.0",
        "libGL.so.1",
        "libGLX_nvidia.so.0",
        "/usr/lib64-nvidia/libGLX_nvidia.so.0",
    ];

    const GLES_FALLBACK_LIBS: &[&str] = &[
        "libGLESv2.so.2",
        "libGLESv2_nvidia.so.2",
        "/usr/lib64-nvidia/libGLESv2_nvidia.so.2",
    ];

    type EglQueryDevicesExtFn =
        unsafe extern "C" fn(max_devices: egl::Int, devices: *mut *mut c_void, num_devices: *mut egl::Int) -> egl::Boolean;
    type EglGetPlatformDisplayExtFn =
        unsafe extern "C" fn(platform: egl::Enum, native_display: *mut c_void, attrib_list: *const egl::Int) -> egl::EGLDisplay;
    type GlGetStringFn = unsafe extern "C" fn(name: u32) -> *const u8;

    pub(crate) struct EglGpuContext {
        pub(crate) direct_context: skia_safe::gpu::DirectContext,
        renderer_name: String,
        display: egl::Display,
        surface: Option<egl::Surface>,
        context: egl::Context,
        _gl_fallback_lib: Option<libloading::Library>,
        egl: egl::DynamicInstance<egl::EGL1_4>,
    }

    impl Drop for EglGpuContext {
        fn drop(&mut self) {
            let _ = self
                .egl
                .make_current(self.display, self.surface, self.surface, Some(self.context));
            self.direct_context.abandon();
            let _ = self.egl.make_current(self.display, None, None, None);
            let _ = self.egl.destroy_context(self.display, self.context);
            if let Some(surf) = self.surface {
                let _ = self.egl.destroy_surface(self.display, surf);
            }
            let _ = self.egl.terminate(self.display);
        }
    }

    fn load_first_library(candidates: &[&str]) -> Option<libloading::Library> {
        for name in candidates {
            if let Ok(lib) = unsafe { libloading::Library::new(*name) } {
                return Some(lib);
            }
        }
        None
    }

    fn resolve_gl_proc(
        egl: &egl::DynamicInstance<egl::EGL1_4>,
        fallback_lib: Option<&libloading::Library>,
        name: &CStr,
    ) -> *const c_void {
        if let Ok(s) = name.to_str() {
            if let Some(fp) = egl.get_proc_address(s) {
                return fp as *const c_void;
            }
        }
        if let Some(lib) = fallback_lib {
            if let Ok(sym) = unsafe { lib.get::<*const c_void>(name.to_bytes_with_nul()) } {
                return *sym;
            }
        }
        std::ptr::null()
    }

    fn enumerate_headless_displays(egl: &egl::DynamicInstance<egl::EGL1_4>) -> Vec<egl::Display> {
        let mut displays = Vec::new();
        let get_platform_display: Option<EglGetPlatformDisplayExtFn> = egl
            .get_proc_address("eglGetPlatformDisplayEXT")
            .map(|fp| unsafe { std::mem::transmute(fp) });
        let query_devices: Option<EglQueryDevicesExtFn> = egl
            .get_proc_address("eglQueryDevicesEXT")
            .map(|fp| unsafe { std::mem::transmute(fp) });

        if let (Some(qd), Some(gpd)) = (query_devices, get_platform_display) {
            let mut devs: [*mut c_void; 16] = [std::ptr::null_mut(); 16];
            let mut count: egl::Int = 0;
            let ok = unsafe { qd(devs.len() as egl::Int, devs.as_mut_ptr(), &mut count) };
            if ok == egl::TRUE && count > 0 {
                let n = (count as usize).min(devs.len());
                for &dev in &devs[..n] {
                    if dev.is_null() {
                        continue;
                    }
                    let dpy_ptr = unsafe { gpd(EGL_PLATFORM_DEVICE_EXT, dev, std::ptr::null()) };
                    if dpy_ptr != egl::NO_DISPLAY {
                        displays.push(unsafe { egl::Display::from_ptr(dpy_ptr) });
                    }
                }
            }
        }

        if let Some(gpd) = get_platform_display {
            let dpy_ptr = unsafe {
                gpd(
                    EGL_PLATFORM_SURFACELESS_MESA,
                    egl::DEFAULT_DISPLAY,
                    std::ptr::null(),
                )
            };
            if dpy_ptr != egl::NO_DISPLAY {
                let dpy = unsafe { egl::Display::from_ptr(dpy_ptr) };
                if !displays.iter().any(|d| d.as_ptr() == dpy.as_ptr()) {
                    displays.push(dpy);
                }
            }
        }

        displays
    }

    fn try_create_on_display(
        egl: &egl::DynamicInstance<egl::EGL1_4>,
        display: egl::Display,
    ) -> Result<(egl::Context, Option<egl::Surface>, Option<libloading::Library>, String, skia_safe::gpu::DirectContext), String> {
        egl.initialize(display)
            .map_err(|e| format!("eglInitialize failed: {e}"))?;

        let api_attempts: &[(egl::Enum, egl::Int, &[egl::Int], &[&str])] = &[
            // Prefer Desktop OpenGL first (full Ganesh shader/format support on NVIDIA/AMD/Intel)
            (
                egl::OPENGL_API,
                egl::OPENGL_BIT,
                &[egl::NONE],
                DESKTOP_GL_FALLBACK_LIBS,
            ),
            // Fallback to OpenGL ES 3.0
            (
                egl::OPENGL_ES_API,
                egl::OPENGL_ES3_BIT,
                &[egl::CONTEXT_CLIENT_VERSION, 3, egl::NONE],
                GLES_FALLBACK_LIBS,
            ),
        ];

        let mut last_err = String::from("no usable OpenGL/GLES config");
        for &(api, renderable_bit, ctx_attribs, fallback_libs) in api_attempts {
            if egl.bind_api(api).is_err() {
                continue;
            }
            let pbuffer_cfg_attribs = [
                egl::SURFACE_TYPE,
                egl::PBUFFER_BIT,
                egl::RED_SIZE,
                8,
                egl::GREEN_SIZE,
                8,
                egl::BLUE_SIZE,
                8,
                egl::ALPHA_SIZE,
                8,
                egl::RENDERABLE_TYPE,
                renderable_bit,
                egl::NONE,
            ];
            let surfaceless_cfg_attribs = [
                egl::RED_SIZE,
                8,
                egl::GREEN_SIZE,
                8,
                egl::BLUE_SIZE,
                8,
                egl::ALPHA_SIZE,
                8,
                egl::RENDERABLE_TYPE,
                renderable_bit,
                egl::NONE,
            ];

            let config = match egl.choose_first_config(display, &pbuffer_cfg_attribs) {
                Ok(Some(c)) => c,
                _ => match egl.choose_first_config(display, &surfaceless_cfg_attribs) {
                    Ok(Some(c)) => c,
                    _ => continue,
                },
            };

            let Ok(context) = egl.create_context(display, config, None, ctx_attribs) else {
                continue;
            };

            // Try surfaceless binding first (EGL_KHR_surfaceless_context), falling back to a 1x1 Pbuffer
            let surface = if egl.make_current(display, None, None, Some(context)).is_ok() {
                None
            } else {
                let pbuf_attribs = [egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE];
                match egl.create_pbuffer_surface(display, config, &pbuf_attribs) {
                    Ok(surf) => {
                        if egl
                            .make_current(display, Some(surf), Some(surf), Some(context))
                            .is_err()
                        {
                            let _ = egl.destroy_surface(display, surf);
                            let _ = egl.destroy_context(display, context);
                            continue;
                        }
                        Some(surf)
                    }
                    Err(_) => {
                        let _ = egl.destroy_context(display, context);
                        continue;
                    }
                }
            };

            let gl_fallback_lib = load_first_library(fallback_libs);
            let gl_get_string_ptr = resolve_gl_proc(egl, gl_fallback_lib.as_ref(), c"glGetString");
            let renderer_name = if !gl_get_string_ptr.is_null() {
                let gl_get_string: GlGetStringFn = unsafe { std::mem::transmute(gl_get_string_ptr) };
                let ptr = unsafe { gl_get_string(GL_RENDERER) };
                if !ptr.is_null() {
                    unsafe { CStr::from_ptr(ptr as *const c_char) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            if is_software_gl_renderer(&renderer_name) {
                last_err = format!("rejected software GL renderer '{renderer_name}'");
                let _ = egl.make_current(display, None, None, None);
                let _ = egl.destroy_context(display, context);
                if let Some(surf) = surface {
                    let _ = egl.destroy_surface(display, surf);
                }
                continue;
            }

            let interface = skia_safe::gpu::gl::Interface::new_load_with_cstr(|name| {
                resolve_gl_proc(egl, gl_fallback_lib.as_ref(), name)
            });
            let Some(interface) = interface else {
                last_err = format!("Skia GL interface creation failed for '{renderer_name}'");
                let _ = egl.make_current(display, None, None, None);
                let _ = egl.destroy_context(display, context);
                if let Some(surf) = surface {
                    let _ = egl.destroy_surface(display, surf);
                }
                continue;
            };

            if let Some(direct_context) = skia_safe::gpu::ganesh::gl::direct_contexts::make_gl(interface, None) {
                return Ok((context, surface, gl_fallback_lib, renderer_name, direct_context));
            }

            last_err = format!("Skia make_gl failed for '{renderer_name}'");
            let _ = egl.make_current(display, None, None, None);
            let _ = egl.destroy_context(display, context);
            if let Some(surf) = surface {
                let _ = egl.destroy_surface(display, surf);
            }
        }

        let _ = egl.terminate(display);
        Err(last_err)
    }

    impl EglGpuContext {
        pub(crate) fn new() -> Result<Self, RenderError> {
            ensure_nvidia_glvnd_vendor_manifest();
            let mut errors: Vec<String> = Vec::new();

            for &lib_name in EGL_LIB_CANDIDATES {
                let egl = match unsafe {
                    egl::DynamicInstance::<egl::EGL1_4>::load_required_from_filename(lib_name)
                } {
                    Ok(inst) => inst,
                    Err(_) => continue,
                };

                let displays = enumerate_headless_displays(&egl);
                if displays.is_empty() {
                    errors.push(format!("{lib_name}: no headless EGL device display"));
                    continue;
                }

                for display in displays {
                    match try_create_on_display(&egl, display) {
                        Ok((context, surface, gl_fallback_lib, renderer_name, direct_context)) => {
                            return Ok(Self {
                                direct_context,
                                renderer_name,
                                display,
                                surface,
                                context,
                                _gl_fallback_lib: gl_fallback_lib,
                                egl,
                            });
                        }
                        Err(err) => errors.push(format!("{lib_name}: {err}")),
                    }
                }
            }

            let detail = if errors.is_empty() {
                "no EGL library found (headless CPU mode)".to_string()
            } else {
                errors.join("; ")
            };
            Err(RenderError::GpuUnavailable(detail))
        }

        pub(crate) fn renderer_name(&self) -> &str {
            &self.renderer_name
        }

        pub(crate) fn make_current(&self) {
            let _ = self
                .egl
                .make_current(self.display, self.surface, self.surface, Some(self.context));
        }

        pub(crate) fn create_surface(&mut self, width: u32, height: u32) -> Result<Surface, RenderError> {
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

        pub(crate) fn create_surface_f16(&mut self, width: u32, height: u32) -> Option<Surface> {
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

    pub(crate) fn probe_egl_headless() -> Option<(String, String)> {
        match EglGpuContext::new() {
            Ok(ctx) => {
                let name = ctx.renderer_name().to_string();
                let detail = format!("Headless EGL hardware GPU '{name}' available");
                drop(ctx);
                Some((name, detail))
            }
            Err(_) => None,
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux_impl::{probe_egl_headless, EglGpuContext};

#[cfg(test)]
mod tests {
    use super::is_software_gl_renderer;

    #[test]
    fn software_gl_renderer_filter_rejects_cpu_emulators_and_accepts_hardware_gpus() {
        assert!(is_software_gl_renderer(""));
        assert!(is_software_gl_renderer("llvmpipe (LLVM 17.0.6, 256 bits)"));
        assert!(is_software_gl_renderer("softpipe"));
        assert!(is_software_gl_renderer("Mesa OffScreen"));
        assert!(is_software_gl_renderer("Google SwiftShader"));
        assert!(!is_software_gl_renderer("Tesla T4/PCIe/SSE2"));
        assert!(!is_software_gl_renderer("NVIDIA L4/PCIe/SSE2"));
        assert!(!is_software_gl_renderer("AMD Radeon RX 7900 XTX"));
    }
}
