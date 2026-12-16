//! framex-engine: Dual-track CPU/GPU orchestrator, bounded-buffer overlapped pipeline,
//! true frameKey dedup, multi-output parallel encoding, CPU chunked lossless concat, and still/grid QC.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crossbeam_channel::bounded;
use framex_ir::*;
use framex_media::{
    concat_and_mux, convert_rgba_to_packed_yuv, init_ffmpeg_logging, mix_audio_tracks,
    packed_yuv_buffer_size, probe_media_capabilities, resolve_encoder, DirectYuvFormat,
    DirectYuvFrame, EncodedOutputInfo, HostMediaCapabilities, MediaError, MixedAudio,
    VideoDecoderPool, VideoStreamEncoder,
};
use framex_render::{
    compose_grid_png, encode_rgba_png, probe_gpu, ActiveBackend, AssetPool, DecodedVideoFrame,
    RenderError, RenderSession,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("validation failed with {} error(s)", .0.len())]
    Validation(Vec<Diagnostic>),
    #[error("render error: {0}")]
    Render(#[from] RenderError),
    #[error("media error: {0}")]
    Media(#[from] MediaError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("engine error: {0}")]
    Other(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostProbeReport {
    pub engine_version: String,
    pub protocol_version: u32,
    pub gpu_available: bool,
    pub gpu_backend: String,
    pub gpu_device: Option<String>,
    pub gpu_detail: String,
    pub media: HostMediaCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StillResult {
    pub output_path: String,
    pub frame: u32,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridResult {
    pub output_path: String,
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub backend: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub done: u32,
    pub total: u32,
    pub fps: f64,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderResult {
    pub scene_id: String,
    pub frames_rendered: u32,
    pub dedup_hits: u32,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub backend: String,
    pub fallback_reason: Option<String>,
    pub chunks: usize,
    pub workers: usize,
    pub elapsed_sec: f64,
    pub fps: f64,
    pub outputs: Vec<EncodedOutputInfo>,
}

pub fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub fn probe_host() -> HostProbeReport {
    init_ffmpeg_logging();
    let gpu = probe_gpu();
    let media = probe_media_capabilities();
    HostProbeReport {
        engine_version: engine_version().to_string(),
        protocol_version: PROTOCOL_VERSION,
        gpu_available: gpu.available,
        gpu_backend: gpu.backend.as_str().to_string(),
        gpu_device: gpu.device_name,
        gpu_detail: gpu.detail,
        media,
    }
}

pub fn validate_document(scene: &SceneDocument, check_files: bool) -> Vec<Diagnostic> {
    validate_scene(scene, check_files)
}

fn fetch_video_frames_for_eval(
    eval: &EvaluatedFrame,
    pool: &mut VideoDecoderPool,
) -> Result<HashMap<String, DecodedVideoFrame>, MediaError> {
    let reqs = collect_video_requests(eval);
    let mut map = HashMap::with_capacity(reqs.len());
    for (asset_id, t_sec, overflow) in reqs {
        if map.contains_key(&asset_id) {
            continue;
        }
        if let Some(df) = pool.fetch_frame(&asset_id, t_sec, overflow)? {
            map.insert(
                asset_id,
                DecodedVideoFrame {
                    width: df.width,
                    height: df.height,
                    rgba: df.rgba,
                },
            );
        }
    }
    Ok(map)
}

pub fn render_still(
    scene: &SceneDocument,
    frame: u32,
    scale: f64,
    backend: BackendPreference,
    output_path: &str,
) -> Result<StillResult, EngineError> {
    init_ffmpeg_logging();
    let t0 = Instant::now();
    let diags = validate_scene(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    if frame >= scene.total_frames {
        return Err(EngineError::Other(format!(
            "frame {frame} out of bounds [0, {})",
            scene.total_frames
        )));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(EngineError::Other(format!("invalid scale {scale}")));
    }

    let assets = AssetPool::load(scene, 256)?;
    let mut session = RenderSession::new(scene.width, scene.height, scale, backend, assets)?;
    let mut vpool = VideoDecoderPool::new(&scene.videos);
    let eval = evaluate_frame(scene, frame);
    let vframes = fetch_video_frames_for_eval(&eval, &mut vpool)?;
    let unpremul = scene.background.is_none();

    let png = session.render_and_consume(&eval, &vframes, unpremul, |rgba, w, h| {
        encode_rgba_png(rgba, w, h, unpremul)
    })??;

    let out = Path::new(output_path);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out, &png)?;

    Ok(StillResult {
        output_path: output_path.to_string(),
        frame,
        width: session.pixel_width(),
        height: session.pixel_height(),
        bytes: png.len() as u64,
        backend: session.active_backend().as_str().to_string(),
        fallback_reason: session.fallback_reason().map(String::from),
        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn render_grid(
    scene: &SceneDocument,
    frames: &[u32],
    cols: u32,
    tile_width: Option<u32>,
    tile_height: Option<u32>,
    padding: u32,
    background: ColorRgba,
    backend: BackendPreference,
    output_path: &str,
) -> Result<GridResult, EngineError> {
    init_ffmpeg_logging();
    let t0 = Instant::now();
    let diags = validate_scene(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }
    if frames.is_empty() {
        return Err(EngineError::Other("grid frames list cannot be empty".into()));
    }
    for &f in frames {
        if f >= scene.total_frames {
            return Err(EngineError::Other(format!(
                "grid frame {f} out of bounds [0, {})",
                scene.total_frames
            )));
        }
    }

    let tw = tile_width.unwrap_or((scene.width / 2).max(1));
    let scale = (tw as f64) / (scene.width as f64);
    let th = tile_height.unwrap_or(((scene.height as f64) * scale).round().max(1.0) as u32);
    let assets = AssetPool::load(scene, 256)?;

    // Parallel CPU tile rendering when CPU or auto-parallel is preferred and count >= 4; otherwise sequential on GPU
    let used_backend = if backend == BackendPreference::Gpu {
        ActiveBackend::Metal // will report actual session backend below
    } else {
        ActiveBackend::Cpu
    };
    let _ = used_backend;

    let (tiles, actual_backend): (Vec<(u32, Vec<u8>)>, String) = if backend == BackendPreference::Gpu {
        let mut session = RenderSession::new(scene.width, scene.height, scale, backend, assets)?;
        let mut vpool = VideoDecoderPool::new(&scene.videos);
        let bname = session.active_backend().as_str().to_string();
        let mut tiles = Vec::with_capacity(frames.len());
        for &f in frames {
            let eval = evaluate_frame(scene, f);
            let vframes = fetch_video_frames_for_eval(&eval, &mut vpool)?;
            let rgba = session.render_to_rgba(&eval, &vframes, false)?;
            tiles.push((f, rgba));
        }
        (tiles, bname)
    } else {
        let results: Result<Vec<(u32, Vec<u8>)>, EngineError> = frames
            .par_iter()
            .map(|&f| {
                let mut session =
                    RenderSession::new(scene.width, scene.height, scale, BackendPreference::Cpu, assets.clone())?;
                let mut vpool = VideoDecoderPool::new(&scene.videos);
                let eval = evaluate_frame(scene, f);
                let vframes = fetch_video_frames_for_eval(&eval, &mut vpool)?;
                let rgba = session.render_to_rgba(&eval, &vframes, false)?;
                Ok((f, rgba))
            })
            .collect();
        (results?, ActiveBackend::Cpu.as_str().to_string())
    };

    let (png, gw, gh) = compose_grid_png(&tiles, tw, th, cols, padding, background)?;
    let out = Path::new(output_path);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out, &png)?;

    Ok(GridResult {
        output_path: output_path.to_string(),
        frames: frames.len(),
        width: gw,
        height: gh,
        bytes: png.len() as u64,
        backend: actual_backend,
        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    })
}

fn build_dedup_plan(scene: &SceneDocument, start: u32, count: u32) -> (Vec<bool>, u32) {
    let mut is_dedup = vec![false; count as usize];
    let mut hits = 0u32;
    if let Some(keys) = &scene.frame_keys {
        let mut prev: Option<&str> = None;
        for i in 0..count {
            let cur = keys[(start + i) as usize].as_deref();
            if i > 0 && cur.is_some() && cur == prev {
                is_dedup[i as usize] = true;
                hits += 1;
            }
            prev = cur;
        }
    }
    (is_dedup, hits)
}

fn choose_default_workers(cpu_cores: usize, any_hw_encoder: bool) -> usize {
    if any_hw_encoder {
        if cpu_cores <= 2 {
            cpu_cores.max(2)
        } else {
            (cpu_cores / 2).clamp(2, 4)
        }
    } else {
        cpu_cores.clamp(1, 16)
    }
}

/// Balances multi-chunk CPU thread budget so total Skia workers + x264 encoder threads stay near `cpu_cores`
/// instead of oversubscribing L3 cache on headless Linux/Windows servers.
fn choose_chunk_thread_budget(
    cpu_cores: usize,
    requested_workers: Option<usize>,
    effective_chunks: usize,
) -> (usize, i32) {
    let cores_per_chunk = ((cpu_cores + effective_chunks - 1) / effective_chunks).max(2);
    let workers_per_chunk = match requested_workers {
        Some(w) => (w / effective_chunks).max(1),
        None => (cores_per_chunk / 2).clamp(1, 3),
    };
    let threads_per_chunk = cores_per_chunk as i32;
    (workers_per_chunk, threads_per_chunk)
}

/// Partitions `[start_frame, start_frame + frame_count)` into `effective_chunks` contiguous ranges balanced by
/// render weight (unique frames = 10, dedup frames = 1) and aligned onto unique keyframes so clustered `frameKey`
/// holds (e.g. static intro/outro/slides) speed up wall-clock rendering instead of skewing one chunk.
fn partition_chunks_weighted(
    is_dedup: &[bool],
    start_frame: u32,
    effective_chunks: usize,
) -> Vec<(usize, u32, u32)> {
    let n = is_dedup.len();
    if effective_chunks <= 1 || n <= 1 {
        return vec![(0, start_frame, n as u32)];
    }

    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0u64);
    for &dedup in is_dedup {
        let w = if dedup { 1u64 } else { 10u64 };
        prefix.push(prefix[prefix.len() - 1] + w);
    }
    let total_w = prefix[n];
    let min_chunk = (n / effective_chunks).min(15).max(1);

    let mut ranges = Vec::with_capacity(effective_chunks);
    let mut cursor = 0usize;
    for c in 0..effective_chunks {
        if c == effective_chunks - 1 {
            ranges.push((c, start_frame + (cursor as u32), (n - cursor) as u32));
            break;
        }
        let rem = effective_chunks - 1 - c;
        let lo = cursor + min_chunk;
        let hi = n - rem * min_chunk;
        let target_w = total_w * ((c + 1) as u64) / (effective_chunks as u64);

        let mut cut = lo;
        let mut best_diff = prefix[lo].abs_diff(target_w);
        for cand in (lo + 1)..=hi {
            let diff = prefix[cand].abs_diff(target_w);
            if diff < best_diff {
                best_diff = diff;
                cut = cand;
            }
        }

        // Avoid cutting in the middle of a dedup run so the next chunk begins on a real rendered keyframe
        // and preserves the maximum number of dedup hits.
        if is_dedup[cut] {
            let mut snapped: Option<(u64, usize)> = None;
            let max_step = (cut - lo).max(hi - cut);
            for d in 1..=max_step {
                if cut + d <= hi && !is_dedup[cut + d] {
                    let cand = cut + d;
                    let diff = prefix[cand].abs_diff(target_w);
                    if snapped.map(|s| diff < s.0).unwrap_or(true) {
                        snapped = Some((diff, cand));
                    }
                }
                if cut >= lo + d && !is_dedup[cut - d] {
                    let cand = cut - d;
                    let diff = prefix[cand].abs_diff(target_w);
                    if snapped.map(|s| diff < s.0).unwrap_or(true) {
                        snapped = Some((diff, cand));
                    }
                }
                if snapped.is_some() {
                    break;
                }
            }
            if let Some((_, cand)) = snapped {
                cut = cand;
            }
        }

        ranges.push((c, start_frame + (cursor as u32), (cut - cursor) as u32));
        cursor = cut;
    }
    ranges
}

pub fn render_video<F>(
    scene: &SceneDocument,
    options: &RenderOptions,
    on_progress: Option<F>,
) -> Result<RenderResult, EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    init_ffmpeg_logging();
    let t0 = Instant::now();

    let mut diags = validate_scene(scene, true);
    diags.extend(validate_render_options(scene, options));
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }

    let start_frame = options.start_frame.unwrap_or(0);
    let end_frame = options.end_frame.unwrap_or(scene.total_frames - 1);
    let frame_count = end_frame - start_frame + 1;
    let pixel_w = ((scene.width as f64) * options.scale).round() as u32;
    let pixel_h = ((scene.height as f64) * options.scale).round() as u32;
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let assets = AssetPool::load(scene, options.cache_budget_mb.unwrap_or(512))?;

    // Mix all effective audio tracks once for the full range
    let mixed_audio: Option<MixedAudio> = if options.muted {
        None
    } else {
        let eff_tracks = collect_effective_audio_tracks(scene);
        let sr = options
            .outputs
            .first()
            .and_then(|o| o.audio_sample_rate)
            .unwrap_or(48000);
        mix_audio_tracks(&eff_tracks, scene.fps, start_frame, frame_count, sr)?
    };

    // Determine whether any output uses hardware acceleration
    let any_hw_encoder = options.outputs.iter().any(|o| {
        resolve_encoder(o.codec, &o.encoder, o.alpha)
            .map(|r| r.is_hardware)
            .unwrap_or(false)
    });

    // Decide chunking:
    // - Explicit chunks >= 2 always honored (clamped to min 15 frames/chunk)
    // - Auto chunks for pure-CPU software encoding on >= 4 cores & >= 60 frames (scales linearly on headless servers!)
    let requested_chunks = match options.chunks {
        Some(c) => c.max(1),
        None => {
            if !any_hw_encoder && frame_count >= 60 && cpu_cores >= 4 {
                // Empirically tuned: 4 cores/chunk keeps each x264 encoder saturated without oversubscription
                // (8 cores -> 2 chunks, 16 cores -> 4 chunks, 32 cores -> 8 chunks)
                (cpu_cores / 4).min((frame_count as usize) / 30).clamp(2, 8)
            } else {
                1
            }
        }
    };
    let effective_chunks = requested_chunks.min(((frame_count as usize) / 15).max(1));

    // Optimal worker count:
    // - On hardware-encoded hosts, keep 2..=4 render workers so even 2-vCPU cloud GPU nodes
    //   overlap Skia rendering + SIMD YUV conversion against NVENC/VideoToolbox without saturating memory bandwidth.
    let default_workers = choose_default_workers(cpu_cores, any_hw_encoder);
    let total_workers = options.workers.unwrap_or(default_workers).max(1);

    let on_prog_ref = on_progress.as_ref();

    let (outputs, dedup_hits, active_backend, fallback_reason) = if effective_chunks == 1 {
        let (outs, hits, b, fb) = render_single_slice(
            scene,
            &assets,
            &options.outputs,
            options.scale,
            start_frame,
            frame_count,
            options.backend,
            total_workers,
            0, // auto FFmpeg threads for single slice
            true,
            mixed_audio.as_ref(),
            false,
            t0,
            on_prog_ref,
        )?;
        (outs, hits, b, fb)
    } else {
        // Multi-chunk parallel encoding + lossless packet concat + continuous audio mux
        let tmp = tempdir()?;
        let (global_dedup, _) = build_dedup_plan(scene, start_frame, frame_count);
        let ranges = partition_chunks_weighted(&global_dedup, start_frame, effective_chunks);

        let (workers_per_chunk, threads_per_chunk) =
            choose_chunk_thread_budget(cpu_cores, options.workers, effective_chunks);
        let global_done = Arc::new(AtomicU32::new(0));
        let chunk_frame_counts: Vec<u32> = ranges.iter().map(|r| r.2).collect();

        // Prepare temporary chunk output paths [output_idx][chunk_idx]
        let mut chunk_paths_by_output: Vec<Vec<PathBuf>> =
            vec![vec![PathBuf::new(); effective_chunks]; options.outputs.len()];
        let mut chunk_specs: Vec<Vec<OutputSpec>> = Vec::with_capacity(effective_chunks);
        for c in 0..effective_chunks {
            let mut specs_c = Vec::with_capacity(options.outputs.len());
            for (o_idx, out) in options.outputs.iter().enumerate() {
                let ext = Path::new(&out.output_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("mp4");
                let cp = tmp.path().join(format!("o{o_idx}_c{c:03}.{ext}"));
                chunk_paths_by_output[o_idx][c] = cp.clone();
                let mut cloned = out.clone();
                cloned.output_path = cp.to_string_lossy().into_owned();
                specs_c.push(cloned);
            }
            chunk_specs.push(specs_c);
        }

        let slice_results: Result<Vec<(Vec<EncodedOutputInfo>, u32, String, Option<String>)>, EngineError> =
            ranges
                .par_iter()
                .map(|&(c, s, len)| {
                    let gd = global_done.clone();
                    let prev_local = AtomicU32::new(0);
                    let cb = |ev: ProgressEvent| {
                        let old = prev_local.swap(ev.done, Ordering::Relaxed);
                        let delta = ev.done.saturating_sub(old);
                        let sum = gd.fetch_add(delta, Ordering::Relaxed) + delta;
                        if let Some(f) = on_prog_ref {
                            let dt = t0.elapsed().as_secs_f64().max(0.001);
                            f(ProgressEvent {
                                done: sum.min(frame_count),
                                total: frame_count,
                                fps: (sum as f64) / dt,
                                backend: ev.backend,
                            });
                        }
                    };
                    render_single_slice(
                        scene,
                        &assets,
                        &chunk_specs[c],
                        options.scale,
                        s,
                        len,
                        options.backend,
                        workers_per_chunk,
                        threads_per_chunk,
                        false, // skip +faststart on temp chunks!
                        None,  // mute temp chunks; mux continuous audio in concat pass
                        true,  // VideoToolbox frames_before/after hints
                        t0,
                        Some(&cb),
                    )
                })
                .collect();

        let slices = slice_results?;
        let total_hits: u32 = slices.iter().map(|s| s.1).sum();
        let backend_name = slices[0].2.clone();
        let fb = slices.iter().find_map(|s| s.3.clone());

        // Lossless packet concat + continuous audio mux per output in parallel
        let final_outputs: Result<Vec<EncodedOutputInfo>, EngineError> = options
            .outputs
            .par_iter()
            .enumerate()
            .map(|(o_idx, out)| {
                let bytes = concat_and_mux(
                    &chunk_paths_by_output[o_idx],
                    Path::new(&out.output_path),
                    out,
                    mixed_audio.as_ref(),
                    scene.fps,
                    &chunk_frame_counts,
                )?;
                let sample_info = &slices[0].0[o_idx];
                Ok(EncodedOutputInfo {
                    output_path: out.output_path.clone(),
                    encoder: sample_info.encoder.clone(),
                    is_hardware: sample_info.is_hardware,
                    width: sample_info.width,
                    height: sample_info.height,
                    bytes,
                    alpha: out.alpha,
                })
            })
            .collect();

        (final_outputs?, total_hits, backend_name, fb)
    };

    let elapsed = t0.elapsed().as_secs_f64();
    Ok(RenderResult {
        scene_id: scene.id.clone(),
        frames_rendered: frame_count,
        dedup_hits,
        pixel_width: pixel_w,
        pixel_height: pixel_h,
        backend: active_backend,
        fallback_reason,
        chunks: effective_chunks,
        workers: total_workers,
        elapsed_sec: (elapsed * 100.0).round() / 100.0,
        fps: (((frame_count as f64) / elapsed.max(0.001)) * 100.0).round() / 100.0,
        outputs,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_single_slice<F>(
    scene: &SceneDocument,
    assets: &Arc<AssetPool>,
    outputs: &[OutputSpec],
    scale: f64,
    start_frame: u32,
    frame_count: u32,
    backend_pref: BackendPreference,
    workers: usize,
    ffmpeg_threads: i32,
    faststart: bool,
    audio: Option<&MixedAudio>,
    chunk_boundary_hints: bool,
    t0: Instant,
    on_progress: Option<&F>,
) -> Result<(Vec<EncodedOutputInfo>, u32, String, Option<String>), EngineError>
where
    F: Fn(ProgressEvent) + Send + Sync,
{
    let (is_dedup, dedup_hits) = build_dedup_plan(scene, start_frame, frame_count);
    let needs_unpremul = outputs.iter().any(|o| o.alpha);
    let pixel_w = ((scene.width as f64) * scale).round() as u32;
    let pixel_h = ((scene.height as f64) * scale).round() as u32;

    // Open all output encoders for this slice
    let mut encoders: Vec<VideoStreamEncoder> = outputs
        .iter()
        .map(|spec| {
            VideoStreamEncoder::open(
                spec,
                pixel_w,
                pixel_h,
                scene.fps,
                ffmpeg_threads,
                faststart,
                audio.is_some(),
                chunk_boundary_hints,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let render_offsets: Vec<u32> = (0..frame_count).filter(|&i| !is_dedup[i as usize]).collect();

    // Determine whether we'll try GPU or CPU so we choose optimal thread topology without sending !Send SkSurface across threads.
    let will_try_gpu = backend_pref != BackendPreference::Cpu && probe_gpu().available;
    // Always overlap render producer(s) with encoder consumer once there are >= 6 unique frames,
    // even when workers == 1 (hides x264/NVENC/VideoToolbox latency behind Skia rendering).
    let use_overlapped = render_offsets.len() >= 6;

    let (active_backend_str, fallback_reason) = if !use_overlapped {
        let mut session =
            RenderSession::new(scene.width, scene.height, scale, backend_pref, assets.clone())?;
        let active_backend_str = session.active_backend().as_str().to_string();
        let fallback_reason = session.fallback_reason().map(String::from);
        let mut vpool = VideoDecoderPool::new(&scene.videos);
        for i in 0..frame_count {
            if is_dedup[i as usize] {
                for enc in &mut encoders {
                    enc.repeat_last_frame(i as i64)?;
                }
            } else {
                let eval = evaluate_frame(scene, start_frame + i);
                let vframes = fetch_video_frames_for_eval(&eval, &mut vpool)?;
                let enc_res: Result<(), MediaError> = session.render_and_consume(
                    &eval,
                    &vframes,
                    needs_unpremul,
                    |rgba, w, h| {
                        if encoders.len() == 1 {
                            encoders[0].encode_rgba(i as i64, rgba, w, h)
                        } else {
                            encoders
                                .par_iter_mut()
                                .try_for_each(|enc| enc.encode_rgba(i as i64, rgba, w, h))
                        }
                    },
                )?;
                enc_res?;
            }
            if let Some(cb) = on_progress {
                if (i + 1) % 15 == 0 || i + 1 == frame_count {
                    let dt = t0.elapsed().as_secs_f64().max(0.001);
                    cb(ProgressEvent {
                        done: i + 1,
                        total: frame_count,
                        fps: ((i + 1) as f64) / dt,
                        backend: active_backend_str.clone(),
                    });
                }
            }
        }
        (active_backend_str, fallback_reason)
    } else {
        enum FrameSlot {
            /// True zero-copy path: Worker writes SIMD NV12/YUV420P straight into aligned FFmpeg `AVFrame`
            /// planes and consumer calls `avcodec_send_frame` with ZERO intermediate memcpy.
            DirectFrame(DirectYuvFrame),
            /// Compact packed YUV or RGBA byte buffer (used for multi-output, crop, scale, or alpha).
            Bytes(Vec<u8>),
        }

        // Overlapped Producer(s) -> Recycled Pool -> Ordered Encoder Consumer.
        // Each producer constructs its own thread-affine RenderSession (Metal/Vulkan GPU or CPU).
        let producer_count = if will_try_gpu {
            1
        } else {
            workers.min(render_offsets.len()).max(1)
        };

        // Direct in-worker SIMD YUV fast path:
        // - Single 1:1 non-alpha 4:2:0 output: TRUE ZERO-COPY `DirectYuvFrame` ring pool (0 memcpy!)
        // - Multi-output sharing the same 4:2:0 format: packed YUV byte buffer (62.5% smaller than RGBA)
        let direct_yuv_fmt: Option<DirectYuvFormat> = if !needs_unpremul && !encoders.is_empty() {
            encoders[0]
                .direct_yuv_format(pixel_w, pixel_h)
                .filter(|&fmt0| {
                    encoders
                        .iter()
                        .skip(1)
                        .all(|e| e.direct_yuv_format(pixel_w, pixel_h) == Some(fmt0))
                })
        } else {
            None
        };
        let use_zero_copy_avframe = encoders.len() == 1 && direct_yuv_fmt.is_some();

        let frame_bytes = if direct_yuv_fmt.is_some() {
            packed_yuv_buffer_size(pixel_w, pixel_h)
        } else {
            (pixel_w as usize) * (pixel_h as usize) * 4
        };
        let pool_size = (producer_count * 2 + 4).min(12);

        let (free_tx, free_rx) = bounded::<FrameSlot>(pool_size);
        let (done_tx, done_rx) = bounded::<Result<(u32, FrameSlot), EngineError>>(pool_size);
        for _ in 0..pool_size {
            let slot = if use_zero_copy_avframe {
                FrameSlot::DirectFrame(DirectYuvFrame::new(
                    pixel_w,
                    pixel_h,
                    direct_yuv_fmt.unwrap(),
                )?)
            } else {
                FrameSlot::Bytes(vec![0u8; frame_bytes])
            };
            let _ = free_tx.send(slot);
        }

        let next_idx = AtomicU32::new(0);
        let aborted = AtomicBool::new(false);
        let reported_backend: Mutex<Option<(String, Option<String>)>> = Mutex::new(None);

        let consumer_result: Result<(), EngineError> = std::thread::scope(|scope| {
            for p_idx in 0..producer_count {
                let free_rx = free_rx.clone();
                let done_tx = done_tx.clone();
                let assets = assets.clone();
                let next_idx = &next_idx;
                let aborted = &aborted;
                let render_offsets = &render_offsets;
                let reported_backend = &reported_backend;

                scope.spawn(move || {
                    let pref = if p_idx == 0 {
                        backend_pref
                    } else {
                        BackendPreference::Cpu
                    };
                    let mut session = match RenderSession::new(
                        scene.width,
                        scene.height,
                        scale,
                        pref,
                        assets.clone(),
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            aborted.store(true, Ordering::Relaxed);
                            let _ = done_tx.send(Err(e.into()));
                            return;
                        }
                    };
                    if p_idx == 0 {
                        *reported_backend.lock().unwrap() = Some((
                            session.active_backend().as_str().to_string(),
                            session.fallback_reason().map(String::from),
                        ));
                    }
                    let mut vpool = VideoDecoderPool::new(&scene.videos);

                    while !aborted.load(Ordering::Relaxed) {
                        let k = next_idx.fetch_add(1, Ordering::Relaxed) as usize;
                        if k >= render_offsets.len() {
                            break;
                        }
                        let offset = render_offsets[k];
                        let Ok(mut slot) = free_rx.recv() else {
                            break;
                        };
                        let eval = evaluate_frame(scene, start_frame + offset);
                        let vframes = match fetch_video_frames_for_eval(&eval, &mut vpool) {
                            Ok(v) => v,
                            Err(e) => {
                                aborted.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                        };
                        let render_res: Result<Result<(), MediaError>, RenderError> =
                            session.render_and_consume(&eval, &vframes, needs_unpremul, |px, w, h| {
                                match &mut slot {
                                    FrameSlot::DirectFrame(frame) => frame.fill_from_rgba(px, w, h),
                                    FrameSlot::Bytes(buf) => {
                                        if let Some(yuv_fmt) = direct_yuv_fmt {
                                            convert_rgba_to_packed_yuv(px, w, h, yuv_fmt, buf)
                                        } else {
                                            buf.copy_from_slice(px);
                                            Ok(())
                                        }
                                    }
                                }
                            });
                        match render_res {
                            Ok(Ok(())) => {
                                if done_tx.send(Ok((offset, slot))).is_err() {
                                    break;
                                }
                            }
                            Ok(Err(e)) => {
                                aborted.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                            Err(e) => {
                                aborted.store(true, Ordering::Relaxed);
                                let _ = done_tx.send(Err(e.into()));
                                break;
                            }
                        }
                    }
                });
            }
            drop(done_tx);

            let mut pending: BTreeMap<u32, FrameSlot> = BTreeMap::new();
            let mut next_write: u32 = 0;

            while next_write < frame_count {
                match done_rx.recv() {
                    Ok(Ok((offset, slot))) => {
                        pending.insert(offset, slot);
                        while let Some(mut slot) = pending.remove(&next_write) {
                            let enc_res: Result<(), MediaError> = match &mut slot {
                                FrameSlot::DirectFrame(frame) => {
                                    encoders[0].encode_direct_frame(next_write as i64, frame)
                                }
                                FrameSlot::Bytes(buf) => {
                                    if direct_yuv_fmt.is_some() {
                                        if encoders.len() == 1 {
                                            encoders[0].encode_prebuilt_yuv(next_write as i64, buf)
                                        } else {
                                            encoders
                                                .par_iter_mut()
                                                .try_for_each(|enc| enc.encode_prebuilt_yuv(next_write as i64, buf))
                                        }
                                    } else if encoders.len() == 1 {
                                        encoders[0].encode_rgba(next_write as i64, buf, pixel_w, pixel_h)
                                    } else {
                                        encoders
                                            .par_iter_mut()
                                            .try_for_each(|enc| enc.encode_rgba(next_write as i64, buf, pixel_w, pixel_h))
                                    }
                                }
                            };
                            let _ = free_tx.send(slot);
                            if let Err(e) = enc_res {
                                aborted.store(true, Ordering::Relaxed);
                                return Err(e.into());
                            }
                            next_write += 1;

                            while next_write < frame_count && is_dedup[next_write as usize] {
                                let rep_res: Result<(), MediaError> = if encoders.len() == 1 {
                                    encoders[0].repeat_last_frame(next_write as i64)
                                } else {
                                    encoders
                                        .par_iter_mut()
                                        .try_for_each(|enc| enc.repeat_last_frame(next_write as i64))
                                };
                                if let Err(e) = rep_res {
                                    aborted.store(true, Ordering::Relaxed);
                                    return Err(e.into());
                                }
                                next_write += 1;
                            }

                            if let Some(cb) = on_progress {
                                if next_write % 15 == 0 || next_write == frame_count {
                                    let b = reported_backend
                                        .lock()
                                        .unwrap()
                                        .as_ref()
                                        .map(|x| x.0.clone())
                                        .unwrap_or_else(|| "cpu".to_string());
                                    let dt = t0.elapsed().as_secs_f64().max(0.001);
                                    cb(ProgressEvent {
                                        done: next_write,
                                        total: frame_count,
                                        fps: (next_write as f64) / dt,
                                        backend: b,
                                    });
                                }
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        aborted.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                    Err(_) => {
                        return Err(EngineError::Other(
                            "render producer channel closed before all frames completed".into(),
                        ));
                    }
                }
            }
            Ok(())
        });

        consumer_result?;
        reported_backend
            .into_inner()
            .unwrap()
            .unwrap_or_else(|| ("cpu".to_string(), None))
    };

    let infos: Result<Vec<EncodedOutputInfo>, MediaError> = encoders
        .into_iter()
        .map(|enc| enc.finish(audio))
        .collect();

    Ok((infos?, dedup_hits, active_backend_str, fallback_reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn make_test_scene(video_asset: Option<VideoAsset>, transparent: bool) -> SceneDocument {
        let mut layers = vec![LayerNode {
            id: "moving-card".into(),
            from: 0,
            duration: 30,
            visible: true,
            cache_key: None,
            transform: TransformSpec {
                x: AnimatedNumber::Interpolate {
                    input_range: vec![0.0, 20.0],
                    output_range: vec![20.0, 140.0],
                    easing: Easing::ExpoOut,
                    extrapolate_left: Extrapolation::Clamp,
                    extrapolate_right: Extrapolation::Clamp,
                },
                y: AnimatedNumber::constant(40.0),
                ..Default::default()
            },
            blend_mode: BlendMode::SrcOver,
            filter: None,
            clip: None,
            kind: LayerKind::Rect {
                width: AnimatedNumber::constant(120.0),
                height: AnimatedNumber::constant(90.0),
                radius: AnimatedNumber::constant(16.0),
                fill: Some(PaintFill::Solid {
                    color: AnimatedColor::solid(ColorRgba::new(56, 189, 248, 255)),
                }),
                stroke: None,
            },
        }];

        let mut videos = vec![];
        if let Some(va) = video_asset {
            videos.push(va.clone());
            layers.insert(
                0,
                LayerNode {
                    id: "pip-video".into(),
                    from: 0,
                    duration: 30,
                    visible: true,
                    cache_key: None,
                    transform: TransformSpec {
                        x: AnimatedNumber::constant(10.0),
                        y: AnimatedNumber::constant(10.0),
                        ..Default::default()
                    },
                    blend_mode: BlendMode::SrcOver,
                    filter: None,
                    clip: None,
                    kind: LayerKind::Video {
                        asset_id: va.id,
                        width: AnimatedNumber::constant(160.0),
                        height: AnimatedNumber::constant(90.0),
                        fit: FitMode::Cover,
                        radius: AnimatedNumber::constant(12.0),
                        trim_start_sec: 0.0,
                        playback_rate: 1.0,
                        overflow: VideoOverflow::Hold,
                        include_audio: false,
                        audio_volume: 1.0,
                    },
                },
            );
        }

        // Last 10 frames hold constant -> 9 dedup hits
        let mut frame_keys: Vec<Option<String>> = vec![None; 30];
        for f in 20..30 {
            frame_keys[f] = Some("hold".into());
        }

        SceneDocument {
            id: "engine-e2e".into(),
            width: 320,
            height: 180,
            fps: 30.0,
            total_frames: 30,
            background: if transparent {
                None
            } else {
                Some(ColorRgba::new(10, 15, 28, 255))
            },
            fonts: vec![],
            images: vec![],
            videos,
            audio_tracks: vec![],
            frame_keys: Some(frame_keys),
            layers,
        }
    }

    #[test]
    fn end_to_end_multi_output_alpha_nested_video_chunked_cpu_and_gpu() {
        let dir = tempdir().unwrap();

        // 1. Render a source clip first (CPU chunked = 2)
        let base_scene = make_test_scene(None, false);
        let src_mp4 = dir.path().join("source.mp4");
        let res1 = render_video::<fn(ProgressEvent)>(
            &base_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Cpu,
                workers: Some(2),
                chunks: Some(2),
                muted: true,
                cache_budget_mb: Some(64),
                outputs: vec![OutputSpec {
                    output_path: src_mp4.to_string_lossy().into(),
                    codec: VideoCodec::H264,
                    encoder: EncoderPreference::Software,
                    alpha: false,
                    width: None,
                    height: None,
                    crop: None,
                    bitrate: Some(2_000_000),
                    crf: None,
                    gop: Some(15),
                    preset: Some("ultrafast".into()),
                    audio_bitrate: None,
                    audio_sample_rate: None,
                }],
            },
            None,
        )
        .unwrap();
        assert_eq!(res1.chunks, 2);
        assert_eq!(res1.frames_rendered, 30);
        assert_eq!(res1.dedup_hits, 9);
        assert_eq!(res1.backend, "cpu");

        // 2. Embed `source.mp4` as nested Video layer + output BOTH cropped H.264 AND transparent WebM VP9 in one pass!
        let pip_scene = make_test_scene(
            Some(VideoAsset {
                id: "bgclip".into(),
                path: src_mp4.to_string_lossy().into(),
            }),
            true,
        );
        let grid_png = dir.path().join("grid.png");
        let gres = render_grid(
            &pip_scene,
            &[0, 10, 20, 29],
            2,
            None,
            None,
            12,
            ColorRgba::new(20, 20, 20, 255),
            BackendPreference::Auto,
            grid_png.to_str().unwrap(),
        )
        .unwrap();
        assert_eq!(gres.frames, 4);
        assert!(gres.bytes > 2000);

        let main_mp4 = dir.path().join("pip_main.mp4");
        let crop_mp4 = dir.path().join("pip_square.mp4");
        let alpha_webm = dir.path().join("pip_alpha.webm");
        let res2 = render_video::<fn(ProgressEvent)>(
            &pip_scene,
            &RenderOptions {
                scale: 1.0,
                start_frame: None,
                end_frame: None,
                backend: BackendPreference::Auto,
                workers: Some(2),
                chunks: Some(1),
                muted: true,
                cache_budget_mb: Some(64),
                outputs: vec![
                    OutputSpec {
                        output_path: main_mp4.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Auto,
                        alpha: false,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: Some(2_000_000),
                        crf: None,
                        gop: Some(15),
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: crop_mp4.to_string_lossy().into(),
                        codec: VideoCodec::H264,
                        encoder: EncoderPreference::Software,
                        alpha: false,
                        width: Some(160),
                        height: Some(160),
                        crop: Some(CropSpec { x: 70, y: 0, width: 180, height: 180 }),
                        bitrate: Some(1_500_000),
                        crf: None,
                        gop: Some(15),
                        preset: Some("ultrafast".into()),
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                    OutputSpec {
                        output_path: alpha_webm.to_string_lossy().into(),
                        codec: VideoCodec::Vp9,
                        encoder: EncoderPreference::Software,
                        alpha: true,
                        width: None,
                        height: None,
                        crop: None,
                        bitrate: Some(1_500_000),
                        crf: None,
                        gop: Some(15),
                        preset: None,
                        audio_bitrate: None,
                        audio_sample_rate: None,
                    },
                ],
            },
            None,
        )
        .unwrap();

        assert_eq!(res2.outputs.len(), 3);
        assert_eq!(res2.dedup_hits, 9);
        #[cfg(target_os = "macos")]
        assert_eq!(res2.backend, "metal", "macOS Auto should select Metal GPU");

        let probe_sq = Command::new("ffprobe")
            .args(["-v", "error", "-show_entries", "stream=width,height,codec_name", "-of", "compact", crop_mp4.to_str().unwrap()])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&probe_sq.stdout);
        assert!(s.contains("width=160|height=160"), "square probe={s}");
    }

    #[test]
    fn default_worker_scheduler_overlaps_low_core_gpu_nodes() {
        assert_eq!(choose_default_workers(2, true), 2);
        assert_eq!(choose_default_workers(4, true), 2);
        assert_eq!(choose_default_workers(8, true), 4);
        assert_eq!(choose_default_workers(12, true), 4);
        assert_eq!(choose_default_workers(8, false), 8);
        assert_eq!(choose_default_workers(32, false), 16);

        let report = probe_host();
        assert!(!report.engine_version.is_empty());
        assert_eq!(report.protocol_version, PROTOCOL_VERSION);
        #[cfg(target_os = "macos")]
        assert!(
            report.media.available_hardware_decoders.iter().any(|d| d == "videotoolbox"),
            "expected videotoolbox hw decoder on macOS, got {:?}",
            report.media.available_hardware_decoders
        );

        // Verify weighted chunk partitioning balances clustered dedup holds (e.g. 20% static outro)
        let mut dedup_180 = vec![false; 180];
        for i in 145..180 {
            dedup_180[i] = true;
        }
        let ranges = partition_chunks_weighted(&dedup_180, 0, 2);
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].1, 0);
        assert_eq!(ranges[0].2 + ranges[1].2, 180);
        // Chunk 0 must take fewer total frames (< 82) so unique frames are balanced (~74 vs ~71)
        assert!(
            ranges[0].2 <= 80 && ranges[0].2 >= 68,
            "expected balanced unique-frame split near 74, got {:?}",
            ranges
        );
        // Chunk 1 must start on a unique keyframe, never inside the dedup run
        assert!(!dedup_180[ranges[1].1 as usize]);

        // Verify chunk thread budget avoids 18-thread oversubscription on 8-core hosts
        let (w_per_chunk, t_per_chunk) = choose_chunk_thread_budget(8, None, 2);
        assert_eq!(w_per_chunk, 2);
        assert_eq!(t_per_chunk, 4);
    }
}
