//! framex-runtime: Private SDK-only runtime binary.
//! Rejects raw CLI invocation; supports:
//! - `--sdk-ipc`: single framed MessagePack (`FRMX` + protocol_version) request on stdin -> NDJSON on stdout.
//! - `--sdk-session`: persistent multi-request daemon reading `[u32 be len][FRMX payload]` frames on stdin
//!   and reusing warmed `SessionAssetCache` + GPU probe state across Agent `validate -> still -> grid -> render` calls.

use std::io::{self, BufReader, Read, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use framex_engine::{
    analyze_audio_file, compare_images, fit_text, highlight_code, inspect_layout_with_cache,
    inspect_media, measure_text, parse_captions, probe_host, render_grid_with_cache,
    render_still_bytes_with_cache, render_still_with_cache, render_video_with_cache_with_cancel,
    run_preview_server, validate_document, AudioAnalysisOptions, EngineError, PreviewReadyInfo,
    SessionAssetCache,
};
use framex_ir::{decode_request, scene_document_schema, Diagnostic, ProtocolRequest, RuntimeCommand};
use serde::Serialize;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MAX_SESSION_FRAME_BYTES: usize = 128 * 1024 * 1024;
static STDOUT_BROKEN: AtomicBool = AtomicBool::new(false);

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum RuntimeEvent<T: Serialize> {
    Progress {
        done: u32,
        total: u32,
        fps: f64,
        backend: String,
    },
    PreviewReady {
        url: String,
        host: String,
        port: u16,
        scene_id: String,
        width: u32,
        height: u32,
        fps: f64,
        total_frames: u32,
        backend: String,
        has_audio: bool,
        shutdown_token: String,
    },
    Result {
        ok: bool,
        data: T,
    },
    Error {
        ok: bool,
        code: String,
        message: String,
        diagnostics: Vec<Diagnostic>,
    },
}

fn emit_json_line<T: Serialize>(val: &T) -> bool {
    let mut out = io::stdout().lock();
    let Ok(line) = serde_json::to_string(val) else {
        return false;
    };
    if writeln!(out, "{line}").is_err() || out.flush().is_err() {
        STDOUT_BROKEN.store(true, Ordering::Relaxed);
        return false;
    }
    true
}

fn emit_error(code: &str, message: String, diagnostics: Vec<Diagnostic>) {
    emit_json_line(&RuntimeEvent::<()>::Error {
        ok: false,
        code: code.to_string(),
        message,
        diagnostics,
    });
}

fn dispatch_request(req: ProtocolRequest, asset_cache: Option<&mut SessionAssetCache>) -> ExitCode {
    match req.command {
        RuntimeCommand::Probe => {
            let report = probe_host();
            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: report,
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::Validate { scene } => {
            let diags = validate_document(&scene, true);
            if diags.is_empty() {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: serde_json::json!({ "valid": true, "diagnostics": [] }),
                });
                ExitCode::SUCCESS
            } else {
                emit_error("VALIDATION_FAILED", "scene validation failed".into(), diags);
                ExitCode::from(1)
            }
        }
        RuntimeCommand::MeasureText {
            fonts,
            text,
            runs,
            max_width,
            line_height,
            font_family,
            font_size,
            font_weight,
            italic,
            letter_spacing,
            max_lines,
            ellipsis,
        } => match measure_text(
            &fonts,
            &text,
            &runs,
            max_width,
            line_height,
            &font_family,
            font_size,
            font_weight,
            italic,
            letter_spacing,
            max_lines,
            ellipsis.as_deref(),
        ) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: res,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::FitText {
            fonts,
            text,
            target_width,
            target_height,
            min_font_size,
            max_font_size,
            font_family,
            font_weight,
            italic,
            letter_spacing,
            line_height_ratio,
            max_lines,
            ellipsis,
        } => match fit_text(
            &fonts,
            &text,
            target_width,
            target_height,
            min_font_size,
            max_font_size,
            &font_family,
            font_weight,
            italic,
            letter_spacing,
            line_height_ratio,
            max_lines,
            ellipsis.as_deref(),
        ) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: res,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::InspectLayout { scene, frames } => {
            match inspect_layout_with_cache(&scene, &frames, asset_cache) {
                Ok(res) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: res,
                    });
                    ExitCode::SUCCESS
                }
                Err(e) => handle_engine_error(e),
            }
        }
        RuntimeCommand::Still {
            scene,
            frame,
            scale,
            backend,
            output_path,
        } => match render_still_with_cache(&scene, frame, scale, backend, &output_path, asset_cache)
        {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: res,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::Grid {
            scene,
            frames,
            cols,
            tile_width,
            tile_height,
            padding,
            background,
            backend,
            output_path,
        } => match render_grid_with_cache(
            &scene,
            &frames,
            cols,
            tile_width,
            tile_height,
            padding,
            background,
            backend,
            &output_path,
            asset_cache,
        ) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: res,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::Render { scene, options } => {
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_cb = Arc::clone(&cancel);
            let cb = |ev: framex_engine::ProgressEvent| {
                if !emit_json_line(&RuntimeEvent::<()>::Progress {
                    done: ev.done,
                    total: ev.total,
                    fps: ev.fps,
                    backend: ev.backend,
                }) {
                    cancel_cb.store(true, Ordering::Relaxed);
                }
            };
            match render_video_with_cache_with_cancel(
                &scene,
                &options,
                Some(cb),
                asset_cache,
                Some(&cancel),
            ) {
                Ok(res) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: res,
                    });
                    ExitCode::SUCCESS
                }
                Err(e) => handle_engine_error(e),
            }
        }
        RuntimeCommand::InspectMedia { path } => match inspect_media(&path) {
            Ok(info) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: info,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::AnalyzeAudio {
            path,
            fps,
            fft_size,
            num_bands,
            min_hz,
            max_hz,
            min_db,
            max_db,
            smoothing,
            beat_sensitivity,
            min_beat_gap_sec,
            start_sec,
            duration_sec,
        } => {
            let opts = AudioAnalysisOptions {
                fps,
                fft_size,
                num_bands,
                min_hz,
                max_hz,
                min_db,
                max_db,
                smoothing,
                beat_sensitivity,
                min_beat_gap_sec,
                start_sec,
                duration_sec,
            };
            match analyze_audio_file(&path, &opts) {
                Ok(rep) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: rep,
                    });
                    ExitCode::SUCCESS
                }
                Err(e) => handle_engine_error(e),
            }
        }
        RuntimeCommand::ParseCaptions {
            path,
            content,
            format,
            max_words_per_cue,
            max_chars_per_cue,
            offset_sec,
        } => match parse_captions(
            path.as_deref(),
            content.as_deref(),
            format.as_deref(),
            max_words_per_cue,
            max_chars_per_cue,
            offset_sec,
        ) {
            Ok(parsed) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: parsed,
                });
                ExitCode::SUCCESS
            }
            Err(msg) => {
                emit_error("CAPTIONS_ERROR", msg, vec![]);
                ExitCode::from(1)
            }
        },
        RuntimeCommand::HighlightCode {
            code,
            language,
            theme,
        } => match highlight_code(&code, &language, &theme) {
            Ok(hl) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: hl,
                });
                ExitCode::SUCCESS
            }
            Err(msg) => {
                emit_error("HIGHLIGHT_ERROR", msg, vec![]);
                ExitCode::from(1)
            }
        },
        RuntimeCommand::Preview {
            scene,
            host,
            port,
            scale,
            backend,
        } => {
            let stop = Arc::new(AtomicBool::new(false));
            match run_preview_server(
                &scene,
                &host,
                port,
                scale,
                backend,
                asset_cache,
                stop,
                |info: &PreviewReadyInfo| {
                    emit_json_line(&RuntimeEvent::<()>::PreviewReady {
                        url: info.url.clone(),
                        host: info.host.clone(),
                        port: info.port,
                        scene_id: info.scene_id.clone(),
                        width: info.width,
                        height: info.height,
                        fps: info.fps,
                        total_frames: info.total_frames,
                        backend: info.backend.clone(),
                        has_audio: info.has_audio,
                        shutdown_token: info.shutdown_token.clone(),
                    });
                },
            ) {
                Ok(info) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: info,
                    });
                    ExitCode::SUCCESS
                }
                Err(e) => handle_engine_error(e),
            }
        }
        RuntimeCommand::Schema => {
            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: scene_document_schema(),
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::StillBytes {
            scene,
            frame,
            scale,
            backend,
        } => match render_still_bytes_with_cache(&scene, frame, scale, backend, asset_cache) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: res,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::CompareImages {
            path_a,
            path_b,
            diff_output_path,
            channel_threshold,
        } => match compare_images(&path_a, &path_b, diff_output_path.as_deref(), channel_threshold) {
            Ok(rep) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: rep,
                });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
    }
}

fn run_session_loop() -> ExitCode {
    let mut reader = BufReader::new(io::stdin().lock());
    let mut asset_cache = SessionAssetCache::new();
    let mut len_buf = [0u8; 4];

    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                emit_error(
                    "STDIN_READ_ERROR",
                    format!("failed to read session frame header: {e}"),
                    vec![],
                );
                return ExitCode::from(1);
            }
        }

        let payload_len = u32::from_be_bytes(len_buf) as usize;
        if payload_len == 0 || payload_len > MAX_SESSION_FRAME_BYTES {
            emit_error(
                "INVALID_PROTOCOL",
                format!("invalid session frame length: {payload_len}"),
                vec![],
            );
            return ExitCode::from(2);
        }

        let mut payload = Vec::with_capacity(payload_len.min(1024 * 1024));
        if let Err(e) = reader.by_ref().take(payload_len as u64).read_to_end(&mut payload) {
            emit_error(
                "STDIN_READ_ERROR",
                format!("failed to read session frame body: {e}"),
                vec![],
            );
            return ExitCode::from(1);
        }
        if payload.len() != payload_len {
            emit_error(
                "STDIN_READ_ERROR",
                format!(
                    "truncated session frame body: expected {payload_len} bytes, got {}",
                    payload.len()
                ),
                vec![],
            );
            return ExitCode::from(1);
        }

        match decode_request(&payload) {
            Ok(req) => {
                let _ = dispatch_request(req, Some(&mut asset_cache));
                if STDOUT_BROKEN.load(Ordering::Relaxed) {
                    return ExitCode::SUCCESS;
                }
            }
            Err(msg) => {
                emit_error("INVALID_PROTOCOL", msg, vec![]);
                if STDOUT_BROKEN.load(Ordering::Relaxed) {
                    return ExitCode::SUCCESS;
                }
            }
        }
    }
}

fn main() -> ExitCode {
    // Reject interactive / direct human CLI arguments (SDK-only invocation contract!)
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--sdk-session"] {
        return run_session_loop();
    }
    if args.as_slice() != ["--sdk-ipc"] {
        emit_error(
            "SDK_ONLY_RUNTIME",
            "framex-runtime is a private engine binary managed by official framex SDKs (TypeScript / Python). Direct CLI execution is not supported.".to_string(),
            vec![],
        );
        return ExitCode::from(2);
    }

    let mut payload = Vec::new();
    if let Err(e) = io::stdin()
        .lock()
        .take((MAX_SESSION_FRAME_BYTES as u64) + 1)
        .read_to_end(&mut payload)
    {
        emit_error(
            "STDIN_READ_ERROR",
            format!("failed to read stdin: {e}"),
            vec![],
        );
        return ExitCode::from(1);
    }
    if payload.len() > MAX_SESSION_FRAME_BYTES {
        emit_error(
            "INVALID_PROTOCOL",
            format!("ipc payload exceeds maximum frame limit ({MAX_SESSION_FRAME_BYTES} bytes)"),
            vec![],
        );
        return ExitCode::from(2);
    }

    let req = match decode_request(&payload) {
        Ok(r) => r,
        Err(msg) => {
            emit_error("INVALID_PROTOCOL", msg, vec![]);
            return ExitCode::from(2);
        }
    };

    dispatch_request(req, None)
}

fn handle_engine_error(err: EngineError) -> ExitCode {
    match err {
        EngineError::Validation(diags) => {
            emit_error(
                "VALIDATION_FAILED",
                format!("validation failed with {} error(s)", diags.len()),
                diags,
            );
            ExitCode::from(1)
        }
        other => {
            emit_error("ENGINE_ERROR", other.to_string(), vec![]);
            ExitCode::from(1)
        }
    }
}
