//! framex-runtime: Private SDK-only runtime binary.
//! Rejects raw CLI invocation; reads framed MessagePack (`FRMX` + protocol_version) from stdin
//! and emits structured NDJSON events & final response to stdout.

use std::io::{self, Read, Write};
use std::process::ExitCode;

use framex_engine::{probe_host, render_grid, render_still, render_video, validate_document, EngineError};
use framex_ir::{decode_request, Diagnostic, RuntimeCommand};
use serde::Serialize;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum RuntimeEvent<T: Serialize> {
    Progress {
        done: u32,
        total: u32,
        fps: f64,
        backend: String,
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

fn emit_json_line<T: Serialize>(val: &T) {
    let mut out = io::stdout().lock();
    if let Ok(line) = serde_json::to_string(val) {
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn emit_error(code: &str, message: String, diagnostics: Vec<Diagnostic>) {
    emit_json_line(&RuntimeEvent::<()>::Error {
        ok: false,
        code: code.to_string(),
        message,
        diagnostics,
    });
}

fn main() -> ExitCode {
    // Reject interactive / direct human CLI arguments (SDK-only invocation contract!)
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() != ["--sdk-ipc"] {
        emit_error(
            "SDK_ONLY_RUNTIME",
            "framex-runtime is a private engine binary managed by official framex SDKs (TypeScript / Python). Direct CLI execution is not supported.".to_string(),
            vec![],
        );
        return ExitCode::from(2);
    }

    let mut payload = Vec::new();
    if let Err(e) = io::stdin().read_to_end(&mut payload) {
        emit_error("STDIN_READ_ERROR", format!("failed to read stdin: {e}"), vec![]);
        return ExitCode::from(1);
    }

    let req = match decode_request(&payload) {
        Ok(r) => r,
        Err(msg) => {
            emit_error("INVALID_PROTOCOL", msg, vec![]);
            return ExitCode::from(2);
        }
    };

    match req.command {
        RuntimeCommand::Probe => {
            let report = probe_host();
            emit_json_line(&RuntimeEvent::Result { ok: true, data: report });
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
        RuntimeCommand::Still {
            scene,
            frame,
            scale,
            backend,
            output_path,
        } => match render_still(&scene, frame, scale, backend, &output_path) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result { ok: true, data: res });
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
        } => match render_grid(
            &scene,
            &frames,
            cols,
            tile_width,
            tile_height,
            padding,
            background,
            backend,
            &output_path,
        ) {
            Ok(res) => {
                emit_json_line(&RuntimeEvent::Result { ok: true, data: res });
                ExitCode::SUCCESS
            }
            Err(e) => handle_engine_error(e),
        },
        RuntimeCommand::Render { scene, options } => {
            let cb = |ev: framex_engine::ProgressEvent| {
                emit_json_line(&RuntimeEvent::<()>::Progress {
                    done: ev.done,
                    total: ev.total,
                    fps: ev.fps,
                    backend: ev.backend,
                });
            };
            match render_video(&scene, &options, Some(cb)) {
                Ok(res) => {
                    emit_json_line(&RuntimeEvent::Result { ok: true, data: res });
                    ExitCode::SUCCESS
                }
                Err(e) => handle_engine_error(e),
            }
        }
    }
}

fn handle_engine_error(err: EngineError) -> ExitCode {
    match err {
        EngineError::Validation(diags) => {
            emit_error("VALIDATION_FAILED", format!("validation failed with {} error(s)", diags.len()), diags);
            ExitCode::from(1)
        }
        other => {
            emit_error("ENGINE_ERROR", other.to_string(), vec![]);
            ExitCode::from(1)
        }
    }
}
