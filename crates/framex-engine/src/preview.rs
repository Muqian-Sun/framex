//! Lightweight local interactive Studio preview server (`comp.preview()`) powered by `tiny_http`.
//! - Zero bundler / zero temp-file disk I/O: renders frames directly in-memory from warmed Skia surface + `SessionAssetCache`
//! - Serves an embedded dark Studio HTML5 UI with Play/Pause, timeline scrubber, hotkeys, synced mixed WAV audio,
//!   and live M1 `inspectLayout` bounding-box & overflow diagnostic overlay.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Cursor, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use framex_ir::{collect_effective_audio_tracks, BackendPreference, SceneDocument};
use framex_media::{init_ffmpeg_logging, mix_audio_tracks, VideoDecoderPool};
use framex_render::{encode_rgba_png, inspect_scene_layout, AssetPool, RenderSession};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Response, Server, StatusCode};

use crate::{evaluate_frame_samples, validate_document, EngineError, SessionAssetCache};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewReadyInfo {
    pub url: String,
    pub host: String,
    pub port: u16,
    pub scene_id: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub total_frames: u32,
    pub backend: String,
    pub has_audio: bool,
    pub shutdown_token: String,
}

struct ArcSliceReader {
    data: Arc<Vec<u8>>,
    pos: usize,
    end: usize,
}

impl Read for ArcSliceReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.end {
            return Ok(0);
        }
        let n = (self.end - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn generate_shutdown_token() -> String {
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u32(std::process::id());
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

fn parse_byte_range(hdr: &str, total: usize) -> Option<(usize, usize)> {
    if total == 0 {
        return None;
    }
    let spec = hdr.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (s_part, e_part) = first.split_once('-')?;
    if s_part.is_empty() {
        let suffix = e_part.trim().parse::<usize>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start = s_part.trim().parse::<usize>().ok()?;
    if start >= total {
        return None;
    }
    let end = if e_part.trim().is_empty() {
        total - 1
    } else {
        e_part.trim().parse::<usize>().ok()?.min(total - 1)
    };
    if end < start {
        None
    } else {
        Some((start, end))
    }
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("valid ascii HTTP header")
}

fn parse_query_scale(url: &str, default_scale: f64) -> f64 {
    if let Some((_, q)) = url.split_once('?') {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "scale" {
                    if let Ok(s) = v.parse::<f64>() {
                        if s.is_finite() && s > 0.05 && s <= 2.0 {
                            return s;
                        }
                    }
                }
            }
        }
    }
    default_scale.clamp(0.1, 2.0)
}

fn strip_query(url: &str) -> &str {
    url.split_once('?').map_or(url, |(p, _)| p)
}

struct PreviewRenderer {
    scene: SceneDocument,
    assets: Arc<AssetPool>,
    backend: BackendPreference,
    active_scale: f64,
    session: RenderSession,
    video_pool: VideoDecoderPool,
}

impl PreviewRenderer {
    fn new(
        scene: SceneDocument,
        assets: Arc<AssetPool>,
        scale: f64,
        backend: BackendPreference,
    ) -> Result<Self, EngineError> {
        let clamped = scale.clamp(0.1, 2.0);
        let session = RenderSession::new(
            scene.width,
            scene.height,
            clamped,
            backend,
            Arc::clone(&assets),
        )?;
        let video_pool = VideoDecoderPool::new(&scene.videos);
        Ok(Self {
            scene,
            assets,
            backend,
            active_scale: clamped,
            session,
            video_pool,
        })
    }

    fn backend_name(&self) -> &'static str {
        self.session.active_backend().as_str()
    }

    fn ensure_scale(&mut self, scale: f64) -> Result<(), EngineError> {
        let clamped = scale.clamp(0.1, 2.0);
        if (clamped - self.active_scale).abs() > 1e-4 {
            self.session = RenderSession::new(
                self.scene.width,
                self.scene.height,
                clamped,
                self.backend,
                Arc::clone(&self.assets),
            )?;
            self.active_scale = clamped;
        }
        Ok(())
    }

    fn render_frame_png(&mut self, frame: u32, scale: f64) -> Result<(Vec<u8>, f64), EngineError> {
        self.ensure_scale(scale)?;
        let clamped_frame = frame.min(self.scene.total_frames.saturating_sub(1));
        let t0 = Instant::now();
        let samples = evaluate_frame_samples(&self.scene, clamped_frame, Some(&mut self.video_pool))?;
        let unpremul = self.scene.background.is_none();
        let png = self
            .session
            .render_samples_and_consume(&samples, unpremul, |rgba, w, h| {
                encode_rgba_png(rgba, w, h, unpremul)
            })??;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((png, ms))
    }
}

/// Starts a synchronous localhost HTTP preview server (`tiny_http`) for `scene`,
/// invokes `on_ready` immediately after binding the port, and serves requests until
/// `POST /api/shutdown` is received or `stop_flag` is set to `true`.
pub fn run_preview_server<F>(
    scene: &SceneDocument,
    host: &str,
    port: u16,
    default_scale: f64,
    backend: BackendPreference,
    asset_cache: Option<&mut SessionAssetCache>,
    stop_flag: Arc<AtomicBool>,
    mut on_ready: F,
) -> Result<PreviewReadyInfo, EngineError>
where
    F: FnMut(&PreviewReadyInfo),
{
    init_ffmpeg_logging();
    let diags = validate_document(scene, true);
    if !diags.is_empty() {
        return Err(EngineError::Validation(diags));
    }

    let assets = match asset_cache {
        Some(cache) => cache.get_or_load(scene, 512)?,
        None => AssetPool::load(scene, 512)?,
    };

    let mut renderer = PreviewRenderer::new(scene.clone(), Arc::clone(&assets), default_scale, backend)?;

    // Pre-mix audio into WAV bytes once so browser `<audio>` can scrub with zero latency
    let audio_tracks = collect_effective_audio_tracks(scene);
    let wav_bytes: Option<Arc<Vec<u8>>> = if !audio_tracks.is_empty() {
        mix_audio_tracks(&audio_tracks, scene.fps, 0, scene.total_frames, 48_000)?
            .map(|m| Arc::new(m.to_wav_bytes()))
    } else {
        None
    };

    let bind_host = if host.trim().is_empty() { "127.0.0.1" } else { host.trim() };
    let is_loopback = matches!(bind_host, "127.0.0.1" | "localhost" | "::1");
    let server = Server::http((bind_host, port))
        .map_err(|e| EngineError::Other(format!("failed to bind preview server on {bind_host}:{port}: {e}")))?;
    let actual_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);
    let connect_host = match bind_host {
        "0.0.0.0" | "::" => "127.0.0.1",
        h => h,
    };
    let url = format!("http://{connect_host}:{actual_port}");
    let shutdown_token = generate_shutdown_token();

    let info = PreviewReadyInfo {
        url: url.clone(),
        host: bind_host.to_string(),
        port: actual_port,
        scene_id: scene.id.clone(),
        width: scene.width,
        height: scene.height,
        fps: scene.fps,
        total_frames: scene.total_frames,
        backend: renderer.backend_name().to_string(),
        has_audio: wav_bytes.is_some(),
        shutdown_token: shutdown_token.clone(),
    };
    on_ready(&info);

    let html_page = STUDIO_HTML.replace("__FRAMEX_SHUTDOWN_TOKEN__", &shutdown_token);
    let default_scale_clamped = default_scale.clamp(0.1, 2.0);
    while !stop_flag.load(Ordering::Relaxed) {
        let req = match server.recv_timeout(Duration::from_millis(120)) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(_) => break,
        };

        let method = req.method().clone();
        let raw_url = req.url().to_string();
        let path = strip_query(&raw_url);

        match (method, path) {
            (Method::Get, "/") | (Method::Get, "/index.html") => {
                let resp = Response::from_string(html_page.as_str())
                    .with_header(header("Content-Type", "text/html; charset=utf-8"))
                    .with_header(header("Cache-Control", "no-store"));
                let _ = req.respond(resp);
            }
            (Method::Get, "/api/meta") => {
                let body = serde_json::json!({
                    "scene_id": info.scene_id,
                    "width": info.width,
                    "height": info.height,
                    "fps": info.fps,
                    "total_frames": info.total_frames,
                    "backend": info.backend,
                    "default_scale": default_scale_clamped,
                    "has_audio": info.has_audio,
                })
                .to_string();
                let resp = Response::from_string(body)
                    .with_header(header("Content-Type", "application/json; charset=utf-8"))
                    .with_header(header("Cache-Control", "no-store"));
                let _ = req.respond(resp);
            }
            (Method::Get, "/api/audio") => {
                if let Some(wav) = &wav_bytes {
                    let total = wav.len();
                    let range_hdr = req
                        .headers()
                        .iter()
                        .find(|h| h.field.equiv("Range"))
                        .map(|h| h.value.as_str());
                    if let Some(rh) = range_hdr {
                        if let Some((start, end)) = parse_byte_range(rh, total) {
                            let len = end - start + 1;
                            let resp = Response::new(
                                StatusCode(206),
                                vec![
                                    header("Content-Type", "audio/wav"),
                                    header("Accept-Ranges", "bytes"),
                                    header("Content-Range", &format!("bytes {start}-{end}/{total}")),
                                    header("Cache-Control", "no-store"),
                                ],
                                ArcSliceReader {
                                    data: Arc::clone(wav),
                                    pos: start,
                                    end: end + 1,
                                },
                                Some(len),
                                None,
                            );
                            let _ = req.respond(resp);
                        } else {
                            let resp = Response::empty(StatusCode(416)).with_header(header(
                                "Content-Range",
                                &format!("bytes */{total}"),
                            ));
                            let _ = req.respond(resp);
                        }
                    } else {
                        let resp = Response::new(
                            StatusCode(200),
                            vec![
                                header("Content-Type", "audio/wav"),
                                header("Accept-Ranges", "bytes"),
                                header("Cache-Control", "no-store"),
                            ],
                            ArcSliceReader {
                                data: Arc::clone(wav),
                                pos: 0,
                                end: total,
                            },
                            Some(total),
                            None,
                        );
                        let _ = req.respond(resp);
                    }
                } else {
                    let _ = req.respond(Response::empty(StatusCode(204)));
                }
            }
            (Method::Get, p) if p.starts_with("/api/frame/") => {
                let num_str = &p["/api/frame/".len()..];
                match num_str.parse::<u32>() {
                    Ok(frame_idx) => {
                        let scale = parse_query_scale(&raw_url, default_scale_clamped);
                        match renderer.render_frame_png(frame_idx, scale) {
                            Ok((png, ms)) => {
                                let len = png.len();
                                let resp = Response::new(
                                    StatusCode(200),
                                    vec![
                                        header("Content-Type", "image/png"),
                                        header("Cache-Control", "no-store"),
                                        header("X-Framex-Render-Ms", &format!("{ms:.2}")),
                                    ],
                                    Cursor::new(png),
                                    Some(len),
                                    None,
                                );
                                let _ = req.respond(resp);
                            }
                            Err(e) => {
                                let resp = Response::from_string(
                                    serde_json::json!({ "error": e.to_string() }).to_string(),
                                )
                                .with_status_code(StatusCode(500))
                                .with_header(header("Content-Type", "application/json"));
                                let _ = req.respond(resp);
                            }
                        }
                    }
                    Err(_) => {
                        let _ = req.respond(
                            Response::from_string(r#"{"error":"invalid frame index"}"#)
                                .with_status_code(StatusCode(400))
                                .with_header(header("Content-Type", "application/json")),
                        );
                    }
                }
            }
            (Method::Get, p) if p.starts_with("/api/layout/") => {
                let num_str = &p["/api/layout/".len()..];
                match num_str.parse::<u32>() {
                    Ok(frame_idx) => {
                        let clamped = frame_idx.min(scene.total_frames.saturating_sub(1));
                        let rep = inspect_scene_layout(scene, &[clamped], &assets);
                        let body = serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into());
                        let resp = Response::from_string(body)
                            .with_header(header("Content-Type", "application/json; charset=utf-8"))
                            .with_header(header("Cache-Control", "no-store"));
                        let _ = req.respond(resp);
                    }
                    Err(_) => {
                        let _ = req.respond(
                            Response::from_string(r#"{"error":"invalid frame index"}"#)
                                .with_status_code(StatusCode(400))
                                .with_header(header("Content-Type", "application/json")),
                        );
                    }
                }
            }
            (Method::Post, "/api/shutdown") => {
                let supplied = req
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("X-Framex-Token"))
                    .map(|h| h.value.as_str());
                let authorized = match supplied {
                    Some(tok) => tok == shutdown_token,
                    None => is_loopback,
                };
                if !authorized {
                    let _ = req.respond(
                        Response::from_string(r#"{"error":"invalid shutdown token"}"#)
                            .with_status_code(StatusCode(403))
                            .with_header(header("Content-Type", "application/json")),
                    );
                    continue;
                }
                let resp = Response::from_string(r#"{"ok":true}"#)
                    .with_header(header("Content-Type", "application/json"));
                let _ = req.respond(resp);
                stop_flag.store(true, Ordering::Relaxed);
                break;
            }
            _ => {
                let _ = req.respond(Response::empty(StatusCode(404)));
            }
        }
    }

    Ok(info)
}

const STUDIO_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>framex Studio Preview</title>
<style>
  :root { color-scheme: dark; --bg:#090b10; --panel:#111520; --border:#1f2738; --accent:#38bdf8; --warn:#f43f5e; --text:#e5e7eb; --muted:#94a3b8; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  header { display:flex; align-items:center; gap:12px; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--border); font-size:13px; }
  .brand { font-weight:700; color:var(--accent); letter-spacing:0.5px; }
  .pill { background:#1a2234; border:1px solid var(--border); border-radius:6px; padding:3px 8px; color:var(--muted); font-family:ui-monospace,monospace; font-size:12px; }
  .spacer { flex:1; }
  button, select { background:#182032; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }
  button:hover, select:hover { border-color:var(--accent); }
  button.active { background:#0c4a6e; border-color:var(--accent); color:#fff; }
  main { flex:1; display:flex; align-items:center; justify-content:center; padding:16px; overflow:hidden; position:relative; }
  .stage { position:relative; display:inline-block; max-width:100%; max-height:100%; box-shadow:0 20px 60px rgba(0,0,0,0.65); background:repeating-conic-gradient(#161a24 0% 25%,#10131b 0% 50%) 50%/16px 16px; border:1px solid var(--border); }
  #frameImg { display:block; max-width:calc(100vw - 48px); max-height:calc(100vh - 150px); width:auto; height:auto; }
  #overlay { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  footer { background:var(--panel); border-top:1px solid var(--border); padding:10px 16px; display:flex; flex-direction:column; gap:8px; }
  .controls { display:flex; align-items:center; gap:10px; }
  input[type=range] { flex:1; accent-color:var(--accent); }
  .mono { font-family:ui-monospace,monospace; font-size:12px; color:var(--muted); min-width:130px; text-align:right; }
  #diagBar { font-size:12px; color:#fda4af; font-family:ui-monospace,monospace; display:none; }
</style>
</head>
<body>
<header>
  <span class="brand">framex Studio</span>
  <span id="metaPill" class="pill">loading...</span>
  <span id="perfPill" class="pill">-- ms</span>
  <div class="spacer"></div>
  <label style="font-size:12px;color:var(--muted)">Scale
    <select id="scaleSel">
      <option value="0.25">0.25x</option>
      <option value="0.5">0.5x</option>
      <option value="1">1.0x</option>
    </select>
  </label>
  <button id="layoutBtn" title="Toggle Taffy Layout Bounding Boxes & Warnings">Layout Overlay</button>
  <button id="stopBtn" title="Shut down preview server">Stop</button>
</header>
<main>
  <div class="stage">
    <img id="frameImg" alt="frame preview" />
    <canvas id="overlay"></canvas>
  </div>
</main>
<footer>
  <div id="diagBar"></div>
  <div class="controls">
    <button id="prevBtn">&larr;</button>
    <button id="playBtn">Play</button>
    <button id="nextBtn">&rarr;</button>
    <input id="scrubber" type="range" min="0" max="0" value="0" />
    <span id="timeLabel" class="mono">f=0 / 0</span>
  </div>
  <audio id="aud" preload="auto" style="display:none"></audio>
</footer>
<script>
let meta = { width: 1280, height: 720, fps: 30, total_frames: 1, default_scale: 0.5, has_audio: false };
const shutdownToken = "__FRAMEX_SHUTDOWN_TOKEN__";
let curFrame = 0, pendingFrame = null, playing = false, showLayout = false, inflight = false, timer = null;
const img = document.getElementById('frameImg');
const ov = document.getElementById('overlay');
const ctx = ov.getContext('2d');
const scrubber = document.getElementById('scrubber');
const timeLabel = document.getElementById('timeLabel');
const metaPill = document.getElementById('metaPill');
const perfPill = document.getElementById('perfPill');
const scaleSel = document.getElementById('scaleSel');
const layoutBtn = document.getElementById('layoutBtn');
const playBtn = document.getElementById('playBtn');
const diagBar = document.getElementById('diagBar');
const aud = document.getElementById('aud');

function fmtTime(sec) {
  const m = Math.floor(sec / 60), s = (sec % 60).toFixed(2).padStart(5, '0');
  return `${String(m).padStart(2,'0')}:${s}`;
}

async function drawLayout(f) {
  if (!showLayout) { ctx.clearRect(0, 0, ov.width, ov.height); diagBar.style.display = 'none'; return; }
  const res = await fetch(`/api/layout/${f}`);
  const data = await res.json();
  ov.width = meta.width; ov.height = meta.height;
  ctx.clearRect(0, 0, ov.width, ov.height);
  const fr = data.frames && data.frames[0];
  if (!fr) return;
  for (const n of fr.nodes || []) {
    ctx.strokeStyle = 'rgba(56,189,248,0.85)';
    ctx.lineWidth = Math.max(1.5, meta.width / 700);
    ctx.strokeRect(n.x, n.y, n.width, n.height);
  }
  const warns = fr.warnings || [];
  if (warns.length) {
    diagBar.style.display = 'block';
    diagBar.textContent = warns.map(w => `[${w.code}] ${w.layer_id}: ${w.message}`).join('  |  ');
  } else {
    diagBar.style.display = 'none';
  }
}

async function loadFrame(f) {
  curFrame = Math.max(0, Math.min(meta.total_frames - 1, f));
  scrubber.value = curFrame;
  timeLabel.textContent = `f=${curFrame}/${meta.total_frames - 1} (${fmtTime(curFrame / meta.fps)})`;
  if (inflight) { pendingFrame = curFrame; return; }
  inflight = true;
  const reqFrame = curFrame;
  try {
    const scale = scaleSel.value;
    const res = await fetch(`/api/frame/${reqFrame}?scale=${scale}`);
    if (!res.ok) return;
    const ms = res.headers.get('X-Framex-Render-Ms') || '--';
    perfPill.textContent = `${ms} ms`;
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const prev = img.src;
    img.src = url;
    if (prev && prev.startsWith('blob:')) URL.revokeObjectURL(prev);
    if (showLayout) await drawLayout(reqFrame);
  } finally {
    inflight = false;
    if (pendingFrame !== null && pendingFrame !== reqFrame) {
      const next = pendingFrame;
      pendingFrame = null;
      loadFrame(next);
    } else {
      pendingFrame = null;
    }
  }
}

function setPlaying(on) {
  playing = on;
  playBtn.textContent = on ? 'Pause' : 'Play';
  playBtn.classList.toggle('active', on);
  if (timer) { clearInterval(timer); timer = null; }
  if (on) {
    if (meta.has_audio) { aud.currentTime = curFrame / meta.fps; aud.play().catch(()=>{}); }
    timer = setInterval(() => {
      const next = (curFrame + 1) % meta.total_frames;
      if (next === 0 && meta.has_audio) aud.currentTime = 0;
      loadFrame(next);
    }, Math.max(16, Math.round(1000 / meta.fps)));
  } else if (meta.has_audio) {
    aud.pause();
  }
}

scrubber.addEventListener('input', () => {
  setPlaying(false);
  loadFrame(Number(scrubber.value));
});
playBtn.addEventListener('click', () => setPlaying(!playing));
document.getElementById('prevBtn').addEventListener('click', () => { setPlaying(false); loadFrame(curFrame - 1); });
document.getElementById('nextBtn').addEventListener('click', () => { setPlaying(false); loadFrame(curFrame + 1); });
scaleSel.addEventListener('change', () => loadFrame(curFrame));
layoutBtn.addEventListener('click', () => {
  showLayout = !showLayout;
  layoutBtn.classList.toggle('active', showLayout);
  drawLayout(curFrame);
});
document.getElementById('stopBtn').addEventListener('click', async () => {
  setPlaying(false);
  await fetch('/api/shutdown', {
    method: 'POST',
    headers: { 'X-Framex-Token': shutdownToken },
  }).catch(()=>{});
  document.body.innerHTML = '<div style="margin:auto;color:#94a3b8">Preview server stopped. You may close this tab.</div>';
});
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); setPlaying(false); loadFrame(curFrame - 1); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); setPlaying(false); loadFrame(curFrame + 1); }
});

(async () => {
  const res = await fetch('/api/meta');
  meta = await res.json();
  scrubber.max = Math.max(0, meta.total_frames - 1);
  const nearest = ['0.25','0.5','1'].reduce((a,b) => Math.abs(Number(b)-meta.default_scale) < Math.abs(Number(a)-meta.default_scale) ? b : a);
  scaleSel.value = nearest;
  metaPill.textContent = `${meta.scene_id} · ${meta.width}x${meta.height} @ ${meta.fps}fps (${meta.backend})`;
  if (meta.has_audio) aud.src = '/api/audio';
  await loadFrame(0);
})();
</script>
</body>
</html>
"#;
