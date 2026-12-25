//! Multi-format caption parser (`parseCaptions`) supporting:
//! - SubRip (`.srt`) via `subtp::srt::SubRip`
//! - W3C WebVTT (`.vtt`, including inline `<HH:MM:SS.mmm>` karaoke timestamps) via `subtp::vtt::WebVtt`
//! - OpenAI / faster-whisper JSON (`segments[].words[]`, top-level `words[]`, or raw cue arrays)
//! - CJK-aware proportional word timing fallback & automatic pagination (`max_words_per_cue` / `max_chars_per_cue`)

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use subtp::srt::SubRip;
use subtp::vtt::{VttBlock, WebVtt};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptionWord {
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptionCue {
    pub index: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub words: Vec<CaptionWord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedCaptions {
    pub format: String,
    pub cue_count: usize,
    pub duration_sec: f64,
    pub cues: Vec<CaptionCue>,
}

fn srt_ts_to_sec(ts: &subtp::srt::SrtTimestamp) -> f64 {
    (ts.hours as f64) * 3600.0
        + (ts.minutes as f64) * 60.0
        + (ts.seconds as f64)
        + (ts.milliseconds as f64) / 1000.0
}

fn vtt_ts_to_sec(ts: &subtp::vtt::VttTimestamp) -> f64 {
    (ts.hours as f64) * 3600.0
        + (ts.minutes as f64) * 60.0
        + (ts.seconds as f64)
        + (ts.milliseconds as f64) / 1000.0
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF // Hiragana / Katakana
            | 0x3400..=0x4DBF // CJK Ext A
            | 0x4E00..=0x9FFF // CJK Unified
            | 0xAC00..=0xD7AF // Hangul
            | 0xF900..=0xFAFF
            | 0x20000..=0x2FA1F
    )
}

fn is_cjk_punct(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '！' | '？' | '、' | '；' | '：' | '（' | '）' | '《' | '》' | '「' | '」' | '【' | '】'
    )
}

/// Tokenizes subtitle text into natural karaoke units:
/// - Whitespace-delimited words for Latin/alphabetic scripts
/// - Individual characters (with trailing CJK punctuation attached) for CJK scripts
fn tokenize_caption_units(text: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut buf = String::new();

    for ch in text.chars() {
        if ch.is_whitespace() {
            if !buf.is_empty() {
                tokens.push(std::mem::take(&mut buf));
            }
        } else if is_cjk_char(ch) {
            if !buf.is_empty() {
                tokens.push(std::mem::take(&mut buf));
            }
            tokens.push(ch.to_string());
        } else if is_cjk_punct(ch) {
            if !buf.is_empty() {
                buf.push(ch);
                tokens.push(std::mem::take(&mut buf));
            } else if let Some(last) = tokens.last_mut() {
                last.push(ch);
            } else {
                tokens.push(ch.to_string());
            }
        } else {
            buf.push(ch);
        }
    }
    if !buf.is_empty() {
        tokens.push(buf);
    }
    tokens
}

fn distribute_words_evenly(text: &str, start_sec: f64, end_sec: f64) -> Vec<CaptionWord> {
    let units = tokenize_caption_units(text);
    if units.is_empty() {
        return Vec::new();
    }
    let dur = (end_sec - start_sec).max(0.0);
    let weights: Vec<f64> = units
        .iter()
        .map(|u| {
            let mut w: f64 = 0.0;
            for ch in u.chars() {
                // CJK syllable carries ~2x spoken weight of a single Latin letter
                w += if is_cjk_char(ch) { 2.0 } else { 1.0 };
            }
            w.max(1.0)
        })
        .collect();
    let total_w: f64 = weights.iter().sum::<f64>().max(1.0);
    let mut cursor = start_sec;
    let mut out = Vec::with_capacity(units.len());
    for (idx, (unit, w)) in units.into_iter().zip(weights).enumerate() {
        let next = if idx + 1 == out.capacity() {
            end_sec.max(cursor)
        } else {
            cursor + dur * (w / total_w)
        };
        out.push(CaptionWord {
            text: unit,
            start_sec: cursor,
            end_sec: next,
        });
        cursor = next;
    }
    out
}

/// Parses a WebVTT inline timestamp tag like `00:01.200` or `00:00:01.200`.
fn parse_vtt_inline_ts(tag: &str) -> Option<f64> {
    let parts: Vec<&str> = tag.split(':').collect();
    match parts.as_slice() {
        [mm, ss] => {
            let m: f64 = mm.parse().ok()?;
            let s: f64 = ss.parse().ok()?;
            Some(m * 60.0 + s)
        }
        [hh, mm, ss] => {
            let h: f64 = hh.parse().ok()?;
            let m: f64 = mm.parse().ok()?;
            let s: f64 = ss.parse().ok()?;
            Some(h * 3600.0 + m * 60.0 + s)
        }
        _ => None,
    }
}

fn is_known_caption_tag(tag: &str) -> bool {
    let t = tag.trim();
    if t.is_empty() {
        return false;
    }
    let body = t.strip_prefix('/').unwrap_or(t).trim_start();
    let name: String = body
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect();
    if !matches!(
        name.to_ascii_lowercase().as_str(),
        "b" | "i" | "u" | "s" | "c" | "v" | "lang" | "ruby" | "rt" | "font"
    ) {
        return false;
    }
    let rest = &body[name.len()..];
    rest.is_empty() || rest.starts_with(|c: char| c.is_whitespace() || c == '.' || c == ':')
}

/// Strips WebVTT / SRT inline HTML-like markup (`<b>`, `<i>`, `<c.foo>`, `<v Name>`) and optionally
/// extracts inline WebVTT karaoke `<MM:SS.mmm>` timestamp segments into timed words.
/// Preserves literal angle brackets such as `"x < 5 and y > 2"`.
fn parse_inline_vtt_or_plain(raw: &str, start_sec: f64, end_sec: f64) -> (String, Vec<CaptionWord>) {
    let mut segments: Vec<(f64, String)> = Vec::new();
    let mut cur_ts = start_sec;
    let mut cur_text = String::new();
    let mut saw_inline_ts = false;

    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '<' {
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '>') {
                let tag: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                if let Some(ts) = parse_vtt_inline_ts(tag.trim()) {
                    if !cur_text.trim().is_empty() {
                        segments.push((cur_ts, cur_text.trim().to_string()));
                        cur_text.clear();
                    }
                    cur_ts = ts;
                    saw_inline_ts = true;
                    i += rel_end + 2;
                    continue;
                }
                if is_known_caption_tag(&tag) {
                    i += rel_end + 2;
                    continue;
                }
            }
        }
        cur_text.push(chars[i]);
        i += 1;
    }
    if !cur_text.trim().is_empty() {
        segments.push((cur_ts, cur_text.trim().to_string()));
    }

    if !saw_inline_ts {
        let plain = segments
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join(" ");
        let words = distribute_words_evenly(&plain, start_sec, end_sec);
        return (plain, words);
    }

    let mut plain_parts = Vec::with_capacity(segments.len());
    let mut words = Vec::new();
    for idx in 0..segments.len() {
        let seg_start = segments[idx].0;
        let seg_end = segments
            .get(idx + 1)
            .map(|s| s.0)
            .unwrap_or(end_sec)
            .max(seg_start);
        let seg_txt = &segments[idx].1;
        plain_parts.push(seg_txt.as_str());
        words.extend(distribute_words_evenly(seg_txt, seg_start, seg_end));
    }
    (plain_parts.join(" "), words)
}

fn join_caption_words(words: &[CaptionWord]) -> String {
    let mut out = String::new();
    let mut prev_cjk = false;
    for (idx, w) in words.iter().enumerate() {
        let first_cjk = w.text.chars().next().is_some_and(is_cjk_char);
        if idx > 0 && !(prev_cjk && first_cjk) {
            out.push(' ');
        }
        out.push_str(&w.text);
        prev_cjk = w.text.chars().last().is_some_and(|c| is_cjk_char(c) || is_cjk_punct(c));
    }
    out
}

fn parse_whisper_json(raw: &str) -> Result<Vec<CaptionCue>, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid Whisper JSON: {e}"))?;

    let mut cues: Vec<CaptionCue> = Vec::new();

    // Case 1: `{ "segments": [ { start, end, text, words?: [...] } ] }`
    if let Some(segments) = val.get("segments").and_then(|v| v.as_array()) {
        for seg in segments {
            let start = seg.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let end = seg.get("end").and_then(|v| v.as_f64()).unwrap_or(start);
            let mut words: Vec<CaptionWord> = Vec::new();
            if let Some(arr) = seg.get("words").and_then(|v| v.as_array()) {
                for w in arr {
                    let wt = w
                        .get("word")
                        .or_else(|| w.get("text"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if wt.is_empty() {
                        continue;
                    }
                    let ws = w.get("start").and_then(|v| v.as_f64()).unwrap_or(start);
                    let we = w.get("end").and_then(|v| v.as_f64()).unwrap_or(ws).max(ws);
                    words.push(CaptionWord {
                        text: wt.to_string(),
                        start_sec: ws,
                        end_sec: we,
                    });
                }
            }
            let text = seg
                .get("text")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| join_caption_words(&words));
            if text.is_empty() && words.is_empty() {
                continue;
            }
            if words.is_empty() {
                words = distribute_words_evenly(&text, start, end);
            }
            cues.push(CaptionCue {
                index: cues.len(),
                start_sec: start,
                end_sec: end.max(start),
                text,
                words,
            });
        }
        return Ok(cues);
    }

    // Case 2: `{ "words": [ { word, start, end } ] }` or top-level array `[ { word/text, start, end } ]`
    let arr_opt = val
        .get("words")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    if let Some(arr) = arr_opt {
        let mut words: Vec<CaptionWord> = Vec::new();
        for item in arr {
            let wt = item
                .get("word")
                .or_else(|| item.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if wt.is_empty() {
                continue;
            }
            let ws = item.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let we = item.get("end").and_then(|v| v.as_f64()).unwrap_or(ws).max(ws);
            words.push(CaptionWord {
                text: wt.to_string(),
                start_sec: ws,
                end_sec: we,
            });
        }
        if !words.is_empty() {
            let start = words.first().unwrap().start_sec;
            let end = words.last().unwrap().end_sec;
            let text = join_caption_words(&words);
            cues.push(CaptionCue {
                index: 0,
                start_sec: start,
                end_sec: end.max(start),
                text,
                words,
            });
        }
        return Ok(cues);
    }

    Err("Whisper JSON must contain 'segments', 'words', or a top-level array".into())
}

fn paginate_cues(
    cues: Vec<CaptionCue>,
    max_words: Option<usize>,
    max_chars: Option<usize>,
) -> Vec<CaptionCue> {
    if max_words.is_none() && max_chars.is_none() {
        return cues;
    }
    let max_w = max_words.filter(|&n| n > 0).unwrap_or(usize::MAX);
    let max_c = max_chars.filter(|&n| n > 0).unwrap_or(usize::MAX);
    let mut out = Vec::new();

    for cue in cues {
        if cue.words.is_empty() {
            out.push(cue);
            continue;
        }
        let mut bucket: Vec<CaptionWord> = Vec::new();
        let mut char_len = 0usize;
        let mut prev_cjk = false;
        for w in cue.words {
            let w_chars = w.text.chars().count();
            let first_cjk = w.text.chars().next().is_some_and(is_cjk_char);
            let extra_space = if !bucket.is_empty() && !(prev_cjk && first_cjk) {
                1
            } else {
                0
            };
            if !bucket.is_empty() && (bucket.len() >= max_w || char_len + extra_space + w_chars > max_c)
            {
                let start_sec = bucket.first().unwrap().start_sec;
                let end_sec = bucket.last().unwrap().end_sec;
                let text = join_caption_words(&bucket);
                out.push(CaptionCue {
                    index: out.len(),
                    start_sec,
                    end_sec,
                    text,
                    words: std::mem::take(&mut bucket),
                });
                char_len = 0;
                prev_cjk = false;
            }
            let next_extra = if !bucket.is_empty() && !(prev_cjk && first_cjk) {
                1
            } else {
                0
            };
            char_len += next_extra + w_chars;
            prev_cjk = w.text.chars().last().is_some_and(|c| is_cjk_char(c) || is_cjk_punct(c));
            bucket.push(w);
        }
        if !bucket.is_empty() {
            let start_sec = bucket.first().unwrap().start_sec;
            let end_sec = bucket.last().unwrap().end_sec;
            let text = join_caption_words(&bucket);
            out.push(CaptionCue {
                index: out.len(),
                start_sec,
                end_sec,
                text,
                words: bucket,
            });
        }
    }
    out
}

pub fn parse_captions(
    path: Option<&str>,
    content: Option<&str>,
    format: Option<&str>,
    max_words_per_cue: Option<usize>,
    max_chars_per_cue: Option<usize>,
    offset_sec: f64,
) -> Result<ParsedCaptions, String> {
    let raw_text = match (content, path) {
        (Some(c), _) => c.to_string(),
        (None, Some(p)) => fs::read_to_string(p)
            .map_err(|e| format!("failed to read caption file '{p}': {e}"))?,
        (None, None) => return Err("parse_captions requires either 'path' or 'content'".into()),
    };

    let stripped = raw_text.trim_start_matches('\u{feff}');
    let normalized = stripped.replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = normalized.trim_start();

    let detected_fmt = match format.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("srt") => "srt",
        Some("vtt") | Some("webvtt") => "vtt",
        Some("whisper") | Some("json") => "whisper",
        Some("auto") | None => {
            if trimmed.starts_with('{') || trimmed.starts_with('[') {
                "whisper"
            } else if trimmed.starts_with("WEBVTT")
                || path
                    .and_then(|p| Path::new(p).extension().and_then(|e| e.to_str()))
                    .is_some_and(|e| e.eq_ignore_ascii_case("vtt"))
            {
                "vtt"
            } else {
                "srt"
            }
        }
        Some(other) => {
            return Err(format!(
                "unsupported caption format '{other}' (expected 'auto', 'srt', 'vtt', or 'whisper')"
            ));
        }
    };

    let mut cues: Vec<CaptionCue> = match detected_fmt {
        "srt" => {
            let mut input = normalized.trim().to_string();
            if !input.is_empty() {
                input.push('\n');
            }
            let parsed = SubRip::parse(&input)
                .map_err(|e| format!("failed to parse SRT captions: {e}"))?;
            parsed
                .subtitles
                .into_iter()
                .enumerate()
                .map(|(idx, sub)| {
                    let start = srt_ts_to_sec(&sub.start);
                    let end = srt_ts_to_sec(&sub.end).max(start);
                    let joined = sub.text.join(" ");
                    let (text, words) = parse_inline_vtt_or_plain(&joined, start, end);
                    CaptionCue {
                        index: idx,
                        start_sec: start,
                        end_sec: end,
                        text,
                        words,
                    }
                })
                .collect()
        }
        "vtt" => {
            let mut input = normalized.trim().to_string();
            if !input.is_empty() {
                input.push('\n');
            }
            let parsed = WebVtt::parse(&input)
                .map_err(|e| format!("failed to parse WebVTT captions: {e}"))?;
            let mut out = Vec::new();
            for blk in parsed.blocks {
                if let VttBlock::Que(cue) = blk {
                    let start = vtt_ts_to_sec(&cue.timings.start);
                    let end = vtt_ts_to_sec(&cue.timings.end).max(start);
                    let joined = cue.payload.join(" ");
                    let (text, words) = parse_inline_vtt_or_plain(&joined, start, end);
                    out.push(CaptionCue {
                        index: out.len(),
                        start_sec: start,
                        end_sec: end,
                        text,
                        words,
                    });
                }
            }
            out
        }
        "whisper" => parse_whisper_json(trimmed)?,
        _ => unreachable!(),
    };

    if offset_sec.abs() > 1e-9 && offset_sec.is_finite() {
        for cue in &mut cues {
            cue.start_sec = (cue.start_sec + offset_sec).max(0.0);
            cue.end_sec = (cue.end_sec + offset_sec).max(cue.start_sec);
            for w in &mut cue.words {
                w.start_sec = (w.start_sec + offset_sec).max(0.0);
                w.end_sec = (w.end_sec + offset_sec).max(w.start_sec);
            }
        }
    }

    cues = paginate_cues(cues, max_words_per_cue, max_chars_per_cue);
    for (idx, cue) in cues.iter_mut().enumerate() {
        cue.index = idx;
    }
    let duration_sec = cues.iter().map(|c| c.end_sec).fold(0.0_f64, f64::max);

    Ok(ParsedCaptions {
        format: detected_fmt.to_string(),
        cue_count: cues.len(),
        duration_sec,
        cues,
    })
}
