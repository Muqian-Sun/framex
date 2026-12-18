//! Pure-Rust syntax highlighting (`highlightCode`) powered by `syntect` + `two-face` (`syntect-fancy`).
//! Supports 100+ languages (TypeScript, TSX, Rust, Python, Go, SQL, TOML, JSON, YAML, Bash, Dockerfile, ...)
//! and 30+ modern themes (OneHalfDark, Dracula, Nord, Catppuccin, Monokai Extended, GitHub, Solarized, ...)
//! with zero C dependencies (`fancy-regex`) and single-load `OnceLock` caching.

use std::sync::OnceLock;

use framex_ir::ColorRgba;
use serde::{Deserialize, Serialize};
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Theme};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;
use two_face::theme::{EmbeddedLazyThemeSet, EmbeddedThemeName};

static SYNTAX_AND_THEMES: OnceLock<(SyntaxSet, EmbeddedLazyThemeSet)> = OnceLock::new();

fn resources() -> &'static (SyntaxSet, EmbeddedLazyThemeSet) {
    SYNTAX_AND_THEMES.get_or_init(|| {
        let syntaxes = two_face::syntax::extra_newlines();
        let themes = two_face::theme::extra();
        (syntaxes, themes)
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightedToken {
    pub text: String,
    pub color: ColorRgba,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightedLine {
    pub line_number: usize,
    pub text: String,
    pub tokens: Vec<HighlightedToken>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightedCode {
    pub language: String,
    pub theme: String,
    pub background: ColorRgba,
    pub foreground: ColorRgba,
    pub line_count: usize,
    pub lines: Vec<HighlightedLine>,
}

fn resolve_syntax<'a>(ss: &'a SyntaxSet, language: &str) -> &'a SyntaxReference {
    let raw = language.trim();
    if raw.is_empty() {
        return ss.find_syntax_plain_text();
    }
    let lower = raw.to_ascii_lowercase();
    let canonical = match lower.as_str() {
        "ts" | "typescript" => Some("TypeScript"),
        "tsx" => Some("TypeScriptReact"),
        "js" | "javascript" => Some("JavaScript"),
        "jsx" => Some("JavaScript (Babel)"),
        "py" | "python" | "python3" => Some("Python"),
        "rs" | "rust" => Some("Rust"),
        "go" | "golang" => Some("Go"),
        "sh" | "bash" | "shell" | "zsh" => Some("Bourne Again Shell (bash)"),
        "json" | "jsonc" => Some("JSON"),
        "toml" => Some("TOML"),
        "yml" | "yaml" => Some("YAML"),
        "md" | "markdown" => Some("Markdown"),
        "sql" | "postgres" | "mysql" | "sqlite" => Some("SQL"),
        "cpp" | "c++" | "cxx" | "cc" => Some("C++"),
        "c" => Some("C"),
        "cs" | "csharp" | "c#" => Some("C#"),
        "java" => Some("Java"),
        "kt" | "kotlin" => Some("Kotlin"),
        "swift" => Some("Swift"),
        "html" | "htm" => Some("HTML"),
        "css" => Some("CSS"),
        "dockerfile" | "docker" => Some("Dockerfile"),
        "txt" | "text" | "plain" | "plaintext" => return ss.find_syntax_plain_text(),
        _ => None,
    };

    if let Some(name) = canonical {
        if let Some(syn) = ss.find_syntax_by_name(name) {
            return syn;
        }
    }
    ss.find_syntax_by_token(raw)
        .or_else(|| ss.find_syntax_by_name(raw))
        .or_else(|| ss.find_syntax_by_extension(&lower))
        .unwrap_or_else(|| ss.find_syntax_plain_text())
}

fn normalize_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn resolve_theme<'a>(ts: &'a EmbeddedLazyThemeSet, requested: &str) -> (&'static str, &'a Theme) {
    let want = normalize_key(requested);
    if !want.is_empty() {
        // Common aliases
        let alias = match want.as_str() {
            "onehalfdark" | "onedark" | "dark" => Some(EmbeddedThemeName::OneHalfDark),
            "onehalflight" | "light" => Some(EmbeddedThemeName::OneHalfLight),
            "dracula" => Some(EmbeddedThemeName::Dracula),
            "nord" => Some(EmbeddedThemeName::Nord),
            "github" => Some(EmbeddedThemeName::Github),
            "inspiredgithub" => Some(EmbeddedThemeName::InspiredGithub),
            "monokai" | "monokaiextended" => Some(EmbeddedThemeName::MonokaiExtended),
            "solarizeddark" => Some(EmbeddedThemeName::SolarizedDark),
            "solarizedlight" => Some(EmbeddedThemeName::SolarizedLight),
            "base16oceandark" => Some(EmbeddedThemeName::Base16OceanDark),
            "base16eightiesdark" => Some(EmbeddedThemeName::Base16EightiesDark),
            "catppuccinmocha" | "catppuccin" => Some(EmbeddedThemeName::CatppuccinMocha),
            "catppuccinlatte" => Some(EmbeddedThemeName::CatppuccinLatte),
            _ => None,
        };
        if let Some(en) = alias {
            return (en.as_name(), ts.get(en));
        }
        for &en in EmbeddedLazyThemeSet::theme_names() {
            if normalize_key(en.as_name()) == want {
                return (en.as_name(), ts.get(en));
            }
        }
    }
    let fallback = EmbeddedThemeName::OneHalfDark;
    (fallback.as_name(), ts.get(fallback))
}

/// Highlights source code into per-line styled token runs ready for `framex` native Skia rich text.
pub fn highlight_code(code: &str, language: &str, theme_name: &str) -> Result<HighlightedCode, String> {
    let (ss, ts) = resources();
    let syntax = resolve_syntax(ss, language);
    let (resolved_theme_name, theme) = resolve_theme(ts, theme_name);

    let bg = theme
        .settings
        .background
        .map(|c| ColorRgba::new(c.r, c.g, c.b, c.a))
        .unwrap_or_else(|| ColorRgba::new(30, 34, 42, 255));
    let fg = theme
        .settings
        .foreground
        .map(|c| ColorRgba::new(c.r, c.g, c.b, c.a))
        .unwrap_or_else(|| ColorRgba::new(220, 223, 228, 255));

    let mut hl = HighlightLines::new(syntax, theme);
    let mut lines = Vec::new();
    let normalized = code.replace("\r\n", "\n");

    for (idx, raw_line) in LinesWithEndings::from(&normalized).enumerate() {
        let ranges = hl
            .highlight_line(raw_line, ss)
            .map_err(|e| format!("syntect highlight failed on line {}: {e}", idx + 1))?;
        let mut tokens: Vec<HighlightedToken> = Vec::new();
        for (style, slice) in ranges {
            let clean = slice.trim_end_matches('\n');
            if clean.is_empty() {
                continue;
            }
            let color = ColorRgba::new(
                style.foreground.r,
                style.foreground.g,
                style.foreground.b,
                style.foreground.a,
            );
            let bold = style.font_style.contains(FontStyle::BOLD);
            let italic = style.font_style.contains(FontStyle::ITALIC);
            let underline = style.font_style.contains(FontStyle::UNDERLINE);

            // Merge adjacent tokens with identical style to minimize Skia Paragraph runs
            if let Some(prev) = tokens.last_mut() {
                if prev.color == color
                    && prev.bold == bold
                    && prev.italic == italic
                    && prev.underline == underline
                {
                    prev.text.push_str(clean);
                    continue;
                }
            }
            tokens.push(HighlightedToken {
                text: clean.to_string(),
                color,
                bold,
                italic,
                underline,
            });
        }
        let plain_line = raw_line.trim_end_matches('\n').to_string();
        lines.push(HighlightedLine {
            line_number: idx + 1,
            text: plain_line,
            tokens,
        });
    }

    Ok(HighlightedCode {
        language: syntax.name.clone(),
        theme: resolved_theme_name.to_string(),
        background: bg,
        foreground: fg,
        line_count: lines.len(),
        lines,
    })
}
