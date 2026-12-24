//! The prompt as the pipeline writes it and its tokenizer is given it: MossSoundEffectPipeline's
//! `"{prompt.strip()} duration: {seconds:.1f}s"` (the training-time suffix), then WanPrompter's HuggingfaceTokenizer
//! clean='whitespace' - `whitespace_clean(basic_clean(text))`: ftfy.fix_text, html.unescape twice, whitespace runs to
//! one space, stripped. ftfy is followed for what a typed prompt meets (curly quotes, the Latin ligatures, full-width
//! ASCII and the ideographic space - a Chinese prompt's punctuation -, line breaks, control characters); its mojibake
//! repair and NFC normalisation are not done (a prompt typed in UTF-8 needs neither).

/// The prompt with its duration, as the pipeline formats it (seconds already rounded to tenths)
pub fn with_duration(prompt: &str, seconds: f32) -> String {
    format!("{} duration: {:.1}s", prompt.trim(), seconds)
}

/// ftfy's fixes a typed prompt can need (see the module's note)
fn fix_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            // terminal escapes (ESC [ ... letter)
            '\u{1b}' if chars.peek() == Some(&'[') => {
                chars.next();
                for d in chars.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            '\u{02bc}' | '\u{2018}'..='\u{201b}' => out.push('\''),
            '\u{201c}'..='\u{201f}' => out.push('"'),
            '\u{fb00}' => out.push_str("ff"),
            '\u{fb01}' => out.push_str("fi"),
            '\u{fb02}' => out.push_str("fl"),
            '\u{fb03}' => out.push_str("ffi"),
            '\u{fb04}' => out.push_str("ffl"),
            '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
            '\u{0132}' => out.push_str("IJ"),
            '\u{0133}' => out.push_str("ij"),
            '\u{3000}' => out.push(' '),
            '\u{ff01}'..='\u{ff5e}' => out.push(char::from_u32(c as u32 - 0xff01 + 0x21).unwrap_or(c)),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            '\u{2028}' | '\u{2029}' | '\u{85}' => out.push('\n'),
            '\u{0}'..='\u{8}' | '\u{b}' | '\u{e}'..='\u{1f}' | '\u{7f}' | '\u{206a}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffc}' => {}
            _ => out.push(c),
        }
    }
    out
}

/// html.unescape: the named references a prompt meets and the numeric ones
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let end = tail[1..].find(|c: char| !(c.is_ascii_alphanumeric() || c == '#')).map(|j| j + 1).unwrap_or(tail.len());
        let name = &tail[1..end];
        let semi = tail[end..].starts_with(';');
        let ch = if let Some(num) = name.strip_prefix('#') {
            let v = if let Some(h) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) { u32::from_str_radix(h, 16).ok() } else { num.parse().ok() };
            v.and_then(char::from_u32).map(|c| c.to_string())
        } else {
            match name {
                "amp" => Some("&".into()),
                "lt" => Some("<".into()),
                "gt" => Some(">".into()),
                "quot" => Some("\"".into()),
                "apos" if semi => Some("'".into()),
                "nbsp" => Some("\u{a0}".into()),
                _ => None,
            }
        };
        match ch {
            Some(c) if !name.is_empty() => {
                out.push_str(&c);
                rest = &tail[end + usize::from(semi)..];
            }
            _ => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// WanPrompter's clean='whitespace'
pub fn clean(s: &str) -> String {
    let t = unescape(&unescape(&fix_text(s)));
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_is_the_pipelines() {
        // as the reference run formatted it (reference/mosssfx/ref.py text.json)
        assert_eq!(with_duration(" A single leather boot steps firmly onto a damp stone floor. ", 3.0),
                   "A single leather boot steps firmly onto a damp stone floor. duration: 3.0s");
        assert_eq!(with_duration("rain", 12.5), "rain duration: 12.5s");
        assert_eq!(clean("  a\t\u{201c}dog\u{201d}  barks&amp;howls\n"), "a \"dog\" barks&howls");
        assert_eq!(clean("雨声\u{ff0c}雷声\u{3000}远处"), "雨声,雷声 远处");
        assert_eq!(clean("&amp;amp; &#65;&nosuch;"), "& A&nosuch;");
    }
}
