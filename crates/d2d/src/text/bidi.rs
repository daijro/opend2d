//! DirectWrite's bidi analysis (`IDWriteTextAnalyzer::AnalyzeBidi`): each run of the text's explicit embedding level and
//! resolved level.

use unicode_bidi::{BidiInfo, Level};

/// A run of bidi analysis: UTF-16 position and length, its explicit embedding level and its resolved level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BidiRun {
    pub pos: u32,
    pub len: u32,
    pub explicit: u8,
    pub resolved: u8,
}

/// `AnalyzeBidi` over `units` in a paragraph of direction `rtl`, by the bidi algorithm before isolates: an isolate
/// control is removed as a boundary neutral is. A removed character (an embedding control, a boundary neutral) takes
/// the resolved level of the character before it, the paragraph's at the start; an embedding control's explicit level
/// is the one it opens and a pop's the one it closes (VM `AnalyzeBidi`: RLE 'אבג abc' PDF ' def' left to right is
/// explicit 1 resolved 0 for RLE, 1 and 1, 1 and 2 through PDF, then 0; RLI 'אבג' PDI ' abc' resolves PDI with the
/// Hebrew at explicit 0).
pub fn bidi_runs(units: &[u16], rtl: bool) -> Vec<BidiRun> {
    let para = rtl as u8;
    // Each character: UTF-16 position and length, the character analysed (an isolate control or a noncharacter as a
    // boundary neutral, an unpaired surrogate as U+FFFD).
    let chars: Vec<(u32, u32, char)> = {
        let mut pos = 0u32;
        char::decode_utf16(units.iter().copied())
            .map(|r| {
                let (len, ch) = match r {
                    Ok(c) if matches!(c, '\u{2066}'..='\u{2069}' | '\u{FDD0}'..='\u{FDEF}') || c as u32 & 0xFFFE == 0xFFFE => (c.len_utf16() as u32, '\u{200B}'),
                    Ok(c) => (c.len_utf16() as u32, c),
                    Err(_) => (1, '\u{FFFD}'),
                };
                let p = pos;
                pos += len;
                (p, len, ch)
            })
            .collect()
    };
    let text: String = chars.iter().map(|c| c.2).collect();
    let info = BidiInfo::new(&text, Some(if rtl { Level::rtl() } else { Level::ltr() }));
    // Explicit levels: the embedding stack of the explicit codes (at most depth 61, an overflowing push ignored).
    let mut stack: Vec<u8> = vec![para];
    let mut overflow = 0u32;
    let mut out: Vec<BidiRun> = Vec::new();
    let mut prev_resolved = para;
    let mut byte = 0usize;
    for &(pos, len, ch) in &chars {
        let top = *stack.last().unwrap_or(&para);
        let explicit = match ch {
            '\u{202A}' | '\u{202D}' | '\u{202B}' | '\u{202E}' => {
                let odd = matches!(ch, '\u{202B}' | '\u{202E}');
                let next = if odd { (top + 1) | 1 } else { (top + 2) & !1 };
                if next <= 61 && overflow == 0 {
                    stack.push(next);
                    next
                } else {
                    overflow += 1;
                    top
                }
            }
            '\u{202C}' => {
                if overflow > 0 {
                    overflow -= 1;
                } else if stack.len() > 1 {
                    stack.pop();
                }
                top
            }
            _ => top,
        };
        let removed = matches!(ch, '\u{202A}'..='\u{202E}') || matches!(unicode_bidi::bidi_class(ch), unicode_bidi::BidiClass::BN);
        let resolved = if removed { prev_resolved } else { info.levels[byte].number() };
        prev_resolved = resolved;
        byte += ch.len_utf8();
        match out.last_mut() {
            Some(r) if r.explicit == explicit && r.resolved == resolved => r.len += len,
            _ => out.push(BidiRun { pos, len, explicit, resolved }),
        }
    }
    out
}
