//! DirectWrite's script analysis (`IDWriteTextAnalyzer::AnalyzeScript`): the text itemized into runs of one script, each
//! with DirectWrite's script id and whether it shapes to nothing visible.

use unicode_script::{Script, UnicodeScript};

/// DirectWrite's script ids: the ISO 15924 code of each id, in id order (VM `GetScriptProperties` over every id it
/// answers: 164, `Zzzz` unknown, `Zyyy` common and `Zinh` inherited first).
pub const SCRIPT_CODES: [&str; 164] = [
    "Zzzz", "Zyyy", "Zinh", "Arab", "Armn", "Avst", "Bali", "Bamu", "Batk", "Beng", "Bopo", "Brah", "Brai", "Bugi", "Buhd", "Cans",
    "Cari", "Cham", "Cher", "Copt", "Xsux", "Cprt", "Cyrl", "Dsrt", "Deva", "Egyp", "Ethi", "Geor", "Glag", "Goth", "Grek", "Gujr",
    "Guru", "Hani", "Hang", "Hano", "Hebr", "Hira", "Armi", "Phli", "Prti", "Java", "Kthi", "Knda", "Kana", "Kali", "Khar", "Khmr",
    "Laoo", "Latn", "Lepc", "Limb", "Linb", "Lisu", "Lyci", "Lydi", "Mlym", "Mand", "Mtei", "Mong", "Mymr", "Talu", "Nkoo", "Ogam",
    "Olck", "Ital", "Xpeo", "Sarb", "Orkh", "Orya", "Osma", "Phag", "Phnx", "Rjng", "Runr", "Samr", "Saur", "Shaw", "Sinh", "Sund",
    "Sylo", "Syrc", "Tglg", "Tagb", "Tale", "Lana", "Tavt", "Taml", "Telu", "Thaa", "Thai", "Tibt", "Tfng", "Ugar", "Vaii", "Yiii",
    "Cakm", "Merc", "Mero", "Plrd", "Shrd", "Sora", "Takr", "Bass", "Aghb", "Dupl", "Elba", "Gran", "Khoj", "Sind", "Lina", "Mahj",
    "Mani", "Mend", "Modi", "Mroo", "Nbat", "Narb", "Perm", "Hmng", "Palm", "Pauc", "Phlp", "Sidd", "Tirh", "Wara", "Adlm", "Ahom",
    "Hluw", "Bhks", "Hatr", "Marc", "Mult", "Newa", "Hung", "Osge", "Sgnw", "Tang", "Gonm", "Nshu", "Soyo", "Zanb", "Dogr", "Gong",
    "Rohg", "Maka", "Medf", "Sogo", "Sogd", "Elym", "Hmnp", "Nand", "Wcho", "Chrs", "Diak", "Kits", "Yezi", "Cpmn", "Kawi", "Nagm",
    "Ougr", "Tnsa", "Toto", "Vith",
];

/// The id of the script with ISO 15924 code `code`, unknown (0) for one DirectWrite does not know.
pub fn script_id(code: &str) -> u16 {
    SCRIPT_CODES.iter().position(|&c| c == code).map_or(0, |i| i as u16)
}

/// A run of script analysis: UTF-16 position and length, DirectWrite's script id, and whether it shapes to nothing
/// visible (`DWRITE_SCRIPT_SHAPES_NO_VISUAL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScriptRun {
    pub pos: u32,
    pub len: u32,
    pub script: u16,
    pub no_visual: bool,
}

/// A format character (general category Cf).
fn format_char(c: u32) -> bool {
    matches!(c, 0x00AD | 0x0600..=0x0605 | 0x061C | 0x06DD | 0x070F | 0x0890..=0x0891 | 0x08E2 | 0x180E | 0x200B..=0x200F
        | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB | 0x110BD | 0x110CD | 0x13430..=0x1343F
        | 0x1BCA0..=0x1BCA3 | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F)
}

/// Shapes to nothing visible, a run of its own in the common script: a control, a line or paragraph separator, a
/// noncharacter, or a format character of no script of its own (VM `AnalyzeScript` of 'a', the character and 'b':
/// tab, NUL, U+0085, the bidi controls, ZWSP, the soft hyphen, word joiner, BOM, interlinear annotation, tag and
/// shorthand format controls, U+2028, U+2029, U+FFFE and U+FFFF; not ZWNJ, ZWJ, VS16 or CGJ, which are inherited, nor
/// ALM, U+180E or U+13430, which keep their scripts).
fn no_visual(ch: char) -> bool {
    let c = ch as u32;
    c < 0x20 || (0x7F..=0x9F).contains(&c) || c == 0x2028 || c == 0x2029 || (0xFDD0..=0xFDEF).contains(&c) || c & 0xFFFE == 0xFFFE
        || (format_char(c) && ch.script() == Script::Common)
}

/// `AnalyzeScript` over `units`: a no-visual character is a run of its own (consecutive ones together); between them a
/// common or inherited character takes the script before it, or at a run's start the one after it, and a stretch of
/// nothing else is unknown; an unassigned, private-use or unpaired surrogate unit is an unknown run of its own (VM
/// `AnalyzeScript`: '123 אבג abc' is Hebrew then Latin, '1.5%' and emoji alone unknown, 'a', U+0378, 'b' three runs).
pub fn script_runs(units: &[u16]) -> Vec<ScriptRun> {
    // Each character: (UTF-16 position, length, no-visual, Some(id) for a script of its own, None for common/inherited).
    let mut chars: Vec<(u32, u32, bool, Option<u16>)> = Vec::with_capacity(units.len());
    let mut pos = 0u32;
    for r in char::decode_utf16(units.iter().copied()) {
        let (len, nv, sc) = match r {
            Ok(ch) => {
                let nv = no_visual(ch);
                let sc = match ch.script() {
                    _ if nv => None,
                    Script::Common | Script::Inherited => None,
                    s => Some(script_id(s.short_name())),
                };
                (ch.len_utf16() as u32, nv, sc)
            }
            Err(_) => (1, false, Some(0)),
        };
        chars.push((pos, len, nv, sc));
        pos += len;
    }
    let mut out: Vec<ScriptRun> = Vec::new();
    let mut push = |pos: u32, len: u32, script: u16, no_visual: bool| match out.last_mut() {
        Some(r) if r.script == script && r.no_visual == no_visual && r.pos + r.len == pos => r.len += len,
        _ => out.push(ScriptRun { pos, len, script, no_visual }),
    };
    let mut i = 0;
    while i < chars.len() {
        if chars[i].2 {
            push(chars[i].0, chars[i].1, 1, true);
            i += 1;
            continue;
        }
        let end = chars[i..].iter().position(|c| c.2).map_or(chars.len(), |k| i + k);
        let mut cur = chars[i..end].iter().find_map(|c| c.3).unwrap_or(0);
        for c in &chars[i..end] {
            if let Some(s) = c.3 {
                cur = s;
            }
            push(c.0, c.1, cur, false);
        }
        i = end;
    }
    out
}
