//! Round 43, text under turns, slants and odd DPIs: every seed in [`EXT43_SEED`]..[`EXT43_END`] is built by
//! [`gen_text43_scene`]. The range is closed, like rounds 27, 29 and 30.
//!
//! A scene draws text the way the earlier text rounds rarely reached: vertical layouts (both reading and both flow
//! directions) of mixed CJK, Latin, digits and emoji; layouts and DrawText under quarter turns, half turns, slants and
//! mirrors; the GDI-classic and GDI-natural measuring modes weighted up; glyph runs with the bold and oblique
//! simulations under every rendering mode; COLR, sbix and OT-SVG colour faces and Segoe UI Emoji under the same
//! transforms; and target and mid-frame DPIs off the usual 96/120/144/192 set.

use super::*;

pub const EXT43_SEED: u64 = 43_000;
pub const EXT43_END: u64 = 44_000;

/// Faces for this round: the round-25 set less the unknown family, plus the CJK, symbol and Indic faces vertical
/// layouts and fallback reach.
const FONTS43: [&str; 24] = ["Arial", "Times New Roman", "Consolas", "Segoe UI", "Calibri", "Comic Sans MS", "Courier New",
    "Georgia", "Impact", "Lucida Console", "Palatino Linotype", "Tahoma", "Trebuchet MS", "Verdana", "Bahnschrift",
    "Leelawadee UI", "Malgun Gothic", "Segoe UI Emoji", "Arial Black", "Yu Gothic UI", "Yu Gothic", "Segoe UI Symbol",
    "Nirmala UI", "Ebrima"];

/// Mixed-script strings: CJK with Latin words and digits (rotated runs inside upright ones in a vertical layout),
/// kana and Hangul, punctuation that rotates or stays upright, emoji, and plain Latin with kerning and descenders.
const TEXT43: [&str; 22] = ["日本 abc テキスト 12 語", "縦書き の テスト", "東京 Tokyo 2024", "かな ABC カナ 123", "한국어 abc 텍스트",
    "語「引用」、句読点。", "日本😀語", "Hamburg xyz", "gypsy jay", "The quick brown fox", "iiiillll WWMM", "0123456789",
    "café résumé", "Ωμέγα λόγος", "abc אבג 123", "مرحبا 42", "→ € ™ ½", "A😀B 👍🏽", "trail ", " lead", "x", "テキスト 日本 abc 語 "];

/// A target or mid-frame DPI: the usual set and the odd ones between.
fn dpi43(r: &mut Rng) -> f32 {
    *r.pick(&[72.0f32, 96.0, 96.0, 108.0, 120.0, 132.0, 144.0, 150.0, 168.0, 192.0, 200.0, 216.0, 240.0])
}

/// A text em, mostly the hinted range where GDI measuring and grid fitting matter.
fn size43(r: &mut Rng) -> f32 {
    match r.below(100) {
        0..=9 => 1.0 + r.unit() * 5.0,
        10..=79 => 6.0 + r.unit() * 30.0,
        80..=94 => 36.0 + r.unit() * 90.0,
        _ => 130.0 + r.unit() * 250.0,
    }
}

/// A transform weighted to the turns and slants text handles specially, pivoted about a point of the target.
fn transform43(r: &mut Rng, w: f32, h: f32) -> Value {
    let m: [f32; 4] = match r.below(12) {
        0 | 1 => [0.0, 1.0, -1.0, 0.0],
        2 => [0.0, -1.0, 1.0, 0.0],
        3 => [-1.0, 0.0, 0.0, -1.0],
        4 | 5 => [1.0, 0.0, *r.pick(&[0.2f32, 0.25, 0.33984375, 0.35, 0.5, -0.3]), 1.0],
        6 => [1.0, *r.pick(&[0.2f32, 0.25, -0.35]), 0.0, 1.0],
        7 => [-1.0, 0.0, 0.0, 1.0],
        8 => [1.0, 0.0, 0.0, -1.0],
        9 => { let s = 0.6 + r.unit() * 1.8; [0.0, s, -s, 0.0] }
        _ => {
            let a = r.unit() * std::f32::consts::TAU;
            [a.cos(), a.sin(), -a.sin(), a.cos()]
        }
    };
    let (cx, cy) = (r.unit() * w, r.unit() * h);
    json!([m[0], m[1], m[2], m[3], cx - (m[0] * cx + m[2] * cy), cy - (m[1] * cx + m[3] * cy)])
}

/// GDI-classic and GDI-natural measuring weighted up.
fn measuring43(r: &mut Rng) -> u32 {
    *r.pick(&[0u32, 1, 1, 1, 2, 2])
}

pub fn gen_text43_scene(seed: u64) -> Value {
    let mut r = Rng::new_realistic(seed);
    let (w, h) = (*r.pick(&[48u32, 64, 96, 128, 160]), *r.pick(&[48u32, 64, 96, 128, 160]));
    let (wf, hf) = (w as f32, h as f32);
    let clear = color(&mut r);
    let clear = if r.chance(70) { json!([clear[0], clear[1], clear[2], 1.0]) } else { clear };
    let mut ops: Vec<Value> = vec![json!({"op": "clear", "color": clear})];
    let mut brushes = Vec::new();
    for i in 0..1 + r.below(3) {
        brushes.push(brush25(&mut r, &mut ops, format!("t{i}"), wf, hf));
    }
    let mut scope: Vec<&'static str> = Vec::new();
    let pt = |r: &mut Rng, w: f32, h: f32| json!([r.unit() * w, r.unit() * h]);
    let mut mode_now = 0u32;
    for _ in 0..2 + r.below(6) {
        match r.below(20) {
            0..=3 => ops.push(json!({"op": "transform", "matrix": transform43(&mut r, wf, hf)})),
            4 if r.chance(40) => { ops.push(json!({"op": "push_clip", "rect": rect(&mut r, wf, hf), "antialias": r.below(2)})); scope.push("clip"); }
            5 if !scope.is_empty() => { let k = scope.pop().unwrap(); ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }})); }
            6 if r.chance(40) => { let d = dpi43(&mut r); ops.push(json!({"op": "set_dpi", "dpi": [d, d]})); }
            7..=11 => { // DrawTextLayout, mostly vertical
                let t = *r.pick(&TEXT43);
                let n = t.encode_utf16().count().max(1) as u32;
                let (reading, flow) = if r.chance(60) { (2 + r.below(2), 2 + r.below(2)) } else { (r.below(2), r.below(2)) };
                let font = if r.chance(35) { *r.pick(&["Yu Gothic UI", "Malgun Gothic", "Yu Gothic"]) } else { *r.pick(&FONTS43) };
                let em = size43(&mut r);
                let mut o = json!({"op": "text_layout", "text": t, "font": font, "size": em,
                    "max_width": wf * (0.3 + r.unit()), "max_height": hf * (0.3 + r.unit() * 1.2),
                    "weight": *r.pick(&[300u32, 400, 400, 700, 900]), "style": r.below(3), "stretch": 5, "locale": *r.pick(&["ja-jp", "ja-jp", "ko-kr", "en-us"]),
                    "measuring": measuring43(&mut r), "wrap": r.below(2), "align": r.below(3), "para": r.below(3), "reading": reading, "flow": flow,
                    "brush": r.pick(&brushes).clone(), "origin": pt(&mut r, wf, hf)});
                let m = o.as_object_mut().unwrap();
                if r.chance(25) {
                    let ranges: Vec<Value> = (0..1 + r.below(2)).map(|_| json!({"position": r.below(n), "length": 1 + r.below(n),
                        "size": if r.chance(40) { json!(size43(&mut r)) } else { Value::Null },
                        "weight": if r.chance(40) { json!(r.pick(&[400u32, 700])) } else { Value::Null },
                        "style": if r.chance(40) { json!(r.below(3)) } else { Value::Null },
                        "stretch": Value::Null, "underline": Value::Null, "strikethrough": Value::Null,
                        "family": if r.chance(30) { json!(*r.pick(&FONTS43)) } else { Value::Null }})).collect();
                    m.insert("ranges".into(), json!(ranges));
                }
                ops.push(o);
            }
            12..=14 => { // DrawText
                let t = *r.pick(&TEXT43);
                let emoji = t.chars().any(|c| c as u32 >= 0x1F000);
                let font = if emoji && r.chance(50) { "Segoe UI Emoji" } else { *r.pick(&FONTS43) };
                let (x, y) = (r.unit() * wf, r.unit() * hf);
                let mut o = json!({"op": "text", "text": t, "font": font, "size": size43(&mut r),
                    "rect": [x, y, x + wf * (0.4 + r.unit()), y + hf * (0.4 + r.unit())], "brush": r.pick(&brushes).clone(),
                    "weight": *r.pick(&[400u32, 400, 600, 700]), "style": r.below(3), "locale": *r.pick(&LOCALES25),
                    "antialias": aa25(&mut r, mode_now), "measuring": measuring43(&mut r)});
                let m = o.as_object_mut().unwrap();
                if emoji && r.chance(70) { m.insert("options".into(), json!(4 | (r.below(2) & 1))); }
                else if r.chance(20) { m.insert("options".into(), json!(r.below(4))); }
                ops.push(o);
            }
            15..=16 => { // DrawGlyphRun with simulations under every rendering mode
                let mode = if r.chance(40) { *r.pick(&[2u32, 3]) } else { r.below(8) };
                let aa = aa25(&mut r, mode);
                mode_now = mode;
                ops.push(json!({"op": "glyph_run", "text": *r.pick(&TEXT43[..14]), "font": *r.pick(&FONTS43[..18]), "size": size43(&mut r),
                    "weight": *r.pick(&[400u32, 700]), "style": r.below(3), "baseline": pt(&mut r, wf, hf),
                    "brush": r.pick(&brushes).clone(), "antialias": aa, "measuring": measuring43(&mut r), "rendering_mode": mode,
                    "grid_fit": r.below(3), "simulations": r.below(4)}));
            }
            17 => { // a COLR font
                let colr2 = r.chance(50);
                let t: String = (0..1 + r.below(3)).map(|_| *r.pick(if colr2 { &['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'][..] } else { &['a', 'b', 'c', 'd', 'e', 'f'][..] })).collect();
                let c = color(&mut r);
                ops.push(json!({"op": "color_glyph_run", "font": font_bytes(if colr2 { "colr2" } else { "colr3" }), "text": t,
                    "em_size": 6.0 + r.unit() * 90.0, "baseline": pt(&mut r, wf, hf), "palette": 0,
                    "color": [c[0], c[1], c[2], 1.0], "with_color_support": r.chance(70)}));
            }
            18 => { // an sbix or OT-SVG font
                let t = *r.pick(&["A", "AA", "A A"]);
                if r.chance(60) {
                    ops.push(json!({"op": "color_bitmap_glyph_run", "font": font_bytes("sbix"), "text": t, "em_size": 6.0 + r.unit() * 100.0,
                        "baseline": pt(&mut r, wf, hf), "glyph_format": "png"}));
                } else {
                    let c = color(&mut r);
                    ops.push(json!({"op": "svg_glyph_run", "font": font_bytes("svg"), "text": t, "em_size": 6.0 + r.unit() * 100.0,
                        "baseline": pt(&mut r, wf, hf), "color": [c[0], c[1], c[2], 1.0]}));
                }
            }
            _ => {}
        }
    }
    while let Some(k) = scope.pop() {
        ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }}));
    }
    let dpi = dpi43(&mut r);
    json!({"version": 2, "size": [w, h], "dpi": dpi, "ops": ops})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every seed of the round builds a scene the scene reader accepts.
    #[test]
    fn round43_scenes_validate() {
        let dir = std::env::temp_dir().join(format!("r43-validate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for s in EXT43_SEED..EXT43_END {
            let p = dir.join("s.json");
            std::fs::write(&p, serde_json::to_string(&gen_text43_scene(s)).unwrap()).unwrap();
            crate::read_scene(&p).unwrap_or_else(|e| panic!("seed {s}: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
