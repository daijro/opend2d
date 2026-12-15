//! Round 44, text in the areas round 43 left out: every seed in [`EXT44_SEED`]..[`EXT44_END`] is built by
//! [`gen_text44_scene`]. The range is closed, like rounds 27, 29, 30 and 43.
//!
//! A scene draws horizontal text the way pages and editors do: ClearType weighted up (DrawText under its own rendering
//! params, glyph runs in every rendering mode, and text inside opacity layers with and without the ClearType
//! initialization); DrawTextLayout with inline-object placeholders, trimming with an ellipsis, decoration and size
//! ranges, typography features, line spacing and the GDI-compatible transform; hit-test points and ranges on those
//! layouts (the query channel); and many more locales, each with text in its own script.

use super::*;

pub const EXT44_SEED: u64 = 44_000;
pub const EXT44_END: u64 = 45_000;

/// Faces for this round: round 43's Latin and UI faces plus the ones the new scripts fall back to.
const FONTS44: [&str; 22] = ["Arial", "Times New Roman", "Consolas", "Segoe UI", "Calibri", "Comic Sans MS", "Courier New",
    "Georgia", "Impact", "Lucida Console", "Palatino Linotype", "Tahoma", "Trebuchet MS", "Verdana", "Bahnschrift",
    "Leelawadee UI", "Malgun Gothic", "Segoe UI Emoji", "Yu Gothic UI", "Nirmala UI", "Ebrima", "Segoe UI Symbol"];

/// One locale and a string in its script: the layout's locale picks the script's shaping, line breaking and fallback.
const SCRIPTS44: [(&str, &str); 25] = [
    ("en-us", "The quick brown fox jumps"), ("en-us", "fi fl ffi AVAWAY To"), ("de-de", "Größe Straße Äpfel"),
    ("fr-fr", "« Œuvre » déjà été"), ("tr-tr", "İstanbul ığüşöç"), ("pl-pl", "Zażółć gęślą jaźń"),
    ("ru-ru", "Съешь же ещё этих"), ("el-gr", "Ξεσκεπάζω την ψυχοφθόρα"), ("vi-vn", "Tiếng Việt có dấu"),
    ("he-il", "שלום עולם 123"), ("ar-eg", "مرحبا بالعالم 42"), ("fa-ir", "سلام دنیا ۱۲۳"),
    ("th-th", "ภาษาไทยง่ายนิดเดียว"), ("lo-la", "ພາສາລາວ"), ("km-kh", "ភាសាខ្មែរ"),
    ("hi-in", "हिन्दी पाठ का नमूना"), ("bn-in", "বাংলা লেখা"), ("ta-in", "தமிழ் உரை"), ("te-in", "తెలుగు వచనం"),
    ("si-lk", "සිංහල අකුරු"), ("am-et", "የአማርኛ ጽሑፍ"), ("zh-cn", "简体中文文本 abc"), ("zh-tw", "繁體中文文字 abc"),
    ("ja-jp", "日本語のテキスト abc"), ("ko-kr", "한국어 텍스트 abc"),
];

/// A text em, mostly where ClearType and GDI measuring matter, a few small and large.
fn size44(r: &mut Rng) -> f32 {
    match r.below(100) {
        0..=9 => 3.0 + r.unit() * 5.0,
        10..=84 => 8.0 + r.unit() * 28.0,
        85..=96 => 36.0 + r.unit() * 64.0,
        _ => 100.0 + r.unit() * 200.0,
    }
}

/// Mostly axis-aligned transforms (ClearType keeps its subpixel there), with scales, translations and a few turns.
fn transform44(r: &mut Rng, w: f32, h: f32) -> Value {
    let m: [f32; 4] = match r.below(10) {
        0..=3 => { let s = 0.5 + r.unit() * 2.0; [s, 0.0, 0.0, s] }
        4 => [0.75 + r.unit(), 0.0, 0.0, 0.75 + r.unit()],
        5 => [1.0, 0.0, 0.0, 1.0],
        6 => [-1.0, 0.0, 0.0, 1.0],
        7 => [0.0, 1.0, -1.0, 0.0],
        8 => [1.0, 0.0, *r.pick(&[0.2f32, -0.25]), 1.0],
        _ => { let a = r.unit() * std::f32::consts::TAU; [a.cos(), a.sin(), -a.sin(), a.cos()] }
    };
    let (cx, cy) = (r.unit() * w, r.unit() * h);
    json!([m[0], m[1], m[2], m[3], cx - (m[0] * cx + m[2] * cy), cy - (m[1] * cx + m[3] * cy)])
}

/// A text antialias mode with ClearType weighted up: 1 is CLEARTYPE.
fn aa44(r: &mut Rng, mode: u32) -> u32 {
    let aa = if r.chance(60) { 1 } else { r.below(4) };
    if aa_accepts(aa, mode) || r.chance(8) { aa } else { *r.pick(&[0u32, 1, 2]) }
}

pub fn gen_text44_scene(seed: u64) -> Value {
    gen_text_scene(seed, false)
}

/// Round 44's scene; with `effects` (round 45) a layout range may also carry a drawing-effect brush. Off, the generator
/// draws exactly as round 44 did, so its seeds keep their scenes.
pub(super) fn gen_text_scene(seed: u64, effects: bool) -> Value {
    let mut r = Rng::new_realistic(seed);
    let (w, h) = (*r.pick(&[64u32, 96, 128, 160, 192]), *r.pick(&[48u32, 64, 96, 128]));
    let (wf, hf) = (w as f32, h as f32);
    // An opaque clear mostly: ClearType over a translucent target falls back to grayscale.
    let clear = color(&mut r);
    let clear = if r.chance(85) { json!([clear[0], clear[1], clear[2], 1.0]) } else { clear };
    let mut ops: Vec<Value> = vec![json!({"op": "clear", "color": clear})];
    let mut brushes = Vec::new();
    for i in 0..1 + r.below(3) {
        brushes.push(brush25(&mut r, &mut ops, format!("t{i}"), wf, hf));
    }
    let mut scope: Vec<&'static str> = Vec::new();
    let pt = |r: &mut Rng, w: f32, h: f32| json!([r.unit() * w, r.unit() * h]);
    let mut mode_now = 0u32;
    for _ in 0..2 + r.below(5) {
        match r.below(20) {
            0..=2 => ops.push(json!({"op": "transform", "matrix": transform44(&mut r, wf, hf)})),
            3 if r.chance(50) => { // an opacity layer, sometimes initialized for ClearType
                ops.push(json!({"op": "push_layer", "bounds": rect(&mut r, wf, hf), "mask": Value::Null,
                    "opacity": if r.chance(50) { 1.0 } else { 0.3 + r.unit() * 0.7 }, "opacity_brush": Value::Null,
                    "mask_antialias": r.below(2), "mask_transform": Value::Null, "layer_options": r.below(2)}));
                scope.push("layer");
            }
            4 if r.chance(40) => { ops.push(json!({"op": "push_clip", "rect": rect(&mut r, wf, hf), "antialias": r.below(2)})); scope.push("clip"); }
            5 if !scope.is_empty() => { let k = scope.pop().unwrap(); ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }})); }
            6 if r.chance(30) => { let d = *r.pick(&[96.0f32, 120.0, 144.0, 168.0, 192.0]); ops.push(json!({"op": "set_dpi", "dpi": [d, d]})); }
            7..=11 => { // DrawTextLayout with the layout's own extras, hit-tested
                let (locale, t) = *r.pick(&SCRIPTS44);
                let n = t.encode_utf16().count().max(1) as u32;
                let em = size44(&mut r);
                let measuring = *r.pick(&[0u32, 0, 1, 2]);
                let (bw, bh) = (wf * (0.3 + r.unit() * 1.2), hf * (0.3 + r.unit() * 1.2));
                let rtl = matches!(locale, "he-il" | "ar-eg" | "fa-ir");
                let mut o = json!({"op": "text_layout", "text": t, "font": *r.pick(&FONTS44), "size": em,
                    "max_width": bw, "max_height": bh, "weight": *r.pick(&[300u32, 400, 400, 600, 700]), "style": r.below(3),
                    "stretch": *r.pick(&[3u32, 5, 5, 7]), "locale": locale, "measuring": measuring, "wrap": r.below(3),
                    "align": r.below(4), "para": r.below(3), "reading": if rtl && r.chance(70) { 1 } else { 0 }, "flow": 0,
                    "brush": r.pick(&brushes).clone(), "origin": pt(&mut r, wf, hf)});
                let m = o.as_object_mut().unwrap();
                if r.chance(40) {
                    let objs: Vec<Value> = (0..1 + r.below(2)).map(|_| {
                        let ih = em.abs().max(1.0) * (0.3 + r.unit() * 1.4);
                        json!({"position": r.below(n), "length": 1u32, "size": [em.abs().max(1.0) * (0.2 + r.unit() * 1.6), ih],
                            "baseline": ih * r.unit(), "supports_sideways": r.chance(30)})
                    }).collect();
                    m.insert("inline_objects".into(), json!(objs));
                }
                if r.chance(40) {
                    m.insert("trimming".into(), json!({"granularity": 1 + r.below(2), "ellipsis": r.chance(75),
                        "delimiter": if r.chance(20) { 32 } else { 0 }, "delimiter_count": r.below(2)}));
                }
                if r.chance(50) {
                    m.insert("hit_test_points".into(), json!((0..1 + r.below(4)).map(|_| [r.unit() * bw * 1.2 - bw * 0.1, r.unit() * bh * 1.2 - bh * 0.1]).collect::<Vec<_>>()));
                }
                if r.chance(50) {
                    m.insert("hit_test_ranges".into(), json!((0..1 + r.below(2)).map(|_| [r.below(n), 1 + r.below(n)]).collect::<Vec<_>>()));
                }
                if r.chance(55) {
                    let ranges: Vec<Value> = (0..1 + r.below(3)).map(|_| { let mut v = json!({"position": r.below(n), "length": 1 + r.below(n),
                        "size": if r.chance(30) { json!(size44(&mut r)) } else { Value::Null },
                        "weight": if r.chance(30) { json!(r.pick(&[400u32, 700])) } else { Value::Null },
                        "style": if r.chance(25) { json!(r.below(3)) } else { Value::Null },
                        "stretch": Value::Null,
                        "underline": if r.chance(55) { json!(r.chance(80)) } else { Value::Null },
                        "strikethrough": if r.chance(40) { json!(r.chance(80)) } else { Value::Null },
                        "family": if r.chance(20) { json!(*r.pick(&FONTS44)) } else { Value::Null }});
                        if effects && r.chance(60) {
                            v["brush"] = json!(r.pick(&brushes));
                        }
                        v
                    }).collect();
                    m.insert("ranges".into(), json!(ranges));
                }
                if r.chance(20) {
                    let tag = r.pick(&["liga", "kern", "smcp", "frac", "onum", "dlig", "case", "ss01", "tnum", "zero"]);
                    m.insert("features".into(), json!([{"position": 0u32, "length": n, "tag": tag, "value": r.below(2)}]));
                }
                if r.chance(25) {
                    let sp = em.abs().max(1.0) * (0.6 + r.unit() * 1.2);
                    m.insert("line_spacing".into(), json!([r.below(3), sp, sp * r.unit()]));
                }
                if measuring != 0 && r.chance(25) {
                    let s = 0.75 + r.unit() * 0.75;
                    m.insert("gdi_transform".into(), json!([s, 0.0, 0.0, s]));
                }
                ops.push(o);
            }
            12..=15 => { // DrawText, ClearType weighted, under its own rendering params
                let (locale, t) = *r.pick(&SCRIPTS44);
                let emoji = r.chance(10);
                let t = if emoji { *r.pick(&["A😀B 👍🏽", "日本😀語"]) } else { t };
                let (x, y) = (r.unit() * wf * 0.6, r.unit() * hf * 0.6);
                let mut o = json!({"op": "text", "text": t, "font": if emoji { "Segoe UI Emoji" } else { *r.pick(&FONTS44) }, "size": size44(&mut r),
                    "rect": [x, y, x + wf * (0.4 + r.unit()), y + hf * (0.4 + r.unit())], "brush": r.pick(&brushes).clone(),
                    "weight": *r.pick(&[400u32, 400, 600, 700]), "style": r.below(3), "locale": locale,
                    "antialias": aa44(&mut r, mode_now), "measuring": *r.pick(&[0u32, 0, 1, 2])});
                let m = o.as_object_mut().unwrap();
                if r.chance(50) {
                    m.insert("params".into(), json!([1.0 + r.unit() * 2.0, r.unit() * 2.0, r.unit() * 2.0, r.unit()]));
                    mode_now = 0;
                }
                if emoji { m.insert("options".into(), json!(4 | r.below(2))); } else if r.chance(25) { m.insert("options".into(), json!(r.below(4))); }
                if r.chance(30) { m.insert("overload".into(), json!("layout")); }
                ops.push(o);
            }
            16..=18 => { // DrawGlyphRun in every rendering mode, ClearType weighted
                let mode = r.below(8);
                let aa = aa44(&mut r, mode);
                mode_now = mode;
                let (_, t) = *r.pick(&SCRIPTS44[..9]);
                ops.push(json!({"op": "glyph_run", "text": t, "font": *r.pick(&FONTS44[..18]), "size": size44(&mut r),
                    "weight": *r.pick(&[400u32, 700]), "style": r.below(3), "baseline": pt(&mut r, wf, hf),
                    "brush": r.pick(&brushes).clone(), "antialias": aa, "measuring": *r.pick(&[0u32, 1, 2]), "rendering_mode": mode,
                    "grid_fit": r.below(3), "simulations": r.below(4)}));
            }
            _ => {}
        }
    }
    while let Some(k) = scope.pop() {
        ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }}));
    }
    let dpi = *r.pick(&[96.0f32, 96.0, 120.0, 144.0, 168.0, 192.0]);
    json!({"version": 2, "size": [w, h], "dpi": dpi, "ops": ops})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every seed of the round builds a scene the scene reader accepts.
    #[test]
    fn round44_scenes_validate() {
        let dir = std::env::temp_dir().join(format!("r44-validate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for s in EXT44_SEED..EXT44_END {
            let p = dir.join("s.json");
            std::fs::write(&p, serde_json::to_string(&gen_text44_scene(s)).unwrap()).unwrap();
            crate::read_scene(&p).unwrap_or_else(|e| panic!("seed {s}: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
