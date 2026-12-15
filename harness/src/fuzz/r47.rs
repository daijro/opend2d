//! Round 47, printing: every seed in [`EXT47_SEED`]..[`EXT47_END`] is built by [`gen_print_scene`]. The range is closed,
//! like round 46's.
//!
//! A scene records a command list from two or three themes and prints it as one XPS page (`ID2D1PrintControl`), so the
//! differ compares the page native writes. The themes are round 46's (effect chains, strokes, geometry operations,
//! meshes, layers, opacity masks, ink, sprites) and three more: glyph runs and laid-out text in several fonts and
//! scripts, command lists drawn as images, and axis-aligned clips. Most scenes take realistic values; a fifth the
//! adversarial ones. The list is drawn onto the target too, so its pixels are compared as well.

use super::r46::{self, Res};
use super::*;

pub const EXT47_SEED: u64 = 47_000;
pub const EXT47_END: u64 = 48_000;

const FONTS: [&str; 5] = ["Arial", "Times New Roman", "Segoe UI", "Courier New", "Georgia"];
const TEXTS: [&str; 8] = ["Hello", "AV ffi Wa", "Print 47", "jumpy fox", "\u{645}\u{631}\u{62d}\u{628}\u{627}", "\u{5e9}\u{5dc}\u{5d5}\u{5dd}", "x\u{301}e\u{308}", "Q.1, 2; 3!"];

/// Glyph runs and laid-out text: a font, a string, an em size and a baseline or layout box, any brush, every measuring
/// mode, a world transform at times.
fn text47(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    for _ in 0..1 + r.below(3) {
        let b = if res.brushes.is_empty() || r.chance(40) { r46::brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
        if r.chance(25) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        let (font, text) = (*r.pick(&FONTS), *r.pick(&TEXTS));
        let sz = r46::uf(r, 6.0, 32.0);
        let size = if r.chance(80) { json!(sz) } else { r.coord(0.5, 96.0) };
        if r.chance(60) {
            ops.push(json!({"op": "glyph_run", "text": text, "font": font, "size": finite(size.clone()), "baseline": finite(json!([r.coord(0.0, w * 0.5), r.coord(sz, h)])),
                "brush": b, "style": r.pick(&[0u32, 0, 2]), "weight": r.pick(&[400u32, 400, 700]), "simulations": r.below(2),
                "measuring": r.below(3), "rendering_mode": 0, "grid_fit": 0, "antialias": 0}));
        } else {
            let x0 = r46::uf(r, 0.0, w * 0.5);
            let y0 = r46::uf(r, 0.0, h * 0.5);
            ops.push(json!({"op": "text", "text": text, "font": font, "size": size, "rect": [x0, y0, x0 + r46::uf(r, 8.0, w), y0 + r46::uf(r, 8.0, h)],
                "brush": b, "weight": r.pick(&[400u32, 400, 700]), "style": r.pick(&[0u32, 0, 2]),
                "locale": r.pick(&["en-US", "ar-EG", "he-IL"]), "antialias": 0, "measuring": r.below(3)}));
        }
    }
}

/// A command list of a few primitives drawn as an image: an offset, sometimes an image rectangle or a world transform,
/// mostly SOURCE_OVER.
fn nested47(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let id = res.id("cl");
    let mut inner = Vec::new();
    for _ in 0..1 + r.below(3) {
        let b = r46::brush46(r, &mut inner, res, w, h);
        inner.push(json!({"op": "primitive", "shape": shape(r, w, h), "brush": b, "width": if r.chance(25) { json!(r.coord(0.5, 6.0)) } else { Value::Null }}));
    }
    ops.push(json!({"op": "command_list", "id": id, "ops": inner}));
    for _ in 0..1 + r.below(2) {
        if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        let mut d = json!({"op": "draw_image", "image": id.clone(), "offset": [r.coord(-8.0, w * 0.5), r.coord(-8.0, h * 0.5)],
            "interpolation": r.pick(&INTERPS6), "composite": match r.below(10) { 0 => 1, 1 => r.below(13), _ => 0 }});
        if r.chance(30) { d["image_rect"] = finite(rect(r, w, h)); }
        ops.push(d);
    }
}

/// Axis-aligned clips, antialiased or aliased, around a few primitives, under a world transform at times.
fn clips47(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let depth = 1 + r.below(2);
    for _ in 0..depth {
        if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        ops.push(json!({"op": "push_clip", "rect": rect(r, w, h), "antialias": r.below(2)}));
        for _ in 0..1 + r.below(2) {
            let b = if res.brushes.is_empty() || r.chance(30) { r46::brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
            ops.push(json!({"op": "primitive", "shape": shape(r, w, h), "brush": b, "width": if r.chance(25) { json!(r.coord(0.5, 6.0)) } else { Value::Null }}));
        }
    }
    for _ in 0..depth { ops.push(json!({"op": "pop_clip"})); }
}

pub fn gen_print_scene(seed: u64) -> Value {
    let mut r = if seed % 5 == 4 { Rng::new(seed) } else { Rng::new_realistic(seed) };
    (r.2, r.3) = (true, true);
    let (w, h) = (*r.pick(&[32u32, 48, 64, 96]), *r.pick(&[32u32, 48, 64, 96]));
    let (wf, hf) = (w as f32, h as f32);
    let mut list = Vec::new();
    let mut res = Res::default();
    if r.chance(50) { let o = r.chance(60); r46::bitmap46(&mut r, &mut list, &mut res, o); }
    for _ in 0..1 + r.below(2) { r46::brush46(&mut r, &mut list, &mut res, wf, hf); }
    for _ in 0..2 + r.below(2) {
        if r.chance(20) { list.push(json!({"op": "transform", "matrix": transform(&mut r)})); }
        if r.chance(5) { list.push(json!({"op": "blend", "mode": r.below(5)})); }
        match r.below(11) {
            0 => r46::effect_chain46(&mut r, &mut list, &mut res, wf, hf),
            1 => r46::strokes46(&mut r, &mut list, &mut res, wf, hf),
            2 => r46::geometry_ops46(&mut r, &mut list, &mut res, wf, hf),
            3 => r46::mesh46(&mut r, &mut list, &mut res, wf, hf),
            4 => r46::layers46(&mut r, &mut list, &mut res, wf, hf),
            5 => r46::opacity_mask46(&mut r, &mut list, &mut res, wf, hf),
            6 => r46::ink46(&mut r, &mut list, &mut res, wf, hf),
            7 => r46::sprites46(&mut r, &mut list, &mut res, wf, hf),
            8 => text47(&mut r, &mut list, &mut res, wf, hf),
            9 => nested47(&mut r, &mut list, &mut res, wf, hf),
            _ => clips47(&mut r, &mut list, &mut res, wf, hf),
        }
        if r.chance(15) { list.push(json!({"op": "transform", "matrix": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]})); }
        if r.chance(5) { list.push(json!({"op": "blend", "mode": 0})); }
    }
    let page = if r.chance(80) { [wf, hf] } else { [r46::uf(&mut r, 8.0, 200.0), r46::uf(&mut r, 8.0, 200.0)] };
    let ops = vec![
        json!({"op": "clear", "color": color(&mut r)}),
        json!({"op": "command_list", "id": "page", "ops": list}),
        json!({"op": "draw_image", "image": "page", "offset": [0.0, 0.0], "interpolation": 1, "composite": 0}),
        json!({"op": "print", "list": "page", "page": page, "font_subset": r.below(3)}),
    ];
    let dpi = *r.pick(&[96.0f32, 96.0, 96.0, 120.0, 144.0]);
    json!({"version": 2, "size": [w, h], "dpi": dpi, "ops": ops})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-47 scenes parse as harness scenes, the same each time.
    #[test]
    fn r47_scenes_parse() {
        for s in EXT47_SEED..EXT47_END {
            let v = gen_scene(s);
            crate::read_scene_value(&v).unwrap_or_else(|e| panic!("seed {s}: {e}"));
            assert_eq!(v, gen_scene(s), "seed {s} not deterministic");
        }
    }
}
