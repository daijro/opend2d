//! Round 46, the non-text paths round 30 did not cover: every seed in [`EXT46_SEED`]..[`EXT46_END`] is built by
//! [`gen_broad_scene`]. The range is closed, like rounds 27, 29 and 30.
//!
//! A scene picks two or three themes and builds each in depth: effect chains (one- and two-input effects over bitmaps,
//! floods and each other, drawn under every interpolation and composite mode or used as image brushes), stroke styles
//! (named and custom dashes, every cap and join, miter limits around 1, dash offsets and the three transform types) on
//! geometries under world transforms, geometry groups, transformed and combined geometries and their realizations,
//! gradient meshes, layers with geometric masks and opacity brushes, opacity masks, ink and sprite batches. Most scenes
//! take realistic values; a fifth the adversarial ones.

use super::*;

pub const EXT46_SEED: u64 = 46_000;
pub const EXT46_END: u64 = 47_000;

#[derive(Default)]
pub(super) struct Res {
    pub(super) bitmaps: Vec<String>,
    pub(super) images: Vec<String>,
    pub(super) brushes: Vec<String>,
    pub(super) geoms: Vec<String>,
    pub(super) strokes: Vec<String>,
    uid: u32,
}
impl Res {
    pub(super) fn id(&mut self, p: &str) -> String {
        self.uid += 1;
        format!("{p}{}", self.uid)
    }
}

pub(super) fn uf(r: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo + r.unit() * (hi - lo)
}

pub(super) fn bitmap46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, opaque: bool) -> String {
    let b = res.id("bm");
    let (bw, bh) = (1 + r.below(24), 1 + r.below(24));
    let rgba: Vec<u8> = (0..bw * bh).flat_map(|_| {
        let a = if opaque { 255 } else { r.below(256) as u8 };
        [r.below(256) as u8, r.below(256) as u8, r.below(256) as u8, a]
    }).collect();
    ops.push(json!({"op": "bitmap", "id": b, "size": [bw, bh], "rgba": rgba}));
    res.bitmaps.push(b.clone());
    res.images.push(b.clone());
    b
}

/// A brush of any kind: solid, linear or radial gradient, bitmap brush or image brush.
pub(super) fn brush46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) -> String {
    let k = if res.images.is_empty() { r.below(3) } else { r.below(5) };
    let id = res.id(["s", "l", "r", "bb", "ib"][k as usize]);
    let o = match k {
        0 => json!({"op": "solid", "id": id, "color": color(r), "opacity": if r.chance(70) { 1.0 } else { r.unit() }}),
        1 => json!({"op": "linear", "id": id, "start": [r.coord(0.0, w), r.coord(0.0, h)], "end": [r.coord(0.0, w), r.coord(0.0, h)],
            "stops": stops(r), "gamma": r.below(2), "extend": r.pick(&EXTENDS), "opacity": r.unit()}),
        2 => json!({"op": "radial", "id": id, "center": [r.coord(0.0, w), r.coord(0.0, h)], "offset": [r.coord(-w * 0.2, w * 0.2), r.coord(-h * 0.2, h * 0.2)],
            "radius": [r.coord_pos(1.0, w), r.coord_pos(1.0, h)], "stops": stops(r), "gamma": r.below(2), "extend": r.pick(&EXTENDS), "opacity": r.unit()}),
        3 if !res.bitmaps.is_empty() => json!({"op": "bitmap_brush", "id": id, "bitmap": r.pick(&res.bitmaps).clone(),
            "extend": [r.pick(&EXTENDS), r.pick(&EXTENDS)], "interpolation": r.pick(&INTERPS6), "matrix": transform(r), "opacity": r.unit()}),
        _ => json!({"op": "image_brush", "id": id, "image": r.pick(&res.images).clone(), "source": [0.0, 0.0, r.coord(1.0, w), r.coord(1.0, h)],
            "extend": [r.pick(&EXTENDS), r.pick(&EXTENDS)], "interpolation": r.pick(&INTERPS6), "opacity": r.unit(), "matrix": transform(r)}),
    };
    ops.push(o);
    res.brushes.push(id.clone());
    id
}

pub(super) fn geometry46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) -> String {
    let g = res.id("g");
    let s = match r.below(4) { 0 => path(r, w, h), _ => shape(r, w, h) };
    ops.push(json!({"op": "geometry", "id": g, "shape": s}));
    res.geoms.push(g.clone());
    g
}

/// A stroke style: a named dash style or a custom array, every cap and join, a miter limit near 1 or larger, an offset and
/// a transform type.
pub(super) fn stroke46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res) -> String {
    let s = res.id("ss");
    let named = r.chance(40);
    let dashes: Vec<Value> = if named { vec![] } else { (0..r.below(6)).map(|_| json!(r.coord(0.0, 6.0))).collect() };
    let miter = if r.chance(40) { r.coord(0.5, 2.0) } else { r.coord(0.0, 20.0) };
    ops.push(json!({"op": "stroke", "id": s, "caps": [r.below(4), r.below(4), r.below(4)], "join": r.below(4), "miter": miter,
        "offset": r.coord(-4.0, 8.0), "dashes": dashes, "transform_type": r.below(3), "dash_style": if named { 1 + r.below(4) } else { 0 }}));
    res.strokes.push(s.clone());
    s
}

pub(super) fn effect_chain46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    if res.bitmaps.is_empty() || r.chance(30) { let o = r.chance(50); bitmap46(r, ops, res, o); }
    let mut last: Option<String> = None;
    for _ in 0..1 + r.below(4) {
        let (clsid, nin, props) = effect(r);
        let mut cands: Vec<String> = res.images.clone();
        if let Some(l) = &last { for _ in 0..3 { cands.push(l.clone()); } }
        let inputs: Vec<Value> = (0..nin).map(|i| if i == 0 { json!(last.clone().unwrap_or_else(|| r.pick(&cands).clone())) } else { json!(r.pick(&cands).clone()) }).collect();
        let e = res.id("fx");
        ops.push(json!({"op": "effect", "id": e, "clsid": clsid, "inputs": inputs, "properties": props}));
        res.images.push(e.clone());
        last = Some(e);
    }
    let last = last.unwrap();
    for _ in 0..1 + r.below(3) {
        if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        if r.chance(70) {
            let mut d = json!({"op": "draw_image", "image": last.clone(), "offset": [r.coord(-8.0, w), r.coord(-8.0, h)],
                "interpolation": r.pick(&INTERPS6), "composite": if r.chance(60) { 0 } else { r.below(14) }});
            if r.chance(30) { d["image_rect"] = finite(rect(r, w, h)); }
            ops.push(d);
        } else {
            let b = res.id("ib");
            ops.push(json!({"op": "image_brush", "id": b, "image": last.clone(), "source": [0.0, 0.0, r.coord(1.0, w), r.coord(1.0, h)],
                "extend": [r.pick(&EXTENDS), r.pick(&EXTENDS)], "interpolation": r.pick(&INTERPS6), "opacity": r.unit(), "matrix": transform(r)}));
            ops.push(json!({"op": "primitive", "shape": shape(r, w, h), "brush": b, "width": Value::Null}));
            res.brushes.push(b);
        }
    }
}

pub(super) fn strokes46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    for _ in 0..1 + r.below(3) { stroke46(r, ops, res); }
    for _ in 0..2 + r.below(4) {
        if r.chance(25) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        let g = if res.geoms.is_empty() || r.chance(50) { geometry46(r, ops, res, w, h) } else { r.pick(&res.geoms).clone() };
        let width = match r.below(5) { 0 => r.coord(0.0, 1.0), 1 => r.coord(8.0, 24.0), _ => r.coord(1.0, 8.0) };
        let style = if r.chance(85) { json!(r.pick(&res.strokes).clone()) } else { Value::Null };
        let b = if res.brushes.is_empty() || r.chance(20) { brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
        ops.push(json!({"op": "draw", "geometry": g, "brush": b, "width": width, "style": style}));
    }
}

pub(super) fn geometry_ops46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    for _ in 0..2 + r.below(3) { geometry46(r, ops, res, w, h); }
    for _ in 0..1 + r.below(4) {
        let g = match r.below(3) {
            0 => {
                let g = res.id("gg");
                let members: Vec<Value> = (0..2 + r.below(3)).map(|_| json!(r.pick(&res.geoms).clone())).collect();
                ops.push(json!({"op": "geometry_group", "id": g, "fill": r.below(2), "geometries": members}));
                g
            }
            1 => {
                let g = res.id("gt");
                ops.push(json!({"op": "geometry_transform", "id": g, "geometry": r.pick(&res.geoms).clone(), "matrix": finite(transform(r))}));
                g
            }
            _ => {
                let g = res.id("go");
                let operation = *r.pick(&["combine", "combine", "widen", "outline", "simplify"]);
                let mut o = json!({"op": "geometry_op", "id": g, "source": r.pick(&res.geoms).clone(), "operation": operation});
                match operation {
                    "combine" => { o["mode"] = json!(r.below(4)); o["other"] = json!(r.pick(&res.geoms).clone()); }
                    "widen" => {
                        o["width"] = finite(r.coord(0.5, 8.0));
                        if !res.strokes.is_empty() && r.chance(50) { o["style"] = json!(r.pick(&res.strokes).clone()); }
                    }
                    "simplify" => { o["mode"] = json!(r.below(2)); }
                    _ => {}
                }
                ops.push(o);
                g
            }
        };
        res.geoms.push(g);
    }
    for _ in 0..1 + r.below(3) {
        let b = if res.brushes.is_empty() || r.chance(25) { brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
        let g = r.pick(&res.geoms).clone();
        match r.below(3) {
            0 => ops.push(json!({"op": "fill", "geometry": g, "brush": b})),
            1 => {
                let rz = res.id("real");
                let stroked = r.chance(50);
                ops.push(json!({"op": "realize", "id": rz, "geometry": g,
                    "stroke_width": if stroked { json!(r.coord(0.5, 8.0)) } else { Value::Null },
                    "style": if stroked && !res.strokes.is_empty() && r.chance(50) { json!(r.pick(&res.strokes).clone()) } else { Value::Null },
                    "tolerance": if r.chance(40) { json!(r.coord(0.05, 2.0)) } else { Value::Null }}));
                if r.chance(40) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
                ops.push(json!({"op": "draw_realization", "realization": rz, "brush": b}));
            }
            _ => ops.push(json!({"op": "draw", "geometry": g, "brush": b, "width": r.coord(0.5, 6.0), "style": Value::Null})),
        }
    }
}

/// A gradient mesh: patches whose sixteen points perturb a grid over a rect, so most are well-formed.
pub(super) fn mesh46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let gm = res.id("gm");
    let patches: Vec<Value> = (0..1 + r.below(3)).map(|_| {
        let (x0, y0) = (uf(r, -w * 0.2, w * 0.6), uf(r, -h * 0.2, h * 0.6));
        let (pw, ph) = (uf(r, 2.0, w), uf(r, 2.0, h));
        let jitter = if r.chance(70) { 0.15 } else { 0.6 };
        let pts: Vec<Value> = (0..16).map(|i| {
            let (gx, gy) = ((i % 4) as f32 / 3.0, (i / 4) as f32 / 3.0);
            if !r.1 && r.chance(5) { return json!([r.coord(-w, 2.0 * w), r.coord(-h, 2.0 * h)]); }
            json!([x0 + pw * (gx + jitter * (r.unit() - 0.5)), y0 + ph * (gy + jitter * (r.unit() - 0.5))])
        }).collect();
        json!({"points": pts, "colors": (0..4).map(|_| color(r)).collect::<Vec<_>>(),
            "extend": [r.pick(&EXTENDS), r.pick(&EXTENDS), r.pick(&EXTENDS), r.pick(&EXTENDS)]})
    }).collect();
    ops.push(json!({"op": "gradient_mesh", "id": gm, "patches": patches}));
    if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
    ops.push(json!({"op": "draw_gradient_mesh", "mesh": gm}));
}

pub(super) fn layers46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let depth = 1 + r.below(3);
    for _ in 0..depth {
        let mask = if r.chance(75) { json!(if res.geoms.is_empty() || r.chance(40) { geometry46(r, ops, res, w, h) } else { r.pick(&res.geoms).clone() }) } else { Value::Null };
        let ob = if r.chance(35) && !res.brushes.is_empty() { json!(r.pick(&res.brushes).clone()) } else { Value::Null };
        let mt = if mask != Value::Null && r.chance(40) { finite(transform(r)) } else { Value::Null };
        let bounds = if r.chance(30) { json!([0.0, 0.0, w, h]) } else { rect(r, w, h) };
        ops.push(json!({"op": "push_layer", "bounds": bounds, "mask": mask, "opacity": if r.chance(40) { 1.0 } else { r.unit() },
            "opacity_brush": ob, "mask_antialias": r.below(2), "mask_transform": mt, "layer_options": r.below(4)}));
        for _ in 0..1 + r.below(3) {
            let b = if res.brushes.is_empty() || r.chance(30) { brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
            ops.push(json!({"op": "primitive", "shape": shape(r, w, h), "brush": b, "width": if r.chance(25) { json!(r.coord(0.5, 6.0)) } else { Value::Null }}));
        }
    }
    for _ in 0..depth { ops.push(json!({"op": "pop_layer"})); }
}

pub(super) fn opacity_mask46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let m = res.id("mask");
    let (mw, mh) = (1 + r.below(24), 1 + r.below(24));
    let rgba: Vec<u8> = (0..mw * mh * 4).map(|_| r.below(256) as u8).collect();
    ops.push(json!({"op": "bitmap", "id": m, "size": [mw, mh], "rgba": rgba}));
    let b = if res.brushes.is_empty() || r.chance(50) { brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
    ops.push(json!({"op": "antialias", "mode": 1}));
    if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
    let mut o = json!({"op": "fill_opacity_mask", "bitmap": m, "brush": b, "content": r.below(3), "dest": rect(r, w, h),
        "source": [r.coord(0.0, mw as f32 * 0.5), r.coord(0.0, mh as f32 * 0.5), r.coord(mw as f32 * 0.5, mw as f32), r.coord(mh as f32 * 0.5, mh as f32)]});
    if r.chance(30) { o["overload"] = json!("dc"); }
    if r.chance(15) { o["dest"] = Value::Null; }
    if r.chance(15) { o["source"] = Value::Null; }
    ops.push(o);
    ops.push(json!({"op": "antialias", "mode": 0}));
}

pub(super) fn ink46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let st = res.id("istyle");
    let nib = if r.chance(60) { let s = uf(r, 0.5, 6.0); json!([s, 0.0, 0.0, s * (0.5 + r.unit()), 0.0, 0.0]) } else { transform(r) };
    ops.push(json!({"op": "ink_style", "id": st, "nib_shape": r.below(2), "nib_transform": nib}));
    for _ in 0..1 + r.below(2) {
        let ink = res.id("ink");
        let pt = |r: &mut Rng| json!([r.coord(0.0, w), r.coord(0.0, h), r.coord(0.0, 4.0)]);
        let segs: Vec<Value> = (0..1 + r.below(6)).map(|_| json!({"p1": pt(r), "p2": pt(r), "end": pt(r)})).collect();
        ops.push(json!({"op": "ink", "id": ink, "start": pt(r), "segments": segs}));
        let b = if res.brushes.is_empty() || r.chance(40) { brush46(r, ops, res, w, h) } else { r.pick(&res.brushes).clone() };
        if r.chance(25) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
        ops.push(json!({"op": "draw_ink", "ink": ink, "brush": b, "style": if r.chance(80) { json!(st.clone()) } else { Value::Null }}));
    }
}

pub(super) fn sprites46(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let bm = if res.bitmaps.is_empty() || r.chance(50) { let o = r.chance(50); bitmap46(r, ops, res, o) } else { r.pick(&res.bitmaps).clone() };
    let sb = res.id("sb");
    let sprites: Vec<Value> = (0..1 + r.below(8)).map(|_| json!({
        "dest": rect(r, w, h),
        "source": if r.chance(50) { json!([r.coord(0.0, 8.0), r.coord(0.0, 8.0), r.coord(4.0, 24.0), r.coord(4.0, 24.0)]) } else { Value::Null },
        "color": if r.chance(50) { json!(color(r)) } else { Value::Null },
        "transform": if r.chance(40) { json!(transform(r)) } else { Value::Null }})).collect();
    ops.push(json!({"op": "sprite_batch", "id": sb, "sprites": sprites}));
    ops.push(json!({"op": "antialias", "mode": 1}));
    if r.chance(30) { ops.push(json!({"op": "transform", "matrix": transform(r)})); }
    ops.push(json!({"op": "draw_sprite_batch", "batch": sb, "bitmap": bm, "interpolation": r.pick(&INTERPS), "options": r.below(2)}));
    ops.push(json!({"op": "antialias", "mode": 0}));
}

pub fn gen_broad_scene(seed: u64) -> Value {
    let mut r = if seed % 5 == 4 { Rng::new(seed) } else { Rng::new_realistic(seed) };
    (r.2, r.3) = (true, true);
    let (w, h) = (*r.pick(&[32u32, 48, 64, 96, 128]), *r.pick(&[32u32, 48, 64, 96, 128]));
    let (wf, hf) = (w as f32, h as f32);
    let mut ops = vec![json!({"op": "clear", "color": color(&mut r)})];
    let mut res = Res::default();
    if r.chance(60) { let o = r.chance(60); bitmap46(&mut r, &mut ops, &mut res, o); }
    for _ in 0..1 + r.below(2) { brush46(&mut r, &mut ops, &mut res, wf, hf); }
    for _ in 0..2 + r.below(2) {
        if r.chance(20) { ops.push(json!({"op": "transform", "matrix": transform(&mut r)})); }
        if r.chance(10) { ops.push(json!({"op": "blend", "mode": r.below(5)})); }
        match r.below(8) {
            0 => effect_chain46(&mut r, &mut ops, &mut res, wf, hf),
            1 => strokes46(&mut r, &mut ops, &mut res, wf, hf),
            2 => geometry_ops46(&mut r, &mut ops, &mut res, wf, hf),
            3 => mesh46(&mut r, &mut ops, &mut res, wf, hf),
            4 => layers46(&mut r, &mut ops, &mut res, wf, hf),
            5 => opacity_mask46(&mut r, &mut ops, &mut res, wf, hf),
            6 => ink46(&mut r, &mut ops, &mut res, wf, hf),
            _ => sprites46(&mut r, &mut ops, &mut res, wf, hf),
        }
        if r.chance(15) { ops.push(json!({"op": "transform", "matrix": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]})); }
        if r.chance(10) { ops.push(json!({"op": "blend", "mode": 0})); }
    }
    let dpi = *r.pick(&[96.0f32, 96.0, 96.0, 120.0, 144.0, 72.0, 192.0]);
    json!({"version": 2, "size": [w, h], "dpi": dpi, "ops": ops})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-46 scenes parse as harness scenes, the same each time.
    #[test]
    fn r46_scenes_parse() {
        for s in EXT46_SEED..EXT46_END {
            let v = gen_scene(s);
            crate::read_scene_value(&v).unwrap_or_else(|e| panic!("seed {s}: {e}"));
            assert_eq!(v, gen_scene(s), "seed {s} not deterministic");
        }
    }
}
