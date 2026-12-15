//! Round 30, brushes and sampling: every seed in [`EXT30_SEED`]..[`EXT30_END`] is built by [`gen_brush_scene`]. The
//! range is closed, like rounds 27 and 29.
//!
//! A scene makes bitmaps (some thin, translucent or at their own DPI), built-in effects over them and command lists, then
//! bitmap and image brushes of every interpolation mode over those images. The brushes take every CLAMP, WRAP and MIRROR
//! pair, whole, cropped, fractional and overhanging source rects, opacity, and matrices that scale, rotate, skew or mirror
//! at fractional offsets. It fills rects (FillRectangle and rect geometries), ellipses, rounded rects and paths with them,
//! draws the bitmaps (DrawBitmap) and images (DrawImage) under every interpolation and composite mode, and does so under
//! world transforms, layers, clips, COPY, the aliased mode, mid-frame DPI and higher buffer precisions. Most scenes take
//! realistic values; a fifth the adversarial ones.

use super::*;

pub const EXT30_SEED: u64 = 42_000;
pub const EXT30_END: u64 = 43_000;

#[derive(Default)]
struct Res {
    bitmaps: Vec<(String, u32, u32)>,
    images: Vec<(String, f32, f32)>, // id and a size in DIPs to build source rects over
    brushes: Vec<String>,
    geoms: Vec<String>,
    uid: u32,
}
impl Res {
    fn id(&mut self, p: &str) -> String {
        self.uid += 1;
        format!("{p}{}", self.uid)
    }
}

/// A bitmap: mostly 2..24 texels a side, sometimes one texel thin or large; opaque or translucent; now and then at its
/// own DPI.
fn bitmap30(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res) {
    let b = res.id("bm");
    let (bw, bh) = match r.below(10) {
        0 => (1, 2 + r.below(24)),
        1 => (2 + r.below(24), 1),
        2 => (32 + r.below(33), 32 + r.below(33)),
        _ => (2 + r.below(23), 2 + r.below(23)),
    };
    let opaque = r.chance(60);
    let rgba: Vec<u8> = (0..bw * bh).flat_map(|_| {
        let a = if opaque { 255 } else { r.below(256) as u8 };
        [r.below(256) as u8, r.below(256) as u8, r.below(256) as u8, a]
    }).collect();
    let dpi = if r.chance(15) { *r.pick(&[48.0f32, 120.0, 144.0, 192.0]) } else { 96.0 };
    if dpi == 96.0 {
        ops.push(json!({"op": "bitmap", "id": b, "size": [bw, bh], "rgba": rgba}));
    } else {
        // The same texels premultiplied as B8G8R8A8 at that DPI.
        let data: Vec<u8> = rgba.chunks(4).flat_map(|p| {
            let a = p[3] as u32;
            let m = |c: u8| ((c as u32 * a + 127) / 255) as u8;
            [m(p[2]), m(p[1]), m(p[0]), p[3]]
        }).collect();
        ops.push(json!({"op": "bitmap", "id": b, "size": [bw, bh], "rgba": [], "data": data, "format": 87, "alpha": 1, "dpi": dpi}));
    }
    let k = 96.0 / dpi;
    res.bitmaps.push((b.clone(), bw, bh));
    res.images.push((b, bw as f32 * k, bh as f32 * k));
}

/// A built-in effect over an image so far, chosen from the ones image brushes are most often built on.
fn effect30(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res) {
    let pf = |i: u32, v: f32| json!({"index": i, "value": {"type": "float", "value": v}});
    let pe = |i: u32, v: u32| json!({"index": i, "value": {"type": "enum", "value": v}});
    let pv = |i: u32, t: &str, v: Value| json!({"index": i, "value": {"type": t, "value": v}});
    let (input, iw, ih) = r.pick(&res.images).clone();
    let e = res.id("fx");
    let (clsid, props) = match r.below(9) {
        0..=2 => ("1feb6d69-2fe6-4ac9-8c58-1d7f93e7a6a5", vec![ // GaussianBlur
            pf(0, *r.pick(&[0.3f32, 0.5, 1.0, 1.5, 3.0])), pe(1, r.below(3)), pe(2, r.below(2))]),
        3 => { // ColorMatrix: a gain, or the identity
            let k = if r.chance(40) { 1.0 } else { 0.5 + r.unit() };
            ("921f03d6-641c-47df-852d-b4bb6153ae11", vec![pv(0, "matrix5x4",
                json!([k, 0.0, 0.0, 0.0, 0.0, k, 0.0, 0.0, 0.0, 0.0, k, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))])
        }
        4 => ("2a2d49c0-4acf-43c7-8c6a-7c4a27874d27", vec![pe(0, r.below(3)), pe(1, r.below(3))]), // Border
        5 => ("e23f7110-0e9a-4324-af47-6a2c0c46f35b", vec![pv(0, "vector4", json!([ // Crop inside or across the image
            r.unit() * iw * 0.5, r.unit() * ih * 0.5, iw * (0.5 + r.unit() * 0.7), ih * (0.5 + r.unit() * 0.7)])), pe(1, r.below(2))]),
        6 => { // 2D affine transform at every interpolation mode
            let a = r.unit() * std::f32::consts::TAU;
            let s = 0.4 + r.unit() * 1.8;
            ("6aa97485-6354-4cfc-908c-e4a74f62c96c", vec![pe(0, r.below(6)), pe(1, r.below(2)),
                pv(2, "matrix3x2", json!([s * a.cos(), s * a.sin(), -s * a.sin(), s * a.cos(), r.unit() * 4.0, r.unit() * 4.0])), pf(3, 1.0)])
        }
        7 => ("c67ea361-1863-4e69-89db-695d3e9a5b6b", vec![pf(0, *r.pick(&[0.5f32, 1.0, 2.0])), // Shadow
            pv(1, "vector4", json!([r.unit(), r.unit(), r.unit(), 1.0])), pe(2, r.below(3))]),
        _ => ("811d79a4-de28-4454-8094-c64685f8bd4c", vec![pf(0, 0.3 + r.unit() * 0.7)]), // Opacity
    };
    ops.push(json!({"op": "effect", "id": e, "clsid": clsid, "inputs": [input], "properties": props}));
    res.images.push((e, iw, ih));
}

/// A brush or world matrix: an axis-aligned scale, a rotation (with a scale per axis), a skew, a mirror or a pure
/// translation, each at a fractional offset; adversarial scenes add the shared degenerate ones.
fn matrix30(r: &mut Rng, w: f32, h: f32) -> Value {
    if !r.1 && r.chance(30) {
        return transform(r);
    }
    let (tx, ty) = ((r.unit() - 0.25) * w, (r.unit() - 0.25) * h);
    let s = |r: &mut Rng| *r.pick(&[0.2f32, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]) * (0.9 + r.unit() * 0.2);
    match r.below(10) {
        0 => json!([1.0, 0.0, 0.0, 1.0, tx, ty]),
        1 | 2 => { let (sx, sy) = (s(r), s(r)); json!([sx, 0.0, 0.0, sy, tx, ty]) }
        3..=6 => {
            let a = r.unit() * std::f32::consts::TAU;
            let (sx, sy) = (s(r), s(r));
            json!([sx * a.cos(), sx * a.sin(), -sy * a.sin(), sy * a.cos(), tx, ty])
        }
        7 | 8 => { let (sx, sy, k) = (s(r), s(r), (r.unit() - 0.5) * 1.6); json!([sx, 0.0, k * sy, sy, tx, ty]) }
        _ => { let (sx, sy) = (s(r), s(r)); json!([-sx, 0.0, 0.0, if r.chance(50) { sy } else { -sy }, tx + w * 0.5, ty + h * 0.5]) }
    }
}

/// A source rect over an image `iw`x`ih` DIPs: the whole image, a whole-texel or fractional sub-rect, one past an edge,
/// or a thin strip.
fn source30(r: &mut Rng, iw: f32, ih: f32) -> Value {
    let f = |r: &mut Rng, v: f32| if r.chance(50) { v.round() } else { v };
    match r.below(8) {
        0 | 1 => json!([0.0, 0.0, iw, ih]),
        2 | 3 => {
            let (ul, ut, ur, ub) = (r.unit(), r.unit(), r.unit(), r.unit());
            let (l, t) = (f(r, ul * iw * 0.4), f(r, ut * ih * 0.4));
            let (rr, b) = (l + 1.0 + ur * (iw - l - 1.0).max(0.0), t + 1.0 + ub * (ih - t - 1.0).max(0.0));
            json!([l, t, f(r, rr), f(r, b)])
        }
        4 => json!([-r.unit() * 3.0, -r.unit() * 3.0, iw + r.unit() * 3.0, ih + r.unit() * 3.0]),
        5 => json!([r.unit() * iw * 0.5, 0.0, iw + 1.0 + r.unit() * 4.0, ih]),
        6 => { let x = r.unit() * iw; json!([x, 0.0, x + 0.5 + r.unit(), ih]) }
        _ => json!([r.unit() * 2.0, r.unit() * 2.0, (iw - r.unit() * 2.0).max(1.0), (ih - r.unit() * 2.0).max(1.0)]),
    }
}

fn opacity30(r: &mut Rng) -> f32 {
    if r.chance(60) { 1.0 } else { *r.pick(&[0.25f32, 0.5, 0.6, 0.75, 0.9]) + r.unit() * 0.05 }
}

/// A bitmap or image brush over the resources so far.
fn brush30(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let ex = |r: &mut Rng| [*r.pick(&EXTENDS), *r.pick(&EXTENDS)];
    let o = if r.chance(35) {
        let (bm, _, _) = r.pick(&res.bitmaps).clone();
        json!({"op": "bitmap_brush", "id": "", "bitmap": bm, "extend": ex(r), "interpolation": r.pick(&INTERPS6),
            "matrix": matrix30(r, w, h), "opacity": opacity30(r)})
    } else {
        let (im, iw, ih) = r.pick(&res.images).clone();
        json!({"op": "image_brush", "id": "", "image": im, "source": source30(r, iw, ih), "extend": ex(r),
            "interpolation": r.pick(&INTERPS6), "opacity": opacity30(r), "matrix": matrix30(r, w, h)})
    };
    let b = res.id(if o["op"] == "bitmap_brush" { "bb" } else { "ib" });
    let mut o = o;
    o["id"] = json!(b);
    ops.push(o);
    res.brushes.push(b);
}

/// A rect for a fill: the whole target, whole pixels or fractional.
fn rect30(r: &mut Rng, w: f32, h: f32) -> Value {
    match r.below(4) {
        0 => json!([0.0, 0.0, w, h]),
        1 => { let (l, t) = ((r.unit() * w * 0.5).floor(), (r.unit() * h * 0.5).floor()); json!([l, t, l + (1.0 + r.unit() * w).floor(), t + (1.0 + r.unit() * h).floor()]) }
        _ => rect(r, w, h),
    }
}

/// A command list of brush fills, so image brushes and DrawImage read recordings too.
fn list30(r: &mut Rng, res: &Res, w: f32, h: f32) -> Vec<Value> {
    let mut ops = Vec::new();
    for _ in 0..1 + r.below(3) {
        let b = r.pick(&res.brushes).clone();
        ops.push(json!({"op": "primitive", "shape": {"kind": "rect", "rect": rect30(r, w, h)}, "brush": b, "width": Value::Null}));
    }
    ops
}

fn draw30(r: &mut Rng, ops: &mut Vec<Value>, res: &mut Res, w: f32, h: f32) {
    let brushes = res.brushes.clone();
    let b = |r: &mut Rng| r.pick(&brushes).clone();
    match r.below(12) {
        0..=3 => ops.push(json!({"op": "primitive", "shape": {"kind": "rect", "rect": rect30(r, w, h)}, "brush": b(r), "width": Value::Null})),
        4 => ops.push(json!({"op": "primitive", "shape": shape(r, w, h), "brush": b(r), "width": if r.chance(30) { json!(0.5 + r.unit() * 6.0) } else { Value::Null }})),
        5 | 6 => {
            let g = res.id("g");
            let s = if r.chance(50) { json!({"kind": "rect", "rect": rect30(r, w, h)}) } else { shape(r, w, h) };
            ops.push(json!({"op": "geometry", "id": g, "shape": s}));
            ops.push(json!({"op": "fill", "geometry": g, "brush": b(r)}));
            res.geoms.push(g);
        }
        7 | 8 => {
            let (bm, bw, bh) = r.pick(&res.bitmaps).clone();
            ops.push(json!({"op": "draw_bitmap", "bitmap": bm, "dest": rect30(r, w, h), "source": source30(r, bw as f32, bh as f32),
                "opacity": opacity30(r), "interpolation": r.pick(&INTERPS6)}));
        }
        _ => {
            let (im, iw, ih) = r.pick(&res.images).clone();
            let mut d = json!({"op": "draw_image", "image": im, "offset": [r.coord(-iw, w), r.coord(-ih, h)], "interpolation": r.pick(&INTERPS6),
                "composite": if r.chance(70) { 0 } else { r.below(13) }});
            if r.chance(30) { d["image_rect"] = source30(r, iw, ih); }
            ops.push(d);
        }
    }
}

pub fn gen_brush_scene(seed: u64) -> Value {
    let mut r = if seed % 5 == 4 { Rng::new(seed) } else { Rng::new_realistic(seed) };
    (r.2, r.3) = (true, true);
    let (w, h) = (*r.pick(&[32u32, 48, 64, 96]), *r.pick(&[32u32, 48, 64, 96]));
    let (wf, hf) = (w as f32, h as f32);
    let mut ops = vec![json!({"op": "clear", "color": color(&mut r)})];
    let mut res = Res::default();
    for _ in 0..1 + r.below(2) { bitmap30(&mut r, &mut ops, &mut res); }
    for _ in 0..r.below(3) { effect30(&mut r, &mut ops, &mut res); }
    for _ in 0..1 + r.below(3) { brush30(&mut r, &mut ops, &mut res, wf, hf); }
    if r.chance(20) {
        let c = res.id("cl");
        let sub = list30(&mut r, &res, wf, hf);
        ops.push(json!({"op": "command_list", "id": c, "ops": sub}));
        res.images.push((c, wf, hf));
        brush30(&mut r, &mut ops, &mut res, wf, hf);
    }
    let mut scope: Vec<&'static str> = Vec::new();
    for _ in 0..3 + r.below(8) {
        match r.below(24) {
            0..=13 => draw30(&mut r, &mut ops, &mut res, wf, hf),
            14 | 15 => ops.push(json!({"op": "transform", "matrix": if r.chance(30) { json!([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]) } else { matrix30(&mut r, wf, hf) }})),
            16 => {
                let ob = if r.chance(30) { json!(r.pick(&res.brushes).clone()) } else { Value::Null };
                ops.push(json!({"op": "push_layer", "bounds": rect30(&mut r, wf, hf), "mask": Value::Null, "opacity": opacity30(&mut r),
                    "opacity_brush": ob, "mask_antialias": 0, "mask_transform": Value::Null, "layer_options": 0}));
                scope.push("layer");
            }
            17 => { ops.push(json!({"op": "push_clip", "rect": rect30(&mut r, wf, hf), "antialias": r.below(2)})); scope.push("clip"); }
            18 if !scope.is_empty() => { let k = scope.pop().unwrap(); ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }})); }
            19 => ops.push(json!({"op": "blend", "mode": if r.chance(80) { 1 } else { 0 }})),
            20 => ops.push(json!({"op": "antialias", "mode": r.below(2)})),
            21 => { let d = *r.pick(&[96.0f32, 120.0, 144.0, 72.0, 192.0]); ops.push(json!({"op": "set_dpi", "dpi": [d, d]})); }
            22 => ops.push(json!({"op": "rendering_controls", "precision": *r.pick(&[1u32, 2, 3, 4]), "tile": [1024, 1024]})),
            _ => brush30(&mut r, &mut ops, &mut res, wf, hf),
        }
    }
    while let Some(k) = scope.pop() { ops.push(json!({"op": if k == "clip" { "pop_clip" } else { "pop_layer" }})); }
    let dpi = *r.pick(&[96.0f32, 96.0, 96.0, 120.0, 144.0, 72.0, 192.0]);
    json!({"version": 2, "size": [w, h], "dpi": dpi, "ops": ops})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-30 scenes parse as harness scenes, the same each time.
    #[test]
    fn r30_scenes_parse() {
        for s in EXT30_SEED..EXT30_END {
            let v = gen_scene(s);
            crate::read_scene_value(&v).unwrap_or_else(|e| panic!("seed {s}: {e}"));
            assert_eq!(v, gen_scene(s), "seed {s} not deterministic");
        }
    }
}
