//! Round 29, custom pixel shaders: every seed in [`EXT29_SEED`]..[`EXT29_END`] is built by
//! [`gen_custom_scene`]. The range is closed and checked before round 28's open one, which never
//! captured these seeds.
//!
//! A scene chains one to four stages over a bitmap smaller or larger than the target: custom pixel
//! shaders that sample their input at offsets (a box of radius 0..8, a constant or sub-texel offset, a
//! 1.3x scale) or point-wise (gain and bias), each with its own constant buffer, an input reach from
//! none to infinite and a point or linear filter, mixed with the built-ins Direct2D realizes in an
//! atlas or drops as pass-throughs (Border, ColorMatrix, one-input Composite, Crop, Premultiply,
//! Opacity). It draws the chain at an integer or fractional offset, sometimes under COPY into a float
//! target, as a host reading tiles back does.

use super::*;

pub const EXT29_SEED: u64 = 40_000;
pub const EXT29_END: u64 = 41_000;
/// Round 29b, [`EXT29B_SEED`]..[`EXT29B_END`]: the same scenes with every shader declaring an input reach that covers
/// its taps, so none reads past the rect it asks for (where native reads whatever else its atlas holds: r29 40067, 40167).
pub const EXT29B_SEED: u64 = 41_000;
pub const EXT29B_END: u64 = 42_000;

const BOX: &[u8] = include_bytes!("shaders/box.dxbc");
const OFFSET: &[u8] = include_bytes!("shaders/offset.dxbc");
const SUBTEXEL: &[u8] = include_bytes!("shaders/subtexel.dxbc");
const GAIN: &[u8] = include_bytes!("shaders/gain.dxbc");
const SCALE: &[u8] = include_bytes!("shaders/scale.dxbc");

fn cb_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// One custom shader stage: its registration (a CLSID of its own, so each carries its own constant
/// buffer) and the effect, registered right before the effect as the reference harness requires.
/// `contract`: the stage declares a reach covering its taps (round 29b): a box its radius, an offset its offset in the
/// 512-texel atlas, a sub-texel tap one texel, the 1.3x scale (its taps run away from the texture's origin) infinite.
fn shader_stage(r: &mut Rng, n: u32, input: &str, out: &str, contract: bool) -> Vec<Value> {
    let (dxbc, cb, need): (&[u8], Vec<u8>, i32) = match r.below(5) {
        0 | 1 => {
            let rad = r.below(9) as i32;
            let mut cb = rad.to_le_bytes().to_vec();
            cb.extend((1.0 / ((2 * rad + 1) * (2 * rad + 1)) as f32).to_le_bytes());
            (BOX, cb, rad)
        }
        2 => {
            let (dx, dy) = ((r.unit() - 0.5) * 0.5, (r.unit() - 0.5) * 0.5);
            (OFFSET, cb_f32(&[dx, dy, 0.0, 0.0]), (dx.abs().max(dy.abs()) * 512.0).ceil() as i32 + 1)
        }
        3 => (SUBTEXEL, Vec::new(), 1),
        _ => {
            let gain = r.chance(50);
            (if gain { GAIN } else { SCALE }, cb_f32(&[0.5 + r.unit(), r.unit() * 0.2, r.unit() * 0.2, r.unit() * 0.2]), if gain { 0 } else { i32::MAX })
        }
    };
    let clsid = format!("c29c29c2-{:04x}-4000-8000-{:012x}", n, r.below(1 << 30));
    let mut reg = json!({"op": "register_shader_effect", "clsid": clsid, "dxbc": dxbc, "cbuffer": [], "cbuffer_bytes": cb,
        "inputs": 1, "filter": *r.pick(&[0u32, 0, 0x15])});
    match r.below(6) {
        _ if contract && need == i32::MAX => reg["input_inflate"] = json!(i32::MAX),
        0 if !contract || need == 0 => {}
        1 => reg["input_inflate"] = json!(i32::MAX),
        _ if contract => reg["input_inflate"] = json!(need + r.below(13) as i32),
        _ => reg["input_inflate"] = json!(r.below(13)),
    }
    vec![reg, json!({"op": "effect", "id": out, "clsid": clsid, "inputs": [input], "properties": []})]
}

/// A built-in stage over `input`.
fn builtin_stage(r: &mut Rng, input: &str, out: &str, w: f32, h: f32) -> Value {
    let p = |i: u32, t: &str, v: Value| json!({"index": i, "value": {"type": t, "value": v}});
    let (clsid, props) = match r.below(7) {
        0 => ("2a2d49c0-4acf-43c7-8c6a-7c4a27874d27", vec![p(0, "enum", json!(r.below(3))), p(1, "enum", json!(r.below(3)))]), // Border
        1 => {
            let ident = r.chance(50);
            let k = if ident { 1.0 } else { 0.5 + r.unit() };
            let m = [k, 0.0, 0.0, 0.0, 0.0, k, 0.0, 0.0, 0.0, 0.0, k, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            ("921f03d6-641c-47df-852d-b4bb6153ae11", vec![p(0, "matrix5x4", json!(m))]) // ColorMatrix
        }
        2 => ("48fc9f51-f6ac-48f1-8b58-3b28ac46f76d", vec![]), // Composite of one input
        3 => {
            let rect = if r.chance(50) { json!([-1000.0, -1000.0, 1000.0, 1000.0]) } else {
                json!([r.unit() * w * 0.5, r.unit() * h * 0.5, w * (0.5 + r.unit()), h * (0.5 + r.unit())])
            };
            ("e23f7110-0e9a-4324-af47-6a2c0c46f35b", vec![p(0, "vector4", rect)]) // Crop
        }
        4 => ("06eab419-deed-4018-80d2-3e1d471adeb2", vec![]), // Premultiply
        _ => ("811d79a4-de28-4454-8094-c64685f8bd4c", vec![p(0, "float", json!(if r.chance(50) { 1.0 } else { r.unit() }))]), // Opacity
    };
    json!({"op": "effect", "id": out, "clsid": clsid, "inputs": [input], "properties": props})
}

pub fn gen_custom_scene(seed: u64) -> Value {
    let mut r = Rng::new_realistic(seed);
    let (w, h) = (*r.pick(&[32u32, 48, 64, 96]), *r.pick(&[32u32, 48, 64, 96]));
    let (wf, hf) = (w as f32, h as f32);
    let float = r.chance(25);
    let (bw, bh) = (*r.pick(&[16u32, 24, 48, 64, 128]), *r.pick(&[16u32, 24, 48, 64, 128]));
    let opaque = r.chance(70);
    let rgba: Vec<u8> = (0..bw * bh).flat_map(|_| {
        let a = if opaque { 255 } else { r.below(256) as u8 };
        [r.below(256) as u8, r.below(256) as u8, r.below(256) as u8, a]
    }).collect();
    let mut ops: Vec<Value> = vec![json!({"op": "clear", "color": [0, 0, 0, 0]}), json!({"op": "bitmap", "id": "src", "size": [bw, bh], "rgba": rgba})];
    let mut last = "src".to_string();
    let mut shaders = 0;
    let stages = 1 + r.below(4);
    for i in 0..stages {
        let out = format!("s{i}");
        // At least one custom shader, last stage at the latest.
        if r.chance(55) || (i + 1 == stages && shaders == 0) {
            ops.extend(shader_stage(&mut r, i, &last, &out, seed >= EXT29B_SEED));
            shaders += 1;
        } else {
            ops.push(builtin_stage(&mut r, &last, &out, bw as f32, bh as f32));
        }
        last = out;
    }
    if float || r.chance(30) {
        ops.push(json!({"op": "blend", "mode": 1}));
    }
    let off = if r.chance(70) { json!([r.below(w) as f32 - wf * 0.25, r.below(h) as f32 - hf * 0.25]) } else { json!([r.coord(-wf * 0.25, wf * 0.5), r.coord(-hf * 0.25, hf * 0.5)]) };
    ops.push(json!({"op": "draw_image", "image": last, "offset": off, "interpolation": *r.pick(&[0u32, 1]), "composite": 0}));
    let mut scene = json!({"version": 2, "size": [w, h], "dpi": 96, "ops": ops});
    if float {
        scene["format"] = json!(2);
    }
    scene
}
