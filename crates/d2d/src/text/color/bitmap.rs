//! `ID2D1DeviceContext4::DrawColorBitmapGlyphRun`: CBDT/CBLC and sbix PNG (and raw PBGRA) bitmap
//! strikes. Reproduces Direct2D's strike
//! selection and placement transform, with `skrifa::bitmap` supplying the strike data and the
//! workspace `png` decoder the PNG images. The glyph image composites source-over (LINEAR), as native
//! does via a DrawImage of the realized strike.
//!
//! Placement (native `GetColorBitmapGlyphImage`): the strike is chosen at device ppem
//! `GetMaxFactor(deviceTransform) * emSize` (truncated, +1 only on an exact .5), then a local matrix
//! scales by `s = emSize / strikePpem` and places the glyph so its left-origin pixel sits on the
//! baseline; the device transform maps that into the target. Verified byte-exact against the native
//! `colorglyph-sbix-00` oracle (System32 d2d1/dwrite 10.0.26100).

use super::{GlyphRun, RenderingParams};
use crate::bitmap::Bitmap;
use d2d_types::abi::{D2D1_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT_B8G8R8A8_UNORM};
use d2d_types::contracts::PixelBuffer;
use skrifa::bitmap::{BitmapData, BitmapStrikes, Origin};
use skrifa::instance::Size;
use skrifa::{FontRef, GlyphId};

/// The larger singular value of the 2×2 part (the matrix max-factor) — the
/// device pixels-per-em scale. Ported f32-for-f32 (`m = [m11, m12, m21, m22]`).
pub(crate) fn max_factor(m: [f32; 4]) -> f32 {
    if m[1] == 0.0 && m[2] == 0.0 {
        m[3].abs().max(m[0].abs())
    } else {
        let v4 = m[0] * m[0] + m[1] * m[1];
        let v5 = m[2] * m[0] + m[3] * m[1];
        let v6 = m[2] * m[2] + m[3] * m[3];
        let v7 = ((v5 * 4.0) * v5 + (v4 - v6) * (v4 - v6)).sqrt();
        ((v7 + (v6 + v4)) * 0.5).sqrt()
    }
}

/// Decode a bitmap-glyph image to premultiplied BGRA8 `(width, height, pixels)`. `Bgra` is already
/// premultiplied (skrifa/OpenType); a `Png` is decoded (straight BGRA) and premultiplied here. `Mask`
/// (monochrome EBDT) is not a colour-bitmap format and is skipped.
fn decode_premul(data: &BitmapData, w: u32, h: u32) -> Option<Vec<u8>> {
    match data {
        BitmapData::Bgra(bytes) => (bytes.len() >= (w * h * 4) as usize).then(|| bytes[..(w * h * 4) as usize].to_vec()),
        BitmapData::Png(bytes) => {
            let img = crate::wic::decode_png(bytes).ok()?;
            if img.width != w || img.height != h {
                return None;
            }
            // decode_png emits straight BGRA8 (32bppBGRA); premultiply for source-over.
            let mut out = vec![0u8; (w * h * 4) as usize];
            for (o, px) in out.chunks_exact_mut(4).zip(img.pixels.chunks_exact(4)) {
                let a = px[3] as u32;
                o[0] = ((px[0] as u32 * a + 127) / 255) as u8;
                o[1] = ((px[1] as u32 * a + 127) / 255) as u8;
                o[2] = ((px[2] as u32 * a + 127) / 255) as u8;
                o[3] = px[3];
            }
            Some(out)
        }
        BitmapData::Mask(_) => None,
    }
}

/// `ID2D1DeviceContext4::GetColorBitmapGlyphImage`: the single-glyph form of the run renderer. Returns
/// the decoded strike bitmap and the image→world transform (`*glyphTransform`) the caller draws it
/// under, so `DrawImage(image)` with that transform reproduces the run renderer's placement exactly.
/// The strike is chosen
/// at device ppem `maxFactor(world × dpi/96) · emSize`; the glyph matrix scales by `s = emSize /
/// strikePpem` and offsets to the glyph origin, is pre-rotated −90° when sideways and post-skewed by
/// −0.33984375 when the face carries OBLIQUE simulation (`GetSimulations()==2`), then the baseline
/// origin is added and the whole is composed with the caller's world transform.
#[allow(clippy::too_many_arguments)]
pub fn color_bitmap_glyph_image(
    font_data: &[u8],
    face_index: u32,
    glyph: u16,
    em_size: f32,
    sims: u16,
    world: [f32; 6],
    dpi: (f32, f32),
    origin: [f32; 2],
    is_sideways: bool,
) -> Option<(Bitmap, [f32; 6])> {
    let font = FontRef::from_index(font_data, face_index).ok()?;
    let strikes = BitmapStrikes::new(&font);
    // Device ppem for strike selection: GetMaxFactor of the world transform scaled by dpi/96.
    let (sx, sy) = (dpi.0 / 96.0, dpi.1 / 96.0);
    let dev = [world[0] * sx, world[1] * sy, world[2] * sx, world[3] * sy];
    let dev_em = max_factor(dev) * em_size;
    let t = dev_em as i32;
    let dev_ppem = if (t as f32 - dev_em) == -0.5 { t + 1 } else { t };
    let bg = strikes.glyph_for_size(Size::new(dev_ppem as f32), GlyphId::from(glyph))?;
    let px = decode_premul(&bg.data, bg.width, bg.height)?;
    let (w, h) = (bg.width as f32, bg.height as f32);
    let s = em_size / bg.ppem_y;
    // The image top-left relative to the glyph origin (same placement as the run renderer): a sbix
    // bottom-left origin lifts the image by its height.
    let (gx, gy) = match bg.placement_origin {
        Origin::BottomLeft => (bg.inner_bearing_x * s, -(bg.inner_bearing_y + h) * s),
        Origin::TopLeft => (bg.inner_bearing_x * s, -bg.inner_bearing_y * s),
    };
    // Image-pixel → glyph-local matrix: scale by s, translate to the top-left.
    let mut m = [s, 0.0, 0.0, s, gx, gy];
    if is_sideways {
        // Native pre-rotates the scale matrix by −90° (glyphScale × rotate).
        m = crate::geometry::mat_mul(&m, &rotate_neg90());
    }
    if sims & 2 != 0 {
        // OBLIQUE simulation: native post-multiplies the −0.33984375 oblique skew.
        m = crate::geometry::mat_mul(&m, &[1.0, 0.0, -0.339_843_75, 1.0, 0.0, 0.0]);
    }
    // Add the baseline origin to the glyph matrix, then compose with the caller's world transform.
    m[4] += origin[0];
    m[5] += origin[1];
    let gt = crate::geometry::mat_mul(&m, &world);
    let bmp = Bitmap { width: bg.width, height: bg.height, premul_bgra: px, format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: (96.0, 96.0) };
    Some((bmp, gt))
}

/// A −90° rotation about the origin (`D2D1MakeRotateMatrix(-90)`): `[cos, sin, -sin, cos, 0, 0]` with
/// cos(−90)=0, sin(−90)=−1 → `[0, -1, 1, 0, 0, 0]`.
fn rotate_neg90() -> [f32; 6] {
    [0.0, -1.0, 1.0, 0.0, 0.0, 0.0]
}

/// Render a colour-bitmap glyph run. Returns `true` when the run was handled (even if a glyph had no
/// strike — matching native, which simply draws nothing for a glyph absent from the requested format).
/// `world` is the world transform and `scale` its DPI factor per axis, apart, as d2d1 composes the glyph's matrix from them.
pub fn render_bitmap_glyph_run(target: &mut PixelBuffer, dt: &[f64; 6], world: [f32; 6], scale: [f32; 2], run: &GlyphRun, formats: u32, params: &RenderingParams) -> bool {
    crate::text::via_bgra8(target, |t| render_bitmap_glyph_run_u8(t, dt, world, scale, run, formats, params))
}

fn render_bitmap_glyph_run_u8(target: &mut PixelBuffer, dt: &[f64; 6], world: [f32; 6], scale: [f32; 2], run: &GlyphRun, _formats: u32, params: &RenderingParams) -> bool {
    let Ok(font) = FontRef::from_index(run.font_data, run.face_index) else { return false };
    let strikes = BitmapStrikes::new(&font);
    if strikes.is_empty() {
        return false;
    }
    // Device pixels-per-em for strike selection (native GetColorBitmapGlyphImage: GetMaxFactor·em,
    // truncate toward zero, +1 only on an exact half).
    let mf = max_factor([dt[0] as f32, dt[1] as f32, dt[2] as f32, dt[3] as f32]);
    let dev_em = mf * run.em_size;
    let t = dev_em as i32;
    let dev_ppem = if (t as f32 - dev_em) == -0.5 { t + 1 } else { t };

    let (mut pen_x, pen_y) = (run.baseline_origin[0], run.baseline_origin[1]);
    for g in run.glyphs {
        let ox = pen_x + g.offset[0];
        let oy = pen_y - g.offset[1];
        pen_x += g.advance;
        let Some(bg) = strikes.glyph_for_size(Size::new(dev_ppem as f32), GlyphId::from(g.id)) else { continue };
        let Some(px) = decode_premul(&bg.data, bg.width, bg.height) else { continue };
        let (w, h) = (bg.width as f32, bg.height as f32);
        let s = run.em_size / bg.ppem_y;
        // Image top-left in DIP space. sbix carries a bottom-left origin (the inner bearing is the
        // sbix graphicOffset); CBDT/EBDT a top-left origin (inner bearing = the BDT left/top bearing).
        let (tlx, tly) = match bg.placement_origin {
            Origin::BottomLeft => (ox + bg.inner_bearing_x * s, oy - (bg.inner_bearing_y + h) * s),
            Origin::TopLeft => (ox + bg.inner_bearing_x * s, oy - bg.inner_bearing_y * s),
        };
        // Map the DIP placement rect through the device transform.
        let map = |x: f32, y: f32| [(dt[0] * x as f64 + dt[2] * y as f64 + dt[4]) as f32, (dt[1] * x as f64 + dt[3] * y as f64 + dt[5]) as f32];
        let (x1, y1) = (tlx + w * s, tly + h * s);
        let bmp = Bitmap { width: bg.width, height: bg.height, premul_bgra: px, format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: (96.0, 96.0) };
        // Native sets the glyph transform and fills the strike's bounds with a LINEAR, clamped image brush of it. Any
        // axis-aligned scale is a device blit, a flip included: it blits the image mirrored (r25 30563, 30666, 30010), where
        // the general affine sampler is a texel phase off; so is a quarter turn, the image blitted turned (r43 43667, 43726,
        // 43944: the affine sampler's truncated store is a step low on the strike's inner colour edges). A rotation or
        // shear maps the four corners.
        let turn = dt[0] == 0.0 && dt[3] == 0.0 && dt[1] != 0.0 && dt[2] != 0.0;
        // A quarter turn is native's slot blit: the alpha-blit float iterator over the inverse of the image's device matrix,
        // its Q8 texels lerped across first, over the strike's bounds with 8x8 edge coverage, its byte rounded half up (VM DDI
        // of r49 49906's and r43 43220's turned PNG strikes: the blit's plane bit for bit this inverse; a turned copy of the
        // image blitted axis-aligned read one row a Q8 step off; r43 43667, 43726 and 43944 stay exact).
        if turn && params.blend == crate::pixels::Blend::SourceOver {
            let (g, m) = ([s, 0.0 * s, 0.0 * s, s, tlx, tly], world);
            let a = [(g[0] * m[0]) + (g[1] * m[2]), (m[1] * g[0]) + (g[1] * m[3]), (g[3] * m[2]) + (g[2] * m[0]), (g[2] * m[1]) + (g[3] * m[3]),
                ((g[4] * m[0]) + (g[5] * m[2])) + m[4], ((g[4] * m[1]) + (g[5] * m[3])) + m[5]];
            let d = [a[0] * scale[0], a[1] * scale[1], a[2] * scale[0], a[3] * scale[1], a[4] * scale[0], a[5] * scale[1]];
            let ts = crate::brush::invert(&d);
            let p = |x: f32, y: f32| [(y * d[2] + x * d[0]) + d[4], (y * d[3] + x * d[1]) + d[5]];
            let c = [p(0.0, 0.0), p(w, h)];
            let dest = [c[0][0].min(c[1][0]), c[0][1].min(c[1][1]), c[0][0].max(c[1][0]), c[0][1].max(c[1][1])];
            let (tw, th) = (target.desc.width as i32, target.desc.height as i32);
            let rect = [(dest[0].floor() as i32).clamp(0, tw), (dest[1].floor() as i32).clamp(0, th), (dest[2].ceil() as i32).clamp(0, tw), (dest[3].ceil() as i32).clamp(0, th)];
            if rect[2] > rect[0] && rect[3] > rect[1] {
                let tex = crate::sampling::Texture { data: &bmp.premul_bgra, width: bmp.width, height: bmp.height };
                let size = [bmp.width, bmp.height];
                let ex = [crate::sampling::Extend::Clamp; 2];
                let stride = target.stride;
                let data = &mut target.data;
                crate::sampling::alphablt_float_iter(&ts, size, rect.map(|v| v as usize), th as u32, |x, y, qx, qy| {
                    let edge = |v: f32, p: usize| ((v - p as f32) * 8.0 - 0.5).ceil().clamp(0.0, 8.0);
                    let n = (edge(dest[2], x) - edge(dest[0], x)).max(0.0) * (edge(dest[3], y) - edge(dest[1], y)).max(0.0);
                    let cov = (n / 64.0 * 255.0 + 0.5).floor() as i32;
                    if cov == 0 { return; }
                    let sv = tex.sample_alphablt_q8(ex, qx, qy, false).map(|v| crate::bitmap::unorm_mul(v.clamp(0, 255), cov));
                    let i = y * stride + x * 4;
                    for (k, v) in sv.iter().enumerate() {
                        data[i + k] = (v + crate::bitmap::unorm_mul(data[i + k] as i32, 255 - sv[3])).clamp(0, 255) as u8;
                    }
                });
            }
            continue;
        }
        if dt[1] == 0.0 && dt[2] == 0.0 && dt[0] != 0.0 && dt[3] != 0.0 || turn {
            let (a, c) = (map(tlx, tly), map(x1, y1));
            // The image as it lands on the device: device column X reads image column X (row X under a turn), flipped
            // where the device axis runs against the image's.
            let (bw, bh) = (bmp.width as usize, bmp.height as usize);
            let (fx, fy) = if turn { (dt[2] < 0.0, dt[1] < 0.0) } else { (dt[0] < 0.0, dt[3] < 0.0) };
            let (dw, dh) = if turn { (bh, bw) } else { (bw, bh) };
            let bmp = if fx || fy || turn {
                let mut px = vec![0u8; bmp.premul_bgra.len()];
                for y in 0..dh {
                    for x in 0..dw {
                        let (u, v) = (if fx { dw - 1 - x } else { x }, if fy { dh - 1 - y } else { y });
                        let (sx, sy) = if turn { (v, u) } else { (u, v) };
                        px[(y * dw + x) * 4..][..4].copy_from_slice(&bmp.premul_bgra[(sy * bw + sx) * 4..][..4]);
                    }
                }
                Bitmap { width: dw as u32, height: dh as u32, premul_bgra: px, ..bmp }
            } else {
                bmp
            };
            // The image draw takes the primitive blend, as any DrawImage does (r25 30534: ADD). Under MIN, ADD or MAX the strike's
            // bounds are filled with the image brush, its texcoord row the image scaled onto them, as a LINEAR DrawBitmap's
            // brush fill is (r48 48173: a PNG strike under MAX, 54 px a unit off through the blit at its fractional edge).
            let dest = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
            let plane = matches!(params.blend, crate::pixels::Blend::Min | crate::pixels::Blend::Add | crate::pixels::Blend::Max).then(|| {
                let sc = [(dest[2] as f64 - dest[0] as f64) / dw as f64, (dest[3] as f64 - dest[1] as f64) / dh as f64];
                let b = [sc[0] as f32, 0.0, 0.0, sc[1] as f32, dest[0], dest[1]];
                crate::warp::plane::warp_fit_affine(&crate::context::hw_bitmap_row([dw as f32, dh as f32], b, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
            });
            crate::bitmap::draw_bitmap_with(target, &bmp, dest, [0.0, 0.0, dw as f32, dh as f32], 1.0, 1, params.blend, crate::pixels::Aa::PerPrimitive, plane);
        } else {
            // The glyph's image→world matrix, `s` offset to the image's top-left at the glyph origin, composed with the world
            // in f32, then each term scaled by its axis's DPI factor: the device matrix the image's bounds fill under, the
            // bitmap brush's texcoord row inverted from it as the brush does.
            let (g, m) = ([s, 0.0 * s, 0.0 * s, s, tlx, tly], world);
            let a = [(g[0] * m[0]) + (g[1] * m[2]), (m[1] * g[0]) + (g[1] * m[3]), (g[3] * m[2]) + (g[2] * m[0]), (g[2] * m[1]) + (g[3] * m[3]),
                ((g[4] * m[0]) + (g[5] * m[2])) + m[4], ((g[4] * m[1]) + (g[5] * m[3])) + m[5]];
            let d = [a[0] * scale[0], a[1] * scale[1], a[2] * scale[0], a[3] * scale[1], a[4] * scale[0], a[5] * scale[1]];
            let p = |x: f32, y: f32| [(y * d[2] + x * d[0]) + d[4], (y * d[3] + x * d[1]) + d[5]];
            let corners = [p(0.0, 0.0), p(w, 0.0), p(w, h), p(0.0, h)];
            let row = crate::context::hw_bitmap_row([w, h], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], d);
            if params.blend == crate::pixels::Blend::Min {
                crate::bitmap::draw_bitmap_affine_precision_feather(target, &bmp, corners, [0.0, 0.0, w, h], 1.0, 1, 0, Some(d), crate::pixels::Aa::PerPrimitive, params.blend, Some(row));
            } else {
                crate::bitmap::draw_bitmap_affine_precision(target, &bmp, corners, [0.0, 0.0, w, h], 1.0, 1, 0, Some(d), crate::pixels::Aa::PerPrimitive, params.blend, Some(row));
            }
        }
    }
    true
}
