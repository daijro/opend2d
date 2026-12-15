//! DirectWrite's **GDI bitmap render target** — `IDWriteBitmapRenderTarget::DrawGlyphRun` onto a top-down BGRA32 DIB,
//! byte-exact with DirectWrite (VM fixture `gdi_raster_native.jsonl`: gamma 1.0 to 3.0, contrast, coloured ink, every
//! rendering mode, rotated, quarter-turned, scaled and sheared transforms, pixels per DIP, RGB, BGR and flat geometry).
//!
//! The target builds a glyph-run analysis of the run at its transform and resolved rendering mode, the baseline taken as
//! given, and composites that coverage ([`super::glyph_run_analysis_texture`]), a distinct blend from Direct2D's:
//!
//! * **Grayscale**: the coverage as its sub-sample count (8×1, or 4×4 natural symmetric) through the GDI alpha curve
//!   ([`alpha_table`]: contrast, then the gamma parabola of DirectWrite's gamma-ratio rows) and a straight-alpha composite
//!   ([`gray_blend`]); full coverage writes the opaque ink.
//! * **ClearType**: each colour channel blends its subpixel's coverage (blue and red swapped under BGR geometry, the green
//!   one's under flat) through the GDI gamma and enhanced-contrast tables, the destination's alpha kept; the GDI-compatible
//!   modes at gamma 1.2 with no enhanced contrast.
//! * Outline and aliased runs draw through the Direct2D text core over the DIB, its alpha kept.

use super::{GlyphRun, RenderingParams, recommended_rendering_mode};
use skrifa::FontRef;

// D2D1_TEXT_ANTIALIAS_MODE values the bitmap render target resolves to (see `text::render_glyph_run`).
const AA_CLEARTYPE: u32 = 1;
const AA_GRAYSCALE: u32 = 2;

// DWRITE_RENDERING_MODE values the mode→hinting mapping branches on.
const MODE_ALIASED: u32 = 1;
const MODE_GDI_CLASSIC: u32 = 2;
const MODE_GDI_NATURAL: u32 = 3;
const MODE_NATURAL_SYMMETRIC: u32 = 5;
const MODE_OUTLINE: u32 = 6;

/// The 4 gamma-parabola coefficients for `gamma`, or `None` for gamma ≤ ~1.05 (identity — no parabola): row
/// `trunc((gamma−1.05)·10)` of DirectWrite's table, clamped to 11 (gamma 2.2 and over). A distinct set from the Direct2D
/// blend's gamma rows.
fn gamma_ratios(gamma: f32) -> Option<[f32; 4]> {
    const ROWS: [[u32; 4]; 12] = [
        [0x3c87fcb9, 0xbda5460b, 0x3e640b78, 0xbd99ce07],
        [0x3d0f5c29, 0xbe343958, 0x3edd70a4, 0xbe0c49ba],
        [0x3d5e69ad, 0xbe906f69, 0x3f2154ca, 0xbe401a37],
        [0x3d9758e2, 0xbecae7d5, 0x3f511340, 0xbe6a3055],
        [0x3dbf1412, 0xbf041f21, 0x3f7e1b09, 0xbe85f06f],
        [0x3de594af, 0xbf23b646, 0x3f94538f, 0xbe934d6a],
        [0x3e051eb8, 0xbf43d07d, 0x3fa86f69, 0xbe9db22d],
        [0x3e166cf4, 0xbf641f21, 0x3fbb7176, 0xbea594af],
        [0x3e269ad4, 0xbf822d0e, 0x3fcd73eb, 0xbeab5dcc],
        [0x3e358e22, 0xbf922d0e, 0x3fde872b, 0xbeaf6944],
        [0x3e436113, 0xbfa1f213, 0x3feeb852, 0xbeb1f8a1],
        [0x3e4ff972, 0xbfb1758e, 0x3ffe17c2, 0xbeb3404f],
    ];
    let row = ((gamma - 1.05) * 10.0) as i32;
    (row > 0).then(|| ROWS[row.min(11) as usize].map(f32::from_bits))
}

/// The light-on-dark contrast adjustment: the enhanced-contrast
/// scalar `k` scaled by the fg-luminance ramp `clamp(4·(0.75−L), 0, 1)`, `L = 0.30R+0.59G+0.11B`.
fn light_on_dark(k: f32, r: f32, g: f32, b: f32) -> f32 {
    let l = (r * 0.30000001 + g * 0.58999997) + b * 0.11;
    let ramp = if l >= 0.75 {
        0.0
    } else if l > 0.5 {
        (0.75 - l) * 4.0
    } else {
        1.0
    };
    ramp * k
}

/// The grayscale alpha-by-sub-sample-count for an N-sub-sample mask: the alpha byte for each
/// covered-count 1..N−1 (count 0 → transparent, count N → opaque, both handled by the caller).
/// `k` is the light-on-dark-adjusted contrast, `gamma` the blend gamma, `color` the straight fg COLORREF
/// (`0x00BBGGRR`) for the intensity term. All float maths mirror native exactly.
fn alpha_table(k: f32, gamma: f32, color: u32, subsamples: u32) -> Vec<u8> {
    let ratios = gamma_ratios(gamma);
    let (r, g, b) = ((color & 0xFF) as f32, ((color >> 8) & 0xFF) as f32, ((color >> 16) & 0xFF) as f32);
    // Intensity i = (2G + R + B)/1020 = ¼R + ½G + ¼B, in native's add order (2/1020, 1/1020, 1/1020).
    let i = (g * 0.0019607844 + r * 0.00098039221) + b * 0.00098039221;
    let step = 1.0 / subsamples as f32;
    let mut c_base = step;
    let mut out = Vec::with_capacity(subsamples as usize - 1);
    for _ in 1..subsamples {
        let mut c = c_base;
        if k != 0.0 {
            c = ((k + 1.0) * c) / (c * k + 1.0);
        }
        if let Some([g0, g1, g2, g3]) = ratios {
            c += (((i * g0 + g1) * c) + (i * g2 + g3)) * ((1.0 - c) * c);
        }
        // Native `cvtss2si` rounds to nearest, and the `== -0.5` fixup rounds exact halves up — i.e.
        // round-half-up of `c''·256` (not truncation).
        let n = (c * 256.0 + 0.5).floor() as i32;
        out.push(n.clamp(0, 255) as u8);
        c_base += step;
    }
    out
}

/// Straight-alpha composite of opaque fg `s` (a BGRA32 pixel)
/// over dst `d` by alpha `a` (0..255), packed per channel exactly as native (bias `0x7F007F`, α/256).
#[inline]
fn gray_blend(d: u32, s: u32, a: u32) -> u32 {
    let ia = 256 - a;
    (((ia * (d & 0xFF00FF) + 0x7F007F) >> 8) & 0xFF00FF)
        + ((a * ((s >> 8) & 0xFF00FF) + 0x7F007F) & 0xFF00FF00)
        + (((a * (s & 0xFF00FF) + 0x7F007F) >> 8) & 0xFF00FF)
        + ((ia * ((d >> 8) & 0xFF00FF) + 0x7F007F) & 0xFF00FF00)
}

// --- ClearType DIB path (6×1) --------------------------------------------------

/// GDI ClearType gamma table: `[0..256)` is the inverse
/// gamma `round((i/255)^(1/γ)·255)` (gamma-space → display), `[256..512)` the forward
/// `round((i/255)^γ·255)` (display → gamma-space); endpoints pinned 0/255.
fn gamma_table(gamma: f32) -> [u8; 512] {
    let mut t = [0u8; 512];
    for i in 1..255usize {
        let x = i as f32 / 255.0;
        t[i] = (crate::crt::powf(x, 1.0 / gamma) * 255.0 + 0.5).floor() as u8;
        t[256 + i] = (crate::crt::powf(x, gamma) * 255.0 + 0.5).floor() as u8;
    }
    t[255] = 255;
    t[511] = 255;
    t
}

/// GDI enhanced-contrast table: the contrast-adjusted
/// coverage weight `round((k+1)c/(kc+1)·256)` (`c=i/255`, 0..256), for the light-on-dark-adjusted
/// ClearType enhanced-contrast scalar `k`.
fn ec_table(k: f32) -> [u16; 256] {
    let mut t = [0u16; 256];
    for i in 1..255usize {
        let c = i as f32 / 255.0;
        t[i] = (((k + 1.0) * c) / (c * k + 1.0) * 256.0 + 0.5).floor() as u16;
    }
    t[255] = 256;
    t
}

/// One ClearType channel composite: gamma-space blend `inv[(w·fwd[fg] + 128 + (256−w)·fwd[dst]) >> 8]`,
/// `w` the EC-corrected coverage weight. The dst alpha byte is left untouched (ClearType is RGB-only).
#[inline]
fn ct_blend(dst_ch: u32, fg_ch: u32, w: u32, g: &[u8; 512]) -> u32 {
    let idx = ((w * g[256 + fg_ch as usize] as u32 + 128 + (256 - w) * g[256 + dst_ch as usize] as u32) >> 8) as usize;
    g[idx] as u32
}

/// Composite the run's glyph-run analysis texture onto the DIB, as the bitmap render target draws the analysis it builds
/// ([`super::glyph_run_analysis_texture`] at the target's transform and resolved rendering mode): `pixel(texel, dst)`
/// for every pixel with coverage, `texel` one byte grayscale or three ClearType. Returns the texture's bounds, the black
/// box, or `None` for a run the analysis does not take here (outline, aliased).
#[allow(clippy::too_many_arguments)]
fn composite(dib: &mut [u32], width: u32, height: u32, dt: &[f64; 6], run: &GlyphRun, aa: u32, params: &RenderingParams, pixel: impl Fn(&[u8], u32) -> u32) -> Option<[i32; 4]> {
    let font = FontRef::from_index(run.font_data, run.face_index).ok()?;
    let mode = recommended_rendering_mode(run, dt, aa, params);
    if mode == MODE_OUTLINE || mode == MODE_ALIASED {
        return None;
    }
    // ClearType below level 1 moves the red and blue subpixels one sample toward the green one, level 0 two; the
    // GDI-compatible modes keep level 1.
    let level = if matches!(mode, MODE_GDI_CLASSIC | MODE_GDI_NATURAL) { 1.0 } else { params.cleartype_level };
    let _shift = super::raster::CtShift::set(if level >= 1.0 { 0 } else if level <= 0.0 { 2 } else { 1 });
    // The analysis takes the baseline as given, unsnapped (as CreateGlyphRunAnalysis does).
    let tex = super::glyph_run_analysis_texture(dt, &GlyphRun { no_snap: true, ..*run }, &font, aa, mode, params.grid_fit);
    let bpp = if aa == AA_CLEARTYPE { 3 } else { 1 };
    let w = tex.width();
    for y in tex.top.max(0)..tex.bottom.min(height as i32) {
        for x in tex.left.max(0)..tex.right.min(width as i32) {
            let o = ((y - tex.top) * w + (x - tex.left)) as usize * bpp;
            let t = &tex.data[o..o + bpp];
            if t.iter().all(|&v| v == 0) {
                continue;
            }
            let i = y as usize * width as usize + x as usize;
            dib[i] = pixel(t, dib[i]);
        }
    }
    Some(if w > 0 && tex.height() > 0 { [tex.left, tex.top, tex.right, tex.bottom] } else { [0; 4] })
}

/// The ClearType path: each colour channel composites its own subpixel's coverage (blue and red swapped under BGR
/// geometry, their mean under flat) through the GDI ClearType gamma and enhanced-contrast tables (RGB only, dst alpha
/// preserved).
fn draw_cleartype(dib: &mut [u32], width: u32, height: u32, dt: &[f64; 6], run: &GlyphRun, color: u32, params: &RenderingParams) -> Option<[i32; 4]> {
    let (fg_r, fg_g, fg_b) = (color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF);
    // The GDI-compatible modes blend as GDI's ClearType does, at gamma 1.2 with no enhanced contrast, whatever the params
    // say (VM: Arial 'Hamburg 0' GDI classic and GDI natural, params gamma 1.0 to 3.0, white and coloured ink: 20 of 20).
    let gdi = matches!(recommended_rendering_mode(run, dt, AA_CLEARTYPE, params), MODE_GDI_CLASSIC | MODE_GDI_NATURAL);
    let gamma = gamma_table(if gdi { 1.2 } else { params.gamma });
    // ClearType enhanced contrast, light-on-dark-adjusted (0 for white — which drops out below).
    let k = light_on_dark(if gdi { 0.0 } else { params.enhanced_contrast }, fg_r as f32 / 255.0, fg_g as f32 / 255.0, fg_b as f32 / 255.0);
    let ec = ec_table(k);
    let geometry = params.pixel_geometry;
    composite(dib, width, height, dt, run, AA_CLEARTYPE, params, |t, d| {
        let (r, g, b) = match geometry {
            0 => {
                let m = t[1] as u32;
                (m, m, m)
            }
            2 => (t[2] as u32, t[1] as u32, t[0] as u32),
            _ => (t[0] as u32, t[1] as u32, t[2] as u32),
        };
        let out_b = ct_blend(d & 0xFF, fg_b, ec[b as usize] as u32, &gamma);
        let out_g = ct_blend((d >> 8) & 0xFF, fg_g, ec[g as usize] as u32, &gamma);
        let out_r = ct_blend((d >> 16) & 0xFF, fg_r, ec[r as usize] as u32, &gamma);
        (d & 0xFF000000) | (out_r << 16) | (out_g << 8) | out_b
    })
}

/// The grayscale path: the analysis' coverage as its sub-sample count (8×1, or 4×4 natural symmetric), composited
/// with the GDI alpha curve + straight-alpha composite (opaque fg = `0xFF<<24 | R<<16 | G<<8 | B`).
fn draw_grayscale(dib: &mut [u32], width: u32, height: u32, dt: &[f64; 6], run: &GlyphRun, color: u32, params: &RenderingParams) -> Option<[i32; 4]> {
    let (rr, gg, bb) = (color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF);
    let fg = 0xFF000000 | (rr << 16) | (gg << 8) | bb;
    let k = light_on_dark(params.grayscale_contrast, rr as f32 / 255.0, gg as f32 / 255.0, bb as f32 / 255.0);
    let n = if recommended_rendering_mode(run, dt, AA_GRAYSCALE, params) == MODE_NATURAL_SYMMETRIC { 16 } else { 8 };
    let table = alpha_table(k, params.gamma, color, n);
    composite(dib, width, height, dt, run, AA_GRAYSCALE, params, |t, dst| {
        let count = (t[0] as u32 * n + 127) / 255;
        match count {
            0 => dst,
            c if c >= n => fg,
            c => gray_blend(dst, fg, table[c as usize - 1] as u32),
        }
    })
}

/// Composite one positioned glyph run onto a top-down BGRA32 DIB exactly as
/// `IDWriteBitmapRenderTarget::DrawGlyphRun`. `color` is the text COLORREF (`0x00BBGGRR`); `grayscale`
/// selects the grayscale target vs ClearType (the default). A run the GDI paths do not take (outline, aliased) draws
/// through the Direct2D text core over the DIB with ignored alpha. Returns the black box, the device rect the run draws
/// into (`[left, top, right, bottom]`, all zero for nothing).
pub fn draw_glyph_run_gdi(dib: &mut [u32], width: u32, height: u32, dt: &[f64; 6], run: &GlyphRun, color: u32, grayscale: bool, params: &RenderingParams) -> [i32; 4] {
    if run.glyphs.is_empty() {
        return [0; 4];
    }
    let drawn = if grayscale {
        draw_grayscale(dib, width, height, dt, run, color, params)
    } else {
        draw_cleartype(dib, width, height, dt, run, color, params)
    };
    if let Some(b) = drawn {
        return b;
    }
    use d2d_types::abi::{D2D1_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM};
    use d2d_types::contracts::{ImageDesc, PixelBuffer};
    let mut buf = PixelBuffer {
        desc: ImageDesc { width, height, format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha_mode: D2D1_ALPHA_MODE_IGNORE, dpi_x: 96.0, dpi_y: 96.0 },
        stride: width as usize * 4,
        data: dib.iter().flat_map(|p| p.to_le_bytes()).collect(),
    };
    let fg = [(color & 0xFF) as f32 / 255.0, ((color >> 8) & 0xFF) as f32 / 255.0, ((color >> 16) & 0xFF) as f32 / 255.0, 1.0];
    super::render_glyph_run(&mut buf, dt, run, fg, if grayscale { AA_GRAYSCALE } else { AA_CLEARTYPE }, params);
    // The DIB's alpha stays as it was (VM: aliased mode over a cleared DIB leaves alpha 0 under the ink); the black box is
    // the pixels the run changed.
    let mut b = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for (i, (d, s)) in dib.iter_mut().zip(buf.data.as_chunks::<4>().0).enumerate() {
        let v = (*d & 0xFF00_0000) | (u32::from_le_bytes(*s) & 0x00FF_FFFF);
        if v != *d {
            let (x, y) = ((i % width as usize) as i32, (i / width as usize) as i32);
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
        }
        *d = v;
    }
    if b[2] > b[0] { b } else { [0; 4] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_white_on_black() {
        // White fg over black by half alpha: every channel ≈ grey 0x7F (packed /256 straight-alpha).
        assert_eq!(gray_blend(0x00000000, 0xFFFFFFFF, 128), 0x7F7F7F7F);
        // Zero alpha leaves the destination untouched.
        assert_eq!(gray_blend(0x12345678, 0xFFFFFFFF, 0) & 0x00FFFFFF, 0x00345678);
    }

    #[test]
    fn cleartype_flat_curve_matches_native() {
        // White fg on black, γ2.2, EC0: the GDI ClearType-flat grey for each 6×1 coverage count,
        // verified byte-for-byte against native DrawGlyphRun (dwrite-probe/GetBitmapData on the VM,
        // Arial 'H'): counts 1/2/4/5 → 114/155/212/235, full → opaque white.
        let g = gamma_table(2.2);
        let ec = ec_table(0.0);
        let grey = |count: u32| ct_blend(0, 255, ec[((count * 255 + 3) / 6) as usize] as u32, &g) as u8;
        assert_eq!([grey(1), grey(2), grey(4), grey(5), grey(6)], [114, 155, 212, 235, 255]);
    }

    #[test]
    fn grayscale_curve_matches_native() {
        // White fg on black, γ2.2: the 8×1 grayscale grey for coverage counts 2 and 6, verified against
        // native's explicit-grayscale DrawGlyphRun (dwrite-probe, Arial 'H'): count2→127, count6→227.
        let t = alpha_table(0.0, 2.2, 0xFFFFFF, 8);
        let grey = |count: usize| (gray_blend(0, 0xFFFFFFFF, t[count - 1] as u32) & 0xFF) as u8;
        assert_eq!((grey(2), grey(6)), (127, 227));
    }

    #[test]
    fn alpha_table_monotone_and_bounded() {
        // Black text, gamma 2.2, full contrast: 7 entries (counts 1..7), strictly increasing, in 0..255.
        let t = alpha_table(1.0, 2.2, 0x000000, 8);
        assert_eq!(t.len(), 7);
        assert!(t.windows(2).all(|w| w[0] < w[1]));
        // Gamma 1.0 → no parabola; white → ramp 0 so contrast drops out (identity curve × 256).
        let id = alpha_table(0.0, 1.0, 0xFFFFFF, 8);
        assert_eq!(id, vec![32, 64, 96, 128, 160, 192, 224]);
    }

    /// VM `IDWriteBitmapRenderTarget::DrawGlyphRun` (`gdi_raster_native.jsonl`, through the harness's analysis-dump):
    /// Arial 'Hamburg 0' at em 16 on a cleared DIB under custom rendering params at gamma 1.0 to 3.0, ClearType and
    /// grayscale, a coloured ink, enhanced and grayscale contrast 0, 0.5 and 2, every rendering mode, rotated,
    /// quarter-turned, scaled and sheared transforms and 1.25 pixels per DIP, and Segoe UI and Times New Roman under other
    /// levels and pixel geometries; the DIB's hash and the black box. Gated on `D2D_FONTS`.
    #[test]
    fn bitmap_render_target_matches_native() {
        let Some(dir) = std::env::var_os("D2D_FONTS") else { return };
        let (mut bad, mut ran) = (Vec::new(), 0);
        for (n, line) in include_str!("gdi_raster_native.jsonl").lines().enumerate() {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
            let get = |k: &str, d: Vec<f64>| -> Vec<f64> { serde_json::from_value(c[k].clone()).unwrap_or(d) };
            let file = match c["font"].as_str().unwrap() {
                "Arial" => "arial.ttf",
                "Segoe UI" => "segoeui.ttf",
                _ => "times.ttf",
            };
            let Ok(bytes) = std::fs::read(std::path::Path::new(&dir).join(file)) else { continue };
            let ids: Vec<u16> = serde_json::from_value(c["ids"].clone()).unwrap();
            let adv = get("adv", vec![]);
            let glyphs: Vec<super::super::Glyph> = ids.iter().zip(&adv).map(|(&id, &a)| super::super::Glyph { id, advance: a as f32, offset: [0.0, 0.0] }).collect();
            let size = get("size", vec![96.0, 40.0]);
            let (w, h) = (size[0] as u32, size[1] as u32);
            let ppd = c["ppd"].as_f64().unwrap_or(1.0);
            let x = get("xf", vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            let dt = [x[0] * ppd, x[1] * ppd, x[2] * ppd, x[3] * ppd, x[4], x[5]];
            let bl = get("baseline", vec![4.3, 26.6]);
            let run = GlyphRun { font_data: &bytes, face_index: 0, em_size: c["em"].as_f64().unwrap() as f32, glyphs: &glyphs, baseline_origin: [bl[0] as f32, bl[1] as f32], measuring_mode: c["measuring"].as_u64().unwrap_or(0) as u32, is_sideways: false, bidi_level: 0, no_snap: false, simulations: 0, coords: &[], coords_fixed: &[] };
            let p = get("params", vec![2.2, 1.0, 1.0, 0.0, 4.0]);
            let params = RenderingParams { gamma: p[0] as f32, enhanced_contrast: p[1] as f32, grayscale_contrast: c["gray"].as_f64().unwrap_or(1.0) as f32, cleartype_level: p[2] as f32, pixel_geometry: p[3] as u32, rendering_mode: p[4] as u32, ..RenderingParams::default() };
            let mut dib = vec![0u32; (w * h) as usize];
            let bb = draw_glyph_run_gdi(&mut dib, w, h, &dt, &run, c["color"].as_u64().unwrap_or(0xFFFFFF) as u32, c["aa"].as_u64() == Some(1), &params);
            let fnv = dib.iter().flat_map(|p| p.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
            let nonzero = dib.iter().filter(|&&v| v & 0xFF_FFFF != 0).count();
            ran += 1;
            let want_bb: [i32; 4] = serde_json::from_value(c["blackbox"].clone()).unwrap();
            if format!("{fnv:016x}") != c["fnv"].as_str().unwrap() || bb != want_bb {
                bad.push(format!("#{n} {} aa {} params {} gray {} color {} xf {} ppd {}: nonzero {nonzero} want {}, black box {bb:?} want {want_bb:?}", c["font"], c["aa"], c["params"], c["gray"], c["color"], c["xf"], c["ppd"], c["nonzero"]));
            }
        }
        assert!(ran > 0 && bad.is_empty(), "{} of {ran} DIBs differ:\n{}", bad.len(), bad.join("\n"));
    }
}
