//! `IDWriteFactory2::TranslateColorGlyphRun` and `IDWriteFactory4::TranslateColorGlyphRun` + their
//! `IDWriteColorGlyphRunEnumerator1`. A run splits into (VM `TranslateColorGlyphRun`, Segoe UI Emoji and a test font
//! with PNG strikes, every field of each sub-run):
//! - the glyphs without colour, as one run of the whole glyph array at the run's origin with each colour glyph swapped
//!   for glyph 1, its colour transparent black and its palette index `0xFFFF` (none when every glyph has colour);
//! - each COLRv0 layer of each colour glyph, a one-glyph run at the glyph's pen position in the layer's CPAL colour;
//! - each span of consecutive glyphs with a bitmap of an asked-for format, one run at its first glyph's pen position.
//!
//! A sub-run's image format is the asked-for outline format the font has (TrueType or CFF), with COLR for a layer, or
//! the bitmap's format; its measuring mode the call's, a bitmap run's natural. IDWriteFactory2 asks for TrueType, CFF
//! and COLR. A run with nothing in colour, or a palette index past the font's palettes, is `DWRITE_E_NOCOLOR`; asking
//! IDWriteFactory4 for a paint tree is `E_INVALIDARG`.
//!
//! The COLRv0 layer decomposition lives in `d2d::text::color::colrv0_layers` (additive, shared);
//! this module is the COM enumerator, the CPAL colour lookup and the split.

use super::{E_INVALIDARG, ITextInterop};
use core::cell::Cell;
use core::mem::ManuallyDrop;
use core::slice;
use d2d::text::color::colrv0_layers;
use skrifa::{FontRef, GlyphId, MetadataProvider};
use windows::Win32::Graphics::DirectWrite::*;
use windows_core::{BOOL, HRESULT, Interface, Result as WResult, implement};

const DWRITE_E_NOCOLOR: HRESULT = HRESULT(0x8898_500Cu32 as i32);
const PALETTE_FOREGROUND: u16 = 0xFFFF;

/// One decomposed sub-run: its owned glyph arrays plus the colour, palette, origin, image format and measuring mode. The
/// `DWRITE_COLOR_GLYPH_RUN1` the enumerator hands out points into these (kept stable by the `Box`).
struct SubRun {
    glyphs: Vec<u16>,
    advances: Option<Vec<f32>>,
    offsets: Option<Vec<DWRITE_GLYPH_OFFSET>>,
    ox: f32,
    oy: f32,
    color: DWRITE_COLOR_F,
    palette: u16,
    format: DWRITE_GLYPH_IMAGE_FORMATS,
    measuring: DWRITE_MEASURING_MODE,
}

#[implement(IDWriteColorGlyphRunEnumerator1)]
pub(crate) struct EnumObj {
    face: IDWriteFontFace,
    em_size: f32,
    sideways: BOOL,
    bidi: u32,
    runs: Vec<Box<SubRun>>,
    cur: Cell<i32>,
    // The current sub-run's `DWRITE_COLOR_GLYPH_RUN1`, rebuilt on each `GetCurrentRun` and kept alive
    // until the next call (its `fontFace` is a counted ref we drop when it is replaced/dropped). The
    // base `IDWriteColorGlyphRunEnumerator::GetCurrentRun` returns `&run1.Base` (same address).
    out: Cell<*mut DWRITE_COLOR_GLYPH_RUN1>,
}

impl Drop for EnumObj {
    fn drop(&mut self) {
        self.clear_out();
    }
}

impl EnumObj {
    fn clear_out(&self) {
        let p = self.out.replace(core::ptr::null_mut());
        if !p.is_null() {
            let mut b = unsafe { Box::from_raw(p) };
            unsafe { ManuallyDrop::drop(&mut b.Base.glyphRun.fontFace) }; // release the counted face ref
        }
    }

    /// Build the current sub-run's `DWRITE_COLOR_GLYPH_RUN1`, store it (freeing any previous), and
    /// return the pointer. Both `GetCurrentRun` overloads share it; the base one re-casts to `&Base`.
    fn build_run1(&self, i: usize) -> *mut DWRITE_COLOR_GLYPH_RUN1 {
        self.clear_out();
        let sr = &self.runs[i];
        let cgr = Box::new(DWRITE_COLOR_GLYPH_RUN1 {
            Base: DWRITE_COLOR_GLYPH_RUN {
                glyphRun: DWRITE_GLYPH_RUN {
                    fontFace: ManuallyDrop::new(Some(self.face.clone())),
                    fontEmSize: self.em_size,
                    glyphCount: sr.glyphs.len() as u32,
                    glyphIndices: sr.glyphs.as_ptr(),
                    glyphAdvances: sr.advances.as_ref().map_or(core::ptr::null(), |a| a.as_ptr()),
                    glyphOffsets: sr.offsets.as_ref().map_or(core::ptr::null(), |o| o.as_ptr()),
                    isSideways: self.sideways,
                    bidiLevel: self.bidi,
                },
                glyphRunDescription: core::ptr::null_mut(),
                baselineOriginX: sr.ox,
                baselineOriginY: sr.oy,
                runColor: sr.color,
                paletteIndex: sr.palette,
            },
            glyphImageFormat: sr.format,
            measuringMode: sr.measuring,
        });
        let p = Box::into_raw(cgr);
        self.out.set(p);
        p
    }
}

/// `TranslateColorGlyphRun`: build the enumerator, or `DWRITE_E_NOCOLOR` if no glyph has colour. `measuring` is the
/// run's `DWRITE_MEASURING_MODE`; `formats` IDWriteFactory4's asked-for image formats, `None` for IDWriteFactory2.
pub(crate) fn create(bx: f32, by: f32, run: *const DWRITE_GLYPH_RUN, palette_index: u32, measuring: DWRITE_MEASURING_MODE, formats: Option<DWRITE_GLYPH_IMAGE_FORMATS>) -> WResult<IDWriteColorGlyphRunEnumerator> {
    if run.is_null() {
        return Err(E_INVALIDARG.into());
    }
    let want = formats.map_or(DWRITE_GLYPH_IMAGE_FORMATS_TRUETYPE.0 | DWRITE_GLYPH_IMAGE_FORMATS_CFF.0 | DWRITE_GLYPH_IMAGE_FORMATS_COLR.0, |f| f.0);
    if want & DWRITE_GLYPH_IMAGE_FORMATS_COLR_PAINT_TREE.0 != 0 {
        return Err(E_INVALIDARG.into());
    }
    let run = unsafe { &*run };
    let Some(face) = run.fontFace.as_ref() else { return Err(E_INVALIDARG.into()) };
    let interop: ITextInterop = face.cast().map_err(|_| windows_core::Error::from(E_INVALIDARG))?;
    let (mut data, mut len, mut index) = (core::ptr::null(), 0usize, 0u32);
    if unsafe { interop.FontBlob(&mut data, &mut len, &mut index) }.is_err() || data.is_null() {
        return Err(E_INVALIDARG.into());
    }
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    let Ok(font) = FontRef::from_index(bytes, index) else { return Err(E_INVALIDARG.into()) };

    let n = run.glyphCount as usize;
    let ids = unsafe { slice::from_raw_parts(run.glyphIndices, n) };
    let adv: Option<&[f32]> = (!run.glyphAdvances.is_null()).then(|| unsafe { slice::from_raw_parts(run.glyphAdvances, n) });
    let off: Option<&[DWRITE_GLYPH_OFFSET]> = (!run.glyphOffsets.is_null()).then(|| unsafe { slice::from_raw_parts(run.glyphOffsets, n) });

    // The palette asked for; past the font's palettes nothing is in colour.
    let palettes = font.color_palettes();
    let Some(palette) = palettes.get(palette_index as u16) else { return Err(DWRITE_E_NOCOLOR.into()) };
    let outline = if font.table_data(skrifa::Tag::new(b"CFF ")).is_some() { DWRITE_GLYPH_IMAGE_FORMATS_CFF.0 } else { DWRITE_GLYPH_IMAGE_FORMATS_TRUETYPE.0 } & want;
    let bitmaps = DWRITE_GLYPH_IMAGE_FORMATS_PNG.0 | DWRITE_GLYPH_IMAGE_FORMATS_JPEG.0 | DWRITE_GLYPH_IMAGE_FORMATS_TIFF.0 | DWRITE_GLYPH_IMAGE_FORMATS_PREMULTIPLIED_B8G8R8A8.0;
    enum Kind {
        Plain,
        Layers(Vec<d2d::text::color::ColorLayer>),
        Bitmap(i32),
    }
    let kinds: Vec<Kind> = ids
        .iter()
        .map(|&g| {
            if let Some(layers) = (want & DWRITE_GLYPH_IMAGE_FORMATS_COLR.0 != 0).then(|| colrv0_layers(&font, GlyphId::new(g as u32))).flatten() {
                return Kind::Layers(layers);
            }
            let b = super::fonts::glyph_image_formats(&font, g, 0, u32::MAX).0 & want & bitmaps;
            if b != 0 { Kind::Bitmap(1 << b.trailing_zeros()) } else { Kind::Plain }
        })
        .collect();
    if kinds.iter().all(|k| matches!(k, Kind::Plain)) {
        return Err(DWRITE_E_NOCOLOR.into());
    }
    let clear = DWRITE_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
    let mut runs: Vec<Box<SubRun>> = Vec::new();
    if kinds.iter().any(|k| matches!(k, Kind::Plain)) {
        let glyphs = ids.iter().zip(&kinds).map(|(&g, k)| if matches!(k, Kind::Plain) { g } else { 1 }).collect();
        runs.push(Box::new(SubRun { glyphs, advances: adv.map(<[f32]>::to_vec), offsets: off.map(<[DWRITE_GLYPH_OFFSET]>::to_vec), ox: bx, oy: by, color: clear, palette: PALETTE_FOREGROUND, format: DWRITE_GLYPH_IMAGE_FORMATS(outline), measuring }));
    }
    // A right-to-left run's pen walks left from its origin.
    let step = |i: usize| adv.map_or(0.0, |a| a[i]) * if run.bidiLevel & 1 == 1 { -1.0 } else { 1.0 };
    let (mut pen, mut i) = (bx, 0usize);
    while i < n {
        match &kinds[i] {
            Kind::Plain => {}
            Kind::Layers(layers) => {
                // A layer run carries the run's first advance and offset whichever glyph it is of (VM: the second and third
                // glyphs' layers advance by the first glyph's 10 DIPs, not their own 11 and 12).
                for layer in layers {
                    let color = cpal(Some(&palette), layer.palette_index);
                    runs.push(Box::new(SubRun { glyphs: vec![layer.glyph], advances: adv.map(|a| vec![a[0]]), offsets: off.map(|o| vec![o[0]]), ox: pen, oy: by, color, palette: layer.palette_index, format: DWRITE_GLYPH_IMAGE_FORMATS(outline | DWRITE_GLYPH_IMAGE_FORMATS_COLR.0), measuring }));
                }
            }
            &Kind::Bitmap(f) => {
                let start = (i, pen);
                while i + 1 < n && matches!(kinds[i + 1], Kind::Bitmap(g) if g == f) {
                    pen += step(i);
                    i += 1;
                }
                let r = start.0..i + 1;
                runs.push(Box::new(SubRun { glyphs: ids[r.clone()].to_vec(), advances: adv.map(|a| a[r.clone()].to_vec()), offsets: off.map(|o| o[r.clone()].to_vec()), ox: start.1, oy: by, color: clear, palette: PALETTE_FOREGROUND, format: DWRITE_GLYPH_IMAGE_FORMATS(f), measuring: DWRITE_MEASURING_MODE_NATURAL }));
            }
        }
        pen += step(i);
        i += 1;
    }
    let e: IDWriteColorGlyphRunEnumerator1 = EnumObj { face: face.clone(), em_size: run.fontEmSize, sideways: run.isSideways, bidi: run.bidiLevel, runs, cur: Cell::new(-1), out: Cell::new(core::ptr::null_mut()) }.into();
    Ok(e.cast()?)
}

/// CPAL entry `index` as straight RGBA (0..1), or the foreground sentinel → opaque black placeholder
/// (the caller uses its own brush when `paletteIndex == 0xFFFF`).
fn cpal(palette: Option<&skrifa::color::ColorPalette>, index: u16) -> DWRITE_COLOR_F {
    if index == PALETTE_FOREGROUND {
        return DWRITE_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };
    }
    let c = palette.and_then(|p| p.colors().get(index as usize).copied());
    match c {
        // Each channel times 1/255 in f32 (VM: 29 is 0.113725498, not 29/255's 0.113725491).
        Some(c) => DWRITE_COLOR_F { r: c.red as f32 * (1.0 / 255.0), g: c.green as f32 * (1.0 / 255.0), b: c.blue as f32 * (1.0 / 255.0), a: c.alpha as f32 * (1.0 / 255.0) },
        None => DWRITE_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
    }
}

impl IDWriteColorGlyphRunEnumerator_Impl for EnumObj_Impl {
    fn MoveNext(&self) -> WResult<BOOL> {
        self.clear_out();
        let next = self.cur.get() + 1;
        self.cur.set(next);
        Ok(((next as usize) < self.runs.len()).into())
    }
    fn GetCurrentRun(&self) -> WResult<*mut DWRITE_COLOR_GLYPH_RUN> {
        let i = self.cur.get();
        if i < 0 || (i as usize) >= self.runs.len() {
            return Err(E_INVALIDARG.into());
        }
        // `Base` is the first field of `DWRITE_COLOR_GLYPH_RUN1`, so the RUN1 pointer IS the base one.
        Ok(self.build_run1(i as usize) as *mut DWRITE_COLOR_GLYPH_RUN)
    }
}

impl IDWriteColorGlyphRunEnumerator1_Impl for EnumObj_Impl {
    fn GetCurrentRun(&self) -> WResult<*mut DWRITE_COLOR_GLYPH_RUN1> {
        let i = self.cur.get();
        if i < 0 || (i as usize) >= self.runs.len() {
            return Err(E_INVALIDARG.into());
        }
        Ok(self.build_run1(i as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::super::fonts::{FaceObj, FontSource};
    use core::mem::ManuallyDrop;
    use std::sync::Arc;
    use windows::Win32::Graphics::DirectWrite::*;
    use windows_core::{BOOL, Interface};

    /// VM `TranslateColorGlyphRun` (`testdata/color_runs_native.jsonl`, captured with the harness's analysis-dump):
    /// IDWriteFactory2 and IDWriteFactory4 under each image-format request, measuring mode, palette, direction and
    /// orientation, over Segoe UI Emoji's COLRv0 emoji beside plain glyphs and the test fonts with COLRv1 glyphs and PNG
    /// strikes; every field of every sub-run. Segoe UI Emoji's cases need `D2D_FONTS`.
    #[test]
    fn color_runs_match_native() {
        let factory: IDWriteFactory7 = super::super::factory::FactoryObj::new().into();
        let (mut bad, mut ran) = (Vec::new(), 0);
        for line in include_str!("../../testdata/color_runs_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let name = case["font"].as_str().unwrap();
            let path = match name {
                "Segoe UI Emoji" => match std::env::var_os("D2D_FONTS") {
                    Some(d) => std::path::Path::new(&d).join("seguiemj.ttf"),
                    None => continue,
                },
                file => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata").join(file),
            };
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let bytes = Arc::new(bytes);
            let face7: IDWriteFontFace7 = FaceObj { bytes: bytes.clone(), index: 0, family: name.into(), source: FontSource::Bytes(bytes), sims: 0, axis_values: Vec::new() }.into();
            let face: IDWriteFontFace = face7.cast().unwrap();
            let ids: Vec<u16> = serde_json::from_value(case["ids"].clone()).unwrap();
            let advances: Vec<f32> = (0..ids.len()).map(|i| 10.0 + i as f32).collect();
            let offsets = vec![DWRITE_GLYPH_OFFSET::default(); ids.len()];
            let run = DWRITE_GLYPH_RUN {
                fontFace: ManuallyDrop::new(Some(face.clone())),
                fontEmSize: 32.0,
                glyphCount: ids.len() as u32,
                glyphIndices: ids.as_ptr(),
                glyphAdvances: advances.as_ptr(),
                glyphOffsets: offsets.as_ptr(),
                isSideways: BOOL(case["sideways"].as_bool().unwrap_or(false) as i32),
                bidiLevel: case["bidi"].as_u64().unwrap_or(0) as u32,
            };
            let measuring = DWRITE_MEASURING_MODE(case["measuring"].as_i64().unwrap_or(0) as i32);
            let palette = case["palette"].as_u64().unwrap_or(0) as u32;
            let en = unsafe {
                if case["factory4"].as_bool().unwrap_or(false) {
                    let f4: IDWriteFactory4 = factory.cast().unwrap();
                    let formats = DWRITE_GLYPH_IMAGE_FORMATS(case["formats"].as_i64().unwrap() as i32);
                    f4.TranslateColorGlyphRun(windows_numerics::Vector2 { X: 3.5, Y: 40.25 }, &run, None, formats, measuring, None, palette).and_then(|e| e.cast::<IDWriteColorGlyphRunEnumerator>())
                } else {
                    let f2: IDWriteFactory2 = factory.cast().unwrap();
                    f2.TranslateColorGlyphRun(3.5, 40.25, &run, None, measuring, None, palette)
                }
            };
            let _ = ManuallyDrop::into_inner(run.fontFace);
            let (hr, runs) = match en {
                Err(e) => (Some(format!("0x{:08x}", e.code().0 as u32)), Vec::new()),
                Ok(en) => {
                    let en1: IDWriteColorGlyphRunEnumerator1 = en.cast().unwrap();
                    let mut runs = Vec::new();
                    while unsafe { en1.MoveNext() }.unwrap().as_bool() {
                        let r = unsafe { &*en1.GetCurrentRun().unwrap() };
                        let g = &r.Base.glyphRun;
                        let n = g.glyphCount as usize;
                        let adv = unsafe { std::slice::from_raw_parts(g.glyphAdvances, n) }.to_vec();
                        let off: Vec<[f32; 2]> = unsafe { std::slice::from_raw_parts(g.glyphOffsets, n) }.iter().map(|o| [o.advanceOffset, o.ascenderOffset]).collect();
                        let c = r.Base.runColor;
                        // IDWriteFactory2's capture read the base run alone where the enumerator lacked RUN1 fields.
                        let f4 = case["factory4"].as_bool().unwrap_or(false) || case["runs"].get(0).is_some_and(|r| !r["format"].is_null());
                        runs.push(serde_json::json!({"ids": unsafe { std::slice::from_raw_parts(g.glyphIndices, n) }, "adv": adv, "off": off, "origin": [r.Base.baselineOriginX, r.Base.baselineOriginY],
                            "color": [c.r, c.g, c.b, c.a], "palette": r.Base.paletteIndex, "format": f4.then_some(r.glyphImageFormat.0), "measuring": f4.then_some(r.measuringMode.0),
                            "bidi": g.bidiLevel, "sideways": g.isSideways.as_bool()}));
                    }
                    (None, runs)
                }
            };
            ran += 1;
            // Numbers compare as the f32s they are.
            fn same(a: &serde_json::Value, b: &serde_json::Value) -> bool {
                match (a, b) {
                    (serde_json::Value::Number(x), serde_json::Value::Number(y)) => x.as_f64().map(|v| v as f32) == y.as_f64().map(|v| v as f32),
                    (serde_json::Value::Array(x), serde_json::Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y)),
                    (serde_json::Value::Object(x), serde_json::Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w))),
                    _ => a == b,
                }
            }
            let got = serde_json::Value::Array(runs);
            if hr != case["hr"].as_str().map(String::from) || !same(&got, &case["runs"]) {
                bad.push(format!("{name} {}: got {hr:?} {got}\n   want {} {}", case["text"], case["hr"], case["runs"]));
            }
        }
        assert!(ran > 0 && bad.is_empty(), "{} of {ran} cases differ:\n{}", bad.len(), bad.join("\n"));
    }
}
