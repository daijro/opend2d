//! analysis-dump [--scripts] [<cases.jsonl>]: `IDWriteTextAnalyzer`'s script, bidi and number-substitution analysis.
//!
//! `--scripts` prints one JSON line per script id `GetScriptProperties` answers (`{"id", "iso", "number", "lookahead",
//! "justification", "flags"}`), stopping at the first id it fails.
//!
//! Each case line is `{"text": "...", "rtl": bool, "locale": "en-us", "numsub": {"method": m, "locale": "ar-eg",
//! "ignore_user_override": bool}}` (`units` instead of `text` for raw UTF-16; `numsub` optional). The source holds
//! the whole text. Prints one line per case: the sink's script calls `[pos, len, script, shapes]`, bidi calls
//! `[pos, len, explicit, resolved]` and number-substitution calls `[pos, len, has_object]`, each in call order, or
//! the failing HRESULT per analysis. With `"font": "<family>"` it also shapes the text with `GetGlyphs` in that family's
//! regular face under the case's substitution, printing the glyph ids and each digit block's ids in the face; with an
//! `"em"` too, GetGlyphPlacements and GetGdiCompatibleGlyphPlacements of those glyphs, or of the case's `"place_ids"`.
//!
//! A case with `"metrics": {"em", "ppd", "natural", "sideways", "sims", "weight", "xf", "ids"}` and a `"font"` prints instead the
//! design and GDI-compatible glyph metrics, and IDWriteFontFace1's design and GDI-compatible advances, of the text's
//! glyphs (or `ids`) in that family's regular face under those simulations.
//!
//! A case with `"brt": {"em", "size", "ppd", "xf", "aa", "params", "gray", "baseline", "color", "measuring"}` and a `"font"`
//! prints IDWriteBitmapRenderTarget::DrawGlyphRun's DIB hash and inked box for the text (with `"dump"`, the box's pixels).
//!
//! A case with `"colorrun": {"font_file", "em", "formats", "factory4", "measuring", "palette", "sideways", "bidi"}` prints
//! TranslateColorGlyphRun's sub-runs over the text's glyphs, every field of each.

#[cfg(not(windows))]
fn main() {
    eprintln!("analysis-dump requires Windows");
    std::process::exit(2);
}

#[cfg(windows)]
use windows::{core::implement, Win32::Graphics::DirectWrite::*};

#[cfg(windows)]
#[implement(IDWriteTextAnalysisSource)]
struct Source {
    text: Vec<u16>,
    rtl: bool,
    locale: Vec<u16>,
    numsub: Option<IDWriteNumberSubstitution>,
}

#[cfg(windows)]
#[allow(non_snake_case)]
impl IDWriteTextAnalysisSource_Impl for Source_Impl {
    fn GetTextAtPosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> windows::core::Result<()> {
        unsafe {
            if (pos as usize) < self.text.len() {
                *s = self.text.as_ptr().add(pos as usize) as *mut u16;
                *len = self.text.len() as u32 - pos;
            } else {
                *s = std::ptr::null_mut();
                *len = 0;
            }
        }
        Ok(())
    }
    fn GetTextBeforePosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> windows::core::Result<()> {
        unsafe {
            if pos > 0 && pos as usize <= self.text.len() {
                *s = self.text.as_ptr() as *mut u16;
                *len = pos;
            } else {
                *s = std::ptr::null_mut();
                *len = 0;
            }
        }
        Ok(())
    }
    fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
        if self.rtl { DWRITE_READING_DIRECTION_RIGHT_TO_LEFT } else { DWRITE_READING_DIRECTION_LEFT_TO_RIGHT }
    }
    fn GetLocaleName(&self, pos: u32, len: *mut u32, name: *mut *mut u16) -> windows::core::Result<()> {
        unsafe {
            *len = (self.text.len() as u32).saturating_sub(pos);
            *name = self.locale.as_ptr() as *mut u16;
        }
        Ok(())
    }
    fn GetNumberSubstitution(&self, pos: u32, len: *mut u32, ns: *mut Option<IDWriteNumberSubstitution>) -> windows::core::Result<()> {
        unsafe {
            *len = (self.text.len() as u32).saturating_sub(pos);
            *ns = self.numsub.clone();
        }
        Ok(())
    }
}

#[cfg(windows)]
#[derive(Default)]
struct Calls {
    script: Vec<[u32; 4]>,
    bidi: Vec<[u32; 4]>,
    numsub: Vec<[u32; 3]>,
}

#[cfg(windows)]
#[implement(IDWriteTextAnalysisSink)]
struct Sink {
    calls: std::rc::Rc<std::cell::RefCell<Calls>>,
}

#[cfg(windows)]
#[allow(non_snake_case)]
impl IDWriteTextAnalysisSink_Impl for Sink_Impl {
    fn SetScriptAnalysis(&self, pos: u32, len: u32, sa: *const DWRITE_SCRIPT_ANALYSIS) -> windows::core::Result<()> {
        let sa = unsafe { *sa };
        self.calls.borrow_mut().script.push([pos, len, sa.script as u32, sa.shapes.0 as u32]);
        Ok(())
    }
    fn SetLineBreakpoints(&self, _pos: u32, _len: u32, _bp: *const DWRITE_LINE_BREAKPOINT) -> windows::core::Result<()> {
        Ok(())
    }
    fn SetBidiLevel(&self, pos: u32, len: u32, explicit: u8, resolved: u8) -> windows::core::Result<()> {
        self.calls.borrow_mut().bidi.push([pos, len, explicit as u32, resolved as u32]);
        Ok(())
    }
    fn SetNumberSubstitution(&self, pos: u32, len: u32, ns: Option<&IDWriteNumberSubstitution>) -> windows::core::Result<()> {
        self.calls.borrow_mut().numsub.push([pos, len, ns.is_some() as u32]);
        Ok(())
    }
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    let factory = unsafe { DWriteCreateFactory::<IDWriteFactory>(DWRITE_FACTORY_TYPE_SHARED)? };
    let analyzer = unsafe { factory.CreateTextAnalyzer()? };
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("--scripts") {
        args.next();
        let a1: IDWriteTextAnalyzer1 = windows::core::Interface::cast(&analyzer)?;
        for id in 0u16..=u16::MAX {
            let sa = DWRITE_SCRIPT_ANALYSIS { script: id, shapes: DWRITE_SCRIPT_SHAPES_DEFAULT };
            let mut p = DWRITE_SCRIPT_PROPERTIES::default();
            if unsafe { a1.GetScriptProperties(sa, &mut p) }.is_err() {
                break;
            }
            let iso = p.isoScriptCode.to_le_bytes().iter().map(|&b| b as char).collect::<String>();
            println!("{}", serde_json::json!({"id": id, "iso": iso, "number": p.isoScriptNumber, "lookahead": p.clusterLookahead,
                "justification": p.justificationCharacter, "flags": p._bitfield}));
        }
    }
    let Some(path) = args.next() else { return Ok(()) };
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
        let case: serde_json::Value = serde_json::from_str(line)?;
        let text: Vec<u16> = match case["units"].as_array() {
            Some(u) => u.iter().map(|v| v.as_u64().unwrap_or(0) as u16).collect(),
            None => case["text"].as_str().unwrap_or("").encode_utf16().collect(),
        };
        // With `brt`: IDWriteBitmapRenderTarget::DrawGlyphRun of the text in the `font` family's regular face onto a fresh
        // `size` DIB under the case's custom rendering params (`params`: gamma, enhanced contrast, ClearType level,
        // geometry, mode; `gray`: grayscale contrast), antialias mode (`aa`), pixels per DIP and transform; prints the
        // DIB's FNV-1a hash, its inked box and the black-box rect.
        if let Some(b) = case["brt"].as_object() {
            let mut fco: Option<IDWriteFontCollection> = None;
            unsafe { factory.GetSystemFontCollection(&mut fco, false)? };
            let fc = fco.ok_or_else(|| anyhow::anyhow!("no system font collection"))?;
            let (mut idx, mut exists) = (0u32, windows::Win32::Foundation::BOOL(0));
            unsafe { fc.FindFamilyName(&windows::core::HSTRING::from(case["font"].as_str().unwrap_or("Arial")), &mut idx, &mut exists)? };
            let face = unsafe { fc.GetFontFamily(idx)?.GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL)?.CreateFontFace()? };
            let cps: Vec<u32> = case["text"].as_str().unwrap_or("").chars().map(|c| c as u32).collect();
            let mut ids = vec![0u16; cps.len()];
            unsafe { face.GetGlyphIndices(cps.as_ptr(), cps.len() as u32, ids.as_mut_ptr())? };
            let em = b.get("em").and_then(|v| v.as_f64()).unwrap_or(16.0) as f32;
            let mut dm = vec![DWRITE_GLYPH_METRICS::default(); ids.len()];
            unsafe { face.GetDesignGlyphMetrics(ids.as_ptr(), ids.len() as u32, dm.as_mut_ptr(), false)? };
            let mut fm = DWRITE_FONT_METRICS::default();
            unsafe { face.GetMetrics(&mut fm) };
            let advances: Vec<f32> = dm.iter().map(|m| m.advanceWidth as f32 * em / fm.designUnitsPerEm as f32).collect();
            let offsets = vec![DWRITE_GLYPH_OFFSET::default(); ids.len()];
            let size: Vec<u32> = b.get("size").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or(vec![96, 40]);
            let gdi = unsafe { factory.GetGdiInterop()? };
            let brt = unsafe { gdi.CreateBitmapRenderTarget(None, size[0], size[1])? };
            if let Some(ppd) = b.get("ppd").and_then(|v| v.as_f64()) {
                unsafe { brt.SetPixelsPerDip(ppd as f32)? };
            }
            if let Some(t) = b.get("xf").and_then(|v| v.as_array()) {
                let v: Vec<f32> = t.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                unsafe { brt.SetCurrentTransform(Some(&DWRITE_MATRIX { m11: v[0], m12: v[1], m21: v[2], m22: v[3], dx: v[4], dy: v[5] }))? };
            }
            if let Some(aa) = b.get("aa").and_then(|v| v.as_i64()) {
                let b1: IDWriteBitmapRenderTarget1 = windows::core::Interface::cast(&brt)?;
                unsafe { b1.SetTextAntialiasMode(DWRITE_TEXT_ANTIALIAS_MODE(aa as i32))? };
            }
            let p: Vec<f32> = b.get("params").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or(vec![2.2, 1.0, 1.0, 0.0, 4.0]);
            let gray = b.get("gray").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let f1: IDWriteFactory1 = windows::core::Interface::cast(&factory)?;
            let rp: IDWriteRenderingParams1 = unsafe { f1.CreateCustomRenderingParams(p[0], p[1], gray, p[2], DWRITE_PIXEL_GEOMETRY(p[3] as i32), DWRITE_RENDERING_MODE(p[4] as i32))? };
            let rp0: IDWriteRenderingParams = windows::core::Interface::cast(&rp)?;
            let run = DWRITE_GLYPH_RUN {
                fontFace: std::mem::ManuallyDrop::new(Some(face.clone())),
                fontEmSize: em,
                glyphCount: ids.len() as u32,
                glyphIndices: ids.as_ptr(),
                glyphAdvances: advances.as_ptr(),
                glyphOffsets: offsets.as_ptr(),
                isSideways: false.into(),
                bidiLevel: 0,
            };
            let bl: Vec<f32> = b.get("baseline").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or(vec![4.3, 26.6]);
            let color = b.get("color").and_then(|v| v.as_u64()).unwrap_or(0xFFFFFF) as u32;
            let meas = DWRITE_MEASURING_MODE(b.get("measuring").and_then(|v| v.as_i64()).unwrap_or(0) as i32);
            let mut bb = windows::Win32::Foundation::RECT::default();
            let hr = unsafe { brt.DrawGlyphRun(bl[0], bl[1], meas, &run, &rp0, windows::Win32::Foundation::COLORREF(color), Some(&mut bb)) };
            let _ = std::mem::ManuallyDrop::into_inner(run.fontFace);
            let b2: IDWriteBitmapRenderTarget2 = windows::core::Interface::cast(&brt)?;
            let data = unsafe { b2.GetBitmapData()? };
            let px = unsafe { std::slice::from_raw_parts(data.pixels, (data.width * data.height) as usize) };
            let fnv = px.iter().flat_map(|p| p.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
            let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, -1i64, -1i64);
            for (i, &v) in px.iter().enumerate() {
                if v & 0x00FF_FFFF != 0 {
                    let (x, y) = ((i as u32 % data.width) as i64, (i as u32 / data.width) as i64);
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                }
            }
            // With `dump`: every DIB row of the inked box, each pixel's low three bytes as hex.
            let rows: Vec<String> = if b.get("dump").is_some() && x1 >= 0 {
                (y0..=y1).map(|y| (x0..=x1).map(|x| format!("{:06x}", px[(y as u32 * data.width + x as u32) as usize] & 0xFF_FFFF)).collect::<Vec<_>>().join(" ")).collect()
            } else {
                Vec::new()
            };
            println!("{}", serde_json::json!({"ids": ids, "adv": advances, "hr": hr.err().map(|e| format!("0x{:08x}", e.code().0 as u32)), "fnv": format!("{fnv:016x}"),
                "ink": [x0, y0, x1, y1], "blackbox": [bb.left, bb.top, bb.right, bb.bottom], "nonzero": px.iter().filter(|&&v| v & 0xFFFFFF != 0).count(), "rows": rows}));
            continue;
        }
        // With `colorrun`: TranslateColorGlyphRun over the text's glyphs in the face (a `font_file` by path, else the `font`
        // family's regular face), through IDWriteFactory4 with the `formats` asked for when `factory4`, else
        // IDWriteFactory2, printing every sub-run's fields or the failing HRESULT.
        if let Some(cr) = case["colorrun"].as_object() {
            let face: IDWriteFontFace = match cr.get("font_file").and_then(|v| v.as_str()) {
                Some(path) => unsafe {
                    let file = factory.CreateFontFileReference(&windows::core::HSTRING::from(path), None)?;
                    factory.CreateFontFace(DWRITE_FONT_FACE_TYPE_TRUETYPE, &[Some(file)], 0, DWRITE_FONT_SIMULATIONS_NONE)?
                },
                None => unsafe {
                    let mut fco: Option<IDWriteFontCollection> = None;
                    factory.GetSystemFontCollection(&mut fco, false)?;
                    let fc = fco.ok_or_else(|| anyhow::anyhow!("no system font collection"))?;
                    let (mut idx, mut exists) = (0u32, windows::Win32::Foundation::BOOL(0));
                    fc.FindFamilyName(&windows::core::HSTRING::from(case["font"].as_str().unwrap_or("Segoe UI Emoji")), &mut idx, &mut exists)?;
                    fc.GetFontFamily(idx)?.GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL)?.CreateFontFace()?
                },
            };
            let cps: Vec<u32> = case["text"].as_str().unwrap_or("").chars().map(|c| c as u32).collect();
            let mut ids = vec![0u16; cps.len()];
            unsafe { face.GetGlyphIndices(cps.as_ptr(), cps.len() as u32, ids.as_mut_ptr())? };
            let em = cr.get("em").and_then(|v| v.as_f64()).unwrap_or(32.0) as f32;
            let advances: Vec<f32> = ids.iter().enumerate().map(|(i, _)| 10.0 + i as f32).collect();
            let offsets = vec![DWRITE_GLYPH_OFFSET::default(); ids.len()];
            let run = DWRITE_GLYPH_RUN {
                fontFace: std::mem::ManuallyDrop::new(Some(face.clone())),
                fontEmSize: em,
                glyphCount: ids.len() as u32,
                glyphIndices: ids.as_ptr(),
                glyphAdvances: advances.as_ptr(),
                glyphOffsets: offsets.as_ptr(),
                isSideways: cr.get("sideways").and_then(|v| v.as_bool()).unwrap_or(false).into(),
                bidiLevel: cr.get("bidi").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            };
            let measuring = DWRITE_MEASURING_MODE(cr.get("measuring").and_then(|v| v.as_i64()).unwrap_or(0) as i32);
            let palette = cr.get("palette").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let (bx, by) = (3.5f32, 40.25f32);
            let out = |r: &DWRITE_COLOR_GLYPH_RUN, extra: Option<(i32, i32)>| {
                let g = &r.glyphRun;
                let n = g.glyphCount as usize;
                let sl = |p: *const u16| if p.is_null() { None } else { Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec()) };
                let adv = if g.glyphAdvances.is_null() { None } else { Some(unsafe { std::slice::from_raw_parts(g.glyphAdvances, n) }.to_vec()) };
                let off = if g.glyphOffsets.is_null() { None } else { Some(unsafe { std::slice::from_raw_parts(g.glyphOffsets, n) }.iter().map(|o| [o.advanceOffset, o.ascenderOffset]).collect::<Vec<_>>()) };
                serde_json::json!({"ids": sl(g.glyphIndices), "adv": adv, "off": off, "em": g.fontEmSize, "sideways": g.isSideways.as_bool(), "bidi": g.bidiLevel,
                    "face_same": g.fontFace.as_ref().map(|f| f == &face), "desc": !r.glyphRunDescription.is_null(), "origin": [r.baselineOriginX, r.baselineOriginY],
                    "color": [r.runColor.r, r.runColor.g, r.runColor.b, r.runColor.a], "palette": r.paletteIndex, "format": extra.map(|e| e.0), "measuring": extra.map(|e| e.1)})
            };
            let mut runs = Vec::new();
            let hr = if cr.get("factory4").and_then(|v| v.as_bool()).unwrap_or(false) {
                let f4: IDWriteFactory4 = windows::core::Interface::cast(&factory)?;
                let formats = DWRITE_GLYPH_IMAGE_FORMATS(cr.get("formats").and_then(|v| v.as_i64()).unwrap_or(7) as i32);
                match unsafe { f4.TranslateColorGlyphRun(windows::Win32::Graphics::Direct2D::Common::D2D_POINT_2F { x: bx, y: by }, &run, None, formats, measuring, None, palette) } {
                    Ok(en) => {
                        while unsafe { en.MoveNext()? }.as_bool() {
                            let r = unsafe { &*en.GetCurrentRun()? };
                            runs.push(out(&r.Base, Some((r.glyphImageFormat.0, r.measuringMode.0))));
                        }
                        None
                    }
                    Err(e) => Some(format!("0x{:08x}", e.code().0 as u32)),
                }
            } else {
                let f2: IDWriteFactory2 = windows::core::Interface::cast(&factory)?;
                match unsafe { f2.TranslateColorGlyphRun(bx, by, &run, None, measuring, None, palette) } {
                    Ok(en) => {
                        // The enumerator's RUN1 fields too, where it answers IDWriteColorGlyphRunEnumerator1.
                        let en1: Option<IDWriteColorGlyphRunEnumerator1> = windows::core::Interface::cast(&en).ok();
                        while unsafe { en.MoveNext()? }.as_bool() {
                            let extra = en1.as_ref().and_then(|e| unsafe { e.GetCurrentRun().ok() }).map(|r| unsafe { ((*r).glyphImageFormat.0, (*r).measuringMode.0) });
                            runs.push(out(unsafe { &*en.GetCurrentRun()? }, extra));
                        }
                        None
                    }
                    Err(e) => Some(format!("0x{:08x}", e.code().0 as u32)),
                }
            };
            let _ = std::mem::ManuallyDrop::into_inner(run.fontFace);
            println!("{}", serde_json::json!({"ids": ids, "hr": hr, "runs": runs}));
            continue;
        }
        // With `metrics`: GetDesignGlyphMetrics and GetGdiCompatibleGlyphMetrics of the text's glyphs (or `ids`) in the
        // family's regular face under the case's simulations (`sims`), every field, at `em` and `ppd` pixels per DIP under
        // `xf`, GDI natural with `natural`, sideways with `sideways`.
        if let (Some(m), Some(fam)) = (case["metrics"].as_object(), case["font"].as_str()) {
            let mut fco: Option<IDWriteFontCollection> = None;
            unsafe { factory.GetSystemFontCollection(&mut fco, false)? };
            let fc = fco.ok_or_else(|| anyhow::anyhow!("no system font collection"))?;
            let (mut idx, mut exists) = (0u32, windows::Win32::Foundation::BOOL(0));
            unsafe { fc.FindFamilyName(&windows::core::HSTRING::from(fam), &mut idx, &mut exists)? };
            if !exists.as_bool() {
                println!("null");
                continue;
            }
            let weight = DWRITE_FONT_WEIGHT(m.get("weight").and_then(|v| v.as_i64()).unwrap_or(400) as i32);
            let base = unsafe { fc.GetFontFamily(idx)?.GetFirstMatchingFont(weight, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL)?.CreateFontFace()? };
            let sims = m.get("sims").and_then(|v| v.as_u64()).unwrap_or(0) as i32;
            let face = if sims == 0 {
                base
            } else {
                let mut n = 0u32;
                unsafe { base.GetFiles(&mut n, None)? };
                let mut files: Vec<Option<IDWriteFontFile>> = vec![None; n as usize];
                unsafe { base.GetFiles(&mut n, Some(files.as_mut_ptr()))? };
                unsafe { factory.CreateFontFace(base.GetType(), &files, base.GetIndex(), DWRITE_FONT_SIMULATIONS(sims))? }
            };
            let ids: Vec<u16> = match m.get("ids").and_then(|v| v.as_array()) {
                Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(0) as u16).collect(),
                None => {
                    let cps: Vec<u32> = case["text"].as_str().unwrap_or("").chars().map(|c| c as u32).collect();
                    let mut ids = vec![0u16; cps.len()];
                    unsafe { face.GetGlyphIndices(cps.as_ptr(), cps.len() as u32, ids.as_mut_ptr())? };
                    ids
                }
            };
            let f = |k: &str, d: f64| m.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
            let xf = m.get("xf").and_then(|v| v.as_array()).map(|a| {
                let v: Vec<f32> = a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                DWRITE_MATRIX { m11: v[0], m12: v[1], m21: v[2], m22: v[3], dx: v[4], dy: v[5] }
            });
            let sideways = m.get("sideways").and_then(|v| v.as_bool()).unwrap_or(false);
            let natural = m.get("natural").and_then(|v| v.as_bool()).unwrap_or(false);
            let n = ids.len();
            let (mut dm, mut gm) = (vec![DWRITE_GLYPH_METRICS::default(); n], vec![DWRITE_GLYPH_METRICS::default(); n]);
            let hr = |r: windows::core::Result<()>| r.err().map(|e| format!("0x{:08x}", e.code().0 as u32));
            let h1 = hr(unsafe { face.GetDesignGlyphMetrics(ids.as_ptr(), n as u32, dm.as_mut_ptr(), sideways) });
            let h2 = hr(unsafe { face.GetGdiCompatibleGlyphMetrics(f("em", 12.0), f("ppd", 1.0), xf.as_ref().map(|x| x as *const _), natural, ids.as_ptr(), n as u32, gm.as_mut_ptr(), sideways) });
            let rows = |v: &[DWRITE_GLYPH_METRICS]| v.iter().map(|g| [g.leftSideBearing as i64, g.advanceWidth as i64, g.rightSideBearing as i64, g.topSideBearing as i64, g.advanceHeight as i64, g.bottomSideBearing as i64, g.verticalOriginY as i64]).collect::<Vec<_>>();
            // IDWriteFontFace1's advances alone, design and GDI-compatible, under the same arguments.
            let f1: IDWriteFontFace1 = windows::core::Interface::cast(&face)?;
            let (mut da, mut ga) = (vec![0i32; n], vec![0i32; n]);
            let h3 = hr(unsafe { f1.GetDesignGlyphAdvances(n as u32, ids.as_ptr(), da.as_mut_ptr(), sideways) });
            let h4 = hr(unsafe { f1.GetGdiCompatibleGlyphAdvances(f("em", 12.0), f("ppd", 1.0), xf.as_ref().map(|x| x as *const _), natural, sideways, n as u32, ids.as_ptr(), ga.as_mut_ptr()) });
            println!("{}", serde_json::json!({"ids": ids, "hr": [h1, h2, h3, h4], "design": rows(&dm), "gdi": rows(&gm), "design_adv": da, "gdi_adv": ga}));
            continue;
        }
        let mut locale: Vec<u16> = case["locale"].as_str().unwrap_or("en-us").encode_utf16().collect();
        locale.push(0);
        let numsub = match &case["numsub"] {
            serde_json::Value::Object(o) => {
                let mut nl: Vec<u16> = o.get("locale").and_then(|v| v.as_str()).unwrap_or("en-us").encode_utf16().collect();
                nl.push(0);
                let method = DWRITE_NUMBER_SUBSTITUTION_METHOD(o.get("method").and_then(|v| v.as_i64()).unwrap_or(0) as i32);
                let ignore = o.get("ignore_user_override").and_then(|v| v.as_bool()).unwrap_or(true);
                Some(unsafe { factory.CreateNumberSubstitution(method, windows::core::PCWSTR(nl.as_ptr()), ignore)? })
            }
            _ => None,
        };
        let len = text.len() as u32;
        let (case_text, locale_z, numsub_obj) = (text.clone(), locale.clone(), numsub.clone());
        let calls = std::rc::Rc::new(std::cell::RefCell::new(Calls::default()));
        let src: IDWriteTextAnalysisSource = Source { text, rtl: case["rtl"].as_bool().unwrap_or(false), locale, numsub }.into();
        let sink: IDWriteTextAnalysisSink = Sink { calls: calls.clone() }.into();
        let hr = |r: windows::core::Result<()>| r.err().map(|e| format!("0x{:08x}", e.code().0 as u32));
        let (h1, h2, h3) = unsafe {
            (hr(analyzer.AnalyzeScript(&src, 0, len, &sink)), hr(analyzer.AnalyzeBidi(&src, 0, len, &sink)), hr(analyzer.AnalyzeNumberSubstitution(&src, 0, len, &sink)))
        };
        let c = calls.borrow();
        // With a `font`: GetGlyphs over the whole text in that family's regular face under the case's substitution, and
        // each candidate digit block's ids in the face, so the block the digits took can be told.
        let mut glyphs = serde_json::Value::Null;
        if let Some(fam) = case["font"].as_str() {
            let mut fco: Option<IDWriteFontCollection> = None;
            unsafe { factory.GetSystemFontCollection(&mut fco, false)? };
            let fc = fco.ok_or_else(|| anyhow::anyhow!("no system font collection"))?;
            let (mut idx, mut exists) = (0u32, windows::Win32::Foundation::BOOL(0));
            unsafe { fc.FindFamilyName(&windows::core::HSTRING::from(fam), &mut idx, &mut exists)? };
            if exists.as_bool() {
                let face = unsafe { fc.GetFontFamily(idx)?.GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL)?.CreateFontFace()? };
                let first_digit = case_text.iter().position(|&u| (0x30..=0x39).contains(&u)).unwrap_or(0) as u32;
                let sc = c.script.iter().find(|r| r[0] <= first_digit && first_digit < r[0] + r[1]).map_or(0, |r| r[2]) as u16;
                let sa = DWRITE_SCRIPT_ANALYSIS { script: sc, shapes: DWRITE_SCRIPT_SHAPES_DEFAULT };
                let n = case_text.len();
                let max = (n * 3 + 16) as u32;
                let (mut cmap, mut tp) = (vec![0u16; n], vec![DWRITE_SHAPING_TEXT_PROPERTIES::default(); n]);
                let (mut gi, mut gp) = (vec![0u16; max as usize], vec![DWRITE_SHAPING_GLYPH_PROPERTIES::default(); max as usize]);
                let mut actual = 0u32;
                let ns_for_glyphs = numsub_obj.as_ref();
                let r = unsafe { analyzer.GetGlyphs(windows::core::PCWSTR(case_text.as_ptr()), n as u32, &face, false, case["rtl"].as_bool().unwrap_or(false), &sa,
                    windows::core::PCWSTR(locale_z.as_ptr()), ns_for_glyphs, None, None, 0, max, cmap.as_mut_ptr(), tp.as_mut_ptr(), gi.as_mut_ptr(), gp.as_mut_ptr(), &mut actual) };
                let blocks: Vec<serde_json::Value> = [0x30u32, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6, 0xE50, 0xED0,
                    0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0,
                    0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x1E950, 0x104A0, 0x11066]
                    .iter()
                    .filter_map(|&b| {
                        let cps: Vec<u32> = (b..b + 10).collect();
                        let mut ids = vec![0u16; 10];
                        unsafe { face.GetGlyphIndices(cps.as_ptr(), 10, ids.as_mut_ptr()).ok()? };
                        ids.iter().any(|&g| g != 0).then(|| serde_json::json!([b, ids]))
                    })
                    .collect();
                // With an `em`: GetGlyphPlacements and GetGdiCompatibleGlyphPlacements (1 pixel per DIP, GDI classic) of
                // GetGlyphs' glyphs, or of the case's `place_ids` in their stead (the same count, the shaping properties
                // GetGlyphs gave), plus each glyph's design advance.
                let mut place = serde_json::Value::Null;
                if let (Some(em), true) = (case["em"].as_f64(), r.is_ok()) {
                    let pids: Vec<u16> = match case["place_ids"].as_array() {
                        Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(0) as u16).collect(),
                        None => gi[..actual as usize].to_vec(),
                    };
                    let m = pids.len().min(actual as usize);
                    let rtl = case["rtl"].as_bool().unwrap_or(false);
                    let (mut adv, mut off) = (vec![0f32; m], vec![DWRITE_GLYPH_OFFSET::default(); m]);
                    let (mut gadv, mut goff) = (vec![0f32; m], vec![DWRITE_GLYPH_OFFSET::default(); m]);
                    let pr = unsafe { analyzer.GetGlyphPlacements(windows::core::PCWSTR(case_text.as_ptr()), cmap.as_ptr(), tp.as_mut_ptr(), n as u32, pids.as_ptr(), gp.as_ptr(), m as u32, &face, em as f32, false, rtl, &sa,
                        windows::core::PCWSTR(locale_z.as_ptr()), None, None, 0, adv.as_mut_ptr(), off.as_mut_ptr()) };
                    let gr = unsafe { analyzer.GetGdiCompatibleGlyphPlacements(windows::core::PCWSTR(case_text.as_ptr()), cmap.as_ptr(), tp.as_ptr(), n as u32, pids.as_ptr(), gp.as_ptr(), m as u32, &face, em as f32, 1.0, None, false, false, rtl, &sa,
                        windows::core::PCWSTR(locale_z.as_ptr()), None, None, 0, gadv.as_mut_ptr(), goff.as_mut_ptr()) };
                    let mut dm = vec![DWRITE_GLYPH_METRICS::default(); m];
                    let _ = unsafe { face.GetDesignGlyphMetrics(pids.as_ptr(), m as u32, dm.as_mut_ptr(), false) };
                    let offs = |o: &[DWRITE_GLYPH_OFFSET]| o.iter().map(|o| [o.advanceOffset, o.ascenderOffset]).collect::<Vec<_>>();
                    place = serde_json::json!({"hr": [pr.err().map(|e| format!("0x{:08x}", e.code().0 as u32)), gr.err().map(|e| format!("0x{:08x}", e.code().0 as u32))],
                        "ids": pids, "adv": adv, "off": offs(&off), "gdi_adv": gadv, "gdi_off": offs(&goff), "design": dm.iter().map(|d| d.advanceWidth).collect::<Vec<_>>()});
                }
                glyphs = serde_json::json!({"hr": r.err().map(|e| format!("0x{:08x}", e.code().0 as u32)), "script": sc, "ids": &gi[..actual as usize], "blocks": blocks, "place": place});
            }
        }
        println!("{}", serde_json::json!({"script": c.script, "bidi": c.bidi, "numsub": c.numsub, "hr": [h1, h2, h3], "glyphs": glyphs}));
    }
    Ok(())
}
