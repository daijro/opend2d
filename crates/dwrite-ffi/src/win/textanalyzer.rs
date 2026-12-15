//! `IDWriteTextAnalyzer` over the `d2d::text::shaping` OpenType shaper (rustybuzz). `GetGlyphs`
//! shapes a run to glyph ids + a cluster map; `GetGlyphPlacements` measures it (advances/offsets in
//! DIPs). The shaper is the same one `d2d::text::layout` is verified against per run, so an app that
//! drives the analyzer directly gets the same glyph ids/advances native produces.
//!
//! `AnalyzeLineBreakpoints` is DirectWrite's breaker, the one `d2d::text::layout` wraps by, and `AnalyzeScript` its script
//! itemization ([`d2d::text::script`]), `AnalyzeBidi` its bidi runs ([`d2d::text::bidi`]) and `AnalyzeNumberSubstitution`
//! the digit runs a substitution substitutes ([`d2d::text::numsub`]).

use super::{E_INVALIDARG, ITextInterop};
use core::slice;
use d2d::text::shaping::{self, Font};
use windows::Win32::Graphics::DirectWrite::*;
use windows_core::{BOOL, HRESULT, Interface, PCWSTR, Ref, Result as WResult, implement};

/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)` — `GetGlyphs` returns it when the glyph buffer is
/// too small so the caller can retry with a bigger one.
const E_NOT_SUFFICIENT: HRESULT = HRESULT(0x8007_007Au32 as i32);

#[implement(IDWriteTextAnalyzer)]
pub(crate) struct AnalyzerObj;

pub(crate) fn analyzer() -> IDWriteTextAnalyzer {
    AnalyzerObj.into()
}

/// The shaping language of a call's locale name.
fn language(locale: &PCWSTR) -> Option<shaping::Language> {
    if locale.is_null() { None } else { shaping::language(&String::from_utf16_lossy(unsafe { locale.as_wide() })) }
}

/// The shaping font behind a face (our faces carry their bytes via [`ITextInterop`]).
fn font_of(face: Ref<IDWriteFontFace>) -> Option<Font> {
    let it: ITextInterop = face.as_ref()?.cast().ok()?;
    let (mut data, mut len, mut index) = (core::ptr::null(), 0usize, 0u32);
    if unsafe { it.FontBlob(&mut data, &mut len, &mut index) }.is_err() || data.is_null() {
        return None;
    }
    Font::from_bytes(unsafe { slice::from_raw_parts(data, len) }.to_vec(), index)
}

/// Byte-offset (into the UTF-8 shaping string) → UTF-16 unit index, length `s.len()+1`.
fn byte_to_u16(s: &str) -> Vec<u16> {
    let mut map = vec![0u16; s.len() + 1];
    let mut u = 0u16;
    for (b, ch) in s.char_indices() {
        for m in map.iter_mut().take(b + ch.len_utf8()).skip(b) {
            *m = u;
        }
        u += ch.len_utf16() as u16;
    }
    if let Some(last) = map.last_mut() {
        *last = u;
    }
    map
}

/// The text the source reports at `p` (empty past its end).
fn text_at(src: &IDWriteTextAnalysisSource, p: u32) -> WResult<&[u16]> {
    let (mut tp, mut tn) = (core::ptr::null_mut::<u16>(), 0u32);
    unsafe { src.GetTextAtPosition(p, &mut tp, &mut tn)? };
    Ok(if tp.is_null() { &[] } else { unsafe { slice::from_raw_parts(tp, tn as usize) } })
}

/// The UTF-16 units of `[pos, pos + len)`, read in the chunks the source hands out, short where its text ends.
fn range_units(src: &IDWriteTextAnalysisSource, pos: u32, len: u32) -> WResult<Vec<u16>> {
    let mut units: Vec<u16> = Vec::with_capacity(len as usize);
    while units.len() < len as usize {
        let chunk = text_at(src, pos + units.len() as u32)?;
        if chunk.is_empty() {
            break;
        }
        units.extend_from_slice(&chunk[..chunk.len().min(len as usize - units.len())]);
    }
    Ok(units)
}

impl IDWriteTextAnalyzer_Impl for AnalyzerObj_Impl {
    fn AnalyzeScript(&self, source: Ref<IDWriteTextAnalysisSource>, pos: u32, len: u32, sink: Ref<IDWriteTextAnalysisSink>) -> WResult<()> {
        // DirectWrite's script runs ([`d2d::text::script::script_runs`]), each with its script id, a no-visual one marked.
        let (Some(src), Some(sink)) = (source.as_ref(), sink.as_ref()) else { return Ok(()) };
        if len == 0 {
            return Ok(());
        }
        pos.checked_add(len).ok_or(E_INVALIDARG)?;
        let units = range_units(src, pos, len)?;
        for r in d2d::text::script::script_runs(&units) {
            let sa = DWRITE_SCRIPT_ANALYSIS { script: r.script, shapes: if r.no_visual { DWRITE_SCRIPT_SHAPES_NO_VISUAL } else { DWRITE_SCRIPT_SHAPES_DEFAULT } };
            unsafe { sink.SetScriptAnalysis(pos + r.pos, r.len, &sa)? };
        }
        Ok(())
    }
    fn AnalyzeBidi(&self, source: Ref<IDWriteTextAnalysisSource>, pos: u32, len: u32, sink: Ref<IDWriteTextAnalysisSink>) -> WResult<()> {
        // DirectWrite's bidi runs ([`d2d::text::bidi::bidi_runs`]) in the source's paragraph direction.
        let (Some(src), Some(sink)) = (source.as_ref(), sink.as_ref()) else { return Ok(()) };
        if len == 0 {
            return Ok(());
        }
        pos.checked_add(len).ok_or(E_INVALIDARG)?;
        let units = range_units(src, pos, len)?;
        let rtl = unsafe { src.GetParagraphReadingDirection() } == DWRITE_READING_DIRECTION_RIGHT_TO_LEFT;
        for r in d2d::text::bidi::bidi_runs(&units, rtl) {
            unsafe { sink.SetBidiLevel(pos + r.pos, r.len, r.explicit, r.resolved)? };
        }
        Ok(())
    }
    fn AnalyzeNumberSubstitution(&self, source: Ref<IDWriteTextAnalysisSource>, pos: u32, len: u32, sink: Ref<IDWriteTextAnalysisSink>) -> WResult<()> {
        // Each digit run the substitution the source names there substitutes ([`d2d::text::numsub`]), with that object; a run
        // with no substitution, or one that substitutes nothing, produces no sink call (VM `AnalyzeNumberSubstitution`).
        let (Some(src), Some(sink)) = (source.as_ref(), sink.as_ref()) else { return Ok(()) };
        if len == 0 {
            return Ok(());
        }
        let end = pos.checked_add(len).ok_or(E_INVALIDARG)?;
        let units = range_units(src, pos, len)?;
        let mut p = pos;
        while p < end {
            let (mut sublen, mut ns) = (0u32, None);
            unsafe { src.GetNumberSubstitution(p, &mut sublen, &mut ns)? };
            let stop = p.saturating_add(sublen.max(1)).min(end);
            if let Some(obj) = ns.as_ref().and_then(|n| n.cast_object_ref::<super::misc::NumberSubstitutionObj>().ok()) {
                for (rp, rl) in d2d::text::numsub::substitution_runs(&units, obj.method, &obj.locale) {
                    if (p..stop).contains(&(pos + rp)) {
                        unsafe { sink.SetNumberSubstitution(pos + rp, rl, ns.as_ref())? };
                    }
                }
            }
            p = stop;
        }
        Ok(())
    }
    fn AnalyzeLineBreakpoints(&self, source: Ref<IDWriteTextAnalysisSource>, pos: u32, len: u32, sink: Ref<IDWriteTextAnalysisSink>) -> WResult<()> {
        // DirectWrite's breaker over the range (`d2d::text::layout::line_breakpoints`), told the unit the source has before
        // the range and, for the one after, the last unit of the text the source reports at the range's end, which is
        // the one native reads. A range past the u32 limit fails as native's does; an empty one reports nothing.
        let (Some(src), Some(sink)) = (source.as_ref(), sink.as_ref()) else { return Ok(()) };
        if len == 0 {
            return Ok(());
        }
        let end = pos.checked_add(len).ok_or(E_INVALIDARG)?;
        let units = range_units(src, pos, len)?;
        let before = if pos > 0 {
            let (mut tp, mut tn) = (core::ptr::null_mut::<u16>(), 0u32);
            unsafe { src.GetTextBeforePosition(pos, &mut tp, &mut tn)? };
            (!tp.is_null() && tn > 0).then(|| unsafe { *tp.add(tn as usize - 1) })
        } else {
            None
        };
        let after = text_at(src, end)?.last().copied();
        let bp: Vec<DWRITE_LINE_BREAKPOINT> = d2d::text::layout::line_breakpoints(&units, before, after)
            .into_iter()
            .map(|b| {
                let mut x = DWRITE_LINE_BREAKPOINT::default();
                x._bitfield = b;
                x
            })
            .collect();
        unsafe { sink.SetLineBreakpoints(pos, &bp)? };
        Ok(())
    }
    fn GetGlyphs(&self, text: &PCWSTR, textlength: u32, fontface: Ref<IDWriteFontFace>, _issideways: BOOL, isrtl: BOOL, _script: *const DWRITE_SCRIPT_ANALYSIS, locale: &PCWSTR, numsub: Ref<IDWriteNumberSubstitution>, _features: *const *const DWRITE_TYPOGRAPHIC_FEATURES, _featurerangelengths: *const u32, _featureranges: u32, maxglyphcount: u32, clustermap: *mut u16, _textprops: *mut DWRITE_SHAPING_TEXT_PROPERTIES, glyphindices: *mut u16, _glyphprops: *mut DWRITE_SHAPING_GLYPH_PROPERTIES, actualglyphcount: *mut u32) -> WResult<()> {
        let font = font_of(fontface).ok_or(E_INVALIDARG)?;
        let text16 = unsafe { slice::from_raw_parts(text.0, textlength as usize) };
        // A number substitution swaps the digits, separators and percent sign before shaping ([`d2d::text::numsub`]), and
        // the font's forms for the locale apply (VM `GetGlyphs`: ur-PK Extended Arabic-Indic digits take the Urdu four,
        // six and seven, under an en-US locale the plain ones).
        let mut units = text16.to_vec();
        let subst = numsub.as_ref().and_then(|n| n.cast_object_ref::<super::misc::NumberSubstitutionObj>().ok());
        if let Some(obj) = subst {
            d2d::text::numsub::substitute(&mut units, obj.method, &obj.locale);
        }
        let lang = language(locale);
        let s = String::from_utf16_lossy(&units);
        let rtl = isrtl.as_bool();
        let digit = units.iter().zip(text16).find(|&(&u, &t)| (0x30..=0x39).contains(&t) && u >= 0x80).and_then(|(&u, _)| char::from_u32(u as u32));
        let glyphs = shaping::shape(&font, &s, rtl, digit.and_then(|d| shaping::substituted_script(&s, d)), lang);
        unsafe { *actualglyphcount = glyphs.len() as u32 };
        if glyphs.len() > maxglyphcount as usize {
            return Err(E_NOT_SUFFICIENT.into());
        }
        let ids = unsafe { slice::from_raw_parts_mut(glyphindices, glyphs.len()) };
        for (d, g) in ids.iter_mut().zip(&glyphs) {
            *d = g.id;
        }
        // Cluster map (one entry per UTF-16 unit → first glyph of that cluster). Clusters are UTF-8
        // byte offsets from the shaper; map them to UTF-16 units. LTR fill; RTL mirrors the order.
        let b2u = byte_to_u16(&s);
        let cmap = unsafe { slice::from_raw_parts_mut(clustermap, textlength as usize) };
        cmap.fill(0);
        for (gi, g) in glyphs.iter().enumerate() {
            let u = *b2u.get(g.cluster as usize).unwrap_or(&0) as usize;
            let gi = if rtl { glyphs.len() - 1 - gi } else { gi } as u16;
            for c in cmap.iter_mut().skip(u) {
                *c = gi;
            }
        }
        Ok(())
    }
    fn GetGlyphPlacements(&self, text: &PCWSTR, _clustermap: *const u16, _textprops: *mut DWRITE_SHAPING_TEXT_PROPERTIES, textlength: u32, glyphindices: *const u16, _glyphprops: *const DWRITE_SHAPING_GLYPH_PROPERTIES, glyphcount: u32, fontface: Ref<IDWriteFontFace>, emsize: f32, _issideways: BOOL, isrtl: BOOL, _script: *const DWRITE_SCRIPT_ANALYSIS, locale: &PCWSTR, _features: *const *const DWRITE_TYPOGRAPHIC_FEATURES, _featurerangelengths: *const u32, _featureranges: u32, glyphadvances: *mut f32, glyphoffsets: *mut DWRITE_GLYPH_OFFSET) -> WResult<()> {
        place(fontface, text, textlength, glyphindices, glyphcount, emsize, isrtl, locale, glyphadvances, glyphoffsets, None)
    }
    fn GetGdiCompatibleGlyphPlacements(&self, text: &PCWSTR, _clustermap: *const u16, _textprops: *const DWRITE_SHAPING_TEXT_PROPERTIES, textlength: u32, glyphindices: *const u16, _glyphprops: *const DWRITE_SHAPING_GLYPH_PROPERTIES, glyphcount: u32, fontface: Ref<IDWriteFontFace>, emsize: f32, pixelsperdip: f32, _transform: *const DWRITE_MATRIX, usegdinatural: BOOL, _issideways: BOOL, isrtl: BOOL, _script: *const DWRITE_SCRIPT_ANALYSIS, locale: &PCWSTR, _features: *const *const DWRITE_TYPOGRAPHIC_FEATURES, _featurerangelengths: *const u32, _featureranges: u32, glyphadvances: *mut f32, glyphoffsets: *mut DWRITE_GLYPH_OFFSET) -> WResult<()> {
        // classic = !useGdiNatural (GDI_CLASSIC rounds the kern to whole pixels; GDI_NATURAL doesn't).
        place(fontface, text, textlength, glyphindices, glyphcount, emsize, isrtl, locale, glyphadvances, glyphoffsets, Some((pixelsperdip, !usegdinatural.as_bool())))
    }
}

/// Shared placement: place the caller's glyphs for the run ([`shaping::position`]; the run's own shaping when no glyphs
/// are handed) and emit advances/offsets in DIPs. `gdi = Some((ppd, classic))`
/// gives the GDI-compatible advance — the TrueType-hinted whole-pixel glyph advance at the device ppem
/// plus the shaper's kern (`d2d::text::gdi::GdiMeasure`, the same path layout's GDI modes use), not a
/// naive round of the design advance.
#[allow(clippy::too_many_arguments)]
fn place(fontface: Ref<IDWriteFontFace>, text: &PCWSTR, textlength: u32, glyphindices: *const u16, glyphcount: u32, emsize: f32, isrtl: BOOL, locale: &PCWSTR, advances: *mut f32, offsets: *mut DWRITE_GLYPH_OFFSET, gdi: Option<(f32, bool)>) -> WResult<()> {
    let font = font_of(fontface).ok_or(E_INVALIDARG)?;
    let text16 = unsafe { slice::from_raw_parts(text.0, textlength as usize) };
    let s = String::from_utf16_lossy(text16);
    let lang = language(locale);
    let glyphs = if glyphindices.is_null() {
        shaping::shape(&font, &s, isrtl.as_bool(), None, lang)
    } else {
        shaping::position(&font, &s, unsafe { slice::from_raw_parts(glyphindices, glyphcount as usize) }, isrtl.as_bool(), lang)
    };
    let n = (glyphcount as usize).min(glyphs.len());
    let upm = font.upm as f32;
    // GDI-compatible advances come from the hinted-advance engine (falls back to a design-advance round
    // only when the font lacks the TrueType scaler tables).
    let gm = gdi.and_then(|(ppd, classic)| d2d::text::gdi::GdiMeasure::new(&font, emsize, ppd, classic, None).map(|m| (m, ppd)));
    let adv = unsafe { slice::from_raw_parts_mut(advances, glyphcount as usize) };
    let off = unsafe { slice::from_raw_parts_mut(offsets, glyphcount as usize) };
    for i in 0..n {
        let a = glyphs[i].advance as f32 * emsize / upm;
        adv[i] = match (&gm, gdi) {
            // GetGlyphPlacements has no simulation context here, so no synthetic-bold advance (unchanged).
            (Some((m, _)), _) => m.advance(glyphs[i].id, glyphs[i].advance, emsize / upm, false),
            (None, Some((ppd, _))) => (a * ppd).round() / ppd,
            (None, None) => a,
        };
        // The advance offset runs with the run's direction, the shaper's x offset to the right (VM: Segoe UI's kasra
        // under right-to-left 'بِسْمِ' at -0.4 DIP).
        off[i] = DWRITE_GLYPH_OFFSET {
            advanceOffset: if isrtl.as_bool() { -glyphs[i].dx } else { glyphs[i].dx } as f32 * emsize / upm,
            ascenderOffset: glyphs[i].dy as f32 * emsize / upm,
        };
    }
    // GDI-compatible placement is in whole device pixels, a mark's anchors each rounded there before they are subtracted
    // (VM GetGdiCompatibleGlyphPlacements: Segoe UI's kasra under 'بِسْمِ' at em 20, its anchors -446 and -143 units down,
    // offset 3 px down where the design offset is 2.96; its sukun 5 px where the design offset is 5.58).
    // A mark onto a mark carries that mark's whole-pixel offset (VM: Leelawadee UI's Thai tone mark over sara ii, 4 px up
    // and none across, where the design offset is 0.45 across). The anchors scale to the whole ppem the scaler measures at
    // (VM: Segoe UI's shadda with fatha at em 17.5, 3 px up at ppem 18 where 17.5 gives 2).
    if let Some((ppd, _)) = gdi {
        let scale = d2d::text::gdi::round_half_up(emsize * ppd) as f64 / upm as f64;
        let px = |v: i32| (v as f64 * scale).round() as f32;
        // Each glyph's offset in device pixels, right and up.
        let mut dev: Vec<(f32, f32)> = glyphs[..n].iter().map(|g| (g.dx as f32 * emsize * ppd / upm, g.dy as f32 * emsize * ppd / upm)).collect();
        for (i, a) in shaping::mark_anchors(&font, &glyphs[..n]).into_iter().enumerate() {
            let Some(a) = a else { continue };
            let between: f32 = if a.advances { adv[a.base..i].iter().map(|v| v * ppd).sum() } else { 0.0 };
            let (cx, cy) = if a.onto_mark { dev[a.base] } else { (0.0, 0.0) };
            dev[i] = (cx + px(a.anchors[0]) - px(a.anchors[2]) - between, cy + px(a.anchors[1]) - px(a.anchors[3]));
            off[i] = DWRITE_GLYPH_OFFSET { advanceOffset: if isrtl.as_bool() { -dev[i].0 } else { dev[i].0 } / ppd, ascenderOffset: dev[i].1 / ppd };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[implement(IDWriteTextAnalysisSource)]
    struct Source(Vec<u16>);
    impl IDWriteTextAnalysisSource_Impl for Source_Impl {
        fn GetTextAtPosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            let rest = self.0.get(pos as usize..).filter(|r| !r.is_empty());
            unsafe {
                *s = rest.map_or(core::ptr::null_mut(), |r| r.as_ptr() as *mut u16);
                *len = rest.map_or(0, |r| r.len() as u32);
            }
            Ok(())
        }
        fn GetTextBeforePosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            unsafe {
                *s = if pos > 0 { self.0.as_ptr() as *mut u16 } else { core::ptr::null_mut() };
                *len = pos;
            }
            Ok(())
        }
        fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
            DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
        }
        fn GetLocaleName(&self, _pos: u32, len: *mut u32, name: *mut *mut u16) -> WResult<()> {
            unsafe {
                *len = 0;
                *name = core::ptr::null_mut();
            }
            Ok(())
        }
        fn GetNumberSubstitution(&self, _pos: u32, len: *mut u32, ns: windows_core::OutRef<'_, IDWriteNumberSubstitution>) -> WResult<()> {
            unsafe { *len = 0 };
            let _ = ns.write(None);
            Ok(())
        }
    }

    #[implement(IDWriteTextAnalysisSink)]
    struct Sink(RefCell<Vec<u8>>);
    impl IDWriteTextAnalysisSink_Impl for Sink_Impl {
        fn SetScriptAnalysis(&self, _pos: u32, _len: u32, _sa: *const DWRITE_SCRIPT_ANALYSIS) -> WResult<()> {
            Ok(())
        }
        fn SetLineBreakpoints(&self, _pos: u32, len: u32, bp: *const DWRITE_LINE_BREAKPOINT) -> WResult<()> {
            self.0.borrow_mut().extend(unsafe { slice::from_raw_parts(bp, len as usize) }.iter().map(|b| b._bitfield));
            Ok(())
        }
        fn SetBidiLevel(&self, _pos: u32, _len: u32, _explicit: u8, _resolved: u8) -> WResult<()> {
            Ok(())
        }
        fn SetNumberSubstitution(&self, _pos: u32, _len: u32, _ns: Ref<IDWriteNumberSubstitution>) -> WResult<()> {
            Ok(())
        }
    }

    #[implement(IDWriteTextAnalysisSink)]
    struct ScriptSink(RefCell<Vec<[u32; 4]>>);
    impl IDWriteTextAnalysisSink_Impl for ScriptSink_Impl {
        fn SetScriptAnalysis(&self, pos: u32, len: u32, sa: *const DWRITE_SCRIPT_ANALYSIS) -> WResult<()> {
            let sa = unsafe { *sa };
            self.0.borrow_mut().push([pos, len, sa.script as u32, sa.shapes.0 as u32]);
            Ok(())
        }
        fn SetLineBreakpoints(&self, _pos: u32, _len: u32, _bp: *const DWRITE_LINE_BREAKPOINT) -> WResult<()> {
            Ok(())
        }
        fn SetBidiLevel(&self, _pos: u32, _len: u32, _explicit: u8, _resolved: u8) -> WResult<()> {
            Ok(())
        }
        fn SetNumberSubstitution(&self, _pos: u32, _len: u32, _ns: Ref<IDWriteNumberSubstitution>) -> WResult<()> {
            Ok(())
        }
    }

    #[implement(IDWriteTextAnalysisSource)]
    struct DirSource(Vec<u16>, bool);
    impl IDWriteTextAnalysisSource_Impl for DirSource_Impl {
        fn GetTextAtPosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            let rest = self.0.get(pos as usize..).filter(|r| !r.is_empty());
            unsafe {
                *s = rest.map_or(core::ptr::null_mut(), |r| r.as_ptr() as *mut u16);
                *len = rest.map_or(0, |r| r.len() as u32);
            }
            Ok(())
        }
        fn GetTextBeforePosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            unsafe {
                *s = if pos > 0 { self.0.as_ptr() as *mut u16 } else { core::ptr::null_mut() };
                *len = pos;
            }
            Ok(())
        }
        fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
            if self.1 { DWRITE_READING_DIRECTION_RIGHT_TO_LEFT } else { DWRITE_READING_DIRECTION_LEFT_TO_RIGHT }
        }
        fn GetLocaleName(&self, _pos: u32, len: *mut u32, name: *mut *mut u16) -> WResult<()> {
            unsafe {
                *len = 0;
                *name = core::ptr::null_mut();
            }
            Ok(())
        }
        fn GetNumberSubstitution(&self, _pos: u32, len: *mut u32, ns: windows_core::OutRef<'_, IDWriteNumberSubstitution>) -> WResult<()> {
            unsafe { *len = 0 };
            let _ = ns.write(None);
            Ok(())
        }
    }

    #[implement(IDWriteTextAnalysisSink)]
    struct BidiSink(RefCell<Vec<[u32; 4]>>);
    impl IDWriteTextAnalysisSink_Impl for BidiSink_Impl {
        fn SetScriptAnalysis(&self, _pos: u32, _len: u32, _sa: *const DWRITE_SCRIPT_ANALYSIS) -> WResult<()> {
            Ok(())
        }
        fn SetLineBreakpoints(&self, _pos: u32, _len: u32, _bp: *const DWRITE_LINE_BREAKPOINT) -> WResult<()> {
            Ok(())
        }
        fn SetBidiLevel(&self, pos: u32, len: u32, explicit: u8, resolved: u8) -> WResult<()> {
            self.0.borrow_mut().push([pos, len, explicit as u32, resolved as u32]);
            Ok(())
        }
        fn SetNumberSubstitution(&self, _pos: u32, _len: u32, _ns: Ref<IDWriteNumberSubstitution>) -> WResult<()> {
            Ok(())
        }
    }

    /// VM `AnalyzeBidi` over the same texts in left-to-right and right-to-left paragraphs: embeddings, overrides, isolates,
    /// marks, digits and brackets among left-to-right and right-to-left scripts.
    #[test]
    fn bidi_analysis_matches_native() {
        let mut bad = Vec::new();
        for line in include_str!("../../testdata/analysis_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let units: Vec<u16> = case["units"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u16).collect();
            let rtl = case["rtl"].as_bool().unwrap();
            let want: Vec<[u32; 4]> = serde_json::from_value(case["bidi"].clone()).unwrap();
            let src: IDWriteTextAnalysisSource = DirSource(units.clone(), rtl).into();
            let sink: IDWriteTextAnalysisSink = BidiSink(RefCell::new(Vec::new())).into();
            unsafe { analyzer().AnalyzeBidi(&src, 0, units.len() as u32, &sink) }.unwrap();
            let got = sink.cast_object_ref::<BidiSink>().unwrap().0.borrow().clone();
            if got != want {
                bad.push(format!("{:?} rtl={rtl}: got {got:?} want {want:?}", String::from_utf16_lossy(&units)));
            }
        }
        assert!(bad.is_empty(), "{} of the cases differ:\n{}", bad.len(), bad.join("\n"));
    }

    #[implement(IDWriteTextAnalysisSource)]
    struct SubSource(Vec<u16>, IDWriteNumberSubstitution);
    impl IDWriteTextAnalysisSource_Impl for SubSource_Impl {
        fn GetTextAtPosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            let rest = self.0.get(pos as usize..).filter(|r| !r.is_empty());
            unsafe {
                *s = rest.map_or(core::ptr::null_mut(), |r| r.as_ptr() as *mut u16);
                *len = rest.map_or(0, |r| r.len() as u32);
            }
            Ok(())
        }
        fn GetTextBeforePosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> WResult<()> {
            unsafe {
                *s = if pos > 0 { self.0.as_ptr() as *mut u16 } else { core::ptr::null_mut() };
                *len = pos;
            }
            Ok(())
        }
        fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
            DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
        }
        fn GetLocaleName(&self, _pos: u32, len: *mut u32, name: *mut *mut u16) -> WResult<()> {
            unsafe {
                *len = 0;
                *name = core::ptr::null_mut();
            }
            Ok(())
        }
        fn GetNumberSubstitution(&self, pos: u32, len: *mut u32, ns: windows_core::OutRef<'_, IDWriteNumberSubstitution>) -> WResult<()> {
            unsafe { *len = (self.0.len() as u32).saturating_sub(pos) };
            let _ = ns.write(Some(self.1.clone()));
            Ok(())
        }
    }

    #[implement(IDWriteTextAnalysisSink)]
    struct SubSink(RefCell<Vec<[u32; 3]>>);
    impl IDWriteTextAnalysisSink_Impl for SubSink_Impl {
        fn SetScriptAnalysis(&self, _pos: u32, _len: u32, _sa: *const DWRITE_SCRIPT_ANALYSIS) -> WResult<()> {
            Ok(())
        }
        fn SetLineBreakpoints(&self, _pos: u32, _len: u32, _bp: *const DWRITE_LINE_BREAKPOINT) -> WResult<()> {
            Ok(())
        }
        fn SetBidiLevel(&self, _pos: u32, _len: u32, _explicit: u8, _resolved: u8) -> WResult<()> {
            Ok(())
        }
        fn SetNumberSubstitution(&self, pos: u32, len: u32, ns: Ref<IDWriteNumberSubstitution>) -> WResult<()> {
            self.0.borrow_mut().push([pos, len, ns.as_ref().is_some() as u32]);
            Ok(())
        }
    }

    /// VM `AnalyzeNumberSubstitution` over 596 texts under each method for 21 locales, digit runs across separators and
    /// signs, and contextual digits after Arabic, Latin and Hebrew letters, punctuation and paragraph breaks.
    #[test]
    fn number_substitution_matches_native() {
        let mut bad = Vec::new();
        for line in include_str!("../../testdata/numsub_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let units: Vec<u16> = case["units"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u16).collect();
            let (method, locale) = (case["method"].as_u64().unwrap() as u32, case["locale"].as_str().unwrap().to_string());
            let want: Vec<[u32; 3]> = serde_json::from_value(case["numsub"].clone()).unwrap();
            let src: IDWriteTextAnalysisSource = SubSource(units.clone(), super::super::misc::number_substitution(method, locale.clone())).into();
            let sink: IDWriteTextAnalysisSink = SubSink(RefCell::new(Vec::new())).into();
            unsafe { analyzer().AnalyzeNumberSubstitution(&src, 0, units.len() as u32, &sink) }.unwrap();
            let got = sink.cast_object_ref::<SubSink>().unwrap().0.borrow().clone();
            if got != want {
                bad.push(format!("{method} {locale} {:?}: got {got:?} want {want:?}", String::from_utf16_lossy(&units)));
            }
        }
        assert!(bad.is_empty(), "{} of the cases differ:\n{}", bad.len(), bad.join("\n"));
    }

    /// VM `GetGlyphs` under a number substitution over 559 texts (`testdata/getglyphs_numsub_native.jsonl`, captured with
    /// the harness's analysis-dump): digits, separators and percent signs under each method for 46 locales, one for each
    /// distinct substitution, and 35 locales' digits after Latin and Arabic text in a font with their script, each case
    /// whose font `D2D_FONTS` holds.
    #[test]
    fn glyphs_under_number_substitution_match_native() {
        let Some(_) = std::env::var_os("D2D_FONTS") else { return };
        let factory: IDWriteFactory = unsafe {
            let mut raw = core::ptr::null_mut();
            super::super::DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, &IDWriteFactory::IID, &mut raw).ok().unwrap();
            IDWriteFactory::from_raw(raw)
        };
        let mut coll = None;
        unsafe { factory.GetSystemFontCollection(&mut coll, false) }.unwrap();
        let coll = coll.unwrap();
        let (mut bad, mut ran) = (Vec::new(), 0);
        for line in include_str!("../../testdata/getglyphs_numsub_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let z = |k: &str| case[k].as_str().unwrap().encode_utf16().chain([0]).collect::<Vec<u16>>();
            let (fam, (mut idx, mut exists)) = (z("font"), (0u32, BOOL(0)));
            unsafe { coll.FindFamilyName(PCWSTR(fam.as_ptr()), &mut idx, &mut exists) }.unwrap();
            if !exists.as_bool() {
                continue;
            }
            let face = unsafe { coll.GetFontFamily(idx).unwrap().GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL).unwrap().CreateFontFace() }.unwrap();
            let ns = unsafe { factory.CreateNumberSubstitution(DWRITE_NUMBER_SUBSTITUTION_METHOD(case["method"].as_i64().unwrap() as i32), PCWSTR(z("nslocale").as_ptr()), true) }.unwrap();
            let (text, locale) = (z("text"), z("locale"));
            let n = text.len() - 1;
            let (mut cmap, mut tp, mut ids, mut gp, mut actual) = (vec![0u16; n], vec![DWRITE_SHAPING_TEXT_PROPERTIES::default(); n], vec![0u16; 3 * n + 16], vec![DWRITE_SHAPING_GLYPH_PROPERTIES::default(); 3 * n + 16], 0u32);
            let sa = DWRITE_SCRIPT_ANALYSIS::default();
            unsafe {
                analyzer().GetGlyphs(PCWSTR(text.as_ptr()), n as u32, &face, false, case["rtl"].as_bool().unwrap(), &sa, PCWSTR(locale.as_ptr()), &ns, None, None, 0, ids.len() as u32,
                    cmap.as_mut_ptr(), tp.as_mut_ptr(), ids.as_mut_ptr(), gp.as_mut_ptr(), &mut actual)
            }
            .unwrap();
            let want: Vec<u16> = serde_json::from_value(case["ids"].clone()).unwrap();
            ran += 1;
            if ids[..actual as usize] != want[..] {
                bad.push(format!("{} {} {} {:?}: got {:?} want {want:?}", case["method"], case["nslocale"], case["font"], case["text"], &ids[..actual as usize]));
            }
        }
        assert!(ran > 0 && bad.is_empty(), "{} of {ran} cases differ:\n{}", bad.len(), bad.join("\n"));
    }

    /// VM `GetGlyphPlacements` and `GetGdiCompatibleGlyphPlacements` (1 pixel per DIP, classic) over 21 runs
    /// (`testdata/placements_native.jsonl`): the glyphs GetGlyphs gives, Segoe UI and Arial 'AVA' handed other glyphs,
    /// and digits a number substitution swapped, which the placement is handed without it; GDI-compatible mark offsets
    /// in whole pixels.
    #[test]
    fn placements_of_handed_glyphs_match_native() {
        let Some(_) = std::env::var_os("D2D_FONTS") else { return };
        let factory: IDWriteFactory = unsafe {
            let mut raw = core::ptr::null_mut();
            super::super::DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, &IDWriteFactory::IID, &mut raw).ok().unwrap();
            IDWriteFactory::from_raw(raw)
        };
        let mut coll = None;
        unsafe { factory.GetSystemFontCollection(&mut coll, false) }.unwrap();
        let coll = coll.unwrap();
        let mut bad = Vec::new();
        for line in include_str!("../../testdata/placements_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let z = |k: &str| case[k].as_str().unwrap().encode_utf16().chain([0]).collect::<Vec<u16>>();
            let (fam, (mut idx, mut exists)) = (z("font"), (0u32, BOOL(0)));
            unsafe { coll.FindFamilyName(PCWSTR(fam.as_ptr()), &mut idx, &mut exists) }.unwrap();
            assert!(exists.as_bool(), "{}", case["font"]);
            let face = unsafe { coll.GetFontFamily(idx).unwrap().GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL).unwrap().CreateFontFace() }.unwrap();
            let (text, locale) = (z("text"), z("locale"));
            let ids: Vec<u16> = serde_json::from_value(case["ids"].clone()).unwrap();
            let (n, m, em, rtl) = (text.len() - 1, ids.len(), case["em"].as_f64().unwrap() as f32, case["rtl"].as_bool().unwrap());
            let (cmap, mut tp, gp) = (vec![0u16; n], vec![DWRITE_SHAPING_TEXT_PROPERTIES::default(); n], vec![DWRITE_SHAPING_GLYPH_PROPERTIES::default(); m]);
            let sa = DWRITE_SCRIPT_ANALYSIS::default();
            let (mut adv, mut off, mut gadv, mut goff) = (vec![0f32; m], vec![DWRITE_GLYPH_OFFSET::default(); m], vec![0f32; m], vec![DWRITE_GLYPH_OFFSET::default(); m]);
            let offs = |o: &[DWRITE_GLYPH_OFFSET]| o.iter().map(|o| [o.advanceOffset, o.ascenderOffset]).collect::<Vec<_>>();
            unsafe {
                let a = analyzer();
                a.GetGlyphPlacements(PCWSTR(text.as_ptr()), cmap.as_ptr(), tp.as_mut_ptr(), n as u32, ids.as_ptr(), gp.as_ptr(), m as u32, &face, em, false, rtl, &sa, PCWSTR(locale.as_ptr()), None, None, 0, adv.as_mut_ptr(), off.as_mut_ptr()).unwrap();
                a.GetGdiCompatibleGlyphPlacements(PCWSTR(text.as_ptr()), cmap.as_ptr(), tp.as_ptr(), n as u32, ids.as_ptr(), gp.as_ptr(), m as u32, &face, em, 1.0, None, false, false, rtl, &sa, PCWSTR(locale.as_ptr()), None, None, 0, gadv.as_mut_ptr(), goff.as_mut_ptr()).unwrap();
            }
            let f32s = |k: &str| serde_json::from_value::<Vec<f32>>(case[k].clone()).unwrap();
            let pairs = |k: &str| serde_json::from_value::<Vec<[f32; 2]>>(case[k].clone()).unwrap();
            if adv != f32s("adv") || offs(&off) != pairs("off") || gadv != f32s("gdi_adv") || offs(&goff) != pairs("gdi_off") {
                bad.push(format!("{} {:?} {ids:?}: got {adv:?} {:?} gdi {gadv:?} {:?}, want {} {} gdi {} {}", case["font"], case["text"], offs(&off), offs(&goff), case["adv"], case["off"], case["gdi_adv"], case["gdi_off"]));
            }
        }
        assert!(bad.is_empty(), "{} of the cases differ:\n{}", bad.len(), bad.join("\n"));
    }

    /// VM `AnalyzeScript` over 159 texts (`testdata/analysis_native.jsonl`, captured with the harness's analysis-dump):
    /// every script, mixed and neutral runs, controls and format characters, unassigned and surrogate units.
    #[test]
    fn script_analysis_matches_native() {
        let mut bad = Vec::new();
        for line in include_str!("../../testdata/analysis_native.jsonl").lines() {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let units: Vec<u16> = case["units"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u16).collect();
            let want: Vec<[u32; 4]> = serde_json::from_value(case["script"].clone()).unwrap();
            let src: IDWriteTextAnalysisSource = Source(units.clone()).into();
            let sink: IDWriteTextAnalysisSink = ScriptSink(RefCell::new(Vec::new())).into();
            unsafe { analyzer().AnalyzeScript(&src, 0, units.len() as u32, &sink) }.unwrap();
            let got = sink.cast_object_ref::<ScriptSink>().unwrap().0.borrow().clone();
            if got != want {
                bad.push(format!("{:?}: got {got:?} want {want:?}", String::from_utf16_lossy(&units)));
            }
        }
        assert!(bad.is_empty(), "{} of the cases differ:\n{}", bad.len(), bad.join("\n"));
    }

    /// VM `AnalyzeLineBreakpoints` over whole texts and sub-ranges, whose neighbours the source supplies: the unit
    /// before the range, and for the one after, the last unit of the text the source reports at the range's end.
    #[test]
    fn line_breakpoints_match_native() {
        let path: Vec<u16> = "C:\\Users\\Public\\Documents\\Projects\\2026\\Quarterly Report (final).xlsx".encode_utf16().collect();
        let whole = vec![
            10u8, 6, 9, 10, 10, 10, 10, 6, 9, 10, 10, 10, 10, 10, 6, 9, 10, 10, 10, 10, 10, 10, 10, 10, 6, 9, 10, 10, 10, 10, 10, 10, 10, 6, 9,
            10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 22, 9, 10, 10, 10, 10, 10, 22, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 6,
        ];
        for (text, pos, len, want) in [
            (path.clone(), 0, path.len(), whole),
            (path.clone(), 7, 3, vec![4, 9, 2]),
            ("(555) 012-3456".encode_utf16().collect(), 5, 2, vec![20, 1]),
            ("hyphen-ated co-op/ed A/B and/or".encode_utf16().collect(), 11, 3, vec![20, 9, 2]),
            (vec![0xD800, 0x78, 0xDC00, 0x79, 0xD800, 0xDC00, 0x7A], 3, 2, vec![8, 2]),
        ] {
            let src: IDWriteTextAnalysisSource = Source(text).into();
            let sink: IDWriteTextAnalysisSink = Sink(RefCell::new(Vec::new())).into();
            unsafe { analyzer().AnalyzeLineBreakpoints(&src, pos as u32, len as u32, &sink) }.unwrap();
            assert_eq!(*sink.cast_object_ref::<Sink>().unwrap().0.borrow(), want, "{pos}+{len}");
        }
    }
}
