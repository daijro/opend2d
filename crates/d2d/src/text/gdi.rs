//! GDI-compatible text measuring (`DWRITE_MEASURING_MODE` GDI_CLASSIC / GDI_NATURAL).
//!
//! Native's GDI-compatible layout (`DWriteFactory::CreateGdiCompatibleTextLayout`) measures with
//! GDI metrics instead of the ideal (natural) ones the default layout uses:
//!
//! * **Advances** are the TrueType-hinted whole-pixel glyph advance at the integer ppem (what GDI's
//!   `hdmx`/`LTSH` tables cache), reproduced here by the shared `hinting` interpreter, *plus* the
//!   shaper's GPOS advance adjustment (kerning). Both GDI modes shape in whole device pixels: the
//!   glyph's compatible advance (design units) scaled to pixels and rounded, plus each GPOS
//!   adjustment rounded to pixels at the integer ppem, the sum converted back to DIPs
//!   (`GetGdiCompatibleGlyphPlacements`).
//! * **Line ascent/descent** come from the font's `VDMX` table at that ppem, reproducing
//!   DirectWrite's GDI-compatible metrics: a binary search over the
//!   per-ppem records gives `yMax`/`yMin` in pixels, used in place of the `usWinAscent`/`usWinDescent`
//!   scaling the natural path applies. (The `lineGap` field is pixel-truncated and is 0 at these
//!   sizes, so the GDI baseline is `rect.top + yMax`.) A font with no `VDMX` entry falls back to the
//!   natural metrics — no GDI scene needs that path.
//!
//! Only the base face is measured in GDI mode (the GDI scenes are single-font). A GDI layout with
//! font fallback would need per-face VDMX/hinting; unexercised, so left to the natural path.

use super::hinting::{self, Config, Mode};
use super::shaping::Font;
use skrifa::raw::tables::hmtx::Hmtx;
use skrifa::raw::{types::Tag, FontRef, TableProvider};
use skrifa::GlyphId;

/// GDI-compatible measurer for one face at one em, `ppd` and layout transform: native's glyph metric
/// setup (see [`Metric`]), the `hmtx` table (to isolate the shaper's kern) and the resolved VDMX line metrics.
pub struct GdiMeasure<'a> {
    metric: Metric<'a>,
    hmtx: Hmtx<'a>,
    /// A variable face's instance (normalized coords; empty for a static face): its instanced design
    /// advance is what the shaper's GPOS adjustment is measured against.
    font: FontRef<'a>,
    coords: Vec<skrifa::raw::types::F2Dot14>,
    /// The layout's device grid, `ppd` times the transform's y scale `|(m21, m22)|` when that is not 1.
    ppd: f32,
    /// The line box's device ppem: `round(em·ppd)` along the transform's y axis.
    y_ppem: i32,
    upem: i32,
    /// The shaping units: device pixels per design unit at the actual (fractional) em,
    /// `em·ppd / upem`, and the integer ppem GPOS values are scaled at, `round(upem · px_per_du)`.
    /// So a fractional em (36.5 ⇒ device ppem 37) scales the 37-ppem advance back down
    /// (38 px ⇒ 1051 du ⇒ 37.48 ⇒ 37 px).
    px_per_du: f32,
    otl_ppem: i32,
    /// DIPs per shaping unit, `em / (px_per_du · upem)` (≈ 1/ppd).
    dip_per_px: f32,
    /// Em-derived conversion for the emitted glyph run; fit/trim keeps the direct grid reciprocal.
    glyph_dip_per_px: f32,
    /// VDMX ascent/descent in DIPs, or `None` when the font has no VDMX entry (use natural metrics).
    vmetrics: Option<(f32, f32)>,
    /// Native's text layout rounds the glyph advance to the pixel grid only when it finds the layout
    /// transform a uniform axis scale or quarter turn; any other
    /// transform (a shear, a non-uniform scale) keeps the design-unit GDI advance as is (VM, Arial 20
    /// 'Hamburg' under [1,0,.5,1]: 1331 du = 12.998 DIP).
    fit: bool,
}

impl<'a> GdiMeasure<'a> {
    /// Prepare GDI measuring for `font` at `em` DIPs and `ppd` (`dpi/96`). `classic` selects
    /// GDI_CLASSIC vs GDI_NATURAL; `xf` is the layout transform `[m11, m12, m21, m22]` (see [`gdi_config`]).
    /// `None` only if the font lacks the TrueType scaler tables.
    pub fn new(font: &'a Font, em: f32, ppd: f32, classic: bool, xf: Option<[f32; 4]>) -> Option<Self> {
        Self::new_in_frame(font, em, ppd, classic, xf, false, false)
    }

    pub(crate) fn new_in_frame(font: &'a Font, em: f32, ppd: f32, classic: bool, xf: Option<[f32; 4]>, vertical: bool, oblique: bool) -> Option<Self> {
        // The whole font file, straight from ttf_parser's parsed record (no copy), at the font's own face
        // index (a fallback face can sit in a collection: Yu Gothic UI is face 1 of YuGothM.ttc).
        let face = font.tt();
        let data = face.raw_face().data;
        let fr = FontRef::from_index(data, font.index()).ok()?;
        // A transform that scales y by `s != 1` runs the layout on the device grid `ppd·s`.
        let s = xf.map_or(1.0, |m| (m[2] * m[2] + m[3] * m[3]).sqrt());
        let grid_ppd = if s.is_finite() && s > 0.0 && (s - 1.0).abs() > 1e-6 { ppd * s } else { ppd };
        // The line box measures at the per-axis y scale (native's scaler takes max(|m21|, |m22|)), smaller under
        // a shear ([1,0,.5,1]: 20 px, not round(20·1.118) = 22). A generic matrix keeps design advances.
        let len = |m: [f32; 4]| (m[2] * m[2] + m[3] * m[3]).sqrt();
        let y = xf.filter(|&m| m.iter().any(|&v| fixed_zero(v)) && len(m) > 0.0).map_or(1.0, |m| m[2].abs().max(m[3].abs()) / len(m));
        let y_ppem = (em as f64 * grid_ppd as f64 * y as f64).round() as i32;
        // A variable face measures at its instance (r25 30082: Bahnschrift Bold Condensed 'A', 906 units, is
        // 15 px at ppem 35, not the default instance's 23 px less a 7 px adjustment).
        let coords = font.coords();
        let metric = Metric::new(fr.clone(), &coords, em, ppd, classic, xf, oblique)?;
        let vmetrics = vdmx_vmetrics(&fr, y_ppem, grid_ppd);
        let hmtx = fr.hmtx().ok()?;
        let upem = fr.head().ok()?.units_per_em() as i32;
        let px_per_du = em * grid_ppd / upem as f32;
        let otl_ppem = round_half_up(upem as f32 * px_per_du);
        // A horizontal classic layout with an explicit compatibility transform converts whole pixels
        // through the grid's direct reciprocal. Natural and vertical layouts retain the em-derived factor;
        // the two differ by one float step at some fractional sizes and trim boundaries.
        let dip_per_px = if classic && xf.is_some() && !vertical { 1.0 / grid_ppd } else { em / (px_per_du * upem as f32) };
        let fit = xf.is_none_or(transform_scale_factor);
        let glyph_dip_per_px = em / (px_per_du * upem as f32);
        Some(Self { metric, hmtx, font: fr, coords, ppd: grid_ppd, y_ppem, upem, px_per_du, otl_ppem, dip_per_px, glyph_dip_per_px, vmetrics, fit })
    }

    /// GDI advance of a shaped glyph in DIPs, in shaping units: the glyph's compatible advance
    /// ([`Metric::advance_du`]) scaled to pixels at the actual em and
    /// rounded, plus the shaper's GPOS advance adjustment (`shaped_advance_du − hmtx advance`) rounded
    /// to pixels at the integer ppem, converted back to DIPs. `bold` requests the synthetic-bold +1 device px
    /// (GetGdiCompatibleGlyphMetrics'), which native's GDI metric adds to every glyph with a nonzero advance, the
    /// space included (VM: Impact w600 GDI space advance 473 vs 394 du), unlike the design metric, which widens
    /// only inked glyphs; a zero-advance glyph (a combining mark) is left alone.
    pub fn advance(&self, glyph_id: u16, shaped_advance_du: i32, _scale: f32, bold: bool) -> f32 {
        // A device em that rounds to zero lays every glyph out at zero, the bold pixel too (r25 30247: Malgun
        // Gothic's bold-simulated space at em 0.001 measured 1048 DIP through the 1/ppem conversion).
        if self.metric.device_em == 0.0 {
            return 0.0;
        }
        let du = self.metric.advance_du(glyph_id, bold);
        let raw_du = if self.coords.is_empty() {
            self.hmtx.advance(GlyphId::new(glyph_id as u32)).unwrap_or(0) as i32
        } else {
            use skrifa::MetadataProvider;
            let gm = self.font.glyph_metrics(skrifa::instance::Size::unscaled(), skrifa::instance::LocationRef::new(&self.coords));
            gm.advance_width(GlyphId::new(glyph_id as u32)).unwrap_or(0.0).round() as i32
        };
        if !self.fit {
            return (du + shaped_advance_du - raw_du) as f32 * self.px_per_du * self.dip_per_px;
        }
        // ponytail: the shaper reports one summed adjustment, so two GPOS values on one glyph round
        // once together where native rounds each; split per lookup if a font stacks them.
        let px = round_half_up(du as f32 * self.px_per_du) + otl_design_to_px(shaped_advance_du - raw_du, self.otl_ppem, self.upem);
        px as f32 * self.dip_per_px
    }

    pub fn glyph_advance(&self, glyph_id: u16, shaped_advance_du: i32, scale: f32, bold: bool) -> f32 {
        // Layout fitting and glyph placement retain separately rounded pixel-to-DIP scales.
        // A large transformed GDI run can differ by one f32 step per glyph even though its
        // line's cluster widths still use the direct grid reciprocal.
        let layout = self.advance(glyph_id, shaped_advance_du, scale, bold);
        if self.fit && self.dip_per_px != self.glyph_dip_per_px {
            (layout / self.dip_per_px).round() * self.glyph_dip_per_px
        } else {
            layout
        }
    }

    /// GDI vertical advance in DIPs of a design-unit advance (an upright glyph in vertical text). As
    /// [`Self::advance`]: whole pixels at the device ppem, back to design units, then whole pixels at the
    /// actual em (VM r25: Yu Gothic UI 2048/2048 at em 3.82 → 4 px). `bold_px` is the bold simulation's pixel.
    /// The whole pixels at the ppem round an exact half down: the scaler rounds the bottom phantom point, which sits
    /// the advance below the top one, half up (VM GetGdiCompatibleGlyphMetrics sideways: Malgun Gothic's 2176-unit
    /// vertical advance is 25 px at ppem 24 and 42 at ppem 40, 25.5 and 42.5 exactly; r43 43308). At a size whose prep
    /// inhibits the glyph programs an exact half rounds up, as the layout measures its column a quarter turn round (VM
    /// GetGdiCompatibleGlyphAdvances sideways under [0,1,-1,0]: Malgun Gothic, whose prep inhibits them under ppem 9, 2304
    /// units at ppem 8 for its 8.5 px; DirectWrite's glyph origins of r50 51568, its Hangul 9 px apart at em 6.77 and 108
    /// DPI).
    pub fn vadvance(&self, glyph_id: u16, advance_du: i32, bold_px: f32) -> f32 {
        let device_em = self.metric.device_em;
        if device_em <= 0.0 {
            return 0.0;
        }
        // A glyph whose compatible width collapses to zero also contributes no vertical layout advance,
        // even when its fallback vertical metric is nonzero. This matters at one device pixel per em:
        // two flag indicators with the same vertical metric can have widths of one and zero pixels.
        if self.metric.advance_du(glyph_id, false) == 0 {
            return 0.0;
        }
        let upem = self.upem as f64;
        let exact = advance_du as f64 * device_em / upem;
        // The vertical phantom first lands on the 26.6 grid. A value just above a half pixel
        // can become an exact half there, which the active metric pass rounds down.
        let fixed = (exact * 64.0 + 0.5).floor() * (1.0 / 64.0);
        let px = if self.metric.inst.programs_inhibited() { (exact + 0.5).floor() } else { (fixed - 0.5).ceil() };
        let du = ((px + bold_px as f64) * upem / device_em).round();
        round_half_up(du as f32 * self.px_per_du) as f32 * self.dip_per_px
    }

    /// A positioned glyph's x offset in DIPs. A GDI layout shapes in whole device pixels, so the glyph lands at its
    /// design pen plus placement (`pos_du`) scaled at the OTL ppem, measured from the run's whole-pixel pen
    /// (VM r25 30153: Segoe UI Emoji's family sequence places its first glyph at 9 px, its 425-unit placement at
    /// ppem 42). `None` when the layout transform keeps design-unit advances.
    pub fn offset(&self, pos_du: i32, pen: f32) -> Option<f32> {
        self.fit.then(|| (otl_design_to_px(pos_du, self.otl_ppem, self.upem) - round_half_up(pen / self.dip_per_px)) as f32 * self.dip_per_px)
    }

    /// A DIP length in whole pixels, half up. `None` when the layout transform keeps design-unit advances.
    pub fn whole(&self, dip: f32) -> Option<f32> {
        self.fit.then(|| round_half_up(dip / self.dip_per_px) as f32 * self.dip_per_px)
    }

    /// A positioned glyph's y offset in DIPs: the shaper's placement in whole pixels at the OTL ppem (VM r25: Nirmala
    /// UI's u-matra under GDI measuring sits whole pixels below its consonant at 1, 1.25, 1.5 and 2 pixels per DIP).
    /// `None` when the layout transform keeps design-unit advances.
    pub fn offset_y(&self, dy_du: i32) -> Option<f32> {
        self.fit.then(|| otl_design_to_px(dy_du, self.otl_ppem, self.upem) as f32 * self.dip_per_px)
    }

    /// A mark's y offset in DIPs when it hangs on a base glyph by a GPOS mark anchor: the base's anchor, the mark's and
    /// the mark's remaining placement (`rest_du`) each in whole pixels at the OTL ppem, on top of the base's own y
    /// offset (`base`), as [`Self::mark_offset`] does across. `None` when the layout transform keeps design-unit advances.
    pub fn mark_offset_y(&self, (base_anchor, mark_anchor): (i32, i32), rest_du: i32, base: f32) -> Option<f32> {
        self.fit.then(|| {
            let px = |v| otl_design_to_px(v, self.otl_ppem, self.upem);
            (px(base_anchor) - px(mark_anchor) + px(rest_du)) as f32 * self.dip_per_px + base
        })
    }

    /// A mark's x offset in DIPs when it hangs on a base glyph by a GPOS mark anchor. Shaping in whole pixels, the
    /// base's anchor, the mark's anchor and the mark's remaining placement (`rest_du`) each round on their own at the
    /// OTL ppem; the mark adds the base's own offset (`base`) and steps back over the advances between the two
    /// (`span`). VM r25 30153: Segoe UI Emoji's family sequence hangs its last glyph on the second at anchor 504 with
    /// a −1009 placement, 10 − 21 − 25 = −36 px at ppem 42 where one rounding of the design position gives −37.
    /// A right-to-left offset points left (`rtl`), its `base` the base's offset plus own advance (VM r25 30703:
    /// 43 + 3 − 46 − (20 − 39) = 19 px at ppem 80, bold-simulated). Where the layout keeps design-unit advances (a
    /// generic transform) the mark stays at its design distance from the base, the GDI advances between them, whole
    /// design units, stepped back over instead of the design ones (VM r25 30744: Nirmala UI Bold's e-matra on a
    /// 2937-unit conjunct sits 2284 units right of it under a shear, an offset of −653 units, not −55).
    pub fn mark_offset(&self, (base_anchor, mark_anchor): (i32, i32), rest_du: i32, rtl: bool, base: f32, span: f32) -> Option<f32> {
        if !self.fit {
            let k = self.px_per_du * self.dip_per_px;
            let attach = base_anchor - mark_anchor + rest_du;
            return Some((if rtl { -attach } else { attach } - (span / k).round() as i32) as f32 * k + base);
        }
        let px = |v| otl_design_to_px(v, self.otl_ppem, self.upem);
        let whole = |v: f32| round_half_up(v / self.dip_per_px);
        let attach = px(base_anchor) - px(mark_anchor) + px(rest_du);
        Some((if rtl { -attach } else { attach } + whole(base) - whole(span)) as f32 * self.dip_per_px)
    }

    /// GDI line `(ascent, descent)` in DIPs, or `None` when the font has no VDMX entry.
    pub fn vmetrics(&self) -> Option<(f32, f32)> {
        self.vmetrics
    }

    /// Device ppem (`round(em·ppd)`) — the grid the GDI line box rounds to when VDMX misses.
    pub fn ppem(&self) -> i32 {
        self.y_ppem
    }

    /// `ppd` (`dpi/96`), to convert device-pixel GDI metrics back to DIPs.
    pub fn ppd(&self) -> f32 {
        self.ppd
    }
}

/// Native's GDI-compatible glyph metric setup (`GetGdiCompatibleGlyphMetrics`) for one face at `em·ppd`
/// under a transform: the 16.16 rasterizer transform, the hinting instance at the scaler's ppem, and the
/// float inverse the hinted advance is mapped back to em units through.
struct Metric<'a> {
    inst: hinting::Instance<'a>,
    font: FontRef<'a>,
    upem: i32,
    /// The hinting ppem (0 lays every glyph out at zero).
    device_em: f64,
    /// |t00| of the 16.16 rasterizer transform: the compatible-width path's scale.
    t00: i32,
    /// The inverse transform's entry along the advance (display → em units), as native's f32.
    inv: f32,
    /// A quarter turn with a shear (t00, t01 and t10 live, t11 zero): the advance phantom lands on both display axes,
    /// through the 16.16 post-transform row `r` (the x row over its exact scale), read back by the inverse's first
    /// column `inv_row`.
    turn_shear: Option<([i32; 2], [f32; 2])>,
    /// The transform is axis-aligned: the display advance rounds to whole pixels first.
    axis: bool,
    /// The advance runs leftward on the display (t00 < 0, a mirror): its whole-pixel round, `floor(v + 0.5)` on the
    /// negative display value, takes a half-pixel advance down where the upright one goes up.
    mirror: bool,
    /// The compatible-width ppem: GDI classic under an axis-aligned uniform scale to a ppem of at most 255
    /// on a static face, where the scaler takes `hdmx` / linear widths ahead of the hinted advance.
    compat: Option<u8>,
    classic: bool,
    oblique: bool,
}

impl<'a> Metric<'a> {
    fn new(font: FontRef<'a>, coords: &[skrifa::raw::types::F2Dot14], em: f32, ppd: f32, classic: bool, xf: Option<[f32; 4]>, oblique: bool) -> Option<Self> {
        let (t, ppem) = metric_transform(em, ppd, xf);
        // The scaler hints at the integer ppem of a uniform scale, else at the x axis' scale (VM: Courier New
        // and Arial at em 29.3 under [1,0,0,2] and [1,0,k,1] advance by their ppem-29 hinted widths), whole pixels
        // only for a face whose head flags force integer ppems: one that does not hints at the scale itself
        // (VM: Segoe UI Emoji's Latin GDI-measured under [1,0,0.5,1] at em 31.4 and 120 dpi advances by its widths
        // hinted at 39.29 px, not 39).
        let integer = font.head().is_ok_and(|h| h.flags().bits() & 8 != 0);
        let px = |s: f32| {
            let v = (ppd * em) as f64 * s as f64;
            if integer { v.round() } else { v }
        };
        let device_em = match (ppem, xf) {
            (Some(p), _) => p as f64,
            (None, Some(m)) => px(m[0].abs().max(m[1].abs())),
            (None, None) => unreachable!(),
        };
        // A non-uniform scale hints each axis at its own scale (y: max(|m21|, |m22|)), the glyph flagged stretched.
        let em_y = match (ppem, xf) {
            (None, Some(m)) => Some(px(m[2].abs().max(m[3].abs()))).filter(|&y| y != device_em),
            _ => None,
        };
        let upem = font.head().ok()?.units_per_em() as i32;
        // The float inverse of the 16.16 transform: `(1/det)·t11`, `−t01·(1/det)`, `−t10·(1/det)`.
        let f = |v: i32| v as f32 * (1.0 / 65536.0);
        let (a, b, c, d) = (f(t[0]), f(t[1]), f(t[2]), f(t[3]));
        let det = d * a - b * c;
        let (inv0, inv1, inv2) = if det != 0.0 { let r = 1.0 / det; (r * d, -b * r, -c * r) } else { (0.0, 0.0, 0.0) };
        // The advance runs along display x, or display y under a quarter turn (t00 = 0).
        let inv = if t[0] == 0 { inv1 } else { inv0 }.abs();
        // Under a quarter turn sheared along one axis neither entry alone carries the advance: the scaler maps the advance
        // phantom through its x row over the row's exact scale, x' = FixMul(a, m00/s) and y' = FixMul(a, m01/s), and reads
        // it back as x'·inv0 + y'·inv1 (VM r43 43173: Segoe UI's Arabic oblique at em 1.95 in a vertical GDI-natural layout
        // under [1,0,0.34,1], right-to-left glyphs a pixel along the column off their own advance). On the axes, under a
        // pure quarter turn and under one-axis shears this is the single entry above.
        let turn_shear = (t[0] != 0 && t[1] != 0 && t[2] != 0 && t[3] == 0).then(|| {
            let xs = t[0].wrapping_abs().max(t[2].wrapping_abs());
            ([hinting::fixdiv(t[0], xs), hinting::fixdiv(t[2], xs)], [inv0, inv1])
        });
        let axis = inv1 == 0.0 && inv2 == 0.0;
        let config = |classic| Config { em_y, is_stretched: em_y.is_some(), ..gdi_config(classic, xf) };
        let mut inst = hinting::Instance::new_instanced(&font, device_em, config(classic), coords)?;
        // Off the axes, a size whose prep inhibits the glyph programs measures as GDI natural does, its advance the
        // scaled design width in 26.6 (VM: GetGdiCompatibleGlyphMetrics under [1,0,0.31,1] and [1,0,-0.5,1] at em
        // 6.6, ppem 7: Courier New, Georgia, Nirmala UI, Segoe UI, Tahoma and Times New Roman report their GDI-natural
        // widths, Arial, whose programs run, its whole-pixel ones, as every face does at em 9 to 29.3).
        if classic && !axis && inst.programs_inhibited() {
            inst = hinting::Instance::new_instanced(&font, device_em, config(false), coords)?;
        }
        let compat = ppem.filter(|&p| classic && axis && (1..=255).contains(&p) && font.table_data(Tag::new(b"fvar")).is_none()).map(|p| p as u8);
        Some(Self { inst, font, upem, device_em, t00: t[0].wrapping_abs(), inv, turn_shear, axis, mirror: t[0] < 0, compat, classic, oblique })
    }

    /// The GDI-compatible advance of `gid` in design units: the em fraction (16.16) of the scaler's width
    /// scaled by upem and rounded — the compatible width when the scaler has one, else the hinted advance
    /// mapped back through the float inverse transform (rounded to whole pixels first when axis-aligned) and
    /// rounded to 16.16 (so 33 px at ppem 59 is 1146 units, not 1145.49 → 1145). `bold` adds the bold
    /// simulation's pixel to a glyph with a design advance, even one its hinting takes to zero pixels (VM r25
    /// 30622: Impact's bold-simulated space at ppem 2 advances 1 px); a zero-advance mark keeps zero. Native adds it
    /// to a nonzero compatible width, and to a hinted advance whose phantom the hinting leaves off the origin
    /// phantom: a glyph program that runs grid-fits that phantom, so a glyph it takes to zero pixels gets no bold
    /// pixel, while an inhibited program leaves it at its scaled sub-pixel width, which does (VM pre-embold phantom
    /// dump of the GDI-classic metric pass, Segoe UI Historic 'i' and 'l': 0 at ppem 1, where the prep runs the
    /// programs, and 31/64 px at ppem 2, where it inhibits them; bold advances 0 and 1 px, regular 0 at both).
    fn advance_du(&self, gid: u16, bold: bool) -> i32 {
        ((self.advance_em(gid, bold) as i64 * self.upem as i64 + 0x8000) >> 16) as i32
    }

    /// [`Self::advance_du`] as the em fraction (16.16) it rounds to design units.
    fn advance_em(&self, gid: u16, bold: bool) -> i32 {
        if self.device_em == 0.0 {
            return 0;
        }
        let bold = bold && self.font.hmtx().ok().and_then(|h| h.advance(GlyphId::new(gid as u32))).unwrap_or(0) != 0;
        match self.compat_width(gid) {
            Some(w) => {
                let w = if bold && w != 0 { w + 65536 } else { w };
                fixdiv((w + 0x8000) & !0xFFFF, self.t00)
            }
            None => {
                // Off the axes GDI classic keeps a program's off-grid advance phantom as it is (VM GetGdiCompatibleGlyphMetrics,
                // Times New Roman 'y' at em 26 under [1,0,0.35,1]: 998 units, its phantom at 811/64 px; 1024 upright).
                let hinted = self.inst.hint(gid);
                let x = hinted.as_ref().map_or(0.0, |h| if self.classic && !self.axis { h.advance_raw as f32 / 64.0 } else { h.advance_px() });
                // GDI classic's hinted advance gives a glyph with no outline that hints to zero pixels no bold pixel (VM probes:
                // Segoe UI Emoji, with no integer-ppem flag, bold-simulated at em 0.5 to 1.2 advances its space 0 px and its
                // 'a' 1 or 2; at 1.5, the space hinted to a pixel, 2; GDI natural, and Impact's compatible widths, add it to
                // the space alike; r49 49048).
                let gridded_zero = hinted.as_ref().is_some_and(|h| h.advance_raw == 0) && !self.inst.programs_inhibited();
                let bold = bold && !(self.classic && (gridded_zero || (x.abs() < 0.5 && hinted.as_ref().is_none_or(|h| h.contour_ends.is_empty()))));
                match self.overscaled_wrap(gid, x + if bold { 1.0 } else { 0.0 }) {
                    Some(wrapped) => float_to_fixed(wrapped * self.inv),
                    None => {
                        // VM layout dump, Tahoma at em 13 GDI natural under [-1,0,0,1]: 'y', hinted to 6.5 px, advances
                        // 6 px mirrored and 7 upright.
                        let x = match (self.axis, self.mirror) {
                            (true, false) => (x + 0.5).floor(),
                            (true, true) => -(0.5 - x).floor(),
                            (false, _) => x,
                        };
                        let x = x + if bold { 1.0 } else { 0.0 };
                        match self.turn_shear {
                            Some((r, inv)) => {
                                let a = (x * 64.0).round() as i32;
                                let (dx, dy) = (hinting::fixmul(a, r[0]) as f32 / 64.0, hinting::fixmul(a, r[1]) as f32 / 64.0);
                                float_to_fixed((dx * inv[0] + dy * inv[1]).abs())
                            }
                            None => float_to_fixed(x * self.inv),
                        }
                    }
                }
            }
        }
    }

    /// GDI classic measures an advance in the scaler's six-times x-overscaled space, where the advance's 16.16
    /// form (the 26.6 advance shifted left by 10) wraps past 32 bits from 32768/6 px; divided back by six, the
    /// wrapped value is the advance native reports, unless the glyph's own six-times extent overflows the
    /// bitmap bounds first, which keeps the plain advance (dwrite reading; VM probes, Comic Sans 'M', 'N', 'A',
    /// 'W' and 'o' at ppem 3750 to 12460: 236 of 237 exact, r25 30198 'M' at ppem 6250: −5405 px, not 5518).
    /// The wrapped advance in pixels, or `None` when it does not wrap.
    /// ponytail: one probe ('o' at ppem 10421.2) reports as ppem 10422 would; GDI natural is unprobed.
    fn overscaled_wrap(&self, gid: u16, advance_px: f32) -> Option<f32> {
        if !self.classic || !self.axis {
            return None;
        }
        let a26 = (advance_px as f64 * 384.0).round() as i64;
        let v = (a26 << 10) as i32;
        if v >= 0 {
            return None;
        }
        let x_max = skrifa::MetadataProvider::glyph_metrics(&self.font, skrifa::instance::Size::unscaled(), skrifa::instance::LocationRef::default())
            .bounds(GlyphId::new(gid as u32))
            // A simulated slant extends the scaled outline's right edge before its bitmap bounds are checked.
            .map_or(0.0, |b| b.x_max as f64 + if self.oblique { b.y_max as f64 * (22272.0 / 65536.0) } else { 0.0 });
        if x_max * self.device_em * 6.0 / self.upem as f64 >= 32768.0 {
            return None;
        }
        Some(((v as i64 + 3) / 6) as f32 / 65536.0)
    }

    /// The scaler's compatible width of `gid` (16.16 px) at the compatible-width ppem: the `hdmx` record's
    /// width, else — unless the head flags say instructions may depend on the size or alter the advance and
    /// `LTSH` does not vouch for linear scaling at this ppem — the linear width `(|t00| / upem)·advance`
    /// (VM: Consolas, whose head flags clear both bits, advances by its rounded linear width at every ppem).
    fn compat_width(&self, gid: u16) -> Option<i32> {
        let ppem = self.compat?;
        let g = gid as usize;
        if let Some(rec) = hdmx_record(&self.font, ppem) {
            return rec.get(2 + g).map(|&w| (w as i32) << 16);
        }
        let flags = self.font.head().ok()?.flags().bits();
        if flags & 0x14 != 0 {
            let ltsh = self.font.table_data(Tag::new(b"LTSH"))?;
            if ppem < *ltsh.as_bytes().get(4 + g)? {
                return None;
            }
        }
        let aw = self.font.hmtx().ok()?.advance(GlyphId::new(gid as u32)).unwrap_or(0) as i32;
        Some((self.t00 / self.upem).wrapping_mul(aw))
    }
}

/// The `hdmx` device record for `ppem` (pixelSize, maxWidth, then one width per glyph), as native's
/// lookup walks the size-sorted records of a version-0 table.
fn hdmx_record<'b>(font: &FontRef<'b>, ppem: u8) -> Option<&'b [u8]> {
    let b = font.table_data(Tag::new(b"hdmx"))?.as_bytes();
    if b.len() < 8 || u16::from_be_bytes([b[0], b[1]]) != 0 {
        return None;
    }
    let n = u16::from_be_bytes([b[2], b[3]]) as usize;
    let size = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as usize;
    (0..n).map(|i| 8 + i * size).take_while(|&o| b.get(o).is_some_and(|&p| p <= ppem)).find(|&o| b[o] == ppem).and_then(|o| b.get(o..o + size))
}

/// Native's 16.16 rasterizer transform for GDI-compatible metrics (`[t00, t01, t10, t11]`, y flipped) at
/// `em·ppd` under `xf` (identity when `None`): a uniform scale or quarter turn snaps to its integer ppem
/// (rounded half up, also returned), anything else keeps the fractional scale.
fn metric_transform(em: f32, ppd: f32, xf: Option<[f32; 4]>) -> ([i32; 4], Option<i32>) {
    let half_up = |v: f32| { let n = v.round_ties_even(); (if n - v == -0.5 { n + 1.0 } else { n }) as i32 };
    let e = ppd * em;
    let Some(m) = xf else {
        let p = half_up(e);
        return ([p << 16, 0, 0, p << 16], Some(p));
    };
    const TOL: f32 = 1.0 / 65536.0;
    let mut v = [m[0] * e, m[1] * e, m[2] * e, m[3] * e];
    let zero = |x: f32| x.abs() < TOL;
    let pair = if !zero(v[1]) { (zero(v[0]) && zero(v[3])).then_some((v[1], v[2])) } else { zero(v[2]).then_some((v[0], v[3])) };
    let mut ppem = None;
    if let Some((a, _)) = pair.filter(|&(a, b)| zero(a.abs() - b.abs())) {
        let a = a.abs();
        let p = half_up(a);
        ppem = Some(p);
        if !zero(a) {
            let s = p as f32 / a;
            v = v.map(|x| x * s);
        }
    }
    ([float_to_fixed(v[0]), float_to_fixed(-v[2]), float_to_fixed(-v[1]), float_to_fixed(v[3])], ppem)
}

/// Native's float → 16.16 conversion: `(trunc(v·2^32) + 0x8000) >> 16`, saturated.
fn float_to_fixed(v: f32) -> i32 {
    ((((v * 65536.0) * 65536.0) as i64).saturating_add(0x8000) >> 16).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// 16.16 divide, rounded half away from zero.
fn fixdiv(a: i32, b: i32) -> i32 {
    if b == 0 {
        return i32::MAX;
    }
    let (a, b) = ((a as i64) << 16, b as i64);
    let h = b / 2;
    let q = if (a < 0) == (b < 0) { (a + h) / b } else { (a - h) / b };
    q.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Native's layout scale test: `[m11, m12, m21, m22]` is a uniform axis scale or a uniform quarter turn,
/// within 2^-16 (`IsZeroWithTolerance`).
/// A transform component the scaler sees as zero: its 16.16 fixed-point TransMatrix rounds it to 0 (a float
/// quarter turn's cos 90° = −4.37e−8 is zero there; r25 30223, 30477, 30944 lay out on whole pixels).
pub(crate) fn fixed_zero(v: f32) -> bool {
    (v * 65536.0).round() == 0.0
}

pub(crate) fn transform_scale_factor(m: [f32; 4]) -> bool {
    const T: f32 = 1.0 / 65536.0;
    let z = |v: f32| v.abs() < T;
    let (a, b) = if !z(m[1]) { (m[1], m[2]) } else { (m[0], m[3]) };
    let off = if !z(m[1]) { z(m[0]) && z(m[3]) } else { z(m[2]) };
    off && z(a.abs() - b.abs())
}

/// Round to the nearest integer, a tie going up (the shaping client's float → shaping-unit rounding).
pub fn round_half_up(v: f32) -> i32 {
    let n = v.round_ties_even();
    (if n - v == -0.5 { n + 1.0 } else { n }) as i32
}

/// A GPOS design-unit value in whole pixels at `ppem`: `value·ppem / upem` rounded, a tie going up.
fn otl_design_to_px(value: i32, ppem: i32, upem: i32) -> i32 {
    if upem == 0 {
        return value;
    }
    let half = if value >= 0 { upem >> 1 } else { 1 - (upem >> 1) };
    (half + value * ppem) / upem
}

/// The hinting config for GDI measuring: whole-pixel glyph advances (metric pass), no render phantom.
/// The GDI metric pass under the transform `xf` (`[m11, m12, m21, m22]`), as native's transform setup
/// derives its pass flags from the transform matrix: compatible widths need t01 = m12 = 0, so a tilted baseline gives
/// GDI-classic GDI-natural's single pass; and m11 = 0 toggles vertical LCD, which hints the glyph's x on whole
/// pixels (VM, Arial 20 'Hamburg' under [0,1,-1,0]: [14,11,16,11,11,7,11], one pass with flags 0x85).
fn gdi_config(classic: bool, xf: Option<[f32; 4]>) -> Config {
    let classic = classic && xf.is_none_or(|m| fixed_zero(m[1]));
    Config {
        rasterizer: hinting::Rasterizer::FontCache,
        mode: if classic { Mode::GdiClassic } else { Mode::GdiNatural },
        symmetric: false,
        bgr: false,
        is_rotated: false,
        is_stretched: false,
        axes_swapped: xf.is_some_and(|m| fixed_zero(m[0])),
        // Advance measurement reads the phantom points, not composite component offsets, so the component
        // offset's rounding regime does not reach the output here.
        rotation_kind: 0,
        em_y: None,
        version: 42,
        gdi_render: false,
        cleartype: false,
        // GDI-natural's metric pass starts the advance phantom on the 1/16-px subpixel grid (whole when the
        // glyph program is inhibited) and rounds the hinted advance to whole pixels afterwards
        // (`Instance::hint`): a design advance whose 26.6 fraction reaches 30/64 rounds up. GDI-classic
        // keeps its whole-pixel phantom.
        subpixel_advance: !classic,
        grid_fit: true, // GDI-compatible advances always grid-fit
        bold_fu: 0,
    }
}

/// GDI-compatible glyph advance in **design units** (`IDWriteFontFace::GetGdiCompatibleGlyphMetrics`
/// advanceWidth / `IDWriteFontFace1::GetGdiCompatibleGlyphAdvances`) at `em`, `ppd` and transform `xf`
/// ([`Metric::advance_du`]); a transform with no zero component keeps the design advance. `classic` is
/// `!useGdiNatural`. `bold` requests the bold simulation: one device pixel on every glyph with a nonzero advance,
/// the space included (VM: the GDI advance is exactly reg+1 px at every em 16..96 for Impact, its space 473 vs
/// 394 du), or round(upem/50) design units on an inked glyph where the design advance stands. `None` when the
/// font lacks the scaler tables.
pub fn gdi_compat_advance_du(fr: &FontRef, gid: u16, em: f32, ppd: f32, classic: bool, xf: Option<[f32; 4]>, upem: u16, bold: bool) -> Option<i32> {
    let (t, _) = metric_transform(em, ppd, xf);
    if t.iter().all(|&v| v != 0) {
        // Design metrics, which bold simulation widens by upem/50 (VM: Impact bold-simulated under a 30° turn).
        use skrifa::MetadataProvider;
        let inked = bold && fr.glyph_metrics(skrifa::instance::Size::unscaled(), skrifa::instance::LocationRef::default()).bounds(GlyphId::new(gid as u32)).is_some();
        let bold = if inked { (upem as f32 / 50.0).round() as i32 } else { 0 };
        return Some(fr.hmtx().ok()?.advance(GlyphId::new(gid as u32)).unwrap_or(0) as i32 + bold);
    }
    Some(Metric::new(fr.clone(), &[], em, ppd, classic, xf, false)?.advance_du(gid, bold))
}

/// `GetGdiCompatibleGlyphMetrics` of `glyphs` (each with its unsimulated design metrics) in design units, `[lsb, advance,
/// rsb, tsb, advance height, bsb, vertical origin]`, upright or sideways; `None` where the scaler's transform has no zero
/// entry, which measures by design (VM: Arial at em 14 under a 30° turn). The advance is [`gdi_compat_advance_du`]'s;
/// the bearings are the box the scaler measures around the glyph hinted for a ClearType render, its contour points'
/// extremes in sixths of a pixel across and whole pixels down, (min + 31) >> 6 to (max + 32) >> 6 in 26.6, a zero span
/// raising the right or top edge, GDI classic's bold on the render pass, an oblique's skew after hinting and the bitmap
/// bold's growth applied; the vertical advance and origin are the design ones scaled to whole pixels, the advance a
/// bold's pixel longer. Each field is a difference of em fractions (16.16) rounded to design units once (VM
/// `GetGdiCompatibleGlyphMetrics`, nine faces at em 9 to 37, 1 and 1.25 pixels per DIP, GDI classic and natural, every
/// simulation, upright: Arial 'A' at em 12 classic 0 and -57 units, its box 0 to 7⅓ px).
/// Sideways the scaler is turned a quarter; a sideways oblique and GDI natural under a skew measure through the scaler's
/// general matrix ([`general_glyph_metrics_du`]). ponytail: the vertical fields map back by the x scale, so a stretched
/// transform is off.
#[allow(clippy::too_many_arguments)]
pub fn gdi_compat_glyph_metrics_du(fr: &FontRef, glyphs: &[(u16, [i32; 7])], em: f32, ppd: f32, classic: bool, xf: Option<[f32; 4]>, bold: bool, oblique: bool, sideways: bool) -> Option<Vec<[i32; 7]>> {
    if metric_transform(em, ppd, xf).0.iter().all(|&v| v != 0) {
        return None;
    }
    let m = Metric::new(fr.clone(), &[], em, ppd, classic, xf, false)?;
    if sideways && oblique {
        let (u, ppem) = metric_transform(em, ppd, xf);
        // ponytail: the turn composed with a world transform is read off the identity's ([0, -s, s, 0]); only the identity
        // is captured, so a sideways oblique under a world transform is unverified.
        return general_glyph_metrics_du(fr, glyphs, [u[1], -u[0], u[3], -u[2]], ppem, Some(true), bold, &m);
    }
    // GDI natural under a skew (an axis entry and an off-axis entry both live) measures as the scaler maps it.
    if !classic && !sideways && xf.is_some_and(|x| x[0] != 0.0 && x[3] != 0.0 && (x[1] != 0.0 || x[2] != 0.0)) {
        let (t, ppem) = metric_transform(em, ppd, xf);
        return general_glyph_metrics_du(fr, glyphs, t, ppem, oblique.then_some(false), bold, &m);
    }
    let upem = m.upem as i64;
    let du = |e: i32| ((e as i64 * upem + 0x8000) >> 16) as i32;
    let em16 = |px: f32| float_to_fixed(px * m.inv);
    let scale = m.device_em as f32 / upem as f32;
    let whole = |v: i32| (v as f32 * scale + 0.5).floor();
    // Bold lengthens the vertical advance by the bitmap bold's pixel, a glyph without ink too (VM: Arial bold-simulated
    // at 12 and 20 px, 12 and 20 px where plain it is 11 and 19).
    let (bx, by) = if bold { super::raster::bold_amount(m.device_em.round() as i32) } else { (0, 0) };
    // GDI classic's bold widens the render pass's x-overscale ([`Config::bold_fu`]).
    let bold_fu = if bold && classic { super::outline_embold::strength(upem as i32).1 } else { 0 };
    // Sideways the scaler is turned a quarter: ClearType's subpixel direction is the glyph's y, so the horizontal box and
    // advance hint as a vertical axis does, in whole pixels, and the vertical box takes the subpixel sixths (VM: Arial at
    // 12 px GDI classic, its 'A' 8 px across sideways where upright it is 7, its 'é' 4/6 px above its vertical origin). The
    // bitmap bold's pixel then grows the glyph's x, up the device (VM scaler capture: Arial bold at 12 px, 'A' 8 rows tall
    // where plain it is 7, its sixths across unchanged).
    let turned = |c: Config| if sideways { Config { axes_swapped: true, is_rotated: true, rotation_kind: 1, ..c } } else { c };
    let render = hinting::Instance::new_instanced(fr, m.device_em, turned(Config { gdi_render: true, cleartype: true, bold_fu, ..gdi_config(classic, xf) }), &[]);
    let (xs, ys) = if sideways { (1, 6) } else { (6, 1) };
    // Sideways, a size whose prep inhibits the glyph programs leaves the phantoms where scaling put them, so the advances
    // and vertical origin are the 26.6 scaled design ones (VM: Mongolian Baiti at 9 and 12 px, advance 1479 and 1480, vertical
    // origin 1728 at both, its box still whole pixels and sixths).
    let unsnapped = sideways && render.as_ref().is_some_and(|i| i.programs_inhibited());
    let vwhole = |v: i32| if unsnapped { (v as f32 * scale * 64.0 + 0.5).floor() / 64.0 } else { whole(v) };
    let metrics = |&(gid, design): &(u16, [i32; 7])| {
        let hinted = render.as_ref().and_then(|i| i.hint(gid));
        let adv = match (&hinted, sideways) {
            (Some(_), true) if unsnapped => em16(vwhole(design[1]) + bx as f32),
            (Some(h), true) => em16((((h.advance + 32) >> 6) + bx) as f32),
            _ => m.advance_em(gid, bold),
        };
        // The vertical advance is the span between the top and bottom phantoms, each placed on its own (Mongolian Baiti at
        // 12 px: 648/64 above and 168/64 below, 2176 where the scaled 2178 rounds to 2179).
        let span = if unsnapped { vwhole(design[6]) + vwhole(design[4] - design[6]) } else { whole(design[4]) };
        let (vy, ah) = (em16(vwhole(design[6])), em16(span + bx as f32));
        // The points of the contours the scan converter fills: a one-point contour (an anchor) has no part in the box
        // (VM: Consolas 'é', whose acute carries one, from 0.83 px).
        let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        if let Some(h) = &hinted {
            let mut s = 0usize;
            for &e in &h.contour_ends {
                let e = e as usize;
                for p in h.points.get(s..=e).filter(|c| c.len() > 1).unwrap_or(&[]) {
                    // An oblique glyph is skewed after hinting, 22272/65536 across per unit up.
                    let x = if oblique { p.x + hinting::fixmul(p.y, 22272) } else { p.x };
                    (x0, x1, y0, y1) = (x0.min(x * xs), x1.max(x * xs), y0.min(p.y * ys), y1.max(p.y * ys));
                }
                s = e + 1;
            }
        }
        if x0 == i32::MAX {
            return [0, du(adv), du(adv), du(vy), du(ah), du(ah - vy), du(vy)];
        }
        let (l, mut r, b, mut t) = ((x0 + 31) >> 6, (x1 + 32) >> 6, (y0 + 31) >> 6, (y1 + 32) >> 6);
        r += (l == r) as i32;
        t += (b == t) as i32;
        // The bitmap bold grows the box right and up.
        (r, t) = (r + bx * xs, t + by * ys);
        let (l, r, t, b) = (em16(l as f32 / xs as f32), em16(r as f32 / xs as f32), em16(t as f32 / ys as f32), em16(b as f32 / ys as f32));
        [du(l), du(adv), du(adv - r), du(vy - t), du(ah), du(ah - vy + b), du(vy)]
    };
    Some(glyphs.iter().map(metrics).collect())
}

/// [`gdi_compat_glyph_metrics_du`] under a general scaler matrix `t` (16.16, unslanted): a sideways glyph under the
/// oblique simulation (`fold` `Some(true)`) or GDI natural under a skew (`Some(false)` for an upright oblique). The scaler
/// folds the slant into the matrix (sideways its first column less the slant times its second, upright its second column
/// plus the slant times its first); a sideways oblique so keeps no compatible widths and no vertical-LCD swap. It hints the
/// glyph at the matrix's row scales, rotated and stretched, x on the subpixel grid, emboldens the hinted outline in the
/// glyph's frame, then maps every point and phantom through the matrix divided by those scales (16.16 multiplies). The box is the mapped outline's, sixths across the device and whole pixels down,
/// read back through the inverse of the unslanted matrix, as are the advance (the hinted advance phantom) and the vertical
/// origin (the phantom at half the design advance, halved in font units, and the whole-pixel top) (VM scaler captures,
/// nine faces at em 9 to 37 oblique and bold oblique sideways: Arial 'A' at 12 px 7.83 px above its vertical origin to
/// 2.83 below, 'g' advancing 7.4375 px from its glyph program's phantom, its vertical origin 1344).
fn general_glyph_metrics_du(fr: &FontRef, glyphs: &[(u16, [i32; 7])], t: [i32; 4], ppem: Option<i32>, fold: Option<bool>, bold: bool, m: &Metric) -> Option<Vec<[i32; 7]>> {
    use hinting::{fixdiv as fdiv, fixmul};
    let k = 22272;
    let (m00, m01, m10, m11) = match fold {
        Some(true) => (t[0] - fixmul(t[1], k), t[2] - fixmul(t[3], k), t[1], t[3]),
        Some(false) => (t[0], t[2], t[1] + fixmul(t[0], k), t[3] + fixmul(t[2], k)),
        None => (t[0], t[2], t[1], t[3]),
    };
    let (xs, ys) = (m00.wrapping_abs().max(m01.wrapping_abs()), m10.wrapping_abs().max(m11.wrapping_abs()));
    if xs == 0 || ys == 0 {
        return None;
    }
    let integer = ppem.is_some() || fr.head().is_ok_and(|h| h.flags().bits() & 8 != 0);
    let whole = |v: i32| if integer { (v + 0x8000) & !0xFFFF } else { v };
    let (hx, hy) = (whole(xs) as f64 / 65536.0, whole(ys) as f64 / 65536.0);
    let f = |v: i32| v as f64 / 65536.0;
    let hm = [f(m00), f(m01), f(m10), f(m11), 0.0, 0.0];
    let (is_rotated, is_stretched) = super::rotate_stretch(&hm, hx.max(hy));
    let config = Config { mode: Mode::GdiNatural, subpixel_advance: true, gdi_render: true, cleartype: true, is_rotated, is_stretched, axes_swapped: m00 == 0, rotation_kind: 2, em_y: (hy != hx).then_some(hy), ..gdi_config(false, None) };
    let inst = hinting::Instance::new_instanced(fr, hx, config, &[])?;
    let upem = m.upem as i64;
    let du = |e: i32| ((e as i64 * upem + 0x8000) >> 16) as i32;
    let r = [fdiv(m00, xs), fdiv(m01, xs), fdiv(m10, ys), fdiv(m11, ys)];
    let map = |x: i32, y: i32| [fixmul(x, r[0]) + fixmul(y, r[2]), fixmul(x, r[1]) + fixmul(y, r[3])];
    let (ta, tb, tc, td) = (t[0] as f32 / 65536.0, t[1] as f32 / 65536.0, t[2] as f32 / 65536.0, t[3] as f32 / 65536.0);
    let det = td * ta - tb * tc;
    if det == 0.0 {
        return None;
    }
    let rd = 1.0 / det;
    let inv = [rd * td, -tb * rd, -tc * rd, rd * ta];
    // Device 16.16 back to em through the float inverse; an axis-aligned inverse reads each axis alone, on the whole pixel.
    let f16 = |v: i32| v as f32 * (1.0 / 65536.0);
    let axis = inv[1] == 0.0 && inv[2] == 0.0;
    let px16 = |v: i32| f16(v.wrapping_add(0x8000) & !0xFFFF);
    let em_x = |d: [i32; 2]| float_to_fixed(if axis { px16(d[0]) * inv[0] } else { f16(d[0]) * inv[0] + f16(d[1]) * inv[1] });
    let em_y = |d: [i32; 2]| float_to_fixed(if axis { px16(d[1]) * inv[3] } else { f16(d[1]) * inv[3] + inv[2] * f16(d[0]) });
    let corner = |x: f32, y: f32| if axis { (x * inv[0], y * inv[3]) } else { (inv[1] * y + x * inv[0], y * inv[3] + inv[2] * x) };
    let wide = |d: [i32; 2]| [d[0] << 10, d[1] << 10];
    // The pass measures the outline's box alone when its matrix is on the axes or turned a quarter.
    let rect_only = (t[1] == 0 && t[2] == 0) || (t[0] == 0 && t[3] == 0);
    let (bx, by) = if bold { super::raster::bold_amount(m.device_em.round() as i32) } else { (0, 0) };
    let scale = hy / upem as f64;
    // The vertical phantoms in whole pixels, or where scaling put them when the prep inhibits the programs, the top and
    // bottom then each on its own (VM: Mongolian Baiti at 12 px, its top 648/64 and bottom 168/64).
    let inhibited = inst.programs_inhibited();
    let phantom = |v: i32| {
        let p = (v as f64 * scale * 64.0 + 0.5).floor() as i32;
        if inhibited { p } else { (v as f64 * scale + 0.5).floor() as i32 * 64 }
    };
    let metrics = |&(gid, design): &(u16, [i32; 7])| {
        let mut h = inst.hint(gid);
        // The scaler emboldens the hinted outline in the glyph's own frame before the slant reaches it, its one-pixel
        // branch below 50 px (VM scaler capture, Arial bold oblique sideways at 9 and 12 px: the 'A' foot 518 to 582).
        match h.as_mut().filter(|_| bold) {
            Some(h) if bx == 1 => super::embolden::horizontal_one_pixel(h),
            Some(h) => super::embolden::embolden_hinted(h, bx, by),
            None => {}
        }
        let adv = h.as_ref().map_or(0, |h| h.advance_raw);
        let top = phantom(design[6]);
        let half = ((design[1] >> 1) as f64 * hx / upem as f64 * 64.0 + 0.5).floor() as i32;
        let vy = em_y(wide(map(half, top)));
        let span = if inhibited { top + phantom(design[4] - design[6]) } else { phantom(design[4]) } + bx * 64;
        // The scaler's vertical advance vector sits one 16.16 unit short of the 26.6 span (VM scaler capture, Times New
        // Roman bold oblique sideways: -2293759 for 35 px, -786431 for 12).
        let v = wide(map(0, span));
        let ah = em_y([v[0] + 1, v[1]]);
        let a = em_x(wide(map(adv + bx * 64, 0)));
        let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        if let Some(h) = &h {
            let mut s = 0usize;
            for &e in &h.contour_ends {
                let e = e as usize;
                for p in h.points.get(s..=e).filter(|c| c.len() > 1).unwrap_or(&[]) {
                    let d = map(p.x, p.y);
                    (x0, x1, y0, y1) = (x0.min(d[0] * 6), x1.max(d[0] * 6), y0.min(d[1]), y1.max(d[1]));
                }
                s = e + 1;
            }
        }
        if x0 == i32::MAX {
            return [0, du(a), du(a), du(vy), du(ah), du(ah - vy), du(vy)];
        }
        // The box's corners back through the unslanted inverse, the sixths by the overscale's float reciprocal.
        let sixth = 1.0f32 / 6.0;
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        let mut add = |xs: [f32; 2], ys: [f32; 2]| {
            for x in xs {
                for y in ys {
                    let (ex, ey) = corner(x, y);
                    (lo, hi) = ([lo[0].min(ex), lo[1].min(ey)], [hi[0].max(ex), hi[1].max(ey)]);
                }
            }
        };
        let (l6, mut r6, b, mut tp) = ((x0 + 31) >> 6, (x1 + 32) >> 6, (y0 + 31) >> 6, (y1 + 32) >> 6);
        r6 += (l6 == r6) as i32;
        tp += (b == tp) as i32;
        if rect_only {
            add([l6 as f32 * sixth, r6 as f32 * sixth], [b as f32, tp as f32]);
        } else if let Some(h) = &h {
            // Off the axes the pass renders the glyph, 6 by 1, and each inked row adds its first and last set subpixel (the
            // last at its left edge) across the row's height (VM: nine faces at 14 px under [1, 0, 0.3, 1], GDI natural, all
            // 18 runs exact). It scans in the scaler's y-up frame over its own box, the extrema rounded above, so a dropout
            // past the box lands on its edge row (scaler bitmap captures of Microsoft YaHei's ideograph, Mongolian Baiti's
            // letter and Malgun Gothic's bold one: all 56 rows as native's from the scaler's own input; scanned y down over
            // the floored box, 31 differed and five runs with them).
            let mut contours = Vec::new();
            let mut s = 0usize;
            for &e in &h.contour_ends {
                let e = e as usize;
                if let Some(c) = h.points.get(s..=e).filter(|c| c.len() > 1) {
                    let pts = c.iter().map(|p| { let d = map(p.x, p.y); [d[0] as f64 / 64.0, d[1] as f64 / 64.0] }).collect();
                    contours.push((pts, h.on_curve[s..=e].to_vec()));
                }
                s = e + 1;
            }
            let mode = super::raster::dropout_mode(h.scan_control.0, h.scan_control.1);
            let bits = super::raster::coverage_bitmap_in(&contours, mode, 6, 1, [l6, b, r6, tp]);
            for (j, row) in bits.chunks((r6 - l6).max(1) as usize).enumerate() {
                if let (Some(a), Some(z)) = (row.iter().position(|&s| s), row.iter().rposition(|&s| s)) {
                    let y = b + j as i32;
                    add([(l6 + a as i32) as f32 * sixth, (l6 + z as i32) as f32 * sixth], [(y + 1) as f32, y as f32]);
                }
            }
        }
        if lo[0] == f32::MAX {
            return [0, du(a), du(a), du(vy), du(ah), du(ah - vy), du(vy)];
        }
        let [l, bt, r, tt] = [lo[0], lo[1], hi[0], hi[1]].map(float_to_fixed);
        [du(l), du(a), du(a - r), du(vy - tt), du(ah), du(ah - vy + bt), du(vy)]
    };
    Some(glyphs.iter().map(metrics).collect())
}

/// The GDI-compatible sideways metrics of an upright glyph in a vertical run, its vertical origin and its advance in
/// design units, as the TrueType scaler measures them under any matrix. The matrix is the world at `ppd` with the em
/// ([`metric_transform`]; the run's quarter turn and the sideways rotation cancel), the oblique simulation folding the
/// slant of its y row into its x row. The scaler hints at its row scales (x: max(|m00|, |m01|), y: max(|m10|, |m11|)),
/// whole pixels for a face whose head flags force integer ppems, so the vertical-origin phantom sits at half the hinted
/// advance and the glyph's top on the whole pixel; it then maps every point through the matrix divided by the exact
/// scales, each product a 16.16 multiply, and reads the phantoms back through the float inverse of the unfolded matrix,
/// whole pixels first on the axes (VM scaler captures, Malgun Gothic oblique sideways at em 18.73 under the identity,
/// x-shears 0.5, -0.3, -0.5 and a y-shear: vertical origins 1550, 1510, 1507, 1512, 1516 and advances 2048, 2056, 2070,
/// 2042, 2023; under the x-shear the phantom hinted at 44 by 37 px lands at 34 - 0.2905·22 = 27.609 px; the bold face's
/// kana at ppem 6 under the identity, 1365).
pub fn sideways_metrics_du(fr: &FontRef, gid: u16, em: f32, ppd: f32, world: [f32; 4], oblique: bool, vorg_fu: i32) -> Option<(i32, i32)> {
    use hinting::{fixdiv as fdiv, fixmul};
    let (t, ppem) = metric_transform(em, ppd, Some(world));
    let k = 22272;
    let (m00, m01, m10, m11) = if oblique { (t[0] - fixmul(t[1], k), t[2] - fixmul(t[3], k), t[1], t[3]) } else { (t[0], t[2], t[1], t[3]) };
    let (xs, ys) = (m00.wrapping_abs().max(m01.wrapping_abs()), m10.wrapping_abs().max(m11.wrapping_abs()));
    if xs == 0 || ys == 0 {
        return None;
    }
    let integer = ppem.is_some() || fr.head().is_ok_and(|h| h.flags().bits() & 8 != 0);
    let whole = |v: i32| if integer { (v + 0x8000) & !0xFFFF } else { v };
    let (hx, hy) = (whole(xs) as f64 / 65536.0, whole(ys) as f64 / 65536.0);
    let upem = fr.head().ok()?.units_per_em() as i32;
    let config = Config { em_y: (hy != hx).then_some(hy), is_stretched: hy != hx, ..gdi_config(false, Some(world)) };
    let inst = hinting::Instance::new(fr, hx, config)?;
    let h = inst.hint(gid)?;
    let adv = h.advance_raw;
    // The glyph program's pass leaves the top on the whole pixel; a size whose prep inhibits the programs keeps it scaled
    // (VM scaler capture, Malgun Gothic Bold's kana at ppem 6: 5.5 px, read back as 4 px under the slant, not 5; r43 43739).
    let top = (vorg_fu as f64 * hy * 64.0 / upem as f64 + 0.5).floor() as i32;
    let top = if inst.programs_inhibited() { top } else { (top + 32) & !63 };
    let r = [fdiv(m00, xs), fdiv(m01, xs), fdiv(m10, ys), fdiv(m11, ys)];
    let map = |x: i32, y: i32| [fixmul(x, r[0]) + fixmul(y, r[2]), fixmul(x, r[1]) + fixmul(y, r[3])];
    let (v, a) = (map(adv >> 1, top), map(adv, 0));
    let f = |v: i32| v as f32 * (1.0 / 65536.0);
    let (ta, tb, tc, td) = (f(t[0]), f(t[1]), f(t[2]), f(t[3]));
    let det = td * ta - tb * tc;
    if det == 0.0 {
        return None;
    }
    let rd = 1.0 / det;
    let inv = [rd * td, -tb * rd, -tc * rd, rd * ta];
    let px = |v: i32| (v << 10) as f32 * (1.0 / 65536.0);
    let axis = inv[1] == 0.0 && inv[2] == 0.0;
    let round = |v: i32| ((v << 10).wrapping_add(0x8000) & !0xFFFF) as f32 * (1.0 / 65536.0);
    let (vy, ax) = if axis {
        (float_to_fixed(round(v[1]) * inv[3]), float_to_fixed(round(a[0]) * inv[0]))
    } else {
        (float_to_fixed(px(v[1]) * inv[3] + inv[2] * px(v[0])), float_to_fixed(px(a[0]) * inv[0] + px(a[1]) * inv[1]))
    };
    let du = |e: i32| ((e as i64 * upem as i64 + 0x8000) >> 16) as i32;
    Some((du(vy), du(ax)))
}

/// GDI-compatible design metrics for `IDWriteFontFace::GetGdiCompatibleMetrics`: the VDMX
/// `(yMax, yMin)` pixel record at `ppem` scaled back to design units (both positive). `None` when the
/// font has no VDMX record at `ppem`. ponytail: round-to-nearest matches the VM's only pinned size
/// (ppem 16, where it is exact); confirm the rounding against a non-dividing ppem if a scene needs one.
pub fn gdi_compat_vmetrics(fr: &FontRef, dev: f32, upem: u16) -> Option<(u16, u16)> {
    if !(dev > 0.0 && dev < 255.0) {
        return None;
    }
    let (ymax, ymin) = vdmx_lookup(fr.table_data(Tag::new(b"VDMX"))?.as_bytes(), round_half_up(dev))?;
    // Back to design units on the float device em, not the integer ppem that keys the record (VM: Segoe UI at
    // device em 40.19 reports 2191 / 561 from 43 / 11 px).
    let du = |px: i32| round_half_up(px as f32 * (upem as f32 / dev)) as u16;
    Some((du(ymax as i32), du(-(ymin as i32))))
}


/// VDMX line `(ascent, descent)` in DIPs at `ppem`: `yMax` / `-yMin` from the per-ppem record,
/// divided back to DIPs. `None` when the font has no VDMX table or no record at this ppem.
///
/// ponytail: the ratio group is chosen as the first that carries `ppem` — correct for the 1:1
/// (square-pixel) aspect every GDI scene uses; a non-square DPI/transform would need the aspect
/// match DirectWrite's GDI-compatible metrics do.
fn vdmx_vmetrics(fr: &FontRef, ppem: i32, ppd: f32) -> Option<(f32, f32)> {
    let (ymax, ymin) = vdmx_lookup(fr.table_data(Tag::new(b"VDMX"))?.as_bytes(), ppem)?;
    let r = 1.0 / ppd;
    Some((ymax as f32 * r, -(ymin as f32) * r))
}

/// Find the `(yMax, yMin)` pixel record for `ppem` in a `VDMX` table.
pub(crate) fn vdmx_lookup(b: &[u8], ppem: i32) -> Option<(i16, i16)> {
    let rd16 = |o: usize| -> Option<u16> { Some(u16::from_be_bytes([*b.get(o)?, *b.get(o + 1)?])) };
    let num_ratios = rd16(4)? as usize; // header: version, numRecs, numRatios
    let offs = 6 + num_ratios * 4; // the group offsets follow the 4-byte ratio records
    // The first ratio record for a square pixel (`yStartRatio <= xRatio <= yEndRatio`, or the 0:0 default)
    // names the group, and only a Windows ANSI record (bCharSet 1) counts: native lays Tahoma, whose one
    // record has bCharSet 0, out on its design metrics (VM r25 30441: 24 + 5 px at ppem 24, not VDMX 26 + 6).
    let i = (0..num_ratios).find(|&i| {
        let r = |k: usize| b.get(6 + 4 * i + k).copied();
        let (Some(cs), Some(x), Some(y0), Some(y1)) = (r(0), r(1), r(2), r(3)) else { return false };
        cs == 1 && ((x == 0 && y0 == 0 && y1 == 0) || (y0 <= x && x <= y1))
    })?;
    vdmx_group(b, rd16(offs + 2 * i)? as usize, ppem)
}

/// Scan one VDMX group (`recs`, startSize, endSize, then `recs` × {yPelHeight, yMax, yMin}) for
/// the record whose pel height equals `ppem`.
fn vdmx_group(b: &[u8], go: usize, ppem: i32) -> Option<(i16, i16)> {
    let recs = u16::from_be_bytes([*b.get(go)?, *b.get(go + 1)?]) as usize;
    (0..recs).find_map(|r| {
        let q = go + 4 + r * 6;
        let y = u16::from_be_bytes([*b.get(q)?, *b.get(q + 1)?]) as i32;
        (y == ppem).then(|| (i16::from_be_bytes([b[q + 2], b[q + 3]]), i16::from_be_bytes([b[q + 4], b[q + 5]])))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-group VDMX table with two records (ppem 13 → (13,-3), 21 → (19,-5), mirroring Arial)
    /// exercises the header skip, group offset and per-record scan.
    #[test]
    fn vdmx_parse() {
        #[rustfmt::skip]
        let v: Vec<u8> = vec![
            0,0, 0,1, 0,1,          // version, numRecs, numRatios
            1,1,1,1,                // one ratio record
            0,12,                   // offset to the group (header 6 + ratio 4 + offset 2 = 12)
            0,2, 8,30,              // group: recs=2, startSize, endSize
            0,13, 0,13, 255,253,    // ppem 13 → yMax 13, yMin -3
            0,21, 0,19, 255,251,    // ppem 21 → yMax 19, yMin -5
        ];
        assert_eq!(vdmx_lookup(&v, 13), Some((13, -3)));
        assert_eq!(vdmx_lookup(&v, 21), Some((19, -5)));
        assert_eq!(vdmx_lookup(&v, 9), None);
    }

    /// [`sideways_metrics_du`] against the scaler captures of Malgun Gothic's 'ト' oblique sideways at em 18.73 and 192 DPI.
    #[test]
    fn sideways_metrics_match_native() {
        let dir = std::env::var("D2D_FONTS").unwrap_or_else(|_| "../../ref/windows/Fonts".into());
        let Ok(data) = std::fs::read(format!("{dir}/malgun.ttf")) else { return };
        let fr = FontRef::new(&data).unwrap();
        let em = 18.727998733520508;
        let cases: [([f32; 4], (i32, i32)); 5] = [
            ([2.0, 0.0, 0.0, 2.0], (1550, 2048)),
            ([2.0, 0.5, 0.0, 2.0], (1516, 2023)),
            ([2.0, 0.0, 1.0, 2.0], (1510, 2056)),
            ([2.0, 0.0, -0.6, 2.0], (1507, 2070)),
            ([2.0, 0.0, -1.0, 2.0], (1512, 2042)),
        ];
        for (w, want) in cases {
            assert_eq!(sideways_metrics_du(&fr, 3454, em, 1.0, w, true, 1878), Some(want), "{w:?}");
        }
        // Malgun Gothic Bold's kana at ppem 6 (em 7.83 at 72 DPI), the programs inhibited: vertical origin 1365.
        let Ok(bold) = std::fs::read(format!("{dir}/malgunbd.ttf")) else { return };
        let fb = FontRef::new(&bold).unwrap();
        assert_eq!(sideways_metrics_du(&fb, 3339, 7.832533359527588, 0.75, [1.0, 0.0, 0.0, 1.0], true, 1878).map(|m| m.0), Some(1365));
    }

    /// Malgun Gothic Semilight's 'g' at ppem 18 under a quarter turn, GDI natural: native's hinted points, its prep's y CVTs
    /// rounded on the 1/16-px bank once the prep has set INSTCTRL selector 3 (VM scaler capture).
    #[test]
    fn quarter_turned_prep_rounds_on_the_subpixel_bank() {
        let dir = std::env::var("D2D_FONTS").unwrap_or_else(|_| "../../ref/windows/Fonts".into());
        let Ok(data) = std::fs::read(format!("{dir}/malgunsl.ttf")) else { return };
        let fr = FontRef::new(&data).unwrap();
        let native: [(i32, i32); 40] = [
            (580, 49), (580, -115), (444, -272), (302, -272), (215, -272), (135, -228), (135, -158), (221, -211), (299, -211), (512, -211),
            (512, 41), (512, 115), (510, 115), (442, 0), (305, 0), (196, 0), (64, 153), (64, 283), (64, 422), (209, 592),
            (329, 592), (453, 592), (510, 505), (512, 505), (512, 592), (580, 592), (512, 357), (512, 405), (466, 485), (385, 532),
            (335, 532), (244, 532), (135, 402), (135, 289), (135, 185), (235, 61), (319, 61), (406, 61), (512, 174), (512, 258),
        ];
        let cfg = Config { rasterizer: hinting::Rasterizer::FontCache, mode: Mode::GdiNatural, symmetric: false, bgr: false, is_rotated: false,
            is_stretched: false, axes_swapped: true, rotation_kind: 1, em_y: None, version: 42, gdi_render: true, cleartype: false,
            subpixel_advance: true, grid_fit: true, bold_fu: 0 };
        let h = hinting::Instance::new(&fr, 18.0, cfg).unwrap().hint(74).unwrap();
        let ours: Vec<(i32, i32)> = h.points.iter().map(|p| (p.x, p.y)).collect();
        assert_eq!(ours, native.to_vec());
    }

    /// A quarter turn sheared along one axis measures a GDI advance as the unturned shear does: the advance phantom
    /// lands on both display axes and reads back through the inverse's first column (r43 43173: Segoe UI's Arabic at
    /// em 1.95 under a vertical layout's turn and an x-shear of 0.34, right-to-left glyphs placed off their own advance).
    #[test]
    fn turned_shear_advance_reads_both_display_axes() {
        let dir = std::env::var("D2D_FONTS").unwrap_or_else(|_| "../../ref/windows/Fonts".into());
        let Ok(data) = std::fs::read(format!("{dir}/segoeui.ttf")) else { return };
        let fr = FontRef::new(&data).unwrap();
        let du = |xf: [f32; 4]| [2287u16, 2828, 2256, 3623, 2247].map(|g| gdi_compat_advance_du(&fr, g, 1.9469271, 1.0, false, Some(xf), 2048, false));
        let turned = du([0.2548828125, 0.75, -0.75, 0.0]);
        assert_eq!(turned, du([0.75, 0.0, 0.2548828125, 0.75]));
        assert_eq!(turned, [789, 614, 789, 438, 351].map(Some));
    }

    /// A neutralised snap function's SHPIX is gated on the projection vector: Georgia Italic's '4' quarter-turned in a
    /// GDI pass at ppem 18 (vertical LCD) shifts point 12 along x under a diagonal projection, and native leaves it
    /// (VM fresh scan-converter contour list, every point).
    #[test]
    fn snap_shpix_gate_reads_the_projection() {
        let dir = std::env::var("D2D_FONTS").unwrap_or_else(|_| "../../ref/windows/Fonts".into());
        let Ok(data) = std::fs::read(format!("{dir}/georgiai.ttf")) else { return };
        let fr = FontRef::new(&data).unwrap();
        let cfg = Config { rasterizer: hinting::Rasterizer::FontCache, mode: Mode::GdiNatural, symmetric: false, bgr: false, is_rotated: false,
            is_stretched: false, axes_swapped: true, rotation_kind: 1, em_y: None, version: 42, gdi_render: true, cleartype: false,
            subpixel_advance: true, grid_fit: true, bold_fu: 0 };
        let h = hinting::Instance::new(&fr, 18.0, cfg).unwrap().hint(23).unwrap();
        let ours: Vec<(i32, i32)> = h.points.iter().map(|p| (p.x, p.y)).collect();
        let native = [(576, 132), (559, 60), (443, 60), (382, -204), (275, -204), (336, 60), (0, 60), (23, 154), (498, 640), (576, 640),
            (459, 132), (436, 499), (75, 132), (352, 132)];
        assert_eq!(ours, native.to_vec());
    }

    /// The glyph program's FLIPRGON reaches the outline the scan converter fills: Courier New Bold below ppem 84 turns
    /// its serif corners' controls on-curve (VM scan-converter contour list, 'y' at ppem 41: every point on-curve but
    /// the flat control 31).
    #[test]
    fn flipped_points_reach_the_outline() {
        let dir = std::env::var("D2D_FONTS").unwrap_or_else(|_| "../../ref/windows/Fonts".into());
        let Ok(data) = std::fs::read(format!("{dir}/courbd.ttf")) else { return };
        let fr = FontRef::new(&data).unwrap();
        let cfg = Config { rasterizer: hinting::Rasterizer::FontCache, mode: Mode::GdiClassic, symmetric: false, bgr: false, is_rotated: false,
            is_stretched: false, axes_swapped: false, rotation_kind: 0, em_y: None, version: 42, gdi_render: true, cleartype: false,
            subpixel_advance: false, grid_fit: true, bold_fu: 0 };
        let h = hinting::Instance::new(&fr, 41.0, cfg).unwrap().hint(92).unwrap();
        let off: Vec<usize> = (0..h.on_curve.len()).filter(|&i| !h.on_curve[i]).collect();
        assert_eq!((h.on_curve.len(), off), (46, vec![31]));
    }

    /// The metric transform snaps a uniform scale to its ppem and keeps a shear fractional; the hinted
    /// advance maps back through the f32 inverse and 16.16 em units (VM: 33 px at ppem 59 is 1146 units).
    #[test]
    fn metric_transform_and_em_rounding() {
        let (t, p) = metric_transform(29.3, 1.0, Some([2.0, 0.0, 0.0, 2.0]));
        assert_eq!((t, p), ([59 << 16, 0, 0, 59 << 16], Some(59)));
        let (t, p) = metric_transform(29.3, 1.0, Some([1.0, 0.0, -0.723, 1.0]));
        assert_eq!((t[0], t[2], p), (float_to_fixed(29.3), 0, None));
        let inv = (1.0 / (59.0f32 * 59.0)) * 59.0;
        assert_eq!((float_to_fixed(33.0 * inv) as i64 * 2048 + 0x8000) >> 16, 1146);
        assert_eq!(fixdiv(5 << 16, 10 << 16), 0x8000);
    }

}

