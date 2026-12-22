//! Justified alignment (`DWRITE_TEXT_ALIGNMENT_JUSTIFIED`), byte-exact against native
//! DirectWrite. Unlike classic "stretch the spaces" justification, DirectWrite expands
//! *every* glyph: spaces get a word-spacing opportunity and each letter gets inter-character
//! expansion, applied as a mix of larger advances and per-glyph leading offsets.
//!
//! Reproduces DirectWrite's justification opportunities (the per-glyph
//! `DWRITE_JUSTIFICATION_OPPORTUNITY`s), `GetJustifiedGlyphAdvanceAdjustments` (the priority +
//! residual deficit distribution) and `ApplyGlyphAdvanceAdjustments` (advance += adjustment,
//! leading edge → glyph offset). Scope: Latin, natural measuring — see end of file.
//!
//! The opportunity rules for the Latin + space case (em = font size in DIPs):
//!  * space (`DWRITE_SCRIPT_JUSTIFY_BLANK`): `expansionMaximum = em/2`, priority 2, trailing
//!    edge only, residual-expandable.
//!  * letter/punctuation (`CHARACTER`/`NONE`): `expansionMaximum = em/8`, priority 3, both
//!    edges, no residual.
//!
//! `GetMaximumAdjustment` returns `expansionMaximum × (number of enabled edges)`.

use super::{GlyphRun, Run};

/// One glyph's justification opportunity (Latin subset of `DWRITE_JUSTIFICATION_OPPORTUNITY`).
struct Opp {
    run: usize,
    glyph: usize,
    /// The UTF-16 position of the glyph's cluster: its place in the line's logical order.
    unit: u32,
    /// The glyph's place within its cluster when the cluster's glyphs take opportunities of their own ([`glyph_sub`]),
    /// else 0: the order within a cluster.
    sub: usize,
    /// `expansionMaximum`, the per-edge cap.
    per_edge: f32,
    /// `compressionMaximum`, the per-edge cap when the line is too long.
    compress: f32,
    lead: bool,
    trail: bool,
    priority: u8,
    residual: bool,
    /// `expansionMinimum`: an adjustment smaller than this is dropped (a kashida needs room for one tatweel).
    min: f32,
}

impl Opp {
    /// `GetMaximumAdjustment(opp, expand=true)`: the cap summed over the enabled edges.
    fn max_adjust(&self) -> f32 {
        self.per_edge * (self.lead as u32 + self.trail as u32) as f32
    }
}

/// DirectWrite's script properties flags by ISO 15924 code, from the reference dwrite.dll's script table:
/// 1 restrict caret to clusters, 2 uses word dividers, 4 discrete writing, 8 block writing, 16 distributed
/// within cluster, 32 connected writing, 64 cursive writing.
static SCRIPT_FLAGS: &[([u8; 4], u8)] = &[(*b"Zzzz", 0), (*b"Zyyy", 6), (*b"Zinh", 1), (*b"Arab", 98), (*b"Armn", 6), (*b"Avst", 6), (*b"Bali", 1), (*b"Bamu", 6), (*b"Batk", 6), (*b"Beng", 35), (*b"Bopo", 12), (*b"Brah", 6), (*b"Brai", 6), (*b"Bugi", 6), (*b"Buhd", 4), (*b"Cans", 6), (*b"Cari", 4), (*b"Cham", 7), (*b"Cher", 6), (*b"Copt", 6), (*b"Xsux", 12), (*b"Cprt", 4), (*b"Cyrl", 6), (*b"Dsrt", 6), (*b"Deva", 35), (*b"Egyp", 13), (*b"Ethi", 6), (*b"Geor", 6), (*b"Glag", 6), (*b"Goth", 6), (*b"Grek", 6), (*b"Gujr", 7), (*b"Guru", 35), (*b"Hani", 12), (*b"Hang", 15), (*b"Hano", 4), (*b"Hebr", 7), (*b"Hira", 12), (*b"Armi", 6), (*b"Phli", 6), (*b"Prti", 6), (*b"Java", 5), (*b"Kthi", 35), (*b"Knda", 7), (*b"Kana", 12), (*b"Kali", 6), (*b"Khar", 5), (*b"Khmr", 21), (*b"Laoo", 21), (*b"Latn", 6), (*b"Lepc", 7), (*b"Limb", 7), (*b"Linb", 12), (*b"Lisu", 6), (*b"Lyci", 6), (*b"Lydi", 6), (*b"Mlym", 7), (*b"Mand", 98), (*b"Mtei", 7), (*b"Mong", 98), (*b"Mymr", 7), (*b"Talu", 7), (*b"Nkoo", 98), (*b"Ogam", 34), (*b"Olck", 6), (*b"Ital", 6), (*b"Xpeo", 14), (*b"Sarb", 6), (*b"Orkh", 6), (*b"Orya", 7), (*b"Osma", 6), (*b"Phag", 98), (*b"Phnx", 4), (*b"Rjng", 5), (*b"Runr", 4), (*b"Samr", 6), (*b"Saur", 7), (*b"Shaw", 6), (*b"Sinh", 7), (*b"Sund", 7), (*b"Sylo", 35), (*b"Syrc", 98), (*b"Tglg", 6), (*b"Tagb", 6), (*b"Tale", 6), (*b"Lana", 5), (*b"Tavt", 21), (*b"Taml", 7), (*b"Telu", 7), (*b"Thaa", 7), (*b"Thai", 21), (*b"Tibt", 7), (*b"Tfng", 7), (*b"Ugar", 12), (*b"Vaii", 6), (*b"Yiii", 12), (*b"Cakm", 7), (*b"Merc", 6), (*b"Mero", 14), (*b"Plrd", 5), (*b"Shrd", 7), (*b"Sora", 7), (*b"Takr", 7), (*b"Bass", 6), (*b"Aghb", 6), (*b"Dupl", 98), (*b"Elba", 6), (*b"Gran", 7), (*b"Khoj", 7), (*b"Sind", 7), (*b"Lina", 12), (*b"Mahj", 6), (*b"Mani", 98), (*b"Mend", 6), (*b"Modi", 35), (*b"Mroo", 6), (*b"Nbat", 6), (*b"Narb", 6), (*b"Perm", 6), (*b"Hmng", 7), (*b"Palm", 6), (*b"Pauc", 6), (*b"Phlp", 98), (*b"Sidd", 33), (*b"Tirh", 35), (*b"Wara", 6), (*b"Adlm", 34), (*b"Ahom", 6), (*b"Hluw", 14), (*b"Bhks", 35), (*b"Hatr", 6), (*b"Marc", 3), (*b"Mult", 3), (*b"Newa", 35), (*b"Hung", 6), (*b"Osge", 6), (*b"Sgnw", 6), (*b"Tang", 12), (*b"Gonm", 3), (*b"Nshu", 12), (*b"Soyo", 1), (*b"Zanb", 1), (*b"Dogr", 35), (*b"Gong", 35), (*b"Rohg", 98), (*b"Maka", 3), (*b"Medf", 6), (*b"Sogo", 2), (*b"Sogd", 98), (*b"Elym", 4), (*b"Hmnp", 3), (*b"Nand", 35), (*b"Wcho", 3), (*b"Chrs", 98), (*b"Diak", 3), (*b"Kits", 13), (*b"Yezi", 6), (*b"Cpmn", 12), (*b"Kawi", 5), (*b"Nagm", 6), (*b"Ougr", 98), (*b"Tnsa", 6), (*b"Toto", 6), (*b"Vith", 6)];

/// The script properties flags of `ch`'s own script: native looks a letter up by its character alone, so a
/// Common character (a digit, an emoji) is Common's and an Inherited one (a variation selector) Inherited's,
/// whatever its run (r25 30422: a VS16 cluster on its own keeps its width on a compressed line). A decimal
/// digit or currency sign is Common's whatever its script, and the tatweel takes no letter opportunity (VM:
/// Arabic, Extended Arabic, Devanagari, Bengali, Gurmukhi, N'Ko, Mongolian and Thai digits, '؋', '﷼', '৲' and
/// '৳' compress by em/32 and expand by em/8 per edge as '5' does; '٪', '؉', '؆', '۞', '৴', '᠆' and 'ـ' keep their
/// width).
fn script_flags(ch: char) -> u8 {
    use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};
    use unicode_script::UnicodeScript;
    let code: &[u8] = match ch.general_category() {
        GeneralCategory::DecimalNumber | GeneralCategory::CurrencySymbol => b"Zyyy",
        _ if ch == '\u{640}' => b"Arab",
        _ => ch.script().short_name().as_bytes(),
    };
    SCRIPT_FLAGS.iter().find(|(iso, _)| iso.as_slice() == code).map_or(6, |&(_, f)| f)
}

/// Which glyphs of a visible run are blanks (space opportunities). Maps UTF-16 units to glyphs
/// via the cluster map; assumes BMP text (1 unit per char), which holds for the scenes here.
fn blank_glyphs(run: &GlyphRun) -> Vec<bool> {
    glyph_chars(run).iter().map(|c| c.is_some_and(char::is_whitespace)).collect()
}

/// A Khmer cluster's spacing glyphs each take an opportunity of their own, ordered within the cluster: a later glyph's
/// place in it, `None` for a glyph that takes none (VM r45 45291: in 'មែ' the pre-base vowel takes both edges and the
/// consonant after it its leading edge; r44 44402: a dotted circle and its vowel sign alike).
fn glyph_sub(run: &GlyphRun, g: usize) -> Option<usize> {
    let start = run.clusters.iter().map(|&c| c as usize).filter(|&c| c <= g).max().unwrap_or(0);
    if start == g {
        return Some(0);
    }
    (khmer_cluster(run, g) && run.advances[g] != 0.0).then_some(g - start)
}

/// Whether glyph `g`'s cluster starts with a Khmer character.
fn khmer_cluster(run: &GlyphRun, g: usize) -> bool {
    let start = run.clusters.iter().map(|&c| c as usize).filter(|&c| c <= g).max().unwrap_or(0);
    run.clusters
        .iter()
        .position(|&c| c as usize == start)
        .and_then(|u| char::decode_utf16(run.text.encode_utf16().skip(u)).next()?.ok())
        .is_some_and(|ch| unicode_script::UnicodeScript::script(&ch) == unicode_script::Script::Khmer)
}

/// The UTF-16 text position of the cluster holding glyph `g`: the first unit whose cluster starts at or before it.
fn cluster_unit(run: &GlyphRun, g: usize) -> u32 {
    let start = run.clusters.iter().map(|&c| c as usize).filter(|&c| c <= g).max().unwrap_or(0);
    run.text_pos + run.clusters.iter().position(|&c| c as usize == start).unwrap_or(0) as u32
}

/// Each glyph's character: the first character of the cluster it starts (`None` for a later glyph of a
/// cluster). Maps UTF-16 units to characters assuming BMP text, as `blank_glyphs` always has.
fn glyph_chars(run: &GlyphRun) -> Vec<Option<char>> {
    let chars: Vec<char> = run.text.chars().collect();
    let mut out = vec![None; run.glyphs.len()];
    let mut seen = vec![false; run.glyphs.len()];
    for (u, &g) in run.clusters.iter().enumerate() {
        let g = g as usize;
        if g < out.len() && !seen[g] {
            seen[g] = true;
            out[g] = chars.get(u).copied();
        }
    }
    out
}

/// Expand a wrapped line's visible glyphs so the content fills `layout_width`, reproducing
/// DirectWrite justified alignment. `runs` is the line's runs in draw order (visible content
/// runs followed by the trailing-whitespace run). Does nothing unless `align == 3` and not `skip`
/// (the caller's trimmed or non-justified last line). Returns the new `(visible_width, right_edge_including_trailing)`
/// when it justified, so the caller can keep its metrics, else `None`.
/// `space_em(text_pos)` is the design advance of the space glyph, in ems, of the face a run at `text_pos` uses.
/// `kashida(text_pos)` is that face's tatweel glyph and its design advance in ems, when it has one.
#[allow(clippy::too_many_arguments)]
pub fn justify_line(all: &mut [Run], visible_runs: usize, objects: &[(u32, String, f32, bool)], align: u8, skip: bool, layout_width: f32, gdi_ppd: Option<f32>, vertical: bool, space_em: &dyn Fn(u32) -> f32, kashida: &dyn Fn(u32) -> Option<(u16, f32)>, joining_context: Option<&dyn Fn(u32) -> (u32, u8)>) -> Option<(f32, f32)> {
    if align != 3 || skip {
        return None;
    }
    // An inline object on the line justifies as the character it stands for, a one-glyph run of its width at the em
    // there (`objects`, in the line's object order: UTF-16 start, text, em, right-to-left): it takes that character's
    // opportunities and counts in the line's natural width and its ends (VM: an object over the Tamil vowel sign of
    // 'உரை' ends a justified line, moves right by em/8 and leaves the 'ர' before it both edges; r45 45528: one over an
    // Arabic alef takes nothing).
    let mut stand_ins: Vec<GlyphRun> = all
        .iter()
        .filter_map(|r| if let Run::Inline(o) = r { Some(o) } else { None })
        .zip(objects)
        .map(|(o, (pos, t, em, rtl))| GlyphRun {
            x: o.x, left: o.x, y: o.y, top: 0.0, level: *rtl as u8, glyphs: vec![0], advances: vec![o.width], offsets: vec![(0.0, 0.0)],
            clusters: vec![0; t.encode_utf16().count().max(1)], text_pos: *pos, text: t.clone(), font_asc: 0.0, font_height: 0.0, em: *em,
            orient: 0, vhalf: 0.0, effect: 0,
        })
        .collect();
    let all_visible = visible_runs >= all.len();
    let (mut runs, mut stand_in, mut visible_count): (Vec<&mut GlyphRun>, Vec<bool>, usize) = (Vec::new(), Vec::new(), 0);
    let mut next_stand_in = stand_ins.iter_mut();
    for (i, r) in all.iter_mut().enumerate() {
        match r {
            Run::Glyph(g) => {
                runs.push(g);
                stand_in.push(false);
            }
            Run::Inline(_) => {
                if let Some(g) = next_stand_in.next() {
                    runs.push(g);
                    stand_in.push(true);
                }
            }
        }
        if i + 1 == visible_runs {
            visible_count = runs.len();
        }
    }
    if all_visible {
        visible_count = runs.len();
    }
    let visible_glyph_runs = visible_count;
    // The line's visible runs are justified; its trailing whitespace is not (DirectWrite leaves it at natural width,
    // past the fill). A leading space is justified with the rest, also where a right-to-left paragraph draws it at
    // the line's visual end (VM: ' lead' in a right-to-left paragraph compresses its space by half).
    if !runs[..visible_glyph_runs].iter().any(|r| r.text.chars().any(|c| !c.is_whitespace())) {
        return None;
    }
    let visible: Vec<usize> = (0..visible_glyph_runs).collect();

    // Build the opportunity list over visible glyphs in draw order.
    let mut opps: Vec<Opp> = Vec::new();
    // Only the text after the line's last tab is justified (the stretch before it is left alone; a line
    // ending in a tab justifies nothing).
    let after_tab = runs
        .iter()
        .filter_map(|r| r.text.encode_utf16().collect::<Vec<u16>>().iter().rposition(|&u| u == 0x09).map(|i| r.text_pos + i as u32 + 1))
        .max()
        .unwrap_or(0);
    for &ri in &visible {
        let blank = blank_glyphs(&runs[ri]);
        // Each run's opportunities scale with its own em (a per-range font size).
        let em = runs[ri].em;
        let run = &runs[ri];
        let chars = glyph_chars(run);
        for (g, &is_blank) in blank.iter().enumerate() {
            // Only a cluster's first glyph takes an opportunity: the rest of the cluster (a matra, a conjunct's
            // second glyph, an emoji ZWJ family's later glyphs) keeps its advance (r25 30513, 30627, 30858), but in
            // Khmer each spacing glyph does ([`glyph_sub`]), as the cluster's first character.
            let Some(sub) = glyph_sub(run, g) else { continue };
            let unit = cluster_unit(run, g);
            let u = (unit - run.text_pos) as usize;
            if unit < after_tab {
                continue;
            }
            // A letter expands only in a discrete-writing script: by em/4 per edge for block writing (or
            // distributed within its cluster without word dividers), else em/8; a connected script's letter
            // (Devanagari, Arabic) does not (VM r25 30139: 'नमस' keeps its advances on a justified line).
            let flags = chars[g].or_else(|| char::decode_utf16(run.text.encode_utf16().skip(u)).next().and_then(Result::ok)).map_or(6, script_flags);
            // A block-writing letter (or one distributed in its cluster without word dividers) also takes what
            // the maxima leave unfilled, as a space does (r25 30132: '日本語のテキスト' at em 0.70 fills its
            // 32-DIP line, 1.794 per letter edge).
            let block = flags & 8 != 0 || (flags & 16 != 0 && flags & 2 == 0);
            let letter = if flags & 4 == 0 {
                0.0
            } else if block {
                em * 0.25
            } else {
                em * 0.125
            };
            // Compression: a blank by half the face's design space advance up to em/4 (under GDI measuring too,
            // not the space's rounded width: r25 30966 compresses a Georgia space of 11 px by 5.068 DIPs, which
            // carries into the next letters), a discrete-script letter by em/32.
            opps.push(if is_blank {
                let half = em * space_em(run.text_pos) * 0.5;
                Opp { run: ri, glyph: g, unit, sub, per_edge: em * 0.5, compress: half.min(em * 0.25), lead: false, trail: true, priority: 2, residual: true, min: 0.0 }
            } else {
                let compress = if flags & 4 == 0 { 0.0 } else { em * 0.03125 };
                // A block letter shares the spaces' priority (r25 30193: '한국어 텍스' grows 1, 2, 2 / 1 / 2, 1 px,
                // the deficit split over letters and space in proportion to their maxima).
                let block = block && flags & 4 != 0;
                Opp { run: ri, glyph: g, unit, sub, per_edge: letter, compress, lead: true, trail: true, priority: if block { 2 } else { 3 }, residual: block, min: 0.0 }
            });
        }
        if !stand_in[ri] && joining_context.is_none() {
            kashida_opportunities(run, ri, &mut opps, kashida(run.text_pos).map(|(_, a)| a * em));
        }
    }
    if opps.is_empty() {
        return None;
    }
    // Native keeps the opportunities in logical order, so the pixel rounding below carries its error from one
    // character to the next in text order, not draw order (r25 30831: a left-to-right '12 3' inside a
    // right-to-left run grows 1, 1, 0 px, not 1, 0, 1).
    opps.sort_by_key(|o| (o.unit, o.sub));
    if let Some(context) = joining_context {
        let (mut best, mut winner, mut tatweel, mut prev, mut group) = (9u8, None, false, None, None);
        let commit = |winner: &mut Option<usize>, tatweel: bool, opps: &mut [Opp]| {
            if let Some(o) = winner.take().and_then(|i| opps.get_mut(i)) {
                if let Some((_, a)) = kashida(runs[o.run].text_pos) {
                    let ka = a * runs[o.run].em;
                    if ka > 0.0 {
                        (o.priority, o.per_edge, o.min, o.lead, o.trail, o.residual) =
                            (1, f32::MAX, if tatweel { 0.0 } else { ka }, false, true, false);
                    }
                }
            }
        };
        for i in 0..opps.len() {
            let (run, unit) = (opps[i].run, opps[i].unit);
            let (span, class) = context(unit);
            if group.is_some_and(|g| g != span) {
                commit(&mut winner, tatweel, &mut opps);
                best = 9;
                prev = None;
            }
            group = Some(span);
            if stand_in[run] {
                commit(&mut winner, tatweel, &mut opps);
                best = 9;
                prev = None;
                continue;
            }
            if class == 1 {
                commit(&mut winner, tatweel, &mut opps);
                best = 9;
            } else if class >= 7 && KASHIDA_RANK[class as usize] <= best {
                best = KASHIDA_RANK[class as usize];
                winner = if KASHIDA_BEFORE[class as usize] { prev } else { Some(i) };
                tatweel = class == 8;
            }
            prev = Some(i);
        }
        commit(&mut winner, tatweel, &mut opps);
    }
    // The outer margins of the line get no adjustment. Native anchors the line's visual ends: from the visually
    // first run's first glyph it clears the leading edge (trailing in a right-to-left run) of that glyph and of
    // every glyph logically before it (after, right-to-left); from the visually last run's last glyph, the
    // trailing edge (leading) of it and every glyph logically after it (before). A single-direction line loses
    // just its two end edges; a mixed one far more (VM: 'ab אב' in a right-to-left paragraph compresses
    // a by 2, b, א and ב by 1 and its space not at all).
    let ends = |last: bool| {
        let order: Vec<usize> = if last { visible.iter().rev().copied().collect() } else { visible.clone() };
        order.into_iter().find_map(|ri| {
            let r = &runs[ri];
            let rtl = r.level & 1 == 1;
            let nonzero = |&g: &usize| r.advances[g] != 0.0 && cluster_unit(r, g) >= after_tab;
            // The visually first glyph is a left-to-right run's first, a right-to-left run's last.
            let g = if rtl != last { (0..r.glyphs.len()).rev().find(nonzero) } else { (0..r.glyphs.len()).find(nonzero) }?;
            Some((rtl, (cluster_unit(r, g), glyph_sub(r, g).unwrap_or(0))))
        })
    };
    if let Some((rtl, u)) = ends(false) {
        for o in opps.iter_mut() {
            if !rtl && (o.unit, o.sub) <= u {
                o.lead = false;
            } else if rtl && (o.unit, o.sub) >= u {
                o.trail = false;
            }
        }
    }
    if let Some((rtl, u)) = ends(true) {
        for o in opps.iter_mut() {
            if rtl && (o.unit, o.sub) <= u {
                o.lead = false;
            } else if !rtl && (o.unit, o.sub) >= u {
                o.trail = false;
            }
        }
    }

    let natural: f32 = visible.iter().map(|&ri| runs[ri].advances.iter().sum::<f32>()).sum::<f32>();
    let mut deficit = layout_width - natural;
    if deficit.abs() <= (natural / opps.len() as f32) * f32::EPSILON {
        return None;
    }
    let mut adjust = vec![0.0f32; opps.len()];
    if deficit < 0.0 {
        // A line too long compresses: every opportunity shares one compression priority, each giving up to
        // its compression maximum in proportion, with no residual (VM r25 30591: Courier New letters, 27.33
        // DIP each, give up em/32 per edge on a NO_WRAP justified line far wider than its box).
        let max_c: Vec<f32> = opps.iter().map(|o| o.compress * (o.lead as u32 + o.trail as u32) as f32).collect();
        let total: f32 = max_c.iter().sum();
        if total <= 0.0 {
            return None;
        }
        let scale = (-deficit / total).min(1.0);
        for i in 0..opps.len() {
            adjust[i] = -max_c[i] * scale;
        }
    }

    // Distribute the deficit by priority (highest priority = lowest number first), each
    // opportunity taking up to its max; a lower priority absorbs what remains. All Latin maxes
    // are finite, so `GetJustifiedGlyphAdvanceAdjustments`'s infinite-max branch is unused.
    let max_adj: Vec<f32> = opps.iter().map(Opp::max_adjust).collect();
    let max_priority = (0..opps.len()).filter(|&i| max_adj[i] > 0.0).map(|i| opps[i].priority).max().unwrap_or(0);

    for p in 1..=max_priority {
        if deficit <= f32::EPSILON {
            break;
        }
        // An unbounded opportunity (a kashida) counts for an equal share of the deficit; one whose share falls
        // below its minimum takes nothing and leaves its share to the next priority.
        let at = |i: usize| opps[i].priority == p && max_adj[i] > 0.0;
        let n = (0..opps.len()).filter(|&i| at(i)).count();
        let finite: Vec<usize> = (0..opps.len()).filter(|&i| at(i) && max_adj[i] < f32::MAX).collect();
        let sum: f32 = finite.iter().map(|&i| max_adj[i]).sum();
        let total = (n - finite.len()) as f32 * (deficit / n.max(1) as f32) + sum;
        if total <= 0.0 {
            continue;
        }
        let use_full = deficit > total;
        let scale = deficit / total;
        let unbounded = if use_full { (deficit - sum) / (n - finite.len()) as f32 } else { deficit / n as f32 };
        for i in 0..opps.len() {
            if at(i) {
                let mut a = if max_adj[i] >= f32::MAX { unbounded } else { max_adj[i] };
                if !use_full {
                    a *= scale;
                }
                if opps[i].min > a {
                    a = 0.0;
                }
                deficit -= a;
                adjust[i] += a;
            }
        }
    }
    // Residual: anything still unfilled spreads equally per residual-capable edge (only spaces).
    if deficit > f32::EPSILON {
        let edges: u32 = opps.iter().filter(|o| o.residual).map(|o| o.lead as u32 + o.trail as u32).sum();
        if edges > 0 {
            let per = deficit / edges as f32;
            for (i, o) in opps.iter().enumerate() {
                if o.residual {
                    adjust[i] += per * (o.lead as u32 + o.trail as u32) as f32;
                }
            }
        }
    }

    // Apply: the advance grows by the whole adjustment; a leading edge also offsets the glyph
    // right by its leading share (half for a two-edge opportunity, all of it otherwise). Under a GDI
    // measuring mode (`gdi_ppd`) each adjustment snaps to whole device pixels (half up) with the rounding
    // error carried into the next, and a two-edge leading half snaps too (DirectWrite's
    // ApplyGlyphAdvanceAdjustments).
    let snap = |v: f32, ppd: f32| {
        let x = v * ppd;
        if x.abs() >= 8388608.0 {
            return v;
        }
        let r = x.round_ties_even();
        (if r - x == -0.5 { r + 1.0 } else { r }) / ppd
    };
    let natural_adv: Vec<Vec<f32>> = runs.iter().map(|r| r.advances.clone()).collect();
    // The line's glyphs in logical order (runs by text position), and which of them take an adjustment.
    let mut by_pos: Vec<usize> = (0..runs.len()).collect();
    by_pos.sort_by_key(|&r| runs[r].text_pos);
    let logical: Vec<(usize, usize)> = by_pos.iter().flat_map(|&r| (0..runs[r].glyphs.len()).map(move |g| (r, g))).collect();
    let adjusted: std::collections::HashSet<(usize, usize)> = opps.iter().zip(&adjust).filter(|&(_, &a)| a != 0.0).map(|(o, _)| (o.run, o.glyph)).collect();
    let mut carry = 0.0f32;
    for i in 0..opps.len() {
        let mut a = adjust[i];
        if a == 0.0 {
            continue;
        }
        if let Some(ppd) = gdi_ppd {
            let q = snap(a + carry, ppd);
            carry += a - q;
            a = q;
        }
        let o = &opps[i];
        let run = &mut runs[o.run];
        // An unrestricted cluster puts its trailing share on the last advancing glyph and moves
        // the zero-advance marks after it. Restricted-caret clusters keep the share at their final
        // glyph; Khmer clusters give each spacing glyph its own opportunity.
        let restricted = glyph_chars(run).get(o.glyph).and_then(|&ch| ch).is_some_and(|ch| script_flags(ch) & 1 != 0);
        let last = if !restricted && o.sub == 0 && !khmer_cluster(run, o.glyph) {
            let end = run.clusters.iter().map(|&c| c as usize).filter(|&c| c > o.glyph).min().unwrap_or(run.glyphs.len());
            (o.glyph..end).rev().find(|&g| natural_adv[o.run][g] != 0.0).unwrap_or(o.glyph)
        } else if run.level & 1 == 0 && o.sub == 0 && !khmer_cluster(run, o.glyph) {
            run.clusters.iter().map(|&c| c as usize).filter(|&c| c > o.glyph).min().unwrap_or(run.glyphs.len()) - 1
        } else {
            o.glyph
        };
        let mut trail = a;
        let mut lead = 0.0;
        if o.lead {
            lead = match (o.trail, gdi_ppd) {
                // A two-edge terminal cluster ending in a zero-advance mark gives an exact
                // half-pixel tie to its trailing mark. Internal clusters round the lead upward.
                (true, Some(ppd)) if last != o.glyph && last + 1 == run.glyphs.len() && natural_adv[o.run][last] == 0.0 => {
                    let half = a * 0.5;
                    let px = half * ppd;
                    if px.abs() >= 8388608.0 { half } else { px.round_ties_even() / ppd }
                }
                (true, Some(ppd)) => snap(a * 0.5, ppd),
                (true, None) => a * 0.5,
                (false, _) => a,
            };
            run.offsets[o.glyph].0 += lead;
            trail -= lead;
        }
        // A bottom-to-top column's upright glyph hangs from the pen less its own vertical advance, not the grown one
        // ([`crate::text`]'s sideways placement), so its offset back along the column is the trailing share: what sits
        // below it is its leading share (DirectWrite's glyph origins of r50 51015: Segoe UI Emoji's heart at em 41.8
        // ending a justified bottom-to-top GDI-classic column, grown 6 px, hangs 14 px above the pen, not 20).
        if vertical && run.level & 1 == 1 && super::upright_at(&run.text, 0) {
            run.offsets[o.glyph].0 -= lead + trail;
        }
        if last == o.glyph {
            run.advances[o.glyph] += a;
        } else {
            run.advances[o.glyph] += lead;
            // Under natural measuring a zero-advance last glyph (a mark) takes no compression; its trailing share is dropped
            // (VM r49 50133: a Telugu vowel sign on its dotted circle keeps its zero advance in a compressed no-wrap line,
            // which comes out the share wider). A GDI layout's whole-pixel share still moves what follows (r45 45618: a
            // Sinhala vowel sign's pixel lands on the next dotted circle, drawn as it is here).
            // ponytail: where native puts a GDI share is unprobed; it draws alike either way.
            if !(trail < 0.0 && natural_adv[o.run][last] == 0.0 && gdi_ppd.is_none()) {
                run.advances[last] += trail;
            }
            if restricted {
                continue;
            }
        }
        // The zero-advance glyphs logically after it with no adjustment of their own (marks) stay on it: each moves
        // back by its trailing share, across runs too (VM: 'm' + four U+06E5 + 'm' justified, the small waws'
        // offsets go from -5.010 to -4.385 compressed and -7.510 expanded as the first 'm' gives 0.625 or takes 2.5).
        let k = logical.iter().position(|&p| p == (o.run, last)).map_or(logical.len(), |k| k + 1);
        for &(r, g) in logical[k..].iter().take_while(|&&(r, g)| natural_adv[r][g] == 0.0 && !adjusted.contains(&(r, g))) {
            runs[r].offsets[g].0 -= trail;
        }
    }

    for (ri, ((r, nat), _)) in runs.iter_mut().zip(&natural_adv).zip(&stand_in).enumerate().filter(|(_, (_, s))| !**s) {
        if let Some((glyph, ka)) = kashida(r.text_pos) {
            let targets: Vec<usize> = opps.iter().filter(|o| o.run == ri && o.priority == 1).map(|o| o.glyph).collect();
            insert_kashidas(r, nat, glyph, ka * r.em, &targets);
        }
    }

    // Lay the runs out again from the line start in draw order: the expanded content, then the trailing runs.
    let new_vis: f32 = visible.iter().map(|&ri| runs[ri].advances.iter().sum::<f32>()).sum::<f32>();
    drop(runs);
    // An object sits in its stand-in's advance, moved by its leading share along the run's direction.
    let mut pen = 0.0f32;
    let mut placed = stand_ins.iter();
    for r in all.iter_mut() {
        match r {
            Run::Glyph(run) => {
                let w: f32 = run.advances.iter().sum();
                run.x = if run.level & 1 == 1 { pen + w } else { pen };
                run.left = pen;
                pen += w;
            }
            Run::Inline(o) => {
                let (adv, lead) = placed.next().map_or((o.width, 0.0), |g| (g.advances[0], g.offsets[0].0));
                o.x = if o.rtl { pen + adv - lead - o.width } else { pen + lead };
                o.cell = [o.x - pen, adv];
                pen += adv;
            }
        }
    }
    Some((new_vis, pen))
}


/// The Arabic shaping engine's justification class of a character in U+0600..U+077F by its joining form
/// (isolated, initial, medial, final), one hex digit per character: 7 normal, 8 kashida (tatweel), 9 alef,
/// 10 ha, 11 ra, 12 ba, 13 bara, 14 seen, 15 seen medial; 0 none. Read from the reference shaping engine's table.
static KASHIDA_CLASS: [&str; 4] = [
    "000000000000000000000000000000000000000000000000000000000000000080000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
    "000000000000000000000000000000000000000000000000000eeee000000000800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000eeeee0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ee000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000e0000000000000000e000000000000000000",
    "00000000000000000000000000000000000000c0c0cc7770000ffff777700000877777c700c00000000000000000000000000000000000c700000000ccccccccc7777777000000000000000000fffff77777777777777777000007777ccccc77070000000000ccc0cc0000000000000000000000000000000000000000ff700000000000000000000077700000777707777777770707000000000000000000000000000000000000ccccccc77000f7777777777777700f000000000000000000",
    "000000000000000000000000000000000799b9d99a99777aadd777777bb000008bb9977abdd000000000000000000000000000000000009b099909bb9999999997777777aaaaaaaa7ddddddddd000007bbbbbbbbb999999999999999977777a7aaaabbbbbbbbdddbdd770000000000000000000000000000000000000077b000000000000000000090777777b7777777777777777777700000000000000000000000000000000000777777770aab000077777777777bb7000000000000000000",
];

/// Unicode joining types of U+0600..U+077F: D dual, R right, T transparent, U none (ArabicShaping.txt).
static JOINING: &str = "UUUUUUUUUUUUUUUUTTTTTTTTTTTUTUUUDURRRRDRDRDDDDDRRRRDDDDDDDDDDDDDDDDDDDDDRDDTTTTTTTTTTTTTTTTTTTTTUUUUUUUUUUUUUUDDTRRRURRRDDDDDDDDDDDDDDDDRRRRRRRRRRRRRRRRRRDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDRDDRRRRRRRRRDRDRDDRRURTTTTTTTUUTTTTTTUUTTUTTTTRRUUUUUUUUUUDDDUUDUUUUUUUUUUUUUUUTRTDDDRRRRRDDDDRDDDDDDDDDRDRDRDDRTTTTTTTTTTTTTTTTTTTTTTTTTTTUURDDDDDDDDDDDRRRDDDDDDDDDDDDDDDRRDDDDRDRRDDDRRDDDDDD";

/// A kashida class's rank among a word's candidates (lower wins, a later glyph winning a tie).
const KASHIDA_RANK: [u8; 16] = [9, 9, 9, 9, 9, 9, 9, 7, 1, 4, 3, 6, 8, 5, 2, 2];
/// Classes that put their kashida on the glyph before them (the connection into the letter).
const KASHIDA_BEFORE: [bool; 16] = [false, false, false, false, false, false, false, true, false, true, true, true, true, true, false, false];

/// Each glyph's justification class in an Arabic run: its cluster's first character, by that character's joining
/// form in the run (outside U+0600..U+077F a space is a blank, 1, and anything else 0).
fn kashida_classes(run: &GlyphRun) -> Vec<u8> {
    let chars: Vec<char> = run.text.chars().collect();
    glyph_chars(run).iter().enumerate().map(|(g, c)| c.map_or(0, |_| {
        let u = run.clusters.iter().position(|&x| x as usize == g).unwrap_or(0);
        kashida_char_class(&chars, u.min(chars.len().saturating_sub(1)))
    })).collect()
}

pub(super) fn kashida_char_class(chars: &[char], i: usize) -> u8 {
    let c = chars[i];
    let Some(k) = (c as u32).checked_sub(0x600).filter(|&k| k < 384) else { return if c == ' ' { 1 } else { 0 } };
    let jt = |c: char| (c as u32).checked_sub(0x600).filter(|&j| j < 384).map_or(if c == '\u{200D}' { 'C' } else { 'U' }, |j| JOINING.as_bytes()[j as usize] as char);
    let joins_next = |t: char| matches!(t, 'D' | 'C');
    let joins_prev = |t: char| matches!(t, 'D' | 'R' | 'C');
    let t = jt(c);
    let prev = chars[..i].iter().rev().map(|&p| jt(p)).find(|&p| p != 'T');
    let next = chars[i + 1..].iter().map(|&n| jt(n)).find(|&n| n != 'T');
    let (before, after) = (joins_prev(t) && prev.is_some_and(joins_next), joins_next(t) && next.is_some_and(joins_prev));
    let form = match (before, after) {
        (false, false) => 0,
        (false, true) => 1,
        (true, true) => 2,
        (true, false) => 3,
    };
    u8::from_str_radix(&KASHIDA_CLASS[form][k as usize..k as usize + 1], 16).unwrap_or(0)
}

/// DirectWrite's kashida opportunities in an Arabic run: in each word (up to a blank or the run's end) the glyph of
/// the best-ranked kashida class, or the glyph before it for a class that connects into its letter, takes an
/// unbounded priority-1 expansion on its trailing edge, at least one tatweel (`ka`, DIPs) wide unless it is a
/// tatweel itself (VM r25 30333: Segoe UI Light 'مرحبا' justified in a narrow box).
fn kashida_opportunities(run: &GlyphRun, ri: usize, opps: &mut [Opp], ka: Option<f32>) {
    let Some(ka) = ka.filter(|&k| k > 0.0) else { return };
    if !run.text.chars().any(|c| ('\u{600}'..='\u{77F}').contains(&c)) {
        return;
    }
    let classes = kashida_classes(run);
    let (mut best, mut winner, mut tatweel, mut prev) = (9u8, None, false, None);
    let commit = |winner: &mut Option<usize>, tatweel: bool, opps: &mut [Opp]| {
        if let Some(o) = winner.take().and_then(|g| opps.iter_mut().find(|o| o.run == ri && o.glyph == g)) {
            (o.priority, o.per_edge, o.min, o.lead, o.trail, o.residual) = (1, f32::MAX, if tatweel { 0.0 } else { ka }, false, true, false);
        }
    };
    for (g, &c) in classes.iter().enumerate() {
        if !run.clusters.iter().any(|&x| x as usize == g) {
            continue;
        }
        if c == 1 {
            commit(&mut winner, tatweel, opps);
            best = 9;
        } else if c >= 7 && KASHIDA_RANK[c as usize] <= best {
            best = KASHIDA_RANK[c as usize];
            winner = if KASHIDA_BEFORE[c as usize] { prev } else { Some(g) };
            tatweel = c == 8;
        }
        prev = Some(g);
    }
    commit(&mut winner, tatweel, opps);
}

/// DirectWrite's justified glyphs: a glyph whose advance grew by `gap` (against `natural`) and that takes kashidas,
/// itself or for the letter after it, is followed by ceil(gap / `ka`) zero-advance tatweels (`glyph`, its cluster's)
/// stepping back over the gap: offsets −gap, −gap + ka, … and −ka last, at the glyph's own ascender offset.
fn insert_kashidas(run: &mut GlyphRun, natural: &[f32], glyph: u16, ka: f32, targets: &[usize]) {
    if ka <= 0.0 || !run.text.chars().any(|c| ('\u{600}'..='\u{77F}').contains(&c)) {
        return;
    }
    let counts: Vec<usize> = (0..run.glyphs.len())
        .map(|i| {
            let gap = run.advances[i] - natural.get(i).copied().unwrap_or(run.advances[i]);
            if gap <= 0.0 || !targets.contains(&i) {
                return 0;
            }
            (gap / ka).ceil() as usize
        })
        .collect();
    if counts.iter().all(|&c| c == 0) {
        return;
    }
    let (mut glyphs, mut advances, mut offsets, mut shift) = (Vec::new(), Vec::new(), Vec::new(), vec![0u16; run.glyphs.len()]);
    let mut added = 0u16;
    for i in 0..run.glyphs.len() {
        shift[i] = added;
        glyphs.push(run.glyphs[i]);
        advances.push(run.advances[i]);
        offsets.push(run.offsets[i]);
        let gap = run.advances[i] - natural[i];
        for j in 0..counts[i] {
            glyphs.push(glyph);
            advances.push(0.0);
            offsets.push((if j + 1 == counts[i] { -ka } else { -gap + j as f32 * ka }, run.offsets[i].1));
        }
        added += counts[i] as u16;
    }
    for c in run.clusters.iter_mut() {
        *c += shift[*c as usize];
    }
    (run.glyphs, run.advances, run.offsets) = (glyphs, advances, offsets);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// VM r25 30333 (Segoe UI Light 'مر' on a justified GDI-classic line 38.04 DIPs wide, em 27.4): the reh connects
    /// into the meem, so the meem widens by the whole 15 DIPs and four tatweels (308 units, 4.12 DIPs each) follow
    /// it, stepping back over the gap.
    #[test]
    fn an_arabic_word_justifies_with_kashidas() {
        let run = GlyphRun {
            x: 0.0, left: 0.0, y: 0.0, top: 0.0, level: 1, glyphs: vec![2827, 2775], advances: vec![14.0, 9.0], offsets: vec![(0.0, 0.0); 2],
            clusters: vec![0, 1], text_pos: 0, text: "\u{645}\u{631}".into(), font_asc: 0.0, font_height: 0.0, em: 27.398891,
            orient: 0, vhalf: 0.0, effect: 0,
        };
        let mut runs = vec![Run::Glyph(run)];
        let kashida = |_: u32| Some((3386u16, 308.0 / 2048.0));
        justify_line(&mut runs, 1, &[], 3, false, 38.041176, Some(1.0), false, &|_| 0.25, &kashida, None).expect("justified");
        let Run::Glyph(r) = &runs[0] else { unreachable!() };
        assert_eq!(r.glyphs, [2827, 3386, 3386, 3386, 3386, 2775]);
        assert_eq!(r.advances, [29.0, 0.0, 0.0, 0.0, 0.0, 9.0]);
        let offs: Vec<f32> = r.offsets.iter().map(|o| (o.0 * 1e4).round() / 1e4).collect();
        assert_eq!(offs, [0.0, -15.0, -10.8795, -6.7589, -4.1205, 0.0]);
        assert_eq!(r.clusters, [0, 5]);
    }
}
