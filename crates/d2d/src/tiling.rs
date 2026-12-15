//! Direct2D's per-draw tiling. The image context renders a draw tile by tile: one tile is the draw's whole visible
//! rect while each of the draw's intermediates fits what a tile of that size may allocate ([`limit`]); a tile that does
//! not fit is split in two and each half renders the whole draw for its part of the output ([`split`]).

use core::cell::Cell;

/// The longest side any intermediate may take: the device's largest texture, held to 4096.
const MAX_SIDE: u32 = 4096;
/// A tile over `AREA_SIDE`² pixels takes the rendering tile itself as its limit.
const AREA_SIDE: u64 = 128;

thread_local! {
    /// The rendering tile (`SetRenderingControls`) of the draw in progress; 1024 x 1024 by default.
    pub(crate) static RENDER_TILE: Cell<[u32; 2]> = const { Cell::new([1024, 1024]) };
    /// The device rect of the bounded intermediate a command list drawn off the fast path replays into, while it
    /// replays; `None` otherwise.
    pub(crate) static LIST_FRAME: Cell<Option<[i32; 4]>> = const { Cell::new(None) };
}

/// The side of the square power-of-two texture Direct2D allocates an intermediate over the tile `t` in.
pub(crate) fn pow2_side(t: [i32; 4]) -> i64 {
    1 << (bound_pow2((t[2] - t[0]).max(t[3] - t[1]).max(0) as u32) - 1)
}

/// The exponent of the power of two at or above `x`, plus one (1 for `x <= 1`).
fn bound_pow2(x: u32) -> u32 {
    if x <= 1 { 1 } else { 33 - (x - 1).leading_zeros() }
}

/// The largest intermediate a tile renders in one go under the rendering tile `rt`, per axis. `whole`: the tile is
/// drawn whole whatever it holds, as when no split shrinks its largest intermediate.
pub(crate) fn limit(tile: [i32; 4], rt: [u32; 2], whole: bool) -> [u32; 2] {
    let rt = rt.map(|v| v.min(MAX_SIDE));
    let (w, h) = (tile[2].wrapping_sub(tile[0]) as u32, tile[3].wrapping_sub(tile[1]) as u32);
    // An empty tile draws nothing; Direct2D never forms one.
    if whole || w.max(h) <= 16 || w.min(h) == 0 {
        return [MAX_SIDE; 2];
    }
    let area = (w as u64 * h as u64).min(u32::MAX as u64);
    if area > AREA_SIDE * AREA_SIDE {
        return rt;
    }
    let p = rt.map(|v| 1u32 << (bound_pow2(v) - 1));
    let k = bound_pow2((AREA_SIDE * AREA_SIDE / area) as u32);
    if k <= 1 {
        return p;
    }
    let s = (k - 1) >> 1;
    p.map(|v| (v << s).min(MAX_SIDE))
}

/// A tile's two halves along x (`along_x`) or y, split at the floored middle, the half nearer the origin first.
fn halves(t: [i32; 4], along_x: bool) -> [[i32; 4]; 2] {
    if along_x {
        let m = t[0] + ((t[2] - t[0]) as u32 >> 1) as i32;
        [[t[0], t[1], m, t[3]], [m, t[1], t[2], t[3]]]
    } else {
        let m = t[1] + ((t[3] - t[1]) as u32 >> 1) as i32;
        [[t[0], t[1], t[2], m], [t[0], m, t[2], t[3]]]
    }
}

/// The tiles Direct2D renders a draw over `tile` in, in render order. `largest(t)` is the draw's largest intermediate
/// over the tile `t`, per axis (`[0, 0]` when it allocates none).
///
/// A tile that does not fit splits its longer side (x on a square). When both its sides pass 16 px it also weighs the
/// split of its shorter side: the split with more halves that fit wins, then the one whose largest intermediate has the
/// shorter longest side. A tie that neither split shrinks renders the tile whole. The halves render second first (the
/// tiles are a stack).
// ponytail: an extend-mode border's own cut and the draw failure of a tile that cannot split are not modeled; such a
// tile renders whole. The largest intermediate's area is taken as its sides' product.
pub(crate) fn split(tile: [i32; 4], rt: [u32; 2], mut largest: impl FnMut([i32; 4]) -> [u32; 2]) -> Vec<[i32; 4]> {
    let mut out = Vec::new();
    let mut stack = vec![(tile, false)];
    while let Some((t, whole)) = stack.pop() {
        let l = largest(t);
        let max = limit(t, rt, whole);
        let fits = |l: [u32; 2], max: [u32; 2]| l[0] <= max[0] && l[1] <= max[1];
        if fits(l, max) {
            out.push(t);
            continue;
        }
        let (w, h) = ((t[2] - t[0]) as u32, (t[3] - t[1]) as u32);
        let (short, long) = (w.min(h), w.max(h));
        if long <= 16 || short == 0 {
            out.push(t);
            continue;
        }
        let first = halves(t, w >= h);
        let pick = if short > 16 {
            let second = halves(t, w < h);
            // Each split's count of halves that fit, and the side and area of its larger half's largest intermediate.
            let mut weigh = |p: [[i32; 4]; 2]| {
                let ls = p.map(&mut largest);
                let n = (0..2).filter(|&i| fits(ls[i], limit(p[i], rt, whole))).count();
                let big = if ls[1][0].max(ls[1][1]) >= ls[0][0].max(ls[0][1]) { ls[1] } else { ls[0] };
                (n, big[0].max(big[1]), big[0] as u64 * big[1] as u64)
            };
            let ((n0, s0, a0), (n1, s1, a1)) = (weigh(first), weigh(second));
            if n0 != n1 {
                if n0 > n1 { first } else { second }
            } else if !whole && s0.min(s1) >= l[0].max(l[1]) && a0.min(a1) >= l[0] as u64 * l[1] as u64 {
                stack.push((t, true));
                continue;
            } else if s0 <= s1 {
                first
            } else {
                second
            }
        } else {
            first
        };
        stack.push((pick[0], whole));
        stack.push((pick[1], whole));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_from_rendering_tile() {
        assert_eq!(bound_pow2(1), 1);
        assert_eq!(bound_pow2(2), 2);
        assert_eq!(bound_pow2(341), 10);
        assert_eq!(bound_pow2(1024), 11);
        assert_eq!(pow2_side([31, 104, 32, 128]), 32);
        assert_eq!(pow2_side([0, 0, 1, 1]), 1);
        // A 1 x 48 tile under a 1 x 1 rendering tile: 16 a side; its 1 x 24 halves 32.
        assert_eq!(limit([31, 80, 32, 128], [1, 1], false), [16, 16]);
        assert_eq!(limit([31, 104, 32, 128], [1, 1], false), [32, 32]);
        // At most 16 a side, or drawn whole: the largest texture.
        assert_eq!(limit([0, 0, 16, 16], [1, 1], false), [4096, 4096]);
        assert_eq!(limit([0, 0, 400, 400], [1, 1], true), [4096, 4096]);
        assert_eq!(limit([0, 0, 0, 40], [1, 1], false), [4096, 4096]);
        // Over 128² pixels: the rendering tile, held to 4096.
        assert_eq!(limit([0, 0, 200, 200], [1024, 1024], false), [1024, 1024]);
        assert_eq!(limit([0, 0, 200, 200], [9000, 37], false), [4096, 37]);
    }

    #[test]
    fn split_render_order() {
        // r27 32653: an HQ DrawBitmap's 1 x 48 visible column, its intermediate the tile itself, renders as two 24-row
        // tiles, the lower first.
        let size = |t: [i32; 4]| [(t[2] - t[0]) as u32, (t[3] - t[1]) as u32];
        assert_eq!(split([31, 80, 32, 128], [1, 1], size), vec![[31, 104, 32, 128], [31, 80, 32, 104]]);
        // Under the default rendering tile nothing splits.
        assert_eq!(split([0, 0, 300, 200], [1024, 1024], size), vec![[0, 0, 300, 200]]);
        // An intermediate no split shrinks: the tile renders whole.
        assert_eq!(split([0, 0, 40, 40], [1, 1], |_| [100, 100]), vec![[0, 0, 40, 40]]);
    }
}
