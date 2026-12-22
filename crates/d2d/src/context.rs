//! Phase 1A device context: the state machine shared by every render target. It owns the draw
//! state, the error/tag latch, the push/pop stack and the target, and forwards the in-scope draws
//! (Clear, FillRectangle, FillGeometry on line figures) to `crate::pixels`. Everything here follows
//! the method table, error/tag model and layer push/pop rules.

use crate::bitmap::{self, Bitmap, Composite};
use crate::brush::{self, Brush};
use crate::command::{CommandList, ListInner, RasterCmd, RecCmd, TextFg};
use crate::pixels::{premultiply, Aa, Blend, FillMode, Target};
use crate::resource::{Domain, SolidColorBrush};
use crate::state::*;
use d2d_types::abi::{D2D1_ALPHA_MODE_IGNORE, D2D1_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT_B8G8R8A8_UNORM};
use d2d_types::contracts::{ImageDesc, PixelBuffer};
use std::cell::RefCell;
use std::rc::Rc;
use windows_core::HRESULT;

// 3×2 affine `[m11,m12,m21,m22,dx,dy]` in f64; `compose(a,b)` applies b then a. Coordinates are
// cast f32→f64→transform→f32 exactly as the rasterizer expects device-space input.
type Mat = [f64; 6];
/// The one-segment open figure `DrawLine` strokes when it is not a rectangle fill.
pub(crate) fn line_geometry(p0: [f32; 2], p1: [f32; 2]) -> crate::geometry::Geometry {
    use crate::geometry::{Figure, FillMode, Geometry, Segment};
    Geometry::Path {
        fill: FillMode::Alternate,
        figures: vec![Figure { start: p0, filled: false, closed: false, segments: vec![Segment::Line(p1)], seg_flags: Vec::new() }],
    }
}

pub(crate) fn apply(m: &Mat, x: f32, y: f32) -> [f32; 2] {
    let (x, y) = (x as f64, y as f64);
    [(m[0] * x + m[2] * y + m[4]) as f32, (m[1] * x + m[3] * y + m[5]) as f32]
}
/// A mesh vertex through `MILMatrix3x2::GetTransformFunction`'s point transform, as
/// `MeshRealization::SendGeometry` applies it: f32, with native's specialisations — identity,
/// translation only, translate-or-scale (no cross terms, so an infinite x never reaches y as `0·inf`),
/// else the general `(y·m21 + x·m11) + dx`.
fn transform_mesh_point(m: &Mat, x: f32, y: f32) -> [f32; 2] {
    let f: [f32; 6] = m.map(|v| v as f32);
    if f[0] == 1.0 && f[1] == 0.0 && f[2] == 0.0 && f[3] == 1.0 {
        if f[4] == 0.0 && f[5] == 0.0 {
            return [x, y];
        }
        return [x + f[4], y + f[5]];
    }
    if f[1] == 0.0 && f[2] == 0.0 {
        return [x * f[0] + f[4], y * f[3] + f[5]];
    }
    [(y * f[2] + x * f[0]) + f[4], (y * f[3] + x * f[1]) + f[5]]
}
fn compose(a: &Mat, b: &Mat) -> Mat {
    [
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    ]
}

/// d2d1's device→texcoord map of a DrawImage'd bitmap, its VS rows `(x·t0 + y·t2) + t4` (bit-exact to
/// the traced vertex attributes): device→DIP by the inverse DPI scale `inv` (`96·(1/dpi)`, see
/// [`DeviceContext::image_dip`]), then the unit-image→DIP matrix (bitmap size folded in first, the
/// origin `o` subtracted from the translation) inverted with one reciprocal determinant. At dpi 120 a
/// 7-wide bitmap's u row is fl(1/7)·fl(96·fl(1/120)), not the product's inverse (npd120 VS JIT, l88).
fn image_texmap(world: [f32; 6], pd: [f32; 2], inv: (f32, f32), dims: [f32; 2], o: [f32; 2]) -> [f32; 6] {
    let (dx, dy) = inv;
    let (a, b, c, d) = (world[0] * dims[0], world[1] * dims[0], world[2] * dims[1], world[3] * dims[1]);
    let (e, f) = (pd[0] - o[0] * dx, pd[1] - o[1] * dy);
    let i = 1.0 / (a * d - b * c);
    [dx * (d * i), dx * (-b * i), dy * (-c * i), dy * (a * i), (c * f - d * e) * i, (b * e - a * f) * i]
}

/// [`hw_bitmap_row`]'s forward matrix, normalized texcoord → device: diag(size)·B, then ·W.
pub(crate) fn hw_bitmap_fwd(size: [f32; 2], b: [f32; 6], w: [f32; 6]) -> [f32; 6] {
    let (sw, sh, z) = (size[0], size[1], 0.0f32);
    let (m00, m01, m10, m11) = ((b[0] * sw) + (b[2] * z), (b[1] * sw) + (b[3] * z), (b[2] * sh) + (b[0] * z), (b[3] * sh) + (b[1] * z));
    let (m20, m21) = (((b[0] * z) + (b[2] * z)) + b[4], ((b[1] * z) + (b[3] * z)) + b[5]);
    let (a00, a01) = ((w[2] * m01) + (w[0] * m00), (w[3] * m01) + (w[1] * m00));
    let (a10, a11) = ((m11 * w[2]) + (m10 * w[0]), (m11 * w[3]) + (w[1] * m10));
    [a00, a01, a10, a11, ((m21 * w[2]) + (m20 * w[0])) + w[4], ((m21 * w[3]) + (m20 * w[1])) + w[5]]
}

/// `D2D1::Matrix3x2F::SetProduct(a, c)`, `a·c`, op for op.
fn mat_product(a: [f32; 6], c: [f32; 6]) -> [f32; 6] {
    [(a[0] * c[0]) + (c[2] * a[1]), (c[3] * a[1]) + (c[1] * a[0]), (a[2] * c[0]) + (c[2] * a[3]), (a[2] * c[1]) + (c[3] * a[3]),
        ((a[4] * c[0]) + (c[2] * a[5])) + c[4], ((a[4] * c[1]) + (c[3] * a[5])) + c[5]]
}

/// d2d1's 3x2 inverse by one reciprocal determinant (`MILMatrix3x2::Invert`); `None` when singular or not finite.
fn mat_invert(a: [f32; 6]) -> Option<[f32; 6]> {
    let d = (a[0] * a[3]) - (a[1] * a[2]);
    let i = 1.0 / d;
    (d != 0.0 && i.is_finite()).then(|| [i * a[3], -a[1] * i, -a[2] * i, i * a[0], ((a[2] * a[5]) - (a[3] * a[4])) * i, ((a[1] * a[4]) - (a[5] * a[0])) * i])
}

/// The transform of d2d1's image brush graph over a bitmap (`CreateImageBrushGraph`), op for op: the brush matrix `b`
/// times the device transform `r`, after the source rect's offset, scaled by 96/dpi of the bitmap (each term with its
/// zero products), then stretched from the source rect in the bitmap's pixels, rounded half up, onto the exact rect (the
/// stretch and its offset in f64). It takes the bitmap's own pixels to device pixels.
pub(crate) fn image_brush_graph_transform(b: [f32; 6], r: [f32; 6], src: [f32; 4], dpi: (f32, f32)) -> [f32; 6] {
    let z = 0.0f32;
    let br = [(b[0] * r[0]) + (b[1] * r[2]), (r[1] * b[0]) + (b[1] * r[3]), (b[2] * r[0]) + (b[3] * r[2]), (b[2] * r[1]) + (b[3] * r[3]),
        ((b[4] * r[0]) + (b[5] * r[2])) + r[4], ((b[4] * r[1]) + (b[5] * r[3])) + r[5]];
    let [m11, m12, m21, m22, dx, dy] = mat_product([1.0, 0.0, 0.0, 1.0, -src[0], -src[1]], br);
    let (sx, sy) = (96.0 / dpi.0, 96.0 / dpi.1);
    let (zx, zy) = (z - (sx * z), z - (sy * z));
    let (a11, a12, a21, a22) = ((sx * m11) + (m21 * z), (sx * m12) + (m22 * z), (sy * m21) + (m11 * z), (sy * m22) + (m12 * z));
    let (a31, a32) = (((m11 * zx) + (m21 * zy)) + dx, ((m22 * zy) + (m12 * zx)) + dy);
    let px = [(dpi.0 * src[0]) / 96.0, (dpi.1 * src[1]) / 96.0, (dpi.0 * src[2]) / 96.0, (dpi.1 * src[3]) / 96.0];
    // native's cvtss2si then "−0.5 ⇒ +1": round half up, a value past 2^23 kept
    let round = |v: f32| if v.abs() >= 8388608.0 { v } else { (v + 0.5).floor() };
    let rp = px.map(round);
    let kx = (px[2] as f64 - px[0] as f64) / (rp[2] as f64 - rp[0] as f64);
    let ky = (px[3] as f64 - px[1] as f64) / (rp[3] as f64 - rp[1] as f64);
    let (ox, oy) = ((px[0] as f64 - kx * rp[0] as f64) as f32, (px[1] as f64 - ky * rp[1] as f64) as f32);
    let (kx, ky) = (kx as f32, ky as f32);
    [(kx * a11) + (a21 * z), (kx * a12) + (a22 * z), (ky * a21) + (a11 * z), (ky * a22) + (a12 * z),
        ((oy * a21) + (ox * a11)) + a31, ((oy * a22) + (ox * a12)) + a32]
}

/// `HwBitmapBrush::SetBrushAndContext`'s device→texcoord row, op for op: diag(size)·B, then ·W, then
/// the inverse by one reciprocal determinant.
pub(crate) fn hw_bitmap_row(size: [f32; 2], b: [f32; 6], w: [f32; 6]) -> [f32; 6] {
    let [a00, a01, a10, a11, a20, a21] = hw_bitmap_fwd(size, b, w);
    let i = 1.0 / ((a11 * a00) - (a10 * a01));
    [a11 * i, -a01 * i, -a10 * i, a00 * i, ((a10 * a21) - (a11 * a20)) * i, ((a01 * a20) - (a00 * a21)) * i]
}

/// The device→texcoord row of a brush redirected to its realization at `off` (the realization's origin in the atlas,
/// in its own pixels) in a `size` atlas, op for op as d2d1 draws a redirected brush: the redirect's bitmap brush is the
/// realization's forward matrix `m` (its pixels to device) after the offset, with its zero products; the fill takes it
/// back through the inverse of the target's world `w` and then builds the bitmap brush row under `w` (VM: INT3 captures of
/// the redirected brush and the world at its fill, r30 42376's effect brush and 42565's crop at 72 and 120 dpi, and the
/// vertex rows bit for bit).
fn redirect_row(m: [f32; 6], off: [i32; 2], size: f32, w: [f32; 6]) -> [f32; 6] {
    let (o, z) = (off.map(|v| v as f32), 0.0f32);
    let t = [(m[2] * z) + m[0], (m[3] * z) + m[1], (m[0] * z) + m[2], (m[1] * z) + m[3],
        ((m[2] * o[1]) + (m[0] * o[0])) + m[4], ((m[3] * o[1]) + (m[1] * o[0])) + m[5]];
    let b = mat_invert(w).map_or(t, |iw| mat_product(t, iw));
    hw_bitmap_row([size; 2], b, w)
}

/// The device→texcoord row of an image drawn as a redirected image brush, op for op: the image brush is `w` (the image's
/// pixels to device) scaled to its DIPs by dpi/96 per axis, the image brush graph's matrix takes it back by 96/dpi
/// (each term with its zero products), the redirect folds in the realization's corner `off`, and the fill builds the
/// bitmap brush row under the world the redirect replays in, the DPI scale's inverse times the DPI scale (1 − 2^-24 on
/// the diagonal at 120 dpi) (VM INT3 captures of r46 46063's skewed BOUNDED_SOURCE_COPY at 120 dpi: the graph's brush,
/// the redirected bitmap brush, the fill's world and the vertex row bit for bit). At 96 dpi it is [`hw_bitmap_row`] of
/// `w` over the corner.
pub(crate) fn redirected_image_row(w: [f32; 6], off: [f32; 2], size: f32, dpi: (f32, f32)) -> [f32; 6] {
    let (z, k) = (0.0f32, (dpi.0 / 96.0, dpi.1 / 96.0));
    let a = [w[0] * k.0, w[1] * k.0, w[2] * k.1, w[3] * k.1, w[4], w[5]];
    let (sx, sy) = (96.0 / dpi.0, 96.0 / dpi.1);
    let m = [(sx * a[0]) + (a[2] * z), (sx * a[1]) + (a[3] * z), (sy * a[2]) + (a[0] * z), (sy * a[3]) + (a[1] * z), a[4], a[5]];
    let t = [(m[2] * z) + m[0], (m[3] * z) + m[1], (m[0] * z) + m[2], (m[1] * z) + m[3],
        ((m[2] * off[1]) + (m[0] * off[0])) + m[4], ((m[3] * off[1]) + (m[1] * off[0])) + m[5]];
    let id = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    hw_bitmap_row([size; 2], t, play_sandwich(id, id, k.0, k.1))
}

/// The frame's shared 512x512 atlas of slow-path DrawImage intermediates. Direct2D packs each draw's rect (its device
/// bounds rounded out) on shelves with no gap, clears the slot and replays the draw into it unclipped, so a filter's
/// reach past the rect lands on whatever slot sits there; the composites read the atlas once the frame's batch runs.
struct SlowAtlas {
    /// The set's identity: a frame's batch flush starts a new set.
    generation: u64,
    /// The open atlas set's shelves, one per atlas depth: the frame atlas (1), and below it the atlases of the passes under a
    /// graph's output or a brush's intermediate (an HQ brush's prefilter or cells at 2, a prefiltered crop's cells at 3, an
    /// effect graph's deeper passes further down). Brush intermediates and effect DrawImage graphs pack into the same
    /// shelves ([`FRAME_SET`], [`crate::effects::plan`]).
    set: Rc<RefCell<crate::effects::plan::AtlasSet>>,
    slots: Vec<AtlasSlot>,
    texels: Vec<u8>,
    /// The highest buffer precision of the intermediates packed into the set ([`DeviceContext::atlas_alloc`]).
    precision: u32,
    /// The first intermediate the shelves do not record that went into the set: an image brush's effect realization (its
    /// effect and rect), repeated while the draw realizes it again; anything else (a HIGH_QUALITY_CUBIC DrawBitmap's passes,
    /// a second realization) leaves `usize::MAX` ([`DeviceContext::pool_empty`]).
    pool_used: Option<(usize, [i32; 4])>,
    /// The image brushes' effect realizations drawn into the set, in order, on their own shelf ([`DeviceContext::strip_slot`]).
    strips: (Vec<(usize, [i32; 4])>, Shelf),
    /// The inks' coverage tiles' shelf: an A8 atlas of their own, apart from the frame's ([`DeviceContext::ink_tile_slots`]).
    ink: Shelf,
    /// The redirected inks' mask shelf, and whether a direct ink drew since the last redirected one.
    ink_deferred: Shelf,
    ink_direct_since: bool,
    /// The set's texture format as a buffer precision (0: nothing in it yet): the first intermediate's, raised only by a
    /// later one of a higher rank ([`DeviceContext::join_set`]).
    format: u32,
}

/// The frame atlas's shelf cursor. The brush code packs a HIGH_QUALITY_CUBIC text or geometry intermediate, and a CUBIC or
/// MULTI_SAMPLE_LINEAR text one, on the same
/// shelves while it draws ([`crate::brush::hq_slot`]), through [`FRAME_SET`].
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Shelf {
    cursor: [i32; 2],
    h: i32,
}

impl Shelf {
    /// The slot for a `w` x `h` rect, or `None` when it does not fit the atlas.
    pub(crate) fn alloc(&mut self, w: i32, h: i32) -> Option<[i32; 2]> {
        const SIZE: i32 = 512;
        if w <= 0 || h <= 0 || w > SIZE || h > SIZE {
            return None;
        }
        if w >= SIZE - self.cursor[0] {
            self.cursor = [0, self.cursor[1] + self.h];
            self.h = 0;
        }
        if h > SIZE - self.cursor[1] {
            return None;
        }
        let at = self.cursor;
        self.cursor[0] += w;
        self.h = self.h.max(h);
        Some(at)
    }
}

/// Whether the frame atlas's open set holds anything yet.
pub(crate) fn frame_set_open() -> bool {
    FRAME_SET.with(|f| f.borrow().borrow().open_at(1))
}

thread_local! {
    /// The shelves of the atlas the context drawing on this thread packs into (set by [`DeviceContext::ready_to_draw`],
    /// and wherever that context replaces its atlas).
    pub(crate) static FRAME_SET: RefCell<Rc<RefCell<crate::effects::plan::AtlasSet>>> = RefCell::new(Rc::default());
    /// Set while a redirected draw's brush renders into its intermediate through the brush's graph
    /// ([`DeviceContext::redirect_brush_intermediate`]).
    static BRUSH_INTERMEDIATE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Whether a redirected draw's brush is rendering into its intermediate ([`DeviceContext::redirect_brush_intermediate`]).
pub(crate) fn in_brush_intermediate() -> bool {
    BRUSH_INTERMEDIATE.with(|c| c.get())
}

/// One packed intermediate: its atlas origin, device rect, composite, and the target as it was before and after its
/// composite (to replay the composite when a later draw spills into the slot).
struct AtlasSlot {
    at: [i32; 2],
    rect: [i32; 4],
    composite: u32,
    reach: [f32; 4],
    before: Vec<u8>,
    after: Vec<u8>,
}

/// A fresh atlas-set generation ([`SlowAtlas::generation`]).
fn next_generation() -> u64 {
    static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
}

impl Default for SlowAtlas {
    fn default() -> Self {
        SlowAtlas {
            generation: next_generation(),
            set: Default::default(), slots: Vec::new(), texels: Vec::new(), precision: 0, pool_used: None, strips: (Vec::new(), Shelf::default()), format: 0, ink: Shelf::default(), ink_deferred: Shelf::default(), ink_direct_since: false,
        }
    }
}

impl SlowAtlas {
    /// Where [`Self::alloc`] would place a `w` x `h` rect, without placing it.
    fn next(&self, w: i32, h: i32) -> Option<[i32; 2]> {
        self.set.borrow().clone().alloc(1, w, h)
    }

    /// The slot for a `w` x `h` rect, or `None` when it does not fit the atlas.
    fn alloc(&mut self, w: i32, h: i32) -> Option<[i32; 2]> {
        self.set.borrow_mut().alloc(1, w, h)
    }
}

/// WARP's NEAREST blit of an axis-aligned bitmap brush with per-texel scale `s` and texel-0 corner `o`, in the pixels of
/// the surface it fills (the target for a direct draw, the atlas for a slow-path one). The image covers the pixels its
/// edge rule takes. WARP addresses them on its 16.16 blit iterator, or on a float plane when, on either axis, the first
/// or the last covered pixel centre lies within 1/32 texel inside the image's edge (JIT dumps of the blit kernels on 194
/// VM probe scenes, direct and slow-path draws alike: a far edge whose rounded f32 position falls on a pixel centre leaves
/// its last covered centre a whole pixel inside, and stays on the iterator). The plane is the
/// unit-triangle fit of the brush's texcoord rows (bitmap size folded in, the translation divided out), read through a
/// Q8 floor address; its coefficients match the ones read out of the running kernel.
struct NearestBlit {
    lo: [f32; 2],
    hi: [f32; 2],
    n: [f32; 2],
    plane: Option<[[f32; 3]; 2]>,
    step: [(f32, f32); 2],
}

impl NearestBlit {
    /// `k` is the fill's world under the surface's DPI scale per axis. `replay` is the slow-path draw into the atlas,
    /// whose plane takes the translation -o/(s*n); a direct draw's keeps the texcoord row's own (VM: the running
    /// kernel's coefficients on direct draws at dpi 96 and 120).
    fn new(s: [f32; 2], o: [f32; 2], n: [f32; 2], k: [f32; 2], replay: bool) -> Self {
        let lo = [0, 1].map(|c| (o[c] + 0.5).floor());
        let far = [0, 1].map(|c| o[c] + n[c] * s[c]);
        let hi = [0, 1].map(|c| (far[c] - 0.5).ceil());
        let near = (0..2).any(|c| {
            let s = s[c] as f64;
            let (first, last) = ((lo[c] as f64 + 0.5) - o[c] as f64, far[c] as f64 - (hi[c] as f64 - 0.5));
            (first < 1.0 && first / s < 1.0 / 32.0) || last / s < 1.0 / 32.0
        });
        let plane = near.then(|| {
            let mut row = hw_bitmap_row(n, [s[0], 0.0, 0.0, s[1], o[0], o[1]], [k[0], 0.0, 0.0, k[1], 0.0, 0.0]);
            if replay {
                row[4] = -o[0] / (s[0] * n[0]);
                row[5] = -o[1] / (s[1] * n[1]);
            }
            let tri = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0)].map(|(x, y)| [(x * row[0] + y * row[2]) + row[4], (x * row[1] + y * row[3]) + row[5]]);
            [0, 1].map(|c| crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[c])))
        });
        let i = 1.0 / (s[0] * s[1]);
        let step = [(i * s[1], (-(s[1] * o[0])) * i), (i * s[0], (-(s[0] * o[1])) * i)];
        NearestBlit { lo, hi, n, plane, step }
    }

    /// The texel the surface pixel (`x`, `y`) reads, or `None` where the image does not cover it.
    fn texel(&self, x: i64, y: i64) -> Option<(i32, i32)> {
        let p = [x, y];
        if !(0..2).all(|c| (self.lo[c] as i64..self.hi[c] as i64).contains(&p[c])) {
            return None;
        }
        let n = self.n.map(|v| v as i32);
        let t: [i32; 2] = core::array::from_fn(|c| match self.plane {
            Some(planes) => {
                let (xc, yc) = (x as f32 + 0.5, y as f32 + 0.5);
                let pl = planes[c];
                (((((xc * pl[0] + (yc * pl[1] + pl[2])) * self.n[c]) * 256.0).floor() as i32) >> 8).clamp(0, n[c] - 1)
            }
            None => crate::sampling::dda_texel(self.step[c].0, self.step[c].1, self.lo[c], p[c] as f32 + 0.5),
        });
        (0..2).all(|c| (0..n[c]).contains(&t[c])).then_some((t[0], t[1]))
    }
}

// System32 WARP samplerprobe traces: DrawImage's direct kernels use a soft border and unit-triangle fit.
#[allow(clippy::too_many_arguments)]
fn bitmap_image_axis(bitmap: &Bitmap, matrix: [f32; 6], interpolation: u32, float_target: bool, plus: bool, over: bool, copy_prim: bool, texmap: [f32; 6], tex: [u32; 2], quad: [u32; 2], hq_frame: bool) -> impl Fn(f32, f32) -> [f32; 4] + '_ {
    let dims = [bitmap.width as f32, bitmap.height as f32];
    let scale = [matrix[0], matrix[3]];
    let offset = [matrix[4], matrix[5]];
    let pad = if interpolation == 0 { 0.0 } else if matches!(interpolation, 2 | 5) { 1.5 } else { 0.5 };
    // PLUS's textured rect covers MULTI_SAMPLE_LINEAR's whole tap reach (±0.375 px past the half-texel
    // LINEAR footprint); SOURCE_OVER's stops at the half texel (msl-c9-*/msl-c0-*, dimg-sc-plus-i3-*).
    let extra = if plus && interpolation == 3 { 0.375 } else { 0.0 };
    // A SOURCE_COPY under the COPY primitive blend reaches half a device pixel past the image, whatever the filter's reach
    // (VM geo/c2000c: LINEAR and CUBIC at dpi 96 and 120 leave the tail column past that transparent, while SOURCE_OVER
    // and PLUS under it keep the filter's reach; r3 2000).
    let rect = if copy_prim && interpolation != 0 {
        [(offset[0] - 0.5 + 0.5).floor(), (offset[1] - 0.5 + 0.5).floor(),
            (offset[0] + dims[0] * scale[0] + 0.5 - 0.5).ceil(), (offset[1] + dims[1] * scale[1] + 0.5 - 0.5).ceil()]
    } else {
        [(offset[0] - pad * scale[0] - extra + 0.5).floor(), (offset[1] - pad * scale[1] - extra + 0.5).floor(),
            (offset[0] + (dims[0] + pad) * scale[0] + extra - 0.5).ceil(), (offset[1] + (dims[1] + pad) * scale[1] + extra - 0.5).ceil()]
    };
    let mut brush = Brush::bitmap_source(bitmap.clone(), &matrix, [0, 0], interpolation, 1.0);
    if let Brush::Bitmap { extend, to_source, texture_size, .. } = &mut brush {
        *extend = [crate::sampling::Extend::Transparent; 2];
        if interpolation == 1 && !crate::float::is_highp(bitmap.format) { *to_source = crate::warp::plane::warp_fit_affine(to_source); }
        // An effect output read from its atlas is sampled in that texture: a float CUBIC output's taps address the
        // power-of-two atlas, whose 1/512 steps are exact where 1/n of the output's own size is not (VM INT3 of r30 42674's
        // 16-bit blur pass drawn CUBIC: the w0 row at texel 3 + 0/256, where 1/18 put ours a step under, at 2 + 255/256).
        if interpolation == 3 || (interpolation == 2 && crate::float::is_highp(bitmap.format)) { *texture_size = tex; }
    }
    let highp = crate::float::is_highp(bitmap.format);
    // An integer device rect minifies on WARP's 16.16 DDA (the sampler sweeps: no triangle setup is
    // traced); a fractional one is a unit-triangle WARP draw (SetupTriangleInternal2 traces of 8×8 at a
    // fractional offset, scale 1 and ×0.6/×0.75), sampled from the fitted plane below.
    let whole_rect = (0..2).all(|c| offset[c].fract() == 0.0 && (offset[c] + dims[c] * scale[c]).fract() == 0.0);
    let fixed: [(i32, i32); 2] = core::array::from_fn(|c| crate::sampling::axis_fixed(0.0, dims[c], offset[c], offset[c] + dims[c] * scale[c]));
    // A texture whose width is not a power of two samples on a 16.16 DDA at any scale, the arithmetic of
    // AlphaBltAttributeSetup's fixed path: the device→texel matrix (`MILMatrix3x2::Invert`) at the rect's
    // first pixel centre and the step, each truncated to 16.16, plus LINEAR's −½-texel bias
    // (`+0x80 − 0x8000`). Byte-exact on r5 5930 (7×8 at dpi 120), 7×8 under ×1.25/×1.6/×2.5 and r5 5077's
    // 13×8 at a fractional offset and under ×0.6/×0.75 (traced as a unit-triangle WARP draw). A
    // power-of-two width with any height is the WARP draw below (lsc-2x13-*, r8 9499's 2×13), and so is a SOURCE_OVER
    // draw of a texture whose height is not a power of two either
    // (VM, 15 and 13 wide at dpi 120 and 144: heights 5, 6, 7, 10, 12, 15 and 24 sample the fitted plane exactly, 2, 4, 8
    // and 16 keep the iterator; found on r27 32983's 15×7). The slow-path composites keep the iterator (r14 19650: a
    // 3×5 SOURCE_OUT draw is exact on it, its SOURCE_OVER twin on the plane).
    let fixed_iter = interpolation == 1 && !highp && !float_target && !bitmap.width.is_power_of_two()
        && (bitmap.height.is_power_of_two() || !over);
    let blit: [(i32, i32); 2] = core::array::from_fn(|c| {
        let i = 1.0 / (scale[0] * scale[1]);
        let m0 = i * scale[1 - c];
        let m4 = -(scale[1 - c] * offset[c]) * i;
        let start = m0 * (rect[c] + 0.5) + m4;
        (((start * 65536.0) as i32).wrapping_add(0x80 - 0x8000), (m0 * 65536.0) as i32)
    });
    // LINEAR and CUBIC sample fitted texture-coordinate rows. An HQ effect frame with an exact
    // device-pixel fold fits its varying over its own quad; its cubic phase retains the unfitted
    // row. At a 64-pixel quad the X slope loses one ULP while the phase stays unchanged (r47
    // 47373). A nonunit fold passes through another vertex transform (r47 47940 at 120 DPI).
    // A CUBIC draw into an intermediate of its own sets its planes up in that intermediate's pixels ([`CUBIC_LOCAL`]).
    let local = CUBIC_LOCAL.with(|c| c.get()).filter(|_| interpolation == 2).unwrap_or([0.0; 2]);
    let t = texmap;
    let row = [t[0], t[1], t[2], t[3], (t[0] * local[0] + t[2] * local[1]) + t[4], (t[1] * local[0] + t[3] * local[1]) + t[5]];
    let fit = if interpolation == 2 && !highp && !float_target && hq_frame {
        let (w, h) = (quad[0] as f32, quad[1] as f32);
        let (sx, sy) = ([0, quad[0] as i64 * 256, quad[0] as i64 * 256], [0, 0, quad[1] as i64 * 256]);
        let px = [[0.0, 0.0], [w, 0.0], [w, h]];
        let x = crate::warp::plane::setup_triangle_attr(sx, sy, px.map(|p| (row[0] * p[0] + row[2] * p[1]) + row[4]));
        let y = crate::warp::plane::setup_triangle_attr(sx, sy, px.map(|p| (row[1] * p[0] + row[3] * p[1]) + row[5]));
        [x[0], y[0], x[1], y[1], x[2], y[2]]
    } else { crate::warp::plane::warp_fit_affine(&row) };
    let texd = tex.map(|v| v as f32);
    move |x, y| {
        if x < rect[0] || y < rect[1] || x >= rect[2] || y >= rect[3] { return [0.0; 4]; }
        if interpolation == 2 && !highp && !float_target {
            let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
            let (x, y) = (x - local[0], y - local[1]);
            let u = [fit[0] * x + (fit[2] * y + fit[4]), fit[1] * x + (fit[3] * y + fit[5])];
            let phase = if hq_frame { [(row[0] * x + (row[2] * y + row[4])) * texd[0], (row[1] * x + (row[3] * y + row[5])) * texd[1]] } else { [u[0] * texd[0], u[1] * texd[1]] };
            let [b, g, r, a] = tex.sample_hqcubic_in([crate::sampling::Extend::Transparent; 2], u, phase, texd.map(|v| v as u32));
            return [r, g, b, a];
        }
        if !highp && !float_target && interpolation == 0 {
            // NEAREST addresses its texel on the sampler's 16.16 DDA from the rect's first pixel.
            let t: [i32; 2] = core::array::from_fn(|c| {
                let i = 1.0 / (scale[0] * scale[1]);
                crate::sampling::dda_texel(i * scale[1 - c], -(scale[1 - c] * offset[c]) * i, rect[c], [x, y][c])
            });
            return bitmap.texel_rgba(t[0], t[1]);
        }
        if fixed_iter {
            let q = |c: usize, p: f32| { let u = blit[c].0.wrapping_add(((p.floor() - rect[c]) as i32).wrapping_mul(blit[c].1)); (u >> 16, (u >> 8) & 255) };
            let texture = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
            let (qx, qy) = (q(0, x), q(1, y));
            let [b, g, r, a]: [f32; 4] = core::array::from_fn(|ch| (crate::sampling::norm_v128(texture.bilinear_v128([crate::sampling::Extend::Transparent; 2], ch, qx, qy)) * 255.0).floor() / 255.0);
            return [r, g, b, a];
        }
        if !highp && !float_target && interpolation == 1 && scale[0] <= 1.0 && scale[1] <= 1.0 && whole_rect {
            let q = |c: usize, p: f32| fixed[c].0.wrapping_add((p.floor() as i32).wrapping_mul(fixed[c].1));
            let texture = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
            let [b, g, r, a] = texture.sample_fixed([crate::sampling::Extend::Transparent; 2], q(0, x), q(1, y));
            return [r, g, b, a];
        }
        if interpolation == 1 && !highp && !float_target {
            // LINEAR off the fixed iterator is the unit-triangle WARP draw of the VS rows (the fit
            // above): WARP's Q8 address (a power-of-two dimension floors, any other rounds) and the
            // sample stored truncated, `>> 7` (lsc-* probes; lsc-8x8-d120 traced).
            let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
            let u = [fit[0] * x + (fit[2] * y + fit[4]), fit[1] * x + (fit[3] * y + fit[5])];
            let q = |t: f32, n: f32| {
                let a = (t.clamp(-10.0, 10.0) * n - 0.5) * 256.0;
                let q = if (n as u32).is_power_of_two() { a.floor() } else { a.round_ties_even() } as i32;
                (q >> 8, q & 0xff)
            };
            let (qx, qy) = (q(u[0], dims[0]), q(u[1], dims[1]));
            let [b, g, r, a]: [f32; 4] = core::array::from_fn(|ch| (tex.bilinear_v128([crate::sampling::Extend::Transparent; 2], ch, qx, qy) >> 7) as f32 / 255.0);
            return [r, g, b, a];
        }
        let [b, g, r, a] = if highp || float_target { brush.source_at_f_rect(x, y, rect) }
            else { brush.source_at_rect(x, y, true, rect).map(|v| if interpolation == 1 { v.floor() / 255.0 } else if interpolation == 2 { v * (1.0 / 255.0) } else { v / 255.0 }) };
        [r, g, b, a]
    }
}

// Native DrawImage mixed HQ uses a padded axis prefilter, then an affine cubic atlas pass.
fn bitmap_image_hq_mixed(bitmap: &Bitmap, matrix: [f32; 6], width: u32, height: u32, precision: u32) -> Bitmap {
    use crate::effects::builtin::transform as tfx;
    let axis = usize::from(matrix[3] < 1.0);
    let scale = matrix[axis * 3];
    let mut bounds = [0, 0, bitmap.width as i32, bitmap.height as i32];
    bounds[axis] = -2;
    bounds[axis + 2] = (bounds[axis + 2] as f32 * scale + 2.0).ceil() as i32;
    let precision = if precision == 0 { if crate::float::is_highp(bitmap.format) { 5 } else { 1 } } else { precision };
    let intermediate = tfx::hq_downscale_axis(&tfx::Input::new(bitmap, 0, 0), axis, scale, 0.0, 0.0, tfx::Border::Soft, bounds, precision);
    let input = tfx::Input::new(&intermediate, bounds[0], bounds[1]).in_atlas().with_texture_offset([-2; 2]);
    let input = if precision > 1 { input.with_float_output() } else { input };
    let mut remaining = matrix;
    remaining[axis * 3] = 1.0;
    let rect = [
        ((bounds[0] as f32 - 1.5) * remaining[0] + remaining[4] + 0.5).floor(),
        ((bounds[1] as f32 - 1.5) * remaining[3] + remaining[5] + 0.5).floor(),
        ((bounds[2] as f32 + 1.5) * remaining[0] + remaining[4] - 0.5).ceil(),
        ((bounds[3] as f32 + 1.5) * remaining[3] + remaining[5] - 0.5).ceil(),
    ];
    let dims = [intermediate.width, intermediate.height].map(|v| v.next_power_of_two().max(512));
    let texture_origin = [bounds[0] - 2, bounds[1] - 2];
    tfx::to_bitmap_precision(width, height, 0.0, 0.0, precision > 1, |x, y| {
        if x < rect[0] || y < rect[1] || x >= rect[2] || y >= rect[3] { return [0.0; 4]; }
        let planes = crate::brush::bitmap_quad_at(&remaining, dims, texture_origin, rect, x, y, [rect[0], rect[1]]);
        let uv = planes.map(|a| a[0] * (x - rect[0]) + (a[1] * (y - rect[1]) + a[2]));
        let phase = [(x - remaining[4]) / remaining[0], (y - remaining[5]) / remaining[3]];
        input.cubic(phase, uv, tfx::Border::Soft)
    })
}

fn aa_of(mode: u32) -> Aa {
    if mode == 1 { Aa::Aliased } else { Aa::PerPrimitive }
}
pub(crate) fn blend_of(mode: u32) -> Blend {
    match mode {
        1 => Blend::Copy,
        2 => Blend::Min,
        3 => Blend::Add,
        4 => Blend::Max,
        _ => Blend::SourceOver,
    }
}

/// A `D2D1_COMPOSITE_MODE` mapped to the `SetPrimitiveBlend` mode its direct draw uses: SOURCE_OVER(0)→
/// SOURCE_OVER, PLUS(9)→ADD(3), BOUNDED_SOURCE_COPY(11)→COPY(1). Every other composite realizes into a
/// transparent intermediate (whose internal draws are SOURCE_OVER) and composites that, so it maps to
/// SOURCE_OVER(0) too. Used to reset `state.blend` at the entry of a DrawImage/effect realize so a nested
/// sampled draw does not inherit the caller's outer `SetPrimitiveBlend` (r27 32253).
pub(crate) fn composite_blend(composite: u32) -> u32 {
    match composite {
        9 => 3,
        11 => 1,
        _ => 0,
    }
}

/// `ID2D1DeviceContext` / the `D2DDeviceContextBase` state engine. The bound bitmap stays owned in
/// `target`; `recording` is an overlay (`SetTarget(commandList)`) that diverts draws to a list while
/// leaving the bitmap bound to resume afterwards.
pub struct DeviceContext {
    domain: Domain,
    pub(crate) state: DrawState,
    pub(crate) dpi: (f32, f32),
    in_draw: bool,
    // Error latch: `error == S_OK` means no error yet; the first error freezes `err_tags`.
    error: HRESULT,
    err_tags: (u64, u64),
    pub(crate) stack: Vec<crate::layer::Frame>,
    pub(crate) target: Option<PixelBuffer>,
    /// Root draws that read the frame's atlas set, queued in API order until the target is next touched or the set renders
    /// ([`Self::flush_deferred`]): Direct2D renders a set whole before the root draws that use it.
    pub(crate) deferred: Vec<([f32; 4], Box<dyn FnOnce(&mut DeviceContext)>)>,
    /// Set while [`Self::flush_deferred`] runs the queue.
    pub(crate) flushing: bool,
    /// The next [`Self::api`] is a DrawImage's, which leaves the queue for its first touch of the target.
    keep_queue: bool,
    /// A DrawImage whose device bounds miss every queued root draw's leaves the queue as it is: its pixels and theirs
    /// are apart, so the order they reach the target in does not matter ([`Self::draw_image_bitmap`]).
    queue_hold: bool,
    pub(crate) recording: Option<Rc<RefCell<ListInner>>>,
    /// The characters of the layout run being drawn, for a recorded glyph run's print text.
    pub(crate) run_text: Option<Rc<str>>,
    /// The brush a layout run is drawn with as the app defined it (its runs get it placed), for a recorded run's print.
    pub(crate) run_def: Option<crate::brush::BrushDef>,
    /// That run's UTF-16 cluster map, for a recorded run's print.
    pub(crate) run_clusters: Option<Rc<[u16]>>,
    /// Saved outer `recording` targets so a NESTED command-list recording (a command_list op recorded
    /// inside another list's ops) restores the OUTER list — not `None` — when it stops. `SetTarget` is
    /// not a stack in D2D, but the drive/FFI record a nested list by record_into/stop_recording pairs,
    /// so stack the previous target here (fuzz r20: a nested list voided the main target otherwise).
    pub(crate) recording_saved: Vec<Option<Rc<RefCell<ListInner>>>>,
    /// `SetRenderingControls` bufferPrecision: the default intermediate precision for the effect graph
    /// (`D2D1_BUFFER_PRECISION`; 0 = UNKNOWN, the native default; 1 = 8bpc). It governs a realized effect
    /// intermediate's precision; UNKNOWN leaves each effect at its inputs' precision.
    pub(crate) buffer_precision: u32,
    /// `SetRenderingControls` tileSize (default 1024×1024): the tiles a layer pop walks. A pop that
    /// fails partway stops in its first tile (see [`crate::layer::layer_back`]).
    pub(crate) tile: [u32; 2],
    /// The rendering controls as last set through the API. `buffer_precision` and `tile` are the target's, which a
    /// command list's playback also sets.
    controls: (u32, [u32; 2]),
    /// The rasterizer tiles ([`warp_tile_rows`]) where a FillMesh triangle faulted WARP's rasterizer this frame (empty:
    /// none; see [`mesh_fault_bands`]). WARP runs a batch of draws as one job per tile, and a faulting job aborts the
    /// batch: every tile whose job had not completed reads back as it was before the frame (transparent black),
    /// whatever was drawn there before or after the mesh. Only the pixels: every op still validates and latches its
    /// errors as usual (r23 28091). Applied wherever the frame's pixels become observable
    /// ([`Self::wipe_if_poisoned`]); resets at `begin_draw`.
    pub(crate) mesh_bad: Vec<bool>,
    /// WARP's draw nodes in the batch the target's draws are going into: each node's primitive count, the tiles its
    /// primitives reach (bit per tile) and whether it is an extension draw's ([`Self::warp_ext_prim`]). WARP runs a
    /// batch's tile jobs heaviest first ([`Self::warp_survivors`]).
    warp_nodes: Vec<(u32, u64, bool)>,
    /// Whether the last node is a mesh draw's, which the next mesh triangle joins.
    warp_mesh_open: bool,
    /// Primitives queued so far: an image brush's fills batch only with nothing queued between them.
    prims: u64,
    /// The tiles that completed in the batch a FillMesh fault aborted, settled when that batch ended.
    warp_keep: Option<Vec<bool>>,
    /// WARP's worker pool already ran before the frame's batch (a bitmap or gradient texture was
    /// uploaded on the device): its workers then start the band jobs together and a fault aborts every
    /// band, the ones taken ahead of it included (VM probes: a gradient or bitmap created anywhere before
    /// EndDraw, even after the mesh, loses the band an idle pool keeps).
    warp_warm: std::cell::Cell<bool>,
    /// Set while a command list replays into an image brush's (or effect input's) intermediate: errors a
    /// direct playback latches at the drawing op do not surface from there (r24 29528).
    realizing_list: bool,
    /// Set while a command list plays as one image (a DrawImage composite other than an inline SOURCE_OVER): an
    /// error its draws latch carries the playing op's tags rather than the recorded ones.
    playing_as_image: bool,
    /// Clips/layers left open in command lists that stopped recording: Direct2D keeps them on the
    /// context's stack, so EndDraw fails with PUSH_POP_UNBALANCED.
    pub(crate) rec_open: usize,
    /// Nesting depth of command-list playback ([`Self::replay`]).
    pub(crate) replay_depth: u32,
    /// Target DPI of the outermost playback, before recorded commands restore their recording DPI.
    replay_target_dpi: Option<(f32, f32)>,
    /// The tags of the op playing the outermost command list back, while one plays.
    play_tags: Option<(u64, u64)>,
    /// A command list plays back at an infinite placement, which places nothing.
    play_unplaced: bool,
    /// How many of the clips the lists playing back pushed leave no pixel of the target (off it, or not finite).
    play_dead_clips: u32,
    /// The device-space playback matrix of the list replaying, if any, and the device rect of the bounded intermediate it
    /// plays into, empty for none (see [`Self::set_replay_state`]).
    replay_dev: Option<([f32; 6], [f32; 4])>,
    /// For the command replaying into a bounded intermediate: its world in that intermediate's own coordinates, the
    /// world it draws under here, and the intermediate's device rect.
    replay_rel: Option<([f32; 6], [f32; 6], [f32; 4])>,
    /// While a command list drawn off the fast path replays into its intermediate: that intermediate's device rect (the
    /// list's bounds, the target for an unbounded list), which it renders tile by tile ([`crate::tiling`]).
    list_frame: Option<[i32; 4]>,
    /// While a command list plays off the fast path into its intermediate: the viewport its draws clip against, the frame
    /// atlas's 512 pixels from the intermediate's device origin, not the target's.
    /// ponytail: only sprite batches and gradient meshes clip at it; the other triangle draws still clip at the target.
    pub(crate) list_viewport: Option<[f32; 4]>,
    /// The replay depth of the list playing as an image, whose every op renders its own atlas set.
    list_set_depth: Option<u32>,
    /// The frame atlas textures its ops' sets hold until the list's blits have drawn ([`crate::effects::plan::release`]).
    list_held: Vec<usize>,
    /// The DIP placement of the list [`Self::composite_cmds`] is about to draw off the inline path, which its playback
    /// matrix takes ([`Self::slow_play_matrix`]).
    slow_play: Option<[f32; 2]>,
    /// Set while an effect's command-list input renders: that playback keeps the plain product, its target a 96-DPI image
    /// (suite cl-content-fx-cmlist-120-c2: at dpi 120 the round trip would turn an identity into 0.99999994).
    pub(crate) list_input: bool,
    /// A DrawImage fills its image rectangle with the bitmap as a LINEAR image brush, through the pixel-shader path.
    crop_fill: bool,
    /// The buffer precision each bitmap (by its texels' address) first drew HIGH_QUALITY_CUBIC at ([`Self::hq_bitmap_precision`]).
    hq_first: std::collections::HashMap<usize, u32>,
    /// The list playing back holds an HQ-cubic DrawBitmap and its recorded bounds are the whole plane (a Clear, or an
    /// image under a mode where transparent black matters), so Direct2D plays it even at a non-finite placement.
    play_unbounded: bool,
    /// An error Direct2D only finds once the frame's batch has run: EndDraw latches it under the frame's last tags.
    end_error: Option<HRESULT>,
    /// The DrawImage being placed, in its own terms: the DIP world, the DIP offset and the bitmap's DPI fold (96/dpi).
    dip_place: Option<([f32; 6], [f32; 2], [f32; 2])>,
    /// The frame's shared atlas of slow-path DrawImage intermediates.
    atlas: SlowAtlas,
    /// A BlendImage is drawing its image through DrawImage (`extras::blend_image`).
    pub(crate) blending: bool,
    /// The DrawImage source is an effect output: a texture in a power-of-two atlas of at least 512 texels.
    pub(crate) effect_atlas: bool,
    /// With [`Self::effect_atlas`]: the atlas texel (0, 0) in the bitmap's texels, where it is not the bitmap's own corner.
    pub(crate) effect_frame: Option<[i32; 2]>,
    /// A visible multisample effect draw has occupied this batch's intermediate atlas.
    pub(crate) prior_msl_effect_visible: bool,
    /// With [`Self::effect_atlas`] for a HIGH_QUALITY_CUBIC draw: the output pixel at the bitmap's texel (0, 0).
    pub(crate) effect_origin: Option<[i32; 2]>,
    /// A HIGH_QUALITY_CUBIC effect DrawImage's placement: device rect, frame slot, and source frame origin.
    pub(crate) hq_frame: Option<([i32; 4], [i32; 2], [i32; 2])>,
    /// A skewed CUBIC DrawImage of a finite output: the need its matrix transform asks of the output (in effect pixels) and
    /// the slot the output's intermediate takes over it ([`crate::effects::plan::apply`]'s request).
    /// A rotated CUBIC (or HIGH_QUALITY_CUBIC) draw of an unbounded output: its need, its cells' slot, and a HIGH_QUALITY_CUBIC
    /// quad's own slot.
    pub(crate) skew_cubic: Option<([i32; 4], [i32; 2], Option<[i32; 2]>)>,
    /// The deferred image context's arena: what the batch's DrawImages of effects hold ([`crate::effects::arena`]).
    pub(crate) effect_arena: crate::effects::arena::Arena,
    /// Direct2D's command batch and the target's queue of primitives: where the target renders ([`crate::batch`]).
    pub(crate) batch: crate::batch::Batch,
    /// How deep the API calls in progress are nested ([`Self::api`]).
    api_depth: std::rc::Rc<std::cell::Cell<u32>>,
    /// The DrawImage of an effect being made queued its deferred operation.
    pub(crate) image_queued: bool,
}

/// An API call in progress ([`DeviceContext::api`]); `.1`: it is the outermost one and recorded.
pub(crate) struct Api(std::rc::Rc<std::cell::Cell<u32>>, bool);

impl Drop for Api {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

impl DeviceContext {
    pub(crate) fn new(domain: Domain) -> Self {
        crate::effects::plan::pool_device(domain.device_id);
        Self {
            domain,
            state: DrawState::default(),
            deferred: Vec::new(),
            flushing: false,
            keep_queue: false,
            queue_hold: false,
            dpi: (96.0, 96.0),
            in_draw: false,
            realizing_list: false,
            playing_as_image: false,
            error: S_OK,
            err_tags: (0, 0),
            stack: Vec::new(),
            target: None,
            recording: None,
            run_text: None,
            run_def: None,
            run_clusters: None,
            recording_saved: Vec::new(),
            buffer_precision: 0,
            tile: [1024, 1024],
            controls: (0, [1024, 1024]),
            mesh_bad: Vec::new(),
            warp_nodes: Vec::new(),
            warp_mesh_open: false,
            prims: 0,
            warp_keep: None,
            warp_warm: std::cell::Cell::new(false),
            rec_open: 0,
            replay_depth: 0,
            play_tags: None,
            play_unplaced: false,
            play_dead_clips: 0,
            replay_dev: None,
            replay_rel: None,
            list_frame: None,
            list_viewport: None,
            list_set_depth: None,
            list_held: Vec::new(),
            slow_play: None,
            list_input: false,
            play_unbounded: false,
            end_error: None,
            dip_place: None,
            atlas: SlowAtlas::default(),
            crop_fill: false,
            hq_first: Default::default(),
            replay_target_dpi: None,
            blending: false,
            effect_atlas: false,
            effect_frame: None,
            prior_msl_effect_visible: false,
            effect_origin: None,
            hq_frame: None,
            skew_cubic: None,
            effect_arena: Default::default(),
            batch: Default::default(),
            api_depth: Default::default(),
            image_queued: false,
        }
    }

    /// Runs the queued root draws, in API order, before anything else touches the target ([`Self::deferred`]). While the
    /// target is lent out (taken for an intermediate) they wait for it to come back: run then, they would draw nowhere.
    pub(crate) fn flush_deferred(&mut self) {
        if self.deferred.is_empty() || self.flushing || self.queue_hold || self.target.is_none() {
            return;
        }
        if crate::effects::plan::future_debug() {
            let at: Vec<String> = std::backtrace::Backtrace::force_capture().to_string().lines().filter(|l| l.contains("d2d::context")).skip(1).take(3).map(|l| l.trim().to_string()).collect();
            eprintln!("FLUSH {} queued from {}", self.deferred.len(), at.join(" < "));
        }
        // They run inside the draw they were queued in, as nested calls: their own calls batch nothing.
        self.flushing = true;
        let depth = self.api_depth.clone();
        depth.set(depth.get() + 1);
        for (_, draw) in std::mem::take(&mut self.deferred) {
            draw(self);
        }
        depth.set(depth.get() - 1);
        self.flushing = false;
    }

    /// `self.target.replace(t)` after the queued root draws ([`Self::flush_deferred`]).
    pub(crate) fn target_replace(&mut self, t: PixelBuffer) -> Option<PixelBuffer> {
        self.flush_deferred();
        self.target.replace(t)
    }

    /// `std::mem::replace(&mut self.target, t)` after the queued root draws ([`Self::flush_deferred`]).
    pub(crate) fn target_swap(&mut self, t: Option<PixelBuffer>) -> Option<PixelBuffer> {
        self.flush_deferred();
        std::mem::replace(&mut self.target, t)
    }

    /// An API call: the outermost call of a draw with no error latched records its command of `bytes` (checking for
    /// `extra` bytes beyond the batch's headroom) and queues its primitive, as Direct2D's device context does; the
    /// calls our implementation makes on itself do not. Hold the result for the call.
    pub(crate) fn api(&mut self, bytes: u32, extra: u32, prim: Option<crate::batch::Prim>) -> Api {
        // Any call but a DrawImage runs the queued root draws first ([`Self::image_entry_api`]).
        if self.api_depth.get() == 0 && !std::mem::take(&mut self.keep_queue) {
            self.flush_deferred();
        }
        // Any other call issues its own draw: the next mesh triangle starts a node of its own.
        self.warp_mesh_open = false;
        let depth = self.api_depth.clone();
        if depth.get() == 0 && prim.is_some() {
            self.prims += 1;
        }
        let live = depth.get() == 0 && self.in_draw && self.error == S_OK && self.recording.is_none();
        depth.set(depth.get() + 1);
        if live {
            if bytes > 0 {
                let f = self.batch.command(bytes, extra);
                self.rendered(f);
            }
            if let Some(p) = prim {
                let f = self.batch.prim(p);
                self.rendered(f);
            }
        }
        Api(depth, live)
    }

    /// What the target rendering its queue, or the command batch ending, does to the deferred image context.
    pub(crate) fn rendered(&mut self, f: crate::batch::Flush) {
        if f != crate::batch::Flush::None {
            self.flush_deferred();
        }
        use crate::batch::Flush;
        if f != Flush::None && crate::effects::arena::trace() {
            eprintln!("batch {f:?} at op {}", self.state.tags.0);
        }
        match f {
            Flush::None => {}
            Flush::Target => {
                self.prior_msl_effect_visible = false;
                self.atlas.set.borrow_mut().close_plan();
                self.effect_arena.flush();
            }
            // The DrawImage's own memory is not queued yet, so nothing is freed; the set it packed into closes.
            Flush::TargetInImage => {
                self.prior_msl_effect_visible = false;
                self.atlas.set.borrow_mut().close_plan();
            }
            Flush::Batch => {
                self.prior_msl_effect_visible = false;
                self.atlas.set.borrow_mut().retire();
                self.atlas.set.borrow_mut().clear();
                self.effect_arena.reset();
                self.atlas = SlowAtlas::default();
                self.point_frame_shelf();
            }
        }
    }

    /// A DrawImage of an effect's API call ([`Self::api`]); [`Self::image_queue`] ends it.
    /// A DrawImage's [`Self::api`]: its graph joins the open atlas set before anything runs the queued root draws, which
    /// then run when it first touches the target (Direct2D renders the set, this draw's intermediates included, before
    /// the root draws that read it).
    pub(crate) fn image_entry_api(&mut self) -> Api {
        self.keep_queue = true;
        self.api(64, 0, None)
    }

    pub(crate) fn image_api(&mut self) -> Api {
        self.keep_queue = true;
        let a = self.api(64, 0, None);
        if a.1 {
            self.image_queued = false;
        }
        a
    }

    /// The DrawImage of an effect made in `a` queues its deferred operation (once it has packed its atlas set).
    pub(crate) fn image_queue(&mut self, a: Api) {
        if a.1 && std::mem::take(&mut self.image_queued) {
            let f = self.batch.prim(crate::batch::Prim::Image);
            self.rendered(f);
        }
    }

    /// `SetTextRenderingParams` (`set`: with params, not null): the context records them in a draw; without, its next
    /// glyph run makes and records the default ones.
    pub fn note_text_rendering_params(&mut self, set: bool) {
        let drawing = self.in_draw && self.error == S_OK && self.recording.is_none() && self.api_depth.get() == 0;
        let f = self.batch.set_text_params(set, drawing);
        self.rendered(f);
    }

    /// A glyph run's API call ([`Self::api`]): its command (the default rendering params first if the context has none)
    /// with its brush copy of `brush` bytes and its glyph data, and its primitive.
    pub(crate) fn glyph_api(&mut self, run: &crate::text::GlyphRun, brush: u32) -> Api {
        crate::text::OUTLINE_DEVICE.with(|c| c.set((self.domain.factory_id, self.domain.device_id)));
        let a = self.api(0, 0, None);
        if a.1 {
            let f = self.batch.glyph_run(brush, run.glyphs.len() as u32, run.glyphs.iter().any(|g| g.offset != [0.0, 0.0]));
            self.rendered(f);
            let f = self.batch.prim(crate::batch::Prim::Text);
            self.rendered(f);
        }
        a
    }

    /// `ID2D1DeviceContext::SetRenderingControls` bufferPrecision: the default precision D2D uses for
    /// the effect graph's intermediate buffers. Subsequent effect draws realize their intermediates at
    /// this precision; 0/UNKNOWN (the default) leaves each effect at its inputs' precision (native: an
    /// unset context blurs a float bitmap in float, keeping HDR — oracle `precision-05`).
    pub fn set_buffer_precision(&mut self, precision: u32) {
        // Stored per device context; pushed into the effect graph at each effect draw
        // (`set_render_precision`), so interleaved contexts on one thread never leak precision.
        self.buffer_precision = precision;
        self.controls.0 = precision;
    }

    /// `SetRenderingControls`: Direct2D ignores the whole call (precision too) for an invalid
    /// precision (above 32BPC_FLOAT) or a zero tile dimension.
    pub fn set_rendering_controls(&mut self, precision: u32, tile: [u32; 2]) {
        if precision <= 5 && tile[0] != 0 && tile[1] != 0 {
            // The next DrawImage of an effect flushes the target's queue when the rendering controls changed.
            if (precision, tile) != (self.buffer_precision, self.tile) {
                self.batch.target_flushed();
                self.rendered(crate::batch::Flush::Target);
            }
            self.buffer_precision = precision;
            self.tile = tile;
            self.controls = (precision, tile);
            // ponytail: one set while recording, after the list's first draw, applies to the whole list.
            if let Some(l) = &self.recording {
                l.borrow_mut().controls = self.controls;
            }
        }
    }

    /// A command list's playback forwards the rendering controls it was recorded under to the target, where they stay
    /// past the playback, until the next SetRenderingControls (VM: a list recorded at 16-bit precision and drawn under
    /// 8bpc fills its ANISOTROPIC brush as at 16 bits, and so does a direct fill after it; one recorded before any
    /// SetRenderingControls and drawn at 16 bits fills as at 8bpc; r30 42938).
    fn play_controls(&mut self, list: &CommandList) {
        (self.buffer_precision, self.tile) = list.0.borrow().controls;
    }

    // --- target binding -----------------------------------------------------------------------

    /// Bind a premultiplied BGRA8 bitmap as the target. Returns the previously bound bitmap, if any.
    pub fn set_target_bitmap(&mut self, buf: PixelBuffer) -> Option<PixelBuffer> {
        self.wipe_if_poisoned();
        self.atlas.set.borrow_mut().close_plan();
        self.prior_msl_effect_visible = false;
        self.effect_arena.reset();
        self.batch.end();
        self.target_replace(buf)
    }

    /// `SetTarget(commandList)`: divert subsequent draws into the list (the bitmap stays bound). Stacks
    /// the previous recording target so a nested list recorded inside this one restores THIS list, not
    /// the bitmap, when it stops.
    pub fn record_into(&mut self, list: &CommandList) {
        self.atlas.set.borrow_mut().close_plan();
        self.prior_msl_effect_visible = false;
        self.effect_arena.reset();
        self.batch.end();
        // Leaving the bitmap target for a list inside a zero-area layer turns that layer's corner pixel live
        // (`LayerParams::corner`): what was drawn there before stays clipped out.
        if self.recording.is_none() {
            if let Some(t) = ({ self.flush_deferred(); self.target.as_mut() }) {
                for f in self.stack.iter_mut() {
                    if let crate::layer::Frame::Layer { saved, params } = f {
                        if let (Some((x, y)), false) = (params.corner, params.corner_live) {
                            params.corner_live = true;
                            crate::layer::copy_pixel(t, saved, x, y);
                        }
                    }
                }
            }
        }
        self.recording_saved.push(self.recording.take());
        list.0.borrow_mut().controls = self.controls;
        self.recording = Some(list.0.clone());
    }

    /// Stop recording and resume drawing into the enclosing target — the outer command list when this
    /// was a nested recording, else the bound bitmap (`SetTarget(bitmap)` after a list).
    pub fn stop_recording(&mut self) {
        self.atlas.set.borrow_mut().close_plan();
        self.prior_msl_effect_visible = false;
        self.effect_arena.reset();
        // ponytail: the target set again queues its entry (+1) as at BeginDraw; not counted.
        self.batch.end();
        if let Some(list) = &self.recording {
            self.rec_open += list.borrow().frames.len();
        }
        self.recording = self.recording_saved.pop().flatten();
    }

    /// Unbind the target, returning the bound bitmap if there was one (for pixel readback).
    pub fn take_target(&mut self) -> Option<PixelBuffer> {
        ({ self.flush_deferred(); self.target.take() })
    }

    /// Borrow the bound target bitmap's pixels (for tests/readback mid-session).
    pub fn target_bitmap(&self) -> Option<&PixelBuffer> {
        self.target.as_ref()
    }

    // --- resource creation --------------------------------------------------------------------

    /// `CreateSolidColorBrush`. `opacity` defaults to 1.0 when `None`.
    pub fn create_solid_color_brush(&self, color: [f32; 4], opacity: Option<f32>) -> SolidColorBrush {
        SolidColorBrush { domain: self.domain, color, opacity: opacity.unwrap_or(1.0) }
    }

    /// `CreateLinearGradientBrush`. The gradient texture is realized against the current device
    /// transform composed with the optional brush transform.
    // ponytail: realize at create with the current transform; native realizes lazily per draw —
    // identical unless the transform changes between create and fill (not exercised).
    #[allow(clippy::too_many_arguments)]
    pub fn create_linear_gradient_brush(&self, start: [f32; 2], end: [f32; 2], stops: &[(f32, [f32; 4])], gamma: u32, extend: u32, opacity: f32, transform: Option<[f32; 6]>) -> PixelBrush {
        let xform = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        self.note_texture_upload();
        PixelBrush {
            domain: self.domain,
            brush: Brush::linear(stops, gamma, extend, opacity, start, end, &self.brush_to_device(transform)),
            def: Some(crate::brush::BrushDef::Linear { stops: stops.to_vec(), gamma, extend, opacity, start, end, xform }),
            solid: None,
            image: None,
            crop: None,
            fail: None,
            batch: 56,
            rows: Some(2 + (opacity != 1.0) as u32),
        }
    }

    /// `CreateRadialGradientBrush`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_radial_gradient_brush(&self, center: [f32; 2], offset: [f32; 2], radius: [f32; 2], stops: &[(f32, [f32; 4])], gamma: u32, extend: u32, opacity: f32, transform: Option<[f32; 6]>) -> PixelBrush {
        let xform = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        self.note_texture_upload();
        PixelBrush {
            domain: self.domain,
            brush: Brush::radial_world(stops, gamma, extend, opacity, center, radius, offset, &self.brush_to_device(transform), &self.device_transform().map(|v| v as f32), &xform),
            def: Some(crate::brush::BrushDef::Radial { stops: stops.to_vec(), gamma, extend, opacity, center, radii: radius, offset, xform }),
            solid: None,
            image: None,
            crop: None,
            fail: None,
            batch: 64,
            rows: Some(3 + (offset != [0.0, 0.0]) as u32 + (opacity != 1.0) as u32),
        }
    }

    /// A bitmap brush's texel→device matrix under the current transform, DPI and unit mode. A bitmap occupies its own
    /// DIPs, so a non-96-dpi bitmap is `texels·96/dpi` DIP wide (a 144-dpi bitmap tiles tighter): the brush→device
    /// matrix maps brush DIPs, so its linear part scales by `96/dpi` to sample texels (`CreateImageBrush` does the same
    /// via `source·dpi/96`). Under D2D1_UNIT_MODE_PIXELS a texel is a pixel whatever the bitmap's DPI (VM probe-bdpi,
    /// as DrawBitmap's source rect).
    fn bitmap_placement(&self, transform: Option<[f32; 6]>, dpi: (f32, f32)) -> [f32; 6] {
        let (sx, sy) = if self.state.unit == 1 { (1.0, 1.0) } else { (96.0 / dpi.0, 96.0 / dpi.1) };
        let b = self.brush_to_device(transform);
        [b[0] * sx, b[1] * sx, b[2] * sy, b[3] * sy, b[4], b[5]]
    }

    /// A NEAREST, LINEAR or MULTI_SAMPLE_LINEAR bitmap brush's device→texcoord VS row, as d2d1 builds it from the brush
    /// matrix and the world·DPI matrix apart, op for op ([`hw_bitmap_row`]). Inverting the placement, which composes them
    /// first, lands its coefficients an ulp off, enough to move a sampler address across a Q8 step (r27 32579: an MSL
    /// WRAP tap on a tie; VM sweeps geo/c579s, c579w and c579l of brush fills under every extend, world transforms,
    /// bitmap DPIs and the pixel unit mode: 27 MSL and 6 LINEAR/NEAREST probes exact, the DDI VS constants bit for bit).
    fn bitmap_vs_row(&self, transform: Option<[f32; 6]>, dpi: (f32, f32), size: [u32; 2], interpolation: u32) -> Option<[f32; 6]> {
        // CUBIC takes the same row: its walk's vertex shader forms each texcoord from it (VM DDI of r30 42989's CUBIC
        // brush ellipse fill under COPY at 120 dpi: the VS row bit for bit this one, not the inverse of the brush's
        // device transform, whose translation sat 3.8e-6 off).
        if !matches!(interpolation, 0..=3) {
            return None;
        }
        // The bitmap's size in DIPs, `(n·96)/dpi` (pixels in the pixel unit mode), scales the brush matrix as it stands.
        let dips = if self.state.unit == 1 { size.map(|v| v as f32) } else { [(size[0] as f32 * 96.0) / dpi.0, (size[1] as f32 * 96.0) / dpi.1] };
        let b = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        Some(hw_bitmap_row(dips, b, self.device_transform().map(|v| v as f32)))
    }

    /// `CreateBitmapBrush`: a bitmap brush from a realized bitmap, its extend/interpolation modes,
    /// brush transform and opacity.
    pub fn create_bitmap_brush(&self, bitmap: &Bitmap, extend: [u32; 2], interpolation: u32, opacity: f32, transform: Option<[f32; 6]>) -> PixelBrush {
        // Present an R8G8B8A8 source to the BGRA8 sampler with R/B swapped; A8 stays A8 so `check_brush`
        // still rejects it at the fill.
        let sampled = bitmap.as_sampled_bgra8();
        let bitmap = sampled.as_ref();
        let b2d = self.bitmap_placement(transform, bitmap.dpi);
        let mut b = Brush::bitmap_source(bitmap.clone(), &b2d, extend, interpolation, opacity);
        b.set_bordered();
        if let Some(row) = self.bitmap_vs_row(transform, bitmap.dpi, [bitmap.width, bitmap.height], interpolation) { b.set_vs_row(row); }
        b.set_intermediate_precision(self.buffer_precision);
        let xform = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        PixelBrush {
            domain: self.domain,
            brush: b,
            def: Some(crate::brush::BrushDef::Bitmap { texels: bitmap.premul_bgra.clone(), size: [bitmap.width, bitmap.height], extend, interpolation, opacity, xform, dpi: bitmap.dpi, first_precision: Default::default(), image: None }),
            solid: None,
            image: None,
            crop: None,
            // HIGH_QUALITY_CUBIC can't place the bitmap through a non-finite matrix entry, as for an image brush below.
            fail: (interpolation == 5 && transform.is_some_and(|m| !m.iter().all(|v| v.is_finite()))).then_some(E_INVALIDARG),
            batch: 56,
            rows: Some(2 + (opacity != 1.0) as u32),
        }
    }

    /// `CreateImageBrush`. A bitmap image is cropped to `source` (texels) and sampled as a bitmap brush
    /// with the crop's top-left at the brush origin. An effect or command list follows native's
    /// Native's image-brush graph: the image is realized
    /// over a rounded pixel rect (BorderRect: that rect plus the extend modes) and mapped onto the
    /// exact `source` rect, whose top-left is the brush origin (AffineTransform, brush→device):
    ///   * effect: `source·dpi/96` rounded half-up, realized at the context DPI, the rounded rect
    ///     stretched back onto the fractional one;
    ///   * command list: rendered resolution-independently at the brush's scale
    ///     (`ExtractScaleAndTranslate` of brush→device, `source` fitted onto its rounded device rect),
    ///     sampled LINEAR whatever the brush's interpolation.
    #[allow(clippy::too_many_arguments)]
    pub fn create_image_brush(&mut self, image: BrushImage, source: [f32; 4], extend: [u32; 2], interpolation: u32, opacity: f32, transform: Option<[f32; 6]>) -> PixelBrush {
        let (bitmap, list) = (matches!(image, BrushImage::Bitmap(_)), matches!(image, BrushImage::CommandList(_)));
        let mut pb = PixelBrush { batch: 80, ..self.image_brush(image, source, extend, interpolation, opacity, transform) };
        if bitmap {
            if let Brush::Bitmap { image_source_meta, .. } = &mut pb.brush {
                *image_source_meta = Some((source, transform.unwrap_or(crate::geometry::IDENTITY)));
            }
        }
        // What it was made from, for printing.
        if let Some(crate::brush::BrushDef::Bitmap { image, .. }) = &mut pb.def {
            let s = [source[0].min(source[2]), source[1].min(source[3]), source[0].max(source[2]), source[1].max(source[3])];
            *image = Some(std::rc::Rc::new(crate::brush::ImageSource { source: s, xform: transform.unwrap_or(crate::geometry::IDENTITY), extend, bitmap, list }));
        }
        pb
    }

    fn image_brush(&mut self, image: BrushImage, source: [f32; 4], extend: [u32; 2], interpolation: u32, opacity: f32, transform: Option<[f32; 6]>) -> PixelBrush {
        // HIGH_QUALITY_CUBIC can't place a bitmap or effect through a non-finite brush matrix: a draw with
        // the brush fails with E_INVALIDARG, ahead of INTERMEDIATE_TOO_LARGE (r24 29252; VM: NaN or inf in
        // any slot, translation included; other modes draw nothing, and a command list never fails).
        let hq_matrix = interpolation == 5
            && !matches!(image, BrushImage::CommandList(_))
            && transform.is_some_and(|m| !m.iter().all(|v| v.is_finite()));
        // `D2DImageBrush::CloneBrushIntoMemory` normalises an inverted source rect.
        let s = [source[0].min(source[2]), source[1].min(source[3]), source[0].max(source[2]), source[1].max(source[3])];
        if let BrushImage::Bitmap(b) = image {
            // d2d1 draws an image brush over a bitmap as a plain bitmap brush when its source rect, in the bitmap's
            // pixels, is the whole bitmap or a whole-pixel sub-rect of it. It is still an image brush: a non-finite
            // matrix entry voids it (unlike a plain CreateBitmapBrush).
            let (kx, ky) = (b.dpi.0 / 96.0, b.dpi.1 / 96.0);
            let px = [s[0] * kx, s[1] * ky, s[2] * kx, s[3] * ky];
            let fast = crate::bitmap::fast_path_bitmap(px, [b.width, b.height], extend, interpolation, false, true);
            let m = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            let (brush_m, ext) = match fast {
                // A whole-bitmap source d2d1 does not convert (ANISOTROPIC, HIGH_QUALITY_CUBIC) goes through the image
                // brush's effect graph, which samples the whole bitmap through that filter as the bitmap brush does.
                // ponytail: modelled by the bitmap brush; our graph route is not faithful for these filters.
                crate::bitmap::FastPathBitmap::None if px == [0.0, 0.0, b.width as f32, b.height as f32] => (Some(transform), extend),
                crate::bitmap::FastPathBitmap::None => (None, extend),
                crate::bitmap::FastPathBitmap::Copy => (Some(transform), extend),
                // The sub-rect's top-left (in DIPs) is the brush origin.
                crate::bitmap::FastPathBitmap::Scaled(r) => {
                    let (l, t) = (r[0] / kx, r[1] / ky);
                    (Some(Some([m[0], m[1], m[2], m[3], m[4] - (l * m[0] + t * m[2]), m[5] - (l * m[1] + t * m[3])])), [0, 0])
                }
            };
            if let Some(bm) = brush_m {
                let mut pb = self.create_bitmap_brush(b, ext, interpolation, opacity, bm);
                pb.brush.set_origin(crate::brush::BrushOrigin::BitmapImage);
                if let crate::bitmap::FastPathBitmap::Scaled(r) = fast {
                    let (iw, ih) = (1.0 / b.width as f32, 1.0 / b.height as f32);
                    pb.brush.set_clamp([iw * (r[0] + 0.5), ih * (r[1] + 0.5), iw * (r[2] - 0.5), ih * (r[3] - 0.5)]);
                }
                pb.fail = hq_matrix.then_some(E_INVALIDARG);
                return pb;
            }
        }
        let user = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let round = |v: f32| (v + 0.5).floor(); // native's cvtss2si + "−0.5 ⇒ +1": round half up
        let (dx, dy) = (self.dpi.0, self.dpi.1);
        // A command list under a brush whose 2×2 collapses to zero puts its whole source rect on one device point. Direct2D
        // renders the list into one atlas texel covering that rect (each primitive's AA coverage on 8 sample columns,
        // composited in order) and every pixel samples texel (0, 0): a constant, not the singular brush's void (recap-f 7284).
        if let BrushImage::CommandList(l) = image {
            let at_origin = [user[0], user[1], user[2], user[3], user[4] - s[0] * user[0] - s[1] * user[2], user[5] - s[0] * user[1] - s[1] * user[3]];
            // MULTI_SAMPLE_LINEAR and ANISOTROPIC keep the singular void (r23 28483, 28902).
            if !matches!(interpolation, 3 | 4) && self.brush_to_device(Some(at_origin))[..4] == [0.0; 4] && s[2] > s[0] && s[3] > s[1] {
                let (kx, ky) = (1.0 / (s[2] - s[0]), 1.0 / (s[3] - s[1]));
                let texel = self.realize_list_px(l, [kx, ky, -s[0] * kx, -s[1] * ky], [1, 1]);
                return PixelBrush { rows: None, ..self.create_bitmap_brush(&texel, [0, 0], 0, opacity, Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])) };
            }
        }
        // `r`: the rounded pixel rect; `tb` = [ax, ay, bx, by]: texel (relative to r) → brush space.
        let mut hq_fail = hq_matrix;
        let (r, tb, interp) = match image {
            // A bitmap's source rect is in its own texels: rounded, stretched onto the exact rect, and
            // transparent past the bitmap (r5 5930: a WRAP tile of 24.04×39.23 over a 7×8 bitmap).
            BrushImage::Effect(_) | BrushImage::Bitmap(_) => {
                let (dx, dy) = if let BrushImage::Bitmap(b) = image { b.dpi } else { (dx, dy) };
                let e = [dx * s[0] / 96.0, dy * s[1] / 96.0, dx * s[2] / 96.0, dy * s[3] / 96.0];
                // HIGH_QUALITY_CUBIC can't size an image whose scaled source edge overflowed: a draw with the
                // brush fails with E_INVALIDARG (r24 29306, 29974; VM: a bitmap's edge fails from FLT_MAX/96
                // whatever the context dpi, brush matrix or extend; other modes draw nothing).
                hq_fail |= interpolation == 5 && !e.iter().all(|v| v.is_finite());
                let r = e.map(round);
                // Stretch the rounded rect onto the exact one: px' = k·px + o (f64, then f32).
                let k = |a: f32, b: f32, ra: f32, rb: f32| ((b - a) as f64 / (rb - ra) as f64) as f32;
                let (kx, ky) = (k(e[0], e[2], r[0], r[2]), k(e[1], e[3], r[1], r[3]));
                let (ox, oy) = ((e[0] as f64 - kx as f64 * r[0] as f64) as f32, (e[1] as f64 - ky as f64 * r[1] as f64) as f32);
                let tb = [kx * 96.0 / dx, ky * 96.0 / dy, (kx * r[0] + ox) * 96.0 / dx - s[0], (ky * r[1] + oy) * 96.0 / dy - s[1]];
                (r, tb, interpolation)
            }
            BrushImage::CommandList(_) => {
                let (r, tb) = Self::image_device_scale_realize(&self.list_brush_device(s, &user), s);
                (r, tb, 1)
            }
        };
        let (w, h) = ((r[2] - r[0]).max(0.0), (r[3] - r[1]).max(0.0));
        let win = self.image_brush_window([w, h], tb, &user);
        // Saturating: a 1e12 brush scale puts `r` past i32 (9-corpus seed 130 creates one, never draws it).
        // ponytail: drawing with such a brush is unverified against native; probe it if a seed ever does.
        let px: [i32; 4] = std::array::from_fn(|k| (r[k % 2] as i32).saturating_add(win[k]));
        // Creating the brush renders nothing into the frame's atlas set; its draws realize it there (r30 42882: a list brush's
        // creation realized its HQ fills, whose slots pushed a later fill's off the atlas origins native keeps them at).
        let set = (self.atlas.pool_used, self.atlas.format, self.atlas.precision, self.atlas.set.borrow().clone(), self.atlas.slots.len());
        let mut bm = match image {
            // A brush's realization at its creation renders nothing natively: the fills render it.
            BrushImage::Effect(e) => {
                let prev = crate::effects::BRUSH_CREATING.with(|c| c.replace(true));
                let t = self.realize_effect_px(e, px);
                crate::effects::BRUSH_CREATING.with(|c| c.set(prev));
                t
            }
            BrushImage::CommandList(l) => {
                // DIP → texel: the fitted q = k·p + o, less the window's origin.
                let (kx, ky) = (1.0 / tb[0], 1.0 / tb[1]);
                let (ox, oy) = (r[0] - kx * (tb[2] + s[0]), r[1] - ky * (tb[3] + s[1]));
                // Its draws leave the context's error as it was: creating the brush renders nothing natively (r30 42359: a
                // list brush made under a 3.4e38 matrix entry, where the list's HIGH_QUALITY_CUBIC fills cannot be placed, S_OK).
                let latched = (self.error, self.err_tags);
                let t = self.realize_list_px(l, [kx, ky, ox - px[0] as f32, oy - px[1] as f32], [px[2] - px[0], px[3] - px[1]]);
                (self.error, self.err_tags) = latched;
                t
            }
            // Texels past the bitmap are transparent whatever its alpha mode: a STRAIGHT bitmap is made premultiplied, and an
            // IGNORE one keeps its stored alpha, before the crop pads it, or its padding would sample as opaque black (r27 32016).
            BrushImage::Bitmap(b) => b.as_cropped_bgra8().crop(px.map(|v| v as f32)),
        };
        (self.atlas.pool_used, self.atlas.format, self.atlas.precision) = (set.0, set.1, set.2);
        *self.atlas.set.borrow_mut() = set.3;
        self.atlas.slots.truncate(set.4);
        if bm.width == 0 || bm.height == 0 {
            bm = Bitmap { width: 1, height: 1, premul_bgra: vec![0; 4], format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: self.dpi };
        }
        let (ax, ay) = (tb[0], tb[1]);
        let (bx, by) = (tb[2] + ax * win[0] as f32, tb[3] + ay * win[1] as f32);
        let mut m = [ax * user[0], ax * user[1], ay * user[2], ay * user[3], bx * user[0] + by * user[2] + user[4], bx * user[1] + by * user[3] + user[5]];
        // `create_image_brush` already folds the source's dpi into `m` (the realized tile is placed in
        // device space here), so the realized intermediate must sample 1:1 — reset its dpi to 96 so
        // `create_bitmap_brush`'s texel→DIP scale is a no-op and does not double-apply the dpi.
        bm.dpi = (96.0, 96.0);
        let mut extend = extend;
        // A command list whose brush collapses one source axis (a zero column) realizes that axis as one texel over the
        // whole source, and every pixel samples it there: a unit column clamped to that texel, not the singular void (sc88).
        if let (BrushImage::CommandList(_), false) = (&image, matches!(interpolation, 3 | 4)) {
            for k in 0..2 {
                let j = 2 * k;
                if m[j] == 0.0 && m[j + 1] == 0.0 && (m[2 - j] != 0.0 || m[3 - j] != 0.0) {
                    (m[j], m[j + 1]) = if k == 0 { (m[3], -m[2]) } else { (-m[1], m[0]) };
                    extend[k] = 0;
                }
            }
        }
        let mut pb = self.create_bitmap_brush(&bm, extend, interp, opacity, Some(m));
        // An image brush realizes through the full matrix, so a non-finite entry voids it (per kind).
        pb.brush.set_origin(match &image {
            BrushImage::CommandList(_) => crate::brush::BrushOrigin::OtherImage,
            _ => crate::brush::BrushOrigin::StagedImage,
        });
        // A source rect that rounds to the whole bitmap leaves the crop nothing to cut, so the Border sits on the bitmap
        // and collapses into it: the fill samples the bitmap's own texture through the stretched matrix, with no
        // intermediate (VM DDI of CUBIC WRAP fills of a 1x6 bitmap under source rects rounding to it: only the bitmap
        // and the target are bound; one rounding to rows 0-4 or 1-4 draws its cells into a 512 texture first).
        let collapses = matches!(image, BrushImage::Bitmap(b) if r == [0.0, 0.0, b.width as f32, b.height as f32]) && win == [0, 0, w as i32, h as i32];
        // Like an effect image, the bitmap's tile is drawn from a power-of-two (≥512) atlas.
        if let (BrushImage::Bitmap(_), false, Brush::Bitmap { texture_size, shader_draw, .. }) = (&image, collapses, &mut pb.brush) {
            *texture_size = [bm.width, bm.height].map(|v| v.next_power_of_two().max(512));
            *shader_draw = true;
        }
        // The image's own pixels within the realized window; past them a source rect holds transparent padding.
        let image_px = match &image {
            BrushImage::Bitmap(b) => Some([0.0, 0.0, b.width as f32, b.height as f32]),
            BrushImage::Effect(e) => e.intrinsic_bounds(),
            BrushImage::CommandList(_) => None,
        };
        if let (Some(b), Brush::Bitmap { content, .. }) = (image_px, &mut pb.brush) {
            let b = b.map(|v| v as i32);
            // Saturating: an unbounded effect's bounds and window sit at the i32 limits.
            *content = Some([b[0].max(px[0]).saturating_sub(px[0]), b[1].max(px[1]).saturating_sub(px[1]), b[2].min(px[2]).saturating_sub(px[0]), b[3].min(px[3]).saturating_sub(px[1])]);
        }
        // A command list's realization is an atlas too: geometry fills sample it in texels (r5 5592).
        if let (BrushImage::CommandList(_), Brush::Bitmap { texture_size, .. }) = (&image, &mut pb.brush) {
            *texture_size = [bm.width, bm.height].map(|v| v.next_power_of_two().max(512));
        }
        if let (BrushImage::Bitmap(_), true, false) = (&image, win == [0, 0, w as i32, h as i32], collapses) {
            let dpi = if let BrushImage::Bitmap(b) = image { b.dpi } else { self.dpi };
            pb.crop = Some(ImageCrop { tile: px, texels: std::rc::Rc::new(bm.clone()), m, extend, interp, opacity, made: (source, transform, dpi), list: false, list_src: None, first_precision: Default::default() });
        }
        // A command list's realized texels are drawn per draw from their cells as a bitmap's are, through the image-brush graph
        // an effect image takes (VM DDI of a rotated CUBIC bitmap brush fill in a list under a WRAP x CLAMP list brush: the
        // list's cells in the frame's atlas, the fill's quad through the texels' own matrix to device).
        if let (BrushImage::CommandList(l), true) = (&image, win == [0, 0, w as i32, h as i32]) {
            let src = Some(((*l).clone(), self.list_brush_device(s, &user)));
            pb.crop = Some(ImageCrop { tile: px, texels: std::rc::Rc::new(bm.clone()), m, extend, interp, opacity, made: (source, transform, self.dpi), list: true, list_src: src, first_precision: Default::default() });
        }
        if let (BrushImage::Effect(e), true) = (image, win == [0, 0, w as i32, h as i32]) {
            pb.image = Some(std::rc::Rc::new(ImageBrushDef { effect: e.clone(), tile: px, m, extend, interp, opacity, made: (source, transform, self.dpi), first_precision: Default::default() }));
        }
        if hq_fail {
            pb.fail = Some(E_INVALIDARG);
        }
        // Not the fast path's bitmap brush: the fill is an operation of the deferred image context.
        pb.rows = None;
        pb
    }

    /// Native realizes an effect image brush per draw (d2d1 `BrushRedirection`): from the draw's device
    /// rect `d` it maps back the need region (`CBrushTransformNode::MapOutputRectToInputRects`: the
    /// pixel-centre inset rect through the inverse matrix, padded by the filter reach), renders the
    /// BorderRect output there — the effect's last pass drawn as border cells (a nine-grid when both
    /// axes CLAMP), or past 25 tiles (`ShouldUseVsAndPsForBorder`) the Border shader over the tile —
    /// and the draw samples that intermediate through the AffineTransform matrix. Text samples it on
    /// WARP's unit-triangle plane.
    /// `None` keeps the brush realized at creation.
    pub(crate) fn image_brush_for_draw(&mut self, brush: &PixelBrush, d: [i32; 4], text: bool, latch: bool) -> Option<PixelBrush> {
        self.image_brush_for_draw_as(brush, d, text, latch, false)
    }

    /// [`Self::image_brush_for_draw`] for a draw that is a `FillRectangle` (`rect`).
    /// An effect image brush filling again in the same batch, no other draw between, realizes at the precision it first drew
    /// at there, as a crop's fill does (VM: r30 42759's HQ Affine2D brush filling a rect at precision 0, then an ellipse at 4,
    /// both strips BGRA8). A draw between ends the batch (r30 42735: two DrawBitmaps between a blur brush's precision-0 and
    /// precision-2 fills, the second at its own precision).
    pub(crate) fn image_brush_for_draw_as(&mut self, brush: &PixelBrush, d: [i32; 4], text: bool, latch: bool, rect: bool) -> Option<PixelBrush> {
        let saved = self.buffer_precision;
        if let Some(def) = brush.image.as_ref() {
            let (generation, at, p) = def.first_precision.get();
            let p = if generation == self.atlas.generation && (at == self.prims || at + 1 == self.prims) { p } else { saved };
            def.first_precision.set((self.atlas.generation, self.prims, p));
            self.buffer_precision = p;
        }
        let r = self.image_brush_for_draw_in(brush, d, text, latch, rect);
        self.buffer_precision = saved;
        r
    }

    fn image_brush_for_draw_in(&mut self, brush: &PixelBrush, d: [i32; 4], text: bool, latch: bool, rect: bool) -> Option<PixelBrush> {
        use crate::effects::builtin::filters::{border_ps, BorderCells};
        if let Some(crop) = brush.crop.clone() {
            return self.crop_brush_for_draw(brush, &crop, d, text, rect);
        }
        let def = brush.image.as_ref()?;
        if d[2] <= d[0] || d[3] <= d[1] {
            return None;
        }
        // The brush takes the effect's pixels under the draw's DPI, whatever the DPI it was made under: a draw (or a layer's
        // pop) at another DPI makes it again (r27 32679: a Border brush made at 96 dpi and drawn at 48 and 192, 292 and
        // 2657 px to 0; its layer opacity brush pushed at 48x192, 801 px to 230 VM g60).
        // ponytail: a brush realized at creation over a window of a huge tile (no per-draw definition) keeps its DPI.
        if def.made.2 != self.dpi {
            let (source, transform, _) = def.made;
            let b = self.create_image_brush(BrushImage::Effect(&def.effect.clone()), source, def.extend, def.interp, def.opacity, transform);
            return self.image_brush_for_draw_as(&b, d, text, latch, rect).or(Some(b));
        }
        let tile = def.tile;
        let fwd = self.image_affine(def.made.0, def.made.1, self.dpi);
        let inv = Self::forward_inverse(tile, fwd)?;
        if latch && self.image_brush_border_too_large(def.extend, tile, &inv, d) {
            // A command list playing back draws nothing with it but leaves the context's error as it was (VM: r47 47769's
            // MIRROR x WRAP effect brush at scale 1e-6 under a 1e6 world in a list, S_OK).
            if !self.in_replay() {
                self.process_new_error(INTERMEDIATE_TOO_LARGE);
            }
            return None;
        }
        // A need too large to realize (a brush minified to a speck: scale 1e-3 to 1e-6) is the Border shader over the
        // tile itself, the draw's pixel shader sampling the tile through the brush's extend modes (sc154, sc162-sc165:
        // CLAMP, WRAP and MIRROR at those scales within 1, where the realized need drew nothing).
        // A magnifying ANISOTROPIC brush samples its cells in the atlas too, through the quad's adjugate phase (VM DDI of a
        // magnified ColorMatrix brush at 72 dpi: the anisotropic draw reads the 512 atlas, cb0 adj(F), base (v - origin)/512),
        // unless its Border collapses onto a bitmap the graph leaves as it is, the tile that whole bitmap, which the draw then
        // samples through the Border's address modes (the same brush at 96 dpi: the 20x9 bitmap read MIRROR x CLAMP).
        // ponytail: d2d1 also keeps the cells for a WRAP or MIRROR need past its texture wrap count; unprobed here.
        // A brush over a Border straight over a bitmap, its source that whole bitmap, samples the bitmap itself through its own
        // extend modes and filter: Direct2D collapses the bitmap into the brush, so the Border renders no cells and takes no slot of
        // the frame atlas (VM DDI of r30 42517: op 5's NEAREST MIRROR x MIRROR brush over a WRAP x CLAMP Border of a 7x7 bitmap,
        // source [0, 0, 7, 7], draws into no atlas, and an HQ fill's pass later sits at x 10 of the frame atlas, beside a
        // DrawImage's 10x7 copy, not past its cells; VM probes of that brush at each of the six filters, exact).
        if def.effect.border_of_bitmap().is_some_and(|(b, _)| tile == [0, 0, b.width as i32, b.height as i32]) {
            let t = self.realize_effect_px(&def.effect, tile);
            return Some(self.create_bitmap_brush(&t, def.extend, def.interp, def.opacity, Some(def.m)));
        }
        let collapses = def.effect.passthrough_size().is_some_and(|s| tile == [0, 0, s[0], s[1]]);
        let aniso_mag = def.interp == 4 && aniso_mip_grid(&inv).is_none() && !collapses;
        let mut need = Self::image_brush_need(&inv, &fwd, def.interp, d, aniso_mag)?;
        // An ANISOTROPIC Border CLAMP on both axes is realized from the tile's corner, less its offset from the mip grid, to
        // the need's far side, the texture's CLAMP address covering the rest, as a bitmap brush's is (VM DDI of a CLAMP blur
        // brush minified 4x: the anisotropic draw's base from the tile's (4, 4)).
        if let (4, [0, 0], Some(n), Some(grid)) = (def.interp, def.extend, need.as_mut(), aniso_mip_grid(&inv)) {
            let v = [n[0].max(tile[0]), n[1].max(tile[1]), n[2].min(tile[2]), n[3].min(tile[3])];
            if v[0] < v[2] && v[1] < v[3] {
                n[0] = v[0] - (v[0] - n[0]).rem_euclid(grid);
                n[1] = v[1] - (v[1] - n[1]).rem_euclid(grid);
            }
        }
        let nsize = need.map_or([i32::MAX; 2], |n| [n[2] - n[0], n[3] - n[1]]);
        let Some(n) = need else {
            let t = self.realize_effect_px(&def.effect, tile);
            let mut pb = self.create_bitmap_brush(&t, def.extend, def.interp, def.opacity, Some(def.m));
            if let Brush::Bitmap { texture_size, shader_draw, .. } = &mut pb.brush {
                *texture_size = [t.width, t.height].map(|v| v.next_power_of_two().max(512));
                *shader_draw = true;
            }
            return Some(pb);
        };
        let shader = border_shader(tile, n, def.extend);
        // A HIGH_QUALITY_CUBIC brush that no axis shrinks samples the cells a pass below its cubic quad, as a crop's does
        // (VM DDI of r30 42651's sheared blur-free 2D affine brush filling an ellipse: the effect pass, the Border cells,
        // then the 9-tap cubic quad). Its quad is the CUBIC shader, so its cells are float above 8bpc as a CUBIC fill's are.
        let hq_cells = def.interp == 5 && !text && crate::brush::hq_scales(&fwd).iter().all(|s| *s >= 1.0);
        // Above 8bpc the Border's output is an intermediate of the draw's buffer precision, which a CUBIC or MULTI_SAMPLE_LINEAR
        // fill, and a LINEAR FillRectangle's quad, samples at that precision through the float sampler, as a crop's cells (VM
        // DDI of r30 42662's CUBIC Border brush at precision 4: its cells in a 16bpc float atlas, the cubic pixel shader
        // filtering them in float). A LINEAR geometry fill's extension kernel reads them as bytes (r30 42220 at precision 4:
        // exact through the byte cells, 398 px off through the float ones), but at 8bpc sRGB the intermediate is an sRGB
        // texture of bytes, which it reads decoded (r30 42442's ColorMatrix brush filling a path at precision 2: 1080 px to 0
        // through the sRGB cells). At 16bpc UNORM it reads them in that format too: WARP's bitmap-brush blit takes 8-bit UNORM
        // textures only, so a 16-bit one goes through the brush's shader (r30 42499's skewed ColorMatrix brush filling a rect
        // geometry at precision 3: 89 px to 0 through the 16-bit cells).
        // At 16bpc float a LINEAR FillRectangle's blit reads them in float too, though a geometry's fill reads bytes (VM DDI
        // and atlas readbacks of r30 42255's LINEAR blur brush filling a rect at precision 4: the Border pass into a 16bpc
        // float atlas and no draw for the fill; 297 px to 0 through the float cells).
        // ponytail: NEAREST, HIGH_QUALITY_CUBIC and a cell-drawn ANISOTROPIC keep the byte cells; unprobed in float.
        let rect_call = crate::brush::RECT_CALL.with(|c| c.get());
        let float_cells = (matches!(def.interp, 2 | 3) || hq_cells || (def.interp == 1 && (rect || rect_call || matches!(self.buffer_precision, 2 | 3)))) && self.buffer_precision >= 2;
        // Above 8bpc an ANISOTROPIC brush's Border quad copies the effect's output at the buffer precision, which its mips and
        // its sample keep (VM DDI of r30 42887's ColorMatrix brush at precision 4: the effect, the Border quad and the three
        // mips all in R16G16B16A16_FLOAT, the anisotropic sample drawn into an f16 intermediate; 949 px to 33).
        let float_aniso = shader && def.interp == 4 && self.buffer_precision >= 2;
        // The Border's shader pass reads the effect's output at the buffer precision too, so float cells come from the float
        // output, not its bytes (VM DDI and atlas readbacks of r30 42383's CUBIC SOFT-blur brush at precision 3: the blur's
        // output in R16G16B16A16_UNORM equal to ours in every channel, then the Border pass into a 16-bit atlas).
        let bm = if float_aniso || (shader && float_cells) {
            let t = self.realize_effect_px_highp(&def.effect, tile);
            let px = crate::effects::builtin::filters::border_ps_f(&t, [tile[0], tile[1]], n, def.extend);
            let mut data = Vec::with_capacity(px.len() * 16);
            for c in px { for v in crate::effects::quantize_to(self.buffer_precision, c) { data.extend_from_slice(&v.to_le_bytes()); } }
            Bitmap { width: nsize[0] as u32, height: nsize[1] as u32, premul_bgra: data, format: d2d_types::abi::DXGI_FORMAT_R32G32B32A32_FLOAT, alpha: t.alpha, dpi: t.dpi }
        } else if shader {
            let t = self.realize_effect_px(&def.effect, tile);
            border_ps(&t, [tile[0], tile[1]], n, def.extend).bitmap
        } else {
            let cells = BorderCells { origin: [n[0], n[1]], size: nsize, cells: border_cells(tile, n, def.extend) };
            // The border asks its input for what the need folds onto (d2d1's border transform), which places the blur's passes.
            let request = border_request(tile, n, def.extend);
            match self.realize_effect_cells(&def.effect, tile, request, cells) {
                Some(bm) => bm,
                // The cells copy the effect's output as its graph stores it, at the buffer precision for a float sample, not
                // its bytes (VM: r30 42563's ColorMatrix brush at precision 3, a texel scaled by the opacity rounding from its
                // 16-bit value).
                None => {
                    // A CLAMP axis whose need lies wholly past the tile shows only clamped cells, drawn with that coordinate
                    // pinned ([`crate::effects::builtin::transform::ANISO_PIN`]).
                    let pin: [bool; 2] = core::array::from_fn(|k| def.extend[k] == 0 && (n[k] >= tile[k + 2] || n[k + 2] <= tile[k]));
                    let prev = crate::effects::builtin::transform::ANISO_PIN.with(|c| c.replace(pin));
                    let px = self.realize_effect_px_for_border(&def.effect, tile, request, float_cells);
                    crate::effects::builtin::transform::ANISO_PIN.with(|c| c.set(prev));
                    border_fill(&px, tile, n, def.extend)
                }
            }
        };
        let (dx, dy) = ((n[0] - tile[0]) as f32, (n[1] - tile[1]) as f32);
        let a = def.m;
        let mi = [a[0], a[1], a[2], a[3], a[0] * dx + a[2] * dy + a[4], a[1] * dx + a[3] * dy + a[5]];
        let bm = if float_cells {
            let mut data = Vec::with_capacity(bm.width as usize * bm.height as usize * 16);
            for y in 0..bm.height as i32 {
                for x in 0..bm.width as i32 {
                    for v in crate::effects::quantize_to(self.buffer_precision, bm.texel_rgba(x, y)) { data.extend_from_slice(&v.to_le_bytes()); }
                }
            }
            Bitmap { width: bm.width, height: bm.height, premul_bgra: data, format: d2d_types::abi::DXGI_FORMAT_R32G32B32A32_FLOAT, alpha: bm.alpha, dpi: bm.dpi }
        } else {
            bm
        };
        let mut pb = self.create_bitmap_brush(&bm, [0, 0], def.interp, def.opacity, Some(mi));
        if float_aniso { pb.brush.set_intermediate_precision(self.buffer_precision); }
        if let Brush::Bitmap { transform, to_source, texture_size, image_frame, .. } = &mut pb.brush {
            // The realization's texel (0, 0) is the image's pixel at the need's origin, placed through the graph's matrix.
            let o = [n[0] as f32, n[1] as f32];
            *transform = [fwd[0], fwd[1], fwd[2], fwd[3], (o[0] * fwd[0] + o[1] * fwd[2]) + fwd[4], (o[0] * fwd[1] + o[1] * fwd[3]) + fwd[5]];
            *to_source = crate::brush::invert(transform);
            *image_frame = Some((fwd, [n[0], n[1]]));
            // The realization lives in a power-of-two (≥512) atlas, which AlphaBlt normalizes by.
            *texture_size = [bm.width, bm.height].map(|v| v.next_power_of_two().max(512));
            if text {
                *to_source = crate::warp::plane::warp_fit_affine(to_source);
            }
        }
        // A CUBIC fill, or a LINEAR one that is a FillRectangle or goes through a rotated or skewed matrix (an axis-aligned
        // FillGeometry is a blit: the DDI holds no draw for it, where the same rect's FillRectangle draws the quad onto the
        // target whatever its scale or offset, VM g95), draws the cells from the frame's atlas (past 25 tiles from the
        // Border shader's own power-of-two intermediate at its origin) as a cropped bitmap's: the vertex shader phases each
        // quad vertex through the graph matrix's adjugate in the image's frame over the vertex's own base,
        // `(v − origin)·(1/size)` with the origin the image pixel at the atlas's texel (0, 0) (VM DDI of a rotated blur
        // brush: the constants adj(F) and det(F), the base from the need's origin). So does a MULTI_SAMPLE_LINEAR
        // FillRectangle on that route, its four taps along the quad's plane, where its FillGeometry, rotated or not, and a
        // fractional rect sample the atlas row (VM g100: rotated and axis-aligned blur brushes, rect and ellipse fills).
        let quad = def.interp == 2 || (def.interp == 1 && (rect || fwd[1] != 0.0 || fwd[2] != 0.0)) || (def.interp == 3 && rect) || aniso_mag || hq_cells;
        // Past 25 tiles a LINEAR brush's geometry fill is redirected to its Border's output, as a crop's is: the fill reads
        // the Border's quad in the frame's atlas through the atlas row, drawing no quad of its own (VM DDI of r30 42376's
        // effect brush ellipse: the Border quad on the atlas's shelf, then no draw for the fill). A FillRectangle keeps
        // drawing its quad.
        let redirected = shader && def.interp == 1 && !rect;
        // A NEAREST fill samples the realization as it is, but its Border is drawn into the frame's atlas all the same, where
        // it takes a slot: past 25 tiles as one quad (VM DDI of r30 42775: a NEAREST Shadow brush's 188x59 Border quad at the
        // atlas origin, the next fill's intermediate beside it), below as its cells (VM DDI of r30 42553: a NEAREST crop
        // brush's 65 cells over 183x62 at the origin, the next CUBIC fill's cells at x 183).
        if def.interp == 0 && !text {
            let _ = self.atlas_alloc(nsize[0], nsize[1]);
        }
        // A LINEAR blit draws its Border cells into the frame's atlas all the same, where they take a slot (VM DDI of r30
        // 42703: an axis-aligned LINEAR fill's 5x11 cells at the atlas origin, a later HIGH_QUALITY_CUBIC DrawImage's
        // placement beside them at x 5, 6 px to 0).
        if def.interp == 1 && !text && !shader && !(quad || redirected) {
            let _ = self.atlas_alloc(nsize[0], nsize[1]);
        }
        // A MULTI_SAMPLE_LINEAR fill that draws no quad (a geometry, or a rect off full opacity or whole pixels) reads its
        // cells from the frame's atlas through the redirect's row, so they take a slot there (VM DDI of r30 42563's
        // ColorMatrix brush filling a rect at opacity 0.91: the Border cells drawn into the 512 atlas at its origin, then the
        // extension's geometry op over a row bit for bit the redirect's; 3 px to 0).
        let msl_row = def.interp == 3 && !quad;
        let slot = if !(quad || redirected || msl_row) || text { None }
            else if shader {
                // The Border shader's quad takes a slot of the frame's atlas when it fits, as cells do.
                Some(self.atlas_alloc(nsize[0], nsize[1]).map_or(([0, 0], (nsize[0].max(nsize[1]) as u32).next_power_of_two().max(512)), |at| (at, 512)))
            }
            else if hq_cells { self.atlas_pass_alloc(1, nsize[0], nsize[1]).map(|at| (at, 512)) }
            // An ANISOTROPIC magnification below full opacity realizes its quad a pass below the fill's own, which takes the
            // frame atlas's slot ([`Self::aniso_slot`]; VM DDI of r30 42906: three effect brush fills' realizations at x 0, 15
            // and 64 of one atlas, their fill quads at x 0, 40 and 136 of the frame atlas).
            else if aniso_mag && def.opacity < 1.0 { self.atlas_pass_alloc(1, nsize[0], nsize[1]).map(|at| (at, 512)) }
            else { self.atlas_alloc(nsize[0], nsize[1]).map(|at| (at, 512)) };
        if let Some((at, size)) = slot {
            // A redirected fill reads the slot through the redirect's row; the graph's own quad draws through the image's. A CUBIC
            // geometry fill collapses its graph's transform into the redirect too (Direct2D collapses a CUBIC or
            // MULTI_SAMPLE_LINEAR brush's transform for a command with one brush) and samples the redirected bitmap through
            // its row, where a FillRectangle draws the graph's quad and a redirected draw's intermediate renders the graph
            // itself (r30 42491: a skewed CUBIC MIRROR blur brush filling an arc, a cubic tap a step off through the image's
            // row; r46 46986's ink under a CUBIC brush keeps its intermediate's).
            let cubic_fill = def.interp == 2 && !rect && !BRUSH_INTERMEDIATE.with(|c| c.get());
            let row = if redirected || msl_row || cubic_fill {
                redirect_row(fwd, [n[0] - at[0], n[1] - at[1]], size as f32, self.redirect_world())
            } else {
                let o = [-at[0] as f32, -at[1] as f32];
                let b = [mi[0], mi[1], mi[2], mi[3], (o[0] * mi[0] + o[1] * mi[2]) + mi[4], (o[0] * mi[1] + o[1] * mi[3]) + mi[5]];
                hw_bitmap_row([size as f32; 2], b, self.device_transform().map(|v| v as f32))
            };
            pb.brush.set_atlas_cell(row, at, size, (fwd, d.map(|v| v as f32), [n[0] - at[0], n[1] - at[1]]));
            // Cells in the frame's atlas set are a block of it: a tap past them reads what the set drew there, as a crop's
            // do ([`crate::brush::Brush::set_cell_block`]).
            if size == 512 {
                let depth = if hq_cells || (aniso_mag && def.opacity < 1.0) { 2 } else { 1 };
                pb.brush.set_cell_block(depth, [at[0], at[1], at[0] + nsize[0], at[1] + nsize[1]]);
                // What the cells draw there, which a later intermediate's read past its own slot finds (VM DDI and atlas
                // readback of r47 47812: an HQ effect brush's cells at (0, 0) of the texture an ANISOTROPIC DrawImage's effect
                // takes next, read past that effect's cleared request).
                if let Brush::Bitmap { bitmap, .. } = &pb.brush {
                    let t = Rc::new(bitmap.clone());
                    let size = [t.width as i32, t.height as i32];
                    self.atlas.set.borrow_mut().record(depth, at, size, Rc::new(move |x, y| {
                        let v = t.texel_rgba(x, y);
                        [v[2], v[1], v[0], v[3]]
                    }));
                }
            }
            if aniso_mag && def.opacity < 1.0 && !hq_cells && !shader {
                pb.brush.set_fill_slot();
            }
            if redirected || msl_row {
                pb.brush.keep_cell_quad(false);
            }
        }
        Some(pb)
    }

    /// An image brush's need region over device rect `d` ([`Self::image_brush_for_draw`]): `d`'s pixel-centre inset rect
    /// through the inverse matrix `inv`, padded by the filter's reach and rounded. `None` when nothing can be sized;
    /// `Some(None)` for a need too large to realize as border cells (past 2^22 texels or outside ±1e6).
    /// A brush whose AffineTransform stays in its graph ([`kept_affine`]) takes that graph's need instead: its matrix
    /// transform maps the inset corners back through the adjugate of its matrix over the determinant, snaps each bound
    /// within 1e-4 of a whole texel and widens the floor and ceiling by its reach; a HIGH_QUALITY_CUBIC pre-scale in
    /// front (a Scale effect by `ps`, the matrix then `S(1/ps)·fwd`) maps that back per axis, `(v ± 0.5)/s` widened by
    /// the scaler's reach (1 at a unit scale, 4 above half, else `⌊2/s + 0.5⌋`).
    fn image_brush_need(inv: &[f32; 6], fwd: &[f32; 6], interp: u32, d: [i32; 4], aniso_cells: bool) -> Option<Option<[i32; 4]>> {
        // MULTI_SAMPLE_LINEAR maps the device rect's own corners, its taps spread over each pixel, not the pixel centres
        // (VM DDI of rotated blur brushes at 120 and 144 dpi: the Border drawn over the need from the corners, padded 1).
        let h = if interp == 3 { 0.0 } else { 0.5 };
        let inset = |v: i32, lo: i32| v as f32 + if v == lo { h } else { -h };
        let corners = [(d[0], d[1]), (d[2], d[1]), (d[0], d[3]), (d[2], d[3])].map(|(x, y)| (inset(x, d[0]), inset(y, d[1])));
        let kept = kept_affine(interp, fwd);
        let pts = match kept {
            None => corners.map(|(x, y)| [inv[0] * x + inv[2] * y + inv[4], inv[1] * x + inv[3] * y + inv[5]]),
            Some((_, ps)) => {
                let (kx, ky) = (1.0 / ps[0], 1.0 / ps[1]);
                let [a, b, c, d, e, f] = if ps == [1.0; 2] { *fwd } else { [fwd[0] * kx, fwd[1] * kx, fwd[2] * ky, fwd[3] * ky, fwd[4], fwd[5]] };
                let (det, tx, ty) = ((a * d) - (c * b), (c * f) - (e * d), (e * b) - (a * f));
                corners.map(|(x, y)| [((x * d + y * -c) + tx) / det, ((x * -b + y * a) + ty) / det])
            }
        };
        let lo = |k: usize| pts.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = |k: usize| pts.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let fit = |v: f32| v.is_finite() && v.abs() < 1e6;
        let (l, t, r, bt) = match kept {
            None => {
                let pad = match interp { 0 => 0.53125, 2 => 2.0, _ => 1.0 };
                (lo(0) - pad, lo(1) - pad, hi(0) + pad - 0.5, hi(1) + pad - 0.5)
            }
            Some((e, ps)) => {
                // The kept matrix transform's input, the Border's output, is unbounded, so d2d1 bounds the need by the mapped
                // corners whatever the matrix: rounded half up less its reach, and up from a half past it (d2d1's matrix
                // transform need for an infinite input; VM DDI of r30 42917's axis-aligned HIGH_QUALITY_CUBIC crop fills: needs
                // from (-38, -19) to (29, 117) and (-13, 12) to (5, 42); of r30 42527's rotated one: cells over (2, -13) to
                // (23, 13)).
                let m = [(lo(0) - e + 0.5).floor(), (lo(1) - e + 0.5).floor(), ((hi(0) + e) - 0.5).ceil(), ((hi(1) + e) - 0.5).ceil()];
                if ps == [1.0; 2] {
                    (m[0], m[1], m[2] - 0.5, m[3] - 0.5)
                } else {
                    let reach = |s: f32| if s > 1.0 { 2.0 } else if s == 1.0 { 1.0 } else if s > 0.5 { 4.0 } else { (2.0 / s + 0.5).floor() };
                    let (ex, ey) = (reach(ps[0]), reach(ps[1]));
                    ((m[0] + 0.5) / ps[0] - ex, (m[1] + 0.5) / ps[1] - ey, ((m[2] - 0.5) / ps[0] + ex) - 0.5, ((m[3] - 0.5) / ps[1] + ey) - 0.5)
                }
            }
        };
        if ![l, t, r, bt].into_iter().all(f32::is_finite) {
            return None;
        }
        let n = [l, t, r, bt].into_iter().all(fit).then(|| [(l + 0.5).floor() as i32, (t + 0.5).floor() as i32, r.ceil() as i32, bt.ceil() as i32]);
        // An ANISOTROPIC brush minifying past a texel a pixel takes its Affine2D's own need, as a bitmap brush's realization
        // does ([`crate::brush::Brush`]'s anisotropic bounds): the pixel centres grown by the one-texel footprint, the low
        // side rounded to nearest and the high side up from a half, then snapped to the mip grid of the coverage with a
        // block to spare within half a block. The mips the sampler blends are boxed from that need's origin (VM DDI of a
        // rotated MIRROR x WRAP blur brush: the Border realized over (10, 4)-(94, 120)).
        let n = if let (4, Some(grid)) = (interp, aniso_mip_grid(inv)) {
            n.map(|_| {
                let mut b = [0; 4];
                for c in 0..2 {
                    let (lo, hi) = ((lo(c) - 1.0).round_ties_even() as i32, ((hi(c) + 1.0) - 0.5).ceil() as i32);
                    b[c] = lo - lo.rem_euclid(grid);
                    b[c + 2] = hi + (-hi).rem_euclid(grid);
                    if lo - b[c] <= grid / 2 { b[c] -= grid; }
                    if b[c + 2] - hi <= grid / 2 { b[c + 2] += grid; }
                }
                b
            })
        } else if interp == 4 && aniso_cells {
            // A magnifying one drawn from its cells takes the same need, its pixel centres grown by the footprint and rounded so, with no mip grid
            // to snap to (VM DDI of a magnified ColorMatrix brush at 72 dpi: the Border over (-16, -11)-(10, 24), its centres
            // reaching 23.498 at the bottom).
            n.map(|_| core::array::from_fn(|k| if k < 2 { (lo(k) - 1.0).round_ties_even() as i32 } else { ((hi(k - 2) + 1.0) - 0.5).ceil() as i32 }))
        } else {
            n
        };
        let nsize = n.map_or([i32::MAX; 2], |n| [n[2] - n[0], n[3] - n[1]]);
        if nsize[0] <= 0 || nsize[1] <= 0 {
            return None;
        }
        Some(n.filter(|_| nsize[0] as i64 * nsize[1] as i64 <= 1 << 22))
    }

    /// Realize an image brush's input at the brush's DEVICE SCALE, not the full source resolution: the
    /// per-axis scale is the brush→device column magnitude, the source rect `s` rounds HALF-UP against it,
    /// and the source fits back onto the rounded rect. Returns the rounded realization rect `r` (device
    /// texels) and `tb` = [ax, ay, bx, by] mapping a texel in `r` back to brush space. A minifying brush
    /// therefore realizes a SMALL intermediate (the device footprint), which the filter then samples.
    /// Shared by the command-list brush realization and a minifying cropped bitmap brush.
    fn image_device_scale_realize(m: &[f32; 6], s: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        let round = |v: f32| (v + 0.5).floor(); // native cvtss2si + "−0.5 ⇒ +1": round half up
        let (sx, sy) = ((m[1] * m[1] + m[0] * m[0]).sqrt(), (m[3] * m[3] + m[2] * m[2]).sqrt());
        let mut r = [round(s[0] * sx + m[4]), round(s[1] * sy + m[5]), round(s[2] * sx + m[4]), round(s[3] * sy + m[5])];
        if r[0] > r[2] || r[2] - r[0] == 0.0 {
            r[2] += 1.0;
        }
        if r[1] > r[3] || r[3] - r[1] == 0.0 {
            r[3] += 1.0;
        }
        let fit = |a: f32, b: f32, ra: f32, rb: f32, scale: f32, t: f32| {
            // The source fits the rounded rect, a one-pixel one included (sc88: a 1e-6 brush samples its whole source
            // there); an empty source has nothing to fit and keeps the extracted scale (r20 25199 draws nothing).
            if b == a { return (scale, t); }
            let k = (rb - ra) as f64 / (b - a) as f64;
            (k as f32, (ra as f64 - a as f64 * k) as f32)
        };
        let (kx, ox) = fit(s[0], s[2], r[0], r[2], sx, m[4]);
        let (ky, oy) = fit(s[1], s[3], r[1], r[3], sy, m[5]);
        (r, [1.0 / kx, 1.0 / ky, (r[0] - ox) / kx - s[0], (r[1] - oy) / ky - s[1]])
    }

    /// A draw with a cropped bitmap image brush over device rect `d`. Its graph's border node passes through when the
    /// draw's need region lies inside the tile: the draw then samples the image itself, at its own size, through the brush
    /// (DDI: only the bitmap bound, no atlas). A need reaching past the tile renders the border cells into the frame's
    /// atlas, ahead of any slow-path DrawImage after it (DDI: a NEAREST CLAMP/MIRROR brush's 22x6 need, 18 texels of
    /// source and 4 clamped, at atlas texel 0, the next DrawImage's slot after it); that realization the creation-time
    /// crop already samples as. A LINEAR, CUBIC or MULTI_SAMPLE_LINEAR fill then addresses the cells at their slot;
    /// otherwise `None` keeps the creation-time brush and only the slot is taken here.
    /// ponytail: past 25 tiles (the Border shader over the tile) no slot is taken; a later image's filter reach landing
    /// on the slot does not reach the draw.
    /// A command-list image brush's brush→device matrix with source rect `s` at the brush origin (its realization's scale).
    fn list_brush_device(&self, s: [f32; 4], user: &[f32; 6]) -> [f32; 6] {
        self.brush_to_device(Some([user[0], user[1], user[2], user[3], user[4] - s[0] * user[0] - s[1] * user[2], user[5] - s[0] * user[1] - s[1] * user[3]]))
    }

    fn crop_brush_for_draw(&mut self, brush: &PixelBrush, crop: &ImageCrop, d: [i32; 4], text: bool, rect: bool) -> Option<PixelBrush> {
        if d[2] <= d[0] || d[3] <= d[1] {
            return None;
        }
        // A command list's image brush plays the list for the draw, which first renders the target's queue: the open atlas
        // set closes and the next intermediate opens a new one at the atlases' origins (VM DDI of r30 42242: a stroke's cells
        // at (0, 0), then a list brush's fill, then the next fills' cells at (0, 0) of the same atlas again).
        if crop.list { self.target_renders_queue(); }
        // A command list renders per draw at the scale of the draw's brush→device matrix, the world transform included: under
        // another than the brush was made at, it is made again for the draw (VM DDI of r30 42815: a LINEAR list brush made
        // under the identity, filled under a 0.2 rotated world, its cells 13x9 where the creation scale gave 46x27).
        if let Some((list, made)) = &crop.list_src {
            let (source, transform, _) = crop.made;
            let s = [source[0].min(source[2]), source[1].min(source[3]), source[0].max(source[2]), source[1].max(source[3])];
            if self.list_brush_device(s, &transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])) != *made {
                let nb = self.create_image_brush(BrushImage::CommandList(&list.clone()), source, crop.extend, crop.interp, crop.opacity, transform);
                let again = nb.crop.clone().filter(|c| c.list_src.as_ref().is_some_and(|(_, m)| m != made));
                return match again {
                    Some(c) => self.crop_brush_for_draw(&nb, &c, d, text, rect).or(Some(nb)),
                    None => Some(nb),
                };
            }
        }
        // A draw wholly outside the clip is culled before its brush realizes: no cells, nothing joining the frame's atlas set
        // (VM DDI of r27 32143: an MSL crop's stroke outside its layers' bounds draws nothing; the next fill's cells open an
        // sRGB8 atlas at the origin).
        if self.draw_clip_px().is_some_and(|c| d[0].max(c[0]) >= d[2].min(c[2]) || d[1].max(c[1]) >= d[3].min(c[3])) {
            return None;
        }
        let tile = crop.tile;
        // A list's LINEAR brush draws its quad, as an effect image brush does, for a FillRectangle or a rotated brush; any
        // other draw is the redirected blit of the brush realized at its creation.
        if crop.list {
            let f = self.image_brush_forward(tile, crop.m);
            if text || !(rect || f[1] != 0.0 || f[2] != 0.0) {
                return None;
            }
        }
        // A HIGH_QUALITY_CUBIC crop pre-scales and places its texels in the bitmap's pixel frame, as an effect image brush
        // does its image's (VM DDI of a mirrored crop fill: the placement's constants in the bitmap's frame).
        // A list's texels are its image's pixels at their realized scale, placed by their own matrix.
        let fwd = |dc: &Self| if crop.list { dc.image_brush_forward(tile, crop.m) } else { dc.image_affine(crop.made.0, crop.made.1, crop.made.2) };
        // An ANISOTROPIC crop's frame places its mip grid ([`Brush::aniso_bounds`]).
        let frame = ((matches!(crop.interp, 4 | 5) || crop.list) && !text).then(|| fwd(self));
        let framed = |mut pb: PixelBrush, at: [i32; 2]| {
            if let (Some(f), Brush::Bitmap { image_frame, .. }) = (frame, &mut pb.brush) { *image_frame = Some((f, at)); }
            pb
        };
        let inv = self.image_brush_inverse(tile, crop.m)?;
        let n = Self::image_brush_need(&inv, &self.image_brush_forward(tile, crop.m), crop.interp, d, false)??;
        if n[0] >= tile[0] && n[1] >= tile[1] && n[2] <= tile[2] && n[3] <= tile[3] {
            // ponytail: a list's need within its texels keeps the creation brush; its quad there is unprobed.
            if crop.list {
                return None;
            }
            // A need within the bitmap's own texels samples the bitmap itself, at its own size, not the tile with its
            // transparent padding (VM: an ANISOTROPIC fill's plane normalized over a 16x4 bitmap, not its 24x5 tile).
            let own = match &brush.brush {
                Brush::Bitmap { content: Some(c), .. } if [c[0], c[1], c[2], c[3]] != [0, 0, tile[2] - tile[0], tile[3] - tile[1]]
                    && n[0] >= tile[0] + c[0] && n[1] >= tile[1] + c[1] && n[2] <= tile[0] + c[2] && n[3] <= tile[1] + c[3] => Some(*c),
                _ => None,
            };
            let (texels, m) = match own {
                Some(c) => {
                    let (m, o) = (crop.m, [c[0] as f32, c[1] as f32]);
                    (crop.texels.crop(c.map(|v| v as f32)), [m[0], m[1], m[2], m[3], (o[0] * m[0] + o[1] * m[2]) + m[4], (o[0] * m[1] + o[1] * m[3]) + m[5]])
                }
                None => ((*crop.texels).clone(), crop.m),
            };
            let mut pb = self.create_bitmap_brush(&texels, crop.extend, crop.interp, crop.opacity, Some(m));
            if let (true, Brush::Bitmap { to_source, .. }) = (text, &mut pb.brush) {
                *to_source = crate::warp::plane::warp_fit_affine(to_source);
            }
            pb.brush.set_origin(crate::brush::BrushOrigin::StagedImage);
            let o = own.map_or([0; 2], |c| [c[0], c[1]]);
            return Some(framed(pb, [tile[0] + o[0], tile[1] + o[1]]));
        }
        // A Border CLAMP on both axes keeps its need as the intermediate's extent and its need cut to the tile as the
        // content. The frame's atlas set takes no intermediate wider or taller than 512 or with more than 128 pixels of
        // border on an axis; such a Border is its own surface at the origin, holding the need from the tile's origin on,
        // the near side reached by the texture's clamp (d2d1's render operation resolver and atlas set; VM DDI of r30
        // 42917's and 42624's rotated crop fills: cells from the tile's origin to the need's far edges, the tile at (0, 0),
        // no slot; a small need's full nine-grid stays in the atlas).
        let own_surface = border_extend(tile, crop.extend) == [0, 0] && n[0] < tile[2] && n[1] < tile[3] && n[2] > tile[0] && n[3] > tile[1] && {
            let (w, h) = (n[2] - n[0], n[3] - n[1]);
            let (cw, ch) = (n[2].min(tile[2]) - n[0].max(tile[0]), n[3].min(tile[3]) - n[1].max(tile[1]));
            w > 512 || h > 512 || w - cw > 128 || h - ch > 128
        };
        let n = if own_surface { [n[0].max(tile[0]), n[1].max(tile[1]), n[2], n[3]] } else { n };
        let ns = [n[2] - n[0], n[3] - n[1]];
        // Past 25 tiles the Border shader realizes the whole need in one quad, which a LINEAR, CUBIC or MULTI_SAMPLE_LINEAR
        // fill samples as it samples cells in the atlas: in a slot of the frame's atlas when the need fits it, else in its
        // own square power-of-two intermediate (at least 512), the need at its origin (VM DDI of CUBIC crop fills, needs 360
        // to 1787 texels: 512, 1024 and 2048 targets, the fill's texel step 1/size, r22 27703; of r30 42376's MSL crop and
        // effect brush fills: their Border quads packed on the atlas's shelves after the cells before them).
        // A minifying ANISOTROPIC crop samples its own mipped realization (the brush's anisotropic need), not the frame
        // atlas's single-level cells, whatever the Border's tile count (fuzz round 30 42123: a WRAP x CLAMP crop minified
        // 3x, exact from its mips, 439 px through the cells).
        let cells = !border_shader(tile, n, crop.extend) && !(crop.interp == 4 && aniso_mip_grid(&inv).is_some());
        let aniso_fill_slot = cells && crop.interp == 4 && crop.opacity < 1.0 && !crop.list;
        // d2d1 redirects a LINEAR crop's brush to the Border's output only when that Border draws with its pixel shader: past
        // 25 tiles, counting an axis one pixel across as one tile (the border's inner rect drops its extend there; VM DDI of
        // a WRAP x WRAP 4x1 crop over 34x170: cells, then a pixel-shader fill).
        let redirected = !cells && !crop.list && crop.interp == 1 && {
            let tiles = |k: usize| if crop.extend[k] == 0 || tile[k + 2] - tile[k] <= 1 { 1 } else { ((n[k + 2] - n[k]) as u32 / (tile[k + 2] - tile[k]) as u32).max(1) as u64 };
            tiles(0) * tiles(1) > 25
        };
        // The set's format before the cells join it.
        let set = self.atlas.format;
        let (at, atlas_size, joined) = if own_surface { (Some([0, 0]), (ns[0].max(ns[1]) as u32).next_power_of_two().max(512), false) }
            // A HIGH_QUALITY_CUBIC crop's cells are a pass below its cubic draw, two below when an axis prefilters.
            else if cells && crop.interp == 5 {
                let depth = if crate::brush::hq_scales(&fwd(self)).iter().any(|s| *s < 1.0) { 2 } else { 1 };
                let at = self.atlas_pass_alloc(depth, ns[0], ns[1]);
                (at, 512, at.is_some())
            }
            // Cells the frame's atlas cannot hold render into their own square power-of-two surface, at its origin (VM DDI of
            // r30 42467's MULTI_SAMPLE_LINEAR WRAP x CLAMP crop filling a tall ellipse: its 96x705 cells in a 1024 texture at
            // (0, 0), the fill's plane over that size).
            // A magnifying ANISOTROPIC crop below full opacity fills through a quad of the frame's atlas, so its cells are a pass
            // below it, as an effect brush's are (VM DDI of r30 42126: two such crop fills' cells in one texture, then both
            // quads in one draw into the frame atlas at (0, 0) and (96, 0)).
            else if cells && aniso_fill_slot {
                let at = self.atlas_pass_alloc(1, ns[0], ns[1]);
                (at, 512, at.is_some())
            }
            else if cells {
                match self.atlas_alloc(ns[0], ns[1]) {
                    Some(at) => (Some(at), 512, true),
                    None => (Some([0, 0]), (ns[0].max(ns[1]) as u32).next_power_of_two().max(512), false),
                }
            }
            else if matches!(crop.interp, 1..=3) {
                match self.atlas_alloc(ns[0], ns[1]) {
                    Some(at) => (Some(at), 512, true),
                    None => (Some([0, 0]), (ns[0].max(ns[1]) as u32).next_power_of_two().max(512), false),
                }
            }
            else { (None, 512, false) };
        // What the cells draw into the frame's atlas set, its tile repeated over the need by the edge modes, read only past
        // another slot's edge ([`crate::effects::plan::AtlasSet::texel`]).
        let cell_block = match (at, joined, cells) {
            (Some(at), true, true) => {
                let depth = if crop.interp == 5 && crate::brush::hq_scales(&fwd(self)).iter().any(|s| *s < 1.0) { 3 } else if crop.interp == 5 { 2 } else { 1 };
                Some((depth, [at[0], at[1], at[0] + ns[0], at[1] + ns[1]]))
            }
            _ => None,
        };
        if let Some((depth, [ax, ay, ..])) = cell_block {
            let at = [ax, ay];
            let (t, extend) = (crop.texels.clone(), crop.extend);
            let at_n = [n[0], n[1]];
            self.atlas.set.borrow_mut().record(depth, at, ns, std::rc::Rc::new(move |x, y| {
                let axis = |p: i32, lo: i32, hi: i32, e: u32| {
                    let (w, q) = ((hi - lo).max(1), p - lo);
                    match e { 1 => q.rem_euclid(w), 2 => { let m = q.rem_euclid(2 * w); if m >= w { 2 * w - 1 - m } else { m } }, _ => q.clamp(0, w - 1) }
                };
                let tx = axis(at_n[0] + x, tile[0], tile[2], extend[0]).min(t.width as i32 - 1);
                let ty = axis(at_n[1] + y, tile[1], tile[3], extend[1]).min(t.height as i32 - 1);
                let v = t.texel_rgba(tx, ty);
                [v[2], v[1], v[0], v[3]]
            }));
        }
        // A LINEAR, CUBIC, MULTI_SAMPLE_LINEAR or ANISOTROPIC fill samples the cells through the atlas's own row: the crop's matrix
        // after the cell's offset, over the atlas size, under the device transform (VM: the fill kernel's plane, all six
        // coefficients). A list's offset is two f32 translations: the brush's own, to the tile origin, then the redirect's to
        // the need region's atlas place, each `(y·m21 + x·m11) + dx` (d2d1's RedirectToBitmap).
        // A HIGH_QUALITY_CUBIC FillRectangle that no axis shrinks takes no pre-scale pass: its quad samples the cells with the
        // CUBIC shader, at full opacity into its intermediate (VM DDI of r30 42527's rotated MIRROR x WRAP crop: the Border
        // cells, then one 9-tap cubic quad over the atlas through the adjugate rows, then the opacity blit). A shrinking one's
        // passes realize from the bitmap ([`Brush::prepare_rect`]). A geometry fill's quad is the same, over its bounds.
        let cell = at.filter(|_| (matches!(crop.interp, 1..=4) || (crop.interp == 5 && rect)) && !text).map(|at| {
            let c = [at[0] + tile[0] - n[0], at[1] + tile[1] - n[1]];
            let tr = |m: [f32; 6], o: [i32; 2]| {
                let o = o.map(|v| v as f32);
                [m[0], m[1], m[2], m[3], (o[0] * m[0] + o[1] * m[2]) + m[4], (o[0] * m[1] + o[1] * m[3]) + m[5]]
            };
            let w = self.device_transform().map(|v| v as f32);
            // A LINEAR crop's cells, in the atlas or past 25 tiles in their own intermediate, are its image brush graph's
            // output, redirected to a bitmap at the need's place: the brush is that graph's transform after the redirect's
            // offset, taken back to DIPs through the inverse device transform, which the fill then multiplies by the device
            // transform and inverts (VM: the WARP fill's device-to-texel matrix of a minified LINEAR WRAP crop past 25 tiles,
            // every bit, at 96 and 144 dpi; and of r30 42851's rotated MIRROR x CLAMP crop, its cells in the 512 atlas).
            // A CUBIC or MULTI_SAMPLE_LINEAR fill off the kept quad (a geometry fill, the extension's draw) takes the same row in its
            // vertex constants (VM DDI of r30 42142's CUBIC WRAP x MIRROR crop filling a fractional rect: the 4000-byte constants'
            // row, which the stepped crop matrix missed by an ulp or three; 42142 16 px and 42233's MSL fill 2 px to 0); its kept quad addresses the cells through the adjugate of
            // the image's matrix instead ([`crate::brush::Brush::keep_cell_quad`], VS constants of r30 42335's MSL fill).
            let graph = (!crop.list && matches!(crop.interp, 1..=3)).then(|| {
                let (src, m, dpi) = crop.made;
                let s = [src[0].min(src[2]), src[1].min(src[3]), src[0].max(src[2]), src[1].max(src[3])];
                image_brush_graph_transform(m.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]), w, s, dpi)
            });
            let row = match graph {
                Some(g) => redirect_row(g, [n[0] - at[0], n[1] - at[1]], atlas_size as f32, self.redirect_world()),
                None => hw_bitmap_row([atlas_size as f32; 2], tr(tr(crop.m, [-tile[0], -tile[1]]), [n[0] - at[0], n[1] - at[1]]), w),
            };
            // The CUBIC pixel shader's phase matrix is the graph's, the bitmap's pixels to device at its DPI; the bitmap's
            // pixel at the atlas's texel (0, 0) is the need's origin less the slot.
            let fwd = fwd(self);
            (row, c, (fwd, d.map(|v| v as f32), [n[0] - at[0], n[1] - at[1]]))
        });
        // The border cells render into an intermediate of the buffer precision the brush was first realized at in the frame's
        // atlas set, which the fill samples at that precision: a float or sRGB one through the float sampler, holding each
        // texel quantized to it (VM DDI of r30 42512: a LINEAR crop filled at precision 0, then at 3 in the same batch, both
        // fills' cells in one 8-bit Border pass).
        // Cells that join the frame's atlas set take its format, which an earlier intermediate fixed unless their precision
        // ranks above it: 8bpc sRGB cells join an 8bpc UNORM set as UNORM (VM DDI of r30 42807: a σ 2 Shadow DrawImage at
        // precision 0, then, inside a layer at precision 2, an MSL crop's cells packed beside its passes in their BGRA8
        // atlas; alone, the cells open an sRGB8 one).
        if crop.first_precision.get().0 != self.atlas.generation {
            let p = self.buffer_precision.max(1);
            let p = if joined && set != 0 && crate::effects::prec_rank(set) >= crate::effects::prec_rank(p) { set } else { p };
            crop.first_precision.set((self.atlas.generation, p));
        }
        let precision = crop.first_precision.get().1;
        if precision >= 2 {
            let t = &crop.texels;
            let mut data = Vec::with_capacity(t.width as usize * t.height as usize * 16);
            for y in 0..t.height as i32 {
                for x in 0..t.width as i32 {
                    for v in crate::effects::quantize_to(precision, t.texel_rgba(x, y)) { data.extend_from_slice(&v.to_le_bytes()); }
                }
            }
            let fb = Bitmap { width: t.width, height: t.height, premul_bgra: data, format: d2d_types::abi::DXGI_FORMAT_R32G32B32A32_FLOAT, alpha: t.alpha, dpi: t.dpi };
            let mut pb = self.create_bitmap_brush(&fb, crop.extend, crop.interp, crop.opacity, Some(crop.m));
            pb.brush.set_origin(crate::brush::BrushOrigin::StagedImage);
            if let Some((row, c, fwd)) = cell { pb.brush.set_atlas_cell(row, c, atlas_size, fwd); }
            if let (Some(_), Some((d, r))) = (cell, cell_block) { pb.brush.set_cell_block(d, r); }
            return Some(framed(pb, [tile[0], tile[1]]));
        }
        // So does the fill: one draw fills every quad of the batch at its first precision, whatever SetRenderingControls set
        // since (VM: r30 42670's ANISOTROPIC crop filling an arc at precision 0, then a rect at 3 in the same batch, the
        // rect's every pixel as drawn at 0; 352 px to 0).
        let batched = |mut pb: PixelBrush| {
            if precision != self.buffer_precision.max(1) {
                pb.brush.set_intermediate_precision(if precision == 1 && crate::float::is_highp(crop.texels.format) { 5 } else { precision });
            }
            pb
        };
        match cell {
            Some((row, c, fwd)) => {
                let mut pb = batched(brush.clone());
                pb.brush.set_atlas_cell(row, c, atlas_size, fwd);
                if let Some((d, r)) = cell_block { pb.brush.set_cell_block(d, r); }
                if redirected { pb.brush.set_redirect(); }
                // Its fill's quad takes a slot of the frame atlas and fits its planes there (r30 42126: the second fill's quad at
                // (96, 0), its v plane a hair under a Q8 step where the device frame lands on it).
                if aniso_fill_slot { pb.brush.set_fill_slot(); }
                Some(if crop.list || crop.interp == 5 { framed(pb, [tile[0], tile[1]]) } else { pb })
            }
            None => frame.map(|_| framed(batched(brush.clone()), [tile[0], tile[1]])),
        }
    }

    /// An ink's mask tiles take slots of the inks' A8 coverage atlas, one each, in order (the origin for one that does not
    /// fit). Back-to-back inks pack into it (r46 46032: the second at x 61), redirected ones on a shelf of their own
    /// ([`Self::ink_queue_begin`]), and an ink that draws nothing books nothing ([`Self::ink_atlas_unbook`]; r13 18927: its
    /// one drawn mask at the origin).
    pub(crate) fn ink_tile_slots(&mut self, tiles: &[[f32; 4]]) -> (Vec<[i32; 2]>, Shelf) {
        let before = self.atlas.ink;
        (tiles.iter().map(|t| self.atlas.ink.alloc((t[2] - t[0]) as i32, (t[3] - t[1]) as i32).unwrap_or([0; 2])).collect(), before)
    }

    /// Gives an ink's booking back when it drew no tile.
    pub(crate) fn ink_atlas_unbook(&mut self, before: Shelf, drawn: &[[f32; 4]]) {
        if drawn.is_empty() {
            self.atlas.ink = before;
        }
    }

    /// A direct ink renders its mask at its call; a redirected one (drawn as a command list image through its brush's
    /// graph) renders its mask and kernel once the batch has rendered the brushes' passes, so the redirected inks' masks
    /// pack on a shelf of their own, which starts afresh after a direct ink's kernel has drawn between them (VM DDIs of the
    /// suite's ink-under-hq-brush-takes-fresh-atlas: a gradient ink's mask first, at the origin of one A8 texture, then the
    /// MULTI_SAMPLE_LINEAR and HIGH_QUALITY_CUBIC passes, then the redirected inks' masks each at the origin of another; r46
    /// 46790: two redirected inks' masks at x 0 and 32 of one texture, one kernel draw for both; r46 46065, r47 47153).
    /// A redirected ink books on the deferred shelf, swapped in until [`Self::ink_queue_end`].
    pub(crate) fn ink_queue_begin(&mut self, redirected: bool) {
        if redirected {
            if std::mem::take(&mut self.atlas.ink_direct_since) { self.atlas.ink_deferred = Shelf::default(); }
            std::mem::swap(&mut self.atlas.ink, &mut self.atlas.ink_deferred);
        }
    }

    /// Ends an ink's booking ([`Self::ink_queue_begin`]): a direct ink marks the deferred shelf to start afresh.
    pub(crate) fn ink_queue_end(&mut self, redirected: bool) {
        if redirected {
            std::mem::swap(&mut self.atlas.ink, &mut self.atlas.ink_deferred);
        } else {
            self.atlas.ink_direct_since = true;
        }
    }

    /// The inverse of an image brush's image-pixel→device matrix `m` under the current transform (texel-relative to the
    /// `tile`'s top-left), or `None` when the tile is empty or the matrix singular or non-finite.
    fn image_brush_inverse(&self, tile: [i32; 4], m: [f32; 6]) -> Option<[f32; 6]> {
        Self::forward_inverse(tile, self.image_brush_forward(tile, m))
    }

    fn forward_inverse(tile: [i32; 4], m: [f32; 6]) -> Option<[f32; 6]> {
        let det = m[0] * m[3] - m[1] * m[2];
        if tile[2] == tile[0] || tile[3] == tile[1] || det == 0.0 || !det.is_finite() {
            return None;
        }
        Some([m[3] / det, -m[1] / det, -m[2] / det, m[0] / det, (m[2] * m[5] - m[3] * m[4]) / det, (m[1] * m[4] - m[0] * m[5]) / det])
    }

    /// An image brush's matrix from its image's pixels to device pixels, the tile `m` places at its own position.
    fn image_brush_forward(&self, tile: [i32; 4], m: [f32; 6]) -> [f32; 6] {
        let b = self.brush_to_device(Some(m));
        [b[0], b[1], b[2], b[3], b[4] - (b[0] * tile[0] as f32 + b[2] * tile[1] as f32), b[5] - (b[1] * tile[0] as f32 + b[3] * tile[1] as f32)]
    }

    /// An effect image brush's AffineTransform matrix, its image's pixels to device, composed in f32 as d2d1's image-brush
    /// graph does: the brush matrix through the world·DPI matrix, the source rect's top-left moved to the brush origin, the
    /// image's pixels scaled to DIPs, then the BorderRect's rounded pixel rect stretched onto the exact source rect (each
    /// stretch and its offset in f64). The `·0` terms are the graph's own full matrix products. Its translation is the
    /// image's pixel (0, 0), the frame a HIGH_QUALITY_CUBIC pre-scale and placement run in.
    fn image_affine(&self, source: [f32; 4], transform: Option<[f32; 6]>, dpi: (f32, f32)) -> [f32; 6] {
        let b = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let w = self.device_transform().map(|v| v as f32);
        let m = [b[0] * w[0] + b[1] * w[2], w[1] * b[0] + b[1] * w[3], b[2] * w[0] + b[3] * w[2], b[2] * w[1] + b[3] * w[3],
            (b[4] * w[0] + b[5] * w[2]) + w[4], (b[4] * w[1] + b[5] * w[3]) + w[5]];
        let s = [source[0].min(source[2]), source[1].min(source[3]), source[0].max(source[2]), source[1].max(source[3])];
        let (l, t) = (-s[0], -s[1]);
        let m = [m[0] + m[2] * 0.0, m[3] * 0.0 + m[1], 0.0 * m[0] + m[2], 0.0 * m[1] + m[3], (l * m[0] + m[2] * t) + m[4], (l * m[1] + m[3] * t) + m[5]];
        let (sx, sy) = (96.0 / dpi.0, 96.0 / dpi.1);
        let a = [sx * m[0] + m[2] * 0.0, sx * m[1] + m[3] * 0.0, sy * m[2] + m[0] * 0.0, sy * m[3] + m[1] * 0.0,
            (m[0] * 0.0 + m[2] * 0.0) + m[4], (m[3] * 0.0 + m[1] * 0.0) + m[5]];
        let e = [dpi.0 * s[0] / 96.0, dpi.1 * s[1] / 96.0, dpi.0 * s[2] / 96.0, dpi.1 * s[3] / 96.0];
        let r = e.map(|v| (v + 0.5).floor());
        let fit = |lo: f32, hi: f32, rl: f32, rh: f32| {
            let k = (hi as f64 - lo as f64) / (rh as f64 - rl as f64);
            (k as f32, (lo as f64 - k * rl as f64) as f32)
        };
        let ((kx, ox), (ky, oy)) = (fit(e[0], e[2], r[0], r[2]), fit(e[1], e[3], r[1], r[3]));
        [kx * a[0] + a[2] * 0.0, kx * a[1] + a[3] * 0.0, ky * a[2] + a[0] * 0.0, ky * a[3] + a[1] * 0.0,
            (oy * a[2] + ox * a[0]) + a[4], (oy * a[3] + ox * a[1]) + a[5]]
    }

    /// `FillRectangle`'s image fast path for an effect image brush under a singular matrix: `None` off it, `Some(None)` when
    /// it fails, `Some(Some(texel))` when it fills the rect with one texel. Direct2D fills an opaque image brush into a
    /// rectangle under an axis-aligned world (its device edges within 1/32 of whole pixels unless ALIASED), at SOURCE_OVER,
    /// COPY or ADD, by drawing the brush's whole image graph with its affine transform kept. That transform maps each output
    /// tile back through its adjugate, whose w is the determinant, so at det 0 it asks the Border for the whole plane, which
    /// a WRAP or MIRROR axis fails from NEAREST to MULTI_SAMPLE_LINEAR (VM trap of r30 42444: each subdivided tile requests
    /// the infinite rect until the 1-pixel tile fails). CLAMP x CLAMP draws: NEAREST, LINEAR and MULTI_SAMPLE_LINEAR read
    /// the Border input's top-left texel everywhere (VM probes of 42444 at CLAMP x CLAMP: the source rect's rounded corner
    /// texel over the whole fill at every translation and source offset), CUBIC and ANISOTROPIC nothing. Any other fill
    /// redirects the brush, and its singular matrix then draws nothing (VM traps of r30 42609 at opacity 0.8 and r27 32553's
    /// ellipse: no tile runs).
    /// ponytail: CUBIC is left undrawn (unprobed under COPY), and the texel is the source rect's corner even where the
    /// effect's output does not reach it.
    fn singular_rect_fast_path(&mut self, rect: [f32; 4], brush: &PixelBrush) -> Option<Option<Bitmap>> {
        let def = brush.image.as_ref()?;
        let w = self.device_transform().map(|v| v as f32);
        let f = self.image_affine(def.made.0, def.made.1, self.dpi);
        let axis_aligned = (w[1] == 0.0 && w[2] == 0.0) || (w[0] == 0.0 && w[3] == 0.0);
        if def.interp > 3 || def.opacity != 1.0 || !matches!(self.state.blend, 0 | 1 | 3) || !axis_aligned
            || f[0] * f[3] - f[1] * f[2] != 0.0 || !f.iter().all(|v| v.is_finite()) || !rect.iter().all(|v| v.is_finite())
            || def.tile[2] <= def.tile[0] || def.tile[3] <= def.tile[1] {
            return None;
        }
        let pts = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[0], rect[3]), (rect[2], rect[3])].map(|(x, y)| [w[0] * x + w[2] * y + w[4], w[1] * x + w[3] * y + w[5]]);
        let lo = |k: usize| pts.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = |k: usize| pts.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let d = [lo(0), lo(1), hi(0), hi(1)];
        // Only the part of the fill the clips and layers leave runs tiles.
        if self.state.aa != 1 && d.iter().any(|v| (v.round() - v).abs() >= 0.03125) || self.draw_pixels(d).is_none() {
            return None;
        }
        // The Border takes a repeating axis 1 pixel wide or less as CLAMP.
        let t = def.tile;
        if (0..2).any(|k| def.extend[k] != 0 && t[k + 2] - t[k] > 1) {
            return Some(None);
        }
        let effect = def.effect.clone();
        matches!(def.interp, 0 | 1 | 3).then(|| Some(self.realize_effect_px(&effect, [t[0], t[1], t[0] + 1, t[1] + 1])))
    }

    /// Whether an effect image brush's Border fails the draw with INTERMEDIATE_TOO_LARGE. Native folds a WRAP or MIRROR
    /// Border into the sampler's address mode only while the draw's need on that axis stays within the tile size times
    /// the device's texture wrap count (16384 at feature level 11) past the tile; otherwise it realizes the Border's
    /// output, and that fails once even a minimal 16-pixel output tile needs more than a texture's 16384 texels of it
    /// (sc161-sc169: a 2-texel WRAP tile fails at 32771.5 and draws at 32710, a CLAMP axis never fails; r23 28264's
    /// need lies 400000 out but spans 48, and draws; r27 32005, 32241). Only the part of the draw the clips and
    /// layers leave counts: native processes no tile of a draw clipped away (recap 6340, r13 18734, r15 20496).
    /// ponytail: a tile the effect's output does not cover (a source rectangle outside it) fails at any scale natively.
    fn image_brush_border_too_large(&self, extend: [u32; 2], tile: [i32; 4], inv: &[f32; 6], d: [i32; 4]) -> bool {
        let v = self.reach_rect();
        let e = [d[0].max(v[0] as i32), d[1].max(v[1] as i32), d[2].min(v[2] as i32), d[3].min(v[3] as i32)];
        if e[2] <= e[0] || e[3] <= e[1] {
            return false;
        }
        let pts = [(e[0], e[1]), (e[2], e[1]), (e[0], e[3]), (e[2], e[3])].map(|(x, y)| {
            let (x, y) = (x as f32 + if x == e[0] { 0.5 } else { -0.5 }, y as f32 + if y == e[1] { 0.5 } else { -0.5 });
            [inv[0] * x + inv[2] * y + inv[4], inv[1] * x + inv[3] * y + inv[5]]
        });
        (0..2).any(|k| {
            let lo = pts.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let hi = pts.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
            let reach = (tile[k + 2] - tile[k]) as f32 * 16384.0;
            extend[k] != 0 && lo.is_finite() && hi.is_finite()
                && (hi - tile[k + 2] as f32 > reach || tile[k] as f32 - lo > reach)
                && 16.0 * (inv[k].abs() + inv[k + 2].abs()) > 16384.0
        })
    }

    /// Whether a text run's bitmap brush fails it with INTERMEDIATE_TOO_LARGE. A CUBIC, MULTI_SAMPLE_LINEAR, ANISOTROPIC or
    /// HIGH_QUALITY_CUBIC bitmap brush redirects the run into an intermediate it fills through the image-brush graph's
    /// Border, which fails as an effect image brush's does ([`Self::image_brush_border_too_large`]) over the run's ink pixels
    /// (VM probes: DrawGlyphRun and DrawText under a 1e-4 or 1e-6 brush on a WRAP or MIRROR axis fail; at 1e-3, LINEAR,
    /// NEAREST, CLAMP on both axes or off the target they do not; a fill with the same brush does not; r47 47584).
    pub(crate) fn text_brush_border_too_large(&self, brush: &Brush, ink: Option<[f32; 4]>) -> bool {
        let Brush::Bitmap { interpolation: 2..=5, origin: crate::brush::BrushOrigin::PlainBitmap, extend, to_source, bitmap, .. } = brush else { return false };
        let Some(d) = ink.and_then(|b| self.draw_pixels(b)) else { return false };
        let extend = extend.map(|e| (e != crate::sampling::Extend::Clamp) as u32);
        self.image_brush_border_too_large(extend, [0, 0, bitmap.width as i32, bitmap.height as i32], to_source, d)
    }

    /// The texel window ([x0, y0, x1, y1] within `size`) an effect / command-list brush realizes.
    /// Native renders the image only where the draw samples it, so a huge `sourceRectangle` (fuzz
    /// 6276) must not become a huge bitmap: past ~4M texels, realize only what the target can sample
    /// (the target inverse-mapped through texel→device, plus a 2-texel apron, at least one texel).
    /// ponytail: a WRAP/MIRROR period boundary inside that window is not reproduced.
    fn image_brush_window(&self, size: [f32; 2], tb: [f32; 4], user: &[f32; 6]) -> [i32; 4] {
        let full = [0, 0, size[0] as i32, size[1] as i32];
        if size[0] as f64 * size[1] as f64 <= (1u64 << 22) as f64 {
            return full;
        }
        let t2b = [tb[0] * user[0], tb[0] * user[1], tb[1] * user[2], tb[1] * user[3], tb[2] * user[0] + tb[3] * user[2] + user[4], tb[2] * user[1] + tb[3] * user[3] + user[5]];
        let m = self.brush_to_device(Some(t2b));
        let det = m[0] * m[3] - m[1] * m[2];
        let (w, h) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f32, t.desc.height as f32));
        if det == 0.0 || !det.is_finite() || w == 0.0 {
            return [0, 0, 0, 0]; // nothing can be sampled
        }
        let inv = |x: f32, y: f32| {
            let (x, y) = (x - m[4], y - m[5]);
            [(m[3] * x - m[2] * y) / det, (m[0] * y - m[1] * x) / det]
        };
        let c = [inv(0.0, 0.0), inv(w, 0.0), inv(0.0, h), inv(w, h)];
        let span = |k: usize, n: f32| {
            let lo = (c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor() - 2.0).clamp(0.0, n - 1.0);
            let hi = (c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil() + 2.0).clamp(lo + 1.0, n);
            (lo as i32, hi as i32)
        };
        let ((x0, x1), (y0, y1)) = (span(0, size[0]), span(1, size[1]));
        [x0, y0, x1, y1]
    }

    /// Replay a command list into a transparent `size` bitmap under the DIP→pixel map
    /// `[kx, ky, ox, oy]` (pixel = k·dip + o). Works outside BeginDraw and never records into an open
    /// command list.
    fn realize_list_px(&mut self, list: &CommandList, map: [f32; 4], size: [i32; 2]) -> Bitmap {
        let dpi = self.dpi;
        let (w, h) = (size[0].max(0) as u32, size[1].max(0) as u32);
        let saved = self.set_target_bitmap(bitmap_target(w, h, dpi.0));
        let recording = self.recording.take();
        let in_draw = core::mem::replace(&mut self.in_draw, true);
        let realizing = core::mem::replace(&mut self.realizing_list, true);
        let cmds = list.0.borrow().cmds.clone();
        // replay's transform is in DIPs and the device adds the DPI scale.
        let (sx, sy) = (96.0 / dpi.0, 96.0 / dpi.1);
        self.replay(&cmds, [map[0] * sx, 0.0, 0.0, map[1] * sy, map[2] * sx, map[3] * sy], dpi);
        self.realizing_list = realizing;
        self.in_draw = in_draw;
        self.recording = recording;
        let realized = self.take_target().expect("intermediate was just bound");
        if let Some(prev) = saved {
            self.set_target_bitmap(prev);
        }
        Bitmap { width: w, height: h, premul_bgra: realized.data, format: realized.desc.format, alpha: realized.desc.alpha_mode, dpi }
    }

    /// `brush→device` = current device transform (world∘DPI) composed with the brush transform,
    /// in f32 for the brush realizer (the device transform's integer scenes cast exactly).
    fn brush_to_device(&self, transform: Option<[f32; 6]>) -> [f32; 6] {
        let bt = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).map(|v| v as f64);
        compose(&self.device_transform(), &bt).map(|v| v as f32)
    }

    /// [`Self::bitmap_placement`] with the brush and world·DPI matrices composed in f32, as d2d1 composes the matrix its
    /// ANISOTROPIC vertex shader takes adj(M) and det(M) from (VM DDI of r30 42535's x-mirrored fill: the f64 product
    /// left the translation term two ulps off, a ±1 at four taps), and a turned text run's CUBIC intermediate's (r43
    /// 43382: every run's constants bit for bit). Only those shaders' constants take it: the f64 product is what the other
    /// paths match (r15 20146's intermediate check).
    pub(crate) fn aniso_quad_placement(&self, transform: Option<[f32; 6]>, dpi: (f32, f32)) -> [f32; 6] {
        let (sx, sy) = if self.state.unit == 1 { (1.0, 1.0) } else { (96.0 / dpi.0, 96.0 / dpi.1) };
        let b = transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let d = self.device_transform().map(|v| v as f32);
        let m = [b[0] * d[0] + b[1] * d[2], b[0] * d[1] + b[1] * d[3], b[2] * d[0] + b[3] * d[2], b[2] * d[1] + b[3] * d[3],
            (b[4] * d[0] + b[5] * d[2]) + d[4], (b[4] * d[1] + b[5] * d[3]) + d[5]];
        [m[0] * sx, m[1] * sx, m[2] * sy, m[3] * sy, m[4], m[5]]
    }

    /// `CreateCommandList`: an open, device-stamped list.
    pub fn create_command_list(&self) -> CommandList {
        CommandList::new(self.domain)
    }

    // --- lifecycle ----------------------------------------------------------------------------

    /// `BeginDraw`: clear the error, enter the draw. Beginning while already drawing latches
    /// WRONG_STATE. Tags persist across pairs.
    pub fn begin_draw(&mut self) {
        crate::effects::new_batch();
        self.prior_msl_effect_visible = false;
        self.atlas.set.borrow_mut().close_plan();
        self.effect_arena.reset();
        if self.in_draw {
            self.process_new_error(WRONG_STATE);
            return;
        }
        self.error = S_OK;
        self.err_tags = (0, 0);
        self.in_draw = true;
        self.batch.begin_draw();
        self.mesh_bad.clear();
        self.warp_nodes.clear();
        self.warp_mesh_open = false;
        self.warp_keep = None;
        self.rec_open = 0;
        self.end_error = None;
        self.atlas = SlowAtlas::default();
        self.point_frame_shelf();
    }

    /// `EndDraw`: return `(hresult, tag1, tag2)` — the first latched error and the tags frozen with
    /// it (both 0 on success) — then reset error/tags/inDraw so the target may begin again. An open
    /// clip/layer maps to PUSH_POP_UNBALANCED; calling outside a draw is WRONG_STATE.
    pub fn end_draw(&mut self) -> (HRESULT, u64, u64) {
        self.flush_deferred();
        crate::effects::new_batch();
        self.prior_msl_effect_visible = false;
        self.atlas.set.borrow_mut().retire();
        self.atlas.set.borrow_mut().clear();
        self.effect_arena.reset();
        self.batch.end();
        self.atlas = SlowAtlas::default();
        self.point_frame_shelf();
        // ponytail: a Flush or CopyFromRenderTarget between may surface it earlier natively; unprobed.
        if let Some(hr) = self.end_error.take() {
            self.process_new_error(hr);
        }
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
        } else if !self.stack.is_empty() || self.rec_open != 0 {
            self.process_new_error(PUSH_POP_UNBALANCED);
        }
        self.rec_open = 0;
        let result = (self.error, self.err_tags.0, self.err_tags.1);
        self.error = S_OK;
        self.err_tags = (0, 0);
        self.in_draw = false;
        // Unbalanced stack: discard the open offscreens and rebind the original backdrop so the
        // target stays coherent (native latches PUSH_POP_UNBALANCED; pixels are undefined).
        while let Some(frame) = self.stack.pop() {
            self.flush_deferred();
            self.target = Some(match frame {
                crate::layer::Frame::Clip { saved, .. } => saved,
                crate::layer::Frame::Layer { saved, .. } => saved,
            });
        }
        self.wipe_if_poisoned();
        result
    }

    /// `ID2D1Bitmap::CopyFromRenderTarget` from this context's own target into a fresh bitmap the size of
    /// `rect` (default: the whole target; at least 1×1): the target's bytes in `rect`, clipped to the
    /// target, the rest zero. It flushes first, so a latched draw error comes back (and stays latched);
    /// a clip or layer still pushed fails with D2DERR_RENDER_TARGET_HAS_LAYER_OR_CLIPRECT (r24 probes).
    /// Our draws are immediate, so the target is current without a flush.
    pub fn copy_from_target(&self, rect: Option<[u32; 4]>) -> Result<Vec<u8>, HRESULT> {
        if self.error != S_OK {
            return Err(self.error);
        }
        if !self.stack.is_empty() {
            return Err(HRESULT(0x8899_0017u32 as i32));
        }
        let Some(t) = &self.target else { return Err(WRONG_STATE) };
        let (tw, th) = (t.desc.width, t.desc.height);
        let [l, top, r, b] = rect.unwrap_or([0, 0, tw, th]);
        let (w, h) = (r.saturating_sub(l).max(1) as usize, b.saturating_sub(top).max(1) as usize);
        let bpp = crate::bitmap::bytes_per_pixel(t.desc.format).unwrap_or(4);
        let mut out = vec![0u8; w * h * bpp];
        let (cr, cb) = (r.min(tw), b.min(th));
        if l < cr {
            for y in top..cb {
                let src = &t.data[y as usize * t.stride + l as usize * bpp..y as usize * t.stride + cr as usize * bpp];
                let d = (y - top) as usize * w * bpp;
                out[d..d + src.len()].copy_from_slice(src);
            }
        }
        Ok(out)
    }

    /// `Flush`: report then clear the error/tags but keep the draw open. Flushing while not drawing,
    /// or while recording a command list, is WRONG_STATE.
    pub fn flush(&mut self) -> (HRESULT, u64, u64) {
        self.flush_deferred();
        crate::effects::new_batch();
        self.prior_msl_effect_visible = false;
        self.atlas.set.borrow_mut().retire();
        self.atlas.set.borrow_mut().clear();
        self.effect_arena.reset();
        self.batch.end();
        self.atlas = SlowAtlas::default();
        self.point_frame_shelf();
        if !self.in_draw || self.recording.is_some() {
            self.process_new_error(WRONG_STATE);
        }
        self.wipe_if_poisoned();
        let result = (self.error, self.err_tags.0, self.err_tags.1);
        self.error = S_OK;
        self.err_tags = (0, 0);
        result
    }

    /// After a FillMesh fault, wherever the frame's pixels become observable (EndDraw, Flush, a target
    /// switch) the tiles whose job did not complete are transparent black, on the target and on every
    /// buffer a pushed clip or layer will restore or composite back from (native's clip is only a
    /// scissor: r13 18808).
    // ponytail: a tile the pool had not taken when the abort landed sometimes completes (a race:
    // repeated VM captures of one scene differ); not modelled.
    fn wipe_if_poisoned(&mut self) {
        if !self.mesh_bad.contains(&true) {
            return;
        }
        let keep = self.warp_keep.clone().unwrap_or_else(|| self.warp_survivors());
                let th = self.target.as_ref().map_or(8, |t| warp_tile_rows(t.desc.height)) as usize;
        let wipe = |buf: &mut PixelBuffer| {
            let rows = buf.data.len() / buf.stride.max(1);
            for y in 0..rows {
                if !keep.get(y / th).copied().unwrap_or(false) {
                    buf.data[y * buf.stride..(y + 1) * buf.stride].fill(0);
                }
            }
        };
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            wipe(buf);
        }
        for f in &mut self.stack {
            let (crate::layer::Frame::Clip { saved, .. } | crate::layer::Frame::Layer { saved, .. }) = f;
            wipe(saved);
        }
    }

    /// Which tiles complete in a batch a FillMesh fault aborts. WARP orders a batch's tile jobs by the sum of the
    /// primitive counts of the nodes reaching each tile, heaviest first, ties to the higher tile, and runs them on its
    /// worker pool in that order; a job that has not started when a faulting node sets the batch's error does nothing.
    /// The tiles that complete are the ones ordered ahead of the first faulting tile and the one after it, started with
    /// it (VM probes: r14 19633's tile 4, after its bottom tile; 178 of 183 fm band-wipe and 19633 probes). A warm pool
    /// starts the jobs together and completes none ([`Self::warp_warm`]). ponytail: when the abort lands is the pool's
    /// timing, a race (repeated captures of one scene differ, and some keep every tile but the faulting ones); only mesh
    /// draws, clip strips, aliased solid rects and clears are counted as nodes, the other draws of a batch add nothing.
    fn warp_survivors(&self) -> Vec<bool> {
        let n = self.mesh_bad.len();
        let mut keep = vec![false; n];
        if self.warp_warm.get() {
            return keep;
        }
        let cost = |t: usize| self.warp_nodes.iter().filter(|(_, m, _)| t < 64 && m & (1 << t) != 0).map(|(c, ..)| *c as u64).sum::<u64>();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&t| std::cmp::Reverse((cost(t), t)));
        for (i, &t) in order.iter().enumerate() {
            if self.mesh_bad[t] {
                if let Some(&next) = order.get(i + 1).filter(|&&n| !self.mesh_bad[n]) {
                    keep[next] = true;
                }
                break;
            }
            keep[t] = true;
        }
        keep
    }

    /// The batch the target's draws are going into ends (the target renders its queue, or its draws switch target): a
    /// FillMesh fault in it settles which tiles completed.
    fn warp_batch_end(&mut self) {
        if self.warp_keep.is_none() && self.mesh_bad.contains(&true) {
            self.warp_keep = Some(self.warp_survivors());
        }
        self.warp_nodes.clear();
        self.warp_mesh_open = false;
    }

    /// An extension draw of one primitive over the pixel rect `[x0, y0, x1, y1)` (an aliased solid FillRectangle, a
    /// clear), cut to the target and the pushed clips: it joins the batch's last node when that is an extension node of
    /// fewer than 16 primitives (WARP's pipeline setup, which its fill-rect and clear entry points allow to reuse a
    /// node), else it starts one; a rect the cut leaves empty draws nothing.
    fn warp_ext_prim(&mut self, r: [i64; 4]) {
        let c = self.mesh_clip();
        let (x0, y0, x1, y1) = (r[0].max(c[0]), r[1].max(c[1]), r[2].min(c[2]), r[3].min(c[3]));
        let mask = if x0 < x1 { self.warp_tiles(y0, y1) } else { 0 };
        if mask == 0 {
            return;
        }
        match self.warp_nodes.last_mut() {
            Some(n) if n.2 && n.0 < 16 => (n.0, n.1) = (n.0 + 1, n.1 | mask),
            _ => self.warp_nodes.push((1, mask, true)),
        }
    }

    /// The tile bits of the target rows `[r0, r1)`.
    fn warp_tiles(&self, r0: i64, r1: i64) -> u64 {
        let Some(t) = self.target.as_ref() else { return 0 };
        let th = warp_tile_rows(t.desc.height) as i64;
        let (r0, r1) = (r0.max(0), r1.min(t.desc.height as i64));
        (r0 < r1).then(|| (r0 / th..=(r1 - 1) / th).filter(|&k| k < 64).fold(0u64, |m, k| m | 1 << k)).unwrap_or(0)
    }

    /// A texture upload on the device (a bitmap created with pixels, a gradient's stop texture) runs
    /// WARP's worker pool, which changes how a later FillMesh fault ends ([`Self::warp_warm`]).
    pub fn note_texture_upload(&self) {
        self.warp_warm.set(true);
    }

    // --- error / tag model --------------------------------------------------------------------

    /// Native's first-error latch: store `hr` only if no error is latched yet, freezing the current
    /// tags into the error tags on that first error.
    pub(crate) fn process_new_error(&mut self, hr: HRESULT) {
        if self.error == S_OK && hr != S_OK {
            self.error = hr;
            self.err_tags = self.state.tags;
            // A list being recorded owns the first error latched while it is the target: native's
            // `ID2D1CommandList::Close` returns it (API-observable), though the context also surfaces
            // it at `EndDraw`. This is the first latch, so it is the one Close reports.
            if let Some(list) = &self.recording {
                list.borrow_mut().rec_error = Some(hr);
            }
        }
    }

    /// Latch `hr` as a draw error (surfaced at `EndDraw` with the current tags), for a caller that
    /// cannot proceed with a draw — e.g. the FFI layer when a bound resource won't resolve. Native's
    /// draw methods defer such errors to EndDraw rather than failing the void call, so a drop-in must
    /// latch, not silently draw nothing and return S_OK. Public wrapper over `process_new_error`.
    pub fn latch_error(&mut self, hr: HRESULT) {
        self.process_new_error(hr);
    }

    /// True if a draw may proceed. Not drawing latches WRONG_STATE; an already-latched error makes
    /// pixel-producing ops silent no-ops.
    pub(crate) fn ready_to_draw(&mut self) -> bool {
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
            return false;
        }
        self.point_frame_shelf();
        self.error == S_OK
    }

    /// The open atlas set's shelves ([`SlowAtlas::set`]).
    pub(crate) fn atlas_set(&self) -> Rc<RefCell<crate::effects::plan::AtlasSet>> {
        self.atlas.set.clone()
    }

    /// Points [`FRAME_SET`] at this context's atlas set.
    fn point_frame_shelf(&self) {
        FRAME_SET.with(|f| *f.borrow_mut() = self.atlas.set.clone());
    }

    /// The owning factory's id — the key for its per-factory custom-effect registry (effects/custom.rs).
    pub(crate) fn factory_id(&self) -> u64 {
        self.domain.factory_id
    }

    /// [`check_domain`](Self::check_domain) for a pixel brush; a singular bitmap/image brush paints
    /// nothing, so its draw is skipped whatever the blend (fuzz 5701: text and fills, SOURCE_OVER
    /// and COPY alike).
    pub(crate) fn check_brush(&mut self, brush: &PixelBrush) -> bool {
        self.check_fill_brush(brush, None)
    }

    /// [`check_brush`](Self::check_brush) for a rectangle, opacity-mask or geometry fill, whose device bounds `zero_need`
    /// are where a HIGH_QUALITY_CUBIC brush the draw places all-zero fails it: wherever their box, inverted or not, leaves
    /// a pixel centre in the clip, whatever the geometry itself covers (r27 32978: an inverted rect; r27 32630: fills
    /// under an empty clip pass; VM probes: a fill under a rank-one world fails, one under a zero world, collapsed on an
    /// axis or off the target does not; r22 27226). A rank-one brush matrix, or the same brush stroked or inked, does not
    /// fail (r23 28212 28571 28844, r27 32278 32487).
    pub(crate) fn check_fill_brush(&mut self, brush: &PixelBrush, zero_need: Option<[f32; 4]>) -> bool {
        if !self.fill_brush_valid(brush) {
            return false;
        }
        // A draw places the brush under its own transform (a recorded one where the list plays back). An effect image
        // brush drawn at another DPI than it was made at is made again at the draw's, whose matrix decides whether it
        // voids (VM: a brush of an inverted source rect made at 72 dpi, whose rounded rect is empty there, voids a COPY
        // fill at 72 dpi and clears it at 192, where its rounded rect has a width).
        let remade = brush.image.as_ref().filter(|d| d.made.2 != self.dpi && self.recording.is_none()).map(|d| {
            let (source, transform, _) = d.made;
            self.create_image_brush(BrushImage::Effect(&d.effect.clone()), source, d.extend, d.interp, d.opacity, transform)
        });
        let placed = self.recording.is_none().then(|| self.realize_brush_for_draw(brush)).flatten();
        let brush = remade.as_ref().or(placed.as_ref()).unwrap_or(brush);
        if brush.brush.singular() {
            if zero_need.is_some_and(|r| self.recording.is_none() && self.brush_need_too_large(brush, r)) {
                self.process_new_error(INTERMEDIATE_TOO_LARGE);
            }
            return false;
        }
        true
    }

    /// [`check_fill_brush`](Self::check_fill_brush) for a rectangle or geometry fill or a geometry stroke: a command list
    /// records the draw whatever its brush, as native records it, a singular one voiding the draw where the list plays it
    /// back through here.
    /// A HIGH_QUALITY_CUBIC brush whose matrix is not finite is recorded too: its playback fails it where the list is placed
    /// (r47 47029), and checks nothing where it is not (r27 32279: an infinite placement; see `brush_error`).
    pub(crate) fn check_recorded_fill_brush(&mut self, brush: &PixelBrush, zero_need: Option<[f32; 4]>) -> bool {
        if self.recording.is_some() { self.fill_brush_valid(brush) } else { self.check_fill_brush(brush, zero_need) }
    }

    /// Whether a draw is placed as drawn directly: it is, or it plays in a list inlined by SOURCE_OVER, not one composited as
    /// one image.
    pub(crate) fn plays_direct(&self) -> bool {
        self.replay_depth == 0 || !self.playing_as_image
    }

    /// The brush checks a draw fails on: an A8 bitmap brush, a brush error, a brush from another factory.
    pub(crate) fn fill_brush_valid(&mut self, brush: &PixelBrush) -> bool {
        if self.a8_brush_rejected(brush) {
            return false;
        }
        if let Some(hr) = self.brush_error(brush) {
            self.process_play_error(hr);
            return false;
        }
        self.check_domain(brush.domain)
    }

    /// Latch a draw's error. A played-back draw fails as it is placed for the list's image, under the playing op's tags
    /// (r27 32544: an image brush under a NaN offset; r47 47514) when the list is composited as one image; a list inlined
    /// by SOURCE_OVER replays its recorded tags with its draws (VM: a HIGH_QUALITY_CUBIC stroke over a source rect that is
    /// not finite in a nested list, drawn inline and composited).
    pub(crate) fn process_play_error(&mut self, hr: HRESULT) {
        let tags = self.state.tags;
        self.state.tags = if self.playing_as_image { self.play_tags.unwrap_or(tags) } else { tags };
        self.process_new_error(hr);
        self.state.tags = tags;
    }


    /// The error a draw with `brush` latches whatever it covers, if any. A brush that can't be placed fails where it
    /// is drawn; recorded into a command list, it fails where the list plays back instead (r27 32279: a
    /// HIGH_QUALITY_CUBIC image brush with an infinite translate used in a list, whose Close native leaves S_OK).
    fn brush_error(&self, brush: &PixelBrush) -> Option<HRESULT> {
        if self.recording.is_some() {
            return None;
        }
        // HIGH_QUALITY_CUBIC places a bitmap through the brush matrix under the draw's transform: a non-finite entry in
        // either fails (r27 32165: a 1e-6 brush drawn under an infinite translate).
        // A list drawn as one image (a composite past SOURCE_OVER) culls a draw that places nothing before its brush is
        // placed: under an infinite placement (r27 32073), a singular world (r27 32870: a zero one; VM probe: a rank-one one)
        // or pushed clips that leave no pixel of the target, off it or not finite (VM probes; r27 32279: a clip recorded under
        // an infinite world). A list inlined by SOURCE_OVER plays its draws as drawn directly and checks them all (r47 47029:
        // a rank-one recorded world; 47919: an infinite placement; VM probes), though one under a NaN translation does
        // (r27 32544).
        let m = self.device_transform();
        let flat = m[0] * m[3] - m[1] * m[2] == 0.0 || self.play_unplaced;
        let unplaced = self.replay_depth > 0 && self.playing_as_image && (flat || self.play_dead_clips > 0);
        if let Some(crate::brush::BrushDef::Bitmap { interpolation: 5, xform, .. }) = &brush.def.as_ref().filter(|_| !unplaced) {
            if !xform.iter().all(|v| v.is_finite()) || !self.state.transform.iter().all(|v| v.is_finite()) {
                return Some(E_INVALIDARG);
            }
        }
        // The brush graph's transform takes the brush matrix to the device, the DPI scale included, in f32: an entry that
        // overflows there fails it as a non-finite one does (r30 42349: an effect brush's -3.4e38 terms at 144 dpi; r30
        // 42524: a bitmap brush's 3.4e38 translate at 192 dpi). A degenerate world culls the draw before the brush is placed
        // (r27 32705: a zero world over an overflowing translate draws nothing and latches nothing).
        // An effect image brush's own matrix is the one it was made with; its realized def folds the DPI out.
        let hq_xform = match (&brush.image, &brush.def) {
            (Some(i), _) => (i.interp == 5).then(|| i.made.1.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
            (None, Some(crate::brush::BrushDef::Bitmap { interpolation: 5, xform, .. })) => Some(*xform),
            _ => None,
        };
        // A list inlined by SOURCE_OVER places its draws as drawn directly, under the composed world (VM probes: an effect image
        // brush's text under an infinite recorded world or with an infinite translate; r47 47919).
        if let Some(x) = hq_xform.filter(|_| m[0] * m[3] - m[1] * m[2] != 0.0 && self.plays_direct() && (self.replay_depth > 0 || !flat)) {
            if !self.brush_to_device(Some(x)).iter().all(|v| v.is_finite()) {
                return Some(E_INVALIDARG);
            }
        }
        if unplaced { None } else { brush.fail }
    }

    /// Whether a draw with `brush` over the device rect `rect` needs an intermediate Direct2D can't allocate. A brush
    /// samples through an image-effect stage, which renders its image tile by tile as a transformed image does (see
    /// [`transformed_image_need`](Self::transformed_image_need)), when it is:
    /// - HIGH_QUALITY_CUBIC: the image is pre-scaled by the affine pre-scale factors (`hq_scales`, at least 0.01),
    ///   and the stage takes the rest of the transform;
    /// - ANISOTROPIC, through its mip intermediate ([`Brush::aniso_need_too_large`], over the pixels the rect touches);
    /// - an image brush over an effect or a cropped bitmap, whatever its interpolation.
    /// A singular matrix needs nothing (a zero ANISOTROPIC matrix samples the image's coarsest mip), except an all-zero
    /// HIGH_QUALITY_CUBIC one (see [`check_fill_brush`](Self::check_fill_brush)).
    pub(crate) fn brush_need_too_large(&self, brush: &PixelBrush, rect: [f32; 4]) -> bool {
        matches!(self.brush_need(brush, rect), ImageNeed::TooLarge)
    }

    /// [`brush_need_too_large`](Self::brush_need_too_large)'s need itself. A cropped bitmap's need that is empty on every
    /// tile is [`ImageNeed::Nothing`], and the draw paints nothing: a brush squashed so far on an axis that both ends of
    /// the need saturate to the same i32 (VM sweep of a cropped brush's second column scaled 1e-2 to 1e-20 under
    /// FillMesh, FillRectangle, aliased and antialiased FillGeometry and DrawRectangle: 1e-3 to 1e-8 fail, 1e-9 on draw
    /// nothing; r10 15241).
    pub(crate) fn brush_need(&self, brush: &PixelBrush, rect: [f32; 4]) -> ImageNeed {
        let fails = |b: bool| if b { ImageNeed::TooLarge } else { ImageNeed::Draws };
        let crate::brush::Brush::Bitmap { transform: m, interpolation, origin, .. } = &brush.brush else { return ImageNeed::Draws };
        let staged = *origin == crate::brush::BrushOrigin::StagedImage;
        // An all-zero HIGH_QUALITY_CUBIC matrix fails whatever its translation; any other brush that voids (singular or
        // non-finite; HIGH_QUALITY_CUBIC fails a non-finite one in `brush_error`) needs nothing (suite brsing-ib-tiny-b1).
        if m[..4] == [0.0; 4] {
            return fails(*interpolation == 5 && self.draw_pixels(rect).is_some());
        }
        if brush.brush.singular() || !m.iter().all(|v| v.is_finite()) {
            // A singular HIGH_QUALITY_CUBIC matrix that pre-scales an axis leaves its stage a singular rest to map the need back
            // through, as an all-zero one does; one that pre-scales neither draws, a bitmap's or an effect's (VM: r46 46084's
            // rank-1 matrix shrinking an effect image brush's rounded-rect fill at 192 dpi fails, as one shrinking a bitmap
            // brush's fill or stroke does; magnifying, the bitmap and the effect brush draw; CUBIC and MSL ones draw).
            let hq = *interpolation == 5 && m.iter().all(|v| v.is_finite()) && crate::brush::hq_scales(m) != [1.0, 1.0];
            return if hq { fails(self.draw_pixels(rect).is_some()) } else { ImageNeed::Draws };
        }
        let (m, limit) = match interpolation {
            5 => {
                let s = crate::brush::hq_scales(m);
                // With no axis to pre-scale a plain bitmap's cubic reads the bitmap itself, its extend modes the sampler's:
                // no intermediate holds the need, so none is too large (VM DDI of r30 42359: a 1x6 bitmap under a 3.4e38
                // matrix entry, one cubic draw from the bitmap over the whole 96x32 fill, S_OK).
                if s == [1.0, 1.0] && !staged {
                    return ImageNeed::Draws;
                }
                ([m[0] / s[0], m[1] / s[0], m[2] / s[1], m[3] / s[1], m[4], m[5]], 4096)
            }
            4 if !staged => {
                let c = self.reach_rect();
                let region = [rect[0].floor().max(c[0]), rect[1].floor().max(c[1]), rect[2].ceil().min(c[2]), rect[3].ceil().min(c[3])].map(|v| v as i32);
                return fails(region[0] < region[2] && region[1] < region[3] && brush.brush.aniso_need_too_large(region));
            }
            // An effect image brush realized per draw has its own Border rule ([`Self::image_brush_border_too_large`]):
            // a CLAMP speck draws through the Border shader (suite imgbrush-fx-speck-*).
            _ if staged && brush.image.is_none() => (*m, 4096),
            _ => return ImageNeed::Draws,
        };
        match self.draw_pixels(rect).map(|reg| self.tile_need(m, reg, *interpolation, limit)) {
            Some(ImageNeed::TooLarge) => ImageNeed::TooLarge,
            Some(ImageNeed::Nothing) if *interpolation != 5 => ImageNeed::Nothing,
            _ => ImageNeed::Draws,
        }
    }

    /// Whether a fill with a cropped image brush stops at the brush's need over the device rect `rect` (see
    /// [`brush_need`](Self::brush_need)): one too large latches INTERMEDIATE_TOO_LARGE, an empty one paints nothing.
    pub(crate) fn crop_need_stops(&mut self, brush: &PixelBrush, rect: [f32; 4]) -> bool {
        if brush.crop.is_none() || !(rect[0] < rect[2] && rect[1] < rect[3]) {
            return false;
        }
        match self.brush_need(brush, rect) {
            ImageNeed::TooLarge => { self.process_new_error(INTERMEDIATE_TOO_LARGE); true }
            ImageNeed::Nothing => true,
            ImageNeed::Draws => false,
        }
    }

    /// `brush` with a bitmap brush's brush→device matrix taken under the current transform, as a draw places it.
    fn brush_under_current(&self, brush: &PixelBrush) -> PixelBrush {
        let mut b = brush.clone();
        if let Some(crate::brush::BrushDef::Bitmap { xform, dpi, size, interpolation, .. }) = &brush.def {
            if let crate::brush::Brush::Bitmap { transform, .. } = &mut b.brush { *transform = self.bitmap_placement(Some(*xform), *dpi); }
            if let Some(row) = self.bitmap_vs_row(Some(*xform), *dpi, *size, *interpolation) { b.brush.set_vs_row(row); }
        }
        b
    }

    /// Whether a draw with an image brush whose source rect runs past its image (a bitmap, or an effect's output bounds),
    /// over the device rect `rect`, needs only the source rect's transparent padding. Native realizes the image over the
    /// draw's need, and when that need lies within the source rect yet holds none of the image it skips the draw: it
    /// changes nothing, even under COPY, whatever the extend modes (VM probe-862e; r27 32862). A need that leaves the
    /// source rect draws: the border extends its edge (probe-862d, a rotated brush clamped past the rect's left edge).
    /// The need is the pixel centres the draw covers mapped back to atlas texels and grown by the filter's reach, as
    /// [`image_brush_for_draw`](Self::image_brush_for_draw) sizes it.
    pub(crate) fn brush_samples_padding_only(&self, brush: &PixelBrush, rect: [f32; 4]) -> bool {
        let Brush::Bitmap { content: Some(c), to_source: t, interpolation, bitmap, .. } = &brush.brush else { return false };
        let Some(reg) = self.draw_pixels(rect) else { return false };
        let [x0, y0, x1, y1] = reg.map(|v| v as f32);
        let p = [[x0 + 0.5, y0 + 0.5], [x1 - 0.5, y0 + 0.5], [x0 + 0.5, y1 - 0.5], [x1 - 0.5, y1 - 0.5]]
            .map(|[x, y]| [t[0] * x + t[2] * y + t[4], t[1] * x + t[3] * y + t[5]]);
        let reach = match interpolation { 0 => 0.53125, 2 | 5 => 2.0, _ => 1.0 };
        let need: [[f32; 2]; 2] = core::array::from_fn(|k| [
            (p.iter().map(|q| q[k]).fold(f32::INFINITY, f32::min) - reach + 0.5).floor(),
            (p.iter().map(|q| q[k]).fold(f32::NEG_INFINITY, f32::max) + reach - 0.5).ceil(),
        ]);
        let size = [bitmap.width as f32, bitmap.height as f32];
        let inside = (0..2).all(|k| need[k][0].is_finite() && need[k][1].is_finite() && need[k][0] >= 0.0 && need[k][1] <= size[k]);
        inside && (0..2).any(|k| need[k][1] <= c[k] as f32 || need[k][0] >= c[k + 2] as f32)
    }

    /// The pixels whose centres the device rect `rect` covers within the clip and target, if any.
    pub(crate) fn draw_pixels(&self, rect: [f32; 4]) -> Option<[i32; 4]> {
        let clip = self.reach_rect();
        let reg = [
            (rect[0] - 0.5).ceil().max(clip[0]),
            (rect[1] - 0.5).ceil().max(clip[1]),
            (rect[2] - 0.5).ceil().min(clip[2]),
            (rect[3] - 0.5).ceil().min(clip[3]),
        ];
        (reg[0] < reg[2] && reg[1] < reg[3]).then(|| reg.map(|v| v as i32))
    }

    /// Filling with a brush whose source is an A8 (alpha-only) bitmap is rejected: native latches
    /// WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT at the fill (not at brush creation — an unused A8 brush is
    /// fine, r23 28128 vs 28744) and draws nothing.
    pub(crate) fn a8_brush_rejected(&mut self, brush: &PixelBrush) -> bool {
        if let crate::brush::Brush::Bitmap { bitmap, .. } = &brush.brush {
            if bitmap.format.0 == 65 {
                self.process_new_error(UNSUPPORTED_PIXEL_FORMAT);
                return true;
            }
        }
        false
    }

    pub(crate) fn check_domain(&mut self, d: Domain) -> bool {
        if d.factory_id != self.domain.factory_id {
            self.process_new_error(WRONG_FACTORY);
            return false;
        }
        if d.device_id != self.domain.device_id {
            self.process_new_error(WRONG_RESOURCE_DOMAIN);
            return false;
        }
        true
    }

    /// `(factory_id, device_id)` a resource created on this context records, so a later draw of it on
    /// another context domain-checks correctly (the FFI bitmap path; brushes carry `Domain` directly).
    pub fn domain_ids(&self) -> (u64, u64) {
        (self.domain.factory_id, self.domain.device_id)
    }

    /// A fresh device context in the same resource domain (same factory + device). `CreateCompatible-
    /// RenderTarget` builds its offscreen target this way so the bitmap it hands back draws on the
    /// parent without latching WRONG_RESOURCE_DOMAIN, exactly as native's compatible target (which
    /// shares the parent's device) does.
    pub fn sibling(&self) -> DeviceContext {
        DeviceContext::new(self.domain)
    }

    /// Public [`check_domain`] for the FFI: latch WRONG_FACTORY / WRONG_RESOURCE_DOMAIN (deferred to
    /// EndDraw) and return false when a drawn resource's `(factory_id, device_id)` is not this domain.
    pub fn check_draw_domain(&mut self, factory_id: u64, device_id: u64) -> bool {
        self.check_domain(Domain { factory_id, device_id })
    }

    // --- state setters / getters --------------------------------------------------------------

    /// `SetTransform`. Any finite matrix is accepted. Takes effect on the next draw even when set
    /// outside a draw (plain field — the native deferred-batch replay is an optimization with no
    /// observable difference for the CPU path).
    pub fn set_transform(&mut self, m: [f32; 6]) {
        self.keep_queue = true; // a state setter: the queued root draws keep the state they were made under
        let _a = self.api(40, 0, None);
        self.state.transform = m;
    }
    pub fn get_transform(&self) -> [f32; 6] {
        self.state.transform
    }

    /// `SetAntialiasMode`: stored only when `mode <= 1`; otherwise silently ignored.
    pub fn set_antialias_mode(&mut self, mode: u32) {
        if mode <= 1 {
            self.state.aa = mode;
        }
    }
    pub fn get_antialias_mode(&self) -> u32 {
        self.state.aa
    }

    /// `SetTextAntialiasMode`: stored only when `mode <= 3`.
    pub fn set_text_antialias_mode(&mut self, mode: u32) {
        if mode <= 3 {
            self.keep_queue = true; // a state setter: the queued root draws keep the state they were made under
        let _a = self.api(24, 0, None);
            self.state.text_aa = mode;
        }
    }
    pub fn get_text_antialias_mode(&self) -> u32 {
        self.state.text_aa
    }

    /// The text antialias mode a glyph run draws with. Native resolves DEFAULT against the alpha mode of
    /// the surface drawn to, and inside a layer pushed with IGNORE_ALPHA that surface ignores alpha, so
    /// DEFAULT draws ClearType there. Elsewhere DEFAULT stays for the target to resolve.
    pub(crate) fn text_aa_for_draw(&self) -> u32 {
        if self.state.text_aa == 0 && self.ignore_alpha_layer() { 1 } else { self.state.text_aa }
    }

    /// Whether the innermost pushed layer was pushed with IGNORE_ALPHA.
    pub(crate) fn ignore_alpha_layer(&self) -> bool {
        self.stack.iter().rev().find_map(|f| match f {
            crate::layer::Frame::Layer { params, .. } => Some(params.ignore_alpha),
            _ => None,
        }) == Some(true)
    }

    /// `FillMesh` and `DrawSpriteBatch` require aliased antialias mode: native latches
    /// `D2DERR_WRONG_STATE` (the sticky error, surfaced at the next HRESULT-returning call and at
    /// `EndDraw` with the op's tags) and draws nothing in per-primitive mode. Returns whether the draw
    /// may proceed. (Native's `FillMesh` / `DrawSpriteBatch`: both
    /// `if (antialiasMode != ALIASED) error = 0x88990001`; `DrawGradientMesh` has NO such check.)
    pub fn aliased_draw_check(&mut self) -> bool {
        // The aliased-mode precondition latches WRONG_STATE even when an earlier inf-X FillMesh poisoned
        // the pipeline (7000-7999 rerun 7750). `in_draw` comes first (outside BeginDraw is WRONG_STATE).
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
            return false;
        }
        if self.state.aa != 1 {
            self.process_new_error(WRONG_STATE);
            return false;
        }
        if !self.ready_to_draw() {
            return false;
        }
        true
    }

    /// The latched draw error (`S_OK` if none), WITHOUT clearing it. Native keeps a sticky error state
    /// and returns it from subsequent HRESULT-returning methods (e.g. `CreateCommandList`) until
    /// `EndDraw`/`Flush` clears it, so a resource/command call after a failed draw fails too.
    pub fn current_error(&self) -> HRESULT {
        self.error
    }

    /// Fill mesh triangles flat with a solid brush, each one on its own through WARP's D3D triangle
    /// rasterizer (1/256-subpixel snap + top-left rule) — the aliased rule native's FillMesh uses, not
    /// the geometry scan converter (which places the triangle edge a pixel differently, VM-confirmed).
    /// Call only after [`aliased_draw_check`] passes.
    pub fn fill_mesh_solid(&mut self, tris: &[[f32; 2]; 3], brush: &SolidColorBrush) {
        // Recording, a command list keeps the triangle and fills it where it is drawn (r23 28478).
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::Mesh { state, dpi, tri: *tris, color: brush.color, opacity: brush.opacity });
            return;
        }
        let m = self.device_transform();
        let col = brush.color();
        let a = col[3] * brush.opacity();
        let rgba = [col[0] * a, col[1] * a, col[2] * a, a]; // premultiplied, full coverage
        let blend = blend_of(self.state.blend);
        let clip = self.mesh_clip();
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            let (w, h) = (buf.desc.width as f32, buf.desc.height as f32);
            for t in mesh_triangles(&m, tris, w, h) {
                let xy = t.map(|v| [v[0], v[1]]);
                note_mesh_bands(&mut self.warp_nodes, &mut self.warp_mesh_open, &mut self.mesh_bad, t, clip, h as usize, true, |x, y| crate::warp::blend_px(buf, x, y, rgba, blend, true));
                if xy.iter().flatten().any(|v| !v.is_finite()) {
                    // A front-facing fan with a non-finite clipped position but finite clip values rasterizes
                    // at its converted positions in the solid colour (VM probe: r19 24242's fan off an
                    // infinite vertex, drawn solid). One whose clip values are NaN is not modelled here.
                    let q = cvt_nan_positions(t);
                    if t.iter().all(|v| !v[2].is_nan()) && crate::warp::setup_accepts(q) && crate::warp::exact_front_facing(q) {
                        let (p, area) = crate::warp::snap_tri(q);
                        crate::warp::cover_tri(p, area, w as i64, h as i64, |x, y| crate::warp::blend_px(buf, x, y, rgba, blend, true));
                    }
                    continue;
                }
                // SetupTriangle culls a back face: AddTriangles' front-facing swap keys on an f32 cross that
                // overflows to NaN on a huge vertex and swaps, so the fan can come out back-facing (r18 23314).
                if !crate::warp::setup_accepts(xy) {
                    continue;
                }
                let v: [crate::warp::Vert; 3] = core::array::from_fn(|k| crate::warp::Vert { pos: xy[k], rgba });
                crate::warp::fill_triangle(buf, v, blend, true);
            }
        }
    }

    /// The pixel columns and rows `[x0, y0, x1, y1)` a mesh draw rasterizes: the target under every
    /// pushed clip and layer, as WARP's scissor (pixel centres inside). A layer's is its device pixel
    /// rect, cut to its geometric mask's bounds when it has one.
    /// Record where a sprite triangle (`[x, y, 1]` device px) with a non-finite corner faults WARP's
    /// rasterizer ([`note_mesh_bands`]), after WARP's viewport clip; it paints nothing. Sprites are not
    /// culled, so a back face is set up with its winding reversed.
    pub(crate) fn note_fault_triangle(&mut self, t: [[f32; 3]; 3]) {
        let clip = self.mesh_clip();
        let Some(buf) = &self.target else { return };
        let (w, h) = (buf.desc.width as f32, buf.desc.height as f32);
        let tris = match crate::warp::clip_triangle(t, [0.0, 0.0, w, h]) {
            crate::warp::Clipped::Rejected => Vec::new(),
            crate::warp::Clipped::Inside => vec![t],
            crate::warp::Clipped::Fan(f) => f,
        };
        for t in tris {
            let t = if crate::warp::setup_accepts(cvt_nan_positions(t)) { t } else { [t[0], t[2], t[1]] };
            note_mesh_bands(&mut self.warp_nodes, &mut self.warp_mesh_open, &mut self.mesh_bad, t, clip, h as usize, false, |_, _| {});
        }
    }

    /// The device pixel rect the hard clips leave: the aliased axis-aligned clips (by pixel centre) and the layers' pixel
    /// rects, within the target. An antialiased clip does not cut a primitive; its strips composite at the pop.
    fn hard_clip(&self) -> [i32; 4] {
        let (w, h) = self.target.as_ref().map_or((0, 0), |t| (t.desc.width as i32, t.desc.height as i32));
        let centre = |v: f32| if v.is_nan() { 0 } else { (v as f64 - 0.5).ceil().clamp(-1e9, 1e9) as i32 };
        self.stack.iter().fold([0, 0, w, h], |r, f| {
            let b = match f {
                crate::layer::Frame::Clip { rect, aliased: true, .. } => rect.map(centre),
                crate::layer::Frame::Layer { params, .. } => match &params.native {
                    Some(n) if n.nan => [0; 4],
                    Some(n) => n.rect,
                    None => return r,
                },
                crate::layer::Frame::Clip { .. } => return r,
            };
            [r[0].max(b[0]), r[1].max(b[1]), r[2].min(b[2]), r[3].min(b[3])]
        })
    }

    fn mesh_clip(&self) -> [i64; 4] {
        let (w, h) = self.target.as_ref().map_or((0, 0), |t| (t.desc.width as i64, t.desc.height as i64));
        let centre = |v: f32| if v.is_nan() { 0 } else { (v as f64 - 0.5).ceil().clamp(-1e15, 1e15) as i64 };
        self.stack.iter().fold([0, 0, w, h], |r, f| {
            let b = match f {
                crate::layer::Frame::Clip { rect, .. } => rect.map(centre),
                crate::layer::Frame::Layer { params, .. } => match (&params.native, params.mask_bounds) {
                    (Some(n), _) if n.nan => [0; 4],
                    (Some(n), _) => n.rect.map(i64::from),
                    (None, Some(m)) => {
                        let b = params.bounds;
                        [b[0].max(m[0]), b[1].max(m[1]), b[2].min(m[2]), b[3].min(m[3])].map(centre)
                    }
                    (None, None) => params.bounds.map(centre),
                },
            };
            [r[0].max(b[0]), r[1].max(b[1]), r[2].min(b[2]), r[3].min(b[3])]
        })
    }

    /// Fill one mesh triangle with a gradient/bitmap/image brush, through the *same* WARP D3D
    /// triangle rule as [`fill_mesh_solid`] (1/256 snap + top-left) with a per-pixel brush source —
    /// the aliased, per-triangle rule native's `FillMesh` uses for every brush. Call only after
    /// [`aliased_draw_check`] passes.
    pub fn fill_mesh_brush(&mut self, tris: &[[f32; 2]; 3], brush: &PixelBrush) {
        // FillMesh validates its brush like any other fill (as fill_rectangle_brush does): an A8
        // (alpha-only) image brush latches WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT, and native runs this check
        // even while RECORDING a command list, so the error tags to the nested fill_mesh index (r23 28733:
        // the A8 brush inside a recorded list latches at the list's nested tag, not a later draw).
        // check_brush also skips a singular brush, replacing the old singular-only guard; the mesh then
        // records (replay re-realizes the brush and re-enters this with recording off, rerunning the check).
        if !self.check_brush(brush) {
            return;
        }
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::MeshBrush { state, dpi, tri: *tris, brush: brush.clone() });
            return;
        }
        // Gradient brushes realize lazily per draw under the current device transform (as fills/strokes).
        let grad_rr = self.realize_brush_for_draw(brush);
        let brush = grad_rr.as_ref().unwrap_or(brush);
        let m = self.device_transform();
        // A cropped image brush's need over the triangle's device bounds can fail the draw or leave nothing to draw
        // ([`Self::crop_need_stops`]), ahead of its realization taking a slot of the frame's atlas.
        if let Some(t) = &self.target {
            let q = tris.map(|p| apply(&m, p[0], p[1]));
            let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
            let visible = [lo(0).max(0.0), lo(1).max(0.0), hi(0).min(t.desc.width as f32), hi(1).min(t.desc.height as f32)];
            if q.iter().flatten().all(|v| v.is_finite()) && self.crop_need_stops(brush, visible) {
                return;
            }
        }
        // A cropped bitmap image brush is realized for the draw over the triangle's device bounds, as a fill's is (VM: an
        // ANISOTROPIC mesh fill's texcoord plane is normalized over the bitmap's own 16 texels, not its 24-texel tile).
        let per_draw = match (brush.crop.is_some(), &self.target) {
            (true, Some(t)) => {
                let q = tris.map(|p| apply(&m, p[0], p[1]));
                let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
                let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
                let d = [lo(0).floor().max(0.0), lo(1).floor().max(0.0), hi(0).ceil().min(t.desc.width as f32), hi(1).ceil().min(t.desc.height as f32)];
                d.iter().all(|v| v.is_finite()).then(|| self.image_brush_for_draw(brush, d.map(|v| v as i32), false, true)).flatten().map(|mut pb| { pb.brush.keep_cell_quad(false); pb })
            }
            _ => None,
        };
        let brush = per_draw.as_ref().unwrap_or(brush);
        let blend = blend_of(self.state.blend);
        let clip = self.mesh_clip();
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            let (w, h) = (buf.desc.width as f32, buf.desc.height as f32);
            // The brush is evaluated at the mesh triangle's own vertices and the frustum clip carries those
            // values onto each piece with its position, so a piece cut from a far vertex takes the planes
            // fitted from them (VM probes: FillMesh triangles reaching ±1e9 or 3.4e38 under radial, bitmap
            // and linear brushes; 23213's linear pieces match native's planes bit for bit).
            let setup = mesh_setup_triangle(&m, tris);
            let attrs = crate::brush::brush_vertex_attrs(setup.map(|v| [v[0], v[1]]), &brush.brush)
                .filter(|_| setup.iter().flatten().all(|v| v.is_finite()));
            let tri: [[f32; 5]; 3] = core::array::from_fn(|i| {
                let a = attrs.map_or([0.0; 2], |a| a[i]);
                [setup[i][0], setup[i][1], 1.0, a[0], a[1]]
            });
            // An unclipped triangle fits its planes from the provoking (last) vertex, a clipped piece from
            // its fan vertex.
            let (pieces, order) = match crate::warp::clip_triangle(tri, [0.0, 0.0, w, h]) {
                crate::warp::Clipped::Rejected => (Vec::new(), [0, 1, 2]),
                crate::warp::Clipped::Inside => (vec![tri], [2, 0, 1]),
                crate::warp::Clipped::Fan(f) => (f, [0, 1, 2]),
            };
            let nan_faults = !matches!(brush.brush, crate::brush::Brush::Bitmap { origin, .. } if !matches!(origin, crate::brush::BrushOrigin::PlainBitmap));
            for piece in pieces {
                let t = piece.map(|v| [v[0], v[1], v[2]]);
                let xy = t.map(|v| [v[0], v[1]]);
                // A brush's inverted quads take its sample at the clipped vertex's NaN texcoord.
                note_mesh_bands(&mut self.warp_nodes, &mut self.warp_mesh_open, &mut self.mesh_bad, t, clip, h as usize, nan_faults, |x, y| crate::brush::fill_px_brush_nan_texcoord(buf, x, y, &brush.brush, blend));
                if xy.iter().flatten().any(|v| !v.is_finite()) {
                    // A front-facing fan with a non-finite clipped vertex still rasterizes at its converted
                    // positions. The brush values clipped onto that vertex come out NaN (a NaN clip factor, or
                    // zero times the far vertex's infinite texcoord), so it samples at a NaN texcoord (r14
                    // 19786; r19 24242's fan off an infinite vertex).
                    let q = cvt_nan_positions(t);
                    if crate::warp::setup_accepts(q) && crate::warp::exact_front_facing(q) {
                        crate::brush::fill_triangle_brush_nan_texcoord(buf, q, &brush.brush, blend);
                    }
                    continue;
                }
                if !crate::warp::setup_accepts(xy) {
                    continue; // a back face (see `fill_mesh_solid`)
                }
                if attrs.is_some() {
                    crate::brush::fill_mesh_piece_brush(buf, piece, order, &brush.brush, blend);
                } else {
                    crate::brush::fill_triangle_brush(buf, xy, &brush.brush, blend);
                }
            }
        }
    }

    /// `SetPrimitiveBlend`: stored only when `mode <= 4`.
    pub fn set_primitive_blend(&mut self, mode: u32) {
        if mode <= 4 {
            self.keep_queue = true; // a state setter: the queued root draws keep the state they were made under
        let _a = self.api(24, 0, None);
            self.state.blend = mode;
        }
    }
    pub fn get_primitive_blend(&self) -> u32 {
        self.state.blend
    }

    /// `SetUnitMode`: stored only when `mode <= 1`.
    pub fn set_unit_mode(&mut self, mode: u32) {
        if mode <= 1 {
            self.keep_queue = true; // a state setter: the queued root draws keep the state they were made under
        let _a = self.api(24, 0, None);
            if mode != self.state.unit { self.image_key_changed(); }
            self.state.unit = mode;
        }
    }

    /// The deferred image context batches DrawImages under one unit mode and DPI: one under another renders those
    /// pending first, closing the atlas set they packed, so the next packs a new set from the origin (d2d1's deferred
    /// DrawImage, its key the unit mode and DPI; r30 42932: a crop's Border quad at 192 dpi at (0, 0) of the atlas the
    /// 96 dpi fill's cells opened).
    /// ponytail: closed at the change itself, not at the next DrawImage, so a change undone before one closes it too.
    fn image_key_changed(&mut self) {
        self.flush_deferred();
        if self.in_draw && frame_set_open() {
            self.atlas.set.borrow_mut().retire();
            self.atlas.set.borrow_mut().clear();
            self.atlas = SlowAtlas::default();
            self.point_frame_shelf();
        }
    }
    pub fn get_unit_mode(&self) -> u32 {
        self.state.unit
    }

    /// `SetDpi`. `(0,0)` resets to the default (96 — no desktop factory here); any other pair with
    /// both components `> 0` is stored; a negative/mixed pair is dropped.
    pub fn set_dpi(&mut self, x: f32, y: f32) {
        let was = self.dpi;
        if x == 0.0 && y == 0.0 {
            self.dpi = (96.0, 96.0);
        } else if x > 0.0 && y > 0.0 {
            self.dpi = (x, y);
        }
        if self.dpi != was { self.image_key_changed(); }
    }
    pub fn get_dpi(&self) -> (f32, f32) {
        self.dpi
    }

    /// Puts `dpi` in place for a draw of this context's own, returning the DPI it replaces; unlike [`Self::set_dpi`] it
    /// leaves the deferred image context's key alone.
    pub(crate) fn replace_dpi(&mut self, dpi: (f32, f32)) -> (f32, f32) {
        std::mem::replace(&mut self.dpi, dpi)
    }

    /// `SetTags` / `GetTags`: the current tags (not the error tags).
    pub fn set_tags(&mut self, tag1: u64, tag2: u64) {
        self.keep_queue = true; // a state setter: the queued root draws keep the state they were made under
        let _a = self.api(32, 0, None);
        self.state.tags = (tag1, tag2);
    }
    pub fn get_tags(&self) -> (u64, u64) {
        self.state.tags
    }

    pub fn is_in_draw(&self) -> bool {
        self.in_draw
    }

    // --- drawing-state blocks -----------------------------------------------------------------

    /// `SaveDrawingState`: copy this context's state into `block`. Silent no-op if the block belongs
    /// to a different factory.
    pub fn save_drawing_state(&self, block: &mut DrawingStateBlock) {
        if block.factory_id == self.domain.factory_id {
            block.state = self.state;
        }
    }

    /// `RestoreDrawingState`: apply `block`'s state back. Silent no-op across factories. The block
    /// only ever holds values its setters already validated, so a direct assignment matches
    /// restoring field by field.
    pub fn restore_drawing_state(&mut self, block: &DrawingStateBlock) {
        if block.factory_id == self.domain.factory_id {
            self.state = block.state;
        }
    }

    // --- push / pop (phase 2A: clips, layers, composition) ------------------------------------
    // A push swaps the bound target for a working offscreen — a backdrop copy for a clip (so draws
    // blend against the real target) or transparent for a layer (group isolation) — and the matching
    // pop composites it back (`crate::layer`). The stack still carries the 1A balance rules so
    // EndDraw reports PUSH_POP_UNBALANCED and a mismatched Pop reports POP_DID_NOT_MATCH_PUSH.

    /// `PushAxisAlignedClip(rect, antialiasMode)`. `rect` is normalised and mapped through the device
    /// transform (axis-aligned under scale/translate; a rotated transform would need a quad clip, not
    /// reached by the 2A scenes). `antialias > 1` ⇒ `E_INVALIDARG`.
    pub fn push_axis_aligned_clip(&mut self, rect: [f32; 4], antialias: u32) {
        let a = self.api(40, 0, None);
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
            return;
        }
        if antialias > 1 {
            self.process_new_error(E_INVALIDARG);
            return;
        }
        // Recorded into a command list: replayed under the playback transform (clclip-* probes). The live
        // clip stack is untouched (r23 28711, 28261: a recorded push left a stray frame there).
        if let Some(list) = self.recording.clone() {
            let (mut state, dpi) = self.rec_env();
            // The clip is axis-aligned where it is recorded: the box of the rect's corners under the
            // recording transform, which only the playback transform may then turn (clclip p2/p3).
            let w = state.transform;
            // As native stores it, the rect ordered as a FillRectangle's is.
            let src = (fill_rect_order(rect), w);
            let c = [[rect[0], rect[1]], [rect[2], rect[1]], [rect[0], rect[3]], [rect[2], rect[3]]]
                .map(|[x, y]| [w[0] * x + w[2] * y + w[4], w[1] * x + w[3] * y + w[5]]);
            let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
            state.transform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            let rect = [lo(0), lo(1), hi(0), hi(1)];
            self.record(RecCmd::PushClip { state, dpi, rect, antialias, src });
            list.borrow_mut().frames.push(true);
            return;
        }
        // A clip pushed under a singular turn or skew is the box of the rect's four corners, not empty: native
        // keeps drawing inside that box, aliased or antialiased (VM probes on r19 24013's singular matrix).
        let m = self.device_transform();
        let dev = if m[1] != 0.0 || m[2] != 0.0 { self.device_corner_box(rect) } else { self.device_clip_rect(rect) };
        let finite = rect.iter().all(|v| v.is_finite()) && self.device_transform().iter().all(|v| v.is_finite());
        let corner = self.target.as_ref().filter(|_| finite).and_then(|t| {
            crate::layer::degenerate_clip_pixel(dev, antialias == 1, t.desc.width as i32, t.desc.height as i32)
        });
        let saved = self.swap_working(true);
        self.stack.push(crate::layer::Frame::Clip { saved, rect: dev, aliased: antialias == 1, min_rule: Vec::new(), corner });
        // An antialiased clip copies each fractional edge's strip of the target, then sets the clip.
        let edges = if antialias == 1 { [false; 4] } else { self.clip_strip_edges(dev) };
        for _ in edges.iter().filter(|&&e| e) {
            self.queue(&a, crate::batch::Prim::Mark);
        }
        self.queue(&a, crate::batch::Prim::Mark);
    }

    /// Which edges of an antialiased clip's device rect `r` have a strip, left, right, top and bottom: a fractional edge
    /// inside the target.
    // ponytail: d2d1 also skips an edge on its parent clip's; not modelled.
    fn clip_strip_edges(&self, r: [f32; 4]) -> [bool; 4] {
        let Some(t) = self.target.as_ref() else { return [false; 4] };
        let (w, h) = (t.desc.width as f32, t.desc.height as f32);
        if !(r[2] > r[0] && r[3] > r[1]) {
            return [false; 4];
        }
        let strip = |v: f32, n: f32| v.is_finite() && v.fract() != 0.0 && v > 0.0 && v < n;
        [strip(r[0], w), strip(r[2], w), strip(r[1], h), strip(r[3], h)]
    }

    /// WARP's nodes for an antialiased clip's popped edge strips (edges `e` of its device rect `r`). Each strip is drawn
    /// from the copy of it taken at the push, which that batch wrote, so the batch ends first. The left and right strips
    /// are one draw from their cache, the top and bottom strips and the corners another; each strip or corner is a quad
    /// of 2 triangles, a primitive each where it lies on the target (VM DDI of r14 19633's minimal scene: a 1-quad and a
    /// 4-quad draw).
    fn warp_strip_nodes(&mut self, r: [f32; 4], e: [bool; 4]) {
        if !e.contains(&true) {
            return;
        }
        self.warp_batch_end();
        let Some((w, h)) = self.target.as_ref().map(|t| (t.desc.width as i64, t.desc.height as i64)) else { return };
        let [l, t, rr, b] = r.map(|v| v.floor() as i64);
        let (rows, cols) = ((r[1].ceil() as i64, b), (r[0].ceil() as i64, rr));
        let inside = |v: i64, n: i64| v >= 0 && v < n;
        let mut v = (0u32, 0u64);
        for (k, x) in [(0, l), (1, rr)] {
            if e[k] && inside(x, w) && rows.0.max(0) < rows.1.min(h) {
                v = (v.0 + 2, v.1 | self.warp_tiles(rows.0, rows.1));
            }
        }
        let mut hz = (0u32, 0u64);
        for (k, y) in [(2, t), (3, b)] {
            if e[k] && inside(y, h) && cols.0.max(0) < cols.1.min(w) {
                hz = (hz.0 + 2, hz.1 | self.warp_tiles(y, y + 1));
            }
        }
        for (vk, x) in [(0, l), (1, rr)] {
            for (hk, y) in [(2, t), (3, b)] {
                if e[vk] && e[hk] && inside(x, w) && inside(y, h) {
                    hz = (hz.0 + 2, hz.1 | self.warp_tiles(y, y + 1));
                }
            }
        }
        self.warp_nodes.extend([v, hz].into_iter().filter(|n| n.0 > 0).map(|(c, m)| (c, m, false)));
    }

    /// A primitive the API call `a` queues on the target ([`Self::api`]).
    pub(crate) fn queue(&mut self, a: &Api, p: crate::batch::Prim) {
        if a.1 {
            let f = self.batch.prim(p);
            self.rendered(f);
        }
    }

    pub fn pop_axis_aligned_clip(&mut self) {
        use crate::batch::Prim;
        let a = self.api(16, 0, None);
        let top = match self.stack.last() {
            Some(crate::layer::Frame::Clip { rect, aliased, .. }) => Some((*rect, *aliased)),
            _ => None,
        };
        let depth = self.stack.len();
        self.pop_clip_or_layer(true);
        let Some((r, aliased)) = top.filter(|_| self.stack.len() < depth) else { return };
        // The parent clip set again, then an antialiased clip's edge strips redrawn, left, right, top, bottom, then the
        // corners between them.
        self.queue(&a, Prim::Mark);
        let e = if aliased { [false; 4] } else { self.clip_strip_edges(r) };
        self.warp_strip_nodes(r, e);
        for k in (0..4).filter(|&k| e[k]) {
            self.queue(&a, Prim::Strip(k < 2));
        }
        for v in &e[..2] {
            for h in &e[2..] {
                if *v && *h {
                    self.queue(&a, Prim::Corner);
                }
            }
        }
    }

    /// `PushLayer(D2D1_LAYER_PARAMETERS1, layer?)`: redirect drawing into an offscreen and capture the
    /// composite-back parameters — content bounds (device space), constant opacity, the geometric-mask
    /// coverage (the mask filled at `mask_aa` under `maskTransform × world`) and the opacity-brush
    /// per-pixel alpha. `layer_options` (LAYER_OPTIONS1): bit 1
    /// INITIALIZE_FROM_BACKGROUND starts the offscreen from the backdrop instead of transparent; bit 2
    /// IGNORE_ALPHA treats the layer as opaque at composite-back (native `CBaseRenderTarget::PushLayer`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_layer(
        &mut self,
        bounds: [f32; 4],
        mask: Option<&crate::geometry::Geometry>,
        mask_aa: u32,
        mask_transform: Option<[f32; 6]>,
        opacity: f32,
        opacity_brush: Option<&PixelBrush>,
        layer_options: u32,
    ) {
        let a = self.api(104, 0, None);
        let depth = self.stack.len();
        // A layer flushes the batch, so an image brush's graph is made again inside it (see `crop_brush_for_draw`).
        self.atlas.generation = next_generation();
        self.push_layer_as(bounds, mask, mask_aa, mask_transform, opacity, opacity_brush, layer_options, false);
        // Its begin, a copy and its clip, then its clear unless it starts from the background.
        if self.stack.len() > depth && opacity_brush.is_none() {
            for _ in 0..3 {
                self.queue(&a, crate::batch::Prim::Mark);
            }
            if layer_options & 1 == 0 {
                self.queue(&a, crate::batch::Prim::LayerFill(1));
            }
        }
    }

    /// [`Self::push_layer`]; `clip` marks the layer Direct2D makes of an axis-aligned clip replayed under
    /// a rotation or skew, which pops differently (`LayerParams::init_quad`).
    #[allow(clippy::too_many_arguments)]
    fn push_layer_as(
        &mut self,
        bounds: [f32; 4],
        mask: Option<&crate::geometry::Geometry>,
        mask_aa: u32,
        mask_transform: Option<[f32; 6]>,
        opacity: f32,
        opacity_brush: Option<&PixelBrush>,
        layer_options: u32,
        clip: bool,
    ) {
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
            return;
        }
        // A mask antialias mode past ALIASED fails the push with E_INVALIDARG (r27).
        if mask_aa > 1 {
            self.process_new_error(E_INVALIDARG);
        }
        // While recording, keep the DIP inputs — replay re-resolves the bounds/mask under the replay
        // transform (native records the layer device-independently).
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::PushLayer {
                state,
                dpi,
                bounds,
                mask: mask.cloned(),
                mask_aa,
                mask_transform,
                opacity,
                opacity_brush: opacity_brush.cloned(),
                layer_options,
            });
            if let Some(list) = &self.recording {
                list.borrow_mut().frames.push(false);
            }
            return;
        }
        // The layer's draws go to its own target.
        self.warp_batch_end();
        let (w, h) = self.target.as_ref().map(|t| (t.desc.width, t.desc.height)).unwrap_or((0, 0));
        let dm = self.device_transform();
        // A rounded-rect mask with an infinite edge masks as one reaching off to that side, its corners rounded where they
        // are finite, while every edge running off to infinity lies wholly past one side of the target; one that crosses into
        // it voids the mask, as any non-finite mask does (VM probes: a +inf or -inf top masks as a 1e30 one does when its
        // corner radius carries the sides past the target, and nothing when the sides start inside it, a radius of 0, 1e-4,
        // 1 or 5, or a negative one, included; a FillGeometry of it, an ellipse with an infinite centre mask nothing; r47
        // 47244, r18 23807).
        let far = mask.and_then(|g| match g {
            crate::geometry::Geometry::Rounded { rect, radius } if rect.iter().all(|v| !v.is_nan()) && rect.iter().any(|v| v.is_infinite()) => {
                let far = crate::geometry::Geometry::Rounded { rect: rect.map(|v| v.clamp(-1e30, 1e30)), radius: *radius };
                let mm = compose(&dm, &mask_transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).map(|v| v as f64)).map(|v| v as f32);
                let (fw, fh) = (w as f32, h as f32);
                let away = |p: [f32; 2], q: [f32; 2]| {
                    let huge = |a: [f32; 2]| a.iter().any(|v| v.abs() >= 1e29);
                    !(huge(p) || huge(q)) || (p[0] >= fw && q[0] >= fw) || (p[0] <= 0.0 && q[0] <= 0.0) || (p[1] >= fh && q[1] >= fh) || (p[1] <= 0.0 && q[1] <= 0.0)
                };
                // The outline's sides and corner chords, its radii held to [0, half the extent].
                let [l, t, r, b] = match &far { crate::geometry::Geometry::Rounded { rect: q, .. } => [q[0].min(q[2]), q[1].min(q[3]), q[0].max(q[2]), q[1].max(q[3])], _ => [0.0; 4] };
                let (rx, ry) = (radius[0].max(0.0).min((r - l) / 2.0), radius[1].max(0.0).min((b - t) / 2.0));
                let pts = [[l + rx, t], [r - rx, t], [r, t + ry], [r, b - ry], [r - rx, b], [l + rx, b], [l, b - ry], [l, t + ry]]
                    .map(|[x, y]| [mm[0] * x + mm[2] * y + mm[4], mm[1] * x + mm[3] * y + mm[5]]);
                (0..8).all(|i| away(pts[i], pts[(i + 1) % 8])).then_some(far)
            }
            _ => None,
        });
        let mask = far.as_ref().or(mask);
        // The pop clamps the layer opacity to the target's range, [0, 1] on an 8bpc target, ±65504 on a
        // half-float one, ±FLT_MAX on a float one, a NaN taking the top (r27 32477: 1.5 composites as 1).
        let opacity = {
            let (lo, hi) = match self.target.as_ref().map(|t| t.desc.format.0) {
                Some(10) => (-65504.0, 65504.0),
                Some(2) => (-f32::MAX, f32::MAX),
                _ => (0.0, 1.0),
            };
            if opacity <= hi { opacity.max(lo) } else { hi }
        };
        // A geometric mask makes the layer's clip geometry the mask itself — when its own bounds (under the
        // mask transform) already lie inside the content bounds, are empty, or the content bounds are
        // unbounded on both ends of an axis — or else the mask cut by the content bounds, the cut holding
        // infinite bounds to ±FLT_MAX (fuzz r19 24248: an infinite right edge still cuts finitely).
        let mask_only = mask.is_some_and(|g| {
            let [l, t, r, b] = bounds;
            let unbounded = l <= -f32::MAX && r >= f32::MAX || t <= -f32::MAX && b >= f32::MAX;
            let mt = mask_transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            let [ml, mtop, mr, mb] = g.get_bounds(&mt);
            unbounded || ml >= mr || mtop >= mb || (ml >= l && mtop >= t && r >= mr && b >= mb)
        });
        let bounds = if mask.is_some() { bounds.map(|v| v.clamp(-f32::MAX, f32::MAX)) } else { bounds };
        // A rotated/sheared/singular device transform turns the layer bounds into a non-axis-aligned
        // (or zero-area) quad; native clips the layer to that transformed quad as geometry, not to its
        // AABB (fuzz 1254/983: a collinear det-0 transform cleared the whole AABB box instead of the
        // thin line). Rasterise the quad to a content-bounds coverage mask and keep `bounds` as its
        // AABB (just the loop extent). Axis-aligned stays `layer_bounds_cova`.
        let (dev_bounds, bounds_mask) = if dm[1] != 0.0 || dm[2] != 0.0 || dm[0] * dm[3] - dm[1] * dm[2] == 0.0 {
            let cs = [apply(&dm, bounds[0], bounds[1]), apply(&dm, bounds[2], bounds[1]), apply(&dm, bounds[2], bounds[3]), apply(&dm, bounds[0], bounds[3])];
            let (xs, ys) = (cs.map(|c| c[0]), cs.map(|c| c[1]));
            let aabb = [
                xs.iter().copied().fold(f32::INFINITY, f32::min),
                ys.iter().copied().fold(f32::INFINITY, f32::min),
                xs.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                ys.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            ];
            let cov = if mask_aa == 1 && cs.iter().flatten().all(|v| v.is_finite()) {
                crate::layer::aliased_quad_cov(&cs, w as usize, h as usize)
            } else {
                self.render_mask(&crate::geometry::Geometry::Rect(bounds), mask_aa, &dm, w, h)
            };
            (aabb, Some((cov, cs)))
        } else {
            (self.device_rect(bounds), None)
        };
        let (bounds_mask, bounds_quad) = bounds_mask.map_or((None, None), |(m, q)| (Some(m), Some(q)));
        let mt = mask_transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mask_mat = compose(&self.device_transform(), &mt.map(|v| v as f64));
        // The clip geometry is the mask, or else the mask under its transform strip-clipped to the
        // content bounds (sorted per axis): one geometry, so an edge pixel both cross takes the inner
        // edge's coverage, not the product of the two (fuzz r20 25292).
        // A geometry mask pushed under the COPY blend is filled as a COPY fill is, by the trapezoid walk; the blend at the
        // pop does not matter (probe-cmk; r27 32114).
        let copy = self.state.blend == 1;
        let mask_cov = mask.map(|g| {
            if mask_only || g.any_nonfinite() {
                self.render_mask_in(g, mask_aa, &mask_mat, w, h, copy, true)
            } else if bounds.iter().any(|v| v.is_nan()) {
                vec![0; w as usize * h as usize] // a NaN bound leaves the layer no pixel rect (r16 21737)
            } else {
                // Each bound is held to ±FLT_MAX, then each axis sorts. Direct2D cuts the mask in layer space,
                // antialiased or aliased, flattening only a curve the cut crosses (`Geometry::clip_to_rect`), so
                // the strip clipper's tolerance is in DIPs whatever the device transform (r27 32360, 32069, 32923;
                // mask-cut VM probes at dpi 48 to 192, under a scale and a rotation).
                let [l, t, r, b] = bounds.map(|v| v.min(f32::MAX).max(-f32::MAX));
                let clip = g.clip_to_rect(&mt, [l.min(r), t.min(b), l.max(r), t.max(b)]);
                let mut cov = self.render_mask_in(&clip, mask_aa, &dm, w, h, copy, true);
                // Antialiased, the cut edge takes the content bounds' eighth-pixel coverage where the mask's raster rounds
                // it to the nearest 1/16 (VM: r46 46483's mask cut by bounds at y 36.0627 px covers row 36 7/8; our raster
                // put the edge on the first sample row, 8/8): the raster's coverage is rescaled from its own coverage of the
                // cut (the bounds rect rasterized alone) to the bounds', so where the mask's own edge crosses the same pixel
                // the two multiply, as the cut geometry's samples do (VM probes of 46483's layer alone: the corner of the
                // mask's left edge at 6/8 and the cut row at 7/8 covers 42/64, 167, not the inner 191).
                if mask_aa == 0 && !copy && dm[1] == 0.0 && dm[2] == 0.0 {
                    let (dx, dy) = ([l * dm[0] as f32 + dm[4] as f32, r * dm[0] as f32 + dm[4] as f32], [t * dm[3] as f32 + dm[5] as f32, b * dm[3] as f32 + dm[5] as f32]);
                    let pb = [dx[0].min(dx[1]), dy[0].min(dy[1]), dx[0].max(dx[1]), dy[0].max(dy[1])];
                    // The raster's own coverage of the cut, the bounds rect alone, which the mask's coverage multiplies there.
                    let rb = self.render_mask_in(&crate::geometry::Geometry::Rect([l.min(r), t.min(b), l.max(r), t.max(b)]), mask_aa, &dm, w, h, copy, true);
                    for (i, c) in cov.iter_mut().enumerate() {
                        if *c != 0 {
                            let (x, y) = ((i % w as usize) as i32, (i / w as usize) as i32);
                            let bc = crate::layer::layer_bounds_cova(pb, x, y);
                            let r8 = rb.get(i).copied().unwrap_or(255) as i32;
                            *c = if r8 > 0 && r8 != bc { ((*c as i32 * bc + r8 / 2) / r8).min(255) } else { (*c as i32).min(bc) } as u8;
                        }
                    }
                }
                cov
            }
        });
        let mask_bounds = mask.filter(|g| !g.any_nonfinite()).map(|g| g.get_bounds(&mask_mat.map(|v| v as f32)));
        // With an opacity brush, native folds the constant opacity into the brush's per-pixel alpha
        // in float (one round) rather than applying it as a second UNORM8 multiply — two integer
        // rounds inflate the product by a LSB (`15-layer-mask`). Without a brush it stays the
        // standalone opacity factor (`layers-03`). The geometric mask is always a separate multiply.
        // A gradient opacity brush is realized at the push, under the transform and DPI then, as a fill
        // realizes its brush at the draw (r24 29105: SetDpi(120) between creating the brush and the push).
        let realized = opacity_brush.and_then(|b| self.realize_brush_for_draw(b));
        let opacity_brush = realized.as_ref().or(opacity_brush);
        let brush_opacity = opacity;
        // A singular bitmap or image opacity brush paints nothing, and the pop then fills the layer in one of four ways
        // (VM probe-spop: every brush kind, NEAREST to ANISOTROPIC, zero and rank-one matrices, opacity 1 and 0.5):
        // - ANISOTROPIC samples the image's coarsest mip, a constant alpha, and fades as usual;
        // - at an opacity other than 1 the pop draws nothing: the layer keeps its content on the cleared layer;
        // - at opacity 1, CUBIC fades the content out and puts the backdrop back (as does HIGH_QUALITY_CUBIC,
        //   unprobed), a plain NEAREST or LINEAR bitmap brush draws nothing, and the rest put the content over the
        //   backdrop unfaded (r27 32330).
        // The pop fills the layer's pixel rect (or its content bounds within its mask's bounds) with the brush.
        let native = mask.is_none().then(|| self.native_layer_clip(bounds, &dm, w, h, bounds_mask.is_none(), mask_aa));
        let pop_region = match (&native, mask_bounds) {
            (Some(n), _) if !n.nan => n.rect.map(|v| v as f32),
            (Some(_), _) => [0.0; 4],
            (None, Some(m)) => [dev_bounds[0].max(m[0]), dev_bounds[1].max(m[1]), dev_bounds[2].min(m[2]), dev_bounds[3].min(m[3])],
            // A geometric mask a fill would void (a non-finite position) covers nothing: the pop fills no pixel, so its
            // opacity brush is never realized and cannot fail it (VM: r46 46389's ellipse mask at an infinite centre under a
            // 1e-6 image opacity brush, S_OK and the later draws drawn; without the mask the pop fails, too large).
            (None, None) if mask.is_some_and(|g| g.fill_nonfinite_void()) => [0.0; 4],
            (None, None) => dev_bounds,
        };
        // An effect image opacity brush is realized for the pop over the pop region, as for any draw: with a geometric
        // mask that region is the mask's bounds, and the creation-time realization samples a hair off (r27 32095).
        let realized = opacity_brush.filter(|b| b.image.is_some() || b.crop.is_some()).and_then(|b| {
            let r = pop_region;
            let d = [r[0].floor().max(0.0) as i32, r[1].floor().max(0.0) as i32, r[2].ceil().min(w as f32) as i32, r[3].ceil().min(h as f32) as i32];
            // A LINEAR, CUBIC or MULTI_SAMPLE_LINEAR crop keeps its cells' quad: the pop draws it over the target, the LINEAR
            // one's sample truncated ([`crate::brush::Brush::crop_pop_alpha`]), the MULTI_SAMPLE_LINEAR one's four taps each
            // through the quad's adjugate (VM DDI of r30 42836's MSL crop opacity brush at 192 dpi: its cells into the atlas,
            // then one 6-vertex quad over the target through the MSL adjugate vertex shader and the four-tap pixel shader;
            // r30 42466's CUBIC one: a quad over the layer rect through the cubic adjugate shader).
            let quad = b.crop.as_ref().is_some_and(|c| matches!(c.interp, 1 | 2 | 3));
            // A crop realized at the push books nothing in the open set: the layer's draws take the next slots, and the pop
            // realizes it again past them (VM DDI of r30 42466: the cells of the fills inside at x 65 and 117, the pop's at
            // 169; ours took 65 at the push and moved both fills along, 2 px to 1).
            // ponytail: an effect image opacity brush still books at the push; unprobed.
            let snap = b.crop.is_some().then(|| (self.atlas.set.borrow().clone(), self.atlas.precision, self.atlas.format));
            let r = self.image_brush_for_draw(b, d, false, false).map(|mut pb| { pb.brush.keep_cell_quad(quad); pb });
            if let Some((set, precision, format)) = snap {
                *self.atlas.set.borrow_mut() = set;
                (self.atlas.precision, self.atlas.format) = (precision, format);
            }
            r
        });
        let (mut brush_alpha, brush_alpha_f) = realized.as_ref().or(opacity_brush).map(|b| self.opacity_alpha(&b.brush, opacity, w, h, layer_options & 2 != 0, pop_region)).unzip();
        let mut brush_alpha_f = brush_alpha_f.flatten();
        // A brush whose pop samples only an image crop's padding paints nothing there too (r27 32862).
        let paints_nothing = |b: &PixelBrush| b.brush.singular() || self.brush_samples_padding_only(b, pop_region);
        let (mut void_pop, mut keep_pop) = (false, false);
        if let Some(crate::brush::Brush::Bitmap { interpolation, origin, bitmap, .. }) = opacity_brush.filter(|b| paints_nothing(b)).map(|b| &b.brush) {
            match interpolation {
                4 => {
                    let n = (bitmap.width * bitmap.height).max(1) as f32;
                    let mean = bitmap.premul_bgra.chunks_exact(4).map(|p| p[3] as f32).sum::<f32>() / n / 255.0;
                    let a = (mean * opacity).clamp(0.0, 1.0);
                    brush_alpha = Some(vec![(a * 255.0).round_ties_even() as u8; w as usize * h as usize]);
                    brush_alpha_f = brush_alpha_f.map(|v| vec![a; v.len()]);
                }
                _ if opacity != 1.0 && *interpolation < 5 => keep_pop = true,
                2 | 5 => void_pop = true,
                0 | 1 if *origin == crate::brush::BrushOrigin::PlainBitmap => keep_pop = true,
                _ => (brush_alpha, brush_alpha_f) = (None, None),
            }
        }
        let (opacity8, opacity) = if opacity_brush.is_some() {
            (255, 1.0)
        } else {
            ((opacity * 255.0).round_ties_even().clamp(0.0, 255.0) as i32, opacity)
        };
        let pop_brush = opacity_brush.and_then(|b| {
            let r = pop_region;
            // A pop that fills no pixel checks nothing (r27 32279: a failing brush under an infinite transform).
            self.draw_pixels(r)?;
            let xform = match &b.def { Some(crate::brush::BrushDef::Bitmap { xform, .. }) => Some(*xform), _ => None };
            Some(crate::layer::PopBrush { brush: b.clone(), region: r, b2d: self.brush_to_device(xform), unit: self.state.unit, world: self.get_transform(), dpi: self.get_dpi(), opacity: brush_opacity })
        });
        let params = crate::layer::LayerParams {
            native,
            bounds: dev_bounds,
            bounds_mask,
            init_quad: bounds_quad.filter(|_| clip || copy),
            bounds_nan: bounds.iter().any(|v| v.is_nan()),
            void_pop,
            keep_pop,
            init: layer_options & 1 != 0,
            pop_brush,
            opacity8,
            opacity,
            mask: mask_cov,
            mask_bounds,
            brush_alpha,
            brush_alpha_f,
            ignore_alpha: layer_options & 2 != 0,
            parent_ignore: false,
            aliased: mask_aa == 1,
            inverted: bounds[0] > bounds[2] || bounds[1] > bounds[3],
            blend: blend_of(self.state.blend),
            // The degenerate-corner pass (this branch only runs for a mask-less layer) is NOT gated on the
            // mask antialias mode: native passes a mask-less zero-width/height layer's device-floor corner
            // through the degenerate flatten regardless of that mode, carrying the 1px-clipped content there
            // (r27 32446: a zero-width layer with mask_antialias ALIASED whose corner still takes the content).
            corner: (mask.is_none() && bounds_quad.is_none() && bounds.iter().chain(dm.iter().map(|v| *v as f32).collect::<Vec<_>>().iter()).all(|v| v.is_finite()))
                .then(|| crate::layer::degenerate_clip_pixel(dev_bounds, false, w as i32, h as i32)).flatten(),
            corner_live: false,
        };
        let init = layer_options & 1 != 0;
        let in_ignore = self.stack.iter().rev().find_map(|f| match f {
            crate::layer::Frame::Layer { params, .. } => Some(params.ignore_alpha),
            _ => None,
        }) == Some(true);
        let saved = self.swap_working(init);
        // An INIT layer inside an IGNORE_ALPHA one starts from that surface read as opaque (r17 22261).
        if init && in_ignore {
            if let Some(t) = ({ self.flush_deferred(); self.target.as_mut() }).filter(|t| !crate::float::is_highp(t.desc.format)) {
                t.data.chunks_exact_mut(4).for_each(|p| p[3] = 255);
            }
        }
        // Under IGNORE_ALPHA the push's clear of the layer rect writes opaque black, so the content
        // draws over an opaque destination (a destination-alpha composite inside sees alpha 1).
        if layer_options & 3 == 2 {
            if let Some(t) = ({ self.flush_deferred(); self.target.as_mut() }).filter(|t| !crate::float::is_highp(t.desc.format)) {
                t.data.chunks_exact_mut(4).for_each(|p| p[3] = 255);
            }
        }
        let params = crate::layer::LayerParams { parent_ignore: in_ignore, ..params };
        self.stack.push(crate::layer::Frame::Layer { saved, params });
    }

    pub fn pop_layer(&mut self) {
        use crate::batch::Prim;
        let a = self.api(32, 0, None);
        // The layer's draws went to its own target; the pop draws it back from there.
        if self.recording.is_none() {
            self.warp_batch_end();
        }
        let top = match self.stack.last() {
            Some(crate::layer::Frame::Layer { params, .. }) if params.pop_brush.is_none() => Some(params.opacity != 1.0 || params.mask.is_some()),
            _ => None,
        };
        let depth = self.stack.len();
        self.atlas.generation = next_generation();
        self.pop_clip_or_layer(false);
        // Its clip, its draw-back (an opacity or a mask first fills once more), its end and the clip restored.
        let Some(twice) = top.filter(|_| self.stack.len() < depth) else { return };
        self.queue(&a, Prim::Mark);
        if twice {
            self.queue(&a, Prim::LayerFill(1));
        }
        for p in [Prim::LayerFill(2), Prim::Mark, Prim::Mark] {
            self.queue(&a, p);
        }
    }

    /// Direct2D's setup of a mask-less layer (see [`crate::layer::NativeClip`]). Bounds unbounded on
    /// both ends of one axis (at or past ±FLT_MAX) need no bounds geometry: the raw, untransformed bounds
    /// are the device rect. Otherwise the bounds become a rectangle geometry: its device bounds give the
    /// rect, and it stays the pop's clip geometry unless the transform keeps axes and the bounds land on
    /// whole pixels. The pop fills that geometry's inverse; when its device corners leave the safe box
    /// the fill first clips the figure to the box, and a NaN the clip leaves behind fails the fill.
    fn native_layer_clip(&self, bounds: [f32; 4], dm: &Mat, w: u32, h: u32, axis_aligned: bool, mask_aa: u32) -> crate::layer::NativeClip {
        let m32: [f32; 6] = dm.map(|v| v as f32);
        let [l, t, r, b] = bounds;
        let (nl, nr) = if l > r { (r, l) } else { (l, r) };
        let (nt, nb) = if t > b { (b, t) } else { (t, b) };
        // Unbounded is judged on the sorted rect: an inverted infinite axis [inf, -inf] spans the plane too
        // (r15 20968), not a NaN corner.
        let unbounded = nl <= -f32::MAX && nr >= f32::MAX || nt <= -f32::MAX && nb >= f32::MAX;
        let (dev, geom) = if unbounded {
            ([nl, nt, nr, nb], false)
        } else {
            let d = crate::layer::rect_fill_bounds(bounds, &m32);
            (d, !(crate::layer::axis_preserving(&m32) && crate::layer::pixel_aligned(d)))
        };
        let clip = self.draw_clip_px().map_or([0.0, 0.0, 2147483520.0, 2147483520.0], |c| c.map(|v| v as f32));
        let rect = crate::layer::layer_rect(dev, w as f32, h as f32, clip);
        let nan = rect.is_some_and(|r| r.iter().any(|v| v.is_nan()));
        let px = rect.filter(|_| !nan).map_or([0; 4], |r| {
            let c = |v: f32, n: u32| v.clamp(0.0, n as f32) as i32;
            [c(r[0], w), c(r[1], h), c(r[2], w), c(r[3], h)]
        });
        let off_box = |v: f32| v.is_nan() || v.abs() > 524287.75;
        let needs_clip = geom && crate::layer::rect_corners([nl, nt, nr, nb], &m32).iter().flatten().any(|&v| off_box(v));
        let (mut fail, mut exact) = (false, false);
        if needs_clip {
            // The figure the fill clips: the rect's corners through Direct2D's specialised point
            // transform, starting at the top-left and going clockwise.
            let quad: Vec<[f32; 2]> = [[nl, nt], [nr, nt], [nr, nb], [nl, nb]].iter().map(|c| transform_mesh_point(dm, c[0], c[1])).collect();
            let segs: Vec<crate::pixels::Seg> = quad[1..].iter().map(|&q| crate::pixels::Seg::Line(q)).collect();
            let clipped = crate::pixels::clip_figure(quad[0], &segs).map(|(s, g)| {
                std::iter::once(s).chain(g.iter().map(|g| match *g { crate::pixels::Seg::Line(q) | crate::pixels::Seg::Cubic(_, _, q) => q })).collect::<Vec<_>>()
            });
            fail = clipped.as_ref().is_some_and(|c| c.iter().flatten().any(|v| v.is_nan()));
            exact = axis_aligned
                && quad.iter().flatten().all(|v| v.is_finite())
                && clipped.as_ref().is_some_and(|c| c.iter().flatten().all(|v| v.is_finite()));
        }
        // An axis-aligned rect whose clip leaves infinite (not NaN) crossings rasterises as that clipped
        // figure, the crossings at the far corner: the fill path's own huge-shape clip.
        let far = (needs_clip && axis_aligned && !fail && !exact)
            .then(|| self.render_mask(&crate::geometry::Geometry::Rect(bounds), mask_aa, dm, w, h));
        crate::layer::NativeClip { rect: px, nan, fail, exact, hard: !geom, far }
    }

    /// Normalised device-space rect: map both DIP corners through the device transform and sort.
    fn device_rect(&self, rect: [f32; 4]) -> [f32; 4] {
        let m = self.device_transform();
        // A singular (det 0) device transform collapses the rect to a zero-area line/point, so a layer
        // or clip built from it covers no area — native clips to that degenerate region (≈ nothing),
        // but our axis-aligned AABB of the two endpoints would span a large box through the origin
        // (fuzz 1254/983: a COPY layer under a collinear transform cleared the whole box). Collapse to
        // empty. (ponytail: exact zero area; a thin line native may still rasterise is a sub-case.)
        if m[0] * m[3] - m[1] * m[2] == 0.0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let a = apply(&m, rect[0], rect[1]);
        let c = apply(&m, rect[2], rect[3]);
        [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])]
    }

    /// The axis-aligned device clip rect for `PushAxisAlignedClip`: the AABB of the transformed rect
    /// over all FOUR corners (native stays axis-aligned under a rotation/skew — a PushLayer instead
    /// clips to the quad). The two-corner diagonal AABB `device_rect` uses is too narrow under a
    /// rotation/skew (fuzz-clip-01/02). Singular transform → empty (as device_rect).
    fn device_clip_rect(&self, rect: [f32; 4]) -> [f32; 4] {
        let m = self.device_transform();
        if m[1] == 0.0 && m[2] == 0.0 {
            return self.device_rect(rect); // axis-aligned: byte-exact two-corner path
        }
        if m[0] * m[3] - m[1] * m[2] == 0.0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        self.device_corner_box(rect)
    }

    /// The box of the rect's four corners under the device transform: `device_clip_rect` past its axis-aligned and
    /// singular cases.
    fn device_corner_box(&self, rect: [f32; 4]) -> [f32; 4] {
        let m = self.device_transform();
        let cs = [apply(&m, rect[0], rect[1]), apply(&m, rect[2], rect[1]), apply(&m, rect[2], rect[3]), apply(&m, rect[0], rect[3])];
        // A corner the transform cannot place (an infinite rect turned, inf - inf) leaves the clip NaN, as the
        // axis-aligned path does: nothing draws inside it (r27 32327; sc129: under a rotation or skew, aliased or not).
        if cs.iter().flatten().any(|v| v.is_nan()) {
            return [f32::NAN; 4];
        }
        let (xs, ys) = (cs.map(|c| c[0]), cs.map(|c| c[1]));
        [
            xs.iter().copied().fold(f32::INFINITY, f32::min),
            ys.iter().copied().fold(f32::INFINITY, f32::min),
            xs.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            ys.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        ]
    }

    /// The device rect a BOUNDED_SOURCE_COPY slow path's image must reach to copy: the target within
    /// the pushed clips and layer bounds (an image outside them keeps the content: b11reach-* probes,
    /// r6 6816's bitmap left of its layer).
    pub(crate) fn reach_rect(&self) -> [f32; 4] {
        let (tw, th) = self.target.as_ref().map_or((0, 0), |b| (b.desc.width as i32, b.desc.height as i32));
        let c = self.draw_clip_px().unwrap_or([0, 0, tw, th]);
        [c[0].max(0), c[1].max(0), c[2].min(tw), c[3].min(th)].map(|v| v as f32)
    }

    /// Whether a command list is being played back.
    pub(crate) fn in_replay(&self) -> bool {
        self.replay_depth > 0
    }

    /// The pixel rect the pushed axis-aligned clips and layer content bounds leave (an aliased clip
    /// keeps the pixels whose centres it contains, an antialiased clip or a layer every pixel it
    /// touches); `None` with nothing pushed.
    pub(crate) fn draw_clip_px(&self) -> Option<[i32; 4]> {
        let out = |r: &[f32; 4]| [r[0].floor() as i32, r[1].floor() as i32, r[2].ceil() as i32, r[3].ceil() as i32];
        self.stack.iter().fold(None, |acc, f| {
            let px = match f {
                crate::layer::Frame::Clip { rect: r, aliased: true, .. } => r.map(|v| (v - 0.5).ceil() as i32),
                crate::layer::Frame::Clip { rect: r, .. } => out(r),
                crate::layer::Frame::Layer { params, .. } => match layer_clip_px(params) {
                    Some(px) => px,
                    None => return acc,
                },
            };
            Some(acc.map_or(px, |a: [i32; 4]| [a[0].max(px[0]), a[1].max(px[1]), a[2].min(px[2]), a[3].min(px[3])]))
        })
    }

    /// Swap the bound target for a working offscreen, returning the backdrop. `copy` ⇒ a backdrop
    /// copy (clip draws blend against it); else transparent (layer group isolation).
    fn swap_working(&mut self, copy: bool) -> PixelBuffer {
        let saved = ({ self.flush_deferred(); self.target.take() }).unwrap_or_else(|| bitmap_target(0, 0, self.dpi.0));
        let mut working = saved.clone();
        if !copy {
            working.data.fill(0);
        }
        self.flush_deferred();
        self.target = Some(working);
        saved
    }

    /// Rasterize `geom` as opaque white into a transparent scratch at `mask_aa`, under the device
    /// matrix `m` (`maskTransform × world × DPI`), returning the alpha channel as per-pixel mask
    /// coverage (the fill path's coverage is exactly what the mask needs).
    fn render_mask(&self, geom: &crate::geometry::Geometry, mask_aa: u32, m: &Mat, w: u32, h: u32) -> Vec<u8> {
        self.render_mask_in(geom, mask_aa, m, w, h, false, false)
    }

    /// [`Self::render_mask`]; `copy` draws an antialiased mask by the COPY blend's trapezoid walk
    /// ([`crate::pixels::copy_tess::fill_copy`]), as native does for a mask pushed under COPY.
    /// `pop`: `geom` is a layer's clip geometry, drawn through the pop's inverse fill.
    #[allow(clippy::too_many_arguments)]
    fn render_mask_in(&self, geom: &crate::geometry::Geometry, mask_aa: u32, m: &Mat, w: u32, h: u32, copy: bool, pop: bool) -> Vec<u8> {
        let dm: crate::geometry::Matrix =
            [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, m[4] as f32, m[5] as f32];
        // A mask geometry with ANY non-finite-position figure voids the WHOLE mask — native's figure
        // sink rejects the geometry (not just the bad figure), so the layer passes nothing (fuzz r16
        // 21603: g1's fig0 has a -inf cubic endpoint, fig1 is finite; native shows nothing where our
        // per-figure flatten dropped only fig0 and leaked fig1's 33 px). This is the whole-geometry void
        // `any_nonfinite`, stricter than the flatten path's per-figure `has_nonfinite` drop.
        if geom.any_nonfinite() {
            return vec![0u8; w as usize * h as usize];
        }
        // Layer masks go through the ordinary (28.4) fill path, not the WARP tessellator gate.
        let polys: Vec<Vec<[f32; 2]>> = geom.flatten_fill(&dm).into_iter().filter(|p| p.filled).map(|p| p.pts).collect();
        let fill = if geom.fill_mode() == crate::geometry::FillMode::Winding { FillMode::Winding } else { FillMode::Alternate };
        let mut scratch = bitmap_target(w, h, self.dpi.0);
        if copy && mask_aa == 0 {
            let slices: Vec<&[[f32; 2]]> = polys.iter().map(|f| f.as_slice()).collect();
            let mut out = vec![0u8; w as usize * h as usize];
            // A complex-scan pixel half covered rounds down, as the mask coverage path below does (r16 21639); a trapezoid
            // band's coverage rounds to nearest (r46 46346: 0.5000038 is 128).
            crate::pixels::copy_tess::fill_copy(&slices, fill == FillMode::Alternate, w as usize, h as usize, true, |x, y, cov, _| {
                out[y * w as usize + x] = match cov { crate::pixels::copy_tess::Cov::Area(32) => 127, _ => cov.c8() as u8 };
            });
            return out;
        }
        // The pop draws the backdrop through an aliased mask's inverse, a fill with the inverse modifier over the pop's
        // clip rect: the clip geometry's own device bounds within the target, rounded out (the layer takes them for its
        // device rect). For a WINDING mask that inverse is the scanner combine (clip rect EXCLUDE mask under the device
        // transform, at 0.25), its curves trimmed to their boundary runs, then WARP's aliased walk; the mask is what
        // that fill leaves. The rect sets the combine's workspace, so a pixel centre a few hundredths off the curve
        // follows it (VM probes g3c/mk2, cb1, cb2: a self-overlapping quadratic path's mask covers pixels its own
        // aliased fill does not, and the public combine with a rect at the mask's bounds leaves the same ones; r47
        // 47077). An ALTERNATE inverse is the mask with the rect appended, its own edges.
        if pop && mask_aa == 1 && geom.fill_mode() == crate::geometry::FillMode::Winding && !matches!(geom, crate::geometry::Geometry::Rect(_)) {
            let b = geom.get_bounds(&dm);
            let r = [b[0].max(0.0).floor(), b[1].max(0.0).floor(), b[2].min(w as f32).ceil(), b[3].min(h as f32).ceil()];
            if !(r[0] < r[2] && r[1] < r[3]) {
                return vec![0u8; w as usize * h as usize];
            }
            let rect = crate::geometry::Geometry::Rect(r);
            let inverse = crate::geometry::combine::combine_transformed(&rect, &crate::geometry::IDENTITY, geom, &dm, 3, 0.25);
            let polys: Vec<Vec<[f32; 2]>> = inverse.flatten_fill(&crate::geometry::IDENTITY).into_iter().filter(|p| p.filled).map(|p| p.pts).collect();
            Target::new(&mut scratch).fill_warp28(&polys, false, [255, 255, 255, 255], Blend::SourceOver);
            let (x0, y0, x1, y1) = (r[0] as usize, r[1] as usize, r[2] as usize, r[3] as usize);
            return scratch.data.chunks_exact(4).enumerate().map(|(i, p)| {
                let (x, y) = (i % w as usize, i / w as usize);
                if x0 <= x && x < x1 && y0 <= y && y < y1 { 255 - p[3] } else { 0 }
            }).collect();
        }
        // An aliased mask other than a rectangle is drawn by WARP's aliased edge walk, as an aliased fill is (probe-amd:
        // an ellipse and an arc path at dpi 48 to 192).
        if mask_aa == 1 && !matches!(geom, crate::geometry::Geometry::Rect(_)) {
            Target::new(&mut scratch).fill_warp28(&polys, fill == FillMode::Winding, [255, 255, 255, 255], Blend::SourceOver);
        } else {
            Target::new(&mut scratch).fill_path(&polys, fill, [255, 255, 255, 255], aa_of(mask_aa), Blend::SourceOver, true);
        }
        // The fill rasteriser quantises coverage round-to-even, but the mask/clip coverage path
        // rounds half **down**; the two differ only at the half sample (the 64ths
        // grid's 32/64 → 127.5), so remap that one value to match native (`layers-04`).
        scratch.data.chunks_exact(4).map(|p| if p[3] == 128 { 127 } else { p[3] }).collect()
    }

    /// The opacity-brush alpha at each device pixel centre, with the layer's constant `opacity`
    /// folded in in float (one round), matching native's opacity-mask term. The
    /// fold uses the brush's *sub-byte* alpha (`source_at_f`) so a gradient opacity brush folds the
    /// opacity into its unquantised value, as WARP does — the byte-rounded gradient would tip a LSB
    /// (`15-layer-mask`). A bitmap opacity brush has no sub-byte form and falls back to the byte path.
    /// An opacity brush's per-pixel alpha × the layer opacity: as bytes, and for an IGNORE_ALPHA layer unrounded too.
    /// `region` is the device rect the pop fills, over which a rotated HIGH_QUALITY_CUBIC brush realizes its intermediate.
    fn opacity_alpha(&self, brush: &Brush, opacity: f32, w: u32, h: u32, ignore: bool, region: [f32; 4]) -> (Vec<u8>, Option<Vec<f32>>) {
        self.opacity_alpha_at(brush, opacity, w, h, ignore, region, false)
    }

    /// [`Self::opacity_alpha`] as the pop draws it (`pop`): a HIGH_QUALITY_CUBIC brush's pass packs into the open set's frame
    /// atlas at its next slot, its placement into the pop's mask ([`crate::brush::HQ_POP`]).
    #[allow(clippy::too_many_arguments)]
    fn opacity_alpha_at(&self, brush: &Brush, opacity: f32, w: u32, h: u32, ignore: bool, region: [f32; 4], pop: bool) -> (Vec<u8>, Option<Vec<f32>>) {
        // A rotated or minifying HIGH_QUALITY_CUBIC one realizes into atlases of its own, its pass and its placement at
        // their origins whatever the frame packed before (VM DDI of r27 32486 and its probes: an opacity brush's pass and
        // placement at (0, 0) after a FillOpacityMask's took the atlases' first slots, before the push or inside the layer).
        // At the push it is realized on fresh atlases, booking nothing; the pop realizes it again in the open set (VM DDI of
        // r30 42940: the pop's pass at (32, 0) of the frame atlas, beside a fill's 32-wide placement; 11 px to 0).
        let rect = [region[0].max(0.0), region[1].max(0.0), region[2].min(w as f32), region[3].min(h as f32)];
        let hq = if pop {
            let was = crate::brush::HQ_POP.with(|c| c.replace(true));
            let hq = brush.prepare_rotated(rect);
            crate::brush::HQ_POP.with(|c| c.set(was));
            hq
        } else {
            let packed = self.atlas.set.replace(Default::default());
            let hq = brush.prepare_rotated(rect);
            self.atlas.set.replace(packed);
            hq
        };
        let mut brush = hq.unwrap_or_else(|| brush.clone());
        // A HIGH_QUALITY_CUBIC opacity brush is realized at full opacity into an intermediate of its precision, then its
        // own opacity scales the stored sample (r27 32584, 32649, 32717: Δ1 at their pushes).
        let stored = match &mut brush {
            Brush::Bitmap { interpolation: 5, opacity, intermediate_precision, .. } => Some((std::mem::replace(opacity, 1.0).clamp(0.0, 1.0), *intermediate_precision)),
            _ => None,
        };
        // A CUBIC opacity brush on an 8-bit target saturates its sample before its own opacity scales it (a float
        // target keeps the overshoot); clamping the scaled sample to [0, opacity] is the same (r27 32539's probes).
        let cubic_cap = match &brush {
            Brush::Bitmap { interpolation: 2, opacity, .. } if !self.target.as_ref().is_some_and(|t| crate::float::is_highp(t.desc.format)) => Some(opacity.clamp(0.0, 1.0)),
            _ => None,
        };
        let alpha = |x: f32, y: f32| {
            // An ANISOTROPIC brush hands the pop its sampler's stored byte, as it does a brush fill (VM: an ANISOTROPIC
            // bitmap opacity brush under INITIALIZE_FROM_BACKGROUND and/or IGNORE_ALPHA, 196-387 px off with the float
            // sample, exact with the byte; a LINEAR one is exact with the float; r27 32837).
            let a = if let Some(a) = brush.crop_pop_alpha(x, y) {
                a
            } else if matches!(brush, Brush::Bitmap { interpolation: 4, .. }) {
                brush.source_at(x, y, true)[3] / 255.0
            } else {
                brush.source_at_f(x, y)[3]
            };
            let a = cubic_cap.map_or(a, |o| a.clamp(0.0, o));
            stored.map_or(a, |(o, p)| crate::effects::quantize_to(p, [a.clamp(0.0, 1.0); 4])[3] * o)
        };
        let f = ignore.then(|| {
            let mut v = vec![0f32; w as usize * h as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    // A brush that paints nothing (a non-finite matrix samples NaN) fades to nothing, as the
                    // byte path's NaN → 0 (r27 32054).
                    v[y * w as usize + x] = (alpha(x as f32 + 0.5, y as f32 + 0.5) * opacity).max(0.0).min(1.0);
                }
            }
            v
        });
        let mut v = vec![0u8; w as usize * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let a = alpha(x as f32 + 0.5, y as f32 + 0.5) * 255.0 * opacity;
                v[y * w as usize + x] = a.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
        (v, f)
    }

    fn pop_clip_or_layer(&mut self, want_clip: bool) {
        if !self.in_draw {
            self.process_new_error(WRONG_STATE);
            return;
        }
        // Recording: a `pop_layer` records a `PopLayer` command (its `push_layer` recorded `PushLayer`);
        // clips are not recorded into lists (no 2A scene nests a clip in a command list).
        // Recording: the pop must match a clip/layer pushed into this list, else it fails as on the live
        // stack (clclip probes: a pop with nothing open is PUSH_POP_UNBALANCED, the wrong kind
        // POP_DID_NOT_MATCH_PUSH, both at the pop).
        if let Some(rc) = self.recording.clone() {
            let top = rc.borrow().frames.last().copied();
            match top {
                None => self.process_new_error(PUSH_POP_UNBALANCED),
                Some(clip) if clip != want_clip => self.process_new_error(POP_DID_NOT_MATCH_PUSH),
                Some(_) => {
                    let mut l = rc.borrow_mut();
                    l.frames.pop();
                    l.cmds.push(if want_clip { RecCmd::PopClip } else { RecCmd::PopLayer });
                }
            }
            return;
        }
        match self.stack.last() {
            None => {
                self.process_new_error(PUSH_POP_UNBALANCED);
                return;
            }
            Some(crate::layer::Frame::Clip { .. }) if !want_clip => {
                self.process_new_error(POP_DID_NOT_MATCH_PUSH);
                return;
            }
            Some(crate::layer::Frame::Layer { .. }) if want_clip => {
                self.process_new_error(POP_DID_NOT_MATCH_PUSH);
                return;
            }
            _ => {}
        }
        // The pop fills the layer with its opacity brush under the transform then, so a brush that fill can't draw fails
        // the pop (r27 32705: a rank-one brush pushed under the identity, popped under a zero matrix).
        if let Some(crate::layer::Frame::Layer { params: crate::layer::LayerParams { pop_brush: Some(crate::layer::PopBrush { brush: b, region: r, .. }), .. }, .. }) = self.stack.last() {
            let (b, r) = (self.brush_under_current(b), *r);
            // An effect image brush is realized for the pop as for any draw, so its Border can fail it too (r27 32792: a
            // WRAP brush of an effect at scale 1e-6 fails the pop, not the push).
            let border = |c: &Self| {
                let (Some(def), Some(d)) = (b.image.as_ref(), c.draw_pixels(r)) else { return false };
                Self::forward_inverse(def.tile, c.image_affine(def.made.0, def.made.1, c.dpi)).is_some_and(|inv| c.image_brush_border_too_large(def.extend, def.tile, &inv, d))
            };
            if let Some(hr) = self.brush_error(&b).or_else(|| (self.brush_need_too_large(&b, r) || border(self)).then_some(INTERMEDIATE_TOO_LARGE)) {
                self.process_new_error(hr);
            }
        }
        // A crop opacity brush realizes again at the pop, in the set the layer's draws left open, its cells past theirs, under
        // the push's transform (VM DDI of r30 42466: the pop's CUBIC cells at atlas x 169 after the fills' at 65 and 117, its
        // quad's texcoords from there, a Q8 address a step off from 65's; 1 px to 0).
        let crop_pop = match self.stack.last() {
            Some(crate::layer::Frame::Layer { params, .. }) if params.brush_alpha.is_some() && !params.keep_pop && !params.void_pop => params
                .pop_brush
                .clone()
                .filter(|p| p.brush.crop.is_some() && p.unit == self.state.unit && p.world == self.get_transform() && p.dpi == self.get_dpi())
                .filter(|p| !p.brush.brush.singular() && !self.brush_samples_padding_only(&p.brush, p.region))
                .map(|p| (p, params.ignore_alpha)),
            _ => None,
        };
        if let (Some((p, ignore)), Some((w, h))) = (crop_pop, self.target.as_ref().map(|t| (t.desc.width, t.desc.height))) {
            let r = p.region;
            let d = [r[0].floor().max(0.0) as i32, r[1].floor().max(0.0) as i32, r[2].ceil().min(w as f32) as i32, r[3].ceil().min(h as f32) as i32];
            let quad = p.brush.crop.as_ref().is_some_and(|c| matches!(c.interp, 1 | 2 | 3));
            if let Some(mut pb) = self.image_brush_for_draw(&p.brush, d, false, false) {
                pb.brush.keep_cell_quad(quad);
                let (a, af) = self.opacity_alpha(&pb.brush, p.opacity, w, h, ignore, r);
                if let Some(crate::layer::Frame::Layer { params, .. }) = self.stack.last_mut() {
                    (params.brush_alpha, params.brush_alpha_f) = (Some(a), af);
                }
            }
        }
        // A HIGH_QUALITY_CUBIC bitmap opacity brush realizes at the pop, in the set the layer's draws left open
        // ([`Self::opacity_alpha_at`]).
        let hq_pop = match self.stack.last() {
            Some(crate::layer::Frame::Layer { params, .. }) if params.brush_alpha.is_some() && !params.keep_pop && !params.void_pop => {
                params.pop_brush.clone().filter(|p| p.unit == self.state.unit && matches!(p.brush.brush, Brush::Bitmap { interpolation: 5, cell: None, .. }))
                    .map(|p| (p, params.ignore_alpha))
            }
            _ => None,
        };
        if let (Some((p, ignore)), Some((w, h))) = (hq_pop, self.target.as_ref().map(|t| (t.desc.width, t.desc.height))) {
            let (a, af) = self.opacity_alpha_at(&p.brush.brush, p.opacity, w, h, ignore, p.region, true);
            if let Some(crate::layer::Frame::Layer { params, .. }) = self.stack.last_mut() {
                (params.brush_alpha, params.brush_alpha_f) = (Some(a), af);
            }
        }
        // The opacity brush keeps its placement from the push, but a bitmap's own DPI scales it by the unit mode at the
        // pop (r27 32580: pushed in DIPs, popped in pixels; r27 32291: pushed in pixels, popped in DIPs).
        let redo = match self.stack.last() {
            Some(crate::layer::Frame::Layer { params, .. }) if params.brush_alpha.is_some() && !params.keep_pop && !params.void_pop => {
                params.pop_brush.clone().filter(|p| p.unit != self.state.unit).map(|p| (p, params.ignore_alpha))
            }
            _ => None,
        };
        if let (Some((p, ignore)), Some((w, h))) = (redo, self.target.as_ref().map(|t| (t.desc.width, t.desc.height))) {
            if let Some(crate::brush::BrushDef::Bitmap { dpi, .. }) = &p.brush.def {
                if *dpi != (96.0, 96.0) && !p.brush.brush.singular() {
                    let (sx, sy) = if self.state.unit == 1 { (1.0, 1.0) } else { (96.0 / dpi.0, 96.0 / dpi.1) };
                    let mut b = p.brush.clone();
                    b.brush.set_placement([p.b2d[0] * sx, p.b2d[1] * sx, p.b2d[2] * sy, p.b2d[3] * sy, p.b2d[4], p.b2d[5]]);
                    let (a, af) = self.opacity_alpha(&b.brush, p.opacity, w, h, ignore, p.region);
                    if let Some(crate::layer::Frame::Layer { params, .. }) = self.stack.last_mut() {
                        (params.brush_alpha, params.brush_alpha_f) = (Some(a), af);
                    }
                }
            }
        }
        let working = ({ self.flush_deferred(); self.target.take() }).unwrap_or_else(|| bitmap_target(0, 0, self.dpi.0));
        // A float (HDR) backdrop composites the working offscreen back in f32 with no 8-bit
        // quantisation (`crate::float`); the BGRA8/UNORM path keeps the integer composite.
        let saved = match self.stack.pop().unwrap() {
            crate::layer::Frame::Clip { mut saved, rect, aliased, min_rule, corner } => {
                if crate::float::is_highp(saved.desc.format) {
                    crate::float::clip_back_f(&mut saved, &working, rect, aliased, corner);
                } else {
                    let ignore = self.stack.iter().rev().find_map(|f| match f {
                        crate::layer::Frame::Layer { params, .. } => Some(params.ignore_alpha),
                        _ => None,
                    });
                    crate::layer::clip_back(&mut saved, &working, rect, aliased, &min_rule, ignore == Some(true), corner);
                }
                saved
            }
            crate::layer::Frame::Layer { mut saved, params } => {
                if params.void_pop {
                    // nothing composites: the backdrop as it was at the push, erased under a geometric mask
                    crate::layer::void_pop_erase(&mut saved, &working, &params);
                } else if crate::float::is_highp(saved.desc.format) {
                    crate::float::layer_back_f(&mut saved, &working, &params);
                } else {
                    crate::layer::layer_back(&mut saved, &working, &params, self.tile);
                }
                if let (Some((x, y)), true) = (params.corner, params.corner_live) {
                    crate::layer::copy_pixel(&mut saved, &working, x, y);
                }
                saved
            }
        };
        self.flush_deferred();
        self.target = Some(saved);
    }

    /// `DrawImage` of a flood (constant-colour) image under a composite mode: fill
    /// the bound target with `composite(src, dst, mode)`. The flood is infinite, so the surrounding
    /// axis-aligned clip bounds it. `src` is premultiplied BGRA (0..=255).
    /// `rect`: the DrawImage image rectangle, which makes the flood a finite image: the placed rectangle filled
    /// with its colour ([`draw_image_cropped`](Self::draw_image_cropped)).
    // ponytail: a recorded flood keeps no rectangle (replayed uncropped); record it when a list scene needs one.
    pub fn draw_flood(&mut self, src: [i32; 4], offset: [f32; 2], rect: Option<[f32; 4]>, interp: u32, composite: u32) {
        let _a = self.api(64, 0, None);
        if !self.ready_to_draw() || !self.draw_image_args_ok(interp, composite) {
            return;
        }
        match rect {
            Some(r) if self.recording.is_none() => self.draw_image_cropped(offset, r, composite, interp, |dc, o| dc.flood(src, o, true, interp, 0)),
            // A list keeps the image rectangle and replays the flood cropped to it (r27 32363: a 0.03-DIP-wide crop draws nothing).
            Some(r) => {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::Flood { state, dpi, src, interp, composite, crop: Some((offset, r)) });
            }
            None => self.flood(src, offset, false, interp, composite),
        }
    }

    /// [`draw_flood`](Self::draw_flood) of the whole flood; `finite` when an image rectangle bounds it.
    fn flood(&mut self, src: [i32; 4], offset: [f32; 2], finite: bool, interp: u32, composite: u32) {
        // A DrawImage of the (infinite) Flood effect at an unplaceable offset is realized empty and that
        // empty image is composited — the keep-modes keep the backdrop, the IN/OUT/COPY set clear (fuzz
        // r15 20770 offset.y=inf SOURCE_ATOP, 20898/20325 offset.x=-inf DEST_OVER). "Unplaceable" is not
        // only ±inf/NaN: a huge finite offset collapses the visible region in image space
        // ([`offset_collapses`](Self::offset_collapses); fuzz r16 21027, r20 25696). Our draw_flood otherwise
        // ignores the offset and composites the flood everywhere. (A recorded-in-a-list flood replays at
        // offset 0, so it is placeable.)
        if self.recording.is_none() {
            // Direct2D's fast path tests the Flood's placement as for any image: a NaN that passes it draws
            // nothing, or clears under the copy modes (r23 28546, offset (1e9, NaN) at 144 dpi).
            if self.nan_fast_placement(offset, interp, false) {
                if matches!(composite, 10 | 11) {
                    self.composite_empty(10);
                }
                return;
            }
            let w = self.state.transform;
            let s = if self.state.unit == 0 { [self.dpi.0 / 96.0, self.dpi.1 / 96.0] } else { [1.0; 2] };
            let p = [(offset[0] + w[4]) * s[0], (offset[1] + w[5]) * s[1]];
            // The transform is unplaceable when native's inverse of it fails. Native inverts with the
            // shared matrix routine, which fails when det is 0 OR the reciprocal 1/det is non-finite as
            // an f32 — a near-singular det whose reciprocal overflows f32 is as degenerate as an exactly
            // singular one, by that same test. So a 1e-40 det (whose f32 1/det overflows to ±inf) is
            // unplaceable just like the det-0 seeds, with no guessed tolerance. The reciprocal follows
            // native's op order (f64 divide, cast to f32). A non-finite det — a 3.4e38 entry whose
            // product overflows to ±inf (fuzz 21571) — stays unplaceable too; the effect realizes into a
            // zero-area / overflowed intermediate and composites empty (also fuzz r16 21434, singular
            // 2×2), matching the degenerate-transform "draws nothing" rule.
            let det = w[0] * w[3] - w[1] * w[2];
            let inv_fails = det == 0.0 || !((1.0_f64 / det as f64) as f32).is_finite();
            if self.offset_collapses(p) || w[..4].iter().any(|v| !v.is_finite()) || !det.is_finite() || inv_fails {
                // BOUNDED_SOURCE_COPY of the (empty) unplaceable flood normally leaves the backdrop
                // (bounded by the empty image), but under a degenerate (non-invertible) transform with
                // ANISOTROPIC resampling it does not: anisotropic takes its output rectangle from the
                // device Jacobian, which the collapse spans across the whole reach, so it copies the
                // empty source across the reach exactly like SOURCE_COPY. (VM matrix under a singular
                // transform: comp 11 wipes iff interp==ANISOTROPIC; SOURCE_COPY wipes for every interp;
                // fuzz 26380/26101.) Any singular form triggers it (a rank-1 [1,0,2,0] with a non-zero
                // linear part wipes too, not only the all-zero collapse). reach_rect is clip-bounded —
                // 26101 wipes only its pushed clip, 26380 the whole target. (An even tinier *visible*
                // scale — e.g. 1e-18, det 1e-36, whose 1/det is still finite — also wipes natively, but
                // that tail is past a native crash zone: det 1e-6 crashes the reference, so there is no
                // clean oracle boundary there, and no corpus scene reaches it.)
                if composite == 11 && interp == 4 && inv_fails {
                    let r = self.reach_rect().map(|v| v as i32);
                    if let Some(t) = self.target.as_ref() {
                        let mut inter = t.clone();
                        inter.data.fill(0);
                        self.composite_over_target(&inter, 10, Some(r));
                    }
                } else {
                    self.composite_empty(composite);
                }
                return;
            }
            // Under a scale or rotation the infinite Flood goes through the transform stage's intermediate.
            // A flood with an image rectangle is finite (draw_image_cropped), so only a bare one is checked as infinite (r24 29914).
            if !finite && self.transformed_image_done([i32::MIN, i32::MIN, i32::MAX, i32::MAX], offset, interp, composite) {
                return;
            }
        }
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::Flood { state, dpi, src, interp, composite, crop: None });
            return;
        }
        // Translated only, the flood lands on the device rect Direct2D's f32 placement gives it (all of a target at an
        // ordinary offset). Past it, an atlas blit composites transparent; a direct draw leaves the target alone, except
        // the two copy modes, which clear it (sc90).
        // Off unit DPI scale the direct rule holds at a device offset whole on both axes (sc89), and a fractional one
        // takes the image-brush atlas rule (flood_brush_span).
        // A fractional HIGH_QUALITY_CUBIC one pre-scaled on an axis ([`crate::brush::flood_hq`]) places its intermediate with
        // the residual cubic; unscaled, it is the flood colour everywhere.
        let w = self.state.transform;
        let s = if self.state.unit == 0 { [self.dpi.0 / 96.0, self.dpi.1 / 96.0] } else { [1.0; 2] };
        let p = [(offset[0] + w[4]) * s[0], (offset[1] + w[5]) * s[1]];
        let whole = fast_whole(p[0]) && fast_whole(p[1]);
        let hq = if interp == 5 && w[..4] == [1.0, 0.0, 0.0, 1.0] && s != [1.0; 2] && !whole {
            self.flood_matrix(offset, composite).and_then(|m| crate::brush::flood_hq(src.map(|v| v as f32 / 255.0), m, self.reach_rect()))
        } else {
            None
        };
        let mut msl_end = None;
        let span = if w[..4] != [1.0, 0.0, 0.0, 1.0] {
            None
        } else if s == [1.0; 2] || whole {
            self.flood_span(p, interp)
        } else {
            self.flood_brush_span(offset, interp, composite).map(|(r, ends)| {
                msl_end = (interp == 3).then_some(ends);
                (r, true)
            })
        };
        let clear_outside = span.is_some_and(|(_, atlas)| atlas) || matches!(composite, 10 | 11);
        let span = span.map(|(r, _)| r);
        let Some(buf) = ({ self.flush_deferred(); &mut self.target }) else { return };
        let stride = buf.stride;
        let (w, h) = (buf.desc.width as usize, buf.desc.height as usize);
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                let dst = [buf.data[i], buf.data[i + 1], buf.data[i + 2], buf.data[i + 3]];
                let inside = span.is_none_or(|r| (x as i32) >= r[0] && (y as i32) >= r[1] && (x as i32) < r[2] && (y as i32) < r[3]);
                if !inside && !clear_outside {
                    continue;
                }
                let mut src = if inside { src } else { [0; 4] };
                if let Some(f) = &hq {
                    src = f(x as f32 + 0.5, y as f32 + 0.5).map(|v| (v * 255.0).round() as i32);
                }
                if let Some(e) = msl_end.filter(|_| inside) {
                    let cov = msl_edge_cover(x as f32, e[0]) * msl_edge_cover(y as f32, e[1]);
                    src = src.map(|v| (v as f32 * cov).round() as i32);
                }
                if let Some(out) = crate::layer::composite(src, dst, composite) {
                    buf.data[i..i + 4].copy_from_slice(&out);
                }
            }
        }
    }

    /// `FillOpacityMask(bitmap, brush, content, dest?, src?)`. Native
    /// Native's `FillOpacityMask` validates in this order: not in a draw → `WRONG_STATE`;
    /// **current antialias mode must be ALIASED** else `WRONG_STATE`; `content > 2` → `E_INVALIDARG`;
    /// brush from another factory → `WRONG_FACTORY`. Then it fills `dest` (DIPs, default = the
    /// bitmap's size) with the solid `brush` modulated by the mask alpha over the `src` texel sub-rect
    /// (default = the whole bitmap), aliased, under the current primitive blend. `content` only
    /// selects text-gamma for non-A8 masks (no pixel effect for a graphics mask), so it is validated
    /// but not otherwise used here.
    pub fn fill_opacity_mask(
        &mut self,
        bitmap: &Bitmap,
        brush: &SolidColorBrush,
        content: u32,
        dest: Option<[f32; 4]>,
        source: Option<[f32; 4]>,
    ) {
        let _a = self.api(80 + 24, 0, None);
        if !self.ready_to_draw() {
            return;
        }
        if self.state.aa != 1 {
            self.process_new_error(WRONG_STATE);
            return;
        }
        if content > 2 {
            self.process_new_error(E_INVALIDARG);
            return;
        }
        if !self.check_domain(brush.domain) {
            return;
        }
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::OpacityMask { state, dpi, bitmap: Rc::new(bitmap.clone()), color: brush.color, opacity: brush.opacity, content, dest: dest.map(mask_rect_order), source: source.map(mask_rect_order) });
            return;
        }
        let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
        // `device_rect` normalises + maps `dest` (DIPs→device); `src` is texels, normalised in place.
        let [sl, st, sr, sb] = source.unwrap_or([0.0, 0.0, bw, bh]);
        let src = [sl.min(sr), st.min(sb), sl.max(sr), st.max(sb)];
        // No destination rectangle: the source rectangle's size within the mask, placed at the origin (r27 32591:
        // a 1×6 source of a 3×10 mask paints 1×6 pixels).
        let dip = dest.unwrap_or([0.0, 0.0, src[2].min(bw) - src[0].max(0.0), src[3].min(bh) - src[1].max(0.0)]);
        let premul = brush.premul_f();
        let blend = blend_of(self.state.blend);
        let m = self.device_transform();
        // Native's `FillOpacityMask` voids only a dest that is itself NON-FINITE — a dest
        // rect with an ±inf/NaN edge (fuzz r13 18466 dest top/bottom ±inf, 18028 left -inf). A FINITE
        // dest that merely overflows the 28.4 device grid under the dpi/transform scale (a 3.4e38 edge
        // → ±inf device) still DRAWS: native clamps it to the target and fills the mask's texel-0 colour
        // (r14 19612 dest left 3.4e38 paints x 0..25). So guard on the raw DIP dest, not the transformed
        // corners.
        if !dip.iter().all(|v| v.is_finite()) {
            return;
        }
        if self.fom_huge_dest(bitmap, source, dip, &m, [premul[2], premul[1], premul[0], premul[3]], None) {
            return;
        }
        // A rotation/skew maps the dest to a quad; `device_rect`'s diagonal AABB would paint far
        // outside it (fuzz 14312), so route non-axis-aligned transforms through the quad fill.
        let axis_aligned = (m[1] == 0.0 && m[2] == 0.0) || (m[0] == 0.0 && m[3] == 0.0);
        let dest = self.device_rect(dip);
        let uv = self.fom_uv(bitmap, source, dip);
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            if axis_aligned {
                let Some(uv) = uv else { return };
                crate::layer::opacity_mask_fill(buf, bitmap, premul, dest, uv, blend);
            } else {
                let dip = [dip[0].min(dip[2]), dip[1].min(dip[3]), dip[0].max(dip[2]), dip[1].max(dip[3])];
                let bgra = [premul[2], premul[1], premul[0], premul[3]];
                crate::layer::opacity_mask_fill_xform(buf, bitmap, dip, m, src, uv, blend, |_, _| bgra);
            }
        }
    }

    /// A FillOpacityMask whose dest has a device corner the 28.4 edge conversion cannot hold (|v| ≥ 2³¹,
    /// ±∞ or NaN) leaves the rect path: Direct2D fills the dest as a general shape through the safe-box
    /// strip clip (the overflow edge crosses to the far corner and draws a slope-1 wedge, r20 25198), and
    /// the collapsed source samples the mask's NEAREST source-origin texel times the brush's coarsest
    /// sample `s` (BGRA premultiplied) — a constant. A merely large finite dest (1e9) stays per-pixel.
    /// Returns whether it handled the fill (fuzz r21 26216; r15 20464 for a solid brush).
    /// The FOM mask plane ([`crate::layer::fom_uv_plane`]): `source` is in the mask's DIPs (default
    /// its whole DIP size), `dip` the DIP dest, under the current device transform.
    fn fom_uv(&self, bitmap: &Bitmap, source: Option<[f32; 4]>, dip: [f32; 4]) -> Option<[f32; 6]> {
        let size = [bitmap.width as f32 * 96.0 / bitmap.dpi.0, bitmap.height as f32 * 96.0 / bitmap.dpi.1];
        let world = self.device_transform().map(|v| v as f32);
        crate::layer::fom_uv_plane(source.unwrap_or([0.0, 0.0, size[0], size[1]]), dip, world, size)
    }

    fn fom_huge_dest(&mut self, bitmap: &Bitmap, source: Option<[f32; 4]>, dip: [f32; 4], m: &Mat, s: [f32; 4], brush: Option<&Brush>) -> bool {
        let corners = [apply(m, dip[0], dip[1]), apply(m, dip[2], dip[1]), apply(m, dip[2], dip[3]), apply(m, dip[0], dip[3])];
        if !corners.iter().any(|q| !q[0].is_finite() || !q[1].is_finite() || q[0].abs() >= 2147483648.0 || q[1].abs() >= 2147483648.0) {
            return false;
        }
        // A quad whose corners stay finite is clipped to the target and samples the mask where each pixel maps
        // ([`crate::layer::opacity_mask_fill_huge`]); one the transform overflows keeps the mask's first texel below.
        let finite = corners.iter().flatten().all(|v| v.is_finite());
        let uv = finite.then(|| self.fom_uv(bitmap, source, dip)).flatten().filter(|p| p.iter().all(|v| v.is_finite()));
        let dm: crate::geometry::Matrix = [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, m[4] as f32, m[5] as f32];
        let blend = blend_of(self.state.blend);
        if let Some(uv) = uv
            && let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }).filter(|t| !crate::float::is_highp(t.desc.format))
        {
            let figures: Vec<Vec<[f32; 2]>> = crate::geometry::Geometry::Rect(dip).flatten_fill(&dm).into_iter().filter(|p| p.filled).map(|p| p.pts).collect();
            let grad = brush.filter(|b| matches!(b, Brush::Radial { .. } | Brush::Linear { .. }));
            crate::layer::opacity_mask_fill_huge(buf, bitmap, &figures, uv, blend, |x, y| grad.map_or(s, |b| b.source_for_mask(x, y)));
            return true;
        }
        let [sl, st, sr, sb] = source.unwrap_or([0.0, 0.0, bitmap.width as f32, bitmap.height as f32]);
        let src = [sl.min(sr), st.min(sb), sl.max(sr), st.max(sb)];
        let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
        let m_a = crate::sampling::norm_v128(tex.bilinear_v128([crate::sampling::Extend::Clamp; 2], 3, (src[0].floor() as i32, 0), (src[1].floor() as i32, 0)));
        let strip: [f32; 4] = core::array::from_fn(|c| (m_a * s[c]).clamp(0.0, 1.0));
        let src_u8 = strip.map(|c| (c * 255.0).round_ties_even() as u8);
        let figures: Vec<Vec<[f32; 2]>> = crate::geometry::Geometry::Rect(dip).flatten_fill(&dm).into_iter().filter(|p| p.filled).map(|p| p.pts).collect();
        // A gradient brush computes its coordinate per pixel from the device position, so it is sampled
        // per pixel across the wedge like any gradient fill (fuzz r19 24317 radial, recap 1264 and r17
        // 22924 linear: the coarsest level only matched where the ramp clamps to an end stop); the mask
        // texel stays the constant.
        if self.state.blend == 0 {
            if let (Some(b @ (Brush::Radial { .. } | Brush::Linear { .. })), Some(buf)) = (brush, ({ self.flush_deferred(); self.target.as_mut() }).filter(|t| !crate::float::is_highp(t.desc.format))) {
                let Some(figs) = crate::pixels::clip_huge(&figures) else { return true };
                let edges = crate::pixels::figure_edges(&figs);
                let px = |x: usize, y: usize| {
                    let s = b.source_for_mask(x as f32 + 0.5, y as f32 + 0.5);
                    s.map(|c| ((m_a * c).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
                };
                Target::new(buf).fill_edges_px(&edges, FillMode::Winding, aa_of(self.state.aa), Blend::SourceOver, px);
                return true;
            }
        }
        self.raster(RasterCmd::FillPolys { figures, winding: true, src: src_u8, src_f: strip, aa: self.state.aa, blend: self.state.blend, geometry: true, warp28: false });
        true
    }

    /// `FillOpacityMask` with a gradient/bitmap/image brush (the common bitmap/gradient-brush form:
    /// the mask selects where the brush shows). Same aliased requirement, content range and rects as
    /// the solid [`fill_opacity_mask`]; the per-pixel brush source replaces the flat premul colour.
    pub fn fill_opacity_mask_brush(
        &mut self,
        bitmap: &Bitmap,
        brush: &PixelBrush,
        content: u32,
        dest: Option<[f32; 4]>,
        source: Option<[f32; 4]>,
    ) {
        let _a = self.api(80 + brush.batch, 0, None);
        if !self.ready_to_draw() {
            return;
        }
        if self.state.aa != 1 {
            self.process_new_error(WRONG_STATE);
            return;
        }
        if content > 2 {
            self.process_new_error(E_INVALIDARG);
            return;
        }
        let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
        let [sl, st, sr, sb] = source.unwrap_or([0.0, 0.0, bw, bh]);
        let src = [sl.min(sr), st.min(sb), sl.max(sr), st.max(sb)];
        // No destination rectangle: the source rectangle's size within the mask, placed at the origin (r27 32591:
        // a 1×6 source of a 3×10 mask paints 1×6 pixels).
        let dip = dest.unwrap_or([0.0, 0.0, src[2].min(bw) - src[0].max(0.0), src[3].min(bh) - src[1].max(0.0)]);
        // An image brush's mask whose device box rounds to nothing on the 1/256 grid covers no sample: the draw is culled
        // once the brush is validated, before it realizes, so its need fails nothing, as a FillRectangle's (r46 46314: an HQ
        // brush minified 1e-6 under a 1e-6 world, its mask's dest a few millionths of a pixel, S_OK where its need would be
        // too large).
        let snap = |v: f32| (v * 256.0).round();
        let b = self.device_corner_box(dip);
        if self.recording.is_none() && (brush.image.is_some() || brush.crop.is_some()) && (snap(b[2]) <= snap(b[0]) || snap(b[3]) <= snap(b[1])) {
            let _ = self.fill_brush_valid(brush);
            return;
        }
        if !self.check_fill_brush(brush, Some(b)) {
            return;
        }
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::OpacityMaskBrush { state, dpi, bitmap: Rc::new(bitmap.clone()), brush: brush.clone(), content, dest: dest.map(mask_rect_order), source: source.map(mask_rect_order) });
            return;
        }
        // A gradient realizes under the device transform of the draw, as for a fill (r19 24363: a radial
        // brush made under DIPs, filled under unit mode PIXELS).
        let grad_rr = self.realize_brush_for_draw(brush);
        let brush = grad_rr.as_ref().unwrap_or(brush);
        let blend = blend_of(self.state.blend);
        let m = self.device_transform();
        // See `fill_opacity_mask`: only a NON-FINITE dest (±inf/NaN edge) voids; a finite dest that
        // overflows the device grid still draws. Guard the raw DIP dest.
        if !dip.iter().all(|v| v.is_finite()) {
            return;
        }
        let axis_aligned = (m[1] == 0.0 && m[2] == 0.0) || (m[0] == 0.0 && m[3] == 0.0);
        let dest = self.device_rect(dip);
        let staged = brush;
        // A HIGH_QUALITY_CUBIC or ANISOTROPIC image brush is redirected: Direct2D renders the brush's graph over the draw's pixel
        // rect into an intermediate at full opacity, as a rectangle fill draws it, and the mask kernel reads that texel (VM probes
        // g3c/fo3: the FOM is the same brush's rect fill times the mask, every pixel; through our own cubic placement 14-18 px a
        // unit or two off; r47 47542; r46 46461's ANISOTROPIC brush).
        // So is a plain ANISOTROPIC bitmap brush, which Direct2D always redirects (VM: r47 47305's WRAP x WRAP brush at opacity
        // 0.35 under ADD, sampled directly a unit high at 48 px; through the full-opacity intermediate exact, at opacity 1 too).
        // Rotated or skewed, an ANISOTROPIC brush still renders over the draw's pixel bounds into that intermediate, its texel
        // stored as a byte before the mask kernel reads it (VM DDI and atlas readback of r46 46798's rotated crop at 192 dpi:
        // the anisotropic pass over the dest's 15x32 bounds, the FOM's every pixel that texel; read unstored, 291 px a unit high).
        // ponytail: an off-axis HIGH_QUALITY_CUBIC one is unprobed and keeps its own placement.
        let aniso = matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 4, .. });
        let hq_redirect = (axis_aligned || aniso) && matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 4 | 5, .. }) && (brush.image.is_some() || brush.crop.is_some()
            || aniso);
        // An image brush re-realizes its effect per draw over the device need-region, exactly as a fill
        // or `fill_rectangle_brush` does — `FillOpacityMask` lacked this and kept the creation-time
        // realization. When native's placement cannot size that region (a degenerate or huge brush
        // transform), the realization is empty and the FOM paints nothing (r16 21080: a 3.4e38 brush
        // matrix element). `image_brush_for_draw` returns `None` for such a brush (its `fit`/`det` guards),
        // which here means void, not the "use the creation brush" fallback a non-image brush takes.
        let per_draw = match (brush.image.is_some() || brush.crop.is_some(), self.target.as_ref().map(|t| (t.desc.width as f32, t.desc.height as f32))) {
            (true, Some((tw, th))) if !hq_redirect => {
                let d = [dest[0].floor().max(0.0) as i32, dest[1].floor().max(0.0) as i32, dest[2].ceil().min(tw) as i32, dest[3].ceil().min(th) as i32];
                // A dest past the device grid draws the brush's coarse sample as one strip (`fom_huge_dest`): no
                // effect graph runs, so its Border cannot fail (recap 6031).
                let huge = [[dip[0], dip[1]], [dip[2], dip[1]], [dip[2], dip[3]], [dip[0], dip[3]]]
                    .map(|[x, y]| apply(&m, x, y)).iter().any(|q| !q[0].is_finite() || !q[1].is_finite() || q[0].abs() >= 2147483648.0 || q[1].abs() >= 2147483648.0);
                match self.image_brush_for_draw(brush, d, false, !huge) {
                    Some(mut r) => { r.brush.keep_cell_quad(false); Some(r) }
                    None if brush.image.is_none() => None,
                    None => return,
                }
            }
            _ => None,
        };
        let brush = per_draw.as_ref().unwrap_or(brush);
        if self.fom_huge_dest(bitmap, source, dip, &m, brush.brush.coarse_sample(), Some(&brush.brush)) {
            return;
        }
        // A huge dest draws nothing first (r6 6031).
        if self.brush_need_too_large(staged, dest) {
            self.process_new_error(INTERMEDIATE_TOO_LARGE);
            return;
        }
        if self.brush_samples_padding_only(staged, dest) {
            return;
        }
        // A gradient FOM under an AA clip composites back with the clip's nearest-edge coverage
        // (`layer::clip_min_cova`, r13 18771): mark the pixels it fills in the enclosing clip frame.
        if axis_aligned && matches!(brush.brush, crate::brush::Brush::Linear { .. } | crate::brush::Brush::Radial { .. }) {
            if let (Some(t), Some(crate::layer::Frame::Clip { aliased: false, min_rule, .. })) = (&self.target, self.stack.last_mut()) {
                let (w, h) = (t.desc.width as i32, t.desc.height as i32);
                let (x0, x1, y0, y1) = crate::layer::opacity_mask_span(dest, w, h);
                if min_rule.is_empty() {
                    *min_rule = vec![0; (w * h) as usize];
                }
                for y in y0..y1 {
                    min_rule[(y * w + x0) as usize..(y * w + x1) as usize].fill(1);
                }
            }
        }
        let uv = self.fom_uv(bitmap, source, dip);
        // A HIGH_QUALITY_CUBIC brush is rendered into the frame's atlas over the dest's whole-pixel quad, at the next slot
        // (VM: the mask kernel's plane addresses (x - 5)/512 alone and (x + 91)/512 after a PLUS DrawImage took the
        // target-sized region at the atlas origin).
        // A rotated or minifying one books that slot with its passes (VM DDI of r27 32486: its pass at the origin of a pass
        // atlas, its placement at x 256 of the frame atlas, one slot).
        let inter = self.target.as_ref().map(|t| (t.desc.width as f32, t.desc.height as f32)).filter(|_| hq_redirect)
            .map(|(w, h)| [dest[0].max(0.0).floor(), dest[1].max(0.0).floor(), dest[2].min(w).ceil(), dest[3].min(h).ceil()])
            .filter(|r| r[0] < r[2] && r[1] < r[3])
            .and_then(|r| self.redirect_brush_intermediate(staged, r));
        let (mut hq, hq_slot) = match (&brush.brush, &self.target) {
            (crate::brush::Brush::Bitmap { interpolation: 5, .. }, Some(t)) if !hq_redirect => {
                let (w, h) = (t.desc.width as f32, t.desc.height as f32);
                let hq = brush.brush.prepare_rotated([dest[0].max(0.0), dest[1].max(0.0), dest[2].min(w), dest[3].min(h)]);
                let slot = match hq.as_ref().and_then(|b| b.hq_slot()) {
                    Some(at) => {
                        self.atlas_joined();
                        Some(at)
                    }
                    None => {
                        let dq = [dest[0].max(0.0).floor(), dest[1].max(0.0).floor(), dest[2].min(w).ceil(), dest[3].min(h).ceil()];
                        self.atlas_alloc((dq[2] - dq[0]) as i32, (dq[3] - dq[1]) as i32)
                    }
                };
                (hq, slot)
            }
            _ => (None, None),
        };
        let hq_slot = hq_slot.unwrap_or([0; 2]);
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            let (w, h) = (buf.desc.width as f32, buf.desc.height as f32);
            if let Some(b) = &mut hq { b.set_hq_slot(hq_slot); }
            let prepared = hq.is_some();
            let mut fill = hq.unwrap_or_else(|| brush.brush.clone());
            // A HIGH_QUALITY_CUBIC brush reaches the mask through an 8-bit intermediate at full opacity: its sample is
            // saturated and stored as a byte before the brush opacity scales it (r27 32114: an overshooting alpha at
            // opacity 0.93; the byte store took its 521 px Δ1 to 4).
            let hq_opacity = match &mut fill {
                crate::brush::Brush::Bitmap { interpolation: 5, opacity, intermediate_precision, .. } => Some((std::mem::replace(opacity, 1.0).clamp(0.0, 1.0), *intermediate_precision)),
                _ => None,
            };
            // A CUBIC image brush is redirected: the FOM reads the brush's graph at full opacity, its cubic saturated, and the
            // opacity scales that sample (VM probes g3c/fo1, fo2: a CUBIC brush whose source rect runs past its bitmap overshot
            // to alpha 1.07 beside the transparent padding through the mask's unclamped sample, 167 px up to 15 off, where the
            // same brush filling a geometry was exact; held as a byte before the opacity it is 388 px a unit off; r47 47625).
            let cubic_opacity = match &mut fill {
                crate::brush::Brush::Bitmap { interpolation: 2, opacity, .. } if staged.image.is_some() || staged.crop.is_some() => Some(std::mem::replace(opacity, 1.0).clamp(0.0, 1.0)),
                _ => None,
            };
            let dq = [dest[0].max(0.0).floor(), dest[1].max(0.0).floor(), dest[2].min(w).ceil(), dest[3].min(h).ceil()];
            // An ANISOTROPIC brush's intermediate is at full opacity too, its opacity scaling the texel.
            let inter_opacity = match &fill { crate::brush::Brush::Bitmap { interpolation: 4, opacity, .. } if inter.is_some() => opacity.clamp(0.0, 1.0), _ => 1.0 };
            let src_at = |x: f32, y: f32| {
                if let Some(o) = cubic_opacity {
                    return fill.source_for_mask(x, y).map(|v| v.clamp(0.0, 1.0) * o);
                }
                // Its intermediate is placed over the dest's whole-pixel quad from that quad's origin (r27 32114); a
                // prescaled brush's cached placement already is.
                let s = if let Some(i) = &inter {
                    let k = y as usize * i.stride + x as usize * 4;
                    core::array::from_fn(|c| i.data[k + c] as f32 / 255.0 * inter_opacity)
                } else if hq_opacity.is_some() && !prepared { fill.source_at_f_rect_origin(x, y, dq, [dq[0] - hq_slot[0] as f32, dq[1] - hq_slot[1] as f32]) } else { fill.source_for_mask(x, y) };
                hq_opacity.map_or(s, |(o, p)| crate::effects::quantize_to(p, s.map(|v| v.clamp(0.0, 1.0))).map(|v| v * o))
            };
            if axis_aligned {
                let Some(uv) = uv else { return };
                crate::layer::opacity_mask_fill_brush(buf, bitmap, src_at, dest, uv, blend);
            } else {
                // A non-axis-aligned transform maps the dest to a quad (fuzz 14312 family); fill only it.
                let dip = [dip[0].min(dip[2]), dip[1].min(dip[3]), dip[0].max(dip[2]), dip[1].max(dip[3])];
                crate::layer::opacity_mask_fill_xform(buf, bitmap, dip, m, src, uv, blend, src_at);
            }
        }
    }

    // --- drawing ------------------------------------------------------------------------------

    /// `Clear`: fill the whole target with `color` (premultiplied), ignoring transform and blend.
    /// `None` is transparent black. WRONG_STATE outside a draw or on a command-list target; no-op in
    /// error.
    pub fn clear(&mut self, color: Option<[f32; 4]>) {
        let _a = self.api(32, 0, Some(crate::batch::Prim::Clear));
        if !self.ready_to_draw() {
            return;
        }
        let c = color.unwrap_or([0.0; 4]);
        // A Clear on a command-list target is RECORDED, not WRONG_STATE (VM-verified: EndDraw S_OK).
        // On replay it fills the list's drawn area — the list is an infinite image, so an opaque Clear
        // covers the whole target it is drawn into (G19; BoltBait Blur/Feather Selection Edge).
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::Clear { state, dpi, color: c });
            return;
        }
        // An IGNORE_ALPHA layer's surface is opaque: a Clear inside it stores its colour with the alpha
        // ignored, which the pop then fades as opaque content (r27 32046). A list played back renders into
        // its own intermediate, where a recorded Clear keeps its alpha (r27 32313).
        let ignore = self.replay_depth == 0 && self.stack.iter().rev().find_map(|f| match f {
            crate::layer::Frame::Layer { params, .. } => Some(params.ignore_alpha),
            _ => None,
        }) == Some(true);
        let c = if ignore { [c[0], c[1], c[2], 1.0] } else { c };
        self.warp_ext_prim([i64::MIN, i64::MIN, i64::MAX, i64::MAX]);
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            if crate::float::is_highp(buf.desc.format) {
                crate::float::FloatTarget::new(buf).clear(crate::float::premul_f(c, 1.0));
            } else {
                Target::new(buf).clear(premultiply(c));
            }
        }
    }

    /// `FillRectangle`: fill an axis-aligned DIP rectangle with a solid brush under the current
    /// device transform. A rotated/skewed transform turns it into a winding quad fill.
    pub fn fill_rectangle(&mut self, rect: [f32; 4], brush: &SolidColorBrush) {
        let _a = self.api(48 + 24, 0, Some(crate::batch::Prim::Fill));
        if !self.ready_to_draw() || !self.check_domain(brush.domain) {
            return;
        }
        // A command list records the rect as native stores it, normalized ([`fill_rect_order`]), a non-finite one too (its
        // print fails on what native's conversion rejects); playing it back draws it through here.
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::FillRect { state, dpi, rect: fill_rect_order(rect), color: brush.color, opacity: brush.opacity });
            return;
        }
        // Native draws nothing for a rect with a non-finite coordinate (fuzz 189: a NaN edge → whole
        // scene stays the clear; we otherwise rasterised NaN bounds over the origin).
        if !rect.iter().all(|v| v.is_finite()) {
            return;
        }
        let m = self.device_transform();
        self.fill_rect_under(rect, brush, m);
    }

    /// The rectangle fill behind `FillRectangle`, with the rect mapped to device space by `m` (the
    /// device transform, or `DrawLine`'s line matrix) and the brush under the device transform.
    fn fill_rect_under(&mut self, rect: [f32; 4], brush: &SolidColorBrush, m: Mat) {
        let (src, src_f, aa, blend) = (brush.premul(), brush.premul_f(), self.state.aa, self.state.blend);
        // Singular (det 0) device transform collapses the rect to a line/point — zero area, native draws
        // nothing (see fill_rectangle_brush; fuzz r12 17584).
        if m[0] * m[3] - m[1] * m[2] == 0.0 {
            return;
        }
        let a = apply(&m, rect[0], rect[1]);
        let c = apply(&m, rect[2], rect[3]);
        // Native normalises an inverted rect (right<left / bottom<top), filling the min→max region
        // rather than nothing (census1-12); take the device extent.
        let dev = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
        // WARP's unit-rect eighths fast path (our `rasterize_rect`'s `e8`) is taken only for a
        // unit-scale axis-aligned rect whose ±0.5-inflated device corners all stay within |524287|
        // (0x48FFFFE0). A non-unit scale (dpi≠96 or a world scale) or any rotation/skew rounds a ~0.31
        // edge to 2/8 under WARP's 8×8 scan but 3/8 under e8 (q8829 dpi-120 vs aarect-frac
        // dpi-96); and once any inflated corner exceeds |524287|, native leaves the rect fast path and
        // fills the rect as rectangle geometry (rfill-huge-*). Both land on the 8×8
        // scan, which our polygon fill reproduces.
        // A quarter turn keeps the rectangle axis-aligned in device space, so it takes the rect paths an unrotated
        // transform does (VM probes, a strikethrough turned with a vertical run, aliased: the edge snaps to the 24.8
        // grid as the rect fast path's does, not to the aliased edge walk's 28.4).
        let quarter = m[0] == 0.0 && m[3] == 0.0;
        let unit = (m[1] == 0.0 && m[2] == 0.0 && m[0].abs() == 1.0 && m[3].abs() == 1.0)
            || (quarter && m[1].abs() == 1.0 && m[2].abs() == 1.0);
        let in_range = [dev[0] - 0.5, dev[1] - 0.5, dev[2] + 0.5, dev[3] + 0.5].iter().all(|v| v.abs() <= 524287.0);
        if unit && in_range {
            if aa == 1 {
                // WARP's fill-rect extension draw, over the pixel centres the rect covers.
                let px = |v: f32| (v - 0.5).ceil() as i64;
                self.warp_ext_prim([px(dev[0]), px(dev[1]), px(dev[2]), px(dev[3])]);
            }
            self.raster(RasterCmd::FillRect { rect: dev, src, src_f, aa, blend });
        } else {
            let rotated = (m[1] != 0.0 || m[2] != 0.0) && !quarter;
            // A rotated or out-of-range rect fills as a `CRectangle` shape: its corners go through the
            // transform sink in f32, under the alternate fill mode it sets (see `fill_rect_brush_under`).
            let figure = if rotated || !in_range {
                [[rect[0], rect[1]], [rect[2], rect[1]], [rect[2], rect[3]], [rect[0], rect[3]]].map(|p| transform_mesh_point(&m, p[0], p[1])).to_vec()
            } else {
                vec![a, apply(&m, rect[2], rect[1]), c, apply(&m, rect[0], rect[3])]
            };
            // An ALIASED rect under a rotation or skew misses the rectangle fast paths and fills as rectangle
            // geometry through WARP's aliased edge walk, pixel-centre shift included (r4 5071).
            let warp28 = aa == 1 && rotated;
            self.raster(RasterCmd::FillPolys {
                figures: vec![figure],
                winding: !(rotated || !in_range),
                src,
                src_f,
                aa,
                blend,
                geometry: warp28, // the FillRectangle primitive has no pixel-centre shift; the geometry fill does
                warp28,
            });
        }
    }

    /// `FillGeometry` for pre-flattened line figures (the rasterizer path; curve flattening and
    /// stroking are phase 1C). `figures` are DIP polygons; `winding` selects the fill rule.
    pub fn fill_polygons(&mut self, figures: &[Vec<[f32; 2]>], winding: bool, brush: &SolidColorBrush) {
        if !self.ready_to_draw() || !self.check_domain(brush.domain) {
            return;
        }
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::FillPolys { state, dpi, figures: figures.to_vec(), winding, color: brush.color, opacity: brush.opacity });
            return;
        }
        let (src, src_f, aa, blend, m) =
            (brush.premul(), brush.premul_f(), self.state.aa, self.state.blend, self.device_transform());
        let dev: Vec<Vec<[f32; 2]>> =
            figures.iter().map(|f| f.iter().map(|p| apply(&m, p[0], p[1])).collect()).collect();
        self.raster(RasterCmd::FillPolys { figures: dev, winding, src, src_f, aa, blend, geometry: true, warp28: false });
    }

    /// `FillRectangle` with a gradient or bitmap/image brush (`brush.rs`). The per-pixel source is
    /// composited directly into the target with source-over at full coverage — enough for the
    /// pixel-aligned rectangle fills the brush scenes use. Fractional-edge anti-aliasing of a brush
    /// fill, non-SOURCE_OVER blends, and recording into a command list are not wired yet.
    pub fn fill_rectangle_brush(&mut self, rect: [f32; 4], brush: &PixelBrush) {
        self.fill_rectangle_brush_as(rect, brush, false)
    }

    /// [`Self::fill_rectangle_brush`] for `FillRectangle` itself, not a geometry, stroke or decoration that reduces to a
    /// rect: an axis-aligned LINEAR effect image brush draws its cells as a quad here, where a FillGeometry of the same
    /// rect blits them (VM DDI g95: the quad onto the target for every FillRectangle, none for the FillGeometry).
    pub fn fill_rectangle_call_brush(&mut self, rect: [f32; 4], brush: &PixelBrush) {
        self.fill_rectangle_brush_as(rect, brush, true)
    }

    fn fill_rectangle_brush_as(&mut self, rect: [f32; 4], brush: &PixelBrush, call: bool) {
        let _a = self.api(48 + brush.batch, 0, Some(brush.queued()));
        if !self.ready_to_draw() {
            return;
        }
        // A FillRectangle whose redirected brush takes the image fast path (full opacity, an axis-preserving world, SOURCE_OVER,
        // COPY or ADD, and antialiased, every device edge within 1/32 of a whole pixel, which a NaN edge passes and an
        // infinite one fails) rounds its device rect, cuts it to the clip and draws nothing when that leaves no pixel, before
        // the brush's graph is placed: a HIGH_QUALITY_CUBIC brush cannot fail there (VM probes g3c/as5, hq9: NaN translations
        // and a NaN scale draw nothing and latch nothing; [1, 0, 0, 1, inf, NaN] fails; an ellipse or text under a NaN
        // translation fails).
        let hq = matches!(brush.def, Some(crate::brush::BrushDef::Bitmap { interpolation: 5, .. })) || brush.image.as_ref().is_some_and(|i| i.interp == 5);
        if call && hq && self.recording.is_none() && self.image_fast_path_culls(rect, brush) {
            return;
        }
        let fast = if call && self.recording.is_none() { self.singular_rect_fast_path(rect, brush) } else { None };
        if !self.check_recorded_fill_brush(brush, Some(self.device_corner_box(rect))) {
            match fast {
                Some(None) => self.process_new_error(INTERMEDIATE_TOO_LARGE),
                Some(Some(texel)) if self.brush_error(brush).is_none() => {
                    let flat = self.create_bitmap_brush(&texel, [0, 0], 0, 1.0, None);
                    let m = self.device_transform();
                    self.fill_rect_brush_under(rect, &flat, m, call);
                }
                _ => {}
            }
            return;
        }
        // While recording a command list, record the DIP rect + the brush (with its device-independent
        // definition), a non-finite rect too, as native records it; replay re-realizes the brush under the replay
        // transform. [G6]
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::FillRectBrush { state, dpi, rect: fill_rect_order(rect), brush: brush.clone(), call });
            return;
        }
        if !rect.iter().all(|v| v.is_finite()) {
            return; // native draws nothing for a non-finite rect (see fill_rectangle)
        }
        // Gradient brushes realize lazily per draw under the current device transform (see
        // `realize_brush_for_draw`); a world transform set after CreateBrush must apply.
        let m = self.device_transform();
        self.fill_rect_brush_under(rect, brush, m, call);
    }

    /// The rectangle fill behind `FillRectangle` with a pixel brush, the rect mapped by `m` (see
    /// [`Self::fill_rect_under`]); the brush stays under the device transform. `call`: `FillRectangle` itself.
    /// A redirected brush's intermediate: the brush at full opacity filled under SOURCE_OVER over the device rect `r` into a
    /// transparent copy of the target, as Direct2D renders it through the brush's graph before a redirected draw reads it.
    pub(crate) fn redirect_brush_intermediate(&mut self, brush: &PixelBrush, r: [f32; 4]) -> Option<PixelBuffer> {
        let mut unit = brush.clone();
        if let Some(d) = &brush.image {
            unit.image = Some(std::rc::Rc::new(ImageBrushDef {
                effect: d.effect.clone(), tile: d.tile, m: d.m, extend: d.extend, interp: d.interp, opacity: 1.0, made: d.made,
                first_precision: core::cell::Cell::new(d.first_precision.get()),
            }));
        }
        if let Some(c) = &mut unit.crop { c.opacity = 1.0; }
        if let crate::brush::Brush::Bitmap { opacity, .. } = &mut unit.brush { *opacity = 1.0; }
        let saved = self.take_target()?;
        let mut clear = saved.clone();
        clear.data.fill(0);
        self.set_target_bitmap(clear);
        let blend = std::mem::replace(&mut self.state.blend, 0);
        let outer = BRUSH_INTERMEDIATE.with(|c| c.replace(true));
        // A CUBIC crop's cells draw through its quad, as FillRectangle's do: the ink's brush pass is d2d1's cubic quad shader
        // over the cells, its texcoords and phase through the adjugate of the crop's texel->device matrix (VM DDI of r47
        // 47351's ink: that pixel shader, the matrix bit for bit, the cells at the fill's atlas offset; 26 px to 0), not
        // the atlas row's blit a FillGeometry of the rect takes. So do a CUBIC image brush's (VM DDI of r46 46986's ink under
        // a CUBIC image brush of a Tile: the cubic quad over the ink's bounds, the adjugate in its constants).
        let call = unit.crop.as_ref().is_some_and(|c| matches!(c.interp, 2 | 3)) || unit.image.as_ref().is_some_and(|d| d.interp == 2);
        // An image brush's cubic quad takes the frame atlas's next slot, where its planes are set up (VM DDI of r46 46986's
        // ink: the quad over the ink's 71x120 rect at x 48 of the atlas, after an earlier fill's 48-wide cells; at x 0 alone).
        let slot = unit.image.as_ref().filter(|d| d.interp == 2).and_then(|_| self.atlas_alloc((r[2] - r[0]) as i32, (r[3] - r[1]) as i32));
        let prev = crate::brush::REDIRECT_FRAME.with(|c| c.replace(slot.map(|s| [r[0] - s[0] as f32, r[1] - s[1] as f32])));
        self.fill_rect_brush_under(r, &unit, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], call);
        crate::brush::REDIRECT_FRAME.with(|c| c.set(prev));
        BRUSH_INTERMEDIATE.with(|c| c.set(outer));
        self.state.blend = blend;
        let out = self.take_target();
        self.set_target_bitmap(saved);
        out
    }

    /// A redirected ink whose kernel samples its image brush directly (no brush intermediate) still has d2d1 draw the brush's
    /// cells, its need over the ink's device rect `d`, into the frame atlas's next slot, unless that need lies within the
    /// bitmap's own texels (VM DDI of r46 46790: a NEAREST MIRROR x WRAP crop's need (12, -9) to (23, -3) drawn at (0, 0) of
    /// the frame atlas, the next ink's brush quad beside it at x 11; r46 46156's LINEAR ink within its bitmap reads the
    /// bitmap itself).
    pub(crate) fn ink_image_cells(&mut self, brush: &PixelBrush, d: [i32; 4]) {
        let Some(crop) = brush.crop.as_ref().filter(|c| !c.list) else { return };
        let tile = crop.tile;
        let Some(inv) = self.image_brush_inverse(tile, crop.m) else { return };
        let Some(Some(n)) = Self::image_brush_need(&inv, &self.image_brush_forward(tile, crop.m), crop.interp, d, false) else { return };
        let c = match &brush.brush { Brush::Bitmap { content: Some(c), .. } => *c, _ => [0, 0, tile[2] - tile[0], tile[3] - tile[1]] };
        if n[0] >= tile[0] + c[0] && n[1] >= tile[1] + c[1] && n[2] <= tile[0] + c[2] && n[3] <= tile[1] + c[3] {
            return;
        }
        let _ = self.atlas_alloc(n[2] - n[0], n[3] - n[1]);
    }

    /// A plain CUBIC bitmap brush's intermediate over the whole-pixel device rect `r`, as d2d1 draws it for an ink: one quad
    /// at the atlas origin, whose vertex shader forms each corner's texcoord through the adjugate of the brush's texel→device
    /// matrix and whose pixel shader phases the cubic by the same adjugate at the interpolated scene position, the nine
    /// windows based on that texcoord less the phase's step; stored as bytes, the brush opacity left to the kernel. The
    /// texcoord's base term is the vertex times the texel step, as the anisotropic quad's (VM DDI and shader dump of r46
    /// 46278's ink: the constants `hw_bitmap_fwd`'s adjugate and determinant bit for bit, the quad at atlas (0, 0); g3c/cb3's
    /// 5x3 bitmap at 120 dpi: a vertex's 77·(1/3), not 77/3).
    /// ponytail: the quad sits at the atlas origin; an ink after another intermediate in the frame lands elsewhere.
    pub(crate) fn cubic_brush_pass(&self, brush: &PixelBrush, r: [f32; 4]) -> Option<PixelBuffer> {
        let (Some(crate::brush::BrushDef::Bitmap { xform, dpi, .. }), crate::brush::Brush::Bitmap { bitmap, extend, .. }) = (&brush.def, &brush.brush) else { return None };
        let k = if self.state.unit == 1 { [1.0, 1.0] } else { [96.0 / dpi.0, 96.0 / dpi.1] };
        let m = hw_bitmap_fwd(k, *xform, self.device_transform().map(|v| v as f32));
        let det = m[0] * m[3] - m[1] * m[2];
        let mut out = self.target_bitmap()?.clone();
        out.data.fill(0);
        let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
        let o = [r[0], r[1]];
        for y in r[1] as usize..r[3] as usize {
            for x in r[0] as usize..r[2] as usize {
                let (xc, yc) = (x as f32 + 0.5, y as f32 + 0.5);
                let [px, py] = crate::brush::quad_pos_at(r, xc, yc, o);
                let t = [((m[3] * px - m[2] * py) + (m[2] * m[5] - m[3] * m[4])) / det, ((-m[1] * px + m[0] * py) + (m[1] * m[4] - m[0] * m[5])) / det];
                let v2 = crate::brush::aniso_quad_at(&m, [bitmap.width, bitmap.height], [0; 2], r, xc, yc, o).map(|a| a[0] * (xc - o[0]) + (a[1] * (yc - o[1]) + a[2]));
                let s = tex.sample_cubic_ps(*extend, t, |c, f, step| -f * step + v2[c]);
                let i = y * out.stride + x * 4;
                for c in 0..4 { out.data[i + c] = (s[c] * 255.0).round_ties_even() as u8; }
            }
        }
        Some(out)
    }

    /// A plain MULTI_SAMPLE_LINEAR bitmap brush's ink pass over the whole-pixel device rect `r`, drawn as d2d1's MSL quad at
    /// the frame atlas's origin: the vertex shader forms each of the four taps' normalized texcoord at every corner, the
    /// tap's device position through the adjugate of the brush's texel->device matrix over its determinant, then
    /// `x/W - (x - u)/W`; WARP interpolates each over the quad's two triangles, set up from their leftmost vertex, and the
    /// pixel shader averages the four LINEAR samples (VM DDI and shader dumps of r46 46588's inks: the pass at atlas (0, 0) over
    /// the ink's rect, the adjugate and determinant in the vertex constants, x/W and 1/W in the vertices; 1 px to 0).
    pub(crate) fn msl_brush_pass(&self, brush: &PixelBrush, r: [f32; 4]) -> Option<PixelBuffer> {
        let (Some(crate::brush::BrushDef::Bitmap { xform, dpi, .. }), crate::brush::Brush::Bitmap { bitmap, extend, .. }) = (&brush.def, &brush.brush) else { return None };
        let k = if self.state.unit == 1 { [1.0, 1.0] } else { [96.0 / dpi.0, 96.0 / dpi.1] };
        let m = hw_bitmap_fwd(k, *xform, self.device_transform().map(|v| v as f32));
        let det = m[0] * m[3] - m[1] * m[2];
        let (cu, cv) = ([m[3], -m[2], m[2] * m[5] - m[3] * m[4]], [-m[1], m[0], m[1] * m[4] - m[0] * m[5]]);
        let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
        let (iw, ih) = (1.0 / bw, 1.0 / bh);
        const OX: [f32; 4] = [0.375, -0.125, -0.375, 0.125];
        const OY: [f32; 4] = [-0.125, -0.375, 0.125, 0.375];
        // A corner's eight attributes: each tap's normalized (u, v).
        let corner = |x: f32, y: f32| -> [[f32; 2]; 4] {
            core::array::from_fn(|t| {
                let (px, py) = (x + OX[t], y + OY[t]);
                let w = ((0.0 * px) + (py * 0.0)) + det;
                let u = ((cu[0] * px) + (py * cu[1])) + cu[2];
                let v = ((cv[0] * px) + (py * cv[1])) + cv[2];
                let (ru, rv) = (x - u / w, y - v / w);
                [x / bw - ru * iw, y / bh - rv * ih]
            })
        };
        let (qw, qh) = (r[2] - r[0], r[3] - r[1]);
        // The quad's corners in the atlas (at its origin) and on the target, in d2d1's list order: [B, A, D], [C, A, D].
        let atl = [[qw, 0.0], [0.0, 0.0], [0.0, qh], [qw, qh]];
        let dev = [[r[2], r[1]], [r[0], r[1]], [r[0], r[3]], [r[2], r[3]]];
        let attrs = dev.map(|d| corner(d[0], d[1]));
        let mut out = self.target_bitmap()?.clone();
        out.data.fill(0);
        let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
        let pow2 = [bitmap.width.is_power_of_two(), bitmap.width.is_power_of_two() && bitmap.height.is_power_of_two()];
        for tri in [[0usize, 1, 3], [2, 1, 3]] {
            let (p, area) = crate::warp::snap_tri(tri.map(|i| atl[i]));
            // The setup's vertex order: leftmost first, the later of two tied, cyclic order kept.
            let mx = p.iter().map(|q| q[0]).min().unwrap_or(0);
            let mut s0 = (0..3).find(|&i| p[i][0] == mx).unwrap_or(0);
            if p[(s0 + 1) % 3][0] == mx {
                s0 = (s0 + 1) % 3;
            }
            let o = [s0, (s0 + 1) % 3, (s0 + 2) % 3];
            let planes: [[[f32; 3]; 2]; 4] = core::array::from_fn(|t| core::array::from_fn(|c| {
                crate::warp::plane::setup_triangle_attr(o.map(|i| p[i][0]), o.map(|i| p[i][1]), o.map(|i| attrs[tri[i]][t][c]))
            }));
            let (aw, ah) = (qw as i64, qh as i64);
            crate::warp::cover_tri(p, area, aw, ah, |ax, ay| {
                let (xc, yc) = (ax as f32 + 0.5, ay as f32 + 0.5);
                let mut acc = [0.0f32; 4];
                for pl in &planes {
                    let ev = |q: [f32; 3]| xc * q[0] + (yc * q[1] + q[2]);
                    let (qx, qy) = (crate::brush::bitmap_brush_q8(ev(pl[0]), bw, extend[0], pow2[0]), crate::brush::bitmap_brush_q8(ev(pl[1]), bh, extend[1], pow2[1]));
                    for (ch, a) in acc.iter_mut().enumerate() { *a += crate::sampling::norm_v128(tex.bilinear_v128(*extend, ch, qx, qy)); }
                }
                let (x, y) = (r[0] as usize + ax, r[1] as usize + ay);
                if x < out.desc.width as usize && y < out.desc.height as usize {
                    let i = y * out.stride + x * 4;
                    for c in 0..4 { out.data[i + c] = ((acc[c] * 0.25) * 255.0).round_ties_even().clamp(0.0, 255.0) as u8; }
                }
            });
        }
        Some(out)
    }

    pub(crate) fn fill_rect_brush_under(&mut self, rect: [f32; 4], brush: &PixelBrush, m: Mat, call: bool) {
        let grad_rr = self.realize_brush_for_fill(brush);
        let brush = grad_rr.as_ref().unwrap_or(brush);
        // Singular (det 0) device transform collapses the rect to a line/point — zero area, native draws
        // nothing. The 2-corner AABB below would otherwise span a stray box (two diagonal corners of a
        // collapsed rect still differ), which a COPY blend then wipes (fuzz r12 17584).
        if m[0] * m[3] - m[1] * m[2] == 0.0 {
            return;
        }
        let a = apply(&m, rect[0], rect[1]);
        let c = apply(&m, rect[2], rect[3]);
        // An inverted rect fills its min→max extent, as the solid fill's (recap9 10919's image brush).
        let (lo, hi) = ([a[0].min(c[0]), a[1].min(c[1])], [a[0].max(c[0]), a[1].max(c[1])]);
        // An image brush's rect whose extent rounds to nothing on the 1/256 grid covers no sample: the draw is culled before
        // the brush realizes, so nothing fails (VM: r30 42004's blur-brush fill under a 1e-6 world scale, a 1.2e-5 px sliver
        // inside the target, S_OK where the brush's Border would be too large). A HIGH_QUALITY_CUBIC bitmap brush is the image
        // brush's graph too (VM: r46 46779's HQ bitmap brush at 1e-6 under a 1e-6 world filling a rect, S_OK, nothing drawn).
        let snap = |v: f32| (v * 256.0).round();
        if (brush.image.is_some() || brush.crop.is_some() || matches!(brush.def, Some(crate::brush::BrushDef::Bitmap { interpolation: 5, .. }))) && (snap(hi[0]) <= snap(lo[0]) || snap(hi[1]) <= snap(lo[1])) {
            return;
        }
        if let Some(buf) = &self.target {
            let visible = [lo[0].max(0.0), lo[1].max(0.0), hi[0].min(buf.desc.width as f32), hi[1].min(buf.desc.height as f32)];
            if visible[0] < visible[2] && visible[1] < visible[3]
                && (brush.brush.hq_request_bounds(visible).is_some_and(|request| {
                    request.iter().any(|v| !v.is_finite() || *v < -2_147_483_648.0 || *v >= 2_147_483_648.0)
                }) || self.brush_need_too_large(brush, visible))
            {
                // Native CDImageContext::ProcessTile rejects an unrepresentable intermediate request.
                self.process_new_error(INTERMEDIATE_TOO_LARGE);
                return;
            }
            if self.crop_need_stops(brush, visible) {
                return;
            }
            if visible[0] < visible[2] && visible[1] < visible[3] { self.mark_realized(brush); }
        }
        if self.brush_samples_padding_only(brush, [lo[0], lo[1], hi[0], hi[1]]) {
            return;
        }
        let blend = blend_of(self.state.blend);
        let image = brush.image.is_some() || brush.crop.is_some();
        // A cropped bitmap's fill stores its ANISOTROPIC sample as a plain bitmap's does ([`brush::IMAGE_FILL`]).
        let staged_graph = image && !brush.crop.as_ref().is_some_and(|c| !c.list);
        let per_draw = match (image, &self.target) {
            (true, Some(t)) => {
                let q = [a, apply(&m, rect[2], rect[1]), c, apply(&m, rect[0], rect[3])];
                let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
                let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
                // Direct2D's FillRectangle fills with an image brush through a DrawImage of the brush's graph over the rect's
                // pixels when the world keeps the axes, the brush draws at full opacity under SOURCE_OVER, COPY or ADD, and
                // the rect is aliased or within 1/32 of whole pixels on every edge; those pixels, whose centres it holds (each
                // edge to ceil(edge - 1/2)), are what the brush is realized for (VM DDI of r30 42242 and 42735: effect brushes
                // realized 5 and 7 pixels wide over aliased rects whose rounded-out bounds are 6 and 8). A fill below full
                // opacity keeps those bounds (r30 42559), and so does a FillGeometry of a rect, which never takes that path
                // (r30 42168).
                let opacity = brush.image.as_ref().map(|d| d.opacity).or(brush.crop.as_ref().map(|c| c.opacity)).unwrap_or(1.0);
                let near = [lo(0), lo(1), hi(0), hi(1)].iter().all(|v| (v.round() - v).abs() < 0.03125);
                let aliased = call && (self.state.aa == 1 || near) && opacity == 1.0 && matches!(self.state.blend, 0 | 1 | 3)
                    && q.iter().all(|p| p[0] == q[0][0] || p[0] == q[1][0]) && q[0][1] == q[1][1];
                let edge = |v: f32, up: bool| if aliased { (v - 0.5).ceil() } else if up { v.ceil() } else { v.floor() };
                let d = [edge(lo(0), false).max(0.0) as i32, edge(lo(1), false).max(0.0) as i32, edge(hi(0), true).min(t.desc.width as f32) as i32, edge(hi(1), true).min(t.desc.height as f32) as i32];
                // The fill is realized for its rect within the hard clips: an aliased clip and a layer's rect clip the
                // primitive, where an antialiased clip is composited by its strips at the pop (VM DDI of r30 42466: a layer's
                // fills realize cells sized to the rect cut to the layer's pixel rect, their quads drawn over that cut rect).
                let c = self.hard_clip();
                let d = [d[0].max(c[0]), d[1].max(c[1]), d[2].min(c[2]), d[3].min(c[3])];
                // A HIGH_QUALITY_CUBIC fill renders into the clips' rounded-out sub-target, antialiased ones included, so its
                // brush is realized for the rect cut to it ([`brush::fill_rect`]'s quad; r30 42489's Border pass 291x36, 314x38
                // unclipped).
                let d = match self.layer_px() { Some(l) if matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 5, .. }) => [d[0].max(l[0]), d[1].max(l[1]), d[2].min(l[2]), d[3].min(l[3])], _ => d };
                let full = matches!(brush.brush, crate::brush::Brush::Bitmap { opacity, .. } if opacity >= 1.0);
                let whole = crate::brush::whole_px_rect(&q) && full;
                // FillRectangle draws an axis-aligned LINEAR brush's quad on d2d1's effect-graph route only, at full opacity
                // over whole-pixel edges or aliased; any other one blits (VM DDI g96: fractional edges, under a world
                // transform too, and half opacity issue no draw onto the target).
                let rect_call = call;
                let call = call && (whole || (full && self.state.aa == 1));
                // A CUBIC or MULTI_SAMPLE_LINEAR brush's quad is FillRectangle's alone: a FillGeometry of the same rect samples
                // its cells through the atlas row (r30 42790: a whole-target MSL rect geometry, exact through the row, 7 px off
                // through the quad; VM DDI of r30 42662's CUBIC Border brush filling the target as a geometry: the extension's
                // geometry op over the atlas row's plane, no quad drawn).
                let shader = matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 2 | 3, .. });
                // d2d1 fills a rect geometry as FillRectangle does, through its rectangle fill; a CUBIC or MULTI_SAMPLE_LINEAR
                // brush misses WARP's bitmap fast path there, and an aliased one under COPY draws its quad through the cubic
                // shader (VM DDI of r30 42466: the FillGeometry's quad and constants those of the FillRectangle before it;
                // of r30 42790 under SOURCE_OVER: no draw for either fill).
                let copy_quad = !call && shader && self.state.aa == 1 && blend_of(self.state.blend) == Blend::Copy;
                // A HIGH_QUALITY_CUBIC rect's cubic is always its quad, at full opacity into the intermediate the opacity blits.
                let hq = matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 5, .. });
                let quad = call || copy_quad || (hq && (brush.image.is_some() || brush.crop.as_ref().is_some_and(|c| !c.list)));
                // Off that route a crop's cells blit under SOURCE_OVER and COPY, a FillGeometry of the rect included (VM DDI of r30
                // 42636's skewed CLAMP x MIRROR crop filling a rect geometry: the cells, then the extension's alpha blit through
                // the atlas row times 512, every bit, and no draw for the fill).
                let blit = !call && matches!(blend_of(self.state.blend), Blend::SourceOver | Blend::Copy);
                let outer = brush::RECT_CALL.with(|c| c.replace(rect_call));
                // An ANISOTROPIC brush's sample is always its quad, at any opacity, which the alpha blit then applies.
                let aniso = matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 4, .. });
                let pb = self.image_brush_for_draw_as(brush, d, false, true, quad).map(|mut pb| {
                    pb.brush.keep_fill_quad(hq || aniso || copy_quad || whole && (call || !shader));
                    if let (true, crate::brush::Brush::Bitmap { shader_draw, cell: Some(_), .. }) = (blit, &mut pb.brush) { *shader_draw = false; }
                    // A CUBIC crop's rect geometry is a redirected fill too: one brush, so Direct2D collapses the graph's transform
                    // and the fill samples the cells through the redirect's row, phased off it, not the kept quad's adjugate (VM
                    // captures of r30 42466's CUBIC MIRROR x CLAMP crop filling a 48x24 rect geometry: the extension's geometry op
                    // with only the row; its cells equal ours texel for texel, the row bit for bit; 4 px to 0, and 47 with a
                    // FillRectangle of the brush before it; inside its opacity-brush layer too, its cells at x 117).
                    if !call && brush.crop.is_some() && matches!(pb.brush, crate::brush::Brush::Bitmap { interpolation: 2, .. }) { pb.brush.keep_cell_quad(false); }
                    pb
                });
                brush::RECT_CALL.with(|c| c.set(outer));
                pb
            }
            _ => None,
        };
        // An image brush whose per-draw realization native cannot place (a degenerate/huge brush
        // transform) paints nothing, as in FillOpacityMask — VM-probed: a 3.4e38-matrix effect image
        // brush voids here too. `image_brush_for_draw` returns `None` for it, which for an image brush
        // means void, not the creation-brush fallback a non-image (solid/gradient/bitmap) brush takes.
        if brush.image.is_some() && per_draw.is_none() {
            return;
        }
        let brush = per_draw.as_ref().unwrap_or(brush);
        // A rotated/skewed transform turns the rectangle into a quad, not the axis-aligned bbox. So does a
        // rect with a device corner past |524287|: native's
        // `FillAxisAlignedAntiAliasedRectangle_Cutout` and the aliased `CSmallRegionFillTessellator` both
        // leave the rect fast path for native's non-overlapping-rectangles slow path, which fills a rectangle shape
        // shape through `FillShapeData` and its `ClipWithRect` (r13 18547: a 3.4e38 corner draws nothing).
        // The shape streams its corners through the transform sink in f32 and sets the alternate fill
        // mode; the strip clip's f32 crossings then decide how a huge rotated rect lands (a 1e9-wide
        // diagonal DrawLine's clipped figure covers nothing, r24 29432). The general rasterizer takes the
        // corners as they are, without the rect special case's 16.8 rounding.
        // A NaN device corner (a NaN transform term) takes the same geometry path, whose sink voids the
        // fill, as the solid fill does (r15 20489: `[1e6, 0, 0, 1e6, NaN, …]` draws nothing).
        // A CUBIC bitmap brush is not one of the rect special case's brushes either: native fills the rect as geometry,
        // whose edge snapping counts an eighth the rect path's doesn't (sc239/sc240: a top edge at 5.564 covers 3/8,
        // not the rect path's 4/8; r27 32321's image-rect fill).
        // Nor is the LINEAR image brush a DrawImage fills its image rectangle with: its pixel shader samples the bitmap
        // through the fitted plane and stores the bilinear truncated, where the rect case's blit rounds (r27 32839).
        let cubic = (matches!(&brush.brush, Brush::Bitmap { interpolation: 2, .. }) || self.crop_fill && matches!(&brush.brush, Brush::Bitmap { interpolation: 1, .. })
            // A MULTI_SAMPLE_LINEAR brush drawn from an intermediate's atlas (an effect image brush) is not the rect special
            // case either: its rect goes to the geometry draw with exact corners (VM DDI of r30 42023's MSL Affine2D brush rect:
            // the extension's draw, its top edge at 24.81324 covering one eighth of row 24 where the 1/256 snap's tie covers
            // two; 14 px to 0).
            || matches!(&brush.brush, Brush::Bitmap { interpolation: 3, bitmap, texture_size, .. } if *texture_size != [bitmap.width, bitmap.height]))
            && self.target.as_ref().is_some_and(|t| !crate::float::is_highp(t.desc.format));
        // A quarter turn keeps the rect axis-aligned in device space (see `fill_rect_under`).
        let rotated = (m[1] != 0.0 || m[2] != 0.0) && !(m[0] == 0.0 && m[3] == 0.0);
        // Nor is an aliased radial gradient: d2d1's aliased rectangle fast path on WARP takes solid, gradient-ramp and bitmap
        // brushes only and hands any other to the slow path's geometry, as a rotated rect (r8 9948: an aliased radial rect's
        // left edge at 5.5014 leaves column 5 uncovered where the fast path's 24.8 snap covers it; VM probes g3c/e948 under
        // SOURCE_OVER and COPY, a solid brush still covering it).
        let aliased_radial = self.state.aa == 1 && matches!(&brush.brush, Brush::Radial { .. });
        if cubic || rotated || aliased_radial || [lo[0], lo[1], hi[0], hi[1]].iter().any(|v| !(v.abs() <= 524287.0)) {
            let q = [[rect[0], rect[1]], [rect[2], rect[1]], [rect[2], rect[3]], [rect[0], rect[3]]].map(|p| transform_mesh_point(&m, p[0], p[1]));
            let aa = aa_of(self.state.aa);
            // The aliased rotated/skewed rect fills through WARP's aliased edge walk (see `fill_rectangle`).
            let warp28 = aa == crate::pixels::Aa::Aliased && (rotated || aliased_radial);
            let clip = self.raster_clip();
            let slot = self.target.as_ref().map(|t| brush::fill_bounds(&[q.to_vec()], t.desc.width, t.desc.height)).map_or([0; 2], |b| self.aniso_slot(&brush.brush, b));
            brush::ANISO_SLOT.with(|c| c.set(slot));
            if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                brush::fill_geometry_cov(buf, &[q.to_vec()], false, aa, &brush.brush, blend, warp28, false, clip, false, None);
            }
            brush::ANISO_SLOT.with(|c| c.set([0; 2]));
            return;
        }
        // An ANISOTROPIC rect below full opacity, or antialiased with a fractional edge, draws through the frame's atlas at
        // its next slot (`brush::fill_rect`'s frame), over its clipped whole-pixel quad.
        // Inside a layer the fill draws into its sub-target ([`brush::ANISO_LAYER`]).
        let layer = self.layer_px();
        let slot = match (&brush.brush, &self.target) {
            (Brush::Bitmap { interpolation: 4, opacity, .. }, Some(t)) if aniso_cell_fill(&brush.brush) || matches!(brush.brush, Brush::Bitmap { cell: None, .. }) => {
                let r = [lo[0].max(0.0), lo[1].max(0.0), hi[0].min(t.desc.width as f32), hi[1].min(t.desc.height as f32)];
                let r = match layer { Some(l) => [r[0].max(l[0] as f32), r[1].max(l[1] as f32), r[2].min(l[2] as f32), r[3].min(l[3] as f32)], None => r };
                let q = [r[0].floor(), r[1].floor(), r[2].ceil(), r[3].ceil()];
                if *opacity < 1.0 || (self.state.aa != 1 && r.iter().any(|v| v.fract() != 0.0)) { self.aniso_slot(&brush.brush, q) } else { [0; 2] }
            }
            _ => [0; 2],
        };
        brush::ANISO_SLOT.with(|c| c.set(slot));
        brush::IMAGE_FILL.with(|c| c.set(staged_graph));
        brush::ANISO_LAYER.with(|c| c.set(layer));
        // An aliased one draws straight from its pass at a fractional edge too (VM DDI of r30 42330).
        brush::HQ_DIRECT.with(|c| c.set(call && (self.state.aa == 1 || [lo[0], lo[1], hi[0], hi[1]].iter().all(|v| v.fract() == 0.0))));
        let ignore_alpha = self.ignore_alpha_layer();
        if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
            // A float (HDR) target samples the *same* 8-bit gradient ramp with full-precision f32
            // bilinear and composites in f32 (`crate::float`, oracle `hdr-11`), rather than the BGRA8
            // UNORM8 path. (Radial/bitmap brushes to a float target reuse the same entry; only the
            // linear gradient has a captured scene.)
            if crate::float::is_highp(buf.desc.format) {
                crate::float::fill_rect_brush_f(buf, [lo[0], lo[1], hi[0], hi[1]], &brush.brush, blend);
            } else {
                if blend == Blend::Copy && self.state.aa != 1 && ignore_alpha && matches!(brush.brush, crate::brush::Brush::Linear { .. } | crate::brush::Brush::Radial { .. }) {
                    brush::fill_rect_gradient_ignore_alpha(buf, [lo[0], lo[1], hi[0], hi[1]], &brush.brush);
                } else {
                    let outer = brush::RECT_CALL.with(|c| c.replace(call));
                    brush::fill_rect(buf, [lo[0], lo[1], hi[0], hi[1]], &brush.brush, blend, aa_of(self.state.aa));
                    brush::RECT_CALL.with(|c| c.set(outer));
                }
            }
        }
        brush::ANISO_SLOT.with(|c| c.set([0; 2]));
        brush::IMAGE_FILL.with(|c| c.set(false));
        brush::ANISO_LAYER.with(|c| c.set(None));
        brush::HQ_DIRECT.with(|c| c.set(false));
    }

    /// `DrawLine` with a solid brush. See [`Self::line_rect`]: a line without a stroke style (or one the
    /// rectangle widening accepts) fills a rectangle under the line's own matrix; otherwise it strokes
    /// the one-segment line.
    pub fn draw_line(&mut self, p0: [f32; 2], p1: [f32; 2], brush: &SolidColorBrush, width: f32, style: Option<&crate::geometry::StrokeStyle>) {
        let _a = self.api(64 + 24, 0, Some(crate::batch::Prim::Fill));
        // A command list keeps the line and widens it at playback, under the playback transform.
        if self.recording.is_some() {
            if self.ready_to_draw() && self.check_domain(brush.domain) {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::Line { state, dpi, p0, p1, width, style: style.cloned(), color: brush.color, opacity: brush.opacity });
            }
            return;
        }
        {
            if let Some((rect, m)) = self.line_rect(p0, p1, width, style) {
                if self.ready_to_draw() && self.check_domain(brush.domain) && rect.iter().all(|v| v.is_finite()) {
                    self.fill_rect_under(rect, brush, m);
                }
                return;
            }
        }
        self.draw_geometry(&line_geometry(p0, p1), brush, width, style.unwrap_or(&crate::geometry::StrokeStyle::default()));
    }

    /// `DrawLine` with a gradient or bitmap/image brush (see [`Self::draw_line`]).
    pub fn draw_line_brush(&mut self, p0: [f32; 2], p1: [f32; 2], brush: &PixelBrush, width: f32, style: Option<&crate::geometry::StrokeStyle>) {
        let _a = self.api(64 + brush.batch, 0, Some(brush.queued()));
        if self.recording.is_some() {
            if self.ready_to_draw() && self.check_brush(brush) {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::LineBrush { state, dpi, p0, p1, width, style: style.cloned(), brush: brush.clone() });
            }
            return;
        }
        {
            if let Some((rect, m)) = self.line_rect(p0, p1, width, style) {
                if self.ready_to_draw() && self.check_brush(brush) && rect.iter().all(|v| v.is_finite()) {
                    self.fill_rect_brush_under(rect, brush, m, false);
                }
                return;
            }
        }
        self.draw_geometry_brush(&line_geometry(p0, p1), brush, width, style.unwrap_or(&crate::geometry::StrokeStyle::default()));
    }

    /// The rectangle `DrawLine` fills and the device matrix it fills it under, or `None` when the line
    /// strokes as a geometry. A line is widened to the rectangle `[0, -w/2, length, w/2]` whose x axis the
    /// matrix maps along the line from `p0` — all in f32, so a far endpoint's rounding moves where the
    /// line ends (a line from x=1e9 to 30.5 runs to 0, r23 28137). With no stroke style that is always the
    /// route. With one, it is taken when the line is at most a device pixel wide (or a hairline) and not
    /// dashed, or when both caps are flat or square, it is not dashed, and a fixed-width stroke has equal
    /// DPIs. A square cap (or any non-flat cap on a line at most a pixel wide) extends that end by w/2.
    fn line_rect(&self, p0: [f32; 2], p1: [f32; 2], width: f32, style: Option<&crate::geometry::StrokeStyle>) -> Option<([f32; 4], Mat)> {
        use crate::geometry::stroke::{Cap, TransformType};
        let a = self.device_transform().map(|v| v as f32);
        let (dpi_x, dpi_y) = if self.state.unit == 1 { (96.0, 96.0) } else { self.dpi };
        let wabs = width.abs();
        let tt = style.map_or(TransformType::Normal, |s| s.transform_type);
        if let Some(s) = style {
            let dashed = !s.dashes.is_empty();
            let mut thin = false;
            if a[0] == a[3] && a[1] == -a[2] && dpi_x == dpi_y {
                let scale = (a[2] * a[2] + a[0] * a[0]).sqrt();
                thin = match tt {
                    TransformType::Normal => wabs * scale <= 1.0,
                    TransformType::Fixed => dpi_x / 96.0 * wabs <= 1.0,
                    TransformType::Hairline => true,
                };
            }
            let squared = |c: Cap| matches!(c, Cap::Flat | Cap::Square);
            let fast = if thin { !dashed } else { squared(s.start_cap) && squared(s.end_cap) && !dashed && (tt != TransformType::Fixed || dpi_x == dpi_y) };
            if !fast {
                return None;
            }
        }
        let (mut dx, mut dy) = (p1[0] - p0[0], p1[1] - p0[1]);
        let (mut ox, mut oy) = (p0[0], p0[1]);
        let w = match tt {
            TransformType::Normal => wabs,
            TransformType::Fixed => wabs * dpi_x / 96.0,
            TransformType::Hairline => 1.0,
        };
        if tt != TransformType::Normal {
            // A fixed-width or hairline line widens in device space.
            (dx, dy) = (a[0] * dx + a[2] * dy, dy * a[3] + a[1] * dx);
            (ox, oy) = ((p0[1] * a[2] + p0[0] * a[0]) + a[4], (p0[1] * a[3] + p0[0] * a[1]) + a[5]);
        }
        let len = (dy * dy + dx * dx).sqrt();
        let inv = 1.0 / len;
        let (mut ux, mut uy) = (inv * dx, inv * dy);
        let mut right = len;
        if let Some(s) = style {
            if len * len < 0.000025 {
                (ux, uy) = (1.0, 0.0);
            }
            let ext = |c: Cap| c == Cap::Square || (c != Cap::Flat && w <= 1.0);
            if ext(s.start_cap) {
                ox -= ux * w * 0.5;
                oy -= uy * w * 0.5;
                right = len + w * 0.5;
            }
            if ext(s.end_cap) {
                right += w * 0.5;
            }
        }
        let rect = [0.0, w * -0.5, right, w * 0.5];
        let m: [f32; 6] = if tt != TransformType::Normal {
            [ux, uy, -uy, ux, ox, oy]
        } else {
            let nuy = -uy;
            [
                uy * a[2] + a[0] * ux,
                uy * a[3] + a[1] * ux,
                a[2] * ux + a[0] * nuy,
                a[1] * nuy + a[3] * ux,
                (ox * a[0] + a[2] * oy) + a[4],
                (a[1] * ox + oy * a[3]) + a[5],
            ]
        };
        Some((rect, m.map(|v| v as f64)))
    }

    /// `FillGeometry` for a retained geometry (phase 1C). Flattens curves the way native fills do —
    /// the MIL `CMILBezier` cracker on 28.4 device coordinates (`CFigureData::SendToD2DSinkInternal`),
    /// not the float query flattener — then feeds the exact device-space polyline to the rasterizer.
    pub fn fill_geometry(&mut self, geom: &crate::geometry::Geometry, brush: &SolidColorBrush) {
        let _a = self.api(128 + 24, 0, Some(crate::batch::Prim::Fill));
        if !self.ready_to_draw() || !self.check_domain(brush.domain) {
            return;
        }
        // A command list records the geometry as it is, a non-finite one too (its print fails on it, its playback voids
        // it here).
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::FillGeom { state, dpi, geom: geom.clone(), color: brush.color, opacity: brush.opacity });
            return;
        }
        if geom.fill_nonfinite_void() {
            return; // native's geometry sink voids a path with ANY non-finite point (fuzz r11 16347)
        }
        let (src, src_f, aa, blend, m) =
            (brush.premul(), brush.premul_f(), self.state.aa, self.state.blend, self.device_transform());
        // A singular (det 0) device transform maps the plane onto a line. Under COPY the fill draws nothing
        // (fuzz r12 17584: an inverted/−3.4e38 rect under a det-0 transform keeps the backdrop native
        // keeps). Any other per-primitive fill streams its f32-mapped points into the 28.4 rasterizer like
        // any shape, where the rounding leaves a sliver along the line that draws (r26 31024, 31575).
        let singular = m[0] * m[3] - m[1] * m[2] == 0.0;
        let dm: crate::geometry::Matrix =
            [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, m[4] as f32, m[5] as f32];
        let winding = geom.fill_mode() == crate::geometry::FillMode::Winding;
        // An aliased fill of anything but a rect is a WARP geometry draw: `CreateGeometryGeneratorFromShape`
        // hands the outline to WARP's geometry sink and WARP's own aliased edge walk
        // rasterizes it (no triangles; 9711). Rect geometries take FillPath's rectangle path instead, unless a
        // rotation or skew term leaves them no rectangle path (r26 31156), as for FillRectangle. Under a
        // singular transform the outline collapses onto a line, and the edge walk still lights the pixel
        // centres its snapped edges pass through (26191).
        if aa == 1 && (!matches!(geom, crate::geometry::Geometry::Rect(_)) || dm[1] != 0.0 || dm[2] != 0.0) {
            let figures = geom.flatten_fill(&dm).into_iter().filter(|p| p.filled).map(|p| p.pts).collect();
            self.raster(RasterCmd::FillPolys { figures, winding, src, src_f, aa, blend, geometry: true, warp28: true });
            return;
        }
        if singular && blend == 1 {
            return;
        }
        // The rest go through native's 28.4 edge list (`CHwRasterizer`); the finer 26.6 grid is only
        // `DrawInk`'s AsGeometry path.
        // Every edge keeps its exact device position: an anti-aliased fill samples the unsnapped outline,
        // whatever the rect's orientation (VM probes: edges a few hundredths either side of a sample centre,
        // in all four inversions, at unit and fractional scale). Huge fills are strip-clipped inside
        // flatten_fill (d5e4393), so no inline clip_huge here.
        let figures: Vec<Vec<[f32; 2]>> = geom
            .flatten_fill_on(&dm, self.copy_target())
            .into_iter()
            .filter(|p| p.filled)
            .map(|p| p.pts)
            .collect();
        // A rectangle geometry under an axis-aligned transform, its ±0.5-inflated device corners within |524287|, fills
        // through the rectangle path FillRectangle takes, its fringe composited with that path's once-rounded
        // source-over (r8 9477: 237 where the output merger's form gives 236). Past the box it fills as geometry
        // (hugeclip-copy-fill), and so does any other shape (r26 31009, r27 32616).
        let rect_path = match geom {
            crate::geometry::Geometry::Rect(r) if dm[1] == 0.0 && dm[2] == 0.0 => {
                let (x0, x1, y0, y1) = (r[0] * dm[0] + dm[4], r[2] * dm[0] + dm[4], r[1] * dm[3] + dm[5], r[3] * dm[3] + dm[5]);
                [x0.min(x1) - 0.5, y0.min(y1) - 0.5, x0.max(x1) + 0.5, y0.max(y1) + 0.5].iter().all(|v| v.abs() <= 524287.0)
            }
            _ => false,
        };
        self.raster(RasterCmd::FillPolys { figures, winding, src, src_f, aa, blend, geometry: !rect_path, warp28: false });
    }

    /// `DrawGeometry` (phase 1C): widen the geometry into stroke fill pieces (device space) and
    /// rasterize them under nonzero winding, as native unions `CWidener`'s pieces. Axis-aligned
    /// stroke rectangles are byte-exact; cap/join/dash shapes are geometrically faithful (see
    /// `geometry::stroke`), and sloped-edge coverage carries the 1B rasterizer residual.
    pub fn draw_geometry(
        &mut self,
        geom: &crate::geometry::Geometry,
        brush: &SolidColorBrush,
        width: f32,
        style: &crate::geometry::StrokeStyle,
    ) {
        let _a = self.api(144 + 24, 0, Some(crate::batch::Prim::Fill));
        // A rectangle geometry's shape holds its rect in order, and the target strokes that shape as
        // `DrawRectangle` does. A recording keeps the geometry stroke, which replays through here.
        match geom {
            crate::geometry::Geometry::Rect(r) if self.recording.is_none() => self.draw_rectangle(*r, brush, width, style),
            _ => self.draw_geometry_impl(geom, brush, width, style, true),
        }
    }

    /// [`Self::draw_geometry`]; `warp` = false is `DrawRectangle`'s small-region rect fill (see
    /// [`Self::draw_rectangle`]), whose aliased coverage is the plain scan, not WARP's 28.4 rasterizer.
    fn draw_geometry_impl(
        &mut self,
        geom: &crate::geometry::Geometry,
        brush: &SolidColorBrush,
        width: f32,
        style: &crate::geometry::StrokeStyle,
        warp: bool,
    ) {
        if !self.ready_to_draw() || !self.check_domain(brush.domain) {
            return;
        }
        // A non-finite STROKE is NOT blanket-voided like a fill: native widens per figure (degenerating
        // non-finite controls to their endpoint) and only voids the whole DrawGeometry on an edge-list
        // overflow or a pen BAD_NUMBER tangent — both handled inside `widen_inner`.
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::StrokeGeom { state, dpi, geom: geom.clone(), color: brush.color, opacity: brush.opacity, width, style: style.clone(), call: false });
            return;
        }
        let (src, src_f, aa, blend, m) =
            (brush.premul(), brush.premul_f(), self.state.aa, self.state.blend, self.device_transform());
        let dm: crate::geometry::Matrix =
            [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, m[4] as f32, m[5] as f32];
        let dpi_scale = [self.dpi.0 / 96.0, self.dpi.1 / 96.0];
        // Aliased strokes reach WARP's own geometry rasterizer (`RasterizeGeometry`, not triangles): d2d1
        // hands WARP the widened outline's float vertices (no 1/64 grid snap: that put 9 of aastroke-01's
        // 47 traced vertices a 28.4 unit off), converted as every geometry fill ([`Target::fill_warp28`]).
        let figures = geom.widen_scaled(width, style, &dm, dpi_scale, crate::geometry::DEFAULT_TOLERANCE, 16.0, self.copy_target(), self.target_size());
        self.raster(RasterCmd::FillPolys { figures, winding: true, src, src_f, aa, blend, geometry: true, warp28: aa == 1 && warp });
    }

    /// `DrawRectangle`. d2d1's fast aliased-rect path strokes an
    /// ALIASED rect as `FillRectangles` over the fast axis-aligned-rectangle widen when
    /// the style allows it, never through WARP's geometry rasterizer (fuzz 14666, 18370). One outset
    /// rect takes the rect fast path (7161: the bitmap-brush sampler); the 8 border cells go to
    /// the fast aliased-rectangles path, which sends any count ≠ 1 to
    /// `FillTessellation(ALIASED, CSmallRegionFillTessellator)`: the plain aliased scan of the cells'
    /// union (= the widened outline) with the gradient pixel shader. Without the fast widen it is the
    /// geometry stroke. `DrawGeometry` of a rectangle geometry takes this same stroke: the geometry's
    /// shape keeps its rect in order (9584).
    /// Per-primitive, a WARP device takes the same fast widen (it never uses the dedicated rectangle-stroke
    /// tessellator): one outset rect fills through the rectangle path, and the 8 cells are filled as one
    /// shape of rectangle figures, even-odd. Under COPY that shape goes through the trapezoid edge walk,
    /// whose bands depend on the cells' edges (the inner cell edge ends at `bottom − w/2`, an off-target
    /// side keeps its own 1-pixel pair), not on the pen frame's.
    /// A recording keeps the stroke of the rectangle geometry, which a print converts as native's does and a replay
    /// strokes through here ([`Self::draw_geometry`]).
    pub fn draw_rectangle(&mut self, rect: [f32; 4], brush: &SolidColorBrush, width: f32, style: &crate::geometry::StrokeStyle) {
        let _a = self.api(64 + 24, 0, Some(crate::batch::Prim::Fill));
        let rect = normalized_rect(rect);
        let g = crate::geometry::Geometry::Rect(rect);
        if self.recording.is_some() {
            if self.ready_to_draw() && self.check_domain(brush.domain) {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::StrokeGeom { state, dpi, geom: g, color: brush.color, opacity: brush.opacity, width, style: style.clone(), call: true });
            }
            return;
        }
        match self.fast_rect_stroke(rect, width, style) {
            Some(rects) if rects.len() == 1 => self.fill_rectangle(rects[0], brush),
            Some(rects) if self.state.aa != 1 => self.fill_geometry(&rect_cells(rects), brush),
            Some(_) => self.draw_geometry_impl(&g, brush, width, style, false),
            None => self.draw_geometry_impl(&g, brush, width, style, true),
        }
    }

    /// [`Self::draw_rectangle`] with a gradient/bitmap/image brush.
    pub fn draw_rectangle_brush(&mut self, rect: [f32; 4], brush: &PixelBrush, width: f32, style: &crate::geometry::StrokeStyle) {
        let _a = self.api(64 + brush.batch, 0, Some(brush.queued()));
        let rect = normalized_rect(rect);
        let g = crate::geometry::Geometry::Rect(rect);
        if self.recording.is_some() {
            if self.ready_to_draw() && self.check_brush(brush) {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::StrokeGeomBrush { state, dpi, geom: g, brush: brush.clone(), width, style: style.clone(), call: true });
            }
            return;
        }
        match self.fast_rect_stroke(rect, width, style) {
            Some(rects) if rects.len() == 1 => self.fill_rectangle_brush(rects[0], brush),
            Some(rects) if self.state.aa != 1 => self.fill_geometry_brush(&rect_cells(rects), brush),
            Some(rects) => self.draw_geometry_brush_impl(&g, brush, width, style, Some(&rects)),
            None => self.draw_geometry_brush_impl(&g, brush, width, style, None),
        }
    }

    /// The rects native's fast rectangle stroke fills for a `DrawRectangle` (its rect already
    /// [`normalized_rect`]), or `None` when it falls
    /// back to the geometry stroke. The style must pass the fast-widen eligibility test:
    /// solid, MITER or MITER_OR_BEVEL join, miter limit ≥ √2, NORMAL transform type.
    /// A stroke wider than the rect (or an inverted rect) is one outset rect; else the 8 border
    /// cells, each normalised `right = maxps(left, right)`, `bottom = maxps(top, bottom)`.
    fn fast_rect_stroke(&self, [l, t, r, b]: [f32; 4], width: f32, style: &crate::geometry::StrokeStyle) -> Option<Vec<[f32; 4]>> {
        use crate::geometry::stroke::{Join, TransformType};
        let widenable = style.dashes.is_empty()
            && matches!(style.join, Join::Miter | Join::MiterOrBevel)
            && style.miter_limit >= std::f32::consts::SQRT_2
            && style.transform_type == TransformType::Normal;
        if !widenable {
            return None;
        }
        let w = width.abs();
        let h = w * 0.5;
        if w > r - l || w > b - t {
            return Some(vec![[l - h, t - h, r + h, b + h]]);
        }
        let maxps = |a: f32, b: f32| if a > b { a } else { b };
        let cells = [
            [l - h, t - h, l + h, t + h], [l + h, t - h, r - h, t + h], [r - h, t - h, r + h, t + h],
            [l - h, t + h, l + h, b - h], [r - h, t + h, r + h, b - h],
            [l - h, b - h, l + h, b + h], [l + h, b - h, r - h, b + h], [r - h, b - h, r + h, b + h],
        ];
        Some(cells.iter().map(|&[l, t, r, b]| [l, t, maxps(l, r), maxps(t, b)]).collect())
    }

    /// `DrawImage(commandList)` under a `D2D1_COMPOSITE_MODE`. The list must
    /// be closed. SOURCE_OVER (0) replays each primitive directly into the target with the blend it
    /// was recorded under, so replay ≡ direct. Every other mode composites the list **as a unit**:
    /// native wraps it in a slow-path command list (realizes the content into an intermediate)
    /// then composites that image with the mode. We mirror that — realize the list into a transparent
    /// intermediate, then blend it over the whole target with `layer::composite`. Where the source is
    /// transparent (outside the list's content) the over/dest-over/dest-out/atop/xor/plus modes are a
    /// no-op on dst, while the in/out/copy/dest-atop modes zero dst — the "unbounded" effect. Native's
    /// BOUNDED_SOURCE_COPY bounds the copy to the DrawImage `imageRectangle`; with none supplied (the
    /// only form the harness can record) native copies over the whole target, so it equals SOURCE_COPY
    /// here (the fast image-draw path, SOURCE_COPY over the target rect).
    pub fn draw_image(&mut self, list: &CommandList, offset: [f32; 2], composite: u32) {
        self.draw_image_list(list, offset, None, 1, composite);
    }

    /// `DrawImage(commandList, offset, imageRectangle, interpolation, composite)`. The interpolation is only
    /// validated: Direct2D draws a command list at device resolution whatever the mode. The image rectangle (in the
    /// list's own space) is the part drawn, its top-left landing at `offset`: Direct2D clips the list's draws to
    /// `[offset, offset + rect size]` with the context's antialias mode.
    pub fn draw_image_list(&mut self, list: &CommandList, offset: [f32; 2], rect: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        let _a = self.api(64, 0, None);
        if !self.ready_to_draw() || !self.check_domain(list.domain()) {
            return;
        }
        if !list.is_closed() {
            self.process_new_error(WRONG_STATE);
            return;
        }
        // D2D1_INTERPOLATION_MODE runs 0..=5 and D2D1_COMPOSITE_MODE 0..=12: anything past them is an invalid
        // argument (fuzz 15010: composite 13 → 0x80070057), checked before the list is drawn.
        if !self.draw_image_args_ok(interpolation, composite) {
            return;
        }
        // The list is drawn under the effective transform `t` = the DIP `offset` less the image rectangle's
        // top-left, then the replay context's world transform. Each recorded primitive replays under
        // `record_world · t`, so a translated / scaled / rotated / skewed DrawImage(commandList) matches drawing
        // the recorded primitives directly under that transform (native's resolution-independent command list).
        // An inverted image rectangle is its min→max extent, its top-left at the offset (sc151: native places an
        // x-inverted rect at its smaller x; r27 32144).
        let rect = rect.map(|r| [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])]);
        let o = rect.map_or(offset, |r| [offset[0] - r[0], offset[1] - r[1]]);
        let t = crate::geometry::mat_mul(&[1.0, 0.0, 0.0, 1.0, o[0], o[1]], &self.state.transform);
        let clip = rect.map(|r| [offset[0], offset[1], offset[0] + (r[2] - r[0]), offset[1] + (r[3] - r[1])]);
        let cmds = list.0.borrow().cmds.clone();
        let w = self.state.transform;
        let axis_aligned = (w[1] == 0.0 && w[2] == 0.0) || (w[0] == 0.0 && w[3] == 0.0);
        // A list with an image rectangle is kept whole while recording: its clip applies where it is drawn.
        if self.recording.is_some() && rect.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::DrawImageList { state, dpi, list: list.clone(), offset, rect, composite });
            return;
        }
        // ponytail: a list flattened into an open recording does not carry its controls along.
        if self.recording.is_none() {
            self.play_controls(list);
        }
        let inline = composite == 0 && crate::command::inline_safe(&cmds) && (clip.is_none() || axis_aligned);
        let dev = self.inline_play_matrix(o);
        let dev = (!self.list_input).then_some((dev, [0.0; 4]));
        if let (true, Some(c)) = (inline, clip) {
            self.push_axis_aligned_clip(c, self.state.aa);
            self.replay_with(&cmds, t, self.dpi, dev);
            self.pop_axis_aligned_clip();
            return;
        }
        if inline {
            // SOURCE_OVER inlines a list the fast-path checker passes. While recording, append its draws
            // (their transforms composed with `t`) to the open list so a nested source-over DrawImage
            // flattens into the outer recording; otherwise replay them directly under `t`.
            if self.recording.is_some() {
                let (state, _) = self.rec_env();
                self.record(RecCmd::Nest { state, list: list.clone(), offset, len: cmds.len() });
                for c in &cmds {
                    let mut c = c.clone();
                    if let Some(s) = c.state_mut() {
                        s.transform = crate::geometry::mat_mul(&s.transform, &t);
                    }
                    self.record(c);
                }
                return;
            }
            self.replay_with(&cmds, t, self.dpi, dev);
            return;
        }
        // Non-SOURCE_OVER composites (and an unsafe list's SOURCE_OVER) as a unit. Recorded into an open list, keep it as a nested
        // DrawImageList replayed the same way; otherwise composite it now. [G6]
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::DrawImageList { state, dpi, list: list.clone(), offset, rect, composite });
            return;
        }
        self.slow_play = (!self.list_input).then_some(o);
        self.composite_cmds(&cmds, t, self.dpi, composite, clip);
        self.slow_play = None;
    }

    /// Realize a recorded command stream into a transparent target-sized intermediate under transform
    /// `t`, then blend it over the bound target as a unit under `composite` — native's
    /// DrawImage(commandList) slow path. A command list is an infinite image, so (like cmdlist-11) even
    /// BOUNDED_SOURCE_COPY copies over the whole target. Shared by `draw_image` and command-list replay.
    ///
    /// `clip` is an image rectangle's place (DIPs, world space). Direct2D draws the cropped list one of two ways:
    /// - a list it can inline under an axis-aligned transform renders clipped to it with the context's antialias mode;
    /// - otherwise it fills the rectangle with the rendered list as an image brush, at the rasteriser's coverage.
    ///   SOURCE_OVER, PLUS and BOUNDED_SOURCE_COPY fill the target directly (blend SOURCE_OVER, ADD, COPY). The
    ///   other modes fill a transparent intermediate and composite that over the whole target.
    fn composite_cmds(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32), composite: u32, clip: Option<[f32; 4]>) {
        let slow_play = self.slow_play.take();
        // At a non-finite DPI (a SetDpi(inf, 96)) the list can't be placed: the draw leaves the target as it is, except that
        // SOURCE_COPY clears it (sc92: every mode at dpi inf; r24 29514). A non-finite world transform or offset still
        // composites the empty image (recap-a 634, r11 16410, r16 21569, r19 24529 clear under the IN modes).
        if self.get_unit_mode() == 0 && !(self.dpi.0.is_finite() && self.dpi.1.is_finite()) {
            if composite == 10 {
                self.composite_empty(10);
            }
            return;
        }
        // BOUNDED_SOURCE_COPY(11) of a command list is a whole-target SOURCE_COPY; under a rotation/shear
        // The fast image-draw path bails and DrawImage's textured rect copies the list over the target, as
        // long as its content reaches it (cl11rot-*, r7 8465). And an image with NO drawable content
        // copies nothing: SOURCE_COPY of an empty realized image leaves the backdrop, it does not clear
        // (fuzz 9171, a NaN-radius primitive). Otherwise it clears the whole target + the content (fuzz
        // 34, VM cl11-small-int/frac/span, byte-exact).
        // The fast image-draw path takes a translation-only transform whose device position lies within 1/32
        // of a whole pixel and draws the list there RoundSat'd to that pixel, for every mode it is tried
        // with (all but SOURCE_OVER, which inlines the list): 9-corpus seed 539's SOURCE_IN at
        // (−3.027, 23.002) puts a rect edge on 23.5, aliased-covered; cloff-* probes. BOUNDED_SOURCE_COPY
        // then copies over the whole clip whatever the list holds (bounded-copy probes: content outside
        // the target still clears it). Otherwise the slow path copies only when the list's content
        // bounds reach the target, transparent content included (fuzz r4 5501; r1 80 keeps the backdrop
        // for content wholly outside).
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpi.0 / 96.0, dpi.1 / 96.0) } else { (1.0, 1.0) };
        let fast = t[..4] == [1.0, 0.0, 0.0, 1.0] && fast_whole(t[4] * sx) && fast_whole(t[5] * sy);
        if fast && (t[4].is_nan() || t[5].is_nan()) && !matches!(composite, 10 | 11) {
            return; // see `fast_whole`
        }
        // ponytail: off dpi 96 the snapped DIP translation n/scale is inexact in f32 (~1e-7 px), a
        // device-space replay origin if an edge ever lands on that sub-ulp.
        let rt = if fast { [t[0], t[1], t[2], t[3], (t[4] * sx).round() / sx, (t[5] * sy).round() / sy] } else { t };
        let w = self.state.transform;
        let clipped = clip.is_some() && !matches!(composite, 0 | 9 | 11) && ((w[1] == 0.0 && w[2] == 0.0) || (w[0] == 0.0 && w[3] == 0.0)) && crate::command::inline_safe(cmds);
        // The image brush a fill draws with renders the list over the fill's rounded device rect only: one that
        // covers no pixel renders nothing (r23 28478: a Flood in the list never reaches its intermediate check).
        let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |b| (b.desc.width as f32, b.desc.height as f32));
        let region = clip.filter(|_| !clipped).map(|c| {
            let d = self.device_clip_rect(c);
            [d[0].floor().max(0.0), d[1].floor().max(0.0), d[2].ceil().min(tw), d[3].ceil().min(th)]
        });
        let unseen = region.is_some_and(|p| !(p[0] < p[2] && p[1] < p[3]));
        if unseen && matches!(composite, 0 | 9 | 11) {
            return;
        }
        // Drawn through its intermediate over its bounds, a list whose measured bounds miss the target plays nothing, so a
        // draw in it latches nothing, under a composite transparent black leaves the target alone (VM probes: a failing
        // HIGH_QUALITY_CUBIC image-brush stroke in a list beside a DESTINATION_OVER bitmap leaves EndDraw S_OK when both
        // lie off the target, a NaN stroke's bounds counting for nothing, and fails when either reaches it; r47 47964).
        // ponytail: a list holding a layer (at any depth) always plays: a layer can paint its own bounds (IGNORE_ALPHA,
        // INITIALIZE_FROM_BACKGROUND), which the measured bounds leave out (r24 29848: an IGNORE_ALPHA layer's empty area
        // composited PLUS).
        if clip.is_none() && !transparent_black_affects_output(composite) && !holds_layer(cmds) && self.cmds_reach_target(cmds, rt, dpi) == Some(false) {
            return;
        }
        let Some(saved) = ({ self.flush_deferred(); self.target.take() }) else { return };
        let mut inter = saved.clone();
        inter.data.fill(0);
        self.flush_deferred();
        self.target = Some(inter);
        let (error, tags) = (self.error, self.state.tags);
        match (clipped, clip, region) {
            (true, Some(c), _) => self.push_axis_aligned_clip(c, self.state.aa),
            (_, _, Some(p)) if !unseen => {
                let (t, u) = (self.state.transform, self.state.unit);
                (self.state.transform, self.state.unit) = ([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1);
                self.push_axis_aligned_clip(p, 1);
                (self.state.transform, self.state.unit) = (t, u);
            }
            _ => {}
        }
        // Off the fast path Direct2D renders the list into an intermediate over its own bounds, rounded out to whole
        // device pixels, so content past them never reaches the composite (r21 26088: a degenerate rounded rect's stroke
        // sliver above its widened bounds, cleared by the SOURCE_COPY).
        // ponytail: only a list of plain fills, strokes and DrawBitmaps, whose bounds `cmds_rects` measures as native does
        // (a skewed DrawBitmap's list bounded at its dest's box: VM, the playback matrix moves to that box's corner, e522
        // probe 9552251); layers, clips, other images and text keep the unbounded intermediate (their measured bounds run
        // short of native's: r24 29158).
        let plain = cmds.iter().all(|c| matches!(c, RecCmd::FillRect { .. } | RecCmd::FillPolys { .. } | RecCmd::FillGeom { .. }
            | RecCmd::StrokeGeom { .. } | RecCmd::FillRectBrush { .. } | RecCmd::FillGeomBrush { .. } | RecCmd::StrokeGeomBrush { .. }
            | RecCmd::Line { .. } | RecCmd::LineBrush { .. } | RecCmd::DrawBitmap { .. } | RecCmd::Nest { .. }));
        let bounds = if fast || !plain { None } else {
            let mut rects = Vec::new();
            self.cmds_rects(cmds, rt, dpi, &mut rects);
            rects.iter().filter(|q| !q.iter().any(|v| v.is_nan())).copied().reduce(|u, q| [u[0].min(q[0]), u[1].min(q[1]), u[2].max(q[2]), u[3].max(q[3])])
        };
        let bounds = bounds.map(|u| [u[0].floor().max(0.0), u[1].floor().max(0.0), u[2].ceil().min(tw), u[3].ceil().min(th)])
            .filter(|b| *b != [0.0, 0.0, tw, th]);
        // The list's intermediate takes a slot of the frame's atlas the size of those bounds, the target's when unbounded,
        // under every composite but SOURCE_COPY and BOUNDED_SOURCE_COPY (VM: an HQ cubic FOM's slot after a list of one
        // 30-wide fill drawn DESTINATION_OVER, SOURCE_OUT or PLUS is at x 30, after a SOURCE_COPY one at 0; after two
        // unbounded DESTINATION_OVER lists on a 128-wide target at 256). A list placed off to infinity draws nothing and
        // takes none. Nor does one drawn DESTINATION_OUT or DESTINATION_ATOP (VM DDI of r27 32203: after a DESTINATION_ATOP
        // list over the whole target, the next fill's quad at (0, 0) of the frame atlas; of a DESTINATION_OUT list played
        // inside another list, the next HQ DrawBitmap's placement at (0, 0)).
        if !matches!(composite, 0 | 5 | 7 | 10 | 11) && !unseen && rt.iter().all(|v| v.is_finite()) {
            // A list of layers, clips and other images takes its slot over its measured bounds too, cut by its layers, when they
            // can be measured (VM DDI of r27 32843: a list whose only visible draw is a 1x16 sliver at the target's edge, under
            // a layer of an off-target DEST_IN image, took a 1x16 slot, and the next ANISOTROPIC fill's quad sat at x 1).
            let mut rects = Vec::new();
            if !self.cmds_rects(cmds, rt, dpi, &mut rects) { rects.clear(); }
            let b = rects.iter().filter(|q| !q.iter().any(|v| v.is_nan())).copied().reduce(|u, q| [u[0].min(q[0]), u[1].min(q[1]), u[2].max(q[2]), u[3].max(q[3])])
                .map_or([0.0, 0.0, tw, th], |u| [u[0].floor().max(0.0), u[1].floor().max(0.0), u[2].ceil().min(tw), u[3].ceil().min(th)]);
            self.atlas_alloc((b[2] - b[0]) as i32, (b[3] - b[1]) as i32);
        }
        if let Some(b) = bounds.filter(|_| !unseen) {
            let (t, u) = (self.state.transform, self.state.unit);
            (self.state.transform, self.state.unit) = ([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1);
            self.push_axis_aligned_clip(b, 1);
            (self.state.transform, self.state.unit) = (t, u);
        }
        if !unseen {
            let as_image = core::mem::replace(&mut self.playing_as_image, true);
            // The list's own slow-path draws do not take slots of the frame's atlas (VM: the FOM's slot after two lists
            // each holding a slow-path DrawImage is the lists' two regions only).
            let frame_atlas = core::mem::take(&mut self.atlas);
            self.point_frame_shelf();
            let outer_list_set = self.list_set_depth.replace(self.replay_depth + 1);
            let outer_held = core::mem::take(&mut self.list_held);
            // Off the whole-pixel fast path the list plays through a playback matrix: SOURCE_OVER, PLUS and
            // BOUNDED_SOURCE_COPY fill with the list as an image brush, played through the inline matrix; the other modes
            // play it through the slow path's wrapper list into the bounded intermediate.
            // Its draws render into the frame atlas, so a triangle past the target is frustum-clipped at the atlas's edge,
            // 512 pixels from the intermediate's origin (VM DDI of r47 47079's list, an INITIALIZE_FROM_BACKGROUND layer
            // after a sprite batch: the sprites drawn at viewport 512 under a 96x96 scissor, a sprite past the target's
            // right edge set up whole, where direct playback clips it at the target).
            let origin = region.or(bounds.filter(|_| !matches!(composite, 0 | 9 | 11))).map_or([0.0; 2], |r| [r[0], r[1]]);
            let viewport = self.list_viewport.replace([origin[0], origin[1], origin[0] + 512.0, origin[1] + 512.0]);
            // The image brush renders the list over its measured bounds, in that intermediate's own pixels, at a whole-pixel
            // offset too: the world moves to their corner, so every draw's positions, planes and realizations are that frame's
            // (VM DDI of r47 47812's page, an unsafe list drawn SOURCE_OVER at offset 0: its HQ brush fill drawn into an
            // intermediate at the bounds' corner (0, 9), the placement's rect and quad in its pixels, 4 px ±1 in the target's).
            // A list holding a layer is not measured so (a layer can paint its own bounds), nor is one under a pushed layer.
            // ponytail: those, and a list whose bounds stay undecided, play at the target's origin.
            let corner = match slow_play {
                Some(_) if matches!(composite, 0 | 9 | 11) && !holds_layer(cmds) && self.stack.iter().all(|f| matches!(f, crate::layer::Frame::Clip { .. })) => self.list_corner(cmds, rt, dpi),
                _ => None,
            };
            match slow_play.filter(|_| !fast || corner.is_some()) {
                // The inline playback matrix, moved to the corner in device pixels (r47 47135's page at 120 dpi: an identity
                // world plays its effects at the identity, which the slow path's sandwich would leave 3 ulps off).
                Some(o) if corner.is_some() => {
                    let g = corner.unwrap_or_default();
                    let m = self.inline_play_matrix(o);
                    self.replay_framed(cmds, rt, dpi, [m[0], m[1], m[2], m[3], m[4] - g[0], m[5] - g[1]], [g[0], g[1], tw, th]);
                }
                Some(o) if matches!(composite, 0 | 9 | 11) => self.replay_with(cmds, rt, dpi, Some((self.inline_play_matrix(o), [0.0; 4]))),
                Some(o) => {
                    let r = bounds.unwrap_or([0.0; 4]);
                    let frame = bounds.unwrap_or([0.0, 0.0, tw, th]).map(|v| v as i32);
                    let outer = self.list_frame.replace(frame);
                    self.replay_with(cmds, rt, dpi, Some((self.slow_play_matrix(o, [r[0], r[1]]), r)));
                    self.list_frame = outer;
                }
                // A list the fast-path checker refuses for an INITIALIZE_FROM_BACKGROUND layer is drawn through the target's own
                // playback even at a whole-pixel offset: its draws take the inline playback matrix, at the target's origin when
                // its bounds are not framed (VM: r47 47782's page, such a layer and an HQ bitmap brush ink at 120 dpi, its brush
                // matrix through the playback's 0.99999994 world). ponytail: a list refused only for a nested non-SOURCE_OVER
                // DrawImage keeps the plain replay; our nested slow path under a playback matrix is not yet native's (r47
                // 47033, 47223, 47680, 47731, 47934, 47015 regress so).
                None if fast && matches!(composite, 0 | 9 | 11) && slow_play.is_some()
                    && cmds.iter().any(|c| matches!(c, RecCmd::PushLayer { layer_options, .. } if layer_options & 1 != 0)) => {
                    let o = slow_play.unwrap_or_default();
                    let o = [(o[0] * sx).round() / sx, (o[1] * sy).round() / sy];
                    // A measured list with an initialized geometric-mask layer uses its content
                    // corner as the intermediate frame. Image sources have their own frames.
                    let masked_init = cmds.iter().any(|c| matches!(c, RecCmd::PushLayer { layer_options, mask: Some(_), .. } if layer_options & 1 != 0));
                    let measured = cmds.iter().all(|c| match c {
                        RecCmd::Effect { .. } | RecCmd::DrawEffect { .. } | RecCmd::DrawImage { .. }
                        | RecCmd::DrawImageList { .. } | RecCmd::SpriteBatch { .. } => false,
                        RecCmd::FillRectBrush { brush, .. } | RecCmd::FillGeomBrush { brush, .. }
                        | RecCmd::StrokeGeomBrush { brush, .. } | RecCmd::LineBrush { brush, .. } => brush.image.is_none(),
                        _ => true,
                    });
                    if let Some(g) = (masked_init && measured).then(|| self.list_corner(cmds, rt, dpi)).flatten() {
                        let mut m = self.inline_play_matrix(o);
                        m[4] -= g[0]; m[5] -= g[1];
                        self.replay_framed(cmds, rt, dpi, m, [g[0], g[1], tw, th]);
                    } else { self.replay_with(cmds, rt, dpi, Some((self.inline_play_matrix(o), [0.0; 4]))); }
                }
                None => self.replay(cmds, rt, dpi), // replay saves/clears/restores `recording` itself
            }
            self.list_viewport = viewport;
            self.list_set_depth = outer_list_set;
            crate::effects::plan::release(&core::mem::replace(&mut self.list_held, outer_held));
            self.atlas = frame_atlas;
            self.point_frame_shelf();
            self.playing_as_image = as_image;
        }
        if bounds.is_some() && !unseen {
            self.pop_axis_aligned_clip();
        }
        if clipped || (region.is_some() && !unseen) {
            self.pop_axis_aligned_clip();
        }
        // An image too large for its intermediate fails while the list renders as one image, so Direct2D reports it
        // with the tags of the draw that drew the list (sc49 list-xor).
        if error == S_OK && self.error == INTERMEDIATE_TOO_LARGE {
            self.err_tags = tags;
        }
        let inter = ({ self.flush_deferred(); self.target.take() }).unwrap();
        self.flush_deferred();
        self.target = Some(saved);
        let inter = match clip {
            Some(c) if !clipped => {
                let direct = matches!(composite, 0 | 9 | 11);
                let blend = [(0, 0), (9, 3), (11, 1)].iter().find(|p| p.0 == composite).map_or(0, |p| p.1);
                let saved = if direct { None } else { self.target_replace({ let mut t = inter.clone(); t.data.fill(0); t }) };
                self.fill_rect_with_buffer(c, &inter, blend);
                match saved {
                    None => return,
                    Some(s) => self.target_replace(s).unwrap(),
                }
            }
            _ => inter,
        };
        if composite == 11 && !fast {
            match self.cmds_reach_target(cmds, t, dpi) {
                Some(false) => return,
                // An empty list copies nothing where its bounds miss the target: placed finitely, at an infinite
                // translation (r23 28360) or under a singular linear part (r23 28746). At a NaN translation under an
                // invertible one its bounds are NaN, miss nothing, and its empty copy clears the target (r27 32637:
                // 3.4e38 times 1e6 plus -inf).
                None if inter.data.iter().all(|&b| b == 0) && !((t[4].is_nan() || t[5].is_nan()) && {
                    let det = t[0] * t[3] - t[1] * t[2];
                    det.is_finite() && det != 0.0
                }) => return,
                _ => {}
            }
        }
        // At a huge whole-pixel offset the list draws directly over the device span its f32 placement gives it (as a
        // Flood does, [`flood_span`](Self::flood_span)), so the blend stops there; the copy modes still clear the
        // rest (sc87, sc91: DEST_IN at −1e9 keeps the target where that span misses it; r24 29383).
        let p = [t[4] * sx, t[5] * sy];
        if fast && clip.is_none() && !matches!(composite, 10 | 11) && p.iter().any(|v| v.abs() >= 4_194_304.0) {
            if let Some((r, false)) = self.flood_span(p, 1) {
                if r[0] < r[2] && r[1] < r[3] {
                    self.composite_over_target(&inter, composite, Some(r));
                }
                return;
            }
        }
        // The list's intermediate reaches the target through the alpha blit, whose 8-bit SOURCE_OVER rounds twice,
        // `s + unorm_mul(d, 255 − sα)` (r47 47112: a gradient mesh in a list of layers drawn under a skew, 23 px along its
        // seam a byte low with the output merger's single rounding; 47766).
        self.slot_blit_over_target(&inter, composite, None);
    }

    /// `DrawImage` of an effect output; with an image rectangle, the output cropped to it
    /// ([`draw_image_cropped`](Self::draw_image_cropped)).
    pub fn draw_image_effect_rect(&mut self, effect: &crate::effects::Effect, offset: [f32; 2], rect: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        let a = self.image_api();
        self.draw_image_effect_rect_call(effect, offset, rect, interpolation, composite);
        self.image_queue(a);
    }

    fn draw_image_effect_rect_call(&mut self, effect: &crate::effects::Effect, offset: [f32; 2], rect: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        match rect {
            Some(r) if self.recording.is_none() => {
                if self.ready_to_draw() && self.draw_image_args_ok(interpolation, composite) && effect.graph_valid() {
                    if self.hq_effect_unplaceable(effect, offset, interpolation, composite) {
                        self.process_play_error(E_INVALIDARG);
                        return;
                    }
                    let w = self.state.transform;
                    // Under a rotation DrawImage through an image rectangle is an image-brush fill of the rectangle at the offset,
                    // whatever the filter (VM DDI of r47 47415's NEAREST draw of a cropped Vignette under a shrinking rotation: the
                    // vignette pass framed at (25, -1), the NEAREST brush need of the crop's device bounds; CUBIC alike).
                    let m = self.device_transform().map(|v| v as f32);
                    let hq_prefilters = interpolation == 5 && crate::effects::hq_prescale_factor(m).iter().any(|s| *s < 1.0);
                    if (w[1] != 0.0 || w[2] != 0.0) && (matches!(interpolation, 0 | 1 | 2) || hq_prefilters) && (self.state.unit == 1 || self.dpi == (96.0, 96.0)) {
                        self.draw_effect_crop_brush(effect, offset, r, interpolation, composite, None);
                    } else {
                        let n = [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])];
                        self.draw_image_cropped(offset, r, composite, interpolation, |dc, o| {
                            let prev = crate::effects::IMAGE_CROP.with(|c| c.replace(Some(n)));
                            dc.draw_image_effect(effect, o, interpolation, 0);
                            crate::effects::IMAGE_CROP.with(|c| c.set(prev));
                        });
                    }
                } else {
                    self.draw_image_effect(effect, offset, interpolation, composite);
                }
            }
            // A recorded effect keeps its rectangle, for a printed page and its playback (see the replay).
            Some(r) => {
                let n = self.recording.as_ref().map_or(0, |rc| rc.borrow().cmds.len());
                self.draw_image_effect(effect, offset, interpolation, composite);
                if let Some(rc) = &self.recording {
                    let mut l = rc.borrow_mut();
                    if l.cmds.len() > n {
                        if let Some(RecCmd::Effect { rect, .. }) = l.cmds.last_mut() {
                            *rect = Some(r);
                        }
                    }
                }
            }
            None => self.draw_image_effect(effect, offset, interpolation, composite),
        }
    }

    /// The target's pixels mapped back into the image space of a DrawImage at `offset` under the device transform, as a
    /// whole-pixel rect a pixel wider each side; `None` when the transform has no inverse.
    pub(crate) fn target_rect_in_image(&self, offset: [f32; 2]) -> Option<[f32; 4]> {
        let t = self.target.as_ref()?;
        let (tw, th) = (t.desc.width as f32, t.desc.height as f32);
        let m = self.device_transform().map(|v| v as f32);
        let inv = crate::brush::invert(&m);
        if !inv.iter().all(|v| v.is_finite()) { return None; }
        let pts = [[0.0, 0.0], [tw, 0.0], [tw, th], [0.0, th]].map(|[x, y]| [inv[0] * x + inv[2] * y + inv[4] - offset[0], inv[1] * x + inv[3] * y + inv[5] - offset[1]]);
        let lo = |k: usize| pts.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor() - 1.0;
        let hi = |k: usize| pts.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil() + 1.0;
        let r = [lo(0), lo(1), hi(0), hi(1)];
        r.iter().all(|v| v.is_finite() && v.abs() < 1e6).then_some(r)
    }

    /// A rotated LINEAR [`draw_image_effect_rect`](Self::draw_image_effect_rect): Direct2D fills the placed crop with
    /// the effect as an image brush, the effect rendered unrotated into an atlas over [`crate::effects::crop_need`]'s
    /// rect (texel 0 at its top-left) and sampled by the brush, not alpha-blitted as an uncropped rotated draw is
    /// (sc94 fx-imgrect-blur-rotated, sc106: DDI dumps place that atlas at the crop's need).
    pub(crate) fn draw_effect_crop_brush(&mut self, effect: &crate::effects::Effect, offset: [f32; 2], rect: [f32; 4], interpolation: u32, composite: u32, exact: Option<([f32; 2], (f32, f32))>) {
        let n = [rect[0].min(rect[2]), rect[1].min(rect[3]), rect[0].max(rect[2]), rect[1].max(rect[3])];
        let crop = [offset[0], offset[1], offset[0] + (n[2] - n[0]), offset[1] + (n[3] - n[1])];
        let eo = [offset[0] - n[0], offset[1] - n[1]];
        let Some(target) = self.target.as_ref() else { return };
        let (tw, th) = (target.desc.width, target.desc.height);
        let m = self.device_transform().map(|v| v as f32);
        // A HIGH_QUALITY_CUBIC brush that prefilters asks what an HQ Affine2D of the image does over the crop's device pixels
        // (VM DDI of r47 47415's op 12: the vignette cells over [19, -7, 51, 18], the prescales over [13, -2, 28, 9], the cubic
        // quad over the crop's device [8, 0, 13, 11]).
        let m_eff = [m[0], m[1], m[2], m[3], m[0] * eo[0] + m[2] * eo[1] + m[4], m[1] * eo[0] + m[3] * eo[1] + m[5]];
        let hq = (interpolation == 5).then(|| crate::context::hq_kept_need(m_eff, crate::effects::crop_device_rect(&m, crop, [tw, th]))).flatten();
        let need = match hq {
            Some((_, n)) => n,
            None if interpolation == 3 => crate::effects::crop_need_corners(&m, crop, eo, [tw, th]),
            None => crate::effects::crop_need(&m, crop, eo, [tw, th], match interpolation { 0 => 0.53125, 2 => 2.0, _ => 1.0 }),
        };
        // A singular or huge world maps the crop back to a need spanning the whole i32 range: nothing to draw (r46 46684:
        // a rank-one matrix, the draw a no-op natively).
        // ponytail: a need past the largest texture draws nothing too, where native would tile it.
        let (nw, nh) = (need[2] as i64 - need[0] as i64, need[3] as i64 - need[1] as i64);
        if nw > 0 && nh > 0 && nw.max(nh) <= 16384 {
            let (nw, nh) = (nw as i32, nh as i32);
            let side = (nw.max(nh) as u32).next_power_of_two().max(512);
            // An unbounded output's draw renders what the need asks of it (its graph's request the need itself: VM DDI of r46
            // 46585's staged lighting, the lit pass over the post's taps of the need), placed in the atlas texture after.
            let (aw, ah) = if exact.is_some() { (nw as u32, nh as u32) } else { (side, side) };
            let mut atlas = target.clone();
            atlas.desc.width = aw;
            atlas.desc.height = ah;
            atlas.stride = aw as usize * 4;
            atlas.data = vec![0; aw as usize * ah as usize * 4];
            let saved = self.target_replace(atlas);
            let (t, u) = (self.state.transform, self.state.unit);
            (self.state.transform, self.state.unit) = ([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1);
            self.push_axis_aligned_clip([0.0, 0.0, nw as f32, nh as f32], 1);
            self.draw_image_effect(effect, [-need[0] as f32, -need[1] as f32], 1, 0);
            self.pop_axis_aligned_clip();
            (self.state.transform, self.state.unit) = (t, u);
            let atlas = self.target_swap(saved).unwrap();
            let data = if aw == side { atlas.data } else {
                let mut d = vec![0; side as usize * side as usize * 4];
                for y in 0..ah as usize { d[y * side as usize * 4..][..aw as usize * 4].copy_from_slice(&atlas.data[y * atlas.stride..][..aw as usize * 4]); }
                d
            };
            let bmp = Bitmap { width: side, height: side, premul_bgra: data, format: atlas.desc.format, alpha: crate::abi::D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: (96.0, 96.0) };
            let mut brush = if let Some((kept, _)) = hq {
                // The cells prescaled over the kept spans and placed by the cubic quad in device space, which the fill reads 1:1.
                let cells = Bitmap { width: nw as u32, height: nh as u32, premul_bgra: (0..nh as usize).flat_map(|y| bmp.premul_bgra[y * side as usize * 4..(y * side as usize + nw as usize) * 4].to_vec()).collect(), ..bmp.clone() };
                let precision = if self.buffer_precision == 0 { 1 } else { self.buffer_precision };
                let dev = hq_rotated_image(&cells, [need[0], need[1]], m_eff, tw, th, precision, false, false, false, [0; 2], Some(kept));
                self.create_bitmap_brush(&dev, [0, 0], 0, 1.0, Some(crate::brush::invert(&m)))
            } else {
                self.create_bitmap_brush(&bmp, [0, 0], interpolation, 1.0, Some([1.0, 0.0, 0.0, 1.0, eo[0] + need[0] as f32, eo[1] + need[1] as f32]))
            };
            // An unbounded output's fill takes the redirected image brush's row from the draw's own offset, folded into the
            // world, then the atlas's corner, under the DPI the draw left ([`redirected_image_row`]; VM DDI of r46 46585's Tile
            // at 120 dpi: WARP's fill plane bit for bit so, where the crop's offset taken back off its corner was 3 ulps off).
            if let Some((o, dpi)) = exact {
                let w = [m[0], m[1], m[2], m[3], (o[0] * m[0] + m[2] * o[1]) + m[4], (o[0] * m[1] + m[3] * o[1]) + m[5]];
                brush.brush.set_vs_row(redirected_image_row(w, [need[0] as f32, need[1] as f32], side as f32, dpi));
            }
            self.fill_crop_with_brush(crop, composite, &brush);
        } else if !matches!(composite, 0 | 9 | 11) {
            self.composite_empty(composite);
        }
    }

    /// Fill the DIP `crop` with `brush` under `composite`, as an image rectangle's fill: SOURCE_OVER, PLUS and
    /// BOUNDED_SOURCE_COPY fill the target (blend SOURCE_OVER, ADD, COPY), the other modes a transparent intermediate
    /// composited over the whole target.
    /// BOUNDED_SOURCE_COPY's image-rectangle fill off the fast path (a scaled draw, or a device offset off the whole
    /// pixel): native draws the DIP `crop` as one textured mesh from the opaque rasterizer's edge walk, with a geometry
    /// fill's pixel-centre convention ([`crate::pixels::copy_tess`]). Its whole rows ramp the coverage linearly across
    /// each vertical edge and its cap rows take the 8×8 scan, where the rect special case counts 8×8 samples
    /// everywhere. Each triangle samples `brush` through its own texcoord plane, transparent past the bitmap, and the
    /// output merger lerps the target toward that sample by the coverage (DDI: one draw of that mesh, its pixel shader
    /// a plain sample with the coverage as the second output; sc127 at 120 dpi and at a fractional offset, sc200).
    fn bcopy_crop_walk(&mut self, crop: [f32; 4], brush: &crate::PixelBrush) {
        let m = self.device_transform();
        let poly = [apply(&m, crop[0], crop[1]), apply(&m, crop[2], crop[1]), apply(&m, crop[2], crop[3]), apply(&m, crop[0], crop[3])];
        let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
        let (w, h, stride) = (buf.desc.width as usize, buf.desc.height as usize, buf.stride);
        let vp = [0.0, 0.0, w as f32, h as f32];
        crate::pixels::copy_tess::fill_copy(&[&poly], true, w, h, true, |x, y, cov, tri| {
            let s = crate::brush::triangle_brush_sampler(tri, &brush.brush, false, vp)(x, y);
            let src = s.map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8);
            let i = y * stride + x * 4;
            let out = cov.lerp(buf.data[i..i + 4].try_into().unwrap(), src);
            buf.data[i..i + 4].copy_from_slice(&out);
        });
    }

    pub(crate) fn image_texmap_pub(&self, bm: &Bitmap, offset: [f32; 2], p: [f32; 2]) -> [f32; 6] {
        self.image_texmap(bm, offset, p, [0.0; 2], 1)
    }

    fn fill_crop_with_brush(&mut self, crop: [f32; 4], composite: u32, brush: &crate::PixelBrush) {
        let direct = matches!(composite, 0 | 9 | 11);
        let blend = [(0, 0), (9, 3), (11, 1)].iter().find(|p| p.0 == composite).map_or(0, |p| p.1);
        // Precision store: with 16/32-bit-float rendering controls native realizes the draw's intermediate in that
        // float format (op8cap: the aniso realize atlas is R16G16B16A16_FLOAT at precision 4), so the sub-byte fraction
        // the 8bpc floor drops survives the opacity multiply and quantizes to UNORM8 only when it composites back. The
        // realize carries NO placement coverage — native's stage-2 places the float atlas with the fractional edge as
        // an 8-bit coverage ring — so the float intermediate is filled over the crop's whole-pixel bounds at full
        // coverage, and the eighths are applied at the write-back ([`Self::composite_float_inter_over_target`]). Gated
        // to an identity device transform (the fill is then whole-device-pixel aligned); other transforms and an
        // already-float target keep the 8bpc / whole-float path unchanged.
        let dt = self.device_transform();
        let fp = matches!(self.buffer_precision, 4 | 5) && !direct
            && matches!(brush.brush, crate::brush::Brush::Bitmap { interpolation: 4, .. })
            && dt == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            && self.target.as_ref().is_some_and(|t| !crate::float::is_highp(t.desc.format));
        let fill_rect = if fp { [crop[0].floor(), crop[1].floor(), crop[2].ceil(), crop[3].ceil()] } else { crop };
        let saved = if direct {
            None
        } else if fp {
            let t = self.target.as_ref().unwrap();
            let fmt = if self.buffer_precision == 5 { d2d_types::abi::DXGI_FORMAT_R32G32B32A32_FLOAT } else { d2d_types::abi::DXGI_FORMAT_R16G16B16A16_FLOAT };
            self.target_replace(crate::float::float_target(t.desc.width, t.desc.height, t.desc.dpi_x, fmt, t.desc.alpha_mode))
        } else {
            self.target_replace({ let mut z = self.target.clone().unwrap(); z.data.fill(0); z })
        };
        let aa = aa_of(self.state.aa);
        let prev = std::mem::replace(&mut self.state.blend, blend);
        let image_crop = crate::brush::IMAGE_CROP.with(|c| c.replace(true));
        self.fill_rectangle_brush(fill_rect, brush);
        crate::brush::IMAGE_CROP.with(|c| c.set(image_crop));
        self.state.blend = prev;
        if let Some(s) = saved {
            let filled = self.target_swap(Some(s)).unwrap();
            if fp {
                self.composite_float_inter_over_target(&filled, composite, Some((crop, aa)));
            } else if crate::float::is_highp(filled.desc.format) {
                let whole = [0, 0, filled.desc.width as i32, filled.desc.height as i32];
                crate::float::FloatTarget::new({ self.flush_deferred(); self.target.as_mut() }.unwrap()).composite(&filled, composite, whole);
            } else {
                self.composite_over_target(&filled, composite, None);
            }
        }
    }

    /// Composite a premultiplied FLOAT intermediate `inter` (RGBA slot order) over the 8bpc BGRA target under
    /// `D2D1_COMPOSITE_MODE` `composite`, the precision-store path's quantize-on-write-back ([`Self::fill_crop_with_brush`]).
    /// The float realize value is rounded to UNORM8 ties-even, then — when `cov` gives the placement rectangle and its
    /// AA mode — weighted by the fractional eighths as WARP's fill kernel does (`cova = round(cov·255/64)`, product
    /// `(t + (t>>8) + 128) >> 8`), reproducing native's stage-2 placement ring; the blend is WARP's integer unit
    /// ([`crate::layer::composite`], byte-identical to the 8bpc path).
    pub(crate) fn composite_float_inter_over_target(&mut self, inter: &PixelBuffer, composite: u32, cov: Option<([f32; 4], crate::pixels::Aa)>) {
        let (w, h) = (inter.desc.width as usize, inter.desc.height as usize);
        // Per-pixel 8-bit placement coverage (0 outside the rect, so the unbounded modes clear there as the 8bpc path does).
        let covmap = cov.map(|(rect, aa)| {
            let mut m = vec![0u8; w * h];
            crate::pixels::rasterize_rect(rect, aa, w, h, |x, y, c| {
                m[y * w + x] = (c.min(64) as f32 * 255.0 / 64.0).round_ties_even() as u8;
            });
            m
        });
        let Some(target) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
        let st = target.stride;
        for y in 0..h {
            for x in 0..w {
                let i = y * st + x * 4;
                let f = crate::float::read_pixel(inter, x, y); // [R, G, B, A], 0..1 premul
                let mut s: [i32; 4] = [f[2], f[1], f[0], f[3]].map(|c| (c * 255.0).round_ties_even().clamp(0.0, 255.0) as i32);
                if let Some(m) = &covmap {
                    let k = m[y * w + x] as i32;
                    s = s.map(|v| { let t = v * k; ((t + (t >> 8) + 128) >> 8).clamp(0, 255) });
                }
                let d = [target.data[i], target.data[i + 1], target.data[i + 2], target.data[i + 3]];
                if let Some(out) = crate::layer::composite(s, d, composite) {
                    target.data[i..i + 4].copy_from_slice(&out);
                }
            }
        }
    }

    /// `DrawImage` of an image cropped to its image rectangle `rect` (image space, either corner order), whose
    /// top-left lands at `offset`. Direct2D fills the placed rectangle with the image as an image brush at the
    /// rasteriser's coverage, as it does a command list off its inline path ([`composite_cmds`](Self::composite_cmds)):
    /// `draw` renders the uncropped image, at the offset less the rectangle's top-left, into a transparent target over
    /// the fill's rounded device rect only. SOURCE_OVER, PLUS and BOUNDED_SOURCE_COPY then fill the target with it
    /// (blend SOURCE_OVER, ADD, COPY: a coverage-weighted copy at the edges); the other modes fill a transparent
    /// intermediate, composited over the whole target, so SOURCE_COPY and the IN modes clear outside the rectangle,
    /// all of it for an empty one (sc94: Flood, GaussianBlur and ColorMatrix outputs, every interpolation).
    fn draw_image_cropped(&mut self, offset: [f32; 2], rect: [f32; 4], composite: u32, interpolation: u32, draw: impl FnOnce(&mut Self, [f32; 2])) {
        let r = [rect[0].min(rect[2]), rect[1].min(rect[3]), rect[0].max(rect[2]), rect[1].max(rect[3])];
        let clip = [offset[0], offset[1], offset[0] + (r[2] - r[0]), offset[1] + (r[3] - r[1])];
        let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |b| (b.desc.width as f32, b.desc.height as f32));
        let d = self.device_clip_rect(clip);
        let region = [d[0].floor().max(0.0), d[1].floor().max(0.0), d[2].ceil().min(tw), d[3].ceil().min(th)];
        let unseen = !(region[0] < region[2] && region[1] < region[3]);
        let direct = matches!(composite, 0 | 9 | 11);
        if unseen && direct {
            return;
        }
        let Some(saved) = ({ self.flush_deferred(); self.target.take() }) else { return };
        let mut inter = saved.clone();
        inter.data.fill(0);
        self.flush_deferred();
        self.target = Some(inter);
        if !unseen {
            let (t, u) = (self.state.transform, self.state.unit);
            (self.state.transform, self.state.unit) = ([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1);
            self.push_axis_aligned_clip(region, 1);
            (self.state.transform, self.state.unit) = (t, u);
            draw(self, [offset[0] - r[0], offset[1] - r[1]]);
            self.pop_axis_aligned_clip();
        }
        let inter = self.target_replace(saved).unwrap();
        let blend = [(0, 0), (9, 3), (11, 1)].iter().find(|p| p.0 == composite).map_or(0, |p| p.1);
        let saved = if direct { None } else { self.target_replace({ let mut t = inter.clone(); t.data.fill(0); t }) };
        // CUBIC and MULTI_SAMPLE_LINEAR crops fill by an alpha blit with unsnapped edge eighths; the other
        // interpolations keep the rect fill's snapped ones (VM probes of one crop under each, r27 32183).
        let outer = crate::pixels::CROP_EIGHTHS.with(|c| c.replace(matches!(interpolation, 2 | 3)));
        self.fill_rect_with_buffer(clip, &inter, blend);
        crate::pixels::CROP_EIGHTHS.with(|c| c.set(outer));
        if let Some(s) = saved {
            let filled = self.target_replace(s).unwrap();
            self.composite_over_target(&filled, composite, None);
        }
    }

    /// Fill the DIP `rect` under the current transform with the device-aligned `px` as an image brush (each device
    /// pixel reads its own texel) under primitive blend `blend`: how Direct2D draws a command list cropped to an image
    /// rectangle off its inline path.
    fn fill_rect_with_buffer(&mut self, rect: [f32; 4], px: &PixelBuffer, blend: u32) {
        let (w, h) = (px.desc.width, px.desc.height);
        // A float intermediate (an effect cropped into a float target) keeps its 16 bytes per texel.
        let row = w as usize * crate::bitmap::bytes_per_pixel(px.desc.format).unwrap_or(4);
        let mut texels = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            texels.extend_from_slice(&px.data[y * px.stride..y * px.stride + row]);
        }
        let bmp = Bitmap { width: w, height: h, premul_bgra: texels, format: px.desc.format, alpha: crate::abi::D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: (96.0, 96.0) };
        let to_device = crate::brush::invert(&self.device_transform().map(|v| v as f32));
        let brush = self.create_bitmap_brush(&bmp, [0, 0], 0, 1.0, Some(to_device));
        let prev = std::mem::replace(&mut self.state.blend, blend);
        self.fill_rectangle_brush(rect, &brush);
        self.state.blend = prev;
    }

    /// Each recorded command's device bounds under `record_world · t` at `dpi`, rounded out to whole pixels, into
    /// `out` (a nested list's commands too); false when a glyph run, a float blit or an effect leaves them undecided.
    pub(crate) fn cmds_rects(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32), out: &mut Vec<[f32; 4]>) -> bool {
        self.cmds_bounds(cmds, t, dpi, out, true)
    }

    /// [`Self::cmds_rects`], left unrounded unless `round` (the bounds a print's analysis takes).
    pub(crate) fn cmds_bounds(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32), out: &mut Vec<[f32; 4]>, round: bool) -> bool {
        let rnd = |c: [f32; 4]| if round { [c[0].floor(), c[1].floor(), c[2].ceil(), c[3].ceil()] } else { c };
        let (saved_state, saved_dpi, saved_rel) = (self.state, self.dpi, self.replay_rel);
        // Each command is placed under `record_world · t`, `t` the list's own placement in the current frame: an outer list's
        // playback matrix is already in `t`, so it does not place them again (a list nested in one played into its bounded
        // intermediate measured through the outer matrix alone came out short of its offset).
        let saved_dev = self.replay_dev.take();
        let mut undecided = false;
        // The open layers' bounds and clips, in device space: a list's bounds are its content cut by each
        // enclosing one (r24 29813: content inside layers that lie past the target gives a
        // BOUNDED_SOURCE_COPY nothing to copy; cllay probes).
        let mut cuts: Vec<[f32; 4]> = Vec::new();
        for cmd in cmds {
            let corners = |m: &[f32; 6], r: [f32; 4]| [[r[0], r[1]], [r[2], r[1]], [r[0], r[3]], [r[2], r[3]]].map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]);
            let hull = |p: &[[f32; 2]]| {
                let f = |k: usize, lo: bool| p.iter().map(|q| q[k]).fold(if lo { f32::INFINITY } else { f32::NEG_INFINITY }, |a, v| if lo { a.min(v) } else { a.max(v) });
                [f(0, true), f(1, true), f(0, false), f(1, false)]
            };
            let start = out.len();
            let bounds = match cmd {
                RecCmd::Clear { .. } | RecCmd::Flood { crop: None, .. } => Some([f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY]),
                // A cropped flood draws its placed image rectangle.
                RecCmd::Flood { state, crop: Some((o, r)), .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let c = self.device_clip_rect([o[0], o[1], o[0] + (r[2] - r[0]).abs(), o[1] + (r[3] - r[1]).abs()]);
                    Some(rnd(c))
                }
                RecCmd::PushLayer { state, bounds: r, .. } | RecCmd::PushClip { state, rect: r, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let m = self.device_transform().map(|v| v as f32);
                    let c = hull(&corners(&m, *r));
                    // A NaN edge (an infinite bound under a zero scale) cuts nothing.
                    cuts.push(if c.iter().any(|v| v.is_nan()) { [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY] } else { c });
                    None
                }
                RecCmd::PopLayer | RecCmd::PopClip => {
                    cuts.pop();
                    None
                }
                // A nested list's draws follow it inlined and are measured there.
                RecCmd::Nest { .. } => None,
                // An effect drawn where transparent black leaves the target alone bounds the list by its image's local rect
                // at its offset, as a print's analysis takes it (r47 47964: a HARD 3D perspective's Contrast drawn
                // DESTINATION_OVER a billion DIPs down, under a 1e-6 world, far off the target).
                // ponytail: an image rectangle, or a rect our bounds do not port, keeps the list unmeasured.
                RecCmd::Effect { state, effect, offset, composite, rect: None, .. } if !transparent_black_affects_output(*composite) => {
                    match effect.local_bounds_at(dpi) {
                        (Some(b), false) => {
                            self.set_replay_state(state, &t, dpi);
                            let m = self.device_transform().map(|v| v as f32);
                            let (kx, ky) = (96.0 / dpi.0, 96.0 / dpi.1);
                            Some(hull(&corners(&m, [offset[0] + b[0] * kx, offset[1] + b[1] * ky, offset[0] + b[2] * kx, offset[1] + b[3] * ky])))
                        }
                        // An infinite image covers the plane wherever its placement is finite, and nothing where it is not (VM
                        // probe: one at an infinite offset alone in a list drawn DESTINATION_OVER plays nothing).
                        (None, false) => {
                            self.set_replay_state(state, &t, dpi);
                            let m = self.device_transform();
                            let p = apply(&m, offset[0], offset[1]);
                            (m.iter().all(|v| v.is_finite()) && p.iter().all(|v| v.is_finite())).then_some([-f32::MAX, -f32::MAX, f32::MAX, f32::MAX])
                        }
                        _ => {
                            undecided = true;
                            None
                        }
                    }
                }
                // With an image rectangle the effect draws within that rectangle at its offset, whatever its image holds (r47
                // 47464: an Emboss drawn cropped while the page list plays under a zero world, off the target).
                RecCmd::Effect { state, offset, composite, rect: Some(r), .. } if !transparent_black_affects_output(*composite) => {
                    self.set_replay_state(state, &t, dpi);
                    let m = self.device_transform().map(|v| v as f32);
                    Some(hull(&corners(&m, [offset[0], offset[1], offset[0] + (r[2] - r[0]).abs(), offset[1] + (r[3] - r[1]).abs()])))
                }
                // Under a mode where transparent black changes the target, an effect bounds the list as an image does: by its
                // image rectangle at its offset, or the whole plane without one (VM probes: a DESTINATION_IN effect drawn cropped
                // under a placement that leaves it no pixel plays nothing of its list; r47 47514's SOURCE_IN one plays it all).
                RecCmd::Effect { rect: None, .. } => Some([-f32::MAX, -f32::MAX, f32::MAX, f32::MAX]),
                RecCmd::Effect { state, offset, rect: Some(r), .. } => {
                    self.set_replay_state(state, &t, dpi);
                    Some(self.device_clip_rect([offset[0], offset[1], offset[0] + (r[2] - r[0]).abs(), offset[1] + (r[3] - r[1]).abs()]))
                }
                RecCmd::GlyphRun { .. } | RecCmd::BlitFloat { .. } | RecCmd::Ink { .. } | RecCmd::InkBrush { .. } => {
                    undecided = true;
                    None
                }
                // An image drawn under a mode where transparent black still changes the target (the IN, OUT, DEST_ATOP
                // and copy modes) bounds the list by its image rectangle, or without one by the whole plane, whatever it
                // holds (r27 32486: a SOURCE_OUT bitmap makes a bounded copy of the list clear a target its content misses).
                RecCmd::DrawImage { composite, source: None, .. } | RecCmd::DrawEffect { composite, .. } | RecCmd::DrawImageList { composite, rect: None, .. }
                    if transparent_black_affects_output(*composite) =>
                {
                    Some([-f32::MAX, -f32::MAX, f32::MAX, f32::MAX])
                }
                RecCmd::DrawImageList { state, offset, rect: Some(r), composite, .. } if transparent_black_affects_output(*composite) => {
                    self.set_replay_state(state, &t, dpi);
                    Some(self.device_clip_rect([offset[0], offset[1], offset[0] + (r[2] - r[0]), offset[1] + (r[3] - r[1])]))
                }
                RecCmd::DrawImageList { state, list, offset, rect, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let o = rect.map_or(*offset, |r| [offset[0] - r[0], offset[1] - r[1]]);
                    let inner_t = crate::geometry::mat_mul(&[1.0, 0.0, 0.0, 1.0, o[0], o[1]], &self.state.transform);
                    let inner = list.0.borrow().cmds.clone();
                    let n = out.len();
                    undecided |= !self.cmds_bounds(&inner, inner_t, dpi, out, round);
                    // An image rectangle bounds what the nested list draws.
                    if let Some(r) = rect {
                        let c = self.device_clip_rect([offset[0], offset[1], offset[0] + (r[2] - r[0]), offset[1] + (r[3] - r[1])]);
                        let c = rnd(c);
                        let kept: Vec<[f32; 4]> = out.drain(n..).map(|q| [q[0].max(c[0]), q[1].max(c[1]), q[2].min(c[2]), q[3].min(c[3])]).filter(|q| q[0] < q[2] && q[1] < q[3]).collect();
                        out.extend(kept);
                    }
                    None
                }
                _ => {
                    let state = match cmd {
                        RecCmd::FillRect { state, .. } | RecCmd::FillPolys { state, .. } | RecCmd::FillGeom { state, .. } | RecCmd::StrokeGeom { state, .. }
                        | RecCmd::FillRectBrush { state, .. } | RecCmd::FillGeomBrush { state, .. } | RecCmd::StrokeGeomBrush { state, .. }
                        | RecCmd::Realization { state, .. }
                        | RecCmd::Line { state, .. } | RecCmd::LineBrush { state, .. }
                        | RecCmd::DrawImage { state, .. } | RecCmd::DrawEffect { state, .. } | RecCmd::SpriteBatch { state, .. }
                        | RecCmd::Mesh { state, .. } | RecCmd::MeshBrush { state, .. } | RecCmd::DrawBitmap { state, .. }
                        | RecCmd::OpacityMask { state, .. } | RecCmd::OpacityMaskBrush { state, .. } | RecCmd::GradientMesh { state, .. } => state,
                        _ => unreachable!(),
                    };
                    let under = |this: &mut Self, t: &[f32; 6]| {
                        this.set_replay_state(state, t, dpi);
                        let m = this.device_transform().map(|v| v as f32);
                        match cmd {
                            RecCmd::FillRect { rect, .. } | RecCmd::FillRectBrush { rect, .. } => hull(&corners(&m, *rect)),
                            RecCmd::DrawBitmap { dest, .. } => hull(&corners(&m, *dest)),
                            RecCmd::GradientMesh { patches, .. } => hull(&patches.iter().flat_map(|p| p.points).map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]).collect::<Vec<_>>()),
                            RecCmd::OpacityMask { bitmap, dest, .. } | RecCmd::OpacityMaskBrush { bitmap, dest, .. } => {
                                hull(&corners(&m, dest.unwrap_or([0.0, 0.0, bitmap.width as f32, bitmap.height as f32])))
                            }
                            RecCmd::Mesh { tri, .. } | RecCmd::MeshBrush { tri, .. } => hull(&tri.map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]])),
                            RecCmd::FillPolys { figures, .. } => hull(&figures.iter().flatten().map(|&[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]).collect::<Vec<_>>()),
                            // A geometry its fill voids (recorded, as native records it) adds no bounds.
                            RecCmd::FillGeom { geom, .. } | RecCmd::FillGeomBrush { geom, .. } if geom.fill_nonfinite_void() => [f32::NAN; 4],
                            RecCmd::FillGeom { geom, .. } | RecCmd::FillGeomBrush { geom, .. } => geom.get_bounds(&m),
                            RecCmd::StrokeGeom { geom, width, style, .. } | RecCmd::StrokeGeomBrush { geom, width, style, .. } => geom.widened_bounds(*width, style, &m, 0.25),
                            RecCmd::Realization { geom, stroke: Some((width, style)), .. } => geom.widened_bounds(*width, style, &m, 0.25),
                            RecCmd::Realization { geom, stroke: None, .. } => geom.get_bounds(&m),
                            RecCmd::Line { p0, p1, width, style, .. } | RecCmd::LineBrush { p0, p1, width, style, .. } => {
                                line_geometry(*p0, *p1).widened_bounds(*width, &style.clone().unwrap_or_default(), &m, 0.25)
                            }
                            RecCmd::DrawImage { bitmap, offset, source, .. } => {
                                let s = source.unwrap_or([0.0, 0.0, bitmap.width as f32, bitmap.height as f32]);
                                hull(&corners(&m, [offset[0], offset[1], offset[0] + s[2] - s[0], offset[1] + s[3] - s[1]]))
                            }
                            RecCmd::DrawEffect { bitmap, dest0, .. } => hull(&corners(&m, [dest0[0], dest0[1], dest0[0] + bitmap.width as f32, dest0[1] + bitmap.height as f32])),
                            // Every sprite's destination corners, through its own matrix and then the context's.
                            RecCmd::SpriteBatch { sprites, .. } => hull(&sprites.iter().flat_map(|sp| {
                                let t = sp.transform.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
                                corners(&t, sp.dest).map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]])
                            }).collect::<Vec<_>>()),
                            _ => unreachable!(),
                        }
                    };
                    // The list's bounds are taken as it records: a draw whose recorded bounds are not finite (an
                    // infinite rect, an ellipse of infinite radius) adds none, whatever the transform it is drawn under
                    // (r20 25168). Finite ones are then placed under it, even where that overflows them.
                    let recorded = under(self, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
                    recorded.iter().all(|v| v.is_finite()).then(|| under(self, &t))
                }
            };
            // The bound is rounded out to whole pixels: a zero width or height inside a pixel covers it (r15
            // 20109: an ellipse of x radius 1e-20 clears the target), one on a pixel edge covers nothing (a rect
            // collapsed onto x = 10 keeps the backdrop). A NaN or empty (inf, −inf) bound covers nothing.
            if let Some([l, t0, r, b]) = bounds && r >= l && b >= t0 {
                let px = rnd([l, t0, r, b]);
                if px[2] > px[0] && px[3] > px[1] {
                    out.push(px);
                }
            }
            // Cut what this command added (a nested list's rects too) by the open layers and clips.
            let added: Vec<[f32; 4]> = out.drain(start..).collect();
            out.extend(added.into_iter().filter_map(|mut px| {
                for c in &cuts {
                    let c = rnd(*c);
                    px = [px[0].max(c[0]), px[1].max(c[1]), px[2].min(c[2]), px[3].min(c[3])];
                }
                (px[2] > px[0] && px[3] > px[1]).then_some(px)
            }));
        }
        (self.state, self.dpi, self.replay_rel) = (saved_state, saved_dpi, saved_rel);
        self.replay_dev = saved_dev;
        !undecided
    }

    /// Whether the list's device bounds reach the bound target, the slow path's emptiness test. The bounds are the
    /// union of every recorded command's (under `record_world · t` at `dpi`, [`Self::cmds_rects`]), so draws that each
    /// miss the target but straddle it reach it (r23 28504: a FillMesh's triangles, or two draws, on either side of
    /// it; sc103). `None` when a glyph run leaves it undecided.
    fn cmds_reach_target(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32)) -> Option<bool> {
        let [cl, ct, tw, th] = self.reach_rect();
        let mut rects = Vec::new();
        let decided = self.cmds_rects(cmds, t, dpi, &mut rects);
        let union = rects.iter().filter(|q| !q.iter().any(|v| v.is_nan())).copied().reduce(|u, q| [u[0].min(q[0]), u[1].min(q[1]), u[2].max(q[2]), u[3].max(q[3])]);
        if union.is_some_and(|[l, t0, r, b]| l < tw && t0 < th && r > cl && b > ct) {
            Some(true)
        } else if decided {
            Some(false)
        } else {
            None
        }
    }

    /// How an image whose bounds reach past ±2^21 (an infinite image) draws under a world transform that is not a
    /// translation. Direct2D renders it into an intermediate in its own pixel space, one tile of the draw at a time:
    /// - The draw covers the pixels whose centres the image's mapped bounds contain, within the clip.
    /// - Each side of that rect is halved until it is 16 px or less; those are the tiles.
    /// - A tile needs the image over its pixel centres (pixel edges for MULTI_SAMPLE_LINEAR), mapped back through the
    ///   transform's adjoint in f32. That rect is grown by the filter's reach and saturated to i32.
    /// - ANISOTROPIC asks for its tile grown by a pixel each side within the target.
    /// - A tile whose need is empty draws nothing.
    /// - A need wider or taller than 4096 px fails the whole draw with INTERMEDIATE_TOO_LARGE.
    /// `m` maps image pixels to device pixels. (167 VM probes: scales, rotations, clips, every interpolation.)
    pub(crate) fn transformed_image_need(&self, m: [f32; 6], bounds: [i32; 4], interp: u32) -> ImageNeed {
        let [a, b, c, d, tx, ty] = m;
        let map = |x: f32, y: f32| [a * x + c * y + tx, b * x + d * y + ty];
        let [l, t, r, bt] = bounds.map(|v| v as f32);
        let q = [map(l, t), map(r, t), map(l, bt), map(r, bt)];
        let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let clip = self.reach_rect();
        let reg = [
            (lo(0) - 0.5).ceil().max(clip[0]),
            (lo(1) - 0.5).ceil().max(clip[1]),
            (hi(0) - 0.5).ceil().min(clip[2]),
            (hi(1) - 0.5).ceil().min(clip[3]),
        ]
        .map(|v| v as i32);
        self.tile_need(m, reg, interp, 4096)
    }

    /// The tiles of the device pixel rect `reg` that [`transformed_image_need`](Self::transformed_image_need)
    /// describes, each needing its image through `m` within `limit` px on a side.
    fn tile_need(&self, m: [f32; 6], reg: [i32; 4], interp: u32, limit: i64) -> ImageNeed {
        if reg[0] >= reg[2] || reg[1] >= reg[3] {
            return ImageNeed::Nothing;
        }
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        halves(reg[0], reg[2], &mut xs);
        halves(reg[1], reg[3], &mut ys);
        let (tw, th) = self.target.as_ref().map_or((0, 0), |b| (b.desc.width as i32, b.desc.height as i32));
        let mut draws = false;
        for &(x0, x1) in &xs {
            for &(y0, y1) in &ys {
                let tile = if interp == 4 { [(x0 - 1).max(0), (y0 - 1).max(0), (x1 + 1).min(tw), (y1 + 1).min(th)] } else { [x0, y0, x1, y1] };
                let need = adjoint_need(m, tile, interp);
                let (w, h) = (need[2] as i64 - need[0] as i64, need[3] as i64 - need[1] as i64);
                if w <= 0 || h <= 0 {
                    continue;
                }
                if w > limit || h > limit {
                    return ImageNeed::TooLarge;
                }
                draws = true;
            }
        }
        if draws { ImageNeed::Draws } else { ImageNeed::Nothing }
    }

    /// [`transformed_image_need`](Self::transformed_image_need) for a DrawImage of an image with `bounds` at `offset`
    /// under the current world transform, acted on: a draw that fails latches INTERMEDIATE_TOO_LARGE, and one that
    /// covers nothing copies its empty image under SOURCE_COPY and is otherwise a no-op. True when the draw is done.
    /// Images render in device-pixel space, so the transform stage scales by the world matrix alone.
    pub(crate) fn transformed_image_done(&mut self, bounds: [i32; 4], offset: [f32; 2], interp: u32, composite: u32) -> bool {
        let w = self.state.transform;
        const REACH: i32 = 1 << 21;
        // A transform with no f32 inverse keeps the unplaceable image's own handling (draw_flood's `inv_fails`).
        let det = w[0] * w[3] - w[1] * w[2];
        let invertible = det != 0.0 && ((1.0_f64 / det as f64) as f32).is_finite();
        if w[..4] == [1.0, 0.0, 0.0, 1.0] || !invertible || interp > 5 || !(bounds[0] < -REACH || bounds[1] < -REACH || bounds[2] > REACH || bounds[3] > REACH) {
            return false;
        }
        let k = if self.state.unit == 0 { [self.dpi.0 / 96.0, self.dpi.1 / 96.0] } else { [1.0; 2] };
        let m = [w[0], w[1], w[2], w[3], k[0] * (w[0] * offset[0] + w[2] * offset[1] + w[4]), k[1] * (w[1] * offset[0] + w[3] * offset[1] + w[5])];
        // Inside a layer whose bound is NaN the image covers nothing: native draws nothing there, so it never reaches the
        // size check (sc93: a Flood in such a layer under a 1e-6 scale is S_OK, bare or in a finite layer it fails).
        let nan_layer = self.stack.iter().any(|f| matches!(f, crate::layer::Frame::Layer { params, .. } if params.bounds_nan));
        let need = if nan_layer { ImageNeed::Nothing } else { self.transformed_image_need(m, bounds, interp) };
        match need {
            ImageNeed::Draws => return false,
            ImageNeed::TooLarge => self.process_new_error(INTERMEDIATE_TOO_LARGE),
            ImageNeed::Nothing if composite == 10 => self.composite_empty(10),
            ImageNeed::Nothing => {}
        }
        true
    }

    /// Whether an image drawn at device offset `p` shows nothing because its visible region (the clips within the
    /// target), taken into the image's own space in f32, collapses on an axis: past about 2^25 the f32 spacing outgrows
    /// a narrow region, so `lo − p` and `hi − p` round together (1e9 has a spacing of 64: a 32-px-wide target draws
    /// nothing, a 33-px one draws). A non-finite offset collapses too. VM probes atlasplan sc67–sc71; r20 25696.
    // ponytail: a merely huge offset can also leave part of a wide region undrawn (r20 25991: 64 of 96 columns at
    // 1e9 under DEST_OVER); a pixel-centre need explains that one but not a SOURCE_ATOP/cubic draw (r21 26106).
    /// The device rect a DrawImage of the (infinite) Flood covers at device offset `p`, as Direct2D places it in f32: at
    /// a huge offset the image-space rect `visible − p` rounds to the f32 grid, and that rounding decides how much of the
    /// target the flood covers (r20 25991; sc85: 1e9 fills 48 or 64 of 96 columns).
    /// - A fractional position renders an atlas over the visible pixel centres in image space, `⌊c₀+½−p − ½⌋` to
    ///   `⌈(c₁−½−p) + ½⌉` (each sum rounded to f32), and blits it back at `+p`.
    /// - A whole position draws the image-space rect `c − p` directly through the viewport's NDC transform:
    ///   `ndc = x·a + ((±2p)/size ∓ 1)` with `a = ±2/size` in f32, the offset's term rounded once (a quotient, not the
    ///   product `p·a`), covering the pixel centres between. At 1e9+40 (f32 1e9+64) both corners land on one NDC value
    ///   and the flood draws nothing; at 120 dpi the device offset `(offset + translation)·dpi/96` takes the same rule
    ///   (sc85, sc89: 23 whole positions).
    /// Which path depends on the interpolation (sc86): NEAREST/LINEAR/CUBIC as above; ANISOTROPIC always draws directly;
    /// HIGH_QUALITY_CUBIC draws directly at a whole position and covers the whole reach at a fractional one; and
    /// MULTI_SAMPLE_LINEAR always covers the whole reach (`None`).
    /// Returns the rect and whether it came from the atlas path.
    pub(crate) fn flood_span(&self, p: [f32; 2], interp: u32) -> Option<([i32; 4], bool)> {
        let c = self.reach_rect();
        let size = self.target.as_ref().map_or([0.0; 2], |t| [t.desc.width as f32, t.desc.height as f32]);
        let mut r = [0i32; 4];
        let whole = fast_whole(p[0]) && fast_whole(p[1]);
        if interp == 3 || (interp == 5 && !whole) {
            return None;
        }
        let atlas = !whole && interp != 4;
        for k in 0..2 {
            let (lo, hi) = if atlas {
                let lo = ((c[k] + 0.5 - p[k]) - 0.5).floor() as f64;
                let hi = ((c[k + 2] - 0.5 - p[k]) + 0.5).ceil() as f64;
                ((lo + p[k] as f64).floor(), (hi + p[k] as f64).ceil())
            } else {
                let (a, sign) = if k == 0 { (2.0 / size[0], -1.0) } else { (-2.0 / size[1], 1.0) };
                let t = (p[k] * if k == 0 { 2.0 } else { -2.0 }) / size[k] + sign;
                let dev = |x: f32| {
                    let ndc = (x * a + t) as f64;
                    if k == 0 { (ndc + 1.0) * size[0] as f64 / 2.0 } else { (1.0 - ndc) * size[1] as f64 / 2.0 }
                };
                let (d0, d1) = (dev(c[k] - p[k]), dev(c[k + 2] - p[k]));
                // The pixels whose centres the span holds.
                ((d0.min(d1) - 0.5).ceil(), (d0.max(d1) - 0.5).ceil())
            };
            let clamp = |v: f64| v.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            (r[k], r[k + 2]) = (clamp(lo), clamp(hi));
        }
        Some((r, atlas))
    }

    /// The device rect the Flood covers at a fractional position off unit scale, NEAREST/LINEAR/CUBIC/MULTI_SAMPLE_LINEAR,
    /// and the device edge `hi·a + b` per axis. Such a DrawImage
    /// leaves the fast path and fills the target with the flood as an image brush, mapped to the device by `x·a + b`:
    /// - the brush's atlas holds the flood over the image rect the visible pixel centres need through that map
    ///   ([`adjoint_need`]), at the atlas origin;
    /// - the fill maps that rect's right edge forward (`hi·a + b`) and clamps left of the rect, so the flood covers the
    ///   visible rect up to that edge, and past it the brush is transparent.
    /// SOURCE_OVER, PLUS and BOUNDED_SOURCE_COPY fill directly, `a = 1` and `b` the device offset. The other modes record
    /// the draw into a command list and composite its replay; the replay target reapplies the user transform `T` as
    /// `(T·S)·S⁻¹` in f32 (`S` the dpi scale), and at 120 and 240 dpi that round trip leaves a scale one ulp under 1, so
    /// `a` and `b` land a few ulps from 1 and the device offset.
    /// MULTI_SAMPLE_LINEAR reads the atlas edge with its two sub-samples per axis, so the flood fades over the pixel
    /// before and after that edge ([`msl_edge_cover`]).
    /// (d2d1 reading of both paths; VM DDI atlas quads geo/fl and geo/fls, 40 of 40 exact, and their outputs; MSL:
    /// VM probes geo/flw at 120 dpi, offsets 5e8 and 7e8, SOURCE_OVER and DESTINATION_OVER.)
    // ponytail: the replay tile is taken at the target origin (no tile offset), and a dpi whose scale and 96/dpi do
    // not multiply back to 1 keeps the whole-target draw; extend both when a scene needs them.
    /// The image-to-device matrix of a translated flood off unit dpi: the target's device transform (T a translation) is
    /// T·S, or for a composite mode that replays T·S·S⁻¹·S. `None` where the dpi scale's own reciprocal is inexact.
    fn flood_matrix(&self, offset: [f32; 2], composite: u32) -> Option<[f32; 6]> {
        let s = [self.dpi.0 / 96.0, self.dpi.1 / 96.0];
        let r = [96.0 / self.dpi.0, 96.0 / self.dpi.1];
        if s[0] * r[0] != 1.0 || s[1] * r[1] != 1.0 {
            return None;
        }
        let w = self.state.transform;
        let replay = !matches!(composite, 0 | 9 | 11);
        let inv = 1.0 / (s[0] * s[1]);
        let mut m = [0.0f32; 6];
        for k in 0..2 {
            let q = s[1 - k] * inv;
            let (dm, dt) = if replay { (s[k] * (q * s[k]), s[k] * (q * (s[k] * w[4 + k]))) } else { (s[k], s[k] * w[4 + k]) };
            m[k * 3] = dm * r[k];
            m[4 + k] = offset[k] * dm + dt;
        }
        Some(m)
    }

    fn flood_brush_span(&self, offset: [f32; 2], interp: u32, composite: u32) -> Option<([i32; 4], [f32; 2])> {
        if interp > 4 {
            return None;
        }
        let m = self.flood_matrix(offset, composite)?;
        let c = self.reach_rect().map(|v| v as i32);
        let need = adjoint_need(m, c, interp);
        if need[2] <= need[0] || need[3] <= need[1] {
            return Some(([c[0], c[1], c[0], c[1]], [f32::INFINITY; 2]));
        }
        let (mut out, mut ends) = (c, [f32::INFINITY; 2]);
        if interp == 4 {
            // ANISOTROPIC: the brush is redirected, so a quad over the reach draws the atlas through per-vertex texcoords
            // `f32(corner − need)` (need in image space, a ≈ 1). Huge, they round to the f32 grid, and the quad
            // interpolates them exactly between the corners: the flood shows where that runs inside the atlas's
            // `need` width (VM DDI geo/flw at 120 and 192 dpi: a 96-px quad spanning 128 texels of a 64-texel atlas
            // covers 48 columns).
            for k in 0..2 {
                // The atlas sits at the reach's left edge, so the texel is the interpolated value less `cn` and that edge.
                let cn = -(need[k] as f32);
                let edge = c[k] as f64;
                let (q0, q1) = (c[k] as f32, c[k + 2] as f32);
                let (w0, w1) = ((q0 + cn) as f64 - cn as f64 - edge, (q1 + cn) as f64 - cn as f64 - edge);
                let width = need[k + 2] as f64 - need[k] as f64;
                let texel = |x: i32| w0 + (w1 - w0) * ((x as f64 + 0.5 - q0 as f64) / (q1 as f64 - q0 as f64));
                let lo = (c[k]..c[k + 2]).find(|&x| texel(x) >= 0.0).unwrap_or(c[k + 2]);
                out[k] = lo;
                out[k + 2] = (lo..c[k + 2]).find(|&x| texel(x) >= width).unwrap_or(c[k + 2]);
            }
            return Some((out, ends));
        }
        for k in 0..2 {
            let end = need[k + 2] as f32 * m[k * 3] + m[4 + k];
            // MSL's last sub-sample at x + 0.25 still reads the edge texel below end + 0.5.
            let last = if interp == 3 { end + 0.25 } else { end - 0.5 };
            out[k + 2] = (last.ceil() as i32).max(c[k]).min(c[k + 2]);
            ends[k] = end;
        }
        Some((out, ends))
    }

    pub(crate) fn offset_collapses(&self, p: [f32; 2]) -> bool {
        let c = self.reach_rect();
        (0..2).any(|k| !p[k].is_finite() || !((c[k] - p[k]) < (c[k + 2] - p[k])))
    }

    /// Whether the fast image-draw path places this DrawImage at a NaN device position ([`fast_whole`]).
    /// It needs a translation-only world transform and places per axis, `(offset + translation)·dpi/96`
    /// (no 0·NaN cross term). It is never taken for MULTI_SAMPLE_LINEAR, nor for a bitmap off dpi 96,
    /// whose own 96 dpi then mismatches the context's.
    pub(crate) fn nan_fast_placement(&self, offset: [f32; 2], interpolation: u32, bitmap: bool) -> bool {
        let w = self.state.transform;
        let s = if self.state.unit == 0 { [self.dpi.0 / 96.0, self.dpi.1 / 96.0] } else { [1.0; 2] };
        let p = [(offset[0] + w[4]) * s[0], (offset[1] + w[5]) * s[1]];
        w[..4] == [1.0, 0.0, 0.0, 1.0] && (!bitmap || s == [1.0; 2]) && interpolation != 3
            && p.iter().any(|v| v.is_nan()) && fast_whole(p[0]) && fast_whole(p[1])
    }

    /// An unplaceable image (non-finite or singular transform) realizes empty and still composites:
    /// the modes that zero the destination under a transparent source (IN, DEST_IN, OUT, DEST_ATOP,
    /// COPY) clear it, the rest keep it, and BOUNDED_SOURCE_COPY has no bounds to copy (dimg-inf-*,
    /// dimg-sing-*, recap9 11709).
    pub(crate) fn composite_empty(&mut self, composite: u32) {
        if composite == 11 { return; }
        let Some(t) = self.target.as_ref() else { return };
        let mut inter = t.clone();
        inter.data.fill(0);
        self.composite_over_target(&inter, composite, None);
    }

    /// An atlas slot reaches the target through the alpha blit, whose 8-bit SOURCE_OVER is `s + unorm_mul(d, 255 − sα)`:
    /// the +128 goes in before the high-byte correction, where the output merger adds it after (VM trap and prefix
    /// capture of r30 42735: an HQ DrawImage's slot texel B 22, α 28 over 214 is 213, not 212). Other modes and float
    /// targets composite as [`Self::composite_over_target`].
    fn slot_blit_over_target(&mut self, own: &PixelBuffer, composite: u32, bounds: Option<[i32; 4]>) {
        if composite != 0 || self.target.as_ref().is_none_or(|t| crate::float::is_highp(t.desc.format)) {
            return self.composite_over_target(own, composite, bounds);
        }
        let Some(target) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
        let (w, h, st) = (target.desc.width as i32, target.desc.height as i32, target.stride);
        let [x0, y0, x1, y1] = bounds.unwrap_or([0, 0, w, h]);
        for y in y0.clamp(0, h)..y1.clamp(0, h) {
            for x in x0.clamp(0, w)..x1.clamp(0, w) {
                let i = y as usize * st + x as usize * 4;
                let k = 255 - own.data[i + 3] as i32;
                for c in 0..4 {
                    target.data[i + c] = (own.data[i + c] as i32 + crate::layer::unorm_mul(target.data[i + c] as i32, k)).min(255) as u8;
                }
            }
        }
    }

    /// Composite a fully-realized, target-sized `inter` image over the bound target as a unit, with
    /// the full `D2D1_COMPOSITE_MODE` table (`layer::composite`) — native's DrawImage slow path
    /// (native's slow-path command list): the image is realized into a transparent
    /// intermediate, then blended over every target pixel. `bounds` (device pixels) limits the blend
    /// to a rectangle — native's bounded fast path for a *finite* image (BOUNDED_SOURCE_COPY leaves
    /// the target outside the image rect untouched); `None` blends the whole target. Shared by
    /// `draw_image` (command list), `draw_image_bitmap` and `draw_image_effect`.
    pub(crate) fn composite_over_target(&mut self, inter: &PixelBuffer, composite: u32, bounds: Option<[i32; 4]>) {
        let Some(target) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
        let (w, h, st) = (target.desc.width as i32, target.desc.height as i32, target.stride);
        let [x0, y0, x1, y1] = bounds.unwrap_or([0, 0, w, h]);
        // A float target composites in f32 (an effect cropped to an image rectangle under SOURCE_COPY into an
        // R32G32B32A32_FLOAT tile, as Paint.NET draws its output).
        if crate::float::is_highp(target.desc.format) {
            crate::float::FloatTarget::new(target).composite(inter, composite, [x0, y0, x1, y1]);
            return;
        }
        let (x0, y0, x1, y1) = (x0.clamp(0, w), y0.clamp(0, h), x1.clamp(0, w), y1.clamp(0, h));
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y as usize * st + x as usize * 4;
                let s: [i32; 4] = core::array::from_fn(|k| inter.data[i + k] as i32);
                let d = [target.data[i], target.data[i + 1], target.data[i + 2], target.data[i + 3]];
                if let Some(out) = crate::layer::composite(s, d, composite) {
                    target.data[i..i + 4].copy_from_slice(&out);
                }
            }
        }
    }

    /// Set the live draw state for replaying a recorded command: its record-time state (AA/blend/unit)
    /// with the world transform composed with the replay transform `t`, and the replay DPI.
    /// An inline DrawImage(list) plays each recorded transform `m` through d2d1's playback target in f32: `((m·D)·T)·D⁻¹`
    /// with `T` the device-space playback matrix ([`Self::replay_dev`]) and `D` the DPI scale (identity in the pixel unit
    /// mode), its inverse `diag(sy, sx)·(1/(sx·sy))`. The plain DIP product lands an ulp off at a DPI other than 96 (r27
    /// 32170: a recorded stroke's bitmap brush row, DDI VS constants).
    fn set_replay_state(&mut self, state: &crate::state::DrawState, t: &[f32; 6], dpi: (f32, f32)) {
        self.state = *state;
        let (sx, sy) = if state.unit == 1 { (1.0f32, 1.0f32) } else { (dpi.0 / 96.0, dpi.1 / 96.0) };
        self.replay_rel = None;
        self.state.transform = match self.replay_dev {
            // Into a bounded intermediate the world is in its coordinates; ours keeps the target's, so the draw takes its
            // origin back onto the translation (ponytail: exact while that origin is a multiple of the DPI scale's ulp and
            // the translation keeps its binade) and a rotated DrawBitmap draws in the intermediate's own pixels.
            Some((d, r)) if r[2] > r[0] && r[3] > r[1] => {
                let m = play_sandwich(state.transform, d, sx, sy);
                let abs = [m[0], m[1], m[2], m[3], m[4] + r[0] / sx, m[5] + r[1] / sy];
                self.replay_rel = Some((m, abs, r));
                abs
            }
            Some((d, _)) => play_sandwich(state.transform, d, sx, sy),
            None => crate::geometry::mat_mul(&state.transform, t),
        };
        self.dpi = dpi;
    }

    /// The device-space matrix d2d1 plays an inline DrawImage(list) through: `S·W` in f32, `S` the inverse DPI scale
    /// `96/dpi` with the DIP placement `o` as its translation and `W` the device transform.
    fn inline_play_matrix(&self, o: [f32; 2]) -> [f32; 6] {
        self.play_matrix(self.device_transform().map(|v| v as f32), o)
    }

    /// The slow path's playback matrix: its wrapper list sets the context's world `W` on the intermediate's target through
    /// that target's own playback, whose matrix moves device space to the intermediate's origin `g` (device pixels: the
    /// list's rounded bounds, or 0 for an unbounded one), then plays the list inline there, so `W` is the device transform
    /// of `((W·D)·translate(−g))·D⁻¹` (VM: INT3 captures of the playback matrices bit for bit, a skewed world and a bounded
    /// list included; at dpi 120 an identity world comes out 1.2499999, so `T₁` = [0.99999994, 0, 0, 0.99999994,
    /// offset·1.2499999], r27 32522).
    fn slow_play_matrix(&self, o: [f32; 2], g: [f32; 2]) -> [f32; 6] {
        let (sx, sy) = if self.state.unit == 1 { (1.0f32, 1.0f32) } else { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) };
        let r = play_sandwich(self.state.transform, [1.0, 0.0, 0.0, 1.0, -g[0], -g[1]], sx, sy);
        self.play_matrix([r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy, r[4] * sx, r[5] * sy], o)
    }

    fn play_matrix(&self, w: [f32; 6], o: [f32; 2]) -> [f32; 6] {
        let (kx, ky) = if self.state.unit == 1 { (1.0f32, 1.0f32) } else { (96.0 / self.dpi.0, 96.0 / self.dpi.1) };
        [kx * w[0], kx * w[1], ky * w[2], ky * w[3], (o[0] * w[0] + o[1] * w[2]) + w[4], (o[0] * w[1] + o[1] * w[3]) + w[5]]
    }

    /// Replay a recorded list under transform `t` (the DrawImage placement composed with the replay
    /// context's world transform) at `dpi`. Each recorded draw is re-issued through the *same* public
    /// draw method with the context transform set to `record_world · t`, so replay ≡ direct at that
    /// transform: curves re-flatten, strokes re-widen and brushes re-realize under the composed
    /// transform. Saves/restores the live state, DPI and `recording` (draws go to the target, not back
    /// into the list).
    fn replay(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32)) {
        self.replay_with(cmds, t, dpi, None);
    }

    /// [`Self::replay`] with the device-space playback matrix of an inline DrawImage(list), which this level's recorded
    /// transforms play through ([`Self::set_replay_state`]); a nested replay sets its own.
    fn replay_with(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32), dev: Option<([f32; 6], [f32; 4])>) {
        let outer_dev = core::mem::replace(&mut self.replay_dev, dev);
        let outer_rel = self.replay_rel.take();
        let outer_dpi = self.replay_target_dpi;
        self.replay_target_dpi = outer_dpi.or(Some(dpi));
        self.replay_level(cmds, t, dpi);
        self.replay_target_dpi = outer_dpi;
        self.replay_dev = outer_dev;
        self.replay_rel = outer_rel;
        crate::brush::GRAD_ORIGIN.with(|c| c.set([0.0; 2]));
    }

    /// The whole-pixel device corner of a list's measured bounds within the target, when they are decided and it is not the
    /// target's origin.
    fn list_corner(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32)) -> Option<[f32; 2]> {
        let mut rects = Vec::new();
        if !self.cmds_rects(cmds, t, dpi, &mut rects) { return None; }
        let u = rects.iter().filter(|q| !q.iter().any(|v| v.is_nan())).copied().reduce(|u, q| [u[0].min(q[0]), u[1].min(q[1]), u[2].max(q[2]), u[3].max(q[3])])?;
        let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |b| (b.desc.width as f32, b.desc.height as f32));
        let g = [u[0].floor().max(0.0), u[1].floor().max(0.0)];
        (g != [0.0; 2] && g[0] < tw && g[1] < th).then_some(g)
    }

    /// [`Self::replay_with`] into the bounded intermediate over the whole-pixel device rect `b`: the target's pixels there
    /// are the frame the list draws in through playback matrix `m`, the pushed clips moved with them.
    fn replay_framed(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32), m: [f32; 6], b: [f32; 4]) {
        self.flush_deferred();
        let Some(mut inter) = self.target.take() else { return };
        let g = [b[0], b[1]];
        let (gx, gy) = (b[0] as usize, b[1] as usize);
        let bpp = crate::bitmap::bytes_per_pixel(inter.desc.format).unwrap_or(4);
        let (w, h) = ((b[2] as usize).min(inter.desc.width as usize), (b[3] as usize).min(inter.desc.height as usize));
        if gx >= w || gy >= h {
            self.target = Some(inter);
            return;
        }
        let row = (w - gx) * bpp;
        let mut sub = PixelBuffer { desc: ImageDesc { width: (w - gx) as u32, height: (h - gy) as u32, ..inter.desc }, stride: row, data: Vec::with_capacity(row * (h - gy)) };
        for y in gy..h { sub.data.extend_from_slice(&inter.data[y * inter.stride + gx * bpp..][..row]); }
        let shift = |s: &mut Vec<crate::layer::Frame>, d: f32| for f in s.iter_mut() {
            if let crate::layer::Frame::Clip { rect, .. } = f { *rect = [rect[0] + d * g[0], rect[1] + d * g[1], rect[2] + d * g[0], rect[3] + d * g[1]]; }
        };
        shift(&mut self.stack, -1.0);
        // The intermediate's atlas starts at its corner, 512 pixels across.
        let (viewport, frame) = (self.list_viewport, self.list_frame);
        self.list_viewport = Some([0.0, 0.0, 512.0, 512.0]);
        self.list_frame = frame.map(|f| [f[0] - gx as i32, f[1] - gy as i32, f[2] - gx as i32, f[3] - gy as i32]);
        self.target = Some(sub);
        self.replay_with(cmds, t, dpi, Some((m, [0.0; 4])));
        self.flush_deferred();
        if let Some(sub) = self.target.take().filter(|s| s.desc.width as usize == w - gx && s.desc.height as usize == h - gy && s.stride >= row) {
            for y in gy..h { inter.data[y * inter.stride + gx * bpp..][..row].copy_from_slice(&sub.data[(y - gy) * sub.stride..][..row]); }
        }
        (self.list_viewport, self.list_frame) = (viewport, frame);
        shift(&mut self.stack, 1.0);
        self.target = Some(inter);
    }

    fn replay_level(&mut self, cmds: &[RecCmd], t: [f32; 6], dpi: (f32, f32)) {
        let saved_state = self.state;
        let saved_dpi = self.dpi;
        let saved_rec = self.recording.take();
        // Each replayed clip: pushed as an axis-aligned clip (false) or, under a transform that does not
        // keep axes, as a layer masked by the rect (true).
        let mut clip_as_layer: Vec<bool> = Vec::new();
        let mut clip_dead: Vec<bool> = Vec::new();
        self.replay_depth += 1;
        let outer_tags = self.play_tags;
        self.play_tags = Some(outer_tags.unwrap_or(saved_state.tags));
        let outer_unplaced = self.play_unplaced;
        // An infinite offset places nothing (the NaN beside it is the offset composed through a zero term).
        self.play_unplaced |= t.iter().any(|v| v.is_infinite());
        // Bounds that cover the whole plane stay that way under any placement, so a list holding them plays at a
        // non-finite one too (the DPI scale can overflow a finite offset); finite bounds map to nothing there. Only an
        // HQ-cubic DrawBitmap asks.
        let outer_unbounded = self.play_unbounded;
        self.play_unbounded = cmds.iter().any(|c| matches!(c, RecCmd::DrawBitmap { interpolation: 5, .. })) && {
            let mut rects = Vec::new();
            self.cmds_rects(cmds, t, dpi, &mut rects);
            rects.iter().any(|r| r[0] <= -f32::MAX && r[1] <= -f32::MAX && r[2] >= f32::MAX && r[3] >= f32::MAX)
        };
        let mut flattened = 0usize;
        for cmd in cmds {
            // A nested SOURCE_OVER DrawImage(list) was recorded flattened, its draws composed with its placement. Played back
            // through a playback matrix, d2d1 plays it as a playback of its own: its draw's world through this level's
            // matrix, then the list through the inline matrix built from that (VM DDI of r47 47186's CUBIC brush fill in a
            // list nested in one drawn at 120 dpi: the brush row bit for bit only through both playbacks; flattened, every
            // coefficient sat 13 to 90 ulps off).
            if flattened > 0 {
                flattened -= 1;
                continue;
            }
            if let (RecCmd::Nest { state, list, offset, len }, Some(_)) = (cmd, self.replay_dev) {
                self.set_replay_state(state, &t, dpi);
                let inner = list.0.borrow().cmds.clone();
                let tt = crate::geometry::mat_mul(&[1.0, 0.0, 0.0, 1.0, offset[0], offset[1]], &self.state.transform);
                let dev = self.inline_play_matrix(*offset);
                self.replay_with(&inner, tt, self.dpi, Some((dev, [0.0; 4])));
                flattened = *len;
                continue;
            }
            // As an API call does, any op but an effect DrawImage runs the queued root draws first ([`Self::api`]).
            if !matches!(cmd, RecCmd::Effect { .. }) {
                self.flush_deferred();
            }
            match cmd {
                RecCmd::Clear { state, color, .. } => {
                    // A Clear fills the list's drawn area regardless of transform (the list image is
                    // infinite), so re-issue it as a target clear — an opaque Clear covers the whole
                    // target, matching native (replaying onto the composite intermediate for a
                    // non-SOURCE_OVER list, or directly for SOURCE_OVER). ponytail: a transparent/semi
                    // Clear under a SOURCE_OVER inline replay replaces rather than composites; no corpus
                    // scene exercises that (Clears here are opaque).
                    self.set_replay_state(state, &t, dpi);
                    self.clear(Some(*color));
                }
                RecCmd::FillRect { state, rect, color, opacity, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.fill_rectangle(*rect, &b);
                }
                RecCmd::FillPolys { state, figures, winding, color, opacity, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.fill_polygons(figures, *winding, &b);
                }
                RecCmd::FillGeom { state, geom, color, opacity, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.fill_geometry(geom, &b);
                }
                RecCmd::StrokeGeom { state, geom, color, opacity, width, style, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.draw_geometry(geom, &b, *width, style);
                }
                RecCmd::Ink { state, start, segments, color, opacity, style, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    let ink = crate::extras::ink::Ink { start: *start, segments: segments.to_vec() };
                    self.draw_ink(&ink, &b, style.as_ref());
                }
                RecCmd::InkBrush { state, start, segments, brush, style, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    let ink = crate::extras::ink::Ink { start: *start, segments: segments.to_vec() };
                    self.draw_ink_brush(&ink, &b, style.as_ref());
                }
                RecCmd::GradientMesh { state, patches, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.draw_gradient_mesh(&crate::extras::mesh::GradientMesh { patches: patches.to_vec() });
                }
                RecCmd::DrawBitmap { state, bitmap, dest, source, opacity, interpolation, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.draw_bitmap(bitmap, *dest, *source, *opacity, *interpolation);
                }
                RecCmd::OpacityMask { state, bitmap, color, opacity, content, dest, source, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.fill_opacity_mask(bitmap, &b, *content, *dest, *source);
                }
                RecCmd::OpacityMaskBrush { state, bitmap, brush, content, dest, source, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.fill_opacity_mask_brush(bitmap, &b, *content, *dest, *source);
                }
                RecCmd::Mesh { state, tri, color, opacity, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.fill_mesh_solid(tri, &b);
                }
                RecCmd::MeshBrush { state, tri, brush, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.fill_mesh_brush(tri, &b);
                }
                RecCmd::FillRectBrush { state, rect, brush, call, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.fill_rectangle_brush_as(*rect, &b, *call);
                }
                RecCmd::FillGeomBrush { state, geom, brush, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.fill_geometry_brush(geom, &b);
                }
                RecCmd::StrokeGeomBrush { state, geom, brush, width, style, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.draw_geometry_brush(geom, &b, *width, style);
                }
                RecCmd::Realization { state, geom, stroke, tolerance, solid, brush, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    match (solid, brush) {
                        (Some((color, opacity)), _) => {
                            let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                            self.draw_geometry_realization(geom, stroke.as_ref(), *tolerance, &b);
                        }
                        (None, Some(brush)) => {
                            let b = self.rerealize(brush);
                            self.draw_geometry_realization_brush(geom, stroke.as_ref(), *tolerance, &b);
                        }
                        (None, None) => {}
                    }
                }
                RecCmd::Line { state, p0, p1, width, style, color, opacity, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = crate::resource::SolidColorBrush { domain: self.domain, color: *color, opacity: *opacity };
                    self.draw_line(*p0, *p1, &b, *width, style.as_ref());
                }
                RecCmd::LineBrush { state, p0, p1, width, style, brush, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let b = self.rerealize(brush);
                    self.draw_line_brush(*p0, *p1, &b, *width, style.as_ref());
                }
                RecCmd::GlyphRun {
                    state, font, face_index, em_size, glyphs, baseline_origin, measuring_mode, is_sideways, bidi_level, no_snap, simulations, text_aa, params, fg, palette, source, ..
                } => {
                    self.set_replay_state(state, &t, dpi);
                    // Its brush is placed where it plays, as a fill's (VM probes: a HIGH_QUALITY_CUBIC effect image brush under an
                    // infinite recorded world, or with an infinite translate, in a list inlined by SOURCE_OVER; r47 47919).
                    if source.brush.as_ref().is_some_and(|b| !self.fill_brush_valid(b)) {
                        continue;
                    }
                    // Text honours SetPrimitiveBlend like every other primitive: carry the recorded
                    // primitive blend into the render params so the composite can COPY/MIN/ADD/MAX.
                    let params = &crate::text::RenderingParams { blend: blend_of(state.blend), raster_clip: self.raster_clip(), clip_px: self.centre_clip_px(), ..*params };
                    let run = crate::text::GlyphRun {
                        font_data: font,
                        face_index: *face_index,
                        em_size: *em_size,
                        glyphs,
                        baseline_origin: *baseline_origin,
                        measuring_mode: *measuring_mode,
                        is_sideways: *is_sideways,
                        bidi_level: *bidi_level,
                        no_snap: *no_snap,
                        simulations: *simulations,
                        coords: &[],
                        coords_fixed: &[],
                    };
                    // Played back by DrawImage, the run meets DrawGlyphRun's bitmap em limit under the replay
                    // transform and latches E_INVALIDARG (r24 29278: a recorded run drawn under ×1e6). A list
                    // inlined by SOURCE_OVER replays its recorded tags with its draws, so the error carries the
                    // run's own (r23 28696); a list composited as one image carries the playing op's. A list
                    // realized for an image brush does not latch it (r24 29528: the same run under a ×1e6
                    // image brush leaves the frame's error to a later op).
                    if !self.realizing_list {
                        let own = self.state.tags;
                        if self.playing_as_image {
                            self.state.tags = saved_state.tags;
                        }
                        let rejected = self.glyph_run_em_rejected(&run, params);
                        self.state.tags = own;
                        if rejected {
                            continue;
                        }
                    }
                    // Its brush is placed under the transform the run plays under, the list's world composed with the playing
                    // one, as a fill's is (r47 47472: a run recorded under identity with a radial brush in a list drawn under
                    // another world fills as the brush under that world; 47208, 47415, VM probes with offsets and outer worlds).
                    // A turned layout run keeps its recorded placement (no definition is recorded for it).
                    let placed = match (fg, &source.def, &source.brush) {
                        (crate::command::TextFg::Brush(_), Some(def), Some(b)) => {
                            let b = PixelBrush { def: Some(def.clone()), ..b.clone() };
                            Some(crate::command::TextFg::Brush(if source.text.is_some() { self.text_brush_placed(&b) } else { self.turned_brush_placed(&b) }.brush))
                        }
                        _ => None,
                    };
                    let fg = placed.as_ref().unwrap_or(fg);
                    // A run recorded with a singular brush draws nothing, as a direct draw of it voids.
                    if matches!(fg, crate::command::TextFg::Brush(b) if b.singular()) {
                        continue;
                    }
                    // A brush whose redirection is too large fails the run as drawn directly; in a list drawn as one image,
                    // once the frame's batch has run (r47 47584: EndDraw under the print's tags; VM probes).
                    if let crate::command::TextFg::Brush(b) = fg
                        && !self.realizing_list
                        && self.text_brush_border_too_large(b, crate::text::run_ink_box(&run, &self.device_transform()))
                    {
                        if self.playing_as_image {
                            self.end_error.get_or_insert(INTERMEDIATE_TOO_LARGE);
                        } else {
                            self.process_new_error(INTERMEDIATE_TOO_LARGE);
                        }
                        continue;
                    }
                    // Colour-bitmap and SVG runs replay through their own draws under the composed state.
                    match fg {
                        crate::command::TextFg::ColorBitmap(formats) => {
                            self.draw_color_bitmap_glyph_run(&run, *formats, params);
                            continue;
                        }
                        crate::command::TextFg::Svg(color) => {
                            self.draw_svg_glyph_run(&run, *color, params);
                            continue;
                        }
                        _ => {}
                    }
                    let dt = self.device_transform();
                    let (sx, sy) = if state.unit == 0 { (dpi.0 / 96.0, dpi.1 / 96.0) } else { (1.0, 1.0) };
                    let w = state.transform;
                    let rec = [w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, w[4] * sx, w[5] * sy].map(|v| v as f64);
                    if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                        match (palette, fg) {
                            (Some(p), crate::command::TextFg::Solid(c)) => {
                                crate::text::color::render_color_glyph_run_played(buf, &rec, &dt, &run, crate::text::TextFg::Solid(*c), *p, *text_aa, params);
                            }
                            (Some(p), crate::command::TextFg::Brush(b)) => {
                                crate::text::color::render_color_glyph_run_played(buf, &rec, &dt, &run, crate::text::TextFg::Brush(b), *p, *text_aa, params);
                            }
                            (_, crate::command::TextFg::Solid(c)) => {
                                crate::text::render_glyph_run(buf, &dt, &run, *c, *text_aa, params);
                            }
                            (_, crate::command::TextFg::Brush(b)) => {
                                crate::text::render_glyph_run_brush(buf, &dt, &run, b, *text_aa, params);
                            }
                            (_, crate::command::TextFg::ColorBitmap(_) | crate::command::TextFg::Svg(_)) => {}
                        }
                    }
                }
                RecCmd::DrawImage { state, bitmap, offset, source, interpolation, composite, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    // Recorded from inside draw_image_placed: the state already carries the bitmap's texel→DIP scale and
                    // the offset and rect are in texels, so replay places it as is (r27 32929: a 48-dpi bitmap in a list
                    // replayed at twice its size).
                    self.draw_image_placed(bitmap, *offset, *source, *interpolation, *composite, true);
                }
                RecCmd::DrawImageList { state, list, offset, rect: Some(r), composite, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.draw_image_list(list, *offset, Some(*r), 1, *composite);
                }
                RecCmd::DrawImageList { state, list, offset, composite, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    // Compose the nested placement with the outer replay transform.
                    let inner_t = crate::geometry::mat_mul(&[1.0, 0.0, 0.0, 1.0, offset[0], offset[1]], &self.state.transform);
                    let inner = list.0.borrow().cmds.clone();
                    self.play_controls(list);
                    // It plays through d2d1's playback matrix as a top-level DrawImage(list) does, built from the device
                    // transform at the draw, into its bounded intermediate (r47 47653: a DESTINATION_OVER list nested in one
                    // drawn at 120 dpi, its radial gradient's rows an ulp off through the plain DIP product; VM DDI of r47 47015's
                    // DESTINATION_OVER list in a list: its stroke filled into a 96x14 intermediate at the list's bounds, blitted
                    // into the outer list's).
                    self.slow_play = (!self.list_input).then_some(*offset);
                    self.composite_cmds(&inner, inner_t, dpi, *composite, None);
                    self.slow_play = None;
                }
                RecCmd::DrawEffect { state, bitmap, dest0, offset, interp, composite, finite, pointwise, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.blit_effect_bitmap(bitmap, *dest0, *offset, *interp, *composite, *finite, *pointwise);
                }
                RecCmd::Flood { state, src, interp, composite, crop, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.draw_flood(*src, crop.map_or([0.0, 0.0], |c| c.0), crop.map(|c| c.1), *interp, *composite);
                }
                RecCmd::SpriteBatch { state, sprites, bitmap, interpolation, options, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    let batch = crate::extras::SpriteBatch { sprites: sprites.to_vec() };
                    self.draw_sprite_batch(&batch, bitmap, *interpolation, *options);
                }
                RecCmd::Effect { state, effect, offset, interpolation, composite, rect, .. } => {
                    // An image rectangle of no width or height draws nothing (VM probe).
                    if rect.is_some_and(|r| r[2] - r[0] == 0.0 || r[3] - r[1] == 0.0) {
                        continue;
                    }
                    self.set_replay_state(state, &t, dpi);
                    self.draw_image_effect_rect_call(effect, *offset, *rect, *interpolation, *composite);
                }
                RecCmd::BlitFloat { state, px, w, h, offset, b_lt, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    // Device offset of the DIP DrawImage offset under the composed transform (world∘dpi),
                    // added to the record-time realize bounds origin.
                    let we = self.state.transform;
                    let (dpx, dpy) = self.dpi;
                    let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
                    let ox = sx * (we[0] * offset[0] + we[2] * offset[1] + we[4]);
                    let oy = sy * (we[1] * offset[0] + we[3] * offset[1] + we[5]);
                    let (dx, dy) = (b_lt[0] + ox.round() as i32, b_lt[1] + oy.round() as i32);
                    if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                        crate::float::FloatTarget::new(buf).blit(px, *w, *h, dx, dy);
                    }
                }
                RecCmd::PushLayer { state, bounds, mask, mask_aa, mask_transform, opacity, opacity_brush, layer_options, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    self.push_layer(*bounds, mask.as_ref(), *mask_aa, *mask_transform, *opacity, opacity_brush.as_ref(), *layer_options);
                }
                RecCmd::PopLayer => self.pop_layer(),
                RecCmd::PushClip { state, rect, antialias, .. } => {
                    self.set_replay_state(state, &t, dpi);
                    // Under a rotation or skew at playback Direct2D turns the clip into an
                    // INITIALIZE_FROM_BACKGROUND layer bounded by the rect (IGNORE_ALPHA too on an
                    // ignore-alpha target), so the clip is the rotated rect itself (clclip p2).
                    let d = self.device_transform().map(|v| v as f32);
                    let rotated = !crate::layer::axis_preserving(&d);
                    if rotated {
                        let ignore = self.target.as_ref().is_some_and(|t| t.desc.alpha_mode == D2D1_ALPHA_MODE_IGNORE);
                        self.push_layer_as(*rect, None, *antialias, None, 1.0, None, if ignore { 3 } else { 1 }, true);
                    } else {
                        self.push_axis_aligned_clip(*rect, *antialias);
                    }
                    clip_as_layer.push(rotated);
                    let c = [[rect[0], rect[1]], [rect[2], rect[1]], [rect[0], rect[3]], [rect[2], rect[3]]].map(|[x, y]| [d[0] * x + d[2] * y + d[4], d[1] * x + d[3] * y + d[5]]);
                    let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |b| (b.desc.width as f32, b.desc.height as f32));
                    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::NAN, f32::min);
                    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NAN, f32::max);
                    let dead = !(lo(0) < tw && lo(1) < th && hi(0) > 0.0 && hi(1) > 0.0 && c.iter().flatten().all(|v| v.is_finite()));
                    self.play_dead_clips += u32::from(dead);
                    clip_dead.push(dead);
                }
                RecCmd::PopClip => {
                    if clip_as_layer.pop() == Some(true) { self.pop_layer() } else { self.pop_axis_aligned_clip() }
                    if clip_dead.pop() == Some(true) {
                        self.play_dead_clips -= 1;
                    }
                }
                // A nested list's draws follow it inlined.
                RecCmd::Nest { .. } => {}
            }
            // A list playing as an image renders each op's intermediates as an atlas set of its own, from the atlases'
            // origins (VM DDI of r47 47812's list: an HQ brush fill's cells and pass, an ANISOTROPIC DrawImage's effect and
            // a mask's cells each at (0, 0) of the textures the pool hands out; r47 47925).
            if self.list_set_depth == Some(self.replay_depth) {
                self.flush_deferred();
                // Its frame atlas's texture stays taken until the list's blits draw, its deeper ones go back at once (the
                // same DDI: the mask's cells in the texture the ANISOTROPIC effect drew into, each op's frame atlas new).
                let held = self.atlas.set.borrow_mut().retire_holding();
                self.list_held.extend(held);
                self.atlas.set.borrow_mut().clear();
                // The inks' A8 coverage atlas is a texture of its own, which their masks keep packing from op to op (VM probes of
                // r47 47032's page played as an image: its second ink's mask at x 96 beside the first's, as inlined; 2 px to 0).
                let ink = (self.atlas.ink, self.atlas.ink_deferred, self.atlas.ink_direct_since);
                self.atlas = SlowAtlas::default();
                (self.atlas.ink, self.atlas.ink_deferred, self.atlas.ink_direct_since) = ink;
                self.point_frame_shelf();
            }
        }
        self.play_dead_clips -= clip_dead.iter().filter(|&&d| d).count() as u32;
        self.replay_depth -= 1;
        self.play_tags = outer_tags;
        self.play_unplaced = outer_unplaced;
        self.play_unbounded = outer_unbounded;
        self.recording = saved_rec;
        self.state = saved_state;
        self.dpi = saved_dpi;
    }

    /// Re-realize a recorded brush under the current (replay) device transform; a brush with no
    /// retained definition (image brush / COLR ramp) keeps its baked realization.
    fn rerealize(&self, brush: &PixelBrush) -> PixelBrush {
        match &brush.def {
            Some(def) => {
                let m = self.device_transform();
                let mut dev = [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, m[4] as f32, m[5] as f32];
                // Into a bounded intermediate a linear gradient realizes under the world in the intermediate's coordinates and
                // its plane is evaluated at the intermediate's pixels (VM DDI of r47 47015's nested list: the stroke's plane
                // offset 18 rows from the target's and its slopes those of the gradient's ends moved by it in f32, bit for bit).
                // ponytail: a radial gradient there keeps the target's frame.
                crate::brush::GRAD_ORIGIN.with(|c| c.set([0.0; 2]));
                if let (Some((rel, abs, r)), crate::brush::BrushDef::Linear { .. }) = (self.replay_rel, def) {
                    if abs == self.state.transform {
                        let (sx, sy) = if self.state.unit == 0 { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) } else { (1.0, 1.0) };
                        dev = [rel[0] * sx, rel[1] * sy, rel[2] * sx, rel[3] * sy, rel[4] * sx, rel[5] * sy];
                        crate::brush::GRAD_ORIGIN.with(|c| c.set([r[0], r[1]]));
                    }
                }
                let mut realized = def.realize(&dev);
                // A bitmap image brush keeps what its creation set over the plain bitmap brush: its power-of-two atlas, its
                // shader draw, its origin and its content (r30 42703: an MSL crop played from a list sampled its bitmap at
                // its own size, 1105 px off, where the same fill drawn directly was exact).
                if let (Some(_), Brush::Bitmap { texture_size, shader_draw, origin, content, .. }, Brush::Bitmap { texture_size: t, shader_draw: sd, origin: o, content: c, .. })
                    = (&brush.crop, &mut realized, &brush.brush) {
                    (*texture_size, *shader_draw, *origin, *content) = (*t, *sd, *o, *c);
                }
                // An effect image brush keeps its definition too, so the replayed draw realizes the effect per draw as the
                // direct one does, through its cells and the graph's matrix, not the texels baked at its creation (VM: r47
                // 47896's RgbToHue brush filling a path in a list, 1024 px to 0; any effect, an Opacity at 1 included).
                PixelBrush { domain: brush.domain, brush: realized, def: brush.def.clone(), solid: brush.solid, image: brush.image.clone(), crop: brush.crop.clone(), fail: brush.fail, batch: brush.batch, rows: brush.rows }
            }
            None => brush.clone(),
        }
    }

    /// A brush placed for a draw under the current world transform, DPI and unit mode, or `None` when its realization
    /// already is. Native places a brush per draw (`GetRealizationPlacementData` runs at fill time), so a transform,
    /// DPI or unit mode set between creating the brush and drawing with it applies (fuzz r5 5011/5862: a gradient
    /// under a rotate and shear set after it; VM probe-bdraw: a bitmap brush under a rotation, SetDpi or unit mode).
    /// A gradient re-realizes its ramp; a bitmap or image brush keeps its texels and takes the new brush→device
    /// matrix (an effect image brush also realizes its effect per draw, [`image_brush_for_draw`](Self::image_brush_for_draw)).
    pub(crate) fn realize_brush_for_draw(&self, brush: &PixelBrush) -> Option<PixelBrush> {
        match (&brush.def, &brush.brush) {
            (Some(crate::brush::BrushDef::Linear { .. } | crate::brush::BrushDef::Radial { .. }), _) => Some(self.rerealize(brush)),
            (Some(crate::brush::BrushDef::Bitmap { xform, dpi, .. }), Brush::Bitmap { transform, intermediate_precision, bitmap, .. }) => {
                let m = self.bitmap_placement(Some(*xform), *dpi);
                // Its intermediates take the buffer precision current at the draw (r27 32017: a brush made before
                // SetRenderingControls(16 bpc) and drawn after it).
                let p = match self.buffer_precision { 0 => if crate::float::is_highp(bitmap.format) { 5 } else { 1 }, p => p };
                let p = match &brush.def {
                    // A HIGH_QUALITY_CUBIC brush keeps the intermediate it was first realized at, and an ANISOTROPIC one's
                    // stroke its realization, whatever precision a later draw runs at (VM: brushes first drawn at precision 0
                    // or 3, then filled or stroked at another, match the first; an ANISOTROPIC rect or geometry fill takes the
                    // draw's; r30 42131 1293 to 7 px, 42226 387 to 8, 42122 and 42490 held).
                    Some(crate::brush::BrushDef::Bitmap { interpolation, first_precision, .. }) => {
                        let f = first_precision.get();
                        if f != 0 && (*interpolation == 5 || (*interpolation == 4 && crate::brush::STROKE_DRAW.with(|c| c.get()))) { f } else { p }
                    }
                    _ => p,
                };
                // ponytail: a re-placed draw clones the brush's texels and mips; share them (Rc) if draw-heavy callers
                // that change the transform per draw show it.
                (m.map(f32::to_bits) != transform.map(f32::to_bits) || p != *intermediate_precision).then(|| {
                    let mut b = brush.clone();
                    b.brush.set_placement(m);
                    if let Some(crate::brush::BrushDef::Bitmap { size, interpolation, .. }) = &brush.def {
                        if let Some(row) = self.bitmap_vs_row(Some(*xform), *dpi, *size, *interpolation) { b.brush.set_vs_row(row); }
                    }
                    b.brush.set_intermediate_precision(p);
                    b
                })
            }
            _ => None,
        }
    }

    /// [`Self::realize_brush_for_draw`] for a geometry/rect fill or stroke, which also takes the NaN-LOD
    /// coarsest level ([`crate::brush::Brush::nan_lod`]).
    /// Records the precision a bitmap brush is first realized at, by its first draw that reaches the target (one wholly
    /// off it realizes nothing: r27 32641's HQ brush, first drawn past the target's edge at precision 0, strokes at 4).
    pub(crate) fn mark_realized(&self, brush: &PixelBrush) {
        if let (Some(crate::brush::BrushDef::Bitmap { first_precision, interpolation: 4 | 5, .. }), Brush::Bitmap { bitmap, .. }) = (&brush.def, &brush.brush) {
            if first_precision.get() == 0 {
                first_precision.set(match self.buffer_precision { 0 => if crate::float::is_highp(bitmap.format) { 5 } else { 1 }, p => p });
            }
        }
    }

    pub(crate) fn realize_brush_for_fill(&self, brush: &PixelBrush) -> Option<PixelBrush> {
        let r = self.realize_brush_for_draw(brush);
        // A fill's ANISOTROPIC quad, and a HIGH_QUALITY_CUBIC one's phase, take the brush matrix composed in f32
        // ([`Self::aniso_quad_placement`]).
        let r = match &brush.def {
            Some(crate::brush::BrushDef::Bitmap { xform, dpi, interpolation: i @ (4 | 5), .. }) => {
                let mut b = r.unwrap_or_else(|| brush.clone());
                let m = self.aniso_quad_placement(Some(*xform), *dpi);
                if *i == 4 { b.brush.set_quad_m(m) } else { b.brush.set_text_m(m) }
                Some(b)
            }
            _ => r,
        };
        let base = r.as_ref().unwrap_or(brush);
        match base.brush.nan_lod() {
            Some(b) => Some(PixelBrush { brush: b, ..base.clone() }),
            None => r,
        }
    }

    /// HIGH_QUALITY_CUBIC sizes its intermediate from the device rect's minimum corner pushed out by one
    /// source unit's device span; when that is not finite the draw fails with E_INVALIDARG and paints
    /// nothing (r23 28560: a dest top of -3e38 over a 7-DIP source span fails, -2.9e38 draws, a 1-DIP span
    /// fails at -2.6e38, dpi scales it, no maximum edge fails). A NaN corner drops out of the min and max,
    /// so an axis with no finite corner fails too (r24 29175: an -inf offset under a singular transform).
    pub(crate) fn hq_cubic_overflow(&self, rect: [f32; 4], src: [f32; 2]) -> bool {
        let m = self.device_transform();
        let c = [apply(&m, rect[0], rect[1]), apply(&m, rect[2], rect[1]), apply(&m, rect[2], rect[3]), apply(&m, rect[0], rect[3])];
        (0..2).any(|k| {
            let (lo, hi) = (c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min), c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max));
            !(lo - (hi - lo) / src[k]).is_finite()
        })
    }

    /// `DrawBitmap` (1E): composite `bitmap` from `source` (texels) into `dest` (DIPs) under the
    /// current device transform, premultiplied source-over, scaling `opacity` into the sample. A pure
    /// scale/translate keeps the fast axis-aligned blit; a rotation/shear routes to the rotated
    /// textured-quad raster (`bitmap::draw_bitmap_affine`). No-op while recording a command list.
    pub fn draw_bitmap(&mut self, bitmap: &Bitmap, dest: [f32; 4], source: [f32; 4], opacity: f32, interpolation: u32) {
        let saved = self.hq_bitmap_precision(bitmap, interpolation);
        crate::tiling::RENDER_TILE.with(|c| c.set(self.tile));
        crate::tiling::LIST_FRAME.with(|c| c.set(self.list_frame));
        self.draw_bitmap_at(bitmap, dest, source, opacity, interpolation);
        crate::tiling::LIST_FRAME.with(|c| c.set(None));
        crate::tiling::RENDER_TILE.with(|c| c.set([1024, 1024]));
        self.buffer_precision = saved;
    }

    /// A HIGH_QUALITY_CUBIC draw of a bitmap runs at the precision the bitmap first drew HIGH_QUALITY_CUBIC at, as d2d1 keeps
    /// the bitmap's realization (VM: an HQ DrawBitmap of a 46x61 bitmap at precision 0, then its HQ DrawImage at 4, matches
    /// the draw at 0; r30 42206). Returns the precision to restore.
    fn hq_bitmap_precision(&mut self, bitmap: &Bitmap, interpolation: u32) -> u32 {
        let saved = self.buffer_precision;
        if interpolation == 5 && self.recording.is_none() {
            // Its passes join the open atlas set: one of a lower format stores them at that format, which only the bitmap's own
            // format raises (VM DDI of r30 42483: a BGRA8 bitmap's HQ passes at precision 3 in the 8-bit atlases two
            // precision-0 brush fills opened, the draw identical to one at precision 0; alone, at precision 3, it differs). A
            // set above the buffer precision leaves the draw at it (r30 42220: at precision 3 after 16bpc float fills).
            let (f, rank) = (self.atlas.format, crate::effects::prec_rank);
            let own = crate::effects::format_precision(bitmap.format);
            let at = if f != 0 && frame_set_open() && rank(f) < rank(saved) { if rank(own) > rank(f) { own } else { f } } else { saved };
            let p = *self.hq_first.entry(bitmap.premul_bgra.as_ptr() as usize).or_insert(at);
            self.buffer_precision = p;
        }
        saved
    }

    fn draw_bitmap_at(&mut self, bitmap: &Bitmap, dest: [f32; 4], source: [f32; 4], opacity: f32, interpolation: u32) {
        let _a = self.api(136, 0, Some(crate::batch::Prim::Bitmap));
        if !self.ready_to_draw() {
            return;
        }
        // An A8 (alpha-only) bitmap is not a valid colour source — native latches
        // WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT at the draw (the op still records S_OK; the sticky error
        // surfaces at the next HRESULT call and at EndDraw) and paints nothing (r23 A8 draw_bitmap). It does so while
        // a command list records too, which makes the list's Close fail (r24 29113, 29143, 29296).
        if bitmap.format.0 == 65 {
            self.process_new_error(UNSUPPORTED_PIXEL_FORMAT);
            return;
        }
        // Recording, a command list keeps the draw and makes it where it is drawn (r23 28559: a DrawBitmap in a list
        // painted the live target while the list recorded).
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::DrawBitmap { state, dpi, bitmap: Rc::new(bitmap.clone()), dest, source, opacity, interpolation });
            return;
        }
        // An R8G8B8A8 colour source stores RGBA; present it to the BGRA8 sampler with R/B swapped.
        let sampled = bitmap.as_sampled_bgra8();
        let bitmap = sampled.as_ref();
        // DrawBitmap's `sourceRectangle` is in the bitmap's own DIPs, not texels, so a non-96-dpi bitmap
        // scales it to texels by `dpi/96` before the sort/clamp and sampling below (a 144-dpi 16-texel
        // bitmap is 10.67 DIP wide; r23 28063 draws an inverted source rect of one). A 96-dpi bitmap —
        // the common case — scales by exactly 1.0 and is unchanged.
        // Under D2D1_UNIT_MODE_PIXELS the source rectangle is already in texels: the bitmap's dpi does not scale it
        // (r27 32861: a 192-dpi bitmap drawn in pixel units samples texel x 4.5, not 9).
        let (kx, ky) = if self.state.unit == 0 { (bitmap.dpi.0 / 96.0, bitmap.dpi.1 / 96.0) } else { (1.0, 1.0) };
        let dip_source = source;
        let source = [source[0] * kx, source[1] * ky, source[2] * kx, source[3] * ky];
        let world = self.device_transform().map(|v| v as f32);
        let dd = [dest[0].min(dest[2]), dest[1].min(dest[3]), dest[0].max(dest[2]), dest[1].max(dest[3])];
        let dips = if self.state.unit == 1 { [bitmap.width as f32, bitmap.height as f32] } else { [(bitmap.width as f32 * 96.0) / bitmap.dpi.0, (bitmap.height as f32 * 96.0) / bitmap.dpi.1] };
        let _dip = DipSourceGuard::set(Some(crate::float::DipPlacement { source: dip_source, k: [kx, ky], dest: dd, world, dips }));
        // Native draws nothing for a source rect with a NaN edge in ANY slot (VM ladder fx7k/bs2: each of
        // the four edges alone, both orders, one or both axes — r12 17124/17420/17862, r13 18361) — not
        // only where native's bitmap-draw per-axis `l <= r` sort and
        // `[0, dim]` clamp would leave a NaN span. That sort+clamp does decide the finite case: an edge
        // clamped onto the other (span 0, e.g. [16, 0, 14, 10] on a 14-wide bitmap) gives an infinite
        // mapping and draws nothing too, as does an axis whose two edges are the same infinity, which the
        // clamp leaves an infinite span and the mapping a zero scale (VM: [-inf, -inf] and [inf, inf] on
        // either axis draw nothing, NEAREST and LINEAR; [-inf, inf] and a finite span wholly past an edge draw).
        {
            let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
            let srt = |a: f32, b: f32| if a <= b { (a, b) } else { (b, a) };
            let (xmin, xmax) = srt(source[0], source[2]);
            let (ymin, ymax) = srt(source[1], source[3]);
            let xmin = if xmin <= 0.0 { 0.0 } else { xmin };
            let ymin = if ymin <= 0.0 { 0.0 } else { ymin };
            let xmax = if xmax < bw { xmax } else { bw };
            let ymax = if ymax < bh { ymax } else { bh };
            let void = |d: f32| !(d > 0.0 || d < 0.0) || d.is_infinite(); // NaN, zero or infinite
            // HIGH_QUALITY_CUBIC fails where its intermediate can't be sized ([`Self::hq_cubic_overflow`]),
            // which a source edge clamped onto the other (span 0) or a NaN source edge also does, before the
            // silent voids below. A NaN dest edge fails only off opacity 1, which takes the general path
            // (r24 29902 at opacity 0.89; VM: each dest edge alone at opacity 0, 0.89, 0.999 and 1.5 fails,
            // at exactly 1 none does, and no other mode fails).
            let dest_nan = dest.iter().any(|v| v.is_nan());
            // Recording into a command list checks nothing: the draw fails where it is played back
            // (r23 28619: recorded under a NaN translate, never drawn; VM: every failing case recorded
            // then drawn fails at the list's nested index). On replay the NaN-source check still fires
            // (below) under any finite transform, singular included (r24 29424); only the HQ sizing test
            // is gated on the transform placing (r24 29494; 29809/29982 an image brush with a singular matrix).
            let m = self.device_transform();
            let m_finite = m.iter().all(|v| v.is_finite());
            // On replay, opacity 1 with a non-finite dest takes the fast blit that silently voids (VM:
            // a replayed draw_bitmap at opacity 1 with a NaN/inf dest draws nothing; opacity ≠ 1 or a
            // finite dest still fails).
            let void_1 = self.replay_depth > 0 && opacity == 1.0 && dest.iter().any(|v| !v.is_finite());
            // A HIGH_QUALITY_CUBIC DrawBitmap is a rect fill drawn through its redirected brush's image, and the brush is
            // realized, and its failures raised, only where that image renders. Under a zero linear transform the dest
            // collapses to the translation, so a point outside the clip or the target draws nothing and raises nothing
            // (r30 42614: a dest edge of -inf over a source span clamped to 0, collapsed to (1.97, -1.05), is S_OK).
            let reach = self.reach_rect();
            let outside = |v: f64, lo: f32, hi: f32| v.floor() < lo as f64 || v.floor() >= hi as f64;
            if interpolation == 5 && self.recording.is_none() && self.replay_depth == 0 && m[..4] == [0.0; 4]
                && m[4].is_finite() && m[5].is_finite()
                && (outside(m[4], reach[0], reach[2]) || outside(m[5], reach[1], reach[3]))
            {
                return;
            }
            if interpolation == 5 && self.recording.is_none() && !void_1 {
                // A NaN source edge fails regardless of the transform's placement: a replay under a
                // singular or -inf-offset transform still fails it (r24 29424: a command-list draw_bitmap
                // with a NaN source, replayed under a -inf outer offset, fails E_INVALIDARG at the nested
                // index; VM cl/op probes: NaN source fails at every finite transform, identity or singular).
                if source.iter().any(|v| v.is_nan()) {
                    self.process_new_error(E_INVALIDARG);
                    return;
                }
                // The HQ-cubic intermediate sizing (a NaN dest off opacity 1, else the overflow test) is
                // placement-gated: a replay under a non-finite transform can't size it, so it is skipped, unless the
                // list's bounds cover the whole plane and it plays there anyway. That failure only shows once the
                // frame's batch has run: EndDraw reports it under the frame's last tags, whatever follows the draw
                // (r27 32411: a list with a Clear and an HQ-cubic bitmap, drawn at an offset the DPI scale overflows
                // to -inf; VM: trailing state ops, a layer, a fill, SOURCE_OVER and an explicit SetTags all report the
                // last op's tag).
                let unplaced = self.replay_depth > 0 && !m_finite;
                if (!unplaced || self.play_unbounded)
                    && (if dest_nan { opacity != 1.0 } else { self.hq_cubic_overflow(dest, [xmax - xmin, ymax - ymin]) })
                {
                    if unplaced {
                        self.end_error.get_or_insert(E_INVALIDARG);
                    } else {
                        self.process_new_error(E_INVALIDARG);
                    }
                    return;
                }
            }
            // Nor can it pre-scale the bitmap under a zero linear transform, where the dest collapses to the translation:
            // the draw fails when that point lies strictly inside a pixel the clip leaves, on both axes, and off the
            // 1/16-px grid's pixel corners (VM probe-hz: (10.5, 10.5) and (31.5, 5.5) fail; an integer coordinate, a
            // point within 1/32 px of a corner, or one outside the target or the clip succeeds). r27 32656 fails; r23
            // 28659, whose point lies outside the target, does not; a rank-one transform draws (r23 28212 28831).
            let inside = |v: f64, lo: f32, hi: f32| v.fract() != 0.0 && v.floor() >= lo as f64 && v.floor() < hi as f64;
            let corner = |v: f64| (v - v.round()).abs() < 1.0 / 32.0;
            if interpolation == 5 && self.recording.is_none() && self.replay_depth == 0 && m[..4] == [0.0; 4]
                && inside(m[4], reach[0], reach[2]) && inside(m[5], reach[1], reach[3]) && !(corner(m[4]) && corner(m[5]))
            {
                self.process_new_error(INTERMEDIATE_TOO_LARGE);
                return;
            }
            if source.iter().any(|v| v.is_nan()) || void(xmax - xmin) || void(ymax - ymin) {
                return;
            }
            // Native stretches the WHOLE bitmap onto the dest: the source→dest scale is
            // `sorted_dest_dim / clamped_source_dim` (native's bitmap-draw affine), and
            // the realization spans the full bitmap, `bitmap_dim × scale`. When that footprint overflows
            // f32 to a non-finite value the realization is degenerate and native draws nothing — even when
            // the scale itself is finite, and for every interpolation mode (VM-probed both sides of the
            // FLT_MAX boundary, across bitmap widths and both axes; the anisotropic thin-source scene voids
            // here too). Native's dest sort: X by `left <= right`, Y by `top > bottom`, so a NaN dest edge
            // propagates a non-finite span here exactly as it does there.
            let (xl, xr) = if dest[0] <= dest[2] { (dest[0], dest[2]) } else { (dest[2], dest[0]) };
            let (yt, yb) = if dest[1] > dest[3] { (dest[3], dest[1]) } else { (dest[1], dest[3]) };
            if !(bw * ((xr - xl) / (xmax - xmin))).is_finite() || !(bh * ((yb - yt) / (ymax - ymin))).is_finite() {
                return;
            }
        }
        let m = self.device_transform();
        // The cubic/anisotropic/HQ paths realize a DEVICE-resolution intermediate for the dest before
        // sampling; NEAREST/LINEAR instead fill the dest as geometry and need no such intermediate. When
        // the device-space dest area (width × height of the transformed-corner bounds, in f32) overflows
        // f32, the intermediate cannot be sized and native draws nothing — VM-probed both sides of the
        // FLT_MAX boundary (dest area, not the footprint: NEAREST/LINEAR draw the same dest, and the area
        // is measured in device space, so dpi scales the threshold). cubic/aniso/HQ only.
        if interpolation >= 2 {
            let c = [apply(&m, dest[0], dest[1]), apply(&m, dest[2], dest[1]), apply(&m, dest[2], dest[3]), apply(&m, dest[0], dest[3])];
            let span = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max) - c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            if !(span(0) * span(1)).is_finite() {
                return;
            }
        }
        // A magnifying ANISOTROPIC DrawBitmap is the image-brush fill of its matrix (below), drawn through an intermediate
        // when its opacity is below 1 or its antialiased edges are fractional, as that fill is: its quad, the device bounds
        // rounded out, takes the frame atlas's next slot (VM DDI of r30 42385: a 1x6 bitmap drawn over (2.8, 29.4)-(62.7,
        // 42.7) books 61x14 at (0, 0), and a later HQ brush's placement packs after it at x 61).
        // A bitmap of a higher DPI than the context's is drawn through a shrinking DPI scale, an intermediate with mips, and
        // Direct2D atlases no graph that holds one: the quad renders on its own (VM DDI of r30 42610: a 96 dpi bitmap's at 72 dpi
        // at (0, 0), an HQ crop fill's placement after it at (0, 0) too; at 120 dpi it books, r30 42982).
        // ponytail: axis-aligned only; a rotated one's slot is unprobed.
        crate::float::ANISO_FRAME.with(|c| c.set(None));
        if interpolation == 4 && m[1] == 0.0 && m[2] == 0.0 && m[0] > 0.0 && m[3] > 0.0 && self.recording.is_none() {
            let (a, c) = (apply(&m, dest[0], dest[1]), apply(&m, dest[2], dest[3]));
            let dev = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
            let magnifying = dev[2] - dev[0] >= (source[2] - source[0]).abs() && dev[3] - dev[1] >= (source[3] - source[1]).abs();
            let fractional = self.state.aa != 1 && dev.iter().any(|v| v.fract() != 0.0);
            if magnifying && (opacity < 1.0 || fractional) {
                let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f32, t.desc.height as f32));
                let q = [dev[0].floor().max(0.0), dev[1].floor().max(0.0), dev[2].ceil().min(tw), dev[3].ceil().min(th)];
                // The quad covers the visible rect within the pushed clips (VM DDI of r30 42575: a 72x72 draw in a layer
                // over [7.5, 31.5, 33, 93.75] drawn as the quad (7, 31) to (33, 72) at the origin of its own intermediate).
                let q = match self.draw_clip_px() { Some(c) => [q[0].max(c[0] as f32), q[1].max(c[1] as f32), q[2].min(c[2] as f32), q[3].min(c[3] as f32)], None => q };
                if q[2] > q[0] && q[3] > q[1] {
                    let books = self.dpi.0 >= bitmap.dpi.0 && self.dpi.1 >= bitmap.dpi.1;
                    let at = if books { self.atlas_alloc((q[2] - q[0]) as i32, (q[3] - q[1]) as i32).unwrap_or([0; 2]) } else { [0; 2] };
                    // Its planes are fitted and evaluated in its texture's frame, the quad's corner less the slot: at row 40 the
                    // floored tap's address lands an ulp under the texel in the quad's frame where the target's frame puts
                    // it on it (r30 42575, 25 px to 0).
                    crate::float::ANISO_FRAME.with(|c| c.set(Some((q, [q[0] - at[0] as f32, q[1] - at[1] as f32]))));
                }
            }
        }
        // An ANISOTROPIC draw's quad is an intermediate of the open atlas set, stored at the set's precision.
        let aniso_precision = self.buffer_precision.max(self.atlas.precision);
        let clip_px = self.draw_clip_px();
        let Some(buf) = ({ self.flush_deferred(); &mut self.target }) else { return };
        // Rotation/shear (off-diagonal terms) can't be an axis-aligned rect; rasterize the quad. So does a transform that
        // mirrors an axis: native maps the texels through the transform's sign, where the axis-aligned paths below take the
        // dest's sorted device rect (VM: a 15x21 bitmap under (-0.22, -0.92), (-1.3, 0.8) and (0.9, -1.1) at every
        // interpolation, aliased and antialiased, from up to 255 off to 0-3 px at 1, LINEAR within 2; r30 42331, 42535).
        if m[1] != 0.0 || m[2] != 0.0 || m[0] < 0.0 || m[3] < 0.0 {
            // Native's per-axis sort and clamp: the low edge clamps up to 0 and the high edge down to the size, each
            // on its own, so a source rect wholly past the bitmap ([3.23, 12.39] on a 3-wide bitmap: [3.23, 3]) maps
            // through its inverted sliver rather than collapsing to nothing (r27 32522).
            let source = {
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let (l, r) = if source[0] <= source[2] { (source[0], source[2]) } else { (source[2], source[0]) };
                let (t, b) = if source[1] <= source[3] { (source[1], source[3]) } else { (source[3], source[1]) };
                [if l <= 0.0 { 0.0 } else { l }, if t <= 0.0 { 0.0 } else { t }, if r < bw { r } else { bw }, if b < bh { b } else { bh }]
            };
            // Played into a slow-path list's bounded intermediate, it draws in that intermediate's pixels (VM: the HQ pass's
            // constants for a list bounded at device x 5, e522 probe 9552251).
            let (m, sub) = match self.replay_rel.filter(|r| r.1 == self.state.transform) {
                Some((w, _, r)) => {
                    let (sx, sy) = if self.state.unit == 0 { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) } else { (1.0, 1.0) };
                    ([w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, w[4] * sx, w[5] * sy].map(|v| v as f64), Some(r))
                }
                None => (m, None),
            };
            // d2d1 draws a rotated DrawBitmap as FillRectangles of the dest under a bitmap brush: the rectangle's corners
            // go through the transform sink in f32, as a rotated FillRectangle's do (VM: an edge of slope -0.4 at dpi
            // 144 runs through a row of sample points, which the f64 product put on the other side).
            let corners = [
                transform_mesh_point(&m, dest[0], dest[1]),
                transform_mesh_point(&m, dest[2], dest[1]),
                transform_mesh_point(&m, dest[2], dest[3]),
                transform_mesh_point(&m, dest[0], dest[3]),
            ];
            // Preserve the source mapping before rounded device corners lose matrix precision.
            let sx = (dest[2] - dest[0]) / (source[2] - source[0]);
            let sy = (dest[3] - dest[1]) / (source[3] - source[1]);
            let dx = dest[0] - sx * source[0];
            let dy = dest[1] - sy * source[1];
            let f = m.map(|v| v as f32);
            let aa = if self.state.aa == 1 { crate::pixels::Aa::Aliased } else { crate::pixels::Aa::PerPrimitive };
            // The brush the sampled quad draws with: d2d1's source→dest matrix (built in double from the sorted dest and the
            // clamped source, stored f32) through the bitmap brush's device→texcoord row (VM: the LINEAR kernel's
            // texcoords at its address, every lane of a rotated dpi-192 draw).
            let (xl, xr) = if dest[0] <= dest[2] { (dest[0], dest[2]) } else { (dest[2], dest[0]) };
            let (yt, yb) = if dest[1] > dest[3] { (dest[3], dest[1]) } else { (dest[1], dest[3]) };
            let k = [(xr as f64 - xl as f64) / (source[2] as f64 - source[0] as f64), (yb as f64 - yt as f64) / (source[3] as f64 - source[1] as f64)];
            let b = [k[0] as f32, 0.0, 0.0, k[1] as f32, (xl as f64 - source[0] as f64 * k[0]) as f32, (yt as f64 - source[1] as f64 * k[1]) as f32];
            let row = hw_bitmap_row([bitmap.width as f32, bitmap.height as f32], b, f);
            // An ANISOTROPIC DrawBitmap is the image-brush fill of that matrix itself, through a CLAMP BorderRect over the
            // bitmap: its realization's need and its quad's vertex texcoords come from it, never from a mirrored pairing of
            // the unsorted dest (DDI of r24 29536's reversed 13x1 draw: the aniso pass's adj(M) and det bit for bit, the
            // bitmap realized to (16,88) from its origin).
            // So does a HIGH_QUALITY_CUBIC one's placement of its prefilter (VM INT3 of r30 42781's rotated draw: the cubic quad's
            // vertex constants hold that matrix's adjugate translation (1056.87, 2942.789), the f32 pairing's 1056.8701 two ulps of
            // translation away, which moved a window's base off a texel half).
            // ponytail: a reversed dest keeps its mirrored f32 pairing under HIGH_QUALITY_CUBIC; unprobed.
            let hq_double = interpolation == 5 && dest[0] <= dest[2] && dest[1] <= dest[3];
            let (sx, sy, dx, dy) = if interpolation == 4 || hq_double { (b[0], b[3], b[4], b[5]) } else { (sx, sy, dx, dy) };
            let mapping = [f[0] * sx, f[1] * sx, f[2] * sy, f[3] * sy,
                (f[0] * dx + f[2] * dy) + f[4], (f[1] * dx + f[3] * dy) + f[5]];
            let (precision, blend) = (if interpolation == 4 { aniso_precision } else { self.buffer_precision }, blend_of(self.state.blend));
            with_sub_buffer(buf, sub, |buf| bitmap::draw_bitmap_affine_precision(buf, bitmap, corners, source, opacity, interpolation, precision, Some(mapping), aa, blend, Some(row)));
            return;
        }
        let a = apply(&m, dest[0], dest[1]);
        let c = apply(&m, dest[2], dest[3]);
        let dev = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
        // Under an explicit SetAntialiasMode(ALIASED) every sampled DrawBitmap draws its dest-rect edges by
        // WARP's aliased centre test, not the 8×8 fringe (VM probe palias; r27 32901 cubic, 32474 MSL).
        let aa = if self.state.aa == 1 { crate::pixels::Aa::Aliased } else { crate::pixels::Aa::PerPrimitive };
        crate::brush::DRAW_BITMAP.with(|c| c.set(true));
        if interpolation == 5 { self.atlas.pool_used = Some((usize::MAX, [0; 4])); }
        if self.state.blend == 1 && interpolation == 1
            && (crate::float::is_highp(buf.desc.format) || crate::float::is_highp(bitmap.format)) {
            let source = bitmap::norm_source(source, bitmap.width as f32, bitmap.height as f32);
            crate::float::draw_bitmap_copy_linear(buf, bitmap, dev, source, opacity);
        } else if crate::float::is_highp(buf.desc.format) {
            crate::float::draw_bitmap_precision(buf, bitmap, dev, source, opacity, interpolation, self.buffer_precision, blend_of(self.state.blend), aa);
        // A CUBIC draw of an 8-bit bitmap draws as at 8bpc whatever the buffer precision: its cubic sample goes straight to the
        // 8-bit target (VM: r30 42383's op 14, a 16x16 bitmap drawn CUBIC at opacity 0.26 under a 0.32 x 1.04 scale, identical
        // at precision 3 and 0, where the float path's edge coverage moved three of its fringe pixels by up to 3).
        } else if self.buffer_precision != 0 && interpolation >= 2 && !(interpolation == 2 && !crate::float::is_highp(bitmap.format)) {
            let precision = if interpolation == 4 { aniso_precision } else { self.buffer_precision };
            crate::float::draw_bitmap_precision(buf, bitmap, dev, source, opacity, interpolation, precision, blend_of(self.state.blend), aa);
        } else {
            // Off the alpha-blit path a LINEAR draw fills its dest with a bitmap brush whose matrix is d2d1's
            // source→dest affine (built in double, stored f32): WARP samples the brush's device→texcoord row on its
            // unit-triangle plane (VM: the brush fill kernel's texcoords at its address, every lane exact).
            let plane = (interpolation == 1).then(|| {
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let (smin, smax) = ([source[0].min(source[2]).max(0.0), source[1].min(source[3]).max(0.0)], [source[0].max(source[2]).min(bw), source[1].max(source[3]).min(bh)]);
                let (xl, xr) = if dest[0] <= dest[2] { (dest[0], dest[2]) } else { (dest[2], dest[0]) };
                let (yt, yb) = if dest[1] > dest[3] { (dest[3], dest[1]) } else { (dest[1], dest[3]) };
                let s = [(xr as f64 - xl as f64) / (smax[0] as f64 - smin[0] as f64), (yb as f64 - yt as f64) / (smax[1] as f64 - smin[1] as f64)];
                let b = [s[0] as f32, 0.0, 0.0, s[1] as f32, (xl as f64 - smin[0] as f64 * s[0]) as f32, (yt as f64 - smin[1] as f64 * s[1]) as f32];
                crate::warp::plane::warp_fit_affine(&hw_bitmap_row([bw, bh], b, m.map(|v| v as f32)))
            });
            let prev = bitmap::BLIT_CLIP.with(|c| c.replace(clip_px));
            bitmap::draw_bitmap_with(buf, bitmap, dev, source, opacity, interpolation, blend_of(self.state.blend), aa, plane);
            bitmap::BLIT_CLIP.with(|c| c.set(prev));
        }
        crate::brush::DRAW_BITMAP.with(|c| c.set(false));
    }

    /// `DrawImage` of a bitmap (1E) at `offset` (DIPs) under any
    /// `D2D1_COMPOSITE_MODE`. `source` is the optional `imageRectangle` (image-space texels): the
    /// sub-rect of the bitmap to draw, its top-left placed at `offset`; `None` draws the whole bitmap.
    ///
    /// Native's `DrawImage` splits by mode: SOURCE_OVER(0) and PLUS(9) take the
    /// fast path — a textured rectangle with the mapped primitive blend (OVER / ADD), leaving the rest
    /// of the target untouched. BOUNDED_SOURCE_COPY(11) copies within the *imageRectangle* only; with
    /// no imageRectangle it is unbounded ≡ SOURCE_COPY(10), which clears the whole target. Every other
    /// mode (the Porter-Duff/MASK_INVERT) takes the slow path: realize the image into a transparent
    /// intermediate, then composite it over the whole target. We keep the proven whole-bitmap blit for
    /// 0/9/10 (and no-rect 11 ≡ copy), and realize-then-`composite_over_target` for the rest — bounded
    /// to the imageRectangle for mode 11 with a `source`, whole-target otherwise.
    pub fn draw_image_bitmap(&mut self, bitmap: &Bitmap, offset: [f32; 2], source: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        let _a = self.image_entry_api();
        if !self.draw_image_args_ok(interpolation, composite) {
            return;
        }
        // Drawn apart from every queued root draw, it leaves the queue for a later draw (VM: r30 42458's off-target CUBIC
        // DrawImage between an HQ crop and a rotated HQ DrawImage whose quad then draws over the crop's slot).
        let hold = !self.deferred.is_empty() && {
            let k = if self.state.unit == 1 { [1.0, 1.0] } else { [96.0 / bitmap.dpi.0, 96.0 / bitmap.dpi.1] };
            let s = source.unwrap_or([0.0, 0.0, bitmap.width as f32, bitmap.height as f32]);
            let (w, h) = ((s[2] - s[0]).abs() * k[0], (s[3] - s[1]).abs() * k[1]);
            let m = self.device_transform();
            let c = [[offset[0], offset[1]], [offset[0] + w, offset[1]], [offset[0], offset[1] + h], [offset[0] + w, offset[1] + h]].map(|p| apply(&m, p[0], p[1]));
            let lo = |i: usize| c.iter().map(|p| p[i]).fold(f32::INFINITY, f32::min) - 3.0;
            let hi = |i: usize| c.iter().map(|p| p[i]).fold(f32::NEG_INFINITY, f32::max) + 3.0;
            let b = [lo(0), lo(1), hi(0), hi(1)];
            b.iter().all(|v| v.is_finite()) && self.deferred.iter().all(|(q, _)| b[2] <= q[0] || q[2] <= b[0] || b[3] <= q[1] || q[3] <= b[1])
        };
        let outer = std::mem::replace(&mut self.queue_hold, hold);
        self.draw_image_bitmap_held(bitmap, offset, source, interpolation, composite);
        self.queue_hold = outer;
    }

    fn draw_image_bitmap_held(&mut self, bitmap: &Bitmap, offset: [f32; 2], source: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        // A bitmap's image space is its own DIPs: a texel spans 96/dpi of them (r23 28075: a 192-dpi
        // bitmap covers half its texel size). Draw it in texel space, under the world transform scaled by
        // that, with the offset and image rectangle carried back through the scale. Under UNIT_MODE_PIXELS a texel is a
        // pixel whatever the bitmap's DPI (sc156: a 144-dpi or 48-dpi bitmap draws at its texel size; r27 32395).
        let (sx, sy) = if self.state.unit == 1 { (1.0, 1.0) } else { (96.0 / bitmap.dpi.0, 96.0 / bitmap.dpi.1) };
        self.dip_place = (self.state.unit == 0).then_some((self.state.transform, offset, [sx, sy]));
        if (sx, sy) == (1.0, 1.0) || !(sx.is_finite() && sy.is_finite()) {
            self.draw_image_placed(bitmap, offset, source, interpolation, composite, true);
            self.dip_place = None;
            return;
        }
        let world = self.state.transform;
        let [a, b, c, d, e, f] = world;
        self.state.transform = [a * sx, b * sx, c * sy, d * sy, e, f];
        let source = source.map(|[l, t, r, b]| [l / sx, t / sy, r / sx, b / sy]);
        self.draw_image_placed(bitmap, [offset[0] / sx, offset[1] / sy], source, interpolation, composite, true);
        self.state.transform = world;
        self.dip_place = None;
    }

    /// The whole device pixel `bitmap`'s origin rounds to when a DrawImage of it at DIP `offset` takes the whole-pixel fast
    /// path (unit device scale, origin within 1/32 px of a pixel corner, not MULTI_SAMPLE_LINEAR), as `draw_image_bitmap`
    /// places it.
    pub(crate) fn image_fast_origin(&self, bitmap: &Bitmap, offset: [f32; 2], interpolation: u32) -> Option<[f32; 2]> {
        let (sx, sy) = if self.state.unit == 1 { (1.0, 1.0) } else { (96.0 / bitmap.dpi.0, 96.0 / bitmap.dpi.1) };
        let w = self.state.transform;
        let (dx, dy) = if self.state.unit == 0 { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) } else { (1.0, 1.0) };
        let m = [w[0] * sx * dx, w[1] * sx * dy, w[2] * sy * dx, w[3] * sy * dy, w[4] * dx, w[5] * dy].map(|v| v as f64);
        let p = apply(&m, offset[0] / sx, offset[1] / sy);
        (interpolation != 3 && m[..4] == [1.0, 0.0, 0.0, 1.0] && fast_whole(p[0]) && fast_whole(p[1])).then(|| p.map(f32::round))
    }

    /// DrawImage's argument check, made before it draws anything (inside a draw; outside one the draw latches
    /// WRONG_STATE first): an interpolation past HIGH_QUALITY_CUBIC or a composite past MASK_INVERT latches
    /// E_INVALIDARG (r11 16045, 16814: composite 13 on an effect).
    pub(crate) fn draw_image_args_ok(&mut self, interpolation: u32, composite: u32) -> bool {
        if self.in_draw && (interpolation > 5 || composite > 12) {
            self.process_new_error(E_INVALIDARG);
            return false;
        }
        true
    }

    /// [`draw_image_bitmap`](Self::draw_image_bitmap), or (`own_placement` false) an effect's realized
    /// output, whose NaN placement `draw_image_effect` already tested on the effect's own offset.
    pub(crate) fn draw_image_placed(&mut self, bitmap: &Bitmap, offset: [f32; 2], source: Option<[f32; 4]>, interpolation: u32, composite: u32, own_placement: bool) {
        let saved = self.hq_bitmap_precision(bitmap, interpolation);
        self.draw_image_placed_at(bitmap, offset, source, interpolation, composite, own_placement);
        self.buffer_precision = saved;
    }

    fn draw_image_placed_at(&mut self, bitmap: &Bitmap, offset: [f32; 2], source: Option<[f32; 4]>, interpolation: u32, composite: u32, own_placement: bool) {

        if !self.ready_to_draw() {
            return;
        }
        // The slot a slow-path composite takes in the frame's atlas holds the image at its graph's precision: a bitmap's own
        // format, whatever the buffer precision (VM DDI of r30 42206: a 46x61 BGRA8 bitmap's HIGH_QUALITY_CUBIC DrawImage at
        // precision 4 slots into the 8-bit atlas an earlier precision-0 DrawBitmap opened), an effect's at the buffer's.
        let slot_precision = if own_placement { crate::effects::format_precision(bitmap.format) } else { self.buffer_precision };
        // An A8 image source is rejected like a DrawBitmap A8 source (see `draw_bitmap`): latch
        // WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT and draw nothing (r23 A8 draw_image).
        // An A8 (alpha-only) colour source is rejected at the draw whether or not a command list is open:
        // a recorded DrawImage of an A8 bitmap makes the list's Close fail with UNSUPPORTEDPIXELFORMAT, as
        // native does (r23 28152/28201; draw_bitmap and the sprite batch already latch unconditionally).
        if bitmap.format.0 == 65 {
            self.process_new_error(UNSUPPORTED_PIXEL_FORMAT);
            return;
        }
        // DrawImage reads an IGNORE-alpha bitmap as premultiplied, stored alpha and all, under every composite: native
        // draws it exactly as the same bitmap marked PREMULTIPLIED (sc132, sc133, sc138: SOURCE_OVER, DESTINATION_OVER and
        // BlendImage at every interpolation), and the copy modes write the stored alpha bytes as they are (r27 32237: a
        // bounded copy leaves alpha 36 where an opaque read gave 249).
        let sampled = if bitmap.alpha == D2D1_ALPHA_MODE_IGNORE && bitmap.premul_bgra.len() == bitmap.width as usize * bitmap.height as usize * 4 {
            std::borrow::Cow::Owned(Bitmap { alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, ..bitmap.clone() }.as_sampled_bgra8().into_owned())
        } else {
            bitmap.as_sampled_bgra8()
        };
        let bitmap = sampled.as_ref();
        // While recording, keep the DIP offset + image; replay re-issues under the replay transform. [G12]
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::DrawImage { state, dpi, bitmap: Rc::new(bitmap.clone()), offset, source, interpolation, composite });
            return;
        }
        let m = self.device_transform();
        let p = apply(&m, offset[0], offset[1]);
        // A SOURCE_OVER DrawImage wholly outside the clip is culled before anything realizes: no pass joins the frame's atlas
        // set (VM DDI of r30 42466: a HIGH_QUALITY_CUBIC DrawImage right of an opacity-brush layer's bounds draws and books
        // nothing, so the pop's cells take the slot after the fills', at x 169).
        // ponytail: the other bounded composites are unprobed; they keep drawing.
        if composite == 0 {
            let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
            let s = source.unwrap_or([0.0, 0.0, bw, bh]);
            let r = [s[0].max(0.0), s[1].max(0.0), s[2].min(bw), s[3].min(bh)];
            let c = [[r[0], r[1]], [r[2], r[1]], [r[0], r[3]], [r[2], r[3]]].map(|q| apply(&m, offset[0] + (q[0] - s[0]), offset[1] + (q[1] - s[1])));
            let lo = [c.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min), c.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min)];
            let hi = [c.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max), c.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max)];
            let out = lo.iter().chain(&hi).all(|v| v.is_finite()) && self.draw_clip_px().is_some_and(|k| lo[0].floor() >= k[2] as f32 || lo[1].floor() >= k[3] as f32 || hi[0].ceil() <= k[0] as f32 || hi[1].ceil() <= k[1] as f32);
            if out && r[0] < r[2] && r[1] < r[3] {
                return;
            }
        }
        // HIGH_QUALITY_CUBIC at extreme axis-aligned minification would need ~2/scale cubic taps per
        // output pixel below the HQ downscale's per-pass scale limit (`HQ_MIN_SCALE`) — an unbounded loop,
        // i.e. a hang (fuzz r21 26308: a 1e-6 downscale). Native's DrawImage DDI drops to the anisotropic
        // sampler for that footprint, which mip-prefilters to a bounded probe. Verified byte-exact against
        // native's own render on the 1e-6 downscale.
        let hq = interpolation == 5;
        let interpolation = if interpolation == 5
            && m[1] == 0.0 && m[2] == 0.0 && m[0] > 0.0 && m[3] > 0.0 && m[0] <= 1.0 && m[3] <= 1.0
            && (m[0] < crate::sampling::HQ_MIN_SCALE as f64 || m[3] < crate::sampling::HQ_MIN_SCALE as f64)
        {
            4
        } else {
            interpolation
        };
        // The fast image-draw path: at a unit device scale a device offset within 1/32 of a whole pixel draws
        // the bitmap RoundSat'd to that pixel whatever the mode, MULTI_SAMPLE_LINEAR excepted (bmfast-*).
        // A rotated or skewed filtered DrawImage with an image rectangle is the placed rectangle filled with the bitmap as
        // a clamped bitmap brush of that interpolation, through WARP's textured-triangle sampler (sc113: native's cropped
        // bitmap and cropped identity ColorMatrix render alike; sc114: that fill matches it byte for byte; sc160: CUBIC
        // and MULTI_SAMPLE_LINEAR exact, ANISOTROPIC and HQ within 2), not the axis-aligned blit, which ignores the
        // rotation. A rectangle past the bitmap is filled whole, the bitmap sampled transparent past its edges (sc159,
        // sc160: LINEAR, CUBIC and the copy exact, MULTI_SAMPLE_LINEAR within 1; r27 32929). Axis-aligned, a SOURCE_OVER
        // draw with an image rectangle is that fill too, in every mode: its fractional edges cover their pixels in part
        // (sc194/sc195: NEAREST to CUBIC exact at 48 and 96 dpi, HQ within 2; r27 32654's bitmap draws). The other modes
        // fill a transparent intermediate the same way and composite it, on a float target too, so a pixel the rect only
        // touches still blends its covered share (sc200: every mode exact; MASK_INVERT's sc193 edges within 1).
        // BOUNDED_SOURCE_COPY keeps its copy-nothing rules ahead of the fill, and off the fast path fills through the
        // opaque edge walk ([`Self::bcopy_crop_walk`]); its ANISOTROPIC draw stays with the blit, which clears the whole
        // rect where the anisotropic fill covers only the bitmap.
        // Off the fast path, the composites Direct2D draws straight into the target (SOURCE_OVER, PLUS,
        // BOUNDED_SOURCE_COPY) size HIGH_QUALITY_CUBIC's intermediate as DrawBitmap does
        // ([`Self::hq_cubic_overflow`]): an infinite or NaN placement fails with E_INVALIDARG (r24 29175; VM:
        // ±inf and NaN offsets and non-finite world translations fail in exactly those three modes, none in
        // the other ten, a -3.4e38 offset draws nothing, and no other interpolation mode fails), an image
        // rectangle's fill included (r27 32449: a BOUNDED_SOURCE_COPY rect reaching -3.4e38). The fast path
        // places per axis, so a NaN x with a fractional y is off it (no 0·NaN cross term).
        let fast_axis = m[..4] == [1.0, 0.0, 0.0, 1.0] && interpolation != 3
            && fast_whole((offset[0] as f64 + m[4]) as f32) && fast_whole((offset[1] as f64 + m[5]) as f32);
        // A recorded DrawImage played back draws without the check (r23 28554, r24 29477 29881).
        // A BlendImage blends through its own intermediate, so it is not one of those direct draws (r27 32342 32494 32713:
        // a HIGH_QUALITY_CUBIC BlendImage at a 3.4e38 offset is S_OK).
        let hq_overflow = own_placement && !fast_axis && hq && matches!(composite, 0 | 9 | 11) && self.replay_depth == 0 && !self.blending && {
            let s = source.unwrap_or([0.0, 0.0, bitmap.width as f32, bitmap.height as f32]);
            let (sw, sh) = (s[2] - s[0], s[3] - s[1]);
            self.hq_cubic_overflow([offset[0], offset[1], offset[0] + sw, offset[1] + sh], [sw.abs(), sh.abs()])
        };
        let axis = m[1] == 0.0 && m[2] == 0.0;
        // An uncropped ANISOTROPIC SOURCE_OVER DrawImage of a bitmap off the whole-pixel fast path renders into the frame
        // atlas's next slot over its device bounds grown by a pixel and cut to the target, which a later intermediate then
        // packs beside (VM DDI of r30 42691: a 50x39 bitmap at (-16.75, -14.40) drawn into a 32x26 slot at (0, 0), then a
        // HIGH_QUALITY_CUBIC DrawBitmap's placement at (32, 0)).
        if source.is_none() && own_placement && interpolation == 4 && composite == 0 && m[..4] == [1.0, 0.0, 0.0, 1.0] && !fast_axis {
            if let Some(t) = self.target.as_ref() {
                let (tw, th) = (t.desc.width as f64, t.desc.height as f64);
                let (px, py) = (p[0] as f64, p[1] as f64);
                let r = [(px - 1.0).floor().max(0.0), (py - 1.0).floor().max(0.0), (px + bitmap.width as f64 + 1.0).ceil().min(tw), (py + bitmap.height as f64 + 1.0).ceil().min(th)];
                if r[0] < r[2] && r[1] < r[3] { let _ = self.atlas_alloc((r[2] - r[0]) as i32, (r[3] - r[1]) as i32); }
            }
        }
        if let (Some(r), true) = (source, axis && !(composite == 11 && interpolation == 4) || !axis && interpolation != 0) {
            if hq_overflow {
                self.process_new_error(E_INVALIDARG);
                return;
            }
            let n = [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])];
            // A shrinking HIGH_QUALITY_CUBIC or ANISOTROPIC crop under a composite drawn through an intermediate renders the
            // uncropped image by its own route (the HQ downscale passes, the anisotropic mips) into that intermediate, the crop
            // then a rect fill of it at the fill's coverage (VM: an 18x11 HQ crop at 72 dpi under XOR, DESTINATION_OVER and
            // SOURCE_ATOP, 10-62 px to 0; ANISOTROPIC under XOR, DESTINATION_OVER and DESTINATION_OUT, 7-108 px to 0-1;
            // r30 42742 62 to 0). SOURCE_COPY and the direct composites keep the brush fill, as does a crop at unit scale or
            // magnified (VM: exact). ponytail: a mirrored crop is unprobed and keeps the fill.
            if matches!(interpolation, 4 | 5) && axis && !matches!(composite, 0 | 9 | 10 | 11) && m[0] > 0.0 && m[3] > 0.0
                && (m[0] < 1.0 || m[3] < 1.0) && p[0].is_finite() && p[1].is_finite() {
                let i = interpolation;
                self.draw_image_cropped(offset, n, composite, i, |s, o| {
                    let outer = IN_CROP_ROUTE.with(|c| c.replace(true));
                    s.draw_image_placed_at(bitmap, o, None, i, 0, own_placement);
                    IN_CROP_ROUTE.with(|c| c.set(outer));
                });
                return;
            }
            if composite == 11 && axis && self.bcopy_rect_copies_nothing(bitmap, p, n, interpolation) {
                return;
            }
            // The world already carries the bitmap's DPI (`draw_image_bitmap`), so the brush maps texels 1:1.
            let texels = (bitmap.dpi != (96.0, 96.0) && self.state.unit == 0).then(|| Bitmap { dpi: (96.0, 96.0), ..bitmap.clone() });
            // ANISOTROPIC realizes the crop with a transparent border (extend 3), which also builds the
            // mip chain UNPADDED (image texels only) so the sampler's border — not a clamp ring — handles
            // out-of-bounds, as WARP's realize does; every other mode keeps the clamp extend.
            let crop_extend = if interpolation == 4 { [3, 3] } else { [0, 0] };
            let mut brush = self.create_bitmap_brush(texels.as_ref().unwrap_or(bitmap), crop_extend, interpolation, 1.0, Some([1.0, 0.0, 0.0, 1.0, offset[0] - n[0], offset[1] - n[1]]));
            // The fill is DrawImage's own: a HIGH_QUALITY_CUBIC image at a non-finite placement fails only in the modes
            // drawn straight into the target, as the uncropped image does (r24 29752: SOURCE_COPY at a NaN offset draws).
            if !matches!(composite, 0 | 9 | 11) {
                brush.fail = None;
            }
            let crop = if interpolation == 4 {
                // ANISOTROPIC realizes the crop as WARP's two-stage draw-00 does: the bitmap sampled with a
                // transparent border (set above) into the composite intermediate, which is then placed 1:1 and
                // composited (VM DDI iso32663: the realize quad into a 512 atlas is byte-exact, and the final
                // image is that atlas placed 1:1 — op8cap). A crop edge the image_rect carries PAST the bitmap
                // (o[k]!=n[k], clamped to the bitmap edge) fades continuously through that border, so the fill
                // rect extends to the whole pixel the fade reaches and the border does it. A crop edge INSIDE
                // the bitmap (o[k]==n[k]) is the fill rect's own AA edge, faded by the rasteriser's unit-rect
                // eighths coverage. (Replaces fcd99642's per-side clamp, which the clamp-padded mip chain made
                // a no-op — the aniso crop always clamped; here the unpadded chain lets the border fade.)
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let o = [n[0].max(0.0), n[1].max(0.0), n[2].min(bw), n[3].min(bh)];
                let o = if o[0] < o[2] && o[1] < o[3] { o } else { [n[0]; 4] };
                core::array::from_fn(|k| {
                    let e = offset[k & 1] + (o[k] - n[k & 1]);
                    if o[k] == n[k] { return e; }
                    // Under an axis-aligned world the fade reaches the footprint's texel past the bitmap's edge, rounded out to
                    // the device pixel (VM: a 9x17 crop past its bitmap at 72 dpi, its last column full where a whole-DIP
                    // edge cut it to 2/8 and 6/8; r30 42683 28 to 24 px, its 9-level column gone; 42105 15 to 0).
                    if axis && m[0] > 0.0 && m[3] > 0.0 {
                        let (sc, tr) = if k & 1 == 0 { (m[0], m[4]) } else { (m[3], m[5]) };
                        let d = sc * (e as f64 + if k < 2 { -1.0 } else { 1.0 }) + tr;
                        let fade = (((if k < 2 { d.floor() } else { d.ceil() }) - tr) / sc) as f32;
                        // The image_rect's own edge still bounds the fill when it falls short of that pixel (VM: r30 42380's
                        // 9x1 crop carried 0.38 px past its bitmap's bottom, its last row at the crop edge's 6/8, not full).
                        let own = offset[k & 1] + (n[k] - n[k & 1]);
                        return if k < 2 { fade.max(own) } else { fade.min(own) };
                    }
                    if k < 2 { e.floor() } else { e.ceil() }
                })
            } else {
                if let Brush::Bitmap { extend, .. } = &mut brush.brush { *extend = [crate::sampling::Extend::Transparent; 2]; }
                brush.def = None;
                let mut crop = [offset[0], offset[1], offset[0] + (n[2] - n[0]), offset[1] + (n[3] - n[1])];
                // MULTI_SAMPLE_LINEAR: a crop edge the image_rect carries past the bitmap stops at the pixel centres
                // within half a texel of the bitmap's edge, where the filter's reach into the transparent border ends,
                // not at the crop's own edge (VM c136: 22 probes at 0.5x to 4x with each side past, SOURCE_OVER and PLUS
                // exact; r27 32136). A mode that composites through an intermediate renders the image into one bounded
                // by its edges rounded out on the 1/256 grid, so the fill stops at the nearer of the two (VM c136-c138:
                // 35 SOURCE_IN and SOURCE_ATOP probes at 0.5x to 2x, edge fractions on both sides of each cut, exact).
                let lim = [0.0, 0.0, bitmap.width as f32, bitmap.height as f32];
                let bounded = !matches!(composite, 0 | 9 | 10 | 11);
                // LINEAR, CUBIC and HIGH_QUALITY_CUBIC through an intermediate stop at that bound too, their filter's tail
                // past the bitmap cut there (VM: r30 42286's HQ crop of a 25x1 bitmap carried past its right edge at device
                // 18.0, under SOURCE_OUT and XOR, and drawn CUBIC and LINEAR, leaves column 18 clear; SOURCE_OVER keeps it).
                let msl = interpolation == 3;
                if (msl || (bounded && matches!(interpolation, 1 | 2 | 5))) && axis && m[0] > 0.0 && m[3] > 0.0 && n[0].max(0.0) < n[2].min(lim[2]) && n[1].max(0.0) < n[3].min(lim[3]) {
                    for k in 0..4 {
                        if (k < 2) == (n[k] < lim[k]) && n[k] != lim[k] {
                            let (sc, tr) = if k & 1 == 0 { (m[0], m[4]) } else { (m[3], m[5]) };
                            let edge = (offset[k & 1] + (lim[k] - n[k & 1])) as f64;
                            let reach = (sc * (edge + if k < 2 { -0.5 } else { 0.5 }) + tr).round();
                            let out = ((sc * edge + tr) * 256.0).round() / 256.0;
                            let d = if !msl { if k < 2 { out.floor() } else { out.ceil() } }
                                else if !bounded { reach } else if k < 2 { out.floor().max(reach) } else { out.ceil().min(reach) };
                            crop[k] = ((d - tr) / sc) as f32;
                        }
                    }
                }
                crop
            };
            let float = self.target.as_ref().is_some_and(|t| crate::float::is_highp(t.desc.format));
            // A HIGH_QUALITY_CUBIC crop is drawn from its realized intermediate at the rect's eighths, as its rect fill under
            // COPY is, not by the copy walk over the raw brush (VM: r30 42640's minifying HQ crop under BOUNDED_SOURCE_COPY is
            // our SOURCE_OVER fill byte for byte; the walk sampled the bitmap unfiltered, 35 levels off).
            if composite == 11 && axis && !float && interpolation != 5 && !(m[..4] == [1.0, 0.0, 0.0, 1.0] && fast_whole(p[0]) && fast_whole(p[1])) {
                self.bcopy_crop_walk(crop, &brush);
                return;
            }
            // The shader route is taken where the LINEAR footprint (the rect grown by the half texel the filter reads)
            // passes the bitmap, so the transparent border is sampled; a footprint inside it samples the bitmap as the
            // rect case does (VM: a right edge at 16.758 of 18 texels rounds, at 17.99 or 18.5 truncates). A
            // BlendImage's blend effect samples the bitmap as its own input instead (suite blend-image-lineardodge-linear-rect).
            // ponytail: an edge exactly half a texel from the bitmap's is taken as inside; unprobed.
            let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
            let past = !(n[0] - 0.5 >= 0.0 && n[1] - 0.5 >= 0.0 && n[2] + 0.5 <= bw && n[3] + 0.5 <= bh);
            // An edge whose device position is off the target reads no border on it: only the edges the target shows count
            // (VM: a 16x22 crop whose image_rect top sits on the bitmap's, 1.5 px above the target, blits and rounds; r30 42914
            // 153 px to 0).
            let past = if axis && m[0] > 0.0 && m[3] > 0.0 {
                let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f64, t.desc.height as f64));
                let dev = |k: usize, v: f32| { let (sc, tr) = if k & 1 == 0 { (m[0], m[4]) } else { (m[3], m[5]) }; sc * (offset[k & 1] + (v - n[k & 1])) as f64 + tr };
                let lim = [0.0, 0.0, bw, bh];
                (0..4).any(|k| {
                    let over = if k < 2 { n[k] - 0.5 < lim[k] } else { n[k] + 0.5 > lim[k] };
                    let on = if k < 2 { dev(k, n[k]) >= 0.0 } else { dev(k, n[k]) <= if k == 2 { tw } else { th } };
                    over && on
                })
            } else { past };
            self.crop_fill = interpolation == 1 && !self.blending && past;
            // A composite drawn through an intermediate packs the crop's placed rect, the image rect within the bitmap
            // rounded out and cut to the target, into the frame atlas (VM DDIs: r30 42157's SOURCE_OUT crop in a 48x3 slot
            // at (0,0) before a brush's cells and a DrawBitmap's placement; r30 42559's MASK_INVERT crop in a 3x4 one, the
            // image rect past the bitmap cut).
            if !matches!(composite, 0 | 9 | 10 | 11) {
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let r = [offset[0] + (n[0].max(0.0) - n[0]), offset[1] + (n[1].max(0.0) - n[1]), offset[0] + (n[2].min(bw) - n[0]), offset[1] + (n[3].min(bh) - n[1])];
                let d = self.device_clip_rect(r);
                let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f32, t.desc.height as f32));
                let q = [d[0].floor().max(0.0), d[1].floor().max(0.0), d[2].ceil().min(tw), d[3].ceil().min(th)];
                // Opening the set, the slot fixes its format at the buffer precision; joining an open one, it raises it only by
                // the bitmap's own format, its graph's (VM DDI and probes of r30 42483: a BGRA8 bitmap's SOURCE_OUT crop at
                // precision 3 leaves two precision-0 fills' 8-bit set as it was, an HQ DrawBitmap after it drawn as at precision
                // 0; first in the set, the HQ DrawBitmap after it draws as at 3).
                let own = crate::effects::format_precision(bitmap.format);
                let joins = if self.atlas.format == 0 { self.buffer_precision } else { own };
                if q[2] > q[0] && q[3] > q[1] && self.atlas.alloc((q[2] - q[0]) as i32, (q[3] - q[1]) as i32).is_some() {
                    self.join_set(joins);
                    self.atlas.precision = self.atlas.precision.max(joins);
                }
            }
            // An ANISOTROPIC crop's fill books its frame-atlas slot when an edge of its rect is fractional ([`Self::aniso_slot`]).
            // Past the bitmap that rect is rounded out (above), yet under SOURCE_OVER the crop still realizes its quad into the
            // frame atlas over it, cut to the target, when the content's own edges are fractional (VM DDI of r30 42517: op 6's
            // crop of a 7x7 bitmap at unit scale, the image rect past the bitmap on every side, is a 10x7 slot at (0,0), and an
            // HQ fill's pass after it lands at x 10; VM probes: under PLUS and SOURCE_COPY that pass stays at x 0; a suite
            // scene's crop inside its bitmap takes its 4x2 slot once, at x 120 between two brushes' cells). A shrinking crop
            // has mips, which keep its graph out of the set (op 12 there).
            // ponytail: a crop whose content edges are whole books nothing, as the magnifying ANISO DrawBitmap; unprobed here.
            if interpolation == 4 && composite == 0 && axis && m[0] >= 1.0 && m[3] >= 1.0 {
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let o = [n[0].max(0.0), n[1].max(0.0), n[2].min(bw), n[3].min(bh)];
                let dev = |k: usize, v: f32| { let (sc, tr) = if k & 1 == 0 { (m[0], m[4]) } else { (m[3], m[5]) }; sc * v as f64 + tr };
                let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f64, t.desc.height as f64));
                let r = [dev(0, crop[0]).max(0.0), dev(1, crop[1]).max(0.0), dev(2, crop[2]).min(tw), dev(3, crop[3]).min(th)];
                let fill_books = self.state.aa != 1 && r.iter().any(|v| v.fract() != 0.0);
                if !fill_books && r[0] < r[2] && r[1] < r[3] && (0..4).any(|k| dev(k, offset[k & 1] + (o[k] - n[k & 1])).fract() != 0.0) {
                    let _ = self.atlas_alloc((r[2].ceil() - r[0].floor()) as i32, (r[3].ceil() - r[1].floor()) as i32);
                }
            }
            // A magnifying HIGH_QUALITY_CUBIC crop under SOURCE_OVER resamples into its slot of the frame atlas over its fill rect
            // rounded out (VM DDI of r30 42458: a 1.7x2.5 crop of a 10x4 bitmap at 144 dpi, its 4x4 placement at (0, 0), a later
            // rotated HQ DrawImage's quad beside it at x 4).
            if interpolation == 5 && composite == 0 && axis && m[0] >= 1.0 && m[3] >= 1.0 {
                let dev = |k: usize, v: f32| { let (sc, tr) = if k & 1 == 0 { (m[0], m[4]) } else { (m[3], m[5]) }; sc * v as f64 + tr };
                let (tw, th) = self.target.as_ref().map_or((0.0, 0.0), |t| (t.desc.width as f64, t.desc.height as f64));
                let r = [dev(0, crop[0]).floor().max(0.0), dev(1, crop[1]).floor().max(0.0), dev(2, crop[2]).ceil().min(tw), dev(3, crop[3]).ceil().min(th)];
                if r[0] < r[2] && r[1] < r[3] {
                    let size = [(r[2] - r[0]) as i32, (r[3] - r[1]) as i32];
                    if let Some(at) = self.atlas_alloc(size[0], size[1]) {
                        // Its slot holds the brush's sample at each pixel of the rect, a byte (VM ring readback of r30 42458: the 4x4
                        // slot equal to ours texel for texel).
                        let fr = [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32];
                        let own = std::rc::Rc::new(brush.clone());
                        let sample = move |x: i32, y: i32| own.brush.source_at_rect(fr[0] + x as f32 + 0.5, fr[1] + y as f32 + 0.5, true, fr).map(|v| v.round_ties_even().clamp(0.0, 255.0) / 255.0);
                        let index = FRAME_SET.with(|f| { let set = f.borrow(); let mut set = set.borrow_mut(); let i = set.len(); set.record(1, at, size, std::rc::Rc::new(sample.clone())); i });
                        // Its fill onto the target is a root draw of the set, which waits for the set to render: what a later draw
                        // of the set drew over its slot by then is what it blits (VM: r30 42458's crop under a rotated HQ
                        // DrawImage's quad, which spills over the slot).
                        let (state, dpi, precision, brush) = (self.state, self.dpi, self.buffer_precision, brush.clone());
                        let dc_rect = [dev(0, crop[0]), dev(1, crop[1]), dev(2, crop[2]), dev(3, crop[3])];
                        let bounds = [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32];
                        self.deferred.push((bounds, Box::new(move |dc: &mut DeviceContext| {
                            let saved = (dc.state, dc.dpi, dc.buffer_precision, dc.crop_fill);
                            (dc.state, dc.dpi, dc.buffer_precision, dc.crop_fill) = (state, dpi, precision, true);
                            let before = dc.target.as_ref().map(|t| t.data.clone());
                            dc.fill_crop_with_brush(crop, composite, &brush);
                            (dc.state, dc.dpi, dc.buffer_precision, dc.crop_fill) = saved;
                            if let (Some(before), Some(t)) = (before, dc.target.as_mut()) {
                                let set = FRAME_SET.with(|f| f.borrow().clone());
                                let set = set.borrow();
                                for y in 0..size[1] {
                                    for x in 0..size[0] {
                                        let own = sample(x, y);
                                        let Some(v) = set.over_after(index, 1, at[0] + x, at[1] + y, own) else { continue };
                                        // Where the later draw left the texel as it was, the fill already drew it.
                                        if v.iter().zip(own).all(|(a, b)| (a * 255.0).round_ties_even() == (b * 255.0).round_ties_even()) { continue; }
                                        if crate::effects::plan::future_debug() { eprintln!("REBLIT ({x},{y}) {:?}", v.map(|c| (c * 255.0).round())); }
                                        crop_slot_blit(t, &before, [fr[0] as i32 + x, fr[1] as i32 + y], dc_rect, v);
                                    }
                                }
                            }
                        })));
                        self.crop_fill = false;
                        return;
                    }
                }
            }
            let image_quad = crate::brush::HQ_IMAGE_QUAD.with(|c| c.replace(interpolation == 5 && !axis));
            self.fill_crop_with_brush(crop, composite, &brush);
            crate::brush::HQ_IMAGE_QUAD.with(|c| c.set(image_quad));
            self.crop_fill = false;
            return;
        }
        if own_placement && self.nan_fast_placement(offset, interpolation, true) {
            if matches!(composite, 10 | 11) {
                self.composite_empty(10);
            }
            return;
        }
        let fast = m[..4] == [1.0, 0.0, 0.0, 1.0] && interpolation != 3 && fast_whole(p[0]) && fast_whole(p[1]);
        if hq_overflow {
            self.process_new_error(E_INVALIDARG);
            return;
        }
        let p = if fast { p.map(f32::round) } else { p };
        // A non-finite device transform (or placed origin) can't place the image: native realizes it
        // empty and composites that — BOUNDED_SOURCE_COPY keeps the backdrop (fuzz 9222, m[1]=-inf),
        // the destination-zeroing modes clear it (recap9 11709's SOURCE_OUT under ty=inf).
        if !m.iter().all(|v| v.is_finite()) || !p.iter().all(|v| v.is_finite()) {
            self.composite_empty(composite);
            return;
        }
        // BOUNDED_SOURCE_COPY without an imageRectangle: the fast image-draw path (unit device scale, device
        // position within 1/32 of a whole pixel) copies over the whole clip even for an image wholly
        // outside it. Off that path native copies only when the image reaches the target, and then draws
        // the bounded-copy geometry below over the whole target (bm11-* probes, DDI dump of d192-int-in).
        let mut slow11 = false;
        if composite == 11 && source.is_none() {
            if interpolation == 3 || !(m[..4] == [1.0, 0.0, 0.0, 1.0] && fast_whole(p[0]) && fast_whole(p[1])) {
                let (w, h) = (bitmap.width as f32, bitmap.height as f32);
                let c = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]].map(|[x, y]| apply(&m, offset[0] + x, offset[1] + y));
                let [cl, ct, cr, cb] = self.reach_rect();
                let lo = |k: usize| c.iter().map(|q| q[k]).fold(f32::INFINITY, f32::min);
                let hi = |k: usize| c.iter().map(|q| q[k]).fold(f32::NEG_INFINITY, f32::max);
                // Native realizes the scaled source as an intermediate of round(deviceFootprint) texels
                // per axis; when BOTH axes round to 0 the intermediate is 0×0 (empty), and SOURCE_COPY of
                // an empty source replaces the whole bounded region (the target, no image rect) with
                // transparent. That fires only when the empty intermediate, at the image's rounded device
                // position, lies inside that region (sc131: at 1e-6 it clears at (10,10) but keeps the backdrop
                // at x 31.8 of 32, or past any edge); a singular transform clears nothing (sc130, r27 32417).
                // The footprint is the source size under the transform's LINEAR part only: a huge
                // offset (3.4e38) would lose the size to f32 precision in the placed corners. VM-probed:
                // empty iff round(w·scale)==0 && round(h·scale)==0 (fuzz r20 25584, an 11×3 bitmap at 1e-6;
                // a 0.8px-wide footprint still draws, 0.4px wipes — round at 0.5, both axes).
                if m[0] * m[3] - m[1] * m[2] == 0.0 {
                    return;
                }
                let lc = [[0.0, 0.0], [w as f64, 0.0], [0.0, h as f64], [w as f64, h as f64]]
                    .map(|[x, y]| [m[0] * x + m[2] * y, m[1] * x + m[3] * y]);
                let ext = |k: usize| lc.iter().map(|q| q[k]).fold(f64::NEG_INFINITY, f64::max)
                    - lc.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min);
                if (ext(0) as f32).round() == 0.0 && (ext(1) as f32).round() == 0.0 {
                    let q = [p[0].round(), p[1].round()];
                    if !(cl <= q[0] && q[0] < cr && ct <= q[1] && q[1] < cb) {
                        return;
                    }
                    let r = [cl as i32, ct as i32, cr as i32, cb as i32];
                    if let Some(t) = self.target.as_ref() {
                        let mut inter = t.clone();
                        inter.data.fill(0);
                        self.composite_over_target(&inter, 10, Some(r));
                    }
                    return;
                }
                // Axis-aligned, the copy fires when a pixel centre falls inside the image rect grown by the
                // filter's footprint, texels·scale + pixels of (0,0) NEAREST, (0.5,0) LINEAR, (1.5,0) CUBIC/HQ,
                // (0.5,0.5) MULTI_SAMPLE_LINEAR, (0.5,1) ANISOTROPIC (bm11 reach probes at scale 1.25 and 2.5).
                let reach = if m[1] == 0.0 && m[2] == 0.0 {
                    let (rt, rp) = [(0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (0.5, 0.5), (0.5, 1.0), (1.5, 0.0)][interpolation.min(5) as usize];
                    let axis = |k: usize, c0: f32, c1: f32| {
                        let r = rt * (if k == 0 { m[0] } else { m[3] }).abs() as f32 + rp;
                        ((lo(k) - r - 0.5).floor() + 1.0).max(c0) <= ((hi(k) + r - 0.5).ceil() - 1.0).min(c1 - 1.0)
                    };
                    axis(0, cl, cr) && axis(1, ct, cb)
                } else {
                    lo(0) < cr && lo(1) < cb && hi(0) > cl && hi(1) > ct
                };
                if !reach {
                    return;
                }
                slow11 = true;
            }
        }
        // An unscaled draw at a fractional offset resamples like a scaled one in every filtered mode, not
        // only LINEAR (a unit-triangle WARP draw, traced for r5 5077's 13×8 and an 8×8; CUBIC, ANISOTROPIC
        // and HQ cubic VM probes, r19 24025 24820, r20 25766).
        let frac_linear = interpolation != 0 && (p[0].fract() != 0.0 || p[1].fract() != 0.0);
        // Unscaled, a LINEAR power-of-two-wide texture whose height is not a power of two is the WARP draw below
        // (r5 5028's 1×11, traced), not the fixed iterator. CUBIC and HQ resample as for any other shape (sc173: an 8×18
        // and a 16×18 bitmap at a fractional offset; r27 32199).
        let unit_draw = frac_linear && interpolation == 1 && matches!(composite, 0 | 9) && m[..4] == [1.0, 0.0, 0.0, 1.0]
            && bitmap.width.is_power_of_two() && !bitmap.height.is_power_of_two();
        // PLUS and SOURCE_COPY under an axis-aligned non-unit scale draw this same textured rect, with an
        // ADD blend / replacing the target (dimg-sc-* probes; 9-corpus seed 306 at dpi 120). PLUS NEAREST is
        // the WARP point draw below instead; SOURCE_COPY NEAREST is this rect's AlphaBlt DDA too (traced
        // dimg-sc-copy-n-w2: a 16.16 blit kernel, no triangle setup, its top tie row excluded). Unscaled at
        // a fractional offset PLUS LINEAR is SOURCE_OVER's draw with ADD too, the unit triangle included
        // (dplus-frac-*, r7 8089), and SOURCE_COPY's CUBIC, ANISOTROPIC and HQ cubic resample through this rect as
        // well (sc213: Δ13-34 as a copy, exact this way; r27 32850). Its LINEAR is the slow WARP draw below.
        let axis_scaled = matches!(composite, 9 | 10) && (interpolation != 0 || composite == 10) && m[1] == 0.0 && m[2] == 0.0 && m[..4] != [1.0, 0.0, 0.0, 1.0]
            || composite == 9 && frac_linear && m[..4] == [1.0, 0.0, 0.0, 1.0] && !unit_draw
            || composite == 10 && frac_linear && m[..4] == [1.0, 0.0, 0.0, 1.0] && matches!(interpolation, 2 | 4 | 5);
        // MULTI_SAMPLE_LINEAR is never the fast path's copy: unscaled under any composite it is the same four-tap
        // textured rect as scaled, its taps reading transparent past the image (bmfast-ms-c0-near, msu-*, msl-whole-*:
        // native softens even at a whole offset). SOURCE_COPY draws it here, BOUNDED_SOURCE_COPY as its slow copy
        // above, the other modes through the intermediate below.
        let msl_unscaled = interpolation == 3 && matches!(composite, 0 | 9 | 10);
        // CUBIC, MULTI_SAMPLE_LINEAR, ANISOTROPIC and HQ cubic under a slow-path composite resample through
        // the same sampler as the source-over draw, into a transparent intermediate the mode then composites
        // (VM probes: SOURCE_IN/OUT and MASK_INVERT edges maxd 19-36 -> 1; r23 28044, 28075's ring).
        let filtered_slow = interpolation >= 2 && !matches!(composite, 0 | 9 | 10 | 11) && m[1] == 0.0 && m[2] == 0.0
            && (m[..4] != [1.0, 0.0, 0.0, 1.0] || frac_linear || interpolation == 3);
        // A NEAREST SOURCE_OVER draw off the whole-pixel fast path fills the target with the bitmap as an image brush whose
        // matrix is the device transform with the DIP offset applied, not the DPI-folded placement we place by (VM: a 72-dpi
        // bitmap at dpi 144 lands at 6.25, where the folded chain gives 6.2499995 and moves ties and edge columns).
        let highp_target = self.target.as_ref().is_some_and(|t| crate::float::is_highp(t.desc.format));
        if source.is_none() && composite == 0 && interpolation == 0 && !fast && m[1] == 0.0 && m[2] == 0.0 && !highp_target
            && !crate::float::is_highp(bitmap.format)
        {
            if let Some(blit) = self.dip_place.and_then(|place| self.direct_nearest_blit(bitmap, place)) {
                let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
                let (w, h) = (buf.desc.width as i64, buf.desc.height as i64);
                for y in (blit.lo[1] as i64).max(0)..(blit.hi[1] as i64).min(h) {
                    for x in (blit.lo[0] as i64).max(0)..(blit.hi[0] as i64).min(w) {
                        let Some((tx, ty)) = blit.texel(x, y) else { continue };
                        let [r, g, b, a] = bitmap.texel_rgba(tx, ty);
                        let i = y as usize * buf.stride + x as usize * 4;
                        bitmap::over_premul_f(buf, i, [b, g, r, a], 1.0);
                    }
                }
                return;
            }
        }
        if source.is_none() && (composite == 0 && (m[..4] != [1.0, 0.0, 0.0, 1.0] || frac_linear) && !unit_draw || axis_scaled || msl_unscaled || filtered_slow) {
            use crate::effects::builtin::transform as tfx;
            let texmap = self.image_texmap(bitmap, offset, p, [0.0; 2], composite);
            let tex_dims = self.texture_dims(bitmap);
            let slow_matrix = self.image_brush_matrix(offset, composite);
            let vis = self.reach_rect();
            let copy_prim = self.state.blend == 1 && composite == 10;
            let framed = match (self.effect_atlas, self.effect_origin, self.hq_frame) {
                (true, Some(bl), Some((quad, slot, source))) if interpolation == 2 && m[1] == 0.0 && m[2] == 0.0 => Some((bl, quad, slot, source)),
                _ => None,
            };
            let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
            let (w, h) = (buf.desc.width, buf.desc.height);
            let input = if self.effect_atlas { tfx::Input::new(bitmap, 0, 0).in_atlas() } else { tfx::Input::new(bitmap, 0, 0) };
            // Native DrawImage ANISO retains the source mip format, then stores into the requested
            // output precision. Its UNORM8 sampler truncates before an 8-bit intermediate store.
            let input = if interpolation == 4 && self.buffer_precision != 0 { input.with_output_precision(self.buffer_precision) }
                else if crate::float::is_highp(buf.desc.format) { input.with_float_output() } else { input };
            let matrix = [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, p[0], p[1]];
            // The slow path (SOURCE_COPY here) places the image by its own device matrix (msltie-*-c10:
            // its 1.2499999 scale includes the footprint's tie pixel).
            let matrix = if composite == 10 { slow_matrix.unwrap_or(matrix) } else { matrix };
            let highp = crate::float::is_highp(bitmap.format) || crate::float::is_highp(buf.desc.format);
            let precision = if self.buffer_precision == 0 { if highp { 5 } else { 1 } } else { self.buffer_precision };
            let axis = matrix[1] == 0.0 && matrix[2] == 0.0;
            // Native HQ magnification and anisotropic minification use an atlas at the rounded
            // output bounds; their vertex attributes retain the original image coordinates.
            let placed_filter = (interpolation == 4 && (matrix[0] < 1.0 || matrix[3] < 1.0))
                || (interpolation == 5 && matrix[0] >= 1.0 && matrix[3] >= 1.0);
            // The HQ cubic magnification's slot in the frame's atlas: its output bounds rounded to nearest.
            let mut placed_rect: Option<[i32; 4]> = None;
            // The HQ placement of an effect's output is blitted onto the target from its frame-atlas slot
            // ([`bitmap::over_premul_blit_f`]).
            // The cubic placement of an effect's HQ output is stored in the frame
            // atlas before its byte source-over blit, including an unframed output.
            let mut slot_blit = self.hq_frame.is_some() && self.effect_atlas && interpolation == 2
                && !highp && precision <= 1;
            let realized = if placed_filter && axis {
                let mode = if interpolation == 5 { tfx::Interp::Cubic } else { tfx::Interp::from_mode(interpolation) };
                let m44 = [matrix[0] as f64, matrix[1] as f64, 0.0, 0.0, matrix[2] as f64, matrix[3] as f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, p[0] as f64, p[1] as f64, 0.0, 1.0];
                // The atlas starts at the Scale primitive's top-left corner, which ANISOTROPIC rounds
                // out (floor) and HQ cubic to nearest (aniso trace: native's quad spans y 0..62 of its
                // atlas, so the v plane's intercept is native's at the v·H = 5.0 ties).
                let extent = tfx::projective_extent(&input, m44, mode, tfx::Border::Soft);
                if interpolation == 5 {
                    placed_rect = extent.map(|(lo, hi)| [lo[0], lo[1], hi[0], hi[1]].map(|v| (v + 0.5).floor() as i32));
                }
                let lo = extent.map_or([0.0; 2], |(lo, _)| lo.map(|v| if interpolation == 4 { v.floor() } else { (v + 0.5).floor() }));
                // The HQ quad is clamped to the target, its atlas origin at the clamped corner.
                let lo = if interpolation == 5 { [lo[0].clamp(0.0, w as f32), lo[1].clamp(0.0, h as f32)] } else { lo };
                let vp = (interpolation == 5).then_some([0.0, 0.0, w as f32, h as f32]);
                let sample = tfx::affine_at_vp(&input, matrix, mode, tfx::Border::Soft, [-lo[0], -lo[1]], true, vp, false);
                // It draws into the frame's atlas set, whose format an earlier intermediate already fixed unless this one's
                // precision ranks above it: 8bpc sRGB joins an 8bpc UNORM set as UNORM (VM: r30 42226's HQ DrawImage at
                // precision 2 stores sRGB alone, UNORM after a DESTINATION_OVER DrawImage's 8-bit slot; 18 px to 0).
                let set = self.atlas.format;
                let precision = if set != 0 && crate::effects::prec_rank(set) >= crate::effects::prec_rank(precision) { set } else { precision };
                // An ANISOTROPIC minification's 8bpc atlas texels are blitted onto the target as a slot's are, the backdrop's
                // product rounded on its own (VM DDI and INT3 of r30 42221: the quad in the frame atlas, a texel of alpha 8
                // over 239 lands on 8 + 232 = 240, where the output merger's single rounding gives 239).
                slot_blit = interpolation == 4 && precision <= 1 && !crate::float::is_highp(buf.desc.format);
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, |x, y| {
                    let value = sample(x, y);
                    if self.buffer_precision == 0 { value } else { crate::effects::quantize_to(precision, value) }
                })
            } else if let Some((bl, quad, slot, source)) = framed.filter(|_| { slot_blit = !crate::float::is_highp(buf.desc.format) && matrix[0] > 0.0 && matrix[3] > 0.0; slot_blit }) {
                {
                    // Under a slow-path composite the quad is cut to that composite's intermediate, from the draw's device corner
                    // (VM DDI of r46 46347's HIGH_QUALITY_CUBIC DESTINATION_ATOP draw at (61.67, 29.35): the placement quad from
                    // device 60, where its 1.5-px reach began at 59).
                    let quad = if composite != 0 { [quad[0].max(p[0].floor() as i32), quad[1].max(p[1].floor() as i32), quad[2], quad[3]] } else { quad };
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, hq_placement_sampler(bitmap, matrix, bl, quad, slot, source))
                }
            } else if axis && matrix[0] > 0.0 && matrix[3] > 0.0 && matches!(interpolation, 0 | 1 | 2 | 3 | 5)
                && !(interpolation == 5 && (matrix[0] < 1.0 || matrix[3] < 1.0)) {
                let output_dpi = self.replay_target_dpi.unwrap_or(self.dpi);
                let direct_frame = self.effect_atlas && (0..2).all(|axis| {
                    let dpi = [output_dpi.0, output_dpi.1][axis];
                    (96.0 / dpi) * (1.0 / (96.0 * (1.0 / dpi))) == 1.0
                });
                let hq_quad = self.hq_frame.filter(|_| direct_frame).map(|(d, _, _)| [(d[2] - d[0]) as u32, (d[3] - d[1]) as u32]);
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, bitmap_image_axis(bitmap, matrix, interpolation, crate::float::is_highp(buf.desc.format), composite == 9, composite == 0, copy_prim, texmap, tex_dims, hq_quad.unwrap_or([w, h]), hq_quad.is_some()))
            } else if interpolation == 5 && axis && matrix[0] > 0.0 && matrix[3] > 0.0
                && (matrix[0] < 1.0 || matrix[3] < 1.0) {
                if matrix[0] > 1.0 || matrix[3] > 1.0 {
                    bitmap_image_hq_mixed(bitmap, matrix, w, h, precision)
                } else if let Some(sample) = (precision <= 1 && composite == 0 && !self.blending && !IN_CROP_ROUTE.with(|c| c.get()))
                    .then(|| hq_downscale_placed(&input, bitmap, matrix, precision, [w as i32, h as i32])).flatten() {
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, |x, y| sample(x, y))
                } else if matrix[4].fract() != 0.0 || matrix[5].fract() != 0.0 {
                    // At a fractional device offset native shrinks the bitmap at the origin, as the two Scale passes
                    // of its HQ downscale (the y axis, then x) over the shrunk extent padded to [-3, ⌈n·s⌉ + 2), and
                    // then places it with a third, HQ cubic Scale pass: the whole translation, at unit scale. At a
                    // whole offset that last pass is a plain copy (DDI: three draws against two; sc211's ×0.75
                    // probes Δ67 → 1, r27 32400).
                    let ext = [(bitmap.width as f32 * matrix[0]).ceil() as i32, (bitmap.height as f32 * matrix[3]).ceil() as i32];
                    let bounds = [-3, -3, ext[0] + 2, ext[1] + 2];
                    let down = tfx::hq_downscale(&input, [matrix[0], 0.0, 0.0, matrix[3], 0.0, 0.0], 0.0, tfx::Border::Soft, bounds, precision);
                    let mid = tfx::Input::new(&down, bounds[0], bounds[1]).in_atlas();
                    let mid = if precision > 1 { mid.with_float_output() } else { mid };
                    let sample = tfx::affine_at(&mid, [1.0, 0.0, 0.0, 1.0, matrix[4], matrix[5]], tfx::Interp::HqCubic(0.0), tfx::Border::Soft, [0.0; 2], true);
                    // The placement renders into its own target at the buffer precision, which is what reaches the 8-bit
                    // target (DDI g52: a 16x16 R16G16B16A16_FLOAT target at precision 4, then copied to BGRA8; r27 32282).
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, precision > 1, |x, y| if precision > 2 { crate::effects::quantize_to(precision, sample(x, y)) } else { sample(x, y) })
                } else {
                    tfx::hq_downscale(&input, matrix, 0.0, tfx::Border::Soft, [0, 0, w as i32, h as i32], precision)
                }
            } else if interpolation == 4 {
                let local = [matrix[0], matrix[1], matrix[2], matrix[3], 0.0, 0.0];
                // A composite Direct2D draws through an intermediate resamples into one as a BlendImage does into its slot:
                // over the image's device bounds within the clip, its quad, planes and pixel quads in that intermediate's
                // frame (VM INT3 of r30 42361's ANISOTROPIC SOURCE_OUT draw: the intermediate at (39, 33), its 2x2 quad
                // (55, 56) differencing a footprint of 0.9999994 and so one tap, where the target-frame quad (56, 57)
                // differenced 1.0000005 and took two).
                // (An empty clip leaves no intermediate: the draw then keeps the target's frame.)
                let through = !matches!(composite, 0 | 9 | 10 | 11) && vis[0] <= vis[2] && vis[1] <= vis[3];
                let viewport = if through { vis } else { [0.0, 0.0, w as f32, h as f32] };
                let sample = tfx::affine_at_vp(&input, local, tfx::Interp::Anisotropic, tfx::Border::Soft, p, axis, Some(viewport), self.blending || through);
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, |x, y| {
                    let value = sample(x - p[0], y - p[1]);
                    if self.buffer_precision == 0 { value } else { crate::effects::quantize_to(precision, value) }
                })
            } else if interpolation == 1 && !axis && !highp && composite == 0 {
                // A rotated or skewed LINEAR SOURCE_OVER draw is WARP's textured draw with the bitmap brush's texcoord
                // rows (diag(size)·B·W inverted by one reciprocal determinant, fitted over the unit triangle, as the
                // geometry sampler's), over the image grown by half a texel with a transparent border; the address
                // floors a power-of-two dimension and rounds another, and the sample is stored truncated. The
                // transform sampler's quad planes land a Q8 step off in places (sc113: 24 px; sc110: the same for an
                // identity ColorMatrix, which draws as its bitmap).
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let row = crate::warp::plane::warp_fit_affine(&crate::brush::invert(&[matrix[0] * bw, matrix[1] * bw, matrix[2] * bh, matrix[3] * bh, matrix[4], matrix[5]]));
                let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
                let out = brush_node_rect(&matrix, bw, bh);
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, |x, y| {
                    let u = [row[0] * x + (row[2] * y + row[4]), row[1] * x + (row[3] * y + row[5])];
                    if !(x > out[0] && y > out[1] && x < out[2] && y < out[3]) { return [0.0; 4]; }
                    let q = |t: f32, n: f32, pow2: bool| {
                        let a = (t.clamp(-10.0, 10.0) * n - 0.5) * 256.0;
                        let q = if pow2 { a.floor() } else { a.round_ties_even() } as i32;
                        (q >> 8, q & 255)
                    };
                    let pow2 = [bitmap.width.is_power_of_two(), bitmap.width.is_power_of_two() && bitmap.height.is_power_of_two()];
                    let (qx, qy) = (q(u[0], bw, pow2[0]), q(u[1], bh, pow2[1]));
                    let v: [f32; 4] = core::array::from_fn(|ch| (tex.bilinear_v128([crate::sampling::Extend::Transparent; 2], ch, qx, qy) >> 7) as f32 / 255.0);
                    [v[2], v[1], v[0], v[3]]
                })
            } else if interpolation == 3 && !axis && !highp && composite == 0 {
                // A rotated or skewed MULTI_SAMPLE_LINEAR SOURCE_OVER draw is the same textured draw with the bitmap brush,
                // its four taps the brush's off its normalized rows, over the image grown by half a texel with a
                // transparent border, the sample stored as a byte (VM: a 7x6 bitmap under a 1.0 x 0.198 skew, 9 px at up to
                // 34 to 0, and at a unit y scale 39 px to 0, where the transform sampler's quad planes ran off; r30 42335
                // 9 to 0, 42042 33 to 0).
                // It fills every pixel of the brush's output rect at full coverage: the bitmap's pixel rect grown by half a
                // texel, mapped through the matrix, its box's low edges rounded to nearest and its high ones less a half up
                // (d2d1's brush transform node; VM traps of r30 42333's 25x1 draw: the fill's clip (24, 47, 32, 48), whose
                // (25, 47) lies a third of a pixel past the grown image, and of 42042's: (41, 10, 64, 14)).
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                // An effect's output is read from its atlas, a power of two at least 512 square whose texel (0, 0) is the
                // draw's need corner ([`Self::effect_frame`]; VM: r46 46063's Invert drawn so, the fill's plane over 512 with
                // the output 30 rows in): the brush samples that atlas, its address flooring.
                let (src, smatrix) = match self.effect_frame.filter(|_| self.effect_atlas) {
                    Some(f) => {
                        let n = ((bitmap.width as i32 - f[0]).max(bitmap.height as i32 - f[1]).max(1) as u32).next_power_of_two().max(512);
                        let mut px = vec![0u8; (n * n * 4) as usize];
                        for y in 0..bitmap.height as i32 {
                            for x in 0..bitmap.width as i32 {
                                let (ax, ay) = (x - f[0], y - f[1]);
                                if ax < 0 || ay < 0 || ax >= n as i32 || ay >= n as i32 { continue; }
                                let s = ((y * bitmap.width as i32 + x) * 4) as usize;
                                let d = ((ay * n as i32 + ax) * 4) as usize;
                                px[d..d + 4].copy_from_slice(&bitmap.premul_bgra[s..s + 4]);
                            }
                        }
                        let (fx, fy) = (f[0] as f32, f[1] as f32);
                        let m = [matrix[0], matrix[1], matrix[2], matrix[3], matrix[4] + (fx * matrix[0] + fy * matrix[2]), matrix[5] + (fx * matrix[1] + fy * matrix[3])];
                        (crate::bitmap::Bitmap { width: n, height: n, premul_bgra: px, ..bitmap.clone() }, m)
                    }
                    None => (bitmap.clone(), matrix),
                };
                let mut brush = Brush::bitmap_source(src, &smatrix, [0, 0], 3, 1.0);
                if let Brush::Bitmap { extend, .. } = &mut brush { *extend = [crate::sampling::Extend::Transparent; 2]; }
                let out = brush_node_rect(&matrix, bw, bh);
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, |x, y| {
                    if !(x > out[0] && y > out[1] && x < out[2] && y < out[3]) { return [0.0; 4]; }
                    let v = brush.source_at_rect(x, y, true, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]).map(|c| (c.clamp(0.0, 255.0)).round_ties_even() / 255.0);
                    [v[2], v[1], v[0], v[3]]
                })
            } else if interpolation == 5 && !axis {
                hq_rotated_image(bitmap, [0; 2], matrix, w, h, precision, highp, false, false, [0; 2], None)
            } else {
                tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp,
                    tfx::affine_at(&input, matrix, tfx::Interp::from_mode(interpolation), tfx::Border::Soft, [0.0; 2], axis))
            };
            // A HIGH_QUALITY_CUBIC effect placement (its CUBIC draw of the realized need) renders into its slot of the frame
            // atlas before it composites, where a
            // later draw's tap past its own slot reads it ([`crate::effects::plan::AtlasSet::texel`]; VM readbacks of r30
            // 42832: an effect's 12x17 placement at the frame atlas's origin, read by the next fill's cubic at column 11).
            if let Some((d, at, _)) = self.hq_frame {
                let img = std::rc::Rc::new(realized.clone());
                FRAME_SET.with(|f| f.borrow().borrow_mut().record(1, at, [d[2] - d[0], d[3] - d[1]], std::rc::Rc::new(move |x, y| {
                    let (px, py) = (d[0] + x, d[1] + y);
                    if px < 0 || py < 0 || px >= img.width as i32 || py >= img.height as i32 { return [0.0; 4]; }
                    let [r, g, b, a] = img.texel_rgba(px, py);
                    [b, g, r, a]
                })));
            }
            if filtered_slow && !crate::float::is_highp(buf.desc.format) {
                let mut inter = buf.clone();
                inter.data.fill(0);
                // The intermediate holds only the image's device rect rounded out: the filter's spill past
                // it stays transparent (r19 24197's XOR beside the target edge; DEST_OVER/ATOP probes).
                let (xs, ys) = ([matrix[4], matrix[4] + matrix[0] * bitmap.width as f32], [matrix[5], matrix[5] + matrix[3] * bitmap.height as f32]);
                let (x0, x1, y0, y1) = (xs[0].min(xs[1]).floor(), xs[0].max(xs[1]).ceil(), ys[0].min(ys[1]).floor(), ys[0].max(ys[1]).ceil());
                // A CUBIC or MULTI_SAMPLE_LINEAR draw resamples in its slot of the frame's atlas under the replay's brush,
                // as the LINEAR one does: the plane is fitted at the atlas origin, the slot's offset carried through the
                // DPI round trip (r27 32025: MSL's taps on the device plane land a Q8 step off native's atlas).
                let slot_rect = Self::atlas_visible([x0, y0, x1, y1].map(|v| v as i32), vis);
                let replay = (matches!(interpolation, 2 | 3) && axis && matrix[0] > 0.0 && matrix[3] > 0.0 && !highp && !self.effect_atlas)
                    .then(|| self.atlas.next(slot_rect[2] - slot_rect[0], slot_rect[3] - slot_rect[1])).flatten()
                    .and_then(|slot| self.dip_place.and_then(|place| self.replay_brush(place, [(slot[0] - slot_rect[0]) as f32, (slot[1] - slot_rect[1]) as f32]))
                        .map(|r| (slot, r)));
                let replay = replay.map(|(slot, (rs, ro, rk))| {
                    let row = hw_bitmap_row(tex_dims.map(|v| v as f32), [rs[0], 0.0, 0.0, rs[1], ro[0], ro[1]], [rk[0], 0.0, 0.0, rk[1], 0.0, 0.0]);
                    // The textured rect of the image's soft border, as for the target-space resample: MSL's taps reach
                    // half a texel, CUBIC's one and a half.
                    let (n, sc, of) = ([bitmap.width as f32, bitmap.height as f32], [matrix[0], matrix[3]], [matrix[4], matrix[5]]);
                    let pad = if interpolation == 3 { 0.5 } else { 1.5 };
                    let rect: [f32; 4] = [(of[0] - pad * sc[0] + 0.5).floor(), (of[1] - pad * sc[1] + 0.5).floor(),
                        (of[0] + (n[0] + pad) * sc[0] - 0.5).ceil(), (of[1] + (n[1] + pad) * sc[1] - 0.5).ceil()];
                    (crate::warp::plane::warp_fit_affine(&row), [slot_rect[0] - slot[0], slot_rect[1] - slot[1]], rect, row)
                });
                let texd = tex_dims.map(|v| v as f32);
                let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
                let quantize = |v: [f32; 4]| v.map(|c| (c.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8);
                let msl = replay.filter(|_| interpolation == 3).map(|(.., row)| {
                    let mut brush = Brush::bitmap_source(bitmap.clone(), &matrix, [0, 0], 3, 1.0);
                    if let Brush::Bitmap { extend, .. } = &mut brush { *extend = [crate::sampling::Extend::Transparent; 2]; }
                    brush.set_vs_row(row);
                    brush
                });
                let px = |x: i32, y: i32| -> [u8; 4] {
                    match replay {
                        Some((fit, org, rect, _)) => {
                            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                            if cx < rect[0] || cy < rect[1] || cx >= rect[2] || cy >= rect[3] { return [0; 4]; }
                            let (ax, ay) = ((x - org[0]) as f32 + 0.5, (y - org[1]) as f32 + 0.5);
                            if let Some(brush) = &msl {
                                return quantize(brush.source_at_rect(ax, ay, true, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]).map(|c| c / 255.0));
                            }
                            let u = [fit[0] * ax + (fit[2] * ay + fit[4]), fit[1] * ax + (fit[3] * ay + fit[5])];
                            let v = tex.sample_hqcubic_in([crate::sampling::Extend::Transparent; 2], u, [u[0] * texd[0], u[1] * texd[1]], tex_dims);
                            quantize(v.map(|c| (c * 255.0).round_ties_even() / 255.0))
                        }
                        None => { let [r, g, b, a] = realized.texel_rgba(x, y); quantize([b, g, r, a]) }
                    }
                };
                for y in 0..h { for x in 0..w {
                    if !((x0..x1).contains(&(x as f32)) && (y0..y1).contains(&(y as f32))) { continue; }
                    let i = y as usize * inter.stride + x as usize * 4;
                    inter.data[i..i + 4].copy_from_slice(&px(x as i32, y as i32));
                }}
                let spill = |x: i32, y: i32| px(x, y);
                // The filter reaches 1.5 texels past the image (2 for the HQ cubic's prefilter), plus the pixel it lands in.
                let reach = (2.0 * matrix[0].abs().max(matrix[3].abs())).ceil() as i32 + 1;
                self.atlas_composite(&inter, [x0, y0, x1, y1].map(|v| v as i32), composite, Some((&spill, reach.clamp(1, 64))), slot_precision);
                return;
            }
            // A SOURCE_OVER HQ cubic magnification is resampled into its slot of the frame's atlas and composited from
            // there (DDI: a 24x16 slot at atlas texel 0, the next slow-path image's slot after it), so a later image's
            // filter reach landing on the slot shows in it.
            if let (Some(rect), 0, false) = (placed_rect, composite, crate::float::is_highp(buf.desc.format)) {
                let mut inter = buf.clone();
                inter.data.fill(0);
                for y in rect[1].max(0)..rect[3].min(h as i32) { for x in rect[0].max(0)..rect[2].min(w as i32) {
                    let [r, g, b, a] = realized.texel_rgba(x, y);
                    let i = y as usize * inter.stride + x as usize * 4;
                    inter.data[i..i + 4].copy_from_slice(&[b, g, r, a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8));
                }}
                self.atlas_composite(&inter, rect, 0, None, slot_precision);
                return;
            }
            if crate::float::is_highp(buf.desc.format) {
                let pixels: Vec<[f32; 4]> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y)))
                    .map(|(x, y)| realized.texel_rgba(x as i32, y as i32)).collect();
                crate::float::FloatTarget::new(buf).blit(&pixels, w as i32, h as i32, 0, 0);
            } else {
                // SOURCE_COPY issues its textured draw only when the image's exact device rect meets the
                // target; past an edge it copies transparent over the whole target (DDI: no draw, only the
                // clear; SOURCE_COPY reach probes: LINEAR/CUBIC 15.95 draws, 16.05 does not).
                let (xs, ys) = ([matrix[4], matrix[4] + matrix[0] * bitmap.width as f32], [matrix[5], matrix[5] + matrix[3] * bitmap.height as f32]);
                let miss = composite == 10 && axis && !(xs[0].min(xs[1]) < w as f32 && xs[0].max(xs[1]) > 0.0 && ys[0].min(ys[1]) < h as f32 && ys[0].max(ys[1]) > 0.0);
                // An image the target or a clip cuts copies only its device rect rounded out: the filter's
                // spill past it stays transparent. One wholly inside keeps its spill (SOURCE_COPY cubic
                // probes: the image across the right, left or bottom edge or a clip, vs wholly inside).
                let (lo, hi) = ([xs[0].min(xs[1]), ys[0].min(ys[1])], [xs[0].max(xs[1]), ys[0].max(ys[1])]);
                let cut = composite == 10 && axis && !(lo[0] >= vis[0] && lo[1] >= vis[1] && hi[0] <= vis[2] && hi[1] <= vis[3]);
                let snap = |v: f32| (v * 256.0).round_ties_even() / 256.0; // the rect's edges on the 1/256 grid
                let (cx0, cy0, cx1, cy1) = (snap(lo[0]).floor(), snap(lo[1]).floor(), snap(hi[0]).ceil(), snap(hi[1]).ceil());
                // A PLUS HQ cubic magnification renders at its device position in a target-sized region of the frame's atlas,
                // at its origin (DDI: the image at atlas texel (29, 48), the next draw's slot at x 96 on a 96-wide target).
                if composite == 9 && placed_rect.is_some() {
                    // The target is borrowed here: [`Self::atlas_alloc`] by its fields.
                    if self.atlas.alloc(w as i32, h as i32).is_some() { self.atlas.precision = self.atlas.precision.max(slot_precision); }
                }
                for y in 0..h { for x in 0..w {
                    let outside = cut && !((cx0..cx1).contains(&(x as f32)) && (cy0..cy1).contains(&(y as f32)));
                    let [r, g, b, a] = if miss || outside { [0.0; 4] } else { realized.texel_rgba(x as i32, y as i32) };
                    let i = y as usize * buf.stride + x as usize * 4;
                    match composite {
                        9 => bitmap::add_premul_f(buf, i, [b, g, r, a]),
                        10 => buf.data[i..i + 4].copy_from_slice(&[b, g, r, a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)),
                        _ if slot_blit => bitmap::over_premul_blit_f(buf, i, [b, g, r, a]),
                        _ => bitmap::over_premul_f(buf, i, [b, g, r, a], 1.0),
                    }
                }}
            }
            return;
        }
        // Rotated/sheared transform (non-axis, non-singular) with a non-zero composite: native's
        // DrawImage slow path realizes the image through the same 2D-affine transform graph as the
        // source-over draw above (soft border), into a transparent target-sized intermediate, then
        // composites it with the requested mode (drawimage-bm-rot-05/-11, drawimage-bm-shear-12).
        // COPY/BOUNDED copy the whole target: the image is transparent outside its footprint.
        // A LINEAR draw under a non-fast composite is the same WARP draw into an intermediate whatever
        // the transform (composite probes cmpl-*: the axis-aligned resample was ±1 at a fractional offset).
        let slow_linear = interpolation == 1 && (!matches!(composite, 0 | 9 | 11) || unit_draw);
        // NEAREST under a slow-path composite (not SOURCE_OVER, PLUS, COPY or BOUNDED) is the same WARP
        // point draw, its unit triangle at the screen origin and its address floored (r9 14261's
        // SOURCE_OUT: the traced texture mapping is image_texmap's at origin 0; nptq-* probes).
        let slow_point = !matches!(composite, 0 | 9 | 10 | 11);
        let point = (matches!(composite, 9 | 10) || slow_point) && interpolation == 0 && m[..4] != [1.0, 0.0, 0.0, 1.0];
        // That block resamples into an 8-bit intermediate; on a float target an axis-aligned draw composites through
        // [`Self::blit_image`]'s float intermediate instead (a LINEAR DrawImage under DEST_OVER, SOURCE_OUT, DEST_ATOP,
        // XOR or SOURCE_COPY wrote 8-bit samples into the float target's buffer: inf and garbage).
        let float_axis = m[1] == 0.0 && m[2] == 0.0 && self.target.as_ref().is_some_and(|t| crate::float::is_highp(t.desc.format));
        if source.is_none() && !float_axis && slow_point && interpolation == 0 && !fast && m[1] == 0.0 && m[2] == 0.0 {
            if let Some((inter, rect)) = self.dip_place.and_then(|place| self.slow_nearest_intermediate(bitmap, place)) {
                self.atlas_composite(&inter, rect, composite, None, slot_precision);
                return;
            }
        }
        if source.is_none() && !float_axis && (slow11 || slow_linear || point || m[1] != 0.0 || m[2] != 0.0) && (m[0] * m[3] - m[1] * m[2]) != 0.0 {
            use crate::effects::builtin::transform as tfx;
            let reach = self.reach_rect();
            // The queued root draws wait for this draw's composite, after its intermediates have joined the set.
            let Some(saved) = self.target.take() else { return };
            let (w, h) = (saved.desc.width, saved.desc.height);
            let matrix = [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, p[0], p[1]];
            if crate::float::is_highp(saved.desc.format) {
                // A rotated or skewed draw on a float target resamples in float into a transparent float intermediate and
                // composites that. The 8-bit kernels below wrote bytes into the float buffer: inf and garbage. sc234:
                // NEAREST exact; CUBIC rings within 11/255 of native's.
                let input = tfx::Input::new(bitmap, 0, 0).with_float_output();
                let realized = if interpolation == 5 { hq_rotated_image(bitmap, [0; 2], matrix, w, h, 5, true, true, composite != 0, [0; 2], None) } else { tfx::to_bitmap_precision(w, h, 0.0, 0.0, true,
                    tfx::affine_at(&input, matrix, tfx::Interp::from_mode(interpolation), tfx::Border::Soft, [0.0; 2], false)) };
                let mut pixels: Vec<[f32; 4]> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| realized.texel_rgba(x as i32, y as i32)).collect();
                if interpolation == 1 && composite != 11 {
                    // LINEAR is the 8-bit path's WARP draw (unit-triangle planes at the device bbox's origin, the Q8
                    // address), its bilinear sample kept in float rather than stored `>> 7` (sc234: exact for every mode
                    // but BOUNDED_SOURCE_COPY, whose quad pieces keep the affine sampler: within 1.2/255).
                    let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                    let cs = [(0.0, 0.0), (bw, 0.0), (0.0, bh), (bw, bh)].map(|(x, y)| [matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5]]);
                    let lo = |k: usize| cs.iter().map(|c| c[k]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
                    let hi = |k: usize, n: u32| (cs.iter().map(|c| c[k]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32).min(n as i32);
                    let (bx0, by0, bx1, by1) = if composite == 10 { (0, 0, w as i32, h as i32) } else { (lo(0), lo(1), hi(0, w), hi(1, h)) };
                    let (ox, oy) = if matches!(composite, 0 | 9) { (0, 0) } else { (bx0, by0) };
                    let local = self.image_texmap(bitmap, offset, p, [ox as f32, oy as f32], composite);
                    let eval = |n: [f32; 6], x: f32, y: f32| [(x * n[0] + y * n[2]) + n[4], (x * n[1] + y * n[3]) + n[5]];
                    let tri = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0)].map(|(x, y)| eval(local, x, y));
                    let pu = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[0]));
                    let pv = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[1]));
                    let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
                    let q = |t: f32, n: f32, floor: bool| {
                        let a = (t.clamp(-10.0, 10.0) * n - 0.5) * 256.0;
                        let q = if floor { a.floor() } else { a.round_ties_even() } as i32;
                        (q >> 8, q & 0xff)
                    };
                    let v2 = bitmap.width.is_power_of_two() && bitmap.height.is_power_of_two();
                    pixels.iter_mut().for_each(|v| *v = [0.0; 4]);
                    for y in by0..by1 { for x in bx0..bx1 {
                        let (px, py) = ((x - ox) as f32 + 0.5, (y - oy) as f32 + 0.5);
                        let (u, v) = (px * pu[0] + (py * pu[1] + pu[2]), px * pv[0] + (py * pv[1] + pv[2]));
                        let (qx, qy) = (q(u, bw, bitmap.width.is_power_of_two()), q(v, bh, v2));
                        let s: [f32; 4] = core::array::from_fn(|ch| crate::sampling::norm_v128(tex.bilinear_v128([crate::sampling::Extend::Transparent; 2], ch, qx, qy)));
                        pixels[y as usize * w as usize + x as usize] = [s[2], s[1], s[0], s[3]];
                    }}
                }
                let mut inter = saved.clone();
                inter.data.fill(0);
                crate::float::FloatTarget::new(&mut inter).blit(&pixels, w as i32, h as i32, 0, 0);
                self.flush_deferred();
                self.target = Some(saved);
                let mode = if composite == 11 { 10 } else { composite };
                crate::float::FloatTarget::new({ self.flush_deferred(); self.target.as_mut() }.unwrap()).composite(&inter, mode, [0, 0, w as i32, h as i32]);
                return;
            }
            // The resample is WARP's geometry setup kernel, whose Q8 texel address rounds to nearest
            // (drawimage-bm-shear-12 exact).
            let mut inter = saved.clone();
            let mut ring_buf = saved.clone();
            ring_buf.data.fill(0);
            let mut ring_rect: Option<[i32; 4]> = None;
            if slow11 && interpolation == 0 && m[..4] == [1.0, 0.0, 0.0, 1.0] {
                // Unscaled NEAREST is a copy at the half-up rounded position (dcopy-c11-i0-*: 5.5 lands on 6,
                // where SOURCE_COPY's sampler drops the column instead).
                inter.data.fill(0);
                bitmap::draw_image(&mut inter, bitmap, p.map(|v| (v + 0.5).floor()), 0, Composite::SourceCopy);
            } else if interpolation != 1 && !point && !(slow11 && interpolation == 2 && !self.effect_atlas) {
                // Axis-aligned at a positive scale, CUBIC copies through the same textured draw as
                // SOURCE_COPY's and samples as it does; a magnified HIGH_QUALITY_CUBIC samples cubic from an
                // atlas placed at the output's rounded corner, as the source-over draw does (bm11 copy probes).
                let pos = slow11 && matrix[1] == 0.0 && matrix[2] == 0.0 && matrix[0] > 0.0 && matrix[3] > 0.0;
                let hq_mag = pos && interpolation == 5 && matrix[0] >= 1.0 && matrix[3] >= 1.0;
                let shared = pos && matches!(interpolation, 2 | 3) || hq_mag;
                let input = tfx::Input::new(bitmap, 0, 0).with_rne_address();
                let realized = if hq_mag {
                    let input = tfx::Input::new(bitmap, 0, 0);
                    let m44 = [matrix[0] as f64, 0.0, 0.0, 0.0, 0.0, matrix[3] as f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, p[0] as f64, p[1] as f64, 0.0, 1.0];
                    let lo = tfx::projective_extent(&input, m44, tfx::Interp::Cubic, tfx::Border::Soft).map_or([0.0; 2], |(lo, _)| lo.map(|v| (v + 0.5).floor()));
                    let sample = tfx::affine_at(&input, matrix, tfx::Interp::Cubic, tfx::Border::Soft, [-lo[0], -lo[1]], true);
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, |x, y| sample(x, y))
                } else if shared {
                    // The copy's whole-target quad covers MULTI_SAMPLE_LINEAR's whole tap reach, as PLUS's rect does.
                    // It places the image by its own device matrix, as SOURCE_COPY's draw does.
                    let placed = self.image_brush_matrix(offset, 10).unwrap_or(matrix);
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, bitmap_image_axis(bitmap, placed, interpolation, false, interpolation == 3, false, false,
                        self.image_texmap(bitmap, offset, p, [0.0; 2], 10), self.texture_dims(bitmap), [w, h], false))
                } else if interpolation == 5 {
                    // Its quad takes the frame atlas's next slot over the image's rounded-out device bounds.
                    let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                    let c = [[0.0, 0.0], [bw, 0.0], [0.0, bh], [bw, bh]].map(|[u, v]| [matrix[0] * u + matrix[2] * v + matrix[4], matrix[1] * u + matrix[3] * v + matrix[5]]);
                    let span = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil() - c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor();
                    let slot = crate::brush::hq_pass_slot(0, span(0) as i32, span(1) as i32).unwrap_or([0; 2]);
                    hq_rotated_image(bitmap, [0; 2], matrix, w, h, 1, false, false, true, slot, None)
                } else if interpolation == 2 {
                    // A rotated or skewed CUBIC draw is the image's rect filled with it as a bitmap brush: WARP's geometry op
                    // with the brush's CUBIC sampler through its normalized row, over the image grown by the cubic's reach
                    // with a transparent border (VM DDI of r27 32938's BlendImage under a skew: the extension's geometry
                    // op over the 9x5 bitmap, its row the brush's; 3 px to 0 where the transform sampler's quad ran off).
                    let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                    let mut brush = Brush::bitmap_source(bitmap.clone(), &matrix, [0, 0], 2, 1.0);
                    if let Brush::Bitmap { extend, .. } = &mut brush { *extend = [crate::sampling::Extend::Transparent; 2]; }
                    let out = brush_node_rect_grown(&matrix, bw, bh, 1.5);
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, false, |x, y| {
                        if !(x > out[0] && y > out[1] && x < out[2] && y < out[3]) { return [0.0; 4]; }
                        let v = brush.source_at(x, y, true).map(|c| c.clamp(0.0, 255.0) / 255.0);
                        [v[2], v[1], v[0], v[3]]
                    })
                } else {
                    tfx::to_bitmap_precision(w, h, 0.0, 0.0, false,
                        tfx::affine_at(&input, matrix, tfx::Interp::from_mode(interpolation), tfx::Border::Soft, [0.0; 2], false))
                };
                for y in 0..h { for x in 0..w {
                    let [r, g, b, a] = realized.texel_rgba(x as i32, y as i32);
                    let i = y as usize * inter.stride + x as usize * 4;
                    let q = |v: f32| if shared { (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8 } else { (v * 255.0).round() as u8 };
                    inter.data[i..i + 4].copy_from_slice(&[b, g, r, a].map(q));
                }}
            } else {
                // LINEAR is a WARP draw into the intermediate (SetupTriangleInternal2 traces of
                // drawimage-bm-rot-05/-11): texcoords are the inverse map normalized by the bitmap size,
                // the pixel kernel rounds its Q8 address to nearest and stores the sample truncated
                // (`>> 7`). Every mode but BOUNDED_SOURCE_COPY fits the plane over one unit triangle at
                // the device bbox's origin (SOURCE_COPY too, rot-15); BOUNDED_SOURCE_COPY draws the
                // target-covering quad (0.5, 1/16)..(w−0.5, h+1/16) as (BL, TL, TR), (BL, TR, BR),
                // frustum-clipped at the viewport, one plane per piece.
                let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
                let texmap = |o: [f32; 2]| self.image_texmap(bitmap, offset, p, o, composite);
                let eval = |n: [f32; 6], x: f32, y: f32| [(x * n[0] + y * n[2]) + n[4], (x * n[1] + y * n[3]) + n[5]];
                let device = texmap([0.0, 0.0]);
                let inv = |x: f32, y: f32| eval(device, x, y);
                let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
                // WARP's Q8 address: a power-of-two texture dimension floors, any other rounds to nearest
                // (bm11-d192-int-in / -d120-int-in: a 4×4 bitmap lands one weight below nearest).
                let sample = |u: f32, v: f32| -> [u8; 4] {
                    // A CUBIC BOUNDED_SOURCE_COPY of a bitmap draws the same target-covering pieces, each sampling cubic
                    // through its own texcoord plane (DDI: r27 32803's 18-vertex position-only mesh, the texcoord row in the
                    // VS constants; the unit-triangle fit SOURCE_COPY's draw uses lands an ulp off at a tie). An effect's
                    // output, which sits in the frame's atlas, keeps the copy above.
                    if interpolation == 2 {
                        return tex.sample_hqcubic_in([crate::sampling::Extend::Transparent; 2], [u, v], [u * bw, v * bh], [bitmap.width, bitmap.height])
                            .map(|c| (c.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8);
                    }
                    let q = |t: f32, n: f32, floor: bool| {
                        let a = (t.clamp(-10.0, 10.0) * n - if point { 0.0 } else { 0.5 }) * 256.0;
                        let q = if floor { a.floor() } else { a.round_ties_even() } as i32;
                        (q >> 8, q & 0xff)
                    };
                    // PLUS's point kernel floors whatever the size (npx2/npd120 JIT: roundps 1 on u·(n·256)), as
                    // do the slow-path composites'.
                    let plus = point && (composite == 9 || slow_point);
                    // v takes the power-of-two path only when both dimensions are (r9 14527's 3×8).
                    let v2 = bitmap.width.is_power_of_two() && bitmap.height.is_power_of_two();
                    let (qx, qy) = (q(u, bw, plus || bitmap.width.is_power_of_two()), q(v, bh, plus || v2));
                    let (qx, qy) = if point { ((qx.0, 0), (qy.0, 0)) } else { (qx, qy) };
                    core::array::from_fn(|ch| (tex.bilinear_v128([crate::sampling::Extend::Transparent; 2], ch, qx, qy) >> 7) as u8)
                };
                inter.data.fill(0);
                let stride = inter.stride;
                // An unscaled draw of a texture whose width is not a power of two is the fixed iterator
                // instead (r5 5077's 13×8 under SOURCE_OUT at a fractional offset; r5 5028's 1×11 is
                // this draw), BOUNDED_SOURCE_COPY's quad included (r8 9622's 6×4, b11-c11-*); scaled,
                // it stays this draw (fuzz b7 9993, r3 2541).
                let axis = interpolation != 2 && matrix[..4] == [1.0, 0.0, 0.0, 1.0] && !bitmap.width.is_power_of_two();
                let blit = bitmap_image_axis(bitmap, matrix, 1, false, false, false, false, device, [bitmap.width, bitmap.height], [w, h], false);
                // A LINEAR slow-path draw reaches half a texel past its rect; that ring goes to the frame's atlas.
                let ring = if interpolation == 1 && !point && composite != 10 && matrix[1] == 0.0 && matrix[2] == 0.0 {
                    (0.5 * matrix[0].abs().max(matrix[3].abs())).ceil() as i32 + 1
                } else { 0 };
                if composite != 11 {
                    let cs = [(0.0, 0.0), (bw, 0.0), (0.0, bh), (bw, bh)].map(|(x, y)| [matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5]]);
                    let lo = |k: usize| cs.iter().map(|c| c[k]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
                    let hi = |k: usize, n: u32| (cs.iter().map(|c| c[k]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32).min(n as i32);
                    // SOURCE_COPY realizes over the whole target (unit triangle at its origin, rot-15).
                    let (bx0, by0, bx1, by1) = if composite == 10 { (0, 0, w as i32, h as i32) } else { (lo(0), lo(1), hi(0, w), hi(1, h)) };
                    // A SOURCE_OVER draw goes straight to the target, its unit triangle at the screen origin
                    // (r5 5028's 1×11 trace), as does a slow-path NEAREST draw (r9 14261's traced mapping); a
                    // LINEAR intermediate's sits at the origin of the frame's atlas, where the image's visible part
                    // takes the next slot.
                    let span = |k: usize| (cs.iter().map(|c| c[k]).fold(f32::INFINITY, f32::min).floor() as i32, cs.iter().map(|c| c[k]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32);
                    let full = { let ((x0, x1), (y0, y1)) = (span(0), span(1)); [x0, y0, x1, y1] };
                    let vis = Self::atlas_visible(full, reach);
                    let slot = if ring > 0 { self.atlas.next(vis[2] - vis[0], vis[3] - vis[1]).unwrap_or([0, 0]) } else { [0, 0] };
                    let direct = matches!(composite, 0 | 9) || (slow_point && interpolation == 0);
                    let (ox, oy) = if direct { (0, 0) } else if ring > 0 { (vis[0] - slot[0], vis[1] - slot[1]) } else { (bx0, by0) };
                    // In the atlas the brush is the replay's (the slot shift through the DPI round trip), under a fill
                    // world of the replay's DPI scale; a draw straight to the target keeps its own mapping.
                    let replay = (!direct && ring > 0 && !self.effect_atlas).then_some(self.dip_place).flatten()
                        .and_then(|place| self.replay_brush(place, [(slot[0] - vis[0]) as f32, (slot[1] - vis[1]) as f32]));
                    let local = match replay {
                        Some((s, o, k)) => hw_bitmap_row(self.texture_dims(bitmap).map(|v| v as f32), [s[0], 0.0, 0.0, s[1], o[0], o[1]], [k[0], 0.0, 0.0, k[1], 0.0, 0.0]),
                        None => texmap([ox as f32, oy as f32]),
                    };
                    let tri = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0)].map(|(x, y)| eval(local, x, y));
                    let pu = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[0]));
                    let pv = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[1]));
                    for y in (by0 - ring).max(0)..(by1 + ring).min(h as i32) { for x in (bx0 - ring).max(0)..(bx1 + ring).min(w as i32) {
                        let (px, py) = ((x - ox) as f32 + 0.5, (y - oy) as f32 + 0.5);
                        let i = y as usize * stride + x as usize * 4;
                        let out = if (bx0..bx1).contains(&x) && (by0..by1).contains(&y) { &mut inter } else { &mut ring_buf };
                        if axis {
                            let [r, g, b, a] = blit(x as f32 + 0.5, y as f32 + 0.5);
                            out.data[i..i + 4].copy_from_slice(&[b, g, r, a].map(|v| (v * 255.0).round() as u8));
                            continue;
                        }
                        out.data[i..i + 4].copy_from_slice(&sample(px * pu[0] + (py * pu[1] + pu[2]), px * pv[0] + (py * pv[1] + pv[2])));
                    }}
                    if ring > 0 { ring_rect = Some(full); }
                } else {
                    // The right-edge AA ring (x ∈ [w−0.5, w+0.5], coverage 1 → 0) is drawn with its
                    // coverage attribute: the kernel forms `c = rne(clamp01(cov)·255)` and lerps the sample
                    // into the target as `(s·c + (s·c>>8) + d·(255−c) + (d·(255−c)>>8) + 128) >> 8`
                    // (jit-dump of drawimage-bm-rot-13); interior pieces have coverage 1 (`= s`).
                    // The quad's x edges sit 1/(1024·h) left of the half-pixel lines and each ring spans
                    // one pixel from them (DDI vertex buffers at 32×48, 40×24, 64×64, 100×30); the
                    // texcoords are evaluated at those raw positions.
                    let (fw, fh) = (w as f32, h as f32);
                    let shift = 1.0 / (1024.0 * fh);
                    let (xl, xr) = (0.5 - shift, (fw - 0.5) - shift);
                    let corner = |x: f32, y: f32, cov: f32| { let t = inv(x, y); [x, y, t[0], t[1], cov] };
                    let (tl, tr) = (corner(xl, 0.0625, 1.0), corner(xr, 0.0625, 1.0));
                    let (bl, br) = (corner(xl, fh + 0.0625, 1.0), corner(xr, fh + 0.0625, 1.0));
                    let (rtl, rtr) = (corner(xr, 0.0625, 1.0), corner(xr + 1.0, 0.0625, 0.0));
                    let (rbl, rbr) = (corner(xr, fh + 0.0625, 1.0), corner(xr + 1.0, fh + 0.0625, 0.0));
                    let (ltl, ltr) = (corner(xl - 1.0, 0.0625, 0.0), corner(xl, 0.0625, 1.0));
                    let (lbl, lbr) = (corner(xl - 1.0, fh + 0.0625, 0.0), corner(xl, fh + 0.0625, 1.0));
                    let viewport = [0.0, 0.0, fw, fh];
                    let pieces: Vec<[[f32; 5]; 3]> = [[lbl, ltl, ltr], [lbl, ltr, lbr], [bl, tl, tr], [bl, tr, br], [rbl, rtl, rtr], [rbl, rtr, rbr]]
                        .into_iter().flat_map(|t| crate::warp::clip_fan(t, viewport)).collect();
                    // Aliased, the pieces only bound the copy: the image samples the unit-triangle plane at
                    // the screen origin, as the other modes' draws (r9 14527, traced: one unit triangle).
                    let unit = self.state.aa == 1;
                    let tri = [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0)].map(|(x, y)| eval(device, x, y));
                    let gu = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[0]));
                    let gv = crate::warp::plane::setup_triangle_attr([0, 256, 256], [0, 0, 256], tri.map(|t| t[1]));
                    for t in pieces {
                        let pos = t.map(|v| [v[0], v[1]]);
                        let (p, area) = crate::warp::snap_tri(pos);
                        let (sx, sy) = (p.map(|q| q[0]), p.map(|q| q[1]));
                        let pu = crate::warp::plane::setup_triangle_attr(sx, sy, t.map(|v| v[2]));
                        let pv = crate::warp::plane::setup_triangle_attr(sx, sy, t.map(|v| v[3]));
                        let pc = crate::warp::plane::setup_triangle_attr(sx, sy, t.map(|v| v[4]));
                        crate::warp::cover_tri(p, area, w as i64, h as i64, |x, y| {
                            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                            let i = y * stride + x * 4;
                            let s = if axis { let [r, g, b, a] = blit(px, py); [b, g, r, a].map(|v| (v * 255.0).round() as u8) }
                                else if unit { sample(px * gu[0] + (py * gu[1] + gu[2]), px * gv[0] + (py * gv[1] + gv[2])) }
                                else { sample(px * pu[0] + (py * pu[1] + pu[2]), px * pv[0] + (py * pv[1] + pv[2])) };
                            let c = ((px * pc[0] + (py * pc[1] + pc[2])).clamp(0.0, 1.0) * 255.0).round_ties_even() as i32;
                            let out = crate::pixels::copy_tess::lerp8(saved.data[i..i + 4].try_into().unwrap(), s, c);
                            inter.data[i..i + 4].copy_from_slice(&out);
                        });
                    }
                }
            }
            self.flush_deferred();
            self.target = Some(saved);
            let mode = if composite == 11 { 10 } else { composite };
            match ring_rect {
                Some(rect) => {
                    let ring_px = |x: i32, y: i32| { let i = y as usize * ring_buf.stride + x as usize * 4; ring_buf.data[i..i + 4].try_into().unwrap() };
                    let reach = (0.5 * m[0].abs().max(m[3].abs())).ceil() as i32 + 1;
                    self.atlas_composite(&inter, rect, mode, Some((&ring_px, reach)), slot_precision);
                }
                None => self.composite_over_target(&inter, mode, None),
            }
            return;
        }
        self.blit_image(bitmap, p, source, interpolation, composite);
    }

    /// Composite `bitmap` at device top-left `p` under `composite` — the device-space core of
    /// `DrawImage(bitmap)`, shared by the direct draw and command-list replay. Per-mode fast/slow-path
    /// reasoning is documented on [`Self::draw_image_bitmap`].
    fn blit_image(&mut self, bitmap: &Bitmap, p: [f32; 2], source: Option<[f32; 4]>, interpolation: u32, composite: u32) {
        if self.target.as_ref().is_some_and(|b| crate::float::is_highp(b.desc.format)) {
            // Float target: source-over DrawImage of a whole bitmap ≡ a 1:1 DrawBitmap. A source sub-rect
            // or another composite draws that sub-rect 1:1 into a transparent float intermediate and
            // composites it (native copies the texels exactly under every mode: float DrawImage probes).
            let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
            if composite == 0 && source.is_none() {
                let buf = ({ self.flush_deferred(); self.target.as_mut() }).unwrap();
                crate::float::draw_bitmap(buf, bitmap, [p[0], p[1], p[0] + bw, p[1] + bh], [0.0, 0.0, bw, bh], 1.0, interpolation);
                return;
            }
            let [sl, st, sr, sb] = source.unwrap_or([0.0, 0.0, bw, bh]);
            let src = [sl.min(sr).max(0.0), st.min(sb).max(0.0), sl.max(sr).min(bw), st.max(sb).min(bh)];
            let dest = [p[0], p[1], p[0] + (src[2] - src[0]), p[1] + (src[3] - src[1])];
            let target = self.target.as_ref().unwrap();
            let mut inter = target.clone();
            inter.data.fill(0);
            crate::float::draw_bitmap(&mut inter, bitmap, dest, src, 1.0, interpolation);
            let r = self.reach_rect();
            // BOUNDED_SOURCE_COPY is bounded by the imageRectangle; without one it copies the whole reach
            // (the fast path's whole-target copy). ponytail: native's non-unit-scale bail is not modelled.
            let bounds = if composite == 11 && source.is_some() {
                [dest[0].floor() as i32, dest[1].floor() as i32, dest[2].ceil() as i32, dest[3].ceil() as i32]
            } else {
                [r[0] as i32, r[1] as i32, r[2] as i32, r[3] as i32]
            };
            crate::float::FloatTarget::new({ self.flush_deferred(); self.target.as_mut() }.unwrap()).composite(&inter, composite, bounds);
            return;
        }
        let m = self.device_transform();
        let det = m[0] * m[3] - m[1] * m[2];
        // Whole-bitmap fast path for the native bounded/copy modes (byte-exact, proven by bitmaps-11/12).
        // BOUNDED_SOURCE_COPY(11) with no imageRectangle runs native's GPU fast path
        // (native's fast image-draw path, SOURCE_COPY), which only
        // engages when the device offset is integer-aligned (its RoundSat snap bails on a fractional
        // offset). When it engages it copies the whole target — clearing outside the image's extent, so
        // the "bound" is the imageRectangle, not the bitmap (drawimage-bm-11). When the offset is
        // fractional the fast path bails and nothing is drawn (fuzz 5451/5984/6238 leave the backdrop
        // untouched, even where the bitmap overlaps the target).
        if source.is_none() {
            // A singular (det 0) device transform maps the bitmap to zero area: native's SOURCE_COPY
            // then copies an empty source over the whole target (clears it), while the other modes
            // composite nothing (fuzz 7309 composite 10 under a collinear transform).
            if det == 0.0 {
                self.composite_empty(composite);
                return;
            }
            // A non-finite device offset (singular transform → NaN/inf) draws nothing (fuzz 6238).
            if !p[0].is_finite() || !p[1].is_finite() {
                return;
            }
            // BOUNDED_SOURCE_COPY(11) with no imageRectangle runs native's GPU fast path
            // (the fast image-draw path, SOURCE_COPY) — a device 1:1 whole-target copy that clears outside the
            // image to transparent. It engages only at UNIT device scale (identity world + dpi 96); a
            // fractional offset still erases there (fuzz 3275: colored clear + comp11 at (24.78,52.74) →
            // (0,0) transparent — the old "fractional → draw nothing" was mis-validated on transparent
            // backdrops where an erase and a no-op look identical). At non-unit scale (e.g. dpi 192) the
            // 1:1 fast path can't represent the magnification, so an integer offset still takes it but a
            // fractional one bails and native draws nothing (fuzz 2232/2935 at dpi 192 leave the backdrop).
            let fast = match composite {
                0 => Some(Composite::SourceOver),
                9 => Some(Composite::Plus),
                10 | 11 => Some(Composite::SourceCopy),
                _ => None,
            };
            if let Some(mode) = fast {
                if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                    bitmap::draw_image(buf, bitmap, p, interpolation, mode);
                }
                return;
            }
        }
        // Slow / bounded path: realize the (sub-rect of the) bitmap into a transparent target-sized
        // intermediate at the device rect, then composite it over the target. DrawImage maps one image
        // pixel to one DIP, so the device footprint is the source size times the device transform's axis
        // scale (dpi/96 × world scale) — at dpi 96 with no world scale this is 1:1, but e.g. dpi 120
        // stretches the bitmap ×1.25 (fuzz 5145: composite DESTINATION_OUT at dpi 120).
        let (sx, sy) = (m[0] as f32, m[3] as f32);
        let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
        let [sl, st, sr, sb] = source.unwrap_or([0.0, 0.0, bw, bh]);
        let src = [sl.min(sr), st.min(sb), sl.max(sr), st.max(sb)];
        let dest = [p[0], p[1], p[0] + (src[2] - src[0]) * sx, p[1] + (src[3] - src[1]) * sy];
        // The image is its bitmap: the part of the image rectangle past the bitmap is transparent, so draw only the
        // rectangle's overlap with it, where it lands (BlendImage with a rect past a 40 px bitmap draws 20 px).
        let clip = [src[0].max(0.0), src[1].max(0.0), src[2].min(bw), src[3].min(bh)];
        if composite == 11 && self.bcopy_rect_copies_nothing(bitmap, p, src, interpolation) {
            return;
        }
        let Some(saved) = ({ self.flush_deferred(); self.target.take() }) else { return };
        let mut inter = saved.clone();
        inter.data.fill(0);
        if clip[0] < clip[2] && clip[1] < clip[3] {
            let at = |k: usize, v: f32| p[k] + (v - src[k]) * if k == 0 { sx } else { sy };
            bitmap::draw_image_rect(&mut inter, bitmap, [at(0, clip[0]), at(1, clip[1]), at(0, clip[2]), at(1, clip[3])], clip, interpolation);
        }
        self.flush_deferred();
        self.target = Some(saved);
        let bounds = (composite == 11)
            .then(|| [dest[0].floor() as i32, dest[1].floor() as i32, dest[2].ceil() as i32, dest[3].ceil() as i32]);
        let mode = if composite == 11 { 10 } else { composite };
        self.composite_over_target(&inter, mode, bounds);
    }

    /// Whether a BOUNDED_SOURCE_COPY DrawImage of `bitmap` with the image rect `src` (sorted, texels) placed at device
    /// `p` copies nothing. Off the fast path (MULTI_SAMPLE_LINEAR, or not a unit scale at a whole offset) it copies
    /// nothing when the rect misses the bitmap entirely, while on it it clears the rect (sc136, r27 32162). Nor does it
    /// copy when that overlap, placed, reaches no pixel of the target: the no-rect slow path's reach test (a pixel
    /// centre inside the placed rect grown by the filter's footprint) on the overlap (r27 32550: the overlap lands
    /// above the target, and the rest of the rectangle keeps the backdrop).
    fn bcopy_rect_copies_nothing(&self, bitmap: &Bitmap, p: [f32; 2], src: [f32; 4], interpolation: u32) -> bool {
        let m = self.device_transform();
        if m[..4] == [1.0, 0.0, 0.0, 1.0] && interpolation != 3 && fast_whole(p[0]) && fast_whole(p[1]) {
            return false;
        }
        let (sx, sy) = (m[0] as f32, m[3] as f32);
        let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
        let clip = [src[0].max(0.0), src[1].max(0.0), src[2].min(bw), src[3].min(bh)];
        if !(clip[0] < clip[2] && clip[1] < clip[3]) {
            return true;
        }
        let [cl, ct, cr, cb] = self.reach_rect();
        let (rt, rp) = [(0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (0.5, 0.5), (0.5, 1.0), (1.5, 0.0)][interpolation.min(5) as usize];
        let reaches = |k: usize, c0: f32, c1: f32| {
            let s = if k == 0 { sx } else { sy };
            let (a, b) = (p[k] + (clip[k] - src[k]) * s, p[k] + (clip[k + 2] - src[k]) * s);
            let (lo, hi, r) = (a.min(b), a.max(b), rt * s.abs() + rp);
            ((lo - r - 0.5).floor() + 1.0).max(c0) <= ((hi + r - 0.5).ceil() - 1.0).min(c1 - 1.0)
        };
        !(reaches(0, cl, cr) && reaches(1, ct, cb))
    }

    // --- internals ----------------------------------------------------------------------------

    /// The inverse DPI scale (1 in pixel units) and `bitmap`'s DIP position at DIP `offset` (from the
    /// world alone; the device position `p` itself at dpi 96). d2d1 forms the inverse as `96·(1/dpi)`:
    /// at dpi 120 that product is the exact f32 midpoint above fl(0.8) and rounds up to 0.80000007
    /// (lsc-8x8-d120 trace: u(1,0) = fl(fl(0.8)+1ulp)/8 − 0.5).
    fn image_dip(&self, offset: [f32; 2], p: [f32; 2]) -> ((f32, f32), [f32; 2]) {
        if self.state.unit != 0 || self.dpi == (96.0, 96.0) { return ((1.0, 1.0), p); }
        ((96.0 * (1.0 / self.dpi.0), 96.0 * (1.0 / self.dpi.1)), apply(&self.state.transform.map(|v| v as f64), offset[0], offset[1]))
    }

    /// The intermediate a slow-path composite reads for an axis-aligned NEAREST DrawImage of a bitmap (the composites
    /// other than SOURCE_OVER, PLUS and the copies), built as Direct2D builds it. Its list replays the SOURCE_OVER draw
    /// into an atlas whose whole-pixel origin is the image's DIP offset under world x dpi/96, floored. The replay hands
    /// its transform over in DIPs: the world is scaled to device pixels, moved by that origin and taken back through the
    /// inverse DPI matrix (one reciprocal determinant), and the atlas target applies dpi/96 again. At dpi 120 that is a
    /// 1.24999988 scale and a y translation of -4.99999952 for an origin of 5. The draw fills the atlas with the bitmap as
    /// an image brush at the offset under that matrix, sampled as [`NearestBlit`] says. VM probes: 64 intermediate readbacks
    /// (SOURCE_OUT onto transparent, one colour per texel), 56 origin-sweep scenes at 1.5, 2.5 and 4 px per texel, and
    /// d2d1-side captures of the brush matrices; every one exact. `None` leaves the draw to the general resample: a
    /// flipped or skewed world, or an image the target or a clip cuts on its left or top, whose atlas origin is unprobed.
    fn slow_nearest_intermediate(&self, bitmap: &Bitmap, (w, offset, fold): ([f32; 6], [f32; 2], [f32; 2])) -> Option<(PixelBuffer, [i32; 4])> {
        if w[1] != 0.0 || w[2] != 0.0 || !(w[0] > 0.0 && w[3] > 0.0) {
            return None;
        }
        let target = self.target.as_ref()?;
        let (dx, dy) = (self.dpi.0 / 96.0, self.dpi.1 / 96.0);
        let origin = [((offset[0] * (w[0] * dx)) + offset[1] * (w[2] * dx)) + w[4] * dx, ((offset[0] * (w[1] * dy)) + offset[1] * (w[3] * dy)) + w[5] * dy]
            .map(f32::floor);
        let reach = self.reach_rect();
        if !origin.iter().all(|v| v.is_finite()) || origin[0] < reach[0] || origin[1] < reach[1] {
            return None;
        }
        // The device rect it packs into the atlas: its bounds rounded out.
        let far = [(((offset[0] + bitmap.width as f32 * fold[0]) * (w[0] * dx)) + offset[1] * (w[2] * dx)) + w[4] * dx,
            ((offset[0] * (w[1] * dy)) + (offset[1] + bitmap.height as f32 * fold[1]) * (w[3] * dy)) + w[5] * dy].map(f32::ceil);
        if !far.iter().all(|v| v.is_finite()) || far[0] - origin[0] > 4096.0 || far[1] - origin[1] > 4096.0 {
            return None;
        }
        let rect = [origin[0] as i32, origin[1] as i32, far[0] as i32, far[1] as i32];
        let vis = Self::atlas_visible(rect, self.reach_rect());
        let at = self.atlas.next(vis[2] - vis[0], vis[3] - vis[1]).unwrap_or([0, 0]);
        let (s, o, k) = self.replay_brush((w, offset, fold), [(at[0] - rect[0]) as f32, (at[1] - rect[1]) as f32])?;
        let blit = NearestBlit::new(s, o, [bitmap.width as f32, bitmap.height as f32], k, true);
        let mut inter = target.clone();
        inter.data.fill(0);
        // Atlas rows and columns that land on the target (a huge placement saturates and covers nothing).
        let org = [(rect[0] - at[0]) as i64, (rect[1] - at[1]) as i64];
        let len = [inter.desc.width as i64, inter.desc.height as i64];
        let span = |c: usize| (blit.lo[c] as i64).max(org[c].saturating_neg())..(blit.hi[c] as i64).min(len[c].saturating_sub(org[c]));
        for ay in span(1) {
            for ax in span(0) {
                let Some((tx, ty)) = blit.texel(ax, ay) else { continue };
                let [r, g, b, a] = bitmap.texel_rgba(tx, ty);
                let di = (ay + org[1]) as usize * inter.stride + (ax + org[0]) as usize * 4;
                inter.data[di..di + 4].copy_from_slice(&[b, g, r, a].map(|v| (v * 255.0).round() as u8));
            }
        }
        Some((inter, rect))
    }

    /// Composite a slow-path DrawImage's intermediate `inter` (target-sized, holding the device `rect`) through the frame's
    /// atlas. The draw's whole rendering, `spill` past `rect` included, is source-over'd into the atlas at its slot, so it
    /// lands on what earlier draws left there and an earlier slot it reaches changes under that slot's composite, which
    /// runs again over its own rect from the target it saw, provided nothing has touched that rect since and the clip is
    /// the same (r27 32938: a CUBIC MASK_INVERT image's left filter column lands on the previous XOR image's last column,
    /// one row lower; DDI: both composites read one atlas, the atlas cleared once per frame).
    fn atlas_composite(&mut self, inter: &PixelBuffer, rect: [i32; 4], composite: u32, spill: Option<(&dyn Fn(i32, i32) -> [u8; 4], i32)>, precision: u32) {
        const SIZE: i32 = 512;
        let reach = self.reach_rect();
        let Some(target) = self.target.as_ref() else { return };
        let (tw, th) = (target.desc.width as i32, target.desc.height as i32);
        let clip_rect = |r: [i32; 4]| [r[0].max(0), r[1].max(0), r[2].min(tw), r[3].min(th)];
        // The slot holds the part of the image the draw needs. When that is not the whole image, the replay into the
        // atlas is clipped to it and the filter's reach stays out (VM probes: a CUBIC image cut by the target's
        // bottom edge leaves nothing under the next slot).
        let clipped = Self::atlas_visible(rect, reach);
        let spill = if clipped == rect { spill } else { None };
        let rect = clipped;
        let copy_rect = |b: &PixelBuffer, r: [i32; 4]| -> Vec<u8> {
            let mut v = Vec::new();
            for y in r[1]..r[3] { for x in r[0]..r[2] { let i = y as usize * b.stride + x as usize * 4; v.extend_from_slice(&b.data[i..i + 4]); } }
            v
        };
        let Some(at) = self.atlas.alloc(rect[2] - rect[0], rect[3] - rect[1]) else {
            self.composite_over_target(inter, composite, None);
            return;
        };
        self.atlas.precision = self.atlas.precision.max(precision);
        self.join_set(precision);
        if crate::effects::plan::future_debug() {
            FRAME_SET.with(|f| f.borrow().borrow_mut().record(1, at, [rect[2] - rect[0], rect[3] - rect[1]], std::rc::Rc::new(|_, _| [0.0; 4])));
        }
        if self.atlas.texels.is_empty() {
            self.atlas.texels = vec![0u8; (SIZE * SIZE) as usize * 4];
        }
        // The draw into the atlas: inside its rect the intermediate, past it the filter's reach (device pixels on the
        // target only), each source-over'd onto the atlas.
        let over = |dst: &mut [u8], src: [u8; 4]| {
            let ia = 255 - src[3] as i32;
            for c in 0..4 {
                let t = dst[c] as i32 * ia;
                dst[c] = ((((src[c] as i32) << 8) + t + (t >> 8) + 128) >> 8).min(255) as u8;
            }
        };
        let reach_px = spill.map_or(0, |(_, r)| r);
        let mut touched = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        for y in (rect[1] - reach_px).max(0)..(rect[3] + reach_px).min(th) {
            for x in (rect[0] - reach_px).max(0)..(rect[2] + reach_px).min(tw) {
                let (u, v) = (at[0] + x - rect[0], at[1] + y - rect[1]);
                if !(0..SIZE).contains(&u) || !(0..SIZE).contains(&v) { continue; }
                let inside = (rect[0]..rect[2]).contains(&x) && (rect[1]..rect[3]).contains(&y);
                let src: [u8; 4] = if inside {
                    let i = y as usize * inter.stride + x as usize * 4;
                    inter.data[i..i + 4].try_into().unwrap()
                } else if let Some((spill, _)) = spill { spill(x, y) } else { continue };
                if src == [0; 4] { continue; }
                let ai = (v * SIZE + u) as usize * 4;
                over(&mut self.atlas.texels[ai..ai + 4], src);
                if !inside { touched = [touched[0].min(u), touched[1].min(v), touched[2].max(u + 1), touched[3].max(v + 1)]; }
            }
        }
        // Earlier slots the spill reached composite again over their own rect.
        for j in (0..self.atlas.slots.len()).rev() {
            let s = &self.atlas.slots[j];
            let (sw, sh) = (s.rect[2] - s.rect[0], s.rect[3] - s.rect[1]);
            if touched[0] >= s.at[0] + sw || touched[2] <= s.at[0] || touched[1] >= s.at[1] + sh || touched[3] <= s.at[1] { continue; }
            let sr = clip_rect(s.rect);
            let Some(target) = self.target.as_ref() else { return };
            if s.reach != reach || copy_rect(target, sr) != s.after { continue; }
            let mut redo = target.clone();
            redo.data.fill(0);
            let (at_j, rect_j, before, mode) = (s.at, s.rect, s.before.clone(), s.composite);
            let mut k = 0;
            for y in sr[1]..sr[3] { for x in sr[0]..sr[2] {
                let i = y as usize * redo.stride + x as usize * 4;
                let ai = ((at_j[1] + y - rect_j[1]) * SIZE + (at_j[0] + x - rect_j[0])) as usize * 4;
                redo.data[i..i + 4].copy_from_slice(&self.atlas.texels[ai..ai + 4]);
                let tgt = ({ self.flush_deferred(); self.target.as_mut() }).unwrap();
                tgt.data[i..i + 4].copy_from_slice(&before[k..k + 4]);
                k += 4;
            }}
            self.slot_blit_over_target(&redo, mode, Some(sr));
            let after = copy_rect(self.target.as_ref().unwrap(), sr);
            self.atlas.slots[j].after = after;
        }
        // This draw's composite reads its slot, under it whatever earlier draws spilled there.
        let Some(target) = self.target.as_ref() else { return };
        let before = copy_rect(target, clipped);
        let mut own = target.clone();
        own.data.fill(0);
        for y in clipped[1]..clipped[3] { for x in clipped[0]..clipped[2] {
            let (u, v) = (at[0] + x - rect[0], at[1] + y - rect[1]);
            let i = y as usize * own.stride + x as usize * 4;
            if (0..SIZE).contains(&u) && (0..SIZE).contains(&v) {
                let ai = (v * SIZE + u) as usize * 4;
                own.data[i..i + 4].copy_from_slice(&self.atlas.texels[ai..ai + 4]);
            } else {
                own.data[i..i + 4].copy_from_slice(&inter.data[i..i + 4]);
            }
        }}
        self.slot_blit_over_target(&own, composite, None);
        let after = copy_rect(self.target.as_ref().unwrap(), clipped);
        self.atlas.slots.push(AtlasSlot { at, rect, composite, reach, before, after });
    }

    /// A slow-path DrawImage's replay into its atlas slot, for an axis-aligned positive world `w`: the image brush's
    /// per-texel scale `s` and origin `o` in atlas pixels, and the fill's world scale `k`. The replay's DIP transform is the
    /// world moved by `shift` (the slot less the rect's corner) through the DPI round trip, which the atlas target scales by
    /// dpi/96 again (1.24999988 and -4.99999952 at dpi 120); the brush is the DIP `offset` under it.
    fn replay_brush(&self, (w, offset, fold): ([f32; 6], [f32; 2], [f32; 2]), shift: [f32; 2]) -> Option<([f32; 2], [f32; 2], [f32; 2])> {
        if w[1] != 0.0 || w[2] != 0.0 || !(w[0] > 0.0 && w[3] > 0.0) {
            return None;
        }
        let (dx, dy) = (self.dpi.0 / 96.0, self.dpi.1 / 96.0);
        let v = 1.0 / (dx * dy);
        if !v.is_finite() {
            return None;
        }
        let (m11, m22) = (((dy * v) * (dx * w[0])) * dx, ((dx * v) * (dy * w[3])) * dy);
        let (t11, t22) = (((dy * v) * ((dx * w[4]) + shift[0])) * dx, ((dx * v) * ((dy * w[5]) + shift[1])) * dy);
        let o = [offset[0] * m11 + t11, offset[1] * m22 + t22];
        Some(([m11 * fold[0], m22 * fold[1]], o, [(96.0 / self.dpi.0) * dx, (96.0 / self.dpi.1) * dy]))
    }

    /// The part of a slow-path image's device `rect` its atlas slot holds: the rect within `reach` (the target and the
    /// draw clip, [`Self::reach_rect`]), all zero when nothing of it is left (an image off the target takes no slot).
    fn atlas_visible(rect: [i32; 4], reach: [f32; 4]) -> [i32; 4] {
        let r = reach.map(|v| v as i32);
        let v = [rect[0].max(r[0]), rect[1].max(r[1]), rect[2].min(r[2]), rect[3].min(r[3])];
        if v[0] < v[2] && v[1] < v[3] { v } else { [0; 4] }
    }

    /// The direct draw's NEAREST blit: the image brush at the DIP offset under the device transform, its per-texel scale
    /// that transform's times the bitmap's DPI fold. `None` for a flipped or skewed world.
    fn direct_nearest_blit(&self, bitmap: &Bitmap, (w, offset, fold): ([f32; 6], [f32; 2], [f32; 2])) -> Option<NearestBlit> {
        if w[1] != 0.0 || w[2] != 0.0 || !(w[0] > 0.0 && w[3] > 0.0) {
            return None;
        }
        let (dx, dy) = (self.dpi.0 / 96.0, self.dpi.1 / 96.0);
        let (m11, m22) = (w[0] * dx, w[3] * dy);
        let o = [((offset[0] * m11) + offset[1] * (w[2] * dx)) + w[4] * dx, ((offset[0] * (w[1] * dy)) + offset[1] * m22) + w[5] * dy];
        if !o.iter().all(|v| v.is_finite()) {
            return None;
        }
        // The fill's temporary world 96/dpi under the target's DPI scale, which is 1/(96*(1/dpi)): 0.99999994 at dpi 120.
        let k = [(96.0 / self.dpi.0) * (1.0 / (96.0 * (1.0 / self.dpi.0))), (96.0 / self.dpi.1) * (1.0 / (96.0 * (1.0 / self.dpi.1)))];
        Some(NearestBlit::new([m11 * fold[0], m22 * fold[1]], o, [bitmap.width as f32, bitmap.height as f32], k, false))
    }

    /// [`image_texmap`] of `bitmap` drawn at DIP `offset` (device position `p`).
    fn image_texmap(&self, bitmap: &Bitmap, offset: [f32; 2], p: [f32; 2], o: [f32; 2], composite: u32) -> [f32; 6] {
        let (inv, pd) = self.image_dip(offset, p);
        // Off dpi 96 the row is native's DrawImage brush, op for op (the texture
        // mapping SetTextureMapping uploads, traced bit-exact on five draws): the brush is the offset
        // under the device transform, its DPI scale dpi/96 on the direct composites but 1/(96·(1/dpi))
        // on the slow path (slow-path command list: 1.2499999 at dpi 120); the fill runs under a
        // temporary world 96/dpi, which the context's DPI scale 1/inv turns into k = (96/dpi)·(1/inv)
        // (0.99999994 at 120); HwBitmapBrush folds the bitmap size in and inverts.
        if let Some(b) = self.image_brush_matrix(offset, composite) {
            let dpi = [self.dpi.0, self.dpi.1];
            let k: [f32; 2] = core::array::from_fn(|c| (96.0 / dpi[c]) * (1.0 / [inv.0, inv.1][c]));
            return hw_bitmap_row(self.texture_dims(bitmap).map(|v| v as f32), b, [k[0], 0.0, 0.0, k[1], -o[0], -o[1]]);
        }
        image_texmap(self.state.transform, pd, inv, self.texture_dims(bitmap).map(|v| v as f32), o)
    }

    /// An ANISOTROPIC bitmap brush drawn through an intermediate takes the frame atlas's next slot for its fill's
    /// whole-pixel `quad`, and its texcoord planes are fitted in that slot's frame ([`brush::ANISO_SLOT`]; VM DDI of r27
    /// 32843: after a list's DrawImage took (0,0)-(1,16), an opacity-0.8 rect's quad (26,39)-(48,93) sat at x 1, and the
    /// fill's pixel is native's only so).
    pub(crate) fn aniso_slot(&mut self, brush: &Brush, quad: [f32; 4]) -> [i32; 2] {
        if !(matches!(brush, Brush::Bitmap { interpolation: 4, cell: None, .. }) || aniso_cell_fill(brush)) || !(quad[0] < quad[2] && quad[1] < quad[3]) {
            return [0; 2];
        }
        // d2d1 never atlases a graph that holds an intermediate of more than one mip level: a minifying fill draws its quad
        // at (0, 0) of its own surface and leaves the open set as it was (VM DDI of r30 42792, 42535, 42730, 42297, 42712:
        // every minifying quad at (0, 0), bitmap and image brushes alike; a magnifying one packs after the set's last slot).
        if brush.aniso_minifies() { return [0; 2]; }
        let (w, h) = ((quad[2] - quad[0]) as i32, (quad[3] - quad[1]) as i32);
        let Some(at) = self.atlas_alloc(w, h) else { return [0; 2] };
        // The fill's intermediate holds the brush over its quad, which a tap past a neighbouring block reads (VM DDI and
        // atlas readback of r30 42906: a CUBIC brush's tap a column left of its cells, in a clipped 2 px wide ANISOTROPIC
        // fill's slot, reads that fill's transparent sample, not the cells' first column).
        // ponytail: sampled as the fill samples it at its opacity; a stored precision above 8bpc is not modelled.
        let (b, frame) = (brush.clone(), [quad[0] - at[0] as f32, quad[1] - at[1] as f32]);
        FRAME_SET.with(|f| f.borrow().borrow_mut().record(1, at, [w, h], std::rc::Rc::new(move |u, v| {
            b.source_at_rect_framed(quad[0] + u as f32 + 0.5, quad[1] + v as f32 + 0.5, false, quad, frame).map(|c| c / 255.0)
        })));
        at
    }

    /// The frame atlas's slot for a `w` x `h` intermediate drawn at the context's buffer precision, which raises the set's:
    /// d2d1 renders an atlas at the highest precision of the intermediates packed into it (VM DDI of r30 42237: an 8bpc
    /// ANISOTROPIC DrawBitmap's quad at (51,0) of the 16bpc atlas a 16bpc crop's cells opened at (0,0)). A slow-path image
    /// composite raises it by its image's own precision instead ([`Self::atlas_composite`]).
    /// ponytail: a later, higher-precision intermediate raises the set for the earlier ones too; ours draw at once.
    /// [`Self::atlas_alloc`] on the set's atlas `depth` passes below a graph's output ([`crate::brush::hq_pass_slot`]).
    fn atlas_pass_alloc(&mut self, depth: usize, w: i32, h: i32) -> Option<[i32; 2]> {
        let at = self.atlas.set.borrow_mut().alloc(depth as u32 + 1, w, h);
        if at.is_some() { self.join_set(self.buffer_precision); }
        if at.is_some() {
            self.atlas.precision = self.atlas.precision.max(self.buffer_precision);
        }
        at
    }

    /// The target renders its queue for a draw that renders on its own: the open atlas set closes, its memory freed, and
    /// the next intermediate opens a new set at the atlases' origins.
    pub(crate) fn target_renders_queue(&mut self) {
        self.flush_deferred();
        self.atlas.set.borrow_mut().retire();
        self.atlas.set.borrow_mut().clear();
        self.effect_arena.flush();
        self.batch.target_flushed();
        crate::effects::plan::batch_close();
        self.prior_msl_effect_visible = false;
        self.atlas = SlowAtlas::default();
        self.point_frame_shelf();
    }

    /// Whether nothing has gone into the frame's atlas set yet, so the next intermediate lands at an atlas's origin.
    pub(crate) fn pool_empty(&self, strip: (usize, [i32; 4])) -> bool {
        // Inside an effect DrawImage its graph's set is the plan's until the draw ends ([`crate::effects::plan::batch_enter`]):
        // only the frame atlas and the two below it count.
        let set = self.atlas.set.borrow();
        self.atlas.pool_used.is_none_or(|first| first == strip) && self.atlas.slots.is_empty() && (1..=3).all(|d| !set.open_at(d))
            && (crate::effects::plan::batch_nested() || set.plan_empty())
    }

    /// Records an intermediate the shelves do not: `strip` an image brush's effect realization (the effect and its rect).
    /// An intermediate of precision `p` joins the frame's atlas set: the first fixes its format, a later one changes it only
    /// by ranking above it (8bpc sRGB and UNORM share a rank, so either keeps the other's).
    pub(crate) fn join_set(&mut self, p: u32) {
        let p = p.max(1);
        if self.atlas.format == 0 || crate::effects::prec_rank(p) > crate::effects::prec_rank(self.atlas.format) { self.atlas.format = p; }
    }

    /// Where an image brush's effect realization `strip` renders when the set already holds it: d2d1 renders the strip again
    /// for each fill, beside the earlier ones (VM DDI of r30 42759: an HQ Affine2D brush's 13x16 strip at (0, 0) for one fill,
    /// again at (13, 0) for the next, each quad fitted at its slot). `None` for its first rendering in the set.
    /// ponytail: the strips keep their own shelf; d2d1 packs them with the set's other pass intermediates (r30 42651's strip
    /// beside an HQ DrawBitmap's pass), which a first strip is not placed by yet.
    pub(crate) fn strip_slot(&mut self, strip: (usize, [i32; 4])) -> Option<[i32; 2]> {
        let (w, h) = (strip.1[2] - strip.1[0], strip.1[3] - strip.1[1]);
        let again = self.atlas.strips.0.contains(&strip);
        let at = self.atlas.strips.1.alloc(w, h);
        self.atlas.strips.0.push(strip);
        at.filter(|_| again)
    }

    pub(crate) fn mark_pool_used(&mut self, strip: (usize, [i32; 4])) {
        self.join_set(self.buffer_precision);
        self.atlas.pool_used = Some(match self.atlas.pool_used { Some(first) if first != strip => (usize::MAX, [0; 4]), _ => strip });
    }

    fn atlas_alloc(&mut self, w: i32, h: i32) -> Option<[i32; 2]> {
        let at = self.atlas.alloc(w, h);
        if at.is_some() {
            self.atlas_joined();
        }
        at
    }

    /// An intermediate at the buffer precision went into the frame's atlas.
    fn atlas_joined(&mut self) {
        self.join_set(self.buffer_precision);
        self.atlas.precision = self.atlas.precision.max(self.buffer_precision);
    }

    /// The texture a DrawImage source lives in: its own size, or an effect output's atlas (power of two, at least 512).
    fn texture_dims(&self, bitmap: &Bitmap) -> [u32; 2] {
        let dims = [bitmap.width, bitmap.height];
        if self.effect_atlas { dims.map(|v| v.next_power_of_two().max(512)) } else { dims }
    }

    /// Off dpi 96, DrawImage's device brush matrix: the DIP `offset` under the device transform, op for
    /// op as native's DrawImage forms it, whose DPI scale is dpi/96 on the direct
    /// composites (SOURCE_OVER, PLUS, BOUNDED_SOURCE_COPY) but 1/(96·(1/dpi)) on the slow path
    /// (slow-path command list: 1.2499999 at dpi 120). `None` at dpi 96.
    fn image_brush_matrix(&self, offset: [f32; 2], composite: u32) -> Option<[f32; 6]> {
        let (inv, _) = self.image_dip(offset, [0.0; 2]);
        if inv == (1.0, 1.0) { return None; }
        let slow = !matches!(composite, 0 | 9 | 11);
        let (dpi, w) = ([self.dpi.0, self.dpi.1], self.state.transform);
        let s: [f32; 2] = core::array::from_fn(|c| if slow { 1.0 / [inv.0, inv.1][c] } else { dpi[c] / 96.0 });
        let m = [w[0] * s[0], w[1] * s[1], w[2] * s[0], w[3] * s[1], w[4] * s[0], w[5] * s[1]];
        Some([(m[2] * 0.0) + m[0], (m[3] * 0.0) + m[1], (m[0] * 0.0) + m[2], (m[1] * 0.0) + m[3],
            ((m[2] * offset[1]) + (offset[0] * m[0])) + m[4], ((offset[0] * m[1]) + (offset[1] * m[3])) + m[5]])
    }


    /// The target's world while a redirected brush fills: the redirect plays the draw through a target that sets the world
    /// as `((W·D)·I)·D⁻¹` ([`play_sandwich`]), which the render target then scales by its DPI (VM INT3: 1.2499999 at dpi
    /// 120 for an identity world, 0.75 at 72).
    pub(crate) fn redirect_world(&self) -> [f32; 6] {
        let (sx, sy) = if self.state.unit == 0 { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) } else { (1.0, 1.0) };
        let p = play_sandwich(self.state.transform, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], sx, sy);
        [p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy, p[4] * sx, p[5] * sy]
    }

    /// deviceTransform = world × DpiScale, with DpiScale = diag(dpiX/96, dpiY/96) in DIPS mode and
    /// identity in PIXELS mode.
    pub fn device_transform(&self) -> Mat {
        // Direct2D scales each element of the world matrix by its axis's DPI factor in f32, so an
        // infinite element never meets the scale's zeros (recap 11891: m11 = -inf keeps m12 finite).
        let w = self.state.transform;
        let (sx, sy) = if self.state.unit == 0 { (self.dpi.0 / 96.0, self.dpi.1 / 96.0) } else { (1.0, 1.0) };
        [w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, w[4] * sx, w[5] * sy].map(|v| v as f64)
    }

    /// The record-time state + DPI stamped on every recorded [`RecCmd`].
    pub(crate) fn rec_env(&self) -> (crate::state::DrawState, (f32, f32)) {
        (self.state, self.dpi)
    }

    /// Append a device-independent draw to the open command list, returning whether one was open.
    pub(crate) fn record(&mut self, cmd: RecCmd) -> bool {
        match &self.recording {
            Some(rc) => {
                rc.borrow_mut().cmds.push(cmd);
                true
            }
            None => false,
        }
    }

    /// The pixel size of the bound target.
    pub(crate) fn target_size(&self) -> Option<[usize; 2]> {
        self.target.as_ref().map(|t| [t.desc.width as usize, t.desc.height as usize])
    }

    /// The pixel rect a draw's edge list is clipped to: the target within the pushed clips and layer
    /// bounds ([`Self::draw_clip_px`]).
    /// Whether FillRectangle's image fast path takes `rect` with `brush` and draws nothing: the path rounds the device rect
    /// to whole pixels (`ceil(v − ½)` through a truncating conversion, a NaN or out-of-range edge giving `i32::MIN`), cuts it
    /// to the clip, and stops when no pixel is left, before the brush's graph is placed.
    fn image_fast_path_culls(&self, rect: [f32; 4], brush: &PixelBrush) -> bool {
        let m = self.device_transform().map(|v| v as f32);
        let opacity = match (&brush.image, &brush.brush) {
            (Some(i), _) => i.opacity,
            (None, crate::brush::Brush::Bitmap { opacity, .. }) => *opacity,
            _ => return false,
        };
        let axis = (m[1] == 0.0 && m[2] == 0.0) || (m[0] == 0.0 && m[3] == 0.0);
        if opacity != 1.0 || !axis || !matches!(self.state.blend, 0 | 1 | 3) {
            return false;
        }
        let Some(clip) = self.raster_clip() else { return false };
        let c = [[rect[0], rect[1]], [rect[2], rect[1]], [rect[0], rect[3]], [rect[2], rect[3]]].map(|[x, y]| [(x * m[0] + y * m[2]) + m[4], (x * m[1] + y * m[3]) + m[5]]);
        let span = |k: usize| if c.iter().any(|p| p[k].is_nan()) { [f32::NAN; 2] } else { [c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min), c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max)] };
        let ([l, r], [t, b]) = (span(0), span(1));
        // Antialiased, an edge off the whole pixel by 1/32 or more leaves the path (a NaN edge's compare passes it).
        let off = |v: f32| ((v.round_ties_even().clamp(i32::MIN as f32, i32::MAX as f32)) - v).abs() >= 0.03125;
        if self.state.aa != 1 && [l, t, r, b].into_iter().any(off) {
            return false;
        }
        let cvtt = |v: f32| if v.is_nan() || !(-2147483648.0..2147483648.0).contains(&v) { i32::MIN } else { v as i32 };
        let up = |v: f32| { let (h, i) = (v - 0.5, cvtt(v - 0.5)); if h <= i as f32 { i } else { i.wrapping_add(1) } };
        let ([x0, y0], [x1, y1]) = ([up(l).max(clip[0]), up(t).max(clip[1])], [up(r).min(clip[2]), up(b).min(clip[3])]);
        x1 <= x0 || y1 <= y0
    }

    pub(crate) fn raster_clip(&self) -> Option<[i32; 4]> {
        let t = self.target.as_ref()?;
        let (w, h) = (t.desc.width as i32, t.desc.height as i32);
        let c = self.draw_clip_px().unwrap_or([0, 0, w, h]);
        Some([c[0].max(0), c[1].max(0), c[2].min(w), c[3].min(h)])
    }

    /// The pushed clips' pixel rect, an aliased clip's by the pixel-centre rule: a pixel is in when its centre is
    /// (VM DDI of r25 30509: a CUBIC brush's text intermediates under an aliased clip at 21.82..39.20 ×
    /// 5.04..24.42 are drawn over columns 22..39 and rows 5..24).
    /// A pushed layer cuts them to its pixel rect as it cuts a draw ([`layer_clip_px`]; VM DDI of r25 30755: a CUBIC
    /// brush's text quad beside a layer's bounds takes no slot of the intermediate atlas).
    /// The pushed layers' and axis-aligned clips' pixel rect, each rounded out: the sub-target a draw inside them renders
    /// into (VM DDI of r30 42730: an ANISOTROPIC fill under a 9.83..62.46 x 18.29..32.35 clip draws a 9..63 x 18..33 quad).
    pub(crate) fn layer_px(&self) -> Option<[i32; 4]> {
        let cut = |acc: Option<[i32; 4]>, px: [i32; 4]| Some(acc.map_or(px, |a: [i32; 4]| [a[0].max(px[0]), a[1].max(px[1]), a[2].min(px[2]), a[3].min(px[3])]));
        self.stack.iter().fold(None, |acc, f| match f {
            crate::layer::Frame::Layer { params, .. } => match layer_clip_px(params) {
                Some(px) => cut(acc, px),
                None => acc,
            },
            crate::layer::Frame::Clip { rect: r, .. } if r.iter().all(|v| v.is_finite()) => {
                cut(acc, [r[0].floor() as i32, r[1].floor() as i32, r[2].ceil() as i32, r[3].ceil() as i32])
            }
            _ => acc,
        })
    }

    pub(crate) fn centre_clip_px(&self) -> Option<[i32; 4]> {
        self.stack.iter().fold(None, |acc, f| {
            let px = match f {
                // An antialiased clip's window is its rect rounded out (VM DDI of r50 52024: a CUBIC brush's text intermediate
                // under an antialiased clip at 45.54..113.55 x 37.80..51.48 drawn over columns 45..84 and rows 37..48, a
                // column and a row more than an aliased clip's pixel-centre rule gives).
                crate::layer::Frame::Clip { rect: r, aliased: false, .. } if r.iter().all(|v| v.is_finite()) => [r[0].floor() as i32, r[1].floor() as i32, r[2].ceil() as i32, r[3].ceil() as i32],
                crate::layer::Frame::Clip { rect: r, .. } => r.map(|v| (v - 0.5).ceil() as i32),
                crate::layer::Frame::Layer { params, .. } => match layer_clip_px(params) {
                    Some(px) => px,
                    None => return acc,
                },
            };
            Some(acc.map_or(px, |a: [i32; 4]| [a[0].max(px[0]), a[1].max(px[1]), a[2].min(px[2]), a[3].min(px[3])]))
        })
    }

    /// The edge list's clip rect when the current draw is a per-primitive COPY: that draw's fill goes
    /// through the edge list, which leaves a curve off that rect unsubdivided.
    pub(crate) fn copy_target(&self) -> Option<[i32; 4]> {
        self.raster_clip().filter(|_| self.state.blend == 1 && self.state.aa != 1)
    }

    /// Rasterize a device-resolved primitive into the bound bitmap (the direct, non-recording path;
    /// a command list records a device-independent [`RecCmd`] instead).
    fn raster(&mut self, cmd: RasterCmd) {
        let clip = self.raster_clip();
        let ignore_alpha_layer = self.stack.iter().rev().find_map(|f| match f {
            crate::layer::Frame::Layer { params, .. } => Some(params.ignore_alpha),
            _ => None,
        }) == Some(true);
        let Some(buf) = ({ self.flush_deferred(); &mut self.target }) else { return };
        // A float (HDR) target composites in f32 with no 8-bit quantisation of the source and no
        // clamp; the BGRA8/UNORM target keeps the integer pipeline. Coverage/scan-conversion is
        // shared (`pixels::rasterize_*`), so only the composite/store differ (`crate::float`).
        if crate::float::is_highp(buf.desc.format) {
            let mut t = crate::float::FloatTarget::new(buf);
            match cmd {
                RasterCmd::FillRect { rect, src_f, aa, blend, .. } => {
                    t.fill_rect(rect, src_f, aa_of(aa), blend_of(blend))
                }
                RasterCmd::FillPolys { figures, winding, src_f, aa, blend, .. } => t.fill_path(
                    &figures,
                    if winding { FillMode::Winding } else { FillMode::Alternate },
                    src_f,
                    aa_of(aa),
                    blend_of(blend),
                ),
            }
            return;
        }
        // A MIN/ADD/MAX fill passes its unquantised float source so the blend rounds once (see
        // Target::src_f); SOURCE_OVER/COPY keep the pre-quantised [u8;4] path.
        fn min_src(t: Target<'_>, blend: u32, src_f: [f32; 4]) -> Target<'_> {
            match blend_of(blend) {
                Blend::Min => t.with_src_f(src_f),
                // A COPY walk inside an IGNORE_ALPHA layer composites the unquantised source too.
                Blend::Copy => t.with_src_f(src_f),
                _ => t,
            }
        }
        let t = Target::new(buf).with_clip(clip).in_ignore_alpha_layer(ignore_alpha_layer);
        match cmd {
            RasterCmd::FillRect { rect, src, src_f, aa, blend, .. } => min_src(t, blend, src_f).fill_rect(rect, src, aa_of(aa), blend_of(blend)),
            RasterCmd::FillPolys { figures, winding, src, src_f, blend, warp28: true, .. } => min_src(t, blend, src_f).fill_warp28(&figures, winding, src, blend_of(blend)),
            RasterCmd::FillPolys { figures, winding, src, src_f, aa, blend, geometry, .. } => min_src(t, blend, src_f).fill_path(
                &figures,
                if winding { FillMode::Winding } else { FillMode::Alternate },
                src,
                aa_of(aa),
                blend_of(blend),
                geometry,
            ),
        }
    }
}

/// A gradient or bitmap/image brush: a per-pixel premultiplied source ([`Brush`]) realized against
/// the device, plus the device domain for cross-device validation.
#[derive(Clone)]
pub struct PixelBrush {
    pub(crate) domain: Domain,
    pub(crate) brush: Brush,
    /// The device-independent definition, retained so a command-list replay can re-realize the brush
    /// under the replay transform (native realizes brushes at draw time). `None` for a brush with no
    /// re-realizable definition (an image brush / COLR ramp) — such a brush falls back to translation.
    pub(crate) def: Option<crate::brush::BrushDef>,
    /// A solid brush's straight colour and opacity, as printing writes it.
    pub(crate) solid: Option<([f32; 4], f32)>,
    /// An effect image brush's definition, realized again per draw ([`DeviceContext::image_brush_for_draw`]).
    pub(crate) image: Option<std::rc::Rc<ImageBrushDef>>,
    /// A cropped bitmap image brush's tile, which each draw realizes into the frame's atlas
    /// ([`DeviceContext::image_brush_for_draw`]); the draw itself samples the creation-time crop.
    pub(crate) crop: Option<ImageCrop>,
    /// The error a draw with this brush latches instead of drawing (an image brush native can't realize).
    pub(crate) fail: Option<HRESULT>,
    /// What a command's copy of the brush takes in the command batch ([`crate::batch`]): 56 bytes for a linear gradient
    /// or a bitmap brush, 64 for a radial gradient, 80 for an image brush (24 for a solid colour).
    pub(crate) batch: u32,
    /// The constant rows a fill with the brush writes in the target's queue ([`crate::batch`]); `None` for an image brush of
    /// an effect, a command list or a bitmap crop, whose fill is an operation of the deferred image context.
    pub(crate) rows: Option<u32>,
}

impl PixelBrush {
    /// What a fill with the brush queues on the target.
    pub(crate) fn queued(&self) -> crate::batch::Prim {
        match self.rows {
            Some(r) => crate::batch::Prim::Brush(self as *const PixelBrush as usize, r),
            None => crate::batch::Prim::Image,
        }
    }
}

/// What [`DeviceContext::image_brush_for_draw`] needs of an effect image brush: the effect, its
/// BorderRect tile (pixel rect), the tile-texel → brush matrix and the brush's modes.
pub(crate) struct ImageBrushDef {
    effect: crate::effects::Effect,
    tile: [i32; 4],
    m: [f32; 6],
    extend: [u32; 2],
    interp: u32,
    opacity: f32,
    /// What the brush was made from, under which context DPI: its source rect, brush matrix and DPI.
    made: ([f32; 4], Option<[f32; 6]>, (f32, f32)),
    /// The atlas set (its generation), the primitive of the brush's last fill ([`DeviceContext::prims`]) and the buffer
    /// precision the brush first drew at in that batch.
    first_precision: core::cell::Cell<(u64, u64, u32)>,
}

/// What a draw with a cropped bitmap image brush needs to size that brush's realization: its border tile (pixel rect),
/// the tile-texel → brush matrix and the interpolation.
#[derive(Clone)]
pub(crate) struct ImageCrop {
    tile: [i32; 4],
    texels: std::rc::Rc<Bitmap>,
    m: [f32; 6],
    extend: [u32; 2],
    interp: u32,
    opacity: f32,
    /// What the brush was made from: its source rect, brush matrix and the bitmap's DPI.
    made: ([f32; 4], Option<[f32; 6]>, (f32, f32)),
    /// The texels are a command list's realization.
    pub(crate) list: bool,
    /// That command list and the brush→device matrix its texels were realized for.
    list_src: Option<(CommandList, [f32; 6])>,
    /// The atlas set (its generation) and the buffer precision its Border cells were first realized at in that set.
    first_precision: std::rc::Rc<core::cell::Cell<(u64, u32)>>,
}

/// The reach and pre-scale of the matrix transform an image brush keeps in its graph, or `None` where d2d1 folds the
/// brush's AffineTransform into the brush itself (NEAREST and LINEAR; CUBIC and MULTI_SAMPLE_LINEAR for a lone brush).
/// ANISOTROPIC keeps it, reaching 1 texel; HIGH_QUALITY_CUBIC other than a pure scale draws through it as CUBIC,
/// 2 texels, behind a Scale effect by its pre-scale factors where an axis minifies.
/// ponytail: a pure-scale HIGH_QUALITY_CUBIC (both above 0.01, no translation: a Scale effect alone) keeps the folded reach.
/// A HIGH_QUALITY_CUBIC 2D affine transform's need over its request `d` when its input is unbounded, as
/// [`DeviceContext::image_brush_need`] forms a kept transform's: the cubic's input (the prefilter's output) and the
/// prefilter's own input, each pass asked for only what the next reads.
pub(crate) fn hq_kept_need(fwd: [f32; 6], d: [i32; 4]) -> Option<([i32; 4], [i32; 4])> {
    let (e, ps) = kept_affine(5, &fwd)?;
    let inset = |v: i32, lo: i32| v as f32 + if v == lo { 0.5 } else { -0.5 };
    let (kx, ky) = (1.0 / ps[0], 1.0 / ps[1]);
    let [a, b, c, dd, e0, f] = [fwd[0] * kx, fwd[1] * kx, fwd[2] * ky, fwd[3] * ky, fwd[4], fwd[5]];
    let (det, tx, ty) = ((a * dd) - (c * b), (c * f) - (e0 * dd), (e0 * b) - (a * f));
    let pts = [(d[0], d[1]), (d[2], d[1]), (d[0], d[3]), (d[2], d[3])].map(|(x, y)| (inset(x, d[0]), inset(y, d[1])))
        .map(|(x, y)| [((x * dd + y * -c) + tx) / det, ((x * -b + y * a) + ty) / det]);
    let lo = |k: usize| pts.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
    let hi = |k: usize| pts.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
    let m = [(lo(0) - e + 0.5).floor(), (lo(1) - e + 0.5).floor(), ((hi(0) + e) - 0.5).ceil(), ((hi(1) + e) - 0.5).ceil()];
    let reach = |s: f32| if s > 1.0 { 2.0 } else if s == 1.0 { 1.0 } else if s > 0.5 { 4.0 } else { (2.0 / s + 0.5).floor() };
    let (ex, ey) = (reach(ps[0]), reach(ps[1]));
    let n = [(m[0] + 0.5) / ps[0] - ex, (m[1] + 0.5) / ps[1] - ey, ((m[2] - 0.5) / ps[0] + ex) - 0.5, ((m[3] - 0.5) / ps[1] + ey) - 0.5];
    let fit = |v: f32| v.is_finite() && v.abs() < 1e6;
    (m.iter().chain(n.iter()).all(|v| fit(*v))).then(|| (m.map(|v| v as i32), [(n[0] + 0.5).floor() as i32, (n[1] + 0.5).floor() as i32, n[2].ceil() as i32, n[3].ceil() as i32]))
}

fn kept_affine(interp: u32, m: &[f32; 6]) -> Option<(f32, [f32; 2])> {
    match interp {
        4 => Some((1.0, [1.0; 2])),
        5 if !(m[0] > 0.01 && m[1] == 0.0 && m[2] == 0.0 && m[3] > 0.01 && m[4] == 0.0 && m[5] == 0.0) => {
            Some((2.0, crate::effects::hq_prescale_factor(*m)))
        }
        _ => None,
    }
}

/// The mip grid an ANISOTROPIC brush's need snaps to: the least power of two (up to 128) not under the coverage, the
/// longer of the device→texel matrix `inv`'s columns; `None` when that does not minify past a texel.
fn aniso_mip_grid(inv: &[f32; 6]) -> Option<i32> {
    let coverage = crate::warpmath::sqrt((inv[0] * inv[0] + inv[1] * inv[1]).max(inv[2] * inv[2] + inv[3] * inv[3]));
    if coverage <= 1.0 { return None; }
    let mut grid = 1i32;
    while (grid as f32) < coverage && grid < 128 { grid *= 2; }
    Some(grid)
}

/// Whether a border over input rect `inner` renders output rect `need` with its pixel shader over the input rather than as
/// cells: past 25 tiles of `inner` in `need`, a CLAMP axis counting one tile (it repeats nothing), as does an axis one pixel
/// across (the border's inner rect drops its extend there), and only for an input within ±100000 that is not empty (d2d1's
/// resolver; VM DDI of a WRAP x WRAP 4x1 crop over 34x170: 1530 cells).
fn border_shader(inner: [i32; 4], need: [i32; 4], extend: [u32; 2]) -> bool {
    if inner[0] < -100_000 || inner[1] < -100_000 || inner[2] > 100_000 || inner[3] > 100_000 || inner[0] >= inner[2] || inner[1] >= inner[3] {
        return false;
    }
    let extend = border_extend(inner, extend);
    let tiles = |k: usize| if extend[k] == 0 { 1 } else { ((need[k + 2] - need[k]) as u32 / (inner[k + 2] - inner[k]) as u32).max(1) as u64 };
    tiles(0) * tiles(1) > 25
}

/// The extend a border renders with over input rect `inner`: an axis one pixel across (or empty) drops its extend to
/// CLAMP (d2d1's border inner rect, which its shader choice, cells and pixel shader take; its input request keeps the
/// brush's extend).
fn border_extend(inner: [i32; 4], extend: [u32; 2]) -> [u32; 2] {
    [0, 1].map(|k| if (inner[k + 2] - inner[k]) as u32 <= 1 { 0 } else { extend[k] })
}

/// What a border over input rect `inner` asks of its input for output rect `need`, per axis by its extend mode: CLAMP
/// the need clamped into the input; WRAP the need wrapped into one period when it fits there unbroken, else all of it;
/// MIRROR the need folded into the input when its ends fold the same way within one period, from the edge they share to
/// the farther end when they fold apart within two, else all of it (d2d1's border transform's input request).
pub(crate) fn border_request(inner: [i32; 4], need: [i32; 4], extend: [u32; 2]) -> [i32; 4] {
    let axis = |k: usize| -> (i32, i32) {
        let (l, r1, a, b) = (inner[k] as i64, inner[k + 2] as i64 - 1, need[k] as i64, need[k + 2] as i64 - 1);
        let p = r1 - l + 1;
        if p <= 0 || b < a {
            return (inner[k], inner[k + 2]);
        }
        let (lo, hi) = match extend[k] {
            1 => {
                let (ma, mb) = ((a - l).rem_euclid(p) + l, (b - l).rem_euclid(p) + l);
                if b - a + 1 > p || ma > mb { (l, r1) } else { (ma, mb) }
            }
            2 => {
                let fold = |v: i64| -> (i64, bool) {
                    let k = (v - l).div_euclid(p);
                    let m = (v - l).rem_euclid(p);
                    if k & 1 == 1 { (r1 - m, true) } else { (l + m, false) }
                };
                let ((ma, fa), (mb, fb)) = (fold(a), fold(b));
                let span = b - a + 1;
                if fa == fb {
                    if span < p { if fa { (mb, ma) } else { (ma, mb) } } else { (l, r1) }
                } else if span >= 2 * p {
                    (l, r1)
                } else if fa || !fb {
                    (l, ma.max(mb))
                } else {
                    (ma.min(mb), r1)
                }
            }
            _ => (a.min(r1).max(l), b.max(l).min(r1)),
        };
        (lo as i32, (hi + 1) as i32)
    };
    let ((l, r), (t, b)) = (axis(0), axis(1));
    [l, t, r, b]
}

/// The border cells over need region `n`: d2d1 `GenerateNineGrid` when both axes CLAMP ([`border_extend`]; per axis
/// `[n.l, l)`, `[l, r)`, `[r, n.r)`), else `GenerateRepeatingCells` (the tile grid aligned to `tile`),
/// each cell clipped to `n` with its screen rect relative to `n`. The edges' input coordinates follow
/// `CBorderVertexRenderData::GetVertexInput`: a CLAMP vertex past the tile samples the edge texel's
/// centre, WRAP repeats, MIRROR reverses the odd tiles.
fn border_cells(tile: [i32; 4], n: [i32; 4], extend: [u32; 2]) -> Vec<([i32; 4], [f32; 4])> {
    let extend = border_extend(tile, extend);
    let input = |k: usize, x: i32, vt: i32| {
        let (l, r) = (tile[k], tile[k + 2]);
        let (w, v) = (r - l, x - vt);
        match extend[k] {
            0 if v < l => l as f32 + 0.5,
            0 if v >= r => r as f32 - 0.5,
            0 => x as f32,
            1 => ((v - l).rem_euclid(w) + l) as f32 + vt as f32,
            _ if (v - l).div_euclid(w) & 1 == 1 => (r - 1 - (v - l).rem_euclid(w)) as f32 + (1 - vt) as f32,
            _ => ((v - l).rem_euclid(w) + l) as f32 + vt as f32,
        }
    };
    let axis = |k: usize| {
        let (t0, t1, n0, n1) = (tile[k], tile[k + 2], n[k], n[k + 2]);
        let edges: Vec<i32> = if extend == [0, 0] {
            vec![n0, t0, t1, n1]
        } else {
            let w = t1 - t0;
            let mut d = t0.rem_euclid(w) - n0.rem_euclid(w);
            if d > 0 {
                d -= w;
            }
            (n0 + d..n1).step_by(w as usize).chain([n1.max(n0 + d)]).collect()
        };
        edges.windows(2).map(|e| (e[0].max(n0), e[1].min(n1))).filter(|(a, b)| a < b).collect::<Vec<_>>()
    };
    let (xs, ys) = (axis(0), axis(1));
    let mut cells = Vec::with_capacity(xs.len() * ys.len());
    for &(y0, y1) in &ys {
        for &(x0, x1) in &xs {
            cells.push(([x0 - n[0], y0 - n[1], x1 - n[0], y1 - n[1]], [input(0, x0, 0), input(1, y0, 0), input(0, x1, 1), input(1, y1, 1)]));
        }
    }
    cells
}

/// [`border_cells`] filled from the realized `tile` by texel copies (an effect whose last pass the
/// cells cannot replace).
fn border_fill(t: &Bitmap, tile: [i32; 4], n: [i32; 4], extend: [u32; 2]) -> Bitmap {
    let (w, h) = ((n[2] - n[0]) as usize, (n[3] - n[1]) as usize);
    let at = |v: i32, len: i32, e: u32| match e {
        0 => v.clamp(0, len - 1) as usize,
        _ => {
            let p = v.rem_euclid(if e == 2 { 2 * len } else { len });
            (if p >= len { 2 * len - 1 - p } else { p }) as usize
        }
    };
    // A texel's bytes: 4 for a byte intermediate, 16 for a float one.
    let k = if crate::float::is_highp(t.format) { 16 } else { 4 };
    let mut px = vec![0u8; w * h * k];
    if t.width as i32 == tile[2] - tile[0] && t.height as i32 == tile[3] - tile[1] {
        for y in 0..h {
            let sy = at(n[1].saturating_add(y as i32).saturating_sub(tile[1]), t.height as i32, extend[1]);
            for x in 0..w {
                let sx = at(n[0].saturating_add(x as i32).saturating_sub(tile[0]), t.width as i32, extend[0]);
                let i = (sy * t.width as usize + sx) * k;
                px[(y * w + x) * k..][..k].copy_from_slice(&t.premul_bgra[i..i + k]);
            }
        }
    }
    Bitmap { width: w as u32, height: h as u32, premul_bgra: px, format: if k == 16 { t.format } else { DXGI_FORMAT_B8G8R8A8_UNORM }, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: t.dpi }
}

/// Allocate a premultiplied BGRA8 target bitmap of `width`×`height` at `dpi` (what a bitmap render
/// target wraps). Pixels start transparent black.
/// The image an `ID2D1ImageBrush` samples ([`DeviceContext::create_image_brush`]).
/// What [`DeviceContext::transformed_image_need`] finds a transformed infinite image's draw does.
pub(crate) enum ImageNeed {
    Draws,
    Nothing,
    TooLarge,
}

pub enum BrushImage<'a> {
    Bitmap(&'a Bitmap),
    Effect(&'a crate::effects::Effect),
    CommandList(&'a CommandList),
}

pub fn bitmap_target(width: u32, height: u32, dpi: f32) -> PixelBuffer {
    PixelBuffer {
        desc: ImageDesc {
            width,
            height,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alpha_mode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            dpi_x: dpi,
            dpi_y: dpi,
        },
        stride: width as usize * 4,
        data: vec![0; width as usize * height as usize * 4],
    }
}

/// The fast image-draw path's placement test: it rejects a device position when
/// `|RoundSat(v) − v| ≥ 1/32`. So a NaN passes, placed at RoundSat's INT_MIN, and a value past
/// ±2147483600 saturates and fails. At that NaN placement the copy modes still clear the target and
/// every other mode draws nothing (w_bm di2/di3, r11 16512); a ±3e9 offset takes the slow path.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
/// The image rect a draw through `m` (image pixels to device pixels, `[a, b, c, d, tx, ty]`) needs for the device
/// pixel rect `r`: the pixel centres (pixel edges for MULTI_SAMPLE_LINEAR) mapped back through `m`'s adjoint in f32,
/// grown by the filter's reach and saturated to i32 (Direct2D's bounding-box need rect).
/// The share of device pixel `x` that MULTI_SAMPLE_LINEAR reads inside an atlas edge at device `end`: the mean of
/// its sub-samples at x + 0.25 and x + 0.75, each the bilinear weight of the texels below the edge.
fn msl_edge_cover(x: f32, end: f32) -> f32 {
    let w = |p: f32| (end + 0.5 - p).clamp(0.0, 1.0);
    (w(x + 0.25) + w(x + 0.75)) * 0.5
}

/// An effect output's HIGH_QUALITY_CUBIC placement drawn (as CUBIC) into the frame atlas: a quad over the device rect `quad`
/// at atlas `slot`, sampling the output from its own atlas at `source`. `m` places the bitmap's texels on the
/// device, its texel (0, 0) the output pixel `bl`. The vertex shader takes each corner's texcoord as the output position under
/// the adjugate of the output's matrix, less the corner, over the texture size, plus the corner's texel there; WARP fits that
/// texcoord's plane at the quad's position in the atlas, and the pixel shader steps back from it by the cubic phase (VM DDI of
/// r30 42970: a sigma-0.3 blur's 19x20 placement at frame-atlas x 77, beside two crop fills' cells, 14 texels ±1 against the
/// same quad at x 54; both exact when emulated from the shaders).
fn hq_placement_sampler(bitmap: &Bitmap, m: [f32; 6], bl: [i32; 2], quad: [i32; 4], slot: [i32; 2], source: [i32; 2]) -> impl Fn(f32, f32) -> [f32; 4] + '_ {
    let phys = [(quad[0] - slot[0]) as f32, (quad[1] - slot[1]) as f32];
    let m_out = [m[0], m[1], m[2], m[3], m[4] - m[0] * bl[0] as f32, m[5] - m[3] * bl[1] as f32];
    let dims = [(bitmap.width + 4).next_power_of_two().max(512), (bitmap.height + 4).next_power_of_two().max(512)];
    let q = quad.map(|v| v as f32);
    let det = m_out[0] * m_out[3] - m_out[1] * m_out[2];
    let tex = crate::sampling::Texture { data: &bitmap.premul_bgra, width: bitmap.width, height: bitmap.height };
    // The quad's two triangles' planes, set up once (the lower holds the bottom-left corner, the upper the top-right).
    let lower = crate::brush::bitmap_quad_at(&m_out, dims, source, q, q[0], q[3], phys);
    let upper = crate::brush::bitmap_quad_at(&m_out, dims, source, q, q[2], q[1], phys);
    move |x: f32, y: f32| {
        if x < q[0] || y < q[1] || x > q[2] || y > q[3] { return [0.0; 4]; }
        let planes = if (y - q[1]) * (q[2] - q[0]) > (x - q[0]) * (q[3] - q[1]) { lower } else { upper };
        let uv = planes.map(|a| a[0] * (x - phys[0]) + (a[1] * (y - phys[1]) + a[2]));
        let phase = [(m_out[3] * x - m_out[2] * y + (m_out[2] * m_out[5] - m_out[3] * m_out[4])) / det,
            (-m_out[1] * x + m_out[0] * y + (m_out[1] * m_out[4] - m_out[0] * m_out[5])) / det];
        let [b, g, r, a] = tex.sample_hqcubic_unclamped_at([crate::sampling::Extend::Transparent; 2], uv, phase, dims, [bl[0] - source[0], bl[1] - source[1]], &|_, _| None).map(|v| v.clamp(0.0, 1.0));
        [r, g, b, a]
    }
}

pub(crate) fn adjoint_need(m: [f32; 6], r: [i32; 4], interp: u32) -> [i32; 4] {
    let [a, b, c, d, tx, ty] = m;
    // Saturating f32 → i32, NaN to i32::MIN as the conversion instruction gives: nearest with ties up, and ceiling.
    let round_sat = |v: f32| if v.is_nan() { i32::MIN } else { let r = v.round_ties_even(); (if r - v == -0.5 { r + 1.0 } else { r }) as i32 };
    let ceil_sat = |v: f32| if v.is_nan() { i32::MIN + 1 } else { v.ceil() as i32 };
    let det = a * d - b * c;
    let adj = [d, -b, -c, a, c * ty - d * tx, b * tx - a * ty];
    // ponytail: HIGH_QUALITY_CUBIC takes CUBIC's reach; r27 32905's 1e-6 replay fails and the layers lane's 84
    // controls (scales 0.1 to 2, rotations, skews) pass either way, so its reach at the 4096 edge is unprobed.
    let reach = match interp { 0 => 0.53125, 2 | 5 => 2.0, _ => 1.0 };
    let inset = if interp == 3 { 0.0 } else { 0.5 };
    let (mut nx, mut ny) = ([f32::INFINITY, f32::NEG_INFINITY], [f32::INFINITY, f32::NEG_INFINITY]);
    for x in [r[0] as f32 + inset, r[2] as f32 - inset] {
        for y in [r[1] as f32 + inset, r[3] as f32 - inset] {
            let (ix, iy) = ((x * adj[0] + y * adj[2] + adj[4]) / det, (x * adj[1] + y * adj[3] + adj[5]) / det);
            nx = [nx[0].min(ix), nx[1].max(ix)];
            ny = [ny[0].min(iy), ny[1].max(iy)];
        }
    }
    if det * det > 0.0 {
        [round_sat(nx[0] - reach), round_sat(ny[0] - reach), ceil_sat(nx[1] + reach - 0.5), ceil_sat(ny[1] + reach - 0.5)]
    } else {
        [i32::MIN, i32::MIN, i32::MAX, i32::MAX]
    }
}

pub(crate) fn fast_whole(v: f32) -> bool {
    let r = if v < -2147483600.0 { i32::MIN as f32 } else if v >= 2147483600.0 { i32::MAX as f32 } else { v.round() };
    !((r - v).abs() >= 0.03125)
}

#[cfg(test)]
mod aliased_check_tests {
    use super::*;
    use crate::resource::Domain;

    // A FillMesh/DrawSpriteBatch under PER_PRIMITIVE antialias latches WRONG_STATE even when an earlier
    // inf-X FillMesh has nan-poisoned the pipeline — native validates the mode regardless of poison
    // (7000-7999 rerun 7750: poisoned op9, op11 FillMesh under aa=0 still latches @11).
    #[test]
    fn aliased_check_latches_wrong_state_under_poison() {
        let mut dc = DeviceContext::new(Domain { factory_id: 0, device_id: 0 });
        dc.begin_draw();
        dc.mesh_bad = vec![true]; // an earlier inf-X FillMesh faulted the frame
        dc.set_antialias_mode(0); // PER_PRIMITIVE
        assert!(!dc.aliased_draw_check(), "per-primitive FillMesh rejects");
        assert_eq!(dc.current_error(), WRONG_STATE, "and latches WRONG_STATE despite the poison");

        // Under ALIASED the draw proceeds (the poison drops only its pixels) with no error latched.
        let mut dc2 = DeviceContext::new(Domain { factory_id: 0, device_id: 0 });
        dc2.begin_draw();
        dc2.mesh_bad = vec![true];
        dc2.set_antialias_mode(1); // ALIASED
        assert!(dc2.aliased_draw_check(), "the poison does not stop the op");
        assert_eq!(dc2.current_error(), S_OK, "and no WRONG_STATE — aa is aliased");
    }

    // WARP's tile height, and the tiles a faulted batch completes: r14 19633's 16x128 order 15F, 4, 14F... keeps tile 4.
    #[test]
    fn warp_tiles_and_survivors() {
        assert_eq!([3, 8, 16, 96, 128, 320, 1024].map(warp_tile_rows), [8, 2, 8, 8, 8, 10, 32]);
        let mut dc = DeviceContext::new(Domain { factory_id: 0, device_id: 0 });
        dc.mesh_bad = (0..16).map(|t| t >= 11).collect();
        let strips = (4..16).fold(0u64, |m, t| m | 1 << t);
        dc.warp_nodes = vec![(2, strips, false), (8, 1 << 4 | 1 << 15, false), (1, u64::MAX >> 48, false)];
        let keep = dc.warp_survivors();
        assert_eq!((0..16).filter(|&t| keep[t]).collect::<Vec<_>>(), [4]);
    }
}

/// Record one clipped mesh triangle (`[x, y, attr]` device px) inside the mesh `clip` on an `h`-row target: a
/// primitive of the mesh draw's node in `nodes` (`open`: that node is the last), binned to WARP's tiles
/// ([`warp_tile_rows`]), and the tiles where it faults set in `bad` (sized to the target's tiles on the first fault;
/// see [`mesh_fault_bands`]). `paint` receives the pixels its inverted quads still colour. `nan_faults`: a fan with a
/// NaN clip value can fault (any mesh fill but an image brush's).
fn note_mesh_bands(nodes: &mut Vec<(u32, u64, bool)>, open: &mut bool, bad: &mut Vec<bool>, t: [[f32; 3]; 3], clip: [i64; 4], h: usize, nan_faults: bool, paint: impl FnMut(usize, usize)) {
    let q = cvt_nan_positions(t);
    let p = warp_fixed(q);
    // A back face never reaches setup; a front face is one primitive of the mesh draw's node (a mesh's triangles are one
    // draw; another draw between starts a new node), binned by its 24.8 bounds, whole rows out, to the tiles they reach
    // on the target, whatever the scissor.
    if !crate::warp::setup_accepts(q) {
        return;
    }
    let th = warp_tile_rows(h as u32) as i64;
    let rows = ((h as i64 + th - 1) / th).min(64);
    let (top, bottom) = (p.iter().map(|v| v[1] as i32).min().unwrap_or(0) >> 8, p.iter().map(|v| v[1] as i32).max().unwrap_or(0).wrapping_add(255) >> 8);
    let (k0, k1) = ((top as i64 / th).max(0), ((th + bottom as i64 - 1) / th).clamp(0, rows));
    if !*open || nodes.is_empty() {
        nodes.push((0, 0, false));
        *open = true;
    }
    if let Some(n) = nodes.last_mut() {
        n.0 += 1;
        n.1 |= (k0..k1).fold(0u64, |m, k| m | 1 << k);
    }
    let Some((r0, r1)) = tri_rows(&p, clip) else { return };
    if t.iter().all(|v| v[0].is_finite() && v[1].is_finite()) {
        return;
    }
    let mut hit = vec![false; h.div_ceil(th as usize)];
    mesh_fault_bands(t, &p, (r0, r1), clip, th, &mut hit, nan_faults, paint);
    if hit.contains(&true) {
        bad.resize(hit.len(), false);
        bad.iter_mut().zip(hit).for_each(|(b, h)| *b |= h);
    }
}

/// Set the tiles (`th` rows each) where a clipped mesh triangle with a non-finite position (24.8 positions `p`,
/// pixel rows `r0..=r1` inside `clip`) faults WARP's rasterizer.
///
/// Setup keys the triangle's winding on the wrapped 32-bit area ([`crate::warp::setup_accepts`]), but
/// the edge walk steps the true edges. When the exact winding disagrees
/// ([`crate::warp::exact_front_facing`]) every row's span comes out inverted: it starts at the
/// triangle's right edge and ends at its left. Spans are clamped to the clip columns, and the fill
/// kernel walks each 2-row quad row from `min(start) >> 1` to `(max(end) + 1) >> 1` quads, counting
/// down to an exact zero; a row outside the triangle is `(0x7FFF, 0)`. A quad row whose end comes
/// before its start never reaches zero, runs off the band buffer and faults that tile's job. A clipped
/// vertex carrying a NaN clip value faults the same way under a solid, gradient or bitmap brush (VM probes: a
/// 3.4e38-y triangle's fan wipes the frame, r18 23277), but not under an image brush (the same mesh with one
/// draws, r14 19650), nor a sprite's (`nan_faults`). Its colour comes out NaN, so its quad rows that do run
/// paint nothing (r11 16690, r14 19786).
///
/// A quad row whose end lies past its start does run: the kernel colours each of its rows' pixels `x`
/// with `(x − start) < (end − start)` compared unsigned in 32 bits, so an inverted span one pixel short
/// colours its `start` pixel (and, wrapping, all but `end` of the quads), an empty one nothing (VM
/// probes: 214 non-finite meshes pixel-exact). `paint` gets those pixels inside the clip.
fn mesh_fault_bands(t: [[f32; 3]; 3], p: &[[i64; 2]; 3], (r0, r1): (i64, i64), clip: [i64; 4], th: i64, bad: &mut [bool], nan_faults: bool, mut paint: impl FnMut(usize, usize)) {
    let nan_colour = t.iter().any(|v| v[2].is_nan());
    if (nan_colour && !nan_faults) || crate::warp::exact_front_facing(cvt_nan_positions(t)) {
        return;
    }
    // Per row: (start, end) pixel columns of the inverted span, clamped to the clip.
    let span = |row: i64| -> (i64, i64) {
        if row < r0 || row > r1 {
            return (0x7FFF, 0);
        }
        let yc = (row * 256 + 128) as i128;
        let (mut start, mut end) = (i128::MIN, i128::MAX);
        for k in 0..3 {
            let ([xa, ya], [xb, yb]) = (p[k].map(i128::from), p[(k + 1) % 3].map(i128::from));
            if ya == yb || yc < ya.min(yb) || yc > ya.max(yb) {
                continue;
            }
            // First pixel whose centre is at or right of the edge's x at this row centre.
            let (mut num, mut den) = (xa * (yb - ya) + (xb - xa) * (yc - ya) - 128 * (yb - ya), 256 * (yb - ya));
            if den < 0 {
                (num, den) = (-num, -den);
            }
            let px = num.div_euclid(den) + i128::from(num.rem_euclid(den) != 0);
            start = start.max(px);
            end = end.min(px);
        }
        if start == i128::MIN {
            return (0x7FFF, 0);
        }
        let c = |v: i128| v.clamp(clip[0] as i128, clip[2].max(clip[0]) as i128) as i64;
        (c(start), c(end))
    };
    for qr in r0.div_euclid(2)..=r1.div_euclid(2) {
        let (a, b) = (span(2 * qr), span(2 * qr + 1));
        let (x0, x1) = (a.0.min(b.0) >> 1, (a.1.max(b.1) + 1) >> 1);
        if x1 < x0 {
            if let Some(band) = bad.get_mut((2 * qr / th) as usize) {
                *band = true;
            }
        } else if x1 > x0 && !nan_colour {
            for (row, (start, end)) in [(2 * qr, a), (2 * qr + 1, b)] {
                for x in (2 * x0).max(clip[0])..(2 * x1).min(clip[2]) {
                    if ((x - start) as u32) < ((end - start) as u32) && row >= clip[1] && row < clip[3] {
                        paint(x as usize, row as usize);
                    }
                }
            }
        }
    }
}

/// WARP's rasterizer tile height on a target `h` rows tall: tiles are full-width bands of `h` over 8 per worker thread
/// (the VM's 4: `h / 32`), at least 8 rows, a quarter of the target when that would cover it, rounded up to even.
pub(crate) fn warp_tile_rows(h: u32) -> u32 {
    let mut th = (h / 32).max(8);
    if th >= h && h / 4 >= 2 {
        th = h / 4;
    }
    th + (th & 1)
}

/// A triangle's positions in 24.8 as WARP's setup converts them (`cvtss2si`, round to nearest even):
/// a non-finite or out-of-range coordinate becomes `i32::MIN`.
fn warp_fixed(pos: [[f32; 2]; 3]) -> [[i64; 2]; 3] {
    pos.map(|v| {
        v.map(|c| {
            let s = c * 256.0;
            if s.is_finite() && s >= i32::MIN as f32 && s < i32::MAX as f32 { s.round_ties_even() as i64 } else { i32::MIN as i64 }
        })
    })
}

/// The pixel rows `[r0, r1]` whose centres a triangle's 24.8 positions span (the top vertex's row
/// in, the bottom vertex's out), cut to the clip rows; `None` when empty.
fn tri_rows(p: &[[i64; 2]; 3], clip: [i64; 4]) -> Option<(i64, i64)> {
    let (ymin, ymax) = (p.iter().map(|v| v[1]).min()?, p.iter().map(|v| v[1]).max()?);
    let r0 = (ymin - 128 + 255).div_euclid(256).max(clip[1]);
    let r1 = ((ymax - 128 + 255).div_euclid(256) - 1).min(clip[3] - 1);
    (r0 <= r1 && clip[0] < clip[2]).then_some((r0, r1))
}

/// A clipped mesh vertex's position as WARP's setup sees it: `cvtss2si` turns a NaN coordinate into
/// `i32::MIN` in 24.8, i.e. −2^23 px.
fn cvt_nan_positions(t: [[f32; 3]; 3]) -> [[f32; 2]; 3] {
    t.map(|v| [v[0], v[1]].map(|c| if c.is_nan() { -8388608.0 } else { c }))
}

/// The triangles WARP rasterizes for one `FillMesh` triangle (DIPs) on a `w×h` target, as native
/// gets there: `MeshRealization::AddTriangles` stores it front-facing (`p1`/`p2` swapped unless
/// `(x1−x0)(y2−y1) − (y1−y0)(x2−x1) > 0`), `SendGeometry` transforms it ([`transform_mesh_point`]) and the
/// vertex writer swaps again unless the transform's determinant is positive; then WARP clips it
/// ([`crate::warp::clip_triangle`]): none when a clip distance is NaN, itself when inside, else the fan.
/// Each vertex is `[x, y, 1]`: the constant third attribute comes out NaN where the clip interpolated
/// with a NaN factor. A fan vertex whose clipped x/y came out NaN stays non-finite; such a triangle
/// never draws, and may fault the frame whatever the brush ([`mesh_fault_bands`], r14 19919 radial).
fn mesh_triangles(m: &Mat, tri: &[[f32; 2]; 3], w: f32, h: f32) -> Vec<[[f32; 3]; 3]> {
    let pos = mesh_setup_triangle(m, tri);
    match crate::warp::clip_triangle(pos, [0.0, 0.0, w, h]) {
        crate::warp::Clipped::Rejected => Vec::new(),
        crate::warp::Clipped::Inside => vec![pos],
        crate::warp::Clipped::Fan(f) => f,
    }
}

/// A mesh triangle in device space, its vertices in the order setup receives them.
fn mesh_setup_triangle(m: &Mat, tri: &[[f32; 2]; 3]) -> [[f32; 3]; 3] {
    let [p0, mut p1, mut p2] = *tri;
    // Both tests are `comiss`-based: only a positive value keeps the order, so a NaN swaps too (fuzz r10
    // 15119's NaN cross: native clips (p0, p2, p1)).
    if !((p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) > 0.0) {
        core::mem::swap(&mut p1, &mut p2);
    }
    let f: [f32; 6] = m.map(|v| v as f32);
    if !(f[3] * f[0] - f[2] * f[1] > 0.0) {
        core::mem::swap(&mut p1, &mut p2);
    }
    [p0, p1, p2].map(|p| {
        let [x, y] = transform_mesh_point(m, p[0], p[1]);
        [x, y, 1.0]
    })
}

/// The fast-widened border cells as the one shape native fills: rectangle figures, even-odd.
fn rect_cells(rects: Vec<[f32; 4]>) -> crate::geometry::Geometry {
    use crate::geometry::{FillMode, Geometry};
    Geometry::Group { fill: FillMode::Alternate, children: rects.into_iter().map(Geometry::Rect).collect() }
}

/// Native's `DrawRectangle` batches the rect swapped into order — left/right
/// when `left > right`, top/bottom when `top > bottom` (a NaN compares false and stays) — so the
/// target's `DrawRectangle` never sees an inverted rect (fuzz r12 17547, 17579; r13 18216).
fn normalized_rect([l, t, r, b]: [f32; 4]) -> [f32; 4] {
    let (l, r) = if l > r { (r, l) } else { (l, r) };
    let (t, b) = if t > b { (b, t) } else { (t, b) };
    [l, t, r, b]
}

/// Direct2D's tiling of a draw: each side of the pixel span `a..b` halved until it is 16 px or less.
pub(crate) fn halves(a: i32, b: i32, out: &mut Vec<(i32, i32)>) {
    if b - a <= 16 {
        out.push((a, b));
    } else {
        let m = a + ((b - a) >> 1);
        halves(a, m, out);
        halves(m, b, out);
    }
}

/// Whether a transparent source still changes the target under composite mode `c`: every Porter-Duff mode that
/// clears or replaces the destination outside the source (SOURCE_IN, DESTINATION_IN, SOURCE_OUT, DESTINATION_ATOP,
/// SOURCE_COPY, BOUNDED_SOURCE_COPY).
/// Whether a recorded stream, or a list it draws, pushes a layer.
fn holds_layer(cmds: &[RecCmd]) -> bool {
    cmds.iter().any(|c| match c {
        RecCmd::PushLayer { .. } => true,
        RecCmd::DrawImageList { list, .. } => holds_layer(&list.0.borrow().cmds),
        _ => false,
    })
}

fn transparent_black_affects_output(c: u32) -> bool {
    !matches!(c, 0 | 1 | 5 | 6 | 8 | 9 | 12)
}

/// d2d1's playback target setting a recorded transform `m` through its device-space matrix `d`: `((m·D)·d)·D⁻¹` in f32, `D`
/// the DPI scale (`sx`, `sy`), its inverse `diag(sy, sx)·(1/(sx·sy))`. Both DPI matrices are full products, their zero
/// off-diagonals (`−0` in the inverse) multiplied in: a finite matrix comes out the same, but an infinite entry spreads
/// NaN across its row, as d2d1's does (VM probes g3c/as4, hq9: a list's FillRectangle recorded under an infinite
/// translation plays under a NaN one and is culled; under an infinite scale it plays with a NaN skew and fails).
fn play_sandwich(m: [f32; 6], d: [f32; 6], sx: f32, sy: f32) -> [f32; 6] {
    let z = 0.0f32;
    let p = [sx * m[0] + m[1] * z, sy * m[1] + m[0] * z, sx * m[2] + m[3] * z, sy * m[3] + m[2] * z,
        (sx * m[4] + m[5] * z) + (z - sx * z), (sy * m[5] + m[4] * z) + (z - sy * z)];
    let q = [p[0] * d[0] + d[2] * p[1], d[1] * p[0] + d[3] * p[1], p[2] * d[0] + d[2] * p[3], p[2] * d[1] + d[3] * p[3],
        (p[5] * d[2] + p[4] * d[0]) + d[4], (p[5] * d[3] + p[4] * d[1]) + d[5]];
    let i = 1.0 / (sx * sy);
    let (ix, iy, o) = (sy * i, sx * i, i * -0.0);
    [ix * q[0] + q[1] * o, iy * q[1] + q[0] * o, ix * q[2] + q[3] * o, iy * q[3] + q[2] * o, ix * q[4] + q[5] * o, iy * q[5] + q[4] * o]
}

/// Run `f` on the device rect `r` of `buf` as a buffer of its own, its pixels then put back; on all of `buf` without one.
fn with_sub_buffer(buf: &mut PixelBuffer, r: Option<[f32; 4]>, f: impl FnOnce(&mut PixelBuffer)) {
    let Some(r) = r else { return f(buf) };
    let bpp = crate::bitmap::bytes_per_pixel(buf.desc.format).unwrap_or(4);
    let [x0, y0, x1, y1] = [r[0], r[1], r[2], r[3]].map(|v| v as usize);
    let (x1, y1) = (x1.min(buf.desc.width as usize), y1.min(buf.desc.height as usize));
    if x1 <= x0 || y1 <= y0 { return; }
    let row = (x1 - x0) * bpp;
    let mut sub = PixelBuffer { desc: ImageDesc { width: (x1 - x0) as u32, height: (y1 - y0) as u32, ..buf.desc }, stride: row, data: Vec::with_capacity(row * (y1 - y0)) };
    for y in y0..y1 { sub.data.extend_from_slice(&buf.data[y * buf.stride + x0 * bpp..][..row]); }
    f(&mut sub);
    for y in y0..y1 { buf.data[y * buf.stride + x0 * bpp..][..row].copy_from_slice(&sub.data[(y - y0) * row..][..row]); }
}

/// A pushed layer's pixel rect as it cuts a draw, `None` when it cuts nothing.
/// A layer extends over its content bounds within its geometric mask's bounds, intersected before rounding out: a mask
/// beside the bounds leaves nothing, even inside one pixel (r21 26687). A layer whose device bounds came out NaN (an
/// infinite edge times a zero matrix term, as an inverted infinite axis gives) reaches over its own pixel rect: it spans
/// the plane, it does not empty a layer nested inside it (r15 20968).
/// The output rect of a rotated or skewed bitmap DrawImage's brush (LINEAR and MULTI_SAMPLE_LINEAR): the bitmap's pixel
/// rect grown by half a texel, mapped through `m` (texels to device), its box's low edges rounded to nearest and its high
/// ones less a half up (d2d1's brush transform node). The draw fills every pixel of it at full coverage.
fn brush_node_rect(m: &[f32; 6], bw: f32, bh: f32) -> [f32; 4] {
    brush_node_rect_grown(m, bw, bh, 0.5)
}

fn brush_node_rect_grown(m: &[f32; 6], bw: f32, bh: f32, g: f32) -> [f32; 4] {
    let c = [(-g, -g), (bw + g, -g), (-g, bh + g), (bw + g, bh + g)].map(|(u, v)| [(m[0] * u + m[2] * v) + m[4], (m[1] * u + m[3] * v) + m[5]]);
    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
    let rs = crate::effects::builtin::filters::round_sat;
    [rs(lo(0)) as f32, rs(lo(1)) as f32, (hi(0) - 0.5).ceil(), (hi(1) - 0.5).ceil()]
}

fn layer_clip_px(params: &crate::layer::LayerParams) -> Option<[i32; 4]> {
    if params.bounds_nan {
        return None;
    }
    if params.bounds.iter().any(|v| v.is_nan()) && params.native.is_some() {
        return Some(params.native.as_ref().map_or([0; 4], |n| n.rect));
    }
    let (b, m) = (params.bounds, params.mask_bounds.unwrap_or(params.bounds));
    let b = [b[0].max(m[0]), b[1].max(m[1]), b[2].min(m[2]), b[3].min(m[3])];
    Some(if b[0] > b[2] || b[1] > b[3] { [0; 4] } else { [b[0].floor() as i32, b[1].floor() as i32, b[2].ceil() as i32, b[3].ceil() as i32] })
}

/// A rotated or skewed HIGH_QUALITY_CUBIC image as d2d1's 2D affine transform draws it: each matrix column that shrinks is
/// prefiltered by the Scale passes, then the rest of the matrix places the result with the cubic (VM: a 10x4 bitmap's HQ
/// DrawImage under a 0.74 x 2.04 rotation at 144 dpi, 100 px to 5; r30 42458).
/// `slot`: where the clipped quad's atlas puts the image's rounded-out corner (its slot of the frame atlas).
#[allow(clippy::too_many_arguments)]
/// `spans`: the prescaled rect each prefilter pass draws over ([`hq_kept_need`]'s), else what the multistep scaler's forward
/// span of the whole image is.
/// [`hq_rotated_image`] drawn through an intermediate with no prescale, its texture the 512 atlas framed at `frame`.
pub(crate) fn hq_rotated_image_framed(bitmap: &Bitmap, origin: [i32; 2], matrix: [f32; 6], w: u32, h: u32, precision: u32, frame: Option<[i32; 2]>) -> Bitmap {
    HQ_FRAME.with(|f| f.set(frame));
    let out = hq_rotated_image(bitmap, origin, matrix, w, h, precision, false, false, true, [0; 2], None);
    HQ_FRAME.with(|f| f.set(None));
    out
}

thread_local! {
    /// The atlas frame an unprefiltered HQ quad's texture sits at ([`hq_rotated_image_framed`]).
    static HQ_FRAME: core::cell::Cell<Option<[i32; 2]>> = const { core::cell::Cell::new(None) };
}

pub(crate) fn hq_rotated_image(bitmap: &Bitmap, origin: [i32; 2], matrix: [f32; 6], w: u32, h: u32, precision: u32, highp: bool, float_out: bool, clip: bool, slot: [i32; 2], spans: Option<[i32; 4]>) -> Bitmap {
    use crate::effects::builtin::transform as tfx;
    let factor = crate::effects::hq_prescale_factor(matrix);
    // `origin` is where the image's first texel sits in the space `matrix` maps from: the prescale grid is laid there.
    let (mut pre, mut ox, mut oy, mut m) = (None::<Bitmap>, origin[0], origin[1], matrix);
    for axis in 0..2 {
        let scale = factor[axis];
        if scale < 1.0 {
            let src = pre.as_ref().unwrap_or(bitmap);
            let mut out = [ox, oy, ox + src.width as i32, oy + src.height as i32];
            (out[axis], out[axis + 2]) = match spans { Some(k) => (k[axis], k[axis + 2]), None => crate::effects::hq_scaler_span(out[axis], out[axis + 2], scale) };
            let view = tfx::Input::new(src, ox, oy);
            let view = if pre.is_some() { view.in_atlas() } else { view };
            let next = tfx::hq_downscale_axis(&view, axis, scale, 0.0, 0.0, tfx::Border::Soft, out, precision);
            pre = Some(next);
            ox = out[0];
            oy = out[1];
            // d2d1 forms the remaining transform as diag(1/sx, 1/sy)·M.
            let k = 1.0 / scale;
            m[axis * 2] *= k;
            m[axis * 2 + 1] *= k;
        }
    }
    // Over an unbounded output's kept spans, the cubic quad covers the target from (0, 0) of its atlas, its vertex texcoords
    // through the adjugate of the rest of the matrix and the pixel shader's phase through it at the pixel, framed at the
    // last pass's corner, which sits at (0, 0) of its own (VM DDI of a Vignette over a Border drawn so under a shrinking
    // rotation: the cells and both passes bit for bit, the quad's cb0 the adjugate with det 0.92138, its texcoords the
    // y pass's [-7, -41) corner; through the matrix's inverse 216 px were a unit off).
    if let (Some(p), Some(_), false) = (&pre, spans, clip) {
        let tex = crate::sampling::Texture { data: &p.premul_bgra, width: p.width, height: p.height };
        let quad = (m, [0.0, 0.0, w as f32, h as f32], [ox, oy]);
        return tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, |x, y| {
            let (u, phase) = crate::brush::cell_cubic_uv(&[0.0; 6], ATLAS_TEXTURE as u32, Some(&quad), x, y, [0.0; 2]);
            let s = tex.sample_hqcubic_unclamped_at([crate::sampling::Extend::Transparent; 2], u, phase, [ATLAS_TEXTURE as u32; 2], [0, 0], &|_, _| None);
            [s[2], s[1], s[0], s[3]]
        });
    }
    // Composited through an intermediate, the last pass's texture holds what the cubic quad's matrix transform needs of it over
    // the target ([`DeviceContext::matrix_need_poly_at`]) within the pass, a texel in only on an axis whose need reaches past
    // that, as d2d1 sizes an intermediate of its own; the quad still spans the whole pass. The quad's texcoords count from that
    // texture's corner (VM DDI and INT3 trace of WARP's cubic kernel on r46 46290: the prescale pass [-3, 14) x [-3, 20) at
    // (1, 0) of its texture, need [-7, -3, 18, 20], where ours spanned rows from -20; same texels, the texcoords' magnitude
    // flipping 7 Q8 ties).
    let mut toff = if clip { [-1; 2] } else { [0; 2] };
    if let (Some(p), true, None) = (pre.as_ref(), clip, spans) {
        let b = [ox, oy, ox + p.width as i32, oy + p.height as i32];
        if let Some(n) = DeviceContext::matrix_need_poly_at(m, b, [0, 0, w as i32, h as i32]) {
            let (l, t, r, bb) = (n[0].max(b[0]), n[1].max(b[1]), n[2].min(b[2]), n[3].min(b[3]));
            let ring = [(n[0] < l || n[2] > r) as i32, (n[1] < t || n[3] > bb) as i32];
            if l < r && t < bb { toff = [l - ring[0] - ox, t - ring[1] - oy]; }
        }
    }
    // The prefilter's passes span what the multistep scaler's do. Composited through an intermediate, the last one sits in
    // its own texture a texel in, the transform's need its input grown by one (VM DDI of r30 42458's DESTINATION_ATOP draw:
    // the x pass over prescaled [-3, 10) at (1, 1), where the forward span started at -2 at the origin).
    let view = match &pre { Some(b) => tfx::Input::new(b, ox, oy).in_atlas().with_texture_offset(toff), None => match HQ_FRAME.with(|f| f.get()) {
        Some(f) => tfx::Input::new(bitmap, origin[0], origin[1]).in_atlas().with_texture_offset([f[0] - origin[0], f[1] - origin[1]]),
        None => tfx::Input::new(bitmap, origin[0], origin[1]),
    } };
    let view = if float_out { view.with_float_output() } else { view };
    // Composited through an intermediate, the image holds its device bounds rounded out and the filter's spill past them
    // stays transparent (VM: its DESTINATION_ATOP draw, 14 px to 7); drawn straight over the target it keeps the spill.
    let (bw, bh) = (bitmap.width as f32, bitmap.height as f32);
    let o = origin.map(|v| v as f32);
    let c = [[0.0, 0.0], [bw, 0.0], [0.0, bh], [bw, bh]].map(|[u, v]| [u + o[0], v + o[1]]).map(|[u, v]| [matrix[0] * u + matrix[2] * v + matrix[4], matrix[1] * u + matrix[3] * v + matrix[5]]);
    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor();
    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil();
    // An image running off the target's top or left starts its atlas at the target's edge (VM DDI of r46 46290: the quad
    // drawn into an atlas framed at device (0, 0), its scissor the target, the image's bounds starting left of and above it).
    let (x0, y0, x1, y1) = (lo(0).max(0.0), lo(1).max(0.0), hi(0), hi(1));
    // The cubic quad is drawn into an atlas whose origin is that corner, and WARP clips its triangles to the atlas before
    // fitting their planes (VM DDI of r30 42458's HQ DrawImage under a rotation at 144 dpi: the quad's corners at atlas
    // (-1.2, 14.0) and (-3.6, -1.8), the 13x14 scissor at the atlas origin, which the image's bounds start at; 7 px to 4).
    // That corner sits at the quad's slot of the frame atlas, after what the batch packed there (VM DDI of r30 42458: after
    // an HQ crop's 4x4 slot the quad's corners at (2.8, 14.0) and (0.4, -1.8), its left vertices now inside the atlas).
    let (ax, ay) = (x0 - slot[0] as f32, y0 - slot[1] as f32);
    let sample = if clip { tfx::affine_at_atlas(&view, m, tfx::Interp::HqCubic(0.0), tfx::Border::Soft, [ax, ay]) }
        else { tfx::affine_at_clip(&view, m, tfx::Interp::HqCubic(0.0), tfx::Border::Soft, [0.0; 2], false, None) };
    // The quad, the prefilter grown by the cubic's 1.5-texel reach and mapped, is clipped to the atlas only, so where it
    // spills over what the set drew into the atlas before, it draws over it there, source-over (VM: r30 42458's quad over an
    // HQ crop's 4x4 slot, which the crop's blit, run after the set renders, then reads). Only that overlap is recorded.
    if clip {
        let q = |k: usize, o: f32| (c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min) - o, c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max) - o);
        let ((l, r), (t, b)) = (q(0, ax), q(1, ay));
        let g = 1.5 * (m[0].abs() + m[2].abs()).max(m[1].abs() + m[3].abs());
        let rect = [(l - g).floor().max(0.0) as i32, (t - g).floor().max(0.0) as i32, ((r + g).ceil() as i32).min(ATLAS_TEXTURE), ((b + g).ceil() as i32).min(ATLAS_TEXTURE)];
        if let Some(o) = (rect[0] < rect[2] && rect[1] < rect[3]).then(|| FRAME_SET.with(|f| f.borrow().borrow().overlap(1, rect))).flatten() {
            let (w, h) = (o[2] - o[0], o[3] - o[1]);
            let texels: Vec<[f32; 4]> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| {
                let v = sample((o[0] + x) as f32 + ax + 0.5, (o[1] + y) as f32 + ay + 0.5);
                [v[2], v[1], v[0], v[3]].map(|c| (c.clamp(0.0, 1.0) * 255.0).round_ties_even() / 255.0)
            }).collect();
            let texels = std::rc::Rc::new(texels);
            FRAME_SET.with(|f| f.borrow().borrow_mut().record(1, [o[0], o[1]], [w, h], std::rc::Rc::new(move |x, y| texels[(y * w + x) as usize])));
        }
    }
    tfx::to_bitmap_precision(w, h, 0.0, 0.0, highp, |x, y| if clip && !(x >= x0 && x < x1 && y >= y0 && y < y1) { [0.0; 4] } else { sample(x, y) })
}

/// Holds [`crate::float::DIP_SOURCE`] for one DrawBitmap.
struct DipSourceGuard(Option<crate::float::DipPlacement>);
impl DipSourceGuard {
    fn set(v: Option<crate::float::DipPlacement>) -> Self { Self(crate::float::DIP_SOURCE.with(|c| c.replace(v))) }
}
impl Drop for DipSourceGuard {
    fn drop(&mut self) { crate::float::DIP_SOURCE.with(|c| c.set(self.0)); }
}

/// The side of a frame atlas texture.
const ATLAS_TEXTURE: i32 = 512;

/// WARP's slot-to-target alpha blit of one texel `v` (premultiplied, 0..1) at target pixel `p` of a crop over device rect
/// `rect`, over the target as it was before the crop (`before`): the texel point-sampled, stored as a byte, scaled by the
/// rect's coverage there as a byte `k`, `(p + (p >> 8) + 128) >> 8`, then source-over the target through the output
/// merger's `d·(255 − sα)` form, two roundings rather than one lerp (VM INT3 of r30 42458's op 10 composite, which loads op
/// 7's blit result at its corner (21, 51): (184, 176, 86) over (193, 187, 62) at k = 56, where one lerp gives R 87). The
/// coverage is the rect's on the 8x8 grid.
fn crop_slot_blit(t: &mut PixelBuffer, before: &[u8], p: [i32; 2], rect: [f64; 4], v: [f32; 4]) {
    if p[0] < 0 || p[1] < 0 || p[0] >= t.desc.width as i32 || p[1] >= t.desc.height as i32 { return; }
    let n = |c: i32, lo: f64, hi: f64| (0..8).filter(|k| { let s = c as f64 + (*k as f64 + 0.5) / 8.0; s >= lo && s < hi }).count() as i32;
    let cov = n(p[0], rect[0], rect[2]) * n(p[1], rect[1], rect[3]);
    let k = (cov as f32 * 255.0 / 64.0).round_ties_even() as i32;
    let i = p[1] as usize * t.stride + p[0] as usize * 4;
    let sc = v.map(|c| { let p = (c.clamp(0.0, 1.0) * 255.0).round_ties_even() as i32 * k; ((p + (p >> 8) + 128) >> 8) as f32 });
    let out = crate::brush::over_om(before[i..i + 4].try_into().unwrap(), sc);
    t.data[i..i + 4].copy_from_slice(&out);
}

thread_local! {
    /// The device origin of the intermediate a CUBIC draw off a batched composite renders into, whose pixels its planes
    /// are set up in ([`bitmap_image_axis`]).
    pub(crate) static CUBIC_LOCAL: core::cell::Cell<Option<[f32; 2]>> = const { core::cell::Cell::new(None) };
}

thread_local! {
    /// Set while a crop's composite route draws its uncropped image into the crop's intermediate.
    static IN_CROP_ROUTE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// An ANISOTROPIC effect image brush's cells filled below full opacity: the fill's quad is an intermediate in the frame
/// atlas, its planes set up at its slot there ([`DeviceContext::aniso_slot`]). A crop's quad keeps the device frame (VM DDI
/// of r30 42126's sheared crop at opacity 0.93).
pub(crate) fn aniso_cell_fill(brush: &Brush) -> bool {
    matches!(brush, Brush::Bitmap { interpolation: 4, cell: Some(_), fill_slot: true, .. })
}

/// A shrinking axis-aligned HIGH_QUALITY_CUBIC DrawImage of a bitmap at a placement the prefilter does not land on whole,
/// as d2d1's 2D affine transform draws it: a Scale prefilter by the prescale factor
/// ([`crate::effects::hq_prescale_factor`], a column measured through the translation), then a CUBIC matrix transform
/// over the rest of the matrix, diag(1/f)·M, through its own vertex and pixel shaders (VM DDI and shader dumps of r30
/// 42645's and 42578's probes: the passes emulated bit for bit).
/// - The Scale chain runs its x pass first only when the y factor is the larger, and each pass's output is the input span
///   grown by the kernel's expansion less half a texel and scaled, the low edge rounded and the high one ceiled less a half.
/// - The transform draws its output bounds (the prefilter grown 1.5 texels, mapped and rounded) clipped to the target, at
///   its atlas origin. Its texcoords are the vertex shader's (the adjugate's position less the vertex, a texel step a
///   unit, onto the vertex's atlas texcoord) and the pixel shader's phase is the adjugate of the interpolated position.
/// - The prefilter sits in its atlas from the transform's need: its bounds grown 2 texels when the transform draws all of
///   its bounds, else the clipped corners' pixel centres mapped back and grown 2 texels.
/// `None` when the placement is the bitmap itself at a whole offset, which the plain downscale draws. A factor below a half
/// is one polyphase pass per axis too: Direct2D's multistep scaler splits it into power-of-two passes only below feature
/// level 10 (VM DDI of r30 42225: a 39x50 bitmap at 0.375 drawn as a vertical then a horizontal pass at 0.375).
/// ponytail: the requested rect is clipped by the target only, not by a clip or layer.
fn hq_downscale_placed<'a>(input: &crate::effects::builtin::transform::Input<'a>, bitmap: &Bitmap, matrix: [f32; 6], precision: u32, target: [i32; 2]) -> Option<impl Fn(f32, f32) -> [f32; 4] + 'a> {
    use crate::effects::builtin::filters::round_sat;
    use crate::effects::builtin::transform as tfx;
    let f = crate::effects::hq_prescale_factor(matrix);
    let p = [matrix[0] * (1.0 / f[0]), 0.0, 0.0, matrix[3] * (1.0 / f[1]), matrix[4], matrix[5]];
    if p[0] == 1.0 && p[3] == 1.0 && matrix[4].fract() == 0.0 && matrix[5].fract() == 0.0 { return None; }
    let n = [bitmap.width as i32, bitmap.height as i32];
    let span = |a: usize| crate::effects::hq_scaler_span(0, n[a], f[a]);
    let ((x0, x1), (y0, y1)) = (span(0), span(1));
    let [a, b, c, d, e, ff] = p;
    let rows = [[d, -b, 0.0], [-c, a, 0.0], [c * ff - d * e, b * e - a * ff, a * d - b * c]];
    let fwd = |x: f32, y: f32| [a * x + e, d * y + ff];
    let (lo, hi) = (fwd(x0 as f32 - 1.5, y0 as f32 - 1.5), fwd(x1 as f32 + 1.5, y1 as f32 + 1.5));
    if !lo.iter().chain(&hi).all(|v| v.is_finite() && v.abs() < 1e6) { return None; }
    let have = [round_sat(lo[0]), round_sat(lo[1]), (hi[0] - 0.5).ceil() as i32, (hi[1] - 0.5).ceil() as i32];
    let clip = [have[0].max(0), have[1].max(0), have[2].min(target[0]), have[3].min(target[1])];
    if clip[2] <= clip[0] || clip[3] <= clip[1] || clip[2] - clip[0] > 4096 || clip[3] - clip[1] > 4096 { return None; }
    let need = if clip == have {
        [x0 - 2, y0 - 2]
    } else {
        let back = |x: f32, y: f32| {
            let w = (x * rows[0][2] + y * rows[1][2]) + rows[2][2];
            [((x * rows[0][0] + y * rows[1][0]) + rows[2][0]) / w, ((x * rows[0][1] + y * rows[1][1]) + rows[2][1]) / w]
        };
        let (l, t) = (clip[0] as f32 + 0.5, clip[1] as f32 + 0.5);
        let (r, b) = (clip[2] as f32 - 0.5, clip[3] as f32 - 0.5);
        let c = [back(l, t), back(l, b), back(r, b), back(r, t)];
        [round_sat(c.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min) - 2.0), round_sat(c.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min) - 2.0)]
    };
    // Each pass takes its depth's next slot in the frame's atlas set, in draw order (VM DDI of r30 42098: after a
    // MULTI_SAMPLE_LINEAR brush's 338-wide realization, the placement at (338, 0) of the frame atlas, the prefilter at the
    // need's corner of the next atlas, then the first pass 7 texels into the one below). The prefilter's slot moves the
    // transform's texcoords, the first pass's the second pass's, and the placement's its planes.
    let ps = crate::brush::hq_pass_slot(0, clip[2] - clip[0], clip[3] - clip[1]).unwrap_or([0; 2]).map(|v| v as f32);
    let slot = crate::brush::hq_pass_slot(1, x1 + 2 - need[0], y1 + 2 - need[1]).unwrap_or([0; 2]);
    let down = if f[0] < 1.0 && f[1] < 1.0 && f[1] <= f[0] {
        let at = crate::brush::hq_pass_slot(2, n[0], y1 - y0).unwrap_or([0; 2]);
        let first = tfx::hq_downscale_axis(input, 1, f[1], 0.0, 0.0, tfx::Border::Soft, [0, y0, n[0], y1], precision);
        let mid = tfx::Input::new(&first, 0, y0).in_atlas().with_texture_offset([-at[0], -at[1]]);
        tfx::hq_downscale_axis(&mid, 0, f[0], 0.0, 0.0, tfx::Border::Soft, [x0, y0, x1, y1], precision)
    } else if f[0] < 1.0 && f[1] < 1.0 {
        let at = crate::brush::hq_pass_slot(2, x1 - x0, n[1]).unwrap_or([0; 2]);
        let first = tfx::hq_downscale_axis(input, 0, f[0], 0.0, 0.0, tfx::Border::Soft, [x0, 0, x1, n[1]], precision);
        let mid = tfx::Input::new(&first, x0, 0).in_atlas().with_texture_offset([-at[0], -at[1]]);
        tfx::hq_downscale_axis(&mid, 1, f[1], 0.0, 0.0, tfx::Border::Soft, [x0, y0, x1, y1], precision)
    } else {
        tfx::hq_downscale(input, [f[0], 0.0, 0.0, f[1], 0.0, 0.0], 0.0, tfx::Border::Soft, [x0, y0, x1, y1], precision)
    };
    let need = [need[0] - slot[0], need[1] - slot[1]];
    // Where the prefilter's texels sit past its texcoords' origin, the need's corner.
    let off = [x0 - need[0], y0 - need[1]];
    let q = clip.map(|v| v as f32);
    let step = 1.0f32 / 512.0;
    // The vertex shader: the adjugate's position, less the vertex, a texel step a unit, onto the vertex's atlas texcoord.
    let vs = move |v: [f32; 2]| -> [f32; 4] {
        let r: [f32; 3] = core::array::from_fn(|k| rows[0][k] * v[0] + v[1] * rows[1][k] + rows[2][k]);
        let ph = [r[0] / r[2], r[1] / r[2]];
        let uv = [(v[0] - need[0] as f32) * step, (v[1] - need[1] as f32) * step];
        [v[0], v[1], (ph[0] - v[0]) * step + uv[0], (ph[1] - v[1]) * step + uv[1]]
    };
    let (tl, tr, bl, br) = ([q[0], q[1]], [q[2], q[1]], [q[0], q[3]], [q[2], q[3]]);
    let tris = [[tr, tl, br], [bl, tl, br]];
    // WARP sets the placement's planes up in its atlas's pixels, at its slot (VM DDI of r30 42098: the quad at (338, 0)),
    // each triangle keyed on its first vertex once the clipper has rotated it ([`crate::warp::clip_rotation`]; r30 42578:
    // the upper triangle (tr, tl, br) keyed on tl, its texcoord plane's constant an ulp below tr's, which put the outer
    // taps' Q8 a texel fraction 255 short of the whole texel).
    let planes: Vec<([[i64; 3]; 2], [[f32; 3]; 4])> = tris.iter().map(|t| {
        let t = crate::warp::clip_rotation(t.map(|v| [(v[0] - q[0]) + ps[0], (v[1] - q[1]) + ps[1]]), 512.0, 512.0).map(|i| t[i]);
        let sx = t.map(|v| (((v[0] - q[0]) + ps[0]) * 256.0) as i64);
        let sy = t.map(|v| (((v[1] - q[1]) + ps[1]) * 256.0) as i64);
        let at = t.map(vs);
        ([sx, sy], core::array::from_fn(|k| crate::warp::plane::setup_triangle_attr(sx, sy, at.map(|a| a[k]))))
    }).collect();
    Some(move |x: f32, y: f32| -> [f32; 4] {
        if x < q[0] || y < q[1] || x >= q[2] || y >= q[3] { return [0.0; 4]; }
        let (cx, cy) = ((x - q[0]) + ps[0], (y - q[1]) + ps[1]);
        let (px, py) = ((cx * 256.0) as i64, (cy * 256.0) as i64);
        let inside = |s: &[[i64; 3]; 2]| {
            let e = |i: usize, j: usize| (s[0][j] - s[0][i]) * (py - s[1][i]) - (s[1][j] - s[1][i]) * (px - s[0][i]);
            let k = [e(0, 1), e(1, 2), e(2, 0)];
            k.iter().all(|v| *v >= 0) || k.iter().all(|v| *v <= 0)
        };
        let Some((_, pl)) = planes.iter().find(|(s, _)| inside(s)) else { return [0.0; 4] };
        let ev = |k: usize| pl[k][0] * cx + (pl[k][1] * cy + pl[k][2]);
        let (sx, sy, u, v) = (ev(0), ev(1), ev(2), ev(3));
        let r: [f32; 3] = core::array::from_fn(|k| rows[0][k] * sx + sy * rows[1][k] + rows[2][k]);
        let ph = [r[0] / r[2], r[1] / r[2]];
        let axis = |phase: f32, u: f32, off: i32| {
            let fr = (phase - 0.5) - (phase - 0.5).floor();
            let w = crate::sampling::cubic_weights(fr, 0.0);
            let g = w[1] + w[2];
            let base = u - fr * step;
            let taps = [base - step, base + (w[2] / g) * step, base + 2.0 * step].map(|t| {
                let qq = ((t * 512.0 - 0.5) * 256.0).floor() as i32;
                ((qq >> 8) - off, qq & 255)
            });
            (taps, [w[0], g, w[3]])
        };
        let ((xs, wx), (ys, wy)) = (axis(ph[0], u, off[0]), axis(ph[1], v, off[1]));
        let (dw, dh) = (down.width as i32, down.height as i32);
        let fetch = |tx: i32, ty: i32| -> [i32; 4] {
            if tx < 0 || ty < 0 || tx >= dw || ty >= dh { return [0; 4]; }
            let i = ((ty * dw + tx) * 4) as usize;
            core::array::from_fn(|k| down.premul_bgra[i + k] as i32)
        };
        let s = crate::sampling::hqcubic_windows_unclamped(xs, ys, wx, wy, fetch).map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() / 255.0);
        [s[2], s[1], s[0], s[3]]
    })
}

/// A FillRectangle's (and a PushAxisAlignedClip's) rect as native stores it: left and right swapped unless left <= right (so a NaN edge swaps), top and
/// bottom swapped when top > bottom.
fn fill_rect_order(r: [f32; 4]) -> [f32; 4] {
    let (l, rt) = if r[0] <= r[2] { (r[0], r[2]) } else { (r[2], r[0]) };
    let (t, b) = if r[1] > r[3] { (r[3], r[1]) } else { (r[1], r[3]) };
    [l, t, rt, b]
}

/// A FillOpacityMask's destination and source rects as native stores them: left and right swapped when left > right, top
/// and bottom when top > bottom (a NaN edge stays).
fn mask_rect_order(r: [f32; 4]) -> [f32; 4] {
    let (l, rt) = if r[0] > r[2] { (r[2], r[0]) } else { (r[0], r[2]) };
    let (t, b) = if r[1] > r[3] { (r[3], r[1]) } else { (r[1], r[3]) };
    [l, t, rt, b]
}

#[cfg(test)]
mod deferred_tests {
    use super::*;

    /// A queued root draw that paints the target's first pixel.
    fn paint_first(dc: &mut DeviceContext) {
        dc.deferred.push(([0.0, 0.0, 1.0, 1.0], Box::new(|dc: &mut DeviceContext| {
            if let Some(t) = dc.target.as_mut() {
                t.data[..4].copy_from_slice(&[10, 20, 30, 255]);
            }
        })));
    }

    #[test]
    fn queued_root_draws_wait_while_the_target_is_lent() {
        let mut dc = DeviceContext::new(Domain { factory_id: 1, device_id: 1 });
        dc.target = Some(bitmap_target(4, 4, 96.0));
        paint_first(&mut dc);
        // Lent out for an intermediate: a flush then keeps the queue rather than running it with no target.
        let lent = dc.target.take();
        dc.flush_deferred();
        assert_eq!(dc.deferred.len(), 1, "the queued draw waits while the target is lent");
        // Back, the next touch runs it onto the target.
        dc.target = lent;
        let first = ({ dc.flush_deferred(); dc.target.as_mut() }).map(|t| t.data[..4].to_vec());
        assert!(dc.deferred.is_empty());
        assert_eq!(first.as_deref(), Some(&[10, 20, 30, 255][..]));
    }

    #[test]
    fn swapping_the_target_runs_the_queue_onto_the_old_one() {
        let mut dc = DeviceContext::new(Domain { factory_id: 1, device_id: 1 });
        dc.target = Some(bitmap_target(4, 4, 96.0));
        paint_first(&mut dc);
        // An intermediate swapped in: the queue lands on the target it was made for, before the swap.
        let old = dc.target_swap(Some(bitmap_target(4, 4, 96.0))).unwrap();
        assert!(dc.deferred.is_empty());
        assert_eq!(&old.data[..4], &[10, 20, 30, 255]);
        assert_eq!(&dc.target.as_ref().unwrap().data[..4], &[0, 0, 0, 0]);
    }
}

