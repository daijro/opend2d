//! Direct2D's intermediate planning for one DrawImage: the render operations an effect graph becomes, the
//! intermediate each one writes, and where the atlas allocator puts each intermediate.
//!
//! The engine needs only the placements: a HARD blur's passes sample their intermediates through texcoords
//! that include where those sit in their atlas ([`BlurPlace`]). For the effects it models, the planner builds
//! the operations as Direct2D does:
//! - a pixel-shader draw is one operation;
//! - a linkable draw folds into a linkable consumer's operation (up to 8 functions);
//! - a cheap draw (or one whose border op is at most twice its area) folds into a blur's realized-input
//!   border operation;
//! - a Composite draws each input, in order, into one intermediate, or straight into its target when its mode
//!   combines with the target's blend ([`distribute`]);
//! - a blur is its chain of passes, with the last one drawing straight into the intermediate its consumer
//!   reads (or into the Composite it feeds, or inside the border of a blur that reads it), and a pre-downscale
//!   whose mirrored apron spans more than 25 copies of the shrunk image split into the shrink and the apron;
//! - a Flood feeding a draw is a constant, not an intermediate.
//!
//! Then it runs the allocator:
//! - an intermediate's depth is one more than its deepest consumer's;
//! - the operations are visited from the output with every intermediate's operations pushed once all its
//!   consumers are visited, pending intermediates first-in first-out, and with no memory budget, so the
//!   pending ones go first whenever an operation would open an intermediate not yet visited;
//! - each depth's 512×512 atlas is packed in reverse visit order, left to right on shelves that start a
//!   new row when the width does not fit.
//!
//! A graph with an effect the planner does not model, or whose intermediates do not fit (wider or taller than
//! the atlas, or overflowing it), gets no plan: every blur at the origin, as alone.

use std::collections::HashMap;
use std::rc::Rc;

use super::builtin::filters_hp::{hard_rects, BlurPlace};
use super::{ColorOp, Effect, Input, Kind, Rect};

const ATLAS: i32 = 512;
/// An open atlas set: each depth's shelf cursor after the graphs already packed into it, and the arena memory the
/// set's atlases hold ([`super::arena::AtlasMem`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct AtlasSet {
    shelves: HashMap<u32, (i32, i32, i32)>,
    mem: super::arena::AtlasMem,
    /// The deferred image context closed its set while the frame's atlases stayed open ([`Self::close_plan`]): the next
    /// effect DrawImage plans from empty atlases unless a brush has packed since the last one ([`Self::plan_base`]).
    closed: bool,
    /// No brush intermediate has packed since the last effect DrawImage left its graph here.
    untouched: bool,
    /// Where a DrawImage graph that renders no pass of its own left the first three atlases' shelves when that lies past
    /// the brushes' ([`Self::leave`]): the next graph packs after it, the brushes do not.
    ahead: [Option<(i32, i32, i32)>; 3],
    /// What the set's intermediates drew into its atlases, for a read past its own slot ([`Self::texel`]).
    written: Vec<Written>,
    /// The pooled texture each of the set's depths renders into ([`Self::assign`]).
    tex: HashMap<u32, usize>,
    /// Debug: reads past every slot that found nothing yet ([`future_debug`]).
    misses: Vec<(u32, i32, i32)>,
}

/// Debug aid: report a write that lands where an earlier read of the same set looked and found nothing, or over an earlier
/// write of the same texture. Direct2D renders a set whole before its root draws, so such a read sees the later write
/// there, which drawing in API order does not (`D2D_DBG_FUTURE`).
pub(crate) fn future_debug() -> bool {
    thread_local! { static ON: bool = std::env::var_os("D2D_DBG_FUTURE").is_some(); }
    ON.with(|v| *v)
}

/// Whether a read past every slot of the set falls back to what the texture's earlier holders drew ([`AtlasSet::texel`]).
/// The pool is the device's ([`pool_device`]): a texture an earlier scene's device drew is not this one's.
const POOL_READS: bool = true;

/// Direct2D's pool of atlas textures, each with what its holders drew into it: a texture freed goes to the head of the
/// free list and the next one taken comes from that head.
#[derive(Default)]
struct Pool {
    /// The device whose textures these are.
    device: u64,
    history: Vec<Vec<Written>>,
    free: Vec<usize>,
}

impl Pool {
    fn take(&mut self) -> usize {
        // A texture released after the pool changed device is not this pool's.
        let n = self.history.len();
        self.free.retain(|&t| t < n);
        self.free.pop().unwrap_or_else(|| {
            self.history.push(Vec::new());
            self.history.len() - 1
        })
    }
}

thread_local! {
    static POOL: core::cell::RefCell<Pool> = core::cell::RefCell::new(Pool::default());
}

/// Frame atlas textures held past their sets' retirement go back to the pool, in order ([`AtlasSet::retire_holding`]).
pub(crate) fn release(held: &[usize]) {
    POOL.with(|p| {
        let mut p = p.borrow_mut();
        let n = p.history.len();
        p.free.extend(held.iter().filter(|&&t| t < n));
    });
}

/// A context on `device` starts drawing: the pool is that device's, a new device's empty.
/// ponytail: one pool per thread; contexts of two devices interleaved on a thread each restart it.
pub(crate) fn pool_device(device: u64) {
    POOL.with(|p| {
        let mut p = p.borrow_mut();
        if p.device != device {
            *p = Pool { device, ..Pool::default() };
        }
    });
}

/// A slot's texels at atlas pixels relative to its corner, premultiplied BGRA 0..1, evaluated only when a read crosses
/// another slot's edge onto them.
pub(crate) type Texels = Rc<dyn Fn(i32, i32) -> [f32; 4]>;

/// An intermediate drawn into the set's atlas at `depth` over `rect` (atlas pixels).
#[derive(Clone)]
struct Written {
    depth: u32,
    rect: [i32; 4],
    texels: Texels,
}

impl core::fmt::Debug for Written {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Written({}, {:?})", self.depth, self.rect)
    }
}

impl AtlasSet {
    pub(crate) fn clear(&mut self) {
        *self = AtlasSet::default();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.shelves.is_empty()
    }

    /// Record what an intermediate at `depth` drew over its `size` slot at `at`.
    pub(crate) fn record(&mut self, depth: u32, at: [i32; 2], size: [i32; 2], texels: Texels) {
        let rect = [at[0], at[1], at[0] + size[0], at[1] + size[1]];
        if future_debug() {
            let inside = |x: i32, y: i32| x >= rect[0] && y >= rect[1] && x < rect[2] && y < rect[3];
            let hits = self.misses.iter().filter(|m| depth >= m.0 && (depth - m.0) % 2 == 0 && inside(m.1, m.2)).count();
            if hits > 0 { eprintln!("FUTURE-READ depth {depth} rect {rect:?}: {hits} earlier misses"); }
            for w in self.written.iter().filter(|w| w.depth % 2 == depth % 2 && w.rect[0] < rect[2] && rect[0] < w.rect[2] && w.rect[1] < rect[3] && rect[1] < w.rect[3]) {
                eprintln!("FUTURE-OVERLAP depth {depth} rect {rect:?} over depth {} rect {:?}", w.depth, w.rect);
            }
            eprintln!("RECORD depth {depth} rect {rect:?}");
        }
        self.written.push(Written { depth, rect, texels });
    }

    /// How many writes the set has recorded: the index the next [`Self::record`] takes.
    pub(crate) fn len(&self) -> usize {
        self.written.len()
    }

    /// The bounds of where `rect` at `depth` overlaps what the set drew into the same texture before, `None` if nowhere.
    pub(crate) fn overlap(&self, depth: u32, rect: [i32; 4]) -> Option<[i32; 4]> {
        self.written.iter().filter(|w| w.depth % 2 == depth % 2)
            .map(|w| [w.rect[0].max(rect[0]), w.rect[1].max(rect[1]), w.rect[2].min(rect[2]), w.rect[3].min(rect[3])])
            .filter(|r| r[0] < r[2] && r[1] < r[3])
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
    }

    /// `base`, the texel the write recorded at index `index` left at atlas pixel (`x`, `y`) of `depth`, with what the set
    /// drew over it there since, each source-over the last (Direct2D renders every intermediate of the set before the root
    /// draws that read it). `None` where nothing drew over it.
    pub(crate) fn over_after(&self, index: usize, depth: u32, x: i32, y: i32, base: [f32; 4]) -> Option<[f32; 4]> {
        let mut v = None;
        for w in self.written.iter().skip(index + 1).filter(|w| w.depth == depth && x >= w.rect[0] && y >= w.rect[1] && x < w.rect[2] && y < w.rect[3]) {
            let s = (w.texels)(x - w.rect[0], y - w.rect[1]);
            let d = v.unwrap_or(base);
            v = Some(core::array::from_fn(|k| s[k] + d[k] * (1.0 - s[3])));
        }
        v
    }

    /// Debug: a read at atlas pixel (`x`, `y`) through the atlas at `depth` past its own slot ([`future_debug`]).
    pub(crate) fn probe(&mut self, depth: u32, x: i32, y: i32) {
        let _ = self.texel(depth, x, y);
    }

    /// The texel a read through the atlas at `depth` finds at atlas pixel (`x`, `y`) past its own slot: what the set last
    /// drew there before the read. Direct2D renders a set's depths deepest first, each in draw order, and the depths two
    /// apart share a texture, so that is the latest intermediate at the shallowest of `depth` and the deeper depths of its
    /// parity covering the pixel. `None` where none has drawn.
    /// ponytail: intermediates of later draws the set renders before this read (its batch's flush order) are not recorded
    /// yet; neither are earlier sets' leftovers in a reused texture.
    pub(crate) fn texel(&mut self, depth: u32, x: i32, y: i32) -> Option<[f32; 4]> {
        self.texel_at(depth, x, y).map(|(t, x, y)| t(x, y))
    }

    /// [`Self::texel`]'s write and the pixel within it, for a caller to read once it no longer borrows the set (a write
    /// that samples another intermediate reads the set again).
    pub(crate) fn texel_at(&mut self, depth: u32, x: i32, y: i32) -> Option<(Texels, i32, i32)> {
        let own = self.written.iter().enumerate()
            .filter(|(_, w)| w.depth >= depth && (w.depth - depth) % 2 == 0 && x >= w.rect[0] && y >= w.rect[1] && x < w.rect[2] && y < w.rect[3])
            .min_by_key(|(i, w)| (w.depth, core::cmp::Reverse(*i)))
            .map(|(_, w)| (w.texels.clone(), x - w.rect[0], y - w.rect[1]));
        if own.is_none() && future_debug() && self.misses.len() < 65536 { self.misses.push((depth, x, y)); }
        if own.is_some() || !POOL_READS {
            return own;
        }
        // Past every slot the texture holds what its earlier holders drew last ([`Self::retire`]).
        self.assign();
        let t = *self.tex.get(&depth)?;
        POOL.with(|p| {
            let p = p.borrow();
            p.history.get(t)?.iter().rev().find(|w| x >= w.rect[0] && y >= w.rect[1] && x < w.rect[2] && y < w.rect[3]).map(|w| (w.texels.clone(), x - w.rect[0], y - w.rect[1]))
        })
    }

    /// The pooled texture each depth renders into, as Direct2D's render of the set takes them: deepest first, each depth's
    /// texture freed once the depth above has drawn from it, so the next but one takes it again (its memory manager's pool
    /// hands out the texture freed last).
    /// ponytail: taken when first needed, over the depths booked so far; a later, deeper booking does not re-take them.
    fn assign(&mut self) {
        if !self.tex.is_empty() {
            return;
        }
        let deepest = self.shelves.keys().copied().chain(self.written.iter().map(|w| w.depth)).max().unwrap_or(0);
        POOL.with(|p| {
            let mut p = p.borrow_mut();
            for d in (1..=deepest).rev() {
                let t = p.take();
                self.tex.insert(d, t);
                if let Some(&above) = self.tex.get(&(d + 1)) {
                    p.free.push(above);
                }
            }
        });
    }

    /// The set renders and closes: each texture keeps what its depth drew, and the frame atlas's goes back to the pool.
    pub(crate) fn retire(&mut self) {
        if let Some(t) = self.retire_holding() {
            release(&[t]);
        }
    }

    /// [`Self::retire`] keeping the frame atlas's texture out of the pool, for its owner to [`release`] once the target
    /// draws that read it have drawn (a list playing as an image: its ops' blits wait for the list).
    pub(crate) fn retire_holding(&mut self) -> Option<usize> {
        if self.written.is_empty() && self.shelves.is_empty() {
            return None;
        }
        if future_debug() { eprintln!("RETIRE set {:p} writes {} tex {:?}", self as *const _, self.written.len(), self.tex); }
        self.assign();
        self.misses.clear();
        let (written, tex) = (core::mem::take(&mut self.written), core::mem::take(&mut self.tex));
        POOL.with(|p| {
            let mut p = p.borrow_mut();
            let mut depths: Vec<u32> = tex.keys().copied().collect();
            depths.sort_unstable_by(|a, b| b.cmp(a));
            for d in depths {
                // A texture taken before the pool changed device has no history here.
                let Some(h) = p.history.get_mut(tex[&d]) else { continue };
                h.extend(written.iter().filter(|w| w.depth == d).cloned());
                // ponytail: a texture remembers its last 64 draws; prune covered ones if a scene needs more.
                if h.len() > 64 {
                    let n = h.len() - 64;
                    h.drain(..n);
                }
            }
        });
        tex.get(&1).copied()
    }

    /// The slot for a `w` x `h` intermediate on the shelf of the set's atlas at `depth`: a new row when the width does not
    /// fit what is left of the current one, `None` when the height does not fit what is left of the atlas or a side is
    /// past it.
    pub(crate) fn alloc(&mut self, depth: u32, w: i32, h: i32) -> Option<[i32; 2]> {
        if w <= 0 || h <= 0 || w > ATLAS || h > ATLAS {
            return None;
        }
        self.untouched = false;
        let (x, y, sh) = self.shelves.entry(depth).or_insert((0, 0, 0));
        if w >= ATLAS - *x {
            (*x, *y, *sh) = (0, *y + *sh, 0);
        }
        if h > ATLAS - *y {
            return None;
        }
        let at = [*x, *y];
        *x += w;
        *sh = (*sh).max(h);
        if future_debug() { eprintln!("ALLOC depth {depth} {w}x{h} at {at:?} set {:p}", self as *const _); }
        Some(at)
    }

    /// Whether anything has gone into the set's atlas at `depth`.
    pub(crate) fn open_at(&self, depth: u32) -> bool {
        self.shelves.get(&depth).is_some_and(|s| *s != (0, 0, 0))
    }

    pub(crate) fn cursor(&self, depth: u32) -> [i32; 2] {
        self.shelves.get(&depth).map_or([0, 0], |&(x, y, _)| [x, y])
    }

    /// The deferred image context closes its set (the target renders its queue, a draw begins, the target or recording
    /// changes): the graphs' atlases below the first three and their memory go; the frame atlas and the two below it keep
    /// what the brushes packed.
    pub(crate) fn close_plan(&mut self) {
        self.shelves.retain(|&d, _| d <= 3);
        self.written.retain(|w| w.depth <= 3);
        self.misses.retain(|m| m.0 <= 3);
        self.mem = Default::default();
        self.closed = true;
        self.ahead = [None; 3];
    }

    /// The set an effect DrawImage plans its graph into: empty after the context closed it with no brush packed since the
    /// last DrawImage; otherwise this one, each of the first three atlases at the later of the brushes' shelf and where a
    /// graph that renders no pass of its own left it.
    pub(crate) fn plan_base(&self) -> AtlasSet {
        if self.closed && self.untouched {
            return AtlasSet::default();
        }
        let mut b = AtlasSet { shelves: self.shelves.clone(), mem: self.mem.clone(), ..Default::default() };
        for (k, a) in self.ahead.iter().enumerate() {
            if let Some(a) = *a {
                b.reach_shelf(k as u32 + 1, a);
            }
        }
        b
    }

    /// An effect DrawImage's graph leaves `set` here. A graph that renders no pass of its own (`own_passes` false) leaves
    /// the first three atlases as the draw's brushes left them, its own shelves there kept for the next graph only.
    pub(crate) fn leave(&mut self, set: AtlasSet, own_passes: bool) {
        let (written, tex, misses) = (core::mem::take(&mut self.written), core::mem::take(&mut self.tex), core::mem::take(&mut self.misses));
        if own_passes {
            *self = AtlasSet { shelves: set.shelves, mem: set.mem, untouched: true, written, tex, misses, ..Default::default() };
            return;
        }
        let mut ahead = [None; 3];
        for d in 1..=3u32 {
            let (p, b) = (set.shelves.get(&d).copied(), self.shelves.get(&d).copied().unwrap_or((0, 0, 0)));
            ahead[d as usize - 1] = p.filter(|p| (p.1, p.0) > (b.1, b.0));
        }
        let mut shelves = set.shelves;
        for d in 1..=3 {
            match self.shelves.get(&d) {
                Some(&s) => shelves.insert(d, s),
                None => shelves.remove(&d),
            };
        }
        *self = AtlasSet { shelves, mem: set.mem, closed: false, untouched: self.untouched, ahead, written, tex, misses };
    }

    /// Whether the deferred image context's own view of the set is empty: closed, or holding nothing a graph left.
    pub(crate) fn plan_empty(&self) -> bool {
        self.closed || (self.shelves.is_empty() && self.ahead.iter().all(Option::is_none))
    }

    /// The shelf cursor `(x, y, row height)` the set has reached on its atlas at `depth`.
    pub(crate) fn shelf(&self, depth: u32) -> Option<(i32, i32, i32)> {
        self.shelves.get(&depth).copied()
    }

    /// Moves the set's shelf at `depth` on to `s` when that lies past it: intermediates packed outside the plan.
    pub(crate) fn reach_shelf(&mut self, depth: u32, s: (i32, i32, i32)) {
        let e = self.shelves.entry(depth).or_insert((0, 0, 0));
        if (s.1, s.0) > (e.1, e.0) {
            *e = s;
        }
    }
    /// Direct2D's batch allocator: a graph's intermediates, each `(depth, need rect)` in the order its
    /// traversal adds them, take slots on the shelf of the atlas for their depth (one atlas per depth: the draw itself is
    /// depth 0, never atlased; each hop from it one deeper). A slot covers the need rect, its top-left the atlas pixel
    /// returned. Wider than what is left of the row, an intermediate starts a new one; taller than what is left of the
    /// atlas, it does not fit, and the whole graph is taken back ([`Added::Full`]: the set renders and a new one opens).
    /// One past an atlas a side renders on its own ([`Added::Alone`]).
    // ponytail: pinned by the batch tests ahead of routing the producers through it (the allocator switch).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn try_add_graph(&mut self, items: &[(u32, Rect)]) -> Added {
        if items.iter().any(|&(d, r)| d > 0 && (r.width() > ATLAS as u32 || r.height() > ATLAS as u32)) {
            return Added::Alone;
        }
        let saved = self.shelves.clone();
        let mut slots = Vec::with_capacity(items.len());
        for &(depth, r) in items {
            if depth == 0 {
                slots.push(None);
                continue;
            }
            let (w, h) = (r.width() as i32, r.height() as i32);
            let (x, y, sh) = self.shelves.entry(depth).or_insert((0, 0, 0));
            if w >= ATLAS - *x {
                (*x, *y, *sh) = (0, *y + *sh, 0);
            }
            if h > ATLAS - *y {
                self.shelves = saved;
                return Added::Full;
            }
            slots.push(Some([*x, *y]));
            *x += w;
            *sh = (*sh).max(h);
        }
        Added::Slots(slots)
    }
}

/// What [`AtlasSet::try_add_graph`] did with a graph.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, PartialEq)]
pub(super) enum Added {
    /// Each intermediate's slot (`None` for the draw itself).
    Slots(Vec<Option<[i32; 2]>>),
    /// The set had no room: nothing was taken.
    Full,
    /// An intermediate past an atlas a side: the graph renders on its own.
    Alone,
}
thread_local! {
    /// The atlas set of the DrawImage being drawn, and the cursors it leaves (committed when it ends).
    static ATLAS_SET: std::cell::RefCell<(AtlasSet, Option<AtlasSet>)> = std::cell::RefCell::new((AtlasSet::default(), None));
    /// The atlas depth an image brush's own intermediate takes: 1, the frame atlas's, or 2 under a HIGH_QUALITY_CUBIC
    /// placement there.
    pub(crate) static BRUSH_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(1) };
    /// The size of the render target a DrawImage's graph output is drawn onto, when it is the target itself
    /// ([`super::shader::fit_input_planes`]'s clip).
    pub(crate) static OUT_RT: std::cell::Cell<Option<[f32; 2]>> = const { std::cell::Cell::new(None) };
    /// The custom effect whose pass draws onto that target, by address (0 for none).
    static OUT_RT_FX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How deep the DrawImage of an effect being drawn is nested.
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Direct2D's deferred image context packs every DrawImage of an effect into the atlas set it holds open, after the
/// graphs already in it (DDI: two DrawImages of a HARD blur render in five draws, each pass's quads for both images
/// side by side in one atlas). The set stays open across other draws, clips, layers and transforms, which only queue;
/// it closes when the target processes its queue (the context resets its set there) or when a graph does not fit
/// (a new set opens). Call `batch_enter` with the context's set at the start of a DrawImage of an effect;
/// `batch_exit` at its end returns the set to keep, once the outermost one ends.
pub(crate) fn batch_enter(set: AtlasSet) {
    DEPTH.with(|d| {
        if d.get() == 0 {
            ATLAS_SET.with(|a| *a.borrow_mut() = (set, None));
        }
        d.set(d.get() + 1);
    });
}

/// Packs a `w` x `h` intermediate the plan does not hold (a HIGH_QUALITY_CUBIC image brush's placement) into the open
/// set's atlas at `depth`, after the draw's own.
pub(crate) fn book(depth: u32, w: i32, h: i32) {
    book_at(depth, w, h);
}

/// [`book`], returning where the slot landed.
pub(crate) fn book_at(depth: u32, w: i32, h: i32) -> Option<[i32; 2]> {
    if w <= 0 || h <= 0 || w > ATLAS || h > ATLAS { return None; }
    ATLAS_SET.with(|a| {
        let mut a = a.borrow_mut();
        let base = a.0.clone();
        let set = a.1.get_or_insert(base);
        let (x, y, sh) = set.shelves.entry(depth).or_insert((0, 0, 0));
        if w >= ATLAS - *x {
            (*x, *y, *sh) = (0, *y + *sh, 0);
        }
        if h > ATLAS - *y { return None; }
        let at = [*x, *y];
        *x += w;
        *sh = (*sh).max(h);
        Some(at)
    })
}

/// Whether this is the outermost DrawImage of an effect.
pub(crate) fn batch_outermost() -> bool {
    DEPTH.with(|d| d.get() == 1)
}

/// Whether a DrawImage of an effect is being drawn (this one is nested in it).
pub(crate) fn batch_nested() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

/// The target processed its queue: the open set closes.
pub(crate) fn batch_close() {
    ATLAS_SET.with(|a| *a.borrow_mut() = Default::default());
}

pub(crate) fn batch_exit() -> Option<AtlasSet> {
    DEPTH.with(|d| {
        d.set(d.get().saturating_sub(1));
        (d.get() == 0).then(|| {
            ATLAS_SET.with(|a| {
                let (base, pending) = std::mem::take(&mut *a.borrow_mut());
                pending.unwrap_or(base)
            })
        })
    })
}
/// A request for all of an input.
const WHOLE: Rect = Rect { l: i32::MIN, t: i32::MIN, r: i32::MAX, b: i32::MAX };
/// The most shader functions Direct2D links into one operation.
const MAX_LINKED: u32 = 8;

#[derive(Clone, Copy)]
enum Node {
    Leaf,
    Flood,
    /// Forwards every request, clipped to its bounds, to its one input (a single-input Composite, a zero-σ blur, a
    /// Crop).
    Pass,
    /// A pixel-shader draw. `cheap`: its instruction-count hint is at most a quarter, so it always folds into a
    /// border; `None` when unknown.
    Draw { linkable: bool, cheap: Option<bool> },
    /// A Border: drawn by its own quads into an intermediate of its own over what is asked of it, from its whole
    /// input; a blur's border copies it rather than taking it in.
    Border { modes: [u32; 2] },
    Blend { mode: u32 },
    /// A ConvolveMatrix. A 3×3 kernel has its own shader (and vertex shader) that links with nothing; a larger one
    /// folds into a blur's border as a draw does. Either reads a drawn input from a padded copy: an intermediate over
    /// what it reads, `grow` beyond the rect it draws, cleared and then drawn into.
    Convolve { folds: bool, grow: [i32; 4] },
    /// A HARD GaussianBlur, whose passes are sized from what its consumers read.
    Blur { sigma: f32, mode: u32, texture: bool },
    /// A SOFT GaussianBlur that pre-downscales or halves: its passes laid out by what its consumers read
    /// ([`filters::soft_rects`]).
    SoftBlur { sigma: f32, mode: u32 },
}

struct NodeInfo {
    kind: Node,
    inputs: Vec<usize>,
    bounds: Rect,
    effect: Option<Effect>,
}

struct Tex {
    rect: Rect,
    ops: Vec<usize>,
    /// The node whose intermediate it is, and what it holds (`None`: a bitmap, or the draw's own target).
    by: Option<(usize, Role)>,
}

/// What an intermediate holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The effect's output.
    Output,
    /// A ConvolveMatrix's input drawn into its padded copy.
    PaddedCopy,
    /// A HARD GaussianBlur's realized input, drawn by its border.
    Border,
    /// A GaussianBlur pass: the shrunk image, the pre-downscale, the X pass or the Y pass.
    Shrink,
    Pre,
    X,
    Y,
}

/// One intermediate Direct2D renders for a DrawImage ([`stages`]).
#[allow(dead_code)] // rect, atlas and consumers describe the plan; the store reads producer, role and precision
pub(crate) struct Stage {
    /// Its rect in the effect's space (device pixels, the draw's origin at its `at`).
    pub rect: [i32; 4],
    /// Its top-left atlas pixel; `None` when the draw has no atlas set.
    pub atlas: Option<[i32; 2]>,
    /// The effect whose intermediate it is, and what it holds.
    pub producer: Effect,
    pub role: Role,
    /// The effects whose draws read it (each operation's own effect: a shader linked into it is not listed).
    pub consumers: Vec<Effect>,
    /// The precision it is stored at (D2D1_BUFFER_PRECISION): the producer's output precision, a padded copy its
    /// input's.
    pub precision: u32,
}

struct Op {
    out: usize,
    rect: Rect,
    slots: Vec<usize>,
    linkable: bool,
    /// A blur's realized-input border operation with no shader folded in yet.
    border_open: bool,
    links: u32,
}

enum Slot {
    Pending,
    Tex(usize),
    Gone,
    Spliced(Vec<usize>),
}

enum Want {
    Sample { op: usize, slot: usize, need: Rect, border: bool },
    /// Draw into `op`'s intermediate with the composite mode `blend` ([`COPY`] for the first draw into a fresh one).
    Target { op: usize, need: Rect, blend: u32 },
}

const SOURCE_OVER: u32 = 0;
const DEST_OVER: u32 = 1;
const PLUS: u32 = 9;
const COPY: u32 = 10;

/// How a Composite of `mode` drawn with `blend` draws: `Some((later, reversed))` when it draws each input
/// straight into the target (the first input in draw order with `blend`, the others with `later`, the inputs
/// last-first when `reversed`), `None` when the two blends do not combine and it needs its own intermediate.
/// They combine when the target is fresh (a copy), when both are the same SOURCE_OVER, DEST_OVER or PLUS, and,
/// with the inputs' order swapped, for SOURCE_OVER over DEST_OVER and the reverse. The first input is the
/// Composite's destination: a copy lays it down and composites the source onto it with the Composite's own mode;
/// a DEST_OVER draw tucks each input under the target, so it takes the inputs topmost first (a SOURCE_OVER
/// Composite's source, a DEST_OVER one's destination). (VM, a DEST_OVER Composite under SOURCE_COPY and both
/// Composites under DEST_OVER: the swapped orders drew one input on the wrong side of the other, r27 32893.)
pub(super) fn distribute(blend: u32, mode: u32) -> Option<(u32, bool)> {
    if matches!(blend, COPY | 11) {
        return Some((mode, false));
    }
    match (blend, mode) {
        (SOURCE_OVER, SOURCE_OVER) | (DEST_OVER, DEST_OVER) | (PLUS, PLUS) => Some((mode, false)),
        (SOURCE_OVER, DEST_OVER) | (DEST_OVER, SOURCE_OVER) => Some((blend, true)),
        _ => None,
    }
}

/// The intermediates of one blur, to read its placement back.
#[derive(Default)]
struct BlurTex {
    /// Its input's blur runs its last pass in this blur's border.
    fold: bool,
    input: Option<usize>,
    shrink: Option<usize>,
    pre: Option<usize>,
    x: Option<usize>,
    y: Option<usize>,
    out: Option<usize>,
    /// What its consumers read of its output.
    need: [i32; 4],
    /// The operation drawing its realized input (its border).
    border: Option<usize>,
}

#[derive(Default)]
struct Planner {
    nodes: Vec<NodeInfo>,
    by_ptr: HashMap<usize, usize>,
    texs: Vec<Tex>,
    ops: Vec<Op>,
    slots: Vec<Slot>,
    wants: Vec<Vec<Want>>,
    leaf_tex: HashMap<usize, usize>,
    blurs: HashMap<usize, BlurTex>,
    /// Each blur's border operation, by the blur it realizes the input of.
    border_of: HashMap<usize, usize>,
    /// How many inputs of other nodes each node is.
    users: Vec<u32>,
    /// Slots a custom shader asks its own request of, unclipped by the input's bounds ([`Planner::request_inputs`]).
    exact: std::collections::HashSet<usize>,
    /// A custom shader's input realized more than 128 px past its bounds: the DrawImage renders alone, the batch flushed
    /// before it and its atlas set closed after it.
    alone: bool,
}

/// A rect's area, exact for any rect: a request for a whole input (an unbounded one included) spans up to 2³² − 1
/// pixels a side.
fn area(r: Rect) -> i128 {
    (r.r as i128 - r.l as i128).max(0) * (r.b as i128 - r.t as i128).max(0)
}

fn within(inner: Rect, outer: Rect) -> bool {
    area(inner) == 0 || (inner.l >= outer.l && inner.t >= outer.t && inner.r <= outer.r && inner.b <= outer.b)
}

/// What a Border reads of its input `[a, b)` along one axis for the output span `[lo, hi)`, by edge mode: clamp (0)
/// the clamped span, wrap (1) the whole input, mirror (2) the span and its reflections.
pub(crate) fn edge_read(lo: i32, hi: i32, a: i32, b: i32, mode: u32) -> (i32, i32) {
    if lo >= a && hi <= b || b <= a || hi <= lo {
        return (lo.max(a), hi.min(b));
    }
    match mode {
        0 => (lo.clamp(a, b - 1), (hi - 1).clamp(a, b - 1) + 1),
        2 if a.saturating_sub(lo) < b - a && hi.saturating_sub(b) < b - a => {
            let (mut l, mut r) = (lo.max(a), hi.min(b));
            if lo < a {
                r = r.max(a + (a - lo));
            }
            if hi > b {
                l = l.min(b - (hi - b));
            }
            (l.max(a), r.min(b))
        }
        _ => (a, b),
    }
}

impl Planner {
    /// The node for an input, or `None` when the graph holds something the planner does not model.
    fn input(&mut self, i: &Input) -> Option<usize> {
        match i {
            Input::Bitmap(b) => {
                let key = Rc::as_ptr(b) as usize;
                if let Some(&n) = self.by_ptr.get(&key) {
                    return Some(n);
                }
                let bounds = Rect { l: 0, t: 0, r: b.width as i32, b: b.height as i32 };
                Some(self.push(key, NodeInfo { kind: Node::Leaf, inputs: Vec::new(), bounds, effect: None }))
            }
            // A command list reaches the graph as its rendering for this draw: a texture, as a bitmap is.
            Input::List(l) => {
                let key = Rc::as_ptr(l) as usize;
                if let Some(&n) = self.by_ptr.get(&key) {
                    return Some(n);
                }
                let bounds = super::input_bounds(i);
                Some(self.push(key, NodeInfo { kind: Node::Leaf, inputs: Vec::new(), bounds, effect: None }))
            }
            Input::Effect(e) => self.effect(e),
        }
    }

    fn push(&mut self, key: usize, info: NodeInfo) -> usize {
        self.nodes.push(info);
        self.wants.push(Vec::new());
        self.by_ptr.insert(key, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    fn effect(&mut self, e: &Effect) -> Option<usize> {
        let key = Rc::as_ptr(&e.0) as usize;
        if let Some(&n) = self.by_ptr.get(&key) {
            return Some(n);
        }
        let (kind, inputs) = {
            let d = e.0.borrow();
            (d.kind, d.inputs.clone())
        };
        let ins = inputs.iter().map(|i| self.input(i)).collect::<Option<Vec<_>>>()?;
        let node = match kind {
            // An identity ColorMatrix draws nothing, as Opacity at 1 (VM DDI: a box shader over an identity ColorMatrix
            // of a bitmap samples the bitmap itself; over a 0.9 diagonal it samples the ColorMatrix's own pass).
            Kind::ColorMatrix if ins.len() == 1 && e.is_identity_op() => Node::Pass,
            Kind::ColorMatrix
            | Kind::Color(ColorOp::Premultiply | ColorOp::UnPremultiply | ColorOp::Grayscale | ColorOp::HueRotation | ColorOp::RgbToHue) => {
                Node::Draw { linkable: true, cheap: Some(true) }
            }
            // A LinearTransfer is one pixel shader; a TableTransfer reads its tables as textures and a Vignette draws its mesh,
            // each in a pass of its own (VM DDI of r46 46829's TableTransfer, Vignette, Border and LinearTransfer under an HQ
            // DrawImage: three 8-bit passes, the Border folded into the LinearTransfer's sampler, then the cubic).
            Kind::Color(ColorOp::LinearTransfer) if ins.len() == 1 => Node::Draw { linkable: true, cheap: None },
            Kind::Color(ColorOp::TableTransfer | ColorOp::Vignette) if ins.len() == 1 => Node::Draw { linkable: false, cheap: None },
            Kind::Custom => {
                let n = e.0.borrow().custom.as_ref().and_then(|c| c.single_shader())?;
                if n as usize != ins.len() {
                    return None;
                }
                Node::Draw { linkable: false, cheap: None }
            }
            // Two-input linkable draws; a blur feeding one keeps its last pass apart (each input's own intermediate).
            Kind::Arithmetic | Kind::CrossFade if ins.len() == 2 => Node::Draw { linkable: true, cheap: None },
            Kind::Flood if ins.is_empty() => Node::Flood,
            Kind::Composite if ins.len() == 1 => Node::Pass,
            Kind::Composite if ins.len() > 1 => Node::Blend { mode: e.get_u32(0, 0) },
            Kind::GaussianBlur if ins.len() == 1 && e.get_u32(2, 0) == 1 => {
                if e.sigma() > 0.0 {
                    Node::Blur { sigma: e.sigma(), mode: e.get_u32(1, 1), texture: matches!(self.nodes[ins[0]].kind, Node::Leaf) }
                } else {
                    Node::Pass
                }
            }
            Kind::GaussianBlur if ins.len() == 1 && e.get_u32(2, 0) == 0 && e.sigma() > 0.0 => Node::SoftBlur { sigma: e.sigma(), mode: e.get_u32(1, 1) },
            // A Shadow is a SOFT blur whose colour rides in a pass (VM DDI of r30 42066's σ 0.5 Shadow drawn NEAREST at a
            // fractional offset: its X pass in the pass atlas, its Y pass the image brush's intermediate in the frame atlas).
            Kind::Shadow if ins.len() == 1 && e.sigma() > 0.0 => Node::SoftBlur { sigma: e.sigma(), mode: e.get_u32(2, 1) },
            Kind::Crop if ins.len() == 1 => Node::Pass,
            // Opacity draws as a ColorMatrix; at 1 it is dropped. A Scale by 1 around any centre leaves its input as it
            // is (VM: a custom shader under Scale(1, 1) over a Border takes its slot as under the Border).
            Kind::Opacity if ins.len() == 1 && e.is_identity_op() => Node::Pass,
            Kind::Opacity if ins.len() == 1 => Node::Draw { linkable: true, cheap: Some(true) },
            Kind::Scale if ins.len() == 1 && e.get_v2(0, [1.0, 1.0]) == [1.0, 1.0] => Node::Pass,
            Kind::Border if ins.len() == 1 => Node::Border { modes: [e.get_u32(0, 0), e.get_u32(1, 0)] },
            // ponytail: a ConvolveMatrix seeded with a Flood (unbounded) is not planned; its passes and Flood are unmodelled.
            Kind::ConvolveMatrix if ins.len() == 1 && e.convolve_flood().is_none() => {
                let (b, ib) = (e.bounds(), self.nodes[ins[0]].bounds);
                let folds = e.get_u32(2, 3) > 3 || e.get_u32(3, 3) > 3;
                Node::Convolve { folds, grow: [ib.l - b.l, ib.t - b.t, b.r - ib.r, b.b - ib.b] }
            }
            _ => return None,
        };
        let bounds = e.bounds();
        Some(self.push(key, NodeInfo { kind: node, inputs: ins, bounds, effect: Some(e.clone()) }))
    }

    fn tex(&mut self, rect: Rect, by: Option<(usize, Role)>) -> usize {
        self.texs.push(Tex { rect, ops: Vec::new(), by });
        self.texs.len() - 1
    }

    fn op(&mut self, out: usize, rect: Rect) -> usize {
        self.ops.push(Op { out, rect, slots: Vec::new(), linkable: false, border_open: false, links: 1 });
        self.texs[out].ops.push(self.ops.len() - 1);
        self.ops.len() - 1
    }

    fn slot(&mut self, op: usize) -> usize {
        self.slots.push(Slot::Pending);
        let s = self.slots.len() - 1;
        self.ops[op].slots.push(s);
        s
    }

    /// Request each of `n`'s inputs from `op` (its draw now runs there), into fresh slots. A shader the planner does
    /// not know the sampling of (not linkable) asks for its inputs whole.
    fn request_inputs(&mut self, n: usize, op: usize, need: Rect) -> Vec<usize> {
        let ins = self.nodes[n].inputs.clone();
        if let Node::Convolve { grow: [l, t, r, b], .. } = self.nodes[n].kind {
            let shown = need.intersect(self.nodes[n].bounds);
            let read = Rect { l: shown.l - l, t: shown.t - t, r: shown.r + r, b: shown.b + b };
            self.slots.push(Slot::Pending);
            let s = self.slots.len() - 1;
            if matches!(self.nodes[ins[0]].kind, Node::Leaf) {
                self.wants[ins[0]].push(Want::Sample { op, slot: s, need: read, border: false });
            } else {
                // The padded copy: cleared over the whole read rect, the input drawn into it.
                let t = self.tex(read, Some((n, Role::PaddedCopy)));
                let copy = self.op(t, read);
                self.slots[s] = Slot::Tex(t);
                self.wants[ins[0]].push(Want::Target { op: copy, need: read, blend: COPY });
            }
            return vec![s];
        }
        // A custom shader asks each complex input for its own request, its need grown by its reach, unclipped by the
        // input's bounds (custom.rs's sampled rect; VM: a request [-40,-40,16,16] of a 256² input takes a 56-wide slot).
        let custom = self.nodes[n].effect.as_ref().filter(|e| e.0.borrow().kind == Kind::Custom).and_then(|e| e.custom_input_requests(need));
        if let Some(reqs) = custom.filter(|r| r.len() == ins.len()) {
            return ins
                .iter()
                .zip(reqs)
                .map(|(&i, q)| {
                    self.slots.push(Slot::Pending);
                    let s = self.slots.len() - 1;
                    let need = q.map_or(WHOLE, |q| {
                        self.exact.insert(s);
                        q
                    });
                    self.wants[i].push(Want::Sample { op, slot: s, need, border: false });
                    s
                })
                .collect();
        }
        let need = if matches!(self.nodes[n].kind, Node::Draw { linkable: false, .. }) { WHOLE } else { need };
        let border = matches!(self.nodes[n].kind, Node::Border { .. });
        ins.iter()
            .map(|&i| {
                self.slots.push(Slot::Pending);
                let s = self.slots.len() - 1;
                // A Border reads its whole input, which is the input's bounds.
                let need = if border { self.nodes[i].bounds } else { need };
                self.wants[i].push(Want::Sample { op, slot: s, need, border: false });
                s
            })
            .collect()
    }

    /// Turn operation `op` into `n` consecutive operations writing the same intermediate (`op` first), in place.
    fn split_op(&mut self, op: usize, n: usize) -> Vec<usize> {
        let t = self.ops[op].out;
        let at = self.texs[t].ops.iter().position(|&k| k == op).unwrap();
        let mut list = vec![op];
        for k in 1..n {
            let rect = self.ops[op].rect;
            self.ops.push(Op { out: t, rect, slots: Vec::new(), linkable: false, border_open: false, links: 1 });
            let new = self.ops.len() - 1;
            self.texs[t].ops.insert(at + k, new);
            list.push(new);
        }
        list
    }

    /// A Composite's inputs drawn into the operations `list` (draw order): the first with `first`, the others
    /// with `later`, last input first when `reversed`.
    fn draw_inputs(&mut self, ins: &[usize], list: &[usize], need: Rect, first: u32, later: u32, reversed: bool) {
        for (k, &op) in list.iter().enumerate() {
            let i = if reversed { ins[ins.len() - 1 - k] } else { ins[k] };
            self.wants[i].push(Want::Target { op, need, blend: if k == 0 { first } else { later } });
        }
    }

    /// A Composite of `mode` drawn into its own intermediate `t`, which starts fresh.
    fn own_draws(&mut self, ins: &[usize], t: usize, mode: u32) {
        let rect = self.texs[t].rect;
        let list: Vec<usize> = (0..ins.len()).map(|_| self.op(t, rect)).collect();
        let (later, reversed) = distribute(COPY, mode).expect("a fresh target takes every mode");
        self.draw_inputs(ins, &list, rect, COPY, later, reversed);
    }

    /// `n`'s draw becomes operation `op`.
    fn fill(&mut self, n: usize, op: usize, need: Rect, linkable: bool) {
        let s = self.request_inputs(n, op, need);
        let o = &mut self.ops[op];
        o.linkable = linkable;
        o.border_open = false;
        o.slots.extend(s);
    }

    /// `n`'s draw folds into the operation behind `slot`: that slot becomes `n`'s inputs.
    fn fold(&mut self, n: usize, op: usize, slot: usize, need: Rect) {
        let s = self.request_inputs(n, op, need);
        self.slots[slot] = Slot::Spliced(s);
    }

    fn resolve(&mut self, n: usize) -> Option<()> {
        let wants = std::mem::take(&mut self.wants[n]);
        let bounds = self.nodes[n].bounds;
        // A linkable one-input draw, or a Border, over a HARD blur nothing else reads is linked into the blur's last
        // pass: that pass draws wherever the draw would (a Border's quads by border addressing, asking the blur for what
        // its edge modes read).
        if let [i] = self.nodes[n].inputs[..] {
            let over_blur = matches!(self.nodes[i].kind, Node::Blur { .. }) && self.users[i] == 1;
            let modes = match self.nodes[n].kind {
                Node::Draw { linkable: true, .. } => Some(None),
                Node::Border { modes } => Some(Some(modes)),
                _ => None,
            };
            if let (true, Some(modes)) = (over_blur, modes) {
                let ib = self.nodes[i].bounds;
                let map = |r: Rect| -> Rect {
                    let r = r.intersect(bounds);
                    let Some([mx, my]) = modes else { return r };
                    let (l, rr) = edge_read(r.l, r.r, ib.l, ib.r, mx);
                    let (t, b) = edge_read(r.t, r.b, ib.t, ib.b, my);
                    Rect { l, t, r: rr, b }
                };
                self.wants[i].extend(wants.into_iter().map(|w| match w {
                    Want::Sample { op, slot, need, border } => Want::Sample { op, slot, need: map(need), border },
                    Want::Target { op, need, blend } => Want::Target { op, need: map(need), blend },
                }));
                return Some(());
            }
        }
        // A linkable one-input draw over a Border of a bitmap nothing else reads is linked into the Border's draw (VM DDI of
        // r30 42832: an Opacity over a WRAP Border of a bitmap is one pass, the opacity in its pixel shader's constants). A
        // Border over a draw stores its pass first (r29b 41046, below).
        if let ([i], Node::Draw { linkable: true, .. }) = (&self.nodes[n].inputs[..], self.nodes[n].kind) {
            let i = *i;
            let over_leaf = self.nodes[i].inputs.first().is_some_and(|&j| matches!(self.nodes[j].kind, Node::Leaf));
            if matches!(self.nodes[i].kind, Node::Border { .. }) && self.users[i] == 1 && over_leaf {
                let clip = |r: Rect| r.intersect(bounds);
                let exact = &self.exact;
                self.wants[i].extend(wants.into_iter().map(|w| match w {
                    Want::Sample { op, slot, need, border } => Want::Sample { op, slot, need: if exact.contains(&slot) { need } else { clip(need) }, border },
                    Want::Target { op, need, blend } => Want::Target { op, need: clip(need), blend },
                }));
                return Some(());
            }
        }
        match self.nodes[n].kind {
            Node::Pass => {
                let i = self.nodes[n].inputs[0];
                let clip = |r: Rect| r.intersect(bounds);
                let exact = &self.exact;
                self.wants[i].extend(wants.into_iter().map(|w| match w {
                    Want::Sample { op, slot, need, border } => Want::Sample { op, slot, need: if exact.contains(&slot) { need } else { clip(need) }, border },
                    Want::Target { op, need, blend } => Want::Target { op, need: clip(need), blend },
                }));
            }
            Node::Leaf => {
                let t = *self.leaf_tex.entry(n).or_insert_with(|| {
                    self.texs.push(Tex { rect: bounds, ops: Vec::new(), by: None });
                    self.texs.len() - 1
                });
                for w in wants {
                    match w {
                        Want::Sample { slot, .. } => self.slots[slot] = Slot::Tex(t),
                        Want::Target { op, .. } => {
                            let s = self.slot(op);
                            self.slots[s] = Slot::Tex(t);
                        }
                    }
                }
            }
            Node::Flood => {
                for w in wants {
                    if let Want::Sample { slot, .. } = w {
                        self.slots[slot] = Slot::Gone;
                    }
                }
            }
            Node::Draw { .. } | Node::Border { .. } | Node::Convolve { .. } => {
                let is_border = matches!(self.nodes[n].kind, Node::Border { .. });
                // A Border asked only for what lies inside its input draws nothing of its own: the input is read there.
                let wants: Vec<Want> = if is_border {
                    let (i, ib) = (self.nodes[n].inputs[0], self.nodes[self.nodes[n].inputs[0]].bounds);
                    let (inside, rest): (Vec<Want>, Vec<Want>) = wants.into_iter().partition(|w| match w {
                        Want::Sample { need, .. } | Want::Target { need, .. } => within(*need, ib),
                    });
                    self.wants[i].extend(inside);
                    rest
                } else {
                    wants
                };
                let (linkable, cheap, folds) = match self.nodes[n].kind {
                    Node::Draw { linkable, cheap } => (linkable, cheap, true),
                    Node::Convolve { folds, .. } => (false, None, folds),
                    _ => (false, Some(false), false),
                };
                let mut own: Vec<(usize, Rect)> = Vec::new();
                for w in wants {
                    match w {
                        Want::Target { op, need, .. } => self.fill(n, op, need, linkable),
                        Want::Sample { op, slot, need, border } => {
                            let (o_border, o_linkable, o_links, o_rect) = {
                                let o = &self.ops[op];
                                (o.border_open, o.linkable, o.links, o.rect)
                            };
                            let fits = within(need, bounds);
                            if border && o_border && fits && folds {
                                // A border op takes a draw whose cost is low, or whose area it at most doubles.
                                let ratio_ok = area(need) > 0 && area(o_rect) <= 2 * area(need);
                                if cheap != Some(true) && !ratio_ok && cheap.is_none() {
                                    return None;
                                }
                                if cheap == Some(true) || ratio_ok {
                                    self.ops[op].border_open = false;
                                    self.ops[op].linkable = linkable;
                                    self.fold(n, op, slot, need.intersect(bounds));
                                    continue;
                                }
                            }
                            if linkable && o_linkable && fits && o_links < MAX_LINKED {
                                self.ops[op].links += 1;
                                self.fold(n, op, slot, need.intersect(bounds));
                                continue;
                            }
                            own.push((slot, need));
                        }
                    }
                }
                if !own.is_empty() {
                    let union = own.iter().map(|&(_, r)| r).reduce(|a, b| a.union(b)).unwrap();
                    let exact = own.iter().any(|(s, _)| self.exact.contains(s));
                    let rect = if exact { union } else { union.intersect(bounds) };
                    let t = self.tex(rect, Some((n, Role::Output)));
                    // Realized more than 128 px past the input's bounds, the DrawImage renders on its own (VM DDI: a 72²
                    // input realized 216² renders before the next DrawImage, whose input reuses the atlas origin; an
                    // 88² one shares the batch and the next input lands at x 216).
                    let past = [bounds.l.saturating_sub(rect.l), bounds.t.saturating_sub(rect.t), rect.r.saturating_sub(bounds.r), rect.b.saturating_sub(bounds.b)];
                    if exact && past.iter().any(|&d| d > 128) {
                        self.alone = true;
                    }
                    let op = self.op(t, rect);
                    for (slot, _) in own {
                        self.slots[slot] = Slot::Tex(t);
                    }
                    self.fill(n, op, rect, linkable);
                    // A Border's mirror quads take a linkable input linked in.
                    if is_border {
                        self.ops[op].linkable = true;
                    }
                }
            }
            Node::Blend { mode } => {
                // Every consumer that samples the Composite shares one intermediate, which its inputs draw into
                // from fresh. Drawn into another target, it draws its inputs straight there when the two blends
                // combine ([`distribute`]); otherwise it renders on its own and is copied there.
                let ins = self.nodes[n].inputs.clone();
                let mut sampled: Option<(Rect, Vec<usize>)> = None;
                let mut own: Vec<(Rect, usize)> = Vec::new();
                for w in wants {
                    match w {
                        Want::Sample { slot, need, .. } => {
                            let g = sampled.get_or_insert((need, Vec::new()));
                            g.0 = g.0.union(need);
                            g.1.push(slot);
                        }
                        Want::Target { op, need, blend } => match distribute(blend, mode) {
                            Some((later, reversed)) => {
                                let list = self.split_op(op, ins.len());
                                self.draw_inputs(&ins, &list, need, blend, later, reversed);
                            }
                            None => own.push((need, op)),
                        },
                    }
                }
                if let Some((need, slots)) = sampled {
                    let t = self.tex(need.intersect(bounds), Some((n, Role::Output)));
                    for s in slots {
                        self.slots[s] = Slot::Tex(t);
                    }
                    self.own_draws(&ins, t, mode);
                }
                for (need, op) in own {
                    let t = self.tex(need.intersect(bounds), Some((n, Role::Output)));
                    let s = self.slot(op);
                    self.slots[s] = Slot::Tex(t);
                    self.own_draws(&ins, t, mode);
                }
            }
            Node::Blur { sigma, mode, texture } => {
                let input = self.nodes[n].inputs[0];
                let ib = self.nodes[input].bounds;
                // One output, over what every consumer reads of it (its bounds are its input's).
                let need = wants.iter().map(|w| match w {
                    Want::Sample { need, .. } | Want::Target { need, .. } => *need,
                }).reduce(Rect::union)?.intersect(ib);
                if area(need) == 0 {
                    return None;
                }
                let r = hard_rects([ib.l, ib.t, ib.r, ib.b], [need.l, need.t, need.r, need.b], sigma, mode, texture)?;
                let rect = |a: [i32; 4]| Rect { l: a[0], t: a[1], r: a[2], b: a[3] };
                // The last pass draws into each target it is composited into, and once into its own
                // intermediate for every consumer that samples it. Read through another blur's border, it folds into
                // that border, whatever the border's area, and runs there over the border's quads.
                let mut finals: Vec<usize> = Vec::new();
                let mut own: Option<usize> = None;
                let mut folds: Vec<(usize, usize)> = Vec::new();
                for w in wants {
                    match w {
                        Want::Target { op, .. } => finals.push(op),
                        Want::Sample { op, slot, border: true, .. } if self.ops[op].border_open => {
                            self.ops[op].border_open = false;
                            folds.push((op, slot));
                            let consumer = *self.border_of.get(&op)?;
                            self.blurs.get_mut(&consumer)?.fold = true;
                        }
                        Want::Sample { slot, .. } => {
                            let t = match own {
                                Some(t) => t,
                                None => {
                                    let t = self.tex(rect(r.out), Some((n, Role::Output)));
                                    finals.push(self.op(t, rect(r.out)));
                                    own = Some(t);
                                    t
                                }
                            };
                            self.slots[slot] = Slot::Tex(t);
                        }
                    }
                }
                // One output: every consumer reads the same pixels in the engine.
                if finals.len() > 1 || finals.is_empty() && folds.is_empty() {
                    return None;
                }
                let mut bt = BlurTex { out: finals.first().map(|&f| self.ops[f].out), need: [need.l, need.t, need.r, need.b], ..Default::default() };
                let stage = |p: &mut Planner, at: [i32; 4], into: usize, role: Role| -> usize {
                    let rect = rect(at);
                    let t = p.tex(rect, Some((n, role)));
                    let op = p.op(t, rect);
                    let s = p.slot(into);
                    p.slots[s] = Slot::Tex(t);
                    op
                };
                // The intermediate the last pass reads (the Y pass's, or the X pass's at full resolution), read by every
                // final draw and every border it folds into.
                let first = rect(r.y.unwrap_or(r.x));
                let t = self.tex(first, Some((n, if r.y.is_some() { Role::Y } else { Role::X })));
                let mut last = self.op(t, first);
                for &f in &finals {
                    let s = self.slot(f);
                    self.slots[s] = Slot::Tex(t);
                }
                for &(_, slot) in &folds {
                    self.slots[slot] = Slot::Tex(t);
                }
                if r.y.is_some() {
                    bt.y = Some(t);
                    last = stage(self, r.x, last, Role::X);
                }
                bt.x = Some(self.ops[last].out);
                if let Some(pre) = r.pre {
                    last = stage(self, pre, last, Role::Pre);
                    bt.pre = Some(self.ops[last].out);
                }
                if let Some(shrink) = r.shrink {
                    last = stage(self, shrink, last, Role::Shrink);
                    bt.shrink = Some(self.ops[last].out);
                }
                if let Some(real) = r.input {
                    last = stage(self, real, last, Role::Border);
                    bt.input = Some(self.ops[last].out);
                    self.ops[last].border_open = true;
                    bt.border = Some(last);
                    let key = self.nodes[n].effect.as_ref().map(|e| Rc::as_ptr(&e.0) as usize)?;
                    self.border_of.insert(last, key);
                    let s = self.slot(last);
                    // The border asks its input for the realized rect clipped to the input's bounds.
                    let need = rect(real).intersect(ib);
                    self.wants[input].push(Want::Sample { op: last, slot: s, need, border: true });
                } else {
                    // The first pass samples a bitmap itself; anything else between would be a mismatch.
                    if !matches!(self.nodes[input].kind, Node::Leaf) {
                        return None;
                    }
                    let s = self.slot(last);
                    self.wants[input].push(Want::Sample { op: last, slot: s, need: ib, border: false });
                }
                let key = self.nodes[n].effect.as_ref().map(|e| Rc::as_ptr(&e.0) as usize)?;
                self.blurs.insert(key, bt);
            }
            Node::SoftBlur { sigma, mode } => {
                let input = self.nodes[n].inputs[0];
                let ib = self.nodes[input].bounds;
                let need = wants.iter().map(|w| match w {
                    Want::Sample { need, .. } | Want::Target { need, .. } => *need,
                }).reduce(Rect::union)?;
                if area(need) == 0 {
                    return None;
                }
                let r = super::builtin::filters::soft_rects([ib.l, ib.t, ib.r, ib.b], [need.l, need.t, need.r, need.b], sigma, mode)?;
                let rect = |a: [i32; 4]| Rect { l: a[0], t: a[1], r: a[2], b: a[3] };
                // The upscale draws into each target it is composited into, and once into its own intermediate for every
                // consumer that samples it.
                let mut finals: Vec<usize> = Vec::new();
                let mut own: Option<usize> = None;
                for w in wants {
                    match w {
                        Want::Target { op, .. } => finals.push(op),
                        Want::Sample { slot, .. } => {
                            let t = match own {
                                Some(t) => t,
                                None => {
                                    let t = self.tex(rect(r.out), Some((n, Role::Output)));
                                    finals.push(self.op(t, rect(r.out)));
                                    own = Some(t);
                                    t
                                }
                            };
                            self.slots[slot] = Slot::Tex(t);
                        }
                    }
                }
                if finals.len() != 1 {
                    return None;
                }
                let mut bt = BlurTex { out: finals.first().map(|&f| self.ops[f].out), need: [need.l, need.t, need.r, need.b], ..Default::default() };
                // Each pass's render target starts at what its consumer reads; it draws that rect within its bounds.
                let pass = |p: &mut Planner, (at, draw): ([i32; 4], [i32; 4]), role: Role| -> (usize, usize) {
                    let t = p.tex(rect(at), Some((n, role)));
                    (t, p.op(t, rect(draw)))
                };
                // At full resolution the final draws are the Y pass, reading the X pass's texture.
                let mut feed = finals.clone();
                if !r.full {
                    let (yt, yo) = pass(self, r.y, Role::Y);
                    for &f in &feed {
                        let s = self.slot(f);
                        self.slots[s] = Slot::Tex(yt);
                    }
                    bt.y = Some(yt);
                    feed = vec![yo];
                }
                let (xt, xo) = pass(self, r.x, Role::X);
                for &f in &feed {
                    let s = self.slot(f);
                    self.slots[s] = Slot::Tex(xt);
                }
                bt.x = Some(xt);
                let mut last = xo;
                if let Some(pre) = r.pre {
                    let (pt, po) = pass(self, pre, Role::Pre);
                    let s = self.slot(last);
                    self.slots[s] = Slot::Tex(pt);
                    (bt.pre, last) = (Some(pt), po);
                }
                // The first pass samples the input over what it reads; its place is the blur's `src`.
                let s = self.slot(last);
                self.wants[input].push(Want::Sample { op: last, slot: s, need: rect(r.input), border: false });
                self.exact.insert(s);
                bt.border = Some(last);
                let key = self.nodes[n].effect.as_ref().map(|e| Rc::as_ptr(&e.0) as usize)?;
                self.blurs.insert(key, bt);
            }
        }
        Some(())
    }

    fn flatten(&self, s: usize, out: &mut Vec<usize>) -> Option<()> {
        match &self.slots[s] {
            Slot::Pending => return None,
            Slot::Tex(t) => out.push(*t),
            Slot::Gone => {}
            Slot::Spliced(v) => {
                for &x in v {
                    self.flatten(x, out)?;
                }
            }
        }
        Some(())
    }
}

/// Where Direct2D places every HARD blur of `root`'s graph for a DrawImage of its rect `need` whose output lands
/// at device pixel `at`, keyed by the blur effect, with the largest intermediate's size; `None` when the graph is not
/// one the planner models.
/// A DrawImage's plan: the planner, the draw's own target, each operation's input textures, the allocator's walk and
/// where it put each intermediate (empty when the draw has no atlas set).
struct Built {
    p: Planner,
    root: usize,
    root_tex: usize,
    inputs: Vec<Vec<usize>>,
    visited: Vec<usize>,
    place: HashMap<usize, [i32; 2]>,
    largest: [i32; 2],
    /// The set after this graph's intermediates.
    shelves: AtlasSet,
    /// Where the image brush's intermediate (a fractional position's target) sits in its atlas.
    brush_at: Option<[i32; 2]>,
}

fn build(root: &Effect, need: [i32; 4], blend: u32, brush: Option<[i32; 4]>) -> Option<Built> {
    let mut p = Planner::default();
    let r = p.effect(root)?;
    p.users = vec![0; p.nodes.len()];
    for k in 0..p.nodes.len() {
        for i in p.nodes[k].inputs.clone() {
            p.users[i] += 1;
        }
    }
    // Consumers before producers: reverse post-order from the root.
    let mut order = Vec::new();
    let mut seen = vec![false; p.nodes.len()];
    fn post(p: &Planner, n: usize, seen: &mut [bool], order: &mut Vec<usize>) {
        if std::mem::replace(&mut seen[n], true) {
            return;
        }
        for &i in &p.nodes[n].inputs {
            post(p, i, seen, order);
        }
        order.push(n);
    }
    post(&p, r, &mut seen, &mut order);
    let root_rect = Rect { l: need[0], t: need[1], r: need[2], b: need[3] }.intersect(p.nodes[r].bounds);
    if area(root_rect) == 0 {
        return None;
    }
    let root_tex = p.tex(root_rect, None);
    let root_op = p.op(root_tex, root_rect);
    p.wants[r].push(Want::Target { op: root_op, need: root_rect, blend });
    for &n in order.iter().rev() {
        p.resolve(n)?;
    }
    if p.wants.iter().any(|w| !w.is_empty()) {
        return None;
    }

    // The allocator's walk.
    let inputs: Vec<Vec<usize>> = (0..p.ops.len())
        .map(|k| {
            let mut v = Vec::new();
            p.ops[k].slots.iter().try_for_each(|&s| p.flatten(s, &mut v)).map(|_| v)
        })
        .collect::<Option<_>>()?;
    let nt = p.texs.len();
    let mut consumers = vec![0u32; nt];
    for ins in &inputs {
        for &t in ins {
            consumers[t] += 1;
        }
    }
    let (mut depth, mut visits) = (vec![0u32; nt], vec![0u32; nt]);
    let mut stack: Vec<usize> = p.texs[root_tex].ops.clone();
    let mut pending: std::collections::VecDeque<usize> = Default::default();
    let mut visited = Vec::new();
    while let Some(&k) = stack.last() {
        let fresh = inputs[k].iter().any(|&t| !p.texs[t].ops.is_empty() && visits[t] == 0);
        if fresh && !pending.is_empty() {
            while let Some(t) = pending.pop_back() {
                stack.extend(&p.texs[t].ops);
            }
            if stack.last() != Some(&k) {
                continue;
            }
        }
        let out = p.ops[k].out;
        for &t in &inputs[k] {
            if p.texs[t].ops.is_empty() {
                continue;
            }
            depth[t] = depth[t].max(depth[out] + 1);
            visits[t] += 1;
            if visits[t] == consumers[t] {
                pending.push_front(t);
            }
        }
        stack.pop();
        if stack.last().is_none_or(|&n| p.ops[n].out != out) {
            while let Some(t) = pending.pop_back() {
                stack.extend(&p.texs[t].ops);
            }
        }
        visited.push(k);
    }

    // Shelf-pack each depth's atlas in reverse visit order. An intermediate wider or taller than the atlas, or one that
    // overflows it, leaves the graph unatlased: every intermediate in a texture of its own, at its origin.
    // Each graph packs into the context's open atlas set after the ones before it ([`batch_enter`]).
    let base = ATLAS_SET.with(|a| a.borrow().0.clone());
    type Shelves = HashMap<u32, (i32, i32, i32)>;
    // Each intermediate's atlas depth and rect. An image brush (a fractional position) renders the graph's output into
    // an intermediate of its own, its request's rect, one level down from the target (two under a HIGH_QUALITY_CUBIC
    // placement, [`BRUSH_DEPTH`]), and the graph's below it.
    let under = BRUSH_DEPTH.with(|d| d.get());
    let shift = if brush.is_some() { under } else { 0 };
    let slot = |t: usize| match brush {
        _ if t != root_tex => Some((depth[t] + shift, p.texs[t].rect)),
        Some(b) => Some((under, Rect { l: b[0], t: b[1], r: b[2], b: b[3] })),
        None => None,
    };
    // Packs the graph's intermediates from shelf cursors `start`; `None` when one overflows its atlas.
    let pack = |start: &Shelves| -> Option<(HashMap<usize, [i32; 2]>, Shelves)> {
        let mut shelves = start.clone();
        let mut place: HashMap<usize, [i32; 2]> = HashMap::new();
        for &k in visited.iter().rev() {
            let t = p.ops[k].out;
            let Some((d, rc)) = slot(t).filter(|_| !place.contains_key(&t)) else { continue };
            // ponytail: an intermediate with infinite bounds (a Border feeding a custom shader's complex input) wraps its
            // size here as the release build always has; plan its sampled rect instead if a probe shows the slot matters.
            let (w, h) = (rc.r.wrapping_sub(rc.l), rc.b.wrapping_sub(rc.t));
            if w > ATLAS || h > ATLAS {
                return None;
            }
            let (x, y, sh) = shelves.entry(d).or_insert((0, 0, 0));
            if w >= ATLAS - *x {
                (*x, *y, *sh) = (0, *y + *sh, 0);
            }
            if h > ATLAS - *y {
                return None;
            }
            place.insert(t, [*x, *y]);
            *x += w;
            *sh = (*sh).max(h);
        }
        Some((place, shelves))
    };
    let mut largest = [0, 0];
    for &k in &visited {
        if let Some((_, rc)) = slot(p.ops[k].out) {
            largest = [largest[0].max(rc.r.wrapping_sub(rc.l)), largest[1].max(rc.b.wrapping_sub(rc.t))];
        }
    }
    // A graph that does not fit after the set's earlier ones opens a new atlas set; one that fits no atlas is
    // unatlased (every intermediate in a texture of its own, at its origin).
    // A DrawImage that renders alone starts a fresh set and closes it ([`Planner::alone`]).
    let base = if p.alone { AtlasSet::default() } else { base };
    let packed = pack(&base.shelves)
        .map(|r| (r, base.mem.clone()))
        .or_else(|| (!base.shelves.is_empty()).then(|| pack(&HashMap::new())).flatten().map(|r| (r, Default::default())));
    let (mut place, shelves) = match packed {
        Some(((place, shelves), mem)) => (place, AtlasSet { shelves, mem, ..Default::default() }),
        None => (HashMap::new(), base.clone()),
    };
    let shelves = if p.alone { AtlasSet::default() } else { shelves };
    // The draw's own target is not an atlas slot; an image brush's is.
    let brush_at = place.remove(&root_tex).filter(|_| brush.is_some());
    Some(Built { p, root: r, root_tex, inputs, visited, place, largest, shelves, brush_at })
}

/// A DrawImage's blur placements (`None` when its output lands on no whole pixel or image brush), largest
/// intermediate, atlas set after it, and where an image brush's intermediate sits in its atlas.
/// And where each custom shader's inputs sit in their atlases, and its output's effect-space pixels in the target the
/// operation drawing it writes, by effect.
type Plan = (Option<HashMap<usize, BlurPlace>>, [i32; 2], AtlasSet, Option<[i32; 2]>, HashMap<usize, Vec<Option<[i32; 2]>>>, HashMap<usize, [i32; 2]>);

fn plan(root: &Effect, need: [i32; 4], at: Option<[i32; 2]>, blend: u32, brush: Option<[i32; 4]>) -> Option<Plan> {
    let Built { p, root: rn, root_tex, place, largest, shelves, brush_at, .. } = build(root, need, blend, brush)?;
    // Each custom shader's inputs: where the intermediate each one reads sits in its atlas (none for a bitmap, a texture of
    // its own or a linked input), from the operation that draws the shader.
    let mut customs: HashMap<usize, Vec<Option<[i32; 2]>>> = HashMap::new();
    for o in &p.ops {
        let n = p.texs[o.out].by.map_or(rn, |b| b.0);
        let Some(e) = p.nodes[n].effect.as_ref().filter(|e| e.0.borrow().kind == Kind::Custom) else { continue };
        customs.entry(Rc::as_ptr(&e.0) as usize).or_insert_with(|| {
            o.slots.iter().map(|&s| match p.slots[s] { Slot::Tex(t) => place.get(&t).copied(), _ => None }).collect()
        });
    }
    // The draw's target: the device pixel of the effect's origin, or at a fractional position the image brush's
    // intermediate, its request's top-left at its atlas place.
    let at_of = |t: Option<usize>| match t {
        Some(t) if t == root_tex => at.or(brush_at),
        Some(t) => Some(place.get(&t).copied().unwrap_or_default()),
        None => Some([0, 0]),
    };
    // Where a blur's output rect starts in the target its last pass draws: the target's place, moved by where the
    // rect sits in it (the device pixel of the effect's origin, for the draw's own target).
    let out_at = |t: Option<usize>, out: [i32; 4]| {
        let base = at_of(t)?;
        let org = match t {
            Some(t) if t == root_tex => brush.filter(|_| at.is_none()).map_or([0, 0], |b| [b[0], b[1]]),
            Some(t) => [p.texs[t].rect.l, p.texs[t].rect.t],
            None => [out[0], out[1]],
        };
        Some([base[0] + out[0] - org[0], base[1] + out[1] - org[1]])
    };
    // Each custom shader's output: where its effect-space pixels sit in the target the operation drawing it writes.
    let mut outs: HashMap<usize, [i32; 2]> = HashMap::new();
    OUT_RT_FX.with(|r| r.set(0));
    for o in &p.ops {
        let n = p.texs[o.out].by.map_or(rn, |b| b.0);
        let Some(e) = p.nodes[n].effect.as_ref().filter(|e| e.0.borrow().kind == Kind::Custom) else { continue };
        if let Some(t) = out_at(Some(o.out), [0, 0, 0, 0]) {
            outs.entry(Rc::as_ptr(&e.0) as usize).or_insert(t);
        }
        // Only the pass that draws onto the draw's own target is drawn in its clip space; an atlas slot's is not.
        if o.out == root_tex && at.is_some() {
            OUT_RT_FX.with(|r| r.set(Rc::as_ptr(&e.0) as usize));
        }
    }
    let places = p
        .blurs
        .iter()
        .map(|(&k, b)| {
            // A border reading one drawn intermediate (not a bitmap, not a blur's last pass it runs itself).
            let src = b.border.filter(|_| !b.fold).and_then(|op| {
                let mut ts = Vec::new();
                p.ops[op].slots.iter().try_for_each(|&s| p.flatten(s, &mut ts))?;
                let [t] = ts[..] else { return None };
                if p.texs[t].ops.is_empty() {
                    return None;
                }
                let r = p.texs[t].rect;
                Some((at_of(Some(t))?, [r.l, r.t, r.r, r.b]))
            });
            Some((k, BlurPlace { input: at_of(b.input)?, shrink: at_of(b.shrink)?, pre: at_of(b.pre)?, x: at_of(b.x)?, y: at_of(b.y)?, out: out_at(b.out, b.need)?, fold: b.fold, need: Some(b.need), src }))
        })
        .collect::<Option<_>>();
    Some((places, largest, shelves, brush_at, customs, outs))
}

/// The tiles Direct2D renders a DrawImage of `root`'s rect `need` in, under the rendering tile `rt`, in render order:
/// d2d1's per-draw tiling ([`crate::tiling::split`]) on the largest intermediate the planner allocates for each tile.
/// Each tile renders the whole graph for that part of the output. A graph the planner does not model is one tile.
/// Read-only: planning a candidate tile allocates nothing.
pub(super) fn tiles(root: &Effect, need: [i32; 4], at: Option<[i32; 2]>, blend: u32, rt: [u32; 2]) -> Vec<[i32; 4]> {
    crate::tiling::split(need, rt, |t| match plan(root, t, at, blend, None) {
        Some((Some(_), l, ..)) => l.map(|v| v.max(0) as u32),
        _ => [0, 0],
    })
}

/// Plan `root`'s DrawImage of its rect `need` (output at device pixel `at`, composite mode `blend`) and store each HARD blur's placement on it. When a
/// placement changes, every effect in the graph drops its realized output, which was rendered with the old one.
/// The intermediates Direct2D renders for a DrawImage of `root`'s rect `need` (its origin at device pixel `at`, drawn
/// with composite mode `blend`; the arguments of [`apply`]), producers first: every one the planner allocates, none
/// for a draw onto the target or a bitmap. `None` for a graph the planner does not model. Read-only.
pub(crate) fn stages(root: &Effect, need: [i32; 4], at: Option<[i32; 2]>, blend: u32) -> Option<Vec<Stage>> {
    let _ = at; // the stages do not depend on where the output lands
    let Built { p, root, root_tex, inputs, visited, place, .. } = build(root, need, blend, None)?;
    let effect = |n: usize| p.nodes[n].effect.clone();
    // An operation's own effect: whose intermediate it draws, or the root's for the draw onto the target.
    let owner = |k: usize| match p.texs[p.ops[k].out].by {
        Some((n, _)) => effect(n),
        None => effect(root),
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &k in visited.iter().rev() {
        let t = p.ops[k].out;
        if t == root_tex || !seen.insert(t) {
            continue;
        }
        let (n, role) = p.texs[t].by?;
        let producer = effect(n)?;
        let precision = match role {
            Role::PaddedCopy => super::input_precision(&producer.0.borrow().inputs[0]),
            _ => producer.out_precision(),
        };
        let mut consumers: Vec<Effect> = Vec::new();
        for k in (0..p.ops.len()).filter(|&k| inputs[k].contains(&t)) {
            if let Some(e) = owner(k) && !consumers.iter().any(|c| Rc::ptr_eq(&c.0, &e.0)) {
                consumers.push(e);
            }
        }
        let r = p.texs[t].rect;
        out.push(Stage { rect: [r.l, r.t, r.r, r.b], atlas: place.get(&t).copied(), producer, role, consumers, precision });
    }
    Some(out)
}

/// `brush` is the request of the image brush a fractional position draws through; returns where that brush's
/// intermediate sits in its atlas.
pub(super) fn apply(root: &Effect, need: [i32; 4], at: Option<[i32; 2]>, blend: u32, brush: Option<[i32; 4]>) -> Option<[i32; 2]> {
    // A custom shader the plan gives an output intermediate stores its output there, at that intermediate's
    // precision: it has no linkable form, so its consumer reads it from there. A built-in effect's shader links into
    // a consumer that samples it 1:1 (a ConvolveMatrix into a ColorMatrix keeps its negative values), so its output
    // is not stored. A Border that draws its own quads stores what it draws (its linked input with it): what reads it
    // samples that intermediate through the edge modes (VM: a ColorMatrix scaling by 1.19 over a Border of a Premultiply
    // maps each stored byte to one output, r29b 41046 1408 px ±1).
    let stores = stages(root, need, at, blend)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| s.role == Role::Output && matches!(s.producer.0.borrow().kind, Kind::Custom | Kind::Border))
        .map(|s| (Rc::as_ptr(&s.producer.0) as usize, s.precision))
        .collect();
    let Some((places, _, shelves, brush_at, customs, outs)) = plan(root, need, at, blend, brush) else {
        store(root, HashMap::new(), stores, HashMap::new(), HashMap::new());
        return None;
    };
    // A draw whose output lands on no whole pixel and no image brush (under a scale or rotation) is not modelled.
    if places.is_none() && brush.is_none() {
        store(root, HashMap::new(), stores, HashMap::new(), HashMap::new());
        return None;
    }
    ATLAS_SET.with(|a| a.borrow_mut().1 = Some(shelves));
    store(root, places.unwrap_or_default(), stores, customs, outs);
    brush_at
}

/// What the open atlas set takes of the deferred context's arena for a DrawImage whose intermediates go into the
/// atlases `reads` ([`super::arena::AtlasMem::add`]).
pub(super) fn add_atlases(reads: &std::collections::BTreeMap<u32, std::collections::BTreeSet<u32>>) -> Vec<u32> {
    ATLAS_SET.with(|a| {
        let (base, pending) = &mut *a.borrow_mut();
        pending.get_or_insert_with(|| base.clone()).mem.add(reads)
    })
}

/// The draws a DrawImage of `root` with composite mode `blend` makes straight onto the target when `root` is a
/// Composite whose mode combines with it ([`distribute`]): each input with its blend, in draw order, nested
/// Composites (and single-input ones) flattened the same way. `None` when `root` is drawn as one image.
pub(super) fn distributed(root: &Effect, blend: u32) -> Option<Vec<(Input, u32)>> {
    fn expand(i: Input, blend: u32, out: &mut Vec<(Input, u32)>) {
        if let Input::Effect(e) = &i {
            let d = e.0.borrow();
            if d.kind == Kind::Composite && d.inputs.len() == 1 {
                let only = d.inputs[0].clone();
                drop(d);
                return expand(only, blend, out);
            }
            if d.kind == Kind::Composite
                && d.inputs.len() > 1
                && let Some((later, reversed)) = distribute(blend, e.get_u32(0, 0))
            {
                let mut ins = d.inputs.clone();
                drop(d);
                if reversed {
                    ins.reverse();
                }
                for (k, i) in ins.into_iter().enumerate() {
                    expand(i, if k == 0 { blend } else { later }, out);
                }
                return;
            }
        }
        out.push((i, blend));
    }
    let d = root.0.borrow();
    if d.kind != Kind::Composite || d.inputs.len() < 2 {
        return None;
    }
    distribute(blend, root.get_u32(0, 0))?;
    drop(d);
    let mut out = Vec::new();
    expand(Input::Effect(root.clone()), blend, &mut out);
    Some(out)
}

/// Every blur of `root`'s graph back at the origin and every effect linked (a realize outside a DrawImage).
pub(super) fn clear(root: &Effect) {
    store(root, HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new());
}

fn store(root: &Effect, places: HashMap<usize, BlurPlace>, stores: HashMap<usize, u32>, customs: HashMap<usize, Vec<Option<[i32; 2]>>>, outs: HashMap<usize, [i32; 2]>) {
    let mut all = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root.clone()];
    while let Some(e) = stack.pop() {
        if !seen.insert(Rc::as_ptr(&e.0) as usize) {
            continue;
        }
        let d = e.0.borrow();
        stack.extend(d.inputs.iter().filter_map(|i| match i {
            Input::Effect(e) => Some(e.clone()),
            Input::Bitmap(_) | Input::List(_) => None,
        }));
        drop(d);
        all.push(e);
    }
    // An effect two effects of the graph read links into neither: its output is stored at its precision, and both read
    // it from there (VM: r46 46525's ConvolveMatrix, read by a ColorMatrix and by the Blend over it, reaches both as
    // bytes, its negative bias past its input clamped to 0). A Flood stays a constant.
    let mut readers: HashMap<usize, u32> = HashMap::new();
    for e in &all {
        let d = e.0.borrow();
        let mut seen_in = Vec::new();
        for i in &d.inputs {
            if let Input::Effect(x) = i && !seen_in.contains(&Rc::as_ptr(&x.0)) {
                seen_in.push(Rc::as_ptr(&x.0));
                *readers.entry(Rc::as_ptr(&x.0) as usize).or_default() += 1;
            }
        }
    }
    let shared: HashMap<usize, u32> = all.iter()
        .filter(|e| readers.get(&(Rc::as_ptr(&e.0) as usize)).is_some_and(|&n| n > 1) && e.0.borrow().kind != Kind::Flood)
        .map(|e| (Rc::as_ptr(&e.0) as usize, e.out_precision()))
        .collect();
    let mut changed = false;
    for e in &all {
        let mut d = e.0.borrow_mut();
        let key = Rc::as_ptr(&e.0) as usize;
        let st = stores.get(&key).or(shared.get(&key)).copied();
        if d.store != st {
            d.store = st;
            changed = true;
        }
        if let Some(c) = d.custom.as_ref() {
            changed |= c.set_slots_at(customs.get(&(Rc::as_ptr(&e.0) as usize)).cloned().unwrap_or_default());
            changed |= c.set_out_at(outs.get(&(Rc::as_ptr(&e.0) as usize)).copied());
            let drawn = outs.contains_key(&(Rc::as_ptr(&e.0) as usize)) && OUT_RT_FX.with(|r| r.get()) == Rc::as_ptr(&e.0) as usize;
            c.set_out_rt(drawn.then(|| OUT_RT.with(|r| r.get())).flatten());
        }
        if d.kind == Kind::GaussianBlur {
            let new = places.get(&(Rc::as_ptr(&e.0) as usize)).copied().unwrap_or_default();
            if d.place != new {
                d.place = new;
                changed = true;
            }
        }
    }
    if changed {
        for e in &all {
            let mut d = e.0.borrow_mut();
            d.realized = None;
            d.realized_f = None;
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    // r30 42383's batch (VM DDI, 13 draws): op 8's and op 10's brush intermediates, op 12's blur brush (its fill pass, the
    // blur's upscale, Y, X, pre-downscale and crop), then op 13's CUBIC DrawImage of the same blur (upscale, Y, X, pre,
    // crop), each graph taking the next slots of the atlas for each depth: crop12 at (0,0) of depth 6, pre12 then crop13
    // at x 21 of depth 5, X12 then pre13 at x 4 of depth 4, Y12 then X13 at x 4 of depth 3, up12 then Y13 at x 4 of depth
    // 2, and the depth-1 passes at x 0, 73, 83 and up13 at 196 (the draws land inside: crop13 at (22, 1), pre13 at
    // (18, 0), X13 at (4, 13), Y13 at (5, 1), up13 at (199, 3)).
    #[test]
    fn batch_slots_by_depth_in_api_order() {
        let r = |l, t, r, b| Rect { l, t, r, b };
        let mut set = AtlasSet::default();
        let mut add = |items: &[(u32, Rect)]| match set.try_add_graph(items) {
            Added::Slots(s) => s,
            other => panic!("{other:?}"),
        };
        assert_eq!(add(&[(0, r(0, 0, 96, 96)), (1, r(0, 0, 73, 378))]), vec![None, Some([0, 0])]);
        assert_eq!(add(&[(0, r(0, 0, 96, 96)), (1, r(0, 0, 10, 42))]), vec![None, Some([73, 0])]);
        let op12 = add(&[(0, r(0, 0, 96, 96)), (1, r(0, 0, 113, 25)), (2, r(0, 0, 4, 5)), (3, r(-1, -1, 3, 3)), (4, r(-1, -9, 3, 13)), (5, r(-9, 0, 12, 4)), (6, r(1, 0, 4, 4))]);
        assert_eq!(op12, vec![None, Some([83, 0]), Some([0, 0]), Some([0, 0]), Some([0, 0]), Some([0, 0]), Some([0, 0])]);
        let op13 = add(&[(0, r(0, 0, 96, 96)), (1, r(-11, -11, 18, 18)), (2, r(-4, -4, 7, 7)), (3, r(-3, -13, 6, 18)), (4, r(-13, 0, 18, 4)), (5, r(1, 0, 4, 4))]);
        assert_eq!(op13, vec![None, Some([196, 0]), Some([4, 0]), Some([4, 0]), Some([4, 0]), Some([21, 0])]);
        // Where each pass draws: its slot moved by where its drawn rect sits in its need.
        let at = |s: Option<[i32; 2]>, need: Rect, l: i32, t: i32| s.map(|s| [s[0] + l - need.l, s[1] + t - need.t]);
        assert_eq!(at(op13[1], r(-11, -11, 18, 18), -8, -8), Some([199, 3]));
        assert_eq!(at(op13[2], r(-4, -4, 7, 7), -3, -3), Some([5, 1]));
        assert_eq!(at(op13[3], r(-3, -13, 6, 18), -3, 0), Some([4, 13]));
        assert_eq!(at(op13[4], r(-13, 0, 18, 4), 1, 0), Some([18, 0]));
        assert_eq!(at(op13[5], r(1, 0, 4, 4), 2, 1), Some([22, 1]));
    }

    // The frame's atlas set: a context close keeps the brushes' shelves but plans the next graph from empty atlases unless a
    // brush packed since the last graph; a graph without passes of its own leaves the first atlases to the brushes and its
    // own shelves to the next graph.
    #[test]
    fn frame_set_close_plan_and_leave() {
        let mut s = AtlasSet::default();
        assert_eq!(s.alloc(1, 10, 4), Some([0, 0]));
        s.leave(s.plan_base(), true);
        s.close_plan();
        assert!(s.plan_base().is_empty() && s.open_at(1) && s.plan_empty());
        assert_eq!(s.alloc(1, 5, 4), Some([10, 0]));
        assert_eq!(s.plan_base().shelf(1), Some((15, 0, 4)));
        let mut graph = s.plan_base();
        graph.shelves.insert(2, (7, 0, 3));
        graph.shelves.insert(1, (30, 0, 4));
        s.leave(graph, false);
        assert_eq!((s.shelf(1), s.shelf(2)), (Some((15, 0, 4)), None));
        assert_eq!((s.plan_base().shelf(1), s.plan_base().shelf(2)), (Some((30, 0, 4)), Some((7, 0, 3))));
    }

    // A graph that does not fit takes nothing back: its slots return to the set's shelves (Direct2D's revert).
    #[test]
    fn batch_full_graph_takes_nothing() {
        let r = |l, t, r, b| Rect { l, t, r, b };
        let mut set = AtlasSet::default();
        assert!(matches!(set.try_add_graph(&[(1, r(0, 0, 500, 500))]), Added::Slots(_)));
        let before = set.shelf(1);
        assert_eq!(set.try_add_graph(&[(1, r(0, 0, 20, 20)), (2, r(0, 0, 8, 8))]), Added::Full);
        assert_eq!((set.shelf(1), set.shelf(2)), (before, None));
        assert_eq!(set.try_add_graph(&[(1, r(0, 0, 513, 4))]), Added::Alone);
    }
    use d2d_types::abi::{CLSID_D2D1ColorMatrix, CLSID_D2D1GaussianBlur};

    // A HARD halving blur over a ColorMatrix of a bitmap renders its border (the ColorMatrix linked in), its X pass and
    // its Y pass; its upscale draws onto the target. Each is the blur's, at the context-less 8bpc precision.
    #[test]
    fn stages_of_a_halving_hard_blur() {
        let dc = crate::context::DeviceContext::new(crate::resource::Domain { factory_id: 0, device_id: 0 });
        let bm = crate::bitmap::Bitmap::from_straight_rgba(48, 48, &vec![200; 48 * 48 * 4]);
        let cm = dc.create_effect(CLSID_D2D1ColorMatrix).unwrap();
        cm.set_input(0, Input::Bitmap(Rc::new(bm)));
        let blur = dc.create_effect(CLSID_D2D1GaussianBlur).unwrap();
        blur.set_input(0, Input::Effect(cm.clone()));
        blur.set_value(0, super::super::Prop::F32(3.0)).unwrap();
        blur.set_value(1, super::super::Prop::U32(2)).unwrap();
        blur.set_value(2, super::super::Prop::U32(1)).unwrap();
        let st = stages(&blur, [0, 0, 48, 48], Some([0, 0]), 0).expect("a modelled graph");
        assert_eq!(st.iter().map(|s| s.role).collect::<Vec<_>>(), [Role::Border, Role::X, Role::Y]);
        assert!(st.iter().all(|s| Rc::ptr_eq(&s.producer.0, &blur.0) && s.precision == 1));
        // Each pass reads the one before it; the last is read by the blur's own draw onto the target.
        assert!(st.iter().all(|s| s.consumers.len() == 1 && Rc::ptr_eq(&s.consumers[0].0, &blur.0)));
        assert!(st.iter().all(|s| s.atlas.is_some()));
    }

    // A SOFT σ 4 blur pre-downscales a ColorMatrix of a 32x56 bitmap drawn at (9, 20) onto a 96x32 target. VM DDI: the
    // ColorMatrix draws [0, 32) x [0, 23) at atlas A (2, 2), the pre (-1, -1) at B (14, 0), the X pass (-4, -1) at A (0, 14),
    // the Y pass (-4, -4) at B (0, 1).
    #[test]
    fn stages_of_a_soft_predownscaled_blur_of_an_effect() {
        let dc = crate::context::DeviceContext::new(crate::resource::Domain { factory_id: 0, device_id: 0 });
        let bm = crate::bitmap::Bitmap::from_straight_rgba(32, 56, &vec![200; 32 * 56 * 4]);
        let cm = dc.create_effect(CLSID_D2D1ColorMatrix).unwrap();
        cm.set_input(0, Input::Bitmap(Rc::new(bm)));
        let m = [0.9, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        cm.set_value(0, super::super::Prop::M54(m)).unwrap();
        let blur = dc.create_effect(CLSID_D2D1GaussianBlur).unwrap();
        blur.set_input(0, Input::Effect(cm.clone()));
        blur.set_value(0, super::super::Prop::F32(4.0)).unwrap();
        let st = stages(&blur, [-9, -20, 87, 12], Some([9, 20]), 0).expect("a modelled graph");
        let got: Vec<_> = st.iter().map(|s| (s.role, s.rect, s.atlas)).collect();
        assert_eq!(got, [
            (Role::Output, [-2, -2, 34, 23], Some([0, 0])),
            (Role::Pre, [-15, -1, 40, 18], Some([0, 0])),
            (Role::X, [-4, -15, 17, 18], Some([0, 0])),
            (Role::Y, [-4, -5, 18, 6], Some([0, 0])),
        ]);
    }
}
