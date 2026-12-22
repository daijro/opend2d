//! Phase 2B effect graph: `ID2D1Effect` creation/registration, the property system, the transform
//! graph and its rectangle mapping, and the few built-ins the `custom-fx-01..06` scenes exercise
//! (Crop, Border, Tile, Flood, Composite, 2D-affine, ColorMatrix).
//!
//! The graph is evaluated as a **pull**: each node is a function `eval(x,y) → premultiplied RGBA f32`
//! over its own pixel grid (DIPs = pixels at 96 DPI). WARP links the per-node library functions into
//! one pixel shader (R11), so a chain of simple-sampling nodes runs in one f32 pass with **no**
//! intermediate texture — the forced `8UNORM` precision in `custom-fx-05` never materialises, and the
//! chain is bit-identical to an unquantised f32 evaluation. We therefore evaluate the whole graph in
//! f32 and quantise once, when the output node is realised for `DrawImage`. (Buffer precision and
//! tiling are thus perf/quantisation concerns with no pixel effect for these point-sampled graphs;
//! `realize` is inherently untiled, so tiled≡untiled holds trivially.)
//!
//! Adding a built-in (for 2C): map its CLSID in [`kind_of`], give it a [`Kind`] tag, and handle that
//! tag in [`Effect::bounds`] and [`Effect::eval`] (plus input realisation if it resamples).

/// The 2C built-in families' pure per-pixel maths (colour/blend/filters/transform), which the engine
/// dispatches to as effects are registered.
pub mod builtin;

/// Custom effects: `RegisterEffectFromString`/`Stream`, `ID2D1EffectImpl`, the transform graph and
/// its nodes, `ID2D1EffectContext`, resource textures, the 3D LUT, and shader loads.
pub mod custom;

/// Shader-backed draw transform: runs a custom effect's pixel shader through `d2d-shader` (R11).
pub mod shader;

/// WARP's HLSL pixel-shader linear `sample` intrinsic (float texcoord → f32 bilinear), shared by the
/// blur/shadow/displacement filters and available to the lighting kernels and `d2d-shader`.
pub mod sample;

/// Effect-graph rectangle mapping (ffirects, this agent): `GetEffectRequiredInputRectangles`,
/// `GetEffectInvalidRectangles`, `GetImage{Local,World}Bounds`.
pub mod rects;
pub(crate) mod arena;
pub(crate) mod plan;

pub use custom::{EffectContext, EffectImpl, Lut3d, NodeId, PixelShaderEffect, PropKind, Props, ResourceTexture, Transform, TransformGraph};

use crate::bitmap::Bitmap;
use crate::command::{CommandList, RecCmd};
use crate::context::DeviceContext;
use d2d_types::abi::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use windows_core::{GUID, HRESULT};

const E_INVALIDARG: HRESULT = HRESULT(0x8007_0057u32 as i32);
/// `CreateEffect` on an unregistered CLSID returns raw `HRESULT_FROM_WIN32(ERROR_NOT_FOUND)`, not the
/// documented `D2DERR_EFFECT_IS_NOT_REGISTERED` (traced on native).
pub const NOTFOUND: HRESULT = HRESULT(0x8007_0490u32 as i32);

// --- device-pixel rectangles (R1) -------------------------------------------------------------

/// A device-pixel rect, right/bottom exclusive. Infinite = the native `{INT_MIN..INT_MAX}` sentinel.
#[derive(Clone, Copy)]
struct Rect {
    l: i32,
    t: i32,
    r: i32,
    b: i32,
}
const INF: Rect = Rect { l: i32::MIN, t: i32::MIN, r: i32::MAX, b: i32::MAX };

impl Rect {
    fn intersect(self, o: Rect) -> Rect {
        Rect { l: self.l.max(o.l), t: self.t.max(o.t), r: self.r.min(o.r), b: self.b.min(o.b) }
    }
    fn union(self, o: Rect) -> Rect {
        Rect { l: self.l.min(o.l), t: self.t.min(o.t), r: self.r.max(o.r), b: self.b.max(o.b) }
    }
    fn contains(self, x: i32, y: i32) -> bool {
        x >= self.l && x < self.r && y >= self.t && y < self.b
    }
    // i64 so the infinite rect (`INT_MAX − INT_MIN`) does not overflow before it is clipped.
    fn width(self) -> u32 {
        (self.r as i64 - self.l as i64).clamp(0, u32::MAX as i64) as u32
    }
    fn height(self) -> u32 {
        (self.b as i64 - self.t as i64).clamp(0, u32::MAX as i64) as u32
    }
}

// --- properties --------------------------------------------------------------------------------

/// A typed effect-property value. Variants mirror the harness `Value`/`D2D1_PROPERTY_TYPE` set so the
/// test driver converts 1:1. `Floats` (a blob, e.g. the ConvolveMatrix kernel) makes this non-`Copy`.
#[derive(Clone)]
pub enum Prop {
    F32(f32),
    U32(u32),
    I32(i32),
    Bool(bool),
    V2([f32; 2]),
    V3([f32; 3]),
    V4([f32; 4]),
    M32([f32; 6]),
    M44([f32; 16]),
    M54([f32; 20]),
    Floats(Rc<[f32]>),
}

/// The built-in effects the engine dispatches. 2B's own (Crop…ColorMatrix), the blend family and the
/// transform/generator/lighting family (`builtin::{blend,transform}`), plus the 3D LUT. Colour and
/// filter families register their own arms (owned by other agents) the same way; custom-registered
/// effects use [`Kind::Custom`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Crop,
    Border,
    Tile,
    Flood,
    Composite,
    Affine2D,
    /// Straighten: a rotate-about-centre (+ optional cover-scale) built into an affine transform,
    /// so it realises through the same affine resampler as [`Kind::Affine2D`] — only the matrix is
    /// computed (from Angle/MaintainSize/input bounds) and the interpolation is its ScaleMode.
    Straighten,
    ColorMatrix,
    // 2C filter family (neighbourhood/resampling — realised, not point-evaluated).
    GaussianBlur,
    DirectionalBlur,
    Shadow,
    ConvolveMatrix,
    Morphology,
    Sharpen,
    EdgeDetection,
    Emboss,
    DisplacementMap,
    Posterize,
    /// 2C colour & transfer family (per-pixel maths in [`builtin::color`]); the op selects the kernel.
    Color(ColorOp),
    /// ColorManagement (R26): a 1:1 colour-space transform ([`crate::color_context::ColorTransform`]
    /// in `Data::cms`). Non-linkable in native (binds a LUT), so its output is an intermediate at the
    /// context buffer precision — a FLOAT context (scRGB) keeps f32, which the pull graph does naturally
    /// (one output quantise), so a cms feeding another effect (asifcolorspace) stays f32 as native does.
    ColorManagement,
    /// OpacityMetadata: a metadata-only effect — it annotates its input's opaque region (an
    /// optimisation hint) and leaves the pixels untouched, so its output is input 0 verbatim.
    OpacityMetadata,
    /// YCbCr: Y'CbCr → RGB (BT.601). Input 0 is the Y plane, input 1 the CbCr plane; a 1:1
    /// (4:4:4) point conversion. Chroma subsampling (the upsampler transform) is a follow-up.
    YCbCr,
    /// HighlightsAndShadows: at default (no adjustment) native builds no shader graph and passes the
    /// input through. Its adjusted path (clarity edge-detect → Gaussian blur → gamma/YIQ tone curve)
    /// is a follow-up; until then this is the passthrough native produces at defaults.
    HighlightsShadows,
    /// BitmapSource: wraps an `IWICBitmapSource` as an image (the source is a property, not an
    /// input; the conformance runner bridges it as input 0). At default (Scale 1:1, no orientation)
    /// native produces no shader and the output is the source verbatim. Scale/orientation are a
    /// follow-up.
    BitmapSource,
    /// Histogram: a measurement sink. Its image output is empty (native's output rect is
    /// `[0,0,0,0]`); the result is the normalised per-bin counts read back through the
    /// `HistogramOutput` property ([`Effect::histogram_output`]).
    Histogram,
    // blend family (point-evaluated, `builtin::blend`)
    Blend,
    Arithmetic,
    CrossFade,
    Opacity,
    // transform / generator / lighting family (realized via `builtin::transform`)
    Atlas,
    Scale,
    Dpi,
    Transform3D,
    Perspective3D,
    Turbulence,
    PointDiffuse,
    DistantDiffuse,
    SpotDiffuse,
    PointSpecular,
    DistantSpecular,
    SpotSpecular,
    LookupTable3D,
    /// A custom effect registered from XML; its transform graph (built in `Initialize`) is the output.
    Custom,
}

impl Kind {
    /// The 2C filter family: realised (neighbourhood/resampling), not point-evaluated.
    fn is_filter(self) -> bool {
        use Kind::*;
        matches!(
            self,
            GaussianBlur
                | DirectionalBlur
                | Shadow
                | ConvolveMatrix
                | Morphology
                | Sharpen
                | EdgeDetection
                | Emboss
                | DisplacementMap
                | Posterize
        )
    }

    // Filters WARP links into a downstream point-wise consumer as a float
    // in-register intermediate (no 8-bit store between passes). Only the
    // single-pass pixel-shader filters link; the blur-based family
    // (GaussianBlur/DirectionalBlur/Shadow/Sharpen=unsharp) is multi-pass and
    // always materializes its own texture, so it does NOT link. Nor does Emboss: Direct2D draws it as a ColorMatrix under a
    // DistantDiffuse ([`Effect::emboss_graph`]), a lighting pass of its own (r46 46874: a CrossFade of two Embosses
    // reproduces the Emboss exactly natively, its edges included).
    fn is_linkable_filter(self) -> bool {
        use Kind::*;
        matches!(
            self,
            ConvolveMatrix | Morphology | EdgeDetection | DisplacementMap | Posterize
        )
    }
}

/// The 2C colour/transfer effects dispatched through [`Effect::eval_color`]. Each is a 1:1 pixel map
/// (`AlphaMask` reads a second input) whose output bounds equal input 0's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorOp {
    Invert,
    Grayscale,
    LuminanceToAlpha,
    Exposure,
    Brightness,
    Contrast,
    HueRotation,
    Saturation,
    Sepia,
    Tint,
    TemperatureTint,
    GammaTransfer,
    LinearTransfer,
    DiscreteTransfer,
    TableTransfer,
    Premultiply,
    UnPremultiply,
    AlphaMask,
    ChromaKey,
    WhiteLevel,
    Vignette,
    HdrToneMap,
    RgbToHue,
    HueToRgb,
}

fn kind_of(clsid: &GUID) -> Option<Kind> {
    let c = *clsid;
    // 2B built-ins
    if c == CLSID_D2D1Crop {
        Some(Kind::Crop)
    } else if c == CLSID_D2D1Border {
        Some(Kind::Border)
    } else if c == CLSID_D2D1Tile {
        Some(Kind::Tile)
    } else if c == CLSID_D2D1Flood {
        Some(Kind::Flood)
    } else if c == CLSID_D2D1Composite {
        Some(Kind::Composite)
    } else if c == CLSID_D2D12DAffineTransform {
        Some(Kind::Affine2D)
    } else if c == CLSID_D2D1ColorMatrix {
        Some(Kind::ColorMatrix)
    } else if c == CLSID_D2D1GaussianBlur {
        Some(Kind::GaussianBlur)
    } else if c == CLSID_D2D1DirectionalBlur {
        Some(Kind::DirectionalBlur)
    } else if c == CLSID_D2D1Shadow {
        Some(Kind::Shadow)
    } else if c == CLSID_D2D1ConvolveMatrix {
        Some(Kind::ConvolveMatrix)
    } else if c == CLSID_D2D1Morphology {
        Some(Kind::Morphology)
    } else if c == CLSID_D2D1Sharpen {
        Some(Kind::Sharpen)
    } else if c == CLSID_D2D1EdgeDetection {
        Some(Kind::EdgeDetection)
    } else if c == CLSID_D2D1Emboss {
        Some(Kind::Emboss)
    } else if c == CLSID_D2D1DisplacementMap {
        Some(Kind::DisplacementMap)
    } else if c == CLSID_D2D1Posterize {
        Some(Kind::Posterize)
    // blend family
    } else if c == CLSID_D2D1Blend {
        Some(Kind::Blend)
    } else if c == CLSID_D2D1ArithmeticComposite {
        Some(Kind::Arithmetic)
    } else if c == CLSID_D2D1CrossFade {
        Some(Kind::CrossFade)
    } else if c == CLSID_D2D1Opacity {
        Some(Kind::Opacity)
    // transform / generator / lighting family
    } else if c == CLSID_D2D1Atlas {
        Some(Kind::Atlas)
    } else if c == CLSID_D2D1Scale {
        Some(Kind::Scale)
    } else if c == CLSID_D2D1DpiCompensation {
        Some(Kind::Dpi)
    } else if c == CLSID_D2D13DTransform {
        Some(Kind::Transform3D)
    } else if c == CLSID_D2D13DPerspectiveTransform {
        Some(Kind::Perspective3D)
    } else if c == CLSID_D2D1Turbulence {
        Some(Kind::Turbulence)
    } else if c == CLSID_D2D1PointDiffuse {
        Some(Kind::PointDiffuse)
    } else if c == CLSID_D2D1DistantDiffuse {
        Some(Kind::DistantDiffuse)
    } else if c == CLSID_D2D1SpotDiffuse {
        Some(Kind::SpotDiffuse)
    } else if c == CLSID_D2D1PointSpecular {
        Some(Kind::PointSpecular)
    } else if c == CLSID_D2D1DistantSpecular {
        Some(Kind::DistantSpecular)
    } else if c == CLSID_D2D1SpotSpecular {
        Some(Kind::SpotSpecular)
    } else if c == CLSID_D2D1LookupTable3D {
        Some(Kind::LookupTable3D)
    } else if c == CLSID_D2D1ColorManagement {
        Some(Kind::ColorManagement)
    } else if c == CLSID_D2D1OpacityMetadata {
        Some(Kind::OpacityMetadata)
    } else if c == CLSID_D2D1Straighten {
        Some(Kind::Straighten)
    } else if c == CLSID_D2D1YCbCr {
        Some(Kind::YCbCr)
    } else if c == CLSID_D2D1HighlightsShadows {
        Some(Kind::HighlightsShadows)
    } else if c == CLSID_D2D1BitmapSource {
        Some(Kind::BitmapSource)
    } else if c == CLSID_D2D1Histogram {
        Some(Kind::Histogram)
    } else {
        color_op(&c).map(Kind::Color)
    }
}

/// Every built-in effect CLSID the engine models — the system effects `GetRegisteredEffects` reports.
/// In the d2d-types abi declaration order (alphabetical). ponytail: this is the modelled set; the
/// exact native registry *iteration order* is not reproduced (a C-only COM enumeration unreachable
/// from a browser — not a fingerprint surface), only the contract and the effect set.
pub const BUILTIN_EFFECT_CLSIDS: &[GUID] = &[
    CLSID_D2D12DAffineTransform, CLSID_D2D13DPerspectiveTransform, CLSID_D2D13DTransform, CLSID_D2D1AlphaMask,
    CLSID_D2D1ArithmeticComposite, CLSID_D2D1Atlas, CLSID_D2D1BitmapSource, CLSID_D2D1Blend, CLSID_D2D1Border,
    CLSID_D2D1Brightness, CLSID_D2D1ChromaKey, CLSID_D2D1ColorManagement, CLSID_D2D1ColorMatrix, CLSID_D2D1Composite,
    CLSID_D2D1Contrast, CLSID_D2D1ConvolveMatrix, CLSID_D2D1Crop, CLSID_D2D1CrossFade, CLSID_D2D1DirectionalBlur,
    CLSID_D2D1DiscreteTransfer, CLSID_D2D1DisplacementMap, CLSID_D2D1DistantDiffuse, CLSID_D2D1DistantSpecular,
    CLSID_D2D1DpiCompensation, CLSID_D2D1EdgeDetection, CLSID_D2D1Emboss, CLSID_D2D1Exposure, CLSID_D2D1Flood,
    CLSID_D2D1GammaTransfer, CLSID_D2D1GaussianBlur, CLSID_D2D1Grayscale, CLSID_D2D1HdrToneMap,
    CLSID_D2D1HighlightsShadows, CLSID_D2D1Histogram, CLSID_D2D1HueRotation, CLSID_D2D1HueToRgb, CLSID_D2D1Invert,
    CLSID_D2D1LinearTransfer, CLSID_D2D1LookupTable3D, CLSID_D2D1LuminanceToAlpha, CLSID_D2D1Morphology,
    CLSID_D2D1Opacity, CLSID_D2D1OpacityMetadata, CLSID_D2D1PointDiffuse, CLSID_D2D1PointSpecular, CLSID_D2D1Posterize,
    CLSID_D2D1Premultiply, CLSID_D2D1RgbToHue, CLSID_D2D1Saturation, CLSID_D2D1Scale, CLSID_D2D1Sepia,
    CLSID_D2D1Shadow, CLSID_D2D1Sharpen, CLSID_D2D1SpotDiffuse, CLSID_D2D1SpotSpecular, CLSID_D2D1Straighten,
    CLSID_D2D1TableTransfer, CLSID_D2D1TemperatureTint, CLSID_D2D1Tile, CLSID_D2D1Tint, CLSID_D2D1Turbulence,
    CLSID_D2D1UnPremultiply, CLSID_D2D1Vignette, CLSID_D2D1WhiteLevelAdjustment, CLSID_D2D1YCbCr,
];

/// 2C colour-family CLSID → [`ColorOp`] (Invert/Grayscale/LuminanceToAlpha route through the native
/// ColorMatrix shader but have their own CLSIDs).
fn color_op(c: &GUID) -> Option<ColorOp> {
    use ColorOp::*;
    Some(match *c {
        x if x == CLSID_D2D1Invert => Invert,
        x if x == CLSID_D2D1Grayscale => Grayscale,
        x if x == CLSID_D2D1LuminanceToAlpha => LuminanceToAlpha,
        x if x == CLSID_D2D1Exposure => Exposure,
        x if x == CLSID_D2D1Brightness => Brightness,
        x if x == CLSID_D2D1Contrast => Contrast,
        x if x == CLSID_D2D1HueRotation => HueRotation,
        x if x == CLSID_D2D1Saturation => Saturation,
        x if x == CLSID_D2D1Sepia => Sepia,
        x if x == CLSID_D2D1Tint => Tint,
        x if x == CLSID_D2D1TemperatureTint => TemperatureTint,
        x if x == CLSID_D2D1GammaTransfer => GammaTransfer,
        x if x == CLSID_D2D1LinearTransfer => LinearTransfer,
        x if x == CLSID_D2D1DiscreteTransfer => DiscreteTransfer,
        x if x == CLSID_D2D1TableTransfer => TableTransfer,
        x if x == CLSID_D2D1Premultiply => Premultiply,
        x if x == CLSID_D2D1UnPremultiply => UnPremultiply,
        x if x == CLSID_D2D1AlphaMask => AlphaMask,
        x if x == CLSID_D2D1ChromaKey => ChromaKey,
        x if x == CLSID_D2D1WhiteLevelAdjustment => WhiteLevel,
        x if x == CLSID_D2D1Vignette => Vignette,
        x if x == CLSID_D2D1HdrToneMap => HdrToneMap,
        x if x == CLSID_D2D1RgbToHue => RgbToHue,
        x if x == CLSID_D2D1HueToRgb => HueToRgb,
        _ => return None,
    })
}

/// True for the realized (float-scene-position) transform-family kinds: the resamplers, generators
/// and lighting effects baked through `builtin::transform`, as opposed to the point-evaluated kinds.
fn is_realized_transform(kind: Kind) -> bool {
    use Kind::*;
    matches!(
        kind,
        Atlas | Scale | Dpi | Transform3D | Perspective3D | Turbulence | PointDiffuse | DistantDiffuse | SpotDiffuse | PointSpecular | DistantSpecular | SpotSpecular
    )
}

/// The valid values of each built-in enum property; Direct2D's SetValue rejects any other with E_INVALIDARG,
/// at the top value + 1 and beyond (VM, every property here at its top value, + 1 and 100). The AlphaMode slots
/// take PREMULTIPLIED (1) or STRAIGHT (2) only. Straighten's ScaleMode has no HIGH_QUALITY_CUBIC.
fn enum_range(kind: Kind, index: u32) -> Option<(u32, u32)> {
    use Kind::*;
    Some(match (kind, index) {
        (Affine2D, 0) | (Scale, 2) | (Dpi, 0) | (ConvolveMatrix, 1) | (YCbCr, 2) => (0, 5),
        (PointDiffuse, 5) | (DistantDiffuse, 6) | (SpotDiffuse, 8) | (PointSpecular, 6) | (DistantSpecular, 7) | (SpotSpecular, 9) => (0, 5),
        (Transform3D, 0) | (Perspective3D, 0) | (Straighten, 2) | (YCbCr, 0) => (0, 4),
        (DisplacementMap, 1 | 2) | (Histogram, 1) | (ColorManagement, 1 | 3) => (0, 3),
        (Border, 0 | 1) | (GaussianBlur, 1) | (DirectionalBlur, 2) | (Shadow, 2) | (ColorManagement, 5) => (0, 2),
        (Affine2D, 1) | (Transform3D, 1) | (Perspective3D, 1) | (Scale, 3) | (Dpi, 1) | (Crop, 1) | (ConvolveMatrix, 9)
        | (GaussianBlur, 2) | (DirectionalBlur, 3) | (EdgeDetection, 2) | (Morphology, 0) | (Turbulence, 5)
        | (HighlightsShadows, 3) | (Color(ColorOp::HdrToneMap), 2) | (Color(ColorOp::RgbToHue), 0) | (Color(ColorOp::HueToRgb), 0) => (0, 1),
        (ColorMatrix, 1) | (EdgeDetection, 4) | (Color(ColorOp::Sepia), 1) | (LookupTable3D, 1) | (ColorManagement, 4) => (1, 2),
        (Composite, 0) => (0, 12),
        (Blend, 0) => (0, 25),
        _ => return None,
    })
}

/// Whether `r` is wider or taller than a realize can hold (4096 px a side): infinite, or near it.
fn beyond_realize_cap(r: Rect) -> bool {
    r.r as i64 - r.l as i64 > 1 << 12 || r.b as i64 - r.t as i64 > 1 << 12
}

/// What a matrix transform of interpolation `mode` asks of an unbounded input for output rect `out`: the bounding box of
/// `out`'s pixel centres (its corners for MULTI_SAMPLE_LINEAR, which alone reads no half-texel inset) mapped back through the matrix's
/// adjugate and divided by its w, the near edges rounded half up after the sampler's reach comes off and the far ones
/// ceiled after half a pixel does; `None` when a corner maps behind the transform (d2d1's matrix transform, its need for
/// an input past ±2^21: Paint.NET's Chromatic Aberration, a LINEAR ×1 Scale over a Border, asks for its 128² output).
fn unbounded_need(m: [f32; 6], out: [i32; 4], mode: u32) -> Option<[i32; 4]> {
    let [a, b, c, d, e, f] = m;
    let (reach, inset) = (match mode { 0 => 0.53125f32, 2 => 2.0, _ => 1.0 }, if mode == 3 { 0.0f32 } else { 0.5 });
    // The adjugate of the row-vector matrix [[a, b, 0], [c, d, 0], [e, f, 1]], its third column (0, 0, det).
    let (a00, a01, a10, a11) = (d, -b, -c, a);
    let (a20, a21, a22) = (c * f - d * e, b * e - a * f, a * d - b * c);
    let det = a22;
    let map = |x: f32, y: f32| {
        let w = a22;
        ((a10 * y + a00 * x + a20) / w, (a11 * y + a01 * x + a21) / w, w)
    };
    let (l, t, r, bt) = (out[0] as f32 + inset, out[1] as f32 + inset, out[2] as f32 - inset, out[3] as f32 - inset);
    let c4 = [map(l, t), map(l, bt), map(r, bt), map(r, t)];
    if c4.iter().any(|p| !(det * p.2 > 0.0)) {
        return None;
    }
    let (lo_x, hi_x) = c4.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (p.0.min(lo), p.0.max(hi)));
    let (lo_y, hi_y) = c4.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (p.1.min(lo), p.1.max(hi)));
    let round = |v: f32| { let r = v.round_ties_even(); (if r - v == -0.5 { r + 1.0 } else { r }) as i32 };
    let ceil = |v: f32| v.ceil() as i32;
    Some([round(lo_x - reach), round(lo_y - reach), ceil((hi_x + reach) - 0.5), ceil((hi_y + reach) - 0.5)])
}

/// What a 3D transform of row-vector matrix `m` (its x, y, w columns 0, 1, 3) asks of an unbounded input for output rect
/// `out`: the box of `out`'s corners mapped back, grown by the sampler's `reach`, within the ±2000 square Direct2D takes
/// for an infinite input's quad, or that whole square when a corner maps from behind the plane.
fn projective_need(m: [f64; 16], out: [i32; 4], reach: f64) -> [i32; 4] {
    let h = [[m[0], m[1], m[3]], [m[4], m[5], m[7]], [m[12], m[13], m[15]]];
    let cof = |r: usize, c: usize| {
        let (r0, r1, c0, c1) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        h[r0][c0] * h[r1][c1] - h[r0][c1] * h[r1][c0]
    };
    let det = h[0][0] * cof(0, 0) + h[0][1] * cof(0, 1) + h[0][2] * cof(0, 2);
    let full = [-2000, -2000, 2000, 2000];
    if det == 0.0 || !det.is_finite() {
        return full;
    }
    // The adjugate's transpose maps a row vector back: p = p'·adj(H)^T... as rows of cofactors.
    let back = |x: f64, y: f64| {
        let v: [f64; 3] = core::array::from_fn(|c| x * cof(c, 0) + y * cof(c, 1) + cof(c, 2));
        let (u, w) = ([v[0] / v[2], v[1] / v[2]], v[2]);
        // In front of the plane when the forward map gives it a positive w.
        (w.is_finite() && u[0] * m[3] + u[1] * m[7] + m[15] > 0.0).then_some(u)
    };
    let c = [[out[0], out[1]], [out[2], out[1]], [out[0], out[3]], [out[2], out[3]]].map(|[x, y]| back(x as f64, y as f64));
    if c.iter().any(|p| p.is_none()) {
        return full;
    }
    let c = c.map(|p| p.unwrap());
    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min) - reach;
    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) + reach;
    let cl = |v: f64| v.clamp(-2000.0, 2000.0) as i32;
    [cl(lo(0).floor()), cl(lo(1).floor()), cl(hi(0).ceil()), cl(hi(1).ceil())]
}

/// How far past an unbounded input's need an ANISOTROPIC transform of matrix `m` reads it: its level grid, a power of two
/// at least the minification, grows each side of the need by up to two cells (`Input::with_mip_need`); `None` when it
/// does not minify. A bound from the inverse's Frobenius norm, which is at least the minification.
fn mip_margin(m: [f32; 6]) -> Option<i32> {
    let det = m[0] * m[3] - m[1] * m[2];
    let cover = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt() / det.abs();
    (cover > 1.0 && cover.is_finite()).then(|| 4 * (cover.min(128.0).ceil() as u32).next_power_of_two() as i32)
}

/// The six lighting kinds, which light at one kernel unit per texel (`Effect::lighting_stage`).
/// What a 2D affine transform of interpolation `mode` asks of its input `content` for output rect `out`, the output's
/// `bounds` being the content's: the content grown by the sampler's reach when `out` is those bounds, else the input
/// pixels under the part of the transformed content (grown half a texel past each edge, one and a half for CUBIC, none for
/// NEAREST) inside `out`'s pixel centres, floored and ceiled out and grown by the reach (2 for CUBIC, 0.53125 for NEAREST,
/// else 1); `None` when nothing of it lies there (d2d1's matrix transform). The matrix `m` maps input to output.
pub(crate) fn affine_need(m: [f32; 6], content: [i32; 4], bounds: [i32; 4], out: [i32; 4], mode: u32) -> Option<[i32; 4]> {
    let (reach, grow) = match mode { 0 => (0.53125f32, 0.0f32), 2 => (2.0, 1.5), _ => (1.0, 0.5) };
    if out == bounds {
        let r = (reach + 0.5) as i32;
        return Some([content[0] - r, content[1] - r, content[2] + r, content[3] + r]);
    }
    let det = m[0] * m[3] - m[1] * m[2];
    if det == 0.0 || !det.is_finite() { return None; }
    let fwd = |p: [f32; 2]| [(p[0] * m[0] + p[1] * m[2]) + m[4], (p[0] * m[1] + p[1] * m[3]) + m[5]];
    let back = |p: [f32; 2]| [(m[3] * (p[0] - m[4]) - m[2] * (p[1] - m[5])) / det, (-m[1] * (p[0] - m[4]) + m[0] * (p[1] - m[5])) / det];
    // An axis-aligned matrix asks for the bounding box of the asked rect's pixel centres mapped back, its near edges rounded
    // (ties up) after the reach comes off and its far ones ceiled, with no flooring first (d2d1's matrix transform, its
    // axis-aligned need; VM DDI of r30 42832: a HIGH_QUALITY_CUBIC DrawImage at a fractional offset, the Border cells under
    // its 12x17 placement over effect -1 to 14 by -1 to 19).
    let eps = 1.1920929e-6;
    if (m[1].abs() < eps && m[2].abs() < eps) || (m[0].abs() < eps && m[3].abs() < eps) {
        let inset = if mode == 4 { 0.0 } else { 0.5 };
        let c = [[out[0] as f32 + inset, out[1] as f32 + inset], [out[2] as f32 - inset, out[3] as f32 - inset]].map(back);
        let round = |v: f32| { let r = v.round_ties_even(); (if r - v == -0.5 { r + 1.0 } else { r }) as i32 };
        let ceil = |v: f32| v.ceil() as i32;
        let (lo, hi) = ([c[0][0].min(c[1][0]), c[0][1].min(c[1][1])], [c[0][0].max(c[1][0]), c[0][1].max(c[1][1])]);
        return Some([round(lo[0] - reach), round(lo[1] - reach), ceil((hi[0] + reach) - 0.5), ceil((hi[1] + reach) - 0.5)]);
    }
    let g = [content[0] as f32 - grow, content[1] as f32 - grow, content[2] as f32 + grow, content[3] as f32 + grow];
    let quad = [[g[0], g[1]], [g[0], g[3]], [g[2], g[3]], [g[2], g[1]]].map(fwd);
    // ANISOTROPIC draws the quad grown to cover the pixels its edges cross, and asks for what that covers.
    let quad = if mode == 4 { expand_quad_to_cover_partial_pixels(quad) } else { quad };
    // MULTI_SAMPLE_LINEAR asks for what its pixels' areas cover, their corners, not their centres (VM DDI of a reduction of r46
    // 46292's Straighten: its Tint input's need [-1, 1, 6, 18]).
    let ins = if mode == 3 { 0.0 } else { 0.5 };
    let r = [out[0] as f32 + ins, out[1] as f32 + ins, out[2] as f32 - ins, out[3] as f32 - ins];
    let rect = [[r[0], r[1]], [r[0], r[3]], [r[2], r[3]], [r[2], r[1]]];
    let cross = |a: [f32; 2], b: [f32; 2], p: [f32; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let mut pts = Vec::with_capacity(24);
    for i in 0..4 {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        for j in 0..4 {
            let (c, d) = (rect[j], rect[(j + 1) % 4]);
            let den = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0]);
            if den == 0.0 { continue; }
            let t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / den;
            let u = ((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / den;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) { pts.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); }
        }
        let q = quad[i];
        if q[0] >= out[0] as f32 && q[0] <= out[2] as f32 && q[1] >= out[1] as f32 && q[1] <= out[3] as f32 { pts.push(q); }
        let p = rect[i];
        let side = (0..4).map(|k| cross(quad[k], quad[(k + 1) % 4], p)).collect::<Vec<_>>();
        if side.iter().all(|&v| v >= 0.0) || side.iter().all(|&v| v <= 0.0) { pts.push(p); }
    }
    if pts.len() <= 2 { return None; }
    let ins: Vec<[f32; 2]> = pts.into_iter().map(back).collect();
    let snap = |v: f32| if (v - v.round()).abs() < 1e-4 { v.round() } else { v };
    let lo = |k: usize| snap(ins.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min));
    let hi = |k: usize| snap(ins.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max));
    let round = |v: f32| v.round_ties_even() as i32;
    let ceil = |v: f32| v.ceil() as i32;
    Some([round(lo(0).floor() - reach), round(lo(1).floor() - reach), ceil((hi(0).ceil() + reach) - 0.5), ceil((hi(1).ceil() + reach) - 0.5)])
}

/// A transformed quad (corners left-top, left-bottom, right-bottom, right-top) with each edge moved out along its normal
/// by the half-diagonal of a pixel seen along it, `(|cos θ| + |sin θ|) / 2` for the edge at angle θ, its corners where the
/// moved edges meet (d2d1's matrix transform, for ANISOTROPIC and MULTI_SAMPLE_LINEAR; there the amount is
/// `sin(acos|cos θ| + π/4)·sin(π/4)`, the same value).
fn expand_quad_to_cover_partial_pixels(q: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let amount = |e: [f32; 2]| {
        let c = ((e[0] * (1.0 / crate::warpmath::sqrt(e[0] * e[0] + e[1] * e[1]))) as f64).abs().min(1.0);
        ((c + (1.0 - c * c).sqrt()) * 0.5) as f32
    };
    // The edge `e`'s normal, turned to the side `toward` points away from, scaled by the amount.
    let vector = |e: [f32; 2], toward: [f32; 2]| {
        let inv = 1.0 / crate::warpmath::sqrt(-e[0] * -e[0] + e[1] * e[1]);
        let (nx, ny) = (inv * -e[0], inv * e[1]);
        let d = nx * toward[1] + ny * toward[0];
        let sign = d / d.abs();
        let a = amount(e);
        [a * (sign * ny), a * (sign * nx)]
    };
    let [p0, p1, p2, p3] = q;
    let (e0, e1) = (vector(sub(p3, p0), sub(p3, p1)), vector(sub(p1, p0), sub(p1, p3)));
    let (e2, e3) = (vector(sub(p3, p2), sub(p3, p1)), vector(sub(p1, p2), sub(p1, p3)));
    let (y0, x0) = (p0[1] + e0[1], p0[0] + e0[0]);
    let (dx0, dy0) = ((p3[0] + e0[0]) - x0, (p3[1] + e0[1]) - y0);
    let (x1, y1) = (p0[0] + e1[0], p0[1] + e1[1]);
    let (dx1, dy1) = ((p1[0] + e1[0]) - x1, (p1[1] + e1[1]) - y1);
    let (x3, y3) = (p2[0] + e3[0], p2[1] + e3[1]);
    let (dx3, dy3) = ((p1[0] + e3[0]) - x3, (p1[1] + e3[1]) - y3);
    let (x2, y2) = (p2[0] + e2[0], p2[1] + e2[1]);
    let (dx2, dy2) = ((p3[0] + e2[0]) - x2, (p3[1] + e2[1]) - y2);
    let mut out = q;
    let den = dx0 * dy1 - dx1 * dy0;
    if den != 0.0 { let t = ((y0 - y1) * dx1 - (x0 - x1) * dy1) / den; out[0] = [dx0 * t + x0, dy0 * t + y0]; }
    let den = dx3 * dy1 - dy3 * dx1;
    if den != 0.0 { let t = ((y3 - y1) * dx1 - (x3 - x1) * dy1) / den; out[1] = [dx3 * t + x3, dy3 * t + y3]; }
    let den = dy2 * dx3 - dx2 * dy3;
    if den != 0.0 { let t = ((y3 - y2) * dx2 - (x3 - x2) * dy2) / den; out[2] = [dx3 * t + x3, dy3 * t + y3]; }
    let den = dy2 * dx0 - dx2 * dy0;
    if den != 0.0 { let t = ((y0 - y2) * dx2 - (x0 - x2) * dy2) / den; out[3] = [dx0 * t + x0, dy0 * t + y0]; }
    out
}

/// A property key no public property uses, marking a DPI stage's own inner filter ([`Effect::dpi_filter_stage`]).
const STAGED: u32 = u32::MAX;
/// A property key no public property uses, marking a Sharpen DPI stage's prescale of an effect, into which Direct2D links the
/// Sharpen's unpremultiply: it stores each LINEAR sample's colour over its alpha, and that alpha truncated as a pure copy (VM
/// DDI of r46 46047: the pass `sample; div rgb, a; mov o.w, a` over a Border, all 192 stored texels so).
const STRAIGHT: u32 = u32::MAX - 1;
/// A property key no public property uses, marking a ConvolveMatrix DPI stage's prescale: its atlas holds the prescaled need
/// a texel in per column and row the kernel reaches before it, which places the pass's planes (VM DDI of r46 46535's 2x1
/// kernel of a 4x10 bitmap at 72 dpi: the need from (-1, -1) at the atlas's (1, 0), its first column 223 there, 222 in the
/// target's frame).
const GUTTER: u32 = u32::MAX - 2;

fn is_lighting(kind: Kind) -> bool {
    use Kind::*;
    matches!(kind, PointDiffuse | DistantDiffuse | SpotDiffuse | PointSpecular | DistantSpecular | SpotSpecular)
}

// --- the effect object -------------------------------------------------------------------------

/// How many of the bitmap's tiles a Border drawn over `clip` spans: its width over the bitmap's on a wrapping or
/// mirroring axis (at least one), times the same down (d2d1's border cells past 25).
fn border_tiles(clip: Rect, bm: &Bitmap, modes: [u32; 2]) -> u64 {
    let n = |span: i64, dim: u32, mode: u32| if mode == 0 || dim == 0 { 1 } else { (span.max(0) as u64 / dim as u64).max(1) };
    n(clip.r as i64 - clip.l as i64, bm.width, modes[0]) * n(clip.b as i64 - clip.t as i64, bm.height, modes[1])
}

/// A bound input: a realized bitmap leaf, another effect's output, or a command list.
#[derive(Clone)]
pub enum Input {
    Bitmap(Rc<Bitmap>),
    Effect(Effect),
    /// A command list. Direct2D treats it as an image with no edge: each draw renders it over the rect that
    /// draw needs ([`DeviceContext::bake_lists`]), and the effect reads that rendering as a bitmap at its origin.
    List(Rc<ListInput>),
}

/// A command-list input and its rendering for the current draw (a bitmap and its origin in effect pixels).
pub struct ListInput {
    list: CommandList,
    baked: RefCell<Rc<(Bitmap, i32, i32)>>,
}

impl Input {
    pub fn list(list: CommandList) -> Self {
        Input::List(Rc::new(ListInput { list, baked: RefCell::new(Rc::new((float_bitmap(0, 0, std::iter::empty()), 0, 0))) }))
    }
}

impl ListInput {
    fn baked(&self) -> Rc<(Bitmap, i32, i32)> {
        self.baked.borrow().clone()
    }
}

struct Data {
    kind: Kind,
    props: BTreeMap<u32, Prop>,
    inputs: Vec<Input>,
    /// Context DPI captured at `CreateEffect` (DPI compensation reads it; `ID2D1EffectContext::GetDpi`).
    dpi: (f32, f32),
    /// 3D LUT resource bound to a `LookupTable3D` effect (`ID2D1LookupTable3D`).
    lut: Option<Rc<Lut3d>>,
    /// Custom-effect state (property schema + the transform graph built in `Initialize`); `Some`
    /// only when `kind == Custom`. See [`custom`].
    custom: Option<custom::CustomState>,
    /// Lazily-realized output bitmap (+ device origin), memoized so a point-eval consumer that reads a
    /// non-point-evaluable input (a blur/filter/realized-transform) bakes it once, not per pixel.
    /// Cleared on any property/input change. With it the passes its realization drew below the output ([`PASS_WRITES`]),
    /// which a draw reading the memo draws again.
    realized: Option<((u64, u32, Option<[i32; 4]>), Option<[i32; 4]>, Rc<(Bitmap, i32, i32)>, Vec<PassWrite>)>,
    /// Lazily-realized FLOAT output of a pixel-shader FILTER read as a linked intermediate (R11 effect-
    /// shader linking): a filter feeding a point-wise consumer keeps the shader's f32 precision in-
    /// register (no 8-bit store), so its eval-intermediate is realized at R32 float even at an 8bpc
    /// buffer precision. Separate memo from `realized` (the 8bpc output-node store). Cleared with it.
    realized_f: Option<Rc<(Bitmap, i32, i32)>>,
    /// The draw viewport an unbounded `realized_f` was realized over ([`Effect::realized_f_at`]).
    realized_f_vp: Option<[i32; 4]>,
    /// Memoized `bounds()` tagged with the [`BOUNDS_EPOCH`] it was computed at: the filter arm realizes
    /// the whole output to measure it, and the planner calls `bounds()` on every node every draw, so
    /// without this each measure re-bakes the chain. Any `set_input`/`set_value` on any effect bumps the
    /// epoch, so a stale entry (on this effect or anything upstream of it) is never returned. [perf]
    bounds_cache: std::cell::Cell<Option<(u64, Rect)>>,
    /// A Composite's [`Effect::out_precision`] for this batch and these inputs ([`Effect::composite_precision`]): its eval
    /// asks per pixel, and an unknown context precision walks the whole input graph. [perf]
    comp_prec: std::cell::Cell<Option<(u64, u64, u32, u32)>>,
    /// `D2D1_PROPERTY_PRECISION` (`D2D1_BUFFER_PRECISION`) set on this effect. `None` ⇒ the context's (or
    /// inherited) precision; otherwise this effect's output precision outright, above or below the context.
    precision: Option<u32>,
    /// `D2D1_PROPERTY_CACHED`: Direct2D keeps this effect's output in a texture of its own, realized over its whole
    /// output bounds at its precision, and draws from that.
    cached: bool,
    /// The governing context bufferPrecision for the current render, pushed in by the drawing
    /// DeviceContext (`set_render_precision`) before each realize — per device context, not a
    /// thread-local, so interleaved contexts on one thread don't leak precision into each other.
    render_precision: u32,
    /// The precision an effect with no inputs takes under an UNKNOWN context (`render_precision` 0): the
    /// drawing target's (a Flood → Crop → Blur on a Float32 target with no bufferPrecision renders in float
    /// natively; 8bpc on a BGRA8 target).
    render_fallback: u32,
    /// `ColorManagement`'s colour transform (`kind == ColorManagement`); `None` = identity passthrough
    /// (unset contexts, or a SIMPLE-profile pair native fails to realise).
    cms: Option<crate::color_context::ColorTransform>,
    /// `Vignette`'s mesh for the last input rect + properties (key: rect, colour, transition, strength bits).
    vignette: RefCell<Option<([i32; 10], Rc<builtin::color::Vignette>)>>,
    /// The DPI stage built for this filter ([`Effect::dpi_filter_stage`]), keyed by the DIP scale; cleared when this
    /// effect's properties or inputs change.
    staged: RefCell<Option<(u32, Effect)>>,
    /// `HdrToneMap`'s per-instance tone-map (matrices + anchors) for the last property set (key: the
    /// three property bits). Built once, not rebuilt per pixel.
    hdr: RefCell<Option<([i32; 3], Rc<builtin::color::HdrToneMap>)>>,
    /// Histogram's `HistogramOutput`, cached at the last drawn+flushed render (`None` until the
    /// effect is first drawn). `GetValue` returns `E_INVALIDARG` while `None`, else this value — and
    /// it holds across property/input changes (native returns the stale last-rendered histogram until
    /// the effect is drawn again, not `E_INVALIDARG`).
    histogram: Option<Vec<f32>>,
    /// Where Direct2D's intermediate allocator puts this blur's intermediates for the current draw
    /// ([`plan::apply`]); the origin when its graph has no plan.
    place: builtin::filters_hp::BlurPlace,
    /// The precision this effect's output is stored at when the last draw's plan gives it an intermediate of its
    /// own ([`plan::stages`]): its consumers read it from there. `None` when it is linked into its consumer.
    store: Option<u32>,
}

/// `ID2D1Effect`. The output is the effect itself (`GetOutput` returns `this` in managed), so an
/// `Effect` is used directly as a `DrawImage` image or as another effect's input. Cheap to clone.
#[derive(Clone)]
pub struct Effect(Rc<RefCell<Data>>);


/// A process-global monotonic counter bumped by every `set_input`/`set_value`; a
/// [`Data::bounds_cache`] entry is valid only while it carries the current value, so one bump
/// invalidates every effect's cached bounds at once (the cheap way to drop a downstream cache when
/// anything upstream changes). Atomic, not thread-local: device contexts can live on different threads,
/// and a mutation on any of them must be seen by a read on any other. `Relaxed` suffices — it is a bare
/// version tag, and a given effect's `Rc`-held cache is only ever read and written on one thread, so
/// that thread's bump happens-before its own read in program order. [perf]
static BOUNDS_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn bump_bounds_epoch() {
    BOUNDS_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Bumped at BeginDraw, EndDraw and Flush, so a realize memo ([`Effect::realized`]) holds within one batch only.
static BATCH_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) fn new_batch() {
    BATCH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

impl Effect {
    fn new_in(kind: Kind, dpi: (f32, f32)) -> Self {
        Effect(Rc::new(RefCell::new(Data { kind, props: BTreeMap::new(), inputs: Vec::new(), dpi, lut: None, custom: None, realized: None, realized_f: None, realized_f_vp: None, bounds_cache: std::cell::Cell::new(None), comp_prec: std::cell::Cell::new(None), precision: None, cached: false, render_precision: 1, render_fallback: 1, cms: None, histogram: None, vignette: RefCell::new(None), staged: RefCell::new(None), hdr: RefCell::new(None), place: Default::default(), store: None })))
    }

    /// `ColorManagement`: set its colour transform (built from the source/destination colour contexts
    /// and alpha mode). `None` = identity (a SIMPLE-profile pair native fails to realise; the caller
    /// latches that separately). The transform evaluates in f32 so the pull graph keeps the context
    /// (float, for scRGB) precision until the single output quantise.
    pub fn set_cms(&self, t: Option<crate::color_context::ColorTransform>) {
        self.0.borrow_mut().cms = t;
    }

    /// `SetInput(index, image)`: bind an input, growing the input list as needed.
    pub fn set_input(&self, index: u32, input: Input) {
        let mut d = self.0.borrow_mut();
        *d.staged.get_mut() = None;
        if index as usize >= d.inputs.len() {
            // Pad with a repeat of the first input is never needed by the scenes; grow with clones of
            // the new input so indices stay contiguous.
            d.inputs.resize(index as usize + 1, input.clone());
        }
        d.inputs[index as usize] = input;
        d.realized = None; // graph/input changed: drop the realize memo
        bump_bounds_epoch();
    }

    /// The minimum number of effect inputs this node's realize/eval will index. Generators take none;
    /// the two-input effects index input 1 (Blend/Arithmetic/CrossFade/YCbCr/DisplacementMap, and the
    /// AlphaMask colour op); every other built-in indexes input 0 (including Composite, which reads
    /// `inputs[0]` then folds the rest). A custom effect requires the inputs its transform graph
    /// actually references ([`custom::CustomState::referenced_input_count`]) — NOT the declared schema
    /// input count: a self-contained custom graph (a nested Flood generator, or a node fed by internal
    /// nodes) references none and renders with no external input, while a graph wiring an effect input
    /// needs it bound (native latches E_INVALIDARG for a referenced-but-unset input). `graph_valid`
    /// also recurses into any effect bound as an input, so a built-in missing an input is caught too.
    fn required_inputs(&self) -> usize {
        let d = self.0.borrow();
        match d.kind {
            Kind::Flood | Kind::Turbulence => 0,
            Kind::Custom => d.custom.as_ref().map_or(0, |c| c.referenced_input_count() as usize),
            Kind::Blend | Kind::Arithmetic | Kind::CrossFade | Kind::YCbCr | Kind::DisplacementMap => 2,
            Kind::Color(ColorOp::AlphaMask) => 2,
            _ => 1,
        }
    }

    /// The effect's DECLARED input count — what `ID2D1Effect::GetInputCount` reports on a freshly
    /// created effect (before any `SetInputCount`). Built-ins have a fixed count (generators 0, dual
    /// 2, else 1); a custom effect reports its registered `<Inputs>` count. Unlike [`required_inputs`]
    /// (which is the draw-time *referenced* count), this is the schema count the app queries.
    pub fn initial_input_count(&self) -> u32 {
        let d = self.0.borrow();
        match d.kind {
            Kind::Flood | Kind::Turbulence => 0,
            Kind::Custom => d.custom.as_ref().map_or(1, |c| c.input_count()),
            Kind::Blend | Kind::Arithmetic | Kind::CrossFade | Kind::YCbCr | Kind::DisplacementMap => 2,
            Kind::Color(ColorOp::AlphaMask) => 2,
            _ => 1,
        }
    }

    /// Recursively true when every effect node reachable from here carries at least the inputs its
    /// realize will index ([`Self::required_inputs`]). `DrawImage` checks this BEFORE realizing and
    /// rejects a short/missing-input graph with E_INVALIDARG, so the realize never indexes an input
    /// out of bounds. Deliberately panic-free (no `catch_unwind`): the core is also built for
    /// `wasm32-unknown-unknown`, which is `panic=abort`, so an out-of-bounds index there would kill
    /// the page and diverge from native. The effect graph is a DAG, so the recursion terminates.
    pub(crate) fn graph_valid(&self) -> bool {
        // A blur's NaN standard deviation fails the draw (VM probes of r46 46449's chain: GaussianBlur, Shadow and
        // DirectionalBlur each E_INVALIDARG at the DrawImage, under every border, optimization and DPI; a negative one draws).
        if matches!(self.0.borrow().kind, Kind::GaussianBlur | Kind::Shadow | Kind::DirectionalBlur) && self.get_f32(0, 3.0).is_nan() {
            return false;
        }
        let need = self.required_inputs();
        let inputs = self.0.borrow().inputs.clone();
        if inputs.len() < need {
            return false;
        }
        inputs.iter().all(|inp| match inp {
            Input::Effect(e) => e.graph_valid(),
            Input::Bitmap(_) | Input::List(_) => true,
        })
    }

    /// Drive `PrepareForRender` once per draw on every custom effect reachable from here (native calls
    /// each `ID2D1EffectImpl::PrepareForRender` before realization). A no-op for built-ins and for a
    /// custom effect whose bridge does not override it; the COM bridge uses it to re-push a pixel-shader
    /// constant buffer set after `Initialize`. Called by `draw_image_effect` before realizing. [G2]
    /// The first failure of an author effect's `PrepareForRender` fails the draw (`Err`).
    pub(crate) fn prepare_for_render(&self) -> Result<(), HRESULT> {
        let inputs = {
            let d = self.0.borrow();
            if let Some(c) = d.custom.as_ref() {
                c.prepare_for_render()?;
            }
            d.inputs.clone()
        };
        for inp in &inputs {
            if let Input::Effect(e) = inp {
                e.prepare_for_render()?;
            }
        }
        Ok(())
    }

    // --- custom-effect author-property schema (exposed through the FFI `ID2D1Properties`) ----------
    // A registered custom effect carries its property schema; the FFI facade reads these to answer
    // GetPropertyCount/Name/Index/Type for it (a built-in uses the facade's own static table). `None`
    // on every accessor for a non-custom effect. [G2]

    /// Number of author properties, or `None` if this is not a custom effect.
    pub fn custom_property_count(&self) -> Option<u32> {
        self.0.borrow().custom.as_ref().map(|c| c.property_count())
    }
    /// The author property name at `index` (custom effects only).
    pub fn custom_property_name(&self, index: u32) -> Option<String> {
        self.0.borrow().custom.as_ref().and_then(|c| c.property_name(index).map(str::to_owned))
    }
    /// The author property [`PropKind`] at `index` (custom effects only).
    pub fn custom_property_kind(&self, index: u32) -> Option<PropKind> {
        self.0.borrow().custom.as_ref().and_then(|c| c.property_kind(index))
    }
    /// The author property index for `name` (custom effects only).
    pub fn custom_property_index(&self, name: &str) -> Option<u32> {
        self.0.borrow().custom.as_ref().and_then(|c| c.property_index(name))
    }

    /// Deliver a `SetValue` for custom author property `name` to its binding setter (the raw value
    /// bytes). No-op for a non-custom effect or an unbound property. [G2]
    pub fn set_bound_value(&self, name: &str, data: &[u8]) {
        if let Some(c) = self.0.borrow().custom.as_ref() {
            c.set_bound_value(name, data);
        }
    }

    /// The drop-in calls this when it draws an effect's output image. For Histogram it caches the
    /// `HistogramOutput` computed from the current input/properties (native fills it at draw+flush),
    /// so a later read returns that value — and keeps returning it, stale, across later property
    /// changes until the effect is drawn again. A no-op for every other effect.
    pub fn mark_drawn(&self) {
        if self.0.borrow().kind == Kind::Histogram {
            let h = self.histogram_output();
            self.0.borrow_mut().histogram = Some(h);
        }
    }

    /// The cached `HistogramOutput` (`None` until the effect is drawn); see [`Data::histogram`].
    pub fn histogram_cached(&self) -> Option<Vec<f32>> {
        self.0.borrow().histogram.clone()
    }

    /// `SetValue(index, value)`. System properties (high bit, e.g. `PRECISION`) are accepted and
    /// ignored — the graph runs in f32, so precision has no pixel effect (R10/R11). A value whose type
    /// does not match the slot is rejected `E_INVALIDARG`; out-of-range numerics are left to the
    /// effect to clamp in `eval`.
    pub fn set_value(&self, index: u32, value: Prop) -> Result<(), HRESULT> {
        *self.0.borrow().staged.borrow_mut() = None;
        if index & 0x8000_0000 != 0 {
            // D2D1_PROPERTY_PRECISION (0x80000007) feeds the precision rule; other system properties
            // (CLSID/DISPLAYNAME/…) have no pixel effect and are accepted-and-ignored.
            if index == 0x8000_0007 {
                let p = match value {
                    Prop::U32(p) => p,
                    Prop::I32(p) => p as u32,
                    _ => return Err(E_INVALIDARG),
                };
                let mut d = self.0.borrow_mut();
                d.precision = if p == 0 { None } else { Some(p) }; // 0 = UNKNOWN ⇒ no override
                d.realized = None;
            }
            // D2D1_PROPERTY_CACHED (0x80000006).
            if index == 0x8000_0006 {
                let c = match value {
                    Prop::Bool(b) => b,
                    Prop::U32(v) => v != 0,
                    _ => return Err(E_INVALIDARG),
                };
                let mut d = self.0.borrow_mut();
                d.cached = c;
                d.realized = None;
            }
            return Ok(());
        }
        self.0.borrow_mut().realized = None; // property change invalidates the realize memo
        bump_bounds_epoch();
        // A custom effect validates against its XML schema, then rebuilds its transform graph.
        if self.0.borrow().kind == Kind::Custom {
            self.0.borrow().custom.as_ref().unwrap().validate(index, &value)?;
            self.0.borrow_mut().props.insert(index, value);
            return self.rebuild_custom();
        }
        if !self.type_ok(index, &value) {
            return Err(E_INVALIDARG);
        }
        // Direct2D rejects an enum property value outside its declared range with E_INVALIDARG rather than
        // clamping it. (Turbulence's Size/BaseFrequency/NumOctaves clamp, so they need no gate.)
        if let (Some((lo, hi)), Prop::U32(v)) = (enum_range(self.0.borrow().kind, index), &value) {
            if !(lo..=hi).contains(v) {
                return Err(E_INVALIDARG);
            }
        }
        // Composite's Mode takes a D2D1_COMPOSITE_MODE, SOURCE_OVER..MASK_INVERT; past it SetValue fails (r27).
        if let (Kind::Composite, 0, Prop::U32(v)) = (self.0.borrow().kind, index, &value) {
            if *v > 12 {
                return Err(E_INVALIDARG);
            }
        }
        // Scale's Scale holds each axis at 0.01 or more: Direct2D's setter stores fmax(0.01, v), so a zero, negative or NaN
        // axis scales by 0.01 (VM DDI of r27 32203's Scale(0, 1): its 2D affine draw's vertex constants adj (1, 0.01), det
        // 0.01; its ANISOTROPIC sample of the input's mips at ratio 16 and LOD log2(100/16)).
        let value = match (self.0.borrow().kind, index, value) {
            (Kind::Scale, 0, Prop::V2(v)) => Prop::V2(v.map(|c| c.max(0.01))),
            (_, _, v) => v,
        };
        self.0.borrow_mut().props.insert(index, value);
        Ok(())
    }

    /// True if `value`'s type matches the slot `index` for this effect's kind (the native property
    /// model rejects a type mismatch with `E_INVALIDARG`).
    fn type_ok(&self, index: u32, value: &Prop) -> bool {
        use Kind::*;
        let kind = self.0.borrow().kind;
        let expect_f32 = matches!(value, Prop::F32(_));
        let expect_v2 = matches!(value, Prop::V2(_));
        let expect_v4 = matches!(value, Prop::V4(_));
        let expect_enum = matches!(value, Prop::U32(_));
        let expect_bool = matches!(value, Prop::Bool(_));
        match (kind, index) {
            // A TableTransfer table needs two entries to interpolate between; a DiscreteTransfer one takes a single
            // entry (VM: a one-entry blue table fails SetValue with E_INVALIDARG for the first only). Either holds at most
            // 2048 (VM: 2048 accepted, 2049, 3826, 4096 and longer fail E_INVALIDARG and leave the table as it was).
            (Color(ColorOp::TableTransfer), 0 | 2 | 4 | 6) => matches!(&value, Prop::Floats(v) if (2..=2048).contains(&v.len())),
            (Color(ColorOp::DiscreteTransfer), 0 | 2 | 4 | 6) => matches!(&value, Prop::Floats(v) if (1..=2048).contains(&v.len())),
            (Crop, 0) | (Tile, 0) | (Flood, 0) => expect_v4,
            (Crop, 1) => expect_enum,
            (Border, 0) | (Border, 1) => expect_enum,
            (Composite, 0) => expect_enum,
            (Affine2D, 0) | (Affine2D, 1) => expect_enum,
            (Affine2D, 2) => matches!(value, Prop::M32(_)),
            (Affine2D, 3) => matches!(value, Prop::F32(_)),
            (ColorMatrix, 0) => matches!(value, Prop::M54(_)),
            (ColorMatrix, 1) => expect_enum,
            (ColorMatrix, 2) => expect_bool,
            // 2C filter family
            (GaussianBlur, 0) => expect_f32,
            (GaussianBlur, 1 | 2) => expect_enum,
            (DirectionalBlur, 0 | 1) => expect_f32,
            (DirectionalBlur, 2 | 3) => expect_enum,
            (Shadow, 0) => expect_f32,
            (Shadow, 1) => expect_v4,
            (Shadow, 2) => expect_enum,
            (ConvolveMatrix, 0 | 7) => expect_v2,
            (ConvolveMatrix, 1 | 2 | 3 | 9) => expect_enum,
            (ConvolveMatrix, 4) => matches!(value, Prop::Floats(_)),
            (ConvolveMatrix, 5 | 6) => expect_f32,
            (ConvolveMatrix, 8 | 10) => expect_bool,
            (Morphology, 0 | 1 | 2) => expect_enum,
            (Sharpen, 0 | 1) => expect_f32,
            (EdgeDetection, 0 | 1) => expect_f32,
            (EdgeDetection, 2 | 4) => expect_enum,
            (EdgeDetection, 3) => expect_bool,
            // Turbulence's registered property types: Offset/Size/BaseFrequency vector2, NumOctaves uint32,
            // Seed **int32** (a scene that passes it as uint32 mismatches and
            // native rejects: fuzz r15 20090/20096/…), Noise enum, Stitchable bool. Size/BaseFrequency/
            // NumOctaves clamp rather than reject, so the only type-reject is Seed.
            (Turbulence, 0 | 1 | 2) => expect_v2,
            (Turbulence, 3 | 5) => expect_enum,
            (Turbulence, 4) => matches!(value, Prop::I32(_)),
            (Turbulence, 6) => expect_bool,
            (Turbulence, _) => false,
            (Emboss, 0 | 1) => expect_f32,
            (DisplacementMap, 0) => expect_f32,
            (DisplacementMap, 1 | 2) => expect_enum,
            (Posterize, 0 | 1 | 2) => expect_enum,
            // The colour family's slots are many and all scene-set with the right type; no conformance
            // scene probes a type mismatch here, so accept (ponytail: per-slot typing if a scene needs it).
            (Color(_), _) => true,
            (GaussianBlur | DirectionalBlur | Shadow | ConvolveMatrix | Morphology | Sharpen | EdgeDetection | Emboss | DisplacementMap | Posterize, _) => false,
            (Crop | Tile | Flood | Border | Composite | Affine2D | ColorMatrix, _) => false, // unknown index for this 2B effect
            // The blend/transform/lighting families' setters store any property; their kernels read
            // the slots they need with defaults (no scene exercises a type-mismatch negative, which
            // would need the v2 `expect_hr` op). `Custom` validates against
            // its XML schema in its own setter path.
            _ => true,
        }
    }

    fn get_f32(&self, index: u32, default: f32) -> f32 {
        match self.0.borrow().props.get(&index) {
            Some(Prop::F32(v)) => *v,
            _ => default,
        }
    }

    /// A blur's standard deviation in effect pixels: the DIP property times [`DIP_SCALE`].
    fn sigma(&self) -> f32 {
        self.get_f32(0, 3.0).max(0.0) * DIP_SCALE.with(|s| s.get())
    }

    /// Whether any node of the graph samples its input's neighbourhood (a blur, convolution, …).
    /// Whether this point-wise graph leaves its bitmap as it is (an identity ColorMatrix, a white Tint, each over
    /// such a graph or the bitmap), which Direct2D then draws itself.
    /// A Border straight over a bitmap: the bitmap and the Border's edge modes.
    pub(crate) fn border_of_bitmap(&self) -> Option<(Rc<Bitmap>, [u32; 2])> {
        let d = self.0.borrow();
        match d.inputs.first() {
            // An alpha-only bitmap collapses too, its texels read as an effect input reads them, (0, 0, 0, a): the JIT of
            // r27 32679's CUBIC Border of an A8 bitmap gathers the alpha bytes themselves under the Border's address modes,
            // its cubic phase taken from the brush plane fitted over a unit triangle (VM g42: 182 tie pixels to 0 as that
            // fill). It is handed to the fill as BGRA, which the fill's own A8 check would refuse (r27 32275). An ignored
            // alpha reads as stored, as an effect input reads it: the texture is the bitmap's own (VM: a 192-dpi IGNORE
            // bitmap's Border drawn MULTI_SAMPLE_LINEAR, axis-aligned and rotated, matches it marked PREMULTIPLIED).
            Some(Input::Bitmap(b)) if d.kind == Kind::Border && d.inputs.len() == 1 => {
                let b = if b.format == DXGI_FORMAT_A8_UNORM {
                    let px = b.premul_bgra.iter().flat_map(|&a| [0, 0, 0, a]).collect();
                    Rc::new(Bitmap { premul_bgra: px, format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, ..(**b).clone() })
                } else if b.alpha == D2D1_ALPHA_MODE_IGNORE { Rc::new(Bitmap { alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, ..(**b).clone() }) } else { b.clone() };
                Some((b, [self.get_u32(0, 0), self.get_u32(1, 0)]))
            }
            // A Border over a Border's output (infinite) leaves it as it is, whatever its own modes (VM: a CLAMP×CLAMP and a
            // MIRROR×WRAP Border over a CLAMP×MIRROR Border of a bitmap draw alike, r27 32852).
            Some(Input::Effect(e)) if d.kind == Kind::Border && d.inputs.len() == 1 => e.border_of_bitmap(),
            _ => None,
        }
    }

    fn passes_through(&self) -> bool {
        let identity = self.is_identity_op();
        let d = self.0.borrow();
        identity && match &d.inputs[..] {
            [Input::Bitmap(_)] => true,
            [Input::Effect(e)] => e.passes_through(),
            _ => false,
        }
    }

    /// The size of the bitmap a graph of nodes that leave their input as it is stands for ([`Self::passes_through`]),
    /// which Direct2D draws in the graph's place.
    pub(crate) fn passthrough_size(&self) -> Option<[i32; 2]> {
        if !self.passes_through() {
            return None;
        }
        let d = self.0.borrow();
        match &d.inputs[..] {
            [Input::Bitmap(b)] => Some([b.width as i32, b.height as i32]),
            [Input::Effect(e)] => e.passthrough_size(),
            _ => None,
        }
    }

    /// What this custom effect asks of each input for a draw asking `need` of it ([`custom::CustomState::input_requests`]).
    pub(super) fn custom_input_requests(&self, need: Rect) -> Option<Vec<Option<Rect>>> {
        let d = self.0.borrow();
        d.custom.as_ref()?.input_requests(&d.inputs, need, d.cached)
    }

    /// Whether `D2D1_PROPERTY_CACHED` is set.
    pub(super) fn is_cached(&self) -> bool {
        self.0.borrow().cached
    }

    /// Whether this node leaves its input as it is, so Direct2D drops it from the graph: an identity ColorMatrix, a
    /// white Tint, an opaque Opacity, or a whole-pixel (or HARD) Crop covering its input.
    pub(super) fn is_identity_op(&self) -> bool {
        let d = self.0.borrow();
        match d.kind {
            Kind::ColorMatrix => self.color_matrix_rows() == core::array::from_fn(|i| if i < 16 && i % 5 == 0 { 1.0 } else { 0.0 }),
            Kind::Color(ColorOp::Tint) => self.get_v4(0, [1.0; 4]) == [1.0; 4],
            // Opacity 1.0 is an identity ColorMatrix (opacity scales alpha), so like the identity ColorMatrix
            // / white Tint arms above it resolves to its input bitmap and is drawn as a plain bitmap.
            Kind::Opacity => self.get_f32(0, 1.0) == 1.0,
            // A Crop draws no shader of its own when it is HARD or its rect in pixels (clamped to ±2.1e10, so an
            // infinite one too) is whole on every side; one that covers its input then leaves it as it is.
            Kind::Crop => {
                let r = self.rect_v4().map(|v| v.max(-2.1474836e10).min(2.1474836e10));
                let whole = self.get_u32(1, 0) == 1 || r.iter().all(|v| v % 1.0 == 0.0);
                let c = self.crop_rect();
                let covers = |b: Rect| c.l <= b.l && c.t <= b.t && c.r >= b.r && c.b >= b.b;
                whole && match d.inputs.first() {
                    Some(Input::Bitmap(b)) => covers(Rect { l: 0, t: 0, r: b.width as i32, b: b.height as i32 }),
                    Some(Input::Effect(e)) => covers(e.bounds()),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether a custom shader in this graph asks an infinite rect of a complex input Direct2D would have to realize
    /// unbounded: an intermediate with infinite bounds, or a Border folded over a bitmap with a WRAP or MIRROR edge.
    fn infinite_request_too_large(&self) -> bool {
        let d = self.0.borrow();
        (d.kind == Kind::Custom && d.custom.as_ref().is_some_and(|c| c.infinite_request_too_large(&d.inputs)))
            || d.inputs.iter().any(|i| matches!(i, Input::Effect(e) if e.infinite_request_too_large()))
    }

    /// A CUBIC 3D or perspective transform: its quad is drawn into an atlas framed at the request of the draw reading it, its
    /// output its quad's rect.
    fn request_framed(&self) -> bool {
        matches!(self.0.borrow().kind, Kind::Transform3D | Kind::Perspective3D) && self.get_u32(0, 1) == 2 && self.render_m44().is_some()
    }

    fn has_filter(&self) -> bool {
        let d = self.0.borrow();
        // A blur of zero radius has no blur pass: a zero-radius Shadow is its colour matrix alone, drawn as any point-wise
        // graph (VM: a σ-0 Shadow drawn LINEAR at (10.2, 13.26) samples its atlas at (1, 1) with a transparent apron, not
        // as a DrawBitmap with an antialiased edge; r27 32853).
        let blur0 = matches!(d.kind, Kind::GaussianBlur | Kind::Shadow | Kind::DirectionalBlur) && self.sigma() <= 0.0;
        // A Sharpen takes no fractional origin into its pass either: native renders it at whole pixels and samples it from its
        // atlas as a point-wise graph (VM g62/g63: a 6x2 bitmap's Sharpen drawn NEAREST at (14.55, 43.51) misses the row and
        // column we spilled into, its draws then those at the whole offset).
        (d.kind.is_filter() && !blur0 && d.kind != Kind::Sharpen) || d.inputs.iter().any(|i| matches!(i, Input::Effect(e) if e.has_filter()))
    }

    /// Whether the graph can draw in device-pixel space: only bitmap inputs (whose pixels are the
    /// effect's, without DPI compensation) and effects with no DIP-valued property besides a blur's σ and a Scale's
    /// centre point (both scaled by `DIP_SCALE`).
    fn pixel_space_ok(&self) -> bool {
        let d = self.0.borrow();
        (matches!(d.kind, Kind::Flood | Kind::Composite | Kind::ColorMatrix | Kind::GaussianBlur | Kind::DirectionalBlur
            | Kind::Shadow | Kind::Posterize | Kind::Color(_) | Kind::OpacityMetadata | Kind::Blend | Kind::Arithmetic
            | Kind::CrossFade | Kind::Opacity | Kind::Border | Kind::Emboss | Kind::Scale | Kind::Crop | Kind::Tile | Kind::Affine2D | Kind::Straighten
            | Kind::Sharpen | Kind::EdgeDetection | Kind::HighlightsShadows | Kind::ConvolveMatrix | Kind::DisplacementMap)
            || is_lighting(d.kind) || self.transform3d_affine().is_some()
            // A 3D transform or perspective draws in device pixels too, its matrix conjugated by the DPI scale (VM probes of
            // r46 46180's perspective of a bitmap at 72 dpi: 449 px to 352, maxd 203 to 13; of r46 46028's perspective of a
            // WRAP x MIRROR Border at 120 dpi, which reads the Border under its request mapped back, [`projective_need`]).
            || matches!(d.kind, Kind::Transform3D | Kind::Perspective3D))
            && d.inputs.iter().all(|i| match i { Input::Bitmap(_) | Input::List(_) => true, Input::Effect(e) => e.pixel_space_ok() })
    }
    /// Whether the graph has a DIP-valued property that DIP_SCALE converts (a blur's σ, a Scale's centre, the lighting
    /// and Emboss DPI stage).
    fn dip_valued(&self) -> bool {
        let d = self.0.borrow();
        matches!(d.kind, Kind::GaussianBlur | Kind::DirectionalBlur | Kind::Shadow | Kind::Emboss | Kind::Scale | Kind::Affine2D | Kind::Transform3D | Kind::Sharpen | Kind::EdgeDetection | Kind::HighlightsShadows | Kind::ConvolveMatrix) || is_lighting(d.kind)
            || d.inputs.iter().any(|i| matches!(i, Input::Effect(e) if e.dip_valued()))
    }
    /// Whether [`bounds`](Self::bounds) is Direct2D's own rect for the whole graph: Scale, DPI and the 3D
    /// transforms report an infinite stand-in.
    fn bounds_exact(&self) -> bool {
        let d = self.0.borrow();
        !matches!(d.kind, Kind::Scale | Kind::Dpi | Kind::Transform3D | Kind::Perspective3D)
            && d.inputs.iter().all(|i| match i { Input::Effect(e) => e.bounds_exact(), _ => true })
    }
    fn get_bool(&self, index: u32, default: bool) -> bool {
        match self.0.borrow().props.get(&index) {
            Some(Prop::Bool(v)) => *v,
            _ => default,
        }
    }
    fn get_v2(&self, index: u32, default: [f32; 2]) -> [f32; 2] {
        match self.0.borrow().props.get(&index) {
            Some(Prop::V2(v)) => *v,
            _ => default,
        }
    }
    fn get_v3(&self, index: u32, default: [f32; 3]) -> [f32; 3] {
        match self.0.borrow().props.get(&index) {
            Some(Prop::V3(v)) => *v,
            _ => default,
        }
    }

    fn get_u32(&self, index: u32, default: u32) -> u32 {
        match self.0.borrow().props.get(&index) {
            Some(Prop::U32(v)) => *v,
            _ => default,
        }
    }
    fn get_v4(&self, index: u32, default: [f32; 4]) -> [f32; 4] {
        match self.0.borrow().props.get(&index) {
            Some(Prop::V4(v)) => *v,
            _ => default,
        }
    }
    fn get_i32(&self, index: u32, default: i32) -> i32 {
        match self.0.borrow().props.get(&index) {
            Some(Prop::I32(v)) => *v,
            _ => default,
        }
    }
    fn get_m44(&self, index: u32, default: [f32; 16]) -> [f32; 16] {
        match self.0.borrow().props.get(&index) {
            Some(Prop::M44(v)) => *v,
            _ => default,
        }
    }
    /// A float-array property (a ConvolveMatrix kernel, a transfer table), or `default`.
    fn get_floats(&self, index: u32, default: &[f32]) -> Rc<[f32]> {
        match self.0.borrow().props.get(&index) {
            Some(Prop::Floats(v)) => v.clone(),
            _ => Rc::from(default),
        }
    }

    /// This effect's output-buffer precision (Direct2D's rule, verified on WARP): `D2D1_PROPERTY_PRECISION` when set,
    /// raising or lowering it (a 32bpc property over an 8bpc input and an 8bpc or unset context stores float;
    /// an 8bpc one under a Float32 context stores UNORM8), else the render context's bufferPrecision. SetOutputBuffer
    /// does not change it, and an input's precision does not once the context sets one; an UNKNOWN (unset)
    /// context takes the highest precision among the inputs (a float bitmap blurs in float, `precision-05`).
    /// [`Effect::out_precision`], memoized for a Composite's per-pixel eval (`d` is this effect's borrowed data).
    fn composite_precision(&self, d: &Data) -> u32 {
        let key = (BOUNDS_EPOCH.load(std::sync::atomic::Ordering::Relaxed), BATCH_EPOCH.load(std::sync::atomic::Ordering::Relaxed), d.render_precision);
        match d.comp_prec.get() {
            Some((b, e, r, p)) if (b, e, r) == key => p,
            _ => {
                let p = self.out_precision();
                d.comp_prec.set(Some((key.0, key.1, key.2, p)));
                p
            }
        }
    }

    pub(super) fn out_precision(&self) -> u32 {
        let d = self.0.borrow();
        let ctx = match d.render_precision {
            0 => d.inputs.iter().map(input_precision).max_by_key(|&p| prec_rank(p)).unwrap_or(d.render_fallback),
            p => p,
        };
        d.precision.unwrap_or(ctx)
    }

    /// The output precision when it is above 8bpc (16/32-bit float, 16-bit UNORM): native then keeps this
    /// effect's realized output and the filter family's intermediates at it ([`builtin::filters_hp`]).
    /// `None` at 8bpc, where every path is the UNORM8 one the 8bpc oracle pins.
    /// Whether this effect is the one a float-target draw writes from (its last pass renders into the float target itself).
    fn float_drawn(&self) -> bool {
        FLOAT_DRAWN.with(|c| c.get()) == Rc::as_ptr(&self.0) as *const () as usize
    }

    fn hp(&self) -> Option<u32> {
        let p = self.out_precision();
        // At 8bpc sRGB a blur's passes store sRGB texels and read them decoded, which only the float path's stores
        // model (VM DDI of r30 42735's HARD σ1.5 blur brush at precision 2: every pass's atlas B8G8R8A8_UNORM_SRGB;
        // 55 px to 0). A Shadow drawn by DrawImage does too (VM DDI of r30 42066's σ0.5 Shadow at precision 2: its X pass,
        // the colour linked in, stores B8G8R8A8_UNORM_SRGB, which the Y pass reads); realized for an image brush it keeps
        // the 8-bit path, which is exact there (r30 42266's NEAREST Shadow brushes at 72 dpi). So does a ColorMatrix drawn by
        // DrawImage (VM DDI of r30 42295 at precision 2: its pass B8G8R8A8_UNORM_SRGB, each texel its output stored sRGB), and
        // one realized for an image brush (VM DDI of r30 42016's HIGH_QUALITY_CUBIC ColorMatrix brush at precision 2: its pass
        // and the prescale after it both B8G8R8A8_UNORM_SRGB).
        // ponytail: the other effects keep the 8-bit path at 8bpc sRGB; move them when one shows the same store.
        let kind = self.0.borrow().kind;
        let srgb_float = matches!(kind, Kind::GaussianBlur | Kind::ColorMatrix) || (kind == Kind::Shadow && BRUSH_RT.with(|c| c.get()).is_none());
        (prec_rank(p) > 1 || (p == 2 && srgb_float)).then_some(p)
    }

    /// Push the drawing device context's bufferPrecision into this effect and, recursively, every effect
    /// feeding it — so the realize quantizes each shader input at the context that is drawing it (per
    /// context, re-applied each draw). Called by `draw_image_effect` before realizing.
    pub(super) fn set_render_precision(&self, p: u32, fallback: u32) {
        {
            let mut d = self.0.borrow_mut();
            if d.render_precision != p || d.render_fallback != fallback {
                d.realized = None; // realized at another context's precision
                d.realized_f = None;
            }
            d.render_precision = p;
            d.render_fallback = fallback;
        }
        // Re-apply down the whole input graph every draw (small DAGs) so an interleaved draw by another
        // context always re-establishes its own precision, even on a shared sub-effect.
        let inputs = self.0.borrow().inputs.clone();
        for inp in &inputs {
            if let Input::Effect(e) = inp {
                e.set_render_precision(p, fallback);
            }
        }
    }

    // --- rectangle mapping (R1) ---------------------------------------------------------------

    /// This node's output rect (forward `MapInputRectsToOutputRect`). Infinite for the generators and
    /// extenders; the scenes always crop/composite them back to a finite rect before realising.
    fn bounds(&self) -> Rect {
        if LOCAL_RECTS.with(|f| f.get()) {
            return self.bounds_uncached();
        }
        let epoch = BOUNDS_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if let Some((e, b)) = self.0.borrow().bounds_cache.get() {
            if e == epoch {
                return b;
            }
        }
        let b = self.bounds_uncached();
        self.0.borrow().bounds_cache.set(Some((epoch, b)));
        b
    }
    fn bounds_uncached(&self) -> Rect {
        if let Some(g) = self.lighting_stage() {
            return g.bounds();
        }
        if let Some(g) = self.dpi_filter_stage() {
            return g.bounds();
        }
        let d = self.0.borrow();
        use Kind::*;
        match d.kind {
            Color(_) | ColorManagement | OpacityMetadata | YCbCr | HighlightsShadows => input_bounds(&d.inputs[0]), // 1:1 on input 0 (OpacityMetadata/HighlightsShadows pass through; YCbCr output = Y plane)
            BitmapSource => self.bitmapsource_bounds(),
            Histogram => Rect { l: 0, t: 0, r: 0, b: 0 }, // a measurement sink: empty image output
            Flood | Tile => INF,
            // A NaN angle draws nothing (VM probe: a DirectionalBlur of a bitmap at angle NaN, S_OK and the target untouched).
            DirectionalBlur if self.get_f32(1, 0.0).is_nan() => Rect { l: 0, t: 0, r: 0, b: 0 },
            // A Border extends its input over the plane, an empty input to nothing.
            Border => match d.inputs.first().map(input_bounds) {
                Some(i) if i.l >= i.r || i.t >= i.b => Rect { l: 0, t: 0, r: 0, b: 0 },
                _ => INF,
            },
            // Scale/DPI/3D are logically infinite under hard/clamp sampling (and soft is clipped to
            // the target anyway); realize over the draw clip so both borders match native. Their local rect is d2d1's.
            // An empty one is empty for rendering too, a point far off the target as Direct2D's (r46 46954: a 3D transform
            // with infinite matrix entries, its rect collapsed to −2^30 on every side, under a HighlightsShadows drawn DEST_IN,
            // which then clears the whole target).
            Scale | Dpi | Transform3D | Perspective3D => match self.matrix_output_bounds() {
                Some(Some(r)) if LOCAL_RECTS.with(|f| f.get()) => r,
                Some(Some(r)) if r.l >= r.r || r.t >= r.b => Rect { l: -(1 << 30), t: -(1 << 30), r: -(1 << 30), b: -(1 << 30) },
                // A SOFT 3D transform's output is Direct2D's rect for it, transparent past it: what reads it, and a composite
                // of that, sees the rect (r47 47621: a SOURCE_COPY DrawImage of a Blend over Morphologies of a 3D transform).
                // ponytail: a HARD one renders its clamped plane past its rect where a draw asks (r46 46180, 46347); it stays
                // unbounded until that request is modelled.
                Some(Some(r)) if matches!(d.kind, Transform3D | Perspective3D) && self.get_u32(1, 0) == 0 => r,
                Some(Some(r)) if self.request_framed() => r,
                _ => INF,
            },
            Crop => {
                let c = self.crop_rect();
                let r = input_bounds(&d.inputs[0]).intersect(c);
                // Direct2D's rect intersection empties to all zeros, which an effect after it grows from the origin (r47 47475: a crop
                // missing its bitmap, then dilated 17 tall; r46 46341: a Shadow of a crop missing a Scale's rect, lit by a
                // DistantSpecular, drawn over the origin ± 19 px). An input our renderer keeps unbounded (a Scale, DPI or 3D
                // transform) is judged by Direct2D's own rect for it.
                let own = match &d.inputs[0] { Input::Effect(e) => e.matrix_output_bounds().flatten().map(|b| b.intersect(c)), _ => None };
                if [Some(r), own].into_iter().flatten().any(|r| r.l >= r.r || r.t >= r.b) { Rect { l: 0, t: 0, r: 0, b: 0 } } else { r }
            }
            // Native SOURCE_OUT keeps the last source bounds; unioning an infinite destination shifts the sampler DDA.
            Composite if self.get_u32(0, 0) == 4 => d.inputs.last().map(input_bounds).unwrap_or(INF),
            Composite | Blend | Arithmetic | CrossFade => {
                d.inputs.iter().map(input_bounds).reduce(Rect::union).unwrap_or(INF)
            }
            Opacity | ColorMatrix | LookupTable3D => input_bounds(&d.inputs[0]),
            // A lighting effect lights only where its input holds content ([`Effect::content_bounds`]).
            PointDiffuse | DistantDiffuse | SpotDiffuse | PointSpecular | DistantSpecular | SpotSpecular => input_content_bounds(&d.inputs[0]),
            Atlas => {
                let r = self.get_v4(0, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]).map(|v| v.round() as i32);
                Rect { l: 0, t: 0, r: r[2] - r[0], b: r[3] - r[1] }
            }
            Turbulence => {
                let o = self.get_v2(0, [0.0, 0.0]);
                let s = self.get_v2(1, [0.0, 0.0]);
                Rect { l: o[0].round() as i32, t: o[1].round() as i32, r: (o[0] + s[0]).round() as i32, b: (o[1] + s[1]).round() as i32 }
            }
            Custom => d.custom.as_ref().unwrap().bounds(&d.inputs),
            Affine2D | Straighten => self.affine_output_bounds(input_bounds(&d.inputs[0])),
            // A HARD blur's output covers its input's rect, whatever part of it a draw asks for (and so realizes).
            GaussianBlur if self.get_u32(2, 0) == 1 => input_bounds(&d.inputs[0]),
            // A Sharpen's output rect is its input's, so a bounds query need not realize it (which would bake its input graph
            // whole before a draw's need reaches it).
            Sharpen => input_bounds(&d.inputs[0]),
            // A ConvolveMatrix seeded with a Flood is unbounded ([`Self::convolve_flood`]).
            ConvolveMatrix if self.convolve_flood().is_some() => INF,
            // d2d1's rect for a Morphology: an x pass then a y pass, each kernel k px (its size scaled by the DPI, rounded,
            // at least 1) with half h = k / 2 and e = 1 for an even k. A dilation moves the near side by e - h and the far
            // side by h, an erosion by h and e - h. ponytail: the local rect only; our rendering realizes its own placement.
            Morphology if LOCAL_RECTS.with(|f| f.get()) => {
                let ib = input_bounds(&d.inputs[0]);
                if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX {
                    return INF;
                }
                let k = |v: u32, dpi: f32| match ((v as i32 as f32 * (dpi as f64 / 96.0) as f32) + 0.5) as i32 {
                    0 => 1,
                    n => n,
                };
                let dilate = self.get_u32(0, 0) == 1;
                let sides = |k: i32| {
                    let (h, e) = (k >> 1, i32::from(k & 1 == 0));
                    if dilate { (e - h, h) } else { (h, e - h) }
                };
                let dpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                let ((l, r), (t, b)) = (sides(k(self.get_u32(1, 1), dpi.0)), sides(k(self.get_u32(2, 1), dpi.1)));
                Rect { l: ib.l.saturating_add(l), t: ib.t.saturating_add(t), r: ib.r.saturating_add(r), b: ib.b.saturating_add(b) }
            }
            // The filter family is realised; its output rect is the realised bitmap's placement.
            // ponytail: realises to read the rect (and again to fill it); the native graph caches,
            // but the conformance inputs are tiny — cache in Data if a large-input scene appears.
            GaussianBlur
            | DirectionalBlur
            | Shadow
            | ConvolveMatrix
            | Morphology
            | Sharpen
            | EdgeDetection
            | Emboss
            | DisplacementMap
            | Posterize => {
                // A reach filter over an INFINITE input (Border/Tile/… extend) has infinite output;
                // native defers it and the draw clips to the target. Realizing it here would allocate
                // the infinite rect (overflow). Return INF; `realize_rect`/`draw_image_effect` clip to
                // the target and the input is realized over [output + reach] (`realize_filter_input`).
                // A local rect query reads the rect rendering realizes: realizing under the query would memoize a
                // realization over the query's rects for the draws. A SOFT DirectionalBlur's is d2d1's node chain.
                // ponytail: σ > 0 at a square DPI over a bounded input; else the realized rect.
                // A SOFT GaussianBlur's or Shadow's is its node chain ([`builtin::filters::soft_local_rect`]).
                // ponytail: σ > 0 over a bounded input; a HARD GaussianBlur keeps the realized rect.
                if matches!(d.kind, GaussianBlur | Shadow) && LOCAL_RECTS.with(|f| f.get()) && (d.kind == Shadow || self.get_u32(2, 0) == 0) {
                    let dpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                    let v = self.get_f32(0, 3.0).max(0.0);
                    let sigma = ((dpi.0 as f64 / 96.0) as f32) * v;
                    let sigma = if dpi.0 != dpi.1 { sigma.min(((dpi.1 as f64 / 96.0) as f32) * v) } else { sigma };
                    let ib = input_bounds(&d.inputs[0]);
                    if sigma > 0.0 && ib.l != i32::MIN && ib.t != i32::MIN && ib.r != i32::MAX && ib.b != i32::MAX {
                        let [l, t, r, b] = builtin::filters::soft_local_rect(sigma, self.get_u32(if d.kind == Shadow { 2 } else { 1 }, 1), [ib.l, ib.t, ib.r, ib.b]);
                        return Rect { l, t, r, b };
                    }
                }
                if d.kind == DirectionalBlur && LOCAL_RECTS.with(|f| f.get()) && self.get_u32(3, 0) == 0 {
                    let dpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                    let sigma = ((dpi.0 as f64 / 96.0) as f32) * self.get_f32(0, 3.0).max(0.0);
                    let ib = input_bounds(&d.inputs[0]);
                    let bounded = ib.l != i32::MIN && ib.t != i32::MIN && ib.r != i32::MAX && ib.b != i32::MAX;
                    let r = (sigma > 0.0 && dpi.0 == dpi.1 && bounded)
                        .then(|| builtin::filters::directional_local_rect(sigma, self.get_f32(1, 0.0), self.get_u32(2, 1), [ib.l, ib.t, ib.r, ib.b]));
                    if let Some(Some([l, t, r, b])) = r {
                        return Rect { l, t, r, b };
                    }
                }
                if LOCAL_RECTS.with(|f| f.replace(false)) {
                    let b = self.bounds();
                    LOCAL_RECTS.with(|f| f.set(true));
                    return b;
                }
                let ib = input_bounds(&d.inputs[0]);
                // Above 8bpc a SOFT halving blur asked for nothing in particular realizes a full-resolution stand-in, wider or
                // narrower than its passes' output; its rect is that chain's (VM DDI of r30 42383: a σ 3 SPEED blur of a 2x3
                // crop at precision 3, its upscale drawn over [-8, -8, 14, 14], where the stand-in spans the input ± 7).
                let soft = (d.kind == GaussianBlur && self.hp().is_some()).then(|| builtin::filters::soft_out_rect(self.sigma(), self.get_u32(1, 1), [ib.l, ib.t, ib.r, ib.b])).flatten();
                if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX {
                    INF
                } else if let Some([l, t, r, b]) = soft {
                    Rect { l, t, r, b }
                } else {
                    let (bmp, ox, oy) = self.realize_filter(None);
                    Rect { l: ox, t: oy, r: ox + bmp.width as i32, b: oy + bmp.height as i32 }
                }
            }
        }
    }

    /// The Crop/Tile rect property. Crop sorts each axis, so an inverted rect crops the same area (sc203: HARD and SOFT,
    /// either axis or both; r27 32807's [10, 10, 2, 2] crop drawn SOURCE_COPY), and maps it from DIPs to the graph's
    /// pixels as `(dip·dpi)/96` (multiply then divide in f32: +1 ULP for a non-integer edge like 30.7 → 30.70000267;
    /// plan-bcrop2's bottom band).
    fn rect_v4(&self) -> [f32; 4] {
        let r = self.get_v4(0, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]);
        let d = self.0.borrow();
        // A Tile's rect is sorted when set and scaled to pixels when the graph renders, as a Crop's is (d2d1's Tile setter
        // swaps a reversed pair; its render preparation scales the rect by the context DPI and rounds it).
        if !matches!(d.kind, Kind::Crop | Kind::Tile) {
            return r;
        }
        let (dx, dy) = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
        let r = [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])];
        [r[0] * dx / 96.0, r[1] * dy / 96.0, r[2] * dx / 96.0, r[3] * dy / 96.0]
    }

    /// Crop rect → integer pixel rect, round-half-up, as native's Crop prepares it.
    fn crop_rect(&self) -> Rect {
        let r = self.rect_v4();
        let q = |v: f32| (v + 0.5).floor().clamp(-(1 << 30) as f32, (1 << 30) as f32) as i32;
        Rect { l: q(r[0]), t: q(r[1]), r: q(r[2]), b: q(r[3]) }
    }

    /// Whether a HighlightsShadows effect is *active* (any of Highlights/Shadows/Clarity exceeds
    /// FLT_EPSILON) — native then builds its transform graph (`PrepareForRender`), which reads
    /// neighbours (edge + blur mask), so the whole effect bakes to a bitmap rather than point-evaluates.
    fn hs_baked(&self, kind: Kind) -> bool {
        const EPS: f32 = 1.192_092_9e-7; // FLT_EPSILON
        kind == Kind::HighlightsShadows
            && (self.get_f32(0, 0.0).abs() >= EPS
                || self.get_f32(1, 0.0).abs() >= EPS
                || self.get_f32(2, 0.0).abs() >= EPS)
    }

    // --- evaluation (R1–R8, R21) --------------------------------------------------------------

    /// Premultiplied RGBA f32 at integer pixel `(x, y)` (centre `x+0.5, y+0.5`). A non-point-evaluable
    /// kind (blur/filter/realized transform / 2D affine) is baked to a bitmap once (memoized) and
    /// sampled 1:1 — the way native's graph orders it — so a point-eval consumer that reads such an
    /// input (e.g. Shadow → Composite) never reaches an aborting panic.
    fn eval(&self, x: i32, y: i32) -> [f32; 4] {
        let v = self.eval_unstored(x, y);
        let d = self.0.borrow();
        // A CACHED effect's output is the texture it is kept in, at its precision, whoever reads it (VM: a cached box
        // shader drawn into a float target lands on 1/255 steps).
        if d.cached {
            drop(d);
            return quantize_to(self.out_precision(), v);
        }
        // The effect drawn into a float target writes it, through a Border as well (Kind::Border): nothing is stored.
        let float_drawn = FLOAT_DRAWN.with(|c| c.get()) == Rc::as_ptr(&self.0) as *const () as usize;
        match d.store {
            Some(_) if float_drawn => v,
            Some(p) => quantize_to(p, v),
            // A custom shader drawn as its own pass stores its output at its precision before what reads it (VM: a box
            // shader under an Opacity rounds to the byte first, 874 px ±1 otherwise, into a float target too).
            None if d.kind == Kind::Custom && d.custom.as_ref().is_some_and(|c| c.draws_own_pass()) && !float_drawn => {
                drop(d);
                quantize_to(self.out_precision(), v)
            }
            None => v,
        }
    }

    /// [`Effect::eval`] before the store of this effect's own intermediate.
    fn eval_unstored(&self, x: i32, y: i32) -> [f32; 4] {
        if let Some(r) = self.upscale_linked() {
            return bitmap_texel(&r.0, x - r.1, y - r.2);
        }
        // A DPI-staged filter realizes top-down through its stage, each 2D affine mapping its need into its input's
        // space ([`Self::realize_rect_clipped`]), not point by point from the outer viewport.
        if self.dpi_filter_stage().is_some() {
            let r = self.realized_at(x, y);
            return bitmap_texel(&r.0, x - r.1, y - r.2);
        }
        let kind = self.0.borrow().kind;
        // A pixel-shader FILTER feeding this point-wise eval is a LINKED intermediate: read its float
        // output (no 8-bit store), so the chain stays f32 and quantizes once at the output node (R11).
        // At an already-float buffer precision `realized()` is float anyway; this matters at 8bpc.
        // Past its realization a Flood-seeded ConvolveMatrix holds its Flood's value ([`Self::convolve_flood`]).
        let texel = |r: &(Bitmap, i32, i32)| {
            let (lx, ly) = (x - r.1, y - r.2);
            let past = lx < 0 || ly < 0 || lx >= r.0.width as i32 || ly >= r.0.height as i32;
            past.then(|| self.convolve_flood()).flatten().map_or_else(|| bitmap_texel(&r.0, lx, ly), |c| [c; 4])
        };
        // A point-wise effect over a 3D transform links into its pass too, taking its filtered texel unrounded (VM DDI of r47
        // 47621's Invert of a MULTI_SAMPLE_LINEAR Transform3D: one pass onto the target; 111 px ±1 as a stored transform).
        // ponytail: a CUBIC one keeps its stored output (r46 46347's Blend over a CUBIC Transform3D, 18 px to 133 linked); unprobed.
        let linked_3d = matches!(kind, Kind::Transform3D | Kind::Perspective3D) && matches!(self.get_u32(0, 1), 1 | 3 | 4);
        // So does one over a HighlightsShadows, into its tone map ([`builtin::filters::highlights_shadows_px`]; VM probes of r46
        // 46012's Opacity over one, 117 px ±1 stored, and of a GammaTransfer and a DisplacementMap over that).
        if (kind.is_linkable_filter() || linked_3d || self.hs_baked(kind)) && self.hp().is_none() {
            return texel(&self.realized_f_at(x, y));
        }
        if is_realized_transform(kind) || kind.is_filter() || kind == Kind::Affine2D || self.hs_baked(kind) {
            return texel(&self.realized_at(x, y));
        }
        let d = self.0.borrow();
        match d.kind {
            Kind::Flood => {
                // Stored verbatim, no premultiply. At an 8-bit precision the colour reaches the effects it feeds
                // clamped to [0, 1], as an 8-bit intermediate holds it (r27 32893: a Composite over a (2, −1, 0.5,
                // 0.5) Flood composited its −1 green).
                let v = self.get_v4(0, [0.0, 0.0, 0.0, 1.0]);
                if self.hp().is_none() { v.map(|c| c.clamp(0.0, 1.0)) } else { v }
            }
            Kind::Crop => {
                if self.get_u32(1, 0) == 1 {
                    // HARD: integer clip, bit-exact passthrough.
                    if self.crop_rect().contains(x, y) {
                        eval_input(&d.inputs[0], x, y)
                    } else {
                        [0.0; 4]
                    }
                } else {
                    // SOFT: d2d1's crop pixel shader weighs each edge on its own. A pixel whose centre lies within half a
                    // pixel inside the left or top edge, or anywhere past it, keeps 1 less the edge's fraction; one within
                    // half a pixel of the right or bottom edge, or past it, keeps that edge's fraction (`fmod` keeps the
                    // sign). The four weights multiply, top by left, then right, then bottom, so a crop narrower than a
                    // pixel keeps the product of its two edges' weights, not their overlap.
                    let r = self.rect_v4().map(|v| v.clamp(-2.147_483_6e10, 2.147_483_6e10));
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let near = |v: f32| v.ceil().clamp(0.0, 1.0);
                    let w = |n: f32, e: f32| n * e + 1.0;
                    let (l, t) = (w(near((r[0] - px) + 0.5), -(r[0] % 1.0)), w(near((r[1] - py) + 0.5), -(r[1] % 1.0)));
                    let (rr, b) = (w(near((px + 0.5) - r[2]), r[2] % 1.0 - 1.0), w(near((py + 0.5) - r[3]), r[3] % 1.0 - 1.0));
                    let cov = ((t * l) * rr) * b;
                    // It draws only the rect rounded to whole pixels, half up.
                    if !self.crop_rect().contains(x, y) {
                        return [0.0; 4];
                    }
                    eval_input(&d.inputs[0], x, y).map(|c| c * cov)
                }
            }
            Kind::Border => {
                // An input unbounded on an axis (another Border, a Flood, a Tile) has no edge there to
                // extend: that axis passes through (r27 32852).
                let b = input_bounds(&d.inputs[0]);
                let fx = if b.l == i32::MIN || b.r == i32::MAX { x } else { b.l + fold(x - b.l, b.width() as i32, self.get_u32(0, 0)) };
                let fy = if b.t == i32::MIN || b.b == i32::MAX { y } else { b.t + fold(y - b.t, b.height() as i32, self.get_u32(1, 0)) };
                // A Border drawn into a float target is the draw's sampler addressing, not a pass: what it reads is the
                // draw's last pass (VM: a box under a Border keeps its float output, under an Opacity rounds to the byte).
                let me = Rc::as_ptr(&self.0) as *const () as usize;
                // A repeating edge mode reads its input wherever the need folds, so the input realizes over the need folded
                // into it on that axis (d2d1's border transform's request, plan.rs `edge_read`: all of a period the need
                // passes), not over the draw's viewport (VM: r30 42046's WRAP x MIRROR Border of a HARD blur drawn 12 px into
                // its first tile, its WRAP and MIRROR probes; CLAMP was exact as the viewport).
                let modes = [self.get_u32(0, 0), self.get_u32(1, 0)];
                let finite = b.l != i32::MIN && b.t != i32::MIN && b.r != i32::MAX && b.b != i32::MAX;
                let folded = DRAW_VIEWPORT.with(|v| v.get()).filter(|_| finite && modes.iter().any(|m| matches!(m, 1 | 2)) && matches!(&d.inputs[0], Input::Effect(_)))
                    .map(|vp| {
                        let ax = |lo: i32, hi: i32, a: i32, bb: i32, m: u32| if matches!(m, 1 | 2) { plan::edge_read(lo, hi, a, bb, m) } else { (lo, hi) };
                        let (l, r) = ax(vp.l, vp.r, b.l, b.r, modes[0]);
                        let (t, bt) = ax(vp.t, vp.b, b.t, b.b, modes[1]);
                        Rect { l, t, r, b: bt }
                    });
                let prev_vp = folded.map(|r| DRAW_VIEWPORT.with(|v| v.replace(Some(r))));
                let v = match &d.inputs[0] {
                    Input::Effect(e) if FLOAT_DRAWN.with(|c| c.get()) == me => {
                        let prev = FLOAT_DRAWN.with(|c| c.replace(float_root(e)));
                        let v = e.eval(fx, fy);
                        FLOAT_DRAWN.with(|c| c.set(prev));
                        v
                    }
                    inp => eval_input(inp, fx, fy),
                };
                if let Some(vp) = prev_vp {
                    DRAW_VIEWPORT.with(|c| c.set(vp));
                }
                v
            }
            Kind::Tile => {
                let r = self.crop_rect(); // Tile RECT uses the same round-half-up DIP→px
                // An empty tile window tiles nothing (r46 46533: a Tile of (3.97, 4.05, 4.15, 2.97), sorted and rounded to
                // zero width, drawn SOURCE_COPY clears the target natively).
                if r.width() == 0 || r.height() == 0 {
                    return [0.0; 4];
                }
                let sx = tile_coord(x, r.l, r.width() as i32);
                let sy = tile_coord(y, r.t, r.height() as i32);
                // Its input is asked for the tile rect, whatever the draw's viewport: a filter input bakes there, not over the
                // far region the draw shows (r46 46927: a HIGH_QUALITY_CUBIC DrawImage of a Tile of a HighlightsShadows under a
                // rotation, drawn alone, baked the input over its need and sampled nothing; 12288 px to 264).
                let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(r)));
                let c = eval_input(&d.inputs[0], sx, sy);
                DRAW_VIEWPORT.with(|v| v.set(prev));
                c
            }
            Kind::Composite => {
                let mode = self.get_u32(0, 0);
                // Blending two or more inputs, its intermediate holds each step: the first input drawn into it, then each
                // other input blended over what it stores (WARP JIT: a Flood filled as bytes, a bitmap blitted DEST_OVER
                // under them in integer; r27 32893). One input draws nothing of its own, and drawn into a float target the
                // blends land there unstored.
                let into_float = FLOAT_DRAWN.with(|c| c.get()) == Rc::as_ptr(&self.0) as *const () as usize;
                let prec = if d.inputs.len() > 1 && !into_float { self.composite_precision(&d) } else { 5 };
                let mut dst = quantize_to(prec, eval_input(&d.inputs[0], x, y));
                for inp in &d.inputs[1..] {
                    // BOUNDED_SOURCE_COPY copies the source over its own bounds only, keeping the destination past them
                    // (VM: a 16×10 destination under an 11×14 source keeps its own texels beside the source).
                    if mode == 11 && !input_bounds(inp).contains(x, y) {
                        continue;
                    }
                    dst = quantize_to(prec, composite_px(mode, eval_input(inp, x, y), dst));
                }
                dst
            }
            Kind::ColorMatrix => builtin::color::color_matrix_effect(
                eval_input(&d.inputs[0], x, y),
                &self.color_matrix_rows(),
                builtin::color::AlphaMode::from_u32(self.get_u32(1, 1)), // 1 PREMUL (default), 2 STRAIGHT
                matches!(d.props.get(&2), Some(Prop::Bool(true))),
            ),
            Kind::Color(op) => self.eval_color(op, x, y),
            Kind::OpacityMetadata => eval_input(&d.inputs[0], x, y), // metadata-only: passthrough
            Kind::HighlightsShadows => {
                // Active HS bakes via `realize_filter` (the mask needs neighbours); `eval` intercepts
                // it at the top (`hs_baked`). This point path is the inactive pass-through — native
                // builds no graph until a strength exceeds FLT_EPSILON (PrepareForRender).
                eval_input(&d.inputs[0], x, y)
            }
            Kind::BitmapSource => self.eval_bitmapsource(x, y),
            Kind::Histogram => [0.0; 4], // empty image output (the result is HistogramOutput)
            Kind::YCbCr => self.eval_ycbcr(x, y),
            Kind::ColorManagement => {
                // 1:1 colour transform in f32 (pull graph keeps the context float precision until the
                // single output quantise); identity when no transform is set.
                let in0 = eval_input(&d.inputs[0], x, y);
                d.cms.as_ref().map_or(in0, |t| t.apply(in0))
            }
            Kind::Blend => {
                let (dst, src) = (eval_input(&d.inputs[0], x, y), eval_input(&d.inputs[1], x, y));
                // Dissolve (mode 4) reads the scene position for its positional noise (builtin::blend).
                builtin::blend::blend(self.get_u32(0, 0), dst, src, [x as f32 + 0.5, y as f32 + 0.5])
            }
            Kind::Arithmetic => builtin::blend::arithmetic_composite(
                self.get_v4(0, [0.0; 4]),
                self.get_bool(1, false),
                eval_input(&d.inputs[0], x, y),
                eval_input(&d.inputs[1], x, y),
            ),
            Kind::CrossFade => builtin::blend::cross_fade(
                self.get_f32(0, 0.0),
                eval_input(&d.inputs[0], x, y),
                eval_input(&d.inputs[1], x, y),
            ),
            Kind::Opacity => builtin::blend::opacity(self.get_f32(0, 1.0), eval_input(&d.inputs[0], x, y)),
            Kind::LookupTable3D => {
                let lut = self.lut3d();
                lut.sample(eval_input(&d.inputs[0], x, y))
            }
            // A custom effect draws only its output rect: past it, it is transparent however its shader would read
            // there (VM: a sub-texel tap drawn at a fractional offset leaves the row above the image transparent).
            Kind::Custom if !self.bounds().contains(x, y) => [0.0; 4],
            // A CACHED effect renders its whole output into its own texture, not the float target.
            Kind::Custom if d.cached => custom::cached_render(|| d.custom.as_ref().unwrap().eval(&d.inputs, x, y, d.render_precision, false)),
            Kind::Custom => d.custom.as_ref().unwrap().eval(&d.inputs, x, y, d.render_precision, FLOAT_DRAWN.with(|c| c.get()) == Rc::as_ptr(&self.0) as *const () as usize),
            // The non-point-evaluable kinds (2D affine, straighten, realized transforms, filters/blurs)
            // are baked and sampled by the guard above and never reach here; transparent black is the
            // D2D empty result, so this stays graceful rather than panicking on any future kind.
            Kind::Affine2D | Kind::Straighten => [0.0; 4],
            k if is_realized_transform(k) => [0.0; 4],
            _ => [0.0; 4],
        }
    }

    /// YCbCr (BT.601): Y from input 0 (point, full-res), CbCr from input 1 bilinearly upsampled to
    /// the Y resolution, then the conversion pixel shader's arithmetic in its order. The chroma subsampling mode
    /// (4:2:0 / 4:2:2 / 4:4:0 / 4:4:4) is driven entirely by input 1's size relative to input 0, so
    /// one bilinear path covers them all — a half-texel-centred sample `(out+0.5)·in/out − 0.5`,
    /// edge-clamped (verified byte-exact against native 4:2:0 and 4:4:4 WARP captures).
    fn eval_ycbcr(&self, x: i32, y: i32) -> [f32; 4] {
        let d = self.0.borrow();
        let luma = eval_input(&d.inputs[0], x, y)[0];
        let b0 = input_bounds(&d.inputs[0]);
        let b1 = input_bounds(&d.inputs[1]);
        let (ow, oh) = (b0.width() as f32, b0.height() as f32);
        let (iw, ih) = (b1.width() as i32, b1.height() as i32);
        // Output-local position → input-1 texel space; clamp into the texel-centre range.
        let u = (((x - b0.l) as f32 + 0.5) * iw as f32 / ow - 0.5);
        let v = (((y - b0.t) as f32 + 0.5) * ih as f32 / oh - 0.5);
        let c = sample_bilinear(&d.inputs[1], b1, u, v);
        let cb = c[0] - 128.0 / 255.0;
        let cr = c[1] - 128.0 / 255.0;
        let sat = |v: f32| v.clamp(0.0, 1.0);
        let g = sat((cb * -0.34414 + cr * -0.71414) + luma); // dp2 then +Y
        [sat(cr * 1.402 + luma), g, sat(cb * 1.772 + luma), 1.0]
    }

    /// Histogram's `HistogramOutput`: the normalised per-bin counts of input 0 (compute shader
    /// ported as a plain count, which is order-independent). For each input pixel: unpremultiply the
    /// selected channel (ChannelSelect, property 1; the alpha channel 3 uses the raw stored alpha),
    /// `bin = min(floor(channel · NumBins), NumBins−1)`, count, then divide each bin by the pixel
    /// count. NumBins is property 0 (default 256).
    pub fn histogram_output(&self) -> Vec<f32> {
        let num_bins = self.get_u32(0, 256).max(1) as usize;
        let channel = self.get_u32(1, 0).min(3) as usize;
        let d = self.0.borrow();
        let b = input_bounds(&d.inputs[0]);
        let total = (b.width() * b.height()).max(1) as f32;
        let mut counts = vec![0u32; num_bins];
        for y in b.t..b.b {
            for x in b.l..b.r {
                let p = eval_input(&d.inputs[0], x, y);
                let a = p[3];
                let ch = if channel == 3 { a } else if a != 0.0 { p[channel] / a } else { 0.0 };
                let bin = (num_bins as f32 * ch).floor().clamp(0.0, (num_bins - 1) as f32) as usize;
                counts[bin] += 1;
            }
        }
        counts.iter().map(|&c| c as f32 / total).collect()
    }

    /// BitmapSource: the WIC source (bridged as input 0) scaled by the Scale property (property 1,
    /// the half-texel bilinear shared with the chroma upsample) and reoriented by the Orientation
    /// property (property 5, an axis-aligned flip/rotate). Non-linear InterpolationMode is a follow-up.
    fn eval_bitmapsource(&self, x: i32, y: i32) -> [f32; 4] {
        let d = self.0.borrow();
        let scale = self.get_v2(1, [1.0, 1.0]);
        let orient = self.get_u32(5, 1);
        let b = input_bounds(&d.inputs[0]);
        let (sw, sh) = bitmapsource_scaled(b, scale);
        let (sx, sy) = inverse_orient(orient, x, y, sw, sh);
        let u = (sx as f32 + 0.5) / scale[0] - 0.5;
        let v = (sy as f32 + 0.5) / scale[1] - 0.5;
        sample_bilinear_fixed8(&d.inputs[0], b, u, v)
    }

    /// BitmapSource output bounds: the source scaled by Scale, then the Orientation's 90°/270°
    /// rotations swap width and height.
    fn bitmapsource_bounds(&self) -> Rect {
        let scale = self.get_v2(1, [1.0, 1.0]);
        let orient = self.get_u32(5, 1);
        let (sw, sh) = bitmapsource_scaled(input_bounds(&self.0.borrow().inputs[0]), scale);
        let (ow, oh) = if (5..=8).contains(&orient) { (sh, sw) } else { (sw, sh) };
        Rect { l: 0, t: 0, r: ow, b: oh }
    }

    /// Dispatch a 2C colour/transfer effect to its [`builtin::color`] kernel, reading its properties.
    fn eval_color(&self, op: ColorOp, x: i32, y: i32) -> [f32; 4] {
        use builtin::color as fx;
        use ColorOp::*;
        let d = self.0.borrow();
        // A colour effect reading a Sharpen links into its post-scale: that pass samples the Sharpen's 8-bit output and runs
        // the colour shader on the float sample, storing nothing between (VM DDI of r46 46047: the x2 scale back and the
        // HueToRgb in one pass, `sample; div; hsv; mul`). Drawn itself, the post-scale stores its truncated sample.
        // ponytail: Sharpen only; EdgeDetection's and ConvolveMatrix's post-scales link the same way natively, unported
        // until a seed shows it (46535's ConvolveMatrix feeds a pass-through Vignette, its post-scale a plain copy).
        let linked = matches!(&d.inputs[0], Input::Effect(e) if e.links_stage());
        // RgbToHue and HueToRgb sample without trivial sampling, so the pass they head keeps a DirectionalBlur's post-rotation
        // stored: what they read does not link into that post ([`Self::upscale_linked`]; dj8, from d2d1's linking rules and
        // the VM DDI of r47 47071's HueToRgb over a LinearTransfer over a DirectionalBlur).
        let apart = matches!(op, RgbToHue | HueToRgb).then(|| POST_APART.with(|c| c.replace(true)));
        let in0 = match &d.inputs[0] {
            Input::Effect(e) if linked => e.linked_eval(x, y),
            inp => eval_input(inp, x, y),
        };
        if let Some(p) = apart { POST_APART.with(|c| c.set(p)); }
        match op {
            Invert => fx::invert(in0),
            Grayscale => fx::grayscale(in0),
            LuminanceToAlpha => fx::luminance_to_alpha(in0),
            Exposure => fx::exposure(in0, self.get_f32(0, 0.0)),
            Brightness => fx::brightness(in0, self.get_v2(0, [1.0, 1.0]), self.get_v2(1, [0.0, 0.0])),
            Contrast => fx::contrast(in0, self.get_f32(0, 0.0), self.get_bool(1, false)),
            HueRotation => fx::hue_rotation(in0, self.get_f32(0, 0.0)),
            Saturation => fx::saturation(in0, self.get_f32(0, 0.5)),
            Sepia => fx::sepia(in0, self.get_f32(0, 0.5), fx::AlphaMode::from_u32(self.get_u32(1, 1))),
            Tint => fx::tint(in0, self.get_v4(0, [1.0, 1.0, 1.0, 1.0]), self.get_bool(1, false)),
            TemperatureTint => fx::temperature_tint(in0, self.get_f32(0, 0.0), self.get_f32(1, 0.0)),
            GammaTransfer => {
                let ch = std::array::from_fn(|c| fx::GammaChannel {
                    amplitude: self.get_f32(c as u32 * 4, 1.0),
                    exponent: self.get_f32(c as u32 * 4 + 1, 1.0),
                    offset: self.get_f32(c as u32 * 4 + 2, 0.0),
                    disable: self.get_bool(c as u32 * 4 + 3, false),
                });
                fx::gamma_transfer(in0, &ch, self.get_bool(16, false))
            }
            LinearTransfer => {
                let ch = std::array::from_fn(|c| fx::LinearChannel {
                    y_intercept: self.get_f32(c as u32 * 3, 0.0),
                    slope: self.get_f32(c as u32 * 3 + 1, 1.0),
                    disable: self.get_bool(c as u32 * 3 + 2, false),
                });
                fx::linear_transfer(in0, &ch, self.get_bool(12, false))
            }
            // Each channel's table is property 2c (the default [0, 1]), its disable flag 2c + 1 (VM: a 3-entry red table
            // maps an over-range red to its last entry, r27 32888).
            DiscreteTransfer => {
                let t: [Rc<[f32]>; 4] = std::array::from_fn(|c| self.get_floats(c as u32 * 2, &[0.0, 1.0]));
                let dis = std::array::from_fn(|c| self.get_bool(c as u32 * 2 + 1, false));
                fx::discrete_transfer(in0, [&t[0], &t[1], &t[2], &t[3]], dis, self.get_bool(8, false))
            }
            TableTransfer => {
                let t: [Rc<[f32]>; 4] = std::array::from_fn(|c| self.get_floats(c as u32 * 2, &[0.0, 1.0]));
                let dis = std::array::from_fn(|c| self.get_bool(c as u32 * 2 + 1, false));
                fx::table_transfer(in0, [&t[0], &t[1], &t[2], &t[3]], dis, self.get_bool(8, false))
            }
            Premultiply => fx::premultiply_effect(in0),
            UnPremultiply => fx::unpremultiply_effect(in0),
            AlphaMask => fx::alpha_mask(in0, eval_input(&d.inputs[1], x, y)),
            ChromaKey => {
                let (key, tol, inv) = (self.get_v3(0, [0.0, 0.0, 0.0]), self.get_f32(1, 0.1), self.get_bool(2, false));
                if !self.get_bool(3, false) {
                    return fx::chroma_key(in0, key, tol, inv);
                }
                // Feathered, the key pass is stored at the graph's precision and its taps clamp to the input's bounds (VM
                // probes: an opaque bitmap's edge pixels keep their alpha).
                // ponytail: above 8 bits (and at 8bpc sRGB) the taps are plain f32 lerps, unprobed.
                let (p, b) = (self.out_precision(), input_bounds(&d.inputs[0]));
                if x < b.l || x >= b.r || y < b.t || y >= b.b {
                    return [0.0; 4];
                }
                fx::chroma_key_feather(|dx, dy| {
                    let (u, v) = ((x + dx).min(b.r - 1).max(b.l), (y + dy).min(b.b - 1).max(b.t));
                    quantize_to(p, fx::chroma_key(if (u, v) == (x, y) { in0 } else { eval_input(&d.inputs[0], u, v) }, key, tol, inv))
                }, p <= 1)
            }
            WhiteLevel => fx::white_level(in0, self.get_f32(0, 80.0), self.get_f32(1, 80.0)),
            Vignette => {
                // The 9-quad mesh is built once per input rect and property set (a per-pixel rebuild is O(n²)).
                let b = input_bounds(&d.inputs[0]);
                // Over an unbounded input the vignette's edges lie at infinity: the input passes through (VM: r46 46535's
                // Vignette over a Flood-seeded ConvolveMatrix equals the ConvolveMatrix drawn alone, far from its input).
                if b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX {
                    // A Border of a bitmap folds into the vignette's sampler, whose texcoords Direct2D takes from the pass's
                    // frame: the pattern lands anchored at the frame's corner, not the image's origin (VM: r47 47415's Vignette
                    // over a WRAP x MIRROR Border of a 15x10 bitmap drawn CUBIC at (31.68, -3.62), every pixel the Border read
                    // 33 right and 2 up of its own, the request's corner (-33, 2)). An intermediate input sits at that corner.
                    let folded = match &d.inputs[0] { Input::Effect(e) => e.border_of_bitmap(), _ => None };
                    let frame = DRAW_ORIGIN.with(|o| o.get()).or_else(|| DRAW_VIEWPORT.with(|v| v.get()).map(|v| [v.l, v.t]));
                    let Some(o) = frame else { return in0 };
                    // That pass's texcoords are planed over a quad near infinity, which WARP clips to the pass's render
                    // target: they read the pixel itself near the frame and drift far from it ([`vignette_fold_texel`]).
                    // Drawn straight onto the target (a whole placement) the pass's render target is the target itself.
                    let n = DRAW_VIEWPORT.with(|v| v.get()).map_or(512, |v| (v.width().max(v.height())).next_power_of_two().max(512));
                    let root = DIRECT_ROOT.with(|c| c.get()).filter(|(p, _)| *p == Rc::as_ptr(&self.0) as usize);
                    let (o, n) = match root {
                        Some((_, t)) => ([t.l, t.t], [t.width(), t.height()]),
                        None => (o, [n; 2]),
                    };
                    // Any other unbounded input passes through where that quad covers, and nothing is drawn where it does
                    // not (VM: dj8's probe of r46 46535's Vignette over its unbounded ConvolveMatrix drawn NEAREST at a whole
                    // offset onto the target draws nothing).
                    let size = folded.as_ref().map_or([1, 1], |(bm, _)| [bm.width, bm.height]);
                    return match (folded.is_some(), vignette_fold_texel(o, n, size, self.get_f32(1, 0.1), x, y)) {
                        (true, Some(t)) => eval_input(&d.inputs[0], t[0], t[1]),
                        (false, Some(_)) => in0,
                        (_, None) => [0.0; 4],
                    };
                }
                let (color, ts, st) = (self.get_v4(0, [0.0, 0.0, 0.0, 1.0]), self.get_f32(1, 0.1), self.get_f32(2, 0.5));
                // The 9-quad mesh is a pass of its own, which links nothing: an effect input reaches it from an intermediate
                // stored at that effect's precision (VM: r46 46790's Vignette of an RgbToHue drawn NEAREST, 51 px ±1 to 0).
                let in0 = match &d.inputs[0] { Input::Effect(e) => quantize_to(e.out_precision(), in0), _ => in0 };
                let key = [b.l, b.t, b.r, b.b, color[0].to_bits() as i32, color[1].to_bits() as i32, color[2].to_bits() as i32, color[3].to_bits() as i32, ts.to_bits() as i32, st.to_bits() as i32];
                let mut cache = d.vignette.borrow_mut();
                if cache.as_ref().map(|c| c.0) != Some(key) {
                    *cache = Some((key, Rc::new(fx::Vignette::new([b.l, b.t, b.r, b.b], color, ts, st))));
                }
                cache.as_ref().unwrap().1.pixel(x, y, in0)
            }
            HdrToneMap => {
                // The tone-map's matrices and anchors are built from the three properties only, so cache
                // the instance and reuse it across pixels instead of rebuilding it (with a matrix inverse)
                // every pixel.
                let (ml, md, mode) = (self.get_f32(0, 4000.0), self.get_f32(1, 300.0), self.get_u32(2, 0));
                let key = [ml.to_bits() as i32, md.to_bits() as i32, mode as i32];
                let mut cache = d.hdr.borrow_mut();
                if cache.as_ref().map(|c| c.0) != Some(key) {
                    *cache = Some((key, Rc::new(fx::HdrToneMap::new(ml, md, mode))));
                }
                cache.as_ref().unwrap().1.pixel(in0)
            }
            // Linked onto a Sharpen's post-scale, or over a DisplacementMap whose displaced sample it takes in its own pass, the
            // shader copies the sample's alpha straight out, which WARP truncates to the byte as a pure copy (VM: r46 46047's
            // HueToRgb drawn DEST_ATOP, alpha 2 high when rounded; DDI of 46924's DisplacementMap and HueToRgb in one 1100-byte
            // pass, `sample; div; hsv; mul; mov o0.w`, 15 px to 0).
            RgbToHue | HueToRgb => {
                let c = if op == RgbToHue { fx::rgb_to_hue(in0, self.get_u32(0, 0)) } else { fx::hue_to_rgb(in0, self.get_u32(0, 0)) };
                let displaced = matches!(&d.inputs[0], Input::Effect(e) if e.0.borrow().kind == Kind::DisplacementMap);
                if linked || displaced { [c[0], c[1], c[2], (c[3] * 255.0 + 1.0 / 256.0).floor() / 255.0] } else { c }
            }
        }
    }

    fn color_matrix_rows(&self) -> [f32; 20] {
        match self.0.borrow().props.get(&0) {
            Some(Prop::M54(m)) => *m,
            _ => {
                // identity 5×4: diag 1, zero translation
                let mut m = [0.0; 20];
                for i in 0..4 {
                    m[i * 4 + i] = 1.0;
                }
                m
            }
        }
    }

    // --- 2D affine resampler (R1–R3) ----------------------------------------------------------

    fn affine_matrix(&self) -> [f32; 6] {
        if self.0.borrow().kind == Kind::Straighten {
            return self.straighten_matrix();
        }
        match self.0.borrow().props.get(&2) {
            // The matrix is in DIPs; in device-pixel space (dpi/96 = k) it is conjugated by that scale in f32: each linear
            // entry (m·(1/k))·k, an ulp off at times, and the translation m·k (VM probes at 120 and 192 dpi; the vertex
            // buffer and inverse of a rotated transform at 72 dpi match native's bit for bit only so).
            Some(Prop::M32(m)) => {
                let k = DIP_SCALE.with(|s| s.get());
                let c = |v: f32| (v * (1.0 / k)) * k;
                [c(m[0]), c(m[1]), c(m[2]), c(m[3]), m[4] * k, m[5] * k]
            }
            _ => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        }
    }

    /// The 3×2 affine for the Straighten effect, from the Angle
    /// (°, property 0), MaintainSize (property 1) and input-0 bounds. A rotation about the input
    /// centre — `RotationZ` with the *signed* angle, converted to radians in f32 (`×π/180`) — optionally
    /// scaled so the rotated image still covers the original (`sin|θ|·aspect + cos|θ|`, with the scale's
    /// radians converted in f64 as native does). Below ~FLT_EPSILON° native sets no transform (identity).
    fn straighten_matrix(&self) -> [f32; 6] {
        let angle = self.get_f32(0, 0.0);
        if angle.abs() <= 1.1920929e-7 {
            return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        }
        let b = input_bounds(&self.0.borrow().inputs[0]);
        let (l, t) = (b.l as f32, b.t as f32);
        let (w, h) = (b.r as f32 - l, b.b as f32 - t);
        let (cx, cy) = (w * 0.5 + l, h * 0.5 + t);
        // Rotation: signed angle × (π/180 as f32), then the Windows CRT's sinf/cosf (via crt for cross-platform parity).
        let rad = angle * f32::from_bits(0x3c8e_fa35);
        let (sin, cos) = (crate::crt::system_crt::sinf(rad), crate::crt::system_crt::cosf(rad));
        let s = if self.get_bool(1, false) {
            let aspect = if h <= w { w / h } else { h / w };
            let rad_s = (angle.abs() as f64 * std::f64::consts::PI / 180.0) as f32;
            crate::crt::system_crt::sinf(rad_s) * aspect + crate::crt::system_crt::cosf(rad_s)
        } else {
            1.0
        };
        let (a, b_, c, d) = (s * cos, s * sin, -s * sin, s * cos);
        // Native Straighten composes rotation about the center, then scale about the center.
        [a, b_, c, d, ((cx - (cos * cx - sin * cy)) - cx) * s + cx, ((cy - (sin * cx + cos * cy)) - cy) * s + cy]
    }

    /// (linear?, soft-border?) for the affine resampler. Affine2D reads InterpolationMode(0)/
    /// BorderMode(1); Straighten's interpolation is its ScaleMode (property 2) and it always uses the
    /// soft border (its affine transform's default).
    fn affine_sampling(&self) -> (bool, bool) {
        if self.0.borrow().kind == Kind::Straighten {
            (self.get_u32(2, 1) != 0, true)
        } else {
            (self.get_u32(0, 1) != 0, self.get_u32(1, 0) == 0)
        }
    }

    /// Output bounds = forward transform of the input rect grown by the filter half-kernel (0.5 texel
    /// for linear), bounding-boxed (the 0.5-texel reach is the soft halo seen in the oracle).
    /// A 3D transform's matrix as the 2D affine it is when it has no perspective (x' = x·m11 + y·m21 + m41, y' alike).
    fn transform3d_affine(&self) -> Option<[f32; 6]> {
        if self.0.borrow().kind != Kind::Transform3D { return None; }
        let m = self.transform3d_m44();
        (m[3] == 0.0 && m[7] == 0.0 && m[15] == 1.0).then_some([m[0], m[1], m[4], m[5], m[12], m[13]])
    }

    /// The row-vector matrix a Transform3D or Perspective3D renders with in device pixels.
    fn render_m44(&self) -> Option<[f64; 16]> {
        Some(match self.0.borrow().kind {
            Kind::Transform3D => self.transform3d_m44().map(|v| v as f64),
            Kind::Perspective3D => {
                let m = builtin::transform::perspective_matrix(
                    self.get_f32(2, 1000.0),
                    self.get_v2(3, [0.0, 0.0]),
                    self.get_v3(4, [0.0, 0.0, 0.0]),
                    self.get_v3(5, [0.0, 0.0, 0.0]),
                    self.get_v3(6, [0.0, 0.0, 0.0]),
                    self.get_v3(7, [0.0, 0.0, 0.0]),
                );
                // In device-pixel space its DIP matrix is conjugated by the DPI scale k as a 3D transform's is, in f32
                // ([`Self::transform3d_m44`]; VM probes of r46 46180's perspective of a bitmap at 72 dpi; the CUBIC shader's
                // adjugate in the VM DDI of a probe of r46 46924's perspective at 72 dpi, an ulp off conjugated in f64).
                let k = DIP_SCALE.with(|s| s.get());
                core::array::from_fn(|i| {
                    let (r, c) = (i / 4, i % 4);
                    let v = m[i] as f32;
                    (match (r < 2, c < 2) { (true, true) => (v * (1.0 / k)) * k, (true, false) => v * (1.0 / k), (false, true) => v * k, _ => v }) as f64
                })
            }
            _ => return None,
        })
    }

    /// The 3D transform's matrix. In device-pixel space it is conjugated by the DPI scale k as [`Self::affine_matrix`] is: the
    /// linear entries (m·(1/k))·k, the translation m·k, and the perspective column m·(1/k).
    fn transform3d_m44(&self) -> [f32; 16] {
        let mut m = self.get_m44(2, IDENTITY_M44);
        let k = DIP_SCALE.with(|s| s.get());
        if k != 1.0 {
            for i in [0, 1, 4, 5] { m[i] = (m[i] * (1.0 / k)) * k; }
            for i in [12, 13] { m[i] *= k; }
            for i in [3, 7] { m[i] *= 1.0 / k; }
        }
        m
    }

    /// Where this effect's output can hold content, for an effect that turns nothing into something (a lighting effect):
    /// its bounds, but for a SOFT 3D transform of a bounded input by a matrix with no perspective that input's transformed
    /// rect, as a 2D affine's bounds (the 3D transform keeps its unbounded stand-in for its own draw), carried through the
    /// point-wise colour effects and 2D affines over it, a lighting effect's DPI stage among them (VM: r46 46702's
    /// SpotDiffuse over a HueRotation of an HdrToneMap of such a 3D transform lights only under it; its MASK_INVERT
    /// DrawImage leaves the target past it).
    fn content_bounds(&self) -> Rect {
        let d = self.0.borrow();
        match d.kind {
            Kind::Transform3D if self.get_u32(1, 0) == 0 && self.transform3d_affine().is_some() => {
                let ib = input_bounds(&d.inputs[0]);
                if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX { drop(d); return self.bounds(); }
                // Direct2D's matrix-transform rect: the input grown by the sampler's reach, mapped, its box's low edges rounded
                // half up and its high edges ceil(v - 1/2) (VM DDI of r46 46702: a LINEAR 3D transform's content to -1.91 at
                // the bottom ends at row -2, which a SpotDiffuse's kernel-unit prescale then ends at -1 and its scale back at
                // -3; rounded out, both ended a row and three rows lower).
                // ponytail: MULTI_SAMPLE_LINEAR and ANISOTROPIC keep the general rect; their expanded quad is unported here.
                let mode = self.get_u32(0, 1);
                if matches!(mode, 3 | 4) { drop(d); return self.affine_output_bounds(ib); }
                let g = match mode { 0 => 0.0, 1 => 0.5, _ => 1.5 };
                let m = self.transform3d_affine().unwrap();
                let (x0, y0, x1, y1) = (ib.l as f32 - g, ib.t as f32 - g, ib.r as f32 + g, ib.b as f32 + g);
                let c = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]);
                let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
                let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
                let rs = builtin::filters::round_sat;
                Rect { l: rs(lo(0)), t: rs(lo(1)), r: (hi(0) - 0.5).ceil() as i32, b: (hi(1) - 0.5).ceil() as i32 }
            }
            Kind::Color(_) if !d.inputs.is_empty() => input_content_bounds(&d.inputs[0]),
            Kind::Affine2D if !d.inputs.is_empty() => self.affine_output_bounds(input_content_bounds(&d.inputs[0])),
            // A SOFT Scale covers its input's content scaled about its centre, grown by its sampler's reach (VM: r47 47046's
            // DistantDiffuse over a SOFT Scale of a 16x2 bitmap, drawn CUBIC under a skew, lights nothing on the target).
            Kind::Scale if self.get_u32(3, 0) == 0 && !d.inputs.is_empty() => {
                let ib = input_content_bounds(&d.inputs[0]);
                if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX { drop(d); return self.bounds(); }
                let k = DIP_SCALE.with(|s| s.get());
                let m = builtin::transform::scale_matrix(self.get_v2(0, [1.0, 1.0]), self.get_v2(1, [0.0, 0.0]).map(|v| v * k));
                let g = match self.get_u32(2, 1) { 0 => 0.0, 1 => 0.5, _ => 1.5 };
                let (x0, y0, x1, y1) = (ib.l as f32 - g, ib.t as f32 - g, ib.r as f32 + g, ib.b as f32 + g);
                let xs = [x0 * m[0] + m[4], x1 * m[0] + m[4]];
                let ys = [y0 * m[3] + m[5], y1 * m[3] + m[5]];
                Rect { l: xs[0].min(xs[1]).floor() as i32, t: ys[0].min(ys[1]).floor() as i32, r: xs[0].max(xs[1]).ceil() as i32, b: ys[0].max(ys[1]).ceil() as i32 }
            }
            _ => { drop(d); self.bounds() }
        }
    }

    /// The rect d2d1 gives a Scale, DPI compensation, 3D transform or 3D perspective of a bounded input, through the matrix
    /// the effect draws with ([`builtin::transform::matrix_output_rect`]); `Some(None)` when it is unbounded, `None` for
    /// other kinds, an unbounded input and a HIGH_QUALITY_CUBIC Scale (its prescale's rect is not ported). The renderer
    /// keeps its unbounded stand-in for these kinds; GetImageLocalBounds and a print's analysis read this.
    fn matrix_output_bounds(&self) -> Option<Option<Rect>> {
        use builtin::transform as tfx;
        let d = self.0.borrow();
        let ib = input_bounds(d.inputs.first()?);
        if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX { return None; }
        let affine = |m: [f32; 6]| -> [f64; 16] {
            [m[0], m[1], 0.0, 0.0, m[2], m[3], 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, m[4], m[5], 0.0, 1.0].map(|v| v as f64)
        };
        // The graph's DPI is the evaluating context's: a print's analysis runs at 96 whatever the effect was made at.
        let dpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
        let (m, interp, border) = match d.kind {
            Kind::Scale if self.get_u32(2, 1) != 5 => {
                let k = dpi.0 / 96.0;
                (affine(tfx::scale_matrix(self.get_v2(0, [1.0, 1.0]), self.get_v2(1, [0.0, 0.0]).map(|v| v * k))), self.get_u32(2, 1), self.get_u32(3, 0))
            }
            Kind::Dpi if self.get_u32(0, 1) != 5 => (affine(tfx::dpi_matrix([dpi.0, dpi.1], self.get_v2(2, [96.0, 96.0]))), self.get_u32(0, 1), self.get_u32(1, 0)),
            // A 3D transform's matrix is in DIPs: in px it is conjugated by the DPI scale, S·M·T as full 4x4 products in f32
            // with S = diag(96/dpi) and T = diag(dpi/96): each entry (s_i·m_ij)·t_j, and a non-finite entry's zero terms (0·inf)
            // turning its row and column NaN, so every corner of an infinite matrix maps to NaN (r46 46954: a 3D transform with
            // ±inf entries at 192 dpi, native's rect INT_MIN on every side). One that only moves by whole pixels (but under MULTI_SAMPLE_LINEAR) is an
            // offset: the input rect moved by the rounded translation. A 3D perspective draws as a 3D transform of its
            // matrix.
            Kind::Transform3D | Kind::Perspective3D => {
                let m = if d.kind == Kind::Transform3D {
                    self.get_m44(2, IDENTITY_M44)
                } else {
                    tfx::perspective_matrix(self.get_f32(2, 1000.0), self.get_v2(3, [0.0, 0.0]), self.get_v3(4, [0.0; 3]), self.get_v3(5, [0.0; 3]), self.get_v3(6, [0.0; 3]), self.get_v3(7, [0.0; 3])).map(|v| v as f32)
                };
                let s = [96.0 / dpi.0, 96.0 / dpi.1, 1.0, 1.0];
                let t = [dpi.0 / 96.0, dpi.1 / 96.0, 1.0, 1.0];
                let mul = |a: [f32; 16], b: [f32; 16]| -> [f32; 16] {
                    core::array::from_fn(|k| {
                        let (i, j) = (k / 4, k % 4);
                        ((a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j]) + a[i * 4 + 2] * b[8 + j]) + a[i * 4 + 3] * b[12 + j]
                    })
                };
                let diag = |d: [f32; 4]| -> [f32; 16] { core::array::from_fn(|k| if k / 4 == k % 4 { d[k / 4] } else { 0.0 }) };
                let m = mul(mul(diag(s), m), diag(t));
                let whole = |v: f32| {
                    let mut n = v as i32;
                    if n as f32 - v == -0.5 { n += 1; }
                    (n as f32 - v).abs() < 1.0 / 512.0
                };
                let (interp, border) = (self.get_u32(0, 1), self.get_u32(1, 0));
                let offset = m[..4] == [1.0, 0.0, 0.0, 0.0] && m[4..8] == [0.0, 1.0, 0.0, 0.0] && m[8..12] == [0.0, 0.0, 1.0, 0.0] && m[14] == 0.0 && m[15] == 1.0;
                if interp != 3 && offset && whole(m[12]) && whole(m[13]) {
                    let round = |v: f32| { let n = v.round_ties_even(); (if n - v == -0.5 { n + 1.0 } else { n }) as i32 };
                    let (x, y) = (round(m[12]), round(m[13]));
                    return Some(Some(Rect { l: ib.l.saturating_add(x), t: ib.t.saturating_add(y), r: ib.r.saturating_add(x), b: ib.b.saturating_add(y) }));
                }
                (m.map(|v| v as f64), interp, border)
            }
            _ => return None,
        };
        let r = tfx::matrix_output_rect([ib.l, ib.t, ib.r, ib.b], m, tfx::Interp::from_mode(interp), tfx::Border::from_mode(border));
        Some(r.map(|[l, t, r, b]| Rect { l, t, r, b }))
    }

    /// The image's px rect for GetImageLocalBounds and a print's analysis: [`Self::intrinsic_bounds`], with the rect d2d1
    /// gives a matrix transform ([`Self::matrix_output_bounds`]); `None` when unbounded.
    /// [`Self::local_bounds`] and [`Self::local_bounds_unported`] as a context at `dpi` takes them (a print's analysis evaluates
    /// the graph at 96 dpi, whatever the effect was made at: VM, r47 47273's 3D transform made at 120 dpi).
    pub fn local_bounds_at(&self, dpi: (f32, f32)) -> (Option<[f32; 4]>, bool) {
        let prev = RENDER_DPI.with(|c| c.replace(Some(dpi)));
        let r = (self.local_bounds(), self.local_bounds_unported());
        RENDER_DPI.with(|c| c.set(prev));
        r
    }
    pub fn local_bounds(&self) -> Option<[f32; 4]> {
        let prev = LOCAL_RECTS.with(|f| f.replace(true));
        let b = self.local_rect();
        LOCAL_RECTS.with(|f| f.set(prev));
        b
    }
    fn local_rect(&self) -> Option<[f32; 4]> {
        if let Some(c) = self.pass_through_input() {
            return c.local_rect();
        }
        match self.matrix_output_bounds() {
            Some(r) => r.map(|b| [b.l as f32, b.t as f32, b.r as f32, b.b as f32]),
            // ponytail: our other bounds stand ordered (a lighting effect's can come out inverted where native's is
            // unbounded, r47 47149); only a matrix transform's rect keeps native's order.
            None => self.intrinsic_bounds().map(|b| [b[0].min(b[2]), b[1].min(b[3]), b[0].max(b[2]), b[1].max(b[3])]),
        }
    }

    /// The effect input whose rect this one keeps, for an effect whose bounds are its first input's (a point-wise colour
    /// effect that keeps transparent black), so a matrix transform under it gives it its rect.
    fn pass_through_input(&self) -> Option<Effect> {
        let c = {
            let d = self.0.borrow();
            if !matches!(d.kind, Kind::Color(_) | Kind::ColorManagement | Kind::OpacityMetadata | Kind::YCbCr | Kind::HighlightsShadows) {
                return None;
            }
            match d.inputs.first() {
                Some(Input::Effect(c)) => c.clone(),
                _ => return None,
            }
        };
        let (a, b) = (c.bounds(), self.bounds());
        (a.l == b.l && a.t == b.t && a.r == b.r && a.b == b.b).then_some(c)
    }

    /// Whether [`Self::local_bounds`] may be an unbounded stand-in where d2d1's rect is bounded: a matrix transform at
    /// this effect or under it whose rect is not ported. One whose rect is unbounded is unbounded in our bounds too, and
    /// so is what they carry it through.
    pub fn local_bounds_unported(&self) -> bool {
        fn walk(e: &Effect) -> bool {
            let d = e.0.borrow();
            if matches!(d.kind, Kind::Scale | Kind::Dpi | Kind::Transform3D | Kind::Perspective3D) {
                match e.matrix_output_bounds() {
                    Some(None) => return false,
                    None => return true,
                    Some(Some(_)) => {}
                }
            }
            d.inputs.iter().any(|i| matches!(i, Input::Effect(c) if walk(c)))
        }
        let prev = LOCAL_RECTS.with(|f| f.replace(true));
        let u = walk(self);
        LOCAL_RECTS.with(|f| f.set(prev));
        u
    }

    fn affine_output_bounds(&self, input: Rect) -> Rect {
        // HIGH_QUALITY_CUBIC of a pure scale (each > 0.01, no translation) is Direct2D's Scale effect. HARD, its last pass
        // maps the input rect by the whole scale and keeps the pixels whose centres it holds (top-left rounding), an empty
        // rect's extents too (VM: r47 47340's DistantDiffuse kernel-unit stage over a 14x1 bitmap, its prescale 12x0, the
        // scale back 14x0, not the 12x0 it was handed).
        let finite = input.l != i32::MIN && input.t != i32::MIN && input.r != i32::MAX && input.b != i32::MAX;
        if finite && self.0.borrow().kind == Kind::Affine2D && self.get_u32(0, 1) == 5 && self.get_u32(1, 0) == 1 {
            let m = self.affine_matrix();
            if m[1] == 0.0 && m[2] == 0.0 && m[0] > 0.01 && m[3] > 0.01 && m[4] == 0.0 && m[5] == 0.0 {
                let edge = |v: i32, s: f32| (v as f32 * s - 0.5).ceil() as i32;
                return Rect { l: edge(input.l, m[0]), t: edge(input.t, m[3]), r: edge(input.r, m[0]), b: edge(input.b, m[3]) };
            }
        }
        if input.width() == 0 || input.height() == 0 {
            // d2d1's matrix transform tests its input for empty only once grown by its reach less half a pixel (none HARD or
            // NEAREST, 1.5 CUBIC or HIGH_QUALITY_CUBIC, else a half), an empty one then [0, 0, 0, 0]: an empty input's rect
            // under a SOFT filter is the grown rect through the matrix (r47 47340: a HIGH_QUALITY_CUBIC Affine2D of a 14x0
            // lighting rect, which lands off the page and prints nothing).
            // ponytail: the local rect only, of an Affine2D that does not prescale and is not HARD HIGH_QUALITY_CUBIC (a Scale
            // effect's own rect); an inverted rect (a NaN scale's) is kept.
            let (mode, hard) = (self.get_u32(0, 1), self.get_u32(1, 0) == 1);
            let m = self.affine_matrix();
            let bounded = input.l != i32::MIN && input.t != i32::MIN && input.r != i32::MAX && input.b != i32::MAX;
            let local = LOCAL_RECTS.with(|f| f.get()) && bounded && input.l <= input.r && input.t <= input.b && self.0.borrow().kind == Kind::Affine2D
                && !(mode == 5 && (hard || hq_prescale_factor(m).iter().any(|&s| s > 0.0 && s < 1.0)));
            if !local {
                return input;
            }
            let pad = match mode { _ if hard => 0.0, 0 => 0.0, 2 | 5 => 1.5, _ => 0.5 };
            if input.l as f32 - pad >= input.r as f32 + pad || input.t as f32 - pad >= input.b as f32 + pad {
                return Rect { l: 0, t: 0, r: 0, b: 0 };
            }
        }
        // Straighten with MaintainSize keeps the output the same size as the input (it scales the
        // rotated image up to cover the original rect and crops to it), so the output rect is the
        // input rect, not the transformed bbox.
        if self.0.borrow().kind == Kind::Straighten && self.get_bool(1, false) {
            return input;
        }
        let mut m = self.transform3d_affine().unwrap_or_else(|| self.affine_matrix());
        // An unbounded input side stays unbounded: each output side that an unbounded input side reaches through a
        // non-zero coefficient is unbounded too, so a rotated Border (unbounded on every side) stays infinite, as native
        // draws it. The bounded sides come from the input with each unbounded side one pixel past its opposite, which
        // no bounded output side reads.
        let inf = [input.l == i32::MIN, input.t == i32::MIN, input.r == i32::MAX, input.b == i32::MAX];
        if inf.iter().any(|&v| v) {
            let span = |lo: i32, hi: i32, li: bool, hi_i: bool| match (li, hi_i) { (true, true) => (0, 1), (true, false) => (hi - 1, hi), (false, true) => (lo, lo + 1), _ => (lo, hi) };
            let (l, r) = span(input.l, input.r, inf[0], inf[2]);
            let (t, b) = span(input.t, input.b, inf[1], inf[3]);
            let f = self.affine_output_bounds(Rect { l, t, r, b });
            // Output x takes input x by m11 and input y by m21; output y takes them by m12 and m22.
            let low = |cx: f32, cy: f32| (cx > 0.0 && inf[0]) || (cx < 0.0 && inf[2]) || (cy > 0.0 && inf[1]) || (cy < 0.0 && inf[3]);
            let high = |cx: f32, cy: f32| (cx > 0.0 && inf[2]) || (cx < 0.0 && inf[0]) || (cy > 0.0 && inf[3]) || (cy < 0.0 && inf[1]);
            return Rect {
                l: if low(m[0], m[2]) { i32::MIN } else { f.l },
                t: if low(m[1], m[3]) { i32::MIN } else { f.t },
                r: if high(m[0], m[2]) { i32::MAX } else { f.r },
                b: if high(m[1], m[3]) { i32::MAX } else { f.b },
            };
        }
        let mut input = input;
        let mode = self.get_u32(if self.0.borrow().kind == Kind::Straighten { 2 } else { 0 }, 1);
        let prescales = mode == 5 && hq_prescale_factor(m).iter().any(|&s| s > 0.0 && s < 1.0);
        if mode == 5 {
            let affine = self.0.borrow().kind == Kind::Affine2D;
            let factor = hq_prescale_factor(m);
            let hard = affine && self.get_u32(1, 0) == 1;
            let mut r = [input.l, input.t, input.r, input.b];
            for axis in 0..2 {
                let j = axis * 2;
                let scale = if affine { factor[axis] } else { crate::warpmath::sqrt(m[j] * m[j] + m[j + 1] * m[j + 1]) };
                if scale > 0.0 && scale < 1.0 {
                    (r[axis], r[axis + 2]) = hq_prescale_span(r[axis], r[axis + 2], scale, hard);
                    let k = 1.0 / scale;
                    m[j] *= k; m[j + 1] *= k;
                }
            }
            input = Rect { l: r[0], t: r[1], r: r[2], b: r[3] };
        }
        // HARD: the transformed input rect itself, no filter reach, rounded by the top-left rule — the pixels whose centres it
        // holds. A HIGH_QUALITY_CUBIC one too when no axis prescales, whose prescale has its own rect otherwise (VM DDI of r30
        // 42759: a 2x5 bitmap's HARD HQ Affine2D at x1.47 renders its output 3x7, the transformed corners rounded, no apron).
        let hard = self.0.borrow().kind == Kind::Affine2D && self.get_u32(1, 0) == 1 && (mode != 5 || !prescales);
        let k = match mode {
            _ if hard => [0.0; 2],
            0 => [0.0; 2],
            2 | 5 => [1.5; 2],
            3 | 4 => {
                let det = (m[0] * m[3] - m[1] * m[2]).abs();
                [(m[3].abs() + m[2].abs()) / det * 0.5 + 0.5, (m[1].abs() + m[0].abs()) / det * 0.5 + 0.5]
            }
            _ => [0.5; 2],
        };
        let fwd = |x: f32, y: f32| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
        // MULTI_SAMPLE_LINEAR and ANISOTROPIC: d2d1's matrix transform maps the input grown half a texel, widens that quad to
        // cover the pixels its edges cross, and rounds its box's low edges to nearest and its high edges less a half up
        // (VM: r30 42172's rotated ANISOTROPIC Affine2D under a MIRROR and a WRAP Border, whose period is these bounds).
        if matches!(mode, 3 | 4) && !hard {
            let g = [input.l as f32 - 0.5, input.t as f32 - 0.5, input.r as f32 + 0.5, input.b as f32 + 0.5];
            let q = expand_quad_to_cover_partial_pixels([[g[0], g[1]], [g[0], g[3]], [g[2], g[3]], [g[2], g[1]]].map(|p| fwd(p[0], p[1])));
            let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
            let rs = builtin::filters::round_sat;
            return Rect { l: rs(lo(0)), t: rs(lo(1)), r: (hi(0) - 0.5).ceil() as i32, b: (hi(1) - 0.5).ceil() as i32 };
        }
        let (il, it) = (input.l as f32 - k[0], input.t as f32 - k[1]);
        let (ir, ib) = (input.r as f32 + k[0], input.b as f32 + k[1]);
        let corners = [fwd(il, it), fwd(ir, it), fwd(il, ib), fwd(ir, ib)];
        let minx = corners.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let maxx = corners.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let miny = corners.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let maxy = corners.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        if hard {
            return Rect { l: (minx - 0.5).ceil() as i32, t: (miny - 0.5).ceil() as i32, r: (maxx - 0.5).ceil() as i32, b: (maxy - 0.5).ceil() as i32 };
        }
        // SOFT NEAREST, which no reach grows, rounds its box's low edges half up and its high edges less a half up: the pixels
        // whose centres it holds (VM DDI of r46 46513: a NEAREST 3D transform's rect from -52.27 renders from row -52, the
        // HARD HIGH_QUALITY_CUBIC 2D affine over it clamping rows -56 to -52 to it).
        // ponytail: the other SOFT filters keep rounding out, as the sampler suite scenes were matched.
        if mode == 0 {
            return Rect { l: (minx + 0.5).floor() as i32, t: (miny + 0.5).floor() as i32, r: (maxx - 0.5).ceil() as i32, b: (maxy - 0.5).ceil() as i32 };
        }
        Rect { l: minx.floor() as i32, t: miny.floor() as i32, r: maxx.ceil() as i32, b: maxy.ceil() as i32 }
    }

    // --- realisation ---------------------------------------------------------------------------

    /// Realise this effect's output over its full (clipped) bounds, with the bounds' top-left origin
    /// in DIP space. Used when another node needs this effect as a sampleable texture.
    fn realize(&self) -> (Bitmap, i32, i32) {
        // An unbounded output (Scale, DPI and 3D under hard sampling, Turbulence, lighting) bakes over
        // the draw's viewport, the only part a point-wise consumer reads.
        let mut b = self.bounds();
        if b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX {
            // ponytail: without a viewport (an output-bounds query) a fixed window around the origin; carry the
            // consumer's request down if one reads past it.
            let v = DRAW_VIEWPORT.with(|v| v.get()).unwrap_or(Rect { l: -1024, t: -1024, r: 1024, b: 1024 });
            b = b.intersect(v);
        }
        (self.realize_rect(b), b.l, b.t)
    }

    /// This effect's realized output bitmap (+ device origin), computed once per batch and memoized. Used when a
    /// point-eval consumer reads a non-point-evaluable input: native bakes such an input to a texture
    /// before sampling it, rather than point-evaluating it (which is impossible for a blur/filter).
    /// After EndDraw or Flush it realizes afresh ([`BATCH_EPOCH`]): native keeps no realized content across them (VM: a
    /// Scale over a Border drawn clipped, EndDraw or Flush, then drawn elsewhere equals a fresh draw).
    /// ponytail: within a batch a later draw still reads the first one's realization, though native realizes it for
    /// each DrawImage; per draw, an unbounded HQ Scale at 0.0001 realized over a 512² viewport takes minutes (r27 32838).
    /// It realizes afresh at another [`DIP_SCALE`] too, which sizes a blur's σ: an image brush made at one DPI and drawn at
    /// another reads its blur at the draw's (VM DDI: a blur under a MIRROR Border, its brush made at 72 dpi and drawn at
    /// 144, blurred by σ·144/96). Nor does a DrawImage read what an image brush realized, which draws into another render
    /// target (VM: r30 42172's Border over a rotated ANISOTROPIC Affine2D, image brushes over that Border made before it).
    fn realized(&self) -> Rc<(Bitmap, i32, i32)> {
        // An image brush realizes its graph for each render target it draws into, over that target's rect: a per-draw realization
        // over what the Border asks does not read the one its creation made over the whole tile (VM DDI of r47 47071's brush:
        // only the request's passes, the DirectionalBlur's post framed at its corner).
        let epoch = (BATCH_EPOCH.load(std::sync::atomic::Ordering::Relaxed), DIP_SCALE.with(|s| s.get()).to_bits(), BRUSH_RT.with(|c| c.get()).map(|r| [r.l, r.t, r.r, r.b]));
        if let Some((e, _, r, passes)) = self.0.borrow().realized.clone() {
            if e == epoch {
                // Once per draw: the memo is read per pixel.
                PASS_WRITES.with(|c| {
                    let mut c = c.borrow_mut();
                    for p in passes {
                        if !c.iter().any(|q| Rc::ptr_eq(&q.2, &p.2)) { c.push(p); }
                    }
                });
                return r;
            }
        }
        let vp = DRAW_VIEWPORT.with(|v| v.get()).map(|r| [r.l, r.t, r.r, r.b]);
        let n = PASS_WRITES.with(|c| c.borrow().len());
        let r = Rc::new(self.realize());
        let passes = PASS_WRITES.with(|c| c.borrow().get(n..).map_or(Vec::new(), |p| p.to_vec()));
        self.0.borrow_mut().realized = Some((epoch, vp, r.clone(), passes));
        r
    }

    /// A HueRotation, Saturation or ColorMatrix reading a SOFT GaussianBlur that pre-downscales, or a Contrast reading a
    /// DirectionalBlur, which nothing else reads, runs in the blur's last pass (the upscale, the post-rotation): Direct2D draws it as the last pass, sampling the blur's Y pass through the upscale's LINEAR sampler
    /// and storing the colour of that filtered value once (VM DDI of r46 46345's HueRotation over a σ 8.25 SPEED blur: the
    /// pre-downscale, X and Y passes, then the ColorMatrix shader onto the target; the blur drawn alone was exact, under the
    /// HueRotation ±1-2). Its output is that realization, memoized as `realized_f`.
    fn upscale_linked(&self) -> Option<Rc<(Bitmap, i32, i32)>> {
        // An identity LinearTransfer draws nothing (dj8's VM DDI: over a DirectionalBlur the post copies onto the target).
        let identity = |e: &Effect| (0..4u32).all(|c| e.get_bool(c * 3 + 2, false) || (e.get_f32(c * 3 + 1, 1.0) == 1.0 && e.get_f32(c * 3, 0.0) == 0.0));
        let colour = |e: &Effect| {
            let k = e.0.borrow().kind;
            (matches!(k, Kind::Color(ColorOp::HueRotation | ColorOp::Saturation | ColorOp::Contrast) | Kind::ColorMatrix)
                || (builtin::filters::EMBOSS_INPUT.with(|v| v.get()) && k == Kind::Color(ColorOp::Premultiply))
                || (k == Kind::Color(ColorOp::LinearTransfer) && !identity(e))) && e.hp().is_none()
        };
        if !colour(self) {
            return None;
        }
        // The colours between this one and the blur, this one first, each read only by the one above it (a shared one is
        // stored), all in the one pass.
        let mut chain = vec![self.clone()];
        let b = loop {
            let next = match chain.last().unwrap().0.borrow().inputs.first() {
                Some(Input::Effect(e)) => e.clone(),
                _ => return None,
            };
            if colour(&next) && next.0.borrow().store.is_none() {
                chain.push(next);
            } else {
                break next;
            }
        };
        let is = |e: &Effect, k: Kind| e.0.borrow().kind == k;
        // A DirectionalBlur's last pass is its post-rotation, which the colours run in too (VM DDI of r46 46551's Contrast
        // over a HARD SPEED DirectionalBlur: the post pass drawn onto the target with the Contrast's constants in its cb0, no
        // pass of its own; dj8's probes: a texel stored as zero there coloured [0, 1, 1, 0]).
        // ponytail: over a DirectionalBlur only chains that start with a Contrast, and over a GaussianBlur one colour that is
        // not; the other first passes' shaders are not read.
        if b.0.borrow().store.is_some() || b.hp().is_some() || !(b.sigma() > 0.0) {
            return None;
        }
        let contrast = |e: &Effect| is(e, Kind::Color(ColorOp::Contrast));
        // A LinearTransfer links into a DirectionalBlur's post-rotation too (dj8's VM DDI of r47 47071's: the post pass drawn
        // with the transfer's constants).
        let transfer = |e: &Effect| is(e, Kind::Color(ColorOp::LinearTransfer));
        // The height input folds its luminance, premultiplication and hue matrix into the blur's last sample.
        let emboss_chain = builtin::filters::EMBOSS_INPUT.with(|v| v.get())
            && chain.len() == 3
            && is(&chain[0], Kind::ColorMatrix)
            && is(&chain[1], Kind::Color(ColorOp::Premultiply))
            && is(&chain[2], Kind::Color(ColorOp::HueRotation));
        if is(&b, Kind::DirectionalBlur) {
            if !(contrast(chain.last().unwrap()) || transfer(chain.last().unwrap()) || emboss_chain) || POST_APART.with(|c| c.get()) {
                return None;
            }
        } else {
            let (k, c, ..) = builtin::filters::blur_params(b.get_u32(1, 1));
            if !is(&b, Kind::GaussianBlur) || chain.len() > 1 || contrast(self) || transfer(self) || b.get_u32(2, 0) != 0 || k / (b.sigma() + c) >= 1.0 {
                return None;
            }
        }
        // The linked result depends on the request frame; a prior whole-frame realization cannot serve a clipped one.
        let current_vp = DRAW_VIEWPORT.with(|v| v.get()).map(|v| [v.l, v.t, v.r, v.b]);
        {
            let d = self.0.borrow();
            if (!emboss_chain || d.realized_f_vp == current_vp) && d.realized_f.is_some() {
                return d.realized_f.clone();
            }
        }
        // The Contrast's shader copies its sample's alpha to its output ([`builtin::filters::POST_ALPHA_PASS`]).
        let pass = contrast(self);
        let f: Rc<dyn Fn([f32; 4]) -> [f32; 4]> = Rc::new(move |p| chain.iter().rev().fold(p, |c, e| e.color_point(c)));
        BLUR_POST.with(|c| *c.borrow_mut() = Some((Rc::as_ptr(&b.0) as usize, f, pass)));
        let bb = b.bounds();
        let bb = if bb.l == i32::MIN || bb.t == i32::MIN || bb.r == i32::MAX || bb.b == i32::MAX {
            bb.intersect(DRAW_VIEWPORT.with(|v| v.get()).unwrap_or(Rect { l: -1024, t: -1024, r: 1024, b: 1024 }))
        } else {
            bb
        };
        let bmp = if emboss_chain { b.realize_rect_clipped(bb, [0.0; 2], DRAW_VIEWPORT.with(|v| v.get())) } else { b.realize_rect(bb) };
        BLUR_POST.with(|c| c.borrow_mut().take());
        let r = Rc::new((bmp, bb.l, bb.t));
        {
            let mut d = self.0.borrow_mut();
            d.realized_f = Some(r.clone());
            d.realized_f_vp = current_vp;
        }
        Some(r)
    }

    /// This HueRotation's, Saturation's, Contrast's or ColorMatrix's colour of the premultiplied pixel `p` ([`Self::upscale_linked`]).
    fn color_point(&self, p: [f32; 4]) -> [f32; 4] {
        match self.0.borrow().kind {
            Kind::ColorMatrix => builtin::color::color_matrix_effect(
                p,
                &self.color_matrix_rows(),
                builtin::color::AlphaMode::from_u32(self.get_u32(1, 1)),
                matches!(self.0.borrow().props.get(&2), Some(Prop::Bool(true))),
            ),
            Kind::Color(ColorOp::Saturation) => builtin::color::saturation(p, self.get_f32(0, 0.5)),
            Kind::Color(ColorOp::Contrast) => builtin::color::contrast(p, self.get_f32(0, 0.0), self.get_bool(1, false)),
            Kind::Color(ColorOp::Premultiply) => builtin::color::premultiply_effect(p),
            Kind::Color(ColorOp::LinearTransfer) => {
                let ch = std::array::from_fn(|c| builtin::color::LinearChannel {
                    y_intercept: self.get_f32(c as u32 * 3, 0.0),
                    slope: self.get_f32(c as u32 * 3 + 1, 1.0),
                    disable: self.get_bool(c as u32 * 3 + 2, false),
                });
                builtin::color::linear_transfer(p, &ch, self.get_bool(12, false))
            }
            _ => builtin::color::hue_rotation(p, self.get_f32(0, 0.0)),
        }
    }

    /// [`Self::realized`] for a read at (`x`, `y`): an unbounded output realized over an earlier draw's viewport that does not
    /// hold the pixel realizes afresh over this draw's (r46 46047: its third DrawImage, under a rotated world, reads past
    /// what its first realized; native realizes the graph for each draw).
    fn realized_at(&self, x: i32, y: i32) -> Rc<(Bitmap, i32, i32)> {
        let r = self.realized();
        // A CUBIC 3D transform's pass is framed at the request of the draw reading it, so each draw realizes its own (the same DDI:
        // its pass from (-1, -23) for the LINEAR draw and from (-1, -31) for the HIGH_QUALITY_CUBIC one).
        if self.request_framed() {
            let now = DRAW_VIEWPORT.with(|v| v.get()).map(|r| [r.l, r.t, r.r, r.b]);
            if self.0.borrow().realized.as_ref().is_some_and(|m| m.1 == now) { return r; }
            self.0.borrow_mut().realized = None;
            return self.realized();
        }
        let (lx, ly) = (x - r.1, y - r.2);
        if lx >= 0 && ly >= 0 && lx < r.0.width as i32 && ly < r.0.height as i32 { return r; }
        let b = self.bounds();
        if !(b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX) { return r; }
        let now = DRAW_VIEWPORT.with(|v| v.get()).map(|r| [r.l, r.t, r.r, r.b]);
        if self.0.borrow().realized.as_ref().is_some_and(|m| m.1 == now) { return r; }
        self.0.borrow_mut().realized = None;
        self.realized()
    }

    /// Whether a colour effect reading this one runs in its DPI stage's post-scale pass ([`Self::eval_color`]).
    fn links_stage(&self) -> bool {
        self.0.borrow().kind == Kind::Sharpen && self.hp().is_none() && self.dpi_filter_stage().is_some()
    }

    /// This [`Self::links_stage`] effect's post-scale sample at (`x`, `y`), kept float.
    fn linked_eval(&self, x: i32, y: i32) -> [f32; 4] {
        let g = self.dpi_filter_stage().expect("links_stage");
        let r = self.realized_at(x, y);
        let f = self.linked_stage(&g, &r);
        bitmap_texel(&f.0, x - f.1, y - f.2)
    }

    /// A DPI stage's post-scale `g` over the rect of the stage's realization `r`, its LINEAR samples kept float for the
    /// point-wise effect its pass is linked into ([`Self::eval_unstored`]).
    fn linked_stage(&self, g: &Effect, r: &(Bitmap, i32, i32)) -> Rc<(Bitmap, i32, i32)> {
        let rect = Rect { l: r.1, t: r.2, r: r.1 + r.0.width as i32, b: r.2 + r.0.height as i32 };
        if let Some(f) = self.0.borrow().realized_f.clone().filter(|f| [f.1, f.2, f.0.width as i32, f.0.height as i32] == [r.1, r.2, r.0.width as i32, r.0.height as i32]) {
            return f;
        }
        let prev = (NESTED_NEED.with(|c| c.replace(true)), LINK_FLOAT.with(|c| c.replace(true)));
        let px = g.affine_pixels(rect, [0.0; 2], false);
        NESTED_NEED.with(|c| c.set(prev.0));
        LINK_FLOAT.with(|c| c.set(prev.1));
        let f = Rc::new((float_bitmap(r.0.width, r.0.height, px.into_iter()), r.1, r.2));
        self.0.borrow_mut().realized_f = Some(f.clone());
        f
    }

    /// A pixel-shader FILTER's realized output as a linked intermediate for a point-wise consumer:
    /// realized at R32 FLOAT with the filter's f32 arithmetic (`realize_filter_hp`), so the downstream
    /// point-wise effect reads the shader's unquantised value — native links the two into one shader
    /// (no 8-bit intermediate store) even at an 8bpc buffer precision (R11; precision-03 conv→ColorMatrix).
    /// At a buffer precision already > 8bpc the output store is float too, so `realized()` suffices; this
    /// is the 8bpc case. `realize_filter_hp(5, None)` realizes the whole (finite) filter output in float.
    fn realized_f(&self) -> Rc<(Bitmap, i32, i32)> {
        if let Some(r) = self.0.borrow().realized_f.clone() {
            return r;
        }
        // An unbounded output realizes over the draw's viewport, as [`Self::realize`] bakes one, so its input realizes over
        // that grown by the filter's reach: past the viewport alone, a Morphology's window reads transparent (r47 47621: a
        // PIN_LIGHT Blend over two Morphologies of an Invert of a 3D transform, transparent outside the rows its erosion
        // kept).
        let b = self.bounds();
        let clip = (b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX)
            .then(|| b.intersect(DRAW_VIEWPORT.with(|v| v.get()).unwrap_or(Rect { l: -1024, t: -1024, r: 1024, b: 1024 })));
        let kind = self.0.borrow().kind;
        let r = Rc::new(if matches!(kind, Kind::Transform3D | Kind::Perspective3D) {
            let prev = TRANSFORM_LINKED.with(|c| c.replace(true));
            let r = self.realize();
            TRANSFORM_LINKED.with(|c| c.set(prev));
            r
        } else if kind == Kind::HighlightsShadows {
            self.realize_filter_8bpc_hs(true)
        } else {
            self.realize_filter_hp(5, clip)
        });
        let mut d = self.0.borrow_mut();
        d.realized_f = Some(r.clone());
        d.realized_f_vp = DRAW_VIEWPORT.with(|v| v.get()).map(|v| [v.l, v.t, v.r, v.b]);
        r
    }

    /// [`Self::realized_f`] for a read at (`x`, `y`): an unbounded output realized over an earlier draw's viewport that does not
    /// hold the pixel realizes afresh over this draw's, as [`Self::realized_at`] does (r47 47621: the Blend over its
    /// Morphologies drawn at a second offset, transparent where the first draw's realization stopped).
    fn realized_f_at(&self, x: i32, y: i32) -> Rc<(Bitmap, i32, i32)> {
        let r = self.realized_f();
        let (lx, ly) = (x - r.1, y - r.2);
        if lx >= 0 && ly >= 0 && lx < r.0.width as i32 && ly < r.0.height as i32 {
            return r;
        }
        let b = self.bounds();
        if !(b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX) {
            return r;
        }
        let now = DRAW_VIEWPORT.with(|v| v.get()).map(|v| [v.l, v.t, v.r, v.b]);
        if self.0.borrow().realized_f_vp == now {
            return r;
        }
        self.0.borrow_mut().realized_f = None;
        self.realized_f()
    }

    /// Realise the output over the explicit (finite) rect `b` into a premultiplied BGRA8 bitmap. The
    /// single quantisation of the f32 graph (caller clips infinite bounds to the target first).
    fn realize_rect(&self, b: Rect) -> Bitmap {
        self.realize_rect_at(b, [0.0; 2])
    }

    fn realize_rect_at(&self, b: Rect, origin: [f32; 2]) -> Bitmap {
        self.realize_rect_clipped(b, origin, None)
    }

    fn realize_rect_clipped(&self, b: Rect, origin: [f32; 2], viewport: Option<Rect>) -> Bitmap {
        if let Some(g) = self.dpi_filter_stage() {
            // The stage's 2D affines read their inputs under the need mapped down to them, as under a Scale.
            let prev = NESTED_NEED.with(|c| c.replace(true));
            // Its input realizes over what the stage reads of the part of `b` the draw shows.
            let asked = viewport.or_else(|| DRAW_VIEWPORT.with(|v| v.get())).map_or(b, |v| v.intersect(b));
            let need = self.stage_input_need(asked).map(|n| (DRAW_VIEWPORT.with(|v| v.replace(Some(n))), DRAW_ORIGIN.with(|o| o.replace(None))));
            let r = g.realize_rect_clipped(b, origin, viewport);
            if let Some((v, o)) = need {
                DRAW_VIEWPORT.with(|c| c.set(v));
                DRAW_ORIGIN.with(|c| c.set(o));
            }
            NESTED_NEED.with(|c| c.set(prev));
            return r;
        }
        if let Some(p) = self.hp() {
            return self.realize_rect_hp(b, p, origin);
        }
        // The draw's own root only: a transform it reads renders into an intermediate.
        let direct = DIRECT_DRAW.with(|c| c.take());
        let kind = self.0.borrow().kind;
        if is_realized_transform(kind) {
            // An intermediate's request: what the draw shows of the output, its corner the atlas's (r46 46347's 3D transform under a
            // Composite: from (-1, -23), the draw's top over its rect's left).
            let req = DRAW_VIEWPORT.with(|v| v.get()).map_or([b.l, b.t], |v| [v.l.max(b.l), v.t.max(b.t)]);
            // A filter that names its input's need frames the pass there instead ([`builtin::transform::NEED_CORNER`]).
            let (req, cut) = match builtin::transform::NEED_CORNER.with(|c| c.take()) { Some(n) => (n, false), None => (req, true) };
            let prev = builtin::transform::QUAD_ATLAS.with(|c| c.replace(direct.is_none().then_some((req, cut))));
            let r = self.realize_transform(b, origin, b);
            builtin::transform::QUAD_ATLAS.with(|c| c.set(prev));
            return r;
        }
        // DoS guard (eval/affine/filter realize only): an INPUT-LESS infinite generator (Flood) drawn
        // under a near-singular device transform gets a ~1e9/side back-mapped clip, so this `vec` would
        // allocate petabytes (fuzz 169). is_realized_transform/hp effects returned above (they clip to
        // their input and never hit this), so here a real `b` is the effect's finite output or the
        // target-sized clip; cap each side (the degenerate output under such a transform is sub-pixel).
        let mut b = b;
        const REALIZE_CAP: i64 = 1 << 12; // ≤4096 px/side (≤64 MB)
        if b.r as i64 - b.l as i64 > REALIZE_CAP {
            b.r = (b.l as i64 + REALIZE_CAP) as i32;
        }
        if b.b as i64 - b.t as i64 > REALIZE_CAP {
            b.b = (b.t as i64 + REALIZE_CAP) as i32;
        }
        let (w, h) = (b.width(), b.height());
        let mut data = vec![0u8; w as usize * h as usize * 4];
        if kind == Kind::Affine2D || kind == Kind::Straighten {
            DIRECT_DRAW.with(|c| c.set(direct));
            self.realize_affine(b, &mut data, origin);
            DIRECT_DRAW.with(|c| c.set(None));
        } else if kind.is_filter() || self.hs_baked(kind) {
            let prev = FILTER_DIRECT.with(|c| c.replace(direct.is_some()));
            self.realize_filter_rect(b, &mut data, viewport);
            FILTER_DIRECT.with(|c| c.set(prev));
        } else {
            let prev = DIRECT_ROOT.with(|c| c.replace(direct.map(|r| (Rc::as_ptr(&self.0) as usize, r))));
            for py in 0..h as i32 {
                for px in 0..w as i32 {
                    let c = self.eval(b.l + px, b.t + py);
                    store(&mut data, (py as usize * w as usize + px as usize) * 4, c);
                }
            }
            DIRECT_ROOT.with(|c| c.set(prev));
        }
        Bitmap {
            width: w,
            height: h,
            premul_bgra: data,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alpha: D2D1_ALPHA_MODE_PREMULTIPLIED,
            dpi: (96.0, 96.0),
        }
    }

    /// [`realize_rect`] above 8bpc: a premultiplied R32G32B32A32_FLOAT bitmap holding each value at the
    /// effect's precision (32-bit float keeps its range; 16-bit float rounds to half; 16-bit UNORM clamps).
    /// Generators and lighting retain their existing byte intermediate.
    fn realize_rect_hp(&self, b: Rect, p: u32, origin: [f32; 2]) -> Bitmap {
        // The draw's own root only: what it reads is stored.
        let direct = DIRECT_DRAW.with(|c| c.take());
        let kind = self.0.borrow().kind;
        let (w, h) = (b.width(), b.height());
        let px: Vec<[f32; 4]> = if kind.is_filter() || self.hs_baked(kind) {
            DIRECT_DRAW.with(|c| c.set(direct));
            let (full, fox, foy) = self.realize_filter(Some(b));
            DIRECT_DRAW.with(|c| c.set(None));
            (0..h as i32).flat_map(|py| (0..w as i32).map(move |px| (px, py))).map(|(px, py)| bitmap_texel(&full, b.l + px - fox, b.t + py - foy)).collect()
        } else if kind == Kind::Affine2D || kind == Kind::Straighten {
            DIRECT_DRAW.with(|c| c.set(direct));
            let px = self.realize_affine_hp(b, origin);
            DIRECT_DRAW.with(|c| c.set(None));
            px
        } else if is_realized_transform(kind) {
            let bmp = self.realize_transform(b, origin, b);
            (0..(w * h) as i32).map(|i| bitmap_texel(&bmp, i % w as i32, i / w as i32)).collect()
        } else {
            (0..h as i32).flat_map(|py| (0..w as i32).map(move |px| (px, py))).map(|(px, py)| self.eval(b.l + px, b.t + py)).collect()
        };
        float_bitmap(w, h, px.into_iter().map(|c| if direct.is_some() { c } else { quantize_to(p, c) }))
    }

    /// Realise a float-scene-position transform-family effect (resampler / generator / lighting) over
    /// rect `b` by building its `builtin::transform` kernel and baking it (texel centre at
    /// `b.l + px + 0.5`). This is the engine's wiring of the 2C transform kernels — the exact
    /// construction verified by the transform sampler sweeps against native WARP.
    fn realize_transform(&self, b: Rect, origin: [f32; 2], viewport: Rect) -> Bitmap {
        if let Some(g) = self.lighting_stage() {
            // A fractional draw offset is applied after the staged image is complete;
            // an integral placement remains in the post-scale's device frame.
            let at = if origin.iter().any(|v| v.fract() != 0.0) { [0.0; 2] } else { origin };
            let frame = LIGHT_POST_REQUEST.with(|v| v.get())
                .filter(|(id, _)| *id == Rc::as_ptr(&self.0) as usize)
                .map(|(_, req)| (Rc::as_ptr(&g.0) as usize, req));
            let prev = LIGHT_POST_FRAME.with(|v| v.replace(frame));
            let out = g.realize_rect_clipped(b, at, Some(viewport));
            LIGHT_POST_FRAME.with(|v| v.set(prev));
            return out;
        }
        let out = self.realize_transform_kernel(b, origin, viewport);
        if is_lighting(self.0.borrow().kind) && self.0.borrow().props.contains_key(&STAGED) {
            self.lighting_stage_passes(&out, b);
        }
        out
    }

    /// The passes a lighting effect's kernel-unit stage draws below its output ([`PASS_WRITES`]): the lighting itself, two
    /// atlases down, over what the prescale stored (its pixels whose centres fall inside the scaled input), from the atlas
    /// origin; and, for an effect input, that input's copy with a two-texel CLAMP border, four down (VM DDI and atlas
    /// readbacks of r47 47628's PointDiffuse at kernel unit (0.50, 1.20): the 28x20 border copy at (0, 0), the lighting's
    /// 48x13 over it, then the cubic post-scale at (1, 1) of the same texture, whose ANISOTROPIC resample reads both past
    /// its request).
    fn lighting_stage_passes(&self, out: &Bitmap, b: Rect) {
        let Input::Effect(pre) = self.0.borrow().inputs[0].clone() else { return };
        let (m, input) = { let p = pre.0.borrow(); (match p.props.get(&2) { Some(Prop::M32(m)) => *m, _ => return }, p.inputs[0].clone()) };
        let ib = input_bounds(&input);
        if [ib.l, ib.t, ib.r, ib.b].iter().any(|v| v.unsigned_abs() > 1 << 20) || m[0] <= 0.0 || m[3] <= 0.0 {
            return;
        }
        let s = [((ib.l as f32 * m[0]) - 0.5).ceil() as i32, ((ib.t as f32 * m[3]) - 0.5).ceil() as i32, ((ib.r as f32 * m[0]) + 0.5).floor() as i32, ((ib.b as f32 * m[3]) + 0.5).floor() as i32];
        // Each pass sits in a 512 atlas.
        if s[2] <= s[0] || s[3] <= s[1] || s[2] - s[0] > 512 || s[3] - s[1] > 512 || ib.width() > 508 || ib.height() > 508 {
            return;
        }
        if let Input::Effect(e) = &input {
            let src = e.realize_rect_clipped(ib, [0.0; 2], None);
            let (w, h) = (ib.width() as i32, ib.height() as i32);
            if src.width as i32 == w && src.height as i32 == h && w > 0 && h > 0 {
                let src = Rc::new(src);
                PASS_WRITES.with(|c| c.borrow_mut().push((4, [w + 4, h + 4], Rc::new(move |x, y| {
                    let v = src.texel_rgba((x - 2).clamp(0, w - 1), (y - 2).clamp(0, h - 1));
                    [v[2], v[1], v[0], v[3]]
                }))));
            }
        }
        let (out, o) = (Rc::new(out.clone()), [s[0] - b.l, s[1] - b.t]);
        let (sw, sh) = (s[2] - s[0], s[3] - s[1]);
        let lit: plan::Texels = Rc::new(move |x, y| {
            let (px, py) = (x + o[0], y + o[1]);
            if px < 0 || py < 0 || px >= out.width as i32 || py >= out.height as i32 { return [0.0; 4]; }
            let v = out.texel_rgba(px, py);
            [v[2], v[1], v[0], v[3]]
        });
        let copy = lit.clone();
        PASS_WRITES.with(|c| c.borrow_mut().push((2, [sw, sh], lit)));
        // The lighting's copy with a two-texel CLAMP border, a depth above it, which the cubic post-scale reads (VM DDI and
        // atlas readbacks of r47 47628's batch: a later DrawImage's 52x17 copy at x 26 of the second depth's texture, beside
        // the first one's 26-wide request, its column read by that request's resample).
        PASS_WRITES.with(|c| c.borrow_mut().push((1, [sw + 4, sh + 4], Rc::new(move |x, y| copy((x - 2).clamp(0, sw - 1), (y - 2).clamp(0, sh - 1))))));
    }

    fn realize_transform_kernel(&self, b: Rect, origin: [f32; 2], viewport: Rect) -> Bitmap {
        use builtin::transform as tfx;
        let d = self.0.borrow();
        let kind = d.kind;
        let highp = self.hp().is_some() && matches!(kind, Kind::Scale | Kind::Dpi | Kind::Transform3D | Kind::Perspective3D);
        // Taken before the input realizes, so a lighting pass under this one draws into its atlas as usual.
        let on_target = tfx::LIGHT_ON_TARGET.with(|c| c.replace(None));
        // Taken before the input realizes, so a transform under this one stores its own as usual.
        let linked = TRANSFORM_LINKED.with(|c| c.replace(false)) && !highp && matches!(kind, Kind::Transform3D | Kind::Perspective3D);
        // The DoS guard [`Self::realize_rect_clipped`] keeps for the other kinds: a transform that carries its input past
        // 4096 px a side (a 3D perspective near its eye) realizes at most that from its top-left, where an unguarded
        // size overflowed the bitmap's byte count (round 47 47964: a Perspective3D over a 9x19 bitmap).
        const REALIZE_CAP: i64 = 1 << 12;
        let b = Rect { r: b.r.min((b.l as i64 + REALIZE_CAP).min(i32::MAX as i64) as i32), b: b.b.min((b.t as i64 + REALIZE_CAP).min(i32::MAX as i64) as i32), ..b };
        let (w, h) = (b.width(), b.height());
        let (ox, oy) = (b.l as f32, b.t as f32);
        let interp = |i| tfx::Interp::from_mode(i);
        let border = |i| tfx::Border::from_mode(i);
        let scale3 = |c: [f32; 3], k: f32| [c[0] * k, c[1] * k, c[2] * k];

        // Kinds that take an input realise it once to a sampleable bitmap at its device origin.
        // Lighting reads a 3×3 neighbourhood: an infinite input (a Flood) realizes over `b` grown by 1, not whole.
        let ib = (!matches!(kind, Kind::Turbulence)).then(|| input_bounds(&d.inputs[0]));
        let lit_infinite = ib.is_some_and(beyond_realize_cap) && is_lighting(kind);
        // A Scale or Dpi transform of an unbounded input (a Flood's) reads it where `b` maps back through its matrix, grown
        // by the resampler's reach (a HIGH_QUALITY_CUBIC prefilter's taps too), not over a capped stand-in the matrix
        // carries off the target (VM probes of r46 46640's chain: a ×(3.1, 2.6) HIGH_QUALITY_CUBIC Scale of a Flood drew
        // nothing, the target filled natively).
        let unbounded_in = ib.is_some_and(|r| r.l == i32::MIN || r.t == i32::MIN || r.r == i32::MAX || r.b == i32::MAX);
        let mapped_need = (unbounded_in && matches!(kind, Kind::Scale | Kind::Dpi)).then(|| {
            let k = DIP_SCALE.with(|s| s.get());
            let (m, mode) = if kind == Kind::Scale {
                (tfx::scale_matrix(self.get_v2(0, [1.0, 1.0]), self.get_v2(1, [0.0, 0.0]).map(|v| v * k)), self.get_u32(2, 1))
            } else {
                (tfx::dpi_matrix([d.dpi.0, d.dpi.1], self.get_v2(2, [96.0, 96.0])), self.get_u32(0, 1))
            };
            if mode != 5 {
                return unbounded_need(m, [b.l, b.t, b.r, b.b], mode).map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] });
            }
            // ponytail: HIGH_QUALITY_CUBIC runs its prefilter stage before the matrix, whose need is not ported; the
            // resampler's reach and the prefilter's taps cover it.
            (m[0] > 0.0 && m[3] > 0.0 && m[0].is_finite() && m[3].is_finite()).then(|| {
                let f = hq_prescale_factor(m);
                let reach = 4.0 + (4.0 / f[0].min(f[1]).max(0.01)).ceil();
                let clampi = |v: f32| v.clamp(-(1 << 24) as f32, (1 << 24) as f32) as i32;
                let back = |v: i32, s: f32, t: f32| (v as f32 - t) / s;
                Rect {
                    l: clampi((back(b.l, m[0], m[4]) - reach).floor()), t: clampi((back(b.t, m[3], m[5]) - reach).floor()),
                    r: clampi((back(b.r, m[0], m[4]) + reach).ceil()), b: clampi((back(b.b, m[3], m[5]) + reach).ceil()),
                }
            })
        }).flatten();
        // A 3D transform of one reads it under the request mapped back through its matrix ([`projective_need`]), not over the
        // draw's viewport (VM probes of r46 46028's perspective of a WRAP x MIRROR Border, drawn NEAREST, LINEAR and
        // ANISOTROPIC at 96 and 120 dpi: every pixel off).
        let cell_request = builtin::transform::PROJECTIVE_ROOT.with(|c| (c.get() == Some(Rc::as_ptr(&self.0) as usize))
            .then(|| builtin::transform::PROJECTIVE_REQUEST.with(|r| r.get())).flatten());
        let mapped_need = mapped_need.or_else(|| (unbounded_in && matches!(kind, Kind::Transform3D | Kind::Perspective3D)).then(|| self.render_m44()).flatten().map(|m| {
            let reach = match self.get_u32(0, 1) { 0 => 0.53125, 2 => 2.0, _ => 1.0 };
            let requested = cell_request.unwrap_or([b.l, b.t, b.r, b.b]);
            let n = projective_need(m, requested, reach + 1.0);
            Rect { l: n[0], t: n[1], r: n[2], b: n[3] }
        }));
        // An ANISOTROPIC resample lays its levels' grid over that need, all of which the unbounded input fills (Direct2D's
        // mip need inflation).
        let mip_need = mapped_need.filter(|_| matches!(kind, Kind::Scale | Kind::Dpi) && self.get_u32(if kind == Kind::Scale { 2 } else { 0 }, 1) == 4).and_then(|n| {
            let m = if kind == Kind::Scale { tfx::scale_matrix(self.get_v2(0, [1.0, 1.0]), [0.0; 2]) } else { tfx::dpi_matrix([d.dpi.0, d.dpi.1], self.get_v2(2, [96.0, 96.0])) };
            mip_margin(m).map(|g| (n, g))
        }).or_else(|| {
            // A 3D transform's grid can reach the largest, 128 (its levels sized at the infinite input's quad).
            mapped_need.filter(|_| matches!(kind, Kind::Transform3D | Kind::Perspective3D) && self.get_u32(0, 1) == 4).map(|n| (n, 256))
        });
        let mip_arg = mip_need.zip(ib).map(|((n, _), r)| ([n.l, n.t, n.r, n.b], [r.l as i64, r.t as i64, r.r as i64, r.b as i64], cell_request.unwrap_or([b.l, b.t, b.r, b.b])));
        let realized_in = ib.map(|_| if let Some(need) = mapped_need {
            let need = mip_need.map_or(need, |(n, g)| Rect { l: n.l.saturating_sub(g), t: n.t.saturating_sub(g), r: n.r.saturating_add(g), b: n.b.saturating_add(g) });
            let prev = NESTED_NEED.with(|c| c.replace(true));
            let r = realize_input_at(&d.inputs[0], need, highp);
            NESTED_NEED.with(|c| c.set(prev));
            r
        } else if lit_infinite {
            // The 3x3 kernel's input realizes over `b` grown by 1, which a 2D affine under it (a kernel-unit stage's
            // pre-scale) reads as its request, as under a Scale (VM DDI of r47 47373's PointDiffuse of a Tile at kernel unit
            // (2.5, 0.38): the Tile realized over what the CUBIC pre-scale's taps read of the lit pass's rect grown by 1,
            // not over the draw's viewport mapped back, which left most of its rows clamped to an edge row).
            let prev = NESTED_NEED.with(|c| c.replace(true));
            let r = realize_input_at(&d.inputs[0], Rect { l: b.l.saturating_sub(1), t: b.t.saturating_sub(1), r: b.r.saturating_add(1), b: b.b.saturating_add(1) }, highp);
            NESTED_NEED.with(|c| c.set(prev));
            r
        } else if highp {
            realize_input_hp(&d.inputs[0])
        } else {
            realize_input(&d.inputs[0])
        });
        // A lighting pass reads an effect's output from its power-of-two atlas ([`tfx::surface_normal`]'s cell planes). A
        // kernel-unit stage's lighting pass draws its own rect from its atlas's corner, its prescaled input's texel 0 the
        // input's own origin (VM DDI of r46 46585's PointDiffuse at kernel unit (2.66, 1.52): the lit pass over
        // [20, -27) x [33, -16) at its atlas's (0, 0), its taps from the prescaled input at (19, -28)).
        // Drawn whole alike (VM DDIs of the suite's point-diffuse-tile-120dpi-kernel-stage, its lit pass over [-2, 9) x [-2, 15),
        // and point-diffuse-tile-kernel-stage-pre-scale-reads-lit-need, over [-10, 17) x [-53, 32), the input at the corner less 1).
        let staged = d.props.contains_key(&STAGED);
        let lit_atlas = is_lighting(kind) && matches!(&d.inputs[0], Input::Effect(_));
        let input = realized_in.as_ref().map(|(bm, iox, ioy)| {
            let input = tfx::Input::new(bm, *iox, *ioy);
            // Its pass draws its realized rect from an atlas's corner, a DrawImage's root its need's ([`DeviceContext`]'s
            // `LIGHT_ON_TARGET`).
            let input = if lit_atlas { input.in_atlas().with_pass_at(Some(if staged { [-b.l, -b.t] } else { on_target.unwrap_or([-b.l, -b.t]) })) } else { input };
            let input = match mip_arg { Some((n, r, q)) => input.with_mip_need(n, r, q), None => input };
            if highp { input.with_float_output() } else { input }
        });
        let inp = || input.as_ref().unwrap();

        match kind {
            Kind::Atlas => {
                let r = self.get_v4(0, [f32::MIN, f32::MIN, f32::MAX, f32::MAX]).map(|v| v.round() as i32);
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::atlas(inp(), r))
            }
            Kind::Scale => {
                // The centre point is in DIPs: in device-pixel space it scales by dpi/96 (sc124: at 120 dpi a ×2 Scale
                // centred at 2.43 DIPs pivots at 3.04 px, on its bitmap input's own pixels).
                let k = DIP_SCALE.with(|s| s.get());
                let m = tfx::scale_matrix(self.get_v2(0, [1.0, 1.0]), self.get_v2(1, [0.0, 0.0]).map(|v| v * k));
                let mode = match interp(self.get_u32(2, 1)) {
                    tfx::Interp::HqCubic(_) => tfx::Interp::HqCubic(self.get_f32(4, 0.0).clamp(0.0, 1.0)),
                    mode => mode,
                };
                // A content-realized (direct bitmap) input's `Sample` rounds the Q8 texel address
                // (cvtps2dq) at a non-power-of-two size; an intermediate is realized into a
                // power-of-two atlas, so its texcoord normalizes by the atlas dimension (which shifts
                // the sub-texel float by a ULP versus the content dimension) and the address floors.
                let (bm, iox, ioy) = realized_in.as_ref().unwrap();
                let is_bitmap = matches!(&d.inputs[0], Input::Bitmap(_));
                let mut si = tfx::Input::new(bm, *iox, *ioy);
                if let Some((n, r, q)) = mip_arg { si = si.with_mip_need(n, r, q); }
                // LINEAR truncates its 8-bit bilinear to the byte even into a float intermediate, as the affine transform's does.
                if highp && (mode != tfx::Interp::Linear || self.float_drawn()) { si = si.with_float_output(); }
                if is_bitmap {
                    si = si.with_warp_rounding();
                }
                if let tfx::Interp::HqCubic(sharpness) = mode {
                    if m[0] > 0.0 && m[3] > 0.0 && (m[0] < 1.0 || m[3] < 1.0) {
                        return tfx::hq_downscale(&si, m, sharpness, border(self.get_u32(3, 0)), [b.l, b.t, b.r, b.b], self.out_precision());
                    }
                }
                if !is_bitmap { si = si.in_atlas(); }
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::affine_at(&si, m, mode, border(self.get_u32(3, 0)), origin, true))
            }
            Kind::Dpi => {
                let m = tfx::dpi_matrix([d.dpi.0, d.dpi.1], self.get_v2(2, [96.0, 96.0]));
                if self.get_u32(0, 1) == 5 && m[0] > 0.0 && m[3] > 0.0 && (m[0] < 1.0 || m[3] < 1.0) {
                    return tfx::hq_downscale(inp(), m, 0.0, border(self.get_u32(1, 0)), [b.l, b.t, b.r, b.b], self.out_precision());
                }
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::affine_at(inp(), m, interp(self.get_u32(0, 1)), border(self.get_u32(1, 0)), origin, true))
            }
            Kind::Transform3D | Kind::Perspective3D => {
                let m = self.render_m44().unwrap();
                // A Border of a bitmap drawn NEAREST or LINEAR folds into the transform's sampler, which reads the bitmap itself
                // under the Border's modes over the request rect ([`tfx::Input::folded`]; VM DDI of r46 46028's LINEAR perspective
                // of a WRAP x MIRROR Border of a 7x16 bitmap: one quad over the 96x32 target, its 1/7 x 1/16 texel step).
                let mode = self.get_u32(0, 1);
                let fold = match &d.inputs[0] { Input::Effect(e) if !highp && mode <= 1 => e.border_of_bitmap(), _ => None };
                let folded = fold.as_ref().map(|(bm, modes)| tfx::Input::new(bm, 0, 0).folded(*modes));
                let input = *folded.as_ref().unwrap_or_else(inp);
                // A perspective's LINEAR or ANISOTROPIC read of an unbounded input, drawn over the request with its texcoords formed
                // in the shader, rounds its filtered texel to the byte (VM: r46 46028's perspectives of a WRAP x MIRROR Border, half
                // their channels a byte above the truncation). Over a bounded input its pass only samples and truncates it, as an
                // affine matrix's read does (VM DDI of r46 46180's HARD ANISOTROPIC perspective of a bitmap drawn MULTI_SAMPLE_LINEAR
                // at 72 dpi: a pass-through pixel shader where 46028's computes its texcoords; probes of it, of a HueRotation of the
                // bitmap under it, LINEAR and SOFT, every channel a byte high, 332-383 px to 0-231; fx-transform-12-perspective,
                // fx-boundary-horizon-aniso and fx-boundary-*-aniso). A point-wise effect linked into the pass keeps it unrounded (below).
                // ponytail: a CLAMP x CLAMP Border's fold is taken as that clamped read, unprobed.
                let clamped_fold = fold.as_ref().is_some_and(|(_, modes)| *modes == [0, 0]);
                let input = if !highp && (unbounded_in || fold.is_some()) && !clamped_fold && matches!(mode, 1 | 4) && (m[3] != 0.0 || m[7] != 0.0) { input.with_float_output() } else { input };
                // Its LINEAR and MULTI_SAMPLE_LINEAR taps read a plain bitmap at that bitmap's own Q8 addressing (WARP's, rounding
                // an axis that is not a power of two), as a Scale's do (VM probes of r47 47621's Transform3D of a 15x16 bitmap:
                // MSL 365 px and LINEAR 380 to 0; NEAREST, CUBIC and ANISOTROPIC already exact), at any DPI of the bitmap (VM probes
                // of r46 46180's perspective of a bitmap a 72-dpi context compensates, drawn LINEAR, HARD and SOFT: 189 and 231 px to
                // 1 and 0).
                let input = if linked && matches!(mode, 1 | 3 | 4) { input.with_float_output() } else { input };
                let input = if matches!(mode, 1 | 3) && matches!(&d.inputs[0], Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM) { input.with_warp_rounding() } else { input };
                // A CUBIC read of an effect's output samples its power-of-two atlas, its Q8 address floored (VM DDI of probes of r46
                // 46924's CUBIC HARD perspective and dj8's of 46347's CUBIC HARD 3D transform: the adjugate shader's texel step
                // 1/512; the 3D transform 375 px ±1 to 5).
                // Its quad's texcoords are the input's two texels in from the atlas's corner, past its clamped apron (the same DDI: `tc/512 + 2/512`).
                let input = if mode == 2 && fold.is_none() && matches!(&d.inputs[0], Input::Effect(_)) { input.in_atlas().with_texture_offset([-2, -2]) } else { input };
                // An ANISOTROPIC read of an unbounded input draws over the request ([`tfx::Input::with_request_quad`]).
                // ponytail: a fractional placement drawn straight onto the target keeps its projected quad; natively it renders
                // into an atlas first (r46 46028's SOURCE_OUT crop, 11 px worse over the request).
                let input = if mode == 4 && unbounded_in && origin == [0.0; 2] { input.with_request_quad() } else { input };
                let clip = [viewport.l as f32, viewport.t as f32, viewport.r as f32, viewport.b as f32];
                // An ANISOTROPIC pass reads its derivatives over its own target's pixel pairs, that target's texel (0, 0) the
                // realized rect's corner ([`tfx::projective_rect_at_frame`]). ponytail: the other filters keep the effect's frame.
                // One with a finite rect under a draw that resamples it (MULTI_SAMPLE_LINEAR, ANISOTROPIC) draws a texel in from
                // its atlas's corner, its texel (0, 0) that rect's corner less one (VM DDI and JIT traces of a reduction of r46 46180's
                // HARD perspective of a 22x20 bitmap under a HueRotation drawn MULTI_SAMPLE_LINEAR: the pass over its rect [-12, 16,
                // 8, 40] at (1, 1) of a 512 atlas; 185 px to 21), HARD or SOFT (VM DDI of a SOFT probe of it: the pass over its rect
                // [-13, 14, 8, 41] at (1, 1); SOFT probes at 72, 96 and 144 dpi 82-204 px to 0-2). NEAREST and LINEAR draws keep the realized frame (VM probes at whole
                // offsets, 72 and 96 dpi), and so does an ANISOTROPIC one drawn whole at 96 dpi straight onto the target.
                if mode == 4 && origin == [0.0; 2] {
                    let frame = match self.matrix_output_bounds() {
                        Some(Some(r)) if RESAMPLED_DRAW.with(|c| c.get()) && r.l < r.r && r.t < r.b => [r.l as f32 - 1.0, r.t as f32 - 1.0],
                        _ => [ox, oy],
                    };
                    let cells = builtin::transform::PROJECTIVE_ROOT.with(|c| c.get() == Some(Rc::as_ptr(&self.0) as usize));
                    builtin::transform::PROJECTIVE_ENABLED.with(|c| c.set(cells));
                    let out = tfx::to_bitmap_precision(w, h, ox, oy, highp || linked, tfx::projective_rect_at_frame(&input, m, interp(mode), border(self.get_u32(1, 0)), clip, frame));
                    builtin::transform::PROJECTIVE_ENABLED.with(|c| c.set(false));
                    return out;
                }
                tfx::to_bitmap_precision(w, h, ox, oy, highp || linked, tfx::projective_rect_at(&input, m, interp(mode), border(self.get_u32(1, 0)), origin, Some(clip)))
            }
            Kind::Turbulence => {
                let o = self.get_v2(0, [0.0, 0.0]);
                let s = self.get_v2(1, [0.0, 0.0]);
                let rect = [o[0].round() as i32, o[1].round() as i32, (o[0] + s[0]).round() as i32, (o[1] + s[1]).round() as i32];
                let turb = tfx::Turbulence::new(self.get_i32(4, 0), self.get_v2(2, [0.01, 0.01]), self.get_u32(3, 1) as i32, self.get_u32(5, 0) == 0, rect);
                tfx::to_bitmap_precision(w, h, ox, oy, highp, move |x, y| turb.eval(x, y))
            }
            Kind::PointDiffuse => {
                let ss = self.get_f32(2, 1.0);
                let light = tfx::Light::Point { position: self.get_v3(0, [0.0; 3]), surface_scale: ss };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::diffuse(inp(), light, scale3(self.get_v3(3, [1.0; 3]), self.get_f32(1, 1.0)), ss))
            }
            Kind::DistantDiffuse => {
                let ss = self.get_f32(3, 1.0);
                let light = tfx::Light::Distant { direction: tfx::distant_direction(self.get_f32(0, 0.0), self.get_f32(1, 0.0)) };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::diffuse(inp(), light, scale3(self.get_v3(4, [1.0; 3]), self.get_f32(2, 1.0)), ss))
            }
            Kind::SpotDiffuse => {
                let (pos, ss) = (self.get_v3(0, [0.0; 3]), self.get_f32(5, 1.0));
                let (cos_outer, cos_inner) = tfx::spot_cone_cosines(self.get_f32(3, 90.0));
                let light = tfx::Light::Spot {
                    position: pos,
                    surface_scale: ss,
                    axis: tfx::spot_axis(pos, self.get_v3(1, [0.0; 3])),
                    focus: self.get_f32(2, 1.0),
                    cos_outer,
                    cos_inner,
                };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::diffuse(inp(), light, scale3(self.get_v3(6, [1.0; 3]), self.get_f32(4, 1.0)), ss))
            }
            Kind::PointSpecular => {
                let ss = self.get_f32(3, 1.0);
                let light = tfx::Light::Point { position: self.get_v3(0, [0.0; 3]), surface_scale: ss };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::specular(inp(), light, scale3(self.get_v3(4, [1.0; 3]), self.get_f32(2, 1.0)), self.get_f32(1, 1.0), ss))
            }
            Kind::DistantSpecular => {
                let ss = self.get_f32(4, 1.0);
                let dir = tfx::distant_direction(self.get_f32(0, 0.0), self.get_f32(1, 0.0));
                let light = tfx::Light::Distant { direction: tfx::distant_halfway(dir) };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::specular(inp(), light, scale3(self.get_v3(5, [1.0; 3]), self.get_f32(3, 1.0)), self.get_f32(2, 1.0), ss))
            }
            Kind::SpotSpecular => {
                let (pos, ss) = (self.get_v3(0, [0.0; 3]), self.get_f32(6, 1.0));
                let (cos_outer, cos_inner) = tfx::spot_cone_cosines(self.get_f32(3, 90.0));
                let light = tfx::Light::Spot {
                    position: pos,
                    surface_scale: ss,
                    axis: tfx::spot_axis(pos, self.get_v3(1, [0.0; 3])),
                    focus: self.get_f32(2, 1.0),
                    cos_outer,
                    cos_inner,
                };
                tfx::to_bitmap_precision(w, h, ox, oy, highp, tfx::specular(inp(), light, scale3(self.get_v3(7, [1.0; 3]), self.get_f32(5, 1.0)), self.get_f32(4, 1.0), ss))
            }
            // Only the `is_realized_transform` kinds reach here (realize_rect dispatches on that); a
            // non-matching kind bakes to a transparent output rather than panicking.
            _ => tfx::to_bitmap_precision(w, h, ox, oy, highp, |_, _| [0.0; 4]),
        }
    }

    /// The 3D LUT bound to a `LookupTable3D` effect, or an identity LUT if none is set.
    fn lut3d(&self) -> Rc<Lut3d> {
        self.0.borrow().lut.clone().unwrap_or_else(|| Rc::new(Lut3d::identity()))
    }

    /// Realise the output over `b` as premultiplied RGBA **f32** (no 8-bit quantisation), for a float
    /// (HDR) target where the extended range must survive. Colour effects use the plain `eval` path,
    /// which is exact; affine/filter/realized-transform kinds retain their declared precision.
    fn realize_rect_f32(&self, b: Rect, origin: [f32; 2]) -> Vec<[f32; 4]> {
        let prev = FLOAT_DRAWN.with(|c| c.replace(float_root(self)));
        let out = self.realize_rect_f32_inner(b, origin);
        FLOAT_DRAWN.with(|c| c.set(prev));
        out
    }

    fn realize_rect_f32_inner(&self, b: Rect, origin: [f32; 2]) -> Vec<[f32; 4]> {
        let (w, h) = (b.width() as usize, b.height() as usize);
        let kind = self.0.borrow().kind;
        if kind == Kind::Affine2D || kind == Kind::Straighten || kind.is_filter() || is_realized_transform(kind) {
            let bmp = self.realize_rect_at(b, origin);
            return (0..w * h).map(|i| bitmap_texel(&bmp, (i % w) as i32, (i / w) as i32)).collect();
        }
        let mut out = Vec::with_capacity(w * h);
        for py in 0..h as i32 {
            for px in 0..w as i32 {
                out.push(self.eval(b.l + px, b.t + py));
            }
        }
        out
    }

    fn affine_input(&self, highp: bool, request: Rect) -> (Bitmap, i32, i32, [f32; 6], bool, Option<([i32; 4], [i64; 4], [i32; 4])>) {
        use builtin::transform as tfx;
        let mut matrix = self.affine_matrix();
        // An unbounded input (a Border's) is realized where the transform reads it: the draw's viewport mapped back
        // through the matrix and grown by the resampler's reach (a HIGH_QUALITY_CUBIC pre-scale's taps too), not the
        // viewport itself, which a rotation or scale moves off most of what the draw samples.
        let ib = input_bounds(&self.0.borrow().inputs[0]);
        let unbounded = ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX;
        let det = matrix[0] * matrix[3] - matrix[1] * matrix[2];
        // A HIGH_QUALITY_CUBIC one that prefilters takes its need back from its request instead, each prefilter pass
        // drawn over what the next asks of it: the cubic's input the request's pixel centres mapped back through the rest
        // of the matrix, and each pass's input that mapped back through its scale (VM DDI of r30 42513's rotated Affine2D
        // of a CLAMP x WRAP Border asked [-8, 15) x [-110, 25): the x pass 81x244 over [-57, 24) x [-193, 51), the y pass
        // over [-57, 24) x [-108, 27) at the atlas origin, both under the forward spans' [-59, 25)).
        let kept = (unbounded && self.0.borrow().kind == Kind::Affine2D && self.get_u32(0, 1) == 5 && hq_prescale_factor(matrix).iter().any(|s| *s < 1.0))
            .then(|| crate::context::hq_kept_need(matrix, [request.l, request.t, request.r, request.b])).flatten();
        let need = if let Some((_, n)) = kept { Some(Rect { l: n[0], t: n[1], r: n[2], b: n[3] }) } else { (unbounded && det != 0.0 && det.is_finite()).then(|| {
            // Asked for a finite rect (a Scale's need of it, in its own frame), the transform reads its input under that rect, not
            // under the draw's viewport (VM probes of r46 46640's chain: a Scale of a rotated Affine2D of a Flood drew nothing, the
            // target filled natively).
            let finite = NESTED_NEED.with(|c| c.get()) && request.l != i32::MIN && request.t != i32::MIN && request.r != i32::MAX && request.b != i32::MAX && !beyond_realize_cap(request);
            let v = if finite { request } else { DRAW_VIEWPORT.with(|v| v.get()).unwrap_or(Rect { l: -1024, t: -1024, r: 1024, b: 1024 }) };
            let m = matrix;
            let back = |x: f32, y: f32| [(m[3] * (x - m[4]) - m[2] * (y - m[5])) / det, (-m[1] * (x - m[4]) + m[0] * (y - m[5])) / det];
            let c = [back(v.l as f32, v.t as f32), back(v.r as f32, v.t as f32), back(v.l as f32, v.b as f32), back(v.r as f32, v.b as f32)];
            let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
            let f = hq_prescale_factor(m);
            let reach = 4.0 + if self.get_u32(0, 1) == 5 { (4.0 / f[0].min(f[1]).max(0.01)).ceil() } else { 0.0 };
            let clampi = |v: f32| v.clamp(-(1 << 24) as f32, (1 << 24) as f32) as i32;
            Rect { l: clampi((lo(0) - reach).floor()), t: clampi((lo(1) - reach).floor()), r: clampi((hi(0) + reach).ceil()), b: clampi((hi(1) + reach).ceil()) }
        }) };
        // An ANISOTROPIC one asks for the bounding box of its request mapped back, which its level grid grows, as a Scale's
        // does (`realize_transform`).
        let finite = request.l != i32::MIN && request.t != i32::MIN && request.r != i32::MAX && request.b != i32::MAX && !beyond_realize_cap(request);
        let mip = (unbounded && kept.is_none() && finite && self.0.borrow().kind == Kind::Affine2D && self.get_u32(0, 1) == 4)
            .then(|| Some((unbounded_need(matrix, [request.l, request.t, request.r, request.b], 4)?, mip_margin(matrix)?))).flatten();
        let need = mip.map_or(need, |(n, g)| Some(Rect { l: n[0].saturating_sub(g), t: n[1].saturating_sub(g), r: n[2].saturating_add(g), b: n[3].saturating_add(g) }));
        // Asked for a finite rect, a CUBIC one reads its unbounded input over the taps of that rect's pixel centres
        // ([`unbounded_need`]), as d2d1 sizes the intermediate (the same DDI: the Tile over [-31, 48) x [-22, 15), the
        // pre-scale over [-12, 19) x [-55, 34)).
        // ponytail: CUBIC only; the other modes keep the mapped request grown by 4.
        // A kernel-unit stage's post-scale reads its lit pass so too, under its own filter's taps, a magnifying
        // HIGH_QUALITY_CUBIC as CUBIC (VM DDIs: r46 46585's PointDiffuse at kernel unit (2.66, 1.52) at 120 dpi, HQ, the lit pass
        // over [20, -27) x [33, -16), the cubic taps of the post's request; the suite's point-diffuse-tile-120dpi-kernel-stage
        // alike; point-diffuse-tile-kernel-stage-pre-scale-reads-lit-need's LINEAR stage, the LINEAR taps).
        let mode = self.get_u32(0, 1);
        let staged_post = self.0.borrow().kind == Kind::Affine2D && matches!(&self.0.borrow().inputs[0], Input::Effect(e) if is_lighting(e.0.borrow().kind) && e.0.borrow().props.contains_key(&STAGED))
            && (mode <= 3 || (mode == 5 && matrix[0].abs() >= 1.0 && matrix[3].abs() >= 1.0));
        let need = if unbounded && finite && ((NESTED_NEED.with(|c| c.get()) && self.0.borrow().kind == Kind::Affine2D && mode == 2) || staged_post) {
            unbounded_need(matrix, [request.l, request.t, request.r, request.b], if mode == 5 { 2 } else { mode }).map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] }).or(need)
        } else { need };
        let mip = mip.map(|(n, _)| (n, [ib.l as i64, ib.t as i64, ib.r as i64, ib.b as i64], [request.l, request.t, request.r, request.b]));
        // This postscale reads a copied source slot. The upstream light pass was drawn over the
        // broader filter request; its source slot contains only the cubic taps of the postscale's
        // visible request. Rendering the light pass again at the narrow size changes its pixels.
        let broad = (staged_post && !highp && LIGHT_POST_FRAME.with(|v| v.get())
            .is_some_and(|(id, _)| id == Rc::as_ptr(&self.0) as usize))
            .then(|| DRAW_VIEWPORT.with(|v| v.get()).and_then(|r| {
                unbounded_need(matrix, [r.l, r.t, r.r, r.b], mode)
                    .map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] })
            })).flatten();
        let (mut input, mut ox, mut oy) = match broad.or(need) {
            Some(r) => realize_input_at(&self.0.borrow().inputs[0], r, highp),
            None if highp => realize_input_hp(&self.0.borrow().inputs[0]),
            None => realize_input(&self.0.borrow().inputs[0]),
        };
        if let (Some(narrow), Some(full)) = (need, broad) {
            if [full.l, full.t, full.r, full.b] != [narrow.l, narrow.t, narrow.r, narrow.b]
                && input.format == DXGI_FORMAT_B8G8R8A8_UNORM && !beyond_realize_cap(narrow) {
                let mut px = vec![0u8; narrow.width() as usize * narrow.height() as usize * 4];
                for y in 0..narrow.height() as i32 {
                    for x in 0..narrow.width() as i32 {
                        let (sx, sy) = (narrow.l + x - ox, narrow.t + y - oy);
                        if sx >= 0 && sy >= 0 && sx < input.width as i32 && sy < input.height as i32 {
                            let src = (sy as usize * input.width as usize + sx as usize) * 4;
                            let dst = (y as usize * narrow.width() as usize + x as usize) * 4;
                            px[dst..dst + 4].copy_from_slice(&input.premul_bgra[src..src + 4]);
                        }
                    }
                }
                input.width = narrow.width();
                input.height = narrow.height();
                input.premul_bgra = px;
                ox = narrow.l;
                oy = narrow.t;
            }
        }
        if self.0.borrow().kind == Kind::Affine2D && self.get_u32(0, 1) == 5 {
            let border = tfx::Border::from_mode(self.get_u32(1, 0));
            // Native's HIGH_QUALITY_CUBIC affine transform prefilters each shrinking matrix column before cubic placement.
            let mut prefiltered = false;
            let factor = hq_prescale_factor(matrix);
            // The prescale is a Scale effect given this transform's own sharpness and border mode.
            let sharpness = self.get_f32(3, 0.0).clamp(0.0, 1.0);
            for axis in 0..2 {
                let j = axis * 2;
                let scale = factor[axis];
                if scale < 1.0 {
                    let mut out = [ox, oy, ox + input.width as i32, oy + input.height as i32];
                    (out[axis], out[axis + 2]) = match kept {
                        Some((m, _)) => (m[axis], m[axis + 2]),
                        None => hq_prescale_span(out[axis], out[axis + 2], scale, border == tfx::Border::Hard),
                    };
                    let view = tfx::Input::new(&input, ox, oy);
                    let view = if prefiltered { view.in_atlas() } else { view };
                    input = tfx::hq_downscale_axis(&view, axis, scale, 0.0, sharpness, border, out, self.out_precision());
                    prefiltered = true;
                    ox = out[0]; oy = out[1];
                    // d2d1 forms the remaining transform as diag(1/sx, 1/sy)·M (a Matrix4x4F product), so the row
                    // multiplies by the factor's reciprocal (VM: a 45° HQ draw's vertices and inverse, r27 32499).
                    let k = 1.0 / scale;
                    matrix[j] *= k;
                    matrix[j + 1] *= k;
                }
            }
        }
        (input, ox, oy, matrix, kept.is_some(), mip)
    }

    /// Affine resample: realize the input and filter through WARP's triangle attributes,
    /// with transparent SOFT borders or clamped HARD borders.
    fn realize_affine_axis_hq(&self, out: Rect) -> Option<Bitmap> {
        let m = self.affine_matrix();
        if self.0.borrow().kind != Kind::Affine2D || self.get_u32(0, 1) != 5
            || m[1] != 0.0 || m[2] != 0.0 || m[0] <= 0.0 || m[3] <= 0.0 || (m[0] >= 1.0 && m[3] >= 1.0) { return None; }
        // Native axis-aligned affine HQ collapses to the same Scale passes (DDI edge-affine-mixed).
        // An unbounded input (a Tile's, a Flood's) is realized where the passes read it: the output rect mapped back
        // through the scale, grown by the prefilter's reach (as `affine_input` asks of one), not the draw's viewport, which
        // a shrink reads past (probe: a HARD HIGH_QUALITY_CUBIC ×(0.38, 0.66) shrink of a Tile clamped to its edge texel
        // from a third of the way across).
        let ib = input_bounds(&self.0.borrow().inputs[0]);
        let unbounded = ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX;
        let (bitmap, ox, oy) = if unbounded {
            let f = hq_prescale_factor(m);
            let reach = 4.0 + (4.0 / f[0].min(f[1]).max(0.01)).ceil();
            let clampi = |v: f32| v.clamp(-(1 << 24) as f32, (1 << 24) as f32) as i32;
            let back = |v: i32, s: f32, t: f32| (v as f32 - t) / s;
            let need = Rect {
                l: clampi((back(out.l, m[0], m[4]) - reach).floor()), t: clampi((back(out.t, m[3], m[5]) - reach).floor()),
                r: clampi((back(out.r, m[0], m[4]) + reach).ceil()), b: clampi((back(out.b, m[3], m[5]) + reach).ceil()),
            };
            realize_input_at(&self.0.borrow().inputs[0], need, self.hp().is_some())
        } else if self.hp().is_some() { realize_input_hp(&self.0.borrow().inputs[0]) } else { realize_input(&self.0.borrow().inputs[0]) };
        let input = builtin::transform::Input::new(&bitmap, ox, oy);
        Some(builtin::transform::hq_downscale(&input, m, 0.0, builtin::transform::Border::from_mode(self.get_u32(1, 0)), [out.l, out.t, out.r, out.b], self.out_precision()))
    }

    /// An axis-aligned, positive-scale 2D affine transform samples as the Scale effect does, in every
    /// interpolation mode (the mixed/one-axis sampler sweep: 40 native captures), extending the HQ
    /// collapse above.
    fn affine_is_axis_scale(&self, m: [f32; 6]) -> bool {
        self.0.borrow().kind == Kind::Affine2D && m == self.affine_matrix() && m[1] == 0.0 && m[2] == 0.0 && m[0] > 0.0 && m[3] > 0.0
    }

    fn realize_affine(&self, out: Rect, data: &mut [u8], origin: [f32; 2]) {
        if let Some(bitmap) = self.realize_affine_axis_hq(out) { data.copy_from_slice(&bitmap.premul_bgra); return; }
        let straight = self.0.borrow().props.contains_key(&STRAIGHT);
        for (i, c) in self.affine_pixels(out, origin, false).into_iter().enumerate() {
            let c = if straight && c[3] > 0.0 { [c[0] / c[3], c[1] / c[3], c[2] / c[3], (c[3] * 255.0 + 1.0 / 256.0).floor() / 255.0] } else { c };
            store(data, i * 4, c);
        }
    }

    /// [`realize_affine`] above 8bpc: retain float input, filtering, and output precision.
    fn realize_affine_hp(&self, out: Rect, origin: [f32; 2]) -> Vec<[f32; 4]> {
        if let Some(bitmap) = self.realize_affine_axis_hq(out) {
            return (0..out.width() * out.height()).map(|i| bitmap.texel_rgba((i % out.width()) as i32, (i / out.width()) as i32)).collect();
        }
        self.affine_pixels(out, origin, true)
    }

    /// A HARD HIGH_QUALITY_CUBIC 2D affine transform's matrix-transform output: the transformed input rect's bounding box,
    /// the pixels whose centres it holds (d2d1's top-left rounding). `None` for any other effect or an unbounded input.
    /// ponytail: the raw matrix and input rect; the prescale's own rect and matrix would only move a pixel-centre tie.
    pub(crate) fn hq_hard_rect(&self) -> Option<Rect> {
        if self.0.borrow().kind != Kind::Affine2D || self.get_u32(0, 1) != 5 || self.get_u32(1, 0) != 1 {
            return None;
        }
        let ib = input_bounds(&self.0.borrow().inputs[0]);
        if ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX {
            return None;
        }
        let m = self.affine_matrix();
        let c = [(ib.l, ib.t), (ib.r, ib.t), (ib.l, ib.b), (ib.r, ib.b)].map(|(x, y)| {
            let (x, y) = (x as f32, y as f32);
            [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
        });
        let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let e = |v: f32| (v - 0.5).ceil() as i32;
        Some(Rect { l: e(lo(0)), t: e(lo(1)), r: e(hi(0)), b: e(hi(1)) })
    }

    /// Where an unbatched slow-path draw's intermediate holds this HIGH_QUALITY_CUBIC transform's output, in effect pixels.
    /// Such a graph's intermediates get their own textures, each placed as d2d1 sizes a lone intermediate: the content
    /// (the request within the output rect) a texel in on a side where the request reaches past it, flush otherwise; its prescaled input sits at its texture's origin, the clamp addressing standing in for the left and
    /// top border cells. The texture origin then sets the triangle planes the cubic samples through (VM: r27 32499's
    /// DEST_ATOP draw, its HQ pass at slot (−8, +3) and the input unpadded; JIT trace of the cubic kernel, 94.53 of 255
    /// against SOURCE_OVER's 94.49 at the same pixel).
    /// ponytail: a small request (the one-texel margin case) and a HARD border only.
    fn hq_slot_origin(&self) -> Option<[i32; 2]> {
        let (id, r) = HQ_SLOW_REQ.with(|c| c.get())?;
        if id != Rc::as_ptr(&self.0) as usize {
            return None;
        }
        self.hq_slot(r)
    }

    /// [`Self::hq_slot_origin`] for request `r`.
    fn hq_slot(&self, r: Rect) -> Option<[i32; 2]> {
        let o = self.hq_hard_rect()?;
        Some([r.l.max(o.l - 1), r.t.max(o.t - 1)])
    }

    /// The 2D affine transform's output over `out`, row by row, at any precision (`highp` keeps the float input and
    /// output): the transformed input quad, transparent outside it.
    fn affine_pixels(&self, out: Rect, origin: [f32; 2], highp: bool) -> Vec<[f32; 4]> {
        let (inp, iox, ioy, m, kept, mip) = self.affine_input(highp, out);
        let det = m[0] * m[3] - m[1] * m[2];
        let (linear, soft) = self.affine_sampling();
        let mode = self.get_u32(if self.0.borrow().kind == Kind::Straighten { 2 } else { 0 }, 1);
        // An effect input under a SOFT border (a lighting one is below) is an intermediate the graph renders into an atlas
        // texture over what the transform asks of it ([`affine_need`]), the request at the atlas origin (VM DDI of a
        // ColorMatrix under a rotated Affine2D: drawn whole, the ColorMatrix at (2,2) of a 512 atlas for CUBIC and at (1,1)
        // for LINEAR and ANISOTROPIC; through an image brush's 15x2 tile, at (2,4), (0,2) and (1,2); the transform sampling
        // that atlas; r30 42473's CUBIC and ANISOTROPIC transforms drawn whole 80 and 74 px to 0, the CUBIC brush 1914).
        // A MULTI_SAMPLE_LINEAR one too, over what the draw asks of it (VM DDI of a reduction of r46 46292's HIGH_QUALITY_CUBIC
        // DrawImage of a Straighten of a Tint: the Tint at (1, -1) of its atlas, the need's corner at the origin).
        let effect_input = soft && matches!(mode, 1 | 2 | 3 | 4) && m == self.affine_matrix()
            && matches!(&self.0.borrow().inputs[0], Input::Effect(e) if !is_lighting(e.0.borrow().kind));
        let need = effect_input.then(|| {
            let b = self.bounds();
            let content = [iox, ioy, iox + inp.width as i32, ioy + inp.height as i32];
            let asked = if mode == 3 { DRAW_VIEWPORT.with(|v| v.get()).map_or(out, |v| v.intersect(out)) } else { out };
            affine_need(m, content, [b.l, b.t, b.r, b.b], [asked.l, asked.t, asked.r, asked.b], mode)
        }).flatten();
        // A brush's filtered input occupies the source atlas before a later image draw's pass.
        if effect_input && mode == 3 && BRUSH_RT.with(|c| c.get()).is_some() && !BRUSH_CREATING.with(|c| c.get()) {
            crate::context::FRAME_SET.with(|c| { c.borrow().borrow_mut().alloc(2, inp.width as i32, inp.height as i32); });
        }
        let cubic_input = builtin::transform::Input::new(&inp, iox, ioy);
        let cubic_input = match mip { Some((n, r, q)) => cubic_input.with_mip_need(n, r, q), None => cubic_input };
        let cubic_input = match need { Some(q) => cubic_input.in_atlas().with_texture_offset([q[0] - iox, q[1] - ioy]), None if effect_input => cubic_input.in_atlas(), None => cubic_input };
        // Under a HARD border an ANISOTROPIC transform's effect input is an intermediate too: a power-of-two atlas holding it a
        // texel in, its clamped edge texels around it, which the transform's single tap reads through WARP's plane (VM DDI and
        // atlas readbacks of r30 42189's magnifying ANISOTROPIC Affine2D of a Crop: the Crop's nine-grid at (1, 1) of a 512
        // atlas, every covered texel of the transform's output the floored bilinear of that atlas, truncated).
        let hard_fx = !soft && mode == 4 && m == self.affine_matrix() && matches!(&self.0.borrow().inputs[0], Input::Effect(_));
        let cubic_input = if hard_fx { cubic_input.in_atlas().with_texture_offset([-1, -1]) } else { cubic_input };
        // Under a HARD border a CUBIC transform reads its effect input from the power-of-two atlas that intermediate sits in,
        // its Q8 address floored, as a CUBIC 3D transform's does (the same DDI: the pre-scale's texcoords over 512 at the
        // Tile's corner; a probe of the PointDiffuse of the Tile 40 px to 2). A lighting input takes the rule below.
        let cubic_input = if !soft && mode == 2 && m == self.affine_matrix() && matches!(&self.0.borrow().inputs[0], Input::Effect(e) if !is_lighting(e.0.borrow().kind)) { cubic_input.in_atlas() } else { cubic_input };
        // A LINEAR transform is one texture read, which WARP stores as the 8-bit bilinear truncated to the byte even into a float
        // intermediate, as a pure-copy custom shader does (VM g59: a ×0.75 and a ×1.5×1.25 LINEAR Affine2D at precision 5,
        // 168 and 404 px Δ1 to 0; exact at precision 1). Drawn straight into a float target it keeps the fraction (the
        // sampler-sweep *-byte-float-target-*-linear scenes).
        let float = self.0.borrow().props.contains_key(&STRAIGHT) || LINK_FLOAT.with(|c| c.get());
        let cubic_input = if float || (highp && (mode != 1 || self.float_drawn())) { cubic_input.with_float_output() } else { cubic_input };
        // A direct bitmap input rounds its Q8 address at a non-power-of-two size, as `realize_transform`'s does; an
        // intermediate sits in a power-of-two atlas and floors (VM probes: an identity LINEAR transform of a 13x11
        // bitmap read each texel 1/256 toward its up-left neighbour when floored; 16x16 exact either way).
        let is_bitmap = matches!(&self.0.borrow().inputs[0], Input::Bitmap(_));
        let cubic_input = if is_bitmap { cubic_input.with_warp_rounding() } else { cubic_input };
        let slot = self.hq_slot_origin();
        let cubic_input = if m != self.affine_matrix() { cubic_input.in_atlas().with_texture_offset(if slot.is_some() || kept { [0; 2] } else { [-2; 2] }) } else { cubic_input };
        let origin = slot.map_or(origin, |t| [origin[0] - t[0] as f32, origin[1] - t[1] as f32]);
        // A lighting output is an intermediate WARP renders into an atlas texture (power of two, at least 512), and the
        // lighting stage's post-scale normalizes its texcoords by that texture: a pixel centre on a texel edge lands on
        // it exactly (sc78, sc82: NEAREST took the lower texel there, CUBIC was 1 off).
        // ANISOTROPIC's mip path takes a separate atlas input.
        let atlas = matches!(mode, 0 | 1 | 2 | 5) && matches!(&self.0.borrow().inputs[0], Input::Effect(e) if is_lighting(e.0.borrow().kind));
        let cubic_input = if atlas { cubic_input.in_atlas() } else { cubic_input };
        let axis_scale = self.affine_is_axis_scale(m);
        // Realized as an image brush's effect over an effect input, the transform draws into the brush's atlas with the
        // request at its origin, and WARP clips its quad to that render target before it fits the texcoord planes (VM DDI of
        // r30 42473's LINEAR brush tile: the quad's corners above the atlas's top edge clipped, every texel of the tile equal
        // only so; its ANISOTROPIC tile probes 678 px to 0).
        // Over a bitmap input the transform's strip goes into the frame's atlas set beside the batch's earlier intermediates,
        // its viewport offset by that slot (VM DDIs: r30 42651's strip at (11,0) beside an HQ DrawBitmap's pass, 42947's at
        // (46,0) beside an HQ brush's output), so it takes the clip at the request only as the set's first intermediate
        // (r30 42859 460 px to 0, 42947 9 to 0).
        // A strip the set already holds renders again beside it, clipped and fitted in its slot's frame (VM DDI of r30 42759:
        // the HQ Affine2D brush strip's quad offset by (5, 2) for its first fill, by (18, 2) at (13, 0) for the next).
        // ponytail: any other strip past the set's first is drawn unclipped; place it by the set's slots when a seed needs it.
        let slot = BRUSH_SLOT.with(|c| c.get()).filter(|_| is_bitmap && !effect_input);
        let mut brush_origin = None;
        let clip = BRUSH_RT.with(|c| c.get()).filter(|r| (effect_input || (is_bitmap && (slot.is_some() || BRUSH_AT_ORIGIN.with(|c| c.get()))))
            && [r.l, r.t, r.r, r.b] == [out.l, out.t, out.r, out.b] && origin == [0.0; 2]).map(|r| {
            let s = (r.width().max(r.height()) as u32).next_power_of_two().max(512) as f32;
            let base = slot.map_or([r.l, r.t], |sl| [r.l - sl[0], r.t - sl[1]]);
            if slot.is_some() { brush_origin = Some([-(base[0] as f32), -(base[1] as f32)]); }
            [base[0] as f32, base[1] as f32, base[0] as f32 + s, base[1] as f32 + s]
        });
        // A DrawImage's MULTI_SAMPLE_LINEAR transform of a bitmap draws once into its intermediate, the request at its origin,
        // and WARP clips the quad to that render target before it fits the planes (VM DDI of r30 42461's transform, replayed
        // by 3cag: the quad's top above the request and its left vertex at x -0.17 clipped).
        // ponytail: CUBIC (42887's HARD one) moved nothing, and a draw through an image rectangle (r30 42776) takes another
        // frame; both left unclipped.
        // Its planes are fitted and evaluated in that render target's frame, the request's corner at its origin.
        // Drawn at a fractional position (CUBIC, or HIGH_QUALITY_CUBIC through its CUBIC transform), the draw's intermediate
        // starts at [`DRAW_ORIGIN`], the request's corner less the HQ border, and the quad is clipped there the same way (VM:
        // r30 42461's transform drawn CUBIC and HIGH_QUALITY_CUBIC at (22.91, -7.78) under DEST_OUT, DEST_IN and SOURCE_OVER,
        // its top rows 22 to 133 px off fitted in the device frame).
        let frame = DRAW_ORIGIN.with(|o| o.get()).filter(|_| origin != [0.0; 2]);
        // A rotated LINEAR transform of a bitmap drawn so takes the same framed quad (VM: r30 42860's drawn CUBIC at
        // (58.14, 37.29) at 72 dpi, 217 px ±2 through the exact inverse).
        // So does a rotated NEAREST one: its quad is snapped and its pixel centres tested in the intermediate's frame, not the
        // device's fractional one (VM DDI of r30 42878's NEAREST Affine2D drawn HIGH_QUALITY_CUBIC at 144 dpi: the pass framed
        // at (-3, -9), a bottom texel whose centre lies 0.0003 px inside the snapped edge there drawn; 9 px to 0).
        // So does a HIGH_QUALITY_CUBIC one that does not prescale (VM DDI of r30 42759's HARD one drawn CUBIC under
        // DESTINATION_OVER at (0, 29.44): its quad fitted in its atlas, the output a texel in; three texels ±1 fitted in the
        // device frame).
        // Through an image rectangle drawn ANISOTROPIC the intermediate is framed at the need's corner ([`CROP_FRAME`]).
        let crop_frame = CROP_FRAME.with(|c| c.get()).filter(|_| origin == [0.0; 2]);
        let frame = frame.or(crop_frame);
        let own = clip.is_none() && (matches!(mode, 3 | 4) || (mode == 2 && MSL_FRAMED.with(|c| c.get())) || (matches!(mode, 0 | 1) && frame.is_some() && (m[1] != 0.0 || m[2] != 0.0))
            || (mode == 5 && frame.is_some() && !kept && m == self.affine_matrix())) && (is_bitmap || (effect_input && mode == 3)) && BRUSH_RT.with(|c| c.get()).is_none()
            && (origin == [0.0; 2] || frame.is_some()) && (IMAGE_CROP.with(|c| c.get()).is_none() || MSL_FRAMED.with(|c| c.get()) || crop_frame.is_some());
        // Drawn straight onto the target (d2d1's whole-pixel fast path), the quad is the vertex buffer's, unclipped, and WARP
        // clips it to the target's viewport, fitting its planes in device pixels (VM DDI: a rotated MULTI_SAMPLE_LINEAR
        // transform at 72 dpi drawn NEAREST at a whole offset, its far corners past the 96x64 target; 247 px to 0 so, 163
        // unclipped).
        let (clip, origin) = if let Some(t) = DIRECT_DRAW.with(|c| c.get()).filter(|_| own) {
            (Some([t.l as f32, t.t as f32, t.r as f32, t.b as f32]), [-(t.l as f32), -(t.t as f32)])
        } else if own {
            // The request is the draw's visible region within the output.
            let req = DRAW_VIEWPORT.with(|v| v.get()).map_or(out, |v| v.intersect(out));
            let at = frame.unwrap_or([req.l, req.t]);
            // An empty or huge request (r27 32512) saturates rather than wrapping.
            let n = req.r.saturating_sub(at[0]).max(req.b.saturating_sub(at[1])).max(0) as u32;
            let s = n.checked_next_power_of_two().unwrap_or(1 << 31).max(512) as f32;
            (Some([at[0] as f32, at[1] as f32, at[0] as f32 + s, at[1] as f32 + s]), [-(at[0] as f32), -(at[1] as f32)])
        } else if let Some(Prop::V2(g)) = self.0.borrow().props.get(&GUTTER).filter(|_| clip.is_none() && origin == [0.0; 2]) {
            (clip, [g[0] - out.l as f32, g[1] - out.t as f32])
        } else if let (true, false) = (WHOLE_FRAME.with(|c| c.get()), is_bitmap) {
            let f = frame.unwrap_or([0, 0]);
            // A MULTI_SAMPLE_LINEAR BOUNDED_SOURCE_COPY DrawImage's root transform of an effect renders at its device position in
            // the copy's intermediate, its planes evaluated in that whole-pixel frame, not at the draw's fractional offset (VM DDI
            // and atlas readback of r46 46891's 72-dpi Sharpen stage drawn so: its 0.75 post-scale at (2, 84) of the atlas, a red
            // and an alpha texel a level above the offset frame's, the copy's alpha 1 px off each; under SOURCE_OVER the offset
            // frame's texels hold). So does an ANISOTROPIC one's, which samples the effect redrawn at whole device pixels (VM
            // probes of 46891's ANISOTROPIC draw of that stage alone: 1 px to 0). A DPI stage's post-scale, realized with no draw
            // frame, takes the output's own grid.
            (clip, [-(f[0] as f32), -(f[1] as f32)])
        } else { (clip, brush_origin.unwrap_or(origin)) };
        // A HIGH_QUALITY_CUBIC transform of an unbounded input (a Border's) places its prefiltered input as the request rect
        // drawn into its intermediate, the request's corner at the origin, each corner's texcoord through the inverse of the
        // remaining matrix, (adj·p − p)·step + (p − origin)·step (VM DDI of r30 42513's rotated Affine2D of a CLAMP x WRAP
        // Border: the cubic quad the request [-8, 15) x [-110, 25), its corners' texcoords so; its atlas emulated from the
        // prefilter's within 3 of 3105 texels, 31 off through the transformed quad).
        // So does a LINEAR one of an unbounded effect output, the request at its atlas origin (VM DDI of r46 46535's
        // ConvolveMatrix DPI stage at 72 dpi: its 0.75 scale back drawn over the request [-30, 67) x [-27, 70), each vertex's
        // texcoord so, every texel of that pass exact).
        let ib = input_bounds(&self.0.borrow().inputs[0]);
        let linear_request = mode == 1 && effect_input && need.is_some()
            && (ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX);
        let (cubic_input, clip, origin) = if (kept || linear_request) && self.hq_slot_origin().is_none() && clip.is_none() && !own {
            (cubic_input.with_request_quad(), Some([out.l as f32, out.t as f32, out.r as f32, out.b as f32]), [-(out.l as f32), -(out.t as f32)])
        } else { (cubic_input, clip, origin) };
        // A staged cubic read of a lighting image builds its texture plane at the requested output corners.
        // Reusing the full source quad and clipping it moves an outer Q8 window across a texel boundary.
        let lit_cubic_request = mode == 2 && axis_scale && atlas && origin == [0.0; 2];
        let cubic_input = if lit_cubic_request { cubic_input.with_request_quad() } else { cubic_input };
        let frame = if lit_cubic_request { LIGHT_POST_FRAME.with(|v| v.get()).filter(|(id, _)| *id == Rc::as_ptr(&self.0) as usize).map(|(_, r)| r) } else { None };
        let clip = if lit_cubic_request {
            let r = frame.unwrap_or(out);
            Some([r.l as f32, r.t as f32, r.r as f32, r.b as f32])
        } else { clip };
        let origin = frame.map_or(origin, |r| [-(r.l as f32), -(r.t as f32)]);
        // Clipping refits the plane in the physical atlas frame, where output and source shelves
        // can have different offsets after earlier brush passes.
        let physical = if mode == 3 && effect_input && BRUSH_RT.with(|c| c.get()).is_none() { EFFECT_PLANE_BASE.with(|c| c.get()) } else { None };
        let (cubic_input, origin, clip) = match physical {
            Some((out, src)) => {
                let input = cubic_input.with_atlas_translation(src);
                let origin = [origin[0] + out[0] as f32, origin[1] + out[1] as f32];
                let clip = clip.map(|q| [q[0] - out[0] as f32, q[1] - out[1] as f32, q[2] - out[0] as f32, q[3] - out[1] as f32]);
                (input, origin, clip)
            }
            None => (cubic_input, origin, clip),
        };
        let cubic = builtin::transform::affine_at_clip(&cubic_input, m, builtin::transform::Interp::from_mode(mode), if soft { builtin::transform::Border::Soft } else { builtin::transform::Border::Hard }, origin, axis_scale, clip);
        let w = out.width() as i32;
        (0..out.height() as i32 * w)
            .map(|i| {
                let (sx, sy) = (out.l as f32 + (i % w) as f32 + 0.5, out.t as f32 + (i / w) as f32 + 0.5);
                if det == 0.0 {
                    return [0.0; 4]; // singular: inverse maps every pixel far away → transparent (R1)
                }
                // input DIP = inverse(M) · scenePos; then to the input bitmap's local texel space
                let ix = (m[3] * (sx - m[4]) - m[2] * (sy - m[5])) / det - iox as f32;
                let iy = (-m[1] * (sx - m[4]) + m[0] * (sy - m[5])) / det - ioy as f32;
                // The output is the transformed input quad, not its axis-aligned bbox. HARD border
                // clamps the filter's edge taps, but a pixel whose centre maps outside the input is
                // still off the quad → transparent (fixes `fx-transform-10`). SOFT already zero-fills
                // outside taps, which gives the soft-edge AA, so it needs no gate.
                if !soft && (ix < 0.0 || iy < 0.0 || ix >= inp.width as f32 || iy >= inp.height as f32) {
                    [0.0; 4]
                } else if matches!(mode, 0..=5) {
                    cubic(sx, sy)
                } else {
                    sample(&inp, ix, iy, linear, soft)
                }
            })
            .collect()
    }

    // --- 2C filter family (§ filter spec) -----------------------------------------------------

    /// Emboss as Direct2D builds it: a ColorMatrix whose output alpha is the input's luminance
    /// (0.299 R + 0.587 G + 0.114 B, colour zero) lit by a DistantDiffuse at elevation 50°, azimuth = Direction and
    /// surface scale = Height, at the defaults otherwise (diffuse constant 1, white, unit kernel).
    fn emboss_graph(&self) -> Effect {
        let d = self.0.borrow();
        let node = |kind| {
            let e = Effect::new_in(kind, d.dpi);
            (e.0.borrow_mut().render_precision, e.0.borrow_mut().render_fallback) = (d.render_precision, d.render_fallback);
            e
        };
        let cm = node(Kind::ColorMatrix);
        cm.set_input(0, d.inputs[0].clone());
        let mut m = [0.0f32; 20];
        (m[3], m[7], m[11]) = (0.299, 0.587, 0.114);
        cm.0.borrow_mut().props.insert(0, Prop::M54(m));
        let lit = node(Kind::DistantDiffuse);
        lit.set_input(0, Input::Effect(cm));
        let mut props = lit.0.borrow_mut();
        props.props.insert(0, Prop::F32(self.get_f32(1, 0.0).clamp(0.0, 360.0)));
        props.props.insert(1, Prop::F32(50.0));
        props.props.insert(3, Prop::F32(self.get_f32(0, 1.0).clamp(0.0, 10.0)));
        drop(props);
        lit
    }

    /// A lighting effect lights at one kernel unit per texel. Its kernel is k = KernelUnitLength · dpi/96 device
    /// pixels per axis; off a unit kernel Direct2D shrinks the input by 1/k with a HARD 2D affine, lights that, and
    /// scales the result back by k, both resamples at the effect's ScaleMode. `None` at a unit kernel.
    /// ponytail: HIGH_QUALITY_CUBIC scales through Direct2D's Scale effect, whose rect we don't model (sc78 m5:
    /// 22 px wide vs 12), and NEAREST ties at exact texel edges go low here, high natively (sc78 m0, max 30).
    fn lighting_stage(&self) -> Option<Effect> {
        use Kind::*;
        let d = self.0.borrow();
        // KernelUnitLength's index; ScaleMode follows it.
        let kul = match d.kind {
            PointDiffuse => 4,
            DistantDiffuse | PointSpecular => 5,
            DistantSpecular => 6,
            SpotDiffuse => 7,
            SpotSpecular => 8,
            _ => return None,
        };
        let s = DIP_SCALE.with(|s| s.get());
        let unit = self.get_v2(kul, [1.0, 1.0]);
        let k = [s * unit[0], s * unit[1]];
        // An unbounded input (a Tile's, a Flood's) takes the stage too: the 2D affine realizes it over the need it reads
        // (VM probes of a PointDiffuse of a Tile at kernel unit (2.66, 1.52), 96 and 120 dpi: lit unscaled 397 and 616 px
        // off, staged exact).
        // ponytail: a finite input past the realize cap still lights unscaled.
        let ib = input_bounds(&d.inputs[0]);
        let unbounded = ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX;
        if k.iter().all(|k| (1.0 - 1.0 / k).abs() <= 1e-5) || (beyond_realize_cap(ib) && !unbounded) {
            return None;
        }
        let node = |kind| {
            let e = Effect::new_in(kind, d.dpi);
            (e.0.borrow_mut().render_precision, e.0.borrow_mut().render_fallback) = (d.render_precision, d.render_fallback);
            e
        };
        let mode = self.get_u32(kul + 1, 1);
        let scale = |input: Input, x: f32, y: f32| {
            let e = node(Affine2D);
            e.set_input(0, input);
            let mut p = e.0.borrow_mut();
            p.props.insert(0, Prop::U32(mode));
            p.props.insert(1, Prop::U32(1));
            p.props.insert(2, Prop::M32([x, 0.0, 0.0, y, 0.0, 0.0]));
            drop(p);
            e
        };
        let pre = scale(d.inputs[0].clone(), 1.0 / k[0], 1.0 / k[1]);
        // The same lighting at a unit kernel: (1/s) · s is within the tolerance, so it takes no stage of its own.
        let lit = node(d.kind);
        lit.0.borrow_mut().props = d.props.clone();
        lit.0.borrow_mut().props.insert(kul, Prop::V2([1.0 / s, 1.0 / s]));
        lit.0.borrow_mut().precision = d.precision;
        lit.0.borrow_mut().props.insert(STAGED, Prop::Bool(true));
        lit.set_input(0, Input::Effect(pre));
        Some(scale(Input::Effect(lit), k[0], k[1]))
    }

    /// A stage's prescale (a 2D affine scale): its input's bounds scaled and rounded out, as wide and high.
    fn prescale_rect(&self) -> Option<[i32; 2]> {
        let d = self.0.borrow();
        let Some(Prop::M32(m)) = d.props.get(&2) else { return None };
        let ib = input_bounds(d.inputs.first()?);
        if d.kind != Kind::Affine2D || [ib.l, ib.t, ib.r, ib.b].iter().any(|v| v.unsigned_abs() > 1 << 20) || m[0] <= 0.0 || m[3] <= 0.0 {
            return None;
        }
        let (l, t, r, b) = ((ib.l as f32 * m[0]).floor(), (ib.t as f32 * m[3]).floor(), (ib.r as f32 * m[0]).ceil(), (ib.b as f32 * m[3]).ceil());
        Some([(r - l) as i32, (b - t) as i32])
    }

    /// Sharpen and EdgeDetection filter at one texel per DIP: off 96 dpi Direct2D shrinks the input by 96/dpi with a
    /// LINEAR, HARD 2D affine, filters that, and scales the result back by dpi/96 the same way (its DPI scaling helper;
    /// r46 46047's Sharpen of a MIRROR x CLAMP Border at 192 dpi). `None` at 96 dpi and for the stage's own inner filter.
    fn dpi_filter_stage(&self) -> Option<Effect> {
        let d = self.0.borrow();
        let conv = d.kind == Kind::ConvolveMatrix;
        if !(matches!(d.kind, Kind::Sharpen | Kind::EdgeDetection) || conv) || d.props.contains_key(&STAGED) { return None; }
        let k = DIP_SCALE.with(|s| s.get());
        // A ConvolveMatrix filters at one kernel unit per texel, KernelUnitLength DIPs: its stage shrinks by 1/(unit·dpi/96)
        // per axis at its ScaleMode under its BorderMode, filters, and scales back (VM DDI of r46 46535's 2x1 kernel of a
        // 4x10 bitmap at 72 dpi: the prescale by 4/3 over (-1, -1) to (6, 14), its half-texel taps, the 0.75 scale back).
        let unit = if conv { self.get_v2(0, [1.0, 1.0]) } else { [1.0; 2] };
        let (kx, ky) = (k * unit[0], k * unit[1]);
        if kx == 1.0 && ky == 1.0 { return None; }
        let (mode, border) = if conv { (self.get_u32(1, 1), self.get_u32(9, 0)) } else { (1, 1) };
        let key = kx.to_bits() ^ ky.to_bits().rotate_left(16);
        if let Some((e, g)) = d.staged.borrow().as_ref() {
            if *e == key { return Some(g.clone()); }
        }
        let node = |kind| {
            let e = Effect::new_in(kind, d.dpi);
            (e.0.borrow_mut().render_precision, e.0.borrow_mut().render_fallback) = (d.render_precision, d.render_fallback);
            e
        };
        let scale = |input: Input, fx: f32, fy: f32| {
            let e = node(Kind::Affine2D);
            e.set_input(0, input);
            let mut p = e.0.borrow_mut();
            p.props.insert(0, Prop::U32(mode));
            p.props.insert(1, Prop::U32(border));
            p.props.insert(2, Prop::M32([fx, 0.0, 0.0, fy, 0.0, 0.0]));
            drop(p);
            e
        };
        let pre = scale(d.inputs[0].clone(), 1.0 / kx, 1.0 / ky);
        if conv {
            // The kernel's reach before each tap's texel: ceil(−(−(size − 1)/2 + offset)).
            let (ks, off) = ([self.get_u32(2, 3), self.get_u32(3, 3)], self.get_v2(7, [0.0, 0.0]));
            let g: [f32; 2] = core::array::from_fn(|c| ((ks[c].max(1) as f32 - 1.0) * 0.5 - off[c]).ceil().max(0.0));
            pre.0.borrow_mut().props.insert(GUTTER, Prop::V2(g));
        }
        // Over a plain bitmap the prescale is its own pass, stored premultiplied, and the unpremultiply a separate POINT pass
        // (VM DDI of r46 46891's Sharpen of a 1x6 bitmap at 72 dpi), which the inner Sharpen's own straightening models.
        if d.kind == Kind::Sharpen && matches!(d.inputs[0], Input::Effect(_)) { pre.0.borrow_mut().props.insert(STRAIGHT, Prop::Bool(true)); }
        let inner = node(d.kind);
        inner.0.borrow_mut().props = d.props.clone();
        inner.0.borrow_mut().props.insert(STAGED, Prop::Bool(true));
        inner.0.borrow_mut().precision = d.precision;
        inner.set_input(0, Input::Effect(pre));
        let g = scale(Input::Effect(inner), kx, ky);
        *d.staged.borrow_mut() = Some((key, g.clone()));
        Some(g)
    }

    /// What a Sharpen's DPI stage reads of its input for request `b`: the request mapped back through the post-scale's
    /// LINEAR need (pixel centres through the inverse, a texel each side, the low edge rounded half up), grown by the
    /// Sharpen's two-texel reach within the prescale's output, and that mapped back through the prescale (VM DDI of r46
    /// 46996's Sharpen of a Contrast of a QUALITY blur at 192 dpi asked for [-4, 60): the Sharpen over [-3, 31), the
    /// prescale over [-5, 30), the blur's last pass over [-10, 60)).
    fn stage_input_need(&self, b: Rect) -> Option<Rect> {
        if self.0.borrow().kind != Kind::Sharpen {
            return None;
        }
        let g = self.dpi_filter_stage()?;
        let inner = match &g.0.borrow().inputs[0] { Input::Effect(e) => e.clone(), _ => return None };
        let pre = match &inner.0.borrow().inputs[0] { Input::Effect(e) => e.clone(), _ => return None };
        let k = DIP_SCALE.with(|s| s.get());
        let back = |r: Rect, s: f32| {
            let lo = |v: i32| builtin::filters::round_sat((v as f32 + 0.5) / s - 1.0);
            let hi = |v: i32| (((v as f32 - 0.5) / s + 1.0) - 0.5).ceil() as i32;
            Rect { l: lo(r.l), t: lo(r.t), r: hi(r.r), b: hi(r.b) }
        };
        let read = back(b.intersect(g.bounds()), k);
        let read = Rect { l: read.l - 2, t: read.t - 2, r: read.r + 2, b: read.b + 2 }.intersect(pre.bounds());
        (read.r > read.l && read.b > read.t).then(|| back(read, 1.0 / k))
    }

    /// Per-side device-pixel reach of a reach filter — how far an output pixel reads into input 0.
    /// Used to clip an INFINITE input (Border/Tile extend) to the finite sub-rect an output region
    /// needs, so the filter never realizes the infinite rect. Generous (≥ the true kernel radius);
    /// over-covering an infinite input is exact (taps past the reach are cropped with the output).
    fn filter_reach(&self) -> i32 {
        use Kind::*;
        match self.0.borrow().kind {
            GaussianBlur | Shadow | DirectionalBlur => ((self.sigma() * 3.0).ceil() as i32).saturating_add(8),
            ConvolveMatrix => (self.get_u32(2, 3).max(self.get_u32(3, 3)) as i32).saturating_add(2),
            Morphology => (self.get_u32(1, 1).max(self.get_u32(2, 1)) as i32).saturating_add(2),
            Sharpen | EdgeDetection | Emboss => 4,
            _ => 2,
        }
    }

    /// Realize filter input 0. An INFINITE input (its output bounds unbounded) with a known output
    /// `clip` is realized only over `[clip grown by filter_reach]`, never its infinite rect (the crash
    /// native avoids by deferring the extend). A finite input realizes whole, as before.
    fn realize_filter_input(&self, inp: &Input, clip: Option<Rect>, highp: bool) -> (Bitmap, i32, i32) {
        let ib = input_bounds(inp);
        let infinite = ib.l == i32::MIN || ib.t == i32::MIN || ib.r == i32::MAX || ib.b == i32::MAX;
        if let (Some((id, req)), Input::Effect(e)) = (LIGHT_POST_REQUEST.with(|v| v.get()), inp) {
            if self.0.borrow().kind == Kind::GaussianBlur && is_lighting(e.0.borrow().kind) && id == Rc::as_ptr(&e.0) as usize {
                let req = req.intersect(ib);
                let bmp = e.realize_rect_clipped(req, [0.0; 2], Some(req));
                let bmp = if !highp && crate::float::is_highp(bmp.format) { float_input_to_bgra8(&bmp) } else { bmp };
                return (bmp, req.l, req.t);
            }
        }
        match (clip, infinite) {
            (Some(b), true) => {
                let k = self.filter_reach();
                let req = Rect { l: b.l.saturating_sub(k), t: b.t.saturating_sub(k), r: b.r.saturating_add(k), b: b.b.saturating_add(k) };
                // An unbounded output it reads point-wise bakes over this request too, not over the draw's viewport, which
                // the filter reads past (r47 47621: a Morphology of an Invert of a 3D transform, its dilation 6 rows past the
                // target, where the transform's bake over the target left it transparent; VM probes of its dilation alone and of the
                // erosion after it: 620 and 653 px to 395 and 485, each a unit off).
                let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(req)));
                let out = realize_input_at(inp, req, highp);
                DRAW_VIEWPORT.with(|v| v.set(prev));
                out
            }
            _ if highp => realize_input_hp(inp),
            _ => realize_input(inp),
        }
    }

    /// Realise the whole filter output (the 2C per-pixel passes over the realised input) and its
    /// device-pixel origin. `realize_filter_input` gives the input bitmap + its own origin; the filter
    /// returns its output's origin relative to the input, which adds to give the device origin. `clip`
    /// is the output rect being realized (bounds the input when it is infinite); `None` realizes whole.
    fn realize_filter(&self, clip: Option<Rect>) -> (Bitmap, i32, i32) {
        self.realize_filter_at(clip, None)
    }

    fn realize_filter_at(&self, clip: Option<Rect>, viewport: Option<Rect>) -> (Bitmap, i32, i32) {
        // Only the draw's own root filter draws straight onto the target; the filters it reads do not.
        let direct_root = FILTER_DIRECT.with(|c| c.replace(false));
        if self.0.borrow().kind == Kind::Emboss {
            let highp = self.hp().is_some();
            let previous = builtin::filters::EMBOSS_INPUT.with(|v| v.replace(true));
            // The lighting pass asks its input for the same visible rectangle it will sample.
            let vp = DRAW_VIEWPORT.with(|v| v.replace(clip.or_else(|| v.get())));
            let result = self.realize_filter_input(&Input::Effect(self.emboss_graph()), clip, highp);
            DRAW_VIEWPORT.with(|v| v.set(vp));
            builtin::filters::EMBOSS_INPUT.with(|v| v.set(previous));
            return result;
        }
        if let Some(p) = self.hp() {
            return self.realize_filter_hp(p, clip);
        }
        use builtin::filters as f;
        // Only this Shadow's consumer asked for a stored colour; its own inputs did not.
        let stored = SHADOW_STORED.with(|c| c.replace(false));
        let d = self.0.borrow();
        // An image brush's border cells are for this (root) blur's Y pass: take them before the inputs
        // realize, so a blur inside the input graph never sees them.
        let cells = if d.kind == Kind::GaussianBlur { BORDER_CELLS.with(|c| c.take()) } else { None };
        if d.kind == Kind::GaussianBlur {
            if let (Some(b), Input::Effect(border)) = (clip, &d.inputs[0]) {
                if border.0.borrow().kind == Kind::Border {
                    let (inp, ox, oy) = realize_input(&border.0.borrow().inputs[0]);
                    let out = f::gaussian_blur_extended(&inp, self.sigma(), self.get_u32(1, 1), [border.get_u32(0, 0),border.get_u32(1, 0)], [b.l-ox,b.t-oy,b.r-ox,b.b-oy], false, false);
                    return (out.bitmap, ox+out.ox, oy+out.oy);
                }
            }
        }
        let vp = viewport.or_else(|| DRAW_VIEWPORT.with(|v| v.get()));
        // A blur's input is realized over what the blur reads of the draw's viewport (d2d1 maps each node's need back),
        // not over the viewport itself: a Shadow under a DirectionalBlur covers the blur's reach past the target (r19
        // 24502). The input's passes then start at that need.
        let ib = input_bounds(&d.inputs[0]);
        let nested = vp.filter(|_| d.kind == Kind::DirectionalBlur).and_then(|b| {
            f::directional_need(self.sigma(), self.get_f32(1, 0.0), self.get_u32(2, 1), self.get_u32(3, 0) == 1, [b.l, b.t, b.r, b.b], [ib.l, ib.t, ib.r, ib.b])
        });
        let mut prev = nested.map(|n| (DRAW_VIEWPORT.with(|v| v.replace(Some(Rect { l: n[0], t: n[1], r: n[2], b: n[3] }))), DRAW_ORIGIN.with(|o| o.replace(None))));
        // A GaussianBlur or Shadow of an effect reads it past the viewport by its kernel's reach, so the input realizes over
        // that, on the viewport's grid (VM DDI: a HARD σ 2 px blur of a HARD blur drawn over 3×25 px realizes the inner blur
        // 5 px past them).
        // ponytail: filter_reach covers the passes' reads; d2d1's exact per-pass need is plan.rs's, which a brush skips.
        if let (Some(b), Kind::GaussianBlur | Kind::Shadow, Input::Effect(_)) = (vp, d.kind, &d.inputs[0]) {
            let k = self.filter_reach();
            let grown = Rect { l: b.l.saturating_sub(k), t: b.t.saturating_sub(k), r: b.r.saturating_add(k), b: b.b.saturating_add(k) };
            prev = Some((DRAW_VIEWPORT.with(|v| v.replace(Some(grown))), DRAW_ORIGIN.with(|o| o.replace(Some(o.get().unwrap_or([b.l, b.t]))))));
        }
        // A HARD DirectionalBlur reads its input through a mirror border, whose cells colour a Shadow's stored blur.
        let border_read = d.kind == Kind::DirectionalBlur && self.get_u32(3, 0) == 1
            && matches!(&d.inputs[0], Input::Effect(e) if e.0.borrow().kind == Kind::Shadow);
        let prev_stored = SHADOW_STORED.with(|c| c.replace(border_read));
        // A DisplacementMap reads its input over its request grown by its reach, half its scale (VM DDI of a probe of r46 46924:
        // its pass over [12, -2) on, its perspective input's from (8, -6)).
        let need_corner = (d.kind == Kind::DisplacementMap).then(|| {
            let r = ((self.get_f32(0, 0.0) * DIP_SCALE.with(|s| s.get())).abs() * 0.5).ceil() as i32;
            let own = [ib.l.saturating_sub(r), ib.t.saturating_sub(r)];
            let at = vp.map_or(own, |v| [v.l.max(own[0]), v.t.max(own[1])]);
            [at[0] - r, at[1] - r]
        });
        builtin::transform::NEED_CORNER.with(|c| c.set(need_corner));
        let light_frame = if d.kind == Kind::GaussianBlur && f::blur_full_res(self.sigma(), self.get_u32(1, 1))
            && matches!(&d.inputs[0], Input::Effect(e) if is_lighting(e.0.borrow().kind) && e.lighting_stage().is_some_and(|g| g.get_u32(0, 1) == 2)) {
            vp.map(|r| {
                let k = (self.sigma() * f::blur_params(self.get_u32(1, 1)).3).ceil() as i32;
                let req = Rect { l: r.l.saturating_sub(k), t: r.t.saturating_sub(k), r: r.r.saturating_add(k), b: r.b.saturating_add(k) };
                let id = match &d.inputs[0] { Input::Effect(e) => Rc::as_ptr(&e.0) as usize, _ => unreachable!() };
                (id, req)
            })
        } else { None };
        let prev_light = LIGHT_POST_REQUEST.with(|v| v.replace(light_frame));
        let (inp, iox, ioy) = self.realize_filter_input(&d.inputs[0], clip, false);
        LIGHT_POST_REQUEST.with(|v| v.set(prev_light));
        builtin::transform::NEED_CORNER.with(|c| c.set(None));
        SHADOW_STORED.with(|c| c.set(prev_stored));
        if let Some((v, o)) = prev {
            DRAW_VIEWPORT.with(|c| c.set(v));
            DRAW_ORIGIN.with(|c| c.set(o));
        }
        // The draw's visible region in input pixels: native's blur passes cover only that.
        let req = vp.map(|b| {
            let o = DRAW_ORIGIN.with(|o| o.get()).unwrap_or([b.l, b.t]);
            f::Request { rect: [b.l - iox, b.t - ioy, b.r - iox, b.b - ioy], origin: [o[0] - iox, o[1] - ioy], input: [iox, ioy] }
        });
        let bool_at = |i| matches!(d.props.get(&i), Some(Prop::Bool(true)));
        // The texture a blur pass reads: an effect's output is an intermediate in a power-of-two atlas; a Border of a bitmap,
        // or a graph that leaves a bitmap as it is, collapses into the pass's sampler, which reads the bitmap itself (r30
        // 42858's Shadow over a CLAMP x WRAP Border of a 58x35 bitmap; r30 42390's over a MIRROR x CLAMP one of an 8x14).
        let texture = match d.inputs.first() {
            Some(Input::Effect(e)) => Some(match (e.border_of_bitmap(), e.passthrough_size()) {
                (Some((b, _)), _) => ([b.width, b.height], false),
                (None, Some(s)) => (s.map(|v| v as u32), false),
                (None, None) => ([inp.width, inp.height].map(|v| v.next_power_of_two().max(512)), true),
            }),
            _ => None,
        };
        let prev_atlas = f::INPUT_TEXTURE.with(|c| c.replace(texture));
        let out = match d.kind {
            Kind::GaussianBlur => {
                let cells = cells.map(|c| f::BorderCells {
                    origin: [c.origin[0] - iox, c.origin[1] - ioy],
                    size: c.size,
                    cells: c.cells.into_iter().map(|(scr, i)| (scr, [i[0] - iox as f32, i[1] - ioy as f32, i[2] - iox as f32, i[3] - ioy as f32])).collect(),
                });
                // A colour pass linked into this blur runs in its upscale ([`Effect::upscale_linked`]).
                let me = Rc::as_ptr(&self.0) as usize;
                let post = BLUR_POST.with(|c| c.borrow().as_ref().filter(|(p, _, _)| *p == me).map(|(_, f, _)| f.clone()));
                f::UPSCALE_POST.with(|c| *c.borrow_mut() = post);
                let out = f::gaussian_blur_in(&inp, self.sigma(), self.get_u32(1, 1), self.get_u32(2, 0) == 1, req, None, cells.as_ref());
                f::UPSCALE_POST.with(|c| c.borrow_mut().take());
                out
            }
            Kind::DirectionalBlur => {
                // A BGRA8 bitmap at the render DPI is the texture the pre-transform reads itself.
                let rdpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                let direct = matches!(&d.inputs[0], Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM && b.dpi == rdpi);
                // A colour pass linked into this blur runs in its post-rotation ([`Effect::upscale_linked`]).
                let me = Rc::as_ptr(&self.0) as usize;
                let post = BLUR_POST.with(|c| c.borrow().as_ref().filter(|(p, _, _)| *p == me).map(|(_, f, pass)| (f.clone(), *pass)));
                f::POST_ALPHA_PASS.with(|c| c.set(post.as_ref().is_some_and(|p| p.1)));
                f::UPSCALE_POST.with(|c| *c.borrow_mut() = post.map(|p| p.0));
                // In an image brush its passes are framed over the brush's request even when a colour effect reads it stored
                // (VM DDI of a probe of r47 47071's brush of an Invert of a HueToRgb of a LinearTransfer of this blur of a
                // 16x21 bitmap: the pre covers 19 rows and the blur 8 columns of the request, not the bitmap's whole reach).
                let brush = BRUSH_RT.with(|c| c.get()).is_some();
                let clip = if brush { vp } else if builtin::filters::EMBOSS_INPUT.with(|v| v.get()) { viewport.map(|v| v.intersect(self.bounds())) } else { viewport };
                let pre_clip = DIRECTIONAL_PRE_CLIP.with(|c| c.get()).or(clip);
                let out = f::directional_blur_with_options(&inp, self.sigma(), self.get_f32(1, 0.0), self.get_u32(2, 1), self.get_u32(3, 0) == 1, clip.map(|b| [b.l-iox,b.t-ioy,b.r-iox,b.b-ioy]), pre_clip.map(|b| [b.l-iox,b.t-ioy,b.r-iox,b.b-ioy]), [iox, ioy], direct, brush || direct_root || !direct || self.get_u32(3, 0) == 1, brush, !brush && !direct_root, matches!(&d.inputs[0], Input::Bitmap(_)));
                f::UPSCALE_POST.with(|c| c.borrow_mut().take());
                out
            }
            Kind::Shadow => {
                f::shadow_in(&inp, self.sigma(), self.get_v4(1, [0.0, 0.0, 0.0, 1.0]), self.get_u32(2, 1), req, stored)
            }
            Kind::Morphology => f::morphology(&inp, self.get_u32(0, 0) == 1, self.get_u32(1, 1), self.get_u32(2, 1)),
            Kind::Sharpen => {
                let straight = matches!(&d.inputs[0], Input::Effect(e) if e.0.borrow().props.contains_key(&STRAIGHT));
                // Its draw rect is the prescale's scaled input rounded out (VM DDI of r46 46891's seed: 2x8 for a 1x6 bitmap
                // at 72 dpi, whose prescale stores 1x8).
                let rect = match &d.inputs[0] {
                    Input::Effect(pre) => pre.prescale_rect(),
                    _ => None,
                }.unwrap_or([inp.width as i32, inp.height as i32]);
                let staged = d.props.contains_key(&STAGED) && !straight && unpremultiply_pass(&inp, rect);
                let out = f::sharpen(&inp, self.get_f32(0, 0.0).clamp(0.0, 10.0), self.get_f32(1, 0.0).clamp(0.0, 10.0), prec_rank(self.out_precision()) == 1, straight);
                // The Sharpen's own pass, a depth below the stage's output, over its rect: past what the prescale stored its taps
                // clamp onto the last stored texels (the same seed: the 2x8 pass's second column equal to its first).
                // ponytail: our output's edge texel stands for those, exact for a one-texel-wide or -high input only.
                if staged {
                    let o = Rc::new(out.bitmap.clone());
                    let (ow, oh) = (o.width as i32 - 1, o.height as i32 - 1);
                    PASS_WRITES.with(|c| c.borrow_mut().push((1, rect, Rc::new(move |x, y| { let v = o.texel_rgba(x.min(ow), y.min(oh)); [v[2], v[1], v[0], v[3]] }))));
                }
                out
            }
            Kind::EdgeDetection => f::edge_detection(
                &inp,
                self.get_f32(0, 0.5).clamp(0.0, 1.0),
                self.get_u32(2, 0) == 1,
                bool_at(3),
                self.get_u32(4, 1) == 2,
                self.get_f32(1, 0.0).clamp(0.0, 10.0) * DIP_SCALE.with(|s| s.get()),
            ),
            Kind::Emboss => {
                f::emboss(&inp, self.get_f32(0, 1.0).clamp(0.0, 10.0), self.get_f32(1, 0.0).clamp(0.0, 360.0))
            }
            Kind::Posterize => f::posterize(&inp, self.get_u32(0, 4), self.get_u32(1, 4), self.get_u32(2, 4)),
            Kind::HighlightsShadows => {
                // Props: 0 Highlights, 1 Shadows, 2 Clarity, 3 InputGamma (enum: LINEAR 0, SRGB 1 =
                // default), 4 MaskBlurRadius (default 1.25). LINEAR runs ps6 without the gamma pows.
                let (cx, cy) = builtin::color::highlights_shadows_gains(self.get_f32(0, 0.0), self.get_f32(1, 0.0));
                let cz = builtin::color::highlights_shadows_clarity(self.get_f32(2, 0.0));
                let linear = self.get_u32(3, 1) == 0;
                // The mask blur radius is in DIPs: in device-pixel space its σ scales by dpi/96 (VM: r47 47290's HighlightsShadows
                // of a 19x4 bitmap drawn CUBIC at 120 dpi, 132 px up to 129 off on the DIP path).
                let (radius, dip) = (self.get_f32(4, 1.25), DIP_SCALE.with(|s| s.get()));
                // A BGRA8 bitmap is the texture its mask's pre-pass reads, whatever its DPI: the effect runs in pixel space (VM
                // DDI of dj8's probe of r46 46968: a 96-dpi 19x20 bitmap in a 144-dpi context read as its own 19x20 texture).
                let direct = matches!(&d.inputs[0], Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM);
                f::highlights_shadows(&inp, cx, cy, cz, radius, dip, linear, direct)
            }
            Kind::ConvolveMatrix => {
                let kernel = self.get_floats(4, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
                f::convolve(
                    &inp,
                    self.get_u32(2, 3),
                    self.get_u32(3, 3),
                    &kernel,
                    self.get_f32(5, 1.0),
                    self.get_f32(6, 0.0),
                    self.get_v2(7, [0.0, 0.0]),
                    bool_at(8),
                    bool_at(10),
                    self.get_u32(9, 0) == 1,
                )
            }
            Kind::DisplacementMap => {
                // An unbounded map is read only where the input lies.
                let at = Rect { l: iox, t: ioy, r: iox + inp.width as i32, b: ioy + inp.height as i32 };
                let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(at)));
                // A CUBIC 3D map is read from the pass's atlas too, framed at the same need.
                if matches!(&d.inputs[1], Input::Effect(e) if e.request_framed()) { builtin::transform::NEED_CORNER.with(|c| c.set(need_corner)); }
                let (dmap, _, _) = realize_input(&d.inputs[1]);
                builtin::transform::NEED_CORNER.with(|c| c.set(None));
                DRAW_VIEWPORT.with(|v| v.set(prev));
                // The scale is in DIPs, so the graph draws in device pixels with the scale at scale·dpi/96 (VM probes of r46
                // 46012's DisplacementMap at 144 dpi: 735-792 px to 126-159, each 1-2 off; at 96 dpi unchanged).
                let scale = self.get_f32(0, 0.0) * DIP_SCALE.with(|s| s.get());
                // A CUBIC 3D input sits in its atlas from that need's corner, which the pass addresses it through.
                let atlas = need_corner.filter(|_| matches!(&d.inputs[0], Input::Effect(e) if e.request_framed())).map(|n| [iox - n[0], ioy - n[1]]);
                f::displacement_map_at(&inp, &dmap, scale, self.get_u32(1, 3), self.get_u32(2, 3), disp_round(&d.inputs[0], &inp), atlas)
            }
            // Only `is_filter` kinds reach here (realize_rect dispatches on that); pass the input
            // through unchanged for any other kind rather than panicking.
            _ => {
                f::INPUT_TEXTURE.with(|c| c.set(prev_atlas));
                return (inp, iox, ioy);
            }
        };
        f::INPUT_TEXTURE.with(|c| c.set(prev_atlas));
        if let (Ok(dir), true) = (std::env::var("D2D_BLUR_NODES"), self.0.borrow().kind == Kind::ConvolveMatrix) {
            for (nm, bm, x, y) in [("conv-in", &inp, iox, ioy), ("conv-out", &out.bitmap, iox + out.ox, ioy + out.oy)] {
                let mut o = format!("{} {} {} {}\n", bm.width, bm.height, x, y).into_bytes();
                o.extend_from_slice(&bm.premul_bgra);
                let _ = std::fs::write(format!("{dir}/{nm}.bin"), o);
            }
        }
        (out.bitmap, iox + out.ox, ioy + out.oy)
    }

    /// A HARD GaussianBlur's realized input when its input blur's last pass runs in its border (the plan's
    /// `fold`): that pass drawn over the border's quads at the border's place ([`builtin::filters_hp::border_fold`]).
    fn fold_apron(&self, d: &Data, inp: &Bitmap, org: [i32; 2], p: u32) -> Option<builtin::filters_hp::FOut> {
        use builtin::filters_hp as f;
        let Input::Effect(s) = &d.inputs[0] else { return None };
        let bounds = [org[0], org[1], org[0] + inp.width as i32, org[1] + inp.height as i32];
        let last = if d.place.fold { s.blur_last_pass(p)? } else { s.drawn_last_pass(d.place.src?, bounds, p)? };
        let r = f::hard_rects(bounds, f::blur_need(bounds, d.place.need), self.sigma(), self.get_u32(1, 1), false)?;
        Some(f::border_fold(&last, r.input?, d.place.input, r.pre.is_some(), p))
    }

    /// What a blur's border draws from this effect when it is drawn and the border samples it: a ConvolveMatrix on a
    /// float context, from its own intermediate (`src`: atlas place, rect) unclamped (its clamp links into the
    /// border), or, for a kernel that folds into the border, run there over its padded copy. `bounds` is the blur's
    /// input. Anything else keeps the exact mirror.
    fn drawn_last_pass(&self, (at, rect): ([i32; 2], [i32; 4]), bounds: [i32; 4], p: u32) -> Option<builtin::filters_hp::LastPass> {
        use builtin::filters_hp as f;
        let d = self.0.borrow();
        let bool_at = |i| matches!(d.props.get(&i), Some(Prop::Bool(true)));
        if d.kind != Kind::ConvolveMatrix || p != 5 || bool_at(8) {
            return None;
        }
        let (ksx, ksy) = (self.get_u32(2, 3), self.get_u32(3, 3));
        let kernel = self.get_floats(4, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let (divisor, bias, offset, clamp) = (self.get_f32(5, 1.0), self.get_f32(6, 0.0), self.get_v2(7, [0.0, 0.0]), bool_at(10));
        let taps = f::native_taps(ksx as i32, ksy as i32, &kernel, divisor, bias, offset, clamp)?;
        let (inp, ox, oy) = self.realize_filter_input(&d.inputs[0], None, true);
        let src = if ksx == 3 && ksy == 3 {
            let mut c = f::convolve(&inp, ksx, ksy, &kernel, divisor, bias, offset, false, false, self.get_u32(9, 0) == 1);
            (c.ox, c.oy) = (c.ox + ox, c.oy + oy);
            f::regrid(&c, rect)
        } else {
            f::regrid(&f::FOut::of_at(&inp, [ox, oy]), rect)
        };
        let taps = (ksx != 3 || ksy != 3).then_some(taps);
        Some(f::LastPass::drawn(src, at, bounds, taps, clamp))
    }

    /// What this HARD GaussianBlur's last pass reads, for a blur that runs that pass in its own border.
    fn blur_last_pass(&self, p: u32) -> Option<builtin::filters_hp::LastPass> {
        let d = self.0.borrow();
        if d.kind != Kind::GaussianBlur || self.get_u32(2, 0) != 1 {
            return None;
        }
        let (inp, ox, oy) = self.realize_filter_input(&d.inputs[0], None, true);
        let apron = self.fold_apron(&d, &inp, [ox, oy], p);
        builtin::filters_hp::gaussian_blur_ex(&inp, [ox, oy], self.sigma(), self.get_u32(1, 1), true, matches!(d.inputs[0], Input::Bitmap(_) | Input::List(_)), p, &d.place, apron.as_ref(), None, None, None).1
    }

    /// [`realize_filter`] above 8bpc ([`builtin::filters_hp`]): the input in its own format, f32
    /// arithmetic, the result stored at precision `p`. HighlightsShadows keeps its 8bpc kernel.
    fn realize_filter_hp(&self, p: u32, clip: Option<Rect>) -> (Bitmap, i32, i32) {
        use builtin::filters_hp as f;
        let direct = DIRECT_DRAW.with(|c| c.take());
        let d = self.0.borrow();
        // A DisplacementMap frames a CUBIC 3D input at its need, as at 8bpc.
        let need_corner = (d.kind == Kind::DisplacementMap).then(|| {
            let ib = input_bounds(&d.inputs[0]);
            let r = ((self.get_f32(0, 0.0) * DIP_SCALE.with(|s| s.get())).abs() * 0.5).ceil() as i32;
            let own = [ib.l.saturating_sub(r), ib.t.saturating_sub(r)];
            let at = DRAW_VIEWPORT.with(|v| v.get()).map_or(own, |v| [v.l.max(own[0]), v.t.max(own[1])]);
            [at[0] - r, at[1] - r]
        });
        builtin::transform::NEED_CORNER.with(|c| c.set(need_corner.filter(|_| matches!(&d.inputs[0], Input::Effect(e) if e.request_framed()))));
        let (inp, iox, ioy) = self.realize_filter_input(&d.inputs[0], clip, true);
        builtin::transform::NEED_CORNER.with(|c| c.set(None));
        // The draw's visible region in input pixels, which lays a SOFT halving blur's passes out, as at 8bpc.
        let req = DRAW_VIEWPORT.with(|v| v.get()).map(|b| {
            let o = DRAW_ORIGIN.with(|o| o.get()).unwrap_or([b.l, b.t]);
            builtin::filters::Request { rect: [b.l - iox, b.t - ioy, b.r - iox, b.b - ioy], origin: [o[0] - iox, o[1] - ioy], input: [iox, ioy] }
        });
        let bool_at = |i| matches!(d.props.get(&i), Some(Prop::Bool(true)));
        // The texture a SOFT blur's first pass reads, as at 8bpc: an effect's output in its power-of-two atlas.
        let texture = match d.inputs.first() {
            Some(Input::Effect(e)) if matches!(d.kind, Kind::GaussianBlur | Kind::Shadow) => Some(match (e.border_of_bitmap(), e.passthrough_size()) {
                (Some((b, _)), _) => ([b.width, b.height], false),
                (None, Some(s)) => (s.map(|v| v as u32), false),
                (None, None) => ([inp.width, inp.height].map(|v| v.next_power_of_two().max(512)), true),
            }),
            _ => None,
        };
        let prev_atlas = builtin::filters::INPUT_TEXTURE.with(|c| c.replace(texture));
        struct Restore(Option<([u32; 2], bool)>);
        impl Drop for Restore { fn drop(&mut self) { builtin::filters::INPUT_TEXTURE.with(|c| c.set(self.0)); } }
        let _restore = Restore(prev_atlas);
        let out = match d.kind {
            Kind::GaussianBlur => {
                let apron = self.fold_apron(&d, &inp, [iox, ioy], p);
                // A BGRA8 bitmap at the render DPI is the texture the blur's X pass reads itself (one at another DPI is
                // scaled by that pass, unmodelled here). An image brush realizes its effect in the bitmap's own pixels, so
                // there the X pass reads the bitmap whatever its DPI (VM DDI of r30 42255's blur brush of a 192 dpi bitmap at
                // 72 dpi: the X pass's texcoords step one texel per pixel, each tap the bitmap's 8-bit bilinear).
                let rdpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                let brush = BRUSH_RT.with(|c| c.get()).is_some();
                let byte = match &d.inputs[0] {
                    Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM && (b.dpi == rdpi || brush) => Some(&**b),
                    _ => None,
                };
                f::gaussian_blur_ex(&inp, [iox, ioy], self.sigma(), self.get_u32(1, 1), self.get_u32(2, 0) == 1, matches!(d.inputs[0], Input::Bitmap(_) | Input::List(_)), p, &d.place, apron.as_ref(), byte, None, req).0
            }
            Kind::DirectionalBlur => {
                f::directional_blur(&inp, self.sigma(), self.get_f32(1, 0.0), self.get_u32(3, 0) == 1)
            }
            Kind::Shadow => {
                let rdpi = RENDER_DPI.with(|c| c.get()).unwrap_or(d.dpi);
                let byte = match &d.inputs[0] {
                    Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM && b.dpi == rdpi => Some(&**b),
                    _ => None,
                };
                f::shadow(&inp, self.sigma(), self.get_v4(1, [0.0, 0.0, 0.0, 1.0]), self.get_u32(2, 1), p, byte, req)
            }
            Kind::Morphology => f::morphology(&inp, self.get_u32(0, 0) == 1, self.get_u32(1, 1), self.get_u32(2, 1)),
            Kind::Sharpen => f::sharpen(&inp, self.get_f32(0, 0.0).clamp(0.0, 10.0), self.get_f32(1, 0.0).clamp(0.0, 10.0)),
            Kind::EdgeDetection => f::edge_detection(
                &inp,
                self.get_f32(0, 0.5).clamp(0.0, 1.0),
                self.get_u32(2, 0) == 1,
                bool_at(3),
                self.get_u32(4, 1) == 2,
                self.get_f32(1, 0.0).clamp(0.0, 10.0) * DIP_SCALE.with(|s| s.get()),
            ),
            Kind::Emboss => f::emboss(&inp, self.get_f32(0, 1.0).clamp(0.0, 10.0), self.get_f32(1, 0.0).clamp(0.0, 360.0)),
            Kind::Posterize => f::posterize(&inp, self.get_u32(0, 4), self.get_u32(1, 4), self.get_u32(2, 4)),
            Kind::ConvolveMatrix => {
                let kernel = self.get_floats(4, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
                f::convolve(
                    &inp,
                    self.get_u32(2, 3),
                    self.get_u32(3, 3),
                    &kernel,
                    self.get_f32(5, 1.0),
                    self.get_f32(6, 0.0),
                    self.get_v2(7, [0.0, 0.0]),
                    bool_at(8),
                    bool_at(10),
                    self.get_u32(9, 0) == 1,
                )
            }
            Kind::DisplacementMap => {
                let framed = |k: usize| matches!(&d.inputs[k], Input::Effect(e) if e.request_framed());
                builtin::transform::NEED_CORNER.with(|c| c.set(need_corner.filter(|_| framed(1))));
                let (dmap, _, _) = realize_input_hp(&d.inputs[1]);
                builtin::transform::NEED_CORNER.with(|c| c.set(None));
                // Its scale is in DIPs here too: linked into a point-wise consumer it runs this float form (dj8's VM probes of
                // r46 46643's CrossFade of a DisplacementMap at 192 dpi, which read the map displaced by half).
                let scale = self.get_f32(0, 0.0) * DIP_SCALE.with(|s| s.get());
                let atlas = need_corner.filter(|_| framed(0)).map(|n| [iox - n[0], ioy - n[1]]);
                f::displacement_map_at(&inp, &dmap, scale, self.get_u32(1, 3), self.get_u32(2, 3), atlas)
            }
            Kind::HighlightsShadows => {
                drop(d);
                let (bmp, ox, oy) = self.realize_filter_8bpc_hs(false);
                return (bmp, ox, oy);
            }
            _ => return (inp, iox, ioy),
        };
        let bmp = float_bitmap(out.w as u32, out.h as u32, out.px.into_iter().map(|c| if direct.is_some() { c } else { quantize_to(p, c) }));
        (bmp, iox + out.ox, ioy + out.oy)
    }

    /// HighlightsShadows above 8bpc: its 8bpc kernel over the 8bpc input (no float form yet).
    /// ponytail: the local-contrast mask graph is byte-exact at 8bpc only; a float form when a scene needs it.
    /// `linked`: its tone map's float result, unstored, for a point-wise effect linked into that pass.
    fn realize_filter_8bpc_hs(&self, linked: bool) -> (Bitmap, i32, i32) {
        let d = self.0.borrow();
        let (inp, iox, ioy) = realize_input(&d.inputs[0]);
        let (cx, cy) = builtin::color::highlights_shadows_gains(self.get_f32(0, 0.0), self.get_f32(1, 0.0));
        let cz = builtin::color::highlights_shadows_clarity(self.get_f32(2, 0.0));
        let (radius, dip, linear) = (self.get_f32(4, 1.25), DIP_SCALE.with(|s| s.get()), self.get_u32(3, 1) == 0);
        let direct = matches!(&d.inputs[0], Input::Bitmap(b) if b.format == DXGI_FORMAT_B8G8R8A8_UNORM);
        if linked {
            let px = builtin::filters::highlights_shadows_px(&inp, cx, cy, cz, radius, dip, linear, direct);
            return (float_bitmap(inp.width, inp.height, px.into_iter()), iox, ioy);
        }
        let out = builtin::filters::highlights_shadows(&inp, cx, cy, cz, radius, dip, linear, direct);
        (out.bitmap, iox + out.ox, ioy + out.oy)
    }

    /// The value a ConvolveMatrix holds everywhere its kernel reads no input, when Direct2D seeds its sums with a Flood:
    /// with a positive bias, a negative tap, alpha not preserved and a SOFT border, the taps `k/divisor` split by sign and the Flood
    /// `v = min(bias, −Σ negative)` added under the positive pass, all scaled by `1/norm` when `v + Σ positive` passes 1
    /// (`norm` that sum), and the post-colour pass restoring `·norm + (bias − v)`. Each stage stores into an intermediate
    /// of the buffer precision, so at 8bpc the Flood and the post-colour result each round to a byte (VM DDI of r46
    /// 46535's 2x1 kernel at 72 dpi: a constant pass of 0.0884724 ADD under the positive taps, the negative taps
    /// SUBTRACTed, then the post-colour pass, every target 8-bit; the output covers the whole target).
    /// ponytail: the passes' own 8-bit rounding inside the kernel's reach is not modelled.
    fn convolve_flood(&self) -> Option<f32> {
        let d = self.0.borrow();
        if d.kind != Kind::ConvolveMatrix || matches!(d.props.get(&8), Some(Prop::Bool(true))) { return None; }
        drop(d);
        // A HARD border clips the output to the input's rect (VM: r46 46213's HARD 3x4 kernel with a positive bias draws
        // nothing past its bitmap).
        if self.get_u32(9, 0) == 1 { return None; }
        let n = (self.get_u32(2, 3) * self.get_u32(3, 3)) as usize;
        let kernel = self.get_floats(4, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let (divisor, bias) = (self.get_f32(5, 1.0), self.get_f32(6, 0.0));
        let (mut pos, mut neg) = (0.0f32, 0.0f32);
        for &k in kernel.iter().take(n).filter(|&&k| k != 0.0) {
            let w = k / divisor;
            if w < 0.0 { neg += w } else { pos += w }
        }
        if !(bias > 0.0 && neg < 0.0) { return None; }
        let v = bias.min(-neg);
        let norm = if v + pos > 1.0 { v + pos } else { 1.0 };
        let flood = v / norm;
        let rest = bias - v;
        if self.hp().is_some() { return Some(flood * norm + rest); }
        let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round_ties_even() / 255.0;
        Some(byte(byte(flood) * norm + rest))
    }

    /// Fill rect `b` from the realised filter output, transparent where `b` extends past it.
    fn realize_filter_rect(&self, b: Rect, data: &mut [u8], viewport: Option<Rect>) {
        let (full, fox, foy) = self.realize_filter_at(Some(b), viewport);
        let w = b.width() as usize;
        let outside = self.convolve_flood().map_or(0, |c| (c * 255.0).round_ties_even() as u8);
        for py in 0..b.height() as i32 {
            for px in 0..w as i32 {
                let (lx, ly) = (b.l + px - fox, b.t + py - foy);
                let o = (py as usize * w + px as usize) * 4;
                if lx >= 0 && ly >= 0 && lx < full.width as i32 && ly < full.height as i32 {
                    let i = (ly as usize * full.width as usize + lx as usize) * 4;
                    data[o..o + 4].copy_from_slice(&full.premul_bgra[i..i + 4]);
                } else {
                    data[o..o + 4].fill(outside);
                }
            }
        }
    }
}

/// The Border texel a Vignette's folded sampler reads at effect pixel (`x`, `y`) over an unbounded input. Direct2D draws the
/// vignette as a 9-quad mesh at the input rect inset by `TransitionSize` times half its extent: the infinite rect's ±2^31
/// inset to about ±1.44e9, each vertex's texcoord its position over the bitmap's size. The pass renders into an `n[0]` x
/// `n[1]` render target whose texel (0, 0) is the frame `o`; WARP clips the central quad's two triangles to it, interpolating the
/// clipped vertices' texcoords in f64, and fits their planes from those huge values. Near the frame the read is the pixel's
/// own offset from it; far from it the planes drift by whole texels (VM DDIs of r47 47415's vignette over a WRAP x MIRROR
/// Border of a 15x10 bitmap, flat and in a rotated list; eight probes' read phases emulated exactly). `None` off the quad,
/// which covers nothing when the clip-space coordinates are too large for `±w` to survive in f32 (a 48x32 target's
/// ±6e7, where the clip lands every vertex at the centre: VM, dj8's p415e 9474192 drawn straight onto it, nothing drawn).
fn vignette_fold_texel(o: [i32; 2], n: [u32; 2], size: [u32; 2], ts: f32, x: i32, y: i32) -> Option<[i32; 2]> {
    type Piece = ([i64; 3], [i64; 3], [f32; 3], [f32; 3]);
    thread_local! {
        static PLANES: RefCell<Option<([i32; 2], [u32; 2], [u32; 2], u32, Rc<Vec<Piece>>)>> = const { RefCell::new(None) };
    }
    let key = (o, n, size, ts.to_bits());
    let cached = PLANES.with(|c| c.borrow().as_ref().filter(|p| (p.0, p.1, p.2, p.3) == key).map(|p| p.4.clone()));
    let pieces = cached.unwrap_or_else(|| {
        let (l, r) = (i32::MIN as f32, i32::MAX as f32);
        let inset = ((r - l) * 0.5) * ts; // both axes alike: the rect is infinite either way
        let (lo, hi) = (l + inset, r - inset);
        let (nw, nh) = (n[0] as f32, n[1] as f32);
        let (sx, cx) = (2.0 / nw, -1.0 - o[0] as f32 * (2.0 / nw));
        let (sy, cy) = (-2.0 / nh, 1.0 + o[1] as f32 * (2.0 / nh));
        let (iu, iv) = (1.0 / size[0] as f32, 1.0 / size[1] as f32);
        let vs = |px: f32, py: f32| [px * sx + cx, py * sy + cy, px * iu, py * iv];
        let quads = [[vs(lo, lo), vs(hi, lo), vs(hi, hi)], [vs(lo, lo), vs(hi, hi), vs(lo, hi)]];
        let mut out = Vec::new();
        for tri in quads {
            let fan = match crate::warp::clip_triangle_clip_space(tri, [0.0, 0.0, nw, nh]) {
                crate::warp::Clipped::Fan(f) => f,
                crate::warp::Clipped::Inside => vec![tri.map(|v| [v[0] * (nw * 0.5) + nw * 0.5, -v[1] * (nh * 0.5) + nh * 0.5, v[2], v[3]])],
                crate::warp::Clipped::Rejected => Vec::new(),
            };
            for t in fan {
                let (p, _) = crate::warp::snap_tri(t.map(|v| [v[0], v[1]]));
                let (px, py) = (p.map(|q| q[0]), p.map(|q| q[1]));
                // WARP rasterizes no zero-area triangle: one the clip collapsed to a point covers nothing.
                if (px[1] - px[0]) * (py[2] - py[0]) == (px[2] - px[0]) * (py[1] - py[0]) {
                    continue;
                }
                let plane = |k: usize| crate::warp::plane::setup_triangle_attr(px, py, t.map(|v| v[k]));
                out.push((px, py, plane(2), plane(3)));
            }
        }
        let out = Rc::new(out);
        PLANES.with(|c| *c.borrow_mut() = Some((key.0, key.1, key.2, key.3, out.clone())));
        out
    });
    let (rx, ry) = (x as i64 - o[0] as i64, y as i64 - o[1] as i64);
    let (cx, cy) = (rx * 256 + 128, ry * 256 + 128);
    let edge = |ax: i64, ay: i64, bx: i64, by: i64| (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    let (_, _, pu, pv) = pieces.iter().find(|(sx, sy, _, _)| {
        let e = [0, 1, 2].map(|i| edge(sx[i], sy[i], sx[(i + 1) % 3], sy[(i + 1) % 3]));
        e.iter().all(|&v| v >= 0) || e.iter().all(|&v| v <= 0)
    })?;
    let (fx, fy) = (rx as f32 + 0.5, ry as f32 + 0.5);
    let at = |q: &[f32; 3]| fx * q[0] + (fy * q[1] + q[2]);
    // A POINT sample: the texel the Q8 address lands in, unclamped.
    let texel = |u: f32, s: u32| (((u * s as f32) * 256.0).floor() as i64 >> 8) as i32;
    Some([texel(at(pu), size[0]), texel(at(pv), size[1])])
}

// --- input helpers -----------------------------------------------------------------------------

/// [`input_bounds`] by the input's [`Effect::content_bounds`].
fn input_content_bounds(inp: &Input) -> Rect {
    match inp {
        Input::Effect(e) => e.content_bounds(),
        _ => input_bounds(inp),
    }
}

fn input_bounds(inp: &Input) -> Rect {
    match inp {
        Input::Bitmap(b) => Rect { l: 0, t: 0, r: b.width as i32, b: b.height as i32 },
        Input::Effect(e) => e.bounds(),
        Input::List(l) => {
            let b = l.baked();
            Rect { l: b.1, t: b.2, r: b.1 + b.0.width as i32, b: b.2 + b.0.height as i32 }
        }
    }
}

fn eval_input(inp: &Input, x: i32, y: i32) -> [f32; 4] {
    match inp {
        Input::Bitmap(b) => bitmap_texel(b, x, y),
        Input::Effect(e) => e.eval(x, y),
        Input::List(l) => {
            let b = l.baked();
            bitmap_texel(&b.0, x - b.1, y - b.2)
        }
    }
}

/// Bilinear sample of `inp` (bounds `b`) at a fractional LOCAL texel position `(u, v)`, edge-clamped
/// — the GPU sampler's half-texel-centred bilinear (horizontal then vertical lerp). Shared by the
/// YCbCr chroma upsample and the BitmapSource scale.
fn sample_bilinear(inp: &Input, b: Rect, u: f32, v: f32) -> [f32; 4] {
    let (iw, ih) = (b.width() as i32, b.height() as i32);
    let u = u.clamp(0.0, (iw - 1).max(0) as f32);
    let v = v.clamp(0.0, (ih - 1).max(0) as f32);
    let (tu0, tv0) = (u.floor() as i32, v.floor() as i32);
    let (tu1, tv1) = ((tu0 + 1).min(iw - 1), (tv0 + 1).min(ih - 1));
    let (fu, fv) = (u - tu0 as f32, v - tv0 as f32);
    let s = |cx: i32, cy: i32| eval_input(inp, b.l + cx, b.t + cy);
    let lerp = |a: [f32; 4], c: [f32; 4], t: f32| core::array::from_fn(|i| a[i] * (1.0 - t) + c[i] * t);
    lerp(lerp(s(tu0, tv0), s(tu1, tv0), fu), lerp(s(tu0, tv1), s(tu1, tv1), fu), fv)
}

/// Fixed-point bilinear for the BitmapSource scale: native's bitmap sampler works on 8-bit texels
/// with integer weights `w = round(frac·128)` and a truncating `(a·(128−w) + b·w) >> 7` per axis
/// (horizontal then vertical), not a float-rounded blend — so a 0.25 tap of 255 is 63, not 64.
/// Exact at integer positions, so it leaves the orientation (1:1) cases unchanged.
fn sample_bilinear_fixed8(inp: &Input, b: Rect, u: f32, v: f32) -> [f32; 4] {
    let (iw, ih) = (b.width() as i32, b.height() as i32);
    let u = u.clamp(0.0, (iw - 1).max(0) as f32);
    let v = v.clamp(0.0, (ih - 1).max(0) as f32);
    let (tu0, tv0) = (u.floor() as i32, v.floor() as i32);
    let (tu1, tv1) = ((tu0 + 1).min(iw - 1), (tv0 + 1).min(ih - 1));
    let (wu, wv) = (((u - tu0 as f32) * 128.0).round() as i32, ((v - tv0 as f32) * 128.0).round() as i32);
    let t = |cx: i32, cy: i32| eval_input(inp, b.l + cx, b.t + cy).map(|c| (c * 255.0).round() as i32);
    let (c00, c10, c01, c11) = (t(tu0, tv0), t(tu1, tv0), t(tu0, tv1), t(tu1, tv1));
    core::array::from_fn(|i| {
        let r0 = (c00[i] * (128 - wu) + c10[i] * wu) >> 7;
        let r1 = (c01[i] * (128 - wu) + c11[i] * wu) >> 7;
        ((r0 * (128 - wv) + r1 * wv) >> 7) as f32 / 255.0
    })
}

/// BitmapSource scaled source dimensions: `round(size · Scale)`.
fn bitmapsource_scaled(b: Rect, scale: [f32; 2]) -> (i32, i32) {
    ((b.width() as f32 * scale[0]).round() as i32, (b.height() as f32 * scale[1]).round() as i32)
}

/// BitmapSource Orientation: map an output pixel `(ox, oy)` back to the scaled-source position,
/// given the scaled dims `(sw, sh)`. The `D2D1_BITMAPSOURCE_ORIENTATION` enum values are NOT
/// sequential — verified against native (unique-pixel captures): 1 default, 2 flip-h, 3 rotate180,
/// 4 rotate180+flip-h (= flip-v), 5 rotate270+flip-h (= anti-transpose), 6 rotate90cw, 7 rotate90+
/// flip-h (= transpose), 8 rotate270cw. Values 5–8 swap width and height.
fn inverse_orient(o: u32, ox: i32, oy: i32, sw: i32, sh: i32) -> (i32, i32) {
    match o {
        2 => (sw - 1 - ox, oy),          // flip horizontal
        3 => (sw - 1 - ox, sh - 1 - oy), // rotate 180
        4 => (ox, sh - 1 - oy),          // rotate 180 + flip-h = flip vertical
        5 => (sw - 1 - oy, sh - 1 - ox), // rotate 270 + flip-h (anti-transpose)
        6 => (oy, sh - 1 - ox),          // rotate clockwise 90
        7 => (oy, ox),                   // rotate 90 + flip-h (transpose)
        8 => (sw - 1 - oy, ox),          // rotate clockwise 270
        _ => (ox, oy),                   // default
    }
}

/// Rank for precision comparison (by bit depth / range); UNKNOWN folds to the 8bpc default.
pub(super) fn prec_rank(p: u32) -> u8 {
    match p {
        5 => 4, // 32BPC_FLOAT
        4 => 3, // 16BPC_FLOAT
        3 => 2, // 16BPC_UNORM
        _ => 1, // 8BPC_UNORM / _SRGB / UNKNOWN
    }
}


/// A 16-bit UNORM texel as WARP's texture fetch reads it: `v·2⁻¹⁶ + v·0x2F800080` summed in f32, which lands an ulp
/// off `v / 65535` for some values (VM: the MULTI_SAMPLE_LINEAR fill kernel of r30 42563's R16G16B16A16_UNORM cells).
pub(crate) fn unorm16(v: u16) -> f32 {
    let v = v as f32;
    v * (1.0 / 65536.0) + v * f32::from_bits(0x2F80_0080)
}

/// Quantise a realised f32 colour to a `D2D1_BUFFER_PRECISION`, matching how native stores an
/// intermediate before a downstream shader samples it: 8/16 UNORM round-and-clamp to [0,1], 16FLOAT
/// rounds to half, 32FLOAT (and the unknown-float case) passes through (extended range kept).
pub(crate) fn quantize_to(p: u32, c: [f32; 4]) -> [f32; 4] {
    match p {
        2 => [
            crate::sampling::srgb::roundtrip(c[0]),
            crate::sampling::srgb::roundtrip(c[1]),
            crate::sampling::srgb::roundtrip(c[2]),
            (c[3] * 255.0).round_ties_even().clamp(0.0, 255.0) / 255.0,
        ],
        5 => c,
        4 => c.map(|v| crate::float::f16_to_f32(crate::float::f32_to_f16(v))),
        3 => c.map(|v| unorm16((v * 65535.0).round_ties_even().clamp(0.0, 65535.0) as u16)),
        _ => c.map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) / 255.0),
    }
}

/// The effect a float-target draw of `e` writes from: `e` with the pass-throughs Direct2D drops peeled off (VM, r29
/// 40171: a box under an Opacity of 1 keeps its float output).
fn float_root(e: &Effect) -> usize {
    let mut e = e.clone();
    loop {
        let next = match e.0.borrow().inputs.first() {
            Some(Input::Effect(i)) if e.is_identity_op() => i.clone(),
            _ => break,
        };
        e = next;
    }
    Rc::as_ptr(&e.0) as *const () as usize
}

/// An input's buffer precision: a bitmap leaf is its own 8bpc format (B8G8R8A8), regardless of the
/// context; an effect input is that effect's output precision (context, optionally lowered by PROPERTY).
pub(super) fn input_precision(inp: &Input) -> u32 {
    match inp {
        Input::Bitmap(b) => format_precision(b.format),
        Input::Effect(e) => e.out_precision(),
        Input::List(l) => format_precision(l.baked().0.format),
    }
}

/// A DXGI format's D2D1_BUFFER_PRECISION (8BPC_UNORM for everything that is not a wide format).
pub(crate) fn format_precision(f: DXGI_FORMAT) -> u32 {
    match f {
        DXGI_FORMAT_R32G32B32A32_FLOAT => 5,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R16G16B16A16_UNORM => 3,
        _ => 1,
    }
}

/// WARP's blit of an 8bpc image `bmp` whose top-left lands at the fractional device position `dev`, from the atlas
/// Direct2D renders it into: per device pixel, LINEAR rounds the texel position to 1/256, then lerps between the two
/// rows and between the two columns, each `a + ((b − a)·f + 128) >> 8`; NEAREST (`point`) takes the texel under the
/// pixel centre. Texels past the image are transparent. The result as a device-aligned bitmap and its top-left
/// device pixel.
///
/// Under PLUS (`plus`) WARP blits through its own integer kernel, which floors the texel position to 1/256, lerps each
/// column at 15 bits, `(256·top + fy·(bottom − top)) >> 1`, then across, `left + ⌊fx·(right − left)/256⌋`, and
/// truncates by `>> 7` before the saturating add.
fn atlas_blit(bmp: &Bitmap, dev: [f32; 2], point: bool, plus: bool) -> ([i32; 2], Bitmap) {
    let (w, h) = (bmp.width as i32, bmp.height as i32);
    let (l, t) = ((dev[0] - 1.0).floor() as i32, (dev[1] - 1.0).floor() as i32);
    let (r, b) = ((dev[0] + w as f32).ceil() as i32, (dev[1] + h as f32).ceil() as i32);
    let (ow, oh) = ((r - l).max(0) as u32, (b - t).max(0) as u32);
    let texel = |x: i32, y: i32| -> [i32; 4] {
        if x < 0 || y < 0 || x >= w || y >= h {
            return [0; 4];
        }
        let i = (y * w + x) as usize * 4;
        core::array::from_fn(|c| bmp.premul_bgra[i + c] as i32)
    };
    let lerp = |a: [i32; 4], b: [i32; 4], f: i32| -> [i32; 4] { core::array::from_fn(|c| a[c] + (((b[c] - a[c]) * f + 128) >> 8)) };
    let mut px = vec![0u8; (ow * oh * 4) as usize];
    for y in 0..oh as i32 {
        let pos = |v: f32| if plus { v.floor() as i32 } else { v.round() as i32 };
        let fv = pos(((t + y) as f32 - dev[1]) * 256.0);
        let (y0, ay) = (fv >> 8, fv & 255);
        for x in 0..ow as i32 {
            let fu = pos(((l + x) as f32 - dev[0]) * 256.0);
            let (x0, ax) = (fu >> 8, fu & 255);
            // NEAREST covers the pixels whose centres lie strictly inside the placed rect: a centre on its left or top edge
            // stays clear, as on its right and bottom (VM probes of a HARD blur and an Invert drawn so at (12.25, 9.5),
            // (12.5, 9.25) and (12.5, 9.5): the top row or left column untouched; a bitmap's DrawImage did so already).
            let (cu, cv) = ((l + x) as f32 + 0.5 - dev[0], (t + y) as f32 + 0.5 - dev[1]);
            let v = if point {
                if cu <= 0.0 || cv <= 0.0 { [0; 4] } else { texel(cu.floor() as i32, cv.floor() as i32) }
            } else if plus {
                let column = |a: [i32; 4], b: [i32; 4]| -> [i32; 4] { core::array::from_fn(|c| (256 * a[c] + ay * (b[c] - a[c])) >> 1) };
                let (left, right) = (column(texel(x0, y0), texel(x0, y0 + 1)), column(texel(x0 + 1, y0), texel(x0 + 1, y0 + 1)));
                core::array::from_fn(|c| (left[c] + ((ax * (right[c] - left[c])) >> 8)) >> 7)
            } else {
                let left = lerp(texel(x0, y0), texel(x0, y0 + 1), ay);
                let right = lerp(texel(x0 + 1, y0), texel(x0 + 1, y0 + 1), ay);
                lerp(left, right, ax)
            };
            let i = (y as u32 * ow + x as u32) as usize * 4;
            for c in 0..4 {
                px[i + c] = v[c].clamp(0, 255) as u8;
            }
        }
    }
    ([l, t], Bitmap { width: ow, height: oh, premul_bgra: px, ..bmp.clone() })
}

/// A float (R32/R16_FLOAT) input bitmap decoded to the 8bpc premultiplied-BGRA the filter and affine
/// resample paths read. Those paths index `premul_bgra` as 4-byte BGRA8 (`builtin::filters::Buf` /
/// `premul_at` / `sample`), so a 16-/8-byte float texel would be read as garbage. Decode each texel
/// with the format-aware [`bitmap_texel`] and store it through the same UNORM8 round/clamp as a native
/// 8bpc node ([`store`]). ponytail: the filter family's working buffer is UNORM8, so an HDR value (>1)
/// clamps to 1 here; byte-exact HDR preservation for a float input would need the float-intermediate
/// rework (the open effect-precision item) plus a native oracle to pin it — neither available now.
pub(crate) fn float_input_to_bgra8(b: &Bitmap) -> Bitmap {
    let (w, h) = (b.width as usize, b.height as usize);
    let mut data = vec![0u8; w * h * 4];
    for i in 0..w * h {
        store(&mut data, i * 4, bitmap_texel(b, (i % w) as i32, (i / w) as i32));
    }
    Bitmap {
        width: b.width,
        height: b.height,
        premul_bgra: data,
        format: DXGI_FORMAT_B8G8R8A8_UNORM,
        alpha: D2D1_ALPHA_MODE_PREMULTIPLIED,
        dpi: b.dpi,
    }
}

thread_local! {
    /// Set while a distributed Composite's inputs draw ([`plan::distributed`]): their graph is already planned.
    static PLAN_HELD: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// A pass a graph drew below its output: its depth below the output, size and texels ([`PASS_WRITES`]).
pub(crate) type PassWrite = (u32, [i32; 2], plan::Texels);

/// [`DeviceContext::aniso_effect_atlas`]'s atlas as its resample reads it: the `r` request at `at` and a texel around it,
/// moved a texel in. Past the request each texel is what the set left there once it rendered, every graph of the batch's
/// passes included (VM DDI and atlas readbacks of r47 47628: the right column from a later DrawImage's pass beside the
/// request; r46 46891's seed: the left one from an earlier DrawImage's Sharpen left of a request at (2, 0)); at the
/// texture's edge the sampler clamps onto the request's own edge texel. Off SOURCE_OVER (`!sides`) the left and top clamp
/// so too.
/// ponytail: r46 46456's PLUS draw keeps a texel of its own slot around the request there (VM DDI: its image a texel
/// further in than its slot's corner); unmodelled, so those sides clamp.
fn aniso_band(mut atlas: Bitmap, at: [i32; 2], r: [i32; 2], sides: bool) -> Bitmap {
    let set = crate::context::FRAME_SET.with(|f| f.borrow().clone());
    let (w, h) = (atlas.width as usize, atlas.height as usize);
    let px = &atlas.premul_bgra;
    let mut q = vec![0u8; px.len()];
    for fy in 0..(r[1] + 2).min(h as i32) {
        for fx in 0..(r[0] + 2).min(w as i32) {
            let lo = if sides { [0, 0] } else { at };
            let t = [(at[0] - 1 + fx).max(lo[0]), (at[1] - 1 + fy).max(lo[1])];
            let l = [t[0] - at[0], t[1] - at[1]];
            let i = (fy as usize * w + fx as usize) * 4;
            if l[0] >= 0 && l[1] >= 0 && l[0] < r[0] && l[1] < r[1] {
                let j = (l[1] as usize * w + l[0] as usize) * 4;
                q[i..i + 4].copy_from_slice(&px[j..j + 4]);
                continue;
            }
            let hit = set.borrow_mut().texel_at(2, t[0], t[1]);
            if let Some((t, lx, ly)) = hit {
                let v = t(lx, ly);
                for k in 0..4 { q[i + k] = (v[k].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8; }
            }
        }
    }
    atlas.premul_bgra = q;
    atlas
}

/// Book the passes the graph drew below its output ([`PASS_WRITES`]) on the frame's atlas set, the output at `base`: each on
/// its depth's shelf, after what the set's earlier graphs booked there, as Direct2D packs a batch's graphs (VM DDI of r47
/// 47628's two DrawImages of one lighting chain: the second's passes beside the first's on every depth).
fn commit_pass_writes(base: u32) {
    let set = crate::context::FRAME_SET.with(|f| f.borrow().clone());
    for (depth, size, texels) in PASS_WRITES.with(|c| c.take()) {
        let at = plan::book_at(base + depth, size[0], size[1]);
        if let Some(at) = at { set.borrow_mut().record(base + depth, at, size, texels); }
    }
}

/// A DPI-staged Sharpen over a bitmap unpremultiplies its prescaled input in a POINT pass of its own, two atlases below the
/// stage's output: its draw rect grown by two each side, from the atlas origin, each texel the prescale's stored texel
/// nearest it (the 9-quad's CLAMP over what the prescale stored) as straight colour rounded to a byte, alpha kept. Past the
/// output's request in the texture they share, an ANISOTROPIC resample reads those straight bytes as premultiplied (VM DDI
/// and atlas readbacks of r46 46891's probe: the 6x12 pass at (0, 0) of the texture the post-scale then clears 3x8 of).
/// The prescale's stored texels are a pass of their own, three below the output (VM DDI of r46 46891's seed: an MSL draw's
/// 1x8 prescale at (0, 0) of the fourth depth, a later ANISOTROPIC draw's unpremultiply beside it at (1, 0)). Whether it
/// drew.
fn unpremultiply_pass(inp: &Bitmap, rect: [i32; 2]) -> bool {
    if inp.format != DXGI_FORMAT_B8G8R8A8_UNORM || inp.width == 0 || inp.height == 0 || rect.iter().any(|&v| !(1..=508).contains(&v)) {
        return false;
    }
    let (w, h) = (inp.width as i32, inp.height as i32);
    let px = |x: i32, y: i32| { let i = ((y * w + x) * 4) as usize; [inp.premul_bgra[i], inp.premul_bgra[i + 1], inp.premul_bgra[i + 2], inp.premul_bgra[i + 3]] };
    // What the prescale stored: its texels that hold anything.
    let (mut lo, mut hi) = ([w, h], [-1, -1]);
    for y in 0..h {
        for x in 0..w {
            if px(x, y)[3] != 0 { lo = [lo[0].min(x), lo[1].min(y)]; hi = [hi[0].max(x), hi[1].max(y)]; }
        }
    }
    if hi[0] < lo[0] {
        return false;
    }
    let pre: Vec<[f32; 4]> = (lo[1]..=hi[1]).flat_map(|y| (lo[0]..=hi[0]).map(move |x| (x, y))).map(|(x, y)| px(x, y).map(|v| v as f32 / 255.0)).collect();
    let (pw, pre) = (hi[0] - lo[0] + 1, Rc::new(pre));
    PASS_WRITES.with(|c| c.borrow_mut().push((3, [pw, hi[1] - lo[1] + 1], Rc::new(move |x, y| pre[(y * pw + x) as usize]))));
    let [rw, rh] = rect;
    let texels: Vec<[f32; 4]> = (0..rh + 4).flat_map(|y| (0..rw + 4).map(move |x| (x, y))).map(|(x, y)| {
        let p = px((x - 2).clamp(lo[0], hi[0]), (y - 2).clamp(lo[1], hi[1]));
        let a = p[3] as f32;
        let c = |v: u8| if p[3] == 0 { 0.0 } else { ((v as f32 * 255.0 / a) + 0.5).floor().min(255.0) };
        [c(p[0]) / 255.0, c(p[1]) / 255.0, c(p[2]) / 255.0, a / 255.0]
    }).collect();
    let (tw, texels) = (rw + 4, Rc::new(texels));
    PASS_WRITES.with(|c| c.borrow_mut().push((2, [rw + 4, rh + 4], Rc::new(move |x, y| texels[(y * tw + x) as usize]))));
    true
}

thread_local! {
    /// The effect a DrawImage is drawing straight into a float target (its address; 0 when none): its
    /// last draw writes that target, so a custom shader there keeps a linear tap's full precision.
    static FLOAT_DRAWN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The visible region of the effect draw being realized (device pixels), for the blurs inside it.
    static DRAW_VIEWPORT: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    /// The physical pre-pass request of a finite directional graph, independent of its final image filter.
    static DIRECTIONAL_PRE_CLIP: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    /// The draw viewport's top-left in effect pixels when it is not the requested rect's (a direct
    /// `DrawImage` under a clip: the passes cover the clip, the last lands in target coordinates).
    static DRAW_ORIGIN: std::cell::Cell<Option<[i32; 2]>> = const { std::cell::Cell::new(None) };
    /// A 2D affine's LINEAR samples stay float: its pass is linked into the point-wise effect that reads it.
    static LINK_FLOAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The draw being realized is MULTI_SAMPLE_LINEAR, its intermediate framed at [`DRAW_ORIGIN`].
    static MSL_FRAMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The draw renders the effect's root transform in a whole-pixel frame: an ANISOTROPIC one, or a MULTI_SAMPLE_LINEAR
    /// one under BOUNDED_SOURCE_COPY.
    static WHOLE_FRAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The draw resamples the effect's output from an atlas: MULTI_SAMPLE_LINEAR or ANISOTROPIC, unless drawn whole and direct.
    static RESAMPLED_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The effect being realized draws its last pass straight onto the 8-bit target: that target, in effect pixels.
    static DIRECT_DRAW: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    /// The 3D transform [`Effect::realized_f`] realizes for a point-wise effect linked into its pass: its filtered texel unrounded.
    static TRANSFORM_LINKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A point-wise root's [`DIRECT_DRAW`] while it evaluates, keyed by that effect, which alone draws onto the target.
    static DIRECT_ROOT: std::cell::Cell<Option<(usize, Rect)>> = const { std::cell::Cell::new(None) };
    /// The blur a colour pass is linked into, and that pass ([`Effect::upscale_linked`]).
    static BLUR_POST: std::cell::RefCell<Option<(usize, Rc<dyn Fn([f32; 4]) -> [f32; 4]>, bool)>> = const { std::cell::RefCell::new(None) };
    /// The request an image brush realizes its effect over, its top-left at the origin of the brush's atlas
    /// (the image brush realization in `realize_effect_px_inner`).
    static BRUSH_RT: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    /// Set while an RgbToHue or HueToRgb reads its input: a DirectionalBlur's post-rotation under it stays stored.
    static POST_APART: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The filter being realized is a fast DrawImage's root, its last pass drawn straight onto the target ([`DIRECT_DRAW`]).
    static FILTER_DIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`BRUSH_RT`]'s realization is the first intermediate of the frame's atlas set, at an atlas's origin.
    static BRUSH_AT_ORIGIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Where [`BRUSH_RT`]'s realization renders when the set already holds it ([`DeviceContext::strip_slot`]).
    static BRUSH_SLOT: std::cell::Cell<Option<[i32; 2]>> = const { std::cell::Cell::new(None) };
    /// Frame and input shelf cursors before the current image graph is planned.
    static EFFECT_PLANE_BASE: std::cell::Cell<Option<([i32; 2], [i32; 2])>> = const { std::cell::Cell::new(None) };
    static LIGHT_POST_REQUEST: std::cell::Cell<Option<(usize, Rect)>> = const { std::cell::Cell::new(None) };
    static LIGHT_POST_FRAME: std::cell::Cell<Option<(usize, Rect)>> = const { std::cell::Cell::new(None) };
    /// An image brush is being made ([`DeviceContext::strip_slot`]).
    pub(crate) static BRUSH_CREATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The drawn root effect (by identity) and its output's request when an unbatched slow-path CUBIC draw realizes it
    /// ([`Effect::hq_slot_origin`]).
    static HQ_SLOW_REQ: std::cell::Cell<Option<(usize, Rect)>> = const { std::cell::Cell::new(None) };
    /// Set while a consumer that reads its input through a mirror border (a HARD DirectionalBlur) realizes a Shadow:
    /// the border's cells then colour the Shadow's stored blur (`filters::shadow_in`).
    static SHADOW_STORED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The image rectangle (image space) a DrawImage of the root effect is cropped to: the realize covers only it.
    pub(crate) static IMAGE_CROP: std::cell::Cell<Option<[f32; 4]>> = const { std::cell::Cell::new(None) };
    /// The corner of an ANISOTROPIC DrawImage's need through an image rectangle, where the root transform's intermediate is
    /// framed.
    static CROP_FRAME: std::cell::Cell<Option<[i32; 2]>> = const { std::cell::Cell::new(None) };
    /// Set around an effect DrawImage's placement when its graph renders a pass into an intermediate (not a Border
    /// straight over a bitmap, which its draw samples itself).
    static RENDERS_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// What the graph's realization drew into the atlases below its output, for the draw that places the output in its atlas
    /// set to book on the set's shelves ([`commit_pass_writes`]): each pass's depth below the output, size and texels.
    /// Cleared as an effect DrawImage starts.
    pub(crate) static PASS_WRITES: core::cell::RefCell<Vec<PassWrite>> = const { core::cell::RefCell::new(Vec::new()) };
    /// Set around an effect DrawImage's placement when its graph leaves its bitmap as it is ([`Effect::passthrough_size`]).
    static PASSES_THROUGH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`DeviceContext::realize_effect_cells`]' request, in effect pixels, for the root blur.
    static BORDER_CELLS: std::cell::RefCell<Option<builtin::filters::BorderCells>> = const { std::cell::RefCell::new(None) };
    /// Pixels per DIP for the DIP-valued properties (the blurs' standard deviation) while an effect
    /// draws in device-pixel space (`DeviceContext::draw_image_effect` at a DPI other than 96).
    static DIP_SCALE: std::cell::Cell<f32> = const { std::cell::Cell::new(1.0) };
    /// Set while [`Effect::local_bounds`] asks for the graph's rect: a matrix transform's bounds are then d2d1's rect, not
    /// the unbounded stand-in it renders over, and no bounds are cached.
    static LOCAL_RECTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The DrawImage offset in DIPs and the axis DPI scales while that draw runs in device-pixel space: Direct2D folds the
    /// DIP offset through the DPI-scaled world into the image's matrix ([`DeviceContext::blit_effect_bitmap`]).
    static DIP_OFFSET: std::cell::Cell<Option<([f32; 2], [f32; 2])>> = const { std::cell::Cell::new(None) };
    /// Set while a Scale or DPI transform realizes its unbounded input over the need its output maps back to: a 2D affine
    /// under it reads its own input under that request, not under the draw's viewport ([`Effect::affine_input`]).
    static NESTED_NEED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The DPI of the context an effect draws on, while it draws: a Crop takes its rect's pixels at it, whatever the DPI
    /// it was made at (VM: a crop made at 96 dpi and drawn at 192 covers what one made at 192 does).
    static RENDER_DPI: std::cell::Cell<Option<(f32, f32)>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with [`RENDER_DPI`] at `dpi`, re-measuring bounds that read it.
fn at_render_dpi<T>(dpi: (f32, f32), f: impl FnOnce() -> T) -> T {
    let prev = RENDER_DPI.with(|c| c.replace(Some(dpi)));
    if prev != Some(dpi) { bump_bounds_epoch(); }
    let out = f();
    RENDER_DPI.with(|c| c.set(prev));
    if prev != Some(dpi) { bump_bounds_epoch(); }
    out
}

/// Realise an input to a bitmap + its origin (a bitmap leaf is used directly). Used by resampling
/// nodes that need a sampleable texture.
/// The per-axis round-vs-floor the DisplacementMap image `Sample` uses. WARP's `Sample` rounds
/// (cvtps2dq) the Q8 texel address by the realized texture size: a direct bitmap is content-realized
/// (a non-pow2 size rounds), an intermediate is placed in the pow2 realization atlas (floor). So round
/// only a content bitmap's non-pow2 axes; an intermediate (or a pow2 bitmap) floors as before.
fn disp_round(input: &Input, image: &Bitmap) -> [bool; 2] {
    let content = matches!(input, Input::Bitmap(_));
    [
        content && !(image.width as u32).is_power_of_two(),
        content && !(image.height as u32).is_power_of_two(),
    ]
}

fn realize_input(inp: &Input) -> (Bitmap, i32, i32) {
    match inp {
        // A float leaf is decoded to 8bpc first: its consumers (the 8bpc filter family + affine
        // resample) read `premul_bgra` as BGRA8, which would otherwise mis-read the raw float texels.
        Input::Bitmap(b) if b.format != DXGI_FORMAT_B8G8R8A8_UNORM => (float_input_to_bgra8(b), 0, 0),
        Input::Bitmap(b) => ((**b).clone(), 0, 0),
        // So is a float effect output an 8bpc consumer reads (it lowered its own precision).
        Input::Effect(e) => match e.realize() {
            (b, x, y) if crate::float::is_highp(b.format) => (float_input_to_bgra8(&b), x, y),
            r => r,
        },
        Input::List(l) => match &*l.baked() {
            (b, x, y) if b.format != DXGI_FORMAT_B8G8R8A8_UNORM => (float_input_to_bgra8(b), *x, *y),
            (b, x, y) => (b.clone(), *x, *y),
        },
    }
}

/// Realize an input over the finite device rect `r` (placed at its top-left) — for a filter whose
/// input is INFINITE (Border/Tile extend): realizing the input's own (infinite) bounds would overflow,
/// so the filter asks only for the sub-rect its output needs. A finite bitmap input has no infinite
/// case and realizes whole. `highp` keeps a float effect output in float (8bpc otherwise).
fn realize_input_at(inp: &Input, r: Rect, highp: bool) -> (Bitmap, i32, i32) {
    match inp {
        Input::Effect(e) => {
            let bmp = e.realize_rect(r);
            let bmp = if !highp && crate::float::is_highp(bmp.format) { float_input_to_bgra8(&bmp) } else { bmp };
            (bmp, r.l, r.t)
        }
        _ if highp => realize_input_hp(inp),
        _ => realize_input(inp),
    }
}

/// [`realize_input`] for a consumer above 8bpc: a float leaf or float effect output stays float (its
/// readers decode by format), so HDR and sub-LSB values reach the effect.
fn realize_input_hp(inp: &Input) -> (Bitmap, i32, i32) {
    match inp {
        Input::Bitmap(b) => ((**b).clone(), 0, 0),
        Input::Effect(e) => e.realize(),
        Input::List(l) => (*l.baked()).clone(),
    }
}

/// A premultiplied R32G32B32A32_FLOAT bitmap of `w × h` RGBA values.
fn float_bitmap(w: u32, h: u32, px: impl Iterator<Item = [f32; 4]>) -> Bitmap {
    Bitmap {
        width: w,
        height: h,
        premul_bgra: px.flat_map(|c| c.into_iter().flat_map(f32::to_le_bytes)).collect(),
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        alpha: D2D1_ALPHA_MODE_PREMULTIPLIED,
        dpi: (96.0, 96.0),
    }
}

/// [`sample`] for a bitmap of any format, in f32: nearest, or bilinear with 8-bit fractional weights.
fn sample_hp(b: &Bitmap, tx: f32, ty: f32, linear: bool, soft: bool) -> [f32; 4] {
    let (w, h) = (b.width as i32, b.height as i32);
    let fetch = |x: i32, y: i32| {
        if soft {
            bitmap_texel(b, x, y)
        } else {
            bitmap_texel(b, x.clamp(0, w - 1), y.clamp(0, h - 1))
        }
    };
    if !linear {
        return fetch(tx.floor() as i32, ty.floor() as i32);
    }
    let (fx, fy) = (tx - 0.5, ty - 0.5);
    let (x0, y0) = (fx.floor(), fy.floor());
    let q = |f: f32| (f * 256.0).floor() / 256.0;
    let (wx, wy) = (q(fx - x0), q(fy - y0));
    let (x0, y0) = (x0 as i32, y0 as i32);
    let (c00, c10, c01, c11) = (fetch(x0, y0), fetch(x0 + 1, y0), fetch(x0, y0 + 1), fetch(x0 + 1, y0 + 1));
    core::array::from_fn(|k| {
        let top = c00[k] + (c10[k] - c00[k]) * wx;
        let bot = c01[k] + (c11[k] - c01[k]) * wx;
        top + (bot - top) * wy
    })
}

/// Row-major 4×4 identity (3D-transform default matrix).
const IDENTITY_M44: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Premultiplied RGBA f32 at integer pixel `(x,y)`; transparent black outside the bitmap (D2D
/// zero-fill for an unbound/out-of-range input region).
fn bitmap_texel(b: &Bitmap, x: i32, y: i32) -> [f32; 4] {
    if x < 0 || y < 0 || x >= b.width as i32 || y >= b.height as i32 {
        return [0.0; 4];
    }
    let n = y as usize * b.width as usize + x as usize;
    let d = &b.premul_bgra;
    // A float source bitmap keeps its own precision (R32/R16 FLOAT, RGBA order); a byte bitmap is BGRA8.
    if b.format == DXGI_FORMAT_R32G32B32A32_FLOAT {
        let i = n * 16;
        core::array::from_fn(|k| f32::from_le_bytes([d[i + 4 * k], d[i + 4 * k + 1], d[i + 4 * k + 2], d[i + 4 * k + 3]]))
    } else if b.format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        let i = n * 8;
        core::array::from_fn(|k| crate::float::f16_to_f32(u16::from_le_bytes([d[i + 2 * k], d[i + 2 * k + 1]])))
    } else if b.format == DXGI_FORMAT_R16G16B16A16_UNORM {
        let i = n * 8;
        core::array::from_fn(|k| unorm16(u16::from_le_bytes([d[i + 2 * k], d[i + 2 * k + 1]])))
    } else if b.format == DXGI_FORMAT_A8_UNORM {
        [0.0, 0.0, 0.0, d[n] as f32 / 255.0]
    } else if b.format == DXGI_FORMAT_R8_UNORM {
        [d[n] as f32 / 255.0, 0.0, 0.0, 1.0]
    } else if b.format == DXGI_FORMAT_R8G8_UNORM {
        [d[n * 2] as f32 / 255.0, d[n * 2 + 1] as f32 / 255.0, 0.0, 1.0]
    } else if b.format == DXGI_FORMAT_R8G8B8A8_UNORM {
        core::array::from_fn(|k| d[n * 4 + k] as f32 / 255.0)
    } else {
        let i = n * 4;
        [d[i + 2] as f32 / 255.0, d[i + 1] as f32 / 255.0, d[i] as f32 / 255.0, d[i + 3] as f32 / 255.0]
    }
}

/// Store premultiplied RGBA f32 as premultiplied BGRA8, rounding each channel to nearest-even and
/// clamping (the final/only quantisation; WARP's UNORM store).
fn store(data: &mut [u8], i: usize, c: [f32; 4]) {
    let q = |v: f32| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
    data[i] = q(c[2]);
    data[i + 1] = q(c[1]);
    data[i + 2] = q(c[0]);
    data[i + 3] = q(c[3]);
}

// --- extend / tile / composite / colour-matrix math --------------------------------------------

/// Fold an index into `[0, n)` per a `D2D1_EXTEND_MODE` (0 clamp, 1 wrap, 2 mirror). `n ≥ 1`.
fn fold(c: i32, n: i32, mode: u32) -> i32 {
    if n <= 0 {
        return 0;
    }
    match mode {
        1 => c.rem_euclid(n),
        2 => {
            let m = c.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
        _ => c.clamp(0, n - 1),
    }
}

/// Tile point-sample index: wrap the scene centre into the tile window, then floor to a texel
/// (Tile: `wrapped = rel − floor(rel/size)·size`, MinMagMipPoint).
fn tile_coord(x: i32, origin: i32, size: i32) -> i32 {
    if size <= 0 {
        return origin;
    }
    let rel = x as f32 + 0.5 - origin as f32;
    let wrapped = rel - (rel / size as f32).floor() * size as f32;
    origin + wrapped.floor() as i32
}

/// Porter-Duff factors `(srcF, dstF)` for a `D2D1_COMPOSITE_MODE` (R21).
/// One Composite step of the premultiplied `src` onto `dst`. MASK_INVERT is no linear blend: rgb `(1 − αs)·d + (1 − d)·s`
/// and the destination's alpha, as the target's MASK_INVERT composite (VM: a Composite of two bitmaps, a source texel
/// past the destination keeping its colour at alpha 0, r27 32542).
fn composite_px(mode: u32, src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    if mode == 12 {
        return [(1.0 - src[3]) * dst[0] + (1.0 - dst[0]) * src[0], (1.0 - src[3]) * dst[1] + (1.0 - dst[1]) * src[1],
            (1.0 - src[3]) * dst[2] + (1.0 - dst[2]) * src[2], dst[3]];
    }
    let (sf, df) = composite_factors(mode, src[3], dst[3]);
    core::array::from_fn(|c| sf * src[c] + df * dst[c])
}

fn composite_factors(mode: u32, src_a: f32, dst_a: f32) -> (f32, f32) {
    match mode {
        1 => (1.0 - dst_a, 1.0),       // DestinationOver
        2 => (dst_a, 0.0),             // SourceIn
        3 => (0.0, src_a),             // DestinationIn
        4 => (1.0 - dst_a, 0.0),       // SourceOut
        5 => (0.0, 1.0 - src_a),       // DestinationOut
        6 => (dst_a, 1.0 - src_a),     // SourceAtop
        7 => (1.0 - dst_a, src_a),     // DestinationAtop
        8 => (1.0 - dst_a, 1.0 - src_a), // Xor
        9 => (1.0, 1.0),               // Plus
        10 | 11 => (1.0, 0.0),         // SourceCopy, BoundedSourceCopy (its bounds are the caller's)
        _ => (1.0, 1.0 - src_a),       // SourceOver (0)
    }
}

// --- effect bilinear texture filter (R3) ------------------------------------------------------

/// Sample the input bitmap at texel-space `(tx, ty)` (texel centres at integer+0.5). SOFT reads
/// transparent black outside the bitmap, HARD clamps to the edge texel. Returns premultiplied RGBA
/// f32. Both filters go through WARP's JIT-confirmed effect `sample` kernel ([`sample::sample_linear`]:
/// `·257/65536` corner conversion, Q8 weights, f32 product-sum) — the affine transform's pixel shader
/// calls that same `Sample` intrinsic, so reusing it (not `/255` + a nested lerp) closes the ≤1-LSB gap.
fn sample(b: &Bitmap, tx: f32, ty: f32, linear: bool, soft: bool) -> [f32; 4] {
    let (w, h) = (b.width as i32, b.height as i32);
    let fetch = |x: i32, y: i32| -> [i32; 4] {
        let (x, y) = if soft {
            if x < 0 || y < 0 || x >= w || y >= h {
                return [0; 4];
            }
            (x, y)
        } else {
            (x.clamp(0, w - 1), y.clamp(0, h - 1))
        };
        let i = (y as usize * b.width as usize + x as usize) * 4;
        let d = &b.premul_bgra;
        [d[i + 2] as i32, d[i + 1] as i32, d[i] as i32, d[i + 3] as i32] // R,G,B,A bytes
    };
    if !linear {
        return fetch(tx.floor() as i32, ty.floor() as i32).map(|c| c as f32 / 255.0);
    }
    sample::sample_linear(tx, ty, fetch)
}

// --- DeviceContext wiring ----------------------------------------------------------------------

impl DeviceContext {
    /// Render a **closed** command list over the effect-pixel rect `r` into a transparent intermediate, SOURCE_OVER:
    /// what an effect reads of a command-list input. Effects run in device pixels, so the list draws at the
    /// context's DPI (scaled by [`DIP_SCALE`] inside a device-pixel draw) with no world transform, `r`'s top-left
    /// at the intermediate's origin. A float target, or a float buffer precision, renders it at float as native
    /// does (a gradient list under UnPremultiply into a Float32 target equals the direct fill; probe); else BGRA8.
    /// A list's content bounds in the space its input is rendered in (the context DPI times the effect's DIP
    /// scale, no world transform): the union of its draws' bounds, each taken as recorded and rounded out to
    /// pixels. `None` when a draw leaves them undecided (a glyph run, an effect) or they are unbounded.
    fn list_content(&mut self, list: &CommandList) -> Option<Rect> {
        let k = DIP_SCALE.with(|s| s.get());
        let (dx, dy) = self.get_dpi();
        let cmds = list.0.borrow().cmds.clone();
        let mut rects = Vec::new();
        if !self.cmds_rects(&cmds, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (dx * k, dy * k), &mut rects) {
            return None;
        }
        let u = rects.iter().fold(None::<[f32; 4]>, |u, r| {
            Some(u.map_or(*r, |u| [u[0].min(r[0]), u[1].min(r[1]), u[2].max(r[2]), u[3].max(r[3])]))
        });
        let Some(u) = u else { return Some(Rect { l: 0, t: 0, r: 0, b: 0 }) };
        let lim = (1u32 << 30) as f32;
        if u.iter().any(|v| v.abs() >= lim) {
            return None;
        }
        Some(Rect { l: u[0] as i32, t: u[1] as i32, r: u[2] as i32, b: u[3] as i32 })
    }

    fn render_command_list(&mut self, list: &CommandList, r: Rect) -> Bitmap {
        let k = DIP_SCALE.with(|s| s.get());
        let (dx, dy) = self.get_dpi();
        let dpi = self.target_bitmap().map_or(96.0, |b| b.desc.dpi_x);
        let format = self.target_bitmap().map(|b| b.desc.format).filter(|f| crate::float::is_highp(*f))
            .or(match self.buffer_precision { 5 => Some(DXGI_FORMAT_R32G32B32A32_FLOAT), 4 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT), _ => None });
        let (w, h) = (r.width(), r.height());
        let inter = match format {
            Some(f) => crate::float::float_target(w, h, dpi, f, D2D1_ALPHA_MODE_PREMULTIPLIED),
            None => crate::context::bitmap_target(w, h, dpi),
        };
        // The replay runs on this context (a list from another device latches its domain error here, as a draw
        // does), then its transform, DPI and target are put back.
        let saved = self.set_target_bitmap(inter);
        let (tr, unit) = (self.get_transform(), self.get_unit_mode());
        self.set_unit_mode(0);
        self.set_dpi(dx * k, dy * k);
        // ponytail: a fractional DIP_SCALE leaves r's origin a rounding off whole; no scene draws a list input there.
        self.set_transform([1.0, 0.0, 0.0, 1.0, -(r.l as f32) * 96.0 / (dx * k), -(r.t as f32) * 96.0 / (dy * k)]);
        let outer = std::mem::replace(&mut self.list_input, true);
        self.draw_image(list, [0.0, 0.0], 0);
        self.list_input = outer;
        self.set_dpi(dx, dy);
        self.set_transform(tr);
        self.set_unit_mode(unit);
        let realized = self.take_target().expect("intermediate was just bound");
        if let Some(prev) = saved {
            self.set_target_bitmap(prev);
        }
        Bitmap {
            width: w,
            height: h,
            premul_bgra: realized.data,
            format: realized.desc.format,
            alpha: realized.desc.alpha_mode,
            dpi: (realized.desc.dpi_x, realized.desc.dpi_y),
        }
    }

    /// Render every command-list input of `effect`'s graph for a draw that shows the effect-pixel rect `need`:
    /// each over `need` grown by the filter reach between it and the output, Direct2D's required-input rect
    /// for the filters. Run at every entry that evaluates a graph, before anything reads its bounds.
    /// ponytail: a transform between a list and the output (Affine2D, Scale, 3D) maps its need 1:1 here.
    fn bake_lists(&mut self, effect: &Effect, need: Rect) {
        fn walk(e: &Effect, reach: i32, depth: u32, out: &mut Vec<(Effect, u32, Rc<ListInput>, i32)>) {
            if depth > 64 {
                return;
            }
            let reach = reach.saturating_add(if e.0.borrow().kind.is_filter() { e.filter_reach().max(0) } else { 0 });
            let inputs = e.0.borrow().inputs.clone();
            for (i, inp) in inputs.iter().enumerate() {
                match inp {
                    Input::List(l) => out.push((e.clone(), i as u32, l.clone(), reach)),
                    Input::Effect(c) => walk(c, reach, depth + 1, out),
                    Input::Bitmap(_) => {}
                }
            }
        }
        let mut lists = Vec::new();
        walk(effect, 0, 0, &mut lists);
        for (e, i, l, k) in lists {
            let r = Rect { l: need.l.saturating_sub(k), t: need.t.saturating_sub(k), r: need.r.saturating_add(k), b: need.b.saturating_add(k) };
            // An unbounded or degenerate need (a singular transform) renders nothing, as a target-sized cap would.
            const MAX_DIM: u32 = 16384;
            let r = if r.width() <= MAX_DIM && r.height() <= MAX_DIM { r } else { Rect { l: 0, t: 0, r: 0, b: 0 } };
            // The list is the image of what it records: its bounds are its content's, within the need. One that records
            // nothing drawable (its only path has infinite points) is empty, and an effect reading it outputs nothing.
            let r = match self.list_content(&l.list) {
                Some(c) if c.width() == 0 || c.height() == 0 => Rect { l: r.l, t: r.t, r: r.l, b: r.t },
                Some(c) => {
                    let i = r.intersect(c);
                    if i.width() == 0 || i.height() == 0 { Rect { l: r.l, t: r.t, r: r.l, b: r.t } } else { i }
                }
                _ => r,
            };
            let bmp = self.render_command_list(&l.list, r);
            *l.baked.borrow_mut() = Rc::new((bmp, r.l, r.t));
            e.set_input(i, Input::List(l)); // as a rebind does: the consumer's memo is stale
        }
    }

    /// The drawing target's buffer precision (D2D1_BUFFER_PRECISION) from its DXGI format.
    fn target_precision(&self) -> u32 {
        self.target.as_ref().map_or(1, |t| format_precision(t.desc.format))
    }

    /// An effect's output over the integer pixel rect `r` ([l, t, r, b]), realized as `DrawImage`
    /// would and stored 8bpc: the texels an `ID2D1ImageBrush` over the effect samples. `r` (the
    /// brush's BorderRect tile) is also the passes' requested rect, drawn at an atlas origin.
    pub(crate) fn realize_effect_px(&mut self, effect: &Effect, r: [i32; 4]) -> Bitmap {
        self.at_dip_scale(|dc| dc.realize_effect_px_inner(effect, r, None, false))
    }

    /// [`Self::realize_effect_px`] keeping a high-precision graph's output in float.
    pub(crate) fn realize_effect_px_highp(&mut self, effect: &Effect, r: [i32; 4]) -> Bitmap {
        self.at_dip_scale(|dc| dc.realize_effect_px_inner(effect, r, None, true))
    }

    /// [`Self::realize_effect_px`] for an image brush's Border drawn as cells, which asks its input for `request`; `highp`
    /// keeps a high-precision graph's output in float.
    pub(crate) fn realize_effect_px_for_border(&mut self, effect: &Effect, r: [i32; 4], request: [i32; 4], highp: bool) -> Bitmap {
        self.at_dip_scale(|dc| dc.realize_effect_px_inner(effect, r, Some(request), highp))
    }

    /// Run `f` with [`DIP_SCALE`] at this context's DIP-to-pixel scale: an image brush realizes its effect in device
    /// pixels as `DrawImage` does, so a blur's σ in DIPs is σ·dpi/96 there too (r27 32161: a blur image brush at 120 dpi
    /// blurred by σ px). At unequal axis DPIs or in pixel units the scale stays, as `DrawImage` keeps it.
    fn at_dip_scale<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let (dpx, dpy) = self.get_dpi();
        if self.get_unit_mode() != 0 || dpx != dpy || dpx == 96.0 {
            return at_render_dpi((dpx, dpy), || f(self));
        }
        let prev = DIP_SCALE.with(|s| s.replace(s.get() * dpx / 96.0));
        bump_bounds_epoch();
        let out = at_render_dpi((dpx, dpy), || f(self));
        DIP_SCALE.with(|s| s.set(prev));
        bump_bounds_epoch();
        out
    }

    fn realize_effect_px_inner(&mut self, effect: &Effect, r: [i32; 4], border: Option<[i32; 4]>, highp: bool) -> Bitmap {
        // A Border asks its input only for what its need folds onto, which the effect renders at the brush atlas's origin
        // (VM DDI of r30 42461's MULTI_SAMPLE_LINEAR Affine2D brush, CLAMP x WRAP: drawn over [18, 0, 42, 23] of its
        // [0, 0, 42, 23] tile, its texcoord planes fitted there; 26 texels ±1 to 0). The tile frame is kept around it.
        if let Some(q) = border.filter(|q| q[0] < q[2] && q[1] < q[3] && q[0] >= r[0] && q[1] >= r[1] && q[2] <= r[2] && q[3] <= r[3] && *q != r) {
            let inner = self.realize_effect_px_inner(effect, q, Some(q), highp);
            let (w, h) = ((r[2] - r[0]) as usize, (r[3] - r[1]) as usize);
            let (qw, qh) = (inner.width as usize, inner.height as usize);
            let bpp = if qw * qh == 0 { 4 } else { inner.premul_bgra.len() / (qw * qh) };
            let mut data = vec![0u8; w * h * bpp];
            let (dx, dy) = ((q[0] - r[0]) as usize, (q[1] - r[1]) as usize);
            for y in 0..qh.min(h - dy) {
                let n = qw.min(w - dx) * bpp;
                data[((y + dy) * w + dx) * bpp..][..n].copy_from_slice(&inner.premul_bgra[y * qw * bpp..][..n]);
            }
            return Bitmap { width: w as u32, height: h as u32, premul_bgra: data, ..inner };
        }
        let r = Rect { l: r[0], t: r[1], r: r[2], b: r[3] };
        let _ = effect.prepare_for_render();
        effect.set_render_precision(self.buffer_precision, self.target_precision());
        plan::clear(effect);
        self.bake_lists(effect, r);
        let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(r)));
        let prev_rt = BRUSH_RT.with(|c| c.replace(Some(r)));
        let strip = (Rc::as_ptr(&effect.0) as usize, [r.l, r.t, r.r, r.b]);
        let prev_origin = BRUSH_AT_ORIGIN.with(|c| c.replace(self.pool_empty(strip)));
        let slot = if BRUSH_CREATING.with(|c| c.get()) { None } else { self.strip_slot(strip) };
        let prev_slot = BRUSH_SLOT.with(|c| c.replace(slot));
        // A pre-downscaled Shadow's colour is its own ColorMatrix node after the expand, which d2d1 collapses into a Border
        // drawn as cells when what the Border asks of it lies within its bounds (or is empty); the cells then colour the
        // Shadow's stored blur, its expand plain (VM DDI of a Shadow image brush at 120 dpi: the expand a bare sample
        // truncated into its 8-bit target, the cells' `Mul o0, r0.xxxx, cb0[0]`; a request past the bounds, or the Border's
        // shader, keeps the colour in the expand).
        let stored = border.is_some_and(|q| {
            let b = effect.bounds();
            effect.0.borrow().kind == Kind::Shadow && (q[0] >= q[2] || q[1] >= q[3] || (q[0] >= b.l && q[1] >= b.t && q[2] <= b.r && q[3] <= b.b))
        });
        let prev_stored = SHADOW_STORED.with(|c| c.replace(stored));
        let mut bmp = if effect.graph_valid() && r.width() > 0 && r.height() > 0 { effect.realize_rect_clipped(r, [0.0; 2], Some(r)) } else { float_bitmap(0, 0, std::iter::empty()) };
        // Past the image's bounds the tile is transparent, whatever the effect would compute there (r46 46621: a
        // ColorMatrix whose alpha offset lifts transparent black, behind a source rect wider than its input; VM: the
        // tile's band past the bitmap draws nothing).
        let b = effect.bounds();
        let (w, h) = (bmp.width as usize, bmp.height as usize);
        if w * h > 0 && (w as u32, h as u32) == (r.width(), r.height()) && !(b.l <= r.l && b.t <= r.t && b.r >= r.r && b.b >= r.b) {
            let bpp = bmp.premul_bgra.len() / (w * h);
            for (y, row) in bmp.premul_bgra.chunks_exact_mut(w * bpp).enumerate() {
                let py = r.t + y as i32;
                for (x, p) in row.chunks_exact_mut(bpp).enumerate() {
                    let px = r.l + x as i32;
                    if px < b.l || px >= b.r || py < b.t || py >= b.b {
                        p.fill(0);
                    }
                }
            }
        }
        SHADOW_STORED.with(|c| c.set(prev_stored));
        BRUSH_RT.with(|c| c.set(prev_rt));
        BRUSH_AT_ORIGIN.with(|c| c.set(prev_origin));
        BRUSH_SLOT.with(|c| c.set(prev_slot));
        self.mark_pool_used(strip);
        DRAW_VIEWPORT.with(|v| v.set(prev));
        if crate::float::is_highp(bmp.format) && !highp { float_input_to_bgra8(&bmp) } else { bmp }
    }

    /// An image brush's border cells over `effect` ([`builtin::filters::BorderCells`], effect pixels):
    /// the cells-drawn intermediate for a full-res blur or a pinned anisotropic perspective pass. Otherwise the caller
    /// fills the cells from the realized tile `tile`. The input pass covers `request`, what the Border asks of its input.
    pub(crate) fn realize_effect_cells(&mut self, effect: &Effect, tile: [i32; 4], request: [i32; 4], cells: builtin::filters::BorderCells) -> Option<Bitmap> {
        self.at_dip_scale(|dc| dc.realize_effect_cells_inner(effect, tile, request, cells))
    }

    fn realize_effect_cells_inner(&mut self, effect: &Effect, tile: [i32; 4], request: [i32; 4], cells: builtin::filters::BorderCells) -> Option<Bitmap> {
        let d = effect.0.borrow();
        let full_res = d.kind == Kind::GaussianBlur && builtin::filters::blur_full_res(effect.sigma(), effect.get_u32(1, 1));
        let pin = [0, 1].map(|axis| cells.cells.iter().all(|(_, s)| s[axis] == s[axis + 2]));
        let cell_3d = d.kind == Kind::Perspective3D && effect.get_u32(0, 1) == 4
            && (pin[0] || pin[1]);
        drop(d);
        if !(full_res || cell_3d) || !effect.graph_valid() || cells.size[0] <= 0 || cells.size[1] <= 0 {
            return None;
        }
        let (b, o) = (effect.bounds(), cells.origin);
        let need = [o[0], o[1], o[0] + cells.size[0], o[1] + cells.size[1]];
        if full_res && !builtin::filters::blur_folds_into_border(effect.sigma(), effect.get_u32(1, 1), [b.l, b.t, b.r, b.b], request, need) {
            return None;
        }
        let _ = effect.prepare_for_render();
        effect.set_render_precision(self.buffer_precision, self.target_precision());
        plan::clear(effect);
        self.bake_lists(effect, Rect { l: tile[0], t: tile[1], r: tile[2], b: tile[3] });
        let n = Rect { l: cells.origin[0], t: cells.origin[1], r: cells.origin[0] + cells.size[0], b: cells.origin[1] + cells.size[1] };
        if full_res { BORDER_CELLS.with(|c| c.replace(Some(cells.clone()))); }
        let old_pin = if cell_3d { builtin::transform::ANISO_PIN.with(|c| c.replace(pin)) } else { [false; 2] };
        if cell_3d {
            builtin::transform::PROJECTIVE_REQUEST.with(|c| c.set(Some(request)));
            builtin::transform::PROJECTIVE_ROOT.with(|c| c.set(Some(Rc::as_ptr(&effect.0) as usize)));
            builtin::transform::PROJECTIVE_CELLS.with(|c| c.replace(Some(cells)));
        }
        let bmp = effect.realize_rect_clipped(n, [0.0; 2], Some(Rect { l: request[0], t: request[1], r: request[2], b: request[3] }));
        if cell_3d {
            builtin::transform::PROJECTIVE_CELLS.with(|c| c.replace(None));
            builtin::transform::PROJECTIVE_REQUEST.with(|c| c.set(None));
            builtin::transform::PROJECTIVE_ROOT.with(|c| c.set(None));
            builtin::transform::ANISO_PIN.with(|c| c.set(old_pin));
        }
        // Unconsumed (a high-precision graph realizes elsewhere): not cells-shaped.
        if (full_res && BORDER_CELLS.with(|c| c.take()).is_some()) || crate::float::is_highp(bmp.format) {
            return None;
        }
        Some(bmp)
    }

    /// `CreateEffect(clsid)`: build a built-in effect (consulting the built-in registry first), else a
    /// custom effect from the XML registry (running its `Initialize` to build the transform graph),
    /// else `NOTFOUND` (native returns raw `0x80070490`, not the documented
    /// `D2DERR_EFFECT_IS_NOT_REGISTERED`). The context DPI/unit are captured on the effect.
    pub fn create_effect(&self, clsid: GUID) -> Result<Effect, HRESULT> {
        let dpi = self.get_dpi();
        if let Some(kind) = kind_of(&clsid) {
            return Ok(Effect::new_in(kind, dpi));
        }
        custom::create_registered(clsid, dpi, self.factory_id())
    }

    /// `DrawImage(effect, offset, interpolation, composite)`: realise the effect output and draw it
    /// through the current device transform. All `custom-fx` scenes draw SOURCE_OVER; realised output
    /// is drawn by the shared bitmap path, so the draw transform scales/places it (R2/R3/R7/R9).
    /// Infinite output (Flood/Border/Tile at the root) is clipped to the target, as native does.
    /// `DrawImage` of an effect. A malformed effect graph — a reachable effect node with fewer inputs
    /// than its realize indexes (G5: a Paint.NET GPU plugin that leaves an input unset, directly or
    /// through a command-list input that was never realised) — would index an input out of bounds.
    /// Validate the whole graph FIRST and latch E_INVALIDARG without drawing, as native rejects a
    /// missing effect input before it draws. This is deliberately panic-free (no `catch_unwind`): the
    /// core is also built for `wasm32-unknown-unknown` (`panic=abort`), our main browser target, where
    /// an out-of-bounds index would kill the page and diverge from native. (The FFI keeps a
    /// `catch_unwind` net only for unwinding targets, as a last resort. Exact HRESULT per malformed
    /// shape is VM-gated; E_INVALIDARG is native's missing-input error.)
    /// DrawImage of an effect composites by its own `D2D1_COMPOSITE_MODE`, NOT the caller's
    /// `SetPrimitiveBlend`. Reset the primitive blend to the composite's mapped value for the realize so a
    /// nested sampled draw (the HQ-cubic output) does not inherit the outer blend (r27 32253: a PLUS-era
    /// ADD leaked into an effect drawn SOURCE_OVER). A recorded effect keeps the live state, replayed under it.
    pub fn draw_image_effect(&mut self, effect: &Effect, offset: [f32; 2], interpolation: u32, composite: u32) {
        let a = self.image_api();
        // A world 2x2 within FLT_EPSILON of the identity draws as the identity (VM: r47 47290's MULTI_SAMPLE_LINEAR
        // DrawImage of an RgbToHue at 120 dpi under 0.99999994 and 0.9999999, the latter a command list's playback world,
        // both exactly the identity draw natively; 83 px off on the scaled path).
        // ponytail: the tolerance is the probes', Direct2D's own test unread.
        let tr = self.get_transform();
        let near = |v: f32, w: f32| (v - w).abs() <= f32::EPSILON;
        let snap = tr[..4] != [1.0, 0.0, 0.0, 1.0] && near(tr[0], 1.0) && near(tr[1], 0.0) && near(tr[2], 0.0) && near(tr[3], 1.0);
        if snap { self.set_transform([1.0, 0.0, 0.0, 1.0, tr[4], tr[5]]); }
        // The outermost draw's DPI: its device-pixel redraw draws again at 96 dpi.
        let dpi = RENDER_DPI.with(|c| c.get()).unwrap_or(self.get_dpi());
        at_render_dpi(dpi, || self.draw_image_effect_call(effect, offset, interpolation, composite));
        if snap { self.set_transform(tr); }
        self.image_queue(a);
    }

    fn draw_image_effect_call(&mut self, effect: &Effect, offset: [f32; 2], interpolation: u32, composite: u32) {
        PASS_WRITES.with(|c| c.borrow_mut().clear());
        if self.recording.is_some() {
            return self.draw_image_effect_inner(effect, offset, interpolation, composite);
        }
        // Every composite mode defers into the open atlas set: on the whole-pixel fast path (a translation world
        // transform, a whole device offset, not MULTI_SAMPLE_LINEAR) as the image itself; off it, SOURCE_OVER, PLUS and
        // BOUNDED_SOURCE_COPY as an image brush fill and the others as a command list recording the draw. Batching that
        // list's graph asks the context for the list's bounds, and an effect inside it is bounded by that same context,
        // which drops the graph it was batching: the target renders its queue, closing the set, and draws the list at
        // once, its own set closing after it. A bitmap inside is bounded without the context, so its list batches (VM DDI
        // of r30 42260: the fills after a MASK_INVERT and a DESTINATION_OVER effect DrawImage at fractional offsets pack
        // from the atlases' origins; not so at whole offsets, of the bitmap itself, or SOURCE_OVER).
        let w = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let s = if self.get_unit_mode() == 0 { [dpx / 96.0, dpy / 96.0] } else { [1.0; 2] };
        let fast = w[..4] == [1.0, 0.0, 0.0, 1.0]
            && interpolation != 3
            && crate::context::fast_whole((offset[0] + w[4]) * s[0])
            && crate::context::fast_whole((offset[1] + w[5]) * s[1]);
        let alone = !matches!(composite, 0 | 9 | 11) && !fast && !plan::batch_nested();
        if alone {
            self.target_renders_queue();
        }
        let plane_base = self.atlas_set().borrow().plan_base();
        let prev_plane_base = EFFECT_PLANE_BASE.with(|c| c.replace(Some((plane_base.cursor(1), plane_base.cursor(2)))));
        plan::batch_enter(plane_base);
        self.draw_image_effect_batched(effect, offset, interpolation, composite);
        EFFECT_PLANE_BASE.with(|c| c.set(prev_plane_base));
        self.hq_frame = None;
        if let Some(set) = plan::batch_exit() {
            // A graph that renders no pass of its own (a Border straight over a bitmap, an identity over one) leaves the frame
            // atlas and the two below it as the draw's brushes left them (r30 42705, 42824 held).
            self.atlas_set().borrow_mut().leave(set, effect.border_of_bitmap().is_none() && effect.passthrough_size().is_none());
        }
        // A filter's passes render into the frame's atlas set, joining it at the buffer precision (VM DDI of r30 42807: a σ 2
        // Shadow drawn ANISOTROPIC at precision 0, its passes in BGRA8 atlases, which a later MSL crop's cells join at
        // precision 2, packed beside them).
        if effect.has_filter() {
            self.join_set(self.buffer_precision);
        }
        if alone {
            self.target_renders_queue();
        }
    }

    fn draw_image_effect_batched(&mut self, effect: &Effect, offset: [f32; 2], interpolation: u32, composite: u32) {
        if let Some((input, o)) = self.whole_pixel_offset(effect, offset) {
            match input {
                Input::Bitmap(b) => return self.draw_image_bitmap(&b, o, None, interpolation, composite),
                Input::Effect(e) => return self.draw_image_effect(&e, o, interpolation, composite),
                Input::List(_) => {}
            }
        }
        let prev = self.get_primitive_blend();
        self.set_primitive_blend(crate::context::composite_blend(composite));
        self.draw_image_effect_inner(effect, offset, interpolation, composite);
        self.set_primitive_blend(prev);
    }

    /// HIGH_QUALITY_CUBIC under SOURCE_OVER, PLUS or BOUNDED_SOURCE_COPY sizes its intermediate as for a bitmap
    /// ([`DeviceContext::hq_cubic_overflow`]): off the fast path, a placement that leaves a corner non-finite fails with
    /// E_INVALIDARG (sc152: an effect under an infinite world element or at an infinite offset fails in those three modes,
    /// DESTINATION_OVER and LINEAR draw; r27 32979), with an image rectangle or not, whatever of the effect it keeps, drawn
    /// directly or in a list inlined by SOURCE_OVER (VM probes; r47 47829: under a zero recorded world). An infinite effect
    /// fails where its placement is not finite (VM probes: at an infinite offset, under a NaN world; none at a finite one
    /// under a 1e30 world). A list drawn as one image culls a draw under a singular world or an infinite translation, the
    /// list's placement included, and fails the others under its own tags: a NaN translation, as the list's placement
    /// composes an infinite matrix entry through a zero offset term, still fails (VM probes, worlds recorded and placing the
    /// list alike; r47 47514: the page placed under a NaN and -inf matrix, an infinite effect inside it at an infinite
    /// offset).
    pub(crate) fn hq_effect_unplaceable(&self, effect: &Effect, offset: [f32; 2], interpolation: u32, composite: u32) -> bool {
        if interpolation != 5 || !matches!(composite, 0 | 9 | 11) || self.blending {
            return false;
        }
        let m = self.device_transform();
        if !self.plays_direct() && (m[0] * m[3] - m[1] * m[2] == 0.0 || m[4].is_infinite() || m[5].is_infinite()) {
            return false;
        }
        let w = self.get_transform();
        if w[..4] == [1.0, 0.0, 0.0, 1.0] && crate::context::fast_whole(offset[0] + w[4]) && crate::context::fast_whole(offset[1] + w[5]) {
            return false;
        }
        let b = effect.bounds();
        if b.l == i32::MIN || b.t == i32::MIN || b.r == i32::MAX || b.b == i32::MAX {
            let p = crate::context::apply(&m, offset[0], offset[1]);
            return !(m.iter().all(|v| v.is_finite()) && p.iter().all(|v| v.is_finite()));
        }
        let r = [offset[0] + b.l as f32, offset[1] + b.t as f32, offset[0] + b.r as f32, offset[1] + b.b as f32];
        b.width() > 0 && b.height() > 0 && self.hq_cubic_overflow(r, [b.width() as f32, b.height() as f32])
    }

    fn draw_image_effect_inner(&mut self, effect: &Effect, offset: [f32; 2], interpolation: u32, composite: u32) {
        if !self.draw_image_args_ok(interpolation, composite) {
            return;
        }
        // Within 1/32 of a whole device pixel at unit scale the draw is Direct2D's fast image draw, at the whole pixel: the
        // fraction is dropped (VM: r46 46247's DirectionalBlur drawn LINEAR at (3.98, -2.00) equals it drawn at (4, -2)).
        let tr = self.get_transform();
        let dev = [offset[0] + tr[4], offset[1] + tr[5]];
        if composite == 0 && interpolation != 3 && tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0) && self.recording.is_none()
            && IMAGE_CROP.with(|c| c.get()).is_none() && dev.iter().all(|v| v.abs() < 1e7 && crate::context::fast_whole(*v))
            && dev.iter().any(|v| v.round() != *v)
        {
            return self.draw_image_effect_inner(effect, [offset[0] - (dev[0] - dev[0].round()), offset[1] - (dev[1] - dev[1].round())], interpolation, composite);
        }
        if !effect.graph_valid() {
            self.process_new_error(E_INVALIDARG);
            return;
        }
        // A command list keeps the effect itself and evaluates the draw where the list is drawn (its target's clip and
        // precision, the effect's state then), as Direct2D's does; nothing about the recording context bounds it.
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::Effect { state, dpi, effect: effect.clone(), offset, interpolation, composite, rect: None });
            return;
        }
        // TryDrawImageFastPath tests the effect's own placement, as for a bitmap: a NaN that passes it
        // draws nothing, or clears under the copy modes (w_bm ef2, r11 16982).
        if self.recording.is_none() && self.nan_fast_placement(offset, interpolation, false) {
            if matches!(composite, 10 | 11) {
                self.composite_empty(10);
            }
            return;
        }
        // Drive each custom effect's PrepareForRender once before realizing (native does so every
        // draw), so a constant buffer set after Initialize reaches the shader for this draw. [G2]
        // Before the request check: a ComputeSharp transform mapper's reach comes from those constants
        // (Koh's Relief passes ask an infinite rect until PrepareForRender, then 6 px).
        // A PrepareForRender that fails fails the draw with its HRESULT (VM: EndDraw returns E_INVALIDARG for a 16385-entry
        // resource texture created there).
        if let Err(hr) = effect.prepare_for_render() {
            self.process_new_error(hr);
            return;
        }
        // A custom shader asking an infinite rect of an input Direct2D must realize unbounded fails the draw.
        if effect.infinite_request_too_large() {
            self.process_new_error(crate::state::INTERMEDIATE_TOO_LARGE);
            return;
        }
        if self.hq_effect_unplaceable(effect, offset, interpolation, composite) {
            self.process_play_error(E_INVALIDARG);
            return;
        }
        // A non-finite device placement that the whole-aligned NaN fast path above did not catch — a
        // ±inf or non-whole-NaN offset, or a non-finite world transform — is UNPLACEABLE: native realizes
        // the effect into an empty intermediate and composites THAT (`composite_empty`), so the keep-modes
        // (SOURCE_OVER/DEST_OVER/SOURCE_ATOP/…) keep the backdrop and the IN/OUT/COPY set clear it. We were
        // instead placing the effect at a finite-garbage offset and compositing a real (e.g. Flood) output
        // (fuzz r15 20770 offset.y=inf SOURCE_ATOP, 20898/20325 offset.x=-inf DEST_OVER — all keep the clear).
        if self.recording.is_none() {
            let w = self.get_transform();
            let (dpx, dpy) = self.get_dpi();
            let s = if self.get_unit_mode() == 0 { [dpx / 96.0, dpy / 96.0] } else { [1.0; 2] };
            let p = [(offset[0] + w[4]) * s[0], (offset[1] + w[5]) * s[1]];
            // A huge offset whose visible region collapses in image space is unplaceable too (sc71 clip16-of-64).
            let collapses = w[..4] == [1.0, 0.0, 0.0, 1.0] && self.offset_collapses(p);
            if !p[0].is_finite() || !p[1].is_finite() || w[..4].iter().any(|v| !v.is_finite()) || collapses {
                self.composite_empty(composite);
                return;
            }
        }
        // D2D effects run in device-pixel space: a bitmap input's pixels are the effect's (no DPI
        // compensation), DIP-valued properties scale by dpi/96, and the output lands 1:1 on device pixels
        // (r4 5077: a 13×8 bitmap's ColorMatrix covers 14×9 device px at 120 dpi; the 192-dpi blur
        // pre-downscales the bitmap by 2/3 for σ = 6 px). Drawing at 96 dpi with the offset and the world
        // translation scaled reproduces that placement.
        let (dpx, dpy) = self.get_dpi();
        // At unequal axis DPIs the output stays 1:1 on device pixels and only the offset and translation scale, per axis
        // (sc167: a ColorMatrix at 48x192, 96x192 and 192x96 dpi). A graph with a DIP-valued property is left to the DIP
        // path there: one DIP_SCALE cannot serve two axes, and native's per-axis rule for it is unprobed.
        if self.get_unit_mode() == 0 && (dpx != 96.0 || dpy != 96.0) && (dpx == dpy || !effect.dip_valued()) && self.recording.is_none() && effect.pixel_space_ok() {
            let (k, ky) = (dpx / 96.0, dpy / 96.0);
            let tr = self.get_transform();
            // The switch is the draw's own, not a SetDpi: the deferred image context's key, and the atlas set it packs, stay
            // as they are (VM DDI of r30 42832: a HIGH_QUALITY_CUBIC fill's passes at 72 dpi packed beside the slots of
            // two DrawImages before it).
            let was = self.replace_dpi((96.0, 96.0));
            self.set_transform([tr[0], tr[1], tr[2], tr[3], k * tr[4], ky * tr[5]]);
            // Bounds read DIP_SCALE (a blur's σ, the lighting stage), so the memoized ones go stale across the switch.
            let prev = DIP_SCALE.with(|s| s.replace(k));
            // The image rectangle is in DIPs too: in device pixels it scales with the offset (a 20-DIP rect of a Tile at
            // 120 dpi covers 25 px natively).
            let crop = IMAGE_CROP.with(|c| c.replace(c.get().map(|r| [r[0] * k, r[1] * ky, r[2] * k, r[3] * ky])));
            bump_bounds_epoch();
            let dip = DIP_OFFSET.with(|c| c.replace(Some((offset, [k, ky]))));
            self.draw_image_effect(effect, [offset[0] * k, offset[1] * ky], interpolation, composite);
            DIP_OFFSET.with(|c| c.set(dip));
            IMAGE_CROP.with(|c| c.set(crop));
            DIP_SCALE.with(|s| s.set(prev));
            bump_bounds_epoch();
            self.set_transform(tr);
            self.replace_dpi(was);
            return;
        }
        // Under a scale or rotation an infinite effect goes through the transform stage's intermediate.
        if !PLAN_HELD.with(|h| h.get()) && self.get_transform()[..4] != [1.0, 0.0, 0.0, 1.0] && effect.bounds_exact() {
            let b = effect.bounds();
            if self.transformed_image_done([b.l, b.t, b.r, b.b], offset, interpolation, composite) {
                return;
            }
        }
        // A rotated MULTI_SAMPLE_LINEAR DrawImage of an unbounded output is an image-brush fill of the target: the output
        // rendered unrotated into an atlas over what the target needs of it, then the target filled with that atlas as a
        // MULTI_SAMPLE_LINEAR brush (VM DDI of r46 46585's Tile drawn so at 96 and 120 dpi: the Tile's pass into a 512 atlas
        // from (51, -39), then WARP's geometry fill with the brush's plane over it, the same linear terms at both DPIs).
        // A Border straight over a bitmap collapses into a bitmap brush instead, drawn without an intermediate (VM DDI of the
        // suite's fx-border-rot-msl-mirror: no draw but WARP's geometry fill), which the resample already matches.
        // A PLUS draw is the same fill (VM: r46 46047's PLUS draw of a HueToRgb over a Border, rotated at 192 dpi, whose blue
        // a later DESTINATION_ATOP shows 1 high through the resample; two reductions bit for bit).
        // ponytail: SOURCE_OVER and PLUS only; the other modes keep the resample.
        let tr = self.get_transform();
        if interpolation == 3 && matches!(composite, 0 | 9) && (tr[1] != 0.0 || tr[2] != 0.0) && effect.intrinsic_bounds().is_none() && effect.border_of_bitmap().is_none()
            && self.recording.is_none() && IMAGE_CROP.with(|c| c.get()).is_none() && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0)) {
            if let Some(r) = self.target_rect_in_image(offset) {
                let dpi = DIP_OFFSET.with(|c| c.get()).map_or((96.0, 96.0), |(_, k)| (k[0] * 96.0, k[1] * 96.0));
                self.draw_effect_crop_brush(effect, [offset[0] + r[0], offset[1] + r[1]], r, interpolation, composite, Some((offset, dpi)));
                return;
            }
        }
        // Push this context's bufferPrecision down the effect graph (the governing term in Direct2D's
        // precision rule) so the realize quantizes each shader input at the drawing context's precision.
        effect.set_render_precision(self.buffer_precision, self.target_precision());
        let Some(clip) = self.effect_target_clip(offset) else { return };
        self.bake_lists(effect, clip);
        // A FINITE effect output is realized at its full declared bounds; clipping it to the target
        // back-map drops the resample apron and shifts a magnifying DrawImage's fixed-point texcoord
        // plane (19ec: the σ-blur apron extends past the back-map, so a 10× LINEAR magnify of the
        // clipped bmp reads a different source extent than native's). Only an INFINITE effect is capped.
        // A 3D transform drawn itself renders its quad into the draw's frame, as an unbounded output does: realized over its
        // own rect, our resample's frame moves and its taps land a few ULP apart (suite sampler-sweep 3D and perspective
        // scenes).
        let hq_shrink = interpolation == 5 && !hq_draws_cubic(self.device_transform(), offset);
        let fb = if matches!(effect.0.borrow().kind, Kind::Transform3D | Kind::Perspective3D) && !hq_shrink { INF } else { effect.bounds() };
        let finite = fb.l != i32::MIN && fb.t != i32::MIN && fb.r != i32::MAX && fb.b != i32::MAX;
        // A finite effect is realized at its full declared bounds (keeping the resample apron a
        // magnifying DrawImage needs). But a pathologically large finite bounds — a degenerate fuzz
        // input whose coordinates saturate near ±2^30 — cannot be realized as a bitmap: native caps
        // at the device's max texture dimension, so fall back to the (bounded) target clip rather
        // than allocate `w*h*4` for a multi-gigapixel rect (which overflows `usize`).
        const MAX_DIM: u32 = 16384; // D2D feature-level 11 maximum bitmap dimension
        // An infinite output cropped to an image rectangle realizes that rectangle, not the target mapped back into image space,
        // which a tiny world scale makes huge (r27 32581: a Scale's infinite output under a 1e-6 transform, ~29500² px; native
        // renders the ~19×31 crop), grown by what the draw's filter reads past it: a NEAREST draw asks the rectangle itself
        // (VM DDI of the suite's point-diffuse-tile-120dpi-kernel-stage: the kernel-unit stage's lit pass over the cubic taps
        // of the rectangle). ponytail: the other filters keep a 3-pixel reach (an HQ draw's cubic past the rectangle:
        // drawimage-hq-colormatrix-of-border-image-rect-frac); their own reaches are unprobed.
        // The clip keeps placing the draw.
        let reach = if interpolation == 0 { 0 } else { 3 };
        let realize_clip = match IMAGE_CROP.with(|c| c.get()) {
            Some(r) => clip.intersect(Rect {
                l: (r[0].floor() as i32).saturating_sub(reach),
                t: (r[1].floor() as i32).saturating_sub(reach),
                r: (r[2].ceil() as i32).saturating_add(reach),
                b: (r[3].ceil() as i32).saturating_add(reach),
            }),
            None => clip,
        };
        let b = if finite && fb.width() <= MAX_DIM && fb.height() <= MAX_DIM { fb } else { realize_clip };
        let tr = self.get_transform();
        // An infinite output under a rotation is resampled into device space: native asks for the
        // back-mapped target padded by the filter reach (`MapOutputRectToInputRects`, 1 for linear), so
        // the corners sample real content, not the realized rect's transparent edge (fuzz r1 587, 722).
        // A cubic filter (CUBIC, HIGH_QUALITY_CUBIC) and MULTI_SAMPLE_LINEAR (taps at the pixel corners) reach a texel
        // past that rounded-out back-map at the target's edges too (sc142: a wrapped Border differed only on the
        // target's edge rows and columns; MULTI_SAMPLE_LINEAR at a whole offset as well).
        // CUBIC asks for the target's pixel centres mapped back, padded by its 1½-texel reach (VM DDI of r30 42513's CUBIC
        // DrawImage of an infinite HIGH_QUALITY_CUBIC Affine2D under a 1.63 x 0.73 world scale: the transform's output
        // framed at [-8, 15) x [-110, 25), the back-mapped centres -6.35..12.62 and -107.65..23.33 so padded and rounded out).
        // A Border straight over a bitmap renders no pass: its draw samples the bitmap itself (as below).
        // HIGH_QUALITY_CUBIC drawn as CUBIC asks the same (VM DDI of r46 46829: a 1e6x HIGH_QUALITY_CUBIC copy of an
        // infinite Vignette chain at 144 dpi, the output's intermediate over (6, -32) to (10, -28), a texel and a row past
        // the 1-texel growth below).
        // ponytail: the HQ choice is made at the image's origin, the offset; the blit's at the realized output's corner.
        let hq_cubic = interpolation == 5 && hq_draws_cubic(self.device_transform(), offset);
        let cubic_need = (!finite && (interpolation == 2 || hq_cubic) && IMAGE_CROP.with(|c| c.get()).is_none() && effect.border_of_bitmap().is_none())
            .then(|| self.effect_target_need(offset, 1.5)).flatten();
        // MULTI_SAMPLE_LINEAR under a scale or rotation asks for the target's pixel edges mapped back, grown by one
        // ([`Self::msl_matrix_need`]), and renders into an atlas framed at that need's corner.
        // A 3D transform's output (unbounded here) takes it at any transform, rendered at whole pixels over that need and
        // resampled from there (VM DDI of r46 46028's ANISOTROPIC perspective drawn MULTI_SAMPLE_LINEAR at (38.37, 16.24) at
        // 120 dpi: its pass at an atlas's origin over [-49, 49) x [-21, 13), the effect's whole pixels). Through an image
        // rectangle too, its ANISOTROPIC pass's quads then pairing up on those pixels (VM DDI and JIT traces of a reduction of
        // 46028's op 8, the crop's draw: the pass over the need [13, 22, 64, 36] at the atlas origin, each quad's lanes at whole
        // effect pixels; 115 px to 2).
        let msl_3d = interpolation == 3 && matches!(effect.0.borrow().kind, Kind::Transform3D | Kind::Perspective3D) && !finite;
        let msl_need = (!finite && interpolation == 3 && (tr[..4] != [1.0, 0.0, 0.0, 1.0] || msl_3d) && (IMAGE_CROP.with(|c| c.get()).is_none() || msl_3d)
            && effect.border_of_bitmap().is_none())
            .then(|| self.msl_matrix_need(offset)).flatten();
        // A HIGH_QUALITY_CUBIC draw of an unbounded output that prefilters under a rotation asks what an HQ Affine2D of it does
        // ([`crate::context::hq_kept_need`]): the target's pixels mapped back through the rest of the matrix, then through each
        // prescale (VM DDI of r47 47415's op 12 drawn so: the cells over [-15, 99) x [-73, 41), the x pass over [-7, 56), the y
        // pass over [-41, 22), then the cubic quad).
        let hq_need = (interpolation == 5 && !finite && !hq_cubic && (tr[1] != 0.0 || tr[2] != 0.0) && IMAGE_CROP.with(|c| c.get()).is_none())
            .then(|| self.hq_effect_kept(offset)).flatten().map(|(_, n)| Rect { l: n[0], t: n[1], r: n[2], b: n[3] });
        // Either need frames the atlas the graph renders into ([`Self::msl_matrix_need`]).
        let target_need = cubic_need.or(msl_need).or(hq_need);
        let b = if let Some(n) = target_need {
            n
        } else if !finite && (tr[1] != 0.0 || tr[2] != 0.0 || matches!(interpolation, 2 | 3 | 5)) {
            Rect { l: b.l.saturating_sub(1), t: b.t.saturating_sub(1), r: b.r.saturating_add(1), b: b.b.saturating_add(1) }
        } else {
            b
        };
        if b.width() == 0 || b.height() == 0 || tr[0] * tr[3] - tr[1] * tr[2] == 0.0 {
            // Nothing to realize (an infinite effect under a non-finite transform back-maps to an empty
            // rect; a singular transform maps the image to no area), but native still composites the
            // empty source: the unbounded modes (SOURCE_IN, SOURCE_COPY, …) clear inside the clip (fuzz
            // 5364). SOURCE_OVER of nothing is a no-op, and so is BOUNDED_SOURCE_COPY, bounded by the
            // empty image (fxdraw-01..03).
            if composite != 0 && composite != 11 {
                let empty = Bitmap { width: 0, height: 0, premul_bgra: Vec::new(), format: DXGI_FORMAT_B8G8R8A8_UNORM, alpha: D2D1_ALPHA_MODE_PREMULTIPLIED, dpi: (96.0, 96.0) };
                self.place_effect_bitmap(empty, [0.0; 2], [0.0; 2], interpolation, composite, finite, false);
            }
            return;
        }
        // Where Direct2D's allocator puts each blur's intermediates for this draw of the rect `b`, given where its
        // output lands (a whole device pixel under a translation-only transform; otherwise a blur drawing straight
        // into the target gets no plan). A draw that shows nothing (above) renders no graph to plan.
        let at = [offset[0] + tr[4], offset[1] + tr[5]];
        let whole = tr[..4] == [1.0, 0.0, 0.0, 1.0] && at.iter().all(|v| v.fract() == 0.0 && v.abs() < 1e7);
        // The image brush a fractional position draws through: its request, and where its intermediate sits in its atlas.
        let mut brush_slot: Option<(Rect, [i32; 2])> = None;
        if !PLAN_HELD.with(|h| h.get()) {
            // Direct2D asks the graph for what the draw shows: its rect within the target and the pushed clips.
            let shown = if whole {
                let c = self.draw_clip_px().map_or(clip, |c| Rect {
                    l: (c[0] as f32 - at[0]).floor() as i32,
                    t: (c[1] as f32 - at[1]).floor() as i32,
                    r: (c[2] as f32 - at[0]).ceil() as i32,
                    b: (c[3] as f32 - at[1]).ceil() as i32,
                });
                b.intersect(clip).intersect(c)
            } else {
                b
            };
            // The deferred image context checks its arena first: past its limit the target renders its queue, which
            // frees the batch's memory and closes the atlas set. Then the DrawImage takes its operation, its render
            // graph and the atlas set's growth.
            let entry = self.effect_arena.measure();
            if entry > arena::FLUSH_BYTES {
                self.effect_arena.flush();
                self.batch.target_flushed();
                plan::batch_close();
                self.prior_msl_effect_visible = false;
            }
            let fractional = !whole && tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0) && (interpolation <= 2 || interpolation == 5);
            let hq_place = (fractional && interpolation == 5).then(|| self.hq_fractional_request(b, self.effect_realize_origin(offset)));
            let brush = fractional.then(|| hq_place.map_or_else(|| self.fractional_request(b, self.effect_realize_origin(offset), interpolation), |h| h.1));
            // Above 8bpc an ANISOTROPIC draw at a fractional unit-scale position onto an 8-bit target renders the graph's output
            // over the LINEAR request into the atlas below the frame's, then resamples it into the frame atlas over the device
            // rect it covers (VM DDI of r30 42066's σ 0.5 Shadow drawn so at (46.92, -3.89) at precision 4: its Y pass at (0, 0)
            // of one atlas, the resample at (0, 0) of the frame atlas, 33 wide, an HQ brush's source and placement after them).
            let aniso_float = !whole && interpolation == 4 && finite && tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0)
                && !matches!(composite, 10 | 11) && prec_rank(effect.out_precision()) >= 2 && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format));
            let aniso_req = aniso_float.then(|| self.fractional_request(b, self.effect_realize_origin(offset), 1));
            // A skewed CUBIC draw is d2d1's matrix transform over the output: its need renders into an intermediate of its own,
            // which the draw samples through its row (VM DDI of r30 42717: the Shadow's Y pass at (31, 4) of an 87-wide
            // intermediate, a batched second draw's at (118, 4)).
            // That need is the target mapped back, cut to the output's bounds grown by one, and a graph the planner does not
            // model takes the frame atlas's next slot for it (VM DDI of r46 46655's CUBIC DrawImage of a PointDiffuse under a
            // skew at 144 dpi: the output's [-4, 7, -2, 23] copied to (1, 0) of the atlas, the extension op's row framed at
            // (-5, 7) bit for bit; through the transform directly one edge pixel's α was 130 for 129).
            // ponytail: a Composite root draws its inputs straight through the transform (VM DDI of r27 32542: its inputs copied
            // into the atlas, sampled there), so it keeps sampling its realized output.
            // An unbounded output renders over the target's need, its cells into the frame atlas, and the draw samples them through
            // the row the same way (VM DDI of r46 46927's CUBIC DrawImage of a Tile under a rotation: the Tile's six quads over
            // the 20x29 need at (0, 0) of the frame atlas, then the brush fill with the row; 253 px ±1 to 8 drawn alone).
            // A HIGH_QUALITY_CUBIC draw of an unbounded output that no axis shrinks renders its cells so too, then draws one 9-tap cubic
            // quad over the target through the adjugate of the image's matrix (VM DDI of r46 46927's op 21: the Tile's six quads
            // over the 20x28 need at (0, 0), then that quad into an intermediate at (0, 0), its texcoords the cells' frame).
            let skew_req = ((interpolation == 2 || (hq_cubic && !finite)) && (tr[1] != 0.0 || tr[2] != 0.0) && brush.is_none() && aniso_req.is_none()
                && effect.0.borrow().kind != Kind::Composite)
                .then(|| if !finite { Some([b.l, b.t, b.r, b.b]) } else if composite != 0 { self.brush_fill_need(offset) } else {
                    self.cubic_matrix_need(b, offset, self.target_bitmap().map_or([0, 0], |t| [t.desc.width, t.desc.height]))
                        .map(|n| [n[0].max(b.l - 1), n[1].max(b.t - 1), n[2].min(b.r + 1), n[3].min(b.b + 1)])
                }).flatten()
                .map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] });
            // Under any other mode the draw is a brush fill of the target, its need the target mapped back. d2d1 keeps an
            // intermediate out of the frame atlas when it passes 512 on a side or holds over 128 empty texels past its content
            // across an axis; it then has a texture of its own, the content a texel in where the need runs past it (VM DDI of
            // r46 46063's BOUNDED_SOURCE_COPY of an Invert under a skew: the need's corner at the atlas origin up to a 128-texel
            // margin, the content at (1, 1) of its own texture past it).
            let own_texture = skew_req.filter(|_| finite && composite != 0).map(|n| {
                let v = [n.l.max(b.l), n.t.max(b.t), n.r.min(b.r), n.b.min(b.b)];
                let margin = [(v[0] - n.l) + (n.r - v[2]), (v[1] - n.t) + (n.b - v[3])];
                (n.width() > 512 || n.height() > 512 || margin[0] > 128 || margin[1] > 128).then(|| {
                    let ring = |inner: i32, outer: i32| (inner != outer) as i32;
                    Rect { l: v[0] - ring(v[0], n.l), t: v[1] - ring(v[1], n.t), r: v[2] + ring(v[2], n.r), b: v[3] + ring(v[3], n.b) }
                })
            }).flatten();
            let skew_req = own_texture.or(skew_req);
            let request = brush.or(aniso_req).or(skew_req);
            // An image brush asks the graph for its request.
            let asked = request.unwrap_or(shown);
            // A HIGH_QUALITY_CUBIC skew draw's cells are its quad's input, a depth below the quad (below).
            let hq_skew = hq_cubic && skew_req.is_some() && !finite;
            let prev = plan::BRUSH_DEPTH.with(|d| d.replace(if hq_place.is_some() || aniso_req.is_some() || hq_skew { 2 } else { 1 }));
            // A graph output drawn whole onto the target itself (no layer or clip sub-target) is drawn in its clip space.
            let rt = (whole && self.layer_px().is_none()).then(|| self.target_bitmap().map(|t| [t.desc.width as f32, t.desc.height as f32])).flatten();
            plan::OUT_RT.with(|c| c.set(rt));
            let slot = plan::apply(effect, [asked.l, asked.t, asked.r, asked.b], whole.then(|| at.map(|v| v as i32)), composite, request.map(|r| [r.l, r.t, r.r, r.b]));
            plan::OUT_RT.with(|c| c.set(None));
            plan::BRUSH_DEPTH.with(|d| d.set(prev));
            brush_slot = brush.map(|r| (r, slot.unwrap_or_default()));
            // A graph whose output the planner does not render into its own intermediate (a Composite drawing its inputs
            // straight through) keeps sampling its realized output.
            // An unbounded output the planner leaves unrendered (a Tile's cells) takes the frame atlas's next slot for them.
            // A HIGH_QUALITY_CUBIC one's cells are its quad's input, a depth below it: the quad takes the depth-1 atlas's next slot
            // and its cells the depth-2 atlas's (VM DDI of r46 46927 through op 21: op 20's CUBIC cells at (0, 0) of one atlas,
            // op 21's cells at (14, 0) of the other after the Tile's input, its quad at (20, 0) after op 20's cells).
            let planned = slot.is_some();
            let slot = slot.or_else(|| if own_texture.is_some() { Some([0, 0]) } else { skew_req.and_then(|r| plan::book_at(if hq_skew { 2 } else { 1 }, r.width() as i32, r.height() as i32)) });
            // A Tile's cells read its input from an intermediate a depth below them over the tile rect, which the planner does
            // not book either (VM DDI of r46 46927 through op 21: op 20's Tile input, 14x12, at (0, 0) of the depth-2 atlas, so
            // op 21's cells land after it at (14, 0)).
            if !planned && slot.is_some() && skew_req.is_some() && !finite && effect.0.borrow().kind == Kind::Tile {
                let r = effect.crop_rect();
                plan::book(if hq_skew { 3 } else { 2 }, r.width() as i32, r.height() as i32);
            }
            let quad_at = hq_skew.then(|| self.target_bitmap().and_then(|t| plan::book_at(1, t.desc.width as i32, t.desc.height as i32))).flatten();
            self.skew_cubic = skew_req.zip(slot).map(|(r, at)| ([r.l, r.t, r.r, r.b], at, quad_at));
            if aniso_req.is_some() {
                let target = self.target_bitmap().map_or([0, 0], |t| [t.desc.width, t.desc.height]);
                // The resample covers the output within the image rectangle.
                let c = IMAGE_CROP.with(|c| c.get()).map_or(b, |c| b.intersect(Rect { l: c[0].floor() as i32, t: c[1].floor() as i32, r: c[2].ceil() as i32, b: c[3].ceil() as i32 }));
                let (rect, _) = alphablt_request(&[1.0, 0.0, 0.0, 1.0, tr[4], tr[5]], [c.l as f32 + offset[0], c.t as f32 + offset[1]], [c.width(), c.height()], 0, target);
                plan::book(1, (rect[2] - rect[0]) as i32, (rect[3] - rect[1]) as i32);
            }
            if let Some((d, n)) = hq_place {
                plan::book(1, d[2] - d[0], d[3] - d[1]);
                // A graph that renders no pass of its own (a Border straight over a bitmap, an identity over one) books no
                // request: its cubic samples the bitmap (VM DDI of a probe of r30 42832: a WRAP Border of a bitmap drawn
                // HIGH_QUALITY_CUBIC at a fractional offset, only its 12x17 placement in the frame atlas, a later fill's
                // first pass at the origin of the atlas below).
                if effect.border_of_bitmap().is_none() && effect.passthrough_size().is_none() {
                    let _ = crate::brush::hq_pass_slot(1, n.r - n.l, n.b - n.t);
                }
                // The requested source is clipped to the output's one-pixel apron before its atlas plane is fitted.
                let source = [n.l.max(b.l.saturating_sub(1)), n.t.max(b.t.saturating_sub(1))];
                self.hq_frame = crate::brush::hq_pass_slot(0, d[2] - d[0], d[3] - d[1]).map(|at| (d, at, source));
            }
            self.effect_arena.alloc(arena::DRAW_OPERATION);
            self.image_queued = true;
            let graph = (whole || fractional).then(|| arena::graph(effect, shown, composite, brush)).flatten();
            let atlas = graph.as_ref().and_then(|g| g.atlases.as_ref()).map(plan::add_atlases).unwrap_or_default();
            for &a in graph.iter().flat_map(|g| &g.allocs).chain(&atlas) {
                self.effect_arena.alloc(a);
            }
            if arena::trace() {
                eprintln!("arena entry {entry} graph {:?} atlas {atlas:?}", graph.as_ref().map(|g| &g.allocs));
            }
            // A Composite whose mode combines with this draw's draws each input straight onto the target in
            // Direct2D's order and blends, so they round as Direct2D's do; the graph stays planned as one draw. Through
            // an image brush (a float target's LINEAR draw at a fractional position) the inputs are drawn into the brush's
            // intermediate instead, and that is blitted once ([`Self::blit_float_fractional`]).
            let float_brush = brush.is_some() && composite == 0 && interpolation == 1 && !(crate::context::fast_whole(at[0]) && crate::context::fast_whole(at[1]))
                && self.target_bitmap().is_some_and(|t| crate::float::is_highp(t.desc.format));
            // Under a world that scales, rotates or skews, d2d1 roots the graph in the transform that resamples it onto the
            // target, so the Composite renders into its own intermediate and is not drawn input by input (VM: a skewed
            // MASK_INVERT Composite under SOURCE_COPY, r27 32542).
            // HIGH_QUALITY_CUBIC roots it in its cubic transform the same way: the Composite renders first, at 1:1 into an
            // 8-bit intermediate (WARP JIT: a Flood stored as bytes, a bitmap blitted DEST_OVER under it in integer), which
            // the cubic pass then resamples (r27 32893 op 9).
            let untransformed = self.get_transform()[..4] == [1.0, 0.0, 0.0, 1.0] && interpolation != 5;
            if self.recording.is_none() && !float_brush && untransformed {
                if let Some(draws) = plan::distributed(effect, composite) {
                    if composite == 10 && self.distributed_float_copy(&draws, offset, interpolation) {
                        return;
                    }
                    PLAN_HELD.with(|h| h.set(true));
                    for (input, blend) in draws {
                        match input {
                            Input::Effect(e) => self.draw_image_effect(&e, offset, interpolation, blend),
                            // An effect reads a bitmap input texel for pixel whatever its DPI (VM: a 144-dpi 11×14 bitmap in
                            // a Composite drawn at 96 dpi covers 11×14 pixels, r27 32542), so it draws at the context's DPI.
                            Input::Bitmap(bm) => {
                                let at_context = Bitmap { dpi: self.get_dpi(), ..(*bm).clone() };
                                self.draw_image_bitmap(&at_context, offset, None, interpolation, blend)
                            }
                            // A command list drawn straight onto the target is the list's own draws.
                            Input::List(l) => self.draw_image(&l.list, offset, blend),
                        }
                    }
                    PLAN_HELD.with(|h| h.set(false));
                    return;
                }
            }
            // A graph whose intermediates outgrow what a tile of the draw may allocate under the rendering tile is drawn
            // in tiles, each the whole graph for its part of what the draw shows ([`plan::tiles`]).
            // ponytail: SOURCE_OVER at 96 dpi outside a recording only; other draws stay one draw.
            if whole && composite == 0 && self.recording.is_none() && self.get_dpi() == (96.0, 96.0) {
                let at = at.map(|v| v as i32);
                let tiles = plan::tiles(effect, [shown.l, shown.t, shown.r, shown.b], Some(at), composite, self.tile);
                if tiles.len() > 1 {
                    PLAN_HELD.with(|h| h.set(true));
                    for t in tiles {
                        plan::apply(effect, t, Some(at), composite, None);
                        let [l, t, r, b] = t.map(|v| v as f32);
                        self.push_axis_aligned_clip([l + offset[0], t + offset[1], r + offset[0], b + offset[1]], 1);
                        self.draw_image_effect(effect, offset, interpolation, composite);
                        self.pop_axis_aligned_clip();
                    }
                    PLAN_HELD.with(|h| h.set(false));
                    return;
                }
            }
        }
        // Above 8bpc (16bpc UNORM too) the effect renders into a wider atlas, and a LINEAR SOURCE_OVER or PLUS draw at a
        // fractional position onto an 8-bit target is WARP's float alpha blit of it, as onto a float target, stored as a byte
        // and blended in integer (VM DDI of r30 42680's σ0.5 blur at 16bpc drawn at (43.98, 12.1): LINEAR and ANISOTROPIC,
        // 259 and 307 px to 0):
        // rounding the output to bytes first and blitting those lerps other values (VM g56/g53: a ×0.75 HIGH_QUALITY_CUBIC
        // Scale of a bitmap at precision 4 and 5 drawn at (41.3, 35), 139 and 106 px to 0; exact at precision 1). An ANISOTROPIC
        // draw at unit scale is the same blit (VM g62 / r27 32925: a Sharpen at precision 5 drawn PLUS at (14.55, 43.51), 14 px to 0).
        if !matches!(composite, 10 | 11) && matches!(interpolation, 1 | 4) && self.recording.is_none() && prec_rank(effect.out_precision()) >= 2
            && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format)) && b.width() > 0 && b.height() > 0
        {
            let w = self.get_transform();
            let unit = w[..4] == [1.0, 0.0, 0.0, 1.0] && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0));
            if unit && (!crate::context::fast_whole(offset[0] + w[4]) || !crate::context::fast_whole(offset[1] + w[5])) {
                let q = if finite { b } else { Rect { l: b.l.saturating_sub(1), t: b.t.saturating_sub(1), r: b.r.saturating_add(1), b: b.b.saturating_add(1) } };
                return self.blit_float_fractional(effect, q, offset, None, composite, interpolation == 4);
            }
        }
        // A float (HDR) target composites the effect's f32 output directly — the 8-bit realise would
        // clamp the extended range the colour effects produce (SOURCE_OVER only; the colour scenes draw
        // 1:1 at the offset). While recording, the f32 blit is kept as a BlitFloat and replayed. [G6]
        if (composite == 0 || self.recording.is_none()) && self.target_bitmap().is_some_and(|t| crate::float::is_highp(t.desc.format)) {
            let (dpx, dpy) = self.get_dpi();
            let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
            let w = self.get_transform();
            let (ox, oy) = (sx * (w[0] * offset[0] + w[2] * offset[1] + w[4]), sy * (w[1] * offset[0] + w[3] * offset[1] + w[5]));
            // A LINEAR SOURCE_OVER draw at a fractional position is an image-brush fill: the effect renders its f32
            // output into an atlas over the alpha blit's request, and WARP's float alpha blit samples it there,
            // each column's two texels lerped first, then across (VM probes of an exactly scaled float bitmap at
            // six fractional offsets: every interior pixel), and blends it over the target in float.
            let fractional = !crate::context::fast_whole(ox) || !crate::context::fast_whole(oy);
            if fractional && composite == 0 && interpolation == 1 && self.recording.is_none() && (sx, sy) == (1.0, 1.0)
                && w[..4] == [1.0, 0.0, 0.0, 1.0] && ox.abs() < 1e7 && oy.abs() < 1e7
            {
                // An infinite output fills the whole target the same way (VM, r29 40006: a MIRROR Border's resampled at the
                // offset, where it was placed rounded): its quad is the target mapped back, a pixel past for the lerp.
                let q = if finite { b } else { Rect { l: b.l.saturating_sub(1), t: b.t.saturating_sub(1), r: b.r.saturating_add(1), b: b.b.saturating_add(1) } };
                return self.blit_float_fractional(effect, q, offset, brush_slot, 0, false);
            }
            // The draw asks for the part of the target it covers, as the BGRA8 path's direct viewport (VM: a box shader
            // reading an intermediate past a float target's edge reads its empty atlas texels there).
            let direct = tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0);
            // The pushed clips bound it too (VM: a clipped draw sizes the intermediate a texture-size-scaled tap reads from
            // the clip, a full one from the target).
            let pushed = self.draw_clip_px().map(|c| Rect {
                l: (c[0] as f32 - ox).floor() as i32,
                t: (c[1] as f32 - oy).floor() as i32,
                r: (c[2] as f32 - ox).ceil() as i32,
                b: (c[3] as f32 - oy).ceil() as i32,
            });
            let shown = pushed.map_or(b.intersect(clip), |c| b.intersect(clip).intersect(c));
            let asked = if direct && shown.width() > 0 && shown.height() > 0 { shown } else { b };
            // At a fractional origin the draw is an image-brush fill, as into an 8-bit target: the effect is asked for
            // the brush's request (VM DDI: a box shader under an offset shader drawn NEAREST at (24.05, -20.67) into an
            // f32 target draws its passes from row 21 and 15, not 20 and 14).
            let org = self.effect_realize_origin(offset);
            let brush_fill = direct && matches!(interpolation, 0 | 1 | 2 | 5) && org.iter().any(|v| v.fract() != 0.0);
            let asked = if brush_fill {
                let req = self.fractional_request(b, org, interpolation);
                if interpolation == 5 { req.intersect(b) } else { req }
            } else {
                asked
            };
            let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(asked)));
            // The brush samples the effect from its atlas, which at 8bpc is UNORM8: the last pass is an 8-bit pass and
            // stores bytes, as for a LINEAR one ([`Self::blit_float_fractional`]; VM: a box shader drawn NEAREST at
            // (6.95, 26.38) into an f32 target lands on 1/255 steps, r29b 41053).
            let px = if brush_fill && prec_rank(effect.out_precision()) == 1 {
                effect.realize_rect_f32_inner(b, [ox, oy]).into_iter().map(|c| c.map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) / 255.0)).collect()
            } else {
                effect.realize_rect_f32(b, [ox, oy])
            };
            DRAW_VIEWPORT.with(|v| v.set(prev));
            let (sw, sh) = (b.width() as i32, b.height() as i32);
            let origin = [b.l + ox.round() as i32, b.t + oy.round() as i32];
            if self.recording.is_some() {
                let (state, dpi) = self.rec_env();
                self.record(RecCmd::BlitFloat { state, dpi, px: Rc::new(px), w: sw, h: sh, offset, b_lt: [b.l, b.t] });
                return;
            }
            if composite != 0 {
                // Another composite: the f32 output in a transparent float intermediate, composited over
                // the reach (BOUNDED_SOURCE_COPY with no imageRectangle copies the whole reach too).
                // ponytail: DrawImage(effect) drops its imageRectangle on every target, here included.
                let r = self.reach_rect().map(|v| v as i32);
                let Some(target) = self.target.as_ref() else { return };
                let mut inter = target.clone();
                inter.data.fill(0);
                crate::float::FloatTarget::new(&mut inter).blit(&px, sw, sh, origin[0], origin[1]);
                crate::float::FloatTarget::new({ self.flush_deferred(); self.target.as_mut() }.unwrap()).composite(&inter, composite, r);
                return;
            }
            if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                crate::float::FloatTarget::new(buf).blit(&px, sw, sh, origin[0], origin[1]);
            }
            return;
        }
        // A HARD-border GaussianBlur is cropped on its own pixel grid, so at a fractional unit-scale offset Direct2D
        // realizes it there and places the output as a point-wise graph's (the atlas blit below), rather than running
        // its passes at the fractional origin (sc236/sc237: native's NEAREST at a fractional offset is its whole-offset
        // output, LINEAR the resampled one; r27 32897's DEST_IN edge).
        let hard_blur = { let d = effect.0.borrow(); d.kind == Kind::GaussianBlur } && effect.get_u32(2, 0) == 1;
        // A 2D affine transform or Straighten drawn NEAREST, LINEAR or ANISOTROPIC at a fractional unit-scale position
        // renders into an atlas on its own pixel grid and is resampled from there, as a point-wise graph is (DDI: a
        // rotating Affine2D's own pass is the first draw, into the 512 atlas; LINEAR then blits it to the target, and
        // ANISOTROPIC samples that atlas in a second draw).
        let tr = self.get_transform();
        let dev = [offset[0] + tr[4], offset[1] + tr[5]];
        // A Scale too (VM probes of r46 46005's ANISOTROPIC Scale of a Saturation drawn NEAREST at (0.73, 4.37): 105 px ±1
        // on the target's grid, exact at a whole offset).
        // So does a CUBIC 3D or perspective transform drawn NEAREST or LINEAR (VM DDI of r46 46924's CUBIC HARD perspective drawn
        // LINEAR at (-5.41, 31.08) after its 72-dpi scale: its quad into a 512 atlas from (15, 1), then a 1:1 blit at the fraction).
        let affine_atlas = (matches!(effect.0.borrow().kind, Kind::Affine2D | Kind::Straighten | Kind::Scale)
            && (matches!(interpolation, 0 | 1 | 4) || interpolation == 3 && effect.0.borrow().kind == Kind::Scale)
            || effect.request_framed() && matches!(interpolation, 0 | 1))
            && tr[..4] == [1.0, 0.0, 0.0, 1.0] && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0))
            && self.recording.is_none() && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format))
            && !(crate::context::fast_whole(dev[0]) && crate::context::fast_whole(dev[1])) && dev.iter().all(|v| v.abs() < 1e7);
        let origin = if hard_blur || affine_atlas || msl_3d { [0.0; 2] } else { self.effect_realize_origin(offset) };
        let placed = if interpolation == 0
            && composite == 0
            && self.get_dpi() == (96.0, 96.0)
            && (tr[..4] != [1.0, 0.0, 0.0, 1.0] || origin.iter().any(|v| v.fract() != 0.0))
            && effect.0.borrow().kind == Kind::Transform3D
        {
            let (bm, ox, oy) = realize_input(&effect.0.borrow().inputs[0]);
            let input = builtin::transform::Input::new(&bm, ox, oy);
            builtin::transform::projective_bounds(
                &input,
                effect.get_m44(2, IDENTITY_M44).map(|v| v as f64),
                builtin::transform::Interp::from_mode(effect.get_u32(0, 1)),
                builtin::transform::Border::from_mode(effect.get_u32(1, 0)),
            )
        } else {
            None
        };
        // An unbatched composite (not SOURCE_OVER, PLUS or BOUNDED_SOURCE_COPY) drawing CUBIC at a fractional unit-scale
        // position renders the effect into a composite intermediate over the output's device rect grown by ½, which asks
        // the effect for that rect's CUBIC need (VM: r27 32499's DEST_ATOP HQ pass is asked [8, −4, 13, 4], its SOURCE_OVER
        // twin [8, −5, 14, 5]). A HIGH_QUALITY_CUBIC transform's output then lives in its own texture from its slot
        // ([`Effect::hq_slot_origin`]) to the request's far edges, which the CUBIC draw samples (DDI: the HQ pass's viewport
        // and scissor, slots (8, −3) and (6, −3) at offsets (−9.52, 14.25) and (−3.3, 5.7)).
        let cubic = interpolation == 2 || (interpolation == 5 && hq_draws_cubic(self.device_transform(), [b.l as f32 + offset[0], b.t as f32 + offset[1]]));
        let slow = (placed.is_none() && !matches!(composite, 0 | 9 | 11) && cubic && origin == [0.0; 2] && tr[..4] == [1.0, 0.0, 0.0, 1.0]
            && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0)) && dev.iter().any(|v| v.fract() != 0.0)
            && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format)))
            .then(|| effect.hq_hard_rect()).flatten();
        // The composite intermediate holds the source only over that device rect: past it the composite sees transparency
        // (DDI: a 30° HQ draw under DEST_ATOP composites its intermediate over exactly that rect, its CUBIC ringing a
        // pixel beyond it absent natively). SOURCE_COPY copies its resample straight onto the target instead (no
        // composite draw), unclipped.
        // ponytail: SOURCE_COPY's own reach is unmodelled (two 30° probes keep a 1 px ringing difference, as before).
        let slow_rect = slow.filter(|_| composite != 10 && composite != 11).map(|o| self.fractional_device_rect(o, dev, 0.5));
        let slow = slow.map(|o| (Rc::as_ptr(&effect.0) as usize, self.fractional_need(o, dev, 0.5, 2.0)));
        let b = match slow {
            Some((_, r)) => {
                let t = effect.hq_slot(r).unwrap_or([r.l, r.t]);
                Rect { l: t[0], t: t[1], r: r.r, b: r.b }
            }
            None => b,
        };
        let bmp = if let Some([l, t, r, bottom]) = placed {
            if !self.ready_to_draw() {
                return;
            }
            let map = |x: f32, y: f32| [(x + offset[0]) * tr[0] + (y + offset[1]) * tr[2] + tr[4], (x + offset[0]) * tr[1] + (y + offset[1]) * tr[3] + tr[5]];
            let p = [map(l as f32, t as f32), map(r as f32, t as f32), map(r as f32, bottom as f32), map(l as f32, bottom as f32)];
            let lo: [f32; 2] = core::array::from_fn(|c| (p.iter().map(|p| p[c]).fold(f32::INFINITY, f32::min) + 0.5).floor());
            let hi: [f32; 2] = core::array::from_fn(|c| (p.iter().map(|p| p[c]).fold(f32::NEG_INFINITY, f32::max) - 0.5).ceil());
            let Some(target) = self.target.as_ref() else { return };
            let lo = [lo[0].max(0.0), lo[1].max(0.0)];
            let hi = [hi[0].min(target.desc.width as f32), hi[1].min(target.desc.height as f32)];
            if lo.iter().chain(&hi).any(|v| !v.is_finite()) || lo[0] >= hi[0] || lo[1] >= hi[1] {
                return;
            }
            let b = Rect { l, t, r, b: bottom }.intersect(b);
            if b.width() == 0 || b.height() == 0 {
                return;
            }
            let det = tr[0] * tr[3] - tr[1] * tr[2];
            if det == 0.0 || !det.is_finite() {
                return;
            }
            let k = 1.0 / det;
            let inv = [tr[3] * k, -tr[1] * k, -tr[2] * k, tr[0] * k];
            let t = [offset[0] * tr[0] + offset[1] * tr[2] + tr[4], offset[0] * tr[1] + offset[1] * tr[3] + tr[5]];
            let inverse_translation = [(tr[2] * t[1] - tr[3] * t[0]) * k, (tr[1] * t[0] - tr[0] * t[1]) * k];
            let back = |x: f32, y: f32| [x * inv[0] + y * inv[2] + inverse_translation[0], x * inv[1] + y * inv[3] + inverse_translation[1]];
            let direct = effect.get_u32(0, 1) == 0 && effect.get_m44(2, IDENTITY_M44) == IDENTITY_M44;
            let q = [back(lo[0] + 0.5, lo[1] + 0.5), back(hi[0] - 0.5, lo[1] + 0.5), back(hi[0] - 0.5, hi[1] - 0.5), back(lo[0] + 0.5, hi[1] - 0.5)];
            // The nearest consumer asks for a 1/32-texel guard around the back-mapped
            // pixel centers. Its atlas starts at the requested integer rectangle.
            let request = Rect {
                l: (q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min) - 0.03125).floor() as i32,
                t: (q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min) - 0.03125).floor() as i32,
                r: (q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max) + 0.03125).ceil() as i32,
                b: (q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max) + 0.03125).ceil() as i32,
            };
            let request = if direct { b } else { request };
            let Some(width) = request.width().checked_next_power_of_two() else { return };
            let Some(height) = request.height().checked_next_power_of_two() else { return };
            let dims = [width.max(512), height.max(512)];
            let Some(right) = (request.l as i64).checked_add(dims[0] as i64).and_then(|v| i32::try_from(v).ok()) else { return };
            let Some(bottom) = (request.t as i64).checked_add(dims[1] as i64).and_then(|v| i32::try_from(v).ok()) else { return };
            let viewport = Rect { l: request.l, t: request.t, r: right, b: bottom };
            let bitmap = effect.realize_transform(b, [-(request.l as f32), -(request.t as f32)], viewport);
            let start = back(lo[0] + 0.5, lo[1] + 0.5);
            let dx = [inv[0] / dims[0] as f32, inv[1] / dims[1] as f32];
            let dy = [inv[2] / dims[0] as f32, inv[3] / dims[1] as f32];
            let c = [(start[0] - request.l as f32) / dims[0] as f32, (start[1] - request.t as f32) / dims[1] as f32];
            if let Some(target) = ({ self.flush_deferred(); &mut self.target }) {
                let x0 = (lo[0] as i32).max(0);
                let x1 = (hi[0] as i32).min(target.desc.width as i32);
                let y0 = (lo[1] as i32).max(0);
                let y1 = (hi[1] as i32).min(target.desc.height as i32);
                for tile in (y0.div_euclid(8) * 8..y1).step_by(8) {
                    let top = tile.max(y0);
                    let mut row: [f32; 2] = core::array::from_fn(|cidx| dx[cidx] * (x0 as f32 - lo[0]) + dy[cidx] * (top as f32 - lo[1]) + c[cidx]);
                    for y in top..(tile + 8).min(y1) {
                        let mut u: [[f32; 4]; 2] =
                            core::array::from_fn(|cidx| core::array::from_fn(|lane| row[cidx] * dims[cidx] as f32 + lane as f32 * (dx[cidx] * dims[cidx] as f32)));
                        for x in (x0..x1).step_by(4) {
                            for lane in 0..(x1 - x).min(4) as usize {
                                // System32 WARP elides identity NEAREST effects; its affine kernel
                                // evaluates X*dU/dX + (Y*dU/dY + c), without row accumulation.
                                let [tx, ty] = if direct {
                                    let p = [x as f32 + lane as f32 + 0.5, y as f32 + 0.5];
                                    [(p[0] * inv[0] + (p[1] * inv[2] + inverse_translation[0])).floor() as i64 - b.l as i64,
                                     (p[0] * inv[1] + (p[1] * inv[3] + inverse_translation[1])).floor() as i64 - b.t as i64]
                                } else { [u[0][lane].floor() as i64 + request.l as i64 - b.l as i64, u[1][lane].floor() as i64 + request.t as i64 - b.t as i64] };
                                if tx >= 0 && ty >= 0 && tx < bitmap.width as i64 && ty < bitmap.height as i64 {
                                    let src = ((ty as usize) * bitmap.width as usize + tx as usize) * 4;
                                    let dst = y as usize * target.stride + (x as usize + lane) * 4;
                                    let a = 255 - bitmap.premul_bgra[src + 3] as u32;
                                    for ch in 0..4 {
                                        let v = target.data[dst + ch] as u32 * a + 128;
                                        target.data[dst + ch] = (bitmap.premul_bgra[src + ch] as u32 + ((v + (v >> 8)) >> 8)).min(255) as u8;
                                    }
                                }
                            }
                            for cidx in 0..2 {
                                for v in &mut u[cidx] {
                                    *v += 4.0 * (dx[cidx] * dims[cidx] as f32);
                                }
                            }
                        }
                        for cidx in 0..2 {
                            row[cidx] += dy[cidx];
                        }
                    }
                }
            }
            return;
        } else {
            // Under a scaling or rotating transform native renders the effect into a power-of-two atlas
            // (512 minimum) at the requested rect's top-left, and that atlas is its draws' viewport.
            let direct = tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0);
            let atlas = |l: i32, n: u32| n.checked_next_power_of_two().and_then(|n| i32::try_from(n.max(512)).ok()).and_then(|n| l.checked_add(n));
            let target = self.target_bitmap().map_or([0, 0], |t| [t.desc.width, t.desc.height]);
            // A CUBIC draw under a scaling or rotating transform is d2d1's matrix transform at the graph's root: the effect is
            // asked for that transform's need of the visible part of its output (the content grown by 1.5, mapped and rounded
            // out, its pixel centres mapped back and grown by the reach as a brush's), rendered into an atlas framed at the
            // need's corner (VM DDI of r30 42383: a
            // SOFT blur drawn CUBIC under a 0.32 x 1.04 world scale, its upscale drawn 3 texels into its slot, framed at the
            // need's (-11, -11) where the target's back-mapped corner flipped the 9/8 upscale's Q8 weights every 9th column).
            let cubic_need = (!direct && interpolation == 2 && finite).then(|| self.cubic_matrix_need(b, offset, target)).flatten();
            let viewport = match (direct, atlas(clip.l, clip.width()), atlas(clip.t, clip.height())) {
                (false, ..) if target_need.is_some() => {
                    let n = target_need.unwrap();
                    Rect { l: n.l, t: n.t, r: atlas(n.l, n.width()).unwrap_or(n.r), b: atlas(n.t, n.height()).unwrap_or(n.b) }
                }
                (false, ..) if cubic_need.is_some() => {
                    let n = cubic_need.unwrap();
                    let (w, h) = ((n[2] - n[0]).max(1) as u32, (n[3] - n[1]).max(1) as u32);
                    Rect { l: n[0], t: n[1], r: atlas(n[0], w).unwrap_or(n[2]), b: atlas(n[1], h).unwrap_or(n[3]) }
                }
                // A rotated LINEAR draw is an image-brush fill in Direct2D's DrawImage: the
                // effect is asked for [`alphablt_request`]'s rect, in an atlas at its top-left. So is a scaled one of a finite
                // output (VM DDI of r30 42568's Crop drawn LINEAR under a 0.68 x 0.80 scale at 120 dpi: the crop copied into
                // the atlas framed at (4, 8), then WARP's alpha blit over the target).
                (false, ..) if (tr[1] != 0.0 || tr[2] != 0.0 || (finite && tr[..4] != [1.0, 0.0, 0.0, 1.0] && tr[0].abs() <= 1.0 && tr[3].abs() <= 1.0)) && interpolation == 1 => {
                    let (dpx, dpy) = self.get_dpi();
                    let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
                    let m = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
                    let (_, q) = alphablt_request(&m, [b.l as f32 + offset[0], b.t as f32 + offset[1]], [b.width(), b.height()], composite, target);
                    let e = |v: f32, o: f32| (v - o).round() as i32;
                    Rect { l: e(q[0], offset[0]), t: e(q[1], offset[1]), r: e(q[2], offset[0]), b: e(q[3], offset[1]) }
                }
                (false, Some(r), Some(b)) => Rect { r, b, ..clip },
                // A direct draw asks only for the part of the target the pushed clips and layers leave.
                // A HARD blur and an atlased transform realize on their own grid (`origin` zero), the clip still mapping back by
                // the draw's offset (VM: r30 42946's HARD blur through an image rectangle, which clips the draw to the
                // rectangle's device bounds; its texels are the uncropped draw's, and its Y pass covers the mapped rows).
                (true, ..) => self.draw_clip_px().map_or(clip, |c| {
                    let [ox, oy] = if hard_blur || affine_atlas { dev } else { origin };
                    let c = Rect { l: (c[0] as f32 - ox).floor() as i32, t: (c[1] as f32 - oy).floor() as i32, r: (c[2] as f32 - ox).ceil() as i32, b: (c[3] as f32 - oy).ceil() as i32 };
                    Rect { l: clip.l.max(c.l), t: clip.t.max(c.t), r: clip.r.min(c.r).max(clip.l.max(c.l)), b: clip.b.min(c.b).max(clip.t.max(c.t)) }
                }),
                _ => clip,
            };
            // Through an image rectangle an ANISOTROPIC draw's sampling node holds only the output's device rect, rounded out and
            // grown by a texel, so the effect is asked for the crop's device rect cut to it, mapped back and rounded out; its
            // intermediate is framed at that need's corner, which the output's bounds do not cut (VM trace and DDI of r30 42878:
            // a rotated LINEAR Affine2D at 144 dpi drawn so at (9.62, 14.99) asked for [2, -1, 12, 6], the crop's [9, 14, 21, 20]
            // cut to [12, 4, 28, 23], and rendered at (2, 0) of its atlas).
            let crop_frame = (direct && affine_atlas && interpolation == 4 && IMAGE_CROP.with(|c| c.get()).is_some()).then(|| {
                let node = [(b.l as f32 + dev[0]).floor() - 1.0, (b.t as f32 + dev[1]).floor() - 1.0, (b.r as f32 + dev[0]).ceil() + 1.0, (b.b as f32 + dev[1]).ceil() + 1.0];
                viewport.intersect(Rect { l: (node[0] - dev[0]).floor() as i32, t: (node[1] - dev[1]).floor() as i32, r: (node[2] - dev[0]).ceil() as i32, b: (node[3] - dev[1]).ceil() as i32 })
            });
            let viewport = crop_frame.unwrap_or(viewport);
            // Inputs a point-wise effect bakes (`realized`) see the draw's viewport through this.
            // ponytail: one draw-wide region, unmapped through intervening offsets; the memoized bake
            // keeps the first draw's. Map it per node if a moved/redrawn blur needs it.
            // Off a batched composite the intermediate keeps one texel of border around what the draw shows of the output.
            let border = !matches!(composite, 0 | 9 | 11);
            let cubic_need = cubic_need.map(|n| if border { [n[0].max(b.l.saturating_sub(1)), n[1].max(b.t.saturating_sub(1)), n[2], n[3]] } else { n });
            let mut draw_origin = direct.then_some([clip.l, clip.t]).or(cubic_need.map(|n| [n[0], n[1]]));
            // At a fractional origin the last pass can't draw straight onto the target: native's DrawImage is an image-brush fill
            // that renders the effect into a 512 atlas at its request's top-left and samples it from there. The fill covers the
            // output's bounds moved by the origin, grown by the sampler's apron (½ for LINEAR, 1½ for CUBIC, as the affine
            // transform's output rect) and rounded to the pixel centres it covers, within the target and the pushed clips. The
            // request is that rect's need (`image_brush_need`: its pixel centres mapped back, padded by ½ + 1/32, 1 or 2 and
            // rounded). VM captures: a sigma-12 blur drawn NEAREST at y 84.75 asks [0,−38,55,11] and one at x 5.5 starts at −6;
            // a sigma-6 blur drawn LINEAR and CUBIC at (10.3, 20.6) starts 1 and 3 rows above the output's top.
            // HIGH_QUALITY_CUBIC instead adds a cubic transform to the effect's graph: it renders the same device rect, and the
            // effect is asked for that rect's need within its output, in an intermediate cleared a 2-texel border around it
            // (native's render-graph log). A batched draw (SOURCE_OVER, PLUS, BOUNDED_SOURCE_COPY) atlases that intermediate
            // with the content 2 texels in; the other composites render a tile graph whose intermediates get their own
            // textures, the content 1 texel in (DDI VBs of a sigma-3 shadow drawn HQ at (20.39, 30.89) under each).
            // A HARD blur realizes on its own grid (`origin` zero), yet a HIGH_QUALITY_CUBIC draw of it at a fractional position
            // asks for the same need, its cubic transform's, the intermediate cleared the same border around the output (VM DDI
            // of r30 42004's σ3 HARD blur drawn so at (8.57, 34.08): its upscale at (2, 2) of the atlas the cubic reads).
            // An ANISOTROPIC one at unit scale is asked for the LINEAR request, its graph framed at its corner, and resampled into
            // the frame atlas over the device rect (VM DDI of a probe of r46 46247's DirectionalBlur drawn so at (45.66, 108.16):
            // the post into an atlas at the request [-15, -11, 39, 20]'s corner, then that resample, then the alpha blit).
            let at = if interpolation == 5 && hard_blur { dev } else { origin };
            let pre_linear = effect.0.borrow().kind == Kind::DirectionalBlur
                && matches!(&effect.0.borrow().inputs[0], Input::Bitmap(_));
            let pre_request = (direct && pre_linear && at.iter().any(|v| v.fract() != 0.0))
                .then(|| self.fractional_request(b, at, 1));
            let viewport = if direct && matches!(interpolation, 0 | 1 | 2 | 4 | 5) && at.iter().any(|v| v.fract() != 0.0) {
                let req = self.fractional_request(b, at, if interpolation == 4 || (pre_linear && interpolation == 0) { 1 } else { interpolation });
                let raw = req;
                let (req, inset) = if interpolation == 5 { (req.intersect(b), if matches!(composite, 0 | 9 | 11) { 2 } else { 1 }) } else { (req, 0) };
                // A transform at the graph's root draws its quad into that intermediate from the cubic transform's need, unclamped,
                // for a batched draw; the other composites keep a texel of border around the output where the need reaches past
                // it (VM DDI of r30 42461's MULTI_SAMPLE_LINEAR transform drawn so at (22.91, -7.78): SOURCE_OVER framed at the
                // need's (-3, 6), the output 3 texels in, DESTINATION_OUT at (-1, 6); 22 and 2 px to 4 and 0).
                let transform = interpolation == 5 && matches!(effect.0.borrow().kind, Kind::Affine2D | Kind::Straighten);
                // A CUBIC draw off a batched composite keeps one texel of border around what it shows of the output too (VM DDI
                // of r30 42117's σ 1.5 blur drawn CUBIC DESTINATION_ATOP at (14.6, 8.9): its Y pass framed at (-4, -4) for the
                // output's (-3, -3), the request's corner (-6, -6); its X pass one row above the input's).
                let cubic_border = interpolation == 2 && !matches!(composite, 0 | 9 | 11);
                let c = req.intersect(b);
                draw_origin = Some(match (transform, inset) {
                    (true, 2) => [raw.l, raw.t],
                    (true, _) => [raw.l.max(req.l - 1), raw.t.max(req.t - 1)],
                    _ if cubic_border => [req.l.max(c.l - 1), req.t.max(c.t - 1)],
                    _ => [req.l - inset, req.t - inset],
                });
                req
            } else if direct && interpolation == 3 && finite {
                // MULTI_SAMPLE_LINEAR samples an intermediate at any position, which asks for the pixel centres mapped back,
                // padded by 1 1/2, of the rect the output covers, grown by half a pixel off 96 dpi (VM DDI: nine transforms
                // drawn so at 96 and 120 dpi, SOFT and HARD, cropped and not; r30 42172, 42887). A graph whose root is not a
                // transform takes the draw's own transform, which grows it by half a pixel at 96 dpi too (VM DDI of r30 42475's
                // HARD σ 1.5 blur drawn so at (33.56, -7.76) under SOURCE_OVER: its Y pass framed at (-2, 7), the target's pixel 33
                // mapped back).
                let transform_root = matches!(effect.0.borrow().kind, Kind::Affine2D | Kind::Straighten);
                let apron = if transform_root && RENDER_DPI.with(|c| c.get()).is_none_or(|d| d == (96.0, 96.0)) { 0.0 } else { 0.5 };
                let req = self.fractional_need(b, dev, apron, 1.5);
                // Off a batched composite the intermediate keeps one texel of border around the output, as a
                // HIGH_QUALITY_CUBIC draw's does (DDI: the blur under MASK_INVERT framed at (-1, 7), its need's (-2, 7)).
                let c = req.intersect(b);
                draw_origin = Some(if transform_root || matches!(composite, 0 | 9 | 11) { [req.l, req.t] } else { [req.l.max(c.l - 1), req.t.max(c.t - 1)] });
                req
            } else if direct && affine_atlas && interpolation == 0 {
                // A NEAREST 2D affine transform on its own grid is the same image-brush fill: it is asked for the brush's
                // need, the target's pixel centres mapped back by the offset and floored, not the visible region rounded
                // outward (VM: r30 42461's MSL Affine2D drawn NEAREST at (21.71, 47.43) asks [0, -47, 74, 17], its
                // intermediate framed there).
                self.fractional_request(b, dev, 0)
            } else if direct && hard_blur && interpolation == 0 && dev.iter().any(|v| v.fract() != 0.0) {
                // A HARD blur drawn NEAREST at a fractional position is asked for that need too, its passes framed at its
                // corner (VM DDI of r30 42475's σ 1.5 blur drawn so at (33.56, -7.76): asked [0, 8, 62, 37], its X pass framed
                // at (0, 5), its Y pass at (0, 8)).
                let req = self.fractional_request(b, dev, 0);
                draw_origin = Some([req.l, req.t]);
                req
            } else {
                viewport
            };
            let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(viewport)));
            let prev_origin = DRAW_ORIGIN.with(|o| o.replace(draw_origin));
            let prev_crop = CROP_FRAME.with(|c| c.replace(crop_frame.map(|r| [r.l, r.t])));
            let prev_slow = HQ_SLOW_REQ.with(|c| c.replace(slow));
            let prev_border = builtin::filters::FRAME_BORDER.with(|c| c.replace(interpolation == 2 && finite && !matches!(composite, 0 | 9 | 11)));
            // At a whole device position d2d1's fast path draws the graph's last pass straight onto the target, which stores no
            // intermediate at the precision; MULTI_SAMPLE_LINEAR never takes it (VM: a ColorMatrix, a GaussianBlur and a Shadow
            // at 16bpc float at whole offsets, 34-107 px ±1 through the half-float store).
            let fast = direct && composite == 0 && interpolation != 3 && dev.iter().all(|v| crate::context::fast_whole(*v)) && IMAGE_CROP.with(|c| c.get()).is_none()
                && self.recording.is_none() && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format));
            DIRECT_DRAW.with(|c| c.set(fast.then_some(clip)));
            // A lighting root's pass (an Emboss's included) lights its need from an atlas's corner, or drawn whole the
            // target's pixels (VM probes of a DistantDiffuse of a ColorMatrix drawn at (19, 0) and LINEAR at (19.3, 0.7),
            // the input's texel 0 at the atlas's (1, 1); r46 46874's Emboss drawn at (19, 0)).
            let lit_root = { let k = effect.0.borrow().kind; is_lighting(k) || k == Kind::Emboss };
            let pass_at = lit_root.then(|| if fast { offset.map(|v| v as i32) } else { [-viewport.l, -viewport.t] });
            let prev_lit = builtin::transform::LIGHT_ON_TARGET.with(|c| c.replace(pass_at));
            let prev_msl = MSL_FRAMED.with(|c| c.replace(direct && interpolation == 3 && finite));
            let prev_whole = WHOLE_FRAME.with(|c| c.replace(interpolation == 4 || (direct && interpolation == 3 && finite && composite == 11)));
            let prev_resampled = RESAMPLED_DRAW.with(|c| c.replace(matches!(interpolation, 3 | 4) && !fast));
            let prev_pre = DIRECTIONAL_PRE_CLIP.with(|c| c.replace(pre_request));
            let bmp = effect.realize_rect_clipped(b, origin, Some(viewport));
            DIRECTIONAL_PRE_CLIP.with(|c| c.set(prev_pre));
            MSL_FRAMED.with(|c| c.set(prev_msl));
            WHOLE_FRAME.with(|c| c.set(prev_whole));
            RESAMPLED_DRAW.with(|c| c.set(prev_resampled));
            builtin::transform::LIGHT_ON_TARGET.with(|c| c.set(prev_lit));
            DIRECT_DRAW.with(|c| c.set(None));
            DRAW_VIEWPORT.with(|v| v.set(prev));
            DRAW_ORIGIN.with(|o| o.set(prev_origin));
            CROP_FRAME.with(|c| c.set(prev_crop));
            HQ_SLOW_REQ.with(|c| c.set(prev_slow));
            builtin::filters::FRAME_BORDER.with(|c| c.set(prev_border));
            bmp
        };
        let dest0 = [b.l as f32 + offset[0], b.t as f32 + offset[1]];
        let pointwise = !effect.has_filter();
        // Above 8bpc a CUBIC draw under an unbatched composite resamples the effect's float output into an 8-bit composite
        // intermediate, its cubic sum rounded to a byte once, which the composite then copies onto the target (VM DDI of r30
        // 42674's σ0.5 blur at 16bpc drawn SOURCE_IN at (20.81, -11.57): the Y pass's 16-bit output resampled by WARP's
        // geometry op into a B8G8R8A8_UNORM atlas, then point-copied under the composite; the target there is that byte
        // times the backdrop's alpha).
        // HIGH_QUALITY_CUBIC at a fractional unit-scale position under SOURCE_OVER renders its cubic matrix's output into a
        // placement in the frame's atlas, an intermediate at the buffer precision, which the draw then blits onto the target
        // (VM DDI of r30 42295's ColorMatrix drawn so at (28.04, 5.40) at precision 2: the colour matrix's pass and the cubic
        // placement both B8G8R8A8_UNORM_SRGB, the placement's texels the cubic output stored sRGB).
        let p = effect.out_precision();
        let placement = interpolation == 5 && composite == 0 && finite && tr[..4] == [1.0, 0.0, 0.0, 1.0]
            && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0))
            && !(crate::context::fast_whole(dest0[0] + tr[4]) && crate::context::fast_whole(dest0[1] + tr[5]))
            && hq_draws_cubic(self.device_transform(), dest0) && (p == 2 || prec_rank(p) > 1);
        // Under a scaling world a CUBIC SOURCE_OVER draw's cubic shader filters the float output itself, its result stored as
        // a byte and blended in integer, rather than sampling the output's bytes (VM probes of r30 42383's op 13, a σ 3 SOFT
        // blur at precision 3 drawn CUBIC under a 0.32 x 1.04 world scale: alone and beside the scene's other draws, 41-47 px
        // to 0). ponytail: a rotating or skewing world keeps the byte sample; unprobed.
        let cubic_float = crate::float::is_highp(bmp.format) && interpolation == 2 && composite == 0 && finite && tr[1] == 0.0 && tr[2] == 0.0 && (tr[0], tr[3]) != (1.0, 1.0);
        if (placement || cubic_float || (crate::float::is_highp(bmp.format) && interpolation == 2 && !matches!(composite, 0 | 9 | 10 | 11))) && self.recording.is_none()
            && self.target_bitmap().is_some_and(|t| !crate::float::is_highp(t.desc.format))
        {
            let t = self.target.as_ref().unwrap();
            let inter = crate::float::float_target(t.desc.width, t.desc.height, t.desc.dpi_x, DXGI_FORMAT_R32G32B32A32_FLOAT, t.desc.alpha_mode);
            let saved = self.target_replace(inter);
            self.place_effect_bitmap(bmp, dest0, offset, if placement { 5 } else { 2 }, 0, finite, pointwise);
            let Some(mut inter) = self.target_swap(saved) else { return };
            for px in inter.data.chunks_exact_mut(16).filter(|_| placement) {
                let v: [f32; 4] = core::array::from_fn(|k| f32::from_le_bytes([px[4 * k], px[4 * k + 1], px[4 * k + 2], px[4 * k + 3]]));
                for (k, q) in quantize_to(p, v).into_iter().enumerate() { px[4 * k..4 * k + 4].copy_from_slice(&q.to_le_bytes()); }
            }
            self.composite_float_inter_over_target(&inter, composite, None);
            return;
        }
        // Above 8bpc the realisation is float; the 8bpc target stores it (round-to-nearest, clamped).
        let bmp = if crate::float::is_highp(bmp.format) { float_input_to_bgra8(&bmp) } else { bmp };
        // A point-wise graph that changes its bitmap, drawn NEAREST or LINEAR at a fractional device position onto an 8bpc
        // target: Direct2D renders it into an atlas at (1, 1) and blits it from there (r22 27378, DDI traces), sampling the
        // power-of-two texture as WARP's blit does ([`atlas_blit`]); the composite then lands on whole pixels, whatever its
        // mode (sc58: a NEAREST edge column under PLUS is the texel, not an antialiased half; r19 24601). An identity graph
        // draws its bitmap itself, which LINEAR samples another way.
        let unit = self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0);
        let dev = [dest0[0] + tr[4], dest0[1] + tr[5]];
        let eight = |f| !crate::float::is_highp(f);
        if (pointwise || hard_blur || affine_atlas) && interpolation <= 1 && finite && unit && tr[..4] == [1.0, 0.0, 0.0, 1.0]
            && eight(bmp.format) && self.target_bitmap().is_some_and(|t| eight(t.desc.format)) && self.recording.is_none()
            && !(crate::context::fast_whole(dev[0]) && crate::context::fast_whole(dev[1])) && dev.iter().all(|v| v.abs() < 1e7)
            && (interpolation == 0 || !effect.passes_through())
        {
            let (at, blit) = atlas_blit(&bmp, dev, interpolation == 0, composite == 9);
            self.draw_image_placed(&blit, [at[0] as f32 - tr[4], at[1] as f32 - tr[5]], None, 0, composite, false);
            return;
        }
        // Drawn MULTI_SAMPLE_LINEAR, a HARD-border GaussianBlur realized on its own grid is DrawImage of that output, its taps
        // reading transparent past it, as a point-wise graph's is (VM: a sigma-3 blur of a 7x21 bitmap drawn at whole and
        // fractional offsets, edge columns from up to 27 off to the blur's own ±1; r30 42004, 42475). An image rect that
        // cuts the output keeps the general fill (unprobed).
        let uncropped = IMAGE_CROP.with(|c| c.get()).is_none_or(|r| r[0] <= b.l as f32 && r[1] <= b.t as f32 && r[2] >= b.r as f32 && r[3] >= b.b as f32);
        let dv = [offset[0] + tr[4], offset[1] + tr[5]];
        // ponytail: the atlas route draws its transparent border too, so only where a transparent texel leaves the target as
        // it is, at a fractional position (a whole one samples the output itself: VM, 0 px); an unbounded composite keeps the
        // output-sized draw until probed.
        if hard_blur && interpolation == 3 && finite && unit && tr[..4] == [1.0, 0.0, 0.0, 1.0] && uncropped
            && dv.iter().any(|v| v.fract() != 0.0) && matches!(composite, 0 | 1 | 5 | 6 | 8 | 9 | 12)
        {
            // Its last pass lands in a power-of-two atlas framed at the MULTI_SAMPLE_LINEAR need's corner (one texel of border
            // off a batched composite), which the taps sample by that atlas's size (VM DDI of r30 42475's σ 1.5 blur of a
            // 64x37 bitmap drawn so at (33.56, -7.76): the Y pass at (1, 0) of a 512 atlas under MASK_INVERT, (2, 0) under
            // SOURCE_OVER; sampling the 64x37 output itself rounds its rows as a non-power-of-two texture does).
            let req = self.fractional_need(b, dv, 0.5, 1.5);
            let c = req.intersect(b);
            let f = if matches!(composite, 0 | 9 | 11) { [req.l, req.t] } else { [req.l.max(c.l - 1), req.t.max(c.t - 1)] };
            let (w, h) = (bmp.width as i32, bmp.height as i32);
            let o = [b.l - f[0], b.t - f[1]];
            // A power-of-two texture of any size addresses the same texels: the smallest that holds the output.
            let n = |e: i32| ((e.max(1)) as u32).next_power_of_two();
            let (aw, ah) = (n(o[0].max(0) + w), n(o[1].max(0) + h));
            let mut px = vec![0u8; (aw * ah * 4) as usize];
            for y in 0..h {
                let ay = y + o[1];
                if ay < 0 || ay >= ah as i32 { continue; }
                for x in 0..w {
                    let ax = x + o[0];
                    if ax < 0 || ax >= aw as i32 { continue; }
                    let (s, d) = (((y * w + x) * 4) as usize, ((ay * aw as i32 + ax) * 4) as usize);
                    px[d..d + 4].copy_from_slice(&bmp.premul_bgra[s..s + 4]);
                }
            }
            let atlas = Bitmap { width: aw, height: ah, premul_bgra: px, ..bmp.clone() };
            self.draw_image_placed(&atlas, [f[0] as f32 + offset[0], f[1] as f32 + offset[1]], None, 3, composite, false);
            return;
        }
        if hard_blur && interpolation == 3 && finite && unit && tr[..4] == [1.0, 0.0, 0.0, 1.0] && uncropped {
            self.draw_image_placed(&bmp, dest0, None, 3, composite, false);
            return;
        }
        // Under a rotation or skew, a LINEAR graph that leaves its bitmap as it is (an identity ColorMatrix) draws the
        // bitmap itself, through WARP's textured draw (sc110: byte for byte the bitmap's, sc113). A point-wise graph that
        // changes it is realized and alpha-blitted below (sc115: a mixing ColorMatrix, either alpha mode).
        if pointwise && interpolation == 1 && finite && (tr[1] != 0.0 || tr[2] != 0.0) && effect.passes_through()
            && eight(bmp.format) && self.target_bitmap().is_some_and(|t| eight(t.desc.format)) && self.recording.is_none()
        {
            self.draw_image_placed(&bmp, dest0, None, 1, composite, false);
            return;
        }
        // A Border of a bitmap drawn straight into the target samples the bitmap itself, the Border's edge modes as the
        // sampler's address modes: d2d1 collapses the bitmap into the border operation drawing with the target, unless that
        // operation spans more than 25 of the bitmap's tiles over what it draws (then the border cells are drawn instead). VM: a WRAP Border
        // drawn MULTI_SAMPLE_LINEAR at a fractional offset is byte for byte a WRAP bitmap brush's fill (r27 32892). The collapse
        // holds under a rotation too: MULTI_SAMPLE_LINEAR is still that brush fill, and LINEAR is WARP's alpha blit of the
        // bitmap (VM: a MIRROR×CLAMP and a WRAP Border of a 64×1 bitmap under a ×7 rotation, every composite; r27 32107).
        // ANISOTROPIC under a rotation is the brush fill too, drawn into the atlas over the target as the brush's geometry
        // fill is (DDI of r27 32223's WRAP×MIRROR 20×4 Border at dpi 72: the bitmap itself sampled with those address modes
        // over a (0,0)-(24,48) quad, then composited SOURCE_IN; VM probes under five composites, 7 of 8 collapsed exact).
        // ponytail: an 8bpc target, an axis-aligned or a rotated NEAREST/LINEAR/MULTI_SAMPLE_LINEAR/ANISOTROPIC world and a bitmap input (or a Border chain over one) only; a
        // Border of an effect samples the effect's own intermediate the same way natively, unmodelled. A rotated LINEAR draw
        // under a slow-path composite blits into the atlas, whose height sets the blit's row bands ([`blit_target_height`]).
        let axis = tr[1] == 0.0 && tr[2] == 0.0 && tr[0] > 0.0 && tr[3] > 0.0;
        let rotated = (tr[1] != 0.0 || tr[2] != 0.0) && matches!(interpolation, 0 | 1 | 3 | 4) && tr.iter().all(|v| v.is_finite()) && tr[0] * tr[3] - tr[1] * tr[2] != 0.0;
        if self.recording.is_none() && unit && (axis || rotated) && self.target_bitmap().is_some_and(|t| eight(t.desc.format)) {
            // A LINEAR draw under PLUS is WARP's pixel kernel over the bitmap whatever the world or the tile count (VM: a 64×1
            // Border drawn PLUS axis-aligned, rotated, and WRAP×WRAP across 37 tiles, each exact as that kernel).
            let plus = composite == 9 && interpolation == 1;
            // A minifying ANISOTROPIC draw needs mips, so native realizes the Border over its need whatever the tile count, the
            // texels the brush fill's realization holds (VM probes of WRAP and MIRROR Borders minified across 30-100 tiles).
            let aniso_min = interpolation == 4 && {
                let (sx, sy) = if self.get_unit_mode() == 0 { let d = self.get_dpi(); (d.0 / 96.0, d.1 / 96.0) } else { (1.0, 1.0) };
                let t = crate::brush::invert(&[tr[0] * sx, tr[1] * sy, tr[2] * sx, tr[3] * sy, 0.0, 0.0]);
                (t[0] * t[0] + t[1] * t[1]).max(t[2] * t[2] + t[3] * t[3]) > 1.0
            };
            if let Some((bm, modes)) = effect.border_of_bitmap().filter(|(bm, m)| plus || aniso_min || border_tiles(realize_clip, bm, *m) <= 25) {
                if (rotated && interpolation <= 1) || plus {
                    return self.blit_border_rotated(&bm, modes, offset, composite, interpolation == 0);
                }
                return self.blit_border_bitmap(&bm, modes, offset, interpolation, composite);
            }
        }
        // A MULTI_SAMPLE_LINEAR draw's output sits in the frame atlas, its graph's passes on the shelves past the earlier
        // graphs' (VM DDI of r47 47628: the lighting's bordered copy beside the earlier ANISOTROPIC draw's request).
        if interpolation == 3 { commit_pass_writes(1); }
        self.flush_deferred();
        let before = slow_rect.and(self.target.clone());
        // A Border straight over a bitmap renders no pass: its draw samples the bitmap itself (VM DDI of r30 42095's probe).
        let outer = RENDERS_PASS.with(|c| c.replace(effect.border_of_bitmap().is_none()));
        let outer_through = PASSES_THROUGH.with(|c| c.replace(effect.passthrough_size().is_some()));
        // A CUBIC draw off a batched composite renders into an intermediate of its own over the output's device rect, which
        // its cubic's planes are set up in, and that intermediate is blitted onto the target (VM DDI of r30 42759: the draw's
        // texcoord rows (x' + 1)/512 and (y' + 0.557)/512 from the intermediate's (0, 26), the blit's rect from (0, 26)).
        // The output sits a texel into its atlas there (the draw's texcoords one texel past the intermediate's pixel).
        let local = (interpolation == 2 && !matches!(composite, 0 | 9 | 11) && dest0.iter().any(|v| v.fract() != 0.0)
            && bmp.premul_bgra.len() == bmp.width as usize * bmp.height as usize * 4)
            .then(|| [dest0[0].floor().max(0.0), dest0[1].floor().max(0.0)]);
        let (bmp, dest0) = match local {
            Some(_) => {
                let (w, h) = (bmp.width as usize, bmp.height as usize);
                let mut data = vec![0u8; (w + 2) * (h + 2) * 4];
                for y in 0..h {
                    data[((y + 1) * (w + 2) + 1) * 4..((y + 1) * (w + 2) + 1 + w) * 4].copy_from_slice(&bmp.premul_bgra[y * w * 4..(y + 1) * w * 4]);
                }
                (Bitmap { width: w as u32 + 2, height: h as u32 + 2, premul_bgra: data, ..bmp }, [dest0[0] - 1.0, dest0[1] - 1.0])
            }
            None => (bmp, dest0),
        };
        let outer_local = crate::context::CUBIC_LOCAL.with(|c| c.replace(local));
        // Direct2D draws an image over its local rect rounded out to whole device pixels: a resampling draw of an output that is
        // unbounded to us (a HARD 3D transform's clamped plane, which the draw still reads past the rect) paints nothing past it
        // (VM: r46 46180's HARD perspective under a HueRotation drawn MULTI_SAMPLE_LINEAR at 72 dpi, its rect [17.88, 37.88] x
        // [38.26, 62.26] in device pixels drawn over columns 17-37 and rows 38-62, where we painted row 37 and column 38).
        let image_clip = (composite == 0 && !finite && matches!(interpolation, 3 | 4))
            .then(|| effect.local_bounds())
            .flatten()
            .filter(|r| r.iter().all(|v| v.is_finite()) && r[0] < r[2] && r[1] < r[3])
            .map(|r| {
                let (dx, dy) = self.get_dpi();
                let (kx, ky) = (96.0 / dx, 96.0 / dy);
                [(r[0] * kx + offset[0]).floor(), (r[1] * ky + offset[1]).floor(), (r[2] * kx + offset[0]).ceil(), (r[3] * ky + offset[1]).ceil()]
            });
        if let Some(c) = image_clip {
            self.push_axis_aligned_clip(c, 1);
        }
        self.place_effect_bitmap(bmp, dest0, offset, interpolation, composite, finite, pointwise);
        if image_clip.is_some() {
            self.pop_axis_aligned_clip();
        }
        crate::context::CUBIC_LOCAL.with(|c| c.set(outer_local));
        RENDERS_PASS.with(|c| c.set(outer));
        PASSES_THROUGH.with(|c| c.set(outer_through));
        if let (Some([l, t, r, b]), Some(before)) = (slow_rect, before) {
            let Some(drawn) = ({ self.flush_deferred(); self.target.take() }) else { return };
            // Past the rect the composite sees a transparent source.
            let mut clear = before.clone();
            clear.data.fill(0);
            self.flush_deferred();
            self.target = Some(before);
            self.composite_over_target(&clear, if composite == 11 { 10 } else { composite }, None);
            if let Some(out) = ({ self.flush_deferred(); self.target.as_mut() }) {
                let (w, h) = (out.desc.width as i32, out.desc.height as i32);
                for y in t.max(0)..b.min(h) {
                    let i = y as usize * out.stride + l.clamp(0, w) as usize * 4;
                    let j = y as usize * out.stride + r.clamp(0, w) as usize * 4;
                    out.data[i..j].copy_from_slice(&drawn.data[i..j]);
                }
            }
        }
    }

    /// [`Self::draw_image_effect_inner`]'s collapsed Border: its bitmap filled as a bitmap brush with the Border's edge modes
    /// over the target, at the draw's offset (the brush's texel being the effect's pixel), composited with the draw's mode.
    fn blit_border_bitmap(&mut self, bm: &Bitmap, modes: [u32; 2], offset: [f32; 2], interp: u32, composite: u32) {
        // An ANISOTROPIC sample is rendered into the image's intermediate at the buffer precision, which stores it there before
        // the composite reads it (VM DDI of r30 42313's MIRROR x CLAMP Border at precision 2: the anisotropic draw into an
        // sRGB8 atlas, then the blit; over a transparent target the sRGB store's every value).
        let store = interp == 4 && self.buffer_precision >= 2;
        let outer = crate::brush::BORDER_STORE.with(|c| c.replace(store));
        self.blit_border_bitmap_in(bm, modes, offset, interp, composite, store);
        crate::brush::BORDER_STORE.with(|c| c.set(outer));
    }

    fn blit_border_bitmap_in(&mut self, bm: &Bitmap, modes: [u32; 2], offset: [f32; 2], interp: u32, composite: u32, store: bool) {
        let tr = self.get_transform();
        let k = [bm.dpi.0 / 96.0, bm.dpi.1 / 96.0];
        let mut brush = self.create_bitmap_brush(bm, modes, interp, 1.0, Some([k[0], 0.0, 0.0, k[1], offset[0], offset[1]]));
        if store { brush.brush.set_intermediate_precision(self.buffer_precision); }
        let Some(t) = self.target_bitmap() else { return };
        let (w, h) = (t.desc.width as f32, t.desc.height as f32);
        let r = if tr[1] == 0.0 && tr[2] == 0.0 {
            [-tr[4] / tr[0], -tr[5] / tr[3], (w - tr[4]) / tr[0], (h - tr[5]) / tr[3]]
        } else {
            let inv = crate::brush::invert(&tr);
            let c = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]].map(|[x, y]| [inv[0] * x + inv[2] * y + inv[4], inv[1] * x + inv[3] * y + inv[5]]);
            let (lo, hi) = (|k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min), |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max));
            [lo(0) - 1.0, lo(1) - 1.0, hi(0) + 1.0, hi(1) + 1.0]
        };
        if composite == 0 {
            return self.fill_rectangle_brush(r, &brush);
        }
        let Some(saved) = ({ self.flush_deferred(); self.target.take() }) else { return };
        let mut inter = saved.clone();
        inter.data.fill(0);
        self.flush_deferred();
        self.target = Some(inter);
        let blend = self.get_primitive_blend();
        self.state.blend = 0;
        self.fill_rectangle_brush(r, &brush);
        self.state.blend = blend;
        let inter = self.target_replace(saved).unwrap();
        self.composite_over_target(&inter, if composite == 11 { 10 } else { composite }, None);
    }

    /// [`Self::draw_image_effect_inner`]'s collapsed Border drawn NEAREST or LINEAR under a rotation or skew, or LINEAR under PLUS:
    /// WARP's alpha blit samples the bitmap itself over the target, the Border's edge modes as its address modes and the plane normalized
    /// by the bitmap's size (the JIT kernel of r27 32107's draw masks a mirrored power-of-two column address and
    /// clamps the row). Its texel origin is the draw's offset under the device matrix.
    fn blit_border_rotated(&mut self, bm: &Bitmap, modes: [u32; 2], offset: [f32; 2], composite: u32, nearest: bool) {
        let tr = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let m = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
        let w = [offset[0] * m[0] + offset[1] * m[2] + m[4], offset[0] * m[1] + offset[1] * m[3] + m[5]];
        let ts = crate::brush::invert(&[m[0], m[1], m[2], m[3], w[0], w[1]]);
        let p = [w[0], w[1]];
        let texmap = self.image_texmap_pub(bm, offset, p);
        let Some(mut saved) = self.take_target() else { return };
        let (tw, th) = (saved.desc.width, saved.desc.height);
        let ex = modes.map(|v| match v { 1 => crate::sampling::Extend::Wrap, 2 => crate::sampling::Extend::Mirror, _ => crate::sampling::Extend::Clamp });
        let sampled = bm.as_sampled_bgra8();
        let tex = crate::sampling::Texture { data: &sampled.premul_bgra, width: bm.width, height: bm.height };
        if composite == 9 {
            // Under PLUS the draw is not the alpha blit but WARP's pixel kernel over the target: the bitmap's texcoord plane
            // fitted over a unit triangle, the Q8 address `(u·n − ½)·256` floored, the 15-bit bilinear truncated by `>> 7`,
            // and the sample added to the target saturating (the VM JIT of a rotated PLUS Border; r27 32107 probes).
            let fit = crate::warp::plane::warp_fit_affine(&texmap);
            let n = [bm.width as f32, bm.height as f32];
            let q = |u: f32, n: f32| {
                let a = ((u * n) + -0.5) * 256.0;
                let q = if a.is_nan() { 0 } else if a.abs() < 2147483648.0 { a.floor() as i32 } else { i32::MIN };
                (q >> 8, q & 0xff)
            };
            let st = saved.stride;
            for y in 0..th as usize {
                for x in 0..tw as usize {
                    let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                    let u = fit[0] * fx + (fit[2] * fy + fit[4]);
                    let v = fit[1] * fx + (fit[3] * fy + fit[5]);
                    let c = tex.bilinear_v128_all(ex, q(u, n[0]), q(v, n[1])).map(|c| c >> 7);
                    let i = y * st + x * 4;
                    for k in 0..4 {
                        saved.data[i + k] = (saved.data[i + k] as i32 + c[k]).clamp(0, 255) as u8;
                    }
                }
            }
            self.set_target_bitmap(saved);
            return;
        }
        let rect = [0, 0, tw as usize, th as usize];
        let mut px = vec![0u8; tw as usize * th as usize * 4];
        crate::sampling::alphablt_float_iter_ex(&ts, [bm.width, bm.height], [bm.width, bm.height], rect, rect, ex, nearest, blit_target_height(composite, th), |x, y, qx, qy| {
            let c = tex.sample_alphablt_q8(ex, qx, qy, nearest);
            let i = (y * tw as usize + x) * 4;
            px[i..i + 4].copy_from_slice(&c.map(|v| v as u8));
        });
        self.composite_device_blit(saved, &px, rect, 1, composite, true);
    }

    /// Composite a rotated alpha blit's device pixels `dev` (target-sized, written over `rect`) onto the target `saved`
    /// was taken from, with `composite`.
    /// `exact`: the draw blends as an image-brush fill does (below).
    fn composite_device_blit(&mut self, saved: d2d_types::contracts::PixelBuffer, dev: &[u8], rect: [usize; 4], interp: u32, composite: u32, exact: bool) {
        let (tw, th, st) = (saved.desc.width, saved.desc.height, saved.stride);
        if composite == 0 && exact {
            // The image-brush fill blends source-over as `s + d·(255 − sα)/255` rounded exactly (not the
            // blend unit's high-byte form; fxrot-15-clip-bottom/-bottom2). NEAREST and HIGH_QUALITY_CUBIC, its cubic quad
            // included, fill so too (VM: r46 46927's HQ quad's α 61 over its CUBIC draw's 232 is 238, its NEAREST draw's
            // pixels alike); CUBIC keeps the blend unit's (r46 46655, r30 42717).
            let mut saved = saved;
            let [x0, y0, x1, y1] = rect;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (i, j) = (y * st + x * 4, (y * tw as usize + x) * 4);
                    let ia = 255 - dev[j + 3] as i32;
                    for k in 0..4 {
                        saved.data[i + k] = (dev[j + k] as i32 + crate::bitmap::unorm_mul(saved.data[i + k] as i32, ia)).min(255) as u8;
                    }
                }
            }
            self.set_target_bitmap(saved);
            return;
        }
        let mut inter = saved.clone();
        // BOUNDED_SOURCE_COPY is a FillRectangle of the whole target with the image as its brush under primitive COPY. Its
        // LINEAR alpha blit writes only its rect; the other filters write the whole target, unless the image misses it, when
        // the fill draws nothing (r46 46063: a skewed CUBIC copy of an Invert on the target clears all of it natively;
        // 46103, 46481, 46096 and 46373: NEAREST, HIGH_QUALITY_CUBIC and ANISOTROPIC copies hundreds of pixels past the
        // target change nothing). The other modes see the output transparent everywhere else.
        // ponytail: whether the image misses the target is read from the LINEAR blit's rect (the image grown by half a
        // texel); the transform's own output rect differs at the edge texel.
        let [x0, y0, x1, y1] = if composite == 11 && (interp == 1 || rect[0] >= rect[2] || rect[1] >= rect[3]) { rect } else { [0, 0, tw as usize, th as usize] };
        for y in y0..y1 {
            inter.data[y * st + x0 * 4..y * st + x1 * 4].copy_from_slice(&dev[(y * tw as usize + x0) * 4..(y * tw as usize + x1) * 4]);
        }
        self.set_target_bitmap(saved);
        self.composite_over_target(&inter, if composite == 11 { 10 } else { composite }, None);
    }

    /// Record the realized effect output while recording a command list, else blit it now.
    #[allow(clippy::too_many_arguments)]
    fn place_effect_bitmap(&mut self, bmp: Bitmap, dest0: [f32; 2], offset: [f32; 2], interp: u32, composite: u32, finite: bool, pointwise: bool) {
        if self.recording.is_some() {
            let (state, dpi) = self.rec_env();
            self.record(RecCmd::DrawEffect { state, dpi, bitmap: Rc::new(bmp), dest0, offset, interp, composite, finite, pointwise });
            return;
        }
        self.blit_effect_bitmap(&bmp, dest0, offset, interp, composite, finite, pointwise);
    }

    /// A SOURCE_COPY-distributed Composite of a Flood and a bitmap drawn DEST_OVER, on an 8-bit target: native renders it
    /// in a float intermediate and stores it once. The Flood enters with its negative channels raised to 0 but its
    /// over-range ones kept, so an R of 2 stays saturated after the blend. The bitmap's CUBIC sample keeps its ringing
    /// below 0 and its LINEAR sample is the floored-Q8 bilinear in float, both straight into the DEST_OVER sum (r27 32893
    /// op 9: VM FP32 probes sc227 read native's sample; sc215/sc223 Δ8 → 1).
    fn distributed_float_copy(&mut self, draws: &[(Input, u32)], offset: [f32; 2], interp: u32) -> bool {
        let tr = self.get_transform();
        let unit = tr[..4] == [1.0, 0.0, 0.0, 1.0] && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0));
        let Some(t) = self.target_bitmap() else { return false };
        if !unit || crate::float::is_highp(t.desc.format) || draws.len() != 2 || interp == 0 { return false; }
        let (Input::Effect(e0), Input::Bitmap(bm)) = (&draws[0].0, &draws[1].0) else { return false };
        let flood = { let d = e0.0.borrow(); d.kind == Kind::Flood && d.inputs.is_empty() };
        if draws[1].1 != 1 || !flood || crate::float::is_highp(bm.format) { return false; }
        let (w, h) = (t.desc.width as i32, t.desc.height as i32);
        let mut acc = vec![e0.get_v4(0, [0.0, 0.0, 0.0, 1.0]).map(|c| c.max(0.0)); (w * h) as usize];
        let p = [offset[0] + tr[4], offset[1] + tr[5]];
        let texmap = self.image_texmap_pub(bm, offset, p);
        let fit = crate::warp::plane::warp_fit_affine(&texmap);
        let tex = crate::sampling::Texture { data: &bm.premul_bgra, width: bm.width, height: bm.height };
        let (bw, bh) = (bm.width as f32, bm.height as f32);
        let ex = [crate::sampling::Extend::Transparent; 2];
        let r = [(p[0] - 3.0).floor() as i32, (p[1] - 3.0).floor() as i32, (p[0] + bw + 3.0).ceil() as i32, (p[1] + bh + 3.0).ceil() as i32];
        for y in r[1].max(0)..r[3].min(h) { for x in r[0].max(0)..r[2].min(w) {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let u = [fit[0] * fx + (fit[2] * fy + fit[4]), fit[1] * fx + (fit[3] * fy + fit[5])];
            let [b, g, rr, a] = if interp == 1 {
                let q = |t: f32, n: f32| { let q = ((t * n - 0.5) * 256.0).floor() as i32; (q >> 8, q & 255) };
                let (qx, qy) = (q(u[0], bw), q(u[1], bh));
                core::array::from_fn(|ch| crate::sampling::norm_v128(tex.bilinear_v128(ex, ch, qx, qy)))
            } else {
                tex.sample_hqcubic_unclamped_in(ex, u, [u[0] * bw, u[1] * bh], [bm.width, bm.height])
            };
            let d = &mut acc[(y * w + x) as usize];
            let s = [rr, g, b, a];
            let ia = 1.0 - d[3];
            for k in 0..4 { d[k] += s[k] * ia; }
        }}
        let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }) else { return false };
        let st = buf.stride;
        for y in 0..h { for x in 0..w {
            let c = acc[(y * w + x) as usize];
            let i = y as usize * st + x as usize * 4;
            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
            buf.data[i..i + 4].copy_from_slice(&[q(c[2]), q(c[1]), q(c[0]), q(c[3])]);
        }}
        true
    }

    /// [`Self::blit_effect_bitmap`]'s ANISOTROPIC atlas: `bmp` (placed at DIP `dest0`, drawn at `offset`) copied into a
    /// transparent power-of-two texture (at least 512) at the request's top-left, and where to draw that texture.
    /// With an extent the atlas still lacks its resample band ([`aniso_band`]), to be read where the set has rendered, and
    /// the extent comes with the request's slot.
    fn aniso_effect_atlas(&self, bmp: &Bitmap, dest0: [f32; 2], offset: [f32; 2], interp: u32) -> Option<(Bitmap, [f32; 2], Option<([f32; 4], [i32; 2])>)> {
        let t = self.target_bitmap()?;
        let (tw, th) = (t.desc.width as i32, t.desc.height as i32);
        let tr = self.get_transform();
        let o = [offset[0] + tr[4], offset[1] + tr[5]];
        let b = [(dest0[0] - offset[0]) as i32, (dest0[1] - offset[1]) as i32];
        let (bw, bh) = (bmp.width as i32, bmp.height as i32);
        let c = self.draw_clip_px().map_or([0, 0, tw, th], |c| [c[0].max(0), c[1].max(0), c[2].min(tw), c[3].min(th)]);
        let near = |v: i32, o: f32| ((v as f32 + o - 0.5) + 0.5).floor() as i32;
        let far = |v: i32, o: f32| ((v as f32 + o + 0.5) - 0.5).ceil() as i32;
        let d = [c[0].max(near(b[0], o[0])), c[1].max(near(b[1], o[1])), c[2].min(far(b[0] + bw, o[0])), c[3].min(far(b[1] + bh, o[1]))];
        let lo = |v: i32, o: f32| (((v as f32 + 0.5 - o) - 1.0) + 0.5).floor() as i32;
        let hi = |v: i32, o: f32| (((v as f32 - 0.5 - o) + 1.0) - 0.5).ceil() as i32;
        if d[2] <= d[0] || d[3] <= d[1] { return None; }
        // The effect is realized over the request only: the part of `bmp` inside it, at its place in the atlas.
        let req = [lo(d[0], o[0]), lo(d[1], o[1]), hi(d[2], o[0]), hi(d[3], o[1])];
        let (x0, y0, x1, y1) = (req[0].max(b[0]), req[1].max(b[1]), req[2].min(b[0] + bw), req[3].min(b[1] + bh));
        if x1 <= x0 || y1 <= y0 { return None; }
        let n = [(req[2] - req[0]) as u32, (req[3] - req[1]) as u32].map(|v| v.next_power_of_two().max(512));
        if n[0] > 4096 || n[1] > 4096 { return None; }
        let mut px = vec![0u8; (n[0] * n[1] * 4) as usize];
        let row = (x1 - x0) as usize * 4;
        for y in y0..y1 {
            let s = ((y - b[1]) as usize * bw as usize + (x0 - b[0]) as usize) * 4;
            let dst = ((y - req[1]) as usize * n[0] as usize + (x0 - req[0]) as usize) * 4;
            px[dst..dst + row].copy_from_slice(&bmp.premul_bgra[s..s + row]);
        }
        // ANISOTROPIC renders the effect into the atlas of the set's second depth, clearing only its request there: past it
        // the texture holds what an earlier intermediate of the set, or the texture's earlier holder, left, which the
        // resample over the request grown a pixel right and down reads, and the draw shows that resample only (VM DDI and
        // atlas readback of r47 47812: an HQ brush's cells at (0, 0) of the texture the effect then takes, the resample's
        // 11x7 over the 10x6 request, its last row from the cells' row past the request).
        let mut extent = None;
        if interp == 4 && bmp.format == DXGI_FORMAT_B8G8R8A8_UNORM {
            let (rw, rh) = (req[2] - req[0], req[3] - req[1]);
            let set = crate::context::FRAME_SET.with(|f| f.borrow().clone());
            let slot = plan::book_at(2, rw, rh);
            if let Some(at) = slot {
                // The graph's own passes drew into the textures first.
                commit_pass_writes(2);
                extent = Some(([0.0, 0.0, (rw + 1) as f32, (rh + 1) as f32], at));
                let (w, own) = (n[0] as usize, Rc::new(px[..(rh as usize * n[0] as usize * 4).min(px.len())].to_vec()));
                set.borrow_mut().record(2, at, [rw, rh], Rc::new(move |x, y| {
                    let i = (y as usize * w + x as usize) * 4;
                    core::array::from_fn(|k| own[i + k] as f32 / 255.0)
                }));
            }
        }
        let atlas = Bitmap { width: n[0], height: n[1], premul_bgra: px, format: bmp.format, alpha: bmp.alpha, dpi: bmp.dpi };
        if let Some((e, at)) = extent {
            return Some((atlas, [req[0] as f32 + offset[0] - 1.0, req[1] as f32 + offset[1] - 1.0], Some((e.map(|v| v + 1.0), at))));
        }
        Some((atlas, [req[0] as f32 + offset[0], req[1] as f32 + offset[1]], None))
    }

    /// A 2D affine transform whose matrix, in device-pixel space, moves by whole pixels: Direct2D's 3D transform stage
    /// builds an offset graph for it, moving its input by the rounded translation without resampling (any interpolation
    /// but MULTI_SAMPLE_LINEAR; HIGH_QUALITY_CUBIC takes a Scale graph instead). "Whole" is within 1/512 above the
    /// truncated integer, a half rounding up. Drawn, it is its input drawn at the summed offset (VM probes: native
    /// renders the two byte for byte alike under NEAREST, LINEAR, CUBIC, HIGH_QUALITY_CUBIC and ANISOTROPIC draws; at
    /// 120 dpi a translation of 8 DIPs is 10 px but -2 is -2.5 px, so that one resamples). Returns the input and the
    /// offset, in DIPs, to draw it at. A bitmap input is only passed through at the context's DPI: an effect takes it at
    /// its pixel size, a bitmap draw at its own DPI.
    fn whole_pixel_offset(&self, effect: &Effect, offset: [f32; 2]) -> Option<(Input, [f32; 2])> {
        let d = effect.0.borrow();
        let m = match d.props.get(&2) { Some(Prop::M32(m)) if d.kind == Kind::Affine2D => *m, _ => return None };
        let (dpx, dpy) = self.get_dpi();
        // This draw's DIP-to-pixel scale; inside the device-pixel-space redraw the DPI reads 96 and `DIP_SCALE` holds it.
        let s = if self.get_unit_mode() == 1 { 1.0 } else { dpx / 96.0 };
        let k = s * DIP_SCALE.with(|v| v.get());
        let mode = effect.get_u32(0, 1);
        if matches!(mode, 3 | 5) || m[..4] != [1.0, 0.0, 0.0, 1.0] || dpx != dpy || IMAGE_CROP.with(|c| c.get()).is_some() || d.inputs.len() != 1 {
            return None;
        }
        // Native's pixel matrix is S(96/dpi)·M·S(dpi/96), the translation scaled by dpi/96.
        let t = [m[4] * k, m[5] * k];
        let whole = |v: f32| {
            let mut n = v as i32;
            if n as f32 - v == -0.5 { n += 1; }
            ((n as f32 - v).abs() < 1.0 / 512.0).then_some(n)
        };
        let round_sat = |v: f32| { let r = v.round_ties_even(); (if r - v == -0.5 { r + 1.0 } else { r }) as i32 };
        let (_, _) = (whole(t[0])?, whole(t[1])?);
        let dt = [round_sat(t[0]) as f32 / s, round_sat(t[1]) as f32 / s];
        let input = d.inputs[0].clone();
        if let Input::Bitmap(b) = &input {
            if self.get_unit_mode() == 0 && b.dpi != (dpx, dpy) { return None; }
        }
        Some((input, [offset[0] + dt[0], offset[1] + dt[1]]))
    }

    /// The device origin passed to `realize_rect_at`: for an identity world transform at 96 DPI the
    /// output is realized at the draw offset (the translation case); any other transform realizes at
    /// origin 0 (the resample families read the device transform themselves). Shared by the direct draw
    /// and the command-list recording so the realized pixels are identical.
    /// A LINEAR SOURCE_OVER DrawImage of `effect` (output rect `b`) at a fractional unit-scale position onto a float
    /// target, or onto an 8-bit one above 8bpc precision, as Direct2D draws it: the effect's f32 output over
    /// [`alphablt_request`]'s rect in a power-of-two atlas (at least 512), sampled by WARP's float alpha-blit iterator and
    /// blended source-over in float (as a byte, in integer, on an 8-bit target).
    /// `brush` is the image brush's request and its intermediate's atlas place as the planner laid them out.
    /// An ANISOTROPIC draw (`aniso`) resamples into a second intermediate at the effect's precision, which is then blitted,
    /// so its sample is stored there first (VM DDI of r30 42066's Shadow and a ColorMatrix at 16bpc float, 16bpc UNORM and
    /// 32bpc: the output's atlas resampled into another 512 texture of that format; only the half float shows the store).
    fn blit_float_fractional(&mut self, effect: &Effect, b: Rect, offset: [f32; 2], brush: Option<(Rect, [i32; 2])>, composite: u32, aniso: bool) {
        let plus = composite == 9;
        let Some(target) = self.target.as_ref() else { return };
        let (tw, th) = (target.desc.width, target.desc.height);
        let w = self.get_transform();
        let m = [1.0, 0.0, 0.0, 1.0, w[4], w[5]];
        let dest0 = [b.l as f32 + offset[0], b.t as f32 + offset[1]];
        let (rect, _) = alphablt_request(&m, dest0, [b.width(), b.height()], 0, [tw, th]);
        let (req, slot) = brush.unwrap_or_else(|| (self.fractional_request(b, self.effect_realize_origin(offset), 1), [0, 0]));
        if req.width() == 0 || req.height() == 0 {
            return;
        }
        let ae = [req.l as f32, req.t as f32];
        let hard_blur = { let d = effect.0.borrow(); d.kind == Kind::GaussianBlur } && effect.get_u32(2, 0) == 1;
        let origin = if hard_blur { [0.0; 2] } else { self.effect_realize_origin(offset) };
        // An 8bpc effect output sits in a UNORM8 atlas and the blit lerps its bytes in fixed point to value·128 (VM, r29:
        // a box shader over a bitmap drawn LINEAR at a fractional offset into a float target lands on 1/(255·128) steps).
        // Its last pass writes that atlas, not the float target, so it renders as into any 8-bit surface: a shader's
        // LINEAR tap truncates to the byte (VM: one uv·1.3 tap drawn at (4.004, 6.059), r29b 41069 640 px ±1 to 1).
        let eight = prec_rank(effect.out_precision()) == 1;
        let prev = DRAW_VIEWPORT.with(|v| v.replace(Some(req)));
        // Above 8bpc the atlas holds the output at the effect's precision (VM: a ColorMatrix at 16bpc float drawn LINEAR and
        // ANISOTROPIC at (46.92, -3.89), 99 and 85 px ±1 from the unstored values).
        let px = if eight { effect.realize_rect_f32_inner(req, origin) } else {
            let p = effect.out_precision();
            effect.realize_rect_f32(req, origin).into_iter().map(|c| quantize_to(p, c)).collect()
        };
        DRAW_VIEWPORT.with(|v| v.set(prev));
        // Device to atlas texel: the request's top-left draws at the world position of its effect-space origin, from
        // its place in the atlas.
        let at = [offset[0] + m[4], offset[1] + m[5]];
        let ts = crate::brush::invert(&[1.0, 0.0, 0.0, 1.0, (ae[0] + at[0]) - slot[0] as f32, (ae[1] + at[1]) - slot[1] as f32]);
        let (rw, rh) = (req.width() as i32, req.height() as i32);
        let size = [(rw + slot[0]) as u32, (rh + slot[1]) as u32].map(|v| v.next_power_of_two().max(512));
        let fetch = |x: i32, y: i32| {
            let (x, y) = (x - slot[0], y - slot[1]);
            if x < 0 || y < 0 || x >= rw || y >= rh { [0.0; 4] } else { px[(y * rw + x) as usize] }
        };
        let byte = |c: [f32; 4]| c.map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as i32);
        // Any other composite onto an 8-bit target blits into a composite intermediate at the effect's precision, which the
        // composite then writes back as bytes (VM DDI of r30 42680's σ0.5 blur at 16bpc drawn SOURCE_ATOP at (43.98, 12.1):
        // the Y pass's output resampled into a 16bpc intermediate, then that drawn onto the target under the composite).
        if !matches!(composite, 0 | 9) && self.target.as_ref().is_some_and(|t| !crate::float::is_highp(t.desc.format)) {
            let t = self.target.as_ref().unwrap();
            let (w, h, dpi, alpha) = (t.desc.width, t.desc.height, t.desc.dpi_x, t.desc.alpha_mode);
            let mut inter = crate::float::float_target(w, h, dpi, crate::abi::DXGI_FORMAT_R32G32B32A32_FLOAT, alpha);
            let p = effect.out_precision();
            {
                let mut ft = crate::float::FloatTarget::new(&mut inter);
                crate::sampling::alphablt_float_iter_floor(&ts, size, rect, h, |x, y, qx, qy| {
                    let c = crate::sampling::bilinear_f32((qx >> 8, qx & 255), (qy >> 8, qy & 255), fetch);
                    ft.blend_px(x, y, quantize_to(p, c), 64, crate::pixels::Blend::SourceOver);
                });
            }
            self.composite_float_inter_over_target(&inter, composite, None);
            return;
        }
        let Some(buf) = ({ self.flush_deferred(); self.target.as_mut() }) else { return };
        let target_h = buf.desc.height;
        if !crate::float::is_highp(buf.desc.format) {
            // An 8-bit target stores the float sample as a byte and blends it in integer, PLUS as a saturating add (VM g62: a
            // Sharpen drawn LINEAR PLUS at (14.55, 43.51) at precision 5, 12 px to 3).
            let (st, p) = (buf.stride, effect.out_precision());
            crate::sampling::alphablt_float_iter_floor(&ts, size, rect, target_h, |x, y, qx, qy| {
                let c = crate::sampling::bilinear_f32((qx >> 8, qx & 255), (qy >> 8, qy & 255), fetch);
                let c = if aniso { quantize_to(p, c) } else { c };
                if plus { crate::bitmap::add_premul_f(buf, y * st + x * 4, [c[2], c[1], c[0], c[3]]); } else { crate::bitmap::over_premul_f(buf, y * st + x * 4, [c[2], c[1], c[0], c[3]], 1.0); }
            });
            return;
        }
        let mut t = crate::float::FloatTarget::new(buf);
        crate::sampling::alphablt_float_iter_floor(&ts, size, rect, target_h, |x, y, qx, qy| {
            let c = if eight {
                let (x0, wx, y0, wy) = (qx >> 8, qx & 255, qy >> 8, qy & 255);
                let (c00, c10, c01, c11) = (byte(fetch(x0, y0)), byte(fetch(x0 + 1, y0)), byte(fetch(x0, y0 + 1)), byte(fetch(x0 + 1, y0 + 1)));
                // Each column's two texels to value·128 first (truncated), then across with a 16-bit high multiply.
                core::array::from_fn(|k| {
                    let l = ((c01[k] - c00[k]) * wy + (c00[k] << 8)) >> 1;
                    let r = ((c11[k] - c10[k]) * wy + (c10[k] << 8)) >> 1;
                    crate::sampling::norm_v128(l + ((((wx as i64) << 8) * (r - l) as i64) >> 16) as i32)
                })
            } else {
                crate::sampling::bilinear_f32((qx >> 8, qx & 255), (qy >> 8, qy & 255), fetch)
            };
            t.blend_px(x, y, c, 64, crate::pixels::Blend::SourceOver);
        });
    }

    /// What the image brush of a DrawImage at fractional device position `origin` asks of the effect's output `b`
    /// (NEAREST, LINEAR or CUBIC `interpolation`): the device rect the fill covers, the output moved by the origin and
    /// grown by the sampler's apron, rounded to the pixel centres it covers within the target and the pushed clips,
    /// then that rect's pixel centres mapped back and padded by the sampler's reach.
    /// A HIGH_QUALITY_CUBIC draw at a fractional position at unit scale: the cubic matrix transform's output over the
    /// shown part of its bounds (the output `b` grown by its 1.5-texel cubic reach and rounded) is the image brush's
    /// placement, and what that asks of the graph is its request (d2d1's matrix transform at CUBIC, reach 2: the whole
    /// bounds ask the output grown by 2).
    fn hq_fractional_request(&self, b: Rect, origin: [f32; 2]) -> ([i32; 4], Rect) {
        let out = self.fractional_device_rect(b, origin, 1.5);
        let near = |v: i32, o: f32| ((v as f32 + o - 1.5) + 0.5).floor() as i32;
        let far = |v: i32, o: f32| ((v as f32 + o + 1.5) - 0.5).ceil() as i32;
        let bounds = [near(b.l, origin[0]), near(b.t, origin[1]), far(b.r, origin[0]), far(b.b, origin[1])];
        let m = [1.0, 0.0, 0.0, 1.0, origin[0], origin[1]];
        let need = affine_need(m, [b.l, b.t, b.r, b.b], bounds, out, 2).map_or(Rect { l: 0, t: 0, r: 0, b: 0 }, |n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] });
        (out, need)
    }

    fn fractional_request(&self, b: Rect, origin: [f32; 2], interpolation: u32) -> Rect {
        let (apron, pad) = [(0.0, 0.53125), (0.5, 1.0), (1.5, 2.0)][interpolation.min(2) as usize];
        self.fractional_need(b, origin, apron, pad)
    }

    /// The output `b` moved by `origin`, grown by `apron` and rounded to the pixel centres it covers within the target and
    /// the pushed clips.
    fn fractional_device_rect(&self, b: Rect, origin: [f32; 2], apron: f32) -> [i32; 4] {
        let target = self.target_bitmap().map_or([0, 0], |t| [t.desc.width, t.desc.height]);
        let (tw, th) = (target[0] as i32, target[1] as i32);
        let c = self.draw_clip_px().map_or([0, 0, tw, th], |c| [c[0].max(0), c[1].max(0), c[2].min(tw), c[3].min(th)]);
        let near = |v: i32, o: f32| ((v as f32 + o - apron) + 0.5).floor() as i32;
        let far = |v: i32, o: f32| ((v as f32 + o + apron) - 0.5).ceil() as i32;
        [c[0].max(near(b.l, origin[0])), c[1].max(near(b.t, origin[1])), c[2].min(far(b.r, origin[0])), c[3].min(far(b.b, origin[1]))]
    }

    /// [`Self::fractional_device_rect`]'s need for a sampler of `pad` texels.
    fn fractional_need(&self, b: Rect, origin: [f32; 2], apron: f32, pad: f32) -> Rect {
        let d = self.fractional_device_rect(b, origin, apron);
        let lo = |v: i32, o: f32| (((v as f32 + 0.5 - o) - pad) + 0.5).floor() as i32;
        let hi = |v: i32, o: f32| (((v as f32 - 0.5 - o) + pad) - 0.5).ceil() as i32;
        Rect { l: lo(d[0], origin[0]), t: lo(d[1], origin[1]), r: hi(d[2], origin[0]), b: hi(d[3], origin[1]) }
    }

    fn effect_realize_origin(&self, offset: [f32; 2]) -> [f32; 2] {
        let tr = self.get_transform();
        if tr[..4] == [1.0, 0.0, 0.0, 1.0] && self.get_dpi() == (96.0, 96.0) {
            [offset[0] + tr[4], offset[1] + tr[5]]
        } else {
            [0.0; 2]
        }
    }

    /// Place an already-realized 8bpc effect output `bmp`, whose top-left is at DIP `dest0` (drawn at the
    /// DrawImage `offset`), under the **current** device transform with `interp`/`composite` (`finite`
    /// enables the magnify-transparent ramp). The placement shared by a direct `DrawImage(effect)` and its
    /// command-list replay — the replay sets the baked transform (shifted by the replay offset) before
    /// calling this, so the two are byte-identical. [G6]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn blit_effect_bitmap(&mut self, bmp: &Bitmap, dest0: [f32; 2], offset: [f32; 2], interp: u32, composite: u32, finite: bool, pointwise: bool) {
        // HIGH_QUALITY_CUBIC is Direct2D's 2D affine transform effect: it builds a Scale node only for a pure positive scale
        // at the origin or for an axis it must pre-scale, and draws any other placement through its matrix transform in
        // CUBIC (VM: r27 32654's Blend drawn HIGH_QUALITY_CUBIC and CUBIC at (41.02, 28.28), byte-identical under
        // MASK_INVERT and SOURCE_COPY).
        let hq = interp == 5;
        let interp = if interp == 5 && hq_draws_cubic(self.device_transform(), dest0) { 2 } else { interp };
        let tr = self.get_transform();
        // ponytail: minifying only; a magnifying LINEAR draw keeps the transparent-ramp path below, matched against its VM
        // oracles (19-effect-chain, 20-composite: 3500-4400 px ±2 through this blit).
        let scaled_linear = interp == 1 && finite && tr[..4] != [1.0, 0.0, 0.0, 1.0] && tr[1] == 0.0 && tr[2] == 0.0 && tr[0].abs() <= 1.0 && tr[3].abs() <= 1.0;
        if (tr[1] != 0.0 || tr[2] != 0.0 || scaled_linear) && bmp.width > 0 && bmp.height > 0 {
            // A rotating/skewing transform: native applies it inside the effect pipeline, resampling the
            // output with its affine-transform sampler into device space (fxrot-01..06; fuzz 7234), then
            // composites that as a unit.
            let (dpx, dpy) = self.get_dpi();
            let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
            let m = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
            let mat = [m[0], m[1], m[2], m[3], m[0] * dest0[0] + m[2] * dest0[1] + m[4], m[1] * dest0[0] + m[3] * dest0[1] + m[5]];
            // MULTI_SAMPLE_LINEAR SOURCE_OVER of a finite output is the rotated bitmap's MSL fill over the atlas it was drawn
            // into, a power of two whose texel (0, 0) is the draw's need corner ([`Self::msl_visible_need`]; VM: r46 46063's
            // Invert drawn so under five scales and rotations, the op-10 fill plane over 512 at that corner each time).
            if interp == 3 && composite == 0 && finite && !crate::float::is_highp(bmp.format) {
                let at = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                self.effect_atlas = true;
                let need = self.msl_visible_need(offset, [at[0], at[1], at[0] + bmp.width as i32, at[1] + bmp.height as i32]);
                self.prior_msl_effect_visible |= need.is_some();
                self.effect_frame = need.map(|n| [n.l - at[0], n.t - at[1]]);
                self.draw_image_placed(bmp, dest0, None, 3, 0, false);
                self.effect_atlas = false;
                self.effect_frame = None;
                return;
            }
            let kept = (interp == 5 && !finite && (tr[1] != 0.0 || tr[2] != 0.0) && IMAGE_CROP.with(|c| c.get()).is_none()).then(|| self.hq_effect_kept(offset)).flatten();
            let Some(saved) = self.take_target() else { return };
            let (tw, th) = (saved.desc.width, saved.desc.height);
            // A CUBIC resample reads the output from the 512 atlas it was rendered into, whose size normalizes the texcoords
            // (DDI: r27 32542's Composite inputs are copied into a 512 atlas slot that the skewed CUBIC draw then samples).
            // ponytail: CUBIC only (ANISOTROPIC's mip path takes no atlas input: r27 32223's Border drawn so is unchanged);
            // the slot's place in the atlas set is not modelled (the content at the atlas origin), which only matters at a
            // Q8 tie.
            let input = builtin::transform::Input::new(bmp, 0, 0);
            let input = if interp == 2 { input.in_atlas() } else { input };
            // ANISOTROPIC samples a finite output from its atlas too, a power-of-two texture holding it two texels in, its single
            // tap flooring its address there (VM DDI and atlas readbacks of r30 42148's sigma-2 Shadow drawn ANISOTROPIC under a
            // rotation at 72 dpi: the Shadow's last pass at (2, 2) of a 512 atlas, the draw's texels its floored bilinear,
            // 646 of 650 exact, the rest WARP's per-quad plane at a Q8 tie).
            let input = if interp == 4 && finite { input.in_atlas().with_texture_offset([-2, -2]) } else { input };
            // LINEAR is WARP's float alpha-blit iterator, as a skewed bitmap-brush fill (fxrot-03 traces:
            // no shader draw), over [`alphablt_request`]'s rect from the atlas at its request.
            let (rect, req) = alphablt_request(&m, dest0, [bmp.width, bmp.height], composite, [tw, th]);
            let origin = [req[0], req[1]];
            let mut hq_quad = false;
            let dev = if interp == 1 {
                let tex = crate::sampling::Texture { data: &bmp.premul_bgra, width: bmp.width, height: bmp.height };
                // Direct2D's DrawImage folds the offset into the world translation,
                // then places the atlas at its effect-space origin.
                let w = [offset[0] * m[0] + offset[1] * m[2] + m[4], offset[0] * m[1] + offset[1] * m[3] + m[5]];
                let ae = [origin[0] - offset[0], origin[1] - offset[1]].map(f32::round);
                let ts = crate::brush::invert(&[m[0], m[1], m[2], m[3], (ae[0] * m[0] + ae[1] * m[2]) + w[0], (ae[0] * m[1] + ae[1] * m[3]) + w[1]]);
                let shift = [dest0[0] - origin[0], dest0[1] - origin[1]].map(|v| v.round() as i32 * 256);
                let size = [bmp.width + 2, bmp.height + 2].map(|v| v.next_power_of_two().max(512));
                let mut px = vec![0u8; tw as usize * th as usize * 4];
                crate::sampling::alphablt_float_iter(&ts, size, rect, blit_target_height(composite, th), |x, y, qx, qy| {
                    let ex = [crate::sampling::Extend::Transparent; 2];
                    let c = if tr[1] == 0.0 && tr[2] == 0.0 { tex.sample_alphablt_q8_columns(ex, qx - shift[0], qy - shift[1]) } else { tex.sample_alphablt_q8(ex, qx - shift[0], qy - shift[1], false) };
                    let i = (y * tw as usize + x) * 4;
                    px[i..i + 4].copy_from_slice(&c.map(|v| v as u8));
                });
                px
            } else if let Some((need, slot, quad_at)) = self.skew_cubic.take().filter(|_| interp == 2) {
                hq_quad = hq;
                // Its intermediate holds the output at the slot, framed at the need's corner; the draw samples it through the
                // row of that frame over the 512 atlas, the atlas row's cubic as a brush's cells take it (VM DDI of r30 42717:
                // the extension op's row bit for bit this one).
                // DrawImage folds the offset into the world's translation (SetProduct with the offset's translation) before the
                // row is formed over the need's corner (VM DDI of r46 46927's op 20 drawn alone: the extension op's row
                // translation bit for bit only so; the offset on the corner left it 2 and 6 ulps off, 8 px ±1).
                let w = self.device_transform().map(|v| v as f32);
                let w = [w[0], w[1], w[2], w[3], (offset[0] * w[0] + w[2] * offset[1]) + w[4], (offset[0] * w[1] + w[3] * offset[1]) + w[5]];
                // At any DPI it is the redirected image brush's row ([`crate::context::redirected_image_row`]; r46 46063 at 120 dpi).
                // The draw runs in device pixels at 96 dpi by then; the DPI it left is the switch's scale.
                let dpi = DIP_OFFSET.with(|c| c.get()).map_or((96.0, 96.0), |(_, k)| (k[0] * 96.0, k[1] * 96.0));
                let row = crate::context::redirected_image_row(w, [need[0] as f32, need[1] as f32], 512.0, dpi);
                let origin = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                let at = [slot[0] + origin[0] - need[0], slot[1] + origin[1] - need[1]];
                // What the intermediate holds, for a later draw's taps past its own slot: the output over the need.
                let held = std::rc::Rc::new(bmp.clone());
                let (lo, size) = ([need[0] - origin[0], need[1] - origin[1]], [need[2] - need[0], need[3] - need[1]]);
                crate::context::FRAME_SET.with(|f| f.borrow().borrow_mut().record(if hq { 2 } else { 1 }, slot, size, std::rc::Rc::new(move |x, y| {
                    let (bx, by) = (lo[0] + x, lo[1] + y);
                    if bx < 0 || by < 0 || bx >= held.width as i32 || by >= held.height as i32 { return [0.0; 4]; }
                    let i = (by as usize * held.width as usize + bx as usize) * 4;
                    core::array::from_fn(|k| held.premul_bgra[i + k] as f32 / 255.0)
                })));
                let tex = crate::sampling::Texture { data: &bmp.premul_bgra, width: bmp.width, height: bmp.height };
                // HIGH_QUALITY_CUBIC's quad covers the target from its intermediate's origin, each vertex's texcoord the image's
                // matrix (the offset folded into its translation) through its adjugate, in the cells' frame.
                let quad = hq.then(|| {
                    let o = [offset[0] * m[0] + offset[1] * m[2] + m[4], offset[0] * m[1] + offset[1] * m[3] + m[5]];
                    ([m[0], m[1], m[2], m[3], o[0], o[1]], [0.0, 0.0, tw as f32, th as f32], [need[0] - slot[0], need[1] - slot[1]])
                });
                // Under a copy mode the CUBIC draw is the brush row's fill of the target, the six-triangle strips of a COPY rect
                // fill, each clipped to the viewport before its texcoord plane is set up, the vertex shader's row at each vertex
                // (VM DDI and INT3 trace of WARP's kernel on r46 46063's BOUNDED_SOURCE_COPY: the strips over 48x64 from y 0.0625
                // to 64.0625, a pixel's plane bit for bit the clipped triangle's, which the unit triangle's fit missed by 1e-7).
                // ponytail: the whole target, copy modes only; a clip's rect and the other modes' fills are unprobed (DEST_ATOP
                // keeps the unit triangle's fit: r46 46047 and r47 47415 move off native with the strips).
                let mut planes = vec![None; tw as usize * th as usize];
                if quad.is_none() && matches!(composite, 10 | 11) {
                    let tc = |x: f32, y: f32| [(x * row[0] + y * row[2]) + row[4], (x * row[1] + y * row[3]) + row[5]];
                    let full = [0, 0, tw as i32, th as i32];
                    crate::float::copy_rect_cover(full.map(|v| v as f32), full, [0, 0], tw as i64, th as i64, tc, |x, y, _, p| planes[y * tw as usize + x] = Some(p));
                }
                let mut px = vec![0u8; tw as usize * th as usize * 4];
                for y in 0..th as usize {
                    for x in 0..tw as usize {
                        let (u, phase) = match planes[y * tw as usize + x] {
                            Some(p) => {
                                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                                let u = [p[0] * fx + (p[2] * fy + p[4]), p[1] * fx + (p[3] * fy + p[5])];
                                (u, u.map(|v| v * 512.0))
                            }
                            None => crate::brush::cell_cubic_uv(&row, 512, quad.as_ref(), x as f32 + 0.5, y as f32 + 0.5, quad_at.map_or([0.0; 2], |q| [-q[0] as f32, -q[1] as f32])),
                        };
                        let s = tex.sample_hqcubic_unclamped_at([crate::sampling::Extend::Transparent; 2], u, phase, [512; 2], at, &|_, _| None);
                        let i = (y * tw as usize + x) * 4;
                        px[i..i + 4].copy_from_slice(&s.map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8));
                    }
                }
                px
            } else {
                // ANISOTROPIC draws the quad into the frame atlas, its slot the transform's output rect (its expanded quad's
                // bounds, left and top rounded, right and bottom ceiled less a half) cut to the target and the clip, and WARP
                // clips the quad to that atlas before it fits the texcoord planes (VM DDIs: r30 42546's rotated Crop drawn into
                // a 512 atlas at (0, 0), the rect's corner (31, 3) there, its left vertex 0.16 px past it, the kernel's
                // texcoords the clipped fan's planes bit for bit where the unclipped quad's were 4e-6 off; r30 42148's
                // Shadow at (19, 0) beside the Shadow's own passes, its left vertices clipped 19 px left of the target).
                // ponytail: the other filters keep the unclipped quad until a seed shows their pass.
                let m16 = [mat[0], mat[1], 0.0, 0.0, mat[2], mat[3], 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, mat[4], mat[5], 0.0, 1.0].map(f64::from);
                let vis = self.draw_clip_px().map_or([0, 0, tw as i32, th as i32], |c| [c[0].max(0), c[1].max(0), c[2].min(tw as i32), c[3].min(th as i32)]);
                let clip = (interp == 4 && finite).then(|| builtin::transform::projective_bounds(&input, m16, builtin::transform::Interp::Anisotropic, builtin::transform::Border::Soft)).flatten().map(|b| {
                    let b = [b[0].max(vis[0]), b[1].max(vis[1]), b[2].min(vis[2]), b[3].min(vis[3])];
                    let slot = crate::brush::hq_pass_slot(0, b[2] - b[0], b[3] - b[1]).unwrap_or([0; 2]);
                    let s = ((b[2] - b[0]).max(b[3] - b[1]).max(1) as u32).next_power_of_two().max(512) as f32;
                    let o = [(b[0] - slot[0]) as f32, (b[1] - slot[1]) as f32];
                    [o[0], o[1], o[0] + s, o[1] + s]
                });
                let at = clip.map_or([0.0; 2], |c| [-c[0], -c[1]]);
                // A HIGH_QUALITY_CUBIC draw through an image rectangle that prefilters nothing is the matrix transform's quad into an
                // intermediate over the rectangle's device bounds in the target, its texture the output over the transform's need
                // framed at the need's corner (VM DDI and trace of r46 46025's op 13: the need [-4, 5, 19, 25] of the 18x21 output,
                // the quad's 32x64 scissor).
                let crop_quad = hq && interp == 2 && finite && composite == 0;
                let crop_frame = crop_quad.then(|| IMAGE_CROP.with(|c| c.get())).flatten().and_then(|c| {
                    let q = [[c[0], c[1]], [c[2], c[1]], [c[0], c[3]], [c[2], c[3]]].map(|p| [(p[0] * mat[0] + p[1] * mat[2]) + mat[4], (p[0] * mat[1] + p[1] * mat[3]) + mat[5]]);
                    let lo = |k: usize| q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
                    let hi = |k: usize, n: u32| (q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32).min(n as i32);
                    let req = [lo(0), lo(1), hi(0, tw), hi(1, th)];
                    let o = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                    let b = Rect { l: o[0], t: o[1], r: o[0] + bmp.width as i32, b: o[1] + bmp.height as i32 };
                    (req[0] < req[2] && req[1] < req[3]).then(|| Self::matrix_need_poly(mat, b, req)).flatten().map(|n| [n[0], n[1]])
                });
                if crop_frame.is_some() {
                    let precision = if self.buffer_precision == 0 { 1 } else { self.buffer_precision };
                    let at = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                    return self.composite_device_blit(saved, &crate::context::hq_rotated_image_framed(bmp, at, mat, tw, th, precision, crop_frame).premul_bgra, rect, interp, composite, true);
                }
                if interp == 5 && (finite || kept.is_some()) {
                    // HIGH_QUALITY_CUBIC is the 2D affine transform's: each shrinking column prefiltered, then the cubic
                    // placement, as a bitmap's DrawImage (VM probe of a Saturation of r46 46290's bitmap under its skew, which
                    // shrinks one column: 334 px to 18, each a unit off). ponytail: a finite output only; an unbounded one
                    // keeps the plain HQ resample (r47 47355's Affine2D of a Flood: its clip-sized realization's edges fold in).
                    // Its prescale grid is the effect's own pixels, the offset folded into the matrix (VM DDI of r46 46290's
                    // 3D transform drawn so under diag(0.53, 7.57): the output over effect [-3, 22) prescaled over [-3, 14)).
                    let precision = if self.buffer_precision == 0 { 1 } else { self.buffer_precision };
                    let at = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                    let m_eff = [m[0], m[1], m[2], m[3], m[0] * offset[0] + m[2] * offset[1] + m[4], m[1] * offset[0] + m[3] * offset[1] + m[5]];
                    // Composited through an intermediate (any mode but SOURCE_OVER), the cubic quad is drawn into it, clipped there
                    // as a bitmap's is (VM DDI of r46 46290's SOURCE_COPY draw: the quad over the prescaled output's rect grown by
                    // 1.5, its vertices and cb0 bit for bit, into an atlas framed at the target's origin, then copied).
                    let through = composite != 0 && kept.is_none();
                    return self.composite_device_blit(saved, &crate::context::hq_rotated_image(bmp, at, m_eff, tw, th, precision, false, false, through, [0; 2], kept.map(|k| k.0)).premul_bgra, rect, interp, composite, true);
                }
                // The finite high-quality draw places the effect-space request in a 512 atlas. Its
                // vertex attributes use that request's corner; the shader obtains the cubic phase
                // directly from the pixel position and the inverse image matrix.
                let frame = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                let b = Rect { l: frame[0], t: frame[1], r: frame[0].saturating_add(bmp.width as i32), b: frame[1].saturating_add(bmp.height as i32) };
                let need = if self.prior_msl_effect_visible && hq && interp == 2 && finite && composite == 0 && clip.is_none() && tw <= 512 && th <= 512 {
                    self.cubic_matrix_need(b, offset, [tw, th]).map(|n| [n[0].max(b.l.saturating_sub(1)), n[1].max(b.t.saturating_sub(1)), n[2].min(b.r.saturating_add(1)), n[3].min(b.b.saturating_add(1))])
                        .filter(|n| n[0] < n[2] && n[1] < n[3])
                } else { None };
                let source = need.map(|n| builtin::transform::Input::new(bmp, frame[0], frame[1]).in_atlas()
                    .with_texture_offset([n[0].saturating_sub(frame[0]), n[1].saturating_sub(frame[1]).saturating_sub(1)])
                    .with_cubic_phase_pixel());
                let eval = if let Some(source) = source.as_ref() {
                    let shifted = [mat[0], mat[1], mat[2], mat[3],
                        mat[2].mul_add(offset[1], mat[0] * offset[0] + m[4]),
                        mat[1].mul_add(offset[0], mat[3] * offset[1] + m[5])];
                    builtin::transform::affine_at_atlas(source, shifted, builtin::transform::Interp::from_mode(interp), builtin::transform::Border::Soft, [0.0, 0.0])
                } else { builtin::transform::affine_at_clip(&input, mat, builtin::transform::Interp::from_mode(interp), builtin::transform::Border::Soft, at, false, clip) };
                builtin::transform::to_bitmap(tw, th, 0.0, 0.0, eval).premul_bgra
            };
            return self.composite_device_blit(saved, &dev, rect, interp, composite, matches!(interp, 0 | 1 | 5) || hq_quad);
        }
        // At unit device scale a finite LINEAR or CUBIC point-wise output is native's DrawImage of the
        // realized bitmap (r5 5077: ColorMatrix(bitmap) at a fractional offset renders as DrawImage(bitmap)).
        // CUBIC addresses it in its atlas texture (r27 32199: a Crop at a fractional offset). MULTI_SAMPLE_LINEAR is
        // that DrawImage too, its taps reading transparent past the output (r27 32807: a Crop drawn SOURCE_COPY softens
        // its edge pixels). So is HIGH_QUALITY_CUBIC (r27 32654: a Blend output at a fractional offset, Δ24 as a
        // DrawBitmap, within the HQ DrawImage's own 2 this way). A filter (blur) graph places its fractional origin
        // inside its own passes instead, except that a CUBIC or HIGH_QUALITY_CUBIC draw still samples the atlas it rendered
        // into (VM probes of sigma-3 to 6 blurs and shadows drawn so at fractional offsets, under every composite and a
        // fractional world translation).
        let unit = tr[..4] == [1.0, 0.0, 0.0, 1.0] && (self.get_unit_mode() == 1 || self.get_dpi() == (96.0, 96.0));
        let frac = [dest0[0] + tr[4], dest0[1] + tr[5]].iter().any(|v| v.fract() != 0.0);
        // ANISOTROPIC within 1/32 px of a whole pixel is DrawImage's whole-pixel fast path too, the output drawn 1:1 at the
        // pixel it rounds to rather than resampled from an atlas (r27 32888: an ANISOTROPIC DEST_IN at device (0.0002,
        // 0.0002) leaves its opaque pixel's destination as it is; the atlas's floored Q8 address took 1/256 of each neighbour).
        let whole = crate::context::fast_whole(dest0[0] + tr[4]) && crate::context::fast_whole(dest0[1] + tr[5]);
        // An infinite output's passes render at whole effect pixels into an atlas (a power-of-two texture, at least 512, the
        // output at its origin), and a fractional CUBIC draw samples it there, flooring its address in that texture where the
        // output's own size would round it (VM DDI of r30 42240's sigma-0.5 blur of a MIRROR Border drawn at (8.99, 42.59):
        // the passes over effect (-10, -44) to (57, 23) at texel 0, then the resample).
        // HIGH_QUALITY_CUBIC samples it there too, a point-wise output included, when the graph renders a pass (VM DDI of
        // r30 42095's ColorMatrix of a CLAMP x WRAP Border drawn HQ through its image rectangle at a fractional offset: the
        // cells in a 512 atlas at (2, 2), then the HQ draw reading that texture; 1047 px ±2 as a DrawBitmap of the output;
        // its Border alone, straight over the bitmap, samples the bitmap: r27 32503).
        // CUBIC does as well (VM DDI of r30 42172's Border over an Affine2D: the transform, then the Border's cells into a 512
        // atlas; drawn CUBIC at (12.66, 9.23), 208 px ±1 resampled at its own size).
        let pass = RENDERS_PASS.with(|c| c.get());
        if !finite && unit && frac && (interp == 2 && (!pointwise || pass) || interp == 5) {
            self.effect_atlas = true;
            self.draw_image_placed(bmp, dest0, None, interp, composite, false);
            self.effect_atlas = false;
            return;
        }
        // A NEAREST draw of any finite output is DrawImage's too: the offset snapped to the pixel and the edges aliased by
        // the pixel centres, not a DrawBitmap's antialiased rect (VM: r30 42066's σ 0.5 Shadow drawn NEAREST at (8.62, 19.74)
        // leaves the column and row its fringe only touches untouched).
        if (matches!(interp, 1 | 2 | 3 | 5) || (interp == 4 && whole)) && finite && unit && (pointwise || interp == 3 || (matches!(interp, 2 | 5) && frac))
            || interp == 0 && finite && unit {
            // MULTI_SAMPLE_LINEAR samples the output in its atlas too, a power-of-two texture whose Q8 address floors (VM JIT
            // of r30 42003's Opacity output drawn so at a fractional offset: the alpha blit's taps floor, 38 px ±1 to 0), a
            // filter's output included, which keeps no fractional origin in its passes for it as LINEAR does (VM: a σ 1 Shadow
            // and GaussianBlur drawn so at (44.58, 23.04), 125-255 px ±1 as a DrawBitmap of the output; r30 42571).
            self.effect_atlas = matches!(interp, 2 | 3) || (interp == 5 && !pointwise);
            self.effect_origin = (hq && (!pointwise || pass)).then(|| [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32]);
            self.draw_image_placed(bmp, dest0, None, interp, composite, false);
            self.effect_atlas = false;
            self.effect_origin = None;
            return;
        }
        // HIGH_QUALITY_CUBIC under a positive axis-aligned scale is DrawImage's 2D affine transform too, which prefilters each
        // shrinking column by its prescale factor before the cubic placement, not a DrawBitmap's Y-then-X prefilter (VM probes
        // of a Saturation of r46 46290's bitmap drawn so under x 0.53 by y 0.8, 1 and 7.57: 43-368 px to 0; a y shrink took
        // the same passes either way).
        if interp == 5 && finite && tr[1] == 0.0 && tr[2] == 0.0 && tr[0] > 0.0 && tr[3] > 0.0 && !unit {
            self.effect_atlas = !pointwise;
            self.effect_origin = (!pointwise).then(|| [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32]);
            self.draw_image_placed(bmp, dest0, None, interp, composite, false);
            self.effect_atlas = false;
            self.effect_origin = None;
            return;
        }
        // ANISOTROPIC at a fractional position samples the output from its atlas: a power-of-two (at least 512) texture
        // holding it at the image brush's request, the need of the device rect the output covers grown by ½ (DDI: a rotating
        // Affine2D's atlas starts at the need's top-left; the ANISOTROPIC draw reads that 512 texture).
        // A filter's output too (VM: r30 42066's σ 0.5 Shadow drawn so at (46.92, -3.89), 364 px ±1 as a DrawBitmap of it).
        // LINEAR samples a filter's output there as well when the draw keeps a fractional origin (VM DDI of r30 42420's σ 1
        // Shadow at 72 dpi drawn LINEAR at device (19.73, 21.23): the passes into a 512 atlas at (1, 1), the request's
        // top-left, then the alpha blit reading it; 24 px ±1 as a DrawBitmap of the output).
        // Off a batched composite an ANISOTROPIC draw of a graph that passes its bitmap through resamples the bitmap itself,
        // at its own size with a transparent border, into the image's rounded-out rect, which the composite then copies
        // (VM DDI of r30 42305's identity ColorMatrix of a 2x23 bitmap drawn DESTINATION_ATOP at (1.55, 56.49): the
        // anisotropic sampler over the 2x23 texture, BORDER addressing, into a 3x8 atlas at the image's corner, then the
        // point copy).
        let own_aniso = interp == 4 && composite != 0 && finite && unit && frac && PASSES_THROUGH.with(|c| c.get());
        let atlased = (matches!(interp, 1 | 4) && finite && unit && frac && !own_aniso).then(|| self.aniso_effect_atlas(bmp, dest0, offset, interp)).flatten();
        // Off SOURCE_OVER the band is read now; under it the draw is a root draw of the set ([`aniso_band`]).
        let defer = composite == 0 && !self.flushing && plan::batch_outermost() && self.recording.is_none();
        let atlased = atlased.map(|(a, d, e)| match e {
            Some((x, at)) if !defer => (aniso_band(a, at, [x[2] as i32 - 2, x[3] as i32 - 2], composite == 0), d, Some((x, None))),
            e => (a, d, e.map(|(x, at)| (x, Some(at)))),
        });
        let (bmp, dest0) = match &atlased { Some((a, d, _)) => (a, *d), None => (bmp, dest0) };
        let extent = atlased.as_ref().and_then(|a| a.2);
        let (w, h) = (bmp.width as f32, bmp.height as f32);
        let dest = [dest0[0], dest0[1], dest0[0] + w, dest0[1] + h];
        if composite == 0 {
            // Magnifying LINEAR DrawImage of a FINITE effect output: native's sampler reads TRANSPARENT
            // past the realized bitmap, so the content ramps to 0 a half-texel beyond the output extent
            // (wider than the bounds-transformed dest). Extend dest+source by ±0.5 texel (scale
            // preserved) and blit with a transparent border so that ramp renders — matched vs the 19ec
            // oracle. Only finite+magnifying+LINEAR: an INFINITE effect
            // extends its content past the clip, so Clamp is correct there, not transparent.
            let tr = self.get_transform();
            let sc = (tr[0] * tr[0] + tr[1] * tr[1]).sqrt();
            if interp == 1 && sc > 1.0 && finite {
                let (dpx, dpy) = self.get_dpi();
                let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
                let map = |x: f32, y: f32| [sx * (tr[0] * x + tr[2] * y + tr[4]), sy * (tr[1] * x + tr[3] * y + tr[5])];
                let e = 0.5f32;
                let (a, c) = (map(dest[0] - e, dest[1] - e), map(dest[2] + e, dest[3] + e));
                let dev = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
                if let Some(buf) = ({ self.flush_deferred(); &mut self.target }) {
                    crate::bitmap::draw_bitmap_transparent(buf, bmp, dev, [-e, -e, w + e, h + e]);
                }
            } else if let Some((e, at)) = extent {
                // The resample renders into a texture on the target's pixel grid, from the pixel holding the request's corner
                // (VM DDI of r46 46891's probe: the request's corner at y 45.86, the resample's rows 45 to 53).
                let (l, t) = ((dest0[0] + e[0]).floor(), (dest0[1] + e[1]).floor());
                let clip = [l, t, l + (e[2] - e[0]), t + (e[3] - e[1])];
                let draw = move |dc: &mut DeviceContext, bmp: &Bitmap| {
                    dc.push_axis_aligned_clip(clip, 1);
                    dc.draw_bitmap(bmp, dest, [0.0, 0.0, w, h], 1.0, interp);
                    dc.pop_axis_aligned_clip();
                };
                match at {
                    Some(at) => {
                        // It draws with its own state, not the flushing call's.
                        let (bmp, env) = (bmp.clone(), (self.state, self.dpi, self.buffer_precision));
                        self.deferred.push((clip, Box::new(move |dc: &mut DeviceContext| {
                            let saved = (dc.state, dc.dpi, dc.buffer_precision);
                            (dc.state, dc.dpi, dc.buffer_precision) = env;
                            draw(dc, &aniso_band(bmp, at, [e[2] as i32 - 2, e[3] as i32 - 2], true));
                            (dc.state, dc.dpi, dc.buffer_precision) = saved;
                        })));
                    }
                    None => draw(self, bmp),
                }
            } else if interp == 3 && !finite {
                // MULTI_SAMPLE_LINEAR samples an unbounded output in the atlas its graph rendered into, as it does a finite one
                // (above): a power-of-two texture whose Q8 address floors where the output's own size would round it (VM probes of
                // r46 46180's HARD perspective drawn alone so at 72 dpi, its device y offset swept in steps of 0.05: each offset
                // whose 1/256 snap rounds down 138-185 px off as a DrawBitmap of the output, every one exact so).
                self.effect_atlas = true;
                self.draw_image_placed(bmp, dest0, None, interp, composite, false);
                self.effect_atlas = false;
            } else {
                self.draw_bitmap(bmp, dest, [0.0, 0.0, w, h], 1.0, interp);
            }
            return;
        }
        // Non-SOURCE_OVER: realize the effect output into a transparent target-sized intermediate at
        // its device rect, then composite it over the target as a unit (native's DrawImage slow path,
        // the same `composite_over_target` the command-list/bitmap paths use). The device rect is the
        // DIP `dest` mapped through the device transform, exactly as `draw_bitmap` maps it.
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let tr = self.get_transform();
        let map = |x: f32, y: f32| [sx * ((tr[0] * x) + (tr[2] * y) + tr[4]), sy * ((tr[1] * x) + (tr[3] * y) + tr[5])];
        let a = map(dest[0], dest[1]);
        let c = map(dest[2], dest[3]);
        let dev = [a[0].min(c[0]), a[1].min(c[1]), a[0].max(c[0]), a[1].max(c[1])];
        let Some(saved) = self.take_target() else { return };
        let mut inter = saved.clone();
        inter.data.fill(0);
        if bmp.width > 0 && bmp.height > 0 {
            // A float output reads as premultiplied BGRA8, clamped, as `draw_bitmap` presents it on the SOURCE_OVER
            // path (r27 32893: a Composite over an over-range Flood drawn SOURCE_COPY read its float bytes as texels).
            let bmp = if crate::float::is_highp(bmp.format) { std::borrow::Cow::Owned(float_input_to_bgra8(bmp)) } else { std::borrow::Cow::Borrowed(bmp) };
            // Under a scaling or rotating transform an infinite output renders into a power-of-two atlas (at least 512) at its
            // request's corner, which a CUBIC draw samples, its Q8 address flooring there where the output's own size would
            // round it (VM DDI and atlas readbacks of r30 42513's CUBIC DESTINATION_OUT draw of an HIGH_QUALITY_CUBIC Affine2D
            // under a 1.63 x 0.73 scale: WARP's cubic fill of that atlas reproduces every pixel of the draw from the atlas).
            let atlased = interp == 2 && !finite && !unit && RENDERS_PASS.with(|c| c.get());
            let bmp = if atlased {
                let n = [bmp.width, bmp.height].map(|v| v.next_power_of_two().max(512));
                let mut px = vec![0u8; (n[0] * n[1] * 4) as usize];
                let row = bmp.width as usize * 4;
                for y in 0..bmp.height as usize { px[y * n[0] as usize * 4..y * n[0] as usize * 4 + row].copy_from_slice(&bmp.premul_bgra[y * row..y * row + row]); }
                std::borrow::Cow::Owned(Bitmap { width: n[0], height: n[1], premul_bgra: px, ..(*bmp).clone() })
            } else { bmp };
            if own_aniso && !crate::float::is_highp(inter.desc.format) {
                let tex = crate::sampling::Texture { data: &bmp.premul_bgra, width: bmp.width, height: bmp.height };
                let (iw, ih) = (inter.desc.width as i32, inter.desc.height as i32);
                let (x0, y0) = ((dev[0].floor() as i32).max(0), (dev[1].floor() as i32).max(0));
                let (x1, y1) = ((dev[2].ceil() as i32).min(iw), (dev[3].ceil() as i32).min(ih));
                for y in y0..y1 {
                    for x in x0..x1 {
                        let uv = [((x as f32 + 0.5) - dev[0]) / w, ((y as f32 + 0.5) - dev[1]) / h];
                        let v = tex.anisotropic_v128_extend(uv, [1.0, 0.0], 1.0, [crate::sampling::Extend::Transparent; 2]);
                        let i = y as usize * inter.stride + x as usize * 4;
                        for k in 0..4 { inter.data[i + k] = (v[k] >> 7).clamp(0, 255) as u8; }
                    }
                }
            } else if hq && atlased && tr[0] > 0.0 && tr[3] > 0.0 {
                // HIGH_QUALITY_CUBIC drawn as CUBIC is Direct2D's transform pass: one quad over the target within the clip,
                // its vertex shader taking each corner's texcoord through the adjugate of the output's matrix, WARP fitting
                // that plane, and its pixel shader phasing the taps by the interpolated position through the adjugate, in f32
                // (VM DDI of r46 46829: a 1e6x copy at 144 dpi, the adjugate's rows (1e6, 0, 0), (0, 1e6, 0) and
                // (8.5e12, -3.0e13, 1e12) bit for bit, the phase stepping every other row there; the copy takes the slot).
                // The matrix folds the offset in DIPs through the DPI-scaled world, as Direct2D does: the pixel offset's
                // products round elsewhere (29727362 against its 29727364).
                // ponytail: the slot is taken at the frame atlas's origin and the quad at the target's frame.
                let wd = self.device_transform().map(|v| v as f32);
                let (o, s) = DIP_OFFSET.with(|c| c.get()).unwrap_or((offset, [1.0; 2]));
                let m_out = [wd[0], wd[1], wd[2], wd[3], (o[0] * (wd[0] * s[0]) + o[1] * (wd[2] * s[0])) + wd[4], (o[0] * (wd[1] * s[1]) + o[1] * (wd[3] * s[1])) + wd[5]];
                let at = [(dest0[0] - offset[0]).round() as i32, (dest0[1] - offset[1]).round() as i32];
                let (tw, th) = (inter.desc.width as i32, inter.desc.height as i32);
                let q = self.draw_clip_px().map_or([0, 0, tw, th], |c| [c[0].max(0), c[1].max(0), c[2].min(tw), c[3].min(th)]);
                let quad = q.map(|v| v as f32);
                let phys = [quad[0], quad[1]];
                let det = m_out[0] * m_out[3] - m_out[1] * m_out[2];
                let tex = crate::sampling::Texture { data: &bmp.premul_bgra, width: bmp.width, height: bmp.height };
                for y in q[1]..q[3] {
                    for x in q[0]..q[2] {
                        let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                        let planes = crate::brush::bitmap_quad_at(&m_out, [bmp.width, bmp.height], at, quad, fx, fy, phys);
                        let uv = planes.map(|a| a[0] * (fx - phys[0]) + (a[1] * (fy - phys[1]) + a[2]));
                        let p = crate::brush::quad_pos_at(quad, fx, fy, phys);
                        let phase = [(m_out[3] * p[0] + -m_out[2] * p[1] + (m_out[2] * m_out[5] - m_out[3] * m_out[4])) / det,
                            (-m_out[1] * p[0] + m_out[0] * p[1] + (m_out[1] * m_out[4] - m_out[0] * m_out[5])) / det];
                        let v = tex.sample_hqcubic_at([crate::sampling::Extend::Clamp; 2], uv, phase);
                        let i = y as usize * inter.stride + x as usize * 4;
                        for k in 0..4 { inter.data[i + k] = (v[k] * 255.0).round_ties_even() as u8; }
                    }
                }
            } else {
                crate::bitmap::draw_bitmap(&mut inter, &bmp, dev, [0.0, 0.0, w, h], 1.0, interp);
            }
        }
        self.set_target_bitmap(saved);
        // DrawImage of an effect carries no imageRectangle, so BOUNDED_SOURCE_COPY(11) is unbounded ≡
        // SOURCE_COPY(10) — a whole-target composite that clears everything outside the effect output.
        let mode = if composite == 11 { 10 } else { composite };
        self.composite_over_target(&inter, mode, None);
    }

    /// The effect-DIP rect whose pixels can land inside the target: the target rectangle back-mapped
    /// through the inverse device transform, minus the draw `offset`. Bounds realization is clipped to
    /// this so an infinite-output effect fills only the visible region. `None` if no target is bound.
    /// The target's pixel centres mapped back through the device transform less `offset`, padded by `pad` texels and rounded
    /// out: what a resampling draw of `pad` reach asks of the effect (`None` without a target or under a singular transform).
    /// The need d2d1's matrix transform asks of a finite output `b` drawn CUBIC through the world transform at `offset`: the
    /// content grown by 1½ and mapped to device, its left and top rounded to nearest (ties up) and its right and bottom
    /// ceiled, cut to the target and the clips, its pixel centres mapped back and grown by the reach (VM DDI of r30 42717's
    /// skewed Shadow drawn CUBIC: the output's intermediate over (-32, -5)-(55, 7), its Y pass 31 texels in).
    fn cubic_matrix_need(&self, b: Rect, offset: [f32; 2], target: [u32; 2]) -> Option<[i32; 4]> {
        let tr = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let w = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
        let m = [w[0], w[1], w[2], w[3], offset[0] * w[0] + offset[1] * w[2] + w[4], offset[0] * w[1] + offset[1] * w[3] + w[5]];
        let g = [b.l as f32 - 1.5, b.t as f32 - 1.5, b.r as f32 + 1.5, b.b as f32 + 1.5];
        let q = [[g[0], g[1]], [g[2], g[1]], [g[0], g[3]], [g[2], g[3]]].map(|p| [p[0] * m[0] + p[1] * m[2] + m[4], p[0] * m[1] + p[1] * m[3] + m[5]]);
        let round_sat = |v: f32| { let r = v.round_ties_even(); if r - v == -0.5 { r + 1.0 } else { r } };
        let lo = |k: usize| round_sat(q.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min)).max(0.0);
        let hi = |k: usize| q.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil().min(target[k] as f32);
        let mut out = [lo(0), lo(1), hi(0), hi(1)].map(|v| v as i32);
        if let Some(c) = self.draw_clip_px() {
            out = [out[0].max(c[0]), out[1].max(c[1]), out[2].min(c[2]), out[3].min(c[3])];
        }
        (out[0] < out[2] && out[1] < out[3]).then(|| crate::context::adjoint_need(m, out, 2)).filter(|n| n[0] != i32::MIN && n[2] != i32::MAX)
    }

    /// The need of a finite output's brush fill of the target under the world transform at `offset`: the target within the
    /// clips, its pixel edges mapped back through the draw's matrix (the offset folded into its translation), grown by the
    /// cubic's reach.
    fn brush_fill_need(&self, offset: [f32; 2]) -> Option<[i32; 4]> {
        let t = self.target_bitmap()?;
        let w = self.device_transform().map(|v| v as f32);
        let m = [w[0], w[1], w[2], w[3], (offset[0] * w[0] + w[2] * offset[1]) + w[4], (offset[0] * w[1] + w[3] * offset[1]) + w[5]];
        let mut out = [0, 0, t.desc.width as i32, t.desc.height as i32];
        if let Some(c) = self.draw_clip_px() {
            out = [out[0].max(c[0]), out[1].max(c[1]), out[2].min(c[2]), out[3].min(c[3])];
        }
        (out[0] < out[2] && out[1] < out[3]).then(|| crate::context::adjoint_need(m, out, 2))
            .filter(|n| n[0] != i32::MIN && n[2] != i32::MAX && n[0] < n[2] && n[1] < n[3])
    }

    /// d2d1's matrix transform need of output `b` drawn through `m` for the device rect `req`: the rect's pixel-centre inset
    /// clipped to the output's quad grown by the filter's 2-texel border, its points (the rect's corners in the quad, the
    /// quad's in the rect, the edges' crossings) mapped back, snapped to 1e-4, then the floor and ceiling grown by the
    /// CUBIC reach (VM trace of r46 46025's HQ crop: its transform's need [-4, 5, 19, 25] over the 18x21 output).
    /// [`Self::matrix_need_poly`] of an output rect given as `[l, t, r, b]`.
    pub(crate) fn matrix_need_poly_at(m: [f32; 6], b: [i32; 4], req: [i32; 4]) -> Option<[i32; 4]> {
        Self::matrix_need_poly(m, Rect { l: b[0], t: b[1], r: b[2], b: b[3] }, req)
    }

    fn matrix_need_poly(m: [f32; 6], b: Rect, req: [i32; 4]) -> Option<[i32; 4]> {
        let (e, reach) = (2.0f32, 2.0f32);
        let r = [req[0] as f32 + 0.5, req[1] as f32 + 0.5, req[2] as f32 - 0.5, req[3] as f32 - 0.5];
        let fwd = |x: f32, y: f32| [(x * m[0] + y * m[2]) + m[4], (x * m[1] + y * m[3]) + m[5]];
        let g = [b.l as f32 - e, b.t as f32 - e, b.r as f32 + e, b.b as f32 + e];
        let q = [fwd(g[0], g[1]), fwd(g[2], g[1]), fwd(g[2], g[3]), fwd(g[0], g[3])];
        let rc = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]];
        let cross = |a: [f32; 2], c: [f32; 2], p: [f32; 2]| (c[0] - a[0]) * (p[1] - a[1]) - (c[1] - a[1]) * (p[0] - a[0]);
        let in_quad = |p: [f32; 2]| { let s = [0, 1, 2, 3].map(|i| cross(q[i], q[(i + 1) % 4], p)); s.iter().all(|v| *v >= 0.0) || s.iter().all(|v| *v <= 0.0) };
        let in_rect = |p: [f32; 2]| p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3];
        let mut pts: Vec<[f32; 2]> = rc.iter().copied().filter(|p| in_quad(*p)).chain(q.iter().copied().filter(|p| in_rect(*p))).collect();
        for i in 0..4 {
            let (a, c) = (q[i], q[(i + 1) % 4]);
            for j in 0..4 {
                let (p0, p1) = (rc[j], rc[(j + 1) % 4]);
                let d = (c[0] - a[0]) * (p1[1] - p0[1]) - (c[1] - a[1]) * (p1[0] - p0[0]);
                if d == 0.0 { continue; }
                let s = ((p0[0] - a[0]) * (p1[1] - p0[1]) - (p0[1] - a[1]) * (p1[0] - p0[0])) / d;
                let u = ((p0[0] - a[0]) * (c[1] - a[1]) - (p0[1] - a[1]) * (c[0] - a[0])) / d;
                if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&u) { pts.push([a[0] + s * (c[0] - a[0]), a[1] + s * (c[1] - a[1])]); }
            }
        }
        if pts.len() < 3 { return None; }
        let inv = crate::brush::invert(&m);
        let back: Vec<[f32; 2]> = pts.iter().map(|p| [(p[0] * inv[0] + p[1] * inv[2]) + inv[4], (p[0] * inv[1] + p[1] * inv[3]) + inv[5]]).collect();
        let snap = |v: f32| { let r = v.round(); if (v - r).abs() < 1e-4 { r } else { v } };
        let lo = |k: usize| snap(back.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min)).floor() - reach;
        let hi = |k: usize| snap(back.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max)).ceil() + reach;
        let rs = |v: f32| { let r = v.round_ties_even(); (if r - v == -0.5 { r + 1.0 } else { r }) as i32 };
        Some([rs(lo(0)), rs(lo(1)), (hi(0) - 0.5).ceil() as i32, (hi(1) - 0.5).ceil() as i32])
    }

    /// The need Direct2D's matrix transform asks of an unbounded output drawn MULTI_SAMPLE_LINEAR through the world transform
    /// at `offset`: the target within the clips, its pixel edges mapped back, grown by one and rounded (VM DDI of r46 46047's
    /// Sharpen of a MIRROR x CLAMP Border drawn so under a skew at 192 dpi: its last pass over (-24, -315) to (-4, -301), where
    /// the pixel centres padded by 1 1/2 gave (-24, -316) to (-3, -301), and the inner passes framed at that corner, as a CUBIC
    /// draw's are at its need's: framed at the clip's, the unbounded inner passes left the need's first column empty).
    fn msl_matrix_need(&self, offset: [f32; 2]) -> Option<Rect> {
        let t = self.target_bitmap()?;
        let tr = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let w = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
        let m = [w[0], w[1], w[2], w[3], offset[0] * w[0] + offset[1] * w[2] + w[4], offset[0] * w[1] + offset[1] * w[3] + w[5]];
        let mut out = [0, 0, t.desc.width as i32, t.desc.height as i32];
        if let Some(c) = self.draw_clip_px() {
            out = [out[0].max(c[0]), out[1].max(c[1]), out[2].min(c[2]), out[3].min(c[3])];
        }
        (out[0] < out[2] && out[1] < out[3]).then(|| crate::context::adjoint_need(m, out, 3))
            .filter(|n| n[0] != i32::MIN && n[2] != i32::MAX && n[0] < n[2] && n[1] < n[3])
            .map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] })
    }

    /// What a HIGH_QUALITY_CUBIC draw that prefilters asks of an unbounded output drawn at `offset` ([`crate::context::hq_kept_need`]
    /// over the target within the draw's clip): the prescaled spans and the output's need.
    fn hq_effect_kept(&self, offset: [f32; 2]) -> Option<([i32; 4], [i32; 4])> {
        let buf = self.target_bitmap()?;
        let vis = self.draw_clip_px().map_or([0, 0, buf.desc.width as i32, buf.desc.height as i32], |c| [c[0].max(0), c[1].max(0), c[2].min(buf.desc.width as i32), c[3].min(buf.desc.height as i32)]);
        if vis[0] >= vis[2] || vis[1] >= vis[3] { return None; }
        let w = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let m = [sx * w[0], sy * w[1], sx * w[2], sy * w[3], sx * w[4], sy * w[5]];
        let m_eff = [m[0], m[1], m[2], m[3], m[0] * offset[0] + m[2] * offset[1] + m[4], m[1] * offset[0] + m[3] * offset[1] + m[5]];
        // ponytail: past the realize cap the draw keeps the plain HQ resample, as before; tile the need if a seed shows it.
        hq_prescale_factor(m_eff).iter().any(|s| *s < 1.0).then(|| crate::context::hq_kept_need(m_eff, vis)).flatten()
            .filter(|(_, n)| !beyond_realize_cap(Rect { l: n[0], t: n[1], r: n[2], b: n[3] }))
    }

    /// The need a MULTI_SAMPLE_LINEAR draw of the image rect `r` (image pixels, drawn at `offset`) asks under the device
    /// transform: `r` grown by half a texel, mapped to the target, rounded out to whole pixels and cut to the target and the
    /// pushed clips, then mapped back as [`crate::context::adjoint_need`] does (VM: the op-10 fill plane of an Invert of a 16x7
    /// bitmap drawn so under five scales and rotations, its atlas texel (0, 0) that need's corner each time; r46 46063).
    fn msl_visible_need(&self, offset: [f32; 2], r: [i32; 4]) -> Option<Rect> {
        let t = self.target_bitmap()?;
        let tr = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let w = [sx * tr[0], sy * tr[1], sx * tr[2], sy * tr[3], sx * tr[4], sy * tr[5]];
        let m = [w[0], w[1], w[2], w[3], offset[0] * w[0] + offset[1] * w[2] + w[4], offset[0] * w[1] + offset[1] * w[3] + w[5]];
        let map = |x: f32, y: f32| [x * m[0] + y * m[2] + m[4], x * m[1] + y * m[3] + m[5]];
        let (l, tp, rr, b) = (r[0] as f32 - 0.5, r[1] as f32 - 0.5, r[2] as f32 + 0.5, r[3] as f32 + 0.5);
        let c = [map(l, tp), map(rr, tp), map(l, b), map(rr, b)];
        let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min).floor();
        let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max).ceil();
        let mut out = [0, 0, t.desc.width as i32, t.desc.height as i32];
        if let Some(c) = self.draw_clip_px() {
            out = [out[0].max(c[0]), out[1].max(c[1]), out[2].min(c[2]), out[3].min(c[3])];
        }
        let clampi = |v: f32| v.clamp(i32::MIN as f32, i32::MAX as f32) as i32;
        let out = [out[0].max(clampi(lo(0))), out[1].max(clampi(lo(1))), out[2].min(clampi(hi(0))), out[3].min(clampi(hi(1)))];
        (out[0] < out[2] && out[1] < out[3]).then(|| crate::context::adjoint_need(m, out, 3))
            .filter(|n| n[0] != i32::MIN && n[2] != i32::MAX && n[0] < n[2] && n[1] < n[3])
            .map(|n| Rect { l: n[0], t: n[1], r: n[2], b: n[3] })
    }

    fn effect_target_need(&self, offset: [f32; 2], pad: f32) -> Option<Rect> {
        let buf = self.target_bitmap()?;
        let (tw, th) = (buf.desc.width as f32, buf.desc.height as f32);
        let w = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        let m = [sx * w[0], sy * w[1], sx * w[2], sy * w[3], sx * w[4], sy * w[5]];
        let det = m[0] * m[3] - m[1] * m[2];
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let inv = |x: f32, y: f32| [(m[3] * (x - m[4]) - m[2] * (y - m[5])) / det - offset[0], (-m[1] * (x - m[4]) + m[0] * (y - m[5])) / det - offset[1]];
        let c = [inv(0.5, 0.5), inv(tw - 0.5, 0.5), inv(0.5, th - 0.5), inv(tw - 0.5, th - 0.5)];
        let lo = |k: usize| c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = |k: usize| c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let r = [(lo(0) - pad).floor(), (lo(1) - pad).floor(), (hi(0) + pad).ceil(), (hi(1) + pad).ceil()];
        r.iter().all(|v| v.is_finite() && v.abs() < 1e8).then(|| Rect { l: r[0] as i32, t: r[1] as i32, r: r[2] as i32, b: r[3] as i32 })
    }

    fn effect_target_clip(&self, offset: [f32; 2]) -> Option<Rect> {
        let buf = self.target_bitmap()?;
        let (tw, th) = (buf.desc.width as f32, buf.desc.height as f32);
        let w = self.get_transform();
        let (dpx, dpy) = self.get_dpi();
        let (sx, sy) = if self.get_unit_mode() == 0 { (dpx / 96.0, dpy / 96.0) } else { (1.0, 1.0) };
        // device = DpiScale ∘ world, as [m11,m12,m21,m22,dx,dy]
        let m = [sx * w[0], sy * w[1], sx * w[2], sy * w[3], sx * w[4], sy * w[5]];
        let det = m[0] * m[3] - m[1] * m[2];
        if det == 0.0 {
            return Some(INF);
        }
        let inv = |x: f32, y: f32| {
            let ix = (m[3] * (x - m[4]) - m[2] * (y - m[5])) / det - offset[0];
            let iy = (-m[1] * (x - m[4]) + m[0] * (y - m[5])) / det - offset[1];
            [ix, iy]
        };
        let c = [inv(0.0, 0.0), inv(tw, 0.0), inv(0.0, th), inv(tw, th)];
        let minx = c.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let maxx = c.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let miny = c.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let maxy = c.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        Some(Rect { l: minx.floor() as i32, t: miny.floor() as i32, r: maxx.ceil() as i32, b: maxy.ceil() as i32 })
    }
}

#[cfg(test)]
mod float_input_tests {
    use super::*;
    use crate::bitmap::Bitmap;

    // A float (R32_FLOAT) input bitmap must decode to 8bpc premultiplied BGRA through `bitmap_texel`,
    // not be read as raw bytes — the filter/affine paths index it as BGRA8. In-range values round to
    // UNORM8; an HDR value (>1) clamps to 255 (the UNORM8 working-buffer ceiling).
    #[test]
    fn float_input_decodes_to_premul_bgra8() {
        // 2x1: texel0 in-range (R,G,B,A), texel1 HDR red (2.0) opaque.
        let px = [0.5f32, 0.25, 0.75, 1.0,  2.0, 0.0, 0.0, 1.0];
        let b = Bitmap::from_f32_rgba(2, 1, &px);
        let got = float_input_to_bgra8(&b);
        assert_eq!(got.format, DXGI_FORMAT_B8G8R8A8_UNORM);
        let q = |v: f32| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
        // texel0 stored BGRA = (B,G,R,A)
        assert_eq!(&got.premul_bgra[0..4], &[q(0.75), q(0.25), q(0.5), 255]);
        // texel1: R=2.0 clamps to 255, G=B=0
        assert_eq!(&got.premul_bgra[4..8], &[0, 0, 255, 255]);
    }

    // The fix must not touch an 8bpc leaf: realize_input returns it unchanged.
    #[test]
    fn bgra8_input_passes_through() {
        let b = Bitmap::from_straight_rgba(1, 1, &[10, 20, 30, 255]);
        let (out, ox, oy) = realize_input(&Input::Bitmap(std::rc::Rc::new(b.clone())));
        assert_eq!((ox, oy), (0, 0));
        assert_eq!(out.premul_bgra, b.premul_bgra);
    }
}

#[cfg(test)]
mod missing_input_guard_tests {
    use super::*;
    // Runs in node (not run_in_browser): the core is pure CPU, so this needs no web APIs, and node
    // exercises the same wasm32 panic=abort build without a headless browser.

    // G5: drawing an effect whose required input is unset must defer an error to EndDraw WITHOUT
    // panicking. draw_image_effect validates the graph (graph_valid) and latches E_INVALIDARG, as
    // native rejects a missing effect input. Panic-free by design — on wasm32 (panic=abort, the
    // browser target) an out-of-bounds index would kill the page, so this runs on native AND wasm.
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn missing_effect_input_latches_error_not_panic() {
        let mut dc = crate::context::DeviceContext::new(crate::resource::Domain { factory_id: 0, device_id: 0 });
        dc.set_target_bitmap(crate::context::bitmap_target(8, 8, 96.0));
        dc.begin_draw();
        let eff = dc.create_effect(CLSID_D2D1GaussianBlur).expect("create GaussianBlur");
        // No set_input: the GaussianBlur has no input 0, so the pull indexes an out-of-bounds input.
        dc.draw_image_effect(&eff, [0.0, 0.0], 1, 0); // must not panic out of the draw
        let (hr, _, _) = dc.end_draw();
        assert_eq!(hr, E_INVALIDARG, "missing effect input must latch E_INVALIDARG, not abort");
    }

    // The D2D1_ALPHA_MODE range enforcement in native's setter: an
    // AlphaMode SetValue outside {PREMULTIPLIED=1, STRAIGHT=2} is E_INVALIDARG, not clamped. The same
    // enum backs EdgeDetection (index 4) and Sepia (index 1). fuzz r15 EdgeDetection + r16 Sepia.
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn alpha_mode_enforce_sepia_and_edge_detection() {
        let dc = crate::context::DeviceContext::new(crate::resource::Domain { factory_id: 0, device_id: 0 });
        let sepia = dc.create_effect(CLSID_D2D1Sepia).expect("create Sepia");
        assert!(sepia.set_value(1, Prop::U32(1)).is_ok()); // PREMULTIPLIED
        assert!(sepia.set_value(1, Prop::U32(2)).is_ok()); // STRAIGHT
        assert_eq!(sepia.set_value(1, Prop::U32(0)), Err(E_INVALIDARG)); // UNKNOWN
        assert_eq!(sepia.set_value(1, Prop::U32(3)), Err(E_INVALIDARG)); // out of range
        let edge = dc.create_effect(CLSID_D2D1EdgeDetection).expect("create EdgeDetection");
        assert!(edge.set_value(4, Prop::U32(2)).is_ok());
        assert_eq!(edge.set_value(4, Prop::U32(0)), Err(E_INVALIDARG));
        // Every enum property: the top value takes, one past it rejects (r24 29663 Composite, 29357 3D transform).
        for (clsid, index, top) in [(CLSID_D2D1Composite, 0, 12), (CLSID_D2D13DTransform, 0, 4), (CLSID_D2D1Straighten, 2, 4), (CLSID_D2D1Blend, 0, 25)] {
            let e = dc.create_effect(clsid).expect("create");
            assert!(e.set_value(index, Prop::U32(top)).is_ok());
            assert_eq!(e.set_value(index, Prop::U32(top + 1)), Err(E_INVALIDARG));
        }
    }

    // The memoized `bounds()` ([perf]: the planner calls it on every node every draw) must drop on any
    // property/input change on the effect OR anything upstream of it — the global `BOUNDS_EPOCH` makes
    // one mutation invalidate every cached bounds, so a downstream memo can't survive an upstream edit.
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn bounds_memo_drops_on_property_and_upstream_change() {
        let dc = crate::context::DeviceContext::new(crate::resource::Domain { factory_id: 0, device_id: 0 });
        let bmp = Input::Bitmap(std::rc::Rc::new(Bitmap::from_straight_rgba(100, 100, &vec![255u8; 100 * 100 * 4])));

        // Direct: a Crop's bounds are `input ∩ rect`; changing the rect must re-measure, not return the memo.
        let crop = dc.create_effect(CLSID_D2D1Crop).expect("create Crop");
        crop.set_input(0, bmp.clone());
        crop.set_value(0, Prop::V4([0.0, 0.0, 50.0, 50.0])).unwrap();
        let tup = |r: Rect| (r.l, r.t, r.r, r.b);
        assert_eq!(tup(crop.bounds()), (0, 0, 50, 50));
        crop.set_value(0, Prop::V4([0.0, 0.0, 30.0, 30.0])).unwrap();
        assert_eq!(tup(crop.bounds()), (0, 0, 30, 30), "a property change must drop the bounds memo");

        // Upstream: an outer Crop (rect larger than its input) is 1:1 on an inner Crop; changing the INNER
        // rect must drop the OUTER memo too. A per-effect-local invalidation would leave the outer stale here.
        let inner = dc.create_effect(CLSID_D2D1Crop).expect("create inner Crop");
        inner.set_input(0, bmp.clone());
        inner.set_value(0, Prop::V4([0.0, 0.0, 40.0, 40.0])).unwrap();
        let outer = dc.create_effect(CLSID_D2D1Crop).expect("create outer Crop");
        outer.set_input(0, Input::Effect(inner.clone()));
        outer.set_value(0, Prop::V4([0.0, 0.0, 1000.0, 1000.0])).unwrap();
        assert_eq!(tup(outer.bounds()), (0, 0, 40, 40)); // caches outer + inner at this epoch
        inner.set_value(0, Prop::V4([0.0, 0.0, 20.0, 20.0])).unwrap(); // upstream edit bumps the global epoch
        assert_eq!(tup(outer.bounds()), (0, 0, 20, 20), "an upstream change must drop a downstream bounds memo");
    }
}

/// The rect `[l, t, r, b]` a rotated LINEAR image-brush fill over `crop` (DIPs, under device matrix `m`) asks of an
/// effect drawn at DIP `offset`, in effect pixels: the fill's device pixels (the crop's device bounds rounded out, within
/// the target) back-mapped at their centres, grown by the LINEAR footprint as the need rect rounds it (round-saturate
/// `min − 1`, `⌈max + ½⌉`). Its top-left is where the effect's output sits in the atlas the fill samples (sc106: six
/// crop positions; the uncropped request is [`alphablt_request`]'s).
/// The device pixels an image rectangle's fill `crop` (DIPs) covers under `m`: its bounds rounded out, within the target.
pub(crate) fn crop_device_rect(m: &[f32; 6], crop: [f32; 4], target: [u32; 2]) -> [i32; 4] {
    let cs = [[crop[0], crop[1]], [crop[2], crop[1]], [crop[0], crop[3]], [crop[2], crop[3]]].map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]);
    let ext = |k: usize, f: fn(f32, f32) -> f32, init: f32| cs.iter().map(|p| p[k]).fold(init, f);
    let px = |v: f32, n: u32| v.clamp(0.0, n as f32) as i32;
    [
        px(ext(0, f32::min, f32::INFINITY).floor(), target[0]),
        px(ext(1, f32::min, f32::INFINITY).floor(), target[1]),
        px(ext(0, f32::max, f32::NEG_INFINITY).ceil(), target[0]),
        px(ext(1, f32::max, f32::NEG_INFINITY).ceil(), target[1]),
    ]
}

/// `reach`: the brush sampler's, in effect pixels past the pixel centres mapped back ([`unbounded_need`]'s: ½ + 1/32 for
/// NEAREST, 1 for LINEAR, 2 for CUBIC).
pub(crate) fn crop_need(m: &[f32; 6], crop: [f32; 4], offset: [f32; 2], target: [u32; 2], reach: f32) -> [i32; 4] {
    let r = crop_device_rect(m, crop, target);
    let back = crate::brush::invert(m);
    let c = [[r[0], r[1]], [r[2] - 1, r[1]], [r[0], r[3] - 1], [r[2] - 1, r[3] - 1]].map(|[x, y]| {
        let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
        [back[0] * x + back[2] * y + back[4] - offset[0], back[1] * x + back[3] * y + back[5] - offset[1]]
    });
    let lo = |k: usize| (c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min) - reach + 0.5).floor() as i32;
    let hi = |k: usize| (c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max) + reach - 0.5).ceil() as i32;
    [lo(0), lo(1), hi(0), hi(1)]
}

/// [`crop_need`] for a MULTI_SAMPLE_LINEAR brush, whose taps spread over each pixel: the crop's device rect mapped back from
/// its corners rather than its pixel centres, a pixel wider each side, the low side rounded to nearest and the high side up
/// from a half, as an image brush's MULTI_SAMPLE_LINEAR need (VM DDI of r46 46585's Tile drawn so: its atlas from (51, -39)).
pub(crate) fn crop_need_corners(m: &[f32; 6], crop: [f32; 4], offset: [f32; 2], target: [u32; 2]) -> [i32; 4] {
    let r = crop_device_rect(m, crop, target);
    let back = crate::brush::invert(m);
    let c = [[r[0], r[1]], [r[2], r[1]], [r[0], r[3]], [r[2], r[3]]].map(|[x, y]| {
        let (x, y) = (x as f32, y as f32);
        [back[0] * x + back[2] * y + back[4] - offset[0], back[1] * x + back[3] * y + back[5] - offset[1]]
    });
    let lo = |k: usize| ((c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min) - 1.0) + 0.5).floor() as i32;
    let hi = |k: usize| ((c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max) + 1.0) - 0.5).ceil() as i32;
    [lo(0), lo(1), hi(0), hi(1)]
}

/// The height of the render target a rotated LINEAR effect draw's alpha blit writes, which sets its row bands
/// ([`crate::sampling::alphablt_band`]): the target itself under SOURCE_OVER, PLUS and the copies, which draw there
/// directly, and otherwise the slow path's atlas, a power of two at least 512 tall holding the target-sized intermediate
/// (VM: a rotated Border on a 64×256 target bands at 16 rows under DEST_OVER, SOURCE_IN, SOURCE_OUT, DEST_ATOP, XOR and
/// MASK_INVERT and at 8 under SOURCE_COPY and BOUNDED_SOURCE_COPY; on a 64×600 one at 32 under XOR and DEST_OVER).
/// ponytail: an intermediate past 1024 rows bands at no single height (a 64×1100 XOR draw); unmodelled.
fn blit_target_height(composite: u32, th: u32) -> u32 {
    if matches!(composite, 0 | 9 | 10 | 11) { th } else { th.next_power_of_two().max(512) }
}

/// Direct2D's placement of a rotated LINEAR effect composite: the output realized over `size` texels at DIP
/// `dest0` under the device matrix `m`, composited onto a `target`-sized surface with `composite`.
/// Returns the alpha-blit rect and the effect's request `[l, t, r, b]` (DIP; its atlas starts at the
/// top-left). The rect is the output's device bounds grown by the half-texel LINEAR footprint, each edge
/// rounded as WARP's blit setup does (24.8 truncation, then `(v + 127) >> 8`), clipped to the target:
/// (25, 0, 45, 14) on fxrot-03, (40, 0, 56, 15) and (18, 0, 38, 11) on two captures. A copy requests the
/// output grown a texel; otherwise the request is the back-mapped rect's pixel centres grown by the
/// LINEAR footprint as Direct2D's need-rect calculation rounds it (round-saturate `min − 1`, `⌈max + ½⌉`;
/// the upscale destinations of ten rotated-blur DDI captures, clipped and fractional offsets included).
fn alphablt_request(m: &[f32; 6], dest0: [f32; 2], size: [u32; 2], composite: u32, target: [u32; 2]) -> ([usize; 4], [f32; 4]) {
    let (l, t) = (dest0[0] - 0.5, dest0[1] - 0.5);
    let (r, b) = (dest0[0] + size[0] as f32 + 0.5, dest0[1] + size[1] as f32 + 0.5);
    let corners = [[l, t], [r, t], [l, b], [r, b]].map(|[x, y]| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]);
    let edge = |v: f32, n: u32| ((((v * 256.0) as i32).saturating_add(127) >> 8).clamp(0, n as i32)) as usize;
    let lo = |c: usize| edge(corners.iter().map(|p| p[c]).fold(f32::INFINITY, f32::min), target[c]);
    let hi = |c: usize| edge(corners.iter().map(|p| p[c]).fold(f32::NEG_INFINITY, f32::max), target[c]);
    let rect = [lo(0), lo(1), hi(0), hi(1)];
    if matches!(composite, 10 | 11) || rect[0] >= rect[2] || rect[1] >= rect[3] {
        let [x, y] = dest0;
        return (rect, [x - 1.0, y - 1.0, x + size[0] as f32 + 1.0, y + size[1] as f32 + 1.0]);
    }
    let back = crate::brush::invert(m);
    let c = [[rect[0], rect[1]], [rect[2] - 1, rect[1]], [rect[0], rect[3] - 1], [rect[2] - 1, rect[3] - 1]].map(|[x, y]| {
        let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
        [back[0] * x + back[2] * y + back[4], back[1] * x + back[3] * y + back[5]]
    });
    let lo = |k: usize| dest0[k] + (c.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min) - dest0[k] - 0.5).floor();
    let hi = |k: usize| dest0[k] + (c.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max) - dest0[k] + 0.5).ceil();
    (rect, [lo(0), lo(1), hi(0), hi(1)])
}

/// Native's HIGH_QUALITY_CUBIC 2D affine prescale, per matrix column. The column's length is measured between two
/// f32-translated points. It is clamped to [0.01, 1] and expressed as a power of 1/2 whose exponent snaps to the
/// nearest integer within 1e-5. A factor of 1 means no prescale (sc143: a 0.70710678 rotation gives exactly 1; 0.7071
/// prescales by 0.99999).
/// Whether a HIGH_QUALITY_CUBIC draw of an image placed at `at` under the device matrix `m` is the 2D affine transform
/// effect's CUBIC matrix transform alone: neither a pure positive scale at the origin (its Scale node) nor a placement it
/// pre-scales on an axis.
fn hq_draws_cubic(m: [f64; 6], at: [f32; 2]) -> bool {
    let (x, y) = (at[0] as f64, at[1] as f64);
    let a = [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32, (m[0] * x + m[2] * y + m[4]) as f32, (m[1] * x + m[3] * y + m[5]) as f32];
    let pure_scale = a[1] == 0.0 && a[2] == 0.0 && a[0] > 0.01 && a[3] > 0.01 && a[4] == 0.0 && a[5] == 0.0;
    !pure_scale && hq_prescale_factor(a) == [1.0; 2]
}

pub(crate) fn hq_prescale_factor(m: [f32; 6]) -> [f32; 2] {
    let [a, b, c, d, dx, dy] = m;
    let z = 0.0f32;
    let (y0, x0) = ((b * z + d * z) + dy, (a * z + c * z) + dx);
    let col0 = [x0 - ((c * z + a) + dx), y0 - ((d * z + b) + dy)];
    let col1 = [x0 - ((a * z + c) + dx), y0 - ((b * z + d) + dy)];
    [col0, col1].map(|[u, v]| {
        let s = (v * v + u * u).sqrt();
        let s = 1.0f32.min(s).max(f32::from_bits(0x3c23_d70a));
        let x = (crate::crt::system_crt::logf(s) as f64 / -core::f64::consts::LN_2) as f32;
        let r = x.round_ties_even();
        let n = if (x - r).abs() >= 1e-5 { x } else { r };
        crate::crt::system_crt::powf(0.5, n)
    })
}

/// The span `[lo, hi)` of d2d1's multistep scaler pass by `scale`: the input grown by the kernel's expansion less half a
/// texel and scaled, the low edge rounded half up and the high one ceiled less a half ([`hq_prescale_factor`]'s note in
/// the HIGH_QUALITY_CUBIC DrawImage's placement).
pub(crate) fn hq_scaler_span(lo: i32, hi: i32, scale: f32) -> (i32, i32) {
    if scale >= 1.0 { return (lo, hi); }
    let e = if scale > 0.5 { 4.0f32 } else { (2.0 / scale + 0.5).floor() } - 0.5;
    (builtin::filters::round_sat((lo as f32 - e) * scale), ((hi as f32 + e) * scale - 0.5).ceil() as i32)
}

/// The span `[lo, hi)` a HIGH_QUALITY_CUBIC prescale by `scale` realizes. Under a HARD border it is the Scale effect's own
/// rect, the pixels whose centres the scaled span holds (a prescale by 0.99999 keeps the input's span: sc143). Under a
/// SOFT border it grows by the downscale filter's 2-px reach.
pub(crate) fn hq_prescale_span(lo: i32, hi: i32, scale: f32, hard: bool) -> (i32, i32) {
    if hard {
        ((lo as f32 * scale - 0.5).ceil() as i32, (hi as f32 * scale - 0.5).ceil() as i32)
    } else {
        ((lo as f32 * scale - 2.0).floor() as i32, (hi as f32 * scale + 2.0).ceil() as i32)
    }
}

#[cfg(test)]
mod unbounded_need_tests {
    use super::unbounded_need;

    /// A ×1 matrix asks its unbounded input for its own output under LINEAR and NEAREST, a pixel more each side under CUBIC
    /// (the reach 2 comes off a centre, −1.5 rounding half up to −1), and nothing for a singular matrix.
    #[test]
    fn unit_scale_needs() {
        let id = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(unbounded_need(id, [0, 0, 128, 128], 1), Some([0, 0, 128, 128]));
        assert_eq!(unbounded_need(id, [0, 0, 128, 128], 0), Some([0, 0, 128, 128]));
        assert_eq!(unbounded_need(id, [0, 0, 128, 128], 2), Some([-1, -1, 129, 129]));
        assert_eq!(unbounded_need([2.0, 0.0, 0.0, 2.0, 10.0, 0.0], [0, 0, 64, 64], 1), Some([-6, -1, 28, 33]));
        assert_eq!(unbounded_need([0.0; 6], [0, 0, 8, 8], 1), None);
    }
}

