# Known gaps

This page lists where OpenD2D does not yet match Direct2D exactly, and what it does not implement
yet. Some methods fail on purpose because Direct2D fails in the same way; those are listed
separately under [deliberate native-matching rejections](api.md#deliberate-native-matching-rejections).

The test results are the real measure. All 8,352 hand-written test scenes that run match Direct2D
exactly (4 more are skipped). The fuzzer's pinned corpora hold 67,198 randomly generated scenes, and
9 of them still differ, so 99.99% match. All 9 are text, and every one is shown below.

## What the differences look like

Each row is one fuzz scene that still differs, named by its round and seed. The first two images are
the scene drawn by Direct2D on Windows and by OpenD2D in this release, cropped to the area where
they differ and enlarged. The third image is the difference between them, amplified 64 times so that
even a one-step change in a color channel shows up; black means the pixels are identical. The last
column counts the pixels that differ in the whole scene and gives the largest difference in any one
channel, out of 255.

### Text

| Test | What it draws | Direct2D | OpenD2D | Difference | Pixels that differ |
| --- | --- | --- | --- | --- | --- |
| fuzz r57, seed 65043 | Custom color glyph whose gradient layers are drawn through a cached outline at 120 DPI | <img src="showcase/gaps/r57-65043.direct2d.png" width="160"> | <img src="showcase/gaps/r57-65043.opend2d.png" width="160"> | <img src="showcase/gaps/r57-65043.diff.png" width="160"> | 18 (largest error 87/255) |
| fuzz r58, seed 67403 | Text with emoji drawn over a radial blend | <img src="showcase/gaps/r58-67403.direct2d.png" width="160"> | <img src="showcase/gaps/r58-67403.opend2d.png" width="160"> | <img src="showcase/gaps/r58-67403.diff.png" width="160"> | 76 (largest error 101/255) |
| fuzz r58, seed 67691 | Sheared color glyph run after an SVG glyph run at 132 DPI | <img src="showcase/gaps/r58-67691.direct2d.png" width="160"> | <img src="showcase/gaps/r58-67691.opend2d.png" width="160"> | <img src="showcase/gaps/r58-67691.diff.png" width="160"> | 4 (largest error 19/255) |
| fuzz r58, seed 67909 | Vertical text layout over linear and radial brushes at 150 DPI | <img src="showcase/gaps/r58-67909.direct2d.png" width="160"> | <img src="showcase/gaps/r58-67909.opend2d.png" width="160"> | <img src="showcase/gaps/r58-67909.diff.png" width="160"> | 112 (largest error 8/255) |
| fuzz r58, seed 67921 | Custom color glyph run at 200 DPI (one stem edge a step off) | <img src="showcase/gaps/r58-67921.direct2d.png" width="160"> | <img src="showcase/gaps/r58-67921.opend2d.png" width="160"> | <img src="showcase/gaps/r58-67921.diff.png" width="160"> | 42 (largest error 1/255) |
| fuzz r58, seed 68121 | Arabic layout with a bitmap brush and underline at 192 DPI | <img src="showcase/gaps/r58-68121.direct2d.png" width="160"> | <img src="showcase/gaps/r58-68121.opend2d.png" width="160"> | <img src="showcase/gaps/r58-68121.diff.png" width="160"> | 4 (largest error 1/255) |
| fuzz r58, seed 68330 | Georgia glyph run with a bitmap brush after a Thai layout | <img src="showcase/gaps/r58-68330.direct2d.png" width="160"> | <img src="showcase/gaps/r58-68330.opend2d.png" width="160"> | <img src="showcase/gaps/r58-68330.diff.png" width="160"> | 2 (largest error 1/255) |
| fuzz r58, seed 68523 | Segoe UI Symbol text with a bitmap brush and underline at 120 DPI | <img src="showcase/gaps/r58-68523.direct2d.png" width="160"> | <img src="showcase/gaps/r58-68523.opend2d.png" width="160"> | <img src="showcase/gaps/r58-68523.diff.png" width="160"> | 2 (largest error 1/255) |
| fuzz r58, seed 68580 | Times layout with formatting ranges and an inline object at 192 DPI | <img src="showcase/gaps/r58-68580.direct2d.png" width="160"> | <img src="showcase/gaps/r58-68580.opend2d.png" width="160"> | <img src="showcase/gaps/r58-68580.diff.png" width="160"> | 2 (largest error 3/255) |

### Bitmaps, effects and geometry

None. Every random non-text scene in the pinned corpora matches Direct2D exactly.

### Reproducing a row

The scene generator is in this repository, so any row can be rebuilt from its seed:
`cargo run --release --manifest-path harness/Cargo.toml --bin fuzz-gen -- OUT 1 SEED` writes the
scene to OUT. Draw it on Windows with `d2d-ref.exe` and compare the result with OpenD2D's, as
[tools/fuzz/README.md](../tools/fuzz/README.md) describes. The Windows captures used for these rows
are kept privately.

## Text

Text matches Direct2D on all of the hand-written test scenes, and on all but 9 of the 25,000 random
text scenes in fuzz text rounds 25, 43 to 45 and 48 to 58. Those 9 are the text rows above: one from
round 57 and eight from round 58. Most are a few pixels off by one or two steps in a color channel.

Each new round of 2,000 random text scenes still starts with a few differences, which are then fixed
one by one: round 57 began with 12 (0.6%) and round 58 with 8 (0.4%). So text that combines features
in a way no round has covered yet can still differ, usually by a few pixels.

Thai line breaking needs a word dictionary that OpenD2D cannot ship, so it is off by default. On
Linux, macOS and FreeBSD, font fallback assumes the Windows font family names.

## Bitmaps, effects and float targets

All 64 built-in effects are implemented, and every random non-text scene in the pinned corpora
matches, including directional blur, emboss and lighting chains, 3D perspective transforms, ink drawn
with an image brush, realized geometry, and draws that depend on how Direct2D packs intermediate
images into its shared texture atlas.

Rendering into high-precision float targets (the R16 and R32 formats) is covered by 892 test scenes,
and all of them match. Reading a target back works for float targets too, keeping the target's own
8- or 16-byte pixel format, as it does for ordinary BGRA and RGBA targets. That includes the usual
offscreen pattern: render into a bitmap created with D2D1_BITMAP_OPTIONS_TARGET, copy it
into a staging bitmap created with CPU_READ and CANNOT_DRAW, then map the staging bitmap.

## Path geometry

ID2D1PathGeometry1::ComputePointAndSegmentAtLength matches Direct2D for lines, quadratic and cubic
curves. Arcs don't match yet: Direct2D splits them into a different number of segments.

## Partly implemented

GDI metafile playback (DrawGdiMetafile) handles only basic records, because Direct2D passes full EMF
playback to a separate Windows component that OpenD2D doesn't reproduce yet. Printing through
ID2D1PrintControl produces whole-page raster output rather than vector content. DXGI surfaces and
image sources are single-plane BGRA, without multi-plane YUV. ID2D1Geometry::Widen matches Direct2D
for rectangles and for strokes with flat caps and miter or bevel joins, but not yet for round joins,
round caps or square caps.

## Methods that need Windows

Some methods need an operating system surface (a window, a DXGI surface, a GDI device context or an
XPS print job), so they only work on Windows and under Wine: CreateHwndRenderTarget,
CreateDxgiSurfaceRenderTarget, CreateDCRenderTarget, CreatePrintControl,
CreateBitmapFromDxgiSurface and CreateImageSourceFromDxgi. The Linux, macOS and FreeBSD libraries
return E_NOTIMPL for them.

## The Linux, macOS and FreeBSD libraries

OpenD2D builds the same COM implementation for every platform. On Linux, macOS and FreeBSD,
libd2d1, libdwrite and libwindowscodecs offer the same interfaces as the Windows DLLs, including
text, effects and WIC, and nothing from Microsoft is needed. The only methods missing there are the
ones that need a window, a GDI device context, a DXGI surface or a printer, listed above.

## Platform builds

`scripts/package.sh` builds and checks every target the local toolchain can link. On the current
build machine that is x86_64-pc-windows-gnu and x86_64-unknown-linux-gnu, plus the renderer for
wasm32. The other targets (32-bit and ARM Windows, ARM Linux, macOS and FreeBSD) compile with cargo
check, but need their own linker or SDK to produce a library. Output is already proven identical on
every target the build machine can run, with `scripts/conformance.sh parity`.

## Not covered

The GPU backend (`crates/d2d-wgpu`) and the translation of custom pixel and compute shaders
(`crates/d2d-shader`) are experimental. The CPU renderer is the reference, and the parity results
above apply to it only.
