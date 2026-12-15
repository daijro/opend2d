# Known gaps

This page lists where OpenD2D does not yet match Direct2D exactly, and what it does not implement
yet. Some methods fail on purpose because Direct2D fails in the same way; those are listed
separately under [deliberate native-matching rejections](api.md#deliberate-native-matching-rejections).

The test results are the real measure. All 8,291 hand-written test scenes that run match Direct2D
exactly (4 more are skipped). The fuzzer's pinned corpora hold 63,198 randomly generated scenes, and
28 of them still differ, so 99.96% match. Every one of those 28 is shown below.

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
| fuzz r53, seed 57139 | Color glyph under a vertical mirror, inside a clip (one gradient pixel on a filtering tie) | <img src="showcase/gaps/r53-57139.direct2d.png" width="160"> | <img src="showcase/gaps/r53-57139.opend2d.png" width="160"> | <img src="showcase/gaps/r53-57139.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r55, seed 61253 | Joined family emoji drawn 0.63 DIP tall (a color layer smaller than half a pixel) | <img src="showcase/gaps/r55-61253.direct2d.png" width="160"> | <img src="showcase/gaps/r55-61253.opend2d.png" width="160"> | <img src="showcase/gaps/r55-61253.diff.png" width="160"> | 1 (largest error 9/255) |
| fuzz r55, seed 61308 | Color glyph under a vertical shear, blended over earlier drawing | <img src="showcase/gaps/r55-61308.direct2d.png" width="160"> | <img src="showcase/gaps/r55-61308.opend2d.png" width="160"> | <img src="showcase/gaps/r55-61308.diff.png" width="160"> | 17 (largest error 1/255) |
| fuzz r56, seed 63125 | Korean text in a layer at 120 DPI | <img src="showcase/gaps/r56-63125.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63125.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63125.diff.png" width="160"> | 3 (largest error 12/255) |
| fuzz r56, seed 63314 | Several layouts with fallback fonts, Arabic and emoji in a layer at 144 DPI | <img src="showcase/gaps/r56-63314.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63314.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63314.diff.png" width="160"> | 6 (largest error 1/255) |
| fuzz r56, seed 63512 | Color emoji with a radial gradient under a turn at 150 DPI (one gradient pixel on a tie) | <img src="showcase/gaps/r56-63512.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63512.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63512.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r56, seed 63586 | Vertical Malgun Gothic text at 144 DPI (glyph image placed one pixel to the side) | <img src="showcase/gaps/r56-63586.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63586.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63586.diff.png" width="160"> | 157 (largest error 100/255) |
| fuzz r56, seed 63601 | Color glyph run after Thai, Japanese and SVG glyphs at 200 DPI | <img src="showcase/gaps/r56-63601.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63601.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63601.diff.png" width="160"> | 4 (largest error 1/255) |
| fuzz r56, seed 63678 | Color glyph at 192 DPI after a large outline glyph (cached image resolved at another phase) | <img src="showcase/gaps/r56-63678.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63678.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63678.diff.png" width="160"> | 33 (largest error 85/255) |
| fuzz r56, seed 63694 | Japanese punctuation and Bahnschrift layouts under a turn at 132 DPI | <img src="showcase/gaps/r56-63694.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63694.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63694.diff.png" width="160"> | 3 (largest error 1/255) |
| fuzz r56, seed 63772 | Arabic layout and color glyphs under a turn at 108 DPI | <img src="showcase/gaps/r56-63772.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63772.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63772.diff.png" width="160"> | 37 (largest error 1/255) |
| fuzz r56, seed 63911 | Vertical Japanese text with a trademark sign in Malgun Gothic (advance one pixel longer) | <img src="showcase/gaps/r56-63911.direct2d.png" width="160"> | <img src="showcase/gaps/r56-63911.opend2d.png" width="160"> | <img src="showcase/gaps/r56-63911.diff.png" width="160"> | 11 (largest error 65/255) |
| fuzz r56, seed 64416 | Lao and Chinese text with a linear gradient brush at 120 DPI | <img src="showcase/gaps/r56-64416.direct2d.png" width="160"> | <img src="showcase/gaps/r56-64416.opend2d.png" width="160"> | <img src="showcase/gaps/r56-64416.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r56, seed 64436 | Khmer, Hebrew and French layouts with a linear gradient brush | <img src="showcase/gaps/r56-64436.direct2d.png" width="160"> | <img src="showcase/gaps/r56-64436.opend2d.png" width="160"> | <img src="showcase/gaps/r56-64436.diff.png" width="160"> | 18 (largest error 26/255) |

### Bitmaps, effects and geometry

| Test | What it draws | Direct2D | OpenD2D | Difference | Pixels that differ |
| --- | --- | --- | --- | --- | --- |
| fuzz r46, seed 46107 | Ink strokes drawn with an image brush | <img src="showcase/gaps/r46-46107.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46107.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46107.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r46, seed 46292 | Effects drawn through Direct2D's shared texture atlas | <img src="showcase/gaps/r46-46292.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46292.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46292.diff.png" width="160"> | 4 (largest error 1/255) |
| fuzz r46, seed 46297 | Realized geometry group filled with a bitmap brush at 72 DPI | <img src="showcase/gaps/r46-46297.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46297.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46297.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r46, seed 46343 | Overlapping realized geometries with radial gradients | <img src="showcase/gaps/r46-46343.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46343.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46343.diff.png" width="160"> | 9 (largest error 6/255) |
| fuzz r46, seed 46347 | 3D perspective transforms in nested layers | <img src="showcase/gaps/r46-46347.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46347.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46347.diff.png" width="160"> | 3 (largest error 1/255) |
| fuzz r46, seed 46486 | Effect chain on drawn geometry | <img src="showcase/gaps/r46-46486.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46486.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46486.diff.png" width="160"> | 8 (largest error 1/255) |
| fuzz r46, seed 46513 | Sprite batch and effects sharing the texture atlas at 120 DPI | <img src="showcase/gaps/r46-46513.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46513.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46513.diff.png" width="160"> | 1 (largest error 1/255) |
| fuzz r46, seed 46551 | Effect chain after an opacity-mask fill | <img src="showcase/gaps/r46-46551.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46551.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46551.diff.png" width="160"> | 2 (largest error 1/255) |
| fuzz r46, seed 46585 | Lighting effect over gradient meshes at 120 DPI | <img src="showcase/gaps/r46-46585.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46585.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46585.diff.png" width="160"> | 2 (largest error 1/255) |
| fuzz r46, seed 46603 | Effect and ink after an opacity-mask fill at 120 DPI | <img src="showcase/gaps/r46-46603.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46603.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46603.diff.png" width="160"> | 4 (largest error 1/255) |
| fuzz r46, seed 46643 | Effect chain on a gradient mesh at 192 DPI | <img src="showcase/gaps/r46-46643.direct2d.png" width="160"> | <img src="showcase/gaps/r46-46643.opend2d.png" width="160"> | <img src="showcase/gaps/r46-46643.diff.png" width="160"> | 2 (largest error 1/255) |
| fuzz r47, seed 47373 | Lighting effect on text recorded in a command list | <img src="showcase/gaps/r47-47373.direct2d.png" width="160"> | <img src="showcase/gaps/r47-47373.opend2d.png" width="160"> | <img src="showcase/gaps/r47-47373.diff.png" width="160"> | 18 (largest error 1/255) |
| fuzz r47, seed 47451 | Directional blur of shapes recorded in a command list | <img src="showcase/gaps/r47-47451.direct2d.png" width="160"> | <img src="showcase/gaps/r47-47451.opend2d.png" width="160"> | <img src="showcase/gaps/r47-47451.diff.png" width="160"> | 166 (largest error 6/255) |
| fuzz r47, seed 47592 | Command list with a layer that initializes and ignores its content | <img src="showcase/gaps/r47-47592.direct2d.png" width="160"> | <img src="showcase/gaps/r47-47592.opend2d.png" width="160"> | <img src="showcase/gaps/r47-47592.diff.png" width="160"> | 1 (largest error 1/255) |

### Reproducing a row

The scene generator is in this repository, so any row can be rebuilt from its seed:
`cargo run --release --manifest-path harness/Cargo.toml --bin fuzz-gen -- OUT 1 SEED` writes the
scene to OUT. Draw it on Windows with `d2d-ref.exe` and compare the result with OpenD2D's, as
[tools/fuzz/README.md](../tools/fuzz/README.md) describes. The Windows captures used for these rows
are kept privately.

## Text

Text matches Direct2D on all of the hand-written test scenes, and on every scene in fuzz text rounds
25, 43 to 45, 48 to 52 and 54, which together hold 15,000 random text scenes. In rounds 53, 55 and
56, 14 of 6,000 scenes still differ; they are the text rows above. Most are a few pixels off by one
or two steps in a color channel.

Each new round of 2,000 random text scenes has so far started with 13 to 18 differences (about 0.8%),
which are then fixed one by one. So text that combines features in a way no round has covered yet can
still differ, usually by a few pixels.

Thai line breaking needs a word dictionary that OpenD2D cannot ship, so it is off by default. On
Linux, macOS and FreeBSD, font fallback assumes the Windows font family names.

## Bitmaps, effects and float targets

All 64 built-in effects are implemented. The open cases are in the second table: directional blur,
emboss and lighting chains, 3D perspective transforms, ink drawn with an image brush, realized
geometry, and draws that depend on how Direct2D packs intermediate images into its shared texture
atlas. Each is off by a few pixels, almost all by one step.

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
