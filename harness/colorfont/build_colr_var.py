# build_colr_var.py OUT.ttf: a variable COLRv1 test font (one axis, 'TEST' 0..100) whose paints vary, so its COLR
# carries PaintVar* records and an item variation store. Built from two masters merged with fontTools.varLib.
# a: a solid whose alpha varies; b: a translate that moves a box; c: a linear gradient whose stops and alpha vary;
# d: a rotate about a varying centre; e: a radial gradient whose radii vary; f: a scaled box (PaintVarScale).
# With "2" after the path, the other Var paints: a: rotate; b: skew; c: scale about a centre; d: a zero rotate about a
# moving centre; e: an affine transform; f: a sweep gradient. With "3", the first set's paints over a 'box' outline that
# varies too (gvar). With "4", one gradient field each: a, b: a linear stop offset; c: a stop alpha; d: a radial r0;
# e: a radial x1; f: a linear x1.
import os, sys, tempfile
SET = int(sys.argv[2]) if len(sys.argv) > 2 else 1
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.ttLib.tables.otTables import PaintFormat as F
from fontTools.designspaceLib import DesignSpaceDocument, AxisDescriptor, SourceDescriptor
from fontTools import varLib

UPEM = 1000
GLYPHS = ".notdef a b c d e f box".split()


def box(x0, y0, x1, y1):
    p = TTGlyphPen(None)
    p.moveTo((x0, y0)); p.lineTo((x0, y1)); p.lineTo((x1, y1)); p.lineTo((x1, y0)); p.closePath()
    return p.glyph()


def master(k):
    """Master `k` (0 at the axis minimum, 1 at its maximum)."""
    fb = FontBuilder(UPEM, isTTF=True)
    fb.setupGlyphOrder(GLYPHS)
    fb.setupCharacterMap({ord(c): c for c in "abcdef"})
    outlines = {g: box(100, 0, 700, 700) for g in GLYPHS}
    outlines[".notdef"] = TTGlyphPen(None).glyph()
    outlines["box"] = box(200 - 100 * k, 100 - 50 * k, 500 + 100 * k, 400 + 100 * k) if SET == 3 else box(200, 100, 500, 400)
    fb.setupGlyf(outlines)
    glyf = fb.font["glyf"]
    lsb = lambda g: (glyf[g].recalcBounds(glyf), getattr(glyf[g], "xMin", 0))[1]
    fb.setupHorizontalMetrics({g: (800, lsb(g)) for g in GLYPHS})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "D2DColrVarTest", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    fb.setupPost()
    solid = lambda i, a: {"Format": F.PaintSolid, "PaletteIndex": i, "Alpha": a}
    glyph = lambda g, p: {"Format": F.PaintGlyph, "Glyph": g, "Paint": p}
    stops = lambda o0, o1, a: [{"StopOffset": o0, "PaletteIndex": 0, "Alpha": 1.0}, {"StopOffset": o1, "PaletteIndex": 1, "Alpha": a}]
    if SET == 5:
        stop = lambda o, i, a: {"StopOffset": o, "PaletteIndex": i, "Alpha": a}
        lin = lambda st: glyph("c", {"Format": F.PaintLinearGradient, "ColorLine": {"Extend": 0, "ColorStop": st}, "x0": 100, "y0": 0, "x1": 700, "y1": 0, "x2": 100, "y2": 700})
        rad = lambda x0, y1, r1: glyph("e", {"Format": F.PaintRadialGradient, "ColorLine": {"Extend": 0, "ColorStop": stops(0.0, 1.0, 1.0)},
                                             "x0": x0, "y0": 350, "r0": 0, "x1": 400, "y1": y1, "r1": r1})
        colr = {
            "a": rad(400, 350, 150 + int(250 * k)),
            "b": rad(400, 350 + int(100 * k), 400),
            "c": rad(400 + int(50 * k), 350, 400),
            "d": lin([stop(0.0 + 0.3 * k, 0, 1.0), stop(1.0 - 0.2 * k, 1, 1.0)]),
            "e": lin([stop(0.0, 0, 1.0), stop(1.0 - 0.2 * k, 1, 1.0 - 0.5 * k)]),
            "f": lin([stop(0.0 + 0.3 * k, 0, 1.0), stop(1.0, 1, 1.0 - 0.5 * k)]),
        }
    elif SET == 4:
        lin = lambda st, x1=700: glyph("c", {"Format": F.PaintLinearGradient, "ColorLine": {"Extend": 0, "ColorStop": st}, "x0": 100, "y0": 0, "x1": x1, "y1": 0, "x2": 100, "y2": 700})
        stop = lambda o, i, a: {"StopOffset": o, "PaletteIndex": i, "Alpha": a}
        rad = lambda r0, x1: glyph("e", {"Format": F.PaintRadialGradient, "ColorLine": {"Extend": 0, "ColorStop": stops(0.0, 1.0, 1.0)},
                                         "x0": 400, "y0": 350, "r0": r0, "x1": x1, "y1": 350, "r1": 400})
        colr = {
            "a": lin([stop(0.0 + 0.3 * k, 0, 1.0), stop(1.0, 1, 1.0)]),
            "b": lin([stop(0.0, 0, 1.0), stop(1.0 - 0.2 * k, 1, 1.0)]),
            "c": lin([stop(0.0, 0, 1.0), stop(1.0, 1, 1.0 - 0.5 * k)]),
            "d": rad(int(100 * k), 400),
            "e": rad(0, 400 + int(100 * k)),
            "f": lin([stop(0.0, 0, 1.0), stop(1.0, 1, 1.0)], 700 - int(200 * k)),
        }
    elif SET == 2:
        tr = lambda m: {"Format": F.PaintTransform, "Transform": {"xx": m[0], "yx": m[1], "xy": m[2], "yy": m[3], "dx": m[4], "dy": m[5]}, "Paint": glyph("box", solid(0, 1.0))}
        colr = {
            "a": {"Format": F.PaintRotate, "angle": 0.1 * k, "Paint": glyph("box", solid(0, 1.0))},
            "b": {"Format": F.PaintSkew, "xSkewAngle": 0.1 * k, "ySkewAngle": 0.0, "Paint": glyph("box", solid(1, 1.0))},
            "c": {"Format": F.PaintScaleAroundCenter, "scaleX": 1.0 + 0.4 * k, "scaleY": 1.0 - 0.3 * k, "centerX": 350, "centerY": 250, "Paint": glyph("box", solid(0, 1.0))},
            "d": {"Format": F.PaintRotateAroundCenter, "angle": 0.0, "centerX": 400, "centerY": 200 + int(200 * k), "Paint": glyph("box", solid(1, 1.0))},
            "e": tr([1.0 + 0.3 * k, 0.0, 0.2 * k, 1.0, 50 * k, 0.0]),
            "f": glyph("f", {"Format": F.PaintSweepGradient, "ColorLine": {"Extend": 0, "ColorStop": stops(0.0, 1.0, 1.0)},
                             "centerX": 400, "centerY": 350, "startAngle": 0.0 + 0.2 * k, "endAngle": 1.0 - 0.1 * k}),
        }
    else:
      colr = {
        "a": glyph("a", solid(0, 1.0 - 0.7 * k)),
        "b": {"Format": F.PaintTranslate, "dx": 0, "dy": 0 + int(200 * k), "Paint": glyph("box", solid(1, 1.0))},
        "c": glyph("c", {"Format": F.PaintLinearGradient, "ColorLine": {"Extend": 0, "ColorStop": stops(0.0 + 0.3 * k, 1.0 - 0.2 * k, 1.0 - 0.5 * k)},
                         "x0": 100, "y0": 0, "x1": 700, "y1": 0, "x2": 100, "y2": 700}),
        "d": {"Format": F.PaintRotateAroundCenter, "angle": 0.25 * k, "centerX": 400, "centerY": 200 + int(100 * k), "Paint": glyph("box", solid(0, 1.0))},
        "e": glyph("e", {"Format": F.PaintRadialGradient, "ColorLine": {"Extend": 0, "ColorStop": stops(0.0, 1.0, 1.0)},
                         "x0": 400, "y0": 350, "r0": 0, "x1": 400, "y1": 350, "r1": 150 + int(250 * k)}),
        "f": {"Format": F.PaintScale, "scaleX": 1.0 + 0.5 * k, "scaleY": 1.0, "Paint": glyph("box", solid(1, 1.0))},
      }
    fb.font["COLR"] = buildCOLR(colr, version=1, glyphMap=fb.font.getReverseGlyphMap())
    fb.font["CPAL"] = buildCPAL([[(0.9, 0.2, 0.1, 1.0), (0.1, 0.6, 0.9, 1.0)]])
    return fb.font


with tempfile.TemporaryDirectory() as d:
    doc = DesignSpaceDocument()
    ax = AxisDescriptor(); ax.tag, ax.name, ax.minimum, ax.default, ax.maximum = "TEST", "Test", 0, 0, 100
    doc.addAxis(ax)
    for k, v in ((0, 0), (1, 100)):
        p = os.path.join(d, f"m{k}.ttf"); master(k).save(p)
        s = SourceDescriptor(); s.path, s.location = p, {"Test": v}; doc.addSource(s)
    vf, _, _ = varLib.build(doc)
    vf.save(sys.argv[1])
print("wrote", sys.argv[1], len(open(sys.argv[1], "rb").read()))
