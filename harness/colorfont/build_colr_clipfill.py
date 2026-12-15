# build_colr_clipfill.py OUT.ttf: a COLRv1 test font whose paints fill a whole clip rather than a glyph (a bare fill).
# a: layers of one solid under a glyph clip; b: a scaled solid under a glyph clip; c: a half-alpha solid and a glyph
# layer under a glyph clip; d: a solid at the root under a clip box; e: a composite of a solid onto a glyph under a
# glyph clip; f: a solid at the root with no clip box; g: a linear gradient in layers under a glyph clip; h: a radial
# gradient at the root under a clip box.
import sys
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.ttLib.tables.otTables import PaintFormat as F

UPEM = 1000


def box(x0, y0, x1, y1):
    p = TTGlyphPen(None)
    p.moveTo((x0, y0)); p.lineTo((x0, y1)); p.lineTo((x1, y1)); p.lineTo((x1, y0)); p.closePath()
    return p.glyph()


outlines = {".notdef": TTGlyphPen(None).glyph(), "boxR": box(350, 150, 650, 550)}
for g in "abcdefgh":
    outlines[g] = box(100, 0, 700, 700)
order = list(outlines)
fb = FontBuilder(UPEM, isTTF=True)
fb.setupGlyphOrder(order)
fb.setupCharacterMap({ord(c): c for c in "abcdefgh"})
fb.setupGlyf(outlines)
glyf = fb.font["glyf"]
lsb = lambda g: (glyf[g].recalcBounds(glyf), getattr(glyf[g], "xMin", 0))[1]
fb.setupHorizontalMetrics({g: (800, lsb(g)) for g in order})
fb.setupHorizontalHeader(ascent=800, descent=-200)
fb.setupNameTable({"familyName": "D2DColrClipFillTest", "styleName": "Regular"})
fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
fb.setupPost()

solid = lambda i, a=1.0: {"Format": F.PaintSolid, "PaletteIndex": i, "Alpha": a}
glyph = lambda g, p: {"Format": F.PaintGlyph, "Glyph": g, "Paint": p}
layers = lambda *ps: (F.PaintColrLayers, list(ps))
colr = {
    "a": glyph("a", layers(solid(0))),
    "b": glyph("b", {"Format": F.PaintScaleAroundCenter, "scaleX": 0.5, "scaleY": 0.8, "centerX": 400, "centerY": 350, "Paint": solid(1)}),
    "c": glyph("c", layers(solid(0, 0.5), glyph("boxR", solid(1)))),
    "d": solid(0),
    "e": glyph("e", {"Format": F.PaintComposite, "CompositeMode": "src_over", "SourcePaint": glyph("boxR", solid(1)), "BackdropPaint": solid(0)}),
    "f": solid(1),
    "g": glyph("g", layers({"Format": F.PaintLinearGradient, "ColorLine": {"Extend": 0, "ColorStop": [
        {"StopOffset": 0.0, "PaletteIndex": 0, "Alpha": 1.0}, {"StopOffset": 1.0, "PaletteIndex": 1, "Alpha": 1.0}]},
        "x0": 100, "y0": 0, "x1": 700, "y1": 200, "x2": 100, "y2": 700})),
    "h": {"Format": F.PaintRadialGradient, "ColorLine": {"Extend": 0, "ColorStop": [
        {"StopOffset": 0.0, "PaletteIndex": 0, "Alpha": 1.0}, {"StopOffset": 1.0, "PaletteIndex": 1, "Alpha": 1.0}]},
        "x0": 400, "y0": 350, "r0": 0, "x1": 400, "y1": 350, "r1": 300},
}
fb.font["COLR"] = buildCOLR(colr, version=1, glyphMap=fb.font.getReverseGlyphMap(), clipBoxes={"d": (200, 100, 600, 600), "h": (150, 50, 650, 650)})
fb.font["CPAL"] = buildCPAL([[(0.9, 0.2, 0.1, 1.0), (0.1, 0.6, 0.9, 1.0)]])
fb.save(sys.argv[1])
print("wrote", sys.argv[1], len(open(sys.argv[1], "rb").read()))
