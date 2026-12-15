# build_colr_fg.py OUT.ttf: a COLRv1 test font whose paints take the foreground (palette index 0xFFFF).
# a: the foreground fills a box; b: a palette colour box beside a half-alpha foreground box (layers);
# c: a linear gradient from a palette colour to the foreground; d: a palette box multiplied onto a foreground box;
# e: a plain outline (no colour record); f: a wide multiply composite, past 512 device texels at large ems.
import sys
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.ttLib.tables.otTables import PaintFormat as F

UPEM = 1000
FG = 0xFFFF


def box(x0, y0, x1, y1):
    p = TTGlyphPen(None)
    p.moveTo((x0, y0)); p.lineTo((x0, y1)); p.lineTo((x1, y1)); p.lineTo((x1, y0)); p.closePath()
    return p.glyph()


def empty():
    p = TTGlyphPen(None)
    return p.glyph()


outlines = {
    ".notdef": empty(), "a": box(100, 0, 700, 700), "b": box(100, 0, 700, 700), "c": box(100, 0, 700, 700),
    "d": box(100, 0, 700, 700), "e": box(100, 0, 700, 700), "f": box(0, 0, 2000, 700),
    "boxL": box(100, 0, 500, 700), "boxR": box(300, 100, 700, 600), "wideL": box(0, 0, 1300, 700), "wideR": box(700, 100, 2000, 600),
}
order = list(outlines)
fb = FontBuilder(UPEM, isTTF=True)
fb.setupGlyphOrder(order)
fb.setupCharacterMap({ord(c): c for c in "abcdef"})
fb.setupGlyf(outlines)
# Each left side bearing is its outline's xMin, as DirectWrite places the outline from it.
glyf = fb.font["glyf"]
lsb = lambda g: (glyf[g].recalcBounds(glyf), getattr(glyf[g], "xMin", 0))[1]
fb.setupHorizontalMetrics({g: (2100 if g.startswith("wide") or g == "f" else 800, lsb(g)) for g in order})
fb.setupHorizontalHeader(ascent=800, descent=-200)
fb.setupNameTable({"familyName": "D2DColrFgTest", "styleName": "Regular"})
fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
fb.setupPost()

solid = lambda i, a=1.0: {"Format": F.PaintSolid, "PaletteIndex": i, "Alpha": a}
glyph = lambda g, p: {"Format": F.PaintGlyph, "Glyph": g, "Paint": p}
comp = lambda mode, src, bd: {"Format": F.PaintComposite, "CompositeMode": mode, "SourcePaint": src, "BackdropPaint": bd}
colr = {
    "a": glyph("a", solid(FG)),
    "b": (F.PaintColrLayers, [glyph("boxL", solid(0)), glyph("boxR", solid(FG, 0.5))]),
    "c": glyph("c", {"Format": F.PaintLinearGradient, "ColorLine": {"Extend": 0, "ColorStop": [
        {"StopOffset": 0.0, "PaletteIndex": 1, "Alpha": 1.0}, {"StopOffset": 1.0, "PaletteIndex": FG, "Alpha": 1.0}]},
        "x0": 100, "y0": 0, "x1": 700, "y1": 0, "x2": 100, "y2": 700}),
    "d": comp("multiply", glyph("boxR", solid(0)), glyph("boxL", solid(FG))),
    "f": comp("multiply", glyph("wideR", solid(1)), glyph("wideL", solid(FG))),
}
fb.font["COLR"] = buildCOLR(colr, version=1, glyphMap=fb.font.getReverseGlyphMap())
fb.font["CPAL"] = buildCPAL([[(0.9, 0.2, 0.1, 1.0), (0.1, 0.6, 0.9, 1.0)]])
fb.save(sys.argv[1])
print("wrote", sys.argv[1], len(open(sys.argv[1], "rb").read()))
