//! DirectWrite's layout fast path. A layout draws each of its spans as one glyph run; DirectWrite cuts a span at
//! every script, bidi and fallback boundary unless the span takes its fast path, which skips that analysis: a span
//! of one format, no typography, kern table or character spacing, whose every UTF-16 unit is of a simple character
//! class and maps to a simple glyph, and that no combining character follows, stays one run across scripts (VM: the
//! runs DirectWrite hands a renderer for r49 49550's Malgun Gothic line 'テキスト 日本 abc 語 ', its Katakana, Han and
//! Latin one run; r49 50045's Yu Gothic UI '日本語のテキスト abc', whose kana and Latin glyphs GPOS kerns, four).
//! A glyph is simple when a character of a simple class maps to it and no lookup of the GSUB features rlig, locl,
//! ccmp, calt, liga, clig, rvrn or the GPOS features kern, mark, mkmk, dist, nor of a script's required feature,
//! covers it, each lookup type reading its coverage as DirectWrite's does. The character tables are DirectWrite's.

use rustybuzz::ttf_parser;

/// UTF-16 units whose character class is not simple: the fast path takes none of them.
const NONSIMPLE_UNITS: &[(u16, u16)] = &[
    (0x0, 0x1f), (0x7f, 0x9f), (0xad, 0xad), (0x2b0, 0x36f), (0x378, 0x379), (0x37f, 0x383), (0x38b, 0x38b),
    (0x38d, 0x38d), (0x3a2, 0x3a2), (0x483, 0x489), (0x528, 0x530), (0x557, 0x560), (0x588, 0x588), (0x58a, 0x109f),
    (0x10c6, 0x10cf), (0x10fd, 0x139f), (0x13f5, 0x13ff), (0x169d, 0x169f), (0x16f1, 0x18af), (0x18f6, 0x1cff),
    (0x1dc0, 0x1dff), (0x1f16, 0x1f17), (0x1f1e, 0x1f1f), (0x1f46, 0x1f47), (0x1f4e, 0x1f4f), (0x1f58, 0x1f58),
    (0x1f5a, 0x1f5a), (0x1f5c, 0x1f5c), (0x1f5e, 0x1f5e), (0x1f7e, 0x1f7f), (0x1fb5, 0x1fb5), (0x1fc5, 0x1fc5),
    (0x1fd4, 0x1fd5), (0x1fdc, 0x1fdc), (0x1ff0, 0x1ff1), (0x1ff5, 0x1ff5), (0x1fff, 0x1fff), (0x200b, 0x200f),
    (0x2028, 0x202e), (0x2060, 0x206f), (0x2072, 0x2073), (0x208f, 0x208f), (0x209d, 0x209f), (0x20bb, 0x20ff),
    (0x218a, 0x218f), (0x23f4, 0x23ff), (0x2427, 0x243f), (0x244b, 0x245f), (0x2700, 0x2700), (0x27cb, 0x27cb),
    (0x27cd, 0x27cd), (0x2b4d, 0x2b4f), (0x2b5a, 0x2c5f), (0x2cef, 0x2cf8), (0x2d00, 0x2dff), (0x2e32, 0x2e7f),
    (0x2e9a, 0x2e9a), (0x2ef4, 0x2eff), (0x2fd6, 0x2fef), (0x2ffc, 0x2fff), (0x302a, 0x302f), (0x3040, 0x3040),
    (0x3097, 0x309a), (0x3100, 0x3104), (0x312e, 0x3130), (0x318f, 0x318f), (0x31bb, 0x31bf), (0x31e4, 0x31ef),
    (0x321f, 0x321f), (0x32ff, 0x32ff), (0x4db6, 0x4dbf), (0x9fcc, 0x9fff), (0xa48d, 0xa48f), (0xa4c7, 0xa4cf),
    (0xa62c, 0xa63f), (0xa66f, 0xa672), (0xa674, 0xa67d), (0xa67f, 0xa67f), (0xa698, 0xa71f), (0xa78f, 0xa78f),
    (0xa792, 0xa79f), (0xa7aa, 0xa7f9), (0xa800, 0xabff), (0xd7a4, 0xf8ff), (0xfa2e, 0xfa2f), (0xfa6e, 0xfa6f),
    (0xfada, 0xfaff), (0xfb07, 0xfb12), (0xfb18, 0xfe0f), (0xfe1a, 0xfe2f), (0xfe53, 0xfe53), (0xfe67, 0xfe67),
    (0xfe6c, 0xff00), (0xffbf, 0xffc1), (0xffc8, 0xffc9), (0xffd0, 0xffd1), (0xffd8, 0xffd9), (0xffdd, 0xffdf),
    (0xffe7, 0xffe7), (0xffef, 0xffff),
];

/// Code points of a complex class: a glyph only they map to is never simple.
const COMPLEX: &[(u32, u32)] = &[
    (0x0, 0x9), (0xe, 0x1f), (0x7f, 0x84), (0x86, 0x9f), (0xad, 0xad), (0x2b0, 0x36f), (0x378, 0x379),
    (0x37f, 0x383), (0x38b, 0x38b), (0x38d, 0x38d), (0x3a2, 0x3a2), (0x483, 0x489), (0x528, 0x530), (0x557, 0x560),
    (0x588, 0x588), (0x58a, 0x5cf), (0x5eb, 0x109f), (0x10c6, 0x10cf), (0x10fd, 0x139f), (0x13f5, 0x13ff),
    (0x169d, 0x169f), (0x16f1, 0x18af), (0x18f6, 0x1cff), (0x1dc0, 0x1dff), (0x1f16, 0x1f17), (0x1f1e, 0x1f1f),
    (0x1f46, 0x1f47), (0x1f4e, 0x1f4f), (0x1f58, 0x1f58), (0x1f5a, 0x1f5a), (0x1f5c, 0x1f5c), (0x1f5e, 0x1f5e),
    (0x1f7e, 0x1f7f), (0x1fb5, 0x1fb5), (0x1fc5, 0x1fc5), (0x1fd4, 0x1fd5), (0x1fdc, 0x1fdc), (0x1ff0, 0x1ff1),
    (0x1ff5, 0x1ff5), (0x1fff, 0x1fff), (0x200b, 0x200f), (0x202a, 0x202e), (0x2060, 0x206f), (0x2072, 0x2073),
    (0x208f, 0x208f), (0x209d, 0x209f), (0x20bb, 0x20ff), (0x218a, 0x218f), (0x23f4, 0x23ff), (0x2427, 0x243f),
    (0x244b, 0x245f), (0x2700, 0x2700), (0x27cb, 0x27cb), (0x27cd, 0x27cd), (0x2b4d, 0x2b4f), (0x2b5a, 0x2c5f),
    (0x2cef, 0x2cf8), (0x2d00, 0x2dff), (0x2e32, 0x2e7f), (0x2e9a, 0x2e9a), (0x2ef4, 0x2eff), (0x2fd6, 0x2fef),
    (0x2ffc, 0x2fff), (0x302a, 0x302f), (0x3040, 0x3040), (0x3097, 0x309a), (0x3100, 0x3104), (0x312e, 0x3130),
    (0x318f, 0x318f), (0x31bb, 0x31bf), (0x31e4, 0x31ef), (0x321f, 0x321f), (0x32ff, 0x32ff), (0x4db6, 0x4dbf),
    (0x9fcc, 0x9fff), (0xa48d, 0xa48f), (0xa4c7, 0xa4cf), (0xa62c, 0xa63f), (0xa66f, 0xa672), (0xa674, 0xa67d),
    (0xa67f, 0xa67f), (0xa698, 0xa71f), (0xa78f, 0xa78f), (0xa792, 0xa79f), (0xa7aa, 0xa7f9), (0xa800, 0xabff),
    (0xd7a4, 0xf8ff), (0xfa2e, 0xfa2f), (0xfa6e, 0xfa6f), (0xfada, 0xfaff), (0xfb07, 0xfb12), (0xfb18, 0xfe0f),
    (0xfe1a, 0xfe2f), (0xfe53, 0xfe53), (0xfe67, 0xfe67), (0xfe6c, 0xff00), (0xffbf, 0xffc1), (0xffc8, 0xffc9),
    (0xffd0, 0xffd1), (0xffd8, 0xffd9), (0xffdd, 0xffdf), (0xffe7, 0xffe7), (0xffef, 0x1ffff), (0x2a6d7, 0x2a6ff),
    (0x2b735, 0x2b73f), (0x2b81e, 0x2f7ff), (0x2fa1e, 0x10ffff),
];

/// Combining code points: a span such a character follows takes the slow path.
const COMBINING: &[(u32, u32)] = &[
    (0x300, 0x36f), (0x483, 0x489), (0x591, 0x5bd), (0x5bf, 0x5bf), (0x5c1, 0x5c2), (0x5c4, 0x5c5), (0x5c7, 0x5c7),
    (0x610, 0x61a), (0x64b, 0x65f), (0x670, 0x670), (0x6d6, 0x6dc), (0x6df, 0x6e4), (0x6e7, 0x6e8), (0x6ea, 0x6ed),
    (0x711, 0x711), (0x730, 0x74a), (0x7a6, 0x7b0), (0x7eb, 0x7f3), (0x7fd, 0x7fd), (0x816, 0x819), (0x81b, 0x823),
    (0x825, 0x827), (0x829, 0x82d), (0x859, 0x85b), (0x898, 0x89f), (0x8ca, 0x8e1), (0x8e3, 0x903), (0x93a, 0x93c),
    (0x93e, 0x94f), (0x951, 0x957), (0x962, 0x963), (0x981, 0x983), (0x9bc, 0x9bc), (0x9be, 0x9c4), (0x9c7, 0x9c8),
    (0x9cb, 0x9cd), (0x9d7, 0x9d7), (0x9e2, 0x9e3), (0x9fe, 0x9fe), (0xa01, 0xa03), (0xa3c, 0xa3c), (0xa3e, 0xa42),
    (0xa47, 0xa48), (0xa4b, 0xa4d), (0xa51, 0xa51), (0xa70, 0xa71), (0xa75, 0xa75), (0xa81, 0xa83), (0xabc, 0xabc),
    (0xabe, 0xac5), (0xac7, 0xac9), (0xacb, 0xacd), (0xae2, 0xae3), (0xafa, 0xaff), (0xb01, 0xb03), (0xb3c, 0xb3c),
    (0xb3e, 0xb44), (0xb47, 0xb48), (0xb4b, 0xb4d), (0xb55, 0xb57), (0xb62, 0xb63), (0xb82, 0xb82), (0xbbe, 0xbc2),
    (0xbc6, 0xbc8), (0xbca, 0xbcd), (0xbd7, 0xbd7), (0xc00, 0xc04), (0xc3c, 0xc3c), (0xc3e, 0xc44), (0xc46, 0xc48),
    (0xc4a, 0xc4d), (0xc55, 0xc56), (0xc62, 0xc63), (0xc81, 0xc83), (0xcbc, 0xcbc), (0xcbe, 0xcc4), (0xcc6, 0xcc8),
    (0xcca, 0xccd), (0xcd5, 0xcd6), (0xce2, 0xce3), (0xcf3, 0xcf3), (0xd00, 0xd03), (0xd3b, 0xd3c), (0xd3e, 0xd44),
    (0xd46, 0xd48), (0xd4a, 0xd4d), (0xd57, 0xd57), (0xd62, 0xd63), (0xd81, 0xd83), (0xdca, 0xdca), (0xdcf, 0xdd4),
    (0xdd6, 0xdd6), (0xdd8, 0xddf), (0xdf2, 0xdf3), (0xe31, 0xe31), (0xe34, 0xe3a), (0xe47, 0xe4e), (0xeb1, 0xeb1),
    (0xeb4, 0xebc), (0xec8, 0xece), (0xf18, 0xf19), (0xf35, 0xf35), (0xf37, 0xf37), (0xf39, 0xf39), (0xf3e, 0xf3f),
    (0xf71, 0xf84), (0xf86, 0xf87), (0xf8d, 0xf97), (0xf99, 0xfbc), (0xfc6, 0xfc6), (0x102b, 0x103e),
    (0x1056, 0x1059), (0x105e, 0x1060), (0x1062, 0x1064), (0x1067, 0x106d), (0x1071, 0x1074), (0x1082, 0x108d),
    (0x108f, 0x108f), (0x109a, 0x109d), (0x135d, 0x135f), (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753),
    (0x1772, 0x1773), (0x17b4, 0x17d3), (0x17dd, 0x17dd), (0x180b, 0x180d), (0x180f, 0x180f), (0x1885, 0x1886),
    (0x18a9, 0x18a9), (0x1920, 0x192b), (0x1930, 0x193b), (0x1a17, 0x1a1b), (0x1a55, 0x1a5e), (0x1a60, 0x1a7c),
    (0x1a7f, 0x1a7f), (0x1ab0, 0x1ace), (0x1b00, 0x1b04), (0x1b34, 0x1b44), (0x1b6b, 0x1b73), (0x1b80, 0x1b82),
    (0x1ba1, 0x1bad), (0x1be6, 0x1bf3), (0x1c24, 0x1c37), (0x1cd0, 0x1cd2), (0x1cd4, 0x1ce8), (0x1ced, 0x1ced),
    (0x1cf4, 0x1cf4), (0x1cf7, 0x1cf9), (0x1dc0, 0x1dff), (0x20d0, 0x20f0), (0x2cef, 0x2cf1), (0x2d7f, 0x2d7f),
    (0x2de0, 0x2dff), (0x302a, 0x302f), (0x3099, 0x309a), (0xa66f, 0xa672), (0xa674, 0xa67d), (0xa69e, 0xa69f),
    (0xa6f0, 0xa6f1), (0xa802, 0xa802), (0xa806, 0xa806), (0xa80b, 0xa80b), (0xa823, 0xa827), (0xa82c, 0xa82c),
    (0xa880, 0xa881), (0xa8b4, 0xa8c5), (0xa8e0, 0xa8f1), (0xa8ff, 0xa8ff), (0xa926, 0xa92d), (0xa947, 0xa953),
    (0xa980, 0xa983), (0xa9b3, 0xa9c0), (0xa9e5, 0xa9e5), (0xaa29, 0xaa36), (0xaa43, 0xaa43), (0xaa4c, 0xaa4d),
    (0xaa7b, 0xaa7d), (0xaab0, 0xaab0), (0xaab2, 0xaab4), (0xaab7, 0xaab8), (0xaabe, 0xaabf), (0xaac1, 0xaac1),
    (0xaaeb, 0xaaef), (0xaaf5, 0xaaf6), (0xabe3, 0xabea), (0xabec, 0xabed), (0xfb1e, 0xfb1e), (0xfe00, 0xfe0f),
    (0xfe20, 0xfe2f), (0x101fd, 0x101fd), (0x102e0, 0x102e0), (0x10376, 0x1037a), (0x10a01, 0x10a03),
    (0x10a05, 0x10a06), (0x10a0c, 0x10a0f), (0x10a38, 0x10a3a), (0x10a3f, 0x10a3f), (0x10ae5, 0x10ae6),
    (0x10d24, 0x10d27), (0x10eab, 0x10eac), (0x10efd, 0x10eff), (0x10f46, 0x10f50), (0x10f82, 0x10f85),
    (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074), (0x1107f, 0x11082),
    (0x110b0, 0x110ba), (0x110c2, 0x110c2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146),
    (0x11173, 0x11173), (0x11180, 0x11182), (0x111b3, 0x111c0), (0x111c9, 0x111cc), (0x111ce, 0x111cf),
    (0x1122c, 0x11237), (0x1123e, 0x1123e), (0x11241, 0x11241), (0x112df, 0x112ea), (0x11300, 0x11303),
    (0x1133b, 0x1133c), (0x1133e, 0x11344), (0x11347, 0x11348), (0x1134b, 0x1134d), (0x11357, 0x11357),
    (0x11362, 0x11363), (0x11366, 0x1136c), (0x11370, 0x11374), (0x11435, 0x11446), (0x1145e, 0x1145e),
    (0x114b0, 0x114c3), (0x115af, 0x115b5), (0x115b8, 0x115c0), (0x115dc, 0x115dd), (0x11630, 0x11640),
    (0x116ab, 0x116b7), (0x1171d, 0x1172b), (0x1182c, 0x1183a), (0x11930, 0x11935), (0x11937, 0x11938),
    (0x1193b, 0x1193e), (0x11940, 0x11940), (0x11942, 0x11943), (0x119d1, 0x119d7), (0x119da, 0x119e0),
    (0x119e4, 0x119e4), (0x11a01, 0x11a0a), (0x11a33, 0x11a39), (0x11a3b, 0x11a3e), (0x11a47, 0x11a47),
    (0x11a51, 0x11a5b), (0x11a8a, 0x11a99), (0x11c2f, 0x11c36), (0x11c38, 0x11c3f), (0x11c92, 0x11ca7),
    (0x11ca9, 0x11cb6), (0x11d31, 0x11d36), (0x11d3a, 0x11d3a), (0x11d3c, 0x11d3d), (0x11d3f, 0x11d45),
    (0x11d47, 0x11d47), (0x11d8a, 0x11d8e), (0x11d90, 0x11d91), (0x11d93, 0x11d97), (0x11ef3, 0x11ef6),
    (0x11f00, 0x11f01), (0x11f03, 0x11f03), (0x11f34, 0x11f3a), (0x11f3e, 0x11f42), (0x13440, 0x13440),
    (0x13447, 0x13455), (0x16af0, 0x16af4), (0x16b30, 0x16b36), (0x16f4f, 0x16f4f), (0x16f51, 0x16f87),
    (0x16f8f, 0x16f92), (0x16fe4, 0x16fe4), (0x16ff0, 0x16ff1), (0x1bc9d, 0x1bc9e), (0x1cf00, 0x1cf2d),
    (0x1cf30, 0x1cf46), (0x1d165, 0x1d169), (0x1d16d, 0x1d172), (0x1d17b, 0x1d182), (0x1d185, 0x1d18b),
    (0x1d1aa, 0x1d1ad), (0x1d242, 0x1d244), (0x1da00, 0x1da36), (0x1da3b, 0x1da6c), (0x1da75, 0x1da75),
    (0x1da84, 0x1da84), (0x1da9b, 0x1da9f), (0x1daa1, 0x1daaf), (0x1e000, 0x1e006), (0x1e008, 0x1e018),
    (0x1e01b, 0x1e021), (0x1e023, 0x1e024), (0x1e026, 0x1e02a), (0x1e08f, 0x1e08f), (0x1e130, 0x1e136),
    (0x1e2ae, 0x1e2ae), (0x1e2ec, 0x1e2ef), (0x1e4ec, 0x1e4ef), (0x1e8d0, 0x1e8d6), (0x1e944, 0x1e94a),
    (0xe0100, 0xe01ef),
];

/// Code points whose bidi class makes DirectWrite run its bidi analysis.
const BIDI: &[(u32, u32)] = &[
    (0x5be, 0x5be), (0x5c0, 0x5c0), (0x5c3, 0x5c3), (0x5c6, 0x5c6), (0x5d0, 0x5ea), (0x5ef, 0x5f4), (0x600, 0x605),
    (0x608, 0x608), (0x60b, 0x60b), (0x60d, 0x60d), (0x61b, 0x64a), (0x660, 0x669), (0x66b, 0x66f), (0x671, 0x6d5),
    (0x6dd, 0x6dd), (0x6e5, 0x6e6), (0x6ee, 0x6ef), (0x6fa, 0x70d), (0x70f, 0x710), (0x712, 0x72f), (0x74d, 0x7a5),
    (0x7b1, 0x7b1), (0x7c0, 0x7ea), (0x7f4, 0x7f5), (0x7fa, 0x7fa), (0x7fe, 0x815), (0x81a, 0x81a), (0x824, 0x824),
    (0x828, 0x828), (0x830, 0x83e), (0x840, 0x858), (0x85e, 0x85e), (0x860, 0x86a), (0x870, 0x88e), (0x890, 0x891),
    (0x8a0, 0x8c9), (0x8e2, 0x8e2), (0x200f, 0x200f), (0x202a, 0x202b), (0x202d, 0x202e), (0xfb1d, 0xfb1d),
    (0xfb1f, 0xfb28), (0xfb2a, 0xfb36), (0xfb38, 0xfb3c), (0xfb3e, 0xfb3e), (0xfb40, 0xfb41), (0xfb43, 0xfb44),
    (0xfb46, 0xfbc2), (0xfbd3, 0xfd3d), (0xfd50, 0xfd8f), (0xfd92, 0xfdc7), (0xfdf0, 0xfdfc), (0xfe70, 0xfe74),
    (0xfe76, 0xfefc), (0x10800, 0x10805), (0x10808, 0x10808), (0x1080a, 0x10835), (0x10837, 0x10838),
    (0x1083c, 0x1083c), (0x1083f, 0x10855), (0x10857, 0x1089e), (0x108a7, 0x108af), (0x108e0, 0x108f2),
    (0x108f4, 0x108f5), (0x108fb, 0x1091b), (0x10920, 0x10939), (0x1093f, 0x1093f), (0x10980, 0x109b7),
    (0x109bc, 0x109cf), (0x109d2, 0x10a00), (0x10a10, 0x10a13), (0x10a15, 0x10a17), (0x10a19, 0x10a35),
    (0x10a40, 0x10a48), (0x10a50, 0x10a58), (0x10a60, 0x10a9f), (0x10ac0, 0x10ae4), (0x10aeb, 0x10af6),
    (0x10b00, 0x10b35), (0x10b40, 0x10b55), (0x10b58, 0x10b72), (0x10b78, 0x10b91), (0x10b99, 0x10b9c),
    (0x10ba9, 0x10baf), (0x10c00, 0x10c48), (0x10c80, 0x10cb2), (0x10cc0, 0x10cf2), (0x10cfa, 0x10d23),
    (0x10d30, 0x10d39), (0x10e60, 0x10e7e), (0x10e80, 0x10ea9), (0x10ead, 0x10ead), (0x10eb0, 0x10eb1),
    (0x10f00, 0x10f27), (0x10f30, 0x10f45), (0x10f51, 0x10f59), (0x10f70, 0x10f81), (0x10f86, 0x10f89),
    (0x10fb0, 0x10fcb), (0x10fe0, 0x10ff6), (0x1e800, 0x1e8c4), (0x1e8c7, 0x1e8cf), (0x1e900, 0x1e943),
    (0x1e94b, 0x1e94b), (0x1e950, 0x1e959), (0x1e95e, 0x1e95f), (0x1ec71, 0x1ecb4), (0x1ed01, 0x1ed3d),
    (0x1ee00, 0x1ee03), (0x1ee05, 0x1ee1f), (0x1ee21, 0x1ee22), (0x1ee24, 0x1ee24), (0x1ee27, 0x1ee27),
    (0x1ee29, 0x1ee32), (0x1ee34, 0x1ee37), (0x1ee39, 0x1ee39), (0x1ee3b, 0x1ee3b), (0x1ee42, 0x1ee42),
    (0x1ee47, 0x1ee47), (0x1ee49, 0x1ee49), (0x1ee4b, 0x1ee4b), (0x1ee4d, 0x1ee4f), (0x1ee51, 0x1ee52),
    (0x1ee54, 0x1ee54), (0x1ee57, 0x1ee57), (0x1ee59, 0x1ee59), (0x1ee5b, 0x1ee5b), (0x1ee5d, 0x1ee5d),
    (0x1ee5f, 0x1ee5f), (0x1ee61, 0x1ee62), (0x1ee64, 0x1ee64), (0x1ee67, 0x1ee6a), (0x1ee6c, 0x1ee72),
    (0x1ee74, 0x1ee77), (0x1ee79, 0x1ee7c), (0x1ee7e, 0x1ee7e), (0x1ee80, 0x1ee89), (0x1ee8b, 0x1ee9b),
    (0x1eea1, 0x1eea3), (0x1eea5, 0x1eea9), (0x1eeab, 0x1eebb),
];

fn within<T: Ord + Copy>(ranges: &[(T, T)], c: T) -> bool {
    ranges.binary_search_by(|&(a, b)| if b < c { std::cmp::Ordering::Less } else if a > c { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }).is_ok()
}

/// Whether DirectWrite runs its bidi analysis over `text` (UTF-16), a right-to-left reading direction always.
pub(crate) fn bidi_needed(text: &[u16], rtl: bool) -> bool {
    !text.is_empty() && (rtl || char::decode_utf16(text.iter().copied()).any(|c| within(BIDI, c.map_or(0xFFFD, |c| c as u32))))
}

/// Whether DirectWrite's fast path takes the span `text[start..end]` (UTF-16) in `face`, whose simple glyphs are
/// `simple`: its every unit simple and mapped to a simple glyph, and no combining character after it.
/// The simple glyphs are read only for a span whose units all are simple.
pub(crate) fn span_fast<'s>(face: &ttf_parser::Face, simple: impl FnOnce() -> &'s [u32], text: &[u16], start: usize, end: usize) -> bool {
    if start >= end || text[start..end].iter().any(|&u| within(NONSIMPLE_UNITS, u)) {
        return false;
    }
    let (n, simple) = (face.number_of_glyphs(), simple());
    let glyph_ok = |u: u16| {
        let g = char::from_u32(u as u32).and_then(|c| face.glyph_index(c)).map_or(0, |g| g.0);
        g != 0 && g < n && simple.get(g as usize / 32).is_some_and(|w| w >> (g % 32) & 1 != 0)
    };
    if !text[start..end].iter().all(|&u| glyph_ok(u)) {
        return false;
    }
    let next = char::decode_utf16(text[end.min(text.len())..].iter().copied()).next().and_then(|c| c.ok()).map_or(0, |c| c as u32);
    !within(COMBINING, next)
}

/// The face's simple glyphs, a bit per glyph (DirectWrite's glyph coverage read).
pub(crate) fn simple_glyphs(face: &ttf_parser::Face) -> Vec<u32> {
    let n = face.number_of_glyphs();
    let mut cand = vec![0u32; (n as usize).div_ceil(32)];
    let (mut lo, mut hi) = (u16::MAX, 0u16);
    if let Some(cmap) = face.tables().cmap {
        for sub in cmap.subtables.into_iter().filter(|s| s.is_unicode()) {
            sub.codepoints(|cp| {
                if within(COMPLEX, cp) {
                    return;
                }
                let g = char::from_u32(cp).and_then(|c| face.glyph_index(c)).map_or(0, |g| g.0);
                if g != 0 && g < n {
                    cand[g as usize / 32] |= 1 << (g % 32);
                    lo = lo.min(g);
                    hi = hi.max(g);
                }
            });
        }
    }
    let mut out = cand.clone();
    for (tag, feats) in [(b"GSUB", &["rlig", "locl", "ccmp", "calt", "liga", "clig", "rvrn"][..]), (b"GPOS", &["kern", "mark", "mkmk", "dist"][..])] {
        let Some(t) = face.raw_face().table(ttf_parser::Tag::from_bytes(tag)) else { continue };
        let mut w = Walk { t, gsub: tag == b"GSUB", lo, hi, cand: &cand, out: &mut out };
        if w.table(feats).is_none() {
            // A table it cannot read leaves no glyph simple (DirectWrite's file-format failure).
            for g in lo..=hi.max(lo) {
                if hi >= lo && cand[g as usize / 32] >> (g % 32) & 1 != 0 {
                    out[g as usize / 32] &= !(1 << (g % 32));
                }
            }
        }
    }
    out
}

struct Walk<'a> {
    t: &'a [u8],
    gsub: bool,
    lo: u16,
    hi: u16,
    cand: &'a [u32],
    out: &'a mut Vec<u32>,
}

impl Walk<'_> {
    fn u16(&self, o: usize) -> Option<u16> {
        self.t.get(o..o + 2).map(|b| u16::from_be_bytes([b[0], b[1]]))
    }
    fn u32(&self, o: usize) -> Option<u32> {
        self.t.get(o..o + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn is_cand(&self, g: u16) -> bool {
        self.cand.get(g as usize / 32).is_some_and(|w| w >> (g % 32) & 1 != 0)
    }
    fn clear(&mut self, g: u16) {
        if let Some(w) = self.out.get_mut(g as usize / 32) {
            *w &= !(1 << (g % 32));
        }
    }

    /// The table's lookups of `feats` and of every script's required feature, each subtable's coverage read.
    fn table(&mut self, feats: &[&str]) -> Option<()> {
        let (scripts, features, lookups) = (self.u16(4)? as usize, self.u16(6)? as usize, self.u16(8)? as usize);
        let (nl, nf, ns) = (self.u16(lookups)? as usize, self.u16(features)? as usize, self.u16(scripts)? as usize);
        if nl == 0 || nf == 0 || ns == 0 {
            return Some(());
        }
        if ns > 0x12C || nf > 0xFA0 || nl > 0xFA0 {
            return None;
        }
        let mut required = vec![false; nf];
        for s in 0..ns {
            let script = scripts + self.u16(scripts + 2 + s * 6 + 4)? as usize;
            let (def, nlang) = (self.u16(script)? as usize, self.u16(script + 2)? as usize);
            if nlang > 0x64 {
                return None;
            }
            let lang_systems = (def != 0).then_some(script + def).into_iter().chain((0..nlang).map(|l| self.u16(script + 4 + l * 6 + 4).map_or(usize::MAX, |o| script + o as usize)));
            for ls in lang_systems.collect::<Vec<_>>() {
                let req = self.u16(ls.checked_add(2)?)? as usize;
                if req != 0xFFFF && req < nf {
                    required[req] = true;
                }
            }
        }
        let mut on = vec![false; nl];
        for f in 0..nf {
            let rec = features + 2 + f * 6;
            let tag = self.t.get(rec..rec + 4)?;
            if !required[f] && !feats.iter().any(|t| t.as_bytes() == tag) {
                continue;
            }
            let feature = features + self.u16(rec + 4)? as usize;
            let count = self.u16(feature + 2)? as usize;
            if count > 0xFA0 {
                return None;
            }
            for i in 0..count {
                let l = self.u16(feature + 4 + i * 2)? as usize;
                if l < nl {
                    on[l] = true;
                }
            }
        }
        for l in (0..nl).filter(|&l| on[l]) {
            let lookup = lookups + self.u16(lookups + 2 + l * 2)? as usize;
            let (kind, subs) = (self.u16(lookup)?, self.u16(lookup + 4)? as usize);
            if subs > 0xFA0 {
                return None;
            }
            for s in 0..subs {
                let mut sub = lookup + self.u16(lookup + 6 + s * 2)? as usize;
                let mut kind = kind;
                if kind == if self.gsub { 7 } else { 9 } {
                    if self.u16(sub)? == 1 {
                        kind = self.u16(sub + 2)?;
                        sub += self.u32(sub + 4)? as usize;
                    }
                }
                self.subtable(kind, sub)?;
            }
        }
        Some(())
    }

    fn subtable(&mut self, kind: u16, sub: usize) -> Option<()> {
        let first = |w: &Self| w.u16(sub + 2).map(|o| sub + o as usize);
        match (self.gsub, kind) {
            (true, 1..=3) | (false, 1..=3) => {
                let c = first(self)?;
                self.coverage(c, true)?;
            }
            (true, 4) => self.ligature(sub)?,
            (true, 5) | (false, 7) => match self.u16(sub)? {
                1 | 2 => {
                    let c = first(self)?;
                    self.coverage(c, true)?;
                }
                3 => {
                    let n = self.u16(sub + 2)? as usize;
                    let covs = (0..n).map(|i| self.u16(sub + 6 + i * 2).map(|o| sub + o as usize)).collect::<Option<Vec<_>>>()?;
                    self.all_then_clear(&covs, &covs)?;
                }
                _ => {}
            },
            (true, 6) | (false, 8) => match self.u16(sub)? {
                1 | 2 => {
                    let c = first(self)?;
                    self.coverage(c, true)?;
                }
                3 => {
                    let mut o = sub + 2;
                    let mut lists = Vec::new();
                    for _ in 0..3 {
                        let n = self.u16(o)? as usize;
                        lists.push((0..n).map(|i| self.u16(o + 2 + i * 2).map(|x| sub + x as usize)).collect::<Option<Vec<_>>>()?);
                        o += 2 + n * 2;
                    }
                    let every: Vec<usize> = lists.concat();
                    self.all_then_clear(&every, &lists[1])?;
                }
                _ => {}
            },
            (true, 8) => {
                let c = first(self)?;
                self.coverage(c, false)?;
            }
            (false, 4..=6) => {
                if self.u16(sub)? == 1 {
                    let c = first(self)?;
                    self.coverage(c, true)?;
                }
            }
            _ => {}
        }
        Some(())
    }

    /// Whether the coverage at `c` holds a candidate glyph in range, clearing each such glyph when `clear`.
    fn coverage(&mut self, c: usize, clear: bool) -> Option<bool> {
        let (lo, hi) = (self.lo, self.hi);
        let mut hit = false;
        match self.u16(c)? {
            1 => {
                let n = self.u16(c + 2)? as usize;
                self.t.get(c + 4..c + 4 + n * 2)?;
                if n == 0 || self.u16(c + 4)? > hi || self.u16(c + 4 + (n - 1) * 2)? < lo {
                    return Some(false);
                }
                for i in 0..n {
                    let g = self.u16(c + 4 + i * 2)?;
                    if (lo..=hi).contains(&g) && self.is_cand(g) {
                        hit = true;
                        if !clear {
                            return Some(true);
                        }
                        self.clear(g);
                    }
                }
            }
            2 => {
                let n = self.u16(c + 2)? as usize;
                self.t.get(c + 4..c + 4 + n * 6)?;
                if n == 0 || self.u16(c + 4)? > hi || self.u16(c + 4 + (n - 1) * 6 + 2)? < lo {
                    return Some(false);
                }
                for i in 0..n {
                    let (a, b) = (self.u16(c + 4 + i * 6)?.max(lo), self.u16(c + 4 + i * 6 + 2)?.min(hi));
                    for g in a..=b.max(a) {
                        if g <= b && self.is_cand(g) {
                            hit = true;
                            if !clear {
                                return Some(true);
                            }
                            self.clear(g);
                        }
                    }
                }
            }
            _ => return Some(true),
        }
        Some(hit)
    }

    /// A coverage-based context: when each of `every` holds a candidate, the glyphs of `input` are cleared.
    fn all_then_clear(&mut self, every: &[usize], input: &[usize]) -> Option<()> {
        for &c in every {
            if !self.coverage(c, false)? {
                return Some(());
            }
        }
        for &c in input {
            self.coverage(c, true)?;
        }
        Some(())
    }

    /// A ligature substitution clears a candidate first glyph with every candidate component of its ligatures.
    fn ligature(&mut self, sub: usize) -> Option<()> {
        let cov = sub + self.u16(sub + 2)? as usize;
        if !self.coverage(cov, false)? {
            return Some(());
        }
        if self.u16(sub)? != 1 {
            self.coverage(cov, true)?;
            return Some(());
        }
        let sets = self.u16(sub + 4)? as usize;
        let fmt = self.u16(cov)?;
        for i in 0..sets {
            // The i-th covered glyph, ranges walked as DirectWrite walks them (each later range offset by the
            // ends before it, not by their sizes).
            let g = match fmt {
                1 => {
                    let n = self.u16(cov + 2)? as usize;
                    if i < n { self.u16(cov + 4 + i * 2)? } else { 0 }
                }
                2 => {
                    let n = self.u16(cov + 2)? as usize;
                    let mut k = i as u32;
                    let mut found = 0;
                    for r in 0..n {
                        let (a, b) = (self.u16(cov + 4 + r * 6)? as u32, self.u16(cov + 4 + r * 6 + 2)? as u32);
                        let g = k.wrapping_add(a);
                        if g <= b {
                            found = g as u16;
                            break;
                        }
                        k = k.wrapping_add(u32::MAX).wrapping_sub(b);
                    }
                    found
                }
                _ => 0,
            };
            if g > self.hi || g < self.lo || !self.is_cand(g) {
                continue;
            }
            let set = sub + self.u16(sub + 6 + i * 2)? as usize;
            let mut any = false;
            for l in 0..self.u16(set)? as usize {
                let lig = set + self.u16(set + 2 + l * 2)? as usize;
                let comps = (self.u16(lig + 2)? as usize).max(1);
                for k in 1..comps {
                    let c = self.u16(lig + 4 + (k - 1) * 2)?;
                    if (self.lo..=self.hi).contains(&c) && self.is_cand(c) {
                        self.clear(c);
                        any = true;
                    }
                }
            }
            if any {
                self.clear(g);
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tables_hold_their_classes() {
        assert!(super::within(super::NONSIMPLE_UNITS, 0x200D) && !super::within(super::NONSIMPLE_UNITS, 0x30C6));
        assert!(super::within(super::COMBINING, 0x301) && !super::within(super::COMBINING, 0x61));
        assert!(super::bidi_needed(&[0x5D0], false) && !super::bidi_needed(&[0x61, 0x65E5], false));
    }
}
