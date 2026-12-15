//! DirectWrite's number substitution analysis (`IDWriteTextAnalyzer::AnalyzeNumberSubstitution`): the digit runs a
//! number substitution of a given method and locale substitutes.

use unicode_bidi::{bidi_class, BidiClass};

/// The symbols a substitution puts in: its digits' zero (U+3007 the Han digits 〇一二三四五六七八九), its decimal
/// separator, its group separator and its percent sign, for each '0'-'9', '.', ',' and '%' (VM `GetGlyphs` under every
/// method for each of the 914 cultures Windows knows: the 36 distinct sets).
static PROFILES: &[(u32, char, char, char)] = &[
    (0x30, '.', ',', '%'), (0x30, ',', '\u{A0}', '%'), (0x660, '.', ',', '\u{66A}'),
    (0x660, '\u{66B}', '\u{66C}', '\u{66A}'), (0x660, ',', '.', '\u{66A}'), (0x30, ',', '.', '%'),
    (0x9E6, '.', ',', '%'), (0xF20, '.', ',', '%'), (0x966, '.', ',', '%'), (0x30, '.', '\u{2019}', '%'),
    (0x30, '.', '\u{A0}', '%'), (0x6F0, '/', ',', '\u{66A}'), (0x6F0, '\u{66B}', '\u{66C}', '\u{66A}'),
    (0x6F0, '.', ',', '\u{66A}'), (0x30, '.', '\u{2E41}', '%'), (0x30, ',', '\u{202F}', '%'), (0xAE6, '.', ',', '%'),
    (0xA9D0, ',', '.', '%'), (0x17E0, '.', ',', '%'), (0xCE6, '.', ',', '%'), (0x6F0, '.', '\u{60C}', '\u{66A}'),
    (0xED0, ',', '.', '%'), (0xED0, '.', ',', '%'), (0xD66, '.', ',', '%'), (0x1810, '.', ',', '%'),
    (0x1040, '.', ',', '%'), (0x7C0, '.', ',', '%'), (0xB66, '.', ',', '%'), (0xA66, '.', ',', '%'),
    (0x6F0, ',', '.', '\u{66A}'), (0xBE6, '.', ',', '%'), (0xC66, '.', ',', '%'), (0xE50, '.', ',', '%'),
    (0xA620, '.', ',', '%'), (0x30, ',', '\u{2019}', '%'), (0x3007, '.', ',', '%'),
];

/// Each locale whose substitution does anything, lowercase and sorted: bits 0-1 its culture's own method (1 national,
/// 2 contextual), bits 2-3 its contextual kind (1 after an Arabic letter, 2 where no letter precedes), bit 4 whether
/// national digits substitute, bit 5 whether traditional ones do; then its national and its traditional symbols in
/// [`PROFILES`] (VM `AnalyzeNumberSubstitution` and `GetGlyphs` under every method for each of the 914 cultures
/// Windows knows; the 338 left out substitute under none).
static LOCALES: &[(&str, u8, u8, u8)] = &[
    ("af", 56, 1, 1), ("af-na", 56, 1, 1), ("af-za", 56, 1, 1), ("agq", 56, 1, 1), ("agq-cm", 56, 1, 1),
    ("ar", 54, 2, 3), ("ar-001", 54, 2, 3), ("ar-ae", 54, 2, 3), ("ar-bh", 54, 2, 3), ("ar-dj", 54, 2, 3),
    ("ar-dz", 36, 0, 3), ("ar-eg", 54, 2, 3), ("ar-er", 54, 2, 3), ("ar-il", 54, 2, 3), ("ar-iq", 54, 2, 3),
    ("ar-jo", 54, 2, 3), ("ar-km", 54, 2, 3), ("ar-kw", 54, 2, 3), ("ar-lb", 54, 2, 3), ("ar-ly", 36, 0, 3),
    ("ar-ma", 36, 0, 3), ("ar-mr", 54, 4, 3), ("ar-om", 54, 2, 3), ("ar-ps", 54, 2, 3), ("ar-qa", 54, 2, 3),
    ("ar-sa", 54, 2, 3), ("ar-sd", 54, 2, 3), ("ar-so", 54, 2, 3), ("ar-ss", 54, 2, 3), ("ar-sy", 54, 2, 3),
    ("ar-td", 54, 2, 3), ("ar-tn", 36, 0, 3), ("ar-ye", 54, 2, 3), ("arn", 56, 5, 5), ("arn-cl", 56, 5, 5),
    ("as", 56, 6, 6), ("as-in", 56, 6, 6), ("ast", 56, 5, 5), ("ast-es", 56, 5, 5), ("az", 56, 5, 5),
    ("az-cyrl", 56, 1, 1), ("az-cyrl-az", 56, 1, 1), ("az-latn", 56, 5, 5), ("az-latn-az", 56, 5, 5), ("ba", 56, 1, 1),
    ("ba-ru", 56, 1, 1), ("bas", 56, 1, 1), ("bas-cm", 56, 1, 1), ("be", 56, 1, 1), ("be-by", 56, 1, 1),
    ("bg", 56, 1, 1), ("bg-bg", 56, 1, 1), ("bn", 57, 6, 6), ("bn-bd", 57, 6, 6), ("bn-in", 56, 6, 6), ("bo", 56, 7, 7),
    ("bo-cn", 56, 7, 7), ("bo-in", 56, 7, 7), ("br", 56, 1, 1), ("br-fr", 56, 1, 1), ("brx", 56, 8, 8),
    ("brx-in", 56, 8, 8), ("bs", 56, 5, 5), ("bs-cyrl", 56, 5, 5), ("bs-cyrl-ba", 56, 5, 5), ("bs-latn", 56, 5, 5),
    ("bs-latn-ba", 56, 5, 5), ("ca", 56, 5, 5), ("ca-ad", 56, 5, 5), ("ca-es", 56, 5, 5), ("ca-es-valencia", 56, 5, 5),
    ("ca-fr", 56, 5, 5), ("ca-it", 56, 5, 5), ("co", 56, 1, 1), ("co-fr", 56, 1, 1), ("cs", 56, 1, 1),
    ("cs-cz", 56, 1, 1), ("cu", 56, 1, 1), ("cu-ru", 56, 1, 1), ("cv", 56, 1, 1), ("cv-cyrl", 56, 1, 1),
    ("cv-cyrl-ru", 56, 1, 1), ("da", 56, 5, 5), ("da-dk", 56, 5, 5), ("da-gl", 56, 5, 5), ("de", 56, 5, 5),
    ("de-at", 56, 1, 1), ("de-be", 56, 5, 5), ("de-ch", 56, 9, 9), ("de-de", 56, 5, 5), ("de-it", 56, 5, 5),
    ("de-li", 56, 9, 9), ("de-lu", 56, 5, 5), ("dje", 56, 10, 10), ("dje-ne", 56, 10, 10), ("doi", 56, 8, 8),
    ("doi-deva", 56, 8, 8), ("doi-deva-in", 56, 8, 8), ("dsb", 56, 5, 5), ("dsb-de", 56, 5, 5), ("dua", 56, 1, 1),
    ("dua-cm", 56, 1, 1), ("dyo", 56, 1, 1), ("dyo-sn", 56, 1, 1), ("dz", 57, 7, 7), ("dz-bt", 57, 7, 7),
    ("el", 56, 5, 5), ("el-cy", 56, 5, 5), ("el-gr", 56, 5, 5), ("en-at", 16, 5, 0), ("en-be", 16, 5, 0),
    ("en-ch", 16, 9, 0), ("en-de", 16, 5, 0), ("en-dk", 16, 5, 0), ("en-fi", 16, 1, 0), ("en-id", 16, 5, 0),
    ("en-nl", 16, 5, 0), ("en-se", 16, 1, 0), ("en-si", 16, 5, 0), ("en-za", 16, 1, 0), ("eo", 56, 1, 1),
    ("eo-001", 56, 1, 1), ("es", 56, 5, 5), ("es-ar", 56, 5, 5), ("es-bo", 56, 5, 5), ("es-cl", 56, 5, 5),
    ("es-co", 56, 5, 5), ("es-cr", 56, 1, 1), ("es-ec", 56, 5, 5), ("es-es", 56, 5, 5), ("es-gq", 56, 5, 5),
    ("es-ph", 56, 5, 5), ("es-py", 56, 5, 5), ("es-uy", 56, 5, 5), ("es-ve", 56, 5, 5), ("et", 56, 1, 1),
    ("et-ee", 56, 1, 1), ("eu", 56, 5, 5), ("eu-es", 56, 5, 5), ("ewo", 56, 1, 1), ("ewo-cm", 56, 1, 1),
    ("fa", 54, 11, 12), ("fa-af", 53, 13, 12), ("fa-ir", 54, 11, 12), ("ff", 56, 1, 1), ("ff-adlm", 57, 14, 14),
    ("ff-adlm-bf", 57, 14, 14), ("ff-adlm-cm", 57, 14, 14), ("ff-adlm-gh", 57, 14, 14), ("ff-adlm-gm", 57, 14, 14),
    ("ff-adlm-gn", 57, 14, 14), ("ff-adlm-gw", 57, 14, 14), ("ff-adlm-lr", 57, 14, 14), ("ff-adlm-mr", 57, 14, 14),
    ("ff-adlm-ne", 57, 14, 14), ("ff-adlm-ng", 57, 14, 14), ("ff-adlm-sl", 57, 14, 14), ("ff-adlm-sn", 57, 14, 14),
    ("ff-latn", 56, 1, 1), ("ff-latn-bf", 56, 1, 1), ("ff-latn-cm", 56, 1, 1), ("ff-latn-gh", 56, 1, 1),
    ("ff-latn-gm", 56, 1, 1), ("ff-latn-gn", 56, 1, 1), ("ff-latn-gw", 56, 1, 1), ("ff-latn-lr", 56, 1, 1),
    ("ff-latn-mr", 56, 1, 1), ("ff-latn-ne", 56, 1, 1), ("ff-latn-ng", 56, 1, 1), ("ff-latn-sl", 56, 1, 1),
    ("ff-latn-sn", 56, 1, 1), ("fi", 56, 1, 1), ("fi-fi", 56, 1, 1), ("fo", 56, 5, 5), ("fo-dk", 56, 5, 5),
    ("fo-fo", 56, 5, 5), ("fr", 56, 15, 15), ("fr-029", 56, 15, 15), ("fr-be", 56, 5, 5), ("fr-bf", 56, 15, 15),
    ("fr-bi", 56, 15, 15), ("fr-bj", 56, 15, 15), ("fr-bl", 56, 15, 15), ("fr-ca", 56, 1, 1), ("fr-cd", 56, 15, 15),
    ("fr-cf", 56, 15, 15), ("fr-cg", 56, 15, 15), ("fr-ch", 56, 15, 15), ("fr-ci", 56, 15, 15), ("fr-cm", 56, 15, 15),
    ("fr-dj", 56, 15, 15), ("fr-dz", 56, 15, 15), ("fr-fr", 56, 15, 15), ("fr-ga", 56, 15, 15), ("fr-gf", 56, 15, 15),
    ("fr-gn", 56, 15, 15), ("fr-gp", 56, 15, 15), ("fr-gq", 56, 15, 15), ("fr-ht", 56, 15, 15), ("fr-km", 56, 15, 15),
    ("fr-lu", 56, 5, 5), ("fr-ma", 56, 5, 5), ("fr-mc", 56, 15, 15), ("fr-mf", 56, 15, 15), ("fr-mg", 56, 15, 15),
    ("fr-ml", 56, 15, 15), ("fr-mq", 56, 15, 15), ("fr-mr", 56, 15, 15), ("fr-mu", 56, 15, 15), ("fr-nc", 56, 15, 15),
    ("fr-ne", 56, 15, 15), ("fr-pf", 56, 15, 15), ("fr-pm", 56, 15, 15), ("fr-re", 56, 15, 15), ("fr-rw", 56, 15, 15),
    ("fr-sc", 56, 15, 15), ("fr-sn", 56, 15, 15), ("fr-sy", 56, 15, 15), ("fr-td", 56, 15, 15), ("fr-tg", 56, 15, 15),
    ("fr-tn", 56, 15, 15), ("fr-vu", 56, 15, 15), ("fr-wf", 56, 15, 15), ("fr-yt", 56, 15, 15), ("fur", 56, 5, 5),
    ("fur-it", 56, 5, 5), ("fy", 56, 5, 5), ("fy-nl", 56, 5, 5), ("gl", 56, 5, 5), ("gl-es", 56, 5, 5),
    ("gn", 56, 5, 5), ("gn-py", 56, 5, 5), ("gsw", 56, 9, 9), ("gsw-ch", 56, 9, 9), ("gsw-fr", 56, 1, 1),
    ("gsw-li", 56, 9, 9), ("gu", 56, 16, 16), ("gu-in", 56, 16, 16), ("hi", 56, 8, 8), ("hi-in", 56, 8, 8),
    ("hi-latn", 40, 0, 8), ("hi-latn-in", 40, 0, 8), ("hr", 56, 5, 5), ("hr-ba", 56, 5, 5), ("hr-hr", 56, 5, 5),
    ("hsb", 56, 5, 5), ("hsb-de", 56, 5, 5), ("hu", 56, 1, 1), ("hu-hu", 56, 1, 1), ("ia", 56, 5, 5),
    ("ia-001", 56, 5, 5), ("id", 56, 5, 5), ("id-id", 56, 5, 5), ("is", 56, 5, 5), ("is-is", 56, 5, 5),
    ("it", 56, 5, 5), ("it-ch", 56, 9, 9), ("it-it", 56, 5, 5), ("it-sm", 56, 5, 5), ("it-va", 56, 5, 5),
    ("jgo", 56, 5, 5), ("jgo-cm", 56, 5, 5), ("jv", 56, 5, 5), ("jv-java", 56, 17, 17), ("jv-java-id", 56, 17, 17),
    ("jv-latn", 56, 5, 5), ("jv-latn-id", 56, 5, 5), ("ka", 56, 1, 1), ("ka-ge", 56, 1, 1), ("kab", 56, 1, 1),
    ("kab-dz", 56, 1, 1), ("kea", 56, 1, 1), ("kea-cv", 56, 1, 1), ("kgp", 56, 5, 5), ("kgp-latn", 56, 5, 5),
    ("kgp-latn-br", 56, 5, 5), ("khq", 56, 10, 10), ("khq-ml", 56, 10, 10), ("kk", 56, 1, 1), ("kk-kz", 56, 1, 1),
    ("kkj", 56, 5, 5), ("kkj-cm", 56, 5, 5), ("kl", 56, 5, 5), ("kl-gl", 56, 5, 5), ("km", 57, 18, 18),
    ("km-kh", 57, 18, 18), ("kn", 56, 19, 19), ("kn-in", 56, 19, 19), ("kok", 56, 8, 8), ("kok-in", 56, 8, 8),
    ("ks", 53, 20, 20), ("ks-arab", 53, 20, 20), ("ks-arab-in", 53, 20, 20), ("ks-deva", 56, 8, 8),
    ("ks-deva-in", 56, 8, 8), ("ksf", 56, 1, 1), ("ksf-cm", 56, 1, 1), ("ksh", 56, 1, 1), ("ksh-de", 56, 1, 1),
    ("ku", 54, 2, 2), ("ku-arab", 54, 2, 2), ("ku-arab-iq", 54, 2, 2), ("ku-arab-ir", 54, 2, 2), ("ky", 56, 1, 1),
    ("ky-kg", 56, 1, 1), ("la", 56, 1, 1), ("la-va", 56, 1, 1), ("lb", 56, 1, 1), ("lb-lu", 56, 1, 1), ("ln", 56, 5, 5),
    ("ln-ao", 56, 5, 5), ("ln-cd", 56, 5, 5), ("ln-cf", 56, 5, 5), ("ln-cg", 56, 5, 5), ("lo", 56, 21, 22),
    ("lo-la", 56, 21, 22), ("lrc", 53, 13, 13), ("lrc-iq", 53, 13, 13), ("lrc-ir", 53, 13, 13), ("lt", 56, 1, 1),
    ("lt-lt", 56, 1, 1), ("lu", 56, 5, 5), ("lu-cd", 56, 5, 5), ("lv", 56, 1, 1), ("lv-lv", 56, 1, 1),
    ("mai", 56, 8, 8), ("mai-in", 56, 8, 8), ("mfe", 56, 10, 10), ("mfe-mu", 56, 10, 10), ("mgh", 56, 5, 5),
    ("mgh-mz", 56, 5, 5), ("mk", 56, 5, 5), ("mk-mk", 56, 5, 5), ("ml", 56, 23, 23), ("ml-in", 56, 23, 23),
    ("mn-mong", 40, 0, 24), ("mn-mong-cn", 40, 0, 24), ("mn-mong-mn", 40, 0, 24), ("mr", 56, 8, 8), ("mr-in", 56, 8, 8),
    ("ms-bn", 56, 5, 5), ("ms-id", 56, 5, 5), ("mua", 56, 5, 5), ("mua-cm", 56, 5, 5), ("my", 57, 25, 25),
    ("my-mm", 57, 25, 25), ("mzn", 53, 13, 13), ("mzn-ir", 53, 13, 13), ("nb", 56, 1, 1), ("nb-no", 56, 1, 1),
    ("nb-sj", 56, 1, 1), ("nds", 56, 5, 5), ("nds-de", 56, 5, 5), ("nds-nl", 56, 5, 5), ("ne", 56, 8, 8),
    ("ne-in", 57, 8, 8), ("ne-np", 56, 8, 8), ("nl", 56, 5, 5), ("nl-aw", 56, 5, 5), ("nl-be", 56, 5, 5),
    ("nl-bq", 56, 5, 5), ("nl-cw", 56, 5, 5), ("nl-nl", 56, 5, 5), ("nl-sr", 56, 5, 5), ("nl-sx", 56, 5, 5),
    ("nmg", 56, 1, 1), ("nmg-cm", 56, 1, 1), ("nn", 56, 1, 1), ("nn-no", 56, 1, 1), ("nnh", 56, 5, 5),
    ("nnh-cm", 56, 5, 5), ("no", 56, 1, 1), ("nqo", 57, 26, 26), ("nqo-gn", 57, 26, 26), ("nr", 56, 1, 1),
    ("nr-za", 56, 1, 1), ("nso", 56, 10, 10), ("nso-za", 56, 10, 10), ("oc", 56, 1, 1), ("oc-fr", 56, 1, 1),
    ("or", 56, 27, 27), ("or-in", 56, 27, 27), ("os", 56, 1, 1), ("os-ge", 56, 1, 1), ("os-ru", 56, 1, 1),
    ("pa", 56, 28, 28), ("pa-arab", 57, 13, 28), ("pa-arab-pk", 57, 13, 28), ("pa-guru", 56, 28, 28),
    ("pa-in", 56, 28, 28), ("pl", 56, 1, 1), ("pl-pl", 56, 1, 1), ("prg", 56, 1, 1), ("prg-001", 56, 1, 1),
    ("ps", 53, 29, 12), ("ps-af", 53, 29, 12), ("ps-pk", 53, 29, 12), ("pt", 56, 5, 5), ("pt-ao", 56, 1, 1),
    ("pt-br", 56, 5, 5), ("pt-ch", 56, 1, 1), ("pt-cv", 56, 1, 1), ("pt-gq", 56, 1, 1), ("pt-gw", 56, 1, 1),
    ("pt-lu", 56, 1, 1), ("pt-mo", 56, 1, 1), ("pt-mz", 56, 1, 1), ("pt-pt", 56, 1, 1), ("pt-st", 56, 1, 1),
    ("pt-tl", 56, 1, 1), ("quz", 56, 5, 5), ("quz-bo", 56, 5, 5), ("quz-ec", 56, 5, 5), ("rm", 56, 9, 9),
    ("rm-ch", 56, 9, 9), ("rn", 56, 5, 5), ("rn-bi", 56, 5, 5), ("ro", 56, 5, 5), ("ro-md", 56, 5, 5),
    ("ro-ro", 56, 5, 5), ("ru", 56, 1, 1), ("ru-by", 56, 1, 1), ("ru-kg", 56, 1, 1), ("ru-kz", 56, 1, 1),
    ("ru-md", 56, 1, 1), ("ru-ru", 56, 1, 1), ("ru-ua", 56, 1, 1), ("rw", 56, 5, 5), ("rw-rw", 56, 5, 5),
    ("sa", 57, 8, 8), ("sa-in", 57, 8, 8), ("sah", 56, 1, 1), ("sah-ru", 56, 1, 1), ("sc", 56, 5, 5),
    ("sc-latn", 56, 5, 5), ("sc-latn-it", 56, 5, 5), ("sd", 53, 13, 13), ("sd-arab", 53, 13, 13),
    ("sd-arab-pk", 53, 13, 13), ("se", 56, 1, 1), ("se-fi", 56, 1, 1), ("se-no", 56, 1, 1), ("se-se", 56, 1, 1),
    ("seh", 56, 5, 5), ("seh-mz", 56, 5, 5), ("ses", 56, 10, 10), ("ses-ml", 56, 10, 10), ("sg", 56, 5, 5),
    ("sg-cf", 56, 5, 5), ("shi", 56, 1, 1), ("shi-latn", 56, 1, 1), ("shi-latn-ma", 56, 1, 1), ("shi-tfng", 56, 1, 1),
    ("shi-tfng-ma", 56, 1, 1), ("sk", 56, 1, 1), ("sk-sk", 56, 1, 1), ("sl", 56, 5, 5), ("sl-si", 56, 5, 5),
    ("sma", 56, 1, 1), ("sma-no", 56, 1, 1), ("sma-se", 56, 1, 1), ("smj", 56, 1, 1), ("smj-no", 56, 1, 1),
    ("smj-se", 56, 1, 1), ("smn", 56, 1, 1), ("smn-fi", 56, 1, 1), ("sms", 56, 1, 1), ("sms-fi", 56, 1, 1),
    ("sq", 56, 1, 1), ("sq-al", 56, 1, 1), ("sq-mk", 56, 1, 1), ("sq-xk", 56, 1, 1), ("sr", 56, 5, 5),
    ("sr-cyrl", 56, 5, 5), ("sr-cyrl-ba", 56, 5, 5), ("sr-cyrl-me", 56, 5, 5), ("sr-cyrl-rs", 56, 5, 5),
    ("sr-cyrl-xk", 56, 5, 5), ("sr-latn", 56, 5, 5), ("sr-latn-ba", 56, 5, 5), ("sr-latn-me", 56, 5, 5),
    ("sr-latn-rs", 56, 5, 5), ("sr-latn-xk", 56, 5, 5), ("ss", 56, 1, 1), ("ss-sz", 56, 1, 1), ("ss-za", 56, 1, 1),
    ("st", 56, 1, 1), ("st-ls", 56, 1, 1), ("st-za", 56, 1, 1), ("su", 56, 5, 5), ("su-latn", 56, 5, 5),
    ("su-latn-id", 56, 5, 5), ("sv", 56, 1, 1), ("sv-ax", 56, 1, 1), ("sv-fi", 56, 1, 1), ("sv-se", 56, 1, 1),
    ("sw-cd", 56, 5, 5), ("syr", 36, 0, 3), ("syr-sy", 36, 0, 3), ("ta", 56, 30, 30), ("ta-in", 56, 30, 30),
    ("ta-lk", 56, 30, 30), ("ta-my", 56, 30, 30), ("ta-sg", 56, 30, 30), ("te", 56, 31, 31), ("te-in", 56, 31, 31),
    ("tg", 56, 1, 1), ("tg-cyrl", 56, 1, 1), ("tg-cyrl-tj", 56, 1, 1), ("th", 56, 32, 32), ("th-th", 56, 32, 32),
    ("tk", 56, 1, 1), ("tk-tm", 56, 1, 1), ("tn", 56, 10, 10), ("tn-bw", 56, 10, 10), ("tn-za", 56, 10, 10),
    ("tr", 56, 5, 5), ("tr-cy", 56, 5, 5), ("tr-tr", 56, 5, 5), ("ts", 56, 1, 1), ("ts-za", 56, 1, 1), ("tt", 56, 1, 1),
    ("tt-ru", 56, 1, 1), ("twq", 56, 10, 10), ("twq-ne", 56, 10, 10), ("tzm", 56, 1, 1), ("tzm-arab", 54, 2, 2),
    ("tzm-arab-ma", 54, 2, 2), ("tzm-latn", 56, 1, 1), ("tzm-latn-dz", 56, 1, 1), ("tzm-latn-ma", 56, 1, 1),
    ("tzm-tfng", 56, 1, 1), ("tzm-tfng-ma", 56, 1, 1), ("ug", 36, 0, 3), ("ug-cn", 36, 0, 3), ("uk", 56, 1, 1),
    ("uk-ua", 56, 1, 1), ("ur", 52, 13, 12), ("ur-in", 53, 13, 12), ("ur-pk", 52, 13, 12), ("uz", 56, 1, 1),
    ("uz-arab", 53, 29, 29), ("uz-arab-af", 53, 29, 29), ("uz-cyrl", 56, 1, 1), ("uz-cyrl-uz", 56, 1, 1),
    ("uz-latn", 56, 1, 1), ("uz-latn-uz", 56, 1, 1), ("vai", 56, 33, 33), ("vai-latn", 56, 33, 33),
    ("vai-latn-lr", 56, 33, 33), ("vai-vaii", 56, 33, 33), ("vai-vaii-lr", 56, 33, 33), ("ve", 56, 1, 1),
    ("ve-za", 56, 1, 1), ("vi", 56, 5, 5), ("vi-vn", 56, 5, 5), ("wae", 56, 34, 34), ("wae-ch", 56, 34, 34),
    ("wal", 56, 9, 9), ("wal-et", 56, 9, 9), ("wo", 56, 5, 5), ("wo-sn", 56, 5, 5), ("xh", 56, 10, 10),
    ("xh-za", 56, 10, 10), ("yav", 56, 1, 1), ("yav-cm", 56, 1, 1), ("yrl", 56, 5, 5), ("yrl-latn", 56, 5, 5),
    ("yrl-latn-br", 56, 5, 5), ("yrl-latn-co", 56, 5, 5), ("yrl-latn-ve", 56, 5, 5), ("zgh", 56, 1, 1),
    ("zgh-tfng", 56, 1, 1), ("zgh-tfng-ma", 56, 1, 1), ("zh-hans-hk", 56, 35, 35), ("zh-hans-mo", 56, 35, 35),
];

/// What a substitution does: nothing, every digit run, or the runs its context picks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    None,
    National,
    /// After an Arabic letter (true), or where no letter precedes in the paragraph (false).
    Contextual(bool),
}

/// A locale's entry in [`LOCALES`]: the name as given, Central Kurdish under its Windows name (`ckb` is `ku-Arab`), and a
/// name the table lacks by its shorter prefixes (VM: `ckb-iq` substitutes as `ku-Arab-IQ` does).
fn entry(locale: &str) -> (u8, u8, u8) {
    let mut name = locale.to_ascii_lowercase();
    if let Some(rest) = name.strip_prefix("ckb") {
        name = format!("ku-arab{rest}");
    }
    loop {
        if let Ok(i) = LOCALES.binary_search_by(|e| e.0.cmp(name.as_str())) {
            let (_, b, n, t) = LOCALES[i];
            return (b, n, t);
        }
        match name.rfind('-') {
            Some(k) => name.truncate(k),
            None => return (0, 0, 0),
        }
    }
}

fn mode(method: u32, locale: &str) -> Mode {
    let b = entry(locale).0;
    let contextual = match (b >> 2) & 3 {
        1 => Mode::Contextual(true),
        2 => Mode::Contextual(false),
        _ => Mode::None,
    };
    match method {
        0 => match b & 3 {
            1 => Mode::National,
            2 => contextual,
            _ => Mode::None,
        },
        1 => contextual,
        3 if b & 0x10 != 0 => Mode::National,
        4 if b & 0x20 != 0 => Mode::National,
        _ => Mode::None,
    }
}

/// The runs, UTF-16 position and length, a substitution of `method` and `locale` substitutes in `units`: European digits,
/// joined across a single '.' or ',' between two of them and by a '%' after them; under a contextual substitution only
/// those after an Arabic letter, or where no letter precedes them in the paragraph, by the locale (VM
/// `AnalyzeNumberSubstitution`: '12,345.67' one run, '1:5', '1 5' and '$12' not joined, '1%' joined; contextual 'abc
/// مرحبا 123' substituted in Arabic, '(123)' and 'abc\n123' where no letter precedes).
pub fn substitution_runs(units: &[u16], method: u32, locale: &str) -> Vec<(u32, u32)> {
    let mode = mode(method, locale);
    if mode == Mode::None {
        return Vec::new();
    }
    let mut chars: Vec<(u32, u32, char)> = Vec::with_capacity(units.len());
    let mut pos = 0u32;
    for r in char::decode_utf16(units.iter().copied()) {
        let (len, ch) = r.map_or((1, '\u{FFFD}'), |c| (c.len_utf16() as u32, c));
        chars.push((pos, len, ch));
        pos += len;
    }
    let digit = |i: usize| chars.get(i).is_some_and(|c| c.2.is_ascii_digit());
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !digit(i) {
            i += 1;
            continue;
        }
        let start = i;
        while digit(i) || (matches!(chars.get(i).map(|c| c.2), Some('.' | ',')) && digit(i - 1) && digit(i + 1)) {
            i += 1;
        }
        if chars.get(i).is_some_and(|c| c.2 == '%') {
            i += 1;
        }
        let substitutes = match mode {
            Mode::Contextual(arabic) => {
                let before = chars[..start].iter().rev().take_while(|c| bidi_class(c.2) != BidiClass::B).map(|c| bidi_class(c.2)).find(|k| matches!(k, BidiClass::L | BidiClass::R | BidiClass::AL));
                if arabic { before == Some(BidiClass::AL) } else { before.is_none() }
            }
            _ => true,
        };
        if substitutes {
            let (p, end) = (chars[start].0, chars[i - 1].0 + chars[i - 1].1);
            out.push((p, end - p));
        }
    }
    out
}

/// The text `GetGlyphs` shapes under a substitution of `method` and `locale`: when the substitution does anything, every
/// '0'-'9' becomes the national or traditional digit, '.' the decimal separator, ',' the group separator and '%' the
/// percent sign, wherever they stand, the context a contextual substitution reads not consulted; FROM_CULTURE takes the
/// culture's own method's symbols and CONTEXTUAL the traditional ones (VM `GetGlyphs`: ar-EG CONTEXTUAL 'a1b2 3.4 5:6'
/// is 'a١b٢ ٣٫٤ ٥:٦' and 'a.b' 'a٫b'; de-DE NATIONAL '1.2,3' is '1,2.3'; pa-Arab TRADITIONAL Gurmukhi digits).
pub fn substitute(units: &mut [u16], method: u32, locale: &str) {
    let (b, national, traditional) = entry(locale);
    let traditional_set = match method {
        0 => match b & 3 {
            1 => false,
            2 => true,
            _ => return,
        },
        1 if b & 0xC != 0 => true,
        3 if b & 0x10 != 0 => false,
        4 if b & 0x20 != 0 => true,
        _ => return,
    };
    let (zero, decimal, group, percent) = PROFILES[if traditional_set { traditional } else { national } as usize];
    const HAN: [u16; 10] = [0x3007, 0x4E00, 0x4E8C, 0x4E09, 0x56DB, 0x4E94, 0x516D, 0x4E03, 0x516B, 0x4E5D];
    for u in units.iter_mut() {
        *u = match *u {
            d @ 0x30..=0x39 if zero == 0x3007 => HAN[(d - 0x30) as usize],
            d @ 0x30..=0x39 => (zero + (d - 0x30) as u32) as u16,
            0x2E => decimal as u16,
            0x2C => group as u16,
            0x25 => percent as u16,
            other => other,
        };
    }
}
