//! Round 56, a further text confirmation round: every seed in [`EXT56_SEED`]..[`EXT56_END`] is a text scene from one of the
//! existing text generators, on fresh seeds none of them was fixed against, as rounds 48 to 51 are. Each quarter takes
//! one generator: round 25's text scenes, then rounds 43, 44 and 45. No new op types. The range is closed.

use super::*;

pub const EXT56_SEED: u64 = 63_000;
pub const EXT56_END: u64 = 65_000;

pub fn gen_text56_scene(seed: u64) -> Value {
    match (seed - EXT56_SEED) / 500 {
        0 => gen_text_scene(seed),
        1 => r43::gen_text43_scene(seed),
        2 => r44::gen_text44_scene(seed),
        _ => r45::gen_text45_scene(seed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every seed of the round builds a scene the scene reader accepts, and each quarter draws text.
    #[test]
    fn round56_scenes_validate() {
        let dir = std::env::temp_dir().join(format!("r56-validate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for s in EXT56_SEED..EXT56_END {
            let v = gen_text56_scene(s);
            let p = dir.join("s.json");
            std::fs::write(&p, serde_json::to_string(&v).unwrap()).unwrap();
            crate::read_scene(&p).unwrap_or_else(|e| panic!("seed {s}: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
        for q in 0..4 {
            let text = (EXT56_SEED + q * 500..EXT56_SEED + (q + 1) * 500)
                .filter(|&s| gen_text56_scene(s)["ops"].as_array().unwrap().iter().any(|o| o["op"].as_str().is_some_and(|op| op == "text" || op == "text_layout" || op.ends_with("glyph_run"))))
                .count();
            assert!(text > 400, "quarter {q}: {text} scenes with text");
        }
    }
}
