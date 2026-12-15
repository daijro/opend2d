//! Round 45: round 44's text scenes (ClearType, rich DrawTextLayout, hit tests, 25 locales) with drawing-effect
//! brushes on layout ranges, so a range's runs, underlines and strikethroughs draw with their own brush. Every seed in
//! [`EXT45_SEED`]..[`EXT45_END`] is built by [`gen_text45_scene`]; the range is closed like round 44's.

use super::*;

pub const EXT45_SEED: u64 = 45_000;
pub const EXT45_END: u64 = 46_000;

pub fn gen_text45_scene(seed: u64) -> Value {
    r44::gen_text_scene(seed, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every seed of the round builds a scene the scene reader accepts, and some of them carry an effect brush.
    #[test]
    fn round45_scenes_validate() {
        let dir = std::env::temp_dir().join(format!("r45-validate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut with_effect = 0;
        for s in EXT45_SEED..EXT45_END {
            let v = gen_text45_scene(s);
            with_effect += v["ops"].as_array().unwrap().iter().filter(|o| o["ranges"].as_array().is_some_and(|rs| rs.iter().any(|r| r.get("brush").is_some()))).count();
            let p = dir.join("s.json");
            std::fs::write(&p, serde_json::to_string(&v).unwrap()).unwrap();
            crate::read_scene(&p).unwrap_or_else(|e| panic!("seed {s}: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(with_effect > 100, "{with_effect} layouts with an effect range");
    }
}
