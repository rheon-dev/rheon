//! The restored shape of a KSWIN, at the ends of its level's range.

use super::*;

#[test]
fn a_level_of_0_or_1_is_not_sound() {
    let k = Kswin::new(KswinCfg::default());
    assert!(k.sound());
    for alpha in [0.0, 1.0, -0.5, f64::NAN] {
        let mut b = k.clone();
        b.alpha = alpha;
        assert!(!b.sound(), "{alpha}");
    }
}
