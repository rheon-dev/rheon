//! Which flat fields are read whatever their value.

use super::*;

/// The weights, `weight_sum` and each target's, are reported as they are on
/// every processed row; every other field is null where its value is not
/// finite.
#[test]
fn only_the_weights_are_valid_whatever_their_value() {
    let shape = Shape {
        n_models: 2,
        nc: 1,
        m: 1,
        per_model: 1,
        n_levels: 1,
        n_conf_levels: 1,
        n_scores: 1,
        k: 1,
        ks_units: 1,
    };
    let all = |src: Source| FlatLoc::of(&shape, &src).expect("a flat field").all;
    for i in 0..2 {
        assert!(all(Source::NEff(i)), "weight_sum {i}");
        assert!(all(Source::TargetWeight(i)), "target weight {i}");
        assert!(!all(Source::Settled(i)) && !all(Source::Pred(i)));
        assert!(!all(Source::Inflation(i)) && !all(Source::LamSelected(i)));
    }
}
