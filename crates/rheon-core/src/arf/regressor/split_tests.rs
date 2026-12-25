//! How a member's bytes are split between its tree and a background tree.

use super::*;

/// Half each where the tree fits its half; a tree past its half keeps what it
/// holds and the background tree has the rest, never less than a root leaf
/// needs where the budget has that much.
#[test]
fn a_tree_past_its_half_leaves_the_background_the_rest() {
    let cfg = ArfRegressorCfg {
        n_features: 2,
        n_models: 1,
        max_features: ArfMaxFeatures::All,
        adwin_delta: None,
        warning_delta: None,
        ..Default::default()
    };
    let stream = cfg.draw_stream();
    let mut member = ArfRegMember::new(&cfg, stream, 0);
    let mut seq = 0;
    member.background = Some(ArfRegTree::new(&cfg, stream, 0, &mut seq));
    assert_eq!(member.split_caps(&cfg, 100_001), (50_001, 50_000));
    let min = cfg.min_tree_bytes();
    // A tree three root leaves wide, or more.
    while member.tree.struct_bytes(&cfg) <= 3 * min {
        let leaf = ArfRegLeaf::new(
            0,
            TargetVar::default(),
            0.0,
            cfg.effective_max_depth(),
            vec![0, 1],
            None,
            cfg.merit_preprune,
            Vec::new(),
        );
        member.tree.leaves.push(leaf);
    }
    let big = member.tree.struct_bytes(&cfg);
    let budget = big + min + 100;
    assert_eq!(member.split_caps(&cfg, budget), (big, min + 100));
    let budget = big + min - 100;
    assert_eq!(member.split_caps(&cfg, budget), (budget - min, min));
}
