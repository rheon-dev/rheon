//! Core state fixture cases for learned `limits` (`learned_limits`, `warm_buf`,
//! and `explicit_oob`) on `HalfSpaceTrees`. Kept apart from `cases/mod.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

pub(super) fn learned() -> Case {
    Case {
        name: "half_space_trees_learned",
        variant: "HalfSpaceTrees",
        build: || {
            Box::new(Model::<HalfSpaceTrees>(
                HalfSpaceTrees::new(HalfSpaceTreesCfg {
                    limits: vec![None; K],
                    ..half_space_trees_cfg()
                })
                .unwrap(),
            ))
        },
        restore: restore::<HalfSpaceTrees>,
        n_features: K,
        targets: Targets::None,
        before: 40,
    }
}

pub(super) fn learned_warming() -> Case {
    Case {
        name: "half_space_trees_learned_warming",
        variant: "HalfSpaceTrees",
        build: || {
            let limits = (0..K)
                .map(|j| if j == 0 { Some((0.0, 0.01)) } else { None })
                .collect();
            Box::new(Model::<HalfSpaceTrees>(
                HalfSpaceTrees::new(HalfSpaceTreesCfg {
                    limits,
                    ..half_space_trees_cfg()
                })
                .unwrap(),
            ))
        },
        restore: restore::<HalfSpaceTrees>,
        n_features: K,
        targets: Targets::None,
        before: 8,
    }
}
