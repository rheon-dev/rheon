//! Core state fixture case for drift adaptation by capped alternate
//! subtrees (`alternates`, PLAN 735) on `HoeffdingTreeClassifier`: its
//! stream's classes move on by one once the tree holds `FLIP_WEIGHT` of
//! weight, so the saved state holds every branch's watch, a live
//! alternate and its race, and the drift counters. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's source-size cap.

use super::*;

/// The weight after which the stream's classes move on: read from the
/// model's own `n_eff`, so a restored model moves on where the saved one
/// would have.
const FLIP_WEIGHT: f64 = 300.0;

struct Drifting(HoeffdingTreeClassifier);

fn drifted(m: &HoeffdingTreeClassifier, y: &[Option<f64>]) -> Vec<Option<f64>> {
    if m.n_eff() <= FLIP_WEIGHT {
        return y.to_vec();
    }
    y.iter().map(|v| v.map(|c| (c + 1.0) % 3.0)).collect()
}

impl Run for Drifting {
    fn step(&mut self, r: &Row) -> Out {
        let y = drifted(&self.0, &r.y);
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

pub(super) fn case() -> Case {
    Case {
        name: "hoeffding_tree_classifier_alternates",
        variant: "HoeffdingTreeClassifier",
        build: || {
            Box::new(Drifting(
                HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                    alternates: Some(AlternateCfg {
                        share: 0.4,
                        drift_delta: 0.05,
                        switch_significance: 0.2,
                    }),
                    ..hoeffding_tree_classifier_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: |s| {
            HoeffdingTreeClassifier::restore(s)
                .map(|m| Box::new(Drifting(m)) as Box<dyn Run>)
                .map_err(|e| e.to_string())
        },
        n_features: K,
        targets: Targets::Class(3),
        before: 600,
    }
}
