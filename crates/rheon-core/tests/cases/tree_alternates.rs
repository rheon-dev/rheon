//! Core state fixture case for drift adaptation by capped alternate
//! subtrees (`alternates`, PLAN 735) on `HoeffdingTreeClassifier`: its
//! stream's classes move on by one each time the tree has taken
//! `FLIP_WEIGHT` more weight, so the saved state holds every node's watch
//! with rise and fall prefixes apart, live alternates on a branch and on a
//! leaf with their races, and the drift counters. Kept apart from
//! `cases/mod.rs` to hold that file under the repository's source-size cap.

use super::*;

/// The weight each step of the stream's classes lasts: read from the
/// model's own `n_eff`, so a restored model moves on where the saved one
/// would have.
const FLIP_WEIGHT: f64 = 300.0;

struct Drifting(HoeffdingTreeClassifier);

fn drifted(m: &HoeffdingTreeClassifier, y: &[Option<f64>]) -> Vec<Option<f64>> {
    let shift = (m.n_eff() / FLIP_WEIGHT).floor();
    y.iter().map(|v| v.map(|c| (c + shift) % 3.0)).collect()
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
                        delta: 0.05,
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
        before: 800,
    }
}

struct DriftingReg(HoeffdingTreeRegressor);

fn drifted_reg(m: &HoeffdingTreeRegressor, y: &[Option<f64>]) -> Vec<Option<f64>> {
    let phase = (m.n_eff() / FLIP_WEIGHT).floor() as u64;
    y.iter()
        .map(|v| {
            v.map(|yv| match phase % 3 {
                0 => yv,
                1 => -yv + 6.0,
                _ => yv - 8.0,
            })
        })
        .collect()
}

impl Run for DriftingReg {
    fn step(&mut self, r: &Row) -> Out {
        let y = drifted_reg(&self.0, &r.y);
        out_of(self.0.step(&r.x, &y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.0.state()
    }
}

pub(super) fn regressor_case() -> Case {
    Case {
        name: "hoeffding_tree_regressor_alternates",
        variant: "HoeffdingTreeRegressor",
        build: || {
            Box::new(DriftingReg(
                HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
                    alternates: Some(AlternateCfg {
                        share: 0.4,
                        delta: 0.05,
                        switch_significance: 0.2,
                    }),
                    emit_n_replaced: true,
                    ..hoeffding_tree_regressor_cfg(None)
                })
                .unwrap(),
            ))
        },
        restore: |s| {
            HoeffdingTreeRegressor::restore(s)
                .map(|m| Box::new(DriftingReg(m)) as Box<dyn Run>)
                .map_err(|e| e.to_string())
        },
        n_features: K,
        targets: Targets::Linear(2),
        before: 800,
    }
}
