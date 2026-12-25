//! The penalty a [`Robust`] fit adds to the matrix it inverts, in the units
//! of a sum over rows ([`crate::OnlineModel::bread_penalty_into`]): as
//! [`crate::EwRidge`]'s. On the means, `λ w` on each slope of the set, times
//! the feature's squared scale under `standardize` or variance-relative ridge
//! (the scale the solve standardizes by); on the sums (`ridge_scale`, Huber
//! only), `p λ m` on every coefficient of the set, the intercept too, `p` the
//! product of the decays the target's sums have aged by and `m` its rows'
//! mean weight ([`Robust::sum_unit`]). The sandwich it is
//! added to keeps its own bread beside it: Huber's weighs a row by its
//! score's slope, and a quantile fit's keeps the Gram `B` directly and scales
//! its covariance by `1 / f²`, where `f` is the residual density at the
//! quantile.
//!
//! Because a quantile fit places `λ D²` directly on the mean-form band Gram
//! (so its Hessian is `f (B + λ w D²)`), the bread penalty enters as `λ w D²`
//! directly in Gram units with neither band width nor density dividing it;
//! the `1 / f²` factor on the covariance then preserves exact target-scale
//! equivariance while matching the fit's own shrinkage `1 / (1 + λ)`.

use super::Robust;

impl Robust {
    /// Slot `slot`'s penalty at a weight sum `w`, written over `out` in
    /// `coefficients`' layout: `false` for a slot the model does not have.
    pub(super) fn bread_penalty(&self, slot: usize, w: f64, out: &mut Vec<f64>) -> bool {
        let nc = self.cfg.n_sets();
        if slot >= self.cfg.n_targets * nc {
            return false;
        }
        let (j, c) = (slot / nc, slot % nc);
        let Some(cov) = self.cov.get(j) else {
            return false;
        };
        let off = usize::from(self.cfg.fit_intercept);
        let set = self.cfg.set_of(c);
        let ridge = self.cfg.ridge;
        out.clear();
        out.resize(self.cfg.k_total(), 0.0);
        let in_set = |f: usize| set.is_none_or(|set| set.contains(&f));
        if self.cfg.ridge_scale {
            let p = cov.prior_scale() * ridge * self.sum_unit(j);
            if off == 1 {
                out[0] = p;
            }
            for f in (0..self.cfg.n_features).filter(|&f| in_set(f)) {
                out[f + off] = p;
            }
            return true;
        }
        let scaled = self.scales_relative();
        let (mut s, mut keep) = (Vec::new(), Vec::new());
        if scaled {
            self.band_scales_into(j, &mut s, &mut keep);
        }
        for f in (0..self.cfg.n_features).filter(|&f| in_set(f)) {
            let d2 = if !scaled {
                1.0
            } else if keep.contains(&f) {
                s.get(f).map_or(0.0, |v| v * v)
            } else {
                0.0
            };
            out[f + off] = ridge * w * d2;
        }
        true
    }
}

#[cfg(test)]
mod slot_tests {
    use crate::{Decay, HuberNorm, HuberScale, OnlineModel, Robust, RobustCfg, RobustLoss};

    fn model(n_targets: usize) -> Robust {
        Robust::new(RobustCfg {
            n_features: 3,
            n_targets,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            loss: RobustLoss::Huber { delta: 1e6 },
            ridge: 0.5,
            standardize: true,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            quantile_eps: 1e-3,
            huber_scale: HuberScale::Rms,
            huber_scale_decay: None,
            feature_sets: vec![
                ("a".into(), vec![0]),
                ("b".into(), vec![1, 2]),
                ("c".into(), vec![2]),
            ],
            ridge_scale: false,
            emit_scale: false,
            refit_rows: 0,
            min_weight_holds_learning: false,
            mad_anchor: false,
            refit_clock: None,
            max_state_bytes: None,
            norm: HuberNorm::Huber,
        })
        .unwrap()
    }

    /// Slots run target by target, one per feature set: a slot's penalty is
    /// on its own set's features, at its own target's feature scales (what a
    /// model of that target alone has), and no slot is past the last
    /// target's last set.
    #[test]
    fn a_slots_penalty_is_its_targets_and_its_sets() {
        // The second target is absent on every third row, so its features'
        // scales are over other rows than the first's.
        let row = |i: i32| {
            let x = f64::from(i);
            let second = (i % 3 != 0).then_some(x);
            ([x, -x * x, (x * 1.7).sin()], Some(x), second)
        };
        let mut both = model(2);
        let mut alone = [model(1), model(1)];
        for i in 0..12 {
            let (x, first, second) = row(i);
            both.step(&x, &[first, second], 1.0, 1.0);
            alone[0].step(&x, &[first], 1.0, 1.0);
            if second.is_some() {
                alone[1].step(&x, &[second], 1.0, 1.0);
            }
        }
        let read = |m: &Robust, slot: usize| {
            let mut out = Vec::new();
            m.bread_penalty_into(slot, 10.0, &mut out).then_some(out)
        };
        let sets: [[bool; 4]; 3] = [
            [false, true, false, false],
            [false, false, true, true],
            [false, false, false, true],
        ];
        for (j, one) in alone.iter().enumerate() {
            for (c, held) in sets.iter().enumerate() {
                let got = read(&both, 3 * j + c).unwrap();
                let want = read(one, c).unwrap();
                for (f, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "target {j} set {c}: {got:?} {want:?}"
                    );
                    assert_eq!(*g > 0.0, held[f], "target {j} set {c}: {got:?}");
                }
            }
        }
        assert_ne!(read(&both, 1), read(&both, 4), "the targets' scales differ");
        assert_eq!(read(&both, 6), None);
    }
}

#[cfg(test)]
#[path = "bread_penalty_tests.rs"]
mod value_tests;
