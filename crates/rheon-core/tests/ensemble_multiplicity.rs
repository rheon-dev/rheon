//! A member's resampling count `k` is a multiplicity: the member takes one
//! step a row at weight `w·k`, so a row costs one step a member whatever
//! the boosting rate `λ` has grown to (up to its clamp of 10,000), where `k`
//! repeated steps cost `k`. Oza's `λ` grows to about `W_correct / 2` the
//! first time a long-correct member is wrong, a regime change, where a
//! latency spike costs most.

use rheon_core::{
    BaggingMethod, BoostingMethod, EnsembleMember, LeveragingRule, OnlineBaggingClassifier,
    OnlineBaggingClassifierCfg, OnlineBoostingClassifier, OnlineBoostingClassifierCfg, Step,
};

/// Predicts `x[0] > 0` (or its flip) at fixed probabilities and counts its
/// steps and the weight they carried.
#[derive(Debug, Clone)]
struct Counting {
    flip: bool,
    steps: u64,
    weight: f64,
}

impl EnsembleMember for Counting {
    fn member_n_features(&self) -> usize {
        1
    }
    fn member_n_targets(&self) -> usize {
        1
    }
    fn member_n_outputs(&self) -> usize {
        3
    }
    fn member_predict_into(&self, x: &[f64], _d_clock: f64, out: &mut Step) {
        let c = usize::from((x[0] > 0.0) ^ self.flip);
        out.pred.clear();
        out.pred.push(c as f64);
        out.pred.push(if c == 0 { 0.9 } else { 0.1 });
        out.pred.push(if c == 1 { 0.9 } else { 0.1 });
        out.n_eff = self.weight;
    }
    fn member_step_into(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        self.member_predict_into(x, d_clock, out);
        self.steps += 1;
        self.weight += weight;
    }
    fn member_set_state_cap(&mut self, _cap: Option<u64>) -> Result<(), String> {
        Ok(())
    }
    fn member_state_bytes(&self) -> u64 {
        24
    }
}

fn counting() -> Counting {
    Counting {
        flip: false,
        steps: 0,
        weight: 0.0,
    }
}

/// 10,000 rows every member gets right, then one it gets wrong: under Oza
/// the second member's rate is about 5,000 on that row. Each member takes at most one
/// step a row, and its weight grows by `w·k`.
#[test]
fn a_boosting_row_costs_one_step_a_member_at_a_rate_near_5000() {
    for method in [BoostingMethod::Oza, BoostingMethod::Bole] {
        let mut m = OnlineBoostingClassifier::new(
            OnlineBoostingClassifierCfg {
                n_models: 3,
                method,
                seed: 7,
                ..Default::default()
            },
            counting(),
        )
        .unwrap();
        let mut max_lambda: f64 = 0.0;
        for i in 0..10_001u64 {
            let x = [if i % 2 == 0 { 1.0 } else { -1.0 }];
            let right = usize::from(x[0] > 0.0);
            let y = if i == 10_000 { 1 - right } else { right };
            let before: Vec<(u64, f64)> = m.members().iter().map(|c| (c.steps, c.weight)).collect();
            let cw: Vec<f64> = m.correct_weights().to_vec();
            let ww: Vec<f64> = m.wrong_weights().to_vec();
            m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            for (j, c) in m.members().iter().enumerate() {
                assert!(
                    c.steps - before[j].0 <= 1,
                    "{method:?} row {i}: member {j} took {} steps",
                    c.steps - before[j].0
                );
                // The step's weight is a whole multiple of the row's.
                let k = c.weight - before[j].1;
                assert_eq!(k, k.round(), "{method:?} row {i}: member {j}");
            }
            if i == 10_000 {
                // The rate the first member's error hands on: about W/2.
                let lam = (cw[0] + ww[0] + 1.0) / (2.0 * (ww[0] + 1.0));
                max_lambda = max_lambda.max(lam);
            }
        }
        // Oza hands the first member's rate on to the second: about 5,000.
        // BOLE pairs the error with its weakest member, which halves it.
        let floor = if method == BoostingMethod::Oza {
            4_000.0
        } else {
            2_000.0
        };
        assert!(max_lambda > floor, "{method:?}: rate {max_lambda}");
    }
}

/// Leveraging bagging's `k ~ Poisson(6)` is a multiplicity too.
#[test]
fn a_bagging_row_costs_one_step_a_member() {
    let mut m = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg {
            n_models: 4,
            ..OnlineBaggingClassifierCfg::leveraging(2, LeveragingRule::Bag)
        },
        counting(),
    )
    .unwrap();
    assert!(matches!(m.cfg().method, BaggingMethod::Leveraging(_)));
    let mut total = 0.0;
    for i in 0..500u64 {
        let x = [if i % 3 == 0 { 1.0 } else { -1.0 }];
        let before: Vec<u64> = m.members().iter().map(|c| c.steps).collect();
        m.step(&x, &[Some(f64::from(u8::from(x[0] > 0.0)))], 1.0, 1.0);
        for (j, c) in m.members().iter().enumerate() {
            assert!(c.steps - before[j] <= 1, "row {i}: member {j}");
        }
    }
    for c in m.members() {
        total += c.weight;
    }
    // Poisson(6) multiplicities: about 6 a row a member.
    let mean = total / (4.0 * 500.0);
    assert!((mean - 6.0).abs() < 0.5, "mean multiplicity {mean}");
}
