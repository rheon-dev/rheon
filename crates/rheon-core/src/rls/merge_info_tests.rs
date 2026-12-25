//! What a shard merge reads off a fit (`Rls::merge_info`) and makes of it
//! (`merge_rls`), each part against its definition on the rows, summed by
//! hand: `R` and `u_j` by `RᵀR = A` and `Rᵀu_j = b_j`, the weights and the
//! squared weights as sums.

use super::*;
use crate::OnlineModel;
use crate::oracle;

const K: usize = 4;
const DELTA: f64 = 0.5;

fn prior() -> Vec<Vec<f64>> {
    vec![vec![2.0, -3.0, 0.5, 4.0], vec![-1.5, 2.5, 3.5, -2.0]]
}

fn cfg(decay: Decay) -> RlsCfg {
    RlsCfg {
        n_features: K - 1,
        n_targets: 2,
        fit_intercept: true,
        decay,
        delta: DELTA,
        coef_prior: Some(prior()),
        min_weight: 0.0,
        constraints: None,
    }
}

/// Row `i`: three features, two targets, a weight from 0 to 5 that is not 1;
/// every seventh row has no second target, so teaches the fit nothing.
fn row(i: usize) -> (Vec<f64>, [Option<f64>; 2], f64) {
    let f = i as f64;
    let x = vec![(0.7 * f).sin() * 3.0, (1.3 * f).cos(), (0.11 * f * f).sin()];
    let y0 = 1.0 + x[0] - 2.0 * x[2] + (2.9 * f).sin();
    let y1 = -2.0 + 0.5 * x[1] + (3.7 * f).cos();
    let w = if i % 11 == 5 {
        0.0
    } else {
        2.0 + (i % 4) as f64
    };
    (x, [Some(y0), (i % 7 != 3).then_some(y1)], w)
}

fn feed(m: &mut Rls, rows: std::ops::Range<usize>) {
    for i in rows {
        let (x, y, w) = row(i);
        m.step(&x, &y, 1.0, w);
    }
}

/// The rows of `rows` the fit learns: those of weight above 0 with both
/// targets.
fn learned(rows: std::ops::Range<usize>) -> Vec<(Vec<f64>, [f64; 2], f64)> {
    rows.map(row)
        .filter(|(_, y, w)| *w > 0.0 && y.iter().all(Option::is_some))
        .map(|(x, y, w)| {
            let z = std::iter::once(1.0).chain(x).collect();
            (z, [y[0].unwrap(), y[1].unwrap()], w)
        })
        .collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{what}: {got} against {want}"
    );
}

/// Every part of `merge_info` against the rows of `rows`, the prior sized at
/// `sized`, the weight every row of weight above 0 adds among them.
fn holds(m: &Rls, rows: std::ops::Range<usize>, sized: f64) {
    let learned = learned(rows.clone());
    let w_sum: f64 = rows.map(|i| row(i).2).sum();
    let w_learned: f64 = learned.iter().map(|r| r.2).sum();
    let squared: f64 = learned.iter().map(|r| r.2 * r.2).sum();
    let (r, u, got_sum, w_target, s2, seen) = m.merge_info().unwrap();

    assert!(seen);
    close(got_sum, w_sum, "the weight of every row");
    assert_eq!(w_target.len(), 2);
    for &w in w_target {
        close(w, w_learned, "a target's weight");
    }
    close(s2, squared, "the squared weights");
    assert!(
        w_sum > w_learned,
        "the two weights must differ to be told apart"
    );

    assert_eq!(r.len(), K * (K + 1) / 2);
    let at = |i: usize, j: usize| {
        if j >= i {
            r[i * (2 * K - i - 1) / 2 + j]
        } else {
            0.0
        }
    };
    for i in 0..K {
        assert!(at(i, i) > 0.0, "R's diagonal at {i}");
        for j in 0..K {
            let got = oracle::sum((0..K).map(|p| at(p, i) * at(p, j)));
            let want = oracle::sum(
                learned
                    .iter()
                    .map(|(z, _, w)| w * z[i] * z[j])
                    .chain([if i == j { DELTA * sized } else { 0.0 }]),
            );
            close(got, want, "RᵀR");
        }
    }
    assert_eq!(u.len(), 2);
    for (t, ut) in u.iter().enumerate() {
        assert_eq!(ut.len(), K);
        for i in 0..K {
            let got = oracle::sum((0..K).map(|p| at(p, i) * ut[p]));
            let want = oracle::sum(
                learned
                    .iter()
                    .map(|(z, y, w)| w * z[i] * y[t])
                    .chain([DELTA * sized * prior()[t][i]]),
            );
            close(got, want, "Rᵀu");
        }
    }
}

/// The mean weight of the learned rows, the size a prior is sized at (the
/// module doc, *The prior's unit*).
fn mean_weight(rows: std::ops::Range<usize>) -> f64 {
    let learned = learned(rows);
    learned.iter().map(|r| r.2).sum::<f64>() / learned.len() as f64
}

/// Under no decay, whichever way it is spelled: every part by its
/// definition. The prior's size is the mean weight to the tolerance the
/// module states.
#[test]
fn each_part_is_its_sum_over_the_rows() {
    for decay in [Decay::Halflife(f64::INFINITY), Decay::Lam(1.0)] {
        let mut m = Rls::new(cfg(decay)).unwrap();
        feed(&mut m, 0..40);
        let sized = m.prior_unit().1;
        let mean = mean_weight(0..40);
        let w: f64 = learned(0..40).iter().map(|r| r.2).sum();
        assert!(
            (sized - mean).abs() <= 1e-3 * (w / mean).sqrt() * mean / DELTA.sqrt(),
            "{sized} against {mean}"
        );
        holds(&m, 0..40, sized);
    }
}

/// Before a row is learned: the factor of the prior alone, no weight, and
/// `seen` false, also after rows that teach nothing.
#[test]
fn a_fit_that_has_learned_nothing_has_the_prior_alone() {
    let mut m = Rls::new(cfg(Decay::Halflife(f64::INFINITY))).unwrap();
    let root = DELTA.sqrt();
    for fed in [false, true] {
        if fed {
            m.step(&[1.0, 2.0, 3.0], &[Some(1.0), None], 1.0, 3.0);
            m.step(&[1.0, 2.0, 3.0], &[Some(1.0), Some(2.0)], 1.0, 0.0);
        }
        let (r, u, w_sum, w_target, s2, seen) = m.merge_info().unwrap();
        assert!(!seen, "fed {fed}");
        assert_eq!(w_sum, if fed { 3.0 } else { 0.0 });
        assert_eq!(w_target, [0.0, 0.0]);
        assert_eq!(s2, 0.0);
        for i in 0..K {
            for j in i..K {
                let want = if i == j { root } else { 0.0 };
                assert_eq!(r[i * (2 * K - i - 1) / 2 + j], want);
            }
        }
        for (t, ut) in u.iter().enumerate() {
            for (i, v) in ut.iter().enumerate() {
                close(*v, root * prior()[t][i], "u");
            }
        }
    }
}

/// A fit that forgets is refused, one that does not is taken.
#[test]
fn a_fit_that_decays_is_refused() {
    for decay in [Decay::Halflife(20.0), Decay::Lam(0.99)] {
        let mut m = Rls::new(cfg(decay)).unwrap();
        for fed in [false, true] {
            if fed {
                feed(&mut m, 0..10);
            }
            let err = m.merge_info().unwrap_err();
            assert!(err.contains("cannot shard-merge"), "{err}");
        }
    }
}

/// Shards of one stream merged: every part is its sum over all their rows,
/// the prior counted once at their pooled mean weight, the coefficients
/// faer's solve of the normal equations, and the settings the shards' own.
#[test]
fn merged_shards_hold_the_sums_over_all_their_rows() {
    let mut shards = [(); 3].map(|()| {
        let mut m = Rls::new(cfg(Decay::Halflife(f64::INFINITY))).unwrap();
        m.set_min_weight_kish(true);
        m.set_inflation_form(crate::InflationForm::Bound);
        m
    });
    feed(&mut shards[0], 0..15);
    feed(&mut shards[1], 15..31);
    feed(&mut shards[2], 31..40);
    let [a, b, c] = &shards;
    let merged = crate::shard_merge::merge_rls(&[a, b, c]).unwrap();
    let pooled = mean_weight(0..40);
    holds(&merged, 0..40, pooled);
    close(merged.prior_unit().0, pooled, "the pooled mean");
    assert!(merged.min_weight_kish());
    let rows = learned(0..40);
    for t in 0..2 {
        let mut a = vec![0.0; K * K];
        let mut rhs = vec![0.0; K];
        for i in 0..K {
            for j in 0..K {
                a[i * K + j] = rows.iter().map(|(z, _, w)| w * z[i] * z[j]).sum();
            }
            a[i * K + i] += DELTA * pooled;
            rhs[i] = rows.iter().map(|(z, y, w)| w * z[i] * y[t]).sum::<f64>()
                + DELTA * pooled * prior()[t][i];
        }
        let want = oracle::solve(&a, &rhs);
        for (got, want) in merged.coefficients()[t].iter().zip(want) {
            assert!(
                (got - want).abs() <= 1e-10,
                "target {t}: {got} against {want}"
            );
        }
    }
}
