//! The smoother's kernels against their definitions: dot products at every
//! length on every SIMD width, the Cholesky factor and solve, the gain
//! `A (P⁻)⁻¹` on the sized slots, the shape a restored state must have, and
//! the clock.

use super::*;
use crate::kalman::{Decay, KalmanCfg, KalmanObs};
use crate::model::OnlineModel;

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// `Σ a_i b_i` in four running sums, each in index order, then the rest: the
/// stated order.
fn want_dot(a: &[f64], b: &[f64]) -> f64 {
    let n4 = a.len() / 4 * 4;
    let lane = |l: usize| {
        (l..n4)
            .step_by(4)
            .map(|i| a[i] * b[i])
            .fold(0.0, |s, v| s + v)
    };
    let tail = (n4..a.len()).map(|i| a[i] * b[i]).fold(0.0, |s, v| s + v);
    ((lane(0) + lane(1)) + (lane(2) + lane(3))) + tail
}

struct Dots<'a>(&'a [f64], &'a [f64], &'a [f64]);

impl pulp::WithSimd for Dots<'_> {
    type Output = (f64, [f64; 2]);
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        (
            dot_simd(simd, self.0, self.1),
            dot2_simd(simd, self.0, self.1, self.2),
        )
    }
}

/// Every kernel gives the sums' bits at every length, on the vector width the
/// machine dispatches to and on none.
#[test]
fn every_dot_kernel_gives_the_same_bits() {
    for n in 0..=41 {
        let (a, b, c) = (values(n, 1), values(n, 2), values(n, 3));
        let (ab, ac) = (want_dot(&a, &b), want_dot(&a, &c));
        assert_eq!(dot(&a, &b).to_bits(), ab.to_bits(), "n {n}");
        let naive: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((ab - naive).abs() <= 1e-13, "n {n}");
        let pair = dot2_scalar(&a, &b, &c);
        assert_eq!(pair.map(f64::to_bits), [ab, ac].map(f64::to_bits), "n {n}");
        let wide = dispatch_simd(Dots(&a, &b, &c));
        let narrow = pulp::Simd::vectorize(pulp::Scalar::new(), Dots(&a, &b, &c));
        for (what, (one, two)) in [("dispatched", wide), ("scalar", narrow)] {
            assert_eq!(one.to_bits(), ab.to_bits(), "{what} n {n}");
            assert_eq!(
                two.map(f64::to_bits),
                [ab, ac].map(f64::to_bits),
                "{what} n {n}"
            );
        }
    }
}

fn spd(n: usize, seed: u64) -> Vec<f64> {
    let g = values(n * n, seed);
    (0..n * n)
        .map(|at| {
            let (i, j) = (at / n, at % n);
            (0..n).map(|l| g[i * n + l] * g[j * n + l]).sum::<f64>()
                + if i == j { 0.5 } else { 0.0 }
        })
        .collect()
}

/// `L Lᵀ` is the matrix, and the factored solve gives the system's solution;
/// a pivot that is not a positive finite number is refused.
#[test]
fn the_cholesky_factor_solves_the_system() {
    for n in 1..=5 {
        let a = spd(n, n as u64 + 40);
        let mut l = a.clone();
        assert!(cholesky(&mut l, n));
        for i in 0..n {
            for j in 0..=i {
                let v: f64 = (0..=j).map(|t| l[i * n + t] * l[j * n + t]).sum();
                assert!((v - a[i * n + j]).abs() < 1e-12, "{n} ({i},{j})");
            }
        }
        let b = values(n, 8);
        let mut x = b.clone();
        solve_factored(&l, n, &mut x);
        let want = crate::oracle::solve(&a, &b);
        for (got, want) in x.iter().zip(&want) {
            assert!(
                (got - want).abs() < 1e-10 * (1.0 + want.abs()),
                "{n}: {got} {want}"
            );
        }
    }
    for (a, what) in [
        (vec![0.0], "a zero pivot"),
        (vec![-1.0], "a negative pivot"),
        (vec![f64::INFINITY], "an infinite pivot"),
        (vec![f64::NAN], "a pivot that is not a number"),
        (vec![1.0, 0.0, 1.0, 1.0], "a second pivot of 0"),
    ] {
        let n = if a.len() == 4 { 2 } else { 1 };
        assert!(!cholesky(&mut a.clone(), n), "{what}");
    }
}

/// `G = A (P⁻)⁻¹` on the sized slots of `P⁻`, 0 elsewhere and on a row of `A`
/// that is 0; none at a break or where `P⁻` is not positive definite there.
#[test]
fn the_gain_solves_the_prior_on_its_sized_slots() {
    let k = 4;
    let sized = [0, 2, 3];
    // Uncorrelated but for slots 2 and 3, so that row 0 is mostly 0.
    let mut prior = vec![0.0; k * k];
    prior[0] = 2.0;
    prior[2 * k + 2] = 3.0;
    prior[3 * k + 3] = 1.5;
    prior[2 * k + 3] = 0.7;
    prior[3 * k + 2] = 0.7;
    let mut a = values(k * k, 9);
    a[k..2 * k].fill(0.0);
    let pend = Pending {
        of: Described {
            label: ClockValue::F64(0.0),
            sized: vec![true; k],
            held: vec![0],
            anchor: vec![],
        },
        b: vec![],
        a: a.clone(),
        p: vec![],
        broken: false,
    };
    let mut s = Smoother::new(1, false, 1);
    let got = s.gain(&pend, &prior, k).expect("sized and definite");
    let sub: Vec<f64> = (0..9)
        .map(|at| prior[sized[at / 3] * k + sized[at % 3]])
        .collect();
    for r in 0..k {
        let rhs: Vec<f64> = sized.iter().map(|&c| a[r * k + c]).collect();
        let x = crate::oracle::solve(&sub, &rhs);
        for c in 0..k {
            let want = sized.iter().position(|&s| s == c).map_or(0.0, |at| x[at]);
            assert!(
                (got[r * k + c] - want).abs() < 1e-12,
                "({r},{c}) {}",
                got[r * k + c]
            );
        }
    }
    let broken = Pending {
        broken: true,
        ..pend.clone()
    };
    assert!(s.gain(&broken, &prior, k).is_none());
    let mut bad = prior.clone();
    bad[2 * k + 3] = 5.0;
    bad[3 * k + 2] = 5.0;
    assert!(s.gain(&pend, &bad, k).is_none(), "indefinite");
}

/// The clock a smoother counts for rows handed no label: the steps' sum.
#[test]
fn the_smoothers_clock_is_the_sum_of_the_steps() {
    let mut s = Smoother::new(2, false, 1);
    let mut want = 0.0;
    for d in [0.0, 1.5, 2.0, 0.25] {
        s.begin(d, 1, 3);
        want += d;
        assert_eq!(s.clock, want);
        assert_eq!(s.row.label, Some(ClockValue::F64(want)));
    }
}

/// A smoother equals another whatever either holds for the row in hand, and a
/// row's emission copies into another's buffers.
#[test]
fn the_rows_work_space_is_not_state() {
    let a = Work::default();
    let mut b = Work::default();
    b.label = Some(ClockValue::F64(4.0));
    assert!(a == b);
    let source = Smoothed {
        emitted: vec![true],
        label: vec![Some(ClockValue::F64(1.0))],
        held: vec![2],
        coef: vec![3.0, 4.0],
        var: vec![5.0],
    };
    let mut into = Smoothed::default();
    into.clone_from(&source);
    assert_eq!(into, source);
}

fn cfg(share_p: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: vec![40.0],
        q: None,
        obs_var: Some(1.0),
        p0: 4.0,
        share_p,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: true,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    }
}

/// A smoother after eight rows: lag 3, with a slot and a pending pair in each
/// covariance's ring.
fn trained(share_p: bool, se: bool) -> Smoother {
    let mut m = Kalman::new(cfg(share_p))
        .unwrap()
        .with_smoother(3, se)
        .unwrap();
    for i in 0..8 {
        let v = values(2, 100 + i);
        m.step(&v, &[Some(v[0]), Some(1.0 - v[1])], 1.0, 1.0);
    }
    *m.smoother.clone().unwrap()
}

/// A restored smoother has its filter's shape: `k` slots and `m` targets, one
/// ring a covariance, at most `lag − 1` complete slots a ring, and every
/// vector at its length. Any other length is refused.
#[test]
fn a_restored_smoother_has_its_filters_shape() {
    for (share_p, se) in [(false, true), (true, true), (false, false), (true, false)] {
        let rings = if share_p { 1 } else { 2 };
        let good = trained(share_p, se);
        let what = format!("share {share_p} se {se}");
        assert!(good.is_valid(3, 2, rings, true), "{what}");
        assert!(!good.rings[0].slots.is_empty() && good.rings[0].pending.is_some());
        // Full to the lag less one; one more slot is too many.
        assert_eq!(good.rings[0].slots.len(), 2, "{what}");
        let refused = |what: &str, edit: &dyn Fn(&mut Smoother)| {
            let mut s = good.clone();
            edit(&mut s);
            assert!(!s.is_valid(3, 2, rings, true), "{what} ({share_p} {se})");
        };
        refused("a slot past the lag", &|s| {
            let extra = s.rings[0].slots[0].clone();
            s.rings[0].slots.push_back(extra);
        });
        refused("lag 0", &|s| {
            s.lag = 0;
            for r in &mut s.rings {
                r.slots.clear();
            }
        });
        refused("a clock that is not finite", &|s| s.clock = f64::NAN);
        refused("a ring missing", &|s| {
            s.rings.pop();
        });
        refused("a slot's sized", &|s| {
            s.rings[0].slots[1].of.sized.push(true)
        });
        refused("a slot's held", &|s| s.rings[0].slots[1].of.held.push(0));
        refused("a slot's anchor", &|s| {
            s.rings[0].slots[1].of.anchor.push(0.0)
        });
        refused("a slot's c", &|s| s.rings[0].slots[1].c.push(0.0));
        refused("a slot's g", &|s| s.rings[0].slots[1].g.push(0.0));
        refused("a slot's kk", &|s| s.rings[0].slots[1].kk.push(0.0));
        refused("the pending sized", &|s| {
            s.rings[0].pending.as_mut().unwrap().of.sized.push(true);
        });
        refused("the pending held", &|s| {
            s.rings[0].pending.as_mut().unwrap().of.held.push(0);
        });
        refused("the pending anchor", &|s| {
            s.rings[0].pending.as_mut().unwrap().of.anchor.push(0.0);
        });
        refused("the pending b", &|s| {
            s.rings[0].pending.as_mut().unwrap().b.push(0.0);
        });
        refused("the pending a", &|s| {
            s.rings[0].pending.as_mut().unwrap().a.push(0.0);
        });
        refused("the pending p", &|s| {
            s.rings[0].pending.as_mut().unwrap().p.push(0.0);
        });
        // A slot whose g is empty (a break) is taken, as is an empty pending p
        // where no variance is kept.
        let mut s = good.clone();
        s.rings[0].slots[1].g.clear();
        assert!(s.is_valid(3, 2, rings, true), "{what}: a break's slot");
        let mut s = good.clone();
        let p = &mut s.rings[0].pending.as_mut().unwrap().p;
        if se {
            p.clear();
            assert!(!s.is_valid(3, 2, rings, true), "{what}: the variances' p");
        } else {
            p.resize(6, 0.0);
            assert!(s.is_valid(3, 2, rings, true), "{what}: the law's p");
            s.rings[0].pending.as_mut().unwrap().p.clear();
            assert!(s.is_valid(3, 2, rings, true), "{what}: no p");
        }
        // No anchor without standardize.
        assert!(!good.is_valid(3, 2, rings, false), "{what}: an anchor");
    }
}
