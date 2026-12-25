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
    let b = Work {
        label: Some(ClockValue::F64(4.0)),
        ..Work::default()
    };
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

fn mm(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|at| (0..n).map(|l| a[at / n * n + l] * b[l * n + at % n]).sum())
        .collect()
}

fn t(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at % n * n + at / n]).collect()
}

/// `R diag(v) Rᵀ` for a rotation mixing every axis.
fn about_axes(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut r: Vec<f64> = (0..n * n)
        .map(|at| f64::from(u8::from(at / n == at % n)))
        .collect();
    for i in 0..n {
        for j in i + 1..n {
            let (s, c) = (0.4 + 0.2 * (i + j) as f64).sin_cos();
            let mut g: Vec<f64> = (0..n * n)
                .map(|at| f64::from(u8::from(at / n == at % n)))
                .collect();
            g[i * n + i] = c;
            g[j * n + j] = c;
            g[i * n + j] = -s;
            g[j * n + i] = s;
            r = mm(&r, &g, n);
        }
    }
    let d: Vec<f64> = (0..n * n)
        .map(|at| if at / n == at % n { v[at / n] } else { 0.0 })
        .collect();
    mm(&mm(&r, &d, n), &t(&r, n), n)
}

/// `X = A P⁻¹`, row by row, for the symmetric `P`.
fn over(a: &[f64], p: &[f64], n: usize) -> Vec<f64> {
    a.chunks(n)
        .flat_map(|row| crate::oracle::solve(p, row))
        .collect()
}

const F: [f64; 9] = [0.9, 0.1, 0.0, -0.2, 0.8, 0.1, 0.05, 0.0, 1.1];

struct Repair {
    pend: Pending,
    prior: Vec<f64>,
    /// `A P_ref⁻¹`, what the repair solves for.
    want: Vec<f64>,
    /// `A (P⁻)⁻¹`, what `gain` gives.
    plain: Vec<f64>,
}

/// The gain's inputs for a filtered `P_n` and a transition `F`, so that
/// `A = P_n Fᵀ`, against the prior `P⁻`; `keep` says whether `P_n` is held.
fn case(p_n: &[f64], f: &[f64], prior: Vec<f64>, p_ref: &[f64], keep: bool) -> Repair {
    let k = 3;
    let a = mm(p_n, &t(f, k), k);
    let p = if keep {
        (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| p_n[i * k + j])
            .collect()
    } else {
        vec![]
    };
    let pend = Pending {
        of: Described {
            label: ClockValue::F64(0.0),
            sized: vec![true; k],
            held: vec![0],
            anchor: vec![],
        },
        b: vec![],
        a: a.clone(),
        p,
        broken: false,
    };
    Repair {
        want: over(&a, p_ref, k),
        plain: over(&a, &prior, k),
        pend,
        prior,
    }
}

fn repaired(c: &Repair, reverts: bool) -> Vec<f64> {
    let mut s = Smoother::new(1, !c.pend.p.is_empty(), 1);
    let mut g = s.gain(&c.pend, &c.prior, 3).expect("definite");
    let near = |g: &[f64]| {
        g.iter()
            .zip(&c.plain)
            .all(|(a, b)| (a - b).abs() < 1e-9 * (1.0 + b.abs()))
    };
    assert!(near(&g), "the gain before the repair");
    s.repair_discount_gain(&c.pend, &c.prior, 3, reverts, &mut g);
    g
}

/// The prior `L Q diag(λ) Qᵀ Lᵀ`, `L Lᵀ = P_phi`, and its majorizer with each
/// `λ` raised to 1.
fn whitened(p_phi: &[f64], lambda: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
    let mut l = p_phi.to_vec();
    assert!(cholesky(&mut l, 3));
    for i in 0..3 {
        for j in i + 1..3 {
            l[i * 3 + j] = 0.0;
        }
    }
    let of = |v: [f64; 3]| mm(&mm(&l, &about_axes(&v), 3), &t(&l, 3), 3);
    (of(lambda), of(lambda.map(|x| x.max(1.0))))
}

fn assert_gain(got: &[f64], want: &[f64], what: &str) {
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-8 * (1.0 + w.abs()),
            "{what} [{n}]: {g} {w}"
        );
    }
}

/// Where `P_n − A Gᵀ` is indefinite, the gain is solved against the prior's
/// majorizer in the metric of `P_phi = F P_n Fᵀ`; where it is not, or only by
/// rounding, the gain keeps its bits.
#[test]
fn an_indefinite_step_solves_the_gain_on_the_priors_majorizer() {
    for scale in [1.0, 1e4] {
        let p_n: Vec<f64> = about_axes(&[1.0, 2.0, 3.0])
            .iter()
            .map(|v| v * scale)
            .collect();
        let p_phi = mm(&mm(&F, &p_n, 3), &t(&F, 3), 3);
        for keep in [true, false] {
            let f: &[f64] = if keep {
                &F
            } else {
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            };
            let p_phi = if keep { p_phi.clone() } else { p_n.clone() };
            let (prior, p_ref) = whitened(&p_phi, [0.5, 1.3, 2.5]);
            let c = case(&p_n, f, prior, &p_ref, keep);
            assert_gain(
                &repaired(&c, false),
                &c.want,
                &format!("scale {scale} keep {keep}"),
            );
            // Indefinite by no more than rounding, or not at all.
            for low in [1.0 - 1e-13, 1.0, 1.4] {
                let (prior, p_ref) = whitened(&p_phi, [low, 1.3, 2.5]);
                let c = case(&p_n, f, prior, &p_ref, keep);
                let mut s = Smoother::new(1, keep, 1);
                let mut g = s.gain(&c.pend, &c.prior, 3).unwrap();
                let before: Vec<u64> = g.iter().map(|v| v.to_bits()).collect();
                s.repair_discount_gain(&c.pend, &c.prior, 3, false, &mut g);
                let after: Vec<u64> = g.iter().map(|v| v.to_bits()).collect();
                assert_eq!(after, before, "{low} scale {scale} keep {keep}");
            }
        }
        // Without `P_n` held, a reverting step cannot be checked.
        let (prior, p_ref) = whitened(&p_n, [0.5, 1.3, 2.5]);
        let c = case(
            &p_n,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            prior,
            &p_ref,
            false,
        );
        assert_gain(&repaired(&c, true), &c.plain, "reverting without p");
    }
}

/// The check allows rounding on the diagonal: a step indefinite by `1e-12` of
/// the largest variance along `(1, −1, 0)` alone keeps its gain's bits.
#[test]
fn a_step_indefinite_by_rounding_keeps_the_gain() {
    let p_n = about_axes(&[1.0, 2.0, 3.0]);
    // `P⁻ = P_n − δ v vᵀ`: `K ≈ −δ v vᵀ`.
    let v = [1.0, -1.0, 0.0];
    let delta = 1e-12 / 2.0;
    let prior: Vec<f64> = (0..9)
        .map(|at| p_n[at] - delta * v[at / 3] * v[at % 3])
        .collect();
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let c = case(&p_n, &identity, prior, &p_n, true);
    let mut s = Smoother::new(1, true, 1);
    let mut g = s.gain(&c.pend, &c.prior, 3).unwrap();
    let before: Vec<u64> = g.iter().map(|v| v.to_bits()).collect();
    s.repair_discount_gain(&c.pend, &c.prior, 3, false, &mut g);
    assert_eq!(g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before);
}

/// A slot newly sized has no filtered variance, so `P_phi` is rank-deficient:
/// the gain is solved against `P_phi + (P⁻ − P_phi)₊`.
#[test]
fn a_newly_sized_slot_takes_the_euclidean_majorizer() {
    let mut p_n = about_axes(&[1.0, 2.0, 3.0]);
    for i in 0..3 {
        p_n[i] = 0.0;
        p_n[i * 3] = 0.0;
    }
    // `F` keeps slot 0 apart, so `P_phi` is 0 there.
    let f = [1.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.0, -0.2, 0.8];
    let p_phi = mm(&mm(&f, &p_n, 3), &t(&f, 3), 3);
    let prior: Vec<f64> = p_phi
        .iter()
        .zip(about_axes(&[-0.05, 0.6, 2.0]))
        .map(|(a, b)| a + b)
        .collect();
    let p_ref: Vec<f64> = p_phi
        .iter()
        .zip(about_axes(&[0.0, 0.6, 2.0]))
        .map(|(a, b)| a + b)
        .collect();
    assert!(cholesky(&mut prior.clone(), 3), "the prior is definite");
    let c = case(&p_n, &f, prior, &p_ref, true);
    assert_gain(&repaired(&c, false), &c.want, "rank-deficient");
}

#[test]
fn the_smoothers_settings_read_back() {
    let plain = Kalman::new(cfg(false)).unwrap();
    assert_eq!((plain.smooth_lag(), plain.smooth_se()), (None, false));
    for (lag, se) in [(3, true), (7, false)] {
        let m = Kalman::new(cfg(false))
            .unwrap()
            .with_smoother(lag, se)
            .unwrap();
        assert_eq!((m.smooth_lag(), m.smooth_se()), (Some(lag), se));
    }
}

/// The state file's bound: per covariance `lag` slots of `G` (`k²`), each
/// target's `c`, `K`'s triangle with the variances and the anchor `3k` when
/// standardizing, at 9 bytes a number, the sized and held marks and 128
/// bytes.
#[test]
fn the_smoothers_bytes_count_its_slots() {
    for (k, m, lag) in [(1usize, 1usize, 1usize), (4, 3, 5), (7, 2, 100)] {
        for share_p in [false, true] {
            for standardize in [false, true] {
                for se in [false, true] {
                    let (rings, per) = if share_p { (1, m) } else { (m, 1) };
                    let numbers = per * k
                        + k * k
                        + if se { (0..k).map(|i| i + 1).sum() } else { 0 }
                        + if standardize { 3 * k } else { 0 };
                    let want = rings * lag * (9 * numbers + k + per + 128);
                    let got = Kalman::smoother_bytes(k, m, share_p, standardize, lag, se);
                    assert_eq!(
                        got, want as u64,
                        "{k} {m} {lag} {share_p} {standardize} {se}"
                    );
                }
            }
        }
    }
    assert_eq!(
        Kalman::smoother_bytes(3, 2, false, false, usize::MAX, true),
        u64::MAX
    );
}

/// A row of weight 0 observes nothing: with rows of weight 0 and no clock step
/// among them, the smoother emits what it emits without them, and keeps the
/// same tail.
#[test]
fn a_row_of_weight_0_does_not_move_the_smoother() {
    for share_p in [false, true] {
        let run = |with_zeros: bool| {
            let mut m = Kalman::new(cfg(share_p))
                .unwrap()
                .with_smoother(2, true)
                .unwrap();
            let mut out = Vec::new();
            for i in 0..12 {
                if with_zeros && i % 3 == 1 {
                    let v = values(2, 900 + i);
                    m.step(&v, &[Some(5.0), Some(-5.0)], 0.0, 0.0);
                }
                let v = values(2, 100 + i);
                m.step(&v, &[Some(v[0]), Some(1.0 - v[1])], 1.0, 1.0);
                let s = m.smoothed().unwrap();
                out.push(format!("{s:?}"));
            }
            (out, format!("{:?}", m.smoothed_tail().unwrap()))
        };
        assert_eq!(run(true), run(false), "share {share_p}");
    }
}

/// The pending observation marks the slots its covariance has sized, the
/// diagonal's.
#[test]
fn an_observation_marks_its_sized_slots() {
    let mut m = Kalman::new(cfg(false))
        .unwrap()
        .with_smoother(2, false)
        .unwrap();
    m.smooth_begin(1.0, 1.0);
    for (at, sized) in [
        [true, false, true],
        [false, true, false],
        [true, true, false],
    ]
    .into_iter()
    .enumerate()
    {
        m.p[0] = vec![0.0; 9];
        for (i, &s) in sized.iter().enumerate() {
            m.p[0][i * 3 + i] = if s { 1.0 + i as f64 } else { 0.0 };
        }
        m.smooth_observe_one(0, true);
        let pending = m.smoother.as_ref().unwrap().rings[0].pending.as_ref();
        assert_eq!(pending.unwrap().of.sized, sized, "case {at}");
    }
}

/// A slot's values in the caller's units: `b_i = m_i / s_i`, `b₀ = m₀ − Σ b_i
/// (hi_i + lo_i)`, the variance of `b₀` as `u' V u` with `u = (1, −(hi+lo)/s)`,
/// a slot not sized written as nothing; in reverse the targets come last
/// first.
#[test]
fn smoothed_rows_are_written_in_the_callers_units() {
    let mut c = cfg(true);
    c.obs_var = Some(1.0);
    let m = Kalman::new(c).unwrap();
    let k = 3;
    let (hi, lo, sc) = ([0.0, 10.0, -4.0], [0.0, 0.5, 0.25], [1.0, 2.0, 4.0]);
    let of = Described {
        label: ClockValue::F64(3.0),
        sized: vec![true, true, false],
        held: vec![SMOOTH_STOOD, SMOOTH_STOOD],
        anchor: [hi, lo, sc].concat(),
    };
    let level = [3.0, 4.0, 8.0, -1.0, 2.0, 6.0];
    let v = [2.0, 0.3, 0.1, 0.3, 1.5, -0.2, 0.1, -0.2, 0.9];
    for rev in [false, true] {
        let mut out = Vec::new();
        m.push_smooth_rows(&of, &level, Some(&v), 0..2, rev, &mut out);
        let order: Vec<usize> = out.iter().map(|r| r.target).collect();
        assert_eq!(order, if rev { [1, 0] } else { [0, 1] });
        for row in &out {
            let mt = &level[row.target * k..(row.target + 1) * k];
            let b1 = mt[1] / sc[1];
            let b2 = mt[2] / sc[2];
            let b0 = mt[0] - b1 * (hi[1] + lo[1]) - b2 * (hi[2] + lo[2]);
            assert!(
                (row.coef[0] - b0).abs() < 1e-12,
                "{rev}: {} {b0}",
                row.coef[0]
            );
            assert_eq!(row.coef[1], b1);
            assert!(row.coef[2].is_nan(), "not sized");
            let u = [1.0, -(hi[1] + lo[1]) / sc[1], -(hi[2] + lo[2]) / sc[2]];
            let quad: f64 = (0..3)
                .map(|i| (0..3).map(|l| u[i] * v[i * 3 + l] * u[l]).sum::<f64>())
                .sum();
            let ratio = m.own_noise_ratio(row.target);
            assert!((row.var[0] - quad * ratio).abs() < 1e-10, "{}", row.var[0]);
            assert!((row.var[1] - v[4] / 4.0 * ratio).abs() < 1e-12);
            assert!(row.var[2].is_nan());
        }
    }
}

/// The nonlinear filter's smoother is the Rauch–Tung–Striebel pass over the
/// pairs it read: with no reversion, `b_n = b_n + P_n (P⁻_{n+1})⁻¹ (b_{n+1} −
/// b⁻_{n+1})` from the newest back.
#[test]
fn the_nonlinear_filters_smoother_is_the_backward_pass() {
    let mut c = cfg(false);
    c.standardize = false;
    c.obs_var = None;
    c.half_life = vec![];
    c.q = Some(vec![0.02; 3]);
    c.obs = KalmanObs {
        family: crate::kalman::KalmanFamily::Poisson,
        link: crate::kalman::KalmanLink::Log,
        filter: crate::kalman::KalmanFilter::Ekf,
        ..KalmanObs::default()
    };
    let lag = 3;
    let mut m = Kalman::new(c).unwrap().with_smoother(lag, false).unwrap();
    let mut emitted = 0;
    let mut outputs = Vec::new();
    for i in 0..14 {
        let v = values(2, 300 + i);
        let y = [
            Some((v[0] + 1.0).exp().round()),
            (i % 4 != 2).then(|| (v[1] + 0.5).exp().round()),
        ];
        m.step(&v, &y, 1.0, 1.0);
        outputs.push(m.smoothed().unwrap().clone());
    }
    let log = m.smooth_log().to_vec();
    for pi in 0..2 {
        let priors: Vec<&Logged> = log.iter().filter(|l| l.pi == pi && l.prior).collect();
        let posts: Vec<&Logged> = log.iter().filter(|l| l.pi == pi && !l.prior).collect();
        assert_eq!(priors.len(), posts.len());
        for s in 0..posts.len().saturating_sub(lag) {
            let t = s + lag;
            let mut x = posts[t].b.clone();
            for n in (s..t).rev() {
                let diff: Vec<f64> = x.iter().zip(&priors[n + 1].b).map(|(a, b)| a - b).collect();
                let w = crate::oracle::solve(&priors[n + 1].p, &diff);
                x = (0..3)
                    .map(|i| {
                        posts[n].b[i] + (0..3).map(|j| posts[n].p[i * 3 + j] * w[j]).sum::<f64>()
                    })
                    .collect();
            }
            let out = outputs
                .iter()
                .find(|o| o.label[pi] == Some(posts[s].label))
                .expect("emitted a lag back");
            for (i, (got, want)) in out.coef[pi * 3..][..3].iter().zip(&x).enumerate() {
                assert!(
                    (got - want).abs() < 1e-8 * (1.0 + want.abs()),
                    "covariance {pi} observation {s} slot {i}: {got} {want}"
                );
            }
            emitted += 1;
        }
    }
    assert!(emitted > 10, "{emitted}");
}

/// The gain is checked for an indefinite step only after a discount that did
/// not scale its covariance alike: not under explicit `q`, which adds, nor
/// under one half-life once its slots are sized.
#[test]
fn only_an_uneven_discount_is_checked_for_a_repair() {
    let repairs = |half: Vec<f64>, q: Option<Vec<f64>>| {
        let mut c = cfg(false);
        c.standardize = false;
        c.p0 = 1e8;
        c.half_life = half;
        c.q = q;
        let mut m = Kalman::new(c).unwrap().with_smoother(2, true).unwrap();
        let mut before = 0;
        // Past the first rows, which size the slots.
        for i in 0..30 {
            if i == 10 {
                before = REPAIRS.with(std::cell::Cell::get);
            }
            let v = values(2, 700 + i);
            m.step(&v, &[Some(v[0]), Some(v[1])], 1.0, 1.0);
        }
        REPAIRS.with(std::cell::Cell::get) - before
    };
    assert_eq!(repairs(vec![], Some(vec![0.01; 3])), 0, "explicit q");
    assert_eq!(repairs(vec![40.0], None), 0, "one half-life");
    assert!(repairs(vec![40.0, 10.0, 80.0], None) > 0, "uneven");
}
