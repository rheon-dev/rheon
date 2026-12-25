//! The estimator's layout of its parameters, its rings and buffer, and the
//! sums, the objective, the spreads and the least-squares start it reads off
//! the buffer, each against its definition.

use std::collections::VecDeque;

use super::*;
use crate::oracle;

fn shape(k: usize, p: usize, q: usize, sp: usize, sq: usize, s: usize) -> Shape {
    Shape {
        k,
        p,
        q,
        sp,
        sq,
        s,
        stationary: true,
        invertible: true,
    }
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol * (1.0 + b.abs()),
        "{what}: {a} against {b}"
    );
}

/// The product of two polynomials given from `B^0`.
fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// `1 + sign (c_1 B^step + c_2 B^(2 step) + ..)`.
fn factor(c: &[f64], step: usize, sign: f64) -> Vec<f64> {
    let mut out = vec![0.0; c.len() * step + 1];
    out[0] = 1.0;
    for (i, v) in c.iter().enumerate() {
        out[(i + 1) * step] = sign * v;
    }
    out
}

/// The reduced polynomials `A = phi Phi` and `C = theta Theta` of `par`.
fn reduced(sh: &Shape, par: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut at = sh.k;
    let mut take = |n: usize| {
        let part = &par[at..at + n];
        at += n;
        part
    };
    let (phi, theta) = (take(sh.p), take(sh.q));
    let (sphi, stheta) = (take(sh.sp), take(sh.sq));
    (
        times(&factor(phi, 1, -1.0), &factor(sphi, sh.s, -1.0)),
        times(&factor(theta, 1, 1.0), &factor(stheta, sh.s, 1.0)),
    )
}

/// The polynomials a set of parameters gives are the factors' products, each
/// factor at its own place in the layout.
#[test]
fn the_polynomials_are_the_factors_products() {
    let sh = shape(2, 2, 1, 1, 2, 4);
    let par = [0.7, -0.4, 0.4, -0.2, 0.3, 0.35, 0.2, -0.1];
    let pol = Polys::new(&sh, &par);
    let (a, c) = reduced(&sh, &par);
    assert_eq!(pol.beta, [0.7, -0.4]);
    assert_eq!(pol.a, a);
    assert_eq!(pol.c, c);
}

/// Each factor of the unconstrained coordinates is transformed on its own
/// where its setting is on, and the Jacobian is the transform's derivative.
#[test]
fn the_jacobian_of_the_parameters_is_their_derivative() {
    let x = [0.7, -0.4, 0.8, -0.6, 0.9, -0.3, 0.5, -0.7];
    for (stationary, invertible) in [(true, true), (true, false), (false, true), (false, false)] {
        let sh = Shape {
            stationary,
            invertible,
            ..shape(2, 2, 1, 1, 2, 4)
        };
        let (par, jac) = sh.params(&x);
        assert_eq!(&par[..2], &x[..2]);
        if !stationary {
            assert_eq!(par[2..4], x[2..4]);
            assert_eq!(par[5], x[5]);
        }
        if !invertible {
            assert_eq!(par[4], x[4]);
            assert_eq!(par[6..8], x[6..8]);
        }
        let n = x.len();
        for m in 0..n {
            let h = 1e-6;
            let (mut up, mut down) = (x, x);
            up[m] += h;
            down[m] -= h;
            let (up, down) = (sh.params(&up).0, sh.params(&down).0);
            for i in 0..n {
                let want = (up[i] - down[i]) / (2.0 * h);
                close(jac[i * n + m], want, 1e-6, &format!("d{i}/d{m}"));
            }
        }
    }
}

/// Sizes that place every factor apart: `phi` at 2, `theta` at 3 and 4,
/// `Phi` at 5 to 7, `Theta` at 8.
fn apart() -> Shape {
    shape(2, 1, 2, 3, 1, 12)
}

/// `apart()`'s parameters all 0 but for one entry.
fn only(at: usize, v: f64) -> Vec<f64> {
    let mut par = vec![0.0; 9];
    par[at] = v;
    par
}

/// A factor outside the region counts where the prediction needs it inside:
/// a moving-average one always, an autoregressive one where its stationarity
/// is enforced; a coefficient of exactly 1 is outside.
#[test]
fn a_factor_outside_the_region_is_seen_at_its_own_place() {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    // The last coefficient of each factor, whether it is a moving average's.
    for (at, ma) in [(2, false), (4, true), (7, false), (8, true)] {
        for v in [1.0, -1.0, 1.5] {
            let par = only(at, v);
            for (stationary, invertible) in [(true, true), (false, false)] {
                let sh = Shape {
                    stationary,
                    invertible,
                    ..apart()
                };
                let enforced = if ma { invertible } else { stationary };
                let what = format!("{at} {v} {stationary}");
                assert_eq!(sh.inside(&par, &mut a, &mut b), !(ma || enforced), "{what}");
                assert_eq!(sh.ma_inside(&par, &mut a, &mut b), !ma, "{what}");
                assert_eq!(
                    sh.par_on_bound(&par, &mut a, &mut b),
                    ma || enforced,
                    "{what}"
                );
                assert_eq!(sh.ma_outside(&par), ma && !invertible, "{what}");
            }
        }
    }
    // Each factor near its bound on its own, and no factor read into its
    // neighbour: a slice running over one would not be inside.
    let sh = apart();
    let par = [0.0, 0.0, 0.9, 0.0, 0.9, 0.0, 0.0, 0.9, 0.9];
    assert!(sh.inside(&par, &mut a, &mut b) && sh.ma_inside(&par, &mut a, &mut b));
    assert!(!sh.par_on_bound(&par, &mut a, &mut b));
    // Just inside, every factor is.
    for at in [2, 4, 7, 8] {
        let par = only(at, 0.5);
        assert!(sh.inside(&par, &mut a, &mut b) && sh.ma_inside(&par, &mut a, &mut b));
    }
}

/// The pair tests read the last coefficient of each factor, `(phi_p,
/// theta_q)` and `(Phi_P, Theta_Q)`, where both orders are above 0.
#[test]
fn the_pairs_are_the_last_coefficients_of_both_factors() {
    for k in [0, 2] {
        for p in [0, 1, 3] {
            for q in [0, 1, 2] {
                for sp in [0, 1, 2] {
                    for sq in [0, 1, 3] {
                        let want = [
                            (p > 0 && q > 0).then(|| (k + p - 1, k + p + q - 1)),
                            (sp > 0 && sq > 0)
                                .then(|| (k + p + q + sp - 1, k + p + q + sp + sq - 1)),
                        ];
                        assert_eq!(
                            shape(k, p, q, sp, sq, 4).pairs(),
                            want,
                            "{k} {p} {q} {sp} {sq}"
                        );
                    }
                }
            }
        }
    }
}

/// The rings are six and two a regressor, each as long as the largest lag
/// read; rings of any other shape are refused.
#[test]
fn the_rings_are_shaped_by_the_orders() {
    let sh = shape(2, 2, 1, 1, 2, 4);
    let l = sh.lags();
    assert_eq!(l, 9);
    let good = Rings::new(&sh);
    let held: usize = [&good.z, &good.e, &good.u, &good.v, &good.r, &good.g]
        .into_iter()
        .chain(&good.xw)
        .chain(&good.xf)
        .map(VecDeque::len)
        .sum();
    assert_eq!(Rings::len(&sh), held);
    assert!(good.shaped(&sh));
    let damage: [fn(&mut Rings); 12] = [
        |r| r.z.push_back(0.0),
        |r| r.e.push_back(0.0),
        |r| r.u.push_back(0.0),
        |r| r.v.push_back(0.0),
        |r| r.r.push_back(0.0),
        |r| r.g.push_back(0.0),
        |r| r.xw.push(r.z.clone()),
        |r| r.xf.push(r.z.clone()),
        |r| r.xw.truncate(1),
        |r| r.xf.truncate(1),
        |r| r.xw[1].push_back(0.0),
        |r| r.xf[1].push_back(0.0),
    ];
    for (i, f) in damage.into_iter().enumerate() {
        let mut r = good.clone();
        f(&mut r);
        assert!(!r.shaped(&sh), "case {i}");
    }
}

/// A ring holding `base + lag / 100` at each lag back.
fn ring(l: usize, base: f64) -> VecDeque<f64> {
    (1..=l).rev().map(|lag| base + lag as f64 / 100.0).collect()
}

/// The prediction of `z` is `-sum A_i z_{t-i} + sum C_j e_{t-j}`, and `psi`
/// reads each signal at its parameters' lags, the seasonal ones at multiples
/// of the season.
#[test]
fn the_prediction_and_psi_read_the_rings_at_their_lags() {
    let sh = shape(2, 2, 1, 2, 2, 4);
    let par = [0.7, -0.4, 0.4, -0.2, 0.3, 0.35, 0.15, 0.2, -0.1];
    let pol = Polys::new(&sh, &par);
    let l = sh.lags();
    let mut r = Rings::new(&sh);
    r.z = ring(l, 1.0);
    r.e = ring(l, 2.0);
    r.u = ring(l, 3.0);
    r.v = ring(l, 4.0);
    r.r = ring(l, 5.0);
    r.g = ring(l, 6.0);
    let at = |base: f64, lag: usize| base + lag as f64 / 100.0;
    let (a, c) = reduced(&sh, &par);
    let want: f64 = c
        .iter()
        .enumerate()
        .skip(1)
        .map(|(j, v)| v * at(2.0, j))
        .sum::<f64>()
        - a.iter()
            .enumerate()
            .skip(1)
            .map(|(i, v)| v * at(1.0, i))
            .sum::<f64>();
    close(r.z_hat(&pol), want, 1e-12, "z hat");
    let mut psi = Vec::new();
    r.psi(&sh, &[9.0, 8.0], &mut psi);
    let want = [
        9.0,
        8.0,
        at(3.0, 1),
        at(3.0, 2),
        at(5.0, 1),
        at(4.0, 4),
        at(4.0, 8),
        at(6.0, 4),
        at(6.0, 8),
    ];
    assert_eq!(psi, want);
}

/// Without regressors the slot's regression part is 0 whether or not they
/// are known; with them it is unknown without them.
#[test]
fn a_slot_without_regressors_has_no_regression_part() {
    let none = Polys::new(&shape(0, 1, 0, 0, 0, 1), &[0.5]);
    assert_eq!(Rings::exog(&none, None), 0.0);
    let one = Polys::new(&shape(1, 1, 0, 0, 0, 1), &[2.0, 0.5]);
    assert_eq!(Rings::exog(&one, Some(&[3.0])), 6.0);
    assert!(Rings::exog(&one, None).is_nan());
}

/// What a walk hands over, comparably.
type Seen = Option<(Option<f64>, f64, Option<Vec<f64>>)>;

fn walked(buf: &Buffer, k: usize) -> Vec<Seen> {
    let mut out = Vec::new();
    buf.walk(k, |ev| {
        out.push(match ev {
            Ev::Slot(w, wt, xw) => Some((w, wt, xw.map(<[f64]>::to_vec))),
            Ev::Break => None,
        });
    });
    out
}

/// A walk hands a run's slots one at a time, with no regressor known where
/// there are any, and each break; a slot of no weight or no value is not
/// observed, and one with an unknown regressor hands none.
#[test]
fn a_walk_hands_every_slot_and_break_in_order() {
    let nan = f64::NAN;
    let entries = |k: usize| {
        let mut b = Buffer::default();
        let x = |v: f64| vec![v; k];
        b.push(1.0, 2.0, Some(&x(5.0)), k);
        b.push_unseen(k);
        b.push_unseen(k);
        b.push_break(k);
        b.push(3.0, 0.0, Some(&x(6.0)), k);
        b.push_unseen(k);
        b.push(nan, 1.0, Some(&x(7.0)), k);
        b.push(4.0, 1.0, None, k);
        b
    };
    for k in [0, 2] {
        let known = |v: f64| Some(vec![v; k]);
        let unknown = (k == 0).then(Vec::new);
        let want = vec![
            Some((Some(1.0), 2.0, known(5.0))),
            Some((None, 0.0, unknown.clone())),
            Some((None, 0.0, unknown.clone())),
            None,
            Some((None, 0.0, known(6.0))),
            Some((None, 0.0, unknown.clone())),
            Some((None, 1.0, known(7.0))),
            Some((Some(4.0), 1.0, if k == 0 { Some(Vec::new()) } else { None })),
        ];
        let buf = entries(k);
        assert_eq!(walked(&buf, k), want, "k {k}");
        // A zero-weight slot is no run: the next unseen one starts its own.
        assert_eq!(buf.len(), 7, "k {k}");
    }
}

/// The oldest entry out gives its weight only where it was an observed slot.
#[test]
fn the_entry_dropped_gives_its_weight_only_where_observed() {
    let mut b = Buffer::default();
    b.push(1.0, 2.0, Some(&[5.0]), 1);
    b.push(3.0, 0.0, Some(&[6.0]), 1);
    b.push(f64::NAN, 1.5, Some(&[7.0]), 1);
    b.push_unseen(1);
    b.push_break(1);
    let mut got = Vec::new();
    for left in (0..5).rev() {
        got.push(b.pop_front(1));
        assert_eq!((b.len(), b.xw.len()), (left, left));
    }
    assert_eq!(got, [Some(2.0), None, None, None, None]);
    assert_eq!(b.pop_front(1), None);
}

/// `J' v`, for a `J` that is not symmetric.
#[test]
fn transposed_is_the_transpose_times_the_vector() {
    let j = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0];
    let v = [1.0, -1.0, 2.0];
    let want: Vec<f64> = (0..3)
        .map(|a| (0..3).map(|c| j[c * 3 + a] * v[c]).sum())
        .collect();
    assert_eq!(transposed(&j, &v, 3), want);
}

/// A buffer of two regressors with null values, zero weights, a run, unknown
/// regressors and a break.
fn uneven(seed: u64) -> Buffer {
    let mut g = crate::SplitMix64::new(seed);
    let mut b = Buffer::default();
    let mut w = 0.0;
    for i in 0..90 {
        let x = [g.uniform() - 0.5, 2.0 * g.uniform() - 1.0];
        w = 0.5 * w + g.uniform() - 0.5 + 0.8 * x[0];
        if i == 30 {
            b.push_break(2);
        }
        if i % 17 == 5 {
            b.push_unseen(2);
            b.push_unseen(2);
        }
        let value = if i % 11 == 3 { f64::NAN } else { w };
        let weight = if i % 13 == 7 { 0.0 } else { 0.5 + g.uniform() };
        let known = i % 19 != 9;
        b.push(value, weight, known.then_some(&x[..]), 2);
    }
    b
}

/// Each observed slot's weight and residual under `par`, by the recursion of
/// the module's docs written out: `ẑ_t = -sum A_i z_{t-i} + sum C_j e_{t-j}`,
/// `e_t = w_t - xw' beta - ẑ_t`; a slot not observed keeps `z_t = ẑ_t` and
/// `e_t = 0`; a break starts the past again from zero.
fn residuals(sh: &Shape, buf: &Buffer, par: &[f64]) -> Vec<(f64, f64)> {
    let (a, c) = reduced(sh, par);
    let beta = &par[..sh.k];
    let (mut z, mut e): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut out = Vec::new();
    for seen in walked(buf, sh.k) {
        let Some((w, wt, xw)) = seen else {
            z.clear();
            e.clear();
            continue;
        };
        let at = |v: &[f64], lag: usize| {
            if lag <= v.len() {
                v[v.len() - lag]
            } else {
                0.0
            }
        };
        let z_hat: f64 = c
            .iter()
            .enumerate()
            .skip(1)
            .map(|(j, v)| v * at(&e, j))
            .sum::<f64>()
            - a.iter()
                .enumerate()
                .skip(1)
                .map(|(i, v)| v * at(&z, i))
                .sum::<f64>();
        match (w, xw) {
            (Some(w), Some(x)) => {
                let exog: f64 = x.iter().zip(beta).map(|(x, b)| x * b).sum();
                let res = w - exog - z_hat;
                z.push(z_hat + res);
                e.push(res);
                out.push((wt, res));
            }
            _ => {
                z.push(z_hat);
                e.push(0.0);
            }
        }
    }
    out
}

/// `sum w e psi` and `sum w psi psi'` with `psi = -de/dpar` by central
/// differences of the residuals.
fn sums_by_differences(sh: &Shape, buf: &Buffer, par: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = par.len();
    let at = residuals(sh, buf, par);
    let psi: Vec<Vec<f64>> = (0..n)
        .map(|m| {
            let h = 1e-6;
            let (mut up, mut down) = (par.to_vec(), par.to_vec());
            up[m] += h;
            down[m] -= h;
            residuals(sh, buf, &up)
                .iter()
                .zip(residuals(sh, buf, &down))
                .map(|(u, d)| -(u.1 - d.1) / (2.0 * h))
                .collect()
        })
        .collect();
    let g = (0..n)
        .map(|i| at.iter().zip(&psi[i]).map(|((w, e), p)| w * e * p).sum())
        .collect();
    let h = (0..n * n)
        .map(|at_ij| {
            let (i, j) = (at_ij / n, at_ij % n);
            at.iter()
                .enumerate()
                .map(|(t, (w, _))| w * psi[i][t] * psi[j][t])
                .sum()
        })
        .collect();
    (g, h)
}

/// The buffer's sums are those of the recursion's residuals and their exact
/// derivatives, with slots missing, a run and a break.
#[test]
fn the_sums_are_the_residuals_and_their_derivatives() {
    let sh = shape(2, 2, 1, 1, 1, 4);
    let par = [0.7, -0.4, 0.4, -0.2, 0.3, 0.35, 0.2];
    let buf = uneven(61);
    let sums = run(&sh, &buf, &par, true);
    let res = residuals(&sh, &buf, &par);
    let total = |f: &dyn Fn(f64, f64) -> f64| res.iter().map(|&(w, e)| f(w, e)).sum::<f64>();
    close(sums.s, total(&|w, e| w * e * e), 1e-12, "s");
    close(sums.w, total(&|w, _| w), 1e-12, "w");
    close(sums.w2, total(&|w, _| w * w), 1e-12, "w2");
    let (g, h) = sums_by_differences(&sh, &buf, &par);
    for (i, (a, b)) in sums.g.iter().zip(&g).enumerate() {
        close(*a, *b, 1e-6, &format!("g{i}"));
    }
    for (i, (a, b)) in sums.h.iter().zip(&h).enumerate() {
        close(*a, *b, 1e-6, &format!("h{i}"));
    }
}

/// The objective is `-W/2 ln(S/W)` at the constrained parameters, its
/// gradient the derivative in the unconstrained ones and its matrix `J'
/// (sum w psi psi') J / sigma2`, a dead regressor's diagonal 1.
#[test]
fn the_objective_is_the_concentrated_likelihood_of_the_unconstrained() {
    let sh = shape(2, 2, 1, 1, 1, 4);
    let x = [0.7, -0.4, 0.5, -0.3, 0.4, 0.3, 0.2];
    let buf = uneven(62);
    let value = |x: &[f64]| {
        let par = sh.params(x).0;
        let res = residuals(&sh, &buf, &par);
        let w: f64 = res.iter().map(|r| r.0).sum();
        let s: f64 = res.iter().map(|r| r.0 * r.1 * r.1).sum();
        (-0.5 * w * (s / w).ln(), w, s)
    };
    let (f, w, s) = value(&x);
    let got = objective(&sh, &buf, &x, true, &[false, false]);
    close(got.f, f, 1e-12, "f");
    let n = x.len();
    for m in 0..n {
        let h = 1e-6;
        let (mut up, mut down) = (x, x);
        up[m] += h;
        down[m] -= h;
        let want = (value(&up).0 - value(&down).0) / (2.0 * h);
        close(got.g[m], want, 1e-5, &format!("g{m}"));
    }
    let (par, jac) = sh.params(&x);
    let (_, h) = sums_by_differences(&sh, &buf, &par);
    let sigma2 = s / w;
    for a in 0..n {
        for b in 0..n {
            let want: f64 = (0..n)
                .flat_map(|c| (0..n).map(move |d| (c, d)))
                .map(|(c, d)| jac[c * n + a] * h[c * n + d] * jac[d * n + b])
                .sum::<f64>()
                / sigma2;
            close(got.h[a * n + b], want, 1e-5, &format!("h{a}{b}"));
        }
    }
    let plain = objective(&sh, &buf, &x, false, &[false, false]);
    close(plain.f, f, 1e-12, "f alone");
    assert!(plain.g.iter().chain(&plain.h).all(|v| *v == 0.0));
    let dead = objective(&sh, &buf, &x, true, &[false, true]);
    for a in 0..n {
        for b in 0..n {
            let want = if a == 1 && b == 1 {
                1.0
            } else {
                got.h[a * n + b]
            };
            assert_eq!(dead.h[a * n + b], want, "{a}{b}");
        }
    }
}

/// A buffer of no residual, or of no observed slot, has no likelihood.
#[test]
fn a_buffer_without_spread_or_weight_has_no_likelihood() {
    let sh = shape(0, 1, 0, 0, 0, 1);
    let mut zeros = Buffer::default();
    for _ in 0..5 {
        zeros.push(0.0, 1.0, None, 0);
    }
    for buf in [zeros, Buffer::default()] {
        for grad in [false, true] {
            let got = objective(&sh, &buf, &[0.3], grad, &[]);
            assert_eq!(
                (got.f, got.g, got.h),
                (f64::NEG_INFINITY, vec![0.0], vec![0.0])
            );
        }
    }
}

/// An observed slot: its weight, value and regressors.
type Row = (f64, f64, Vec<f64>);

/// The spreads are those of the observed slots with every regressor known:
/// each regressor's standard deviation, root mean square and whether it is 0
/// throughout, the values' standard deviation, and each regressor's mean and
/// mean square.
#[test]
fn the_spreads_are_of_the_observed_slots() {
    let sh = shape(2, 1, 0, 0, 0, 1);
    let mut buf = uneven(63);
    for x in buf.xw.iter_mut().skip(1).step_by(2) {
        if !x.is_nan() {
            *x = 0.0;
        }
    }
    let rows: Vec<Row> = walked(&buf, 2)
        .into_iter()
        .filter_map(|s| match s {
            Some((Some(w), wt, Some(x))) => Some((wt, w, x)),
            _ => None,
        })
        .collect();
    let sw: f64 = rows.iter().map(|r| r.0).sum();
    let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.0 * f(r)).sum::<f64>() / sw;
    let sd = |f: &dyn Fn(&Row) -> f64| {
        let m = mean(f);
        mean(&|r| (f(r) - m) * (f(r) - m)).sqrt()
    };
    let (got_sd, rms, dead, w_sd, moments) = spreads(&sh, &buf);
    assert_eq!(dead, [false, true]);
    close(w_sd, sd(&|r| r.1), 1e-12, "sd w");
    for i in 0..2 {
        close(got_sd[i], sd(&|r| r.2[i]), 1e-12, "sd");
        close(rms[i], mean(&|r| r.2[i] * r.2[i]).sqrt(), 1e-12, "rms");
        close(moments[2 * i], mean(&|r| r.2[i]), 1e-12, "mean");
        close(
            moments[2 * i + 1],
            mean(&|r| r.2[i] * r.2[i]),
            1e-12,
            "square",
        );
    }
    let (sd, rms, dead, w_sd, moments) = spreads(&sh, &Buffer::default());
    assert_eq!((sd, rms, w_sd), (vec![0.0; 2], vec![0.0; 2], 0.0));
    assert_eq!((dead, moments), (vec![true; 2], vec![0.0; 4]));
}

/// The start's regression coefficients solve the weighted normal equations
/// of the observed slots, a regressor that is 0 throughout held at 0, and
/// all 0 where the equations are singular.
#[test]
fn the_starts_coefficients_are_the_weighted_least_squares() {
    let sh = shape(2, 1, 0, 0, 0, 1);
    let buf = uneven(64);
    let (mut a, mut b) = (vec![0.0; 4], vec![0.0; 2]);
    for seen in walked(&buf, 2) {
        let Some((Some(w), wt, Some(x))) = seen else {
            continue;
        };
        for i in 0..2 {
            b[i] += wt * x[i] * w;
            for j in 0..2 {
                a[i * 2 + j] += wt * x[i] * x[j];
            }
        }
    }
    let got = ols(&sh, &buf, &[false, false]);
    for (g, w) in got.iter().zip(oracle::solve(&a, &b)) {
        close(*g, w, 1e-12, "beta");
    }
    let mut flat = buf.clone();
    for x in flat.xw.iter_mut().skip(1).step_by(2) {
        if !x.is_nan() {
            *x = 0.0;
        }
    }
    let got = ols(&sh, &flat, &[false, true]);
    let (num, den) = walked(&flat, 2)
        .into_iter()
        .filter_map(|s| match s {
            Some((Some(w), wt, Some(x))) => Some((wt * x[0] * w, wt * x[0] * x[0])),
            _ => None,
        })
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    close(got[0], num / den, 1e-12, "beta beside a flat one");
    assert_eq!(got[1], 0.0);
    assert_eq!(ols(&sh, &flat, &[false, false]), [0.0, 0.0]);
}
