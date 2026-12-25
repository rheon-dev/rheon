//! Every prior solve path against the penalized least squares it is: with
//! `β̃ = (β₀ + m'β, s ∘ β)` about the rows' means `m` and scales `s` (1 where
//! not standardized, the mean then not taken into the intercept),
//!
//! ```text
//! Σ w (y − β₀ − x'β)² + Σ_i P_i (s_i (β_i − c_i))² + τ Σ_i (s_i (β_i − p_i))²
//!                     + τ (β̃₀ − p̃₀)²
//! ```
//!
//! `P_i` the ridge (`W ρ`, or `ρ m̄` on the sum scale and on every
//! coefficient), `c` the static prior, `p` the dynamic one, `τ` the prior's
//! weight in rows of mean weight `m̄`. The normal equations are built from the
//! raw rows and solved by the oracle's LU; a constrained fit is checked by its
//! KKT conditions.

use super::*;
use crate::oracle;

type Row = (Vec<f64>, [f64; 2], f64);

const RHO: f64 = 0.15;
const TAU: f64 = 4.0;
const K: usize = 3;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 - 0.5
}

/// Rows of three features of unlike scales and levels, two targets and
/// weights; feature `constant` held at 1.5 where given. Target 1 is absent on
/// every third row where `gaps`.
fn rows(constant: Option<usize>) -> Vec<Row> {
    let mut s = 31u64;
    (0..40)
        .map(|_| {
            let mut x: Vec<f64> = (0..K)
                .map(|a| (a as f64 + 1.0) * (lcg(&mut s) + a as f64 * 0.5))
                .collect();
            if let Some(c) = constant {
                x[c] = 1.5;
            }
            let y0 = 0.5 + x[0] - 0.4 * x[1] + 0.3 * lcg(&mut s);
            let y1 = -1.0 + 0.2 * x[1] + 0.5 * x[2] + 0.3 * lcg(&mut s);
            (x, [y0, y1], 1.5 + lcg(&mut s))
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Mode {
    intercept: bool,
    standardize: bool,
    ridge_scale: bool,
    include_intercept: bool,
    static_prior: bool,
    relative: bool,
    gaps: bool,
    constant: Option<usize>,
}

impl Mode {
    fn base() -> Self {
        Self {
            intercept: true,
            standardize: false,
            ridge_scale: false,
            include_intercept: true,
            static_prior: false,
            relative: false,
            gaps: false,
            constant: None,
        }
    }

    /// Every mode the prior solve takes, one setting varied at a time from
    /// each of the three base forms (centred, centred standardized, through
    /// the origin).
    fn all() -> Vec<Self> {
        let mut out = Vec::new();
        for intercept in [true, false] {
            for standardize in [false, true] {
                for include_intercept in [true, false] {
                    // No intercept, none to leave out of the prior.
                    if !intercept && !include_intercept {
                        continue;
                    }
                    for static_prior in [false, true] {
                        for gaps in [false, true] {
                            for constant in [None, Some(1)] {
                                out.push(Self {
                                    intercept,
                                    standardize,
                                    include_intercept,
                                    static_prior,
                                    gaps,
                                    constant,
                                    ..Self::base()
                                });
                                if !standardize {
                                    out.push(Self {
                                        intercept,
                                        include_intercept,
                                        static_prior,
                                        gaps,
                                        constant,
                                        ridge_scale: true,
                                        ..Self::base()
                                    });
                                    out.push(Self {
                                        intercept,
                                        include_intercept,
                                        static_prior,
                                        gaps,
                                        constant,
                                        relative: true,
                                        ..Self::base()
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn cfg(&self) -> EwRidgeCfg {
        EwRidgeCfg {
            n_features: K,
            n_targets: 2,
            fit_intercept: self.intercept,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: vec![RHO],
            feature_sets: vec![],
            standardize: self.standardize,
            ridge_scale: self.ridge_scale,
            coef_prior: self.static_prior.then(|| {
                let c0 = self.static_coefs();
                vec![c0.clone(), c0]
            }),
            session_shrink: None,
            long_half_life: None,
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: if self.gaps {
                TargetGaps::Pairwise
            } else {
                TargetGaps::OwnRows
            },
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: Some(TAU),
            prior_include_intercept: self.include_intercept,
        }
    }

    fn k_total(&self) -> usize {
        K + usize::from(self.intercept)
    }

    fn static_coefs(&self) -> Vec<f64> {
        [0.7, -0.3, 0.9, 0.2][..self.k_total()].to_vec()
    }

    fn dynamic(&self) -> Vec<Vec<f64>> {
        vec![
            [1.2, 0.4, -0.8, 0.6][..self.k_total()].to_vec(),
            [-0.5, 1.1, 0.3, -0.2][..self.k_total()].to_vec(),
        ]
    }

    fn model(&self, cfg: EwRidgeCfg, data: &[Row]) -> EwRidge {
        let mut m = EwRidge::new(cfg).unwrap();
        if self.relative {
            m.set_ridge_relative(true).unwrap();
        }
        m.set_dynamic_prior(Some(self.dynamic())).unwrap();
        for (i, (x, y, w)) in data.iter().enumerate() {
            let y1 = (!self.gaps || i % 3 != 2).then_some(y[1]);
            m.step(x, &[Some(y[0]), y1], 1.0, *w);
        }
        m
    }

    /// The normal equations `(A, b)` of target `t`'s objective over `data`,
    /// and the coefficients held fixed (a standardized column without spread
    /// takes the dynamic prior).
    fn equations(&self, t: usize, data: &[Row]) -> (Vec<f64>, Vec<f64>, Vec<Option<f64>>) {
        let off = usize::from(self.intercept);
        let kc = self.k_total();
        let held = |i: usize| t == 0 || !self.gaps || i % 3 != 2;
        let of_t: Vec<&Row> = data
            .iter()
            .enumerate()
            .filter(|(i, _)| held(*i))
            .map(|(_, r)| r)
            .collect();
        // The Gram's rows: every row under pairwise gaps, the target's own
        // otherwise. The target's side is over its own rows.
        let gram: Vec<&Row> = if self.gaps {
            data.iter().collect()
        } else {
            of_t.clone()
        };
        let weight = |rs: &[&Row]| rs.iter().map(|r| r.2).sum::<f64>();
        let w_t = weight(&of_t);
        // A pseudo-row's size: the target's rows' mean weight, the Gram's on
        // the sum scale.
        let sized = if self.ridge_scale { &gram } else { &of_t };
        let unit = weight(sized) / sized.len() as f64;
        let tau = TAU * unit;
        let mean = |rs: &[&Row], f: &dyn Fn(&Row) -> f64| {
            rs.iter().map(|r| r.2 * f(r)).sum::<f64>() / weight(rs)
        };
        // Centred forms read features about the target's own means.
        let m: Vec<f64> = (0..K).map(|a| mean(&of_t, &|r| r.0[a])).collect();
        let gm: Vec<f64> = (0..K).map(|a| mean(&gram, &|r| r.0[a])).collect();
        let var: Vec<f64> = (0..K)
            .map(|a| mean(&gram, &|r| (r.0[a] - gm[a]).powi(2)))
            .collect();
        let raw: Vec<f64> = (0..K).map(|a| mean(&gram, &|r| r.0[a] * r.0[a])).collect();
        let y_bar = mean(&of_t, &|r| r.1[t]);
        // The data's side of the equations: the Gram at the target's weight,
        // the target's own cross-moments.
        let z = |r: &Row| {
            let mut z = Vec::with_capacity(kc);
            if self.intercept {
                z.push(1.0);
            }
            z.extend_from_slice(&r.0);
            z
        };
        let mut a = vec![0.0; kc * kc];
        let mut b = vec![0.0; kc];
        if self.intercept && !self.ridge_scale {
            // `W (C + m m')` about the target's means, `W (c + m ȳ)`.
            let cov = |i: usize, j: usize| mean(&gram, &|r| (r.0[i] - gm[i]) * (r.0[j] - gm[j]));
            let xy = |i: usize| mean(&of_t, &|r| (r.0[i] - m[i]) * (r.1[t] - y_bar));
            a[0] = w_t;
            b[0] = w_t * y_bar;
            for i in 0..K {
                a[(i + 1) * kc] = w_t * m[i];
                a[i + 1] = w_t * m[i];
                for j in 0..K {
                    a[(i + 1) * kc + j + 1] = w_t * (cov(i, j) + m[i] * m[j]);
                }
                b[i + 1] = w_t * (xy(i) + m[i] * y_bar);
            }
        } else {
            for i in 0..kc {
                for j in 0..kc {
                    a[i * kc + j] = w_t * mean(&gram, &|r| z(r)[i] * z(r)[j]);
                }
                b[i] = w_t * mean(&of_t, &|r| z(r)[i] * r.1[t]);
            }
        }
        // The penalties, on the slopes in their standardized coordinates and
        // on the intercept as `β̃₀`.
        let s2: Vec<f64> = (0..K)
            .map(|a| {
                if !self.standardize {
                    1.0
                } else if self.intercept {
                    var[a]
                } else {
                    raw[a]
                }
            })
            .collect();
        let p = self.dynamic()[t].clone();
        let c = if self.static_prior {
            self.static_coefs()
        } else {
            vec![0.0; kc]
        };
        for i in 0..K {
            let at = off + i;
            let ridge = if self.ridge_scale {
                RHO * unit
            } else if self.relative {
                w_t * RHO * if self.intercept { var[i] } else { raw[i] }
            } else {
                w_t * RHO
            };
            a[at * kc + at] += (ridge + tau) * s2[i];
            b[at] += ridge * s2[i] * c[at] + tau * s2[i] * p[at];
        }
        if self.intercept {
            if self.ridge_scale {
                a[0] += RHO * unit;
                b[0] += RHO * unit * c[0];
            }
            if self.include_intercept {
                // `β̃₀ = β₀ + m'β` standardized, `β₀` itself otherwise.
                let u: Vec<f64> = (0..kc)
                    .map(|i| {
                        if i == 0 {
                            1.0
                        } else if self.standardize {
                            m[i - 1]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let p0: f64 = u.iter().zip(&p).map(|(u, p)| u * p).sum();
                for i in 0..kc {
                    for j in 0..kc {
                        a[i * kc + j] += tau * u[i] * u[j];
                    }
                    b[i] += tau * u[i] * p0;
                }
            }
        }
        // A standardized column without spread takes the dynamic prior.
        let fixed: Vec<Option<f64>> = (0..kc)
            .map(|at| {
                if at < off || !self.standardize {
                    return None;
                }
                let i = at - off;
                (self.constant == Some(i) && (self.intercept || raw[i] == 0.0)).then_some(p[at])
            })
            .collect();
        (a, b, fixed)
    }
}

/// The minimizer of `½ β' A β − b' β` with `fixed` held and, where given,
/// the slopes' linear equality `r' β = v` (by its KKT system).
fn minimize(
    a: &[f64],
    b: &[f64],
    fixed: &[Option<f64>],
    equality: Option<(&[f64], f64)>,
) -> Vec<f64> {
    let kc = b.len();
    let free: Vec<usize> = (0..kc).filter(|&i| fixed[i].is_none()).collect();
    let off = kc - equality.map_or(K, |e| e.0.len());
    let n = free.len() + usize::from(equality.is_some());
    let mut m = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for (i, &p) in free.iter().enumerate() {
        for (j, &q) in free.iter().enumerate() {
            m[i * n + j] = a[p * kc + q];
        }
        rhs[i] = b[p]
            - (0..kc)
                .filter_map(|q| fixed[q].map(|v| a[p * kc + q] * v))
                .sum::<f64>();
    }
    if let Some((row, v)) = equality {
        let last = n - 1;
        let at = |p: usize| if p >= off { row[p - off] } else { 0.0 };
        for (i, &p) in free.iter().enumerate() {
            m[i * n + last] = at(p);
            m[last * n + i] = at(p);
        }
        rhs[last] = v
            - (0..kc)
                .filter_map(|q| fixed[q].map(|f| at(q) * f))
                .sum::<f64>();
    }
    let x = oracle::solve(&m, &rhs);
    let mut out: Vec<f64> = fixed.iter().map(|f| f.unwrap_or(0.0)).collect();
    for (i, &p) in free.iter().enumerate() {
        out[p] = x[i];
    }
    out
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-8 * w.abs().max(1.0),
            "{what} {i}: {got:?} vs {want:?}"
        );
    }
}

/// Every mode's coefficients, for both targets, are its penalized least
/// squares'.
#[test]
fn every_prior_solve_is_its_penalized_least_squares() {
    for mode in Mode::all() {
        let data = rows(mode.constant);
        let m = mode.model(mode.cfg(), &data);
        for t in 0..2 {
            let (a, b, fixed) = mode.equations(t, &data);
            let want = minimize(&a, &b, &fixed, None);
            close(
                &m.coefficients().unwrap()[t],
                &want,
                &format!("{mode:?} target {t}"),
            );
        }
        assert_eq!(m.solve_failures, 0, "{mode:?}");
    }
}

/// Under a linear equality on the slopes, the minimizer on it, for every
/// mode that takes one.
#[test]
fn a_linear_equality_holds_the_minimum_on_it() {
    let row = [1.0, -2.0, 0.5];
    for mode in Mode::all() {
        if mode.relative {
            continue;
        }
        let data = rows(mode.constant);
        let mut c = mode.cfg();
        c.constraints = Some(LinearConstraints {
            matrix: vec![row.to_vec()],
            rhs: vec![0.75],
        });
        let m = mode.model(c, &data);
        for t in 0..2 {
            let (a, b, fixed) = mode.equations(t, &data);
            let want = minimize(&a, &b, &fixed, Some((&row, 0.75)));
            close(
                &m.coefficients().unwrap()[t],
                &want,
                &format!("{mode:?} target {t}"),
            );
        }
    }
}

/// Under bounds on the slopes (and a fixed sum), the KKT conditions: within
/// the box, the gradient 0 (or the sum's multiplier) where free, pushing out
/// where at a bound.
#[test]
fn a_bounded_prior_fit_meets_its_kkt_conditions() {
    for mode in Mode::all() {
        for sum in [None, Some(0.6)] {
            let mut data = rows(mode.constant);
            // A column standardized through the origin has no spread only
            // where it is zero.
            if let (false, true, Some(c)) = (mode.intercept, mode.standardize, mode.constant) {
                data.iter_mut().for_each(|r| r.0[c] = 0.0);
            }
            let (lo, hi) = (vec![-0.1; K], vec![0.45; K]);
            let mut c = mode.cfg();
            c.constraint = Some(crate::Constraint {
                lo: lo.clone(),
                hi: hi.clone(),
                sum,
            });
            let m = mode.model(c, &data);
            let off = usize::from(mode.intercept);
            for t in 0..2 {
                let what = format!("{mode:?} sum {sum:?} target {t}");
                let (mut a, mut b, fixed) = mode.equations(t, &data);
                let kc = mode.k_total();
                // A column with no spread is held to its prior by the prior's
                // weight alone, in rows of the target's mean weight.
                let of_t: Vec<f64> = data
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| t == 0 || !mode.gaps || i % 3 != 2)
                    .map(|(_, r)| r.2)
                    .collect();
                let tau = TAU * of_t.iter().sum::<f64>() / of_t.len() as f64;
                for (at, p) in fixed.iter().enumerate() {
                    if let Some(p) = p {
                        a[at * kc + at] += tau;
                        b[at] += tau * p;
                    }
                }
                let beta = &m.coefficients().unwrap()[t];
                let grad: Vec<f64> = (0..kc)
                    .map(|i| (0..kc).map(|j| a[i * kc + j] * beta[j]).sum::<f64>() - b[i])
                    .collect();
                let scale: f64 = b.iter().map(|v| v.abs()).fold(1.0, f64::max);
                let tol = 1e-7 * scale;
                assert_eq!(m.solve_failures, 0, "{what}");
                if mode.intercept {
                    assert!(grad[0].abs() <= tol, "{what}: {grad:?}");
                }
                let slopes = &beta[off..];
                for (i, &v) in slopes.iter().enumerate() {
                    assert!(v >= lo[i] - 1e-9 && v <= hi[i] + 1e-9, "{what}: {slopes:?}");
                }
                if let Some(s) = sum {
                    assert!((slopes.iter().sum::<f64>() - s).abs() <= 1e-9, "{what}");
                }
                let inner = |i: usize| slopes[i] > lo[i] + 1e-7 && slopes[i] < hi[i] - 1e-7;
                let nu = match sum {
                    None => 0.0,
                    Some(_) => {
                        let free: Vec<usize> = (0..K).filter(|&i| inner(i)).collect();
                        match free.first() {
                            Some(&i) => grad[off + i],
                            None => continue,
                        }
                    }
                };
                for i in 0..K {
                    let g = grad[off + i] - nu;
                    if inner(i) {
                        assert!(g.abs() <= tol, "{what} {i}: {grad:?} {slopes:?}");
                    } else if slopes[i] <= lo[i] + 1e-7 {
                        assert!(g >= -tol, "{what} {i} at lo: {grad:?} {slopes:?}");
                    } else {
                        assert!(g <= tol, "{what} {i} at hi: {grad:?} {slopes:?}");
                    }
                }
            }
        }
    }
}

/// A target with no weight predicts from the dynamic prior alone, projected
/// onto its constraints; where the intercept is in the prior or absent.
#[test]
fn a_target_with_no_weight_takes_the_prior() {
    for mode in Mode::all() {
        if mode.gaps || mode.constant.is_some() || mode.ridge_scale {
            continue;
        }
        let data = rows(None);
        let mut m = EwRidge::new(mode.cfg()).unwrap();
        if mode.relative {
            m.set_ridge_relative(true).unwrap();
        }
        m.set_dynamic_prior(Some(mode.dynamic())).unwrap();
        for (x, y, w) in &data {
            m.step(x, &[Some(y[0]), None], 1.0, *w);
        }
        let beta = &m.coefficients().unwrap()[1];
        if mode.intercept && !mode.include_intercept {
            assert!(beta.iter().all(|b| b.is_nan()), "{mode:?}: {beta:?}");
        } else {
            assert_eq!(beta, &mode.dynamic()[1], "{mode:?}");
        }
    }
}

/// Two targets with no rows share a Gram with no weight: each takes its own
/// prior, and the system kept for it weighs no share of the mean, `0/(0+τ)`,
/// where there is an intercept and none where there is none.
#[test]
fn targets_with_no_rows_each_take_their_prior() {
    for intercept in [true, false] {
        let mode = Mode {
            intercept,
            ..Mode::base()
        };
        let mut c = mode.cfg();
        c.n_targets = 3;
        let mut prior = mode.dynamic();
        prior.push(prior[0].iter().map(|v| v * 3.0).collect());
        let mut m = EwRidge::new(c).unwrap();
        m.set_identify_limit(Some(10.0));
        m.set_dynamic_prior(Some(prior.clone())).unwrap();
        for (x, y, w) in &rows(None) {
            m.step(x, &[Some(y[0]), None, None], 1.0, *w);
        }
        let beta = m.coefficients().unwrap();
        assert_eq!(beta[1], prior[1]);
        assert_eq!(beta[2], prior[2]);
        let share = |j: usize| {
            let at = m.ready.system_of[j];
            m.ready.systems[at].as_ref().unwrap().intercept_weight
        };
        for j in [1, 2] {
            assert_eq!(share(j), intercept.then_some(0.0), "{intercept} {j}");
        }
    }
}

/// A prior so large that its projection onto the constraint overflows is no
/// fit: counted as a failed solve, once for the targets sharing it, whether
/// they have no rows or no column of theirs has any spread.
#[test]
fn a_prior_that_overflows_its_projection_is_a_failed_solve() {
    for (intercept, constant) in [(true, false), (true, true), (false, false), (false, true)] {
        let mode = Mode {
            intercept,
            standardize: constant,
            ..Mode::base()
        };
        let off = usize::from(intercept);
        let mut c = mode.cfg();
        c.n_targets = 3;
        c.constraints = Some(crate::LinearConstraints {
            matrix: vec![vec![1.0, -1.0, 0.0]],
            rhs: vec![0.0],
        });
        let mut huge = mode.dynamic()[0].clone();
        (huge[off], huge[off + 1]) = (1.5e308, -1.5e308);
        let mut m = EwRidge::new(c).unwrap();
        m.set_dynamic_prior(Some(vec![mode.dynamic()[0].clone(), huge.clone(), huge]))
            .unwrap();
        let (x, y, w) = rows(None)[0].clone();
        let x = if constant { flat_point(intercept) } else { x };
        // Targets 1 and 2 have the row where no column has spread, and no row
        // otherwise.
        let other = constant.then_some(y[1]);
        m.step(&x, &[Some(y[0]), other, other], 1.0, w);
        let beta = m.coefficients().unwrap();
        for j in [1, 2] {
            assert!(beta[j].iter().all(|b| b.is_nan()), "{constant} {beta:?}");
        }
        assert_eq!(m.solve_failures, 1, "{intercept} {constant}");
    }
}

/// The cold start is the prior itself, and nothing where the intercept is
/// not in the prior, or a vector's length or value is wrong.
#[test]
fn a_cold_start_needs_a_whole_finite_prior() {
    let mode = Mode::base();
    let m = EwRidge::new(mode.cfg()).unwrap();
    let bp = mode.dynamic()[0].clone();
    let mut out = vec![0.0; 4];
    assert!(m.cold_start_beta(&bp, &mut out));
    assert_eq!(out, bp);
    assert!(!m.cold_start_beta(&bp[..3], &mut out));
    assert!(!m.cold_start_beta(&[1.0, f64::NAN, 0.0, 0.0], &mut out));
    assert!(!m.cold_start_beta(&bp, &mut out[..3]));
    let mode = Mode {
        include_intercept: false,
        ..Mode::base()
    };
    let m = EwRidge::new(mode.cfg()).unwrap();
    assert!(!m.cold_start_beta(&bp, &mut out));
}

/// A point for a row whose columns have no spread: any about a mean, zero
/// through the origin, where spread is about zero.
fn flat_point(intercept: bool) -> Vec<f64> {
    if intercept {
        vec![0.5, 1.5, -1.0]
    } else {
        vec![0.0; K]
    }
}

/// Under two equalities on the slopes, both targets of the shared Gram are
/// the minimizer on them: `[A C'; C 0] [β; λ] = [b; r]`.
#[test]
fn two_linear_equalities_hold_the_minimum_on_both() {
    let matrix = vec![vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
    let rhs = vec![0.5, 0.25];
    for (intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)] {
        let mode = Mode {
            intercept,
            standardize,
            ..Mode::base()
        };
        let off = usize::from(intercept);
        let data = rows(None);
        let mut c = mode.cfg();
        c.constraints = Some(LinearConstraints {
            matrix: matrix.clone(),
            rhs: rhs.clone(),
        });
        let m = mode.model(c, &data);
        for t in 0..2 {
            let (a, b, _) = mode.equations(t, &data);
            let (kc, n) = (b.len(), b.len() + rhs.len());
            let mut kkt = vec![0.0; n * n];
            for i in 0..kc {
                kkt[i * n..i * n + kc].copy_from_slice(&a[i * kc..(i + 1) * kc]);
            }
            for (r, row) in matrix.iter().enumerate() {
                for (i, &v) in row.iter().enumerate() {
                    // The intercept is in no equality.
                    kkt[(kc + r) * n + i + off] = v;
                    kkt[(i + off) * n + kc + r] = v;
                }
            }
            let mut full = b.clone();
            full.extend_from_slice(&rhs);
            let want = oracle::solve(&kkt, &full);
            close(
                &m.coefficients().unwrap()[t],
                &want[..kc],
                &format!("{intercept} {standardize} target {t}"),
            );
        }
    }
}

/// An equality with no slope in it cannot be held: every target of the Gram
/// is without a fit, and the solve is counted as failed, standardized or not,
/// with a column dropped or not. (A spec refuses it; it is set here past the
/// check.)
#[test]
fn an_equality_that_cannot_be_projected_is_a_failed_solve() {
    for (intercept, standardize, constant) in [
        (true, false, None),
        (true, true, None),
        (true, true, Some(2)),
        (false, false, None),
        (false, true, None),
        (false, true, Some(2)),
    ] {
        let mode = Mode {
            intercept,
            standardize,
            constant,
            ..Mode::base()
        };
        let mut data = rows(constant);
        if let (false, Some(c)) = (intercept, constant) {
            // Without spread through the origin: the column is zero.
            data.iter_mut().for_each(|r| r.0[c] = 0.0);
        }
        let mut m = EwRidge::new(mode.cfg()).unwrap();
        m.set_dynamic_prior(Some(mode.dynamic())).unwrap();
        std::sync::Arc::make_mut(&mut m.cfg).constraints = Some(LinearConstraints {
            matrix: vec![vec![1.0, 0.0, 0.0], vec![0.0; 3]],
            rhs: vec![0.5, 0.0],
        });
        // One failure a solve, and each row solves: the two targets share
        // the Gram.
        for (i, (x, y, w)) in data[..8].iter().enumerate() {
            let before = m.solve_failures;
            m.step(x, &[Some(y[0]), Some(y[1])], 1.0, *w);
            assert_eq!(
                m.solve_failures,
                before + 1,
                "{intercept} {standardize} {constant:?} row {i}"
            );
        }
        let beta = m.coefficients().unwrap();
        assert!(
            beta.iter().flatten().all(|b| b.is_nan()),
            "{intercept} {standardize} {constant:?} {beta:?}"
        );
    }
}

/// An equality that pins the one column with a spread leaves no doubt about
/// its slope: the identification ratio is the same however far out in that
/// column a row is.
#[test]
fn a_pinned_slope_adds_nothing_to_a_rows_ratio() {
    for intercept in [true, false] {
        let mode = Mode {
            intercept,
            standardize: true,
            ..Mode::base()
        };
        // The other two columns' one point.
        let held = flat_point(intercept);
        let mut c = mode.cfg();
        c.n_targets = 1;
        c.constraints = Some(LinearConstraints {
            matrix: vec![vec![1.0, 0.0, 0.0]],
            rhs: vec![0.5],
        });
        let mut m = EwRidge::new(c).unwrap();
        m.set_identify_limit(Some(1e6));
        m.set_dynamic_prior(Some(vec![mode.dynamic()[0].clone()]))
            .unwrap();
        for (x, y, w) in &rows(None) {
            m.step(&[x[0], held[1], held[2]], &[Some(y[0])], 1.0, *w);
        }
        assert!((m.coefficients().unwrap()[0][usize::from(intercept)] - 0.5).abs() < 1e-12);
        let ratio = |x0: f64| {
            let mut out = Vec::new();
            assert!(m.row_identification_into(
                &[x0, held[1], held[2]],
                &mut out,
                f64::NEG_INFINITY
            ));
            out[0]
        };
        let (near, far) = (ratio(0.5), ratio(100.0));
        assert!(
            near.is_finite() && (far - near).abs() < 1e-9,
            "{near} {far}"
        );
    }
}

/// With every column constant there is no system to solve: under an equality
/// the slopes are the prior's, moved onto it by the shortest way.
#[test]
fn with_no_column_spread_the_slopes_are_the_prior_on_the_equality() {
    let row = [1.0, -2.0, 0.5];
    for intercept in [true, false] {
        let mode = Mode {
            intercept,
            standardize: true,
            ..Mode::base()
        };
        let skip = usize::from(intercept);
        let mut c = mode.cfg();
        c.constraints = Some(LinearConstraints {
            matrix: vec![row.to_vec()],
            rhs: vec![0.75],
        });
        let data: Vec<Row> = rows(None)
            .into_iter()
            .map(|(_, y, w)| (flat_point(intercept), y, w))
            .collect();
        let m = mode.model(c, &data);
        let norm: f64 = row.iter().map(|v| v * v).sum();
        for (t, prior) in mode.dynamic().iter().enumerate() {
            let off: f64 = row
                .iter()
                .zip(&prior[skip..])
                .map(|(r, p)| r * p)
                .sum::<f64>()
                - 0.75;
            let want: Vec<f64> = row
                .iter()
                .zip(&prior[skip..])
                .map(|(r, p)| p - r * off / norm)
                .collect();
            let got = &m.coefficients().unwrap()[t];
            close(&got[skip..], &want, &format!("{intercept} target {t}"));
            assert!(got[0].is_finite(), "{got:?}");
        }
        assert_eq!(m.solve_failures, 0);
    }
}

/// A Gram whose columns are all constant keeps a system of no columns, and
/// an empty matrix, though the Gram solved before it left one in the scratch.
/// Target 1 has every fourth row, where `x` is one point.
#[test]
fn a_gram_with_no_column_spread_keeps_an_empty_system() {
    for intercept in [true, false] {
        let mode = Mode {
            intercept,
            standardize: true,
            ..Mode::base()
        };
        let mut m = EwRidge::new(mode.cfg()).unwrap();
        m.set_identify_limit(Some(10.0));
        m.set_dynamic_prior(Some(mode.dynamic())).unwrap();
        for (i, (x, y, w)) in rows(None).iter().enumerate() {
            let flat = i % 4 == 3;
            let x = if flat {
                flat_point(intercept)
            } else {
                x.clone()
            };
            m.step(&x, &[Some(y[0]), flat.then_some(y[1])], 1.0, *w);
        }
        let sys = |j: usize| {
            let at = m.ready.system_of[j];
            m.ready.systems[at].as_ref().unwrap()
        };
        assert_eq!((sys(0).z.len(), sys(0).a.len()), (K, K * K));
        assert!(sys(1).z.is_empty() && sys(1).a.is_empty());
    }
}

/// Through the origin a column of zeros has no spread: it takes the dynamic
/// prior, and the other slopes are the minimizer with it held there, on an
/// equality through it or without one.
#[test]
fn a_zero_column_through_the_origin_takes_the_prior() {
    let row = [1.0, -2.0, 0.5];
    for (static_prior, equality) in [(false, false), (true, false), (false, true), (true, true)] {
        let mode = Mode {
            intercept: false,
            standardize: true,
            static_prior,
            constant: Some(1),
            ..Mode::base()
        };
        let mut data = rows(None);
        data.iter_mut().for_each(|r| r.0[1] = 0.0);
        let mut c = mode.cfg();
        if equality {
            c.constraints = Some(LinearConstraints {
                matrix: vec![row.to_vec()],
                rhs: vec![0.75],
            });
        }
        let m = mode.model(c, &data);
        for t in 0..2 {
            let (a, b, fixed) = mode.equations(t, &data);
            assert_eq!(fixed[1], Some(mode.dynamic()[t][1]));
            let want = minimize(&a, &b, &fixed, equality.then_some((&row[..], 0.75)));
            close(
                &m.coefficients().unwrap()[t],
                &want,
                &format!("{static_prior} {equality} target {t}"),
            );
        }
        assert_eq!(m.solve_failures, 0);
    }
}

/// The point of the box `[lo, hi]`, on `sum` where given, closest to `p`:
/// `clip(p − ν)`, with `ν` bisected onto the sum.
fn closest(p: &[f64], lo: f64, hi: f64, sum: Option<f64>) -> Vec<f64> {
    let at = |nu: f64| -> Vec<f64> { p.iter().map(|&v| (v - nu).clamp(lo, hi)).collect() };
    let Some(sum) = sum else { return at(0.0) };
    let (mut under, mut over) = (-100.0, 100.0);
    for _ in 0..200 {
        let mid = 0.5 * (under + over);
        if at(mid).iter().sum::<f64>() > sum {
            under = mid;
        } else {
            over = mid;
        }
    }
    at(under)
}

/// Under bounds, a target with no rows takes its prior, the slopes moved to
/// the closest point of the box and on the sum, though its Gram has rows.
#[test]
fn a_bounded_target_with_no_weight_takes_the_prior() {
    for intercept in [true, false] {
        for standardize in [false, true] {
            for sum in [None, Some(0.6), Some(0.1)] {
                let mode = Mode {
                    intercept,
                    standardize,
                    gaps: true,
                    ..Mode::base()
                };
                let mut c = mode.cfg();
                c.constraint = Some(crate::Constraint {
                    lo: vec![-0.1; K],
                    hi: vec![0.45; K],
                    sum,
                });
                let mut m = EwRidge::new(c).unwrap();
                m.set_dynamic_prior(Some(mode.dynamic())).unwrap();
                for (x, y, w) in &rows(None) {
                    m.step(x, &[Some(y[0]), None], 1.0, *w);
                }
                let prior = mode.dynamic()[1].clone();
                let off = usize::from(intercept);
                let mut want = prior[..off].to_vec();
                want.extend(closest(&prior[off..], -0.1, 0.45, sum));
                close(
                    &m.coefficients().unwrap()[1],
                    &want,
                    &format!("{intercept} {standardize} {sum:?}"),
                );
            }
        }
    }
}

/// A prior too large to multiply by its weight leaves no program to solve: no
/// fit, and one failed solve a target a row.
#[test]
fn a_prior_past_the_bounded_solves_range_is_a_failed_solve() {
    for mode in Mode::all() {
        if mode.gaps || mode.constant.is_some() || mode.static_prior || mode.relative {
            continue;
        }
        let mut c = mode.cfg();
        c.constraint = Some(crate::Constraint {
            lo: vec![-1.0; K],
            hi: vec![1.0; K],
            sum: None,
        });
        let mut m = EwRidge::new(c).unwrap();
        let huge = vec![1.7e308; mode.k_total()];
        m.set_dynamic_prior(Some(vec![huge.clone(), huge])).unwrap();
        for (i, (x, y, w)) in rows(None)[..5].iter().enumerate() {
            let before = m.solve_failures;
            m.step(x, &[Some(y[0]), Some(y[1])], 1.0, *w);
            assert_eq!(m.solve_failures, before + 2, "{mode:?} row {i}");
        }
        let beta = m.coefficients().unwrap();
        assert!(
            beta.iter().flatten().all(|b| b.is_nan()),
            "{mode:?} {beta:?}"
        );
    }
}

/// Two features that are one and the same, under bounds, and a prior too
/// light to lift the system off singular: the rows give the slopes' sum,
/// 0.5, and the prior's slopes (3, 0) their difference, 3, whether the
/// intercept is fitted or the fit goes through the origin.
#[test]
fn a_singular_bounded_solve_keeps_the_priors_difference() {
    for intercept in [true, false] {
        let mode = Mode {
            intercept,
            standardize: true,
            ..Mode::base()
        };
        let mut c = mode.cfg();
        c.n_features = 2;
        c.n_targets = 1;
        c.ridge = vec![0.0];
        c.prior_weight = Some(1e-14);
        c.constraint = Some(crate::Constraint {
            lo: vec![-10.0; 2],
            hi: vec![10.0; 2],
            sum: None,
        });
        // The first solve alone, on the tenth row.
        c.min_weight = 10.0;
        c.max_rows_between_solves = u32::MAX;
        c.solve_every = f64::INFINITY;
        c.solve_share = Some(1e300);
        let off = usize::from(intercept);
        let mut prior = vec![0.0; off];
        prior.extend([3.0, 0.0]);
        let mut m = EwRidge::new(c).unwrap();
        m.set_dynamic_prior(Some(vec![prior])).unwrap();
        for i in 0..10 {
            let x = if i % 2 == 0 { 2.0 } else { -2.0 };
            m.step(&[x, x], &[Some(0.5 * x)], 1.0, 1.0);
        }
        let beta = &m.coefficients().unwrap()[0];
        let (b0, b1) = (beta[off], beta[off + 1]);
        assert!((b0 + b1 - 0.5).abs() < 1e-9, "{intercept} {beta:?}");
        assert!((b0 - b1 - 3.0).abs() < 1e-9, "{intercept} {beta:?}");
    }
}
