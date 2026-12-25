//! The exact step's ends and the batch fit's parts, each against its
//! definition: a closed-form root, the likelihood and its derivatives summed
//! row by row, and a dense solve by faer's LU (`crate::oracle`).

use super::*;
use crate::oracle;

const NC: usize = 3;
const K: usize = 2;
const KT: usize = 3;
const M: usize = NC * KT;
const F: usize = (NC - 1) * KT;
/// Features, offsets, class, and one column the fit does not read.
const WIDTH: usize = K + NC + 2;
const N: usize = 40;

fn sigma(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Two classes, the row of the first, `z = (−a, 0)` moving by `(c, 0)`: the
/// step's `ψ'(t) = gd − c (σ(−a + ct) − σ(−a))`, its root closed form.
fn step(a: f64, c: f64, gd: f64) -> (f64, f64, usize) {
    let mut s = Scratch::default();
    let n = EXACT_PASSES_TAKEN.with(std::cell::Cell::get);
    let zero = [0.0, 0.0];
    let t = exact_scale(
        &[-a, 0.0],
        &[c, 0.0],
        0,
        1.0,
        &zero,
        &zero,
        &zero,
        gd,
        0.0,
        &mut s,
    );
    let root = (a + logit(sigma(-a) + gd / c)) / c;
    (t, root, EXACT_PASSES_TAKEN.with(std::cell::Cell::get) - n)
}

/// A root under the width the search stops at, `gd/h0` with no row to move:
/// every secant lands on 0 in doubles, so the search halves from 1 until the
/// bracket is `2^-40` wide, and returns its upper end, not the 0 that would
/// leave the step where it is.
#[test]
fn the_exact_step_of_a_root_under_its_width_halves_down_to_it() {
    let mut s = Scratch::default();
    let n = EXACT_PASSES_TAKEN.with(std::cell::Cell::get);
    let zero = [0.0, 0.0];
    let t = exact_scale(
        &zero, &zero, 0, 1.0, &zero, &zero, &zero, 1e-300, 1e100, &mut s,
    );
    assert_eq!(t, 0.5f64.powi(40));
    assert_eq!(EXACT_PASSES_TAKEN.with(std::cell::Cell::get) - n, 40);
}

/// Where the search stops at its width, it returns the end at which `ψ'` is
/// still positive: the step never passes the optimum, so `ψ` has not fallen.
#[test]
fn the_exact_step_stops_short_of_the_root_not_past_it() {
    let (t, root, _) = step(8.0, 16.0, 0.01);
    assert!(t < root + 1e-14, "{t} past {root}");
    assert!(t > root - 1e-12, "{t} short of {root}");
}

/// The mirror of the flat-tailed row: `ψ'` flat on the left of its root and
/// plunging on the right, so plain regula falsi holds the right end. The
/// Illinois form halves the held value and is superlinear; bisection takes
/// 40 passes.
#[test]
fn the_exact_step_of_a_plunging_row_takes_few_passes() {
    for (a, gd) in [(8.0, 0.01), (12.0, 0.1), (18.0, 0.2)] {
        let (t, root, passes) = step(a, a + 2.0, gd);
        assert!((t - root).abs() < 1e-9, "{a}: {t} {root}");
        assert!(passes < 25, "{a}: {passes} passes");
    }
}

/// Rows with offsets and unequal weights, frozen rows' quadratic beside them,
/// and no prior.
struct Case {
    rows: Vec<f64>,
    v: Vec<f64>,
    info: Vec<f64>,
    score: Vec<f64>,
    zero: Vec<f64>,
    params: Vec<f64>,
}

impl Case {
    fn new() -> Self {
        // A fixed irregular sequence in (-1, 1).
        let u = |i: usize| (1.7 * i as f64 + 0.3).sin();
        let mut rows = Vec::new();
        for i in 0..N {
            rows.extend([u(5 * i), 2.0 * u(5 * i + 1)]);
            rows.extend([0.3 * u(5 * i + 2), -0.2 * u(5 * i + 3), 0.1]);
            rows.extend([((i * 7) % NC) as f64, f64::NAN]);
        }
        let v = (0..N).map(|i| 0.25 + (i % 5) as f64 * 0.5).collect();
        let mut info = vec![0.0; packed(F)];
        for i in 0..F {
            for j in 0..=i {
                let own = if i == j { 3.0 } else { 0.0 };
                info[at(i, j)] = own + (0..4).map(|r| u(31 * r + i) * u(31 * r + j)).sum::<f64>();
            }
        }
        Case {
            rows,
            v,
            info,
            score: (0..F).map(|e| 2.0 * u(100 + e)).collect(),
            zero: vec![0.0; NC],
            params: (0..M).map(|e| 0.6 * u(200 + e)).collect(),
        }
    }

    fn problem(&self) -> Problem<'_> {
        Problem {
            icpt: true,
            k: K,
            nc: NC,
            n_off: NC,
            rows: &self.rows,
            width: WIDTH,
            v: &self.v,
            prior: Prior {
                weight: 0.0,
                kappa: &self.zero,
                age: 0.0,
                mean: &self.zero[..K],
                off: &self.zero,
                ridge: &self.zero[..K],
            },
            s_cut: (NC as f64 - 1.0) / NC as f64,
            frozen: Some(Frozen {
                info: &self.info,
                score: &self.score,
            }),
        }
    }

    /// Row `i`'s `x̃`, probabilities and class at `params`, by definition.
    fn row(&self, i: usize, params: &[f64]) -> (Vec<f64>, Vec<f64>, usize) {
        let r = &self.rows[i * WIDTH..(i + 1) * WIDTH];
        let xt = vec![1.0, r[0], r[1]];
        let e: Vec<f64> = (0..NC)
            .map(|c| {
                let z: f64 = (0..KT).map(|j| params[c * KT + j] * xt[j]).sum();
                (z + r[K + c]).exp()
            })
            .collect();
        let sum: f64 = e.iter().sum();
        (xt, e.iter().map(|v| v / sum).collect(), r[K + NC] as usize)
    }

    fn weight(&self, i: usize, j: usize) -> f64 {
        self.info[if i >= j { at(i, j) } else { at(j, i) }]
    }

    /// `θ = (β_c − β_0)_{c ≥ 1}`.
    fn frame(beta: &[f64]) -> Vec<f64> {
        (0..F).map(|e| beta[KT + e] - beta[e % KT]).collect()
    }

    /// The frame's map `D`, so `θ = Dβ`.
    fn map(e: usize, b: usize) -> f64 {
        let own = f64::from(u8::from(b == KT + e));
        own - f64::from(u8::from(b == e % KT))
    }

    /// The information at `params`, `Σ v (diag p − pp') ⊗ x̃x̃' + D'GD`, dense.
    fn information(&self, params: &[f64]) -> Vec<f64> {
        let mut h = vec![0.0; M * M];
        for i in 0..N {
            let (xt, p, _) = self.row(i, params);
            for a in 0..M {
                for b in 0..M {
                    let (ca, cb) = (a / KT, b / KT);
                    let w = p[ca] * (f64::from(u8::from(ca == cb)) - p[cb]);
                    h[a * M + b] += self.v[i] * w * xt[a % KT] * xt[b % KT];
                }
            }
        }
        for a in 0..M {
            for b in 0..M {
                for e in 0..F {
                    for g in 0..F {
                        h[a * M + b] += Self::map(e, a) * self.weight(e, g) * Self::map(g, b);
                    }
                }
            }
        }
        h
    }
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-10 * (1.0 + want.abs())
}

#[test]
fn a_problems_rows_are_the_buffers_features_offsets_and_class() {
    let case = Case::new();
    let prob = case.problem();
    assert_eq!(prob.n(), N);
    for i in [0, 1, N - 1] {
        let r = &case.rows[i * WIDTH..(i + 1) * WIDTH];
        let (x, o, y) = prob.row(i);
        assert_eq!(x, &r[..K]);
        assert_eq!(o, &r[K..K + NC]);
        assert_eq!(y, (i * 7) % NC);
    }
}

/// `Σ_i v_i ln p_{y_i} + h'θ − ½ θ'Gθ`, `θ` the classes' coefficients over
/// the first's.
#[test]
fn the_objective_is_the_rows_log_likelihood_and_the_frozen_quadratic() {
    let case = Case::new();
    let theta = Case::frame(&case.params);
    let mut want = 0.0;
    for i in 0..N {
        let (_, p, y) = case.row(i, &case.params);
        want += case.v[i] * p[y].ln();
    }
    for e in 0..F {
        want += case.score[e] * theta[e];
        for g in 0..F {
            want -= 0.5 * theta[e] * case.weight(e, g) * theta[g];
        }
    }
    let got = case
        .problem()
        .objective(&case.params, &mut Scratch::default());
    assert!(close(got, want), "{got} {want}");
}

/// The gradient is `Σ v (1{c = y} − p_c) x̃ + D'(h − Gθ)`, and each class's
/// block `Σ v p_c (1 − p_c) x̃x̃'`.
#[test]
fn the_gradient_and_the_class_blocks_are_their_row_sums() {
    let case = Case::new();
    let theta = Case::frame(&case.params);
    let mut want = vec![0.0; M];
    let mut blocks = vec![0.0; NC * packed(KT)];
    for i in 0..N {
        let (xt, p, y) = case.row(i, &case.params);
        for c in 0..NC {
            for j in 0..KT {
                want[c * KT + j] += case.v[i] * (f64::from(u8::from(c == y)) - p[c]) * xt[j];
                for l in 0..=j {
                    blocks[c * packed(KT) + at(j, l)] +=
                        case.v[i] * p[c] * (1.0 - p[c]) * xt[j] * xt[l];
                }
            }
        }
    }
    for (b, w) in want.iter_mut().enumerate() {
        for e in 0..F {
            let pull: f64 = (0..F).map(|g| case.weight(e, g) * theta[g]).sum();
            *w += Case::map(e, b) * (case.score[e] - pull);
        }
    }
    let (mut g, mut grams) = (Vec::new(), Vec::new());
    case.problem()
        .grad_info(&case.params, &mut Scratch::default(), &mut g, &mut grams);
    for (got, want) in g.iter().zip(&want) {
        assert!(close(*got, *want), "{g:?}");
    }
    for (got, want) in grams.iter().zip(&blocks) {
        assert!(close(*got, *want), "{grams:?}");
    }
}

#[test]
fn the_curvature_along_a_direction_is_its_quadratic_form() {
    let case = Case::new();
    let d: Vec<f64> = (0..M).map(|e| (e as f64 + 0.5).cos()).collect();
    let h = case.information(&case.params);
    let want: f64 = (0..M * M).map(|e| d[e / M] * h[e] * d[e % M]).sum();
    let got = case
        .problem()
        .quad(&case.params, &d, &mut Scratch::default());
    assert!(close(got, want), "{got} {want}");
}

/// Each class's preconditioner is the factor of its own block of the
/// information over `s = (C − 1)/C` for the rows, plus `D'GD`'s block.
#[test]
fn each_class_preconditioner_factors_its_block_and_the_frozen_one() {
    let case = Case::new();
    let prob = case.problem();
    let mut s = Scratch::default();
    let (mut g, mut grams, mut l) = (Vec::new(), Vec::new(), Vec::new());
    prob.grad_info(&case.params, &mut s, &mut g, &mut grams);
    assert!(prob.factors(&case.params, &grams, &mut s, &mut l));
    assert_eq!(l.len(), NC);
    for c in 0..NC {
        for i in 0..KT {
            for j in 0..=i {
                let got: f64 = (0..=j).map(|k| l[c][at(i, k)] * l[c][at(j, k)]).sum();
                let mut want = grams[c * packed(KT) + at(i, j)] / prob.s_cut;
                for e in 0..F {
                    for f in 0..F {
                        want +=
                            Case::map(e, c * KT + i) * case.weight(e, f) * Case::map(f, c * KT + j);
                    }
                }
                assert!(close(got, want), "class {c} ({i},{j}): {got} {want}");
            }
        }
    }
}

/// Conjugate gradients reach the Newton direction: `H d = g` on the
/// sum-to-zero plane, `g` centred onto it, against faer's LU of `H` made
/// whole off the plane.
#[test]
fn the_direction_solves_the_information_on_the_sum_to_zero_plane() {
    let case = Case::new();
    let prob = case.problem();
    let mut s = Scratch::default();
    let (mut g, mut grams, mut l) = (Vec::new(), Vec::new(), Vec::new());
    prob.grad_info(&case.params, &mut s, &mut g, &mut grams);
    assert!(prob.factors(&case.params, &grams, &mut s, &mut l));
    // Off the plane too: the direction reads `g`'s part on it.
    let g: Vec<f64> = (0..M).map(|e| g[e] + 0.7 * (e % KT) as f64).collect();
    let mut d = Vec::new();
    assert!(prob.direction(&case.params, &g, &l, &mut s, &mut d));

    let mut h = case.information(&case.params);
    for a in 0..M {
        for b in 0..M {
            h[a * M + b] += f64::from(u8::from(a % KT == b % KT));
        }
    }
    let mut rhs = g.clone();
    center(&mut rhs, KT, NC);
    let want = oracle::solve(&h, &rhs);
    let size = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(size > 1e-3, "{size}");
    for (got, want) in d.iter().zip(&want) {
        assert!((got - want).abs() < 1e-8 * size, "{d:?}");
    }
}

/// A gradient with no curvature along it (rows of weight 0, a frozen score
/// with no information) leaves no step, rather than one of infinite length.
#[test]
fn a_direction_with_no_curvature_is_no_step() {
    let mut case = Case::new();
    case.v.fill(0.0);
    case.info.fill(0.0);
    let prob = case.problem();
    let mut s = Scratch::default();
    let mut unit = vec![0.0; packed(KT)];
    for i in 0..KT {
        unit[at(i, i)] = 1.0;
    }
    let l = vec![unit; NC];
    let (mut g, mut grams) = (Vec::new(), Vec::new());
    prob.grad_info(&case.params, &mut s, &mut g, &mut grams);
    assert!(g.iter().any(|v| *v != 0.0));
    let mut d = Vec::new();
    assert!(prob.direction(&case.params, &g, &l, &mut s, &mut d));
    assert_eq!(d, vec![0.0; M]);
}

/// A two-class fit's rows as `(features, offsets, class)`, its weights and the
/// prior's curvature, with no top-up and no frozen rows.
struct Two {
    k: usize,
    n_off: usize,
    rows: Vec<f64>,
    v: Vec<f64>,
    weight: f64,
    ridge: Vec<f64>,
    zero: Vec<f64>,
    icpt: bool,
}

impl Two {
    fn new(icpt: bool, k: usize, rows: &[(&[f64], usize)], v: f64) -> Self {
        let mut flat = Vec::new();
        for (x, y) in rows {
            flat.extend_from_slice(x);
            flat.push(*y as f64);
        }
        Two {
            k,
            n_off: 0,
            rows: flat,
            v: vec![v; rows.len()],
            weight: 0.0,
            ridge: vec![0.0; k],
            zero: vec![0.0; 2 + k],
            icpt,
        }
    }

    fn problem(&self) -> Problem<'_> {
        Problem {
            icpt: self.icpt,
            k: self.k,
            nc: 2,
            n_off: self.n_off,
            rows: &self.rows,
            width: self.k + self.n_off + 1,
            v: &self.v,
            prior: Prior {
                weight: self.weight,
                kappa: &self.zero[..2],
                age: 0.0,
                mean: &self.zero[..self.k],
                off: &self.zero[..self.n_off],
                ridge: &self.ridge,
            },
            s_cut: 0.5,
            frozen: None,
        }
    }
}

/// One row of each class and an intercept alone: the fit is at `β_1 = β_0`.
fn balanced(v: f64) -> Two {
    Two::new(true, 0, &[(&[], 0), (&[], 1)], v)
}

/// The decrement is read against the whole fit's weight, the prior's pseudo-rows
/// with the rows': a start `1e-11` from the optimum of a fit nearly all prior is
/// within its stop, and takes no step.
#[test]
fn the_stop_counts_the_priors_weight_with_the_rows() {
    let mut two = balanced(1e-12);
    two.weight = 1.0;
    // The prior's own log density, `Σ κ ln q` at half a row a class.
    two.zero = vec![0.5, 0.5];
    let start = [-5e-12, 5e-12];
    let fitted = two.problem().fit(&start);
    assert!(fitted.converged);
    assert_eq!(fitted.passes, 1);
    assert_eq!(fitted.params, start);
}

/// From `z = 4` the Newton step of a balanced intercept lands at `−23`, where
/// the likelihood is lower: it is halved, and the fit reaches the optimum in a
/// few passes. Rows of weight `1e-12` take the same steps as rows of weight 1,
/// every stop being a share of the fit's weight.
#[test]
fn an_overshooting_step_is_halved_at_any_unit_of_the_weights() {
    let at_one = balanced(1.0).problem().fit(&[-2.0, 2.0]);
    let small = balanced(1e-12).problem().fit(&[-2.0, 2.0]);
    for fitted in [&at_one, &small] {
        assert!(fitted.converged);
        assert!(fitted.passes <= 8, "{} passes", fitted.passes);
        assert!(
            fitted.params.iter().all(|b| b.abs() < 1e-9),
            "{:?}",
            fitted.params
        );
    }
    assert_eq!(small.passes, at_one.passes);
}

/// Offsets of `1e10` the coefficients must cancel: the nearest doubles to the
/// optimum leave a decrement above the stop, and the Newton step rounds back
/// onto them. That is converged, at the first pass.
#[test]
fn a_step_too_small_to_move_a_coefficient_is_converged() {
    const OFF: f64 = 1e10;
    let mut two = Two::new(true, 0, &[(&[], 1), (&[], 1), (&[], 1), (&[], 0)], 1.0);
    two.n_off = 2;
    two.rows = [1.0, 1.0, 1.0, 0.0]
        .iter()
        .flat_map(|&y| [0.0, OFF, y])
        .collect();
    two.zero = vec![0.0; 2];
    let half = (3f64.ln() - OFF) / 2.0;
    let fitted = two.problem().fit(&[-half, half]);
    assert!(fitted.converged);
    assert_eq!(fitted.passes, 1);
    assert_eq!(fitted.params, [-half, half]);
}

/// A row whose class its offset all but rules out puts `−1e17` into the
/// objective, where doubles are 16 apart: no trial step raises it. The fit
/// stops there at once, not converged, its coefficients as they were: a step
/// that does not raise the objective is not taken.
#[test]
fn a_fit_whose_objective_no_step_raises_stops_unconverged() {
    let mut two = Two::new(true, 0, &[(&[], 0), (&[], 0), (&[], 1)], 1.0);
    two.n_off = 2;
    two.rows = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e17, 0.0, 1.0];
    two.zero = vec![0.0; 2];
    let start = [-0.5, 0.5];
    let fitted = two.problem().fit(&start);
    assert!(!fitted.converged);
    assert_eq!(fitted.passes, 1);
    assert_eq!(fitted.params, start);
}

/// A ridge aged to nothing still stands whole in the Newton matrix: far above
/// the rows' curvature it lets each step gain a thousandth of what is left, so
/// the fit takes its `FIT_PASSES` and says it has not converged.
#[test]
fn a_fit_takes_no_more_than_its_passes() {
    let rows: &[(&[f64], usize)] = &[
        (&[1.0], 1),
        (&[1.0], 1),
        (&[1.0], 0),
        (&[-1.0], 0),
        (&[-1.0], 0),
        (&[-1.0], 1),
    ];
    let mut two = Two::new(true, 1, rows, 1.0);
    two.ridge = vec![1e4];
    two.zero = vec![0.0; 2];
    let fitted = two.problem().fit(&[0.0; 4]);
    assert!(!fitted.converged);
    assert_eq!(fitted.passes, FIT_PASSES);
}
