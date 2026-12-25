//! `ordinal`'s arithmetic against its definitions: each helper of a row's
//! step and of the batch fit, computed a second way here from the formulas
//! in the module docs (quadrature, dense matrix products, central
//! differences), never from the code under test.

use super::fit::{self, density_deriv_diff};
use super::*;
use crate::oracle;

const LINKS: [OrdinalLink; 3] = [
    OrdinalLink::Logit,
    OrdinalLink::Probit,
    OrdinalLink::Cloglog,
];

/// The latent density `f`, its derivative `f'` and its second derivative
/// `f''` in plain arithmetic.
fn density(link: OrdinalLink, u: f64) -> (f64, f64, f64) {
    match link {
        OrdinalLink::Logit => {
            // f = e^{-u} / (1 + e^{-u})², written by the cosh for symmetry.
            let f = 0.25 / (0.5 * u).cosh().powi(2);
            (f, -f * (0.5 * u).tanh(), f * (1.0 - 6.0 * f))
        }
        OrdinalLink::Probit => {
            let f = (-0.5 * u * u).exp() / std::f64::consts::TAU.sqrt();
            (f, -u * f, (u * u - 1.0) * f)
        }
        OrdinalLink::Cloglog => {
            let e = u.exp();
            let f = (u - e).exp();
            // `1 - e^u` by `expm1`, to its digits near 0.
            (f, -u.exp_m1() * f, (1.0 - 3.0 * e + e * e) * f)
        }
    }
}

/// Composite Simpson's rule of `g` on `[a, b]`.
fn simpson(a: f64, b: f64, g: impl Fn(f64) -> f64) -> (f64, f64) {
    let n = 1 << 16;
    let h = (b - a) / n as f64;
    let (mut s, mut mass) = (g(a) + g(b), g(a).abs() + g(b).abs());
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        let v = g(a + h * i as f64);
        s += w * v;
        mass += w * v.abs();
    }
    (s * h / 3.0, mass * h.abs() / 3.0)
}

/// `f'(u_b) − f'(u_a) = ∫ f''`, to its digits for a narrow gap as for a
/// wide one, in the middle and in the tails. A difference of the two
/// derivatives loses every digit of a gap of 1e-12.
#[test]
fn a_density_derivatives_difference_is_the_integral_of_the_second_derivative() {
    for link in LINKS {
        for mid in [
            -30.0, -20.0, -11.0, -6.0, -2.3, -0.4, 0.0, 0.9, 2.7, 3.6, 4.5, 6.0, 9.0,
        ] {
            for d in [1e-12, 1e-8, 1e-4, 0.02, 0.09, 0.0999, 0.1001, 0.7, 3.0] {
                let (u_a, u_b) = (mid - 0.5 * d, mid + 0.5 * d);
                let (want, mass) = simpson(u_a, u_b, |u| density(link, u).2);
                if mass.is_nan() || mass <= 1e-280 {
                    continue;
                }
                let got =
                    density_deriv_diff(link, u_a, u_b, density(link, u_a).1, density(link, u_b).1);
                // A gap below 0.1 is read by quadrature where `f''` is smooth
                // over it; past that the difference of `f'` itself carries the
                // rounding of its two terms.
                let slack = density(link, u_a).1.abs().max(density(link, u_b).1.abs());
                let smooth = d < 0.1
                    && match link {
                        OrdinalLink::Logit => true,
                        OrdinalLink::Probit => d * mid.abs().max(1.0) < 1.0,
                        OrdinalLink::Cloglog => mid < 3.0,
                    };
                let tol = 1e-11 * mass + if smooth { 0.0 } else { 1e-14 * slack };
                assert!(
                    (got - want).abs() <= tol,
                    "{link:?} mid {mid} d {d}: {got:e} {want:e}"
                );
            }
        }
    }
}

/// A gap of no width, a negative one, and a gap with an end at infinity (an
/// outer threshold) have no difference to read: 0, whatever the two ends'
/// derivatives are.
#[test]
fn a_gap_with_no_finite_width_has_no_difference() {
    for link in LINKS {
        for (a, b) in [
            (0.4, 0.4),
            (0.9, 0.3),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1.0),
            (f64::NAN, 1.0),
        ] {
            assert_eq!(
                density_deriv_diff(link, a, b, 0.25, -0.5),
                0.0,
                "{link:?} {a} {b}"
            );
        }
    }
}

/// `ln f(u)` in the form that keeps its digits in both tails.
fn ln_density(link: OrdinalLink, u: f64) -> f64 {
    match link {
        OrdinalLink::Logit => -u.abs() - 2.0 * (-u.abs()).exp().ln_1p(),
        OrdinalLink::Probit => -0.5 * u * u - 0.5 * std::f64::consts::TAU.ln(),
        OrdinalLink::Cloglog => u - u.exp(),
    }
}

/// How far past `u`, towards `dir`, the density falls to `e^-45` of its
/// value at `u`: what is past it adds nothing to an integral from `u`.
fn reach(link: OrdinalLink, u: f64, dir: f64) -> f64 {
    let at = ln_density(link, u);
    let mut l = 1e-3;
    while ln_density(link, u + dir * l) > at - 45.0 {
        l *= 1.25;
    }
    u + dir * l
}

/// One class `(lo, hi]` of the latent variable, from the definitions: its
/// probability, the two ratios `A = f(lo)/p`, `B = f(hi)/p` (0 at an
/// infinite end), `B − A = ∫f'/p`, and the parts of its curvature `O =
/// α j_a j_a' + β j_b j_b' + AB (j_b − j_a)(j_b − j_a)'`, where `−∂² ln p`
/// in the lower end is `A² + f'(lo)/p = α + AB` and in the upper end `B² −
/// f'(hi)/p = β + AB`.
#[derive(Debug, Clone, Copy)]
struct Class {
    p: f64,
    a: f64,
    b: f64,
    bma: f64,
    alpha: f64,
    beta: f64,
    ab: f64,
    /// The size of the terms `alpha` and `beta` are a difference of, over
    /// which their rounding is read.
    mass: f64,
}

fn class(link: OrdinalLink, lo: f64, hi: f64) -> Class {
    let from = if lo.is_finite() {
        lo
    } else {
        reach(link, hi, -1.0)
    };
    let to = if hi.is_finite() {
        hi
    } else {
        reach(link, lo, 1.0)
    };
    let p = simpson(from, to, |u| density(link, u).0).0;
    let end = |u: f64| {
        if u.is_finite() {
            let (f, fp, _) = density(link, u);
            (f / p, fp / p)
        } else {
            (0.0, 0.0)
        }
    };
    let (a, fa) = end(lo);
    let (b, fb) = end(hi);
    let int_fp = simpson(from, to, |u| density(link, u).1).0;
    // An infinite end's density is 0, so `∫f'` runs from or to 0.
    let bma = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => int_fp / p,
        (false, _) => b,
        (_, false) => -a,
    };
    let ab = a * b;
    Class {
        p,
        a,
        b,
        bma,
        alpha: if lo.is_finite() { a * a + fa - ab } else { 0.0 },
        beta: if hi.is_finite() { b * b - fb - ab } else { 0.0 },
        ab,
        mass: a * a + b * b + fa.abs() + fb.abs(),
    }
}

/// The class intervals that cross every arm of the helpers: the middle, both
/// tails of each link, gaps from 1e-4 to 50.
fn intervals(link: OrdinalLink) -> Vec<(f64, f64)> {
    let mids: &[f64] = match link {
        OrdinalLink::Logit => &[
            -30.0, -12.0, -8.5, -3.0, -0.5, 0.0, 0.3, 3.0, 8.5, 12.0, 30.0,
        ],
        OrdinalLink::Probit => &[
            -25.0, -11.0, -9.0, -7.5, -3.0, -0.5, 0.0, 0.3, 3.0, 7.5, 9.0, 11.0, 25.0,
        ],
        OrdinalLink::Cloglog => &[
            -30.0, -12.0, -3.0, -0.5, 0.0, 0.3, 1.0, 2.0, 3.0, 3.5, 4.5, 5.5,
        ],
    };
    let mut out = Vec::new();
    for &mid in mids {
        for d in [
            1e-4, 0.01, 0.05, 0.099, 0.101, 0.4, 0.9, 1.1, 2.5, 5.0, 20.0,
        ] {
            let (lo, hi) = (mid - 0.5 * d, mid + 0.5 * d);
            // Past this the oracle's own probability is 0 in the doubles.
            let low = match link {
                OrdinalLink::Logit => ln_density(link, lo).max(ln_density(link, hi)) > -600.0,
                OrdinalLink::Probit => ln_density(link, lo).max(ln_density(link, hi)) > -600.0,
                OrdinalLink::Cloglog => hi < 6.0 && lo > -500.0,
            };
            if low {
                out.push((lo, hi));
            }
        }
    }
    out
}

fn near(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        (got - want).abs() <= scale,
        "{what}: {got:e}, by its definition {want:e}"
    );
}

/// Every class of three against its definition: `B − A` (the score on `η`),
/// and the parts `α`, `β`, `AB` of the class's own curvature, at the
/// thresholds the class lies between.
#[test]
fn each_classs_score_and_curvature_are_their_definitions() {
    for link in LINKS {
        for (lo, hi) in intervals(link) {
            let theta = [lo, hi];
            let mut cats = Cats::default();
            cats.eval(link, &theta, 0.0);
            let ends = [(f64::NEG_INFINITY, lo), (lo, hi), (hi, f64::INFINITY)];
            for (c, &(l, h)) in ends.iter().enumerate() {
                let want = class(link, l, h);
                if want.p.is_nan() || want.p <= 1e-250 || !cats.scored(c) {
                    continue;
                }
                let what = format!("{link:?} ({l}, {h}] class {c}");
                // The roundings of the thresholds and of the quadrature.
                let rel = 3e-10;
                near(
                    fit::b_minus_a(link, &theta, 0.0, &cats, c),
                    want.bma,
                    rel * (want.bma.abs() + 1e-3 * (want.a + want.b)) + 1e-14,
                    &format!("{what} B - A"),
                );
                let (alpha, beta, ab) = fit::observed(link, &theta, 0.0, &cats, c);
                let slack = rel * (want.alpha.abs() + want.beta.abs()) + 1e-11 * want.mass;
                near(alpha, want.alpha, slack, &format!("{what} alpha"));
                near(beta, want.beta, slack, &format!("{what} beta"));
                if c == 1 {
                    near(ab, want.ab, rel * want.ab, &format!("{what} AB"));
                }
            }
        }
    }
}

/// A model of `C = theta.len() + 1` classes and `x.len()` features at one
/// row, its pieces from the definitions: the coordinates `γ = (θ_0, d_1, …,
/// β)`, in which `φ = (θ, β) = Tγ`.
struct Row {
    q: usize,
    m: usize,
    classes: Vec<Class>,
    x: Vec<f64>,
}

impl Row {
    fn new(link: OrdinalLink, theta: &[f64], eta: f64, x: &[f64]) -> Self {
        let q = theta.len();
        let classes = (0..=q)
            .map(|c| {
                let lo = if c == 0 {
                    f64::NEG_INFINITY
                } else {
                    theta[c - 1] - eta
                };
                let hi = if c == q {
                    f64::INFINITY
                } else {
                    theta[c] - eta
                };
                class(link, lo, hi)
            })
            .collect();
        Self {
            q,
            m: q + x.len(),
            classes,
            x: x.to_vec(),
        }
    }

    /// `Tᵀ v` for a gradient `v` in `(θ, β)`: a gap moves every threshold at
    /// or after it.
    fn to_gap(&self, v: &[f64]) -> Vec<f64> {
        let mut out = v.to_vec();
        for j in 0..self.q {
            out[j] = v[j..self.q].iter().sum();
        }
        out
    }

    /// The gradient of the lower (`hi == false`) or upper cut `θ − x'β` of
    /// class `c`, in `γ`.
    fn cut(&self, c: usize, hi: bool) -> Vec<f64> {
        let mut j = vec![0.0; self.m];
        let at = if hi { c } else { c.wrapping_sub(1) };
        if at < self.q {
            j[at] = 1.0;
            for (i, &xi) in self.x.iter().enumerate() {
                j[self.q + i] = -xi;
            }
        }
        self.to_gap(&j)
    }

    /// `∂ ln p_c / ∂γ`.
    fn score(&self, c: usize) -> Vec<f64> {
        let k = self.classes[c];
        let (lo, hi) = (self.cut(c, false), self.cut(c, true));
        (0..self.m).map(|i| k.b * hi[i] - k.a * lo[i]).collect()
    }

    /// `−∇² ln p_c` in `γ`, dense.
    fn curvature(&self, c: usize) -> Vec<f64> {
        let k = self.classes[c];
        let (lo, hi) = (self.cut(c, false), self.cut(c, true));
        let mut h = vec![0.0; self.m * self.m];
        for i in 0..self.m {
            for j in 0..self.m {
                let gap = |v: &[f64], w: &[f64]| (w[i] - v[i]) * (w[j] - v[j]);
                h[i * self.m + j] =
                    k.alpha * lo[i] * lo[j] + k.beta * hi[i] * hi[j] + k.ab * gap(&lo, &hi);
            }
        }
        h
    }

    /// `Σ_c p_c s_c s_c'`, dense.
    fn expected(&self) -> Vec<f64> {
        let mut h = vec![0.0; self.m * self.m];
        for c in 0..=self.q {
            let s = self.score(c);
            for i in 0..self.m {
                for j in 0..self.m {
                    h[i * self.m + j] += self.classes[c].p * s[i] * s[j];
                }
            }
        }
        h
    }
}

/// A packed lower triangle against a dense symmetric matrix.
fn packed_is(got: &[f64], want: &[f64], m: usize, scale: f64, what: &str) {
    let size = want.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    for i in 0..m {
        for j in 0..=i {
            near(
                got[fit::at(i, j)],
                want[i * m + j],
                scale * size,
                &format!("{what} ({i}, {j})"),
            );
        }
    }
}

fn bilinear_form(h: &[f64], m: usize, a: &[f64], b: &[f64]) -> f64 {
    (0..m)
        .map(|i| (0..m).map(|j| a[i] * h[i * m + j] * b[j]).sum::<f64>())
        .sum()
}

/// Thresholds, index and features of rows that reach the middle and both
/// tails.
fn settings(link: OrdinalLink) -> Vec<(Vec<f64>, f64, Vec<f64>)> {
    let low = if link == OrdinalLink::Cloglog {
        -2.0
    } else {
        2.5
    };
    vec![
        (vec![-1.2, -0.3, 0.8], 0.4, vec![0.7, -1.1]),
        (vec![-0.9, 0.2, 0.25], -1.3, vec![-0.4, 0.6]),
        (vec![-2.0, -0.5, 1.5], low, vec![1.5, 0.3]),
        (vec![0.1, 1.4], -0.2, vec![0.9, 2.0, -0.6]),
        (vec![0.3], 0.1, vec![1.2]),
    ]
}

/// A row's score and its two informations against the sums over its classes,
/// each added at the row's weight onto what the matrix held.
#[test]
fn a_rows_score_and_informations_are_the_sums_over_its_classes() {
    for link in LINKS {
        for (theta, eta, x) in settings(link) {
            let row = Row::new(link, &theta, eta, &x);
            let (q, m) = (row.q, row.m);
            let packed = m * (m + 1) / 2;
            let mut cats = Cats::default();
            cats.eval(link, &theta, eta);
            let w = 2.5;
            let what = format!("{link:?} {theta:?} {eta}");
            let mut gram = vec![0.25; packed];
            let mut m_ut = vec![7.0; 1];
            fit::add_info_gap_m(link, &theta, eta, &cats, &x, w, &mut gram, &mut m_ut);
            let info = row.expected();
            let want: Vec<f64> = info.iter().map(|v| 0.25 + w * v).collect();
            packed_is(&gram, &want, m, 1e-10, &format!("{what} information"));
            assert_eq!(m_ut.len(), q * (q + 1) / 2, "{what}: the cut block, packed");
            packed_is(
                &m_ut,
                &{
                    let mut top = vec![0.0; q * q];
                    for i in 0..q {
                        top[i * q..(i + 1) * q].copy_from_slice(&info[i * m..i * m + q]);
                    }
                    top
                },
                q,
                1e-10,
                &format!("{what} cut block"),
            );
            let mut plain = vec![0.25; packed];
            fit::add_info_gap(link, &theta, eta, &cats, &x, w, &mut plain);
            assert_eq!(plain, gram, "{what}");
            for c in 0..=q {
                let s = row.score(c);
                let size = s.iter().fold(1e-300_f64, |a, v| a.max(v.abs()));
                // `score_gap` adds the thresholds' part and returns `η`'s.
                let mut g = vec![0.5; m];
                let se = fit::score_gap(link, &theta, eta, &cats, c, w, &mut g);
                for j in 0..q {
                    near(
                        g[j],
                        0.5 + w * s[j],
                        1e-9 * (1.0 + w * size),
                        &format!("{what} {c} {j}"),
                    );
                }
                assert_eq!(&g[q..], &vec![0.5; m - q][..], "{what}");
                for (i, &xi) in x.iter().enumerate() {
                    near(
                        se * xi,
                        s[q + i],
                        1e-9 * (1.0 + size),
                        &format!("{what} {c} eta"),
                    );
                }
                let mut full = vec![9.0; 1];
                fit::full_score_gap(link, &theta, eta, &cats, c, &x, &mut full);
                assert_eq!(full.len(), m);
                for i in 0..m {
                    near(full[i], s[i], 1e-9 * size, &format!("{what} {c} full {i}"));
                }
                // The observed curvature, its quadratic form and the score
                // along a step.
                let h = row.curvature(c);
                let mut got = vec![0.25; packed];
                fit::add_observed_row(link, &theta, eta, &cats, c, &x, w, &mut got);
                let want: Vec<f64> = h.iter().map(|v| 0.25 + w * v).collect();
                packed_is(&got, &want, m, 1e-9, &format!("{what} {c} observed"));
                let d: Vec<f64> = (0..m)
                    .map(|i| 0.3 + 0.45 * i as f64 - 0.02 * (i * i) as f64)
                    .collect();
                let deta: f64 = x.iter().zip(&d[q..]).map(|(a, b)| a * b).sum();
                let quad = bilinear_form(&h, m, &d, &d);
                near(
                    fit::observed_along(link, &theta, eta, &cats, c, deta, &d),
                    quad,
                    1e-9 * quad.abs().max(size),
                    &format!("{what} {c} along the curvature"),
                );
                let slope: f64 = s.iter().zip(&d).map(|(a, b)| a * b).sum();
                near(
                    fit::along(link, &theta, eta, &cats, c, deta, &d),
                    slope,
                    1e-9 * (slope.abs() + size),
                    &format!("{what} {c} along the score"),
                );
            }
        }
    }
}

/// The thresholds of uniform `1/C` class shares, `θ_j = F⁻¹((j + 1)/C)`.
fn uniform_thresholds(link: OrdinalLink, q: usize) -> Vec<f64> {
    (1..=q)
        .map(|j| {
            let p = j as f64 / (q + 1) as f64;
            match link {
                OrdinalLink::Logit => (p / (1.0 - p)).ln(),
                OrdinalLink::Probit => crate::special::ndtri(p),
                OrdinalLink::Cloglog => (-(1.0 - p).ln()).ln(),
            }
        })
        .collect()
}

/// The information at uniform class shares, `I_0`, and `b'I_0 b`, against
/// the sums over the classes at the thresholds of those shares.
#[test]
fn the_uniform_information_is_the_information_at_equal_shares() {
    for link in LINKS {
        for q in 1..=4 {
            let x = [0.8, -0.35];
            let theta = uniform_thresholds(link, q);
            let row = Row::new(link, &theta, 0.0, &x);
            let m = row.m;
            let info = row.expected();
            let mut gram = vec![0.25; m * (m + 1) / 2];
            fit::add_uniform_info(link, q, &x, 1.7, &mut gram);
            let want: Vec<f64> = info.iter().map(|v| 0.25 + 1.7 * v).collect();
            packed_is(&gram, &want, m, 1e-10, &format!("{link:?} {q}"));
            let b: Vec<f64> = (0..m)
                .map(|i| 0.9 - 0.4 * i as f64 + 0.05 * (i * i) as f64)
                .collect();
            let deta: f64 = x.iter().zip(&b[q..]).map(|(a, b)| a * b).sum();
            let form = bilinear_form(&info, m, &b, &b);
            near(
                fit::uniform_quad(link, q, deta, &b),
                form,
                1e-10 * form,
                &format!("{link:?} {q} form"),
            );
        }
    }
}

/// `ln p_c` of class `c` at thresholds `theta` and index `eta`, from the
/// definitions.
fn ln_p(link: OrdinalLink, theta: &[f64], eta: f64, c: usize) -> f64 {
    let lo = if c == 0 {
        f64::NEG_INFINITY
    } else {
        theta[c - 1] - eta
    };
    let hi = if c == theta.len() {
        f64::INFINITY
    } else {
        theta[c] - eta
    };
    class(link, lo, hi).p.ln()
}

/// The thresholds of the gap coordinates' first `q`.
fn cum(gamma: &[f64], q: usize) -> Vec<f64> {
    gamma[..q]
        .iter()
        .scan(0.0, |t, &d| {
            *t += d;
            Some(*t)
        })
        .collect()
}

/// A prior with a class topped up, one not, and the rest of its rows damping
/// (the module docs, *The prior*), or all of them in the top-up.
fn priors() -> Vec<(Vec<f64>, f64, f64)> {
    // (κ, rows, age)
    vec![
        (vec![0.4, 0.0, 0.25, 0.1], 2.0, 0.7),
        (vec![0.0, 0.0, 0.0, 0.0], 1.0, 1.0),
        (vec![0.5, 0.0, 0.0, 0.5], 1.0, 0.3),
    ]
}

/// The prior's objective, gradient and matrices against their definitions:
/// `Σ κ_c ln p_c(x̄) − a Σ r_i β_i²/2`, its derivatives in `γ`, the solve's
/// `P = Σ κ_c O_c + (rows − Σ κ) I_0 + diag r`, the objective's own
/// curvature `Σ κ_c O_c + a diag r`, `b'Pb` and `B'PB`.
#[test]
fn the_priors_objective_gradient_and_matrices_are_their_definitions() {
    let theta = [-1.1, 0.1, 1.3];
    let beta = [0.6, -0.8];
    let mean = [0.5, -0.25];
    let offset = 0.35;
    let ridge = [1.5, 0.4];
    for link in LINKS {
        for (kappa, rows, age) in priors() {
            let prior = fit::Prior {
                kappa: &kappa,
                rows,
                mean: &mean,
                offset,
                ridge: &ridge,
                age,
            };
            let what = format!("{link:?} {kappa:?}");
            let top: f64 = kappa.iter().sum();
            assert_eq!(prior.top_up(), top);
            let eta = offset + mean[0] * beta[0] + mean[1] * beta[1];
            assert_eq!(prior.eta(&beta), eta);
            let row = Row::new(link, &theta, eta, &mean);
            let (q, m) = (row.q, row.m);
            let packed = m * (m + 1) / 2;
            let mut cats = Cats::default();
            // The objective.
            let held: f64 = (0..=q)
                .filter(|&c| kappa[c] > 0.0)
                .map(|c| kappa[c] * ln_p(link, &theta, eta, c))
                .sum();
            let pen = 0.5 * age * (ridge[0] * beta[0] * beta[0] + ridge[1] * beta[1] * beta[1]);
            near(
                prior.log(link, &theta, &beta, &mut cats),
                held - pen,
                1e-10,
                &format!("{what} log"),
            );
            assert!(prior.scored(link, &theta, &beta, &mut cats), "{what}");
            // The gradient, at `scale` onto what `g` held.
            let mut score = vec![0.0; m];
            for (c, &pseudo) in kappa.iter().enumerate() {
                for (s, v) in score.iter_mut().zip(row.score(c)) {
                    *s += pseudo * v;
                }
            }
            for i in 0..beta.len() {
                score[q + i] -= age * ridge[i] * beta[i];
            }
            for scale in [1.0, 2.5, 0.0] {
                let mut g = vec![0.125; m];
                prior.grad_into(link, &theta, &beta, &mut cats, scale, &mut g);
                for i in 0..m {
                    near(
                        g[i],
                        0.125 + scale * score[i],
                        1e-9,
                        &format!("{what} gradient {i} at {scale}"),
                    );
                }
            }
            // The two matrices, added onto what each held.
            let uniform = Row::new(link, &uniform_thresholds(link, q), 0.0, &mean).expected();
            let mut own = vec![0.0; m * m];
            for (c, &pseudo) in kappa.iter().enumerate() {
                for (o, v) in own.iter_mut().zip(row.curvature(c)) {
                    *o += pseudo * v;
                }
            }
            let mut p = own.clone();
            for (p, u) in p.iter_mut().zip(&uniform) {
                *p += (rows - top).max(0.0) * u;
            }
            for i in 0..ridge.len() {
                p[(q + i) * m + q + i] += ridge[i];
                own[(q + i) * m + q + i] += age * ridge[i];
            }
            let mut h = vec![0.0; packed];
            prior.info_into(link, &theta, &beta, &mut cats, &mut h);
            packed_is(&h, &p, m, 1e-9, &format!("{what} P"));
            let mut h = vec![0.0; packed];
            prior.objective_info_into(link, &theta, &beta, &mut cats, &mut h);
            packed_is(&h, &own, m, 1e-9, &format!("{what} the objective's"));
            // The quadratic forms of `P`.
            let cols: Vec<f64> = (0..q * m)
                .map(|i| ((i * 7 + 3) % 11) as f64 / 5.0 - 0.9)
                .collect();
            for a in 0..q {
                let col = &cols[a * m..(a + 1) * m];
                let form = bilinear_form(&p, m, col, col);
                near(
                    prior.quad(link, &theta, &beta, &mut cats, col),
                    form,
                    1e-9 * form,
                    &format!("{what} b'Pb {a}"),
                );
            }
            let mut scratch = fit::BilinearScratch::default();
            let mut out = vec![3.0; 2];
            // A second call over a scratch the first left.
            for _ in 0..2 {
                prior.bilinear(
                    link,
                    &theta,
                    &beta,
                    &mut cats,
                    &cols,
                    m,
                    &mut scratch,
                    &mut out,
                );
                let want: Vec<f64> = (0..q * q)
                    .map(|i| {
                        let (a, b) = (i / q, i % q);
                        bilinear_form(&p, m, &cols[a * m..(a + 1) * m], &cols[b * m..(b + 1) * m])
                    })
                    .collect();
                packed_is(&out, &want, q, 1e-9, &format!("{what} B'PB"));
                assert_eq!(out.len(), q * (q + 1) / 2, "{what}: B'PB, packed");
            }
        }
    }
}

/// A class the top-up holds with no probability at the mean row makes the
/// prior's log `−∞`; one it does not hold takes no part. Without a top-up
/// nothing is read at the mean row.
#[test]
fn a_held_class_with_no_probability_is_not_scored() {
    let link = OrdinalLink::Cloglog;
    let theta = [-1.0, 800.0, 900.0];
    let beta = [0.0];
    let mean = [0.0];
    let ridge = [1.0];
    let mut cats = Cats::default();
    let with = |kappa: &'static [f64]| fit::Prior {
        kappa,
        rows: 1.0,
        mean: &mean,
        offset: 0.0,
        ridge: &ridge,
        age: 1.0,
    };
    assert!(!with(&[0.0, 0.2, 0.0, 0.3]).scored(link, &theta, &beta, &mut cats));
    assert_eq!(
        with(&[0.0, 0.2, 0.0, 0.3]).log(link, &theta, &beta, &mut cats),
        f64::NEG_INFINITY
    );
    assert!(with(&[0.3, 0.2, 0.0, 0.0]).scored(link, &theta, &beta, &mut cats));
    assert!(with(&[0.0, 0.0, 0.0, 0.0]).scored(link, &theta, &beta, &mut cats));
    assert_eq!(
        with(&[0.0, 0.0, 0.0, 0.0]).log(link, &theta, &beta, &mut cats),
        0.0
    );
}

/// A step in `γ` moves the first threshold and the slopes by itself, and each
/// gap `g` to `g + δ` opening, `g e^(δ/g)` closing.
#[test]
fn a_step_opens_a_gap_by_itself_and_closes_it_by_a_factor() {
    let params = [-0.4, (0.5_f64).ln(), (2.0_f64).ln(), 1.0, -2.0];
    let d = [0.3, 0.25, -0.6, 0.5, 0.75];
    for t in [1.0, 0.25] {
        let mut out = vec![0.0; 1];
        fit::apply_step(&params, &d, 3, t, &mut out);
        let want_gaps = [0.5 + t * 0.25, 2.0 * (t * -0.6 / 2.0).exp()];
        near(out[0], -0.4 + t * 0.3, 1e-15, "first threshold");
        near(out[1], want_gaps[0].ln(), 1e-15, "opening gap");
        near(out[2], want_gaps[1].ln(), 1e-15, "closing gap");
        near(out[3], 1.0 + t * 0.5, 1e-15, "slope");
        near(out[4], -2.0 + t * 0.75, 1e-15, "slope");
    }
}

/// `L⁻¹v` and `L⁻ᵀv` for a packed lower factor, against the matrix they
/// invert, and the symmetric forms of a packed matrix.
#[test]
fn the_triangular_solves_and_packed_forms_are_their_definitions() {
    let m = 5;
    let l: Vec<f64> = (0..m * (m + 1) / 2)
        .map(|i| 0.3 + ((i * 5 + 2) % 7) as f64 / 6.0)
        .collect();
    let full = |i: usize, j: usize| if j <= i { l[fit::at(i, j)] } else { 0.0 };
    let v: Vec<f64> = (0..m).map(|i| 1.0 - 0.45 * i as f64).collect();
    let mut x = v.clone();
    fit::forward(&l, &mut x);
    for (i, &vi) in v.iter().enumerate() {
        let got: f64 = (0..m).map(|j| full(i, j) * x[j]).sum();
        near(got, vi, 1e-12, "forward");
    }
    let mut y = v.clone();
    fit::backward(&l, &mut y);
    for (i, &vi) in v.iter().enumerate() {
        let got: f64 = (0..m).map(|j| full(j, i) * y[j]).sum();
        near(got, vi, 1e-12, "backward");
    }
    let mut z = v.clone();
    fit::solve(&l, &mut z);
    for (i, &vi) in v.iter().enumerate() {
        let got: f64 = (0..m)
            .map(|k| full(i, k) * (0..m).map(|j| full(j, k) * z[j]).sum::<f64>())
            .sum();
        near(got, vi, 1e-11, "solve");
    }
    // `l` read as a symmetric matrix.
    let sym = |i: usize, j: usize| if j <= i { full(i, j) } else { full(j, i) };
    for i in 0..m {
        let got: f64 = (0..m).map(|j| sym(i, j) * v[j]).sum();
        near(fit::sym_row(&l, i, &v), got, 1e-13, "S v");
    }
    let form: f64 = (0..m)
        .map(|i| (0..m).map(|j| v[i] * sym(i, j) * v[j]).sum::<f64>())
        .sum();
    near(fit::quad(&l, &v), form, 1e-12, "v'Sv");
    // The frozen rows' value and gradient, `h'γ − ½ γ'Gγ` and `h − Gγ`.
    let score: Vec<f64> = (0..m).map(|i| 0.2 * i as f64 - 0.3).collect();
    let frozen = fit::Frozen {
        gram: &l,
        score: &score,
    };
    let lin: f64 = score.iter().zip(&v).map(|(a, b)| a * b).sum();
    near(frozen.value(&v), lin - 0.5 * form, 1e-12, "value");
    let mut g = vec![0.5; m];
    frozen.grad_into(&v, &mut g);
    for i in 0..m {
        let sv: f64 = (0..m).map(|j| sym(i, j) * v[j]).sum();
        near(g[i], 0.5 + score[i] - sv, 1e-12, "gradient");
    }
    // The gap coordinates of stored parameters.
    let params = [-0.4, 0.5_f64.ln(), 2.0_f64.ln(), 1.0];
    let gamma = fit::gamma_of(&params, 3);
    for (got, want) in gamma.iter().zip([-0.4, 0.5, 2.0, 1.0]) {
        near(*got, want, 1e-15, "gamma");
    }
}

/// A buffer of rows with offsets, one of them at weight 0, beside a prior
/// and, where `frozen`, the sums a slide keeps.
struct Buffer {
    link: OrdinalLink,
    rows: Vec<f64>,
    v: Vec<f64>,
    kappa: Vec<f64>,
    mean: Vec<f64>,
    offset: f64,
    ridge: Vec<f64>,
    gram: Vec<f64>,
    score: Vec<f64>,
}

const Q: usize = 2;
const K: usize = 2;
const M: usize = Q + K;
const WIDTH: usize = K + 4;

impl Buffer {
    fn new(link: OrdinalLink) -> Self {
        // [x0, x1, o, y, w, D]
        let rows = vec![
            0.6, -1.0, 0.2, 0.0, 1.0, 1.0, //
            -0.3, 0.8, -0.1, 1.0, 1.0, 1.0, //
            1.4, 0.5, 0.0, 2.0, 2.0, 1.0, //
            -1.2, -0.4, 0.3, 1.0, 1.0, 1.0, //
            0.2, 1.1, 0.1, 2.0, 1.0, 1.0, //
            5.0, 5.0, 0.0, 0.0, 1.0, 1.0,
        ];
        let v = vec![1.0, 0.5, 2.0, 0.75, 1.25, 0.0];
        let mut gram = vec![0.0; M * (M + 1) / 2];
        for i in 0..M {
            for j in 0..=i {
                gram[fit::at(i, j)] = if i == j { 1.5 + 0.2 * i as f64 } else { 0.1 };
            }
        }
        Self {
            link,
            rows,
            v,
            kappa: vec![0.2, 0.0, 0.3],
            mean: vec![0.15, -0.1],
            offset: 0.05,
            ridge: vec![0.8, 0.3],
            gram,
            score: vec![0.4, -0.2, 0.3, 0.1],
        }
    }

    fn problem(&self, frozen: bool) -> Problem<'_> {
        Problem {
            link: self.link,
            q: Q,
            k: K,
            offset: true,
            rows: &self.rows,
            width: WIDTH,
            v: &self.v,
            prior: fit::Prior {
                kappa: &self.kappa,
                rows: 1.5,
                mean: &self.mean,
                offset: self.offset,
                ridge: &self.ridge,
                age: 0.6,
            },
            frozen: frozen.then(|| fit::Frozen {
                gram: &self.gram,
                score: &self.score,
            }),
        }
    }

    /// The penalized log-likelihood, its gradient in `γ`, the rows' expected
    /// information and observed curvature, from the definitions.
    fn want(&self, params: &[f64], frozen: bool) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
        let gamma = [params[0], params[1].exp(), params[2], params[3]];
        let theta = cum(&gamma, Q);
        let beta = &gamma[Q..];
        let mut f = 0.0;
        let mut g = vec![0.0; M];
        let (mut info, mut obs) = (vec![0.0; M * M], vec![0.0; M * M]);
        for (r, &v) in self.rows.chunks(WIDTH).zip(&self.v) {
            if v == 0.0 {
                continue;
            }
            let x = &r[..K];
            let eta = r[K] + x[0] * beta[0] + x[1] * beta[1];
            let y = r[K + 1] as usize;
            let row = Row::new(self.link, &theta, eta, x);
            f += v * row.classes[y].p.ln();
            for (a, b) in g.iter_mut().zip(row.score(y)) {
                *a += v * b;
            }
            for (a, b) in info.iter_mut().zip(row.expected()) {
                *a += v * b;
            }
            for (a, b) in obs.iter_mut().zip(row.curvature(y)) {
                *a += v * b;
            }
        }
        if frozen {
            let sym = |i: usize, j: usize| self.gram[fit::at(i.max(j), i.min(j))];
            for i in 0..M {
                let gv: f64 = (0..M).map(|j| sym(i, j) * gamma[j]).sum();
                f += gamma[i] * (self.score[i] - 0.5 * gv);
                g[i] += self.score[i] - gv;
                for j in 0..M {
                    info[i * M + j] += sym(i, j);
                    obs[i * M + j] += sym(i, j);
                }
            }
        }
        let eta = self.offset + self.mean[0] * beta[0] + self.mean[1] * beta[1];
        let row = Row::new(self.link, &theta, eta, &self.mean);
        for c in 0..=Q {
            f += self.kappa[c] * row.classes[c].p.ln();
            for (a, b) in g.iter_mut().zip(row.score(c)) {
                *a += self.kappa[c] * b;
            }
        }
        for i in 0..K {
            f -= 0.5 * 0.6 * self.ridge[i] * beta[i] * beta[i];
            g[Q + i] -= 0.6 * self.ridge[i] * beta[i];
        }
        (f, g, info, obs)
    }
}

/// The batch fit's objective, gradient, information and curvature over a
/// buffer of rows, against the definitions: with and without a slide's
/// frozen sums, a row of weight 0 taking no part.
#[test]
fn the_buffers_objective_and_its_derivatives_are_their_definitions() {
    for link in LINKS {
        let buf = Buffer::new(link);
        for frozen in [false, true] {
            let prob = buf.problem(frozen);
            assert_eq!((prob.m(), prob.n()), (M, 6));
            let (x, eta, y) = prob.row(2, &[0.5, -1.0]);
            assert_eq!(x, [1.4, 0.5]);
            near(eta, 1.4 * 0.5 - 0.5, 1e-15, "row's index");
            assert_eq!(y, 2);
            let params = [-0.6, 0.9_f64.ln(), 0.7, -0.4];
            let (f, g, info, obs) = buf.want(&params, frozen);
            let what = format!("{link:?} frozen {frozen}");
            let (mut theta, mut cats) = (Vec::new(), Cats::default());
            near(
                prob.objective(&params, &mut theta, &mut cats),
                f,
                1e-9 * f.abs(),
                &format!("{what} objective"),
            );
            let (mut got_g, mut h) = (vec![1.0; 2], vec![1.0; 3]);
            prob.grad_info(&params, &mut theta, &mut cats, &mut got_g, &mut h);
            for i in 0..M {
                near(got_g[i], g[i], 1e-9, &format!("{what} gradient {i}"));
            }
            packed_is(&h, &info, M, 1e-9, &format!("{what} information"));
            prob.grad_observed(&params, &mut theta, &mut cats, &mut got_g, &mut h);
            for i in 0..M {
                near(got_g[i], g[i], 1e-9, &format!("{what} gradient {i}"));
            }
            packed_is(&h, &obs, M, 1e-9, &format!("{what} curvature"));
        }
    }
}

/// The slope along a step, `ℓ'(t)` at the point the step reaches, against a
/// central difference of the objective over `t`; the near-optimum test is
/// `ℓ'(0) + ℓ'(t) > 0`.
#[test]
fn the_slope_along_a_step_is_the_objectives_derivative() {
    for link in LINKS {
        let buf = Buffer::new(link);
        let prob = buf.problem(true);
        let params = [-0.6, 0.9_f64.ln(), 0.7, -0.4];
        for d in [[0.2, -0.5, 0.3, -0.1], [-0.4, 0.6, -0.2, 0.5]] {
            let (mut theta, mut cats) = (Vec::new(), Cats::default());
            let (mut g, mut vel, mut cand) = (Vec::new(), Vec::new(), Vec::new());
            for t in [0.5, 1.0] {
                let mut at = |t: f64| {
                    fit::apply_step(&params, &d, Q, t, &mut cand);
                    prob.objective(&cand, &mut theta, &mut cats)
                };
                let h = 1e-5;
                let want = (at(t + h) - at(t - h)) / (2.0 * h);
                fit::apply_step(&params, &d, Q, t, &mut cand);
                // The velocity of a step taken whole: `ℓ'` at `t = 1`, of
                // the step `tΔ`, is `t ℓ'(t)` along `Δ`.
                let td: Vec<f64> = d.iter().map(|v| t * v).collect();
                let got =
                    prob.slope_at(&params, &cand, &td, &mut theta, &mut cats, &mut g, &mut vel);
                near(
                    got,
                    t * want,
                    1e-6 * (1.0 + want.abs()),
                    &format!("{link:?} {d:?} {t}"),
                );
                for (dec, holds) in [(-got + 1e-3, true), (-got - 1e-3, false)] {
                    assert_eq!(
                        prob.near_step_holds(
                            &params, &cand, &td, dec, &mut theta, &mut cats, &mut g, &mut vel
                        ),
                        holds,
                        "{link:?} {dec}"
                    );
                }
            }
        }
    }
}

/// Where a row, or a class the top-up holds at the mean row, has no
/// probability at the point a step reaches, the slope reads `−∞`.
#[test]
fn a_step_to_no_probability_has_no_slope() {
    let mut buf = Buffer::new(OrdinalLink::Cloglog);
    let d = [0.0; 4];
    let here = [-0.6, 0.9_f64.ln(), 0.7, -0.4];
    let slope = |buf: &Buffer, cand: &[f64]| {
        let (mut theta, mut cats) = (Vec::new(), Cats::default());
        let (mut g, mut vel) = (Vec::new(), Vec::new());
        buf.problem(false)
            .slope_at(&here, cand, &d, &mut theta, &mut cats, &mut g, &mut vel)
    };
    assert_eq!(slope(&buf, &here), 0.0);
    // The thresholds far up: no row of class 2 can be scored.
    let far = [800.0, 0.9_f64.ln(), 0.7, -0.4];
    assert_eq!(slope(&buf, &far), f64::NEG_INFINITY);
    // Every row's class scores, but class 2 at the mean row, which the top-up
    // holds, does not: the rows of class 2 are at weight 0.
    buf.v = vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let past = [-1.0, 800.0_f64.ln(), 0.0, 0.0];
    assert_eq!(slope(&buf, &past), f64::NEG_INFINITY);
    buf.kappa = vec![0.2, 0.1, 0.0];
    assert_eq!(slope(&buf, &past), 0.0);
}

/// The fit stops at the optimum of the objective as defined: the gradient
/// there is 0 to the decrement's stop, from any start, and its information
/// is the rows' expected information at it.
#[test]
fn the_fit_stops_where_the_gradient_is_nothing() {
    for link in LINKS {
        let buf = Buffer::new(link);
        for frozen in [false, true] {
            let prob = buf.problem(frozen);
            let start = [-1.0, 0.0, 0.0, 0.0];
            let fitted = prob.fit(&start);
            assert!(fitted.converged, "{link:?} {frozen}");
            assert!(fitted.passes < 30, "{link:?} {frozen} {}", fitted.passes);
            let (_, g, info, _) = buf.want(&fitted.params, frozen);
            for (i, gi) in g.iter().enumerate() {
                assert!(gi.abs() < 1e-7, "{link:?} {frozen} {i}: {gi:e}");
            }
            packed_is(&fitted.gram, &info, M, 1e-9, &format!("{link:?} {frozen}"));
            // From the optimum, it takes one pass and stays.
            let again = prob.fit(&fitted.params);
            assert!(again.converged, "{link:?} {frozen}");
            assert_eq!(again.passes, 1, "{link:?} {frozen}");
            assert_eq!(again.params, fitted.params);
        }
    }
}

/// Under the logit a middle class's `B − A` is `1 − F(lo) − F(hi)` wherever
/// the class lies: 1 far down the lower tail and −1 far up the upper one,
/// where `e^(∓(lo + hi))` is past the doubles.
#[test]
fn a_logit_class_far_in_a_tail_scores_one() {
    let link = OrdinalLink::Logit;
    for (lo, hi, want) in [
        (-801.0, -800.0, 1.0),
        (800.0, 801.0, -1.0),
        (-45.0, -44.0, 1.0),
        (44.0, 45.0, -1.0),
    ] {
        let theta = [lo, hi];
        let mut cats = Cats::default();
        cats.eval(link, &theta, 0.0);
        near(
            fit::b_minus_a(link, &theta, 0.0, &cats, 1),
            want,
            1e-12,
            &format!("({lo}, {hi}]"),
        );
    }
}

/// A narrow class about the mode: its `B − A` is small against `A` and `B`,
/// and holds its own digits, not only theirs (under the cloglog from the
/// series of `sinh`, to its third term at a gap near 0.1).
#[test]
fn a_narrow_class_about_the_mode_keeps_the_digits_of_its_score() {
    for link in LINKS {
        for mid in [-0.03, 0.0, 0.01, 0.5, -1.5] {
            for d in [0.02, 0.0999] {
                let (lo, hi) = (mid - 0.5 * d, mid + 0.5 * d);
                let theta = [lo, hi];
                let mut cats = Cats::default();
                cats.eval(link, &theta, 0.0);
                let want = class(link, lo, hi).bma;
                near(
                    fit::b_minus_a(link, &theta, 0.0, &cats, 1),
                    want,
                    1e-13 * want.abs() + 1e-17,
                    &format!("{link:?} mid {mid} d {d}"),
                );
            }
        }
    }
}

/// `ln p_c` and its gradient along a step, in plain arithmetic: moderate
/// thresholds only.
fn plain_slope(
    link: OrdinalLink,
    theta: &[f64],
    eta: f64,
    c: usize,
    d_theta: &[f64],
    deta: f64,
) -> Option<f64> {
    let cdf = |u: f64| match link {
        OrdinalLink::Logit => 1.0 / (1.0 + (-u).exp()),
        OrdinalLink::Probit => crate::special::norm_cdf(u),
        OrdinalLink::Cloglog => -(-u.exp()).exp_m1(),
    };
    // One cut: its `F`, `f` and velocity `dθ − dη`.
    let cut = |j: usize| (theta[j] - eta, d_theta[j] - deta);
    let (lo_f, lo_v) = if c == 0 {
        (0.0, 0.0)
    } else {
        let (u, v) = cut(c - 1);
        (cdf(u), density(link, u).0 * v)
    };
    let (hi_f, hi_v) = if c == theta.len() {
        (1.0, 0.0)
    } else {
        let (u, v) = cut(c);
        (cdf(u), density(link, u).0 * v)
    };
    let p = hi_f - lo_f;
    (p > 1e-200).then_some((hi_v - lo_v) / p)
}

/// The exact step's case: one row and the prior's mean row.
struct Step1 {
    link: OrdinalLink,
    theta: Vec<f64>,
    x: Vec<f64>,
    beta: Vec<f64>,
    mean: Vec<f64>,
    offset: f64,
    kappa: Vec<f64>,
    d: Vec<f64>,
    y: usize,
    w: f64,
    gd: f64,
}

impl Step1 {
    fn eta(&self) -> f64 {
        self.x.iter().zip(&self.beta).map(|(a, b)| a * b).sum()
    }

    fn eta_p(&self) -> f64 {
        self.offset
            + self
                .mean
                .iter()
                .zip(&self.beta)
                .map(|(a, b)| a * b)
                .sum::<f64>()
    }

    /// The classes' slopes at `t` along the step: the row's and the
    /// top-up's, `None` where the thresholds have met or a class held has no
    /// probability.
    fn slopes(&self, t: f64) -> Option<(f64, f64)> {
        let q = self.theta.len();
        let dt = cum(&self.d, q);
        let th: Vec<f64> = self.theta.iter().zip(&dt).map(|(a, b)| a + t * b).collect();
        if th.windows(2).any(|p| p[0] >= p[1]) {
            return None;
        }
        let along = |v: &[f64]| v.iter().zip(&self.d[q..]).map(|(a, b)| a * b).sum::<f64>();
        let (deta, deta_p) = (along(&self.x), along(&self.mean));
        let row = plain_slope(self.link, &th, self.eta() + t * deta, self.y, &dt, deta)?;
        let mut top = 0.0;
        for (c, &k) in self.kappa.iter().enumerate() {
            if k > 0.0 {
                top += k * plain_slope(self.link, &th, self.eta_p() + t * deta_p, c, &dt, deta_p)?;
            }
        }
        Some((row, top))
    }

    /// `ψ'` of the module docs, and `t` by bisection: 1 where `ψ'(1) ≥ 0`.
    fn root(&self, row_info: f64, top_info: f64) -> f64 {
        let (row0, top0) = self.slopes(0.0).expect("a scored start");
        let h0 = (self.gd - self.w * row_info - top_info).max(0.0);
        let rest = self.gd - self.w * row0 - top0;
        let psi = |t: f64| match self.slopes(t) {
            Some((row, top)) => self.w * row + top - t * h0 + rest,
            None => f64::NEG_INFINITY,
        };
        if psi(1.0) >= 0.0 {
            return 1.0;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if psi(mid) >= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

fn uniform(s: &mut u64, lo: f64, hi: f64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    lo + (hi - lo) * ((*s >> 11) as f64 / (1u64 << 53) as f64)
}

/// The exact step's scale is 1 where `ψ'(1) ≥ 0` and otherwise the root of
/// `ψ'` below it, over steps that stay inside the thresholds' order and
/// steps that would close a gap, with a class topped up and without.
#[test]
fn the_exact_scale_is_the_root_of_the_rows_and_top_ups_slope() {
    let mut s = 7_u64;
    // Whole steps, roots, roots past a closed gap: each with and without
    // the top-up.
    let mut seen = [[0_usize; 2]; 3];
    for case in 0..1500 {
        let link = LINKS[case % 3];
        let held = case % 2 == 1;
        let q = 2 + case % 2;
        let mut theta = vec![uniform(&mut s, -1.5, -0.5)];
        for _ in 1..q {
            theta.push(theta.last().unwrap() + uniform(&mut s, 0.2, 1.2));
        }
        let mut kappa = vec![0.0; q + 1];
        if held {
            kappa[0] = uniform(&mut s, 0.0, 0.5);
            kappa[q] = uniform(&mut s, 0.05, 0.5);
        }
        let step = uniform(&mut s, 0.1, 3.0);
        let case_ = Step1 {
            link,
            theta,
            x: vec![uniform(&mut s, -1.5, 1.5), uniform(&mut s, -1.5, 1.5)],
            beta: vec![uniform(&mut s, -0.7, 0.7), uniform(&mut s, -0.7, 0.7)],
            mean: vec![uniform(&mut s, -0.5, 0.5), uniform(&mut s, -0.5, 0.5)],
            offset: uniform(&mut s, -0.3, 0.3),
            kappa,
            d: (0..q + 2)
                .map(|_| step * uniform(&mut s, -1.0, 1.0))
                .collect(),
            y: (uniform(&mut s, 0.0, (q + 1) as f64) as usize).min(q),
            w: uniform(&mut s, 0.3, 4.0),
            gd: uniform(&mut s, 0.01, 2.0) * step * step,
        };
        let eta = case_.eta();
        let mut cats = Cats::default();
        cats.eval(link, &case_.theta, eta);
        if !cats.scored(case_.y) {
            continue;
        }
        let ridge = [1.0, 1.0];
        let prior = fit::Prior {
            kappa: &case_.kappa,
            rows: 1.0,
            mean: &case_.mean,
            offset: case_.offset,
            ridge: &ridge,
            age: 1.0,
        };
        // The row's own `Δ'IΔ` and the top-up's `Δ'OΔ`, as the step reads
        // them, held to their definitions elsewhere in this file.
        let deta: f64 = case_.x.iter().zip(&case_.d[q..]).map(|(a, b)| a * b).sum();
        let row_info: f64 = (0..=q)
            .filter(|&c| cats.p[c] > 0.0)
            .map(|c| {
                let v = fit::along(link, &case_.theta, eta, &cats, c, deta, &case_.d);
                cats.p[c] * v * v
            })
            .sum();
        let deta_p: f64 = case_
            .mean
            .iter()
            .zip(&case_.d[q..])
            .map(|(a, b)| a * b)
            .sum();
        let mut at_mean = Cats::default();
        at_mean.eval(link, &case_.theta, case_.eta_p());
        let top_info: f64 = (0..=q)
            .filter(|&c| case_.kappa[c] > 0.0)
            .map(|c| {
                case_.kappa[c]
                    * fit::observed_along(
                        link,
                        &case_.theta,
                        case_.eta_p(),
                        &at_mean,
                        c,
                        deta_p,
                        &case_.d,
                    )
            })
            .sum();
        let mut scratch = (Vec::new(), Cats::default(), Cats::default());
        let got = fit::exact_scale(
            link,
            &cats,
            &case_.theta,
            &case_.beta,
            eta,
            &case_.x,
            &case_.d,
            case_.gd,
            row_info,
            case_.w,
            case_.y,
            &prior,
            &mut scratch,
        );
        let want = case_.root(row_info, top_info);
        assert!(
            (got - want).abs() < 1e-8,
            "case {case} {link:?}: {got} by bisection {want}"
        );
        let closes = case_.slopes(1.0).is_none();
        let kind = if want == 1.0 {
            0
        } else if closes {
            2
        } else {
            1
        };
        seen[kind][usize::from(held)] += 1;
    }
    for (kind, n) in seen.iter().enumerate() {
        assert!(n[0] > 20 && n[1] > 20, "kind {kind}: {n:?}");
    }
}

/// Past `|u| = 1e8` a probit class is a class of an exponential tail of rate
/// `z = |u|` (the density `e^{−(z+t)²/2}` over a width of `λ/z` is `e^{−zt}`
/// to under an ulp), so with `e = e^{−λ}` and `p = 1 − e`, its curvatures
/// are `e(λ − p)/p²` at the far end, `(p − λe)/p²` at the near one and
/// `z²e/p²` across.
#[test]
fn a_probit_class_past_every_asymptote_has_an_exponential_tails_curvatures() {
    for z in [2e8_f64, 3e11] {
        for lambda in [1.5, 2.5, 6.0] {
            let d = lambda / z;
            let mid = -(z + 0.5 * d);
            let e = (-lambda).exp();
            let p = -(-lambda).exp_m1();
            let far = e * (lambda - p) / (p * p);
            let near_end = (p - lambda * e) / (p * p);
            let across = z * z * e / (p * p);
            // The lower tail, then its mirror image, where the ends swap.
            let lower = fit::probit_observed_mid((-z - d, -z), (0.0, 0.0), mid, d);
            let upper = fit::probit_observed_mid((z, z + d), (0.0, 0.0), -mid, d);
            for (got, want) in [
                (lower, (far, near_end, across)),
                (upper, (near_end, far, across)),
            ] {
                let what = format!("z {z:e} λ {lambda}");
                near(got.0, want.0, 1e-7 * want.0, &what);
                near(got.1, want.1, 1e-7 * want.1, &what);
                near(got.2, want.2, 1e-7 * want.2, &what);
            }
        }
    }
}

/// A cloglog class hundreds of hazards wide holds its upper curvature
/// `B (e^hi − e^lo − 1)` to its own digits, small as it is, and a class of
/// width 1e-8 its cross curvature `AB`, about `1/d²`, to its.
#[test]
fn a_cloglog_class_keeps_its_curvatures_digits_wide_and_narrow() {
    let link = OrdinalLink::Cloglog;
    let observed = |lo: f64, hi: f64| {
        let theta = [lo, hi];
        let mut cats = Cats::default();
        cats.eval(link, &theta, 0.0);
        fit::observed(link, &theta, 0.0, &cats, 1)
    };
    for lo in [-1.0_f64, 0.0, 1.5] {
        for hazards in [45.0, 100.0, 300.0] {
            let hi = (lo.exp() + hazards).ln();
            let want = class(link, lo, hi);
            let got = observed(lo, hi);
            let what = format!("lo {lo} hazards {hazards}");
            near(got.0, want.alpha, 1e-9 * want.alpha, &what);
            near(got.1, want.beta, 1e-9 * want.beta, &what);
        }
    }
    for lo in [-3.0, 0.0, 1.0] {
        for d in [1e-8, 3e-10] {
            let hi = lo + d;
            let want = class(link, lo, hi).ab;
            near(
                observed(lo, hi).2,
                want,
                1e-10 * want,
                &format!("lo {lo} d {d}"),
            );
        }
    }
}

/// A probit end class's curvature is `1 − Var(X | X past the cut)`: for a
/// cut at `z` in the class's own tail, `t = X − z` has weight
/// `e^{−zt − t²/2}` on `t > 0`.
#[test]
fn a_probit_end_classs_curvature_holds_far_into_its_tail() {
    for z in [6.0_f64, 7.9, 8.5, 12.0, 30.0, 300.0, 5_000.0] {
        let weight = |t: f64| (-z * t - 0.5 * t * t).exp();
        let to = 45.0 / z;
        let mass = simpson(0.0, to, weight).0;
        let first = simpson(0.0, to, |t| t * weight(t)).0 / mass;
        let second = simpson(0.0, to, |t| t * t * weight(t)).0 / mass;
        let want = 1.0 - (second - first * first);
        for (c, cut) in [(0, -z), (1, z)] {
            let theta = [cut];
            let mut cats = Cats::default();
            cats.eval(OrdinalLink::Probit, &theta, 0.0);
            let got = fit::observed(OrdinalLink::Probit, &theta, 0.0, &cats, c);
            let curvature = if c == 0 { got.1 } else { got.0 };
            near(curvature, want, 1e-11 * want, &format!("z {z} class {c}"));
        }
    }
}

/// From a start so far out that the observed curvature has no factor (a
/// cloglog hazard past everything else in the matrix), the fit takes a pass on
/// the expected information and still comes to the same optimum.
#[test]
fn a_start_whose_observed_curvature_has_no_factor_still_reaches_the_optimum() {
    let buf = Buffer::new(OrdinalLink::Cloglog);
    let prob = buf.problem(false);
    let far = prob.fit(&[-20.0, 3.0, -10.0, -10.0]);
    let near_by = prob.fit(&[-1.0, 0.0, 0.0, 0.0]);
    assert!(far.converged && near_by.converged, "{}", far.passes);
    for (a, b) in far.params.iter().zip(&near_by.params) {
        near(*a, *b, 1e-7, "the optimum");
    }
}

/// The floor under a closing gap is the rounding of `θ` and of the mean row's
/// index `η̄ = ō + x̄'β`: a gap of 1e-8 goes on closing where the mean offset
/// cancels the mean features' part (`η̄ = 0` from two terms of 2e6).
#[test]
fn a_closing_gaps_floor_reads_the_mean_rows_index() {
    let big = 1e6;
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 1,
        n_classes: 3,
        offset: true,
        ..OrdinalCfg::default()
    })
    .unwrap();
    let gap = 1e-8_f64;
    m.params = vec![0.0, gap.ln(), 2.0];
    m.mean = vec![big, -2.0 * big];
    m.spread = vec![1.0];
    m.gram = vec![100.0, 0.0, 100.0, 0.0, 0.0, 100.0];
    // The prior's own gradient cancels, leaving the row's.
    m.prior_grad(1.0, true);
    // The top class, above both thresholds: its row closes the gap.
    m.step_fit(&[big + 0.25], -2.0 * big, 2, 1.0, 1.0, 1.0);
    let after = m.params[1].exp();
    assert!(after < gap && after > 0.1 * gap, "{after:e}");
}

/// Four classes, thresholds 1000, 3000 and 3000 + `gap`, one slope of 0 (the
/// row's index is its offset) and `mean_offset` for `η̄`, after one row of
/// class `c` against a `G` of `g_gap` on that gap: the gap's logarithm.
fn narrow_gap_after_a_row(gap: f64, mean_offset: f64, o: f64, c: usize, g_gap: f64) -> f64 {
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 1,
        n_classes: 4,
        offset: true,
        ..OrdinalCfg::default()
    })
    .unwrap();
    m.params = vec![1000.0, 2000.0_f64.ln(), gap.ln(), 0.0];
    m.mean = vec![0.0, mean_offset];
    m.spread = vec![1.0];
    m.gram = vec![100.0, 0.0, 100.0, 0.0, 0.0, g_gap, 0.0, 0.0, 0.0, 100.0];
    // A weight unit of 0 leaves no prior: the row against `G` alone.
    m.prior_grad(0.0, true);
    m.step_fit(&[0.0], o, c, 1.0, 0.0, 1.0);
    m.params[2]
}

/// The floor under a closing gap is 64 units of the rounding of
/// `1 + |θ_{j−1}| + |η̄|`, and only a gap the row closes is held to it: one
/// it opens, or does not move, stays where it is under the floor.
#[test]
fn a_gap_is_held_to_its_floor_only_as_it_closes() {
    let floor = |eta_bar: f64| 64.0 * f64::EPSILON * (1.0 + 3000.0 + eta_bar);
    // The top class closes the gap under it: from just above the floor it
    // would go to `gap/e`, and stops at the floor.
    let after = narrow_gap_after_a_row(1.5 * floor(500.0), 500.0, 3001.0, 3, 100.0).exp();
    near(after, floor(500.0), 1e-5 * floor(500.0), "closing");
    // The gap's own class opens it, by less than the floor is above it.
    let big = 1e12;
    let gap = 1e-3;
    assert!(floor(big) > 10.0 * gap);
    let opened = narrow_gap_after_a_row(gap, big, 3000.0, 2, 1e12).exp();
    assert!(opened > gap && opened < 2.0 * gap, "opening: {opened:e}");
    // Class 0's row does not reach the gap.
    let unmoved = narrow_gap_after_a_row(gap, big, 999.0, 0, 100.0);
    assert_eq!(unmoved.to_bits(), gap.ln().to_bits(), "unmoved");
}

/// The replay is the gap `Δ` between the recursion's fit and a try's batch
/// fit in that fit's own standard errors, `√(Δ'(G + P)Δ / φ)`: `G` the rows'
/// information, `P` the prior's curvature and `φ = Σv²/Σv`.
#[test]
fn the_replay_is_the_gap_in_the_batch_fits_standard_errors() {
    for link in LINKS {
        let buf = Buffer::new(link);
        let prob = buf.problem(false);
        let fitted = prob.fit(&[-1.0, 0.0, 0.0, 0.0]);
        let mut m = Ordinal::new(OrdinalCfg {
            n_features: K,
            n_classes: Q + 1,
            link,
            offset: true,
            ..OrdinalCfg::default()
        })
        .unwrap();
        let shift = [0.3, -0.2, 0.1, -0.15];
        m.params = fitted
            .params
            .iter()
            .zip(shift)
            .map(|(p, s)| p + s)
            .collect();
        let gamma = |p: &[f64]| [p[0], p[1].exp(), p[2], p[3]];
        let delta: Vec<f64> = gamma(&m.params)
            .iter()
            .zip(gamma(&fitted.params))
            .map(|(a, b)| a - b)
            .collect();
        // `P`: the pseudo-rows' own curvature at the mean row, and the ridge
        // at its age.
        let at_fit = gamma(&fitted.params);
        let eta = buf.offset + buf.mean[0] * at_fit[2] + buf.mean[1] * at_fit[3];
        let row = Row::new(link, &cum(&at_fit, Q), eta, &buf.mean);
        let mut h = vec![0.0; M * M];
        for (c, kappa) in buf.kappa.iter().enumerate() {
            for (a, b) in h.iter_mut().zip(row.curvature(c)) {
                *a += kappa * b;
            }
        }
        for i in 0..K {
            h[(Q + i) * M + Q + i] += 0.6 * buf.ridge[i];
        }
        for i in 0..M {
            for j in 0..M {
                h[i * M + j] += fitted.gram[fit::at(i.max(j), i.min(j))];
            }
        }
        let phi = buf.v.iter().map(|v| v * v).sum::<f64>() / buf.v.iter().sum::<f64>();
        let want = (bilinear_form(&h, M, &delta, &delta) / phi).sqrt();
        near(
            m.replay(&prob, &fitted),
            want,
            1e-9 * want,
            &format!("{link:?}"),
        );
    }
}

/// A row that is all but the whole of what is known (a leverage of 1: `G`
/// near 0 and no prior) is given no second-order correction, which divides by
/// what the other rows leave: its step is the first-order step's to the bit.
#[test]
fn a_row_that_is_all_the_information_takes_no_second_order_step() {
    let step = |first_order: bool| {
        let mut m = Ordinal::new(cfg_of(1, 3)).unwrap();
        m.params = vec![-0.5, 0.0, 0.3];
        m.mean = vec![0.0, 0.0];
        m.spread = vec![1.0];
        m.gram = vec![1e-13, 0.0, 1e-13, 0.0, 0.0, 1e-13];
        m.work.hook.first_order = first_order;
        m.prior_grad(0.0, true);
        m.step_fit(&[0.7], 0.0, 1, 1.0, 0.0, 1.0);
        assert!(m.work.read_ok, "the step's matrix has a factor");
        m.params
    };
    let (full, first) = (step(false), step(true));
    assert_ne!(first, vec![-0.5, 0.0, 0.3], "the row moves the fit");
    assert_eq!(full, first);
}

fn cfg_of(n_features: usize, n_classes: usize) -> OrdinalCfg {
    OrdinalCfg {
        n_features,
        n_classes,
        ..OrdinalCfg::default()
    }
}

/// The second-order shift from its definition (the module docs): `b_γ =
/// Σ_c Δp_c s_{γ,c}`, `Δp_c = ½ (f'(θ_c − η) v_c − f'(θ_{c−1} − η) v_{c−1})`,
/// with `v_j` the variance of `θ_j − η̂` before the row, `scale · H⁻¹ G H⁻¹`
/// on the cuts, `H = G + P`, all of them scaled by one factor where the
/// largest passes `H_CUT`.
#[test]
fn the_second_order_shift_is_its_definition() {
    let theta = [-0.9, 0.2, 1.1];
    let beta = [0.5, -0.3];
    let x = [0.8, -0.6];
    let mean = [0.1, 0.2];
    let ridge = [0.6, 0.9];
    let (weight, scale) = (1.5, 0.8);
    let (q, m) = (3, 5);
    let eta = x[0] * beta[0] + x[1] * beta[1];
    let mut clamped = [0, 0];
    for link in LINKS {
        // The rows before this one: much, then little, then little of the
        // gaps, so the top threshold is the least known.
        for (which, before) in [[200.0_f64; 5], [2.0; 5], [40.0, 4.0, 4.0, 40.0, 40.0]]
            .iter()
            .enumerate()
        {
            let row = Row::new(link, &theta, eta, &x);
            let info = row.expected();
            let prior = fit::Prior {
                kappa: &[0.2, 0.0, 0.1, 0.3],
                rows: 1.0,
                mean: &mean,
                offset: 0.0,
                ridge: &ridge,
                age: 1.0,
            };
            let mut cats = Cats::default();
            let packed = m * (m + 1) / 2;
            let mut p = vec![0.0; packed];
            prior.info_into(link, &theta, &beta, &mut cats, &mut p);
            let mut g_pre = vec![0.0; m * m];
            let mut h_pre = vec![0.0; m * m];
            let mut h_t = vec![0.0; packed];
            for i in 0..m {
                for j in 0..m {
                    let own = if i == j { 1.0 } else { 0.15 };
                    g_pre[i * m + j] = own * (before[i] * before[j]).sqrt();
                    h_pre[i * m + j] = g_pre[i * m + j] + p[fit::at(i.max(j), i.min(j))];
                    if j <= i {
                        h_t[fit::at(i, j)] = h_pre[i * m + j] + weight * info[i * m + j];
                    }
                }
            }
            // `v_j = c_j' Σ c_j`, `c_j` the gaps up to `θ_j` and the slopes'
            // part `−x`, over `H⁻¹ G H⁻¹`.
            let inv = oracle::inverse(&h_pre);
            let sandwich = oracle::congruence(&inv, &g_pre);
            let cut = |j: usize| {
                let mut c = vec![0.0; m];
                c[..=j].fill(1.0);
                c[q] = -x[0];
                c[q + 1] = -x[1];
                c
            };
            let raw: Vec<f64> = (0..q)
                .map(|j| scale * bilinear_form(&sandwich, m, &cut(j), &cut(j)))
                .collect();
            let top = raw.iter().fold(0.0_f64, |a, &v| a.max(v));
            let alpha = (crate::refit_rule::H_CUT / top).min(1.0);
            assert!(which < 2 || raw[q - 1] == top, "{link:?}: {raw:?}");
            clamped[usize::from(alpha < 1.0)] += 1;
            let v: Vec<f64> = raw.iter().map(|v| alpha * v).collect();
            // The guard on the gaps does not bind here.
            for c in 1..q {
                let d = theta[c] - theta[c - 1];
                let cap = (v[c - 1] + d * alpha * top).min(alpha * top) * d;
                let gap: Vec<f64> = (0..m).map(|i| f64::from(u8::from(i == c))).collect();
                let a = alpha * scale * bilinear_form(&sandwich, m, &gap, &gap);
                assert!(a < cap && (v[c] - v[c - 1]).abs() < cap, "{link:?} {which}");
            }
            let slope = |j: usize| density(link, theta[j] - eta).1;
            let mut shift = vec![0.0; m];
            for c in 0..=q {
                let hi = if c < q { slope(c) * v[c] } else { 0.0 };
                let lo = if c > 0 { slope(c - 1) * v[c - 1] } else { 0.0 };
                for (b, s) in shift.iter_mut().zip(row.score(c)) {
                    *b += 0.5 * (hi - lo) * s;
                }
            }
            let start: Vec<f64> = (0..m).map(|i| 0.3 - 0.1 * i as f64).collect();
            let want: Vec<f64> = start
                .iter()
                .zip(&shift)
                .map(|(g, b)| g - weight * b)
                .collect();
            let mut l = Vec::new();
            assert!(fit::factor(&h_t, m, &mut l));
            let mut so = SecondOrderWork::default();
            for i in 0..q {
                for j in 0..=i {
                    so.m_ut.push(info[i * m + j]);
                }
            }
            cats.eval(link, &theta, eta);
            let mut got = start.clone();
            apply_second_order(
                link, &theta, &beta, eta, &x, weight, scale, &cats, &l, &prior, &mut so, &mut got,
            );
            let size = shift.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            assert!(size > 1e-7, "{link:?} {which}: a shift of {size:e}");
            for i in 0..m {
                near(got[i], want[i], 1e-11, &format!("{link:?} {which} {i}"));
            }
        }
    }
    assert!(clamped[0] > 0 && clamped[1] > 0, "{clamped:?}");
}

/// The guard on the gaps is a congruence `D Σ D`, `D = diag(g_c)`: the change
/// of variance across gap `c` is `g_c (g_c a_c + b_c)` (`a_c` its variance,
/// `b_c` twice its covariances with the cuts below, each at its `g`), held to
/// `cap = d_c · min(v_{c−1} + d_c v̄, v̄)`, `v̄` the clamped largest cut
/// variance. `g_c` also holds the gap's own `g² a_c` to the cap; it is the
/// largest that does where its change is then inside, and no less than 4/5 of
/// the largest that does both where the covariances are not negative. Over
/// gaps narrow and wide, known and not.
#[test]
fn a_gap_little_known_has_its_change_of_variance_held() {
    let beta = [0.5, -0.3];
    let x = [0.8, -0.6];
    let mean = [0.1, 0.2];
    let ridge = [0.6, 0.9];
    let (q, m) = (3, 5);
    let eta = x[0] * beta[0] + x[1] * beta[1];
    // Cases reached: its own variance past the cap with the change inside at
    // the largest `g`, the change past it with positive covariances, a floor
    // under the clamp, a gap above one already held, and a variance past
    // `H_CUT`.
    let mut seen = [0_usize; 5];
    let mut s = 11_u64;
    for case in 0..900 {
        let link = LINKS[case % 3];
        let mut theta = [uniform(&mut s, -1.0, 0.0), 0.0, 0.0];
        for j in 1..q {
            let gap = uniform(&mut s, -3.0, 0.4).exp();
            theta[j] = theta[j - 1] + gap;
        }
        let scale: Vec<f64> = (0..m).map(|_| uniform(&mut s, 0.0, 3.0).exp()).collect();
        let mix: Vec<f64> = (0..m * m)
            .map(|ij| f64::from(u8::from(ij % (m + 1) == 0)) + uniform(&mut s, -0.7, 0.7))
            .collect();
        let row = Row::new(link, &theta, eta, &x);
        let info = row.expected();
        let prior = fit::Prior {
            kappa: &[0.2, 0.0, 0.1, 0.3],
            rows: 1.0,
            mean: &mean,
            offset: 0.0,
            ridge: &ridge,
            age: 1.0,
        };
        let mut cats = Cats::default();
        let packed = m * (m + 1) / 2;
        let mut p = vec![0.0; packed];
        prior.info_into(link, &theta, &beta, &mut cats, &mut p);
        let mut g_pre = vec![0.0; m * m];
        let mut h_pre = vec![0.0; m * m];
        let mut h_t = vec![0.0; packed];
        for i in 0..m {
            for j in 0..m {
                let cross: f64 = (0..m).map(|k| mix[i * m + k] * mix[j * m + k]).sum();
                g_pre[i * m + j] = cross * scale[i] * scale[j];
                h_pre[i * m + j] = g_pre[i * m + j] + p[fit::at(i.max(j), i.min(j))];
                if j <= i {
                    h_t[fit::at(i, j)] = h_pre[i * m + j] + info[i * m + j];
                }
            }
        }
        let sandwich = oracle::congruence(&oracle::inverse(&h_pre), &g_pre);
        // The cuts' coordinates: `θ_0 − η`, then the gaps.
        let coord = |j: usize| {
            let mut e = vec![0.0; m];
            e[j] = 1.0;
            if j == 0 {
                e[q] = -x[0];
                e[q + 1] = -x[1];
            }
            e
        };
        let cov = |a: usize, b: usize| bilinear_form(&sandwich, m, &coord(a), &coord(b));
        let top = (0..q)
            .map(|j| {
                (0..=j)
                    .flat_map(|a| (0..=j).map(move |b| (a, b)))
                    .map(|(a, b)| cov(a, b))
                    .sum::<f64>()
            })
            .fold(0.0_f64, f64::max);
        let alpha = (crate::refit_rule::H_CUT / top).min(1.0);
        let clamp = alpha * top;
        let mut l = Vec::new();
        if !fit::factor(&h_t, m, &mut l) {
            continue;
        }
        let mut so = SecondOrderWork::default();
        for i in 0..q {
            for j in 0..=i {
                so.m_ut.push(info[i * m + j]);
            }
        }
        cats.eval(link, &theta, eta);
        let mut g = vec![0.1; m];
        apply_second_order(
            link, &theta, &beta, eta, &x, 1.0, 1.0, &cats, &l, &prior, &mut so, &mut g,
        );
        let what = format!("case {case} {link:?}");
        // The guarded cut variances, each from the one below.
        let mut v = vec![alpha * cov(0, 0)];
        let mut slack = vec![1e-9 * clamp];
        for c in 1..q {
            let d = theta[c] - theta[c - 1];
            let v_scale = (v[c - 1] + d * clamp).min(clamp);
            let cap = v_scale * d;
            let a = alpha * cov(c, c);
            let b = 2.0 * (0..c).map(|j| so.gam[j] * alpha * cov(c, j)).sum::<f64>();
            let gc = so.gam[c];
            slack.push(1e-8 * cap + 1e-9 * clamp);
            assert!((0.0..=1.0).contains(&gc), "{what}: g {gc}");
            assert!(gc * gc * a <= cap + slack[c], "{what} {c}: own variance");
            let dv = (gc * (gc * a + b)).max(-v[c - 1]);
            assert!(
                dv.abs() <= cap + slack[c],
                "{what} {c}: {dv:e} past {cap:e}"
            );
            v.push(v[c - 1] + dv);
            // The largest `g` for the gap's own variance.
            let own = (cap / a).sqrt().min(1.0);
            let change = own * (own * a + b);
            if change.abs() <= cap * (1.0 - 1e-6) {
                near(gc, own, 1e-7 * own, &format!("{what} {c} g"));
                seen[0] += usize::from(own < 0.9);
            } else if b >= 0.0 && change > cap * (1.0 + 1e-6) {
                let both = (((b * b + 4.0 * a * cap).sqrt() - b) / (2.0 * a)).min(own);
                assert!(
                    gc >= 0.8 * both * (1.0 - 1e-6),
                    "{what} {c}: g {gc} of {both}"
                );
                seen[1] += 1;
            }
            seen[2] += usize::from(gc < 1.0 && v_scale < clamp);
            seen[3] += usize::from(so.gam[c - 1] < 1.0 && gc > 0.0);
        }
        // A large gap can carry a variance past `H_CUT`: all are then scaled
        // to it together.
        let top = v.iter().fold(0.0_f64, |a, &b| a.max(b));
        let s = (crate::refit_rule::H_CUT / top).min(1.0);
        seen[4] += usize::from(s < 0.99);
        near(so.v_cut[0], s * v[0], s * slack[0], &what);
        for c in 1..q {
            near(
                so.v_cut[c],
                s * v[c],
                3.0 * s * slack[c],
                &format!("{what} {c} v"),
            );
            near(
                so.dv_cut[c],
                s * (v[c] - v[c - 1]),
                3.0 * s * slack[c],
                &format!("{what} {c} change"),
            );
        }
    }
    assert!(seen.iter().all(|&n| n > 10), "{seen:?}");
}

/// A threshold the rows say nothing of past the prior: `G u = 0` for
/// `u = P⁻¹c`, `c` the cut's coordinates, gives `c' H⁻¹ G H⁻¹ c = 0`, so the
/// change of variance across its gap is all of the variance below it, taken
/// away: never less than nothing is left, whichever side of 0 the rounding
/// falls.
#[test]
fn a_cut_the_rows_say_nothing_of_has_no_variance() {
    let beta = [0.5, -0.3];
    let x = [0.8, -0.6];
    let mean = [0.1, 0.2];
    let ridge = [0.6, 0.9];
    let (q, m) = (3, 5);
    let eta = x[0] * beta[0] + x[1] * beta[1];
    let mut reached = [0_usize; 2];
    let mut s = 23_u64;
    for case in 0..200 {
        let link = LINKS[case % 3];
        let which = 1 + case % 2;
        let mut theta = [uniform(&mut s, -1.0, 0.0), 0.0, 0.0];
        for j in 1..q {
            theta[j] = theta[j - 1] + uniform(&mut s, 2.0, 3.0);
        }
        let row = Row::new(link, &theta, eta, &x);
        let info = row.expected();
        let prior = fit::Prior {
            kappa: &[0.2, 0.3, 0.1, 0.3],
            rows: 1.0,
            mean: &mean,
            offset: 0.0,
            ridge: &ridge,
            age: 1.0,
        };
        let mut cats = Cats::default();
        let packed = m * (m + 1) / 2;
        let mut p = vec![0.0; packed];
        prior.info_into(link, &theta, &beta, &mut cats, &mut p);
        let dense: Vec<f64> = (0..m * m)
            .map(|ij| p[fit::at((ij / m).max(ij % m), (ij / m).min(ij % m))])
            .collect();
        let mut cut = vec![0.0; m];
        cut[..=which].fill(1.0);
        cut[q] = -x[0];
        cut[q + 1] = -x[1];
        let u = oracle::solve(&dense, &cut);
        let uu: f64 = u.iter().map(|a| a * a).sum();
        let mix: Vec<f64> = (0..m * m).map(|_| uniform(&mut s, -6.0, 6.0)).collect();
        // `(I − uu'/u'u) M M' (I − uu'/u'u)`.
        let flat: Vec<f64> = (0..m * m)
            .map(|ij| f64::from(u8::from(ij / m == ij % m)) - u[ij / m] * u[ij % m] / uu)
            .collect();
        let mm: Vec<f64> = (0..m * m)
            .map(|ij| {
                (0..m)
                    .map(|k| mix[(ij / m) * m + k] * mix[(ij % m) * m + k])
                    .sum()
            })
            .collect();
        let g_pre = oracle::congruence(&flat, &mm);
        let mut h_t = vec![0.0; packed];
        for i in 0..m {
            for j in 0..=i {
                h_t[fit::at(i, j)] = g_pre[i * m + j] + dense[i * m + j] + info[i * m + j];
            }
        }
        let mut l = Vec::new();
        assert!(fit::factor(&h_t, m, &mut l));
        let mut so = SecondOrderWork::default();
        for i in 0..q {
            for j in 0..=i {
                so.m_ut.push(info[i * m + j]);
            }
        }
        cats.eval(link, &theta, eta);
        let mut g = vec![0.1; m];
        apply_second_order(
            link, &theta, &beta, eta, &x, 1.0, 1.0, &cats, &l, &prior, &mut so, &mut g,
        );
        let what = format!("case {case} {link:?} cut {which}");
        assert!(g.iter().all(|v| v.is_finite()), "{what}: {g:?}");
        // The guard left the gaps up to this one whole.
        if so.gam[..=which].iter().any(|&g| g < 1.0) {
            continue;
        }
        let below = so.v_cut[which - 1];
        assert!(below > 0.0, "{what}");
        assert!(
            (0.0..=1e-9 * below).contains(&so.v_cut[which]),
            "{what}: {:e} of {below:e}",
            so.v_cut[which]
        );
        near(so.dv_cut[which], -below, 1e-9 * below, &what);
        reached[which - 1] += 1;
    }
    assert!(reached.iter().all(|&n| n > 10), "{reached:?}");
}

/// A buffered row's leverage is `min(1, v_i Σ_c p_c s_c' H⁻¹ s_c)`; the
/// buffer's are read as their largest, their sum, how many pass half the
/// cut, and the weights' Kish count.
#[test]
fn a_rows_leverage_is_its_weight_on_the_expected_score_form() {
    for link in LINKS {
        for scale in [1.0, 40.0] {
            let buf = Buffer::new(link);
            let prob = buf.problem(false);
            let params = [-0.4, 0.3, 0.7, -0.5];
            let theta = [-0.4, -0.4 + 0.3_f64.exp()];
            let beta = &params[Q..];
            let mut h = vec![0.0; M * M];
            let mut packed = vec![0.0; M * (M + 1) / 2];
            for i in 0..M {
                for j in 0..M {
                    h[i * M + j] = scale * if i == j { 1.5 + 0.2 * i as f64 } else { 0.1 };
                    if j <= i {
                        packed[fit::at(i, j)] = h[i * M + j];
                    }
                }
            }
            let mut l = Vec::new();
            assert!(fit::factor(&packed, M, &mut l));
            let (mut h_max, mut edf, mut hi, mut s1, mut s2) = (0.0_f64, 0.0, 0_usize, 0.0, 0.0);
            for (i, &v) in buf.v.iter().enumerate() {
                s1 += v;
                s2 += v * v;
                if v <= 0.0 {
                    continue;
                }
                let (x, eta, _) = prob.row(i, beta);
                let row = Row::new(link, &theta, eta, x);
                let form: f64 = (0..=Q)
                    .map(|c| row.classes[c].p * oracle::quad_form(&h, &row.score(c)))
                    .sum();
                let own = (v * form).min(1.0);
                h_max = h_max.max(own);
                edf += own;
                hi += usize::from(own > 0.5 * crate::refit_rule::H_CUT);
            }
            let got = leverage(&prob, &params, &l).expect("rows of weight");
            let what = format!("{link:?} {scale}");
            assert!(h_max > 1e-3, "{what}: {h_max:e}");
            near(got.h_max, h_max, 1e-8 * h_max, &what);
            near(got.edf, edf, 1e-8 * edf, &what);
            assert_eq!(got.hi_count, hi, "{what}");
            near(got.n_kish, s1 * s1 / s2, 1e-13 * s1, &what);
        }
    }
}

/// 1024 rows whose weights sum to exactly 1, 1/2048 and 3/2048 in turn, so
/// the start has committed, the cut variances are under their cap and the
/// weight held is exactly 1.
fn held_one(first: f64) -> Ordinal {
    let mut m = Ordinal::new(cfg_of(2, 3)).unwrap();
    let mut s = 31_u64;
    for i in 0..1024 {
        let x = [uniform(&mut s, -2.0, 2.0), uniform(&mut s, -2.0, 2.0)];
        let score = 1.2 * x[0] - 0.8 * x[1] + uniform(&mut s, -2.0, 2.0);
        let y = f64::from(u8::from(score > -0.7)) + f64::from(u8::from(score > 0.9));
        let w = if i % 2 == 0 { 1.0 } else { 3.0 } / 2048.0;
        let w = if i == 0 { w * first } else { w };
        m.step(&x, &[Some(y)], 0.0, w);
    }
    assert!(m.start.installed);
    m
}

/// The step's second order takes the history's variance multiplier, which the
/// weight held does not switch: a row taken after a weight of exactly 1, at
/// half of it, moves the fit as after a weight one part in 2⁴¹ away.
#[test]
fn a_step_is_continuous_in_the_weight_held() {
    let take = |first: f64| {
        let mut m = held_one(first);
        let held = m.w_label;
        m.step(&[1.5, -0.5], &[Some(0.0)], 0.0, 0.5);
        (held, m.params.clone())
    };
    let (one, at_one) = take(1.0);
    assert_eq!(one, 1.0);
    let (near_one, at_near) = take(1.0 + (0.5_f64).powi(30));
    assert!(near_one != 1.0);
    for (i, (&a, &b)) in at_one.iter().zip(&at_near).enumerate() {
        near(a, b, 1e-8, &format!("parameter {i}"));
    }
}

/// The second order's variance multiplier is the rows' own size times the
/// decay share, `Σv²/Σv · d/W = Σv²/Σv` without decay, of the rows before
/// this one: the step's gradient is the first-order one and the shift taken
/// at that multiplier.
#[test]
fn the_steps_shift_is_taken_at_the_weights_squares_over_their_sum() {
    let mut m = held_one(1.0);
    let sum = m.w_label;
    let squares = 512.0 * (1.0 + 9.0) / (2048.0_f64 * 2048.0);
    assert_eq!(sum, 1.0);
    let (x, weight) = ([1.5, -0.5], 1.0 / 512.0);
    let before = m.params.clone();
    let mut first = m.clone();
    first.work.hook.first_order = true;
    first.step(&x, &[Some(0.0)], 0.0, weight);
    m.step(&x, &[Some(0.0)], 0.0, weight);

    let beta = &before[2..];
    let eta = x[0] * beta[0] + x[1] * beta[1];
    let unit = first.unit();
    let w = &mut first.work;
    let prior = fit::Prior {
        kappa: &w.kappa,
        rows: Ordinal::prior_rows(&first.cfg, unit),
        mean: &first.mean[..2],
        offset: first.mean[2],
        ridge: &w.ridge,
        age: first.ridge_age,
    };
    let mut want = w.g.clone();
    apply_second_order(
        first.cfg.link,
        &w.theta,
        beta,
        eta,
        &x,
        weight,
        squares / sum,
        &w.cats,
        &w.l,
        &prior,
        &mut w.so,
        &mut want,
    );
    let shift = want
        .iter()
        .zip(&w.g)
        .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
    assert!(shift > 1e-7, "a shift of {shift:e}");
    for (i, (&got, &want)) in m.work.g.iter().zip(&want).enumerate() {
        near(got, want, 1e-6 * shift, &format!("gradient {i}"));
    }
}

/// The prior's form `b'Pb` reads no class it does not hold: a cut at 700
/// under the complementary log-log gives the class above it, which has no
/// pseudo-row, a curvature of `e^700`, and a direction that moves that cut
/// by 1000 takes its form past every double. The form is that of the two
/// classes held, whose likelihood the upper cut does not reach:
/// `−∂²/∂t² Σ κ_c ln p_c` along the lower cut.
#[test]
fn the_priors_form_leaves_out_a_class_with_no_pseudo_row() {
    let link = OrdinalLink::Cloglog;
    let kappa = [1.0, 1.0, 0.0];
    let prior = fit::Prior {
        kappa: &kappa,
        rows: 2.0,
        mean: &[],
        offset: 0.0,
        ridge: &[],
        age: 1.0,
    };
    let mut cats = fit::Cats::default();
    let got = prior.quad(link, &[0.0, 700.0], &[], &mut cats, &[1.0, 1e3]);
    // ln F(t) + ln(1 − F(t)), the upper class's far end at F = 1.
    let held = |t: f64| (-(-t.exp()).exp_m1()).ln() - t.exp();
    let h = 1e-4;
    let want = -(held(h) - 2.0 * held(0.0) + held(-h)) / (h * h);
    near(got, want, 1e-6, "the form");
}
