//! The proximal row-step solvers of `prox.rs` against their definitions, a
//! function at a time: the roots of each `identity` and `sqrt` link against
//! bisection in 2,400-bit `dashu` floats on the equation the solver states,
//! which shares no arithmetic with its Newton and bisection passes, and the
//! guards of each entry on both sides of its edge.

use super::*;
use dashu_float::FBig;
use dashu_float::round::mode::HalfEven;

type F = FBig<HalfEven, 2>;
/// Far past the doubles' rounding, so the sign of each equation here is the
/// real one.
const BITS: usize = 320;

fn big(x: f64) -> F {
    F::try_from(x)
        .expect("a finite number")
        .with_precision(BITS)
        .value()
}

fn small(x: &F) -> f64 {
    x.to_f64().value()
}

/// The smallest double `u` in `(lo, hi]` with `g(u) >= 0`, where `g(lo) < 0 <=
/// g(hi)`: bisection on the doubles themselves, `lo` and `hi` positive.
fn crossing(g: impl Fn(f64) -> bool, lo: f64, hi: f64) -> f64 {
    let (mut lo, mut hi) = (lo.to_bits(), hi.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if g(f64::from_bits(mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    f64::from_bits(hi)
}

/// The variance function of an identity-link family.
#[derive(Clone, Copy, Debug)]
enum V {
    Gamma,
    NegBin(f64),
    InvGauss,
    Binomial,
}

impl V {
    fn family(self) -> Family {
        let (family, power) = match self {
            V::Gamma => (GlmFamily::Gamma, 0.0),
            V::NegBin(a) => (GlmFamily::NegativeBinomial, a),
            V::InvGauss => (GlmFamily::Tweedie, 3.0),
            V::Binomial => (GlmFamily::Binomial, 0.0),
        };
        Family {
            family,
            link: GlmLink::Identity,
            power,
        }
    }

    /// `P(u) = (u − η) V(u) + c (u − y)`, the numerator of `Φ'`.
    fn p(self, u: f64, eta: f64, c: f64, y: f64) -> F {
        let (u, eta, c, y) = (big(u), big(eta), big(c), big(y));
        let v = match self {
            V::Gamma => &u * &u,
            V::NegBin(a) => &u * &(big(1.0) + big(a) * &u),
            V::InvGauss => &u * &u * &u,
            V::Binomial => &u * &(big(1.0) - &u),
        };
        (&u - &eta) * v + &c * (&u - &y)
    }

    /// `P'(u) >= 0`.
    fn rising(self, u: f64, eta: f64, c: f64) -> bool {
        let (u, eta, c) = (big(u), big(eta), big(c));
        let d = match self {
            V::Gamma => big(3.0) * &u * &u - big(2.0) * &eta * &u + c,
            V::NegBin(a) => {
                let a = big(a);
                big(3.0) * &a * &u * &u + big(2.0) * &(big(1.0) - &a * &eta) * &u - eta + c
            }
            V::InvGauss => big(4.0) * &u * &u * &u - big(3.0) * &eta * &u * &u + c,
            V::Binomial => big(-3.0) * &u * &u + big(2.0) * &(big(1.0) + &eta) * &u + (c - eta),
        };
        d >= big(0.0)
    }

    /// Where `P''` changes sign, so `P'` is monotone on each side.
    fn inflection(self, eta: f64) -> f64 {
        match self {
            V::Gamma => eta / 3.0,
            V::NegBin(a) => (a * eta - 1.0) / (3.0 * a),
            V::InvGauss => eta / 2.0,
            V::Binomial => (1.0 + eta) / 3.0,
        }
    }

    /// The unit deviance `d(y, μ)` of the family, from its definition.
    fn deviance(self, y: f64, mu: f64) -> F {
        let (y, mu) = (big(y), big(mu));
        match self {
            V::Gamma => big(2.0) * ((&y - &mu) / &mu - (&y / &mu).ln()),
            V::NegBin(a) => {
                let a = big(a);
                let xlogy = if y == big(0.0) {
                    big(0.0)
                } else {
                    &y * (&y / &mu).ln()
                };
                let ratio = (big(1.0) + &a * &y) / (big(1.0) + &a * &mu);
                big(2.0) * (xlogy - (&y + big(1.0) / a) * ratio.ln())
            }
            V::InvGauss => (&y - &mu) * (&y - &mu) / (&mu * &mu * y),
            V::Binomial => unreachable!("strictly convex: one minimum"),
        }
    }

    /// `Φ(u) = ½ (u − η)² + ½ c d(y, u)`.
    fn objective(self, u: f64, eta: f64, c: f64, y: f64) -> F {
        let du = big(u) - big(eta);
        big(0.5) * &du * &du + big(0.5) * big(c) * self.deviance(y, u)
    }

    /// Every local minimum of `Φ` on `(0, top]`: each rising sign change of
    /// `P` in the intervals its critical points leave.
    fn minima(self, eta: f64, c: f64, y: f64, top: f64) -> Vec<f64> {
        let floor = f64::from_bits(1);
        let x0 = self.inflection(eta).clamp(floor, top);
        let mut cuts = vec![floor, top];
        for (a, b) in [(floor, x0), (x0, top)] {
            let (ra, rb) = (self.rising(a, eta, c), self.rising(b, eta, c));
            if a < b && ra != rb {
                cuts.push(crossing(|u| self.rising(u, eta, c) == rb, a, b));
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.windows(2)
            .filter(|w| {
                w[0] < w[1]
                    && self.p(w[0], eta, c, y) < big(0.0)
                    && self.p(w[1], eta, c, y) >= big(0.0)
            })
            .map(|w| crossing(|u| self.p(u, eta, c, y) >= big(0.0), w[0], w[1]))
            .collect()
    }

    /// The global minimum of `Φ`: the minima, and the one of least `Φ`.
    fn argmin(self, eta: f64, c: f64, y: f64) -> Option<(f64, Vec<f64>)> {
        let top = if matches!(self, V::Binomial) {
            1.0 - f64::EPSILON / 2.0
        } else {
            eta.max(y)
        };
        let m = self.minima(eta, c, y, top);
        let best = if m.len() > 1 {
            let mut b = (m[0], self.objective(m[0], eta, c, y));
            for &u in &m[1..] {
                let o = self.objective(u, eta, c, y);
                if o < b.1 {
                    b = (u, o);
                }
            }
            b.0
        } else {
            *m.first()?
        };
        Some((best, m))
    }

    /// The rounding a double's `P(u)` carries, over its slope: how far from
    /// `u` a solver at double precision can stop and still be right.
    fn slack(self, u: f64, eta: f64, c: f64, y: f64) -> f64 {
        let v = match self {
            V::Gamma => u * u,
            V::NegBin(a) => u * (1.0 + a * u),
            V::InvGauss => u * u * u,
            V::Binomial => u * (1.0 - u),
        };
        let terms = u.abs() * v + eta.abs() * v + c * (u + y);
        let h = u * 1e-6;
        let slope = small(&((self.p(u + h, eta, c, y) - self.p(u - h, eta, c, y)) / big(2.0 * h)));
        8.0 * f64::EPSILON * (terms / slope.abs().max(f64::MIN_POSITIVE)) + 4.0 * f64::EPSILON * u
    }
}

/// The variance functions whose identity link is solved by a bracket.
const IDENTITY: [V; 6] = [
    V::Gamma,
    V::NegBin(0.5),
    V::NegBin(1.0),
    V::NegBin(10.0),
    V::InvGauss,
    V::Binomial,
];

fn mean_of(fam: &Family, eta: f64) -> Option<f64> {
    fam.mean(eta).map(|(_, mu)| mu)
}

/// **Every identity-link root is the global minimum of the row's penalized
/// deviance**, over `η` from −1e3 to 1e3 (and, for the binomial, across
/// `(0, 1)` and past both ends), `c` from 1e-12 to 1e6 and `y` from 1e-9 to
/// 1e3: the root agrees with the bisection's to the rounding of its equation,
/// with the lowest of the two minima where there are two, and its mean is
/// itself. The passes each family takes over the grid stay within a budget
/// (measured 2026-12-24): a bracket or a seed made worse still ends at the
/// root, so only the count shows it.
#[test]
fn identity_roots_are_the_global_minimum_across_scales() {
    let cs = [1e-12, 1e-6, 1e-3, 0.1, 1.0, 3.0, 30.0, 1e3, 1e6];
    let mut totals = Vec::new();
    for v in IDENTITY {
        let fam = v.family();
        let binomial = matches!(v, V::Binomial);
        let etas: &[f64] = if binomial {
            &[-5.0, -0.2, 0.0, 1e-6, 0.2, 0.5, 0.8, 1.0, 1.3, 6.0]
        } else {
            &[-1e3, -2.0, 0.0, 1e-6, 0.3, 1.0, 5.0, 12.0, 60.0, 1e3]
        };
        let ys: &[f64] = if binomial {
            &[1e-9, 0.1, 0.3, 0.5, 0.7, 0.99]
        } else {
            &[1e-9, 0.1, 0.5, 2.0, 30.0, 1e3]
        };
        let (mut total, mut cases, mut two) = (0u64, 0u32, 0u32);
        for &eta in etas {
            for &c in &cs {
                for &y in ys {
                    let what = format!("{v:?} η {eta} c {c} y {y}");
                    let r = exact_step_root(&fam, eta, c, y, mean_of(&fam, eta));
                    let (want, minima) = v.argmin(eta, c, y).unwrap_or_else(|| {
                        panic!("{what}: no minimum, but y is interior");
                    });
                    let r = r.unwrap_or_else(|| panic!("{what}: no root, {want:e} is one"));
                    assert_eq!(r.mu, r.u, "{what}");
                    assert!(r.passes < PROX_PASSES, "{what}: ran to the cap");
                    let tol = v.slack(want, eta, c, y);
                    let tie = minima.len() > 1
                        && minima.iter().any(|&m| {
                            (r.u - m).abs() <= v.slack(m, eta, c, y)
                                && small(
                                    &(v.objective(m, eta, c, y) - v.objective(want, eta, c, y)),
                                )
                                .abs()
                                    <= 1e-12 * small(&v.objective(want, eta, c, y)).abs()
                        });
                    assert!(
                        (r.u - want).abs() <= tol || tie,
                        "{what}: u {:e}, the minimum is {want:e} (within {tol:e}), of {minima:?}",
                        r.u
                    );
                    total += u64::from(r.passes);
                    cases += 1;
                    two += u32::from(minima.len() > 1);
                }
            }
        }
        totals.push((format!("{v:?}"), total, cases, two));
    }
    let got: Vec<u64> = totals.iter().map(|t| t.1).collect();
    for (t, budget) in totals.iter().zip(PASSES_ON_THE_GRID) {
        assert!(
            t.1 <= budget,
            "{}: {} passes over {} cases ({} with two minima), past {budget}: {got:?}",
            t.0,
            t.1,
            t.2,
            t.3
        );
    }
}

/// The passes over the grid above, per family in [`IDENTITY`]'s order.
const PASSES_ON_THE_GRID: [u64; 6] = [3337, 3098, 3081, 3142, 3186, 2967];

fn fam_of(family: GlmFamily, link: GlmLink, power: f64) -> Family {
    Family {
        family,
        link,
        power,
    }
}

fn close(got: f64, want: f64, rel: f64) -> bool {
    got == want || (got - want).abs() <= rel * want.abs()
}

/// The root of `(y, eta, c)` under `fam`, its mean read as the model reads it.
fn solve(fam: &Family, eta: f64, c: f64, y: f64) -> Option<Root> {
    exact_step_root(fam, eta, c, y, mean_of(fam, eta))
}

/// **A step weight that is not a positive finite number, and a target or a
/// predictor that is not finite, have no root** under any link the step serves,
/// whatever the others are.
#[test]
fn a_row_that_is_not_finite_or_weighs_nothing_has_no_root() {
    let fams = [
        fam_of(GlmFamily::Gamma, GlmLink::Inverse, 0.0),
        fam_of(GlmFamily::Tweedie, GlmLink::Power, 1.5),
        fam_of(GlmFamily::Poisson, GlmLink::Identity, 0.0),
        fam_of(GlmFamily::Poisson, GlmLink::Sqrt, 0.0),
        fam_of(GlmFamily::Binomial, GlmLink::Identity, 0.0),
        fam_of(GlmFamily::Gamma, GlmLink::Identity, 0.0),
        fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0),
        fam_of(GlmFamily::Tweedie, GlmLink::Identity, 3.0),
    ];
    let bad_c = [0.0, -0.0, -1.0, f64::INFINITY, f64::NAN];
    let bad = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    for fam in fams {
        let (eta, c, y) = (0.6, 0.5, 0.4);
        assert!(solve(&fam, eta, c, y).is_some(), "{fam:?}: the row itself");
        for c in bad_c {
            assert!(solve(&fam, eta, c, y).is_none(), "{fam:?} c {c}");
        }
        for y in bad {
            assert!(solve(&fam, eta, c, y).is_none(), "{fam:?} y {y}");
        }
        for eta in bad {
            assert!(solve(&fam, eta, c, y).is_none(), "{fam:?} η {eta}");
        }
    }
    // The canonical solver keeps the same guards where it is entered itself,
    // at the Gamma's `m = 1` and at another.
    for m in [1.0, 2.0, 0.5] {
        assert!(prox_root(0.6, 0.5, 0.4, m).is_some(), "{m}: the row itself");
        for c in bad_c {
            assert!(prox_root(0.6, c, 0.4, m).is_none(), "{m} c {c}");
        }
        for bad in bad {
            assert!(prox_root(bad, 0.5, 0.4, m).is_none(), "{m} η {bad}");
            assert!(prox_root(0.6, 0.5, bad, m).is_none(), "{m} y {bad}");
        }
    }
}

/// **The power's Tweedie identity link is the inverse Gaussian's alone**, at
/// `p = 3`; the family's other powers have no identity step.
#[test]
fn only_the_inverse_gaussian_power_has_a_tweedie_identity_step() {
    for p in [1.5, 2.5, 3.0000000000000004, 2.9999999999999996] {
        let fam = fam_of(GlmFamily::Tweedie, GlmLink::Identity, p);
        assert!(solve(&fam, 0.6, 0.5, 0.4).is_none(), "{p}");
    }
    let fam = fam_of(GlmFamily::Tweedie, GlmLink::Identity, 3.0);
    assert!(solve(&fam, 0.6, 0.5, 0.4).is_some());
}

/// **The pooled step lands the predictor on the link of the pooled mean**:
/// `1/μ` under the inverse link, `μ^(1−p)` under the power link, `μ` under the
/// identity and `√μ` under the square root, with that mean, no passes, and no
/// root where the mean is not a positive finite number, the binomial's below 1.
#[test]
fn the_pooled_step_is_the_link_of_the_pooled_mean() {
    type Want = fn(f64) -> f64;
    let cases: [(Family, Want); 5] = [
        (fam_of(GlmFamily::Gamma, GlmLink::Inverse, 0.0), |mu| {
            1.0 / mu
        }),
        (fam_of(GlmFamily::Tweedie, GlmLink::Power, 1.5), |mu| {
            1.0 / mu.sqrt()
        }),
        (fam_of(GlmFamily::Tweedie, GlmLink::Power, 3.0), |mu| {
            1.0 / (mu * mu)
        }),
        (fam_of(GlmFamily::Poisson, GlmLink::Identity, 0.0), |mu| mu),
        (fam_of(GlmFamily::Poisson, GlmLink::Sqrt, 0.0), f64::sqrt),
    ];
    for (fam, want) in cases {
        for mu in [1e-6, 0.25, 0.5, 1.0, 1.5, 4.0, 900.0] {
            let r = pooled_step_root(&fam, mu).unwrap_or_else(|| panic!("{fam:?} {mu}"));
            assert!(
                close(r.u, want(mu), 4.0 * f64::EPSILON),
                "{fam:?} {mu}: {} against {}",
                r.u,
                want(mu)
            );
            assert_eq!((r.mu, r.passes), (mu, 0), "{fam:?} {mu}");
        }
        for mu in [0.0, -0.0, -1.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert!(pooled_step_root(&fam, mu).is_none(), "{fam:?} {mu}");
        }
    }
    // The binomial's identity domain stops below 1; the other identity
    // families' does not.
    let binom = fam_of(GlmFamily::Binomial, GlmLink::Identity, 0.0);
    assert_eq!(pooled_step_root(&binom, 0.25).unwrap().u, 0.25);
    assert!(pooled_step_root(&binom, 1.0).is_none());
    assert!(pooled_step_root(&binom, 1.5).is_none());
    for family in [GlmFamily::Gamma, GlmFamily::NegativeBinomial] {
        let fam = fam_of(family, GlmLink::Identity, 1.0);
        assert_eq!(pooled_step_root(&fam, 1.0).unwrap().u, 1.0, "{family:?}");
        assert_eq!(pooled_step_root(&fam, 7.0).unwrap().u, 7.0, "{family:?}");
    }
    // A link with no exact step has no pooled root.
    let log = fam_of(GlmFamily::Poisson, GlmLink::Log, 0.0);
    assert!(pooled_step_root(&log, 2.0).is_none());
}

/// **The pooled root has a positive finite predictor and mean, or none**: none
/// where `μ^(1−p)` underflows to 0 or overflows, and none for a mean that is
/// not positive, even where its power is.
#[test]
fn a_pooled_root_past_the_doubles_or_of_no_mean_is_none() {
    assert!(pooled_root(1e200, 2.0).is_none(), "1e-400 is 0");
    assert!(pooled_root(1e-200, 2.0).is_none(), "1e400 is past them");
    assert!(pooled_root(-2.0, 2.0).is_none(), "a negative mean");
    assert!(pooled_root(-2.0, 1.0).is_none());
    assert!(pooled_root(f64::INFINITY, -1.0).is_none());
    assert_eq!(pooled_root(4.0, 1.0).unwrap().u, 0.25);
    assert_eq!(pooled_root(4.0, 0.5).unwrap().u, 0.5);
}

/// The positive root of `a u² + b u + d = 0` with `d < 0 < a`, to the doubles.
fn quadratic_root(a: f64, b: f64, d: f64) -> f64 {
    let g = |u: f64| (big(a) * big(u) + big(b)) * big(u) + big(d) >= big(0.0);
    crossing(g, f64::from_bits(1), f64::MAX)
}

/// **The Poisson's identity and square-root roots solve their quadratics**:
/// `u² + (c − η) u − c y = 0` under the identity and `(1 + 2c) u² − η u −
/// 2 c y = 0` under the square root (where `μ = u²`), over `η` of both signs
/// and `c` and `y` across twelve orders, and `0 < y`.
#[test]
fn poisson_roots_solve_their_quadratics() {
    let identity = fam_of(GlmFamily::Poisson, GlmLink::Identity, 0.0);
    let sqrt = fam_of(GlmFamily::Poisson, GlmLink::Sqrt, 0.0);
    for eta in [-1e8, -1e3, -2.0, -1e-6, 0.0, 1e-6, 0.3, 1.0, 5.0, 1e3, 1e8] {
        for c in [1e-12, 1e-6, 0.1, 0.5, 1.0, 3.0, 1e3, 1e6] {
            for y in [1e-9, 1e-3, 0.5, 1.0, 4.0, 1e3, 1e9] {
                let what = format!("η {eta} c {c} y {y}");
                let r = solve(&identity, eta, c, y).unwrap_or_else(|| panic!("{what}"));
                let want = quadratic_root(1.0, c - eta, -c * y);
                assert!(
                    close(r.u, want, 8.0 * f64::EPSILON),
                    "identity {what}: {} against {want}",
                    r.u
                );
                assert_eq!((r.mu, r.passes), (r.u, 0), "identity {what}");
                let r = solve(&sqrt, eta, c, y).unwrap_or_else(|| panic!("{what}"));
                let want = quadratic_root(1.0 + 2.0 * c, -eta, -2.0 * c * y);
                assert!(
                    close(r.u, want, 8.0 * f64::EPSILON),
                    "sqrt {what}: {} against {want}",
                    r.u
                );
                assert_eq!((r.mu, r.passes), (r.u * r.u, 0), "sqrt {what}");
            }
        }
    }
}

/// **A Poisson row of target 0** is `η − c` under the identity where that is
/// positive, and otherwise, with `η` in the domain, the damped Fisher step
/// `η / (1 + c/η)` that stays inside `(0, η)`; under the square root it is
/// `η / (1 + 2c)` where `η > 0`. Where `η` gives no mean and no step stays
/// positive, there is none.
#[test]
fn a_poisson_zero_count_stays_in_the_domain() {
    let identity = fam_of(GlmFamily::Poisson, GlmLink::Identity, 0.0);
    let sqrt = fam_of(GlmFamily::Poisson, GlmLink::Sqrt, 0.0);
    for (eta, c) in [(3.0, 1.0), (3.0, 1e-9), (1e3, 999.0)] {
        assert_eq!(solve(&identity, eta, c, 0.0).unwrap().u, eta - c);
    }
    for (eta, c) in [(3.0, 3.0), (3.0, 5.0), (1e-3, 40.0)] {
        let r = solve(&identity, eta, c, 0.0).unwrap();
        assert!(
            close(r.u, eta * eta / (eta + c), 4.0 * f64::EPSILON),
            "η {eta} c {c}: {}",
            r.u
        );
        assert!(r.u > 0.0 && r.u < eta, "η {eta} c {c}: {}", r.u);
    }
    for (eta, c) in [(0.0, 1.0), (-1.0, 0.5), (-1.0, 40.0)] {
        assert!(solve(&identity, eta, c, 0.0).is_none(), "η {eta} c {c}");
        assert!(solve(&sqrt, eta, c, 0.0).is_none(), "η {eta} c {c}");
    }
    for (eta, c) in [(3.0, 1.0), (0.01, 40.0), (7.0, 1e-6)] {
        let r = solve(&sqrt, eta, c, 0.0).unwrap();
        assert!(
            close(r.u, eta / (1.0 + 2.0 * c), 4.0 * f64::EPSILON),
            "η {eta} c {c}: {}",
            r.u
        );
        assert_eq!(r.mu, r.u * r.u);
    }
    // A weight so large that `c y` in the quadratic would be `∞ · 0` still has
    // its root at a target of 0.
    let r = solve(&sqrt, 1e100, 1e200, 0.0).unwrap();
    assert!(close(r.u, 1e100 / 2e200, 4.0 * f64::EPSILON), "{}", r.u);
    // At a target of 0 a weight whose double is past the doubles takes no step.
    assert!(solve(&sqrt, 1.0, f64::MAX, 0.0).is_none());
}

/// **A binomial row of target 0** takes the root of `u − η + c/(1 − u) = 0`
/// where `η > c`; else, `η` in `(0, 1)`, the damped Fisher step
/// `η / (1 + c / (η (1 − η)))`; else, `η` at or past 1, the midpoint `1/2`;
/// else none. A target of 1 is the mirror: `1 − u` at `1 − η`.
#[test]
fn a_binomial_boundary_target_has_its_roots_and_fallbacks() {
    let fam = fam_of(GlmFamily::Binomial, GlmLink::Identity, 0.0);
    let zero = |eta: f64, c: f64| solve(&fam, eta, c, 0.0);
    // The interior root, `η > c`: the equation's own crossing.
    for (eta, c) in [
        (0.6, 0.2),
        (0.9, 0.001),
        (1.5, 0.3),
        (0.3, 0.29),
        (4.0, 1.0),
    ] {
        let r = zero(eta, c).unwrap_or_else(|| panic!("η {eta} c {c}"));
        let g = |u: f64| (big(u) - big(eta)) * (big(1.0) - big(u)) + big(c) >= big(0.0);
        let want = crossing(g, f64::from_bits(1), 1.0);
        assert!(
            close(r.u, want, 8.0 * f64::EPSILON),
            "η {eta} c {c}: {} against {want}",
            r.u
        );
        assert_eq!((r.mu, r.passes), (r.u, 0));
    }
    for (eta, c) in [(0.6, 0.6), (0.6, 2.0), (0.01, 5.0), (0.99, 0.999)] {
        let r = zero(eta, c).unwrap_or_else(|| panic!("η {eta} c {c}"));
        let want = eta / (1.0 + c / (eta * (1.0 - eta)));
        assert!(
            close(r.u, want, 8.0 * f64::EPSILON),
            "η {eta} c {c}: {} against {want}",
            r.u
        );
        assert!(r.u < eta);
    }
    for (eta, c) in [(1.0, 1.0), (1.0, 7.0), (1.2, 2.0), (30.0, 40.0)] {
        assert_eq!(zero(eta, c).unwrap().u, 0.5, "η {eta} c {c}");
    }
    for (eta, c) in [(0.0, 0.5), (-0.4, 0.5), (-3.0, 1e-9)] {
        assert!(zero(eta, c).is_none(), "η {eta} c {c}");
    }
    // A negative `η` under a weight that would push `η (1 − η)` past `−c`
    // has no damped step either.
    assert!(zero(-0.1, 1.0).is_none());
    // A target of 1 at a predictor in `(0, 1)` whose `1 − η` rounds to 1
    // still has its step, inside the domain.
    for eta in [1e-320, 1e-20] {
        for c in [1.0, 10.0, 1e3] {
            let r = solve(&fam, eta, c, 1.0).unwrap_or_else(|| panic!("η {eta} c {c}"));
            assert!(r.u > 0.0 && r.u < 1.0, "η {eta} c {c}: {}", r.u);
        }
    }
    // A target of 1 mirrors a target of 0 at `1 − η`.
    for eta in [-4.0, -0.5, 0.0, 0.01, 0.3, 0.6, 0.99, 1.0, 1.4] {
        for c in [1e-9, 0.001, 0.2, 0.5, 1.0, 3.0] {
            // `v = 1 − u` takes the step of target 0 at `e = 1 − η`.
            let e = 1.0 - eta;
            let v = if e > c {
                let g = |v: f64| (big(v) - big(e)) * (big(1.0) - big(v)) + big(c) >= big(0.0);
                Some(crossing(g, f64::from_bits(1), 1.0))
            } else if mean_of(&fam, eta).is_some() && e > 0.0 && e < 1.0 {
                Some(e / (1.0 + c / (e * (1.0 - e))))
            } else if e >= 1.0 {
                Some(0.5)
            } else {
                None
            };
            let want = v.map(|v| 1.0 - v).filter(|u| *u > 0.0 && *u < 1.0);
            let one = solve(&fam, eta, c, 1.0).map(|r| r.u);
            assert!(
                match (one, want) {
                    (Some(a), Some(b)) => (a - b).abs() <= 8.0 * f64::EPSILON,
                    (a, b) => a == b,
                },
                "η {eta} c {c}: {one:?} against {want:?}"
            );
        }
    }
}

/// **A negative binomial row of target 0** minimizes `Φ` with `u` cancelled out
/// of its derivative: the root of `α u² + (1 − α η) u + (c − η) = 0` where
/// `c < η`; else the interior local minimum where it lies below `Φ(0⁺) = η²/2`;
/// else, `η` positive, the damped step `η / (1 + c / (η (1 + α η)))`; else
/// none.
#[test]
fn a_negative_binomial_zero_count_has_its_roots_and_fallbacks() {
    let solve_nb = |alpha: f64, eta: f64, c: f64| {
        solve(
            &fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, alpha),
            eta,
            c,
            0.0,
        )
    };
    // `c < η`: the quadratic's positive root, on both sides of `αη = 1`.
    for alpha in [0.1, 1.0, 10.0, 1e6] {
        for eta in [0.05, 0.5, 1.0, 3.0, 50.0] {
            for share in [1e-9, 0.2, 0.9, 0.999999] {
                let c = share * eta;
                let r =
                    solve_nb(alpha, eta, c).unwrap_or_else(|| panic!("α {alpha} η {eta} c {c}"));
                let want = quadratic_root(alpha, 1.0 - alpha * eta, c - eta);
                assert!(
                    close(r.u, want, 1e-12),
                    "α {alpha} η {eta} c {c}: {} against {want}",
                    r.u
                );
                assert_eq!((r.mu, r.passes), (r.u, 0));
            }
        }
    }
    // `c >= η`: the interior minimum, the damped step or none, decided by `Φ`
    // read from its definition: `½(u−η)² + (c/α) ln(1 + α u)`, `Φ(0) = η²/2`.
    let phi = |alpha: f64, eta: f64, c: f64, u: f64| {
        let du = big(u) - big(eta);
        big(0.5) * &du * &du + big(c) / big(alpha) * (big(1.0) + big(alpha) * big(u)).ln()
    };
    let (mut interior, mut damped, mut none) = (0, 0, 0);
    for alpha in [0.1, 0.5, 1.0, 4.0, 10.0, 100.0] {
        for eta in [-1.0, 0.05, 0.4, 0.9, 1.1, 2.0, 5.0, 20.0, 100.0] {
            for c_over in [1.0, 1.0000001, 1.2, 2.0, 5.0, 30.0, 300.0] {
                let c = if eta > 0.0 { c_over * eta } else { c_over };
                let what = format!("α {alpha} η {eta} c {c}");
                // The local minimum past the derivative's lower root, where it
                // exists: the quadratic's derivative numerator `α u² +
                // (1 − α η) u + (c − η)` rises through 0 there.
                let g = |u: f64| {
                    let u = big(u);
                    (big(alpha) * &u + (big(1.0) - big(alpha) * big(eta))) * &u
                        + (big(c) - big(eta))
                };
                let turn = (alpha * eta - 1.0) / (2.0 * alpha);
                let local = (turn > 0.0 && g(turn) < big(0.0))
                    .then(|| crossing(|u| g(u) >= big(0.0), turn, eta.max(turn) * 2.0));
                let at_zero = big(0.5) * big(eta) * big(eta);
                let beats = local.filter(|&u| phi(alpha, eta, c, u) < at_zero);
                let got = solve_nb(alpha, eta, c);
                match (beats, eta > 0.0) {
                    (Some(want), _) => {
                        let r = got.unwrap_or_else(|| panic!("{what}"));
                        assert!(close(r.u, want, 1e-9), "{what}: {} against {want}", r.u);
                        interior += 1;
                    }
                    (None, true) => {
                        let r = got.unwrap_or_else(|| panic!("{what}"));
                        let want = eta / (1.0 + c / (eta * (1.0 + alpha * eta)));
                        assert!(close(r.u, want, 8.0 * f64::EPSILON), "{what}: {}", r.u);
                        assert!(r.u < eta, "{what}: {}", r.u);
                        damped += 1;
                    }
                    (None, false) => {
                        assert!(got.is_none(), "{what}: {got:?}");
                        none += 1;
                    }
                }
            }
        }
    }
    assert!(
        interior > 20 && damped > 20 && none > 5,
        "{interior} {damped} {none}"
    );
}

/// **The families of a non-convex deviance refuse a target they have no
/// deviance for**: the Gamma and the inverse Gaussian a target at or below 0,
/// the negative binomial a dispersion that is not a positive finite number.
#[test]
fn a_target_or_a_dispersion_outside_the_family_has_no_root() {
    for family in [
        fam_of(GlmFamily::Gamma, GlmLink::Identity, 0.0),
        fam_of(GlmFamily::Tweedie, GlmLink::Identity, 3.0),
    ] {
        for y in [0.0, -0.0, -1.0] {
            assert!(solve(&family, 2.0, 1.0, y).is_none(), "{family:?} {y}");
        }
        assert!(solve(&family, 2.0, 1.0, 1e-9).is_some(), "{family:?}");
    }
    for alpha in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let fam = fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, alpha);
        for y in [0.0, 1.0] {
            assert!(solve(&fam, 2.0, 1.0, y).is_none(), "α {alpha} y {y}");
        }
    }
}

/// **A root's predictor and mean are positive and finite, and `unit_root`'s
/// predictor is inside `(0, 1)`**, its mean itself.
#[test]
fn a_root_outside_its_domain_is_none() {
    let p = pos_root(2.0, 3.0, 5).unwrap();
    assert_eq!((p.u, p.mu, p.passes), (2.0, 3.0, 5));
    for bad in [0.0, -0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(pos_root(bad, 1.0, 0).is_none(), "u {bad}");
        assert!(pos_root(1.0, bad, 0).is_none(), "μ {bad}");
    }
    let u = unit_root(0.25, 3).unwrap();
    assert_eq!((u.u, u.mu, u.passes), (0.25, 0.25, 3));
    for bad in [0.0, -0.0, -0.5, 1.0, 2.0, f64::INFINITY, f64::NAN] {
        assert!(unit_root(bad, 0).is_none(), "{bad}");
    }
    let below_one = 1.0 - f64::EPSILON / 2.0;
    assert_eq!(unit_root(below_one, 0).unwrap().u, below_one);
}

/// **`(1, ch)` normalized to sum to 1**: `(1/(1+ch), ch/(1+ch))`.
#[test]
fn the_normalized_pair_sums_to_one() {
    assert_eq!(norm_pair(0.0), (1.0, 0.0));
    assert_eq!(norm_pair(1.0), (0.5, 0.5));
    assert_eq!(norm_pair(3.0), (0.25, 0.75));
}

/// The integer form of `|x| = m 2^e` for a finite `x`, `m < 2^53`.
fn parts(x: f64) -> (u128, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = u128::from(bits & ((1 << 52) - 1));
    if exp == 0 {
        (frac, -1074)
    } else {
        (frac + (1 << 52), exp - 1075)
    }
}

/// `x 2^e` rounded to the nearest double, ties to even, in integers: the
/// value counted in units of the spacing of the doubles at its size.
fn times_two_to(x: f64, e: i32) -> f64 {
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let (m, k) = parts(x);
    if m == 0 {
        return x;
    }
    let top = 127 - m.leading_zeros() as i32 + k + e;
    if top > 1023 {
        return sign * f64::INFINITY;
    }
    // The spacing of the doubles at `2^top`: `2^(top - 52)`, and never below
    // the subnormals' `2^-1074`.
    let unit = (top - 52).max(-1074);
    let shift = k + e - unit;
    let n = if shift >= 0 {
        m << shift
    } else {
        let s = -shift;
        if s > 100 {
            0
        } else {
            let (whole, rest, half) = (m >> s, m & ((1u128 << s) - 1), 1u128 << (s - 1));
            whole + u128::from(rest > half || (rest == half && whole & 1 == 1))
        }
    };
    // `n 2^unit`, exact: `n <= 2^53`.
    let mut v = n as f64;
    let mut u = unit;
    while u != 0 {
        let step = u.clamp(-1000, 1000);
        v *= f64::from_bits(((1023 + i64::from(step)) as u64) << 52);
        u -= step;
    }
    sign * v
}

/// Doubles of every size, sign and class, and drawn bit patterns.
fn assorted_doubles() -> Vec<f64> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.5,
        0.75,
        std::f64::consts::PI,
        -std::f64::consts::E,
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE / 2.0,
        -f64::MIN_POSITIVE * 1.25,
        f64::from_bits(1),
        f64::from_bits(3),
        -f64::from_bits((1 << 52) - 1),
        f64::from_bits((1 << 52) - 3),
        1e-310,
        -3.7e-320,
        f64::MAX,
        -f64::MAX,
        1e-300,
        7.3e300,
    ];
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    for i in 0..300 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut x = f64::from_bits(s ^ (s >> 29));
        if i % 7 == 0 {
            // A subnormal.
            x = f64::from_bits((s ^ (s >> 29)) & 0x800f_ffff_ffff_ffff);
        }
        if x.is_finite() {
            v.push(x);
        }
    }
    v
}

/// **`frexp_f64` splits a finite nonzero `x` into `m 2^e` with `|m|` in
/// `[0.5, 1)`, exactly**, the subnormals included; 0, the infinities and NaN
/// come back as they are with `e = 0`.
#[test]
fn frexp_splits_every_finite_double_exactly() {
    for x in assorted_doubles() {
        let (m, e) = frexp_f64(x);
        if x == 0.0 {
            assert_eq!((m.to_bits(), e), (x.to_bits(), 0), "{x:e}");
            continue;
        }
        assert!(m.abs() >= 0.5 && m.abs() < 1.0, "{x:e}: mantissa {m}");
        // `m 2^e == x`, the two sides as integers times powers of two.
        assert_eq!(times_two_to(m, e).to_bits(), x.to_bits(), "{x:e}: {m} {e}");
        let (mm, mk) = parts(m);
        let (xm, xk) = parts(x);
        let (a, b) = (mm << mm.leading_zeros(), xm << xm.leading_zeros());
        assert_eq!(a, b, "{x:e}: {m} has other bits");
        assert_eq!(
            mk - mm.leading_zeros() as i32 + e,
            xk - xm.leading_zeros() as i32,
            "{x:e}: {m} {e}"
        );
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(frexp_f64(x), (x, 0));
    }
    let (m, e) = frexp_f64(f64::NAN);
    assert!(m.is_nan() && e == 0);
}

/// **`ldexp_f64` is `x 2^e` rounded to nearest, ties to even**, through the
/// subnormals' floor and past the overflow, for every double and every `e`
/// that moves it in or out of the range.
#[test]
fn ldexp_rounds_x_times_two_to_the_e() {
    let mut es: Vec<i32> = (-2200..=2200).step_by(137).collect();
    es.extend(-1080..-1068);
    es.extend(-1030..-1015);
    es.extend([-55, -54, -53, -1, 0, 1, 53, 1021, 1022, 1023, 1024, 1025]);
    let mut xs = assorted_doubles();
    xs.truncate(60);
    xs.extend([
        0.5,
        -0.5,
        f64::from_bits(0.5_f64.to_bits() + 1),
        1.0 - 1e-16,
    ]);
    for &x in &xs {
        // The exponents that land the result at the subnormal floor and at the
        // overflow, for this `x`.
        let near = if x == 0.0 { 0 } else { frexp_f64(x).1 };
        let around = (-1078 - near..-1068 - near).chain(1022 - near..1028 - near);
        for e in es.iter().copied().chain(around) {
            let got = ldexp_f64(x, e);
            let want = times_two_to(x, e);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{x:e} times 2^{e}: {got:e} against {want:e}"
            );
        }
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(ldexp_f64(x, -1), x);
    }
    assert!(ldexp_f64(f64::NAN, 1).is_nan());
}

/// **`scaled_ratio` is `∏ num / ∏ den`**, to a rounding a factor, over
/// factors whose products alone would overflow or underflow, and 0 where a
/// numerator is 0.
#[test]
fn the_scaled_ratio_is_the_exact_ratio_of_the_products() {
    let pool = [
        1e-320,
        3.3e-310,
        1e-300,
        2.5e-100,
        0.1,
        0.75,
        1.0,
        3.0,
        17.5,
        1e100,
        4.2e250,
        1e300,
        f64::MAX,
    ];
    let mut s = 11u64;
    let mut pick = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        pool[(s >> 40) as usize % pool.len()]
    };
    for case in 0..600 {
        let num: Vec<f64> = (0..1 + case % 3).map(|_| pick()).collect();
        let den: Vec<f64> = (0..1 + case % 4).map(|_| pick()).collect();
        let mut q = big(1.0);
        for &x in &num {
            q *= big(x);
        }
        for &x in &den {
            q /= big(x);
        }
        let want = small(&q);
        let got = scaled_ratio(&num, &den);
        if want.is_infinite() || want == 0.0 {
            assert_eq!(got, want, "{num:?} / {den:?}");
        } else if want >= f64::MIN_POSITIVE {
            assert!(
                (got - want).abs() <= 8.0 * f64::EPSILON * want,
                "{num:?} / {den:?}: {got:e} against {want:e}"
            );
        } else {
            assert!(
                (got - want).abs() <= 2.0 * f64::from_bits(1),
                "{num:?} / {den:?}: {got:e} against {want:e}"
            );
        }
    }
    assert_eq!(scaled_ratio(&[0.0, 1e300], &[1e-300]), 0.0);
    assert_eq!(scaled_ratio(&[1e300, 0.0], &[1e-300]), 0.0);
}

/// **A lower bound for a root is the candidate where it is a positive finite
/// number with `f <= 0` there, else the least normal double, else the least
/// subnormal, else none.**
#[test]
fn a_positive_lower_bound_is_the_first_of_three_below_the_root() {
    let tiny = f64::from_bits(1);
    // `f(t) = t − r`, so `f(t) <= 0` at and below `r`.
    let with = |r: f64, cand: f64| pos_lower_bound(|t| t - r, cand);
    assert_eq!(with(1.0, 0.25), Some(0.25));
    assert_eq!(with(1.0, 1.0), Some(1.0), "f == 0 is below the root");
    assert_eq!(with(1.0, 2.0), Some(f64::MIN_POSITIVE));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(with(f64::INFINITY, bad), Some(f64::MIN_POSITIVE), "{bad}");
    }
    assert_eq!(with(f64::MIN_POSITIVE, 1.0), Some(f64::MIN_POSITIVE));
    assert_eq!(with(f64::MIN_POSITIVE / 4.0, 1.0), Some(tiny));
    assert_eq!(with(tiny, 1.0), Some(tiny));
    assert_eq!(with(0.0, 1.0), None);
    // `0.0` and `-1.0` are no candidates even where `f <= 0` there.
    assert_eq!(with(1.0, 0.0), Some(f64::MIN_POSITIVE));
    assert_eq!(with(1.0, -1.0), Some(f64::MIN_POSITIVE));
    assert_eq!(
        pos_lower_bound(|_| -1.0, f64::INFINITY),
        Some(f64::MIN_POSITIVE)
    );
}

/// Monotone rising functions through 0 at `r`, with their derivatives, of
/// arithmetic the same on every platform.
type Shape = (&'static str, fn(f64, f64) -> f64, fn(f64, f64) -> f64);

const SHAPES: [Shape; 9] = [
    ("line", |t, r| t - r, |_, _| 1.0),
    (
        "cube",
        |t, r| (t / r) * (t / r) * (t / r) - 1.0,
        |t, r| 3.0 * (t / r) * (t / r) / r,
    ),
    (
        "root",
        |t, r| (t.max(0.0) / r).sqrt() - 1.0,
        |t, r| 0.5 / ((t.max(0.0) / r).sqrt() * r),
    ),
    (
        "reciprocal",
        |t, r| if t > 0.0 { 1.0 - r / t } else { -1e300 },
        |t, r| if t > 0.0 { (r / t) / t } else { 0.0 },
    ),
    (
        "saturating",
        |t, r| ((t - r) / r) / (1e-3 + ((t - r) / r).abs()),
        |t, r| 1e-3 / ((1e-3 + ((t - r) / r).abs()) * (1e-3 + ((t - r) / r).abs()) * r),
    ),
    ("no derivative", |t, r| t - r, |_, _| 0.0),
    ("a slope too small", |t, r| t - r, |_, _| 1e-6),
    ("a slope of the wrong sign", |t, r| t - r, |_, _| -1.0),
    (
        "a slope that is not finite",
        |t, r| t - r,
        |_, _| f64::INFINITY,
    ),
];

/// The brackets about `r`: narrow and wide, at an end, a rounding from one,
/// and across forty orders of magnitude.
fn brackets(r: f64) -> Vec<(f64, f64)> {
    [
        (0.0, 1.0),
        (0.0, 2.0),
        (0.0, 4.0 * r),
        (-1.0, r + 1.0),
        (0.5 * r, 2.0 * r),
        (0.5 * r, 8.0 * r),
        (0.999999 * r, 1.000001 * r),
        (0.3 * r, r),
        (r, 3.0 * r),
        (1e-10 * r, 1e10 * r),
        (1e-308, 1e308),
        (0.9 * r, 20.0 * r),
        (0.01 * r, 1.1 * r),
        (r - 1e-15 * r, r + 1e3 * r),
        (r * (1.0 - 3e-16), 16.0 * r),
        (r * (1.0 - 3e-16), 1e6 * r),
        (1e-6 * r, r * (1.0 + 3e-16)),
        (0.0625 * r, 1.0625 * r),
    ]
    .into_iter()
    // A bracket from 0 or below is bisected arithmetically, so only one of
    // the root's own size: the solvers give a wide bracket a positive `lo`.
    .filter(|&(lo, hi)| lo <= r && r <= hi && lo < hi && (lo > 0.0 || hi <= 100.0 * r))
    .collect()
}

/// **The safeguarded Newton-bisection finds every root to two ulps of the
/// bracket it ends with**, whatever its derivative, in no more passes than it
/// took when measured (2026-12-24): a seed, a probe, a geometric split or an
/// accepted Newton step made worse still ends at the root, so only the count
/// shows it. A function that is 0 at an end returns it at once.
#[test]
fn the_bracket_solver_converges_on_every_shape_of_function() {
    let roots = [
        1e-300,
        1e-200,
        1e-30,
        1e-6,
        0.001,
        0.3,
        0.5,
        0.999,
        1.0,
        1.0000000001,
        2.0,
        7.0,
        1e3,
        1e30,
        1e200,
    ];
    let mut totals = [0u32; SHAPES.len()];
    let mut worst = [0u32; SHAPES.len()];
    for (s, &(name, f, df)) in SHAPES.iter().enumerate() {
        for r in roots {
            for (lo, hi) in brackets(r) {
                let (u, passes) = solve_bracket(|t| f(t, r), |t| df(t, r), lo, hi);
                let what = format!("{name} r {r:e} in [{lo:e}, {hi:e}]");
                // Within the rounding of `f` about its root: each shape is a
                // function of `t/r` or of `t − r`.
                assert!(
                    (u - r).abs() <= 8.0 * f64::EPSILON * r.abs(),
                    "{what}: {u:e}"
                );
                assert!(u >= lo && u <= hi, "{what}: {u:e} out of the bracket");
                assert!(passes <= PROX_PASSES, "{what}");
                // A solve that ends at neither end makes at least one pass.
                assert!(passes >= 1 || f(lo, r) == 0.0 || f(hi, r) == 0.0, "{what}");
                totals[s] += passes;
                worst[s] = worst[s].max(passes);
            }
        }
    }
    for s in 0..SHAPES.len() {
        let name = SHAPES[s].0;
        assert!(
            totals[s] <= TOTAL_PASSES[s] && worst[s] <= WORST_PASSES[s],
            "{name}: {} passes, at most {}; measured {totals:?} and {worst:?}",
            totals[s],
            worst[s]
        );
    }
    // A root at an end is returned with no pass, and one a rounding inside it
    // in one or two.
    assert_eq!(solve_bracket(|t| t - 2.0, |_| 1.0, 2.0, 9.0), (2.0, 0));
    assert_eq!(solve_bracket(|t| t - 9.0, |_| 1.0, 2.0, 9.0), (9.0, 0));
    for (r, lo, hi, most) in [
        (3.0, 3.0 - 1e-15, 1e6, 1),
        (3.0, 1e-9, 3.0 + 1e-15, 1),
        (0.7, 0.7 - 2e-16, 1e3, 2),
    ] {
        let (u, passes) = solve_bracket(|t| t - r, |_| 1.0, lo, hi);
        assert!((u - r).abs() <= 4.0 * f64::EPSILON * r, "{r}: {u}");
        assert!(passes <= most, "{r} in [{lo}, {hi}]: {passes}");
    }
    // A step, which has no derivative and no exact zero: the bisection ends at
    // the two doubles about it.
    for r in [1.0, 3.0, 1e-20, 1e20] {
        let step = |t: f64| if t < r { -1.0 } else { 1.0 };
        let (u, passes) = solve_bracket(step, |_| 0.0, 0.5 * r, 2.0 * r);
        assert!((u - r).abs() <= 2.0 * f64::EPSILON * r, "{r:e}: {u:e}");
        assert!(passes < PROX_PASSES, "{r:e}: {passes}");
    }
}

/// `solve_bracket`'s root of `t − r`, and the points it evaluated after the
/// two ends.
fn trace(r: f64, lo: f64, hi: f64, df: impl Fn(f64) -> f64) -> (f64, Vec<f64>) {
    let seen = std::cell::RefCell::new(Vec::new());
    let (u, _) = solve_bracket(
        |t| {
            seen.try_borrow_mut().expect("one borrow").push(t);
            t - r
        },
        df,
        lo,
        hi,
    );
    (u, seen.into_inner().split_off(2))
}

/// **A Newton step is taken only where the rule of `rtsafe` allows it**: on a
/// wide bracket strictly inside its middle geometric half, and on a narrow one
/// only if it is under half the step before last, which after a geometric split
/// is the width of the bracket split. Each row's points are exact binary
/// numbers, so the doubles evaluated are these on every platform.
#[test]
fn a_newton_step_outside_the_rule_is_replaced_by_a_split() {
    // From 1024 the step reaches 2^19, the end of the middle half of
    // [1024, 2^22]: the geometric mean 2^16 is tried first.
    let (u, t) = trace(524_288.0, 0.25, 4_194_304.0, |_| 1.0);
    assert_eq!(u, 524_288.0);
    assert_eq!(t, [1024.0, 65_536.0, 524_288.0]);
    // From 256, on [1, 256], the step reaches 4, the start of the middle half:
    // the geometric mean 16 is tried first.
    let (u, t) = trace(4.0, 1.0, 65_536.0, |_| 1.0);
    assert_eq!((u, t), (4.0, vec![256.0, 16.0, 4.0]));
    // A step that rounds to nothing probes `4 t eps` further on, which from
    // 1.40625 is 6 doubles, onto the upper end itself: no probe is made there,
    // and the point is the root.
    let (at, ulp) = (1.40625, f64::EPSILON);
    let slope = |t: f64| if t == at { 1e30 } else { 0.0 };
    let (u, t) = trace(at + 3.0 * ulp, at - 6.0 * ulp, at + 6.0 * ulp, slope);
    assert_eq!((u, t), (at, vec![at]));
    // A step of 8, half of the initial 16 exactly, is not under half: the
    // midpoint is taken.
    let slope = |t: f64| {
        if t == 16.0 {
            0.5
        } else if t == 4.0 {
            0.75
        } else {
            1.0
        }
    };
    let (u, t) = trace(10.0, 0.0, 16.0, slope);
    assert_eq!(u, 10.0);
    assert_eq!(t, [4.0, 10.0]);
    // With no slope at 64 the bracket [64, 4096] is split at 512. The step from
    // there is measured against the width split, 4032: one of 512 is under half
    // of it and is taken, one of 2048 is not.
    let late = |t: f64| if t < 100.0 { 0.0 } else { 1.0 };
    let (u, t) = trace(1024.0, 1.0, 4096.0, late);
    assert_eq!(u, 1024.0);
    assert_eq!(t, [64.0, 512.0, 1024.0]);
    let (u, t) = trace(2560.0, 1.0, 4096.0, late);
    assert_eq!(u, 2560.0);
    assert_eq!(t, [64.0, 512.0, 2304.0, 2560.0]);
}

/// **A derivative that is far too large does not end the search early**: a step
/// that rounds to nothing is probed two tolerances toward the root (and every
/// other pass then bisects, so 64 passes leave about 32 halvings), and one that
/// underflows to 0 at `t = 0`, where the tolerance is 0 too, is no
/// convergence.
#[test]
fn a_step_that_rounds_to_nothing_is_not_a_root() {
    for (r, lo, hi) in [(0.5, 0.25, 1.0), (0.5, 0.0, 0.75), (3.0, 1.0, 100.0)] {
        let (u, passes) = solve_bracket(|t| t - r, |_| 1e30, lo, hi);
        assert!((u - r).abs() <= 1e-7 * r, "{r} {lo}: {u}");
        assert!(passes >= 1, "{r} {lo}");
    }
    // `f(0)` is `-5e-301` and the slope there `1e30`, so the step is 0.
    let slope = |t: f64| if t == 0.0 { 1e30 } else { 0.0 };
    let (u, passes) = solve_bracket(|t| (t - 0.5) * 1e-300, slope, -1.0, 1.0);
    assert_eq!((u, passes), (0.5, 2));
}

/// **A bracket the passes cannot close still ends about the root**, within
/// what [`PROX_PASSES`] halvings leave of it: with no derivative,
/// `[-2^100, 2^100]` about a root at 1e18 is left some `2^37` wide.
#[test]
fn a_bracket_too_wide_for_the_passes_still_ends_about_the_root() {
    let (top, r) = (2f64.powi(100), 1e18);
    let (u, passes) = solve_bracket(|t| t - r, |_| 0.0, -top, top);
    assert!((u - r).abs() <= 2f64.powi(37), "{u:e}");
    assert!(passes <= PROX_PASSES, "{passes}");
}

/// **The identity roots of the gamma, negative binomial and inverse Gaussian
/// at the rows their brackets and forms turn on**: three roots and a double root, a
/// cancelling linear coefficient, a tiny `alpha`, targets far below
/// the predictor and predictors at the doubles' end. Each root is the row's
/// global minimum, in no more passes than measured (2026-12-24).
#[test]
fn identity_roots_at_the_brackets_edges_are_the_global_minimum() {
    let rows = [
        (V::Gamma, 3.0, 2.5, 0.2, 5),
        (V::Gamma, 0.15, 25.0, 10.0, 6),
        (V::Gamma, 1e-300, 1e-100, 1.0, 14),
        (V::Gamma, -1.0, 1e200, 1e-100, 0),
        (V::NegBin(1.0), 5.0, 10.0, 0.2, 12),
        (V::NegBin(1.0), 3.0, 6.0, 0.2, 5),
        (V::NegBin(1.0), 60.0, 1200.0, 6.0, 10),
        (V::NegBin(0.5), -1.0, 2.5, 25.0, 5),
        (V::NegBin(1e-200), 0.3, 0.5, 1e-300, 9),
        (V::NegBin(1e-200), 1.5, 1.5, 1e3, 1),
        (V::NegBin(1e-200), -1.0, 1e250, 1e-100, 0),
        (V::NegBin(10.0), f64::MAX, 1e308, 0.1, 1),
        (V::InvGauss, 3.0, 6.0, 0.99, 4),
        (V::InvGauss, 5.0, 15.0, 1.0, 6),
        (V::InvGauss, 5.0, 25.0, 1.0, 8),
        (V::InvGauss, 3.0, 1.5, 1e-3, 8),
        (V::InvGauss, 1e-3, 1e-3, 1e3, 2),
        (V::InvGauss, 3.0, 1.0, 0.1, 3),
    ];
    for (v, eta, c, y, most) in rows {
        let what = format!("{v:?} η {eta:e} c {c:e} y {y:e}");
        let fam = v.family();
        let r = solve(&fam, eta, c, y).unwrap_or_else(|| panic!("{what}: no root"));
        let (want, minima) = v.argmin(eta, c, y).expect("a minimum");
        // At the doubles' end there is no room to take the slope: `u` is `η`.
        let tol = if want < f64::MAX / 2.0 {
            v.slack(want, eta, c, y).max(1e-12 * want)
        } else {
            1e-12 * want
        };
        assert!(
            (r.u - want).abs() <= tol,
            "{what}: u {:e}, the minimum is {want:e}, of {minima:?}",
            r.u
        );
        assert!(r.passes <= most, "{what}: {} passes", r.passes);
    }
}

/// **A gamma or negative binomial target at the smallest double gets no false
/// root** on rows of one minimum, at `u ≈ y`: the solver's scaled variable
/// cannot hold that root and misses it (task 1016), answering nothing rather
/// than a point where `P` is not 0. No guard against the worse of two minima,
/// which the same underflow gives (task 1016).
#[test]
fn a_target_at_the_smallest_double_has_no_false_root() {
    let y = f64::from_bits(1);
    let rows = [
        (V::Gamma, 3.0, 2.5),
        (V::Gamma, 12.0, 40.0),
        (V::Gamma, 60.0, 1e3),
        (V::NegBin(1.0), 5.0, 10.0),
        (V::NegBin(1.0), 60.0, 1e3),
        (V::NegBin(0.5), 12.0, 25.0),
    ];
    for (v, eta, c) in rows {
        let r = solve(&v.family(), eta, c, y);
        assert!(
            r.is_none_or(|r| r.u <= 1e-300),
            "{v:?} η {eta} c {c}: {:?}",
            r.map(|r| r.u)
        );
    }
}

/// **An inverse Gaussian target at the bottom of the doubles is its own
/// root** where `c / eta^3` underflows: `Phi` there is `eta^2 / 2`, under the
/// `c / 2 y` of the root about `eta`.
#[test]
fn an_inverse_gaussian_target_at_the_bottom_of_the_doubles_is_the_root() {
    for y in [f64::from_bits(1), 1e-320] {
        for c in [1e300, 1e308, f64::MAX] {
            let r = solve(&V::InvGauss.family(), f64::MAX, c, y).expect("a root");
            assert_eq!(r.u, y, "c {c:e} y {y:e}");
        }
    }
}

/// **Where two candidate roots are all but level in `Phi`, the root returned is
/// the one the 320-bit search finds lowest**: near a triple root, where `Phi`
/// ties to its last bits between the root and a point beside it, where a
/// mis-sloped search would lose the lower of two minima, and at a target far
/// below the predictor with `alpha eta` near 1.
#[test]
fn all_but_level_candidates_leave_the_lowest_root() {
    let rows = [
        (V::Gamma, 20.25, 136.68749999932956, 2.2499999999999996),
        (V::InvGauss, 9.5, 205.98329071318008, 2.284764044696501),
        (V::InvGauss, 3.5, 10.71874999998927, 0.8750000000020923),
        (V::InvGauss, 4.25, 19.191406249999996, 1.0624999999984235),
        (
            V::NegBin(0.008395177145023303),
            119.11652298573021,
            119.11652298573024,
            3.535482616785445e-16,
        ),
    ];
    for (v, eta, c, y) in rows {
        let what = format!("{v:?} η {eta:e} c {c:e} y {y:e}");
        let r = solve(&v.family(), eta, c, y).expect("a root");
        let (want, _) = v.argmin(eta, c, y).expect("a minimum");
        assert!(
            (r.u - want).abs() <= 1e-7 * want,
            "{what}: {:e}, want {want:e}",
            r.u
        );
    }
}

/// **At `y = 0` with `c = eta` and no interior minimum, the negative binomial
/// step is the damped Fisher step** `eta / (1 + c / (eta (1 + alpha eta)))`,
/// also where rounding leaves the quadratic's zero root, or a disc of 0, just
/// above 0: `alpha eta` of 0.57, and of 1 to within 2e-15.
#[test]
fn a_zero_target_at_c_equal_to_eta_takes_the_damped_step() {
    for (alpha, eta) in [
        (0.0017585118312433191, 323.99449922868985),
        (3.3, 0.3030303030303036),
    ] {
        let c: f64 = eta;
        let want = eta / (1.0 + c / (eta * (1.0 + alpha * eta)));
        let r = solve(&V::NegBin(alpha).family(), eta, c, 0.0).expect("a root");
        assert!(
            (r.u - want).abs() <= 1e-12 * want,
            "alpha {alpha} η {eta}: {:e}, want {want:e}",
            r.u
        );
    }
}

/// **Near a triple root the step stays as close as the bracketing it was
/// given makes it**: each row's error against the 320-bit root is within the
/// bound, over the 2e-8 to 5e-8 measured and under what another bracket or
/// another split of the intervals leaves (2.8e-7 to 7e-6), in arithmetic and
/// square roots alone (2026-12-24).
#[test]
fn a_near_triple_root_is_found_to_its_measured_error() {
    let rows = [
        (
            V::Gamma,
            0.7010249346452664,
            0.16381198633146668,
            0.07789165940502961,
            4e-7,
        ),
        (
            V::NegBin(1.9092129388159014),
            21.851901043870832,
            311.3451691041945,
            2.2034667702708615,
            4e-7,
        ),
        (
            V::InvGauss,
            0.5718451832638283,
            0.046749332112183774,
            0.14296129581595707,
            4e-7,
        ),
        (
            V::InvGauss,
            71.79119174756677,
            92502.50568634269,
            17.94779793689169,
            1.2e-7,
        ),
    ];
    for (v, eta, c, y, within) in rows {
        let r = solve(&v.family(), eta, c, y).expect("a root");
        let (want, _) = v.argmin(eta, c, y).expect("a minimum");
        assert!(
            (r.u - want).abs() <= within * want,
            "{v:?} η {eta:e} c {c:e} y {y:e}: {:e}, want {want:e}",
            r.u
        );
    }
}

/// **A negative binomial linear coefficient past the doubles' range still has
/// its root**: here `alpha s` overflows and `alpha y` is under 1, so the
/// deviance does not cancel.
#[test]
fn a_negative_binomial_step_has_its_root_where_alpha_s_overflows() {
    let (v, eta, c, y) = (
        V::NegBin(1.9136262932255244e200),
        1.2569819934321185e153,
        1.0212978696635963e153,
        3.86468926175828e-231,
    );
    let r = solve(&v.family(), eta, c, y).expect("a root");
    assert!(brackets_the_root(v, r.u, eta, c, y), "{:e}", r.u);
    // At `c = 2 eta` and a subnormal target the minimum is by `eta`, its `Phi`
    // some 30 orders under the other minimum's, at `y`.
    for (alpha, eta, y) in [
        (
            1.3643077496842117e308,
            1.4910914058659845,
            8.4037946535e-314,
        ),
        (1.0814699879871546e308, 2.288688709990137, 7.07e-322),
    ] {
        let r = solve(&V::NegBin(alpha).family(), eta, 2.0 * eta, y).expect("a root");
        assert!(
            (r.u - eta).abs() <= 1e-12 * eta,
            "{alpha:e} {eta}: {:e}",
            r.u
        );
    }
}

/// A named solve, the root it finds and the most passes it may take.
type Case = (&'static str, Box<dyn Fn() -> (f64, u32)>, f64, u32);

/// **Brackets on which a worse choice costs a pass**, each held to the passes
/// it took when measured (2026-12-24): a split where the bracket is exactly 16
/// times its low end, the size of the step a probe counts as, and the first
/// step's bound.
#[test]
fn the_passes_of_brackets_at_the_solver_s_boundaries() {
    let fifth = |t: f64, r: f64| {
        let x = (t - r) / r;
        x * x * x * x * x
    };
    let fifth_slope = |t: f64, r: f64| {
        let x = (t - r) / r;
        5.0 * x * x * x * x / r
    };
    let cube = |t: f64, r: f64| (t / r) * (t / r) * (t / r) - 1.0;
    let cube_slope = |t: f64, r: f64| 3.0 * (t / r) * (t / r) / r;
    let step = |t: f64, r: f64| if t < r { -1.0 } else { 1.0 };
    let line = |t: f64, r: f64| t - r;
    let cases: [Case; 4] = [
        (
            "step on [r/16, 16r]",
            Box::new(move || solve_bracket(|t| step(t, 1.0), |_| 0.0, 0.0625, 16.0)),
            1.0,
            51,
        ),
        (
            "cube on a bracket below 0",
            Box::new(move || solve_bracket(|t| cube(t, 1e3), |t| cube_slope(t, 1e3), -1e3, 1.5e3)),
            1e3,
            8,
        ),
        (
            "line from a low end far below",
            Box::new(move || solve_bracket(|t| line(t, 0.999), |_| 1.0, 9.99e-4, 1.4985)),
            0.999,
            4,
        ),
        (
            "a flat fifth power",
            Box::new(move || {
                solve_bracket(
                    |t| fifth(t, 1e-6),
                    |t| fifth_slope(t, 1e-6),
                    9.999_99e-7,
                    1.000_000_999_999_999_8e-6,
                )
            }),
            1e-6,
            61,
        ),
    ];
    for (name, solve, r, most) in cases {
        let (u, passes) = solve();
        assert!((u - r).abs() <= 8.0 * f64::EPSILON * r, "{name}: {u:e}");
        assert!(passes <= most, "{name}: {passes}");
    }
}

/// The passes each shape of [`SHAPES`] took over its brackets, and the most.
const TOTAL_PASSES: [u32; SHAPES.len()] = [450, 1393, 2056, 1683, 2385, 9014, 8970, 9014, 9014];
const WORST_PASSES: [u32; SHAPES.len()] = [11, 21, 33, 34, 39, 63, 63, 63, 63];

/// **The canonical links' step solves `u − η + c' (y − u^(−m)) = 0`**, `m = 1`
/// and `c' = c` under the inverse link and `m = 1/(p − 1)`, `c' = c/(p − 1)`
/// under the power link: the equation changes sign across a relative `1e-12`
/// of the root, over `η` of both signs and both sides of the Gamma's `m = 1`.
#[test]
fn the_canonical_step_solves_its_equation() {
    let pairs = [
        (fam_of(GlmFamily::Gamma, GlmLink::Inverse, 0.0), 2.0),
        (fam_of(GlmFamily::Tweedie, GlmLink::Power, 1.5), 1.5),
        (fam_of(GlmFamily::Tweedie, GlmLink::Power, 3.0), 3.0),
        (fam_of(GlmFamily::Tweedie, GlmLink::Power, 1.1), 1.1),
    ];
    for (fam, p) in pairs {
        let (m, per) = if fam.family == GlmFamily::Gamma {
            (1.0, 1.0)
        } else {
            (1.0 / (p - 1.0), p - 1.0)
        };
        for eta in [-1e3, -1.0, 0.0, 0.5, 3.0, 1e3] {
            for c in [1e-6, 0.1, 2.0, 1e3] {
                for y in [1e-3, 0.5, 1.0, 40.0] {
                    let r = solve(&fam, eta, c, y)
                        .unwrap_or_else(|| panic!("{fam:?} η {eta} c {c} y {y}"));
                    let f = |u: f64| u - eta + c / per * (y - u.powf(-m));
                    let d = 1e-12 * r.u;
                    assert!(
                        f(r.u - d) <= 0.0 && f(r.u + d) >= 0.0,
                        "{fam:?} η {eta} c {c} y {y}: {}",
                        r.u
                    );
                }
            }
        }
    }
}

/// The equation of a bracketed family's root at 2,400 bits, over the doubles'
/// whole range, and the doubles `k` steps either side of `u`.
fn brackets_the_root(v: V, u: f64, eta: f64, c: f64, y: f64) -> bool {
    const BITS: usize = 2400;
    let big = |x: f64| -> F {
        F::try_from(x)
            .expect("a finite number")
            .with_precision(BITS)
            .value()
    };
    let p = |u: f64| {
        let (u, eta, c, y) = (big(u), big(eta), big(c), big(y));
        let var = match v {
            V::Gamma => &u * &u,
            V::NegBin(a) => &u * &(big(1.0) + big(a) * &u),
            V::InvGauss => &u * &u * &u,
            V::Binomial => &u * &(big(1.0) - &u),
        };
        (&u - &eta) * var + &c * (&u - &y)
    };
    let bits = u.to_bits();
    let lo = f64::from_bits(bits.saturating_sub(4096));
    let mut hi = f64::from_bits(bits + 4096);
    if matches!(v, V::Binomial) {
        hi = hi.min(1.0);
    }
    p(lo) <= big(0.0) && p(hi) >= big(0.0)
}

/// **A root found at the ends of the doubles is a root, in the passes it took
/// when measured (2026-12-24).** Every identity-link family over `η`, `c` and
/// `y` across the whole range, where the scaled solvers, the rescaled ones and
/// the closed-form lower bounds that keep the bracket small are each the only
/// way to the root in a few passes: each root brackets the sign change of its
/// equation in 2,400 bits, to 4,096 doubles, and the passes of a family stay
/// within its total, 1% over the count measured: the solvers bracket through
/// `cbrt`, whose last bit differs between platforms.
#[test]
fn extreme_rows_are_solved_in_their_measured_passes() {
    let etas = [
        -f64::MAX,
        -1.7e308,
        -1e300,
        -1e200,
        -1e101,
        -1e8,
        -1.0,
        -1e-300,
        0.0,
        1e-300,
        1e-100,
        1e-3,
        1.0,
        1e3,
        1e100,
        1e200,
        1e300,
    ];
    let cs = [
        1e-320, 1e-300, 1e-200, 1e-100, 1e-50, 1e-30, 1e-15, 1e-6, 1.0, 1e6, 1e50, 1e100, 1e200,
        1e300, 1e308,
    ];
    let ys = [
        1e-320, 1e-300, 1e-201, 1e-100, 1e-20, 1e-10, 0.3, 0.7, 1.0, 1e3, 1e100, 1e200, 1e250,
        1e300,
    ];
    let mut got = [0u64; EXTREME.len()];
    let mut roots = [0u32; EXTREME.len()];
    let mut bad = Vec::new();
    for (i, v) in EXTREME.iter().enumerate() {
        let v = *v;
        let fam = v.family();
        let binomial = matches!(v, V::Binomial);
        for &eta in &etas {
            for &c in &cs {
                for &y in &ys {
                    if binomial && y >= 1.0 {
                        continue;
                    }
                    if faulty(v, eta, c, y) {
                        continue;
                    }
                    let Some(r) = exact_step_root(&fam, eta, c, y, mean_of(&fam, eta)) else {
                        continue;
                    };
                    roots[i] += 1;
                    got[i] += u64::from(r.passes);
                    // Every root against the equation: two evaluations at
                    // 2,400 bits each.
                    // Where the equation's terms cancel to nothing (`c` equal
                    // to `η`, or `α η` to 1) or underflow (`c y` below the
                    // least normal double) no solver at double precision has
                    // the root, so those are held by their passes alone.
                    let lost = (c - eta).abs() <= 1e-12 * c
                        || c * y < 1e-290
                        || matches!(v, V::NegBin(a) if (a * eta - 1.0).abs() < 1e-9);
                    if !lost && !brackets_the_root(v, r.u, eta, c, y) {
                        bad.push(format!("{v:?} η {eta:e} c {c:e} y {y:e}: {:e}", r.u));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} roots off: {:?}", bad.len(), bad);
    for i in 0..EXTREME.len() {
        assert!(
            got[i] <= EXTREME_PASSES[i] && roots[i] >= EXTREME_ROOTS[i],
            "{:?}: {} passes over {} roots; measured {got:?} and {roots:?}",
            EXTREME[i],
            got[i],
            roots[i]
        );
    }
}

const EXTREME: [V; 6] = [
    V::Gamma,
    V::NegBin(1.0),
    V::NegBin(1e200),
    V::NegBin(1e-200),
    V::InvGauss,
    V::Binomial,
];
const EXTREME_PASSES: [u64; EXTREME.len()] = [13356, 10391, 11366, 9793, 13260, 11915];
const EXTREME_ROOTS: [u32; EXTREME.len()] = [3507, 3121, 3054, 3117, 3566, 1280];

/// Whether no solver at double precision can hold the root: `c` against `η`
/// cancelling to nothing, `α η` against 1, or a product `c y` below the least
/// normal double.
fn lost(v: V, eta: f64, c: f64, y: f64) -> bool {
    (c - eta).abs() <= 1e-12 * c
        || c * y < 1e-290
        || matches!(v, V::NegBin(a) if (a * eta - 1.0).abs() < 1e-9)
}

/// Whether the row is in the region where the negative binomial identity step
/// takes the worse of two minima (its deviance cancels from `alpha y` about
/// 1e14, and at an `alpha` that large), so that no test holds which root comes back there.
fn faulty(v: V, eta: f64, c: f64, y: f64) -> bool {
    matches!(v, V::NegBin(a) if a >= 1e14 || a * y >= 1e14)
        && eta.is_finite()
        && v.minima(eta, c, y, eta.max(y)).len() > 1
}

/// The grid the rescaled solvers are run on.
fn rescaled_grid() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let etas = vec![
        -f64::MAX,
        -1.7e308,
        -1.7e307,
        -1e300,
        -1e200,
        -1e101,
        -1e8,
        -1e3,
        -10.0,
        -2.0,
        -1.0,
        -1e-100,
        -1e-300,
        0.0,
        1e-300,
        1e-100,
        1e-9,
        1e-3,
        0.3,
        1.0,
        1.5,
        10.0,
        1e3,
        1e8,
        1e100,
        1e200,
        1e300,
    ];
    let cs = vec![
        1e-320,
        1e-300,
        1e-200,
        1e-100,
        1e-90,
        1e-30,
        1e-15,
        1e-6,
        0.5,
        1.0,
        10.0,
        1e6,
        1e50,
        1e100,
        1e200,
        1e300,
        1e308,
        f64::MAX,
    ];
    let ys = vec![
        5e-324,
        1e-320,
        1e-300,
        1e-201,
        1e-100,
        1e-20,
        1e-3,
        0.3,
        1.0,
        4.0,
        10.0,
        1e3,
        1e9,
        1e50,
        1e100,
        1e200,
        1e300,
        f64::MAX,
    ];
    (etas, cs, ys)
}

/// **The rescaled rising solvers find the root in the passes measured**: on
/// rows with `η < y` across the doubles, those `c` and `y` whose scaled
/// coefficients would underflow or overflow included, every root brackets its
/// equation's sign change at 2,400 bits, as many rows have a root as when
/// measured (2026-12-24), and each family's passes stay within its total.
#[test]
fn the_rescaled_rising_solvers_find_their_roots() {
    type Solve = fn(f64, f64, f64) -> Option<Root>;
    let (etas, cs, ys) = rescaled_grid();
    let solvers: [(V, Solve); 6] = [
        (V::Gamma, gamma_monotone_rescaled),
        (V::InvGauss, ig_monotone_rescaled),
        (V::NegBin(1.0), |e, c, y| nb_monotone_rescaled(1.0, e, c, y)),
        (V::NegBin(1e-8), |e, c, y| {
            nb_monotone_rescaled(1e-8, e, c, y)
        }),
        (V::NegBin(1e8), |e, c, y| nb_monotone_rescaled(1e8, e, c, y)),
        (V::NegBin(1e300), |e, c, y| {
            nb_monotone_rescaled(1e300, e, c, y)
        }),
    ];
    let mut got = [(0u32, 0u64); 6];
    let mut bad = Vec::new();
    for (i, &(v, solve)) in solvers.iter().enumerate() {
        for &eta in &etas {
            for &c in &cs {
                for &y in ys.iter().filter(|&&y| y > eta) {
                    let Some(r) = solve(eta, c, y) else { continue };
                    // Under the identity link the mean is `η` itself.
                    assert!(
                        r.mu == r.u,
                        "{v:?} η {eta:e} c {c:e} y {y:e}: {:e} {:e}",
                        r.u,
                        r.mu
                    );
                    got[i].0 += 1;
                    got[i].1 += u64::from(r.passes);
                    if !lost(v, eta, c, y) && !brackets_the_root(v, r.u, eta, c, y) {
                        bad.push(format!("{v:?} η {eta:e} c {c:e} y {y:e}: {:e}", r.u));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} roots off: {:?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
    for (i, &(v, _)) in solvers.iter().enumerate() {
        assert!(
            got[i].0 >= RISING[i].0 && got[i].1 <= RISING[i].1,
            "{v:?}: measured {got:?}"
        );
    }
}

/// Roots and passes of the rescaled rising solvers, in the order of the test.
/// The passes are 1% over the count measured (2026-12-24): the solvers bracket
/// through `cbrt`, whose last bit differs between platforms.
const RISING: [(u32, u64); 6] = [
    (6298, 30841),
    (6408, 31193),
    (5515, 24524),
    (5515, 23986),
    (5515, 24416),
    (5515, 26531),
];

/// **The inverse Gaussian's lower branch is solved on `[y, u_hi]`**, `u_hi`
/// below `η/2`: `(y, 0)` where the bracket is empty or the cubic ratio
/// overflows, none where the equation is still negative at `u_hi`, and
/// otherwise its sign change, in the passes measured (2026-12-24).
#[test]
fn the_inverse_gaussian_lower_branch_stays_below_its_bound() {
    let (etas, cs, ys) = rescaled_grid();
    let (mut roots, mut none, mut at_y, mut passes) = (0u32, 0u32, 0u32, 0u64);
    let mut bad = Vec::new();
    for &eta in etas.iter().filter(|&&e| e > 0.0) {
        for &c in &cs {
            for &y in &ys {
                for u_hi in [1e-200, 1e-100, 0.05, 1.0, 10.0, 1e100] {
                    if !(u_hi < 0.5 * eta && y < eta) {
                        continue;
                    }
                    let Some((u, p)) = ig_lower_rescaled(eta, c, y, u_hi) else {
                        none += 1;
                        // Negative at `u_hi`: the root is past it.
                        assert!(
                            lost(V::InvGauss, eta, c, y)
                                || !brackets_the_root(V::InvGauss, u_hi, eta, c, y),
                            "η {eta:e} c {c:e} y {y:e} u_hi {u_hi:e}"
                        );
                        continue;
                    };
                    passes += u64::from(p);
                    if p == 0 && u == y {
                        at_y += 1;
                        continue;
                    }
                    roots += 1;
                    assert!(u >= y && u <= u_hi, "η {eta:e} c {c:e} y {y:e}: {u:e}");
                    // `η u²` against `c` cancels as `η` against `c` does.
                    if !lost(V::InvGauss, eta, c, y)
                        && (c - eta * u * u).abs() > 1e-10 * c
                        && !brackets_the_root(V::InvGauss, u, eta, c, y)
                    {
                        bad.push(format!("η {eta:e} c {c:e} y {y:e} u_hi {u_hi:e}: {u:e}"));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} roots off: {:?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
    assert_eq!(
        (roots, none, at_y),
        LOWER,
        "roots, none and y; passes {passes}"
    );
    assert!(passes <= LOWER_PASSES, "{passes}");
}

const LOWER: (u32, u32, u32) = (412, 2663, 6123);
const LOWER_PASSES: u64 = 800;

/// **Rows the rescaled solvers treat apart**: a root below the least positive
/// double has none, a scaled weight that rounds to infinity is solved at `y` in
/// no pass, and the lower branch takes the passes measured on rows within its
/// bound `u_hi < η/2` (2026-12-24), where a derivative off by a factor costs
/// ten times as many.
#[test]
fn rescaled_rows_at_the_edges_of_the_doubles() {
    // The closed-form lower bound of the Gamma's bracket, `η <= 0`, is a
    // quarter of the root's scale: a worse one costs a pass on these.
    for (eta, c, y, most) in [
        (-2.0, 1.0, 4.0, 5),
        (-2.0, 1.0, 10.0, 5),
        (-1e3, 1.0, 1e9, 6),
    ] {
        let r = gamma_monotone_rescaled(eta, c, y).expect("a root");
        assert!(
            brackets_the_root(V::Gamma, r.u, eta, c, y),
            "{eta}: {}",
            r.u
        );
        assert!(r.passes <= most, "{eta} {c} {y}: {}", r.passes);
    }
    // The root is near `√(c y / −η)`, 5e-328: below every positive double.
    assert!(gamma_monotone_rescaled(-1e8, 5e-324, 5e-324).is_none());
    // `c` over `(−η) s`, or over `(−η) α s`, rounds to infinity where `c y` over
    // one power of `s` more does not, or the other way round.
    let solved_at_y = |r: Option<Root>, y: f64| {
        let r = r.expect("a root");
        assert_eq!((r.u, r.passes), (y, 0));
    };
    let y = 8.098_510_160_219_619e-195;
    solved_at_y(
        gamma_monotone_rescaled(-1.844_736_280_968_113_8e107, 2.685_684_424_762_239e221, y),
        y,
    );
    let y = 5.057_605_244_284_585e-265;
    solved_at_y(
        gamma_monotone_rescaled(-5.715_058_958_802_802_6e107, 5.196_144_307_915_899e151, y),
        y,
    );
    let y = 3.414_166_674_843_953e-282;
    solved_at_y(
        nb_monotone_rescaled(
            5.184_044_758_875_809e26,
            -8.839_296_715_311_733e-14,
            1.589_034_302_212_692e295,
            y,
        ),
        y,
    );
    let y = 9.604_308_447_003_244e-272;
    solved_at_y(
        nb_monotone_rescaled(
            8_519_489_903_165_045.0,
            -1.824_263_086_645_662_3e-16,
            3.279_465_227_045_645e292,
            y,
        ),
        y,
    );
    solved_at_y(ig_monotone_rescaled(-1e200, f64::MAX, 1e-100), 1e-100);
    for (eta, c, y, u_hi, most) in [
        (5.0, 1e3, 0.5, 1.0, 3),
        (1e3, 1e6, 4.0, 10.0, 5),
        (5.0, 6.0, 0.3, 1.0, 5),
        (5.0, 15.0, 0.7, 1.0, 5),
        (5.0, 6.0, 0.2, 1.0, 5),
        (12.0, 15.0, 0.2, 1.0, 5),
        (10.0, 25.0, 0.5, 1.0, 6),
        (12.0, 25.0, 0.5, 1.0, 7),
        (10.0, 40.0, 0.7, 1.0, 7),
        (12.0, 40.0, 0.7, 1.0, 5),
        (3.0, 6.0, 0.5, 1.0, 6),
        (1e300, 1e308, 0.99, 1.0, 3),
        (1e3, 1e6, 0.99, 1.0, 4),
    ] {
        let (u, passes) = ig_lower_rescaled(eta, c, y, u_hi).expect("a root");
        assert!(
            brackets_the_root(V::InvGauss, u, eta, c, y),
            "{eta} {c} {y}: {u}"
        );
        assert!(passes <= most, "{eta} {c} {y}: {passes}");
    }
}

/// **A binomial identity row whose `c` and `η` overflow their sum is seeded
/// from the scaled form**: the closed-form lower bound of the bracket keeps the
/// passes at those measured (2026-12-24); a seed off its formula costs two to
/// eight more.
#[test]
fn a_binomial_row_past_the_doubles_is_seeded_from_its_scaled_form() {
    let fam = fam_of(GlmFamily::Binomial, GlmLink::Identity, 0.0);
    for (eta, c, y, most) in [
        (f64::MAX, 1e308, 0.7, 52),
        (f64::MAX, 1e307, 0.9, 48),
        (f64::MAX, 1e307, 0.45, 49),
        (f64::MAX, 1e295, 0.45, 51),
        (-1.7e308, f64::MAX, 1e-300, 49),
    ] {
        let r = solve(&fam, eta, c, y).expect("a root");
        assert!(
            brackets_the_root(V::Binomial, r.u, eta, c, y),
            "{eta} {c} {y}: {}",
            r.u
        );
        assert!(r.passes <= most, "{eta} {c} {y}: {}", r.passes);
    }
}

/// `u − η + c (y − u^(−m))` at `u (1 ∓ 1e-9)` changes sign: the root of the
/// inverse or power link's step, to the accuracy its own rounding allows.
fn roots_the_power_step(u: f64, eta: f64, c: f64, y: f64, m: f64) -> bool {
    let f = |u: f64| u - eta + c * (y - u.powf(-m));
    f(u * (1.0 - 1e-9)) <= 0.0 && f(u * (1.0 + 1e-9)) >= 0.0
}

/// **The power step's Newton runs from the better of two starts, in the better
/// of two variables**: each row's root, and the passes measured (2026-12-24),
/// where a start off its formula or the wrong variable costs one to three
/// more.
#[test]
fn the_power_step_takes_the_passes_measured() {
    for (eta, c, y, m, most) in [
        (5.0, 12.0, 0.1, 2.0, 4),
        (-1e3, 5e5, 1e-10, 0.5, 5),
        (-1.0, 2.0, 1.0, 2.0, 3),
        (1.0, 1.0, 0.0, 1.000_001, 5),
        (1.0, 0.5, 0.0, 1.000_001, 4),
    ] {
        let r = prox_root(eta, c, y, m).expect("a root");
        assert!(
            roots_the_power_step(r.u, eta, c, y, m),
            "{eta} {c} {y} {m}: {}",
            r.u
        );
        assert!(
            r.passes >= 1 && r.passes <= most,
            "{eta} {c} {y} {m}: {}",
            r.passes
        );
    }
    // The other variable, `μ`, counts its passes too.
    let r = prox_root(0.0, 1e3, 0.0, 2.0).expect("a root");
    assert!(roots_the_power_step(r.u, 0.0, 1e3, 0.0, 2.0), "{}", r.u);
    assert!(r.passes >= 1, "{}", r.passes);
}

/// **No step runs past [`PROX_PASSES`]**: rows far from their start, in the
/// `u` variable (`m` = 0.001, a power of 1,001) and in `μ` (`m` = 250, a power
/// of 1.004, at a weight of 1e-75), take the cap or less. The roots are not
/// held here: a row at the cap has not converged.
#[test]
fn a_power_step_takes_no_more_passes_than_the_cap() {
    for (eta, c, y, m) in [(-10.0, 10.0, 0.0, 0.001), (0.5, 1e-75, 0.0, 250.0)] {
        if let Some(r) = prox_root(eta, c, y, m) {
            assert!(r.passes <= PROX_PASSES, "{eta} {c} {y} {m}: {}", r.passes);
        }
    }
}

/// **A root whose mean underflows to 0 is no root**: at `u` = 1e200 under
/// `m` = 2 the mean `u^(−2)` is below every positive double.
#[test]
fn a_power_step_with_no_positive_mean_is_none() {
    assert!(prox_root(1e200, 1.0, 0.0, 2.0).is_none());
}

/// **The global minimum is picked among the candidates that are positive and
/// finite**, the first of a tie, and compared scaled where a value overflows:
/// `Φ(u) = ½ (u − η)² + ½ c d(y, u)`, so a candidate that is no root is never
/// picked, the order of two equal ones decides, and a value the scaled form
/// would round to 0 still decides between two.
#[test]
fn the_global_minimum_is_picked_among_the_valid_candidates() {
    let ig = fam_of(GlmFamily::Tweedie, GlmLink::Identity, 3.0);
    let gamma = fam_of(GlmFamily::Gamma, GlmLink::Identity, 0.0);
    let nb = fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0);
    let pick = |fam: &Family, eta, c, y, cands: &[(f64, u32)]| {
        pick_global_min(fam, eta, c, y, cands).map(|r| (r.u, r.passes))
    };
    // Not a candidate: below 0, 0, or not finite, though `Φ` there may be the
    // least.
    for bad in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let cands = [(bad, 1), (2.0, 3)];
        assert_eq!(pick(&ig, -1.0, 1e-3, 1.0, &cands), Some((2.0, 3)), "{bad}");
    }
    assert_eq!(pick(&ig, 1.0, 1.0, 1.0, &[(-1.0, 1), (0.0, 1)]), None);
    // Where raw values overflow, the scaled comparison skips them too.
    for cands in [[(-1e200, 0), (1.0, 5)], [(0.0, 0), (1.0, 5)]] {
        assert_eq!(pick(&ig, -1e200, 1.0, 1.0, &cands), Some((1.0, 5)));
        assert_eq!(pick(&nb, -1e200, 1.0, 1e308, &cands), Some((1.0, 5)));
    }
    // Two equal values: the first stands.
    assert_eq!(
        pick(&ig, 1.0, 1.0, 1.0, &[(2.0, 7), (2.0, 9)]),
        Some((2.0, 7))
    );
    // `u` = 1.0000001 is the minimum, though scaled by `max(|η|, y)` = 1e200
    // both values round to 0.
    assert_eq!(
        pick(&ig, 1.0, 1e-300, 1e200, &[(2.0, 1), (1.000_000_1, 2)]),
        Some((1.000_000_1, 2))
    );
    // `η` = 0, `y` = 1e160: at `u_a` = 1e-10 (and 1) `Φ / y²` is 0.1, at
    // `u_b` = y/2 it is 0.125, and the raw values overflow.
    let y = 1e160;
    for (fam, c, a) in [(&ig, 2e139, 1e-10), (&gamma, 1e159, 1.0)] {
        for cands in [[(a, 1), (0.5 * y, 2)], [(0.5 * y, 2), (a, 1)]] {
            assert_eq!(
                pick(fam, 0.0, c, y, &cands),
                Some((a, 1)),
                "{fam:?} {cands:?}"
            );
        }
    }
}

/// **The unit deviance of the non-convex identity families is the families'
/// deviance**, `2 (y ln(y/μ) − (y + 1/α) ln((1 + α y)/(1 + α μ)))` for the
/// negative binomial and `(y − μ)² / (y μ²)` for the inverse Gaussian,
/// computed at 320 bits: to the rounding of its terms, across the doubles,
/// where `y/μ`, `α y` and `α μ` overflow or underflow. Where the negative
/// binomial's two terms all but cancel (`μ` by `y`, or a tiny `α`) that rounding
/// is far past the value, which can come out negative.
#[test]
fn the_unit_deviance_matches_its_definition_across_the_doubles() {
    let values = [
        0.0,
        1e-308,
        1e-300,
        1e-10,
        0.5,
        1.0,
        1.000_000_000_1,
        3.0,
        1e10,
        1e300,
    ];
    let mut bad = Vec::new();
    let to_f64 = |x: F| x.to_f64().value();
    for &y in &values {
        for &mu in values.iter().filter(|&&m| m > 0.0) {
            if y > 0.0 {
                let ig = fam_of(GlmFamily::Tweedie, GlmLink::Identity, 3.0);
                let got = prox_unit_deviance(&ig, y, mu);
                let want = to_f64(V::InvGauss.deviance(y, mu));
                // `μ d` is the one product taken: past the doubles it is `∞`,
                // which [`pick_global_min`] reads as a value to scale.
                let close = if want * mu.max(1.0) > f64::MAX / 2.0 {
                    got >= want
                } else if want > 1e-290 {
                    (got - want).abs() <= 1e-12 * want
                } else {
                    got.abs() <= 1e-290
                };
                if !close {
                    bad.push(format!("IG y {y:e} mu {mu:e}: {got:e} want {want:e}"));
                }
            }
            for a in [1e-12, 0.5, 1.0, 1e10, 1e300] {
                let v = V::NegBin(a);
                let nb = fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, a);
                let got = prox_unit_deviance(&nb, y, mu);
                let want = to_f64(v.deviance(y, mu));
                // The size of the two terms, whose difference the value is, and
                // what `ln` of a number near 1 loses.
                let (by, bm, ba) = (big(y), big(mu), big(a));
                let first = if y == 0.0 {
                    0.0
                } else {
                    to_f64(&by * (&by / &bm).ln()).abs()
                };
                let scaled = (big(1.0) + &ba * &by) / (big(1.0) + &ba * &bm);
                let second = to_f64((&by + big(1.0) / &ba) * scaled.ln()).abs();
                let tol =
                    2.0 * (8.0 * f64::EPSILON * (y + (y + 1.0 / a)) + 1e-13 * (first + second));
                let close = if want.is_finite() {
                    (got - want).abs() <= tol
                } else {
                    got == want
                };
                if !close {
                    bad.push(format!(
                        "NB a {a:e} y {y:e} mu {mu:e}: {got:e} want {want:e}"
                    ));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} off: {:?}",
        bad.len(),
        &bad[..bad.len().min(12)]
    );
}

/// **A negative-binomial zero count takes the damped step where the interior
/// minimum does not beat 0**, by however little: here `Φ(u₂)` is `5.1e-16`
/// above `Φ(0⁺)`, and the two sides round apart. A row on which the exact
/// `ln(1 + u₂)` and `(1 + η)²` are both near a double, so every `ln` rounds
/// them alike.
#[test]
fn a_zero_count_whose_interior_minimum_just_loses_takes_the_damped_step() {
    let (eta, c) = (2.6673220833819444, 3.1486292961961824);
    let nb = fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0);
    let got = solve(&nb, eta, c, 0.0).expect("a step");
    let want = eta / (1.0 + c / (eta * (1.0 + eta)));
    assert!(close(got.u, want, 1e-12), "{} against {want}", got.u);
}

/// **A negative-binomial target as small as a double can be is its own root**
/// under a step weight that swamps the row: the root is `y (1 + 7.5e-21)`,
/// `y` in doubles, though `y / η` rounds to 0.
#[test]
fn a_zero_distance_root_at_the_smallest_target_is_the_target() {
    let tiny = f64::from_bits(1);
    let nb = fam_of(GlmFamily::NegativeBinomial, GlmLink::Identity, 1.0);
    let got = solve(&nb, 3.0, 4e20, tiny).expect("a root");
    assert_eq!(got.u, tiny);
}
