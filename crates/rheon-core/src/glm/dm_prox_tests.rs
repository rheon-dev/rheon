//! The rescaled and edge branches of `prox.rs`'s solvers and of its deviance,
//! against their definitions in high-precision floats, which share no arithmetic
//! with the code: the roots by bisection on the doubles with the sign of each
//! equation read in 320 bits, the deviance in 2,000.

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

/// The smallest double `u` in `(lo, hi]` with `g(u)`, where `!g(lo)` and
/// `g(hi)`: bisection on the doubles themselves, `lo` and `hi` positive.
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

fn close(got: f64, want: f64, rel: f64) -> bool {
    got == want || (got - want).abs() <= rel * want.abs()
}

fn sqrt_fam() -> Family {
    Family {
        family: GlmFamily::Poisson,
        link: GlmLink::Sqrt,
        power: 0.0,
    }
}

/// The positive root of `(1 + 2c) u² − η u − 2 c y = 0`, to the doubles.
fn sqrt_root(eta: f64, c: f64, y: f64) -> f64 {
    let a = big(1.0) + big(2.0) * big(c);
    let g = |u: f64| (&a * big(u) - big(eta)) * big(u) - big(2.0) * big(c) * big(y) >= big(0.0);
    crossing(g, f64::from_bits(1), f64::MAX)
}

/// **The Poisson's square-root root is the quadratic's past the doubles of its
/// products**, `8 (1 + 2c) c y` or `4 c y` overflowing: there the equation is
/// divided through by `1 + 2c`, for `η` of either sign and at 0, and the mean
/// stays `u²`, none where `u²` is past the doubles. Below the overflow the plain
/// form answers, down to a weight whose `4 / c` is past them.
#[test]
fn the_square_root_link_solves_its_quadratic_past_the_products_overflow() {
    let fam = sqrt_fam();
    let huge = [
        (1.0, 1e307),
        (1e10, 1e290),
        (1e200, 1e150),
        (0.5, f64::MAX),
        (7.0, 1e306),
    ];
    for (c, y) in huge {
        for eta in [0.0, 1.0, -1.0, 1e150, -1e150, 1e300, -1e300, 3e154, -3e154] {
            let what = format!("η {eta} c {c} y {y}");
            let want = sqrt_root(eta, c, y);
            let r = poisson_sqrt_root(eta, c, y);
            // A mean `u²` past the doubles has no root to report.
            if !(want * want).is_finite() {
                assert!(r.is_none(), "{what}: {r:?}");
                continue;
            }
            let r = r.unwrap_or_else(|| panic!("{what}: no root, {want:e} is one"));
            assert!(
                close(r.u, want, 16.0 * f64::EPSILON),
                "{what}: {} against {want}",
                r.u
            );
            assert_eq!((r.mu, r.passes), (r.u * r.u, 0), "{what}");
        }
    }
    // The plain form's own domain, where `4 / c` overflows but `8 (1 + 2c) c y`
    // does not: the root of a large `η` is `η / (1 + 2c)`, and dividing by `c`
    // there, `η / c`, would overflow and lose it.
    let (eta, c, y) = (1e10, 1e-300, 1e10);
    let r = solve_sqrt(&fam, eta, c, y).expect("the root of a large η");
    let want = sqrt_root(eta, c, y);
    assert!(
        close(r.u, want, 16.0 * f64::EPSILON),
        "{} against {want}",
        r.u
    );
}

fn solve_sqrt(fam: &Family, eta: f64, c: f64, y: f64) -> Option<Root> {
    exact_step_root(fam, eta, c, y, None)
}

fn nb_fam(alpha: f64) -> Family {
    Family {
        family: GlmFamily::NegativeBinomial,
        link: GlmLink::Identity,
        power: alpha,
    }
}

/// `d(y, μ) = 2 (y ln(y/μ) − (y + 1/α) ln((1 + α y)/(1 + α μ)))`, `y > 0`, in
/// enough bits for the cancellation of terms of `1e8` down to `1e-300`.
fn nb_deviance(alpha: f64, y: f64, mu: f64) -> f64 {
    let wide = |x: f64| {
        F::try_from(x)
            .expect("finite")
            .with_precision(2_000)
            .value()
    };
    let (a, y, mu) = (wide(alpha), wide(y), wide(mu));
    let one = wide(1.0);
    let lead = &y * (&y / &mu).ln();
    let ratio = (&one + &a * &y) / (&one + &a * &mu);
    let second = (&y + &one / &a) * ratio.ln();
    (wide(2.0) * (lead - second)).to_f64().value()
}

/// **The negative binomial's deviance keeps its digits where `α y` and `α μ`
/// are past 1**: it is near 0 beside its terms where `y` is near `μ`, so it takes
/// `ln(y/μ)` as `ln(1 + (y−μ)/μ)` within half of `μ`, which loses nothing near
/// `μ` but loses the digits of `y` far below it, and as `ln(y/μ)` past it.
///
/// Left out, as they lose digits at magnitudes no target has: a `y/μ` that is
/// subnormal, whose `ln` has only the digits the subnormal holds (α 1e25,
/// y 1e-15, μ 1e307 reads 1.480889e-22 for 1.480865e-22), and an `α y` past the
/// doubles with `α μ` past them, where `(μ−y)/μ/(α y)` is 0 (α 2.3e26,
/// y 1.4e298, μ 9e287 reads −2.05e-25 for 1.34e-16). No row here is of either
/// kind: both are a task of their own, and the code is left as it is.
#[test]
fn the_negative_binomial_deviance_holds_near_the_mean_and_far_below_it() {
    // `y` near `μ`: a `μ` of 1e10, where the two logs part by the whole of `d`.
    let near = [
        (1.0, 1e10 * (1.0 + 1e-8), 1e10),
        (1.0, 1e10 * (1.0 - 1e-8), 1e10),
        (1.0, 1e10 * (1.0 + 3e-8), 1e10),
        (2.0, 1e8 * (1.0 + 1e-7), 1e8),
    ];
    for (alpha, y, mu) in near {
        let got = prox_unit_deviance(&nb_fam(alpha), y, mu);
        let want = nb_deviance(alpha, y, mu);
        assert!(
            close(got, want, 1e-6),
            "α {alpha} y {y} μ {mu}: {got:e} against {want:e}"
        );
    }
    // `y` far below `μ`, `y/μ` under 1e-8, where `(y − μ)/μ` rounds `y` away.
    for (alpha, y, mu) in [(1e10, 1e-9, 0.5), (1e10, 3e-10, 0.7)] {
        let got = prox_unit_deviance(&nb_fam(alpha), y, mu);
        let want = nb_deviance(alpha, y, mu);
        assert!(
            close(got, want, 1e-13),
            "α {alpha} y {y} μ {mu}: {got:e} against {want:e}"
        );
    }
    // A `y/μ` under half the least double is 0: `ln y − ln μ` then.
    for (alpha, y, mu) in [(1e30, 1e-20, 1e308), (1e25, 1e-18, 1e307)] {
        let got = prox_unit_deviance(&nb_fam(alpha), y, mu);
        let want = nb_deviance(alpha, y, mu);
        assert!(
            close(got, want, 1e-13),
            "α {alpha} y {y} μ {mu}: {got:e} against {want:e}"
        );
    }
    // An `α μ` past the doubles with `α y` within them: `t = (μ−y)/(y(1+αμ))`
    // is read as `(μ−y)/μ/(αy)`, and `y ln(1+t)` is of the size of `ln(y/μ)/α`.
    let (alpha, y, mu) = (1e300, 1.7e8, 3e8);
    let got = prox_unit_deviance(&nb_fam(alpha), y, mu);
    let want = nb_deviance(alpha, y, mu);
    assert!(
        close(got, want, 1e-12),
        "α {alpha} y {y} μ {mu}: {got:e} against {want:e}"
    );
}

/// The lesser root of `α η u² − b u + c y = 0`, to the doubles, or `None`
/// where it has no real root.
fn lesser_root(alpha: f64, eta: f64, c: f64, b: f64, y: f64) -> Option<f64> {
    let (a, q) = (big(alpha) * big(eta), big(c) * big(y));
    if big(b) * big(b) < big(4.0) * &a * &q {
        return None;
    }
    // Positive at 0 and not positive at the vertex `b / (2 α η)`, whose first
    // crossing is the lesser root.
    let vertex = (big(b) / (big(2.0) * &a)).to_f64().value();
    let g = |u: f64| (&a * big(u) - big(b)) * big(u) + &q <= big(0.0);
    Some(if g(vertex) {
        crossing(g, f64::from_bits(1), vertex)
    } else {
        vertex
    })
}

/// **The root far below `η` is the lesser root of `α η u² − (c − η₁) u + c y
/// = 0`**, and none where `η` or `c − η₁` is not positive, or the quadratic has
/// no real root; at the one double root it is that root.
#[test]
fn the_root_far_below_is_the_lesser_root_of_its_quadratic() {
    for (alpha, eta, c, b, y) in [
        (1.0, 1e3, 1e3, 1e3, 1e-300),
        (1.0, 4.0, 2.0, 2.0, 1e-10),
        (0.5, 3.0, 7.0, 4.0, 0.25),
        (2.0, 1.0, 1.0, 3.0, 0.5),
        (10.0, 5.0, 200.0, 195.0, 1e-200),
        (1.0, 0.75, 0.3, 1.5, 1.2),
    ] {
        let what = format!("α {alpha} η {eta} c {c} b {b} y {y}");
        let want = lesser_root(alpha, eta, c, b, y).expect("a real root");
        let got = far_below_root(alpha, eta, c, b, y).unwrap_or_else(|| panic!("{what}"));
        assert!(
            close(got, want, 8.0 * f64::EPSILON),
            "{what}: {got:e} against {want:e}"
        );
    }
    // The double root, `b² = 4 α η c y`: `b / (2 α η)`.
    assert_eq!(far_below_root(1.0, 1.0, 1.0, 2.0, 1.0), Some(1.0));
    // No real root.
    assert!(lesser_root(1.0, 1.0, 1.0, 1.0, 1.0).is_none());
    assert_eq!(far_below_root(1.0, 1.0, 1.0, 1.0, 1.0), None);
    // An `η` or `c − η₁` not above 0: no crossing below `η`, at a `y` of 0 too.
    for (eta, b) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (-1.0, -1.0),
    ] {
        for y in [1e-3, 0.0] {
            let got = far_below_root(1.0, eta, 1.0, b, y);
            assert_eq!(got, None, "η {eta} b {b} y {y}");
        }
    }
}

/// **`y / s` is lost in the scale where it is under `10^16` of the least normal
/// double**, 0 included: there `t = u / s` has too few digits for a crossing
/// beside it. The floor here is the code's own expression, so this holds the
/// constant and the strict `<`, and no behaviour of a root.
#[test]
fn a_target_is_lost_in_scale_below_its_floor_alone() {
    let floor = f64::MIN_POSITIVE * 1e16;
    for yh in [0.0, f64::MIN_POSITIVE, 1e-300, floor.next_down()] {
        assert!(lost_in_scale(yh), "{yh:e}");
    }
    for yh in [floor, floor.next_up(), 1e-200, 1.0, 1e10] {
        assert!(!lost_in_scale(yh), "{yh:e}");
    }
}
