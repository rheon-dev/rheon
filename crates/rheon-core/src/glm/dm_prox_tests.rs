//! The rescaled and edge branches of `prox.rs`'s closed-form and bracketed
//! solvers, against their definitions: the roots by bisection on the doubles
//! with the sign of each equation read in 320-bit floats, which shares no
//! arithmetic with the solvers.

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
