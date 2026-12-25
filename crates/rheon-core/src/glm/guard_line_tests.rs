//! The guard's root where its safeguards carry it, and when a row's target
//! asks for it at all.

use super::*;

/// `h(δ) = δ − wq e^((1−p)u) (y − e^u)`, `u = η + δ`, whose one root in
/// `(0, ln y − η]` the guard solves.
fn h_of(d: f64, eta: f64, wq: f64, ln_y: f64, p: f64) -> f64 {
    let u = eta + d;
    d + wq * (ln_y + (1.0 - p) * u).exp() * (u - ln_y).exp_m1()
}

/// The root of [`h_of`] by bisection to the doubles' rounding. It reads the
/// same `h` in doubles as the guard does, so it checks where the search ends,
/// not `h`: where `h` itself rounds (a power near 1), both sit off the exact
/// root together.
fn bisect(eta: f64, wq: f64, ln_y: f64, p: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, ln_y - eta);
    loop {
        let mid = lo + 0.5 * (hi - lo);
        if !(mid > lo && mid < hi) {
            return mid;
        }
        if h_of(mid, eta, wq, ln_y, p) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
}

/// Inputs on which a pass of Newton's leaves the bracket, so that the false
/// position and the midpoint decide how the root is reached: the root is the
/// bisection's, to the rounding, in no more passes than these. Each bound is
/// above the count taken, which moves by a pass or a few with the last bit of
/// the platform's `exp` and `ln`.
#[test]
fn the_guards_safeguards_reach_the_root_in_their_passes() {
    for (p, eta, ln_y, wq, most) in [
        (
            8.0,
            3.908637104433339,
            10.682263318843692,
            242659112.27973652,
            14,
        ),
        (
            4.0,
            4.62616738415781,
            4.62616738415881,
            590.1715370612559,
            10,
        ),
        (
            1.05,
            -0.8287232873458876,
            692.2141832728234,
            7.363961663672608e-300,
            23,
        ),
        // A pass or a false position that lands on an end of the bracket is
        // not taken.
        (
            2.5,
            16.885196849638362,
            19.16028907418161,
            8.168742622976445,
            13,
        ),
        (
            500.0,
            0.9422855292361518,
            581.4964979385473,
            1.5894477141004647e-11,
            30,
        ),
        (
            500.0,
            -1.2294879671742152,
            276.9278265504662,
            0.6270738526200502,
            18,
        ),
    ] {
        let (d, passes) = guard_root(eta, wq, p, ln_y);
        let want = bisect(eta, wq, ln_y, p);
        assert!(passes <= most, "p {p}: {passes} passes");
        assert!(
            (d - want).abs() <= 1e-14 * (1.0 + want.abs()),
            "p {p}: {d} against {want}"
        );
    }
}

/// A row asks for the proximal step where its target is above its mean: at a
/// variance power up to 2 always, above 2 only where the step it takes would
/// carry `η` past `ln y`.
#[test]
fn a_guard_answers_where_the_step_passes_the_target() {
    let row = |mu: f64, y: f64, p: f64| Target {
        eta: f64::ln(mu),
        mu,
        y,
        w: 1.0,
        p,
    };
    let answers = |t: Target, step: f64| {
        let got = t.exact(step, 0.5, 0.0);
        if let Some(d) = got {
            assert!(d > 0.0 && d <= t.y.ln() - t.eta, "{t:?} {step}: {d}");
        }
        got.is_some()
    };
    // No target above the mean, none that is not a number.
    for y in [f64::NAN, 1.0, 0.5] {
        assert!(!answers(row(1.0, y, 1.5), 1.0), "{y}");
    }
    // Up to a power of 2, any step.
    for p in [1.0, 1.5, 2.0] {
        assert!(answers(row(1.0, 2.0, p), 0.1), "{p}");
    }
    // Above 2, one past `ln y` (ln 2 = 0.693): not short of `1 − μ/y`, nor
    // past it and still short of `ln y`, nor a step that is not a number.
    for (step, passes) in [(0.1, false), (0.6, false), (1.0, true), (f64::NAN, false)] {
        assert_eq!(answers(row(1.0, 2.0, 3.0), step), passes, "{step}");
    }
    // A mean below 1: the same, `1 − μ/y` being 0.5 again.
    assert!(answers(row(0.1, 0.2, 3.0), 0.8));
}

/// The passes taken, the evaluation at `δ = 0` counted: at least two where
/// there is a root to find, never past the cap, and the upper bound `−h(0)`
/// taken where it is below `ln y − η`, so that a penalty far above the
/// target's pull, which leaves the row's `η` where it is, is solved in two.
#[test]
fn the_guards_passes_are_counted_to_their_cap() {
    let (_, passes) = guard_root(0.0, 1.0, 1.5, 3.0);
    assert!(passes >= 2, "{passes}");
    // A root that takes every pass it is allowed, where the platform's `exp`
    // and `ln` round as they did when it was found, and no more on any.
    let (_, passes) = guard_root(
        13.106603343143746,
        3.901167561522469e61,
        50.0,
        523.4535166552712,
    );
    assert!(passes <= PROX_PASSES, "{passes}");
    let (d, passes) = guard_root(
        27.339572304317173,
        6.724794756701817e-141,
        500.0,
        33.30979546582307,
    );
    assert!(passes <= 2 && d == 0.0, "{passes}, {d}");
}
