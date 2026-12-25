//! The fit's small parts at their definitions: the 3×3 inverse and the
//! finiteness of a row's likelihood.

// The checks index coordinates by position, as the formulas do.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::oracle;

/// `inv3` is the inverse, entry by entry (the oracle's LU), and refuses a
/// singular matrix and one whose determinant overflows.
#[test]
fn the_three_by_three_inverse_is_the_inverse() {
    let m: Mat = [[4.0, 1.3, -0.7], [1.3, 3.0, 0.4], [-0.7, 0.4, 2.5]];
    let got = inv3(&m).unwrap();
    let want = oracle::inverse(&m.concat());
    for i in 0..3 {
        for j in 0..3 {
            let (g, w) = (got[i][j], want[i * 3 + j]);
            assert!((g - w).abs() < 1e-14, "({i}, {j}): {g} {w}");
        }
    }
    let singular: Mat = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 1.0]];
    assert_eq!(inv3(&singular), None);
    let huge: Mat = [[1e200, 0.0, 0.0], [0.0, 1e200, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(inv3(&huge), None);
}

/// A row whose log likelihood or whose score is not finite is refused: a
/// location score past the doubles beside a finite log likelihood, and an
/// infinite log likelihood beside a finite score.
#[test]
fn a_likelihood_with_an_infinite_term_is_refused() {
    let theta = [0.0, -700.0, NU_MIN];
    let s = libm::exp(theta[1]);
    let y = s * 1e-16;
    let z = y / s;
    let [d_mu, ..] = scores(z, NU_MIN);
    assert!((d_mu / s).is_infinite() && log_density(z, NU_MIN).is_finite());
    assert_eq!(eval(y, &theta), None);
    // `ln s = ∞`: the log likelihood is `−∞`, the score at `z = 0` finite.
    assert_eq!(eval(1.0, &[1.0, f64::INFINITY, 2.0]), None);
}

/// A light-tailed sample's maximum runs to the shape's upper bound, the
/// uniform limit of the family and no fit of it: no start is taken there. A
/// normal sample of the same size starts.
#[test]
fn a_maximum_at_the_uniform_limit_is_no_start() {
    let n = 400;
    let uniform = |i: usize| ((i * 7919 % n) as f64 + 0.5) / n as f64 * 2.0 - 1.0;
    let normal = |i: usize| super::super::ppf(((i * 7919 % n) as f64 + 0.5) / n as f64, 2.0);
    for (rows, starts) in [
        (&uniform as &dyn Fn(usize) -> f64, false),
        (&normal as &dyn Fn(usize) -> f64, true),
    ] {
        let mut fit = GedFit::new();
        let mut started = false;
        for i in 0..n {
            started |= fit.try_start(rows(i), 1.0, n, None);
        }
        assert_eq!(started, starts);
        assert_eq!(fit.started(), starts);
    }
}

/// A step crosses a row's cusp where the shape is at most 1 and the row is
/// within the step's span of the location.
#[test]
fn a_step_crosses_the_cusp_within_its_span_at_a_shape_of_at_most_one() {
    let cusp = |nu: f64, step: f64| GedLikelihood.cusp(1.5, &[1.0, 0.0, nu], step);
    for step in [0.6, -0.6, 0.5] {
        assert!(cusp(0.9, step), "{step}");
        assert!(cusp(1.0, step), "{step}");
        assert!(!cusp(1.5, step), "{step}");
    }
    for step in [0.4, -0.4] {
        assert!(!cusp(0.9, step), "{step}");
    }
}

/// `P(y − h/2 ≤ Y ≤ y + h/2)` at `θ` by Simpson's rule over the density.
fn bin_probability(y: f64, theta: &[f64; 3], h: f64) -> f64 {
    let [loc, ln_s, nu] = *theta;
    let s = libm::exp(ln_s);
    let (a, b, n) = (y - 0.5 * h, y + 0.5 * h, 4_000);
    let d = (b - a) / n as f64;
    let f = |x: f64| libm::exp(log_density((x - loc) / s, nu) - ln_s);
    let inner: f64 = (1..n)
        .map(|i| if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + d * i as f64))
        .sum();
    (f(a) + inner + f(b)) * d / 3.0
}

/// A lattice row's log likelihood is the log of its interval's probability,
/// and its score that log's derivative, at a location away from 0.
#[test]
fn a_lattice_rows_likelihood_is_its_intervals_probability() {
    let h = 0.5;
    for theta in [[1.7, 0.2, 1.6], [-2.5, -0.4, 3.0]] {
        // Within two scales of the location: far out the crate's quadrature
        // of a bin is the coarser of the two.
        for y in [0.3, -1.1, 1.4].map(|dy| theta[0] + dy) {
            let (ll, score) = eval_lattice(y, &theta, h).unwrap();
            let want = libm::log(bin_probability(y, &theta, h));
            assert!((ll - want).abs() < 1e-7, "{theta:?} {y}: {ll} {want}");
            for k in 0..3 {
                let step = 1e-5;
                let (mut up, mut down) = (theta, theta);
                up[k] += step;
                down[k] -= step;
                let d = (libm::log(bin_probability(y, &up, h))
                    - libm::log(bin_probability(y, &down, h)))
                    / (2.0 * step);
                assert!(
                    (score[k] - d).abs() < 1e-5 * d.abs().max(1.0),
                    "{theta:?} {y} {k}: {} {d}",
                    score[k]
                );
            }
        }
    }
}

/// The lattice's information does not depend on where the location is.
#[test]
fn the_lattice_information_is_the_same_at_every_location() {
    for h in [1.0, 4.0, 10.0] {
        for nu in [0.8, 1.6, 4.0] {
            let at = |loc: f64| info_lattice(&[loc, 0.7, nu], h).unwrap();
            let (zero, far) = (at(0.0), at(17.25));
            for k in 0..6 {
                assert!(
                    (zero[k] - far[k]).abs() <= 1e-9 * zero[k].abs().max(1.0),
                    "{h} {nu} {k}: {zero:?} {far:?}"
                );
            }
        }
    }
}

/// The lattice start's first guess is the normal's shape at the sample's
/// scale, `s = sd √2` for the generalized error distribution at `ν = 2`, the
/// sd floored at a quarter of the step; no guess without a positive one. The
/// start pins the log scale.
#[test]
fn the_lattice_guess_is_the_normal_at_the_floored_sd() {
    let lik = GedLatticeLikelihood { h: 0.4 };
    for (sd, used) in [(3.0, 3.0), (0.01, 0.1)] {
        let got = lik.guess(1.5, sd).unwrap();
        let want = [1.5, libm::log(used * std::f64::consts::SQRT_2), 2.0];
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 1e-12, "{sd}: {got:?} {want:?}");
        }
    }
    for sd in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(lik.guess(1.5, sd), None, "{sd}");
    }
    assert_eq!(lik.pinned(&[0.0; 3]), [[0.0, 1.0, 0.0]]);
}

/// On a lattice too, a light-tailed sample's maximum at the shape's upper
/// bound is no start, and a normal sample starts.
#[test]
fn a_lattice_maximum_at_the_uniform_limit_is_no_start() {
    let (n, h) = (400, 0.02);
    let round = move |y: f64| (y / h).round() * h;
    let uniform = |i: usize| round(((i * 7919 % n) as f64 + 0.5) / n as f64 * 2.0 - 1.0);
    let normal = |i: usize| {
        round(super::super::ppf(
            ((i * 7919 % n) as f64 + 0.5) / n as f64,
            2.0,
        ))
    };
    for (rows, starts) in [
        (&uniform as &dyn Fn(usize) -> f64, false),
        (&normal as &dyn Fn(usize) -> f64, true),
    ] {
        let mut fit = GedFit::new();
        for i in 0..n {
            fit.try_start_lattice(rows(i), 1.0, n, None, h);
        }
        assert_eq!(fit.started(), starts);
    }
}

/// A row's decay ages every buffered weight before the start and every
/// trusted sum after it.
#[test]
fn decay_ages_the_buffer_and_the_trusted_sums() {
    let mut fit = GedFit::new();
    fit.start.push(0.3, 2.0, 10);
    fit.decay(0.5);
    assert_eq!(fit.start.rows, [[0.3, 1.0]]);
    fit.fit = Some(GedState {
        theta: [0.0, 0.0, 2.0],
        anchor: [0.0, 0.0, 2.0],
        g_t: [2.0, -4.0, 6.0],
        c_t: [8.0, 0.0, 0.0, 4.0, 0.0, 2.0],
        w_t: 16.0,
    });
    fit.decay(0.5);
    let st = fit.fit.as_ref().unwrap();
    assert_eq!(st.g_t, [1.0, -2.0, 3.0]);
    assert_eq!(st.c_t, [4.0, 0.0, 0.0, 2.0, 0.0, 1.0]);
    assert_eq!(st.w_t, 8.0);
}

/// The objective a row's update maximizes, `w ln f(y; θ) − ½ λW (θ − θ₀)ᵀ
/// I(θ₀) (θ − θ₀)`.
fn row_objective(y: f64, theta: &[f64; 3], prev: &[f64; 3], lw: f64, w: f64) -> f64 {
    let ll = eval(y, theta).unwrap().0;
    let prior = full(&info_at(lw, prev));
    let d = [0, 1, 2].map(|k| theta[k] - prev[k]);
    w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
}

/// `f`'s result, failing where it has not come in 30 s: a step halving that
/// never ends fails here rather than hanging the run.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        tx.send(f()).ok();
    });
    rx.recv_timeout(std::time::Duration::from_secs(30))
        .expect("a row's update did not end")
}

/// The fit `theta` learning `y` at weight `w` against the weight `lw`.
fn learned(theta: [f64; 3], y: f64, w: f64, lw: f64) -> GedFit {
    ends(move || {
        let mut g = held(theta);
        g.learn(y, w, lw, false);
        g
    })
}

/// A fit held at `theta` with empty trusted sums.
fn held(theta: [f64; 3]) -> GedFit {
    let mut g = GedFit::new();
    g.fit = Some(GedState {
        theta,
        anchor: theta,
        g_t: [0.0; 3],
        c_t: [0.0; 6],
        w_t: 0.0,
    });
    g
}

const STARTS: [[f64; 3]; 9] = [
    [0.0, 0.0, NU_MIN],
    [0.0, 0.0, 0.7],
    [0.0, 0.0, 1.0],
    [0.0, 0.3, 1.3],
    [0.0, 0.0, 2.0],
    [0.5, -0.3, 4.0],
    [0.0, 0.0, 60.0],
    [0.0, 0.0, NU_MAX],
    [-1.0, 0.5, 0.9],
];
const ROWS: [f64; 11] = [
    -0.02, 0.3, 0.9, -1.0, 1.01, 1.03, 1.05, 1.4, -2.5, 8.0, 30.0,
];

/// A row moves the fit to a maximum of its objective over the shape's box, to
/// the accuracy a far row's Fisher scoring reaches within its iteration bound:
/// no small move in any coordinate, or in any two, gains, from starts across
/// the box and rows from the location to far in the tail, the cusp's own
/// rows among them.
#[test]
fn a_row_moves_the_fit_to_its_objectives_maximum() {
    let mut checked = 0;
    for theta in STARTS {
        for y in ROWS {
            // A row past the Fisher step's reach (`|z|^ν` huge, where even the
            // smallest halving overshoots) is left where it was.
            if libm::pow((y - theta[0]).abs() / libm::exp(theta[1]), theta[2]) > 1e6 {
                continue;
            }
            for (w, lw) in [(1.0, 1.0), (1.0, 8.0), (3.0, 40.0)] {
                let got = learned(theta, y, w, lw).fit.unwrap().theta;
                assert!((NU_MIN..=NU_MAX).contains(&got[2]), "{got:?}");
                let best = row_objective(y, &got, &theta, lw, w);
                assert!(
                    best >= row_objective(y, &theta, &theta, lw, w),
                    "{theta:?} {y} {w} {lw}: {got:?} is below the start"
                );
                // A location that lands on the row under a shape below 2,
                // where the density's curvature is unbounded, is left where
                // the halving finds no gain (the module's stopping rule).
                if got[2] < 2.0 && (y - got[0]).abs() < 1e-3 {
                    continue;
                }
                for i in 0..3 {
                    for j in i..3 {
                        for (si, sj) in [(1.0, 0.0), (-1.0, 0.0), (1.0, 1.0), (-1.0, -1.0)] {
                            let mut at = got;
                            at[i] += si * 1e-4;
                            at[j] += sj * 1e-4;
                            at[2] = at[2].clamp(NU_MIN, NU_MAX);
                            let v = row_objective(y, &at, &theta, lw, w);
                            assert!(
                                v <= best + 1e-6 * (1.0 + best.abs()),
                                "{theta:?} {y} {w} {lw}: {at:?} beats {got:?} by {}",
                                v - best
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 1000, "{checked}");
}

/// The trusted sums take the row's score at the fit it was learned to; on the
/// cusp of its own density (`ν ≤ 1`, the row at the location) the location's
/// score is the prior's pull `[λW I(θ₀) d]_μ / w`, the subgradient the
/// first-order condition picks. A large `λW` keeps the step inside the trust
/// radius, so the sums, empty before, hold `w` times the score.
#[test]
fn a_rows_score_is_the_subgradient_on_its_cusp() {
    let (mut on_cusp, mut smooth) = (0, 0);
    for theta in STARTS {
        for y in [
            theta[0] + 1e-9,
            theta[0] - 3e-7,
            theta[0] + 0.7,
            theta[0] - 1.9,
        ] {
            let (w, lw) = (2.0, 400.0);
            let g = learned(theta, y, w, lw);
            let st = g.fit.as_ref().unwrap();
            if st.w_t != w {
                continue;
            }
            let got = st.theta;
            let score = eval(y, &got).unwrap().1;
            for k in 1..3 {
                let want = w * score[k];
                assert!((st.g_t[k] - want).abs() <= 1e-9 * (1.0 + want.abs()));
            }
            let d = [0, 1, 2].map(|k| got[k] - theta[k]);
            if got[2] <= 1.0 && (y - got[0]).abs() < 1e-6 {
                let prior = full(&info_at(lw, &theta));
                let want = mat_vec(&prior, &d)[0];
                assert!(
                    (st.g_t[0] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "{theta:?} {y}: {} for {want}",
                    st.g_t[0]
                );
                on_cusp += 1;
            } else {
                let want = w * score[0];
                assert!(
                    (st.g_t[0] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "{theta:?} {y}: {} for {want}",
                    st.g_t[0]
                );
                smooth += 1;
            }
        }
    }
    assert!(on_cusp >= 4 && smooth >= 10, "{on_cusp} {smooth}");
}

/// On the lattice too, a row moves the fit to a maximum of its objective,
/// `w ln P(y; θ) − ½ λW (θ − θ₀)ᵀ I_h(θ₀) (θ − θ₀)`, and its trusted score,
/// the sums empty before, is `w` times the score there.
#[test]
fn a_lattice_row_moves_the_fit_to_its_objectives_maximum() {
    let h = 0.5;
    let value = |y: f64, at: &[f64; 3], prev: &[f64; 3], lw: f64, w: f64| {
        let prior = full(&info_lattice(prev, h).unwrap()).map(|r| r.map(|v| v * lw));
        let d = [0, 1, 2].map(|k| at[k] - prev[k]);
        w * eval_lattice(y, at, h).unwrap().0 - 0.5 * dot(&d, &mat_vec(&prior, &d))
    };
    let mut checked = 0;
    // Shapes above 1: at `ν ≤ 1` the bin's quadrature across the cusp leaves
    // the score inexact, and a row stops where halving finds no gain.
    for theta in [
        [0.0, 0.2, 1.4],
        [0.5, -0.3, 2.0],
        [-1.0, 0.1, 5.0],
        [0.3, 0.0, 3.0],
    ] {
        for y in [0.5_f64, -1.0, 2.0, -3.5] {
            for (w, lw) in [(1.0, 8.0), (3.0, 20.0), (2.0, 400.0)] {
                let z = f64::abs(y - theta[0]) / libm::exp(theta[1]);
                if libm::pow(z, theta[2]) > 1e6 {
                    continue;
                }
                let g = ends(move || {
                    let mut g = held(theta);
                    g.learn_lattice(y, w, lw, false, h);
                    g
                });
                let st = g.fit.as_ref().unwrap();
                let got = st.theta;
                let best = value(y, &got, &theta, lw, w);
                assert!(best >= value(y, &theta, &theta, lw, w), "{theta:?} {y} {w}");
                if got[2] <= 1.0 {
                    continue;
                }
                for i in 0..3 {
                    for j in i..3 {
                        for (si, sj) in [(1.0, 0.0), (-1.0, 0.0), (1.0, 1.0), (-1.0, -1.0)] {
                            let mut at = got;
                            at[i] += si * 1e-4;
                            at[j] += sj * 1e-4;
                            at[2] = at[2].clamp(NU_MIN, NU_MAX);
                            let v = value(y, &at, &theta, lw, w);
                            assert!(
                                v <= best + 1e-6 * (1.0 + best.abs()),
                                "{theta:?} {y} {w} {lw}: {at:?} beats {got:?} by {}",
                                v - best
                            );
                            checked += 1;
                        }
                    }
                }
                if st.w_t == w {
                    let score = eval_lattice(y, &got, h).unwrap().1;
                    for k in 0..3 {
                        let want = w * score[k];
                        assert!(
                            (st.g_t[k] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                            "{theta:?} {y} {k}: {} for {want}",
                            st.g_t[k]
                        );
                    }
                }
            }
        }
    }
    assert!(checked > 300, "{checked}");
}

/// The row stands on its cusp where a failed halving's smallest step, 2⁻³⁰
/// of the location's last, would cross it: there its trusted location score is
/// the prior's pull, elsewhere its own.
#[test]
fn a_stalled_row_is_on_its_cusp_within_the_smallest_step() {
    for (y, theta, w, lw, on_cusp) in [
        (
            -0.169_216_557_529_163_06,
            [
                -0.169_290_843_496_495_92,
                -0.231_554_107_329_557_06,
                0.995_455_768_898_077_9,
            ],
            6.895_393_279_950_925,
            0.274_649_160_211_859_5,
            true,
        ),
        (
            1.781_555_777_073_413_8,
            [
                -0.019_343_427_657_491_974,
                0.006_055_936_811_590_667_5,
                0.662_718_840_333_785_7,
            ],
            4.706_815_402_607_793,
            0.011_641_131_389_335_257,
            false,
        ),
    ] {
        // Anchored where the row lands, so that its sums are kept.
        let at = learned(theta, y, w, lw).fit.unwrap().theta;
        let g = ends(move || {
            let mut g = held(theta);
            g.fit.as_mut().unwrap().anchor = at;
            g.learn(y, w, lw, false);
            g
        });
        let st = g.fit.as_ref().unwrap();
        assert_eq!(st.w_t, w, "the sums hold the row");
        let got = st.theta;
        let score = eval(y, &got).unwrap().1;
        let prior = full(&info_at(lw, &theta));
        let d = [0, 1, 2].map(|k| got[k] - theta[k]);
        let pull = mat_vec(&prior, &d)[0];
        let own = w * score[0];
        assert!((pull - own).abs() > 1.0, "{pull} {own}: the two differ");
        let want = if on_cusp { pull } else { own };
        assert!(
            (st.g_t[0] - want).abs() <= 1e-9 * (1.0 + want.abs()),
            "{y}: {} for {want}",
            st.g_t[0]
        );
    }
}

/// A fixed location stays where it is.
#[test]
fn a_fixed_location_does_not_move() {
    for theta in STARTS {
        for y in [0.4, -1.1, 3.0] {
            let got = ends(move || {
                let mut g = held(theta);
                g.learn(y, 1.0, 2.0, true);
                g.fit.unwrap().theta
            });
            assert_eq!(got[0], theta[0], "{theta:?} {y}");
        }
    }
}

/// Where the location comes to rest on a row's cusp (`ν ≤ 1`), the scale and
/// shape are still at their maximum.
#[test]
fn a_row_on_its_cusp_takes_the_scale_and_shape_to_their_maximum() {
    let mut held_rows = 0;
    for nu in [0.6, 0.8, 1.0] {
        for dy in [1e-4, -3e-4, 0.02, -0.2, 0.5] {
            for (w, lw) in [(1.0, 4.0), (1.0, 10.0), (3.0, 20.0), (1.0, 40.0)] {
                let theta = [0.2, -0.1, nu];
                let y = theta[0] + dy;
                let got = learned(theta, y, w, lw).fit.unwrap().theta;
                if got[2] > 1.0 || (y - got[0]).abs() > 1e-8 {
                    continue;
                }
                held_rows += 1;
                let best = row_objective(y, &got, &theta, lw, w);
                for i in 1..3 {
                    for s in [1e-4, -1e-4] {
                        let mut at = got;
                        at[i] = (at[i] + s).clamp(NU_MIN, NU_MAX);
                        let v = row_objective(y, &at, &theta, lw, w);
                        assert!(
                            v <= best + 1e-6 * (1.0 + best.abs()),
                            "{theta:?} {y} {w} {lw}: {at:?} beats {got:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(held_rows >= 10, "{held_rows}");
}

/// A row far past the Fisher step's scale still moves the fit toward it: the
/// first step's decrement is huge, not spent.
#[test]
fn an_extreme_row_moves_the_fit() {
    let theta = [0.0, 0.0, 4.0];
    let (y, w, lw) = (100.0, 1.0, 1.0);
    let got = learned(theta, y, w, lw).fit.unwrap().theta;
    assert!(
        row_objective(y, &got, &theta, lw, w) > row_objective(y, &theta, &theta, lw, w),
        "{got:?}"
    );
}

/// From a bound of the shape a row that pulls inward moves it in: a row
/// inside the box from `ν = 200` brings it down, one about three scales out
/// (`y = 2.96`) from `ν = 0.55` raises it; continuous and on a lattice.
#[test]
fn a_row_moves_the_shape_off_a_bound() {
    let h = 0.02;
    for (from, y, up) in [
        (NU_MAX, 0.5, false),
        (NU_MAX, -0.3, false),
        (NU_MIN, 2.96, true),
    ] {
        let theta = [0.0, 0.0, from];
        let continuous = ends(move || {
            let mut g = held(theta);
            g.learn(y, 1.0, 50.0, true);
            g.fit.unwrap().theta
        });
        let lattice = ends(move || {
            let mut g = held(theta);
            g.learn_lattice(y, 1.0, 50.0, true, h);
            g.fit.unwrap().theta
        });
        for got in [continuous, lattice] {
            assert!(
                if up { got[2] > from } else { got[2] < from },
                "{from} {y}: {got:?}"
            );
        }
    }
}

/// A row of tiny weight moves the fit by its Newton step, `w (λW I)⁻¹ g`,
/// and not by nothing, continuous and on a lattice.
#[test]
fn a_tiny_row_moves_the_fit_by_its_newton_step() {
    let h = 0.5;
    let theta = [0.0, 0.0, 1.5];
    let (y, w, lw) = (1.3, 1e-9, 2.0);
    let continuous = learned(theta, y, w, lw).fit.unwrap().theta;
    let lattice = ends(move || {
        let mut g = held(theta);
        g.learn_lattice(y, w, lw, false, h);
        g.fit.unwrap().theta
    });
    for (got, score, info) in [
        (continuous, eval(y, &theta).unwrap().1, info_at(lw, &theta)),
        (
            lattice,
            eval_lattice(y, &theta, h).unwrap().1,
            info_lattice(&theta, h).unwrap().map(|v| v * lw),
        ),
    ] {
        let m: Vec<f64> = full(&info).concat();
        let want = crate::oracle::solve(&m, &score.map(|g| w * g));
        for k in 0..3 {
            let d = got[k] - theta[k];
            assert!(
                (d - want[k]).abs() <= 1e-4 * want[k].abs() + 1e-15,
                "{k}: moved {d:e} for {:e}",
                want[k]
            );
        }
    }
}

/// An extreme lattice row moves the fit toward it too.
#[test]
fn an_extreme_lattice_row_moves_the_fit() {
    let (theta, h) = ([0.0, 0.0, 4.0], 0.5);
    let (y, lw) = (100.0, 1.0);
    let got = ends(move || {
        let mut g = held(theta);
        g.learn_lattice(y, 1.0, lw, false, h);
        g.fit.unwrap().theta
    });
    let prior = full(&info_lattice(&theta, h).unwrap()).map(|r| r.map(|v| v * lw));
    let value = |at: &[f64; 3]| {
        let d = [0, 1, 2].map(|k| at[k] - theta[k]);
        eval_lattice(y, at, h).unwrap().0 - 0.5 * dot(&d, &mat_vec(&prior, &d))
    };
    assert!(value(&got) > value(&theta), "{got:?}");
}

/// The shape is identified where `(ν − 2)²` exceeds `χ²₁(0.95) var ν`, not at
/// it: `κ` chosen so the two are the same double.
#[test]
fn a_shape_exactly_at_the_wald_bound_is_not_identified() {
    let mut ties = 0;
    for nu in [3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 1.0, 1.25] {
        let theta = [0.0, 0.0, nu];
        let var_unit = inv3(&full(&info_at(1.0, &theta))).unwrap()[2][2];
        let target = (nu - 2.0) * (nu - 2.0);
        let mut kappa = target / (WALD_95 * var_unit);
        for _ in 0..64 {
            kappa = kappa.next_down();
        }
        for _ in 0..128 {
            if WALD_95 * (var_unit * kappa) == target {
                let mut g = held(theta);
                g.kappa = kappa;
                g.fit.as_mut().unwrap().w_t = 1.0;
                assert_eq!(g.status(1.0, false), GedStatus::ShapeUnidentified, "{nu}");
                g.kappa = kappa * (1.0 - 1e-9);
                assert_eq!(g.status(1.0, false), GedStatus::Identified, "{nu}");
                ties += 1;
                break;
            }
            kappa = kappa.next_up();
        }
    }
    assert!(ties >= 2, "{ties}");
}

/// A continuous shape without a variance (`κ = 0`) is not identified.
#[test]
fn a_continuous_shape_without_a_variance_is_not_identified() {
    let mut g = held([0.0, 0.0, 1.2]);
    g.fit.as_mut().unwrap().w_t = 1.0;
    assert_eq!(g.status(1.0, false), GedStatus::ShapeUnidentified);
}
