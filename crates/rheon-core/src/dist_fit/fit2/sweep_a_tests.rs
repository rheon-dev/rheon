//! The two-parameter fit [`super::Fit2`]: its 2×2 solve against a library's,
//! one row's step against the proximal maximum it is defined as, the cost of
//! that step, the start's wait, the decay, and the soundness of a restored
//! state.

use std::cell::Cell;

use super::{Family2, Fit2, Mat2, Packed2, State2, Theta2, chol2_solve};
use crate::dist_fit::gamma::GammaLattice;
use crate::dist_fit::lattice::NormalLattice;
use crate::dist_fit::lognormal::LognormalLattice;
use crate::dist_fit::start::Start;
use crate::dist_fit::weibull::{WeibullCont, WeibullLattice};

/// `x` is `m⁻¹ b` on the free coordinates and 0 on the held ones, the free
/// block solved by faer's LU.
#[track_caller]
fn assert_solves(m: Mat2, b: Theta2, free: [bool; 2]) {
    let got = chol2_solve(&m, &b, free).unwrap_or_else(|| panic!("no answer for {m:?} {free:?}"));
    let idx: Vec<usize> = (0..2).filter(|&k| free[k]).collect();
    let a: Vec<f64> = idx
        .iter()
        .flat_map(|&i| idx.iter().map(move |&j| m[i][j]))
        .collect();
    let rhs: Vec<f64> = idx.iter().map(|&i| b[i]).collect();
    let mut want = [0.0; 2];
    for (&i, v) in idx.iter().zip(crate::oracle::solve(&a, &rhs)) {
        want[i] = v;
    }
    for k in 0..2 {
        assert!(
            (got[k] - want[k]).abs() <= 1e-12 * want[k].abs(),
            "{m:?} {b:?} {free:?}: got {got:?}, want {want:?}"
        );
    }
}

#[test]
fn a_positive_definite_system_is_solved_on_its_free_coordinates() {
    // The larger diagonal second and first, the coupling of either sign.
    for m01 in [1.5, -1.5] {
        for (m00, m11) in [(2.0, 5.0), (5.0, 2.0)] {
            let m = [[m00, m01], [m01, m11]];
            for b in [[3.0, -1.0], [0.5, 4.0]] {
                assert_solves(m, b, [true, true]);
                assert_solves(m, b, [true, false]);
                assert_solves(m, b, [false, true]);
            }
        }
    }
    assert_eq!(
        chol2_solve(&[[2.0, 0.0], [0.0, 2.0]], &[1.0, 1.0], [false, false]),
        None
    );
}

#[test]
fn a_system_that_is_not_positive_definite_or_not_finite_is_refused() {
    let inf = f64::INFINITY;
    let refused = |m: Mat2, free: [bool; 2]| {
        assert_eq!(chol2_solve(&m, &[1.0, 1.0], free), None, "{m:?} {free:?}");
    };
    // Indefinite, with either diagonal the larger: a negative Schur
    // complement.
    refused([[2.0, 3.0], [3.0, 1.0]], [true, true]);
    refused([[1.0, 3.0], [3.0, 2.0]], [true, true]);
    // Negative definite: both diagonals below 0, the Schur complement not.
    refused([[-1.0, 0.0], [0.0, -2.0]], [true, true]);
    refused([[-2.0, -1.0], [-1.0, -2.0]], [true, true]);
    for bad in [inf, f64::NAN] {
        refused([[bad, 0.5], [0.5, 1.0]], [true, true]);
        refused([[1.0, 0.5], [0.5, bad]], [true, true]);
        refused([[1.0, bad], [bad, 1.0]], [true, true]);
        refused([[bad, 0.0], [0.0, 1.0]], [true, false]);
        refused([[1.0, 0.0], [0.0, bad]], [false, true]);
    }
    for bad in [-2.0, -inf] {
        refused([[bad, 0.0], [0.0, 1.0]], [true, false]);
        refused([[1.0, 0.0], [0.0, bad]], [false, true]);
    }
}

/// A started fit at `theta`, with the family's information there.
fn started<F: Family2>(fam: &F, theta: Theta2) -> Fit2 {
    let mut f = Fit2::new();
    f.fit = Some(State2 {
        theta,
        info: fam.info(&theta).expect("info"),
        anchor: theta,
        g_t: [0.0; 2],
        c_t: [0.0; 3],
        w_t: 0.0,
    });
    f
}

/// `w ℓ(y; θ) − ½ W (θ − θ₀)ᵀ I(θ₀) (θ − θ₀)`: what a row of weight `w`
/// moves a fit at `θ₀` with weight `W` behind it to the maximum of.
fn objective<F: Family2>(fam: &F, y: f64, t0: Theta2, t: Theta2, w: f64, lw: f64) -> f64 {
    let i = fam.info(&t0).expect("info");
    let d = [t[0] - t0[0], t[1] - t0[1]];
    let quad = i[0] * d[0] * d[0] + 2.0 * i[1] * d[0] * d[1] + i[2] * d[1] * d[1];
    w * fam.eval(y, &t).expect("eval").0 - 0.5 * lw * quad
}

/// How far `θ_n` is from that maximum in the family's box: the objective's
/// gradient there over the coordinates a bound does not hold, squared in the
/// metric `W I(θ₀) + w I(θ_n)` (twice the gain a Newton step would make, in
/// nats), as a share of `w`.
fn short_of_maximum<F: Family2>(fam: &F, y: f64, t0: Theta2, tn: Theta2, w: f64, lw: f64) -> f64 {
    let (lo, hi) = fam.param_box(None);
    let (i0, i1): (Packed2, Packed2) = (fam.info(&t0).unwrap(), fam.info(&tn).unwrap());
    let d = [tn[0] - t0[0], tn[1] - t0[1]];
    let (_, s) = fam.eval(y, &tn).expect("eval at the fit");
    let pull = [i0[0] * d[0] + i0[1] * d[1], i0[1] * d[0] + i0[2] * d[1]];
    let mut g = [w * s[0] - lw * pull[0], w * s[1] - lw * pull[1]];
    for k in 0..2 {
        if (tn[k] <= lo[k] && g[k] < 0.0) || (tn[k] >= hi[k] && g[k] > 0.0) {
            g[k] = 0.0;
        }
    }
    let m = [0, 1, 1, 2].map(|j| lw * i0[j] + w * i1[j]);
    let x = crate::oracle::solve(&m, &g);
    (g[0] * x[0] + g[1] * x[1]) / w
}

fn assert_proximal<F: Family2>(name: &str, fam: &F, t0: Theta2, y: f64, w: f64, lw: f64) {
    let mut f = started(fam, t0);
    f.learn(fam, y, w, lw, None);
    let tn = f.theta().unwrap();
    let short = short_of_maximum(fam, y, t0, tn, w, lw);
    // Within 4e-15 on every case here as the code stands.
    assert!(
        short <= 1e-11,
        "{name}: y={y}, w={w}, W={lw}: {tn:?} is {short:e} short of the maximum"
    );
}

/// Rows of no more weight than the fit they join, from the middle of the
/// family and from its tails.
fn assert_proximal_grid<F: Family2>(name: &str, fam: &F, t0: Theta2, ys: &[f64]) {
    for &y in ys {
        for w in [0.1, 1.0, 10.0, 100.0] {
            for lw in [0.05, 0.3, 1.0, 1.02, 3.0, 30.0, 1000.0] {
                if w <= lw {
                    assert_proximal(name, fam, t0, y, w, lw);
                }
            }
        }
    }
}

const WC: WeibullCont = WeibullCont { floc: 0.0 };
const WL: WeibullLattice = WeibullLattice { floc: 0.0, h: 0.5 };
const NL: NormalLattice = NormalLattice { h: 0.5 };
const LL: LognormalLattice = LognormalLattice { floc: 0.0, h: 0.5 };
const GL: GammaLattice = GammaLattice { floc: 0.0, h: 0.5 };

#[test]
fn a_row_moves_the_fit_to_the_proximal_maximum() {
    assert_proximal_grid("Weibull", &WC, [1.0, 0.5], &[0.001, 0.1, 1.0, 3.0, 10.0]);
    assert_proximal_grid("Weibull lattice", &WL, [1.0, 0.5], &[0.0, 0.5, 3.0]);
    assert_proximal_grid("normal lattice", &NL, [1.0, 0.5], &[-1.0, 1.0, 3.0]);
    assert_proximal_grid("lognormal lattice", &LL, [1.0, 0.0], &[0.0, 0.5, 10.0]);
    assert_proximal_grid("gamma lattice", &GL, [0.5, 1.0], &[0.0, 0.5, 3.0]);
}

/// A Weibull row's own observed information is never positive definite (its
/// determinant is `−c²(eᵘ − 1)(u eᵘ + eᵘ − 1) ≤ 0`, `u = c ln(y/s)`), so a
/// row heavier than the fit leaves Newton's matrix indefinite and the step
/// falls back to the Fisher metric with the excess of the observed diagonal.
#[test]
fn a_heavy_row_reaches_the_maximum_past_an_indefinite_hessian() {
    for (y, w, lw) in [(0.001, 100.0, 3.0), (0.1, 10.0, 0.05), (0.001, 10.0, 0.3)] {
        assert_proximal("Weibull", &WC, [1.0, 0.5], y, w, lw);
    }
}

/// A value far under the scale has two stationary points: a shape near 0.3,
/// and the shape's upper bound with the scale at the value, which is far
/// higher. The fit takes the higher.
#[test]
fn a_value_far_under_the_scale_takes_the_higher_of_the_two_maxima() {
    let t0 = [1.0, 0.5];
    let (_, hi) = WC.param_box(None);
    for (w, lw) in [(10.0, 0.3), (100.0, 3.0)] {
        let y = 0.001;
        let mut f = started(&WC, t0);
        f.learn(&WC, y, w, lw, None);
        let got = objective(&WC, y, t0, f.theta().unwrap(), w, lw);
        let corner = objective(&WC, y, t0, [libm::log(y), hi[1]], w, lw);
        assert!(got >= corner, "w={w}, W={lw}: {got} under {corner}");
    }
}

/// A family that counts the likelihoods asked of it.
struct Counting<F>(F, Cell<u32>);

impl<F: Family2> Family2 for Counting<F> {
    fn param_box(&self, floc: Option<f64>) -> (Theta2, Theta2) {
        self.0.param_box(floc)
    }
    fn eval(&self, y: f64, theta: &Theta2) -> Option<(f64, Theta2)> {
        self.1.set(self.1.get() + 1);
        self.0.eval(y, theta)
    }
    fn observed_info(&self, y: f64, theta: &Theta2) -> Option<Packed2> {
        self.0.observed_info(y, theta)
    }
    fn info(&self, theta: &Theta2) -> Option<Packed2> {
        self.0.info(theta)
    }
    fn initial_guess(&self, start: &Start, w: f64, kappa: f64, f: Option<f64>) -> Option<Theta2> {
        self.0.initial_guess(start, w, kappa, f)
    }
    fn pinned(&self, theta: &Theta2) -> Vec<Theta2> {
        self.0.pinned(theta)
    }
    fn theta_in_bounds(&self, theta: &Theta2, floc: Option<f64>) -> bool {
        self.0.theta_in_bounds(theta, floc)
    }
}

/// A row that barely moves a heavy fit stops on its Newton decrement, not by
/// halving a step thirty times to find no ascent: at most 7 likelihoods as
/// the code stands, over 30 without the stop.
#[test]
fn a_row_on_a_heavy_fit_costs_a_handful_of_likelihoods() {
    fn run<F: Family2>(name: &str, fam: F, t0: Theta2, ys: &[f64]) {
        let fam = Counting(fam, Cell::new(0));
        for &y in ys {
            for lw in [100.0, 1000.0, 1e6] {
                let mut f = started(&fam, t0);
                fam.1.set(0);
                f.learn(&fam, y, 1.0, lw, None);
                let n = fam.1.get();
                assert!(n <= 10, "{name}: y={y}, W={lw}: {n} likelihoods");
            }
        }
    }
    run("Weibull", WC, [1.0, 0.5], &[0.5, 1.0, 3.0, 6.0]);
    run("Weibull lattice", WL, [1.0, 0.5], &[0.5, 1.0, 3.0, 6.0]);
    run("normal lattice", NL, [1.0, 0.5], &[-1.0, 0.0, 1.0, 3.0]);
    run("lognormal lattice", LL, [1.0, 0.0], &[0.5, 1.0, 3.0, 6.0]);
    run("gamma lattice", GL, [0.5, 1.0], &[0.5, 1.0, 3.0, 6.0]);
}

/// The start is taken once the standard errors of the pinned directions are
/// at most 0.25 at the rows in hand, and no sooner: `sqrt(dᵀ I⁻¹ d / n)` for
/// `n` rows of weight 1. A Weibull of shape 0.5 pins its `ln scale` loosely
/// (`I⁻¹` near 4.4), so the start waits past the 30 rows the guard's own
/// bound asks.
#[test]
fn the_start_waits_for_the_pinned_standard_errors() {
    let mut f = Fit2::new();
    for n in 1..=400usize {
        // Quantiles of Weibull(1, 0.5), in a golden-ratio order.
        let u = (n as f64 * 0.618_033_988_749_895).fract();
        let y = libm::log1p(-u).powi(2);
        f.count((n - 1) as f64, 1.0);
        if f.try_start(&WC, y, 1.0, 1000, None) {
            let theta = f.theta().unwrap();
            let p = WC.info(&theta).unwrap();
            for d in [[1.0, 0.0], [0.0, 1.0]] {
                let x = crate::oracle::solve(&[p[0], p[1], p[1], p[2]], &d);
                let se2 = (d[0] * x[0] + d[1] * x[1]) / n as f64;
                assert!(
                    se2 <= 0.0625 * (1.0 + 1e-9),
                    "{d:?}: se² = {se2} at n = {n}"
                );
            }
            assert!(n > 30, "{n} rows");
            return;
        }
    }
    panic!("no start in 400 rows");
}

#[test]
fn a_decay_scales_the_guards_sums_and_the_starts_rows() {
    let mut f = started(&NL, [1.0, 0.5]);
    let st = f.fit.as_mut().unwrap();
    (st.g_t, st.c_t, st.w_t) = ([2.0, -4.0], [8.0, 1.0, 6.0], 10.0);
    f.decay(0.5);
    let st = f.fit.as_ref().unwrap();
    assert_eq!(
        (st.g_t, st.c_t, st.w_t),
        ([1.0, -2.0], [4.0, 0.5, 3.0], 5.0)
    );

    let mut f = Fit2::new();
    assert!(!f.try_start(&NL, 1.0, 4.0, 1000, None));
    f.decay(0.25);
    assert_eq!(f.start.rows_slice(), [[1.0, 1.0]]);
}

#[test]
fn a_restored_state_is_sound_only_with_every_number_in_range() {
    let good = || {
        let mut f = started(&NL, [1.0, 0.5]);
        // One row: a Kish ratio of exactly 1.
        f.count(0.0, 1.0);
        f
    };
    assert!(good().sound(&NL, None));
    assert!(Fit2::new().sound(&NL, None));
    let bad = |change: fn(&mut Fit2), what: &str| {
        let mut f = good();
        change(&mut f);
        assert!(!f.sound(&NL, None), "{what}");
    };
    bad(|f| f.kappa = 1.5, "a Kish ratio over 1");
    bad(|f| f.kappa = -0.5, "a Kish ratio under 0");
    bad(
        |f| f.start.push(f64::NAN, 1.0, 10),
        "a start row that is NaN",
    );
    bad(|f| f.fit.as_mut().unwrap().w_t = -1.0, "a negative weight");
    bad(|f| f.fit.as_mut().unwrap().w_t = f64::INFINITY, "w_t");
    bad(|f| f.fit.as_mut().unwrap().theta[1] = f64::NAN, "theta");
    bad(|f| f.fit.as_mut().unwrap().info[2] = f64::NAN, "info");
    bad(|f| f.fit.as_mut().unwrap().anchor[0] = f64::NAN, "anchor");
    bad(|f| f.fit.as_mut().unwrap().g_t[1] = f64::NAN, "g_t");
    bad(|f| f.fit.as_mut().unwrap().c_t[0] = f64::NAN, "c_t");
    // A Weibull shape past its bound: off the family's box.
    let mut f = started(&WC, [1.0, 0.5]);
    assert!(f.sound(&WC, None));
    f.fit.as_mut().unwrap().theta[1] = 1e3;
    assert!(!f.sound(&WC, None), "theta off the box");
}
