//! The lattice helpers against their definitions: Mills' ratio far out, a
//! sliver of a normal tail, and the walk over the lattice's bins that the
//! information is summed on.

use super::*;
use std::cell::RefCell;

/// Past `10⁸` Mills' ratio is `1/z − 1/z³`, and `1/z³` is below the rounding
/// of `1/z`.
#[test]
fn mills_ratio_is_one_over_z_far_out() {
    for z in [1.5e8_f64, 1e9, 1e12] {
        let got = mills_ratio(z);
        assert!((got * z - 1.0).abs() < 1e-15, "{z:e}: {got:e}");
    }
}

/// Composite Simpson's rule of `f` over `[0, w]`.
fn simpson(f: impl Fn(f64) -> f64, w: f64) -> f64 {
    let n = 4_000;
    let h = w / n as f64;
    let mid: f64 = (1..n)
        .map(|i| f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
        .sum();
    (f(0.0) + f(w) + mid) * h / 3.0
}

/// For `[a, a + w]` with `a` so far out that `Φ` underflows, the mass is
/// `φ(a) ∫₀ʷ e^{−au − u²/2} du`, and its scores are the conditional means of
/// `z` and of `z² − 1` there. The integral is taken by Simpson's rule, and
/// each score is compared in units of its own size. The mirror interval below
/// zero has the same mass, the opposite location score and the same scale
/// score.
#[test]
fn a_sliver_of_a_normal_tail_has_the_mass_and_scores_of_its_integral() {
    for (a, w) in [(40.0, 0.05), (2000.0, 0.002)] {
        let density = |u: f64| libm::exp(-(a * u + 0.5 * u * u));
        let mass = simpson(density, w);
        let mean = simpson(|u| u * density(u), w) / mass;
        let square = simpson(|u| u * u * density(u), w) / mass;
        let ll = -0.5 * a * a - HALF_LN_TAU + libm::log(mass);
        let gc = a + mean;
        let gs = a * a + 2.0 * a * mean + square - 1.0;
        for (za, zb, sign) in [(a, a + w, 1.0), (-(a + w), -a, -1.0)] {
            let got = normal_interval_ll_score(za, zb).expect("a mass");
            assert!(
                (got.0 - ll).abs() < 1e-12 * ll.abs(),
                "{za} ll {} {ll}",
                got.0
            );
            assert!(
                (got.1 - sign * gc).abs() < 1e-9 * gc,
                "{za} gc {} {gc}",
                got.1
            );
            assert!((got.2 - gs).abs() < 1e-9 * gs, "{za} gs {} {gs}", got.2);
        }
    }
}

/// The bins the walk asks for: `eval` answers only at the bins in `answers`
/// (by their centre), each with mass `p` and score 1; the rest are not
/// evaluable. Returns the information and every point the distribution
/// function was read at.
fn walk(
    center: f64,
    h: f64,
    answers: &dyn Fn(f64) -> Option<(f64, f64)>,
    tail: f64,
) -> (Option<[f64; 1]>, Vec<f64>) {
    let read = RefCell::new(Vec::new());
    let info = phase_avg_info::<1, 1>(
        center,
        1.0,
        h,
        [7.0],
        |y| answers(y).map(|(ll, g)| (ll, [g])),
        |x| {
            read.try_borrow_mut().expect("one reader").push(x);
            (tail, tail)
        },
        |_| Some([1.0]),
    );
    (info, read.into_inner())
}

/// A walk that finds no bin past its first one on a side completes the tail
/// from that bin's outer edge, half a step out.
#[test]
fn the_tail_is_completed_from_the_edge_of_the_last_bin() {
    let (center, h) = (1.3, 0.7);
    // Only the centre bins answer, at `0` shifted and at `h/2` shifted: each
    // side's tail starts at its bin's edge, the left one first.
    let (_, read) = walk(
        center,
        h,
        &|y| (y == center || y == center + 0.5 * h).then_some((libm::log(0.5), 1.0)),
        0.0,
    );
    let edges = [
        center - 0.5 * h,
        center + 0.5 * h,
        center + 0.5 * h - 0.5 * h,
        center + 0.5 * h + 0.5 * h,
    ];
    assert_eq!(read, edges);
    // One more bin answers on the right: the tail starts past it.
    let y1 = center + h;
    let (_, read) = walk(
        center,
        h,
        &|y| (y == center || y == y1).then_some((libm::log(0.25), 1.0)),
        0.0,
    );
    assert!(read.contains(&(y1 + 0.5 * h)), "{read:?}");
}

/// A bin of no mass adds nothing, whatever score it comes with.
#[test]
fn a_bin_of_no_mass_adds_nothing_to_the_information() {
    let (center, h) = (0.0, 1.0);
    let (info, _) = walk(
        center,
        h,
        &|y| {
            if y == 0.0 || y == 0.5 {
                Some((libm::log(0.5), 2.0))
            } else {
                Some((f64::NEG_INFINITY, f64::INFINITY))
            }
        },
        0.0,
    );
    // Each of the two grids holds the one bin of mass 1/2 and score 2 near
    // the centre (phase 0 at 0, phase ½ at ½), and averaging halves them.
    assert_eq!(info, Some([2.0]));
}

/// A wide interval far out in a tail, where nearly all the mass sits at its
/// near end, still has a mass. Its scores are within `10⁻⁴` of the normal's,
/// by mpmath at 60 digits. Its logarithm is below the normal's, by 35 here:
/// one 8-point rule spans a mass that falls by half every `7·10⁻⁴`, and
/// Gauss's rule puts an exponential fall low.
#[test]
fn a_wide_interval_far_out_has_a_mass() {
    for (za, zb, side) in [(1000.0, 1002.0, 1.0), (-1002.0, -1000.0, -1.0)] {
        let (ll, gc, gs) = normal_interval_ll_score(za, zb).expect("a mass");
        let want = -500_007.826_694_812_2;
        assert!((want - 40.0..want + 1e-6).contains(&ll), "{ll} {want}");
        for (got, want) in [(gc, side * 1_000.000_999_998), (gs, 1_000_000.999_998)] {
            assert!((got - want).abs() < 1e-4 * want.abs(), "{got} {want}");
        }
    }
}
