//! The studentized residual's transform and the CUSUM of squares' shrunk
//! kurtosis (PLAN 596): each piece against an exact form, then the
//! statistic's size and power on simulated streams against the replica in
//! `.claude/coord/fable-2026-12-11/sim-4/` (Fable, 2026-12-11), whose
//! figures each test quotes. Python holds the same pieces against scipy
//! (`tests/test_second_opinion_diagnostics.py`).

use super::pit::{shrunk_excess, slow_kish, t_as_normal};
use super::{Breaks, cusum_sq_null_at};
use crate::special::{ln_student_t_sf, ndtri, ndtri_ln, norm_cdf, student_t_sf};

/// Seeded uniforms in `(0, 1)` and standard normals (Box and Muller).
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
    /// Student's `t` with 5 degrees of freedom, scaled to variance 1.
    fn t5(&mut self) -> f64 {
        let chi: f64 = (0..5).map(|_| self.gauss().powi(2)).sum();
        self.gauss() / (chi / 5.0).sqrt() * (3.0f64 / 5.0).sqrt()
    }
}

/// `F_ν`'s upper tail in closed form at one and two degrees of freedom:
/// `atan(1/x)/π` (Cauchy) and `1 / (√(2 + x²) (√(2 + x²) + x))`.
fn closed_tail(x: f64, nu: u32) -> f64 {
    match nu {
        1 => (1.0 / x).atan() / std::f64::consts::PI,
        2 => {
            let r = (2.0 + x * x).sqrt();
            1.0 / (r * (r + x))
        }
        _ => unreachable!(),
    }
}

/// `z = Φ⁻¹(F_ν(x))` is the normal with `x`'s tail: `Φ(−z)` is the closed
/// tail at one and two degrees of freedom, and at many `t` is the normal.
#[test]
fn the_transform_keeps_the_tail() {
    for nu in [1u32, 2] {
        for x in [1e-6, 0.3, 1.0, 1.96, 5.0, 40.0, 1e4, 1e8] {
            for sign in [1.0, -1.0] {
                let z = t_as_normal(sign * x, f64::from(nu));
                assert_eq!(z.signum(), sign, "{nu} {x}");
                let want = closed_tail(x, nu);
                let got = norm_cdf(-z.abs());
                assert!(
                    (got - want).abs() <= 1e-13 * want,
                    "nu {nu} x {x}: {got} vs {want}"
                );
            }
        }
    }
    // A Kish size far past any residual's tail reads the normal.
    for x in [0.1, 1.0, 3.0] {
        assert!((t_as_normal(x, 1e12) - x).abs() < 1e-9, "{x}");
    }
    assert_eq!(t_as_normal(0.0, 3.0), 0.0);
    assert_eq!(t_as_normal(f64::INFINITY, 3.0), f64::INFINITY);
    assert_eq!(t_as_normal(f64::NEG_INFINITY, 3.0), f64::NEG_INFINITY);
    assert!(t_as_normal(f64::NAN, 3.0).is_nan());
    assert!(t_as_normal(1.0, 0.0).is_nan());
}

/// Past the doubles' range the tail is read in logs: at one and two degrees
/// of freedom against the closed tails' logs, and across the switch the
/// transform rises with no step larger than its slope gives.
#[test]
fn the_far_tail_is_read_in_logs() {
    // ν = 1: ln(atan(1/x)/π) = −ln(π x) + ln(1 − 1/(3x²) …), x past 1e308/π.
    for x in [1e308, f64::MAX] {
        let want = -(std::f64::consts::PI.ln() + x.ln());
        let got = ln_student_t_sf(x, 1.0);
        assert!(
            (got - want).abs() <= 1e-13 * want.abs(),
            "{x}: {got} vs {want}"
        );
    }
    // ν = 2: −ln √(2 + x²) − ln(√(2 + x²) + x), with x² past the doubles.
    for x in [1e160f64, 1e200, 1e300] {
        let lr = x.ln() + 0.5 * (2.0 / x / x).ln_1p();
        let want = -lr - (lr.exp() + x).ln();
        let got = ln_student_t_sf(x, 2.0);
        assert!(
            (got - want).abs() <= 1e-13 * want.abs(),
            "{x}: {got} vs {want}"
        );
    }
    // Within the range the log is the tail's.
    for (x, nu) in [(3.0, 5.0), (30.0, 50.0), (8.0, 577.0)] {
        let want = student_t_sf(x, nu).ln();
        assert!((ln_student_t_sf(x, nu) - want).abs() <= 1e-14 * want.abs());
    }
    // `ndtri_ln` is `ndtri` of the exponential at its switch: the expansion
    // below it and the Halley-refined quantile above it meet.
    let (below, above) = (ndtri_ln(-708.0 - 1e-9), ndtri(f64::exp(-708.0 + 1e-9)));
    let slope = 1.0 / 37.6; // dz/d(ln p) = 1/(z + 1/z) there
    assert!(
        (below - above).abs() <= 2e-9 * slope * 1.01 + 1e-12,
        "{below} vs {above}"
    );
    // Across the tail's switch at ν = 577 the transform rises smoothly.
    let nu = 577.0;
    let mut prev = 0.0;
    let mut x = 30.0;
    let mut seen_far = false;
    while x < 400.0 {
        let z = t_as_normal(x, nu);
        assert!(z > prev, "{x}: {z} after {prev}");
        // dz/dx is at most a few here; the grid's step is 0.25.
        assert!(z - prev < 2.0 || prev == 0.0, "{x}: a step of {}", z - prev);
        seen_far |= student_t_sf(x, nu) < f64::MIN_POSITIVE;
        prev = z;
        x += 0.25;
    }
    assert!(seen_far, "the grid passed the switch");
    // A residual 1,000 spreads out at a Kish size of 577 is no 1,000-sd z.
    let z = t_as_normal(1000.0, nu);
    assert!((60.0..70.0).contains(&z), "{z}");
}

/// The corrected kurtosis by its definition, and the shrinkage's two
/// sides: within one null standard error of 3 it reads the Gaussian's 2,
/// far from it the measured `β̂ − 1` less `V / (β̂ − 3)`.
#[test]
fn the_kurtosis_is_corrected_and_shrunk() {
    // One row: b2 = 1, β̂ = 3 exactly, so β* = 3.
    assert_eq!(shrunk_excess(16.0, 4.0, 1.0), 2.0);
    // Nothing to read: the Gaussian's.
    assert_eq!(shrunk_excess(0.0, 0.0, 5.0), 2.0);
    assert_eq!(shrunk_excess(f64::NAN, 1.0, 5.0), 2.0);
    // A constant |z| over K rows: b2 = 1, β̂ = (K + 2)/K, d = 2/K − 2.
    for k in [2.0, 10.0, 100.0] {
        let beta = (k + 2.0) / k;
        let d: f64 = beta - 3.0;
        let v = 24.0 * (k - 1.0) / ((k + 4.0) * (k + 6.0));
        let delta = (v / (d * d)).min(1.0);
        let want = 2.0 + (1.0 - delta) * d;
        assert_eq!(shrunk_excess(4.0, 2.0, k), want, "{k}");
        assert!(want >= (2.0f64).min(2.0 / k) - 1e-15, "{k}: {want}");
    }
    // Within one standard error: the Gaussian's 2.
    let k: f64 = 30.0;
    let sd = (24.0 * (k - 1.0) / ((k + 4.0) * (k + 6.0))).sqrt();
    let b2_at = |beta: f64| beta * k / (k + 2.0);
    assert_eq!(shrunk_excess(b2_at(3.0 + 0.9 * sd), 1.0, k), 2.0);
    assert_eq!(shrunk_excess(b2_at(3.0 - 0.9 * sd), 1.0, k), 2.0);
    // Beyond: the distance less V / d.
    let beta = 9.0;
    let got = shrunk_excess(b2_at(beta), 1.0, k);
    let want = 2.0 + (beta - 3.0) - sd * sd / (beta - 3.0);
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    // A seeded state's raw moment below 1 reads b2 at its bound, 1.
    assert_eq!(shrunk_excess(0.5, 1.0, 4.0), shrunk_excess(1.0, 1.0, 4.0));
}

/// The slow sums' Kish size: `K` before anything decays, `4 K` once
/// filled, and the exact `(Σ ω_s)² / Σ ω_s²` within 1% in between at a
/// steady rate.
#[test]
fn the_slow_kish_size_is_read_from_the_fast_one() {
    assert_eq!(slow_kish(7.0, 0.0), 7.0);
    assert_eq!(slow_kish(7.0, f64::INFINITY), 28.0);
    let lam: f64 = 0.5f64.powf(1.0 / 200.0);
    let mut b = Breaks::new();
    let (mut ws, mut ws2) = (0.0, 0.0);
    let slow = super::slow_factor(lam);
    let mut d = Draws(11);
    for t in 0..3000 {
        b.update(d.gauss(), lam, 1.0, None);
        // The sums take every row from the second on.
        if t >= 1 {
            (ws, ws2) = (ws * slow + 1.0, ws2 * slow * slow + 1.0);
        }
        if t >= 30 && t % 50 == 0 {
            let exact = ws * ws / ws2;
            let got = slow_kish(b.s1 * b.s1 / b.s2, b.elapsed());
            assert!(
                (got / exact - 1.0).abs() < 0.01,
                "row {t}: {got} vs {exact}"
            );
        }
    }
}

/// `E[β̂] = 3` and `Var(β̂) = 24 (K − 1)/((K + 4)(K + 6))` exactly for
/// Gaussian draws at unit weights, on 40,000 simulated samples at each `K`
/// (Fable's `formulas.log` holds the same on a million).
#[test]
fn the_corrected_kurtosis_has_mean_3_and_its_null_variance() {
    let mut d = Draws(596);
    for k in [3usize, 10, 40] {
        let n = 40_000;
        let (mut s, mut ss) = (0.0, 0.0);
        for _ in 0..n {
            let (mut m2, mut m4) = (0.0, 0.0);
            for _ in 0..k {
                let z = d.gauss();
                m2 += z * z;
                m4 += z * z * z * z;
            }
            let kf = k as f64;
            let beta = (m4 / kf) / (m2 / kf).powi(2) * (kf + 2.0) / kf;
            s += beta;
            ss += beta * beta;
        }
        let kf = k as f64;
        let v = 24.0 * (kf - 1.0) / ((kf + 4.0) * (kf + 6.0));
        let mean = s / n as f64;
        let var = ss / n as f64 - mean * mean;
        // The mean's standard error is sqrt(V / n); the variance's about
        // V sqrt((κ − 1)/n), κ ≤ 10 for these heavy-tailed b2.
        assert!(
            (mean - 3.0).abs() < 4.0 * (v / n as f64).sqrt(),
            "K {k}: mean {mean}"
        );
        assert!(
            (var / v - 1.0).abs() < 4.0 * (10.0 / n as f64).sqrt(),
            "K {k}: variance {var} vs {v}"
        );
    }
}

/// A zero-weight first row, then rows: no 0/0 enters the kurtosis (hard
/// rule 9), and the first scored row reads `β* = 3`.
#[test]
fn a_zero_weight_first_row_poisons_nothing() {
    let mut b = Breaks::new();
    b.update(1.3, 0.99, 0.0, None);
    assert_eq!(b.fourth_excess(), 2.0);
    b.update(0.7, 0.99, 1.0, None);
    b.update(-1.1, 0.99, 1.0, None);
    // One scored row: b2 = 1 and beta-hat = 3, to its rounding.
    let e = b.fourth_excess();
    assert!((e - 2.0).abs() <= 4.0 * f64::EPSILON, "one scored row: {e}");
    for v in [0.2, -2.5, 1.0, 0.4] {
        b.update(v, 0.99, 1.0, None);
        let e = b.fourth_excess();
        assert!(e.is_finite() && e > 0.0, "{e}");
        assert!(b.cusum_sq(1.0).is_some_and(f64::is_finite));
    }
    assert!(b.has_shape(0));
}

/// A state saved before `Σ ω_s z²` was kept reads it as `Σ ω_s`, so its
/// kurtosis starts at the raw fourth moment it read, and its next scored row
/// adds to that seed.
#[test]
fn a_state_without_the_second_moment_is_seeded_from_its_weight() {
    let mut b = Breaks::new();
    let mut d = Draws(3);
    for _ in 0..60 {
        b.update(d.gauss(), 0.99, 1.0, None);
    }
    let mut old = b.clone();
    old.z2s = None;
    let m4 = old.z4 / old.w4;
    let k = slow_kish(old.s1 * old.s1 / old.s2, old.elapsed());
    assert_eq!(old.fourth_excess(), shrunk_excess(m4, 1.0, k));
    // Its bytes load back the same, the field still absent.
    let bytes = rmp_serde::to_vec_named(&old).unwrap();
    let back: Breaks = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back, old);
    let (w4, slow) = (old.w4, super::slow_factor(0.99));
    let z = old.studentized(0.5).unwrap();
    old.update(0.5, 0.99, 1.0, None);
    assert_eq!(old.z2s, Some(w4 * slow + z * z));
}

/// One pass over `streams` streams of `rows` rows at a breaks half-life of
/// `h` (unit weights, iid recursive residuals from `draw`, their spread
/// times `break_by` from row `break_at`): every row's CUSUM of squares,
/// read before the row as the bank reads it.
fn cusum_sq_paths(
    streams: usize,
    rows: usize,
    h: f64,
    seed: u64,
    draw: fn(&mut Draws) -> f64,
    (break_at, break_by): (usize, f64),
) -> Vec<Vec<f64>> {
    let lam = 0.5f64.powf(1.0 / h);
    let mut d = Draws(seed);
    (0..streams)
        .map(|_| {
            let mut b = Breaks::new();
            (0..rows)
                .map(|t| {
                    let x = b.elapsed();
                    let r = cusum_sq_null_at(h, x, b.scale_lead(x));
                    let out = b.cusum_sq(r).unwrap_or(f64::NAN);
                    let scale = if t >= break_at { break_by } else { 1.0 };
                    b.update(scale * draw(&mut d), lam, 1.0, None);
                    out
                })
                .collect()
        })
        .collect()
}

/// The share past ±1.96 over rows `[first + lo, first + hi)` of each path,
/// `first` its first value.
fn size(paths: &[Vec<f64>], lo: usize, hi: usize) -> f64 {
    let (mut past, mut read) = (0usize, 0usize);
    for p in paths {
        let first = p.iter().position(|x| x.is_finite()).unwrap();
        for x in p.iter().skip(first + lo).take(hi - lo) {
            assert!(x.is_finite(), "a null after the first value");
            read += 1;
            past += usize::from(x.abs() > 1.96);
        }
    }
    past as f64 / read as f64
}

/// The share of paths past +3 at row `t`.
fn power(paths: &[Vec<f64>], t: usize) -> f64 {
    paths.iter().filter(|p| p[t] > 3.0).count() as f64 / paths.len() as f64
}

/// Gaussian residuals at a half-life of 200: near 5% young (the first 150
/// values) and late (rows 300 to 400 of the values), with no null after the
/// first. The replica, 20,000 streams: 4.7% and 4.85%; the raw `m4` it
/// replaces read 9.3% and 6.0% beside the transform, 6.1% and 4.7% beside
/// the scale it replaced.
#[test]
fn a_young_cusum_of_squares_is_near_its_size() {
    let paths = cusum_sq_paths(1500, 420, 200.0, 5961, Draws::gauss, (usize::MAX, 1.0));
    let (young, late) = (size(&paths, 0, 150), size(&paths, 300, 400));
    eprintln!("gaussian: young {young:.4} late {late:.4}");
    assert!((0.035..0.06).contains(&young), "young {young}");
    assert!((0.035..0.065).contains(&late), "late {late}");
}

/// The same at full size, beside Student's `t` with 5 degrees of freedom.
/// The replica: Gaussian 4.7% / 4.85%, t5 7.6% / 6.4%. No formula learns a
/// kurtosis of 9 from a few dozen rows, so heavy tails read above 5% young.
#[test]
#[ignore = "extended: 8,000 streams of 420 rows, twice"]
fn the_cusum_of_squares_size_under_gaussian_and_t5_residuals() {
    let gauss = cusum_sq_paths(8000, 420, 200.0, 5962, Draws::gauss, (usize::MAX, 1.0));
    let t5 = cusum_sq_paths(8000, 420, 200.0, 5963, Draws::t5, (usize::MAX, 1.0));
    let g = (size(&gauss, 0, 150), size(&gauss, 300, 400));
    let t = (size(&t5, 0, 150), size(&t5, 300, 400));
    eprintln!(
        "gaussian young {:.4} late {:.4}; t5 young {:.4} late {:.4}",
        g.0, g.1, t.0, t.1
    );
    assert!((0.04..0.055).contains(&g.0), "gaussian young {}", g.0);
    assert!((0.04..0.058).contains(&g.1), "gaussian late {}", g.1);
    assert!((0.06..0.09).contains(&t.0), "t5 young {}", t.0);
    assert!((0.05..0.08).contains(&t.1), "t5 late {}", t.1);
}

/// The noise's spread doubles at row 30 (young for the slow memory, at a
/// half-life of 200) and at row 250: the share of streams past +3 twenty
/// and fifty rows on. The replica: 41% / 63% at row 30, 46% / 97% at 250;
/// the raw `m4` read 0.0% / 0.6% and 13% / 84%, the change of spread hiding
/// in it.
#[test]
fn a_doubled_noise_is_seen_early_and_late() {
    for (at, want20, want50) in [(30usize, 0.41, 0.63), (250, 0.46, 0.97)] {
        let paths = cusum_sq_paths(1500, 320, 200.0, 5964 + at as u64, Draws::gauss, (at, 2.0));
        let (p20, p50) = (power(&paths, at + 20), power(&paths, at + 50));
        eprintln!("break at {at}: +20 {p20:.3} +50 {p50:.3}");
        assert!((p20 - want20).abs() < 0.06, "break at {at}: +20 {p20}");
        assert!((p50 - want50).abs() < 0.06, "break at {at}: +50 {p50}");
    }
}
