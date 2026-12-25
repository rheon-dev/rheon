//! `StreamPca`'s unit tests: the incremental SVD against faer's
//! self-adjoint eigensolver on the decayed, weighted covariance written out
//! longhand (`crate::oracle`, which this model does not call), the two
//! stochastic recursions' convergence to the same eigenvectors on a
//! separated spectrum, the eigengap gate on both sides of its threshold,
//! zero-weight rows, the sign rule, the state and the refusals.

use super::*;
use crate::{Decay, OnlineModel};

/// A seeded uniform in `(0, 1)` (xorshift64*).
fn uniform(s: &mut u64) -> f64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (v as f64 + 0.5) / (1u64 << 53) as f64
}

/// A seeded standard normal (Box-Muller).
fn normal(s: &mut u64) -> f64 {
    let (u1, u2) = (uniform(s), uniform(s));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// A random orthonormal `k x k` basis, rows, by Gram-Schmidt on normals.
fn basis(k: usize, s: &mut u64) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    while out.len() < k {
        let mut v: Vec<f64> = (0..k).map(|_| normal(s)).collect();
        for b in &out {
            let p: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
            for (vi, bi) in v.iter_mut().zip(b) {
                *vi -= p * bi;
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        out.push(v.into_iter().map(|x| x / n).collect());
    }
    out
}

/// Rows `mean + sum_j sqrt(spectrum_j) z_j b_j`: a Gaussian stream whose
/// covariance has eigenvalues `spectrum` along the rows of a random basis.
struct Stream {
    basis: Vec<Vec<f64>>,
    sd: Vec<f64>,
    mean: Vec<f64>,
    seed: u64,
}

impl Stream {
    fn new(spectrum: &[f64], seed: u64) -> Self {
        let mut s = seed;
        let k = spectrum.len();
        let basis = basis(k, &mut s);
        let mean = (0..k).map(|i| 5.0 + i as f64 * 0.5).collect();
        Self {
            basis,
            sd: spectrum.iter().map(|l| l.sqrt()).collect(),
            mean,
            seed: s,
        }
    }

    fn row(&mut self) -> Vec<f64> {
        let mut x = self.mean.clone();
        for (b, sd) in self.basis.iter().zip(&self.sd) {
            let z = normal(&mut self.seed) * sd;
            for (xi, bi) in x.iter_mut().zip(b) {
                *xi += z * bi;
            }
        }
        x
    }
}

fn cfg(k: usize, r: usize, method: PcaMethod, decay: Decay) -> StreamPcaCfg {
    StreamPcaCfg {
        n_features: k,
        n_components: r,
        method,
        decay,
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    }
}

/// The decayed, weighted covariance of `rows` in the mean form, written out
/// longhand: each row's weight now `u_i = w_i prod lam` over the rows after
/// it, `m = sum u x / U`, `C = sum u (x - m)(x - m)' / U`, row-major.
fn covariance(rows: &[(Vec<f64>, f64)], lam: f64) -> (Vec<f64>, f64) {
    let k = rows[0].0.len();
    let n = rows.len();
    let u: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(i, (_, w))| w * lam.powi((n - 1 - i) as i32))
        .collect();
    let total: f64 = u.iter().sum();
    let mut m = vec![0.0; k];
    for ((x, _), ui) in rows.iter().zip(&u) {
        for (mi, xi) in m.iter_mut().zip(x) {
            *mi += ui * xi / total;
        }
    }
    let mut c = vec![0.0; k * k];
    for ((x, _), ui) in rows.iter().zip(&u) {
        for i in 0..k {
            for j in 0..k {
                c[i * k + j] += ui * (x[i] - m[i]) * (x[j] - m[j]) / total;
            }
        }
    }
    (c, total)
}

/// The largest `1 - |cos|` between each kept direction and the oracle's
/// eigenvector of the same rank, over the first `r`.
fn worst_alignment(rows: &[f64], k: usize, r: usize, vectors: &[Vec<f64>]) -> f64 {
    let n = vectors.len();
    (0..r)
        .map(|j| {
            let v = &vectors[n - 1 - j];
            let c: f64 = rows[j * k..(j + 1) * k]
                .iter()
                .zip(v)
                .map(|(a, b)| a * b)
                .sum();
            1.0 - c.abs()
        })
        .fold(0.0, f64::max)
}

/// At `n_components = k` the incremental SVD keeps every direction, so it
/// is the eigendecomposition of the decayed, weighted covariance itself:
/// faer's eigensolver on the covariance formed longhand, to rounding, under
/// decay and unequal weights with zero weights among them.
#[test]
fn the_full_svd_is_the_eigendecomposition_of_the_weighted_covariance() {
    for (lam, seed) in [(1.0, 1u64), (0.99, 2), (0.9, 3)] {
        let k = 4;
        let mut m = StreamPca::new(cfg(k, k, PcaMethod::Svd, Decay::Lam(lam))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.5, 0.5], seed);
        let mut s = seed * 77 + 1;
        let mut rows = Vec::new();
        for i in 0..400 {
            let x = stream.row();
            let w = if i % 10 == 3 {
                0.0
            } else {
                0.5 + uniform(&mut s)
            };
            m.step(&x, &[], 1.0, w);
            rows.push((x, w));
        }
        let (c, total) = covariance(&rows, lam);
        assert!((m.n_eff() - total).abs() <= 1e-12 * total, "lam {lam}");
        let (values, vectors) = crate::oracle::sym_eigen(&c);
        let (dirs, vals) = m.directions();
        for j in 0..k {
            let want = values[k - 1 - j];
            assert!(
                (vals[j] - want).abs() <= 1e-12 * values[k - 1],
                "lam {lam}: component {j} variance {} against {want}",
                vals[j]
            );
        }
        let worst = worst_alignment(dirs, k, k, &vectors);
        assert!(worst <= 1e-12, "lam {lam}: 1 - |cos| {worst:e}");
        // The trace is the covariance's, exactly as the diagonal recursion
        // keeps it.
        let tr: f64 = (0..k).map(|i| c[i * k + i]).sum();
        assert!((m.trace() - tr).abs() <= 1e-12 * tr);
    }
}

/// Truncated below `k`, the incremental SVD is still exact while the data's
/// rank is at most the directions it keeps: a 5-column stream on a plane
/// (rank 2), two components emitted and three kept.
#[test]
fn a_truncated_svd_is_exact_on_data_of_lower_rank() {
    let k = 5;
    let lam = 0.995;
    let mut m = StreamPca::new(cfg(k, 2, PcaMethod::Svd, Decay::Lam(lam))).unwrap();
    let mut stream = Stream::new(&[6.0, 2.0, 0.0, 0.0, 0.0], 11);
    let mut rows = Vec::new();
    for _ in 0..300 {
        let x = stream.row();
        m.step(&x, &[], 1.0, 1.0);
        rows.push((x, 1.0));
    }
    let (c, _) = covariance(&rows, lam);
    let (values, vectors) = crate::oracle::sym_eigen(&c);
    let (dirs, vals) = m.directions();
    for j in 0..2 {
        assert!((vals[j] - values[k - 1 - j]).abs() <= 1e-12 * values[k - 1]);
    }
    assert!(worst_alignment(dirs, k, 2, &vectors) <= 1e-12);
    // The third kept direction is the rank's rounding, which the gate
    // reads as no direction.
    assert!(vals[2] <= 1e-12 * vals[0], "{vals:?}");
    assert!(!m.separated(2));
}

/// The kept directions are orthonormal to rounding after a long stream: the
/// rotation makes them orthogonal afresh on every row, so nothing drifts.
#[test]
fn the_svd_directions_stay_orthonormal() {
    let k = 6;
    let mut m = StreamPca::new(cfg(k, 3, PcaMethod::Svd, Decay::Lam(0.999))).unwrap();
    let mut stream = Stream::new(&[9.0, 5.0, 3.0, 2.0, 1.0, 0.5], 5);
    for _ in 0..20_000 {
        m.step(&stream.row(), &[], 1.0, 1.0);
    }
    let (dirs, _) = m.directions();
    let q = m.cfg().kept();
    for i in 0..q {
        for j in 0..q {
            let g: f64 = (0..k).map(|t| dirs[i * k + t] * dirs[j * k + t]).sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((g - want).abs() <= 1e-14, "G[{i}][{j}] = {g}");
        }
    }
}

/// `ccipca` and `oja` are stochastic approximations: on a separated
/// spectrum each converges toward the covariance's eigenvectors, measured
/// against faer's eigensolver on the same rows. The bounds are statistical,
/// measured on this stream: after 20,000 rows without decay each direction
/// is within `1 - |cos| < 1e-3` of the truth (largest measured 2.3e-4,
/// `oja`'s second).
#[test]
fn the_stochastic_methods_converge_on_a_separated_spectrum() {
    let k = 5;
    for method in [PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(k, 2, method, Decay::Halflife(f64::INFINITY))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5, 0.25], 21);
        let mut rows = Vec::new();
        for _ in 0..20_000 {
            let x = stream.row();
            m.step(&x, &[], 1.0, 1.0);
            rows.push((x, 1.0));
        }
        let (c, _) = covariance(&rows, 1.0);
        let (values, vectors) = crate::oracle::sym_eigen(&c);
        let (dirs, vals) = m.directions();
        let worst = worst_alignment(dirs, k, 2, &vectors);
        assert!(worst < 1e-3, "{}: 1 - |cos| {worst:e}", method.name());
        for j in 0..2 {
            let want = values[k - 1 - j];
            assert!(
                (vals[j] - want).abs() < 0.05 * want,
                "{}: component {j} variance {} against {want}",
                method.name(),
                vals[j]
            );
        }
        assert!(m.separated(0) && m.separated(1), "{}", method.name());
    }
}

/// Component `j` of `vals` at Kish's `n` and the trace `tr` of `k` columns,
/// the fourth moment along each direction `tails · l²`: 1 for a projection
/// of one size on every row, where the likelihood ratio is the one that
/// decides, and 3 for normal rows.
fn told_apart(vals: &[f64], tails: f64, j: usize, n: f64, tr: f64, k: usize) -> bool {
    let fourth: Vec<f64> = vals.iter().map(|l| tails * l * l).collect();
    Gaps {
        vals,
        fourth: &fourth,
        scale: 0,
        n,
        floor: tr * f64::EPSILON * k as f64,
    }
    .separated(j)
}

/// Component 0 of two, of variances `l` and `m` and fourth moments `fl` and
/// `fm`, at Kish's `n`, the trace their sum.
fn pair_apart(l: f64, m: f64, fl: f64, fm: f64, n: f64) -> bool {
    Gaps {
        vals: &[l, m],
        fourth: &[fl, fm],
        scale: 0,
        n,
        floor: (l + m) * f64::EPSILON * 2.0,
    }
    .separated(0)
}

/// The likelihood ratio's side of the gate: `(N - 1) ln(((l + m)/2)^2 /
/// (l m)) > 9.2103`. For `l = 4, m = 1` the log is `ln(25/16)`, so the
/// threshold falls between `N = 21` (20 ln(25/16) = 8.93) and `N = 22`
/// (9.37). The projections are of one size on every row, so the gap's `t`
/// squared (`9 N / 5.33`) is far past the critical value on both sides.
#[test]
fn the_eigengap_gate_holds_on_both_sides_of_its_threshold() {
    let tr = 10.0;
    let stat = |n: f64| (n - 1.0) * (25.0f64 / 16.0).ln();
    let apart =
        |vals: &[f64], j: usize, n: f64, tr: f64, k: usize| told_apart(vals, 1.0, j, n, tr, k);
    assert!(stat(21.0) < PCA_GAP_CRITICAL && stat(22.0) > PCA_GAP_CRITICAL);
    assert!(!apart(&[4.0, 1.0], 0, 21.0, tr, 2));
    assert!(!apart(&[4.0, 1.0], 1, 21.0, tr, 2));
    assert!(apart(&[4.0, 1.0], 0, 22.0, tr, 2));
    assert!(apart(&[4.0, 1.0], 1, 22.0, tr, 2));
    // A middle component needs both neighbors: apart from the one above
    // but not the one below, and the other way round.
    assert!(!apart(&[16.0, 4.0, 3.5], 1, 22.0, tr, 3));
    assert!(!apart(&[4.5, 4.0, 1.0], 1, 22.0, tr, 3));
    assert!(apart(&[16.0, 4.0, 1.0], 1, 22.0, tr, 3));
    // The last kept direction has no neighbor below.
    assert!(apart(&[16.0, 4.0], 1, 22.0, tr, 2));
    // The deflation order need not be the variances' order.
    assert!(apart(&[1.0, 4.0], 0, 22.0, tr, 2));
    assert!(!apart(&[1.0, 4.0], 0, 21.0, tr, 2));
    // A neighbor of no variance is told apart once the rows could have
    // given it some: at index 1, `N > 2`.
    assert!(!apart(&[4.0, 0.0], 0, 2.0, tr, 2));
    assert!(apart(&[4.0, 0.0], 0, 2.5, tr, 2));
    assert!(!apart(&[4.0, 2.0, 0.0], 1, 3.0, tr, 3));
    assert!(apart(&[400.0, 2.0, 0.0], 1, 3.5, tr, 3));
    // A variance at the trace's rounding is no direction, and none as a
    // neighbor; one just above it is, and is a neighbor of some variance.
    let floor = tr * f64::EPSILON * 2.0;
    assert!(!apart(&[4.0, floor], 1, 1e6, tr, 2));
    assert!(!apart(&[4.0, floor], 0, 2.0, tr, 2));
    assert!(apart(&[4.0, floor * 2.0], 0, 2.0, tr, 2));
    assert!(apart(&[4.0, floor * 2.0], 1, 1e6, tr, 2));
    // No weight read yet, or one row.
    assert!(!apart(&[4.0, 1.0], 0, 0.0, tr, 2));
    assert!(!apart(&[4.0, 1.0], 0, 1.0, tr, 2));
}

/// The gap's own side of the gate, `N g² > 9.2103 V` with `V = F_l + F_m -
/// (2/3) √(F_l F_m) - g²`, the likelihood ratio past its critical value
/// throughout. Normal rows at `l = 4, m = 1`: `V = 48 + 3 - 8 - 9 = 34`, so
/// the threshold is `N = 34.8`. Tails of `F = 12 l²`: `V = 192 + 12 - 32 - 9
/// = 163`, `N = 166.8`.
#[test]
fn the_gaps_own_error_holds_on_both_sides_of_its_threshold() {
    assert!(!pair_apart(4.0, 1.0, 48.0, 3.0, 34.0));
    assert!(pair_apart(4.0, 1.0, 48.0, 3.0, 35.0));
    assert!(!pair_apart(4.0, 1.0, 192.0, 12.0, 166.0));
    assert!(pair_apart(4.0, 1.0, 192.0, 12.0, 167.0));
    // The heavy tail along the smaller variance alone, and with the pair in
    // the other order: `V = 48 + 48 - 32 - 9 = 55`, `N = 56.3`.
    assert!(!pair_apart(4.0, 1.0, 48.0, 48.0, 56.0));
    assert!(pair_apart(4.0, 1.0, 48.0, 48.0, 57.0));
    assert!(!pair_apart(1.0, 4.0, 48.0, 48.0, 56.0));
    assert!(pair_apart(1.0, 4.0, 48.0, 48.0, 57.0));
    // Each neighbor's own moment is the one read: a far row along the third
    // direction keeps the second from being told apart, not the first.
    let gaps = |fourth: &[f64; 3], j: usize| {
        Gaps {
            vals: &[16.0, 4.0, 1.0],
            fourth,
            scale: 0,
            n: 60.0,
            floor: 1e-14,
        }
        .separated(j)
    };
    assert!(gaps(&[768.0, 48.0, 3.0], 0) && gaps(&[768.0, 48.0, 3.0], 1));
    assert!(gaps(&[768.0, 48.0, 300.0], 0) && !gaps(&[768.0, 48.0, 300.0], 1));
    assert!(!gaps(&[1e5, 48.0, 3.0], 0) && !gaps(&[1e5, 48.0, 3.0], 1));
}

/// Tails lighter than the normal's never loosen the gate: at a constant
/// `|p|` along both directions `V` is `(4/3) l m`, the gap's `t` squared
/// alone would pass at `N = 6`, and the likelihood ratio withholds up to 21.
/// It decides alone where `V` is 0 or below: moments that underflowed, or a
/// constant `|p|` along the larger beside a far smaller variance of a tail
/// so heavy, `F_m = l² / 9`, that the elliptical cross moment overstates
/// the pair's own.
#[test]
fn the_likelihood_ratio_is_a_floor_under_light_tails() {
    // `V = 16 + 1 - 8/3 - 9 = 5.33`: `9 N / 5.33 > 9.21` from `N = 5.5`.
    for (fl, fm) in [(16.0, 1.0), (0.0, 0.0)] {
        assert!(!pair_apart(4.0, 1.0, fl, fm, 6.0));
        assert!(!pair_apart(4.0, 1.0, fl, fm, 21.0));
        assert!(pair_apart(4.0, 1.0, fl, fm, 22.0));
    }
    // `V = 16 + 16/9 - 32/9 - 3.9² = -0.99`; the ratio's log is 2.35, so its
    // threshold is `N = 4.9`.
    assert!(!pair_apart(4.0, 0.1, 16.0, 16.0 / 9.0, 4.8));
    assert!(pair_apart(4.0, 0.1, 16.0, 16.0 / 9.0, 5.0));
}

/// Beside a neighbor of no variance the direction is still held to its own
/// error, `N l² / (F_l - l²)`: normal rows pass from `N = 18.4`. A row so far
/// out that every other variance is below the trace's rounding is one row's
/// direction there as anywhere.
#[test]
fn a_direction_beside_no_variance_is_held_to_its_own_error() {
    assert!(!pair_apart(4.0, 0.0, 48.0, 0.0, 18.0));
    assert!(pair_apart(4.0, 0.0, 48.0, 0.0, 19.0));
    // One row in 40: `F = l² / (a b)`.
    let ab = 39.0 / 1600.0;
    assert!(!pair_apart(4.0, 0.0, 16.0 / ab, 0.0, 40.0));
}

/// At each critical value exactly the pair is not told apart: "past it" is
/// strict in both tests.
#[test]
fn a_statistic_at_its_critical_value_is_not_past_it() {
    // `l = 1/2, m = 1/4`: `g² = 1/16`. With `F_m = 0` and `F_l = 1 + 1/16`,
    // `V` is 1, so the two sides meet at `N = 16 · 9.21`, all exact.
    let n = 16.0 * PCA_GAP_CRITICAL;
    assert!(!pair_apart(0.5, 0.25, 1.0625, 0.0, n));
    assert!(pair_apart(0.5, 0.25, 1.0625, 0.0, n.next_up()));
    // The likelihood ratio: a pair and an `N` whose product with the log is
    // the critical value to the bit.
    let mut met = 0;
    for i in 1..200 {
        let (l, m) = (4.0, 1.0 + f64::from(i) / 128.0);
        let am = 0.5 * (l + m);
        let log = libm::log(am / l * (am / m));
        let n = 1.0 + PCA_GAP_CRITICAL / log;
        if (n - 1.0) * log == PCA_GAP_CRITICAL {
            met += 1;
            assert!(!pair_apart(l, m, l * l, m * m, n), "m = {m}");
            assert!(pair_apart(l, m, l * l, m * m, n * (1.0 + 1e-12)));
        }
    }
    assert!(met > 10, "{met}");
}

/// The gate decides the same in any unit: variances at `2^2e` and moments at
/// `2^4e`, those kept at a power of two where they pass the doubles.
#[test]
fn the_gate_decides_the_same_in_any_unit() {
    let ld = crate::sqsum::ldexp;
    for e in [-200i64, -60, 0, 60, 200, 300] {
        for (scale, tails, at) in [(0i64, 3.0, 34.0), (0, 12.0, 166.0), (7, 3.0, 34.0)] {
            // `16^scale` out of the moments held.
            let scale = if e == 300 { 300 } else { scale };
            let fourth = [
                ld(16.0 * tails, 4 * (e - scale)),
                ld(tails, 4 * (e - scale)),
            ];
            assert!(fourth.iter().all(|f| *f > 0.0 && f.is_finite()));
            let vals = [ld(4.0, 2 * e), ld(1.0, 2 * e)];
            for (n, want) in [(at, false), (at + 1.0, true)] {
                let gaps = Gaps {
                    vals: &vals,
                    fourth: &fourth,
                    scale: scale as i32,
                    n,
                    floor: vals[1] * 1e-14,
                };
                assert_eq!(gaps.separated(0), want, "2^{e}, scale {scale}, N {n}");
                assert_eq!(gaps.separated(1), want, "2^{e}, scale {scale}, N {n}");
            }
        }
    }
}

/// No count of rows gates the first rows: they are withheld because Kish's
/// `N` is small, and the first component is emitted on the first row whose
/// state tells it apart. With unit weights and no decay `N` is the row
/// count, so on a well-separated stream that is some twenty rows, and on
/// an isotropic one (no gap at all) never.
#[test]
fn the_first_rows_are_withheld_by_the_gap_not_by_a_count() {
    let k = 3;
    let mut m = StreamPca::new(cfg(k, 1, PcaMethod::Svd, Decay::Halflife(f64::INFINITY))).unwrap();
    let mut stream = Stream::new(&[100.0, 1.0, 0.5], 3);
    let mut first = None;
    for i in 0..200 {
        let step = m.step(&stream.row(), &[], 1.0, 1.0);
        // The variance and its share need no direction: from two rows on.
        assert_eq!(step.pred[0].is_finite(), i >= 2, "row {i}");
        assert_eq!(step.pred[1].is_finite(), i >= 2, "row {i}");
        let shown = step.pred[2].is_finite();
        assert_eq!(shown, step.pred.iter().all(|v| v.is_finite()), "row {i}");
        if shown && first.is_none() {
            first = Some(i);
        }
    }
    let first = first.expect("a separated first component is emitted");
    // Measured: row 18. A wide gap's `t` squared is about `N / 2` on normal
    // rows, 9.21 at `N = 18.4`.
    assert!((12..30).contains(&first), "first emitted on row {first}");
    // An isotropic stream has no gap between its components.
    let mut m = StreamPca::new(cfg(k, 1, PcaMethod::Svd, Decay::Halflife(f64::INFINITY))).unwrap();
    let mut stream = Stream::new(&[1.0, 1.0, 1.0], 4);
    let mut shown = 0;
    for _ in 0..5000 {
        let step = m.step(&stream.row(), &[], 1.0, 1.0);
        shown += usize::from(step.pred[2].is_finite());
    }
    // A sample of an isotropic stream has gaps of its sampling error, which
    // the test at 1% reads as no gap on all but a few rows (measured: none
    // of the 5,000).
    assert!(shown < 50, "{shown} of 5000 rows told a tie apart");
}

/// A component emitted is its variance (unbiased, scikit-learn's `n - 1`
/// at unit weights), its share of the trace, its loadings and the row's
/// score on the mean and direction before the row.
#[test]
fn a_row_emits_the_components_before_it() {
    let k = 3;
    let mut m = StreamPca::new(cfg(k, 2, PcaMethod::Svd, Decay::Halflife(f64::INFINITY))).unwrap();
    let mut stream = Stream::new(&[25.0, 4.0, 0.25], 9);
    for _ in 0..500 {
        m.step(&stream.row(), &[], 1.0, 1.0);
    }
    let x = stream.row();
    let before = m.clone();
    let step = m.step(&x, &[], 1.0, 1.0);
    let (dirs, vals) = before.directions();
    let n = 500.0;
    for j in 0..2 {
        let slot = &step.pred[j * (k + 3)..(j + 1) * (k + 3)];
        assert_eq!(slot[0], n * n / (n * n - n) * vals[j]);
        assert_eq!(slot[1], vals[j] / before.trace());
        assert_eq!(&slot[2..2 + k], &dirs[j * k..(j + 1) * k]);
        let score: f64 = (0..k)
            .map(|i| dirs[j * k + i] * before.moments.deviation(i, x[i]))
            .fold(0.0, |s, v| s + v);
        assert_eq!(slot[2 + k], score);
    }
    assert_eq!(step.n_eff, n);
    assert_eq!(step.pred, before.predict(&x, 1.0).pred);
}

/// A row of weight 0 handed to the model decays the weight and moves
/// nothing else, to the bit, for every method; the next row decays as from
/// the row before it.
#[test]
fn a_zero_weight_row_moves_only_the_weight() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(4, 2, method, Decay::Lam(0.98))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5], 13);
        for _ in 0..50 {
            m.step(&stream.row(), &[], 1.0, 1.0);
        }
        let before = m.clone();
        m.step(&stream.row(), &[], 1.0, 0.0);
        assert_eq!(m.rows, before.rows, "{}", method.name());
        assert_eq!(m.vals, before.vals, "{}", method.name());
        assert_eq!(m.moments.means(), before.moments.means());
        assert_eq!(m.n_eff(), 0.98 * before.n_eff());
        assert!((m.n_kish() - before.n_kish()).abs() <= 1e-14 * before.n_kish());
    }
}

/// A first row of weight 0, and a stream that starts with several, leaves no
/// NaN anywhere: every division by the weight is guarded.
#[test]
fn zero_weight_first_rows_leave_no_nan() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(3, 2, method, Decay::Lam(0.98))).unwrap();
        let mut stream = Stream::new(&[16.0, 2.0, 1.0], 17);
        for _ in 0..5 {
            m.step(&stream.row(), &[], 1.0, 0.0);
        }
        for _ in 0..100 {
            m.step(&stream.row(), &[], 1.0, 1.0);
        }
        assert!(m.rows.iter().chain(&m.vals).all(|v| v.is_finite()));
        assert!(m.moments.means().iter().all(|v| v.is_finite()));
        assert!(m.separated(0), "{}", method.name());
    }
}

/// The sign rule: the first time a direction is seen, its largest-magnitude
/// entry is positive; after that it keeps the side it was on, so a score
/// series does not flip between two rows.
#[test]
fn signs_start_on_the_largest_entry_and_keep_their_side() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let k = 4;
        let mut m = StreamPca::new(cfg(k, 2, method, Decay::Lam(0.99))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5], 23);
        let mut prev = m.rows.clone();
        for i in 0..3000 {
            m.step(&stream.row(), &[], 1.0, 1.0);
            for j in 0..2 {
                let e = &m.rows[j * k..(j + 1) * k];
                let o = &prev[j * k..(j + 1) * k];
                if o.iter().all(|v| *v == 0.0) {
                    if e.iter().any(|v| *v != 0.0) {
                        let lead = e
                            .iter()
                            .enumerate()
                            .fold(0, |l, (t, v)| if v.abs() > e[l].abs() { t } else { l });
                        assert!(e[lead] > 0.0, "{} row {i}", method.name());
                    }
                } else {
                    let c: f64 = e.iter().zip(o).map(|(a, b)| a * b).sum();
                    assert!(c >= 0.0, "{} row {i}: component {j} flipped", method.name());
                }
            }
            prev = m.rows.clone();
        }
    }
}

/// A state saved mid-stream and restored continues to the bit, for every
/// method.
#[test]
fn a_saved_state_continues_to_the_bit() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(4, 2, method, Decay::Lam(0.97))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5], 29);
        for _ in 0..100 {
            m.step(&stream.row(), &[], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut back = StreamPca::restore(&state).unwrap();
        assert_eq!(back, m);
        for _ in 0..100 {
            let x = stream.row();
            let a = m.step(&x, &[], 1.0, 1.0);
            let b = back.step(&x, &[], 1.0, 1.0);
            assert_eq!(
                a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        assert_eq!(back, m);
    }
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd, Decay::Lam(0.9))).unwrap();
    m.vals.pop();
    let err = StreamPca::restore(&m.state()).unwrap_err().to_string();
    assert!(err.contains("wrong shape"), "{err}");
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd, Decay::Lam(0.9))).unwrap();
    m.rows.push(0.0);
    assert!(StreamPca::restore(&m.state()).is_err());
}

/// The settings each refused with its remedy, and the state's size checked
/// against `max_state_bytes` at the call: `8 (2 + 3k + q k + 2q)` bytes, so
/// 2,000 features and 13 components (14 kept) hold 272,240 bytes, past the
/// default 256 KB, and pass with the cap raised.
#[test]
fn the_settings_are_checked_with_their_remedies() {
    let base = cfg(3, 2, PcaMethod::Svd, Decay::Lam(0.9));
    let refused = |c: StreamPcaCfg| StreamPca::new(c).unwrap_err();
    assert!(
        refused(StreamPcaCfg {
            n_components: 0,
            ..base.clone()
        })
        .contains("at least 1")
    );
    assert!(
        refused(StreamPcaCfg {
            n_components: 4,
            ..base.clone()
        })
        .contains("at most the number")
    );
    assert!(
        refused(StreamPcaCfg {
            learning_rate: Some(1.0),
            ..base.clone()
        })
        .contains("takes no rate")
    );
    let oja = StreamPcaCfg {
        method: PcaMethod::Oja,
        ..base.clone()
    };
    assert!(
        refused(StreamPcaCfg {
            learning_rate: Some(0.0),
            ..oja.clone()
        })
        .contains("above 0")
    );
    assert!(
        StreamPca::new(StreamPcaCfg {
            learning_rate: Some(0.5),
            ..oja
        })
        .is_ok()
    );
    assert!(
        refused(StreamPcaCfg {
            min_weight: -1.0,
            ..base.clone()
        })
        .contains("min_weight")
    );
    let wide = cfg(2000, 13, PcaMethod::Svd, Decay::Lam(0.9));
    assert_eq!(wide.state_bytes(), 8 * (2 + 6000 + 14 * 2000 + 28));
    assert!(wide.state_bytes() > PCA_MAX_STATE_BYTES);
    assert!(refused(wide.clone()).contains("past max_state_bytes of 262144"));
    assert!(
        StreamPca::new(StreamPcaCfg {
            max_state_bytes: Some(300_000),
            ..wide
        })
        .is_ok()
    );
    // One kept beside the emitted, but never more than the features.
    assert_eq!(cfg(3, 3, PcaMethod::Svd, Decay::Lam(0.9)).kept(), 3);
    assert_eq!(cfg(3, 2, PcaMethod::Svd, Decay::Lam(0.9)).kept(), 3);
    assert_eq!(cfg(5, 2, PcaMethod::Svd, Decay::Lam(0.9)).kept(), 3);
}

/// The state's size is the shape's, whatever the stream's length: the
/// encoded state after 10 rows and after 10,000 is the same number of
/// bytes.
#[test]
fn the_state_does_not_grow_with_the_stream() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(5, 2, method, Decay::Lam(0.99))).unwrap();
        let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5, 0.2], 31);
        for _ in 0..10 {
            m.step(&stream.row(), &[], 1.0, 1.0);
        }
        let early = rmp_serde::to_vec_named(&m.state()).unwrap().len();
        for _ in 0..10_000 {
            m.step(&stream.row(), &[], 1.0, 1.0);
        }
        let late = rmp_serde::to_vec_named(&m.state()).unwrap().len();
        assert_eq!(early, late, "{}", method.name());
    }
}

/// Under decay the components follow a change: a stream that rotates its
/// basis half way is read on the new basis a few half-lives later.
#[test]
fn under_decay_the_components_follow_a_change() {
    let k = 4;
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut m = StreamPca::new(cfg(k, 1, method, Decay::Halflife(200.0))).unwrap();
        let mut a = Stream::new(&[9.0, 2.0, 1.0, 0.5], 37);
        let mut b = Stream::new(&[9.0, 2.0, 1.0, 0.5], 41);
        for _ in 0..3000 {
            m.step(&a.row(), &[], 1.0, 1.0);
        }
        for _ in 0..3000 {
            m.step(&b.row(), &[], 1.0, 1.0);
        }
        let c: f64 = m.rows[..k]
            .iter()
            .zip(&b.basis[0])
            .map(|(x, y)| x * y)
            .sum();
        assert!(
            1.0 - c.abs() < 0.01,
            "{}: 1 - |cos| {}",
            method.name(),
            1.0 - c.abs()
        );
    }
}

/// The rotation on rows already orthogonal moves nothing; on two rows it
/// leaves them orthogonal with the same total length.
#[test]
fn the_rotation_orthogonalizes_and_keeps_the_length() {
    let mut s = vec![3.0, 0.0, 0.0, 2.0];
    orthogonalize_rows(&mut s, 2, 2);
    assert_eq!(s, vec![3.0, 0.0, 0.0, 2.0]);
    let mut s = vec![1.0, 2.0, 3.0, 1.0, 0.5, -1.0, 2.0, 2.0, 1.0];
    let before: f64 = s.iter().map(|v| v * v).sum();
    orthogonalize_rows(&mut s, 3, 3);
    let after: f64 = s.iter().map(|v| v * v).sum();
    assert!((before - after).abs() <= 1e-14 * before);
    for p in 0..3 {
        for r in (p + 1)..3 {
            let g = dot(row(&s, p, 3), row(&s, r, 3));
            assert!(g.abs() <= 1e-14 * before, "{g}");
        }
    }
}

/// `predict` is the step without the step, on a stream whose components
/// differ (the shared contract's stream is isotropic, which `pca` withholds
/// by design): unequal weights, zero weights and clock gaps, every method,
/// the same bits row by row, and most rows emitting every slot.
#[test]
fn predict_is_the_step_on_a_separated_stream() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        // `oja` at a gain its rate finds the second gap with (8 · 3.75 /
        // 29.25 = 1.03; the default's 0.51 sits on the condition's edge)
        let mut c = cfg(3, 2, method, Decay::Halflife(60.0));
        if method == PcaMethod::Oja {
            c.learning_rate = Some(8.0);
        }
        let mut m = StreamPca::new(c).unwrap();
        let mut stream = Stream::new(&[25.0, 4.0, 0.25], 43);
        let mut s = 7u64;
        let mut ready = 0;
        for i in 0..400 {
            let x = stream.row();
            let u = uniform(&mut s);
            let w = if u < 0.05 { 0.0 } else { 0.5 + u };
            let d = if i == 0 {
                0.0
            } else if u > 0.95 {
                25.0
            } else {
                1.0
            };
            let p = m.predict(&x, d);
            let step = m.step(&x, &[], d, w);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&p.pred), bits(&step.pred), "{} row {i}", method.name());
            assert_eq!(p.n_eff.to_bits(), step.n_eff.to_bits());
            ready += usize::from(step.pred.iter().all(|v| v.is_finite()));
        }
        let least = if method == PcaMethod::Oja { 180 } else { 300 };
        assert!(ready > least, "{}: {ready} rows ready", method.name());
    }
}

/// The share of the second half of `n` rows that writes component 0, on
/// a stream of `spectrum` (k = its length, one component), and `oja`'s
/// gain `rate` where given.
fn written_late(
    method: PcaMethod,
    spectrum: &[f64],
    seed: u64,
    n: usize,
    rate: Option<f64>,
) -> f64 {
    let mut c = cfg(spectrum.len(), 1, method, Decay::Halflife(f64::INFINITY));
    c.learning_rate = rate;
    let mut m = StreamPca::new(c).unwrap();
    let mut stream = Stream::new(spectrum, seed);
    let mut shown = 0;
    for i in 0..n {
        let step = m.step(&stream.row(), &[], 1.0, 1.0);
        if i >= n / 2 {
            shown += usize::from(step.pred[2].is_finite());
        }
    }
    shown as f64 / (n - n / 2) as f64
}

/// A tie at the top of a wide spectrum is withheld by every method, not
/// only `svd` (review W13, C1): k = 20, variances (4, 4, 1, ..., 1), one
/// component, which any direction of the tied plane is. `oja`'s variances
/// are running means along directions still moving, and at the default gain
/// its second direction does not converge -- a rate `c/t` finds the
/// direction below a gap only where `c · gap > 1/2`, and here `c = 4/26`
/// per unit of variance against a gap of 3, 0.46 -- so they are not
/// eigenvalue estimates, and the eigengap test read their convergence
/// error as a gap: on 3 of 8 seeds it wrote the unidentified component on
/// every row of the second half of 20,000. Gated on that condition, it
/// writes none; `svd` and `ccipca`, whose variances are eigenvalue
/// estimates, write none late either. An isotropic stream is withheld by
/// all three. At twice the gain the rate finds the tied plane, and the
/// test reads the tie. The gate withholds only what has not converged: a
/// gap the rate finds (16 against 1, `c · gap = 4 · 15/35`) is written on
/// every row of the second half.
#[test]
#[ignore = "extended: a statistical test, 8 seeds, three methods"]
fn a_tie_is_withheld_by_every_method() {
    let mut tie = vec![1.0; 20];
    tie[0] = 4.0;
    tie[1] = 4.0;
    let flat = vec![1.0; 20];
    let mut gap = vec![1.0; 20];
    gap[0] = 16.0;
    for seed in 0..8u64 {
        for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
            let late = written_late(method, &tie, 100 + seed, 20_000, None);
            assert!(late < 0.02, "{} tie, seed {seed}: {late}", method.name());
            let late = written_late(method, &flat, 200 + seed, 10_000, None);
            assert!(late < 0.02, "{} flat, seed {seed}: {late}", method.name());
        }
        let late = written_late(PcaMethod::Oja, &tie, 100 + seed, 20_000, Some(8.0));
        assert!(late < 0.02, "oja at a gain of 8, seed {seed}: {late}");
        let late = written_late(PcaMethod::Oja, &gap, 300 + seed, 10_000, None);
        assert_eq!(late, 1.0, "oja on a gap, seed {seed}");
    }
}

/// `oja`'s rate condition on both sides of 1/2: `learning_rate · gap / tr`
/// against each neighbor, the one above and the one below.
#[test]
fn the_rate_condition_holds_on_both_sides_of_one_half() {
    // gap 3, trace 26: the default gain of 4 gives 0.4615, a gain of 4.4
    // gives 0.5077
    let vals = [4.0, 1.0];
    assert!(!rate_finds(&vals, 0, 26.0, 4.0));
    assert!(!rate_finds(&vals, 1, 26.0, 4.0));
    assert!(rate_finds(&vals, 0, 26.0, 4.4));
    assert!(rate_finds(&vals, 1, 26.0, 4.4));
    // exactly 1/2 is not past it
    assert!(!rate_finds(&vals, 0, 24.0, 4.0));
    // a middle component needs both: found against the one above, not the
    // one below
    assert!(!rate_finds(&[16.0, 4.0, 3.5], 1, 20.0, 4.0));
    assert!(rate_finds(&[16.0, 4.0, 1.0], 1, 20.0, 4.0));
    // the gate reads it for oja alone
    let mut m = StreamPca::new(cfg(2, 1, PcaMethod::Svd, Decay::Halflife(f64::INFINITY))).unwrap();
    m.vals = vec![4.0, 1.0];
    assert!(m.rate_finds(0, 26.0));
    m.cfg.method = PcaMethod::Oja;
    assert!(!m.rate_finds(0, 26.0));
}

/// The rank rule reads Kish's effective count, which under a decay stops
/// near `(1 + lam)/(1 - lam)` (Fable's W13 review, C2): on data of exact
/// rank 2 the second of two components, whose neighbor has no variance,
/// needs that count past 3, so at a half-life of 0.9 rows (2.7) it is never
/// written, and at 20 rows (57.7) it is. The rows of positive weight would
/// read a row whose weight has decayed to nothing as one that spans the
/// data (`model_contract`'s zero-weight row past the underflow), so the
/// limit is the docs', on both sides here.
#[test]
fn the_rank_rule_under_a_half_life_of_a_row_is_kishs_count() {
    let k = 3;
    for (half_life, writes) in [(0.9, false), (20.0, true)] {
        let mut m = StreamPca::new(cfg(k, 2, PcaMethod::Svd, Decay::Halflife(half_life))).unwrap();
        let mut stream = Stream::new(&[100.0, 0.001, 0.0], 21);
        let mut written = 0;
        for _ in 0..1_000 {
            m.step(&stream.row(), &[], 1.0, 1.0);
            written += usize::from(m.separated(1));
        }
        let (_, vals) = m.directions();
        assert!(vals[2] <= 1e-12 * vals[0], "{vals:?}");
        let lam = 0.5f64.powf(1.0 / half_life);
        let cap = (1.0 + lam) / (1.0 - lam);
        assert!(
            (m.n_kish() - cap).abs() < 1e-9 * cap,
            "{} {cap}",
            m.n_kish()
        );
        if writes {
            assert!(
                written > 750,
                "{half_life}: written on {written} of 1,000 rows"
            );
        } else {
            assert_eq!(written, 0, "{half_life}");
        }
    }
}

/// A state holding sums no stream writes is refused on load (review 584
/// M19-9): a NaN or negative `q_sum`, an infinite variance, a direction that
/// is not a unit row.
#[test]
fn sums_no_stream_writes_are_refused_on_load() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd, Decay::Halflife(20.0))).unwrap();
    for i in 0..50 {
        let f = i as f64;
        m.step(&[f.sin(), (0.3 * f).cos(), 0.1 * f], &[], 1.0, 1.0);
    }
    assert!(StreamPca::restore(&m.state()).is_ok());
    let edits: [&dyn Fn(&mut StreamPca); 5] = [
        &|m| m.q_sum = f64::NAN,
        &|m| m.q_sum = -1.0,
        &|m| m.vals[0] = f64::INFINITY,
        &|m| m.vals[1] = -1.0,
        &|m| m.rows[0] = 3.0,
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut bad = m.clone();
        edit(&mut bad);
        assert!(StreamPca::restore(&bad.state()).is_err(), "edit {i}");
    }
}

/// A seeded multivariate t row of `k` columns at `df` degrees of freedom
/// (an elliptical law: one chi-squared mixing the whole row), unit scale.
fn t_row(k: usize, df: u32, s: &mut u64) -> Vec<f64> {
    let chi: f64 = (0..df).map(|_| normal(s).powi(2)).sum::<f64>() / df as f64;
    let f = 1.0 / chi.sqrt();
    (0..k).map(|_| normal(s) * f).collect()
}

/// The gate's size at a true tie on heavy-tailed rows (review 584 M19-6):
/// Anderson's statistic is chi-squared with two degrees of freedom for
/// normal rows and `1 + kappa` times that for an elliptical law, so at
/// 9.21 multivariate t(5) rows (kappa = 2) told a tie apart on 13 to 15% of
/// draws, t(8) on 4.6%. Beside the gap's own error, read from the rows, the
/// model stays at or under its 1%. Both sides here: the model, and the
/// likelihood ratio alone far above it on the same draws.
#[test]
#[ignore = "extended: a statistical test, 1,500 simulated draws"]
fn the_gate_holds_its_size_on_heavy_tailed_rows() {
    let (draws, n) = (1500, 300);
    let (mut normal_ref, mut model) = (0, 0);
    for draw in 0..draws {
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (draw as u64 * 7919 + 11);
        let mut m =
            StreamPca::new(cfg(2, 1, PcaMethod::Svd, Decay::Halflife(f64::INFINITY))).unwrap();
        for _ in 0..n {
            m.step(&t_row(2, 5, &mut s), &[], 1.0, 1.0);
        }
        normal_ref += usize::from(told_apart(&m.vals, 1.0, 0, m.n_kish(), m.trace(), 2));
        model += usize::from(m.separated(0));
    }
    let pct = |c: usize| 100.0 * c as f64 / draws as f64;
    assert!(
        pct(model) < 1.5,
        "the gate wrote a tie on {}% of draws",
        pct(model)
    );
    assert!(
        pct(normal_ref) > 8.0,
        "the normal reference: {}%",
        pct(normal_ref)
    );
}

/// `ccipca` on rows `2^e` times others (review 2026-12-05, THY-14): the
/// same stream in other units, so the directions are the same and the
/// variances `4^e` times. Its update is a variance times a unit vector,
/// whose squared norm passes the largest double from variances of about
/// `1e154`: at `2^200` (rows near `1e61`) the plain norm holds and gives
/// the bits of the unscaled stream; at `2^256`, `2^260` and `2^328` (rows
/// near `1e77`, `1e78` and `3e99`, every direction zeroed and withheld as
/// not separated before) it is taken at the vector's largest entry, within
/// rounding of them.
#[test]
fn ccipca_reads_the_same_stream_at_every_scale() {
    let k = 4;
    let mut stream = Stream::new(&[9.0, 4.0, 1.0, 0.5], 31);
    let rows: Vec<Vec<f64>> = (0..3_000).map(|_| stream.row()).collect();
    let run = |e: i64| {
        let mut m = StreamPca::new(cfg(k, 2, PcaMethod::Ccipca, Decay::Halflife(500.0))).unwrap();
        for x in &rows {
            let x: Vec<f64> = x.iter().map(|v| crate::sqsum::ldexp(*v, e)).collect();
            m.step(&x, &[], 1.0, 1.0);
        }
        let (dirs, vals) = m.directions();
        let sep = (m.separated(0), m.separated(1));
        (dirs.to_vec(), vals.to_vec(), sep)
    };
    let (d0, v0, s0) = run(0);
    assert_eq!(s0, (true, true));
    for (e, exact) in [(200, true), (256, false), (260, false), (328, false)] {
        let (d, v, s) = run(e);
        assert_eq!(s, s0, "2^{e}");
        for (a, b) in d.iter().zip(&d0) {
            if exact {
                assert_eq!(a.to_bits(), b.to_bits(), "2^{e}");
            } else {
                assert!((a - b).abs() < 1e-12, "2^{e}: {a} against {b}");
            }
        }
        for (a, b) in v.iter().zip(&v0) {
            let back = crate::sqsum::ldexp(*a, -2 * e);
            assert!((back - b).abs() <= 1e-12 * b, "2^{e}: {back} against {b}");
            if exact {
                assert_eq!(back.to_bits(), b.to_bits());
            }
        }
    }
}

/// The fourth moments and the gate on rows `2^e` times others: the same
/// stream in other units, so the same decisions on every row, and moments
/// `16^e` times to the bit, at every scale. At `2^120` the fourth powers
/// stay inside the doubles and the scale stays 0; at `2^260` and `2^328`
/// they pass the largest double and are kept at a power of two. Every
/// method, on heavy-tailed rows with a gap the gate opens and shuts on.
#[test]
fn the_fourth_moments_are_the_same_at_every_scale() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        let mut s = 17u64;
        let rows: Vec<Vec<f64>> = (0..3_000)
            .map(|_| {
                let x = t_row(3, 10, &mut s);
                vec![3.0 * x[0], 2.0 * x[1], x[2]]
            })
            .collect();
        let run = |e: i64| {
            let mut m = StreamPca::new(cfg(3, 2, method, Decay::Halflife(400.0))).unwrap();
            let mut apart = Vec::new();
            for x in &rows {
                let x: Vec<f64> = x.iter().map(|v| crate::sqsum::ldexp(*v, e)).collect();
                m.step(&x, &[], 1.0, 1.0);
                apart.push([m.separated(0), m.separated(1)]);
            }
            (apart, m.fourth_scale, m.fourth.clone())
        };
        let (t0, s0, f0) = run(0);
        assert_eq!(s0, 0);
        for j in 0..2 {
            let open = t0.iter().filter(|a| a[j]).count();
            assert!((100..2_950).contains(&open), "{method:?} {j}: {open}");
        }
        for e in [120, 260, 328] {
            let (t, sc, f) = run(e);
            assert_eq!(sc != 0, e > 200, "{method:?} 2^{e}: scale {sc}");
            // `ccipca`'s own step takes its norm at the vector's largest
            // entry past variances of about `1e154`, within rounding of the
            // plain one: its directions, and so the moments, agree to
            // rounding there, and to the bit elsewhere.
            let exact = e < 256 || method != PcaMethod::Ccipca;
            assert!(t == t0, "{method:?} 2^{e}: a decision moved");
            for (a, b) in f.iter().zip(&f0) {
                let back = crate::sqsum::ldexp(*a, 4 * (i64::from(sc) - e));
                if exact {
                    assert_eq!(back.to_bits(), b.to_bits(), "{method:?} 2^{e}");
                } else {
                    assert!(
                        (back - b).abs() <= 1e-10 * b,
                        "{method:?} 2^{e}: {back} {b}"
                    );
                }
            }
        }
    }
}

/// A row far out among ordinary ones, `1e30` times them, in two units:
/// as given, where its fourth power stays inside the doubles, and `2^170`
/// times, where it reaches about `1e81` and its fourth power passes the
/// largest double. The scale moves on that row and comes back to 0 once the
/// decay has forgotten it; the moments read the same, and the gate decides
/// the same, on every row in both units.
#[test]
fn a_far_row_reads_the_same_in_any_unit_and_the_scale_comes_home() {
    let mut s = 3u64;
    let mut rows: Vec<Vec<f64>> = (0..200)
        .map(|_| vec![10.0 * normal(&mut s), normal(&mut s)])
        .collect();
    rows.push(vec![1e30, -1e30]);
    rows.extend((0..6_000).map(|_| vec![10.0 * normal(&mut s), normal(&mut s)]));
    let run = |e: i64| {
        let mut m = StreamPca::new(cfg(2, 1, PcaMethod::Svd, Decay::Halflife(12.0))).unwrap();
        let mut read = Vec::new();
        for x in &rows {
            let x: Vec<f64> = x.iter().map(|v| crate::sqsum::ldexp(*v, e)).collect();
            m.step(&x, &[], 1.0, 1.0);
            read.push((m.fourth.clone(), m.separated(0), m.fourth_scale));
        }
        read
    };
    let (plain, far) = (run(0), run(170));
    assert!(plain.iter().all(|r| r.2 == 0));
    let open = |r: std::ops::Range<usize>| plain[r].iter().filter(|p| p.1).count();
    assert!(open(100..200) > 50, "{}", open(100..200));
    assert_eq!(open(200..1_000), 0, "the far row shuts the gate");
    assert!(open(6_100..6_201) > 50, "and is forgotten");
    assert!(far[200].2 > 0 && far[200..260].iter().all(|r| r.2 > 0));
    assert_eq!(far.last().unwrap().2, 0, "the scale came home");
    for (i, (a, b)) in far.iter().zip(&plain).enumerate() {
        for (f, g) in a.0.iter().zip(&b.0) {
            let back = crate::sqsum::ldexp(*f, 4 * (i64::from(a.2) - 170));
            // A moment `2^-1000` of the far row's and less may round.
            assert!((back - g).abs() <= 1e-12 * g, "row {i}: {back:e} {g:e}");
        }
        assert_eq!(a.1, b.1, "row {i}");
    }
}

/// The scale is state: written only while it is not 0, so an ordinary
/// stream's state keeps its bytes, and one past the doubles continues to
/// the bit after a save and a load; a scale no row reaches is refused.
#[test]
fn the_fourth_moments_scale_is_saved_and_checked() {
    let mut s = 9u64;
    let mut m = StreamPca::new(cfg(2, 1, PcaMethod::Svd, Decay::Halflife(50.0))).unwrap();
    for _ in 0..30 {
        m.step(&[3.0 * normal(&mut s), normal(&mut s)], &[], 1.0, 1.0);
    }
    let plain = rmp_serde::to_vec_named(&m.state()).unwrap();
    assert!(!String::from_utf8_lossy(&plain).contains("fourth_scale"));
    m.step(&[1e90, 1e89], &[], 1.0, 1.0);
    assert!(m.fourth_scale > 0);
    let st = m.state();
    let mut back = StreamPca::restore(&st).unwrap();
    for _ in 0..20 {
        let x = [3.0 * normal(&mut s), normal(&mut s)];
        let (a, b) = (m.step(&x, &[], 1.0, 1.0), back.step(&x, &[], 1.0, 1.0));
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
    assert_eq!(m, back);
    let mut bad = m.clone();
    bad.fourth_scale = -1;
    assert!(StreamPca::restore(&bad.state()).is_err());
}

/// `|v|` at `v`'s largest entry: exact where it is not lost, 0 for zeros,
/// not a number where `v` has one that is not finite, and finite past the
/// range of `√(v · v)` either way.
#[test]
fn the_scaled_norm_holds_where_the_plain_one_does_not() {
    assert_eq!(scaled_norm(&[3.0, -4.0]), 5.0);
    assert_eq!(scaled_norm(&[0.0, 0.0, 0.0]), 0.0);
    assert!(scaled_norm(&[1.0, f64::INFINITY]).is_nan());
    assert!(scaled_norm(&[f64::INFINITY, 0.0]).is_nan());
    assert!(scaled_norm(&[1.0, f64::NAN]).is_nan());
    let big = scaled_norm(&[1e200, 1e200]);
    assert!((big / (1e200 * std::f64::consts::SQRT_2) - 1.0).abs() < 1e-15);
    let small = scaled_norm(&[1e-200, -1e-200]);
    assert!((small / (1e-200 * std::f64::consts::SQRT_2) - 1.0).abs() < 1e-15);
}

/// A saved state whose fourth moments' power of two is not one a stream
/// writes (below 0, or past what the doubles hold) is refused.
#[test]
fn a_state_with_a_fourth_scale_no_stream_writes_is_refused() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd, Decay::Lam(0.9))).unwrap();
    for i in 0..10 {
        let x = f64::from(i);
        m.step(&[x, x * x % 7.0, 1.0], &[], 1.0, 1.0);
    }
    assert!(StreamPca::restore(&m.state()).is_ok());
    for (what, s) in [("negative", -1), ("past the doubles", 1_000_000)] {
        let mut bad = m.clone();
        bad.fourth_scale = s;
        assert!(StreamPca::restore(&bad.state()).is_err(), "{what}");
    }
}

/// A direction whose variance has decayed to the least doubles and below has
/// none: its row is 0 and its variance 0, never a NaN (the norm of a vector
/// that underflowed to 0 is 0, not a quotient by it).
#[test]
fn a_direction_decayed_past_the_doubles_is_zero_not_not_a_number() {
    for method in [PcaMethod::Ccipca] {
        let mut m = StreamPca::new(cfg(3, 2, method, Decay::Lam(0.5))).unwrap();
        let mut s = 5u64;
        for i in 0..40 {
            let x = [uniform(&mut s), 2.0 * uniform(&mut s), uniform(&mut s)];
            m.step(&x, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        for i in 0..1500 {
            m.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
            assert!(
                m.vals.iter().chain(&m.rows).all(|v| v.is_finite()),
                "row {i}: {:?} {:?}",
                m.vals,
                m.rows
            );
        }
    }
}

fn reset_svd_counters() {
    SVD_SWEEPS.with(|c| c.set(0));
    SVD_MAX_SWEEPS.with(|c| c.set(0));
    SVD_SUBNORMALS.with(|c| c.set(0));
}

fn read_svd_counters() -> (usize, usize, u64) {
    (
        SVD_SWEEPS.with(std::cell::Cell::get),
        SVD_MAX_SWEEPS.with(std::cell::Cell::get),
        SVD_SUBNORMALS.with(std::cell::Cell::get),
    )
}

/// When the stacked matrix `S` has more rows than its rank (`n_components + 1 >= k`,
/// such as `k = 3, n_components = 2`, or any stream of rank `< q + 1`), at least
/// one singular value is zero. Its residual row must be retired at the matrix's
/// rounding floor rather than spinning to `MAX_SWEEPS` through subnormals, while
/// keeping exact oracle agreement on every live direction.
#[test]
fn svd_converges_without_sweep_cap_or_subnormals_when_rank_deficient() {
    type RankCase<'a> = (&'a str, &'a [f64], usize, f64, usize, usize);
    let cases: &[RankCase<'_>] = &[
        ("k3_r2_full", &[9.0, 2.25, 0.16], 2, 0.999, 400, 3),
        ("k3_r2_rank2", &[9.0, 2.25, 0.0], 2, 0.97, 400, 2),
        // More components than the stream's rank: the third is null, an
        // exact 0, where the sweeps before stopped on rounding noise.
        ("k4_r3_rank2", &[9.0, 2.25, 0.0, 0.0], 3, 0.97, 400, 2),
        (
            "k5_r4_full",
            &[16.0, 4.0, 1.0, 0.25, 0.04],
            4,
            0.999,
            300,
            5,
        ),
        (
            "k10_r2_rank2",
            &[9.0, 2.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            2,
            0.97,
            300,
            2,
        ),
    ];
    for (idx, &(label, spectrum, r, lam, n_rows, live)) in cases.iter().enumerate() {
        let k = spectrum.len();
        let mut m = StreamPca::new(cfg(k, r, PcaMethod::Svd, Decay::Lam(lam))).unwrap();
        let mut stream = Stream::new(spectrum, 6810 + idx as u64);
        let mut history = Vec::with_capacity(n_rows);
        reset_svd_counters();
        for _ in 0..n_rows {
            let x = stream.row();
            m.step(&x, &[], 1.0, 1.0);
            history.push((x, 1.0));
        }
        let (total_sweeps, max_sweeps, subnormals) = read_svd_counters();
        assert!(
            max_sweeps <= 12,
            "{label}: max_sweeps={max_sweeps} (total={total_sweeps}, subnormals={subnormals})"
        );
        assert_eq!(
            subnormals, 0,
            "{label}: saw {subnormals} subnormals (max_sweeps={max_sweeps})"
        );

        let (c, _) = covariance(&history, lam);
        let (values, vectors) = crate::oracle::sym_eigen(&c);
        let (dirs, vals) = m.directions();
        for j in 0..live {
            let want = values[k - 1 - j];
            assert!(
                (vals[j] - want).abs() <= 1e-12 * values[k - 1],
                "{label}: component {j} variance {} against {want}",
                vals[j]
            );
        }
        let worst = worst_alignment(dirs, k, live, &vectors);
        assert!(worst <= 1e-12, "{label}: 1 - |cos| {worst:e}");
        // A dead component holds no variance past the rows' own rounding
        // (the trace's, the separation test's floor): exact 0 where its
        // row was cancelled, the data's rounding where the rows hold some.
        let tr: f64 = vals.iter().sum();
        for (j, &v) in vals.iter().enumerate().skip(live) {
            assert!(
                v <= tr * f64::EPSILON * k as f64,
                "{label}: dead component {j} kept variance {v:e}"
            );
        }
    }

    // A direction that starts full-rank and then becomes constant under fast
    // decay keeps its decaying variance (about `1e-118` after 400 half-lives,
    // `EwDiag`'s compensated residual `d[2]` beside it), below the separation
    // test's floor, and is retired before its row's square would leave the
    // normal doubles: no sweep cap, no subnormal.
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd, Decay::Halflife(1.5))).unwrap();
    let mut s = 6819u64;
    reset_svd_counters();
    for i in 0..600 {
        let z0 = 3.0 * normal(&mut s);
        let z1 = 1.5 * normal(&mut s);
        let z2 = if i < 20 {
            1.0 + 0.4 * normal(&mut s)
        } else {
            1.0
        };
        m.step(&[z0, z1, z2], &[], 1.0, 1.0);
    }
    let (_, max_sweeps, subnormals) = read_svd_counters();
    assert!(
        max_sweeps <= 12,
        "decaying_dead: max_sweeps={max_sweeps}, subnormals={subnormals}"
    );
    assert_eq!(subnormals, 0, "decaying_dead: saw {subnormals} subnormals");
    let vals = m.directions().1;
    let tr: f64 = vals.iter().sum();
    assert!(vals[2] <= tr * f64::EPSILON * 3.0, "{vals:?}");
    assert!(!m.separated(2));
}

/// Both sides of `orthogonalize_rows`'s rounding floor `tol^2 * scale`:
/// a dependent row below the floor is retired cleanly without spinning or forming
/// subnormals, a live row above the floor is kept and orthogonalized, and tiny
/// overall scales near `f64::MIN_POSITIVE` neither underflow the floor into a
/// subnormal nor spin on an underflowed squared norm.
#[test]
fn orthogonalize_rows_zero_floor_both_sides_of_threshold() {
    let k = 3;
    let tol = f64::EPSILON * k as f64;
    let tol2 = tol * tol;

    // 1. Below floor: 3 orthogonal rows of lengths (3.0, 1.5, 0.4) plus a 4th
    //    row in their span with squared length `0.25 * floor`. Must retire to
    //    exact zero in 1 sweep with 0 subnormals, leaving the live rows untouched.
    let base_scale = 9.0 + 2.25 + 0.16;
    let floor = base_scale * tol2;
    let below_len = (0.25 * floor).sqrt();
    let mut s_below = vec![
        3.0,
        0.0,
        0.0,
        0.0,
        1.5,
        0.0,
        0.0,
        0.0,
        0.4,
        below_len / 3.0f64.sqrt(),
        below_len / 3.0f64.sqrt(),
        below_len / 3.0f64.sqrt(),
    ];
    reset_svd_counters();
    orthogonalize_rows(&mut s_below, 4, k);
    let (_, max_sweeps, subnormals) = read_svd_counters();
    assert!(max_sweeps <= 2, "below floor took {max_sweeps} sweeps");
    assert_eq!(subnormals, 0, "below floor saw {subnormals} subnormals");
    // The live rows move by the dependent row's rounding alone.
    for (a, b) in s_below[0..9]
        .iter()
        .zip([3.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.4])
    {
        assert!((a - b).abs() <= 1e-30, "{:?}", &s_below[0..9]);
    }
    assert_eq!(&s_below[9..12], &[0.0, 0.0, 0.0]);

    // 2. Above floor: 3 orthogonal directions rotated by a random orthogonal
    //    matrix where the smallest genuine direction has squared length
    //    `1e4 * floor` (length `100 * tol * sqrt(scale)`, ~2.2e-13 beside 3.0).
    //    Must NOT be flushed; its singular value must survive accurately.
    let mut seed = 68123u64;
    let q = basis(k, &mut seed);
    let small_len = (1e4 * floor).sqrt();
    let lens = [3.0, 1.5, small_len];
    // Mix the three orthogonal rows with a known non-trivial left rotation so
    // Jacobi genuinely rotates them back to the true singular values.
    let mix = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
    let mut s_above = vec![0.0; 3 * k];
    for i in 0..3 {
        for j in 0..3 {
            let coef = mix[i][j] * lens[j];
            for c in 0..k {
                s_above[i * k + c] += coef * q[j][c];
            }
        }
    }
    reset_svd_counters();
    orthogonalize_rows(&mut s_above, 3, k);
    let (_, max_sweeps, subnormals) = read_svd_counters();
    assert!(max_sweeps <= 10, "above floor took {max_sweeps} sweeps");
    assert_eq!(subnormals, 0, "above floor saw {subnormals} subnormals");
    let mut norms: Vec<f64> = (0..3)
        .map(|i| dot(row(&s_above, i, k), row(&s_above, i, k)))
        .collect();
    norms.sort_by(|a, b| b.total_cmp(a));
    assert!((norms[0] - 9.0).abs() <= 1e-12 * 9.0, "{norms:?}");
    assert!((norms[1] - 2.25).abs() <= 1e-12 * 2.25, "{norms:?}");
    assert!(
        (norms[2] - small_len * small_len).abs() <= 1e-2 * (small_len * small_len),
        "small genuine direction was lost: got {:e}, want {:e}",
        norms[2],
        small_len * small_len
    );

    // 3. Tiny overall scale below `f64::MIN_POSITIVE / tol^2` (~5e-278):
    //    `scale * tol^2` would underflow to a subnormal if unguarded.
    let tiny = 1e-145;
    let mut s_tiny = vec![
        3.0 * tiny,
        0.5 * tiny,
        -0.2 * tiny,
        -0.4 * tiny,
        1.5 * tiny,
        0.3 * tiny,
        0.1 * tiny,
        -0.2 * tiny,
        0.4 * tiny,
        1.2 * tiny,
        -0.7 * tiny,
        0.5 * tiny,
    ];
    let before_tiny: f64 = s_tiny.iter().map(|v| v * v).sum();
    reset_svd_counters();
    orthogonalize_rows(&mut s_tiny, 4, k);
    let (_, max_sweeps, subnormals) = read_svd_counters();
    let after_tiny: f64 = s_tiny.iter().map(|v| v * v).sum();
    assert!(max_sweeps <= 12, "tiny scale took {max_sweeps} sweeps");
    assert_eq!(subnormals, 0, "tiny scale saw {subnormals} subnormals");
    assert!(
        (before_tiny - after_tiny).abs() <= 1e-12 * before_tiny,
        "tiny scale Frobenius drift: {before_tiny:e} -> {after_tiny:e}"
    );

    // 4. Underflowed row whose entries are nonzero (~1e-200) so `dot(rr, rr) == 0.0`
    //    while `dot(rp, rr) != 0.0`: must flush to exact zero without spinning.
    let mut s_under = vec![3.0, 0.0, 0.0, 0.0, 1.5, 0.0, 1e-200, 1e-200, 1e-200];
    reset_svd_counters();
    orthogonalize_rows(&mut s_under, 3, k);
    let (_, max_sweeps, _) = read_svd_counters();
    assert!(max_sweeps <= 2, "underflowed row took {max_sweeps} sweeps");
    assert_eq!(&s_under[6..9], &[0.0, 0.0, 0.0]);
}

/// Every direction is a unit row at every scale a variance passes on its
/// way to 0, so each state saved loads: rows that repeat after a spread
/// decay it through the least doubles, and a spread that small to begin with
/// starts there. 2.2.0 divided a direction by a length taken from a square
/// below the normal doubles.
#[test]
fn a_direction_is_a_unit_row_down_to_the_least_variance() {
    let mut tiny = 0;
    for method in [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja] {
        for (scale, spread) in [(1.0, 40), (1e-80, 40), (1e-155, 90), (1e-160, 90)] {
            let mut m = StreamPca::new(cfg(3, 2, method, Decay::Lam(0.5))).unwrap();
            let mut s = 5u64;
            for i in 0..1200 {
                let x: Vec<f64> = if i < spread {
                    (0..3).map(|_| scale * normal(&mut s)).collect()
                } else {
                    vec![scale; 3]
                };
                m.step(&x, &[], 1.0, 1.0);
                tiny += usize::from(m.vals.iter().any(|v| *v > 0.0 && *v < 1e-154));
                match StreamPca::restore(&m.state()) {
                    Ok(back) => assert_eq!(back, m, "{method:?} at {scale}, row {i}"),
                    Err(e) => panic!("{method:?} at {scale}, row {i}: {e} {m:?}"),
                }
            }
        }
    }
    assert!(tiny > 1000, "{tiny}");
}

/// A direction 2.2.0 left off a unit row at a variance whose square is below
/// the normal doubles loads as the unit row it stands for; one at a variance
/// above them, or in a state of this build, is damage, and a unit row is kept
/// to the bit.
#[test]
fn a_direction_off_a_unit_row_loads_only_at_a_variance_that_small() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Ccipca, Decay::Halflife(20.0))).unwrap();
    let mut s = 5u64;
    for _ in 0..50 {
        m.step(
            &[normal(&mut s), normal(&mut s), normal(&mut s)],
            &[],
            1.0,
            1.0,
        );
    }
    let unit = m.rows.clone();
    let least = f64::MIN_POSITIVE.sqrt();
    m.vals[1] = 0.9 * least;
    let of_2_2_0 = |m: &StreamPca| State {
        schema_version: 75,
        ..m.state()
    };
    assert_eq!(StreamPca::restore(&of_2_2_0(&m)).unwrap(), m);
    for v in &mut m.rows[3..6] {
        *v *= 0.9;
    }
    assert!(StreamPca::restore(&m.state()).is_err());
    let back = StreamPca::restore(&of_2_2_0(&m)).unwrap();
    for (a, b) in back.rows.iter().zip(&unit) {
        assert!((a - b).abs() < 1e-15, "{a} {b}");
    }
    assert_eq!(back.rows[..3], unit[..3]);
    m.vals[1] = 1.1 * least;
    assert!(StreamPca::restore(&of_2_2_0(&m)).is_err());
    m.vals[1] = 0.9 * least;
    m.rows[4] = f64::INFINITY;
    assert!(StreamPca::restore(&of_2_2_0(&m)).is_err());
}
