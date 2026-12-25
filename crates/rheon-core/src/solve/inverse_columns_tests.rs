//! `A⁻¹`'s diagonal from the columns of `L⁻¹` against the exact diagonal of
//! the same factor (`crate::oracle::exact::InverseDiagonal`, floats of 320
//! bits that share no arithmetic with either form), beside the full solve's
//! (docs/PLAN.md task 747). The systems are the ones a wide `ewridge`
//! solves in its warm-up: the correlation form of a centred Gram of `n`
//! rows under a ridge of `1e-6`, with the rows near the columns' count,
//! where the Gram is close to singular and the diagonal is large.

use super::*;
use crate::oracle::exact::InverseDiagonal;

/// A seeded generator of standard normals (an LCG through Box-Muller).
pub(crate) struct Normal(pub u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub(crate) fn next(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

/// How a wide stream's features hang together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Design {
    /// Independent features.
    Iid,
    /// Five common factors and a tenth of own noise: every pair of
    /// features correlated near 0.99.
    Factors,
    /// The lags of one persistent series (an AR(1) at 0.98): a feature
    /// correlated 0.98 with its neighbour.
    Lags,
    /// Independent features on scales from `1e-3` to `1e3`, and each
    /// eighth one the sum of its two neighbours but for a part in `1e7`.
    Collinear,
}

pub(crate) const DESIGNS: [Design; 4] = [
    Design::Iid,
    Design::Factors,
    Design::Lags,
    Design::Collinear,
];

/// `n` rows of `k` features, row-major.
pub(crate) fn rows(design: Design, n: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut g = Normal(seed);
    let mut x = vec![0.0; n * k];
    match design {
        Design::Iid => x.iter_mut().for_each(|v| *v = g.next()),
        Design::Factors => {
            let load: Vec<f64> = (0..5 * k).map(|_| g.next()).collect();
            for r in 0..n {
                let f: Vec<f64> = (0..5).map(|_| g.next()).collect();
                for j in 0..k {
                    let common: f64 = (0..5).map(|a| load[5 * j + a] * f[a]).sum();
                    x[r * k + j] = common + 0.1 * g.next();
                }
            }
        }
        Design::Lags => {
            let mut series = vec![0.0; n + k];
            let mut level = 0.0;
            for v in series.iter_mut() {
                level = 0.98 * level + g.next();
                *v = level;
            }
            for r in 0..n {
                for j in 0..k {
                    x[r * k + j] = series[r + k - 1 - j];
                }
            }
        }
        Design::Collinear => {
            let scale: Vec<f64> = (0..k)
                .map(|j| 10f64.powf(-3.0 + 6.0 * (j as f64 / (k - 1) as f64)))
                .collect();
            for r in 0..n {
                for j in 0..k {
                    x[r * k + j] = scale[j] * g.next();
                }
                for j in (8..k - 1).step_by(8) {
                    x[r * k + j] = x[r * k + j - 1] + x[r * k + j + 1] + 1e-7 * scale[j] * g.next();
                }
            }
        }
    }
    x
}

/// The system a wide `ewridge` solves from `n` rows `x` of `k` features
/// with weights decaying by `decay` a row: the centred Gram in correlation
/// form with `ridge` on its diagonal, row-major.
pub(crate) fn system(x: &[f64], n: usize, k: usize, decay: f64, ridge: f64) -> Vec<f64> {
    let w: Vec<f64> = (0..n).map(|r| decay.powi((n - 1 - r) as i32)).collect();
    let total: f64 = w.iter().sum();
    let mean: Vec<f64> = (0..k)
        .map(|j| (0..n).map(|r| w[r] * x[r * k + j]).sum::<f64>() / total)
        .collect();
    let d = faer::Mat::from_fn(n, k, |r, j| {
        (w[r] / total).sqrt() * (x[r * k + j] - mean[j])
    });
    let c = d.transpose() * &d;
    let sd: Vec<f64> = (0..k).map(|j| c[(j, j)].sqrt()).collect();
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let v = c[(i, j)] / (sd[i] * sd[j]) + if i == j { ridge } else { 0.0 };
            a[i * k + j] = v;
            a[j * k + i] = v;
        }
    }
    a
}

/// One case's errors against the exact diagonal, in units of the exact
/// entry's last place: the largest and the root mean square over the
/// entries, of the full solve's (`.0`) and the columns' (`.1`), and the
/// largest distance between the two forms.
pub(crate) struct Errors {
    pub worst: (f64, f64),
    pub rms: (f64, f64),
    pub apart: f64,
}

/// A double's last place: the gap to the next one above its magnitude.
pub(crate) fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

pub(crate) fn errors(f: &SpdFactor) -> Errors {
    let k = f.order();
    let exact = InverseDiagonal::of_factor(&f.lower_columns(), k);
    let (full, cols) = (f.inverse_diagonal(k), f.inverse_diagonal_columns());
    let (mut worst, mut sq, mut apart) = ((0f64, 0f64), (0f64, 0f64), 0f64);
    for i in 0..k {
        let u = ulp(exact.at(i));
        let (a, b) = (exact.off(i, full[i]) / u, exact.off(i, cols[i]) / u);
        worst = (worst.0.max(a), worst.1.max(b));
        sq = (sq.0 + a * a, sq.1 + b * b);
        apart = apart.max((full[i] - cols[i]).abs() / u);
    }
    Errors {
        worst,
        rms: ((sq.0 / k as f64).sqrt(), (sq.1 / k as f64).sqrt()),
        apart,
    }
}

/// The oracle is the definition: on a factor small enough to invert by
/// hand, and against faer's LU of `L Lᵀ` on one that is not, which shares
/// no arithmetic with the substitution.
#[test]
fn the_exact_diagonal_is_the_inverses() {
    // L = [[2, 0], [1, 4]]: L⁻¹ = [[1/2, 0], [−1/8, 1/4]], so the diagonal
    // of L⁻ᵀ L⁻¹ is (1/4 + 1/64, 1/16).
    let exact = InverseDiagonal::of_factor(&[2.0, 1.0, 4.0], 2);
    assert_eq!(exact.at(0), 0.25 + 1.0 / 64.0);
    assert_eq!(exact.at(1), 1.0 / 16.0);
    assert_eq!(exact.off(0, 0.25), 1.0 / 64.0);
    assert_eq!(exact.share(1, 4.0), 0.75);
    assert_eq!(exact.share(1, 32.0), 0.0);
    assert_eq!(exact.share(1, -1.0), 1.0);
    assert_eq!(exact.share_off(1, 4.0, 0.5), 0.25);
    assert_eq!(exact.edf(1.0, &[0.0, 4.0]), 2.75);
    assert_eq!(exact.edf_off(1.0, &[0.0, 4.0], 3.0), 0.25);

    let (n, k) = (40, 24);
    let a = system(&rows(Design::Iid, n, k, 5), n, k, 1.0, 1e-3);
    let f = SpdFactor::of(&a, k).expect("positive definite");
    let exact = InverseDiagonal::of_factor(&f.lower_columns(), k);
    let lu = crate::oracle::inverse(&a);
    for i in 0..k {
        let want = lu[i * k + i];
        assert!(
            (exact.at(i) / want - 1.0).abs() < 1e-10,
            "{i}: {} vs {want}",
            exact.at(i)
        );
    }
}

/// The sum of squares is the sum of the squares as rounded, to a rounding
/// of the sum: against the exactly rounded sum of the same squares
/// (`crate::oracle::sum`) it is within one last place on columns of every
/// length about the eights, where a plain running sum of a thousand of them
/// is several off.
#[test]
fn the_sum_of_squares_is_within_a_rounding() {
    let mut g = Normal(17);
    let mut plain_worst = 0f64;
    for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 100, 255, 1000, 1003] {
        for scale in [1.0, 1e-9, 3e7] {
            let v: Vec<f64> = (0..n).map(|_| scale * g.next() * g.next().exp()).collect();
            let want = crate::oracle::sum(v.iter().map(|x| x * x));
            let got = sum_squares(&v);
            assert!(
                (got - want).abs() <= ulp(want),
                "{n} squares at {scale}: {got} vs {want}"
            );
            let plain: f64 = v.iter().map(|x| x * x).sum();
            if n > 0 {
                plain_worst = plain_worst.max((plain - want).abs() / ulp(want));
            }
        }
    }
    assert!(plain_worst >= 3.0, "a plain sum's worst: {plain_worst}");
    assert_eq!(sum_squares(&[]), 0.0);
    assert_eq!(sum_squares(&[3.0]), 9.0);
    // Exact where every square and sum is: the definition.
    let ints: Vec<f64> = (1..=40).map(f64::from).collect();
    assert_eq!(sum_squares(&ints), 22140.0);
}

/// On a factor of any order the columns' diagonal is the full solve's to
/// rounding, at one band and at several, with the band's edge inside.
#[test]
fn the_columns_give_the_diagonal_at_every_order() {
    for k in [1usize, 2, 5, 48, 95, 96, 97, 145, 255, 256, 257, 300] {
        let n = k + k / 4 + 3;
        let a = system(&rows(Design::Iid, n, k, 9 + k as u64), n, k, 1.0, 1e-6);
        let f = SpdFactor::of(&a, k).expect("positive definite");
        let (full, cols) = (f.inverse_diagonal(k), f.inverse_diagonal_columns());
        assert_eq!(cols.len(), k);
        for i in 0..k {
            assert!(
                (cols[i] / full[i] - 1.0).abs() < 1e-9,
                "k {k}, entry {i}: {} vs {}",
                cols[i],
                full[i]
            );
        }
        // The last entry is one square, `1 / l_kk²`, exactly as formed.
        let l = f.lower_columns();
        let last = 1.0 / l[l.len() - 1];
        assert!((cols[k - 1] / (last * last) - 1.0).abs() < 1e-15, "k {k}");
    }
}

/// The diagonal's bits do not follow the pool's size, on either side of
/// the order where the columns are first cut into bands and of the cut
/// where `ewridge` takes it.
#[test]
fn the_columns_diagonal_is_the_same_in_every_pool() {
    for k in [95usize, 96, 97, 255, 256, 300, 400] {
        let n = k + 40;
        let a = system(&rows(Design::Lags, n, k, 3), n, k, 0.999, 1e-6);
        let f = SpdFactor::of(&a, k).expect("positive definite");
        let alone = {
            let _one = crate::pieces::Sequential::enter();
            f.inverse_diagonal_columns()
        };
        for threads in [1usize, 3, 8] {
            let pool = crate::test_pool::pool(threads);
            let got = pool.install(|| f.inverse_diagonal_columns());
            assert!(
                got.iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "k {k}, {threads} threads"
            );
        }
    }
}

/// Errors pooled over a grid of systems, in the exact entries' last
/// places: the full solve's (`.0`) and the columns' (`.1`).
struct Pooled {
    worst: (f64, f64),
    rms: (f64, f64),
}

/// Each design at each of `orders` columns and `rows_per_column` rows a
/// column -- from fewer rows than columns, a singular Gram held up by the
/// ridge alone, to twice as many -- over `seeds` streams, each cell
/// printed.
fn pooled(orders: &[usize], rows_per_column: &[f64], seeds: u64) -> Pooled {
    let (mut worst, mut sq, mut cells) = ((0f64, 0f64), (0f64, 0f64), 0f64);
    for &k in orders {
        for design in DESIGNS {
            for &ratio in rows_per_column {
                let n = (ratio * k as f64) as usize;
                let (mut w, mut s, mut apart) = ((0f64, 0f64), (0f64, 0f64), 0f64);
                for seed in 0..seeds {
                    let x = rows(design, n, k, 41 + k as u64 + 1000 * seed);
                    let a = system(&x, n, k, 0.5f64.powf(1.0 / k as f64), 1e-6);
                    let f = SpdFactor::of(&a, k).expect("positive definite");
                    let e = errors(&f);
                    w = (w.0.max(e.worst.0), w.1.max(e.worst.1));
                    s = (s.0 + e.rms.0 * e.rms.0, s.1 + e.rms.1 * e.rms.1);
                    apart = apart.max(e.apart);
                }
                eprintln!(
                    "k {k:4} {design:?} n/k {ratio}: worst {:.2} -> {:.2}, rms {:.2} -> {:.2}, \
                     apart {apart:.0}",
                    w.0,
                    w.1,
                    (s.0 / seeds as f64).sqrt(),
                    (s.1 / seeds as f64).sqrt(),
                );
                worst = (worst.0.max(w.0), worst.1.max(w.1));
                sq = (sq.0 + s.0, sq.1 + s.1);
                cells += seeds as f64;
            }
        }
    }
    let rms = ((sq.0 / cells).sqrt(), (sq.1 / cells).sqrt());
    eprintln!(
        "pooled: worst {:.2} -> {:.2}, rms {:.3} -> {:.3}",
        worst.0, worst.1, rms.0, rms.1
    );
    Pooled { worst, rms }
}

/// The columns' diagonal is no farther from the exact one than the full
/// solve's: over the four designs at the cut, with 0.8, 1.1 and 2 rows a
/// column, its root-mean-square error is at most the full solve's, and its
/// largest is under 32 last places. Measured on arm64, the full solve's
/// against the columns': root mean square 1.94 and 1.49, largest 14.6 and
/// 11.0. The largest is one entry's draw, so it is held to a bound and not
/// to the other form's: cell by cell either form can have the larger one,
/// by under 4 last places in the 56 cells measured (the columns' in 8 of
/// them, and the larger root mean square in 3): each error is a few
/// roundings of a substitution at the factor's condition, which the two
/// share.
#[test]
fn the_columns_are_no_farther_from_the_exact_diagonal() {
    let pool = crate::test_pool::pool(4);
    let p = pool.install(|| pooled(&[WIDE_SHARES], &[0.8, 1.1, 2.0], 1));
    assert!(p.rms.1 <= p.rms.0, "rms {:?}", p.rms);
    assert!(p.worst.1 < 32.0, "worst {:?}", p.worst);
}

/// [`the_columns_are_no_farther_from_the_exact_diagonal`] over six streams
/// a cell at 256 and 300 columns, and one at 500 and 1,000. Measured on
/// arm64, the full solve's against the columns': at 256 and 300 a root
/// mean square of 1.99 and 1.55 last places and a largest of 83 and 30; at
/// 500, 1.87 and 1.34, 14.8 and 8.2; at 1,000, 2.87 and 1.56, 79 and 11.
#[test]
#[ignore = "extended: the exact diagonals of 164 systems of up to 1,000 columns in 320-bit floats"]
fn the_columns_are_no_farther_from_the_exact_diagonal_wide() {
    let pool = crate::test_pool::pool(4);
    pool.install(|| {
        for p in [
            pooled(&[256, 300], &[0.8, 1.1, 2.0], 6),
            pooled(&[500], &[0.8, 1.1, 2.0], 1),
            pooled(&[1000], &[0.8, 1.1], 1),
        ] {
            assert!(p.rms.1 <= p.rms.0, "rms {:?}", p.rms);
            assert!(p.worst.1 < 64.0, "worst {:?}", p.worst);
        }
    });
}

/// A sum of squares keeps what plain addition rounds away, in the eight
/// running sums, in their join and in the rest: `1 + n·2⁻⁵⁴`, each term
/// after the 1 under half a last place of it, to within one last place.
#[test]
fn a_sum_of_squares_keeps_what_each_addition_rounds_away() {
    let tiny = (-27.0f64).exp2();
    let check = |v: &[f64]| {
        let n = v.iter().filter(|&&x| x == tiny).count();
        let want = 1.0 + n as f64 * (-54.0f64).exp2();
        let got = sum_squares(v);
        assert!(
            (got - want).abs() <= f64::EPSILON,
            "{} values: {got:e} against {want:e}",
            v.len()
        );
    };
    // Lane 0 of the eights holds the 1; the join adds the other lanes to it.
    let mut v = vec![tiny; 8];
    v[0] = 1.0;
    check(&v);
    // The rest, past the eights, added one at a time.
    let mut v = vec![0.0; 15];
    v[8] = 1.0;
    v[9..].fill(tiny);
    check(&v);
    // Long lanes, each of which must carry its own.
    let mut v = vec![tiny; 8 * 4000];
    v[..8].fill(0.0);
    v[0] = 1.0;
    check(&v);
    // What a lane still owes is taken off at the join: here the sum, halfway
    // between two doubles, rounds to the even one, 1.
    let mut v = vec![0.0; 24];
    (v[0], v[8], v[16]) = (1.0, tiny, tiny);
    assert_eq!(sum_squares(&v), 1.0);
}
