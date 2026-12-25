//! The descent's kernels against the serial sweep, to the bit.

use super::*;

/// The sweep as one chain of subtractions per coordinate: `rho` is
/// `d_i` with the terms `c_ij b_j` taken off in the order `j` runs,
/// the coefficients this sweep has set first (`j < i`), then the
/// starting ones (`j > i`). The order every sweep of the model holds to
/// the bit; read from `c`'s row `i`, never a column.
fn cd_sweep_serial(
    c: &[f64],
    k: usize,
    d: &[f64],
    s: &[f64],
    l1: f64,
    l2: f64,
    b: &mut [f64],
) -> f64 {
    let mut max_delta: f64 = 0.0;
    for i in 0..k {
        if s[i] <= 0.0 {
            b[i] = 0.0;
            continue;
        }
        let mut rho = d[i];
        for j in 0..i {
            rho -= c[i * k + j] * b[j];
        }
        for j in i + 1..k {
            rho -= c[i * k + j] * b[j];
        }
        let denom = c[i * k + i] + l2;
        let newb = if rho > l1 {
            (rho - l1) / denom
        } else if rho < -l1 {
            (rho + l1) / denom
        } else {
            0.0
        };
        max_delta = max_delta.max((newb - b[i]).abs());
        b[i] = newb;
    }
    max_delta
}

/// What the descent's symmetry check calls a transpose: the same bits
/// at `(i, j)` and `(j, i)`, one bit off or a NaN's payload off is not,
/// and a slice that is not `k × k` is not.
#[test]
fn is_symmetric_compares_bits_across_the_diagonal() {
    let k = 6;
    let (c, _) = dense_problem(k, 4, 0.3);
    assert!(is_symmetric(&c, k));
    assert!(is_symmetric(&[], 0));
    assert!(!is_symmetric(&c[1..], k));
    assert!(!is_symmetric(&c, k - 1));
    let mut off = c.clone();
    off[4 * k + 1] = f64::from_bits(off[4 * k + 1].to_bits() ^ 1);
    assert!(!is_symmetric(&off, k));
    let mut signed = c.clone();
    (signed[2 * k + 5], signed[5 * k + 2]) = (0.0, -0.0);
    assert!(!is_symmetric(&signed, k), "+0 and -0 are different bits");
    let mut nan = c.clone();
    nan[2 * k + 4] = f64::from_bits(0x7ff8_0000_0000_0001);
    nan[4 * k + 2] = f64::from_bits(0x7ff8_0000_0000_0002);
    assert!(!is_symmetric(&nan, k), "payloads differ");
    nan[4 * k + 2] = nan[2 * k + 4];
    assert!(is_symmetric(&nan, k));
}

/// The correlations the descent reads are their own transpose to the
/// bit, with and without an intercept, with a feature of no spread (its
/// row and column the identity's) and a collinear pair: the sweeps take
/// a column of `c` for a row.
#[test]
fn the_correlations_the_descent_reads_are_their_own_transpose_to_the_bit() {
    let k = 9;
    for fit_intercept in [true, false] {
        let mut c = cfg(k, 1, vec![0.1, 0.01]);
        c.fit_intercept = fit_intercept;
        c.decay = Decay::Halflife(40.0);
        let mut m = Lasso::new(c).unwrap();
        let mut st = 5u64;
        for i in 0..80 {
            let mut x: Vec<f64> = (0..k).map(|_| lcg(&mut st) + 0.3).collect();
            x[3] = 0.0;
            x[6] = 2.0 * x[5] - 0.1;
            let y = x[0] - 0.5 * x[1] + 0.05 * lcg(&mut st);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let readers = m.acc.grams.readers(0);
        let (corr, _, s, _) = m.standardized(&m.acc.grams.grams[0], &m.acc.cross, &readers);
        assert!(
            s[3] <= 0.0,
            "a feature with no spread, intercept {fit_intercept}"
        );
        assert!(is_symmetric(&corr, k), "intercept {fit_intercept}");
    }
}

/// A correlation-form problem of `k` features: a unit-diagonal matrix
/// with small seeded off-diagonals (symmetric), a right-hand side with
/// a few strong entries, and scales with two zeros.
fn sparse_problem(k: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut st = seed;
    let mut c = vec![0.0; k * k];
    for i in 0..k {
        c[i * k + i] = 1.0;
        for j in 0..i {
            let v = 0.2 * lcg(&mut st);
            c[i * k + j] = v;
            c[j * k + i] = v;
        }
    }
    let d: Vec<f64> = (0..k)
        .map(|i| {
            if i % 7 == 0 {
                0.8 * lcg(&mut st)
            } else {
                0.05 * lcg(&mut st)
            }
        })
        .collect();
    let mut s = vec![1.0; k];
    s[3] = 0.0;
    s[k - 2] = 0.0;
    (c, d, s)
}

/// `descend` by its definition: sweeps of `sweep` and, where the problem is
/// `definite`, the exact step ([`face::step`]) after each one [`face::due`]
/// calls for it; whether it settled at finite coefficients.
#[allow(clippy::too_many_arguments)]
fn descend_plain(
    mut sweep: impl FnMut(&mut [f64]) -> f64,
    c: &[f64],
    k: usize,
    d: &[f64],
    l1: f64,
    b: &mut [f64],
    limit: f64,
    definite: bool,
) -> bool {
    let (mut before, mut since, mut systems) = (f64::NAN, None, 1);
    for at in 0..100 {
        let delta = sweep(b);
        if crate::gramfit::settled(delta, limit) {
            // At 90 features the dense `c` is not positive semidefinite and
            // one penalty's descent runs to infinities: settled, not
            // converged (LASSO-1).
            return crate::gramfit::finite(b);
        }
        since = since.map(|s: u32| s + 1);
        if definite && face::due(since, k, b, (before, delta), limit) {
            if at >= 25 {
                systems = (2 * systems).min(k as u32);
            }
            face::step(c, k, d, (l1, 0.0), false, b, systems);
            since = Some(0);
        }
        before = delta;
    }
    false
}

/// `descend` over a wide, sparse path (100 features, two held, starts
/// with most coefficients zero) is the split sweep's plain definition,
/// every term in its order and no zero column left out, to the bit:
/// the sweeps counted alike.
#[test]
fn descend_over_a_wide_path_is_the_split_descent_to_the_bit() {
    let k = 100;
    let (c, d, s) = sparse_problem(k, 5);
    let limit = crate::gramfit::sweep_tol(1e-10, 1.0, &d);
    let mut dense = vec![0.0; k];
    let mut sparse = vec![0.0; k];
    let mut support = Support::default();
    for (l1, definite) in [0.4, 0.15, 0.05, 0.01, 0.0].map(|l| (l, l < 0.1)) {
        let converged_dense = descend_plain(
            |b| split::cd_sweep_split_plain::<false>(&c, k, &d, &s, (l1, 0.0), b),
            &c,
            k,
            &d,
            l1,
            &mut dense,
            limit,
            definite,
        );
        let converged = descend(
            &c,
            k,
            &d,
            &s,
            (l1, 0.0),
            false,
            &mut sparse,
            100,
            limit,
            definite,
            &mut support,
        );
        assert_eq!(converged, converged_dense, "l1 {l1}");
        for i in 0..k {
            assert_eq!(
                dense[i].to_bits(),
                sparse[i].to_bits(),
                "l1 {l1}, coefficient {i}"
            );
        }
    }
    // The zero start read `c`'s finiteness, so zero columns were left
    // out: the bits above are the skip's.
    assert_eq!(support.finite, Some(true));
}

/// A symmetric problem of `k` features with a dense `c`: off-diagonals
/// as large as `spread` (a correlation-like matrix at 0.2, a rougher
/// one past it), a unit diagonal, and a right-hand side of every size.
fn dense_problem(k: usize, seed: u64, spread: f64) -> (Vec<f64>, Vec<f64>) {
    let mut st = seed;
    let mut c = vec![0.0; k * k];
    for i in 0..k {
        c[i * k + i] = 1.0;
        for j in 0..i {
            let v = spread * lcg(&mut st);
            c[i * k + j] = v;
            c[j * k + i] = v;
        }
    }
    let d: Vec<f64> = (0..k).map(|_| 0.7 * lcg(&mut st)).collect();
    (c, d)
}

/// Runs `sweeps` sweeps of both forms from the same start and asserts
/// the coefficients and the move reported match to the bit after each.
#[allow(clippy::too_many_arguments)]
fn chains_match_serial(
    c: &[f64],
    k: usize,
    d: &[f64],
    s: &[f64],
    start: &[f64],
    pens: (f64, f64),
    sweeps: usize,
    what: &str,
) {
    let mut serial = start.to_vec();
    let mut chains = start.to_vec();
    let mut acc = Vec::new();
    for sweep in 0..sweeps {
        let a = cd_sweep_serial(c, k, d, s, pens.0, pens.1, &mut serial);
        let b = cd_sweep::<false>(c, k, d, s, pens.0, pens.1, &mut chains, &mut acc);
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}, k {k}, sweep {sweep}: the move"
        );
        for i in 0..k {
            assert_eq!(
                serial[i].to_bits(),
                chains[i].to_bits(),
                "{what}, k {k}, sweep {sweep}, coefficient {i}"
            );
        }
    }
}

/// The two chains are the serial sweep's bits: coefficients and move
/// after every sweep, from a dense start and from zeros, at every size
/// around the shortest runs and the vector widths, at penalties that
/// keep the fit sparse and that let it fill in, with ridge, and with
/// features held at scale 0 first, last, in a row and apart.
#[test]
fn the_two_chains_are_the_serial_sweep_to_the_bit() {
    for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100] {
        for (seed, spread) in [(3u64, 0.2), (8, 0.5)] {
            let (c, d) = dense_problem(k, seed + k as u64, spread);
            for held in [
                vec![],
                vec![0],
                vec![k - 1],
                vec![0, 1, 2],
                vec![1, k / 2, k - 1],
            ] {
                let mut s = vec![1.0; k];
                for &h in held.iter().filter(|&&h| h < k) {
                    s[h] = 0.0;
                }
                let mut dense_start = vec![0.0; k];
                for (i, v) in dense_start.iter_mut().enumerate() {
                    *v = 0.01 * (i as f64 + 1.0) * if i % 3 == 0 { -1.0 } else { 1.0 };
                }
                for start in [vec![0.0; k], dense_start] {
                    for pens in [(0.3, 0.0), (0.05, 0.0), (0.02, 0.01), (0.0, 0.0)] {
                        chains_match_serial(&c, k, &d, &s, &start, pens, 12, "dense");
                    }
                }
            }
        }
    }
}

/// Signed zeros in `c`, `d` and the start, a NaN and an infinity in `c`
/// (symmetric: a column is a row), and a `-0.0` where a coefficient is
/// held: the operations are the serial sweep's on the same operands, so
/// the bits are, NaN fallout included.
#[test]
fn the_two_chains_keep_signed_zeros_and_non_finite_entries_to_the_bit() {
    let k = 40;
    let (c0, d0) = dense_problem(k, 17, 0.3);
    let mut s = vec![1.0; k];
    s[5] = 0.0;
    s[6] = 0.0;
    let mut zeros = c0.clone();
    let mut d_zero = d0.clone();
    for i in 0..k {
        for j in 0..i {
            if (i + 2 * j) % 5 == 0 {
                let v = if (i + j) % 2 == 0 { -0.0 } else { 0.0 };
                zeros[i * k + j] = v;
                zeros[j * k + i] = v;
            }
        }
        if i % 3 == 0 {
            d_zero[i] = -0.0;
        }
    }
    let mut start = vec![0.0; k];
    for (i, v) in start.iter_mut().enumerate() {
        if i % 4 == 1 {
            *v = -0.0;
        } else if i % 9 == 0 {
            *v = 0.3;
        }
    }
    for pens in [(0.2, 0.0), (0.0, 0.0), (0.05, 0.02)] {
        chains_match_serial(&zeros, k, &d_zero, &s, &start, pens, 10, "signed zeros");
    }
    for (at, bad) in [
        (1, 30, f64::NAN),
        (0, 9, f64::INFINITY),
        (20, 5, f64::NEG_INFINITY),
        (5, 20, f64::NAN),
    ]
    .map(|(i, j, v)| ((i, j), v))
    {
        let mut c = c0.clone();
        c[at.0 * k + at.1] = bad;
        c[at.1 * k + at.0] = bad;
        chains_match_serial(&c, k, &d0, &s, &start, (0.05, 0.0), 6, "non-finite");
    }
    let mut d_nan = d0.clone();
    d_nan[7] = f64::NAN;
    chains_match_serial(&c0, k, &d_nan, &s, &start, (0.05, 0.0), 6, "NaN in d");
}

/// `descend` over a path on a dense problem: the serial descent's
/// bits below 40 features (the chained sweep, through 39), the split
/// sweep's plain definition's from 40, the sweeps counted alike, the
/// penalties from strong to none, at 39, 40 and 41 and well to each
/// side. The floor is written here as a number, not read from
/// [`split::SPLIT_MIN_K`], so moving it either way fails.
#[test]
fn descend_on_a_dense_problem_is_the_serial_descent_to_the_bit() {
    for k in [2, 3, 20, 39, 40, 41, 90] {
        let (c, d) = dense_problem(k, 9, 0.3);
        let s = vec![1.0; k];
        let limit = crate::gramfit::sweep_tol(1e-10, 1.0, &d);
        let mut serial = vec![0.0; k];
        let mut chains = vec![0.0; k];
        let mut support = Support::default();
        for (l1, definite) in [0.4, 0.15, 0.05, 0.01, 0.0].map(|l| (l, l < 0.1)) {
            let converged_serial = descend_plain(
                |b| {
                    if k >= 40 {
                        split::cd_sweep_split_plain::<false>(&c, k, &d, &s, (l1, 0.0), b)
                    } else {
                        cd_sweep_serial(&c, k, &d, &s, l1, 0.0, b)
                    }
                },
                &c,
                k,
                &d,
                l1,
                &mut serial,
                limit,
                definite,
            );
            let converged = descend(
                &c,
                k,
                &d,
                &s,
                (l1, 0.0),
                false,
                &mut chains,
                100,
                limit,
                definite,
                &mut support,
            );
            assert_eq!(converged, converged_serial, "k {k}, l1 {l1}");
            for i in 0..k {
                assert_eq!(
                    serial[i].to_bits(),
                    chains[i].to_bits(),
                    "k {k}, l1 {l1}, coefficient {i}"
                );
            }
        }
        // The split sweep read `c`'s finiteness at the zero start; the
        // chained sweep never reads it.
        let read = (k >= 40).then_some(true);
        assert_eq!(support.finite, read, "k {k}");
    }
}

/// Task 479: a solve writes its correlation matrix over the buffer a
/// solve before left on the thread (`CORR_BUF`), of any size and
/// holding anything, and gives the bits a fresh, zeroed matrix gave:
/// two models of 70 features (the split sweep's side of
/// `split::SPLIT_MIN_K`) and 3, with an intercept and without, stepped in
/// turn so the buffer shrinks and grows between solves; against the
/// same with the buffer taken away before every row, and with it
/// replaced by one longer than either matrix, full of NaN. A matrix
/// past `CORR_KEEP` is not kept.
#[test]
fn a_solve_over_a_kept_correlation_buffer_is_a_fresh_ones_to_the_bit() {
    let run = |before: &dyn Fn()| {
        let mut out = Vec::new();
        for fit_intercept in [true, false] {
            let mut models: Vec<Lasso> = [70usize, 3]
                .iter()
                .map(|&k| {
                    let mut c = cfg(k, 1, vec![0.1, 0.01, 0.0]);
                    c.fit_intercept = fit_intercept;
                    Lasso::new(c).unwrap()
                })
                .collect();
            let mut s = 41u64;
            for i in 0..120 {
                for m in models.iter_mut() {
                    let k = m.cfg.n_features;
                    let x: Vec<f64> = (0..k).map(|_| lcg(&mut s) + 0.2).collect();
                    let y = 1.5 * x[0] - 0.75 * x[k - 1] + 0.05 * lcg(&mut s);
                    before();
                    let step = m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                    out.extend(step.pred.iter().map(|v| v.to_bits()));
                }
            }
            for m in &models {
                let beta = m.coefficients().expect("a fit");
                out.extend(beta.iter().flatten().flatten().map(|v| v.to_bits()));
            }
        }
        out
    };
    let kept = run(&|| {});
    let fresh = run(&|| drop(CORR_BUF.take()));
    let junk = run(&|| CORR_BUF.set(vec![f64::NAN; 70 * 70 + 13]));
    assert!(kept.len() > 1_000, "{}", kept.len());
    assert_eq!(kept, fresh);
    assert_eq!(kept, junk);
    // Kept, and of the last solve's size: 3 x 3, the second model's.
    let left = CORR_BUF.take();
    assert_eq!(left.len(), 9);
    // A matrix past the cap is dropped after its solve.
    let wide = (CORR_KEEP as f64).sqrt() as usize + 1;
    let mut m = Lasso::new(cfg(wide, 1, vec![0.1])).unwrap();
    let mut s = 7u64;
    // A marker a solve takes: left in place, no solve ran.
    CORR_BUF.set(vec![1.0]);
    let x: Vec<f64> = (0..wide).map(|_| lcg(&mut s)).collect();
    m.step(&x, &[Some(x[0])], 0.0, 1.0);
    assert!(CORR_BUF.take().is_empty(), "a matrix past the cap was kept");
}
