//! The fourth moments the gap test reads, and what the gate does on streams:
//! a direction one row makes, a tie, real components, and the outputs that
//! need no direction.

use super::*;
use crate::{Decay, OnlineModel};

const METHODS: [PcaMethod; 3] = [PcaMethod::Svd, PcaMethod::Ccipca, PcaMethod::Oja];
const NEVER: Decay = Decay::Halflife(f64::INFINITY);

fn uniform(s: &mut u64) -> f64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (v as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u1, u2) = (uniform(s), uniform(s));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// A row whose covariance is `spectrum` along the axes: normal, or at `df`
/// degrees of freedom a multivariate t scaled to that covariance.
fn row_of(spectrum: &[f64], df: Option<u32>, s: &mut u64) -> Vec<f64> {
    let common = df.map_or(1.0, |df| {
        let chi: f64 = (0..df).map(|_| normal(s).powi(2)).sum();
        (f64::from(df - 2) / chi).sqrt()
    });
    spectrum
        .iter()
        .map(|l| l.sqrt() * common * normal(s))
        .collect()
}

fn model(k: usize, r: usize, method: PcaMethod, decay: Decay) -> StreamPca {
    StreamPca::new(StreamPcaCfg {
        n_features: k,
        n_components: r,
        method,
        decay,
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    })
    .unwrap()
}

/// The loadings of each component on a row's output.
fn loadings(step: &Step, k: usize, r: usize) -> Vec<&[f64]> {
    (0..r)
        .map(|j| &step.pred[j * (k + 3) + 2..j * (k + 3) + 2 + k])
        .collect()
}

/// The gap's `t` squared, `N g² / V`, from the state, written out.
fn t2(m: &StreamPca, i: usize) -> f64 {
    assert_eq!(m.fourth_scale, 0);
    let (l, u) = (m.vals[i], m.vals[i + 1]);
    let (f, h) = (m.fourth[i], m.fourth[i + 1]);
    let g = l - u;
    m.n_kish() * g * g / (f + h - 2.0 / 3.0 * f.sqrt() * h.sqrt() - g * g)
}

/// A row that starts a direction writes its fourth moment too: `l = a b |u|²`
/// and `F = a b |u|⁴`, so `F / l²` is `1 / (a b)`, one row's worth. A stream
/// at one value, then one row off it.
#[test]
fn a_direction_one_row_makes_holds_one_rows_fourth_moment() {
    for method in METHODS {
        for lam in [1.0, 0.95] {
            let mut m = model(3, 1, method, Decay::Lam(lam));
            for _ in 0..30 {
                m.step(&[1.0, 2.0, 3.0], &[], 1.0, 1.0);
            }
            assert_eq!(m.vals, [0.0, 0.0]);
            let w = m.n_eff();
            m.step(&[4.0, 2.0, -1.0], &[], 1.0, 1.0);
            let ab = lam * w / (lam * w + 1.0) / (lam * w + 1.0);
            let what = format!("{} {lam}", method.name());
            assert!((m.vals[0] / (ab * 25.0) - 1.0).abs() < 1e-13, "{what}");
            assert!((m.fourth[0] / (ab * 625.0) - 1.0).abs() < 1e-13, "{what}");
            assert_eq!(m.fourth[1], 0.0, "{what}");
        }
    }
}

/// `svd` turns its directions among one another, and each one's fourth
/// moment goes with it. For rows of an elliptical law `F = c l²` along every
/// direction, `l = e' C e`: from such a state, one row later, the moment
/// along each new direction is `a c (e' C e)² + a b (e . d)⁴`, `C` the
/// covariance before the row, for any turn. The new directions are faer's
/// eigenvectors of `a C + a b d d'`.
#[test]
fn the_fourth_moments_turn_with_the_directions() {
    let (k, c, w) = (3usize, 5.0, 40.0f64);
    let old = [4.0, 3.0, 1.0];
    let mean = [1.0, -2.0, 0.5];
    // A row that swaps the first two directions' order, one that turns every
    // direction, and one along the last.
    for d in [[0.0, 9.0, 0.0], [5.0, -4.0, 7.0], [0.0, 0.0, 30.0]] {
        let mut m = model(k, k, PcaMethod::Svd, NEVER);
        m.vals = old.to_vec();
        m.rows = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        m.fourth = old.iter().map(|l| c * l * l).collect();
        m.moments.update(&mean, 1.0, w);
        m.q_sum = w;
        let x: Vec<f64> = mean.iter().zip(&d).map(|(m, d)| m + d).collect();
        m.step(&x, &[], 1.0, 1.0);
        let (a, b) = (w / (w + 1.0), 1.0 / (w + 1.0));
        let mut cov = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                cov[i * k + j] = a * b * d[i] * d[j] + if i == j { a * old[i] } else { 0.0 };
            }
        }
        let (_, vectors) = crate::oracle::sym_eigen(&cov);
        for j in 0..k {
            let e = &vectors[k - 1 - j];
            let along: f64 = e.iter().zip(&old).map(|(e, l)| e * e * l).sum();
            let p: f64 = e.iter().zip(&d).map(|(e, d)| e * d).sum();
            let want = a * c * along * along + a * b * p.powi(4);
            assert!(
                (m.fourth[j] - want).abs() <= 1e-12 * want,
                "{d:?} direction {j}: {} against {want}",
                m.fourth[j]
            );
        }
    }
}

/// The fourth moment along a direction whose projections stay as they are is
/// the weighted mean of their fourth powers: axis-aligned rows (one column a
/// row, so no row turns a direction), every column kept, unequal weights and
/// a decay, against the sum written out. The variance `V` the gap test reads
/// is then that of `p_l² - p_m²`, but for the cross moment: here exactly 0,
/// where the elliptical reading takes off `(2/3) √(F_l F_m)`, so `V` reads
/// at least two thirds of the exact one, its least where `F_l = F_m` and the
/// gap is 0.
#[test]
fn the_fourth_moment_is_the_mean_fourth_power() {
    let sizes = [4.0, 2.0, 1.0];
    for method in METHODS {
        let mut s = 11u64;
        let mut m = model(3, 3, method, Decay::Lam(0.98));
        let mut rows = Vec::new();
        for i in 0..900 {
            // Pairs of opposite rows leave the mean at 0 to first order.
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let c = (i / 2) % 3;
            let mut x = [0.0; 3];
            x[c] = sign * sizes[c] * (1.0 + 0.5 * f64::from((i / 6) as u32 % 2));
            let w = 0.5 + uniform(&mut s);
            m.step(&x, &[], 1.0, w);
            rows.push((x, w));
        }
        // The recursion on each axis, written out.
        let (mut big, mut mean, mut f) = (0.0, [0.0f64; 3], [0.0f64; 3]);
        for (x, w) in &rows {
            let new = 0.98 * big + w;
            let (a, b) = (0.98 * big / new, w / new);
            for c in 0..3 {
                let d = x[c] - mean[c];
                f[c] = a * f[c] + a * b * d.powi(4);
                mean[c] += b * d;
            }
            big = new;
        }
        for c in 0..3 {
            // The directions lean off the axes by the mean's movement.
            assert!(
                (m.fourth[c] / f[c] - 1.0).abs() < 0.05,
                "{} {c}: {} against {}",
                method.name(),
                m.fourth[c],
                f[c]
            );
        }
    }
    let exact = |f: f64, h: f64, g: f64| f + h - g * g;
    for (f, h, g) in [(1.0, 1.0, 0.0), (9.0, 1.0, 0.5), (5.0, 0.0, 1.0)] {
        let read = exact(f, h, g) - 2.0 / 3.0 * f64::sqrt(f * h);
        assert!(read >= 2.0 / 3.0 * exact(f, h, g) - 1e-12);
    }
}

/// A stream's fourth moments are at least its variances squared (a mean of
/// squares against the square of the mean), on heavy tails with directions
/// that turn and change places. `svd` holds it as the turned moments' property,
/// `oja` because both take one projection.
#[test]
fn a_fourth_moment_is_at_least_the_variance_squared() {
    for method in [PcaMethod::Svd, PcaMethod::Oja] {
        for df in [None, Some(3)] {
            let mut s = 5u64;
            let mut m = model(5, 3, method, Decay::Halflife(30.0));
            for i in 0..3_000 {
                m.step(
                    &row_of(&[4.0, 3.0, 1.0, 1.0, 1.0], df, &mut s),
                    &[],
                    1.0,
                    1.0,
                );
                for (f, l) in m.fourth.iter().zip(&m.vals) {
                    assert!(*f >= l * l * (1.0 - 1e-9), "{method:?} row {i}: {f} {l}");
                }
            }
        }
    }
}

/// The carried moment against the rows' own: every row's fourth power along
/// the direction as it ends, under the weights the model gave them. The carry
/// is exact for a change of order and approximate for a turn, so this holds
/// its error, on normal rows whose directions turn a little on each: within a
/// tenth for the two components, over the last half of the stream. (On t(4)
/// rows it is within a factor of 2 on most states and off by 10 and more on a
/// few, which no bound here would hold.)
#[test]
fn a_carried_moment_is_near_the_rows_own_on_normal_rows() {
    let mut spectrum = [1.0; 12];
    spectrum[..3].copy_from_slice(&[15.0, 4.0, 1.5]);
    let decay = Decay::Halflife(250.0);
    let lam = decay.factor(1.0);
    let mut s = 11u64;
    let mut m = model(12, 2, PcaMethod::Svd, decay);
    // Each row's deviation and its share of the moments, `a b` of its own
    // step times every carry since.
    let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();
    let mut worst: f64 = 0.0;
    for i in 0..3_000 {
        let x = row_of(&spectrum, None, &mut s);
        let w = lam * m.n_eff();
        let (a, b) = (w / (w + 1.0), 1.0 / (w + 1.0));
        let d: Vec<f64> = x
            .iter()
            .zip(m.moments.means())
            .map(|(x, c)| x - c)
            .collect();
        m.step(&x, &[], 1.0, 1.0);
        rows.iter_mut().for_each(|r| r.1 *= a);
        rows.push((d, a * b));
        if i >= 1_500 && i % 100 == 0 {
            for j in 0..2 {
                let e = &m.rows[j * 12..(j + 1) * 12];
                let own: f64 = rows.iter().map(|(d, c)| c * dot(e, d).powi(4)).sum();
                worst = worst.max((m.fourth[j] / own - 1.0).abs());
            }
        }
    }
    assert!(worst < 0.1, "{worst}");
    // Approximate, not exact: a rule that turned the moments as the rows'
    // own would leave the rounding alone.
    assert!(worst > 1e-6, "{worst}");
}

/// `ccipca` and `oja` start again from a row beside whose spread the history
/// is at most `k` roundings (squared), `2^-100` of it here: the row's whole
/// square is then its variance, `a b |d|² = 1`, and its fourth moment. Just
/// above that the direction is turned: `ccipca`'s holds `a b |p| |d| = 0.6`,
/// and `oja`'s the variance along where it stood, `a b p² = 0.36`.
#[test]
fn a_row_beside_which_the_history_is_nothing_starts_the_directions_again() {
    let at = 2f64.powi(-99);
    for (method, turned) in [(PcaMethod::Ccipca, 0.6), (PcaMethod::Oja, 0.36)] {
        for (l, want) in [(at, 1.0), (at.next_up(), turned)] {
            let mut m = model(4, 1, method, Decay::Lam(0.5));
            m.rows[..4].copy_from_slice(&[0.6, 0.8, 0.0, 0.0]);
            m.vals = vec![l, 0.0];
            m.fourth = vec![1.0, 0.0];
            m.scratch.d = vec![2.0, 0.0, 0.0, 0.0];
            m.learn(0.5, 0.5, 1.0);
            let what = format!("{method:?} at {l:e}");
            assert!((m.vals[0] - want).abs() < 1e-15, "{what}: {}", m.vals[0]);
            if want == 1.0 {
                assert_eq!(m.rows[..4], [1.0, 0.0, 0.0, 0.0], "{what}");
                assert_eq!(m.fourth[0], 4.0, "{what}");
            } else {
                assert!(m.fourth[0] > 0.5, "{what}: {}", m.fourth[0]);
            }
        }
    }
}

/// One row cannot pass the gap test, at any size and wherever it comes: a
/// stream with an exact tie (each axis in turn, both signs), then one row
/// `10^s` out, and no component is written on any later row. The gap it
/// makes is `T² ≤ N b / (1 - b)`, `b` its share: at most about 2.
#[test]
fn one_row_is_never_written_as_a_direction() {
    let k = 4;
    for method in METHODS {
        for decay in [Decay::Halflife(60.0), NEVER] {
            for size in [1, 2, 3, 4, 6, 9, 30] {
                for at in [9, 80, 243] {
                    let mut m = model(k, 2, method, decay);
                    let (mut made, mut kish, mut share) = (0.0, 0.0, 0.0);
                    for i in 0..900 {
                        let mut x = vec![0.0; k];
                        x[i / 2 % k] = if i % 2 == 0 { 1.0 } else { -1.0 };
                        if i == at {
                            let by = 10f64.powi(size);
                            x = vec![0.6 * by, -0.5 * by, 0.2 * by, 0.4 * by];
                        }
                        let step = m.step(&x, &[], 1.0, 1.0);
                        if i > at {
                            for e in loadings(&step, k, 2) {
                                let what = format!("{method:?} {decay:?} 10^{size} at {at}");
                                assert!(e[0].is_nan(), "{what}: written on row {i}");
                            }
                        }
                        if i == at {
                            (made, kish, share) = (t2(&m, 0), m.n_kish(), m.n_eff());
                        }
                    }
                    // The bound, and what the rows before it hold of a gap.
                    let b = 1.0 / share;
                    let most = kish * b / (1.0 - b) + 0.5;
                    assert!(made <= most, "{method:?} 10^{size} at {at}: {made} {most}");
                }
            }
        }
    }
}

/// Under a decay a far row's direction loses variance until it passes below
/// the real ones, and its fourth moment goes with it: at a half-life of 250
/// a row `10^4` out among two real factors is never written. With each
/// moment left at its place, that direction was written on 300 to 740 rows
/// of every one of these streams.
#[test]
fn a_far_rows_direction_keeps_its_moment_as_it_falls() {
    let spectrum = [8.0, 4.0, 1.0, 1.0, 1.0, 1.0];
    for seed in 0..4u64 {
        let mut s = 0x9e37_79b9u64.wrapping_mul(seed * 2 + 1) ^ 77;
        let mut m = model(6, 3, PcaMethod::Svd, Decay::Halflife(250.0));
        let mut far = vec![0.0; 6];
        let mut real = 0;
        for i in 0..5_900 {
            let mut x = row_of(&spectrum, None, &mut s);
            if i == 300 {
                x = x.iter().map(|v| 1e4 * v).collect();
                x[0] = 0.0;
                x[1] = 0.0;
                let n = dot(&x, &x).sqrt();
                far = x.iter().map(|v| v / n).collect();
            }
            let step = m.step(&x, &[], 1.0, 1.0);
            if i > 300 {
                for e in loadings(&step, 6, 3) {
                    if e[0].is_finite() {
                        let c = dot(e, &far);
                        assert!(c * c < 0.5, "seed {seed}: written on row {i}");
                        real += usize::from(e[0] * e[0] + e[1] * e[1] > 0.5);
                    }
                }
            }
        }
        assert!(real > 3_000, "seed {seed}: the real factors on {real} rows");
    }
}

/// A variance and its share are the covariance's own, tie or no tie, so they
/// are written once the rows span the dimension, `N > j + 1`; the loadings
/// and the score wait for the gap. At unit weights `N` is the rows learned.
#[test]
fn a_variance_needs_no_gap() {
    let k = 4;
    for method in [PcaMethod::Svd, PcaMethod::Ccipca] {
        let mut m = model(k, 3, method, NEVER);
        for i in 0..400 {
            let mut x = vec![5.0; k];
            x[i / 2 % k] += if i % 2 == 0 { 1.0 } else { -1.0 };
            let step = m.step(&x, &[], 1.0, 1.0);
            for j in 0..3 {
                let slot = &step.pred[j * (k + 3)..(j + 1) * (k + 3)];
                let spans = i > j + 1;
                assert_eq!(slot[0].is_finite(), spans, "{method:?} row {i}, {j}");
                assert_eq!(slot[1].is_finite(), spans, "{method:?} row {i}, {j}");
                assert!(slot[2..].iter().all(|v| v.is_nan()), "{method:?} row {i}");
            }
            if i > 4 {
                assert_eq!(step.withheld, crate::Reason::NotSeparated);
            }
        }
    }
    // `oja`'s variances are eigenvalues only where its rate finds the
    // direction: none at a tie, and with a gap it finds, both.
    for (spectrum, writes) in [([1.0; 4], false), ([25.0, 1.0, 0.5, 0.5], true)] {
        let mut s = 3u64;
        let mut m = model(k, 1, PcaMethod::Oja, NEVER);
        for _ in 0..2_000 {
            m.step(&row_of(&spectrum, None, &mut s), &[], 1.0, 1.0);
        }
        let p = m.predict(&[0.0; 4], 1.0).pred;
        assert_eq!(p[0].is_finite(), writes);
        assert_eq!(p[1].is_finite(), writes);
    }
}

/// On normal rows with real gaps (8, 4 and 2 over unit noise, 50 columns)
/// both components are written on every row past 200.
#[test]
fn real_components_of_normal_rows_are_written() {
    let mut spectrum = vec![1.0; 50];
    spectrum[..3].copy_from_slice(&[8.0, 4.0, 2.0]);
    let mut s = 91u64;
    let mut m = model(50, 2, PcaMethod::Svd, Decay::Halflife(250.0));
    for i in 0..1_500 {
        let step = m.step(&row_of(&spectrum, None, &mut s), &[], 1.0, 1.0);
        let all = step.pred.iter().all(|v| v.is_finite());
        assert!(all || i <= 200, "row {i}");
    }
}

/// The shares of rows past 500 that write each of two components' loadings.
fn written(spectrum: &[f64], df: Option<u32>, decay: Decay, n: usize, seed: u64) -> [f64; 2] {
    let k = spectrum.len();
    let mut s = 0x9e37_79b9u64.wrapping_mul(2 * seed + 1);
    let mut m = model(k, 2, PcaMethod::Svd, decay);
    let mut seen = [0usize; 2];
    for i in 0..n {
        let step = m.step(&row_of(spectrum, df, &mut s), &[], 1.0, 1.0);
        if i >= 500 {
            for (c, e) in seen.iter_mut().zip(loadings(&step, k, 2)) {
                *c += usize::from(e[0].is_finite());
            }
        }
    }
    seen.map(|c| c as f64 / (n - 500) as f64)
}

/// One factor (6 over unit noise) in t(5) rows under a half-life of 250: the
/// second component does not exist and is written on under 1% of rows; the
/// first is on more than half.
#[test]
#[ignore = "extended: a statistical test, 6 streams of 8,000 rows"]
fn a_component_that_is_not_there_is_not_written_on_heavy_tails() {
    for k in [20, 50] {
        let mut spectrum = vec![1.0; k];
        spectrum[0] = 6.0;
        let runs =
            [0, 1, 2].map(|seed| written(&spectrum, Some(5), Decay::Halflife(250.0), 8_000, seed));
        let mean = |j: usize| runs.iter().map(|r| r[j]).sum::<f64>() / 3.0;
        assert!(mean(1) < 0.01, "{k}: {runs:?}");
        assert!(mean(0) > 0.5, "{k}: {runs:?}");
    }
}

/// The gate's size at a tie with every tied direction kept, three columns of
/// one variance: each component on at most about 1% of rows, on normal rows
/// and on t(5).
#[test]
#[ignore = "extended: a statistical test, 120 streams of 1,500 rows"]
fn the_gate_holds_its_size_at_a_tie_of_every_direction() {
    for df in [None, Some(5)] {
        let mut mean = [0.0; 2];
        for seed in 0..60 {
            let w = written(&[1.0; 3], df, NEVER, 1_500, seed);
            for (m, w) in mean.iter_mut().zip(w) {
                *m += w / 60.0;
            }
        }
        assert!(mean.iter().all(|w| *w < 0.015), "{df:?}: {mean:?}");
    }
}

/// The trace's rounding, at or below which a direction has no variance, is
/// `k` roundings of it; and what a component alone (no neighbor) needs: two
/// rows' worth of weight, and a variance past that and inside the doubles.
#[test]
fn a_component_alone_needs_a_variance_past_the_traces_rounding() {
    let m = model(4, 1, PcaMethod::Svd, Decay::Lam(1.0));
    assert_eq!(m.gaps(10.0, 0.5).floor, 2.0 * f64::EPSILON);
    let alone = |l: f64, n: f64, floor: f64| {
        Gaps {
            vals: &[l],
            fourth: &[1.0],
            scale: 0,
            n,
            floor,
        }
        .separated(0)
    };
    assert!(alone(1.0, 1.5, 0.5));
    assert!(!alone(1.0, 1.0, 0.5));
    assert!(!alone(0.5, 1.5, 0.5));
    assert!(alone(0.5_f64.next_up(), 1.5, 0.5));
    assert!(!alone(f64::INFINITY, 1.5, 0.5));
    assert!(!alone(1.0, 1.5, f64::INFINITY));
    assert!(!alone(1.0, 1.5, f64::NAN));
}

/// `dot_lanes` is the plain sum, over whole lanes and past them, each slot
/// a power of two of its own so none can stand in for another.
#[test]
fn dot_lanes_is_the_plain_sum_in_every_lane() {
    for k in [1usize, 7, 8, 9, 19] {
        let a: Vec<f64> = (0..k).map(|i| 2f64.powi(i as i32)).collect();
        let b: Vec<f64> = (0..k).map(|i| 2f64.powi(i as i32 + 1)).collect();
        let want: f64 = (0..k).map(|i| 2f64.powi(2 * i as i32 + 1)).sum();
        assert_eq!(dot_lanes(&a, &b), want, "{k}");
    }
}

/// Variances under the least normal double, whose fourth moments are 0: the
/// gap's error reads as none, and Anderson's ratio decides, on both sides.
#[test]
fn variances_below_the_normal_doubles_are_told_apart_by_their_ratio() {
    let ld = crate::sqsum::ldexp;
    let (l, m) = (ld(1.0, -1050), ld(1.0, -1052));
    for (n, want) in [(21.0, false), (22.0, true)] {
        let gaps = Gaps {
            vals: &[l, m],
            fourth: &[0.0, 0.0],
            scale: 0,
            n,
            floor: 0.0,
        };
        assert_eq!(gaps.separated(0), want, "{n}");
    }
}

/// Large valid fourth moments (`fl * fm > f64::MAX`) must not overflow to
/// `v = -inf` and bypass the separation guard; and `fl.sqrt() * fm.sqrt()`
/// keeps the exact covariance subtraction term at moderate fourth moments.
#[test]
fn large_fourth_moments_do_not_overflow_the_gap_variance() {
    let huge = Gaps {
        vals: &[0.9, 0.5],
        fourth: &[4.6e179, 4.5e179],
        scale: 0,
        n: 200.0,
        floor: 0.0,
    };
    assert!(!huge.separated(0));
    assert!(!huge.separated(1));

    // With fl = fm = 100 and g = 0.4:
    //   v = 200 - (2/3) * 100 - 0.16 = 133.1733..., critical n = 7666.0.
    // Replacing `*` with `+` or `/` in `fl.sqrt() * fm.sqrt()` raises critical n
    // above 10700, so n = 9000 must separate and n = 7000 must not.
    let mid = |n: f64| {
        Gaps {
            vals: &[0.9, 0.5],
            fourth: &[100.0, 100.0],
            scale: 0,
            n,
            floor: 0.0,
        }
        .separated(0)
    };
    assert!(mid(9_000.0));
    assert!(!mid(7_000.0));
}
