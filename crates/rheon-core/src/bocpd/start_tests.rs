//! The prior the first rows set ([`super::start`]).

use super::spaced_tests::with_tol;
use super::tests::{Normals, from_the_data, step_bits};
use super::*;
use crate::{ModelState, OnlineModel};

/// The defaults a new spec gives, but for the threshold.
fn defaults(d: usize, emission: BocpdEmission, c: Option<f64>) -> BocpdCfg {
    let mut cfg = with_tol(from_the_data(d, emission), 0.5);
    cfg.max_run = 10_000;
    cfg.prior_kappa = 0.01;
    let e = cfg.extras.as_mut().unwrap();
    e.prior_level = BocpdPriorLevel::Birth;
    e.warm_outlier_threshold = c;
    e.start = BocpdStart::Shrunk;
    cfg
}

fn row(x: &[f64], weight: f64) -> WarmRow {
    WarmRow {
        x: x.to_vec(),
        hazard: None,
        d_clock: 1.0,
        weight,
    }
}

/// The rule from its definition, every moment taken again in two passes over
/// the kept values, each weight over the largest.
fn kept_by_definition(x: &[f64], w: &[f64], c: f64) -> Vec<bool> {
    let n = x.len();
    let share = 2f64.powi(-26);
    let same = |a: f64, b: f64| (a - b).abs() <= share * a.abs().max(b.abs());
    let total: f64 = w.iter().sum();
    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap());
    // The groups of one value.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &i in &sorted {
        match groups.last_mut() {
            Some(g) if same(x[i], x[*g.last().unwrap()]) => g.push(i),
            _ => groups.push(vec![i]),
        }
    }
    if groups
        .iter()
        .any(|g| g.iter().map(|&i| w[i]).sum::<f64>() > total / 2.0)
    {
        return vec![true; n];
    }
    let at_or_under = |v: f64| (0..n).filter(|&i| x[i] <= v).map(|i| w[i]).sum::<f64>();
    let least = *sorted
        .iter()
        .find(|&&i| at_or_under(x[i]) >= total / 2.0)
        .unwrap();
    let center = if at_or_under(x[least]) == total / 2.0 {
        let next = sorted.iter().find(|&&i| x[i] > x[least]).unwrap();
        (x[least] + x[*next]) / 2.0
    } else {
        x[least]
    };
    let mut out: Vec<usize> = (0..n).collect();
    out.sort_by(|&a, &b| {
        let (a, b) = ((x[a] - center).abs(), (x[b] - center).abs());
        a.partial_cmp(&b).unwrap()
    });
    let mut kept = vec![false; n];
    let mut held: Vec<usize> = Vec::new();
    for &i in &out {
        let v1: f64 = held.iter().map(|&j| w[j]).sum();
        if v1 > total / 2.0 {
            let v2: f64 = held.iter().map(|&j| w[j] * w[j]).sum();
            let kish = v1 * v1 / v2;
            let mean = held.iter().map(|&j| w[j] * x[j]).sum::<f64>() / v1;
            let ss: f64 = held.iter().map(|&j| w[j] * (x[j] - mean).powi(2)).sum();
            let var = ss / (v1 - v2 / v1);
            let nu = kish - 1.0;
            let r = (8.0 * nu + 3.0) / (8.0 * nu + 1.0);
            let cut2 = nu * ((c * c * r * r / nu).exp() - 1.0);
            if nu > 0.0
                && var > 0.0
                && (x[i] - mean).powi(2) > cut2 * var * (1.0 + 1.0 / kish)
                && !same(x[i], mean)
            {
                break;
            }
        }
        held.push(i);
        kept[i] = true;
    }
    kept
}

fn kept_of(x: &[f64], w: &[f64], c: f64) -> Vec<bool> {
    let rows: Vec<WarmRow> = x.iter().zip(w).map(|(&x, &w)| row(&[x], w)).collect();
    match start::Cells::of(&rows, 1, c) {
        Some(cells) => cells.kept().to_vec(),
        None => vec![true; x.len()],
    }
}

/// Which values are left out is the definition's, on rows with far values,
/// ties and uneven weights, at a low threshold and the default. The number
/// that leave one out is counted, so that the agreement is of both answers.
#[test]
fn the_values_left_out_are_the_definitions() {
    let mut rng = Normals::new(3);
    let mut cut = [0usize; 2];
    for case in 0..4000 {
        let n = 2 + case % 23;
        let x: Vec<f64> = (0..n)
            .map(|_| {
                let z = rng.normal();
                let z = if case % 3 == 0 { z.round() } else { z };
                if rng.unit() < 0.1 { z * 30.0 } else { z }
            })
            .collect();
        let w: Vec<f64> = (0..n)
            .map(|_| match case % 4 {
                0 | 1 => 1.0,
                2 => 1.0 + (rng.unit() * 4.0).floor(),
                _ => rng.unit() + 1e-3,
            })
            .collect();
        for (at, c) in [2.0, 4.0].into_iter().enumerate() {
            let got = kept_of(&x, &w, c);
            assert_eq!(got, kept_by_definition(&x, &w, c), "{case} {c} {x:?} {w:?}");
            cut[at] += usize::from(got.contains(&false));
        }
    }
    assert!(cut[0] > 1000 && cut[1] > 500, "{cut:?}");
}

/// The median the order is taken from: the least value with more than half
/// the weight at or under it, and the midpoint with the next where a value
/// has exactly half. Under the midpoint of 0 and 10, the value at 4 stands
/// nearer than the one at 11; under 0 alone the order, and the core, differ.
#[test]
fn the_median_is_the_midpoint_where_a_value_holds_half() {
    let m = |x: &[f64], w: &[f64]| {
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
        start::median(|i| x[i], w, 0.5 * w.iter().sum::<f64>(), &order)
    };
    assert_eq!(m(&[3.0, 1.0, 2.0], &[1.0; 3]), 2.0);
    assert_eq!(m(&[4.0, 1.0, 10.0, 2.0], &[1.0; 4]), 3.0);
    assert_eq!(m(&[1.0, 2.0, 10.0], &[1.0, 2.0, 3.0]), 6.0);
    assert_eq!(m(&[1.0, 2.0, 10.0], &[1.0, 2.0, 2.9]), 2.0);
    assert_eq!(m(&[1.0, 2.0, 10.0], &[1.0, 2.0, 3.1]), 10.0);
    assert_eq!(m(&[5.0], &[2.0]), 5.0);
}

/// Where one value holds more than half the weight nothing is left out, the
/// values one where they differ by rounding; at half or less the rule goes on.
/// One value holds half the weight to the last bit, so not more than half, and
/// the far value goes; with a little more weight it holds more, and nothing
/// does. Weights 1 and 3 over the largest, and tenths, sum to half in some
/// orders and a last bit off it in others, so each is read in every rotation
/// of the rows and with the zeros of either sign.
#[test]
fn half_the_weight_is_not_more_than_half_in_any_order() {
    let x = [
        -1.0, -1.0, 40.0, -2.0, 0.0, -2.0, 0.0, 0.0, -3.0, 0.0, 2.0, 0.0,
    ];
    let threes = [1.0, 3.0, 3.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 3.0];
    let tenths = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 0.0];
    for (w, unit) in [
        (threes, 1.0),
        (threes, 4.0 / 3.0),
        (tenths, 0.1),
        (tenths, 0.3),
    ] {
        for extra in [0.0, 1e-9] {
            for turn in 0..x.len() {
                for signs in 0..16u32 {
                    let mut zero = 0;
                    let mut rows: Vec<WarmRow> = (0..x.len())
                        .map(|i| {
                            let mut v = x[i];
                            if v == 0.0 {
                                v = if signs >> zero & 1 == 1 { -0.0 } else { 0.0 };
                                zero += 1;
                            }
                            let more = if i == 6 { extra } else { 0.0 };
                            row(&[v], (w[i] + more) * unit)
                        })
                        .filter(|r| r.weight > 0.0)
                        .collect();
                    let n = rows.len();
                    rows.rotate_left(turn % n);
                    let kept = start::Cells::of(&rows, 1, 4.0);
                    let out: Vec<f64> = kept
                        .iter()
                        .flat_map(|c| {
                            rows.iter()
                                .zip(c.kept())
                                .filter(|(_, k)| !**k)
                                .map(|(r, _)| r.x[0])
                        })
                        .collect();
                    let want: &[f64] = if extra > 0.0 { &[] } else { &[40.0] };
                    assert_eq!(out, want, "{w:?} {unit} {extra} {turn} {signs}");
                }
            }
        }
    }
}

#[test]
fn a_still_column_keeps_every_value() {
    let w = [1.0; 9];
    let still = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1e6];
    assert!(kept_of(&still, &w, 4.0).iter().all(|k| *k));
    let blurred: Vec<f64> = still
        .iter()
        .enumerate()
        .map(|(i, x)| x * (1.0 + 1e-12 * i as f64))
        .collect();
    assert!(kept_of(&blurred, &w, 4.0).iter().all(|k| *k));
    // Further apart than 2^-26 they are values, and of a spread of their own.
    let apart: Vec<f64> = still
        .iter()
        .enumerate()
        .map(|(i, x)| x * (1.0 + 1e-7 * i as f64))
        .collect();
    assert_eq!(kept_of(&apart, &w, 4.0)[5..], [false; 4]);
    // Four of nine are no majority.
    let moving = [1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 3.0, 1e6];
    let got = kept_of(&moving, &w, 4.0);
    assert_eq!(got, [true, true, true, true, true, true, true, true, false]);
}

/// Every row's output and the state's text, over rows fed one at a time.
fn run(m: &mut Bocpd, rows: &[Vec<f64>]) -> Vec<(Vec<u64>, u64)> {
    rows.iter()
        .map(|x| step_bits(&m.step(x, &[], 1.0, 1.0)))
        .collect()
}

fn normal_rows(seed: u64, n: usize, d: usize) -> Vec<Vec<f64>> {
    let mut rng = Normals::new(seed);
    (0..n)
        .map(|_| (0..d).map(|_| rng.normal()).collect())
        .collect()
}

/// A threshold that leaves nothing out changes no bit, of the rows' count or
/// of an output, and neither does one of `inf`.
#[test]
fn a_start_with_nothing_left_out_is_the_old_start_to_the_bit() {
    let mut same = 0;
    for (d, emission) in [
        (1, BocpdEmission::Diag),
        (3, BocpdEmission::Diag),
        (3, BocpdEmission::Gaussian),
        (2, BocpdEmission::Robust),
    ] {
        for seed in 0..6 {
            let rows = normal_rows(seed, 60, d);
            let mut off = Bocpd::new(defaults(d, emission, None)).unwrap();
            let want = run(&mut off, &rows);
            for c in [4.0, f64::INFINITY] {
                let mut m = Bocpd::new(defaults(d, emission, Some(c))).unwrap();
                let got = run(&mut m, &rows);
                let held: Vec<WarmRow> = rows[..9].iter().map(|x| row(x, 1.0)).collect();
                if c == f64::INFINITY || start::Cells::of(&held, d, c).is_none() {
                    assert_eq!(got, want, "{emission:?} {seed} {c}");
                    assert_eq!(m.prior(), off.prior());
                    same += 1;
                }
            }
        }
    }
    assert!(same > 40, "{same}");
}

/// The far value leaves its feature's prior the other rows' own, the other
/// feature's prior all the rows', and holds the warm-up until nine are kept;
/// never past twice the nine rows.
#[test]
fn a_far_value_is_left_out_and_one_more_row_held() {
    let mut rows = normal_rows(11, 40, 2);
    rows[3][1] = 1e6;
    let held_until = |rows: &[Vec<f64>], c: Option<f64>| {
        let mut m = Bocpd::new(defaults(2, BocpdEmission::Diag, c)).unwrap();
        for (t, x) in rows.iter().enumerate() {
            m.step(x, &[], 1.0, 1.0);
            if !m.warming() {
                return (t + 1, m.prior().unwrap());
            }
        }
        panic!("still warming");
    };
    let moments = |f: usize, rows: &[Vec<f64>]| {
        let n = rows.len() as f64;
        let mean = rows.iter().map(|x| x[f]).sum::<f64>() / n;
        let var = rows.iter().map(|x| (x[f] - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, var)
    };
    let (n, (mean, scale)) = held_until(&rows, Some(4.0));
    assert_eq!(n, 10);
    let mut without = rows[..10].to_vec();
    without.remove(3);
    for (f, of) in [(0, &rows[..10]), (1, &without[..])] {
        let (m, v) = moments(f, of);
        assert!((mean[f] - m).abs() < 1e-14, "{f}");
        assert!((scale[f * 2 + f] - v).abs() < 1e-14 * v, "{f}");
    }
    assert_eq!((scale[1], scale[2]), (0.0, 0.0));
    let (n, (_, scale)) = held_until(&rows, None);
    assert!(n == 9 && scale[3] > 1e10);
    // One value in three far off, each on its own: nine are kept at the
    // thirteenth row.
    for (t, x) in rows.iter_mut().enumerate().skip(1).step_by(3) {
        x[0] = 10f64.powi(t as i32 + 3);
    }
    let (n, (_, scale)) = held_until(&rows, Some(4.0));
    assert_eq!(n, 13);
    assert!(scale[0] < 10.0, "{scale:?}");
    // The rows after the ninth of next to no weight: six whole ones are kept
    // whatever comes, and the warm-up ends at twice the nine.
    let mut m = Bocpd::new(defaults(2, BocpdEmission::Diag, Some(4.0))).unwrap();
    for (t, x) in rows.iter().enumerate().take(18) {
        assert!(m.warming(), "{t}");
        m.step(x, &[], 1.0, if t < 9 { 1.0 } else { 1e-3 });
    }
    assert!(!m.warming() && m.prior().unwrap().1[0] < 10.0);
}

/// The mode's age at the last of `rows`.
fn age_at_end(emission: BocpdEmission, c: Option<f64>, rows: &[Vec<f64>]) -> f64 {
    let mut m = Bocpd::new(defaults(rows[0].len(), emission, c)).unwrap();
    let mut age = 0.0;
    for x in rows {
        age = m.step(x, &[], 1.0, 1.0).pred[1];
    }
    age
}

/// Two wild values in the first rows no longer hide a break soon after them:
/// a level 3 standard deviations up at row 25 is dated 60 rows on, where a
/// prior of their spread holds the two regimes to be one.
#[test]
fn a_far_value_in_the_first_rows_hides_no_break() {
    for emission in [BocpdEmission::Diag, BocpdEmission::Gaussian] {
        for seed in 0..6 {
            let mut rows = normal_rows(20 + seed, 85, 3);
            rows[2][0] = 1e3;
            rows[6][0] = -1e3;
            for x in &mut rows[25..] {
                x[0] += 3.0;
            }
            let (with, without) = (
                age_at_end(emission, Some(4.0), &rows),
                age_at_end(emission, None, &rows),
            );
            assert!((with - 59.0).abs() <= 3.0, "{emission:?} {seed}: {with}");
            assert!(without > 75.0, "{emission:?} {seed}: {without}");
        }
    }
}

/// A warm-up saved at any of its rows goes on to the bit, the ones past the
/// old start's among them, and a state cut short of its rows is refused.
#[test]
fn a_warm_up_saved_at_any_row_goes_on_to_the_bit() {
    for (emission, d) in [(BocpdEmission::Diag, 2), (BocpdEmission::Gaussian, 4)] {
        let mut rows = normal_rows(31, 40, d);
        rows[1][0] = 50.0;
        rows[7][d - 1] = -1e4;
        rows[9][d - 1] = 1e4;
        let mut whole = Bocpd::new(defaults(d, emission, Some(4.0))).unwrap();
        let want = run(&mut whole, &rows);
        let mut waiting = 0;
        for cut in 1..25 {
            let mut m = Bocpd::new(defaults(d, emission, Some(4.0))).unwrap();
            let mut got = run(&mut m, &rows[..cut]);
            waiting += usize::from(m.warming());
            let mut back = Bocpd::restore(&m.state()).unwrap();
            assert_eq!(back.state(), m.state());
            got.extend(run(&mut back, &rows[cut..]));
            assert_eq!(got, want, "{emission:?} cut at {cut}");
        }
        assert!(waiting > 9, "{waiting}");
        let mut s = whole.state();
        let ModelState::Bocpd(m) = &mut s.model else {
            unreachable!()
        };
        m.data_prior = None;
        m.warm = rows[..30].iter().map(|x| row(x, 1.0)).collect();
        assert!(Bocpd::restore(&s).is_err());
    }
}

/// A weight's scale changes nothing, and a row of no weight is not one of
/// the held rows, whatever its values.
#[test]
fn the_weights_scale_and_rows_of_no_weight_change_nothing() {
    let rows = normal_rows(8, 60, 3);
    let feed = |by: f64, zero: bool| {
        let mut m = Bocpd::new(defaults(3, BocpdEmission::Gaussian, Some(4.0))).unwrap();
        let mut out = Vec::new();
        for (t, x) in rows.iter().enumerate() {
            let mut x = x.clone();
            if t == 4 {
                x[1] = -400.0;
            }
            if zero && t % 3 == 0 {
                m.step(&[1e9, -1e9, 7.0], &[], 1.0, 0.0);
            }
            let w = (1.0 + (t % 4) as f64) * by;
            out.push(step_bits(&m.step(&x, &[], 1.0, w)).0);
        }
        (out, m.prior())
    };
    let want = feed(1.0, false);
    // A power of two is exact in every weight.
    assert_eq!(feed(2f64.powi(40), false), want);
    assert_eq!(feed(1.0, true), want);
}

/// The full covariance's prior from the first rows: `ν₀ = d + 1 + (d + 1)/2`,
/// its mean the rows' variances and their correlations drawn to 0 by one
/// intensity, that of the values scikit-learn and scipy give
/// (`tests/test_bocpd_start.py` holds it on many samples); a `ν₀` given sets
/// how many rows it counts as and not its mean.
#[test]
fn the_full_prior_has_the_rows_variances_and_shrunk_correlations() {
    let rows: Vec<Vec<f64>> = vec![
        vec![0.5, 1.0, -0.25],
        vec![-1.0, -0.5, 0.75],
        vec![1.5, 2.0, 0.5],
        vec![0.0, 0.25, -1.0],
        vec![-0.5, -1.5, 0.25],
        vec![2.0, 1.25, 1.0],
        vec![-1.25, -1.0, -0.5],
        vec![0.75, 0.0, -1.5],
        vec![0.25, 1.5, 0.0],
    ];
    let held: Vec<WarmRow> = rows.iter().map(|x| row(x, 1.0)).collect();
    let plain = DataPrior::of(&held, 3, true).scale;
    let mut cfg = defaults(3, BocpdEmission::Gaussian, Some(4.0));
    assert_eq!(cfg.nu0(), 6.0);
    let p = DataPrior::set(&held, &cfg);
    assert_eq!(p.nu0, Some(6.0));
    let mean: Vec<f64> = p.scale.iter().map(|v| v / 2.0).collect();
    let keep = mean[1] / plain[1];
    for i in 0..3 {
        assert_eq!(mean[i * 4], plain[i * 4]);
        for j in 0..3 {
            if i != j {
                let want = keep * plain[i * 3 + j];
                assert!((mean[i * 3 + j] - want).abs() < 1e-15, "{i} {j}");
            }
        }
    }
    assert!((1.0 - keep - SKLEARN).abs() < 1e-14, "{}", 1.0 - keep);
    cfg.prior_nu = Some(24.0);
    let given = DataPrior::set(&held, &cfg);
    assert_eq!(given.nu0, Some(24.0));
    for (g, m) in given.scale.iter().zip(&mean) {
        assert!((g / 20.0 - m).abs() < 1e-15);
    }
    // The old start: `Ψ₀` the sample covariance, whatever `ν₀` is.
    cfg.extras.as_mut().unwrap().start = BocpdStart::Sample;
    let old = DataPrior::set(&held, &cfg);
    assert_eq!((old.scale, old.nu0), (plain, None));
}

/// The intensity for the rows above, by scikit-learn's
/// `ledoit_wolf_shrinkage` on their standard scores less the diagonal's part,
/// which scipy's `kurtosis` gives.
const SKLEARN: f64 = 0.32392411796686316;

/// No correlation is read from as few rows as features, from fewer than two
/// whole rows, or where a feature does not vary over them: the prior is then
/// the variances alone.
#[test]
fn a_full_prior_with_no_correlation_to_read_is_diagonal() {
    let cfg = defaults(3, BocpdEmission::Gaussian, Some(4.0));
    let diagonal = |p: &DataPrior| (0..9).all(|k| (k % 4 == 0) == (p.scale[k] != 0.0));
    let of = |rows: &[Vec<f64>]| {
        let held: Vec<WarmRow> = rows.iter().map(|x| row(x, 1.0)).collect();
        (DataPrior::set(&held, &cfg), held)
    };
    // Three features of one factor, so that there is a correlation.
    let common = normal_rows(3, 9, 1);
    let mut rows = normal_rows(2, 9, 3);
    for (x, f) in rows.iter_mut().zip(&common) {
        x.iter_mut().for_each(|v| *v = 0.3 * *v + f[0]);
    }
    assert!(diagonal(&of(&rows[..3]).0));
    assert!(!diagonal(&of(&rows[..4]).0));
    assert!(!diagonal(&of(&rows).0));
    // A still third feature but for one far value: no correlation with it,
    // and, all rows being read together, none at all.
    for x in &mut rows {
        x[2] = 5.0;
    }
    let (p, _) = of(&rows);
    assert!(diagonal(&p));
    assert_eq!(p.scale[8], 2.0 * 2f64.powi(-52) * 25.0);
    // Every row with a value left out but one.
    let mut rows = normal_rows(2, 9, 3);
    for (t, x) in rows.iter_mut().enumerate().take(8) {
        x[t % 3] = 10f64.powi(4 + t as i32);
    }
    let (p, held) = of(&rows);
    let cells = start::Cells::of(&held, 3, 4.0).unwrap();
    assert!((0..9).filter(|&i| cells.whole(i)).count() < 2);
    assert!(diagonal(&p));
}

/// A `covariance_prior` without degrees of freedom is the prior's mean: it
/// counts as `(d + 1)/2` rows. With the old default written out the model is
/// the old one to the bit, and under one feature there is no other.
#[test]
fn a_given_covariance_is_the_priors_mean() {
    let matrix = vec![1.0, 0.3, 0.1, 0.3, 2.0, -0.2, 0.1, -0.2, 0.5];
    let rows = normal_rows(17, 80, 3);
    let outputs = |start: BocpdStart, nu: Option<f64>| {
        let mut cfg = defaults(3, BocpdEmission::Gaussian, None);
        cfg.prior_scale = Some(matrix.clone());
        cfg.prior_nu = nu;
        cfg.extras.as_mut().unwrap().start = start;
        let psi = cfg.psi0();
        let mut m = Bocpd::new(cfg).unwrap();
        (run(&mut m, &rows), psi, m.nu0())
    };
    let (new, psi, nu) = outputs(BocpdStart::Shrunk, None);
    assert_eq!(nu, 6.0);
    for (p, m) in psi.iter().zip(&matrix) {
        assert_eq!(*p, 2.0 * m);
    }
    let old = outputs(BocpdStart::Sample, None);
    assert_eq!((&old.1, old.2), (&matrix, 5.0));
    assert_eq!(outputs(BocpdStart::Shrunk, Some(5.0)), old);
    assert_ne!(new, old.0);
    for start in [BocpdStart::Sample, BocpdStart::Shrunk] {
        let mut cfg = defaults(1, BocpdEmission::Gaussian, None);
        cfg.prior_scale = Some(vec![2.5]);
        cfg.extras.as_mut().unwrap().start = start;
        assert_eq!((cfg.nu0(), cfg.psi0()), (3.0, vec![2.5]));
    }
}

#[test]
fn the_threshold_is_above_one_and_stands_without_a_given_spread() {
    let refusal = |c: BocpdCfg| Bocpd::new(c).unwrap_err();
    let at = |c: f64| defaults(2, BocpdEmission::Diag, Some(c));
    for c in [1.0, 0.0, -4.0, f64::NAN] {
        let why = refusal(at(c));
        assert!(
            why.starts_with("bocpd: warm_outlier_threshold must be above 1, or inf"),
            "{why}"
        );
    }
    for c in [1.0 + f64::EPSILON, 4.0, f64::INFINITY] {
        assert!(Bocpd::new(at(c)).is_ok(), "{c}");
    }
    let mut c = at(4.0);
    c.prior_scale = Some(vec![1.0]);
    let why = refusal(c);
    assert!(
        why.contains("cannot be used with covariance_prior"),
        "{why}"
    );
    let mut c = at(4.0);
    c.emission = BocpdEmission::KnownVariance;
    c.extras.as_mut().unwrap().obs_var = Some(vec![1.0]);
    let why = refusal(c);
    assert!(why.contains("cannot be used with obs_var"), "{why}");
}

/// Two values are one where they differ by a share of their size, so a
/// feature in other units has the same values left out: powers of two are
/// exact in every step of the rule. One value of more than half the weight
/// but for its rounding, one that is further apart than that, and one that
/// moves, each at sizes from 1e-9 to 1e12.
#[test]
fn a_features_unit_changes_no_value_left_out() {
    let w = [1.0; 9];
    let still = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1e6];
    let by = |share: f64| -> Vec<f64> {
        let x = still.iter().enumerate();
        x.map(|(i, x)| x * (1.0 + share * i as f64)).collect()
    };
    let moving = vec![1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 3.0, 1e6];
    for (x, out) in [(by(1e-12), 0), (by(1e-9), 0), (by(1e-7), 4), (moving, 1)] {
        for power in [-30, -10, 0, 10, 20, 40] {
            let unit = 2f64.powi(power);
            let scaled: Vec<f64> = x.iter().map(|x| x * unit).collect();
            let kept = kept_of(&scaled, &w, 4.0);
            let want: Vec<bool> = (0..9).map(|i| i < 9 - out).collect();
            assert_eq!(kept, want, "{x:?} by 2^{power}");
        }
    }
}

/// Values whose spread reads as 0, here since their squares are under the
/// least double, are no measure of how far another is: nothing is left out.
#[test]
fn a_spread_of_zero_leaves_nothing_out() {
    let x = [1e-170, 2e-170, 3e-170, 5e-170, 1e-100];
    assert_eq!(kept_of(&x, &[1.0; 5], 4.0), [true; 5]);
    // In a unit where the squares are numbers the last is far.
    let x = x.map(|x| x * 1e170);
    assert_eq!(kept_of(&x, &[1.0; 5], 4.0), [true, true, true, true, false]);
}

/// Values so small that their squares are 0 or the last few subnormals are
/// judged as the same values in any other unit are: none of these is far, and
/// none is left out.
#[test]
fn values_whose_squares_underflow_are_not_far() {
    let x = [28.0, 26.0, 23.0, 13.0, 4.0, 1.0, 19.0, 4.0];
    let want = kept_by_definition(&x, &[1.0; 8], 4.0);
    assert_eq!(want, [true; 8]);
    for unit in [1.0, 1e-150, 1e-163] {
        let small = x.map(|x| x * unit);
        assert_eq!(kept_of(&small, &[1.0; 8], 4.0), want, "{unit}");
    }
}

/// Half the weight is half however many rows make it: 240 rows of weights 1
/// and 3, the value 0 holding half of them, keep the values the definition
/// does at those weights, whose sums are exact. Over the largest they are
/// thirds, whose sums drift from half by more units of rounding than a few
/// rows' do.
#[test]
fn half_the_weight_of_many_rows_is_half() {
    let x = [
        -1.0, -1.0, 40.0, -2.0, 0.0, -2.0, 0.0, 0.0, -3.0, 0.0, 2.0, 0.0,
    ];
    let w = [1.0, 3.0, 3.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 3.0];
    let n = 240;
    for turn in 0..x.len() {
        let of = |v: &[f64; 12]| -> Vec<f64> { (0..n).map(|i| v[(i + turn) % 12]).collect() };
        let (values, whole) = (of(&x), of(&w));
        let want = kept_by_definition(&values, &whole, 4.0);
        assert!(want.contains(&false), "0 holds half and no more");
        for unit in [0.1, 0.3, 4.0 / 3.0] {
            let weights: Vec<f64> = whole.iter().map(|w| w * unit).collect();
            assert_eq!(kept_of(&values, &weights, 4.0), want, "{turn} {unit}");
        }
    }
}

/// A weight over half by the allowance itself is half still, and by the least
/// more is not. Of four rows of weight 1, the last less by `32 ε`, two weigh
/// 2 and half the total is `2 - 16 ε`: the allowance at four rows, `16 ε`,
/// takes it to 2. So the answers are the definition's at four equal weights.
/// With the last less by `36 ε`, two of them hold more than half.
#[test]
fn a_weight_over_half_by_the_allowance_is_half() {
    let on = [1.0, 1.0, 1.0, 1.0 - 32.0 * f64::EPSILON];
    let past = [1.0, 1.0, 1.0, 1.0 - 36.0 * f64::EPSILON];
    let median = |x: &[f64; 4], w: &[f64; 4]| {
        start::median(|i| x[i], w, 0.5 * w.iter().sum::<f64>(), &[0, 1, 2, 3])
    };
    assert_eq!(median(&[0.0, 1.0, 2.0, 3.0], &on), 1.5);
    assert_eq!(median(&[0.0, 1.0, 2.0, 3.0], &past), 1.0);
    // The value 0 holds half: the far one goes. Holding more, it keeps all.
    let twice = [0.0, 0.0, 1.0, 1e3];
    let want = kept_by_definition(&twice, &[1.0; 4], 4.0);
    assert_eq!(want, [true, true, true, false]);
    assert_eq!(kept_of(&twice, &on, 4.0), want);
    assert_eq!(kept_of(&twice, &past, 4.0), [true; 4]);
    // The nearest two hold half, too little to judge the third by.
    let apart = [0.0, 1.0, 1e7, -1e7];
    let want = kept_by_definition(&apart, &[1.0; 4], 4.0);
    assert_eq!(want, [true; 4]);
    assert_eq!(kept_of(&apart, &on, 4.0), want);
}

/// Rows of uneven weights, one far in every feature and of the largest
/// weight, but under half of it.
fn uneven_rows(d: usize) -> (Vec<WarmRow>, usize) {
    let weights = [2.0, 0.5, 3.0, 1.0, 4.0, 1.5, 0.25, 2.5, 1.0, 3.5, 0.75, 2.0];
    let common = normal_rows(41, weights.len(), 1);
    let own = normal_rows(42, weights.len(), d);
    let mut rows: Vec<WarmRow> = own
        .iter()
        .zip(&common)
        .zip(&weights)
        .map(|((x, c), w)| {
            let x: Vec<f64> = x.iter().map(|x| 10.0 + 0.6 * x + c[0]).collect();
            row(&x, *w)
        })
        .collect();
    let far = 4;
    rows[far].x.fill(1e7);
    (rows, far)
}

/// The prior without a far row is the prior of the other rows alone, its
/// weighted mean and reliability-weight variance those numpy's
/// `cov(aweights=)` gives of them, which the plain start is held to.
#[test]
fn a_left_out_rows_weight_is_in_no_moment() {
    for (d, emission) in [
        (1, BocpdEmission::Gaussian),
        (3, BocpdEmission::Diag),
        (3, BocpdEmission::Gaussian),
    ] {
        let (rows, far) = uneven_rows(d);
        let mut others = rows.clone();
        others.remove(far);
        let mut cfg = defaults(d, emission, Some(4.0));
        let got = DataPrior::set(&rows, &cfg);
        cfg.extras.as_mut().unwrap().warm_outlier_threshold = None;
        let want = DataPrior::set(&others, &cfg);
        let plain = DataPrior::of(&others, d, false);
        let m = cfg.prior_rows();
        for f in 0..d {
            assert!((got.mean[f] - plain.mean[f]).abs() < 1e-13, "{d} {f}");
            let (g, p) = (got.scale[f * d + f] / m, plain.scale[f * d + f]);
            assert!((g - p).abs() < 1e-13 * p, "{d} {f}: {g} {p}");
        }
        for (g, w) in got.scale.iter().zip(&want.scale) {
            assert!((g - w).abs() < 1e-13 * want.scale[0], "{d}: {g} {w}");
        }
    }
}

/// The correlations of `rows` and the share of them Ledoit and Wolf's
/// intensity for the diagonal target keeps, from the definitions: with `p`
/// the weights' shares and `z` the standard scores under them,
/// `r_ij = E[z_i z_j]` and the intensity is
/// `Σ (E[z_i² z_j²] − r_ij²) / (n Σ r_ij²)` over the pairs, `n = 1/Σ p²`
/// Kish's size, held to 0 and 1.
fn shrunk_by_definition(rows: &[WarmRow], d: usize) -> Vec<f64> {
    let total: f64 = rows.iter().map(|r| r.weight).sum();
    let p: Vec<f64> = rows.iter().map(|r| r.weight / total).collect();
    let mean_of =
        |g: &dyn Fn(&WarmRow) -> f64| -> f64 { rows.iter().zip(&p).map(|(r, p)| p * g(r)).sum() };
    let m: Vec<f64> = (0..d).map(|i| mean_of(&|r| r.x[i])).collect();
    let v: Vec<f64> = (0..d)
        .map(|i| mean_of(&|r| (r.x[i] - m[i]).powi(2)))
        .collect();
    let z = |r: &WarmRow, i: usize| (r.x[i] - m[i]) / v[i].sqrt();
    let (mut above, mut below) = (0.0, 0.0);
    let mut out = vec![1.0; d * d];
    for i in 0..d {
        for j in (0..d).filter(|&j| j != i) {
            let r = mean_of(&|row| z(row, i) * z(row, j));
            out[i * d + j] = r;
            above += mean_of(&|row| (z(row, i) * z(row, j)).powi(2)) - r * r;
            below += r * r;
        }
    }
    let n = 1.0 / p.iter().map(|p| p * p).sum::<f64>();
    let keep = 1.0 - (above / (n * below)).clamp(0.0, 1.0);
    for i in 0..d {
        for j in (0..d).filter(|&j| j != i) {
            out[i * d + j] *= keep;
        }
    }
    out
}

/// The full prior's correlations of `rows` under the default threshold.
fn prior_correlations(rows: &[WarmRow], d: usize) -> Vec<f64> {
    let p = DataPrior::set(rows, &defaults(d, BocpdEmission::Gaussian, Some(4.0)));
    let sd = |i: usize| p.scale[i * d + i].sqrt();
    (0..d * d)
        .map(|k| p.scale[k] / (sd(k / d) * sd(k % d)))
        .collect()
}

/// Under uneven weights the correlations are the weighted ones and the
/// intensity counts the rows by Kish's size, over the rows with no value left
/// out; two of them are enough where their weights differ, and the
/// correlation they give, 1 or −1, is drawn to 0 by 0.28.
#[test]
fn the_correlations_are_drawn_by_the_weights_own_count() {
    let (rows, far) = uneven_rows(3);
    let mut others = rows.clone();
    others.remove(far);
    let (got, want) = (
        prior_correlations(&rows, 3),
        shrunk_by_definition(&others, 3),
    );
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-13, "{got:?} {want:?}");
    }
    assert!(want[1] > 0.3 && want[1] < 0.99, "{want:?}");

    // Six rows: in each of the last four, one value is far.
    let near = [
        [1.0, 2.0],
        [2.0, 1.0],
        [1.5, 0.5],
        [0.5, 1.5],
        [2.5, 2.5],
        [0.0, 0.0],
    ];
    let mut two: Vec<WarmRow> = near.iter().map(|x| row(x, 1.0)).collect();
    two[1].weight = 1.8;
    for (t, r) in two.iter_mut().enumerate().skip(2) {
        r.x[t % 2] = 10f64.powi(5 + t as i32);
    }
    let cells = start::Cells::of(&two, 2, 4.0).unwrap();
    assert_eq!(
        (0..6).filter(|&i| cells.whole(i)).collect::<Vec<_>>(),
        [0, 1]
    );
    let (got, want) = (
        prior_correlations(&two, 2),
        shrunk_by_definition(&two[..2], 2),
    );
    assert!((got[1] - want[1]).abs() < 1e-13, "{got:?} {want:?}");
    assert!(got[1] < -0.5 && got[1] > -0.99, "{got:?}");
}

/// The level the features stand at is in no variance and no correlation: at
/// a million and at a billion the prior is the one the same rows give about
/// 0, which is the definition's, to four roundings of the level: a mean
/// there is known no closer. The rows are in 64ths, so a level added to them
/// is exact.
#[test]
fn a_level_changes_no_correlation() {
    let d = 3;
    let at = |level: f64| -> Vec<WarmRow> {
        normal_rows(31, 24, d)
            .iter()
            .enumerate()
            .map(|(t, e)| {
                let x = [e[0], 0.8 * e[0] + 0.6 * e[1], e[2] - 0.7 * e[0]];
                let x = x.map(|x| (64.0 * x).round() / 64.0 + level);
                row(&x, 1.0 + (t % 3) as f64)
            })
            .collect()
    };
    let cfg = defaults(d, BocpdEmission::Gaussian, Some(4.0));
    let scale = |level: f64| DataPrior::set(&at(level), &cfg).scale;
    let (got, want) = (
        prior_correlations(&at(0.0), d),
        shrunk_by_definition(&at(0.0), d),
    );
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-13, "{got:?} {want:?}");
    }
    assert!(want[1] > 0.5 && want[2] < -0.3, "{want:?}");
    let about_0 = scale(0.0);
    for level in [1e6_f64, -1e6, 1e9] {
        let close = 4.0 * f64::EPSILON * level.abs();
        for (g, w) in scale(level).iter().zip(&about_0) {
            assert!((g - w).abs() < close, "{level} {g} {w}");
        }
    }
}

/// When the warm-up ends, by its own condition: the scale of every row, and
/// that of the rows kept, each known to a relative error of 0.5, which is a
/// Kish's size of 9, or twice the rows the first was reached at.
fn ends_by_definition(rows: &[WarmRow]) -> usize {
    let known = |rows: &mut dyn Iterator<Item = &WarmRow>| {
        let (a, b) = rows.fold((0.0, 0.0), |(a, b), r| (a + r.weight, b + r.weight.powi(2)));
        a * a / b >= 9.0 - 1e-9
    };
    let mut first = None;
    for n in 1..=rows.len() {
        let held = &rows[..n];
        let now = known(&mut held.iter());
        if now && first.is_none() {
            first = Some(n);
        }
        let x: Vec<f64> = held.iter().map(|r| r.x[0]).collect();
        let w: Vec<f64> = held.iter().map(|r| r.weight).collect();
        let kept = kept_of(&x, &w, 4.0);
        let rest = known(&mut held.iter().zip(&kept).filter(|(_, k)| **k).map(|(r, _)| r));
        if (now && rest) || first.is_some_and(|f| n >= 2 * f) {
            return n;
        }
    }
    panic!("still warming")
}

/// The row the warm-up of `rows` ends on.
fn ends(rows: &[WarmRow]) -> usize {
    ends_under(BocpdEmission::Diag, rows)
}

fn ends_under(emission: BocpdEmission, rows: &[WarmRow]) -> usize {
    let d = rows[0].x.len();
    let mut m = Bocpd::new(defaults(d, emission, Some(4.0))).unwrap();
    for (t, r) in rows.iter().enumerate() {
        m.step(&r.x, &[], 1.0, r.weight);
        if !m.warming() {
            return t + 1;
        }
    }
    panic!("still warming")
}

/// A full covariance can be positive definite only from `d + 1` rows about
/// their mean, and the warm-up waits for one more: for nine rows, or `d + 2`
/// where that is more.
#[test]
fn a_full_warm_up_waits_for_more_rows_than_features() {
    for d in 2..13 {
        let rows: Vec<WarmRow> = normal_rows(700, 40, d)
            .iter()
            .map(|x| row(x, 1.0))
            .collect();
        assert_eq!(
            ends_under(BocpdEmission::Gaussian, &rows),
            9.max(d + 2),
            "{d}"
        );
        assert_eq!(ends_under(BocpdEmission::Diag, &rows), 9, "{d}");
    }
}

/// Under uneven weights the warm-up waits for the kept rows' Kish's size,
/// with far rows that hold a fair share of the weight; and a row so heavy
/// that the scale is no longer known to its precision does not end it, even
/// where it holds more than half the weight and so leaves nothing out.
#[test]
fn a_warm_up_of_uneven_weights_ends_by_kishs_size() {
    let mut later = 0;
    for seed in 0..40 {
        let mut rng = Normals::new(600 + seed);
        let rows: Vec<WarmRow> = (0..80)
            .map(|t| {
                let far = if t % 7 == 2 {
                    1e5 * (t + 1) as f64
                } else {
                    0.0
                };
                row(&[rng.normal() + far], 1.0 + (5.0 * rng.unit()).floor())
            })
            .collect();
        let want = ends_by_definition(&rows);
        assert_eq!(ends(&rows), want, "{seed}");
        let all = (1..).find(|&n| {
            let w = rows[..n].iter().map(|r| r.weight);
            w.clone().sum::<f64>().powi(2) / w.map(|w| w * w).sum::<f64>() >= 9.0
        });
        later += usize::from(want > all.unwrap());
    }
    assert!(later > 20, "{later}");

    let mut rows: Vec<WarmRow> = normal_rows(12, 40, 1).iter().map(|x| row(x, 1.0)).collect();
    rows[3].x[0] = 1e6;
    assert_eq!(ends(&rows), 10);
    rows[9].weight = 100.0;
    assert_eq!(
        kept_of(&[0.0, 1.0, 9e9], &[1.0, 1.0, 100.0], 4.0),
        [true; 3]
    );
    assert_eq!((ends(&rows), ends_by_definition(&rows)), (18, 18));
}

/// The weights' unit is no part of the prior at the ends of what a weight may
/// be, where their squares are not doubles to spare.
#[test]
fn weights_of_any_size_set_one_prior() {
    for (d, emission) in [(3, BocpdEmission::Gaussian), (2, BocpdEmission::Diag)] {
        let (rows, _) = uneven_rows(d);
        let cfg = defaults(d, emission, Some(4.0));
        let want = DataPrior::set(&rows, &cfg);
        assert!(want.scale[0] < 100.0);
        for power in [-320, -40, 40, 320] {
            let mut scaled = rows.clone();
            scaled.iter_mut().for_each(|r| r.weight *= 2f64.powi(power));
            assert_eq!(DataPrior::set(&scaled, &cfg), want, "2^{power}");
        }
    }
}

/// A `covariance_prior` is the prior's scale itself where the degrees of
/// freedom come with it, and under every covariance but the full one of two
/// features or more, where there is nothing to multiply; and with neither
/// given the configuration's own is the unit matrix.
#[test]
fn a_given_covariance_is_multiplied_only_where_it_is_a_mean() {
    let shrunk = |d: usize, emission: BocpdEmission, v: Option<f64>, nu: Option<f64>| {
        let mut cfg = defaults(d, emission, None);
        cfg.prior_scale = v.map(|v| vec![v]);
        cfg.prior_nu = nu;
        Bocpd::new(cfg.clone()).unwrap();
        cfg.psi0()
    };
    let full = BocpdEmission::Gaussian;
    // `ν₀ − d − 1` is 21 at 24 degrees of freedom and 1.5 by default.
    assert_eq!(shrunk(2, full, Some(2.0), Some(24.0)), [2.0, 0.0, 0.0, 2.0]);
    assert_eq!(shrunk(2, full, Some(2.0), None), [3.0, 0.0, 0.0, 3.0]);
    assert_eq!(shrunk(2, full, None, None), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(shrunk(1, full, Some(2.0), None), [2.0]);
    for emission in [BocpdEmission::Diag, BocpdEmission::Robust] {
        assert_eq!(shrunk(2, emission, Some(2.0), None), [2.0, 0.0, 0.0, 2.0]);
    }
}

/// One feature has no correlation, so its full covariance is its variance:
/// the prior the first rows set is the diagonal's at any degrees of freedom,
/// a far value left out or not, and it holds no `ν₀` of its own.
#[test]
fn a_full_prior_of_one_feature_is_the_diagonals() {
    let (rows, _) = uneven_rows(1);
    for c in [None, Some(4.0)] {
        for nu in [None, Some(10.0)] {
            let of = |emission| {
                let mut cfg = defaults(1, emission, c);
                cfg.prior_nu = nu;
                DataPrior::set(&rows, &cfg)
            };
            let full = of(BocpdEmission::Gaussian);
            assert_eq!(full, of(BocpdEmission::Diag), "{c:?} {nu:?}");
            assert_eq!(full.nu0, None);
        }
    }
}

/// The `ν₀` a prior was made for is the one it is read under, whatever the
/// configuration's default has become; and a saved one under which the full
/// covariance has no mean, `d + 1` or less, or that is no number, is damage.
#[test]
fn a_saved_prior_keeps_the_degrees_of_freedom_it_was_made_for() {
    let rows = normal_rows(23, 60, 3);
    let mut m = Bocpd::new(defaults(3, BocpdEmission::Gaussian, Some(4.0))).unwrap();
    run(&mut m, &rows[..30]);
    assert_eq!((m.cfg().nu0(), m.nu0()), (6.0, 6.0));
    let with = |nu: f64| {
        let mut s = m.state();
        let ModelState::Bocpd(b) = &mut s.model else {
            unreachable!()
        };
        b.data_prior.as_mut().unwrap().nu0 = Some(nu);
        Bocpd::restore(&s)
    };
    for bad in [
        4.0,
        3.5,
        0.0,
        -9.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert!(with(bad).is_err(), "{bad}");
    }
    for good in [4f64.next_up(), 6.0, 24.0] {
        assert_eq!(with(good).unwrap().nu0(), good);
    }
    assert_ne!(
        run(&mut with(24.0).unwrap(), &rows[30..]),
        run(&mut with(6.0).unwrap(), &rows[30..])
    );
}

/// `inf` is no threshold, and each setting alone makes the extras worth
/// keeping.
#[test]
fn a_setting_alone_is_kept_and_inf_is_none() {
    for (c, want) in [
        (None, None),
        (Some(f64::INFINITY), None),
        (Some(4.0), Some(4.0)),
    ] {
        let cfg = defaults(2, BocpdEmission::Diag, c);
        assert_eq!(cfg.warm_outlier_threshold(), want);
    }
    assert!(BocpdCfgExtras::default().is_empty());
    let sets: [fn(&mut BocpdCfgExtras); 7] = [
        |e| e.nb_hazard = Some((2, 0.1)),
        |e| e.obs_var = Some(vec![1.0]),
        |e| e.max_state_bytes = Some(4096),
        |e| e.prior_level = BocpdPriorLevel::Birth,
        |e| e.max_break_date_error = Some(0.5),
        |e| e.warm_outlier_threshold = Some(4.0),
        |e| e.start = BocpdStart::Shrunk,
    ];
    for (i, set) in sets.iter().enumerate() {
        let mut e = BocpdCfgExtras::default();
        set(&mut e);
        assert!(!e.is_empty(), "{i}");
    }
}
