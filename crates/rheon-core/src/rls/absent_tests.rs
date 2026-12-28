//! `rls` without a prior against its definition: decayed weighted least
//! squares by `crate::oracle`'s LU, over the columns the rows excite.

use super::*;
use crate::gramfit::shard_merge::merge_rls;
use crate::{OnlineModel, oracle};

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (a, b) = (uniform(s), uniform(s));
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

fn cfg(k: usize, half_life: f64) -> RlsCfg {
    RlsCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        delta: 0.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    }
}

fn model(k: usize, half_life: f64) -> Rls {
    Rls::new(cfg(k, half_life)).unwrap()
}

/// A row: its features, its target, its clock step and its weight.
type Row = (Vec<f64>, f64, f64, f64);

/// `n` rows of `k` standard normal features and a target of slopes 1, -1/2,
/// 1/4, ..., noise 0.17 and an intercept of 3, at uneven weights and steps.
fn rows(k: usize, n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
            let signal: f64 = x
                .iter()
                .enumerate()
                .map(|(j, v)| v * (-0.5_f64).powi(j as i32))
                .sum();
            let y = 3.0 + signal + 0.17 * normal(&mut s);
            let (d, w) = ([1.0, 0.5, 2.0][i % 3], [1.0, 3.0, 0.25, 2.0][i % 4]);
            (x, y, d, w)
        })
        .collect()
}

fn feed(m: &mut Rls, rows: &[Row]) {
    for (x, y, d, w) in rows {
        m.step(x, &[Some(*y)], *d, *w);
    }
}

/// The normal equations of the last rows of `rows`, every step decayed at
/// `half_life`, over the intercept and the features of `of`; the weights end
/// at the last row's stamp.
fn equations(rows: &[Row], half_life: f64, of: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let k = of.len() + 1;
    let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
    let mut age = 0.0;
    for (x, y, d, w) in rows.iter().rev() {
        let w = w * 0.5_f64.powf(age / half_life);
        let z: Vec<f64> = std::iter::once(1.0)
            .chain(of.iter().map(|&j| x[j]))
            .collect();
        for i in 0..k {
            b[i] += w * z[i] * y;
            for j in 0..k {
                a[i * k + j] += w * z[i] * z[j];
            }
        }
        age += d;
    }
    (a, b)
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: {got:?} against {want:?}"
        );
    }
}

fn pivots(m: &Rls) -> Vec<f64> {
    let k = m.cfg.k_total();
    (0..k).map(|i| m.r[base(k, i) + i]).collect()
}

/// Every row from the first that determines the fit: weighted least squares,
/// at any half-life the long-step rule leaves alone.
#[test]
fn the_fit_is_least_squares() {
    for hl in [f64::INFINITY, 200.0, 25.0] {
        let rows = rows(3, 300, 7);
        let mut m = model(3, hl);
        for n in 1..=rows.len() {
            feed(&mut m, &rows[n - 1..n]);
            if n >= 8 {
                let (a, b) = equations(&rows[..n], hl, &[0, 1, 2]);
                let want = oracle::solve(&a, &b);
                close(&m.beta[0], &want, 1e-8, &format!("{hl}, row {n}"));
            }
        }
        assert!(m.faded.is_some_and(|t| t <= 1.0));
    }
}

/// The columns a test of units is made on: two that move, one that holds a
/// value, a copy of the first, and a sum of the first two.
fn awkward(x: &[f64]) -> Vec<f64> {
    vec![x[0], 0.87, x[1], 1.7 * x[0], x[0] + x[1]]
}

/// A factor of a power of two on each feature, another on every weight and
/// another on the target move no prediction by a bit, the first rows' and the
/// directions with no information among them.
#[test]
fn no_unit_moves_a_prediction() {
    let units = [1e-9_f64, 3e6, 1e-3, 2e11, 5.0].map(|u| 2f64.powi(u.log2().round() as i32));
    for hl in [f64::INFINITY, 30.0] {
        let (mut m, mut scaled) = (model(5, hl), model(5, hl));
        for (x, y, d, w) in rows(2, 2000, 3) {
            let x = awkward(&x);
            let u: Vec<f64> = x.iter().zip(units).map(|(v, u)| v * u).collect();
            let a = m.step(&x, &[Some(y)], d, w).pred[0];
            let b = scaled.step(&u, &[Some(y * 1024.0)], d, w * 0.25).pred[0];
            assert_eq!((a * 1024.0).to_bits(), b.to_bits());
        }
        assert_eq!(pivots(&m).iter().filter(|d| **d == 0.0).count(), 3);
        assert_eq!(pivots(&scaled).iter().filter(|d| **d == 0.0).count(), 3);
    }
}

/// A direction the rows never excite keeps a pivot of exactly 0, over many
/// rows, under a decay and across long gaps, where rounding would build one;
/// its coefficient is 0 and the others are the fit's without it.
#[test]
fn a_direction_with_no_information_keeps_no_pivot() {
    // The feature that is a sum has the first two before it.
    type Shape = fn(&[f64]) -> Vec<f64>;
    let shapes: [(&str, Shape); 4] = [
        ("constant", |x| vec![x[0], x[1], 1000.3]),
        ("zero", |x| vec![x[0], x[1], 0.0]),
        ("copy", |x| vec![x[0] + 7.7, x[1], 1.7 * (x[0] + 7.7)]),
        ("sum", |x| vec![x[0], x[1], 1000.3 * x[0] + x[1]]),
    ];
    for (what, shape) in shapes {
        for (hl, gap) in [(f64::INFINITY, 1.0), (1000.0, 1.0), (1000.0, 2e5)] {
            let mut m = model(3, hl);
            let mut all = rows(2, 12_000, 11);
            for (i, row) in all.iter_mut().enumerate() {
                row.0 = shape(&row.0);
                row.2 = if i % 4000 == 3999 { gap } else { 1.0 };
            }
            for row in &all {
                feed(&mut m, std::slice::from_ref(row));
                assert_eq!((pivots(&m)[3], m.beta[0][3]), (0.0, 0.0), "{what}");
            }
            if gap == 1.0 {
                let (a, b) = equations(&all, hl, &[0, 1]);
                let want = oracle::solve(&a, &b);
                close(&m.beta[0][..3], &want, 1e-7, what);
            }
        }
    }
}

/// The feature's place in the row does not matter: with the dead one first
/// the rest are still the fit's without it.
#[test]
fn a_dead_feature_before_the_others_is_left_out() {
    let mut all = rows(3, 400, 5);
    for row in &mut all {
        row.0[0] = -3.3;
    }
    let mut m = model(3, 100.0);
    feed(&mut m, &all);
    let (a, b) = equations(&all, 100.0, &[1, 2]);
    let want = oracle::solve(&a, &b);
    let got = [m.beta[0][0], m.beta[0][2], m.beta[0][3]];
    close(&got, &want, 1e-9, "without the first");
    assert_eq!(m.beta[0][1], 0.0);
}

/// A feature that moved and then holds a value has the fit's slope, which
/// the rows since still move through the other coefficients for some
/// half-lives, and then keeps it: both of its sums decay alike, and no
/// rounding is added to them. It is learned afresh once it moves again.
#[test]
fn a_feature_that_goes_quiet_keeps_its_slope() {
    let (mut m, mut s) = (model(2, 20.0), 9u64);
    let mut all: Vec<Row> = Vec::new();
    let mut held = f64::NAN;
    for i in 0..5000 {
        let (a, b) = (normal(&mut s), normal(&mut s));
        let quiet = (300..4000).contains(&i);
        let x = if quiet { 0.87 } else { 0.87 + b };
        let slope = if i < 4000 { 0.5 } else { -2.0 };
        let y = a + slope * x + 0.17 * normal(&mut s);
        m.step(&[a, x], &[Some(y)], 1.0, 1.0);
        all.push((vec![a, x], y, 1.0, 1.0));
        if (300..400).contains(&i) {
            let (a, b) = equations(&all, 20.0, &[0, 1]);
            close(&m.beta[0], &oracle::solve(&a, &b), 1e-7, "while it settles");
        }
        if i == 1300 {
            held = m.beta[0][2];
            assert!((held - 0.5).abs() < 0.2, "{held}");
        }
        if quiet && i > 1300 {
            assert!((m.beta[0][2] - held).abs() < 1e-9, "row {i}: {:?}", m.beta);
        }
    }
    assert!((m.beta[0][2] + 2.0).abs() < 0.2, "{:?}", m.beta);
}

/// A feature's spread against its level: its slope is the fit's on the
/// feature less its level, at a level of 1e5 with a spread of 1e-10 of it,
/// where the information matrix holds no digit of the spread. At one of 1e-15
/// the doubles hold a few values of it, and it reads as constant.
#[test]
fn a_spread_is_read_down_to_the_rounding_of_the_rows() {
    let level = 100_000.0;
    for hl in [f64::INFINITY, 100.0] {
        for (spread, read) in [(1e-6, true), (1e-8, true), (1e-10, true), (1e-15, false)] {
            let mut m = model(2, hl);
            let mut centred = rows(2, 1500, 4);
            for row in &mut centred {
                let x = level * (1.0 + spread * row.0[1]);
                m.step(&[row.0[0], x], &[Some(row.1)], row.2, row.3);
                // In units of the spread, exactly what the model was given.
                row.0[1] = (x - level) / (level * spread);
            }
            if !read {
                assert_eq!((pivots(&m)[2], m.beta[0][2]), (0.0, 0.0), "{spread}");
                continue;
            }
            let (a, b) = equations(&centred, hl, &[0, 1]);
            let want = oracle::solve(&a, &b);
            let got = [m.beta[0][1], m.beta[0][2] * level * spread];
            // The level's own ulps are 1e-6 of a spread of 1e-10.
            close(&got, &want[1..], 1e-4, &format!("{hl}, {spread}"));
        }
    }
}

/// A trend on epoch seconds at a half-life of 10 rows: the slope is that of
/// the fit on the seconds since the last row.
#[test]
fn a_trend_on_epoch_seconds_is_read() {
    let (mut m, mut s) = (model(1, 10.0), 77u64);
    let mut all: Vec<Row> = Vec::new();
    for i in 0..400 {
        let t = 1_790_000_000.0 + f64::from(i);
        let y = 0.3 * f64::from(i) + 0.5 * normal(&mut s);
        m.step(&[t], &[Some(y)], 1.0, 1.0);
        all.push((vec![f64::from(i - 399)], y, 1.0, 1.0));
        if i > 20 {
            let last = f64::from(i - 399);
            let since: Vec<Row> = all
                .iter()
                .map(|(x, y, d, w)| (vec![x[0] - last], *y, *d, *w))
                .collect();
            let (a, b) = equations(&since, 10.0, &[0]);
            let want = oracle::solve(&a, &b);
            assert!((m.beta[0][1] - want[1]).abs() < 1e-6, "row {i}");
            // The fit at the last row, where the level cancels.
            let fit = m.predict(&[t], 0.0).pred[0];
            assert!((fit - want[0]).abs() < 1e-5, "row {i}: {fit} {want:?}");
        }
    }
}

/// No pivot is built from rounding over 20,000 rows, under weights in blocks
/// and after gaps, where the weight held says little of the rounding the
/// factor carries.
#[test]
fn no_pivot_is_built_from_rounding() {
    for (hl, gap) in [
        (f64::INFINITY, 1.0),
        (5000.0, 1.0),
        (5000.0, 150_000.0),
        (50.0, 600.0),
    ] {
        for block in [1.0, 1e4, 1e-4] {
            let mut m = model(4, hl);
            for (i, (x, y, _, _)) in rows(2, 20_000, 19).into_iter().enumerate() {
                let d = if i % 3500 == 3499 { gap } else { 1.0 };
                let w = if (i / 3000) % 2 == 0 { 1.0 } else { block };
                let x = [x[0] + 7.7, 1000.3, 1.7 * (x[0] + 7.7), 1000.3 * x[0] + 2.0];
                m.step(&x, &[Some(y)], d, w);
                assert_eq!(pivots(&m)[2..], [0.0; 3], "{hl} {gap} {block}, row {i}");
            }
        }
    }
}

/// `D`: a row adds the rounding of one fold to what the entries keep, a decay
/// alone neither adds nor takes any, and a model with a prior counts none.
#[test]
fn the_folds_are_counted_by_what_the_entries_keep() {
    let mut m = model(1, 10.0);
    let row = |m: &mut Rls, y: Option<f64>, d: f64, w: f64| {
        m.step(&[1.0], &[y], d, w);
        m.folds
    };
    assert_eq!(row(&mut m, None, 1.0, 1.0), 0.0);
    assert_eq!(row(&mut m, Some(1.0), 0.0, 3.0), 1.0);
    // Three of the four units of weight are the first row's.
    assert_eq!(row(&mut m, Some(1.0), 0.0, 1.0), 1.75);
    assert_eq!(row(&mut m, None, 5.0, 1.0), 1.75);
    assert_eq!(row(&mut m, Some(1.0), 5.0, 0.0), 1.75);
    // Ten units of the clock since: 2 against 2.
    let next = row(&mut m, Some(1.0), 0.0, 2.0);
    assert!((next - 1.875).abs() < 1e-12, "{next}");
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(Rls::restore(&decoded).unwrap().folds, m.folds);
    let mut prior = Rls::new(RlsCfg {
        delta: 1.0,
        ..cfg(1, 10.0)
    })
    .unwrap();
    assert_eq!(row(&mut prior, Some(1.0), 0.0, 3.0), 0.0);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        m.folds = bad;
        assert!(Rls::restore(&m.state()).is_err(), "{bad}");
    }
}

/// Both sides of the entry test, on a column of norm 5 (4 above a pivot of
/// 3): `8 (j + 1) (D + 1)` ulps of the norm times the root of the row's
/// leverage so far, and never more than `2^-26` of it.
#[test]
fn an_entry_is_rounding_up_to_what_its_folds_can_round() {
    let r = [2.0, 4.0, 3.0];
    for (folds, unit) in [
        (0.0, 16.0 * f64::EPSILON),
        (99.0, 1600.0 * f64::EPSILON),
        (2f64.powi(22) - 1.0, 2f64.powi(-26)),
        (1e12, 2f64.powi(-26)),
    ] {
        let at =
            |z: f64, sine: f64, diag: f64| absent::is_rounding(&r, 2, 1, diag, &[sine, z], folds);
        for (sine, diag, size) in [(1.0, 3.0, 5.0), (0.5, 3.0, 2.5), (-1.0, 0.0, 4.0)] {
            let edge = size * unit;
            assert!(at(edge, sine, diag) && at(-edge, sine, diag), "{size}");
            assert!(!at(edge.next_up(), sine, diag), "{size}");
        }
        assert!(
            !at(1e-300, 0.0, 3.0),
            "a row the pivots before hold no part of"
        );
        let read = |z: f64, h: f64| absent::is_rounding_at(&r, 2, 1, z, h, folds);
        assert!(read(5.0 * unit, 1.0) && !read((5.0 * unit).next_up(), 1.0));
        assert!(read(2.5 * unit, 0.25) && !read((2.5 * unit).next_up(), 0.25));
    }
    // Two sines: 1 - (1 - 1/4)(1 - 1/4) = 7/16 of the squares; the third
    // column, so 24 ulps a fold.
    let r3 = [1.0, 0.0, 4.0, 1.0, 0.0, 3.0];
    let two = |z: f64| absent::is_rounding(&r3, 3, 2, 3.0, &[0.5, 0.5, z], 9.0);
    let edge = 5.0 * 240.0 * f64::EPSILON * (7.0_f64 / 16.0).sqrt();
    assert!(two(edge * (1.0 - 1e-14)) && !two(edge * (1.0 + 1e-14)));
    // Column where `diag > off_diag` so `diag^2 - v^2 > 0` stays a normal
    // square (norm = sqrt(4^2 + 3^2) = 5, not sqrt(4^2 - 3^2) = sqrt(7)).
    let r_diag = [2.0, 3.0, 4.0];
    let edge = 5.0 * 16.0 * f64::EPSILON;
    assert!(absent::is_rounding(&r_diag, 2, 1, 4.0, &[1.0, edge], 0.0));
    assert!(!absent::is_rounding(
        &r_diag,
        2,
        1,
        4.0,
        &[1.0, edge.next_up()],
        0.0
    ));
}

/// A pivot, or what stands over it, is out of the normal doubles or is not.
#[test]
fn a_direction_runs_out_below_the_normal_doubles() {
    let least = f64::MIN_POSITIVE;
    let out = |d: f64, over: &[f64]| absent::ran_out(d, over.iter().copied());
    assert!(!out(least, &[1.0, -least, 0.0]) && !out(1.0, &[]));
    assert!(out(least.next_down(), &[1.0]) && out(0.0, &[1.0]));
    assert!(out(1.0, &[1.0, least.next_down()]) && out(1.0, &[-5e-324]));
    let mut absent_row = [0.0, 0.0];
    let mut u = vec![vec![0.0]];
    assert!(!absent::clear_if_out(&mut absent_row, &mut u, 0));
    let mut sub_row = [least.next_down(), 1.0];
    let mut u = vec![vec![1.0]];
    assert!(absent::clear_if_out(&mut sub_row, &mut u, 0));
    assert_eq!(sub_row, [0.0, 0.0]);
    assert_eq!(u[0][0], 0.0);
}

/// A feature held at a value for 2,000 half-lives keeps its slope to its
/// digits. Held for 2,300, its sums have left the doubles, where they stop
/// decaying: it has no pivot, no coefficient and no variance, in any unit of
/// the target, and the row after it moves is predicted as by a fit that never
/// saw it move.
#[test]
fn a_feature_held_past_the_doubles_has_no_slope() {
    for null_rows in [false, true] {
        for unit in [1.0, 2f64.powi(-20)] {
            let (mut m, mut never) = (model(2, 1.0), model(2, 1.0));
            let mut held = f64::NAN;
            for (i, (x, _, _, _)) in rows(2, 2400, 23).into_iter().enumerate() {
                let b = if i < 30 { 0.87 + x[1] } else { 0.87 };
                let y = unit * (3.0 + x[0] + 0.5 * b + 0.01 * (7.0 * i as f64).sin());
                // Every tenth row teaches nothing, and decays apart.
                let y = (!null_rows || i % 10 != 9).then_some(y);
                m.step(&[x[0], b], &[y], 1.0, 1.0);
                never.step(&[x[0], 0.87], &[y], 1.0, 1.0);
                let slope = m.beta[0][2] / unit;
                if i == 150 {
                    held = slope;
                    assert!((held - 0.5).abs() < 0.1, "{held}");
                }
                if (150..2000).contains(&i) {
                    assert!((slope - held).abs() < 1e-9, "row {i}: {slope} {held}");
                }
                if i >= 2300 {
                    assert_eq!((pivots(&m)[2], m.beta[0][2]), (0.0, 0.0), "row {i}");
                }
            }
            let Some(crate::CoefVariance::PerNoise(var)) = m.coef_variance() else {
                panic!("a variance");
            };
            assert_eq!(var[0][2], f64::INFINITY);
            let (a, b) = (m.predict(&[0.4, 2.0], 1.0), never.predict(&[0.4, 2.0], 1.0));
            let (a, b) = (a.pred[0] / unit, b.pred[0] / unit);
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
    }
}

/// The bound that spares the exact test: with or without it the factor is the
/// same, a model just loaded forms it, and it never falls under `tr A`.
#[test]
fn the_bound_on_the_trace_decides_nothing() {
    let mut m = model(5, 40.0);
    for (i, (x, y, d, w)) in rows(2, 600, 8).into_iter().enumerate() {
        let mut fresh = m.clone();
        fresh.trace = TraceBound::default();
        let y = (i % 9 != 4).then_some(y);
        for m in [&mut m, &mut fresh] {
            m.step(&awkward(&x), &[y], d, w);
        }
        assert_eq!((&m.r, &m.u, &m.beta), (&fresh.r, &fresh.u, &fresh.beta));
        for m in [&m, &fresh] {
            if let Some(bound) = m.trace.0 {
                assert!(bound >= absent::trace(&m.r) * (1.0 - 1e-12));
            }
        }
        assert!(m.trace.0.unwrap() <= 1.01 * absent::trace(&m.r), "row {i}");
    }
    assert_eq!(TraceBound(Some(1.0)), TraceBound(None));
}

/// The first rows: a row of weight 0 leaves everything as it was, one row
/// is the intercept, and nothing is ever not a number.
#[test]
fn the_first_rows_are_finite() {
    let mut m = model(3, 50.0);
    let empty = m.clone();
    m.step(&[1.0, 2.0, 3.0], &[Some(4.0)], 1.0, 0.0);
    assert_eq!((&m.r, &m.u, &m.beta), (&empty.r, &empty.u, &empty.beta));
    m.step(&[1.0, 2.0, 3.0], &[Some(4.0)], 1.0, 2.0);
    assert_eq!(m.beta[0], [4.0, 0.0, 0.0, 0.0]);
    // The same row again adds no direction.
    m.step(&[1.0, 2.0, 3.0], &[Some(6.0)], 0.0, 2.0);
    close(
        &m.beta[0],
        &[5.0, 0.0, 0.0, 0.0],
        1e-15,
        "the mean of the two",
    );
    assert_eq!(pivots(&m)[1..], [0.0; 3]);
    for row in rows(3, 12, 2) {
        feed(&mut m, &[row]);
        let all = m.r.iter().chain(&m.u[0]).chain(&m.beta[0]);
        assert!(all.into_iter().all(|v| v.is_finite()));
    }
    assert!(pivots(&m).iter().all(|d| *d > 0.0));
}

/// No prior is credited to the rows: the gate counts every coefficient.
#[test]
fn the_gate_counts_every_coefficient() {
    let mut m = model(3, f64::INFINITY);
    m.set_inflation_form(crate::InflationForm::Bound);
    m.set_inflation_limit(2f64.sqrt());
    assert_eq!(m.gate_count(), 4.0);
    let mut opened = None;
    for (i, mut row) in rows(3, 30, 6).into_iter().enumerate() {
        row.3 = 1.0;
        feed(&mut m, &[row]);
        if opened.is_none() && !m.start.is_closed(0) {
            opened = Some(i + 1);
        }
    }
    assert_eq!(opened, Some(10), "N > 2 e + 1 = 9");
}

/// A row's leverage and the coefficients' variance are the fit's over the
/// columns the rows excite: a row off the value a feature has held leans on
/// nothing the rows have seen.
#[test]
fn the_leverage_leaves_out_what_no_row_excites() {
    let all: Vec<Row> = rows(2, 3000, 12)
        .into_iter()
        .map(|(x, y, _, _)| (vec![x[0], 0.87, x[1]], y, 1.0, 1.0))
        .collect();
    let mut m = model(3, 300.0);
    feed(&mut m, &all);
    let (a, _) = equations(&all, 300.0, &[0, 2]);
    let inv = oracle::inverse(&a);
    let z = [1.0, 0.3, 0.87, -1.2];
    let want = oracle::quad_form(&a, &[1.0, 0.3, -1.2]);
    let got = m.leverage(&z);
    assert!((got - want).abs() < 1e-9 * want, "{got} {want}");
    let (mut v, mut u) = (Vec::new(), Vec::new());
    let h = m.solve_gram_in(&z, &mut v, &mut u).unwrap();
    assert!((h - want).abs() < 1e-9 * want);
    let row = [1.0, 0.3, -1.2];
    let solved: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| inv[i * 3 + j] * row[j]).sum())
        .collect();
    close(&[u[0], u[1], u[3]], &solved, 1e-9, "the solution");
    assert_eq!(u[2], 0.0);

    let off = [1.0, 0.3, 0.88, -1.2];
    assert_eq!(m.leverage(&off), f64::INFINITY);
    assert_eq!(m.solve_gram_in(&off, &mut v, &mut u), None);

    let Some(crate::CoefVariance::PerNoise(var)) = m.coef_variance() else {
        panic!("a variance");
    };
    let r = m.kish_ratio().unwrap();
    let want = [inv[0] * r, inv[4] * r, inv[8] * r];
    close(&[var[0][0], var[0][1], var[0][3]], &want, 1e-9, "variance");
    assert_eq!(var[0][2], f64::INFINITY);
}

/// What is left of a row at a pivot is asked for rounding only where it is
/// more than the pivot: one equal to it is a row's own share, and adds 1 to
/// the leverage. Both are under the rounding of the column here.
#[test]
fn what_is_left_at_the_pivots_own_size_is_no_rounding() {
    let mut m = model(1, 300.0);
    let d = 2.0_f64.powi(-50);
    m.r.copy_from_slice(&[1.0, 1.0, d]);
    let (mut v, mut u) = (Vec::new(), Vec::new());
    for (left, want) in [(d, 2.0), (-d, 2.0), (2.0 * d, 1.0), (-2.0 * d, 1.0)] {
        let z = [1.0, 1.0 + left];
        assert_eq!(z[1] - 1.0, left);
        assert!(absent::is_rounding_at(&m.r, 2, 1, left, 1.0, m.folds));
        assert_eq!(m.leverage(&z), want, "{left:e}");
        assert_eq!(m.solve_gram_in(&z, &mut v, &mut u), Some(want), "{left:e}");
    }
}

/// A constraint on a feature the rows do not excite is met there, at no cost
/// to the fit: the others keep the coefficients least squares gives them.
#[test]
fn a_constraint_is_met_in_the_direction_the_rows_leave_free() {
    let all: Vec<Row> = rows(2, 500, 21)
        .into_iter()
        .map(|(x, y, d, w)| (vec![x[0], 0.87, x[1]], y, d, w))
        .collect();
    let (a, b) = equations(&all, 80.0, &[0, 2]);
    let free = oracle::solve(&a, &b);
    let mut m = Rls::new(RlsCfg {
        constraints: Some(LinearConstraints {
            matrix: vec![vec![1.0, 1.0, 1.0]],
            rhs: vec![1.0],
        }),
        ..cfg(3, 80.0)
    })
    .unwrap();
    for row in &all {
        feed(&mut m, std::slice::from_ref(row));
        assert!(m.beta[0].iter().all(|v| v.is_finite()));
        let sum: f64 = m.beta[0][1..].iter().sum();
        assert!((sum - 1.0).abs() < 1e-7, "{sum}");
    }
    let dead = 1.0 - free[1] - free[2];
    // The constant feature's slope moves its level into the intercept.
    let want = [free[0], free[1], dead, free[2]];
    let got = &m.beta[0];
    close(&got[1..], &want[1..], 1e-6, "the slopes");
    let level = got[0] + 0.87 * got[2];
    assert!((level - free[0]).abs() < 1e-6, "{level} {free:?}");
    let mut h = Vec::new();
    assert!(m.row_error_inflation_into(&[0.3, 0.87, -1.2], 1.0, &mut h));
    assert!(h[0].is_finite() && h[0] < 1.1, "{h:?}");
}

/// The factor the constraints are met in: the fit's own where every pivot is
/// there, `2^-13` of the column's norm where one is not, of the mean
/// column's for a column of zeros, and of 1 before any row.
#[test]
fn an_absent_pivot_stands_in_at_a_share_of_its_column() {
    let whole = [2.0, 4.0, 3.0];
    let got = absent::metric(&whole, 2);
    assert!(matches!(got, std::borrow::Cow::Borrowed(_)));
    assert_eq!(got, whole.as_slice());
    let share = 2f64.powi(-13);
    assert_eq!(
        absent::metric(&[2.0, 4.0, 0.0], 2),
        [2.0, 4.0, 4.0 * share].as_slice()
    );
    assert_eq!(
        absent::metric(&[2f64.sqrt() * 2.0, 0.0, 0.0], 2)[2],
        ((2f64.sqrt() * 2.0).powi(2) / 2.0).sqrt() * share
    );
    assert_eq!(absent::metric(&[0.0; 3], 2), [share, 0.0, share].as_slice());
}

/// Shards merged are the fit of all their rows, a feature that no shard saw
/// move left at 0, and one that holds another value in each shard read.
#[test]
fn shards_merge_without_a_prior() {
    let all = rows(2, 900, 31);
    for (levels, read) in [([0.87; 3], false), ([0.87, 1.5, -2.0], true)] {
        let shard = |i: usize| (all[i].0.clone(), levels[i % 3]);
        let mut one = model(3, f64::INFINITY);
        let mut parts = vec![model(3, f64::INFINITY); 3];
        for (i, (_, y, d, w)) in all.iter().enumerate() {
            let (x, level) = shard(i);
            let x = [x[0], level, x[1]];
            one.step(&x, &[Some(*y)], *d, *w);
            parts[i % 3].step(&x, &[Some(*y)], *d, *w);
        }
        assert!(parts.iter().all(|m| pivots(m)[2] == 0.0));
        let merged = merge_rls(&parts.iter().collect::<Vec<_>>()).unwrap();
        close(&merged.beta[0], &one.beta[0], 1e-9, "merged");
        assert_eq!(pivots(&merged)[2] > 0.0, read);
        let backwards = merge_rls(&parts.iter().rev().collect::<Vec<_>>()).unwrap();
        assert_eq!(merged.r, backwards.r);
        // A sum of squares holds half the digits of a factor, and the merged
        // fit goes on as one of them: no row's rounding against it is a pivot.
        assert_eq!(merged.folds, 2f64.powi(26));
        let (mut merged, fresh) = (merged, model(3, f64::INFINITY));
        assert_eq!(merge_rls(&[&fresh, &fresh]).unwrap().folds, 0.0);
        for (i, (x, y, d, w)) in rows(2, 3000, 32).iter().enumerate() {
            merged.step(&[x[0], levels[i % 3], x[1]], &[Some(*y)], *d, *w);
            assert_eq!(pivots(&merged)[2] > 0.0, read, "row {i}");
        }
    }
}

/// The factor of a sum of squares with an absent pivot is that of the sum
/// without its column, and a matrix that is no sum of squares is refused.
#[test]
fn a_semidefinite_sum_is_factored() {
    // Columns 0 and 2 of [[4, 2], [2, 5]], the second three times the first.
    let mut a = vec![4.0, 12.0, 2.0, 12.0, 36.0, 6.0, 2.0, 6.0, 5.0];
    assert!(absent::cholesky_lower_semidefinite(&mut a, 3));
    let lower = [a[0], a[3], a[4], a[6], a[7], a[8]];
    assert_eq!(lower, [2.0, 6.0, 0.0, 1.0, 0.0, 2.0]);
    // Both sides of the rounding of two terms (`(j + 1) * eps = 2 * eps` at `j = 1`).
    let eps = f64::EPSILON;
    for (left, absent) in [(2.0 * eps, true), (3.0 * eps, false)] {
        let mut a = vec![1.0, 0.5, 0.5, 0.25 + 0.25 * left];
        assert!(super::absent::cholesky_lower_semidefinite(&mut a, 2));
        assert_eq!(a[3] == 0.0, absent, "{left}");
    }
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(!absent::cholesky_lower_semidefinite(&mut [bad], 1));
    }
}

/// A fit saved with pivots absent, decayed or not, loads and goes on to the
/// bit; with a prior, a pivot of 0 in an undecayed fit is still damage.
#[test]
fn a_saved_fit_goes_on() {
    for hl in [f64::INFINITY, 60.0] {
        let all = rows(2, 400, 44);
        let mut m = model(5, hl);
        for (i, (x, y, d, w)) in all.iter().enumerate() {
            let mut back = Rls::restore(&m.state()).unwrap();
            assert_eq!(back, m, "row {i}");
            let x = awkward(x);
            m.step(&x, &[Some(*y)], *d, *w);
            back.step(&x, &[Some(*y)], *d, *w);
            assert_eq!((&back.r, &back.u, &back.beta), (&m.r, &m.u, &m.beta));
        }
        assert!(pivots(&m).contains(&0.0));
        m.cfg.delta = 1.0;
        assert_eq!(Rls::restore(&m.state()).is_err(), hl.is_infinite());
    }
}

/// A fit saved just after a long gap decides as the one that was not: the
/// weight held is then a row's, and the folds whose rounding the factor
/// carries are in the state. Without them the next rows' rounding is a pivot.
#[test]
fn a_fit_saved_after_a_long_gap_reads_rounding_as_the_one_that_was_not() {
    let shape = |x: &[f64]| vec![x[0], x[1] + 3.0, 1000.3 * x[0] + x[1]];
    let mut lost = 0;
    for seed in [3, 5, 7, 11] {
        let mut m = model(3, 5000.0);
        for (i, (x, y, _, _)) in rows(2, 15_000, seed).iter().enumerate() {
            let w = if (i / 5000) % 2 == 0 { 1e4 } else { 1.0 };
            m.step(&shape(x), &[Some(*y)], 1.0, w);
        }
        // Thirty half-lives with no target, the gap taken a row at a time.
        for (x, _, _, _) in rows(2, 300, seed + 1) {
            m.step(&shape(&x), &[None], 500.0, 1.0);
        }
        assert!(m.w_target[0] / m.prior_unit().0 < 2.0 && m.folds > 1000.0);
        // Round-trip through msgpack bytes so `skip_serializing_if = "is_none_folded"`
        // is exercised on a non-zero `folds` count.
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut back = Rls::restore(&decoded).unwrap();
        assert_eq!(back.folds, m.folds);
        assert_eq!((&back.r, &back.u, &back.beta), (&m.r, &m.u, &m.beta));
        let mut forgot = m.clone();
        forgot.folds = 0.0;
        for (x, y, _, _) in rows(2, 500, seed + 2) {
            for m in [&mut m, &mut back, &mut forgot] {
                m.step(&shape(&x), &[Some(y)], 1.0, 1.0);
            }
            assert_eq!(back, m);
            assert_eq!(pivots(&m)[3], 0.0);
            lost += usize::from(pivots(&forgot)[3] > 0.0);
        }
    }
    assert!(lost > 0, "the count is what keeps the rounding out");
}

/// Without a prior nothing is sized: the mean weight is kept, both numbers
/// of it the same, and at weights of 1 none is.
#[test]
fn no_prior_is_sized() {
    let mut m = model(2, f64::INFINITY);
    m.step(&[1.0, 2.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.prior_unit, None);
    m.step(&[2.0, -1.0], &[Some(1.0)], 1.0, 3.0);
    let both = PriorUnit {
        mean: 2.0,
        sized: 2.0,
    };
    assert_eq!(m.prior_unit, Some(both));
    let mut bread = Vec::new();
    assert!(m.bread_penalty_into(0, 1.0, &mut bread));
    // Two rows excite two of the three columns, and the last is held.
    assert_eq!(bread, [0.0, 0.0, f64::INFINITY]);
    m.step(&[0.5, 0.5], &[Some(2.0)], 1.0, 1.0);
    assert!(m.bread_penalty_into(0, 1.0, &mut bread));
    assert_eq!(bread, [0.0; 3]);
}

#[test]
fn a_prior_mean_with_no_weight_is_refused() {
    let given = |delta: f64| {
        RlsCfg {
            delta,
            coef_prior: Some(vec![vec![0.0; 3]]),
            ..cfg(2, 10.0)
        }
        .validate()
    };
    assert!(given(0.0).unwrap_err().contains("gives it no weight"));
    assert_eq!(given(1.0), Ok(()));
    assert_eq!(cfg(2, 10.0).validate(), Ok(()));
}

/// The rotations' test of a sum of squares, by its bits.
#[test]
fn a_normal_square_is_told_by_its_bits() {
    for v in [f64::MIN_POSITIVE, 1.0, f64::MAX] {
        assert!(is_normal_square(v), "{v}");
    }
    let least = f64::MIN_POSITIVE.next_down();
    for v in [0.0, -0.0, least, f64::INFINITY, f64::NAN, -f64::NAN, -1.0] {
        assert!(!is_normal_square(v), "{v}");
    }
    let v: Vec<f64> = (1..=11).map(f64::from).collect();
    for n in 0..=11 {
        let want = (n * (n + 1) * (2 * n + 1) / 6) as f64;
        assert_eq!(sum_squares(&v[..n]), want);
    }
}

/// The robust errors leave out what the fit does: a column with no pivot has
/// an infinite penalty, and one with a pivot none.
#[test]
fn a_column_with_no_pivot_is_held_in_the_bread() {
    let mut m = model(3, 200.0);
    let mut out = Vec::new();
    for (x, y, d, w) in rows(2, 60, 14) {
        feed(&mut m, &[(vec![x[0], 0.87, x[1]], y, d, w)]);
    }
    assert!(m.bread_penalty_into(0, 1.0, &mut out));
    assert_eq!(out, [0.0, 0.0, f64::INFINITY, 0.0]);
}

/// Under a constraint the same column's coefficient is placed by it, not held
/// at 0, so its penalty is the others': none.
#[test]
fn a_constraint_places_a_column_with_no_pivot_in_the_bread() {
    let mut m = Rls::new(RlsCfg {
        constraints: Some(LinearConstraints {
            matrix: vec![vec![1.0, 1.0, 1.0]],
            rhs: vec![1.0],
        }),
        ..cfg(3, 200.0)
    })
    .unwrap();
    let mut out = Vec::new();
    for (x, y, d, w) in rows(2, 60, 14) {
        feed(&mut m, &[(vec![x[0], 0.87, x[1]], y, d, w)]);
    }
    assert_eq!(pivots(&m)[2], 0.0);
    assert!(m.bread_penalty_into(0, 1.0, &mut out));
    assert_eq!(out, [0.0; 4]);
}

/// In bare mode (`delta = 0.0`), a huge `R` whose `sum(R^2)` overflows to `+inf`
/// followed by a `lam == 0.0` decay step (both learning and non-learning rows)
/// must never compute `0.0 * inf = NaN` in `self.trace.0`, silently disable
/// `absent::is_rounding`, or diverge from a saved/reloaded state.
#[test]
fn bare_trace_never_turns_nan_across_zero_decay_with_huge_factor_and_matches_reload() {
    for non_learning_gap in [false, true] {
        let mut base_m = model(2, 1.0);
        // Single row so `kish == 1.0`, then give `R` a valid finite entry `1e154`
        // whose `2.0 * absent::trace(&r)` overflows to `+inf` (as accumulated
        // from extreme valid inputs) and reload so `trace.0` starts `None`.
        base_m.step(&[1.0, 2.0], &[Some(1.0)], 0.0, 1.0);
        base_m.r[0] = 1e154;
        let bytes = rmp_serde::to_vec_named(&base_m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut m = Rls::restore(&state).unwrap();
        let mut saved = Rls::restore(&state).unwrap();
        assert!(m.trace.0.is_none());

        // Long gap (`d_clock = 2000`, `half_life = 1`): `plain == 0.0` and `kish == 1.0`
        // so `floored_decay` returns `lam == 0.0`.
        if non_learning_gap {
            // First step at `d_clock = 0` so `trace` overflows to `+inf` and must store `None`
            // (not `Some(+inf)`), then a non-learning row at `lam == 0.0`.
            m.step(&[1.0, 2.0], &[Some(1.0)], 0.0, 1.0);
            saved.step(&[1.0, 2.0], &[Some(1.0)], 0.0, 1.0);
            assert!(
                m.trace.0.is_none(),
                "overflowed trace must store None: {:?}",
                m.trace.0
            );
            m.step(&[1.0, 2.0], &[None], 2000.0, 1.0);
            saved.step(&[1.0, 2.0], &[None], 2000.0, 1.0);
            assert!(
                !m.trace.0.is_some_and(f64::is_nan),
                "trace turned NaN on non-learning lam=0: {:?}",
                m.trace.0
            );
        }
        // Subsequent strictly collinear rows (`x1 = 2 * x0`): `is_rounding` must keep
        // column 2's pivot at exact 0.0, and uninterrupted `m` must match `saved` bit for bit.
        let mut s = 17u64;
        for i in 0..40 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let x0 = ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            let x = [x0, 2.0 * x0];
            let y = 1.5 + 3.0 * x0;
            let dt = if i == 0 && !non_learning_gap {
                2000.0
            } else {
                0.0
            };
            let a = m.step(&x, &[Some(y)], dt, 1.0);
            let b = saved.step(&x, &[Some(y)], dt, 1.0);
            assert!(
                m.trace.0.is_some_and(f64::is_finite),
                "non_learning={non_learning_gap} row {i}: {:?}",
                m.trace.0
            );
            assert_eq!(a.pred.len(), b.pred.len());
            for (pa, pb) in a.pred.iter().zip(&b.pred) {
                assert_eq!(
                    pa.to_bits(),
                    pb.to_bits(),
                    "non_learning={non_learning_gap} row {i}: {pa} vs {pb}"
                );
            }
        }
        assert_eq!(pivots(&m)[2], 0.0, "non_learning={non_learning_gap}");
        assert_eq!(m, saved, "non_learning={non_learning_gap}");
    }
}

/// The cheap trace cut in `fold_bare` (`2 * eps * trace`) spares the exact
/// `absent::is_rounding` check on ordinary rows with excited features, while a
/// collinear column still reaches the exact check and keeps a zero pivot.
#[test]
fn the_trace_cut_spares_the_exact_rounding_test_on_normal_rows() {
    let reads = || ROUNDING_READS.with(std::cell::Cell::get);
    let mut m = model(2, 50.0);
    let stream = rows(2, 40, 101);
    let before = reads();
    feed(&mut m, &stream);
    assert_eq!(reads(), before, "excited features must bypass is_rounding");

    let mut collinear = model(2, 50.0);
    let before = reads();
    for (x, y, d, w) in &stream {
        collinear.step(&[x[0], 3.0 * x[0]], &[Some(*y)], *d, *w);
    }
    assert!(
        reads() > before,
        "collinear feature must reach exact is_rounding"
    );
    assert_eq!(pivots(&collinear)[2], 0.0);
}

/// When a non-learning decay row pushes a quiet direction's pivot below
/// `f64::MIN_POSITIVE`, `Rls::clear_run_out` clears the row and immediately
/// re-solves `beta` before any subsequent learning row arrives.
#[test]
fn clear_run_out_re_solves_when_a_non_learning_decay_clears_a_pivot() {
    let mut m = model(2, 1.0);
    let stream = rows(2, 2300, 29);
    // Train both features for 30 rows so every pivot is positive and feature 1
    // has a non-zero slope, then hold feature 1 constant so only its pivot
    // decays down toward `f64::MIN_POSITIVE`.
    for (i, (x, _, _, _)) in stream.iter().enumerate() {
        let b = if i < 30 { 0.87 + x[1] } else { 0.87 };
        // Slope 2.0 > 1.0 so `|u[0][2]| ≈ 2 * p[2]` stays normal until `p[2]`
        // itself approaches `f64::MIN_POSITIVE`.
        let y = 3.0 + x[0] + 2.0 * b;
        m.step(&[x[0], b], &[Some(y)], 1.0, 1.0);
        let p = pivots(&m);
        if i >= 30 && p[2] > 0.0 && p[2] < f64::MIN_POSITIVE * 1.5 {
            assert!(
                p[0] >= f64::MIN_POSITIVE * 4.0 && p[1] >= f64::MIN_POSITIVE * 4.0,
                "other pivots must stay normal: {p:?}"
            );
            assert!(
                (m.beta[0][2] - 2.0).abs() < 1e-6,
                "slope must still be active before clearing: {:?}",
                m.beta[0]
            );
            // A non-learning decay step (`y = None`, `d_clock = 4.0`) scales by
            // `root <= sqrt(0.375) ≈ 0.612`, driving pivot 2 (`< 1.5 * MIN_POSITIVE`)
            // below `f64::MIN_POSITIVE` while keeping pivots 0 and 1 normal, so
            // `clear_run_out` must zero pivot 2 and re-solve `beta`.
            m.step(&[x[0], b], &[None], 4.0, 1.0);
            assert_eq!(pivots(&m)[2], 0.0, "pivot 2 must be cleared");
            assert_eq!(
                m.beta[0][2], 0.0,
                "clear_run_out must re-solve beta immediately on the non-learning row"
            );
            let pred_a = m.predict(&[0.4, 0.87], 0.0).pred[0];
            let pred_b = m.predict(&[0.4, 100.87], 0.0).pred[0];
            assert_eq!(pred_a.to_bits(), pred_b.to_bits());
            return;
        }
    }
    panic!("pivot 2 never approached f64::MIN_POSITIVE");
}

/// The column's size is read at its own unit, the pivot decayed as the row
/// finds it: a feature `2^-60` beside one of 1 is under the trace's cut on
/// every row, so the exact test decides each, and it is as excited as in any
/// other unit. A power of two moves no bit.
#[test]
fn a_feature_far_under_the_others_keeps_its_pivot() {
    let unit = 0.5f64.powi(60);
    let (mut plain, mut tiny) = (model(2, 50.0), model(2, 50.0));
    let reads = || ROUNDING_READS.with(std::cell::Cell::get);
    let before = reads();
    for (i, (x, y, d, w)) in rows(2, 80, 23).iter().enumerate() {
        let a = plain.step(x, &[Some(*y)], *d, *w);
        let b = tiny.step(&[x[0], x[1] * unit], &[Some(*y)], *d, *w);
        assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "row {i}");
    }
    assert!(reads() - before >= 70, "the exact test decides the rows");
    assert!(pivots(&plain)[2] > 1.0);
    assert_eq!(pivots(&tiny)[2], pivots(&plain)[2] * unit);
}
