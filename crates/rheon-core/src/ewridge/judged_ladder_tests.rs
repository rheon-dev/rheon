//! A system the condition test refuses as given is solved from the first
//! rung whose raised system it passes ([`FactorWork::factor_judged`]). A
//! design with an exact dependence between columns is singular up to the
//! rounding of its sums, so a processor's last bits decide whether it
//! factorizes; the outcome must not follow them. Each test here asserts on
//! what is served, against least squares by the pseudo-inverse of the
//! correlation matrix (faer's eigensolver) or an LU (`oracle`), neither of
//! which shares arithmetic with the model's Cholesky.

use super::sweep_af_support_tests::{assert_close, lcg};
use super::*;
use crate::solve::{FactorWork, Judged, RAISE};
use crate::{CoefVariance, LinearConstraints, OnlineModel, oracle};

/// A fit with no penalty and no decay that solves every row.
pub(super) fn cfg(k: usize) -> EwRidgeCfg {
    let mut c = super::sweep_af_support_tests::cfg(k, 1);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.ridge = vec![0.0];
    c.max_rows_between_solves = 1;
    c
}

pub(super) type Rows = Vec<(Vec<f64>, f64)>;

/// `n` rows of independent columns, `make` turning the draws into a row.
pub(super) fn rows(n: usize, draws: usize, seed: u64, make: impl Fn(&[f64]) -> Vec<f64>) -> Rows {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let d: Vec<f64> = (0..draws).map(|_| lcg(&mut s)).collect();
            let y = 0.7
                + d.iter()
                    .enumerate()
                    .map(|(i, v)| v * (1.0 - 0.4 * i as f64 / draws as f64))
                    .sum::<f64>()
                + 0.3 * lcg(&mut s);
            (make(&d), y)
        })
        .collect()
}

/// `model` after the rows, and the failures its last solve counted.
pub(super) fn fed(model: &mut EwRidge, rows: &Rows) -> u64 {
    let mut added = 0;
    for (i, (x, y)) in rows.iter().enumerate() {
        let before = model.solve_failures;
        model.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
        added = model.solve_failures - before;
    }
    added
}

pub(super) fn fit(c: EwRidgeCfg, rows: &Rows) -> (EwRidge, u64) {
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    let added = fed(&mut m, rows);
    (m, added)
}

/// The least-squares coefficients of the least norm in units of each
/// column's spread (its root mean square, through the origin), the
/// intercept first: the pseudo-inverse of the columns' correlations, their
/// eigenvalues under `1e-9` taken as 0.
pub(super) fn least_norm(rows: &Rows, intercept: bool) -> Vec<f64> {
    let (n, k) = (rows.len() as f64, rows[0].0.len());
    let mean = |of: &dyn Fn(usize) -> f64| {
        if intercept {
            oracle::sum((0..rows.len()).map(of)) / n
        } else {
            0.0
        }
    };
    let mx: Vec<f64> = (0..k).map(|j| mean(&|i| rows[i].0[j])).collect();
    let my = mean(&|i| rows[i].1);
    let col = |j: usize| rows.iter().map(move |r| r.0[j]);
    let sd: Vec<f64> = (0..k)
        .map(|j| (oracle::dot(col(j).map(|v| (v - mx[j], v - mx[j]))) / n).sqrt())
        .collect();
    let unit = |v: f64, j: usize| {
        if sd[j] > 0.0 {
            (v - mx[j]) / sd[j]
        } else {
            0.0
        }
    };
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for i in 0..k {
        b[i] = oracle::dot(rows.iter().map(|r| (unit(r.0[i], i), r.1 - my))) / n;
        for j in 0..k {
            a[i * k + j] = oracle::dot(rows.iter().map(|r| (unit(r.0[i], i), unit(r.0[j], j)))) / n;
        }
    }
    let (values, vectors) = oracle::sym_eigen(&a);
    let mut beta = vec![0.0; k + 1];
    for (l, v) in values.iter().zip(&vectors) {
        if *l > 1e-9 {
            let c = oracle::dot(v.iter().copied().zip(b.iter().copied())) / l;
            for j in 0..k {
                beta[j + 1] += c * v[j];
            }
        }
    }
    for j in 0..k {
        beta[j + 1] = if sd[j] > 0.0 {
            beta[j + 1] / sd[j]
        } else {
            0.0
        };
    }
    beta[0] = my - oracle::dot(mx.iter().copied().zip(beta[1..].iter().copied()));
    beta
}

fn at(beta: &[f64], x: &[f64]) -> f64 {
    beta[0] + oracle::dot(x.iter().copied().zip(beta[1..].iter().copied()))
}

/// The most `m`'s prediction leaves `least_norm`'s on the rows it has seen.
pub(super) fn furthest(m: &EwRidge, rows: &Rows) -> f64 {
    let want = least_norm(rows, m.cfg.fit_intercept);
    rows.iter()
        .map(|(x, _)| (m.predict(x, 0.0).pred[0] - at(&want, x)).abs())
        .fold(0.0, f64::max)
}

pub(super) fn judge(a: &[f64], k: usize) -> Judged {
    FactorWork::default().factor_judged(a, k, None, &mut Vec::new())
}

/// A symmetric matrix of unit diagonal that is well inside the limit.
fn healthy(k: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        a[i * k + i] = 1.0;
        for j in 0..i {
            a[i * k + j] = 0.5 * lcg(&mut s) / k as f64;
            a[j * k + i] = a[i * k + j];
        }
    }
    a
}

/// A system inside the limit is solved as given, to the bit: nothing raised,
/// nothing refused, and the factor and the solution the ladder's own.
#[test]
fn a_system_inside_the_limit_is_solved_as_given() {
    for k in 1..=40 {
        let a = healthy(k, 5 + k as u64);
        let b: Vec<f64> = (0..k).map(|i| 1.0 - i as f64 / 7.0).collect();
        let judged = judge(&a, k);
        assert_eq!((judged.raise, judged.refused), (0.0, 0), "order {k}");
        assert!(judged.factorized, "order {k}");
        let got = judged.factor.expect("solved");
        let want = FactorWork::default().factor(&a, k).expect("definite");
        assert_eq!((want.attempts(), got.attempts()), (0, 0), "order {k}");
        let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(got.lower_columns()),
            bits(want.lower_columns()),
            "order {k}"
        );
        assert_eq!(bits(got.solve(&b, k, 1)), bits(want.solve(&b, k, 1)));
    }
}

/// Equal columns: the Gram is one number throughout, singular exactly, and
/// the rounding of its root decides whether it factorizes. Among the first
/// 200 counts of rows some do and some do not, on any processor; each
/// reaches the same rung, and the solution shares the one direction evenly.
#[test]
fn a_singular_system_is_solved_alike_whether_or_not_it_factorizes() {
    for k in [2, 3] {
        let (mut stood, mut fell) = (0, 0);
        for n in 1..=200 {
            let a = vec![f64::from(n); k * k];
            let given = FactorWork::default().factor_as_given(&a, k);
            if let Some(f) = &given {
                assert!(f.carries_no_digit(&a), "{k} columns, {n} rows");
                stood += 1;
            } else {
                fell += 1;
            }
            let judged = judge(&a, k);
            assert_eq!((judged.raise, judged.refused), (RAISE[0], 1), "{k} {n}");
            let sol = judged.factor.unwrap().solve(&vec![f64::from(n); k], k, 1);
            // The prediction `sum(sol)` is 1; the split is known only to the
            // rounding over the rung, about 1e-4.
            assert_close(sol.iter().sum(), 1.0, 1e-9, &format!("{k} {n} sum"));
            for s in sol {
                assert_close(s, 1.0 / k as f64, 1e-3, &format!("{k} {n} share"));
            }
        }
        assert!(fell > 0, "{k} columns: every count factorized");
        assert!(k == 2 || stood > 0, "{k} columns: no count factorized");
    }
}

/// The model's own solve of equal columns, at counts of rows that fall on
/// either side of the factorization: served on every row, each column's
/// support its share of the one direction, and one degree of freedom.
#[test]
fn equal_columns_are_served_at_every_count_of_rows() {
    for k in [2, 3] {
        let mut c = cfg(k);
        c.fit_intercept = false;
        let mut m = EwRidge::new(c).unwrap();
        m.set_keep_factor(true);
        for i in 0..60 {
            m.step(&vec![1.0; k], &[Some(0.5 + f64::from(i % 2))], 1.0, 1.0);
            // A fit with fewer rows than unknowns has a gate of its own.
            if i < 3 {
                continue;
            }
            assert!(!m.ill_conditioned(), "{k} columns, row {i}");
            assert_close(m.ready.edf_at(0), 1.0, 1e-3, &format!("{k} row {i} edf"));
            for &s in &m.support_coef().unwrap()[0] {
                assert_close(s, 1.0 / k as f64, 1e-3, &format!("{k} row {i} support"));
            }
        }
    }
}

/// One column of `k` that is another's negative. The first rung's system has
/// a smallest eigenvalue of about its own size, which the condition test
/// passes for few columns and refuses for many, its limit falling as `k²`:
/// both sides are met, and both serve least squares' predictions. (Of two
/// columns equal in sign too, the test's estimate, which starts from equal
/// weights on every column, sees the dependence `2 / k` as large.)
#[test]
fn a_wide_dependent_design_is_solved_from_the_next_rung() {
    let mut met = [false; 2];
    for k in [8, 16, 24, 32, 40, 48] {
        let data = rows(5 * k, k - 1, 40 + k as u64, |d| {
            let mut x = d.to_vec();
            x.push(-d[0]);
            x
        });
        let mut c = cfg(k);
        c.solve_every = 1e9;
        c.max_rows_between_solves = u32::MAX;
        let (mut m, _) = fit(c, &data);
        let before = m.solve_failures;
        m.solve();
        let refused = m.solve_failures - before;
        assert!(refused == 1 || refused == 2, "{k} columns: {refused}");
        met[refused as usize - 1] = true;
        assert!(!m.ill_conditioned(), "{k} columns");
        let off = furthest(&m, &data);
        assert!(off < 1e-8, "{k} columns, {refused} refused: {off:e}");
    }
    assert_eq!(met, [true; 2], "one side of the first rung was not met");
}

/// Gram `g` of an intercept model with its centred moments replaced by a
/// system no rung solves ([`past_every_rung`] on the first two features,
/// the rest independent), through the form it is saved in: no sums of rows
/// reach one.
pub(super) fn leave_no_rung(m: &mut EwRidge, g: usize) {
    let k = m.cfg.n_features + 1;
    let p = past_every_rung();
    let mut c = vec![0.0; k * k];
    for i in 1..k {
        c[i * k + i] = 1.0;
    }
    c[k + 2] = p[1];
    c[2 * k + 1] = p[2];
    let cov = &mut m.acc.grams.grams[g];
    let mut v = serde_json::to_value(&*cov).unwrap();
    assert_eq!(v["c"].as_array().unwrap().len(), c.len());
    v["c"] = serde_json::to_value(c).unwrap();
    *cov = serde_json::from_value(v).unwrap();
}

/// A pair whose cross-moment is past its variances by all but a few last
/// places of the last rung: no rung before the last factorizes, and the last
/// has a pivot at its rounding.
fn past_every_rung() -> [f64; 4] {
    let c = (1.0 + RAISE[3]) * (1.0 - 4.0 * f64::EPSILON);
    [1.0, c, c, 1.0]
}

/// Where no rung is solved the count is every system tried. With some
/// system past the limit the fit is withheld and says so; with none that
/// factorized, as a NaN leaves it, the fit before stands.
#[test]
fn with_no_rung_the_fit_is_withheld_or_the_one_before_stands() {
    let judged = judge(&past_every_rung(), 2);
    assert!(judged.factor.is_none() && judged.factorized);
    assert_eq!(judged.refused, 5);
    let judged = judge(&[1.0, f64::NAN, f64::NAN, 1.0], 2);
    assert!(judged.factor.is_none() && !judged.factorized);
    assert_eq!(judged.refused, 5);

    let data = rows(20, 2, 11, <[f64]>::to_vec);
    let (healthy, added) = fit(cfg(2), &data);
    assert_eq!(added, 0);
    let kept = healthy.coefficients().unwrap().to_vec();

    let mut m = healthy.clone();
    let g = m.acc.grams.of[0];
    leave_no_rung(&mut m, g);
    let before = m.solve_failures;
    m.solve();
    assert_eq!(m.solve_failures - before, 5);
    assert!(m.ill_conditioned());
    assert!(m.coefficients().unwrap()[0].iter().all(|v| v.is_nan()));
    // And it loads withheld, though its factor is built again.
    let state: State =
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&m.state()).unwrap()).unwrap();
    assert!(EwRidge::restore(&state).unwrap().ill_conditioned());

    let mut m = healthy;
    m.acc.grams.grams[g].update(&[f64::NAN; 3], 1.0, 1.0);
    let before = m.solve_failures;
    m.solve();
    assert_eq!(m.solve_failures - before, 5);
    assert!(!m.ill_conditioned());
    assert_eq!(m.coefficients().unwrap(), &kept[..]);
}

/// A duplicated pair beside a column of another unit: each column is raised
/// by a share of its own moment, so the unit changes nothing. Raised by one
/// amount, the small column was fitted as a constant. (A feature past
/// `1e100` is taken as missing.)
#[test]
fn a_dependence_is_solved_in_each_columns_own_unit() {
    for (pair, lone) in [
        (1.0, 1e-7),
        (1.0, 1e7),
        (1e-150, 1.0),
        (1e90, 1.0),
        (1e-150, 1e90),
    ] {
        for (intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)]
        {
            let what = format!("{pair:e} {lone:e} {intercept} {standardize}");
            let data = rows(120, 2, 7, |d| vec![pair * d[0], lone * d[1], pair * d[0]]);
            let mut c = cfg(3);
            c.fit_intercept = intercept;
            c.standardize = standardize;
            let (m, added) = fit(c, &data);
            assert!(added > 0, "{what}: solved as given");
            let off = furthest(&m, &data);
            assert!(off < 1e-9, "{what}: {off:e}");
        }
    }
}

/// A column that never moves has a centred moment of exactly 0, raised by a
/// share of the others' mean: its coefficient is 0 and the others' are those
/// of the fit without it.
#[test]
fn a_constant_column_takes_no_coefficient_and_moves_no_other() {
    let data = rows(80, 2, 21, |d| vec![d[0], 4.0, 30.0 * d[1]]);
    let without = data
        .iter()
        .map(|(x, y)| (vec![x[0], x[2]], *y))
        .collect::<Rows>();
    let (m, added) = fit(cfg(3), &data);
    let (w, none) = fit(cfg(2), &without);
    assert_eq!((added, none), (1, 0));
    let (got, want) = (&m.coefficients().unwrap()[0], &w.coefficients().unwrap()[0]);
    assert_eq!(got[2], 0.0);
    for (g, w) in [(got[0], want[0]), (got[1], want[1]), (got[3], want[2])] {
        assert_close(g, w, 1e-11, "beside the constant column");
    }
    // A design of nothing else has no scale to take a share of.
    let flat = rows(10, 1, 3, |_| vec![4.0]);
    let (m, added) = fit(cfg(1), &flat);
    assert_eq!(added, 1);
    let mean = flat.iter().map(|r| r.1).sum::<f64>() / 10.0;
    assert_close(m.coefficients().unwrap()[0][0], mean, 1e-12, "the mean");
    assert_eq!(m.coefficients().unwrap()[0][1], 0.0);
}

/// The shares, the degrees of freedom and the variances of a raised fit are
/// those of the ridge fit it is: penalty `raise · a_ii` on column `i`. Read
/// from the system as given and an LU of it with that penalty.
#[test]
fn a_raised_fits_shares_are_its_penaltys() {
    for (intercept, standardize) in [(true, false), (true, true), (false, false), (false, true)] {
        let what = format!("{intercept} {standardize}");
        let data = rows(90, 2, 31, |d| vec![d[0], 20.0 * d[1], 3.0 * d[0]]);
        let mut c = cfg(3);
        c.fit_intercept = intercept;
        c.standardize = standardize;
        let (m, added) = fit(c, &data);
        assert_eq!(added, 1, "{what}");
        let sys = m.ready.systems.as_slice()[0].as_ref().unwrap();
        let k = sys.z.len();
        let mut a = sys.a.to_full();
        let lam: Vec<f64> = (0..k).map(|i| RAISE[0] * a[i * k + i]).collect();
        for (i, l) in lam.iter().enumerate() {
            a[i * k + i] += l;
        }
        // Singular to 1e-12, so an inverse of it in doubles is known to
        // about `k² u / 1e-12`, 1e-3; the shares are a half of 1 or 1.
        let inv = oracle::inverse(&a);
        let off = usize::from(intercept);
        let share: Vec<f64> = (0..k).map(|i| 1.0 - lam[i] * inv[i * k + i]).collect();
        let edf = off as f64 + share.iter().sum::<f64>();
        assert_close(m.ready.edf_at(0), edf, 2e-3, &format!("{what} edf"));
        assert_close(edf, (off + 2) as f64, 2e-3, &format!("{what} rank"));
        let support = &m.support_coef().unwrap()[0];
        for i in 0..k {
            assert_close(support[off + i], share[i], 2e-3, &format!("{what} {i}"));
        }
        let Some(CoefVariance::PerNoise(v)) = m.coef_variance() else {
            panic!("{what}: no variances");
        };
        for i in 0..k {
            let want = inv[i * k + i] / (90.0 * sys.s[i] * sys.s[i]);
            let got = v[0][off + i];
            assert!((got / want - 1.0).abs() < 5e-3, "{what} {i}: {got} {want}");
        }
    }
}

/// What a kept factor is read for: the row's leverage and the coefficients'
/// variances, to the bit.
fn read(m: &EwRidge, x: &[f64]) -> Vec<u64> {
    let mut out = Vec::new();
    assert!(m.row_error_inflation_into(x, 1.0, &mut out));
    let Some(CoefVariance::PerNoise(v)) = m.coef_variance() else {
        panic!("no variances");
    };
    out.extend(v.iter().flatten());
    out.extend(m.support_coef().unwrap().iter().flatten());
    out.push(m.ready.edf_at(0));
    out.iter().map(|v| v.to_bits()).collect()
}

/// A saved model holds its system as given and builds the factor again at
/// the load, by the same rule, so it reads what the saved one read: at a
/// raised solve of a live Gram, whose condition test may be settled by its
/// ridge alone, of a window's, whose may not, and of one the ridge settled.
#[test]
fn a_loaded_raised_solve_reads_what_the_saved_one_did() {
    let twice = |d: &[f64]| vec![d[0], 5.0 * d[1], d[0]];
    let plain = <[f64]>::to_vec;
    let live = cfg(3);
    let mut lost = cfg(3);
    lost.ridge = vec![1e-18];
    let mut window = cfg(3);
    window.window = Some(30.0);
    let mut raw = cfg(3);
    raw.fit_intercept = false;
    let mut settled = cfg(3);
    settled.ridge = vec![1e-6];
    for (what, c, data, raised) in [
        ("live", live, rows(70, 2, 51, twice), true),
        ("ridge lost", lost, rows(70, 2, 52, twice), true),
        ("window", window, rows(70, 2, 53, twice), true),
        ("origin", raw, rows(70, 2, 54, twice), true),
        ("settled", settled, rows(70, 3, 55, plain), false),
    ] {
        let settled = || crate::solve::condition_switches::SHORTCUTS.with(std::cell::Cell::get);
        let before = settled();
        let (mut m, added) = fit(c, &data);
        assert_eq!(added > 0, raised, "{what}");
        let by_ridge = settled() - before;
        // A ridge of any size settles the first row, whose moments are 0.
        assert_eq!(by_ridge > 1, !raised, "{what}: {by_ridge} by the ridge");
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut loaded = EwRidge::restore(&state).unwrap();
        loaded.set_keep_factor(true);
        for x in [[0.3, -1.0, 0.3], [0.3, -1.0, 0.4]] {
            assert_eq!(read(&m, &x), read(&loaded, &x), "{what} {x:?}");
        }
        assert_eq!(
            bytes,
            rmp_serde::to_vec_named(&loaded.state()).unwrap(),
            "{what}"
        );
        for (x, y) in &rows(20, 3, 56, <[f64]>::to_vec) {
            let (a, b) = (
                m.step(x, &[Some(*y)], 1.0, 1.0),
                loaded.step(x, &[Some(*y)], 1.0, 1.0),
            );
            assert_eq!(a.pred[0].to_bits(), b.pred[0].to_bits(), "{what}");
        }
    }
}

/// The last bit of any entry changes neither the rung nor, past `1e-12`, the
/// prediction on a row that obeys the dependence.
#[test]
fn a_last_place_in_the_system_changes_no_outcome() {
    let data = rows(400, 2, 61, |d| vec![d[0], 0.5 * d[1], d[0]]);
    let (m, _) = fit(cfg(3), &data);
    let a = m.ready.systems.as_slice()[0].as_ref().unwrap().a.to_full();
    let b: Vec<f64> = (0..3)
        .map(|i| {
            oracle::centred_comoment(
                &data.iter().map(|r| r.0[i]).collect::<Vec<_>>(),
                &data.iter().map(|r| r.1).collect::<Vec<_>>(),
            ) / 400.0
        })
        .collect();
    let row = [0.8, -0.4, 0.8];
    let served = |a: &[f64], b: &[f64]| {
        let judged = judge(a, 3);
        assert_eq!((judged.raise, judged.refused), (RAISE[0], 1));
        let sol = judged.factor.unwrap().solve(b, 3, 1);
        oracle::dot(sol.into_iter().zip(row))
    };
    let want = served(&a, &b);
    let mut s = 62u64;
    let mut stood = 0;
    for _ in 0..500 {
        let mut nudge = |v: f64| v * (1.0 + (lcg(&mut s) * 1.5).round() * f64::EPSILON);
        let mut a2 = a.clone();
        for i in 0..3 {
            for j in 0..=i {
                a2[i * 3 + j] = nudge(a[i * 3 + j]);
                a2[j * 3 + i] = a2[i * 3 + j];
            }
        }
        let b2: Vec<f64> = b.iter().map(|&v| nudge(v)).collect();
        stood += usize::from(FactorWork::default().factor_as_given(&a2, 3).is_some());
        assert_close(served(&a2, &b2), want, 1e-12, "nudged");
    }
    // The nudges do cross the factorization, which the rule reads nothing of.
    assert!(stood > 0 && stood < 500, "{stood} of 500 factorized");
}

/// Every form of the solve meets the dependence the same way: a window's
/// Gram and a blocked one, a sum-scaled ridge, a fit on the targets' own
/// rows; and each serves the least-squares fit of its rows.
#[test]
fn every_form_of_the_gram_serves_a_dependent_design() {
    let data = rows(96, 2, 71, |d| vec![d[0], 4.0 * d[1], 1.0 - 2.0 * d[0]]);
    let mut window = cfg(3);
    window.window = Some(40.0);
    let mut blocked = cfg(3);
    blocked.gram_block_rows = 8;
    blocked.solve_every = 4.0;
    blocked.max_rows_between_solves = 4;
    let mut summed = cfg(3);
    summed.ridge_scale = true;
    for standardize in [false, true] {
        // The window holds the last 40 rows; the blocked Gram's last solve
        // is on row 92, a multiple of its four.
        for (what, c, fed, held) in [
            ("live", cfg(3), 96, 96),
            ("window", window.clone(), 96, 40),
            ("blocked", blocked.clone(), 93, 93),
            ("sum", summed.clone(), 96, 96),
        ] {
            if standardize && c.ridge_scale {
                continue;
            }
            let c = EwRidgeCfg { standardize, ..c };
            let what = format!("{what} {standardize}");
            let mut m = EwRidge::new(c).unwrap();
            m.set_keep_factor(true);
            for (i, (x, y)) in data[..fed].iter().enumerate() {
                m.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
                assert!(!m.ill_conditioned(), "{what} row {i}");
            }
            assert!(m.solve_failures > 0, "{what}: solved as given");
            let off = furthest(&m, &data[fed - held..fed].to_vec());
            assert!(off < 1e-9, "{what}: {off:e}");
        }
    }
}

/// A dependent design under an equality is the least-squares fit that meets
/// it: the raised factor is the one the projection reads. Solved here in the
/// two columns the equality leaves free.
#[test]
fn an_equality_on_a_dependent_design_is_met_by_the_least_squares_fit() {
    // x2 = x0, and b1 = 0.25: b0 + b2 fits what the second leaves.
    let data = rows(100, 2, 81, |d| vec![d[0], d[1], d[0]]);
    for (intercept, standardize) in [(true, false), (true, true), (false, false)] {
        let what = format!("{intercept} {standardize}");
        let mut c = cfg(3);
        c.fit_intercept = intercept;
        c.standardize = standardize;
        c.constraints = Some(LinearConstraints {
            matrix: vec![vec![0.0, 1.0, 0.0]],
            rhs: vec![0.25],
        });
        let (m, added) = fit(c, &data);
        assert!(added > 0 && !m.ill_conditioned(), "{what}");
        let left = data
            .iter()
            .map(|(x, y)| (vec![x[0]], y - 0.25 * x[1]))
            .collect::<Rows>();
        let want = least_norm(&left, intercept);
        let mut got = m.coefficients().unwrap()[0].clone();
        if !intercept {
            got.insert(0, 0.0);
        }
        assert_close(got[2], 0.25, 1e-12, &format!("{what} equality"));
        assert_close(got[1] + got[3], want[1], 1e-9, &format!("{what} pair"));
        assert_close(got[0], want[0], 1e-9, &format!("{what} intercept"));
        // One direction of the pair and none of the constrained column.
        let edf = m.ready.edf_at(0) - f64::from(u8::from(intercept));
        assert_close(edf, 1.0, 1e-3, &format!("{what} edf"));
    }
}

/// Under bounds the fit is a program of its own; what the unbounded solve
/// gives it is the readiness its gates read, which a dependence used to
/// withhold on some rows.
#[test]
fn a_bounded_fit_of_a_dependent_design_is_least_squares_inside_its_bounds() {
    let data = rows(100, 2, 82, |d| vec![d[0], d[1], d[0]]);
    let mut c = cfg(3);
    c.constraint = Some(crate::Constraint {
        lo: vec![-50.0; 3],
        hi: vec![50.0; 3],
        sum: None,
    });
    let mut m = EwRidge::new(c).unwrap();
    for (i, (x, y)) in data.iter().enumerate() {
        m.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
        if i >= 4 {
            assert!(m.predict(x, 0.0).pred[0].is_finite(), "row {i}");
            assert!(!m.ill_conditioned(), "row {i}");
        }
    }
    let off = furthest(&m, &data);
    assert!(off < 1e-8, "{off:e}");
}

/// A prior too weak to be seen beside the columns' moments leaves the
/// system singular; it is raised on its own diagonal in each of the prior's
/// solves, and serves least squares.
#[test]
fn a_prior_lost_beside_a_dependence_is_raised_like_any_other() {
    let data = rows(100, 2, 83, |d| vec![d[0], 6.0 * d[1], d[0]]);
    for relative in [false, true] {
        for (intercept, standardize, sum) in [
            (true, false, false),
            (true, true, false),
            (false, false, false),
            (false, true, false),
            (true, false, true),
        ] {
            if relative && (standardize || sum) {
                continue;
            }
            for pooled in [true, false] {
                if !intercept && !pooled {
                    continue;
                }
                let what = format!("{relative} {intercept} {standardize} {sum} {pooled}");
                let mut c = cfg(3);
                c.fit_intercept = intercept;
                c.standardize = standardize;
                c.ridge_scale = sum;
                if relative {
                    c.ridge = vec![1e-200];
                }
                c.prior_weight = Some(1e-200);
                c.prior_include_intercept = pooled;
                let mut m = EwRidge::new(c).unwrap();
                m.set_ridge_relative(relative).unwrap();
                m.set_keep_factor(true);
                m.set_dynamic_prior_flat(Some(&vec![0.0; 3 + usize::from(intercept)]));
                let added = fed(&mut m, &data);
                assert!(added > 0, "{what}: solved as given");
                assert!(!m.ill_conditioned(), "{what}");
                let off = furthest(&m, &data);
                assert!(off < 1e-9, "{what}: {off:e}");
                let support = &m.support_coef().unwrap()[0];
                let off = usize::from(intercept);
                for (i, want) in [0.5, 1.0, 0.5].into_iter().enumerate() {
                    assert_close(support[off + i], want, 2e-3, &format!("{what} {i}"));
                }
            }
        }
    }
}

/// An evidence fit poses no system of its own to raise: it reads the
/// Gram's eigenvalues, and a dependence is one of them at 0.
#[test]
fn an_evidence_fit_of_a_dependent_design_is_served() {
    let data = rows(100, 2, 84, |d| vec![d[0], d[1], d[0]]);
    let mut c = cfg(3);
    c.evidence = Some(EvidenceCfg::ml2());
    let (m, _) = fit(c, &data);
    assert!(!m.ill_conditioned());
    let b = &m.coefficients().unwrap()[0];
    assert!(b.iter().all(|v| v.is_finite()), "{b:?}");
    assert_close(b[1], b[3], 1e-6, "the pair's halves");
}

/// What moves the pair apart is served once the columns resolve it: the row
/// that does is predicted from the pooled fit, and the solve after it is
/// made as given.
#[test]
fn a_pair_that_parts_is_solved_as_given_from_the_next_row() {
    let data = rows(60, 2, 91, |d| vec![d[0], d[1], d[0]]);
    let (mut m, added) = fit(cfg(3), &data);
    assert_eq!(added, 1);
    let want = least_norm(&data, true);
    let x = [0.5, 0.2, 0.9];
    // Off the dependence, where the coefficients of the least norm are what
    // is served, to the digits the null direction keeps.
    assert_close(m.predict(&x, 1.0).pred[0], at(&want, &x), 1e-2, "parted");
    let mut infl = Vec::new();
    assert!(m.row_error_inflation_into(&x, 1.0, &mut infl));
    assert!(infl[0] > 1e3, "{infl:?}");
    let before = m.solve_failures;
    m.step(&x, &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.solve_failures, before);
}
