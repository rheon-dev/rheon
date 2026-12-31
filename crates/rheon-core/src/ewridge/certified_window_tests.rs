//! What a window's sums were subtracted from, as `judge_raised` reads it into
//! the rounding bound a verdict turns on (`certified`'s module docs): each
//! term against the rows themselves, on both sides of the line it draws.

use super::certified::{Certificate, Held, LAST_JUDGED, StepAt};
use super::certified_tests::near;
use super::judged_ladder_tests::{Rows, cfg, fed};
use super::sweep_af_support_tests::{assert_close, lcg};
use super::*;
use crate::oracle;

/// One column over some rows: its mean, and its square about 0 or about that
/// mean, both a row.
struct Column {
    mean: f64,
    square: f64,
}

fn column(rows: &[Vec<f64>], j: usize, centred: bool) -> Column {
    let n = rows.len() as f64;
    let mean = oracle::sum(rows.iter().map(|r| r[j])) / n;
    let about = if centred { mean } else { 0.0 };
    let square = oracle::dot(rows.iter().map(|r| (r[j] - about, r[j] - about))) / n;
    Column { mean, square }
}

/// A window of `held` rows on three features, in each form of the solve that
/// takes one: with an intercept or through the origin, standardized or not,
/// and in the mean form or, beside a parent's prior, in the sums. The prior is
/// of 0 and too weak to be seen in either.
fn windows(held: f64) -> Vec<(String, EwRidge)> {
    let mut out = Vec::new();
    for bits in 0..8 {
        let [intercept, standardize, prior] = [1, 2, 4].map(|b| bits & b > 0);
        let mut c = cfg(3);
        c.window = Some(held);
        (c.fit_intercept, c.standardize) = (intercept, standardize);
        c.prior_weight = prior.then_some(1e-30);
        let k = c.k_total();
        let mut m = EwRidge::new(c).unwrap();
        if prior {
            m.set_dynamic_prior_flat(Some(&vec![0.0; k]));
        }
        let what = format!("intercept {intercept} standardized {standardize} prior {prior}");
        out.push((what, m));
    }
    out
}

/// Whether `m`, a model of one target, withholds a solve whose refinement step
/// is `step`, read as its last solve is. The step's rise is past any standard
/// error, so that only the rounding of the sums can serve it.
fn withheld(m: &EwRidge, step: Vec<StepAt>) -> bool {
    let mut view = RidgeView::default();
    assert!(m.view_into(&mut view), "nothing has left the window");
    let (cov, cross) = (&view.acc.grams[0], &view.acc.cross);
    let (mut zidx, mut r) = (Vec::new(), vec![Vec::new()]);
    m.combo_z_indices_into(0, &mut zidx);
    cross.raw_into(0, &mut r[0]);
    let (mut parts, mut work) = (Parts::default(), FactorWork::default());
    let centred = m.cfg.fit_intercept;
    let solved = match m.dynamic_prior.as_deref() {
        Some(priors) => m.solve_with_prior(
            cov,
            cross,
            &[0],
            view.acc.wj[0],
            true,
            1.0,
            &r,
            &priors.0,
            &mut 0,
            &mut work,
            &mut parts,
            &zidx,
            0.0,
            centred,
        ),
        None => m.solve_standard_combo(
            cov,
            cross,
            &[0],
            &r,
            &zidx,
            0.0,
            centred,
            false,
            m.keep_factor,
            &mut 0,
            &mut work,
            &mut parts,
        ),
    };
    let solved = solved.expect("a system that factorizes");
    parts.raised.certificates = vec![Certificate {
        rise: 1e30,
        explained: 0.0,
        step,
    }];
    let held = Held {
        cov,
        cross,
        tm: view.acc.tm.as_ref(),
        wj: &view.acc.wj,
    };
    let any = m.judge_raised(&solved, &[0], &zidx, held, &mut parts);
    assert_eq!(parts.withheld, [any]);
    any
}

/// The bound worked out from the rows, in every form of the solve: 240 of
/// them, of which the window holds the last 40. In the units of the system,
/// whose sums are the window's mean form, or `S = 40` times it beside a
/// parent's prior, and whose column `i` is divided by its spread `s_i` where
/// it is standardized, the sums the window's were taken from bring column `i`
///
/// ```text
/// scale_i = sqrt(S g C_ii) / s_i     mean_i = sqrt(S g) |m_i| / s_i
/// moved_i = sqrt(S g) |m_Ri - m_i| / s_i     g = 240 / 40
/// ```
///
/// `C` and `m` over every row and `m_R` over the window's, and the target the
/// same with no divisor. With `u_n = sqrt(2n + 5) u` and `|x_j|` the step's
/// coefficients, equation `i`'s rounding in its own scale `d_i` is
///
/// ```text
/// [u_240 scale_i (scale_y + Σ scale_j |x_j|)
///  + u_40 (moved_i (mean_y + Σ mean_j |x_j|) + mean_i (moved_y + Σ moved_j |x_j|))] / d_i
/// ```
///
/// and a step that leaves a millionth more than the largest is a loss, one
/// that leaves a millionth less is not.
#[test]
fn a_windows_bound_is_the_rounding_of_what_it_was_taken_from() {
    let mut s = 3;
    let data: Rows = (0..240)
        .map(|i| {
            let [a, b, c, e] = std::array::from_fn(|_| lcg(&mut s));
            // The level of one column and of the target move as the window
            // begins.
            let up = if i < 200 { 0.0 } else { 1.0 };
            let x = vec![8.0 * a + 3.0 + 5.0 * up, 0.05 * b - 0.2, 40.0 + 2.0 * c];
            (x, 2.0 + a - 0.5 * b + 0.3 * e + up)
        })
        .collect();
    for (form, mut m) in windows(40.0) {
        fed(&mut m, &data);
        for keep in [true, false] {
            let what = format!("{form} keep {keep}");
            m.set_keep_factor(keep);
            let (centred, standardize) = (m.cfg.fit_intercept, m.cfg.standardize);
            // The features, and the target last.
            let k = 3;
            let table: Vec<Vec<f64>> = data
                .iter()
                .map(|(x, y)| x.iter().copied().chain([*y]).collect())
                .collect();
            let read = |rows: &[Vec<f64>]| -> Vec<Column> {
                (0..=k).map(|j| column(rows, j, centred)).collect()
            };
            let (all, own) = (read(&table), read(&table[200..]));
            let unit = if m.cfg.prior_weight.is_some() {
                40.0
            } else {
                1.0
            };
            let by = (unit * 240.0 / 40.0f64).sqrt();
            let spread = |j: usize| {
                if standardize && j < k {
                    own[j].square.sqrt()
                } else {
                    1.0
                }
            };
            let scale = |j: usize| by * all[j].square.sqrt() / spread(j);
            let mean = |j: usize| by * all[j].mean.abs() / spread(j);
            let moved = |j: usize| by * (own[j].mean - all[j].mean).abs() / spread(j);
            // The root of the system's diagonal, and coefficients under which
            // every column brings a part.
            let root = |j: usize| (unit * own[j].square).sqrt() / spread(j);
            let next = |j: usize| (1.0 + j as f64) / root(j);
            let total =
                |of: &dyn Fn(usize) -> f64| of(k) + (0..k).map(|j| of(j) * next(j)).sum::<f64>();
            let u = |n: f64| (2.0 * n + 5.0).sqrt() * 2f64.powi(-53);
            let bound = (0..k)
                .map(|i| {
                    let sums = u(240.0) * scale(i) * total(&scale);
                    let levels = moved(i) * total(&mean) + mean(i) * total(&moved);
                    (sums + u(40.0) * levels) / root(i)
                })
                .fold(0.0, f64::max);
            // It is what the window's own sums hold that is under it.
            assert!(bound > 2.0 * u(40.0) * total(&root), "{what}");

            for at in 0..k {
                for (times, want) in [(1.0 + 1e-6, true), (1.0 - 1e-6, false)] {
                    let step = |j: usize| StepAt {
                        left: if j == at {
                            times * bound * root(j)
                        } else {
                            0.0
                        },
                        next: next(j),
                        scale: root(j),
                    };
                    let got = withheld(&m, (0..k).map(step).collect());
                    assert_eq!(got, want, "{what}: {times} of the bound on column {at}");
                }
            }
            let (square, size, unknowns) = LAST_JUDGED.get();
            assert_close(square / (unit * own[k].square), 1.0, 1e-12, &what);
            let p = if centred { k + 1 } else { k };
            assert_eq!((size, unknowns), (40.0, p as f64), "{what}");
        }
    }
}

/// A power of two on any column or on the target moves no row's verdict under
/// a window either, in any form of the solve: the bound its sums' history sets
/// is in the units of the system it is compared in.
#[test]
fn a_windows_verdict_has_no_units() {
    let data = near(330, 1e-7, 0.05, 0.3, 6);
    let verdicts = |form: usize, x: [f64; 3], y: f64| -> (String, Vec<bool>) {
        let (what, mut m) = windows(100.0).swap_remove(form);
        let ill = data.iter().enumerate().map(|(i, (r, t))| {
            let r: Vec<f64> = r.iter().zip(&x).map(|(v, s)| v * s).collect();
            m.step(&r, &[Some(t * y)], f64::from(u8::from(i > 0)), 1.0);
            m.ill_conditioned()
        });
        (what, ill.collect())
    };
    for form in 0..8 {
        let (what, plain) = verdicts(form, [1.0; 3], 1.0);
        let lost = plain[100..].iter().filter(|w| **w).count();
        assert!(lost > 20 && lost < 210, "{what}: {lost} of 230 withheld");
        for (x, y) in [
            ([2f64.powi(20), 1.0, 2f64.powi(20)], 1.0),
            ([1.0, 1.0, 2f64.powi(-20)], 1.0),
            ([2f64.powi(-20), 2f64.powi(12), 1.0], 2f64.powi(9)),
        ] {
            assert!(verdicts(form, x, y).1 == plain, "{what} {x:?} {y}");
        }
    }
}

/// A parent's prior too weak to be seen multiplies the system by the weight in
/// the window and changes nothing else, so it changes no verdict: with a target
/// whose part along the pair is near what the sums resolve, so that the bound
/// of the sums they were taken from decides, the same rows are withheld and
/// the same served. The window holds 64 rows, a power of two, and a row or two
/// at an edge falls the other way as the prior's solve rounds in its own order.
#[test]
fn a_weak_prior_moves_no_windows_verdict() {
    for load in [3e-7, 6e-7] {
        let data = near(700, 6e-8, load, 0.0, 6);
        let verdicts = |form: usize| -> (String, Vec<bool>) {
            let (what, mut m) = windows(64.0).swap_remove(form);
            let ill = data.iter().enumerate().map(|(i, (x, y))| {
                m.step(x, &[Some(*y)], f64::from(u8::from(i > 0)), 1.0);
                m.ill_conditioned()
            });
            (what, ill.collect::<Vec<_>>().split_off(64))
        };
        for form in 0..4 {
            let (what, plain) = verdicts(form);
            let (_, pooled) = verdicts(form + 4);
            let lost = plain.iter().filter(|w| **w).count();
            assert!(lost > 30 && lost < 200, "{what} {load:e}: {lost} withheld");
            let differ = plain.iter().zip(&pooled).filter(|(a, b)| a != b).count();
            assert!(differ < 10, "{what} {load:e}: {differ} of {lost} differ");
        }
    }
}
