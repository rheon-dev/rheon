//! Every solve path against its own normal equations, solved by faer's LU on
//! moments formed here from the rows: centred and through the origin, raw and
//! standardized, on the sum scale under `ridge_scale`, with linear
//! constraints by their Lagrange system, over targets, ridges and feature
//! sets.

use super::sweep_af_support_tests::*;
use super::*;
use crate::{LinearConstraints, oracle};

#[derive(Clone, Copy, Debug)]
struct Path {
    intercept: bool,
    standardize: bool,
    ridge_scale: bool,
    constrained: bool,
    /// Column 3 holds one value on every row.
    constant: bool,
    /// Both targets on every row, so one system serves both.
    shared: bool,
}

/// Target `t`'s coefficients, `[intercept, slopes]` or the slopes alone, over
/// its own rows: the penalized normal equations of `path`, the columns of
/// `set` only.
fn normal_fit(data: &[Row], t: usize, set: &[usize], ridge: f64, path: Path) -> Vec<f64> {
    let rows: Vec<&Row> = data.iter().filter(|r| r.y[t].is_some()).collect();
    let k = data[0].x.len();
    let total: f64 = rows.iter().map(|r| r.w).sum();
    let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| r.w * f(r)).sum::<f64>() / total;
    let y = |r: &Row| r.y[t].unwrap();
    let centred = path.intercept && !path.ridge_scale;
    let my = mean(&y);
    let mx: Vec<f64> = (0..k).map(|i| mean(&|r| r.x[i])).collect();
    // The columns of the system: the intercept's where it is penalized with
    // the rest, then the set's.
    let mut cols: Vec<Option<usize>> = set.iter().map(|&i| Some(i)).collect();
    if path.ridge_scale && path.intercept {
        cols.insert(0, None);
    }
    let at =
        |r: &Row, c: Option<usize>| c.map_or(1.0, |i| r.x[i] - if centred { mx[i] } else { 0.0 });
    let gram = |a, b| mean(&|r| at(r, a) * at(r, b));
    let cross = |a| mean(&|r| at(r, a) * (y(r) - if centred { my } else { 0.0 }));
    let scale: Vec<f64> = cols
        .iter()
        .map(|&c| {
            if path.standardize {
                gram(c, c).sqrt()
            } else {
                1.0
            }
        })
        .collect();
    let keep: Vec<usize> = (0..cols.len()).filter(|&i| scale[i] > 1e-6).collect();
    let q = if path.constrained { 2 } else { 0 };
    let (r_mat, rhs) = constraints(k);
    let n = keep.len() + q;
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    // The sum scale's penalty is `ridge` rows of the target's mean weight.
    let (unit, pen) = if path.ridge_scale {
        (total, ridge * total / rows.len() as f64)
    } else {
        (1.0, ridge)
    };
    for (i, &ci) in keep.iter().enumerate() {
        for (j, &cj) in keep.iter().enumerate() {
            a[i * n + j] = unit * gram(cols[ci], cols[cj]) / (scale[ci] * scale[cj]);
        }
        a[i * n + i] += pen;
        b[i] = unit * cross(cols[ci]) / scale[ci];
        for row in 0..q {
            let v = cols[ci].map_or(0.0, |z| r_mat[row][z]) / scale[ci];
            a[(keep.len() + row) * n + i] = v;
            a[i * n + keep.len() + row] = v;
        }
    }
    for row in 0..q {
        b[keep.len() + row] = rhs[row];
    }
    let sol = oracle::solve(&a, &b);
    let mut out = vec![0.0; k + usize::from(path.intercept)];
    let off = usize::from(path.intercept);
    for (i, &ci) in keep.iter().enumerate() {
        out[cols[ci].map_or(0, |z| z + off)] = sol[i] / scale[ci];
    }
    if centred {
        out[0] = my - set.iter().map(|&z| mx[z] * out[z + 1]).sum::<f64>();
    }
    out
}

/// The slopes sum to 1 and the first two are equal.
fn constraints(k: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut equal = vec![0.0; k];
    equal[0] = 1.0;
    equal[1] = -1.0;
    (vec![vec![1.0; k], equal], vec![1.0, 0.0])
}

fn data_of(path: Path) -> Vec<Row> {
    let mut data = rows(60, 4, 2, 21);
    for r in &mut data {
        // Columns of unlike scales, so a standardized fit is not a raw one.
        r.x[1] *= 5.0;
        r.x[2] *= 0.2;
        if path.constant {
            r.x[3] = 0.75;
        }
        if path.shared {
            r.y[1] = r.y[1].or(Some(r.x[0] - 0.5));
            r.y[0] = r.y[0].or(Some(r.x[2]));
        }
    }
    data
}

fn check(path: Path) {
    let mut c = cfg(4, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    c.fit_intercept = path.intercept;
    c.standardize = path.standardize;
    c.ridge_scale = path.ridge_scale;
    // The sum scale takes one ridge and one set; so do constraints a set.
    let ridges = if path.ridge_scale {
        vec![0.7]
    } else {
        vec![0.05, 0.7]
    };
    c.ridge.clone_from(&ridges);
    let one_set = path.constrained || path.ridge_scale;
    let sets = if one_set {
        vec![vec![0, 1, 2, 3]]
    } else {
        vec![vec![0, 1, 2, 3], vec![0, 2, 3]]
    };
    if !one_set {
        c.feature_sets = vec![("a".into(), sets[0].clone()), ("b".into(), sets[1].clone())];
    }
    if path.constrained {
        let (matrix, rhs) = constraints(4);
        c.constraints = Some(LinearConstraints { matrix, rhs });
    }
    let data = data_of(path);
    let mut m = EwRidge::new(c).unwrap();
    feed(&mut m, &data);
    let got = m.coefficients().unwrap();
    let off = usize::from(path.intercept);
    for t in 0..2 {
        for (ri, &ridge) in ridges.iter().enumerate() {
            for (si, set) in sets.iter().enumerate() {
                // Sets outermost, ridges within.
                let slot = (t * sets.len() + si) * ridges.len() + ri;
                let want = normal_fit(&data, t, set, ridge, path);
                let cols = (0..off).chain(set.iter().map(|&z| z + off));
                for at in cols {
                    assert_close(
                        got[slot][at],
                        want[at],
                        1e-8,
                        &format!("{path:?} target {t} ridge {ri} set {si} col {at}"),
                    );
                }
            }
        }
    }
}

#[test]
fn every_solve_path_solves_its_normal_equations() {
    for intercept in [true, false] {
        for standardize in [false, true] {
            for ridge_scale in [false, true] {
                for constrained in [false, true] {
                    for constant in [false, true] {
                        // The sum scale takes no standardizing.
                        if ridge_scale && standardize {
                            continue;
                        }
                        for shared in [false, true] {
                            check(Path {
                                intercept,
                                standardize,
                                ridge_scale,
                                constrained,
                                constant,
                                shared,
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Constraints a fit cannot meet are a failure for each solve that tries:
/// a row on the column the standardizer dropped, or on every column where it
/// dropped them all, and a row too small to project on in a raw system.
#[test]
fn a_constraint_no_fit_can_meet_is_counted_as_a_failure() {
    for (intercept, standardize, weight, live) in [
        (true, true, 1.0, true),
        (false, true, 1.0, true),
        (true, true, 1.0, false),
        (false, true, 1.0, false),
        (false, false, 1e-200, true),
    ] {
        let mut c = cfg(3, 2);
        c.fit_intercept = intercept;
        c.standardize = standardize;
        if weight < 1.0 {
            // `R A⁻¹ Rᵀ` underflows to 0.
            c.ridge = vec![1e300];
        }
        c.decay = Decay::Halflife(f64::INFINITY);
        c.constraints = Some(LinearConstraints {
            matrix: vec![vec![0.0, 0.0, weight]],
            rhs: vec![weight],
        });
        let mut data = rows(12, 3, 2, 22);
        for r in &mut data {
            r.x[2] = 0.0;
            if !live {
                r.x[0] = 0.0;
                r.x[1] = 0.0;
            }
        }
        let mut m = EwRidge::new(c).unwrap();
        let mut last = 0;
        for (i, r) in data.iter().enumerate() {
            let y = [Some(r.w), Some(2.0 * r.w)];
            m.step(&r.x, &y, f64::from(u8::from(i > 0)), 1.0);
            if i >= 6 {
                assert!(
                    m.solve_failures > last,
                    "{intercept} {standardize} {live} row {i}: {}",
                    m.solve_failures
                );
            }
            last = m.solve_failures;
        }
    }
}

/// A centred solve sizes its coefficient list to its own columns and
/// targets, whatever list the thread's last solve left.
#[test]
fn a_solve_sizes_its_own_coefficient_list() {
    let data = data_of(Path {
        intercept: true,
        standardize: false,
        ridge_scale: false,
        constrained: false,
        constant: false,
        shared: true,
    });
    let mut c = cfg(4, 2);
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut want = EwRidge::new(c.clone()).unwrap();
    feed(&mut want, &data);
    let mut m = EwRidge::new(c).unwrap();
    for (i, r) in data.iter().enumerate() {
        let mut bufs = SOLVE_BUFS.take().unwrap_or_default();
        // Five columns and two targets take ten entries; leave seven.
        bufs.parts.out = vec![9.0; 7];
        SOLVE_BUFS.set(Some(bufs));
        m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), r.w);
    }
    assert_eq!(m.coefficients(), want.coefficients());
}

/// `ridge_relative` penalizes each column by `ridge` times its own variance:
/// the standardized fit, whether the spec standardizes or not, with a column
/// of no variance left out, over feature sets and targets sharing a system.
#[test]
fn a_relative_ridge_is_the_standardized_fit() {
    for constant in [false, true] {
        for intercept in [true, false] {
            for (sets, ridge) in [(false, 0.05), (false, 0.7), (true, 0.7)] {
                let path = Path {
                    intercept,
                    standardize: true,
                    ridge_scale: false,
                    constrained: false,
                    constant,
                    shared: true,
                };
                let data = data_of(path);
                let mut c = cfg(4, 2);
                c.decay = Decay::Halflife(f64::INFINITY);
                c.fit_intercept = intercept;
                c.ridge = vec![ridge];
                let columns = [vec![0, 1, 2, 3], vec![0, 2, 3]];
                if sets {
                    c.feature_sets = vec![
                        ("a".into(), columns[0].clone()),
                        ("b".into(), columns[1].clone()),
                    ];
                }
                let n_sets = if sets { 2 } else { 1 };
                let mut m = EwRidge::new(c).unwrap();
                m.set_ridge_relative(true).unwrap();
                feed(&mut m, &data);
                let got = m.coefficients().unwrap();
                let off = usize::from(intercept);
                for t in 0..2 {
                    for si in 0..n_sets {
                        let want = normal_fit(&data, t, &columns[si], ridge, path);
                        for at in (0..off).chain(columns[si].iter().map(|&z| z + off)) {
                            let what = format!(
                                "constant {constant} intercept {intercept} target {t} \
                                 set {si} ridge {ridge} col {at}"
                            );
                            assert_close(got[t * n_sets + si][at], want[at], 1e-8, &what);
                        }
                    }
                }
            }
        }
    }
}

/// The relative ridge's own path is taken by a relative ridge alone, not by
/// a plain or a standardized one.
#[test]
fn only_an_unstandardized_relative_ridge_takes_its_own_path() {
    for (standardize, relative) in [(false, true), (true, false), (false, false)] {
        let mut c = cfg(3, 1);
        c.standardize = standardize;
        let mut m = EwRidge::new(c).unwrap();
        m.set_ridge_relative(relative).unwrap();
        RELATIVE_SOLVES.set(0);
        feed(&mut m, &rows(10, 3, 1, 23));
        assert_eq!(RELATIVE_SOLVES.get() > 0, relative, "{standardize}");
    }
}
