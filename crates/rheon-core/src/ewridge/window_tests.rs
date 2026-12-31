//! A window's regression sums against their definition over its rows.

use super::sweep_af_support_tests::cfg;
use super::*;
use crate::gaps::window_tests::{K, T, stream};
use crate::{OnlineModel, oracle};

fn model(gaps: TargetGaps, every: Option<f64>, half_life: f64) -> EwRidge {
    let mut c = cfg(K - 1, T);
    c.ridge = vec![1e-6];
    c.target_gaps = gaps;
    c.window = Some(20.0);
    c.window_every = every;
    c.decay = Decay::Halflife(half_life);
    EwRidge::new(c).unwrap()
}

/// `E[(a - E a)(b - E b)]` and the two means over `rows`, weights given, by
/// sums of the exact products.
fn moments(rows: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let w = oracle::sum(rows.iter().map(|r| r.0));
    let ma = oracle::dot(rows.iter().map(|r| (r.0, r.1))) / w;
    let mb = oracle::dot(rows.iter().map(|r| (r.0, r.2))) / w;
    let c = oracle::dot3(rows.iter().map(|r| (r.0, r.1 - ma, r.2 - mb))) / w;
    // The means' own rounding taken off.
    let (da, db) = (
        oracle::dot(rows.iter().map(|r| (r.0, r.1 - ma))) / w,
        oracle::dot(rows.iter().map(|r| (r.0, r.2 - mb))) / w,
    );
    (c - da * db, ma, mb)
}

/// Every number a windowed fit is solved from is its definition over the
/// rows of the window: per target its weight, Kish's size, Gram, means and
/// cross-moments, at a block a row and at a coarse cadence, with a half-life
/// and without, past values far off that have left. A feature or target held
/// over the window has a variance and covariances of exactly 0.
#[test]
fn a_windows_sums_are_their_definition_over_its_rows() {
    let (mut held, mut both) = (0, 0);
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        for (every, half_life, far) in [
            (None, f64::INFINITY, 1e3),
            (None, 9.0, 0.0),
            (Some(4.0), 9.0, 1e3),
            (Some(4.0), f64::INFINITY, 0.0),
        ] {
            let rows = stream(330, far);
            let mut m = model(gaps, every, half_life);
            for (i, r) in rows.iter().enumerate() {
                m.step(&r.z[1..], &r.y, r.d, r.w);
                let older = m.older();
                let count = older.map_or(0, |o| o.rows()) + m.acc.cross.n;
                // The newest `count` rows of weight are the window's.
                let own: Vec<usize> = (0..=i).filter(|&i| rows[i].w > 0.0).collect();
                let own = &own[own.len() - count as usize..];
                if own.len() < 3 {
                    continue;
                }
                let mut ws = vec![0.0; i + 1];
                let mut age = 0.0;
                for s in (own[0]..=i).rev() {
                    ws[s] = rows[s].w * 0.5f64.powf(age / half_life);
                    age += rows[s].d;
                }
                let view = m.view();
                both += usize::from(older.is_some() && m.acc.cross.n > 0);
                let v = view.as_ref().map(|v| &v.acc);
                let grams = v.map_or(&m.acc.grams.grams, |v| &v.grams);
                let cross = v.map_or(&m.acc.cross, |v| &v.cross);
                let wj = v.map_or(&m.acc.wj, |v| &v.wj);
                for t in 0..T {
                    let of: Vec<usize> = own
                        .iter()
                        .copied()
                        .filter(|&s| rows[s].y[t].is_some())
                        .collect();
                    let what = format!("{gaps:?} {every:?} {half_life} row {i} target {t}");
                    let near = |got: f64, want: f64, scale: f64, of: &str| {
                        let spike = own.iter().any(|&s| rows[s].z[1] > 100.0);
                        let tol = if spike { 1e-10 } else { 1e-13 };
                        assert!(
                            (got - want).abs() <= tol * scale.max(want.abs()),
                            "{what}: {of} {got} against {want}"
                        );
                    };
                    if of.is_empty() {
                        assert_eq!(wj[t], 0.0, "{what}");
                        continue;
                    }
                    let w = oracle::sum(of.iter().map(|&s| ws[s]));
                    near(wj[t], w, 0.0, "weight");
                    let of_gram = if gaps == TargetGaps::Pairwise {
                        own
                    } else {
                        &of
                    };
                    let gram = &grams[m.acc.grams.of[t]];
                    let q = |of: &[usize]| {
                        oracle::sum(of.iter().map(|&s| ws[s])).powi(2)
                            / oracle::sum(of.iter().map(|&s| ws[s] * ws[s]))
                    };
                    near(gram.n_kish().unwrap(), q(of_gram), 0.0, "the Gram's size");
                    if let Some(o) = older {
                        near(
                            o.gram_kish(&m.acc, t).unwrap(),
                            q(of_gram),
                            0.0,
                            "read alone",
                        );
                        near(
                            o.target_kish(&m.acc, t).unwrap(),
                            q(&of),
                            0.0,
                            "its own size",
                        );
                    }
                    let still = |f: &dyn Fn(usize) -> f64, of: &[usize]| {
                        of.iter().all(|&s| f(s) == f(of[0]))
                    };
                    let y = |s: usize| rows[s].y[t].unwrap();
                    let (_, my, _) =
                        moments(&of.iter().map(|&s| (ws[s], y(s), 0.0)).collect::<Vec<_>>());
                    near(cross.my[t], my, 1.0, "mean");
                    for a in 0..K {
                        let za = |s: usize| rows[s].z[a];
                        for b in 0..=a {
                            let of: Vec<_> = of_gram
                                .iter()
                                .map(|&s| (ws[s], za(s), rows[s].z[b]))
                                .collect();
                            let (c, ma, _) = moments(&of);
                            near(gram.mean(a), ma, 1.0, "a feature's mean");
                            if still(&za, of_gram) || still(&|s| rows[s].z[b], of_gram) {
                                held += 1;
                                assert_eq!(gram.cov(a, b), 0.0, "{what}: {a} {b}");
                            } else {
                                near(gram.cov(a, b), c, 1.0, "covariance");
                            }
                        }
                        let of: Vec<_> = of.iter().map(|&s| (ws[s], za(s), y(s))).collect();
                        let (c, ma, _) = moments(&of);
                        near(cross.mj[t][a], ma, 1.0, "its feature mean");
                        near(cross.c[t][a], c, 1.0, "its cross-moment");
                    }
                }
            }
        }
    }
    assert!(held > 1000 && both > 1000, "{held} {both}");
}

/// The weights and sizes read alone are the ones the pooled view forms, to
/// the bit, whichever of its two older parts the window keeps.
#[test]
fn what_is_read_alone_is_what_the_view_forms() {
    let mut parts = [0; 2];
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        for every in [None, Some(4.0)] {
            let mut m = model(gaps, every, 9.0);
            for r in &stream(330, 0.0) {
                m.step(&r.z[1..], &r.y, r.d, r.w);
                let (Some(o), Some(v)) = (m.older(), m.view()) else {
                    continue;
                };
                parts[usize::from(m.win.as_ref().unwrap().snaps.parts().1.is_some())] += 1;
                assert_eq!(o.weight(&m.acc).to_bits(), v.acc.cross.w.to_bits());
                for t in 0..T {
                    assert_eq!(o.weight_of(&m.acc, t).to_bits(), v.acc.wj[t].to_bits());
                    let gram = &v.acc.grams[m.acc.grams.of[t]];
                    assert_eq!(o.gram_kish(&m.acc, t), gram.n_kish());
                    assert_eq!(o.gram_weight(&m.acc, t).to_bits(), gram.n_eff().to_bits());
                    let tm = v.acc.tm.as_ref().unwrap();
                    assert_eq!(o.target_kish(&m.acc, t), tm.n_kish_of(t, v.acc.wj[t]));
                }
            }
        }
    }
    assert!(parts.iter().all(|&n| n > 100), "{parts:?}");
}
