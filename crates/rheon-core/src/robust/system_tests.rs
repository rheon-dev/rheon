//! A target's band system, `A` (`band_system_into`) and the columns it keeps and
//! their scales (`band_scales_into`), against their definitions, over every
//! layout the two take: with an intercept and through the origin, standardized
//! or not, under the variance-relative ridge or the absolute one, a feature that
//! never varies at the front, in the middle or in every place, feature sets, and
//! the scales over every row that stand in for the band's own where usable.
//!
//! The definition: with `M` the band's centred co-moments (with an intercept) or
//! raw second moments (through the origin) over the kept columns and `s` their
//! scales, `A[p][q] = M[k_p][k_q] / (s[k_p] s[k_q]) + ridge·[p = q]`, of which
//! the lower triangle alone is written.

use super::*;

const NF: usize = 4;
const RIDGE: f64 = 0.7;

fn cfg(intercept: bool, standardize: bool) -> RobustCfg {
    RobustCfg {
        n_features: NF,
        n_targets: 1,
        fit_intercept: intercept,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Huber { delta: 1.5 },
        ridge: RIDGE,
        standardize,
        min_weight: 1.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// Which features never vary: none, the first, the second, two inner ones, or all.
const FLAT: [&[usize]; 5] = [&[], &[0], &[1], &[1, 2], &[0, 1, 2, 3]];

/// Rows of the four features, each on a scale of its own, `flat` ones held at
/// `level`.
fn rows(flat: &[usize], level: f64) -> Vec<[f64; NF]> {
    (0..24)
        .map(|i| {
            let t = f64::from(i);
            let mut x = [
                3.0 * (t * 0.9).sin() + 1.0,
                0.2 * (t * 1.7).cos() - 4.0,
                11.0 * (t * 0.45).sin() * (t * 0.31).cos() + 6.0,
                0.6 * (t * 2.3).sin() + 0.4 * (t * 0.9).sin(),
            ];
            for &j in flat {
                x[j] = level;
            }
            x
        })
        .collect()
}

/// A model whose target 0 has the band Gram of `data`.
fn model(cfg: RobustCfg, ridge_relative: bool, data: &[[f64; NF]]) -> Robust {
    let off = usize::from(cfg.fit_intercept);
    let k = cfg.k_total();
    let mut m = Robust::new(cfg).expect("a valid configuration");
    let mut cov = EwCov::new(k).without_runs();
    let mut z = vec![1.0; k];
    for x in data {
        z[off..].copy_from_slice(x);
        cov.update(&z, 1.0, 1.0);
    }
    cov.flush();
    m.cov[0] = cov;
    m.ridge_relative = ridge_relative;
    m
}

/// The scales over every row that a model may hold for its four features: none,
/// all usable, and one of each kind that is not.
fn spread_choices() -> Vec<Vec<f64>> {
    vec![
        Vec::new(),
        vec![2.5, 0.5, 7.0, 1.5],
        // A spread scale of 0 as the only unusable one: that column takes the
        // band's, however its variance compares.
        vec![2.5, 0.0, 7.0, 1.5],
        vec![2.5, 0.0, f64::NAN, f64::INFINITY],
        vec![-1.0, 0.5, -0.0, 4.0],
        vec![3.0, 2.0],
    ]
}

/// What the rule says: each feature's scale, and the columns kept.
fn expected_scales(m: &Robust, over: &dyn Fn(usize) -> Option<f64>) -> (Vec<f64>, Vec<usize>) {
    let cov = &m.cov[0];
    let scaled = m.cfg.standardize || m.ridge_relative;
    let k = m.cfg.k_total();
    let n = if m.cfg.fit_intercept { k - 1 } else { k };
    if !scaled {
        return (vec![1.0; n], (0..n).collect());
    }
    let usable_over = |i: usize| over(i).filter(|v| *v > 0.0 && v.is_finite());
    let mut s = Vec::new();
    let mut keep = Vec::new();
    for i in 0..n {
        let (second, band) = if m.cfg.fit_intercept {
            let v = cov.cov(i + 1, i + 1);
            (v, v > 0.0 && v.is_finite())
        } else {
            let raw = cov.raw(i, i);
            (raw, raw > 0.0 && raw.is_finite())
        };
        let scale = usable_over(i).unwrap_or_else(|| second.max(0.0).sqrt());
        s.push(scale);
        if band && scale > 0.0 {
            keep.push(i);
        }
    }
    (s, keep)
}

/// `A`'s entry at kept positions `p >= q`.
fn entry(m: &Robust, s: &[f64], keep: &[usize], p: usize, q: usize) -> f64 {
    let (i, j) = (keep[p], keep[q]);
    let off = usize::from(m.cfg.fit_intercept);
    let moment = if m.cfg.fit_intercept {
        m.cov[0].cov(i + off, j + off)
    } else {
        m.cov[0].raw(i, j)
    };
    moment / (s[i] * s[j]) + if p == q { RIDGE } else { 0.0 }
}

fn assert_system(m: &Robust, a: &[f64], keep: &[usize], s: &[f64], what: &str) {
    let kk = keep.len();
    assert_eq!(a.len(), kk * kk, "{what}: the system's size");
    for p in 0..kk {
        for q in 0..=p {
            let want = entry(m, s, keep, p, q);
            let got = a[p * kk + q];
            assert!(
                (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "{what}: A[{p}][{q}] = {got}, want {want}, keep {keep:?}"
            );
        }
    }
}

fn assert_scales(got: &(Vec<f64>, Vec<usize>), want: &(Vec<f64>, Vec<usize>), what: &str) {
    assert_eq!(got.1, want.1, "{what}: the columns kept");
    assert_eq!(got.0.len(), want.0.len(), "{what}: the scales' count");
    for (i, (g, w)) in got.0.iter().zip(&want.0).enumerate() {
        assert!(
            (g - w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{what}: scale {i} = {g}, want {w}"
        );
    }
}

#[test]
fn the_system_is_the_scaled_moments_of_the_kept_columns_and_the_ridge() {
    for intercept in [true, false] {
        for standardize in [true, false] {
            for relative in [true, false] {
                for (flat, level) in FLAT.iter().flat_map(|f| [(f, 0.0), (f, 2.0)]) {
                    for spread in spread_choices() {
                        let data = rows(flat, level);
                        let mut m = model(cfg(intercept, standardize), relative, &data);
                        m.spread_scale = vec![spread.clone()];
                        let what = format!(
                            "intercept {intercept}, standardize {standardize}, relative \
                             {relative}, flat {flat:?} at {level}, spread {spread:?}"
                        );
                        let over = |i: usize| spread.get(i).copied();
                        let want = expected_scales(&m, &over);
                        assert_scales(&m.band_scales(0), &want, &what);
                        let (a, keep, s) = m.band_system(0, 0);
                        assert_scales(&(s.clone(), keep.clone()), &want, &what);
                        assert_system(&m, &a, &keep, &s, &what);
                    }
                }
            }
        }
    }
}

/// A feature set's system keeps the set's columns of those the scales keep,
/// whether it computes the scales or takes the ones computed once for the target.
#[test]
fn a_feature_sets_system_holds_its_own_columns() {
    let sets: Vec<Vec<usize>> = vec![
        vec![0, 1, 3],
        vec![1, 2],
        vec![0, 3],
        vec![2, 3],
        vec![0, 1, 2, 3],
        vec![1],
    ];
    for intercept in [true, false] {
        for standardize in [true, false] {
            for relative in [true, false] {
                for (flat, level) in FLAT.iter().flat_map(|f| [(f, 0.0), (f, 2.0)]) {
                    let data = rows(flat, level);
                    let mut c = cfg(intercept, standardize);
                    c.feature_sets = sets
                        .iter()
                        .enumerate()
                        .map(|(i, idx)| (format!("s{i}"), idx.clone()))
                        .collect();
                    let spread = vec![2.5, 0.5, 7.0, 1.5];
                    let mut m = model(c, relative, &data);
                    m.spread_scale = vec![spread.clone()];
                    let (s_all, keep_all) = m.band_scales(0);
                    for (ci, set) in sets.iter().enumerate() {
                        let what = format!(
                            "intercept {intercept}, standardize {standardize}, relative \
                             {relative}, flat {flat:?} at {level}, set {set:?}"
                        );
                        let want_keep: Vec<usize> = keep_all
                            .iter()
                            .copied()
                            .filter(|i| set.contains(i))
                            .collect();
                        let (a, keep, s) = m.band_system(0, ci);
                        assert_eq!(keep, want_keep, "{what}");
                        assert_system(&m, &a, &keep, &s, &what);

                        // The scales and the kept columns of the target, read
                        // once for all its sets.
                        let mut sc = SolveScratch {
                            s: s_all.clone(),
                            base_keep: keep_all.clone(),
                            reuse_scales: true,
                            keep: vec![9, 9],
                            ..SolveScratch::default()
                        };
                        m.band_system_into(0, ci, &mut sc);
                        assert_eq!(sc.keep, want_keep, "{what}, scales reused");
                        assert_system(&m, &sc.a, &sc.keep, &sc.s, &what);
                    }
                }
            }
        }
    }
}

/// A scale not yet brought up to date is read from the moments of every row, and
/// what the table holds in its place is not read.
#[test]
fn a_scale_marked_stale_is_read_from_the_rows_moments() {
    for intercept in [true, false] {
        for flat in [&[][..], &[1][..], &[2][..]] {
            // The band's rows and every row's are different streams; a feature
            // may be constant in one and not the other.
            let band = rows(&[], 0.0);
            let every: Vec<[f64; NF]> = rows(flat, 2.0)
                .iter()
                .map(|x| [x[0] * 2.0, x[1] * 3.0, x[2] * 0.5, x[3] * 5.0])
                .collect();
            let mut m = model(cfg(intercept, true), false, &band);
            let mut diag = crate::EwDiag::new(NF);
            for x in &every {
                diag.update(x, 1.0, 1.0);
            }
            let scale = |i: usize| {
                if intercept {
                    let v = diag.var(i);
                    if v > 0.0 && v.is_finite() {
                        v.sqrt()
                    } else {
                        0.0
                    }
                } else {
                    let raw = diag.raw(i);
                    if raw > 0.0 { raw.sqrt() } else { 0.0 }
                }
            };
            m.spread = vec![diag.clone()];
            m.spread_scale = vec![vec![123.0; NF]];
            m.spread_scale_dirty = vec![true];
            for i in 0..NF {
                assert_eq!(m.spread_scale_of_diag(&diag, i), scale(i), "scale {i}");
                assert_eq!(m.spread_scale_at(0, i), scale(i), "read {i}");
            }
            let over = |i: usize| Some(scale(i));
            let want = expected_scales(&m, &over);
            let what = format!("intercept {intercept}, flat {flat:?}");
            assert_scales(&m.band_scales(0), &want, &what);
        }
    }
}

/// A band that holds a feature constant while every row's moments show it vary
/// is missing it. Nothing is where the scales are not relative to the features.
#[test]
fn a_band_misses_a_feature_that_varies_off_it() {
    for intercept in [true, false] {
        for standardize in [true, false] {
            for relative in [true, false] {
                for every_flat in [&[][..], &[1][..], &[0, 1, 2, 3][..]] {
                    for band_flat in FLAT {
                        for level in [0.0, 2.0] {
                            let mut m = model(
                                cfg(intercept, standardize),
                                relative,
                                &rows(band_flat, level),
                            );
                            let mut diag = crate::EwDiag::new(NF);
                            for x in rows(every_flat, 0.0) {
                                diag.update(&x, 1.0, 1.0);
                            }
                            m.spread = vec![diag];
                            // With an intercept a feature constant in the band
                            // has no variance there; through the origin it has a
                            // second moment unless it is 0.
                            let lacks =
                                |i: usize| band_flat.contains(&i) && (intercept || level == 0.0);
                            let varies = |i: usize| !every_flat.contains(&i);
                            let want =
                                (standardize || relative) && (0..NF).any(|i| varies(i) && lacks(i));
                            assert_eq!(
                                m.band_misses_active_feature(0),
                                want,
                                "intercept {intercept}, standardize {standardize}, relative \
                                 {relative}, every {every_flat:?}, band {band_flat:?} at {level}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Through the origin a band's second moment that overflowed holds no curvature
/// to fit with, and the band misses the feature.
#[test]
fn a_band_second_moment_past_the_largest_double_holds_no_feature() {
    let mut data = rows(&[], 0.0);
    data[3][2] = 1e200;
    let mut m = model(cfg(false, true), false, &data);
    assert!(m.cov[0].raw(2, 2).is_infinite());
    let mut diag = crate::EwDiag::new(NF);
    for x in rows(&[], 0.0) {
        diag.update(&x, 1.0, 1.0);
    }
    m.spread = vec![diag];
    assert!(m.band_misses_active_feature(0));
}

/// Without moments over every row nothing is missed.
#[test]
fn a_model_without_moments_over_every_row_misses_nothing() {
    let mut m = model(cfg(true, true), false, &rows(&[0], 2.0));
    m.spread.clear();
    assert!(!m.band_misses_active_feature(0));
}
