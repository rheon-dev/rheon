//! `warmup.rs` against its definitions: the coefficients a solve determines,
//! Kish's size `(Σw)² / Σw²` of each target's and each Gram's rows, the floor
//! of the first solve (a row per coefficient), and the spread's deflator
//! `sqrt(1 + p / (n − p − 1))`.

use super::*;
use crate::InflationForm;
use crate::constraint::Constraint;
use crate::lincon::LinearConstraints;
use crate::model::Fit;

const K: usize = 2;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn cfg(m: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: K,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![1e-6],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn bound(c: EwRidgeCfg) -> EwRidge {
    let mut m = EwRidge::new(c).unwrap();
    m.set_inflation_form(InflationForm::Bound);
    m
}

/// Weights of `n` rows, then each target's presence: target `j` sits out the
/// rows `absent(j, t)`.
struct Rows {
    w: Vec<f64>,
    present: Vec<Vec<bool>>,
}

fn learn(m: &mut EwRidge, n: usize, absent: impl Fn(usize, usize) -> bool) -> Rows {
    let targets = m.cfg.n_targets;
    let mut s = 71u64;
    let mut rows = Rows {
        w: Vec::new(),
        present: vec![Vec::new(); targets],
    };
    for t in 0..n {
        let x = [lcg(&mut s), lcg(&mut s)];
        let w = 1.0 + 0.5 * lcg(&mut s);
        let y: Vec<Option<f64>> = (0..targets)
            .map(|j| (!absent(j, t)).then(|| x[0] - x[1] + j as f64 + 0.1 * lcg(&mut s)))
            .collect();
        rows.w.push(w);
        for (present, y) in rows.present.iter_mut().zip(&y) {
            present.push(y.is_some());
        }
        m.step(&x, &y, 1.0, w);
    }
    rows
}

/// Kish's size of the rows of `w` picked by `keep`.
fn kish(w: &[f64], keep: impl Fn(usize) -> bool) -> Option<f64> {
    let picked: Vec<f64> = w
        .iter()
        .enumerate()
        .filter(|&(t, _)| keep(t))
        .map(|(_, &w)| w)
        .collect();
    let (s, q) = picked
        .iter()
        .fold((0.0, 0.0), |(s, q), &w| (s + w, q + w * w));
    (q > 0.0).then_some(s * s / q)
}

fn target_kish(rows: &Rows) -> Vec<Option<f64>> {
    rows.present
        .iter()
        .map(|p| kish(&rows.w, |t| p[t]))
        .collect()
}

fn eps(p: f64, n: Option<f64>) -> f64 {
    let d = n.unwrap_or(0.0) - p - 1.0;
    if n.is_some() && d > 0.0 {
        (1.0 + p / d).sqrt()
    } else {
        f64::INFINITY
    }
}

fn close(got: f64, want: f64, what: &str) {
    if want.is_finite() {
        assert!((got - want).abs() <= 1e-9 * want, "{what}: {got} vs {want}");
    } else {
        assert_eq!(got, want, "{what}");
    }
}

/// Targets 1 and 2 sit out two in three and five in six of the rows, so their
/// sizes and their Grams differ.
fn gappy(j: usize, t: usize) -> bool {
    (j % 3 == 1 && !t.is_multiple_of(3)) || (j % 3 == 2 && !t.is_multiple_of(6))
}

#[test]
fn the_form_set_is_the_form_read() {
    let mut m = EwRidge::new(cfg(1)).unwrap();
    for form in [
        InflationForm::Bound,
        InflationForm::InSample,
        InflationForm::Bound,
    ] {
        m.set_inflation_form(form);
        assert_eq!(m.inflation_form(), form);
    }
}

/// A combo's coefficients: its set's features (all of them without sets), the
/// intercept, less the equality constraints.
#[test]
fn a_combo_determines_its_sets_coefficients_less_the_equalities() {
    let mut m = EwRidge::new(cfg(1)).unwrap();
    let check = |m: &EwRidge, want: &[f64]| {
        let got: Vec<f64> = (0..want.len()).map(|c| m.combo_coefficients(c)).collect();
        assert_eq!(got, want);
    };
    check(&m, &[3.0]);
    {
        let c = Arc::make_mut(&mut m.cfg);
        c.ridge = vec![1e-6, 1.0];
        c.feature_sets = vec![("a".into(), vec![0]), ("b".into(), vec![0, 1])];
    }
    check(&m, &[2.0, 2.0, 3.0, 3.0]);
    Arc::make_mut(&mut m.cfg).fit_intercept = false;
    check(&m, &[1.0, 1.0, 2.0, 2.0]);
    let c = Arc::make_mut(&mut m.cfg);
    c.fit_intercept = true;
    c.ridge = vec![1e-6];
    c.feature_sets = vec![];
    c.constraints = Some(LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    });
    check(&m, &[2.0]);
    let c = Arc::make_mut(&mut m.cfg);
    c.constraints = None;
    c.constraint = Some(Constraint {
        lo: vec![0.0; K],
        hi: vec![1.0; K],
        sum: Some(1.0),
    });
    check(&m, &[2.0]);
    Arc::make_mut(&mut m.cfg).constraint.as_mut().unwrap().sum = None;
    check(&m, &[3.0]);
}

/// The floor is a row per coefficient, within the rounding of a count; a
/// prior and the identification rule have none of their own.
#[test]
fn the_floor_is_a_row_per_coefficient() {
    let mut m = EwRidge::new(cfg(1)).unwrap();
    let edge = 3.0 * (1.0 - KISH_ROUNDING);
    assert!(m.kish_floor_met(Some(3.0)));
    assert!(m.kish_floor_met(Some(edge)));
    assert!(!m.kish_floor_met(Some(edge - 1e-9)));
    assert!(!m.kish_floor_met(None));
    Arc::make_mut(&mut m.cfg).prior_weight = Some(1.0);
    assert!(m.kish_floor_met(None));
}

#[test]
fn a_targets_size_is_its_own_rows() {
    let mut m = bound(cfg(3));
    let rows = learn(&mut m, 9, gappy);
    for (j, want) in target_kish(&rows).iter().enumerate() {
        close(m.target_kish_acc(j).unwrap(), want.unwrap(), "target");
    }
}

/// The first solve may fall once a Gram holds a row per coefficient, and, but
/// for `min_weight` only holding outputs back, once the weight is at it.
#[test]
fn the_first_solve_needs_a_gram_at_the_floor_and_the_weight() {
    let ready = |n: usize, min_weight: f64, output_only: bool| {
        let mut c = cfg(1);
        c.min_weight = min_weight;
        let mut m = bound(c);
        m.set_min_weight_output_only(output_only);
        for t in 0..n {
            let x = [t as f64, (t * t) as f64];
            m.step(&x, &[Some(t as f64)], 1.0, 1.0);
        }
        m.bound_first_solve_ready()
    };
    assert!(!ready(2, 0.0, false));
    assert!(!ready(2, 0.0, true));
    assert!(ready(3, 0.0, false));
    assert!(ready(3, 3.0, false));
    assert!(!ready(3, 3.5, false));
    assert!(ready(3, 3.5, true));
}

/// Fits of `nc` combos for `m` targets, all there but the slot `missing`, or
/// all missing but the slot `there`.
fn fits(nc: usize, m: usize, slot: usize, only: bool) -> Vec<Vec<f64>> {
    (0..nc * m)
        .map(|s| {
            let fit = (s == slot) == only;
            vec![1.0, if fit { 2.0 } else { f64::NAN }]
        })
        .collect()
}

fn set_fit(m: &mut EwRidge, beta: Option<Vec<Vec<f64>>>) {
    m.all_fit = beta
        .as_ref()
        .is_some_and(|b| b.iter().all(|s| s.iter().all(|v| !v.is_nan())));
    m.beta = beta.map(Fit);
}

fn three_by_three() -> EwRidge {
    let mut c = cfg(3);
    c.ridge = vec![1e-6, 1e-3, 1.0];
    bound(c)
}

/// A Gram's solve waits while its size is short of the floor and no target
/// reading it has any fit: any one of its slots solved opens it.
#[test]
fn a_gram_waits_only_while_no_reader_has_a_fit() {
    let mut m = three_by_three();
    learn(&mut m, 2, |_, _| false);
    let (nc, targets) = (3, 3);
    let readers: [&[usize]; 4] = [&[0], &[1], &[2], &[1, 2]];
    for slot in 0..nc * targets {
        set_fit(&mut m, Some(fits(nc, targets, slot, true)));
        let k = m.gram_kish();
        for r in readers {
            let want = !r.contains(&(slot / nc));
            assert_eq!(m.first_solve_shut(&k, 0, r), want, "slot {slot} {r:?}");
        }
    }
    set_fit(&mut m, None);
    assert!(m.first_solve_shut(&m.gram_kish(), 0, &[0, 1, 2]));
    let mut m = three_by_three();
    learn(&mut m, 8, |_, _| false);
    set_fit(&mut m, None);
    assert!(!m.first_solve_shut(&m.gram_kish(), 0, &[0, 1, 2]));
}

/// A target may take its own first solve where the row carries it, its size
/// is below the floor and one of its slots has no fit.
#[test]
fn a_targets_first_solve_is_looked_for_while_short_and_unfit() {
    let mut m = three_by_three();
    // Target 0 on every row, 1 and 2 on two of the nine.
    learn(&mut m, 9, |j, t| j > 0 && t > 1);
    let (nc, targets) = (3, 3);
    let all = [Some(1.0), Some(2.0), Some(3.0)];
    for slot in 0..nc * targets {
        // Every slot fit but this one: its target alone, if it is short.
        set_fit(&mut m, Some(fits(nc, targets, slot, false)));
        let j = slot / nc;
        let want: Vec<usize> = if j == 0 { vec![] } else { vec![j] };
        assert_eq!(m.first_solve_candidates(&all, 1.0), want, "slot {slot}");
        // Only this slot fit: every short target.
        set_fit(&mut m, Some(fits(nc, targets, slot, true)));
        assert_eq!(m.first_solve_candidates(&all, 1.0), vec![1, 2], "{slot}");
    }
    set_fit(&mut m, None);
    assert_eq!(m.first_solve_candidates(&all, 1.0), vec![1, 2]);
    assert_eq!(
        m.first_solve_candidates(&[Some(1.0), None, Some(3.0)], 1.0),
        vec![2]
    );
    for w in [0.0, f64::INFINITY, -1.0] {
        assert!(m.first_solve_candidates(&all, w).is_empty(), "{w}");
    }
    // Every target has its own fit: none to look for.
    let complete: Vec<Vec<f64>> = vec![vec![1.0]; nc * targets];
    set_fit(&mut m, Some(complete));
    assert!(m.first_solve_candidates(&all, 1.0).is_empty());

    assert!(m.any_candidate_reached(&[0]));
    assert!(m.any_candidate_reached(&[1, 0]));
    assert!(!m.any_candidate_reached(&[1, 2]));
    assert!(!m.any_candidate_reached(&[]));
}

#[test]
fn a_slot_is_unfit_while_a_coefficient_is_nan() {
    let mut m = three_by_three();
    set_fit(&mut m, None);
    assert!(m.some_slot_unfit());
    set_fit(&mut m, Some(fits(3, 3, 4, false)));
    assert!(m.some_slot_unfit());
    set_fit(&mut m, Some(vec![vec![1.0]; 9]));
    assert!(!m.some_slot_unfit());
}

/// Each arrangement of targets and Grams the deflators are read from.
fn arrangements() -> Vec<(String, EwRidge, Vec<Option<f64>>)> {
    let mut out = Vec::new();
    for (name, targets, gaps, gappy_rows, n) in [
        ("one target", 1, TargetGaps::OwnRows, false, 9),
        ("one shared Gram", 3, TargetGaps::OwnRows, false, 9),
        ("three Grams", 3, TargetGaps::OwnRows, true, 30),
        ("six targets", 6, TargetGaps::OwnRows, true, 30),
        ("pairwise, alike", 3, TargetGaps::Pairwise, false, 9),
        ("pairwise, gappy", 3, TargetGaps::Pairwise, true, 30),
        ("pairwise, six", 6, TargetGaps::Pairwise, true, 30),
    ] {
        let mut c = cfg(targets);
        c.target_gaps = gaps;
        let mut m = bound(c);
        let rows = learn(&mut m, n, |j, t| gappy_rows && gappy(j, t));
        out.push((name.to_string(), m, target_kish(&rows)));
    }
    // A window of 5.5 rows of clock holds the newest six.
    let mut c = cfg(3);
    c.window = Some(5.5);
    let mut m = bound(c);
    let rows = learn(&mut m, 30, |_, _| false);
    let n = kish(&rows.w, |t| t >= 24);
    out.push(("window".to_string(), m, vec![n; 3]));
    out
}

#[test]
fn each_targets_deflator_is_at_its_own_size() {
    for (name, m, sizes) in arrangements() {
        let d = m.sig2_deflators(true);
        let off = m.sig2_deflators(false);
        for (j, &n) in sizes.iter().enumerate() {
            close(d.at(j), eps(3.0, n), &format!("{name} {j}"));
            assert_eq!(off.at(j), 1.0, "{name}");
        }
        let mut b = DeflatorBufs::default();
        m.gate_sizes_into(&mut b);
        assert_eq!(b.sizes.len(), sizes.len(), "{name}");
        for (got, want) in b.sizes.iter().zip(&sizes) {
            close(got.unwrap(), want.unwrap(), &name);
        }
    }
    let mut c = cfg(1);
    c.prior_weight = Some(1.0);
    // Under a prior given to it a target is folded as served; with a
    // `prior_weight` and no prior it is gated as the model alone.
    let mut m = bound(c.clone());
    let rows = learn(&mut m, 9, |_, _| false);
    close(
        m.sig2_deflators(true).at(0),
        eps(3.0, kish(&rows.w, |_| true)),
        "no prior",
    );
    let mut m = bound(c);
    m.set_dynamic_prior(Some(vec![vec![0.0; 3]])).unwrap();
    learn(&mut m, 9, |_, _| false);
    assert_eq!(m.sig2_deflators(true).at(0), 1.0);
}

/// Per target and combo, each at its own count of coefficients.
#[test]
fn the_spreads_deflators_are_per_target_and_combo() {
    for (name, mut m, sizes) in arrangements() {
        for sets in [false, true] {
            if sets {
                let c = Arc::make_mut(&mut m.cfg);
                c.feature_sets = vec![("a".into(), vec![0]), ("b".into(), vec![0, 1])];
            }
            let ps: &[f64] = if sets { &[2.0, 3.0] } else { &[3.0] };
            let mut out = vec![-7.0];
            assert!(m.spread_eps_into(&mut out), "{name}");
            assert_eq!(out.len(), sizes.len() * ps.len(), "{name} {sets}");
            for (s, &got) in out.iter().enumerate() {
                let (j, c) = (s / ps.len(), s % ps.len());
                close(got, eps(ps[c], sizes[j]), &format!("{name} {sets} {s}"));
            }
        }
    }
}

#[test]
fn the_spread_has_no_deflator_off_the_bound_or_under_a_prior() {
    let mut off = EwRidge::new(cfg(1)).unwrap();
    off.set_inflation_form(InflationForm::InSample);
    learn(&mut off, 9, |_, _| false);
    let mut c = cfg(1);
    c.prior_weight = Some(1.0);
    let mut prior = bound(c.clone());
    prior.set_dynamic_prior(Some(vec![vec![0.0; 3]])).unwrap();
    learn(&mut prior, 9, |_, _| false);
    for m in [off, prior] {
        assert!(!m.spread_eps_into(&mut Vec::new()));
    }
    // A `prior_weight` with no prior given is the model alone.
    let mut alone = bound(c);
    let rows = learn(&mut alone, 9, |_, _| false);
    let mut out = Vec::new();
    assert!(alone.spread_eps_into(&mut out));
    close(out[0], eps(3.0, kish(&rows.w, |_| true)), "no prior");
}

/// Pairwise targets alike to the bit share one size, held apart where either
/// their weights or their squared weights differ.
#[test]
fn pairwise_targets_share_a_size_only_when_alike() {
    let two = |rows: &[([Option<f64>; 2], f64)]| {
        let mut c = cfg(2);
        c.target_gaps = TargetGaps::Pairwise;
        let mut m = bound(c);
        for (t, (y, w)) in rows.iter().enumerate() {
            m.step(&[t as f64, 1.0], y, 1.0, *w);
        }
        m.uniform_pairwise_n()
    };
    let (a, b, both) = ([Some(1.0), None], [None, Some(1.0)], [Some(1.0), Some(2.0)]);
    assert_eq!(two(&[(both, 1.0), (both, 1.0)]), Some(Some(2.0)));
    // Weights 2 and 2; squares 4 and 2.
    assert_eq!(two(&[(a, 2.0), (b, 1.0), (b, 1.0)]), None);
    // Weights 3 and 1.
    assert_eq!(two(&[(a, 3.0), (b, 1.0)]), None);
}

#[test]
fn a_few_targets_deflators_are_held_in_place() {
    let mut m = bound(cfg(3));
    let rows = learn(&mut m, 30, gappy);
    let sizes = target_kish(&rows);
    let got = m.plain_eps(3.0);
    for (j, &e) in got.iter().enumerate() {
        match sizes.get(j) {
            Some(&n) => close(e, eps(3.0, n), "small"),
            None => assert_eq!(e, f64::INFINITY),
        }
    }
}

#[test]
fn a_deflator_is_read_at_its_target() {
    assert_eq!(Sig2Deflators::Uniform(2.5).at(9), 2.5);
    let small = Sig2Deflators::Small([1.5, 2.5, 3.5, 4.5]);
    assert_eq!(small.at(2), 3.5);
    assert_eq!(small.at(4), f64::INFINITY);
    assert_eq!(Sig2Deflators::Bufs(None).at(0), 1.0);
}

/// The lists a row borrows go back to the thread when the row is done.
#[test]
fn the_borrowed_lists_go_back() {
    let mut m = bound(cfg(6));
    learn(&mut m, 30, gappy);
    drop(DEFLATOR_BUFS.take());
    let d = m.sig2_deflators(true);
    assert!(matches!(d, Sig2Deflators::Bufs(Some(_))));
    assert!(DEFLATOR_BUFS.take().is_none());
    drop(d);
    assert!(DEFLATOR_BUFS.take().is_some());
}
