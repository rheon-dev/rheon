//! The scratch space, the pair's influence series and its long-run spread,
//! `sequential`'s critical value and count of pairs over it, `monitor`'s
//! statistic under Holm, the rows held under a cap, and a restored state.

use super::*;
use crate::{OnlineModel, SplitMix64};

fn cfg(d: usize, kind: CorrChangeKind) -> CorrChangeCfg {
    CorrChangeCfg {
        n_features: d,
        kind,
        span_rows: 200,
        alpha: 0.05,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(f64::INFINITY),
        crit: None,
        n_perm: 40,
        permute_every_rows: 25,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 3,
        reset: false,
        monitor_rows: 0,
        boundary_gamma: 0.0,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: true,
    }
}

fn normals(seed: u64) -> impl FnMut() -> f64 {
    let mut g = SplitMix64::new(seed);
    move || {
        let u = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let v = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Three columns, uncorrelated, then after row `at` with two of the pairs'
/// correlations moved.
fn rows(n: usize, at: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut z = normals(seed);
    (0..n)
        .map(|i| {
            let (a, b, c) = (z(), z(), z());
            if i < at {
                [a, b, c]
            } else {
                [a, 0.8 * a + 0.6 * b, 0.9 * a + 0.44 * c]
            }
        })
        .collect()
}

#[test]
fn the_working_space_is_equal_and_prints_its_name() {
    assert!(Work::default() == Work::default());
    assert_eq!(format!("{:?}", Work::default()), "Work");
}

#[test]
fn a_constant_column_gives_no_influence_series() {
    let mut buf = Vec::new();
    let varying: Vec<[f64; 2]> = (0..6).map(|i| [i as f64, (i * i) as f64]).collect();
    assert!(CorrChange::influence_into(&varying, 0, 1, false, &mut buf));
    let flat_x: Vec<[f64; 2]> = (0..6).map(|i| [2.0, i as f64]).collect();
    let flat_y: Vec<[f64; 2]> = (0..6).map(|i| [i as f64, 2.0]).collect();
    assert!(!CorrChange::influence_into(&flat_x, 0, 1, false, &mut buf));
    assert!(!CorrChange::influence_into(&flat_y, 0, 1, false, &mut buf));
}

/// The second series is `u² − v²` of the two columns standardised over the
/// span.
#[test]
fn the_scale_series_is_the_difference_of_the_squares() {
    let data: Vec<[f64; 2]> = vec![[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [7.0, 9.0], [3.0, 5.0]];
    let t = data.len() as f64;
    let col = |j: usize| data.iter().map(move |r| r[j]);
    let mean = |j: usize| col(j).sum::<f64>() / t;
    let sd = |j: usize| (col(j).map(|v| (v - mean(j)).powi(2)).sum::<f64>() / t).sqrt();
    let mut buf = Vec::new();
    assert!(CorrChange::influence_into(&data, 0, 1, true, &mut buf));
    for (i, r) in data.iter().enumerate() {
        let (u, v) = ((r[0] - mean(0)) / sd(0), (r[1] - mean(1)) / sd(1));
        let want = u * u - v * v;
        assert!((buf[data.len() + i] - want).abs() < 1e-12, "row {i}");
    }
}

#[test]
fn a_series_of_no_spread_has_no_long_run_sd() {
    assert!(CorrChange::bartlett_sd(&[0.0; 5], 2).is_nan());
}

#[test]
fn the_row_form_of_sequential_takes_wied_and_galeanos_value() {
    let c = CorrChangeCfg {
        span_rows: 100,
        monitor_rows: 200,
        ..cfg(2, CorrChangeKind::Sequential)
    };
    assert_eq!(c.fixed_crit(), Some(c.sequential_crit(100, 200)));
}

/// The largest statistic over the pairs is the same whatever adjustment the
/// flag is read under.
#[test]
fn holm_reports_the_largest_statistic_over_the_pairs() {
    let run = |adjust: &str| {
        let c = CorrChangeCfg {
            alpha_adjust: adjust.into(),
            span_rows: 100,
            emit_n_flagged: false,
            ..cfg(3, CorrChangeKind::Monitor)
        };
        let mut m = CorrChange::new(c).unwrap();
        rows(600, 250, 5)
            .iter()
            .map(|r| m.step(r, &[], 1.0, 1.0).pred[0])
            .filter(|v| v.is_finite())
            .collect::<Vec<_>>()
    };
    let holm = run("holm");
    assert!(holm.len() >= 5);
    assert_eq!(holm, run("bonferroni"));
}

fn sequential(c: CorrChangeCfg, data: &[[f64; 3]], cols: &[usize]) -> Vec<(f64, f64, f64)> {
    let mut m = CorrChange::new(c).unwrap();
    data.iter()
        .map(|r| {
            let x: Vec<f64> = cols.iter().map(|&i| r[i]).collect();
            let p = m.step(&x, &[], 1.0, 1.0).pred;
            (p[0], p[1], p[5])
        })
        .collect()
}

fn seq(d: usize, adjust: &str) -> CorrChangeCfg {
    CorrChangeCfg {
        alpha_adjust: adjust.into(),
        span_rows: 120,
        monitor_rows: 400,
        ..cfg(d, CorrChangeKind::Sequential)
    }
}

/// Without Holm, the count is of the pairs over the one critical value, and
/// a value given in place of the computed one counts the same.
#[test]
fn the_count_is_of_the_pairs_over_the_critical_value() {
    for (seed, adjust) in [
        (1, "bonferroni"),
        (2, "none"),
        (3, "bonferroni"),
        (4, "none"),
    ] {
        let data = rows(440, 250, seed);
        let computed = sequential(seq(3, adjust), &data, &[0, 1, 2]);
        let crit = computed
            .iter()
            .map(|p| p.1)
            .find(|c| c.is_finite())
            .unwrap();
        let given = CorrChangeCfg {
            crit: Some(crit),
            ..seq(3, adjust)
        };
        let given = sequential(given, &data, &[0, 1, 2]);
        assert!(computed.iter().any(|p| p.2 >= 1.0), "{seed}");
        for (i, (a, b)) in computed.iter().zip(&given).enumerate() {
            assert!(
                a.2.to_bits() == b.2.to_bits(),
                "{seed} row {i}: {a:?} {b:?}"
            );
        }
    }
}

/// Under Holm the pairs are counted while each clears its own value.
#[test]
fn holm_counts_the_pairs_that_flag() {
    let got = sequential(seq(3, "holm"), &rows(440, 250, 1), &[0, 1, 2]);
    assert!(got.iter().any(|p| p.0 > p.1 && p.2 >= 1.0));
}

/// A pair whose statistic is the critical value itself is not over it.
#[test]
fn a_pair_at_the_critical_value_is_not_counted() {
    let given = |data: &[[f64; 3]], c: f64, cols: &[usize]| {
        let c = CorrChangeCfg {
            crit: Some(c),
            ..seq(cols.len(), "none")
        };
        sequential(c, data, cols)
    };
    // Under a value no statistic reaches, each pair alone; then the first row
    // at which the second-largest statistic passes every earlier one, so that
    // no earlier row flags under it as the value.
    let (data, row, ratios) = (1..50)
        .find_map(|seed| {
            let data = rows(440, 250, seed);
            let pairs = [[0, 1], [0, 2], [1, 2]].map(|p| given(&data, 1e3, &p));
            let mut before = 0.0f64;
            for row in 0..data.len() {
                let mut ratios: Vec<f64> = pairs.iter().map(|p| p[row].0).collect();
                ratios.retain(|v| !v.is_nan());
                ratios.sort_by(|a, b| b.total_cmp(a));
                if ratios.len() == 3 && ratios[1] > before && ratios[0] > ratios[1] {
                    return Some((data, row, ratios));
                }
                before = ratios.first().map_or(before, |&v| before.max(v));
            }
            None
        })
        .expect("a row with two pairs past every earlier statistic");
    let got = given(&data, ratios[1], &[0, 1, 2]);
    assert_eq!(got[row].0, ratios[0], "the pairs' statistics are their own");
    assert_eq!(got[row].2, 1.0);
}

/// `bonferroni` counts every pair against the one value, `alpha / npairs`'s,
/// where `holm` steps down to looser ones: on some row `holm` counts a pair
/// that `bonferroni` does not.
#[test]
fn bonferroni_does_not_step_down() {
    let run = |adjust, seed| sequential(seq(3, adjust), &rows(440, 250, seed), &[0, 1, 2]);
    let parted = (1..20).any(|seed| {
        let (b, h) = (run("bonferroni", seed), run("holm", seed));
        b.iter().zip(&h).any(|(b, h)| h.2 > b.2)
    });
    assert!(parted, "no row where holm counts more");
}

/// A clock window of 10 units whose state is capped at the rows it holds.
fn capped(rows: usize) -> CorrChange {
    let c = CorrChangeCfg {
        span_rows: 0,
        span_clock: Some(10.0),
        permute_every_rows: usize::MAX,
        emit_n_flagged: false,
        ..cfg(2, CorrChangeKind::Window)
    };
    let bytes = CorrChange::new(c.clone()).unwrap().held_bytes_for(rows);
    CorrChange::new(CorrChangeCfg {
        max_state_bytes: Some(bytes),
        ..c
    })
    .unwrap()
}

#[test]
fn the_cap_counts_the_rows_the_window_keeps_and_no_row_of_weight_zero() {
    let mut z = normals(8);
    let mut m = capped(21);
    for _ in 0..80 {
        m.step(&[z(), z()], &[], 1.0, 1.0);
    }
    assert!(m.over.is_none(), "{:?}", m.over);
    let mut m = capped(20);
    for _ in 0..80 {
        m.step(&[z(), z()], &[], 1.0, 1.0);
    }
    assert!(m.over.is_none(), "{:?}", m.over);
    m.step(&[z(), z()], &[], 0.5, 0.0);
    assert!(m.over.is_none(), "a row of weight 0 was counted");
}

/// Counts a permutation was drawn over are kept only after a draw, whether or
/// not the draw yielded a value.
#[test]
fn counts_without_a_draw_are_refused() {
    let mut z = normals(9);
    let mut m = capped(1000);
    for _ in 0..80 {
        m.step(&[z(), z()], &[], 1.0, 1.0);
    }
    let restored = |edit: fn(&mut CorrChange)| {
        let mut s = m.state();
        let crate::ModelState::CorrChange(b) = &mut s.model else {
            panic!("a corrchange state")
        };
        edit(b);
        CorrChange::restore(&s).is_ok()
    };
    assert!(restored(|_| {}));
    assert!(restored(|m| {
        m.perm_drawn = true;
        m.perm_crit = None;
        m.perm_counts = Some([3, 3]);
    }));
    let undrawn = |m: &mut CorrChange| {
        m.perm_drawn = false;
        m.perm_crit = None;
        m.perm_counts = None;
    };
    assert!(restored(undrawn));
    assert!(!restored(|m| {
        m.perm_drawn = false;
        m.perm_crit = None;
        m.perm_counts = Some([3, 3]);
    }));
}
