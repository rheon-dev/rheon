//! What the binned moments hand a shard merge, how the refit weighs decayed
//! rows, and the edges of the warm-up defaults and refusals.

use super::*;

/// Two features against one target with every cell reached: `(x0, x1, y)`.
const ROWS: [([f64; 2], f64); 6] = [
    ([-1.0, -2.0], 1.0),
    ([-1.0, 0.0], 2.0),
    ([-1.0, 2.0], 4.0),
    ([1.0, -2.0], 8.0),
    ([1.0, 0.0], 16.0),
    ([1.0, 2.0], 32.0),
];

fn edges() -> Vec<Vec<f64>> {
    vec![vec![0.0], vec![-1.0, 1.0]]
}

fn learned(stat: BinStat) -> MarginalBins {
    let mut b = MarginalBins::new_with(2, 1, edges(), stat).unwrap();
    for (x, y) in ROWS {
        b.update_row(&x, &[Some(y)], 1.0);
    }
    b
}

/// The parts a shard merge reads are the histogram's own cells, each
/// feature's after the last: the bin's weight, mean and centred second
/// moment, and the scale they are stored against.
#[test]
fn the_merge_reads_the_histograms_own_cells() {
    let b = learned(BinStat::Mean);
    let (e, w, mean, mean_lo, m2, scale) = b.merge_parts().unwrap();
    assert_eq!(e, edges().as_slice());
    assert_eq!(scale, 1.0);
    // Feature 0's two bins, then feature 1's three.
    assert_eq!(w, [3.0, 3.0, 2.0, 2.0, 2.0]);
    let want_mean = [7.0 / 3.0, 56.0 / 3.0, 4.5, 9.0, 18.0];
    let want_m2 = [
        (1.0f64 - 7.0 / 3.0).powi(2) + (2.0f64 - 7.0 / 3.0).powi(2) + (4.0f64 - 7.0 / 3.0).powi(2),
        (8.0f64 - 56.0 / 3.0).powi(2)
            + (16.0f64 - 56.0 / 3.0).powi(2)
            + (32.0f64 - 56.0 / 3.0).powi(2),
        2.0 * 3.5 * 3.5,
        2.0 * 7.0 * 7.0,
        2.0 * 14.0 * 14.0,
    ];
    assert_eq!((mean.len(), mean_lo.len(), m2.len()), (5, 5, 5));
    for c in 0..5 {
        assert!(
            (mean[c] + mean_lo[c] - want_mean[c]).abs() < 1e-12,
            "cell {c}"
        );
        assert!((m2[c] - want_m2[c]).abs() < 1e-10, "cell {c}");
    }
}

/// Only fixed-edge mean bins without decay merge exactly: Huber bins and a
/// decayed histogram are refused by name, and an empty one, whatever decay
/// the stream has, holds nothing to refuse.
#[test]
fn a_merge_refuses_huber_and_decayed_histograms() {
    let err = learned(BinStat::Huber { delta: 1.0 })
        .merge_parts()
        .unwrap_err();
    assert!(
        err.contains("cannot shard-merge Huber bin histograms"),
        "{err}"
    );

    let mut decayed = learned(BinStat::Mean);
    decayed.decay(0.5);
    let err = decayed.merge_parts().unwrap_err();
    assert!(
        err.contains("cannot shard-merge decayed bin histograms"),
        "{err}"
    );

    let mut empty = MarginalBins::new(2, 1, edges()).unwrap();
    empty.decay(0.5);
    assert!(empty.merge_parts().is_ok());
}

/// A merged histogram is empty exactly when no cell holds weight: an empty
/// one is left as it is by decay, and one with weight in some cells ages.
#[test]
fn a_merged_histogram_with_no_weight_is_empty() {
    let template = MarginalBins::new(2, 1, edges()).unwrap();
    let merged = |w: Vec<f64>| {
        MarginalBins::from_merged(&template, w, vec![0.0; 5], vec![0.0; 5], vec![0.0; 5])
    };
    for (w, aged) in [
        (vec![0.0; 5], false),
        (vec![1.0, 0.0, 1.0, 0.0, 0.0], true),
        (vec![1.0; 5], true),
    ] {
        let mut b = merged(w.clone());
        b.decay(0.5);
        assert_eq!(b.scale, if aged { 0.5 } else { 1.0 }, "{w:?}");
    }
}

/// A feature, a target with one row in ten spiked, and a weight a row,
/// with no decay applied by these rows.
fn spiked(n: usize) -> Vec<(f64, f64, f64)> {
    let mut seed = 5u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n)
        .map(|i| {
            let x = next();
            let y = x + 0.3 * next() + if i % 10 == 7 { 40.0 } else { 0.0 };
            (x, y, 0.5 + 0.5 * (i % 3) as f64)
        })
        .collect()
}

/// Learn `rows`, each decayed by `lam` before it (the first not at all),
/// and refit from them.
fn refitted(rows: &[(f64, f64, f64)], lam: f64) -> MarginalBins {
    let stat = BinStat::Huber { delta: 1.0 };
    let mut b = MarginalBins::new_with(1, 1, vec![vec![0.0]], stat).unwrap();
    let mut held = Vec::new();
    for (i, &(x, y, w)) in rows.iter().enumerate() {
        let l = if i == 0 { 1.0 } else { lam };
        if i > 0 {
            b.decay(l);
        }
        b.update_row(&[x], &[Some(y)], w);
        held.push(HeldRow {
            x: vec![x],
            y: vec![Some(y)],
            lam: l,
            w,
        });
    }
    let passes = b.refit(&held);
    assert!(passes[0] > 0);
    b
}

/// The refit of rows decayed by `lam` a row is the refit of the same rows
/// at their decayed weights: a row's weight is its own times the decay of
/// every row after it.
#[test]
fn the_refit_weighs_each_row_by_the_decay_after_it() {
    let rows = spiked(120);
    let lam: f64 = 0.97;
    let a = refitted(&rows, lam);
    let weighed: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, &(x, y, w))| (x, y, w * lam.powi((rows.len() - 1 - i) as i32)))
        .collect();
    let b = refitted(&weighed, 1.0);
    let close = |p: f64, q: f64| (p - q).abs() <= 1e-9 * q.abs().max(1.0);
    for c in 0..a.mean.len() {
        assert!(
            close(a.mean[c], b.mean[c]),
            "mean {c}: {} {}",
            a.mean[c],
            b.mean[c]
        );
        for (what, va, vb) in [("om", &a.om, &b.om), ("m2", &a.m2, &b.m2)] {
            let (p, q) = (va[c] * a.scale, vb[c] * b.scale);
            assert!(close(p, q), "{what} {c}: {p} {q}");
        }
    }
}

/// After the refit the target's scale is the MAD of the rows' deviations
/// from its refit location, and each cell's location is Huber's: the root of
/// the clipped deviations' weighted sum at that scale's cut.
#[test]
fn the_refit_cells_solve_hubers_equation_at_the_targets_scale() {
    let rows = spiked(200);
    let lam: f64 = 0.99;
    let b = refitted(&rows, lam);
    let v: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| r.2 * lam.powi((rows.len() - 1 - i) as i32))
        .collect();
    let sc = b.scales.as_deref().unwrap();
    let m = sc.m[0];
    let mut dev: Vec<(f64, f64)> = rows
        .iter()
        .zip(&v)
        .map(|(r, &v)| ((r.1 - m).abs(), v))
        .collect();
    dev.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = dev.iter().map(|d| d.1).sum::<f64>() / 2.0;
    let mut acc = 0.0;
    let median = dev
        .iter()
        .find(|d| {
            acc += d.1;
            acc >= half
        })
        .unwrap()
        .0;
    let exact = median / 0.674_489_750_196_081_7;
    let s = crate::robust::mad_scale(&sc.mad[0]).expect("the refit's sketch");
    assert!((s - exact).abs() < 0.05 * exact, "{s} {exact}");
    let cut = s;
    for (c, bin) in [0, 1].into_iter().enumerate() {
        let loc = b.mean[bin];
        let (mut sum, mut total) = (0.0, 0.0);
        for (r, &v) in rows.iter().zip(&v) {
            if usize::from(r.0 >= 0.0) == c {
                sum += v * (r.1 - loc).clamp(-cut, cut);
                total += v;
            }
        }
        assert!(sum.abs() < 1e-9 * total * cut, "bin {c}: {sum} at {loc}");
    }
}

/// The default warm-up is the fewest rows `n` that hold every quantile
/// edge's rank error within a quarter bin, `32n >= 125 bins^2`, and never
/// fewer than the bins.
#[test]
fn the_default_warm_up_is_the_fewest_rows_for_a_quarter_bin() {
    for bins in [1usize, 2, 3, 4, 5, 16, 64] {
        let fewest = (1..).find(|n| 32 * n >= 125 * bins * bins).unwrap();
        assert_eq!(default_bin_warm_rows(bins), fewest.max(bins), "{bins}");
    }
    assert_eq!(default_bin_warm_rows(4), 63);
    assert_eq!(default_bin_warm_rows(16), 1_000);
}

/// A warm-up capped by a budget is the rows that fit in it, never fewer than
/// the bins, and the default where no budget binds.
#[test]
fn a_capped_warm_up_is_the_rows_that_fit_the_budget() {
    let (p, t) = (3, 2);
    let row = hold_bytes(1, p, t) as u64;
    let capped = |cap| default_bin_warm_rows_capped(4, p, t, cap);
    assert_eq!(capped(None), 63);
    assert_eq!(capped(Some(u64::MAX)), 63);
    assert_eq!(capped(Some(10 * row)), 10);
    assert_eq!(capped(Some(11 * row - 1)), 10);
    assert_eq!(capped(Some(2 * row)), 4);
    assert_eq!(capped(Some(0)), 4);
}

fn cfg() -> BinCfg {
    BinCfg {
        n_bins: 4,
        edges: None,
        rule: BinRule::Quantile,
        warm_rows: 8,
        stat: BinStat::Huber { delta: 1.0 },
        refit_rows: 0,
        budget_mib: None,
        warm_clock: None,
        refit_clock: None,
        mad_anchor: false,
    }
}

/// A refit is asked for by a count of rows or by a span, and rows are
/// checked as they come when either the warm-up or the refit is over a span.
#[test]
fn refits_and_spans_read_the_count_and_the_span() {
    for (rows, refit_clock, warm_clock) in [
        (0, None, None),
        (1, None, None),
        (0, Some(1.0), None),
        (1, Some(1.0), None),
        (0, None, Some(1.0)),
    ] {
        let c = BinCfg {
            refit_rows: rows,
            refit_clock,
            warm_clock,
            ..cfg()
        };
        let case = (rows, refit_clock, warm_clock);
        assert_eq!(c.refits(), rows > 0 || refit_clock.is_some(), "{case:?}");
        assert_eq!(
            c.spans(),
            refit_clock.is_some() || warm_clock.is_some(),
            "{case:?}"
        );
    }
}

/// A span is finite and above 0 and takes the place of its count of rows:
/// with the count at 0 it is accepted, and with both it is refused by name.
#[test]
fn a_span_takes_the_place_of_its_row_count() {
    let warm = |rows, d| BinCfg {
        warm_rows: rows,
        warm_clock: Some(d),
        ..cfg()
    };
    let refit = |rows, d| BinCfg {
        refit_rows: rows,
        refit_clock: Some(d),
        ..cfg()
    };
    assert!(warm(0, 5.0).validate(1, 1).is_ok());
    assert!(refit(0, 5.0).validate(1, 1).is_ok());
    let err = warm(8, 5.0).validate(1, 1).unwrap_err();
    assert!(
        err.contains("bin_warm_span and bin_warm_rows both say"),
        "{err}"
    );
    let err = refit(8, 5.0).validate(1, 1).unwrap_err();
    assert!(
        err.contains("bin_refit_span and bin_refit_rows both say"),
        "{err}"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = warm(0, bad).validate(1, 1).unwrap_err();
        assert!(
            err.contains("bin_warm_span must be finite and above 0"),
            "{bad} {err}"
        );
        let err = refit(0, bad).validate(1, 1).unwrap_err();
        assert!(
            err.contains("bin_refit_span must be finite and above 0"),
            "{bad} {err}"
        );
    }
}

/// The warm-up must hold at least as many rows as there are bins.
#[test]
fn a_warm_up_holds_at_least_the_bins() {
    let with = |warm_rows| BinCfg { warm_rows, ..cfg() };
    assert!(with(4).validate(1, 1).is_ok());
    for rows in [3, 1, 0] {
        let err = with(rows).validate(1, 1).unwrap_err();
        assert!(
            err.contains("bin_warm_rows must be at least bins"),
            "{rows} {err}"
        );
    }
}

/// A budget that is not above 0 is refused once for learned edges too: the
/// hold and the histogram are not then measured against it.
#[test]
fn a_bad_budget_on_learned_edges_is_refused_once() {
    for bad in [0.0, -1.0] {
        let c = BinCfg {
            budget_mib: Some(bad),
            ..cfg()
        };
        assert_eq!(
            c.validate(2, 1).unwrap_err(),
            format!(
                "marginal: bin_budget must be above 0 MiB, but it is {bad}. Set bin_budget to a \
                 positive number of MiB, or to inf for no limit."
            )
        );
    }
}
