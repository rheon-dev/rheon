//! What each sum of a segment is for: the point-mass mean against the
//! weighted mean of its rows, the joins of segments where one side has no
//! mass, and a moments term planned beside another operator.

use polars::prelude::*;
use rheon_core::{ClockCfg, OnClockReset};

use super::acc::Acc;
use super::*;
use crate::{WindowsConfig, WindowsRun};

const NAN: f64 = f64::NAN;

/// One operator a row of `ops` over one kernel, each row `(stamp, value)`
/// (NaN for a null) pushed, drained and finished: each operator's outputs.
fn point_means(
    direction: Direction,
    window: Option<f64>,
    closed: Closed,
    least: &[u32],
    rows: &[(f64, f64)],
) -> Vec<Vec<f64>> {
    let kernel = KernelDef {
        ties: Ties::Instant,
        direction,
        half_life: 3.0,
        window_size: window,
        window_ns: None,
        closed,
        since: None,
    };
    let ops = least
        .iter()
        .map(|&min_samples| OpDef {
            kernel: 0,
            stat: Stat::PointMean,
            input: 0,
            min_samples,
            partial: Partial::Keep,
            bias: false,
            quantile: None,
            max_state_bytes: None,
            interpolation: None,
            rank_method: None,
            quantile_center: QuantileCenter::default(),
        })
        .collect();
    let clock = ClockCfg {
        gap_cap: 1e9,
        on_clock_reset: OnClockReset::Error,
        session_gap: None,
        min_backwards_jump: 0.0,
    };
    let mut core = Windows::new(vec![kernel], ops, clock).unwrap();
    let mut out = vec![Vec::new(); least.len()];
    for &(t, x) in rows {
        let group = core.group(None);
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[x],
            accept: true,
            lists: &[],
        })
        .unwrap();
        for (o, col) in core.drain().values.into_iter().enumerate() {
            out[o].extend(col);
        }
    }
    for (o, col) in core.finish().values.into_iter().enumerate() {
        out[o].extend(col);
    }
    out
}

/// `Σ 2^(-age/3) x / Σ 2^(-age/3)` over the valued rows `j` that `held`
/// takes, with `age` its distance from row `i`; none below `least` of them.
fn weighted_mean(rows: &[(f64, f64)], i: usize, least: u32, held: impl Fn(usize) -> bool) -> f64 {
    let (mut sum, mut weight, mut n) = (0.0, 0.0, 0);
    for (j, &(t, x)) in rows.iter().enumerate() {
        if held(j) && !x.is_nan() {
            let w = 2f64.powf(-(t - rows[i].0).abs() / 3.0);
            sum += w * x;
            weight += w;
            n += 1;
        }
    }
    if n < least { NAN } else { sum / weight }
}

fn same(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_nan() && w.is_nan() || (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{what}, row {i}: {g} against {w}"
        );
    }
}

/// Rows at whole stamps, with gaps, null values among them.
fn stream() -> Vec<(f64, f64)> {
    [0, 1, 2, 4, 5, 8, 9, 13, 14, 15, 19, 20, 24, 25, 26, 30]
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            let x = if i % 6 == 4 {
                NAN
            } else {
                ((i * 37 % 11) as f64) - 3.5
            };
            (f64::from(t), x)
        })
        .collect()
}

/// The point-mass mean (`adjust=True`) looking back is the weighted mean of
/// the rows up to and at the row, from as many valued rows as asked for.
#[test]
fn a_point_mean_looking_back_is_the_weighted_mean_of_the_rows_so_far() {
    let rows = stream();
    let out = point_means(Direction::Backward, None, Closed::Right, &[1, 3], &rows);
    for (o, least) in [(0, 1), (1, 3)] {
        let want: Vec<f64> = (0..rows.len())
            .map(|i| weighted_mean(&rows, i, least, |j| j <= i))
            .collect();
        same(&out[o], &want, &format!("least {least}"));
    }
}

/// Looking ahead it is the weighted mean of the rows within the window of the
/// row, its near and far edges each in or out as `closed` says. A row with a
/// null past every window closes them all.
#[test]
fn a_point_mean_looking_ahead_is_the_weighted_mean_of_the_rows_in_the_window() {
    let mut rows = stream();
    let valued = rows.len();
    rows.push((1000.0, NAN));
    for closed in [Closed::Left, Closed::Right, Closed::Both] {
        let near = matches!(closed, Closed::Left | Closed::Both);
        let far = matches!(closed, Closed::Right | Closed::Both);
        let out = point_means(Direction::Forward, Some(4.0), closed, &[1, 2, 3], &rows);
        for (o, least) in [(0, 1), (1, 2), (2, 3)] {
            let want: Vec<f64> = (0..valued)
                .map(|i| {
                    weighted_mean(&rows, i, least, |j| {
                        let ahead = rows[j].0 - rows[i].0;
                        (ahead > 0.0 || ahead == 0.0 && near && j >= i)
                            && (ahead < 4.0 || ahead == 4.0 && far)
                    })
                })
                .collect();
            same(
                &out[o][..valued],
                &want,
                &format!("{closed:?}, least {least}"),
            );
        }
    }
}

/// A variance segment with no mass joined to one with rows adds its row
/// count and its sums of squares and of pairs, from either side: where one
/// side's `V1` is 0, `M2 = M2_a + M2_b` and `e = e_a + e_b`, and the mean and
/// mass are the other side's.
#[test]
fn a_variance_segment_of_no_mass_adds_its_counts_and_squares() {
    let gone = Acc {
        s: 4.0,
        w: 0.0,
        n: 2.0,
        lo: 0.0,
        q: 3.0,
        e: 0.5,
    };
    let kept = Acc {
        s: 9.0,
        w: 1.5,
        n: 1.0,
        lo: 0.0,
        q: 7.0,
        e: 2.0,
    };
    for (got, from) in [
        (gone.plus(kept, true), "after"),
        (kept.plus(gone, true), "before"),
    ] {
        assert_eq!(
            (got.s, got.w, got.n, got.q, got.e),
            (9.0, 1.5, 3.0, 10.0, 2.5),
            "{from}"
        );
    }
}

/// A point-mass mean's rows of no weight still count toward its rows.
#[test]
fn a_point_mean_of_no_weight_still_counts_its_rows() {
    let gone = Acc {
        s: 4.0,
        w: 0.0,
        n: 2.0,
        ..Acc::default()
    };
    let kept = Acc {
        s: 9.0,
        w: 1.5,
        n: 1.0,
        ..Acc::default()
    };
    let got = gone.plus_point(kept);
    assert_eq!((got.s, got.w, got.n), (9.0, 1.5, 3.0));
}

/// A moments term after another operator is that term, not the first
/// operator: the biased second central moment of `x`, each row weighted by
/// `2^(-age/4)` integrated over the row clock its value is held for (the
/// first row's from before the stream), so `2^(-i/4)` for row 0 at row `i`
/// and `(1 - 2^(-1/4)) 2^(-(i - j)/4)` for row `j` after it.
#[test]
fn a_moments_term_planned_after_a_mean_reads_its_own_input() {
    let config: WindowsConfig = serde_json::from_str(
        r#"{"formulas": [
            {"name": "mean", "tree": ["ewm_mean", ["col", "y"], {"half_life": 4.0}]},
            {"name": "m2", "tree": ["ewm_moments", ["legs", ["col", "x"]],
                {"bias": true, "closed": "right", "half_life": 4.0, "kind": "central",
                 "lags": [0.0], "powers": [2], "ties": "instant"}]}
        ]}"#,
    )
    .unwrap();
    let x = [2.0, -1.0, 5.0, 3.0, 0.5, 4.0, -2.0, 1.0];
    let y: Vec<f64> = x.iter().map(|v| 100.0 - v).collect();
    let df = df!("x" => x, "y" => y).unwrap();
    let mut run = WindowsRun::new(config, df.schema()).unwrap();
    let mut out = run.feed(&df, None).unwrap();
    out.vstack_mut(&run.finish().unwrap()).unwrap();
    let got: Vec<f64> = out
        .column("m2")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| v.unwrap_or(NAN))
        .collect();
    let want: Vec<f64> = (0..x.len())
        .map(|i| {
            let w: Vec<f64> = (0..=i)
                .map(|j| {
                    let held = if j == 0 { 1.0 } else { 1.0 - 2f64.powf(-0.25) };
                    held * 2f64.powf(-((i - j) as f64) / 4.0)
                })
                .collect();
            let total: f64 = w.iter().sum();
            let mean = w.iter().zip(&x).map(|(w, x)| w * x).sum::<f64>() / total;
            w.iter()
                .zip(&x)
                .map(|(w, x)| w * (x - mean).powi(2))
                .sum::<f64>()
                / total
        })
        .collect();
    same(&got, &want, "m2");
}
