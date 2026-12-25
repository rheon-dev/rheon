//! The clip of a feature's values (`split.rs`): the pooled mean and spread
//! held to their definitions over the rows, the span of a feature's nonzero
//! values to its own, and each fast path to taking the exact clamp only past
//! the span's edge.

use super::observer::{GaussianObs, NzObs};
use super::split::{self, PooledClipPlan, clip_span_sd};
use super::switches;

/// Each class's observer and `W2` from its rows `(x, w)`.
fn observed(rows: &[Vec<(f64, f64)>]) -> (Vec<GaussianObs>, Vec<f64>) {
    rows.iter()
        .map(|rows| {
            let mut o = GaussianObs::default();
            rows.iter().for_each(|&(x, w)| o.update(x, w));
            (o, rows.iter().map(|r| r.1 * r.1).sum::<f64>())
        })
        .unzip()
}

/// The weight, mean and sum of squared deviations of rows `(x, w)`.
fn moments(rows: &[(f64, f64)]) -> (f64, f64, f64) {
    let w: f64 = rows.iter().map(|r| r.1).sum();
    let mean = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w;
    let s = rows.iter().map(|r| r.1 * (r.0 - mean).powi(2)).sum();
    (w, mean, s)
}

fn close(got: f64, want: f64) {
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
}

/// The pooled span is over all the classes' rows: their mean, the
/// reliability-weights variance `S / (W - W2 / W)`, and a value past
/// `span_sd` of those deviations held to the edge, at each side.
#[test]
fn the_pooled_span_is_the_rows_mean_and_spread() {
    let rows = [
        vec![(1.0, 1.0), (3.0, 2.0), (4.0, 0.5)],
        vec![(10.0, 1.5), (12.0, 1.0)],
        vec![],
    ];
    let (obs, w2) = observed(&rows);
    let w2: f64 = w2.iter().sum();
    let (w, mean, s) = moments(&rows.concat());
    let sd = (s / (w - w2 / w)).sqrt();
    let (got_mean, got_sd) = split::pooled_mean_sd(&obs, w2).expect("two classes");
    close(got_mean, mean);
    close(got_sd, sd);
    let clip = |x: f64| split::clip_to_pooled_span(&obs, w2, 3.0, x);
    close(clip(1e3), mean + 3.0 * sd);
    close(clip(-1e3), mean - 3.0 * sd);
    for x in [mean, mean + 2.99 * sd, mean - 2.99 * sd] {
        assert_eq!(clip(x), x);
    }
}

/// The nonzero statistics of classes whose rows `(x, w)` include zeros, with
/// each class's full observer and `W2`.
fn nonzero(rows: &[Vec<(f64, f64)>]) -> (Vec<NzObs>, Vec<GaussianObs>, Vec<f64>) {
    let (obs, w2) = observed(rows);
    let nz = rows
        .iter()
        .map(|rows| {
            let kept: Vec<_> = rows.iter().copied().filter(|r| r.0 != 0.0).collect();
            let (n, mean, s) = if kept.is_empty() {
                (0.0, 0.0, 0.0)
            } else {
                moments(&kept)
            };
            NzObs { n, mean, s }
        })
        .collect();
    (nz, obs, w2)
}

/// A nonzero value past the span is held to its edge, the span being that of
/// the nonzero rows alone, each at its class's mean row weight `W2 / W`: a
/// class of nonzero rows, one that mixes zeros in, one of zeros and one with
/// no row, at weights other than 1.
#[test]
fn the_nonzero_span_reads_the_nonzero_rows_at_their_mean_weight() {
    let plain: Vec<(f64, f64)> = (0..14)
        .map(|i| (2.0 + 0.1 * f64::from(i), 0.5 + 0.25 * f64::from(i % 3)))
        .collect();
    let mixed: Vec<(f64, f64)> = (0..30)
        .map(|i| {
            let x = if i % 3 == 0 {
                0.0
            } else {
                1.0 + 0.2 * f64::from(i)
            };
            (x, 0.25 + 0.5 * f64::from(i % 4))
        })
        .collect();
    let rows = [plain, mixed, vec![(0.0, 2.0), (0.0, 3.0)], vec![]];
    let (nz, obs, w2) = nonzero(&rows);
    let kept: Vec<_> = rows.concat().into_iter().filter(|r| r.0 != 0.0).collect();
    let (w, mean, s) = moments(&kept);
    let w2_nz: f64 = rows
        .iter()
        .filter(|class| !class.is_empty())
        .map(|class| {
            let total: f64 = class.iter().map(|r| r.1).sum();
            let squared: f64 = class.iter().map(|r| r.1 * r.1).sum();
            let held: f64 = class.iter().filter(|r| r.0 != 0.0).map(|r| r.1).sum();
            held * squared / total
        })
        .sum();
    let n = w * w / w2_nz;
    assert!((15.0..40.0).contains(&n), "a span that moves with n: {n}");
    let half = clip_span_sd(n).unwrap() * (s / (w - w2_nz / w)).sqrt();
    let clip = |x: f64| split::clip_to_nonzero_span(&nz, &obs, &w2, x);
    close(clip(1e3), mean + half);
    close(clip(-1e3), mean - half);
    for x in [mean, mean + 0.999 * half, mean - 0.999 * half] {
        assert_eq!(clip(x), x);
    }
}

/// With nonzero values in one class there is nothing to hold a value to,
/// however many classes of zeros or without a row stand beside it.
#[test]
fn one_class_of_nonzero_values_holds_nothing() {
    let rows = [
        (1..30).map(|i| (f64::from(i), 1.0)).collect(),
        vec![(0.0, 1.0); 4],
        vec![],
    ];
    let (nz, obs, w2) = nonzero(&rows);
    for x in [-1e6, 1e6] {
        assert_eq!(split::clip_to_nonzero_span(&nz, &obs, &w2, x), x);
    }
}

/// Two classes of `w / 2` rows of weight 1 each, whose nonzero values pool to
/// the weight `w`, the mean `mean` and the sum of squares `s`.
fn two(w: f64, mean: f64, s: f64) -> (Vec<NzObs>, Vec<GaussianObs>, Vec<f64>) {
    let n = w / 2.0;
    let z = NzObs {
        n,
        mean,
        s: s / 2.0,
    };
    let o = GaussianObs {
        n,
        ..GaussianObs::default()
    };
    (vec![z; 2], vec![o; 2], vec![n; 2])
}

/// A nonzero value less than `CLIP_SPAN_SD` roots of `s / w` from the mean is
/// kept without the exact clamp; one at that distance or past it takes it, as
/// does any where `s / w` is too small a number to place the edge.
#[test]
fn a_nonzero_value_takes_the_exact_clamp_only_past_the_short_cut() {
    let taken = || switches::NZ_CLAMPS.with(std::cell::Cell::get);
    let cases = [
        (16.0, 0.0, 16.0),
        (16.0, 3.0, 4.0),
        (100.0, -5.0, 1e6),
        (100.0, 2.0, 1e-4),
        (2e-99, 0.0, 1e-260),
    ];
    for (w, mean, s) in cases {
        let (nz, obs, w2) = two(w, mean, s);
        let root = (s / w).sqrt();
        for away in [-3.9, -1.0, 0.0, 1.0, 3.9] {
            let (x, was) = (mean + away * root, taken());
            assert_eq!(split::clip_to_nonzero_span(&nz, &obs, &w2, x), x);
            assert_eq!(taken(), was, "{w} {mean} {s}: {away}");
        }
        for away in [-4.5, 4.5, 1e3] {
            let was = taken();
            split::clip_to_nonzero_span(&nz, &obs, &w2, mean + away * root);
            assert_eq!(taken(), was + 1, "{w} {mean} {s}: {away}");
        }
    }
    // Four roots exactly (`s / w = 1`), and a mean square of a subnormal
    // number's few bits at the mean itself.
    for (w, s, x) in [(16.0, 16.0, 4.0), (1e12, 100.0 * f64::MIN_POSITIVE, 0.0)] {
        let (nz, obs, w2) = two(w, 0.0, s);
        let was = taken();
        assert_eq!(split::clip_to_nonzero_span(&nz, &obs, &w2, x), x);
        assert_eq!(taken(), was + 1, "{w} {s:e}");
    }
}

/// A row's clip plan keeps a value inside the pooled span without the exact
/// clamp and takes it for one outside, whatever the spread of the feature.
#[test]
fn a_clip_plan_keeps_what_is_inside_the_span_at_any_spread() {
    let cold = || switches::COLD_CLIPS.with(std::cell::Cell::get);
    for (classes, mean, spread) in [2, 3]
        .into_iter()
        .flat_map(|c| [(c, 0.0, 0.01), (c, -7.0, 1.0), (c, 3.0, 100.0)])
    {
        let rows: Vec<Vec<(f64, f64)>> = (0..classes)
            .map(|c| {
                let shift = 0.2 * spread * f64::from(c);
                vec![
                    (mean + shift - spread, 1.0),
                    (mean + shift + spread, 1.0),
                    (mean + shift, 2.0),
                ]
            })
            .collect();
        let (obs, w2) = observed(&rows);
        let w2: f64 = w2.iter().sum();
        let (w, centre, s) = moments(&rows.concat());
        let half = 4.0 * (s / (w - w2 / w)).sqrt();
        let plan = PooledClipPlan::prepare(&obs, w2, 4.0).expect("a plan");
        for side in [-1.0, 1.0] {
            let (inside, was) = (centre + side * 0.99 * half, cold());
            assert_eq!(plan.clip(&obs, inside), inside);
            assert_eq!(cold(), was, "{classes} {spread}: inside");
            close(
                plan.clip(&obs, centre + side * 1.01 * half),
                centre + side * half,
            );
            assert_eq!(cold(), was + 1, "{classes} {spread}: outside");
        }
    }
}
