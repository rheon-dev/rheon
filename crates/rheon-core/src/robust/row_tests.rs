//! One row's update, and a replay of the rows a refit holds: the Huber weight
//! of a residual, down-weighting nothing where there is no prediction, and the
//! sums a replay leaves, against their definitions.

use super::refit_tests::adaptive;
use super::*;
use crate::huber_refit::Rows;

fn weight_of(u: RowUpdate) -> f64 {
    match u {
        RowUpdate::Fit { w, .. } => w,
        RowUpdate::Nudge { .. } => panic!("a nudge"),
    }
}

/// No prediction is no residual: the row is down-weighted by nothing.
#[test]
fn a_row_without_a_prediction_has_its_whole_weight() {
    for norm in [crate::HuberNorm::Huber, crate::HuberNorm::Tukey] {
        let mut cfg = adaptive(RobustLoss::Huber { delta: 1.345 }).cfg().clone();
        cfg.norm = norm;
        let m = Robust::new(cfg).unwrap();
        for pred in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let w = weight_of(m.row_update(1.0, pred, Some(1.0), 0.75, None));
            assert_eq!(w, 0.75, "{norm:?} {pred}");
        }
    }
}

/// Under a redescending norm the row weighs `w ψ(a/s)/(a/s)` of its residual
/// `a`, in units of the scale: Tukey's `(1 - (a/(s δ))²)²`.
#[test]
fn a_redescending_norm_weighs_the_residual_over_the_scale() {
    let delta = 4.0;
    let mut cfg = adaptive(RobustLoss::Huber { delta }).cfg().clone();
    cfg.norm = crate::HuberNorm::Tukey;
    let m = Robust::new(cfg).unwrap();
    for (a, s) in [(1.0, 0.5), (3.0, 2.0), (-2.0, 1.5), (0.5, 0.25)] {
        let t: f64 = a / (s * delta);
        let want = 2.0 * (1.0 - t * t) * (1.0 - t * t);
        let got = weight_of(m.row_update(10.0 + a, 10.0, Some(s), 2.0, None));
        assert!((got - want).abs() < 1e-14, "a {a} s {s}: {got} for {want}");
    }
}

/// A replay's sums are the rows in order, each decayed to the last: a fit row
/// adds its weight and target, a nudge row adds `nudge` and `nudge · z`, a row
/// that teaches nothing only ages the sums; the band's weight is the rows' own
/// weights of the fit rows.
#[test]
fn a_replay_holds_the_sums_of_its_rows() {
    let mut m = adaptive(RobustLoss::Quantile { tau: 0.5 });
    // Each row: x, y, raw weight, lam, lam of the scale.
    let rows_in: [[f64; 5]; 6] = [
        [0.5, 1.0, 1.0, 1.0, 1.0],
        [-1.0, 3.0, 2.0, 0.5, 0.5],
        [2.0, -1.0, 1.5, 0.8, 0.8],
        [1.0, 0.0, 1.0, 0.9, 0.9],
        [3.0, 4.0, 0.5, 0.7, 0.7],
        // A fit row of weight 0: it ages the sums and is in none of them.
        [7.0, 9.0, 5.0, 0.75, 0.75],
    ];
    let buf: Vec<f64> = rows_in.concat();
    // Two rows of age only, by 0.6, after the third learned row.
    let ages = [0.6, 0.6, 2.0, 3.0];
    let rows = Rows::new(&buf, &ages, 1);
    let updates = |i: usize| match i {
        1 => RowUpdate::Nudge { nudge: 0.25 },
        4 => RowUpdate::Nudge { nudge: -0.1 },
        5 => RowUpdate::Fit {
            w: 0.0,
            target: 100.0,
        },
        _ => RowUpdate::Fit {
            w: 3.0 + i as f64,
            target: rows_in[i][1],
        },
    };
    let mut z = vec![0.0; 2];
    m.replay_rows(0, &rows, &mut z, updates);

    // The decay of each row's contribution to the last row.
    let mut decay = [1.0_f64; 6];
    for (i, d) in decay.iter_mut().enumerate() {
        for (later, row) in rows_in.iter().enumerate().skip(i + 1) {
            *d *= row[3];
            // The run of age-only rows comes before learned row 3.
            if later == 3 {
                *d *= 0.6 * 0.6;
            }
        }
    }
    let (mut w, mut wb, mut wy, mut wz) = (0.0, 0.0, 0.0, [0.0; 2]);
    for (i, row) in rows_in.iter().enumerate() {
        if i == 1 || i == 4 || i == 5 {
            continue;
        }
        let u = (3.0 + i as f64) * decay[i];
        w += u;
        wb += row[2] * decay[i];
        wy += u * row[1];
        wz[0] += u;
        wz[1] += u * row[0];
    }
    let (p0, p) = (
        0.25 * decay[1] - 0.1 * decay[4],
        [
            0.25 * decay[1] - 0.1 * decay[4],
            0.25 * decay[1] * rows_in[1][0] - 0.1 * decay[4] * rows_in[4][0],
        ],
    );
    let mean = [wz[0] / w, wz[1] / w];
    let ybar = wy / w;
    let mut cross = [0.0; 2];
    for (i, row) in rows_in.iter().enumerate() {
        if i == 1 || i == 4 || i == 5 {
            continue;
        }
        let u = (3.0 + i as f64) * decay[i];
        for (c, zi) in cross.iter_mut().zip([1.0, row[0]]) {
            *c += u * zi * (row[1] - ybar) / w;
        }
    }
    for (i, c) in cross.iter_mut().enumerate() {
        *c += (p[i] - p0 * mean[i]) / w;
    }
    let near = |a: f64, b: f64, what: &str| assert!((a - b).abs() < 1e-12, "{what}: {a} for {b}");
    near(m.wj[0], w, "weight");
    near(m.wband[0], wb, "band weight");
    near(m.ybar[0] + m.ybar_lo[0], ybar + p0 / w, "mean target");
    near(m.cross[0][0], cross[0], "cross 0");
    near(m.cross[0][1], cross[1], "cross 1");
}
