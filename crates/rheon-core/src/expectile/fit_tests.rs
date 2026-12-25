//! The refit's loss, penalty, weighted solve and sums, each against its
//! definition written out over the rows.

use super::*;

fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= tol * y.abs().max(1.0))
}

/// Rows as `(x̃, y, v)`, `p = 3` with a leading 1.
fn rows() -> Vec<([f64; 3], f64, f64)> {
    (0..8)
        .map(|i| {
            let t = f64::from(i);
            let x = [1.0, 2.0 + (t * 0.7).sin(), -1.0 + (t * 1.3).cos()];
            (x, 0.5 * x[1] - x[2] + (t * 2.1).sin(), 0.5 + 0.25 * t)
        })
        .collect()
}

fn fit_of(rows: &[([f64; 3], f64, f64)], icpt: bool) -> Fit {
    let from = usize::from(!icpt);
    Fit {
        icpt,
        z: rows.iter().flat_map(|r| r.0[from..].to_vec()).collect(),
        y: rows.iter().map(|r| r.1).collect(),
        v: rows.iter().map(|r| r.2).collect(),
        pen: vec![0.0; 3 - from],
        ..Fit::default()
    }
}

/// The raw sums of rows at their sides' weights at `b`: `G` packed lower,
/// then `Σ c x̃ y`, `Σ c y²` and `Σ c`.
fn raw_sums(rows: &[([f64; 3], f64, f64)], b: &[f64], tau: f64) -> (Vec<f64>, Vec<f64>) {
    let p = b.len();
    let from = 3 - p;
    let mut g = vec![0.0; p * (p + 1) / 2];
    let mut h = vec![0.0; p + 2];
    for (x, y, v) in rows {
        let z = &x[from..];
        let fitted: f64 = z.iter().zip(b).map(|(a, c)| a * c).sum();
        let c = v * if y - fitted > 0.0 { tau } else { 1.0 - tau };
        for t in 0..p {
            for u in 0..=t {
                g[at(t, u)] += c * z[t] * z[u];
            }
            h[t] += c * z[t] * y;
        }
        h[p] += c * y * y;
        h[p + 1] += c;
    }
    (g, h)
}

/// The frozen rows' loss is `Σ c (y − x̃'b)²`, and the loss of a fit is the
/// rows' asymmetric squares, the frozen rows' and the penalty's.
#[test]
fn the_loss_is_the_rows_asymmetric_squares_with_the_penalty() {
    let all = rows();
    let (frozen, held) = all.split_at(3);
    let at_b = [0.3, -0.2, 0.9];
    let b = [0.1, 0.4, -0.7];
    let tau = 0.8;
    let (g, h) = raw_sums(frozen, &at_b, tau);
    let mut fit = fit_of(held, true);
    assert_eq!(fit.frozen_loss(&b), 0.0);
    fit.frozen_g = g;
    fit.frozen_c = h;
    fit.pen = vec![0.0, 2.0, 5.0];
    let square = |x: &[f64; 3], y: f64| (y - (b[0] * x[0] + b[1] * x[1] + b[2] * x[2])).powi(2);
    let side = |x: &[f64; 3], y: f64, b: &[f64; 3]| {
        if y - (b[0] * x[0] + b[1] * x[1] + b[2] * x[2]) > 0.0 {
            tau
        } else {
            1.0 - tau
        }
    };
    // The frozen rows keep the sides they were frozen at.
    let frozen_loss: f64 = frozen
        .iter()
        .map(|(x, y, v)| v * side(x, *y, &at_b) * square(x, *y))
        .sum();
    assert!((fit.frozen_loss(&b) - frozen_loss).abs() < 1e-12 * frozen_loss.max(1.0));
    let held_loss: f64 = held
        .iter()
        .map(|(x, y, v)| v * side(x, *y, &b) * square(x, *y))
        .sum();
    let want = held_loss + frozen_loss + 2.0 * 0.16 + 5.0 * 0.49;
    assert!((fit.loss(&b, 3, tau) - want).abs() < 1e-12 * want);
}

/// In raw units every slope is penalized `r Σv`, the intercept not at all,
/// and none where the weight is none or past the doubles.
#[test]
fn a_raw_penalty_is_the_ridge_times_the_weight_on_each_slope() {
    let pen = |v: [f64; 3], ridge: f64| {
        let mut fit = Fit {
            ridge,
            icpt: true,
            raw: true,
            v: v.to_vec(),
            ..Fit::default()
        };
        fit.set_penalty(3);
        fit.pen
    };
    assert_eq!(pen([1.0, 2.0, 3.0], 0.5), [0.0, 3.0, 3.0]);
    assert_eq!(pen([1.0, 2.0, 3.0], 0.0), [0.0, 0.0, 0.0]);
    assert_eq!(pen([0.0, 0.0, 0.0], 0.5), [0.0, 0.0, 0.0]);
    assert_eq!(pen([f64::INFINITY, 0.0, 0.0], 0.5), [0.0, 0.0, 0.0]);
}

/// Frozen rows stand for a row a coefficient, so a buffer that has frozen
/// all it held still has its fit.
#[test]
fn frozen_rows_alone_give_the_fit_of_their_sums() {
    let all = rows();
    let at_b = [0.3, -0.2, 0.9];
    let (g, h) = raw_sums(&all, &at_b, 0.8);
    let mut fit = fit_of(&[], true);
    fit.frozen_g = g.clone();
    fit.frozen_c = h.clone();
    let mut out = Vec::new();
    assert!(fit.wls(None, 3, 0.8, &mut out));
    // `G b = h`.
    for t in 0..3 {
        let got: f64 = (0..3)
            .map(|u| g[if t >= u { at(t, u) } else { at(u, t) }] * out[u])
            .sum();
        assert!((got - h[t]).abs() < 1e-9 * h[t].abs().max(1.0), "{t}");
    }
}

/// Where a feature far from 0 loses the raw solve its pivot, the solve about
/// the means finds the weighted least squares line.
#[test]
fn the_centred_solve_is_the_weighted_line_about_the_means() {
    let level = 1e9;
    let xs = [0.0, 1.0, 2.0, 3.0, 5.0];
    let ys = [1.0, 2.5, 5.5, 6.5, 11.5];
    let vs = [1.0, 2.0, 1.0, 0.5, 1.5];
    let mut fit = Fit {
        icpt: true,
        z: xs.iter().flat_map(|x| [1.0, level + x]).collect(),
        y: ys.to_vec(),
        v: vs.to_vec(),
        pen: vec![0.0; 2],
        ..Fit::default()
    };
    let w: f64 = vs.iter().sum();
    let mean = |a: &[f64]| a.iter().zip(&vs).map(|(a, v)| a * v).sum::<f64>() / w;
    let (mx, my) = (mean(&xs), mean(&ys));
    let sxy: f64 = (0..5).map(|i| vs[i] * (xs[i] - mx) * (ys[i] - my)).sum();
    let sxx: f64 = (0..5).map(|i| vs[i] * (xs[i] - mx).powi(2)).sum();
    let slope = sxy / sxx;
    let mut out = Vec::new();
    assert!(fit.centred_wls(None, 2, 0.5, &mut out));
    assert!((out[1] - slope).abs() < 1e-6 * slope, "{out:?} {slope}");
    let at_level = out[0] + out[1] * level;
    assert!((at_level - (my - slope * mx)).abs() < 1e-3, "{at_level}");
    let mut wls = Vec::new();
    assert!(fit.wls(None, 2, 0.5, &mut wls));
    assert!((wls[1] - slope).abs() < 1e-6 * slope, "{wls:?}");
}

/// The mean-form sums of rows at their sides' weights at `b`: with an
/// intercept the means and the co-moments about them, without one `G / S`.
fn mean_form(rows: &[([f64; 3], f64, f64)], b: &[f64], tau: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let p = b.len();
    let (g, h) = raw_sums(rows, b, tau);
    let s = h[p + 1];
    let mut mg: Vec<f64> = g.iter().map(|v| v / s).collect();
    let mut mc: Vec<f64> = h[..p].iter().map(|v| v / s).collect();
    if p == 3 {
        let m: Vec<f64> = (0..p).map(|t| mg[at(t, 0)]).collect();
        let ybar = mc[0];
        for t in 1..p {
            for u in 1..=t {
                mg[at(t, u)] -= m[t] * m[u];
            }
            mc[t] -= m[t] * ybar;
        }
        mg[0] = 1.0;
    }
    (s, mg, mc)
}

/// The sums of a try's rows at its fit's sides, held or partly frozen, are
/// the rows' mean-form sums.
#[test]
fn a_fits_sums_are_the_rows_mean_form_sums() {
    let all = rows();
    for icpt in [true, false] {
        let b = if icpt {
            vec![0.3, -0.2, 0.9]
        } else {
            vec![-0.2, 0.9]
        };
        let p = b.len();
        let tau = 0.8;
        let (s, g, c) = mean_form(&all, &b, tau);
        let whole = sums_at(&fit_of(&all, icpt), &b, p, tau);
        assert!((whole.0 - s).abs() < 1e-12, "{icpt}");
        assert!(close(&whole.1, &g, 1e-10), "{icpt}: {:?} {g:?}", whole.1);
        assert!(close(&whole.2, &c, 1e-10), "{icpt}: {:?} {c:?}", whole.2);

        let (frozen, held) = all.split_at(3);
        let mut fit = fit_of(held, icpt);
        (fit.frozen_g, fit.frozen_c) = raw_sums(frozen, &b, tau);
        let part = sums_at(&fit, &b, p, tau);
        assert!((part.0 - s).abs() < 1e-12, "{icpt}");
        assert!(close(&part.1, &g, 1e-10), "{icpt}: {:?} {g:?}", part.1);
        assert!(close(&part.2, &c, 1e-10), "{icpt}: {:?} {c:?}", part.2);

        // Rows of no weight have sums of 0, not of 0/0.
        let mut none = fit_of(&all, icpt);
        none.v.iter_mut().for_each(|v| *v = 0.0);
        let zero = sums_at(&none, &b, p, tau);
        assert_eq!(zero.0, 0.0);
        assert!(zero.1.iter().chain(&zero.2).all(|&v| v == 0.0));
        (none.frozen_g, none.frozen_c) = (vec![0.0; p * (p + 1) / 2], vec![0.0; p + 2]);
        let zero = sums_at(&none, &b, p, tau);
        assert_eq!(zero.0, 0.0);
        assert!(zero.1.iter().chain(&zero.2).all(|&v| v == 0.0));
    }
}
