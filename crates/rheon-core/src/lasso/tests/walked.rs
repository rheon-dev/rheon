//! A windowed first penalty, walked to from where every slope vanishes.

use super::*;

/// Under a window a first penalty is walked to from where every slope
/// vanishes, so a lone one is to the bit the last of a path through the
/// same points and any number above them, where the slopes are all 0.
/// A window of `w` serves a fit of `w - 1` rows: of fewer than the features,
/// of as many and of more, and slopes held positive.
#[test]
fn a_lone_penalty_is_the_end_of_the_path_down_to_it() {
    let k = 12;
    let mut way = vec![0.01];
    while *way.last().unwrap() < 100.0 {
        way.push(3.0 * way.last().unwrap());
    }
    way.reverse();
    for (window, positive) in [(8.0, false), (13.0, false), (20.0, false), (8.0, true)] {
        let of = |path: Vec<f64>| {
            let mut c = cfg(k, 1, path);
            c.window = Some(window);
            c.min_weight = 0.0;
            c.positive = positive;
            c.max_iter = 100;
            c.tol = 1e-10;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 21u64;
            (0..60)
                .map(|i| {
                    let f = lcg(&mut s);
                    let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                    let y = x[0] - x[1] + 0.5 * x[2] + 0.5 * lcg(&mut s);
                    m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                    m.coefficients().map(|c| c[0].last().unwrap().clone())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(of(vec![0.01]), of(way.clone()), "{window}, {positive}");
    }
}

/// At the default `max_iter` a lone small penalty is near its optimum,
/// the fit of 30,000 sweeps, on either side of the row the window's Gram
/// comes to tell the 20 features apart. Swept from 0 the four windows
/// under it stood 0.50, 0.27, 0.20 and 0.18 from theirs, on noise of a
/// standard deviation of 0.14.
#[test]
fn a_lone_penalty_does_not_jump_as_the_window_passes_the_feature_count() {
    let k = 20;
    for (window, most) in [
        (12.0, 0.25),
        (18.0, 0.12),
        (20.0, 0.1),
        (21.0, 0.08),
        (22.0, 1e-9),
        (30.0, 1e-9),
    ] {
        let of = |max_iter: u32| {
            let mut c = cfg(k, 1, vec![0.01]);
            c.window = Some(window);
            c.min_weight = 0.0;
            c.max_iter = max_iter;
            c.tol = 1e-10;
            let mut m = Lasso::new(c).unwrap();
            let mut s = 11u64;
            let mut preds = Vec::new();
            for i in 0..200 {
                let f = lcg(&mut s);
                let x: Vec<f64> = (0..k).map(|_| 0.8 * f + 0.6 * lcg(&mut s)).collect();
                let y: f64 = (0..k).map(|j| (1.0 - j as f64 / 9.5) * x[j]).sum();
                if let Some(c) = m.coefficients().filter(|_| i >= 60) {
                    let b = &c[0][0];
                    preds.push(b[0] + (0..k).map(|j| x[j] * b[j + 1]).sum::<f64>());
                }
                let y = y + 0.5 * lcg(&mut s);
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            preds
        };
        let (near, optimum) = (of(100), of(30_000));
        let gap = near.iter().zip(&optimum).map(|(a, b)| (a - b).powi(2));
        let gap = (gap.sum::<f64>() / near.len() as f64).sqrt();
        assert!(gap < most, "window {window}: {gap}");
    }
}
