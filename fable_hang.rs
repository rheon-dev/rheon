//! Reviewer's check (untracked): does ew_class return on a class next to constant beside a wild value?
use rheon_core::{Covariance, Decay, EwClass, EwClassCfg, OnlineModel};
use std::sync::mpsc;
use std::time::Duration;

fn case(covariance: Covariance, k: usize, noise: f64, wild: f64) -> Vec<f64> {
    let mut m = EwClass::new(EwClassCfg {
        n_features: k,
        n_classes: 2,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        covariance,
        precision_prior: 0.1,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap();
    for j in [0.3, -0.7, 0.5, -0.1, 0.9, -0.4] {
        m.step(&vec![1.0 + noise * j; k], &[Some(0.0)], 1.0, 1.0);
    }
    for x in [2.0, 2.5, wild] {
        m.step(&vec![x; k], &[Some(1.0)], 1.0, 1.0);
    }
    m.step(&vec![1.0; k], &[None], 1.0, 1.0).pred.to_vec()
}

#[test]
fn returns() {
    if std::env::var("FABLE_HANG").is_err() {
        return;
    }
    let (mut hung, mut ran) = (0, 0);
    for covariance in [Covariance::Full, Covariance::Diagonal, Covariance::Shared] {
        for k in [1, 2] {
            for noise in [1e-3, 1e-7, 1e-11, 1e-14] {
                for e in 0..=300 {
                    let wild = 10f64.powf(139.0 + 0.05 * e as f64);
                    let (tx, rx) = mpsc::channel();
                    std::thread::spawn(move || {
                        let _ = tx.send(case(covariance, k, noise, wild));
                    });
                    ran += 1;
                    match rx.recv_timeout(Duration::from_secs(4)) {
                        Ok(p) => {
                            if e % 60 == 0 && k == 1 {
                                println!("{covariance:?} noise={noise:e} wild={wild:e}: {p:?}");
                            }
                        }
                        Err(_) => {
                            hung += 1;
                            println!("NO RETURN in 4 s: {covariance:?} k={k} noise={noise:e} wild={wild:e}");
                            if hung >= 3 {
                                println!("ran {ran}, stopped at 3");
                                std::process::exit(3);
                            }
                        }
                    }
                }
            }
        }
    }
    println!("ran {ran}, no return in {hung}");
    if hung > 0 {
        std::process::exit(3);
    }
}

/// predictive.rs's centre_scale at 9ef0a7002, copied verbatim (it is private).
fn centre_scale(n: f64, t: f64) -> f64 {
    const PRIOR_NU: f64 = 3.0;
    let shift = (n - 1.0) / PRIOR_NU;
    let scatter = (n / PRIOR_NU * t).min(f64::MAX);
    let level = scatter.ln() + shift;
    let mut v = if level > 1.0 {
        level - level.ln()
    } else {
        let w = level.exp();
        w / (1.0 + w)
    };
    while v > 0.0 {
        let step = (level - v - v.ln()) / (v + 1.0);
        if step <= 0.0 {
            break;
        }
        let left = step * step / (2.0 * (v + 1.0));
        v += v * step;
        if left < 0.5 * f64::EPSILON {
            break;
        }
    }
    if v > 0.0 { scatter / v } else { (-shift).exp() }
}

#[test]
fn the_copy_returns() {
    if std::env::var("FABLE_HANG").is_err() {
        return;
    }
    for (n, t) in [(1.5, 1e-200), (1.0001, 1e-320), (2.0, 5e-324), (3.0, 1e-320), (6.0, 1e-318), (19.0, 3e-321)] {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(centre_scale(n, t));
        });
        match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(v) => println!("n={n} t={t:e}: {v}"),
            Err(_) => println!("n={n} t={t:e}: NO RETURN in 3 s"),
        }
    }
    std::process::exit(0);
}

/// The same steps with a cap, to count the inputs that would not return.
fn capped(n: f64, t: f64) -> bool {
    let shift = (n - 1.0) / 3.0;
    let scatter = (n / 3.0 * t).min(f64::MAX);
    let level = scatter.ln() + shift;
    let mut v = if level > 1.0 { level - level.ln() } else { let w = level.exp(); w / (1.0 + w) };
    let mut steps = 0;
    while v > 0.0 {
        let step = (level - v - v.ln()) / (v + 1.0);
        if step <= 0.0 { break; }
        let left = step * step / (2.0 * (v + 1.0));
        v += v * step;
        if left < 0.5 * f64::EPSILON { break; }
        steps += 1;
        if steps > 100_000 { return false; }
    }
    true
}

#[test]
fn count_the_inputs_that_do_not_return() {
    for n in [1.0, 1.2, 2.0, 6.0, 19.0, 40.0, 58.0] {
        let (mut bad, mut all, mut lo, mut hi) = (0, 0, f64::MAX, 0.0_f64);
        for e in 0..2400 {
            let t = 10f64.powf(-324.0 + 0.01 * e as f64);
            if t > 0.0 {
                all += 1;
                if !capped(n, t) { bad += 1; lo = lo.min(t); hi = hi.max(t); }
            }
        }
        println!("n={n}: no return at {bad} of {all} sizes from 1e-324 to 1e-300, in [{lo:e}, {hi:e}]");
    }
}

#[test]
fn what_the_classes_hold() {
    for (noise, wild) in [(1e-3, 1e2), (1e-3, 1e60), (1e-3, 1e100), (1e-3, 1e120), (1e-3, 1e140), (1e-11, 1e149)] {
        let k = 1;
        let mut m = EwClass::new(EwClassCfg {
            n_features: k, n_classes: 2, decay: Decay::Halflife(f64::INFINITY), min_weight: 0.0,
            covariance: Covariance::Full, precision_prior: 0.1, window: None, window_every: None,
            max_rows_between_snapshots: None, shrinkage: None,
        }).unwrap();
        for j in [0.3, -0.7, 0.5, -0.1, 0.9, -0.4] { m.step(&vec![1.0 + noise * j; k], &[Some(0.0)], 1.0, 1.0); }
        for x in [2.0, 2.5, wild] { m.step(&vec![x; k], &[Some(1.0)], 1.0, 1.0); }
        let p = m.step(&vec![1.0; k], &[None], 1.0, 1.0).pred.to_vec();
        println!("{p:?}");
        let (a, b) = (m.class_cov(0).unwrap(), m.class_cov(1).unwrap());
        let v = 6.0 / 9.0 * a.var(0) + 3.0 / 9.0 * b.var(0);
        println!("noise={noise:e} wild={wild:e}: var0 {:e} var1 {:e} kish {:?} t0 {:e} returns {}", a.var(0), b.var(0), a.n_kish(), a.var(0) / v, capped(6.0, a.var(0) / v));
    }
}

fn tiny_case(covariance: Covariance, k: usize, noise: f64, wild: f64) -> Vec<f64> {
    let mut m = EwClass::new(EwClassCfg {
        n_features: k, n_classes: 2, decay: Decay::Halflife(f64::INFINITY), min_weight: 0.0,
        covariance, precision_prior: 0.1, window: None, window_every: None,
        max_rows_between_snapshots: None, shrinkage: None,
    }).unwrap();
    for j in [0.3, -0.7, 0.5, -0.1, 0.9, -0.4] { m.step(&vec![noise * j; k], &[Some(0.0)], 1.0, 1.0); }
    for x in [2.0, 2.5, wild] { m.step(&vec![x; k], &[Some(1.0)], 1.0, 1.0); }
    m.step(&vec![0.0; k], &[None], 1.0, 1.0).pred.to_vec()
}

#[test]
fn a_class_in_tiny_units_beside_a_wild_value() {
    if std::env::var("FABLE_HANG").is_err() { return; }
    let (mut hung, mut ran) = (0, 0);
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for k in [1, 3] {
            for wild in [1e60, 1e100] {
                for e in 0..=80 {
                    let noise = 10f64.powf(-164.0 + 0.1 * e as f64) * wild;
                    let (tx, rx) = mpsc::channel();
                    std::thread::spawn(move || { let _ = tx.send(tiny_case(covariance, k, noise, wild)); });
                    ran += 1;
                    if rx.recv_timeout(Duration::from_secs(3)).is_err() {
                        hung += 1;
                        println!("NO RETURN in 3 s: {covariance:?} k={k} class 0 in units of {noise:e}, wild={wild:e}");
                        if hung >= 4 { println!("ran {ran}, stopped at 4"); std::process::exit(3); }
                    }
                }
            }
        }
    }
    println!("ran {ran}, no return in {hung}");
    std::process::exit(if hung > 0 { 3 } else { 0 });
}
