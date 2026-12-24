//! `multinomial`'s serving gate against its definition, in dense algebra.

use super::tests::rows;
use super::*;
use crate::class_risk::tests::by_definition;
use crate::oracle;

/// The scores, the variance of every contrast and the part of it its classes'
/// levels have were the slopes known, each `C x C` by row, at `x`,
/// from the state: the information `H = G + P` at the fit the last step
/// read, inverted by LU, and `u v'(r H⁻¹ + (1 − r) H⁻¹PH⁻¹)v` for each.
fn contrasts(m: &Multinomial, x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let cfg = &m.cfg;
    let (kt, nc, f, k) = (cfg.kt(), cfg.n_classes, cfg.n_frame(), cfg.n_features);
    let icpt = usize::from(cfg.fit_intercept);
    let aug = |x: &[f64]| -> Vec<f64> { [&[1.0][..icpt], x].concat() };
    let scores = |beta: &[f64], x: &[f64], o: &[f64]| -> Vec<f64> {
        (0..nc)
            .map(|c| {
                let z: f64 = beta[c * kt..].iter().zip(aug(x)).map(|(b, v)| b * v).sum();
                z + o.get(c).copied().unwrap_or(0.0)
            })
            .collect()
    };
    let rows = cfg.ridge * m.unit();
    let (mean, off) = m.mean_parts();
    let at_mean = scores(&m.step_at, mean, off);
    let norm: f64 = at_mean.iter().map(|z| z.exp()).sum();
    let q: Vec<f64> = at_mean.iter().map(|z| z.exp() / norm).collect();
    let mut ridge = Vec::new();
    Multinomial::ridge_into(cfg, m.unit(), mean, &m.spread, &mut ridge);
    let xm = aug(mean);
    let mut prior = vec![0.0; f * f];
    let mut h = vec![0.0; f * f];
    for i in 0..f {
        for j in 0..f {
            let (a, e, b, g) = (i / kt, i % kt, j / kt, j % kt);
            let same = f64::from(u8::from(a == b));
            let mut p = rows * q[a + 1] * (same - q[b + 1]) * xm[e] * xm[g];
            if e == g && e >= icpt {
                p += (same - 1.0 / nc as f64) * ridge[e - icpt];
            }
            prior[i * f + j] = p;
            h[i * f + j] = p + m.info[at(i.max(j), i.min(j))];
        }
    }
    let inv = oracle::inverse(&h);
    let held: f64 = m.class_w.iter().sum();
    let (rho, u) = (m.w_d2 / held, m.class_w2 / m.w_d2);
    let (xf, o) = split(cfg, x);
    let s2 = |a: usize, b: usize| {
        let mut v = vec![0.0; f];
        for (e, xe) in aug(xf).into_iter().enumerate() {
            v[(b - 1) * kt + e] -= xe;
            if a > 0 {
                v[(a - 1) * kt + e] += xe;
            }
        }
        let hv: Vec<f64> = inv
            .chunks_exact(f)
            .map(|r| oracle::dot(r.iter().copied().zip(v.iter().copied())))
            .collect();
        let bias: f64 = prior
            .chunks_exact(f)
            .zip(&hv)
            .map(|(r, l)| l * oracle::dot(r.iter().copied().zip(hv.iter().copied())))
            .sum();
        let q = oracle::dot(hv.iter().copied().zip(v.iter().copied()));
        u * (rho * q + (1.0 - rho) * bias)
    };
    assert_eq!(k, xf.len());
    // The same of the intercepts' block alone: the slopes known.
    let q = nc - 1;
    let block = |of: &[f64]| -> Vec<f64> {
        (0..q * q)
            .map(|e| of[(e / q * kt) * f + e % q * kt])
            .collect()
    };
    let (inv_a, prior_a) = (oracle::inverse(&block(&h)), block(&prior));
    let level = |a: usize, b: usize| {
        let unit = |c: usize, i: usize| f64::from(u8::from(c == i + 1));
        let v: Vec<f64> = (0..q).map(|i| unit(a, i) - unit(b, i)).collect();
        let times = |m: &[f64], v: &[f64]| -> Vec<f64> {
            m.chunks_exact(q)
                .map(|r| oracle::dot(r.iter().copied().zip(v.iter().copied())))
                .collect()
        };
        let d = times(&inv_a, &v);
        let along = |x: &[f64], y: &[f64]| oracle::dot(x.iter().copied().zip(y.iter().copied()));
        u * (rho * along(&d, &v) + (1.0 - rho) * along(&d, &times(&prior_a, &d)))
    };
    let mut all = vec![0.0; nc * nc];
    let mut levels = vec![0.0; nc * nc];
    for b in 1..nc {
        for a in 0..b {
            all[a * nc + b] = s2(a, b);
            if cfg.fit_intercept {
                levels[a * nc + b] = level(a, b);
            }
        }
    }
    (scores(&m.params, xf, o), all, levels)
}

/// `(E_row, E_share)` at `x`, from [`contrasts`].
fn expected(m: &Multinomial, x: &[f64]) -> (f64, f64) {
    let nc = m.cfg.n_classes;
    let (z, s2, levels) = contrasts(m, x);
    let floor = m.cfg.ridge * m.unit() / nc as f64;
    let s2 = |a: usize, b: usize| s2[a * nc + b];
    let level = |a: usize, b: usize| levels[a * nc + b];
    by_definition(&z, &m.class_w, floor, s2, level, s2)
}

/// Whether every class's share and every contrast at `x` is placed to a
/// standard error of `max_se`: the log-odds themselves, not what they cost.
fn all_placed(m: &Multinomial, x: &[f64]) -> bool {
    let cut = m.cfg.max_se * m.cfg.max_se;
    m.reports() && contrasts(m, x).1.iter().all(|s2| *s2 <= cut)
}

/// The largest sum a gate reads at `x`, found as the limit at which its
/// verdict turns: served just over it and withheld just under it.
fn turns_at(m: &Multinomial, gate: ClassSeGate, x: &[f64], want: f64) {
    let at = |limit: f64| {
        let mut m = m.clone();
        m.cfg.se_gate = gate;
        m.cfg.max_se = (8.0 * limit).sqrt();
        m.predict(x, 0.0).withheld
    };
    assert_eq!(at(want * (1.0 + 1e-6)), Reason::None, "{gate:?} {want}");
    assert_eq!(
        at(want * (1.0 - 1e-6)),
        Reason::NotIdentified,
        "{gate:?} {want}"
    );
}

#[test]
fn the_gate_is_the_expected_loss_in_dense_algebra() {
    let beta = vec![vec![0.0; 3], vec![0.5, 1.0, -0.5], vec![-1.5, -0.8, 1.2]];
    let mut apart = 0;
    for (fit_intercept, h, offset) in [
        (true, f64::INFINITY, false),
        (true, 25.0, false),
        (false, 25.0, false),
        (true, 60.0, true),
    ] {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 2,
            n_classes: 3,
            fit_intercept,
            decay: Decay::Halflife(h),
            offset,
            ..MultinomialCfg::default()
        })
        .unwrap();
        for (i, (mut x, y)) in rows(31, 400, &beta).into_iter().enumerate() {
            let w = 1.0 + (i % 3) as f64;
            if offset {
                x.extend([0.3 * (i % 4) as f64, 0.0, -0.2]);
            }
            if i >= 200 && i % 20 == 0 {
                let (row, share) = expected(&m, &x);
                turns_at(&m, ClassSeGate::Probability, &x, row);
                turns_at(&m, ClassSeGate::LogOdds, &x, row.max(share));
                apart += usize::from(share > 1.1 * row);
            }
            m.step(&x, &[Some(y as f64)], 1.0, w);
        }
    }
    assert!(apart > 4, "rows where the share decides: {apart}");
}

/// A class no row has taken leaves the fit's probabilities to be served, at
/// the prior's share for that class, and its coefficients withheld.
#[test]
fn a_class_no_row_has_taken_is_served_at_the_priors_share_without_coefficients() {
    let beta = vec![vec![0.0; 3], vec![0.5, 1.0, -0.5]];
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 2,
        n_classes: 3,
        ..MultinomialCfg::default()
    })
    .unwrap();
    let mut served = 0;
    for (i, (x, y)) in rows(32, 600, &beta).into_iter().enumerate() {
        let s = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
        assert!(!m.reports());
        if i >= 200 && s.withheld == Reason::None {
            served += 1;
            assert!(s.pred[3] > 0.0 && s.pred[3] < 0.05, "row {i}: {:?}", s.pred);
        }
    }
    assert!(served > 390, "{served}");
}

/// A row off a feature that has not moved is withheld whatever the gate
/// reads of the others, and served where it does not depart.
#[test]
fn a_departure_from_a_feature_of_no_spread_is_withheld() {
    let beta = vec![vec![0.0; 3], vec![0.5, 1.0, -0.5]];
    for se_gate in [ClassSeGate::LogOdds, ClassSeGate::Probability] {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 2,
            n_classes: 2,
            se_gate,
            ..MultinomialCfg::default()
        })
        .unwrap();
        for (x, y) in rows(33, 400, &beta) {
            m.step(&[x[0], 2.0], &[Some(y as f64)], 1.0, 1.0);
        }
        assert_eq!(m.predict(&[0.1, 2.0], 0.0).withheld, Reason::None);
        assert_eq!(m.predict(&[0.1, 2.5], 0.0).withheld, Reason::NotIdentified);
        m.cfg.max_se = f64::INFINITY;
        assert_eq!(m.predict(&[0.1, 2.5], 0.0).withheld, Reason::None);
    }
}

/// With two classes of equal weight the default gate is one test of the
/// log-odds: served where its standard error is at most `max_se`.
#[test]
fn two_classes_of_equal_weight_are_served_by_the_log_odds_standard_error() {
    let beta = vec![vec![0.0; 3], vec![0.0, 1.0, -0.8]];
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(12.0),
        ..MultinomialCfg::default()
    })
    .unwrap();
    let mut seen = [0; 2];
    for (i, (x, y)) in rows(34, 900, &beta).into_iter().enumerate() {
        if i >= 100 {
            let mut level = m.clone();
            let half = level.class_w.iter().sum::<f64>() / 2.0;
            level.class_w = vec![half; 2];
            let s2 = contrasts(&level, &x).1[1];
            if (s2 - 1.0).abs() > 1e-9 {
                let served = level.predict(&x, 0.0).withheld == Reason::None;
                assert_eq!(served, s2 < 1.0, "row {i}: {s2}");
                seen[usize::from(served)] += 1;
            }
        }
        m.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}

/// For a half-life after a strong signal dies, the default gate serves next
/// to no row whose log-odds are not all placed, where the row's own cost
/// alone serves many, at a loss far past the limit it was read at.
#[test]
fn a_dying_signal_is_what_the_default_guards() {
    let strong = vec![vec![0.0, 0.0, 0.0], vec![0.0, 5.0, -3.0]];
    let flat = vec![vec![0.0; 3], vec![0.0; 3]];
    let (h, streams) = (20usize, 40u64);
    let (mut by_default, mut by_row, mut cost) = (0, 0, 0.0);
    for seed in 0..streams {
        let mut m = Multinomial::new(MultinomialCfg {
            n_features: 2,
            n_classes: 2,
            decay: Decay::Halflife(h as f64),
            ..MultinomialCfg::default()
        })
        .unwrap();
        for (x, y) in rows(100 + seed, 400, &strong) {
            m.step(&x, &[Some(y as f64)], 1.0, 1.0);
        }
        for (x, y) in rows(900 + seed, h, &flat) {
            let mut own = m.clone();
            own.cfg.se_gate = ClassSeGate::Probability;
            if !all_placed(&m, &x) {
                by_default += usize::from(m.predict(&x, 0.0).withheld == Reason::None);
                let s = own.predict(&x, 0.0);
                if s.withheld == Reason::None {
                    by_row += 1;
                    // The truth is even odds.
                    let ln = |p: f64| p.max(1e-300).ln();
                    cost += -0.5 * (ln(2.0 * s.pred[1]) + ln(2.0 * s.pred[2]));
                }
            }
            m.step(&x, &[Some(y as f64)], 1.0, 1.0);
        }
    }
    let n = h * streams as usize;
    assert!(50 * by_default <= n, "{by_default} of {n}");
    assert!(10 * by_row > n, "{by_row} of {n}");
    assert!(cost / by_row as f64 > 1.0, "{}", cost / by_row as f64);
}

fn soft(z: &[f64]) -> Vec<f64> {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
    let t: f64 = e.iter().sum();
    e.iter().map(|v| v / t).collect()
}

/// TEMPORARY.
fn show(name: &str, c: usize, k: usize, h: f64, span: (usize, usize), streams: u64, truth: impl Fn(&[f64]) -> Vec<f64>, at: &[Vec<f64>]) {
    for form in [2u8, 1, 0] {
        crate::class_risk::tests::FORM.with(|f| f.set(form));
        let got = crate::class_risk::probe::probe(
            || Multinomial::new(MultinomialCfg { n_features: k, n_classes: c, decay: Decay::Halflife(h), ..Default::default() }).unwrap(),
            &truth, k, streams, span, at);
        let line: Vec<String> = got.iter().map(|r| format!("{:.1}% {:.3}±{:.3}", 100.0 * r.share, r.cost, r.se)).collect();
        println!("PROBE {name} h {h} {}: {}", ["conditional", "count", "built"][form as usize], line.join(" | "));
    }
}

fn far(k: usize, at: &[f64]) -> Vec<Vec<f64>> {
    at.iter().map(|v| { let mut x = vec![0.0; k]; x[0] = *v; x }).collect()
}

macro_rules! probes { ($($n:ident $b:block)*) => { $(#[test] #[ignore = "probe"] fn $n() $b)* } }
probes! {
    probe_two { for k in [2, 5, 10] { for (h, span) in [(100.0, (400, 1200)), (30.0, (200, 1000)), (f64::INFINITY, (100, 1500))] {
        show(&format!("2c {k}f 1%"), 2, k, h, span, 100, |x| soft(&[0.0, -5.6 + 1.5 * x[0]]), &far(k, &[0.0, 3.0, 3.5, 4.0, 5.0])); } } }
    probe_tenth { for k in [2, 10] { show(&format!("2c {k}f 0.1%"), 2, k, 300.0, (1200, 3000), 60, |x| soft(&[0.0, -8.0 + 1.5 * x[0]]), &far(k, &[0.0, 4.0, 5.0])); } }
    probe_four { for k in [2, 10] { for (r, sh) in [(-7.2, "0.1%"), (-4.9, "1%")] { for h in [20.0, 100.0, f64::INFINITY] {
        show(&format!("4c {k}f one {sh}"), 4, k, h, (400, 1600), 25, move |x| soft(&[0.0, 0.3 * x[0], -0.5 * x[1], r + 0.7 * x[0]]), &far(k, &[0.0, 3.0, 5.0])); } } } }
    probe_other { for h in [20.0, 100.0] {
        show("4c 2f even", 4, 2, h, (400, 1600), 25, |x| soft(&[0.0, 0.7 * x[0], -0.5 * x[1], 0.4 * x[1]]), &far(2, &[0.0, 3.0]));
        show("4c 2f vanished", 4, 2, h, (400, 1600), 25, |x| { let p = soft(&[0.0, 0.7 * x[0], -0.5 * x[1]]); vec![p[0], p[1], p[2], 0.0] }, &far(2, &[0.0, 3.0]));
        show("3c 2f one comes", 3, 2, h, (400, 1600), 25, |_| vec![1.0, 0.0, 0.0], &far(2, &[0.0, 3.0]));
        show("2c 2f 1% flat", 2, 2, h, (400, 1600), 40, |_| vec![0.99, 0.01], &far(2, &[0.0, 3.5]));
        show("3c 5f 1% sloped", 3, 5, h, (400, 1600), 60, |x| soft(&[0.0, 0.4 - 0.6 * x[1], -5.4 + 1.5 * x[0]]), &far(5, &[0.0, 3.0, 4.0])); } }
}
