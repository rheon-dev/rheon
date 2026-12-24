//! `ordinal`'s serving gate against its definition, in dense algebra.

use super::*;
use crate::class_risk::tests::by_definition;
use crate::oracle;

fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Two features in `[-2, 2]` and the class a latent `x'β` plus logistic
/// noise falls in between `cuts`.
fn draw(s: &mut u64, cuts: &[f64]) -> (Vec<f64>, usize) {
    let x: Vec<f64> = (0..2).map(|_| 4.0 * uniform(s) - 2.0).collect();
    let e = uniform(s);
    let latent = 0.9 * x[0] - 0.6 * x[1] + (e / (1.0 - e)).ln();
    (x, cuts.iter().filter(|c| latent > **c).count())
}

fn fitted(link: OrdinalLink, h: f64, cuts: &[f64], n: usize, offset: bool) -> Ordinal {
    let mut m = Ordinal::new(OrdinalCfg {
        n_features: 2,
        n_classes: cuts.len() + 1,
        link,
        decay: Decay::Halflife(h),
        offset,
        ..OrdinalCfg::default()
    })
    .unwrap();
    let mut s = 41u64;
    for i in 0..n {
        let (mut x, y) = draw(&mut s, cuts);
        if offset {
            x.push(0.2 * (i % 3) as f64);
        }
        m.step(&x, &[Some(y as f64)], 1.0, 1.0 + (i % 3) as f64);
    }
    m
}

/// `ln p_c` of every class at thresholds and slopes `γ = (θ_1, gaps, β)`.
fn log_probs(link: OrdinalLink, gamma: &[f64], q: usize, x: &[f64], o: f64) -> Vec<f64> {
    let mut theta = gamma[..q].to_vec();
    for j in 1..q {
        theta[j] += theta[j - 1];
    }
    let eta = x.iter().zip(&gamma[q..]).fold(o, |s, (a, b)| s + a * b);
    let mut cats = Cats::default();
    cats.eval(link, &theta, eta);
    cats.logp
}

/// `(E_row, E_share)` at `x`, from the state: the information `H = G + P`
/// inverted by LU, and each pair's log-odds differentiated numerically in
/// the fit's coordinates.
fn expected(m: &Ordinal, x: &[f64]) -> (f64, f64) {
    let cfg = &m.cfg;
    let (q, k, n, link) = (cfg.n_thresholds(), cfg.n_features, cfg.n_params(), cfg.link);
    let (mut ridge, mut kappa, mut theta) = (Vec::new(), Vec::new(), Vec::new());
    Ordinal::ridge_into(cfg, m.unit(), &m.mean, &m.spread, &mut ridge);
    Ordinal::kappa_into(cfg, m.unit(), &m.class_w, 1.0, &mut kappa);
    fit::thresholds_into(&m.step_at[..q], &mut theta);
    let mut packed = vec![0.0; n * (n + 1) / 2];
    Prior {
        kappa: &kappa,
        rows: Ordinal::prior_rows(cfg, m.unit()),
        mean: &m.mean[..k],
        offset: m.mean[k],
        ridge: &ridge,
        age: m.ridge_age,
    }
    .info_into(
        link,
        &theta,
        &m.step_at[q..],
        &mut Cats::default(),
        &mut packed,
    );
    let full = |p: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..n * n)
            .map(|e| p(at((e / n).max(e % n), (e / n).min(e % n))))
            .collect()
    };
    let prior = full(&|e| packed[e]);
    let inv = oracle::inverse(&full(&|e| packed[e] + m.gram[e]));
    let held: f64 = m.class_w.iter().sum();
    let (rho, u) = (m.w_d2 / held, m.class_w2 / m.w_d2);
    let (xf, o) = split(cfg, x);
    let gamma = fit::gamma_of(&m.params, q);
    let slopes: Vec<Vec<f64>> = (0..n)
        .map(|e| {
            let step = 1e-5 * if e > 0 && e < q { gamma[e] } else { 1.0 };
            let moved = |d: f64| {
                let mut g = gamma.clone();
                g[e] += d;
                log_probs(link, &g, q, xf, o)
            };
            let (up, down) = (moved(step), moved(-step));
            up.iter()
                .zip(&down)
                .map(|(a, b)| (a - b) / (2.0 * step))
                .collect()
        })
        .collect();
    let times = |a: &[f64], v: &[f64]| -> Vec<f64> {
        a.chunks_exact(n)
            .map(|r| oracle::dot(r.iter().copied().zip(v.iter().copied())))
            .collect()
    };
    let s2 = |a: usize, b: usize| {
        let v: Vec<f64> = slopes.iter().map(|g| g[a] - g[b]).collect();
        let hv = times(&inv, &v);
        let quad = |l: &[f64], r: &[f64]| oracle::dot(l.iter().copied().zip(r.iter().copied()));
        u * (rho * quad(&hv, &v) + (1.0 - rho) * quad(&hv, &times(&prior, &hv)))
    };
    let floor = Ordinal::prior_rows(cfg, m.unit()) / cfg.n_classes as f64;
    by_definition(&log_probs(link, &gamma, q, xf, o), &m.class_w, floor, s2)
}

/// The largest sum a gate reads at `x`, found as the limit at which its
/// verdict turns: served just over it and withheld just under it.
fn turns_at(m: &Ordinal, gate: ClassSeGate, x: &[f64], want: f64) {
    let at = |limit: f64| {
        let mut m = m.clone();
        m.cfg.se_gate = gate;
        m.cfg.max_se = (8.0 * limit).sqrt();
        m.predict(x, 0.0).withheld
    };
    assert_eq!(at(want * (1.0 + 1e-5)), Reason::None, "{gate:?} {want}");
    assert_eq!(
        at(want * (1.0 - 1e-5)),
        Reason::NotIdentified,
        "{gate:?} {want}"
    );
}

#[test]
fn the_gate_is_the_expected_loss_in_dense_algebra() {
    let mut apart = 0;
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ] {
        for (cuts, h, offset) in [
            (&[0.2][..], 30.0, false),
            (&[-1.0, 1.0][..], f64::INFINITY, false),
            (&[-1.5, 0.0, 1.5, 2.5][..], 40.0, true),
            // The fourth class has no row, so the prior's top-up is read.
            (&[-1.0, 1.0, 1.0][..], 40.0, false),
        ] {
            let m = fitted(link, h, cuts, 300, offset);
            for x in [[0.1, -0.2], [1.5, 0.5], [-1.0, 2.0], [2.5, -2.5]] {
                let x = [&x[..], &[0.3][..usize::from(offset)]].concat();
                let (row, share) = expected(&m, &x);
                turns_at(&m, ClassSeGate::Probability, &x, row);
                turns_at(&m, ClassSeGate::LogOdds, &x, row.max(share));
                apart += usize::from(share > 1.1 * row);
            }
        }
    }
    assert!(apart > 4, "rows where the share decides: {apart}");
}

/// At two classes the pair's variance is the one cut's times the logit's
/// slope, 1: the cut value itself is the log-odds.
#[test]
fn two_classes_read_the_cuts_own_variance() {
    let mut cats = Cats::default();
    for u in [-3.0, 0.0, 0.7, 5.0] {
        cats.eval(OrdinalLink::Logit, &[u], 0.0);
        let s2 = pairs::log_odds_variance(&cats, &[0.6], 0, 1);
        assert!((s2 - 0.6).abs() < 1e-14, "{u}: {s2}");
    }
}

/// A class whose thresholds meet has no probability in the doubles, so
/// nothing places its log-odds, and every pair it is in reads as a NaN.
#[test]
fn a_class_of_no_probability_has_no_log_odds() {
    let mut cats = Cats::default();
    cats.eval(OrdinalLink::Logit, &[0.5, 0.5], 0.0);
    let cov = [0.1, 0.1, 0.1];
    assert!(pairs::log_odds_variance(&cats, &cov, 0, 1).is_nan());
    assert!(pairs::log_odds_variance(&cats, &cov, 1, 2).is_nan());
    assert!(pairs::log_odds_variance(&cats, &cov, 0, 2).is_finite());
}
