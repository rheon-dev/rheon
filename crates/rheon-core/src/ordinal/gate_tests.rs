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
    let variance = |v: &[f64]| {
        let hv = times(&inv, v);
        let quad = |l: &[f64], r: &[f64]| oracle::dot(l.iter().copied().zip(r.iter().copied()));
        u * (rho * quad(&hv, v) + (1.0 - rho) * quad(&hv, &times(&prior, &hv)))
    };
    let s2 = |a: usize, b: usize| {
        let v: Vec<f64> = slopes.iter().map(|g| g[a] - g[b]).collect();
        variance(&v)
    };
    let floor = Ordinal::prior_rows(cfg, m.unit()) / cfg.n_classes as f64;
    // The shares' variance, over the cut values one at a time: each class's
    // slope in a cut, its link factor `f/(F S)` there exchanged for the one
    // at the stream's cumulative share.
    let mut cuts = Vec::new();
    fit::thresholds_into(&m.params[..q], &mut cuts);
    let eta = xf.iter().zip(&m.params[q..]).fold(o, |s, (a, b)| s + a * b);
    let total: f64 = m.class_w.iter().map(|w| w.max(floor)).sum();
    let mut below = 0.0;
    let by_cut: Vec<Vec<f64>> = (0..q)
        .map(|j| {
            below += m.class_w[j].max(floor) / total;
            let factor = |u: f64| {
                let (lf, ls, ld) = link.logs(u);
                (ld - lf - ls).exp()
            };
            let r = factor(link.quantile(below)) / factor(cuts[j] - eta);
            let step = 1e-6 * if j > 0 { cuts[j] - cuts[j - 1] } else { 1.0 }.min(1.0);
            let step = if j + 1 < q {
                step.min(1e-6 * (cuts[j + 1] - cuts[j]))
            } else {
                step
            };
            let moved = |d: f64| {
                let mut t = cuts.clone();
                t[j] += d;
                let mut cats = Cats::default();
                cats.eval(link, &t, eta);
                cats.logp
            };
            let (up, down) = (moved(step), moved(-step));
            up.iter()
                .zip(&down)
                .map(|(a, b)| r * (a - b) / (2.0 * step))
                .collect()
        })
        .collect();
    let s2_share = |a: usize, b: usize| {
        // Back to the fit's coordinates, `a_j = (1_{0..=j}, 0, −x)`.
        let mut v = vec![0.0; n];
        for (j, g) in by_cut.iter().enumerate() {
            let d = g[a] - g[b];
            v[..=j].iter_mut().for_each(|e| *e += d);
            for (e, xe) in v[q..].iter_mut().zip(xf) {
                *e -= d * xe;
            }
        }
        variance(&v)
    };
    // The thresholds' block alone: the slopes known.
    let block = |of: &[f64]| -> Vec<f64> { (0..q * q).map(|e| of[(e / q) * n + e % q]).collect() };
    let full_h = full(&|e| packed[e] + m.gram[e]);
    let (inv_t, prior_t) = (oracle::inverse(&block(&full_h)), block(&prior));
    let level = |a: usize, b: usize| {
        let v: Vec<f64> = slopes[..q].iter().map(|g| g[a] - g[b]).collect();
        let times = |m: &[f64], v: &[f64]| -> Vec<f64> {
            m.chunks_exact(q)
                .map(|r| oracle::dot(r.iter().copied().zip(v.iter().copied())))
                .collect()
        };
        let d = times(&inv_t, &v);
        let along = |x: &[f64], y: &[f64]| oracle::dot(x.iter().copied().zip(y.iter().copied()));
        u * (rho * along(&d, &v) + (1.0 - rho) * along(&d, &times(&prior_t, &d)))
    };
    let ln_p = log_probs(link, &gamma, q, xf, o);
    by_definition(&ln_p, &m.class_w, floor, s2, level, s2_share)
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
        let s2 = pairs::log_odds_variance(&cats, (&cats.a, &cats.b), &[0.6], 0, 1);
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
    assert!(pairs::log_odds_variance(&cats, (&cats.a, &cats.b), &cov, 0, 1).is_nan());
    assert!(pairs::log_odds_variance(&cats, (&cats.a, &cats.b), &cov, 1, 2).is_nan());
    assert!(pairs::log_odds_variance(&cats, (&cats.a, &cats.b), &cov, 0, 2).is_finite());
}

/// `E_share` at thresholds `theta` and `eta`, `(read at the row, read at the
/// shares)`, for a packed covariance of the cuts.
fn by_share(link: OrdinalLink, theta: &[f64], eta: f64, pi: &[f64], cov: &[f64]) -> (f64, f64) {
    let mut cats = Cats::default();
    cats.eval(link, theta, eta);
    let mut at_shares = pairs::ShareRatios::default();
    at_shares.read(link, &cats, pi);
    let (mut own, mut new) = (0.0, 0.0);
    for b in 1..pi.len() {
        for a in 0..b {
            let var = |r| 0.5 * pi[a] * pi[b] * pairs::log_odds_variance(&cats, r, cov, a, b);
            own += var((&cats.a[..], &cats.b[..]));
            new += var((&at_shares.lo[..], &at_shares.hi[..]));
        }
    }
    (own, new)
}

/// The expected numbers here and below were computed outside the crate at 40
/// digits.
#[test]
fn two_classes_read_one_error_at_every_row_on_the_links_scale() {
    for (link, cov, new, far) in [
        (OrdinalLink::Probit, 0.39, 0.124_140_9, 0.526_884_9),
        (OrdinalLink::Probit, 0.40, 0.127_324_0, 0.540_394_8),
        (OrdinalLink::Cloglog, 0.52, 0.124_917_8, 26.222_87),
        (OrdinalLink::Cloglog, 0.53, 0.127_320_0, 26.727_16),
        (OrdinalLink::Logit, 0.99, 0.123_750_0, 0.123_750_0),
        (OrdinalLink::Logit, 1.01, 0.126_250_0, 0.126_250_0),
    ] {
        for eta in [0.0, -3.0, 2.0] {
            let (own, got) = by_share(link, &[0.0], eta, &[0.5, 0.5], &[cov]);
            assert!((got - new).abs() < 1e-7, "{link:?} {cov} {eta}: {got}");
            if eta == -3.0 {
                assert!((own / far - 1.0).abs() < 1e-6, "{link:?} {cov}: {own}");
            }
        }
    }
}

#[test]
fn the_links_factor_is_one_under_the_logit_and_grows_in_the_others_tails() {
    for (link, want) in [
        (OrdinalLink::Logit, [1.0, 1.0, 1.0]),
        (OrdinalLink::Probit, [2.692_135_6, 1.595_769_1, 2.692_135_6]),
        (
            OrdinalLink::Cloglog,
            [1.005_033_6, 1.386_294_4, 4.651_687_1],
        ),
    ] {
        for (p, k) in [0.01, 0.5, 0.99].into_iter().zip(want) {
            let got = pairs::link_factor(link, p, 1.0 - p);
            assert!((got - k).abs() < 1e-6, "{link:?} {p}: {got}");
        }
    }
}

#[test]
fn four_classes_read_the_shares_scale_far_from_and_near_the_cuts() {
    let pi = [0.56, 0.24, 0.14, 0.06];
    let cov = [0.02, 0.01, 0.02, 0.01, 0.01, 0.02];
    for (link, eta, own, new) in [
        (OrdinalLink::Cloglog, -2.0, 0.840_005_6, 0.011_955_12),
        (OrdinalLink::Cloglog, 2.0, 0.005_333_165, 0.016_771_71),
        (OrdinalLink::Probit, -2.0, 0.020_818_37, 0.009_903_66),
        (OrdinalLink::Logit, -2.0, 0.004_743_227, 0.004_743_227),
    ] {
        let got = by_share(link, &[-1.0, 0.3, 1.6], eta, &pi, &cov);
        assert!((got.0 / own - 1.0).abs() < 1e-6, "{link:?} {eta}: {got:?}");
        assert!((got.1 / new - 1.0).abs() < 1e-6, "{link:?} {eta}: {got:?}");
    }
}

/// `Ordinal::predict` reuses `work.read_l` when warm, populates `predict_l`
/// once after `restore()`, stays bit-identical to in-memory `predict()`, and
/// clears `predict_l` cleanly on `step()`.
#[test]
fn load_predict_caches_factor_matches_in_memory_and_clears_on_step() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let factors = || GATE_FACTORS.with(std::cell::Cell::get);
    for h in [f64::INFINITY, 50.0] {
        let mut m = fitted(OrdinalLink::Logit, h, &[-0.8, 0.8], 400, false);
        assert!(m.start.installed, "h={h}");
        // Warm `m.work.read_l` via one in-memory step/read check.
        let probe = [0.4, -0.5];
        let in_mem = m.predict(&probe, 1.0);
        assert!(in_mem.pred.iter().all(|v| v.is_finite()), "h={h}");
        let n_mem = factors();
        let in_mem2 = m.predict(&probe, 1.0);
        assert_eq!(factors(), n_mem, "h={h}: in-memory predict reuses factor");
        assert_eq!(bits(&in_mem2.pred), bits(&in_mem.pred));

        // Restored model from msgpack (`read_ok == false`) factors once into `predict_l` and reuses it.
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut restored = Ordinal::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert!(!restored.work.read_ok);
        assert!(!restored.work.predict_l.is_populated());

        let n0 = factors();
        let first = restored.predict(&probe, 1.0);
        assert_eq!(
            factors(),
            n0 + 1,
            "h={h}: first restored predict factors once"
        );
        assert!(restored.work.predict_l.is_populated());
        assert_eq!(bits(&first.pred), bits(&in_mem.pred), "h={h}");
        assert_eq!(first.withheld, in_mem.withheld, "h={h}");

        for _ in 0..4 {
            let again = restored.predict(&probe, 1.0);
            assert_eq!(factors(), n0 + 1, "h={h}: subsequent predict reuses cache");
            assert_eq!(bits(&again.pred), bits(&in_mem.pred), "h={h}");
            assert_eq!(again.withheld, in_mem.withheld, "h={h}");
        }

        // Mutating step invalidates `predict_l` so subsequent reads reflect new state.
        m.step(&[1.2, -0.7], &[Some(2.0)], 1.0, 1.0);
        restored.step(&[1.2, -0.7], &[Some(2.0)], 1.0, 1.0);
        assert!(
            !restored.work.predict_l.is_populated(),
            "h={h}: cleared on step"
        );
        restored.work.read_ok = false;
        let n1 = factors();
        let after = restored.predict(&probe, 1.0);
        let want = m.predict(&probe, 1.0);
        assert_eq!(factors(), n1 + 1, "h={h}: recomputes after step");
        assert_eq!(bits(&after.pred), bits(&want.pred), "h={h}");
        assert_eq!(after.withheld, want.withheld, "h={h}");
    }
}
