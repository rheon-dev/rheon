//! The logit gate on the probability's scale (the `risk` module; PLAN 864):
//! the expected error against 30-digit quadrature and against Simpson's rule
//! on its definition, and the serving decision against a recursion written
//! here from the module docs' equations.

use super::prox_tests::{lcg, normal};
use super::risk::{RISK_SUMS, narrow, risk, wide};
use super::*;

/// `(eta, mu, s, R)`: `E[KL(F(Z) || F(eta))]`, `Z ~ N(mu, s²)`, by mpmath's
/// `quad` at 30 digits over `mu ± 14 s`, in pieces of at most `2 s` and,
/// inside `|z| <= 80`, 4.
const REFERENCE: [(f64, f64, f64, f64); 26] = [
    (0.0, 0.0, 1.0, 0.09370896135441256),
    (0.0, 0.0, 0.5, 0.028665485103939254),
    (0.0, 0.0, 2.0, 0.23113830211072084),
    (0.0, 0.0, 0.01, 1.249953127603973e-05),
    (0.0, 0.0, 30.0, 0.6495096300069477),
    (1.5, 0.7, 1.2, 0.21016822739397836),
    (-4.0, -2.5, 1.01, 0.14524012508303796),
    (-4.0, -2.5, 0.99, 0.14142468974790395),
    (8.0, 3.0, 0.7, 0.2551527219626066),
    (8.0, 3.0, 3.0, 1.3002990064217048),
    (30.0, 30.0, 1.0, 9.357622968830032e-14),
    (-30.0, -30.0, 1.0, 9.357622968830032e-14),
    (30.0, -30.0, 0.3, 29.99999999999413),
    (30.0, -30.0, 2.0, 29.999999999960682),
    (-30.0, 10.0, 5.0, 29.053291948973115),
    (12.0, 11.0, 40.0, 4.66965186184396),
    (5.0, 4.9, 1000.0, 2.4956288690922235),
    (-2.0, 1.0, 1000000.0, 1.1269274964600378),
    (3.0, 3.0, 0.05, 5.65479987011543e-05),
    (-9.0, -9.0, 2.2, 0.004721233781892288),
    (20.0, 19.3, 0.999999, 6.8514245790063315e-09),
    (20.0, 19.3, 1.0, 6.8514430558111425e-09),
    (2.0, -1.0, 0.2, 1.0053743060066134),
    (-15.0, -3.0, 7.3, 5.014435203888261),
    (0.3, -0.2, 1.6, 0.20271638112121917),
    (29.0, 2.0, 15.0, 12.887123540745849),
];

#[test]
fn the_risk_is_the_expected_divergence() {
    for (eta, mu, s, want) in REFERENCE {
        let got = risk(eta, mu, s);
        assert!(
            (got - want).abs() <= 3e-14 * (1.0 + want),
            "R({eta}, {mu}, {s}) = {got:e}, not {want:e}"
        );
        // Turning every sign turns the two classes round.
        let turned = risk(-eta, -mu, s);
        assert!(
            (turned - want).abs() <= 3e-14 * (1.0 + want),
            "R({}, {}, {s})",
            -eta,
            -mu
        );
        if s < 1.0 {
            assert!((got - want).abs() <= 1e-12 * want, "R({eta}, {mu}, {s})");
        }
    }
}

/// Simpson's rule on the definition, at a step of `s/200` over `mu ± 12 s`,
/// from the two probabilities' own logs.
pub(super) fn simpson(eta: f64, mu: f64, s: f64) -> f64 {
    let log_p = |z: f64| -(z.max(0.0) - z + (-z.abs()).exp().ln_1p());
    let f = |t: f64| {
        let z = mu + s * t;
        let (lp, lq) = (log_p(z), log_p(-z));
        let kl = lp.exp() * (lp - log_p(eta)) + lq.exp() * (lq - log_p(-eta));
        kl * (-0.5 * t * t).exp()
    };
    let n = 4800;
    let h = 24.0 / f64::from(n);
    let sum: f64 = (0..=n)
        .map(|i| {
            let w = match i {
                0 => 1.0,
                _ if i == n => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            w * f(-12.0 + f64::from(i) * h)
        })
        .sum();
    sum * h / 3.0 / std::f64::consts::TAU.sqrt()
}

/// Both quadratures on both sides of their switch at `s = 1`, over a grid of
/// predictions and means, off the nodes and on them.
#[test]
fn the_two_quadratures_agree_across_the_switch() {
    for eta in [-30.0, -7.3, -1.0, 0.0, 0.4, 3.0, 12.2, 30.0] {
        for mu in [-30.0, -6.1, -2.0, -0.25, 0.0, 1.7, 5.5, 29.9] {
            for s in [0.97, 0.999, 1.0, 1.001, 1.02] {
                let (a, b, c) = (narrow(eta, mu, s), wide(eta, mu, s), simpson(eta, mu, s));
                let tol = 3e-14 * (1.0 + c);
                assert!((a - b).abs() <= tol, "R({eta}, {mu}, {s}): {a:e} and {b:e}");
                assert!(
                    (a - c).abs() <= tol,
                    "R({eta}, {mu}, {s}): {a:e}, not {c:e}"
                );
                assert_eq!(risk(eta, mu, s), if s < 1.0 { a } else { b });
            }
        }
    }
}

/// `n` rows of three features and two targets of log-odds `x·b ± 1/2`,
/// the slopes of length 3.
pub(super) fn stream(n: usize, seed: u64) -> Vec<(Vec<f64>, Vec<Option<f64>>)> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..3).map(|_| normal(&mut s)).collect();
            let eta = 2.0 * x[0] - 2.0 * x[1] + x[2];
            let y = [0.5, -0.5].map(|b| {
                let p = 1.0 / (1.0 + (-(eta + b)).exp());
                Some(f64::from(lcg(&mut s) < p))
            });
            (x, y.to_vec())
        })
        .collect()
}

pub(super) fn spec(se_gate: GlmSeGate) -> GlmCfg {
    GlmCfg {
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        link: GlmLink::Logit,
        standardize: Some(true),
        adaptive_refit: true,
        max_step: f64::INFINITY,
        min_weight: 3.0,
        max_se: 1.0,
        emit_se_eta: true,
        se_gate,
        ..super::tests::cfg_of(GlmFamily::Binomial, 3, 0)
    }
}

/// A row's step: its clock, its weight and, where it is learned late, its
/// age. Weights of 0, of 1 and of other sizes, null targets, a gap past
/// which each target starts again, and late rows.
fn step(i: usize) -> (f64, f64, Option<f64>) {
    let d = if i == 260 { 1200.0 } else { 1.0 };
    match i % 11 {
        3 => (d, 0.0, None),
        5 => (d, 2.5, None),
        7 => (d, 0.5_f64.powf(4.0 / 20.0), Some(4.0)),
        _ => (d, 1.0, None),
    }
}

fn feed(m: &mut Glm, row: &(Vec<f64>, Vec<Option<f64>>), i: usize) -> Step {
    let (d, w, age) = step(i);
    if let Some(a) = age {
        m.hold_row_age(a);
    }
    let mut y = row.1.clone();
    if i % 7 == 4 {
        y[1] = None;
    }
    m.step(&row.0, &y, d, w)
}

/// The module docs' recursion and rule, in this test's own words: the mean
/// and the spread from the rows held one by one, the error by [`simpson`].
#[derive(Default)]
pub(super) struct Rule {
    /// Each row in the sums: its weight, its log-odds, its `z`.
    rows: Vec<(f64, f64, f64)>,
}

impl Rule {
    pub(super) fn mean(&self) -> Option<f64> {
        let w: f64 = self.rows.iter().map(|r| r.0).sum();
        (w > 0.0).then(|| self.rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w)
    }

    pub(super) fn serves(&self, eta: f64, s: f64, max_se: f64) -> bool {
        if s <= max_se {
            return true;
        }
        let Some(m) = self.mean() else {
            return false;
        };
        let w: f64 = self.rows.iter().map(|r| r.0).sum();
        let q = self.rows.iter().map(|r| r.0 * r.2 * r.2).sum::<f64>() / w;
        let c = if q > 1.0 { 1.0 - 1.0 / q } else { 0.0 };
        s.is_finite() && simpson(eta, m + c * (eta - m), s) <= simpson(0.0, 0.0, max_se)
    }

    pub(super) fn learn(&mut self, lam: f64, add: Option<(f64, f64, f64)>) {
        let m = self.mean();
        self.rows.iter_mut().for_each(|r| r.0 *= lam);
        if let Some((w, eta, s)) = add {
            self.rows.push((w, eta, m.map_or(0.0, |m| (eta - m) / s)));
        }
    }
}

/// Every row's serving, both ways a row is judged, against [`Rule`]: under
/// the refit and the step cap, at limits on both sides of the quadratures'
/// switch, across weights, null targets, late rows and a restart. Rows below
/// the `min_weight` floor join the sums as the rest do.
#[test]
fn a_row_past_max_se_is_served_by_its_probabilitys_expected_error() {
    for (adaptive, max_se, h, least) in [
        (true, 1.0, 20.0, 3.0),
        (true, 0.5, 60.0, 30.0),
        (false, 0.7, 40.0, 3.0),
        (true, 1.5, 12.0, 3.0),
    ] {
        let mut m = Glm::new(GlmCfg {
            adaptive_refit: adaptive,
            max_step: if adaptive { f64::INFINITY } else { 1.0 },
            max_se,
            min_weight: least,
            decay: Decay::Halflife(h),
            ..spec(GlmSeGate::Probability)
        })
        .unwrap();
        let mut rules = [Rule::default(), Rule::default()];
        let (mut added, mut held) = (0, 0);
        for (i, row) in stream(500, 5).iter().enumerate() {
            let read: Vec<(Option<f64>, f64)> = (0..2)
                .map(|j| {
                    (
                        m.reading_at_ref(j, &row.0, 0.0),
                        dot_aug(&m.beta[j], &row.0, true),
                    )
                })
                .collect();
            let floor: Vec<bool> = (0..2).map(|j| m.w_target[j] >= least).collect();
            let peek = m.predict(&row.0, step(i).0);
            let before: Vec<bool> = m.beta.iter().map(|b| b.iter().any(|v| *v != 0.0)).collect();
            let out = feed(&mut m, row, i);
            assert_eq!(
                peek.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                out.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                "row {i}: predict and step"
            );
            let Some(crate::Extra::Glm { se_eta }) = &out.extra else {
                panic!("se_eta")
            };
            let (d, w, _) = step(i);
            let lam = Decay::Halflife(h).factor(d);
            for j in 0..2 {
                let (r, eta) = read[j];
                let s = r.map(f64::sqrt);
                let want = floor[j] && s.is_some_and(|s| rules[j].serves(eta, s, max_se));
                assert_eq!(
                    out.pred[j].is_finite(),
                    want,
                    "row {i}, target {j}: s {s:?}"
                );
                if want {
                    assert_eq!(Some(se_eta[j]), s, "the reading is the log-odds' own");
                    added += usize::from(s > Some(max_se));
                } else {
                    held += usize::from(s > Some(max_se));
                }
                // The gap starts each target again on its first learned row.
                if i == 260 && w > 0.0 {
                    assert!(before[j]);
                    rules[j] = Rule::default();
                } else {
                    let teaches = w > 0.0 && (j == 0 || i % 7 != 4);
                    let add = s.filter(|s| teaches && s.is_finite() && *s > 0.0);
                    rules[j].learn(lam, add.map(|s| (w, eta, s)));
                }
            }
        }
        assert!(m.restarts() >= 2, "each target started again");
        assert!(added >= 20 && held >= 20, "{added} added, {held} held");
    }
}

/// The served number is the default's wherever both serve, a row the default
/// serves is served, and with no limit on the standard error the two are the
/// same model.
#[test]
fn the_setting_moves_only_what_is_served() {
    let rows = stream(400, 9);
    let mut by_se = Glm::new(spec(GlmSeGate::LogOdds)).unwrap();
    let mut by_p = Glm::new(spec(GlmSeGate::Probability)).unwrap();
    let mut open = [GlmSeGate::LogOdds, GlmSeGate::Probability].map(|g| {
        Glm::new(GlmCfg {
            max_se: f64::INFINITY,
            ..spec(g)
        })
        .unwrap()
    });
    for (i, row) in rows.iter().enumerate() {
        let (a, b) = (feed(&mut by_se, row, i), feed(&mut by_p, row, i));
        for j in 0..2 {
            if a.pred[j].is_finite() {
                assert_eq!(a.pred[j].to_bits(), b.pred[j].to_bits(), "row {i}");
            }
        }
        let [c, d] = &mut open;
        let (c, d) = (feed(c, row, i), feed(d, row, i));
        assert_eq!(format!("{:?}", c.pred), format!("{:?}", d.pred), "row {i}");
    }
    assert_eq!(by_se.beta, by_p.beta, "the fit does not read the gate");
    assert!(by_se.risk_sums.is_empty(), "no sums by default");
    assert!(
        open.iter().all(|m| m.risk_sums.is_empty()),
        "nor with no limit"
    );
    assert_eq!(by_p.risk_sums.len(), RISK_SUMS * 2);
}

/// A factor on every weight moves neither the mean nor the pull, so it moves
/// no row's serving.
#[test]
fn a_factor_on_the_weights_serves_the_same_rows() {
    let rows = stream(400, 21);
    let served = |f: f64| {
        let mut m = Glm::new(GlmCfg {
            // The floor is in the weights' units.
            min_weight: 0.0,
            ..spec(GlmSeGate::Probability)
        })
        .unwrap();
        let out: Vec<Vec<bool>> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let (d, w, _) = step(i);
                let p = m.step(&row.0, &row.1, d, f * w).pred;
                p.iter().map(|p| p.is_finite()).collect()
            })
            .collect();
        (out, m)
    };
    let (unit, base) = served(1.0);
    for f in [1e-3, 1e3] {
        let (got, m) = served(f);
        assert_eq!(unit, got, "weights times {f}");
        for (a, b) in base.risk_sums.iter().zip(&m.risk_sums) {
            assert!(
                (a * f - b).abs() <= 1e-9 * (a * f).abs(),
                "{} and {b}",
                a * f
            );
        }
    }
}

/// A row that teaches a target nothing (weight 0, the target null) leaves
/// the mean and the pull as they were, however far its features lie.
#[test]
fn a_row_that_teaches_nothing_moves_no_sum() {
    let mut m = Glm::new(spec(GlmSeGate::Probability)).unwrap();
    for (i, row) in stream(120, 3).iter().enumerate() {
        feed(&mut m, row, i);
    }
    let before = m.risk_sums.clone();
    assert!(before.iter().any(|v| *v > 0.0));
    m.step(&[9.0, -9.0, 9.0], &[Some(1.0), Some(0.0)], 0.0, 0.0);
    assert_eq!(before, m.risk_sums);
    m.step(&[9.0, -9.0, 9.0], &[Some(1.0), None], 0.0, 1.0);
    assert_ne!(before[..RISK_SUMS], m.risk_sums[..RISK_SUMS]);
    assert_eq!(before[RISK_SUMS..], m.risk_sums[RISK_SUMS..]);
}

/// The bank's error-inflation cap leaves a row this gate withholds to the
/// gate, and reads one it serves.
#[test]
fn the_error_inflation_reads_the_rows_this_gate_serves() {
    let mut m = Glm::new(spec(GlmSeGate::Probability)).unwrap();
    let (mut past, mut out) = (0, Vec::new());
    for (i, row) in stream(400, 5).iter().enumerate() {
        let pred = m.predict(&row.0, 1.0).pred;
        m.row_error_inflation_inner(&row.0, true, &mut out);
        for j in 0..2 {
            if m.w_target[j] >= 3.0 {
                assert_eq!(pred[j].is_finite(), out[j].is_finite(), "row {i}");
            }
            past += usize::from(
                pred[j].is_finite() && m.reading_at_ref(j, &row.0, 0.0).is_some_and(|r| r > 1.0),
            );
        }
        feed(&mut m, row, i);
    }
    assert!(past > 20, "{past} rows served past max_se");
}

/// Saved at any row and loaded, the model goes on to the bit; a state whose
/// sums no stream writes is refused.
#[test]
fn a_saved_state_goes_on_to_the_bit() {
    let rows = stream(300, 17);
    for cut in [0, 1, 7, 60, 150, 299] {
        let mut a = Glm::new(spec(GlmSeGate::Probability)).unwrap();
        for (i, row) in rows[..cut].iter().enumerate() {
            feed(&mut a, row, i);
        }
        let mut b = Glm::restore(&a.state()).unwrap();
        for (i, row) in rows.iter().enumerate().skip(cut) {
            let (x, y) = (feed(&mut a, row, i), feed(&mut b, row, i));
            assert_eq!(format!("{x:?}"), format!("{y:?}"), "cut {cut}, row {i}");
        }
    }
    let m = Glm::new(spec(GlmSeGate::Probability)).unwrap();
    let broken = |f: &dyn Fn(&mut Glm)| {
        let mut b = m.clone();
        f(&mut b);
        Glm::restore(&b.state()).is_err()
    };
    assert!(broken(&|b| b.risk_sums.clear()));
    assert!(broken(&|b| b.cfg.se_gate = GlmSeGate::LogOdds));
    assert!(broken(&|b| b.risk_sums[0] = -1.0));
    assert!(broken(&|b| b.risk_sums[5] = -1.0));
    assert!(broken(&|b| b.risk_sums[1] = f64::NAN));
    assert!(
        !broken(&|b| b.risk_sums[1] = -1.0),
        "a mean may be negative"
    );
}

/// Refused by name off the binomial's logit, and where `max_se` withholds
/// nothing.
#[test]
fn the_setting_is_refused_where_it_does_not_fit() {
    let refusal = |c: GlmCfg| Glm::new(c).map(|_| ()).unwrap_err();
    for (family, link) in [
        (GlmFamily::Binomial, GlmLink::Probit),
        (GlmFamily::Binomial, GlmLink::CLogLog),
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Gamma, GlmLink::Log),
    ] {
        let e = refusal(GlmCfg {
            family,
            link,
            emit_se_eta: false,
            ..spec(GlmSeGate::Probability)
        });
        assert!(e.contains("se_gate") && e.contains(link.name()), "{e}");
        assert!(e.contains(family.name()), "{e}");
    }
    for c in [
        GlmCfg {
            standardize: Some(false),
            ..spec(GlmSeGate::Probability)
        },
        GlmCfg {
            fit_intercept: false,
            ..spec(GlmSeGate::Probability)
        },
    ] {
        let e = refusal(GlmCfg {
            emit_se_eta: false,
            ..c
        });
        assert!(
            e.contains("se_gate") && e.contains("standardize=True"),
            "{e}"
        );
    }
}
