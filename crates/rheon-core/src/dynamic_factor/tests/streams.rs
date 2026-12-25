//! `dynamic_factor` on whole simulated streams: its one-step squared error
//! over the later rows against that of the textbook Kalman filter at the
//! true parameters ([`dense_step`], faer's LU on the full innovation
//! covariance). A persistent factor's level is the hard case: the estimate
//! once lost it, at 1.07 to 18 times the reference's error.

use super::super::em::Stats;
use super::*;

/// A panel: its true parameters and its rows.
pub(super) struct Panel {
    pub(super) s: Shape,
    pub(super) prm: DynamicFactorParams,
    pub(super) ys: Vec<Vec<f64>>,
}

/// A word in `[0, 1)` of a stream of its own.
fn u(seed: u64, i: u64) -> f64 {
    crate::philox::u01(crate::philox::philox4x64([i, seed, 0, 0], [905, 3])[0])
}

/// `rows` rows of `n` series, loadings uniform on `(0.5, 1.5)` (a random
/// sign each with more than one factor), idiosyncratic variance 1, means 0,
/// the factors a VAR of `tr`.
pub(super) fn panel(n: usize, r: usize, tr: &[f64], rows: usize, seed: u64) -> Panel {
    let s = Shape::new(n, r, tr.len() / (r * r), true);
    let loadings = (0..n * r)
        .map(|k| {
            let k = k as u64;
            let sign = if r > 1 && u(seed, 2 * k + 1) < 0.5 {
                -1.0
            } else {
                1.0
            };
            sign * (0.5 + u(seed, 2 * k))
        })
        .collect();
    let prm = DynamicFactorParams {
        loadings,
        intercepts: vec![0.0; n],
        variances: vec![1.0; n],
        transition: tr.to_vec(),
    };
    let ys = simulate(&prm, &s, rows, 0.0, seed);
    Panel { s, prm, ys }
}

/// The diagonal VAR(1) of `phi`.
pub(super) fn diag(phi: &[f64]) -> Vec<f64> {
    let r = phi.len();
    (0..r * r)
        .map(|ij| if ij / r == ij % r { phi[ij / r] } else { 0.0 })
        .collect()
}

impl Panel {
    /// The reference: the textbook filter's predictions at the truth.
    pub(super) fn truth(&self) -> Vec<Vec<f64>> {
        let fit = self.prm.fit(self.s.n);
        let mut a = vec![0.0; self.s.m];
        let mut p = filter::start_cov(&self.s, &fit.tr);
        self.ys
            .iter()
            .map(|y| {
                let (d, pred, _) = dense_step(&self.s, &fit, &a, &p, y);
                a = d.a;
                p = d.p;
                pred
            })
            .collect()
    }

    pub(super) fn cfg(&self) -> DynamicFactorCfg {
        cfg(self.s.n, self.s.r, self.s.p, true)
    }
}

/// Each row's predictions, and the model after them.
fn run(c: DynamicFactorCfg, ys: &[Vec<f64>]) -> (Vec<Vec<f64>>, DynamicFactor) {
    let n = c.n_targets;
    let mut m = DynamicFactor::new(c).unwrap();
    let pred = ys
        .iter()
        .map(|y| m.step(&[], &as_opt(y), 1.0, 1.0).pred[..n].to_vec())
        .collect();
    (pred, m)
}

fn first_row(pred: &[Vec<f64>]) -> usize {
    pred.iter()
        .position(|p| !p[0].is_nan())
        .expect("a start accepted")
}

/// The squared error of `pred` over that of `truth` on the rows from `lo`,
/// series `of` alone or every one.
fn score(
    ys: &[Vec<f64>],
    pred: &[Vec<f64>],
    truth: &[Vec<f64>],
    lo: usize,
    of: Option<usize>,
) -> f64 {
    score_in(ys, pred, truth, lo..ys.len(), |i| of.is_none_or(|j| i == j))
}

/// [`score`] on the rows of a range and the series `of` takes.
pub(super) fn score_in(
    ys: &[Vec<f64>],
    pred: &[Vec<f64>],
    truth: &[Vec<f64>],
    rows: std::ops::Range<usize>,
    of: impl Fn(usize) -> bool,
) -> f64 {
    let sse = |p: &[Vec<f64>]| {
        oracle::sum(rows.clone().flat_map(|t| {
            (0..ys[t].len())
                .filter(|&i| of(i) && !ys[t][i].is_nan())
                .map(|i| (ys[t][i] - p[t][i]).powi(2))
                .collect::<Vec<_>>()
        }))
    };
    sse(pred) / sse(truth)
}

/// `ys` with `level` added to every series.
fn raised(ys: &[Vec<f64>], level: f64) -> Vec<Vec<f64>> {
    ys.iter()
        .map(|y| y.iter().map(|v| v + level).collect())
        .collect()
}

/// `ys` with a tenth of the values null.
fn holed(ys: &[Vec<f64>], seed: u64) -> Vec<Vec<f64>> {
    let mut k = 0;
    ys.iter()
        .map(|y| {
            y.iter()
                .map(|v| {
                    k += 1;
                    if u(seed + 7_000, k) < 0.1 {
                        f64::NAN
                    } else {
                        *v
                    }
                })
                .collect()
        })
        .collect()
}

const SEEDS: [u64; 3] = [11, 12, 13];

/// One factor of coefficient `phi` on eight series at each true mean: the
/// score under `bound`, the mean estimated variance near the truth's 1.
fn against_the_truth(phi: f64, bound: f64) {
    for seed in SEEDS {
        let panel = panel(8, 1, &[phi], 6000, seed);
        let truth = panel.truth();
        for level in [0.0, 5.0, 1e6] {
            let (pred, m) = run(panel.cfg(), &raised(&panel.ys, level));
            let pred = raised(&pred, -level);
            let got = score(&panel.ys, &pred, &truth, 3000, None);
            let s2 = m.prm.s2.iter().sum::<f64>() / 8.0;
            eprintln!("phi {phi}, seed {seed}, mean {level}: {got:.4}, variance {s2:.3}");
            assert!(got <= bound, "phi {phi}, seed {seed}, mean {level}: {got}");
            assert!((0.95..1.05).contains(&s2), "phi {phi}, seed {seed}: {s2}");
        }
    }
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_fast_factor_is_followed_as_the_truth_is() {
    against_the_truth(0.6, 1.005);
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_persistent_factor_is_followed_as_the_truth_is() {
    against_the_truth(0.98, 1.01);
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_very_persistent_factor_is_followed_as_the_truth_is() {
    against_the_truth(0.99, 1.01);
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_random_walk_is_followed_as_the_truth_is() {
    against_the_truth(1.0, 1.01);
}

/// A short form of the persistent case, for the essentials.
#[test]
fn a_persistent_factor_keeps_its_loadings() {
    let panel = panel(6, 1, &[0.98], 1500, 14);
    let (pred, m) = run(panel.cfg(), &panel.ys);
    let got = score(&panel.ys, &pred, &panel.truth(), 750, None);
    assert!(got <= 1.02, "{got}");
    // The loadings, up to the factor's sign.
    let ratio = |i: usize| m.prm.lam[i] / panel.prm.loadings[i];
    for i in 0..6 {
        assert!((0.85..1.15).contains(&ratio(i).abs()), "{i}: {}", ratio(i));
    }
}

fn several(n: usize, r: usize, tr: &[f64]) {
    for seed in SEEDS {
        let panel = panel(n, r, tr, 6000, seed);
        let (pred, _) = run(panel.cfg(), &panel.ys);
        let got = score(&panel.ys, &pred, &panel.truth(), 3000, None);
        eprintln!("n {n}, r {r}, seed {seed}: {got:.4}");
        assert!(got <= 1.01, "seed {seed}: {got}");
    }
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn three_factors_of_unlike_persistence_are_followed() {
    several(12, 3, &diag(&[0.99, 0.9, 0.3]));
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_factor_of_two_lags_is_followed() {
    several(8, 1, &[1.5, -0.52]);
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_random_walk_beside_a_fast_factor_is_followed() {
    several(10, 2, &diag(&[1.0, 0.5]));
}

#[test]
fn a_constant_on_every_series_is_added_to_its_predictions() {
    for phi in [0.98, 0.6] {
        let panel = panel(8, 1, &[phi], 1200, 11);
        let (base, _) = run(panel.cfg(), &panel.ys);
        let start = first_row(&base);
        for (level, tol) in [(1e3, 1e-10), (1e6, 1e-7), (1e9, 1e-4)] {
            let (up, _) = run(panel.cfg(), &raised(&panel.ys, level));
            assert_eq!(first_row(&up), start, "phi {phi}, {level}");
            let worst = (600..1200)
                .flat_map(|t| (0..8).map(move |i| (t, i)))
                .map(|(t, i)| (up[t][i] - level - base[t][i]).abs())
                .fold(0.0, f64::max);
            assert!(worst <= tol, "phi {phi}, {level}: {worst}");
        }
    }
}

#[test]
fn a_change_of_units_scales_its_predictions() {
    let panel = panel(8, 1, &[0.98], 1500, 12);
    let scale = [1e6, 1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let ys = raised(&panel.ys, 3.0);
    let scaled: Vec<Vec<f64>> = ys
        .iter()
        .map(|y| y.iter().zip(scale).map(|(v, c)| v * c).collect())
        .collect();
    let (a, _) = run(panel.cfg(), &ys);
    let (b, _) = run(panel.cfg(), &scaled);
    assert_eq!(first_row(&a), first_row(&b));
    for t in first_row(&a)..1500 {
        for i in 0..8 {
            close(
                b[t][i] / scale[i],
                a[t][i],
                1e-9,
                "a prediction in its units",
            );
        }
    }
}

/// The rows a model has learned when a fit first goes on trial.
fn first_fit(c: DynamicFactorCfg, ys: &[Vec<f64>]) -> usize {
    let mut m = DynamicFactor::new(c).unwrap();
    1 + ys
        .iter()
        .position(|y| {
            m.step(&[], &as_opt(y), 1.0, 1.0);
            m.start.as_ref().is_none_or(|b| b.trial.running())
        })
        .expect("a fit")
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on six streams against the filter at the truth"]
fn nulls_on_series_of_a_high_level_cost_nothing() {
    for phi in [0.6, 0.98] {
        for seed in SEEDS {
            let mut panel = panel(8, 1, &[phi], 6000, seed);
            panel.ys = holed(&panel.ys, seed);
            let truth = panel.truth();
            let (pred, _) = run(panel.cfg(), &raised(&panel.ys, 1e3));
            let trial = first_row(&pred) - first_fit(panel.cfg(), &raised(&panel.ys, 1e3));
            eprintln!("on trial for {trial} rows");
            assert!(trial <= 16, "{trial} rows on trial");
            let got = score(&panel.ys, &raised(&pred, -1e3), &truth, 3000, None);
            eprintln!("phi {phi}, seed {seed}: {got:.4}");
            assert!(got <= 1.01, "phi {phi}, seed {seed}: {got}");
        }
    }
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on three seeds against the filter at the truth"]
fn a_ragged_panel_is_fitted_a_series_at_a_time() {
    for seed in SEEDS {
        let mut panel = panel(8, 1, &[0.98], 6000, seed);
        // Series 0 enters at row 4,000 and series 1 leaves at 2,000.
        for (t, y) in panel.ys.iter_mut().enumerate() {
            if t < 4000 {
                y[0] = f64::NAN;
            }
            if t >= 2000 {
                y[1] = f64::NAN;
            }
        }
        let truth = panel.truth();
        let (pred, _) = run(panel.cfg(), &panel.ys);
        for i in (0..8).filter(|&i| i != 1) {
            let got = score(&panel.ys, &pred, &truth, 4500, Some(i));
            eprintln!("seed {seed}, series {i}: {got:.4}");
            assert!(got <= 1.01, "seed {seed}, series {i}: {got}");
        }
    }
}

#[test]
#[ignore = "extended: a simulation, 6,000 rows on six streams against the filter at the truth"]
fn a_short_memory_costs_a_persistent_factor_no_more_than_a_fast_one() {
    for (phi, bound) in [(0.98, 1.03), (0.6, 1.02)] {
        for seed in SEEDS {
            let panel = panel(8, 1, &[phi], 6000, seed);
            let c = DynamicFactorCfg {
                decay: Decay::Halflife(50.0),
                ..panel.cfg()
            };
            let (pred, _) = run(c, &panel.ys);
            let got = score(&panel.ys, &pred, &panel.truth(), 3000, None);
            eprintln!("phi {phi}, seed {seed}: {got:.4}");
            assert!(got <= bound, "phi {phi}, seed {seed}: {got}");
        }
    }
}

#[test]
#[ignore = "extended: a simulation, 20,000 rows of the textbook filter"]
fn the_residual_degrees_of_freedom_give_the_true_variances() {
    // The filter at the truth, so only the statistics are on trial. Each
    // estimate's standard error is about 1%.
    let panel = panel(8, 1, &[0.98], 20_000, 21);
    let s = panel.s;
    let fit = panel.prm.fit(s.n);
    let mut st = Stats::new(&s);
    let mut a = vec![0.0; s.m];
    let mut p = filter::start_cov(&s, &fit.tr);
    for y in &panel.ys {
        let (d, _, _) = dense_step(&s, &fit, &a, &p, y);
        a = d.a;
        p = d.p;
        st.add(&s, 1.0, y, &a, &p, &fit);
    }
    for i in 0..s.n {
        let got = st.rss[i] / (st.vi[i] - st.lev[i]);
        assert!((0.95..1.05).contains(&got), "series {i}: {got}");
        // Counting the rows and not the degrees of freedom reads low by the
        // share the leverage takes.
        assert!(st.lev[i] > 0.02 * st.vi[i], "series {i}: {}", st.lev[i]);
    }
}

/// The bits of every number a state holds.
pub(super) fn bits(m: &DynamicFactor) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

#[test]
fn a_row_whose_var_is_not_stable_moves_nothing_past_its_sums() {
    // This stream's VAR step leaves the unit circle on over a tenth of its
    // rows.
    let panel = panel(8, 1, &[1.0], 2500, 19);
    let c = DynamicFactorCfg {
        smooth_lag: Some(2),
        ..panel.cfg()
    };
    let mut m = DynamicFactor::new(c).unwrap();
    let (mut taken, mut refused) = (0, 0);
    for y in &panel.ys {
        if !m.started() {
            m.step(&[], &as_opt(y), 1.0, 1.0);
            continue;
        }
        // The state after the row's update and its adds, before the M-step.
        let mut k = Row::default();
        let mut after = m.clone();
        let mut out = vec![0.0; m.n_out()];
        assert!(m.read(&as_opt(y), &mut out, &mut k, 0.0));
        let ring = after.ring.as_mut().unwrap();
        ring.link(&panel.s, &m.prm, &m.a, &m.p, &mut k.link, &mut k.back);
        ring.filtered();
        after.a.clone_from(&k.a);
        after.p.clone_from(&k.p);
        after.w += 1.0;
        after.wt.iter_mut().for_each(|v| *v += 1.0);
        after.stats.add(&panel.s, 1.0, y, &k.a, &k.p, &m.prm);
        let mut next = after.clone();
        let took = next.maximize(&panel.s, &mut k.em, &mut k.power);
        m.step(&[], &as_opt(y), 1.0, 1.0);
        assert_eq!(bits(&m), bits(if took { &next } else { &after }));
        if took {
            taken += 1;
            assert_ne!(bits(&next), bits(&after));
        } else {
            refused += 1;
        }
    }
    eprintln!("{taken} steps taken, {refused} refused");
    assert!(
        taken > 1000 && refused > 100,
        "{taken} taken, {refused} refused"
    );
}

/// A panel whose series 3 is the factor itself to 1e-3 on the start's 16
/// rows and an ordinary series after, the 16 rows as a start's buffer, and
/// the start those rows give with no floor on its degrees of freedom.
fn trapped(phi: f64, seed: u64) -> (Panel, Vec<f64>, start::Fitted) {
    // The factor: a ninth series that is nothing else.
    let mut wide = panel(9, 1, &[phi], 6000, seed);
    wide.prm.loadings[8] = 1.0;
    wide.prm.variances[8] = 1e-300;
    let mut ys = simulate(&wide.prm, &wide.s, 6000, 0.0, seed);
    let s = Shape::new(8, 1, 1, true);
    for (t, y) in ys.iter_mut().enumerate() {
        let f = y.pop().unwrap();
        if t < 16 {
            y[3] = wide.prm.loadings[3] * f + 1e-3 * (u(seed, 90_000 + t as u64) - 0.5);
        }
    }
    let prm = DynamicFactorParams {
        loadings: wide.prm.loadings[..8].to_vec(),
        intercepts: vec![0.0; 8],
        variances: vec![1.0; 8],
        transition: vec![phi],
    };
    let rows: Vec<f64> = ys[..16]
        .iter()
        .flat_map(|y| [1.0, 1.0, 0.0].into_iter().chain(y.iter().copied()))
        .collect();
    let acc = start::fit(&s, &rows, f64::NEG_INFINITY).expect("the trapped start");
    (Panel { s, prm, ys }, rows, acc)
}

const TRAPS: [(f64, u64); 4] = [(0.98, 31), (0.98, 32), (0.6, 31), (0.6, 32)];

#[test]
#[ignore = "extended: a simulation, 6,000 rows on four streams against the filter at the truth"]
fn a_variance_near_zero_is_left() {
    for (phi, seed) in TRAPS {
        let (panel, _, acc) = trapped(phi, seed);
        let truth = panel.truth();
        assert!(acc.params.s2[3] < 0.01, "{}", acc.params.s2[3]);
        let begin = |ems: bool| {
            let mut m = DynamicFactor::new(panel.cfg()).unwrap();
            m.prm = acc.params.clone();
            m.stats = acc.stats.clone();
            if ems {
                // No degrees of freedom left, on any row: EM's own step.
                m.stats.lev.fill(f64::INFINITY);
            }
            m.a = acc.a.clone();
            m.p = acc.p.clone();
            m.w = 16.0;
            m.wt.fill(16.0);
            m.start = None;
            let mut early = 0.0;
            let mut pred = vec![vec![f64::NAN; 8]; 16];
            for (t, y) in panel.ys.iter().enumerate().skip(16) {
                pred.push(m.step(&[], &as_opt(y), 1.0, 1.0).pred[..8].to_vec());
                if t == 200 {
                    early = m.prm.s2[3];
                }
            }
            let got = score(&panel.ys, &pred, &truth, 3000, None);
            eprintln!(
                "phi {phi}, seed {seed}, EM's {ems}: {early:.2e} at row 200, {:.2e} at the end, {got:.4}",
                m.prm.s2[3]
            );
            (early, m.prm.s2[3], got)
        };
        let (early, last, got) = begin(false);
        assert!(early > 0.5 && (0.9..1.1).contains(&last), "{early}, {last}");
        assert!(got <= 1.01, "{got}");
        let (_, last, got) = begin(true);
        assert!(last < 0.01 && got > 1.05, "EM's step: {last}, {got}");
    }
}

#[test]
fn a_start_that_spends_its_factor_on_one_series_waits() {
    for (phi, seed) in TRAPS {
        let (panel, rows, acc) = trapped(phi, seed);
        assert!(acc.stats.least_dof() < 1.5, "{}", acc.stats.least_dof());
        assert!(matches!(
            start::fit(&panel.s, &rows, start::MIN_RESIDUAL_DOF),
            Err(start::Held::FittedExactly)
        ));
        // The model reads the same threshold: it starts at a later try, with
        // the hold named until then.
        let mut m = DynamicFactor::new(panel.cfg()).unwrap();
        let mut start = None;
        for (t, y) in panel.ys[..600].iter().enumerate() {
            m.step(&[], &as_opt(y), 1.0, 1.0);
            if t == 15 {
                assert_eq!(m.own_reason(), Reason::SeriesFittedExactly);
            }
            if m.started() && start.is_none() {
                start = Some(t);
            }
        }
        assert!(start.is_some_and(|t| t > 15), "{start:?}");
    }
}

#[test]
fn a_total_beside_its_parts_is_named_and_the_parts_alone_start() {
    for seed in [9701, 9702, 9703] {
        let parts = panel(5, 1, &[0.9], 200, seed);
        let noise = |t: usize| u(seed, 1 << 32 | t as u64) - 0.5;
        // The sixth series: the total, the total rounded, a copy of the first.
        let sixth = |k: usize, t: usize, y: &[f64]| match k {
            0 => y.iter().sum(),
            1 => y.iter().sum::<f64>() + 0.01 * noise(t),
            _ => y[0],
        };
        for k in 0..3 {
            let mut m = DynamicFactor::new(cfg(6, 1, 1, true)).unwrap();
            for (t, y) in parts.ys.iter().enumerate() {
                let mut y = y.clone();
                y.push(sixth(k, t, &y));
                m.step(&[], &as_opt(&y), 1.0, 1.0);
                if t == 3 {
                    // Four rows span no six series, whatever they are.
                    assert_eq!(m.own_reason(), Reason::NotIdentified, "{k}");
                }
            }
            assert!(!m.started(), "seed {seed}, series {k}");
            assert_eq!(
                m.own_reason(),
                Reason::SeriesFittedExactly,
                "seed {seed}, {k}"
            );
        }
        let (_, m) = run(parts.cfg(), &parts.ys);
        assert!(m.started(), "seed {seed}: the parts alone");
    }
}

#[test]
fn a_model_starts_on_either_side_of_four_degrees_of_freedom_as_the_rule_says() {
    // Six series on two factors: the first try that passes every other check
    // often leaves a series about 4.
    let (mut under, mut over) = (f64::NEG_INFINITY, f64::INFINITY);
    for seed in 0..60 {
        let panel = panel(6, 2, &diag(&[0.9, 0.5]), 20, seed);
        let rows: Vec<f64> = panel
            .ys
            .iter()
            .flat_map(|y| [1.0, 1.0, 0.0].into_iter().chain(y.iter().copied()))
            .collect();
        let Ok(acc) = start::fit(&panel.s, &rows, f64::NEG_INFINITY) else {
            continue;
        };
        let dof = acc.stats.least_dof();
        let held = start::fit(&panel.s, &rows, start::MIN_RESIDUAL_DOF).is_err();
        assert_eq!(held, dof <= 4.0, "seed {seed}: {dof}");
        if held {
            under = under.max(dof);
        } else {
            over = over.min(dof);
        }
    }
    eprintln!("the nearest under 4: {under:.3}; over: {over:.3}");
    assert!(under > 3.0 && over < 5.0, "{under}, {over}");
}

#[test]
fn without_an_intercept_the_origin_stays_at_zero() {
    let panel = panel(6, 1, &[0.98], 900, 16);
    let c = DynamicFactorCfg {
        fit_intercept: false,
        ..panel.cfg()
    };
    let (pred, m) = run(c, &panel.ys);
    assert!(m.stats.ybar.iter().chain(&m.stats.fbar).all(|v| *v == 0.0));
    assert!(m.prm.mu.iter().all(|v| *v == 0.0));
    assert!(m.stats.aa[1] != 0.0, "the factor's sum is not taken out");
    let got = score(&panel.ys, &pred, &panel.truth(), 450, None);
    assert!(got <= 1.03, "{got}");
}

#[test]
fn a_zero_weight_first_row_changes_nothing() {
    let panel = panel(5, 1, &[0.98], 300, 17);
    let (mut a, mut b) = (
        DynamicFactor::new(panel.cfg()).unwrap(),
        DynamicFactor::new(panel.cfg()).unwrap(),
    );
    a.step(&[], &as_opt(&[9.0; 5]), 0.0, 0.0);
    for y in &panel.ys {
        let (x, z) = (
            a.step(&[], &as_opt(y), 1.0, 1.0),
            b.step(&[], &as_opt(y), 1.0, 1.0),
        );
        assert!(
            x.pred
                .iter()
                .zip(&z.pred)
                .all(|(x, z)| x.to_bits() == z.to_bits())
        );
    }
    assert!(a.started());
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn a_series_forgotten_keeps_its_line_and_is_fitted_again_when_it_returns() {
    // Under a half-life of 1 a series null for 1,200 rows weighs exactly 0.
    let panel = panel(8, 1, &[0.9], 2200, 18);
    let c = DynamicFactorCfg {
        decay: Decay::Halflife(200.0),
        ..panel.cfg()
    };
    let (_, mut m) = run(c, &panel.ys[..600]);
    let s = panel.s;
    let forget = |v: &mut [f64]| v.fill(0.0);
    forget(&mut m.stats.vi[..1]);
    forget(&mut m.stats.ybar[..1]);
    forget(&mut m.stats.fbar[..1]);
    forget(&mut m.stats.cyf[..1]);
    forget(&mut m.stats.myy[..1]);
    forget(&mut m.stats.gff[..1]);
    forget(&mut m.stats.rss[..1]);
    forget(&mut m.stats.lev[..1]);
    forget(&mut m.stats.sqi[..1]);
    assert_eq!(s.r, 1);
    // Series 0 null: its fit stands, written in each row's factors, so its
    // common component keeps following the factor the others read.
    let level = |m: &DynamicFactor| m.prm.mu[0] + m.prm.lam[0] * m.a[0];
    let mut worst: f64 = 0.0;
    for y in &panel.ys[600..1400] {
        let mut y = y.clone();
        y[0] = f64::NAN;
        let kept = m.prm.clone();
        m.step(&[], &as_opt(&y), 1.0, 1.0);
        // Series 1's line against series 0's: both are lines in the factor,
        // so their relation is free of its coordinates.
        assert_eq!(m.prm.s2[0], kept.s2[0]);
        let common = panel.prm.loadings[0] / panel.prm.loadings[1];
        worst = worst.max((level(&m) - common * (m.prm.mu[1] + m.prm.lam[1] * m.a[0])).abs());
    }
    assert!(worst < 1.0, "{worst}");
    // It returns: its fit moves with its first row, its variance is not 0
    // past its second, and 800 rows later it is the truth's again.
    for (t, y) in panel.ys[1400..].iter().enumerate() {
        let kept = m.prm.s2[0];
        m.step(&[], &as_opt(y), 1.0, 1.0);
        if t == 0 {
            assert_ne!(m.prm.s2[0], kept);
        }
        if t >= 2 {
            assert!(m.prm.s2[0] > 1e-3, "row {t}: {}", m.prm.s2[0]);
        }
    }
    let ratio = m.prm.lam[0] / m.prm.lam[1] / (panel.prm.loadings[0] / panel.prm.loadings[1]);
    assert!((0.8..1.25).contains(&ratio), "{ratio}");
}
