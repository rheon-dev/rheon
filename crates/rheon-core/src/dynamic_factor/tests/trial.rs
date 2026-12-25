//! The test of `dynamic_factor`'s start ([`super::super::trial`]): its null
//! against scipy's Student density and sums formed from the rows, its
//! evidence replayed by the textbook filter, the fit on trial against a
//! started model, what starts the model and what holds it, and how often
//! independent series start one.

use super::super::em::Stats;
use super::super::trial::{START_LEVEL, Trial, ln_student};
use super::streams::{bits, diag, panel};
use super::*;

/// The model's start, which waits.
fn start(m: &DynamicFactor) -> &start::Start {
    m.start.as_ref().expect("a start that waits")
}

fn trial(m: &mut DynamicFactor) -> &mut Trial {
    &mut m.start.as_mut().expect("a start that waits").trial
}

/// The model fed `rows`, each at a clock step of 1 and weight 1.
fn fed(c: DynamicFactorCfg, rows: &[Vec<f64>]) -> DynamicFactor {
    let mut m = DynamicFactor::new(c).unwrap();
    for y in rows {
        m.step(&[], &as_opt(y), 1.0, 1.0);
    }
    m
}

/// `scipy.stats.t.logpdf(d, k - own, scale=sqrt(ss (1 + own / k) / (k -
/// own)))`, scipy 1.18.1.
#[test]
fn a_series_next_value_has_students_density() {
    for (d, k, ss, own, want) in [
        (0.7, 2.0, 0.5, 1.0, -1.5036823016922358),
        (-3.0, 9.0, 12.5, 1.0, -3.4739633629861135),
        (0.4, 1.0, 2.0, 0.0, -1.568264517265501),
        (25.0, 40.0, 30.0, 0.0, -63.99182285287296),
        (1.5, 3.7, 4.2, 1.0, -2.001175962388821),
    ] {
        close(ln_student(d, k, ss, own), want, 1e-14, "ln t");
    }
}

/// Rows, each a weight and its series' values.
type Weighted = Vec<(f64, Vec<f64>)>;

/// Rows of three series with holes, their weights, and the sums of each
/// series over the rows that observe it: count, mean, sum of squares.
fn holed(intercept: bool) -> (Weighted, Vec<[f64; 3]>) {
    let mut d = Draws(961);
    let rows: Weighted = (0..40)
        .map(|t| {
            let y = (0..3)
                .map(|i| {
                    let v = 5.0 * i as f64 + (1.0 + i as f64) * d.next();
                    if (t + i) % (5 + i) == 0 { f64::NAN } else { v }
                })
                .collect();
            (0.25 + (t % 7) as f64, y)
        })
        .collect();
    let sums = (0..3)
        .map(|i| {
            let v: Vec<f64> = rows
                .iter()
                .map(|(_, y)| y[i])
                .filter(|v| !v.is_nan())
                .collect();
            let c = v.len() as f64;
            if intercept {
                [
                    c,
                    oracle::sum(v.iter().copied()) / c,
                    oracle::centred_comoment(&v, &v) / c,
                ]
            } else {
                [c, 0.0, oracle::dot(v.iter().map(|x| (*x, *x)))]
            }
        })
        .collect();
    (rows, sums)
}

#[test]
fn the_exact_nulls_sums_are_the_rows_own() {
    for intercept in [true, false] {
        let s = Shape::new(3, 1, 1, intercept);
        let (rows, want) = holed(intercept);
        let mut t = Trial::new(&s);
        rows.iter().for_each(|(_, y)| t.learn(&s, y));
        for (i, [c, mean, ss]) in want.into_iter().enumerate() {
            assert_eq!(t.count[i], c);
            close(t.mean[i], mean, 1e-14, "mean");
            close(t.ss[i], ss, 1e-13, "sum of squares");
        }
        if !intercept {
            assert_eq!(t.mean, vec![0.0; 3]);
        }
    }
}

/// The fit's own sums of one series each: weight, mean, spread, squared
/// weights.
fn own_sums(vi: &[f64], ybar: &[f64], myy: &[f64], sqi: &[f64]) -> Stats {
    Stats {
        vi: vi.to_vec(),
        ybar: ybar.to_vec(),
        myy: myy.to_vec(),
        sqi: sqi.to_vec(),
        ..Stats::default()
    }
}

#[test]
fn the_null_is_the_better_of_the_two_predictions_of_the_series_a_row_observes() {
    for (intercept, own) in [(true, 1.0), (false, 0.0)] {
        let s = Shape::new(3, 1, 1, intercept);
        let (rows, _) = holed(intercept);
        let mut t = Trial::new(&s);
        rows.iter().for_each(|(_, y)| t.learn(&s, y));
        let y = [0.3, 4.0, 11.0];
        let ones = [1.0; 3];
        let exact = |on: &[usize]| -> f64 {
            on.iter()
                .map(|&i| ln_student(y[i] - t.mean[i], t.count[i], t.ss[i], own))
                .sum()
        };
        // The fit's sums: a Kish count of 6² / 9 = 4, the variance `M / V`.
        let alike = |on: &[usize], var: f64| -> f64 {
            on.iter()
                .map(|&i| ln_student(y[i] - y[i], 4.0, 4.0 * var, own))
                .sum()
        };
        let fit = |var: f64| own_sums(&[6.0; 3], &y, &[6.0 * var; 3], &[9.0; 3]);
        let all = [0, 1, 2];
        // Their means at the row itself: a narrow spread predicts it better
        // than the rows' own sums do, a wide one worse.
        assert!(alike(&all, 0.01) > exact(&all) && alike(&all, 1e6) < exact(&all));
        close(
            t.ln_null(&s, &fit(0.01), &ones, &y),
            alike(&all, 0.01),
            1e-14,
            "the fit's own sums",
        );
        close(
            t.ln_null(&s, &fit(1e6), &ones, &y),
            exact(&all),
            1e-14,
            "the exact null",
        );
        // A series not observed, and one the fit's density leaves out.
        let hole = [y[0], f64::NAN, y[2]];
        close(
            t.ln_null(&s, &fit(1e6), &ones, &hole),
            exact(&[0, 2]),
            1e-14,
            "a hole",
        );
        for none in [0.0, f64::NAN] {
            close(
                t.ln_null(&s, &fit(1e6), &[1.0, 1.0, none], &y),
                exact(&[0, 1]),
                1e-14,
                "no variance",
            );
        }
        // Sums a decay has taken to nothing leave the exact null.
        let gone = own_sums(&[0.0; 3], &y, &[0.0; 3], &[0.0; 3]);
        close(
            t.ln_null(&s, &gone, &ones, &y),
            exact(&all),
            1e-14,
            "sums of nothing",
        );
        assert_eq!(t.ln_null(&s, &fit(1.0), &ones, &[f64::NAN; 3]), 0.0);
    }
}

#[test]
fn the_evidence_takes_the_ratio_at_the_rows_power() {
    let mut t = Trial::new(&Shape::new(3, 1, 1, true));
    t.evidence = 2.0;
    t.score(0.25, -3.0, -5.0);
    close(t.evidence, 2.0 * f64::exp(0.5), 1e-15, "a quarter's power");
    t.evidence = 2.0;
    t.score(1.0, -5.0, -3.0);
    close(t.evidence, 2.0 * f64::exp(-2.0), 1e-15, "the whole of it");
    // No number is no evidence, and what is lost stays lost.
    for (q, p) in [
        (f64::NAN, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    ] {
        t.evidence = 2.0;
        t.score(1.0, q, p);
        assert_eq!(t.evidence, 0.0);
        t.score(1.0, f64::INFINITY, 0.0);
        assert_eq!(t.evidence, 0.0);
    }
}

/// A start that has buffered rows of these weights, each after a decay.
fn weighed(rows: &[(f64, f64)]) -> start::Start {
    let s = Shape::new(2, 1, 1, true);
    let mut b = start::Start::new(&s);
    for (w, f) in rows {
        b.push(&s, &[0.0, 1.0], *w, *f, 4);
    }
    b
}

#[test]
fn a_row_is_scored_at_its_weight_against_the_earlier_rows_mean_weight() {
    // Weights 1, 4 and 2, each half gone by the next row: at a row whose own
    // step halves them again they are 1/8, 1 and 1.
    let b = weighed(&[(1.0, 1.0), (4.0, 0.5), (2.0, 0.5)]);
    let mean =
        oracle::dot([(0.125, 0.125), (1.0, 1.0), (1.0, 1.0)]) / oracle::sum([0.125, 1.0, 1.0]);
    assert!(mean > 0.9 && mean < 1.0);
    close(b.power(0.25, 0.5), 0.25 / mean, 1e-15, "a light row");
    // At the mean weight the power reaches 1 and stays: the row's own weight
    // is in neither sum.
    assert!(b.power(0.99 * mean, 0.5) < 1.0);
    for w in [1.01 * mean, 2.0, 1e100] {
        assert_eq!(b.power(w, 0.5), 1.0);
    }
    // The first row on trial after a single one, and its scale.
    let one = weighed(&[(3.0, 1.0)]);
    close(one.power(1.0, 1.0), 1.0 / 3.0, 1e-15, "against one row");
    assert_eq!(one.power(3.0, 1.0), 1.0);
    // Equal weights score whole at every decay.
    let mut rows = Vec::new();
    for t in 0..40 {
        rows.push((1.0, 0.9));
        for f in [1.0, 0.9, 0.0] {
            assert_eq!(weighed(&rows).power(1.0, f), 1.0, "row {t}, decay {f}");
        }
    }
}

#[test]
fn a_power_is_above_0_and_at_most_1_at_every_weight_and_gap() {
    use crate::model::WEIGHT_FLOOR;
    let ends = [WEIGHT_FLOOR, 1.0, 1.0 / WEIGHT_FLOOR];
    let decays = [0.0, f64::from_bits(1), 1e-200, 0.5, 1.0];
    for first in ends {
        for second in ends {
            for f in decays {
                let b = weighed(&[(first, 1.0), (second, f)]);
                for w in ends {
                    for step in decays {
                        let power = b.power(w, step);
                        assert!(
                            power > 0.0 && power <= 1.0,
                            "{first} {second} {f} {w} {step}: {power}"
                        );
                        // A gap that takes the earlier rows to nothing.
                        assert!(step > 0.0 || power == 1.0);
                    }
                }
            }
        }
    }
}

#[test]
fn a_heavy_row_holds_the_trial_down_only_until_the_decay_has_taken_it() {
    let rows = 700;
    let mut p = panel(8, 1, &[0.98], rows, 9611);
    p.ys = simulate(&p.prm, &p.s, rows, 0.0, 9611);
    let starts = |decay: Decay, heavy: f64| -> Option<usize> {
        let mut m = DynamicFactor::new(DynamicFactorCfg {
            decay,
            ..cfg(8, 1, 1, true)
        })
        .unwrap();
        p.ys.iter().enumerate().position(|(t, y)| {
            let w = if t == 2 { heavy } else { 1.0 };
            m.step(&[], &as_opt(y), 1.0, w);
            m.started()
        })
    };
    let hl = Decay::Halflife(50.0);
    let even = starts(hl, 1.0).expect("a strong factor");
    let heavy = starts(hl, 1000.0).expect("the heavy row is taken by the decay");
    let kept = starts(Decay::Lam(1.0), 1000.0);
    eprintln!("even {even}, heavy {heavy}, without a half-life {kept:?}");
    assert!(even < 40, "{even}");
    // Ten half-lives after it the heavy row weighs what one of the others
    // does.
    assert!(heavy < 2 + 10 * 50, "{heavy}");
    // Without a half-life it is the panel's one row of any weight, for good.
    assert_eq!(kept, None);
}

#[test]
fn the_fits_share_one_level_and_it_is_reached_at_its_inverse() {
    let mut t = Trial::new(&Shape::new(2, 1, 1, true));
    assert!(!t.running() && !t.shown());
    let mut given = 0.0;
    for j in 1..=1000 {
        t.begin();
        assert!(t.running());
        assert_eq!(t.fits, j);
        given += 1.0 / (f64::from(j) * (f64::from(j) + 1.0));
        close(t.evidence, given, 1e-14, "the shares given out");
    }
    // Together 1 less the shares not given: 1 - 1/1001.
    close(t.evidence, 1000.0 / 1001.0, 1e-13, "their sum");
    assert_eq!(START_LEVEL, 0.001);
    t.evidence = 1000.0;
    assert!(t.shown());
    t.evidence = 1000.0_f64.next_down();
    assert!(!t.shown());
}

/// The evidence after each row of a trial, by a second computation: the
/// fit's density by the textbook filter (the innovations' covariance in
/// full, faer's LU), the null's from every row so far.
fn replay(c: &DynamicFactorCfg, rows: &[(f64, f64, Vec<f64>)]) -> usize {
    let s = c.shape();
    let own = f64::from(u8::from(s.intercept));
    let mut m = DynamicFactor::new(c.clone()).unwrap();
    let mut scored = 0;
    for (t, (w, step, y)) in rows.iter().enumerate() {
        let before = m.clone();
        m.step(&[], &as_opt(y), *step, *w);
        let on = before.start.as_ref().is_some_and(|b| b.trial.running());
        if !on {
            continue;
        }
        let (_, _, ln_q) = dense_step(&s, &before.prm, &before.a, &before.p, y);
        // Each series' rows before this one: values, weights decayed to the
        // last of them, weights as given.
        let (mut exact, mut alike) = (0.0, 0.0);
        for i in (0..s.n).filter(|&i| !y[i].is_nan()) {
            let mut decay = 1.0;
            let mut seen = Vec::new();
            for (w, step, y) in rows[..t].iter().rev() {
                if !y[i].is_nan() {
                    seen.push((y[i], w * decay));
                }
                decay *= c.decay.factor(*step);
            }
            let line = |of: &dyn Fn(f64) -> f64| {
                let v = oracle::sum(seen.iter().map(|x| of(x.1)));
                let sq = oracle::sum(seen.iter().map(|x| of(x.1).powi(2)));
                let mean = own * oracle::dot(seen.iter().map(|x| (of(x.1), x.0))) / v;
                let ss = oracle::sum(seen.iter().map(|x| of(x.1) * (x.0 - mean).powi(2)));
                let k = v * v / sq;
                ln_student(y[i] - mean, k, k * ss / v, own)
            };
            exact += line(&|_| 1.0);
            alike += line(&|w| w);
        }
        // The rows before this one, their weights decayed to it.
        let mut decay = 1.0;
        let mut omega = Vec::new();
        for r in (0..t).rev() {
            decay *= c.decay.factor(rows[r + 1].1);
            omega.push(rows[r].0 * decay);
        }
        let mean = oracle::dot(omega.iter().map(|w| (*w, *w))) / oracle::sum(omega);
        let was = &before.start.as_ref().unwrap().trial;
        let want = was.evidence * f64::exp((w / mean).min(1.0) * (ln_q - f64::max(exact, alike)));
        scored += 1;
        match m.start.as_ref() {
            // The evidence with the share of the fit that started it, if the
            // fit passed.
            None => {
                let j = f64::from(was.fits + 1);
                assert!(
                    want * (1.0 + 1e-7) >= 1000.0 - 1.0 / (j * (j + 1.0)),
                    "row {t}: started at {want}"
                );
            }
            // A new fit adds its share once the row is scored.
            Some(b) if b.trial.fits > was.fits => {
                let j = f64::from(b.trial.fits);
                close(
                    b.trial.evidence,
                    want + 1.0 / (j * (j + 1.0)),
                    1e-7,
                    "evidence",
                );
            }
            Some(b) => close(b.trial.evidence, want, 1e-7, "evidence"),
        }
    }
    assert!(m.started(), "the evidence reaches its level");
    scored
}

#[test]
fn the_evidence_is_the_textbook_filters_density_over_the_nulls() {
    // A weak persistent factor, so that the trial lasts; weights, holes and a
    // decay each on their own and together.
    let mut tr = panel(8, 1, &[0.98], 400, 31);
    let weak = |v: &mut Vec<f64>| v.iter_mut().for_each(|x| *x *= 0.2);
    weak(&mut tr.prm.loadings);
    let ys = simulate(&tr.prm, &tr.s, 400, 0.0, 31);
    let holes = simulate(&tr.prm, &tr.s, 400, 0.15, 31);
    let mut d = Draws(32);
    let ws: Vec<f64> = (0..400).map(|_| f64::exp(0.7 * d.next())).collect();
    let rows = |ys: &[Vec<f64>], weighted: bool| -> Vec<(f64, f64, Vec<f64>)> {
        ys.iter()
            .zip(&ws)
            .map(|(y, w)| (if weighted { *w } else { 1.0 }, 1.0, y.clone()))
            .collect()
    };
    let hl = Decay::Halflife(60.0);
    let mut scored = 0;
    for (rows, decay, intercept) in [
        (rows(&ys, false), Decay::Lam(1.0), true),
        (rows(&ys, true), Decay::Lam(1.0), true),
        (rows(&holes, true), hl, true),
        (rows(&holes, false), hl, false),
    ] {
        let c = DynamicFactorCfg {
            decay,
            ..cfg(8, 1, 1, intercept)
        };
        scored += replay(&c, &rows);
    }
    assert!(scored >= 50, "{scored} rows scored");
}

#[test]
fn a_fit_on_trial_runs_as_a_started_model_does() {
    // The model at its first fit, beside the same one started by hand; a
    // smoother, a decay, and a gap of forty half-lives in the trial, which
    // both take as far as the rows the fit needs.
    let weak = weak_panel(8, 0.98, 41);
    let c = DynamicFactorCfg {
        decay: Decay::Halflife(40.0),
        ..cfg(8, 1, 1, true)
    };
    let mut m = DynamicFactor::new(c).unwrap();
    let mut rows = weak.iter();
    while !m.start.as_ref().is_some_and(|b| b.trial.running()) {
        m.step(&[], &as_opt(rows.next().unwrap()), 1.0, 1.0);
    }
    let mut by_hand = m.clone();
    by_hand.start = None;
    let fits = start(&m).trial.fits;
    let mut both = 0;
    for (t, y) in rows.enumerate() {
        let step = if t == 6 { 1600.0 } else { 1.0 };
        let w = 1.0 + (t % 3) as f64;
        let out = m.step(&[], &as_opt(y), step, w);
        assert!(out.pred.iter().all(|v| v.is_nan()), "reported on trial");
        let want = by_hand.step(&[], &as_opt(y), step, w);
        assert!(want.pred.iter().all(|v| !v.is_nan()));
        if m.started() || start(&m).trial.fits > fits {
            break;
        }
        assert_eq!(m.prm, by_hand.prm, "row {t}");
        assert_eq!(m.stats, by_hand.stats, "row {t}");
        assert_eq!((&m.a, &m.p), (&by_hand.a, &by_hand.p), "row {t}");
        both += 1;
    }
    assert!(both > 10, "{both} rows on trial, the gap in them");
    // The weight reported is the clock's until the start: the gap leaves it
    // the rows after it.
    assert!(m.w < by_hand.w, "{} {}", m.w, by_hand.w);
}

/// 400 rows of `n` series on one factor of coefficient `phi` and variance
/// 1, loadings half those of [`panel`].
fn weak_panel(n: usize, phi: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut p = panel(n, 1, &[phi], 1, seed);
    let unit = 0.5 * (1.0 - phi * phi).sqrt();
    p.prm.loadings.iter_mut().for_each(|v| *v *= unit);
    simulate(&p.prm, &p.s, 400, 0.0, seed)
}

#[test]
fn a_row_that_forms_no_update_leaves_the_evidence() {
    let mut m = DynamicFactor::new(cfg(8, 1, 1, true)).unwrap();
    for y in &weak_panel(8, 0.98, 41) {
        if m.start.as_ref().is_some_and(|b| b.trial.running()) {
            break;
        }
        m.step(&[], &as_opt(y), 1.0, 1.0);
    }
    assert!(start(&m).trial.running());
    let held = start(&m).trial.evidence;
    assert!(held > 0.0);
    // A covariance with no factor.
    m.p.fill(f64::NAN);
    m.step(&[], &[Some(0.1); 8], 1.0, 1.0);
    assert_eq!(start(&m).trial.evidence, held);
}

/// The buffer's rows as [`start::fit`] reads them.
fn buffered(m: &DynamicFactor) -> Vec<f64> {
    start(m).rows.iter().copied().collect()
}

#[test]
fn the_start_is_the_fit_of_every_row_up_to_the_one_that_shows_the_factors() {
    let ys = weak_panel(8, 0.9, 44);
    let c = cfg(8, 1, 1, true);
    let mut m = DynamicFactor::new(c.clone()).unwrap();
    for (t, y) in ys.iter().enumerate() {
        let before = m.clone();
        let out = m.step(&[], &as_opt(y), 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_nan()), "row {t}");
        if !m.started() {
            if start(&m).trial.running() {
                assert!(!start(&m).trial.shown());
                assert_eq!(m.own_reason(), Reason::NotIdentified);
            }
            continue;
        }
        assert!(start(&before).trial.running(), "a fit that was on trial");
        assert!(
            start(&before).next_try > t as u64 + 1,
            "between two tries, so the evidence starts it"
        );
        let mut rows = buffered(&before);
        rows.extend([1.0, 1.0, 0.0]);
        rows.extend(y);
        let want = start::fit(&m.shape(), &rows, start::MIN_RESIDUAL_DOF).unwrap();
        assert_eq!(m.prm, want.params);
        assert_eq!(m.stats, want.stats);
        assert_eq!((&m.a, &m.p), (&want.a, &want.p));
        assert_eq!(m.own_reason(), Reason::None);
        assert!(m.step(&[], &as_opt(&ys[t + 1]), 1.0, 1.0).pred[0].is_finite());
        assert_eq!(m.state_bytes(), c.fixed_bytes().unwrap());
        return;
    }
    panic!("never started");
}

#[test]
fn a_later_fit_takes_the_place_of_the_one_on_trial_and_goes_on_with_its_evidence() {
    let ys = weak_panel(8, 0.98, 45);
    let mut m = DynamicFactor::new(cfg(8, 1, 1, true)).unwrap();
    let mut replaced = 0;
    for y in &ys {
        let before = m.clone();
        m.step(&[], &as_opt(y), 1.0, 1.0);
        if m.started() {
            break;
        }
        let (was, is) = (&start(&before).trial, &start(&m).trial);
        if is.fits > was.fits {
            assert_eq!(start(&before).next_try, start(&m).seen);
            assert_eq!(start(&m).next_try, 2 * start(&m).seen);
            let want = start::fit(&m.shape(), &buffered(&m), start::MIN_RESIDUAL_DOF).unwrap();
            assert_eq!(m.prm, want.params);
            assert_eq!((&m.a, &m.p), (&want.a, &want.p));
            replaced += usize::from(was.running());
        }
    }
    assert!(replaced >= 1, "{replaced}");
}

/// A model of six series, the sixth the sum of the others and noise, with a
/// fit on trial, and the same rows with the total exact, which no fit
/// passes: put in the buffer, they fail every later try.
fn on_trial_with_no_fit_to_follow() -> (DynamicFactor, Vec<Vec<f64>>, usize) {
    let mut d = Draws(9701);
    let parts = panel(5, 1, &[0.9], 200, 9701).ys;
    let with = |y: &[f64], noise: f64| {
        let mut y = y.to_vec();
        y.push(y.iter().sum::<f64>() + noise);
        y
    };
    let mut m = DynamicFactor::new(cfg(6, 1, 1, true)).unwrap();
    let mut t = 0;
    while !m.start.as_ref().is_some_and(|b| b.trial.running()) {
        m.step(&[], &as_opt(&with(&parts[t], 3.0 * d.next())), 1.0, 1.0);
        t += 1;
    }
    let exact: Vec<Vec<f64>> = parts.iter().map(|y| with(y, 0.0)).collect();
    m.start.as_mut().unwrap().rows = exact[..t]
        .iter()
        .flat_map(|y| [1.0, 1.0, 0.0].iter().chain(y).copied())
        .collect();
    (m, exact, t)
}

/// `m` and the same model started by hand, each a row on.
fn beside_a_started_one(m: &mut DynamicFactor, y: &[f64]) -> DynamicFactor {
    let mut by_hand = m.clone();
    by_hand.start = None;
    by_hand.step(&[], &as_opt(y), 1.0, 1.0);
    m.step(&[], &as_opt(y), 1.0, 1.0);
    by_hand
}

#[test]
fn a_try_that_fails_leaves_the_fit_on_trial_there() {
    let (mut m, exact, t) = on_trial_with_no_fit_to_follow();
    // The evidence spent, so that the schedule alone fits again.
    let next = start(&m).next_try as usize;
    assert_eq!(next, 2 * t);
    let fits = start(&m).trial.fits;
    for y in &exact[t..next] {
        trial(&mut m).evidence = 1e-300;
        let by_hand = beside_a_started_one(&mut m, y);
        assert_eq!((&m.prm, &m.stats), (&by_hand.prm, &by_hand.stats));
        assert_eq!((&m.a, &m.p), (&by_hand.a, &by_hand.p));
        assert!(!m.started());
        assert_eq!(start(&m).trial.fits, fits);
        assert_eq!(m.own_reason(), Reason::NotIdentified);
    }
    assert_eq!(start(&m).next_try as usize, 2 * next, "it was tried");
}

#[test]
fn factors_shown_start_the_fit_on_trial_where_no_other_passes() {
    let (mut m, exact, t) = on_trial_with_no_fit_to_follow();
    // Evidence no row can spend.
    trial(&mut m).evidence = f64::MAX;
    let mut rows = buffered(&m);
    rows.extend([1.0, 1.0, 0.0]);
    rows.extend(&exact[t]);
    let held = start::fit(&m.shape(), &rows, start::MIN_RESIDUAL_DOF).err();
    assert_eq!(held, Some(start::Held::FittedExactly));
    let by_hand = beside_a_started_one(&mut m, &exact[t]);
    assert!(m.started());
    assert_eq!((&m.prm, &m.stats), (&by_hand.prm, &by_hand.stats));
    assert_eq!((&m.a, &m.p), (&by_hand.a, &by_hand.p));
}

#[test]
fn a_fit_stops_at_the_same_iteration_in_any_units_and_at_any_level() {
    // Powers of 2 are exact, so the fit is the same to the bit: in the
    // series' own units the likelihood of 2^-300 was so far from 0 that EM
    // stopped at its first iterations.
    let mut p = panel(6, 1, &[0.9], 30, 46);
    let s = p.s;
    // On a grid of 2^-20, so that a level of 2^20 is added exactly.
    let grid = f64::powi(2.0, 20);
    for v in p.ys.iter_mut().flatten() {
        *v = (*v * grid).round() / grid;
    }
    let rows = |of: &dyn Fn(usize) -> f64| -> Vec<f64> {
        p.ys.iter()
            .enumerate()
            .flat_map(|(t, y)| {
                let hole = move |i: usize, v: f64| if t % 9 == i { f64::NAN } else { v };
                [1.0 + (t % 2) as f64, 1.0, 0.0]
                    .into_iter()
                    .chain(y.iter().enumerate().map(move |(i, v)| hole(i, *v)))
                    .collect::<Vec<_>>()
            })
            .enumerate()
            .map(|(k, v)| {
                let at = k % (s.n + start::ROW_HEAD);
                if at < start::ROW_HEAD {
                    v
                } else {
                    v * of(at - start::ROW_HEAD)
                }
            })
            .collect()
    };
    let units = |i: usize| f64::powi(2.0, [300, 280, 300, 310, 290, 300][i]);
    let one = start::fit(&s, &rows(&|_| 1.0), 0.0).unwrap();
    for scale in [
        &units as &dyn Fn(usize) -> f64,
        &|i: usize| 1.0 / units(i),
        &|i: usize| if i.is_multiple_of(2) { units(i) } else { 1.0 },
    ] {
        let two = start::fit(&s, &rows(scale), 0.0).unwrap();
        assert_eq!(one.params.tr, two.params.tr);
        for i in 0..s.n {
            assert_eq!(one.params.lam[i] * scale(i), two.params.lam[i], "loading");
            assert_eq!(one.params.s2[i] * scale(i) * scale(i), two.params.s2[i]);
        }
        assert_eq!((&one.a, &one.p), (&two.a, &two.p));
    }
    // A level is in the means' rounding alone.
    let level = |i: usize| {
        if i.is_multiple_of(2) {
            grid
        } else {
            -3.0 * grid
        }
    };
    let mut raised = rows(&|_| 1.0);
    for (k, v) in raised.iter_mut().enumerate() {
        let at = k % (s.n + start::ROW_HEAD);
        if at >= start::ROW_HEAD {
            *v += level(at - start::ROW_HEAD);
        }
    }
    let two = start::fit(&s, &raised, 0.0).unwrap();
    close(one.params.tr[0], two.params.tr[0], 1e-8, "the VAR");
    for i in 0..s.n {
        close(one.params.lam[i], two.params.lam[i], 1e-8, "loading");
        close(one.params.s2[i], two.params.s2[i], 1e-8, "variance");
    }
}

#[test]
fn a_state_saved_on_any_row_of_a_trial_continues_to_the_bit() {
    let ys = weak_panel(6, 0.95, 47);
    let c = DynamicFactorCfg {
        decay: Decay::Halflife(200.0),
        smooth_lag: Some(2),
        ..cfg(6, 1, 1, true)
    };
    let mut m = DynamicFactor::new(c.clone()).unwrap();
    let begins = ys
        .iter()
        .position(|y| {
            m.step(&[], &as_opt(y), 1.0, 1.0);
            m.started()
        })
        .expect("a start");
    let ys = &ys[..begins + 6];
    let whole = fed(c.clone(), ys);
    let mut on_trial = 0;
    for cut in 1..ys.len() {
        let m = fed(c.clone(), &ys[..cut]);
        on_trial += usize::from(m.start.as_ref().is_some_and(|b| b.trial.running()));
        let saved = bits(&m);
        let mut back =
            DynamicFactor::restore(&rmp_serde::from_slice::<State>(&saved).unwrap()).unwrap();
        assert_eq!(bits(&back), saved, "cut {cut}");
        for y in &ys[cut..] {
            back.step(&[], &as_opt(y), 1.0, 1.0);
        }
        assert_eq!(bits(&back), bits(&whole), "cut {cut}");
    }
    assert!(on_trial > 5, "{on_trial} rows on trial");
}

#[test]
fn a_trial_of_the_wrong_shape_is_refused() {
    let m = fed(cfg(5, 1, 1, true), &weak_panel(5, 0.9, 48)[..4]);
    assert!(DynamicFactor::restore(&m.state()).is_ok());
    let each: [fn(&mut Trial) -> &mut Vec<f64>; 3] =
        [|t| &mut t.count, |t| &mut t.mean, |t| &mut t.ss];
    for of in each {
        let mut bad = m.clone();
        of(trial(&mut bad)).pop();
        assert!(DynamicFactor::restore(&bad.state()).is_err());
    }
}

#[test]
fn a_start_holds_its_tests_numbers_and_its_cap_leaves_them_room() {
    for n in [2usize, 7] {
        let t = Trial::new(&Shape::new(n, 1, 1, true));
        // The three sums a series and the evidence.
        let held = t.count.len() + t.mean.len() + t.ss.len() + 1;
        assert_eq!(super::super::trial::numbers(n as u64), held as u64);
    }
    let c = cfg(5, 1, 1, true);
    let rows = start::min_rows(&c.shape());
    let need = c.fixed_bytes().unwrap() + 8 * (3 * 5 + 1) + (rows * (5 + 3) * 8) as u64;
    let at = |cap: u64| DynamicFactorCfg {
        max_state_bytes: Some(cap),
        ..c.clone()
    };
    assert!(at(need).validate().is_ok());
    assert_eq!(at(need).buffer_rows(), rows);
    assert_eq!(at(need - 1).buffer_rows(), rows - 1);
    let told = at(need - 1).validate().unwrap_err();
    assert!(told.contains("for its test and the 4 rows"), "{told}");
    // Full, the state is at its cap and no more.
    let ys = weak_panel(5, 0.9, 49);
    let m = fed(at(need), &ys[..9]);
    assert_eq!(m.state_bytes(), need);
}

/// The most of `k` streams that may start where each does with chance at
/// most `level`: a count past it has a chance under 1e-6.
fn most(k: u32, level: f64) -> u32 {
    let mut p = (1.0 - level).powi(k as i32);
    let (mut upto, mut x) = (p, 0);
    while 1.0 - upto > 1e-6 {
        p *= f64::from(k - x) / f64::from(x + 1) * level / (1.0 - level);
        x += 1;
        upto += p;
    }
    x
}

#[test]
fn the_most_streams_a_level_allows_are_the_binomials() {
    // scipy.stats.binom.isf(1e-6, k, p), scipy 1.18.1.
    assert_eq!(most(100, 0.001), 4);
    assert_eq!(most(2000, 0.001), 12);
    assert_eq!(most(2000, 0.2), 487);
}

/// How rows of independent series are drawn.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Null {
    /// Normal, every weight 1.
    Normal,
    /// Normal, lognormal weights, a fifth of the values missing.
    Weighted,
    /// Student's t on 3 degrees of freedom.
    Heavy,
    /// Normal, each row's variance one over its lognormal weight.
    Precision,
    /// Normal, a twentieth of the rows 30 times as wide, at a weight of a
    /// thousandth.
    Wild,
}

/// The most that the evidence and the shares not yet given out come to on
/// each of `streams` streams of `rows` rows of `n` independent series on `r`
/// factors: the supermartingale, 1 before a row. Infinite on one that starts.
fn most_shown(kind: Null, n: usize, r: usize, streams: u64, rows: usize) -> Vec<f64> {
    (0..streams)
        .map(|seed| {
            let mut d = Draws((seed + 1) << 32);
            let mut m = DynamicFactor::new(cfg(n, r, 1, true)).unwrap();
            let mut top: f64 = 1.0;
            for t in 0..rows {
                let w = match kind {
                    Null::Weighted | Null::Precision => f64::exp(d.next()),
                    // A normal is past 1.6449 one time in twenty.
                    Null::Wild if d.next() > 1.6449 => 1e-3,
                    _ => 1.0,
                };
                let y: Vec<Option<f64>> = (0..n)
                    .map(|i| {
                        let mut v = d.next();
                        if kind == Null::Heavy {
                            let c: f64 = (0..3).map(|_| d.next().powi(2)).sum();
                            v /= (c / 3.0).sqrt();
                        }
                        if kind == Null::Precision {
                            v /= w.sqrt();
                        }
                        if kind == Null::Wild && w < 1.0 {
                            v *= 30.0;
                        }
                        let hole = kind == Null::Weighted && (t * 7 + i * 3) % 5 == 0;
                        (!hole).then_some(i as f64 + (0.5 + i as f64) * v)
                    })
                    .collect();
                m.step(&[], &y, 1.0, w);
                if m.started() {
                    return f64::INFINITY;
                }
                let t = &start(&m).trial;
                top = top.max(t.evidence + 1.0 / (f64::from(t.fits) + 1.0));
            }
            top
        })
        .collect()
}

/// Each stream's most held to Ville's bound, `1 / c` of the streams at `c`
/// or more: at levels a count can resolve, which a ratio whose mean is a
/// little above 1 passes long before it shows at 1,000, and at 1,000.
fn hold_to_villes_bound(tops: &[f64], label: &str) {
    let k = tops.len() as u32;
    for c in [5.0, 10.0, 30.0, 1.0 / START_LEVEL] {
        let got = tops.iter().filter(|v| **v >= c).count() as u32;
        eprintln!("{label}: {got} of {k} reach {c}");
        assert!(got <= most(k, 1.0 / c), "{label}: {got} of {k} reach {c}");
    }
}

#[test]
fn independent_series_start_no_more_often_than_the_level() {
    for (kind, n, r) in [
        (Null::Normal, 8, 2),
        (Null::Weighted, 5, 1),
        (Null::Precision, 8, 1),
        (Null::Wild, 5, 1),
    ] {
        let tops = most_shown(kind, n, r, 60, 50);
        hold_to_villes_bound(&tops, &format!("{kind:?} {n} {r}"));
    }
}

/// [`most_shown`] on 2,000 streams of 160 rows, against the level.
fn hold_the_level(kind: Null, n: usize, r: usize) {
    let tops = most_shown(kind, n, r, 2000, 160);
    hold_to_villes_bound(&tops, &format!("{kind:?} {n} {r}"));
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn normal_series_start_no_more_often_than_the_level() {
    hold_the_level(Null::Normal, 5, 1);
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn normal_series_on_two_factors_start_no_more_often_than_the_level() {
    hold_the_level(Null::Normal, 6, 2);
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn weighted_series_with_holes_start_no_more_often_than_the_level() {
    hold_the_level(Null::Weighted, 5, 1);
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn heavy_tailed_series_start_no_more_often_than_the_level() {
    hold_the_level(Null::Heavy, 5, 1);
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn series_whose_weights_are_their_precision_start_no_more_often_than_the_level() {
    hold_the_level(Null::Precision, 5, 1);
}

#[test]
#[ignore = "extended: a simulation, 160 rows on 2,000 streams"]
fn wild_rows_of_little_weight_start_no_more_often_than_the_level() {
    hold_the_level(Null::Wild, 5, 1);
}

/// The rows at which `streams` streams of a panel start, in order.
fn starts(
    streams: u64,
    rows: usize,
    of: impl Fn(u64) -> (DynamicFactorCfg, Vec<Vec<f64>>),
) -> Vec<usize> {
    let mut at: Vec<usize> = (0..streams)
        .map(|seed| {
            let (c, ys) = of(seed);
            let mut m = DynamicFactor::new(c).unwrap();
            ys[..rows]
                .iter()
                .position(|y| {
                    m.step(&[], &as_opt(y), 1.0, 1.0);
                    m.started()
                })
                .unwrap_or(rows)
        })
        .collect();
    at.sort_unstable();
    at
}

#[test]
fn a_strong_factor_starts_the_model_within_a_few_rows_of_its_first_fit() {
    let at = starts(40, 100, |seed| {
        let p = panel(8, 1, &[0.98], 100, 9600 + seed);
        (p.cfg(), p.ys)
    });
    eprintln!("strong: {at:?}");
    assert!(at[0] >= 16, "the first fit is on 16 rows: {}", at[0]);
    assert!(at[19] <= 20, "the median: {}", at[19]);
}

#[test]
#[ignore = "extended: a simulation, two panels of 200 streams"]
fn the_rows_a_start_takes() {
    let strong = starts(200, 400, |seed| {
        let p = panel(8, 2, &diag(&[0.6, 0.6]), 400, 9000 + seed);
        (p.cfg(), p.ys)
    });
    let weak = starts(200, 400, |seed| {
        (cfg(8, 1, 1, true), weak_panel(8, 0.9, 9000 + seed))
    });
    // Tries come as the rows double, so a median is told in tries: the third
    // for two strong factors (10, 20, 40 rows), the fourth for a weak
    // persistent one (16, 32, 64, 128). Every stream starts.
    for (name, at, most) in [("two factors", &strong, 40), ("weak", &weak, 128)] {
        eprintln!(
            "{name}: median {}, 90% {}, last {}",
            at[99], at[179], at[199]
        );
        assert!(at[99] <= most, "{name}: median {}", at[99]);
        assert!(at[199] < 400, "{name}: a stream that never starts");
    }
}
