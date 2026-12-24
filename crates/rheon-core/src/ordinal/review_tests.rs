//! The review's repros (PLAN 809, Fable's review of `ordinal`), each a
//! test written before its fix: the opening step (D1), the plateau (D2),
//! the exact row step (D3), the serving rule (D4, D5, the level gate and a
//! class never taken), and the room (the slide, a fit that is not finite
//! or not converged there).

use super::*;

pub(super) fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

pub(super) fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

pub(super) const BETA: [f64; 3] = [0.9, -0.6, 0.4];
pub(super) const CUTS: [f64; 3] = [-1.0, 0.3, 1.6];

/// The review's design: three features of spreads 1, 2 and 1/2 about 0, 1
/// and −1/2, the latent `x'β + ε` cut at `cuts`.
pub(super) fn design(
    seed: u64,
    n: usize,
    link: OrdinalLink,
    beta: &[f64],
    cuts: &[f64],
) -> Vec<(Vec<f64>, usize)> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 809;
    let (sd, mu) = ([1.0, 2.0, 0.5], [0.0, 1.0, -0.5]);
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..beta.len())
                .map(|i| mu[i % 3] + sd[i % 3] * normal(&mut s))
                .collect();
            let e = link.quantile(lcg(&mut s));
            let y = x.iter().zip(beta).map(|(a, b)| a * b).sum::<f64>() + e;
            (x, cuts.iter().filter(|&&t| t < y).count())
        })
        .collect()
}

pub(super) fn model(k: usize, c: usize, link: OrdinalLink, decay: Decay) -> Ordinal {
    Ordinal::new(OrdinalCfg {
        n_features: k,
        n_classes: c,
        link,
        decay,
        ..OrdinalCfg::default()
    })
    .unwrap()
}

/// [`model`], served by its rows' own expected loss alone: for the tests that
/// follow a fit through its rows' log loss. The default also holds the
/// classes' log-odds, which past the logit link are unsure in a tail however
/// sound the row's probabilities.
pub(super) fn model_by_probability(k: usize, c: usize, link: OrdinalLink, decay: Decay) -> Ordinal {
    let mut m = model(k, c, link, decay);
    m.cfg.se_gate = ClassSeGate::Probability;
    m
}

/// Each row's log loss, NaN where withheld, the stream fed at the clock
/// steps `dt` (1 where `None`).
pub(super) fn losses(
    m: &mut Ordinal,
    data: &[(Vec<f64>, usize)],
    dt: impl Fn(usize) -> f64,
) -> Vec<f64> {
    data.iter()
        .enumerate()
        .map(|(i, (x, y))| {
            let s = m.step(x, &[Some(*y as f64)], dt(i), 1.0);
            -s.pred[1 + y].ln()
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// D1. A short half-life with no gap: a gap the step asks to open moves by
/// its own size, not by `e^(Δ/gap)`. Before the fix the thresholds went to
/// `inf` and the rows from 6,000 on read a log loss near 100. Holds the fit
/// on every row, the gate open: finite parameters and a bounded log loss.
#[test]
fn a_short_half_life_keeps_its_thresholds() {
    for h in [5.0, 10.0] {
        for seed in 0..3 {
            let data = design(400 + seed, 12_000, OrdinalLink::Logit, &BETA, &CUTS);
            let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(h));
            // Every row of the fit, which at a half-life of 5 rows holds
            // about 7 rows of weight for 6 parameters.
            m.cfg.max_se = f64::INFINITY;
            let ll = losses(&mut m, &data, |_| 1.0);
            assert!(
                m.params().iter().all(|p| p.is_finite() && p.abs() < 50.0),
                "{h} {seed}: {:?}",
                m.params()
            );
            assert!(
                mean(&ll[6_000..]) < 1.4,
                "{h} {seed}: {}",
                mean(&ll[6_000..])
            );
        }
    }
}

/// D1 and N1. A clock gap of many half-lives after the start has
/// committed: the fit recovers once the rows return, under every link.
/// Before the additive opening step 5 logit streams in 6 broke at 12
/// half-lives and more; before the prior was read exactly along the step,
/// cloglog's first row after the gap took a Fisher step the prior's
/// quadratic asked for, which the prior itself puts at `−∞`, and 2 streams
/// in 6 broke for good from 10 half-lives. Holds that from 1,000 rows after
/// the gap nearly every row's own expected loss is within the limit again,
/// and that the rows then served read a bounded log loss.
#[test]
fn a_long_gap_does_not_break_the_fit() {
    let links = [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ];
    for (link, gap, seed) in links
        .into_iter()
        .flat_map(|l| [8.0, 10.0, 20.0, 50.0].map(|g| (l, g)))
        .flat_map(|(l, g)| (0..6).map(move |s| (l, g, s)))
    {
        {
            let data = design(300 + seed, 6_000, link, &BETA, &CUTS);
            let mut m = model_by_probability(3, 4, link, Decay::Halflife(200.0));
            let ll = losses(
                &mut m,
                &data,
                |i| if i == 3_000 { 200.0 * gap } else { 1.0 },
            );
            assert!(
                m.params().iter().all(|p| p.is_finite() && p.abs() < 50.0),
                "{link:?} {gap} {seed}: {:?}",
                m.params()
            );
            let late: Vec<f64> = ll[4_000..]
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            assert!(late.len() > 1_900, "{link:?} {gap} {seed}: {}", late.len());
            assert!(mean(&late) < 1.3, "{link:?} {gap} {seed}: {}", mean(&late));
        }
    }
}

/// D2. Under a half-life the rows' Kish count stops near `2h/ln 2`: at the
/// decay's plateau more rows add nothing, and the start ends there rather
/// than at the room, thousands of rows on.
#[test]
fn the_plateau_ends_the_start() {
    for h in [10.0, 20.0, 30.0] {
        let data = design(7, 3_000, OrdinalLink::Logit, &BETA, &CUTS);
        let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(h));
        let ll = losses(&mut m, &data, |_| 1.0);
        assert!(m.started() && !m.refit_status()[0].at_room, "{h}");
        let first = ll.iter().position(|v| !v.is_nan()).unwrap();
        assert!(first < 1_000, "{h}: first served at {first}");
    }
}

/// D3. Cloglog: one row far down the linear index and in the top class,
/// whose score there is `e^(θ − η)`. The exact step along the Fisher
/// direction holds it to what the row's own likelihood asks; the Fisher
/// step whole sent the thresholds to 51,927 at 3 standard deviations and
/// to `inf` at 3.5, and the log loss of the rows after to 38 and 391. The
/// fit ends finite, the rows after it read near the log loss of rows
/// without it (0.71), and its slopes lie within 0.2 of the batch fit of the
/// same rows: the one pass keeps the row at its tangent where it landed,
/// while the batch fit reads its exponential loss again at every pass and
/// bends further to it (3.5 standard deviations: 0.67, −0.50, 0.25
/// against 0.55, −0.45, 0.10). The rows after it are those served by their
/// own expected loss, nearly all of them.
#[test]
fn one_far_row_does_not_run_away() {
    let link = OrdinalLink::Cloglog;
    for z in [2.5, 3.0, 3.5] {
        let mut data = design(11, 6_000, link, &BETA, &CUTS);
        let mean_x = [0.0, 1.0, -0.5];
        let eta_bar: f64 = mean_x.iter().zip(&BETA).map(|(a, b)| a * b).sum();
        let sd = (BETA[0].powi(2) + 4.0 * BETA[1].powi(2) + 0.25 * BETA[2].powi(2)).sqrt();
        let b2: f64 = BETA.iter().map(|b| b * b).sum();
        let t = z * sd / b2;
        let far: Vec<f64> = mean_x.iter().zip(&BETA).map(|(m, b)| m - t * b).collect();
        let check: f64 = far.iter().zip(&BETA).map(|(a, b)| a * b).sum();
        assert!((check - (eta_bar - z * sd)).abs() < 1e-12);
        data[3_000] = (far, 3);
        let mut m = model_by_probability(3, 4, link, Decay::Halflife(f64::INFINITY));
        let ll = losses(&mut m, &data, |_| 1.0);
        assert!(m.params().iter().all(|p| p.is_finite()), "{z}");
        let after: Vec<f64> = ll[3_001..]
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        assert!(after.len() > 2_900, "{z}: {} served", after.len());
        let after = mean(&after);
        assert!(after < 0.75, "{z}: {after}");
        let (fitted, _) = super::tests::batch_of(&data, link, 3, 4, &m.params);
        for (g, w) in m.slopes().iter().zip(&fitted.params[3..]) {
            assert!(
                (g - w).abs() < 0.2,
                "{z}: {:?} against {:?}",
                m.slopes(),
                &fitted.params[3..]
            );
        }
    }
}

/// Many features, a modest signal: the start's rows identify the levels
/// long before they determine the slopes. What is first served is no worse
/// than the running class shares on the same rows (D4: served from 126
/// rows at 60 features, its first doubling read 1.494 against the shares'
/// 1.388).
#[test]
fn a_wide_fit_waits_for_its_slopes() {
    let k = 60;
    for seed in 0..3u64 {
        let mut s = 8094 + seed;
        let beta: Vec<f64> = (0..k)
            .map(|_| normal(&mut s) * 1.2 / (k as f64).sqrt())
            .collect();
        let data: Vec<(Vec<f64>, usize)> = (0..4_000)
            .map(|_| {
                let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
                let y = x.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()
                    + OrdinalLink::Logit.quantile(lcg(&mut s));
                (x, CUTS.iter().filter(|&&t| t < y).count())
            })
            .collect();
        let mut m = model(k, 4, OrdinalLink::Logit, Decay::Halflife(f64::INFINITY));
        let ll = losses(&mut m, &data, |_| 1.0);
        // The first doubling of rows served, where the fit is newest.
        let first = ll.iter().position(|v| !v.is_nan()).expect("nothing served");
        let mut counts = [1.0; 4];
        let (mut fit, mut null, mut n) = (0.0, 0.0, 0);
        for (i, (_, y)) in data.iter().enumerate() {
            if !ll[i].is_nan() && i < 2 * first {
                fit += ll[i];
                null -= (counts[*y] / counts.iter().sum::<f64>()).ln();
                n += 1;
            }
            counts[*y] += 1.0;
        }
        assert!(n > 0, "{seed}: nothing served");
        assert!(
            fit / n as f64 <= null / n as f64,
            "{seed}: {} against the shares' {}",
            fit / n as f64,
            null / n as f64
        );
    }
}

/// D5. Once served, a stationary stream stays served: the gate is read each
/// row, and on these rows it passes on all but a handful. A top class of 6%
/// to 9% under a half-life of 100 was served, withheld again for 512 to
/// 1,024 rows by a level rule read at the commit's cut, then served again.
#[test]
fn serving_does_not_flicker() {
    for top in [2.6, 2.8, 3.0, 3.2] {
        for seed in 0..6u64 {
            let mut s = 8095 + 31 * seed;
            let data: Vec<(Vec<f64>, usize)> = (0..7_000)
                .map(|_| {
                    let x = vec![normal(&mut s), normal(&mut s)];
                    let y = 0.8 * x[0] - 0.5 * x[1] + OrdinalLink::Logit.quantile(lcg(&mut s));
                    (x, [-1.0, 0.5, top].iter().filter(|&&t| t < y).count())
                })
                .collect();
            let mut m = model(2, 4, OrdinalLink::Logit, Decay::Halflife(100.0));
            let ll = losses(&mut m, &data, |_| 1.0);
            let first = ll.iter().position(|v| !v.is_nan()).unwrap();
            let (mut run, mut longest) = (0, 0);
            for v in &ll[first..] {
                run = if v.is_nan() { run + 1 } else { 0 };
                longest = longest.max(run);
            }
            assert!(first < 200, "{top} {seed}: first served at {first}");
            assert!(
                longest < 10,
                "{top} {seed}: {longest} rows withheld in a run"
            );
        }
    }
}

/// N2. Holds the default gate's share of rows under the logit. It is read at
/// the row: a fit of 6 parameters the rows
/// place is served from its first batch fit, under any half-life its rows'
/// weight carries (fewer rows at a half-life of 20, whose fit's standard
/// errors are larger once the ridge has faded) (it waited behind the leverage rules until 256 to 1,024
/// rows, at a log loss no better than the one it withheld), and 63
/// parameters on 29 rows of weight are never served (the plateau served
/// them for the stream's life at three to ten times the class shares' log
/// loss).
#[test]
fn the_gate_serves_what_the_rows_place() {
    for h in [f64::INFINITY, 300.0, 100.0, 50.0, 20.0] {
        for seed in 0..3 {
            let data = design(500 + seed, 3_000, OrdinalLink::Logit, &BETA, &CUTS);
            let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(h));
            let ll = losses(&mut m, &data, |_| 1.0);
            // Measured above 99% from a half-life of 50 up, 88.7% at 20, where the fit is of 29 rows of weight and the
            // ridge has faded with the rows.
            let share = if h > 20.0 { 0.98 } else { 0.85 };
            let first = ll.iter().position(|v| !v.is_nan()).unwrap();
            let served = ll[first..].iter().filter(|v| !v.is_nan()).count();
            assert!(first < 64, "{h} {seed}: first served at {first}");
            assert!(
                served as f64 > share * (3_000 - first) as f64,
                "{h} {seed}: {served} served"
            );
        }
    }
    let k = 60;
    for h in [20.0, 50.0] {
        let mut s = 8094u64;
        let beta: Vec<f64> = (0..k)
            .map(|_| normal(&mut s) * 1.2 / (k as f64).sqrt())
            .collect();
        let data: Vec<(Vec<f64>, usize)> = (0..6_000)
            .map(|_| {
                let x: Vec<f64> = (0..k).map(|_| normal(&mut s)).collect();
                let y = x.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()
                    + OrdinalLink::Logit.quantile(lcg(&mut s));
                (x, CUTS.iter().filter(|&&t| t < y).count())
            })
            .collect();
        let mut m = model(k, 4, OrdinalLink::Logit, Decay::Halflife(h));
        let ll = losses(&mut m, &data, |_| 1.0);
        assert!(ll.iter().all(|v| v.is_nan()), "{h}: served");
        assert!(m.started(), "{h}");
    }
}

/// After the commit the levels are read each row on the decayed class
/// weights: a gap that forgets the rows withholds until rows return.
#[test]
fn a_gap_that_forgets_withholds() {
    let data = design(5, 3_000, OrdinalLink::Logit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(50.0));
    let ll = losses(
        &mut m,
        &data,
        |i| if i == 2_000 { 50.0 * 60.0 } else { 1.0 },
    );
    assert!(m.started());
    assert!(!ll[1_999].is_nan());
    // The row after the gap is read before its own decay, from the rows
    // before it (a decay that scales every weight alike moves no level);
    // the next reads the rows after the gap alone.
    assert!(!ll[2_000].is_nan());
    assert!(
        ll[2_001].is_nan() && ll[2_002].is_nan(),
        "served after the gap"
    );
    assert!(!ll[2_999].is_nan(), "never served again");
}

/// A class listed that no row takes, first, middle or last: its share is
/// on the prior alone, small, so the other classes' probabilities are
/// served, and the coefficients are withheld, a threshold beside it having
/// no level. Where the start ends with it so, the bank is told once which
/// class, to name the remedy.
#[test]
fn a_class_never_taken_is_served_without_coefficients() {
    for (empty, h) in [
        (3, f64::INFINITY),
        (0, 100.0),
        (1, 100.0),
        (2, f64::INFINITY),
    ] {
        let data: Vec<(Vec<f64>, usize)> = design(9, 8_000, OrdinalLink::Logit, &BETA, &CUTS)
            .into_iter()
            .map(|(x, y)| (x, if y == empty { (y + 1) % 4 } else { y }))
            .collect();
        let mut m = Ordinal::new(OrdinalCfg {
            n_features: 3,
            n_classes: 4,
            decay: Decay::Halflife(h),
            max_state_bytes: Some(8 * 6 * 2_000),
            ..OrdinalCfg::default()
        })
        .unwrap();
        let ll = losses(&mut m, &data, |_| 1.0);
        let served = ll[1_000..].iter().filter(|v| !v.is_nan()).count();
        assert!(served > 6_800, "{empty}: {served}");
        assert_eq!(m.own_reason(), Reason::None, "{empty}");
        assert!(!m.reports(), "{empty}");
        let p = m.predict(&[0.0; 3], 0.0).pred[1 + empty];
        assert!(p > 0.0 && p < 0.02, "{empty}: {p}");
        assert!(m.started(), "{empty}");
        assert_eq!(m.take_class_notice(), Some(empty), "{empty}");
        assert_eq!(m.take_class_notice(), None, "{empty}: said once");
    }
}

/// A middle class that stops occurring under a half-life: once its decayed
/// share no longer places it, the coefficients are withheld and the rows
/// are still served; no notice, since rows took it.
#[test]
fn a_class_that_stops_withholds_the_coefficients_alone() {
    let data: Vec<(Vec<f64>, usize)> = design(10, 4_000, OrdinalLink::Logit, &BETA, &CUTS)
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| (x, if i >= 1_500 && y == 1 { 2 } else { y }))
        .collect();
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(50.0));
    let ll = losses(&mut m, &data, |_| 1.0);
    assert!(ll[1_000..1_500].iter().all(|v| !v.is_nan()));
    let served = ll[2_500..].iter().filter(|v| !v.is_nan()).count();
    assert!(served > 1_450, "{served}");
    assert!(!m.reports());
    assert_eq!(m.take_class_notice(), None);
}

/// `max_se` cuts what is served: a looser cut serves no later.
#[test]
fn max_se_cuts_what_is_served() {
    let data = design(13, 2_000, OrdinalLink::Logit, &BETA, &CUTS);
    let first = |max_se: f64| {
        let mut m = Ordinal::new(OrdinalCfg {
            n_features: 3,
            n_classes: 4,
            max_se,
            ..OrdinalCfg::default()
        })
        .unwrap();
        let ll = losses(&mut m, &data, |_| 1.0);
        ll.iter().position(|v| !v.is_nan())
    };
    let (tight, loose) = (first(0.05), first(f64::INFINITY));
    assert!(loose.is_some());
    assert!(
        tight.is_none_or(|t| t > loose.unwrap()),
        "{tight:?} {loose:?}"
    );
}

/// The slide: a start whose replay never passes keeps its room, freezing
/// its oldest rows at the batch fit of their time, and its fit stays the
/// batch fit of every row to a fraction of a standard error.
#[test]
fn the_start_slides_at_its_room() {
    let data = design(17, 4_000, OrdinalLink::Logit, &BETA, &CUTS);
    let c = OrdinalCfg {
        n_features: 3,
        n_classes: 4,
        max_state_bytes: Some(8 * 6 * 300),
        ..OrdinalCfg::default()
    };
    let room = c.room_rows();
    let mut m = Ordinal::new(c).unwrap();
    m.work.hook.replay_refused = true;
    let mut notices = 0;
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert!(m.held_rows() <= room, "{} rows past {room}", m.held_rows());
        notices += usize::from(m.take_room_notice().is_some());
        let st = m.state();
        Ordinal::restore(&st).unwrap();
    }
    assert!(!m.started() && m.start.frozen > 0);
    assert_eq!(notices, 1);
    assert!(m.refit_status()[0].at_room);
    let (fitted, h) = super::tests::batch_of(&data, OrdinalLink::Logit, 3, 4, &m.params);
    let gap = super::tests::se_gap(&m, &fitted, &h);
    assert!(gap < 0.5, "{gap}");
}

/// A batch fit that is not finite at the room does not grow the buffer
/// past it, and the state it leaves loads.
#[test]
fn a_fit_not_finite_at_the_room_keeps_the_room() {
    let data = design(19, 2_000, OrdinalLink::Logit, &BETA, &CUTS);
    let c = OrdinalCfg {
        n_features: 3,
        n_classes: 4,
        max_state_bytes: Some(8 * 6 * 200),
        ..OrdinalCfg::default()
    };
    let room = c.room_rows();
    let mut m = Ordinal::new(c).unwrap();
    m.work.hook.nonfinite = true;
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        assert!(m.held_rows() <= room);
        Ordinal::restore(&m.state()).unwrap();
    }
}

/// A batch fit that did not converge at the room is not committed
/// silently: the room is latched and said, and the failure counted.
#[test]
fn a_fit_not_converged_at_the_room_is_said() {
    let data = design(23, 2_000, OrdinalLink::Logit, &BETA, &CUTS);
    let c = OrdinalCfg {
        n_features: 3,
        n_classes: 4,
        max_state_bytes: Some(8 * 6 * 200),
        ..OrdinalCfg::default()
    };
    let mut m = Ordinal::new(c).unwrap();
    m.work.hook.unconverged = true;
    let mut notices = 0;
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        notices += usize::from(m.take_room_notice().is_some());
    }
    assert_eq!(notices, 1);
    assert!(m.refit_status()[0].at_room && m.solve_failures() > 0);
}

#[test]
#[ignore = "probe"]
fn probe_links() {
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::Cloglog,
    ] {
        for h in [5.0, 10.0, 20.0, 50.0, 200.0, f64::INFINITY] {
            for cuts in [CUTS, [-1.0, 2.2, 2.9]] {
                let data = design(300, 6_000, link, &BETA, &cuts);
                let truth = |x: &[f64]| {
                    let mut c = Cats::default();
                    c.eval(link, &cuts, x.iter().zip(&BETA).map(|(a, b)| a * b).sum());
                    c
                };
                let mut line = format!("{link:?} h {h} cuts {cuts:?}:");
                for g in [ClassSeGate::LogOdds, ClassSeGate::Probability] {
                    let mut m = model(3, 4, link, Decay::Halflife(h));
                    m.cfg.se_gate = g;
                    let mut free = m.clone();
                    free.cfg.max_se = f64::INFINITY;
                    let (mut n, mut kl, mut all, mut total) = (0, 0.0, 0.0, 0);
                    let mut worst = 0.0f64;
                    for (i, (x, y)) in data.iter().enumerate() {
                        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
                        let f = free.step(x, &[Some(*y as f64)], 1.0, 1.0);
                        if i < 1200 {
                            continue;
                        }
                        let t = truth(x);
                        let cost = |p: &[f64]| {
                            (0..4)
                                .filter(|&c| t.p[c] > 0.0)
                                .map(|c| t.p[c] * (t.logp[c] - p[1 + c].max(1e-300).ln()))
                                .sum::<f64>()
                        };
                        total += 1;
                        all += cost(&f.pred);
                        if s.pred[1].is_finite() {
                            n += 1;
                            let k = cost(&s.pred);
                            kl += k;
                            worst = worst.max(k);
                        }
                    }
                    line += &format!(
                        "  {g:?} {:.3} at {:.4} worst {worst:.2} (every {:.4})",
                        n as f64 / total as f64,
                        kl / n.max(1) as f64,
                        all / total as f64
                    );
                }
                println!("{line}");
            }
        }
    }
}
