//! The prior that decays (PLAN 809; the design's tests 3 to 12, each
//! written before its build): the pseudo-rows a floor on each class's own
//! weight, the ridge aged with the rows, the top-up's own curvature in the
//! matrix, and the restart line.

use super::fit::{Cats, Problem};
use super::review_tests::{BETA, CUTS, design, lcg, losses, model, model_by_probability, normal};
use super::tests::buffer;
use super::*;

/// The fit's class probabilities at the learned rows' mean row.
fn at_mean(m: &Ordinal) -> Vec<f64> {
    let (q, k) = (m.cfg.n_thresholds(), m.cfg.n_features);
    let mut theta = Vec::new();
    fit::thresholds_into(&m.params[..q], &mut theta);
    let eta = m.mean[..k]
        .iter()
        .zip(&m.params[q..])
        .fold(m.mean[k], |s, (a, b)| s + a * b);
    let mut c = Cats::default();
    c.eval(m.cfg.link, &theta, eta);
    c.p.clone()
}

/// The top-up the state holds now, `K = Σ κ_c`.
fn top_up_now(m: &Ordinal) -> f64 {
    let mut kappa = Vec::new();
    Ordinal::kappa_into(&m.cfg, m.unit(), &m.class_w, 1.0, &mut kappa);
    kappa.iter().sum()
}

/// `(θ, β)` from the stored parameters.
fn phi(m: &Ordinal) -> Vec<f64> {
    fit::phi_of(&m.params, m.cfg.n_thresholds())
}

fn largest_move(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// `rows` of the design with class `empty` never taken (its rows moved to
/// the next class up, the top class's down).
fn without(
    seed: u64,
    n: usize,
    link: OrdinalLink,
    beta: &[f64],
    empty: usize,
) -> Vec<(Vec<f64>, usize)> {
    design(seed, n, link, beta, &CUTS)
        .into_iter()
        .map(|(x, y)| {
            let y = match (y == empty, empty) {
                (true, 3) => 2,
                (true, _) => y + 1,
                (false, _) => y,
            };
            (x, y)
        })
        .collect()
}

const DOUBLED: [f64; 3] = [1.8, -1.2, 0.8];

/// The model at the batch optimum of its own objective on `data` (no
/// offset) under half-life `h`: the rows at their decayed weights, its
/// top-up from its class weights, its ridge at its age, its moments.
fn optimum(m: &Ordinal, data: &[(Vec<f64>, usize)], h: f64) -> Option<Ordinal> {
    let (q, k) = (m.cfg.n_thresholds(), m.cfg.n_features);
    let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
    Ordinal::ridge_into(&m.cfg, m.unit(), &m.mean, &m.spread, &mut ridge);
    Ordinal::kappa_into(&m.cfg, m.unit(), &m.class_w, 1.0, &mut kappa);
    let rows = buffer(data, false);
    let n = data.len();
    let v: Vec<f64> = (0..n)
        .map(|i| 0.5f64.powf((n - 1 - i) as f64 / h))
        .collect();
    let prob = Problem {
        link: m.cfg.link,
        q,
        k,
        offset: false,
        rows: &rows,
        width: m.cfg.buffer_width(),
        v: &v,
        prior: Prior {
            kappa: &kappa,
            rows: Ordinal::prior_rows(&m.cfg, m.unit()),
            mean: &m.mean[..k],
            offset: 0.0,
            ridge: &ridge,
            age: m.ridge_age,
        },
        frozen: None,
    };
    let fitted = prob.fit(&m.params);
    fitted.converged.then(|| {
        let mut best = m.clone();
        best.params = fitted.params;
        best
    })
}

/// Test 4. The ridge's age: 1 through the start (its tries' batch fits hold
/// the ridge whole), then `λ a` on each row that ages the fit, a learned
/// row, a gap and a null label alike; a zero-weight row leaves it; saved
/// and loaded.
#[test]
fn the_ridge_ages_with_the_fit() {
    let h = 50.0;
    let data = design(21, 1_500, OrdinalLink::Logit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(h));
    let mut aged = 0;
    for (i, (x, y)) in data.iter().enumerate() {
        let (before, done) = (m.ridge_age, m.start.done);
        let dt = if i == 1_000 { 5.0 } else { 1.0 };
        let label = if i % 11 == 0 { None } else { Some(*y as f64) };
        m.step(x, &[label], dt, 1.0);
        if !done {
            assert_eq!(m.ridge_age, 1.0, "{i}: during the start");
            continue;
        }
        assert_eq!(m.ridge_age, before * m.cfg.decay.factor(dt), "{i}");
        aged += 1;
        if i % 13 == 0 {
            let a = m.ridge_age;
            m.step(x, &[Some(*y as f64)], 0.0, 0.0);
            assert_eq!(m.ridge_age, a, "{i}: a zero-weight row");
        }
    }
    assert!(aged > 900 && m.ridge_age < 1e-4, "{aged} {}", m.ridge_age);
    let back = Ordinal::restore(&m.state()).unwrap();
    assert_eq!(back.ridge_age, m.ridge_age);
    assert_eq!(back, m);
}

/// Test 5. A declared class no row takes, under a half-life: its
/// probability at the mean row stays within a decade of the batch optimum's
/// of the same objective, every parameter finite and no step failed.
/// Pseudo-rows aged as the ridge is, with no floor, lost it: `ln p` past the
/// doubles' range and thousands of failed steps. (The optimum itself sits
/// near the pseudo-rows' share `κ/W` under the logit, a fifth to twice it
/// here; under a strong cloglog the top class's sits decades under, its
/// pseudo-row's pull on `ln p = −e^u` growing only as `|ln p|`.)
#[test]
fn an_empty_class_holds_under_a_half_life() {
    for (link, beta) in [(OrdinalLink::Logit, BETA), (OrdinalLink::Cloglog, DOUBLED)] {
        for h in [20.0, 100.0] {
            for empty in [1, 3] {
                let data = without(30 + empty as u64, 6_000, link, &beta, empty);
                let mut m = model(3, 4, link, Decay::Halflife(h));
                for (i, (x, y)) in data.iter().enumerate() {
                    m.step(x, &[Some(*y as f64)], 1.0, 1.0);
                    if [749, 1_499, 2_999, 5_999].contains(&i) && m.start.installed {
                        let tag = format!("{link:?} {h} {empty} {i}");
                        let best = optimum(&m, &data[..=i], h).expect(&tag);
                        let (got, want) = (at_mean(&m)[empty], at_mean(&best)[empty]);
                        assert!(
                            (got / want).log10().abs() < 1.0,
                            "{tag}: {got:e} against the optimum's {want:e}"
                        );
                    }
                }
                assert!(m.params.iter().all(|v| v.is_finite()));
                assert_eq!(m.solve_failures, 0, "{link:?} {h} {empty}");
            }
        }
    }
}

/// Test 6. A middle class no row takes, with no decay: its probability at
/// the mean row after 3,000 rows within a decade of the batch optimum's of
/// the same objective. The pseudo-rows' expected information in the matrix
/// carried almost none of the class's own curvature, and its gap closed
/// five decades under the optimum's.
#[test]
fn an_empty_class_without_decay_keeps_its_gap() {
    for (link, beta) in [(OrdinalLink::Logit, BETA), (OrdinalLink::Cloglog, DOUBLED)] {
        let data = without(41, 3_000, link, &beta, 1);
        // A room of 500 rows: the start commits there and the recursion
        // carries the rest.
        let mut m = Ordinal::new(OrdinalCfg {
            n_features: 3,
            n_classes: 4,
            link,
            decay: Decay::Halflife(f64::INFINITY),
            max_state_bytes: Some(8 * 6 * 500),
            ..OrdinalCfg::default()
        })
        .unwrap();
        for (x, y) in &data {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        }
        assert!(m.start.done, "{link:?}");
        let mut kappa = Vec::new();
        Ordinal::kappa_into(&m.cfg, 1.0, &m.class_w, 1.0, &mut kappa);
        assert_eq!(kappa, [0.0, 0.25, 0.0, 0.0]);
        let best = optimum(&m, &data, f64::INFINITY).expect("converged");
        let (got, want) = (at_mean(&m)[1], at_mean(&best)[1]);
        assert!(
            (got / want).log10().abs() < 1.0,
            "{link:?}: {got:e} against the optimum's {want:e}"
        );
    }
}

/// Tests 3 and 7. A class going quiet slides from no top-up to all of its
/// own continuously: the largest one-row move of the fit while the class's
/// weight crosses its floor is of the size of an ordinary row's.
#[test]
fn going_quiet_is_continuous() {
    for (link, beta) in [(OrdinalLink::Logit, BETA), (OrdinalLink::Cloglog, DOUBLED)] {
        let data: Vec<(Vec<f64>, usize)> = design(51, 5_000, link, &beta, &CUTS)
            .into_iter()
            .enumerate()
            .map(|(i, (x, y))| {
                (
                    x,
                    if (3_000..4_000).contains(&i) && y == 3 {
                        2
                    } else {
                        y
                    },
                )
            })
            .collect();
        let mut m = model(3, 4, link, Decay::Halflife(100.0));
        let (mut ordinary, mut crossing) = (0.0_f64, 0.0_f64);
        for (i, (x, y)) in data.iter().enumerate() {
            let before = phi(&m);
            let k0 = top_up_now(&m);
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
            let moved = largest_move(&before, &phi(&m));
            if (2_000..3_000).contains(&i) {
                ordinary = ordinary.max(moved);
            }
            if (3_000..4_000).contains(&i) && (k0 > 0.0) != (top_up_now(&m) > 0.0) {
                crossing = crossing.max(moved);
            }
        }
        assert!(
            crossing > 0.0,
            "{link:?}: the class never crossed its floor"
        );
        assert!(
            crossing <= 2.0 * ordinary,
            "{link:?}: {crossing} crossing against {ordinary}"
        );
    }
}

/// Test 8. At the defaults no coefficient is reported beside a top-up: their
/// class rule wants about 0.75 of a row in every class, and a top-up exists
/// only under `R/C`.
#[test]
fn reported_coefficients_have_no_top_up() {
    let mut cases = Vec::new();
    for h in [20.0, 100.0] {
        cases.push((h, design(61, 4_000, OrdinalLink::Logit, &BETA, &CUTS)));
        cases.push((h, without(62, 4_000, OrdinalLink::Logit, &BETA, 1)));
        let quiet = design(63, 4_000, OrdinalLink::Cloglog, &DOUBLED, &CUTS)
            .into_iter()
            .enumerate()
            .map(|(i, (x, y))| {
                (
                    x,
                    if (2_000..3_500).contains(&i) && y == 3 {
                        2
                    } else {
                        y
                    },
                )
            })
            .collect();
        cases.push((h, quiet));
    }
    for (n, (h, data)) in cases.into_iter().enumerate() {
        let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(h));
        let mut reported = 0;
        for (x, y) in &data {
            if m.reports() {
                reported += 1;
                assert_eq!(top_up_now(&m), 0.0, "case {n}");
            }
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        }
        assert!(n % 3 == 1 || reported > 500, "case {n}: {reported}");
    }
}

/// Test 9. With no decay, once every class holds `R/C` of a row the
/// objective's prior is the ridge alone, whole: no pseudo-row is left in it.
#[test]
fn without_decay_the_prior_is_the_ridge() {
    let data = design(71, 2_000, OrdinalLink::Probit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Probit, Decay::Halflife(f64::INFINITY));
    for (x, y) in &data {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.start.done);
    assert_eq!(top_up_now(&m), 0.0);
    assert_eq!(m.ridge_age, 1.0);
}

/// Test 10, and the restart line. A gap past it starts the fit again as a
/// new stream starts: the whole prior back in the top-up, the ridge's age
/// 1, the start armed, and the row's prediction still the held fit's. A
/// strong cloglog carried across such a gap ran its slopes away (one seed
/// in six past 20 half-lives, to 1e14), and under the design's prior too: it
/// holds that the slopes stay bounded, and that 200 rows on the rows served by
/// their own expected loss are most of the stream at a bounded log loss.
#[test]
fn a_gap_past_the_line_starts_again() {
    let data = design(81, 3_000, OrdinalLink::Logit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(50.0));
    for (x, y) in &data[..2_000] {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.start.done);
    let (x, y) = &data[2_000];
    let dt = 50.0 * 30.0;
    let held = m.predict(x, dt).pred;
    let s = m.step(x, &[Some(*y as f64)], dt, 1.0);
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&s.pred), bits(&held), "the held fit's prediction");
    assert!(!m.start.done && !m.start.installed);
    assert_eq!(m.ridge_age, 1.0);
    assert_eq!(m.w_label, 1.0);
    assert_eq!(top_up_now(&m), 0.75, "the other classes' pseudo-rows whole");
    for (x, y) in &data[2_001..] {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.start.done, "started again");
    // A strong cloglog across gaps of 10 and 20 half-lives.
    for seed in 0..3 {
        for gap in [10.0, 20.0] {
            let data = design(90 + seed, 3_000, OrdinalLink::Cloglog, &DOUBLED, &CUTS);
            let mut m = model_by_probability(3, 4, OrdinalLink::Cloglog, Decay::Halflife(200.0));
            let ll = losses(
                &mut m,
                &data,
                |i| if i == 2_000 { 200.0 * gap } else { 1.0 },
            );
            assert!(
                m.params.iter().all(|v| v.is_finite() && v.abs() < 50.0),
                "{seed} {gap}: {:?}",
                m.params
            );
            let late: Vec<f64> = ll[2_200..]
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            assert!(late.len() > 700, "{seed} {gap}: {} served", late.len());
            let mean = late.iter().sum::<f64>() / late.len() as f64;
            assert!(mean < 1.0, "{seed} {gap}: {mean}");
        }
    }
}

/// The restart line on a stream that never crosses it changes nothing: a
/// plain decayed stream to the bit with the line and without, under a
/// half-life of 1.5 rows too (no restart repeats on a dense stream).
#[test]
fn the_line_leaves_a_plain_stream() {
    for (link, h) in [
        (OrdinalLink::Logit, 50.0),
        (OrdinalLink::Cloglog, 50.0),
        (OrdinalLink::Logit, 1.5),
    ] {
        let data = design(101, 3_000, link, &BETA, &CUTS);
        let mut a = model(3, 4, link, Decay::Halflife(h));
        let mut b = a.clone();
        b.work.hook.no_restart = true;
        for (x, y) in &data {
            let (sa, sb) = (
                a.step(x, &[Some(*y as f64)], 1.0, 1.0),
                b.step(x, &[Some(*y as f64)], 1.0, 1.0),
            );
            let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&sa.pred), bits(&sb.pred));
        }
        assert_eq!(a, b, "{link:?}");
    }
}

/// Test 11. A separated stream under a half-life (no noise in the index):
/// the slopes follow the decayed likelihood out, slowly, every parameter
/// finite and no step failed; the gate withholds once the cut values'
/// standard errors pass `max_se`; a contrary row moves the fit a bounded
/// amount.
#[test]
fn a_separated_stream_stays_finite() {
    for link in [OrdinalLink::Logit, OrdinalLink::Cloglog] {
        let mut s = 1_111u64;
        let data: Vec<(Vec<f64>, usize)> = (0..10_000)
            .map(|_| {
                let x: Vec<f64> = (0..3).map(|_| normal(&mut s)).collect();
                let y: f64 = x.iter().zip(&BETA).map(|(a, b)| a * b).sum();
                let _ = lcg(&mut s);
                (x, CUTS.iter().filter(|&&t| t < y).count())
            })
            .collect();
        let mut m = model(3, 4, link, Decay::Halflife(100.0));
        let ll = losses(&mut m, &data, |_| 1.0);
        assert!(m.params.iter().all(|v| v.is_finite()), "{link:?}");
        assert_eq!(m.solve_failures, 0, "{link:?}");
        let served = ll[7_000..].iter().filter(|v| !v.is_nan()).count();
        assert!(
            served < 1_500,
            "{link:?}: {served} of the last 3,000 served"
        );
        let before = phi(&m);
        let (x, y) = &data[0];
        let contrary = if *y >= 2 { y - 2 } else { y + 2 };
        m.step(x, &[Some(contrary as f64)], 1.0, 1.0);
        let after = phi(&m);
        let moved = largest_move(&before, &after);
        assert!(m.params.iter().all(|v| v.is_finite()));
        // The contrary row pulls the separated fit back toward 0 by a bounded
        // step (logit ~1.55; cloglog ~10.05, shrinking `theta_2` from 26.7 to
        // 16.7, reducing `max_abs` strictly below its pre-row value).
        let max_abs = |v: &[f64]| v.iter().map(|a| a.abs()).fold(0.0, f64::max);
        assert!(
            moved > 0.0 && moved < 20.0 && max_abs(&after) < max_abs(&before),
            "{link:?}: a contrary row moved the fit by {moved} ({before:?} -> {after:?})"
        );
    }
}

/// The line also asks the history to weigh less than the row itself: a
/// state whose weights' own size reads 1 beside weights of `10⁻⁴` (as one
/// saved before the size was kept loads) holds dozens of rows that the
/// first clause alone reads as none, and continues.
#[test]
fn a_light_history_is_not_forgotten() {
    let data = design(111, 1_000, OrdinalLink::Logit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(50.0));
    for (x, y) in &data[..999] {
        m.step(x, &[Some(*y as f64)], 1.0, 1e-4);
    }
    assert!(m.start.done);
    m.own_size = Vec::new();
    let held = m.w_label;
    let (x, y) = &data[999];
    m.step(x, &[Some(*y as f64)], 1.0, 1e-4);
    assert!(m.start.done, "started again");
    assert!(m.w_label > held, "{} after {held}", m.w_label);
}

/// A start pending at the gap, its first try run and its fit served, reads
/// the line too: it starts again rather than step the installed fit from
/// a history of nothing (`glm`'s pending refit served `5·10¹²` so). Holds that
/// more than half the rows after it are served by their own expected loss,
/// at a bounded log loss.
#[test]
fn a_pending_start_reads_the_line() {
    for (link, beta) in [(OrdinalLink::Logit, BETA), (OrdinalLink::Cloglog, DOUBLED)] {
        for seed in 0..3 {
            let data = design(120 + seed, 1_000, link, &beta, &CUTS);
            let mut m = model_by_probability(3, 4, link, Decay::Halflife(200.0));
            let mut at = None;
            let mut ll = Vec::new();
            for (i, (x, y)) in data.iter().enumerate() {
                let gap = at.is_none() && m.start.tried > 0 && !m.start.done;
                let dt = if gap { 200.0 * 20.0 } else { 1.0 };
                let s = m.step(x, &[Some(*y as f64)], dt, 1.0);
                if gap {
                    at = Some(i);
                    assert_eq!((m.start.tried, m.start.learned), (0, 1), "{link:?} {seed}");
                    assert!(!m.start.installed);
                } else if at.is_some() {
                    ll.push(-s.pred[1 + y].ln());
                }
            }
            assert!(at.is_some(), "{link:?} {seed}: no pending start");
            assert!(m.params.iter().all(|v| v.is_finite() && v.abs() < 50.0));
            let served: Vec<f64> = ll.into_iter().filter(|v| !v.is_nan()).collect();
            let mean = served.iter().sum::<f64>() / served.len() as f64;
            assert!(
                served.len() > 500 && mean < 1.3,
                "{link:?} {seed}: {} {mean}",
                served.len()
            );
        }
    }
}
