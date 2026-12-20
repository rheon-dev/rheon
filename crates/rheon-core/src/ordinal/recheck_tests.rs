//! Fable's second re-check of `ordinal`: the step's order rule, a fit no
//! row can move, and the ridge in the start's recursion. Each test failed
//! on the build before its fix.

use super::review_tests::{BETA, CUTS, design, model};
use super::*;

/// One stream's figures: the failed steps, the served rows' mean log
/// loss, whether every served probability is finite, and the parameters'
/// largest move over the last 100 rows.
struct Run {
    failed: u64,
    loss: f64,
    finite: bool,
    late_move: f64,
    failed_late: u64,
    longest: usize,
}

fn run(m: &mut Ordinal, data: &[(Vec<f64>, usize)]) -> Run {
    let (mut sum, mut served, mut finite) = (0.0, 0usize, true);
    let (mut at, mut failed_at) = (Vec::new(), 0);
    let (mut run_len, mut longest) = (0, 0);
    for (i, (x, y)) in data.iter().enumerate() {
        let before = m.solve_failures();
        if i + 100 == data.len() {
            at = m.params.clone();
        }
        if 4 * i == 3 * data.len() {
            failed_at = m.solve_failures();
        }
        let s = m.step(x, &[Some(*y as f64)], 1.0, 1.0);
        run_len = if m.solve_failures() > before {
            run_len + 1
        } else {
            0
        };
        longest = longest.max(run_len);
        let p = &s.pred[1..];
        if !p[*y].is_nan() {
            finite &= p.iter().all(|v| v.is_finite());
            sum -= p[*y].ln();
            served += 1;
        }
    }
    let late_move = at
        .iter()
        .zip(&m.params)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    Run {
        failed: m.solve_failures(),
        loss: sum / served.max(1) as f64,
        finite,
        late_move,
        failed_late: m.solve_failures() - failed_at,
        longest,
    }
}

/// The class shares' entropy: the log loss of predicting the shares alone.
fn entropy(data: &[(Vec<f64>, usize)], nc: usize) -> f64 {
    let mut n = vec![0.0; nc];
    for (_, y) in data {
        n[*y] += 1.0;
    }
    let t = data.len() as f64;
    n.iter()
        .filter(|&&v| v > 0.0)
        .map(|&v| -(v / t) * (v / t).ln())
        .sum()
}

/// A rare upper class keeps its gap: no step closes a gap past 0 (the
/// step's order rule), so the thresholds stay apart and the fit keeps
/// moving. Without the rule a step closed the rare class's gap to 0 in the
/// doubles under the cloglog at a half-life of 50 rows (shares about 0.56,
/// 0.41, 0.02, 0.01), every later step failed (14,981 of 20,000 rows on the
/// first seed), and the dead fit was served at a log loss of `inf`. With
/// it, a gap still sinks to about `10⁻¹³` on three seeds of six, where the
/// solve's factor refuses `H` (its pivot under `10⁻¹²` of its diagonal):
/// 41, 49 and 178 failed steps, the longest run 131 rows, the fit moving
/// again after each, and on one seed the fit dead at the mean row and
/// started again (the test below). The served log loss is 0.48 to 0.55
/// against the shares' 0.81.
#[test]
fn a_rare_class_keeps_its_gap() {
    let cuts = [-1.0, 2.2, 2.9];
    for seed in 0..6 {
        let data = design(300 + seed, 20_000, OrdinalLink::Cloglog, &BETA, &cuts);
        let mut m = model(3, 4, OrdinalLink::Cloglog, Decay::Halflife(50.0));
        let r = run(&mut m, &data);
        let h = entropy(&data, 4);
        assert!(
            r.loss < h && r.finite && r.late_move > 0.0 && r.failed < 400,
            "seed {seed}: {} failed steps, {} in a row, served log loss {} against the shares' {h}",
            r.failed,
            r.longest,
            r.loss
        );
    }
    for seed in 0..6 {
        let data = design(320 + seed, 12_000, OrdinalLink::Cloglog, &BETA, &CUTS);
        let mut m = model(3, 4, OrdinalLink::Cloglog, Decay::Halflife(10.0));
        let r = run(&mut m, &data);
        assert!(
            r.failed == 0 && r.finite,
            "h 10 seed {seed}: {} failed steps",
            r.failed
        );
    }
}

/// A fit that gives a listed class no probability at the prior's own mean
/// row is no fit, and starts again: under the cloglog at half-lives of 3
/// and 5 rows a fit could run out to where no row moves it, and every
/// later step failed (8,219 of 12,000 on one seed at a half-life of 3,
/// with the order rule in). With the restart: at most 659 failed steps a
/// stream, none in its last quarter, and the fit moving at its end.
#[test]
fn a_fit_no_row_can_move_starts_again() {
    for h in [3.0, 5.0] {
        for seed in 0..8 {
            let data = design(340 + seed, 12_000, OrdinalLink::Cloglog, &BETA, &CUTS);
            let mut m = model(3, 4, OrdinalLink::Cloglog, Decay::Halflife(h));
            let r = run(&mut m, &data);
            assert!(
                r.finite && r.late_move > 0.0 && r.failed_late <= 30,
                "h {h} seed {seed}: {} failed, {} in the last quarter, late move {}",
                r.failed,
                r.failed_late,
                r.late_move
            );
        }
    }
}

/// The ridge is whole in every batch fit of the start, so the recursion
/// between tries keeps it whole too: the rows' gradient that balanced the
/// last step's ridge decays, the ridge does not. With it faded in the
/// recursion, the replay read the ridge's fade as the one pass's
/// disagreement, the start ran to its room and said, falsely, that the
/// one-pass fit differs from the batch fit.
#[test]
fn the_ridge_stays_whole_in_the_start() {
    let triple: Vec<f64> = BETA.iter().map(|b| 3.0 * b).collect();
    for seed in 0..4 {
        let data = design(360 + seed, 30_000, OrdinalLink::Logit, &triple, &CUTS);
        let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(600.0));
        let mut done_at = None;
        for (i, (x, y)) in data.iter().enumerate() {
            m.step(x, &[Some(*y as f64)], 1.0, 1.0);
            if done_at.is_none() && m.start.done {
                done_at = Some(i + 1);
            }
        }
        assert!(
            !m.start.at_room && done_at.is_some(),
            "seed {seed}: at the room {}, committed at {done_at:?}",
            m.start.at_room
        );
    }
}

/// A restart keeps the room's latch, as a buffer emptied by its decay
/// does: the room was reached in the stream's life, counted once, and a
/// stream that restarts raises its notice once.
#[test]
fn a_restart_keeps_the_rooms_latch() {
    let data = design(17, 1_400, OrdinalLink::Logit, &BETA, &CUTS);
    let c = OrdinalCfg {
        n_features: 3,
        n_classes: 4,
        max_state_bytes: Some(8 * 6 * 300),
        decay: Decay::Halflife(200.0),
        ..OrdinalCfg::default()
    };
    let mut m = Ordinal::new(c).unwrap();
    m.work.hook.replay_refused = true;
    let mut notices = 0;
    for (i, (x, y)) in data.iter().enumerate() {
        let dt = if i == 1_000 { 200.0 * 30.0 } else { 1.0 };
        m.step(x, &[Some(*y as f64)], dt, 1.0);
        notices += usize::from(m.take_room_notice().is_some());
        if i == 999 {
            assert!(m.start.at_room);
        }
        if i == 1_000 {
            assert_eq!(m.start.learned, 1, "no restart");
        }
    }
    assert!(m.refit_status()[0].at_room);
    assert_eq!(notices, 1);
}

/// A pending start whose every buffered row its decay has forgotten (a
/// gap past about 500 half-lives) starts again as a restart does: the
/// class weights, the labeled weight and the fit go with the rows.
#[test]
fn a_buffer_the_decay_empties_starts_again() {
    let data = design(18, 200, OrdinalLink::Logit, &BETA, &CUTS);
    let mut m = model(3, 4, OrdinalLink::Logit, Decay::Halflife(50.0));
    for (x, y) in &data[..40] {
        m.step(x, &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.start.installed && !m.start.done);
    // A null label after a gap of 1,030 half-lives: no row is learned, so
    // only the buffer's decay can see the gap.
    m.step(&data[40].0, &[None], 50.0 * 1_030.0, 1.0);
    assert!(m.start.rows.is_empty());
    assert_eq!(m.w_label, 0.0);
    assert!(m.class_w.iter().all(|&w| w == 0.0), "{:?}", m.class_w);
    assert!(!m.start.installed);
}
