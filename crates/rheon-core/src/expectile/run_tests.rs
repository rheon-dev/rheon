//! A refit's run and an adaptive try: where the run starts from, and what
//! the room and the try commit on.

use super::tests::cfg_of;
use super::*;

/// A model holding `rows` of `(x, y)` at weight 1, unfitted, its fit zeros.
fn holding(rows: &[(f64, f64)]) -> Expectile {
    let c = ExpectileCfg {
        adaptive_refit: true,
        ..cfg_of(1, 0.9)
    };
    let mut m = Expectile::new(c).unwrap();
    m.refit[0].rows = rows.iter().flat_map(|&(x, y)| [x, y, 1.0]).collect();
    m.refit[0].learned = rows.len() as u32;
    m
}

const ROWS: [(f64, f64); 6] = [
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 9.0),
    (3.0, 4.0),
    (4.0, 12.0),
    (5.0, 7.0),
];

/// The passes of a fit of `m`'s rows and frozen sums from `warm`.
fn passes_from(m: &mut Expectile, warm: Option<&[f64]>) -> u32 {
    m.load_fit(0);
    m.work.fit.refit(2, 0.9, warm).unwrap().passes
}

/// A refit starts from the fit in hand where there is one: a fit marked
/// fitted, or that of a sliding buffer, marked or not. With neither it
/// starts from least squares.
#[test]
fn a_refit_starts_from_the_fit_in_hand_where_there_is_one() {
    // Every target is above the zero fit, so its sides give a first pass
    // that is least squares again: one pass more than from least squares.
    for (fitted, sliding) in [(false, false), (true, false), (false, true)] {
        let mut m = holding(&ROWS);
        if sliding {
            m.slide(0, &[0.0, 1.0]);
            m.refit[0].rows = ROWS.iter().flat_map(|&(x, y)| [x, y + 1.0, 1.0]).collect();
        }
        m.fitted[0] = fitted;
        let (cold, warm) = (
            passes_from(&mut m, None),
            passes_from(&mut m, Some(&[0.0; 2])),
        );
        assert_ne!(cold, warm, "fitted {fitted}, sliding {sliding}");
        m.run_refit(0, None);
        let want = if fitted || sliding { warm } else { cold };
        assert_eq!(
            m.refit[0].passes, want,
            "fitted {fitted}, sliding {sliding}"
        );
    }
}

/// At the room between doublings, the replay the last try passed stands: the
/// room commits rather than slides.
#[test]
fn the_room_commits_on_a_replay_the_last_try_passed() {
    for replayed in [false, true] {
        let mut m = holding(&ROWS);
        m.refit[0].replayed = replayed;
        let due = RefitDue {
            doubling: false,
            room: true,
        };
        m.run_refit(0, Some(due));
        assert_eq!(m.refit[0].done, replayed);
        assert_eq!(m.refit[0].frozen > 0, !replayed);
    }
}

/// The first try has no earlier fit to replay from, and does not commit,
/// though the fit in hand is the batch fit of the rows.
#[test]
fn the_first_try_never_commits() {
    let rows: Vec<(f64, f64)> = (0..400)
        .map(|i| (f64::from(i % 7), f64::from(i % 5)))
        .collect();
    for tried in [0, 20] {
        let mut m = holding(&rows);
        m.load_fit(0);
        let got = m.work.fit.refit(2, 0.9, None).unwrap();
        m.beta[0] = got.beta.clone();
        m.refit[0].tried = tried;
        let (committed, replay) = m.adaptive_check(0, Some(&got), false);
        assert_eq!(committed, tried > 0, "{replay}");
        assert_eq!(replay.is_finite(), tried > 0);
    }
}

/// A sliding buffer's try reads no leverage: at the room only the replay and
/// the plateau decide.
#[test]
fn a_sliding_buffers_try_commits_on_its_replay_alone() {
    // One row far out in the feature holds the fit's leverage.
    let mut rows: Vec<(f64, f64)> = (0..12)
        .map(|i| (f64::from(i % 3), f64::from(i % 5)))
        .collect();
    rows.push((1000.0, 3.0));
    for sliding in [false, true] {
        let mut m = holding(&rows);
        if sliding {
            m.slide(0, &[0.0, 0.0]);
            m.refit[0].rows = rows.iter().flat_map(|&(x, y)| [x, y, 1.0]).collect();
        }
        m.load_fit(0);
        let got = m.work.fit.refit(2, 0.9, None).unwrap();
        m.beta[0] = got.beta.clone();
        m.refit[0].tried = 8;
        let (committed, replay) = m.adaptive_check(0, Some(&got), false);
        assert!(replay <= crate::refit_rule::REPLAY_CUT, "{replay}");
        assert_eq!(committed, sliding);
    }
}
