//! What a prior's read-time clock keeps.

use super::settle::{PriorClock, fill_prior_solved_w};

/// A clock holding no stamp and no solved weight is empty.
#[test]
fn a_prior_clock_is_empty_only_with_nothing_kept() {
    assert!(PriorClock::default().is_empty());
    let stamped = PriorClock {
        newest: Some(crate::Stamp::Ns(0)),
        ..PriorClock::default()
    };
    assert!(!stamped.is_empty());
    let solved = PriorClock {
        solved_w: vec![1.0],
        ..PriorClock::default()
    };
    assert!(!solved.is_empty());
}

/// Each target's decayed weight at its solve is kept, and -1 where no valid
/// prior applied.
#[test]
fn the_solved_weight_is_kept_where_a_prior_applied() {
    let priors = vec![vec![0.5, 1.0], vec![f64::NAN, 1.0]];
    let mut pc = PriorClock::default();
    fill_prior_solved_w(&mut pc, Some(&priors), &[8.0, 4.0, 2.0], 0.5, 2);
    assert_eq!(pc.solved_w, vec![4.0, -1.0, -1.0]);
    fill_prior_solved_w(&mut pc, None, &[8.0, 4.0], 1.0, 2);
    assert_eq!(pc.solved_w, vec![-1.0, -1.0]);
}
