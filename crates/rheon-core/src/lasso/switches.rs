//! What a solve does on the way to its answer, recorded for the tests that
//! hold it where a test asks ([`super::solve_schedule_tests`]).

use std::cell::RefCell;

thread_local! {
    /// Each exact step a descent takes: its sweep and the most systems it may
    /// solve.
    pub(super) static FACE_STEPS: RefCell<Option<Vec<(u32, u32)>>> =
        const { RefCell::new(None) };
    /// Each penalty a solve walks through: its l1 and l2 parts.
    pub(super) static WALKED: RefCell<Option<Vec<(f64, f64)>>> =
        const { RefCell::new(None) };
}

pub(super) fn step(sweep: u32, systems: u32) {
    crate::scratch::with_borrow_mut(&FACE_STEPS, |steps| {
        if let Some(steps) = steps {
            steps.push((sweep, systems));
        }
    });
}

pub(super) fn walked(l1: f64, l2: f64) {
    crate::scratch::with_borrow_mut(&WALKED, |walked| {
        if let Some(walked) = walked {
            walked.push((l1, l2));
        }
    });
}
