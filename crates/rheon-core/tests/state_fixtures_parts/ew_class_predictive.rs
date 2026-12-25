//! Kept `ew_class` states under a Gaussian likelihood, whose served
//! probabilities are since PLAN 908 each class's posterior predictive density
//! (rule 5's hundred-and-ninth exception, the user's, 2026-12-25).
//!
//! What is held: the state loads and saves the current fixture's bytes, the
//! same rows learned by this build, as before (the caller's check, which no
//! rule here loosens): every sum goes on to the bit. After the load it goes on
//! as that fixture does, every output to the bit; `weight_sum` and every null
//! are the frozen continuation's own; and the probabilities part from the
//! frozen ones by at most the case's bound in [`CASES`], the largest move
//! measured on macOS arm64 (2026-12-25), rounded up; the class named is the
//! one of the largest probability. `ew_class_window` and
//! `ew_class_fixed_window` are held by `CUT_AT_READ` as they were, and
//! `ew_class_priors_reg` and `ew_class_var_smoothing`, scikit-learn's
//! Gaussians, to the bit.

use super::*;

const CASES: &[(&str, f64)] = &[
    ("ew_class", 0.66),
    ("ew_class_diag", 0.74),
    ("ew_class_full_oas", 0.39),
    ("ew_class_full_oas_diag", 0.35),
    ("ew_class_tied_lw", 0.25),
    ("ew_class_tied_lw_diag", 0.43),
    ("ew_class_window_flat", 0.45),
    ("ew_class_window_flat_diag", 0.16),
];

fn bound(schema: u32, name: &str) -> Option<f64> {
    let case = CASES.iter().find(|&&(n, _)| n == name)?;
    (schema <= 75).then_some(case.1)
}

pub(super) fn kept(schema: u32, name: &str) -> bool {
    bound(schema, name).is_some()
}

/// One continued row: `now` is the current fixture's, `frozen` the kept
/// file's own, and `moved` the largest move of a probability so far.
pub(super) fn check_row(got: &Out, now: &Out, frozen: &Out, tol: f64, moved: &mut f64, what: &str) {
    same_out(&format!("{what}, against the current"), got, now, tol);
    assert!(agree(got.n_eff, frozen.n_eff, tol), "{what}: weight_sum");
    assert_eq!(got.pred.len(), frozen.pred.len(), "{what}");
    for (i, (g, w)) in got.pred.iter().zip(&frozen.pred).enumerate() {
        assert_eq!(g.is_nan(), w.is_nan(), "{what}: {g} against {w}");
        // Slot 0 is the class named, the largest of the probabilities after it.
        if w.is_finite() && i > 0 {
            *moved = moved.max((g - w).abs());
        }
    }
    let (class, p) = got.pred.split_first().unwrap();
    if class.is_finite() {
        assert!(p.iter().all(|v| *v <= p[*class as usize]), "{what}: class");
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{what}: sum");
    }
}

pub(super) fn done(schema: u32, name: &str, moved: f64, what: &str) {
    let bound = bound(schema, name).unwrap();
    eprintln!("{what}: moved from its frozen continuation by at most {moved:e}");
    assert!(
        moved > 0.0 && moved <= bound,
        "{what}: moved by {moved:e}, not above 0 and at most {bound:e}"
    );
}
