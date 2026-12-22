//! Kept `v61/` to `v75/` `quantile` states under the vanishing *conquer*
//! bandwidth and centered signed IQR residual scale (PLAN 821, rule 5's
//! ninety-third exception, granted by the user 2026-12-21).
//!
//! From schema 76, `quantile` uses:
//! - centered IQR scale `(Q_0.75(r) - Q_0.25(r)) / (2 * Phi^-1(3/4))` via a
//!   bounded signed 32-bin/6-octave sketch (`iqr: Vec<SignedEwQuantile>`) and
//!   signed residuals in open refit buffers (`RefitBuf::signed = true`), and
//! - the vanishing *conquer* bandwidth `max(eps, min(1.0, ((k + ln max(n, 1)) / n)^0.4))`
//!   with true decayed Kish sample size `n = (sum v_i)^2 / sum v_i^2` (`vsq`).
//!
//! A state saved before schema 76 loads under tier (a)/(c):
//! - pre-76 `mad` sketches (unsigned `|e|`) remain as a fallback until the fresh
//!   `iqr` sketches accumulate spread after load;
//! - pre-76 open refit buffers (`signed = false`) keep reading their stored
//!   unsigned `|e|` until their refit runs, at which point the refit computes
//!   exact signed residuals and populates `iqr`;
//! - `vsq` is seeded from `wsq` when `wsq` is present (exact for undecayed
//!   streams, decaying to true `sum v_i^2` under forgetting), and kept empty
//!   when `wsq` is empty (pre-73 states);
//! - `n_eff` (`weight_sum`) and nullity continue to the bit; every prediction
//!   stays within its measured bound.

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema < 76 && name.starts_with("quantile")
}

/// Measured bound per `(schema, name)` (measured move on macOS arm64 plus ~10%).
fn bound_for(schema: u32, name: &str) -> f64 {
    match (schema, name) {
        (61..=67, "quantile") => 0.0024,
        (64 | 67, "quantile_mad") => 0.0044,
        (64 | 67, "quantile_refit") => 0.0078,
        (64, "quantile_refit_done") => 0.0165,
        (67, "quantile_refit_done") => 0.0160,
        (72, "quantile") => 0.0075,
        (72, "quantile_mad") => 0.0360,
        (72, "quantile_refit") => 0.0078,
        (72, "quantile_refit_done") => 0.0144,
        (72, "quantile_refit_span") => 0.0170,
        (72, "quantile_uneven") => 0.0130,
        (75, "quantile") => 0.0057,
        (75, "quantile_mad") => 0.0116,
        (75, "quantile_refit") => 0.0123,
        (75, "quantile_refit_done") => 0.0060,
        (75, "quantile_refit_span") => 0.0168,
        (75, "quantile_uneven") => 1e-12,
        _ => panic!("unexpected kept quantile fixture: v{schema}/{name}"),
    }
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, schema: u32, what: &str) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let bound = bound_for(schema, f.name);
    let (mut moved, mut largest) = (0usize, 0.0f64);
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            frozen.n_eff.to_bits(),
            "{what}, row {i}: n_eff {} against {}",
            got.n_eff,
            frozen.n_eff
        );
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}, row {i}");
        for (g, w) in got.pred.iter().zip(&frozen.pred) {
            assert_eq!(g.is_nan(), w.is_nan(), "{what}, row {i}: {g} against {w}");
            if g.is_nan() || g.to_bits() == w.to_bits() {
                continue;
            }
            moved += 1;
            let gap = (g - w).abs() / (1.0 + w.abs());
            assert!(
                gap <= bound,
                "{what}, row {i}: {g:e} against {w:e}, {gap:e} of 1 + |frozen|"
            );
            largest = largest.max(gap);
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: {moved} predictions moved, at most {largest:.6e}");
    }
}
