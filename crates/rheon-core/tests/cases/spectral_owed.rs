//! `spectral`'s clock owed to a target's sums (PLAN 801, within schema 76):
//! a part of `mod.rs`, kept apart to hold that file under the repository's
//! size cap for a source file. Without a decay a row whose target is null
//! leaves the sums as they are and owes them its clock step, turned once at
//! the next learned row; the stream's last row before the save is null
//! (`i % 11 == 7` at row 40), so the state owes each target a turn.

use super::*;

pub(super) fn cases() -> Vec<Case> {
    vec![case!(
        "spectral_ls_owed",
        "Spectral",
        Spectral,
        Spectral::new(SpectralCfg {
            n_targets: 2,
            frequencies: vec![0.2, 0.7],
            spacing: 1.0,
            decay: Decay::Halflife(f64::INFINITY),
            method: rheon_core::SpectralMethod::LombScargle,
            scaling: SpectralScaling::Density,
            detrend: true,
            min_weight: 0.0,
            max_state_bytes: None,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
        })
        .unwrap(),
        0,
        Targets::Linear(2),
        41
    )]
}
