//! The dictionary a wrapper gives a `krls` base that names none, and what a
//! refusal says to do when the base's dictionary does not fit its share.

use super::*;
use crate::krls::KernelKind;
use crate::{Decay, WindowClosed};

/// A kernel of two features with a given width, at most `max_atoms` atoms.
fn cfg(max_atoms: Option<usize>) -> KrlsCfg {
    KrlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: false,
        kernel: KernelKind::Rbf,
        gamma: Some(1.0),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 1.0,
        max_atoms,
        ald_threshold: Some(1e-3),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: true,
        max_state_bytes: Some(64 << 20),
    }
}

fn full_at(of: &KrlsCfg, atoms: usize) -> u64 {
    full_bytes(&KrlsCfg {
        max_atoms: Some(atoms),
        ..of.clone()
    })
}

/// The share pays a 9-byte number for the count written after it was read,
/// then buys the most atoms up to the default 100; a share too small for one
/// atom still gives one, which the wrapper refuses by its bytes; a window,
/// whose rows are its state, gets none.
#[test]
fn the_default_dictionary_is_what_the_share_holds_less_the_count() {
    let m = Krls::new(cfg(None)).unwrap();
    let at = |atoms: usize| full_at(&cfg(None), atoms);
    assert_eq!(atoms_in(&m, at(7) + 9), Some(7));
    assert_eq!(atoms_in(&m, at(7) + 8), Some(6));
    assert_eq!(atoms_in(&m, 0), Some(1));
    assert_eq!(atoms_in(&m, u64::MAX), Some(DEFAULT_MAX_ATOMS));
    let windowed = Krls::new(KrlsCfg {
        window_rows: Some(8),
        ald_threshold: None,
        ..cfg(None)
    })
    .unwrap();
    assert_eq!(atoms_in(&windowed, u64::MAX), None);
}

/// A dictionary that fits at some smaller count is named by that count; one
/// that no count fits, with its width given, says nothing.
#[test]
fn a_dictionary_is_lowered_to_the_count_that_fits() {
    let given = cfg(Some(5));
    let m = Krls::new(given.clone()).unwrap();
    assert_eq!(
        lower_atoms(&m, full_at(&given, 3)).as_deref(),
        Some("lower max_atoms in base to at most 3")
    );
    assert_eq!(lower_atoms(&m, 0), None);
}

/// A width measured by sketches that do not fit is named to be given, with
/// the smaller count where the dictionary it has still does not fit then.
#[test]
fn a_width_given_names_the_smaller_count_it_needs() {
    let measured = KrlsCfg {
        gamma: None,
        scale_precision: Some(0.01),
        ..cfg(Some(5))
    };
    let share = full_at(&cfg(Some(5)), 3);
    assert!(full_at(&measured, 1) > share, "the sketches do not fit");
    let m = Krls::new(measured).unwrap();
    assert_eq!(
        lower_atoms(&m, share).as_deref(),
        Some("set gamma in base with max_atoms at most 3")
    );
}
