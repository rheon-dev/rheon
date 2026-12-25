//! The atoms a kernel member holds in a share of bytes, and how a refusal
//! says to lower them.

use super::*;
use crate::krls::KernelKind;
use crate::{Decay, WindowClosed};

fn krls_cfg() -> KrlsCfg {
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
        max_atoms: None,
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

fn bytes_at(cfg: &KrlsCfg, atoms: usize) -> u64 {
    full_bytes(&KrlsCfg {
        max_atoms: Some(atoms),
        ..cfg.clone()
    })
}

/// The most atoms a share holds is the last count whose full dictionary
/// fits, found here by trying each; none where not one does, and none for a
/// window.
#[test]
fn the_atoms_a_share_holds_are_the_last_that_fit() {
    let cfg = krls_cfg();
    for share in [
        bytes_at(&cfg, 1) - 1,
        bytes_at(&cfg, 1),
        bytes_at(&cfg, 7),
        bytes_at(&cfg, 8) - 1,
        bytes_at(&cfg, 50),
        u64::MAX,
    ] {
        let want = (1..=40).filter(|&m| bytes_at(&cfg, m) <= share).max();
        let got = std::thread::spawn({
            let cfg = cfg.clone();
            move || atoms_up_to(&cfg, 40, share)
        });
        for _ in 0..1000 {
            if got.is_finished() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(got.is_finished(), "did not return at {share}");
        assert_eq!(got.join().unwrap(), want, "{share}");
    }
    let windowed = KrlsCfg {
        window_rows: Some(8),
        ald_threshold: None,
        ..cfg
    };
    assert_eq!(atoms_up_to(&windowed, 40, u64::MAX), None);
}

/// A member whose width is measured is lowered by giving the width, with no
/// smaller dictionary named where the one it has then fits.
#[test]
fn a_width_given_is_named_without_atoms_where_the_dictionary_then_fits() {
    let measured = KrlsCfg {
        gamma: None,
        scale_precision: Some(0.01),
        max_atoms: Some(5),
        ..krls_cfg()
    };
    let given = KrlsCfg {
        scale_precision: None,
        ..measured.clone()
    };
    let share = bytes_at(&given, 5);
    assert!(bytes_at(&measured, 1) > share, "the sketches do not fit");
    let m = Krls::new(measured).unwrap();
    assert_eq!(lower_atoms(&m, share).as_deref(), Some("set gamma in base"));
}
