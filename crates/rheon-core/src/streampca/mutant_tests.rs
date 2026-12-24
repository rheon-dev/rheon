//! `StreamPca`'s tests for what a changed operator could slip past: the
//! refusals at their exact edges, the state's size and the settings' words,
//! read against the module docs and the state's own encoding.

use super::*;
use crate::{Decay, OnlineModel};

fn cfg(k: usize, r: usize, method: PcaMethod) -> StreamPcaCfg {
    StreamPcaCfg {
        n_features: k,
        n_components: r,
        method,
        decay: Decay::Lam(0.9),
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    }
}

/// A method's name is the word a spec writes for it, which is the word it is
/// saved as, and the refusal of a rate under another method says it.
#[test]
fn a_method_is_named_as_a_spec_writes_it() {
    for (method, word) in [
        (PcaMethod::Svd, "svd"),
        (PcaMethod::Ccipca, "ccipca"),
        (PcaMethod::Oja, "oja"),
    ] {
        assert_eq!(method.name(), word);
        let saved = rmp_serde::to_vec(&method).unwrap();
        assert_eq!(rmp_serde::from_slice::<String>(&saved).unwrap(), word);
    }
    for method in [PcaMethod::Svd, PcaMethod::Ccipca] {
        let e = StreamPca::new(StreamPcaCfg {
            learning_rate: Some(1.0),
            ..cfg(3, 2, method)
        })
        .unwrap_err();
        assert!(
            e.contains(&format!("the method is \"{}\"", method.name())),
            "{e}"
        );
    }
}

/// With no features at all, the refusal is that there are none: it does not
/// also call one component more than the zero features.
#[test]
fn no_features_is_refused_for_the_features_alone() {
    let e = StreamPca::new(cfg(0, 1, PcaMethod::Svd)).unwrap_err();
    assert!(e.contains("at least one feature"), "{e}");
    assert!(!e.contains("at most the number of features"), "{e}");
}

/// A state of exactly `max_state_bytes` fits under it, and one byte less
/// refuses it.
#[test]
fn a_state_of_exactly_the_cap_fits() {
    let base = cfg(7, 3, PcaMethod::Svd);
    let bytes = base.state_bytes();
    let with = |cap: u64| {
        StreamPca::new(StreamPcaCfg {
            max_state_bytes: Some(cap),
            ..base.clone()
        })
    };
    assert!(with(bytes).is_ok());
    assert!(
        with(bytes - 1)
            .unwrap_err()
            .contains("past max_state_bytes")
    );
}

/// Before a row of weight there is no effective count of rows: Kish's `N` is
/// 0, not the `0 / 0` of its formula.
#[test]
fn kishs_count_before_any_weight_is_zero() {
    let mut m = StreamPca::new(cfg(3, 2, PcaMethod::Svd)).unwrap();
    assert_eq!(m.n_kish(), 0.0);
    m.step(&[1.0, 2.0, 3.0], &[], 1.0, 0.0);
    assert_eq!(m.n_kish(), 0.0);
}

/// Nothing is emitted below `min_weight`, and everything from the row where
/// the weight reaches it: the row whose weight before it is exactly
/// `min_weight` is emitted, the one before is not.
#[test]
fn the_row_at_min_weight_is_emitted() {
    let base = StreamPcaCfg {
        decay: Decay::Halflife(f64::INFINITY),
        ..cfg(3, 1, PcaMethod::Svd)
    };
    let mut plain = StreamPca::new(base.clone()).unwrap();
    let mut gated = StreamPca::new(StreamPcaCfg {
        min_weight: 30.0,
        ..base
    })
    .unwrap();
    for i in 0..40 {
        let t = f64::from(i);
        let x = [
            10.0 * (1.7 * t).sin(),
            (2.9 * t).cos(),
            0.1 * (0.37 * t).sin(),
        ];
        let p = plain.step(&x, &[], 1.0, 1.0);
        let g = gated.step(&x, &[], 1.0, 1.0);
        assert_eq!(g.n_eff, t);
        if i >= 6 {
            assert!(p.pred[0].is_finite(), "row {i}");
        }
        assert_eq!(g.pred[0].is_finite(), t >= 30.0, "row {i}");
    }
}
