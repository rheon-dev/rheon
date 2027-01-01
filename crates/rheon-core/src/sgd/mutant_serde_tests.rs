//! What `sgd` writes and reads back (mutation testing of `sgd.rs`'s hand-written
//! `Serialize` impls).
//!
//! Both impls count the fields they write and leave the optional ones out until
//! one of them holds something. MessagePack's compact form writes that count
//! first, so a wrong count or a condition that drops a set field reads back as
//! another value. Each case is followed by a sentinel byte: a count short of the
//! fields leaves them in front of it, and a count past them reads it as a field.

use super::*;

/// `v` and a sentinel, through MessagePack both ways: the compact form and the
/// named one.
fn round_trips<T>(v: &T)
where
    T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let compact = rmp_serde::to_vec(&(v, 7u8)).unwrap();
    let named = rmp_serde::to_vec_named(&(v, 7u8)).unwrap();
    for bytes in [compact, named] {
        let (back, sentinel): (T, u8) =
            rmp_serde::from_slice(&bytes).unwrap_or_else(|e| panic!("{v:?}: {e}"));
        assert_eq!(&back, v);
        assert_eq!(sentinel, 7, "{v:?}");
    }
}

fn plain() -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 5.0,
        clip_gradient: 1e12,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        l1: 0.0,
        average: false,
        invariant: false,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// Each optional field, alone and with the others, is written and read back.
#[test]
fn a_config_reads_back_as_written_whichever_optional_field_is_set() {
    for bits in 0..64u32 {
        let on = |b: u32| bits & (1 << b) != 0;
        let c = SgdCfg {
            start_outlier_threshold: if on(5) { 4.0 } else { 2.0 },
            l1: if on(0) { 0.25 } else { 0.0 },
            average: on(1),
            invariant: on(2),
            max_state_bytes: on(3).then_some(4096),
            refit_clock: on(4).then_some(30.0),
            eps_outlier_threshold: if on(5) {
                12.0
            } else {
                crate::EPS_OUTLIER_THRESHOLD
            },
            ..plain()
        };
        round_trips(&c);
    }
}

/// A level writes its scale and its settled flag only once one holds
/// something: each combination reads back, and an idle level writes the two
/// weights alone.
#[test]
fn a_level_reads_back_as_written_whichever_optional_field_is_set() {
    for w2_scale in [0, -3, 5] {
        for done in [false, true] {
            round_trips(&Level {
                w: 1.5,
                w2: 2.25,
                w2_scale,
                done,
            });
        }
    }
    let idle = Level {
        w: 1.5,
        w2: 2.25,
        w2_scale: 0,
        done: false,
    };
    // A two-element array: its header and two 9-byte doubles.
    assert_eq!(rmp_serde::to_vec(&idle).unwrap().len(), 1 + 2 * 9);
}
