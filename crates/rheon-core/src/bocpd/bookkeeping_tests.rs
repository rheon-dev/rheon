//! What `bocpd` keeps beside its posterior: the joint's held sum, the held
//! hazard branches, the warm-up's start under its cap, the bytes and reasons
//! it reports, and the flags a saved state leaves out when false.

use super::held::{EXPS_TAKEN, LengthSlot};
use super::tests::{Normals, cfg};
use super::*;
use crate::{OnlineModel, Reason};

/// Up to the row whose oldest run first reaches the cap, a fold moves
/// nothing, nothing is pruned, and the joint's sum is held: the sum of the
/// joint as it stands. Past it a fold merges two runs and drops it.
#[test]
fn the_joints_held_sum_is_the_sum_of_the_joint() {
    for max_run in [3, 6] {
        let c = BocpdCfg { max_run, ..cfg(2) };
        let mut m = Bocpd::new(c).unwrap();
        let mut g = Normals::new(3);
        for row in 0..40 {
            m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
            let want = (row + 2 <= max_run).then(|| log_sum_exp(&m.logjoint).to_bits());
            assert_eq!(
                m.joint_z.0.map(f64::to_bits),
                want,
                "max_run {max_run} row {row}"
            );
        }
    }
}

/// Under pruning the joint changes under the sum: whatever is held is still
/// the joint's.
#[test]
fn a_pruned_or_folded_joint_never_keeps_a_stale_sum() {
    for (max_run, prune_below) in [(4, 0.05), (50, 0.01), (7, 1e-4)] {
        let c = BocpdCfg {
            max_run,
            prune_below,
            ..cfg(1)
        };
        let mut m = Bocpd::new(c).unwrap();
        let mut g = Normals::new(8);
        for row in 0..200 {
            let jump = if (row / 17) % 2 == 0 { 0.0 } else { 6.0 };
            m.step(&[g.normal() + jump], &[], 1.0, 1.0);
            if let Some(z) = m.joint_z.0 {
                assert_eq!(
                    z.to_bits(),
                    log_sum_exp(&m.logjoint).to_bits(),
                    "{max_run} {prune_below} row {row}"
                );
            }
        }
    }
}

/// A row whose hazard or step is the last row's takes the branches held from
/// it, the same bits.
#[test]
fn a_repeated_hazard_takes_the_held_branches() {
    let m = Bocpd::new(cfg(1)).unwrap();
    let sentinel = Branches {
        ln_break: -1.25,
        ln_grow: -0.5,
    };
    let mut held = HeldBranches(Some((m.cfg.hazard.to_bits(), sentinel)));
    let (_, next) = m.before_row_held(&[], 1.0, &mut held);
    let Some(NextHazard::Fixed(b)) = next else {
        panic!("a fixed hazard");
    };
    assert_eq!((b.ln_break, b.ln_grow), (-1.25, -0.5));
}

fn warming_model() -> Bocpd {
    Bocpd::new(BocpdCfg {
        prior_mean: None,
        prior_scale: None,
        prior_nu: None,
        ..cfg(2)
    })
    .unwrap()
}

/// The warm-up starts when one more row would take its buffer past the cap,
/// and not before; without a span nothing is warned.
#[test]
fn a_warm_up_starts_at_the_row_that_fills_its_cap() {
    let mut m = warming_model();
    let cap = m.warm_bytes(4);
    m.set_state_cap(Some(cap));
    assert_eq!(m.active_cap(), cap);
    let mut g = Normals::new(5);
    for row in 1..=4 {
        assert!(m.warming(), "row {row}");
        assert_eq!(m.own_reason(), Reason::WarmRows);
        assert_eq!(m.held_state(), None);
        m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
        assert_eq!(m.take_state_warning(), None, "row {row}");
    }
    assert!(!m.warming());
    assert_eq!(m.own_reason(), Reason::None);
}

/// The bytes grown are the live runs' and the warm-up rows'; a warm-up over
/// a span holds its rows against its cap.
#[test]
fn the_bytes_are_the_runs_and_the_buffered_rows() {
    let mut m = warming_model();
    let mut g = Normals::new(5);
    m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
    m.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
    assert!(m.warming());
    // Two buffered rows of two features, and one run.
    assert_eq!(m.grown_bytes(), Some(m.run_bytes(1) + 2 * (2 + 4) * 8));

    let mut span = Bocpd::new(BocpdCfg {
        prior_mean: None,
        prior_scale: None,
        prior_nu: None,
        warm_clock: Some(1e9),
        ..cfg(2)
    })
    .unwrap();
    span.set_state_cap(Some(1 << 20));
    for t in 0..2 {
        span.stamp_next(crate::Stamp::from(t as f64));
        span.step(&[g.normal(), g.normal()], &[], 1.0, 1.0);
    }
    assert_eq!(span.held_state(), Some((2 * (2 + 4) * 8, 1 << 20)));
}

/// A saved state keeps the hazard on the clock and the warning raised.
#[test]
fn a_saved_state_keeps_its_flags() {
    let mut m = Bocpd::new(BocpdCfg {
        hazard_on_clock: true,
        ..cfg(1)
    })
    .unwrap();
    m.step(&[0.5], &[], 1.0, 1.0);
    m.warned = true;
    let back: Bocpd = rmp_serde::from_slice(&rmp_serde::to_vec_named(&m).unwrap()).unwrap();
    assert!(back.cfg.hazard_on_clock);
    assert!(back.warned);
}

/// While the warm-up holds the rows, a prediction is every output NaN beside
/// the weight learned; after it, the weight is still reported.
#[test]
fn a_prediction_reports_the_weight_learned() {
    let mut m = warming_model();
    m.step(&[0.5, -0.5], &[], 1.0, 2.0);
    let p = m.predict(&[0.0, 0.0], 1.0);
    assert_eq!(p.n_eff, 2.0);
    assert_eq!(p.pred.len(), Bocpd::n_outputs_for(2));
    assert!(p.pred.iter().all(|v| v.is_nan()));

    let mut m = Bocpd::new(cfg(2)).unwrap();
    m.step(&[0.5, -0.5], &[], 1.0, 2.0);
    assert_eq!(m.predict(&[0.0, 0.0], 1.0).n_eff, 2.0);
}

/// A run is kept where `exp(gap) >= prune_below`, at the band's own edges
/// as elsewhere, and the exponential is taken only within a thousandth of
/// `ln(prune_below)`, where it can decide.
#[test]
fn a_prune_takes_the_exponential_only_where_it_can_decide() {
    let taken = || EXPS_TAKEN.with(std::cell::Cell::get);
    for below in [1e-290f64, 1e-12, 1e-4, 0.3, 1.0] {
        let band = prune_band(below);
        let at = below.ln();
        let ask = |gap: f64| {
            let before = taken();
            assert_eq!(
                prune_keeps(gap, below, band),
                gap.exp() >= below,
                "{below} {gap}"
            );
            taken() - before
        };
        for gap in [at, at - 5e-4, at + 5e-4] {
            assert_eq!(ask(gap), 1, "{below} {gap}: near the cut");
        }
        for gap in [at - 2e-3, at + 2e-3, at - 5.0, at + 5.0, f64::NEG_INFINITY] {
            assert_eq!(ask(gap), 0, "{below} {gap}: away from it");
        }
        ask(band.0);
        ask(band.1);
    }
    // A cut too near the subnormals for the margin decides nothing.
    let band = prune_band(1e-300);
    assert!(band.0.is_nan() && band.1.is_nan());
}

/// A fold of a tail too light to move its heaviest run's joint still drops
/// that tail's mass from the whole: the sum taken before the fold is of a
/// joint no longer there, and is not held.
#[test]
fn a_fold_of_negligible_runs_does_not_hold_the_sum_from_before_it() {
    let c = BocpdCfg {
        max_run: 100,
        ..cfg(1)
    };
    let mut m = Bocpd::new(c).unwrap();
    let mut g = Normals::new(5);
    for _ in 0..4 {
        m.step(&[g.normal()], &[], 1.0, 1.0);
    }
    assert_eq!(m.runs.len(), 5);
    m.cfg.max_run = 3;
    m.logjoint = vec![
        -1000.5102238458372,
        -1000.9986835681925,
        -1000.0,
        -1031.0109608948746,
        -1032.2451986117762,
    ];
    let before = log_sum_exp(&m.logjoint);
    m.prune(None);
    assert_eq!(m.logjoint.len(), 3);
    assert_eq!(m.logjoint[2], -1000.0, "the tail moved its heaviest");
    let after = log_sum_exp(&m.logjoint);
    assert_ne!(before.to_bits(), after.to_bits());
    if let Some(z) = m.joint_z.0 {
        assert_eq!(z.to_bits(), after.to_bits());
    }
}

/// A table of sixteen empty slots.
fn sixteen_slots() -> LengthTerms {
    let empty = LengthSlot {
        key: LengthTerms::EMPTY,
        gamma: 0.0,
        ln_pi: 0.0,
    };
    let mut t = LengthTerms::default();
    t.slots.resize(16, empty);
    t
}

/// A key whose slot another holds is looked for in the next one along, and
/// from the last slot the next is the first.
#[test]
fn a_taken_slot_sends_the_probe_to_the_next_one_along() {
    for want in [3usize, 15] {
        let mut t = sixteen_slots();
        // A key whose own slot is `want`: where every slot holds it, it is
        // found in its own.
        let bits = (1..10_000u64)
            .map(|i| (i as f64).to_bits())
            .find(|&b| {
                t.slots.iter_mut().for_each(|s| s.key = b);
                t.find(b) == want
            })
            .expect("a key of each slot");
        let mut t = sixteen_slots();
        t.slots[want].key = 1.0f64.to_bits() ^ 1;
        assert_eq!(t.find(bits), (want + 1) % 16, "from slot {want}");
    }
}
