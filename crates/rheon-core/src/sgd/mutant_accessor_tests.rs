//! What `sgd` tells its caller: the state its span refit holds, the cap
//! warning, the Kish counts, the reason it withholds for; and the level of a
//! state saved before the step's cap (mutation testing of `Sgd`'s
//! `OnlineModel` accessors, `step_refits`, `project_after_rescale` and the
//! legacy level in `step_row_into`).

use super::*;
use crate::Constraint;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn base() -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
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
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

fn huber_span(scale: crate::HuberScale) -> SgdCfg {
    SgdCfg {
        loss: SgdLoss::Huber { delta: 1.345 },
        huber_scale: scale,
        refit_clock: Some(1e12),
        ..base()
    }
}

fn held(m: &Sgd) -> u64 {
    m.refit.iter().map(RefitBuf::held_bytes).sum()
}

fn stepped(m: &mut Sgd, i: usize, y: [Option<f64>; 2], w: f64) {
    m.stamp_next(crate::Stamp::Ns(i as i128 * 1_000_000_000));
    let t = i as f64;
    m.step(&[(t * 0.7).sin(), (t * 1.3).cos()], &y, 1.0, w);
}

/// A span refit's state is what its buffers hold, and a row can add one
/// learned row (its features, target and three numbers, and under the MAD six
/// more) to each open buffer, or a run of ageing rows of 32 bytes.
#[test]
fn a_span_refits_state_bytes_are_its_buffers() {
    for (scale, row) in [(crate::HuberScale::Rms, 48), (crate::HuberScale::Mad, 96)] {
        let mut m = Sgd::new(huber_span(scale)).unwrap();
        assert_eq!(m.state_row_bytes(), Some(2 * row), "{scale:?}");
        let (before, cap) = m.held_state().unwrap();
        assert_eq!(before, held(&m));
        assert_eq!(cap, crate::clock_span::DEFAULT_STATE_BYTES);
        for i in 0..6 {
            stepped(&mut m, i, [Some(1.0 + i as f64), Some(-1.0)], 1.0);
            assert_eq!(m.held_state().unwrap().0, held(&m));
        }
        assert!(held(&m) > before);
        // The buffers closed, a row adds nothing.
        m.refit.iter_mut().for_each(|b| {
            let _ = b.take();
        });
        assert_eq!(m.state_row_bytes(), Some(0));
    }
    for c in [
        base(),
        SgdCfg {
            refit_clock: None,
            ..huber_span(crate::HuberScale::Mad)
        },
    ] {
        let m = Sgd::new(c).unwrap();
        assert_eq!((m.held_state(), m.state_row_bytes()), (None, None));
    }
}

/// A caller's cap holds under Huber, whose buffers the data sizes, and is
/// not written under another loss.
#[test]
fn a_state_cap_is_taken_under_huber_alone() {
    let mut m = Sgd::new(huber_span(crate::HuberScale::Rms)).unwrap();
    m.set_state_cap(Some(5000));
    assert_eq!(m.held_state().map(|h| h.1), Some(5000));
    let mut m = Sgd::new(base()).unwrap();
    m.set_state_cap(Some(5000));
    assert_eq!(m.cfg.max_state_bytes, None);
}

/// The half-of-the-cap warning is raised once, on the first row that takes
/// the buffers past half, with the bytes they then hold; a caller can also
/// set the latch. A row that adds nothing raises none.
#[test]
fn the_cap_warning_comes_on_the_first_row_past_half() {
    for scale in [crate::HuberScale::Rms, crate::HuberScale::Mad] {
        let mut m = Sgd::new(huber_span(scale)).unwrap();
        m.set_state_cap(Some(2000));
        assert!(!m.state_warned());
        let mut warned_at = None;
        for i in 0..20 {
            // A null target now and then: a run of ageing rows.
            let y = [(i % 3 != 1).then_some(1.0 + i as f64), Some(-1.0)];
            stepped(&mut m, i, y, 1.0);
            if let Some(w) = m.take_state_warning() {
                assert!(warned_at.is_none(), "twice, at {i}");
                assert_eq!(w, (held(&m), 2000), "{scale:?} row {i}");
                warned_at = Some(i);
            }
            assert_eq!(
                warned_at.is_some(),
                2 * held(&m) > 2000,
                "{scale:?} row {i}"
            );
            assert_eq!(m.state_warned(), warned_at.is_some());
        }
        assert!(warned_at.is_some());
    }
    let mut m = Sgd::new(huber_span(crate::HuberScale::Rms)).unwrap();
    m.mark_state_warned();
    assert!(m.state_warned());

    // A cap lowered to where the buffers are past half: a row that adds
    // nothing (null targets, folded into the open runs) raises no warning,
    // and the next learned row does.
    let mut m = Sgd::new(huber_span(crate::HuberScale::Rms)).unwrap();
    for i in 0..8 {
        stepped(&mut m, i, [Some(1.0), Some(-1.0)], 1.0);
    }
    stepped(&mut m, 8, [None, None], 1.0);
    let cap = held(&m) + 200;
    m.set_state_cap(Some(cap));
    stepped(&mut m, 9, [None, None], 1.0);
    assert_eq!(m.take_state_warning(), None);
    stepped(&mut m, 10, [Some(1.0), None], 1.0);
    assert_eq!(m.take_state_warning(), Some((held(&m), cap)));
}

/// Kish's count, `(Σw)² / Σw²` over each target's rows, is kept once asked
/// for and dropped when it is not.
#[test]
fn the_kish_counts_are_kept_only_when_asked_for() {
    let mut m = Sgd::new(base()).unwrap();
    let mut out = vec![7.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    let (mut w, mut q) = ([0.0; 2], [0.0; 2]);
    for (i, weight) in [1.0, 2.0, 1.0, 3.0, 2.0].into_iter().enumerate() {
        let y = [Some(1.0), (i != 2).then_some(-1.0)];
        stepped(&mut m, i, y, weight);
        for j in 0..2 {
            if y[j].is_some() {
                w[j] += weight;
                q[j] += weight * weight;
            }
        }
    }
    assert!(m.target_kish_into(&mut out));
    for j in 0..2 {
        let want = w[j] * w[j] / q[j];
        assert!((out[j] - want).abs() < 1e-12 * want, "{out:?}");
    }
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
}

/// A model saved before the step's cap, whose rate diverges, says it
/// withholds for an unstable rate; a model with no such gate says nothing.
#[test]
fn an_unstable_rate_is_the_reason_of_a_model_that_keeps_the_gate() {
    let c = SgdCfg {
        target_spread: true,
        learning_rate: 5.0,
        clip_gradient: 1e300,
        ..base()
    };
    assert_eq!(
        Sgd::new(c.clone()).unwrap().own_reason(),
        crate::Reason::None
    );
    let mut m = Sgd::new(c).unwrap();
    m.legacy = true;
    m.gain = vec![StepGain::default(); 2];
    assert_eq!(m.own_reason(), crate::Reason::None);
    let mut s = 3u64;
    for i in 0..400 {
        let x = [3.0 * lcg(&mut s), 3.0 * lcg(&mut s)];
        m.step(&x, &[Some(x[0]), Some(x[1])], 1.0, 1.0);
        if m.unstable() {
            assert_eq!(m.own_reason(), crate::Reason::UnstableRate, "row {i}");
            return;
        }
    }
    panic!("the rate never went past the bound");
}

/// A state saved before the step's cap keeps its level's rule: the running
/// mean's step over 22 rows of Kish's count and while the rate's gain `lr` is
/// below the mean's `1 / W`, and the rate's step after. Features of 0 leave the
/// intercept alone to move.
#[test]
fn a_legacy_level_takes_the_means_step_and_then_the_rates() {
    let y: Vec<f64> = (0..150).map(|i| 5.0 + ((i * 37) % 11) as f64).collect();
    // At weight 2 and `lr = 1/64`, row 64 meets `w / W = lr` exactly, past 22
    // rows: the rate's step there is `lr w`, twice the mean's `w / W`.
    for (lr, w) in [(0.2, 1.0), (0.01, 1.0), (1.0 / 64.0, 2.0)] {
        let mut m = Sgd::new(SgdCfg {
            n_targets: 1,
            target_spread: true,
            learning_rate: lr,
            ..base()
        })
        .unwrap();
        m.legacy = true;
        m.warmup.keep_rules_before_584();
        let mut b = 0.0;
        for (i, &y) in y.iter().enumerate() {
            m.step(&[0.0, 0.0], &[Some(y)], 1.0, w);
            // Equal weights: Kish's count is the rows, and `w / W` is `1 / t`.
            let t = (i + 1) as f64;
            if i == 0 || t <= 22.0 || 1.0 / t > lr {
                b += (y - b) / t;
            } else {
                b += lr * w * (y - b);
            }
            assert!(
                (m.beta[0][0] - b).abs() < 1e-9,
                "lr {lr} row {i}: {} against {b}",
                m.beta[0][0]
            );
        }
    }
}

/// A row of weight 0 moves nothing, under a constraint whose metric follows
/// the scaler: the coefficients are the same bits after it.
#[test]
fn a_zero_weight_row_leaves_a_constrained_standardized_fit_to_the_bit() {
    let mut m = Sgd::new(SgdCfg {
        standardize: true,
        average: true,
        constraint: Some(Constraint {
            lo: vec![0.0; 2],
            hi: vec![1.0; 2],
            sum: Some(1.0),
        }),
        ..base()
    })
    .unwrap();
    let mut s = 9u64;
    let bits = |m: &Sgd| {
        let e = m.extras.as_ref().and_then(|e| e.avg.as_ref()).unwrap();
        m.beta
            .iter()
            .chain(&e.beta)
            .flatten()
            .map(|b| b.to_bits())
            .collect::<Vec<_>>()
    };
    for i in 0..300 {
        let x = [3.0 * lcg(&mut s), 10.0 * lcg(&mut s) + 4.0];
        let y = 0.3 * x[0] + 0.7 * x[1] + lcg(&mut s);
        m.step(&x, &[Some(y), Some(y)], 1.0, 1.0);
        if i % 7 == 3 {
            let before = bits(&m);
            m.step(
                &[50.0 * lcg(&mut s), -x[1]],
                &[Some(9.0), Some(1.0)],
                1.0,
                0.0,
            );
            assert_eq!(bits(&m), before, "row {i}");
        }
    }
}
