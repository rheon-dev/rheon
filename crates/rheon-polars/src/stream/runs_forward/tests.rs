//! [`Stream::clock_runs_forward`] against the two row-by-row checks it
//! stands in for: wherever it says a chunk runs forward, neither refuses it,
//! and it says so for exactly the chunks in order.

use rheon_core::{ClockCfg, ClockValue, ExactCaps, OnClockReset, SessionGap};

use super::super::Stream;
use super::FAR;
use crate::arrow::ClockCol;
use crate::spec::Spec;

fn stream() -> Stream {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge"}, "features": ["x"],
            "targets": ["y"], "clock": "t", "half_life": 10, "gap_cap": 100}"#,
    )
    .unwrap();
    Stream::new(&spec).unwrap()
}

/// A stream whose clock has stepped through `seen`.
fn after(cfg: &ClockCfg, seen: &[ClockValue]) -> Stream {
    let mut s = stream();
    for &at in seen {
        let adv =
            s.persisted
                .clock
                .advance_stamped(cfg, &ExactCaps::default(), Some(at), None, true);
        assert_eq!(adv.backwards, None, "{seen:?}");
    }
    s
}

/// The shortcut's answer for a chunk, held sound: a chunk it passes is one
/// both checks pass.
fn forward(
    s: &Stream,
    cfg: &ClockCfg,
    clock: &ClockCol,
    session: Option<&[u64]>,
    weight: Option<&[f64]>,
    n: usize,
    base: usize,
) -> bool {
    let rows: Vec<usize> = (0..n).collect();
    let fast = s.clock_runs_forward(cfg, Some(clock), n, base);
    if fast {
        let steps = s.check_steps(cfg, Some(clock), session, weight, &rows, base);
        let back = s.check_clock(cfg, Some(clock), session, weight, &rows, base);
        assert!(
            steps.is_ok() && back.is_ok(),
            "passed, and refused: {clock:?} {session:?} {weight:?} under {cfg:?}: \
             {steps:?} {back:?}"
        );
    }
    fast
}

fn policies() -> Vec<ClockCfg> {
    let mut out = Vec::new();
    for on_clock_reset in [
        OnClockReset::Error,
        OnClockReset::ResetState,
        OnClockReset::Skip,
        OnClockReset::SkipOrReset,
    ] {
        for min_backwards_jump in [0.0, 2.0] {
            for session_gap in [None, Some(SessionGap::Gap(5.0)), Some(SessionGap::Reset)] {
                out.push(ClockCfg {
                    gap_cap: 10.0,
                    session_gap,
                    on_clock_reset,
                    min_backwards_jump,
                });
            }
        }
    }
    out
}

#[test]
fn a_chunk_in_order_runs_forward_and_any_step_back_does_not() {
    let f = |v: &[f64]| ClockCol::F64(v.to_vec());
    for cfg in policies() {
        let s = after(&cfg, &[ClockValue::F64(3.0), ClockValue::F64(7.5)]);
        // In order, ties and a gap past `gap_cap` included.
        let run = f(&[7.5, 7.5, 8.0, 120.0]);
        assert!(forward(&s, &cfg, &run, None, None, 4, 0));
        // Behind the last clock at the first row, and behind a row at the
        // last: the two ends of the pass.
        for run in [f(&[7.4, 8.0, 9.0]), f(&[8.0, 9.0, 8.9])] {
            assert!(!forward(&s, &cfg, &run, None, None, 3, 0), "{cfg:?}");
        }
        // Only the stream's own rows are read: a step back before them, and
        // one after, are another stream's.
        let run = f(&[1.0, 8.0, 9.0, 2.0]);
        assert!(forward(&s, &cfg, &run, None, None, 2, 1));
        assert!(forward(&s, &cfg, &run, None, None, 0, 0));
        // A new stream starts from its first row.
        let new = stream();
        assert!(forward(&new, &cfg, &f(&[2.0, 2.0, 4.0]), None, None, 3, 0));
        assert!(!forward(&new, &cfg, &f(&[2.0, 1.0]), None, None, 2, 0));
        assert!(forward(
            &new,
            &cfg,
            &f(&[-0.0, 0.0, -0.0]),
            None,
            None,
            3,
            0
        ));
        // A clock that is no number is left to the checks.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!forward(&new, &cfg, &f(&[bad]), None, None, 1, 0));
            assert!(!forward(&s, &cfg, &f(&[8.0, bad, 9.0]), None, None, 3, 0));
        }
        // No clock column: a row count.
        assert!(s.clock_runs_forward(&cfg, None, 3, 0));
    }
}

#[test]
fn integer_and_temporal_clocks_run_forward_in_their_own_form_alone() {
    for cfg in policies() {
        type Make = (fn(i64) -> ClockValue, fn(Vec<i64>) -> ClockCol);
        let forms: [Make; 2] = [
            (ClockValue::Ns, ClockCol::Ns),
            (ClockValue::I64, ClockCol::I64),
        ];
        for (value, col) in forms {
            // Past a double's integers: one apart, and only the integers say so.
            let big = (1_i64 << 60) + 1;
            let s = after(&cfg, &[value(big)]);
            assert!(forward(
                &s,
                &cfg,
                &col(vec![big, big, big + 1]),
                None,
                None,
                3,
                0
            ));
            assert!(!forward(&s, &cfg, &col(vec![big - 1]), None, None, 1, 0));
            assert!(!forward(
                &s,
                &cfg,
                &col(vec![big + 1, big]),
                None,
                None,
                2,
                0
            ));
            let new = stream();
            assert!(forward(
                &new,
                &cfg,
                &col(vec![i64::MIN, i64::MAX]),
                None,
                None,
                2,
                0
            ));
            assert!(!forward(
                &new,
                &cfg,
                &col(vec![i64::MAX, i64::MIN]),
                None,
                None,
                2,
                0
            ));
            // Another form than the stream's: the checks' to judge.
            let float = after(&cfg, &[ClockValue::F64(0.0)]);
            assert!(!float.clock_runs_forward(&cfg, Some(&col(vec![1])), 1, 0));
            assert!(!s.clock_runs_forward(&cfg, Some(&ClockCol::F64(vec![1.0])), 1, 0));
        }
    }
}

#[test]
fn a_span_or_a_session_gap_near_the_end_of_the_doubles_is_left_to_the_checks() {
    let f = |v: &[f64]| ClockCol::F64(v.to_vec());
    let cfg = ClockCfg {
        gap_cap: 10.0,
        ..ClockCfg::default()
    };
    let s = stream();
    assert!(forward(&s, &cfg, &f(&[0.0, 0.9 * FAR]), None, None, 2, 0));
    assert!(!forward(&s, &cfg, &f(&[0.0, FAR]), None, None, 2, 0));
    // Two finite steps that leave the doubles in the removed time: in order,
    // and refused by `check_steps`.
    let run = f(&[-1e308, 0.0, 1e308]);
    assert!(!forward(&s, &cfg, &run, None, None, 3, 0));
    assert!(
        s.check_steps(&cfg, Some(&run), None, None, &[0, 1, 2], 0)
            .is_err()
    );
    // A session gap is added a row, so it alone can carry the bound there.
    for (gap, want) in [(1e298, true), (1e300, false), (f64::MAX, false)] {
        let cfg = ClockCfg {
            session_gap: Some(SessionGap::Gap(gap)),
            ..cfg
        };
        let session = [1, 2, 3];
        let run = f(&[0.0, 1.0, 2.0]);
        assert_eq!(
            forward(&s, &cfg, &run, Some(&session), None, 3, 0),
            want,
            "{gap}"
        );
    }
}

/// Random chunks of ties, gaps, step backs, sessions and rows of weight 0:
/// the shortcut passes exactly the chunks in order, and none that a check
/// refuses.
#[test]
fn random_chunks_pass_exactly_when_in_order() {
    // xorshift, so the cases are the same on every run.
    let mut x = 0x2545_F491_4F6C_DD1D_u64;
    let mut draw = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let (mut passed, mut left) = (0, 0);
    for cfg in policies() {
        for _ in 0..200 {
            let start = draw(20) as f64;
            let s = after(&cfg, &[ClockValue::F64(start)]);
            let n = 1 + draw(12) as usize;
            let mut t = start;
            let mut back = false;
            let clock: Vec<f64> = (0..n)
                .map(|_| {
                    let step = match draw(20) {
                        0 => -(1.0 + draw(5) as f64),
                        1..=4 => 0.0,
                        5 => 50.0,
                        _ => 1.0 + draw(3) as f64 * 0.25,
                    };
                    back |= step < 0.0;
                    t += step;
                    t
                })
                .collect();
            let session: Vec<u64> = (0..n).map(|i| (i / 4) as u64 + draw(8) / 7).collect();
            let weight: Vec<f64> = (0..n).map(|_| f64::from(u8::from(draw(6) > 0))).collect();
            let got = forward(
                &s,
                &cfg,
                &ClockCol::F64(clock.clone()),
                Some(&session),
                Some(&weight),
                n,
                0,
            );
            assert_eq!(got, !back, "{clock:?} from {start}");
            passed += usize::from(got);
            left += usize::from(!got);
        }
    }
    assert!(passed > 1000 && left > 500, "{passed} {left}");
}
