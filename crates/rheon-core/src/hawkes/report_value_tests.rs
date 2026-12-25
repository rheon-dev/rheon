//! The byte counts, the effective event counts, what a read strikes out and
//! when it reports, against the definitions.

use super::*;
use crate::{Decay, ModelState, OnlineModel, State, Step};

fn cfg(n: usize, betas: &[f64]) -> HawkesCfg {
    HawkesCfg {
        n_targets: n,
        kernel_decays: betas.to_vec(),
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        window_events: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    }
}

/// `8 (k + D (1 + k) + D (D + 1) / 2 + 2)` for the sums, `8 D` beside them
/// without a window; `8 W (2 + D + k) + 8 (k + 3)` for a window of `W` rows;
/// a stamp a row, one more, and the summed clock for a window of clock units.
#[test]
fn the_state_bytes_are_their_formulae() {
    for (d, u, w) in [(1usize, 1usize, 5usize), (3, 2, 10), (4, 3, 0)] {
        let (n, k) = (d as u64, (d * u) as u64);
        let sums = 8 * (k + n * (1 + k) + n * (n + 1) / 2 + 2);
        let window = |w: u64| 8 * (w * (2 + n + k)) + 8 * (k + 3);
        assert_eq!(Hawkes::state_bytes(d, u, None), sums + 8 * n, "{d} {u}");
        assert_eq!(
            Hawkes::state_bytes(d, u, Some(w)),
            sums + window(w as u64),
            "{d} {u} {w}"
        );
        let stamp = std::mem::size_of::<Stamp>() as u64;
        assert_eq!(
            Hawkes::clock_state_bytes(d, u, w),
            sums + window(w as u64) + (w as u64 + 1) * stamp + 8
        );
    }
    assert_eq!(Hawkes::state_bytes(usize::MAX, 1, None), u64::MAX);
}

/// A state past the cap is refused when built, and one at the cap taken.
#[test]
fn a_state_at_the_cap_is_taken_and_one_past_it_refused() {
    let at = |cap: u64| HawkesCfg {
        max_state_bytes: Some(cap),
        ..cfg(3, &[1.0, 2.0])
    };
    let bytes = Hawkes::state_bytes(3, 2, None);
    assert!(at(bytes).validate().is_ok());
    let e = at(bytes - 1).validate().unwrap_err();
    assert!(e.contains("would hold") && e.contains("bytes"), "{e}");
    let windowed = |cap: u64| HawkesCfg {
        window_events: Some(1000),
        max_state_bytes: Some(cap),
        ..cfg(3, &[1.0, 2.0])
    };
    let bytes = Hawkes::state_bytes(3, 2, Some(1000));
    assert!(windowed(bytes).validate().is_ok());
    assert!(windowed(bytes - 1).validate().is_err());
    // A window of clock units is checked with no rows in it.
    let clocked = |cap: u64| HawkesCfg {
        window_clock: Some(5.0),
        max_state_bytes: Some(cap),
        ..cfg(3, &[1.0, 2.0])
    };
    let bytes = Hawkes::clock_state_bytes(3, 2, 0);
    assert!(clocked(bytes).validate().is_ok());
    assert!(clocked(bytes - 1).validate().is_err());
}

#[test]
fn an_effective_count_is_the_squared_sum_over_the_sum_of_squares() {
    assert_eq!(Hawkes::kish_of(3.0, 4.5), 2.0);
    for (s, q) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (f64::NAN, 1.0),
    ] {
        assert_eq!(Hawkes::kish_of(s, q), 0.0, "{s} {q}");
    }
}

/// In sample `b₀²/Q_ii`; under the bound and a decay, the lesser of
/// `b₀²/Q₂` and `2/(2 − γ G₀₀)` (at least 2) of the in-sample count.
#[test]
fn a_nodes_effective_events_follow_the_gates_form() {
    let mut m = Hawkes::new(HawkesCfg {
        decay: Decay::Halflife(10.0),
        ..cfg(2, &[1.0])
    })
    .unwrap();
    let gamma = std::f64::consts::LN_2 / 10.0;
    let stride = 3;
    // Node 0 and node 1, their `b₀` and `Q_ii`.
    m.b[0] = 6.0;
    m.b[stride] = 4.0;
    m.q[tri(0, 0)] = 9.0;
    m.q[tri(1, 1)] = 4.0;
    assert_eq!(m.events_kish(), [4.0, 4.0]);
    m.set_inflation_form(crate::InflationForm::Bound);
    assert_eq!(m.q2.len(), 2);
    // Few events weighted by their squares, the second node's.
    m.q2[0] = 2.0;
    m.q2[1] = 16.0;
    m.g0 = 0.5 / gamma;
    let want0 = (36.0 / 2.0_f64).min(2.0 / (2.0 - 0.5) * 4.0);
    let want1 = (16.0 / 16.0_f64).min(2.0 / 1.5 * 4.0);
    assert_eq!(m.events_kish(), [want0, want1]);
    // `γ G₀₀` near 2 leaves a factor of at most 2.
    m.g0 = 1.9 / gamma;
    m.q2[0] = 0.001;
    assert_eq!(m.node_events_kish(0), 2.0 * 4.0);
    // Without decay, or in sample, the in-sample count, and no `Q₂` kept.
    m.set_inflation_form(crate::InflationForm::InSample);
    assert!(m.q2.is_empty());
    assert_eq!(m.node_events_kish(0), 4.0);
    let mut flat = Hawkes::new(cfg(2, &[1.0])).unwrap();
    flat.set_inflation_form(crate::InflationForm::Bound);
    assert!(flat.q2.is_empty());
    flat.b[0] = 6.0;
    flat.q[tri(0, 0)] = 9.0;
    assert_eq!(flat.node_events_kish(0), 4.0);
}

#[test]
fn a_report_of_no_numbers_past_min_weight_is_unidentified() {
    let m = Hawkes::new(HawkesCfg {
        min_weight: 2.0,
        ..cfg(2, &[1.0])
    })
    .unwrap();
    let step = |n_eff: f64, pred: &[f64]| Step {
        withheld: crate::Reason::None,
        target_n_eff: Vec::new(),
        target_kish: Vec::new(),
        pred: pred.to_vec(),
        n_eff,
        extra: None,
    };
    let n = f64::NAN;
    assert!(m.not_identified(&step(2.0, &[n, n])));
    assert!(m.not_identified(&step(3.0, &[n])));
    assert!(!m.not_identified(&step(1.9, &[n, n])));
    assert!(!m.not_identified(&step(3.0, &[])));
    assert!(!m.not_identified(&step(3.0, &[n, 1.0])));
}

/// Without a window a node with no event is struck, and one whose first event
/// has had no clock since withholds a read at the state's own clock.
#[test]
fn a_read_strikes_nodes_without_events_and_withholds_on_pending_ones() {
    let mut m = Hawkes::new(cfg(3, &[1.0])).unwrap();
    m.fired = vec![FIRED_AGED; 3];
    assert_eq!(m.excitation(0.0), Some(Vec::new()));
    m.fired = vec![FIRED_AGED, FIRED_NEVER, FIRED_AGED];
    assert_eq!(m.excitation(0.0), Some(vec![false, true, false]));
    m.fired = vec![FIRED_AGED, FIRED_NOW, FIRED_NEVER];
    assert_eq!(m.excitation(0.0), None);
    assert_eq!(m.excitation(1.0), Some(vec![false, false, true]));
}

/// With nodes struck out, the fit is the solve of the kept rows and columns,
/// and a struck node's coefficients are NaN.
#[test]
fn struck_nodes_leave_the_system_of_the_rest() {
    let betas = [1.0, 3.0];
    let (n, u) = (3usize, 2usize);
    let mut m = Hawkes::new(cfg(n, &betas)).unwrap();
    let rows = [
        (0.0, [1.0, 0.0, 0.0]),
        (0.3, [0.0, 0.0, 1.0]),
        (0.4, [1.0, 0.0, 0.0]),
        (1.1, [0.0, 0.0, 1.0]),
        (0.2, [1.0, 0.0, 1.0]),
        (0.9, [1.0, 0.0, 0.0]),
        (0.5, [0.0, 0.0, 1.0]),
        (0.7, [1.0, 0.0, 0.0]),
    ];
    for (dt, x) in rows {
        m.step(&[], &x.map(Some), dt, 1.0);
    }
    let absent = [false, true, false];
    let mut sc = ReadScratch::default();
    assert!(solve_into(
        &betas,
        n,
        m.gamma(),
        &m.r,
        &m.b,
        &m.q,
        m.g0,
        &absent,
        &mut sc
    ));
    let p = 1 + n * u;
    let mut g = Vec::new();
    gram_into(&betas, n, m.gamma(), &m.r, &m.b, &m.q, m.g0, &mut g);
    let kept: Vec<usize> = (0..p).filter(|&a| a == 0 || !absent[(a - 1) / u]).collect();
    let gk: Vec<f64> = kept
        .iter()
        .flat_map(|&i| kept.iter().map(move |&j| (i, j)))
        .map(|(i, j)| g[i * p + j])
        .collect();
    for i in 0..n {
        let rhs: Vec<f64> = kept.iter().map(|&c| m.b[i * p + c]).collect();
        let want = crate::oracle::solve(&gk, &rhs);
        for (a, &w) in kept.iter().zip(&want) {
            let got = sc.x[i * p + a];
            assert!(
                (got - w).abs() <= 1e-9 * w.abs().max(1.0),
                "{i} {a}: {got} vs {w}"
            );
        }
        for a in (0..p).filter(|a| !kept.contains(a)) {
            assert!(sc.x[i * p + a].is_nan(), "{i} {a}");
        }
    }
}

/// The trait's reports: a null with no floor to name it is unidentified, the
/// noise gate's form is kept, and the state-cap warning and cap are held.
#[test]
fn the_trait_names_unidentified_nulls_and_keeps_the_form_warning_and_cap() {
    let mut m = Hawkes::new(HawkesCfg {
        min_weight: 2.0,
        ..cfg(2, &[1.0])
    })
    .unwrap();
    for (n_eff, want) in [
        (3.0, crate::Reason::NotIdentified),
        (1.0, crate::Reason::None),
    ] {
        let mut step = Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: vec![f64::NAN; 2],
            n_eff,
            extra: None,
        };
        OnlineModel::name_nulls(&m, &mut step);
        assert_eq!(step.withheld, want, "{n_eff}");
    }
    OnlineModel::set_inflation_form(&mut m, crate::InflationForm::Bound);
    assert_eq!(m.inflation_form, crate::InflationForm::Bound);
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    for cap in [Some(1234), None] {
        m.set_state_cap(cap);
        assert_eq!(m.cfg.max_state_bytes, cap);
    }
}

/// A clock window's state is counted at the rows it holds and grows by one
/// row's bytes, and its span is inclusive only under `closed="both"`; no other
/// model has either.
#[test]
fn a_clock_window_reports_its_bytes_and_span() {
    for (closed, inclusive) in [(WindowClosed::Right, false), (WindowClosed::Both, true)] {
        let mut m = Hawkes::new(HawkesCfg {
            window_clock: Some(100.0),
            closed,
            ..cfg(2, &[1.0])
        })
        .unwrap();
        for mark in [1.0, 0.0, 1.0] {
            m.step(&[], &[Some(mark), Some(1.0)], 1.0, 1.0);
        }
        let rows = m.window_rows();
        assert_eq!(rows, 3);
        let at = Hawkes::clock_state_bytes(2, 1, rows);
        let held = m.held_state().unwrap();
        assert_eq!(held, (at, m.cfg.cap()));
        assert_eq!(
            m.state_row_bytes(),
            Some(Hawkes::clock_state_bytes(2, 1, rows + 1) - at)
        );
        let span = m.state_clock_span().unwrap();
        assert_eq!((span.span, span.inclusive), (100.0, inclusive));
        assert!(span.span_ns.is_none() && !span.clears_on_gap);
    }
    let flat = Hawkes::new(cfg(2, &[1.0])).unwrap();
    assert_eq!(flat.held_state(), None);
    assert_eq!(flat.state_row_bytes(), None);
    assert!(flat.state_clock_span().is_none());
}

/// The inflation counts the coefficients of the nodes with an event in the
/// window, not of those without one.
#[test]
fn the_inflation_counts_only_nodes_with_events_in_the_window() {
    let mut m = Hawkes::new(HawkesCfg {
        window_events: Some(10),
        ..cfg(2, &[1.0])
    })
    .unwrap();
    for _ in 0..4 {
        m.step(&[], &[Some(1.0), Some(0.0)], 1.0, 1.0);
    }
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    let want = m.inflation_form.ratio(2.0, m.node_events_kish(0));
    assert_eq!(out[0], want.unwrap());
    assert_eq!(out[1], f64::INFINITY);
}

/// Under decay, a read some clock ahead is the step that reaches it: the sums
/// decayed together, then the same solve.
#[test]
fn a_decayed_read_ahead_is_the_step_to_that_clock() {
    let mut g = crate::SplitMix64::new(52);
    let mut m = Hawkes::new(HawkesCfg {
        decay: Decay::Halflife(4.0),
        ..cfg(2, &[1.0, 3.0])
    })
    .unwrap();
    for _ in 0..60 {
        let y = [0.4, 0.3].map(|p| Some(f64::from(u8::from(g.uniform() < p))));
        m.step(&[], &y, 2.0 * g.uniform(), 1.0);
    }
    for d in [0.3, 2.0, 9.0] {
        let ahead = m.predict(&[], d).pred;
        let step = m.clone().step(&[], &[Some(0.0), Some(0.0)], d, 1.0).pred;
        assert!(ahead.iter().all(|p| p.is_finite()), "{d}: {ahead:?}");
        for (a, b) in ahead.iter().zip(&step) {
            assert!((a - b).abs() <= 1e-9 * b.abs(), "{d}: {a} {b}");
        }
    }
}

/// Three nodes of two decays each, with events on the first and last alone.
fn two_of_three_fired() -> Hawkes {
    let mut m = Hawkes::new(cfg(3, &[1.0, 2.0])).unwrap();
    for i in 0..6 {
        let y = [
            Some(1.0),
            Some(0.0),
            Some(if i % 2 == 0 { 1.0 } else { 0.0 }),
        ];
        m.step(&[], &y, 1.0, 1.0);
    }
    m
}

fn state_of(m: &Hawkes) -> State {
    State::new(ModelState::Hawkes(Box::new(m.clone())))
}

/// A state saved before `fired` was kept takes each node with an event in its
/// sums as past, and the others as never fired.
#[test]
fn a_state_without_the_fired_marks_reads_them_from_the_sums() {
    let mut m = two_of_three_fired();
    m.fired.clear();
    let back = <Hawkes as OnlineModel>::restore(&state_of(&m)).unwrap();
    assert_eq!(back.fired, vec![FIRED_AGED, FIRED_NEVER, FIRED_AGED]);
}

/// Marks of the wrong length, or past any a node can hold, are refused.
#[test]
fn damaged_fired_marks_are_refused() {
    let refused = |fired: Vec<u8>| {
        let mut m = two_of_three_fired();
        m.fired = fired;
        <Hawkes as OnlineModel>::restore(&state_of(&m)).is_err()
    };
    assert!(!refused(vec![FIRED_AGED, FIRED_NEVER, FIRED_AGED]));
    assert!(refused(vec![FIRED_AGED, FIRED_NEVER]));
    assert!(refused(vec![FIRED_AGED, FIRED_NEVER, FIRED_AGED + 1]));
}

/// The gate's form is saved only when it is not the in-sample one.
#[test]
fn the_form_is_written_only_when_it_is_not_in_sample() {
    let mut m = two_of_three_fired();
    let written = |m: &Hawkes| {
        rmp_serde::to_vec_named(m)
            .unwrap()
            .windows(b"inflation_form".len())
            .any(|w| w == b"inflation_form")
    };
    m.set_inflation_form(crate::InflationForm::InSample);
    assert!(!written(&m));
    m.set_inflation_form(crate::InflationForm::Bound);
    assert!(written(&m));
}
