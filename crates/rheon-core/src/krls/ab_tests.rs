//! The settings' own reads: when a fit decays, the default kernel scale, the
//! bytes a configuration reserves and the largest dictionary or window a cap
//! holds.

use super::*;

fn cfg() -> KrlsCfg {
    KrlsCfg {
        n_features: 4,
        n_targets: 3,
        fit_intercept: true,
        kernel: KernelKind::Rbf,
        gamma: None,
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 0.5,
        max_atoms: None,
        ald_threshold: None,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    }
}

#[test]
fn a_fit_decays_at_a_finite_half_life_or_a_factor_below_one() {
    for (decay, decays) in [
        (Decay::Halflife(f64::INFINITY), false),
        (Decay::Halflife(5.0), true),
        (Decay::Lam(1.0), false),
        (Decay::Lam(0.999), true),
    ] {
        let c = KrlsCfg { decay, ..cfg() };
        assert_eq!(c.decays(), decays, "{decay:?}");
    }
}

#[test]
fn an_unset_gamma_is_one_over_the_features() {
    assert_eq!(cfg().kernel_eval().gamma, 0.25);
    let c = KrlsCfg {
        n_features: 3,
        ..cfg()
    };
    assert_eq!(c.kernel_eval().gamma, 1.0 / 3.0);
}

/// Every number a dictionary of `m` atoms holds, 8 bytes each: the atoms, two
/// triangles, two `m` by `t` sides, the two compensated feature means of an
/// intercept, a weight a target and, with an intercept, three more a target.
fn ald_numbers(m: u64, k: u64, t: u64, intercept: bool) -> u64 {
    let i = u64::from(intercept);
    m * (m + 1) + m * k + 2 * m * t + 2 * m * i + t * (1 + 3 * i)
}

/// A window of `w` rows: a packed triangle of 8 bytes an entry, and a row's
/// features, targets, dual weights, weight and, on a clock, stamp.
fn window_total(w: u64, k: u64, t: u64, stamp: u64) -> u64 {
    4 * w * (w + 1) + w * (8 * k + 16 * t + 8 + stamp) + 16 * t
}

#[test]
fn the_bytes_are_the_numbers_held_and_the_header() {
    let c = cfg();
    let scaled = KrlsCfg {
        scale_precision: Some(0.25),
        ..cfg()
    };
    assert_eq!(c.header_bytes(), KRLS_HEADER_BYTES);
    assert_eq!((c.scale_warming_bytes(), c.scale_bytes()), (0, 0));
    // A frozen scale holds 4 numbers a feature and 128 bytes of header.
    assert_eq!(scaled.scale_bytes(), 128 + 32 * 4);
    assert_eq!(
        scaled.scale_warming_bytes(),
        ScaleState::warming_max_bytes(4)
    );
    assert!(scaled.scale_warming_bytes() > 0);
    for fit_intercept in [true, false] {
        let c = KrlsCfg {
            fit_intercept,
            ..cfg()
        };
        for m in [1, 7, 40] {
            let want = c.header_bytes() + 8 * ald_numbers(m, 4, 3, fit_intercept);
            assert_eq!(c.ald_bytes(m as usize), want, "m {m}");
        }
    }
    let w = KrlsCfg {
        window_rows: Some(9),
        ..cfg()
    };
    let clock = KrlsCfg {
        window_clock: Some(9.0),
        ..cfg()
    };
    let stamp = std::mem::size_of::<Stamp>() as u64;
    for n in [1, 7, 40] {
        assert_eq!(
            w.window_bytes(n),
            w.header_bytes() + window_total(n as u64, 4, 3, 0)
        );
        assert_eq!(
            clock.window_bytes(n),
            clock.header_bytes() + window_total(n as u64, 4, 3, stamp)
        );
    }
}

/// The largest count whose bytes are within the cap: 0 where one does not
/// fit, or where the warming scale sketches do not.
#[test]
fn the_largest_fitting_count_is_the_last_within_the_cap() {
    let ald = cfg();
    let window = KrlsCfg {
        window_rows: Some(9),
        ..cfg()
    };
    let scaled = KrlsCfg {
        scale_precision: Some(0.25),
        ..cfg()
    };
    for c in [ald, window, scaled] {
        let bytes = |n: usize| {
            if c.window_rows.is_some() {
                c.window_bytes(n)
            } else {
                c.ald_bytes(n)
            }
        };
        let warm = c.header_bytes() + c.scale_warming_bytes();
        let fits = |cap: u64| {
            if warm > cap {
                return 0;
            }
            (1..2000)
                .take_while(|&n| bytes(n) <= cap)
                .last()
                .unwrap_or(0)
        };
        // Caps that fit several counts come first: a search that stops early
        // fails there, before a cap that fits one alone, where a search that
        // never narrows would not return.
        let mut caps = Vec::new();
        for n in [3, 4, 7, 8, 9, 30, 64, 100, 500, 1, 2] {
            caps.extend([bytes(n), bytes(n) + 1, bytes(n) - 1]);
        }
        caps.extend([0, c.header_bytes(), warm, warm.saturating_sub(1)]);
        for cap in caps {
            assert_eq!(c.largest_fitting(cap), fits(cap), "cap {cap}");
        }
        // The search stops below 65,536.
        assert_eq!(c.largest_fitting(u64::MAX), 65_535);
    }
}

/// The message a configuration's refusal carries, or none where it is taken.
fn refused(c: &KrlsCfg) -> String {
    c.validate().err().unwrap_or_default()
}

fn kernel(kind: KernelKind) -> KrlsCfg {
    KrlsCfg {
        kernel: kind,
        ..cfg()
    }
}

/// `set(v)` is taken at each of `good` and refused, naming itself, at each of
/// `bad`, on a configuration of each of `kinds`.
fn held(
    kinds: &[KernelKind],
    name: &str,
    set: &dyn Fn(&mut KrlsCfg, f64),
    good: &[f64],
    bad: &[f64],
) {
    for &kind in kinds {
        for (values, taken) in [(good, true), (bad, false)] {
            for &v in values {
                let mut c = kernel(kind);
                set(&mut c, v);
                let e = refused(&c);
                assert_eq!(e.is_empty(), taken, "{kind:?} {name} = {v}: {e}");
                assert!(
                    taken || e.contains(&format!("{name} must be")),
                    "{kind:?} {name} = {v}: {e}"
                );
            }
        }
    }
}

use KernelKind::{Laplacian, Linear, Poly, Rbf};

const INF: f64 = f64::INFINITY;

#[test]
fn a_setting_is_held_to_its_range() {
    held(
        &[Rbf, Laplacian, Poly, Linear],
        "ridge",
        &|c, v| c.ridge = v,
        &[1e-9, 2.0],
        &[0.0, -1.0, INF, f64::NAN],
    );
    held(
        &[Rbf, Laplacian, Poly],
        "gamma",
        &|c, v| c.gamma = Some(v),
        &[1e-9, 3.0],
        &[0.0, -1.0, INF, f64::NAN],
    );
    held(
        &[Rbf, Laplacian, Poly],
        "scale_precision",
        &|c, v| c.scale_precision = Some(v),
        &[1e-9, 0.25],
        &[0.0, -1.0, INF, f64::NAN],
    );
    held(
        &[Rbf, Laplacian, Poly],
        "scale_drift_factor",
        &|c, v| {
            c.scale_precision = Some(0.25);
            c.scale_drift_factor = Some(v);
        },
        &[1.0000001, 4.0, INF],
        &[1.0, 0.0, -1.0, f64::NAN],
    );
    held(
        &[Poly],
        "coef0",
        &|c, v| c.coef0 = Some(v),
        &[0.0, 1.0],
        &[-1.0, INF, f64::NAN],
    );
    held(
        &[Rbf],
        "ald_threshold",
        &|c, v| c.ald_threshold = Some(v),
        &[0.0, 0.999],
        &[-0.001, 1.0, INF, f64::NAN],
    );
    held(
        &[Rbf],
        "window_size",
        &|c, v| c.window_clock = Some(v),
        &[1e-9, 5.0],
        &[0.0, -1.0, INF, f64::NAN],
    );
}

/// What a refused configuration says it names: each of `words`, and none of
/// `not`.
fn says(c: &KrlsCfg, words: &[&str], not: &[&str]) {
    let e = refused(c);
    for w in words {
        assert!(e.contains(w), "{w}: {e}");
    }
    for w in not {
        assert!(!e.contains(w), "not {w}: {e}");
    }
}

#[test]
fn a_setting_that_does_not_apply_is_refused_by_name() {
    let linear = |set: &dyn Fn(&mut KrlsCfg), word: &str| {
        let mut c = kernel(Linear);
        set(&mut c);
        says(&c, &[word], &[]);
    };
    linear(&|c| c.gamma = Some(1.0), "gamma does not apply");
    linear(
        &|c| c.scale_precision = Some(1.0),
        "scale_precision does not apply",
    );
    linear(
        &|c| c.scale_drift_factor = Some(2.0),
        "scale_drift_factor does not apply",
    );
    linear(&|c| c.degree = Some(2), "degree only applies");
    linear(&|c| c.coef0 = Some(2.0), "coef0 only applies");
    for kind in [Rbf, Laplacian] {
        let mut c = kernel(kind);
        c.degree = Some(2);
        says(&c, &["degree only applies"], &["coef0"]);
        let mut c = kernel(kind);
        c.coef0 = Some(2.0);
        says(&c, &["coef0 only applies"], &["degree"]);
    }
    let mut c = kernel(Poly);
    c.degree = Some(0);
    says(&c, &["degree must be at least 1"], &[]);
    c.degree = Some(1);
    assert_eq!(refused(&c), "");
    for kind in [Rbf, Laplacian, Poly] {
        // An explicit gamma takes no automatic scaling.
        let mut c = kernel(kind);
        (c.gamma, c.scale_precision) = (Some(1.0), Some(0.25));
        says(&c, &["scale_precision cannot be combined with gamma"], &[]);
        let mut c = kernel(kind);
        (c.gamma, c.scale_drift_factor) = (Some(1.0), Some(2.0));
        says(
            &c,
            &["scale_drift_factor cannot be combined with gamma"],
            &["applies only when"],
        );
        let mut c = kernel(kind);
        c.scale_drift_factor = Some(2.0);
        says(
            &c,
            &["scale_drift_factor applies only when"],
            &["cannot be combined"],
        );
    }
}

#[test]
fn a_window_takes_no_setting_of_the_dictionary_and_no_decay() {
    let rows = KrlsCfg {
        window_rows: Some(3),
        ..cfg()
    };
    let clock = KrlsCfg {
        window_clock: Some(3.0),
        ..cfg()
    };
    for c in [rows.clone(), clock.clone()] {
        assert_eq!(refused(&c), "");
        let mut d = c.clone();
        d.max_atoms = Some(3);
        says(&d, &["max_atoms does not apply"], &[]);
        let mut d = c.clone();
        d.ald_threshold = Some(0.1);
        says(&d, &["ald_threshold does not apply"], &[]);
        let mut d = c.clone();
        d.decay = Decay::Halflife(5.0);
        says(&d, &["takes no decay"], &[]);
        // A decay that is refused itself is not refused twice.
        d.decay = Decay::Halflife(-5.0);
        says(&d, &[], &["takes no decay"]);
    }
    let both = KrlsCfg {
        window_clock: Some(3.0),
        ..rows.clone()
    };
    says(&both, &["Give window_rows or window_size, not both"], &[]);
    let mut c = clock.clone();
    c.closed = WindowClosed::Both;
    assert_eq!(refused(&c), "");
    let mut c = rows.clone();
    c.closed = WindowClosed::Both;
    says(&c, &["names the edge of window_size"], &[]);
    let zero = KrlsCfg {
        window_rows: Some(0),
        ..cfg()
    };
    says(&zero, &["window_rows must be at least 1"], &[]);
    let zero = KrlsCfg {
        max_atoms: Some(0),
        ..cfg()
    };
    says(&zero, &["max_atoms must be at least 1"], &[]);
    let one = KrlsCfg {
        max_atoms: Some(1),
        ..cfg()
    };
    assert_eq!(refused(&one), "");
    let none = KrlsCfg {
        window_rows: Some(1),
        ..cfg()
    };
    assert_eq!(refused(&none), "");
}

/// A state past the cap is refused, naming the setting to lower and the most
/// that fits.
#[test]
fn a_state_past_its_cap_is_refused_with_what_fits() {
    let capped = |c: &KrlsCfg, cap: u64| {
        let mut c = c.clone();
        c.max_state_bytes = Some(cap);
        refused(&c)
    };
    let ald = KrlsCfg {
        max_atoms: Some(40),
        ..cfg()
    };
    let need = ald.fixed_bytes();
    assert_eq!(need, ald.ald_bytes(40));
    assert_eq!(capped(&ald, need), "");
    let e = capped(&ald, need - 1);
    assert!(e.contains("Lower max_atoms to at most 39"), "{e}");
    let window = KrlsCfg {
        window_rows: Some(40),
        ..cfg()
    };
    let need = window.fixed_bytes();
    assert_eq!(need, window.window_bytes(40));
    assert_eq!(capped(&window, need), "");
    let e = capped(&window, need - 1);
    assert!(e.contains("Lower window_rows to at most 39"), "{e}");
    // Where nothing fits, only the cap or the model can change.
    let e = capped(&window, window.header_bytes() + 1);
    assert!(e.contains("fit fewer features or targets"), "{e}");
    // A clock window fixes no count: only the cap.
    let clock = KrlsCfg {
        window_clock: Some(3.0),
        ..cfg()
    };
    let e = capped(&clock, clock.header_bytes() - 1);
    assert!(e.contains("Raise max_state_bytes"), "{e}");
    assert!(!e.contains("Lower"), "{e}");
    // A cap of 0 is refused for itself and not weighed against the state.
    let e = capped(&ald, 0);
    assert!(!e.contains("bytes, past"), "{e}");
    for (features, targets) in [(0, 3), (4, 0)] {
        let c = KrlsCfg {
            n_features: features,
            n_targets: targets,
            ..ald.clone()
        };
        let e = capped(&c, 1);
        assert!(
            !e.is_empty() && !e.contains("bytes, past"),
            "{features} {targets}: {e}"
        );
    }
}

/// The reserve is the larger of the warming sketches' and the fitted state's.
#[test]
fn the_reserve_is_the_larger_of_warming_and_fitting() {
    let mut c = KrlsCfg {
        scale_precision: Some(0.25),
        max_atoms: Some(1),
        ..cfg()
    };
    let warming = c.header_bytes() + c.scale_warming_bytes();
    assert!(warming > c.ald_bytes(1));
    assert_eq!(c.fixed_bytes(), warming);
    c.max_atoms = Some(200);
    assert_eq!(c.fixed_bytes(), c.ald_bytes(200));
    c.max_atoms = None;
    c.window_clock = Some(3.0);
    assert_eq!(c.fixed_bytes(), warming);
    c.scale_precision = None;
    assert_eq!(c.fixed_bytes(), c.header_bytes());
}

/// A row of `cfg()`'s shape, `i` telling rows apart.
fn row(i: usize) -> [f64; 4] {
    let t = i as f64;
    [(t * 0.7).sin(), (t * 1.3).cos(), 0.1 * t, -0.05 * t]
}

#[test]
fn a_model_reads_its_weight_and_bytes_from_its_rows() {
    let mut m = Krls::new(cfg()).unwrap();
    assert_eq!(
        (OnlineModel::n_features(&m), OnlineModel::n_targets(&m)),
        (4, 3)
    );
    assert_eq!((m.n_eff(), m.n_atoms(), m.not_identified()), (0.0, 0, true));
    assert_eq!(m.target_weights(), [0.0; 3]);
    assert_eq!(m.bytes(), m.cfg().ald_bytes(0));
    for i in 0..3 {
        m.step(&row(i), &[Some(1.0); 3], 1.0, 2.0);
    }
    assert_eq!((m.n_eff(), m.not_identified()), (6.0, false));
    assert!(m.n_atoms() > 0);
    assert_eq!(m.target_weights(), [6.0; 3]);
    assert_eq!(m.bytes(), m.cfg().ald_bytes(m.n_atoms()));
    // A row with a missing target is predicted and teaches no target.
    m.step(&row(3), &[Some(1.0), None, Some(1.0)], 1.0, 2.0);
    assert_eq!(m.n_eff(), 8.0);
    assert_eq!(m.target_weights(), [6.0; 3]);
}

/// While the scales warm up, the state is the header and the sketches; once
/// frozen it is the header, the frozen scales and the dictionary.
#[test]
fn a_warming_state_is_the_sketches_and_the_header() {
    let c = KrlsCfg {
        scale_precision: Some(5.0),
        ..cfg()
    };
    let mut m = Krls::new(c).unwrap();
    m.step(&row(0), &[Some(1.0); 3], 1.0, 1.0);
    assert!(!m.scale_frozen());
    let sketches = m.scale.as_deref().unwrap().current_bytes();
    assert_eq!(m.bytes(), m.cfg().header_bytes() + sketches);
    assert!(sketches > 0);
    // Bounded features, so that the scales settle.
    for i in 1..5000 {
        let t = i as f64;
        let x = [
            (t * 0.7).sin(),
            (t * 1.3).cos(),
            (t * 2.1).sin(),
            (t * 0.4).cos(),
        ];
        m.step(&x, &[Some(1.0); 3], 1.0, 1.0);
        if m.scale_frozen() {
            break;
        }
    }
    assert!(m.scale_frozen());
    assert_eq!(m.bytes(), m.cfg().ald_bytes(m.n_atoms()));
}

fn clock_window() -> KrlsCfg {
    KrlsCfg {
        window_clock: Some(5.0),
        emit_n_atoms: true,
        ..cfg()
    }
}

/// A clock window read between the stamp being handed and the row's step
/// holds the rows that are within the window at that stamp.
#[test]
fn an_accessor_reads_the_window_at_the_stamp_handed() {
    let mut m = Krls::new(clock_window()).unwrap();
    for (i, w) in [(0, 1.0), (1, 2.0), (2, 4.0)] {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&row(i), &[Some(1.0); 3], 1.0, w);
    }
    let read = |m: &Krls| {
        let mut per_target = Vec::new();
        assert!(m.target_n_eff_into(&mut per_target));
        (m.n_eff(), per_target)
    };
    assert_eq!(read(&m), (7.0, vec![7.0; 3]));
    m.stamp_next(Stamp::from(4.0));
    assert_eq!(read(&m), (7.0, vec![7.0; 3]));
    // Past 5 units from the first row, then from the second.
    m.stamp_next(Stamp::from(5.5));
    assert_eq!(read(&m), (6.0, vec![6.0; 3]));
    m.stamp_next(Stamp::from(6.5));
    assert_eq!(read(&m), (4.0, vec![4.0; 3]));
}

/// A read at a later stamp trims a copy of the window only where a row has
/// left by then.
#[test]
fn a_read_copies_the_window_only_where_a_row_has_left() {
    let mut m = Krls::new(clock_window()).unwrap();
    for i in 0..3 {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
    }
    let copies = |stamp: f64| {
        let before = COPIED_READS.with(std::cell::Cell::get);
        let out = m.predict_at(&row(3), 1.0, Stamp::from(stamp));
        (COPIED_READS.with(std::cell::Cell::get) - before, out.n_eff)
    };
    assert_eq!(copies(4.0), (0, 3.0));
    assert_eq!(copies(5.5), (1, 2.0));
}

fn decaying() -> KrlsCfg {
    KrlsCfg {
        decay: Decay::Halflife(1.0),
        ..cfg()
    }
}

/// The smallest normal weight is a row of its own.
#[test]
fn a_row_of_the_smallest_normal_weight_is_learned() {
    let mut m = Krls::new(cfg()).unwrap();
    m.step(&row(0), &[Some(1.0); 3], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
    assert_eq!(m.target_weights(), [f64::MIN_POSITIVE; 3]);
}

/// A row of no weight learns nothing, and the weights of a decaying fit
/// keep decaying over its span of the clock.
#[test]
fn a_row_of_no_weight_learns_nothing_while_the_weights_decay() {
    let mut m = Krls::new(decaying()).unwrap();
    m.step(&row(0), &[Some(1.0); 3], 0.0, 1.0);
    m.step(&row(1), &[Some(1.0); 3], 1.0, 1.0);
    let atoms = m.n_atoms();
    m.step(&row(2), &[Some(9.0); 3], 2.0, 0.0);
    assert_eq!(m.n_atoms(), atoms);
    assert_eq!(m.n_eff(), 1.5 / 4.0);
    assert_eq!(m.target_weights(), [1.5 / 4.0; 3]);
    m.step(&row(3), &[Some(1.0); 3], 1.0, 1.0);
    assert_eq!(m.n_eff(), 1.5 / 8.0 + 1.0);
}

/// Rows with no target count in the weight and teach no atom, and the first
/// row that teaches keeps their weight: a history with no atom is not one to
/// forget.
#[test]
fn a_history_with_no_atom_is_kept() {
    let mut m = Krls::new(decaying()).unwrap();
    m.step(&row(0), &[None; 3], 0.0, 4.0);
    assert_eq!((m.n_eff(), m.n_atoms()), (4.0, 0));
    m.step(&row(1), &[Some(1.0); 3], 1.0, 1.0);
    assert_eq!(m.n_eff(), 3.0);
}

/// A row of four bounded features.
fn bounded(i: usize) -> [f64; 4] {
    let t = i as f64;
    [
        (t * 0.7).sin(),
        (t * 1.3).cos(),
        (t * 2.1).sin(),
        (t * 0.4).cos(),
    ]
}

/// The learned weight a scaled dictionary keeps is the decayed sum of the
/// rows it has learned since its scales froze: a row with no target, or one
/// whose kernel is past a double, ages it and adds nothing.
#[test]
fn the_learned_weight_counts_the_rows_taught_since_the_freeze() {
    let c = KrlsCfg {
        kernel: Poly,
        scale_precision: Some(5.0),
        decay: Decay::Halflife(1.0),
        ..cfg()
    };
    let mut m = Krls::new(c).unwrap();
    let learned = |m: &Krls| match &m.mode {
        Mode::Ald(a) => a.w_learned,
        Mode::Window(_) => unreachable!("a dictionary"),
    };
    let mut at = 0;
    while !m.scale_frozen() {
        m.step(&bounded(at), &[Some(1.0); 3], 1.0, 1.0);
        at += 1;
        assert!(at < 5000, "the scales never froze");
    }
    // The freezing row is the first learned.
    assert_eq!(learned(&m), Some(1.0));
    m.step(&bounded(at), &[Some(1.0); 3], 1.0, 2.0);
    assert_eq!(learned(&m), Some(0.5 + 2.0));
    m.step(&bounded(at + 1), &[None; 3], 1.0, 2.0);
    assert_eq!(learned(&m), Some(1.25));
    m.step(&[1e100; 4], &[Some(1.0); 3], 1.0, 2.0);
    assert_eq!(learned(&m), Some(0.625));
}

/// Where one row of a clock window holds more than the cap, the row that
/// would freeze its scales is refused and the group says so; where the cap
/// holds one row, the freeze takes it.
#[test]
fn a_freeze_that_would_hold_a_row_past_the_cap_is_refused() {
    let base = KrlsCfg {
        n_targets: 1500,
        window_clock: Some(1e9),
        scale_precision: Some(5.0),
        ..cfg()
    };
    let warm = base.header_bytes() + base.scale_warming_bytes();
    let one = base.window_bytes(1);
    assert!(one > warm + 1, "one row {one} against warming {warm}");
    let y = vec![Some(1.0); 1500];
    let run = |cap: u64| {
        let mut m = Krls::new(KrlsCfg {
            max_state_bytes: Some(cap),
            ..base.clone()
        })
        .unwrap();
        // The scales freeze at row 9. A bound near it keeps a state that never
        // reads as frozen from running for minutes before it fails.
        for i in 0..100 {
            m.stamp_next(Stamp::from(i as f64));
            m.step(&bounded(i), &y, 1.0, 1.0);
            assert!(m.state_over_cap().is_none() || cap < one, "row {i}");
            if m.scale_frozen() || m.state_over_cap().is_some() {
                return (m.scale_frozen(), m.state_over_cap().is_some(), m.n_atoms());
            }
        }
        panic!("the scales never froze");
    };
    assert_eq!(run(one - 1), (false, true, 0));
    assert_eq!(run(one), (true, false, 1));
}

fn rows_window(n: usize) -> KrlsCfg {
    KrlsCfg {
        window_rows: Some(n),
        ..cfg()
    }
}

/// A window takes a row that carries every target and whose system it can
/// hold: not a row with a target missing, one whose kernel is past a double,
/// or one whose ridge over its weight is.
#[test]
fn a_window_takes_only_a_row_it_can_hold() {
    let mut m = Krls::new(KrlsCfg {
        kernel: Poly,
        ..rows_window(9)
    })
    .unwrap();
    m.step(&row(0), &[Some(1.0); 3], 1.0, 1.0);
    for (x, y) in [
        (row(1), [Some(1.0), None, Some(1.0)]),
        ([1e100; 4], [Some(1.0); 3]),
    ] {
        m.step(&x, &y, 1.0, 1.0);
        assert_eq!(m.n_atoms(), 1, "{x:?} {y:?}");
    }
    let mut m = Krls::new(KrlsCfg {
        ridge: 1e308,
        ..rows_window(9)
    })
    .unwrap();
    m.step(&row(0), &[Some(1.0); 3], 1.0, 1.0);
    m.step(&row(1), &[Some(1.0); 3], 1.0, 0.5);
    assert_eq!(m.n_atoms(), 1);
}

/// The row that freezes a window's scales is held to the same: here its
/// ridge over its weight is past a double.
#[test]
fn a_freezing_row_past_a_double_is_not_taken() {
    for (ridge, atoms) in [(1.0, 1), (1e308, 0)] {
        let mut m = Krls::new(KrlsCfg {
            ridge,
            scale_precision: Some(5.0),
            ..rows_window(9)
        })
        .unwrap();
        // The scales freeze at row 9. A bound near it keeps a state that never
        // reads as frozen from running for minutes before it fails.
        for i in 0..100 {
            m.step(&bounded(i), &[Some(1.0); 3], 1.0, 0.5);
            if m.scale_frozen() {
                break;
            }
        }
        assert!(m.scale_frozen());
        assert_eq!(m.n_atoms(), atoms, "ridge {ridge}");
    }
}

/// Only a clock window warns at half its cap, and only one has a row's bytes
/// and a span to report.
#[test]
fn a_clock_window_reports_its_bytes_and_span() {
    let cap = |c: &KrlsCfg, n| KrlsCfg {
        max_state_bytes: Some(c.window_bytes(n)),
        ..c.clone()
    };
    for both in [false, true] {
        let c = KrlsCfg {
            closed: if both {
                WindowClosed::Both
            } else {
                WindowClosed::Right
            },
            ..clock_window()
        };
        let mut m = Krls::new(cap(&c, 4)).unwrap();
        assert_eq!(
            m.state_row_bytes(),
            Some(c.window_bytes(1) - c.window_bytes(0))
        );
        for i in 0..3 {
            m.stamp_next(Stamp::from(i as f64));
            m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
        }
        assert_eq!(m.held_state(), Some((c.window_bytes(3), c.window_bytes(4))));
        assert_eq!(
            m.state_row_bytes(),
            Some(c.window_bytes(4) - c.window_bytes(3))
        );
        let span = m.state_clock_span().unwrap();
        assert_eq!((span.span, span.inclusive), (5.0, both));
        // The first row is already past half the cap, and warns once.
        assert_eq!(
            m.take_state_warning(),
            Some((c.window_bytes(1), c.window_bytes(4)))
        );
        assert_eq!(m.take_state_warning(), None);
    }
    // Rows windows and dictionaries hold no more than the settings reserve.
    let dictionary = KrlsCfg {
        max_state_bytes: Some(cfg().ald_bytes(100)),
        ..cfg()
    };
    for c in [cap(&rows_window(3), 3), dictionary] {
        let mut m = Krls::new(c).unwrap();
        for i in 0..6 {
            m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
        }
        assert_eq!(m.take_state_warning(), None);
        assert_eq!(m.held_state(), None);
        assert_eq!(m.state_row_bytes(), None);
        assert_eq!(m.state_clock_span(), None);
    }
}

#[test]
fn the_warning_and_the_cap_are_kept() {
    let mut m = Krls::new(cfg()).unwrap();
    assert!(!m.state_warned());
    m.mark_state_warned();
    assert!(m.state_warned());
    m.set_state_cap(Some(12_345));
    assert_eq!(m.cfg().cap(), 12_345);
}

#[test]
fn a_predict_below_its_floor_answers_and_keeps_the_setting() {
    let mut m = Krls::new(cfg()).unwrap();
    for i in 0..3 {
        m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
    }
    let out = m.predict_with_floor(&row(3), &[Some(1.0); 3], 1.0, 100.0);
    assert!(out.pred.iter().all(|v| v.is_nan()));
    let out = m.predict_with_floor(&row(3), &[Some(1.0); 3], 1.0, 0.0);
    assert_eq!(out.pred, m.predict(&row(3), 1.0).pred);
    assert!(out.pred.iter().all(|v| v.is_finite()));
    assert_eq!(m.cfg().min_weight, 0.0);
}

/// A clock window's span of three rows stays within the bytes of three rows:
/// the rows that leave make room for the new one.
#[test]
fn a_clock_window_makes_room_for_a_row_as_old_ones_leave() {
    let c = KrlsCfg {
        window_clock: Some(2.5),
        ..cfg()
    };
    let c = KrlsCfg {
        max_state_bytes: Some(c.window_bytes(3)),
        ..c
    };
    let mut m = Krls::new(c).unwrap();
    let trimmed = || TRIMMED_STEPS.with(std::cell::Cell::get);
    let before = trimmed();
    for i in 0..10 {
        m.stamp_next(Stamp::from(i as f64));
        m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
        assert_eq!(m.state_over_cap(), None, "row {i}");
        assert_eq!(m.n_atoms(), (i + 1).min(3), "row {i}");
    }
    // From the fourth row on, one leaves before each.
    assert_eq!(trimmed() - before, 7);
}

/// A history is forgotten where the decayed weight of its rows is under the
/// rounding of the row it meets, weighed by that weight: a gap that leaves
/// `lam` near `1e-305` keeps a history of weight `1e10` and one that leaves
/// it near `1e-300` forgets a history of weight `1e-10`.
#[test]
fn a_history_is_forgotten_by_its_decayed_weight() {
    for (history, gap, atoms) in [(1e10, 1013.0, 2), (1e-10, 996.0, 1)] {
        let mut m = Krls::new(decaying()).unwrap();
        m.step(&row(0), &[Some(1.0); 3], 0.0, history);
        assert_eq!(m.n_atoms(), 1);
        m.step(&row(40), &[Some(1.0); 3], gap, 1.0);
        assert_eq!(m.n_atoms(), atoms, "weight {history}, gap {gap}");
    }
}

/// Only a clock window warns at half its cap, the row that freezes the
/// scales included.
#[test]
fn a_rows_window_does_not_warn_when_its_scales_freeze() {
    let c = KrlsCfg {
        n_targets: 1500,
        scale_precision: Some(5.0),
        ..rows_window(1)
    };
    let c = KrlsCfg {
        max_state_bytes: Some(c.fixed_bytes()),
        ..c
    };
    assert_eq!(c.fixed_bytes(), c.window_bytes(1));
    let mut m = Krls::new(c).unwrap();
    let y = vec![Some(1.0); 1500];
    // The scales freeze at row 9. A bound near it keeps a state that never
    // reads as frozen from running for minutes before it fails.
    for i in 0..100 {
        m.step(&bounded(i), &y, 1.0, 1.0);
        if m.scale_frozen() {
            break;
        }
    }
    assert!(m.scale_frozen() && m.n_atoms() == 1);
    assert_eq!(m.take_state_warning(), None);
}

/// A full window gives up its oldest row only for a row it can take.
#[test]
fn a_full_window_keeps_its_row_past_one_it_cannot_hold() {
    let poly = KrlsCfg {
        kernel: Poly,
        ..rows_window(1)
    };
    let heavy = KrlsCfg {
        ridge: 1e308,
        ..rows_window(1)
    };
    for (c, x, w) in [(poly, [1e100; 4], 1.0), (heavy, row(1), 0.5)] {
        let mut m = Krls::new(c).unwrap();
        m.step(&row(0), &[Some(1.0); 3], 1.0, 1.0);
        m.step(&x, &[Some(1.0); 3], 1.0, w);
        assert_eq!((m.n_atoms(), m.n_eff()), (1, 1.0), "{x:?} at weight {w}");
    }
}

/// `S + ridge I` factors only where every pivot is above 0.
#[test]
fn a_factor_with_a_pivot_of_zero_is_refused() {
    let mut out = Vec::new();
    assert!(ald::cholesky_lower_ridge(&[4.0], 0.0, 1, &mut out));
    assert_eq!(out, [2.0]);
    assert!(!ald::cholesky_lower_ridge(&[0.0], 0.0, 1, &mut out));
    // Two equal rows: the second pivot is 0 without a ridge.
    assert!(!ald::cholesky_lower_ridge(
        &[1.0, 1.0, 1.0],
        0.0,
        2,
        &mut out
    ));
    assert!(ald::cholesky_lower_ridge(
        &[1.0, 1.0, 1.0],
        1.0,
        2,
        &mut out
    ));
}

/// A rank-1 update of a factor of one entry `l` by `v` is `hypot(l, v)`, and
/// its right side the rotation of `u` and `y`, at any magnitude a double
/// holds; past one, the row is left out.
#[test]
fn a_rank_one_update_holds_at_any_magnitude() {
    let update = |l: f64, v: f64| {
        let (mut l, mut v, mut u, mut yv) = ([l], [v], [1.0], [1.0]);
        ald::givens_rank1_update(&mut l, 1, &mut v, &mut u, &mut yv, 1);
        (l[0], v[0], u[0], yv[0])
    };
    let root_two = std::f64::consts::SQRT_2;
    for big in [1.0, 1e200, 1e-200] {
        let (l, v, u, yv) = update(big, big);
        assert!((l / big - root_two).abs() < 1e-15, "{big}: {l}");
        assert!((u - root_two).abs() < 1e-15, "{big}: {u}");
        assert!(v == 0.0 && yv.abs() < 1e-15, "{big}: {v} {yv}");
    }
    let (l, v, u, yv) = update(f64::MAX, f64::MAX);
    assert_eq!((l, v, u, yv), (f64::MAX, f64::MAX, 1.0, 1.0));
}

/// Taking `v v^T` out of `L L^T` is refused where the pivot left is not
/// above 0: `v` past the factor, or all of it.
#[test]
fn a_downdate_past_the_factor_is_refused() {
    use crate::own_size::TakenOut;
    let down = |l: f64, v: f64| {
        let (mut l, mut v, mut u, mut yv) = ([l], [v], [1.0], [1.0]);
        let kept = ald::hyperbolic_rank1_downdate(&mut l, 1, &mut v, &mut u, &mut yv, 1, 0, 1.0);
        (kept, l[0])
    };
    assert_eq!(down(5.0, 3.0), (TakenOut::Whole, 4.0));
    assert_eq!(down(1.0, 2.0), (TakenOut::Unresolved, 1.0));
    assert_eq!(down(2.0, 2.0), (TakenOut::Unresolved, 2.0));
}

/// A saved decaying fit holds its pending decay and its mean weights: a row
/// with no target leaves a decay pending.
#[test]
fn a_saved_fit_continues_with_its_pending_decay_and_mean_weights() {
    let mut m = Krls::new(decaying()).unwrap();
    for i in 0..4 {
        m.step(&row(i), &[Some(1.0); 3], 1.0, 3.0);
    }
    m.step(&row(4), &[None; 3], 1.0, 3.0);
    let bytes = rmp_serde::to_vec_named(&m).unwrap();
    let mut back: Krls = rmp_serde::from_slice::<Krls>(&bytes).unwrap();
    back = Krls::restore(&back.state()).unwrap();
    for i in 5..8 {
        let (a, b) = (
            m.step(&row(i), &[Some(2.0); 3], 1.0, 1.0),
            back.step(&row(i), &[Some(2.0); 3], 1.0, 1.0),
        );
        assert_eq!(a, b, "row {i}");
    }
}

/// A factor on every weight moves no fit, even one far below 1.
#[test]
fn a_tiny_weight_on_every_row_moves_no_fit() {
    let c = KrlsCfg {
        decay: Decay::Halflife(5.0),
        ..cfg()
    };
    let run = |w: f64| {
        let mut m = Krls::new(c.clone()).unwrap();
        for i in 0..8 {
            m.step(&row(i), &[Some(1.0), Some(-2.0), Some(0.5)], 1.0, w);
        }
        m.predict(&row(9), 1.0).pred
    };
    let (one, tiny) = (run(1.0), run(1e-30));
    for (a, b) in one.iter().zip(&tiny) {
        assert!(
            a.is_finite() && (a - b).abs() <= 1e-9 * a.abs().max(1.0),
            "{a} {b}"
        );
    }
}

/// A decay is put off on a decaying dictionary alone.
#[test]
fn a_decay_is_put_off_where_the_fit_decays() {
    let mut a = ald::AldState::new(&decaying());
    for (lam, pending) in [(0.5, 0.5), (1.0, 0.5), (0.25, 0.125), (0.0, 0.0)] {
        a.decay_only(&decaying(), lam);
        assert_eq!(a.pending_decay, pending, "lam {lam}");
    }
    let mut a = ald::AldState::new(&cfg());
    a.decay_only(&cfg(), 0.5);
    assert_eq!(a.pending_decay, 1.0);
}

/// A row whose own kernel is past a double is not learned, though its kernel
/// with the atoms is finite, and neither is one whose weighted square of its
/// coordinates is, on a target of 0.
#[test]
fn a_row_past_a_double_is_not_learned() {
    let poly = KrlsCfg {
        kernel: Poly,
        ..cfg()
    };
    let mut m = Krls::new(poly.clone()).unwrap();
    m.step(&[0.0; 4], &[Some(1.0); 3], 1.0, 1.0);
    m.step(&[1e100; 4], &[Some(1.0); 3], 1.0, 1.0);
    assert_eq!((m.n_atoms(), m.target_weights()), (1, &[1.0; 3][..]));
    let mut m = Krls::new(poly).unwrap();
    m.step(&[1e50; 4], &[Some(0.0); 3], 1.0, 1e100);
    assert_eq!(m.n_atoms(), 0);
}

/// A row with no target ages the history over its own span of the clock: the
/// next learned row finds it where one step over both spans would.
#[test]
fn a_decay_put_off_is_taken_with_the_next_row_learned() {
    let fit = |skip: bool| {
        let mut m = Krls::new(decaying()).unwrap();
        for i in 0..3 {
            m.step(&row(i), &[Some(i as f64); 3], 1.0, 1.0);
        }
        if skip {
            m.step(&row(7), &[None; 3], 1.0, 1.0);
        }
        m.step(&row(1), &[Some(5.0); 3], if skip { 1.0 } else { 2.0 }, 1.0);
        m.predict(&row(2), 1.0).pred
    };
    for (a, b) in fit(true).iter().zip(fit(false)) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} {b}");
    }
}

/// A row whose coordinates are all 0, as a linear kernel's row at the origin
/// is, is learned.
#[test]
fn a_row_at_the_origin_of_a_linear_kernel_is_learned() {
    let mut m = Krls::new(kernel(Linear)).unwrap();
    m.step(&row(1), &[Some(1.0); 3], 1.0, 1.0);
    m.step(&[0.0; 4], &[Some(2.0); 3], 1.0, 1.0);
    assert_eq!(m.target_weights(), [2.0; 3]);
}

/// Without decay the ridge the factor holds is moved to the mean weight's
/// where `own_size::resize_due` says it is, at the rows that mean stands
/// for, and only there.
#[test]
fn the_ridge_is_resized_where_it_is_due() {
    for weights in [
        [1.0, 1.0001, 1.0, 1.004, 1.0, 1.0],
        [1.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        [5.0, 0.1, 0.1, 0.1, 0.1, 0.1],
    ] {
        let mut m = Krls::new(cfg()).unwrap();
        let (mut sum, mut sized) = (0.0, weights[0]);
        for (i, &w) in weights.iter().enumerate() {
            m.step(&row(i), &[Some(1.0); 3], 1.0, w);
            sum += w;
            let unit = sum / (i + 1) as f64;
            // A ridge of 0.5: sized again where it is off by more than 1e-3
            // of a standard error over the rows in hand, `sum / unit`.
            let off = 0.5_f64.sqrt() * (unit - sized).abs() / unit;
            if off > 1e-3 * (sum / unit).sqrt() {
                sized = unit;
            }
            let got = m.ridge_unit();
            assert!(
                (got - sized).abs() <= 1e-12 * sized,
                "{weights:?} row {i}: {got} against {sized}"
            );
        }
    }
}

/// A resize past a double changes nothing, and the factor keeps the size it
/// had.
#[test]
fn a_resize_past_a_double_is_not_taken() {
    let c = KrlsCfg {
        ridge: 1e308,
        ..cfg()
    };
    let mut m = Krls::new(c).unwrap();
    for (i, w) in [1.0, 5.0, 5.0].into_iter().enumerate() {
        m.step(&row(i), &[Some(1.0); 3], 1.0, w);
        assert_eq!(m.ridge_unit(), 1.0, "row {i}");
    }
}

#[test]
fn a_damaged_dictionary_is_refused() {
    let fitted = |fit_intercept: bool, decay: f64| {
        let c = KrlsCfg {
            fit_intercept,
            decay: Decay::Halflife(decay),
            ..cfg()
        };
        let mut m = Krls::new(c.clone()).unwrap();
        for i in 0..4 {
            m.step(&row(i), &[Some(1.0); 3], 1.0, 1.0);
        }
        let Mode::Ald(a) = m.mode else { unreachable!() };
        assert!(a.has_shape(&c) && a.n_atoms(4) > 1, "{}", a.n_atoms(4));
        (c, a)
    };
    for (fit_intercept, decay) in [(true, f64::INFINITY), (false, f64::INFINITY), (true, 9.0)] {
        let (c, a) = fitted(fit_intercept, decay);
        let refused = |edit: &dyn Fn(&mut ald::AldState)| {
            let mut bad = a.clone();
            edit(&mut bad);
            !bad.has_shape(&c)
        };
        assert!(refused(&|a| {
            a.atoms.pop();
        }));
        assert!(refused(&|a| a.l_d.push(1.0)));
        assert!(refused(&|a| a.mat.push(1.0)));
        assert!(refused(&|a| a.rhs.push(1.0)));
        assert!(refused(&|a| a.psi_bar.push(0.0)));
        assert!(refused(&|a| a.psi_bar_lo.push(0.0)));
        assert!(refused(&|a| a.y_bar.push(0.0)));
        assert!(refused(&|a| a.y_bar_lo.push(0.0)));
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(refused(&|a| a.unit = bad), "unit {bad}");
            assert!(refused(&|a| a.sized = bad), "sized {bad}");
        }
        for bad in [-0.5, 1.5, f64::NAN] {
            assert!(refused(&|a| a.pending_decay = bad), "pending {bad}");
        }
        assert_eq!(refused(&|a| a.pending_decay = 0.5), decay.is_infinite());
        for bad in [-1.0, f64::INFINITY] {
            assert!(refused(&|a| a.w_learned = Some(bad)), "learned {bad}");
        }
        assert!(!refused(&|a| a.w_learned = Some(0.0)));
        type Field = fn(&mut ald::AldState) -> &mut Vec<f64>;
        let fields: [Field; 4] = [
            |a| &mut a.atoms,
            |a| &mut a.l_d,
            |a| &mut a.mat,
            |a| &mut a.rhs,
        ];
        for f in fields {
            assert!(refused(&|a| f(a)[0] = f64::NAN));
        }
        if fit_intercept {
            let means: [Field; 4] = [
                |a| &mut a.psi_bar,
                |a| &mut a.psi_bar_lo,
                |a| &mut a.y_bar,
                |a| &mut a.y_bar_lo,
            ];
            for f in means {
                assert!(refused(&|a| f(a)[0] = f64::INFINITY));
            }
        }
        // A pivot of the atoms' factor, and of the ridged one where no decay
        // is solved from the sums.
        assert!(refused(&|a| a.l_d[0] = 0.0));
        assert!(refused(&|a| a.l_d[2] = -1.0));
        assert_eq!(refused(&|a| a.mat[0] = 0.0), decay.is_infinite());
    }
    // More atoms than the dictionary may hold.
    let (c, a) = fitted(true, f64::INFINITY);
    let c = KrlsCfg {
        max_atoms: Some(a.n_atoms(4) - 1),
        ..c
    };
    assert!(!a.has_shape(&c));
}

#[test]
fn a_kernel_is_named_as_its_spec_word() {
    for (kind, name) in [
        (Rbf, "rbf"),
        (Laplacian, "laplacian"),
        (Poly, "poly"),
        (Linear, "linear"),
    ] {
        assert_eq!(kind.as_str(), name);
    }
}

/// The kernel's rounding: `n + 5` for the radial and linear kernels and
/// `d (n + 3) + 2 ceil(log2(d + 1)) + 4` for a polynomial of degree `d`,
/// with 2 more in `n` where the features are scaled.
#[test]
fn a_kernels_rounding_is_its_documented_bound() {
    let scales = [1.0; 4];
    for kind in [Rbf, Laplacian, Linear, Poly] {
        for (degree, bits) in [(1u32, 1.0), (2, 2.0), (3, 2.0), (4, 3.0), (7, 3.0)] {
            for (scaled, extra) in [(false, 0.0), (true, 2.0)] {
                let mut k = KrlsCfg {
                    degree: Some(degree),
                    ..kernel(kind)
                }
                .kernel_eval();
                if scaled {
                    k.inv_sd = Some(&scales);
                }
                let n = 6.0;
                let want = if kind == Poly {
                    f64::from(degree) * (n + 3.0 + extra) + 2.0 * bits + 4.0
                } else {
                    n + 5.0 + extra
                };
                assert_eq!(digits::kernel_rounding(k, 6), want, "{kind:?} {degree}");
            }
        }
    }
}

/// Each kernel on scaled coordinates is the plain kernel of the scaled
/// differences, or of the scaled features, centred where it has centres; the
/// linear kernel takes the features as they are. A row's kernel with itself
/// is the same to the bit.
#[test]
fn a_kernel_reads_the_scaled_coordinates() {
    let (x, y) = ([1.0, -2.0, 0.5], [3.0, 0.25, -1.5]);
    let s = [2.0, 0.5, 3.0];
    let c = [0.5, -1.0, 2.0];
    for kind in [Rbf, Laplacian, Poly, Linear] {
        for centred in [false, true] {
            let mut k = KrlsCfg {
                gamma: (kind != Linear).then_some(0.125),
                degree: (kind == Poly).then_some(3),
                coef0: (kind == Poly).then_some(2.0),
                ..kernel(kind)
            }
            .kernel_eval();
            k.inv_sd = Some(&s);
            if centred {
                k.center = Some(&c);
            }
            let at = |v: &[f64; 3]| {
                let shift = if centred && kind == Poly { c } else { [0.0; 3] };
                std::array::from_fn::<f64, 3, _>(|i| (v[i] - shift[i]) * s[i])
            };
            let (a, b) = (at(&x), at(&y));
            let d: Vec<f64> = (0..3).map(|i| (x[i] - y[i]) * s[i]).collect();
            let want = match kind {
                Rbf => (-0.125 * d.iter().map(|v| v * v).sum::<f64>()).exp(),
                Laplacian => (-0.125 * d.iter().map(|v| v.abs()).sum::<f64>()).exp(),
                Poly => (0.125 * (0..3).map(|i| a[i] * b[i]).sum::<f64>() + 2.0).powi(3),
                Linear => (0..3).map(|i| x[i] * y[i]).sum(),
            };
            let got = k.eval(&x, &y);
            assert!(
                (got - want).abs() <= 1e-13 * want.abs().max(1.0),
                "{kind:?} centred {centred}: {got} against {want}"
            );
            assert_eq!(
                k.eval_self_iter(x.iter().copied()).to_bits(),
                k.eval(&x, &x).to_bits(),
                "{kind:?} centred {centred}"
            );
        }
    }
}

/// The kernel of a row against every atom, in a matrix or in a window's ring
/// wherever the ring wraps, is that of the row against each atom. The radial
/// kernels of a matrix, and the unscaled Gaussian, are read by their own
/// loops.
#[test]
fn a_row_is_read_against_every_atom_as_against_each() {
    let (s, c) = ([2.0, 0.5, 3.0], [0.5, -1.0, 2.0]);
    let atoms = [1.0, -2.0, 0.5, 0.25, 1.5, -0.75, -1.0, 0.0, 2.0];
    let x = [3.0, 0.25, -1.5];
    for kind in [Rbf, Laplacian, Poly, Linear] {
        for (scaled, centred) in [(false, false), (true, false), (true, true)] {
            let mut k = KrlsCfg {
                gamma: (kind != Linear).then_some(0.125),
                ..kernel(kind)
            }
            .kernel_eval();
            k.inv_sd = scaled.then_some(&s[..]);
            k.center = centred.then_some(&c[..]);
            let want: Vec<u64> = atoms
                .as_chunks::<3>()
                .0
                .iter()
                .map(|a| k.eval(a, &x).to_bits())
                .collect();
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let by_one = || kernel::ATOMS_ONE_BY_ONE.with(std::cell::Cell::get);
            let before = by_one();
            let mut out = Vec::new();
            k.eval_slice(&atoms, 3, 3, &x, &mut out);
            assert_eq!(bits(&out), want, "{kind:?} {scaled} {centred}");
            let own_loop = kind == Rbf || (kind == Laplacian && scaled);
            let looped = if own_loop { 0 } else { 3 };
            assert_eq!(by_one() - before, looped, "{kind:?} {scaled}");
            for offset in 0..atoms.len() {
                let mut ring = std::collections::VecDeque::with_capacity(atoms.len());
                for _ in 0..offset {
                    ring.push_back(0.0);
                }
                for _ in 0..offset {
                    ring.pop_front();
                }
                ring.extend(atoms);
                k.eval_deque(&ring, 3, 3, &x, &mut out);
                assert_eq!(bits(&out), want, "{kind:?} {scaled} {centred} at {offset}");
            }
        }
    }
}

/// The mean weight a window's ridge was sized at is written only once it is
/// not 1, and comes back as written.
#[test]
fn a_window_writes_the_weight_its_ridge_was_sized_at_only_once_it_is_not_1() {
    use super::window::WindowState;
    let has = |w: &WindowState| {
        let bytes = rmp_serde::to_vec_named(w).unwrap();
        let back: WindowState = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.sized, w.sized);
        bytes.windows(5).any(|b| b == b"sized")
    };
    let mut w = WindowState::new(2);
    assert!(!has(&w));
    w.sized = 2.0;
    assert!(has(&w));
    w.sized = 0.5;
    assert!(has(&w));
}

/// A row dropped from the middle of the window takes its own features,
/// targets, weight and stamp, and leaves the factor of the system without
/// its row and column.
#[test]
fn a_row_dropped_from_the_middle_takes_its_own_targets() {
    use super::window::WindowState;
    let mut w = WindowState::new(3);
    w.x.extend([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    w.y.extend([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    w.w.extend([0.5, 1.5, 2.5]);
    w.stamp
        .extend([Stamp::from(1.0), Stamp::from(2.0), Stamp::from(3.0)]);
    let l = [2.0, 0.5, 3.0, 0.25, 0.75, 4.0];
    w.l_w = l.to_vec();
    w.drop_at(1, 2, 3, &mut Vec::new());
    assert_eq!(w.x, [1.0, 2.0, 5.0, 6.0]);
    assert_eq!(w.y, [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]);
    assert_eq!(w.w, [0.5, 2.5]);
    assert_eq!(w.stamp, [Stamp::from(1.0), Stamp::from(3.0)]);
    // Rows 0 and 2 of `L L'`.
    let want = [4.0, 0.5, 0.0625 + 0.5625 + 16.0];
    let got = [
        w.l_w[0] * w.l_w[0],
        w.l_w[1] * w.l_w[0],
        w.l_w[1] * w.l_w[1] + w.l_w[2] * w.l_w[2],
    ];
    for (g, e) in got.iter().zip(want) {
        assert!((g - e).abs() < 1e-12, "{got:?}");
    }
}

/// The factor's trailing diagonal after the first of two rows leaves, where
/// it held `diag` and the departing column held `below`.
fn taken_back(diag: f64, below: f64) -> f64 {
    let mut w = super::window::WindowState::new(1);
    w.x.extend([0.0, 1.0]);
    w.y.extend([0.0, 1.0]);
    w.w.extend([1.0, 1.0]);
    w.l_w = vec![1.0, below, diag];
    w.drop_at(0, 1, 1, &mut Vec::new());
    assert_eq!(w.l_w.len(), 1);
    w.l_w[0]
}

/// The diagonal takes the departed column back as `sqrt(d^2 + v^2)`, also
/// where the squares underflow or overflow. A result past a double leaves
/// the diagonal as it was.
#[test]
fn a_diagonal_takes_back_the_departed_column_at_any_magnitude() {
    assert_eq!(taken_back(3.0, 4.0), 5.0);
    assert_eq!(taken_back(3.0, 0.0), 3.0);
    for unit in [1e-200, 1e200] {
        let got = taken_back(3.0 * unit, 4.0 * unit);
        assert!((got / (5.0 * unit) - 1.0).abs() < 1e-14, "{unit}: {got}");
    }
    assert_eq!(taken_back(1.5e308, 1.5e308), 1.5e308);
}

/// A row whose pivot is 0, its ridge and its own kernel value both under the
/// least double, is not learned.
#[test]
fn a_row_with_a_pivot_of_0_is_not_learned() {
    use super::window::{WinScratch, WindowState};
    let c = KrlsCfg {
        n_features: 1,
        n_targets: 1,
        kernel: KernelKind::Linear,
        ridge: 1e-300,
        ..rows_window(4)
    };
    let mut w = WindowState::new(1);
    let mut sc = WinScratch::default();
    let y = [Some(1.0)];
    // The first row sizes the ridge at its weight; a row of 1e100 times that
    // weight holds 1e-400 of it, which is 0.
    assert!(w.push_row(&c, c.kernel_eval(), &[1.0], &y, 1.0, None, &mut sc));
    assert!(!w.push_row(&c, c.kernel_eval(), &[0.0], &y, 1e100, None, &mut sc));
    assert_eq!(w.len(), 1);
}

/// The ridge is sized again only where the mean weight has moved far enough
/// from the one it holds.
#[test]
fn a_mean_weight_that_barely_moves_keeps_the_ridge_as_sized() {
    use super::window::{WinScratch, WindowState};
    let c = rows_window(4);
    let mut w = WindowState::new(3);
    let mut sc = WinScratch::default();
    let y = [Some(1.0); 3];
    for (i, weight) in [1.0, 1.000_001].into_iter().enumerate() {
        assert!(w.push_row(&c, c.kernel_eval(), &row(i), &y, weight, None, &mut sc));
        w.solve(&c, c.kernel_eval(), &mut sc);
    }
    assert_eq!(w.sized, 1.0);
    assert!(w.push_row(&c, c.kernel_eval(), &row(2), &y, 2.0, None, &mut sc));
    w.solve(&c, c.kernel_eval(), &mut sc);
    assert_eq!(w.sized, (1.0 + 1.000_001 + 2.0) / 3.0);
}

/// An intercept whose normalizer overflows stays 0, and leaves the dual
/// coefficients as they were solved.
#[test]
fn an_intercept_past_a_double_is_left_at_0() {
    use super::window::{WinScratch, WindowState};
    let c = KrlsCfg {
        n_features: 1,
        n_targets: 1,
        kernel: KernelKind::Linear,
        ridge: 1e-320,
        ..rows_window(4)
    };
    let mut w = WindowState::new(1);
    let mut sc = WinScratch::default();
    assert!(w.push_row(
        &c,
        c.kernel_eval(),
        &[0.0],
        &[Some(0.0)],
        1e20,
        None,
        &mut sc
    ));
    w.solve(&c, c.kernel_eval(), &mut sc);
    assert!(!w.past);
    assert_eq!(
        (w.intercept.clone(), w.alpha.clone()),
        (vec![0.0], vec![0.0])
    );
}

/// A window of three rows of unequal weights, solved.
fn solved_window(c: &KrlsCfg) -> super::window::WindowState {
    use super::window::{WinScratch, WindowState};
    let mut w = WindowState::new(3);
    let mut sc = WinScratch::default();
    for (i, weight) in [1.0, 4.0, 2.0].into_iter().enumerate() {
        let y = [Some(1.0); 3];
        assert!(w.push_row(c, c.kernel_eval(), &row(i), &y, weight, None, &mut sc));
    }
    w.solve(c, c.kernel_eval(), &mut sc);
    w
}

/// The exact certificate bound is the least over the rows of `reg / (k(x, x)
/// + reg)`, at each row's ridge `r sized / w`.
#[test]
fn the_certificate_bound_is_read_at_each_rows_own_ridge() {
    use super::window::{WinScratch, WindowState};
    let c = KrlsCfg {
        ridge: 0.5,
        ..rows_window(4)
    };
    let mut w = solved_window(&c);
    // A state read back keeps no bound, so the next solve forms it again.
    let bytes = rmp_serde::to_vec_named(&w).unwrap();
    w = rmp_serde::from_slice::<WindowState>(&bytes).unwrap();
    w.solve(&c, c.kernel_eval(), &mut WinScratch::default());
    let want = [1.0, 4.0, 2.0]
        .iter()
        .map(|weight| {
            let reg = 0.5 * w.sized / weight;
            reg / (1.0 + reg)
        })
        .fold(f64::INFINITY, f64::min);
    assert!(w.sized != 1.0);
    assert!((w.ratio.0 / want - 1.0).abs() < 1e-15, "{}", w.ratio.0);
}

/// A window is refused on reload where any one of its numbers could not have
/// been written.
#[test]
fn a_window_is_refused_where_one_number_could_not_have_been_written() {
    use super::window::WindowState;
    let c = rows_window(4);
    let good = solved_window(&c);
    assert!(good.has_shape(&c));
    type Break = (&'static str, fn(&mut WindowState));
    let breaks: [Break; 9] = [
        ("a feature", |w| w.x[0] = f64::INFINITY),
        ("a target", |w| w.y[0] = f64::NAN),
        ("a weight of 0", |w| w.w[0] = 0.0),
        ("an infinite weight", |w| w.w[0] = f64::INFINITY),
        ("the factor", |w| w.l_w[0] = f64::NAN),
        ("a size of 0", |w| w.sized = 0.0),
        ("a size below 0", |w| w.sized = -1.0),
        ("an infinite size", |w| w.sized = f64::INFINITY),
        ("a size that is no number", |w| w.sized = f64::NAN),
    ];
    for (what, spoil) in breaks {
        let mut w = good.clone();
        spoil(&mut w);
        assert!(!w.has_shape(&c), "{what}");
    }
}
