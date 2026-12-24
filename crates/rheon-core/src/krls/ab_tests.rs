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
        let mut caps = vec![0, c.header_bytes(), warm, warm.saturating_sub(1)];
        for n in [1, 2, 3, 4, 7, 8, 9, 30, 64, 100, 500] {
            caps.extend([bytes(n) - 1, bytes(n), bytes(n) + 1]);
        }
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
