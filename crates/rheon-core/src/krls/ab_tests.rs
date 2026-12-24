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
