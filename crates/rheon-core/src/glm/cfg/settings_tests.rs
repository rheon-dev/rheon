//! What each setting of [`GlmCfg`] turns on, the bytes a refit's buffers may
//! hold, and which settings are refused, each held to its documented
//! definition on both sides of its threshold.

use super::*;

/// Three features and two targets under the Poisson's log link, with no
/// refit, no cadence and the gate at its defaults.
fn cfg() -> GlmCfg {
    GlmCfg {
        n_features: 3,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family: GlmFamily::Poisson,
        link: GlmLink::Log,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: GlmSeGate::LogOdds,
        offset: false,
        exposure: false,
    }
}

fn with(change: impl FnOnce(&mut GlmCfg)) -> GlmCfg {
    let mut c = cfg();
    change(&mut c);
    c
}

/// The step cap a spec without one gets is off where the refit runs and 1
/// where it does not.
#[test]
fn the_default_step_cap_is_off_only_with_a_refit() {
    assert_eq!(default_glm_max_step(0), 1.0);
    assert_eq!(default_glm_max_step(1), f64::INFINITY);
    assert_eq!(default_glm_max_step(100), f64::INFINITY);
}

/// The gate's limit and the dispersion's confidence are 1 and 0.95 where a
/// file does not give them, and are left out of one only at those values.
#[test]
fn the_gate_settings_are_written_only_off_their_defaults() {
    let written = serde_json::to_value(cfg()).unwrap();
    assert!(written.get("max_se").is_none(), "{written}");
    assert!(written.get("dispersion_confidence").is_none(), "{written}");
    let read: GlmCfg = serde_json::from_value(written).unwrap();
    assert_eq!((read.max_se, read.dispersion_confidence), (1.0, 0.95));

    let moved = with(|c| {
        c.max_se = 2.0;
        c.dispersion_confidence = 0.9;
    });
    let written = serde_json::to_value(&moved).unwrap();
    assert_eq!(written["max_se"].as_f64(), Some(2.0), "{written}");
    assert_eq!(written["dispersion_confidence"].as_f64(), Some(0.9));
    assert_eq!(serde_json::from_value::<GlmCfg>(written).unwrap(), moved);
}

/// A fit is on a cadence only where `solve_every` is above 0.
#[test]
fn a_fit_is_scheduled_only_above_zero_clock_units() {
    for (every, scheduled) in [
        (None, false),
        (Some(-1.0), false),
        (Some(0.0), false),
        (Some(f64::MIN_POSITIVE), true),
        (Some(f64::INFINITY), true),
    ] {
        assert_eq!(
            with(|c| c.solve_every = every).scheduled(),
            scheduled,
            "{every:?}"
        );
    }
}

/// The means are kept under `standardize = true` beside an intercept; the
/// penalty is free of a feature's level under either `standardize` beside an
/// intercept.
#[test]
fn the_means_and_the_free_penalty_need_an_intercept() {
    for (standardize, intercept, means, free) in [
        (None, true, false, false),
        (None, false, false, false),
        (Some(true), true, true, true),
        (Some(true), false, false, false),
        (Some(false), true, false, true),
        (Some(false), false, false, false),
    ] {
        let c = with(|c| {
            c.standardize = standardize;
            c.fit_intercept = intercept;
        });
        assert_eq!(
            (c.keeps_means(), c.penalty_free_of_level()),
            (means, free),
            "{standardize:?} {intercept}"
        );
    }
}

/// The gate reads the error where the means are kept and the link is defined
/// at 0; the events are counted for the Poisson's log and the binomial's logit
/// under it alone.
#[test]
fn the_gate_is_used_with_means_and_a_link_defined_at_zero() {
    use GlmFamily::{Binomial, Poisson};
    use GlmLink::{Identity, Log, Logit, Probit};
    for (family, link, standardize, gate, events) in [
        (Poisson, Log, Some(true), true, true),
        (Poisson, Log, Some(false), false, false),
        (Poisson, Log, None, false, false),
        (Poisson, Identity, Some(true), false, false),
        (Binomial, Logit, Some(true), true, true),
        (Binomial, Probit, Some(true), true, false),
        (Binomial, Logit, None, false, false),
    ] {
        let c = with(|c| {
            c.family = family;
            c.link = link;
            c.standardize = standardize;
        });
        assert_eq!(
            (c.uses_gate(), c.counts_events()),
            (gate, events),
            "{family:?} {link:?} {standardize:?}"
        );
    }
}

/// The risk sums are kept under the probability's gate while `max_se` is
/// finite.
#[test]
fn the_risk_sums_are_kept_only_under_a_finite_limit() {
    for (se_gate, max_se, keeps) in [
        (GlmSeGate::Probability, 1.0, true),
        (GlmSeGate::Probability, f64::INFINITY, false),
        (GlmSeGate::LogOdds, 1.0, false),
    ] {
        let c = with(|c| {
            c.se_gate = se_gate;
            c.max_se = max_se;
        });
        assert_eq!(c.keeps_risk(), keeps, "{se_gate:?} {max_se}");
    }
}

/// Coefficients are one a feature and one for the intercept; a row carries its
/// offset and its exposure after them, and a buffered row is those, the
/// features, the target and the weight.
#[test]
fn a_rows_widths_are_its_features_and_what_follows_them() {
    assert_eq!(cfg().k_total(), 4);
    assert_eq!(with(|c| c.fit_intercept = false).k_total(), 3);
    for (offset, exposure, extras) in [
        (false, false, 0),
        (true, false, 1),
        (false, true, 1),
        (true, true, 2),
    ] {
        let c = with(|c| {
            c.offset = offset;
            c.exposure = exposure;
        });
        assert_eq!(c.has_offset(), extras > 0, "{offset} {exposure}");
        assert_eq!(c.row_extras(), extras);
        assert_eq!(c.buffer_width(), 3 + 2 + extras);
    }
}

/// The offset is the value given plus the log of the exposure, the features
/// are split from them, and the buffered row's linear predictor is `x̃'b + o`,
/// read past its target and weight.
#[test]
fn the_offset_is_added_to_the_linear_predictor() {
    // Hidden from the compiler, which would fold the logarithm.
    let ln4 = std::hint::black_box(4f64).ln();
    let both = with(|c| {
        c.offset = true;
        c.exposure = true;
    });
    let only_offset = with(|c| c.offset = true);
    let only_exposure = with(|c| c.exposure = true);
    assert_eq!(cfg().offset_of(&[]), 0.0);
    assert_eq!(only_offset.offset_of(&[0.5]), 0.5);
    assert_eq!(only_exposure.offset_of(&[std::hint::black_box(4.0)]), ln4);
    assert_eq!(both.offset_of(&[0.5, 4.0]), 0.5 + ln4);
    assert!(both.offset_of(&[0.5]).is_nan());

    let row = [1.0, 2.0, 3.0, 0.5, 4.0];
    let (x, o) = both.split_row(&row);
    assert_eq!((x, o), (&row[..3], 0.5 + ln4));
    let (x, o) = cfg().split_row(&row[..3]);
    assert_eq!((x, o), (&row[..3], 0.0));

    // Features, target, weight, offset, exposure: the intercept leads `b`.
    let b = [0.1, 0.2, 0.3, 0.4];
    let buffered = [1.0, 2.0, 3.0, 9.0, 7.0, 0.5, 4.0];
    let eta = 0.1 + 0.2 * 1.0 + 0.3 * 2.0 + 0.4 * 3.0;
    let got = both.eta_buffered(&b, &buffered);
    assert!((got - (eta + 0.5 + ln4)).abs() < 1e-12, "{got}");
    let got = cfg().eta_buffered(&b, &buffered[..5]);
    assert!((got - eta).abs() < 1e-12, "{got}");
}

/// The first rows are refit under a count of rows, a span of the clock or the
/// adaptive rule, each alone.
#[test]
fn a_refit_is_a_count_a_span_or_the_adaptive_rule() {
    assert!(!cfg().refits());
    assert!(with(|c| c.refit_rows = 1).refits());
    assert!(with(|c| c.refit_clock = Some(10.0)).refits());
    assert!(with(|c| c.adaptive_refit = true).refits());
}

/// A group's refit buffers hold `max_state_bytes`, 256 KB where not given, and
/// an adaptive refit's rows are those bytes over 8 a number for each target's
/// rows of features, offset, exposure, target and weight.
#[test]
fn the_caps_rows_are_the_bytes_over_a_rows() {
    assert_eq!(cfg().cap(), 256 * 1024);
    assert_eq!(with(|c| c.max_state_bytes = Some(1000)).cap(), 1000);
    assert_eq!(cfg().adaptive_cap_rows(), 256 * 1024 / (8 * 2 * 5));
    let carrying = with(|c| {
        c.offset = true;
        c.exposure = true;
    });
    assert_eq!(carrying.adaptive_cap_rows(), 256 * 1024 / (8 * 2 * 7));
    let offset = with(|c| c.offset = true);
    assert_eq!(offset.adaptive_cap_rows(), 256 * 1024 / (8 * 2 * 6));
}

/// A count of `refit_rows` holds `8 · targets · rows · width` bytes, at most
/// the cap, and a refusal names the most rows that fit.
#[test]
fn a_refit_past_the_cap_is_refused_with_the_rows_that_fit() {
    let c = with(|c| c.refit_rows = 10);
    assert_eq!(c.refit_bytes(), 8 * 2 * 10 * 5);
    let at = |cap: u64| {
        with(|c| {
            c.refit_rows = 10;
            c.max_state_bytes = Some(cap);
        })
        .check_refit_cap()
    };
    assert!(at(800).is_ok());
    let why = at(799).unwrap_err();
    assert!(why.contains("at most 9,"), "{why}");
    assert!(why.contains("800 bytes"), "{why}");
}

/// The configuration's family, link and power are the ones it is validated by.
#[test]
fn the_family_is_the_configurations_own() {
    let c = with(|c| {
        c.family = GlmFamily::Tweedie;
        c.link = GlmLink::Log;
        c.var_power = 1.7;
    });
    let f = c.family();
    assert_eq!(
        (f.family, f.link, f.power),
        (GlmFamily::Tweedie, GlmLink::Log, 1.7)
    );
}

/// Accepted, or refused with every phrase of `says`.
#[track_caller]
fn check(change: impl FnOnce(&mut GlmCfg), says: Option<&[&str]>) {
    let c = with(change);
    match (c.validate(), says) {
        (Ok(()), None) => {}
        (Err(why), Some(says)) => {
            for s in says {
                assert!(why.contains(s), "{s:?} not in {why:?}");
            }
        }
        (got, want) => panic!("{got:?}, but expected {want:?}"),
    }
}

#[track_caller]
fn ok(change: impl FnOnce(&mut GlmCfg)) {
    check(change, None);
}

#[track_caller]
fn refused(change: impl FnOnce(&mut GlmCfg), says: &str) {
    check(change, Some(&[says]));
}

/// The ridge is above 0 and finite, the confidence strictly inside (0, 1),
/// and the gate's limit and the step cap above 0, with `inf` allowed.
#[test]
fn the_ranges_of_the_numbers_are_checked_at_their_ends() {
    ok(|_| {});
    ok(|c| c.ridge = 2.0);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        refused(|c| c.ridge = bad, "ridge must be above 0 and finite");
    }
    ok(|c| c.dispersion_confidence = 0.5);
    ok(|c| c.dispersion_confidence = 0.999);
    for bad in [0.0, 1.0, 2.0, -0.5, f64::NAN] {
        refused(
            |c| c.dispersion_confidence = bad,
            "dispersion_confidence must be strictly between",
        );
    }
    for good in [0.5, f64::INFINITY] {
        ok(|c| c.max_se = good);
        ok(|c| c.max_step = good);
    }
    for bad in [0.0, -1.0, f64::NAN] {
        refused(|c| c.max_se = bad, "max_se must be above 0");
        refused(|c| c.max_step = bad, "max_step must be above 0");
    }
}

/// `emit_se_eta` and the probability's gate need the gate in use, and the
/// latter the binomial family's logit link.
#[test]
fn the_gates_own_settings_need_the_gate() {
    let gated = |c: &mut GlmCfg| c.standardize = Some(true);
    ok(gated);
    ok(|c| {
        gated(c);
        c.emit_se_eta = true;
    });
    refused(
        |c| c.emit_se_eta = true,
        "log, logit, probit or cloglog link",
    );
    for link in [GlmLink::Probit, GlmLink::CLogLog] {
        ok(|c| {
            gated(c);
            c.family = GlmFamily::Binomial;
            c.link = link;
            c.emit_se_eta = true;
        });
    }
    let probability = |c: &mut GlmCfg| {
        c.family = GlmFamily::Binomial;
        c.link = GlmLink::Logit;
        c.se_gate = GlmSeGate::Probability;
    };
    ok(|c| {
        gated(c);
        probability(c);
    });
    refused(probability, "Set those, or leave se_gate out");
    refused(
        |c| {
            gated(c);
            c.se_gate = GlmSeGate::Probability;
        },
        "worked out for the binomial family",
    );
}

/// A span is finite and above 0, and is not beside a count of rows.
#[test]
fn a_refit_span_is_a_positive_clock_and_the_only_refit() {
    ok(|c| c.refit_clock = Some(10.0));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        refused(|c| c.refit_clock = Some(bad), "refit_span must be a finite");
    }
    refused(
        |c| {
            c.refit_clock = Some(10.0);
            c.refit_rows = 5;
        },
        "two refits of the first rows",
    );
    ok(|c| c.refit_rows = 5);
}

/// The adaptive refit stands alone, and needs room for one row a coefficient
/// (4 here) in each target's share of the cap.
#[test]
fn the_adaptive_refit_needs_its_rows() {
    let adaptive = |c: &mut GlmCfg| c.adaptive_refit = true;
    ok(adaptive);
    refused(
        |c| {
            adaptive(c);
            c.refit_rows = 5;
        },
        "cannot be combined",
    );
    refused(
        |c| {
            adaptive(c);
            c.refit_clock = Some(10.0);
        },
        "cannot be combined",
    );
    // 8 bytes, 2 targets and 5 numbers a row: 4 rows is 320 bytes.
    ok(|c| {
        adaptive(c);
        c.max_state_bytes = Some(320);
    });
    refused(
        |c| {
            adaptive(c);
            c.max_state_bytes = Some(319);
        },
        "needs room for at least 4 rows per target",
    );
    // With no target the refusal is the dimensions', not the rows'.
    let c = with(|c| {
        adaptive(c);
        c.n_targets = 0;
        c.max_state_bytes = Some(1);
    });
    let why = c.validate().unwrap_err();
    assert!(!why.contains("needs room for at least"), "{why}");
}

/// A link undefined at 0 needs a refit and an intercept, and the refusal says
/// where its mean is valid: `0 < η < 1` for the binomial's identity, `η`
/// above 0 otherwise.
#[test]
fn a_link_undefined_at_zero_needs_a_refit_and_an_intercept() {
    let identity = |c: &mut GlmCfg| c.link = GlmLink::Identity;
    let binomial = |c: &mut GlmCfg| {
        c.family = GlmFamily::Binomial;
        c.link = GlmLink::Identity;
    };
    ok(|c| c.fit_intercept = false);
    ok(|c| {
        identity(c);
        c.refit_rows = 5;
    });
    check(
        identity,
        Some(&[
            "link needs a refit",
            "no refit runs",
            "only where η is above 0",
        ]),
    );
    check(
        |c| {
            identity(c);
            c.refit_rows = 5;
            c.fit_intercept = false;
        },
        Some(&["link needs a refit", "fit_intercept is off"]),
    );
    check(binomial, Some(&["only where 0 < η < 1"]));
    // The poisson's sqrt link is undefined at 0 too, and is not the binomial.
    check(
        |c| c.link = GlmLink::Sqrt,
        Some(&["only where η is above 0"]),
    );
}

/// A cadence caps its rows at 1 or more, and needs a link defined at 0.
#[test]
fn a_cadence_needs_a_row_and_a_link_defined_at_zero() {
    ok(|c| c.max_rows_between_solves = Some(1));
    refused(
        |c| c.max_rows_between_solves = Some(0),
        "max_rows_between_solves must be at least 1",
    );
    ok(|c| c.solve_every = Some(5.0));
    refused(
        |c| {
            c.link = GlmLink::Identity;
            c.refit_rows = 5;
            c.solve_every = Some(5.0);
        },
        "solve_every holds the coefficients",
    );
    // At 0 the fit is stepped on every row, so no link is refused.
    ok(|c| {
        c.link = GlmLink::Identity;
        c.refit_rows = 5;
        c.solve_every = Some(0.0);
    });
}
