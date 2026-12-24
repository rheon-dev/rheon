//! What the forest's shared settings are refused for, the subspace size they
//! resolve to, the names of the aggregation rules and the detectors' byte
//! reserve.

use super::*;

fn why(adwin: f64, warning: f64) -> Result<(), String> {
    ArfRegressorCfg {
        adwin_delta: Some(adwin),
        warning_delta: Some(warning),
        ..Default::default()
    }
    .validate()
}

#[test]
fn a_confidence_of_one_is_refused_for_itself_alone() {
    why(0.001, 0.999).unwrap();
    let e = why(0.001, 1.0).unwrap_err();
    assert!(e.contains("warning_delta must be"), "{e}");
    // A drift confidence of 1 is past its own range; that warnings would
    // fire after it is not a second fault.
    let e = why(1.0, 0.5).unwrap_err();
    assert!(e.contains("adwin_delta must be"), "{e}");
    assert!(!e.contains("at least adwin_delta"), "{e}");
    let e = why(0.5, 0.25).unwrap_err();
    assert!(e.contains("at least adwin_delta"), "{e}");
}

#[test]
fn a_confidence_of_zero_is_refused_for_itself_alone() {
    let e = why(0.0, 0.5).unwrap_err();
    assert!(e.contains("adwin_delta must be"), "{e}");
    let e = why(0.5, 0.0).unwrap_err();
    assert!(e.contains("warning_delta must be"), "{e}");
    assert!(!e.contains("at least adwin_delta"), "{e}");
}

#[test]
fn equal_confidences_are_taken() {
    why(0.01, 0.01).unwrap();
}

/// A window no scan could cut is refused while either detector is on, and
/// not once both are off.
#[test]
fn a_window_below_the_least_width_is_refused_where_a_detector_is_on() {
    let cfg = |adwin: Option<f64>, warning: Option<f64>, width: u64| {
        ArfRegressorCfg {
            adwin_delta: adwin,
            warning_delta: warning,
            adwin_max_width: width,
            ..Default::default()
        }
        .validate()
    };
    let (d, w) = (Some(0.001), Some(0.01));
    for (adwin, warning) in [(d, w), (d, None), (None, w)] {
        cfg(adwin, warning, MIN_ARF_ADWIN_MAX_WIDTH).unwrap();
        for width in [16, MIN_ARF_ADWIN_MAX_WIDTH - 1] {
            let e = cfg(adwin, warning, width).unwrap_err();
            assert!(
                e.contains("adwin_max_width must be"),
                "{adwin:?} {warning:?}: {e}"
            );
        }
    }
    cfg(None, None, 16).unwrap();
}

#[test]
fn a_fraction_of_the_features_is_that_many_rounded() {
    use ArfMaxFeatures::Fraction;
    assert_eq!(Fraction(0.3).resolve(10), 3);
    assert_eq!(Fraction(0.5).resolve(4), 2);
    assert_eq!(Fraction(0.25).resolve(20), 5);
}

fn refusal(max_features: ArfMaxFeatures, n_features: usize) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    max_features.validate("arf", n_features, &mut no);
    no.finish()
}

#[test]
fn a_count_of_features_is_refused_outside_one_to_the_feature_count() {
    use ArfMaxFeatures::Count;
    let e = refusal(Count(0), 10).unwrap_err();
    assert!(e.contains("at least 1"), "{e}");
    for m in [1, 5, 10] {
        refusal(Count(m), 10).unwrap();
    }
    let e = refusal(Count(11), 10).unwrap_err();
    assert!(e.contains("at most 10"), "{e}");
    // With no feature the count is not held to one: the lack of features is
    // what is refused.
    refusal(Count(3), 0).unwrap();
}

#[test]
fn a_fraction_outside_zero_to_one_is_refused() {
    use ArfMaxFeatures::Fraction;
    for f in [0.001, 0.5, 1.0] {
        refusal(Fraction(f), 10).unwrap();
    }
    for f in [0.0, -0.5, -1.0, 1.0001, 2.0, f64::INFINITY, f64::NAN] {
        let e = refusal(Fraction(f), 10).unwrap_err();
        assert!(e.contains("fraction must be"), "{f}: {e}");
    }
}

#[test]
fn an_aggregation_rule_is_named_as_it_is_parsed() {
    for (rule, name) in [
        (ArfAggregation::Median, "median"),
        (ArfAggregation::Mean, "mean"),
    ] {
        assert_eq!(rule.name(), name);
        assert_eq!(ArfAggregation::parse(name), Ok(rule));
    }
    assert!(ArfAggregation::parse("mode").is_err());
}

/// The reserve of a detector of 2,048 rows and `M = 5`: at most nine levels
/// (the ninth opens at `5 * 2^8 - 4 = 1276` rows, a tenth at 2,556), each of
/// `M + 1` buckets of two numbers and a count, and thirteen numbers of
/// settings; with extents each bucket holds two more numbers.
#[test]
fn a_detector_reserves_its_levels_worst_case() {
    assert_eq!(arf_adwin_bytes(2048, false), 9 * (6 * 16 + 8) + 13 * 8);
    assert_eq!(arf_adwin_bytes(2048, true), 9 * (6 * 32 + 16) + 13 * 8);
}

/// A cut that leaves the window's mean where it was is no rise. In this
/// stream of errors, at `delta = 0.999` and a window of 128 rows, the last
/// row cuts and the mean of the newer part is the whole window's mean before
/// it, 2/3 to the bit.
#[test]
fn a_cut_that_leaves_the_mean_where_it_was_is_no_rise() {
    let runs = [
        (0.0, 2),
        (1.0, 1),
        (0.0, 68),
        (1.0, 52),
        (0.0, 20),
        (1.0, 3),
        (0.0, 1),
        (1.0, 13),
    ];
    let errors: Vec<f64> = runs
        .iter()
        .flat_map(|&(e, n)| std::iter::repeat_n(e, n))
        .collect();
    let mut dd = Adwin::new(arf_adwin_cfg(0.999, 128, AdwinRange::Fixed(1.0)));
    for &e in &errors[..errors.len() - 1] {
        error_rose(&mut dd, e);
    }
    let last = errors[errors.len() - 1];
    let before = dd.estimation();
    let (changed, after) = dd.clone().update_estimated(last);
    assert!(
        changed,
        "the last row was not cut, so the test shows nothing"
    );
    assert_eq!(after, before);
    assert!(!error_rose(&mut dd, last));
}
