use super::*;

/// A saved config leaves `max_se` out at its default and reads it back as
/// the default; any other value is written.
#[test]
fn the_default_limit_is_absent_from_the_file() {
    let written = |cfg: &OrdinalCfg| serde_json::to_value(cfg).unwrap();
    let mut cfg = OrdinalCfg::default();
    let mut value = written(&cfg);
    assert!(value.get("max_se").is_none(), "{value}");
    let back: OrdinalCfg = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(back.max_se, DEFAULT_ORDINAL_MAX_SE);
    cfg.max_se = 1.25;
    value = written(&cfg);
    assert_eq!(value["max_se"], serde_json::json!(1.25));
    let back: OrdinalCfg = serde_json::from_value(value).unwrap();
    assert_eq!(back.max_se, 1.25);
}

/// `max_se` is above 0, `inf` for none, and a NaN is refused.
#[test]
fn a_limit_that_is_not_above_zero_is_refused() {
    let at = |max_se| {
        OrdinalCfg {
            max_se,
            ..OrdinalCfg::default()
        }
        .validate()
    };
    assert_eq!(at(f64::INFINITY), Ok(()));
    assert_eq!(at(1e-300), Ok(()));
    for bad in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
        assert!(at(bad).unwrap_err().contains("max_se"), "{bad}");
    }
}

/// The cap holds the first try's rows, `max(2m, 16)` for `m` parameters,
/// and the rows the frozen sums' `m (m + 3) / 2` numbers stand for: at the
/// boundary it is taken, and a byte under it is refused by name.
#[test]
fn the_room_holds_the_first_try_and_the_frozen_sums() {
    for (k, classes, offset) in [(1, 2, false), (3, 4, false), (9, 3, true), (20, 5, false)] {
        let m = k + classes - 1;
        let wd = k + 3 + usize::from(offset);
        let numbers = m * (m + 3) / 2;
        let rows = (2 * m).max(16) + numbers.div_ceil(wd);
        let need = 8 * (wd * rows) as u64;
        let cfg = |cap| OrdinalCfg {
            n_features: k,
            n_classes: classes,
            offset,
            max_state_bytes: Some(cap),
            ..OrdinalCfg::default()
        };
        // The room is the cap's whole rows, 8 bytes a number.
        assert_eq!(cfg(need).room_rows(), rows as u32, "{k} {classes}");
        assert_eq!(cfg(need - 1).room_rows(), rows as u32 - 1, "{k} {classes}");
        let at = |cap| cfg(cap).validate();
        assert_eq!(at(need), Ok(()), "{k} {classes}");
        let err = at(need - 1).unwrap_err();
        assert!(
            err.contains(&format!("the {numbers} numbers"))
                && err.contains(&format!("{need} bytes")),
            "{k} {classes}: {err}"
        );
    }
}
