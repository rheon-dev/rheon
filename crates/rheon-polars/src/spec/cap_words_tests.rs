//! How a cap's share is worded under a refusal, and where the raise it asks
//! for is named.

use super::{CapShare, Spec};
use rheon_core::cap_words::{MARK, share_scope};

/// A spec with `emit_conformal_p` on a clock window over `half_lives` model
/// instances of `ridges` ridges each, holding a `max_state_bytes` of `cap`.
fn conformal_spec(half_lives: usize, ridges: usize, cap: u64) -> Spec {
    let list = |n: usize, base: f64| {
        (0..n)
            .map(|i| format!("{}", base + i as f64))
            .collect::<Vec<_>>()
            .join(", ")
    };
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": [{}]}}, "targets": ["y"],
            "features": ["x0", "x1"], "clock": "t", "gap_cap": 1e9, "half_life": [{}],
            "emit_conformal_p": true, "conformal_p_window_size": 10.0,
            "max_state_bytes": {cap}, "lam": null}}"#,
        list(ridges, 1.5),
        list(half_lives, 10.5)
    ))
    .unwrap()
}

fn problems(s: &Spec) -> Vec<String> {
    let mut no = rheon_core::Refusals::new();
    s.validate_conformal_and_caps(&mut no);
    no.problems().to_vec()
}

#[test]
fn a_line_is_reworded_under_a_share_only_where_it_names_the_share() {
    let share = CapShare {
        words: "max_state_bytes of 100, shared by 2 parts".into(),
        _scope: share_scope(50, 2, 0),
    };
    // A line with no phrase of the share's is as it was written.
    assert_eq!(share.finish("a plain line."), "a plain line.");
    // A marked line ends with the account of the share, the mark gone.
    assert_eq!(
        share.finish(&format!("past {MARK}its share of 50 bytes.")),
        "past its share of 50 bytes (max_state_bytes of 100, shared by 2 parts)."
    );
    // Unless it says so already.
    let said = format!("{MARK}max_state_bytes of 100, shared by 2 parts is held.");
    assert_eq!(
        share.finish(&said),
        "max_state_bytes of 100, shared by 2 parts is held."
    );
    // Each line of several on its own.
    assert_eq!(
        share.finish(&format!("first.\n{MARK}second.\nthird.")),
        "first.\nsecond (max_state_bytes of 100, shared by 2 parts).\nthird."
    );
}

#[test]
fn a_raise_is_named_only_where_it_is_within_the_ceiling() {
    let said = |s: &Spec| {
        problems(s)
            .into_iter()
            .find(|p| p.contains("fixed bytes a group"))
            .unwrap_or_else(|| panic!("no fixed-bytes refusal: {:?}", problems(s)))
    };
    // Two instances, each ring's 64 fixed bytes past the share of a cap of
    // 100: the group's fixed bytes are a few hundred, a raise within the
    // ceiling, which the refusal names.
    let small = said(&conformal_spec(2, 1, 100));
    assert!(small.contains("grid points, or "), "{small}");
    assert!(small.contains("max_state_bytes"), "{small}");
    // Past 2^20 rings the fixed bytes pass the 64 MiB ceiling: no raise
    // is a remedy, and none is named.
    let need = (rheon_core::STATE_BYTES_CEILING / rheon_core::CONFORMAL_P_FIXED_BYTES) as usize + 1;
    let (hl, ridges) = (1 << 10, need / (1 << 10) + 1);
    let spec = conformal_spec(hl, ridges, rheon_core::STATE_BYTES_CEILING);
    assert!(spec.conformal_p_ring_count() >= need as u64);
    let big = said(&spec);
    assert!(!big.contains("grid points, or "), "{big}");
    assert!(
        big.contains("Give fewer targets, half-lives or grid points"),
        "{big}"
    );
}
