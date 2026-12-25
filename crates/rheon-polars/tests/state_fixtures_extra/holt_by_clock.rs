//! The kept `bank_plan525` files: their `holt_kh` begins at a known start, and
//! its trend and level go on weighed as PLAN 908 does (rule 5's
//! hundred-and-seventh exception, the user's, 2026-12-24).
//!
//! What is held: the bank loads and saves bytes that load back the same; the
//! first row after the save is the frozen one's to the bit; `weight_sum`,
//! every null and every other spec go on to the bit; and `holt_kh`'s
//! forecasts, residuals and level and trend move by at most the bounds of
//! [`within`], each the largest move measured on macOS arm64 (2026-12-24)
//! plus about a tenth.

use super::*;

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema <= 75 && name == "bank_plan525"
}

pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: now converts exactly"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

pub(crate) fn within(schema: u32, name: &str) -> Vec<Within> {
    if !kept(schema, name) {
        return Vec::new();
    }
    vec![
        ("holt_kh", &["pred_"], 0.071),
        ("holt_kh", &["resid_"], 0.083),
        ("holt_kh", &["coef"], 0.057),
        ("holt_kh", &["forecast_h2_"], 0.074),
        ("holt_kh", &["forecast_h5_"], 0.08),
        ("holt_kh", &["forecast_sum_h2_"], 0.12),
        ("holt_kh", &["forecast_sum_h5_"], 0.17),
    ]
}
