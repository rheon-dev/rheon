//! The kept bank fixtures whose `emit_breaks` sums go on under the
//! studentized residual read through Student's t and `cusum_sq` over the
//! shrunk scale-free kurtosis (PLAN 596; rule 5's sixty-second exception,
//! the user's, 2026-12-11).

use super::*;

/// The kept sets' `bank_diagnosed`, of schema 61 to 72: both its specs,
/// `diagnosed` and `quantiled`, keep `emit_breaks` sums of the old ratio
/// `v / s`. From schema 73 a row's `z` is `Phi^-1(F_nu(v / s))`, `nu` the
/// spread's Kish size, and `cusum_sq` divides by `beta* - 1`, which reads
/// a slow second moment of `z` a kept state has none of. It loads with
/// that moment seeded at the fourth moment's weight (so `b2` starts at the
/// saved `m4`) and nothing restarts: the sums keep the old terms, which
/// fade at the breaks' memory, and take the new `z` from the next row. So
/// the state it saves is not the current fixture's, and it is held to
/// tier (a): it saves bytes that load back the same.
pub(crate) fn kept(schema: u32, name: &str) -> bool {
    (61..=72).contains(&schema) && name == "bank_diagnosed"
}

/// What a [`kept`] bank's continuation may part from its frozen one by,
/// with no bound: `studentized_*`, `cusum_*` (and so `cusum_sq_*`) on every
/// row, and `break_wald_*`, which reads `z` through the long-run factor
/// under the specs' horizon. Their nulls stay where they were, and every
/// other field goes on as before. In the kept sets `studentized` moved by
/// up to 5.5%, `cusum` by up to 0.58, `cusum_sq` by up to 0.56 and
/// `break_wald` by up to 12.7 times, on the one row where the long-run
/// factor's null estimate crossed 0 (measured 2026-12-11, macOS arm64).
pub(crate) const WITHIN: &[Within] = &[
    (
        "diagnosed",
        &["studentized_", "cusum_", "break_wald_"],
        f64::INFINITY,
    ),
    (
        "quantiled",
        &["studentized_", "cusum_", "break_wald_"],
        f64::INFINITY,
    ),
];

/// How many breaks slots in `v` keep the slow second moment `z2s`.
fn slow_seconds(v: &rmpv::Value) -> usize {
    match v {
        rmpv::Value::Map(m) => m
            .iter()
            .map(|(k, x)| usize::from(k.as_str() == Some("z2s")) + slow_seconds(x))
            .sum(),
        rmpv::Value::Array(a) => a.iter().map(slow_seconds).sum(),
        _ => 0,
    }
}

/// Tier (a) for a [`kept`] state: `again`, the state this build saves on
/// loading the kept one, is not the current fixture's and saves bytes that
/// load back the same. It holds no slow second moment, where the current
/// fixture holds one in each breaks slot: an absent one reads as the fourth
/// moment's weight, the seed, and is written from the next scored row.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: the state converts to the current bytes exactly: take it out of pit_seeded"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(again), decode(&unhex(current.state)));
    let want = slow_seconds(&theirs);
    assert!(want > 0, "{what}: the current fixture keeps no z2s");
    assert_eq!(slow_seconds(&ours), 0, "{what}: a z2s before a scored row");
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}
