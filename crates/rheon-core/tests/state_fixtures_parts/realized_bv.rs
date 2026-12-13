//! `realized`'s pre-schema-74 bipower-variation pin (review 2026-12-11,
//! VOL-03 / FABLE-B F6): a part of `state_fixtures.rs`, kept apart to hold
//! that file under the repository's size cap.
//!
//! From schema 74 `realized` multiplies bipower variation by `NW / PW` in
//! both `bv` and `bns`. A kept state of schema 73 or earlier omitted that
//! factor: `Realized::restore` sets `unscaled_bv = true`, so every kept
//! `realized*` fixture continues to the bit (zero rule-5 exception), saves
//! bytes that load back the same (tier (a)), and matches the current schema-74
//! fixture's bytes modulo the `"unscaled_bv": true` mark.
use super::*;

/// The kept cases that hold a `realized` saved at schema 73 or earlier.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 73 && name.starts_with("realized")
}

/// `v` with every map entry under `unscaled_bv` taken out, at any depth.
fn without_unscaled_bv(v: &rmpv::Value) -> rmpv::Value {
    use rmpv::Value;
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("unscaled_bv"))
                .map(|(k, x)| (k.clone(), without_unscaled_bv(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(without_unscaled_bv).collect()),
        _ => v.clone(),
    }
}

/// Tier (a) for a [`kept`] `realized` state: saves bytes that load back the
/// same, carries `"unscaled_bv": true` where the current fixture omits it,
/// and matches the current fixture's bytes everywhere else.
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    assert_eq!(
        without_unscaled_bv(&decode(saved)),
        without_unscaled_bv(&decode(current)),
        "{what}: converted, but for `unscaled_bv`"
    );
}
