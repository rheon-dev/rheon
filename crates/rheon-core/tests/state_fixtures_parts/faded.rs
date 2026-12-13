//! `rls`'s faded prior (review 1211, LIN-02; one of rule 5's exceptions
//! for that review, the user's, 2026-12-12): a part of `state_fixtures.rs`,
//! kept apart to hold that file under the repository's size cap.
//!
//! From schema 74 `rls` keeps `faded`, the share of its prior `δ I` the
//! decays have left (the product of every decay since the first row), so
//! its robust sandwich's bread is the matrix the fit inverts, `B + δ ∏λ I`.
//! A kept state of schema 61 to 73 has no record of the decays since its
//! first row: it loads with `faded` absent, and its sandwich reads no
//! penalty, as it did when saved. Its fit, predictions and every other field
//! go on to the bit; its bytes are the current fixture's but for `faded`.
use super::*;

/// The kept cases that hold an `rls`: every one whose name starts `rls`.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 73 && name.starts_with("rls")
}

/// `v` with every map entry under `faded` taken out, at any depth.
fn without_faded(v: &rmpv::Value) -> rmpv::Value {
    use rmpv::Value;
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("faded"))
                .map(|(k, x)| (k.clone(), without_faded(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(without_faded).collect()),
        _ => v.clone(),
    }
}

/// Tier (a) for a [`kept`] state, and the rest of its bytes: it saves bytes
/// that load back the same, which are not the current fixture's (`faded`
/// is absent where the current one holds the decays' product), and are
/// that fixture's but for `faded`.
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    assert_eq!(
        without_faded(&decode(saved)),
        without_faded(&decode(current)),
        "{what}: converted, but for `faded`"
    );
}
