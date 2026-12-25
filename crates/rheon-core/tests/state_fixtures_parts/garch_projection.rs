//! `garch`'s projection onto its limits (rule 5's hundred-and-fourteenth
//! exception, the user's, 2026-12-25): a part of `state_fixtures.rs`, kept
//! apart to hold that file under the repository's size cap.
//!
//! A step that would leave the limits goes to the nearest point inside them.
//! The solve that finds it where the sweeps do not settle could return
//! another point, and in two cases it did, by up to `4.7e-8` of a
//! coefficient. A kept state holds the fit it was saved with, so it saves
//! that fit's coefficients and not the current fixture's.
use super::*;

/// The four kept files whose fit took a step the old solve read otherwise.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 75) && matches!(name, "garch_started" | "garch_skewt")
}

/// `v` with every map entry under `theta`, the fit's coefficients, taken
/// out, at any depth.
fn without_theta(v: &rmpv::Value) -> rmpv::Value {
    use rmpv::Value;
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| k.as_str() != Some("theta"))
                .map(|(k, x)| (k.clone(), without_theta(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(without_theta).collect()),
        _ => v.clone(),
    }
}

/// Tier (a) for a [`kept`] state, and the rest of its bytes: it saves bytes
/// that load back the same, and they are the current fixture's but for
/// `theta`.
pub(super) fn tier_a(case: &Case, saved: &[u8], current: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current, "{what}: now converts exactly");
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    assert_eq!(
        without_theta(&decode(saved)),
        without_theta(&decode(current)),
        "{what}: converted, but for `theta`"
    );
}
