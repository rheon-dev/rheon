//! Tests only: the one decoding of a state, compiled once.
//!
//! Why this crate exists. `rmp_serde::from_slice::<State>` is generic over
//! the deserializer, so `State`'s derived `Deserialize` -- one visitor per
//! field of every model's state, every model in the crate -- is compiled
//! anew in every crate that calls it. `rheon-core` itself links no msgpack
//! codec, so each of its integration-test binaries that decoded a state
//! compiled the whole tree again: 53 s of a 57 s build for a test of one
//! line, nine binaries, about 700 s of the 2,030 s the workspace's own
//! test units took to compile (`cargo build --timings`, test-opt profile,
//! macOS arm64, 2026-12-11). Here it is compiled once, and each test
//! binary calls it.
//!
//! The decoding is `rmp_serde::from_slice`'s, unchanged: a test that held a
//! state to its bytes holds it to the same bytes.

use rheon_core::State;

/// A state file's bytes decoded, as `rmp_serde::from_slice::<State>`
/// decodes them.
///
/// # Errors
///
/// The decoder's own error: bytes that are not msgpack, or not a `State`.
pub fn decode_state(bytes: &[u8]) -> Result<State, rmp_serde::decode::Error> {
    rmp_serde::from_slice(bytes)
}
