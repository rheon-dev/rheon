//! `tobit`'s sums about references (PLAN 1170; rule 5's
//! hundred-and-nineteenth exception, the user's, 2026-12-30): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap.
//!
//! A state of schema 77 or earlier holds its sums about 0. It loads as it is,
//! and a target whose sums pass a test moves them about references at its
//! next learned row: the same fit, its last bits rounded otherwise. Two kept
//! cases pass one. `tobit`'s features leave under 1/257 of each target, so
//! both take a line. `tobit_gap`'s start took a level from its first rows and
//! gave it up, so the current file's sums were formed in another order; the
//! kept file holds none.
//!
//! What is held: tier (a) in full. The state loaded is the kept file but for
//! the schema's number, every field under the meaning it had, and it saves
//! bytes that load back the same, at the load and after the rows. No number
//! is null in one and not in the other, and the weights are the frozen ones
//! to the bit. `tobit_gap` goes on to the bit, and `tobit` within [`BOUND`].
use super::*;
use crate::cases::Run;

/// How far a number of `tobit` may part from its frozen one: a mean or a
/// spread in its target's `sigma`, a probability or a standardized residual
/// as it is. The worst is 1.61e-12, a standardized residual's (macOS arm64,
/// 2026-12-30); a prediction moves by at most 6.7e-14.
const BOUND: f64 = 1.7e-12;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 76 | 77) && matches!(name, "tobit" | "tobit_gap")
}

fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).unwrap()
}

/// `v` with the schema's number taken out.
fn unnumbered(mut v: rmpv::Value) -> rmpv::Value {
    if let rmpv::Value::Map(m) = &mut v {
        m.retain(|(k, _)| k.as_str() != Some("schema_version"));
    }
    v
}

fn saves_the_same(case: &Case, m: &dyn Run, what: &str) -> Vec<u8> {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    saved
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, current: &Fixture, what: &str) {
    let saved = saves_the_same(case, m.as_ref(), what);
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    assert_eq!(
        unnumbered(decode(&saved)),
        unnumbered(decode(&f.bytes())),
        "{what}: loaded as it was saved"
    );
    let bound = if f.name == "tobit" { BOUND } else { 0.0 };
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        let what = format!("{what}, row {i} after the save");
        let t = want.pred.len();
        assert!(agree(got.n_eff, want.n_eff, tol), "{what}: n_eff");
        assert_eq!((got.pred.len(), got.extra.len()), (t, 4 * t), "{what}");
        // The latent means, the probabilities, the spreads and the
        // standardized residuals, a number a target.
        for (j, sigma) in want.extra[2 * t..3 * t].iter().enumerate() {
            let pairs = [
                (got.pred[j], want.pred[j], *sigma),
                (got.extra[j], want.extra[j], *sigma),
                (got.extra[t + j], want.extra[t + j], 1.0),
                (got.extra[2 * t + j], *sigma, *sigma),
                (got.extra[3 * t + j], want.extra[3 * t + j], 1.0),
            ];
            for (n, (g, w, unit)) in pairs.into_iter().enumerate() {
                assert_eq!(g.is_nan(), w.is_nan(), "{what}, target {j}, number {n}");
                assert!(
                    w.is_nan() || (g - w).abs() <= bound * unit + tol * (1.0 + w.abs()),
                    "{what}, target {j}, number {n}: {g:e} against {w:e}"
                );
            }
        }
    }
    saves_the_same(case, m.as_ref(), what);
}
