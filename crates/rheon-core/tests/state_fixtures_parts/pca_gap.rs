//! `pca`'s test of a gap (PLAN 907): a change of definition, held under the
//! exception to rule 5 that `docs/records/STATE-CONTINUATION.md` gives it. A
//! part of `state_fixtures.rs`, kept apart to hold that file under the
//! repository's size cap.
//!
//! 2.2.0 withheld a component's four fields until one test told its variance
//! from its neighbors'. Its variance and share are now written from the
//! first rows that can hold them, and its loadings and score where the gap
//! is past its own error, read from the fourth moments, which are stepped
//! after the directions and no longer before. So a kept state goes on to the
//! same numbers with other nulls, and saves other fourth moments than the
//! current fixture's of the same rows.
//!
//! What is held, for each of the ten files:
//!
//! * tier (a): it saves bytes that load back the same;
//! * its fourth moments load as saved, but for one below its variance
//!   squared, which no direction's can be: that one is `N l²`, Kish's size
//!   `N`;
//! * every other field is the current fixture's (2.1.0's `pca_far`, whose
//!   moments had left the doubles, by the rule of [`far_sums`]);
//! * over its frozen rows, every number that both write is the same to the
//!   bit, a component's loadings and score are written or withheld together,
//!   and no variance or share is withheld that 2.2.0 wrote.
use super::*;
use crate::cases::Run;

const CASES: &[&str] = &["pca", "pca_early", "pca_ccipca", "pca_far", "pca_oja"];

/// The columns, and the numbers a component writes: its variance, its share,
/// a loading for each column and its score.
const K: usize = 3;
const FIELDS: usize = 2 + K + 1;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 75) && CASES.contains(&name)
}

fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).unwrap()
}

/// Every map entry under `fourth` and `fourth_scale` taken out, at any
/// depth.
fn without_fourth(v: &rmpv::Value) -> rmpv::Value {
    use rmpv::Value;
    match v {
        Value::Map(m) => Value::Map(
            m.iter()
                .filter(|(k, _)| !matches!(k.as_str(), Some("fourth" | "fourth_scale")))
                .map(|(k, x)| (k.clone(), without_fourth(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(without_fourth).collect()),
        _ => v.clone(),
    }
}

/// Each kept direction's `log2(F / l²)`, `None` where it has no variance: by
/// logarithms, so a variance whose square leaves the doubles reads too.
fn over_the_square(v: &rmpv::Value, what: &str) -> Vec<Option<f64>> {
    let of = |key: &str| far_sums::floats(v, &["model", "StreamPca", key], what);
    let scale = at(v, &["model", "StreamPca", "fourth_scale"]).map_or(0, |s| s.as_i64().unwrap());
    of("vals")
        .iter()
        .zip(of("fourth"))
        .map(|(l, f)| (*l > 0.0).then(|| f.log2() + 4.0 * scale as f64 - 2.0 * l.log2()))
        .collect()
}

/// Kish's size of the state's rows, `W² / Q`.
fn kish(v: &rmpv::Value) -> f64 {
    let of = |path: &[&str]| at(v, path).and_then(rmpv::Value::as_f64).unwrap();
    let w = of(&["model", "StreamPca", "moments", "w_sum"]);
    w * w / of(&["model", "StreamPca", "q_sum"])
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    schema: u32,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    let (kept, ours) = (decode(&f.bytes()), decode(&saved));
    let (was, is) = (over_the_square(&kept, what), over_the_square(&ours, what));
    let mut restarted = 0;
    for (j, (was, is)) in was.iter().zip(&is).enumerate() {
        let (Some(was), Some(is)) = (was, is) else {
            assert_eq!(was, is, "{what}: direction {j}");
            continue;
        };
        let want = if *was < -1e-9 {
            restarted += 1;
            kish(&kept).log2()
        } else {
            *was
        };
        assert!(
            is == &want || (is - want).abs() < 1e-11,
            "{what}: direction {j} loads a moment of 2^{is} l², from 2^{was}, not 2^{want}"
        );
    }
    if schema == 72 && f.name == "pca_far" {
        far_sums::pca_far(&kept, &ours, &decode(&current.bytes()), same_writer, what);
    } else if same_writer {
        assert_eq!(
            without_fourth(&ours),
            without_fourth(&decode(&current.bytes())),
            "{what}: converted, but for the fourth moments"
        );
    }
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    // Variances and shares, then loadings and scores: written by both, by
    // this build alone and by the kept file's alone.
    let mut counts = [[0usize; 3]; 2];
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let what = format!("{what}, row {i} after the save");
        let got = m.step(row);
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}");
        assert_eq!(got.pred.len() % FIELDS, 0, "{what}");
        assert!(agree(got.n_eff, frozen.n_eff, tol), "{what}: weight_sum");
        assert_eq!(got.extra.len(), frozen.extra.len(), "{what}");
        for (g, w) in got.extra.iter().zip(&frozen.extra) {
            assert!(agree(*g, *w, tol), "{what}: {g:e} against {w:e}");
        }
        for (n, (g, w)) in got.pred.iter().zip(&frozen.pred).enumerate() {
            let kind = usize::from(n % FIELDS >= 2);
            match (g.is_nan(), w.is_nan()) {
                (false, false) => {
                    counts[kind][0] += 1;
                    assert!(
                        agree(*g, *w, tol),
                        "{what}, number {n}: {g:e} against {w:e}"
                    );
                }
                (false, true) => counts[kind][1] += 1,
                (true, false) => {
                    counts[kind][2] += 1;
                    assert!(
                        kind == 1,
                        "{what}, number {n}: a variance or share withheld"
                    );
                }
                (true, true) => {}
            }
        }
        for c in got.pred.chunks_exact(FIELDS) {
            let null = c[2].is_nan();
            assert!(c[2..].iter().all(|v| v.is_nan() == null), "{what}: {c:?}");
        }
    }
    assert!(counts[0][0] + counts[0][1] > 0, "{what}: nothing written");
    eprintln!(
        "{what}: {restarted} moments start again; variances and shares written by both, now \
         alone, before alone: {:?}; loadings and scores: {:?}",
        counts[0], counts[1]
    );
}
