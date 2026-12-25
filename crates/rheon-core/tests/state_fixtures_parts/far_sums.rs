//! Kept `v72/` states whose fourth moments had already left the doubles in
//! 2.1.0's own build (PLAN 797; rule 5's eighty-third exception, the user's,
//! 2026-12-18).
//!
//! `ew_cov_lw_far` and `pca_far` are 2.1.0's own files of a case saved five
//! rows after a value at the input bound. 2.1.0 kept the fourth moments as
//! plain sums, so that value's fourth power had already overflowed when the
//! state was saved: Ledoit and Wolf's `shrink.fourth.f` is infinite (its
//! `t` at `1e298`), and `pca`'s `fourth` is held at the largest double, its
//! clamp. Today's build keeps those sums at a power of two (`s`,
//! `fourth_scale`; PLAN 646 and 680), so it reaches finite sums from the same
//! rows; from 2.1.0's own the information is not in the state, and no loader
//! can give the current bytes. Each state loads as it was, and goes on as
//! 2.1.0 did: `ew_cov`'s first learned row finds `f` not finite and restarts
//! the fourth moments at a power `s > 0` (its intensity reads 0, 2.1.0's own
//! reading, until the far row decays out of `C`). `pca`'s clamped moments are
//! below their variances squared, so they start again on load, and which
//! fields are null follows another rule since PLAN 907: [`pca_gap`] holds
//! `pca_far`'s load and continuation, and asks [`pca_far`] here for its
//! guard and its converted fields.
//!
//! What is held for `ew_cov_lw_far`: the state re-saves bytes that load back the same (tier
//! (a)) and is not the current fixture's; its continuation is the frozen one
//! to the bit (tier (b), unrelaxed). The converted state is the current
//! fixture's but for the fields that read the overflowed sums: `ew_cov`'s
//! `fourth` and the last refresh's decomposition of the shrunk matrix
//! (`eig`, `loadings`: 2.1.0 read an intensity of 0 from its non-finite
//! sums, the definition 1); `pca`'s `fourth` and `fourth_scale`, and its
//! components below the far one's rounding (`vals[j]` under `ε vals[0]`,
//! which 681's Jacobi rows give other values), the rest of `rows` and `vals`
//! within 4 ulps. Two guards keep the relaxation from hiding a loader's
//! fault: the kept sums must be the overflowed ones (`ew_cov`'s `f` not
//! finite, every `pca` `fourth[j]` the largest double), so a finite state can
//! never use it, and `ew_cov`'s restart must have run by the continuation's
//! end (`f` finite, `s > 0`).

use super::*;
use crate::cases::Run;

/// How far `pca`'s compared rows and values may part from the current
/// fixture's: 681's Jacobi rows moved them by 1 ulp at most here.
const ULPS: u64 = 4;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "ew_cov_lw_far"
}

/// The distance in units in the last place between two finite doubles.
fn ulps(a: f64, b: f64) -> u64 {
    let key = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).unwrap()
}

fn encode(v: &rmpv::Value) -> Vec<u8> {
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, v).unwrap();
    out
}

pub(super) fn floats(v: &rmpv::Value, path: &[&str], what: &str) -> Vec<f64> {
    at(v, path)
        .and_then(rmpv::Value::as_array)
        .unwrap_or_else(|| panic!("{what}: no {path:?}"))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// `ew_cov`'s Ledoit-Wolf fourth moment, its `f` and its power `s`.
fn fourth(v: &rmpv::Value) -> (f64, Option<i64>) {
    let f = at(v, &["model", "EwCovModel", "shrink", "fourth", "f"])
        .and_then(rmpv::Value::as_f64)
        .expect("a Ledoit-Wolf fourth moment");
    let s = at(v, &["model", "EwCovModel", "shrink", "fourth", "s"]).and_then(rmpv::Value::as_i64);
    (f, s)
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let kept = decode(&f.bytes());
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");
    let (ours, theirs) = (decode(&saved), decode(&current.bytes()));
    // The reason for the exemption: 2.1.0's fourth moment overflowed.
    assert!(
        !fourth(&kept).0.is_finite(),
        "{what}: a finite kept fourth moment"
    );
    if same_writer {
        let keys = ["fourth", "eig", "loadings"];
        assert!(
            encode(&kept_as_stored(&ours, &theirs, &keys)) == encode(&theirs),
            "{what}: converted, but for {keys:?}"
        );
    }
    let tol = if f.writer == writer() { 0.0 } else { TOL };
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        same_out(
            &format!("{what}, row {i} after the save"),
            &got,
            &frozen,
            tol,
        );
    }
    // The restart ran: the fourth moments are finite at a power above 0.
    let (f4, s) = fourth(&decode(&named(&m.state())));
    assert!(
        f4.is_finite() && s.is_some_and(|s| s > 0),
        "{what}: after the continuation f = {f4:e}, s = {s:?}"
    );
}

/// 2.1.0's `pca_far`, for [`pca_gap`]: every kept moment is at the largest
/// double, and the state converted is the current fixture's by
/// [`pca_converted`].
pub(super) fn pca_far(
    kept: &rmpv::Value,
    ours: &rmpv::Value,
    theirs: &rmpv::Value,
    same_writer: bool,
    what: &str,
) {
    let model = ["model", "StreamPca"];
    assert!(
        floats(kept, &["model", "StreamPca", "fourth"], what)
            .iter()
            .all(|&x| x == f64::MAX),
        "{what}: a kept fourth moment not at the largest double"
    );
    if same_writer {
        pca_converted(ours, theirs, &model, what);
    }
}

/// `pca_far` converted: the current fixture's on every field but the fourth
/// moments and the components below the far one's rounding.
fn pca_converted(ours: &rmpv::Value, theirs: &rmpv::Value, model: &[&str], what: &str) {
    let without = |v: &rmpv::Value| -> Vec<(rmpv::Value, rmpv::Value)> {
        at(v, model)
            .and_then(rmpv::Value::as_map)
            .unwrap_or_else(|| panic!("{what}: no pca"))
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), Some("fourth" | "fourth_scale")))
            .cloned()
            .collect()
    };
    let (a, b) = (without(ours), without(theirs));
    let keys =
        |m: &[(rmpv::Value, rmpv::Value)]| m.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
    assert_eq!(keys(&a), keys(&b), "{what}: another layout");
    for ((k, va), (_, vb)) in a.iter().zip(&b) {
        if !matches!(k.as_str(), Some("rows" | "vals")) {
            assert_eq!(va, vb, "{what}: {k}");
        }
    }
    let field = |v: &rmpv::Value, key: &str| {
        let mut path = model.to_vec();
        path.push(key);
        floats(v, &path, what)
    };
    let top = |v: &rmpv::Value| {
        v.as_map()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.as_str() != Some("model"))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(top(ours), top(theirs), "{what}: the envelope");
    let (va, vb) = (field(ours, "vals"), field(theirs, "vals"));
    let (ra, rb) = (field(ours, "rows"), field(theirs, "rows"));
    assert_eq!(va.len(), vb.len(), "{what}: vals");
    assert_eq!(ra.len(), rb.len(), "{what}: rows");
    let k = ra.len() / va.len();
    let floor = f64::EPSILON * vb[0];
    let mut compared = 0;
    for j in 0..va.len() {
        if va[j] < floor && vb[j] < floor {
            continue;
        }
        compared += 1;
        assert!(
            ulps(va[j], vb[j]) <= ULPS,
            "{what}: vals[{j}] {:e} against {:e}",
            va[j],
            vb[j]
        );
        for c in j * k..(j + 1) * k {
            assert!(
                ulps(ra[c], rb[c]) <= ULPS,
                "{what}: rows[{c}] {:e} against {:e}",
                ra[c],
                rb[c]
            );
        }
    }
    assert!(compared > 0, "{what}: no component compared");
}
