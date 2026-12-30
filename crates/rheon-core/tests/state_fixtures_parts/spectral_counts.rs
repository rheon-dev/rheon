//! `spectral`'s count of its sums' roundings (PLAN 800, within schema 76, rule
//! 5's eighty-eighth exception, the user's, 2026-12-18: "Yes both").
//!
//! Under Lomb-Scargle with `detrend` and no window each target keeps `G =
//! λ G + A` a learned row, and the tests of its level read `2G/A` where
//! they read Kish's rows `A²/Q`. A state saved before has no `G`, and what
//! it holds says nothing more of the roundings its sums took than its `A`
//! and `Q`: it loads with `G = A (n + 1)/2`, `n = A²/Q` Kish's rows, so that
//! `2G/A` is `n + 1`, the count at weights of one size, and counts each row
//! from the load. The kept `v72/spectral_ls`,
//! `v75/spectral_ls` and `v75/spectral_ls_level` therefore save the current
//! fixture's bytes of the same case but for `counts` (the current one
//! counted from the stream's first row), which is held to be `A (n + 1)/2`
//! of the kept sums; every other field is the current fixture's, and the
//! state goes on to the bit of its frozen continuation on the writer's
//! platform (within the fixtures' tolerance on another), every read and
//! `weight_sum` (the counts move no decision on these rows).
//! `v72/spectral_ls_level` is 2.1.0's file at a level, held by the
//! eighty-sixth ([`super::spectral_level_kept`]), which reads it against
//! the current fixture's continuation.

use super::*;
use crate::cases::Run;

pub(super) fn kept(schema: u32, name: &str) -> bool {
    matches!(
        (schema, name),
        (72 | 75, "spectral_ls") | (75, "spectral_ls_level")
    )
}

fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).unwrap()
}

/// A target's `A` and `Q` in a decoded state, a list of its sums.
fn sums_aq(v: &rmpv::Value) -> Vec<(f64, f64)> {
    at(v, &["model", "Spectral", "sums"])
        .and_then(rmpv::Value::as_array)
        .expect("the sums")
        .iter()
        .map(|s| {
            let get = |k: &str| at(s, &[k]).and_then(rmpv::Value::as_f64).expect(k);
            (get("a"), get("q"))
        })
        .collect()
}

fn counts(v: &rmpv::Value) -> Option<Vec<f64>> {
    at(v, &["model", "Spectral", "counts"]).map(|c| {
        c.as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    })
}

/// `v` without the model's `counts`.
fn without_counts(mut v: rmpv::Value) -> rmpv::Value {
    fn field<'a>(v: &'a mut rmpv::Value, key: &str) -> Option<&'a mut rmpv::Value> {
        match v {
            rmpv::Value::Map(m) => m
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v),
            _ => None,
        }
    }
    if let Some(rmpv::Value::Map(model)) = field(&mut v, "model").and_then(|m| field(m, "Spectral"))
    {
        model.retain(|(k, _)| k.as_str() != Some("counts"));
    }
    v
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let (kept, now) = (decode(&f.bytes()), decode(&saved));
    assert!(counts(&kept).is_none(), "{what}: a kept state with counts");
    let want: Vec<f64> = sums_aq(&kept)
        .iter()
        .map(|&(a, q)| {
            if a > 0.0 {
                let n = a * a / q;
                let n = if n.is_finite() && n >= 1.0 { n } else { 1.0 };
                0.5 * a * (n + 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let got = counts(&now).unwrap_or_else(|| panic!("{what}: no counts"));
    assert_eq!(
        got.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
        "{what}: {got:?}, Kish's rows' {want:?}"
    );
    if same_writer {
        let cur = decode(&current.bytes());
        assert!(
            counts(&cur) != Some(got),
            "{what}: the current fixture's counts"
        );
        assert_eq!(
            without_counts(now),
            without_counts(cur),
            "{what}: the current bytes but for the counts"
        );
    }
    // To the bit only on the platform that wrote both fixtures: the
    // continuation's last bits are its math library's.
    let tol = if same_writer && f.writer == writer() {
        0.0
    } else {
        TOL
    };
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let out = m.step(row);
        assert!(
            agree(out.n_eff, frozen.n_eff, tol),
            "{what}, row {i}: weight_sum"
        );
        assert_eq!(out.pred.len(), frozen.pred.len(), "{what}, row {i}");
        for (j, (g, w)) in out.pred.iter().zip(&frozen.pred).enumerate() {
            assert!(
                agree(*g, *w, tol),
                "{what}, row {i}, slot {j}: {g} against {w}"
            );
        }
    }
}

/// The form with the counts: every Lomb-Scargle `detrend` case without a
/// window writes one a target, at least its own `A` (`G ≥ A` from a row
/// on); every other case writes none, and no state kept before schema 76 does.
#[test]
fn spectral_keeps_each_targets_count() {
    if regenerating() {
        return;
    }
    let of = |set: &[&'static Fixture], name: &str| {
        let f = *set
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no {name}"));
        decode(&f.bytes())
    };
    for name in ["spectral_ls", "spectral_ls_level"] {
        let v = of(frozen::ALL, name);
        let g = counts(&v).unwrap_or_else(|| panic!("{name}: none"));
        let aq = sums_aq(&v);
        assert_eq!(g.len(), 2, "{name}: {g:?}");
        for (g, (a, q)) in g.iter().zip(aq) {
            assert!(g.is_finite() && *g >= a && a > 0.0, "{name}: {g} at A {a}");
            // Rows of weights near one size: `2G/A` near Kish's rows.
            let (c, kish) = (2.0 * g / a, a * a / q);
            assert!(
                c > kish && c < 2.0 * kish + 2.0,
                "{name}: {c} against {kish}"
            );
        }
    }
    for name in ["spectral", "spectral_window", "spectral_window_level"] {
        assert!(counts(&of(frozen::ALL, name)).is_none(), "{name}");
    }
    for (schema, set) in previous_sets().into_iter().filter(|(s, _)| *s < 76) {
        for f in set.iter().filter(|f| f.name.starts_with("spectral")) {
            assert!(
                counts(&decode(&f.bytes())).is_none(),
                "v{schema}/{}",
                f.name
            );
        }
    }
}

/// The form with a turn owed (PLAN 801): `spectral_ls_owed`, without a
/// decay, its last row before the save null, writes a clock owed a target,
/// that row's step; every other case owes none and writes none, as no
/// state kept before schema 76 does.
#[test]
fn spectral_keeps_each_targets_turn_owed() {
    if regenerating() {
        return;
    }
    let owed = |f: &Fixture| {
        at(&decode(&f.bytes()), &["model", "Spectral", "owed"]).map(|c| {
            c.as_array()
                .expect("a list")
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect::<Vec<_>>()
        })
    };
    for f in frozen::ALL.iter().filter(|f| f.variant == "Spectral") {
        if f.name == "spectral_ls_owed" {
            assert_eq!(owed(f), Some(vec![1.0, 1.0]), "{}", f.name);
        } else {
            assert!(owed(f).is_none(), "{}", f.name);
        }
    }
    for (schema, set) in previous_sets().into_iter().filter(|(s, _)| *s < 76) {
        for f in set.iter().filter(|f| f.variant == "Spectral") {
            assert!(owed(f).is_none(), "v{schema}/{}", f.name);
        }
    }
}
