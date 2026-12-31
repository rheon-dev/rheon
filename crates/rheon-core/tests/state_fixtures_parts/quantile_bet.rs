//! A kept `v76/` state of a `quantile` with a bet in progress against its level
//! starts the bet over (rule 5's hundred-and-twentieth exception, granted by
//! the user 2026-12-30).
//!
//! From schema 77 the bet is on three cells, at the design effect of the rows
//! that waited together (`robust::quantile_bet`). What 2.3.0 had won on two
//! cells says nothing of either, so it is not gone on with. Everything else of
//! the state is the current fixture's to the bit, its store among them, and it
//! goes on from there by its own frozen rows, to the bit as before.

use super::*;

/// The files saved while a bet was in progress, and no other.
const BET_IN_PROGRESS: &[&str] = &["quantile_raw", "online_bagging_quantile"];

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 76 && BET_IN_PROGRESS.contains(&name)
}

/// Every bet in `v`, taken out of it.
fn bets_out_of(v: &mut rmpv::Value, bets: &mut Vec<rmpv::Value>) {
    match v {
        rmpv::Value::Map(m) => {
            let store = m.iter().any(|(k, _)| k.as_str() == Some("sketch"));
            for (k, of) in m {
                if store && k.as_str() == Some("bet") {
                    bets.push(std::mem::replace(of, rmpv::Value::Nil));
                } else {
                    bets_out_of(of, bets);
                }
            }
        }
        rmpv::Value::Array(a) => a.iter_mut().for_each(|v| bets_out_of(v, bets)),
        _ => {}
    }
}

/// Whether `bet` is one that no row has been counted in.
fn is_new(bet: &rmpv::Value) -> bool {
    let of = |key: &str| at(bet, &[key]).and_then(rmpv::Value::as_f64);
    of("wealth") == Some(1.0) && ["under", "rows", "held"].map(of) == [Some(0.0); 3]
}

/// The state saved as `saved` is that of the kept file `file` converted: the
/// current fixture's bytes, `now`, but for its bets, which are new ones.
pub(super) fn tier_a(case: &Case, file: &[u8], saved: &[u8], now: &[u8], what: &str) {
    let again = load(case, saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let split = |bytes: &[u8]| {
        let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let mut bets = Vec::new();
        bets_out_of(&mut v, &mut bets);
        let mut rest = Vec::new();
        rmpv::encode::write_value(&mut rest, &v).unwrap();
        (rest, bets)
    };
    let (_, then) = split(file);
    let ((rest, bets), (theirs, _)) = (split(saved), split(now));
    assert!(rest == theirs, "{what}: converted, but for the bets");
    assert!(!then.iter().all(is_new), "{what}: no bet was in progress");
    assert_eq!(bets.len(), then.len(), "{what}");
    for bet in &bets {
        assert!(is_new(bet), "{what}: {bet:?}");
        assert!(
            at(bet, &["over"]).is_some_and(rmpv::Value::is_nil),
            "{what}"
        );
        let alike = at(bet, &["alike"]).and_then(rmpv::Value::as_f64);
        assert_eq!(alike, Some(1.0), "{what}");
    }
}

/// Past their first values: a store that has let rows go, a bet on three cells
/// in progress at a design effect over 1 and a block of late rows open, on a
/// clock of nanoseconds; and values past both ends of the buckets, on a float
/// clock.
#[test]
fn a_bet_on_rows_that_waited_and_values_past_the_buckets_are_frozen() {
    if regenerating() {
        return;
    }
    let of = |name: &str| {
        let f = frozen::ALL.iter().find(|f| f.name == name).expect(name);
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        at(&v, &["model", "Robust", "level"]).unwrap().clone()
    };
    let read = |t: &rmpv::Value, path: &[&str]| at(t, path).unwrap().as_f64().unwrap();
    let clock = |t: &rmpv::Value| {
        let until = at(t, &["blocks", "until"]).unwrap().as_map().unwrap();
        until[0].0.as_str().unwrap().to_owned()
    };
    let waiting = of("quantile_waiting");
    let one = &waiting.as_array().unwrap()[0];
    assert_eq!(clock(one), "Ns");
    for key in ["z", "zz", "alone", "across", "within"] {
        assert!(read(one, &["blocks", key]) != 0.0, "{key}");
    }
    for (key, over) in [
        ("wealth", 1.0),
        ("rows", 0.0),
        ("over", 0.0),
        ("alike", 1.0),
    ] {
        assert!(read(one, &["bet", key]) > over, "{key}");
    }
    let held = |s: &str| {
        let b = at(one, &["sketch", s, "buckets"]).unwrap();
        b.as_array()
            .unwrap()
            .iter()
            .filter_map(rmpv::Value::as_f64)
            .sum::<f64>()
    };
    let held = (held("neg") + held("pos")) * read(one, &["sketch", "scale"]);
    assert!(
        held < 0.5 * read(one, &["centre", "w"]),
        "{held}: rows let go"
    );
    let spread = of("quantile_spread");
    for t in spread.as_array().unwrap() {
        assert_eq!(clock(t), "Raw");
        assert!(read(t, &["sketch", "under", "at"]) < 0.0);
        assert!(read(t, &["sketch", "over", "at"]) > 0.0);
        for side in ["under", "over"] {
            assert!(read(t, &["sketch", side, "w"]) > 0.0, "{side}");
        }
    }
}
