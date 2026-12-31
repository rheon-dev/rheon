//! A kept `v76/` state of a `quantile` starts its bet against its level afresh
//! (rule 5's hundred-and-twentieth exception, granted by the user 2026-12-30).
//!
//! From schema 77 there are two bets, on the side of the prediction and on three
//! cells, at the design effect of the rows that waited together
//! (`robust::quantile_bet`). What 2.3.0 had won with each row counted whole says
//! nothing of either, so it is not gone on with. Everything else of the state is
//! the current fixture's to the bit, its store among them, and it goes on from
//! there by its own frozen rows, to the bit as before.

use super::*;

/// The files saved while a bet was in progress, whose bet is dropped.
const BET_IN_PROGRESS: &[&str] = &["quantile_raw", "online_bagging_quantile"];

/// The one saved with no row counted. Its bet is as new loaded as it was saved;
/// a model of this version that ran all along has one in progress by then, so
/// the current fixture's differs by that same restart.
const NONE_IN_PROGRESS: &[&str] = &["quantile_refit_done"];

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 76 && (BET_IN_PROGRESS.contains(&name) || NONE_IN_PROGRESS.contains(&name))
}

/// The bets of every store in `v`, taken out of it: `bet` as 2.3.0 saved it,
/// `bets` from schema 77.
fn bets_out_of(v: &mut rmpv::Value, bets: &mut Vec<rmpv::Value>) {
    match v {
        rmpv::Value::Map(m) => {
            let store = m.iter().any(|(k, _)| k.as_str() == Some("sketch"));
            for (k, of) in m {
                if store && matches!(k.as_str(), Some("bet" | "bets")) {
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

/// Whether both of `bets` are as a store of no row has them.
fn are_new(bets: &rmpv::Value) -> bool {
    [("two", None), ("three", Some(0.0))]
        .iter()
        .all(|(key, over)| {
            let bet = at(bets, &[key]).unwrap();
            let of = |key: &str| at(bet, &[key]).unwrap().as_f64();
            is_new(bet) && of("over") == *over && of("alike") == Some(1.0)
        })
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
    let ((rest, bets), (theirs, current)) = (split(saved), split(now));
    assert!(rest == theirs, "{what}: converted, but for the bets");
    assert_eq!(
        then.iter().all(is_new),
        NONE_IN_PROGRESS.contains(&case.name),
        "{what}: whether a bet was in progress"
    );
    assert!(!current.iter().all(are_new), "{what}: nothing is relaxed");
    assert_eq!((bets.len(), current.len()), (then.len(), then.len()));
    assert!(bets.iter().all(are_new), "{what}: {bets:?}");
}

/// Past their first values, between the two targets of one state: a store that
/// has let rows go, either bet in progress, won in part and begun at a design
/// effect over 1, and a block of late rows open, on a clock of nanoseconds; and
/// values past both ends of the buckets, on a float clock.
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
    let targets = waiting.as_array().unwrap();
    for t in targets {
        assert_eq!(clock(t), "Ns");
        for key in [
            "z",
            "zz",
            "alone",
            "across",
            "within",
            "under",
            "staked",
            "all_under",
            "all_staked",
            "centre",
        ] {
            assert!(read(t, &["blocks", key]) != 0.0, "{key}");
        }
        assert!(at(t, &["bets", "two", "over"]).unwrap().is_nil());
    }
    let any = |bet: &str, key: &str, over: f64| {
        let some = targets.iter().any(|t| read(t, &["bets", bet, key]) > over);
        assert!(some, "{bet} {key}");
    };
    for bet in ["two", "three"] {
        for (key, over) in [
            ("wealth", 1.0),
            ("rows", 1.0),
            ("held", 1.0),
            ("alike", 1.0),
        ] {
            any(bet, key, over);
        }
    }
    any("two", "under", 0.0);
    any("three", "over", 0.0);
    let held = |t: &rmpv::Value, s: &str| {
        let b = at(t, &["sketch", s, "buckets"]).unwrap();
        b.as_array()
            .unwrap()
            .iter()
            .filter_map(rmpv::Value::as_f64)
            .sum::<f64>()
    };
    let let_go = targets.iter().any(|t| {
        let held = (held(t, "neg") + held(t, "pos")) * read(t, &["sketch", "scale"]);
        held < 0.5 * read(t, &["centre", "w"])
    });
    assert!(let_go, "rows let go");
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
