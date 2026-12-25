//! The reservations a bank keeps for its groups' refits.
use crate::{Bank, GroupKey, Spec};
use polars::prelude::*;

fn spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": 1000,
            "refit_budget": 0.5}}, "targets": ["y"], "features": ["x"],
            "group": "g", "half_life": "inf", "coef_every": 0{extra}}}"#
    ))
    .unwrap()
}

fn rows(g: i64, n: usize) -> DataFrame {
    let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    df!("g" => vec![g; n], "x" => &x, "y" => &y).unwrap()
}

const RESET: &str = r#", "drift_action": "reset", "emit_drift": true"#;

/// What a group of this spec reserves: its refit's most, in bytes.
const ONE: f64 = 216_000.0;

fn key(g: i64) -> GroupKey {
    GroupKey(Some(g.to_string()))
}

/// A spec that keeps each reservation for the bank's life (a drift reset
/// rebuilds a model, which refits again) under a budget of two groups: the
/// third group's refit is given up and reserves nothing, so the reserved
/// bytes stop at two groups'; and a group that leaves gives back what it
/// reserved, a group that gave its refit up nothing.
#[test]
fn a_group_that_leaves_gives_back_what_it_reserved() {
    let mut bank = Bank::new(vec![spec(RESET)]).unwrap();
    assert!(!bank.derived[0].returns_reservations);
    let mut seen = Vec::new();
    for g in 1..=3 {
        bank.fit_predict(&rows(g, 5)).unwrap();
        seen.push(bank.refit_reserved[0]);
    }
    assert_eq!(seen, [ONE, 2.0 * ONE, 2.0 * ONE]);
    // The third gave its refit up and reserved nothing: it gives nothing back.
    assert_eq!(bank.drop_groups(&[key(3)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], 2.0 * ONE);
    assert_eq!(bank.drop_groups(&[key(1)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], ONE);
    assert_eq!(bank.drop_groups(&[key(2)], Some(0)).unwrap(), 1);
    assert_eq!(bank.refit_reserved[0], 0.0);
}

/// Under the same spec whose groups close in the order of their keys, each
/// new group's first row closes every other group, each giving its
/// reservation back, so a group is admitted against its own alone: one
/// group's bytes are reserved after each, whatever the chunking.
#[test]
fn a_group_admitted_as_the_only_one_reserves_its_own() {
    let monotone = format!(r#", "group_close": "monotone"{RESET}"#);
    let mut bank = Bank::new(vec![spec(&monotone)]).unwrap();
    assert!(!bank.derived[0].returns_reservations);
    for g in 1..=4 {
        bank.fit_predict(&rows(g, 5)).unwrap();
        assert_eq!(bank.refit_reserved[0], ONE, "group {g}");
    }
    // Two new groups in one chunk: the later closes the earlier.
    let mut both = rows(5, 5);
    both.vstack_mut(&rows(6, 5)).unwrap();
    bank.fit_predict(&both).unwrap();
    assert_eq!(bank.refit_reserved[0], ONE);
}

/// A `glm` spec with `group`, or without, its reservation returned as the
/// refit runs, on a clock of one a row and a half-life of 50.
fn glm_spec(grouped: bool) -> Spec {
    let group = if grouped { r#", "group": "g""# } else { "" };
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "glm", "family": "poisson"}},
            "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e300,
            "half_life": 50.0, "coef_every": 0{group}}}"#
    ))
    .unwrap()
}

/// `n` rows of a Poisson-like count on `x` from row `from`, the clock
/// stepping `gap` before the first.
fn glm_rows(from: usize, n: usize, gap: f64) -> DataFrame {
    let mut s = 0x0874_u64.wrapping_add(from as u64);
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let x: Vec<f64> = (0..n).map(|_| next() * 2.0 - 1.0).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|v| {
            // A Poisson draw at mean e^(0.3 + 0.5 x) by inversion.
            let mu = (0.3 + 0.5 * v).exp();
            let (u, mut k, mut p) = (next(), 0.0, (-mu).exp());
            let mut c = p;
            while u > c && k < 50.0 {
                k += 1.0;
                p *= mu / k;
                c += p;
            }
            k
        })
        .collect();
    let t: Vec<f64> = (0..n).map(|i| (from + i) as f64 + gap).collect();
    df!("g" => vec![1i64; n], "x" => &x, "y" => &y, "t" => &t).unwrap()
}

/// **A gap takes no reservation again.** A `glm` target goes on past a gap
/// of 20 half-lives with the fit it has, its refit run: a group that has
/// returned its reservation, or the one stream of a spec with no groups,
/// holds none after it, at one half-life and at two, whether the rows come
/// in one chunk or one at a time, and through a save and a load.
#[test]
fn a_gap_takes_no_reservation_again() {
    for grouped in [false, true] {
        for half_life in ["50.0", "[50.0, 200.0]"] {
            let what = format!("grouped {grouped}, {half_life}");
            let mut sp = glm_spec(grouped);
            sp.half_life = serde_json::from_str(half_life).unwrap();
            let mut bank = Bank::new(vec![sp]).unwrap();
            assert!(bank.derived[0].returns_reservations);
            bank.fit_predict(&glm_rows(0, 3000, 0.0)).unwrap();
            assert!(!bank.states[0][0].refit_pending(), "{what}: the refit ran");
            assert!(bank.states[0][0].refit_reservation() > 0, "{what}");
            assert_eq!(bank.refit_reserved[0], 0.0, "{what}");
            let before = bank.save_bytes().unwrap();
            let rows = glm_rows(3000, 10, 20.0 * 200.0);
            let mut whole = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
            whole.fit_predict(&rows).unwrap();
            let mut by_one = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
            for i in 0..rows.height() {
                by_one.fit_predict(&rows.slice(i as i64, 1)).unwrap();
                assert!(!by_one.states[0][0].refit_pending(), "{what}, row {i}");
                assert_eq!(by_one.refit_reserved[0], 0.0, "{what}, row {i}");
            }
            let saved = whole.save_bytes().unwrap();
            assert_eq!(saved, by_one.save_bytes().unwrap(), "{what}");
            let again = Bank::load_bytes(&saved, Some(whole.specs())).unwrap();
            assert_eq!(again.refit_reserved[0], 0.0, "{what}");
        }
    }
}

/// **A refit that runs in a drain returns its reservation.** Under an
/// embargo the rows that end the refit are held; `drain_to` learns them, and
/// the bank's figure is then what a bank loaded from its file reads, on both
/// sides of the row the refit commits on.
#[test]
fn a_drain_follows_the_reservation_of_the_rows_it_learns() {
    for grouped in [false, true] {
        let mut sp = glm_spec(grouped);
        sp.embargo = Some(serde_json::from_str("2000.0").unwrap());
        let mut bank = Bank::new(vec![sp]).unwrap();
        assert!(bank.derived[0].returns_reservations);
        bank.fit_predict(&glm_rows(0, 1500, 0.0)).unwrap();
        let one = bank.states[0][0].refit_reservation() as f64;
        assert_eq!(bank.refit_reserved[0], one, "grouped {grouped}");
        for (to, pending) in [(2003.0, true), (3499.0, false)] {
            bank.drain_to(rheon_core::ClockValue::F64(to)).unwrap();
            let what = format!("grouped {grouped}, drained to {to}");
            assert_eq!(bank.states[0][0].refit_pending(), pending, "{what}");
            let want = if pending { one } else { 0.0 };
            assert_eq!(bank.refit_reserved[0], want, "{what}");
            let again = Bank::load_bytes(&bank.save_bytes().unwrap(), Some(bank.specs())).unwrap();
            assert_eq!(again.refit_reserved[0], want, "{what}: loaded");
        }
    }
}
