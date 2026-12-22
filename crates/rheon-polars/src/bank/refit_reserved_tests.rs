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

/// **A spec with no groups takes its reservation back on a restart**
/// (PLAN 874, its first step). Its one stream starts its target again past
/// a gap of 20 half-lives with its refit armed, as under a reservation
/// kept, and the bank's figure is the reservation again while the refit
/// waits, and none once it has run: what a loaded file reads off the
/// stream. With a group, the restart gives the refit up and the figure
/// stays at none. Either way the bank saved after the gap's row alone in
/// a chunk is the bank saved after it in the chunk of the rows after.
#[test]
fn a_spec_with_no_groups_takes_its_reservation_back() {
    for grouped in [false, true] {
        let mut bank = Bank::new(vec![glm_spec(grouped)]).unwrap();
        assert!(bank.derived[0].returns_reservations);
        bank.fit_predict(&glm_rows(0, 2000, 0.0)).unwrap();
        let st = &bank.states[0][0];
        assert!(!st.refit_pending(), "grouped {grouped}: the refit ran");
        let one = st.refit_reservation() as f64;
        assert!(one > 0.0);
        assert_eq!(bank.refit_reserved[0], 0.0, "grouped {grouped}");
        let before = bank.save_bytes().unwrap();
        let gap = 20.0 * 50.0;
        // The gap's row alone, then the rows after.
        let mut alone = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
        alone.fit_predict(&glm_rows(2000, 1, gap)).unwrap();
        let armed = alone.states[0][0].refit_pending();
        assert_eq!(armed, !grouped, "grouped {grouped}: armed again");
        let want = if grouped { 0.0 } else { one };
        assert_eq!(alone.refit_reserved[0], want, "grouped {grouped}");
        alone.fit_predict(&glm_rows(2001, 9, gap)).unwrap();
        assert_eq!(alone.refit_reserved[0], want, "grouped {grouped}");
        // The same rows in one chunk.
        let mut whole = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
        let mut rows = glm_rows(2000, 1, gap);
        rows.vstack_mut(&glm_rows(2001, 9, gap)).unwrap();
        whole.fit_predict(&rows).unwrap();
        assert_eq!(whole.refit_reserved[0], want, "grouped {grouped}");
        assert_eq!(
            whole.save_bytes().unwrap(),
            alone.save_bytes().unwrap(),
            "grouped {grouped}"
        );
        // Once the refit has run again, the figure is none.
        if !grouped {
            whole.fit_predict(&glm_rows(2010, 3000, gap)).unwrap();
            assert!(!whole.states[0][0].refit_pending());
            assert_eq!(whole.refit_reserved[0], 0.0);
            let reloaded =
                Bank::load_bytes(&whole.save_bytes().unwrap(), Some(whole.specs())).unwrap();
            assert_eq!(reloaded.refit_reserved[0], 0.0);
        }
    }
}

/// **PLAN 874 bug #1 (`bank/drain.rs`):** `drain_to` after a save/load must
/// set `refit_returned` before replaying held rows (so a grouped returning
/// spec does not spuriously rearm a restarted `glm` refit) AND update
/// `refit_reserved` by `held_after - held_before` (so an ungrouped returning
/// spec that restarts inside `drain_to` re-takes its reservation, matching
/// both `fit_predict` and `load_bytes` chunk-invariantly).
#[test]
fn drain_to_honors_refit_returned_and_retakes_reservation() {
    for grouped in [false, true] {
        let group = if grouped { r#", "group": "g""# } else { "" };
        let sp: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "glm", "family": "poisson"}},
                "targets": ["y"], "features": ["x"], "clock": "t", "embargo": 10.0,
                "gap_cap": 1e300, "half_life": 50.0, "coef_every": 0{group}}}"#
        ))
        .unwrap();
        let mut bank = Bank::new(vec![sp]).unwrap();
        assert!(bank.derived[0].returns_reservations);
        // Fit 2,000 rows and drain their last 10 held rows so the refit finishes.
        bank.fit_predict(&glm_rows(0, 2000, 0.0)).unwrap();
        bank.drain_to(rheon_core::ClockValue::F64(2020.0)).unwrap();
        let st = &bank.states[0][0];
        assert!(!st.refit_pending(), "grouped {grouped}: initial refit done");
        let one = st.refit_reservation() as f64;
        assert!(one > 0.0);
        assert_eq!(bank.refit_reserved[0], 0.0, "grouped {grouped}");

        // Feed one row across a 20-half-life gap; under `embargo = 10.0` it is
        // held until `t = 3010.0`. Save and reload so transient `refit_returned`
        // starts `false` inside `drain_to`.
        let gap = 20.0 * 50.0;
        let gap_row = glm_rows(2000, 1, gap); // t = 3000.0
        bank.fit_predict(&gap_row).unwrap();
        let saved = bank.save_bytes().unwrap();

        let mut drained = Bank::load_bytes(&saved, Some(bank.specs())).unwrap();
        let released = drained
            .drain_to(rheon_core::ClockValue::F64(3015.0))
            .unwrap();
        assert_eq!(released, 1, "grouped {grouped}: drained the held gap row");
        let st = &drained.states[0][0];
        let want_pending = !grouped;
        let want_res = if grouped { 0.0 } else { one };
        assert_eq!(
            st.refit_pending(),
            want_pending,
            "grouped {grouped}: drain_to refit_pending"
        );
        assert_eq!(
            drained.refit_reserved[0], want_res,
            "grouped {grouped}: drain_to refit_reserved"
        );
        let reloaded =
            Bank::load_bytes(&drained.save_bytes().unwrap(), Some(drained.specs())).unwrap();
        assert_eq!(
            reloaded.refit_reserved[0], want_res,
            "grouped {grouped}: reload agrees with drain_to"
        );

        // Compare against releasing the same held row via `fit_predict` on a
        // zero-weight sentinel row at `t = 3015.0`: `refit_pending` and
        // `refit_reserved` must match identically.
        let mut via_fit = Bank::load_bytes(&saved, Some(bank.specs())).unwrap();
        let sentinel = df!(
            "g" => vec![1i64],
            "x" => vec![0.0_f64],
            "y" => vec![None::<f64>],
            "t" => vec![3015.0_f64],
        )
        .unwrap();
        via_fit.fit_predict(&sentinel).unwrap();
        assert_eq!(
            via_fit.states[0][0].refit_pending(),
            drained.states[0][0].refit_pending(),
            "grouped {grouped}: drain_to matches fit_predict refit_pending"
        );
        assert_eq!(
            via_fit.refit_reserved[0], drained.refit_reserved[0],
            "grouped {grouped}: drain_to matches fit_predict refit_reserved"
        );
    }
}

/// **PLAN 874 bug #2 (multi-`half_lives` sibling check):** on a grouped
/// returning `glm` spec with multiple `half_lives`, if a fast half-life commits
/// while a slow sibling half-life still holds the group's reservation, a gap
/// that restarts the fast half-life rearms its refit (chunk-invariantly and
/// regardless of `half_lives` order). Once both half-lives finish and return
/// the group's reservation, a subsequent gap gives up the fast refit.
#[test]
fn multi_half_life_grouped_rearms_while_sibling_waits() {
    for hls in ["[5.0, 5000.0]", "[5000.0, 5.0]"] {
        let fast_idx = usize::from(hls.starts_with("[5000"));
        let slow_idx = 1 - fast_idx;
        let sp: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "glm", "family": "poisson"}},
                "targets": ["y"], "features": ["x"], "group": "g",
                "clock": "t", "gap_cap": 1e300, "half_life": {hls}, "coef_every": 0}}"#
        ))
        .unwrap();
        let mut bank = Bank::new(vec![sp]).unwrap();
        assert!(bank.derived[0].returns_reservations);

        // Rare-count Poisson rows: `hl = 5.0` reaches its decay plateau early
        // (around 40–80 rows) while `hl = 5000.0` has far too few events to
        // settle its adaptive refit yet.
        let rare_rows = |from: usize, n: usize, gap: f64| -> DataFrame {
            let mut s = 0x8742_u64.wrapping_add(from as u64);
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
                    let mu = (-3.0 + 0.5 * v).exp();
                    let (u, mut k, mut p) = (next(), 0.0, (-mu).exp());
                    let mut c = p;
                    while u > c && k < 20.0 {
                        k += 1.0;
                        p *= mu / k;
                        c += p;
                    }
                    k
                })
                .collect();
            let t: Vec<f64> = (0..n).map(|i| (from + i) as f64 + gap).collect();
            df!("g" => vec![1i64; n], "x" => &x, "y" => &y, "t" => &t).unwrap()
        };

        bank.fit_predict(&rare_rows(0, 120, 0.0)).unwrap();
        let st = &bank.states[0][0];
        let fast_st = st.models[fast_idx].1.refit_status()[0];
        let slow_st = st.models[slow_idx].1.refit_status()[0];
        assert!(
            fast_st.done && !slow_st.done,
            "hls={hls}: expected fast done and slow pending, got fast={fast_st:?} slow={slow_st:?}"
        );
        let one = st.refit_reservation() as f64;
        assert_eq!(bank.refit_reserved[0], one, "hls={hls}: group holds room");

        // Gap of 20 fast half-lives (100 clock units = 0.02 slow half-lives):
        // fast restarts and MUST rearm because slow still holds the group room!
        // Check chunk invariance: 1-row chunks vs one chunk.
        let before = bank.save_bytes().unwrap();
        let gap1 = 100.0;
        let post_gap = rare_rows(120, 12, gap1);

        let mut whole = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
        whole.fit_predict(&post_gap).unwrap();
        let mut by_one = Bank::load_bytes(&before, Some(bank.specs())).unwrap();
        for i in 0..post_gap.height() {
            by_one.fit_predict(&post_gap.slice(i as i64, 1)).unwrap();
        }
        assert_eq!(
            whole.save_bytes().unwrap(),
            by_one.save_bytes().unwrap(),
            "hls={hls}: chunk invariance across sibling-pending restart"
        );
        let fast_after = whole.states[0][0].models[fast_idx].1.refit_status()[0];
        assert!(
            !fast_after.done && !fast_after.over_budget,
            "hls={hls}: fast should rearm while slow waits, got {fast_after:?}"
        );
        assert_eq!(whole.refit_reserved[0], one, "hls={hls}");

        // Now feed normal-rate rows until BOTH half-lives finish and return the
        // group's reservation.
        whole.fit_predict(&glm_rows(132, 3000, gap1)).unwrap();
        assert!(
            !whole.states[0][0].refit_pending(),
            "hls={hls}: both half-lives done"
        );
        assert_eq!(whole.refit_reserved[0], 0.0, "hls={hls}: room returned");

        // Another 20-fast-half-life gap now that NO sibling holds the room:
        // fast must restart with `over_budget = true` and `refit_reserved == 0`.
        let gap2 = gap1 + 100.0;
        whole.fit_predict(&glm_rows(3132, 1, gap2)).unwrap();
        let fast_given_up = whole.states[0][0].models[fast_idx].1.refit_status()[0];
        assert!(
            fast_given_up.done && fast_given_up.over_budget,
            "hls={hls}: fast must give up once sibling finished, got {fast_given_up:?}"
        );
        assert_eq!(whole.refit_reserved[0], 0.0, "hls={hls}");
    }
}
