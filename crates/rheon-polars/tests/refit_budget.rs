//! A spec's `refit_budget` (docs/PLAN.md task 277): each group the bank
//! first sees reserves the most its Huber refit buffers can hold, in the
//! order its rows first arrive, until the next reservation would pass the
//! budget; that group and every later new one give their refits up, are
//! counted in `summary()`'s `refit_given_up`, and raise one notice. The
//! reservations are state, and depend on that order alone, whatever the
//! chunking (hard rule 3).

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

/// Groups `0..groups`, interleaved, `rows` rows each, one feature, two
/// targets: the rows of group `g` first arrive at row `g`.
fn frame(groups: usize, rows: usize) -> DataFrame {
    let mut s = 3u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let n = groups * rows;
    let (mut g, mut x, mut y, mut z) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let a = r();
        g.push((i % groups) as i64);
        x.push(a);
        y.push(1000.0 + 2.0 * a + 0.5 * r() + if a > 0.0 && r() > 0.5 { 50.0 } else { 0.0 });
        z.push(-a + 0.5 * r());
    }
    df!("g" => g, "x" => x, "y" => y, "z" => z).unwrap()
}

fn spec(budget: &str, rows: u32) -> Spec {
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": {rows}, "refit_budget": {budget}}},
            "targets": ["y", "z"], "features": ["x"], "group": "g", "half_life": "inf", "coef_every": 0}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn feed(bank: &mut Bank, df: &DataFrame, chunk: usize) -> DataFrame {
    let mut out: Option<DataFrame> = None;
    let mut at = 0;
    while at < df.height() {
        let len = chunk.min(df.height() - at);
        let piece = df.slice(at as i64, len);
        let got = DataFrame::new(len, bank.fit_predict(&piece).unwrap()).unwrap();
        match out.as_mut() {
            None => out = Some(got),
            Some(o) => {
                o.vstack_mut(&got).unwrap();
            }
        }
        at += len;
    }
    out.unwrap()
}

/// `refit_given_up` per group, in key order.
fn given_up(bank: &Bank) -> Vec<i64> {
    let s = bank.summary(0, None).unwrap();
    let keys: Vec<i64> = s
        .column("group")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|k| k.and_then(|k| k.parse().ok()).unwrap_or(0))
        .collect();
    let counts: Vec<i64> = s
        .column("refit_given_up")
        .unwrap()
        .i64()
        .unwrap()
        .iter()
        .map(Option::unwrap)
        .collect();
    let mut pairs: Vec<(i64, i64)> = keys.into_iter().zip(counts).collect();
    pairs.sort();
    pairs.into_iter().map(|p| p.1).collect()
}

/// A budget of 1 MiB at 50 rows a target: each group of two targets
/// reserves `2 · 8 · 50 · (1 + 4 + 6 + 16)` = 21,600 bytes -- a row's
/// feature, target, weight and two factors, its one-pass `|e|` under the
/// MAD with its node in the tree the scale is read from, and the ageing
/// runs -- so 48 groups fit and the 52 after them give
/// their refits up, both targets each, counted and noticed once. The groups that refit have refit by the end.
#[test]
fn the_groups_past_the_budget_give_their_refits_up() {
    let df = frame(100, 60);
    let mut bank = Bank::new(vec![spec("1.0", 50)]).unwrap();
    feed(&mut bank, &df, df.height());
    let each = 2 * rheon_polars::rheon_core::refit_reservation(1, 50, true);
    assert_eq!(each, 21_600);
    let fit = (1024 * 1024) / each;
    assert_eq!(fit, 48);
    let counts = given_up(&bank);
    assert_eq!(counts[..fit], vec![0; fit][..]);
    assert_eq!(counts[fit..], vec![2; 100 - fit][..]);
    let notices = bank.take_notices();
    let refit: Vec<&String> = notices
        .iter()
        .filter(|n| n.contains("refit_budget"))
        .collect();
    assert_eq!(refit.len(), 1, "{notices:?}");
    assert!(refit[0].contains("at group \"48\""), "{}", refit[0]);
    // No bound: every group refits.
    let mut free = Bank::new(vec![spec("\"inf\"", 50)]).unwrap();
    feed(&mut free, &df, df.height());
    assert_eq!(given_up(&free), vec![0; 100]);
    assert!(
        free.take_notices()
            .iter()
            .all(|n| !n.contains("refit_budget"))
    );
}

/// The default budget is 320 MiB, held by its effect (task 331): three
/// groups of one target and one feature at 500,000 rows reserve
/// `8 · 500,000 · (1 + 4 + 6 + 16)` = 108,000,000 bytes each, 309 MiB in
/// all, past 256 MiB and within 320. A spec that names no budget refits all
/// three; one that names 256 MiB, the default before each held row kept its
/// one-pass `|e|`, gives the third up. The buffers are reserved at their
/// full size from a target's first learned row, but two rows a group touch
/// little of them.
#[test]
fn the_default_budget_refits_what_320_mib_holds() {
    let rows = 500_000;
    let each = rheon_polars::rheon_core::refit_reservation(1, rows, true);
    assert_eq!(each, 108_000_000);
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    assert!(mib(3 * each) > 256.0 && mib(3 * each) <= 320.0);
    let make = |budget: &str| -> Spec {
        let text = format!(
            r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": {rows}{budget}}},
                "targets": ["y"], "features": ["x"], "group": "g", "half_life": "inf",
                "coef_every": 0}}"#
        );
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
    };
    let df = frame(3, 2);
    let mut default = Bank::new(vec![make("")]).unwrap();
    feed(&mut default, &df, df.height());
    assert_eq!(given_up(&default), vec![0, 0, 0]);
    assert!(
        default
            .take_notices()
            .iter()
            .all(|n| !n.contains("refit_budget"))
    );
    let mut old = Bank::new(vec![make(r#", "refit_budget": 256.0"#)]).unwrap();
    feed(&mut old, &df, df.height());
    assert_eq!(given_up(&old), vec![0, 0, 1]);
    let notices = old.take_notices();
    assert!(
        notices.iter().any(|n| n.contains(
            "at group \"2\", its groups' refits would hold more than refit_budget = 256 MiB"
        )),
        "{notices:?}"
    );
}

/// Which groups give up depends on the order their rows first arrive, not
/// on where the chunks end: one chunk, chunks of 7 and 600 rows, and a
/// save and a load in between give the same output and the same counts.
#[test]
fn the_budget_is_the_same_at_any_chunking_and_across_a_save() {
    let df = frame(100, 60);
    let mut one = Bank::new(vec![spec("1.0", 50)]).unwrap();
    let whole = feed(&mut one, &df, df.height());
    for chunk in [7, 600] {
        let mut b = Bank::new(vec![spec("1.0", 50)]).unwrap();
        assert!(
            feed(&mut b, &df, chunk).equals_missing(&whole),
            "chunks of {chunk}"
        );
        assert_eq!(given_up(&b), given_up(&one));
    }
    // Saved after the first 30 groups have arrived: the rest reserve against
    // what the file kept.
    let mut a = Bank::new(vec![spec("1.0", 50)]).unwrap();
    let head = feed(&mut a, &df.slice(0, 30), 30);
    let bytes = a.save_bytes().unwrap();
    let mut b = Bank::load_bytes(&bytes, Some(&[spec("1.0", 50)])).unwrap();
    let tail = feed(&mut b, &df.slice(30, df.height() - 30), 1000);
    let mut both = head;
    both.vstack_mut(&tail).unwrap();
    assert!(both.equals_missing(&whole));
    assert_eq!(given_up(&b), given_up(&one));
}

/// A bank saved under one budget and resumed under a larger one, as a bank
/// saved under the earlier default of 256 MiB resumes under 320 (task 331,
/// the user's rule-5 exception of 2026-11-05): the spec stores only a budget
/// given, so the default is resolved at use, and the file keeps the bytes
/// its groups reserved. Here the budget is 1 MiB when saved and 1.5 MiB in
/// the file the load reads (the file's spec rewritten, as a resolved default
/// is never written). At 21,600 bytes a group, groups 0-47 refit and 48-59
/// give up before the save; after the load the 48 reservations kept,
/// 1,036,800 bytes, leave room under 1.5 MiB for 24 more, so of the new
/// groups 60-89 the first 24 refit and the last 6 give up. The groups held
/// at the save continue to the bit against the same bank never saved, and
/// those it gave up stay given up. No refit of the 50 rows finishes before
/// the new groups arrive (30 rows a group before the save, each old group's
/// 50th at row 1,710 or later after it), so every reservation made is still
/// held when they do.
#[test]
fn a_bank_resumed_under_a_larger_budget_admits_only_new_groups() {
    let (head, tail) = (frame(60, 30), frame(90, 30));
    let each = 2 * rheon_polars::rheon_core::refit_reservation(1, 50, true);
    assert_eq!(each, 21_600);
    let mut kept = Bank::new(vec![spec("1.0", 50)]).unwrap();
    feed(&mut kept, &head, head.height());
    let mut saved = Bank::new(vec![spec("1.0", 50)]).unwrap();
    feed(&mut saved, &head, head.height());
    let mut before = vec![0; 48];
    before.extend([2; 12]);
    assert_eq!(given_up(&saved), before);
    // The file's spec, as it would resolve under a larger default.
    let mut file = rmpv::decode::read_value(&mut &saved.save_bytes().unwrap()[..]).unwrap();
    let rmpv::Value::Map(map) = &mut file else {
        panic!("a bank file is a map")
    };
    let specs = map
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some("specs"))
        .map(|(_, v)| v)
        .expect("the file keeps its specs");
    let rmpv::Value::Array(specs) = specs else {
        panic!("the specs are an array")
    };
    let rmpv::Value::Map(spec_map) = &mut specs[0] else {
        panic!("a spec is a map")
    };
    let rmpv::Value::Map(model) = spec_map
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some("model"))
        .map(|(_, v)| v)
        .expect("a spec names its model")
    else {
        panic!("a model is a map")
    };
    let budget = model
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some("refit_budget"))
        .expect("the spec gives its budget");
    budget.1 = rmpv::Value::F64(1.5);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &file).unwrap();
    // Edited on purpose, so sealed again (schema 71's checksum).
    let bytes = rheon_polars::reseal(&bytes);
    let mut resumed = Bank::load_bytes(&bytes, Some(&[spec("1.5", 50)])).unwrap();
    assert_eq!(given_up(&resumed), before, "the load re-read no group");
    let got = feed(&mut resumed, &tail, tail.height());
    let want = feed(&mut kept, &tail, tail.height());
    let mut after = before.clone();
    after.extend([0; 24]);
    after.extend([2; 6]);
    assert_eq!(given_up(&resumed), after);
    // The bank never saved, under 1 MiB still, gives every new group up.
    let mut never = before.clone();
    never.extend([2; 30]);
    assert_eq!(given_up(&kept), never);
    // Every row of a group held at the save, to the bit.
    let old = tail.column("g").unwrap().i64().unwrap().lt(60);
    assert!(
        got.filter(&old)
            .unwrap()
            .equals_missing(&want.filter(&old).unwrap())
    );
    // The reservation re-saved: the 24 new groups', whose 30 rows have not
    // filled their refits; the 48 old groups' refits finished in the tail
    // and returned theirs.
    let file = rmpv::decode::read_value(&mut &resumed.save_bytes().unwrap()[..]).unwrap();
    let rmpv::Value::Map(map) = file else {
        panic!("a bank file is a map")
    };
    let (_, reserved) = map
        .iter()
        .find(|(k, _)| k.as_str() == Some("refit_reserved"))
        .expect("the file keeps the reservation");
    assert_eq!(reserved[0][1].as_f64(), Some((24 * each) as f64));
}

#[test]
fn a_budget_of_no_mib_is_refused() {
    let text = r#"{"name": "m", "model": {"type": "huber", "refit_budget": 0.0},
        "targets": ["y"], "features": ["x"], "half_life": "inf"}"#;
    let s: Spec = serde_json::from_str(text).unwrap();
    let e = Bank::new(vec![s]).err().unwrap();
    assert!(e.contains("refit_budget must be above 0 MiB"), "{e}");
    let text = r#"{"name": "m", "model": {"type": "sgd", "refit_budget": 8.0},
        "targets": ["y"], "features": ["x"], "half_life": "inf"}"#;
    let s: Spec = serde_json::from_str(text).unwrap();
    let e = Bank::new(vec![s]).err().unwrap();
    assert!(e.contains("refit_budget"), "{e}");
}

/// A group given its refits up keeps them given up through a drift reset:
/// the model the reset rebuilds holds no buffer the bank did not reserve.
/// One group, a budget smaller than its reservation, and a break that
/// fires the detector; against no bound, where the rebuilt model refits.
#[test]
fn a_reset_keeps_a_group_given_up() {
    let mut s = 7u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let n = 1600;
    let (mut t, mut x0, mut x1, mut y) = (vec![], vec![], vec![], vec![]);
    let mut clock = 0.0;
    for i in 0..n {
        clock += 1.0 + 0.5 * r();
        let (a, b) = (r(), r());
        let (sign, level) = if i < n / 2 { (1.0, 0.3) } else { (-1.0, 6.3) };
        t.push(clock);
        x0.push(a);
        x1.push(b);
        y.push(level + sign * (2.0 * a - 1.5 * b) + 0.1 * r());
    }
    let df = df!("t" => t, "x0" => x0, "x1" => x1, "y" => y).unwrap();
    let make = |budget: &str| -> Spec {
        let text = format!(
            r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": 100, "refit_budget": {budget}}},
                "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0,
                "half_life": 200.0, "emit_drift": true, "drift_threshold": 20.0,
                "drift_action": "reset"}}"#
        );
        serde_json::from_str(&text).unwrap()
    };
    let mut tight = Bank::new(vec![make("0.001")]).unwrap();
    let out = feed(&mut tight, &df, df.height());
    let drift = out
        .column("m")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("drift_y")
        .unwrap();
    let fired = (0..n)
        .find(|&i| drift.bool().unwrap().get(i) == Some(true))
        .expect("the detector fires");
    assert!(fired >= n / 2 && fired + 200 < n, "{fired}");
    assert_eq!(
        given_up(&tight),
        vec![1],
        "the rebuilt model gave its refit up too"
    );
    let mut free = Bank::new(vec![make("\"inf\"")]).unwrap();
    feed(&mut free, &df, df.height());
    assert_eq!(given_up(&free), vec![0]);
}

fn sgd_spec(budget: &str, loss: &str) -> Spec {
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "sgd", "loss": "{loss}", "huber_refit_rows": 50, "refit_budget": {budget}}},
            "targets": ["y", "z"], "features": ["x"], "group": "g", "half_life": "inf", "coef_every": 0}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// `sgd(loss = "huber")` reserves and gives up as `huber` does: the same
/// 21,600 bytes a group, so the same 48 groups refit. Another loss has no
/// refit and so no budget.
#[test]
fn sgds_huber_loss_holds_the_same_budget() {
    let df = frame(100, 60);
    let mut bank = Bank::new(vec![sgd_spec("1.0", "huber")]).unwrap();
    feed(&mut bank, &df, df.height());
    let counts = given_up(&bank);
    assert_eq!(counts[..48], vec![0; 48][..]);
    assert_eq!(counts[48..], vec![2; 52][..]);
    assert_eq!(sgd_spec("1.0", "huber").model.refit_budget_mib(), Some(1.0));
    assert_eq!(sgd_spec("\"inf\"", "huber").model.refit_budget_mib(), None);
    let squared: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "sgd"}, "targets": ["y"], "features": ["x"], "half_life": "inf"}"#,
    )
    .unwrap();
    assert_eq!(squared.model.refit_budget_mib(), None);
    assert_eq!(spec("2.5", 50).model.refit_budget_mib(), Some(2.5));
}

/// A bank file whose reservation is not a count of bytes, or names a spec
/// the caller did not give, is refused as damaged.
#[test]
fn a_damaged_reservation_is_refused() {
    let df = frame(10, 20);
    let mut bank = Bank::new(vec![spec("1.0", 50)]).unwrap();
    feed(&mut bank, &df, df.height());
    let bytes = bank.save_bytes().unwrap();
    let file = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let with = |f: &dyn Fn(&mut Vec<rmpv::Value>)| -> Vec<u8> {
        let mut v = file.clone();
        let rmpv::Value::Map(map) = &mut v else {
            panic!("a bank file is a map")
        };
        let (_, reserved) = map
            .iter_mut()
            .find(|(k, _)| k.as_str() == Some("refit_reserved"))
            .expect("the file keeps the reservation");
        let rmpv::Value::Array(entries) = reserved else {
            panic!("the reservations are an array")
        };
        let rmpv::Value::Array(entry) = &mut entries[0] else {
            panic!("a reservation is a pair")
        };
        f(entry);
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, &v).unwrap();
        rheon_polars::reseal(&out)
    };
    let specs = [spec("1.0", 50)];
    assert!(Bank::load_bytes(&with(&|_| {}), Some(&specs)).is_ok());
    for (what, bad) in [
        ("negative", with(&|e| e[1] = rmpv::Value::F64(-1.0))),
        ("NaN", with(&|e| e[1] = rmpv::Value::F64(f64::NAN))),
        (
            "infinite",
            with(&|e| e[1] = rmpv::Value::F64(f64::INFINITY)),
        ),
        ("another spec", with(&|e| e[0] = rmpv::Value::from(3))),
    ] {
        let e = Bank::load_bytes(&bad, Some(&specs))
            .err()
            .unwrap_or_else(|| panic!("{what}"));
        assert!(e.contains("the memory it reserved for"), "{what}: {e}");
    }
}

/// A session restart under `session_gap = "reset"` rebuilds each group's
/// stream, and the group keeps what the budget gave it when the bank first
/// saw it: the two groups admitted refit again in the new session, and the
/// two past the budget stay given up. Each group reserves
/// `2 · 8 · 20 · 27` = 8,640 bytes; the budget holds two and a half.
#[test]
fn a_session_restart_keeps_each_group_as_the_budget_left_it() {
    let base = frame(4, 60);
    let n = base.height();
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let s: Vec<&str> = (0..n).map(|i| if i < n / 2 { "a" } else { "b" }).collect();
    let df = base
        .hstack(&[Column::new("t".into(), t), Column::new("s".into(), s)])
        .unwrap();
    let each = 2 * rheon_polars::rheon_core::refit_reservation(1, 20, true);
    assert_eq!(each, 8_640);
    let budget = 2.5 * each as f64 / (1024.0 * 1024.0);
    let text = format!(
        r#"{{"name": "m", "model": {{"type": "huber", "huber_refit_rows": 20, "refit_budget": {budget}}},
            "targets": ["y", "z"], "features": ["x"], "group": "g", "half_life": "inf",
            "coef_every": 0, "clock": "t", "gap_cap": 10.0, "session": "s",
            "session_gap": "reset"}}"#
    );
    let spec: Spec = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
    let mut bank = Bank::new(vec![spec]).unwrap();
    feed(&mut bank, &df, n);
    let resets = bank.summary(0, None).unwrap();
    let resets: i64 = resets
        .column("resets")
        .unwrap()
        .i64()
        .unwrap()
        .sum()
        .unwrap();
    assert_eq!(resets, 4, "each group restarted once");
    assert_eq!(given_up(&bank), vec![0, 0, 2, 2]);
}

/// Task 278: a refit that takes every one of its 200 IRLS passes is counted
/// in the bank's `solve_failures`, for `huber` and `sgd(loss="huber")`
/// alike. The stream is `rheon_core`'s `slow_refit_stream(687)`, written
/// out again here: 71 rows, a level added to 39% of the rows with `x > 0`,
/// whose IRLS needs 880 passes.
#[test]
fn a_refit_that_runs_to_its_cap_is_a_solve_failure() {
    let mut state: u64 = 688u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 50 + (rnd() * 450.0) as usize;
    let frac = rnd() * 0.45;
    let level = (rnd() * 6.0 - 1.0).exp() * 3.0;
    let (mut x, mut y) = (vec![], vec![]);
    for _ in 0..n {
        let a = rnd() * 2.0 - 1.0;
        let e = (-2.0 * rnd().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * rnd()).cos();
        let out = if rnd() < frac && a > 0.0 { level } else { 0.0 };
        x.push(a);
        y.push(1.0 + 2.0 * a + 0.5 * e + out);
    }
    assert_eq!(n, 71);
    let df = df!("x" => x, "y" => y).unwrap();
    for (model, extra) in [
        ("huber", ""),
        ("sgd", r#", "loss": "huber", "learning_rate": 0.05"#),
    ] {
        for (rows, want) in [(n, 1), (0, 0)] {
            let text = format!(
                r#"{{"name": "m", "model": {{"type": "{model}", "huber_refit_rows": {rows}{extra}}},
                    "targets": ["y"], "features": ["x"], "half_life": "inf", "min_weight": 3.0}}"#
            );
            let spec: Spec = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let mut bank = Bank::new(vec![spec]).unwrap();
            feed(&mut bank, &df, 13);
            let got: u64 = bank.solve_failures()[0].iter().map(|(_, c)| c).sum();
            assert_eq!(got, want, "{model} with huber_refit_rows = {rows}");
        }
    }
}

/// A chunk refused after its new groups reserved their buffers takes the
/// once-a-bank notice back with them: the groups are forgotten, so the
/// notice naming one, and the flag that it was raised, go too (review round
/// 10, S7-5). Here the chunk's groups 48 to 99 cross the budget at 48, and
/// a row of group 0 that steps its clock back refuses the chunk; nothing is
/// noticed, and the chunk fed again without that row names group 48.
#[test]
fn a_refused_chunk_takes_its_refit_notice_back() {
    let df = frame(100, 1);
    let t: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let df = df.hstack(&[Series::new("t".into(), t).into()]).unwrap();
    let text = r#"{"name": "m", "model": {"type": "huber", "huber_refit_rows": 50, "refit_budget": 1.0},
        "targets": ["y", "z"], "features": ["x"], "group": "g", "clock": "t", "gap_cap": 1000.0,
        "half_life": "inf", "coef_every": 0}"#;
    let s: Spec = serde_json::from_str(text).unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&df.slice(0, 48)).unwrap();
    assert!(
        bank.take_notices()
            .iter()
            .all(|n| !n.contains("refit_budget"))
    );
    let back =
        df!("g" => [0i64], "x" => [0.1], "y" => [1000.0], "z" => [0.0], "t" => [-1.0]).unwrap();
    let mut refused = df.slice(48, 52);
    refused.vstack_mut(&back).unwrap();
    let e = bank
        .fit_predict(&refused)
        .expect_err("the step back is refused");
    assert!(e.to_string().contains("clock"), "{e}");
    let notices = bank.take_notices();
    assert!(
        notices.iter().all(|n| !n.contains("refit_budget")),
        "a notice of a forgotten group: {notices:?}"
    );
    bank.fit_predict(&df.slice(48, 52)).unwrap();
    let notices = bank.take_notices();
    let refit: Vec<&String> = notices
        .iter()
        .filter(|n| n.contains("refit_budget"))
        .collect();
    assert_eq!(refit.len(), 1, "{notices:?}");
    assert!(refit[0].contains("at group \"48\""), "{}", refit[0]);
}

/// The rows of `groups`, one a group id each, in the order given, with
/// [`frame`]'s values: the order each group's rows arrive is the test's.
fn sequence(groups: &[i64]) -> DataFrame {
    let base = frame(1, groups.len());
    let mut df = base.drop("g").unwrap();
    df.with_column(Column::new("g".into(), groups.to_vec()))
        .unwrap();
    df
}

/// A budget of one group's reservation (21,600 bytes in 0.025 MiB):
/// group 0's rows come first and its refit of 50 rows runs on row 50 (its
/// 50th, after group 1's row 49); group 1 arrives on row 49, while group 0
/// still holds the budget, and gives its refit up, and group 2 on row 51,
/// after group 0 returned it, and refits; group 3 arrives while group 2's
/// refit waits and gives up, and group 4 after it ran and refits. Both
/// sides of each return, at one row's distance from the first.
fn returning_rows() -> Vec<i64> {
    let mut g = vec![0; 49];
    g.extend([1, 0, 2]); // rows 49, 50, 51
    g.extend(std::iter::repeat_n(2, 20)); // rows 52-71
    g.push(3); // row 72, group 2 at 21 rows
    g.extend(std::iter::repeat_n(2, 29)); // group 2's 50th on row 101
    g.extend([4, 1, 3, 4]);
    g.extend((0..200).map(|i| [0, 1, 2, 3, 4][i % 5]));
    g
}

#[test]
fn a_finished_refit_returns_its_reservation_to_the_next_new_group() {
    let df = sequence(&returning_rows());
    let mut bank = Bank::new(vec![spec("0.025", 50)]).unwrap();
    let whole = feed(&mut bank, &df, df.height());
    assert_eq!(given_up(&bank), vec![0, 2, 0, 2, 0]);
    let notices = bank.take_notices();
    let refit: Vec<&String> = notices
        .iter()
        .filter(|n| n.contains("refit_budget"))
        .collect();
    assert_eq!(refit.len(), 1, "{notices:?}");
    assert!(
        refit[0].contains(
            "at group \"1\", its groups' refits would hold more than refit_budget = 0.025 \
             MiB at once, each group reserving 21.1 KiB until its refit has run"
        ),
        "{}",
        refit[0]
    );
    // The same at every chunking, the cuts on either side of each return
    // among them, and across a save at each of those cuts.
    for chunk in [1, 2, 3, 7, 49, 50, 51, 52, 100, 101, 102] {
        let mut b = Bank::new(vec![spec("0.025", 50)]).unwrap();
        assert!(
            feed(&mut b, &df, chunk).equals_missing(&whole),
            "chunks of {chunk}"
        );
        assert_eq!(given_up(&b), vec![0, 2, 0, 2, 0], "chunks of {chunk}");
    }
    for cut in [49, 50, 51, 52, 72, 101, 102] {
        let mut a = Bank::new(vec![spec("0.025", 50)]).unwrap();
        let mut got = feed(&mut a, &df.slice(0, cut), cut);
        let bytes = a.save_bytes().unwrap();
        let mut b = Bank::load_bytes(&bytes, Some(&[spec("0.025", 50)])).unwrap();
        let rest = df.height() - cut;
        got.vstack_mut(&feed(&mut b, &df.slice(cut as i64, rest), rest))
            .unwrap();
        assert!(got.equals_missing(&whole), "saved at row {cut}");
        assert_eq!(given_up(&b), vec![0, 2, 0, 2, 0], "saved at row {cut}");
    }
}

/// A spec that can start a group's model over keeps each reservation for
/// the bank's life: the rebuilt model refits again and needs the room back.
/// Under `restart_after_step_back` the rows of [`returning_rows`] give every
/// group after the first its refit up.
#[test]
fn a_spec_whose_models_restart_keeps_each_reservation() {
    let rows = returning_rows();
    let mut df = sequence(&rows);
    let t: Vec<f64> = (0..rows.len()).map(|i| i as f64).collect();
    df.with_column(Column::new("t".into(), t)).unwrap();
    let text = r#"{"name": "m", "model": {"type": "huber", "huber_refit_rows": 50, "refit_budget": 0.025},
        "targets": ["y", "z"], "features": ["x"], "group": "g", "half_life": "inf", "coef_every": 0,
        "clock": "t", "gap_cap": 1000.0, "restart_after_step_back": 10.0}"#;
    let s: Spec = serde_json::from_str(text).unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    feed(&mut bank, &df, df.height());
    assert_eq!(given_up(&bank), vec![0, 2, 2, 2, 2]);
}

/// Groups that arrive and leave at drawn times, under a budget of two
/// groups' reservations: which refit, and every output, are the same in one
/// chunk, in chunks of 1 and 17 rows, and across a save at a
/// drawn row. Each stream draws when each group arrives and how long its rows
/// last, so refits run at rows no test chose.
#[test]
fn drawn_arrivals_admit_the_same_groups_at_every_chunking() {
    // The seeds where more than the two groups the budget holds at once
    // refit: a reservation came back and was taken.
    let mut returned = 0;
    for seed in 0..12u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut draw = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        // 12 groups, each live for 40 to 120 rows from a drawn start, rows
        // dealt among the live ones.
        let starts: Vec<u64> = (0..12).map(|g| g * 25 + draw(30)).collect();
        let lives: Vec<u64> = (0..12).map(|_| 40 + draw(80)).collect();
        let mut rows = Vec::new();
        let mut left = lives.clone();
        let mut t = 0u64;
        while left.iter().any(|&l| l > 0) && t < 2000 {
            let live: Vec<usize> = (0..12).filter(|&g| starts[g] <= t && left[g] > 0).collect();
            if let Some(&g) = live.get(draw(live.len().max(1) as u64) as usize) {
                rows.push(g as i64);
                left[g] -= 1;
            }
            t += 1;
        }
        let df = sequence(&rows);
        let budget = "0.042"; // two groups of 21,600 bytes, not three
        let mut one = Bank::new(vec![spec(budget, 50)]).unwrap();
        let whole = feed(&mut one, &df, df.height());
        let counts = given_up(&one);
        returned += usize::from(counts.iter().filter(|&&c| c == 0).count() > 2);
        for chunk in [1, 17] {
            let mut b = Bank::new(vec![spec(budget, 50)]).unwrap();
            assert!(
                feed(&mut b, &df, chunk).equals_missing(&whole),
                "seed {seed}, chunks of {chunk}"
            );
            assert_eq!(given_up(&b), counts, "seed {seed}, chunks of {chunk}");
        }
        let cut = 1 + draw(df.height() as u64 - 2) as usize;
        let mut a = Bank::new(vec![spec(budget, 50)]).unwrap();
        let mut got = feed(&mut a, &df.slice(0, cut), 7);
        let mut b = Bank::load_bytes(&a.save_bytes().unwrap(), Some(&[spec(budget, 50)])).unwrap();
        let rest = df.height() - cut;
        got.vstack_mut(&feed(&mut b, &df.slice(cut as i64, rest), 13))
            .unwrap();
        assert!(
            got.equals_missing(&whole),
            "seed {seed}, saved at row {cut}"
        );
        assert_eq!(given_up(&b), counts, "seed {seed}, saved at row {cut}");
    }
    assert!(
        returned >= 6,
        "only {returned} of 12 seeds returned a reservation"
    );
}

/// The rows of [`frame`] for groups given as `(key, rows)`, each group's
/// rows together, in the order given.
fn runs(groups: &[(i64, usize)]) -> DataFrame {
    let g: Vec<i64> = groups
        .iter()
        .flat_map(|&(k, n)| std::iter::repeat_n(k, n))
        .collect();
    sequence(&g)
}

/// [`spec`] closing each group once a larger key arrives.
fn monotone(budget: &str) -> Spec {
    let mut s = spec(budget, 50);
    s.group_close = Some("monotone".into());
    s
}

/// The column of the first spec's output, as numbers.
fn preds(out: &DataFrame) -> Vec<Option<f64>> {
    out.column("m")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("pred_y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .collect()
}

/// A dropped group gives its reservation back (review 2026-12-05, IMP-08):
/// under a budget of one group's reservation, group 0 drops with its refit
/// still waiting on its 50 rows, and group 1, arriving after the drop,
/// refits, exactly as in a bank that never saw group 0. Before, the
/// dropped group's reservation was kept for the bank's life, and every
/// later group gave its refit up. A file saved with that reservation kept
/// is healed when it loads: the reservations of a spec that returns them
/// are those of the groups whose refits still wait.
#[test]
fn a_dropped_group_returns_its_reservation() {
    let key = |g: &str| rheon_polars::GroupKey(Some(g.into()));
    let first = runs(&[(0, 30)]);
    let then = runs(&[(1, 80)]);
    let mut fresh = Bank::new(vec![spec("0.025", 50)]).unwrap();
    let want = feed(&mut fresh, &then, then.height());
    assert_eq!(given_up(&fresh), vec![0]);
    let mut bank = Bank::new(vec![spec("0.025", 50)]).unwrap();
    feed(&mut bank, &first, first.height());
    assert_eq!(bank.drop_groups(&[key("0")], None), Ok(1));
    let dropped = bank.save_bytes().unwrap();
    let got = feed(&mut bank, &then, 7);
    assert_eq!(given_up(&bank), vec![0], "group 1 refits");
    assert_eq!(preds(&got), preds(&want));
    // the file of a bank that kept the dropped group's reservation
    let file = rmpv::decode::read_value(&mut &dropped[..]).unwrap();
    let mut v = file.clone();
    let rmpv::Value::Map(map) = &mut v else {
        panic!("a bank file is a map")
    };
    let each = 2 * rheon_polars::rheon_core::refit_reservation(1, 50, true);
    let entry = rmpv::Value::Array(vec![rmpv::Value::from(0), rmpv::Value::F64(each as f64)]);
    match map
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some("refit_reserved"))
    {
        Some((_, reserved)) => *reserved = rmpv::Value::Array(vec![entry]),
        None => map.push((
            rmpv::Value::from("refit_reserved"),
            rmpv::Value::Array(vec![entry]),
        )),
    }
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    let leaked = rheon_polars::reseal(&out);
    let mut healed = Bank::load_bytes(&leaked, Some(&[spec("0.025", 50)])).unwrap();
    assert!(
        healed.save_bytes().unwrap() == dropped,
        "healed at the load"
    );
    let got = feed(&mut healed, &then, then.height());
    assert_eq!(given_up(&healed), vec![0]);
    assert_eq!(preds(&got), preds(&want));
}

/// Under `group_close = "monotone"` a group closes at the first row of a
/// larger key, and its reservation comes back on that row: every new
/// group's first row closes every other group of the spec, so each group
/// is admitted against its own reservation alone, whatever the chunking
/// and across a save. Under a budget of one group's reservation, groups of
/// 30 rows (their refits of 50 still waiting when they close) between
/// groups of 80 (which refit) give the outputs of a bank with no budget.
/// Before, a closed group's reservation was kept for the bank's life, and
/// every group after the first gave its refit up.
#[test]
fn a_monotone_close_returns_the_closed_groups_reservation() {
    let df = runs(&[(0, 30), (1, 80), (2, 30), (3, 30), (4, 80), (5, 60)]);
    let mut free = Bank::new(vec![monotone("\"inf\"")]).unwrap();
    let want = feed(&mut free, &df, df.height());
    let mut bank = Bank::new(vec![monotone("0.025")]).unwrap();
    let whole = feed(&mut bank, &df, df.height());
    assert_eq!(preds(&whole), preds(&want));
    assert!(
        bank.take_notices()
            .iter()
            .all(|n| !n.contains("refit_budget")),
        "no group gave its refit up"
    );
    for chunk in [1, 7, 29, 30, 31, 50, 110, 111] {
        let mut b = Bank::new(vec![monotone("0.025")]).unwrap();
        assert!(
            feed(&mut b, &df, chunk).equals_missing(&whole),
            "chunks of {chunk}"
        );
    }
    for cut in [29, 30, 31, 80, 140, 171, 250] {
        let mut a = Bank::new(vec![monotone("0.025")]).unwrap();
        let mut got = feed(&mut a, &df.slice(0, cut), 13);
        let bytes = a.save_bytes().unwrap();
        let mut b = Bank::load_bytes(&bytes, Some(&[monotone("0.025")])).unwrap();
        let rest = df.height() - cut;
        got.vstack_mut(&feed(&mut b, &df.slice(cut as i64, rest), 17))
            .unwrap();
        assert!(got.equals_missing(&whole), "saved at row {cut}");
    }
    // The other side: a budget just short of one group's reservation
    // (21,600 bytes against 0.02 MiB, 20,972) admits none, at every
    // chunking, the notice raised once.
    let mut short = Bank::new(vec![monotone("0.02")]).unwrap();
    let none = feed(&mut short, &df, df.height());
    assert_ne!(preds(&none), preds(&want), "group 1's refit moves it");
    let refit: Vec<String> = short
        .take_notices()
        .into_iter()
        .filter(|n| n.contains("refit_budget"))
        .collect();
    assert_eq!(refit.len(), 1, "{refit:?}");
    assert!(refit[0].contains("at group \"0\""), "{}", refit[0]);
    for chunk in [1, 30, 31, 111] {
        let mut b = Bank::new(vec![monotone("0.02")]).unwrap();
        assert!(
            feed(&mut b, &df, chunk).equals_missing(&none),
            "short, chunks of {chunk}"
        );
    }
}

/// A `marginal`'s Huber bins reserve their refit's rows, and a refit that
/// has run gives them back, as `huber`'s does: under a budget of one
/// group's 9,120 bytes, groups of 100 rows one after another, each refit of
/// 60 rows run before the next group arrives, all refit, at every chunking.
/// Before, the bytes given back were read once the refit had run, when the
/// bins reserve nothing, so the first group's reservation was kept for the
/// bank's life and every later group gave its refit up.
#[test]
fn a_marginals_finished_refit_returns_its_reservation() {
    let df = runs(&[(0, 100), (1, 100), (2, 100)]);
    let spec = || -> Spec {
        serde_json::from_str(
            r#"{"name": "m", "model": {"type": "marginal", "bin_edges": [[-0.5, 0.5]],
                "bin_stat": "huber", "bin_refit_rows": 60, "refit_budget": 0.01},
                "targets": ["y"], "features": ["x"], "group": "g", "half_life": 50.0}"#,
        )
        .unwrap()
    };
    let mut free = Bank::new(vec![spec()]).unwrap();
    let whole = feed(&mut free, &df, df.height());
    assert_eq!(given_up(&free), vec![0, 0, 0]);
    assert!(
        free.take_notices()
            .iter()
            .all(|n| !n.contains("refit_budget"))
    );
    for chunk in [1, 7, 60, 61, 100, 101] {
        let mut b = Bank::new(vec![spec()]).unwrap();
        assert!(
            feed(&mut b, &df, chunk).equals_missing(&whole),
            "chunks of {chunk}"
        );
        assert_eq!(given_up(&b), vec![0, 0, 0], "chunks of {chunk}");
    }
}

/// [`spec`] that keeps each reservation for the bank's life: it resets a
/// group's model on drift, which would refit again.
fn keeping(budget: &str) -> Spec {
    let mut s = spec(budget, 50);
    s.emit_drift = true;
    s.drift_action = Some("reset".into());
    s
}

/// Under a spec that keeps each reservation for the bank's life, a dropped
/// group gives its reservation back too (task 630's follow-up): it was kept
/// because a group's model rebuilt refits again, and a dropped group cannot
/// rebuild. Under a budget of one group's reservation, group 0 refits and
/// is dropped, and group 1 then refits as in a bank that never saw group 0;
/// not dropped, group 0 keeps the budget, and group 1 gives its refit up.
/// The figure given back is what a fresh group of the spec reserves, which
/// is what the group reserved as it first appeared, its refit run or not.
#[test]
fn a_dropped_group_returns_a_kept_reservation() {
    let key = |g: &str| rheon_polars::GroupKey(Some(g.into()));
    let first = runs(&[(0, 80)]);
    let then = runs(&[(1, 80)]);
    let mut fresh = Bank::new(vec![keeping("0.025")]).unwrap();
    let want = feed(&mut fresh, &then, then.height());
    assert_eq!(given_up(&fresh), vec![0]);
    let mut kept = Bank::new(vec![keeping("0.025")]).unwrap();
    feed(&mut kept, &first, first.height());
    feed(&mut kept, &then, 7);
    assert_eq!(given_up(&kept), vec![0, 2], "group 0 holds the budget");
    let mut bank = Bank::new(vec![keeping("0.025")]).unwrap();
    feed(&mut bank, &first, first.height());
    assert_eq!(bank.drop_groups(&[key("0")], None), Ok(1));
    let got = feed(&mut bank, &then, 7);
    assert_eq!(given_up(&bank), vec![0], "group 1 refits");
    assert_eq!(preds(&got), preds(&want));
}

/// The same spec under `group_close = "monotone"`: each new group's first
/// row closes every other group, which gives its kept reservation back, so
/// the new group is admitted against its own alone, at every chunking,
/// as under a spec that returns its reservations.
#[test]
fn a_monotone_close_returns_a_kept_reservation_at_every_chunking() {
    let close = |budget: &str| {
        let mut s = keeping(budget);
        s.group_close = Some("monotone".into());
        s
    };
    let df = runs(&[(0, 30), (1, 80), (2, 30), (3, 30), (4, 80), (5, 60)]);
    let mut free = Bank::new(vec![close("\"inf\"")]).unwrap();
    let want = feed(&mut free, &df, df.height());
    for chunk in [1, 7, 29, 30, 31, 50, 110, 111, df.height()] {
        let mut b = Bank::new(vec![close("0.025")]).unwrap();
        let got = feed(&mut b, &df, chunk);
        assert_eq!(preds(&got), preds(&want), "chunks of {chunk}");
    }
}
