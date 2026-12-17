//! One counter for a group's parts that refuse at its cap (task 611): the
//! parts that stop the bank at the row past the cap -- a window or refit
//! buffer over a span of the clock, a conformal p-value ring over a span,
//! the calibration's clock rings, the rows held for their labels -- are held
//! together to what the settings and the allotments leave, where an even
//! split held each to its share. The split's condition was sufficient, the
//! counter's is the condition itself, so it only loosens.
//!
//! Each threshold is located from the stream itself, row by row, and held
//! on both sides of it: at the peak the group's parts reach, the stream
//! runs; one byte below it, the row that reaches the peak is refused, at
//! every chunking, on one thread and on many, with the pre-pass and without.

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_polars::{Bank, Spec};

/// A stream on a clock `t` of `n` rows: steps of a third to two units, a
/// burst of rows a hundredth of a unit apart from `burst.0` for `burst.1`
/// rows, and after it, from row `gap_from`, rows `gap` units apart; `y` a
/// linear function of `x` with noise.
fn stream(n: usize, burst: (usize, usize), gap_from: usize, gap: f64) -> DataFrame {
    let mut t = Vec::with_capacity(n);
    let mut at = 0.0;
    for i in 0..n {
        at += if (burst.0..burst.0 + burst.1).contains(&i) {
            0.01
        } else if i >= gap_from {
            gap
        } else {
            [0.3, 1.0, 2.0, 0.7][i % 4]
        };
        t.push(at);
    }
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| 1.0 + 2.0 * v + 0.3 * (i as f64 * 1.7).cos())
        .collect();
    df!("t" => t, "x" => x, "y" => y).unwrap()
}

/// `rls` over a half-life grid of eight, each instance with a conformal
/// p-value ring over ten of its half-lives: the shortest ring holds a few
/// rows, the longest hundreds. With `cap`, a `max_state_bytes`.
fn grid(cap: Option<u64>) -> Spec {
    let cap = cap.map_or_else(String::new, |c| format!(r#""max_state_bytes": {c}, "#));
    serde_json::from_str(&format!(
        r#"{{"name": "g", "model": {{"type": "rls"}}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 1e9,
            "half_life": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
            "emit_conformal_p": true, {cap}"min_weight": 2.0}}"#
    ))
    .unwrap()
}

/// The group's parts' bytes after each row, fed one row at a time.
fn sums(spec: &Spec, df: &DataFrame) -> Vec<u64> {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    (0..df.height())
        .map(|i| {
            bank.fit_predict(&df.slice(i as i64, 1)).unwrap();
            bank.counter_bytes_by_group(0)[0]
        })
        .collect()
}

/// The first row of the chunk a bank of `spec` refused, fed in chunks of
/// `chunk` rows, and the refusal; with `prepass` off the run's own guard
/// stops the bank, which is then broken. `None` where it took every row.
fn refused(
    spec: &Spec,
    df: &DataFrame,
    chunk: usize,
    prepass: bool,
    threads: usize,
) -> Option<(usize, String)> {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    bank.set_window_prepass(prepass);
    bank.set_threads(Some(threads)).unwrap();
    let mut at = 0;
    while at < df.height() {
        let n = chunk.min(df.height() - at);
        if let Err(e) = bank.fit_predict(&df.slice(at as i64, n)) {
            assert_eq!(bank.is_broken(), !prepass, "{e}");
            if prepass {
                bank.save_bytes()
                    .expect("a refused chunk leaves the bank as it was");
            }
            return Some((at, e.to_string()));
        }
        at += n;
    }
    None
}

/// The peak of `sums` and the first row it is reached at.
fn peak(s: &[u64]) -> (u64, usize) {
    let top = *s.iter().max().unwrap();
    (top, s.iter().position(|&b| b == top).unwrap())
}

/// Test 1 (an unbalanced grid) and test 2 (the same row however it is run):
/// the longest ring holds far more than an eighth of the group's peak, so
/// an even split of the peak refused it; the counter takes the stream at
/// the peak, and refuses one byte below it at the row that reaches it.
#[test]
fn an_unbalanced_grid_runs_at_its_peak_and_is_refused_one_byte_below() {
    let df = stream(1500, (0, 0), usize::MAX, 0.0);
    let s = sums(&grid(Some(64 << 20)), &df);
    let (top, at) = peak(&s);
    let at_peak = grid(Some(top));
    assert_eq!(
        at_peak.counter().unwrap().cap,
        top,
        "no settings, no allotments"
    );
    let ring = at_peak.conformal_p_per_ring_cap();
    assert_eq!(ring, top, "each ring held to the counter's line");
    // Under the split each ring was held to an eighth of what the rings
    // share: the longest alone passes that well before the peak.
    assert!(
        s.iter().any(|&b| b > top / 8),
        "the split would have taken this stream"
    );
    for chunk in [1, 7, 60, 1500] {
        for prepass in [true, false] {
            for threads in [1, 4] {
                assert_eq!(
                    refused(&at_peak, &df, chunk, prepass, threads),
                    None,
                    "chunk {chunk}, prepass {prepass}, threads {threads}"
                );
                let below = grid(Some(top - 1));
                let (from, e) = refused(&below, &df, chunk, prepass, threads)
                    .unwrap_or_else(|| panic!("chunk {chunk}: never refused"));
                assert!(
                    from <= at && at < from + chunk,
                    "chunk {chunk}, prepass {prepass}, threads {threads}: refused from {from}, \
                     the peak at {at}: {e}"
                );
                assert!(e.contains("refuse at the cap"), "{e}");
                assert!(
                    e.contains(&format!("raise max_state_bytes to at least {top}")),
                    "{e}"
                );
                if prepass {
                    assert!(e.contains("learned none of it"), "{e}");
                } else {
                    assert!(
                        e.contains("stopped after learning part of the chunk"),
                        "{e}"
                    );
                }
            }
        }
    }
}

/// Test 3: a burst fills the rings and the rows after it, far apart, empty
/// them, so the group's sum passes the line and falls back inside one run:
/// refused at the row it passes, however the stream is cut, though the run
/// ends far below the line.
#[test]
fn a_sum_that_passes_the_line_and_falls_back_within_a_run_is_refused() {
    let df = stream(1200, (500, 400), 900, 5000.0);
    let s = sums(&grid(Some(64 << 20)), &df);
    let (top, at) = peak(&s);
    assert!((500..900).contains(&at), "the peak in the burst, at {at}");
    assert!(
        *s.last().unwrap() < top / 4,
        "the run ends far below the peak: {} of {top}",
        s.last().unwrap()
    );
    for chunk in [1, 13, 1200] {
        for prepass in [true, false] {
            assert_eq!(refused(&grid(Some(top)), &df, chunk, prepass, 4), None);
            let (from, e) = refused(&grid(Some(top - 1)), &df, chunk, prepass, 4)
                .unwrap_or_else(|| panic!("chunk {chunk}: never refused"));
            assert!(
                from <= at && at < from + chunk,
                "chunk {chunk}: refused from {from}, the peak at {at}: {e}"
            );
        }
    }
}

/// The group's notice, at half the line: said once, by the group, at the
/// first row past half, with no part's own notice beside it; and none for
/// a stream that stays under half.
#[test]
fn the_group_says_its_notice_once_at_half_the_line() {
    let df = stream(1500, (0, 0), usize::MAX, 0.0);
    let s = sums(&grid(Some(64 << 20)), &df);
    let (top, _) = peak(&s);
    let line = 2 * top - 2;
    let first = s.iter().position(|&b| 2 * b > line).unwrap();
    for chunk in [1, 60, 1500] {
        let mut bank = Bank::new(vec![grid(Some(line))]).unwrap();
        let mut said = Vec::new();
        let mut at = 0;
        let mut when = None;
        while at < df.height() {
            let n = chunk.min(df.height() - at);
            bank.fit_predict(&df.slice(at as i64, n)).unwrap();
            let taken = bank.take_notices();
            if when.is_none() && taken.iter().any(|t| t.contains("the group's state")) {
                when = Some(at);
            }
            said.extend(taken);
            at += n;
        }
        let group: Vec<_> = said
            .iter()
            .filter(|n| n.contains("the group's state"))
            .collect();
        assert_eq!(group.len(), 1, "chunk {chunk}: {said:#?}");
        assert!(
            said.iter()
                .all(|n| !n.contains("past half of max_state_bytes")),
            "a part's own notice: {said:#?}"
        );
        let when = when.unwrap();
        assert!(
            when <= first && first < when + chunk,
            "chunk {chunk}: said with the chunk from {when}, first past half at {first}"
        );
    }
    let mut quiet = Bank::new(vec![grid(Some(4 * top))]).unwrap();
    quiet.fit_predict(&df).unwrap();
    assert!(
        quiet
            .take_notices()
            .iter()
            .all(|n| !n.contains("the group's state"))
    );
}

/// Test 4 (monotonicity at the call): over every kind that takes the cap,
/// beside each other part, a counter gives each part at least the share
/// the even split gave it, so every spec the split admitted is admitted.
#[test]
fn the_counter_gives_every_part_at_least_the_split_s_share() {
    let kinds = [
        r#"{"type": "huber", "huber_refit_span": 30.0}"#,
        r#"{"type": "isotonic", "window_size": 30.0}"#,
        r#"{"type": "isotonic", "window_rows": 30}"#,
        r#"{"type": "expectile", "expectile": 0.9, "window_size": 30.0}"#,
        r#"{"type": "glm", "refit_span": 30.0}"#,
        r#"{"type": "rls"}"#,
        r#"{"type": "holt"}"#,
        r#"{"type": "dist_fit", "quantiles": [0.5]}"#,
    ];
    let extras = [
        r#""emit_conformal_p": true, "#,
        r#""embargo": 5.0, "#,
        r#""emit_conformal_p": true, "embargo": 5.0, "emit_calibration": true, "#,
        r#""emit_conformal_p": true, "conformal_p_window_rows": 50, "#,
    ];
    let mut active = 0;
    for model in kinds {
        for extra in extras {
            for hl in ["50.0", "[25.0, 50.0, 100.0]"] {
                let features = if model.contains("dist_fit") || model.contains("holt") {
                    "[]"
                } else {
                    r#"["x"]"#
                };
                let text = format!(
                    r#"{{"name": "s", "model": {model}, "targets": ["y"], "features": {features},
                        "clock": "t", "gap_cap": 1e9, "half_life": {hl}, {extra}
                        "max_state_bytes": 4194304}}"#
                );
                let Ok(mut spec) = serde_json::from_str::<Spec>(&text) else {
                    continue;
                };
                if spec.check().is_err() {
                    continue;
                }
                let Some(c) = spec.counter() else { continue };
                active += 1;
                let share = spec.part_cap().unwrap();
                let ctx = format!("{model} {extra} {hl}");
                if let Some(cap) = spec.model_state_cap() {
                    assert!(cap >= share, "{ctx}: model {cap} under {share}");
                }
                if spec.conformal_p_clocked() {
                    assert!(spec.conformal_p_per_ring_cap() >= share, "{ctx}: rings");
                    assert_eq!(spec.conformal_p_per_ring_cap(), c.cap, "{ctx}");
                }
                if spec.uses_calibration_clock_hac() {
                    assert_eq!(spec.calibration_clock_per_slot_cap(), c.cap, "{ctx}");
                }
                assert!(c.cap >= share, "{ctx}: the line {} under {share}", c.cap);
                Bank::new(vec![spec.clone()]).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            }
        }
    }
    assert!(active > 20, "{active} specs with a counter");
}

/// Test 5: a part whose cap changes what it computes keeps a fixed
/// allotment. `glm`'s default refit of its first rows doubles while its cap
/// has room, so its outputs depend on its room: beside conformal p-value
/// rings of one span or another and the rows an embargo holds, which the
/// counter holds, its outputs are those of the same model alone at its
/// allotment, whatever the rings hold.
#[test]
fn a_part_that_degrades_keeps_its_allotment_whatever_its_siblings_hold() {
    let mut df = stream(800, (0, 0), usize::MAX, 0.0);
    // A count whose rate rises with `x`, for the default Poisson family.
    let c: Vec<f64> = (0..800)
        .map(|i| {
            ((0.5 + 0.8 * (i as f64 * 0.37).sin()).exp() * (1.0 + 0.4 * (i as f64 * 2.3).cos()))
                .round()
        })
        .collect();
    df.with_column(Series::new("c".into(), c).into()).unwrap();
    let spec = |extra: &str, cap: u64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "d", "model": {{"type": "glm"}},
                "targets": ["c"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": 200.0, {extra}"max_state_bytes": {cap}}}"#
        ))
        .unwrap()
    };
    let fields = |s: &Spec| -> Option<Vec<Series>> {
        let mut bank = Bank::new(vec![s.clone()]).ok()?;
        let out = bank.fit_predict(&df).ok()?;
        Some(
            out[0]
                .struct_()
                .unwrap()
                .fields_as_series()
                .into_iter()
                .filter(|f| !f.name().contains("conformal_p"))
                .collect(),
        )
    };
    let rings = |w: f64| {
        format!(r#""emit_conformal_p": true, "conformal_p_window_size": {w}, "embargo": 3.0, "#)
    };
    // The same model with the same embargo and no rings, its held rows a
    // part its setting sizes, at a cap whose share for the model is `a`.
    let alone = |a: u64| -> Spec {
        let held = r#""embargo": 3.0, "max_held_rows": 12, "#;
        let part = spec(held, 1 << 24).held_rows_part().unwrap();
        spec(held, a + part)
    };
    // The least cap of a few at which the allotment binds the refit -- at a
    // wider one it holds more rows, and the fit is another -- and every
    // stream runs.
    let mut found = None;
    for cap in [
        3000_u64, 4000, 5000, 6000, 8000, 10_000, 12_000, 16_000, 20_000,
    ] {
        let near = spec(&rings(20.0), cap);
        let far = spec(&rings(60.0), cap);
        let Some(allotment) = near.model_state_cap() else {
            continue;
        };
        let (Some(n), Some(f), Some(want), Some(wider)) = (
            fields(&near),
            fields(&far),
            fields(&alone(allotment)),
            fields(&alone(8 * allotment)),
        ) else {
            continue;
        };
        if want.iter().zip(&wider).any(|(a, b)| !a.equals_missing(b)) {
            found = Some((near, far, allotment, n, f, want));
            break;
        }
    }
    let (near, far, allotment, n, f, want) =
        found.expect("a cap at which the allotment binds the refit");
    let (Some(cn), Some(cf)) = (near.counter(), far.counter()) else {
        panic!("glm beside rings and held rows has a counter");
    };
    assert!(
        !cn.models && !cf.models,
        "an adaptive refit keeps an allotment"
    );
    assert_eq!(far.model_state_cap(), Some(allotment));
    assert_eq!(alone(allotment).model_state_cap(), Some(allotment));
    for got in [n, f] {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!(a.equals_missing(b), "{} moved", a.name());
        }
    }
}

/// Fable's 611-4: an instance whose settings-sized part fits in what is
/// left over the instances alone builds, where the even split, which also
/// charged the rings a share, refused it; one byte less is refused at the
/// call, naming the group's total.
#[test]
fn a_grid_beside_rings_builds_within_what_is_left_over_its_instances() {
    let make = |hl: &str, extra: &str, cap: u64| -> Result<Bank, String> {
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "i", "model": {{"type": "isotonic", "window_size": 30.0}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": {hl}, {extra}"max_state_bytes": {cap}}}"#
        ))
        .unwrap();
        Bank::new(vec![spec])
    };
    // The least cap one instance builds under, alone.
    let (mut lo, mut hi) = (1u64, 1u64 << 26);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if make("50.0", "", mid).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let need = lo;
    assert!(need > rheon_core::CONFORMAL_P_FIXED_BYTES, "{need}");
    let rings = 2 * rheon_core::CONFORMAL_P_FIXED_BYTES;
    let total = 2 * need + rings;
    let p = r#""emit_conformal_p": true, "#;
    make("[50.0, 100.0]", p, total).unwrap();
    // The split charged the rings a share: a third of the total each.
    assert!(
        total / 3 < need,
        "the split refused it: {} < {need}",
        total / 3
    );
    let e = make("[50.0, 100.0]", p, total - 1).err().unwrap();
    assert!(
        e.contains(&format!("max_state_bytes to at least {total}")),
        "{e}"
    );
}

/// A child that reads its parent's coefficients (`prior_from`) over the
/// grid of [`grid`], at `cap`, beside its plain parent.
fn reader(cap: Option<u64>) -> Vec<Spec> {
    let cap = cap.map_or_else(String::new, |c| format!(r#""max_state_bytes": {c}, "#));
    vec![
        serde_json::from_str(
            r#"{"name": "p", "model": {"type": "ewridge", "ridge": 0.1},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": 50.0}"#,
        )
        .unwrap(),
        serde_json::from_str(&format!(
            r#"{{"name": "c", "model": {{"type": "ewridge", "ridge": 0.1,
                "prior_from": "p", "prior_weight": 5.0}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
                "emit_conformal_p": true, {cap}"min_weight": 2.0}}"#
        ))
        .unwrap(),
    ]
}

/// A reader at risk on its counter: the pre-pass replays its parent's
/// rows on copies to make the chunk's priors, then runs its own copy, which
/// stops at the row its group's parts pass the line. The row is the one the
/// run's own guard stops at without the pre-pass, at every chunking.
#[test]
fn a_reader_on_its_counter_is_refused_at_the_same_row_with_its_parent_replayed() {
    let df = stream(900, (0, 0), usize::MAX, 0.0);
    let mut bank = Bank::new(reader(Some(64 << 20))).unwrap();
    let s: Vec<u64> = (0..df.height())
        .map(|i| {
            bank.fit_predict(&df.slice(i as i64, 1)).unwrap();
            bank.counter_bytes_by_group(1)[0]
        })
        .collect();
    let (top, at) = peak(&s);
    let run = |cap: u64, chunk: usize, prepass: bool, threads: usize| {
        let mut bank = Bank::new(reader(Some(cap))).unwrap();
        bank.set_window_prepass(prepass);
        bank.set_threads(Some(threads)).unwrap();
        let mut from = 0;
        while from < df.height() {
            let n = chunk.min(df.height() - from);
            if let Err(e) = bank.fit_predict(&df.slice(from as i64, n)) {
                assert_eq!(bank.is_broken(), !prepass, "{e}");
                return Some((from, e.to_string()));
            }
            from += n;
        }
        None
    };
    for chunk in [1, 11, 900] {
        for prepass in [true, false] {
            for threads in [1, 4] {
                assert_eq!(run(top, chunk, prepass, threads), None);
                let (from, e) = run(top - 1, chunk, prepass, threads)
                    .unwrap_or_else(|| panic!("chunk {chunk}: never refused"));
                assert!(
                    from <= at && at < from + chunk,
                    "chunk {chunk}, prepass {prepass}, threads {threads}: refused from \
                     {from}, the peak at {at}: {e}"
                );
                assert!(e.contains("parts that refuse at the cap"), "{e}");
                assert!(e.contains(r#"spec "c""#), "{e}");
            }
        }
    }
}

/// `drain_to` learns the rows whose wait has run out outside a chunk: each
/// released row leaves the rows held for their labels and enters every
/// instance's window, so where the instances take more than a held row
/// gives back the group's parts pass the line with no row fed. The drain
/// is held to the counter as a chunk is: refused whole, the bank as it was,
/// one byte below the sum it reaches, and taken at that sum.
#[test]
fn a_drain_that_takes_the_group_past_its_line_is_refused_whole() {
    // Sixteen isotonic instances over a window longer than the stream,
    // each keeping every distinct `x` a released row brings.
    let spec = |cap: u64| -> Spec {
        let hl: Vec<String> = (0..16).map(|i| format!("{}.0", 100 + 20 * i)).collect();
        serde_json::from_str(&format!(
            r#"{{"name": "d", "model": {{"type": "isotonic", "window_size": 1000.0}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": [{}], "embargo": 400.0, "max_state_bytes": {cap}}}"#,
            hl.join(", ")
        ))
        .unwrap()
    };
    let df = stream(600, (0, 0), usize::MAX, 0.0);
    let end = df.column("t").unwrap().f64().unwrap().max().unwrap();
    let to = rheon_core::ClockValue::F64(end + 401.0);
    // The sum the stream reaches as fed, and after the drain.
    let mut bank = Bank::new(vec![spec(64 << 20)]).unwrap();
    let mut fed = 0;
    for i in 0..df.height() {
        bank.fit_predict(&df.slice(i as i64, 1)).unwrap();
        fed = fed.max(bank.counter_bytes_by_group(0)[0]);
    }
    assert!(bank.drain_to(to).unwrap() > 0, "rows were held");
    let drained = bank.counter_bytes_by_group(0)[0];
    assert!(
        drained > fed,
        "the drain reaches past the stream's own peak: {drained} against {fed}"
    );
    for chunk in [1, 600] {
        let feed = |cap: u64| {
            let mut bank = Bank::new(vec![spec(cap)]).unwrap();
            let mut from = 0;
            while from < df.height() {
                let n = chunk.min(df.height() - from);
                bank.fit_predict(&df.slice(from as i64, n)).unwrap();
                from += n;
            }
            bank
        };
        let mut at = feed(drained);
        assert!(at.drain_to(to).unwrap() > 0, "chunk {chunk}");
        assert_eq!(at.counter_bytes_by_group(0)[0], drained, "chunk {chunk}");
        let mut below = feed(drained - 1);
        let saved = below.save_bytes().unwrap();
        let e = below.drain_to(to).unwrap_err().to_string();
        assert!(
            e.contains("parts that refuse at the cap"),
            "chunk {chunk}: {e}"
        );
        assert!(
            e.contains(&format!("{drained} bytes together")),
            "chunk {chunk}: {e}"
        );
        assert!(!below.is_broken(), "chunk {chunk}");
        assert_eq!(
            below.save_bytes().unwrap(),
            saved,
            "chunk {chunk}: untouched"
        );
    }
}
