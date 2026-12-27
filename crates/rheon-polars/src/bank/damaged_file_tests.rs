//! A state file re-encoded with one field changed, everything else what
//! a real save wrote (task 160, PA1 and PA2): refused at load, never a
//! panic at load or at the first read after it. Beside them, what a file
//! keeps that it should not: a dropped group's PCA continuity (PA7) and the
//! key order of a refused chunk (PA9). A file of their own, keeping bank.rs
//! under `tests/test_repo_hygiene.py`'s 250 KB cap for a source file.
use super::{BankFile, GroupKey};
use crate::{Bank, Spec};
use polars::prelude::*;

fn spec(json: &str) -> Spec {
    serde_json::from_str(json).unwrap()
}

fn ridge() -> Spec {
    spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0}"#,
    )
}

fn frame() -> DataFrame {
    df!(
        "g" => ["a", "b", "a", "b", "a", "b"],
        "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y" => [2.0, 4.1, 6.0, 8.2, 10.0, 12.1]
    )
    .unwrap()
}

/// The file of a bank whose key 1 closed when key 2 arrived, its row
/// still waiting in the queue.
fn closing() -> (Spec, Vec<u8>) {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0,
            "group_close": "monotone"}"#,
    );
    let df = df!(
        "g" => [1i64, 1, 1, 1, 2, 2, 2, 2],
        "x" => [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        "y" => [2.0, 4.1, 6.0, 8.2, 2.0, 4.0, 6.1, 8.0]
    )
    .unwrap();
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&df).unwrap();
    (s, bank.save_bytes().unwrap())
}

/// The file with `edit` made, sealed again: the checksum would refuse any
/// edit first, and these tests hold the checks behind it, which a file
/// edited and sealed on purpose still meets.
fn reencoded(bytes: &[u8], edit: impl FnOnce(&mut BankFile)) -> Vec<u8> {
    let mut file: BankFile = rmp_serde::from_slice(bytes).unwrap();
    edit(&mut file);
    crate::reseal(&rmp_serde::to_vec_named(&file).unwrap())
}

/// PA1: `states` holds one list per spec. One more panicked at load,
/// with the caller's specs and without; one fewer loaded and forgot
/// every group of the spec it lost.
#[test]
fn a_file_whose_states_do_not_match_its_specs_is_refused() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let more = reencoded(&bytes, |f| f.states.push(f.states[0].clone()));
    let fewer = reencoded(&bytes, |f| f.states.clear());
    for (what, b) in [("one more", &more), ("one fewer", &fewer)] {
        for expected in [None, Some(&specs[..])] {
            let err = Bank::load_bytes(b, expected)
                .err()
                .unwrap_or_else(|| panic!("{what}: loaded"));
            assert!(
                err.contains("damaged") && err.contains("states"),
                "{what}: {err}"
            );
        }
    }
    assert!(Bank::load_bytes(&bytes, Some(&specs)).is_ok());
}

/// Task 176: a row held under `embargo` keeps its place on the elapsed
/// clock, which its release is measured from. A file whose held row has
/// none is refused at load, rather than left to hold the row for good.
#[test]
fn a_held_row_without_its_place_on_the_elapsed_clock_is_refused() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0, "embargo": 2}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let damaged = reencoded(&bytes, |f| {
        let held = &mut f.states[0][0].1.persisted.pending;
        assert!(!held.is_empty(), "the group holds rows");
        held[0].arrived = None;
    });
    let err = Bank::load_bytes(&damaged, None).err().expect("loaded");
    assert!(
        err.contains("the rows it holds to learn later do not match"),
        "{err}"
    );
    assert!(Bank::load_bytes(&bytes, None).is_ok());
}

/// A held-rows clock is kept, one per model instance, by a stream with an
/// `embargo`, and by no other. A schema-14 file had none, and its loader
/// rebuilt it from the rows still held, until the minimum schema passed it
/// (docs/PLAN.md tasks 198 and 194-202): one of the wrong length is
/// refused, as is one beside a spec that keeps none.
#[test]
fn a_held_rows_clock_of_the_wrong_length_is_refused() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0, "embargo": 2}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    for (what, edit) in [
        ("none", (|c: &mut Vec<f64>| c.clear()) as fn(&mut Vec<f64>)),
        ("one too many", |c: &mut Vec<f64>| c.push(0.0)),
    ] {
        let damaged = reencoded(&bytes, |f| {
            edit(&mut f.states[0][0].1.persisted.pending_clock)
        });
        let err = Bank::load_bytes(&damaged, None).err().expect(what);
        assert!(
            err.contains("the clock of the rows it holds"),
            "{what}: {err}"
        );
    }
    let mut plain = Bank::new(vec![ridge()]).unwrap();
    plain.fit_predict(&frame()).unwrap();
    let damaged = reencoded(&plain.save_bytes().unwrap(), |f| {
        f.states[0][0].1.persisted.pending_clock = vec![0.0];
    });
    let err = Bank::load_bytes(&damaged, None).err().expect("no embargo");
    assert!(err.contains("the clock of the rows it holds"), "{err}");
    assert!(Bank::load_bytes(&bytes, None).is_ok());
}

/// A row held under `embargo` is learned at its release with the values the
/// file holds, where none of the bank's checks on a row ran: a feature or a
/// target that is not a usable number, a weight that is not one or is below
/// 0, a step that is not finite, below 0 or past `gap_cap` loaded, and
/// reached the models as no live row can -- `clock.rs`'s "no model ever
/// receives a non-finite step" with it (review 2026-10-06, PB4).
#[test]
fn a_held_row_whose_values_the_bank_never_sends_is_refused() {
    use crate::stream::PendingRow;
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "clock": "t", "gap_cap": 10.0,
            "half_life": 5.0, "embargo": 2.0}"#,
    );
    let df = df!(
        "g" => ["a", "b", "a", "b", "a", "b"],
        "t" => [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
        "x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y" => [2.0, 4.1, 6.0, 8.2, 10.0, 12.1]
    )
    .unwrap();
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&df).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let specs = std::slice::from_ref(&s);
    assert!(Bank::load_bytes(&bytes, Some(specs)).is_ok(), "as saved");
    type Damage<'a> = (&'a str, &'a dyn Fn(&mut PendingRow));
    let damage: [Damage; 10] = [
        ("a NaN feature", &|r| r.xs[0] = f64::NAN),
        ("an infinite feature", &|r| r.xs[0] = f64::INFINITY),
        ("a feature past the input bound", &|r| r.xs[0] = 1e101),
        ("a NaN target", &|r| r.ys[0] = Some(f64::NAN)),
        ("a NaN weight", &|r| r.w = f64::NAN),
        ("a negative weight", &|r| r.w = -1.0),
        ("a negative step", &|r| r.d_clock = -3.0),
        ("an infinite step", &|r| r.d_clock = f64::INFINITY),
        ("a NaN step", &|r| r.d_clock = f64::NAN),
        ("a step past gap_cap", &|r| r.d_clock = 11.0),
    ];
    for (what, f) in damage {
        let b = reencoded(&bytes, |file| {
            let held = &mut file.states[0][0].1.persisted.pending;
            assert!(!held.is_empty(), "the group holds rows");
            f(&mut held[0]);
        });
        let err = Bank::load_bytes(&b, Some(specs))
            .err()
            .unwrap_or_else(|| panic!("{what}: loaded"));
        assert!(
            err.contains("of those it holds to learn later") && err.contains("damaged"),
            "{what}: {err}"
        );
    }
}

/// The stream's residual quantile sketches are held to their own shape as
/// `ew_cov`'s is: a level pointer outside the buckets loaded, and the next
/// residual's `add` indexed past them (CB2's class in the stream, review
/// 2026-10-06; `EwQuantile::reset` then needs no `expect`).
#[test]
fn a_residual_sketch_of_the_wrong_shape_is_refused() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0,
            "resid_quantiles": [0.5, 0.9]}"#,
    );
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let specs = std::slice::from_ref(&s);
    assert!(Bank::load_bytes(&bytes, Some(specs)).is_ok(), "as saved");
    let damaged = reencoded(&bytes, |file| {
        let q = &mut file.states[0][0].1.persisted.resid_q[0][0];
        let mut v = serde_json::to_value(&*q).unwrap();
        v["at"] = serde_json::json!([-60_000, -60_000]);
        *q = serde_json::from_value(v).unwrap();
    });
    match Bank::load_bytes(&damaged, Some(specs)) {
        Err(err) => assert!(err.contains("residual quantiles"), "{err}"),
        Ok(mut back) => {
            let read = back.fit_predict(&frame());
            panic!("a sketch pointing outside its buckets loaded: {read:?}");
        }
    }
}

/// The stream's `emit_metrics` accumulators were taken on their count
/// alone, so a file whose joint moments were a value short loaded, and the
/// next scored row indexed past them in `EwCov::update` (review round 5,
/// C2). Held to their shape, as the sketches are.
#[test]
fn a_metrics_accumulator_of_the_wrong_shape_is_refused() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0,
            "emit_metrics": true}"#,
    );
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let specs = std::slice::from_ref(&s);
    assert!(Bank::load_bytes(&bytes, Some(specs)).is_ok(), "as saved");
    for field in ["m", "c", "m_lo"] {
        let damaged = reencoded(&bytes, |file| {
            let m = &mut file.states[0][0].1.persisted.metrics[0][0];
            let mut v = serde_json::to_value(&*m).unwrap();
            let short = v["joint"][field].as_array_mut().unwrap();
            assert!(short.pop().is_some(), "{field} holds a value");
            *m = serde_json::from_value(v).unwrap();
        });
        match Bank::load_bytes(&damaged, Some(specs)) {
            Err(err) => assert!(err.contains("metrics"), "{field}: {err}"),
            Ok(mut back) => {
                let read = back.fit_predict(&frame());
                panic!("{field}: a metrics accumulator a value short loaded: {read:?}");
            }
        }
    }
}

/// A metrics slot whose mean squared error is past the largest double is no
/// damage in a file of 2.2.0, which let two finite squares add up to it,
/// saved it and refused it: it loads with the one its joint moments hold, and
/// goes on. In a file of this build it is damage.
#[test]
fn a_metrics_slot_of_2_2_0_takes_its_lost_mse_from_its_moments() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0,
            "emit_metrics": true}"#,
    );
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    // Rows off any line, so that a prediction has missed.
    let n = 40u32;
    let rows = df!(
        "g" => (0..n).map(|i| ["a", "b"][i as usize % 2]).collect::<Vec<_>>(),
        "x" => (0..n).map(|i| f64::from(i * 7 % 11)).collect::<Vec<_>>(),
        "y" => (0..n).map(|i| f64::from(i * 5 % 13)).collect::<Vec<_>>()
    )
    .unwrap();
    bank.fit_predict(&rows).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let specs = std::slice::from_ref(&s);
    let mse = |m: &rheon_core::SlotMetrics| -> f64 {
        serde_json::to_value(m).unwrap()["mse"].as_f64().unwrap()
    };
    let lost = |schema: u32| {
        reencoded(&bytes, |file| {
            let stream = &mut file.states[0][0].1;
            for m in &mut stream.models {
                m.schema_version = schema;
            }
            let m = &mut stream.persisted.metrics[0][0];
            let held = mse(m).to_be_bytes();
            let mut raw = rmp_serde::to_vec(&*m).unwrap();
            let at: Vec<usize> = (0..raw.len() - 7)
                .filter(|&i| raw[i..i + 8] == held)
                .collect();
            assert_eq!(at.len(), 1, "one field holds the mean");
            raw[at[0]..at[0] + 8].copy_from_slice(&f64::INFINITY.to_be_bytes());
            *m = rmp_serde::from_slice(&raw).unwrap();
        })
    };
    let err = Bank::load_bytes(&lost(rheon_core::SCHEMA_VERSION), Some(specs))
        .err()
        .expect("a damaged slot of this build loaded");
    assert!(err.contains("metrics"), "{err}");
    let mut again = Bank::load_bytes(&lost(75), Some(specs)).unwrap();
    let slots = |b: &Bank| {
        let mut n = vec![];
        reencoded(&b.save_bytes().unwrap(), |file| {
            n = file.states[0]
                .iter()
                .map(|(_, s)| s.persisted.metrics[0][0].clone())
                .collect();
        });
        n
    };
    let (whole, mended) = (slots(&bank), slots(&again));
    assert!(mse(&whole[0]) > 0.0 && whole[0].n_eff() > 0.0, "{whole:?}");
    assert!((mse(&mended[0]) / mse(&whole[0]) - 1.0).abs() < 1e-13);
    assert_eq!(mended[0].n_eff(), whole[0].n_eff());
    assert_eq!(mended[0].ic(), whole[0].ic());
    assert_eq!(mended[0].hit_rate(), whole[0].hit_rate());
    assert_eq!(
        mended[1..],
        whole[1..],
        "the other group's slot is as saved"
    );
    again.fit_predict(&rows).unwrap();
}

/// The decay time is kept per model instance by every file this build
/// loads; one of the wrong length is damage, and was replaced with zeros,
/// which restarted `settled_frac` and `weight_sum_settled` from the load
/// (review round 5, C7). Refused by name, as the held-rows clock is.
#[test]
fn a_decay_time_of_the_wrong_length_is_refused() {
    let mut bank = Bank::new(vec![ridge()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    for (what, edit) in [
        ("none", (|c: &mut Vec<f64>| c.clear()) as fn(&mut Vec<f64>)),
        ("one too many", |c: &mut Vec<f64>| c.push(0.0)),
    ] {
        let damaged = reencoded(&bytes, |f| edit(&mut f.states[0][0].1.persisted.decay_time));
        let err = Bank::load_bytes(&damaged, None).err().expect(what);
        assert!(err.contains("has decayed has"), "{what}: {err}");
    }
    assert!(Bank::load_bytes(&bytes, None).is_ok());
}

/// PA8: every per-spec entry of the envelope names a spec the bank has.
/// One past the specs was dropped in silence (`high_water`,
/// `clock_dtypes`, `key_dtypes`, `resolvers`) or kept and saved again for
/// ever (`pca_prev`, `pca_prev_by_group`), where a `states` list or a
/// closed row of the same shape is refused (task 160, PA1/PA2).
#[test]
fn an_envelope_entry_for_a_spec_the_bank_has_not_got_is_refused() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let pca = || rheon_core::Pca {
        eig: vec![1.0],
        trace: 1.0,
        loadings: vec![1.0],
    };
    let z = || GroupKey(Some("z".into()));
    type Edit<'a> = (&'a str, &'a dyn Fn(&mut BankFile));
    let edits: [Edit; 6] = [
        ("the last group key it closed", &|f| {
            f.high_water.push((7, z()))
        }),
        ("the clock type it kept", &|f| {
            f.clock_dtypes.push((7, crate::stream::ClockDtype::Numeric));
        }),
        ("the key column types it kept", &|f| {
            f.key_dtypes.push((7, [None, None]))
        }),
        ("what it holds for formula targets", &|f| {
            f.resolvers.push((7, vec![(z(), vec![1, 2])]))
        }),
        ("the PCA signs it kept", &|f| {
            f.pca_prev.push((7, String::new(), pca()))
        }),
        ("the PCA signs it kept for a group", &|f| {
            f.pca_prev_by_group.push((7, z(), String::new(), pca()));
        }),
    ];
    for (what, edit) in edits {
        let b = reencoded(&bytes, edit);
        for expected in [None, Some(&specs[..])] {
            match Bank::load_bytes(&b, expected) {
                Err(err) => assert!(
                    err.contains("damaged") && err.contains(what) && err.contains("spec 7"),
                    "{what}: {err}"
                ),
                Ok(loaded) => {
                    let again: BankFile =
                        rmp_serde::from_slice(&loaded.save_bytes().unwrap()).unwrap();
                    panic!(
                        "{what}: an entry for spec 7 of 1 loaded; saved again, the file \
                         holds {} PCA entries",
                        again.pca_prev.len() + again.pca_prev_by_group.len()
                    );
                }
            }
        }
    }
    assert!(Bank::load_bytes(&bytes, Some(&specs)).is_ok());
}

/// PA2: a file above this build's schema was told it was "saved before
/// schema 37" and to refit, where the fix is to upgrade; one below keeps
/// today's message.
#[test]
fn a_schema_refusal_says_which_side_of_the_range_the_file_is_on() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let at = |v: u32| reencoded(&bytes, |f| f.schema_version = v);
    let current = rheon_core::SCHEMA_VERSION;
    let newer = Bank::load_bytes(&at(current + 1), Some(&specs))
        .err()
        .expect("a newer file loaded");
    assert_eq!(
        newer,
        "state file: it was written by a newer version of rheon than this one reads. \
         Upgrade rheon to load it."
    );
    let older = Bank::load_bytes(&at(super::MIN_BANK_SCHEMA_VERSION - 1), Some(&specs))
        .err()
        .expect("an older file loaded");
    assert_eq!(
        older,
        "state file: it was written by a version of rheon older than this one reads, \
         and keeps settings and diagnostics this version no longer has. Build the bank again \
         from its specs and fit it on its input."
    );
}

/// A file of a schema between two releases, which only a development build
/// wrote, is refused by its number before a byte of its body is read, saying
/// so; the current schema's loads (the user, 2026-12-18; task 791).
#[test]
fn a_file_of_a_schema_no_release_carried_is_refused() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    // A schema before the envelope is written as a build of it wrote its
    // file, the legacy head first; a later one in the envelope.
    let at = |v: u32| {
        let file = reencoded(&bytes, |f| f.schema_version = v);
        if v <= super::LAST_LEGACY_SCHEMA {
            crate::envelope::legacy::bank(&file, v)
        } else {
            file
        }
    };
    assert!(Bank::load_bytes(&at(rheon_core::SCHEMA_VERSION), Some(&specs)).is_ok());
    let unreleased: Vec<u32> = (super::MIN_BANK_SCHEMA_VERSION..rheon_core::SCHEMA_VERSION)
        .filter(|v| !rheon_core::RELEASED_SCHEMA_VERSIONS.contains(v))
        .collect();
    assert!(unreleased.starts_with(&[65, 66, 68, 69, 70, 71, 73, 74]));
    for v in unreleased {
        assert_eq!(
            Bank::load_bytes(&at(v), Some(&specs)).err(),
            Some(format!(
                "state file: it was written at schema {v} by a development build of rheon: no \
                 release carried that schema, and this version does not read it. Build the bank \
                 again from its specs and fit it on its input."
            )),
            "schema {v}"
        );
    }
}

/// PA2: a closed row whose spec index, targets or Gram do not fit its
/// spec loaded, saved again, and panicked in `closed_groups`.
#[test]
fn a_closed_row_that_does_not_fit_its_spec_is_refused() {
    let (s, bytes) = closing();
    let mut good = Bank::load_bytes(&bytes, Some(std::slice::from_ref(&s))).unwrap();
    assert_eq!(good.closed_groups(None, false).unwrap().height(), 1);
    fn gram(f: &mut BankFile) -> &mut super::Gram {
        f.closed[0].gram.as_mut().expect("ewridge keeps a Gram")
    }
    type Edit = fn(&mut BankFile);
    let cases: Vec<(&str, Edit)> = vec![
        ("spec index 5", |f| f.closed[0].spec = 5),
        ("no comoments", |f| gram(f).comoments.clear()),
        ("target 9", |f| gram(f).targets = vec![9]),
        ("k = 1000", |f| gram(f).k = 1000),
        ("one mean short", |f| {
            gram(f).means.pop();
        }),
    ];
    for (what, edit) in cases {
        let b = reencoded(&bytes, edit);
        for expected in [None, Some(std::slice::from_ref(&s))] {
            match Bank::load_bytes(&b, expected) {
                Err(err) => assert!(
                    err.contains("damaged") && err.contains("closed"),
                    "{what}: {err}"
                ),
                Ok(mut bank) => {
                    // What loaded must at least read: the old build
                    // panicked here.
                    let read = bank.closed_groups(None, false);
                    panic!("{what}: loaded, and closed_groups gave {read:?}");
                }
            }
        }
    }
}

/// The bank's row count at the top of its range: saturated by the next
/// chunk, where a release build wrapped it to the chunk's size and a
/// debug one panicked.
#[test]
fn a_row_count_at_the_top_of_its_range_saturates() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = reencoded(&bank.save_bytes().unwrap(), |f| f.rows_fed = u64::MAX);
    let mut loaded = Bank::load_bytes(&bytes, Some(&specs)).unwrap();
    loaded.fit_predict(&frame()).unwrap();
    assert_eq!(loaded.rows_fed(), u64::MAX);
}

/// A summary whose learned rows wrap past zero when added to its
/// zero-weight rows: `u64::MAX + 1` read as 0 rows learned and loaded
/// in a release build, and panicked in a debug one.
#[test]
fn a_summary_count_that_wraps_is_refused() {
    let specs = vec![ridge()];
    let mut bank = Bank::new(specs.clone()).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = reencoded(&bank.save_bytes().unwrap(), |f| {
        let summary = f.states[0][0]
            .1
            .persisted
            .summary
            .as_mut()
            .expect("a summary");
        summary.rows_learned = u64::MAX;
        summary.rows_zero_weight = 1;
    });
    let err = Bank::load_bytes(&bytes, Some(&specs))
        .err()
        .expect("refused");
    assert!(err.contains("more rows learned than processed"), "{err}");
}

/// PA9: a chunk `"monotone"` refuses for its key order leaves the bank as
/// it was, the order its keys are read in included -- the group column's
/// form since review round 4, N22 -- which was kept before the check ran.
#[test]
fn a_refused_monotone_chunk_keeps_no_key_order() {
    let (s, _) = closing();
    let mut bank = Bank::new(vec![s]).unwrap();
    let backwards = df!(
        "g" => [2i64, 1],
        "x" => [1.0, 2.0],
        "y" => [2.0, 4.0]
    )
    .unwrap();
    let err = bank.fit_predict(&backwards).unwrap_err().to_string();
    assert!(err.contains("ascending order"), "{err}");
    let file: BankFile = rmp_serde::from_slice(&bank.save_bytes().unwrap()).unwrap();
    assert!(file.key_dtypes.is_empty(), "{:?}", file.key_dtypes);
    // Taken, the chunk keeps it.
    let forwards = df!("g" => [1i64, 2], "x" => [1.0, 2.0], "y" => [2.0, 4.0]).unwrap();
    bank.fit_predict(&forwards).unwrap();
    let file: BankFile = rmp_serde::from_slice(&bank.save_bytes().unwrap()).unwrap();
    let integer = crate::arrow::KeyDtype::of(&DataType::Int64);
    assert_eq!(file.key_dtypes, vec![(0, [integer, None])]);
}

/// PA7: under `group_close = "session"` the PCA sign continuity is kept
/// per group; `drop_groups` drops it with the group, so a bank over an
/// unbounded key space stays bounded, file and all.
#[test]
fn drop_groups_drops_the_groups_pca_continuity() {
    let s = spec(
        r#"{"name": "cov", "model": {"type": "ew_cov", "pca": 2},
            "features": ["a", "b", "c"], "group": "g", "session": "s",
            "half_life": 5.0, "group_close": "session"}"#,
    );
    let keys: Vec<String> = (0..5).map(|k| format!("k{k}")).collect();
    let chunk = |session: &str| {
        let (mut g, mut ss, mut a, mut b, mut c) = (vec![], vec![], vec![], vec![], vec![]);
        for k in &keys {
            for i in 0..6 {
                g.push(k.clone());
                ss.push(session.to_string());
                a.push(1.0 + i as f64);
                b.push(2.0 - 0.5 * i as f64);
                c.push(((i * 3) % 5) as f64);
            }
        }
        df!("g" => g, "s" => ss, "a" => a, "b" => b, "c" => c).unwrap()
    };
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&chunk("s1")).unwrap();
    bank.fit_predict(&chunk("s2")).unwrap();
    bank.closed_groups(None, true).unwrap();
    let held = |bank: &Bank| -> Vec<GroupKey> {
        let file: BankFile = rmp_serde::from_slice(&bank.save_bytes().unwrap()).unwrap();
        file.pca_prev_by_group
            .into_iter()
            .map(|(_, g, _, _)| g)
            .collect()
    };
    assert_eq!(held(&bank).len(), keys.len(), "each key closed once");
    let gone: Vec<GroupKey> = keys.iter().map(|k| GroupKey(Some(k.clone()))).collect();
    bank.drop_groups(&gone[..2], None).unwrap();
    assert_eq!(
        held(&bank),
        gone[2..].to_vec(),
        "the dropped keys' entries went"
    );
    bank.drop_groups(&gone[2..], Some(0)).unwrap();
    assert!(held(&bank).is_empty());
}

// ---- Task 252: damage no test had reached. ----

/// A model state of a kind the bank never builds -- `ew_cov`'s bare
/// accumulator, which only the core uses -- is refused at load, by kind.
#[test]
fn a_model_state_the_bank_never_builds_is_refused_by_kind() {
    let mut bank = Bank::new(vec![ridge()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let b = reencoded(&bank.save_bytes().unwrap(), |f| {
        f.states[0][0].1.models[0].model =
            rheon_core::ModelState::EwCov(Box::new(rheon_core::EwCov::new(1)));
    });
    let err = Bank::load_bytes(&b, None).err().expect("loaded");
    let body = ": it is damaged, since it holds a model of a kind no spec builds. Load an \
                undamaged copy of the state file, or rebuild it from its input.";
    assert!(
        err.starts_with("state file: spec \"m\" group ") && err.ends_with(body),
        "{err}"
    );
}

/// A diagnostic kept under the spec's switches but shaped for another lag
/// or horizon than the file's own spec now says is damage, refused at load,
/// where a fresh start would hide it.
#[test]
fn a_diagnostic_shaped_for_another_lag_or_horizon_is_refused() {
    let at = |extra: &str| {
        spec(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "group": "g", "half_life": 10.0{extra}}}"#
        ))
    };
    type Edit = fn(&mut Spec);
    let cases: [(&str, &str, Edit, &str); 2] = [
        (
            "autocorrelation",
            r#", "emit_autocorr": true, "resid_autocorr_lag": 1"#,
            |s| s.resid_autocorr_lag = Some(3),
            "it is damaged, since its autocorrelations do not match this spec",
        ),
        (
            "horizon",
            r#", "emit_calibration": true, "horizon_rows": 1"#,
            |s| s.horizon_rows = Some(4),
            "it is damaged, since its residual diagnostics",
        ),
    ];
    for (what, extra, edit, want) in cases {
        let mut bank = Bank::new(vec![at(extra)]).unwrap();
        bank.fit_predict(&frame()).unwrap();
        let bytes = bank.save_bytes().unwrap();
        let b = reencoded(&bytes, |f| edit(&mut f.specs[0]));
        let err = Bank::load_bytes(&b, None).err().expect(what);
        assert!(err.contains(want), "{what}: {err}");
        if what == "horizon" {
            assert!(
                err.contains("earlier build of the same schema"),
                "expected LRV-02 layout-change note: {err}"
            );
        }
        assert!(Bank::load_bytes(&bytes, None).is_ok());
    }
}

/// A formula target's window core whose saved bytes do not load is refused
/// at the chunk that resumes it, naming the spec and the formula target,
/// and the refused chunk teaches nothing.
#[test]
fn a_formula_targets_window_core_that_does_not_load_is_refused_at_its_chunk() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge"},
            "targets": [{"name": "fwd", "formula": ["rewm_mean", ["col", "y"], {"half_life": 2.0, "window_size": 3.0}]}],
            "features": ["x"], "clock": "t", "gap_cap": 5.0, "half_life": 10.0,
            "embargo": 3.0}"#,
    );
    let rows = |from: i32| {
        df!(
            "t" => (from..from + 6).map(f64::from).collect::<Vec<_>>(),
            "x" => (from..from + 6).map(|i| f64::from(i % 4)).collect::<Vec<_>>(),
            "y" => (from..from + 6).map(|i| f64::from(i % 3)).collect::<Vec<_>>()
        )
        .unwrap()
    };
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&rows(0)).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let b = reencoded(&bytes, |f| {
        assert_eq!(f.resolvers.len(), 1, "the core is saved");
        for (_, groups) in &mut f.resolvers {
            for (_, saved) in groups {
                *saved = vec![0xc1, 0xc1];
            }
        }
    });
    let mut damaged = Bank::load_bytes(&b, None).unwrap();
    let fed = damaged.rows_fed();
    let err = damaged.fit_predict(&rows(6)).unwrap_err().to_string();
    assert!(err.starts_with("spec \"m\": formula target: "), "{err}");
    assert_eq!(damaged.rows_fed(), fed, "the refused chunk taught nothing");
    let mut good = Bank::load_bytes(&bytes, None).unwrap();
    good.fit_predict(&rows(6)).unwrap();
}

/// A stream whose file keeps no data summary loads and goes on without
/// one, for good: counting from the load would report a number that looks
/// like the whole history and is not.
#[test]
fn a_stream_without_a_summary_goes_on_without_one() {
    let mut bank = Bank::new(vec![ridge()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let b = reencoded(&bank.save_bytes().unwrap(), |f| {
        for (_, st) in &mut f.states[0] {
            st.persisted.summary = None;
        }
    });
    let mut loaded = Bank::load_bytes(&b, None).unwrap();
    let out = loaded.fit_predict(&frame()).unwrap();
    assert_eq!(out[0].len(), 6);
    let again: BankFile = rmp_serde::from_slice(&loaded.save_bytes().unwrap()).unwrap();
    assert!(
        again.states[0]
            .iter()
            .all(|(_, s)| s.persisted.summary.is_none()),
        "a summary was started after the load"
    );
}

/// Rows held under `embargo` whose score-time predictions the file does not
/// keep fold nothing into the residual spread when they mature: there is no
/// honest prediction to fold. The model learns them as it would. Both ways a
/// record is laid out: with each slot's deflator (the default noise
/// statistic), and the predictions alone (the in-sample one), whose records
/// are read in place.
#[test]
fn a_held_row_without_its_score_folds_nothing_when_it_matures() {
    for form in ["bound", "in_sample"] {
        let s = spec(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "half_life": 10.0, "embargo": 2, "emit_sigma": true,
                "error_inflation_form": "{form}"}}"#
        ));
        // Eight rows: the held rows' noise is read at Kish's size of the rows
        // learned before them, which must pass `p + 1 = 3` for a residual to
        // fold at all (`sigma`'s deflator is infinite until then).
        let first = df!("x" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "y" => [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1])
        .unwrap();
        let rest = df!("x" => [9.0, 10.0, 11.0, 12.0], "y" => [18.0, 19.9, 22.1, 24.2]).unwrap();
        let mut whole = Bank::new(vec![s]).unwrap();
        whole.fit_predict(&first).unwrap();
        let bytes = whole.save_bytes().unwrap();
        let b = reencoded(&bytes, |f| {
            let p = &mut f.states[0][0].1.persisted;
            assert!(!p.pending.is_empty(), "rows are held");
            p.score_pred
                .iter_mut()
                .for_each(crate::stream::HeldPreds::clear);
        });
        let mut emptied = Bank::load_bytes(&b, None).unwrap();
        let a = whole.fit_predict(&rest).unwrap();
        let e = emptied.fit_predict(&rest).unwrap();
        let field = |out: &[Column], name: &str| {
            out[0]
                .struct_()
                .unwrap()
                .field_by_name(name)
                .unwrap()
                .f64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            field(&a, "pred_y"),
            field(&e, "pred_y"),
            "{form}: the model learned the same rows"
        );
        let resid_w = |bank: &Bank| {
            let f: BankFile = rmp_serde::from_slice(&bank.save_bytes().unwrap()).unwrap();
            f.states[0][0].1.persisted.resid_w[0][0]
        };
        assert!(
            resid_w(&emptied) < resid_w(&whole),
            "{form}: the held rows folded: {} against {}",
            resid_w(&emptied),
            resid_w(&whole)
        );
    }
}

/// A closed row the rest of the file contradicts: its spec closes no
/// group, it carries a Gram its spec's model keeps none of, its per-target
/// lists are of another length than the targets it names, or its lags have
/// no co-moments beside them. Each is refused at load, naming the damage.
#[test]
fn a_closed_row_its_spec_or_its_own_gram_contradicts_is_refused() {
    let (s, bytes) = closing();
    fn gram(f: &mut BankFile) -> &mut super::Gram {
        f.closed[0].gram.as_mut().expect("ewridge keeps a Gram")
    }
    type Edit = fn(&mut BankFile);
    let cases: Vec<(&str, Edit)> = vec![
        ("which closes no group", |f| f.specs[0].group_close = None),
        ("carries per-target lists of another length", |f| {
            gram(f).target_weights.push(1.0)
        }),
        (
            "carries lag co-moments that are not one 2 x 2 block per lag",
            |f| {
                gram(f).lags = Some(vec![1]);
            },
        ),
    ];
    for (want, edit) in cases {
        let b = reencoded(&bytes, edit);
        let err = Bank::load_bytes(&b, None).err().expect(want);
        assert!(
            err.starts_with("state file: it is damaged, since a closed row of group 1")
                && err.contains(want),
            "{want}: {err}"
        );
    }
    // A null group is named as one.
    let b = reencoded(&bytes, |f| {
        f.specs[0].group_close = None;
        f.closed[0].group = GroupKey(None);
    });
    let err = Bank::load_bytes(&b, None)
        .err()
        .expect("a null group's row");
    assert!(
        err.contains("a closed row of group <null group> belongs to spec \"m\""),
        "{err}"
    );
    // A Gram on the closed row of a spec whose model keeps none.
    let sgd = spec(
        r#"{"name": "m", "model": {"type": "sgd"}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0,
            "group_close": "monotone"}"#,
    );
    let mut bank = Bank::new(vec![sgd]).unwrap();
    bank.fit_predict(
        &df!("g" => [1i64, 1, 2, 2], "x" => [1.0, 2.0, 1.0, 2.0], "y" => [2.0, 4.0, 2.0, 4.0])
            .unwrap(),
    )
    .unwrap();
    let ridge: BankFile = rmp_serde::from_slice(&bytes).unwrap();
    let g = ridge.closed[0].gram.clone();
    let b = reencoded(&bank.save_bytes().unwrap(), move |f| {
        assert!(f.closed[0].gram.is_none(), "sgd keeps no Gram");
        f.closed[0].gram = g;
    });
    let err = Bank::load_bytes(&b, None)
        .err()
        .expect("a Gram on sgd's row");
    assert!(
        err.contains("carries a Gram, and spec \"m\" keeps none"),
        "{err}"
    );
    assert!(Bank::load_bytes(&bytes, Some(std::slice::from_ref(&s))).is_ok());
}

/// An envelope newer than this build's is told to upgrade, by number.
#[test]
fn a_file_of_a_newer_format_is_refused_by_number() {
    let (_, bytes) = closing();
    let newer = super::BANK_FORMAT_VERSION + 1;
    let b = reencoded(&bytes, |f| f.format_version = newer);
    let err = Bank::load_bytes(&b, None).err().expect("loaded");
    assert_eq!(
        err,
        format!(
            "state file: its format version is {newer}, newer than the {} this build of \
             rheon reads. Upgrade rheon to load it.",
            super::BANK_FORMAT_VERSION
        )
    );
}

/// A high-water mark that is not an integer, under an integer group
/// column, is a mark saved under another key column: the next chunk is
/// refused, naming the mark, rather than read against a key it does not
/// order with.
#[test]
fn a_high_water_mark_that_is_not_an_integer_is_refused_under_an_integer_key() {
    let (_, bytes) = closing();
    let b = reencoded(&bytes, |f| {
        assert_eq!(f.high_water.len(), 1, "group 1 closed");
        f.high_water[0].1 = GroupKey(Some("one".into()));
    });
    let mut bank = Bank::load_bytes(&b, None).unwrap();
    let next = df!("g" => [3i64], "x" => [1.0], "y" => [2.0]).unwrap();
    let err = bank.fit_predict(&next).unwrap_err().to_string();
    assert!(
        err.contains(
            "the largest group key the saved state has read is one, which is not an integer, but \
             group column \"g\" is"
        ),
        "{err}"
    );
}

/// The JSON export is checked against the state it came from: a text that
/// drops a value fails to read back, and the failure shows the lines around
/// the place it failed, the failing one marked; a text that reads back as
/// another state is refused as not faithful.
#[test]
fn a_json_export_that_is_not_the_state_is_refused_with_its_place() {
    let (_, bytes) = closing();
    let file: BankFile = rmp_serde::from_slice(&bytes).unwrap();
    let text = serde_json::to_string_pretty(&file).unwrap();
    super::json_is_faithful::<crate::codec::TestCodec>(&file, &text).unwrap();
    // The magic, a string, written as null: the read fails there.
    let line = text
        .lines()
        .position(|l| l.contains("\"magic\""))
        .expect("the export names the magic")
        + 1;
    let broken = text
        .lines()
        .map(|l| {
            if l.contains("\"magic\"") {
                "  \"magic\": null,".to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let err = super::json_is_faithful::<crate::codec::TestCodec>(&file, &broken).unwrap_err();
    assert!(
        err.starts_with("ModelBank.write_json: the export dropped a value the state holds")
            && err.contains(", at:\n")
            && err.contains("\n  >   \"magic\": null,")
            && err.contains("which is a defect in rheon"),
        "{err}"
    );
    assert_eq!(super::near(&broken, 0), "", "no line, no context");
    let shown = super::near(&broken, line);
    assert_eq!(shown.lines().count(), 1 + line.min(4), "{shown}");
    // Another state's text reads back, and is not this state.
    let mut other = rmp_serde::from_slice::<BankFile>(&bytes).unwrap();
    other.rows_fed += 1;
    let err = super::json_is_faithful::<crate::codec::TestCodec>(
        &file,
        &serde_json::to_string(&other).unwrap(),
    )
    .unwrap_err();
    assert!(
        err.starts_with("ModelBank.write_json: the export did not read back"),
        "{err}"
    );
}

/// A windowed spread's ring kept for another number of slots is damage:
/// refused at load, where it would index past this spec's slots at the
/// next row.
#[test]
fn a_windowed_spreads_ring_of_another_width_is_refused() {
    let s = spec(
        r#"{"name": "m", "model": {"type": "ewridge", "window_size": 4.0}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 10.0, "emit_sigma": true}"#,
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    // Through msgpack's own tree: the ring's fields are its module's.
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    fn key<'a>(v: &'a mut rmpv::Value, k: &str) -> &'a mut rmpv::Value {
        let rmpv::Value::Map(m) = v else {
            panic!("not a map at {k}")
        };
        &mut m
            .iter_mut()
            .find(|(name, _)| name.as_str() == Some(k))
            .unwrap_or_else(|| panic!("no {k}"))
            .1
    }
    fn at(v: &mut rmpv::Value, i: usize) -> &mut rmpv::Value {
        let rmpv::Value::Array(a) = v else {
            panic!("not a list at {i}")
        };
        &mut a[i]
    }
    let state = at(at(at(key(&mut v, "states"), 0), 0), 1);
    let ring = at(key(key(state, "persisted"), "resid_win"), 0);
    let rmpv::Value::Array(rows) = key(ring, "rows") else {
        panic!("rows is a list")
    };
    assert_eq!(rows.len(), 1, "one slot");
    rows.push(rmpv::Value::from(0u64));
    let mut b = Vec::new();
    rmpv::encode::write_value(&mut b, &v).unwrap();
    let b = crate::reseal(&b);
    let err = Bank::load_bytes(&b, None).err().expect("loaded");
    assert!(
        err.contains("the residuals it keeps for a spread under a hard window do not match"),
        "{err}"
    );
    assert!(Bank::load_bytes(&bytes, None).is_ok());
}

/// A file cut short is said in plain words: the decoder's own text names
/// MessagePack markers and the file's field names (task 338).
#[test]
fn the_decoders_own_failures_are_said_in_plain_words() {
    let mut bank = Bank::new(vec![ridge()]).unwrap();
    bank.fit_predict(&frame()).unwrap();
    let bytes = bank.save_bytes().unwrap();
    let cut = Bank::load_bytes(&bytes[..bytes.len() - 7], None)
        .err()
        .expect("loaded")
        .to_string();
    assert_eq!(
        cut,
        "state file: it is damaged (the checksum it ends with is missing or cut). Load an \
         undamaged copy of the state file, or rebuild it from its input."
    );
    // Cut inside the envelope's head, the bytes are no bank file at all.
    let head = Bank::load_bytes(&bytes[..12], None).err().expect("loaded");
    assert_eq!(
        head,
        "state file: these bytes are not a rheon bank state file, or the file is cut \
         short. Load a whole file that ModelBank.save or the command line's save_state wrote."
    );
    // A file written before the envelope, cut, is said as it was.
    let old = crate::envelope::legacy::bank(&bytes, 67);
    let cut = Bank::load_bytes(&old[..old.len() - 7], None)
        .err()
        .expect("loaded");
    assert_eq!(
        cut,
        "state file: these bytes are not a rheon bank state file, or the file is cut \
         short. Load a whole file that ModelBank.save or the command line's save_state wrote."
    );
}

/// Review P7: a Huber state whose saved cfg reads `emit_scale` where the
/// spec's does not loaded, and its first row wrote a scale into buffers the
/// spec sized without one: a panic. It is refused at load, as a model of
/// another shape is.
#[test]
fn a_huber_state_that_emits_a_scale_its_spec_does_not_is_refused() {
    let huber = |emit: bool| {
        spec(&format!(
            r#"{{"name": "m", "model": {{"type": "huber", "emit_huber_scale": {emit}}},
                "targets": ["y"], "features": ["x"], "group": "g", "half_life": 10.0}}"#
        ))
    };
    let mut with = Bank::new(vec![huber(true)]).unwrap();
    with.fit_predict(&frame()).unwrap();
    let theirs: BankFile = rmp_serde::from_slice(&with.save_bytes().unwrap()).unwrap();
    let mut without = Bank::new(vec![huber(false)]).unwrap();
    without.fit_predict(&frame()).unwrap();
    let bytes = without.save_bytes().unwrap();
    let damaged = reencoded(&bytes, |f| {
        f.states[0][0].1.models[0].model = theirs.states[0][0].1.models[0].model.clone();
    });
    let e = Bank::load_bytes(&damaged, None).map(drop).unwrap_err();
    assert!(e.contains("it is damaged, since its saved model"), "{e}");
    Bank::load_bytes(&bytes, None)
        .unwrap()
        .fit_predict(&frame())
        .unwrap();
}

/// STATE-3: a saved clocked-embargo calibration state is refused at load when
/// its clock-HAC configuration (`embargo`, `max_state_bytes`, or presence vs
/// `horizon_rows`) does not match the spec, or when a ring entry is damaged.
#[test]
fn a_clocked_embargo_calibration_state_of_wrong_shape_is_refused() {
    let make = |extra: &str| {
        spec(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge"}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "gap_cap": 10.0, "half_life": 5.0,
                "min_weight": 0.0, "max_error_inflation": "inf",
                "emit_calibration": true, {extra}}}"#
        ))
    };
    let s_base = make(r#""embargo": 2.0, "max_state_bytes": 65536"#);
    let s_diff_embargo = make(r#""embargo": 4.0, "max_state_bytes": 65536"#);
    let s_diff_cap = make(r#""embargo": 2.0, "max_state_bytes": 131072"#);
    let s_horizon = make(r#""embargo": 2.0, "horizon_rows": 2"#);

    let df = df!(
        "t" => (0..40).map(|i| i as f64).collect::<Vec<_>>(),
        "x" => (0..40).map(|i| (i as f64) * 0.25 + 1.0).collect::<Vec<_>>(),
        "y" => (0..40).map(|i| (i as f64) * 0.5 + 2.0 + if i % 2 == 0 { 0.1 } else { -0.1 }).collect::<Vec<_>>()
    )
    .unwrap();
    let mut bank = Bank::new(vec![s_base.clone()]).unwrap();
    bank.fit_predict(&df).unwrap();
    let bytes = bank.save_bytes().unwrap();
    Bank::load_bytes(&bytes, Some(std::slice::from_ref(&s_base))).unwrap();

    // A cap is a setting of the run, not of the fit (review 584, P5-1): a
    // larger one loads the state and holds its rings to it.
    assert!(Bank::load_bytes(&bytes, Some(std::slice::from_ref(&s_diff_cap))).is_ok());
    // Mismatched specs against the saved bytes must be refused at load.
    for (what, other) in [
        ("different embargo", &s_diff_embargo),
        ("explicit horizon_rows", &s_horizon),
    ] {
        assert!(
            Bank::load_bytes(&bytes, Some(std::slice::from_ref(other))).is_err(),
            "{what}: loaded unexpectedly"
        );
    }

    // Swapping a discrete-horizon calibration state into a clocked-embargo spec
    // file (and vice versa) must be refused by Checks::fits.
    let mut bank_h = Bank::new(vec![s_horizon.clone()]).unwrap();
    bank_h.fit_predict(&df).unwrap();
    let h_file: BankFile = rmp_serde::from_slice(&bank_h.save_bytes().unwrap()).unwrap();
    let swapped = reencoded(&bytes, |f| {
        f.states[0][0].1.persisted.checks = h_file.states[0][0].1.persisted.checks.clone();
    });
    assert!(
        Bank::load_bytes(&swapped, None).is_err(),
        "discrete calibration loaded into clocked-embargo spec"
    );

    // Corrupted non-finite value inside clock_hac ring must be refused at load.
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    fn corrupt_clock_hac_ring(v: &mut rmpv::Value) -> bool {
        match v {
            rmpv::Value::Map(entries) => {
                for (k, val) in entries.iter_mut() {
                    if k.as_str() == Some("clock_hac")
                        && let rmpv::Value::Map(ch) = val
                    {
                        for (ck, cv) in ch.iter_mut() {
                            if ck.as_str() == Some("bread")
                                && let rmpv::Value::Array(arr) = cv
                                && !arr.is_empty()
                            {
                                arr[0] = rmpv::Value::F64(f64::NAN);
                                return true;
                            }
                        }
                    }
                    if corrupt_clock_hac_ring(val) {
                        return true;
                    }
                }
                false
            }
            rmpv::Value::Array(arr) => arr.iter_mut().any(corrupt_clock_hac_ring),
            _ => false,
        }
    }
    assert!(corrupt_clock_hac_ring(&mut v), "clock_hac.bread not found");
    let mut corrupted = Vec::new();
    rmpv::encode::write_value(&mut corrupted, &v).unwrap();
    let corrupted = crate::reseal(&corrupted);
    assert!(
        Bank::load_bytes(&corrupted, None).is_err(),
        "corrupted clock_hac.bread loaded"
    );
}
