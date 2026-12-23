//! 2.1.0's own file of `bank_label_window` (PLAN 794; rule 5's
//! fifty-eighth exception, the user's, 2026-12-10, PLAN 670). Its windows are
//! keyed by label time and hold sums, so they cannot be keyed again by row
//! time. The reference is therefore this build's own continuation from both
//! halves (the current fixture's frames), not the frozen frames: 2.1.0 keeps
//! its label-time windows for good.

use super::*;

/// The reason a field that reads an inherited window is withheld.
const REASON: &str = "inherited_label_window";

/// The fields that read a window, by prefix, the residual spread's among
/// them ([`SPREAD`]).
const READS_WINDOW: &[&str] = &["pred_", "resid_", "weight_sum", "sigma_", "zscore_"];

/// The fields that read the residual spread's window.
const SPREAD: &[&str] = &["sigma_", "zscore_"];

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    schema == 72 && name == "bank_label_window"
}

/// A summary's `name` column in its only row (the first spec's one group).
fn count(summary: &DataFrame, name: &str) -> i64 {
    summary.column(name).unwrap().i64().unwrap().get(0).unwrap()
}

/// Each row of a column of the run: whether it is withheld, null, or NaN
/// for a float.
fn withheld(s: &Series) -> Vec<bool> {
    match s.f64() {
        Ok(v) => v.iter().map(|v| v.is_none_or(f64::is_nan)).collect(),
        Err(_) => s.is_null().iter().map(|n| n == Some(true)).collect(),
    }
}

fn inherited(summary: &DataFrame) -> bool {
    let c = summary.column("label_window_inherited").unwrap();
    c.bool().unwrap().get(0).unwrap()
}

fn summary_of(bytes: &[u8]) -> DataFrame {
    let bank = Bank::load_bytes(bytes, Some(&label_window_specs())).unwrap();
    bank.summary(0, None).unwrap()
}

/// The file loads with its windows marked inherited, saves bytes that load
/// back the same, and goes on as this build's own continuation does but for
/// a leading run of rows in each spec, withheld as [`REASON`] and under half
/// the stream. In the run the fields that read a window are null (under a
/// spread, the fit's may stand once its own transition has ended, and the
/// spread's stay null), every other field is this build's own. The
/// summary is this build's own, its mark cleared, but for
/// `labels_outside_window`, a count 2.1.0 did not keep, which counts the
/// rows after the load alone.
///
/// Measured on macOS arm64, 2026-12-22: the runs are 9 (`sums`, whose
/// spread's transition outlasts its fit's), 7 (`rows`) and 4 (`coarse`) of
/// 20 rows, and no value parts from this build's own by more than 9.4e-16
/// of `1 + |own|`.
pub(crate) fn held(f: &Fixture, what: &str) {
    let current = frozen::ALL.iter().find(|c| c.name == f.name).unwrap();
    let tol = if current.writer == writer() {
        1e-15
    } else {
        TOL
    };
    let bytes = unhex(f.state);
    let at_load = summary_of(&bytes);
    assert!(inherited(&at_load), "{what}: nothing marked inherited");
    assert_eq!(count(&at_load, "labels_outside_window"), 0, "{what}");
    let input = from_ipc(f.input);
    let (again, frames) =
        label_window_run(&bytes, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (resaved, _) = label_window_run(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");

    let (got, own) = (&frames[0].1, from_ipc(current.output[0].1));
    assert_eq!(got.shape(), own.shape(), "{what}");
    for (g, o) in got.columns().iter().zip(own.columns()) {
        let what = format!("{what}: {}", o.name());
        assert_eq!(g.name(), o.name(), "{what}");
        let (gst, ost) = (g.struct_().unwrap(), o.struct_().unwrap());
        let reasons = |s: &StructChunked| {
            let r = s.field_by_name("withheld_reason").unwrap();
            let r = r.cast(&DataType::String).unwrap();
            let r = r.str().unwrap();
            r.iter()
                .map(|v| v.map(str::to_owned))
                .collect::<Vec<Option<String>>>()
        };
        let held: Vec<bool> = reasons(gst)
            .iter()
            .map(|r| r.as_deref() == Some(REASON))
            .collect();
        let run = held.iter().take_while(|h| **h).count();
        assert!(run > 0 && run < held.len() / 2, "{what}: a run of {run}");
        assert!(!held[run..].iter().any(|h| *h), "{what}: withheld again");
        assert!(
            !reasons(ost).iter().any(|r| r.as_deref() == Some(REASON)),
            "{what}: this build's own inherits nothing"
        );
        let ours = gst.fields_as_series();
        let theirs = ost.fields_as_series();
        assert_eq!(ours.len(), theirs.len(), "{what}");
        let spread = ours
            .iter()
            .any(|s| SPREAD.iter().any(|p| s.name().starts_with(p)));
        for (a, b) in ours.iter().zip(&theirs) {
            let name = a.name().to_string();
            let what = format!("{what}.{name}");
            let rest = held.len() - run;
            same_series(
                &what,
                &a.slice(run as i64, rest),
                &b.slice(run as i64, rest),
                tol,
            );
            if name == "withheld_reason" {
                continue;
            }
            let (a, b) = (a.slice(0, run), b.slice(0, run));
            if !READS_WINDOW.iter().any(|p| name.starts_with(p)) {
                same_series(&what, &a, &b, tol);
                continue;
            }
            let none = withheld(&a);
            if !spread || SPREAD.iter().any(|p| name.starts_with(p)) {
                assert!(
                    none.iter().all(|n| *n),
                    "{what}: served from an inherited window"
                );
                continue;
            }
            assert!(none[0], "{what}: served at the load");
            // Once the fit's own transition has ended, this build's own.
            let served: Vec<IdxSize> = (0..run)
                .filter(|&i| !none[i])
                .map(|i| i as IdxSize)
                .collect();
            let served = IdxCa::from_vec("".into(), served);
            same_series(
                &what,
                &a.take(&served).unwrap(),
                &b.take(&served).unwrap(),
                tol,
            );
        }
    }

    let (got, own) = (&frames[1].1, from_ipc(current.output[1].1));
    assert!(!inherited(got), "{what}: the transition never ended");
    let saved = count(&summary_of(&unhex(current.state)), "labels_outside_window");
    assert!(
        saved > 0,
        "{what}: no label left its window before the save"
    );
    assert_eq!(
        count(got, "labels_outside_window") + saved,
        count(&own, "labels_outside_window"),
        "{what}: the labels after the load"
    );
    same(
        &format!("{what}: summary"),
        &got.drop("labels_outside_window").unwrap(),
        &own.drop("labels_outside_window").unwrap(),
        tol,
    );
}
