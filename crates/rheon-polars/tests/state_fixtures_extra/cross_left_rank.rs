//! Kept `with_windows` fixtures with a stamp-form `cross_rank` under
//! `closed="left"` (PLAN 779; rule 5's seventy-ninth exception, the user's,
//! 2026-12-17). The rank now takes the row's group's place in the stamp
//! before, so the state keeps each open row's group and the stamp before's
//! members by group (`open_groups`, `prev_groups`), which a state saved
//! before holds neither of. Such a state loads and saves bytes that load
//! back the same: the current fixture's but for the two new lists and the
//! ranks its held rows read before the save, by the old rule. The stamp
//! open at the save closes without its groups, so the stamp after it reads
//! the old rule too (the row beside every member of the stamp before), and
//! every later stamp the new one, held to the current fixture's.

use super::*;

/// The fixtures, each of every kept schema from 72 (the first with the
/// operator) to 74.
const KEPT: &[&str] = &["with_windows_cross", "with_windows_like_weight"];

/// The rank's output column in those fixtures.
const RANK: &str = "r";

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    (72..75).contains(&schema) && KEPT.contains(&name)
}

/// The state with the groups' lists taken out, re-encoded.
fn without_groups(bytes: &[u8]) -> Vec<u8> {
    fn strip(v: &mut rmpv::Value) {
        match v {
            rmpv::Value::Map(m) => {
                m.retain(|(k, _)| !matches!(k.as_str(), Some("open_groups") | Some("prev_groups")));
                for (_, v) in m.iter_mut() {
                    strip(v);
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    strip(&mut v);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    out
}

/// The rank's place among a held row's values: the fixtures' third
/// operator of seven.
const RANK_SLOT: (usize, usize) = (2, 7);

/// Tier (a) for a [`kept`] fixture: it saves bytes that load back the
/// same, without the groups' lists, which the current fixture holds. A
/// fixture of 74 saves the current fixture's state but for those lists,
/// the rank each row held across the save read before it (by the old
/// rule), and the checksum over them; one of 72 or 73 differs from it by
/// the earlier exceptions too, and is held to the rest.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let theirs = unhex(current.state);
    assert!(
        again == without_groups(again) && theirs != without_groups(&theirs),
        "{what}: the groups' lists kept where the stamp before has none, or not written"
    );
    if f.schema < 74 {
        return;
    }
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let bits = |v: &rmpv::Value| {
        let mut out = Vec::new();
        rmpv::encode::write_value(&mut out, v).unwrap();
        out
    };
    let (mut ours, mut them) = (Vec::new(), Vec::new());
    leaves(&decode(again), "", &mut ours);
    leaves(&decode(&without_groups(&theirs)), "", &mut them);
    assert_eq!(
        ours.iter().map(|(p, _)| p).collect::<Vec<_>>(),
        them.iter().map(|(p, _)| p).collect::<Vec<_>>(),
        "{what}: the same layout"
    );
    let mut ranks = 0;
    for ((p, a), (_, b)) in ours.iter().zip(&them) {
        if bits(a) == bits(b) {
            continue;
        }
        let held_rank = p
            .strip_prefix(".core.held_values.")
            .and_then(|i| i.parse::<usize>().ok())
            .is_some_and(|i| i % RANK_SLOT.1 == RANK_SLOT.0);
        assert!(
            held_rank || p == ".checksum",
            "{what}: {p} differs from the current fixture's state, where only a held row's \
             rank may"
        );
        ranks += usize::from(held_rank);
    }
    assert!(ranks > 0, "{what}: no held rank read the old rule");
}

/// `want`, a kept fixture `f`'s frame, with the rank's rows of stamps
/// after the first of its input taken from `now`, the current fixture's
/// frame of the same rows: the rows held across the save read the stamp
/// before as the kept build did, and so does the first stamp after the
/// load, whose stamp before closed without its groups; both are held to
/// the kept output. `want` itself for a fixture not [`kept`], or a frame
/// with no row.
pub(crate) fn since(schema: u32, f: &Fixture, want: DataFrame, now: &DataFrame) -> DataFrame {
    let name = f.name;
    if !kept(schema, name) || want.height() == 0 {
        return want;
    }
    let first = from_ipc(f.input)
        .column("tc")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let tc = want.column("tc").unwrap().f64().unwrap().clone();
    let (kept_r, now_r) = (
        want.column(RANK).unwrap().f64().unwrap().clone(),
        now.column(RANK).unwrap().f64().unwrap().clone(),
    );
    assert_eq!(
        now.height(),
        want.height(),
        "v{schema}/{name}: the same rows"
    );
    let mut moved = 0;
    let r: Vec<Option<f64>> = (0..want.height())
        .map(|i| {
            if tc.get(i).unwrap() > first {
                moved += usize::from(kept_r.get(i) != now_r.get(i));
                now_r.get(i)
            } else {
                kept_r.get(i)
            }
        })
        .collect();
    let mut out = want;
    out.with_column(Column::new(RANK.into(), r)).unwrap();
    assert!(
        moved > 0 || out.height() < 4,
        "v{schema}/{name}: the rank moved on no row"
    );
    out
}
