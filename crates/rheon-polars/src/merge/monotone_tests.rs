//! `group_close = "monotone"` on the merge (PLAN 595; review 584, P6-10):
//! a key such as a day closes the groups below it as the merged rows pass
//! it, so the state holds one key's groups however many keys the streams
//! run through; the rows are the rows without the close, at any chunking;
//! a key below the greatest, or a null one, is refused naming the stream
//! and its row, the same at any chunking; the stale rows of closed groups
//! stay in the state's total; and a state is loaded only under the close
//! it was saved with.

use super::tests::{chunked, lcg, merge_of, names};
use super::*;
use crate::bank::GroupKey;

fn cfg(monotone: bool, skip: bool) -> MergeConfig {
    MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: Some("day".into()),
        restart: None,
        restart_text: None,
        carry: vec!["x".into()],
        skip_step_back: skip,
        monotone,
        close: Default::default(),
    }
}

/// Two streams over `days` days of an integer key (so `9` before `10`),
/// a row's clock rising through the days, a stale row (one step back)
/// every so often where `stale`, and a null `x` here and there.
fn streams(days: i64, stale: bool) -> [DataFrame; 2] {
    let mut r = lcg(595);
    let mut make = |tag: i64| {
        let (mut t, mut day, mut x) = (Vec::new(), Vec::new(), Vec::new());
        let mut clock = 0.0;
        for d in 0..days {
            for k in 0..(3 + r() % 5) {
                clock += 1.0 + (r() % 3) as f64;
                let back = stale && k == 2 && d % 3 == tag;
                t.push(if back { clock - 1.5 } else { clock });
                day.push(d);
                x.push((!r().is_multiple_of(4)).then_some(tag * 1000 + t.len() as i64));
            }
            clock = (d + 1) as f64 * 100.0;
        }
        df!("t" => t, "day" => day, "x" => x).unwrap()
    };
    [make(0), make(1)]
}

fn schemas(ins: &[DataFrame]) -> Vec<Schema> {
    ins.iter().map(|d| d.schema().as_ref().clone()).collect()
}

/// Every input in chunks of `sizes`, pulled `limit` rows at a time,
/// holding the rows at the end where `hold`.
fn run(
    m: &mut Merge,
    ins: &[DataFrame],
    sizes: &[usize],
    limit: Option<usize>,
    hold: bool,
) -> PolarsResult<DataFrame> {
    let chunks: Vec<Vec<DataFrame>> = ins.iter().map(|d| chunked(d, sizes)).collect();
    let mut next = vec![0usize; chunks.len()];
    let mut out = DataFrame::empty_with_schema(m.schema());
    loop {
        let (df, want) = m.pull(limit, hold)?;
        let full = limit.is_some_and(|l| df.height() >= l);
        out.vstack_mut(&df)?;
        let Some(i) = want else {
            if full {
                continue;
            }
            break;
        };
        match chunks[i].get(next[i]) {
            Some(c) => {
                m.push(i, c.clone())?;
                next[i] += 1;
            }
            None => m.end(i),
        }
    }
    Ok(out)
}

const CHUNKINGS: &[(&[usize], Option<usize>)] = &[
    (&[1], None),
    (&[2, 5], Some(3)),
    (&[7], Some(1)),
    (&[1000], None),
];

#[test]
fn the_close_holds_one_key_and_moves_no_row() {
    for stale in [false, true] {
        let ins = streams(14, stale);
        let mut open = merge_of(&ins, cfg(false, stale));
        let want = run(&mut open, &ins, &[4], None, false).unwrap();
        assert_eq!(
            open.group_keys.len(),
            14,
            "without the close every day stays"
        );
        for &(sizes, limit) in CHUNKINGS {
            let mut m = merge_of(&ins, cfg(true, stale));
            let got = run(&mut m, &ins, sizes, limit, false).unwrap();
            assert!(got.equals_missing(&want), "{sizes:?} {limit:?}");
            assert_eq!(m.group_keys, vec![Some("13".to_string())]);
            assert_eq!(m.high_water.as_deref(), Some("13"));
            // The stale rows of the closed days stay in the total.
            assert_eq!(
                m.total_skipped_step_back(),
                open.total_skipped_step_back(),
                "{sizes:?}"
            );
            assert_eq!(stale, m.total_skipped_step_back() > 0);
            assert_eq!(m.total_bytes(), m.group_bytes(2), "one group's bytes");
        }
    }
}

#[test]
fn the_state_holds_one_key_and_a_resumed_run_goes_on_as_one() {
    let ins = streams(10, true);
    let mut one = merge_of(&ins, cfg(true, true));
    let whole = run(&mut one, &ins, &[3], None, false).unwrap();
    let mut sizes = Vec::new();
    for cut_day in [2i64, 5, 9] {
        let parts: Vec<(DataFrame, DataFrame)> = ins
            .iter()
            .map(|d| {
                let day = d.column("day").unwrap().i64().unwrap().clone();
                let n = (0..day.len())
                    .take_while(|&r| day.get(r).unwrap() <= cut_day)
                    .count();
                (d.slice(0, n), d.slice(n as i64, d.height() - n))
            })
            .collect();
        let first: Vec<DataFrame> = parts.iter().map(|p| p.0.clone()).collect();
        let second: Vec<DataFrame> = parts.iter().map(|p| p.1.clone()).collect();
        let mut m = merge_of(&ins, cfg(true, true));
        let out1 = run(&mut m, &first, &[2], None, true).unwrap();
        let state = m.save_bytes().unwrap();
        sizes.push(state.len());
        let file: state::MergeFile = rmp_serde::from_slice(&state).unwrap();
        assert_eq!(file.groups.len(), 1, "one key's group in the state");
        let mut m = Merge::load_bytes(&state, names(2), schemas(&ins), cfg(true, true)).unwrap();
        assert_eq!(
            m.save_bytes().unwrap(),
            state,
            "loaded and saved, the same bytes"
        );
        let out2 = run(&mut m, &second, &[5], None, false).unwrap();
        let mut both = out1;
        both.vstack_mut(&out2).unwrap();
        assert!(both.equals_missing(&whole), "cut after day {cut_day}");
        assert_eq!(m.total_skipped_step_back(), one.total_skipped_step_back());
    }
    // Days 2, 5 and 9 in: the state's size does not grow with the days.
    assert!(
        sizes.iter().max().unwrap() - sizes.iter().min().unwrap() < 64,
        "{sizes:?}"
    );
}

/// The error of a run over `ins`, at a chunking.
fn refusal(ins: &[DataFrame], sizes: &[usize], limit: Option<usize>) -> String {
    let mut m = merge_of(ins, cfg(true, false));
    run(&mut m, ins, sizes, limit, false)
        .unwrap_err()
        .to_string()
}

#[test]
fn a_key_below_the_greatest_is_refused_naming_its_row_at_any_chunking() {
    // Stream 1 reaches day 3 at t = 4 while stream 0 is still on day 2 at
    // t = 5: its row 4 (counting from 0) is the first out of order. Read in
    // chunks, stream 0's row may be queued before day 3 closes day 2 (a
    // queued row of a closed group) or read after it.
    let a = df!("t" => [1.0, 2.0, 3.0, 3.5, 5.0, 6.0], "day" => [1i64, 1, 2, 2, 2, 3],
        "x" => [1i64, 2, 3, 4, 5, 6])
    .unwrap();
    let b = df!("t" => [1.5, 4.0, 7.0], "day" => [1i64, 3, 3], "x" => [7i64, 8, 9]).unwrap();
    let ins = [a, b];
    let want = refusal(&ins, &[100], None);
    assert!(
        want.contains(r#"input "s0"'s row 4 (counting from 0) has day = "2" after day = "3""#),
        "{want}"
    );
    for &(sizes, limit) in CHUNKINGS {
        assert_eq!(refusal(&ins, sizes, limit), want, "{sizes:?} {limit:?}");
    }
    // A null key has no place in the order.
    let c = df!("t" => [1.0, 2.0], "day" => [Some(1i64), None], "x" => [1i64, 2]).unwrap();
    let e = refusal(std::slice::from_ref(&c), &[1], None);
    assert!(
        e.contains(r#"input "s0"'s row 1 (counting from 0) has a null "day""#),
        "{e}"
    );
    // Text keys order as bytes: "10" is below "9".
    let d = df!("t" => [1.0, 2.0], "day" => ["9", "10"], "x" => [1i64, 2]).unwrap();
    let e = refusal(std::slice::from_ref(&d), &[2], None);
    assert!(e.contains(r#"day = "10" after day = "9""#), "{e}");
}

#[test]
fn a_state_loads_only_under_the_close_it_was_saved_with() {
    let ins = streams(4, false);
    let save = |monotone: bool| {
        let mut m = merge_of(&ins, cfg(monotone, false));
        run(&mut m, &ins, &[3], None, true).unwrap();
        m.save_bytes().unwrap()
    };
    let (closed, open) = (save(true), save(false));
    let load = |b: &[u8], monotone: bool| {
        Merge::load_bytes(b, names(2), schemas(&ins), cfg(monotone, false))
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(load(&closed, true), None);
    assert_eq!(load(&open, false), None);
    let e = load(&closed, false).unwrap();
    assert!(e.contains("saved with group_close=\"monotone\""), "{e}");
    let e = load(&open, true).unwrap();
    assert!(e.contains("the state holds 4 groups"), "{e}");
    // A merge without the close writes the bytes it did: neither field.
    let file: state::MergeFile = rmp_serde::from_slice(&open).unwrap();
    assert!(file.high_water.is_none() && file.skipped_closed == 0);
}

/// Bytes of a state file rewritten by `edit`, sealed again.
fn edited(bytes: &[u8], edit: impl FnOnce(&mut state::MergeFile)) -> Vec<u8> {
    let mut file: state::MergeFile = rmp_serde::from_slice(bytes).unwrap();
    edit(&mut file);
    file.checksum = Some(crate::checksum::Trailer::Patched);
    let mut out = rmp_serde::to_vec_named(&file).unwrap();
    crate::checksum::seal(&mut out);
    out
}

#[test]
fn a_monotone_state_that_does_not_hold_together_is_damaged() {
    let ins = streams(4, true);
    let mut m = merge_of(&ins, cfg(true, true));
    run(&mut m, &ins, &[3], None, true).unwrap();
    let good = m.save_bytes().unwrap();
    let load = |b: &[u8], c: MergeConfig| {
        Merge::load_bytes(b, names(2), schemas(&ins), c)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    // A group other than the greatest key.
    let bad = edited(&good, |f| {
        let (_, s) = f.groups[0].clone();
        f.groups.insert(0, (GroupKey(Some("0".into())), s));
    });
    let e = load(&bad, cfg(true, true));
    assert!(e.contains("is damaged"), "{e}");
    // Closed groups' stale rows under on_step_back = "error".
    let bad = edited(&good, |f| {
        f.skip_step_back = false;
        f.skipped_step_back.clear();
        f.skipped_closed = 3;
    });
    assert!(load(&bad, cfg(true, false)).contains("is damaged"));
}

#[test]
fn the_close_needs_a_group() {
    let mut c = cfg(true, false);
    c.group = None;
    c.carry.clear();
    let d = df!("t" => [1.0], "x" => [1i64]).unwrap();
    let e = Merge::new(names(1), vec![d.schema().as_ref().clone()], c)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("no group is given"), "{e}");
}
