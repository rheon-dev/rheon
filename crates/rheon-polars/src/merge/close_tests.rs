//! `group_close = ["idle"]` and `["flag"]` on the merge (PLAN 718): a
//! closed group's next row starts it as a key never seen, so the merged
//! rows equal those of a merge without the close whose keys are renamed at
//! each close (the oracle), at any chunking and across a save and load; the
//! state holds the live groups alone; each rule closes past its span and
//! not at it; and a call the rules cannot keep is refused.

use super::tests::{chunked, lcg, merge_of, names};
use super::*;

fn cfg(idle: Option<f64>, flag: bool) -> MergeConfig {
    MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: Some("k".into()),
        restart: None,
        restart_text: None,
        carry: vec!["x".into()],
        skip_step_back: false,
        monotone: false,
        close: MergeClose {
            idle: idle.map(crate::span::Span::Units),
            flag: flag.then(|| "end".into()),
        },
    }
}

/// Two streams over a pool of `keys` keys that come and go: each key runs
/// a while, rests, and comes back; input 0 flags some rows `end`, input 1
/// has no `end` column. `id` names each row.
fn streams(keys: u64, rows: usize) -> [DataFrame; 2] {
    let mut r = lcg(718);
    let mut make = |tag: i64, flags: bool| {
        let (mut t, mut k, mut x, mut id, mut end) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut clock = 0.0;
        for i in 0..rows {
            clock += (r() % 4) as f64 * 0.5;
            t.push(clock);
            // A key's turn comes round every so often, so some gaps are
            // past the span and some are not.
            let epoch = (i / 40) as u64;
            k.push(format!("k{}", (r() % 6 + epoch * 3) % keys));
            x.push((!r().is_multiple_of(3)).then_some(tag * 100_000 + i as i64));
            id.push(tag * 100_000 + i as i64);
            end.push(if r().is_multiple_of(9) {
                Some(true)
            } else if r().is_multiple_of(5) {
                None
            } else {
                Some(false)
            });
        }
        let mut d = df!("t" => t, "k" => k, "x" => x, "id" => id).unwrap();
        if flags {
            d.with_column(Column::new("end".into(), end)).unwrap();
        }
        d
    };
    [make(0, true), make(1, false)]
}

/// Every input in chunks of `sizes`, pulled `limit` rows at a time.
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

/// The oracle: the inputs with each key renamed at each close, read off
/// the merged order of a merge without the close: a new name for a key's
/// row past `idle` from its last, or after a row of it flagged `end`.
fn renamed(ins: &[DataFrame], idle: Option<f64>, flag: bool) -> Vec<DataFrame> {
    let mut plain = cfg(None, false);
    plain.carry.clear();
    let mut m = merge_of(ins, plain);
    let order = run(&mut m, ins, &[1000], None, false).unwrap();
    let t = order.column("t").unwrap().f64().unwrap();
    let k = order.column("k").unwrap().str().unwrap();
    let id = order.column("id").unwrap().i64().unwrap();
    let end = order.column("end").ok().map(|c| c.bool().unwrap().clone());
    let mut state: HashMap<String, (f64, u32, bool)> = HashMap::new();
    let mut name: HashMap<i64, String> = HashMap::new();
    for r in 0..order.height() {
        let (key, now) = (k.get(r).unwrap().to_string(), t.get(r).unwrap());
        let e = state.entry(key.clone()).or_insert((now, 0, false));
        if e.2 || idle.is_some_and(|s| now - e.0 > s) {
            e.1 += 1;
        }
        e.0 = now;
        e.2 = flag && end.as_ref().is_some_and(|c| c.get(r) == Some(true));
        name.insert(id.get(r).unwrap(), format!("{key}#{}", e.1));
    }
    ins.iter()
        .map(|d| {
            let ids = d.column("id").unwrap().i64().unwrap();
            let keys: Vec<String> = ids.iter().map(|i| name[&i.unwrap()].clone()).collect();
            let mut d = d.clone();
            d.with_column(Column::new("k".into(), keys)).unwrap();
            d
        })
        .collect()
}

/// The columns the close may move, the key aside (renamed in the oracle).
fn body(df: &DataFrame) -> DataFrame {
    df.select(["t", "id", "source", "x", "x_age"]).unwrap()
}

const CHUNKINGS: &[(&[usize], Option<usize>)] = &[
    (&[1], None),
    (&[2, 5], Some(3)),
    (&[7], Some(1)),
    (&[1000], None),
];

#[test]
fn a_closed_group_starts_as_a_key_never_seen_at_any_chunking() {
    let ins = streams(40, 600);
    for (idle, flag) in [(Some(3.0), false), (None, true), (Some(5.0), true)] {
        let oracle = renamed(&ins, idle, flag);
        let mut o = merge_of(&oracle, cfg(None, false));
        let want = body(&run(&mut o, &oracle, &[1000], None, false).unwrap());
        let mut plain = merge_of(&ins, cfg(None, false));
        let open = body(&run(&mut plain, &ins, &[1000], None, false).unwrap());
        assert!(
            !want.equals_missing(&open),
            "the close moves the carried values"
        );
        let mut state = None;
        for &(sizes, limit) in CHUNKINGS {
            let mut m = merge_of(&ins, cfg(idle, flag));
            let got = run(&mut m, &ins, sizes, limit, false).unwrap();
            assert!(
                body(&got).equals_missing(&want),
                "{idle:?} {flag} {sizes:?} {limit:?}"
            );
            // The keys go out as given.
            assert!(
                got.column("k")
                    .unwrap()
                    .equals_missing(plain_keys(&ins).column("k").unwrap())
            );
            let bytes = m.save_bytes().unwrap();
            assert_eq!(
                *state.get_or_insert_with(|| bytes.clone()),
                bytes,
                "{sizes:?}"
            );
            // The ids are bounded by the live groups and the queued rows.
            let live = m.group_last.iter().flatten().count();
            assert!(
                m.group_keys.len() <= 2 * live + 66,
                "{} ids, {live} live",
                m.group_keys.len()
            );
        }
    }
}

fn plain_keys(ins: &[DataFrame]) -> DataFrame {
    let mut plain = cfg(None, false);
    plain.carry.clear();
    let mut m = merge_of(ins, plain);
    run(&mut m, ins, &[1000], None, false).unwrap()
}

#[test]
fn a_resumed_run_goes_on_as_one_and_its_state_holds_the_live_groups() {
    let ins = streams(40, 600);
    for (idle, flag) in [(Some(3.0), false), (None, true), (Some(5.0), true)] {
        let mut one = merge_of(&ins, cfg(idle, flag));
        let whole = run(&mut one, &ins, &[9], None, false).unwrap();
        // Cut at a clock, so no input's rest is behind the rows merged.
        for cut in [0.5, 40.0, 111.25, 290.0] {
            let at = |d: &DataFrame| {
                let t = d.column("t").unwrap().f64().unwrap();
                t.iter().take_while(|v| v.unwrap() <= cut).count()
            };
            let first: Vec<DataFrame> = ins.iter().map(|d| d.slice(0, at(d))).collect();
            let second: Vec<DataFrame> = ins
                .iter()
                .map(|d| d.slice(at(d) as i64, d.height() - at(d)))
                .collect();
            let mut m = merge_of(&ins, cfg(idle, flag));
            let out1 = run(&mut m, &first, &[4], None, true).unwrap();
            let state = m.save_bytes().unwrap();
            let file: state::MergeFile = rmp_serde::from_slice(&state).unwrap();
            let live = m.group_last.iter().flatten().count();
            assert_eq!(
                file.groups.len(),
                live,
                "the state holds the live groups alone"
            );
            assert_eq!(
                file.newest.is_some(),
                idle.is_some(),
                "newest only under idle"
            );
            let schemas = ins.iter().map(|d| d.schema().as_ref().clone()).collect();
            let mut m = Merge::load_bytes(&state, names(2), schemas, cfg(idle, flag)).unwrap();
            assert_eq!(
                m.save_bytes().unwrap(),
                state,
                "loaded and saved, the same bytes"
            );
            let out2 = run(&mut m, &second, &[6], None, false).unwrap();
            let mut both = out1;
            both.vstack_mut(&out2).unwrap();
            assert!(both.equals_missing(&whole), "{idle:?} {flag} cut {cut}");
        }
    }
}

#[test]
fn the_state_does_not_grow_with_the_keys_seen() {
    // Each key runs for a few rows and is never seen again.
    let n = 4000;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let k: Vec<String> = (0..n).map(|i| format!("key{}", i / 4)).collect();
    let x: Vec<i64> = (0..n as i64).collect();
    let d = df!("t" => t, "k" => k, "x" => x.clone(), "id" => x).unwrap();
    let ins = [d];
    let mut open = merge_of(&ins, cfg(None, false));
    let _ = run(&mut open, &ins, &[50], None, false).unwrap();
    let mut m = merge_of(&ins, cfg(Some(2.0), false));
    for c in chunked(&ins[0], &[50]) {
        m.push(0, c).unwrap();
        let _ = m.pull(None, false).unwrap();
        // The total counts the ids held, closed or not, to the byte.
        let held: u64 = m
            .group_keys
            .iter()
            .map(|k| m.group_bytes(k.as_deref().map_or(0, str::len)))
            .sum();
        assert_eq!(m.total_bytes(), held);
        assert!(m.group_keys.len() < 200, "{} ids", m.group_keys.len());
    }
    m.end(0);
    let _ = m.pull(None, false).unwrap();
    assert!(open.save_bytes().unwrap().len() > 50 * m.save_bytes().unwrap().len());
    assert!(open.total_bytes() > 5 * m.total_bytes());
}

/// The carried `x` of the second row of key `a`, after a gap of `gap`
/// under `group_idle = idle`.
fn carried_after(gap: f64, idle: f64) -> Option<i64> {
    let d = df!("t" => [0.0, gap], "k" => ["a", "a"], "x" => [Some(1i64), None],
        "id" => [0i64, 1])
    .unwrap();
    let mut m = merge_of(std::slice::from_ref(&d), cfg(Some(idle), false));
    let out = run(&mut m, std::slice::from_ref(&d), &[1], None, false).unwrap();
    out.column("x").unwrap().i64().unwrap().get(1)
}

#[test]
fn a_group_closes_past_its_span_and_not_at_it() {
    assert_eq!(carried_after(2.0, 2.0), Some(1), "at the span: still open");
    assert_eq!(
        carried_after(2.0_f64.next_up(), 2.0),
        None,
        "past it: closed"
    );
    // An integer clock: 5 past is not past 5, 6 is.
    for (gap, want) in [(5i64, Some(1i64)), (6, None)] {
        let d = df!("t" => [0i64, gap], "k" => ["a", "a"], "x" => [Some(1i64), None]).unwrap();
        let mut c = cfg(Some(5.0), false);
        c.close.idle = Some(crate::span::Span::Units(5.0));
        let mut m = merge_of(std::slice::from_ref(&d), c);
        let out = run(&mut m, std::slice::from_ref(&d), &[1], None, false).unwrap();
        assert_eq!(
            out.column("x").unwrap().i64().unwrap().get(1),
            want,
            "gap {gap}"
        );
    }
    // A temporal span is read in exact nanoseconds: 1s past is not past
    // "1s", 1s and 1µs is.
    for (gap_us, want) in [(1_000_000i64, Some(1i64)), (1_000_001, None)] {
        let t = Series::new("t".into(), [0i64, gap_us])
            .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
            .unwrap();
        let d = DataFrame::new(
            2,
            vec![
                t.into(),
                Column::new("k".into(), ["a", "a"]),
                Column::new("x".into(), [Some(1i64), None]),
            ],
        )
        .unwrap();
        let mut c = cfg(None, false);
        c.close.idle = Some(crate::span::Span::Duration(
            crate::span::Duration::parse("1s").unwrap(),
        ));
        let mut m = merge_of(std::slice::from_ref(&d), c);
        let out = run(&mut m, std::slice::from_ref(&d), &[1], None, false).unwrap();
        assert_eq!(
            out.column("x").unwrap().i64().unwrap().get(1),
            want,
            "{gap_us}us"
        );
    }
}

#[test]
fn a_row_behind_the_newest_merged_clock_is_refused_on_resume() {
    let a = df!("t" => [1.0, 5.0], "k" => ["a", "a"], "x" => [1i64, 2]).unwrap();
    let b = df!("t" => [2.0], "k" => ["b"], "x" => [3i64]).unwrap();
    let ins = [a, b];
    let mut m = merge_of(&ins, cfg(Some(10.0), false));
    let _ = run(&mut m, &ins, &[10], None, false).unwrap();
    let state = m.save_bytes().unwrap();
    let schemas: Vec<Schema> = ins.iter().map(|d| d.schema().as_ref().clone()).collect();
    let mut m = Merge::load_bytes(&state, names(2), schemas, cfg(Some(10.0), false)).unwrap();
    // Input 1 goes on from 3.0, past its own last clock but behind 5.0.
    let late = df!("t" => [3.0], "k" => ["c"], "x" => [4i64]).unwrap();
    m.push(1, late).unwrap();
    m.end(0);
    m.end(1);
    let e = m.pull(None, false).unwrap_err().to_string();
    assert!(
        e.contains("behind the newest clock of the merged rows"),
        "{e}"
    );
}

/// A state saved under `"idle"` keeps the newest merged clock; loaded
/// without `"idle"` it would close no group again, and is refused, as a
/// `"monotone"` one is. Loaded under `"idle"` it goes on, and a state saved
/// without it loads under it.
#[test]
fn a_state_saved_under_idle_is_refused_without_it() {
    let a = df!("t" => [1.0, 5.0], "k" => ["a", "a"], "x" => [1i64, 2]).unwrap();
    let b = df!("t" => [2.0], "k" => ["b"], "x" => [3i64]).unwrap();
    let ins = [a, b];
    let schemas = || -> Vec<Schema> { ins.iter().map(|d| d.schema().as_ref().clone()).collect() };
    let mut m = merge_of(&ins, cfg(Some(10.0), false));
    let _ = run(&mut m, &ins, &[10], None, false).unwrap();
    let state = m.save_bytes().unwrap();
    let e = Merge::load_bytes(&state, names(2), schemas(), cfg(None, false))
        .err()
        .expect("refused");
    assert!(
        e.to_string().contains("saved with group_close=[\"idle\"]"),
        "{e}"
    );
    assert!(Merge::load_bytes(&state, names(2), schemas(), cfg(Some(10.0), false)).is_ok());
    let mut m = merge_of(&ins, cfg(None, false));
    let _ = run(&mut m, &ins, &[10], None, false).unwrap();
    let plain = m.save_bytes().unwrap();
    assert!(Merge::load_bytes(&plain, names(2), schemas(), cfg(Some(10.0), false)).is_ok());
}

#[test]
fn a_call_the_rules_cannot_keep_is_refused() {
    let d = streams(10, 20);
    let schemas: Vec<Schema> = d.iter().map(|x| x.schema().as_ref().clone()).collect();
    let refuse = |c: MergeConfig| {
        Merge::new(names(2), schemas.clone(), c)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    let mut c = cfg(Some(1.0), false);
    c.group = None;
    assert!(refuse(c).contains("needs a group column"));
    let mut c = cfg(Some(1.0), false);
    c.monotone = true;
    assert!(refuse(c).contains("given alone"));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(
            refuse(cfg(Some(bad), false)).contains("positive, finite"),
            "{bad}"
        );
    }
    let mut c = cfg(Some(1.0), false);
    c.restart = Some(Restart::Float(1.0));
    assert!(refuse(c).contains("restart_after_step_back"));
    let mut c = cfg(Some(1.0), false);
    c.skip_step_back = true;
    assert!(refuse(c).contains("on_step_back=\"skip\""));
    // Under "flag" alone a step back may be skipped or start an input again.
    let mut c = cfg(None, true);
    c.skip_step_back = true;
    assert_eq!(refuse(c), "");
    let mut c = cfg(Some(1.0), false);
    c.close.idle = Some(crate::span::Span::Duration(
        crate::span::Duration::parse("1s").unwrap(),
    ));
    assert!(refuse(c).contains("number of clock units"));
    let mut c = cfg(None, true);
    c.close.flag = Some("nope".into());
    assert!(refuse(c).contains("no input has the group_close_on column \"nope\""));
    let mut c = cfg(None, true);
    c.close.flag = Some("x".into());
    assert!(refuse(c).contains("must be Boolean"));
}

#[test]
fn a_seeded_pool_stays_bounded_at_any_chunking() {
    // Many keys, each seen in bursts: the ids stay near the live groups.
    let mut r = lcg(7180);
    let n = 3000;
    let mut t = Vec::with_capacity(n);
    let mut k = Vec::with_capacity(n);
    let mut clock = 0.0;
    for i in 0..n {
        clock += 0.25;
        t.push(clock);
        k.push(format!("u{}", (i / 30) * 7 + (r() % 7) as usize));
    }
    let x: Vec<i64> = (0..n as i64).collect();
    let d = df!("t" => t, "k" => k, "x" => x.clone(), "id" => x).unwrap();
    let ins = [d];
    let oracle = renamed(&ins, Some(4.0), false);
    let mut o = merge_of(&oracle, cfg(None, false));
    let want = body(&run(&mut o, &oracle, &[1000], None, false).unwrap());
    for &(sizes, limit) in CHUNKINGS {
        let mut m = merge_of(&ins, cfg(Some(4.0), false));
        let got = run(&mut m, &ins, sizes, limit, false).unwrap();
        let live = m.group_last.iter().flatten().count();
        assert!(
            m.group_keys.len() <= 2 * live + 66,
            "{sizes:?}: {} ids",
            m.group_keys.len()
        );
        assert!(body(&got).equals_missing(&want), "{sizes:?} {limit:?}");
    }
}

/// One large block of short-lived keys, emitted a part at a time under a
/// pull limit beside a dense stream of one key, through several compactions
/// while the block is still queued: the rows already out name `CLOSED` from
/// the first, which a later compaction must not read as an id. The rows are
/// those of the oracle, and of the same merge pulled whole.
#[test]
fn a_block_queued_across_compactions_is_merged_as_one() {
    let n = 2000;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let k: Vec<String> = (0..n).map(|i| format!("key{}", i / 4)).collect();
    let x: Vec<i64> = (0..n as i64).collect();
    let a = df!("t" => t, "k" => k, "x" => x.clone(), "id" => x).unwrap();
    let m2 = 2 * n;
    let t: Vec<f64> = (0..m2).map(|i| i as f64 * 0.5).collect();
    let k: Vec<String> = vec!["b".into(); m2];
    let x: Vec<i64> = (0..m2 as i64).map(|i| 100_000 + i).collect();
    let b = df!("t" => t, "k" => k, "x" => x.clone(), "id" => x).unwrap();
    let ins = [a, b];
    let oracle = renamed(&ins, Some(2.0), false);
    let mut o = merge_of(&oracle, cfg(None, false));
    let want = body(&run(&mut o, &oracle, &[m2], None, false).unwrap());
    for limit in [Some(7), Some(100), None] {
        let mut m = merge_of(&ins, cfg(Some(2.0), false));
        let got = run(&mut m, &ins, &[m2], limit, false).unwrap();
        assert!(body(&got).equals_missing(&want), "limit {limit:?}");
        assert!(m.group_keys.len() < 300, "{} ids", m.group_keys.len());
    }
}

/// `["flag"]` beside `on_step_back = "skip"`: a stale row behind its
/// group's flag is counted with the closed groups' at every chunking, the
/// count and the saved bytes alike; one after the group is taken up again
/// is the group's. Cut after the flag, it was the group's; in one chunk,
/// the closed groups'.
#[test]
fn a_stale_row_after_a_flag_is_counted_alike_at_any_chunking() {
    let t = [1.0, 2.0, 1.5, 3.0, 4.0, 3.5, 5.0, 6.0];
    let k = ["g", "g", "g", "h", "g", "g", "h", "g"];
    let end = [false, true, false, false, false, false, false, false];
    let x: Vec<i64> = (0..t.len() as i64).collect();
    let d = df!("t" => t, "k" => k, "x" => x.clone(), "id" => x, "end" => end).unwrap();
    let ins = [d];
    let cfg = MergeConfig {
        skip_step_back: true,
        ..cfg(None, true)
    };
    let mut state = None;
    for sizes in [&[1000][..], &[1], &[2], &[3], &[2, 1]] {
        let mut m = merge_of(&ins, cfg.clone());
        let _ = run(&mut m, &ins, sizes, None, false).unwrap();
        // Row 2 (1.5) is behind g's flag; row 5 (3.5) is behind g's row at
        // 4, which took g up again.
        assert_eq!(m.total_skipped_step_back(), 2, "{sizes:?}");
        assert_eq!(m.skipped_closed, 1, "{sizes:?}");
        assert_eq!(
            m.skipped_step_back_by_group(),
            vec![(Some("g".to_string()), 1)],
            "{sizes:?}"
        );
        let bytes = m.save_bytes().unwrap();
        assert_eq!(
            *state.get_or_insert_with(|| bytes.clone()),
            bytes,
            "{sizes:?}"
        );
    }
}
