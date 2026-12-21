use super::*;

pub(super) fn refresh_first_of(ticks: DataFrame) -> (Vec<u8>, DataFrame) {
    let half = ticks.height() / 2;
    let mut r = RefreshTime::new(refresh_names(), false).unwrap();
    r.feed(&ticks.slice(0, half), &refresh_cols()).unwrap();
    (
        r.save_bytes().unwrap(),
        ticks.slice(half as i64, ticks.height() - half),
    )
}

pub(super) fn refresh_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut r = RefreshTime::load_bytes(bytes, refresh_names(), false, false)?;
    let again = r.save_bytes()?;
    let fed = r.feed(input, &refresh_cols()).map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

pub(super) fn refresh_first() -> (Vec<u8>, DataFrame) {
    refresh_first_of(ticks())
}

pub(super) fn refresh_int_first() -> (Vec<u8>, DataFrame) {
    refresh_first_of(ticks_int())
}

/// The ticks with a pair grid's columns: a group, a zoned clock, and a
/// `keep` column of each form a held row's value takes -- a boolean, a
/// signed and an unsigned integer, a float, a string, a null, a date, a
/// duration, a time of day, and a list, which is kept as Arrow IPC (task
/// 321).
pub(super) fn ticks_held() -> DataFrame {
    let df = ticks();
    let n = df.height();
    let tz = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
    let row: Vec<i64> = (0..n as i64).collect();
    let t = (df.column("t").unwrap().as_materialized_series() * 1e6)
        .cast(&DataType::Int64)
        .unwrap()
        .into_datetime(TimeUnit::Microseconds, tz);
    let cols = vec![
        df.column("series").unwrap().clone(),
        t.into_column(),
        df.column("v").unwrap().clone(),
        Column::new(
            "g".into(),
            row.iter()
                .map(|r| ["p", "q"][(r % 2) as usize])
                .collect::<Vec<_>>(),
        ),
        Column::new("i".into(), row.clone()),
        Column::new(
            "flag".into(),
            row.iter().map(|r| r % 3 == 0).collect::<Vec<_>>(),
        ),
        Column::new(
            "u".into(),
            row.iter().map(|r| *r as u32 + 7).collect::<Vec<_>>(),
        ),
        Column::new(
            "x".into(),
            row.iter().map(|r| *r as f64 / 8.0).collect::<Vec<_>>(),
        ),
        Column::new(
            "label".into(),
            row.iter().map(|r| format!("row {r}")).collect::<Vec<_>>(),
        ),
        Column::full_null("none".into(), n, &DataType::Int64),
        Column::new(
            "day".into(),
            row.iter().map(|r| 19_000 + *r as i32).collect::<Vec<_>>(),
        )
        .cast(&DataType::Date)
        .unwrap(),
        Column::new(
            "wait".into(),
            row.iter().map(|r| r * 1_000).collect::<Vec<_>>(),
        )
        .cast(&DataType::Duration(TimeUnit::Milliseconds))
        .unwrap(),
        Column::new(
            "at".into(),
            row.iter().map(|r| r * 1_000_000_000).collect::<Vec<_>>(),
        )
        .cast(&DataType::Time)
        .unwrap(),
        Series::new(
            "list".into(),
            row.iter()
                .map(|r| Series::new("".into(), [*r, -r]))
                .collect::<Vec<_>>(),
        )
        .into_column(),
    ];
    DataFrame::new(n, cols).unwrap()
}

pub(super) const HELD_KEEP: &[&str] = &[
    "i", "flag", "u", "x", "label", "none", "day", "wait", "at", "list",
];

pub(super) fn held_keep() -> Vec<String> {
    HELD_KEEP.iter().map(|k| (*k).to_string()).collect()
}

pub(super) fn held_cols(keep: &[String]) -> RefreshCols<'_> {
    RefreshCols {
        series: "series",
        clock: "t",
        value: "v",
        group: Some("g"),
        keep,
    }
}

/// A pair grid sliced among one tick's points (task 321): the state holds
/// the tick's point the slice left out, and the run loaded from it returns
/// that point first.
pub(super) fn refresh_held_first() -> (Vec<u8>, DataFrame) {
    let df = ticks_held();
    let keep = held_keep();
    let whole = RefreshTime::new(refresh_names(), true)
        .unwrap()
        .feed(&df, &held_cols(&keep))
        .unwrap();
    let i = whole.column("i").unwrap().i64().unwrap();
    // A slice ending after the first point of a tick past the input's middle.
    let half = (df.height() / 2) as i64;
    let at = (1..i.len())
        .find(|&r| i.get(r) == i.get(r - 1) && i.get(r).unwrap() > half)
        .expect("a tick completing two pairs past the middle");
    let mut r = RefreshTime::new(refresh_names(), true).unwrap();
    r.feed_limited(&df, &held_cols(&keep), Some(at)).unwrap();
    let bytes = r.save_bytes().unwrap();
    let fed = i.get(at).unwrap() as usize + 1;
    (bytes, df.slice(fed as i64, df.height() - fed))
}

pub(super) fn refresh_held_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let keep = held_keep();
    let mut r = RefreshTime::load_bytes(bytes, refresh_names(), true, true)?;
    let again = r.save_bytes()?;
    let fed = r
        .feed(input, &held_cols(&keep))
        .map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// A formula target, whose window looks ahead, so each group's window core
/// holds rows across the save; a bank file embeds that core as a window
/// run's state (PLAN 542's form of a bank holding one). Groups by `g`,
/// whose blocks of 25 rows only grow, so a core per group seen.
pub(super) fn formula_specs() -> Vec<Spec> {
    [
        r#"{"name": "ahead", "model": {"type": "ewridge"}, "features": ["x0"], "group": "g",
            "targets": [{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"],
                {"half_life": 2.0, "window_size": 4.0}], ["col", "mid"]]}],
            "clock": "t", "gap_cap": 50.0, "half_life": 20.0, "embargo": 4.0}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

pub(super) fn formula_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "g", "x0", "mid"]).unwrap()
}

pub(super) fn formula_first() -> (Vec<u8>, DataFrame) {
    let df = formula_input(&frame());
    let mut bank = kept_bank(formula_specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn formula_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&formula_specs(), bytes, input)
}

// --- rp.stream.merge (PLAN 541) ---------------------------------------------

/// The column of a merge fixture's input that says which stream a row is
/// of: the continuation's streams travel as one frame.
pub(super) const MERGE_INPUT: &str = "__input";

/// Three streams on a float clock, ties within and across them; `news` has
/// no row before the cut, so its state holds no clock.
pub(super) fn merge_streams() -> Vec<(&'static str, DataFrame)> {
    let quotes = [0.0, 0.5, 1.0, 1.0, 2.0, 2.5, 3.0, 3.0, 4.0, 5.0, 5.5, 6.0];
    let trades = [0.25, 1.0, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 6.0];
    let news = [3.0, 5.0, 6.5];
    vec![
        (
            "quotes",
            df!(
                "t" => quotes,
                "bid" => quotes.iter().map(|t| 100.0 + t / 8.0).collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        (
            "trades",
            df!(
                "t" => trades,
                "price" => trades.iter().map(|t| 100.1 + t / 16.0).collect::<Vec<_>>(),
                "size" => (1..=trades.len() as i64).collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        (
            "news",
            df!("t" => news, "headline" => ["open", "halt", "close"]).unwrap(),
        ),
    ]
}

/// Two streams on a session clock (a `Duration` since each session's open)
/// grouped by a symbol, with a null one; each starts again at its second
/// session, a step back past `restart_after_step_back` = 10m.
pub(super) fn merge_by_streams() -> Vec<(&'static str, DataFrame)> {
    let minutes = |m: &[i64]| {
        Series::new("t".into(), m.iter().map(|m| m * 60_000).collect::<Vec<_>>())
            .cast(&DataType::Duration(TimeUnit::Milliseconds))
            .unwrap()
            .into_column()
    };
    let bids = DataFrame::new(
        7,
        vec![
            Column::new(
                "sym".into(),
                [
                    Some("A"),
                    Some("B"),
                    None,
                    Some("A"),
                    Some("A"),
                    Some("B"),
                    Some("A"),
                ],
            ),
            minutes(&[0, 5, 10, 20, 2, 7, 15]),
            Column::new("bid".into(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ],
    )
    .unwrap();
    let asks = DataFrame::new(
        5,
        vec![
            Column::new("sym".into(), ["B", "A", "B", "A", "B"]),
            minutes(&[3, 12, 25, 1, 9]),
            Column::new("ask".into(), [1.5, 2.5, 3.5, 4.5, 5.5]),
        ],
    )
    .unwrap();
    vec![("bids", bids), ("asks", asks)]
}

pub(super) fn merge_cfg(by: bool) -> MergeConfig {
    MergeConfig {
        clock: "t".into(),
        source: "source".into(),
        group: by.then(|| "sym".into()),
        restart: by.then_some(rheon_polars::Restart::Int(600_000_000_000)),
        restart_text: by.then(|| "10m".into()),
        skip_step_back: false,
        monotone: false,
        close: Default::default(),
        carry: Vec::new(),
    }
}

pub(super) fn merge_of(
    streams: &[(&'static str, DataFrame)],
    by: bool,
    state: Option<&[u8]>,
) -> Result<Merge, String> {
    let names = streams.iter().map(|(n, _)| (*n).to_owned()).collect();
    let schemas = streams
        .iter()
        .map(|(_, d)| d.schema().as_ref().clone())
        .collect();
    match state {
        None => Merge::new(names, schemas, merge_cfg(by)),
        Some(b) => Merge::load_bytes(b, names, schemas, merge_cfg(by)),
    }
    .map_err(|e| e.to_string())
}

/// Each stream fed two rows at a time, pulled as the Python source pulls,
/// up to `limit` rows; `hold` holds the rows at the last clock.
pub(super) fn merge_drive(
    m: &mut Merge,
    parts: &[DataFrame],
    limit: Option<usize>,
    hold: bool,
) -> Result<DataFrame, String> {
    let e = |e: PolarsError| e.to_string();
    let mut next = vec![0usize; parts.len()];
    let mut out = DataFrame::empty_with_schema(m.schema());
    loop {
        let (df, want) = m.pull(limit.map(|l| l - out.height()), hold).map_err(e)?;
        out.vstack_mut(&df).map_err(e)?;
        if limit.is_some_and(|l| out.height() >= l) {
            return Ok(out);
        }
        let Some(i) = want else { return Ok(out) };
        if next[i] < parts[i].height() {
            m.push(i, parts[i].slice(next[i] as i64, 2)).map_err(e)?;
            next[i] += 2;
        } else {
            m.end(i);
        }
    }
}

/// The continuation's streams as one frame, each row tagged with its
/// stream's index, and back.
pub(super) fn merge_join(parts: &[DataFrame]) -> DataFrame {
    let mut schema = Schema::default();
    for d in parts {
        for (n, t) in d.schema().iter() {
            if schema.get(n).is_none() {
                schema.insert(n.clone(), t.clone());
            }
        }
    }
    let mut out = DataFrame::empty_with_schema(&schema);
    out.with_column(Column::new_empty(MERGE_INPUT.into(), &DataType::UInt32))
        .unwrap();
    for (i, d) in parts.iter().enumerate() {
        let h = d.height();
        let mut cols: Vec<Column> = schema
            .iter()
            .map(|(n, t)| {
                d.column(n)
                    .cloned()
                    .unwrap_or_else(|_| Column::full_null(n.clone(), h, t))
            })
            .collect();
        cols.push(Column::new(MERGE_INPUT.into(), vec![i as u32; h]));
        out.vstack_mut(&DataFrame::new(h, cols).unwrap()).unwrap();
    }
    out.rechunk_mut();
    out
}

pub(super) fn merge_split(
    streams: &[(&'static str, DataFrame)],
    input: &DataFrame,
) -> Result<Vec<DataFrame>, String> {
    let e = |e: PolarsError| e.to_string();
    let tag = input
        .column(MERGE_INPUT)
        .map_err(e)?
        .u32()
        .map_err(e)?
        .clone();
    streams
        .iter()
        .enumerate()
        .map(|(i, (_, d))| {
            let rows = input.filter(&tag.equal(i as u32)).map_err(e)?;
            rows.select(d.get_column_names_owned()).map_err(e)
        })
        .collect()
}

/// `merge`: the streams cut at 3.0, inside its tie -- `quotes`' first row
/// at 3.0 before the cut, its second and `trades`' after -- and the first
/// part merged to its end by a run that holds the tie: the state holds
/// `quotes`' row at 3.0, and `news` no clock.
pub(super) fn merge_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_streams();
    let before = [7usize, 4, 0];
    let mut m = merge_of(&streams, false, None).unwrap();
    let first: Vec<DataFrame> = streams
        .iter()
        .zip(before)
        .map(|((_, d), k)| d.head(Some(k)))
        .collect();
    merge_drive(&mut m, &first, None, true).unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .zip(before)
        .map(|((_, d), k)| d.slice(k as i64, d.height() - k))
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

pub(super) fn merge_run_of(by: bool, bytes: &[u8], input: &DataFrame) -> Ran {
    let streams = if by {
        merge_by_streams()
    } else {
        merge_streams()
    };
    let mut m = merge_of(&streams, by, Some(bytes))?;
    let again = m.save_bytes()?;
    let parts = merge_split(&streams, input)?;
    let out = merge_drive(&mut m, &parts, None, false)?;
    Ok((again, vec![("merged".into(), out)]))
}

pub(super) fn merge_run(bytes: &[u8], input: &DataFrame) -> Ran {
    merge_run_of(false, bytes, input)
}

/// `merge_by`: the session streams under `by` and a restart, sliced after
/// the merged stream's ninth row, inside the second session: each stream
/// has started again, every group has merged rows, the null one included,
/// and nothing is held.
pub(super) fn merge_by_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_by_streams();
    let parts: Vec<DataFrame> = streams.iter().map(|(_, d)| d.clone()).collect();
    let mut m = merge_of(&streams, true, None).unwrap();
    let head = merge_drive(&mut m, &parts, Some(9), false).unwrap();
    let src = head.column("source").unwrap().str().unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .map(|(n, d)| {
            let took = src.iter().filter(|s| *s == Some(*n)).count();
            d.slice(took as i64, d.height() - took)
        })
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

pub(super) fn merge_by_run(bytes: &[u8], input: &DataFrame) -> Ran {
    merge_run_of(true, bytes, input)
}

/// The `merge_by` streams with a column of text, null now and then, for
/// `carry` (PLAN 556) to fill forward with the bids and asks.
pub(super) fn merge_carry_streams() -> Vec<(&'static str, DataFrame)> {
    let mut streams = merge_by_streams();
    streams[0]
        .1
        .with_column(Column::new(
            "note".into(),
            [
                Some("open"),
                None,
                Some("odd"),
                None,
                None,
                Some("late"),
                None,
            ],
        ))
        .unwrap();
    streams
}

pub(super) const MERGE_CARRY: [&str; 3] = ["bid", "ask", "note"];

pub(super) fn merge_carry_of(state: Option<&[u8]>) -> Result<Merge, String> {
    let streams = merge_carry_streams();
    let names = streams.iter().map(|(n, _)| (*n).to_owned()).collect();
    let schemas = streams
        .iter()
        .map(|(_, d)| d.schema().as_ref().clone())
        .collect();
    let mut cfg = merge_cfg(true);
    cfg.carry = MERGE_CARRY.iter().map(|c| (*c).to_owned()).collect();
    match state {
        None => Merge::new(names, schemas, cfg),
        Some(b) => Merge::load_bytes(b, names, schemas, cfg),
    }
    .map_err(|e| e.to_string())
}

/// `merge_carry`: `merge_by`'s streams and cut, carrying the bid, the ask
/// and the note (PLAN 556): every group carries a value of the second
/// session, the null one included, and the note none in some.
pub(super) fn merge_carry_first() -> (Vec<u8>, DataFrame) {
    let streams = merge_carry_streams();
    let parts: Vec<DataFrame> = streams.iter().map(|(_, d)| d.clone()).collect();
    let mut m = merge_carry_of(None).unwrap();
    let head = merge_drive(&mut m, &parts, Some(9), false).unwrap();
    let src = head.column("source").unwrap().str().unwrap();
    let rest: Vec<DataFrame> = streams
        .iter()
        .map(|(n, d)| {
            let took = src.iter().filter(|s| *s == Some(*n)).count();
            d.slice(took as i64, d.height() - took)
        })
        .collect();
    (m.save_bytes().unwrap(), merge_join(&rest))
}

pub(super) fn merge_carry_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut m = merge_carry_of(Some(bytes))?;
    let again = m.save_bytes()?;
    let parts = merge_split(&merge_carry_streams(), input)?;
    let out = merge_drive(&mut m, &parts, None, false)?;
    Ok((again, vec![("merged".into(), out)]))
}

/// `refresh_time_age`: the `refresh_time` grid with each value's age (PLAN
/// 556), part-way through an interval, so the series seen hold their last
/// tick's clock.
pub(super) fn refresh_age_first() -> (Vec<u8>, DataFrame) {
    let ticks = ticks();
    let half = ticks.height() / 2;
    let mut r = RefreshTime::new(refresh_names(), false)
        .unwrap()
        .with_age(true);
    r.feed(&ticks.slice(0, half), &refresh_cols()).unwrap();
    (
        r.save_bytes().unwrap(),
        ticks.slice(half as i64, ticks.height() - half),
    )
}

pub(super) fn refresh_age_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut r = RefreshTime::load_bytes_with_age(bytes, refresh_names(), false, false, true)?;
    let again = r.save_bytes()?;
    let fed = r.feed(input, &refresh_cols()).map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// `refresh_time_age_held`: `refresh_time_held`'s pair grid and slice with
/// each value's age (PLAN 556): the held points keep their values' clocks,
/// on a zoned temporal clock.
pub(super) fn refresh_age_held_first() -> (Vec<u8>, DataFrame) {
    let df = ticks_held();
    let keep = held_keep();
    let new = || {
        RefreshTime::new(refresh_names(), true)
            .unwrap()
            .with_age(true)
    };
    let whole = new().feed(&df, &held_cols(&keep)).unwrap();
    let i = whole.column("i").unwrap().i64().unwrap();
    let half = (df.height() / 2) as i64;
    let at = (1..i.len())
        .find(|&r| i.get(r) == i.get(r - 1) && i.get(r).unwrap() > half)
        .expect("a tick completing two pairs past the middle");
    let mut r = new();
    r.feed_limited(&df, &held_cols(&keep), Some(at)).unwrap();
    let bytes = r.save_bytes().unwrap();
    let fed = i.get(at).unwrap() as usize + 1;
    (bytes, df.slice(fed as i64, df.height() - fed))
}

pub(super) fn refresh_age_held_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let keep = held_keep();
    let mut r = RefreshTime::load_bytes_with_age(bytes, refresh_names(), true, true, true)?;
    let again = r.save_bytes()?;
    let fed = r
        .feed(input, &held_cols(&keep))
        .map_err(|e| e.to_string())?;
    Ok((again, vec![("feed".into(), fed)]))
}

/// The stages of the `checkpoint` fixture, in order: a `refresh_time`
/// grid, a window run, a bank and a merge of streams (PLAN 541), each its
/// kind's fixture's state, and each continued on that fixture's input. The
/// bank's input is the fixture's own; the others are made from the same
/// generators.
pub(super) const STAGES: [&str; 4] = ["grid", "windows", "bank", "merge"];

pub(super) fn checkpoint_first() -> (Vec<u8>, DataFrame) {
    let (grid, _) = refresh_first();
    let (windows, _) = windows_first();
    let (bank, input) = formula_first();
    let (merge, _) = merge_first();
    let stages: Vec<(&str, &[u8])> = STAGES
        .into_iter()
        .zip([&grid[..], &windows, &bank, &merge])
        .collect();
    (checkpoint_bytes(&stages).unwrap(), input)
}

pub(super) fn checkpoint_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let stages = load_checkpoint(bytes)?;
    let names: Vec<(&str, StateKind)> = stages.iter().map(|s| (s.name.as_str(), s.kind)).collect();
    if names
        != STAGES
            .into_iter()
            .zip([
                StateKind::RefreshTime,
                StateKind::Windows,
                StateKind::Bank,
                StateKind::Merge,
            ])
            .collect::<Vec<_>>()
    {
        return Err(format!("the checkpoint's stages are {names:?}"));
    }
    let ticks = ticks();
    let half = ticks.height() / 2;
    let runs = [
        refresh_run(
            &stages[0].state,
            &ticks.slice(half as i64, ticks.height() - half),
        )?,
        windows_run(
            &stages[1].state,
            &window_input(&frame()).slice(SPLIT as i64, N - SPLIT),
        )?,
        formula_run(&stages[2].state, input)?,
        merge_run(&stages[3].state, &merge_first().1)?,
    ];
    let again: Vec<(&str, &[u8])> = STAGES
        .into_iter()
        .zip(runs.iter().map(|(b, _)| &b[..]))
        .collect();
    let again = checkpoint_bytes(&again)?;
    let frames = STAGES
        .into_iter()
        .zip(runs)
        .flat_map(|(stage, (_, frames))| {
            frames
                .into_iter()
                .map(move |(name, df)| (format!("{stage}/{name}"), df))
        })
        .collect();
    Ok((again, frames))
}

// --- bars ---------------------------------------------------------------------

/// The aggregation `kind` of `column`, written as `name`.
pub(super) fn bar_agg(kind: AggKind, column: Option<&str>, name: &str) -> AggSpec {
    AggSpec {
        kind,
        column: column.map(str::to_string),
        name: name.into(),
    }
}

/// The three calls of the bars fixtures: `bars`, ungrouped, `"sum"` on a
/// float clock; `bars_by`, grouped, `"imbalance"` of an integer past 2^53 on
/// an integer clock, with a threshold column, a weight, a session and the
/// clock's cuts; `bars_count`, `"count"` on a temporal clock under a
/// monotone close and `max_span`.
pub(super) fn bars_cfg(name: &str) -> BarsConfig {
    let mut cfg = BarsConfig {
        kind: BarKind::Sum,
        clock: "t".into(),
        threshold: BarThreshold::Value(10.0),
        quantity: Some("q".into()),
        group: None,
        weight: None,
        session: None,
        gap_cap: None,
        max_span: None,
        restart_after_step_back: None,
        on_step_back: None,
        keep_partial: true,
        monotone: false,
        max_state_bytes: 256 * 1024,
        max_total_bytes: 1 << 30,
        aggregates: vec![
            bar_agg(AggKind::First, Some("p"), "open"),
            bar_agg(AggKind::Max, Some("p"), "high"),
            bar_agg(AggKind::Min, Some("x"), "low"),
            bar_agg(AggKind::Last, Some("p"), "close"),
            bar_agg(AggKind::Sum, Some("x"), "sx"),
            bar_agg(AggKind::Sum, Some("n"), "sn"),
            bar_agg(AggKind::Count, Some("p"), "np"),
            bar_agg(AggKind::Len, None, "rows"),
            bar_agg(AggKind::NanMax, Some("x"), "nhi"),
            bar_agg(AggKind::Sum, Some("big"), "sbig"),
        ],
        call: [("clock".to_string(), "t".to_string())]
            .into_iter()
            .collect(),
    };
    match name {
        "bars_by" => {
            cfg.kind = BarKind::Imbalance;
            cfg.quantity = Some("n".into());
            cfg.threshold = BarThreshold::Column("th".into());
            cfg.group = Some("g".into());
            cfg.weight = Some("w".into());
            cfg.session = Some("day".into());
            cfg.gap_cap = Some(6.0);
            cfg.restart_after_step_back = Some(100.0);
            cfg.aggregates = vec![
                bar_agg(AggKind::Last, Some("d"), "last_d"),
                bar_agg(AggKind::Min, Some("b"), "all_b"),
                bar_agg(AggKind::Sum, Some("b"), "n_b"),
                bar_agg(AggKind::Max, Some("u"), "max_u"),
            ];
        }
        "bars_count" => {
            cfg.kind = BarKind::Count;
            cfg.quantity = None;
            cfg.threshold = BarThreshold::Value(3.0);
            cfg.group = Some("day".into());
            cfg.monotone = true;
            cfg.keep_partial = false;
            cfg.max_span = Some(5e9);
            cfg.aggregates = vec![
                bar_agg(AggKind::First, Some("u"), "first_u"),
                bar_agg(AggKind::Sum, Some("u"), "sum_u"),
            ];
        }
        _ => {}
    }
    cfg
}

/// Each fixture's whole input, and the row its first part ends at.
pub(super) fn bars_input(name: &str) -> (DataFrame, usize) {
    let tiny = 2f64.powi(-60);
    match name {
        "bars" => {
            // The open bar at the cut holds a total of 3 + 2^-60 + 1e-30
            // in three parts, a null first `p`, a NaN in `x` and a sum of
            // `x` in two parts.
            let t: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.5).collect();
            let q = [
                4.0,
                6.0,
                3.0,
                tiny,
                1e-30,
                9.0,
                0.5,
                25.0,
                f64::NAN,
                1.0,
                2.0,
                3.0,
            ];
            let p = [
                Some(1.0),
                Some(2.0),
                None,
                Some(1.5),
                Some(0.5),
                Some(3.0),
                None,
                Some(2.5),
                Some(2.0),
                None,
                Some(1.0),
                Some(4.0),
            ];
            let x = [
                1.0,
                -2.0,
                1e10,
                1e-10,
                f64::NAN,
                0.25,
                3.0,
                -1.0,
                2.0,
                f64::INFINITY,
                0.5,
                1.0,
            ];
            let n: Vec<i32> = (0..12).map(|i| i * 7 - 30).collect();
            // Past 2^1020 by the open bar's second row: a plain double.
            let big = [1.5e307; 12];
            let df = df!("t" => t, "q" => q, "p" => p, "x" => x, "n" => n, "big" => big).unwrap();
            (df, 5)
        }
        "bars_by" => {
            let big = (1i64 << 53) + 1;
            let t: Vec<i64> = vec![0, 1, 2, 3, 3, 4, 12, 13, 14, 15, 16, 17];
            let g = ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"];
            let n = [big, -5, -big, 7, 3, -4, big, 1, 2, -big, 5, 9];
            let th = [
                1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0, 1e16, 6.0,
            ];
            let w = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
            let day = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
            let d: Vec<i64> = (0..12).map(|i| 1_700_000_000_000_000 + i * 1_000).collect();
            let b = [
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(true),
                Some(false),
                Some(true),
            ];
            let u: Vec<u64> = (0..12).map(|i| u64::MAX - 100 * i).collect();
            let mut df = df!("t" => t, "g" => g, "n" => n, "th" => th, "w" => w, "day" => day,
                "d" => d, "b" => b, "u" => u)
            .unwrap();
            df.apply("d", |s| {
                s.cast(&DataType::Datetime(TimeUnit::Microseconds, None))
                    .unwrap()
            })
            .unwrap();
            (df, 6)
        }
        _ => {
            let t: Vec<i64> = (0..12)
                .map(|i| 1_700_000_000_000_000_000 + i * 2_000_000_000)
                .collect();
            let day: Vec<i64> = vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3];
            let u: Vec<u64> = (0..12).map(|i| 3 * i + 1).collect();
            let mut df = df!("t" => t, "day" => day, "u" => u).unwrap();
            df.apply("t", |s| {
                s.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap()
            })
            .unwrap();
            (df, 7)
        }
    }
}

pub(super) fn bars_first_of(name: &str) -> (Vec<u8>, DataFrame) {
    let (df, cut) = bars_input(name);
    let mut b = Bars::new(bars_cfg(name), df.schema()).unwrap();
    b.feed(&df.head(Some(cut)), None).unwrap();
    (
        b.save_bytes().unwrap(),
        df.slice(cut as i64, df.height() - cut),
    )
}

pub(super) fn bars_run_of(name: &str, bytes: &[u8], input: &DataFrame) -> Ran {
    let mut b = Bars::load_bytes(bytes, bars_cfg(name), input.schema())?;
    let again = b.save_bytes()?;
    let out = b.feed(input, None).map_err(|e| e.to_string())?;
    let open = b.finish(None).map_err(|e| e.to_string())?;
    Ok((again, vec![("bars".into(), out), ("open".into(), open)]))
}

pub(super) fn bars_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars")
}

pub(super) fn bars_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars", bytes, input)
}

pub(super) fn bars_by_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars_by")
}

pub(super) fn bars_by_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars_by", bytes, input)
}

pub(super) fn bars_count_first() -> (Vec<u8>, DataFrame) {
    bars_first_of("bars_count")
}

pub(super) fn bars_count_run(bytes: &[u8], input: &DataFrame) -> Ran {
    bars_run_of("bars_count", bytes, input)
}
