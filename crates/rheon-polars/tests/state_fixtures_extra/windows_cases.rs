use super::*;

/// A backward mean and a mean that looks ahead, so rows are held across the
/// save; a standard deviation on the mean's kernel, which makes its queue a
/// variance's, six wide, and a biased variance with no window, whose running
/// sums are six wide too (task 212).
pub(super) fn windows_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "ahead", "tree": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}], ["col", "mid"]]},
               {"name": "spread", "tree": ["ewm_std", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "var", "tree": ["ewm_var", ["col", "mid"], {"half_life": 5.0, "bias": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

pub(super) fn window_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "mid"]).unwrap()
}

/// The quantile's three sketches (docs/PLAN.md task 272 (d), windows state
/// 10): a running one with no window, a windowed one, whose `front` rows
/// keep what their buckets held before them, and one looking ahead, so rows
/// are held across the save; each with its level.
pub(super) fn windows_quantile_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "median", "tree": ["ewm_quantile", ["col", "mid"], {"half_life": 5.0, "quantile": 0.5}]},
               {"name": "high", "tree": ["ewm_quantile", ["abs", ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.9}]},
               {"name": "ahead", "tree": ["rewm_quantile", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "quantile": 0.25}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The moments operator (task 554): a skew under a window, whose model keeps
/// its ring of rows, and an autocorrelation at a lag of the clock, whose
/// model keeps its lag buffer, each a group's model in the state.
pub(super) fn windows_moments_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "skew", "tree": ["ewm_moments", ["legs", ["col", "mid"]], {"half_life": 5.0, "window_size": 10.0, "powers": [3], "lags": [0.0], "kind": "standardized", "bias": true}]},
               {"name": "ac", "tree": ["ewm_moments", ["legs", ["col", "mid"], ["col", "mid"]], {"half_life": 5.0, "powers": [1, 1], "lags": [0.0, 2.0], "kind": "standardized", "bias": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The extrema (task 561, windows state 13): a windowed maximum and a
/// minimum under `"left"`, a maximum looking ahead, so rows are held across
/// the save, a running maximum since an event, and a windowed minimum since
/// one with its own `max_state_bytes`.
pub(super) fn windows_extrema_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "hi", "tree": ["rolling_max", ["col", "mid"], {"window_size": 10.0}]},
               {"name": "lo", "tree": ["rolling_min", ["col", "mid"], {"window_size": 10.0, "closed": "left"}]},
               {"name": "ahead", "tree": ["rrolling_max", ["col", "mid"], {"window_size": 10.0}]},
               {"name": "peak", "tree": ["-", ["col", "mid"], ["rolling_max", ["col", "mid"], {"since": [">", ["col", "mid"], ["lit", 100.3]]}]]},
               {"name": "low", "tree": ["rolling_min", ["col", "mid"], {"window_size": 10.0, "since": [">", ["col", "mid"], ["lit", 100.3]], "max_state_bytes": 1000000}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// `ties = "prefix"` (task 675): a kernel's and a profile's `ties`, written
/// only where it is not the default, on a mean, a windowed extremum, a sum
/// looking ahead (so rows are held across the save) and a profile, each read
/// at its row.
pub(super) fn windows_ties_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "mean", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "ties": "prefix"}]},
               {"name": "hi", "tree": ["rolling_max", ["col", "mid"], {"window_size": 10.0, "ties": "prefix"}]},
               {"name": "ahead", "tree": ["rewm_sum", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "closed": "left", "ties": "prefix"}]},
               {"name": "phase", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 5.0, "ties": "prefix"}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The row operators of task 564 (windows state 14): a run length exact
/// and under a `tol`, a clock lag and drift whose sums are open across the
/// save, a clock step's mean, corrected spread and count of repeats, beside
/// an increment and a window looking ahead, so rows are held. The arrival
/// is the clock, and the event a lag behind it that moves.
pub(super) fn windows_rows_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "held", "tree": ["run_length", [">", ["col", "mid"], ["lit", 100.0]]]},
               {"name": "near", "tree": ["run_length", ["col", "mid"], {"abs_tol": 0.5}]},
               {"name": "lag", "tree": ["clock_lag", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "drift", "tree": ["clock_drift", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "step", "tree": ["increment", ["col", "mid"]]},
               {"name": "cadence", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "mean"}]},
               {"name": "jitter", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "std", "bias": false}]},
               {"name": "repeats", "tree": ["clock_step", ["col", "mid"], {"half_life": 5.0, "stat": "zeros"}]},
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// Row operators alone (windows state 15, task 78): grouped `clock_step`,
/// `increment`, `run_length`, `clock_drift` and `tick_sign` with no window
/// operator, so the core carries zero kernels and zero outputs (no
/// placeholder sum kernel).
pub(super) fn windows_row_only_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "held", "tree": ["run_length", [">", ["col", "mid"], ["lit", 100.0]]]},
               {"name": "drift", "tree": ["clock_drift", ["col", "t"], {"event": ["-", ["col", "t"], ["*", ["abs", ["col", "mid"]], ["lit", 0.001]]], "half_life": 5.0}]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]},
               {"name": "sign", "tree": ["tick_sign", ["col", "mid"]]},
               {"name": "cadence", "tree": ["clock_step", ["col", "t"], {"half_life": 5.0, "stat": "mean"}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

pub(super) fn window_row_only_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "g", "mid", "cum"]).unwrap()
}

/// The invert node (PLAN 563, windows state 14): a root of the row beside
/// a mean looking ahead, so rows are held across the save, and a mean of
/// the roots, every parameter of the node written.
pub(super) fn windows_invert_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "root", "tree": ["invert", ["+", ["**", ["unknown"], ["lit", 3.0]], ["unknown"]], ["col", "mid"], ["lit", -10.0], ["lit", 10.0], {"increasing": true, "abs_tol": 1e-10, "rel_tol": 1e-12, "detail": false}]},
               {"name": "smooth", "tree": ["ewm_mean", ["invert", ["-", ["exp", ["unknown"]], ["lit", 1.0]], ["col", "mid"], ["lit", 0.0], ["lit", 10.0], {"increasing": true}], {"half_life": 5.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The same two means on the `Int64` clock, under a fractional `gap_cap`,
/// and an `increment` of an integer input (task 200; review round 5, B1):
/// the rows' `off` in the integer form, and the increment's previous value
/// kept as an integer.
pub(super) fn windows_int_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 20.0, "window_size": 40.0}]},
               {"name": "ahead", "tree": ["-", ["rewm_mean", ["col", "mid"], {"half_life": 20.0, "window_size": 40.0}], ["col", "mid"]]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]}
             ],
             "clock": "ti", "gap_cap": 200.5}"#,
    )
    .unwrap()
}

/// Two periodic profiles (PLAN 560) on a zoned clock: a weighted mean read
/// with the stamp's rows, so rows are held across the save, and a biased
/// variance read before them, from an offset; each group's buckets.
pub(super) fn windows_profile_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "weight": ["col", "w"]}]},
               {"name": "spread", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "stat": "var", "bias": true, "closed": "left", "offset": "3s"}]},
               {"name": "median", "tree": ["ewm_profile", ["col", "mid"], {"period": "4s", "bins": 2, "half_life": "20s", "stat": "quantile", "quantile": 0.5, "window_size": "5s", "weight": ["col", "w"]}]},
               {"name": "high", "tree": ["ewm_profile", ["col", "mid"], {"period": "10s", "bins": 5, "half_life": "20s", "stat": "quantile", "quantile": 0.9}]}
             ],
             "clock": "ts", "gap_cap": "50s", "group": "g"}"#,
    )
    .unwrap()
}

/// Two tick signs and an increment. The first signs `mid` in
/// tenths, an integer input whose step is often 0, so the sign carried over
/// a step of 0 is read across the save; the second signs `mid` itself inside
/// a decayed sum, the signed flow. Each tick sign's carried sign rides in
/// its group's `prev` past the increments' previous values.
pub(super) fn windows_tick_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "sign", "tree": ["tick_sign", ["cast", ["*", ["col", "mid"], ["lit", 10.0]], "Int64"]]},
               {"name": "flow", "tree": ["ewm_sum", ["*", ["tick_sign", ["col", "mid"]], ["col", "cum"]], {"half_life": 5.0, "window_size": 10.0}]},
               {"name": "step", "tree": ["increment", ["col", "cum"]]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

/// The clock in Amsterdam's zone, the same instants.
pub(super) fn window_profile_input(df: &DataFrame) -> DataFrame {
    let zone = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
    let ts = df
        .column("ts")
        .unwrap()
        .to_physical_repr()
        .as_materialized_series()
        .i64()
        .unwrap()
        .clone()
        .into_datetime(TimeUnit::Nanoseconds, zone.clone())
        .into_column();
    assert_eq!(
        ts.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, zone),
        "a zoned clock"
    );
    let mut out = df.select(["ts", "g", "mid", "w"]).unwrap();
    out.with_column(ts).unwrap();
    out
}

/// The same profiles' forms on a number clock: a period in clock units.
/// `shape` reads at least four rows, one more than its three terms: with
/// three, the fit passes through every row, so at the row's own phase the
/// variance is 0 in exact arithmetic and its rounding's sign decides
/// between a withheld read and one of `1e-19`. Apple's and Windows Server
/// 2022's `exp2` (in the decay) put that sign on either side.
pub(super) fn windows_profile_units_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "level", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 12.0, "weight": ["col", "w"], "stat": "std"}]},
               {"name": "recent", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "bins": 3, "half_life": 12.0, "window_size": 20.0, "closed": "both", "min_samples": 2}]},
               {"name": "shape", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "harmonics": 1, "half_life": 12.0, "window_size": 4.0, "stat": "var", "weight": ["col", "w"], "min_samples": 4}]},
               {"name": "curve", "tree": ["ewm_profile", ["col", "mid"], {"period": 6.0, "harmonics": 2, "half_life": 12.0, "weight": ["col", "w"]}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

/// The cross-group operators (PLAN 584, P1b-5): three groups at each stamp,
/// saved before the open stamp closes, so a `"right"` mean (past half its cap, so its
/// warning is raised), a `"right"` quantile's open rows, a `"left"` weighted
/// deviation's last value, a `"left"` rank's stamp before, a neighbors
/// mean of each side and a reference read whose row is seen are all held.
pub(super) fn windows_cross_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "m", "tree": ["cross_mean", ["col", "mid"], {"closed": "right", "max_state_bytes": 200}]},
               {"name": "s", "tree": ["cross_std", ["col", "mid"], {"closed": "left", "weight": ["col", "w"]}]},
               {"name": "r", "tree": ["cross_rank", ["col", "mid"], {"closed": "left"}]},
               {"name": "q", "tree": ["cross_quantile", ["col", "mid"], {"closed": "right", "quantile": 0.5}]},
               {"name": "nr", "tree": ["cross_mean", ["col", "mid"], {"closed": "right", "neighbors": "nb"}]},
               {"name": "nl", "tree": ["cross_mean", ["col", "mid"], {"closed": "left", "neighbors": "nb"}]},
               {"name": "ref", "tree": ["cross_ref", ["col", "mid"], {"closed": "right", "where": ["==", ["col", "k"], ["lit", "a"]]}]}
             ],
             "clock": "tc", "gap_cap": 100.0, "group": "k"}"#,
    )
    .unwrap()
}

/// Three groups a stamp: a stamp every third row, the groups `a`, `b` and
/// `c`, each row's neighbors the other two groups.
pub(super) fn window_cross_input(df: &DataFrame) -> DataFrame {
    let n = df.height();
    let keys = ["a", "b", "c"];
    // A stamp ends at the save (`SPLIT`), so the run resumes at the next
    // one with the last stamp's rows still open in the `"right"` operators.
    let tc: Vec<f64> = (0..n).map(|i| ((i + 1) / 3) as f64).collect();
    let k: Vec<&str> = (0..n).map(|i| keys[i % 3]).collect();
    let nb: Vec<Series> = (0..n)
        .map(|i| {
            let others: Vec<&str> = keys.iter().copied().filter(|g| *g != keys[i % 3]).collect();
            Series::new("".into(), others)
        })
        .collect();
    let mut out = df.select(["mid", "w"]).unwrap();
    out.with_column(Column::new("tc".into(), tc)).unwrap();
    out.with_column(Column::new("k".into(), k)).unwrap();
    out.with_column(Column::new("nb".into(), nb)).unwrap();
    out
}

pub(super) fn windows_cross_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_cross_config(), window_cross_input(&frame()))
}

pub(super) fn windows_cross_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_cross_config(), bytes, input)
}

pub(super) fn window_tick_input(df: &DataFrame) -> DataFrame {
    df.select(["t", "mid", "cum"]).unwrap()
}

pub(super) fn window_int_input(df: &DataFrame) -> DataFrame {
    df.select(["ti", "mid", "cum"]).unwrap()
}

pub(super) fn windows_first_of(config: WindowsConfig, input: DataFrame) -> (Vec<u8>, DataFrame) {
    let mut run = WindowsRun::new(config, input.schema()).unwrap();
    run.feed(&input.slice(0, SPLIT), None).unwrap();
    assert!(run.held() > 0, "rows held across the save");
    (
        run.save_bytes().unwrap(),
        input.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn windows_run_of(config: WindowsConfig, bytes: &[u8], input: &DataFrame) -> Ran {
    let mut run = WindowsRun::load_bytes(bytes, config, input.schema())?;
    let again = run.save_bytes()?;
    let fed = run.feed(input, None).map_err(|e| e.to_string())?;
    let finished = run.finish().map_err(|e| e.to_string())?;
    Ok((
        again,
        vec![("feed".into(), fed), ("finish".into(), finished)],
    ))
}

pub(super) fn windows_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_config(), window_input(&frame()))
}

pub(super) fn windows_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_config(), bytes, input)
}

pub(super) fn windows_profile_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_profile_config(), window_profile_input(&frame()))
}

pub(super) fn windows_profile_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_profile_config(), bytes, input)
}

pub(super) fn windows_profile_units_first() -> (Vec<u8>, DataFrame) {
    let df = frame().select(["t", "g", "mid", "w"]).unwrap();
    windows_first_of(windows_profile_units_config(), df)
}

pub(super) fn windows_profile_units_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_profile_units_config(), bytes, input)
}

pub(super) fn windows_quantile_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_quantile_config(), window_input(&frame()))
}

pub(super) fn windows_quantile_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_quantile_config(), bytes, input)
}

pub(super) fn windows_moments_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_moments_config(), window_input(&frame()))
}

pub(super) fn windows_moments_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_moments_config(), bytes, input)
}

pub(super) fn windows_extrema_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_extrema_config(), window_input(&frame()))
}

pub(super) fn windows_extrema_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_extrema_config(), bytes, input)
}

pub(super) fn windows_ties_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_ties_config(), window_input(&frame()))
}

pub(super) fn windows_ties_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_ties_config(), bytes, input)
}

pub(super) fn windows_exact_order_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "q_lin", "tree": ["rolling_quantile", ["col", "mid"], {"quantile": 0.4, "window_size": 10.0, "interpolation": "linear"}]},
               {"name": "q_fwd", "tree": ["rrolling_quantile", ["col", "mid"], {"quantile": 0.5, "window_size": 8.0, "interpolation": "midpoint"}]},
               {"name": "rk", "tree": ["rolling_rank", ["col", "mid"], {"window_size": 10.0, "method": "average"}]},
               {"name": "pt", "tree": ["ewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 10.0, "adjust": true}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

pub(super) fn windows_exact_order_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_exact_order_config(), window_input(&frame()))
}

pub(super) fn windows_exact_order_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_exact_order_config(), bytes, input)
}

/// A windowed kernel's operators on two columns (PLAN 584 B4c, WIN-8): `x`
/// valued on the first 20 rows and null after, `y` on every row, a
/// half-life of a twentieth of a row apart, so `x`'s sums sit 1,200
/// half-lives from the newest row at the save. Each operator keeps its own
/// anchor on each held row: `x`'s at its last valued row, `y`'s at the row,
/// in both stacks (row 0 leaves at 71 and turns the rest over).
pub(super) fn windows_anchors_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "xm", "tree": ["ewm_mean", ["col", "x"], {"half_life": 0.05, "window_size": 70.0}]},
               {"name": "xv", "tree": ["ewm_var", ["col", "x"], {"half_life": 0.05, "window_size": 70.0}]},
               {"name": "ym", "tree": ["ewm_mean", ["col", "y"], {"half_life": 0.05, "window_size": 70.0}]}
             ],
             "clock": "t", "gap_cap": 50.0}"#,
    )
    .unwrap()
}

pub(super) fn windows_anchors_input() -> DataFrame {
    let mut r = lcg(584);
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let x: Vec<Option<f64>> = (0..N)
        .map(|i| (i < 20).then(|| 40.0 + 10.0 * r()))
        .collect();
    let y: Vec<f64> = (0..N).map(|_| 5.0 * r()).collect();
    df!("t" => t, "x" => x, "y" => y).unwrap()
}

pub(super) fn windows_anchors_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_anchors_config(), windows_anchors_input())
}

pub(super) fn windows_anchors_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_anchors_config(), bytes, input)
}

pub(super) fn windows_tick_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_tick_config(), window_tick_input(&frame()))
}

pub(super) fn windows_tick_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_tick_config(), bytes, input)
}

pub(super) fn windows_rows_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_rows_config(), window_input(&frame()))
}

pub(super) fn windows_rows_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_rows_config(), bytes, input)
}

pub(super) fn windows_row_only_first() -> (Vec<u8>, DataFrame) {
    let input = window_row_only_input(&frame());
    let mut run = WindowsRun::new(windows_row_only_config(), input.schema()).unwrap();
    run.feed(&input.slice(0, SPLIT), None).unwrap();
    assert_eq!(run.held(), 0, "a row-only run holds no rows");
    assert_eq!(run.queued(), 0, "a row-only run queues no placeholder rows");
    (
        run.save_bytes().unwrap(),
        input.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(super) fn windows_row_only_run(bytes: &[u8], input: &DataFrame) -> Ran {
    let mut run = WindowsRun::load_bytes(bytes, windows_row_only_config(), input.schema())?;
    let again = run.save_bytes()?;
    let fed = run.feed(input, None).map_err(|e| e.to_string())?;
    let finished = run.finish().map_err(|e| e.to_string())?;
    assert_eq!(finished.height(), 0, "a row-only run holds no rows");
    Ok((again, vec![("feed".into(), fed)]))
}

pub(super) fn windows_invert_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_invert_config(), window_input(&frame()))
}

pub(super) fn windows_invert_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_invert_config(), bytes, input)
}

/// STL and MSTL (windows state 14): a ring of six learned rows a group,
/// with an operator looking ahead so rows are held across the save.
pub(super) fn windows_stl_config() -> WindowsConfig {
    serde_json::from_str(
        r#"{"formulas": [
               {"name": "trend", "tree": ["stl", ["col", "mid"], {"period": 2, "seasonal": 3, "window_rows": 6, "lag": 1}]},
               {"name": "season", "tree": ["mstl", ["col", "mid"], {"periods": [2, 3], "windows": [3, 3], "window_rows": 7, "lag": 0, "closed": "right", "component": "seasonal", "season": 3}]},
               {"name": "ahead", "tree": ["rewm_mean", ["col", "mid"], {"half_life": 5.0, "window_size": 3.0}]}
             ],
             "clock": "t", "gap_cap": 50.0, "group": "g"}"#,
    )
    .unwrap()
}

/// Groups whose rings stand, at the save, in each form a ring takes: full
/// (six rows, its head back at 0), wrapped past six (its head at 2),
/// filling (three rows), empty (its rows' values all null), and emptied (a
/// gap past `gap_cap` started it over, at a row with no value).
pub(super) fn window_stl_input() -> DataFrame {
    let mut g: Vec<&str> = Vec::with_capacity(N);
    let mut mid: Vec<Option<f64>> = Vec::with_capacity(N);
    let plan: [(&str, usize, bool); 6] = [
        ("cut", 5, true),
        ("full", 6, true),
        ("wrap", 8, true),
        ("fill", 3, true),
        ("empty", 3, false),
        ("bulk", 40, true),
    ];
    for (name, rows, valued) in plan {
        for _ in 0..rows {
            g.push(name);
            mid.push(valued.then_some(0.0));
        }
    }
    // The cut group's next row, past the gap cap, with no value.
    g.push("cut");
    mid.push(None);
    while g.len() < SPLIT {
        g.push("bulk");
        mid.push(Some(0.0));
    }
    let after = ["full", "wrap", "fill", "empty", "cut"];
    for i in SPLIT..N {
        g.push(after[i % after.len()]);
        mid.push(Some(0.0));
    }
    // Values of two seasons and a trend, from arithmetic alone.
    let mid: Vec<Option<f64>> = mid
        .iter()
        .enumerate()
        .map(|(i, v)| v.map(|_| [1.5, -0.5][i % 2] + [0.25, 0.0, -0.75][i % 3] + 0.03 * i as f64))
        .collect();
    let t: Vec<f64> = (0..N).map(|i| i as f64).collect();
    assert_eq!(g.len(), N);
    df!("t" => t, "g" => g, "mid" => mid).unwrap()
}

pub(super) fn windows_stl_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_stl_config(), window_stl_input())
}

pub(super) fn windows_stl_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_stl_config(), bytes, input)
}

pub(super) fn windows_int_first() -> (Vec<u8>, DataFrame) {
    windows_first_of(windows_int_config(), window_int_input(&frame()))
}

pub(super) fn windows_int_run(bytes: &[u8], input: &DataFrame) -> Ran {
    windows_run_of(windows_int_config(), bytes, input)
}
