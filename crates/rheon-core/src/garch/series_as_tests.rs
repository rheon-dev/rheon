//! Tests of one series' own lines (`garch/series.rs`): its state's shape and
//! value checks, its start, its learning and step, and the projections and
//! bounds they rest on. Each states the behaviour against its definition.

use super::super::fit as fitting;
use super::*;
use crate::Garch;
use crate::oracle;

fn cfg(vol: GarchVol, dist: GarchDist) -> GarchCfg {
    GarchCfg {
        n_targets: 1,
        vol,
        dist,
        truncation: None,
        variance_targeting: false,
        warm_rows: 4,
        warm_span: None,
        horizons: Vec::new(),
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        n_inputs: 0,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    }
}

fn garch() -> GarchCfg {
    cfg(GarchVol::Garch, GarchDist::Normal)
}

fn figarch(truncation: usize) -> GarchCfg {
    GarchCfg {
        truncation: Some(truncation),
        ..cfg(GarchVol::Figarch, GarchDist::Normal)
    }
}

fn with_inputs(q: usize) -> GarchCfg {
    GarchCfg {
        n_inputs: q,
        ..garch()
    }
}

fn decaying(c: GarchCfg) -> GarchCfg {
    GarchCfg {
        decay: crate::Decay::Halflife(100.0),
        ..c
    }
}

/// Parameters inside each process's set, the shape's after.
fn inside(c: &GarchCfg) -> Vec<f64> {
    let mut th = match c.vol {
        GarchVol::Garch => vec![0.1, 0.1, 0.8],
        GarchVol::Gjr => vec![0.1, 0.05, 0.05, 0.8],
        GarchVol::Egarch => vec![0.0, 0.1, 0.0, 0.9],
        GarchVol::Figarch => vec![0.1, 0.2, 0.4, 0.5],
    };
    th.extend(std::iter::repeat_n(0.1, c.q()));
    th.extend(match c.dist {
        GarchDist::Normal => &[][..],
        GarchDist::T => &[8.0][..],
        GarchDist::Skewt => &[8.0, 0.1][..],
    });
    th
}

/// A started series of valid shape and values.
fn started(c: &GarchCfg) -> Series {
    let mut s = Series::new(c);
    s.started = true;
    s.sound = true;
    s.theta = inside(c);
    s.filter = Filter::new(c.vol, c.k(), c.truncation(), 1.0);
    s.w_sum = 10.0;
    s.mean_e2 = 1.0;
    s
}

/// A series still buffering `rows` rows of its start.
fn buffering(c: &GarchCfg, rows: usize) -> Series {
    let mut s = Series::new(c);
    s.buffer = vec![[0.1, 1.0]; rows];
    s.xbuf = vec![0.5; rows * c.q()];
    s.w_sum = rows as f64;
    s
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (u, v) = (lcg(state), lcg(state));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs().max(1e-300),
        "{what}: {got} against {want}"
    );
}

/// The packed lower triangle of a row-major symmetric matrix.
fn packed(m: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|i| (0..=i).map(move |j| m[i * n + j]))
        .collect()
}

// --- the state's encoding -------------------------------------------------

/// A decay's fields are written only where they differ from their default
/// (0 for `V` and the mean of `z⁴`, 1 for the forward scale), and read back
/// as that default where they are not written.
#[test]
fn a_decay_field_at_its_default_is_left_out_and_read_back_as_that_default() {
    let c = garch();
    let keys = ["w2_sum", "mean_z4", "forward"];
    let mut s = started(&c);
    let at_default = serde_json::to_value(&s).unwrap();
    for k in keys {
        assert!(at_default.get(k).is_none(), "{k} written at its default");
    }
    let back: Series = serde_json::from_value(at_default).unwrap();
    assert_eq!(back.forward, 1.0);
    assert_eq!(back.w2_sum, 0.0);
    assert_eq!(back.mean_z4, 0.0);
    s.w2_sum = 2.5;
    s.mean_z4 = 3.5;
    s.forward = 8.0;
    let held = serde_json::to_value(&s).unwrap();
    for k in keys {
        assert!(held.get(k).is_some(), "{k} not written");
    }
    let back: Series = serde_json::from_value(held).unwrap();
    assert_eq!((back.w2_sum, back.mean_z4, back.forward), (2.5, 3.5, 8.0));
}

/// The factors are `2^unit` and `2^(−2 unit)`, each held to the exponents a
/// normal double has.
#[test]
fn the_factors_are_the_powers_of_two_the_unit_names() {
    let mut s = Series::new(&garch());
    for u in [
        0, 1, -1, 3, -3, 5, 100, -100, 511, -511, 600, -600, 2000, -2000,
    ] {
        s.unit = u;
        let want = (
            2f64.powi(u.clamp(-1022, 1023)),
            2f64.powi((-2 * u).clamp(-1022, 1023)),
        );
        assert_eq!(s.factors(), want, "unit {u}");
    }
}

// --- the state's shape ----------------------------------------------------

/// One way of making a state wrong.
type Spoil = fn(&mut Series);

/// Every part of the shape is checked: a state wrong in any one is refused.
#[test]
fn a_state_wrong_in_any_part_of_its_shape_is_refused() {
    let c = garch();
    assert!(started(&c).has_shape(&c), "the started state");
    assert!(Series::new(&c).has_shape(&c), "the fresh state");
    let wrong: [(&str, Spoil); 14] = [
        ("theta", |s| s.theta.push(0.0)),
        ("xbar", |s| s.xbar.push(0.0)),
        ("xbuf", |s| s.xbuf.push(0.0)),
        ("h long", |s| s.h.push(0.0)),
        ("h short", |s| {
            s.h.pop();
        }),
        ("zbins", |s| s.zbins.push(0.0)),
        ("sens", |s| {
            s.filter.sens.pop();
        }),
        ("ring", |s| s.filter.ring.push(1.0)),
        ("started with a row", |s| s.buffer.push([0.1, 1.0])),
        ("started with a try", |s| s.tried = 5),
        ("started with a try and a row", |s| {
            s.tried = 5;
            s.buffer.push([0.1, 1.0]);
        }),
        ("started with a head", |s| {
            s.buffer = vec![[0.1, 1.0]; 2];
            s.head = 1;
        }),
        ("a decay's sum without a decay", |s| s.w2_sum = 1.0),
        ("a row counted since no try", |s| s.since = 1),
    ];
    for (what, spoil) in wrong {
        let mut s = started(&c);
        spoil(&mut s);
        assert!(!s.has_shape(&c), "{what}");
    }

    // with inputs, `xbuf` is `q` a buffered row
    let c = with_inputs(2);
    assert!(buffering(&c, 3).has_shape(&c));
    let mut s = buffering(&c, 3);
    s.xbuf.pop();
    assert!(!s.has_shape(&c), "xbuf one short");
    let mut s = buffering(&c, 3);
    s.xbuf.truncate(5);
    assert!(!s.has_shape(&c), "xbuf 3 + 2 rather than 3 * 2");

    // FIGARCH's ring holds `M` squared residuals, its head among them
    let c = figarch(4);
    assert!(started(&c).has_shape(&c), "FIGARCH");
    let mut s = started(&c);
    s.filter.ring.pop();
    assert!(!s.has_shape(&c), "a short ring");
    let mut s = started(&c);
    s.filter.head = 4;
    assert!(!s.has_shape(&c), "a head past the ring");

    // EGARCH's bins
    let c = cfg(GarchVol::Egarch, GarchDist::Normal);
    assert!(started(&c).has_shape(&c), "EGARCH");
    let mut s = started(&c);
    s.zbins.pop();
    assert!(!s.has_shape(&c), "63 bins");
}

/// Before a try the buffer is under its first try's rows (four times those
/// for a state that tried under an older rule), or any length under a span.
#[test]
fn a_buffer_before_a_try_is_under_the_rows_of_the_first_try() {
    let c = garch(); // warm_rows 4
    assert!(buffering(&c, 3).has_shape(&c));
    assert!(!buffering(&c, 4).has_shape(&c), "4 rows without a try");
    assert!(!buffering(&c, 15).has_shape(&c), "15 rows without a try");
    // a state of schema 71: `refits` counted, no try recorded
    for (rows, ok) in [(4, true), (15, true), (16, false)] {
        let mut s = buffering(&c, rows);
        s.refits = 1;
        assert_eq!(s.has_shape(&c), ok, "{rows} rows after an older try");
    }
    let span = GarchCfg {
        warm_span: Some(100.0),
        ..garch()
    };
    assert!(
        buffering(&span, 40).has_shape(&span),
        "a span bounds no rows"
    );
}

/// After a try, the rows since it are under the rows it held, the buffer is
/// within its bound, and a ring's head is one of its rows.
#[test]
fn a_tried_buffer_is_within_its_bound_with_its_head_among_its_rows() {
    let base = garch();
    let five = Garch::state_bytes(&base, 5);
    let c = GarchCfg {
        max_state_bytes: Some(five),
        ..base
    };
    assert_eq!(super::bound(&c), 5);
    let tried = |rows: usize, since: u64, head: usize| {
        let mut s = buffering(&c, rows);
        s.tried = 3;
        s.refits = 1;
        s.since = since;
        s.head = head;
        s
    };
    assert!(
        tried(3, 2, 0).has_shape(&c),
        "one row short of the next try"
    );
    assert!(tried(3, 0, 0).has_shape(&c), "just tried");
    assert!(!tried(3, 3, 0).has_shape(&c), "the next try is due");
    assert!(tried(5, 0, 0).has_shape(&c), "at the bound");
    assert!(!tried(6, 0, 0).has_shape(&c), "past the bound");
    assert!(tried(3, 0, 1).has_shape(&c), "a ring's head inside");
    assert!(tried(3, 0, 2).has_shape(&c), "a ring's last row");
    assert!(!tried(3, 0, 3).has_shape(&c), "a head past the rows");
}

// --- the state's values ---------------------------------------------------

/// Every value the state holds is in its range: a state with any one outside
/// is refused.
#[test]
fn a_state_with_any_value_out_of_its_range_is_refused() {
    let c = garch();
    assert!(started(&c).has_values(&c), "the started state");
    // a fresh series holds no parameters, and none are read before a start
    assert!(Series::new(&c).has_values(&c), "the fresh state");
    let inf = f64::INFINITY;
    let wrong: [(&str, Spoil); 18] = [
        ("w_sum below 0", |s| s.w_sum = -1.0),
        ("w_sum infinite", |s| s.w_sum = f64::INFINITY),
        ("mean_e2 below 0", |s| s.mean_e2 = -1.0),
        ("mean_e2 infinite", |s| s.mean_e2 = f64::INFINITY),
        ("kappa infinite", |s| s.kappa = f64::INFINITY),
        ("slope infinite", |s| s.slope = f64::INFINITY),
        ("h infinite", |s| s.h[0] = f64::INFINITY),
        ("w2_sum below 0", |s| s.w2_sum = -1.0),
        ("w2_sum infinite", |s| s.w2_sum = f64::INFINITY),
        ("mean_z4 below 0", |s| s.mean_z4 = -1.0),
        ("mean_z4 infinite", |s| s.mean_z4 = f64::INFINITY),
        ("lag not a number", |s| s.filter.lag[0] = f64::NAN),
        ("sens not a number", |s| s.filter.sens[0] = f64::NAN),
        ("theta not a number", |s| s.theta[0] = f64::NAN),
        ("theta infinite", |s| s.theta[0] = f64::INFINITY),
        ("alpha below 0", |s| s.theta[1] = -0.1),
        ("persistence past 1", |s| s.theta[2] = 1.2),
        ("omega below 0", |s| s.theta[0] = -1.0),
    ];
    for (what, spoil) in wrong {
        let mut s = started(&c);
        spoil(&mut s);
        assert!(!s.has_values(&c), "{what}");
    }
    let c = with_inputs(1);
    assert!(started(&c).has_values(&c), "one input");
    let mut s = started(&c);
    s.xbar[0] = inf;
    assert!(!s.has_values(&c), "xbar infinite");
    let mut s = buffering(&c, 2);
    s.xbuf[1] = f64::NAN;
    assert!(!s.has_values(&c), "xbuf not a number");

    let c = cfg(GarchVol::Egarch, GarchDist::Normal);
    let mut s = started(&c);
    s.zbins[3] = 2.0;
    assert!(s.has_values(&c), "a counted bin");
    for bad in [-1.0, inf, f64::NAN] {
        let mut s = started(&c);
        s.zbins[3] = bad;
        assert!(!s.has_values(&c), "a bin of {bad}");
    }

    let c = figarch(3);
    assert!(started(&c).has_values(&c), "FIGARCH");
    let mut s = started(&c);
    s.filter.ring = vec![0.0, 2.0, 1.0];
    assert!(s.has_values(&c), "a ring of squares");
    for bad in [-1.0, inf] {
        let mut s = started(&c);
        s.filter.ring[1] = bad;
        assert!(!s.has_values(&c), "a ring holding {bad}");
    }
}

/// A buffered row's residual and weight are numbers, the weight above 0 (or,
/// under a decay, 0 where a scaling took it).
#[test]
fn a_buffered_row_has_a_finite_residual_and_a_weight_above_0() {
    let one = |c: &GarchCfg, row: [f64; 2]| {
        let mut s = buffering(c, 1);
        s.buffer[0] = row;
        s.has_values(c)
    };
    let (plain, decay) = (garch(), decaying(garch()));
    let inf = f64::INFINITY;
    for c in [&plain, &decay] {
        assert!(one(c, [0.1, 1.0]));
        assert!(one(c, [0.0, 0.5]));
        assert!(!one(c, [inf, 1.0]));
        assert!(!one(c, [f64::NAN, 1.0]));
        assert!(!one(c, [0.1, inf]));
        assert!(!one(c, [0.1, -1.0]));
    }
    assert!(!one(&plain, [0.1, 0.0]), "no decay takes a weight to 0");
    assert!(one(&decay, [0.1, 0.0]), "a decay may");
}

/// A t's `ν` lies in `[2.05, 300]` and a skewed t's `|λ| ≤ 0.99`.
#[test]
fn a_shape_outside_its_range_is_refused() {
    let t = cfg(GarchVol::Garch, GarchDist::T);
    let at = |c: &GarchCfg, i: usize, v: f64| {
        let mut s = started(c);
        s.theta[i] = v;
        s.has_values(c)
    };
    for (v, ok) in [(2.05, true), (300.0, true), (2.0, false), (301.0, false)] {
        assert_eq!(at(&t, 3, v), ok, "t: nu {v}");
    }
    let sk = cfg(GarchVol::Garch, GarchDist::Skewt);
    assert!(started(&sk).has_values(&sk));
    assert!(!at(&sk, 3, 1.0), "skewt: nu 1");
    for (v, ok) in [(0.99, true), (-0.99, true), (0.995, false), (-1.0, false)] {
        assert_eq!(at(&sk, 4, v), ok, "skewt: lambda {v}");
    }
}

// --- reading --------------------------------------------------------------

/// The variance read before a row is the recursion's at the lags, `ω + α e²
/// + β s`, and not a number before the start.
#[test]
fn the_variance_read_is_the_recursion_and_none_before_a_start() {
    let c = garch();
    let mut s = started(&c);
    s.filter.lag = [2.0, 1.0, 3.0];
    let want = 0.1 + 0.1 * 2.0 + 0.8 * 3.0;
    let mut dl = [0.0; 3];
    near(s.read(&c, &[], &mut dl), want, 1e-14, "read");
    near(s.variance(&c, &[]), want, 1e-14, "variance");
    near(dl[0], 1.0 / want, 1e-14, "d ln s / d omega");
    s.started = false;
    assert!(s.read(&c, &[], &mut dl).is_nan());
    assert!(s.variance(&c, &[]).is_nan());
}

/// The waits are named by what happened: warming before any try, then not
/// converged where a try left no fit, and no effect where it withheld one.
#[test]
fn each_wait_is_named_by_what_the_series_has_tried() {
    let c = garch();
    let held = || inside(&c);
    let none = || vec![f64::NAN; 3];
    for (started, refits, theta, warming, not_converged, no_effect) in [
        (false, 0, none(), true, false, false),
        (false, 1, none(), false, true, false),
        (false, 2, none(), false, true, false),
        (false, 1, held(), false, false, true),
        (true, 0, held(), false, false, false),
        (true, 1, none(), false, false, false),
        (true, 1, held(), false, false, false),
    ] {
        let mut s = Series::new(&c);
        s.started = started;
        s.refits = refits;
        s.theta = theta;
        let what = format!("started {started}, refits {refits}, theta {:?}", s.theta);
        assert_eq!(s.warming(), warming, "warming: {what}");
        assert_eq!(s.not_converged(), not_converged, "not converged: {what}");
        assert_eq!(s.no_effect(), no_effect, "no effect: {what}");
    }
}

// --- the start's buffer ---------------------------------------------------

type Held = (f64, f64, [f64; 2]);

/// A buffer's rows oldest first: `(e, held weight, x)`.
fn oldest_first(s: &Series) -> Vec<Held> {
    let n = s.buffer.len();
    (0..n)
        .map(|i| {
            let at = (s.head + i) % n;
            let x = [s.xbuf[2 * at], s.xbuf[2 * at + 1]];
            (s.buffer[at][0], s.buffer[at][1], x)
        })
        .collect()
}

/// Row `i`'s residual, weight and inputs, all distinct and exact.
fn row(i: usize) -> (f64, f64, [f64; 2]) {
    let v = i as f64;
    (v + 0.5, (i % 3 + 1) as f64, [10.0 + v, 100.0 + v])
}

/// Rows enter the buffer at their forward weight and in order; the first try
/// is due at `warm_rows`; a tried buffer keeps the latest rows when it may
/// not grow, each later try due once as many rows have come as it held; and
/// a ring that may grow again is put back in order first.
#[test]
fn the_buffer_keeps_the_latest_rows_in_order_and_says_when_a_try_is_due() {
    let c = with_inputs(2); // warm_rows 4
    let mut s = Series::new(&c);
    s.forward = 4.0;
    let mut want: Vec<Held> = Vec::new();
    let mut w_sum = 0.0;
    // before any try: the buffer grows whatever `grows` says
    for i in 0..5 {
        let (e, w, x) = row(i);
        let due = s.buffer_row(&c, e, &x, w, None, false);
        want.push((e, 4.0 * w, x));
        w_sum += w;
        assert_eq!(due, i + 1 >= 4, "row {i}");
        assert_eq!(oldest_first(&s), want, "row {i}");
        assert_eq!(s.head, 0);
        assert_eq!((s.dropped, s.since), (0, 0));
        assert_eq!(s.w_sum, w_sum);
    }
    // a try that did not start held 3 rows: the next comes in 3 more
    s.tried = 3;
    s.since = 0;
    for i in 5..12 {
        let (e, w, x) = row(i);
        let due = s.buffer_row(&c, e, &x, w, None, false);
        let pushed = i - 4;
        want.remove(0);
        want.push((e, 4.0 * w, x));
        assert_eq!(s.since, pushed as u64);
        assert_eq!(due, pushed >= 3, "row {i}");
        assert_eq!(s.dropped, pushed as u64);
        assert_eq!(s.head, pushed % 5, "row {i}");
        assert_eq!(oldest_first(&s), want, "row {i}");
        assert_eq!(s.w_sum, want.iter().map(|r| r.1 / 4.0).sum::<f64>());
    }
    // head is 2 here; one more takes it to 3, where `head * q` is neither
    // `head + q` nor `head / q`
    let (e, w, x) = row(12);
    s.buffer_row(&c, e, &x, w, None, false);
    want.remove(0);
    want.push((e, 4.0 * w, x));
    assert_eq!(s.head, 3);
    // the cap holds a row more again: the ring is put in order and grows
    let (e, w, x) = row(13);
    let held = s.w_sum;
    s.buffer_row(&c, e, &x, w, None, true);
    want.push((e, 4.0 * w, x));
    assert_eq!(s.head, 0);
    assert_eq!(oldest_first(&s), want);
    assert_eq!(s.w_sum, held + w);
    assert_eq!(s.dropped, 8, "nothing let go this time");
}

/// The span start is due once its rows cover the span.
#[test]
fn a_span_start_is_due_once_its_rows_cover_the_span() {
    let c = GarchCfg {
        warm_span: Some(10.0),
        warm_rows: 1,
        ..garch()
    };
    let mut s = Series::new(&c);
    for (at, due) in [(100.0, false), (105.0, false), (110.0, true)] {
        let now = Some(crate::Stamp::from(at));
        assert_eq!(s.buffer_row(&c, 0.1, &[], 1.0, now, false), due, "{at}");
    }
}

// --- the start ------------------------------------------------------------

/// A GARCH(1,1) series with mean square exactly 2 up to rounding.
fn garch_rows(n: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut state = seed;
    let (w, a, b) = (0.1, 0.12, 0.83);
    let mut v: f64 = w / (1.0 - a - b);
    let mut e: f64 = 0.0;
    let mut out = Vec::new();
    for t in 0..n + 300 {
        v = w + a * e * e + b * v;
        e = v.sqrt() * normal(&mut state);
        if t >= 300 {
            out.push(e);
        }
    }
    let ms: f64 = out.iter().map(|e| e * e).sum::<f64>() / n as f64;
    out.iter().map(|e| [e * (2.0 / ms).sqrt(), 1.0]).collect()
}

fn filled(c: &GarchCfg, rows: &[[f64; 2]]) -> Series {
    let mut s = Series::new(c);
    s.buffer = rows.to_vec();
    s.w_sum = rows.iter().map(|r| r[1]).sum();
    s
}

/// A series at any power-of-two scale starts as the one at scale 1 does:
/// the parameters in the series' units agree to the bit, and the unit is the
/// one that brings the mean square near 1.
#[test]
fn a_start_is_the_same_at_any_power_of_two_of_the_returns_scale() {
    let c = GarchCfg {
        warm_rows: 1,
        ..garch()
    };
    let rows = garch_rows(2000, 3);
    let mut one = filled(&c, &rows);
    one.start(&c);
    assert!(one.started, "{:?}", one.theta);
    assert_eq!(one.unit, 0);
    for shift in [-300i32, 300] {
        let k = 2f64.powi(shift);
        let scaled: Vec<[f64; 2]> = rows.iter().map(|r| [r[0] * k, r[1]]).collect();
        let mut s = filled(&c, &scaled);
        s.start(&c);
        assert!(s.started, "2^{shift}");
        assert_eq!(s.unit, -shift, "2^{shift}");
        assert_eq!(s.theta, one.theta, "2^{shift}");
        assert_eq!(s.mean_e2, one.mean_e2, "2^{shift}");
        assert_eq!(s.h, one.h, "2^{shift}");
        assert_eq!(s.filter, one.filter, "2^{shift}");
    }
}

/// The replay at the fit: the filter from the backcast `b`, and the running
/// means the equal-weight means over the rows, the information `½ ∂ln s ∂ln
/// sᵀ`.
fn replay_at(c: &GarchCfg, theta: &[f64], rows: &[[f64; 2]], b: f64) -> (Filter, Vec<f64>) {
    let k = c.k();
    let mut f = Filter::new(c.vol, k, c.truncation(), b);
    let mut dl = [0.0; MAX_K];
    let mut h = vec![0.0; k * k];
    let mut mean_e2 = 0.0;
    for (i, r) in rows.iter().enumerate() {
        let s = f.predict(c.vol, &theta[..k], &[], &mut dl[..k], mean_e2);
        mean_e2 += (r[0] * r[0] - mean_e2) / (i + 1) as f64;
        for p in 0..k {
            for q in 0..k {
                h[p * k + q] += 0.5 * dl[p] * dl[q] / rows.len() as f64;
            }
        }
        f.push(c.vol, r[0], s, &dl[..k]);
    }
    (f, packed(&h, k))
}

/// `arch`'s backcast, the 0.94-weighted mean of the first 75 squares.
fn backcast_of(rows: &[[f64; 2]]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (i, r) in rows.iter().take(75).enumerate() {
        let w = 0.94f64.powi(i as i32);
        num += w * r[0] * r[0];
        den += w;
    }
    num / den
}

/// The lags before the first row are the backcast; EGARCH alone reads a
/// backcast of 0 (its first 75 rows all 0) as the rows' mean square, since
/// no logarithm is taken of 0.
#[test]
fn the_start_replays_from_the_backcast_egarch_from_the_mean_square_at_zero() {
    let zeroed = |rows: &[[f64; 2]]| {
        let mut r = rows.to_vec();
        for row in r.iter_mut().take(75) {
            row[0] = 0.0;
        }
        r
    };
    let plain = garch_rows(2000, 5);
    for (vol, rows, what) in [
        (GarchVol::Egarch, plain.clone(), "EGARCH"),
        (GarchVol::Egarch, zeroed(&plain), "EGARCH, backcast 0"),
        (GarchVol::Garch, zeroed(&plain), "GARCH, backcast 0"),
    ] {
        let c = GarchCfg {
            warm_rows: 1,
            ..cfg(vol, GarchDist::Normal)
        };
        let mut s = filled(&c, &rows);
        s.start(&c);
        assert!(s.started, "{what}: {:?}", s.theta);
        let mut b = backcast_of(&rows);
        if vol == GarchVol::Egarch && b == 0.0 {
            b = rows.iter().map(|r| r[0] * r[0]).sum::<f64>() / rows.len() as f64;
        }
        let (f, h) = replay_at(&c, &s.theta, &rows, b);
        for (i, (got, want)) in s.h.iter().zip(&h).enumerate() {
            near(*got, *want, 1e-9, &format!("{what}: H[{i}]"));
        }
        for (got, want) in s.filter.lag.iter().zip(&f.lag) {
            near(*got, *want, 1e-12, &format!("{what}: lag"));
        }
    }
}

/// A FIGARCH try reads at most `2²⁴ / M` rows, the latest: the oldest leave
/// the buffer, their weight with them, and are counted as let go.
#[test]
fn a_figarch_try_drops_the_oldest_rows_past_its_work() {
    let c = figarch(1 << 22); // a try reads 4 rows
    assert_eq!(super::super::figarch_try_rows(c.truncation()), 4);
    let mut s = Series::new(&c);
    s.forward = 4.0;
    // residuals 0: the try ends without a fit
    s.buffer = (1..=7).map(|w| [0.0, 4.0 * w as f64]).collect();
    s.w_sum = 28.0;
    s.start(&c);
    assert!(!s.started);
    assert_eq!(s.dropped, 3);
    assert_eq!(s.w_sum, 4.0 + 5.0 + 6.0 + 7.0);
    let left: Vec<f64> = s.buffer.iter().map(|r| r[1]).collect();
    assert_eq!(left, [16.0, 20.0, 24.0, 28.0]);
    assert_eq!(s.tried, 7, "the rows buffered in all");
}

/// A try puts a ring's rows and inputs back in order, oldest first.
#[test]
fn a_try_puts_a_ring_of_rows_and_inputs_back_in_order() {
    let c = with_inputs(2);
    let mut s = Series::new(&c);
    // the ring's oldest row is at 3
    let order = [2usize, 3, 4, 0, 1];
    s.buffer = order.iter().map(|&i| [0.0, i as f64 + 1.0]).collect();
    s.xbuf = order
        .iter()
        .flat_map(|&i| [i as f64, i as f64 + 0.5])
        .collect();
    s.head = 3;
    s.tried = 5;
    s.w_sum = 15.0;
    s.start(&c);
    assert!(!s.started);
    assert_eq!(s.head, 0);
    let weights: Vec<f64> = s.buffer.iter().map(|r| r[1]).collect();
    assert_eq!(weights, [1.0, 2.0, 3.0, 4.0, 5.0]);
    let xs: Vec<f64> = (0..5).flat_map(|i| [i as f64, i as f64 + 0.5]).collect();
    assert_eq!(s.xbuf, xs);
}

// --- a try's outcome ------------------------------------------------------

fn outcome(theta: Vec<f64>, lr: f64, collinear: bool, sound: bool, se_ok: bool) -> StartFit {
    StartFit {
        theta,
        sound,
        lr,
        collinear,
        d_se: None,
        se_ok,
        lr_scale: 1.0,
        qml_scale: 1.0,
    }
}

/// Rows buffered to a try's outcome: 3 held and 5 already let go.
fn tried_with(c: &GarchCfg) -> Series {
    let mut s = buffering(c, 3);
    s.dropped = 5;
    s
}

/// A try that does not start keeps its buffer and counts the rows seen, and
/// its wait is named by its cause: not identified (no evidence, collinear
/// inputs, or parameters not localized), or not converged (no fit, or one
/// short of its optimum). Identification is checked before the optimum.
#[test]
fn a_try_that_does_not_start_is_named_by_its_cause() {
    let c = garch();
    let th = vec![0.1, 0.1, 0.8];
    let waits = |got: Option<StartFit>, v: f64| {
        let mut s = tried_with(&c);
        s.settle(&c, got, 1.0, v, 0);
        assert!(!s.started);
        assert_eq!(s.refits, 1);
        assert_eq!((s.tried, s.since), (8, 0), "3 held and 5 let go");
        assert_eq!(s.buffer.len(), 3);
        s
    };
    let named = |s: &Series| (s.no_effect(), s.not_converged());
    let withheld = waits(Some(outcome(th.clone(), 0.0, false, true, true)), 1.0);
    assert_eq!(named(&withheld), (true, false), "no evidence");
    assert_eq!(withheld.theta, th);
    let s = waits(Some(outcome(th.clone(), 1e9, true, true, true)), 1.0);
    assert_eq!(named(&s), (true, false), "collinear");
    assert_eq!(s.theta, th);
    let s = waits(Some(outcome(th.clone(), 1e9, false, false, true)), 1.0);
    assert_eq!(named(&s), (false, true), "short of the optimum");
    assert!(s.theta.iter().all(|v| v.is_nan()));
    let s = waits(Some(outcome(th.clone(), 1e9, false, true, false)), 1.0);
    assert_eq!(named(&s), (true, false), "not localized");
    assert_eq!(s.theta, th);
    let s = waits(Some(outcome(th.clone(), 0.0, false, false, true)), 1.0);
    assert_eq!(named(&s), (true, false), "no evidence comes first");
    let s = waits(None, 1.0);
    assert_eq!(named(&s), (false, true), "no fit");
    assert!(s.theta.iter().all(|v| v.is_nan()));
    let s = waits(None, 0.0);
    assert_eq!(named(&s), (true, false), "rows all 0");
    assert_eq!(s.theta, [0.0; 3]);
    let s = waits(
        Some(outcome(vec![f64::NAN; 3], 1e9, false, true, true)),
        1.0,
    );
    assert_eq!(named(&s), (false, true), "a fit that is not a number");
}

/// A try that starts is made exact on the process's set, `ω` at least `10⁻⁶`
/// of the mean square, unless variance targeting, whose `ω` is a moment.
#[test]
fn a_start_is_made_exact_on_its_set_unless_targeting() {
    let start = |targeting: bool, theta: [f64; 3]| {
        let c = GarchCfg {
            variance_targeting: targeting,
            ..garch()
        };
        let mut s = buffering(&c, 3);
        s.settle(
            &c,
            Some(outcome(theta.to_vec(), 1e9, false, true, true)),
            4.0,
            4.0,
            0,
        );
        assert!(s.started && s.sound);
        s.theta
    };
    // a weight a hair below 0 is cleared, and `ω` raised to its floor
    assert_eq!(start(false, [0.0, -1e-17, 0.9]), [4e-6, 0.0, 0.9]);
    // the targeted start is given a pair already on the set, so that only
    // `ω`, its moment, says which of the two cases ran
    assert_eq!(start(true, [0.0, 0.1, 0.8]), [0.0, 0.1, 0.8]);
}

/// The replay learns each row's own inputs: `x̄` is their weighted mean, and
/// the residuals are read at the series' unit.
#[test]
fn the_replay_learns_each_rows_residual_at_its_unit_and_its_own_inputs() {
    let c = with_inputs(2);
    let rows = [[0.5, 1.0], [-1.0, 2.0], [0.25, 1.0], [2.0, 4.0]];
    let xs = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];
    let mut s = Series::new(&c);
    s.buffer = rows.to_vec();
    s.xbuf = xs.to_vec();
    let th = vec![0.1, 0.1, 0.8, 0.0, 0.0];
    s.settle(&c, Some(outcome(th, 1e9, false, true, true)), 1.0, 1.0, 2);
    assert!(s.started);
    let w: f64 = rows.iter().map(|r| r[1]).sum();
    near(s.w_sum, w, 1e-15, "w_sum");
    for j in 0..2 {
        let mean: f64 = (0..4).map(|i| rows[i][1] * xs[2 * i + j]).sum::<f64>() / w;
        near(s.xbar[j], mean, 1e-14, "xbar");
    }
    let e2: f64 = rows
        .iter()
        .map(|r| r[1] * (4.0 * r[0]).powi(2))
        .sum::<f64>()
        / w;
    near(s.mean_e2, e2, 1e-14, "mean of e^2 in the series' units");
}

/// Under a decay a row whose forward weight has gone to 0 is a lag of the
/// filter and no evidence: it moves the filter, and no mean.
#[test]
fn a_row_of_no_forward_weight_is_a_lag_of_the_filter_and_no_evidence() {
    let c = decaying(garch());
    let rows = [[3.0, 0.0], [-2.0, 0.0], [0.5, 1.0], [-0.25, 1.0]];
    let th = vec![0.1, 0.1, 0.8];
    let mut s = buffering(&c, 0);
    s.buffer = rows.to_vec();
    s.settle(
        &c,
        Some(outcome(th.clone(), 1e9, false, true, true)),
        1.7,
        1.0,
        2,
    );
    assert!(s.started);
    let mut f = Filter::new(c.vol, 3, 0, 1.7);
    let mut dl = [0.0; 3];
    for r in rows {
        let v = f.predict(c.vol, &th, &[], &mut dl, 0.0);
        f.push(c.vol, 4.0 * r[0], v, &dl);
    }
    assert_eq!(s.filter, f);
    near(s.w_sum, 2.0, 1e-15, "w_sum");
    near(
        s.mean_e2,
        (4.0f64 * 0.5).powi(2) / 2.0 + (4.0f64 * 0.25).powi(2) / 2.0,
        1e-15,
        "mean_e2",
    );
}

// --- learning -------------------------------------------------------------

/// One learned row: residual, weight, variance and sensitivity.
type Learned = (f64, f64, f64, [f64; 3]);

const ROWS: [Learned; 5] = [
    (1.0, 1.0, 1.0, [1.0, 0.5, 2.0]),
    (2.0, 2.0, 1.0, [0.5, 1.5, 0.25]), // z^2 = 4 exactly
    (3.0, 0.5, 1.0, [1.0, -1.0, 0.5]), // past the Huber cut
    (-0.5, 4.0, 0.25, [2.0, 0.5, 1.0]),
    (0.2, 1.0, 0.5, [0.25, 1.0, 1.5]),
];

fn weighted(rows: &[Learned], f: impl Fn(&Learned) -> f64) -> f64 {
    rows.iter().map(|r| r.1 * f(r)).sum::<f64>() / rows.iter().map(|r| r.1).sum::<f64>()
}

fn fresh_started(c: &GarchCfg) -> Series {
    let mut s = started(c);
    s.w_sum = 0.0;
    s.mean_e2 = 0.0;
    s
}

fn learn_all(c: &GarchCfg, rows: &[Learned]) -> Series {
    let mut s = fresh_started(c);
    for r in rows {
        s.learn(c, r.0, &[], r.1, r.2, &r.3, true);
    }
    s
}

/// Every running mean is the weighted mean over the rows learned: `e²`, the
/// information `½ ∂ln s ∂ln sᵀ`, and under a decay `Σ w²` and `z⁴`.
#[test]
fn learning_keeps_the_weighted_means_of_the_rows() {
    for c in [garch(), decaying(garch())] {
        let s = learn_all(&c, &ROWS);
        near(s.w_sum, ROWS.iter().map(|r| r.1).sum(), 1e-15, "w_sum");
        near(s.mean_e2, weighted(&ROWS, |r| r.0 * r.0), 1e-14, "e^2");
        for i in 0..3 {
            for j in 0..=i {
                let want = weighted(&ROWS, |r| 0.5 * r.3[i] * r.3[j]);
                near(s.h[tri(i, j)], want, 1e-13, &format!("H[{i}][{j}]"));
            }
        }
        if c.decays() {
            let w2: f64 = ROWS.iter().map(|r| r.1 * r.1).sum();
            near(s.w2_sum, w2, 1e-15, "V");
            let z4 = weighted(&ROWS, |r| (r.0 * r.0 / r.2).powi(2));
            near(s.mean_z4, z4, 1e-14, "z^4");
        } else {
            assert_eq!((s.w2_sum, s.mean_z4), (0.0, 0.0));
        }
    }
}

/// Under variance targeting the information is in `(α, β)` through `ω = v̄
/// (1 − α − β)`, `v̄` the running mean of `e²` with the row, and the score's
/// centring `κ = E[min(z², 4)]` and slope `E[z² 1(z² < 4)]` are running
/// means, `z² = 4` counted as clipped.
#[test]
fn targeting_keeps_the_huber_means_and_the_two_free_information() {
    let c = GarchCfg {
        variance_targeting: true,
        ..garch()
    };
    let s = learn_all(&c, &ROWS);
    near(
        s.kappa,
        weighted(&ROWS, |r| (r.0 * r.0 / r.2).min(4.0)),
        1e-14,
        "kappa",
    );
    near(
        s.slope,
        weighted(&ROWS, |r| {
            let z2 = r.0 * r.0 / r.2;
            if z2 < 4.0 { z2 } else { 0.0 }
        }),
        1e-14,
        "slope",
    );
    let mut h = [0.0; 3];
    let (mut v, mut w) = (0.0, 0.0);
    for r in &ROWS {
        w += r.1;
        v += r.1 / w * (r.0 * r.0 - v);
        let df = [r.3[1] - v * r.3[0], r.3[2] - v * r.3[0]];
        let a = r.1 / w;
        for (t, (i, j)) in [(0, 0), (1, 0), (1, 1)].into_iter().enumerate() {
            h[t] += a * (0.5 * df[i] * df[j] - h[t]);
        }
    }
    for (got, want) in s.h.iter().zip(h) {
        near(*got, want, 1e-13, "H");
    }
}

/// For a t the information is the outer product of the whole score, the
/// shape's included: `½ w ∂ln s` for the variance, `(ν − 2) ∂l/∂ν` and
/// `∂l/∂λ` for the shape.
#[test]
fn a_t_learns_the_outer_product_of_its_whole_score() {
    for dist in [GarchDist::T, GarchDist::Skewt] {
        let c = cfg(GarchVol::Garch, dist);
        let s = learn_all(&c, &ROWS);
        let n = c.n_free();
        let (nu, lam) = (8.0, if dist == GarchDist::Skewt { 0.1 } else { 0.0 });
        let scores = |r: &Learned| {
            let (w, snu, slam) = dist::scores(r.0 / r.2.sqrt(), nu, lam, dist == GarchDist::Skewt);
            let mut sc = vec![0.5 * w * r.3[0], 0.5 * w * r.3[1], 0.5 * w * r.3[2]];
            sc.push((nu - 2.0) * snu);
            if dist == GarchDist::Skewt {
                sc.push(slam);
            }
            sc
        };
        for i in 0..n {
            for j in 0..=i {
                let want = weighted(&ROWS, |r| scores(r)[i] * scores(r)[j]);
                near(s.h[tri(i, j)], want, 1e-12, &format!("H[{i}][{j}]"));
            }
        }
    }
}

/// EGARCH's bins hold the weight of each learned row's standardized residual,
/// and the inputs' mean is learned with the row.
#[test]
fn egarch_bins_and_the_inputs_means_take_each_rows_weight() {
    let c = cfg(GarchVol::Egarch, GarchDist::Normal);
    let mut s = fresh_started(&c);
    let dl = [1.0, 0.0, 0.0, 0.0];
    s.learn(&c, 2.0, &[], 1.5, 4.0, &dl, true); // z = 1
    s.learn(&c, 6.0, &[], 2.0, 4.0, &dl, true); // z = 3
    s.learn(&c, -6.0, &[], 4.0, 4.0, &dl, true); // z = -3
    // 64 bins of 1/4 on [-8, 8): the bin of `z` is `⌊4 (z + 8)⌋`
    let mut want = vec![0.0; 64];
    want[36] = 1.5;
    want[44] = 2.0;
    want[20] = 4.0;
    assert_eq!(s.zbins, want);

    let c = with_inputs(1);
    let mut s = fresh_started(&c);
    let dl = [1.0, 0.0, 0.0, 0.0];
    s.learn(&c, 1.0, &[2.0], 1.0, 1.0, &dl, true);
    s.learn(&c, 1.0, &[8.0], 3.0, 1.0, &dl, true);
    near(s.xbar[0], (2.0 + 24.0) / 4.0, 1e-15, "xbar");
}

/// A row whose update a running mean cannot hold is not learned at all: the
/// state stays as it was, the filter's lags with it.
#[test]
fn a_row_no_running_mean_can_hold_is_not_learned() {
    let learned = |c: &GarchCfg, e: f64, w: f64, s: f64, dl: [f64; 3]| {
        let mut series = fresh_started(c);
        series.learn(c, 1.0, &[], 1.0, 1.0, &[1.0, 1.0, 1.0], true);
        let before = series.clone();
        series.learn(c, e, &[], w, s, &dl, true);
        series != before
    };
    let (plain, decay) = (garch(), decaying(garch()));
    let dl = [1.0, 1.0, 1.0];
    for c in [&plain, &decay] {
        assert!(learned(c, 1.0, 1.0, 1.0, dl), "a usual row");
        // the information's square is past the largest double
        assert!(!learned(c, 1.0, 1.0, 1.0, [1e200, 1.0, 1.0]), "information");
        // the squared residual's is
        assert!(!learned(c, 1e200, 1.0, 1.0, dl), "e^2");
    }
    // under a decay, the squared weight and `z⁴` are held too
    assert!(!learned(&decay, 1.0, 1e200, 1.0, dl), "w^2");
    assert!(!learned(&decay, 1.0, 1.0, 1e-160, dl), "z^4");
    // and without one, neither is formed
    assert!(learned(&plain, 1.0, 1e200, 1.0, dl), "w^2, no decay");
    assert!(learned(&plain, 1.0, 1.0, 1e-160, dl), "z^4, no decay");
}

/// A skewed t with eight inputs has 13 free coordinates: its information and
/// score hold them.
#[test]
fn the_largest_parameter_count_learns() {
    let c = GarchCfg {
        n_inputs: 8,
        ..cfg(GarchVol::Garch, GarchDist::Skewt)
    };
    assert_eq!(c.n_free(), 13);
    let mut s = fresh_started(&c);
    let dl = [0.1; MAX_K];
    s.learn(&c, 1.0, &[0.5; 8], 1.0, 1.0, &dl[..c.k()], false);
    assert_eq!(s.h.len(), 13 * 14 / 2);
    assert_eq!(s.w_sum, 1.0);
}

// --- the step -------------------------------------------------------------

/// A symmetric positive definite `n x n`, row-major, the same on every run.
fn spd(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let g: Vec<f64> = (0..n * n).map(|_| normal(&mut state)).collect();
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = (0..n).map(|k| g[i * n + k] * g[j * n + k]).sum::<f64>();
        }
        m[i * n + i] += 1.0;
    }
    m
}

/// The information with the step's ridge, `10⁻¹²` of each diagonal entry.
fn ridged_by_hand(h: &[f64], n: usize) -> Vec<f64> {
    let mut r = h.to_vec();
    for i in 0..n {
        r[i * n + i] *= 1.0 + 1e-12;
    }
    r
}

/// The step's direction `H⁻¹ g` at gain `a`, by the oracle's LU.
fn newton(h: &[f64], g: &[f64], a: f64) -> Vec<f64> {
    oracle::solve(&ridged_by_hand(h, g.len()), g)
        .iter()
        .map(|d| a * d)
        .collect()
}

fn stepping(c: &GarchCfg, h: &[f64]) -> Series {
    let mut s = started(c);
    s.h = packed(h, c.n_free());
    s.w_sum = 99.0;
    s.mean_e2 = 1.0;
    s
}

/// A learned row steps `θ` by `a H⁻¹ g` with `a = w / W`, `H` the running
/// information with the row and `g = ½ (z² − 1) ∂ln s` its score.
#[test]
fn a_learned_row_steps_by_the_newton_step_of_its_score() {
    let c = garch();
    let h0 = spd(3, 11);
    let mut s = stepping(&c, &h0);
    let theta = s.theta.clone();
    let (e, w, var, dl) = (1.5, 1.0, 1.25, [0.6, -0.4, 0.3]);
    s.learn(&c, e, &[], w, var, &dl, false);
    let a = w / 100.0;
    let z2 = e * e / var;
    let h: Vec<f64> = (0..9)
        .map(|t| h0[t] + a * (0.5 * dl[t / 3] * dl[t % 3] - h0[t]))
        .collect();
    let g: Vec<f64> = dl.iter().map(|d| 0.5 * (z2 - 1.0) * d).collect();
    let step = newton(&h, &g, a);
    assert!(step.iter().all(|d| d.abs() < 0.02), "{step:?}");
    for i in 0..3 {
        near(s.theta[i] - theta[i], step[i], 1e-8, "step");
    }
}

/// Where two parameters are indistinguishable (`H` singular), the ridge
/// relative to each diagonal entry alone sets the step along them: the move
/// is `t / (10⁻¹² d_i)` for scales `d_i`, whatever the units.
#[test]
fn the_ridge_is_relative_to_each_diagonal_entry() {
    let c = garch();
    let d = [1.0, 128.0, 4.0];
    let corr = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let h: Vec<f64> = (0..9).map(|t| d[t / 3] * corr[t] * d[t % 3]).collect();
    let mut s = stepping(&c, &h);
    s.theta = vec![1.0, 0.1, 0.5];
    let (t, a) = (1e-15, 1e-1);
    let sc = [d[0] * t, -d[1] * t, 0.0];
    s.step(&c, a, &sc);
    let want = [a * t / (1e-12 * d[0]), -a * t / (1e-12 * d[1]), 0.0];
    near(s.theta[0] - 1.0, want[0], 1e-2, "omega");
    near(s.theta[1] - 0.1, want[1], 1e-2, "alpha");
    near(s.theta[2], 0.5, 1e-9, "beta");
}

/// Under variance targeting `(α, β)` step alone and `ω = v̄ (1 − α − β)`.
#[test]
fn targeting_steps_alpha_and_beta_and_sets_omega_by_the_mean_square() {
    let c = GarchCfg {
        variance_targeting: true,
        ..garch()
    };
    let h = spd(2, 5);
    let mut s = stepping(&c, &h);
    s.mean_e2 = 3.0;
    let (alpha, beta) = (s.theta[1], s.theta[2]);
    let (g, a) = ([0.2, -0.1], 0.05);
    s.step(&c, a, &g);
    let step = newton(&h, &g, a);
    near(s.theta[1], alpha + step[0], 1e-12, "alpha");
    near(s.theta[2], beta + step[1], 1e-12, "beta");
    near(
        s.theta[0],
        3.0 * (1.0 - s.theta[1] - s.theta[2]),
        1e-14,
        "omega",
    );
}

/// Under variance targeting a learned row's score is `½ r ∂ln s` in `(α,
/// β)`, `r = (min(z², 4) − κ) / m` with `κ` and `m` the running means of
/// `min(z², 4)` and `z² 1(z² < 4)` with the row, and undivided while `m` is
/// 0; `ω = v̄ (1 − α − β)` at the running mean square with the row.
#[test]
fn a_targeted_row_steps_by_its_huber_score_over_the_slope() {
    let c = GarchCfg {
        variance_targeting: true,
        ..garch()
    };
    let h0 = spd(2, 17);
    for (kappa0, slope0, e) in [(0.8, 0.5, 1.5), (2.0, 0.0, 3.0)] {
        let mut s = stepping(&c, &h0);
        s.kappa = kappa0;
        s.slope = slope0;
        let theta = s.theta.clone();
        let (w, var, dl) = (1.0, 1.0, [0.5, 1.5, -0.4]);
        s.learn(&c, e, &[], w, var, &dl, false);
        let a = w / 100.0;
        let v = 1.0 + a * (e * e - 1.0);
        let z2 = e * e / var;
        let clipped = z2.min(4.0);
        let kappa = kappa0 + a * (clipped - kappa0);
        let slope = slope0 + a * (if z2 < 4.0 { z2 } else { 0.0 } - slope0);
        let mut r = clipped - kappa;
        if slope > 0.0 {
            r /= slope;
        }
        let df = [dl[1] - v * dl[0], dl[2] - v * dl[0]];
        let h: Vec<f64> = (0..4)
            .map(|t| h0[t] + a * (0.5 * df[t / 2] * df[t % 2] - h0[t]))
            .collect();
        let g = [0.5 * r * df[0], 0.5 * r * df[1]];
        let step = newton(&h, &g, a);
        assert!(step.iter().all(|d| d.abs() < 0.02), "{step:?}");
        near(s.kappa, kappa, 1e-14, "kappa");
        near(s.slope, slope, 1e-14, "slope");
        for i in 0..2 {
            near(s.theta[1 + i] - theta[1 + i], step[i], 1e-8, "step");
        }
        near(
            s.theta[0],
            v * (1.0 - s.theta[1] - s.theta[2]),
            1e-14,
            "omega",
        );
    }
}

/// `ω` is held at least `10⁻⁶` of the running mean square.
#[test]
fn the_step_keeps_omega_at_its_floor() {
    let c = garch();
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut s = stepping(&c, &identity);
    s.mean_e2 = 1e4;
    s.theta = vec![0.02, 0.1, 0.8];
    s.step(&c, 1.0, &[-0.019, 0.0, 0.0]);
    near(s.theta[0], 1e-2, 1e-14, "the floor");
}

/// A t's `ν` steps as `ln(ν − 2)`, `ν − 2 ← (ν − 2) e^{Δ}`; a skewed t's
/// `λ` steps as it is.
#[test]
fn a_t_steps_nu_as_the_log_of_its_excess_over_2() {
    for dist in [GarchDist::T, GarchDist::Skewt] {
        let c = cfg(GarchVol::Garch, dist);
        let n = c.n_free();
        let h = spd(n, 9);
        let mut s = stepping(&c, &h);
        let theta = s.theta.clone();
        let g: Vec<f64> = (0..n).map(|i| 0.05 * (i as f64 - 1.5)).collect();
        let a = 0.1;
        s.step(&c, a, &g);
        let step = newton(&h, &g, a);
        for i in 0..3 {
            near(s.theta[i], theta[i] + step[i], 1e-11, "variance");
        }
        near(s.theta[3], 2.0 + 6.0 * step[3].exp(), 1e-12, "nu");
        if dist == GarchDist::Skewt {
            near(s.theta[4], theta[4] + step[4], 1e-11, "lambda");
        }
    }
}

/// Where the step leaves the set, the point taken is the nearest in the
/// information's metric over all coordinates, the shape free: `ν` and `λ`
/// move by what the projection moved them.
#[test]
fn a_step_out_of_the_set_takes_the_shape_with_the_projection() {
    let c = cfg(GarchVol::Garch, GarchDist::Skewt);
    let n = c.n_free();
    let h = spd(n, 21);
    let mut s = stepping(&c, &h);
    s.theta = vec![0.1, 0.1, 0.89, 8.0, 0.1];
    let g = [0.1, 3.0, 2.0, 0.2, -0.1];
    let a = 0.2;
    let theta = s.theta.clone();
    s.step(&c, a, &g);
    let move_ = newton(&h, &g, a);
    let x = [
        theta[0] + move_[0],
        theta[1] + move_[1],
        theta[2] + move_[2],
        move_[3],
        theta[4] + move_[4],
    ];
    assert!(x[1] + x[2] > 1.0, "the step leaves the set: {x:?}");
    // omega >= floor, alpha, beta >= 0 and alpha + beta <= 1 - 1e-4
    let floor = 1e-6;
    let rows = [
        1.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, 0.0, //
        0.0, -1.0, -1.0, 0.0, 0.0,
    ];
    let bounds = [floor, 0.0, 0.0, -(1.0 - 1e-4)];
    let want = oracle::project_qp(&ridged_by_hand(&h, n), &x, &rows, &bounds, 1e-9).unwrap();
    for (got, want) in s.theta.iter().zip(&want).take(3) {
        near(*got, *want, 1e-7, "variance");
    }
    near(s.theta[3], 2.0 + 6.0 * want[3].exp(), 1e-7, "nu");
    near(s.theta[4], want[4].clamp(-0.99, 0.99), 1e-7, "lambda");
}

// --- the projection, the set made exact, and the rest ---------------------

/// `project` is the nearest point of the set in the metric `H`, over all the
/// coordinates with the unconstrained ones free: its own point is the
/// minimizer the KKT conditions give.
#[test]
fn the_projection_is_the_minimizer_with_the_shape_free() {
    let garch = fitting::garch_set(0.01);
    let ab = fitting::ab_set();
    let mut tried = 0;
    for (set, kc, m) in [(&ab, 2, 0), (&garch, 3, 0), (&garch, 3, 1), (&garch, 3, 2)] {
        let nf = kc + m;
        for seed in 1..20u64 {
            let h = spd(nf, 100 * seed + m as u64);
            let mut state = seed * 7919 + m as u64;
            let prop: Vec<f64> = (0..nf).map(|_| 1.5 * normal(&mut state)).collect();
            let rows: Vec<f64> = (0..set.b.len())
                .flat_map(|i| {
                    let mut r = set.a[i * kc..(i + 1) * kc].to_vec();
                    r.resize(nf, 0.0);
                    r
                })
                .collect();
            let want = oracle::project_qp(&h, &prop, &rows, &set.b, 1e-9).unwrap();
            let (y, shift) = project(set, &prop, &h, kc);
            assert_eq!(y.len(), kc);
            assert_eq!(shift.len(), m);
            for i in 0..set.b.len() {
                let ax: f64 = (0..kc).map(|j| set.a[i * kc + j] * y[j]).sum();
                assert!(ax - set.b[i] >= -1e-9, "{y:?}");
            }
            let scale = 1.0 + want.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
            for i in 0..kc {
                assert!((y[i] - want[i]).abs() < 1e-7 * scale, "{y:?} {want:?}");
            }
            for i in 0..m {
                let s = want[kc + i] - prop[kc + i];
                assert!((shift[i] - s).abs() < 1e-7 * scale, "{shift:?} {want:?}");
            }
            tried += usize::from(!set.holds(&prop[..kc], 1e-15));
        }
    }
    assert!(tried > 40, "{tried} points outside");
}

/// Where the metric's own projection ends outside the set by its rounding,
/// the point is pushed back onto it, so no weight stays below 0 by more than
/// that rounding's rounding.
#[test]
fn a_point_the_metric_leaves_outside_is_pushed_back() {
    let set = fitting::ab_set();
    let prop = [3.982644327496978, 1.6081547336408901];
    let h = [
        0.0017442702596776258,
        0.00023424501002442528,
        0.00023424501002442528,
        8.216327605019366e-5,
    ];
    let own = set.project_metric(&prop, &h).unwrap();
    // This line depends on the projection's arithmetic (Dykstra's rounding:
    // plain, no fused operations, the same on every platform). A better
    // projection would fail it, and then this line is to be changed, not the
    // code.
    assert!(
        own[1] < -1e-12,
        "the metric's own point is outside: {own:?}"
    );
    let (y, _) = project(&set, &prop, &h, 2);
    assert!(y[0] >= -1e-13 && y[1] >= -1e-13, "{y:?}");
    assert!(y[0] + y[1] <= 1.0 - 1e-4 + 1e-13, "{y:?}");
    // the minimizer, where both bounds that bind meet
    assert!(
        (y[0] - (1.0 - 1e-4)).abs() < 1e-9 && y[1].abs() < 1e-9,
        "{y:?}"
    );
}

/// A point inside the set is its own projection, and the shape does not move.
#[test]
fn a_point_inside_is_its_own_projection() {
    let set = fitting::garch_set(0.01);
    let h = spd(4, 3);
    let prop = [0.5, 0.2, 0.3, 7.0];
    assert_eq!(project(&set, &prop, &h, 3), (prop[..3].to_vec(), vec![0.0]));
}

/// The set made exact: a shock weight a hair below 0 is put on 0, GJR's
/// bound on the sum cuts `β` first and then scales the news terms, and each
/// other process's bounds are its own.
#[test]
fn the_set_is_made_exact_on_each_of_its_bounds() {
    let at = |vol: GarchVol, mut y: Vec<f64>| {
        exact(vol, &mut y, 0.01);
        y
    };
    let top = 1.0 - 1e-4;
    let close = |got: Vec<f64>, want: Vec<f64>, what: &str| {
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{what}: {got:?} against {want:?}");
        }
    };
    let g = GarchVol::Gjr;
    close(
        at(g, vec![0.0, 0.03, 0.1, 0.85]),
        vec![0.01, 0.03, 0.1, 0.85],
        "omega at its floor",
    );
    // alpha + gamma >= 0: gamma no less than -alpha
    close(
        at(g, vec![0.5, 0.5, 0.1, 0.1]),
        vec![0.5, 0.5, 0.1, 0.1],
        "gamma above -alpha is left",
    );
    close(
        at(g, vec![0.5, 0.2, -0.5, 0.1]),
        vec![0.5, 0.2, -0.2, 0.1],
        "gamma no less than -alpha",
    );
    // the sum past its bound: beta cut first
    close(
        at(g, vec![0.5, 0.1, 0.1, 0.9]),
        vec![0.5, 0.1, 0.1, top - 0.15],
        "beta cut",
    );
    // the news terms past it alone: alpha and gamma scaled, beta 0
    let (a, gm): (f64, f64) = (0.8, 0.6);
    let cut = top / (a + 0.5 * gm);
    close(
        at(g, vec![0.5, a, gm, 0.2]),
        vec![0.5, a * cut, gm * cut, 0.0],
        "news cut",
    );
    let f = GarchVol::Figarch;
    close(
        at(f, vec![0.5, 0.9, 0.4, 0.5]),
        vec![0.5, 0.3, 0.4, 0.5],
        "phi at (1 - d) / 2",
    );
    close(
        at(f, vec![0.5, 0.2, 0.4, 0.9]),
        vec![0.5, 0.2, 0.4, 0.6],
        "beta at phi + d",
    );
    let eg = GarchVol::Egarch;
    close(
        at(eg, vec![-3.0, 1.5, 0.3, 1.5]),
        vec![-3.0, 1.0, 0.3, top],
        "EGARCH's box",
    );
    close(
        at(eg, vec![-3.0, 0.5, -1.5, 0.5]),
        vec![-3.0, 0.5, -1.0, 0.5],
        "gamma at -1",
    );
    // GARCH and GJR's inputs are held at 0 or above
    close(
        at(GarchVol::Garch, vec![0.5, 0.1, 0.5, -0.2, 0.3]),
        vec![0.5, 0.1, 0.5, 0.0, 0.3],
        "pi",
    );
    close(
        at(g, vec![0.5, 0.1, 0.1, 0.5, -0.2]),
        vec![0.5, 0.1, 0.1, 0.5, 0.0],
        "pi",
    );
}

/// GARCH's `(α, β)`: `α, β ≥ 0` and `α + β ≤ 1 − 10⁻⁴`, `β` cut first.
#[test]
fn alpha_and_beta_are_held_stationary() {
    let top = 1.0 - 1e-4;
    for (given, want) in [
        ((0.1, 0.8), (0.1, 0.8)),
        ((-0.5, 0.8), (0.0, 0.8)),
        ((0.3, -0.5), (0.3, 0.0)),
        ((0.3, 0.9), (0.3, top - 0.3)),
        ((1.5, 0.2), (top, 0.0)),
    ] {
        let got = stationary(given.0, given.1);
        assert!(
            (got.0 - want.0).abs() < 1e-15 && (got.1 - want.1).abs() < 1e-15,
            "{given:?}: {got:?} against {want:?}"
        );
    }
}

/// A sum is past its bound by more than `10⁻¹²` of the two sizes together.
#[test]
fn a_sum_is_past_its_bound_only_by_more_than_its_tolerance() {
    let top = 1.0 - 1e-4;
    let tol = 1e-12 * 2.0 * top;
    assert!(!past(top, top));
    assert!(!past(0.0, 0.0), "a sum at its bound, 0, is not past it");
    assert!(!past(top - 0.1, top));
    assert!(!past(top + 0.5 * tol, top));
    assert!(!past(top + 0.75 * tol, top));
    assert!(past(top + 2.0 * tol, top));
    assert!(past(top + 0.1, top));
}

/// Where `v²` and `1/v²` are normal numbers the residuals are read as they
/// are; else at the power of two that brings `v` to `[1, 4)`. EGARCH's
/// information is in `ln s`, a number at every scale.
#[test]
fn the_unit_brings_the_mean_square_near_1_where_its_square_is_no_number() {
    let g = GarchVol::Garch;
    for v in [1.0, 0.5, 100.0, 1e150, 1e-150] {
        assert_eq!(unit_for(g, v), 0, "{v}");
    }
    let rescaled = [
        1e-200,
        1e200,
        1e154,
        // the square is subnormal, its reciprocal a normal number
        1.45e-154,
        1e-154,
        1e-300,
        1e-310,
        5e-324,
        f64::MAX,
    ];
    for v in rescaled {
        let u = unit_for(g, v);
        // in two halves, `4^u` alone being past the largest double
        let scaled = v * 2f64.powi(u) * 2f64.powi(u);
        assert!((1.0..4.0).contains(&scaled), "{v}: unit {u} gives {scaled}");
        assert_eq!(unit_for(GarchVol::Egarch, v), 0, "EGARCH at {v}");
    }
    for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(unit_for(g, v), 0, "{v}");
    }
}

/// The buffer's bound is the most rows whose bytes, every target's, fit
/// under the cap; FIGARCH's further at the rows its try reads.
#[test]
fn the_buffer_bound_is_the_most_rows_that_fit_under_the_cap() {
    let three = |c: GarchCfg| GarchCfg { n_targets: 3, ..c };
    let cap = |c: GarchCfg, bytes: u64| GarchCfg {
        max_state_bytes: Some(bytes),
        ..c
    };
    for c in [
        garch(),
        three(garch()),
        with_inputs(2),
        three(with_inputs(2)),
        cfg(GarchVol::Garch, GarchDist::Skewt),
        decaying(garch()),
        figarch(100),
        three(figarch(100)),
        cap(garch(), 50_000),
        cap(three(with_inputs(2)), 100_001),
    ] {
        let b = super::bound(&c);
        assert!(b > 0);
        assert!(Garch::state_bytes(&c, b as usize) <= c.cap(), "{c:?}: {b}");
        assert!(
            Garch::state_bytes(&c, b as usize + 1) > c.cap(),
            "{c:?}: {b} is not the most"
        );
    }
    // a FIGARCH of 2^20 lags reads 16 rows a try, whatever the cap holds
    let long = cap(figarch(1 << 20), 1 << 26);
    assert_eq!(super::bound(&long), 16);
    // the other processes are bounded by the bytes alone
    assert!(super::bound(&cap(garch(), 1 << 26)) > 16);
}
