//! A window of `ewm_moments` that takes rows learned late, saved after any
//! row: the state loads, saves back the same bytes and goes on to the bit as
//! the model that was not saved. The window's rows are put in stamp order, so
//! a late row begins the window's stacks again, and the boundary they begin
//! from is part of the state.
//!
//! The moments after each row are also held to the weighted definition, two
//! passes over the rows the test keeps for itself: it shares no arithmetic
//! with the merged summaries the model reads.

use rheon_core::{
    Decay, EwmMoments, EwmMomentsCfg, MomentKind, MomentLeg, MomentTerm, OnlineModel, Stamp,
};

const HALF_LIFE: f64 = 9.0;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn cfg(window_rows: Option<usize>, window_clock: Option<f64>) -> EwmMomentsCfg {
    let term = |name: &str, powers: Vec<(MomentLeg, u32)>, kind| MomentTerm {
        name: name.into(),
        powers,
        kind,
        bias: true,
    };
    let (x, y) = (MomentLeg::of(0), MomentLeg::of(1));
    let mut cfg = EwmMomentsCfg::new(
        Decay::Halflife(HALF_LIFE),
        vec![
            term("mean", vec![(x, 1)], MomentKind::Raw),
            term("var", vec![(x, 2)], MomentKind::Central),
            term("third", vec![(x, 3)], MomentKind::Central),
            term("cov", vec![(x, 1), (y, 1)], MomentKind::Central),
        ],
    );
    cfg.clocked = true;
    cfg.window_rows = window_rows;
    cfg.window_clock = window_clock;
    cfg
}

fn saved(m: &EwmMoments) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// `bytes` loaded, and the same bytes saved again from it.
fn loaded(bytes: &[u8], at: &str) -> EwmMoments {
    let state = rheon_testkit::decode_state(bytes).unwrap();
    let m = EwmMoments::restore(&state).unwrap_or_else(|e| panic!("{at}: refused: {e}"));
    assert!(saved(&m) == bytes, "{at}: saved back other bytes");
    m
}

fn bits(m: &EwmMoments, at: Stamp) -> Vec<Option<u64>> {
    let read = m.read_at(at);
    read.iter().map(|v| v.ok().map(f64::to_bits)).collect()
}

/// A row as the model is handed it: its place on the clock, the step from
/// the newest row before it (0 for a late one), its weight and its columns.
struct Row {
    at: f64,
    d: f64,
    w: f64,
    x: [f64; 2],
}

/// What a random stream did, so that a test can say it met each case.
#[derive(Default)]
struct Met {
    late: usize,
    zero: usize,
    /// Late rows with the oldest held row's number on a block's boundary,
    /// off one, and with every held row inside one block.
    on: usize,
    off: usize,
    inside: usize,
}

/// `n` rows whose steps are mostly under 1, with now and then a gap longer
/// than most of the windows; `late` of them come after younger rows, at up
/// to `reach` before the newest, some at the newest row's own time and some
/// at an older row's; one in eight weighs 0.
fn stream(seed: u64, n: usize, late: f64, reach: f64) -> Vec<Row> {
    let mut s = seed;
    let mut now = 0.0f64;
    (0..n)
        .map(|i| {
            let w = if lcg(&mut s) < 0.125 {
                0.0
            } else {
                0.25 + lcg(&mut s)
            };
            let x = [4.0 * lcg(&mut s) - 1.0, 3.0 * lcg(&mut s)];
            if i > 0 && lcg(&mut s) < late {
                // On quarters, so that some tie with a row already held.
                let back = (4.0 * reach * lcg(&mut s)).floor() / 4.0;
                return Row {
                    at: now - back,
                    d: 0.0,
                    w,
                    x,
                };
            }
            let d = match lcg(&mut s) {
                u if u < 0.03 => 25.0,
                u if u < 0.2 => 0.0,
                u => (4.0 * u).ceil() / 4.0,
            };
            now += d;
            Row { at: now, d, w, x }
        })
        .collect()
}

/// The rows a window holds, each with its weight decayed to the newest row,
/// kept by the definition: a step decays every weight, a row taken (late or
/// not) enters at its own.
struct Held {
    rows: Vec<(f64, f64, [f64; 2])>,
    newest: f64,
}

impl Held {
    fn take(&mut self, r: &Row) {
        for (_, w, _) in &mut self.rows {
            *w *= 0.5f64.powf(r.d / HALF_LIFE);
        }
        self.newest = self.newest.max(r.at);
        if r.w > 0.0 {
            self.rows.push((r.at, r.w, r.x));
        }
    }

    /// The four terms over the rows `inside`, two passes: `None` for each
    /// where there are none.
    fn moments(&self, inside: impl Fn(usize, f64) -> bool) -> [Option<f64>; 4] {
        let rows: Vec<_> = (self.rows.iter().enumerate())
            .filter(|(i, r)| inside(*i, r.0))
            .map(|(_, r)| r)
            .collect();
        let total: f64 = rows.iter().map(|r| r.1).sum();
        if rows.is_empty() {
            return [None; 4];
        }
        let mean =
            |f: &dyn Fn(&[f64; 2]) -> f64| rows.iter().map(|r| r.1 * f(&r.2)).sum::<f64>() / total;
        let (mx, my) = (mean(&|x| x[0]), mean(&|x| x[1]));
        [
            Some(mx),
            Some(mean(&|x| (x[0] - mx).powi(2))),
            Some(mean(&|x| (x[0] - mx).powi(3))),
            Some(mean(&|x| (x[0] - mx) * (x[1] - my))),
        ]
    }
}

/// `rows` learned one at a time, half of the time through a step and half
/// through the learning half alone. After every row the state is saved and
/// loaded, and every copy loaded goes on beside the model: each reads the
/// same bits and saves the same bytes after every later row.
fn every_saved_state_goes_on(cfg: &EwmMomentsCfg, rows: &[Row], at: &str) -> Met {
    let block = cfg.window_rows.map_or(16, |w| w.isqrt().max(1)) as u64;
    let mut m = EwmMoments::new(cfg.clone()).unwrap();
    let mut held = Held {
        rows: Vec::new(),
        newest: 0.0,
    };
    let mut copies: Vec<EwmMoments> = Vec::new();
    let mut met = Met::default();
    for (i, r) in rows.iter().enumerate() {
        let at = format!("{at}, row {i}");
        let stamp = Stamp::from(r.at);
        let late = r.at < held.newest;
        let go = |m: &mut EwmMoments| {
            if i % 2 == 0 {
                m.learn_at(&r.x, r.d, r.w, stamp);
                return Vec::new();
            }
            m.stamp_next(stamp);
            let out = m.step(&r.x, &[], r.d, r.w);
            out.pred.iter().map(|v| v.to_bits()).collect()
        };
        let stepped = go(&mut m);
        held.take(r);
        let newest = Stamp::from(held.newest);
        let (bytes, read) = (saved(&m), bits(&m, newest));
        for (c, copy) in copies.iter_mut().enumerate() {
            assert_eq!(go(copy), stepped, "{at}: the copy of row {c} stepped apart");
            assert_eq!(bits(copy, newest), read, "{at}: the copy of row {c} reads");
            assert!(saved(copy) == bytes, "{at}: the copy of row {c} saves");
        }
        let copy = loaded(&bytes, &at);
        assert_eq!(bits(&copy, newest), read, "{at}: the loaded state reads");
        copies.push(copy);

        let n = held.rows.len();
        let want = match (cfg.window_rows, cfg.window_clock) {
            (Some(k), _) => held.moments(|i, _| i + k >= n),
            (_, Some(span)) => held.moments(|_, t| held.newest - t < span),
            _ => unreachable!("the test's settings have a window"),
        };
        for (j, (got, want)) in m.read_at(newest).into_iter().zip(want).enumerate() {
            match (got, want) {
                (Ok(got), Some(want)) => assert!(
                    (got - want).abs() <= 1e-11 * (1.0 + want.abs()),
                    "{at}: term {j}: {got} against {want}"
                ),
                (Err(_), None) => {}
                (got, want) => panic!("{at}: term {j}: {got:?} against {want:?}"),
            }
        }
        met.zero += usize::from(r.w == 0.0);
        if late && r.w > 0.0 {
            met.late += 1;
            let (first, end) = numbers(&bytes);
            *match (first % block, first / block == (end - 1) / block) {
                (_, true) => &mut met.inside,
                (0, _) => &mut met.on,
                _ => &mut met.off,
            } += 1;
        }
    }
    met
}

/// `key`'s value in a saved state, wherever it sits.
fn find<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    match v {
        rmpv::Value::Map(m) => (m.iter())
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v)
            .or_else(|| m.iter().find_map(|(_, v)| find(v, key))),
        rmpv::Value::Array(a) => a.iter().find_map(|v| find(v, key)),
        _ => None,
    }
}

/// The numbers of the rows a saved window holds: the oldest one's, and one
/// past the newest's.
fn numbers(bytes: &[u8]) -> (u64, u64) {
    let file = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let ring = find(&file, "ring").expect("a window's rows");
    let first = find(ring, "first").and_then(rmpv::Value::as_u64).unwrap();
    let vals = find(ring, "vals").and_then(rmpv::Value::as_array).unwrap();
    // A row's decay, its weight and its two columns.
    (first, first + vals.len() as u64 / 4)
}

/// Thirty rows a unit apart under a window of 10, then one at 25.5: the rows
/// held begin at the 21st, which is not a multiple of a clock window's block
/// of 16.
#[test]
fn a_state_saved_after_a_late_row_loads() {
    let mut m = EwmMoments::new(cfg(None, Some(10.0))).unwrap();
    for i in 0..30 {
        let (x, d) = (f64::from(i), if i == 0 { 0.0 } else { 1.0 });
        m.learn_at(&[x, x * x], d, 1.0, Stamp::from(x));
    }
    m.learn_at(&[3.0, -1.0], 0.0, 1.0, Stamp::from(25.5));
    loaded(&saved(&m), "after the late row");
}

/// Every state of a window of the clock loads, saves back its bytes and goes
/// on to the bit, over rows late, tied, of weight 0 and after gaps; and the
/// moments are the definition's over the rows held. The spans put the
/// window inside one block, over a few and over many.
#[test]
fn every_state_of_a_clock_window_goes_on_to_the_bit() {
    let mut met = Met::default();
    for (k, span) in [2.0, 6.0, 11.0, 30.0].into_iter().enumerate() {
        for seed in 0..3 {
            // A row at most as late as the window is wide: a later one is
            // never handed to a model.
            let rows = stream(968 + 100 * k as u64 + seed, 70, 0.3, span);
            let at = format!("window_clock {span}, seed {seed}");
            let one = every_saved_state_goes_on(&cfg(None, Some(span)), &rows, &at);
            met.late += one.late;
            met.zero += one.zero;
            met.on += one.on;
            met.off += one.off;
            met.inside += one.inside;
        }
    }
    assert!(
        met.late > 0 && met.zero > 0,
        "no late row, or none of weight 0"
    );
    assert!(met.on > 0, "no late row with the window from a boundary");
    assert!(
        met.off > 0,
        "no late row with the window from inside a block"
    );
    assert!(met.inside > 0, "no late row with the window in one block");
}

/// The same of a window of rows, which holds the latest learned whatever
/// their times.
#[test]
fn every_state_of_a_row_window_goes_on_to_the_bit() {
    for window in [1, 3, 10, 40] {
        for seed in 0..3 {
            let rows = stream(4968 + 100 * window as u64 + seed, 70, 0.3, 8.0);
            let at = format!("window_rows {window}, seed {seed}");
            let met = every_saved_state_goes_on(&cfg(Some(window), None), &rows, &at);
            assert!(met.late > 0 && met.zero > 0, "{at}");
        }
    }
}

/// `bytes` with the number the window's stacks begin from set to `flip`.
fn with_flip(bytes: &[u8], flip: u64) -> Vec<u8> {
    fn set(v: &mut rmpv::Value, flip: u64) -> bool {
        match v {
            rmpv::Value::Map(m) => m.iter_mut().any(|(k, v)| {
                if k.as_str() == Some("flip") {
                    *v = flip.into();
                    return true;
                }
                set(v, flip)
            }),
            rmpv::Value::Array(a) => a.iter_mut().any(|v| set(v, flip)),
            _ => false,
        }
    }
    let mut file = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    assert!(set(&mut file, flip), "a window's state names its flip");
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &file).unwrap();
    out
}

/// Release 2.2.0 began the stacks at the oldest row's own number after a late
/// row, and left them there while the window lay in one block and its oldest
/// row moved on. Such a state, at any number up to the oldest row's, loads as
/// the one saved now, bytes and all, and goes on as it to the bit; a number
/// after the oldest row's and off a block's boundary was never saved, and is
/// refused.
#[test]
fn a_state_begun_off_a_block_boundary_loads_up_to_its_oldest_row() {
    for (last, inside_one_block) in [(29u32, true), (31, false)] {
        let mut m = EwmMoments::new(cfg(None, Some(10.0))).unwrap();
        for i in 0..=last {
            let (x, d) = (f64::from(i), if i == 0 { 0.0 } else { 1.0 });
            m.learn_at(&[x, (x * 0.7).sin()], d, 1.0, Stamp::from(x));
        }
        let late = f64::from(last) - 4.5;
        m.learn_at(&[3.0, -1.0], 0.0, 1.0, Stamp::from(late));
        let now = saved(&m);
        let (first, end) = numbers(&now);
        assert_eq!(first, u64::from(last) - 9);
        assert_eq!(first / 16 == (end - 1) / 16, inside_one_block);

        for flip in 17..=first {
            let at = format!("rows {first}..{end} begun at {flip}");
            let state = rheon_testkit::decode_state(&with_flip(&now, flip)).unwrap();
            let mut old = EwmMoments::restore(&state).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert!(saved(&old) == now, "{at}: saves other bytes");
            let mut new = m.clone();
            for r in &stream(977, 40, 0.3, 9.0)[1..] {
                let stamp = Stamp::from(f64::from(last) + r.at);
                for m in [&mut new, &mut old] {
                    m.learn_at(&r.x, r.d, r.w, stamp);
                }
                assert_eq!(bits(&old, stamp), bits(&new, stamp), "{at}");
                assert!(saved(&old) == saved(&new), "{at}: saves apart");
            }
        }
        for flip in (first + 1..=end + 1).filter(|f| f % 16 != 0) {
            let state = rheon_testkit::decode_state(&with_flip(&now, flip)).unwrap();
            assert!(
                EwmMoments::restore(&state).is_err(),
                "rows {first}..{end} begun at {flip} loaded"
            );
        }
    }
}
