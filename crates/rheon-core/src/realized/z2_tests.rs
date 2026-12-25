//! Settings, the state's byte count, the window's weights and reads at a
//! stamp, the accessors and the saved state's shape: what the estimators'
//! tests leave open.

use super::*;

fn cfg(n: usize, half_life: f64) -> RealizedCfg {
    RealizedCfg {
        n_targets: n,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        lm_window_rows: None,
        lm_alpha: DEFAULT_LM_ALPHA,
        max_state_bytes: None,
    }
}

fn model(c: RealizedCfg) -> Realized {
    Realized::new(c).unwrap()
}

fn refused(c: RealizedCfg, says: &str) -> String {
    let e = Realized::new(c).unwrap_err();
    assert!(e.contains(says), "wanted {says:?} in {e}");
    e
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn returns(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| 0.02 * (lcg(&mut s) - 0.5)).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The flag's significance left out is 0.01.
#[test]
fn a_significance_left_out_is_one_percent() {
    #[derive(serde::Serialize)]
    struct NoAlpha {
        n_targets: usize,
        decay: Decay,
        min_weight: f64,
    }
    let bytes = rmp_serde::to_vec_named(&NoAlpha {
        n_targets: 1,
        decay: Decay::Halflife(5.0),
        min_weight: 0.0,
    })
    .unwrap();
    let c: RealizedCfg = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(c.lm_alpha, 0.01);
}

/// Each setting is refused past its bound and accepted at the nearest value
/// inside it.
#[test]
fn the_settings_are_refused_past_their_bounds_and_taken_inside_them() {
    refused(cfg(0, f64::INFINITY), "at least one target");
    let mut c = cfg(1, f64::INFINITY);
    c.window_rows = Some(0);
    refused(c.clone(), "window_rows must be at least 1");
    c.window_rows = Some(1);
    model(c);
    for d in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let mut c = cfg(1, f64::INFINITY);
        c.window_clock = Some(d);
        refused(c, "above 0, but it is");
    }
    let mut c = cfg(1, f64::INFINITY);
    c.window_clock = Some(f64::MIN_POSITIVE);
    model(c.clone());
    c.window_rows = Some(4);
    refused(c, "two windows");
    let mut c = cfg(1, f64::INFINITY);
    c.closed = WindowClosed::Both;
    refused(c.clone(), "there is no clock window");
    c.window_clock = Some(1.0);
    model(c);
    for window in [(Some(4), None), (None, Some(4.0))] {
        let mut c = cfg(1, 10.0);
        (c.window_rows, c.window_clock) = window;
        refused(c.clone(), "takes no decay");
        c.decay = Decay::Halflife(f64::INFINITY);
        model(c);
    }
    model(cfg(1, 10.0));
    for k in [0, 1, 2] {
        let mut c = cfg(1, f64::INFINITY);
        c.lm_window_rows = Some(k);
        refused(c, "lm_window_rows must be at least 3");
    }
    let mut c = cfg(1, f64::INFINITY);
    c.lm_window_rows = Some(3);
    model(c);
    for a in [0.0, 1.0, -0.5, f64::NAN] {
        let mut c = cfg(1, f64::INFINITY);
        c.lm_alpha = a;
        refused(c, "lm_alpha must be above 0 and below 1");
    }
    for a in [f64::MIN_POSITIVE, 0.999] {
        let mut c = cfg(1, f64::INFINITY);
        c.lm_alpha = a;
        model(c);
    }
    let mut c = cfg(1, f64::INFINITY);
    c.decay = Decay::Halflife(-1.0);
    refused(c, "realized: ");
}

/// The state's bytes are `8 + 160 m` under a decay, `16 (K − 2) + 48` more a
/// target with `lm_window_rows = K`, and with a window `32` plus, a row,
/// `16` (`32` more for a stamp) and `56` a target.
#[test]
fn the_states_bytes_are_the_documented_counts() {
    for m in [1u64, 3] {
        let mut c = cfg(m as usize, f64::INFINITY);
        assert_eq!(model(c.clone()).bytes_with(0), 8 + 160 * m);
        c.lm_window_rows = Some(10);
        assert_eq!(model(c.clone()).bytes_with(0), 8 + (160 + 16 * 8 + 48) * m);
        c.window_rows = Some(7);
        let mut w = model(c.clone());
        assert_eq!(w.bytes_with(0), 8 + (160 + 16 * 8 + 48) * m + 32);
        assert_eq!(Realized::window_row_bytes(m as usize, false), 16 + 56 * m);
        assert_eq!(Realized::window_row_bytes(m as usize, true), 48 + 56 * m);
        for (i, &r) in returns(5, 1).iter().enumerate() {
            let y: Vec<Option<f64>> = (0..m).map(|_| Some(r)).collect();
            w.step(&[], &y, 1.0, 1.0);
            let rows = i as u64 + 1;
            assert_eq!(
                w.bytes_with(0),
                8 + (160 + 16 * 8 + 48) * m + 32 + rows * (16 + 56 * m)
            );
        }
    }
}

/// A state exactly at the cap is taken and one byte over refused, naming
/// the returns or the window that does not fit.
#[test]
fn the_cap_holds_the_state_to_the_byte() {
    let mut c = cfg(2, f64::INFINITY);
    let fixed = model(c.clone()).bytes_with(0);
    c.max_state_bytes = Some(fixed);
    model(c.clone());
    c.max_state_bytes = Some(fixed - 1);
    let e = refused(c.clone(), "would hold");
    assert!(!e.contains("lm_window_rows"), "{e}");
    c.lm_window_rows = Some(100);
    let e = refused(c.clone(), "lm_window_rows's products included");
    assert!(e.contains("lower lm_window_rows"), "{e}");
    c.lm_window_rows = None;
    // A window over the cap names the largest that fits, which is taken.
    c.window_rows = Some(1000);
    c.max_state_bytes = Some(4_000);
    let e = refused(c.clone(), "largest window_rows that fits is ");
    let fits: usize = e
        .split("fits is ")
        .nth(1)
        .and_then(|s| s.split('.').next())
        .and_then(|s| s.parse().ok())
        .unwrap();
    let row = Realized::window_row_bytes(2, false);
    let base = Realized::state_bytes(2, None, Some(0), false);
    assert_eq!(fits as u64, (4_000 - base) / row);
    c.window_rows = Some(fits);
    model(c.clone());
    c.window_rows = Some(fits + 1);
    refused(c.clone(), "would hold");
    // A window under the cap's reach: the refusal is of the targets.
    c.window_rows = Some(3);
    c.max_state_bytes = Some(fixed);
    let e = refused(c, "for each of 2 targets");
    assert!(!e.contains("largest window_rows"), "{e}");
    // With no target the size is not judged.
    let mut c = cfg(0, f64::INFINITY);
    c.window_rows = Some(1_000_000);
    c.max_state_bytes = Some(100);
    let e = refused(c, "at least one target");
    assert!(!e.contains("would hold"), "{e}");
}

/// A window of 1 row holds the row's weight and no more; a window's shared
/// weight is the sum of its rows' weights, `2^-53` beside 1 kept by the
/// pair, and after weights of 1e40 and 1e20 leave, what is left sums to
/// 0.875.
#[test]
fn a_windows_weight_is_the_sum_of_its_rows_weights() {
    let tiny = libm::scalbn(1.0, -53);
    let mut c = cfg(1, f64::INFINITY);
    c.window_rows = Some(5);
    let mut m = model(c);
    for w in [1.0, tiny, tiny, tiny, tiny] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 1.0 + libm::scalbn(1.0, -51));
    let mut c = cfg(1, f64::INFINITY);
    c.window_rows = Some(3);
    let mut m = model(c);
    for w in [1e40, 1e20, 0.5, 0.25, 0.125] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 0.875);
    assert_eq!(m.window_len(), 3);
    let mut own = Vec::new();
    assert!(m.target_n_eff_into(&mut own));
    assert_eq!(own, [0.875]);
}

/// A window sums its weight again from its rows only where taking a row
/// back would lose it: not as ordinary rows leave, and once as a weight of
/// 1e40 leaves a window of weights around 1.
#[test]
fn a_window_sums_its_weight_again_only_where_the_row_leaving_outweighs_the_rest() {
    let rebuilds = || WEIGHT_REBUILDS.with(std::cell::Cell::get);
    let mut c = cfg(1, f64::INFINITY);
    c.window_rows = Some(4);
    let mut m = model(c);
    let start = rebuilds();
    for i in 0..50 {
        m.step(&[], &[Some(0.5)], 1.0, 1.0 + 0.1 * f64::from(i % 3));
    }
    assert_eq!(rebuilds(), start);
    for w in [1e40, 1.0, 1.0, 1.0, 1.0] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_eq!(rebuilds(), start + 1);
    assert_eq!(m.n_eff(), 4.0);
}

/// A target on every row of a window reports the window's weight to the
/// bit, even after a row it missed, of weight 1e15, has come and gone and
/// left its own running pair a last bit away from the window's.
#[test]
fn a_target_in_step_reports_the_windows_weight_after_a_row_it_missed_leaves() {
    let mut c = cfg(1, f64::INFINITY);
    c.window_rows = Some(3);
    let mut m = model(c);
    m.step(&[], &[None], 1.0, 1e15);
    for w in [0.1, 1.0 / 3.0, 0.001] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_ne!(
        m.series[0].weight(),
        m.n_eff(),
        "the case no longer sets the pairs apart"
    );
    let mut own = Vec::new();
    assert!(m.target_n_eff_into(&mut own));
    assert_eq!(own[0].to_bits(), m.n_eff().to_bits());
    let s = m.step(&[], &[Some(0.5)], 1.0, 1.0 / 3.0);
    assert_eq!(s.target_weight(0).to_bits(), s.n_eff.to_bits());
}

/// A target missing from a row still in the window keeps its own weight.
#[test]
fn a_target_out_of_step_keeps_its_own_weight() {
    let mut c = cfg(2, f64::INFINITY);
    c.window_rows = Some(4);
    let mut m = model(c);
    m.step(&[], &[Some(0.1), Some(0.1)], 1.0, 1.0);
    m.step(&[], &[None, Some(0.1)], 1.0, 2.0);
    let mut own = Vec::new();
    assert!(m.target_n_eff_into(&mut own));
    assert_eq!(own, [1.0, 3.0]);
    assert_eq!(m.n_eff(), 3.0);
}

/// Under a decay, a row reports the weight of the rows before it, each
/// decayed by its age: `Σ w_j 2^(−(t − t_j) / h)` at the row before.
#[test]
fn the_weight_sum_under_a_decay_is_the_decayed_weight_of_the_rows_before() {
    let h = 7.0;
    let mut s = 41;
    let rows: Vec<(f64, f64)> = (0..60)
        .map(|_| (2.0 * lcg(&mut s), 0.2 + lcg(&mut s)))
        .collect();
    let mut m = model(cfg(1, h));
    let mut clock: Vec<f64> = Vec::new();
    for (i, &(d, w)) in rows.iter().enumerate() {
        let want: f64 = (0..i)
            .map(|j| rows[j].1 * libm::exp2(-(clock[i - 1] - clock[j]) / h))
            .sum();
        clock.push(clock.last().copied().unwrap_or(0.0) + d);
        let got = m.step(&[], &[Some(0.01)], d, w).n_eff;
        assert!(
            (got - want).abs() <= 1e-13 * want,
            "row {i}: {got} against {want}"
        );
    }
}

fn a_clock_window_of(span: f64, closed: WindowClosed) -> Realized {
    let mut c = cfg(2, f64::INFINITY);
    c.window_clock = Some(span);
    c.closed = closed;
    model(c)
}

fn feed(m: &mut Realized, stamps: &[f64]) {
    for (i, &t) in stamps.iter().enumerate() {
        m.stamp_next(Stamp::Raw(t, 0.0));
        let y = Some(0.01 * (i + 1) as f64);
        m.step(&[], &[y, y], 1.0, 1.0);
    }
}

/// Between a stamp handed for the next row and its step, a clock window's
/// weights read as of that stamp: the rows that have left by then are out
/// of `n_eff` and of each target's weight. The newest row's stamp is read
/// back, and there is none without a clock window.
#[test]
fn a_clock_window_reads_its_weights_at_the_handed_stamp() {
    let mut plain = model(cfg(2, f64::INFINITY));
    feed(&mut plain, &[0.0]);
    assert_eq!(plain.last_stamp(), None);
    assert_eq!(plain.window_len(), 0);
    let mut m = a_clock_window_of(5.0, WindowClosed::Right);
    assert_eq!(m.last_stamp(), None);
    feed(&mut m, &[0.0, 1.0, 2.0]);
    assert_eq!(m.last_stamp(), Some(Stamp::Raw(2.0, 0.0)));
    assert_eq!(m.window_len(), 3);
    assert_eq!(m.n_eff(), 3.0);
    for (at, left) in [(4.0, 3.0), (5.0, 2.0), (6.0, 1.0), (100.0, 0.0)] {
        let mut ahead = m.clone();
        ahead.stamp_next(Stamp::Raw(at, 0.0));
        let mut own = Vec::new();
        assert!(ahead.target_n_eff_into(&mut own));
        assert_eq!((ahead.n_eff(), own), (left, vec![left, left]), "at {at}");
    }
}

/// `predict_at` reads a clock window as the row's own step at that stamp
/// does, and without a clock window it is `predict_with`; `predict` is
/// `predict_with` of a row without returns, and moves nothing.
#[test]
fn predict_at_and_predict_read_as_the_step_does() {
    let mut m = a_clock_window_of(5.0, WindowClosed::Right);
    feed(&mut m, &[0.0, 1.0, 2.0, 3.0]);
    let stamp = Stamp::Raw(6.5, 0.0);
    let y = [Some(0.03), Some(0.04)];
    let p = m.predict_at(&[], &y, 1.0, stamp);
    let mut ahead = m.clone();
    ahead.stamp_next(stamp);
    let s = ahead.step(&[], &y, 1.0, 1.0);
    assert_eq!(p.n_eff, 2.0);
    assert_eq!(bits(&p.pred), bits(&s.pred));
    assert_eq!(p.target_weight(0), s.target_weight(0));
    assert_eq!(p.target_weight(1), s.target_weight(1));
    let before = m.clone();
    let q = m.predict(&[], 1.0);
    assert_eq!(m, before);
    assert_eq!(bits(&q.pred), bits(&m.predict_with(&[], &[], 1.0).pred));
    assert_eq!(q.pred.len(), 14);
    assert!(q.pred[0] > 0.0);
    let mut plain = model(cfg(2, f64::INFINITY));
    feed(&mut plain, &[0.0, 1.0, 2.0]);
    let a = plain.predict_at(&[], &y, 1.0, stamp);
    let b = plain.predict_with(&[], &y, 1.0);
    assert_eq!(bits(&a.pred), bits(&b.pred));
    assert_eq!(a.n_eff, 3.0);
}

/// Lee and Mykland's flag reads its significance: at 1% a move of 60
/// standard deviations is a jump and at a significance next to 0 it is not.
#[test]
fn the_flag_reads_the_significance() {
    let flag = |alpha: f64| {
        let mut c = cfg(1, f64::INFINITY);
        c.lm_alpha = alpha;
        let mut m = model(c);
        for r in returns(200, 7).iter() {
            m.step(&[], &[Some(*r)], 1.0, 1.0);
        }
        let out = m.predict_with(&[], &[Some(0.6)], 1.0);
        (out.pred[5].abs(), out.pred[6])
    };
    let (l, at_one_percent) = flag(0.01);
    assert!(l > 40.0, "{l}");
    assert_eq!(at_one_percent, 1.0);
    let (l2, far) = flag(1e-300);
    assert_eq!(l2, l);
    assert_eq!(far, 0.0);
}

/// What a clock window says of its state: the bytes it holds and their cap,
/// the bytes of a row, and the span whose rows it holds; a window of rows
/// or a decay says none of them.
#[test]
fn a_clock_window_tells_its_bytes_and_its_span() {
    let plain = model(cfg(1, f64::INFINITY));
    assert_eq!(plain.held_state(), None);
    assert_eq!(plain.state_row_bytes(), None);
    assert!(plain.state_clock_span().is_none());
    assert_eq!(plain.state_over_cap(), None);
    for (closed, inclusive) in [(WindowClosed::Right, false), (WindowClosed::Both, true)] {
        let mut m = a_clock_window_of(5.0, closed);
        feed(&mut m, &[0.0, 1.0]);
        let row = Realized::window_row_bytes(2, true);
        assert_eq!(m.state_row_bytes(), Some(row));
        assert_eq!(
            m.held_state(),
            Some((m.bytes_with(0), crate::clock_span::DEFAULT_STATE_BYTES))
        );
        m.set_state_cap(Some(12_345));
        assert_eq!(m.held_state(), Some((m.bytes_with(0), 12_345)));
        let span = m.state_clock_span().unwrap();
        assert_eq!(span.span, 5.0);
        assert_eq!(span.span_ns, None);
        assert_eq!(span.inclusive, inclusive);
        assert!(!span.clears_on_gap);
    }
}

/// A clock window is held to its cap as the rows go in: the warning past
/// half of it, once, and the row that would pass it is not learned, nor any
/// after; a zero-weight row and rows that leave first are not counted.
#[test]
fn a_clock_window_stops_at_its_cap() {
    let row = Realized::window_row_bytes(2, true);
    let fixed = a_clock_window_of(1e9, WindowClosed::Right).bytes_with(0);
    for warned in [false, true] {
        let mut m = a_clock_window_of(1e9, WindowClosed::Right);
        m.set_state_cap(Some(fixed + 6 * row));
        assert!(!m.state_warned());
        if warned {
            m.mark_state_warned();
        }
        assert_eq!(m.state_warned(), warned);
        let stamps: Vec<f64> = (0..6).map(f64::from).collect();
        feed(&mut m, &stamps);
        assert_eq!(m.window_len(), 6);
        assert_eq!(m.state_over_cap(), None);
        let w = m.take_state_warning();
        assert_eq!(w.is_some(), !warned);
        if let Some((bytes, cap)) = w {
            assert!(2 * bytes > cap, "{bytes} {cap}");
            assert_eq!(cap, fixed + 6 * row);
        }
        assert!(m.state_warned());
        assert_eq!(m.take_state_warning(), None);
        // A row of weight 0 is not counted against the cap.
        let mut zero = m.clone();
        zero.stamp_next(Stamp::Raw(6.0, 0.0));
        zero.step(&[], &[Some(0.5), Some(0.5)], 1.0, 0.0);
        assert_eq!(zero.state_over_cap(), None);
        // A row that sheds every row first is taken.
        let mut late = m.clone();
        late.stamp_next(Stamp::Raw(2e9, 0.0));
        late.step(&[], &[Some(0.5), Some(0.5)], 1.0, 1.0);
        assert_eq!(late.state_over_cap(), None);
        assert_eq!(late.window_len(), 1);
        // The seventh row is over: learned by nothing, and reported.
        let before = m.n_eff();
        m.stamp_next(Stamp::Raw(6.0, 0.0));
        let out = m.step(&[], &[Some(0.5), Some(0.5)], 1.0, 1.0);
        assert_eq!(out.n_eff, before);
        assert_eq!(m.window_len(), 6);
        let (bytes, cap) = m.state_over_cap().unwrap();
        assert_eq!((bytes, cap), (fixed + 7 * row, fixed + 6 * row));
        // The stamp handed to that row is dropped, and later rows move nothing.
        let held = m.clone();
        m.stamp_next(Stamp::Raw(9.0, 0.0));
        m.step(&[], &[Some(0.5), Some(0.5)], 1.0, 1.0);
        assert_eq!(m, held);
    }
}

/// A session's edge drops the returns the next products reach back to and
/// keeps every sum.
#[test]
fn a_session_edge_drops_the_returns_before_it() {
    let mut m = model(cfg(1, f64::INFINITY));
    for r in returns(20, 3) {
        m.step(&[], &[Some(r)], 1.0, 1.0);
    }
    let before = m.predict(&[], 1.0).pred;
    m.clear_lags();
    assert_eq!(bits(&m.predict(&[], 1.0).pred[..4]), bits(&before[..4]));
    m.step(&[], &[Some(0.5)], 1.0, 1.0);
    let after = m.predict(&[], 1.0).pred;
    // 20 returns and 19 products; a 21st return with no product across the
    // edge moves only bipower's factor, from 20/19 to 21/19.
    let want = before[1] * 21.0 / 20.0;
    assert!(
        (after[1] - want).abs() <= 1e-14 * want,
        "no product across the edge: {} against {want}",
        after[1]
    );
    assert!(after[0] > before[0]);
}

/// The series are the targets and there are no features; each reports its
/// seven statistics.
#[test]
fn the_series_are_the_targets() {
    let m = model(cfg(3, f64::INFINITY));
    assert_eq!(m.n_targets(), 3);
    assert_eq!(m.n_features(), 0);
    assert_eq!(m.n_outputs(), 21);
}

/// A state saved by schema 72 or earlier carries no `NW / PW` factor on
/// bipower variation and restores as one that carries none, through a save
/// of it; a current one does carry it, and says nothing of it in the bytes.
#[test]
fn an_older_schema_restores_bipower_unscaled() {
    let mut m = model(cfg(1, f64::INFINITY));
    for r in returns(6, 9) {
        m.step(&[], &[Some(r)], 1.0, 1.0);
    }
    let s = m.state();
    let named =
        |m: &Realized| String::from_utf8_lossy(&rmp_serde::to_vec_named(m).unwrap()).into_owned();
    assert!(!named(&m).contains("unscaled_bv"));
    let scaled = Realized::restore(&s).unwrap().predict(&[], 1.0).pred[1];
    assert_eq!(scaled, m.predict(&[], 1.0).pred[1]);
    let mut old = s.clone();
    old.schema_version = 72;
    let back = Realized::restore(&old).unwrap();
    assert!(back.unscaled_bv);
    // Five products over six returns: the factor was 6/5.
    let unscaled = back.predict(&[], 1.0).pred[1];
    assert!(
        (scaled / unscaled - 1.2).abs() < 1e-12,
        "{scaled} {unscaled}"
    );
    assert!(named(&back).contains("unscaled_bv"));
    let again = Realized::restore(&back.state()).unwrap();
    assert!(again.unscaled_bv);
    assert_eq!(again.predict(&[], 1.0).pred[1], unscaled);
}

/// A saved window whose rows do not fit its settings is refused: a row
/// numbered at or past the next, a row without its stamp under a clock
/// window, a clock window without its place, more rows than the window of
/// rows holds, a window where the settings have none and none where they
/// have one, and series the settings do not count. As saved, each restores.
#[test]
fn a_saved_window_that_does_not_fit_is_refused() {
    let mut clocked = a_clock_window_of(5.0, WindowClosed::Right);
    feed(&mut clocked, &[0.0, 1.0, 2.0]);
    let mut c = cfg(2, f64::INFINITY);
    c.window_rows = Some(5);
    let mut counted = model(c);
    for r in returns(20, 5) {
        counted.step(&[], &[Some(r), Some(r)], 1.0, 1.0);
    }
    let plain = model(cfg(2, f64::INFINITY));
    for m in [&clocked, &counted, &plain] {
        Realized::restore(&m.state()).unwrap();
    }
    let refused = |m: Realized, what: &str| {
        let e = Realized::restore(&m.state()).expect_err(what).to_string();
        assert!(e.contains("wrong shape"), "{what}: {e}");
    };
    let mut m = clocked.clone();
    let next = m.window.as_ref().unwrap().rows.back().unwrap().seq;
    m.window.as_mut().unwrap().next_seq = next;
    refused(m, "a row numbered as the next");
    let mut m = clocked.clone();
    m.window.as_mut().unwrap().rows[0].stamp = None;
    refused(m, "a row without its stamp");
    let mut m = clocked.clone();
    m.window.as_mut().unwrap().place = None;
    refused(m, "a window without its place");
    let mut m = counted.clone();
    m.cfg.window_rows = Some(4);
    refused(m, "more rows than the window holds");
    let mut m = counted.clone();
    m.window = None;
    m.series = plain.series.clone();
    refused(m, "no window where the settings have one");
    let mut m = plain.clone();
    m.window = Some(Window::new(false));
    refused(m, "a window where the settings have none");
    let mut m = plain.clone();
    m.series.pop();
    refused(m, "a series short");
    let mut m = plain.clone();
    m.cfg.lm_window_rows = Some(3);
    refused(m, "series without the window of products");
}

/// A read ahead on a clock window is the window as it stands at the row's
/// own place, `d_clock` after the last: rows that have left by then are not
/// read.
#[test]
fn predict_reads_a_clock_window_at_the_rows_own_place() {
    let mut m = a_clock_window_of(5.0, WindowClosed::Right);
    feed(&mut m, &[0.0, 1.0, 2.0]);
    assert_eq!(m.predict(&[], 1.0).n_eff, 3.0);
    // At 2 + 4 = 6 the rows of 0 and 1 have left.
    assert_eq!(m.predict(&[], 4.0).n_eff, 1.0);
    assert_eq!(m.predict(&[], 100.0).n_eff, 0.0);
}
