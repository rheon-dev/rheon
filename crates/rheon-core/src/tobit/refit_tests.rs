//! `tobit`'s start: when it takes a fit, when it commits, and what it does
//! at the room.

use super::tests::{cfg, lcg, normal, stream};
use super::*;

/// The first fit is taken at the first row whose buffer identifies and
/// fits it (no earlier than `k + 2` rows); before it, nothing is predicted.
/// The first try never commits, and a commit comes at a doubling.
#[test]
fn the_start_takes_its_first_fit_as_soon_as_the_rows_identify_it() {
    let rows = stream(2, 3000, 41, Some(0.0), None);
    let mut m = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    let mut first = None;
    for (i, (x, y)) in rows.iter().enumerate() {
        let s = m.step(x, &[Some(*y)], 1.0, 1.0);
        if first.is_none() && m.started(0) {
            first = Some(i + 1);
        }
        if first.is_none() {
            assert!(s.pred[0].is_nan());
        }
    }
    let first = first.unwrap();
    assert!((4..=16).contains(&first), "{first}");
    assert!(m.start[0].done);
    let tried = &m.tried;
    assert!(tried[0].rows >= 4 && !tried[0].commit);
    let commit = tried.iter().find(|t| t.commit).unwrap();
    assert!(commit.replay <= 0.25);
    // Every try past the first row-by-row run is at a doubling of 16.
    for t in tried.iter().filter(|t| t.rows > 16) {
        assert!(t.rows.is_power_of_two(), "{t:?}");
    }
    let st = m.refit_status();
    assert!(st[0].done && st[0].passes > 0 && !st[0].at_room);
}

/// A stream whose exact rows lie on a line has no maximum (`σ → 0`): it
/// waits named `not_converged`, at the room drops its oldest rows while
/// keeping `not_converged` (the cap is not why it has no fit) and keeping
/// `w_target`/`w2`/`exact_w`/`exact_w2` aligned with the rows still held,
/// and once noisy rows come takes a fit.
#[test]
fn a_stream_with_no_maximum_waits_and_drops_at_its_room() {
    let c = TobitCfg {
        max_state_bytes: Some(8_000),
        ..cfg(1, Some(-1.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    let mut s = 43u64;
    for i in 0..30 {
        let x = normal(&mut s);
        m.step(&[x], &[Some(3.0 + 0.5 * x)], 1.0, 1.0);
        if i >= 4 {
            assert_eq!(m.own_reason(), Reason::NotConverged, "{i}");
        }
    }
    let room = m.cfg.room_rows();
    for _ in 0..room {
        let x = normal(&mut s);
        m.step(&[x], &[Some(3.0 + 0.5 * x)], 1.0, 1.0);
    }
    assert_eq!(m.own_reason(), Reason::NotConverged);
    assert!(m.start[0].dropped > 0);
    assert!(m.state_bytes() <= m.cfg.cap());
    // The gate's counts and `w_target`/`w2` are of the rows still held:
    // the dropped ones are no longer there to read a fit from.
    let w = m.cfg.design().width();
    let held: f64 = m.start[0]
        .rows
        .chunks_exact(w)
        .filter(|r| r[w - 2] == fit::EXACT)
        .map(|r| r[w - 1])
        .sum();
    assert!(
        (m.exact_w[0] - held).abs() <= 1e-9 * held,
        "{} {held}",
        m.exact_w[0]
    );
    let held2: f64 = m.start[0]
        .rows
        .chunks_exact(w)
        .filter(|r| r[w - 2] == fit::EXACT)
        .map(|r| r[w - 1] * r[w - 1])
        .sum();
    assert!((m.exact_w2[0] - held2).abs() <= 1e-9 * held2);
    assert!((m.w_target[0] - held).abs() <= 1e-9 * held);
    assert!((m.w2[0] - held2).abs() <= 1e-9 * held2);
    for (x, y) in stream(1, 200, 45, Some(-1.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
    assert_eq!(m.own_reason(), Reason::None);
}

/// A feature constant over the first rows leaves the slope unidentified:
/// the target waits named `not_identified` until the feature moves.
#[test]
fn a_constant_feature_waits_until_it_moves() {
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    let mut s = 47u64;
    for _ in 0..20 {
        m.step(&[1.0], &[Some(1.0 + normal(&mut s))], 1.0, 1.0);
    }
    assert_eq!(m.own_reason(), Reason::NotIdentified);
    for (x, y) in stream(1, 100, 49, Some(0.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
}

/// A stream whose rows come in an order that tells of their targets -- the
/// censored rows first -- keeps its replay above the cut: under a tight cap
/// the buffer reaches its room, is said once, slides, and holds its cap;
/// the frozen rows stand for themselves, so the fit once committed is near
/// the batch fit of every row.
#[test]
fn an_ordered_stream_slides_at_its_room() {
    let c = TobitCfg {
        max_state_bytes: Some(12_000),
        ..cfg(1, Some(0.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    let mut rows = stream(1, 3000, 51, Some(0.0), None);
    // Drift the feature's spread slowly, so later rows teach more.
    let mut s = 53u64;
    for (i, (x, _)) in rows.iter_mut().enumerate() {
        x[0] *= 0.2 + 2.0 * (i as f64 / 3000.0) + 0.01 * lcg(&mut s);
    }
    let mut notices = 0;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        notices += usize::from(m.take_room_notice().is_some());
        assert!(m.state_bytes() <= m.cfg.cap());
    }
    let st = &m.start[0];
    if st.at_room {
        assert_eq!(notices, 1);
        assert!(st.frozen > 0 || st.done);
    }
    assert!(m.started(0));
}

/// Under decay a target whose replay does not pass commits once the rows
/// of its last try have faded to the plateau.
#[test]
fn a_decayed_start_commits_at_its_plateau() {
    let c = TobitCfg {
        decay: Decay::Halflife(20.0),
        ..cfg(1, Some(0.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    for (x, y) in stream(1, 2000, 55, Some(0.0), None) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.start[0].done);
    assert!(m.state_bytes() < 2_000);
}

/// A null target, and a row of weight 0, age the buffer and add no row.
#[test]
fn a_null_target_adds_no_row() {
    let mut m = Tobit::new(TobitCfg {
        n_targets: 2,
        decay: Decay::Halflife(10.0),
        ..cfg(1, Some(0.0), None)
    })
    .unwrap();
    let rows = stream(1, 10, 57, Some(0.0), None);
    for (x, y) in &rows {
        m.step(x, &[Some(*y), None], 1.0, 1.0);
    }
    assert_eq!(m.start[1].rows.len(), 0);
    assert_eq!(m.start[0].held(4), 10);
    assert_eq!(m.w_target[1], 0.0);
    let w0 = m.start[0].rows[3] * m.start[0].decay;
    m.step(&[0.0], &[Some(1.0), Some(1.0)], 10.0, 0.0);
    assert_eq!(m.start[0].held(4), 10);
    assert_eq!(m.start[0].rows[3] * m.start[0].decay, 0.5 * w0);
}

/// PLAN 856: an all-one-sided stream (every row left-censored at varying
/// `left_column` or open-below brackets, or all right-censored at varying
/// `right_column` or open-above brackets) has no finite maximum (`β₀ → ∓∞`,
/// `σ → ∞`): `fit::informed` blocks any runaway start (`!started`,
/// `NotConverged` for varying limits and `NotIdentified` for a constant
/// limit), including no-intercept ray cases, while a stream that later
/// receives exact rows starts cleanly and recovers the fit.
#[test]
fn all_one_sided_streams_never_take_a_runaway_start() {
    // 1. Varying `left_column` (nf = 1 and 2) and varying `right_column`:
    //    never takes a fit across 400 rows, waits named `not_converged`.
    for (nf, is_left) in [(1, true), (2, true), (1, false), (2, false)] {
        let c = TobitCfg {
            n_features: nf,
            left: None,
            right: None,
            left_column: is_left,
            right_column: !is_left,
            ..cfg(nf, None, None)
        };
        let mut m = Tobit::new(c).unwrap();
        let mut s = 856_u64 + (nf as u64) * 17 + u64::from(is_left);
        for i in 0..400 {
            let mut x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
            let lim = normal(&mut s) + if nf == 2 { 0.5 * x[0] } else { 0.0 };
            x.push(lim);
            // Target sits at the limit, so every row is one-sided on that side.
            let step = m.step(&x, &[Some(lim)], 1.0, 1.0);
            assert!(step.pred[0].is_nan(), "nf={nf} left={is_left} row {i}");
            assert!(
                !m.started(0),
                "runaway start at nf={nf} left={is_left} row {i}"
            );
        }
        assert_eq!(
            m.own_reason(),
            Reason::NotConverged,
            "nf={nf} left={is_left}"
        );
    }

    // 2. Brackets all open below `(None, b_i)` or all open above `(a_i, None)`:
    //    never takes a fit across 400 rows; once interior brackets arrive, it starts.
    for open_below in [true, false] {
        let c = TobitCfg {
            left: None,
            right: None,
            brackets: vec![true],
            ..cfg(2, None, None)
        };
        let mut m = Tobit::new(c).unwrap();
        let mut s = if open_below { 8561_u64 } else { 8562_u64 };
        for i in 0..400 {
            let x = [normal(&mut s), normal(&mut s)];
            let end = normal(&mut s);
            let y = if open_below {
                [None, None, Some(end)]
            } else {
                [None, Some(end), None]
            };
            let step = m.step(&x, &y, 1.0, 1.0);
            assert!(step.pred[0].is_nan());
            assert!(!m.started(0), "open_below={open_below} row {i}");
        }
        assert_eq!(m.own_reason(), Reason::NotConverged);
        // Once finite brackets around the true line arrive, the start succeeds.
        for _ in 0..300 {
            let x = [normal(&mut s), normal(&mut s)];
            let y = 1.0 + 0.5 * x[0] - 0.3 * x[1] + 1.2 * normal(&mut s);
            let lo = y.floor();
            m.step(&x, &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
        }
        assert!(m.started(0));
    }

    // 3. Constant fixed limit: rank-deficient on pass 1 (`NotIdentified`).
    {
        let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
        let mut s = 8563_u64;
        for _ in 0..100 {
            let x = [normal(&mut s)];
            m.step(&x, &[Some(0.0)], 1.0, 1.0);
            assert!(!m.started(0));
        }
        assert_eq!(m.own_reason(), Reason::NotIdentified);
    }

    // 4. Near-all-censored with separation: 199 LEFT rows at `x <= 0` plus
    //    one exact row at `x = 2, y = 2` has no maximum (`σ → 0` fits the
    //    exact row while pushing every censored row's `Φ → 1`): refused.
    //    Without separation, 1 exact row + 199 varying `left_column` rows has
    //    a finite MLE, and the noise gate withholds it (`n_e = 1 ≤ q + 1`).
    {
        let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
        let mut s = 8564_u64;
        for i in 0..200 {
            let (x, y) = if i == 10 {
                (2.0, 2.0)
            } else {
                (-lcg(&mut s) * 2.0, 0.0)
            };
            m.step(&[x], &[Some(y)], 1.0, 1.0);
            assert!(!m.started(0), "separated row {i}");
        }
        assert_eq!(m.own_reason(), Reason::NotConverged);

        let c = TobitCfg {
            n_features: 1,
            left: None,
            left_column: true,
            ..cfg(1, None, None)
        };
        let mut m2 = Tobit::new(c).unwrap();
        let mut s2 = 8564_u64;
        for i in 0..200 {
            let x = normal(&mut s2);
            let lim = normal(&mut s2);
            let y = if i == 10 { lim + 2.0 } else { lim };
            m2.step(&[x, lim], &[Some(y)], 1.0, 1.0);
        }
        let mut infl = Vec::new();
        m2.error_inflation_into(&mut infl);
        assert!(
            infl[0].is_infinite(),
            "1 exact row must stay gated: {infl:?}"
        );
    }

    // 5. No-intercept ray cases (`x > 0` with `L ~ N(0,1)`, or `x ~ N(0,1)`
    //    with `L > 0`): likelihood rises along a ray and `fit::fit` refuses.
    {
        let d = fit::Design {
            nf: 1,
            icpt: false,
            two: false,
            about: None,
        };
        let mut wk = fit::Work::default();
        let mut s = 8565_u64;
        let rows_pos_x: Vec<f64> = (0..100)
            .flat_map(|_| [1.0 + lcg(&mut s), normal(&mut s), fit::LEFT, 1.0])
            .collect();
        assert_eq!(
            fit::fit(&d, &rows_pos_x, 1.0, None, 100.0, &mut wk),
            fit::Fit::NotConverged
        );
        let rows_pos_l: Vec<f64> = (0..100)
            .flat_map(|_| [normal(&mut s), 1.0 + lcg(&mut s), fit::LEFT, 1.0])
            .collect();
        assert_eq!(
            fit::fit(&d, &rows_pos_l, 1.0, None, 100.0, &mut wk),
            fit::Fit::NotConverged
        );
    }

    // 6. Post-fit recursion under a long one-sided open-below bracket stretch:
    //    `sigma` and intercept remain finite and bounded (no runaway).
    {
        let c = TobitCfg {
            left: None,
            right: None,
            decay: Decay::Halflife(50.0),
            brackets: vec![true],
            ..cfg(1, None, None)
        };
        let mut m = Tobit::new(c).unwrap();
        let mut s = 8566_u64;
        for _ in 0..300 {
            let x = normal(&mut s);
            let y = 1.0 + 0.5 * x + 1.2 * normal(&mut s);
            let lo = y.floor();
            m.step(&[x], &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
        }
        assert!(m.started(0));
        for _ in 0..500 {
            let x = normal(&mut s);
            let end = normal(&mut s);
            m.step(&[x], &[None, None, Some(end)], 1.0, 1.0);
            let coef = &m.coefficients()[0];
            assert!(
                coef.iter().all(|v| v.is_finite()) && coef[2] > 0.0 && coef[2] < 50.0,
                "post-fit runaway: {coef:?}"
            );
        }
    }
}

/// PLAN 851: under decay, a group stuck at its limit frees buffered rows
/// whose weight has fallen below `ε Σw` (staying near `half_life · log₂(1/ε)`
/// rows instead of filling `max_state_bytes`), keeps `NotIdentified`, and
/// starts promptly when the stream finally leaves its limit.
#[test]
fn decayed_start_buffer_evicts_negligible_rows_and_recovers_promptly() {
    let mut c = cfg(2, Some(0.0), None);
    c.decay = Decay::Halflife(20.0);
    let mut m = Tobit::new(c).unwrap();
    let room = m.cfg.room_rows();
    let width = m.cfg.design().width();
    let mut s = 851_u64;
    for _ in 0..10_000 {
        let x = [normal(&mut s), normal(&mut s)];
        m.step(&x, &[Some(0.0)], 1.0, 1.0);
    }
    let held = m.start[0].held(width);
    assert!(
        held < room / 2 && held < 1_300,
        "decayed all-at-limit buffer should evict dead rows: held={held} room={room}"
    );
    assert_eq!(m.start[0].dropped, 0);
    assert_eq!(m.own_reason(), Reason::NotIdentified);

    // Leaving the limit after 10,000 rows starts promptly (within `first_check`
    // rows, not waiting until the next power-of-two doubling at 16,384).
    let mut recovered_in = None;
    for (i, (x, y)) in stream(2, 60, 8511, Some(0.0), None).into_iter().enumerate() {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if m.started(0) {
            recovered_in = Some(i + 1);
            break;
        }
    }
    let took = recovered_in.expect("expected prompt start after leaving limit");
    assert!(took <= 16, "recovery took {took} rows (expected <= 16)");
}

/// PLAN 851: a group all at its limit past `room_rows` keeps `NotIdentified`
/// (not `AboveMaxStateBytes`), keeps `w_target`/`w2`/`exact_w`/`exact_w2`/Kish
/// aligned with the surviving buffer after each drop, and starts promptly once
/// rows leave the limit instead of waiting up to a `slide_block`.
#[test]
fn room_drop_keeps_reason_accounts_weights_and_recovers_without_block_lag() {
    let base = cfg(3, Some(0.0), None);
    let width = base.design().width();
    // Room of 400 rows (block = 100 rows): large enough that waiting for a
    // block would take up to 100 rows.
    let cap = base.fixed_bytes().unwrap() + 400 * (width as u64) * 8;
    let c = TobitCfg {
        max_state_bytes: Some(cap),
        ..base
    };
    let mut m = Tobit::new(c).unwrap();
    m.set_min_weight_kish(true);
    let mut s = 8512_u64;
    // Feed 520 rows all at the limit with uneven weights so the room drops
    // rows at least once (`520 > 400`, leaving ~320 rows held, 80 rows away
    // from the next room trigger).
    for i in 0..520 {
        let x = [normal(&mut s), normal(&mut s), normal(&mut s)];
        let w = 0.5 + (i % 3) as f64;
        m.step(&x, &[Some(0.0)], 1.0, w);
    }
    assert!(!m.started(0));
    assert!(m.start[0].dropped > 0);
    assert_eq!(m.own_reason(), Reason::NotIdentified);
    assert!(m.state_bytes() <= m.cfg.cap());

    // Verify `w_target`, `w2`, `exact_w`, `exact_w2`, and `kish` all match
    // the rows actually retained in the buffer.
    let held_w: f64 = m.start[0]
        .rows
        .chunks_exact(width)
        .map(|r| r[width - 1])
        .sum();
    let held_w2: f64 = m.start[0]
        .rows
        .chunks_exact(width)
        .map(|r| r[width - 1] * r[width - 1])
        .sum();
    assert!(
        (m.w_target[0] - held_w).abs() <= 1e-10 * held_w,
        "w_target={} held_w={held_w}",
        m.w_target[0]
    );
    assert!(
        (m.w2[0] - held_w2).abs() <= 1e-10 * held_w2,
        "w2={} held_w2={held_w2}",
        m.w2[0]
    );
    assert_eq!(m.exact_w[0], 0.0);
    assert_eq!(m.exact_w2[0], 0.0);
    let mut kish = Vec::new();
    assert!(m.target_kish_into(&mut kish));
    let want_kish = held_w * held_w / held_w2;
    assert!(
        (kish[0] - want_kish).abs() <= 1e-10 * want_kish,
        "kish={} want={want_kish}",
        kish[0]
    );

    // Leave the limit: the buffer is ~80 rows below `room`, yet recovery
    // happens within `<= 16` rows instead of waiting ~80 rows for the room.
    let mut recovered_in = None;
    for (i, (x, y)) in stream(3, 50, 8513, Some(0.0), None).into_iter().enumerate() {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        if m.started(0) {
            recovered_in = Some(i + 1);
            break;
        }
    }
    let took = recovered_in.expect("expected prompt start after leaving limit");
    assert!(took <= 16, "recovery took {took} rows (expected <= 16)");
}

/// PLAN 852: `Tobit::slide` freezes exact rows before censored rows. When
/// enough exact rows are buffered to cover a slide block, zero censored rows
/// are frozen and refitting the remaining buffer beside the frozen sums
/// recovers the exact full-buffer MLE to machine precision — even when the
/// slide fit `b` was perturbed far from the optimum. Once exact rows run out,
/// the oldest censored rows are frozen next.
#[test]
fn slide_freezes_exact_rows_before_censored_rows_with_exact_equivalence() {
    let base = cfg(2, Some(0.0), None);
    let d = base.design();
    let width = d.width();
    // Room of 120 rows -> slide block of 30 rows.
    let cap = base.fixed_bytes().unwrap() + 120 * (width as u64) * 8;
    let c = TobitCfg {
        max_state_bytes: Some(cap),
        ..base
    };
    let mut m = Tobit::new(c).unwrap();
    // Build 120 rows with ~50% exact and ~50% left-censored, keeping a copy.
    let rows = stream(2, 120, 852, Some(0.0), None);
    for (x, y) in &rows {
        let (t, kind) = if *y <= 0.0 {
            (0.0, fit::LEFT)
        } else {
            (*y, fit::EXACT)
        };
        m.start[0].rows.extend_from_slice(x);
        m.start[0].rows.extend_from_slice(&[t, kind, 1.0]);
    }
    let full_rows = m.start[0].rows.clone();
    let exact_before = full_rows
        .chunks_exact(width)
        .filter(|r| r[width - 2] == fit::EXACT)
        .count();
    let cens_before = 120 - exact_before;
    assert!(
        exact_before >= 40 && cens_before >= 30,
        "{exact_before}/{cens_before}"
    );

    // Exact full-buffer batch MLE before sliding.
    let mut wk = fit::Work::default();
    let fit::Fit::Converged { psi: full_psi, .. } =
        fit::fit(&d, &full_rows, 1.0, None, 120.0, &mut wk)
    else {
        panic!("full buffer did not converge");
    };

    // Slide one block (30 rows) at a deliberately perturbed `b` far from the
    // MLE: because all 30 frozen rows are exact, `b` does not introduce any
    // linearization error into the frozen sums!
    let wrong_b = vec![-2.0, 3.0, -2.5, 0.25];
    m.slide(0, &d, &wrong_b);
    let s = &m.start[0];
    assert_eq!(s.frozen, 30);
    assert_eq!(s.held(width), 90);
    // Every frozen row was exact -> `frozen_score` is all zeros and zero
    // censored rows were touched.
    assert!(
        s.frozen_score.iter().all(|&v| v == 0.0),
        "{:?}",
        s.frozen_score
    );
    assert_eq!(s.frozen_exact, 30.0);
    assert_eq!(s.frozen_w, 30.0);
    let cens_after = s
        .rows
        .chunks_exact(width)
        .filter(|r| r[width - 2] != fit::EXACT)
        .count();
    assert_eq!(
        cens_after, cens_before,
        "no censored row should be frozen yet"
    );

    // Refitting remaining rows + frozen sums recovers `full_psi` to machine precision.
    let fz = fit::Frozen {
        gram: &s.frozen_gram,
        score: &s.frozen_score,
        exact: s.frozen_exact,
    };
    let fit::Fit::Converged { psi: slid_psi, .. } =
        fit::fit(&d, &s.rows, s.decay, Some(fz), 120.0, &mut wk)
    else {
        panic!("slid buffer did not converge");
    };
    for (a, b) in full_psi.iter().zip(&slid_psi) {
        assert!(
            (a - b).abs() < 1e-11 * (1.0 + a.abs()),
            "{full_psi:?} vs {slid_psi:?}"
        );
    }

    // Slide again until exact rows are exhausted: then oldest censored rows
    // are frozen next and `frozen_score` becomes non-zero.
    while m.start[0].held(width) > 30 {
        m.slide(0, &d, &full_psi);
    }
    assert!(
        m.start[0].frozen_score.iter().any(|&v| v != 0.0),
        "once exact rows are exhausted, censored rows are frozen into frozen_score"
    );
}

/// PLAN 828: O(1) running decay factor on `tobit`'s refit buffer:
/// (1) matches direct per-row decay to machine rounding on buffered fits,
/// (2) renormalizes cleanly across `decay < 1e-150` stretches and huge gaps,
/// (3) guards extreme arrivals (`w / decay > 1e300`) via renormalization
///     without corrupting `exact_w`/`exact_w2`, and
/// (4) continues bit-for-bit across save/restore mid-decay.
#[test]
fn buffer_decay_factor_renormalizes_guards_bounds_and_round_trips() {
    // 1. Direct equivalence against explicitly decayed weights + save/restore
    //    continuity mid-decay (while `s.decay < 1.0`).
    let half_life = 20.0;
    let c = TobitCfg {
        decay: Decay::Halflife(half_life),
        ..cfg(2, Some(0.0), None)
    };
    let rows = stream(2, 120, 828, Some(0.0), None);
    let mut m = Tobit::new(c.clone()).unwrap();
    for (x, y) in &rows[..15] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(!m.start[0].done);
    assert!(
        m.start[0].decay > 0.0 && m.start[0].decay < 1.0,
        "expected active running decay factor while buffering, got {}",
        m.start[0].decay
    );

    // Build explicit manually decayed buffer for the first 15 rows and compare
    // every row's effective weight `stored_w * decay` against `0.5^(age/h)`.
    let d = m.cfg.design();
    let width = d.width();
    let decay = m.start[0].decay;
    let mut explicit = Vec::new();
    for (i, (x, y)) in rows[..15].iter().enumerate() {
        let age = (14 - i) as f64;
        let w_exp = 0.5_f64.powf(age / half_life);
        let row = &m.start[0].rows[i * width..(i + 1) * width];
        let w_got = row[width - 1] * decay;
        assert!(
            (w_got - w_exp).abs() < 1e-13 * w_exp,
            "row {i}: got={w_got} exp={w_exp}"
        );
        let (t, kind) = if *y <= 0.0 {
            (0.0, fit::LEFT)
        } else {
            (*y, fit::EXACT)
        };
        explicit.extend_from_slice(x);
        explicit.extend_from_slice(&[t, kind, w_exp]);
    }
    let mut wk = fit::Work::default();
    let fit::Fit::Converged { psi: psi_got, .. } =
        fit::fit(&d, &m.start[0].rows, decay, None, m.w_target[0], &mut wk)
    else {
        panic!("buffered fit did not converge");
    };
    let fit::Fit::Converged { psi: psi_exp, .. } =
        fit::fit(&d, &explicit, 1.0, None, m.w_target[0], &mut wk)
    else {
        panic!("explicit fit did not converge");
    };
    for (a, b) in psi_got.iter().zip(&psi_exp) {
        assert!(
            (a - b).abs() < 1e-12 * (1.0 + a.abs()),
            "{psi_got:?} vs {psi_exp:?}"
        );
    }

    // Save/restore mid-decay must continue bit-for-bit identically.
    let saved = m.state();
    let mut restored = Tobit::restore(&saved).unwrap();
    assert_eq!(
        restored.start[0].decay.to_bits(),
        m.start[0].decay.to_bits()
    );
    for (x, y) in &rows[15..] {
        let s1 = m.step(x, &[Some(*y)], 1.0, 1.0);
        let s2 = restored.step(x, &[Some(*y)], 1.0, 1.0);
        assert_eq!(s1.pred[0].to_bits(), s2.pred[0].to_bits());
    }
    assert_eq!(
        m.coefficients()[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        restored.coefficients()[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // 2. Long decay stretch crossing `1e-150` multiple times (650 steps at
    //    `half_life = 1.0` -> `0.5^500 ≈ 3e-151`), plus a single huge gap where
    //    `lam == 0.0`: `decay` stays in `[1e-150, 1.0]`, all weights finite,
    //    and recovery succeeds once exact rows arrive.
    let mut long = Tobit::new(TobitCfg {
        decay: Decay::Halflife(1.0),
        ..cfg(1, Some(0.0), None)
    })
    .unwrap();
    let mut seed = 8281_u64;
    let mut renorms = 0usize;
    let mut prev_decay = 1.0;
    for _ in 0..650 {
        let x = normal(&mut seed);
        long.step(&[x], &[Some(0.0)], 1.0, 1.0);
        let d_cur = long.start[0].decay;
        assert!(
            (1e-150..=1.0).contains(&d_cur) && d_cur.is_finite(),
            "decay out of bounds: {d_cur}"
        );
        if d_cur > prev_decay {
            renorms += 1;
        }
        prev_decay = d_cur;
        for r in long.start[0].rows.chunks_exact(long.cfg.design().width()) {
            assert!(r[r.len() - 1].is_finite() && r[r.len() - 1] > 0.0);
        }
    }
    assert!(
        renorms >= 1,
        "expected at least one renormalization across 650 half-lives"
    );

    // Huge gap (`d_clock = 2000` at `half_life = 1.0` -> `lam == 0.0`) clears
    // faded buffer cleanly and resets `decay = 1.0`.
    long.step(&[0.5], &[Some(0.0)], 2_000.0, 1.0);
    assert_eq!(long.start[0].decay, 1.0);
    assert_eq!(long.start[0].held(long.cfg.design().width()), 1);

    // 3. Extreme weight guard (`w / decay > 1e300` or `!is_finite()`):
    //    simulate a state whose `decay = 1e-250` with an old row whose weight
    //    underflows on renorm (`1e-100 * 1e-250 == 0`) plus a surviving row,
    //    then feed an exact row with `w = 1e80` (within `INPUT_BOUND = 1e100`,
    //    but `w / decay = 1e330` overflows). Renormalization triggers, `decay`
    //    resets to `1.0`, stored weights stay finite, and `exact_w` preserves
    //    the newly arrived exact row's weight.
    let mut extreme = Tobit::new(TobitCfg {
        decay: Decay::Halflife(1.0),
        ..cfg(1, Some(0.0), None)
    })
    .unwrap();
    extreme.step(&[0.2], &[Some(1.5)], 1.0, 1e-100);
    extreme.step(&[0.4], &[Some(1.8)], 0.0, 1.0);
    extreme.start[0].decay = 1e-250;
    extreme.step(&[-0.5], &[Some(2.0)], 0.0, 1e80);
    assert_eq!(extreme.start[0].decay, 1.0);
    assert_eq!(extreme.exact_w[0], 1e80);
    assert_eq!(extreme.start[0].held(extreme.cfg.design().width()), 2);
    assert!(extreme.start[0].rows.iter().all(|v| v.is_finite()));
    // Check restored validation refuses damaged `decay`.
    let mut bad = extreme.clone();
    bad.start[0].decay = 0.0;
    assert!(Tobit::restore(&bad.state()).is_err());
    bad.start[0].decay = 2.0;
    assert!(Tobit::restore(&bad.state()).is_err());
    bad.start[0].decay = f64::NAN;
    assert!(Tobit::restore(&bad.state()).is_err());
}

/// A row whose terms at the fit that freezes it pass the largest double is
/// left out of the frozen sums, as the recursion leaves it out of its own.
/// The feature is of size `1e-10`, so its coefficient is near `1e10`; one
/// row at the input bound, of weight `1e100`, then sits `1e110` standard
/// deviations below its mean, and its target is known to lie in a bracket
/// `1e-112` wide: each end's own score is of order `1e312`, though the two
/// all but cancel. The slide freezes the rows held at the fit taken before
/// it, as where a try at the room fails. Frozen as an infinity the row
/// stayed for good: no later try converged, and the state did not load.
#[test]
fn a_row_past_the_largest_double_is_left_out_of_the_frozen_sums() {
    let mut c = cfg(1, None, None);
    c.brackets = vec![true];
    let d = c.design();
    c.max_state_bytes = Some(c.fixed_bytes().unwrap() + 8 * d.width() as u64 * 16);
    assert_eq!(c.room_rows(), 16);
    let mut m = Tobit::new(c).unwrap();
    let rows = stream(1, 400, 5, None, None);
    let take = |m: &mut Tobit, (x, y): &(Vec<f64>, f64)| {
        m.step(&[1e-10 * x[0]], &[None, Some(*y), Some(*y)], 1.0, 1.0);
    };
    rows[..12].iter().for_each(|r| take(&mut m, r));
    assert!(m.started(0) && !m.start[0].done);
    assert_eq!(m.solve_failures(), 0);
    let b = m.psi[0].clone();
    // The recursion refuses the row as it comes; the buffer takes it.
    m.step(&[1e100], &[None, Some(0.0), Some(1e-112)], 1.0, 1e100);
    assert_eq!(m.solve_failures(), 1);
    // The exact rows are frozen before it, four a slide.
    while !m.start[0].rows.is_empty() {
        m.slide(0, &d, &b);
        let s = &m.start[0];
        assert!(
            s.frozen_gram
                .iter()
                .chain(&s.frozen_score)
                .all(|v| v.is_finite())
        );
    }
    assert_eq!(m.solve_failures(), 2);
    assert_eq!(m.start[0].frozen, 13);
    assert_eq!((m.start[0].frozen_w, m.start[0].frozen_exact), (12.0, 12.0));
    // The rows after it are fitted: the slope is the stream's.
    for (i, r) in rows[12..].iter().enumerate() {
        take(&mut m, r);
        assert_eq!(Tobit::restore(&m.state()).unwrap(), m, "row {i}");
    }
    assert_eq!(m.solve_failures(), 2);
    assert!(m.start[0].done);
    let slope = m.coefficients()[0][1] * 1e-10;
    assert!((slope - 0.5).abs() < 0.3, "{slope}");
}

/// Under decay the waiting buffer lets its negligible rows go in batches,
/// once the row an eighth of the way in has faded past `ε` of the buffer's
/// weight, so that a row costs amortised constant time and not a pass over
/// the buffer. At a half-life of one row the weight held is 2 and a row is
/// negligible past 52 rows of age: the buffer stays near that many, and
/// drops come once in several rows. A try of the start drops what is
/// negligible too, a few times in the stream.
#[test]
fn a_decayed_buffer_is_compacted_in_batches() {
    let mut c = cfg(2, Some(0.0), None);
    c.decay = Decay::Halflife(1.0);
    let mut m = Tobit::new(c).unwrap();
    let width = m.cfg.design().width();
    let mut s = 852_u64;
    let (mut drops, mut most) = (0, 0);
    for _ in 0..600 {
        let x = [normal(&mut s), normal(&mut s)];
        let before = m.start[0].held(width);
        m.step(&x, &[Some(0.0)], 1.0, 1.0);
        let held = m.start[0].held(width);
        drops += u32::from(held <= before);
        most = most.max(held);
    }
    assert!(!m.started(0));
    assert!((52..=70).contains(&most), "{most}");
    assert!((10..150).contains(&drops), "{drops}");
}

/// A decay step ages every sum a target holds: `G`, `h` and the weights by
/// `λ`, their squares by `λ²`; the start's frozen sums too, and the
/// plateau's shares past their midway, until the start has committed.
#[test]
fn a_decay_ages_every_sum_a_target_holds() {
    for done in [false, true] {
        let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
        m.gram[0] = vec![8.0; 3];
        m.score[0] = vec![8.0; 2];
        (m.exact[0], m.exact_w[0], m.exact_w2[0], m.w2[0]) = (8.0, 8.0, 8.0, 8.0);
        let s = &mut m.start[0];
        s.done = done;
        s.frozen_gram = vec![8.0; 3];
        s.frozen_score = vec![8.0; 2];
        (s.frozen_exact, s.frozen_w) = (8.0, 8.0);
        (s.tried, s.learned, s.kept, s.kept_mid) = (16, 32, 8.0, 8.0);
        m.age(0, 0.5);
        assert_eq!(m.gram[0], [4.0; 3]);
        assert_eq!(m.score[0], [4.0; 2]);
        assert_eq!((m.exact[0], m.exact_w[0]), (4.0, 4.0));
        assert_eq!((m.exact_w2[0], m.w2[0]), (2.0, 2.0));
        let s = &m.start[0];
        let frozen = if done { 8.0 } else { 4.0 };
        assert_eq!(s.frozen_gram, [frozen; 3], "done {done}");
        assert_eq!(s.frozen_score, [frozen; 2], "done {done}");
        assert_eq!(
            (s.frozen_exact, s.frozen_w),
            (frozen, frozen),
            "done {done}"
        );
        assert_eq!((s.kept, s.kept_mid), (frozen, frozen), "done {done}");
    }
    // Before the midway to the next doubling, the midway share is not aged.
    let mut m = Tobit::new(cfg(1, Some(0.0), None)).unwrap();
    let s = &mut m.start[0];
    (s.tried, s.learned, s.kept, s.kept_mid) = (16, 16, 8.0, 8.0);
    m.age(0, 0.5);
    assert_eq!((m.start[0].kept, m.start[0].kept_mid), (4.0, 8.0));
}
