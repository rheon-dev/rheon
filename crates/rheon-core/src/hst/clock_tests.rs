//! The swap period on the clock (`window_clock`): the row clock against the
//! rows form, an irregular temporal clock against an independent count of
//! its periods, gaps, rows of weight 0, and a state saved inside a period.

use super::*;

const P_NS: i128 = 10_000_000_000;

fn cfg_with(clock: Option<f64>, rows: Option<usize>) -> HalfSpaceTreesCfg {
    HalfSpaceTreesCfg {
        n_features: 2,
        n_trees: 6,
        height: 5,
        window_rows: rows,
        limits: vec![Some((0.0, 1.0)), Some((0.0, 1.0))],
        min_weight: 0.0,
        seed: 9,
        group_hash: 3,
        slot: 1,
        max_state_bytes: None,
        window_clock: clock,
    }
}

fn row(i: usize) -> [f64; 2] {
    let a = ((i * 37 + 11) % 101) as f64 / 100.0;
    let b = ((i * 53 + 7) % 97) as f64 / 96.0;
    [a, b]
}

fn same(a: f64, b: f64, at: &str) {
    assert_eq!(a.to_bits(), b.to_bits(), "{at}: {a} vs {b}");
}

#[test]
fn the_row_clock_swaps_on_the_rows_the_rows_form_does() {
    for w in [1usize, 3, 25] {
        let mut rows_form = HalfSpaceTrees::new(cfg_with(None, Some(w))).unwrap();
        let mut stamped = HalfSpaceTrees::new(cfg_with(Some(w as f64), None)).unwrap();
        let mut unstamped = stamped.clone();
        for i in 0..120 {
            let x = row(i);
            let wt = if i % 5 == 0 { 0.5 } else { 1.0 };
            let want = rows_form.step(&x, &[], 1.0, wt);
            stamped.stamp_next_on_rows(Stamp::Raw((i + 1) as f64, 0.0));
            let a = stamped.step(&x, &[], 1.0, wt);
            let b = unstamped.step(&x, &[], 1.0, wt);
            let at = format!("window {w}, row {i}");
            same(want.pred[0], a.pred[0], &format!("{at} stamped"));
            same(want.pred[0], b.pred[0], &format!("{at} unstamped"));
            same(want.n_eff, a.n_eff, &at);
        }
        // The clock form swaps on the row that finds the period closed, the
        // rows form on the row that closes it: a read of the next row agrees.
        let x = row(500);
        let want = rows_form.predict(&x, 1.0).pred[0];
        let got = stamped.predict_at(&x, 1.0, Stamp::Raw(121.0, 0.0)).pred[0];
        same(
            want,
            got,
            &format!("window {w}, the read after the last row"),
        );
    }
}

/// An irregular temporal clock: ties exactly one period on, a nanosecond
/// short, a gap of several periods, and rows of weight 0.
fn irregular() -> Vec<(i128, f64)> {
    let mut t = 5 * P_NS;
    let mut out = Vec::new();
    let steps: [i128; 14] = [
        P_NS / 3,
        P_NS / 3,
        P_NS - 2 * (P_NS / 3), // lands exactly one period after the start
        P_NS / 2,
        P_NS - 1, // a nanosecond short of a period after the row before
        1,
        3 * P_NS + 17, // more than one period
        P_NS / 7,
        25 * P_NS, // a gap of several periods
        P_NS / 5,
        P_NS / 5,
        P_NS / 5,
        P_NS / 2,
        P_NS / 2,
    ];
    let mut k = 0usize;
    for rep in 0..6 {
        for s in steps {
            t += s + (rep as i128);
            let w = match k % 7 {
                3 => 0.0,
                5 => 2.5,
                _ => 1.0,
            };
            out.push((t, w));
            k += 1;
        }
    }
    out
}

/// The reference profile's rows for each row, by counting periods in plain
/// integers: a period starts at the first learned row and at each learned
/// row a full period past the last start.
fn expected_scores(rows: &[(i128, f64)]) -> Vec<f64> {
    let mut periods: Vec<Vec<usize>> = Vec::new(); // learned row indices
    let mut start: Option<i128> = None;
    let mut which = Vec::new(); // the period each row reads from
    for (i, &(t, w)) in rows.iter().enumerate() {
        let due = start.is_some_and(|s| t - s >= P_NS);
        let cur = periods.len(); // index of the next period to open
        if w > 0.0 {
            if start.is_none() || due {
                start = Some(t);
                periods.push(Vec::new());
            }
            periods.last_mut().unwrap().push(i);
        }
        let reads = if w > 0.0 {
            periods.len() - 1
        } else if due {
            cur
        } else {
            cur.saturating_sub(1)
        };
        which.push(reads);
    }
    rows.iter()
        .enumerate()
        .map(|(i, _)| {
            let p = which[i];
            if p == 0 {
                return f64::NAN;
            }
            let prev = &periods[p - 1];
            let mut r = HalfSpaceTrees::new(cfg_with(None, Some(prev.len()))).unwrap();
            for &j in prev {
                r.step(&row(j), &[], 1.0, rows[j].1);
            }
            assert!(!r.warming());
            r.predict(&row(i), 1.0).pred[0]
        })
        .collect()
}

#[test]
fn an_irregular_clock_swaps_on_the_exact_stamps() {
    let rows = irregular();
    let want = expected_scores(&rows);
    let mut m = HalfSpaceTrees::new(cfg_with(Some(10.0), None)).unwrap();
    let mut last = None;
    for (i, &(t, w)) in rows.iter().enumerate() {
        let d = last.map_or(0.0, |l: i128| (t - l) as f64 * 1e-9);
        last = Some(t);
        m.stamp_next(Stamp::Ns(t));
        // The read before the step is the step's own.
        let read = m.predict_at(&row(i), d, Stamp::Ns(t)).pred[0];
        let got = m.step(&row(i), &[], d, w).pred[0];
        same(read, got, &format!("row {i} read before the step"));
        same(got, want[i], &format!("row {i} at {t} ns"));
    }
    assert!(want.iter().any(|v| v.is_finite()) && want.iter().any(|v| v.is_nan()));
}

#[test]
fn a_gap_of_several_periods_is_one_swap_and_the_reference_is_the_last_period_with_rows() {
    let mut m = HalfSpaceTrees::new(cfg_with(Some(10.0), None)).unwrap();
    let mut t = 0i128;
    for i in 0..15 {
        t += P_NS / 4;
        m.stamp_next(Stamp::Ns(t));
        m.step(&row(i), &[], 0.25, 1.0);
    }
    // Three periods have swapped in; learn one row 50 periods on.
    let before = m.r.clone();
    let working = m.l.clone();
    assert_ne!(before, working);
    t += 50 * P_NS;
    m.stamp_next(Stamp::Ns(t));
    m.step(&row(99), &[], 500.0, 1.0);
    assert_eq!(m.r, working, "the reference is the working period, once");
    // The new period holds this one row alone and starts at its stamp.
    assert_eq!(m.l[0], 1.0);
    assert_eq!(m.clock.as_ref().unwrap().start, Some(Stamp::Ns(t)));
}

#[test]
fn a_row_of_weight_zero_starts_no_period_and_closes_none() {
    let mut m = HalfSpaceTrees::new(cfg_with(Some(10.0), None)).unwrap();
    for i in 0..3 {
        m.stamp_next(Stamp::Ns(i * P_NS));
        m.step(&row(i as usize), &[], 1.0, 0.0);
    }
    assert!(m.clock.as_ref().unwrap().start.is_none());
    assert!(m.warming() && m.l.iter().all(|&v| v == 0.0));
    m.stamp_next(Stamp::Ns(3 * P_NS));
    m.step(&row(4), &[], 1.0, 1.0);
    let held = m.clone();
    // Far past the period, a weightless row swaps nothing.
    m.stamp_next(Stamp::Ns(40 * P_NS));
    m.step(&row(5), &[], 37.0, 0.0);
    assert_eq!(m.l, held.l);
    assert_eq!(m.r, held.r);
    assert_eq!(m.clock.as_ref().unwrap().start, Some(Stamp::Ns(3 * P_NS)));
}

#[test]
fn a_state_saved_inside_a_period_goes_on_to_the_bit() {
    let rows = irregular();
    let mut m = HalfSpaceTrees::new(cfg_with(Some(10.0), None)).unwrap();
    let mut copies = Vec::new();
    for (i, &(t, w)) in rows.iter().enumerate() {
        if i % 9 == 4 {
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let c = HalfSpaceTrees::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            assert_eq!(c.last_stamp(), m.last_stamp());
            copies.push(c);
        }
        m.stamp_next(Stamp::Ns(t));
        let s = m.step(&row(i), &[], 1.0, w);
        for c in copies.iter_mut() {
            c.stamp_next(Stamp::Ns(t));
            let u = c.step(&row(i), &[], 1.0, w);
            same(s.pred[0], u.pred[0], &format!("row {i}"));
            same(s.n_eff, u.n_eff, &format!("row {i} n_eff"));
        }
    }
    assert!(copies.len() > 3);
}

#[test]
fn the_clock_form_writes_its_keys_and_the_rows_form_writes_none() {
    let mut a = HalfSpaceTrees::new(cfg_with(None, Some(8))).unwrap();
    let mut b = HalfSpaceTrees::new(cfg_with(Some(8.0), None)).unwrap();
    for i in 0..20 {
        a.step(&row(i), &[], 1.0, 1.0);
        b.stamp_next(Stamp::Ns(i as i128 * P_NS));
        b.step(&row(i), &[], 1.0, 1.0);
    }
    let has = |m: &HalfSpaceTrees, key: &[u8]| {
        rmp_serde::to_vec_named(&m.state())
            .unwrap()
            .windows(key.len())
            .any(|w| w == key)
    };
    assert!(!has(&a, b"window_clock") && !has(&a, b"clock") && !has(&a, b"start"));
    assert!(has(&b, b"window_clock") && has(&b, b"clock") && has(&b, b"start"));
}

#[test]
fn the_period_is_refused_where_it_is_not_a_span_or_beside_the_rows_form() {
    let msg = |c: HalfSpaceTreesCfg| c.validate().unwrap_err();
    assert!(msg(cfg_with(Some(5.0), Some(5))).contains("not both"));
    assert!(msg(cfg_with(None, None)).contains("neither window_rows nor window_size"));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            msg(cfg_with(Some(bad), None)).contains("window_size must be finite and above 0"),
            "{bad}"
        );
    }
    assert!(cfg_with(Some(0.5), None).validate().is_ok());
}

#[test]
fn a_clock_state_that_does_not_match_its_setting_is_refused() {
    let mut m = HalfSpaceTrees::new(cfg_with(Some(8.0), None)).unwrap();
    m.stamp_next(Stamp::Ns(P_NS));
    m.step(&row(1), &[], 1.0, 1.0);
    let mut bad = m.clone();
    bad.clock = None;
    assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.counter = 1;
    assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
    let mut bad = HalfSpaceTrees::new(cfg_with(None, Some(8))).unwrap();
    bad.clock = Some(SwapClock::default());
    assert!(HalfSpaceTrees::restore(&bad.state()).is_err());
}

#[test]
fn learned_limits_row_clock_matches_window_rows_and_predict_at_boundary_to_the_bit() {
    // From rows that identify the learned box's marks (19 of equal weight;
    // these weigh 2 every fourth row, Kish's size 21.4 at 24): a shorter
    // clock period holds open until they do (the next test).
    for w in [24usize, 32, 40] {
        let mut rows_form = HalfSpaceTrees::new(HalfSpaceTreesCfg {
            limits: vec![None, None],
            ..cfg_with(None, Some(w))
        })
        .unwrap();
        let mut clock_form = HalfSpaceTrees::new(HalfSpaceTreesCfg {
            limits: vec![None, None],
            ..cfg_with(Some(w as f64), None)
        })
        .unwrap();
        for i in 0..60 {
            let x = [row(i)[0] * 100.0 - 40.0, row(i)[1] * 0.01 + 5.0];
            let wt = if i % 4 == 0 { 2.0 } else { 1.0 };
            let stamp = Stamp::Raw((i + 1) as f64, 0.0);
            if i == w / 2 {
                let bytes = rmp_serde::to_vec_named(&clock_form.state()).unwrap();
                clock_form =
                    HalfSpaceTrees::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            }
            // Read-only predict_at and weight-0 step on the exact boundary closing period 0
            // must match the positive-weight step to the bit.
            let pre = clock_form.predict_at(&x, 1.0, stamp).pred[0];
            let want = rows_form.step(&x, &[], 1.0, wt);
            clock_form.stamp_next_on_rows(stamp);
            let got = clock_form.step(&x, &[], 1.0, wt);
            same(pre, got.pred[0], &format!("w={w} row={i} predict_at"));
            same(want.pred[0], got.pred[0], &format!("w={w} row={i}"));
            same(want.n_eff, got.n_eff, &format!("w={w} row={i} n_eff"));
        }
    }
}

/// The first clock period under learned limits stays open until its rows
/// identify both marks the box is read from, whatever the clock: two rows
/// a period apart do not close it, and the box is read from the rows that
/// do. The rows form closes at the `window_rows` it was given.
#[test]
fn a_thin_first_period_waits_for_the_box_marks() {
    let learned = |clock: Option<f64>, rows: Option<usize>| {
        HalfSpaceTrees::new(HalfSpaceTreesCfg {
            limits: vec![None, None],
            ..cfg_with(clock, rows)
        })
        .unwrap()
    };
    let mut m = learned(Some(10.0), None);
    m.stamp_next(Stamp::Raw(0.0, 0.0));
    m.step(&row(0), &[], 1.0, 1.0);
    // The second row is 40 periods on: the period is past its span.
    m.stamp_next(Stamp::Raw(400.0, 0.0));
    let s = m.step(&row(1), &[], 400.0, 1.0);
    assert!(m.warming(), "two rows identify no 5% mark");
    assert!(s.pred[0].is_nan());
    let mut t = 400.0;
    let mut closed_at = None;
    for i in 2..60 {
        t += 1.0;
        m.stamp_next(Stamp::Raw(t, 0.0));
        m.step(&row(i), &[], 1.0, 1.0);
        if !m.warming() {
            closed_at = Some(i);
            break;
        }
    }
    // 19 rows of equal weight identify the 5% and 95% marks; the 20th row
    // finds the period closed.
    assert_eq!(closed_at, Some(19));
    assert!(crate::level_identified(0.05, 19.0) && !crate::level_identified(0.05, 18.0));
    // Uneven weights: Kish's size, not the count, is what identifies.
    let mut m = learned(Some(10.0), None);
    let mut t = 0.0;
    let mut opened = None;
    for i in 0..400 {
        m.stamp_next(Stamp::Raw(t, 0.0));
        // One row a hundred times the rest: Kish's size of the first k rows
        // is (100 + k - 1)² / (10⁴ + k - 1), under 19 until the 345th, each
        // row two periods after the last.
        m.step(&row(i), &[], 1.0, if i == 0 { 100.0 } else { 1.0 });
        t += 20.0;
        let k = (i + 1) as f64;
        let kish = (99.0 + k).powi(2) / (9999.0 + k);
        if kish < 19.0 {
            assert!(m.warming(), "row {i}: Kish's size {kish}");
        } else if opened.is_none() {
            opened = Some(i);
        }
    }
    assert!(!m.warming());
    assert_eq!(opened, Some(344));
    // The rows form closes at its count, the clock form on the row after
    // 19 rows.
    let mut rows_form = learned(None, Some(2));
    let mut clock_form = learned(Some(2.0), None);
    for i in 0..40 {
        rows_form.step(&row(i), &[], 1.0, 1.0);
        clock_form.stamp_next_on_rows(Stamp::Raw((i + 1) as f64, 0.0));
        clock_form.step(&row(i), &[], 1.0, 1.0);
        assert_eq!(rows_form.warming(), i < 1, "row {i}");
        assert_eq!(clock_form.warming(), i < 19, "row {i}");
    }
}

/// The box a thin first period learns, against the true quantiles: standard
/// normal rows, the first two a period apart, then a row a unit. Each
/// feature's 5% and 95% marks (read back from the box, whose centre is their
/// midpoint and whose half-width is 1.7 times their spread) lie within four
/// standard errors of `Φ⁻¹(0.05)` and `Φ⁻¹(0.95)` at the rows the box was
/// read from, `√(p(1-p)/n) / φ(z)`, and those rows identify the marks. A
/// box frozen from the first two rows, as the period's span alone closed
/// it, is read from rows that identify neither.
#[test]
fn a_thin_first_periods_box_is_read_from_rows_that_identify_its_marks() {
    // Φ⁻¹(0.95) and φ there, to the double (scipy.stats.norm.ppf / .pdf).
    const Z95: f64 = 1.644_853_626_951_472_2;
    const PHI95: f64 = 0.103_135_640_375_371_28;
    let mut worst: f64 = 0.0;
    for seed in 0..20u64 {
        let mut m = HalfSpaceTrees::new(HalfSpaceTreesCfg {
            limits: vec![None, None],
            ..cfg_with(Some(250.0), None)
        })
        .unwrap();
        let mut word = 0x9E37_79B9_7F4A_7C15u64 ^ (seed << 32);
        let mut draw = || {
            word = word.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = word;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            crate::philox::normal(z ^ (z >> 31))
        };
        let stamps = [0.0, 100.0]
            .into_iter()
            .chain((0..400).map(|i| 250.0 + f64::from(i)));
        let mut last = 0.0;
        let mut rows_read = None;
        for t in stamps {
            let x = [draw(), draw()];
            let learned = m.w_sum;
            m.stamp_next(Stamp::Raw(t, 0.0));
            m.step(&x, &[], t - last, 1.0);
            last = t;
            if !m.warming() {
                rows_read = Some(learned);
                break;
            }
        }
        let n = rows_read.expect("the first period closes");
        assert!(crate::level_identified(0.05, n), "seed {seed}: {n} rows");
        let se = (0.05f64 * 0.95 / n).sqrt() / PHI95;
        for &(a, b) in m.learned_limits.as_ref().unwrap() {
            let (centre, spread) = (0.5 * (a + b), (b - a) / 3.4);
            for (mark, truth) in [(centre - spread / 2.0, -Z95), (centre + spread / 2.0, Z95)] {
                let z = (mark - truth) / se;
                worst = worst.max(z.abs());
                assert!(
                    z.abs() <= 4.0,
                    "seed {seed}: mark {mark} against {truth}, {z} SE at {n} rows"
                );
            }
        }
    }
    assert!(worst > 0.5, "the marks are estimates: {worst}");
}

/// Rule 8 on the clock form: a row's `n_eff`, and the floor `min_weight`
/// holds it to, are the weight of the period it is scored against, counted
/// here from the stamps alone. The stream: 600 rows a unit apart, one row
/// at 760 (it closes the period begun at 500), one at 1020 (it closes a
/// period holding the row at 760 alone), then dense rows, each scored
/// against that one row until 1270. `n_eff` read the weight of every row
/// since the start (602 and up), and `min_weight = 20` withheld none of
/// them.
#[test]
fn n_eff_and_min_weight_read_the_reference_periods_weight() {
    let mut t: Vec<f64> = (0..600).map(f64::from).collect();
    t.extend([760.0, 1020.0]);
    t.extend((0..300).map(|i| 1021.0 + f64::from(i)));
    let span = 250.0;
    // The periods by the stamps: a learned row opens one where it finds the
    // last at least `span` old.
    let mut periods: Vec<usize> = Vec::new();
    let mut start: Option<f64> = None;
    let mut want = Vec::new();
    for &ti in &t {
        if start.is_none_or(|s| ti - s >= span) {
            start = Some(ti);
            periods.push(0);
        }
        let p = periods.len() - 1;
        // The reference is the period before; in the first, the rows so far.
        want.push(if p == 0 {
            periods[0] as f64
        } else {
            periods[p - 1] as f64
        });
        periods[p] += 1;
    }
    for min_weight in [0.0, 20.0] {
        let mut m = HalfSpaceTrees::new(HalfSpaceTreesCfg {
            min_weight,
            ..cfg_with(Some(span), None)
        })
        .unwrap();
        let mut last = 0.0;
        let mut thin = 0;
        for (i, &ti) in t.iter().enumerate() {
            m.stamp_next(Stamp::Raw(ti, 0.0));
            let before = m.predict_at(&row(i), ti - last, Stamp::Raw(ti, 0.0));
            let s = m.step(&row(i), &[], ti - last, 1.0);
            last = ti;
            assert_eq!(s.n_eff, want[i], "row {i} at {ti}");
            assert_eq!(
                before.n_eff, want[i],
                "row {i} at {ti}: the read before the step"
            );
            let first = i < 250;
            let withheld = first || want[i] < min_weight;
            assert_eq!(
                s.pred[0].is_nan(),
                withheld,
                "row {i} at {ti}, floor {min_weight}"
            );
            if !first && want[i] == 1.0 {
                thin += 1;
            }
            // Between rows the accessor reads the reference's weight.
            if !m.warming() {
                assert_eq!(m.n_eff(), m.r[0], "row {i}");
            }
        }
        // The row at 1020, which closes the period, and the 249 after it.
        assert_eq!(thin, 250, "the rows scored against the one row at 760");
    }
}
