//! A Lomb-Scargle `detrend` target whose spread the guard cannot see (PLAN
//! 798): one value, or a spread its sums of squares lost? The linear sums
//! `X_k` and `B` answer where `S` cannot, and under a window of a block a
//! row the blocks hold each row to an ulp. Each read is held to the
//! definition over the rows (`ls_longhand`, faer's LU in `crate::oracle`),
//! fed the rows less their first value, which the power under `detrend`
//! does not see.

use super::level_tests::{close, close_to, definition, jump, ls};
use super::tests::{lcg, normal};
use super::*;

/// A windowed Lomb-Scargle with `detrend` whose blocks close every `every`
/// rows.
fn ls_every(freqs: &[f64], h: f64, width: f64, every: usize) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(width),
        max_rows_between_snapshots: Some(every),
        ..super::tests::cfg(freqs.to_vec(), Decay::Halflife(h))
    })
    .unwrap()
}

fn step_of(i: usize) -> f64 {
    if i == 0 { 0.0 } else { 1.0 }
}

/// Target 0's own weight, the rows its read is of.
fn own_weight(m: &Spectral) -> f64 {
    let mut a = Vec::new();
    assert!(m.target_n_eff_into(&mut a));
    a[0]
}

/// A window of 15 rows (half-life 10) that jumps from about 0 to a level
/// at row 40, a block a row. Once the rows before the jump leave it, the
/// window holds rows at the level whose spread is past what `S − B²/A`
/// keeps from `5e6` on (`1/√(8 ε n)` at 14 rows). The blocks each hold one
/// row to an ulp, so the window is rebuilt about its mean where they
/// leave, at any level: every read from the first full window is the
/// definition, the read at the cut included, none is withheld, and the
/// anchor moves once. Before: at `5e6` three null reads and a restart,
/// from `1e8` the window set to rows of one value (25 times the
/// definition), and from `1e15` every read null to the end of the stream.
#[test]
fn a_window_that_jumps_past_the_sums_is_the_definition() {
    let (n, at, width, h) = (110, 40, 15.0, 10.0);
    let freqs = [0.2, 0.45];
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    for level in [1e6, 5e6, 1e8, 1e11, 1e14, 1e15, 3e15] {
        let x = jump(n, at, level, 7);
        let mut m = ls(&freqs, h, Some(width));
        let (mut moves, mut anchor) = (0, 0.0);
        for i in 0..n {
            let read = m.step(&[], &[Some(x[i])], step_of(i), 1.0);
            let r = anchor_of(&m.anchors, 0);
            if r != anchor {
                (moves, anchor) = (moves + 1, r);
            }
            if i < 16 {
                continue;
            }
            let what = format!("level {level:e}, the read at row {i}");
            assert!(
                read.pred.iter().all(|p| p.is_finite()),
                "{what}: {:?}",
                read.pred
            );
            let r = i - 14..i;
            let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
            close(&read.pred, &want, &what);
            let r = i - 14..i + 1;
            let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
            close(
                &m.powers()[0],
                &want,
                &format!("level {level:e}, after row {i}"),
            );
        }
        assert_eq!(moves, 1, "level {level:e}");
    }
}

/// The same at `1e9` with weights from 0.5 to 1.5, a null target every
/// fifth row and a weight of 0 every seventh: the blocks of those rows
/// hold nothing of the target, and a block's value `b/a` is its row's
/// within the rounding of `w x`, about `ε L/σ` of the spread. Every read is
/// the definition over the rows that count, within `1e-6`; before, the
/// window was set to rows of one value, 1.7 off.
#[test]
fn a_jump_with_weights_nulls_and_zero_weights_is_the_definition() {
    let (n, at, width, h) = (110, 40, 15.0, 10.0);
    let freqs = [0.2, 0.45];
    let x = jump(n, at, 1e9, 9);
    let mut s = 5u64;
    let w: Vec<f64> = (0..n)
        .map(|i| if i % 7 == 3 { 0.0 } else { 0.5 + lcg(&mut s) })
        .collect();
    let y: Vec<Option<f64>> = (0..n).map(|i| (i % 5 != 1).then_some(x[i])).collect();
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut m = ls(&freqs, h, Some(width));
    for i in 0..n {
        let read = m.step(&[], &[y[i]], step_of(i), w[i]);
        if i < 16 {
            continue;
        }
        let rows: Vec<usize> = (i - 14..i)
            .filter(|&j| y[j].is_some() && w[j] > 0.0)
            .collect();
        let pick = |v: &[f64]| rows.iter().map(|&j| v[j]).collect::<Vec<f64>>();
        let want = definition(&freqs, &pick(&x), &pick(&tau), &pick(&w), h);
        assert!(read.pred.iter().all(|p| p.is_finite()), "row {i}");
        close_to(&read.pred, &want, 1e-6, &format!("the read at row {i}"));
    }
}

/// Blocks of 2 and of 4 rows hold their rows' spread only in their own
/// `Σ a x²`, so no rebuild is exact: a window of them that jumps to `1e8`
/// restarts the target where the sums certify a spread they cannot give
/// (a block's mean off the window's, or `X_k − m U_k` past its rounding),
/// as a break does. Its own weight is then the restart's row's; it is
/// withheld until three rows identify the fit, and from then it is the
/// definition over the rows since the restart that the window still
/// holds, the window's own once the rows before it have left. Before, the
/// window was set to rows of one value, 58 and 84 times the definition.
/// (A window of a block a row that jumps to `5e6` no longer restarts:
/// [`a_window_that_jumps_past_the_sums_is_the_definition`].)
#[test]
fn a_window_of_several_rows_a_block_restarts_past_the_sums() {
    let (n, at, width, h) = (110, 40, 15.0, 10.0);
    let freqs = [0.2, 0.45];
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    for every in [2, 4] {
        let x = jump(n, at, 1e8, 7);
        let mut m = ls_every(&freqs, h, width, every);
        // The first row of the oldest block the window holds at row i's
        // stamp: blocks begin every `every` rows from row 0.
        let lo = |i: usize| {
            (0..i)
                .find(|&j| tau[i] - tau[j / every * every] < width)
                .unwrap_or(i)
        };
        let mut restart: Option<usize> = None;
        let mut nulls_before = 0;
        for i in 0..n {
            let read = m.step(&[], &[Some(x[i])], step_of(i), 1.0);
            let what = format!("every {every}, the read at row {i}");
            match restart {
                None if i >= 16 => {
                    if read.pred.iter().any(|p| p.is_nan()) {
                        nulls_before += 1;
                    } else {
                        let r = lo(i)..i;
                        let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
                        close(&read.pred, &want, &what);
                    }
                }
                Some(r0) if i < r0 + 3 => {
                    assert!(
                        read.pred.iter().all(|p| p.is_nan()),
                        "{what}: {:?}",
                        read.pred
                    );
                }
                Some(r0) => {
                    let r = r0.max(lo(i))..i;
                    let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
                    close(&read.pred, &want, &what);
                }
                None => {}
            }
            if restart.is_none() && i > at && !m.anchors.is_empty() {
                // The restart's row alone: its weight, exactly.
                assert_eq!(own_weight(&m), 1.0, "every {every}, row {i}");
                restart = Some(i);
            }
        }
        let r0 = restart.expect("a restart");
        assert!(r0 > at && r0 < at + 20, "every {every}: {r0}");
        assert!(nulls_before <= 1, "every {every}: {nulls_before}");
        assert!((m.anchors[0] - 1e8).abs() < 10.0, "{:?}", m.anchors);
    }
}

/// Without a window: a state whose sums at a level are raw, about an
/// anchor of 0, as a state saved before the anchor was kept holds them
/// (60 rows at `3e7` or `1e10` with a spread of about 2, written here by
/// the recursion, and its count of roundings as it loads). Their `S − B²/A` has lost the spread to its rounding,
/// but `X_k − m U_k`, linear in the rows, holds it past its own: the
/// target restarts at the next row that departs, not set to rows of one
/// value, and from three rows on it is the definition over the rows since
/// the restart. Before, the sums were flattened: 120 times the definition
/// over every row at first, 1.4 times four half-lives on.
#[test]
fn raw_sums_at_a_level_restart_where_the_linear_sums_see_a_spread() {
    let (n0, n, h) = (60, 100, 10.0);
    let freqs = [0.2, 0.45];
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    for level in [3e7, 1e10] {
        let mut s = 3u64;
        let x: Vec<f64> = (0..n)
            .map(|i| level + 2.0 * (std::f64::consts::TAU * 0.2 * i as f64).sin() + normal(&mut s))
            .collect();
        let mut m = ls(&freqs, h, None);
        // The platform's run-time `exp2`, as the model's (`black_box`).
        let lam = std::hint::black_box(Decay::Halflife(h)).factor(1.0);
        let raw = &mut m.sums[0];
        let rot: Vec<[f64; 2]> = freqs
            .iter()
            .map(|f| rotation(std::f64::consts::TAU * f))
            .collect();
        for (i, &v) in x[..n0].iter().enumerate() {
            let l = if i == 0 { 1.0 } else { lam };
            for (k, &[c, si]) in rot.iter().enumerate() {
                let [c, si] = if i == 0 { [1.0, 0.0] } else { [c, si] };
                let [xr, xi] = raw.x[k];
                raw.x[k] = [l * (c * xr - si * xi) + v, l * (c * xi + si * xr)];
                let [ur, ui] = raw.u[k];
                raw.u[k] = [l * (c * ur - si * ui) + 1.0, l * (c * ui + si * ur)];
                let (c2, s2) = (c * c - si * si, 2.0 * c * si);
                let [vr, vi] = raw.v[k];
                raw.v[k] = [l * (c2 * vr - s2 * vi) + 1.0, l * (c2 * vi + s2 * vr)];
            }
            raw.s = l * raw.s + v * v;
            raw.a = l * raw.a + 1.0;
            raw.b = l * raw.b + v;
            raw.q = l * l * raw.q + 1.0;
            m.w_sum = l * m.w_sum + 1.0;
        }
        // Such a state has no count of its roundings either: it takes
        // Kish's rows, as it loads.
        m.counts.clear();
        m.load_counts().unwrap();
        let mut restart = None;
        for i in n0..n {
            let read = m.step(&[], &[Some(x[i])], 1.0, 1.0);
            let what = format!("level {level:e}, the read at row {i}");
            if restart.is_none() && !m.anchors.is_empty() {
                assert_eq!(own_weight(&m), 1.0, "{what}");
                restart = Some(i);
            }
            let Some(r0) = restart else {
                assert!(read.pred.iter().all(|p| p.is_nan()), "{what}");
                continue;
            };
            if i < r0 + 3 {
                assert!(
                    read.pred.iter().all(|p| p.is_nan()),
                    "{what}: {:?}",
                    read.pred
                );
                continue;
            }
            let r = r0..i;
            let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
            close(&read.pred, &want, &what);
        }
        let r0 = restart.expect("a restart");
        assert!(r0 < n0 + 2, "level {level:e}: {r0}");
    }
}

/// A spread that no listed frequency sees: an alternation of ±1 read at a
/// quarter of the sampling rate, after a jump to `1e8`, a window of 16
/// rows a block each and no decay. `X_k − m U_k` at 0.25 is about the
/// noise's, but the blocks see the rows apart, so the window is rebuilt
/// about its mean and each read is the definition; before, it was set to
/// rows of one value, 3.3e-2 off a definition of 1.1e-2.
#[test]
fn the_blocks_see_a_spread_no_frequency_does() {
    let (n, at, width) = (90, 40, 16.0);
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let base = if i < at { 0.0 } else { 1e8 };
            base + if i % 2 == 1 { 1.0 } else { -1.0 }
        })
        .collect();
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    let mut m = ls(&[0.25], f64::INFINITY, Some(width));
    for i in 0..n {
        let read = m.step(&[], &[Some(x[i])], step_of(i), 1.0);
        if i < 60 {
            continue;
        }
        let r = i - 15..i;
        let want = definition(
            &[0.25],
            &x[r.clone()],
            &tau[r.clone()],
            &ones[r],
            f64::INFINITY,
        );
        assert!(
            (read.pred[0] - want[0]).abs() <= 1e-12,
            "row {i}: {} vs {}",
            read.pred[0],
            want[0]
        );
    }
}

/// A series of one value at `π·1e6` (not a dyadic number, so its sums
/// round) with one row of weight `1e4` among weights of 1, under a window
/// of 60 rows a block each, with and without decay. The definition has no
/// spread, so every read is null. Kish's rows, near 1 after the heavy row,
/// undercount the roundings `B/A` takes from the rows after it, so the
/// value again read as a departure: the window was set to its mean, off
/// the value by that rounding, and the next rows of the value stood a
/// step from it, a spread, and a power (48 and 26 of 60 such series).
/// The blocks hold the value to an ulp, so the value again is tested
/// against them.
#[test]
fn a_constant_with_one_heavy_row_reads_no_power_under_a_window() {
    for h in [f64::INFINITY, 10.0] {
        for c in [std::f64::consts::PI * 1e6, 0.1, 1.0 / 3.0, 7.3, 1e3 / 7.0] {
            let mut m = ls(&[0.2, 0.45], h, Some(60.0));
            for i in 0..260 {
                let w = if i == 100 { 1e4 } else { 1.0 };
                let read = m.step(&[], &[Some(c)], step_of(i), w);
                assert!(
                    read.pred.iter().all(|p| p.is_nan()),
                    "h {h}, c {c}, row {i}: {:?}",
                    read.pred
                );
            }
        }
    }
}

/// Rows of one value, then a row that departs, at a level and at weights
/// of one size: the history is set to rows that each held the value,
/// exactly as before (no restart, no rebuild, the shared and the target's
/// weight kept): the anchor at the rows' mean, within their rounding of
/// the value, `X`, `B` and `S` 0 in every sum but the departing row's.
/// Without a window and under windows of a block a row and of three rows
/// a block, with and without decay.
#[test]
fn rows_of_one_value_then_a_departure_are_flattened_as_before() {
    let mut seed = 17u64;
    for c in [std::f64::consts::PI * 1e6, -3.7e9 / 7.0, 1e12 + 0.25] {
        for uniform in [false, true] {
            for h in [f64::INFINITY, 10.0] {
                for run in [2, 30, 200] {
                    for (window, every) in
                        [(None, 1), (Some(15.0), 1), (Some(60.0), 1), (Some(60.0), 3)]
                    {
                        let mut m = match window {
                            None => ls(&[0.2, 0.45], h, None),
                            Some(wd) => ls_every(&[0.2, 0.45], h, wd, every),
                        };
                        let mut d = 0.0;
                        for i in 0..run {
                            let w = if uniform { 0.5 + lcg(&mut seed) } else { 1.0 };
                            d = if i == 0 {
                                0.0
                            } else {
                                0.2 + 1.6 * lcg(&mut seed)
                            };
                            m.step(&[], &[Some(c)], d, w);
                        }
                        let what = format!(
                            "c {c}, uniform {uniform}, h {h}, run {run}, {window:?}/{every}"
                        );
                        assert!(m.anchors.is_empty() || m.anchors[0] == 0.0, "{what}");
                        let before = own_weight(&m);
                        let v = c + 2.5;
                        let lam = m.cfg.decay.factor(d);
                        m.step(&[], &[Some(v)], d, 1.0);
                        let r = anchor_of(&m.anchors, 0);
                        assert!(
                            r != 0.0 && (r - c).abs() <= 64.0 * f64::EPSILON * c.abs() * run as f64,
                            "{what}: {r}"
                        );
                        // The weights kept: no restart.
                        let after = own_weight(&m);
                        if window.is_none() {
                            assert!(
                                (after - (lam * before + 1.0)).abs() <= 1e-9 * after,
                                "{what}: {after} vs {before}"
                            );
                        } else {
                            assert!(after > 1.4, "{what}: {after} vs {before}");
                        }
                        let dev = v - r;
                        match m.win.as_ref() {
                            None => {
                                let s = &m.sums[0];
                                assert_eq!(s.b, dev, "{what}");
                                assert_eq!(s.s, dev * dev, "{what}");
                                for xk in &s.x {
                                    assert_eq!(*xk, [dev, 0.0], "{what}");
                                }
                            }
                            Some(win) => {
                                let open = win.blocks.back().unwrap();
                                for b in win.blocks.iter().take(win.blocks.len() - 1) {
                                    assert_eq!(b.sums[0].b, 0.0, "{what}");
                                }
                                assert_eq!(win.total[0].b, 0.0, "{what}");
                                assert_eq!(open.sums[0].b, dev, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A restart reads the rows since it, as a break does, and every floor is
/// held to them: with `min_weight = 5`, the target restarted under a
/// window of 2 rows a block at `1e8` is withheld until its own weight, the
/// rows since the restart, reaches 5, while the shared weight is the
/// window's.
#[test]
fn after_a_restart_the_floor_binds_on_the_rows_since() {
    let (n, at, width, h) = (110, 40, 15.0, 10.0);
    let x = jump(n, at, 1e8, 7);
    let mut m = Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(width),
        max_rows_between_snapshots: Some(2),
        min_weight: 5.0,
        ..super::tests::cfg(vec![0.2, 0.45], Decay::Halflife(h))
    })
    .unwrap();
    let mut restart = None;
    for (i, &v) in x.iter().enumerate() {
        let own = own_weight(&m);
        let read = m.step(&[], &[Some(v)], step_of(i), 1.0);
        if let Some(r0) = restart.filter(|r0| i < r0 + 10) {
            let since: f64 = (r0..i)
                .map(|j| Decay::Halflife(h).factor((i - 1 - j) as f64))
                .sum();
            assert!(
                (own - since).abs() <= 1e-12 * since,
                "row {i}: {own} vs {since}"
            );
            assert!(
                read.n_eff > own + 1.0,
                "row {i}: the window's weight {}",
                read.n_eff
            );
            assert_eq!(
                read.pred.iter().all(|p| p.is_nan()),
                own < 5.0,
                "row {i}: {own}"
            );
        }
        if restart.is_none() && i > at && !m.anchors.is_empty() {
            restart = Some(i);
        }
    }
    assert!(restart.is_some());
}

/// The read a `predict` makes at the row's stamp is the step's own read
/// to the bit, at the cut where the window is rebuilt and on every row
/// around it; and a model saved and restored at any row goes on to the
/// same bytes.
#[test]
fn the_rebuild_is_the_same_read_by_predict_and_across_a_save() {
    let (n, at, width, h) = (90, 40, 15.0, 10.0);
    let x = jump(n, at, 1e11, 7);
    let mut whole = ls(&[0.2, 0.45], h, Some(width));
    let mut cut = ls(&[0.2, 0.45], h, Some(width));
    for (i, &v) in x.iter().enumerate() {
        let p = whole.predict(&[], step_of(i));
        let read = whole.step(&[], &[Some(v)], step_of(i), 1.0);
        assert_eq!(
            p.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            read.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "row {i}"
        );
        if (50..60).contains(&i) {
            cut = Spectral::restore(&cut.state()).unwrap();
        }
        cut.step(&[], &[Some(v)], step_of(i), 1.0);
        assert_eq!(
            rmp_serde::to_vec_named(&whole.state()).unwrap(),
            rmp_serde::to_vec_named(&cut.state()).unwrap(),
            "row {i}"
        );
    }
    assert!(!whole.anchors.is_empty());
}

/// Rows of one value about an anchor of 0 hold `X_k = m U_k` but for the
/// sums' rounding: over 3,000 rows at uniform weights on an uneven clock,
/// under four half-lives and none, `max_k |X_k − m U_k|` stays within
/// `4 ε n |m| A` (`n` Kish's rows) on every row, a quarter of the bound a
/// spread is certified past, [`LINEAR`]. Measured 1.1 at most.
#[test]
#[ignore = "extended: 3,000 rows, four values, five half-lives"]
fn the_linear_sums_of_one_value_keep_within_a_quarter_of_their_bound() {
    let freqs = [0.013, 0.05, 0.2, 0.31, 0.45];
    for c in [
        std::f64::consts::PI * 1e6,
        -3.7e9 / 7.0,
        0.1,
        123_456_789.123,
    ] {
        for h in [f64::INFINITY, 5.0, 50.0, 2000.0, 10.0] {
            let mut m = ls(&freqs, h, None);
            let mut s = 101u64;
            let mut worst = 0.0f64;
            for i in 0..3000 {
                let w = 0.5 + lcg(&mut s);
                let d = if i == 0 { 0.0 } else { 0.2 + 1.6 * lcg(&mut s) };
                m.step(&[], &[Some(c)], d, w);
                let t = &m.sums[0];
                let (mm, n) = (t.b / t.a, t.a * t.a / t.q);
                let most =
                    t.x.iter()
                        .zip(&t.u)
                        .map(|(x, u)| libm::hypot(x[0] - mm * u[0], x[1] - mm * u[1]))
                        .fold(0.0, f64::max);
                worst = worst.max(most / (f64::EPSILON * n * mm.abs() * t.a));
            }
            assert!(m.anchors.is_empty(), "c {c}, h {h}");
            assert!(worst <= 4.0, "c {c}, h {h}: {worst}");
        }
    }
}

/// Blocks' values of one row each: a value `c` at weights 0.3, 0.7 and
/// 1.9 reads `fl(w c)/w`, within `2ε` of `c`, and the three are not apart;
/// values `4ε` apart are not, `5ε` apart are (the edge is [`APART`]` ε`
/// of the largest). None, or one, are never apart.
#[test]
fn values_of_one_row_each_are_apart_only_past_four_ulps() {
    for c in [std::f64::consts::PI * 1e6, -3.7e9 / 7.0, 0.1, 1e15 + 0.125] {
        let held = [0.3, 0.7, 1.9].map(|w: f64| (w * c) / w);
        assert!(!values_apart(held.into_iter()), "{c}: {held:?}");
        for v in held {
            assert!(same_value(c, v), "{c}: {v}");
        }
    }
    let e = f64::EPSILON;
    assert!(!values_apart([1.0, 1.0 + 4.0 * e].into_iter()));
    assert!(values_apart([1.0, 1.0 + 5.0 * e].into_iter()));
    assert!(values_apart([-1.0 - 5.0 * e, -1.0].into_iter()));
    assert!(!values_apart(std::iter::empty()));
    assert!(!values_apart([7.0].into_iter()));
    assert!(same_value(1.0 + 4.0 * e, 1.0) && !same_value(1.0 + 5.0 * e, 1.0));
    assert!(same_value(1.0, 1.0 + 4.0 * e) && !same_value(1.0, 1.0 + 5.0 * e));
}

/// Sums of four Kish rows about a mean of `2^20` (`A = Q = 4`, `B = 2^22`,
/// `S = 2^42`, `U = 4`), so the bound [`LINEAR`]` ε n |m| A` is `2^-24`
/// and every term is exact: `X_k = m U_k` plus `δ`. Their count of
/// roundings, `2G/A`, is 4 too at `G = 8`.
fn four_rows(delta: [f64; 2]) -> Sums {
    let mut s = Sums::new(1, true);
    (s.a, s.q, s.b, s.s) = (4.0, 4.0, 4.0 * 2f64.powi(20), 4.0 * 2f64.powi(40));
    s.u[0] = [4.0, 0.0];
    s.v[0] = [4.0, 0.0];
    s.x[0] = [2f64.powi(22) + delta[0], delta[1]];
    s
}

/// The certificate on both sides of its bound, in either part of `X_k`,
/// and what it makes of a departure under the guard without a window:
/// the sums of rows of one value are set to it (a flat), and the same
/// sums with `X_k − m U_k` past the bound restart the target.
#[test]
fn the_linear_sums_certify_a_spread_past_their_bound() {
    let m = 2f64.powi(20);
    let bound = 2f64.powi(-24);
    for (delta, past) in [
        ([0.0, 0.0], false),
        ([bound / 2.0, 0.0], false),
        ([bound, 0.0], false),
        ([2.0 * bound, 0.0], true),
        ([0.0, bound / 2.0], false),
        ([0.0, -2.0 * bound], true),
    ] {
        let s = four_rows(delta);
        assert_eq!(s.x[0][0] - m * s.u[0][0], delta[0]);
        assert_eq!(certifies_spread(&s, m, 4.0, 4.0), past, "{delta:?}");
        // A row one above the mean departs (the guard reads no spread).
        let want = if past {
            Anchor::Restart(m)
        } else {
            Anchor::Flat(m)
        };
        assert_eq!(
            live_move(&s, Some(8.0), m + 1.0, 1.0, 1.0),
            want,
            "{delta:?}"
        );
    }
    // Not a number certifies nothing: the flat, as before.
    let mut s = four_rows([0.0, 0.0]);
    s.x[0] = [f64::NAN, 0.0];
    assert!(!certifies_spread(&s, m, 4.0, 4.0));
    // A history with a spread the guard sees is not asked.
    let mut s = four_rows([1e6, 0.0]);
    s.s += 1e12;
    assert_eq!(live_move(&s, Some(8.0), m + 1.0, 1.0, 1.0), Anchor::Keep);
}
