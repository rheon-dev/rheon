//! The anchor's decisions, `shift_due`, `anchor_move` and `Sums::shift`,
//! held to the formulas of the module docs ("A level") by their own
//! thresholds: each probes a decision on both sides of where the doc's
//! formula puts it, so a changed term moves a decision the test sees.

use super::*;

/// The sums `[a, b, s, q]` of `a` rows that each held `m` (`a` and `m`
/// chosen so every product is exact).
fn one_value(a: f64, m: f64, q: f64) -> [f64; 4] {
    [a, a * m, a * m * m, q]
}

fn flat(got: Anchor) -> Option<f64> {
    match got {
        Anchor::Flat(m) => Some(m),
        _ => None,
    }
}

/// `shift_due` is `Some(mean)` where the spread is under `1/LEVEL` of the
/// raw sum of squares, over `SPREAD` of it or resolved by the sums under
/// it ([`held`]), and the mean is not 0.
#[test]
fn shift_due_asks_for_a_level_with_a_spread() {
    // `a = q = 1`, `b = m = 1000`: `m b = 1e6`, `s = 1e6 + yy`.
    let due = |yy: f64| shift_due([1.0, 1000.0, 1e6 + yy, 1.0], None);
    assert_eq!(due(0.01), Some(1000.0), "1e6 / 0.01 is past LEVEL");
    assert_eq!(due(0.02), None, "1e6 / 0.02 is not");
    // A spread of `1e-12` of the sum is under the guard; one Kish row's
    // rounding, `8 ε 1e6`, is `1.8e-9`, and a tenth of the spread's own
    // standard error `1.4e-7`: resolved.
    assert_eq!(due(1e-6), Some(1000.0), "resolved under the guard");
    // The same at `1e6` Kish rows (`q = 1e-6`): the rounding `1.8e-3`
    // is past the spread, which the sums do not hold.
    assert_eq!(shift_due([1.0, 1000.0, 1e6 + 1e-6, 1e-6], None), None);
    // A spread the guard sees moves them whatever the rounding's bound:
    // `0.01` at `1e6` Kish rows, where `R` is past a tenth of its error.
    assert_eq!(
        shift_due([1.0, 1000.0, 1e6 + 0.01, 1e-6], None),
        Some(1000.0)
    );
    assert_eq!(
        shift_due([1.0, 0.0, 5.0, 1.0], None),
        None,
        "a mean of 0 moves nothing"
    );
    // The same ratio at another `a`, with a mean that is not `b`: `a = 4`,
    // `b = 4000` is the mean 1000 again.
    assert_eq!(
        shift_due([4.0, 4000.0, 4e6 + 0.04, 4.0], None),
        Some(1000.0)
    );
    assert_eq!(shift_due([4.0, 4000.0, 4e6 + 0.08, 4.0], None), None);
    // `s` exactly `LEVEL` times the spread is not past it: with `m = 2^26
    // − 1`, `a = 1`, the spread `yy = 2^26 − 1` and `s = 2^26 yy`, all
    // exact.
    let m = LEVEL - 1.0;
    assert_eq!(shift_due([1.0, m, LEVEL * m, 1.0], None), None);
    // One less in the spread is one `LEVEL` less in its product.
    assert_eq!(shift_due([1.0, m, LEVEL * m - 1.0, 1.0], None), Some(m));
    // No weight, or a weight that is not a number, is no mean.
    assert_eq!(shift_due([0.0, 0.0, 0.0, 0.0], None), None);
    assert_eq!(shift_due([f64::NAN, 1.0, 1.0, 1.0], None), None);
}

/// [`held`]'s two edges, each on both sides, where every term is exact:
/// `S = 2^40`, so the rounding `R = 8 ε n S` is `2^-8` at `n = 2`
/// (`√(2/n) = 1`) and `2^-6` at `n = 8` (`√(2/n) = 1/2`). At or under
/// `R` is one value; past `R` and under ten times it over `√(2/n)` lost;
/// from there a spread.
#[test]
fn held_reads_the_rounding_against_the_spreads_own_error() {
    let s = 2f64.powi(40);
    for (n, r, edge) in [(2.0, 2f64.powi(-8), 10.0), (8.0, 2f64.powi(-6), 20.0)] {
        assert_eq!(8.0 * f64::EPSILON * n * s, r);
        assert_eq!(
            held(r, s, n, n),
            Held::OneValue,
            "n {n}: the rounding itself"
        );
        assert_eq!(held(r * (1.0 + 1e-12), s, n, n), Held::Lost, "n {n}");
        assert_eq!(held(edge * r * (1.0 - 1e-9), s, n, n), Held::Lost, "n {n}");
        assert_eq!(held(edge * r, s, n, n), Held::Spread, "n {n}: the edge");
        assert_eq!(
            held(edge * r * (1.0 + 1e-9), s, n, n),
            Held::Spread,
            "n {n}"
        );
    }
    // `√(2/n)` counts: at `n = 8`, fifteen times `R` is not enough.
    assert_eq!(held(15.0 * 2f64.powi(-6), s, 8.0, 8.0), Held::Lost);
    // A rounding or a spread that is not a number reads as one value.
    assert_eq!(held(f64::NAN, s, 2.0, 2.0), Held::OneValue);
    assert_eq!(held(1.0, s, f64::INFINITY, f64::INFINITY), Held::OneValue);
    assert_eq!(held(1.0, f64::NAN, 2.0, 2.0), Held::OneValue);
}

/// Under the guard, a departure from sums at a level that resolve a
/// spread moves them to their mean, and one from sums that cannot give it
/// restarts the target: two Kish rows about a mean of `2^20`, `S = 2^41 +
/// YY` exact, the guard at `1e-10 S`, about 220, and the rounding `R` at
/// `2^-7`. A spread of 1 is past ten times it (a shift), one of `0.05`
/// between (a restart), one of `2^-8` under it (rows of one value).
#[test]
fn under_the_guard_the_sums_decide_flat_shift_or_restart() {
    let m = 2f64.powi(20);
    let at = |yy: f64| [2.0, 2.0 * m, 2.0 * m * m + yy, 2.0];
    let r = 8.0 * f64::EPSILON * 2.0 * (2.0 * m * m);
    assert_eq!(r, 2f64.powi(-7));
    for (yy, want) in [
        (1.0, Anchor::Shift(m)),
        (0.05, Anchor::Restart(m)),
        (2f64.powi(-8), Anchor::Flat(m)),
    ] {
        let h = at(yy);
        assert!(
            h[2] - m * h[1] <= Spectral::SPREAD * h[2],
            "{yy}: under the guard"
        );
        for shift in [true, false] {
            assert_eq!(anchor_move(h, None, m + 3.0, 1.0, 1.0, shift), want, "{yy}");
        }
        // No departure keeps them, whatever they hold.
        assert_eq!(
            anchor_move(h, None, m, 1.0, 1.0, true),
            Anchor::Keep,
            "{yy}"
        );
    }
}

/// The flat departure's thresholds. `a` rows of `m`, weight `w` after a
/// decay `lam`: it moves the anchor where the departure `d = dev − m` is
/// past the rows' rounding, `8 ε A²/Q |m|`, and the spread it brings,
/// `λA w d² / (λA + w)`, times `LEVEL`, is under the raw sum of squares
/// after it, `λ S + w dev²`.
#[test]
fn a_flat_departure_moves_the_anchor_between_its_two_thresholds() {
    // (a, q, lam, w, m): sums that are exact (`a m²` under 2^53).
    let cases = [
        (5.0, 5.0, 1.0, 1.0, 1e5),
        (3.0, 3.0, 0.5, 3.0, -4096.0),
        (8.0, 4.0, 0.25, 0.5, 20_000.0),
        (6.0, 12.0, 0.75, 2.0, -30_000.0),
        (2.0, 1.0, 1.0, 0.125, 7.0),
    ];
    for (a, q, lam, w, m) in cases {
        let h = one_value(a, m, q);
        let moved = |dev: f64| flat(anchor_move(h, None, dev, lam, w, true));
        // The rounding: nine tenths of it is the value again, eleven tenths not.
        let rounding = 8.0 * f64::EPSILON * (a * a / q) * m.abs();
        for sign in [1.0, -1.0] {
            let near = |f: f64| m + sign * f * rounding;
            // `m` is large against `rounding`, so these are representable
            // as a departure only to a few percent.
            if rounding > 16.0 * f64::EPSILON * m.abs() {
                assert_eq!(moved(near(0.9)), None, "{h:?} below its rounding");
                assert_eq!(moved(near(1.1)), Some(m), "{h:?} past its rounding");
            }
        }
        // The spread: the two roots of `λ S + w (m + d)² = LEVEL k d²`,
        // `k = λA w / (λA + w)`.
        let la = lam * a;
        let k = la * w / (la + w);
        let c = LEVEL * k - w;
        let disc = (w * w * m * m + c * (w * m * m + lam * a * m * m)).sqrt();
        let (hi, lo) = ((w * m + disc) / c, (w * m - disc) / c);
        for root in [hi, lo] {
            for (scale, want) in [(1.0 - 1e-6, true), (1.0 + 1e-6, false)] {
                // Inside the roots (between `lo` and `hi`) is a move.
                let d = root * scale;
                let got = moved(m + d);
                let inside = d > lo && d < hi;
                assert_eq!(inside, want, "{h:?} root {root}");
                assert_eq!(got.is_some(), want, "{h:?}, d = {d}, root {root}");
                if want {
                    assert_eq!(got, Some(m));
                }
            }
        }
    }
}

/// A departure of exactly the rounding is not past it: `m = 1024`, four
/// rows (`A²/Q = 4`) make the rounding `2^-37`, and `1024 + 2^-37` is
/// exact.
#[test]
fn a_departure_of_exactly_the_rounding_is_the_value_again() {
    let h = one_value(4.0, 1024.0, 4.0);
    let rounding = 2f64.powi(-37);
    assert_eq!(8.0 * f64::EPSILON * 4.0 * 1024.0, rounding);
    assert!(matches!(
        anchor_move(h, None, 1024.0 + rounding, 1.0, 1.0, true),
        Anchor::Keep
    ));
    assert_eq!(
        flat(anchor_move(
            h,
            None,
            1024.0 + 2.0 * rounding,
            1.0,
            1.0,
            true
        )),
        Some(1024.0)
    );
    assert_eq!(
        flat(anchor_move(
            h,
            None,
            1024.0 - 2.0 * rounding,
            1.0,
            1.0,
            true
        )),
        Some(1024.0)
    );
}

/// Sums with no weight to speak of keep the anchor, and a spread asks for
/// a shift only where the caller allows it.
#[test]
fn an_empty_history_and_a_spread_keep_or_shift() {
    assert!(matches!(
        anchor_move([0.0, 0.0, 0.0, 0.0], None, 5.0, 1.0, 1.0, true),
        Anchor::Keep
    ));
    assert!(matches!(
        anchor_move([f64::NAN, 1.0, 1.0, 1.0], None, 5.0, 1.0, 1.0, true),
        Anchor::Keep
    ));
    // A spread at a level: `a = 1`, `b = m = 1000`, `yy = 0.01`.
    let h = [1.0, 1000.0, 1e6 + 0.01, 1.0];
    assert_eq!(
        anchor_move(h, None, 1000.0, 1.0, 1.0, true),
        Anchor::Shift(1000.0)
    );
    assert_eq!(anchor_move(h, None, 1000.0, 1.0, 1.0, false), Anchor::Keep);
}

/// Rows `(x, w)` at phases `θ`: the sums a `Sums` holds for them, two
/// frequencies with `V`.
fn sums_of(rows: &[(f64, f64, f64)]) -> Sums {
    let mut s = Sums::new(2, true);
    for &(x, w, th) in rows {
        for k in 0..2 {
            let t = th * (k + 1) as f64;
            let (c, sn) = (t.cos(), t.sin());
            s.x[k][0] += w * x * c;
            s.x[k][1] -= w * x * sn;
            s.u[k][0] += w * c;
            s.u[k][1] -= w * sn;
            s.v[k][0] += w * (2.0 * t).cos();
            s.v[k][1] -= w * (2.0 * t).sin();
        }
        s.a += w;
        s.b += w * x;
        s.q += w * w;
        s.s += w * x * x;
    }
    s
}

/// `Sums::shift(d)` is the sums of the rows less `d`: `X` and `S` and `B`
/// move, and `U`, `V`, `A` and `Q` do not.
#[test]
fn shifting_the_sums_is_the_sums_of_the_shifted_rows() {
    let rows = [
        (12.5, 0.7, 0.3),
        (-3.25, 1.9, 1.1),
        (40.0, 0.4, 2.9),
        (7.75, 2.6, 4.2),
        (21.0, 1.3, 5.5),
    ];
    for d in [7.5, -11.0, 0.125] {
        let mut got = sums_of(&rows);
        got.shift(d);
        let moved: Vec<_> = rows.iter().map(|&(x, w, t)| (x - d, w, t)).collect();
        let want = sums_of(&moved);
        let close = |g: f64, w: f64, what: &str| {
            assert!(
                (g - w).abs() <= 1e-12 * (1.0 + w.abs()),
                "{what} at d = {d}: {g} vs {w}"
            );
        };
        for k in 0..2 {
            for i in 0..2 {
                close(got.x[k][i], want.x[k][i], "x");
                close(got.u[k][i], want.u[k][i], "u");
                close(got.v[k][i], want.v[k][i], "v");
            }
        }
        close(got.a, want.a, "a");
        close(got.b, want.b, "b");
        close(got.q, want.q, "q");
        close(got.s, want.s, "s");
    }
}

/// A block's sums at `[a, b, q, s]`.
fn sums_at([a, b, q, s]: [f64; 4]) -> Sums {
    let mut t = Sums::new(1, true);
    (t.a, t.b, t.q, t.s) = (a, b, q, s);
    t
}

/// Whether a block with sums `gone`, decayed by `g`, left a residue of a
/// window whose closed blocks sum to `total` and whose open block to
/// `open`.
fn leaves(ls: bool, total: [f64; 4], open: [f64; 4], gone: [f64; 4], g: f64) -> bool {
    let m = Spectral::new(SpectralCfg {
        method: if ls {
            SpectralMethod::LombScargle
        } else {
            SpectralMethod::Dft
        },
        window: Some(10.0),
        ..super::tests::cfg(vec![0.1], Decay::Halflife(5.0))
    })
    .unwrap();
    let mut win = m.win.clone().unwrap();
    win.total = vec![sums_at(total)];
    let block = |s: [f64; 4]| Block {
        origin: 0.0,
        last: 0.0,
        stamp: None,
        rows: 1,
        w: 1.0,
        sums: vec![sums_at(s)],
    };
    win.blocks.push_back(block(open));
    Spectral::left_a_residue(&win, &block(gone), g, &m.cfg)
}

/// The residue test is `RESIDUE` times what the window keeps, by `Σ a`,
/// `Σ a²` and, under Lomb-Scargle, `Σ a x²`, each on both sides of its
/// threshold: what the window keeps is the closed blocks' total and the
/// open block, the spread about the mean where it has one.
#[test]
fn a_block_leaves_a_residue_past_the_multiple_of_what_the_window_keeps() {
    let g = 0.5;
    // A tiny block's other sums, which are under every threshold.
    let (total, open) = ([10.0, 0.0, 10.0, 0.0], [1.0, 0.0, 1.0, 0.0]);
    // `Σ a`: the window keeps 11, the sum of the two (their product is 10).
    for (f, want) in [(0.99, false), (1.01, true)] {
        let a = RESIDUE * 11.0 * f / g;
        assert_eq!(leaves(false, total, open, [a, 0.0, 1.0, 0.0], g), want);
    }
    let between = RESIDUE * 10.5 / g;
    assert!(!leaves(false, total, open, [between, 0.0, 1.0, 0.0], g));
    // `Σ a²`: kept 11 again, and the block's is taken by `g²`.
    for (f, want) in [(0.99, false), (1.01, true)] {
        let q = RESIDUE * 11.0 * f / (g * g);
        assert_eq!(leaves(false, total, open, [1.0, 0.0, q, 0.0], g), want);
    }
    let between = RESIDUE * 10.5 / (g * g);
    assert!(!leaves(false, total, open, [1.0, 0.0, between, 0.0], g));
    // Either alone is enough, and a periodogram reads no `Σ a x²`.
    let (a, q) = (RESIDUE * 12.0 / g, RESIDUE * 12.0 / (g * g));
    assert!(leaves(false, total, open, [a, 0.0, 1.0, 0.0], g));
    assert!(leaves(false, total, open, [1.0, 0.0, q, 0.0], g));
    assert!(!leaves(false, total, open, [1.0, 0.0, 1.0, 1e30], g));
    // Lomb-Scargle, a window with a spread: `a = 10`, `b = 100`,
    // `s = 1002`, so the spread is 2 and is what `Σ a x²` is held to.
    let (total, open) = ([9.0, 90.0, 9.0, 902.0], [1.0, 10.0, 1.0, 100.0]);
    for (f, want) in [(0.99, false), (1.01, true)] {
        let s = RESIDUE * 2.0 * f / g;
        assert_eq!(leaves(true, total, open, [1.0, 0.0, 1.0, s], g), want);
    }
    // A spread of 7e-9 on a raw sum of 1000 is under `SPREAD` of it (1e-7),
    // and over `SPREAD / 1000`: no spread, so the sum is the rest.
    let tiny = 2f64.powi(-27);
    let (total, open) = ([9.0, 90.0, 9.0, 900.0], [1.0, 10.0, 1.0, 100.0 + tiny]);
    for (f, want) in [(0.99, false), (1.01, true)] {
        let s = RESIDUE * (1000.0 + tiny) * f / g;
        assert_eq!(leaves(true, total, open, [1.0, 0.0, 1.0, s], g), want);
    }
    // A window of one value has no spread: its `Σ a x²` is the rest.
    let (total, open) = ([9.0, 90.0, 9.0, 900.0], [1.0, 10.0, 1.0, 100.0]);
    for (f, want) in [(0.99, false), (1.01, true)] {
        let s = RESIDUE * 1000.0 * f / g;
        assert_eq!(leaves(true, total, open, [1.0, 0.0, 1.0, s], g), want);
    }
}

/// A block with no weight, or one that is not a number, leaves nothing.
#[test]
fn a_block_without_weight_leaves_no_residue() {
    let (total, open) = ([10.0, 0.0, 10.0, 0.0], [1.0, 0.0, 1.0, 0.0]);
    assert!(!leaves(false, total, open, [f64::NAN, 0.0, 1.0, 0.0], 0.5));
    assert!(!leaves(false, total, open, [0.0, 0.0, 0.0, 0.0], 0.5));
}

/// A saved state names anchors only where the read has them: under
/// Lomb-Scargle with `detrend`, one finite number a target.
#[test]
fn a_state_with_anchors_where_the_read_has_none_is_refused() {
    let build = |method, detrend, anchors: Vec<f64>| {
        let mut m = Spectral::new(SpectralCfg {
            method,
            detrend,
            ..super::tests::cfg(vec![0.1], Decay::Halflife(5.0))
        })
        .unwrap();
        m.anchors = anchors;
        Spectral::restore(&m.state())
    };
    use SpectralMethod::{Dft, LombScargle};
    assert!(build(LombScargle, true, vec![]).is_ok());
    assert!(build(LombScargle, true, vec![3.0]).is_ok());
    // Each condition alone refuses, the others holding.
    assert!(build(Dft, true, vec![3.0]).is_err(), "not Lomb-Scargle");
    assert!(build(LombScargle, false, vec![3.0]).is_err(), "no detrend");
    assert!(
        build(LombScargle, true, vec![3.0, 4.0]).is_err(),
        "one too many"
    );
    assert!(build(LombScargle, true, vec![f64::NAN]).is_err(), "a NaN");
    assert!(
        build(LombScargle, true, vec![f64::INFINITY]).is_err(),
        "an infinity"
    );
}

/// A windowed Lomb-Scargle with `detrend` at two frequencies.
fn ls_win(h: f64, width: f64) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(width),
        ..super::tests::cfg(vec![0.05, 0.2], Decay::Halflife(h))
    })
    .unwrap()
}

/// A block that leaves a residue has the total written afresh only where
/// closed blocks remain: here the one block left is the open one.
#[test]
fn a_residue_with_only_the_open_block_left_writes_no_total() {
    let mut m = Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(15.0),
        max_rows_between_snapshots: Some(10),
        ..super::tests::cfg(vec![0.05, 0.2], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    let mut s = 9u64;
    // Ten rows about 0, one of them of weight 1e12, then rows about 1e5.
    for i in 0..16 {
        let level = if i < 10 { 0.0 } else { 1e5 };
        let x = level + super::tests::normal(&mut s);
        let w = if i == 3 { 1e12 } else { 1.0 };
        RESIDUE_RETOTALS.with(|c| c.set(0));
        m.step(&[], &[Some(x)], if i == 0 { 0.0 } else { 1.0 }, w);
        if i == 15 {
            assert_eq!(m.win.as_ref().unwrap().blocks.len(), 1, "one block left");
            // The window is cut at the row read (PLAN 688): at row 15 it
            // holds the open block's rows at the level alone, with no spread
            // a double keeps against it, so the row moves the anchor there
            // by the rule for a window of one value; before, the leaving
            // block was still in the sums the row was judged against.
            assert!(
                m.anchors.len() == 1 && (m.anchors[0] - 1e5).abs() < 10.0,
                "the anchor moved to the open block's level: {:?}",
                m.anchors
            );
            assert_eq!(RESIDUE_RETOTALS.with(std::cell::Cell::get), 0);
        }
    }
}

/// Over a window, a level the window moves to is moved to by the window's
/// decayed mean, each time the total is written afresh and the sums are at
/// a level: the anchor each move leaves is the mean of the window's rows
/// under their decayed weights, from the last anchor.
#[test]
fn a_window_moves_its_anchor_to_its_decayed_mean() {
    let (h, width) = (40.0, 100.0);
    let n = 1500;
    let mut s = 5u64;
    let mut m = ls_win(h, width);
    let mut xs = Vec::new();
    let mut last: Vec<f64> = Vec::new();
    let mut moves = Vec::new();
    for i in 0..n {
        // About 0, then at 9340 (its squares are 1.3 `LEVEL` spreads), then
        // at 40,000.
        let level = match i {
            0..300 => 0.0,
            300..700 => 9340.0,
            _ => 40_000.0,
        };
        xs.push(level + super::tests::normal(&mut s));
        // Rows of weight 1, 2 and 3: a block's weight is not 1.
        m.step(
            &[],
            &[Some(xs[i])],
            if i == 0 { 0.0 } else { 1.0 },
            1.0 + (i % 3) as f64,
        );
        if m.anchors != last {
            // The window's rows, those less than `width` old, by weight.
            let from = (i + 1).saturating_sub(width as usize);
            let (mut sw, mut sx) = (0.0, 0.0);
            for (k, x) in xs.iter().enumerate().skip(from) {
                let w = (1.0 + (k % 3) as f64) * (-((i - k) as f64) / h).exp2();
                sw += w;
                sx += w * x;
            }
            let anchor = m.anchors[0];
            assert!(
                (anchor - sx / sw).abs() <= 1e-9 * anchor.abs(),
                "row {i}: anchor {anchor} against the mean {}",
                sx / sw
            );
            moves.push(i);
            last.clone_from(&m.anchors);
        }
    }
    // One move to each level.
    assert_eq!(moves.len(), 2, "{moves:?}");
    assert!(moves[0] > 300 && moves[0] < 700 && moves[1] > 700);
}

/// Rows of one value at a level in a window meet a row off it: the anchor
/// moves to the value where the departure is small against the window's
/// raw sum of squares, which the sum of the window's `S` carries (a large
/// window: 1000 rows of `1e5` and a row of `1e5 + 100`).
#[test]
fn a_departure_from_a_window_of_one_value_is_judged_on_its_sum_of_squares() {
    let mut m = ls_win(f64::INFINITY, 5000.0);
    for i in 0..1000 {
        m.step(&[], &[Some(1e5)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        assert!(m.anchors.is_empty());
    }
    m.step(&[], &[Some(1e5 + 100.0)], 1.0, 1.0);
    assert_eq!(m.anchors, vec![1e5]);
}

/// A window of one value at a level, off the anchor an earlier level
/// set, meets a row off it: the departure is measured from the anchor.
#[test]
fn a_departure_is_measured_from_the_anchor() {
    let mut m = ls_win(f64::INFINITY, 20.0);
    let l1 = 1e9;
    for i in 0..40 {
        m.step(&[], &[Some(l1)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert!(m.anchors.is_empty());
    m.step(&[], &[Some(l1 + 1.0)], 1.0, 1.0);
    assert_eq!(m.anchors, vec![l1], "the first departure");
    for _ in 0..60 {
        m.step(&[], &[Some(l1 + 1.0)], 1.0, 1.0);
    }
    assert_eq!(m.anchors, vec![l1], "no move on a steady level");
    // A departure of 2^-13 from the new value, about the anchor 1 + 2^-13.
    m.step(&[], &[Some(l1 + 1.0 + 2f64.powi(-13))], 1.0, 1.0);
    assert_eq!(m.anchors, vec![l1 + 1.0], "the second departure");
}

/// A row of no weight learns nothing: it moves no anchor, with or without
/// a window.
#[test]
fn a_row_of_no_weight_moves_no_anchor() {
    for window in [None, Some(50.0)] {
        let mut m = Spectral::new(SpectralCfg {
            method: SpectralMethod::LombScargle,
            detrend: true,
            window,
            ..super::tests::cfg(vec![0.05, 0.2], Decay::Halflife(f64::INFINITY))
        })
        .unwrap();
        for i in 0..10 {
            m.step(&[], &[Some(3.0)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        m.step(&[], &[Some(4.0)], 1.0, 0.0);
        assert!(m.anchors.is_empty(), "window {window:?}");
        // A row that does count then departs from the one value, at no level.
        m.step(&[], &[Some(4.0)], 1.0, 1.0);
        assert!(m.anchors.is_empty(), "window {window:?}, a counted row");
    }
}

/// Without `detrend` the read sees the level, so no anchor is kept, even
/// through a window written afresh over a series at a level.
#[test]
fn lomb_scargle_without_detrend_keeps_no_anchor() {
    let mut m = Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: false,
        window: Some(50.0),
        ..super::tests::cfg(vec![0.05, 0.2], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    let mut s = 3u64;
    let mut xs = Vec::new();
    for i in 0..400 {
        xs.push(9340.0 + super::tests::normal(&mut s));
        m.step(&[], &[Some(xs[i])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        assert!(m.anchors.is_empty(), "row {i}");
    }
}

/// Sums that hold twenty rows of one value, 5 above an anchor at a level,
/// meet a row 1e-4 off it: the departure is measured from the anchor, so the
/// anchor moves to the rows' value, `1e9 + 5`.
#[test]
fn a_departure_in_a_stream_is_measured_from_the_anchor() {
    let mut m = ls_win(f64::INFINITY, 10.0);
    m.win = None;
    m.cfg.window = None;
    m.anchors = vec![1e9];
    let s = &mut m.sums[0];
    (s.a, s.b, s.s, s.q) = (20.0, 100.0, 500.0, 20.0);
    m.w_sum = 20.0;
    let rot = [[1.0, 0.0], [1.0, 0.0]];
    m.learn(&[Some(1e9 + 5.0 + 1e-4)], 1.0, 1.0, 0.0, &rot);
    assert_eq!(m.anchors, vec![1e9 + 5.0]);
}

/// [`resolved_under_guard`] is the mean where the spread is under the
/// guard (`YY <= SPREAD · S`), past the rounding the sums resolve, and the
/// mean is not 0; `n` is Kish's `A²/Q`.
#[test]
fn resolved_under_guard_asks_for_a_spread_under_the_guard_that_the_sums_resolve() {
    // `m = 2^20`, `S = a·2^40 + YY`, every term exact: the guard is at
    // `1e-10 S`, about 110 a row, and `R = 8 ε n S` is `n 2^-9` a row.
    let m = 2f64.powi(20);
    let one = |yy: f64| [1.0, m, m * m + yy, 1.0];
    assert_eq!(resolved_under_guard(one(0.02)), Some(m));
    // A spread the guard sees is not this function's.
    assert_eq!(resolved_under_guard(one(1000.0)), None);
    // Under the rounding: rows of one value.
    assert_eq!(resolved_under_guard(one(2f64.powi(-9))), None);
    // Four rows' sums at `Q = 16`, one Kish row: the edge, ten times `R`
    // over `√(2/n)`, is 0.055, and 2^-6 is under it.
    let four = |yy: f64, q: f64| [4.0, 4.0 * m, 4.0 * m * m + yy, q];
    assert_eq!(resolved_under_guard(four(2f64.powi(-6), 16.0)), None);
    assert_eq!(resolved_under_guard(four(2f64.powi(-3), 16.0)), Some(m));
    // No weight, or not a number, is no mean; nor is a mean of 0.
    assert_eq!(resolved_under_guard([0.0, 0.0, 0.0, 0.0]), None);
    assert_eq!(resolved_under_guard([f64::NAN, m, m * m, 1.0]), None);
    assert_eq!(resolved_under_guard([1.0, 0.0, 0.0, 1.0]), None);
}

/// The guard and [`shift_due`]'s Kish's rows, `A²/Q`: a spread exactly at
/// `SPREAD · S` is under the guard, and `n` is the rows' weight squared
/// over their squared weights.
#[test]
fn a_spread_of_exactly_the_guard_is_under_it() {
    // `yy = s - m b` equals `SPREAD · s` to the bit.
    let (s, m) = (0.156_421_542_385_487_56, 0.395_501_633_839_666_2);
    assert_eq!(s - m * m, Spectral::SPREAD * s);
    // At one Kish row the rounding is far under the spread: resolved.
    assert_eq!(resolved_under_guard([1.0, m, s, 1.0]), Some(m));
    // At a million Kish rows it is past it, so only the guard could move
    // the sums, and it does not see a spread it is equal to.
    assert_eq!(shift_due([1.0, m, s, 1e-6], None), None);
    // Kish's rows of a row and a half: at `A = 1`, `Q = 1`, one row,
    // where the edge is 0.0138; at two it would be 0.039.
    let m = 2f64.powi(20);
    assert_eq!(shift_due([1.0, m, m * m + 0.02, 1.0], None), Some(m));
}

/// A departure whose spread is exactly `1/LEVEL` of the raw sum of squares
/// after it, `LEVEL λA w d²/(λA + w) == λS + w dev²`, is not past it:
/// one row of `m = -(2^26 - 1)` (weight 1) met by a row of weight
/// `2^26 - 1` at `dev = -(2^25 - 1)`, so `d = 2^25` and every term is
/// exact.
#[test]
fn a_departure_at_exactly_its_level_keeps_the_anchor() {
    let m = -(LEVEL - 1.0);
    let (w, d) = (LEVEL - 1.0, 2f64.powi(25));
    let dev = m + d;
    let h = [1.0, m, m * m, 1.0];
    let raw = m * m + w * (dev * dev);
    assert_eq!(raw, LEVEL * (w / (1.0 + w) * (d * d)));
    assert_eq!(anchor_move(h, None, dev, 1.0, w, true), Anchor::Keep);
    // A little less of the departure brings less spread against the raw
    // sum, and moves the anchor.
    let near = m + d * (1.0 - 1e-6);
    assert_eq!(anchor_move(h, None, near, 1.0, w, true), Anchor::Flat(m));
}

/// Values held to an ulp are apart only past [`APART`]` ε` of the largest:
/// exactly that far, and zeros alone, are one value.
#[test]
fn values_exactly_apart_ulps_from_the_largest_are_one_value() {
    let e = f64::EPSILON;
    assert!(!values_apart([1.0 - 4.0 * e, 1.0].into_iter()));
    assert!(values_apart([1.0 - 5.0 * e, 1.0].into_iter()));
    assert!(!values_apart([0.0, 0.0].into_iter()));
}

/// Without a count of roundings ([`live_move`]'s `g` is `None`) the linear
/// sums are held to Kish's rows `A²/Q`: two here, from four rows at
/// `Q = 8`, so the certificate's bound is `2^-25`.
#[test]
fn without_a_count_the_linear_sums_are_held_to_kishs_rows() {
    let m = 2f64.powi(20);
    let unit = 2f64.powi(-26);
    for (units, want) in [
        (0.5, Anchor::Flat(m)),
        (1.0, Anchor::Flat(m)),
        (3.0, Anchor::Restart(m)),
        (64.0, Anchor::Restart(m)),
    ] {
        let mut s = Sums::new(1, true);
        (s.a, s.q, s.b, s.s) = (4.0, 8.0, 4.0 * m, 4.0 * m * m);
        s.u[0] = [4.0, 0.0];
        s.v[0] = [4.0, 0.0];
        s.x[0] = [4.0 * m + units * unit, 0.0];
        assert_eq!(live_move(&s, None, m + 1.0, 1.0, 1.0), want, "{units}");
    }
}

/// A block of one row moved about an anchor `d` further is the sums of that
/// row less `d`: `X` of `x − d` is `X − d U`, `B − d A`, and `S` the row's
/// own square `B²/A`; a block with no row keeps `S = 0`.
#[test]
fn a_block_of_one_row_moves_to_the_sums_of_the_shifted_row() {
    let row = |x: f64| {
        let w = 2.0;
        let mut s = Sums::new(2, true);
        (s.a, s.q, s.b, s.s) = (w, w * w, w * x, w * x * x);
        // The two frequencies' turns of the row, exact in binary.
        for (k, (c, sn)) in [(0.5, 0.25), (-0.125, 1.0)].into_iter().enumerate() {
            s.u[k] = [w * c, w * sn];
            s.x[k] = [x * w * c, x * w * sn];
        }
        s
    };
    let mut moved = row(1000.0);
    moved.shift_one_row(996.0);
    assert_eq!(moved, row(4.0));
    let mut empty = Sums::new(2, true);
    empty.shift_one_row(996.0);
    assert_eq!(empty, Sums::new(2, true));
}

/// A window's block holds its origin, its last row, its rows, its weight,
/// and each target's `X`, `U` (and `V` under Lomb-Scargle) as pairs and
/// `A`, `B`, `Q`, `S`: 8 bytes a number, six of them shared. The budget
/// that thins the blocks and the ring that refuses counts them the same.
#[test]
fn a_window_block_holds_eight_bytes_a_number() {
    for (method, each) in [
        (SpectralMethod::Dft, 4 * 3 + 4),
        (SpectralMethod::LombScargle, 6 * 3 + 4),
    ] {
        let mut m = Spectral::new(SpectralCfg {
            n_targets: 2,
            method,
            window: Some(10.0),
            ..super::tests::cfg(vec![0.1, 0.2, 0.3], Decay::Halflife(f64::INFINITY))
        })
        .unwrap();
        m.step(&[], &[Some(1.0), Some(2.0)], 0.0, 1.0);
        let block = m.win.as_ref().unwrap().blocks.back().unwrap();
        let want = 8 * (6 + 2 * each);
        assert_eq!(block.bytes(), want, "{method:?}");
        assert_eq!(block_bytes(&m.cfg), want, "{method:?}");
    }
}

/// A window's total written afresh moves its blocks to their mean by the
/// rows' Kish count, `A² / Q` of the decayed sums: the blocks' weights
/// decay by `g`, their squared weights by `g²`. One block, decayed by a
/// half, of sums at `2^20` under the guard: it resolves a spread of `YY =
/// 1`, at four Kish rows, and not one of `0.3`.
#[test]
fn a_windows_total_is_moved_by_its_decayed_kish_rows() {
    let mean = 2f64.powi(20);
    for (yy, want) in [(1.0, vec![mean]), (0.3, vec![])] {
        let mut m = ls_win(1.0, 100.0);
        m.step(&[], &[Some(1.0)], 0.0, 1.0);
        let win = m.win.as_mut().unwrap();
        let block = win.blocks.back_mut().unwrap();
        let t = &mut block.sums[0];
        (t.a, t.b, t.s, t.q) = (4.0, 4.0 * mean, 4.0 * mean * mean + yy, 4.0);
        win.clock = block.last + 1.0;
        Spectral::retotal(win, &m.cfg, &mut m.anchors);
        assert_eq!(m.anchors, want, "{yy}");
    }
}
