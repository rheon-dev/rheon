//! The spot reading against its definition, written as weighted sums over
//! the whole past, and against closed forms.

use super::*;
use crate::{OnlineModel, Rcov, RcovCfg, RcovKind, Step};

const H: f64 = 6.0;

fn cfg(k: usize, h: f64, kind: RcovSpotKind) -> RcovCfg {
    RcovCfg {
        n_features: k,
        kind: RcovKind::Kernel,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: true,
        block_rows: None,
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: Some(RcovSpotCfg {
            bandwidth: h,
            kind,
            block: false,
        }),
    }
}

fn model(k: usize, h: f64, kind: RcovSpotKind) -> Rcov {
    Rcov::new(cfg(k, h, kind)).unwrap()
}

/// `n` correlated returns of `k` assets on a clock whose steps run from 0
/// to about 2.
fn stream(k: usize, n: usize, seed: u64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut s = seed;
    let mut u = move || {
        // splitmix64
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    };
    let mut t = 100.0;
    let (mut ts, mut xs) = (Vec::new(), Vec::new());
    for i in 0..n {
        // One step in nine is a tie.
        t += if i % 9 == 4 { 0.0 } else { 2.0 * u() };
        ts.push(t);
        let f = u() - 0.5;
        xs.push(
            (0..k)
                .map(|j| f * (1.0 + j as f64) + 0.6 * (u() - 0.5))
                .collect(),
        );
    }
    (ts, xs)
}

fn feed(m: &mut Rcov, clock: f64, d: f64, x: &[f64]) -> Step {
    m.clock_next(ClockValue::F64(clock));
    m.step(x, &[], d, 1.0)
}

/// The estimate by its definition at time `now`, from the learned returns
/// `(time, clock covered, return)` and, for each, whether the one before it
/// is its neighbour: every product at its own kernel weight. Also `V/D²`.
fn direct(
    past: &[(f64, f64, Vec<f64>, bool)],
    now: f64,
    h: f64,
    lag1: bool,
) -> (Vec<Vec<f64>>, f64) {
    let k = past[0].2.len();
    let w = |t: f64| (-(now - t) / h).exp();
    let d: f64 = past.iter().map(|(t, dt, ..)| w(*t) * dt).sum();
    let mut v = 0.0;
    let mut out = vec![vec![0.0; k]; k];
    for (i, (t, dt, x, joined)) in past.iter().enumerate() {
        v += 2.0 * (w(*t) * dt).powi(2);
        for a in 0..k {
            for b in 0..k {
                out[a][b] += w(*t) * x[a] * x[b];
            }
        }
        if lag1 && *joined {
            let (tp, dp, p, _) = &past[i - 1];
            let c = 0.5 * (w(*t) + w(*tp));
            v += 4.0 * c * c * dt * dp;
            for a in 0..k {
                for b in 0..k {
                    out[a][b] += c * (x[a] * p[b] + p[a] * x[b]);
                }
            }
        }
    }
    for row in &mut out {
        row.iter_mut().for_each(|e| *e /= d);
    }
    (out, v / (d * d))
}

fn near(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= 1e-12 * scale.max(b.abs())
}

/// Every row's reading is the definition's over the rows before it, for both
/// kinds, with ties, a skipped row, a break and a row of weight 0 on the
/// way; and it is withheld exactly where its variance's relative error is 1
/// or more.
#[test]
fn a_reading_is_its_definition() {
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let lag1 = kind == RcovSpotKind::Lag1;
        for k in [1, 3] {
            let (ts, xs) = stream(k, 120, 7);
            let mut c = cfg(k, H, kind);
            // Read as it stands: the clip has a test of its own.
            c.psd = false;
            let mut m = Rcov::new(c).unwrap();
            let mut past: Vec<(f64, f64, Vec<f64>, bool)> = Vec::new();
            // The clock of the last learned row, and of the row before this
            // one where it is known.
            let (mut now, mut before) = (None::<f64>, None::<f64>);
            let mut paired = false;
            let (mut read, mut withheld) = (0, 0);
            for i in 0..ts.len() {
                match i {
                    40 | 41 | 77 => {
                        m.row_skipped(Some(ClockValue::F64(ts[i])));
                        (before, paired) = (Some(ts[i]), false);
                        continue;
                    }
                    60 => {
                        m.clear_lags();
                        (before, paired) = (None, false);
                    }
                    84 => {
                        m.row_skipped(None);
                        (before, paired) = (None, false);
                        continue;
                    }
                    90 => {
                        // Not in the stream: the next return covers both steps.
                        m.step(&xs[i], &[], 0.0, 0.0);
                        continue;
                    }
                    _ => {}
                }
                let got = feed(&mut m, ts[i], now.map_or(0.0, |l| ts[i] - l), &xs[i]);
                assert_eq!(got.pred.len(), k * (k + 1) / 2);
                if past.is_empty() {
                    assert_eq!((got.withheld, got.n_eff), (Reason::NotIdentified, 0.0));
                    assert!(got.pred.iter().all(|p| p.is_nan()));
                } else {
                    let at = now.unwrap();
                    let (want, rel) = direct(&past, at, H, lag1);
                    if rel < 1.0 {
                        read += 1;
                        assert_eq!(got.withheld, Reason::None, "row {i}: {rel}");
                        let scale = want[0][0].abs().max(want[k - 1][k - 1].abs());
                        let upper = (0..k).flat_map(|a| (a..k).map(move |b| (a, b)));
                        for (g, (a, b)) in got.pred.iter().zip(upper) {
                            let w = want[a][b];
                            assert!(near(*g, w, scale), "{kind:?} row {i}: {g} for {w}");
                        }
                    } else {
                        withheld += 1;
                        assert_eq!(got.withheld, Reason::NotIdentified, "row {i}: {rel}");
                        assert!(got.pred.iter().all(|p| p.is_nan()), "row {i}");
                    }
                    let w: f64 = past.iter().map(|p| (-(at - p.0) / H).exp()).sum();
                    assert!(near(got.n_eff, w, 1.0), "row {i}: {} for {w}", got.n_eff);
                }
                if let Some(b) = before {
                    past.push((ts[i], ts[i] - b, xs[i].clone(), paired));
                }
                paired = before.is_some();
                (now, before) = (Some(ts[i]), Some(ts[i]));
            }
            assert!(
                read > 90 && withheld > 0,
                "{read} read, {withheld} withheld"
            );
        }
    }
}

/// `D` holds the clock the returns cover: a covariance per unit of clock
/// whatever the clock's unit, where the weight would give one per row.
#[test]
fn the_reading_is_per_unit_of_clock() {
    let (ts, xs) = stream(2, 80, 3);
    let mut a = model(2, H, RcovSpotKind::Lag1);
    let mut b = model(2, 64.0 * H, RcovSpotKind::Lag1);
    let mut read = 0;
    for i in 0..80 {
        let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
        let p = feed(&mut a, ts[i], d, &xs[i]);
        let q = feed(&mut b, 64.0 * ts[i], 64.0 * d, &xs[i]);
        assert_eq!(p.withheld, q.withheld);
        for (p, q) in p.pred.iter().zip(&q.pred).take(3) {
            assert!(
                p.is_nan() && q.is_nan() || near(*p, 64.0 * q, 1e-3),
                "{p} {q}"
            );
            read += usize::from(!p.is_nan());
        }
    }
    assert!(read > 150);
}

/// Both sides of the condition a reading waits for, on a regular clock
/// where `V/D²` has a closed form, `2(1 − λ)/(1 + λ)` in the limit for
/// `plain` and three times nearly that for `lag1`: a bandwidth of most of a
/// row never reads, and one of a little more does.
#[test]
fn a_bandwidth_too_short_for_the_rows_is_withheld() {
    let reads = |h: f64, kind| {
        let mut m = model(1, h, kind);
        (0..400)
            .filter(|&i| {
                let x = if i % 3 == 0 { 1.0 } else { -0.7 };
                !feed(&mut m, i as f64, f64::from(i > 0), &[x]).pred[0].is_nan()
            })
            .count()
    };
    // λ = 1/3 at h = 1/ln 3 = 0.9102.
    assert_eq!(reads(0.90, RcovSpotKind::Plain), 0);
    assert!(reads(0.92, RcovSpotKind::Plain) > 300);
    // (1 − λ)²(2 + (1 + λ)²)/(1 − λ²) = 1 at λ = 0.6506, h = 2.327.
    assert_eq!(reads(2.30, RcovSpotKind::Lag1), 0);
    assert!(reads(2.35, RcovSpotKind::Lag1) > 300);
}

/// A tie covers no clock and still adds its variation; a stream that is all
/// ties covers none, and has no reading.
#[test]
fn equal_stamps_add_their_products_and_no_clock() {
    let mut m = model(1, H, RcovSpotKind::Plain);
    for _ in 0..50 {
        let s = feed(&mut m, 5.0, 0.0, &[1.0]);
        assert_eq!(s.withheld, Reason::NotIdentified);
    }
    let mut m = model(1, 1e9, RcovSpotKind::Plain);
    for i in 0..101 {
        // Two returns at each stamp, the stamps one apart.
        feed(
            &mut m,
            f64::from(i / 2),
            f64::from(i > 0 && i % 2 == 0),
            &[1.0],
        );
    }
    // 100 squares, the first return covering nothing known, over 50 units.
    let s = m.predict(&[0.0], 0.0);
    assert!((s.pred[0] - 2.0).abs() < 1e-6, "{}", s.pred[0]);
}

/// The clip, against the eigenvalues of a 2x2 in closed form: strongly
/// alternating returns leave `lag1`'s matrix indefinite, the reading is the
/// matrix with the negative one dropped, and the flag says so on those rows
/// alone. The sums under it are not clipped.
#[test]
#[allow(clippy::needless_range_loop)]
fn an_indefinite_reading_is_clipped_and_says_so() {
    let (ts, mut xs) = stream(2, 300, 11);
    // Returns that bounce back, as a price with noise in it gives.
    for i in (1..300).rev() {
        let (before, from) = xs.split_at_mut(i);
        for (x, l) in from[0].iter_mut().zip(&before[i - 1]) {
            *x -= 0.7 * l;
        }
    }
    let mut m = model(2, 8.0, RcovSpotKind::Lag1);
    let mut raw = cfg(2, 8.0, RcovSpotKind::Lag1);
    raw.psd = false;
    let mut raw = Rcov::new(raw).unwrap();
    let (mut clipped, mut kept) = (0, 0);
    for i in 0..300 {
        let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
        let g = feed(&mut m, ts[i], d, &xs[i]).pred;
        let r = feed(&mut raw, ts[i], d, &xs[i]).pred;
        assert_eq!((g.len(), r.len()), (4, 3));
        if r[0].is_nan() {
            assert!(g.iter().all(|v| v.is_nan()));
            continue;
        }
        let (a, b, c) = (r[0], r[1], r[2]);
        let mid = 0.5 * (a + c);
        let rad = (0.25 * (a - c) * (a - c) + b * b).sqrt();
        let (hi, lo) = (mid + rad, mid - rad);
        if lo >= 0.0 {
            kept += 1;
            assert_eq!((g[0], g[1], g[2], g[3]), (a, b, c, 0.0));
            continue;
        }
        clipped += 1;
        assert_eq!(g[3], 1.0);
        // hi·vv' = hi·(A − lo·I)/(hi − lo), or 0 where both are below 0.
        let s = hi.max(0.0) / (hi - lo);
        for (g, w) in g.iter().zip([s * (a - lo), s * b, s * (c - lo)]) {
            assert!(near(*g, w, hi.abs().max(-lo)), "row {i}: {g} for {w}");
        }
    }
    assert!(clipped > 40 && kept > 40, "{clipped} clipped, {kept} kept");
    // `plain` is a sum of squares: no flag, and nothing to clip.
    assert_eq!(model(2, 8.0, RcovSpotKind::Plain).n_outputs(), 3);
    assert_eq!(m.n_outputs(), 4);
}

/// The Cholesky test agrees with the eigenvalues' signs, on both sides, at
/// sizes past 2.
#[test]
fn the_cheap_test_agrees_with_the_eigenvalues() {
    let mut work = Vec::new();
    let (mut yes, mut no) = (0, 0);
    for seed in 0..60 {
        let k = 3 + (seed as usize % 4);
        let (_, xs) = stream(k, k + 2, 100 + seed);
        let shift = 0.02 * (seed % 5) as f64;
        let mut packed = Vec::new();
        for a in 0..k {
            for b in a..k {
                let g: f64 = xs.iter().map(|x| x[a] * x[b]).sum();
                packed.push(g - if a == b { shift } else { 0.0 });
            }
        }
        let mut fixed = packed.clone();
        let clipped = clip(&mut fixed, k).unwrap();
        assert_eq!(positive_definite(&packed, k, &mut work), !clipped);
        if clipped {
            no += 1;
        } else {
            yes += 1;
        }
    }
    assert!(yes > 10 && no > 10, "{yes} definite, {no} not");
    assert!(!positive_definite(&[f64::NAN], 1, &mut work));
    assert!(!positive_definite(&[0.0], 1, &mut work));
}

/// Beside a block, the block's estimate is the one the model gives without
/// the spot reading, to the bit, and the spot reading the one it gives
/// alone; each keeps its own weight.
#[test]
fn the_block_and_the_reading_do_not_touch() {
    let (ts, xs) = stream(2, 90, 5);
    for kind in [RcovKind::Plain, RcovKind::Kernel, RcovKind::Preavg] {
        let mut both = cfg(2, H, RcovSpotKind::Lag1);
        both.kind = kind;
        both.block_rows = Some(90);
        both.spot.as_mut().unwrap().block = true;
        let mut block = both.clone();
        block.spot = None;
        let mut alone = both.clone();
        alone.spot.as_mut().unwrap().block = false;
        assert_eq!(
            both.settings_bytes(),
            block.settings_bytes() + alone.settings_bytes()
        );
        let mut both = Rcov::new(both).unwrap();
        let mut block = Rcov::new(block).unwrap();
        let mut alone = Rcov::new(alone).unwrap();
        for i in 0..90 {
            let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
            if i == 50 {
                both.clear_lags();
                block.clear_lags();
                alone.clear_lags();
            }
            let a = feed(&mut both, ts[i], d, &xs[i]);
            let b = feed(&mut block, ts[i], d, &xs[i]);
            let c = feed(&mut alone, ts[i], d, &xs[i]);
            assert!(b.pred.is_empty() && b.n_eff == i as f64);
            let bits = |p: &[f64]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.pred), bits(&c.pred));
            assert_eq!((a.n_eff, a.withheld), (c.n_eff, c.withheld));
        }
        assert_eq!(both.estimate(), block.estimate());
        assert_eq!((both.block_weight(), both.n()), (90.0, 90));
        assert!(both.n_eff() < 20.0);
    }
}

/// Saved and loaded at every row, the state continues to the bit; and one
/// whose spot sums are of another shape, or missing, is refused.
#[test]
fn a_state_continues_from_any_row() {
    let (ts, xs) = stream(3, 40, 9);
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let mut whole = model(3, H, kind);
        for i in 0..40 {
            let bytes = rmp_serde::to_vec_named(&whole.state()).unwrap();
            let state = rmp_serde::from_slice::<crate::State>(&bytes).unwrap();
            let mut back = Rcov::restore(&state).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
            for m in [&mut whole, &mut back] {
                match i {
                    12 => m.row_skipped(Some(ClockValue::F64(ts[i]))),
                    20 => m.clear_lags(),
                    _ => {}
                }
            }
            if i != 12 {
                let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
                let a = feed(&mut whole, ts[i], d, &xs[i]);
                let b = feed(&mut back, ts[i], d, &xs[i]);
                let bits = |s: &Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a), bits(&b), "row {i}");
            }
            assert_eq!(whole, back, "row {i}");
        }
        let broken: [fn(&mut Rcov); 5] = [
            |m| m.spot = None,
            |m| m.spot.as_mut().unwrap().s.truncate(5),
            |m| m.spot.as_mut().unwrap().prev = vec![0.0; 2],
            |m| m.spot.as_mut().unwrap().d = -1.0,
            |m| m.spot.as_mut().unwrap().rel = f64::NAN,
        ];
        for b in broken {
            let mut m = whole.clone();
            b(&mut m);
            assert!(Rcov::restore(&m.state()).is_err());
        }
    }
    // Sums with no setting that reads them.
    let mut m = model(3, H, RcovSpotKind::Plain);
    let mut c = cfg(3, H, RcovSpotKind::Plain);
    c.spot = None;
    c.block_rows = Some(50);
    let mut plain = Rcov::new(c).unwrap();
    plain.spot = m.spot.take();
    assert!(Rcov::restore(&plain.state()).is_err());
}

#[test]
fn a_bandwidth_that_is_no_length_is_refused() {
    for h in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let e = cfg(2, h, RcovSpotKind::Lag1).validate().unwrap_err();
        assert!(e.contains("spot_bandwidth"), "{e}");
    }
    assert!(cfg(2, 1e-3, RcovSpotKind::Lag1).validate().is_ok());
    // 256 MiB of packed sums at eight bytes: 8,191 features fit, 8,192 with
    // the six numbers beside them do not.
    assert!(cfg(8_191, 1.0, RcovSpotKind::Plain).validate().is_ok());
    let e = cfg(8_192, 1.0, RcovSpotKind::Plain).validate().unwrap_err();
    assert!(e.contains("256 MiB"), "{e}");
    assert!(
        cfg(8_192, 1.0, RcovSpotKind::Plain)
            .validate_within(Some(1 << 30))
            .is_ok()
    );
}

/// The kinds by the words a config says them with, both ways.
#[test]
fn a_kind_is_read_from_the_word_it_writes() {
    for (kind, word) in [(RcovSpotKind::Plain, "plain"), (RcovSpotKind::Lag1, "lag1")] {
        assert_eq!(kind.as_str(), word);
        assert_eq!(RcovSpotKind::of(word), Some(kind));
    }
    assert_eq!(RcovSpotKind::of("lag2"), None);
    // The read's scratch buffer says only what it is.
    assert_eq!(format!("{:?}", Work::default()), "Work");
}

/// The state's bytes: the packed sums, the paired return under `lag1` alone,
/// and six numbers, at eight bytes each.
#[test]
fn the_reading_counts_its_bytes() {
    for (kind, paired) in [(RcovSpotKind::Plain, 0), (RcovSpotKind::Lag1, 3)] {
        let cfg = RcovSpotCfg {
            bandwidth: H,
            kind,
            block: false,
        };
        assert_eq!(Spot::bytes(3, &cfg), 8 * (6 + paired + 6));
    }
}

/// A row of weight 0 that carries a step of the clock ages every sum alike:
/// the reading is as it was.
#[test]
fn a_row_of_weight_0_leaves_the_reading() {
    let (ts, xs) = stream(2, 60, 13);
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let mut m = model(2, H, kind);
        for i in 0..60 {
            let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
            feed(&mut m, ts[i], d, &xs[i]);
        }
        let before = m.predict(&[0.0, 0.0], 0.0).pred;
        m.step(&xs[0], &[], 3.0, 0.0);
        let after = m.predict(&[0.0, 0.0], 0.0).pred;
        assert!(!before[0].is_nan());
        for (a, b) in after.iter().zip(&before).take(3) {
            assert!(near(*a, *b, before[0]), "{kind:?}: {a} {b}");
        }
    }
}

/// Tiny valid `spot_bandwidth` (e.g. `1e-169`, `1e-300`) must not underflow
/// `dt * dt` and `D * D` to `0.0 >= 0.0`: readings must match a unit-scaled
/// clock on the exact same rows and values (scaled by `h_ref / h_tiny`).
#[test]
fn tiny_bandwidth_does_not_underflow_and_matches_unit_scale() {
    let (ts, xs) = stream(2, 60, 21);
    for (scale_h, scale_x) in [(1e-170, 1e-85), (1e-300, 1e-150)] {
        for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
            let mut unit = model(2, H, kind);
            let mut tiny = model(2, H * scale_h, kind);
            let mut unwithheld = 0;
            for i in 0..60 {
                let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
                let x_tiny: Vec<f64> = xs[i].iter().map(|&v| v * scale_x).collect();
                let u = feed(&mut unit, ts[i], d, &xs[i]);
                let t = feed(&mut tiny, ts[i] * scale_h, d * scale_h, &x_tiny);
                assert_eq!(t.withheld, u.withheld, "{scale_h:e} {kind:?} row {i}");
                if u.withheld == Reason::None {
                    unwithheld += 1;
                    let ratio = (scale_x * scale_x) / scale_h;
                    for (gt, gu) in t.pred.iter().zip(&u.pred).take(3) {
                        assert!(
                            near(*gt, *gu * ratio, (gu * ratio).abs().max(1e-300)),
                            "{scale_h:e} {kind:?} row {i}: {gt:e} vs {:e}",
                            gu * ratio
                        );
                    }
                }
            }
            assert!(unwithheld > 30, "{scale_h:e} {kind:?}: {unwithheld}");
        }
    }
}

/// The model saved, loaded, and saved again: the same bytes.
fn reload(m: &Rcov, what: &str) -> Rcov {
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state = rmp_serde::from_slice::<crate::State>(&bytes).unwrap();
    let back = Rcov::restore(&state).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
    back
}

/// Both sides of the condition at a bandwidth of any size: under steps far
/// longer than it no row has a reading, as from a single return, and under
/// steps a tenth of it a reading comes; and the state of either loads after
/// every row and goes on to the bit. The square of a step in bandwidths is
/// past the doubles from 1e154 of them.
#[test]
fn a_bandwidth_of_any_size_reads_or_waits_and_its_state_loads() {
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        for h in [1e-150, 1e-160, 1e-200, 1e-300, 1e-310, 1.0, 1e200] {
            for steps in [0.1, 1e3, 1e153, 1e155, 1e200, 1e308] {
                let dt: f64 = h * steps;
                // The clock's own bounds.
                if !(dt.is_normal() && dt * 40.0 < 1e300) {
                    continue;
                }
                let what = format!("{kind:?}, h {h:e}, step {dt:e}");
                let mut m = model(1, h, kind);
                let mut read = 0;
                for i in 0..40 {
                    let x = if i % 3 == 0 { 1.0 } else { -0.7 };
                    let mut back = reload(&m, &what);
                    let d = if i == 0 { 0.0 } else { dt };
                    let got = feed(&mut m, f64::from(i) * dt, d, &[x]);
                    let again = feed(&mut back, f64::from(i) * dt, d, &[x]);
                    assert_eq!(got.pred[0].to_bits(), again.pred[0].to_bits(), "{what}");
                    assert_eq!(m, back, "{what}, row {i}");
                    let served = !got.pred[0].is_nan();
                    let reason = [Reason::NotIdentified, Reason::None][usize::from(served)];
                    assert_eq!(got.withheld, reason, "{what}, row {i}");
                    read += usize::from(served);
                }
                if steps < 1.0 {
                    assert!(read > 20, "{what}: {read} read");
                } else {
                    assert_eq!(read, 0, "{what}");
                }
            }
        }
    }
}

/// A return covers its row's whole step where a `gap_cap` holds the decay to
/// less: the reading is the products over the clock they cover at steps of
/// any size, and its state loads.
#[test]
fn a_capped_step_covers_its_whole_clock_at_any_size() {
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let run = |dt: f64| {
            let mut m = model(1, H, kind);
            let mut out = Vec::new();
            for i in 0..40 {
                let x = if i % 3 == 0 { 1.0 } else { -0.7 };
                m = reload(&m, "capped");
                let got = feed(&mut m, f64::from(i) * dt, f64::from(i > 0), &[x]);
                out.push(got.pred[0] * dt);
            }
            out
        };
        let one = run(1.0);
        assert!(one.iter().filter(|v| v.is_finite()).count() > 20);
        for dt in [1e-200, 1e200] {
            for (g, w) in run(dt).iter().zip(&one) {
                assert!(g.is_nan() && w.is_nan() || near(*g, *w, 1.0), "{g} {w}");
            }
        }
    }
}

/// A step many times shorter than the one before it, whose own weight has
/// gone, puts the ratio past the doubles: it is held at the largest, the row
/// waits and the state loads.
#[test]
fn a_ratio_past_the_doubles_is_held_at_the_largest() {
    let mut m = model(1, 1e-290, RcovSpotKind::Lag1);
    for (t, d) in [(-1e100, 0.0), (0.0, 1e100), (1e-280, 1e-280)] {
        feed(&mut m, t, d, &[1.0]);
    }
    assert_eq!(m.spot.as_ref().unwrap().rel, f64::MAX);
    let mut back = reload(&m, "held");
    for m in [&mut m, &mut back] {
        let got = feed(m, 2e-280, 1e-280, &[1.0]);
        assert_eq!(got.withheld, Reason::NotIdentified);
    }
    assert_eq!(m, back);
}

/// Returns that cover no clock have no ratio yet: it stays at 0, as at the
/// start, until one covers some, and the rows wait for the clock.
#[test]
fn returns_of_no_clock_leave_the_ratio_at_0() {
    for kind in [RcovSpotKind::Plain, RcovSpotKind::Lag1] {
        let mut m = model(1, H, kind);
        for x in [1.0, -0.7, 0.4] {
            let got = feed(&mut m, 5.0, 0.0, &[x]);
            assert_eq!(got.withheld, Reason::NotIdentified);
            let spot = m.spot.as_ref().unwrap();
            assert_eq!((spot.d, spot.rel), (0.0, 0.0));
        }
        feed(&mut m, 6.0, 1.0, &[0.5]);
        assert!(m.spot.as_ref().unwrap().rel > 0.0);
    }
}

/// Decay alone leaves the reading as it is while the clock it is over is a
/// normal double, and it is withheld from there, where the sums have lost
/// their digits.
#[test]
fn a_reading_is_withheld_once_its_clock_is_under_the_doubles() {
    let mut m = model(1, 1.0, RcovSpotKind::Plain);
    for i in 0..40 {
        feed(
            &mut m,
            0.1 * f64::from(i),
            0.1 * f64::from(i.min(1)),
            &[1.0],
        );
    }
    let first = m.predict(&[0.0], 0.0).pred[0];
    let (mut read, mut gone) = (0, 0);
    for _ in 0..80 {
        m.step(&[0.0], &[], 10.0, 0.0);
        let got = m.predict(&[0.0], 0.0);
        let normal = m.spot.as_ref().unwrap().d.is_normal();
        if normal {
            read += 1;
            assert!(near(got.pred[0], first, first), "{} {first}", got.pred[0]);
        } else {
            gone += 1;
            assert_eq!(got.withheld, Reason::NotIdentified);
        }
        m = reload(&m, "aged");
    }
    assert!(read > 60 && gone > 5, "{read} {gone}");
}

/// Non-finite entries in `Spot::s` or `Spot::prev` must be rejected by
/// `Spot::has_shape` / `Rcov::restore`.
#[test]
fn non_finite_spot_sums_or_prev_are_refused_on_restore() {
    let (ts, xs) = stream(2, 20, 29);
    let mut m = model(2, H, RcovSpotKind::Lag1);
    for i in 0..20 {
        let d = if i == 0 { 0.0 } else { ts[i] - ts[i - 1] };
        feed(&mut m, ts[i], d, &xs[i]);
    }
    assert!(!m.spot.as_ref().unwrap().prev.is_empty());
    let broken: [fn(&mut Rcov); 4] = [
        |m| m.spot.as_mut().unwrap().s[0] = f64::NAN,
        |m| m.spot.as_mut().unwrap().s[1] = f64::INFINITY,
        |m| m.spot.as_mut().unwrap().prev[0] = f64::NAN,
        |m| m.spot.as_mut().unwrap().prev[1] = f64::NEG_INFINITY,
    ];
    for (i, damage) in broken.into_iter().enumerate() {
        let mut bad = m.clone();
        damage(&mut bad);
        assert!(Rcov::restore(&bad.state()).is_err(), "case {i}");
    }
}
