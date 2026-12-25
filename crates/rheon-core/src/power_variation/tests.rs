//! The online form against the definitions (docs/PLAN.md task 555, part 2):
//! one pass, a decay, the windows, and the rules every model keeps.

use super::paper;
use super::*;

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

/// `n` returns of a log price with a stochastic volatility, observed with
/// noise: the efficient return plus the difference of two noise draws, so
/// the returns are negatively autocorrelated at lag 1 (the bid-ask bounce
/// the kernel sums are for), with a jump at 40% of the stream.
fn noisy_day(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let base = 0.01 / (n as f64).sqrt();
    let kappa = std::f64::consts::LN_2 / (n as f64 / 10.0);
    let (mut h, mut e_prev) = (0.0f64, 0.0f64);
    let mut r: Vec<f64> = (0..n)
        .map(|_| {
            h = h * (-kappa).exp() + 0.3 * (2.0 * kappa).sqrt() * normal(&mut s);
            let e = 0.5 * base * normal(&mut s);
            let x = base * h.exp() * normal(&mut s) + e - e_prev;
            e_prev = e;
            x
        })
        .collect();
    let j = 2 * n / 5;
    r[j] += 8.0 * base;
    r
}

/// The distance of `a` from `b` in units in the last place of the larger
/// of `|b|` and `scale`: a sum whose terms cancel is held to the rounding
/// of its terms' size, not of what is left.
fn gap(a: f64, b: f64, scale: f64) -> f64 {
    if a.is_nan() && b.is_nan() {
        return 0.0;
    }
    let m = b.abs().max(scale.abs());
    let ulp = f64::from_bits(m.to_bits() + 1) - m;
    (a - b).abs() / ulp
}

fn mp(powers: &[f64], scale: usize, normalize: bool) -> PvTerm {
    PvTerm {
        kind: PvTermKind::Multipower {
            powers: powers.to_vec(),
            normalize,
        },
        scale,
    }
}

fn ker(kernel: PvKernel, bandwidth: usize, flat_top: bool, center: bool, scale: usize) -> PvTerm {
    PvTerm {
        kind: PvTermKind::Kernel {
            kernel,
            bandwidth,
            flat_top,
            center,
        },
        scale,
    }
}

/// Every form a term takes: the four of realized variance, bipower,
/// tripower variation and quarticity, unequal powers, each kernel, flat-top
/// and centered, and scales past 1.
fn terms() -> Vec<PvTerm> {
    let (t, q) = (2.0 / 3.0, 4.0 / 3.0);
    vec![
        mp(&[2.0], 1, false),
        mp(&[1.0, 1.0], 1, false),
        mp(&[t, t, t], 1, false),
        mp(&[q, q, q], 1, true),
        mp(&[1.0, 0.5], 1, false),
        ker(PvKernel::Parzen, 5, false, false, 1),
        ker(PvKernel::Bartlett, 3, true, false, 1),
        ker(PvKernel::TukeyHanning, 4, false, true, 1),
        ker(PvKernel::Rectangular, 2, false, false, 3),
        mp(&[2.0], 5, false),
        mp(&[1.0, 1.0], 2, false),
        ker(PvKernel::Bartlett, 2, false, true, 4),
    ]
}

fn cfg(n: usize, terms: Vec<PvTerm>, half_life: f64) -> PowerVariationCfg {
    PowerVariationCfg {
        n_targets: n,
        terms,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    }
}

type Row = (f64, Vec<Option<f64>>, f64);

fn run(m: &mut PowerVariation, rows: &[Row]) -> Vec<Step> {
    rows.iter()
        .map(|(d, y, w)| m.step(&[], y, *d, *w))
        .collect()
}

fn unit_rows(r: &[f64]) -> Vec<Row> {
    r.iter().map(|&x| (1.0, vec![Some(x)], 1.0)).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn name(k: PvKernel) -> &'static str {
    match k {
        PvKernel::Bartlett => "bartlett",
        PvKernel::Parzen => "parzen",
        PvKernel::TukeyHanning => "tukey_hanning",
        PvKernel::Rectangular => "rectangular",
    }
}

/// The definition of `t` on the returns `r` at the final weights `om`,
/// `n` the count its normalization reads; and the scale its gap is read
/// against, `Σ ω R² / K` for a kernel sum (whose products cancel).
fn definition(t: &PvTerm, r: &[f64], om: &[f64]) -> (f64, f64) {
    match &t.kind {
        PvTermKind::Multipower { powers, normalize } => {
            let s = paper::multipower(r, om, powers, t.scale);
            let v = if *normalize {
                let mu: f64 = powers
                    .iter()
                    .map(|&p| series::abs_normal_moment(p))
                    .product();
                let e = powers.iter().sum::<f64>() / 2.0 - 1.0;
                // the period the sum is of, in returns: their weight `W`
                // (Barndorff-Nielsen and Shephard's `n` at unit weights
                // without a decay)
                let w = paper::sum(om.iter().copied());
                if w > 0.0 || e >= 0.0 {
                    s * w.powf(e) / mu
                } else {
                    f64::NAN
                }
            } else {
                s
            };
            (v, 0.0)
        }
        PvTermKind::Kernel {
            kernel,
            bandwidth,
            flat_top,
            center,
        } => {
            let c = paper::weights(name(*kernel), *bandwidth, *flat_top);
            (
                paper::kernel_sum(r, om, &c, *center, t.scale),
                paper::multipower(r, om, &[2.0], t.scale) * (1 + 2 * bandwidth) as f64,
            )
        }
    }
}

/// Each row's outputs against the definitions on the returns `held(i)`
/// before it, at their final weights; the worst gap of each output.
fn worst_gaps(
    terms: &[PvTerm],
    steps: &[Step],
    held: impl Fn(usize) -> (Vec<f64>, Vec<f64>, f64),
) -> Vec<f64> {
    let mut worst = vec![0.0f64; terms.len() + 1];
    for (i, s) in steps.iter().enumerate() {
        let (r, om, n) = held(i);
        for (k, t) in terms.iter().enumerate() {
            let (want, scale) = definition(t, &r, &om);
            let g = gap(s.pred[k], want, scale);
            assert!(
                g.is_finite(),
                "row {i} term {k}: {} against {want}",
                s.pred[k]
            );
            worst[k] = worst[k].max(g);
        }
        worst[terms.len()] = worst[terms.len()].max(gap(s.pred[terms.len()], n, 0.0));
    }
    worst
}

/// One pass, unit weights, no decay: every row's outputs are the
/// definitions on the returns before it. Measured over three seeds (ulps,
/// of the larger of the value and `(2H + 1) Σ R²` for a kernel sum): at
/// most 3 (the quarticity's powers), the kernel sums under 1.
#[test]
fn one_pass_is_the_definition_on_every_prefix() {
    let terms = terms();
    for seed in [1, 2, 3] {
        let r = noisy_day(600, seed);
        let mut m = PowerVariation::new(cfg(1, terms.clone(), f64::INFINITY)).unwrap();
        let steps = run(&mut m, &unit_rows(&r));
        let worst = worst_gaps(&terms, &steps, |i| {
            (r[..i].to_vec(), vec![1.0; i], i as f64)
        });
        eprintln!("one pass, seed {seed}: {worst:?}");
        for (k, w) in worst.iter().enumerate() {
            assert!(*w <= 4.0, "output {k}: {w} ulps ({worst:?})");
        }
    }
}

/// Under a decay, on an irregular clock with uneven weights: the
/// definitions at each return's weight decayed by its age taken in one
/// power. The online form multiplies by each row's factor, so its error
/// grows with the rows a half-life holds: measured 43 to 85 ulps on the
/// multipower terms and `n`, 4 to 11 on the kernel sums (read against
/// their scale), at a half-life of 50 rows over 800.
#[test]
fn decay_is_the_weighted_definition() {
    let terms = terms();
    let r = noisy_day(800, 4);
    let h = 50.0;
    let mut s = 9;
    let rows: Vec<Row> = r
        .iter()
        .map(|&x| (-lcg(&mut s).ln(), vec![Some(x)], 0.5 + lcg(&mut s)))
        .collect();
    let mut clock = vec![0.0f64; rows.len()];
    for i in 1..rows.len() {
        clock[i] = clock[i - 1] + rows[i].0;
    }
    let mut m = PowerVariation::new(cfg(1, terms.clone(), h)).unwrap();
    let steps = run(&mut m, &rows);
    let worst = worst_gaps(&terms, &steps, |i| {
        if i == 0 {
            return (vec![], vec![], 0.0);
        }
        let om: Vec<f64> = (0..i)
            .map(|j| rows[j].2 * (-std::f64::consts::LN_2 * (clock[i - 1] - clock[j]) / h).exp())
            .collect();
        let n = paper::kish(&om);
        (r[..i].to_vec(), om, n)
    });
    eprintln!("decay: {worst:?}");
    for (k, w) in worst.iter().enumerate() {
        assert!(*w <= 128.0, "output {k}: {w} ulps ({worst:?})");
    }
}

/// A window of `W` rows: the definitions on the returns of the last `W`
/// rows, every term whose returns are all inside, from 1 row up. Measured:
/// at most 3 ulps, the kernel sums under 1.
#[test]
fn a_window_of_rows_is_the_definition_on_its_returns() {
    let terms = terms();
    let r = noisy_day(500, 5);
    for w in [1usize, 2, 3, 7, 50, 400] {
        let mut c = cfg(1, terms.clone(), f64::INFINITY);
        c.window_rows = Some(w);
        let mut m = PowerVariation::new(c).unwrap();
        let steps = run(&mut m, &unit_rows(&r));
        let worst = worst_gaps(&terms, &steps, |i| {
            let lo = i.saturating_sub(w);
            (r[lo..i].to_vec(), vec![1.0; i - lo], (i - lo) as f64)
        });
        eprintln!("window {w}: {worst:?}");
        for (k, g) in worst.iter().enumerate() {
            assert!(*g <= 4.0, "window {w}, output {k}: {g} ulps ({worst:?})");
        }
    }
}

/// A window of the clock: a row reads the rows of `(t − D, t]` of the row
/// before it (`Right`), or `[t − D, t]` (`Both`), on stamps that land
/// exactly on the window's edge. Measured: at most 3 ulps.
#[test]
fn a_window_of_the_clock_is_the_definition_on_its_returns() {
    let terms = terms();
    let r = noisy_day(400, 6);
    let mut s = 21;
    let steps_d: Vec<f64> = (0..r.len())
        .map(|_| [0.25, 0.5, 1.0, 2.0][(lcg(&mut s) * 4.0) as usize])
        .collect();
    let mut clock = vec![0.0f64; r.len()];
    let mut own = 0.0;
    for i in 0..r.len() {
        own += steps_d[i];
        clock[i] = own;
    }
    for closed in [WindowClosed::Right, WindowClosed::Both] {
        let mut c = cfg(1, terms.clone(), f64::INFINITY);
        c.window_clock = Some(5.0);
        c.closed = closed;
        let mut m = PowerVariation::new(c).unwrap();
        let rows: Vec<Row> = (0..r.len())
            .map(|i| (steps_d[i], vec![Some(r[i])], 1.0))
            .collect();
        let steps = run(&mut m, &rows);
        let worst = worst_gaps(&terms, &steps, |i| {
            if i == 0 {
                return (vec![], vec![], 0.0);
            }
            // The window at the row's own stamp (hard rule 8): the rows
            // that have left by then are out of the row's read.
            let now = clock[i];
            let lo = (0..i)
                .find(|&j| match closed {
                    WindowClosed::Right => now - clock[j] < 5.0,
                    _ => now - clock[j] <= 5.0,
                })
                .unwrap_or(i);
            (r[lo..i].to_vec(), vec![1.0; i - lo], (i - lo) as f64)
        });
        eprintln!("clock window {closed:?}: {worst:?}");
        for (k, g) in worst.iter().enumerate() {
            assert!(*g <= 4.0, "{closed:?}, output {k}: {g} ulps ({worst:?})");
        }
    }
}

/// Normalized, the four multipower terms are `realized`'s `rv`, `bv`, `tv`
/// and `tq` (its definitions; its arithmetic takes cube roots where this
/// takes powers), one pass and at a half-life of 80 rows. `rv` and `bv`
/// are the same arithmetic on both sides, so the same bits. `tv` and `tq`
/// are held to a bound derived from both sides' rounding, each call to
/// `pow` or `cbrt` (the `libm` crate's) within `LIBM` units of `u`:
///
/// - `tv`: `realized`'s three cube roots, the triple, its square, the
///   weight, the read and the scale, `6 LIBM + 8`; this one's three powers,
///   two products, the weight, the read and the factor, `3 LIBM + 5`;
/// - `tq`: `12 LIBM + 15` (the triple to the fourth, and the weight it is
///   multiplied by) and `3 LIBM + 6`;
/// - the factors, this one's `1 / Π μ_p` against `realized`'s correctly
///   rounded constant: their gap, read directly;
/// - under the decay, both sides decay the same sums by the same factor,
///   but sums that differ in their last bits round the product apart, `u`
///   a side a row ([`crate::oracle::decayed_error`]). The factor is the
///   platform's `exp2`, so where those roundings fall is the platform's:
///   Windows Server 2022 read 12 and 18 ulps where the bound of 16 measured
///   on macOS stood.
///
/// Measured on aarch64 (macOS), the largest share of its bound: `tv` 0.083
/// and `tq` 0.092 one pass, 0.056 and 0.087 under the decay.
#[test]
fn normalized_terms_are_realized_measures() {
    use crate::oracle::{LIBM, U, decayed_error, up};
    let (t, q) = (2.0 / 3.0, 4.0 / 3.0);
    let terms = vec![
        mp(&[2.0], 1, true),
        mp(&[1.0, 1.0], 1, true),
        mp(&[t, t, t], 1, true),
        mp(&[q, q, q], 1, true),
    ];
    // Each factor as this model forms it, against `realized`'s.
    let factor = |p: f64| {
        let mu: f64 = [p; 3]
            .iter()
            .map(|&p| series::abs_normal_moment(p))
            .product();
        1.0 / mu
    };
    let gaps = [
        (factor(t) - crate::TV_SCALE).abs() / crate::TV_SCALE,
        (factor(q) - crate::TQ_SCALE).abs() / crate::TQ_SCALE,
    ];
    let r = noisy_day(1_000, 7);
    let rows = unit_rows(&r);
    for h in [f64::INFINITY, 80.0] {
        let mut a = PowerVariation::new(cfg(1, terms.clone(), h)).unwrap();
        let mut b = crate::Realized::new(crate::RealizedCfg {
            n_targets: 1,
            decay: Decay::Halflife(h),
            min_weight: 0.0,
            window_rows: None,
            window_clock: None,
            closed: WindowClosed::Right,
            lm_window_rows: None,
            lm_alpha: crate::REALIZED_LM_ALPHA,
            max_state_bytes: None,
        })
        .unwrap();
        let (mut xs, mut zs) = (Vec::new(), Vec::new());
        for (d, y, w) in &rows {
            xs.push(a.step(&[], y, *d, *w).pred);
            zs.push(b.step(&[], y, *d, *w).pred);
        }
        let mut worst = [0.0f64; 2];
        for (k, terms) in [(2usize, 9.0 * LIBM + 13.0), (3, 15.0 * LIBM + 21.0)] {
            let decay = decayed_error(rows.iter().zip(&zs).map(|((d, _, _), z)| {
                let v = if z[k].is_finite() { z[k] } else { 0.0 };
                // A factor of 1 is no decay: neither side multiplies.
                let f = Decay::Halflife(h).factor(*d);
                (v, f, if f == 1.0 { 0.0 } else { U })
            }));
            for (i, (x, z)) in xs.iter().zip(&zs).enumerate() {
                if x[k] == z[k] {
                    continue;
                }
                let rho = gaps[k - 2] + terms * U;
                // Both sides' decay roundings, each bounded by the one run.
                let bound = (rho * z[k].abs() + 2.0 * decay[i]) * up(8);
                let share = (x[k] - z[k]).abs() / bound;
                assert!(
                    share <= 1.0,
                    "h {h}, row {i}, output {k}: {} against {}, past {bound}",
                    x[k],
                    z[k]
                );
                worst[k - 2] = worst[k - 2].max(share);
            }
        }
        // `realized` multiplies BV by `NW / PW` (review 2026-12-11, VOL-03 /
        // FABLE-B F6), whereas `power_variation` emits the unscaled sum.
        let (mut nw, mut pw) = (0.0f64, 0.0f64);
        for (i, ((d, _, w), (x, z))) in rows.iter().zip(xs.iter().zip(&zs)).enumerate() {
            assert_eq!(x[0].to_bits(), z[0].to_bits(), "h {h}, row {i} rv");
            if pw > 0.0 && x[1] != 0.0 {
                let want = x[1] * (nw / pw);
                assert!(
                    gap(want, z[1], 0.0) <= 4.0,
                    "h {h}, row {i} bv: {want} against {}",
                    z[1]
                );
            } else {
                assert_eq!(x[1].to_bits(), z[1].to_bits(), "h {h}, row {i} bv");
            }
            let f = Decay::Halflife(h).factor(*d);
            nw = f * nw + *w;
            pw = f * pw + if i >= 1 { *w } else { 0.0 };
        }
        eprintln!("against realized, half-life {h}: shares of the bounds {worst:?}");
    }
}

/// `μ_p` against the constants `realized` holds, correctly rounded from 40
/// digits: `μ_1^-2 = π/2`, `μ_{2/3}^-3`, `μ_{4/3}^-3`. Measured (ulps, the
/// power's own roundings included): 3, 5 and 7.
#[test]
fn the_moments_are_the_normals() {
    let m = series::abs_normal_moment;
    assert!(gap(m(1.0).powi(-2), crate::BV_SCALE, 0.0) <= 4.0);
    assert!(gap(m(2.0 / 3.0).powi(-3), crate::TV_SCALE, 0.0) <= 8.0);
    assert!(gap(m(4.0 / 3.0).powi(-3), crate::TQ_SCALE, 0.0) <= 12.0);
    assert_eq!((m(2.0), m(4.0), m(6.0)), (1.0, 3.0, 15.0));
}

/// A save at any point goes on to the bit: two targets, an absent return,
/// uneven weights, under a decay and under each window.
#[test]
fn a_saved_state_goes_on_to_the_bit() {
    let (r0, r1) = (noisy_day(300, 12), noisy_day(300, 13));
    let mut s = 3;
    let rows: Vec<Row> = (0..r0.len())
        .map(|i| {
            (
                [0.5, 1.0, 1.5][(lcg(&mut s) * 3.0) as usize],
                vec![Some(r0[i]), (i % 7 != 2).then_some(r1[i])],
                0.5 + lcg(&mut s),
            )
        })
        .collect();
    let forms: [(f64, Option<usize>, Option<f64>); 3] = [
        (40.0, None, None),
        (f64::INFINITY, Some(30), None),
        (f64::INFINITY, None, Some(12.0)),
    ];
    for (h, wr, wc) in forms {
        for cut in [0, 1, 2, 3, 4, 97, 250] {
            let mut c = cfg(2, terms(), h);
            (c.window_rows, c.window_clock) = (wr, wc);
            let mut m = PowerVariation::new(c).unwrap();
            run(&mut m, &rows[..cut]);
            let bytes = rmp_serde::to_vec(&m.state()).unwrap();
            let mut back =
                PowerVariation::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            assert_eq!(m, back);
            for (d, y, w) in &rows[cut..] {
                let a = m.step(&[], y, *d, *w);
                let b = back.step(&[], y, *d, *w);
                assert_eq!(bits(&a.pred), bits(&b.pred), "cut {cut}");
                assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits());
            }
            assert_eq!(m, back, "cut {cut}");
        }
    }
}

/// A row of weight 0 learns nothing (hard rule 9): without a decay, the
/// rows after it read what they read without it, to the bit, under a
/// window too.
#[test]
fn a_row_of_weight_zero_learns_nothing() {
    let r = noisy_day(300, 14);
    let rows: Vec<Row> = r
        .iter()
        .enumerate()
        .map(|(i, &x)| (1.0, vec![Some(x)], if i % 5 == 3 { 0.0 } else { 1.0 }))
        .collect();
    let kept: Vec<Row> = rows.iter().filter(|r| r.2 > 0.0).cloned().collect();
    for wr in [None, Some(9)] {
        let mut c = cfg(1, terms(), f64::INFINITY);
        c.window_rows = wr;
        let mut a = PowerVariation::new(c.clone()).unwrap();
        let mut b = PowerVariation::new(c).unwrap();
        let sa: Vec<Step> = run(&mut a, &rows)
            .into_iter()
            .zip(&rows)
            .filter(|(_, r)| r.2 > 0.0)
            .map(|(s, _)| s)
            .collect();
        let sb = run(&mut b, &kept);
        for (x, y) in sa.iter().zip(&sb) {
            assert_eq!(bits(&x.pred), bits(&y.pred), "window {wr:?}");
        }
    }
}

/// An absent return is its own series' alone: its terms reach across the
/// row, so the target reads what a model of its present returns reads.
#[test]
fn an_absent_return_is_skipped_by_its_own_series_alone() {
    let (r0, r1) = (noisy_day(300, 15), noisy_day(300, 16));
    let rows: Vec<Row> = (0..r0.len())
        .map(|i| (1.0, vec![Some(r0[i]), (i % 4 != 1).then_some(r1[i])], 1.0))
        .collect();
    let alone: Vec<Row> = rows
        .iter()
        .filter_map(|(d, y, w)| y[1].map(|x| (*d, vec![Some(x)], *w)))
        .collect();
    let t = terms().len() + 1;
    let mut both = PowerVariation::new(cfg(2, terms(), f64::INFINITY)).unwrap();
    let mut one = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    let a: Vec<Step> = run(&mut both, &rows)
        .into_iter()
        .zip(&rows)
        .filter(|(_, r)| r.1[1].is_some())
        .map(|(s, _)| s)
        .collect();
    let b = run(&mut one, &alone);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(bits(&x.pred[t..]), bits(&y.pred));
    }
}

/// Out of sample: a row's own return moves none of its outputs; the next
/// row's do. `predict_with` reads what the step reads.
#[test]
fn a_row_reports_from_the_returns_before_it() {
    let r = noisy_day(200, 17);
    let mut a = PowerVariation::new(cfg(1, terms(), 30.0)).unwrap();
    let mut b = a.clone();
    run(&mut a, &unit_rows(&r[..100]));
    run(&mut b, &unit_rows(&r[..100]));
    let p = a.predict_with(&[], &[Some(5.0)], 1.0);
    let x = a.step(&[], &[Some(5.0)], 1.0, 1.0);
    let y = b.step(&[], &[Some(-0.001)], 1.0, 1.0);
    assert_eq!(bits(&x.pred), bits(&y.pred));
    assert_eq!(bits(&p.pred), bits(&x.pred));
    let x2 = a.step(&[], &[Some(0.0)], 1.0, 1.0);
    let y2 = b.step(&[], &[Some(0.0)], 1.0, 1.0);
    assert_ne!(bits(&x2.pred), bits(&y2.pred));
}

/// A target under `min_weight` reports `NaN` on every output, `n` too; the
/// other target is gated by its own weight.
#[test]
fn min_weight_gates_each_series_on_its_own_weight() {
    let mut c = cfg(2, terms(), f64::INFINITY);
    c.min_weight = 3.0;
    let mut m = PowerVariation::new(c).unwrap();
    let t = terms().len() + 1;
    for i in 0..6 {
        let s = m.step(&[], &[Some(0.01), (i < 2).then_some(0.02)], 1.0, 1.0);
        assert_eq!(s.pred[..t].iter().all(|x| x.is_nan()), i < 3, "row {i}");
        assert!(s.pred[t..].iter().all(|x| x.is_nan()), "row {i}");
    }
}

/// `n` is the count of returns, Kish's count under a decay, and the state
/// holds the numbers its byte count says, a window's rows included.
#[test]
fn n_is_the_count_and_the_state_is_the_bytes_it_says() {
    let r = noisy_day(400, 18);
    let t = terms().len();
    let mut m = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    let steps = run(&mut m, &unit_rows(&r));
    assert_eq!(steps[399].pred[t], 399.0);
    let counted = |m: &PowerVariation| {
        8 * (1 + m.series.iter().map(Series::numbers).sum::<usize>()) as u64
            + m.window
                .as_ref()
                .map_or(0, |w| 32 + 16 * w.rows.len() as u64)
    };
    assert_eq!(counted(&m), m.bytes());
    let mut c = cfg(1, terms(), f64::INFINITY);
    c.window_rows = Some(40);
    let mut w = PowerVariation::new(c).unwrap();
    run(&mut w, &unit_rows(&r));
    assert_eq!(counted(&w), w.bytes());
    assert_eq!(w.bytes(), w.cfg.fixed_bytes(&w.plan));
}

/// The settings each refusal names, and a window past the cap is refused
/// naming the largest that fits, which is accepted.
#[test]
fn the_settings_are_checked() {
    let refused = |c: PowerVariationCfg, says: &str| {
        let e = PowerVariation::new(c).unwrap_err();
        assert!(e.contains(says), "{e}");
    };
    refused(cfg(1, vec![], f64::INFINITY), "at least one term");
    refused(cfg(0, terms(), f64::INFINITY), "at least one target");
    refused(cfg(1, vec![mp(&[], 1, false)], f64::INFINITY), "no powers");
    refused(
        cfg(1, vec![mp(&[1.0, 0.0], 1, false)], f64::INFINITY),
        "above 0",
    );
    refused(
        cfg(1, vec![mp(&[2.0], 0, false)], f64::INFINITY),
        "at least 1, but it is 0",
    );
    refused(
        cfg(1, vec![mp(&[2.0], 2, true)], f64::INFINITY),
        "normalized at a scale",
    );
    refused(
        cfg(
            1,
            vec![ker(PvKernel::Parzen, 0, true, false, 1)],
            f64::INFINITY,
        ),
        "flat-top",
    );
    refused(
        cfg(
            1,
            vec![ker(PvKernel::Parzen, 1 << 20, false, false, 2)],
            f64::INFINITY,
        ),
        "reaches back",
    );
    let mut c = cfg(1, terms(), 10.0);
    c.window_rows = Some(5);
    refused(c, "takes no decay");
    let mut c = cfg(2, terms(), f64::INFINITY);
    c.window_rows = Some(100_000);
    let e = PowerVariation::new(c.clone()).unwrap_err();
    let fits: usize = e
        .split("largest window_rows that fits is ")
        .nth(1)
        .and_then(|s| s.split('.').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("{e}"));
    c.window_rows = Some(fits);
    PowerVariation::new(c.clone()).unwrap();
    c.window_rows = Some(fits + 1);
    PowerVariation::new(c).unwrap_err();
}

/// A restored state of the wrong shape is refused, not read.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    run(&mut m, &unit_rows(&noisy_day(50, 19)));
    let mut bad = m.clone();
    bad.cfg.terms.pop();
    let e = PowerVariation::restore(&bad.state())
        .unwrap_err()
        .to_string();
    assert!(e.contains("wrong shape"), "{e}");
    let mut bad = m.clone();
    bad.cfg.n_targets = 2;
    assert!(PowerVariation::restore(&bad.state()).is_err());
}

/// A clock window holds the rows its span has, so it is checked as they go
/// in: past half the cap a warning, once; the row that would pass the cap
/// is not learned, nor any after it, and the overrun is reported.
#[test]
fn a_clock_window_is_held_to_its_cap_as_the_rows_go_in() {
    let r = noisy_day(400, 20);
    let mut c = cfg(1, terms(), f64::INFINITY);
    c.window_clock = Some(1.0e9);
    let fixed = PowerVariation::new(c.clone()).unwrap().bytes();
    let row = PowerVariation::window_row_bytes(&Plan::of(&c.terms), 1, true);
    c.max_state_bytes = Some(fixed + 100 * row);
    let mut m = PowerVariation::new(c).unwrap();
    let mut warned = None;
    for (i, row) in unit_rows(&r).iter().enumerate() {
        m.step(&[], &row.1, row.0, row.2);
        if let Some(w) = m.take_state_warning() {
            assert!(warned.replace(i).is_none(), "warned twice");
            assert!(2 * w.0 > w.1);
        }
    }
    assert_eq!(m.window_len(), 100);
    let (over, cap) = m.state_over_cap().expect("over the cap");
    assert!(over > cap && m.bytes() <= cap);
    assert!(warned.is_some_and(|i| i < 100));
}

/// Bipower's test statistic made of the normalized terms, as `realized`'s
/// `bns` is: `Z = √n (1 − BV/RV) / √(ϑ max(1, TQ/BV²))`, `n` the target's
/// count. It is N(0, 1) without jumps under a decay, at a constant weight
/// below 1 and at unequal weights in a window, not only at unit weights,
/// only where the normalized quarticity is scaled by the period's weight
/// `W`, as `realized`'s `tq` is (Fable's W13 review, B1): `1 − BV/RV` has
/// variance `ϑ Σw² / (Σw)²` at a constant volatility, so `√n` is Kish's
/// count, and `TQ/BV²` is 1 there only with `TQ`'s factor `W`. With Kish's
/// count in `TQ` too the sd is about 1/√(1 + λ) under a decay and 0.5 at a
/// weight of 0.25; with the count of returns in front under a window of
/// weights from 0.1 to 1.9, about 1.19. Its law is the oracle: the
/// simulated null over enough streams to resolve a 1% test's size.
fn pv_null(
    c: &PowerVariationCfg,
    n: usize,
    reps: u64,
    weight: impl Fn(usize) -> f64,
) -> (f64, f64) {
    let mut zs = Vec::with_capacity(reps as usize);
    for rep in 0..reps {
        let mut s = 0x5EED_0000 + rep;
        let mut m = PowerVariation::new(c.clone()).unwrap();
        let mut p = Vec::new();
        for t in 0..n {
            let r = 0.001 * normal(&mut s);
            p = m.step(&[], &[Some(r)], 1.0, weight(t)).pred;
        }
        let (rv, bv, tq, k) = (p[0], p[1], p[2], p[3]);
        zs.push(k.sqrt() * (1.0 - bv / rv) / (crate::BNS_THETA * (tq / (bv * bv)).max(1.0)).sqrt());
    }
    let k = zs.len() as f64;
    let mean = zs.iter().sum::<f64>() / k;
    let sd = (zs.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / (k - 1.0)).sqrt();
    let size = zs.iter().filter(|z| **z > 2.326).count() as f64 / k;
    (sd, size)
}

fn check_pv_null(reps: u64, sd_tol: f64, size: (f64, f64)) {
    let q = 4.0 / 3.0;
    let terms = vec![
        mp(&[2.0], 1, true),
        mp(&[1.0, 1.0], 1, true),
        mp(&[q, q, q], 1, true),
    ];
    let decayed = cfg(1, terms.clone(), 100.0);
    let plain = cfg(1, terms.clone(), f64::INFINITY);
    let mut windowed = cfg(1, terms, f64::INFINITY);
    windowed.window_rows = Some(1_000);
    type Case<'a> = (&'a str, &'a PowerVariationCfg, usize, fn(usize) -> f64);
    let cases: [Case; 3] = [
        ("half-life 100", &decayed, 1_500, |_| 1.0),
        ("weight 0.25", &plain, 1_000, |_| 0.25),
        ("window, weights 0.1 to 1.9", &windowed, 1_500, |t| {
            1.0 + 0.9 * (std::f64::consts::TAU * t as f64 / 400.0).sin()
        }),
    ];
    for (name, c, n, w) in cases {
        let (sd, share) = pv_null(c, n, reps, w);
        eprintln!("{name}: sd {sd:.4}, size {share:.4}");
        assert!((sd - 1.0).abs() < sd_tol, "{name}: sd {sd}");
        assert!(share > size.0 && share < size.1, "{name}: size {share}");
    }
}

#[test]
#[ignore = "extended: a statistical test, 2,000 simulated streams"]
fn bipowers_statistic_from_the_normalized_terms_is_standard_normal() {
    check_pv_null(2_000, 0.06, (0.005, 0.02));
}

/// [`bipowers_statistic_from_the_normalized_terms_is_standard_normal`] at
/// 20,000 streams, where the size is resolved to 0.0008 and the sd to 0.005.
#[test]
#[ignore = "extended: 20,000 simulated streams"]
fn bipowers_statistic_from_the_normalized_terms_is_standard_normal_finely() {
    check_pv_null(20_000, 0.035, (0.008, 0.016));
}

/// Clock-window cap check: zero-weight rows at cap do not breach (`weight > 0.0`),
/// and expired rows are subtracted (`rows.len() - dropped + 1`) before judging the cap.
#[test]
fn clock_window_cap_zero_weight_and_eviction() {
    let mut c = cfg(1, vec![mp(&[2.0], 1, false)], f64::INFINITY);
    c.window_clock = Some(5.0);
    c.closed = WindowClosed::Right;
    let probe = PowerVariation::new(c.clone()).unwrap();
    let cap = PowerVariation::state_bytes(&probe.plan, 1, Some(4), true);
    c.max_state_bytes = Some(cap);
    let mut m = PowerVariation::new(c).unwrap();
    for i in 0..4 {
        m.stamp_next(Stamp::Raw(i as f64, 0.0));
        m.step(&[], &[Some(0.5)], 1.0, 1.0);
        assert_eq!(m.state_over_cap(), None);
    }
    // Zero-weight row at cap must NOT breach (`weight > 0.0`).
    let mut zero = m.clone();
    zero.stamp_next(Stamp::Raw(4.0, 0.0));
    zero.step(&[], &[Some(0.5)], 1.0, 0.0);
    assert_eq!(zero.state_over_cap(), None);

    // Positive-weight row at t = 10.0 evicts all 4 rows (`4 - 4 + 1 = 1 <= 4`) -> ADMITTED.
    m.stamp_next(Stamp::Raw(10.0, 0.0));
    m.step(&[], &[Some(0.5)], 7.0, 1.0);
    assert_eq!(m.state_over_cap(), None);
}

/// M4-9 (review 584): a centered kernel sum of returns far from a mean of
/// 0 is held to its own value, not to the scale `(2H + 1) Σ R²` of terms
/// that cancel. Its expansion `S − m̄ (A + B) + m̄² C` read in plain doubles
/// lost `(m̄/σ)²` of its digits on top of the products' own rounding:
/// relative errors of 9e-8 at a mean of `10⁴ σ` and 4e-4 at `10⁶ σ`
/// (replica). Read in double-double from the pairs the sums are, what is
/// left is the products' rounding: measured 4.9e-9 and 2.4e-5.
#[test]
fn a_centered_kernel_sum_far_from_zero_is_the_sum_about_the_mean() {
    let term = ker(PvKernel::Bartlett, 5, false, true, 1);
    let terms = vec![term.clone()];
    let mut s = 77;
    for level in [1e4, 1e6] {
        let r: Vec<f64> = (0..2000).map(|_| level + normal(&mut s)).collect();
        let mut m = PowerVariation::new(cfg(1, terms.clone(), f64::INFINITY)).unwrap();
        let steps = run(&mut m, &unit_rows(&r));
        let last = steps.len() - 1;
        let (want, _) = definition(&term, &r[..last], &vec![1.0; last]);
        let got = steps[last].pred[0];
        let rel = (got - want).abs() / want.abs();
        eprintln!("mean {level:e}: {got} against {want}, relative {rel:e}");
        // the products' rounding, `ε (m̄/σ)²` over the rows' random walk,
        // with room; the plain read was 18 times it
        assert!(
            rel < 2e-8 * (level / 1e4).powi(2),
            "mean {level:e}: {rel:e}"
        );
    }
}

/// M4-8 (review 584): a session's edge or a capped gap (`clear_lags`) drops
/// the returns the next terms reach back to and keeps every sum: the first
/// return after it adds its square alone, to a power of 2 and to a kernel
/// sum's lag 0, and the first product, `K`-step return and lag reach back
/// only to the session's own returns.
#[test]
fn a_session_edge_drops_the_returns_before_it_and_keeps_the_sums() {
    let terms = vec![
        mp(&[2.0], 1, false),
        mp(&[1.0, 1.0], 1, false),
        ker(PvKernel::Bartlett, 3, false, false, 1),
        mp(&[2.0], 2, false),
    ];
    let r = noisy_day(200, 8);
    let mut m = PowerVariation::new(cfg(1, terms, f64::INFINITY)).unwrap();
    run(&mut m, &unit_rows(&r[..100]));
    let before = m.predict(&[], 1.0).pred;
    m.clear_lags();
    assert_eq!(
        bits(&m.predict(&[], 1.0).pred),
        bits(&before),
        "every sum kept"
    );
    m.step(&[], &[Some(r[100])], 1.0, 1.0);
    let one = m.predict(&[], 1.0).pred;
    let sq = r[100] * r[100];
    let near = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * b.abs();
    assert!(near(one[0], before[0] + sq));
    assert_eq!(one[1].to_bits(), before[1].to_bits(), "no product");
    assert!(near(one[2], before[2] + sq), "lag 0 alone");
    assert_eq!(one[3].to_bits(), before[3].to_bits(), "no 2-step return");
    m.step(&[], &[Some(r[101])], 1.0, 1.0);
    let two = m.predict(&[], 1.0).pred;
    assert!(near(two[1], before[1] + r[100].abs() * r[101].abs()));
    let s2 = r[100] + r[101];
    assert!(
        near(two[3], before[3] + s2 * s2 / 2.0),
        "the 2-step return of the session"
    );
}

/// An in-step target in a window reports the shared weight to the bit even
/// after a huge weight leaves (triggering compensated rebuild) or a missed
/// row ages out of the window; a target missing a row still inside the window
/// keeps its own weight.
#[test]
fn a_windowed_in_step_target_reports_the_shared_weight_exactly() {
    let terms = vec![mp(&[2.0], 1, false)];
    let mut c = cfg(2, terms, f64::INFINITY);
    c.window_rows = Some(4);
    let mut m = PowerVariation::new(c).unwrap();
    // Row 0 has a huge weight (1e20) and target 0 misses it; row 2 target 1
    // misses. When row 0 leaves on row 4, both `Window` and `Series` drop
    // 1e20 and target 0 is present on every row left in the window.
    let rows = [
        ([None, Some(0.1)], 1e20),
        ([Some(0.2), Some(0.2)], 0.1),
        ([Some(0.3), None], 0.2),
        ([Some(0.4), Some(0.4)], 0.3),
        ([Some(0.5), Some(0.5)], 0.4),
        ([Some(0.6), Some(0.6)], 0.5),
        ([Some(0.7), Some(0.7)], 0.6),
    ];
    for (i, (y, w)) in rows.iter().enumerate() {
        let step = m.step(&[], y, 1.0, *w);
        if i == 5 {
            // Window holds rows 1..=4: target 0 present on all 4, target 1 missed row 2.
            assert!(
                (step.n_eff - 1.0).abs() <= 1e-12,
                "huge weight rebuilt cleanly: {}",
                step.n_eff
            );
            assert_eq!(step.target_weight(0).to_bits(), step.n_eff.to_bits());
            assert!(step.target_weight(1) < step.n_eff - 0.1);
        }
        if i == 6 {
            // Window holds rows 2..=5; after row 6 it holds 3..=6 (both in step).
            assert_eq!(step.target_weight(0).to_bits(), step.n_eff.to_bits());
        }
    }
    // Window now holds rows 3..=6: both targets are in step.
    let mut tw = Vec::new();
    assert!(m.target_n_eff_into(&mut tw));
    assert_eq!(tw[0].to_bits(), m.n_eff().to_bits());
    assert_eq!(tw[1].to_bits(), m.n_eff().to_bits());
    let final_step = m.step(&[], &[Some(0.8), Some(0.8)], 1.0, 0.7);
    assert!(final_step.target_n_eff.is_empty());
    assert_eq!(
        final_step.target_weight(0).to_bits(),
        final_step.n_eff.to_bits()
    );
    assert_eq!(
        final_step.target_weight(1).to_bits(),
        final_step.n_eff.to_bits()
    );
}

/// A scale of 0 is refused for itself alone, not also as a reach past the
/// lag bound.
#[test]
fn a_scale_of_zero_is_refused_once() {
    let err = cfg(1, vec![mp(&[2.0], 0, false)], 10.0)
        .validate()
        .unwrap_err();
    assert!(err.contains("scale must be at least 1"), "{err}");
    assert!(!err.contains("reaches back"), "{err}");
}

/// A term written without a `scale` is one of the returns as they are.
#[test]
fn a_term_written_without_a_scale_is_read_at_scale_one() {
    #[derive(serde::Serialize)]
    struct NoScale {
        kind: PvTermKind,
    }
    let kind = mp(&[2.0], 3, false).kind;
    let bytes = rmp_serde::to_vec_named(&NoScale { kind: kind.clone() }).unwrap();
    let t: PvTerm = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(t, PvTerm { kind, scale: 1 });
}

/// A target reports one output a term and one for `n`, and the model that
/// many for each target.
#[test]
fn each_target_reports_its_terms_and_n() {
    let t = terms();
    assert_eq!(outputs_per_target(&t), t.len() + 1);
    let mut m = PowerVariation::new(cfg(3, t.clone(), f64::INFINITY)).unwrap();
    assert_eq!(m.n_outputs(), 3 * (t.len() + 1));
    let s = m.step(&[], &[Some(0.1), Some(0.2), Some(0.3)], 1.0, 1.0);
    assert_eq!(s.pred.len(), m.n_outputs());
}

/// A refusal names the term that is at fault by its place, from 1.
#[test]
fn a_refusal_names_its_term_from_one() {
    let e = PowerVariation::new(cfg(
        1,
        vec![mp(&[2.0], 1, false), mp(&[], 1, false)],
        f64::INFINITY,
    ))
    .unwrap_err();
    assert!(e.contains("term 2 has no powers"), "{e}");
}

/// A clock window is a finite span above 0: neither 0, a negative span nor
/// an infinite one, and any positive one.
#[test]
fn a_clock_window_is_a_finite_span_above_zero() {
    for d in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let mut c = cfg(1, terms(), f64::INFINITY);
        c.window_clock = Some(d);
        let e = PowerVariation::new(c).unwrap_err();
        assert!(e.contains("above 0, but it is"), "{d}: {e}");
    }
    for d in [f64::MIN_POSITIVE, 1e300] {
        let mut c = cfg(1, terms(), f64::INFINITY);
        c.window_clock = Some(d);
        PowerVariation::new(c).unwrap();
    }
}

/// The state's size is judged only once the settings have a size: a term
/// that reaches too far is refused for that alone, not also for the bytes
/// it would hold, and so is a model with no target.
#[test]
fn settings_without_a_size_are_not_also_refused_for_their_bytes() {
    let c = cfg(
        1,
        vec![ker(PvKernel::Bartlett, 1 << 20, false, false, 2)],
        f64::INFINITY,
    );
    let e = PowerVariation::new(c).unwrap_err();
    assert!(e.contains("reaches back"), "{e}");
    assert!(!e.contains("would hold"), "{e}");
    let mut c = cfg(0, terms(), f64::INFINITY);
    c.window_rows = Some(1_000_000);
    c.max_state_bytes = Some(100);
    let e = PowerVariation::new(c).unwrap_err();
    assert!(e.contains("at least one target"), "{e}");
    assert!(!e.contains("would hold"), "{e}");
}

/// A state exactly at the cap is accepted and one byte over refused. A cap
/// under the fixed part of a windowed state is refused for the returns the
/// terms reach back over, not for a window that cannot fit.
#[test]
fn the_cap_holds_the_state_to_the_byte() {
    let mut c = cfg(1, terms(), f64::INFINITY);
    let fixed = PowerVariation::new(c.clone()).unwrap().bytes();
    c.max_state_bytes = Some(fixed);
    PowerVariation::new(c.clone()).unwrap();
    c.max_state_bytes = Some(fixed - 1);
    let e = PowerVariation::new(c.clone()).unwrap_err();
    assert!(e.contains("would hold"), "{e}");
    c.window_rows = Some(3);
    c.max_state_bytes = Some(fixed);
    let e = PowerVariation::new(c).unwrap_err();
    assert!(e.contains("most of it the returns"), "{e}");
    assert!(!e.contains("largest window_rows"), "{e}");
}

/// A window's shared weight is the sum of the weights of its rows: weights
/// of `2^-53` beside 1 are each lost by a plain sum, and the pair keeps
/// them; and after a weight 1e40 and then one of 1e20 leave, the three
/// small ones left sum to 0.875.
#[test]
fn a_windows_weight_is_the_sum_of_its_rows_weights() {
    let tiny = libm::scalbn(1.0, -53);
    let one_row = vec![mp(&[2.0], 1, false)];
    let mut c = cfg(1, one_row.clone(), f64::INFINITY);
    c.window_rows = Some(5);
    let mut m = PowerVariation::new(c).unwrap();
    for w in [1.0, tiny, tiny, tiny, tiny] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 1.0 + libm::scalbn(1.0, -51));
    let mut c = cfg(1, one_row, f64::INFINITY);
    c.window_rows = Some(3);
    let mut m = PowerVariation::new(c).unwrap();
    for w in [1e40, 1e20, 0.5, 0.25, 0.125] {
        m.step(&[], &[Some(0.5)], 1.0, w);
    }
    assert_eq!(m.n_eff(), 0.875);
}

/// A window's bytes a row count every target's share: two targets hold the
/// numbers the count says.
#[test]
fn a_windows_bytes_count_every_targets_share_of_a_row() {
    let r = noisy_day(100, 31);
    let mut c = cfg(2, terms(), f64::INFINITY);
    c.window_rows = Some(20);
    let mut m = PowerVariation::new(c).unwrap();
    for &x in &r {
        m.step(&[], &[Some(x), Some(-x)], 1.0, 1.0);
    }
    let counted = 8 * (1 + m.series.iter().map(Series::numbers).sum::<usize>()) as u64
        + 32
        + 16 * m.window_len() as u64;
    assert_eq!(m.bytes(), counted);
}

/// Between a stamp handed for the next row and its step, a clock window's
/// weights read as of that stamp: the rows that have left by then are out
/// of `n_eff` and of each target's weight. The newest row's stamp is read
/// back, and there is none without a clock window.
#[test]
fn a_clock_window_reads_its_weights_at_the_handed_stamp() {
    let mut c = cfg(2, terms(), f64::INFINITY);
    let mut plain = PowerVariation::new(c.clone()).unwrap();
    plain.stamp_next(Stamp::Raw(0.0, 0.0));
    plain.step(&[], &[Some(0.1), Some(0.1)], 1.0, 1.0);
    assert_eq!(plain.last_stamp(), None);
    c.window_clock = Some(5.0);
    let mut m = PowerVariation::new(c).unwrap();
    assert_eq!(m.last_stamp(), None);
    for i in 0..3 {
        m.stamp_next(Stamp::Raw(f64::from(i), 0.0));
        m.step(&[], &[Some(0.1), Some(0.1)], 1.0, 1.0);
    }
    assert_eq!(m.last_stamp(), Some(Stamp::Raw(2.0, 0.0)));
    assert_eq!(m.n_eff(), 3.0);
    let read = |m: &PowerVariation| {
        let mut w = Vec::new();
        assert!(m.target_n_eff_into(&mut w));
        (m.n_eff(), w)
    };
    // At 6 the rows of 0 and 1 are 5 or more old, and the row of 2 is not.
    for (at, left) in [(5.0, 2.0), (6.0, 1.0), (100.0, 0.0)] {
        let mut ahead = m.clone();
        ahead.stamp_next(Stamp::Raw(at, 0.0));
        assert_eq!(read(&ahead), (left, vec![left, left]), "at {at}");
    }
}

/// A window sums its weight again from its rows only where taking a row
/// back would lose it: not as ordinary rows leave, and once as a weight of
/// 1e40 leaves a window of weights around 1.
#[test]
fn a_window_sums_its_weight_again_only_where_the_row_leaving_outweighs_the_rest() {
    let rebuilds = || WEIGHT_REBUILDS.with(std::cell::Cell::get);
    let mut c = cfg(1, vec![mp(&[2.0], 1, false)], f64::INFINITY);
    c.window_rows = Some(4);
    let mut m = PowerVariation::new(c).unwrap();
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

/// Under a decay, a row reports the weight of the rows before it, each
/// decayed by its age: `Σ w_j 2^(−(t − t_j) / h)` at the row before.
#[test]
fn the_weight_sum_under_a_decay_is_the_decayed_weight_of_the_rows_before() {
    let h = 7.0;
    let mut s = 41;
    let rows: Vec<(f64, f64)> = (0..60)
        .map(|_| (2.0 * lcg(&mut s), 0.2 + lcg(&mut s)))
        .collect();
    let mut m = PowerVariation::new(cfg(1, terms(), h)).unwrap();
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

fn a_clock_window_of(span: f64, closed: WindowClosed) -> PowerVariation {
    let mut c = cfg(1, terms(), f64::INFINITY);
    c.window_clock = Some(span);
    c.closed = closed;
    PowerVariation::new(c).unwrap()
}

fn feed(m: &mut PowerVariation, stamps: &[f64]) {
    for (i, &t) in stamps.iter().enumerate() {
        m.stamp_next(Stamp::Raw(t, 0.0));
        m.step(&[], &[Some(0.1 * (i + 1) as f64)], 1.0, 1.0);
    }
}

/// `predict_at` reads a clock window as the row's own step at that stamp
/// does, the rows that have left by then out of it, and without a clock
/// window it is `predict_with`.
#[test]
fn predict_at_reads_the_window_as_the_step_at_that_stamp_does() {
    let mut m = a_clock_window_of(5.0, WindowClosed::Right);
    feed(&mut m, &[0.0, 1.0, 2.0, 3.0]);
    let stamp = Stamp::Raw(6.5, 0.0);
    let p = m.predict_at(&[], &[], 1.0, stamp);
    let mut ahead = m.clone();
    ahead.stamp_next(stamp);
    let s = ahead.step(&[], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(p.n_eff, 2.0);
    assert_eq!(bits(&p.pred), bits(&s.pred));
    assert_ne!(bits(&p.pred), bits(&m.predict(&[], 1.0).pred));
    let mut plain = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    feed(&mut plain, &[0.0, 1.0, 2.0]);
    let a = plain.predict_at(&[], &[Some(1.0)], 1.0, stamp);
    let b = plain.predict_with(&[], &[Some(1.0)], 1.0);
    assert_eq!(bits(&a.pred), bits(&b.pred));
    assert_eq!(a.n_eff, 3.0);
}

/// What a clock window says of its state: the bytes it holds and their cap,
/// the bytes of a row, and the span whose rows it holds; a window of rows
/// or a decay says none of them.
#[test]
fn a_clock_window_tells_its_bytes_and_its_span() {
    let plain = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    assert_eq!(plain.held_state(), None);
    assert_eq!(plain.state_row_bytes(), None);
    assert!(plain.state_clock_span().is_none());
    for (closed, inclusive) in [(WindowClosed::Right, false), (WindowClosed::Both, true)] {
        let mut m = a_clock_window_of(5.0, closed);
        feed(&mut m, &[0.0, 1.0]);
        let row = PowerVariation::window_row_bytes(&m.plan, 1, true);
        assert_eq!(m.state_row_bytes(), Some(row));
        assert_eq!(
            m.held_state(),
            Some((m.bytes(), crate::clock_span::DEFAULT_STATE_BYTES))
        );
        m.set_state_cap(Some(12_345));
        assert_eq!(m.held_state(), Some((m.bytes(), 12_345)));
        let span = m.state_clock_span().unwrap();
        assert_eq!(span.span, 5.0);
        assert_eq!(span.span_ns, None);
        assert_eq!(span.inclusive, inclusive);
        assert!(!span.clears_on_gap);
    }
}

/// The half-of-the-cap warning is raised once a group, and not at all for a
/// group marked as warned already.
#[test]
fn a_group_already_warned_is_not_warned_again() {
    let row = PowerVariation::window_row_bytes(&Plan::of(&terms()), 1, true);
    let fixed = a_clock_window_of(1e9, WindowClosed::Right).bytes();
    for warned in [false, true] {
        let mut m = a_clock_window_of(1e9, WindowClosed::Right);
        m.set_state_cap(Some(fixed + 10 * row));
        assert!(!m.state_warned());
        if warned {
            m.mark_state_warned();
        }
        assert_eq!(m.state_warned(), warned);
        feed(&mut m, &(0..8).map(f64::from).collect::<Vec<_>>());
        assert_eq!(m.take_state_warning().is_some(), !warned);
        assert!(m.state_warned());
    }
}

/// A saved window whose rows do not fit its settings is refused: a row
/// numbered at or past the next, a row without its stamp under a clock
/// window, a clock window without its place, and more rows than the window
/// of rows holds. As saved, each restores.
#[test]
fn a_saved_window_of_rows_that_do_not_fit_is_refused() {
    let mut clocked = a_clock_window_of(5.0, WindowClosed::Right);
    feed(&mut clocked, &[0.0, 1.0, 2.0]);
    let mut c = cfg(1, terms(), f64::INFINITY);
    c.window_rows = Some(5);
    let mut counted = PowerVariation::new(c).unwrap();
    run(&mut counted, &unit_rows(&noisy_day(20, 5)));
    PowerVariation::restore(&clocked.state()).unwrap();
    PowerVariation::restore(&counted.state()).unwrap();
    let refused = |m: PowerVariation, what: &str| {
        let e = PowerVariation::restore(&m.state())
            .expect_err(what)
            .to_string();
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
}

/// The series are the targets and there are no features.
#[test]
fn the_series_are_the_targets_and_there_are_no_features() {
    let m = PowerVariation::new(cfg(3, terms(), f64::INFINITY)).unwrap();
    assert_eq!(m.n_targets(), 3);
    assert_eq!(m.n_features(), 0);
}

/// A target on every row of a window reports the window's weight to the
/// bit, even after a row it missed, of weight 1e15, has come and gone and
/// left its own running pair a last bit away from the window's.
#[test]
fn a_target_in_step_reports_the_windows_weight_after_a_row_it_missed_leaves() {
    let mut c = cfg(1, vec![mp(&[2.0], 1, false)], f64::INFINITY);
    c.window_rows = Some(3);
    let mut m = PowerVariation::new(c).unwrap();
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

/// The raw returns kept are the largest scale less one, and the state's
/// bytes are the sums, those returns and each scale's ring: for realized
/// variance at scale 3, `8 + 16·3 + 8·2 + 8·1`.
#[test]
fn a_scale_of_k_keeps_the_last_k_minus_one_returns() {
    let mut m = PowerVariation::new(cfg(1, vec![mp(&[2.0], 3, false)], f64::INFINITY)).unwrap();
    run(&mut m, &unit_rows(&noisy_day(20, 33)));
    assert_eq!(m.bytes(), 8 + 16 * 3 + 8 * 2 + 8);
    assert_eq!(m.series[0].numbers(), 2 * 3 + 2 + 1);
}

/// Under a decay the sum of squared weights forgets at `f²`, its
/// compensation with it: after weights near 1e8 and then 200 rows of weight
/// 1 at a half-life of one row, the count is Kish's of the weights as
/// decayed.
#[test]
fn the_count_under_a_decay_forgets_the_old_weights_entirely() {
    let mut s = 5;
    let mut ws: Vec<f64> = (0..20).map(|_| 1e8 * (1.0 + lcg(&mut s))).collect();
    ws.extend(std::iter::repeat_n(1.0, 200));
    let mut m = PowerVariation::new(cfg(1, vec![mp(&[2.0], 1, false)], 1.0)).unwrap();
    for &w in &ws {
        m.step(&[], &[Some(0.01)], 1.0, w);
    }
    let last = ws.len() - 1;
    let om: Vec<f64> = (0..ws.len())
        .map(|j| ws[j] * libm::exp2(-((last - j) as f64)))
        .collect();
    let want = paper::kish(&om);
    let got = m.predict(&[], 1.0).pred[1];
    assert!((got - want).abs() <= 1e-12 * want, "{got} against {want}");
}

/// Before any return, `n` is 0.
#[test]
fn before_any_return_the_count_is_zero() {
    let mut m = PowerVariation::new(cfg(1, terms(), f64::INFINITY)).unwrap();
    let s = m.step(&[], &[Some(0.01)], 1.0, 1.0);
    assert_eq!(s.pred[terms().len()], 0.0);
}

/// A target under `min_weight` reports one `NaN` for every output it has,
/// so each target's outputs sit at their own places.
#[test]
fn a_gated_target_reports_as_many_nans_as_outputs() {
    let mut c = cfg(2, terms(), f64::INFINITY);
    c.min_weight = 100.0;
    let mut m = PowerVariation::new(c).unwrap();
    let s = m.step(&[], &[Some(0.1), Some(0.2)], 1.0, 1.0);
    assert_eq!(s.pred.len(), m.n_outputs());
    assert!(s.pred.iter().all(|v| v.is_nan()));
}

/// A normalized term of powers summing under 2 scales by a negative power
/// of the weight: its definition on every prefix, `NaN` before a return.
#[test]
fn a_normalized_term_of_low_powers_is_the_definition() {
    let terms = vec![mp(&[0.5], 1, true), mp(&[0.5, 0.5], 1, true)];
    let r = noisy_day(100, 29);
    let mut m = PowerVariation::new(cfg(1, terms.clone(), f64::INFINITY)).unwrap();
    let steps = run(&mut m, &unit_rows(&r));
    assert!(steps[0].pred[..2].iter().all(|v| v.is_nan()));
    let worst = worst_gaps(&terms, &steps[1..], |i| {
        let n = i + 1;
        (r[..n].to_vec(), vec![1.0; n], n as f64)
    });
    for (k, w) in worst.iter().enumerate() {
        assert!(*w <= 8.0, "output {k}: {w} ulps ({worst:?})");
    }
}
