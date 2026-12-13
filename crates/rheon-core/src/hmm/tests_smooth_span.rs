//! `hmm`'s smoother on the clock (`smooth_span`, PLAN 538 on Fable's Q10):
//! each learned row `n`'s smoothed posterior given the rows learned before
//! the clock reached `p(n) + Δ` -- against batch forward-backward on that
//! prefix at fixed parameters, against the rows form one lag shorter on a
//! row clock to the bit (learning or not), and for its carrier, a break, a
//! save and load inside a span and the ring's cap.

use super::tests_522::{batch_fb_smoothed, given_cfg};
use super::*;
use crate::{ClockValue, OnlineModel, SmoothedRow, Stamp, State};

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// SplitMix64 normals.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut u = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        })
        .collect()
}

/// Two regimes, switching every 15 to 25 rows, two features.
fn regimes(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let e = noise(2 * n, seed);
    let mut state = 0.0;
    (0..n)
        .map(|i| {
            if i % 20 == 0 && e[i] > -0.5 {
                state = if state == 0.0 { 1.0 } else { 0.0 };
            }
            let m = if state == 0.0 { -1.5 } else { 1.5 };
            vec![m + e[2 * i], m + 0.8 * e[2 * i + 1]]
        })
        .collect()
}

fn fixed_cfg(extras: HmmCfgExtras) -> HmmCfg {
    let mut cfg = given_cfg(2, 2, HmmCovariance::Spherical, f64::INFINITY);
    cfg.learn = false;
    cfg.means = Some(vec![-1.5, -1.5, 1.5, 1.5]);
    cfg.covs = Some(vec![1.0, 1.5]);
    cfg.precision_prior = 1e-12;
    cfg.extras = Some(Box::new(extras));
    cfg
}

fn span_extras(span: f64) -> HmmCfgExtras {
    HmmCfgExtras {
        smooth_span: Some(span),
        ..Default::default()
    }
}

/// A run's closed values by the row that carried them.
fn run(m: &mut Hmm, xs: &[Vec<f64>], ds: &[f64], ws: &[f64]) -> Vec<(usize, Vec<SmoothedRow>)> {
    let mut out = vec![];
    for (t, x) in xs.iter().enumerate() {
        m.label_next(ClockValue::F64(t as f64));
        m.step(x, &[], ds[t], ws[t]);
        let mut got = vec![];
        assert!(m.take_span_smoothed(&mut got));
        if !got.is_empty() {
            out.push((t, got));
        }
    }
    out
}

/// At fixed parameters each value is batch forward-backward on the prefix
/// of rows learned before `p(n) + Δ`, read at `n`, on an irregular clock
/// with rows of weight 0: hmmlearn's `predict_proba(X[:j])[n]` written out
/// (the Python oracle runs hmmlearn itself). Measured 2026-12-11: within
/// 1.2e-12 over 400 values, the filter's posteriors in logs against the
/// batch pass's scaled ones, against the rows form's bound of 1e-11.
#[test]
fn each_value_is_forward_backward_on_the_prefix_before_its_span() {
    let n = 150;
    let xs = regimes(n, 5381);
    let pi = vec![0.9, 0.1, 0.1, 0.9];
    let means = vec![vec![-1.5, -1.5], vec![1.5, 1.5]];
    let vars = vec![1.0, 1.5];
    let ds: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                [1.0, 2.0, 0.5, 3.0][i % 4]
            }
        })
        .collect();
    let ws: Vec<f64> = (0..n)
        .map(|i| if i % 11 == 5 { 0.0 } else { 1.0 })
        .collect();
    let stamps: Vec<f64> = ds
        .iter()
        .scan(0.0, |c, d| {
            *c += d;
            Some(*c)
        })
        .collect();
    for span in [0.5, 4.0, 17.5] {
        let mut m = Hmm::new(fixed_cfg(span_extras(span))).unwrap();
        let got = run(&mut m, &xs, &ds, &ws);
        let learned: Vec<usize> = (0..n).filter(|&i| ws[i] > 0.0).collect();
        let mut checked = 0;
        let mut err: f64 = 0.0;
        for (carrier, vals) in &got {
            for v in vals {
                let ClockValue::F64(row) = v.label else {
                    unreachable!()
                };
                let row = row as usize;
                // The carrier: the first row of weight at least Δ past.
                let want_carrier = (row + 1..n)
                    .find(|&j| ws[j] > 0.0 && stamps[j] - stamps[row] >= span)
                    .unwrap();
                assert_eq!(*carrier, want_carrier);
                let prefix: Vec<Vec<f64>> = learned
                    .iter()
                    .filter(|&&j| stamps[j] < stamps[row] + span)
                    .map(|&j| xs[j].clone())
                    .collect();
                let at = learned.iter().position(|&j| j == row).unwrap();
                let want = batch_fb_smoothed(&prefix, &pi, &means, &vars, at);
                for (got, want) in v.coef.iter().zip(&want) {
                    err = err.max((got - want).abs());
                }
                checked += 1;
            }
        }
        eprintln!("span {span}: {checked} values, {err:.1e}");
        assert!(checked > 100, "{checked}");
        assert!(err < 1e-11, "span {span}: {err:e}");
    }
}

/// On a row clock `smooth_span = D` is `smooth_lag = D - 1` to the bit,
/// carried one row later, with every parameter learning and at fixed ones.
#[test]
fn a_span_of_d_is_a_lag_of_d_less_one_to_the_bit() {
    let n = 200;
    let xs = regimes(n, 5382);
    let ds: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1.0 }).collect();
    let ws = vec![1.0; n];
    for learn in [false, true] {
        for d in [2usize, 5, 30] {
            let cfg = |extras: HmmCfgExtras| {
                let mut c = if learn {
                    let mut c = given_cfg(2, 2, HmmCovariance::Full, 80.0);
                    c.extras = Some(Box::new(extras));
                    c
                } else {
                    fixed_cfg(extras)
                };
                c.min_weight = 0.0;
                c
            };
            let mut lag = Hmm::new(cfg(HmmCfgExtras {
                smooth_lag: Some(d - 1),
                ..Default::default()
            }))
            .unwrap();
            let mut span = Hmm::new(cfg(span_extras(d as f64))).unwrap();
            let got = run(&mut span, &xs, &ds, &ws);
            let mut buf = crate::Smoothed::default();
            let mut seen = 0;
            for (t, x) in xs.iter().enumerate() {
                lag.label_next(ClockValue::F64(t as f64));
                let step = lag.step(x, &[], ds[t], ws[t]);
                lag.smoothed_into(&mut buf);
                if !buf.emitted[0] || t + 1 == n {
                    continue;
                }
                let (_, vals) = got
                    .iter()
                    .find(|(c, _)| *c == t + 1)
                    .expect("carried one row later");
                let v = vals
                    .iter()
                    .find(|v| Some(v.label) == buf.label[0])
                    .expect("the same row");
                assert_eq!(bits(&v.coef), bits(&step.pred[6..8]), "learn {learn} d {d}");
                seen += 1;
            }
            assert!(seen > n - d - 5, "learn {learn} d {d}: {seen}");
        }
    }
}

/// A break that clears the ring closes every row still open first, with
/// what the ring holds: each learned row is emitted once.
#[test]
fn a_break_closes_the_open_rows() {
    let n = 60;
    let xs = regimes(n, 5383);
    let ds: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1.0 }).collect();
    let mut m = Hmm::new(fixed_cfg(span_extras(10.0))).unwrap();
    let mut labels = vec![];
    for (t, x) in xs.iter().enumerate() {
        if t == 30 {
            m.clear_lags();
            let mut got = vec![];
            m.take_span_smoothed(&mut got);
            assert_eq!(got.len(), 10, "the ten rows open at the break");
            assert!(got.iter().all(|v| v.coef.iter().all(|p| p.is_finite())));
            labels.extend(got.iter().map(|v| v.label));
        }
        m.label_next(ClockValue::F64(t as f64));
        m.step(x, &[], ds[t], 1.0);
        let mut got = vec![];
        m.take_span_smoothed(&mut got);
        labels.extend(got.iter().map(|v| v.label));
    }
    let want: Vec<ClockValue> = (0..n - 10).map(|t| ClockValue::F64(t as f64)).collect();
    assert_eq!(labels, want);
}

/// A state saved inside a span goes on to the bit and re-saves its bytes.
#[test]
fn a_state_saved_inside_a_span_goes_on_to_the_bit() {
    let n = 160;
    let xs = regimes(n, 5384);
    let ds: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1.5 }).collect();
    let ws = vec![1.0; n];
    let cfg = || {
        let mut c = given_cfg(2, 2, HmmCovariance::Full, 60.0);
        c.extras = Some(Box::new(span_extras(9.0)));
        c
    };
    let mut whole = Hmm::new(cfg()).unwrap();
    let all = run(&mut whole, &xs, &ds, &ws);
    let cut = 77;
    let mut first = Hmm::new(cfg()).unwrap();
    let mut got = run(&mut first, &xs[..cut], &ds[..cut], &ws[..cut]);
    let bytes = rmp_serde::to_vec_named(&first.state()).unwrap();
    let state: State = rmp_serde::from_slice(&bytes).unwrap();
    let mut loaded = Hmm::restore(&state).unwrap();
    assert_eq!(rmp_serde::to_vec_named(&loaded.state()).unwrap(), bytes);
    for (t, x) in xs[cut..].iter().enumerate() {
        loaded.label_next(ClockValue::F64((t + cut) as f64));
        loaded.step(x, &[], ds[t + cut], 1.0);
        let mut v = vec![];
        loaded.take_span_smoothed(&mut v);
        if !v.is_empty() {
            got.push((t + cut, v));
        }
    }
    assert_eq!(got.len(), all.len());
    for ((ra, a), (rb, b)) in got.iter().zip(&all) {
        assert_eq!(ra, rb);
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.label, y.label);
            assert_eq!(bits(&x.coef), bits(&y.coef));
        }
    }
}

/// The ring is held to the group's cap: a warning past half of it, once;
/// past it the row is not taken, the model learns no row after it, and
/// says so.
#[test]
fn the_ring_warns_at_half_its_cap_and_refuses_past_it() {
    let n = 400;
    let xs = regimes(n, 5385);
    let mut m = Hmm::new(fixed_cfg(span_extras(1e9))).unwrap();
    let per = HmmSmoother::span_bytes(2, 1, false) - HmmSmoother::span_bytes(2, 0, false);
    let base = HmmSmoother::span_bytes(2, 0, false);
    m.set_cap_for_test(base + 50 * per);
    let mut warned = 0;
    for (t, x) in xs.iter().enumerate() {
        m.step(x, &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
        if let Some((b, cap)) = m.take_state_warning() {
            assert!(2 * b > cap);
            warned += 1;
        }
        if m.state_over_cap().is_some() {
            break;
        }
        let (held, cap) = m.held_state().unwrap();
        assert!(held <= cap);
    }
    assert_eq!(warned, 1);
    let (b, cap) = m.state_over_cap().unwrap();
    assert!(b > cap);
    assert_eq!(m.state_row_bytes(), Some(per));
}

/// A span that is not a positive number, and both smoothers at once, are
/// refused.
#[test]
fn the_span_forms_refusals() {
    for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        let e = Hmm::new(fixed_cfg(span_extras(bad))).err().unwrap();
        assert!(e.contains("smooth_span must be a positive number"), "{e}");
    }
    let e = Hmm::new(fixed_cfg(HmmCfgExtras {
        smooth_lag: Some(3),
        smooth_span: Some(3.0),
        ..Default::default()
    }))
    .err()
    .unwrap();
    assert!(e.contains("Leave one of them out"), "{e}");
}

/// Exact nanosecond comparison on temporal clocks closes exact `D - E` ties
/// while keeping 1 ns before open.
#[test]
fn temporal_embargo_tie_uses_exact_nanoseconds() {
    let xs = regimes(4, 7400);
    for (span_s, delay_s, diff_ns) in [
        (1.1_f64, 0.2_f64, 900_000_000_i128),
        (0.9_f64, 0.3_f64, 600_000_000_i128),
        (1.2_f64, 0.2_f64, 1_000_000_000_i128),
    ] {
        for (delta_ns, expect_closed) in [(-1_i128, false), (0, true), (1, true)] {
            let mut m = Hmm::new(fixed_cfg(span_extras(span_s))).unwrap();
            m.stamp_next(Stamp::Ns(0));
            m.label_next(ClockValue::F64(0.0));
            m.step(&xs[0], &[], 0.0, 1.0);
            m.span_close_at_ns(Stamp::Ns(diff_ns + delta_ns), delay_s, Some(diff_ns));
            let mut got = Vec::new();
            m.take_span_smoothed(&mut got);
            assert_eq!(
                !got.is_empty(),
                expect_closed,
                "span={span_s} delay={delay_s} delta_ns={delta_ns}"
            );
        }
    }
}

/// `span_close_all` closes every open row and `push_span_closed` carries
/// them onto a fresh model.
#[test]
fn span_close_all_drains_and_carries_across_reset() {
    let xs = regimes(12, 7301);
    let mut m = Hmm::new(fixed_cfg(span_extras(100.0))).unwrap();
    for (r, x) in xs.iter().enumerate() {
        m.stamp_next(Stamp::from(r as f64));
        m.label_next(ClockValue::F64(r as f64));
        m.step(x, &[], if r == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    m.span_close_all();
    let mut closed = Vec::new();
    assert!(m.take_span_smoothed(&mut closed));
    assert_eq!(closed.len(), 12);
    let mut fresh = Hmm::new(fixed_cfg(span_extras(100.0))).unwrap();
    fresh.push_span_closed(closed);
    let mut carried = Vec::new();
    fresh.take_span_smoothed(&mut carried);
    assert_eq!(carried.len(), 12);
}
