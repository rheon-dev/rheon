use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Irregular stamps with ties and long steps, scores in `d` channels, a
/// decay per clock unit: `(stamp, score)` at their weights as of the last
/// row.
fn stream(n: usize, d: usize, seed: u64) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let mut st = seed;
    let mut t = 0.0;
    let mut ts = Vec::new();
    let mut us = Vec::new();
    let mut steps = Vec::new();
    for i in 0..n {
        let r = lcg(&mut st);
        let step = if i == 0 || r < 0.15 {
            0.0
        } else if r < 0.9 {
            0.25 + lcg(&mut st)
        } else {
            3.0
        };
        t += step;
        ts.push(t);
        steps.push(step);
        us.push((0..d).map(|_| lcg(&mut st) - 0.5).collect());
    }
    (ts, us, steps)
}

/// The definition's lag part at the last row: `Σ_{s≠t} K((p_t − p_s)/B)
/// ω_s ω_t u_s u_t'`, each score at its present weight `λ^(T − p)`.
fn definition(ts: &[f64], us: &[Vec<f64>], b: f64, decay: f64, full: bool) -> Vec<f64> {
    let d = us[0].len();
    let last = *ts.last().unwrap();
    let w: Vec<f64> = ts.iter().map(|t| decay.powf(last - t)).collect();
    let mut out = vec![0.0; if full { d * d } else { d }];
    for t in 0..ts.len() {
        for s in 0..t {
            let k = (1.0 - (ts[t] - ts[s]).abs() / b).max(0.0);
            for i in 0..d {
                if full {
                    for j in 0..d {
                        out[i * d + j] +=
                            k * w[t] * w[s] * (us[t][i] * us[s][j] + us[s][i] * us[t][j]);
                    }
                } else {
                    out[i] += k * w[t] * w[s] * us[t][i] * us[s][i];
                }
            }
        }
    }
    out
}

fn run_ring(
    ts: &[f64],
    us: &[Vec<f64>],
    steps: &[f64],
    b: f64,
    decay: f64,
    full: bool,
) -> ClockKernel {
    let d = us[0].len();
    let mut ring = ClockKernel::new(b, None, d, full, u64::MAX / 4);
    for ((t, u), step) in ts.iter().zip(us).zip(steps) {
        ring.hand(*step, Some(Stamp::from(*t)));
        ring.age(decay.powf(*step));
        assert!(ring.fold(u));
    }
    ring
}

#[test]
fn the_ring_is_the_double_sum_on_irregular_stamps_both_forms() {
    let (ts, us, steps) = stream(300, 3, 7);
    for decay in [1.0, 0.97] {
        for full in [false, true] {
            let ring = run_ring(&ts, &us, &steps, 2.5, decay, full);
            let want = definition(&ts, &us, 2.5, decay, full);
            for (g, w) in ring.lagged().iter().zip(&want) {
                assert!((g - w).abs() <= 1e-11 * (1.0 + w.abs()), "{g} {w}");
            }
        }
    }
}

/// On a unit clock a bandwidth `B` weighs lag `l` at `1 − l / B`: Newey and
/// West's weight at `B − 1` lags, `1 − l / ((B − 1) + 1)`, exactly.
#[test]
fn on_a_unit_clock_the_ring_is_newey_west_at_b_minus_1_lags() {
    let mut st = 3;
    let us: Vec<f64> = (0..200).map(|_| lcg(&mut st) - 0.5).collect();
    let b = 6.0;
    let mut ring = ClockKernel::new(b, None, 1, false, u64::MAX / 4);
    for (i, u) in us.iter().enumerate() {
        ring.hand(1.0, Some(Stamp::from(i as f64)));
        assert!(ring.fold(&[*u]));
    }
    let lags = 5;
    let mut nw = 0.0;
    for l in 1..=lags {
        let g: f64 = (l..us.len()).map(|t| us[t] * us[t - l]).sum();
        nw += (1.0 - l as f64 / (lags as f64 + 1.0)) * g;
    }
    assert!((ring.lagged()[0] - nw).abs() <= 1e-12 * nw.abs().max(1.0));
    // Lags past `B − 1` have left the ring.
    assert!(ring.ring_len() <= 6);
}

/// The definition of the bucket form: each pair at `1 − j / M` for rows `j`
/// buckets apart on the grid from the first stamp.
fn bucket_definition(ts: &[f64], us: &[Vec<f64>], b: f64, m: usize) -> Vec<f64> {
    let d = us[0].len();
    let idx: Vec<i64> = ts
        .iter()
        .map(|t| ((t - ts[0]) * m as f64 / b).floor() as i64)
        .collect();
    let mut out = vec![0.0; d * d];
    for t in 0..ts.len() {
        for s in 0..t {
            let j = (idx[t] - idx[s]) as f64;
            let w = (1.0 - j / m as f64).max(0.0);
            for i in 0..d {
                for k in 0..d {
                    out[i * d + k] += w * (us[t][i] * us[s][k] + us[s][i] * us[t][k]);
                }
            }
        }
    }
    out
}

#[test]
fn the_buckets_are_their_definition_and_within_1_over_m_of_the_kernel() {
    let (ts, us, steps) = stream(400, 2, 11);
    let b = 4.0;
    let exact = definition(&ts, &us, b, 1.0, true);
    for m in [4, 16, 64] {
        let mut bk = ClockBuckets::new(b, None, 2, m);
        for ((t, u), step) in ts.iter().zip(&us).zip(&steps) {
            bk.hand(*step, Some(Stamp::from(*t)));
            assert!(bk.fold(u));
        }
        let want = bucket_definition(&ts, &us, b, m);
        for (g, w) in bk.lagged().iter().zip(&want) {
            assert!((g - w).abs() <= 1e-11 * (1.0 + w.abs()), "M {m}: {g} {w}");
        }
        // Within (1/M) Σ |u_s||u_t| (twice, for the two orders) of the exact.
        for i in 0..2 {
            let mut bound = 0.0;
            for t in 0..ts.len() {
                for s in 0..t {
                    if (ts[t] - ts[s]) < b + b / m as f64 {
                        bound += 2.0 * (us[t][i] * us[s][i]).abs() / m as f64;
                    }
                }
            }
            let gap = (bk.lagged()[i * 2 + i] - exact[i * 2 + i]).abs();
            assert!(gap <= bound, "M {m}: {gap} past {bound}");
        }
    }
}

/// The lag 0 plus the lag part is positive semi-definite at random stamps,
/// both forms (faer's eigensolver).
#[test]
fn the_meat_is_positive_semi_definite_at_random_stamps() {
    for seed in 0..8 {
        let (ts, us, steps) = stream(120, 3, 100 + seed);
        let mut lag0 = [0.0; 9];
        for u in &us {
            for i in 0..3 {
                for j in 0..3 {
                    lag0[i * 3 + j] += u[i] * u[j];
                }
            }
        }
        let ring = run_ring(&ts, &us, &steps, 3.0, 1.0, true);
        let mut bk = ClockBuckets::new(3.0, None, 3, 8);
        for ((t, u), step) in ts.iter().zip(&us).zip(&steps) {
            bk.hand(*step, Some(Stamp::from(*t)));
            bk.fold(u);
        }
        for lagged in [ring.lagged(), bk.lagged()] {
            let m: Vec<f64> = lag0.iter().zip(lagged).map(|(a, b)| a + b).collect();
            let (values, _) = crate::oracle::sym_eigen(&m);
            let scale = values.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(values[0] >= -1e-12 * scale, "{values:?}");
        }
    }
}

/// Integer nanoseconds: a bandwidth written as a duration cuts the grid and
/// ends the ring on the exact stamps, the same as seconds where those are
/// exact.
#[test]
fn nanosecond_stamps_read_the_same_as_seconds() {
    let (ts, us, steps) = stream(150, 2, 5);
    let ns = |t: f64| Stamp::Ns((t * 4.0).round() as i128 * 250_000_000);
    let b = 2.0;
    let mut a = ClockKernel::new(b, Some(2_000_000_000), 2, true, u64::MAX / 4);
    let mut c = ClockBuckets::new(b, Some(2_000_000_000), 2, 8);
    let mut a2 = ClockKernel::new(b, None, 2, true, u64::MAX / 4);
    let mut c2 = ClockBuckets::new(b, None, 2, 8);
    for ((t, u), step) in ts.iter().zip(&us).zip(&steps) {
        let tq = (t * 4.0).round() / 4.0;
        a.hand(*step, Some(ns(*t)));
        c.hand(*step, Some(ns(*t)));
        a2.hand(*step, Some(Stamp::from(tq)));
        c2.hand(*step, Some(Stamp::from(tq)));
        assert!(a.fold(u) && c.fold(u) && a2.fold(u) && c2.fold(u));
    }
    for (x, y) in a.lagged().iter().zip(a2.lagged()) {
        assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()));
    }
    for (x, y) in c.lagged().iter().zip(c2.lagged()) {
        assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()));
    }
}

/// The cap: a warning once past half of it, the row that would pass it
/// refused with nothing changed, and every row after it refused.
#[test]
fn the_ring_warns_at_half_its_cap_and_refuses_at_it() {
    let cap = ClockKernel::bytes_for(6, 2, false);
    let mut ring = ClockKernel::new(100.0, None, 2, false, cap);
    let mut warned_at = None;
    for i in 0..6 {
        ring.hand(1.0, Some(Stamp::from(i as f64)));
        assert!(ring.fold(&[1.0, -1.0]), "row {i}");
        if warned_at.is_none() && ring.take_state_warning().is_some() {
            warned_at = Some(i);
        }
    }
    let w = warned_at.expect("warned");
    assert!(2 * ClockKernel::bytes_for(w + 1, 2, false) > cap);
    assert!(2 * ClockKernel::bytes_for(w, 2, false) <= cap);
    let before = ring.clone();
    ring.hand(1.0, Some(Stamp::from(6.0)));
    assert!(!ring.fold(&[1.0, 1.0]));
    assert_eq!(ring.lagged(), before.lagged());
    assert_eq!(ring.ring_len(), 6);
    assert_eq!(
        ring.state_over_cap(),
        Some((ClockKernel::bytes_for(7, 2, false), cap))
    );
    // Rows that leave the bandwidth make room, but a ring that refused takes
    // nothing again.
    ring.hand(1.0, Some(Stamp::from(1000.0)));
    assert!(!ring.admits());
    // A ring whose old rows expire holds under the cap.
    let mut short = ClockKernel::new(2.0, None, 2, false, cap);
    for i in 0..100 {
        short.hand(1.0, Some(Stamp::from(i as f64)));
        assert!(short.fold(&[1.0, 0.5]));
    }
    assert!(short.ring_len() <= 2);
}

#[test]
fn a_gap_clears_the_lags_and_the_grid_stays() {
    let mut bk = ClockBuckets::new(4.0, None, 1, 4);
    for t in [0.0, 0.5, 1.5] {
        bk.hand(0.5, Some(Stamp::from(t)));
        bk.fold(&[1.0]);
    }
    let before = bk.lagged()[0];
    bk.clear_lags();
    bk.hand(1.0, Some(Stamp::from(2.5)));
    bk.fold(&[1.0]);
    assert_eq!(bk.lagged()[0], before, "no pair across the cleared lags");
    assert!(bk.has_shape(4.0, None, 1, 4));
    let mut ring = ClockKernel::new(4.0, None, 1, false, u64::MAX / 4);
    ring.hand(0.0, Some(Stamp::from(0.0)));
    ring.fold(&[1.0]);
    ring.clear_lags();
    ring.hand(1.0, Some(Stamp::from(1.0)));
    ring.fold(&[1.0]);
    assert_eq!(ring.lagged()[0], 0.0);
}

#[test]
fn both_forms_round_trip_through_msgpack() {
    let (ts, us, steps) = stream(40, 2, 9);
    let ring = run_ring(&ts, &us, &steps, 2.0, 0.99, true);
    let mut bk = ClockBuckets::new(2.0, None, 2, 8);
    for ((t, u), step) in ts.iter().zip(&us).zip(&steps) {
        bk.hand(*step, Some(Stamp::from(*t)));
        bk.fold(u);
    }
    let r2: ClockKernel = rmp_serde::from_slice(&rmp_serde::to_vec_named(&ring).unwrap()).unwrap();
    let b2: ClockBuckets = rmp_serde::from_slice(&rmp_serde::to_vec_named(&bk).unwrap()).unwrap();
    assert_eq!(r2, ring);
    assert_eq!(b2, bk);
    assert!(r2.has_shape(2.0, None, 2, true));
    assert!(!r2.has_shape(2.0, None, 2, false));
    assert!(!r2.has_shape(3.0, None, 2, true));
    assert!(b2.has_shape(2.0, None, 2, 8));
    assert!(!b2.has_shape(2.0, None, 2, 16));
}
