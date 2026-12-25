//! `TDigestModel` under a decay (PLAN 766): the digest of the
//! decay-weighted rows, the forward scale's rescaling to the bit, `n_eff`
//! by hard rule 8, a factor of 0, the flat ends, saves and refusals.

use super::*;

fn cfg(n_targets: usize, levels: &[f64], decay: Decay) -> TDigestModelCfg {
    TDigestModelCfg {
        n_targets,
        compression: TDIGEST_COMPRESSION,
        levels: levels.to_vec(),
        max_state_bytes: None,
        decay,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// The share of `rows` weight at most `q` and below it, `(F(q-), F(q))`:
/// the exact weighted CDF of the decay-weighted rows, by its definition.
fn cdf_at(rows: &[(f64, f64)], q: f64) -> (f64, f64) {
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let below: f64 = rows.iter().filter(|r| r.0 < q).map(|r| r.1).sum();
    let at_most: f64 = rows.iter().filter(|r| r.0 <= q).map(|r| r.1).sum();
    (below / total, at_most / total)
}

/// How far level `p` is from the ranks `q` covers, `[F(q-), F(q)]`, past
/// the heaviest row's share of the weight: the exact weighted quantile
/// (numpy's `inverted_cdf`) is a row, where the digest's read runs between
/// rows, so the two part by up to a row's share wherever the rows are few.
fn rank_error(rows: &[(f64, f64)], q: f64, p: f64) -> f64 {
    let (lo, hi) = cdf_at(rows, q);
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let share = rows.iter().map(|r| r.1).fold(0.0, f64::max) / total;
    let off = if p < lo {
        lo - p
    } else if p > hi {
        p - hi
    } else {
        0.0
    };
    (off - share).max(0.0)
}

/// Each row's levels are those of the rows before it weighed by the decay,
/// `0.5^(age / h)`, the age to the row before it (hard rule 8): on a
/// drifting stream whose level moves 8 standard deviations over 20
/// half-lives, and on a stationary heavy tail, each read within the decayed
/// digest's rank error at compression 100 of the exact weighted quantile:
/// 2.3e-2, the 1.5e-2 measured on the drifting stream at a half-life of 500
/// rows (Kish's size about 1,443; 9.5e-3 on the heavy tail) with a margin
/// of 1.5. The bounded lines cost that over the plain line's 3.4e-3: where
/// two neighbours' weights differ, the part of the heavier one farther from
/// their boundary than half the lighter's weight reads its mean, a step of
/// up to half the difference of their shares in rank (review 2.2 C,
/// finding 1). An undecayed digest of 1,443 rows measured 5.9e-3.
#[test]
fn a_decayed_digest_reads_the_decay_weighted_rows() {
    let levels = [0.05, 0.25, 0.5, 0.75, 0.95];
    let h = 500.0;
    for drifting in [true, false] {
        let mut m = TDigestModel::new(cfg(1, &levels, Decay::Halflife(h))).unwrap();
        let mut s = 17u64;
        let mut rows: Vec<f64> = Vec::new();
        let (mut worst, mut checked) = (0.0f64, 0);
        let n = 10_000;
        for i in 0..n {
            // Normal by Box-Muller from the generator, plus the drift; or a
            // Student-like heavy tail, a normal over a uniform's root.
            let (u, v) = (lcg(&mut s).max(1e-300), lcg(&mut s));
            let z = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            let y = if drifting {
                z + 8.0 * i as f64 / n as f64
            } else {
                z / lcg(&mut s).max(1e-3).sqrt()
            };
            let step = m.step(&[], &[Some(y)], 1.0, 1.0);
            if i >= 200 && i % 211 == 0 {
                let held: Vec<(f64, f64)> = rows
                    .iter()
                    .enumerate()
                    .map(|(r, &v)| (v, 0.5f64.powf((i - 1 - r) as f64 / h)))
                    .collect();
                for (li, &p) in levels.iter().enumerate() {
                    let q = step.pred[li];
                    assert!(q.is_finite(), "row {i} p {p}");
                    worst = worst.max(rank_error(&held, q, p));
                    checked += 1;
                }
            }
            rows.push(y);
        }
        assert!(worst <= 2.3e-2, "drifting {drifting}: rank error {worst:e}");
        assert!(checked > 200, "{checked} reads checked");
    }
}

/// `lam = 1/2` on a row clock makes every factor exactly `1/2` and the
/// forward scale `2^i`: against a bare digest fed the weights `2^i`
/// themselves, every read is the same bits, across each time the scale
/// passes `2^64` and every held weight is brought down by a power of two.
#[test]
fn rescaling_the_forward_weights_moves_no_read() {
    let levels = [0.4, 0.5, 0.6];
    let mut c = cfg(1, &levels, Decay::Lam(0.5));
    c.compression = 10.0;
    let mut m = TDigestModel::new(c).unwrap();
    let mut bare = TDigest::new(10.0).unwrap();
    let mut s = 23u64;
    let mut rescaled = 0;
    for i in 0..900 {
        let y = lcg(&mut s);
        let (before, n) = (m.forward, m.effective_rows(0));
        let step = m.step(&[], &[Some(y)], 1.0, 1.0);
        if m.forward < before {
            rescaled += 1;
        }
        let mut want = vec![f64::NAN; 2 * levels.len()];
        bare.each_quantile_and_tail_flat_ends(&levels, |li, r| {
            if let Some((q, es)) = r.filter(|_| level_identified(levels[li], n)) {
                want[li] = q;
                want[levels.len() + li] = es;
            }
        });
        for (got, want) in step.pred.iter().zip(&want) {
            assert_eq!(got.to_bits(), want.to_bits(), "row {i}");
        }
        bare.update(y, 2f64.powi(i));
    }
    // The scale passed `2^64` every 64 rows or so.
    assert!(rescaled >= 13, "{rescaled}");
    assert!(m.forward < FORWARD_CEILING);
}

/// `n_eff` and each target's sums by hard rule 8: the weight before the row
/// and before its own decay, `n_eff <- f n_eff + w` after the read, `f` the
/// step's factor; a target's sums move with its own rows alone.
#[test]
fn n_eff_is_the_weight_before_the_row_and_its_decay() {
    let decay = Decay::Halflife(7.0);
    let mut m = TDigestModel::new(cfg(2, &[0.5], decay)).unwrap();
    let mut s = 29u64;
    let (mut n_eff, mut w1, mut s1) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..400 {
        let d = 0.25 + 3.0 * lcg(&mut s);
        let w = if i % 9 == 0 { 0.0 } else { 0.5 + lcg(&mut s) };
        let second = (i % 4 != 0).then(|| lcg(&mut s));
        let step = m.step(&[], &[Some(lcg(&mut s)), second], d, w);
        assert_eq!(step.n_eff.to_bits(), n_eff.to_bits(), "row {i}");
        let f = decay.portable_factor(d);
        n_eff = f * n_eff + w;
        w1 *= f;
        s1 *= f * f;
        if second.is_some() {
            w1 += w;
            s1 += w * w;
        }
        assert_eq!(m.n_eff().to_bits(), n_eff.to_bits(), "row {i}");
        let mut t = Vec::new();
        m.target_n_eff_into(&mut t);
        assert_eq!(t[1].to_bits(), w1.to_bits(), "row {i}");
        if s1 > 0.0 {
            assert_eq!(m.effective_rows(1).to_bits(), (w1 / s1 * w1).to_bits());
        }
    }
}

/// Handed to the model directly, a row of weight 0 decays the state and
/// learns nothing: under `lam = 1/2`, where two steps' factors multiply to
/// the one step's exactly, it and the next row are that row alone over
/// both steps.
#[test]
fn a_zero_weight_row_decays_and_learns_nothing() {
    let c = cfg(1, &[0.25, 0.75], Decay::Lam(0.5));
    let (mut a, mut b) = (
        TDigestModel::new(c.clone()).unwrap(),
        TDigestModel::new(c).unwrap(),
    );
    let mut s = 31u64;
    for _ in 0..300 {
        let y = lcg(&mut s);
        a.step(&[], &[Some(y)], 1.0, 1.0);
        b.step(&[], &[Some(y)], 1.0, 1.0);
    }
    let read = a.predict(&[], 1.0);
    let zero = a.step(&[], &[Some(1e6)], 1.0, 0.0);
    for (x, z) in zero.pred.iter().zip(&read.pred) {
        assert_eq!(x.to_bits(), z.to_bits());
    }
    let y = lcg(&mut s);
    let (sa, sb) = (
        a.step(&[], &[Some(y)], 1.0, 1.0),
        b.step(&[], &[Some(y)], 2.0, 1.0),
    );
    assert_eq!(sa.n_eff.to_bits(), (sb.n_eff * 0.5).to_bits());
    assert_eq!(a, b);
}

/// A factor of exactly 0, a step past about 1075 half-lives, forgets every
/// row: the model is the fresh one fed the rows after it. A factor just
/// above 0, a subnormal, keeps the rows before it at that share of the
/// weight, where they read as nothing: the reads are the fresh model's.
#[test]
fn a_factor_of_zero_forgets_every_row() {
    let decay = Decay::Halflife(1.0);
    for gap in [5_000.0, 1_060.0] {
        assert!(decay.portable_factor(gap) < f64::MIN_POSITIVE);
        let mut m = TDigestModel::new(cfg(1, &[0.5], decay)).unwrap();
        let mut s = 37u64;
        for _ in 0..500 {
            m.step(&[], &[Some(lcg(&mut s))], 0.1, 1.0);
        }
        let mut fresh = TDigestModel::new(cfg(1, &[0.5], decay)).unwrap();
        let y = lcg(&mut s);
        m.step(&[], &[Some(y)], gap, 1.0);
        fresh.step(&[], &[Some(y)], gap, 1.0);
        if gap == 5_000.0 {
            assert_eq!(m.digests, fresh.digests);
            assert_eq!(m.forward, fresh.forward);
        } else {
            // The rows before the gap stay, `2^-1060` of the new row's
            // weight, and read as nothing.
            let held = m.digest(0).read_points();
            assert!(held.len() > 1);
            let total: f64 = held.iter().map(|c| c.1).sum();
            assert!(
                held.iter()
                    .filter(|c| c.0 != y)
                    .all(|c| c.1 < 1e-300 * total)
            );
        }
        assert!((m.n_eff() - 1.0).abs() <= f64::EPSILON, "gap {gap}");
        for _ in 0..200 {
            let y = lcg(&mut s);
            let (a, b) = (
                m.step(&[], &[Some(y)], 0.1, 1.0),
                fresh.step(&[], &[Some(y)], 0.1, 1.0),
            );
            for (x, z) in a.pred.iter().zip(&b.pred) {
                assert_eq!(x.is_nan(), z.is_nan(), "gap {gap}");
                assert!(x.is_nan() || (x - z).abs() <= 1e-12, "gap {gap}: {x} {z}");
            }
        }
        assert!(TDigestModel::restore(&m.state()).is_ok());
    }
}

/// The ends of a decayed read are flat. A row at -1000 sits in the first
/// centroid of a merged digest whose mean is near -143; after 20
/// half-lives a row at -500 of weight 10 is the first item, the rows before
/// it all but gone. The exact weighted quantile at 0.35 is that row; the
/// plain read ran a line from the extreme, -1000, through the rank the row
/// covers, and read about -510.
#[test]
fn a_decayed_read_has_flat_ends() {
    let mut c = cfg(1, &[0.35], Decay::Halflife(10.0));
    c.compression = 10.0;
    let mut m = TDigestModel::new(c).unwrap();
    let mut s = 41u64;
    m.step(&[], &[Some(-1000.0)], 1.0, 1.0);
    for _ in 0..79 {
        m.step(&[], &[Some(lcg(&mut s))], 0.01, 1.0);
    }
    assert!(!m.digest(0).centroids().is_empty(), "the buffer merged");
    m.step(&[], &[Some(-500.0)], 200.0, 10.0);
    for v in [5.0, 6.0, 7.0, 8.0] {
        m.step(&[], &[Some(v)], 0.01, 1.0);
    }
    let read = m.predict(&[], 0.01);
    assert_eq!(read.pred[0], -500.0);
    let mut plain = f64::NAN;
    m.digest(0)
        .each_quantile_and_tail(&[0.35], |_, r| plain = r.unwrap().0);
    assert!(plain < -505.0, "{plain}");
}

/// Saved and restored mid-stream, across the scale's rescaling, a decayed
/// model continues to the bit; an undecayed one's state carries neither
/// the decay nor the scale.
#[test]
fn a_restored_decayed_model_continues_to_the_bit() {
    let mut m = TDigestModel::new(cfg(2, &[0.1, 0.5, 0.9], Decay::Halflife(3.0))).unwrap();
    let mut s = 43u64;
    let row = |s: &mut u64| [Some(lcg(s)), Some(lcg(s) * lcg(s))];
    for _ in 0..1_000 {
        let y = row(&mut s);
        m.step(&[], &y, 0.5, 1.0);
    }
    assert!(m.forward != 1.0);
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: State = rmp_serde::from_slice(&bytes).unwrap();
    let mut r = TDigestModel::restore(&state).unwrap();
    assert_eq!(m, r);
    for _ in 0..2_000 {
        let y = row(&mut s);
        let (a, b) = (m.step(&[], &y, 0.5, 1.0), r.step(&[], &y, 0.5, 1.0));
        for (x, z) in a.pred.iter().zip(&b.pred) {
            assert_eq!(x.to_bits(), z.to_bits());
        }
    }
    assert_eq!(m, r);
    let has = |m: &TDigestModel, key: &str| {
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        bytes.windows(key.len()).any(|w| w == key.as_bytes())
    };
    assert!(has(&m, "forward") && has(&m, "decay"));
    let mut plain = TDigestModel::new(cfg(1, &[0.5], Decay::Halflife(f64::INFINITY))).unwrap();
    plain.step(&[], &[Some(1.0)], 1.0, 1.0);
    assert!(!has(&plain, "forward") && !has(&plain, "decay"));
}

/// A saved scale out of its range, or one other than 1 without a decay, is
/// a damaged state; a decay out of range is refused by its settings.
#[test]
fn a_damaged_scale_or_decay_is_refused() {
    let mut m = TDigestModel::new(cfg(1, &[0.5], Decay::Halflife(5.0))).unwrap();
    for i in 0..50 {
        m.step(&[], &[Some(i as f64)], 1.0, 1.0);
    }
    assert!(TDigestModel::restore(&m.state()).is_ok());
    for bad in [0.25, FORWARD_CEILING, f64::INFINITY, f64::NAN] {
        let mut x = m.clone();
        x.forward = bad;
        let err = TDigestModel::restore(&x.state()).unwrap_err().to_string();
        assert!(err.contains("damaged"), "{bad}: {err}");
    }
    let mut plain = TDigestModel::new(cfg(1, &[0.5], Decay::Halflife(f64::INFINITY))).unwrap();
    plain.forward = 2.0;
    assert!(TDigestModel::restore(&plain.state()).is_err());
    for (d, good) in [
        (Decay::Halflife(0.0), false),
        (Decay::Halflife(-1.0), false),
        (Decay::Halflife(f64::NAN), false),
        (Decay::Halflife(1e-9), true),
        (Decay::Lam(0.0), false),
        (Decay::Lam(1.5), false),
        (Decay::Lam(1.0), true),
        (Decay::Lam(0.99), true),
    ] {
        let r = TDigestModel::new(cfg(1, &[0.5], d));
        assert_eq!(r.is_ok(), good, "{d:?}");
        if let Err(e) = r {
            assert!(e.starts_with("tdigest: "), "{e}");
        }
    }
}

/// The smallest and largest values of `rows` that carry, between them, all
/// but `share` of the weight: `share / 2` of it may lie below the first
/// and as much above the second (the definition, by a sort).
fn range_holding(rows: &[(f64, f64)], share: f64) -> (f64, f64) {
    let mut sorted = rows.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = sorted.iter().map(|r| r.1).sum();
    let cut = share / 2.0 * total;
    let (mut acc, mut lo) = (0.0, sorted[0].0);
    for r in &sorted {
        acc += r.1;
        if acc > cut {
            lo = r.0;
            break;
        }
    }
    let (mut acc, mut hi) = (0.0, sorted[sorted.len() - 1].0);
    for r in sorted.iter().rev() {
        acc += r.1;
        if acc > cut {
            hi = r.0;
            break;
        }
    }
    (lo, hi)
}

/// Review 2.2 C, finding 1, scenario A: on a clock of half-life 1, a row at
/// 1,000 thirty half-lives old (a share of about 1e-10), 100 rows in
/// [0, 0.5] 4.3 half-lives old, then 0.8, 0.9 and 1.0. The weighted
/// quantile of the rows at 0.95 is 1.0 (numpy's `inverted_cdf`); a line
/// from the newest row to the old extreme read 193.
#[test]
fn a_decayed_read_runs_no_line_to_a_decayed_extreme() {
    let mut m = TDigestModel::new(cfg(1, &[0.95], Decay::Halflife(1.0))).unwrap();
    let mut rows: Vec<(f64, f64, f64)> = Vec::new(); // (value, weight, clock)
    let push = |m: &mut TDigestModel, v: f64, d: f64, rows: &mut Vec<(f64, f64, f64)>| {
        let t = rows.last().map_or(0.0, |r| r.2) + d;
        m.step(&[], &[Some(v)], d, 1.0);
        rows.push((v, 1.0, t));
    };
    push(&mut m, 1000.0, 0.0, &mut rows);
    for i in 0..100 {
        let d = if i == 0 { 25.7 } else { 0.0 };
        push(&mut m, 0.005 * i as f64, d, &mut rows);
    }
    push(&mut m, 0.8, 4.3, &mut rows);
    push(&mut m, 0.9, 0.0, &mut rows);
    push(&mut m, 1.0, 0.0, &mut rows);
    let read = m.predict(&[], 0.0).pred[0];
    let now = rows.last().unwrap().2;
    let held: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| (r.0, r.1 * 0.5f64.powf((now - r.2) / 1.0)))
        .collect();
    let (lo, hi) = range_holding(&held, 1e-6);
    assert!(read.is_finite(), "withheld");
    assert!(read >= lo && read <= hi, "{read} outside [{lo}, {hi}]");
    assert_eq!(read, 1.0);
}

/// Review 2.2 C, findings 1 and 5: on gapped and weighted streams, every
/// level a decayed digest reports lies within the values of the rows that
/// carry all but 1e-6 of the decayed weight (the definition, from every
/// row kept by the test). Gaps of up to 8 half-lives, log-normal weights,
/// and 2% of the rows at +-1,000: a line to a centroid whose rows have all
/// but decayed away reads far outside it.
#[test]
fn a_decayed_read_stays_within_the_rows_holding_the_weight() {
    let levels = [0.05, 0.25, 0.5, 0.75, 0.95];
    let h = 5.0;
    let (mut checked, mut seeds) = (0, 0);
    for seed in [3u64, 7, 11, 19] {
        for gapped in [true, false] {
            seeds += 1;
            let mut m = TDigestModel::new(cfg(1, &levels, Decay::Halflife(h))).unwrap();
            let mut s = seed;
            let mut rows: Vec<(f64, f64, f64)> = Vec::new();
            let mut t = 0.0;
            for i in 0..3_000 {
                let d = if gapped && lcg(&mut s) < 0.02 {
                    8.0 * h * lcg(&mut s)
                } else {
                    0.5 * h * lcg(&mut s)
                };
                t += d;
                let (u, v) = (lcg(&mut s).max(1e-300), lcg(&mut s));
                let z = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
                let y = match lcg(&mut s) {
                    o if o < 0.01 => 1000.0,
                    o if o < 0.02 => -1000.0,
                    _ => z,
                };
                let w = if gapped {
                    1.0
                } else {
                    let (u, v) = (lcg(&mut s).max(1e-300), lcg(&mut s));
                    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()).exp()
                };
                let read = m.step(&[], &[Some(y)], d, w);
                if i > 50 && !rows.is_empty() {
                    let held: Vec<(f64, f64)> = rows
                        .iter()
                        .map(|r| (r.0, r.1 * 0.5f64.powf((t - r.2) / h)))
                        .collect();
                    let (lo, hi) = range_holding(&held, 1e-6);
                    for (li, &p) in levels.iter().enumerate() {
                        let q = read.pred[li];
                        if q.is_finite() {
                            checked += 1;
                            assert!(
                                q >= lo && q <= hi,
                                "seed {seed} gapped {gapped} row {i} p {p}: {q} outside [{lo}, {hi}]"
                            );
                        }
                    }
                }
                rows.push((y, w, t));
            }
        }
    }
    assert!(checked > 1_000 * seeds, "{checked} reads checked");
}

/// Review 2.2 C, finding 4: the forward scale's rescaling at `2^64` against
/// no rescaling at all (a ceiling of `2^960`), at a half-life whose factors
/// are not powers of two and at mixed weights: every read the same bits,
/// across more than ten rescales.
#[test]
fn rescaling_at_a_general_factor_moves_no_read() {
    let levels = [0.05, 0.3, 0.5, 0.7, 0.95];
    let run = |ceiling: f64| {
        TEST_CEILING.with(|c| c.set(ceiling));
        let mut m = TDigestModel::new(cfg(1, &levels, Decay::Halflife(4.1))).unwrap();
        let mut s = 29u64;
        let (mut reads, mut rescaled) = (Vec::new(), 0);
        for i in 0..4_000 {
            let y = lcg(&mut s) + if i % 97 == 0 { 50.0 } else { 0.0 };
            let w = 0.1 + 3.0 * lcg(&mut s);
            let d = 0.25 + lcg(&mut s);
            let before = m.forward;
            reads.push(m.step(&[], &[Some(y)], d, w).pred);
            if m.forward < before {
                rescaled += 1;
            }
        }
        (reads, rescaled)
    };
    let (low, n_low) = run(FORWARD_CEILING);
    let (high, n_high) = run(2f64.powi(960));
    TEST_CEILING.with(|c| c.set(FORWARD_CEILING));
    assert!(n_low >= 10, "{n_low} rescales");
    assert_eq!(n_high, 0);
    for (i, (a, b)) in low.iter().zip(&high).enumerate() {
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits(), "row {i}");
        }
    }
}

/// PLAN 1068: a half-life of 8 rows on a falling level. 2.2.0 kept a centroid
/// for every row over some 53 half-lives old and then refused the state it
/// had saved. Every state saved here loads and goes on to the bit, within the
/// bytes the settings allow, and each read is within a row's share of the
/// exact weighted quantile. A state holding the digest 2.2.0 built of the
/// same rows loads, cut to its bound, and goes on.
#[test]
fn a_decayed_digest_on_a_falling_level_loads_what_it_saves() {
    use crate::tdigest::bound_tests::{drifting, update_220};
    let levels = [0.25, 0.5, 0.75];
    let c = cfg(1, &levels, Decay::Halflife(8.0));
    let most = c.max_bytes();
    let through_bytes = |m: &TDigestModel| {
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        TDigestModel::restore(&rmp_serde::from_slice(&bytes).unwrap())
    };
    let mut m = TDigestModel::new(c).unwrap();
    let mut old = TDigest::new(TDIGEST_COMPRESSION).unwrap();
    let ys = drifting(2_600, -0.01, 1);
    let mut refused = 0;
    for (i, &y) in ys.iter().enumerate() {
        let was = m.forward;
        let step = m.step(&[], &[Some(y)], 1.0, 1.0);
        // The same power of two the model scaled its weights by.
        let f = m.cfg.decay.portable_factor(1.0);
        old.halve_weights((was / f / m.forward).log2().round() as u32);
        update_220(&mut old, y, m.forward);
        assert!(m.bytes() <= most, "row {i}: {} of {most}", m.bytes());
        if i % 100 != 99 {
            continue;
        }
        let held: Vec<(f64, f64)> = (0..i)
            .map(|r| (ys[r], 0.5f64.powf((i - 1 - r) as f64 / 8.0)))
            .collect();
        for (li, &p) in levels.iter().enumerate() {
            let e = rank_error(&held, step.pred[li], p);
            assert!(e <= 2.3e-2, "row {i} p {p}: {e}");
        }
        let mut live = m.clone();
        let mut back = through_bytes(&m).unwrap();
        assert_eq!(back, live, "row {i}");
        let mut of_220 = m.clone();
        of_220.digests[0] = old.clone();
        refused += usize::from(!of_220.has_shape());
        let mut of_220 = through_bytes(&of_220).unwrap();
        assert!(of_220.has_shape(), "row {i}");
        for &z in ys.iter().skip(i + 1).take(100) {
            let (a, b) = (
                live.step(&[], &[Some(z)], 1.0, 1.0),
                back.step(&[], &[Some(z)], 1.0, 1.0),
            );
            let bits = |s: &Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "row {i}");
            let c = of_220.step(&[], &[Some(z)], 1.0, 1.0);
            assert!(c.pred.iter().all(|v| v.is_finite()), "row {i}");
        }
        assert!(through_bytes(&of_220).is_ok(), "row {i}");
    }
    assert!(refused > 0, "2.2.0's digest stayed within its bound");
}
