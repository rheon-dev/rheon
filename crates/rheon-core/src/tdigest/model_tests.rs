//! `TDigestModel`: the levels read before each row, the identifiability
//! rule on both sides, weights, zero-weight rows, saves and refusals
//! (PLAN 544, part 5).

use super::*;

fn cfg(n_targets: usize, levels: &[f64]) -> TDigestModelCfg {
    TDigestModelCfg {
        n_targets,
        compression: TDIGEST_COMPRESSION,
        levels: levels.to_vec(),
        max_state_bytes: None,
        decay: Decay::Halflife(f64::INFINITY),
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Each row's levels are the digest's reads over the rows before it: the
/// model against a bare `TDigest` fed the same rows, to the bit.
#[test]
fn each_row_reads_the_digest_of_the_rows_before_it() {
    let levels = [0.05, 0.25, 0.95];
    let mut m = TDigestModel::new(cfg(2, &levels)).unwrap();
    let mut bare = [TDigest::new(100.0).unwrap(), TDigest::new(100.0).unwrap()];
    let mut s = 7u64;
    for i in 0..3_000 {
        let (a, b) = (lcg(&mut s) - 0.5, 10.0 * lcg(&mut s));
        let y = [Some(a), if i % 3 == 0 { None } else { Some(b) }];
        let step = m.step(&[], &y, 1.0, 1.0);
        for (j, d) in bare.iter().enumerate() {
            let n = m.effective_rows(j) - y[j].map_or(0.0, |_| 1.0);
            let reads = d.quantiles_and_tails(&levels);
            for (li, &p) in levels.iter().enumerate() {
                let (got, es) = (step.pred[j * 6 + li], step.pred[j * 6 + 3 + li]);
                match reads[li].filter(|_| level_identified(p, n)) {
                    Some((q, tail)) => {
                        assert_eq!(got.to_bits(), q.to_bits(), "row {i}");
                        assert_eq!(es.to_bits(), tail.to_bits(), "row {i}");
                    }
                    None => assert!(got.is_nan() && es.is_nan(), "row {i}"),
                }
            }
        }
        for (j, d) in bare.iter_mut().enumerate() {
            if let Some(v) = y[j] {
                d.update(v, 1.0);
            }
        }
    }
}

/// The rule on both sides of each edge: 0.5 from the first row, 0.05 and
/// 0.95 from the 19th, 0.01 from the 99th, never at 0 rows.
#[test]
fn a_level_is_identified_from_its_plotting_position_on() {
    assert!(!level_identified(0.5, 0.0));
    assert!(level_identified(0.5, 1.0));
    for p in [0.05, 0.95] {
        assert!(!level_identified(p, 18.0), "{p}");
        assert!(level_identified(p, 19.0), "{p}");
    }
    for p in [0.01, 0.99] {
        assert!(!level_identified(p, 97.9), "{p}");
        assert!(level_identified(p, 99.0), "{p}");
    }
    // A level and its mirror from the same row, on both sides of it: the
    // upper edge was tested by `(1 - p) (n + 1) >= 1`, and `1 - 0.9` rounds
    // below 0.1, so 0.9 came a row after 0.1 (review 584, M21-9).
    for (p, n) in [
        (0.1, 9.0),
        (0.2, 4.0),
        (0.25, 3.0),
        (0.0001, 9_999.0),
        (0.0005, 1_999.0),
    ] {
        for level in [p, 1.0 - p] {
            assert!(!level_identified(level, n - 1.0), "{level} at {}", n - 1.0);
            assert!(level_identified(level, n), "{level} at {n}");
        }
    }
    for p in [1e-4, 5e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45] {
        assert_eq!(rows_to_identify(p), rows_to_identify(1.0 - p), "{p}");
        let n = rows_to_identify(p);
        assert!(level_identified(p, n as f64) && !level_identified(p, (n - 1) as f64));
    }
    // In the model: the 0.05 level is withheld on the 19th row (18 before
    // it) and reported on the 20th, 0.6 from the third (`0.4 (n + 1) >= 1`).
    let mut m = TDigestModel::new(cfg(1, &[0.05, 0.6])).unwrap();
    let mut rows = Vec::new();
    for i in 0..25 {
        rows.push(m.step(&[], &[Some(i as f64)], 1.0, 1.0).pred);
    }
    assert!(rows[0].iter().all(|v| v.is_nan()));
    assert!(rows[1].iter().all(|v| v.is_nan()));
    assert!(rows[2][1].is_finite() && rows[2][0].is_nan());
    assert!(rows[18][0].is_nan());
    assert!(rows[19][0].is_finite());
    assert!(!m.beyond_sample());
    let fresh = TDigestModel::new(cfg(1, &[0.6])).unwrap();
    assert!(fresh.beyond_sample());
}

/// Scaling every weight changes nothing but the weights: the levels and
/// which are withheld read Kish's size, not the weight's units.
#[test]
fn scaling_every_weight_changes_nothing_but_the_weight() {
    let levels = [0.05, 0.4, 0.9];
    let run = |scale: f64| {
        let mut m = TDigestModel::new(cfg(1, &levels)).unwrap();
        let mut s = 3u64;
        let mut out = Vec::new();
        for _ in 0..500 {
            let (v, w) = (lcg(&mut s), 1.0 + lcg(&mut s));
            let step = m.step(&[], &[Some(v)], 1.0, w * scale);
            out.push((step.pred, step.n_eff));
        }
        out
    };
    let (one, tiny, half) = (run(1.0), run(0.001), run(0.5));
    for (((a, wa), (b, wb)), (h, _)) in one.iter().zip(&tiny).zip(&half) {
        for ((x, y), z) in a.iter().zip(b).zip(h) {
            // A scale of 0.001 rounds a merge's `(c' - c) w'/w` its own
            // way, within a few ulps; a power of two rounds nothing.
            assert_eq!(x.is_nan(), y.is_nan());
            assert!(
                x.is_nan() || (x - y).abs() <= 1e-12 * x.abs().max(1.0),
                "{x} {y}"
            );
            assert_eq!(x.to_bits(), z.to_bits());
        }
        assert!((wa * 0.001 - wb).abs() <= 1e-12 * wa);
    }
}

/// A row of weight 0 changes nothing, first or between rows, and reports
/// what `predict` does.
#[test]
fn a_zero_weight_row_changes_nothing() {
    let mut m = TDigestModel::new(cfg(1, &[0.4])).unwrap();
    let before = m.clone();
    let step = m.step(&[], &[Some(5.0)], 1.0, 0.0);
    assert_eq!(m, before);
    assert!(step.pred[0].is_nan() && step.n_eff == 0.0);
    for i in 0..10 {
        m.step(&[], &[Some(i as f64)], 1.0, 1.0);
    }
    let before = m.clone();
    let read = m.predict(&[], 1.0);
    let step = m.step(&[], &[Some(1e9)], 1.0, 0.0);
    assert_eq!(m, before);
    assert_eq!(step.pred[0].to_bits(), read.pred[0].to_bits());
}

/// Saved mid-buffer and restored, the model continues to the bit.
#[test]
fn a_restored_model_continues_to_the_bit() {
    let mut m = TDigestModel::new(cfg(2, &[0.1, 0.4, 0.9])).unwrap();
    let mut s = 11u64;
    let row = |s: &mut u64| [Some(lcg(s)), Some(lcg(s) * lcg(s))];
    for _ in 0..1_234 {
        let y = row(&mut s);
        m.step(&[], &y, 1.0, 1.0);
    }
    let bytes = rmp_serde::to_vec(&m.state()).unwrap();
    let state: State = rmp_serde::from_slice(&bytes).unwrap();
    let mut r = TDigestModel::restore(&state).unwrap();
    for _ in 0..2_000 {
        let y = row(&mut s);
        let (a, b) = (m.step(&[], &y, 1.0, 1.0), r.step(&[], &y, 1.0, 1.0));
        for (x, z) in a.pred.iter().zip(&b.pred) {
            assert_eq!(x.to_bits(), z.to_bits());
        }
    }
    assert_eq!(m, r);
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = TDigestModel::new(cfg(2, &[0.4])).unwrap();
    m.step(&[], &[Some(1.0), Some(2.0)], 1.0, 1.0);
    let mut short = m.clone();
    short.digests.pop();
    let mut weights = m.clone();
    weights.target_w2.push(1.0);
    let mut negative = m.clone();
    negative.target_w[0] = -1.0;
    let mut other = m.clone();
    other.digests[0] = TDigest::new(200.0).unwrap();
    for bad in [short, weights, negative, other] {
        let err = TDigestModel::restore(&bad.state()).unwrap_err().to_string();
        assert!(err.contains("tdigest") && err.contains("damaged"), "{err}");
    }
    assert!(TDigestModel::restore(&m.state()).is_ok());
}

/// The settings refused, each on both sides of its edge.
#[test]
fn the_settings_are_checked() {
    let ok = |c: TDigestModelCfg| TDigestModel::new(c).map(|_| ());
    assert!(ok(cfg(1, &[0.4])).is_ok());
    assert!(
        ok(cfg(0, &[0.4]))
            .unwrap_err()
            .contains("at least one target")
    );
    assert!(ok(cfg(1, &[])).unwrap_err().contains("at least one level"));
    for p in [0.0, 1.0, -0.1, f64::NAN] {
        let err = ok(cfg(1, &[p])).unwrap_err();
        assert!(err.contains("above 0 and below 1"), "{err}");
    }
    // A level the compression cannot resolve once the stream is long is
    // refused, naming the compression that does: `sin^2(pi / delta) / 2`,
    // 4.93e-4 at 100, so 0.001 is taken and 0.0001 needs 223 (review 584,
    // M21-3).
    assert!(ok(cfg(1, &[0.001, 0.999])).is_ok());
    for p in [1e-4, 1.0 - 1e-4] {
        let err = ok(cfg(1, &[p])).unwrap_err();
        assert!(err.contains("at least 223"), "{err}");
    }
    let fine = |c: f64| TDigestModelCfg {
        compression: c,
        ..cfg(1, &[1e-4])
    };
    assert!(ok(fine(222.0)).is_err() && ok(fine(223.0)).is_ok());
    assert!(ok(cfg(1, &[0.4, 0.4])).unwrap_err().contains("twice"));
    // The median is taken: its quantile is the best identified level, and
    // its tail the upper by convention (review 584, M21-6).
    assert!(ok(cfg(1, &[0.05, 0.5])).is_ok());
    assert!(ok(cfg(1, &[0.4999, 0.5001])).is_ok());
    for (c, good) in [
        (9.99, false),
        (10.0, true),
        (12.5, true),
        (1000.0, true),
        (f64::INFINITY, false),
        (f64::NAN, false),
    ] {
        let mut x = cfg(1, &[0.4]);
        x.compression = c;
        assert_eq!(ok(x).is_ok(), good, "{c}");
    }
    // The cap: the fullest state at the edge, and a byte under it.
    let c = cfg(3, &[0.4]);
    let most = c.max_bytes();
    let at = |cap: u64| {
        let mut x = cfg(3, &[0.4]);
        x.max_state_bytes = Some(cap);
        ok(x)
    };
    assert!(at(most).is_ok());
    assert!(at(most - 1).unwrap_err().contains("max_state_bytes"));
    assert!(at(0).is_err());
}

/// The state's bytes never pass what the settings bound, at any length.
#[test]
fn the_state_stays_within_its_bound() {
    let c = cfg(2, &[0.01, 0.4, 0.99]);
    let most = c.max_bytes();
    let mut m = TDigestModel::new(c).unwrap();
    let mut s = 5u64;
    for i in 0..50_000 {
        m.step(&[], &[Some(lcg(&mut s)), Some(-lcg(&mut s))], 1.0, 1.0);
        if i % 997 == 0 {
            assert!(m.bytes() <= most, "{} {most}", m.bytes());
        }
    }
    assert!(m.bytes() <= most);
}

/// Each tail mean is the partial-mass rule over the digest's own
/// centroids, worked out here from them, to rounding; and against the
/// exact tail mean of the rows it is within 2e-2 on a smooth stream of
/// 20,000 rows (the 0.01 tail holds 200 rows in two or three centroids).
#[test]
fn each_tail_mean_is_its_centroids_partial_mass_and_near_the_rows() {
    let levels = [0.01, 0.05, 0.4, 0.6, 0.95, 0.99];
    let mut m = TDigestModel::new(cfg(1, &levels)).unwrap();
    let mut s = 21u64;
    let mut rows = Vec::new();
    for _ in 0..20_000 {
        let v = lcg(&mut s) + lcg(&mut s) + lcg(&mut s);
        m.step(&[], &[Some(v)], 1.0, 1.0);
        rows.push(v);
    }
    rows.sort_by(f64::total_cmp);
    let step = m.predict(&[], 1.0);
    let centroids = m.digest(0).settled();
    let total: f64 = centroids.iter().map(|c| c.1).sum();
    // The centroid the level splits is counted at no further in than the
    // quantile `q` (`E[X | X <= q] <= q`).
    let by_hand = |p: f64, q: f64| {
        let (mass, order): (f64, Vec<(f64, f64)>) = if p < 0.5 {
            (p * total, centroids.clone())
        } else {
            ((1.0 - p) * total, centroids.iter().rev().copied().collect())
        };
        let (mut before, mut sum) = (0.0, 0.0);
        for (c, w) in order {
            let take = w.min(mass - before);
            let at = if take < w {
                if p < 0.5 { c.min(q) } else { c.max(q) }
            } else {
                c
            };
            sum += take * at;
            before += take;
            if before >= mass {
                break;
            }
        }
        sum / mass
    };
    for (li, &p) in levels.iter().enumerate() {
        let es = step.pred[6 + li];
        let want = by_hand(p, step.pred[li]);
        assert!(
            (es - want).abs() <= 1e-12 * want.abs(),
            "{p}: {es} vs {want}"
        );
        let k = (p * rows.len() as f64).round() as usize;
        let exact = if p < 0.5 {
            rows[..k].iter().sum::<f64>() / k as f64
        } else {
            rows[k..].iter().sum::<f64>() / (rows.len() - k) as f64
        };
        assert!(
            (es - exact).abs() <= 2e-2 * exact.abs(),
            "{p}: {es} vs {exact}"
        );
    }
}

/// Tails worked by hand: three rows of 0, 3 and 6, each its own centroid,
/// centred at ranks 0.5, 1.5 and 2.5. The 0.4 quantile is at rank 1.2,
/// 0.7 of the way from 0 to 3: 2.1. Its lower tail is the mass 1.2 from the
/// bottom, all of 0 and 0.2 of the 3, which the level splits and which is
/// counted at no further in than the quantile, 2.1: mean 0.35. The 0.6
/// quantile is at rank 1.8: 3.9; its upper tail all of 6 and 0.2 at
/// `max(3, 3.9)`: mean 5.65. At the centroid's own mean the lower tail read
/// 0.5, above its own quantile (review 584, M21-3).
#[test]
fn a_three_row_tail_mean_by_hand() {
    let mut m = TDigestModel::new(cfg(1, &[0.4, 0.6])).unwrap();
    for v in [0.0, 3.0, 6.0] {
        m.step(&[], &[Some(v)], 1.0, 1.0);
    }
    let step = m.predict(&[], 1.0);
    for (got, want) in step.pred.iter().zip([2.1, 3.9, 0.35, 5.65]) {
        assert!((got - want).abs() <= 1e-14, "{got} vs {want}");
    }
}

/// A compression whose state is past every cap is refused at the call, at
/// any size: at `2^64` and past it the byte count wrapped to 72 and passed,
/// and the first row asked for `usize::MAX` bytes (review 584, M21-5).
#[test]
fn a_huge_compression_is_refused_not_wrapped() {
    for c in [2f64.powi(60), 2f64.powi(64), 1e300] {
        let err = TDigestModel::new(TDigestModelCfg {
            compression: c,
            ..cfg(1, &[0.4])
        })
        .unwrap_err();
        assert!(err.contains("max_state_bytes"), "{c}: {err}");
        assert!(TDigest::max_bytes(c) > 1 << 60, "{c}");
    }
    // Inside the cap: built.
    assert!(TDigestModel::new(cfg(1, &[0.4])).is_ok());
}

/// A restored digest at any depth of its buffer holds no more than its
/// bound: a restored buffer's capacity is its length, and the next rows
/// doubled it past `8 delta`, for good (review 584, M21-12). Nor does a
/// fresh one reserve the full buffer on its first row.
#[test]
fn a_restored_state_stays_within_its_bound() {
    let c = cfg(1, &[0.01, 0.4, 0.99]);
    let most = c.max_bytes();
    let mut fresh = TDigestModel::new(c.clone()).unwrap();
    fresh.step(&[], &[Some(1.0)], 1.0, 1.0);
    assert!(fresh.bytes() < most / 4, "{} of {most}", fresh.bytes());
    for depth in [1usize, 37, 400, 799, 800, 1_250] {
        let mut m = TDigestModel::new(c.clone()).unwrap();
        let mut s = 9u64;
        for _ in 0..depth {
            m.step(&[], &[Some(lcg(&mut s))], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec(&m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut r = TDigestModel::restore(&state).unwrap();
        for i in 0..3_000 {
            r.step(&[], &[Some(lcg(&mut s))], 1.0, 1.0);
            assert!(
                r.bytes() <= most,
                "depth {depth} row {i}: {} of {most}",
                r.bytes()
            );
        }
    }
}

/// Before the first merge the buffer is the whole sample, read as its
/// rows: the quantile at `p` is the line between the rows whose centres
/// `i + 1/2` bracket rank `p N`, exactly as the rule reads the rows
/// themselves (review 584, M21-4; a merged copy was up to 2.3% off).
#[test]
fn the_rows_before_a_merge_are_read_as_themselves() {
    let levels = [0.01, 0.1, 0.5, 0.9, 0.99];
    let mut m = TDigestModel::new(cfg(1, &levels)).unwrap();
    let mut s = 13u64;
    let mut rows = Vec::new();
    for _ in 0..799 {
        let v = (1.0 - lcg(&mut s)).powf(-1.0 / 2.5);
        m.step(&[], &[Some(v)], 1.0, 1.0);
        rows.push(v);
    }
    assert!(
        m.digest(0).centroids().is_empty(),
        "the fixture: no merge yet"
    );
    rows.sort_by(f64::total_cmp);
    let step = m.predict(&[], 1.0);
    for (li, &p) in levels.iter().enumerate() {
        let t = p * rows.len() as f64;
        let i = (t - 0.5).floor() as usize;
        let f = t - 0.5 - i as f64;
        let want = rows[i] + f * (rows[i + 1] - rows[i]);
        assert!(
            (step.pred[li] - want).abs() <= 1e-12 * want.abs(),
            "{p}: {} vs {want}",
            step.pred[li]
        );
    }
}

/// Every tail mean is on its tail's side of its quantile -- `E[X | X <= q]
/// <= q` for every distribution -- at every level, the median's upper tail
/// included, on light and heavy tails, before and after the first merge; and
/// at levels 1e-3 and 1e-4 at a compression that resolves them, on a
/// million Pareto rows (review 584, M21-3 and M21-16).
#[test]
fn every_tail_mean_is_on_its_side_of_its_quantile() {
    let levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
    for n in [30usize, 799, 20_000] {
        for heavy in [false, true] {
            let mut m = TDigestModel::new(cfg(1, &levels)).unwrap();
            let mut s = 3u64 + n as u64;
            for _ in 0..n {
                let u = lcg(&mut s);
                let v = if heavy {
                    (1.0 - u).powf(-1.0 / 2.5)
                } else {
                    u + lcg(&mut s)
                };
                m.step(&[], &[Some(v)], 1.0, 1.0);
            }
            let step = m.predict(&[], 1.0);
            for (li, &p) in levels.iter().enumerate() {
                let (q, es) = (step.pred[li], step.pred[levels.len() + li]);
                if q.is_nan() {
                    continue;
                }
                let side = if p < 0.5 { es <= q } else { es >= q };
                assert!(side, "n {n} heavy {heavy} p {p}: es {es} q {q}");
            }
        }
    }
}

#[test]
#[ignore = "extended: a million rows (40 s in a debug build)"]
fn the_far_levels_at_a_compression_that_resolves_them() {
    let levels = [1e-4, 1e-3, 0.999, 0.9999];
    let mut m = TDigestModel::new(TDigestModelCfg {
        compression: 250.0,
        ..cfg(1, &levels)
    })
    .unwrap();
    let mut s = 1u64;
    let mut rows = Vec::with_capacity(1_000_000);
    for _ in 0..1_000_000 {
        let v = (1.0 - lcg(&mut s)).powf(-1.0 / 2.5);
        m.step(&[], &[Some(v)], 1.0, 1.0);
        rows.push(v);
    }
    rows.sort_by(f64::total_cmp);
    let step = m.predict(&[], 1.0);
    for (li, &p) in levels.iter().enumerate() {
        let (q, es) = (step.pred[li], step.pred[levels.len() + li]);
        let side = if p < 0.5 { es <= q } else { es >= q };
        assert!(side, "p {p}: es {es} q {q}");
        // Within the mass the outer centroid may hold, `sin^2(pi / delta)`.
        let at_most = rows.partition_point(|&v| v <= q) as f64 / rows.len() as f64;
        let bound = 2.0 * TDigest::resolved_from(250.0);
        assert!(
            (at_most - p).abs() <= bound,
            "p {p}: rank {at_most}, bound {bound}"
        );
    }
}

/// The bytes the most a digest can hold, in every state of it
/// ([`OnlineModel::grown_bytes`]): the settings', not none and not a byte.
#[test]
fn grown_bytes_is_the_most_the_settings_allow() {
    let c = cfg(2, &[0.1, 0.9]);
    let mut m = TDigestModel::new(c.clone()).unwrap();
    assert_eq!(m.grown_bytes(), Some(c.max_bytes()));
    for i in 0..50 {
        m.step(&[], &[Some(i as f64), Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.grown_bytes(), Some(c.max_bytes()));
    assert!(c.max_bytes() > 1);
}

/// The compression a refusal names takes the level, and one less does not:
/// at a level exactly where a compression begins to resolve it, and a hair
/// nearer the edge, on either side of the middle.
#[test]
fn a_refused_level_names_the_smallest_compression_that_takes_it() {
    let at = |compression: f64, p: f64| {
        let mut c = cfg(1, &[p]);
        c.compression = compression;
        TDigestModel::new(c).map(|_| ())
    };
    for whole in 11..200 {
        let edge = TDigest::resolved_from(f64::from(whole));
        for (side, need) in [(edge, whole), (edge * (1.0 - 1e-9), whole + 1)] {
            let e = at(10.0, side).unwrap_err().to_string();
            assert!(
                e.contains(&format!("compression to at least {need},")),
                "{whole}: {e}"
            );
            assert!(at(f64::from(need), side).is_ok());
            assert!(at(f64::from(need - 1), side).is_err());
        }
    }
}
