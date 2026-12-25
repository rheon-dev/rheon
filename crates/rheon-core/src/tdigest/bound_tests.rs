//! The merge pass's bound on real rows (PLAN 1068): 2.2.0's rule, kept here
//! to build the digests it saved, beside the digest's own.

use super::*;

/// 2.2.0's merge pass, which nothing but the limit held.
fn merged_220(d: &TDigest, fresh: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut all = [d.centroids.as_slice(), fresh].concat();
    // Stable: centroids first on a tie.
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = all.iter().map(|x| x.1).sum();
    let (mut c, mut w) = all[0];
    let (mut before, mut q_lim) = (0.0, d.limit(0.0));
    let mut out = Vec::new();
    for &(ci, wi) in &all[1..] {
        if (before + w + wi) / total <= q_lim {
            w += wi;
            c += (ci - c) * wi / w;
        } else {
            out.push((c, w));
            before += w;
            q_lim = d.limit(before / total);
            (c, w) = (ci, wi);
        }
    }
    out.push((c, w));
    out
}

/// One row into a digest as 2.2.0 took it.
pub(crate) fn update_220(d: &mut TDigest, x: f64, w: f64) {
    if d.buffer.len() + 1 < d.buffer_cap() {
        return d.update(x, w);
    }
    let mut fresh = d.buffer.clone();
    fresh.insert(d.buffer.partition_point(|e| e.0 <= x), (x, w));
    d.centroids = merged_220(d, &fresh);
    d.buffer.clear();
    (d.lo, d.hi) = (d.lo.min(x), d.hi.max(x));
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// `n` normal rows about a level that moves by `slope` a row.
pub(crate) fn drifting(n: usize, slope: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let (u, v) = (lcg(&mut s).max(1e-300), lcg(&mut s));
            slope * i as f64 + (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        })
        .collect()
}

/// 300 rows of like weight, then rows of `1e-20`, too light to move their
/// sum, all above them in value and within `[0, 1]`.
pub(crate) fn light_above(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            if i < 300 {
                ((i * 37 % 300) as f64 / 600.0, 0.1 * (1 + i % 8) as f64)
            } else {
                (0.5 + (i * 7 % 1009) as f64 / 2018.0, 1e-20)
            }
        })
        .collect()
}

/// Feeds `rows` at forward weights, scaled back by `2^-64` as the model does,
/// holding each merge pass to 2.2.0's on the same digest: the same centroids
/// where 2.2.0's are within `delta + 1`, and else the same but the last,
/// which holds the rest. The number of passes 2.2.0's left past the bound,
/// and of those it did not.
fn passes(delta: f64, rows: &[(f64, f64)], half_life: f64) -> (usize, usize) {
    let most = delta as usize + 1;
    let mut d = TDigest::new(delta).unwrap();
    let (mut g, f) = (1.0, 0.5f64.powf(1.0 / half_life));
    let (mut past, mut within) = (0, 0);
    for &(x, w) in rows {
        g /= f;
        if g >= 2f64.powi(64) {
            d.halve_weights(64);
            g *= 2f64.powi(-64);
        }
        let mut old = d.clone();
        d.update(x, w * g);
        assert!(d.has_shape());
        if !d.buffer.is_empty() {
            continue;
        }
        update_220(&mut old, x, w * g);
        if old.centroids.len() <= most {
            assert_eq!(d, old);
            within += 1;
            continue;
        }
        past += 1;
        assert!(!old.has_shape());
        assert_eq!(d.centroids.len(), most);
        assert_eq!(d.centroids[..most - 1], old.centroids[..most - 1]);
        let rest = &old.centroids[most - 1..];
        let held: f64 = rest.iter().map(|c| c.1).sum();
        let last = d.centroids[most - 1];
        assert!((last.1 - held).abs() <= 1e-12 * held);
        assert!(last.0 >= rest[0].0 && last.0 <= rest[rest.len() - 1].0);
        // No rank of the digest is moved by more than its rounding.
        assert!(last.1 <= 4.0 * f64::EPSILON * d.weight(), "{last:?}");
    }
    (past, within)
}

/// A half-life of 8 rows on a falling level: the rows over 53 half-lives old
/// lie above the new ones and are each below the rounding of the total, and
/// 2.2.0 kept every one. The digest stays within its bound, and nowhere else
/// does a pass move a bit: on a steady or a rising level, under a half-life
/// long enough, and with no decay.
#[test]
fn a_pass_past_the_bound_is_cut_and_no_other_moves() {
    let unit = |xs: Vec<f64>| xs.into_iter().map(|x| (x, 1.0)).collect::<Vec<_>>();
    let falling = unit(drifting(4_000, -0.01, 1));
    let (past, _) = passes(100.0, &falling, 8.0);
    assert!(past > 0, "2.2.0's rule stayed within the bound");
    for (slope, half_life) in [
        (-0.01, 100.0),
        (-0.01, f64::INFINITY),
        (0.0, 8.0),
        (0.01, 8.0),
    ] {
        let rows = unit(drifting(4_000, slope, 1));
        assert_eq!(
            passes(100.0, &rows, half_life),
            (0, 5),
            "{slope} {half_life}"
        );
    }
    // By the weights alone, at the least compression and the default.
    for delta in [10.0, 100.0] {
        let (past, within) = passes(delta, &light_above(4_000), f64::INFINITY);
        assert!(past > 0 && within > 0, "{delta}: {past} {within}");
    }
}

/// A digest 2.2.0 left past the bound, with rows in its buffer.
fn oversized() -> TDigest {
    let mut d = TDigest::new(10.0).unwrap();
    // Four full buffers; one row more is held.
    for (x, w) in light_above(320) {
        update_220(&mut d, x, w);
    }
    d.update(0.5, 1.0);
    d
}

/// A loaded digest past `delta + 1` centroids is cut to them and goes on; one
/// at the bound is kept as it is, and one that is damaged besides is left as
/// it is, to be refused.
#[test]
fn an_oversized_digest_is_cut_as_it_loads_and_no_other_is_touched() {
    let old = oversized();
    assert!(old.centroids.len() > 11 && !old.has_shape());
    let mut cut = old.clone();
    cut.cut_loaded();
    assert!(cut.has_shape());
    assert_eq!(cut.buffer, old.buffer);
    assert_eq!((cut.lo, cut.hi), (old.lo, old.hi));
    assert!((cut.weight() - old.weight()).abs() <= 1e-12 * old.weight());
    for p in [0.25, 0.5, 0.75] {
        let (a, b) = (cut.quantile(p).unwrap(), old.quantile(p).unwrap());
        // The heavy rows lie in [0, 0.5]; a centroid of 11 spans at most a
        // fifth of the rank.
        assert!((a - b).abs() <= 0.1, "{p}: {a} {b}");
    }
    for (x, w) in light_above(500) {
        cut.update(x, w);
        assert!(cut.has_shape());
    }

    // At the bound, eleven centroids that another pass would merge.
    let mut full = old.clone();
    full.centroids = (0..11).map(|i| (f64::from(i) / 22.0, 1.0)).collect();
    let kept = full.clone();
    assert!(full.has_shape());
    full.cut_loaded();
    assert_eq!(full, kept);

    let damage: [fn(&mut TDigest); 4] = [
        |d| d.centroids[1].1 = -1e-30,
        |d| d.centroids.swap(0, 1),
        |d| d.hi = d.lo,
        |d| d.compression = 9.0,
    ];
    for (i, edit) in damage.into_iter().enumerate() {
        let mut bad = old.clone();
        edit(&mut bad);
        let kept = bad.clone();
        bad.cut_loaded();
        assert_eq!(bad, kept, "{i}");
        assert!(!bad.has_shape(), "{i}");
    }
}

/// A read of a digest whose buffer would take a pass past the bound is held
/// to it too, and folding a digest of another in is a pass like any other.
#[test]
fn a_read_and_a_fold_are_held_to_the_bound() {
    let rows = light_above(4_000);
    let mut d = TDigest::new(10.0).unwrap();
    let mut other = d.clone();
    let mut past = 0;
    for (i, &(x, w)) in rows.iter().enumerate() {
        d.update(x, w);
        if i >= 200 {
            other.update(x, w);
        }
        if !(d.centroids.is_empty() || d.buffer.is_empty()) {
            past += usize::from(merged_220(&d, &d.buffer).len() > 11);
            assert!(d.settled().len() <= 11, "row {i}");
        }
    }
    assert!(past > 0);
    d.merge_from(&other).unwrap();
    assert!(d.has_shape());
}
