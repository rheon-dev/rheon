//! A window's regression sums: the forms a pooling is written in against each
//! other, and the sums a saved difference is read as.

use super::window::kish_of;
use super::*;
use crate::SplitMix64;
use crate::window::Aggregate;

pub(crate) const K: usize = 4;
pub(crate) const T: usize = 3;

pub(crate) struct Row {
    /// An intercept's 1 and the features.
    pub(crate) z: [f64; K],
    pub(crate) y: [Option<f64>; T],
    pub(crate) d: f64,
    pub(crate) w: f64,
}

/// A stream with a feature held for longer than the window, targets absent
/// in patterns of their own, uneven steps with a gap past the window now and
/// then, rows of weight 0, and a value `far` off now and then.
pub(crate) fn stream(n: usize, far: f64) -> Vec<Row> {
    let mut g = SplitMix64::new(7);
    (0..n)
        .map(|i| {
            let spike = if i % 71 == 40 { far } else { 0.0 };
            let z = [
                1.0,
                5.0 + g.uniform() + spike,
                if i % 90 < 50 { 0.3 } else { g.uniform() },
                g.uniform() - 0.5,
            ];
            let y = 2.0 * z[1] - z[3] + 0.2 * g.uniform();
            Row {
                z,
                y: [
                    Some(y),
                    (i % 3 != 1).then(|| z[2] + g.uniform()),
                    (i % 130 > 60 && i % 5 != 2).then(|| z[3] - g.uniform()),
                ],
                d: if i % 97 == 96 {
                    60.0
                } else {
                    0.5 + g.uniform()
                },
                w: if i % 41 == 17 { 0.0 } else { 0.5 + g.uniform() },
            }
        })
        .collect()
}

/// Sums pooled in the blocks' own words are those pooled as structs, to the
/// bit: rows alone, sums of a coarser partition, a target with no weight on
/// either side, a history below the normal range of the rows it meets, and
/// means a rounding apart.
#[test]
fn sums_pooled_in_place_are_those_pooled_as_structs() {
    use crate::window::words_of as words;
    let mut taken = [0; 2];
    for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
        let mut acc = Acc::new(T, K, 0, false);
        let mut entries: Vec<AccSnap> = Vec::new();
        for (i, r) in stream(200, 1e6).iter().enumerate() {
            let mut z = r.z;
            z[2] = 1e9 * (1.0 + f64::EPSILON * (i % 3) as f64);
            acc.part(&r.y, r.w, gaps);
            let row = AccRow {
                of: &acc.grams.of,
                z: &z,
                y: &r.y,
                w: r.w,
                gaps,
            };
            entries.push(row.owned());
            acc.learn(&z, &r.y, 0.9, r.w, gaps);
            entries.push(AccSnap::held(&acc, 0.8));
            if i % 50 == 49 {
                acc.clear_rows();
            }
        }
        entries.push(entries[1].emptied());
        for newer in entries.iter().filter(|s| s.row.is_none()).step_by(7) {
            for (at, block) in entries.iter().enumerate() {
                for f in [0.7, 1e-300 * 1e-10] {
                    let mut want = newer.clone();
                    want.pool_in(block, &[f], true);
                    let ((a, of), (b, its)) = (words(newer), words(block));
                    let mut out = vec![f64::NAN; a.len()];
                    let took = AccSnap::pool_words(&mut out, (&a, &of), (&b, &its), &[f]);
                    if want.grams.of != newer.grams.of {
                        // The block parts targets the newer sums do not: its
                        // Grams are more than there is room for.
                        assert!(!took, "{of:?} {its:?}");
                        continue;
                    }
                    assert!(took, "{at}: {of:?} {its:?}");
                    taken[usize::from(block.row.is_some())] += 1;
                    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&out), bits(&words(&want).0), "{at}");
                }
            }
        }
    }
    assert!(taken.iter().all(|&n| n > 1000), "{taken:?}");
}

/// A window saved as a difference of two sums, read once on its load, keeps
/// Kish's sizes of its rows: a thousand unit rows, then eleven light ones,
/// whose squares are the digits the difference loses first. Where it kept
/// none, the size is the count of the rows inside, and no size made of
/// rounding.
#[test]
fn a_converted_windows_sizes_are_its_rows_or_their_count() {
    let gaps = TargetGaps::Pairwise;
    let learn = |acc: &mut Acc, i: usize, w: f64| {
        let z = [1.0, 0.5 + 0.01 * (i % 7) as f64];
        acc.learn(&z, &[Some(1.0 + 0.1 * (i % 5) as f64)], 1.0, w, gaps);
    };
    for light in [1e-3, 1e-5, 1e-6, 1e-7, 1e-9] {
        let mut acc = Acc::new(1, 2, 0, true);
        (0..1000).for_each(|i| learn(&mut acc, i, 1.0));
        let old = acc.snapshot(1.0);
        (0..11).for_each(|i| learn(&mut acc, i, light));
        let s = AccSnap::of_prefix(&acc, &old, 1.0, &mut [0.0; 5]);
        let gram = &s.grams.grams[0];
        let (q, n) = (s.tm.as_ref().unwrap().q()[0], s.cross.nj[0]);
        for (what, size) in [
            ("the Gram's", kish_of((gram.w, gram.q, gram.rows.unwrap()))),
            ("the target's", kish_of((s.wj[0], Some(q), n))),
        ] {
            // Eleven rows of one weight: `(11 w)² / (11 w²) = 11`.
            let got = size.unwrap_or_else(|| panic!("{light}: {what}: no size"));
            let tol = if light > 1e-6 { 1e-2 } else { 1e-14 };
            assert!((got - 11.0).abs() <= tol, "{light}: {what}: {got}");
        }
    }
}
