//! `ewm_moments`' merge of summaries and its moments at a scale: a merge is
//! the rows learned one after another, and a stream scaled by a power of two
//! reports the same standardized moments, to rounding (the survivors of a
//! mutation sweep, 2026-12-24).

use super::*;
use crate::model::OnlineModel;

fn pow2(k: i32) -> f64 {
    libm::scalbn(1.0, k)
}

/// Two legs, the moments of every order to 4 and the Kish ratios to the
/// fourth.
fn pair_group() -> Group {
    Group::new(
        vec![Leg::of(0), Leg::of(1)],
        &[vec![4, 0], vec![0, 4], vec![2, 2], vec![3, 1], vec![1, 3]],
        vec![2, 3, 4],
    )
}

/// `(x, y, w, lam)`.
type Row2 = (f64, f64, f64, f64);

fn learned(g: &Group, rows: &[Row2]) -> (Summary, f64) {
    let mut s = Summary::empty(g);
    let mut lp = 1.0;
    let mut work = Work::default();
    for &(x, y, w, lam) in rows {
        s.learn(g, lam, w, &[x, y], &mut work);
        lp *= lam;
    }
    (s, lp)
}

/// `got` against `want`, the moments on a common scale and relative to the
/// spreads' own size.
fn same_summary(g: &Group, got: &Summary, want: &Summary, what: &str) {
    let close = |a: f64, b: f64, size: f64, label: &str| {
        assert!(
            (a - b).abs() <= 1e-10 * size.abs(),
            "{what}: {label}: {a:e} {b:e}"
        );
    };
    close(got.w, want.w, want.w, "W");
    for (i, (a, b)) in got.r.iter().zip(&want.r).enumerate() {
        close(*a, *b, *b, &format!("r {i}"));
    }
    let spread = |j: usize| {
        let at = g.at(&unit(2, j, 2)).unwrap();
        want.c[at].sqrt()
    };
    for j in 0..2 {
        let size = want.m[j].abs() + libm::scalbn(spread(j), want.e);
        close(
            got.m[j] + got.m_lo[j],
            want.m[j] + want.m_lo[j],
            size,
            &format!("mean {j}"),
        );
    }
    for (i, a) in g.keep.iter().enumerate() {
        let p = order(a) as i32;
        let size = spread(0).powi(a[0] as i32) * spread(1).powi(a[1] as i32);
        let got = libm::scalbn(got.c[i], (got.e - want.e) * p);
        close(got, want.c[i], size, &format!("moment {a:?}"));
    }
}

/// A merge of the summaries of `rows[..k]` and `rows[k..]` is the summary of
/// `rows` learned one after another.
fn merge_is_learning(rows: &[Row2], k: usize, what: &str) {
    let g = pair_group();
    let (mut a, _) = learned(&g, &rows[..k]);
    let (b, lp) = learned(&g, &rows[k..]);
    a.decay(lp);
    a.merge(&g, &b);
    let (whole, _) = learned(&g, rows);
    same_summary(&g, &a, &whole, &format!("{what} at {k}"));
}

/// `n` rows at `level` with a spread of `scale`, `y` tied to `x`, weights in
/// `[1/4, 5/4)` and decays in `[0.9, 1)`.
fn rows_at(seed: u64, n: usize, level: f64, scale: f64) -> Vec<Row2> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let (u, v, q, l) = (lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s));
            let x = u - 0.5;
            let y = 0.5 * x + v - 0.5;
            (
                level + scale * x * x * x.signum(),
                level + scale * y,
                0.25 + q,
                0.9 + 0.1 * l,
            )
        })
        .collect()
}

/// A merge is learning, at scale 0, at different scales on the two sides, and
/// where only the merge of the two passes a double's range.
#[test]
fn a_merge_of_two_summaries_is_the_rows_learned_in_turn() {
    let plain = rows_at(3, 12, 5.0, 2.0);
    for k in [1, 4, 6, 11] {
        merge_is_learning(&plain, k, "plain");
    }
    let small = rows_at(5, 6, 0.0, 1.0);
    let big = rows_at(7, 6, 0.0, 1e100);
    let bigger = rows_at(8, 6, 0.0, 1e90);
    for (a, b, what) in [
        (&small, &big, "small then big"),
        (&big, &small, "big then small"),
        (&bigger, &big, "two scales, the lower first"),
        (&big, &bigger, "two scales, the higher first"),
        (&big, &big, "one scale"),
    ] {
        let mut rows = a.clone();
        rows.extend(b.iter().copied());
        merge_is_learning(&rows, a.len(), what);
    }
    // Each side fits; the distance between their means, twice 1e77, does not
    // at order 4.
    let mut apart = rows_at(11, 8, 1e77, 1e70);
    apart.extend(rows_at(13, 8, -1e77, 1e70));
    merge_is_learning(&apart, 8, "sides apart");
    // A later side that decays the earlier one to nothing but keeps it.
    let mut gap = rows_at(17, 5, 4.0, 1.0);
    gap.extend(rows_at(19, 5, -9.0, 1.0));
    gap[5].3 = 1e-20;
    merge_is_learning(&gap, 5, "a long gap");
}

/// A merge with a one-row summary takes the mean as the row's own update
/// does, to the bit, at each side of `comp::FORGOTTEN` and at it: the
/// history's share `a` exactly `ε`, below it, above it, and far from it.
#[test]
fn a_merges_mean_is_the_rows_update_at_each_share() {
    let g = Group::new(vec![Leg::of(0)], &[vec![2]], vec![2]);
    let eps = f64::EPSILON;
    for (wa, wb) in [
        (eps, 1.0 - eps),
        (eps / 1024.0, 1.0),
        (eps / 1024.0, 1.0e3),
        (4.0 * eps, 1.0 - 4.0 * eps),
        (0.25, 0.75),
    ] {
        for (mean, x) in [(1e18, 1.0), (1.0, 1e18), (-3.0, 7.0)] {
            let mut work = Work::default();
            let mut a = Summary::empty(&g);
            a.learn(&g, 1.0, wa, &[mean], &mut work);
            let mut b = Summary::empty(&g);
            b.learn(&g, 1.0, wb, &[x], &mut work);
            let mut merged = a.clone();
            merged.merge(&g, &b);
            a.learn(&g, 1.0, wb, &[x], &mut work);
            assert_eq!(
                (merged.m[0].to_bits(), merged.m_lo[0].to_bits()),
                (a.m[0].to_bits(), a.m_lo[0].to_bits()),
                "shares {wa:e}, {wb:e} from {mean:e} to {x:e}"
            );
            assert_eq!(merged.r[0].to_bits(), a.r[0].to_bits());
        }
    }
}

/// The standardized moments and the correlation of a stream of `(x, y)`,
/// with rows of weight `2^-400` a `2^100` of the spread away, the values
/// times `2^k`, read after every row.
fn standardized_run(window: Option<usize>, k: i32) -> Vec<Vec<Result<f64, Withheld>>> {
    use MomentKind::Standardized;
    let mut t = vec![
        term("s3", 3, Standardized, true),
        term("k4", 4, Standardized, true),
    ];
    t.push(MomentTerm {
        name: "xy".into(),
        powers: vec![(Leg::of(0), 1), (Leg::of(1), 1)],
        kind: Standardized,
        bias: true,
    });
    let mut c = cfg(Decay::Lam(0.99), t);
    c.window_rows = window;
    c.max_state_bytes = Some(1 << 24);
    let mut m = EwmMoments::new(c).unwrap();
    let mut s = 23u64;
    let mut out = Vec::new();
    for i in 0..120 {
        let (u, v) = (lcg(&mut s) - 0.5, lcg(&mut s) - 0.5);
        let (mut x, mut y, mut w) = (u, 0.5 * u + v, 1.0);
        if i == 30 || i == 61 || i == 90 {
            (x, y, w) = (pow2(100), -pow2(99), pow2(-400));
        }
        let by = pow2(k);
        // `update_row`: the outlier is past the bank's input bound of 1e100.
        m.update_row(&[x * by, y * by], 1.0, w);
        out.push(m.read());
    }
    out
}

/// A stream's standardized moments are free of its units: scaled by `2^332`,
/// where the fourth moment passes a double's range, they are the small
/// stream's, with and without a window. A row of tiny weight and huge
/// deviation raises the scale again from a scale already held, and the
/// earlier rows' moments stay.
#[test]
fn a_streams_standardized_moments_are_free_of_its_units() {
    for window in [None, Some(40)] {
        let small = standardized_run(window, 0);
        let big = standardized_run(window, 332);
        for (i, (s, b)) in small.iter().zip(&big).enumerate() {
            for (j, (s, b)) in s.iter().zip(b).enumerate() {
                match (s, b) {
                    (Ok(s), Ok(b)) => {
                        assert!(gap(*b, *s) < 1e-9, "{window:?} row {i} term {j}: {b} {s}")
                    }
                    (s, b) => assert_eq!(s, b, "{window:?} row {i} term {j}"),
                }
            }
        }
    }
}

/// A window that holds rows on both sides of a gap of level, each side within
/// a double's range and the two apart not: the standardized moments are those
/// of the same rows divided by `2^256`.
#[test]
fn a_windows_sides_apart_read_as_the_small_stream_does() {
    use MomentKind::Standardized;
    let terms = vec![
        term("s3", 3, Standardized, true),
        term("k4", 4, Standardized, true),
    ];
    let run = |by: f64| {
        let mut c = cfg(Decay::Lam(0.99), terms.clone());
        c.window_rows = Some(20);
        let mut m = EwmMoments::new(c).unwrap();
        let mut s = 31u64;
        (0..80)
            .map(|i| {
                let level = if (i / 10) % 2 == 0 { 1e77 } else { -1e77 };
                m.step(&[(level + 1e70 * (lcg(&mut s) - 0.5)) * by], &[], 1.0, 1.0);
                m.read()
            })
            .collect::<Vec<_>>()
    };
    let big = run(1.0);
    let small = run(pow2(-256));
    for (i, (b, s)) in big.iter().zip(&small).enumerate() {
        for (b, s) in b.iter().zip(s) {
            match (b, s) {
                (Ok(b), Ok(s)) => assert!(gap(*b, *s) < 1e-9, "row {i}: {b} {s}"),
                (b, s) => assert_eq!(b, s, "row {i}"),
            }
        }
    }
}

/// Under a scale held for an order of 40, a row whose deviation is small
/// beside the scale's bound is formed in place, at the scale: the standardized
/// moment of the large stream is the small stream's.
#[test]
fn a_small_row_under_a_held_scale_is_formed_at_the_scale() {
    let c = cfg(
        Decay::Lam(1.0),
        vec![term("s40", 40, MomentKind::Standardized, true)],
    );
    let run = |k: i32| {
        let mut m = EwmMoments::new(c.clone()).unwrap();
        let mut out = Vec::new();
        // Symmetric, so the mean stays at 0 and the next rows' deviations are
        // their own values.
        for i in 0..20 {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            m.update_row(&[x * pow2(k)], 1.0, 1.0);
        }
        for i in 1..8 {
            m.update_row(&[f64::from(i) * pow2(k - 30)], 1.0, 1.0);
            out.push(m.read()[0]);
        }
        (out, m.sums[0].e)
    };
    let (big, e) = run(332);
    assert!(e > 0);
    let (small, _) = run(0);
    for (i, (b, s)) in big.iter().zip(&small).enumerate() {
        let (b, s) = (b.unwrap(), s.unwrap());
        assert!((b - s).abs() < 1e-9 * s.abs(), "row {i}: {b} {s}");
    }
}

/// A state at a scale is saved with its scale and goes on as it stood.
#[test]
fn a_scale_is_saved_with_the_state() {
    let c = cfg(
        Decay::Lam(0.99),
        vec![term("k4", 4, MomentKind::Standardized, true)],
    );
    let mut m = EwmMoments::new(c).unwrap();
    let mut s = 37u64;
    for _ in 0..20 {
        m.step(&[1e100 * (lcg(&mut s) - 0.5)], &[], 1.0, 1.0);
    }
    assert!(m.sums[0].e > 0);
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let state: crate::State = rmp_serde::from_slice(&bytes).unwrap();
    let mut back = EwmMoments::restore(&state).unwrap();
    assert_eq!(back.read(), m.read());
    for _ in 0..5 {
        let x = 1e100 * (lcg(&mut s) - 0.5);
        assert_eq!(
            back.step(&[x], &[], 1.0, 1.0).pred,
            m.step(&[x], &[], 1.0, 1.0).pred
        );
    }
    assert_eq!(back.read(), m.read());
}
