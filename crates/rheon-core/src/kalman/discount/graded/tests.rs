//! The rotations on their own: rows whose turned form is known, each side of
//! every range the exponents are read in, and what every result satisfies.

use super::*;

fn graded(rows: &[(&[f64], f64)]) -> Graded {
    let mut g = Graded::default();
    g.begin(rows[0].0.len());
    for (row, e) in rows {
        g.push(row, *e);
    }
    g
}

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: {got:e} against {want:e}"
    );
}

/// A row is `2^n b`, `b`'s largest entry in `[1/2, 2)`, at every size of the
/// row and both signs of its exponent.
#[test]
fn a_row_is_held_as_a_whole_exponent_and_a_mantissa() {
    let tiny = f64::from_bits(1); // 2^-1074
    for (row, e) in [
        ([3.0, -0.25], 0.0),
        ([3.0, -0.25], 10.75),
        ([1e-160, 3e-170], 0.5),
        ([1e300, -1e290], 700.25),
        ([f64::MAX, 1.0], 0.0),
        ([3.0 * tiny, -tiny], 0.0),
        ([0.75, 1e-300], -3.5),
    ] {
        let g = graded(&[(&row, e)]);
        let big = g.b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!((0.5..2.0).contains(&big), "{row:?} {e}: {:?}", g.b);
        for (b, x) in g.b.iter().zip(row) {
            // `2^n b` against `2^e x`, both taken by `2^-n`.
            let whole = e.floor();
            let want = ldexp(x, whole as i64 - g.n[0]) * (e - whole).exp2();
            near(*b, want, 4e-16, "entry");
        }
    }
    let g = graded(&[(&[0.0, 0.0], 7.0)]);
    assert_eq!(g.b, [0.0, 0.0]);
}

/// A factor's exponent is its own up to `2^40` and `2^40` past it, where a
/// gap that is infinite, or not a number, is too.
#[test]
fn an_exponent_past_the_last_is_the_last() {
    let last = 1i64 << 40;
    for (e, want) in [
        ((last - 1) as f64 + 0.5, last - 1),
        (last as f64, last),
        ((last + 1) as f64, last),
        (1e300, last),
        (f64::INFINITY, last),
        (f64::NAN, last),
    ] {
        // `1 = 2^1 · 1/2`.
        assert_eq!(graded(&[(&[1.0], e)]).n, [want + 1], "{e}");
    }
    let half = graded(&[(&[1.0], (last - 1) as f64 + 0.5)]);
    near(half.b[0], 0.5f64.sqrt(), 1e-15, "part");
}

/// Two rows of one exponent turn by the angle of the plain rotation: `G Gᵀ =
/// [[2, 1], [1, 2]]` has the eigenvalues 3 and 1 on the diagonals.
#[test]
fn rows_of_one_exponent_turn_as_a_plain_rotation() {
    let g0 = [2f64.sqrt(), 0.0];
    let g1 = [0.5f64.sqrt(), 1.5f64.sqrt()];
    let mut g = graded(&[(&g0, 4.0), (&g1, 4.0)]);
    assert!(g.orthogonalize(MOST_SWEEPS));
    let mut l = [g.variance(0), g.variance(1)];
    l.sort_by(f64::total_cmp);
    near(l[0], 256.0, 1e-15, "small");
    near(l[1], 768.0, 1e-15, "large");
    for m in 0..2 {
        for q in g.vector(m) {
            near(q.abs(), 0.5f64.sqrt(), 1e-15, "vector");
        }
    }
}

/// On each side of the last exponent the doubles hold, `2^-1074`, and far past
/// it, the slow row loses its part along the fast one and nothing else moves:
/// `(3, 4)` beside `(1, 0)` leaves `(0, 4)`. The fast vector's share of the
/// slow slot is the exact `3 · 2^-δ` while that is a double and 0 after.
#[test]
fn a_pair_at_the_ends_of_the_exponents() {
    for order in [false, true] {
        for apart in [60i64, 1070, 1073, 1074, 1075, 1076, 1100, 5000, 1 << 40] {
            let (fast, slow) = ([1.0, 0.0], [3.0, 4.0]);
            let up = apart as f64;
            let (mut g, f, s) = if order {
                (graded(&[(&slow, 0.0), (&fast, up)]), 1, 0)
            } else {
                (graded(&[(&fast, up), (&slow, 0.0)]), 0, 1)
            };
            assert!(g.orthogonalize(MOST_SWEEPS));
            assert_eq!(g.variance(s), 16.0, "{apart}");
            assert_eq!(g.deviation(s), 4.0, "{apart}");
            let want = if apart > 1023 {
                f64::INFINITY
            } else {
                ldexp(1.0, apart)
            };
            assert_eq!(g.deviation(f), want, "{apart}");
            assert_eq!(g.vector(f)[f], 1.0);
            assert_eq!(g.vector(s)[s], 1.0);
            let part = ldexp(3.0, -apart);
            assert!(
                (g.vector(f)[s] - part).abs() <= f64::from_bits(2),
                "{apart}"
            );
            assert_eq!(g.vector(s)[f], -g.vector(f)[s], "{apart}");
        }
    }
}

/// Over random rows, exponents and widths past the four lanes of the sums:
/// the turned rows are orthogonal, `Qᵀ` is, and `Q diag(2^n) B` gives the rows
/// back, each to its own rounding.
#[test]
fn the_turned_rows_are_the_rows() {
    let mut state = 11u64;
    let mut unit = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for round in 0..200 {
        let r = 1 + round % 9;
        let w = r + round % 3;
        let spread = [0.0, 3.0, 40.0, 900.0][round % 4];
        let rows: Vec<Vec<f64>> = (0..r)
            .map(|_| (0..w).map(|_| unit() - 0.5).collect())
            .collect();
        let e: Vec<f64> = (0..r).map(|_| (spread * unit()).floor()).collect();
        let mut g = Graded::default();
        g.begin(w);
        for (row, &e) in rows.iter().zip(&e) {
            g.push(row, e);
        }
        assert!(g.orthogonalize(MOST_SWEEPS), "round {round}");
        for i in 0..r {
            for j in 0..r {
                let q = dot(g.vector(i), g.vector(j));
                let want = f64::from(i == j);
                assert!((q - want).abs() <= 2e-14, "round {round} Q [{i}][{j}] {q}");
                if i != j {
                    let cos = dot(g.row(i), g.row(j)) / (g.sq[i] * g.sq[j]).sqrt();
                    assert!(cos.abs() <= 1e-14, "round {round} rows {i} {j}: {cos}");
                }
            }
            near(g.sq[i], dot(g.row(i), g.row(i)), 1e-15, "sq");
        }
        // Row `i` over `2^e_i`: `Σ_m Q_im 2^(n_m − e_i) b_m`.
        for (i, row) in rows.iter().enumerate() {
            for (c, want) in row.iter().enumerate() {
                let got: f64 = (0..r)
                    .map(|m| g.vector(m)[i] * ldexp(g.row(m)[c], g.n[m] - e[i] as i64))
                    .sum();
                assert!(
                    (got - want).abs() <= 1e-13,
                    "round {round} [{i}][{c}] {got} {want}"
                );
            }
        }
    }
}

/// Rows that have not settled are said not to have: three rows with every pair
/// turned need a second sweep to see it, and one is not enough.
#[test]
fn rows_that_have_not_settled_say_so() {
    let rows = || {
        graded(&[
            (&[1.0, 0.5, 0.25], 0.0),
            (&[0.5, 1.0, 0.5], 1.0),
            (&[0.25, 0.5, 1.0], 2.0),
        ])
    };
    assert!(!rows().orthogonalize(1));
    assert!(!rows().orthogonalize(2));
    assert!(rows().orthogonalize(MOST_SWEEPS));
    // Orthogonal rows settle in the one sweep that finds them so.
    let mut settled = graded(&[(&[1.0, 0.0], 0.0), (&[0.0, 1.0], 3.0)]);
    assert!(settled.orthogonalize(1));
}

/// `Q diag(var) Qᵀ` and `Q diag(size) B̂`, `size = sqrt(var)`, are one matrix
/// and its factor; a direction of no length adds nothing to either.
#[test]
fn the_resized_rows_are_the_products_factor() {
    let mut g = graded(&[
        (&[1.0, 0.5, 0.25], 0.0),
        (&[0.5, 1.0, 0.5], 1.0),
        (&[0.25, 0.5, 1.0], 2.0),
    ]);
    assert!(g.orthogonalize(MOST_SWEEPS));
    let var = [4.0, 9.0, 0.25];
    let mut p = vec![0.0; 9];
    g.product(&var, &mut p);
    let mut n = Vec::new();
    g.resized(&var.map(f64::sqrt), &mut n);
    for i in 0..3 {
        for j in 0..3 {
            let want: f64 = (0..3)
                .map(|m| var[m] * g.vector(m)[i] * g.vector(m)[j])
                .sum();
            assert!((p[i * 3 + j] - want).abs() <= 1e-14, "product [{i}][{j}]");
            let got = dot(&n[i * 3..i * 3 + 3], &n[j * 3..j * 3 + 3]);
            assert!((got - want).abs() <= 1e-14, "factor [{i}][{j}]");
        }
    }
    let mut g = graded(&[(&[1.0, 0.0], 0.0), (&[0.0, 0.0], 1.0)]);
    assert!(g.orthogonalize(MOST_SWEEPS));
    g.resized(&[2.0, 5.0], &mut n);
    assert_eq!(n, [2.0, 0.0, 0.0, 0.0]);
}

/// `C_F C_Fᵀ = P_FF` and `C_I C_Fᵀ = P_IF`, whichever slots are named finite;
/// a slot with nothing of its own takes a column of zeros, and a variance
/// below 0 past rounding is refused.
#[test]
fn the_factors_rows_are_the_covariances() {
    let p = [
        4.0, 1.0, 0.5, -0.5, //
        1.0, 3.0, 0.2, 0.4, //
        0.5, 0.2, 2.0, 0.6, //
        -0.5, 0.4, 0.6, 1.0,
    ];
    let mut c = Vec::new();
    for (finite, pinned) in [
        (vec![0, 1, 2, 3], vec![]),
        (vec![3, 1], vec![0, 2]),
        (vec![0, 2, 3], vec![1]),
    ] {
        let w = finite.len();
        assert!(factor_rows(&p, 4, &finite, &pinned, &mut c));
        assert_eq!(c.len(), 4 * w);
        let slots: Vec<usize> = finite.iter().chain(&pinned).copied().collect();
        for (i, &pi) in slots.iter().enumerate() {
            for (j, &pj) in finite.iter().enumerate() {
                let got = dot(&c[i * w..(i + 1) * w], &c[j * w..(j + 1) * w]);
                assert!(
                    (got - p[pi * 4 + pj]).abs() <= 1e-15 * 8.0,
                    "[{pi}][{pj}] {got}"
                );
            }
        }
    }
    // The second slot twice the first.
    assert!(factor_rows(&[1.0, 2.0, 2.0, 4.0], 2, &[0, 1], &[], &mut c));
    assert_eq!(c, [1.0, 0.0, 2.0, 0.0]);
    // A slot of no variance at all, before one that has some.
    assert!(factor_rows(&[0.0, 0.0, 0.0, 9.0], 2, &[0, 1], &[], &mut c));
    assert_eq!(c, [0.0, 0.0, 0.0, 3.0]);
    // Its variance given the first `x` of its own: a covariance down to a
    // rounding below 0, refused past 1e-9.
    for (x, ok, own) in [
        (1e-6, true, true),
        (-1e-10, true, false),
        (-1e-8, false, false),
    ] {
        let p = [1.0, 2.0, 2.0, 4.0 * (1.0 + x)];
        assert_eq!(factor_rows(&p, 2, &[0, 1], &[], &mut c), ok, "{x}");
        if ok {
            assert_eq!(c[3] > 0.0, own, "{x}");
        }
    }
}

/// Rows nearly along one another, a pair of features a hair apart: the first
/// turn leaves the second a row of that hair's length, and the rounding of
/// the first's length is far more than its own. The pair is turned until
/// they are orthogonal to the rounding of both lengths, `r ε |b_i| |b_j|` for
/// `r` rows, with 2 more for the sum's own.
#[test]
fn a_pair_a_hair_apart_is_turned_until_both_are_settled() {
    for apart in [1e-3, 1e-5, 1e-7] {
        for e in [0.0, 1.0, 6.0] {
            for order in [false, true] {
                let near = [0.8, 0.6 + apart, 0.3 - 0.7 * apart];
                let (one, other) = ((&[0.8, 0.6, 0.3], e), (&near, 0.0));
                let rows: [(&[f64], f64); 2] = if order {
                    [(other.0, other.1), (one.0, one.1)]
                } else {
                    [(one.0, one.1), (other.0, other.1)]
                };
                let mut g = graded(&rows);
                assert!(g.orthogonalize(MOST_SWEEPS));
                let of = |i: usize, j: usize| {
                    crate::oracle::dot(g.row(i).iter().copied().zip(g.row(j).iter().copied()))
                };
                let cos = of(0, 1) / (of(0, 0) * of(1, 1)).sqrt();
                assert!(
                    cos.abs() <= 4.0 * f64::EPSILON,
                    "{apart:e} {e} {order}: {cos:e}"
                );
            }
        }
    }
}

/// The angle a pair is turned by is the one that makes it orthogonal, at once:
/// after a single sweep its two rows are, to their rounding, however far apart
/// their exponents are and whichever of them is longer.
#[test]
fn one_turn_makes_a_pair_orthogonal() {
    for apart in [0.0, 1.0, 2.0, 5.0, 30.0] {
        for (one, other) in [
            ([0.8, 0.6, 0.0], [0.6, 0.5, 0.7]),
            ([0.8, 0.6, 0.0], [-0.6, 0.5, 0.7]),
            ([0.5, 0.0, 0.1], [0.6, 0.9, -0.7]),
            ([0.9, 0.9, 0.9], [0.5, 0.2, -0.1]),
        ] {
            for rows in [
                [(&one[..], apart), (&other[..], 0.0)],
                [(&one[..], 0.0), (&other[..], apart)],
            ] {
                let mut g = graded(&rows);
                let of = |g: &Graded, i: usize, j: usize| {
                    crate::oracle::dot(g.row(i).iter().copied().zip(g.row(j).iter().copied()))
                };
                let cos = |g: &Graded| of(g, 0, 1) / (of(g, 0, 0) * of(g, 1, 1)).sqrt();
                assert!(cos(&g).abs() > 0.01, "{rows:?}: a pair to turn");
                assert!(!g.orthogonalize(1), "{rows:?}: turned");
                assert!(cos(&g).abs() <= 1e-15, "{rows:?}: {:e}", cos(&g));
            }
        }
    }
}

/// The squared lengths carried through a sweep are the turned rows' own, each
/// to its rounding: what a turn makes of `|b_i|²` and `|b_j|²`, and, where one
/// falls so far that the difference has lost its digits, the row summed again.
/// One sweep over a pair is one turn, so nothing refreshes them after it.
#[test]
fn a_turn_carries_both_lengths() {
    let hair = |by: f64| [0.8, 0.6 + by, 0.3 - 0.7 * by];
    for (one, other) in [
        ([0.8, 0.6, 0.0], [0.6, 0.5, 0.7]),
        ([0.8, 0.6, 0.0], [-0.6, 0.5, 0.7]),
        ([0.5, 0.0, 0.1], [0.6, 0.9, -0.7]),
        ([0.9, 0.9, 0.9], [0.5, 0.2, -0.1]),
        ([0.8, 0.6, 0.3], hair(1e-3)),
        ([0.8, 0.6, 0.3], hair(1e-6)),
        ([1.9, 1.9, 1.9], [1.9, 1.9, 1.9 - 1e-5]),
        ([0.5, 0.01, 0.0], [0.5, 0.0, 0.01]),
    ] {
        for apart in [0.0, 1.0, 2.0, 5.0, 30.0] {
            for rows in [
                [(&one[..], apart), (&other[..], 0.0)],
                [(&one[..], 0.0), (&other[..], apart)],
            ] {
                let mut g = graded(&rows);
                assert!(!g.orthogonalize(1), "{rows:?}: turned");
                for i in 0..2 {
                    let row = g.row(i).iter().copied();
                    let want = crate::oracle::dot(row.clone().zip(row));
                    near(g.sq[i], want, 4e-15, &format!("{rows:?} [{i}]"));
                }
            }
        }
    }
}

/// Where a turn takes most of a row's length, its square is summed again: the
/// difference holds no more digits than the length before it had. Pairs of long
/// rows near one line, of which the turn leaves one under a twentieth of its
/// square, the first in half the cases and the second in the others.
#[test]
fn a_length_that_falls_far_keeps_its_digits() {
    let mut s = 1212u64;
    let mut r = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut far = [0; 2];
    for case in 0..400 {
        let one: Vec<f64> = (0..12).map(|_| 0.9 + 0.09 * r()).collect();
        let by = 0.4 + 0.5 * r();
        let other: Vec<f64> = one.iter().map(|v| v - by * r()).collect();
        let rows = if case % 2 == 0 {
            [&one, &other]
        } else {
            [&other, &one]
        };
        let mut g = graded(&[(&rows[0][..], 0.0), (&rows[1][..], 0.0)]);
        let before: Vec<f64> = (0..2)
            .map(|i| crate::oracle::dot(g.row(i).iter().map(|&v| (v, v))))
            .collect();
        assert!(!g.orthogonalize(1), "{case}: turned");
        for (i, &was) in before.iter().enumerate() {
            let want = crate::oracle::dot(g.row(i).iter().map(|&v| (v, v)));
            near(g.sq[i], want, 4e-15, &format!("{case} [{i}]"));
            far[i] += usize::from(want < 0.05 * was && want > 0.5 / was);
        }
    }
    assert!(far.iter().all(|&n| n > 20), "{far:?}");
}
