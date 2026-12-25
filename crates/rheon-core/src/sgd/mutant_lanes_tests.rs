//! The row's standardization without its means and scales, and the one that
//! learns the row too (mutation testing of `standardize_z_into`,
//! `standardize_z_learning` and `standardize_row`'s choice of lanes). Each
//! is held, to the bit, to the functions it says it matches:
//! [`standardize_row`]'s `z`, [`standardize_row_learning`] and
//! [`EwDiag::update`].

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A row of `k` features: a constant column, one around a large level, one
/// that is always 0 (no spread even through the origin), and ordinary ones.
fn row(k: usize, st: &mut u64) -> Vec<f64> {
    (0..k)
        .map(|j| match j % 5 {
            // The last feature too: past the last full lane, in the loop.
            _ if j + 1 == k => 0.0,
            0 => 3.5,
            1 => 1e8 + lcg(st),
            4 => 0.0,
            _ => lcg(st) * (1.0 + j as f64) - 0.25 * j as f64,
        })
        .collect()
}

/// A scaler holding `rows` rows at weight 1, its slots `off + k`.
fn scaler(off: usize, k: usize, rows: usize, st: &mut u64) -> EwDiag {
    let mut sc = EwDiag::new(off + k);
    for _ in 0..rows {
        let mut x = vec![1.0; off];
        x.extend(row(k, st));
        sc.update(&x, 1.0, 1.0);
    }
    sc
}

/// The admitted weights and decays: a share of about 1e-6 for the history,
/// an ordinary one, and a history all but forgotten (a share below
/// `comp::FORGOTTEN`), which only the scalar loop takes from the row back.
const ADMITS: [(f64, f64); 6] = [
    (1.0, 1.0),
    (0.9, 2.5),
    (1.0, 1e8),
    (1e-20, 1.0),
    // A share so small that `a / b` is past the doubles.
    (1.0, 1e-310),
    // Over a history of one row, a share of exactly 1/1024, where the small
    // share's form of the deviation ends.
    (1.0, 1023.0),
];
/// Weights that learn nothing: 0, and one so small that its share of the
/// history's weight underflows to 0.
const NOTHING: [(f64, f64); 2] = [(0.95, 0.0), (1.0, 5e-324)];
/// Widths below the lanes, at them, and with tails of one to three features
/// past the last full vector of four, ordinary ones among them.
const WIDTHS: [usize; 10] = [1, 3, 11, 12, 13, 15, 17, 19, 23, 24];

#[test]
fn z_alone_is_standardize_rows_z_to_the_bit() {
    let mut st = 7u64;
    for k in WIDTHS {
        for off in [0, 1] {
            for rows in [0, 1, 40] {
                let sc = scaler(off, k, rows, &mut st);
                for (lam, admit) in ADMITS {
                    let x = row(k, &mut st);
                    let (mut z, mut mean, mut scale) = (vec![9.0; k], vec![0.0; k], vec![0.0; k]);
                    standardize_row(&sc, off, &x, lam, admit, 0.0, &mut z, &mut mean, &mut scale);
                    let mut alone = vec![9.0; k + 2];
                    standardize_z_into(&sc, off, &x, lam, admit, 0.0, &mut alone);
                    let what = format!("k {k} off {off} rows {rows} lam {lam} admit {admit}");
                    assert_eq!(bits(&alone[..k]), bits(&z), "{what}");
                    assert_eq!(alone[k..], [9.0, 9.0], "{what}: past the row");
                }
            }
        }
    }
}

#[test]
fn a_learned_row_is_standardize_row_learnings_and_leaves_updates_state() {
    let mut st = 13u64;
    let mut learned = 0;
    for k in WIDTHS {
        for off in [0, 1] {
            for rows in [0, 1, 40] {
                let base = scaler(off, k, rows, &mut st);
                for (lam, w) in ADMITS.into_iter().chain(NOTHING) {
                    let mut x = vec![1.0; off];
                    x.extend(row(k, &mut st));
                    let what = format!("k {k} off {off} rows {rows} lam {lam} w {w}");
                    let (mut a, mut b) = (base.clone(), base.clone());
                    let (mut za, mut zb) = (vec![9.0; k], vec![9.0; k]);
                    let (mut mean, mut scale) = (vec![0.0; k], vec![0.0; k]);
                    let fa = standardize_z_learning(&mut a, off, &x[off..], lam, w, 0.0, &mut za);
                    let fb = standardize_row_learning(
                        &mut b, off, &x, lam, w, 0.0, &mut zb, &mut mean, &mut scale,
                    );
                    assert_eq!(
                        fa.map(f64::to_bits),
                        fb.map(f64::to_bits),
                        "{what}: {fa:?} {fb:?}"
                    );
                    match fa {
                        Some(factor) => {
                            learned += 1;
                            assert_eq!(bits(&za), bits(&zb), "{what}");
                            assert_eq!(a, b, "{what}");
                            // The read that does not learn: its z, means and
                            // scales.
                            let (mut rz, mut rm, mut rs) =
                                (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
                            standardize_row(
                                &base,
                                off,
                                &x[off..],
                                lam,
                                w,
                                0.0,
                                &mut rz,
                                &mut rm,
                                &mut rs,
                            );
                            assert_eq!(bits(&za), bits(&rz), "{what}");
                            assert_eq!(bits(&mean), bits(&rm), "{what}: means");
                            assert_eq!(bits(&scale), bits(&rs), "{what}: scales");
                            let mut updated = base.clone();
                            updated.update(&x, factor, w);
                            assert_eq!(a, updated, "{what}: update's state");
                        }
                        // Nothing learned: nothing touched.
                        None => {
                            assert_eq!(a, base, "{what}");
                            assert_eq!(za, vec![9.0; k], "{what}");
                        }
                    }
                }
            }
        }
    }
    assert!(learned > 60, "{learned}");
}

/// Whether this machine has the lanes a standardization can run in.
fn has_lanes() -> bool {
    #[cfg(target_arch = "x86_64")]
    return x86_v3().is_some();
    #[cfg(target_arch = "aarch64")]
    return crate::shrink::aarch64_neon().is_some();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

/// How many times `f` ran a standardization in lanes.
fn lanes_taken(f: impl FnOnce()) -> usize {
    let before = LANES_TAKEN.with(std::cell::Cell::get);
    f();
    LANES_TAKEN.with(std::cell::Cell::get) - before
}

/// Each of the four standardizations runs in lanes from `LANES_FROM`
/// features on, and in the loop below it. A history all but forgotten is
/// read by the loop at any width, for the means it takes from the row back.
#[test]
fn a_row_is_standardized_in_lanes_from_their_width_on() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let from = LANES_FROM;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let from = 8;
    let mut st = 5u64;
    for k in [1, from - 1, from, from + 1, 2 * from] {
        let wide = usize::from(has_lanes() && k >= from);
        let sc = scaler(1, k, 10, &mut st);
        let raw: Vec<f64> = std::iter::once(1.0).chain(row(k, &mut st)).collect();
        let x = &raw[1..];
        let (mut z, mut mean, mut scale) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        for (lam, admit, want) in [(1.0, 1.0, wide), (1e-20, 1.0, 0)] {
            let n = lanes_taken(|| {
                standardize_row(&sc, 1, x, lam, admit, 0.0, &mut z, &mut mean, &mut scale);
            });
            assert_eq!(n, want, "standardize_row k {k} lam {lam}");
            let n = lanes_taken(|| standardize_z_into(&sc, 1, x, lam, admit, 0.0, &mut z));
            assert_eq!(n, want, "standardize_z_into k {k} lam {lam}");
        }
        let n = lanes_taken(|| {
            standardize_z_learning(&mut sc.clone(), 1, x, 1.0, 1.0, 0.0, &mut z).unwrap();
        });
        assert_eq!(n, wide, "standardize_z_learning k {k}");
        let n = lanes_taken(|| {
            let mut sc = sc.clone();
            standardize_row_learning(
                &mut sc, 1, &raw, 1.0, 1.0, 0.0, &mut z, &mut mean, &mut scale,
            )
            .unwrap();
        });
        assert_eq!(n, wide, "standardize_row_learning k {k}");
    }
}
