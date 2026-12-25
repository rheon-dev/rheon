//! The settings a realized covariance refuses at their edges, the jittered
//! return of a short stretch, and the Parzen kernel's diagonal.

use super::*;
use crate::OnlineModel as _;

fn cfg(kind: RcovKind, k: usize) -> RcovCfg {
    RcovCfg {
        n_features: k,
        kind,
        kernel: "parzen".into(),
        bandwidth: None,
        jitter: 2,
        theta: 1.0,
        psd: false,
        block_rows: Some(400),
        max_bandwidth: None,
        preavg_rows: None,
        noise_stride: 1,
        iv_stride: 20,
        iv_floor: None,
        spot: None,
    }
}

/// `iv_floor` is a number in `(0, 1]` and does nothing beside a given
/// bandwidth, which the kernel refuses; the other kinds refuse it as not
/// theirs.
#[test]
fn an_iv_floor_is_a_share_the_automatic_bandwidth_reads() {
    let with = |kind, floor: f64, bandwidth: Option<usize>| {
        RcovCfg {
            iv_floor: Some(floor),
            bandwidth,
            ..cfg(kind, 2)
        }
        .validate_within(None)
    };
    assert_eq!(with(RcovKind::Kernel, 0.05, None), Ok(()));
    assert_eq!(with(RcovKind::Kernel, 1.0, None), Ok(()));
    for bad in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        let err = with(RcovKind::Kernel, bad, None).unwrap_err();
        assert!(err.contains("iv_floor must be finite"), "{bad}: {err}");
    }
    let err = with(RcovKind::Kernel, 0.05, Some(4)).unwrap_err();
    assert!(err.contains("iv_floor has no effect"), "{err}");
    let err = with(RcovKind::Preavg, 0.05, None).unwrap_err();
    assert!(err.contains("applies only under"), "{err}");
    assert!(!err.contains("has no effect"), "{err}");
}

/// Under an automatic bandwidth the sparse grid is coarser than the dense
/// one; a stride past the ring's size is refused as too large instead.
#[test]
fn the_sparse_grid_is_coarser_than_the_noise_grid() {
    let with = |noise: usize, iv: usize, bandwidth: Option<usize>| {
        let c = RcovCfg {
            noise_stride: noise,
            iv_stride: iv,
            bandwidth,
            ..cfg(RcovKind::Kernel, 2)
        };
        c.validate_within(None).and_then(|()| c.refuse_unusable())
    };
    let coarse =
        |r: Result<(), String>| r.unwrap_err().contains("must be greater than noise_stride");
    assert!(coarse(with(20, 20, None)));
    assert!(coarse(with(20, 5, None)));
    assert_eq!(with(5, 20, None), Ok(()));
    assert_eq!(with(20, 5, Some(4)), Ok(()));
    let most = ring_most(None);
    assert!(coarse(with(most, most, None)), "at the ring's size still");
    for (noise, iv) in [(most + 1, most + 1), (most + 1, 1), (1, most + 1)] {
        let err = with(noise, iv, None).unwrap_err();
        assert!(!err.contains("must be greater than"), "{noise} {iv}: {err}");
    }
}

/// A stretch of `2m − 1` returns is one jittered return:
/// `mean(X_m .. X_{2m−1}) − mean(X_0 .. X_{m−1})` of the path `X` they sum to.
#[test]
fn a_stretch_of_two_jitters_is_the_difference_of_their_means() {
    for m in [2usize, 3, 5] {
        let c = RcovCfg {
            jitter: m,
            bandwidth: Some(3),
            ..cfg(RcovKind::Kernel, 2)
        };
        let mut r = Rcov::new(c).unwrap();
        let xs: Vec<Vec<f64>> = (0..2 * m - 1)
            .map(|i| vec![0.1 * i as f64 - 0.3, ((i * i) as f64).sin()])
            .collect();
        r.head = xs[..m].to_vec();
        r.tail = xs[m..].iter().cloned().collect();
        assert!(r.fuses(), "{m}");
        let got = r.fused();
        for a in 0..2 {
            let mut level = 0.0;
            let path: Vec<f64> = std::iter::once(0.0)
                .chain(xs.iter().map(|x| {
                    level += x[a];
                    level
                }))
                .collect();
            let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
            let want = mean(&path[m..2 * m]) - mean(&path[..m]);
            assert!(
                (got[a] - want).abs() <= 1e-12,
                "m {m} {a}: {} {want}",
                got[a]
            );
        }
    }
}

/// The diagonal of the Parzen realized kernel is `Γ_0 + 2 Σ_h k(h / (H+1)) Γ_h`
/// on the diagonal, `k` the Parzen weight.
#[test]
fn the_parzen_diagonal_is_the_kernel_sum() {
    let parzen_w = |x: f64| {
        if x <= 0.5 {
            1.0 - 6.0 * x * x + 6.0 * x * x * x
        } else {
            2.0 * (1.0 - x).powi(3)
        }
    };
    let k = 3;
    for h in [1usize, 2, 4, 7] {
        let gamma: Vec<f64> = (0..(h + 1) * k * k)
            .map(|i| ((i * 37 + 5) % 17) as f64 - 6.0)
            .collect();
        let got = Rcov::parzen_diag(&gamma, k, h);
        assert_eq!(got.len(), k);
        for i in 0..k {
            let mut want = gamma[i * k + i];
            for lag in 1..=h {
                let x = lag as f64 / (h as f64 + 1.0);
                want += 2.0 * parzen_w(x) * gamma[lag * k * k + i * k + i];
            }
            assert!(
                (got[i] - want).abs() <= 1e-10,
                "H {h} {i}: {} {want}",
                got[i]
            );
        }
    }
}

/// BNHLS's rule over the features whose inputs it can use: `H = ⌈mean of
/// c* ξ^(4/5) n^(3/5)⌉`, `ξ² = ω² / IV`, at least 1 and at most `most`.
fn rule(omega2: &[f64], iv: &[f64], n: f64, most: usize) -> usize {
    let hs: Vec<f64> = omega2
        .iter()
        .zip(iv)
        .filter(|&(&w, &v)| v > 0.0 && v.is_finite() && w.is_finite() && w >= 0.0)
        .map(|(&w, &v)| parzen_c_star() * (w / v).sqrt().powf(0.8) * n.powf(0.6))
        .filter(|h| h.is_finite())
        .collect();
    if hs.is_empty() {
        return 1.min(most);
    }
    let mean = hs.iter().sum::<f64>() / hs.len() as f64;
    (mean.ceil().max(1.0) as usize).min(most)
}

/// The diagonal of the Parzen kernel at `h` over the lagged products.
fn kernel_diag(gamma: &[f64], k: usize, h: usize) -> Vec<f64> {
    (0..k)
        .map(|i| {
            let mut v = gamma[i * k + i];
            for lag in 1..=h {
                v += 2.0 * parzen(lag as f64 / (h as f64 + 1.0)) * gamma[lag * k * k + i * k + i];
            }
            v
        })
        .collect()
}

/// The documented bandwidth: from the two-scale de-biased sparse variance
/// floored at `ω²`, two Parzen pilots; or with `iv_floor`, the raw sparse
/// variance at 1, else the de-biased one floored at its share of it.
#[allow(clippy::too_many_arguments)]
fn documented(
    omega2: &[f64],
    sparse: &[f64],
    n_sparse: f64,
    n_dense: f64,
    n: f64,
    gamma: &[f64],
    most: usize,
    floor: Option<f64>,
) -> usize {
    let k = omega2.len();
    let denom = 1.0 - n_sparse / n_dense;
    let usable = |w: f64, v: f64| v > 0.0 && v.is_finite() && w.is_finite() && w >= 0.0;
    let debiased = |w: f64, v: f64| {
        if denom > 0.0 && denom.is_finite() {
            (v - 2.0 * n_sparse * w) / denom
        } else {
            0.0
        }
    };
    let floored = |d: f64, at: f64| if d.is_finite() { d.max(at) } else { f64::NAN };
    let first: Vec<f64> = omega2
        .iter()
        .zip(sparse)
        .map(|(&w, &v)| {
            if !usable(w, v) {
                f64::NAN
            } else {
                match floor {
                    Some(1.0) => v,
                    Some(f) => floored(debiased(w, v), f * v),
                    None => floored(debiased(w, v), w),
                }
            }
        })
        .collect();
    let h0 = rule(omega2, &first, n, most);
    if floor.is_some() {
        return h0;
    }
    let pilot = |h: usize| {
        let ivs: Vec<f64> = kernel_diag(gamma, k, h)
            .into_iter()
            .zip(omega2)
            .map(|(d, &w)| {
                if d.is_finite() && w.is_finite() && w >= 0.0 {
                    d.max(w)
                } else {
                    f64::NAN
                }
            })
            .collect();
        rule(omega2, &ivs, n, most)
    };
    pilot(pilot(h0))
}

/// A strided sum of one offset holding `rv` over `count` steps.
fn strided(rv: &[f64], count: u64) -> StridedRv {
    let k = rv.len();
    let mut s = StridedRv::new(k, 1);
    s.rv = rv.to_vec();
    s.counts = vec![count];
    s
}

/// The bandwidth is the documented one over inputs on every side of each of
/// its conditions: variances and noises that are 0, negative, infinite or no
/// number, sparse grids as fine as the dense one, lagged products of either
/// sign, and each form of the floor.
#[test]
fn the_bandwidth_is_the_documented_rule() {
    let k = 3;
    let odd = [
        -1.0,
        0.0,
        1e-4,
        0.03,
        0.4,
        2.0,
        50.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut pick = move |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as usize % n
    };
    let mut reached = std::collections::HashSet::new();
    for round in 0..6000 {
        let most = [2usize, 7, 40][pick(3)];
        let floor = [None, None, Some(0.05), Some(1.0)][pick(4)];
        let count = [(3u64, 200u64), (10, 100), (100, 100), (200, 100), (1, 4000)][pick(5)];
        let n = [8.0, 300.0, 20_000.0][pick(3)];
        let c = RcovCfg {
            iv_floor: floor,
            ..cfg(RcovKind::Kernel, k)
        };
        let mut r = Rcov::new(c).unwrap();
        let mostly = round % 3 != 0;
        let mut feature = |positive: bool| {
            if positive && pick(4) != 0 {
                [1e-3, 0.02, 0.3, 1.5][pick(4)]
            } else {
                odd[pick(odd.len())]
            }
        };
        let omega2: Vec<f64> = (0..k).map(|_| feature(mostly)).collect();
        let sparse: Vec<f64> = (0..k).map(|_| feature(mostly)).collect();
        r.dense = strided(
            &omega2
                .iter()
                .map(|w| 2.0 * count.1 as f64 * w)
                .collect::<Vec<_>>(),
            count.1,
        );
        r.sparse = strided(&sparse, count.0);
        let scale = [0.01, 0.3, 3.0][pick(3)];
        let gamma: Vec<f64> = (0..(most + 1) * k * k)
            .map(|i| match pick(60) {
                0 => f64::INFINITY,
                1 => f64::NAN,
                v => scale * (v as f64 - 20.0 + (i % 7) as f64) / 20.0,
            })
            .collect();
        // What the model reads back, to the bit.
        let got_omega = r.dense.noise();
        let got_sparse = r.sparse.mean_rv();
        let want = documented(
            &got_omega,
            &got_sparse,
            count.0 as f64,
            count.1 as f64,
            n,
            &gamma,
            most,
            floor,
        );
        let got = r.bandwidth(n, &gamma, most);
        assert_eq!(
            got, want,
            "round {round}: floor {floor:?} count {count:?} n {n} most {most}"
        );
        reached.insert(got);
    }
    assert!(reached.len() > 20, "{reached:?}");
    // A bandwidth given is read as given, at most the ring's.
    let given = RcovCfg {
        bandwidth: Some(6),
        ..cfg(RcovKind::Kernel, k)
    };
    let r = Rcov::new(given).unwrap();
    assert_eq!(r.bandwidth(100.0, &[], 10), 6);
    assert_eq!(r.bandwidth(100.0, &[], 4), 4);
}

/// A state of 71 or earlier that stands inside a kernel stretch short of
/// `2m` returns, its lead already emitted, is closed as it stands; any other
/// stretch is kept, as is the same one of schema 72.
#[test]
fn an_old_state_inside_a_short_stretch_closes_it() {
    let m = 3;
    let held = |returns: usize, schema: u32| {
        let c = RcovCfg {
            jitter: m,
            bandwidth: Some(2),
            ..cfg(RcovKind::Kernel, 2)
        };
        let mut r = Rcov::new(c).unwrap();
        for i in 0..returns {
            let x = [0.1 * i as f64 - 0.2, ((i * i) as f64).sin()];
            r.step(&x, &[], 1.0, 1.0);
        }
        let mut s = r.state();
        s.schema_version = schema;
        let back = Rcov::restore(&s).unwrap();
        (r, back)
    };
    for (returns, closed) in [
        (1, false),
        (2, false),
        (3, true),
        (4, true),
        (5, true),
        (6, false),
    ] {
        for schema in [61, 67] {
            let (r, back) = held(returns, schema);
            if closed {
                assert!(
                    back.head.is_empty() && back.tail.is_empty(),
                    "{returns} {schema}"
                );
                assert!(back.fin.is_empty(), "{returns} {schema}");
                assert!(!r.head.is_empty(), "{returns}");
            } else {
                assert_eq!(back.head, r.head, "{returns} {schema}");
                assert_eq!(back.tail, r.tail, "{returns} {schema}");
            }
        }
        for schema in [72, 75, crate::SCHEMA_VERSION] {
            let (r, back) = held(returns, schema);
            assert_eq!(back.head, r.head, "{returns} {schema}");
            assert_eq!(back.tail, r.tail, "{returns} {schema}");
            assert_eq!(back.fin, r.fin, "{returns} {schema}");
        }
    }
}

/// One case of the bandwidth by hand, so the rule and its constant are held
/// apart from the code's own: with `iv_floor` at 1, every noise 0.01 and
/// every sparse variance 1, `H = ⌈3.5134 · 0.1^0.8 · 300^0.6⌉ = ⌈17.06⌉`.
#[test]
fn the_bandwidth_of_a_case_worked_by_hand() {
    let c = RcovCfg {
        iv_floor: Some(1.0),
        ..cfg(RcovKind::Kernel, 2)
    };
    let mut r = Rcov::new(c).unwrap();
    r.dense = strided(&[2.0, 2.0], 100);
    r.sparse = strided(&[1.0, 1.0], 10);
    assert_eq!(r.dense.noise(), [0.01, 0.01]);
    assert_eq!(r.sparse.mean_rv(), [1.0, 1.0]);
    assert_eq!(r.bandwidth(300.0, &[], 40), 18);
}
