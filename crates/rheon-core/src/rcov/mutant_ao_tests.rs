//! The settings a realized covariance refuses at their edges, the jittered
//! return of a short stretch, and the Parzen kernel's diagonal.

use super::*;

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
        RcovCfg {
            noise_stride: noise,
            iv_stride: iv,
            bandwidth,
            ..cfg(RcovKind::Kernel, 2)
        }
        .validate_within(None)
    };
    let coarse = |r: Result<(), String>| r.unwrap_err().contains("must be greater than noise_stride");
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
            assert!((got[a] - want).abs() <= 1e-12, "m {m} {a}: {} {want}", got[a]);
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
            assert!((got[i] - want).abs() <= 1e-10, "H {h} {i}: {} {want}", got[i]);
        }
    }
}
