//! The discount's helpers against their definitions: the scale-safe norm, the
//! two capped forgetting rules, the intercept coupling and the per-slot
//! fallback's `M P Mᵀ`.

use super::*;
use crate::kalman::{Decay, KalmanCfg, KalmanObs};

/// Two features and an intercept, with `half` as the per-slot half-lives.
fn cfg_for(half: Vec<f64>, standardize: bool) -> KalmanCfg {
    KalmanCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: half,
        q: None,
        obs_var: Some(1.0),
        p0: 100.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    }
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-13 * b.abs()
}

/// `sqrt(Σ v²)` at every exponent, with a value that is not finite returned
/// as its size.
#[test]
fn the_norm_holds_at_every_exponent() {
    for e in [1.0, 1e200, 1e-200] {
        assert!(close(frob_norm(&[3.0 * e, -4.0 * e]), 5.0 * e), "{e}");
        assert!(
            close(frob_norm(&[e, -7.0 * e, 2.0 * e]), 54f64.sqrt() * e),
            "{e}"
        );
    }
    assert_eq!(frob_norm(&[]), 0.0);
    assert_eq!(frob_norm(&[0.0, -0.0]), 0.0);
    assert_eq!(frob_norm(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
    assert!(frob_norm(&[1.0, f64::NAN, 2.0]).is_nan());
}

/// A variance below the cap forgets by `f²` and no further than the cap, the
/// factor `s` it took being `min(f, sqrt(cap / λ))`; one at or past the cap
/// is left, and one that is not a positive number is dropped to nothing.
#[test]
fn a_variance_forgets_by_f_squared_and_never_past_the_cap() {
    for lam in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
        assert_eq!(cap_eigenvalue(lam, 4.0, 3.0), (0.0, 0.0), "{lam}");
    }
    for lam in [4.0, 7.0] {
        assert_eq!(cap_eigenvalue(lam, 4.0, 3.0), (lam, 1.0), "{lam}");
    }
    let cases = [
        // (λ, cap, f)
        (1.0, 100.0, 3.0),
        (1.0, 4.0, 3.0),
        (2.0, 100.0, 1.5),
        (0.25, 1.0, 1.0),
        (1.0, 4.0, 2.0),
        (1.0, 100.0, 1e200),
        (0.5, 8.0, f64::INFINITY),
        (1e-300, 1e10, 1e200),
        (1.0, f64::INFINITY, 3.0),
        (2.0, 9.0, 3.0),
    ];
    for (lam, cap, f) in cases {
        let (got, s) = cap_eigenvalue(lam, cap, f);
        let want_s = f.min(if cap / lam < f64::INFINITY {
            (cap / lam).sqrt()
        } else {
            cap.sqrt() / lam.sqrt()
        });
        assert!(close(s, want_s), "s {lam} {cap} {f}: {s} {want_s}");
        let want = (lam * f * f).min(cap);
        assert!(got <= cap, "past the cap {lam} {cap} {f}: {got}");
        assert!(close(got, want), "{lam} {cap} {f}: {got} {want}");
    }
    // `cap / λ` past the largest double, with `λ f²` just short of the cap:
    // the factor is still `min(f, sqrt(cap) / sqrt(λ))`.
    let (lam, f) = (2f64.powi(-1000), f64::MAX.sqrt());
    let cap = lam * f64::MAX * (1.0 + 5e-13);
    assert!((cap / lam).is_infinite() && (f * f).is_finite());
    let (got, s) = cap_eigenvalue(lam, cap, f);
    assert_eq!(s, f);
    assert_eq!(got, lam * (f * f));
    // A hair past the cap is cut to it, not let through.
    let (got, _) = cap_eigenvalue(0.25, 1.0, 2.0 * (1.0 + 2.5e-13));
    assert_eq!(got, 1.0);
}

/// The same rule on a standard deviation and the square root of the cap,
/// with no square taken: a factor that is not finite fills it to the cap.
#[test]
fn a_standard_deviation_forgets_by_f_and_never_past_the_cap() {
    for sig in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
        assert_eq!(cap_singular_value(sig, 2.0, 3.0), (0.0, 0.0), "{sig}");
    }
    for sig in [2.0, 5.0] {
        assert_eq!(cap_singular_value(sig, 2.0, 3.0), (sig, 1.0), "{sig}");
    }
    for (sig, cap, f) in [
        (1.0, 10.0, 3.0),
        (1.0, 2.0, 3.0),
        (0.5, 100.0, 1.5),
        (0.25, 1.0, 1.0),
        (1.0, 2.0, 2.0),
        (0.3, 1.2, 5.0),
        (5.0, 10.0, 3.0),
        (1e-200, 1e100, 1e150),
    ] {
        let (got, s) = cap_singular_value(sig, cap, f);
        let want_s = f.min(cap / sig);
        assert!(close(s, want_s), "s {sig} {cap} {f}: {s} {want_s}");
        assert!(got <= cap, "past the cap {sig} {cap} {f}: {got}");
        assert!(close(got, (sig * f).min(cap)), "{sig} {cap} {f}: {got}");
    }
    let (got, s) = cap_singular_value(0.5, 3.0, f64::INFINITY);
    assert_eq!((got, s), (3.0, 6.0));
    let (got, _) = cap_singular_value(0.5, 1.0, 2.0 * (1.0 + 2.5e-13));
    assert_eq!(got, 1.0);
}

const K: usize = 3;
type M3 = [[f64; K]; K];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..K).map(|l| a[i][l] * b[l][j]).sum()))
}

fn transpose(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// `T`, taking the covariance to current coordinates: `u₀ = x₀ + Σ cᵢ xᵢ`,
/// `uᵢ = aᵢ xᵢ`; and its inverse.
fn to_current(a: &[f64; K], c: &[f64; K]) -> (M3, M3) {
    let t = [[1.0, c[1], c[2]], [0.0, a[1], 0.0], [0.0, 0.0, a[2]]];
    let inv = [
        [1.0, -c[1] / a[1], -c[2] / a[2]],
        [0.0, 1.0 / a[1], 0.0],
        [0.0, 0.0, 1.0 / a[2]],
    ];
    (t, inv)
}

/// `T⁻¹ S T P Tᵀ S T⁻ᵀ`: each current coordinate's factor applied there.
fn expected(p: &M3, s: [f64; K], a: &[f64; K], c: &[f64; K]) -> M3 {
    let (t, inv) = to_current(a, c);
    let mut sm = [[0.0; K]; K];
    for i in 0..K {
        sm[i][i] = s[i];
    }
    let m = mul(&inv, &mul(&sm, &t));
    mul(&m, &mul(p, &transpose(&m)))
}

/// The lower-triangular `L = Cᵀ` of `P = C Cᵀ`, `C` upper triangular.
fn factor_of(p: &M3) -> Vec<f64> {
    let mut c = [[0.0; K]; K];
    for j in (0..K).rev() {
        let d = p[j][j] - (j + 1..K).map(|l| c[j][l] * c[j][l]).sum::<f64>();
        c[j][j] = d.max(0.0).sqrt();
        for i in 0..j {
            let v = p[i][j] - (j + 1..K).map(|l| c[i][l] * c[j][l]).sum::<f64>();
            c[i][j] = if c[j][j] > 0.0 { v / c[j][j] } else { 0.0 };
        }
    }
    (0..K)
        .flat_map(|i| (0..K).map(move |j| (i, j)))
        .map(|(i, j)| c[j][i])
        .collect()
}

fn of(p: &[f64]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| p[i * K + j]))
}

fn assert_near(got: &M3, want: &M3, what: &str) {
    let size = want.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..K {
        for j in 0..K {
            assert!(
                (got[i][j] - want[i][j]).abs() <= 1e-12 * size,
                "{what} [{i}][{j}]: {} {}",
                got[i][j],
                want[i][j]
            );
        }
    }
}

struct Ran {
    uniform: bool,
    p: M3,
    scale: [f64; K],
}

#[allow(clippy::too_many_arguments)]
fn fallback<const FACTOR: bool>(
    kalman: &Kalman,
    p: &M3,
    d: f64,
    cap: f64,
    a: &[f64; K],
    c: &[f64; K],
    phi: &[f64; K],
    revert: f64,
) -> Ran {
    let mut buf: Vec<f64> = if FACTOR {
        factor_of(p)
    } else {
        p.iter().flatten().copied().collect()
    };
    let (mut diag, mut scale, mut g, mut v) = ([0.0; K], [0.0; K], [7.0; K], [0.0; K]);
    let uniform = kalman.apply_discount_per_slot_fallback::<FACTOR>(
        &mut buf, d, cap, a, c, phi, &mut diag, &mut scale, &mut g, &mut v, revert,
    );
    let p = if FACTOR {
        of(&forms::factor_product(&buf, K))
    } else {
        of(&buf)
    };
    Ran { uniform, p, scale }
}

const P: M3 = [[2.0, 0.6, -0.4], [0.6, 3.0, 0.9], [-0.4, 0.9, 1.5]];
const A: [f64; K] = [1.0, 2.0, 0.5];
const C: [f64; K] = [0.0, 0.3, -0.7];
const PHI: [f64; K] = [1.0, 0.8, 0.5];

/// The diagonal of `P` in current coordinates.
fn current(p: &M3, a: &[f64; K], c: &[f64; K]) -> [f64; K] {
    let (t, _) = to_current(a, c);
    let cur = mul(&t, &mul(p, &transpose(&t)));
    std::array::from_fn(|i| cur[i][i])
}

/// Every slot forgets at its own half-life, `s = 2^(d (1 / 2h + r))`, held
/// back where it would pass the cap: `s = sqrt(cap / v)` for a variance `v`,
/// none for one at or past the cap. A pinned slot takes `phi`. The result is
/// `M P Mᵀ` for the factors applied in current coordinates, on the dense
/// covariance and on the factor alike.
#[test]
fn the_fallback_scales_each_slot_in_current_coordinates() {
    let half = [2.0, 5.0, f64::INFINITY];
    let (d, revert) = (1.5, 0.125);
    let free = |i: usize| (d * (1.0 / (2.0 * half[i]) + revert)).exp2();
    for standardize in [false, true] {
        let (a, c) = if standardize {
            (A, C)
        } else {
            ([1.0; K], [0.0; K])
        };
        let kalman = Kalman::new(cfg_for(half.to_vec(), standardize)).unwrap();
        let v = current(&P, &a, &c);
        // No cap, one that binds some slot, and one no slot can reach.
        for cap in [f64::INFINITY, 4.0, 1e6] {
            let s: [f64; K] = std::array::from_fn(|i| {
                if i == 2 {
                    PHI[2]
                } else if v[i] >= cap {
                    1.0
                } else {
                    free(i).min((cap / v[i]).sqrt())
                }
            });
            let want = expected(&P, s, &a, &c);
            let dense = fallback::<false>(&kalman, &P, d, cap, &a, &c, &PHI, revert);
            let factor = fallback::<true>(&kalman, &P, d, cap, &a, &c, &PHI, revert);
            for (what, got) in [("dense", &dense), ("factor", &factor)] {
                let case = format!("{what} standardize {standardize} cap {cap}");
                assert!(!got.uniform, "{case}");
                assert_near(&got.p, &want, &case);
                for i in 0..K {
                    assert!(
                        close(got.scale[i], s[i]),
                        "{case} s{i}: {:?} {s:?}",
                        got.scale
                    );
                }
            }
        }
    }
}

/// A slot without a variance, and one whose variance is not finite, keep
/// their size; a transition every sized slot shares is uniform, and one of 1
/// changes nothing.
#[test]
fn the_fallback_passes_over_unsized_slots_and_reports_a_uniform_scale() {
    let kalman = Kalman::new(cfg_for(vec![4.0], false)).unwrap();
    let id = ([1.0; K], [0.0; K]);
    let p: M3 = [[2.0, 0.0, 0.4], [0.0, 0.0, 0.0], [0.4, 0.0, 1.0]];
    let got = fallback::<false>(&kalman, &p, 2.0, f64::INFINITY, &id.0, &id.1, &PHI, 0.0);
    assert!(got.uniform);
    let f = 2f64.powf(2.0 / 8.0);
    assert!(close(got.scale[1], 1.0));
    assert_near(
        &got.p,
        &std::array::from_fn(|i| std::array::from_fn(|j| p[i][j] * f * f)),
        "f",
    );
    // d = 0: a uniform factor of 1.
    let got = fallback::<false>(&kalman, &P, 0.0, f64::INFINITY, &id.0, &id.1, &PHI, 0.0);
    assert!(got.uniform);
    assert_near(&got.p, &P, "d = 0");
    // Nothing sized.
    let none = [[0.0; K]; K];
    let got = fallback::<false>(&kalman, &none, 2.0, f64::INFINITY, &id.0, &id.1, &PHI, 0.0);
    assert!(got.uniform);
    assert_near(&got.p, &none, "unsized");
    // A variance that overflowed is kept, its slot not scaled.
    let mut p = P;
    p[1][1] = f64::INFINITY;
    let got = fallback::<false>(&kalman, &p, 2.0, f64::INFINITY, &id.0, &id.1, &PHI, 0.0);
    assert!(!got.uniform);
    assert_eq!(got.scale[1], 1.0);
    assert!(close(got.scale[0], f));
    // A cap too far above a tiny variance for their ratio: s = sqrt(cap) / sqrt(v).
    let mut p = P;
    p[0] = [1e-300, 0.0, 0.0];
    p[1][0] = 0.0;
    p[2][0] = 0.0;
    let got = fallback::<false>(&kalman, &p, 5000.0, 1e10, &id.0, &id.1, &PHI, 0.0);
    assert!(close(got.scale[0], 1e155), "{}", got.scale[0]);
}

/// The open intercept (no variance yet) is left alone, and a sized one forgets
/// with the slopes.
#[test]
fn the_fallback_leaves_an_open_intercept_alone() {
    let kalman = Kalman::new(cfg_for(vec![4.0, 2.0, 8.0], true)).unwrap();
    let mut p = P;
    p[0] = [0.0; K];
    p[1][0] = 0.0;
    p[2][0] = 0.0;
    let got = fallback::<false>(&kalman, &p, 2.0, f64::INFINITY, &A, &C, &PHI, 0.0);
    let s = [1.0, 2f64.powf(0.5), 2f64.powf(0.125)];
    let want: M3 = std::array::from_fn(|i| std::array::from_fn(|j| p[i][j] * s[i] * s[j]));
    assert_near(&got.p, &want, "open");
}

/// The coupling is the intercept's row of `T⁻¹ S T`, `cᵢ (s₀ − sᵢ)` on each
/// slot with a positive finite variance, and only for a standardized filter
/// with a sized intercept; it is reported when any entry is not 0.
#[test]
fn the_intercept_coupling_is_the_first_row_of_the_current_coordinate_transition() {
    let scale = [1.5, 1.25, 2.0];
    let run = |standardize, open, diag: [f64; K], s: [f64; K]| {
        let kalman = Kalman::new(cfg_for(vec![4.0], standardize)).unwrap();
        let mut g = [7.0; K];
        let any = kalman.discount_coupling(open, &diag, &C, &s, &mut g);
        (any, g)
    };
    let (any, g) = run(true, false, [1.0, 2.0, 3.0], scale);
    assert!(any);
    assert_eq!(g, [0.0, C[1] * (1.5 - 1.25), C[2] * (1.5 - 2.0)]);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let (any, g) = run(true, false, [1.0, bad, 3.0], scale);
        assert!(any, "{bad}");
        assert_eq!(g, [0.0, 0.0, C[2] * (1.5 - 2.0)], "{bad}");
    }
    // Every slope at the intercept's factor: nothing to couple.
    let (any, g) = run(true, false, [1.0, 2.0, 3.0], [1.5; K]);
    assert!(!any);
    assert_eq!(g, [0.0; K]);
    for (standardize, open) in [(false, false), (true, true), (false, true)] {
        let (any, _) = run(standardize, open, [1.0, 2.0, 3.0], scale);
        assert!(!any, "{standardize} {open}");
    }
    // Without an intercept there is nothing to couple into.
    let mut cfg = cfg_for(vec![4.0], true);
    cfg.fit_intercept = false;
    cfg.n_features = K;
    let kalman = Kalman::new(cfg).unwrap();
    let mut g = [7.0; K];
    assert!(!kalman.discount_coupling(false, &[1.0, 2.0, 3.0], &C, &scale, &mut g));
}
