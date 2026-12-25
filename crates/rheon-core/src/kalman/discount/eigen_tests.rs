//! The capped discount step against its definition, on covariances built from
//! a chosen rotation and chosen eigenvalues, so the expected result needs no
//! eigensolver.
//!
//! In current coordinates `P_cur = T P Tᵀ` (`T` the standardization and the
//! intercept's centring), the finite-half-life slots `F` hold
//! `F_d P_FF F_d = R diag(μ) Rᵀ`, `F_d = diag(f_p)`, `f_p = 2^(d (1/2h_p + r))`
//! (with one `f` for every slot, `P_FF = R diag(λ) Rᵀ` and `μ = λ f²`). The
//! step is `P' = T⁻¹ (S P_cur Sᵀ) T⁻ᵀ` with `S = block(diag(phi_I), R diag(s)
//! Rᵀ F_d)` and `s_m = sqrt(ν_m / μ_m)`:
//! - one `f`: `ν = λ` if `λ ≥ cap`, else `min(λ f², cap)`;
//! - distinct `f_p`: `ν = μ` if `μ ≤ cap`, else `min(μ, max(cap, q' P_FF q))`,
//!   `q` the eigenvector.

// Index loops read as the matrix formulas they check.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::kalman::{CovarianceForm, Decay, KalmanCfg, KalmanObs};

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

type Matrix = Vec<Vec<f64>>;

fn zeros(n: usize, m: usize) -> Matrix {
    vec![vec![0.0; m]; n]
}

fn eye(n: usize) -> Matrix {
    let mut e = zeros(n, n);
    for (i, row) in e.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    e
}

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let (n, m) = (a.len(), b[0].len());
    let mut out = zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            out[i][j] = (0..b.len()).map(|l| a[i][l] * b[l][j]).sum();
        }
    }
    out
}

fn tr(a: &Matrix) -> Matrix {
    let mut out = zeros(a[0].len(), a.len());
    for (i, row) in a.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            out[j][i] = *v;
        }
    }
    out
}

/// A rotation of order `n`, a product of plane rotations.
fn rotation_of(rng: &mut Rng, n: usize) -> Matrix {
    let mut r = eye(n);
    for i in 0..n {
        for j in i + 1..n {
            let (s, c) = rng.range(0.3, 1.2).sin_cos();
            let mut g = eye(n);
            g[i][i] = c;
            g[j][j] = c;
            g[i][j] = -s;
            g[j][i] = s;
            r = mul(&r, &g);
        }
    }
    r
}

struct Case {
    cfg: KalmanCfg,
    /// `P` in the filter's own coordinates.
    p: Matrix,
    a: Vec<f64>,
    c: Vec<f64>,
    phi: Vec<f64>,
    d: f64,
    revert: f64,
    cap: f64,
    want: Matrix,
    /// `Some` where the flag is fixed by the definition.
    uniform: Option<bool>,
}

struct Shape {
    k: usize,
    intercept: bool,
    standardize: bool,
    open: bool,
    /// Slots with `h = inf`.
    pinned: Vec<usize>,
    /// Slots with no variance.
    empty: Vec<usize>,
    distinct: bool,
}

fn build(rng: &mut Rng, s: &Shape, revert: f64, cap_at: f64) -> Case {
    let k = s.k;
    let off = usize::from(s.intercept);
    let base_h = rng.range(2.0, 6.0);
    let half: Vec<f64> = (0..k)
        .map(|i| {
            if s.pinned.contains(&i) {
                f64::INFINITY
            } else if s.distinct {
                base_h * (1.0 + i as f64 * 0.8)
            } else {
                base_h
            }
        })
        .collect();
    let a: Vec<f64> = (0..k)
        .map(|i| {
            if i < off || !s.standardize {
                1.0
            } else {
                rng.range(0.4, 2.5)
            }
        })
        .collect();
    let c: Vec<f64> = (0..k)
        .map(|i| {
            if i < off || !s.standardize {
                0.0
            } else {
                rng.range(-1.5, 1.5)
            }
        })
        .collect();
    let phi: Vec<f64> = (0..k).map(|_| rng.range(0.5, 1.0)).collect();
    let d = rng.range(0.5, 4.0);
    let active: Vec<usize> = (0..k)
        .filter(|&i| !s.empty.contains(&i) && !(s.open && i < off))
        .collect();
    let fin: Vec<usize> = active
        .iter()
        .copied()
        .filter(|&i| !s.pinned.contains(&i))
        .collect();
    let pin: Vec<usize> = active
        .iter()
        .copied()
        .filter(|&i| s.pinned.contains(&i))
        .collect();
    let f: Vec<f64> = (0..k)
        .map(|i| (d * (1.0 / (2.0 * half[i]) + revert)).exp2())
        .collect();
    let one_f = fin.iter().all(|&i| half[i] == half[fin[0]]);

    // `P_cur = U Uᵀ`: the finite block `F⁻¹ R diag(sqrt(μ))`, anything under it.
    let r = rotation_of(rng, fin.len());
    let mut lam: Vec<f64> = (0..fin.len())
        .map(|m| rng.range(0.2, 1.0) * 10f64.powi(m as i32))
        .collect();
    if rng.unit() < 0.5 {
        lam.reverse();
    }
    // `μ`, the eigenvalues after forgetting: of `F P_FF F`, or `λ f²`.
    let mu: Vec<f64> = if one_f {
        lam.iter().map(|l| l * f[fin[0]] * f[fin[0]]).collect()
    } else {
        lam.clone()
    };
    let order: Vec<usize> = fin.iter().chain(&pin).copied().collect();
    let n = order.len();
    let mut u = zeros(n, n);
    for (p, &i) in fin.iter().enumerate() {
        for m in 0..fin.len() {
            u[p][m] = if one_f {
                r[p][m] * lam[m].sqrt()
            } else {
                r[p][m] * mu[m].sqrt() / f[i]
            };
        }
    }
    for p in fin.len()..n {
        for m in 0..fin.len() {
            u[p][m] = rng.range(-0.8, 0.8);
        }
        u[p][p] = rng.range(0.5, 2.0);
    }
    let cur_n = mul(&u, &tr(&u));
    let mut cur = zeros(k, k);
    for (p, &i) in order.iter().enumerate() {
        for (q, &j) in order.iter().enumerate() {
            cur[i][j] = cur_n[p][q];
        }
    }

    // The cap, placed among the eigenvalues it is compared with.
    let ref_values: &[f64] = if one_f { &lam } else { &mu };
    let lo = ref_values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = ref_values.iter().copied().fold(0.0f64, f64::max);
    let cap = lo * (hi * 40.0 / lo).powf(cap_at);

    // `S`, on the slots' current coordinates.
    let mut sm = eye(k);
    for &i in &pin {
        sm[i][i] = phi[i];
    }
    let mut p_ff = zeros(fin.len(), fin.len());
    for p in 0..fin.len() {
        for q in 0..fin.len() {
            p_ff[p][q] = cur[fin[p]][fin[q]];
        }
    }
    let mut factor = zeros(fin.len(), fin.len());
    for m in 0..fin.len() {
        let s_m = if one_f {
            let f = f[fin[0]];
            if lam[m] >= cap {
                1.0
            } else {
                f.min((cap / lam[m]).sqrt())
            }
        } else {
            let q: Vec<f64> = (0..fin.len()).map(|p| r[p][m]).collect();
            let rayleigh: f64 = (0..fin.len())
                .map(|p| {
                    (0..fin.len())
                        .map(|t| q[p] * p_ff[p][t] * q[t])
                        .sum::<f64>()
                })
                .sum();
            let nu = if mu[m] <= cap {
                mu[m]
            } else {
                mu[m].min(cap.max(rayleigh))
            };
            (nu / mu[m]).sqrt()
        };
        factor[m][m] = s_m;
    }
    let mut block = mul(&mul(&r, &factor), &tr(&r));
    if !one_f {
        for row in &mut block {
            for (q, v) in row.iter_mut().enumerate() {
                *v *= f[fin[q]];
            }
        }
    }
    for (p, &i) in fin.iter().enumerate() {
        for (q, &j) in fin.iter().enumerate() {
            sm[i][j] = block[p][q];
        }
    }
    let cur_new = mul(&mul(&sm, &cur), &tr(&sm));

    // Back to the filter's coordinates, `T⁻¹ X T⁻ᵀ`.
    let mut t_inv = eye(k);
    for i in off..k {
        t_inv[i][i] = 1.0 / a[i];
        if off == 1 && !s.open {
            t_inv[0][i] = -c[i] / a[i];
        }
    }
    let p = mul(&mul(&t_inv, &cur), &tr(&t_inv));
    let want = mul(&mul(&t_inv, &cur_new), &tr(&t_inv));

    let uniform = (one_f && pin.is_empty()).then(|| {
        let f = f[fin[0]];
        lam.iter().all(|l| l * f * f <= cap * (1.0 - 1e-9)) || lam.iter().all(|&l| l >= cap)
    });

    let n_features = k - off;
    let cfg = KalmanCfg {
        n_features,
        n_targets: 1,
        fit_intercept: s.intercept,
        decay: Decay::Halflife(200.0),
        half_life: half,
        q: None,
        obs_var: Some(1.0),
        p0: 1e6,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: s.standardize,
        min_weight_holds_learning: false,
        noise_units: true,
        horizons: Vec::new(),
        obs: KalmanObs::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: true,
    };
    Case {
        cfg,
        p,
        a,
        c,
        phi,
        d,
        revert,
        cap,
        want,
        uniform,
    }
}

/// The factor `L = Cᵀ` of `P = C Cᵀ`, `C` upper triangular.
fn factor_of(p: &Matrix) -> Vec<f64> {
    let k = p.len();
    let mut c = zeros(k, k);
    for j in (0..k).rev() {
        let d = p[j][j] - (j + 1..k).map(|l| c[j][l] * c[j][l]).sum::<f64>();
        c[j][j] = if d > 1e-13 * p[j][j] { d.sqrt() } else { 0.0 };
        for i in 0..j {
            let v = p[i][j] - (j + 1..k).map(|l| c[i][l] * c[j][l]).sum::<f64>();
            c[i][j] = if c[j][j] > 0.0 { v / c[j][j] } else { 0.0 };
        }
    }
    tr(&c).concat()
}

/// The step on `buf`, the covariance or its factor, in place.
fn step_with<const FACTOR: bool>(
    kalman: &Kalman,
    case: &Case,
    buf: &mut [f64],
    cached: Option<f64>,
) -> bool {
    let k = case.p.len();
    let (mut diag, mut scale, mut g, mut v) =
        (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
    kalman.apply_discount_eigen::<FACTOR>(
        buf,
        case.d,
        case.cap,
        &case.a,
        &case.c,
        &case.phi,
        &mut diag,
        &mut scale,
        &mut g,
        &mut v,
        cached,
        case.revert,
    )
}

fn step<const FACTOR: bool>(kalman: &Kalman, case: &Case, buf: &mut [f64]) -> bool {
    step_with::<FACTOR>(kalman, case, buf, None)
}

fn run<const FACTOR: bool>(case: &Case, cached: Option<f64>) -> (bool, Matrix) {
    let kalman = Kalman::new(case.cfg.clone()).unwrap();
    let kalman = if FACTOR {
        kalman
            .with_covariance_form(CovarianceForm::SquareRoot)
            .unwrap()
    } else {
        kalman
    };
    let k = case.p.len();
    let mut buf = if FACTOR {
        factor_of(&case.p)
    } else {
        case.p.concat()
    };
    let uniform = step_with::<FACTOR>(&kalman, case, &mut buf, cached);
    let p = if FACTOR {
        crate::kalman::forms::factor_product(&buf, k)
    } else {
        buf
    };
    (uniform, p.chunks(k).map(<[f64]>::to_vec).collect())
}

fn check<const FACTOR: bool>(case: &Case, what: &str) {
    let (uniform, got) = run::<FACTOR>(case, None);
    let size = case
        .want
        .iter()
        .flatten()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let k = got.len();
    for i in 0..k {
        for j in 0..k {
            assert!(
                (got[i][j] - case.want[i][j]).abs() <= 1e-9 * size,
                "{what} [{i}][{j}]: {} want {} (size {size:e}, cap {})",
                got[i][j],
                case.want[i][j],
                case.cap
            );
        }
    }
    if let Some(want) = case.uniform {
        assert_eq!(uniform, want, "{what} uniform");
    }
}

fn shapes() -> Vec<Shape> {
    let mut out = Vec::new();
    for k in [2usize, 3, 4] {
        for (intercept, standardize, open) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, true, true),
            (false, true, false),
        ] {
            for distinct in [false, true] {
                let off = usize::from(intercept);
                let slopes: Vec<usize> = (off..k).collect();
                let mut pinned_sets = vec![vec![]];
                if slopes.len() >= 2 {
                    pinned_sets.push(vec![slopes[slopes.len() - 1]]);
                    pinned_sets.push(vec![slopes[0]]);
                }
                if slopes.len() >= 3 {
                    // Two pinned slots: their block's off-diagonal too.
                    pinned_sets.push(vec![slopes[0], slopes[slopes.len() - 1]]);
                }
                for pinned in pinned_sets {
                    let mut empties = vec![vec![]];
                    if slopes.len() >= 3 {
                        empties.push(vec![slopes[1]]);
                    }
                    for empty in empties {
                        out.push(Shape {
                            k,
                            intercept,
                            standardize,
                            open,
                            pinned: pinned.clone(),
                            empty,
                            distinct,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Every shape of slots, caps from below the smallest eigenvalue to past the
/// largest forgetting factor, on the dense covariance and on its factor.
/// The shapes run one after another on the thread, so the scratch carries
/// from one order to the next.
#[test]
fn the_discount_step_is_the_capped_block_congruence() {
    let mut rng = Rng(17);
    for round in 0..12 {
        for (n, shape) in shapes().iter().enumerate() {
            let has_finite = (usize::from(shape.intercept && shape.open)..shape.k)
                .any(|i| !shape.pinned.contains(&i) && !shape.empty.contains(&i));
            if !has_finite {
                continue;
            }
            let cap_at = rng.unit();
            let revert = if round % 3 == 0 {
                rng.range(0.01, 0.2)
            } else {
                0.0
            };
            let case = build(&mut rng, shape, revert, cap_at);
            let what = format!(
                "round {round} shape {n} (k {} int {} std {} open {} pin {:?} empty {:?} distinct {})",
                shape.k,
                shape.intercept,
                shape.standardize,
                shape.open,
                shape.pinned,
                shape.empty,
                shape.distinct
            );
            check::<false>(&case, &format!("dense {what}"));
            check::<true>(&case, &format!("factor {what}"));
        }
    }
}

/// A factor computed for the row is used only where it is the whole rule:
/// one half-life for every slot, and no reversion to add.
#[test]
fn a_cached_factor_stands_only_for_one_half_life_without_reversion() {
    let shape = |distinct| Shape {
        k: 3,
        intercept: false,
        standardize: false,
        open: false,
        pinned: vec![],
        empty: vec![],
        distinct,
    };
    let mut rng = Rng(5);
    let mut case = build(&mut rng, &shape(false), 0.0, 1.0);
    case.cap = f64::INFINITY;
    let scalar = case.cfg.half_life[0];
    let product = |p: &Matrix, s: f64| -> Matrix {
        p.iter()
            .map(|r| r.iter().map(|v| v * s).collect())
            .collect()
    };
    let cached = Some(3.0);
    // A scalar half-life: the cached factor is taken as given.
    case.cfg.half_life = vec![scalar];
    let (_, got) = run::<false>(&case, cached);
    assert_eq!(got, product(&case.p, 9.0));
    // The same half-life written per slot, and one with a reversion rate,
    // compute their own.
    let f = (case.d / (2.0 * scalar)).exp2();
    case.cfg.half_life = vec![scalar; 3];
    let (_, got) = run::<false>(&case, cached);
    for (g, w) in got.concat().iter().zip(product(&case.p, f * f).concat()) {
        assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{g} {w}");
    }
    case.cfg.half_life = vec![scalar];
    case.revert = 0.25;
    let f = (case.d * (1.0 / (2.0 * scalar) + 0.25)).exp2();
    let (_, got) = run::<false>(&case, cached);
    for (g, w) in got.concat().iter().zip(product(&case.p, f * f).concat()) {
        assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{g} {w}");
    }
}

/// A filter of `k` slopes, no intercept, unstandardized, at these half-lives,
/// and the step's inputs for `P`.
fn plain(half: Vec<f64>, p: Matrix, d: f64, cap: f64) -> Case {
    let k = half.len();
    let shape = Shape {
        k,
        intercept: false,
        standardize: false,
        open: false,
        pinned: vec![],
        empty: vec![],
        distinct: false,
    };
    let mut case = build(&mut Rng(1), &shape, 0.0, 1.0);
    case.cfg.half_life = half;
    case.want = p.clone();
    case.p = p;
    case.phi = vec![1.0; k];
    case.d = d;
    case.cap = cap;
    case.uniform = None;
    case
}

fn diagonal(v: &[f64]) -> Matrix {
    let mut p = zeros(v.len(), v.len());
    for (i, x) in v.iter().enumerate() {
        p[i][i] = *x;
    }
    p
}

/// `R diag(v) Rᵀ` for a rotation that mixes every slot.
fn rotated(v: &[f64]) -> Matrix {
    let r = rotation_of(&mut Rng(3), v.len());
    let m = mul(&mul(&r, &diagonal(v)), &tr(&r));
    // Symmetric to the bit, so that the factor's product returns it.
    (0..v.len())
        .map(|i| (0..v.len()).map(|j| m[i.min(j)][i.max(j)]).collect())
        .collect()
}

fn flat(m: &Matrix) -> Vec<u64> {
    m.iter().flatten().map(|v| v.to_bits()).collect()
}

/// Pinned slots alone take their `phi`: one `phi` scales the covariance,
/// distinct ones each their own, and a covariance with no variance is left.
#[test]
fn pinned_slots_alone_take_their_transition() {
    let p = rotated(&[1.0, 2.0, 3.0]);
    for phi in [[0.5; 3], [0.5, 0.8, 0.9]] {
        let mut case = plain(vec![f64::INFINITY; 3], p.clone(), 2.0, 10.0);
        case.phi = phi.to_vec();
        for i in 0..3 {
            for j in 0..3 {
                case.want[i][j] = phi[i] * p[i][j] * phi[j];
            }
        }
        case.uniform = Some(phi[1] == phi[0]);
        check::<false>(&case, "dense pinned");
        check::<true>(&case, "factor pinned");
    }
    let mut case = plain(vec![f64::INFINITY; 2], zeros(2, 2), 2.0, 10.0);
    case.phi = vec![0.5; 2];
    case.uniform = Some(true);
    check::<false>(&case, "dense nothing sized");
    check::<true>(&case, "factor nothing sized");
}

/// A covariance that is not positive definite is not repaired: it is scaled
/// slot by slot, each positive variance by its own factor, and the slot with
/// a negative variance keeps its size.
#[test]
fn an_indefinite_covariance_forgets_slot_by_slot() {
    let p = vec![
        vec![-1e-12, 0.3, 0.2],
        vec![0.3, 1.0, 0.1],
        vec![0.2, 0.1, 2.0],
    ];
    let mut case = plain(vec![2.0, 2.0, 4.0], p.clone(), 2.0, f64::INFINITY);
    let s = [1.0, 2f64.powf(0.5), 2f64.powf(0.25)];
    for i in 0..3 {
        for j in 0..3 {
            case.want[i][j] = p[i][j] * s[i] * s[j];
        }
    }
    case.uniform = Some(false);
    check::<false>(&case, "indefinite");
}

/// A variance a hair past the cap once it has forgotten is cut to the cap, on
/// every path that could take the forgetting whole.
#[test]
fn a_variance_a_hair_past_the_cap_is_cut_to_it() {
    // `d = 2h`, so the first slot forgets by `f = 2`; the cap is 4.
    let near = 1.0 + 5e-13;
    for half in [[3.0, 3.0], [3.0, 6.0]] {
        let case = plain(half.to_vec(), diagonal(&[near * near, 1e-20]), 6.0, 4.0);
        for (what, (_, got)) in [
            ("dense", run::<false>(&case, None)),
            ("factor", run::<true>(&case, None)),
        ] {
            assert!(
                got[0][0] <= 4.0 * (1.0 + 2e-15) && got[0][0] >= 4.0 * (1.0 - 1e-12),
                "{what} {half:?}: {:e}",
                got[0][0] - 4.0
            );
        }
    }
}

/// The same after forgetting by 4, where `f²` and `2f` part: `λ f²` is half
/// again past the cap.
#[test]
fn a_variance_past_the_cap_after_a_long_gap_is_cut_to_it() {
    for half in [[3.0, 3.0], [3.0, 6.0]] {
        let case = plain(half.to_vec(), diagonal(&[0.375, 1e-20]), 12.0, 4.0);
        for (what, (_, got)) in [
            ("dense", run::<false>(&case, None)),
            ("factor", run::<true>(&case, None)),
        ] {
            assert!(
                (got[0][0] - 4.0).abs() <= 1e-12,
                "{what} {half:?}: {}",
                got[0][0]
            );
        }
    }
}

/// With every direction at or past the cap there is nothing to forget: the
/// covariance keeps its bits.
#[test]
fn a_covariance_past_the_cap_keeps_its_bits() {
    let case = plain(vec![3.0; 3], rotated(&[10.0, 20.0, 40.0]), 6.0, 4.0);
    let (uniform, got) = run::<false>(&case, None);
    assert!(uniform);
    assert_eq!(flat(&got), flat(&case.p), "dense");
    let (uniform, _) = run::<true>(&case, None);
    assert!(uniform);
    let kalman = Kalman::new(case.cfg.clone())
        .unwrap()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    let mut l = factor_of(&case.p);
    let before: Vec<u64> = l.iter().map(|v| v.to_bits()).collect();
    step::<true>(&kalman, &case, &mut l);
    assert_eq!(
        l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        before,
        "factor"
    );
}

/// With every direction under the cap once it has forgotten, the factor is
/// scaled entry by entry, though the Frobenius norm that would show it
/// without a decomposition is past the cap.
#[test]
fn a_factor_under_the_cap_in_every_direction_is_only_scaled() {
    let (d, cap) = (6.0_f64, 4.0);
    for half in [[3.0; 3], [3.0, 6.0, 12.0]] {
        let f: Vec<f64> = half.iter().map(|h| libm::exp2(d / (2.0 * h))).collect();
        // `F P F` with every eigenvalue near 0.64 of the cap.
        let mu = rotated(&[2.5, 2.56, 2.62]);
        let p: Matrix = (0..3)
            .map(|i| (0..3).map(|j| mu[i][j] / (f[i] * f[j])).collect())
            .collect();
        let case = plain(half.to_vec(), p, d, cap);
        let kalman = Kalman::new(case.cfg.clone())
            .unwrap()
            .with_covariance_form(CovarianceForm::SquareRoot)
            .unwrap();
        let mut l = factor_of(&case.p);
        let want: Vec<u64> = l
            .iter()
            .enumerate()
            .map(|(n, v)| (v * f[n % 3]).to_bits())
            .collect();
        step::<true>(&kalman, &case, &mut l);
        assert_eq!(
            l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want,
            "{half:?}"
        );
    }
}

/// A variance far below the rest of the doubles' range still forgets by its
/// whole factor over a long gap: `f² λ`, with `f` near `1e135`.
#[test]
fn a_tiny_variance_forgets_by_its_whole_factor() {
    let d = 896.0;
    let case = plain(vec![1.0, 2.0], diagonal(&[1e-300, 1e-300]), d, 1e4);
    let (_, got) = run::<true>(&case, None);
    for (i, f) in [2f64.powf(448.0), 2f64.powf(224.0)].into_iter().enumerate() {
        let want = (f * 1e-150).powi(2);
        assert!(
            (got[i][i] - want).abs() <= 1e-9 * want,
            "slot {i}: {:e} {want:e}",
            got[i][i]
        );
    }
}

/// The scratch of a binding step is kept from one row to the next of the same
/// shape: a row allocates it once.
#[test]
fn a_binding_step_reuses_its_scratch() {
    let case = plain(vec![3.0; 2], rotated(&[10.0, 0.5]), 6.0, 4.0);
    let buffers = || {
        crate::scratch::lend(&KAL_DISC_WORK, |w| {
            (w.svd_a.as_ref().as_ptr(), w.svd_u.as_ref().as_ptr())
        })
    };
    run::<true>(&case, None);
    let first = buffers();
    for _ in 0..3 {
        run::<true>(&case, None);
        assert_eq!(buffers(), first);
    }
}

/// `f_i P_ij f_j`, bit for bit, for distinct factors and `f² P_ij` for one.
fn scaled(p: &Matrix, f: &[f64]) -> Matrix {
    let one = f.iter().all(|&x| x == f[0]);
    (0..f.len())
        .map(|i| {
            (0..f.len())
                .map(|j| {
                    if one {
                        p[i][j] * (f[0] * f[0])
                    } else {
                        p[i][j] * (f[i] * f[j])
                    }
                })
                .collect()
        })
        .collect()
}

/// Under the cap in every direction once forgotten, but not by the row sums
/// that would show it without a decomposition: the covariance is scaled entry
/// by entry.
#[test]
fn a_covariance_under_the_cap_in_every_direction_is_only_scaled() {
    let (d, cap) = (6.0_f64, 4.0);
    for half in [[3.0; 3], [3.0, 6.0, 12.0]] {
        let f: Vec<f64> = half.iter().map(|h| libm::exp2(d / (2.0 * h))).collect();
        // `F P F` with eigenvalues up to 0.9 of the cap: its row sums pass it.
        let mu = rotated(&[0.08, 0.2, 3.6]);
        let row_sum = mu
            .iter()
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0f64, f64::max);
        assert!(row_sum > cap, "{row_sum}");
        let p: Matrix = (0..3)
            .map(|i| (0..3).map(|j| mu[i][j] / (f[i] * f[j])).collect())
            .collect();
        let case = plain(half.to_vec(), p.clone(), d, cap);
        let (_, got) = run::<false>(&case, None);
        assert_eq!(flat(&got), flat(&scaled(&p, &f)), "{half:?}");
    }
}

/// Under the cap by the row sums, the covariance is scaled without a
/// decomposition: the scratch keeps the values it held.
#[test]
fn row_sums_under_the_cap_need_no_decomposition() {
    let held = || crate::scratch::lend(&KAL_DISC_WORK, |w| w.evals.clone());
    for half in [[3.0, 3.0, 3.0], [3.0, 6.0, 12.0]] {
        let f: Vec<f64> = half.iter().map(|h| libm::exp2(6.0 / (2.0 * h))).collect();
        let p = rotated(&[1.0, 1.1, 1.2]);
        let sums = (0..3)
            .map(|i| (0..3).map(|j| (f[i] * f[j] * p[i][j]).abs()).sum::<f64>())
            .fold(0.0f64, f64::max);
        let case = plain(half.to_vec(), p.clone(), 6.0, sums * (1.0 + 1e-6));
        crate::scratch::lend(&KAL_DISC_WORK, |w| w.evals = vec![-7.0]);
        let (_, got) = run::<false>(&case, None);
        assert_eq!(held(), [-7.0], "{half:?}");
        assert_eq!(flat(&got), flat(&scaled(&p, &f)), "{half:?}");
    }
}

/// A bound that forgets two variances by `f = 2` and `sqrt(2)` reads their
/// product: a variance of 12 once forgotten is cut to the cap of 10.
#[test]
fn the_row_sum_bound_is_the_forgotten_variance() {
    for half in [[3.0, 3.0], [3.0, 6.0]] {
        let case = plain(half.to_vec(), diagonal(&[3.0, 1e-20]), 6.0, 10.0);
        let (_, got) = run::<false>(&case, None);
        assert!((got[0][0] - 10.0).abs() <= 1e-12, "{half:?}: {}", got[0][0]);
    }
}

/// An eigenvalue negative by more than rounding, under a positive diagonal,
/// sends the covariance to the slot-by-slot rule; one negative by rounding is
/// taken as 0.
#[test]
fn a_negative_eigenvalue_past_rounding_forgets_slot_by_slot() {
    // Eigenvalues 3 and -1.
    let p = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    let mut case = plain(vec![2.0, 4.0], p.clone(), 2.0, f64::INFINITY);
    let s = [2f64.powf(0.5), 2f64.powf(0.25)];
    for i in 0..2 {
        for j in 0..2 {
            case.want[i][j] = p[i][j] * s[i] * s[j];
        }
    }
    case.uniform = Some(false);
    check::<false>(&case, "indefinite");
    // Eigenvalues 1e6 and -1e-6: rounding, so the capped congruence, the
    // negative direction dropped.
    let p = rotated(&[1e6, -1e-6]);
    let case = plain(vec![3.0; 2], p, 6.0, 2e6);
    let want = rotated(&[2e6, 0.0]);
    let (uniform, got) = run::<false>(&case, None);
    assert!(!uniform);
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (got[i][j] - want[i][j]).abs() <= 1e-8,
                "[{i}][{j}] {} {}",
                got[i][j],
                want[i][j]
            );
        }
    }
}

/// The dense form's factor clamp leaves a tiny variance's whole factor of
/// `2^200` in place.
#[test]
fn a_tiny_variance_forgets_by_its_whole_factor_on_the_covariance() {
    let case = plain(vec![1.0, 2.0], diagonal(&[1e-300, 1e-300]), 400.0, 1e4);
    let (_, got) = run::<false>(&case, None);
    for (i, f) in [2f64.powf(200.0), 2f64.powf(100.0)].into_iter().enumerate() {
        let want = f * f * 1e-300;
        assert!(
            (got[i][i] - want).abs() <= 1e-9 * want,
            "slot {i}: {:e} {want:e}",
            got[i][i]
        );
    }
}

/// With the cap below what a tiny variance forgets to, it is cut to the cap:
/// the clamp leaves both factors whole. The other variance, 1e-40 of it, is
/// held to the decomposition's own error.
#[test]
fn a_tiny_variance_past_a_tiny_cap_is_cut_to_it() {
    let case = plain(vec![1.0, 2.0], diagonal(&[1e-300, 1e-300]), 400.0, 1e-200);
    let (_, got) = run::<false>(&case, None);
    assert!((got[0][0] - 1e-200).abs() <= 1e-209, "{:e}", got[0][0]);
    assert!(got[1][1] <= 1e-215, "{:e}", got[1][1]);
}

/// An eigenvalue negative by more than rounding, under a cap the row sums
/// cannot rule out, sends the covariance to the slot-by-slot rule; one
/// negative by rounding, under distinct half-lives, is taken as 0.
#[test]
fn a_negative_eigenvalue_under_distinct_half_lives() {
    let p = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    let case = plain(vec![2.0, 4.0], p.clone(), 2.0, 4.0);
    let s = [2f64.powf(0.5), 2f64.powf(0.25)];
    let (_, got) = run::<false>(&case, None);
    for i in 0..2 {
        for j in 0..2 {
            let want = p[i][j] * s[i] * s[j];
            assert!(
                (got[i][j] - want).abs() <= 1e-9,
                "indefinite [{i}][{j}] {} {want}",
                got[i][j]
            );
        }
    }
    // `F P F = R diag(10, -1e-9) Rᵀ`, cap 5: `R diag(5, 0) Rᵀ`.
    let (d, half) = (6.0_f64, [3.0, 6.0]);
    let f: Vec<f64> = half.iter().map(|h| (d / (2.0 * h)).exp2()).collect();
    let mu = rotated(&[10.0, -1e-9]);
    let p: Matrix = (0..2)
        .map(|i| (0..2).map(|j| mu[i][j] / (f[i] * f[j])).collect())
        .collect();
    let case = plain(half.to_vec(), p, d, 5.0);
    let want = rotated(&[5.0, 0.0]);
    let (_, got) = run::<false>(&case, None);
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (got[i][j] - want[i][j]).abs() <= 1e-11,
                "rounding [{i}][{j}] {} {}",
                got[i][j],
                want[i][j]
            );
        }
    }
}

/// The covariance's scratch is kept from one row to the next of the same
/// shape, as the factor's is.
#[test]
fn a_binding_step_on_the_covariance_reuses_its_scratch() {
    let case = plain(vec![3.0; 2], rotated(&[10.0, 0.5]), 6.0, 4.0);
    let buffers = || {
        crate::scratch::lend(&KAL_DISC_WORK, |w| {
            (w.evd_a.as_ref().as_ptr(), w.evd_u.as_ref().as_ptr())
        })
    };
    run::<false>(&case, None);
    let first = buffers();
    for _ in 0..3 {
        run::<false>(&case, None);
        assert_eq!(buffers(), first);
    }
}

/// A gap so long that a factor is infinite: every direction is past the cap,
/// and the covariance returns to it, the zeros staying zeros.
#[test]
fn an_infinite_factor_fills_the_covariance_to_the_cap() {
    let case = plain(vec![1.0, 2.0], diagonal(&[1.0, 1.0]), 3000.0, 4.0);
    let (_, got) = run::<false>(&case, None);
    for i in 0..2 {
        for j in 0..2 {
            let want = if i == j { 4.0 } else { 0.0 };
            assert!(
                (got[i][j] - want).abs() <= 1e-11,
                "[{i}][{j}] {}",
                got[i][j]
            );
        }
    }
}

/// Variances of 1e200, as targets of 1e70 and more with an absolute noise
/// give them: a long gap fills every direction to the cap, whatever the size
/// of the clamp that keeps the product finite.
#[test]
fn huge_variances_are_filled_to_the_cap_over_a_long_gap() {
    let p = vec![vec![1e200, 0.5e200], vec![0.5e200, 1e200]];
    let case = plain(vec![1.0, 2.0], p, 800.0, 4e200);
    let (_, got) = run::<false>(&case, None);
    for i in 0..2 {
        for j in 0..2 {
            let want = if i == j { 4e200 } else { 0.0 };
            assert!(
                (got[i][j] - want).abs() <= 4e189,
                "[{i}][{j}] {:e}",
                got[i][j]
            );
        }
    }
    // The second slot's variance 1e60 times the first's: the clamp is set by
    // the largest, wherever it sits. The first direction is under the
    // decomposition's own error, so only the second slot and the
    // off-diagonal are held.
    let p = vec![vec![1e140, 0.5e170], vec![0.5e170, 1e200]];
    let case = plain(vec![1.0, 2.0], p, 800.0, 4e200);
    let (_, got) = run::<false>(&case, None);
    assert!((got[1][1] - 4e200).abs() <= 4e189, "{:e}", got[1][1]);
    assert!(got[0][1].abs() <= 4e189, "{:e}", got[0][1]);
}

/// A variance far under the cap after a gap past the clamp stays finite and
/// no greater than the cap, on the covariance and on its factor. (Its value
/// is not held here: it should be the cap.)
#[test]
fn a_tiny_variance_after_a_very_long_gap_stays_within_the_cap() {
    // At `d = 3000` the first factor is infinite; at the shorter gap both are
    // finite and past the clamp.
    for (what, factor, v, d) in [
        ("dense", false, 1e-150, 3000.0),
        ("dense", false, 1e-150, 1000.0),
        ("factor", true, 1e-300, 3000.0),
        ("factor", true, 1e-300, 2000.0),
    ] {
        let case = plain(vec![1.0, 2.0], diagonal(&[v, v]), d, 4.0);
        let (_, got) = if factor {
            run::<true>(&case, None)
        } else {
            run::<false>(&case, None)
        };
        for row in &got {
            for &x in row {
                assert!(
                    x.is_finite() && x.abs() <= 4.0 * (1.0 + 1e-12),
                    "{what} {got:?}"
                );
            }
        }
    }
}
