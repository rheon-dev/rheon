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
    fn pick(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize % n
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
    let (mut diag, mut scale, mut g, mut v) =
        (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
    let uniform = kalman.apply_discount_eigen::<FACTOR>(
        &mut buf,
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
    );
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
