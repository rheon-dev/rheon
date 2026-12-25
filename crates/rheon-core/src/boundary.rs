//! The critical value of Wied & Galeano's sequential detector
//! (`corrchange(kind = "sequential")`, docs/PLAN.md task 114).
//!
//! Wied & Galeano (2013; SFB 823 Discussion Paper 12/2012, Eq. 7) show that
//! under the null their detector crosses the boundary `c·w(k/m)` with
//! limiting probability
//!
//! ```text
//! P( (T/(1+T))^{1/2−γ} · Z_γ > c ),   Z_γ = sup_{0<s≤1} |W(s)| / s^γ,
//! ```
//!
//! `W` a standard Brownian motion and `0 ≤ γ < 1/2`, so `c(α) = (T/(1+T))^
//! {1/2−γ}·q_γ(1 − α)` with `q_γ` the quantile function of `Z_γ`. This
//! module computes `q_γ`.
//!
//! # γ = 0: a series
//!
//! `Z_0` is the supremum of `|W|` on `[0, 1]`, whose law is the series
//! (Feller 1951; Borodin & Salminen, 1.1.4)
//!
//! ```text
//! P(Z_0 ≤ x) = (4/π) Σ_{k≥0} (−1)^k/(2k+1) · exp(−(2k+1)²π²/(8x²)),
//! ```
//!
//! 0.95 at `x = 2.2414`, so at `T = 1` the 5 % value is `√½·2.2414 = 1.5849`.
//!
//! # γ > 0: a diffusion with an absorbing boundary
//!
//! There is no series; W&G simulate 10,000 paths on a grid of 10,000
//! points (their Table 1). Here the law is solved instead. With `t = −ln s`,
//! `U(t) = e^{t/2}·W(e^{−t})` is a stationary Ornstein–Uhlenbeck process,
//! `dU = −U/2 dt + dB` with `U(0) = W(1) ~ N(0, 1)` (its covariance is
//! `e^{−|t−t'|/2}`), and `|W(s)|/s^γ = e^{−βt}|U(t)|` with `β = 1/2 − γ`. So
//! `Z_γ ≤ c` exactly when `|U(t)| ≤ c·e^{βt}` for every `t ≥ 0`: an OU path
//! inside a widening corridor. In `y = U/(c·e^{βt})` the corridor is `[−1, 1]`
//! and the density `q(t, y)` of the paths still inside it solves
//!
//! ```text
//! q_t = ∂_y[ D(t)·q_y + κ·y·q ],   D(t) = e^{−2βt}/(2c²),   κ = 1 − γ,
//! q(t, ±1) = 0,                    q(0, y) = c·φ(c·y),
//! ```
//!
//! and `P(Z_γ ≤ c)` is the mass left as `t → ∞`. `D` shrinks and the drift
//! gathers the mass towards 0, so it settles: the solve stops once the
//! spread the two balance at, `√(D/κ)`, is under 1/8 of the corridor, and
//! four relaxation times `1/κ` after that. The absorption is continuous,
//! where a simulation on a grid misses the crossings between its points and
//! so reads `Z_γ` low. That is why these values sit above W&G's Table 1 in
//! 11 of its 12 cells, and within 0.03 of it in all; the twelfth is below
//! by 0.015, in a row of theirs that is off the exact `T`-scaling by 0.027,
//! the scatter of their 10,000 paths.
//!
//! The space grid has 400 cells, with Scharfetter–Gummel fluxes, which stay
//! stable and positive whatever the ratio of drift to diffusion; time runs
//! by Crank–Nicolson in steps of 0.002 after four implicit Euler quarter
//! steps, which damp the jump between the initial density and the boundary.
//! At `γ = 0` the solve matches the series to 3e-6 at every `x` the tests
//! read, and halving both steps moves it by a quarter of that.
//!
//! The quantile is found by regula falsi (Illinois) on the solve, bracketed
//! from `Z_γ ≥ Z_0`, and kept per `(α, γ)` for the life of the process, so a
//! bank of many groups computes it once. The arithmetic calls `exp`, whose
//! last bits differ between platforms' libms, so the value may differ in its
//! last bits too; it is recomputed when a state loads, never stored (docs
//! "No libm in the state").
//!
//! **Math library.** Mixture-boundary critical-value inversion and Chebyshev
//! evaluation call `libm::{cos, erfc, exp, log}` because the resulting
//! critical threshold decides a discrete sequential alarm.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// `P(sup_{0≤s≤1} |W(s)| ≤ x)`, the series above.
pub fn sup_abs_bm_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let a = std::f64::consts::PI * std::f64::consts::PI / (8.0 * x * x);
    let mut sum = 0.0;
    for k in 0..400u32 {
        let n = f64::from(2 * k + 1);
        let term = (-(n * n) * a).exp() / n;
        sum += if k % 2 == 0 { term } else { -term };
        if term < 1e-18 {
            break;
        }
    }
    (4.0 / std::f64::consts::PI * sum).clamp(0.0, 1.0)
}

/// The `p` quantile of `sup_{0≤s≤1} |W(s)|`, by bisection on the series.
pub fn sup_abs_bm_quantile(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let (mut lo, mut hi) = (0.0f64, 20.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if sup_abs_bm_cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// `B(z) = z/(e^z − 1)`, the Bernoulli function of the Scharfetter–Gummel
/// flux, with its limit 1 at 0.
fn bernoulli(z: f64) -> f64 {
    if z.abs() < 1e-8 {
        1.0 - 0.5 * z
    } else {
        z / z.exp_m1()
    }
}

/// The smallest tail `1 − p` whose quantile `corrchange(kind =
/// "sequential")` reads off the solve: below it the solve's quantile at
/// `γ = 0` is off the series by more than the 0.03 Wied & Galeano's own
/// Table 1 is good to (9.0e-2 at 2e-11 against 1.9e-2 here, measured with
/// the search as it runs; docs/PLAN.md task 195). The solve's absolute
/// error and the search's stopping tolerance, `|P − p| < 1e-11`, are each
/// a large share of a tail that small.
pub const MIN_SEQUENTIAL_TAIL: f64 = 5e-11;

/// Cells of the space grid and the Crank–Nicolson step (see the module docs).
const CELLS: usize = 400;
const DT: f64 = 2e-3;

/// `P(Z_γ ≤ c)`, `Z_γ = sup_{0<s≤1} |W(s)|/s^γ`, by the absorbed diffusion
/// of the module docs. `0 ≤ γ < 1/2`.
pub fn boundary_cdf(c: f64, gamma: f64) -> f64 {
    if c.is_nan() || !(0.0..0.5).contains(&gamma) {
        return f64::NAN;
    }
    if c <= 0.0 {
        return 0.0;
    }
    let (beta, kappa) = (0.5 - gamma, 1.0 - gamma);
    let m = CELLS;
    let h = 2.0 / m as f64;
    // Interior nodes y_1 .. y_{m-1}; the ends are the absorbing boundary.
    let n = m - 1;
    let mut q: Vec<f64> = (1..m)
        .map(|i| {
            let y = -1.0 + h * i as f64;
            c * (-0.5 * (c * y) * (c * y)).exp() / (2.0 * std::f64::consts::PI).sqrt()
        })
        .collect();
    // Face j sits between nodes j and j+1, at y = −1 + h(j + 1/2).
    let faces: Vec<f64> = (0..m).map(|j| -1.0 + h * (j as f64 + 0.5)).collect();
    let (mut a, mut b) = (vec![0.0; m], vec![0.0; m]);
    let (mut lo, mut di, mut up) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut rhs = vec![0.0; n];
    let mut cp = vec![0.0; n];
    let spread = (1.0 / (2.0 * c * c * kappa)).sqrt();
    let t_end = (8.0 * spread).ln().max(0.0) / beta + 4.0 / kappa;

    let mut step = |q: &mut Vec<f64>, t: f64, dt: f64, theta: f64| {
        // The operator at the stage time t + θ·dt.
        let d = (-2.0 * beta * (t + theta * dt)).exp() / (2.0 * c * c);
        for j in 0..m {
            let p = -kappa * faces[j] * h / d;
            a[j] = d / h * bernoulli(-p);
            b[j] = d / h * bernoulli(p);
        }
        // Row i (node i + 1): q_{i-1} at a_{i}/h, q_i at −(a_{i+1} + b_{i})/h,
        // q_{i+1} at b_{i+1}/h, faces indexed as above.
        for i in 0..n {
            lo[i] = a[i] / h;
            di[i] = -(a[i + 1] + b[i]) / h;
            up[i] = b[i + 1] / h;
        }
        for i in 0..n {
            let mut aq = di[i] * q[i];
            if i > 0 {
                aq += lo[i] * q[i - 1];
            }
            if i + 1 < n {
                aq += up[i] * q[i + 1];
            }
            rhs[i] = q[i] + (1.0 - theta) * dt * aq;
        }
        // (I − θ·dt·A) q' = rhs, by the Thomas algorithm.
        let (sub, main, sup) = (
            |i: usize| -theta * dt * lo[i],
            |i: usize| 1.0 - theta * dt * di[i],
            |i: usize| -theta * dt * up[i],
        );
        let mut denom = main(0);
        cp[0] = sup(0) / denom;
        q[0] = rhs[0] / denom;
        for i in 1..n {
            denom = main(i) - sub(i) * cp[i - 1];
            cp[i] = sup(i) / denom;
            q[i] = (rhs[i] - sub(i) * q[i - 1]) / denom;
        }
        for i in (0..n - 1).rev() {
            q[i] -= cp[i] * q[i + 1];
        }
    };

    let mut t = 0.0;
    for _ in 0..4 {
        step(&mut q, t, 0.25 * DT, 1.0);
        t += 0.25 * DT;
    }
    while t < t_end {
        step(&mut q, t, DT, 0.5);
        t += DT;
    }
    (h * q.iter().sum::<f64>()).clamp(0.0, 1.0)
}

/// The `p` quantile of `Z_γ`: the series at `γ = 0`, the solve otherwise,
/// by Illinois regula falsi bracketed from `Z_γ ≥ Z_0`. `NaN` for `p`
/// outside `(0, 1)` or `γ` outside `[0, 1/2)`.
pub fn boundary_quantile(p: f64, gamma: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) || !(0.0..0.5).contains(&gamma) {
        return f64::NAN;
    }
    let q0 = sup_abs_bm_quantile(p);
    if gamma == 0.0 {
        return q0;
    }
    static CACHE: OnceLock<Mutex<HashMap<(u64, u64), f64>>> = OnceLock::new();
    let key = (p.to_bits(), gamma.to_bits());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&v) = cache.lock().expect("not poisoned").get(&key) {
        return v;
    }
    let mid = solved_quantile(p, gamma, q0);
    cache.lock().expect("not poisoned").insert(key, mid);
    mid
}

/// The `p` quantile of `Z_γ` read off the solve, by Illinois regula falsi
/// bracketed from `q0 ≤ q_γ(p)`, uncached. At `γ = 0` it is a second
/// computation of the series' quantile, which is how its error in a tail
/// is measured.
fn solved_quantile(p: f64, gamma: f64, q0: f64) -> f64 {
    let f = |c: f64| boundary_cdf(c, gamma) - p;
    let (mut lo, mut flo) = (q0, f(q0));
    let (mut hi, mut fhi) = (q0 + 1.0, f(q0 + 1.0));
    while fhi < 0.0 {
        (lo, flo) = (hi, fhi);
        hi += 2.0;
        fhi = f(hi);
    }
    let mut side = 0i8;
    let mut mid = hi;
    for _ in 0..100 {
        mid = (lo * fhi - hi * flo) / (fhi - flo);
        let fm = f(mid);
        if fm.abs() < 1e-11 || (hi - lo).abs() < 1e-9 {
            break;
        }
        if fm < 0.0 {
            (lo, flo) = (mid, fm);
            if side == -1 {
                fhi *= 0.5;
            }
            side = -1;
        } else {
            (hi, fhi) = (mid, fm);
            if side == 1 {
                flo *= 0.5;
            }
            side = 1;
        }
    }
    mid
}

/// `P(sup_{0≤s≤1} |W(s)| > x)`, the exact survival function of `Z_0`.
///
/// For `x > 0.8` this evaluates the reflection-principle tail series
/// `2 Σ_{k≥0} (−1)^k erfc((2k + 1)x / √2)`, avoiding cancellation down to
/// the far tail; for `x ≤ 0.8` it evaluates `1 − P(Z_0 ≤ x)` from the
/// Jacobi-theta series with `libm::exp`.
pub fn sup_abs_bm_sf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x <= 0.8 {
        let a = std::f64::consts::PI * std::f64::consts::PI / (8.0 * x * x);
        let mut sum = 0.0;
        for k in 0..400u32 {
            let n = f64::from(2 * k + 1);
            let term = libm::exp(-(n * n) * a) / n;
            sum += if k % 2 == 0 { term } else { -term };
            if term < 1e-18 {
                break;
            }
        }
        return (1.0 - (4.0 / std::f64::consts::PI * sum)).clamp(0.0, 1.0);
    }
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut sum = 0.0;
    for k in 0..200u32 {
        let n = f64::from(2 * k + 1);
        let term = libm::erfc(n * x * inv_sqrt2);
        if term == 0.0 {
            break;
        }
        sum += if k % 2 == 0 { term } else { -term };
        if term <= 0.25 * f64::EPSILON * sum.abs() {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// The exact upper-tail quantile solving `sup_abs_bm_sf(x) = alpha`,
/// accurate in far tails where `1 − alpha` loses precision.
fn sup_abs_bm_isf(alpha: f64) -> f64 {
    if !(alpha > 0.0 && alpha < 1.0) {
        return f64::NAN;
    }
    let (mut lo, mut hi) = if alpha >= 0.5 {
        (0.0, 2.0)
    } else {
        // `ln(α/4)`; a quarter of the two smallest doubles is 0, whose
        // logarithm would start the search at infinity for good.
        let quarter = 0.25 * alpha;
        let ln_quarter = if quarter > 0.0 {
            libm::log(quarter)
        } else {
            libm::log(alpha) - 2.0 * std::f64::consts::LN_2
        };
        let x0 = (-2.0 * ln_quarter).max(1.0).sqrt();
        let mut l = 0.5 * x0;
        let mut h = 1.5 * x0;
        while sup_abs_bm_sf(l) < alpha {
            h = l;
            l *= 0.5;
        }
        while sup_abs_bm_sf(h) > alpha {
            if !h.is_finite() {
                return f64::NAN;
            }
            l = h;
            h *= 2.0;
        }
        (l, h)
    };
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if sup_abs_bm_sf(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Number of terms in the Cohen–Villegas–Zagier acceleration of [`sup_t_sf`].
const CVZ_N: usize = 26;

/// Positive suffix-sum weights `w_k = Σ_{j=k+1}^N c_{N,j} / Σ_{j=0}^N c_{N,j}`
/// for Cohen–Villegas–Zagier (2000) Algorithm 1 acceleration of alternating
/// series `Σ_{k≥0} (−1)^k a_k`. Accumulating the positive `c_{N,j}` from the
/// top avoids subtracting small leading terms from `d ≈ 3.8e19` in `f64`.
const fn cvz_weights() -> [f64; CVZ_N] {
    let mut cj = [1.0f64; CVZ_N + 1];
    let mut k = 0usize;
    while k < CVZ_N {
        let nf = CVZ_N as f64;
        let kf = k as f64;
        cj[k + 1] = cj[k] * (nf + kf) * (nf - kf) / ((kf + 0.5) * (kf + 1.0));
        k += 1;
    }
    let mut suf = [0.0f64; CVZ_N];
    let mut acc = 0.0f64;
    let mut i = CVZ_N;
    while i > 0 {
        i -= 1;
        acc += cj[i + 1];
        suf[i] = acc;
    }
    let d = acc + cj[0];
    let mut w = [0.0f64; CVZ_N];
    let mut j = 0usize;
    while j < CVZ_N {
        w[j] = suf[j] / d;
        j += 1;
    }
    w
}

const CVZ_W: [f64; CVZ_N] = cvz_weights();

/// Exact survival function `P(sup_{0≤s≤1} |W(s)| / S_ν > c)` where
/// `S_ν² ~ χ²_ν / ν` is independent of `W`.
///
/// Integrating the reflection-principle tail series `4 Σ_{k≥0} (−1)^k
/// Φ(−(2k + 1)c·S_ν)` term-by-term over `S_ν` yields the exact alternating
/// Student-`t` tail series
///
/// ```text
/// P(sup_{0≤s≤1} |W(s)| / S_ν > c) = 4 Σ_{k≥0} (−1)^k P(T_ν > (2k + 1)c).
/// ```
///
/// Accelerated with 26-term positive-weight Cohen–Villegas–Zagier summation,
/// which exits after two terms in far tails where `P(T_ν > 3c) ≤ (ε/4)·P(T_ν > c)`
/// and matches the gamma–normal mixture integral to ~`1e-14` relative across
/// `ν ≥ 0.25`.
pub fn sup_t_sf(c: f64, nu: f64) -> f64 {
    if c.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if c <= 0.0 {
        return 1.0;
    }
    if c.is_infinite() {
        return 0.0;
    }
    if nu.is_infinite() {
        return sup_abs_bm_sf(c);
    }
    let mut sum = 0.0;
    for (k, &w) in CVZ_W.iter().enumerate() {
        let ak = crate::special::student_t_sf((2 * k + 1) as f64 * c, nu);
        if ak == 0.0 {
            break;
        }
        let term = w * ak;
        sum += if k % 2 == 0 { term } else { -term };
        if k >= 1 && ak <= 0.25 * f64::EPSILON * sum.abs() {
            break;
        }
    }
    (4.0 * sum).clamp(0.0, 1.0)
}

/// Exact critical value `c*` solving `sup_t_sf(c*, nu) = alpha` for finite
/// `nu > 0` and `alpha ∈ (0, 1)`. Expands the upper bracket cleanly across the
/// finite `f64` range and returns `NaN` when the root exceeds representable
/// precision rather than silently clamping.
fn mixture_crit_exact(nu: f64, alpha: f64, q0: f64) -> f64 {
    if !(nu > 0.0 && nu.is_finite() && alpha > 0.0 && alpha < 1.0 && q0 > 0.0 && q0.is_finite()) {
        return f64::NAN;
    }
    // Leave headroom for `(2*CVZ_N - 1) * c` to remain finite inside `sup_t_sf`.
    let max_c = f64::MAX / 64.0;
    let mut lo = q0;
    let mut flo = sup_t_sf(lo, nu);
    if !flo.is_finite() {
        return f64::NAN;
    }
    if flo == alpha {
        return lo;
    }
    while flo < alpha {
        lo *= 0.5;
        if lo == 0.0 {
            return f64::NAN;
        }
        flo = sup_t_sf(lo, nu);
        if !flo.is_finite() {
            return f64::NAN;
        }
    }
    let mut hi = (lo * 2.0).min(max_c);
    let mut fhi = sup_t_sf(hi, nu);
    if !fhi.is_finite() {
        return f64::NAN;
    }
    while fhi > alpha {
        if hi >= max_c {
            return f64::NAN;
        }
        lo = hi;
        flo = fhi;
        hi = if hi <= max_c * 0.5 { hi * 2.0 } else { max_c };
        fhi = sup_t_sf(hi, nu);
        if !fhi.is_finite() {
            return f64::NAN;
        }
    }
    if fhi == alpha {
        return hi;
    }
    let mut u_lo = libm::log(lo);
    let mut u_hi = libm::log(hi);
    let log_a = libm::log(alpha);
    let mut g_lo = libm::log(flo) - log_a;
    let mut g_hi = if fhi > 0.0 {
        libm::log(fhi) - log_a
    } else {
        f64::NEG_INFINITY
    };
    for _ in 0..100 {
        let span = u_hi - u_lo;
        if span <= 4.0 * f64::EPSILON * u_hi.abs().max(1.0) {
            break;
        }
        let u_mid = if g_hi.is_finite() && g_lo > g_hi {
            let u_sec = u_lo + span * (g_lo / (g_lo - g_hi));
            let margin = 0.1 * span;
            if u_sec > u_lo + margin && u_sec < u_hi - margin {
                u_sec
            } else {
                0.5 * (u_lo + u_hi)
            }
        } else {
            0.5 * (u_lo + u_hi)
        };
        if u_mid == u_lo || u_mid == u_hi {
            break;
        }
        let fm = sup_t_sf(libm::exp(u_mid), nu);
        if !fm.is_finite() {
            return f64::NAN;
        }
        if fm > alpha {
            u_lo = u_mid;
            g_lo = libm::log(fm) - log_a;
        } else if fm < alpha {
            u_hi = u_mid;
            g_hi = if fm > 0.0 {
                libm::log(fm) - log_a
            } else {
                f64::NEG_INFINITY
            };
        } else {
            return libm::exp(u_mid);
        }
    }
    libm::exp(0.5 * (u_lo + u_hi))
}

/// Chebyshev order per panel of [`SupInflationCurve`].
const CHEB_N: usize = 18;

/// Fit an `N`-term Chebyshev approximation of `f` on `[a, b]`. Returns `None`
/// if any node evaluates non-finite (e.g. an extreme tail where small `ν`
/// overflows `f64`), in which case evaluation falls back to exact inversion.
fn fit_cheb(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Option<[f64; CHEB_N]> {
    let mut vals = [0.0f64; CHEB_N];
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let pi_over_n = std::f64::consts::PI / CHEB_N as f64;
    for (j, slot) in vals.iter_mut().enumerate() {
        let theta = (j as f64 + 0.5) * pi_over_n;
        let x = mid + half * libm::cos(theta);
        let v = f(x);
        if !v.is_finite() {
            return None;
        }
        *slot = v;
    }
    let mut coeffs = [0.0f64; CHEB_N];
    let scale = 2.0 / CHEB_N as f64;
    for (k, c) in coeffs.iter_mut().enumerate() {
        let mut s = 0.0;
        for (j, &v) in vals.iter().enumerate() {
            let theta = (j as f64 + 0.5) * pi_over_n;
            s += v * libm::cos(k as f64 * theta);
        }
        *c = scale * s;
    }
    Some(coeffs)
}

/// Evaluate a Chebyshev expansion on `[a, b]` by Clenshaw recurrence.
#[inline]
fn eval_cheb(coeffs: &[f64; CHEB_N], a: f64, b: f64, x: f64) -> f64 {
    let t = (2.0 * x - (a + b)) / (b - a);
    let (mut b1, mut b2) = (0.0, 0.0);
    for k in (1..CHEB_N).rev() {
        let b0 = 2.0 * t * b1 - b2 + coeffs[k];
        b2 = b1;
        b1 = b0;
    }
    t * b1 - b2 + 0.5 * coeffs[0]
}

/// Cached 5-panel Chebyshev approximation of `ν ↦ ln(sup_inflation(ν, α))`
/// for one tail level `α`.
///
/// Four factor-of-4 panels in `ln ν` cover `[0.5, 2, 8, 32, 128]` and a fifth
/// panel in `1/ν` covers `[128, ∞)`, giving ~`1e-13` relative accuracy across
/// `α ∈ [1e-10, 0.9]` with zero locking or heap allocation per evaluation.
/// Degrees of freedom below `0.5` (or any panel whose nodes overflow) fall
/// back directly to [`mixture_crit_exact`].
#[derive(Debug)]
pub(crate) struct SupInflationCurve {
    alpha: f64,
    q0: f64,
    log_panels: [Option<[f64; CHEB_N]>; 4],
    top_panel: Option<[f64; CHEB_N]>,
}

impl PartialEq for SupInflationCurve {
    fn eq(&self, other: &Self) -> bool {
        self.alpha.to_bits() == other.alpha.to_bits()
    }
}

impl SupInflationCurve {
    const LN2: f64 = std::f64::consts::LN_2;
    const LOG_EDGES: [f64; 5] = [
        -Self::LN2,
        Self::LN2,
        3.0 * Self::LN2,
        5.0 * Self::LN2,
        7.0 * Self::LN2,
    ];
    const U_TOP: f64 = 1.0 / 128.0;

    fn build(alpha: f64) -> Option<Self> {
        if !(alpha > 0.0 && alpha < 1.0) {
            return None;
        }
        let q0 = sup_abs_bm_isf(alpha);
        if !(q0 > 0.0 && q0.is_finite()) {
            return None;
        }
        let log_infl = |nu: f64| {
            let c = mixture_crit_exact(nu, alpha, q0);
            if c.is_finite() && c > 0.0 {
                libm::log(c / q0)
            } else {
                f64::NAN
            }
        };
        let log_panels = std::array::from_fn(|i| {
            fit_cheb(
                |ln_nu| log_infl(libm::exp(ln_nu)),
                Self::LOG_EDGES[i],
                Self::LOG_EDGES[i + 1],
            )
        });
        let top_panel = fit_cheb(
            |u| if u == 0.0 { 0.0 } else { log_infl(1.0 / u) },
            0.0,
            Self::U_TOP,
        );
        Some(Self {
            alpha,
            q0,
            log_panels,
            top_panel,
        })
    }

    /// Evaluate `sup_inflation(nu, self.alpha)` without locking or allocating.
    #[inline]
    pub(crate) fn eval(&self, nu: f64) -> f64 {
        if nu.is_nan() || nu <= 0.0 {
            return f64::NAN;
        }
        if nu.is_infinite() {
            return 1.0;
        }
        if nu >= 128.0 {
            if let Some(coeffs) = &self.top_panel {
                return libm::exp(eval_cheb(coeffs, 0.0, Self::U_TOP, 1.0 / nu));
            }
        } else if nu >= 0.5 {
            let idx = if nu >= 32.0 {
                3
            } else if nu >= 8.0 {
                2
            } else if nu >= 2.0 {
                1
            } else {
                0
            };
            if let Some(coeffs) = &self.log_panels[idx] {
                let ln_nu = libm::log(nu);
                return libm::exp(eval_cheb(
                    coeffs,
                    Self::LOG_EDGES[idx],
                    Self::LOG_EDGES[idx + 1],
                    ln_nu,
                ));
            }
        }
        let c = mixture_crit_exact(nu, self.alpha, self.q0);
        if c.is_finite() { c / self.q0 } else { f64::NAN }
    }
}

/// Process-cached [`SupInflationCurve`] for tail level `alpha`, or `None` if
/// `alpha` is outside `(0, 1)`.
pub(crate) fn sup_inflation_curve(alpha: f64) -> Option<Arc<SupInflationCurve>> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return None;
    }
    type Curves = HashMap<u64, Arc<SupInflationCurve>>;
    static CACHE: OnceLock<Mutex<Curves>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = alpha.to_bits();
    if let Some(curve) = cache.lock().expect("not poisoned").get(&key).cloned() {
        return Some(curve);
    }
    let curve = Arc::new(SupInflationCurve::build(alpha)?);
    let mut guard = cache.lock().expect("not poisoned");
    Some(Arc::clone(guard.entry(key).or_insert(curve)))
}

/// The critical value of `sup|W|` at level `alpha` when the statistic's
/// scale is an estimate with `nu` degrees of freedom, over the plain
/// quantile: `c*(ν)/q(1 − α)`, `c*` solving
/// `E_s[P(sup|W| > c·s)] = 4 Σ_{k≥0} (−1)^k P(T_ν > (2k + 1)c) = α` over
/// `s² ~ Γ(ν/2, 2/ν)`, Student's argument for a sup law (the plain value
/// reads the scale as known).
///
/// Returns `1.0` at `ν = +∞` for valid `α ∈ (0, 1)`, and `NaN` when `α` is
/// outside `(0, 1)`, `ν` is non-positive or `NaN`, or `c*` overflows the
/// finite `f64` range. Cached per `α` via a 5-panel Chebyshev curve for the
/// life of the process and recomputed on load, never stored.
pub fn sup_inflation(nu: f64, alpha: f64) -> f64 {
    let Some(curve) = sup_inflation_curve(alpha) else {
        return f64::NAN;
    };
    curve.eval(nu)
}

/// Wied & Galeano's critical value at level `alpha` for the boundary
/// exponent `gamma` and a monitoring period `ratio` times the history
/// (their `T`): `(T/(1+T))^{1/2−γ}·q_γ(1 − α)`, their Eq. 7.
pub fn sequential_crit(alpha: f64, gamma: f64, ratio: f64) -> f64 {
    if !(ratio > 0.0 && ratio.is_finite()) {
        return f64::NAN;
    }
    (ratio / (1.0 + ratio)).powf(0.5 - gamma) * boundary_quantile(1.0 - alpha, gamma)
}

#[cfg(test)]
mod far_tail_tests;
#[cfg(test)]
mod tests {
    use super::*;

    /// The series is a distribution function, and its 95 % point is the
    /// tabulated 2.2414.
    #[test]
    fn the_series_is_the_law_of_the_supremum() {
        assert_eq!(sup_abs_bm_cdf(0.0), 0.0);
        // 1 to rounding, which is libm's (docs/PLAN.md task 273): 34 terms
        // `e^{−n²a}/n` summing to 1.68 in magnitude, each `k + ½` ulps off
        // through `exp` and its division, 33 additions of partial sums
        // under 1 (each ¼ ulp of 1), and `4/π` with its product: at most
        // `1.27·((k + ½)·1.68 + 8.25) + 1` ulps of 1: 17 for a libm 2 ulps
        // off, 18.95 for Windows' `ucrtbase`, whose `expm1` was measured up
        // to 3 ulps off (the `k` the oracle tests' `LIBM` allows), so held
        // at 19. Apple's reads 1 exactly, and at most 1 − 2⁻⁵² moved by up
        // to 2 ulps, where `== 1.0` failed.
        let tail = 1.0 - sup_abs_bm_cdf(12.0);
        assert!((0.0..=19.0 * f64::EPSILON).contains(&tail), "{tail:e}");
        for x in [0.5, 1.0, 1.5, 2.0, 3.0] {
            assert!(sup_abs_bm_cdf(x) < sup_abs_bm_cdf(x + 0.05), "{x}");
        }
        assert!((sup_abs_bm_quantile(0.95) - 2.2414).abs() < 1e-4);
        assert!(sup_abs_bm_quantile(0.0).is_nan() && sup_abs_bm_quantile(1.0).is_nan());
    }

    /// At `γ = 0` the absorbed diffusion is the supremum of `|W|`, whose law
    /// the series gives exactly: the solve reproduces it to 3e-6.
    #[test]
    fn the_solve_at_gamma_zero_is_the_series() {
        for x in [0.8, 1.5, 2.0, 2.2414, 3.0, 4.0] {
            let (got, want) = (boundary_cdf(x, 0.0), sup_abs_bm_cdf(x));
            assert!((got - want).abs() < 3e-6, "x = {x}: {got} against {want}");
        }
    }

    /// `Z_γ ≥ Z_0`, and the more so the larger `γ`: at every `c` the law is
    /// ordered.
    #[test]
    #[ignore = "extended: a grid of gammas, each a solve (3.1 s)"]
    fn a_larger_gamma_is_a_larger_supremum() {
        for c in [1.5, 2.5, 3.5] {
            let (z0, z25, z45) = (
                boundary_cdf(c, 0.0),
                boundary_cdf(c, 0.25),
                boundary_cdf(c, 0.45),
            );
            assert!(z0 > z25 && z25 > z45, "c = {c}: {z0} {z25} {z45}");
        }
    }

    /// `γ` outside `[0, 1/2)` has no law: NaN, not a solve.
    #[test]
    fn a_gamma_outside_its_range_is_nan() {
        assert!(boundary_cdf(2.0, 0.5).is_nan() && boundary_cdf(2.0, -0.1).is_nan());
    }

    /// Wied & Galeano's Table 1, the 5 % critical values for `γ = 0, 0.25,
    /// 0.45` and `T = 0.5, 1, 2, 4`, simulated on a grid of 10,000 points
    /// from 10,000 paths. Theirs sit below these in 11 cells of 12, by up to
    /// 0.03: a grid reads the supremum low. The twelfth (`γ = 0.25`, `T =
    /// 2`) is above by 0.015, in a row of theirs off the exact `T`-scaling by
    /// 0.027, the spread 10,000 paths leave.
    #[test]
    #[ignore = "extended: a paper's table, solved cell by cell (8.9 s)"]
    fn the_critical_values_are_wied_and_galeanos_table_1() {
        let table = [
            (0.0, [1.2870, 1.5578, 1.8158, 1.9980]),
            (0.25, [1.8001, 1.9924, 2.1684, 2.2467]),
            (0.45, [2.6282, 2.6844, 2.7215, 2.7660]),
        ];
        // The module doc's claim, cell by cell: above theirs in 11 cells,
        // below in the twelfth by 0.015, and within 0.03 in all. A bound on
        // `|ours - theirs|` alone held none of it: every cell 0.03 below
        // passed (review 2026-10-06, CD15).
        let mut above = 0;
        for (gamma, row) in table {
            for (ratio, theirs) in [0.5, 1.0, 2.0, 4.0].into_iter().zip(row) {
                let ours = sequential_crit(0.05, gamma, ratio);
                let diff = ours - theirs;
                assert!(
                    diff.abs() <= 0.03,
                    "γ = {gamma}, T = {ratio}: {ours} against {theirs}"
                );
                if gamma == 0.25 && ratio == 2.0 {
                    assert!(
                        (diff + 0.015).abs() < 5e-4,
                        "the twelfth cell is below theirs by 0.015: {ours} against {theirs}"
                    );
                } else {
                    assert!(
                        diff > 0.0,
                        "γ = {gamma}, T = {ratio}: {ours} is not above {theirs}"
                    );
                    above += 1;
                }
            }
        }
        assert_eq!(above, 11);
        // The γ = 0 row in closed form: √(T/(1+T))·2.2414.
        assert!((sequential_crit(0.05, 0.0, 1.0) - 0.5f64.sqrt() * 2.24140).abs() < 1e-4);
    }

    /// The quantile is the solve's inverse, and a second call is the cached
    /// value, bit for bit.
    #[test]
    #[ignore = "extended: a grid of quantiles, each a solve (2.8 s)"]
    fn the_quantile_inverts_the_solve() {
        let q = boundary_quantile(0.9, 0.3);
        assert!((boundary_cdf(q, 0.3) - 0.9).abs() < 1e-8, "{q}");
        assert_eq!(boundary_quantile(0.9, 0.3).to_bits(), q.to_bits());
        assert!(boundary_quantile(0.9, 0.5).is_nan() && boundary_quantile(1.0, 0.2).is_nan());
        assert!(sequential_crit(0.05, 0.2, 0.0).is_nan());
    }

    /// Task 158: the quantile meets its own stopping tolerance, `|P(Z_γ ≤ q)
    /// − p| < 1e-11`, in a tail too: at `p = 1e-4`, where the solve's slope
    /// is small and a plain regula falsi stalls on one end of its bracket,
    /// and at `p = 0.2`. Illinois's halving of the stale end is what keeps
    /// both bracket ends moving.
    #[test]
    #[ignore = "extended: a grid of tail quantiles, each a solve (5.4 s)"]
    fn the_quantile_meets_its_tolerance_in_a_tail() {
        for p in [1e-4, 0.2] {
            let q = boundary_quantile(p, 0.05);
            let got = boundary_cdf(q, 0.05);
            assert!((got - p).abs() < 1e-11, "p = {p}: P(Z ≤ {q}) = {got}");
        }
    }

    /// The solve's quantile at `γ = 0`, against the series, is within the
    /// 0.03 Wied & Galeano's own table is good to down to the tail
    /// [`MIN_SEQUENTIAL_TAIL`], and not at the next tail below it on a grid
    /// of 1, 2 and 5 per decade (docs/PLAN.md task 195). The search starts
    /// below the answer, as it does at `γ > 0`, where its bracket starts at
    /// the `γ = 0` quantile: started on the answer itself it stops on its
    /// first step and reads exact. Measured 2026-10-07: 1.6e-5 at 0.05,
    /// 7.2e-4 at 1e-9, 6.1e-3 at 1e-10, 1.9e-2 at 5e-11, 9.0e-2 at 2e-11 and
    /// 0.29 from 1e-11 down, where `|P − p| < 1e-11` stops it anywhere in a
    /// tail that small.
    #[test]
    #[ignore = "extended: a grid down to the floor, each a solve (2.9 s)"]
    fn the_solve_is_within_the_papers_tolerance_down_to_the_floor() {
        let error = |tail: f64| {
            let p = 1.0 - tail;
            let series = sup_abs_bm_quantile(p);
            (solved_quantile(p, 0.0, series - 0.7) - series).abs()
        };
        for tail in [0.05, MIN_SEQUENTIAL_TAIL] {
            let e = error(tail);
            assert!(e < 0.03, "tail {tail:e}: {e}");
        }
        let below = error(0.4 * MIN_SEQUENTIAL_TAIL);
        assert!(below > 0.03, "the next tail down: {below}");
    }

    /// Task 158: the Bernoulli function `B(z) = z/(e^z − 1)` near 0 is its
    /// Taylor series `1 − z/2 + z²/12 − z⁴/720`, and at 0 its limit, 1.
    #[test]
    fn the_bernoulli_function_is_its_series_near_zero() {
        assert_eq!(bernoulli(0.0), 1.0);
        for z in [1e-300f64, 1e-12, 3e-9, 2e-8, 1e-6, 1e-4] {
            for z in [z, -z] {
                let series = 1.0 - z / 2.0 + z * z / 12.0 - z.powi(4) / 720.0;
                let got = bernoulli(z);
                // `(k + 2)·2⁻⁵²` for a libm `k` ulps off (docs/PLAN.md task
                // 273): `exp_m1`'s `k` ulps pass through `z / e^z − 1` as `k`
                // ulps of the quotient, which rounds once more (½), and the
                // series' own roundings come to 1½ ulps of 1 (its next term
                // is below 1e-28). Held at 6, a libm up to 4 ulps off:
                // measured 1 with Apple's, 2 with Apple's moved by up to 2
                // ulps, where 4e-16, the bound before (1.8), failed.
                assert!(
                    (got - series).abs() <= 6.0 * f64::EPSILON,
                    "z = {z:e}: {got} against {series}, {:e} of 2^-52",
                    (got - series).abs() / f64::EPSILON
                );
            }
        }
        // And away from 0 the formula itself.
        for z in [-3.0f64, 0.5, 20.0] {
            assert!((bernoulli(z) - z / z.exp_m1()).abs() <= 1e-15 * bernoulli(z));
        }
    }

    /// `P(Z_γ ≤ c)` computed a second way, from the definition rather than
    /// the diffusion: `W` observed at `s_k = e^{−k·dt}`, going back from
    /// `s = 1`, where `V_k = W(s_k)/√s_k` is the Gaussian AR(1) `V_{k+1} =
    /// ρV_k + σε` with `ρ = e^{−dt/2}`, `σ² = 1 − e^{−dt}` (the Brownian
    /// bridge from 0 to `W(s_k)`, rescaled) and `V_0 = W(1) ~ N(0, 1)`. The
    /// path stays under `c·s^γ` when `|V_k| ≤ c·e^{βk·dt}`, `β = 1/2 − γ`, at
    /// every `k`, and between two observations it does so with the
    /// Brownian-bridge chance of not crossing a straight boundary, `1 −
    /// exp(−2(b − x)(b' − y)/dt)` on each side. The mass is carried on a grid
    /// over `|V| ≤ reach` until the corridor reaches `reach`, past which
    /// nothing crosses to the precision read here.
    fn bridged_cdf(c: f64, gamma: f64) -> f64 {
        let (dt, reach, cells) = (0.02f64, 6.0f64, 450usize);
        let beta = 0.5 - gamma;
        let rho = (-0.5 * dt).exp();
        let sigma = (-(-dt).exp_m1()).sqrt();
        let steps = ((reach / c).ln() / beta / dt).ceil() as usize;
        let h = 2.0 * reach / cells as f64;
        let v: Vec<f64> = (0..cells).map(|i| -reach + h * (i as f64 + 0.5)).collect();
        let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let mut mass: Vec<f64> = v
            .iter()
            .map(|&x| if x.abs() < c { phi(x) * h } else { 0.0 })
            .collect();
        // The transition from each cell, over the cells within 7σ of `ρx`.
        let band = (7.0 * sigma / h).ceil() as usize;
        let width = 2 * band + 1;
        let (mut first, mut kernel) = (vec![0usize; cells], vec![0.0; cells * width]);
        for i in 0..cells {
            let centre = ((rho * v[i] + reach) / h).floor() as usize;
            let lo = centre.saturating_sub(band).min(cells - width);
            first[i] = lo;
            for o in 0..width {
                kernel[i * width + o] = phi((v[lo + o] - rho * v[i]) / sigma) * h / sigma;
            }
        }
        // Where the bridge factor differs from 1 by more than `e^{−20}`.
        let near = (10.0 * dt).sqrt();
        let mut next = vec![0.0; cells];
        for k in 0..steps {
            let b0 = c * (beta * k as f64 * dt).exp();
            let b1 = c * (beta * (k + 1) as f64 * dt).exp();
            next.iter_mut().for_each(|m| *m = 0.0);
            for i in 0..cells {
                if mass[i] == 0.0 {
                    continue;
                }
                let x = v[i];
                for o in 0..width {
                    let j = first[i] + o;
                    let y = v[j];
                    if y.abs() >= b1 {
                        continue;
                    }
                    let mut w = kernel[i * width + o];
                    if b0 - x.abs() < near || b1 - y.abs() < near {
                        let up = (-2.0 * (b0 - x) * (b1 - y) / dt).exp();
                        let down = (-2.0 * (b0 + x) * (b1 + y) / dt).exp();
                        w *= (1.0 - up) * (1.0 - down);
                    }
                    next[j] += mass[i] * w;
                }
            }
            std::mem::swap(&mut mass, &mut next);
        }
        mass.iter().sum()
    }

    /// The solve against `bridged_cdf`, which shares nothing with it but the
    /// definition of `Z_γ`. The second way is first held to the series at
    /// `γ = 0`, to within its own grid's error (3e-5); then the two agree at
    /// the `γ` where the solve runs longest and the corridor widens slowest:
    /// to 4e-5 at `(γ, c) = (0.3, 0.84), (0.4, 0.9), (0.49, 4)`, where a solve
    /// stopped short of settling reads 2e-4 to 6e-4 high.
    #[test]
    #[ignore = "extended: a second computation of the law over a grid (4.7 s)"]
    fn the_solve_is_a_second_computation_of_the_law() {
        for x in [0.8, 1.5, 2.2414, 3.0] {
            let (got, want) = (bridged_cdf(x, 0.0), sup_abs_bm_cdf(x));
            assert!(
                (got - want).abs() < 3e-5,
                "x = {x}: {got} against the series {want}"
            );
        }
        for (gamma, c) in [(0.3, 0.84), (0.4, 0.9), (0.49, 4.0)] {
            let (solve, second) = (boundary_cdf(c, gamma), bridged_cdf(c, gamma));
            assert!(
                (solve - second).abs() < 4e-5,
                "γ = {gamma}, c = {c}: {solve} against {second}"
            );
        }
    }

    /// Task 252: a NaN has no probability, and no boundary at or below 0
    /// holds the path, whose start is 0 (`P(Z_γ ≤ c) = 0` for `c ≤ 0`).
    #[test]
    fn a_nan_or_a_boundary_at_or_below_zero_reads_as_its_law_says() {
        assert!(sup_abs_bm_cdf(f64::NAN).is_nan());
        for gamma in [0.0, 0.25, 0.49] {
            assert_eq!(boundary_cdf(0.0, gamma), 0.0);
            assert_eq!(boundary_cdf(-1.5, gamma), 0.0);
            assert_eq!(boundary_cdf(f64::NEG_INFINITY, gamma), 0.0);
        }
    }

    /// Task 252: a bracket that starts more than 1 below the quantile -- 5
    /// below it, through 0 where the law is 0 -- is widened by 2 until its
    /// top is past the quantile, and the search settles on the same root as
    /// one started 0.7 below: the series' 95 % point, to the solve's
    /// tolerance at that tail (1.6e-5 measured).
    #[test]
    fn a_bracket_far_below_the_quantile_is_widened_to_it() {
        let series = sup_abs_bm_quantile(0.95);
        assert!(series - 5.0 + 1.0 < 0.0, "the bracket's top starts below 0");
        let far = solved_quantile(0.95, 0.0, series - 5.0);
        let near = solved_quantile(0.95, 0.0, series - 0.7);
        assert!((far - series).abs() < 1e-4, "{far} against {series}");
        assert!((far - near).abs() < 1e-8, "{far} against {near}");
    }

    #[test]
    fn sup_abs_bm_sf_matches_cdf_and_far_tail() {
        assert_eq!(sup_abs_bm_sf(0.0), 1.0);
        assert_eq!(sup_abs_bm_sf(-2.0), 1.0);
        assert_eq!(sup_abs_bm_sf(f64::INFINITY), 0.0);
        assert!(sup_abs_bm_sf(f64::NAN).is_nan());
        // Continuity across the x = 0.8 switchover and agreement with 1 - cdf.
        for x in [0.4, 0.75, 0.8, 0.8001, 1.2, 2.2414, 3.0] {
            let sf = sup_abs_bm_sf(x);
            let from_cdf = 1.0 - sup_abs_bm_cdf(x);
            assert!(
                (sf - from_cdf).abs() <= 32.0 * f64::EPSILON,
                "x = {x}: sf={sf:e} vs 1-cdf={from_cdf:e}"
            );
        }
        // Far tail: 2 * erfc(x / sqrt(2)) dominates to machine precision.
        for x in [6.0, 10.0, 20.0] {
            let sf = sup_abs_bm_sf(x);
            let lead = 2.0 * libm::erfc(x * std::f64::consts::FRAC_1_SQRT_2);
            assert!(
                (sf - lead).abs() <= 4.0 * f64::EPSILON * lead,
                "x = {x}: sf={sf:e} vs lead={lead:e}"
            );
        }
    }

    #[test]
    fn sup_inflation_inverts_exact_student_t_series_and_handles_extremes() {
        for alpha in [0.05, 1e-3, 1e-6, 1e-8] {
            let q0 = sup_abs_bm_isf(alpha);
            assert!(
                (sup_abs_bm_sf(q0) - alpha).abs() <= 1e-13 * alpha,
                "q0 inversion failed at alpha={alpha:e}"
            );
            for nu in [0.3, 1.5, 4.0, 20.0, 200.0, 5000.0] {
                let infl = sup_inflation(nu, alpha);
                assert!(
                    infl.is_finite() && infl >= 1.0,
                    "nu={nu}, alpha={alpha:e}: {infl}"
                );
                let c = infl * q0;
                let tail = sup_t_sf(c, nu);
                let rel = (tail - alpha).abs() / alpha;
                assert!(
                    rel <= 1e-11,
                    "nu={nu}, alpha={alpha:e}: infl={infl}, c={c:e}, tail={tail:e}, rel={rel:e}"
                );
            }
        }
        // Previously clamped silently at hi = 1e3: exact c* exceeds 1e3 here.
        let c_small_nu = sup_inflation(1.5, 1e-8) * sup_abs_bm_isf(1e-8);
        assert!(
            c_small_nu > 1e5,
            "expected exact c* > 1e5, got {c_small_nu:e}"
        );
        // Unrepresentable root overflows cleanly to NaN rather than clamping.
        assert!(sup_inflation(0.01, 1e-8).is_nan());
        // Domain boundaries.
        assert_eq!(sup_inflation(f64::INFINITY, 0.05), 1.0);
        assert!(sup_inflation(0.0, 0.05).is_nan());
        assert!(sup_inflation(-3.0, 0.05).is_nan());
        assert!(sup_inflation(f64::NAN, 0.05).is_nan());
        assert!(sup_inflation(5.0, 0.0).is_nan());
        assert!(sup_inflation(5.0, 1.0).is_nan());
        assert!(sup_inflation(5.0, f64::NAN).is_nan());
        assert!(sup_inflation(f64::INFINITY, 0.0).is_nan());
    }
}

#[cfg(test)]
mod mutant_q_tests;
