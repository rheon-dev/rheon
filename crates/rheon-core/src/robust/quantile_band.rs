//! The band a quantile fit takes its Newton steps in, and the level it runs
//! the smoothed equation at (the parent module's docs).
//!
//! Every width here is in units of the residuals' scale `s`, which is the
//! standard deviation under normal errors, and the errors are read as normal
//! where a density is needed: `Φ` and `φ` are the standard normal's, `z =
//! Φ⁻¹(τ)`, `p` the fit's coefficients and `n` Kish's size of its rows.
//!
//! **The width.** Smoothing the check loss by a uniform kernel of half-width
//! `w` replaces the errors' distribution function `F` by its mean over the
//! band, which moves the fit by `−w² F''/(6 F')`, and lowers the variance of a
//! row's score from `τ(1 − τ)` to `τ(1 − τ) − w F'/3`. The squared error at a
//! typical row, `p/n` times that variance over `F'²` and the squared bias, is
//! least at (Kaplan and Sun 2017, *Econometric Theory* 33, 105-157)
//!
//! ```text
//! w³ = 3 F' p / (F''² n),     w_n = (3p / (z² φ(z) n))^(1/3) for normal errors
//! ```
//!
//! with `|z|` read as at least `√2`, where `z² φ(z)` is largest: a normal
//! density is flat at its median, where a skewed one is not. It is no wider
//! than the scale.
//!
//! **The floor.** A Newton step needs a Hessian, and only the band's rows
//! have curvature, so the band must hold as many rows as the whole fit must
//! before it is a fit at all: `need`, the least rows its predictions are known
//! to within the noise at (`Robust::leans`). `w_need(n)` is the narrowest
//! half-width of a band that holds them:
//!
//! ```text
//! n (Φ(c + w) − Φ(c − w)) = need
//! width(n) = max(quantile_eps, min(1, w_n), w_need(n))
//! ```
//!
//! `c = c(w)` is where the smoothed equation at `τ` is solved, the *mean* of
//! `Φ` over `[c − w, c + w]` being `τ`. It lies further out in the tail than
//! `z`, where the rows are fewer, so the floor errs to the wider band.
//!
//! **The level.** Rows are drawn at the level the smoothed equation has its
//! solution at `z` for, not at `τ`, whose solution is `c(w)`:
//!
//! ```text
//! τ'(w) = (H(z + w) − H(z − w)) / 2w,    H(u) = u Φ(u) + φ(u) = ∫ Φ
//! ```
//!
//! **Where there is no band.** `τ'` takes the shift `c(w) − z` out as the
//! normal reference has it, so a band is drawn only where that shift is no
//! more than twice the fit's own standard error at a typical row, and an error
//! in the reference is one the fit could not tell from its own noise:
//!
//! ```text
//! |c(w_need) − z| ≤ 2 √(p τ(1 − τ)/n) / φ(z)
//! ```
//!
//! or where `quantile_eps` is a band that holds the rows: whoever set it has
//! taken its bias. `w_need` falls as `n` grows, and the shift falls with it
//! faster than the error, so this is one count of rows for a fit's level and
//! coefficients (`enter`), below which its rows are least-squares rows.
//!
//! `w_need` and `τ'` are read from a table of a level's own, cubic between
//! its nodes, that every fit at one level, count of coefficients and
//! `quantile_eps` shares ([`QuantileBand::of`]).
//!
//! **Math library.** The table and `enter` call the `libm` crate (`erfc` has
//! no platform counterpart, and `enter` is a threshold with a discrete
//! outcome: whether a row is a least-squares row or a Newton step); the cube
//! root a row takes is the platform's.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::special::{ndtri, norm_cdf};

/// The table's widest half-width: a band this wide holds all but `2e-9` of
/// normal errors about their median, and a wider one is `quantile_eps`'s.
const WIDEST: f64 = 6.0;
/// The table's intervals over `[0, WIDEST]`.
const INTERVALS: usize = 512;
const STEP: f64 = WIDEST / INTERVALS as f64;

/// The most a band's shift may be, in the fit's own standard errors.
const MOST_SHIFT: f64 = 2.0;

/// The band a Newton row is drawn in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Drawn {
    /// Its half-width in units of the residual scale.
    pub(crate) width: f64,
    /// The level the smoothed equation is run at over it.
    pub(crate) tau: f64,
}

/// A fit's band ([the module docs](self)).
#[derive(Debug)]
pub(crate) struct QuantileBand {
    /// Whether `τ` is above a half. The tables are the lower tail's, where
    /// `Φ` has its digits, and an upper level's the mirror image.
    upper: bool,
    /// `Φ⁻¹(min(τ, 1 − τ))`.
    z: f64,
    /// `quantile_eps`.
    eps: f64,
    /// The rows the band must hold.
    need: f64,
    /// The rows from which a band is drawn.
    enter: f64,
    /// The rows past which `w_need` is under the rest of the width.
    free: f64,
    /// `n w_n³`.
    cube: f64,
    /// At `w = i · STEP`: the share of the errors in the band, and its slope.
    share: Vec<[f64; 2]>,
    /// At the same `w`: `τ'`, and its slope.
    level: Vec<[f64; 2]>,
}

/// `φ(u)`.
fn pdf(u: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * libm::exp(-0.5 * u * u)
}

/// `H(u) = u Φ(u) + φ(u)`, the integral of `Φ` up to `u`.
fn cdf_integral(u: f64) -> f64 {
    u * norm_cdf(u) + pdf(u)
}

/// The mean of `Φ` over `[c − w, c + w]`: about 0 one half, to the bit, so
/// that the median of the negated data is the negated median.
fn mean_cdf(c: f64, w: f64) -> f64 {
    if c == 0.0 {
        0.5
    } else if w > 0.0 {
        (cdf_integral(c + w) - cdf_integral(c - w)) / (2.0 * w)
    } else {
        norm_cdf(c)
    }
}

/// The rows [`super::Robust::leans`] first holds at: the larger root of `n² −
/// (2k + 1) n + k + 1 = 0`, or `2k + 1` through the origin.
pub(super) fn need_rows(k: usize, intercept: bool) -> f64 {
    let b = 2.0 * k as f64 + 1.0;
    if intercept {
        0.5 * (b + (b * b - 4.0 * (k as f64 + 1.0)).sqrt())
    } else {
        b
    }
}

/// The least `x` in `[lo, hi]` at which `f` holds, `f` holding from there on,
/// to the last bits.
fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if f(mid) { hi = mid } else { lo = mid }
    }
    hi
}

#[cfg(test)]
thread_local! {
    /// The passes this thread's solves for a band's centre took.
    static CENTRE_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `c(w)`: where the mean of `Φ` over `[c − w, c + w]` is `t = Φ(z)`, by
/// Newton's method on that mean, whose slope is the band's share over `2w`.
/// It is within `w` of `z`, as `t` lies between the `Φ` of the band's ends,
/// and a step that leaves what is known to hold it halves that instead.
fn centre(t: f64, z: f64, w: f64) -> f64 {
    let (mut lo, mut hi, mut c) = (z - w, z + w, z);
    for _ in 0..200 {
        #[cfg(test)]
        CENTRE_STEPS.with(|c| c.set(c.get() + 1));
        let off = mean_cdf(c, w) - t;
        if off >= 0.0 {
            hi = c
        } else {
            lo = c
        }
        let next = c - off * 2.0 * w / (norm_cdf(c + w) - norm_cdf(c - w));
        let next = if next >= lo && next <= hi {
            next
        } else {
            0.5 * (lo + hi)
        };
        let moved = (next - c).abs();
        c = next;
        // The step after one this small is under the rounding.
        if moved <= 1e-9 * w {
            break;
        }
    }
    c
}

/// The cubic through `(y0, d0)` and `(y1, d1)`, `d` the slopes, at the share
/// `s` of the way over an interval `h` long.
#[inline]
fn hermite([y0, d0]: [f64; 2], [y1, d1]: [f64; 2], h: f64, s: f64) -> f64 {
    let dy = y1 - y0;
    let (a, b) = (h * d0 - dy, h * d1 - dy);
    let r = 1.0 - s;
    y0 + s * dy + s * r * (r * a - s * b)
}

impl QuantileBand {
    /// The band of a fit at level `tau` with `k` coefficients, an intercept
    /// among them or not, and `quantile_eps` `eps`: one a process for each.
    pub(crate) fn of(tau: f64, k: usize, intercept: bool, eps: f64) -> Arc<Self> {
        type Bands = HashMap<(u64, usize, bool, u64), Arc<QuantileBand>>;
        static BANDS: OnceLock<Mutex<Bands>> = OnceLock::new();
        let bands = BANDS.get_or_init(Mutex::default);
        let key = (tau.to_bits(), k, intercept, eps.to_bits());
        if let Some(b) = bands.lock().expect("not poisoned").get(&key) {
            return Arc::clone(b);
        }
        let band = Arc::new(Self::build(tau, k, intercept, eps));
        let mut bands = bands.lock().expect("not poisoned");
        Arc::clone(bands.entry(key).or_insert(band))
    }

    fn build(tau: f64, k: usize, intercept: bool, eps: f64) -> Self {
        let upper = tau > 0.5;
        let t = if upper { 1.0 - tau } else { tau };
        let z = ndtri(t);
        let p = k as f64;
        let need = need_rows(k, intercept);
        let nodes = (0..=INTERVALS).map(|i| i as f64 * STEP);
        // `Φ(c + w) − Φ(c − w)`, and its slope: `c' = −(Φ(c + w) + Φ(c − w) −
        // 2t)/share` by the definition of `c`.
        let held = |w: f64| {
            let c = centre(t, z, w);
            let (lo, hi) = (norm_cdf(c - w), norm_cdf(c + w));
            let share = hi - lo;
            let dc = if share > 0.0 {
                (2.0 * t - hi - lo) / share
            } else {
                0.0
            };
            [share, pdf(c + w) * (dc + 1.0) - pdf(c - w) * (dc - 1.0)]
        };
        let share = nodes.clone().map(held).collect();
        let level = nodes
            .map(|w| {
                if w > 0.0 && z != 0.0 {
                    let l = mean_cdf(z, w);
                    let ends = 0.5 * (norm_cdf(z + w) + norm_cdf(z - w));
                    [l, (ends - l) / w]
                } else {
                    [t, 0.0]
                }
            })
            .collect();
        // The widest band whose shift the fit's error covers. At the rows it
        // takes, `need / share(w)`, the error is `√(p t(1 − t) share / need) /
        // φ(z)`: the shift grows as `w²` and faster than it.
        let sd = (p * t * (1.0 - t) / need).sqrt() / pdf(z);
        let past = |w: f64| (centre(t, z, w) - z).abs() > MOST_SHIFT * sd * held(w)[0].sqrt();
        let widest = if past(WIDEST) {
            bisect(0.0, WIDEST, past)
        } else {
            WIDEST
        };
        // Past `1e6` a band holds them all, and the arithmetic keeps its digits.
        let widest = widest.max(eps.min(1e6));
        let z_e = z.abs().max(std::f64::consts::SQRT_2);
        let mut band = Self {
            upper,
            z,
            eps,
            need,
            enter: need / held(widest)[0],
            free: f64::INFINITY,
            cube: 3.0 * p / (z_e * z_e * pdf(z_e)),
            share,
            level,
        };
        // `w_need` crosses the rest of the width once: it falls at least as
        // fast as `1/n`, and the rest no faster than `n^(-1/3)`.
        let under = bisect(0.0, widest, |w| w >= band.rate(need / held(w)[0]));
        band.free = need / held(under)[0];
        band
    }

    /// The width without the floor of `w_need`.
    #[inline]
    fn rate(&self, n: f64) -> f64 {
        (self.cube / n).cbrt().min(1.0).max(self.eps)
    }

    /// The rows by Kish's size a band is drawn to hold at the least.
    #[inline]
    pub(crate) fn need(&self) -> f64 {
        self.need
    }

    /// Whether a fit of `n` rows by Kish's size draws a band.
    #[inline]
    pub(crate) fn drawn(&self, n: f64) -> bool {
        n >= self.enter
    }

    /// The band's half-width at `n` rows by Kish's size, in units of the
    /// scale, or `None` where the fit's rows are least-squares rows.
    #[inline]
    pub(crate) fn width(&self, n: f64) -> Option<f64> {
        if !self.drawn(n) {
            return None;
        }
        let rate = self.rate(n);
        Some(if n < self.free {
            rate.max(self.need_width(self.need / n))
        } else {
            rate
        })
    }

    /// [`Self::width`], and the level over it.
    #[inline]
    pub(crate) fn drawn_at(&self, n: f64) -> Option<Drawn> {
        self.width(n).map(|width| Drawn {
            width,
            tau: self.level(width),
        })
    }

    /// The half-width of the band that holds the share `q` of the errors.
    fn need_width(&self, q: f64) -> f64 {
        let hi = self.share.partition_point(|s| s[0] < q);
        if hi == 0 {
            return 0.0;
        }
        let Some(&[q1, d1]) = self.share.get(hi) else {
            return WIDEST;
        };
        let [q0, d0] = self.share[hi - 1];
        let (w0, h) = ((hi - 1) as f64 * STEP, q1 - q0);
        hermite([w0, 1.0 / d0], [w0 + STEP, 1.0 / d1], h, (q - q0) / h)
    }

    /// `τ'`, the level the smoothed equation is run at over a band of
    /// half-width `w`.
    #[inline]
    pub(crate) fn level(&self, w: f64) -> f64 {
        let at = w / STEP;
        let l = if at < INTERVALS as f64 {
            let i = at as usize;
            hermite(self.level[i], self.level[i + 1], STEP, at - i as f64)
        } else {
            mean_cdf(self.z, w)
        };
        if self.upper { 1.0 - l } else { l }
    }
}

#[cfg(test)]
#[path = "quantile_band_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quantile_band_edge_tests.rs"]
mod edge_tests;
