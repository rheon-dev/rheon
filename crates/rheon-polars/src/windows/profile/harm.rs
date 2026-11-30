//! The harmonic form of a profile: a Fourier series in the phase, fitted
//! by exponentially weighted least squares on the group's rows.
//!
//! With the phase `φ ∈ [0, 1)` and `K` harmonics, a row's basis is
//! `z(φ) = (1, cos 2πφ, sin 2πφ, …, cos 2πKφ, sin 2πKφ)`, `p = 2K + 1`
//! terms. The fit keeps the weighted Gram `G = Σ w d z zᵀ` and the moments
//! `r₁ = Σ w d z x` and `r₂ = Σ w d z x²`, `d` each row's decay to the row
//! read. The mean profile at `φ` is `z(φ)ᵀ G⁻¹ r₁`; the variance is the
//! fit of `x²` less the square of the fit of `x`, `z(φ)ᵀ G⁻¹ r₂ − (z(φ)ᵀ
//! G⁻¹ r₁)²`, withheld where it is negative. A decay scales `G` and both
//! moments alike, so it drops out of the coefficients.
//!
//! **A variance with no residual freedom at `φ` is withheld.** With
//! `G₂ = Σ (w d)² z zᵀ`, the share of the noise variance the variance keeps
//! at `φ` is `c(φ) = 1 − zᵀ G⁻¹ G₂ G⁻¹ z`: under rows of equal noise `σ²`,
//! `E v(φ) = c(φ) σ²`. Where the fit passes through the rows that carry the
//! weight at `φ` (as many rows as terms, or a phase held by one row while the
//! others' weight has decayed away) `c(φ)` is 0, and `v(φ)` is 0 whatever the
//! noise: rounding alone decides its sign, so it is no estimate. It is
//! withheld where `|c(φ)|` is at most `PIVOT`. On the indicator basis of a
//! bucket `c` is `(V1² − V2) / V1²`, so this is the bucket form's own rule
//! that a bucket one row's weight fills (`V1² = V2`) reads no variance.
//! `c(φ) = 1 − Σ aᵢ²` for the fit's weights `aᵢ` at `φ`, which sum to 1, so
//! it is negative where the fit reaches far from its rows (a phase in a gap
//! between them, where the weights swing either side of 0); such a read is
//! not 0 by construction, and is kept as it was.
//! `G₂` is kept only for a variance or a standard deviation.
//!
//! **Withheld** where the rows read are fewer than `min_samples`, or where
//! `G` is not positive definite as it stands (fewer than `p` distinct
//! phases, or as good as): its Cholesky factor meets a pivot at or below
//! `PIVOT` times `G`'s largest diagonal entry, where rounding alone would
//! pass a rank-deficient `G` as definite. No jitter is added: a fit on a
//! jitter is no fit of the rows. The fit's
//! weight at `φ`, `n_eff(φ) = 1 / (z(φ)ᵀ G⁻¹ z(φ))`, the reciprocal of its
//! variance factor there, must be finite and above 0 too: for the
//! indicator basis of a bucket it is the bucket's weight exactly.
//!
//! **Under a window** the rows are kept in two stacks, as a bucket's are:
//! each front row keeps the Gram and moments of itself and every front row
//! newer than it, so a row leaves by dropping its own, never by a
//! subtraction (a rank-one downdate of `G`), whose roundings would build up
//! over a long stream.

use std::collections::VecDeque;

use rheon_core::ClockValue;
use serde::{Deserialize, Serialize};

use super::super::KernelDef;

/// A Cholesky pivot at or below this share of the Gram's largest diagonal
/// entry is a Gram that is not positive definite as it stands: a
/// rank-deficient Gram's pivots are rounding, about `1e-16` of it.
const PIVOT: f64 = 1e-12;

/// Solve `A X = B` for the `p × p` symmetric `a` (row-major) and the
/// columns of `b` (column-major, `p` a column), by Cholesky with no jitter;
/// `None` where `A` is not positive definite as [`PIVOT`] reads it.
fn solve(a: &[f64], b: &[f64], p: usize) -> Option<Vec<f64>> {
    let scale = (0..p).map(|i| a[i * p + i]).fold(0.0, f64::max);
    if !(scale > 0.0 && scale.is_finite()) {
        return None;
    }
    let mut l = vec![0.0; p * p];
    for j in 0..p {
        let mut d = a[j * p + j];
        for k in 0..j {
            d -= l[j * p + k] * l[j * p + k];
        }
        if d.is_nan() || d <= PIVOT * scale {
            return None;
        }
        let d = d.sqrt();
        l[j * p + j] = d;
        for i in j + 1..p {
            let mut v = a[i * p + j];
            for k in 0..j {
                v -= l[i * p + k] * l[j * p + k];
            }
            l[i * p + j] = v / d;
        }
    }
    let mut x = b.to_vec();
    for col in x.chunks_mut(p) {
        for i in 0..p {
            let mut v = col[i];
            for k in 0..i {
                v -= l[i * p + k] * col[k];
            }
            col[i] = v / l[i * p + i];
        }
        for i in (0..p).rev() {
            let mut v = col[i];
            for k in i + 1..p {
                v -= l[k * p + i] * col[k];
            }
            col[i] = v / l[i * p + i];
        }
    }
    Some(x)
}
use super::{ProfileDef, ProfileStat, outside};

/// The basis at phase `phi`, `p = 2K + 1` terms, into `z`.
pub(super) fn basis(k: u32, phi: f64, z: &mut Vec<f64>) {
    z.clear();
    z.push(1.0);
    for h in 1..=k {
        // The `libm` crate's, not the platform's: the Grams are state, and
        // every platform then holds the same bits.
        let a = std::f64::consts::TAU * f64::from(h) * phi;
        z.push(libm::cos(a));
        z.push(libm::sin(a));
    }
}

/// The weighted Gram of `n` rows and their moments, seen from `tau`: `g`
/// the upper triangle of `G` by rows, followed for a variance by that of
/// `G₂ = Σ (w d)² z zᵀ` (one vector, so a decay or a merge moves both at
/// once), and `r1` and `r2` the moments of `x − c` and `(x − c)²`, `c` a
/// shift near the rows' weighted mean.
///
/// The moments are taken about `c` because the variance is a difference:
/// the fit of `x²` less the square of the fit of `x`. Of a level near 100
/// that moves by `1e-3` about its curve, the two are `1e4` and agree to ten
/// digits, so the moments of `x` itself kept six of the variance's digits,
/// and one ulp of a decay factor (another platform's `exp2`) moved it by
/// `5e-9` of itself. Of `x − c` they are of the spread's size. The fit is
/// the same: the basis holds the constant, so the fit of `x − c` is the fit
/// of `x` less `c`, and the fit of `(x − c)²` less the square of the fit
/// of `x − c` is the variance, whatever `c` is. Each row moves `c` to the
/// rows' weighted mean, a step of Welford's, and the moments with it
/// ([`Gram::shift`]); a merge takes the other's moments to this one's `c`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Gram {
    n: f64,
    g: Vec<f64>,
    r1: Vec<f64>,
    r2: Vec<f64>,
    tau: f64,
    /// The shift the moments are taken about; 0 takes them of `x` itself.
    #[serde(default)]
    c: f64,
}

impl Gram {
    /// No rows, of `p` terms; `var` keeps `G₂`.
    pub(super) fn empty(p: usize, var: bool) -> Self {
        Self {
            n: 0.0,
            g: vec![0.0; p * (p + 1) / 2 * (1 + usize::from(var))],
            r1: vec![0.0; p],
            r2: vec![0.0; p],
            tau: f64::NAN,
            c: 0.0,
        }
    }

    /// The length of `G`'s upper triangle; `g` is twice it where it holds `G₂`.
    fn tri(&self) -> usize {
        let p = self.p();
        p * (p + 1) / 2
    }

    fn p(&self) -> usize {
        self.r1.len()
    }

    /// No rows, shaped as this one.
    fn cleared(&self, tau: f64) -> Gram {
        Gram {
            tau,
            ..Gram::empty(self.p(), self.g.len() > self.tri())
        }
    }

    /// Seen from `tau`, at or after its own.
    fn at(&self, k: &KernelDef, tau: f64) -> Gram {
        if self.n == 0.0 {
            return self.cleared(tau);
        }
        let d = k.discount(tau - self.tau);
        // `G₂` holds squared weights: a decay of `d` scales it by `d²`.
        let (g, g2) = self.g.split_at(self.tri());
        let mut scaled = Vec::with_capacity(self.g.len());
        scaled.extend(g.iter().map(|v| v * d));
        scaled.extend(g2.iter().map(|v| v * (d * d)));
        Gram {
            n: self.n,
            g: scaled,
            r1: self.r1.iter().map(|v| v * d).collect(),
            r2: self.r2.iter().map(|v| v * d).collect(),
            tau,
            c: self.c,
        }
    }

    /// The moments taken about `m` where they were about `c`: with `δ = c −
    /// m`, `Σ w d zᵢ (x − m) = r1ᵢ + δ G₀ᵢ` and `Σ w d zᵢ (x − m)² = r2ᵢ +
    /// 2δ r1ᵢ + δ² G₀ᵢ`, `G₀ᵢ = Σ w d zᵢ` the first row of `G` (the basis's
    /// first term is 1).
    fn shift(&mut self, m: f64) {
        let delta = self.c - m;
        for i in 0..self.p() {
            let g0 = self.g[i];
            self.r2[i] += delta * (2.0 * self.r1[i] + delta * g0);
            self.r1[i] += delta * g0;
        }
        self.c = m;
    }

    /// Add a row of basis `z`, value `x` and weight `w`, seen from `self.tau`.
    fn add(&mut self, z: &[f64], x: f64, w: f64) {
        let p = self.p();
        self.n += 1.0;
        // The shift moves to the weighted mean with the row in it, `c +
        // (r1₀ + w (x − c)) / W'`, `r1₀ = Σ w d (x − c)` and `W' = Σ w d +
        // w`, above 0: a row is added only at a weight above 0. On the
        // first row it is `x`, to the rounding of `w x / w`.
        self.shift(self.c + (self.r1[0] + w * (x - self.c)) / (self.g[0] + w));
        let e = x - self.c;
        let mut at = 0;
        for i in 0..p {
            let wz = w * z[i];
            for zj in &z[i..p] {
                self.g[at] += wz * zj;
                at += 1;
            }
            self.r1[i] += wz * e;
            self.r2[i] += wz * e * e;
        }
        // `G₂`, where it is kept, follows `G`: `at` is where it starts.
        if self.g.len() > at {
            for i in 0..p {
                let wwz = w * w * z[i];
                for zj in &z[i..p] {
                    self.g[at] += wwz * zj;
                    at += 1;
                }
            }
        }
    }

    /// The sum of two seen from one time, the other's moments taken to this
    /// one's shift.
    fn merge(mut self, o: &Gram) -> Gram {
        if o.n == 0.0 {
            return self;
        }
        if self.n == 0.0 {
            return Gram {
                tau: self.tau,
                ..o.clone()
            };
        }
        let mut o = o.clone();
        o.shift(self.c);
        self.n += o.n;
        for (a, b) in self.g.iter_mut().zip(&o.g) {
            *a += b;
        }
        for (a, b) in self.r1.iter_mut().zip(&o.r1) {
            *a += b;
        }
        for (a, b) in self.r2.iter_mut().zip(&o.r2) {
            *a += b;
        }
        self
    }

    /// The fit at basis `z`: the mean, or the variance, per `def`; NaN where
    /// it is withheld.
    fn read(&self, def: &ProfileDef, z: &[f64]) -> f64 {
        if self.n < f64::from(def.min_samples.max(1)) {
            return f64::NAN;
        }
        let p = self.p();
        let mut a = vec![0.0; p * p];
        let mut at = 0;
        for i in 0..p {
            for j in i..p {
                a[i * p + j] = self.g[at];
                a[j * p + i] = self.g[at];
                at += 1;
            }
        }
        let var = def.stat != ProfileStat::Mean;
        // The right-hand sides: the moments of `x − c`, of `(x − c)²` where
        // a variance reads it, and `z` for the weight at `φ`.
        let mut b = self.r1.clone();
        if var {
            b.extend_from_slice(&self.r2);
        }
        b.extend_from_slice(z);
        let m = b.len() / p;
        let Some(beta) = solve(&a, &b, p) else {
            return f64::NAN;
        };
        let dot = |c: &[f64]| c.iter().zip(z).map(|(c, z)| c * z).sum::<f64>();
        let n_eff = 1.0 / dot(&beta[(m - 1) * p..]);
        if !(n_eff.is_finite() && n_eff > 0.0) {
            return f64::NAN;
        }
        // The fit of `x − c` at `φ`: the mean less `c`.
        let dev = dot(&beta[..p]);
        if !var {
            return self.c + dev;
        }
        // The residual freedom at `φ`, `c = 1 − gᵀ G₂ g` with `g = G⁻¹ z`:
        // 0 to rounding, the variance is 0 by construction, its sign
        // rounding's, and it is withheld.
        if self.residual_share(&beta[(m - 1) * p..]).abs() <= PIVOT {
            return f64::NAN;
        }
        let v = dot(&beta[p..2 * p]) - dev * dev;
        if v.is_nan() || v < 0.0 {
            return f64::NAN;
        }
        if def.stat == ProfileStat::Std {
            v.sqrt()
        } else {
            v
        }
    }

    /// `c(φ) = 1 − gᵀ G₂ g`, `g = G⁻¹ z(φ)`: the share of the rows' noise
    /// variance a variance read at `φ` keeps. NaN where no `G₂` is kept.
    fn residual_share(&self, g: &[f64]) -> f64 {
        let p = self.p();
        let mut at = self.tri();
        if self.g.len() == at {
            return f64::NAN;
        }
        let mut q = 0.0;
        for i in 0..p {
            // The diagonal once, each entry off it twice.
            q += self.g[at] * g[i] * g[i];
            at += 1;
            for j in i + 1..p {
                q += 2.0 * self.g[at] * g[i] * g[j];
                at += 1;
            }
        }
        1.0 - q
    }

    /// The fit's weight at basis `z`, `1 / (zᵀ G⁻¹ z)`; NaN where `G` is
    /// not positive definite.
    #[cfg(test)]
    fn n_eff(&self, z: &[f64]) -> f64 {
        let p = self.p();
        let mut a = vec![0.0; p * p];
        let mut at = 0;
        for i in 0..p {
            for j in i..p {
                a[i * p + j] = self.g[at];
                a[j * p + i] = self.g[at];
                at += 1;
            }
        }
        match solve(&a, z, p) {
            Some(x) => 1.0 / x.iter().zip(z).map(|(x, z)| x * z).sum::<f64>(),
            None => f64::NAN,
        }
    }

    fn fits(&self, p: usize, var: bool) -> bool {
        let tri = p * (p + 1) / 2;
        self.g.len() == tri * (1 + usize::from(var))
            && self.r1.len() == p
            && self.r2.len() == p
            && self.n >= 0.0
    }
}

/// A row of the harmonic window: its clock, time, phase, value and weight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct HRow {
    at: ClockValue,
    tau: f64,
    phi: f64,
    x: f64,
    w: f64,
}

/// One group's harmonic fit, in two stacks under a window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Harm {
    rows: VecDeque<HRow>,
    front: usize,
    suffix: VecDeque<Gram>,
    back: Gram,
}

impl Harm {
    pub(super) fn new(def: &ProfileDef) -> Self {
        Self {
            rows: VecDeque::new(),
            front: 0,
            suffix: VecDeque::new(),
            back: Gram::empty(def.terms(), def.keeps_g2()),
        }
    }

    /// The bytes it is counted at beyond the fit's own.
    pub(super) fn bytes(&self, def: &ProfileDef) -> u64 {
        self.rows.len() as u64 * def.row_bytes()
    }

    pub(super) fn fits(&self, def: &ProfileDef) -> bool {
        let p = def.terms();
        self.front <= self.rows.len()
            && self.suffix.len() == self.front
            && (def.window.is_some() || self.rows.is_empty())
            && self.back.fits(p, def.keeps_g2())
            && self.suffix.iter().all(|g| g.fits(p, def.keeps_g2()))
            && self
                .rows
                .iter()
                .all(|r| r.w > 0.0 && r.x.is_finite() && (0.0..1.0).contains(&r.phi))
    }

    /// The rows the window would drop at `now`.
    pub(super) fn leaving(&self, def: &ProfileDef, now: ClockValue) -> u64 {
        def.window.map_or(0, |w| {
            self.rows
                .iter()
                .take_while(|r| outside(w, def.closed, r.at, now))
                .count() as u64
        })
    }

    pub(super) fn evict(&mut self, def: &ProfileDef, k: &KernelDef, now: ClockValue) {
        let Some(w) = def.window else {
            return;
        };
        while self
            .rows
            .front()
            .is_some_and(|r| outside(w, def.closed, r.at, now))
        {
            if self.front == 0 {
                self.turn_over(def, k);
            }
            self.rows.pop_front();
            self.suffix.pop_front();
            self.front -= 1;
        }
    }

    fn turn_over(&mut self, def: &ProfileDef, k: &KernelDef) {
        let n = self.rows.len();
        self.front = n;
        self.suffix.clear();
        let p = def.terms();
        if let Some(newest) = self.rows.back() {
            let mut acc = Gram {
                tau: newest.tau,
                ..Gram::empty(p, def.keeps_g2())
            };
            let mut z = Vec::with_capacity(p);
            let mut out = Vec::with_capacity(n);
            for i in (0..n).rev() {
                let r = self.rows[i];
                basis(def.harmonics, r.phi, &mut z);
                acc.add(&z, r.x, r.w * k.discount(newest.tau - r.tau));
                out.push(acc.clone());
            }
            out.reverse();
            self.suffix = out.into();
        }
        self.back = Gram::empty(p, def.keeps_g2());
    }

    /// A row joins the back stack: its clock, time and phase in `at`,
    /// `tau` and `phi`, its value `x` and weight `w`.
    pub(super) fn push(
        &mut self,
        def: &ProfileDef,
        k: &KernelDef,
        row: (ClockValue, f64, f64),
        x: f64,
        w: f64,
    ) {
        let (at, tau, phi) = row;
        let mut z = Vec::with_capacity(def.terms());
        basis(def.harmonics, phi, &mut z);
        let mut b = self.back.at(k, tau);
        b.add(&z, x, w);
        self.back = b;
        if def.window.is_some() {
            self.rows.push_back(HRow { at, tau, phi, x, w });
        }
    }

    /// The fit read at phase `phi` and time `tau`.
    pub(super) fn read(&self, def: &ProfileDef, k: &KernelDef, phi: f64, tau: f64) -> f64 {
        let front = self.suffix.front().map_or_else(
            || Gram {
                tau,
                ..Gram::empty(def.terms(), def.keeps_g2())
            },
            |g| g.at(k, tau),
        );
        let all = front.merge(&self.back.at(k, tau));
        let mut z = Vec::with_capacity(def.terms());
        basis(def.harmonics, phi, &mut z);
        all.read(def, &z)
    }
}

/// The bytes of one Gram and its moments: `p(p+1)/2 + 2p + 3` numbers,
/// the Gram's upper triangle, the two moments, and the row count, time and
/// shift; and for a variance (`var`) `G₂`'s upper triangle, `p(p+1)/2` more.
pub(super) fn gram_bytes(p: usize, var: bool) -> u64 {
    let tri = p * (p + 1) / 2;
    8 * (tri * (1 + usize::from(var)) + 2 * p + 3) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows::profile::{PROFILE_STATE_BYTES, PhaseSpan};
    use crate::windows::{Closed, Direction};

    fn var_def() -> ProfileDef {
        ProfileDef {
            stat: ProfileStat::Var,
            bins: 0,
            period: PhaseSpan::Units(6.0),
            origin: PhaseSpan::Units(0.0),
            zone: None,
            half_life: 12.0,
            closed: Closed::Right,
            input: 0,
            weight: None,
            min_samples: 1,
            bias: false,
            cap: PROFILE_STATE_BYTES,
            window: None,
            quantile: None,
            harmonics: 1,
        }
    }

    /// A level of 100 with a cycle and noise of `1e-3` about it, as a
    /// price's: `x²` is about `1e10` times the variance about the curve.
    /// With the moments taken of `x` itself, the fit of `x²` less the square
    /// of the fit of `x` kept five of the variance's digits (`2.6e-5`
    /// relative here, measured on the build before), and one ulp of a decay
    /// factor (another platform's `exp2`) moved the variance by `5e-9` of
    /// itself in the state fixture's stream. The variance does not move
    /// under a shift of `x` by a constant, and each `y = x − 100` is exact
    /// here (`y` on a grid of `2⁻³⁰`, `|y| < 2⁻⁸`), so the fit of `y` is the
    /// reference: the same fit with no cancellation worth the name, `y`'s
    /// mean being near 0 against its spread. The gap is read against the
    /// larger of the variance and the rows' mean square about their mean,
    /// the two terms the reference's variance is the difference of. Rows
    /// join under a decay and are read through merges, as a window's two
    /// stacks are, so Grams of different shifts are merged; where the fit
    /// of the squares falls below the square of the fit both withhold
    /// (122 of the 400 reads). Measured on aarch64 (macOS): at most 1.6e-15.
    /// The bound, `1e-12`, is what the state fixtures hold a continuation
    /// to across platforms.
    #[test]
    fn the_variance_keeps_its_digits_at_a_large_level() {
        let def = var_def();
        let k = KernelDef {
            direction: Direction::Backward,
            half_life: 12.0,
            window_size: None,
            window_ns: None,
            closed: Closed::Right,
            since: None,
        };
        let mut s = 198u64;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let grid = 2f64.powi(30);
        let mut tau = 0.0f64;
        let (mut front, mut back) = (Gram::empty(3, true), Gram::empty(3, true));
        let (mut front0, mut back0) = (Gram::empty(3, true), Gram::empty(3, true));
        let mut z = Vec::new();
        let (mut worst, mut compared) = (0.0f64, 0);
        for i in 0..400 {
            tau += 0.25 * (1.0 + (4.0 * (r() + 1.0)).floor());
            let w = 1.0 + 0.5 * r();
            let phi = (tau / 6.0).fract();
            basis(1, phi, &mut z);
            let y = ((1e-3 * z[1] + 1e-3 * r()) * grid).round() / grid;
            let x = 100.0 + y;
            assert_eq!(x - 100.0, y);
            // Every 50 rows the back stack is merged into the front, as a
            // window's turn makes a front, so reads merge Grams whose means
            // differ.
            if i % 50 == 49 {
                front = back.at(&k, tau).merge(&front.at(&k, tau));
                front0 = back0.at(&k, tau).merge(&front0.at(&k, tau));
                (back, back0) = (Gram::empty(3, true), Gram::empty(3, true));
            }
            let all = |f: &Gram, b: &Gram| f.at(&k, tau).merge(&b.at(&k, tau));
            let (mine, reference) = (all(&front, &back), all(&front0, &back0));
            let (got, want) = (mine.read(&def, &z), reference.read(&def, &z));
            // Where a fit is withheld (fewer phases than terms, or a fit
            // of the squares below the square of the fit) both are; else the
            // gap is read against the larger of the variance and the
            // rows' mean square about their mean, the size of the two terms
            // the variance is the difference of in the reference.
            assert_eq!(got.is_nan(), want.is_nan(), "row {i}: {got} {want}");
            if !want.is_nan() {
                let scale = want.max(reference.r2[0] / reference.g[0]);
                worst = worst.max((got - want).abs() / scale);
                compared += 1;
            }
            back = back.at(&k, tau);
            back.add(&z, x, w);
            back0 = back0.at(&k, tau);
            back0.add(&z, y, w);
        }
        eprintln!("worst relative gap {worst:e} over {compared} reads");
        assert!(compared > 250, "{compared}");
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// On `N` evenly spaced phases at equal weights `w`, `ZᵀWZ` is
    /// `w · diag(N, N/2, …, N/2)` (the discrete orthogonality of the
    /// Fourier basis, `N > 2K`), so `zᵀ (ZᵀWZ)⁻¹ z = (1 + 2K) / (N w)` at
    /// every phase and `n_eff = N w / (2K + 1)`: the closed form the fit's
    /// weight is held to, at phases on and off the grid.
    #[test]
    fn n_eff_is_the_reciprocal_of_the_variance_factor() {
        for (k, n, w) in [(1u32, 7usize, 1.0), (2, 12, 0.5), (3, 29, 2.0)] {
            let p = 2 * k as usize + 1;
            let mut g = Gram {
                tau: 0.0,
                ..Gram::empty(p, false)
            };
            let mut z = Vec::new();
            for i in 0..n {
                basis(k, i as f64 / n as f64, &mut z);
                g.add(&z, 1.0, w);
            }
            for phi in [0.0, 0.13, 0.5, 0.91] {
                basis(k, phi, &mut z);
                let want = n as f64 * w / p as f64;
                let got = g.n_eff(&z);
                assert!(
                    (got - want).abs() < 1e-9 * want,
                    "K={k} φ={phi}: {got} {want}"
                );
            }
        }
        // Fewer distinct phases than terms: no fit, and no weight.
        let mut g = Gram {
            tau: 0.0,
            ..Gram::empty(5, false)
        };
        let mut z = Vec::new();
        for phi in [0.1, 0.4, 0.7] {
            basis(2, phi, &mut z);
            g.add(&z, 1.0, 1.0);
        }
        basis(2, 0.2, &mut z);
        assert!(g.n_eff(&z).is_nan());
    }

    /// A Gram of the rows `(phi, x, w)`, one harmonic, keeping `G₂`, seen
    /// from where they were added (no decay between them).
    fn gram_of(rows: &[(f64, f64, f64)]) -> Gram {
        let mut g = Gram {
            tau: 0.0,
            ..Gram::empty(3, true)
        };
        let mut z = Vec::new();
        for &(phi, x, w) in rows {
            basis(1, phi, &mut z);
            g.add(&z, x, w);
        }
        g
    }

    /// The variance read at `phi`, the variance before it is withheld (the
    /// fit of `(x − c)²` less the square of the fit of `x − c`), and its
    /// residual share `c(φ)`.
    fn var_and_share(g: &Gram, phi: f64) -> (f64, f64, f64) {
        let mut z = Vec::new();
        basis(1, phi, &mut z);
        let p = g.p();
        let mut a = vec![0.0; p * p];
        let mut at = 0;
        for i in 0..p {
            for j in i..p {
                a[i * p + j] = g.g[at];
                a[j * p + i] = g.g[at];
                at += 1;
            }
        }
        let mut b = g.r1.clone();
        b.extend_from_slice(&g.r2);
        b.extend_from_slice(&z);
        let x = solve(&a, &b, p).expect("a definite Gram");
        let dot = |c: &[f64]| c.iter().zip(&z).map(|(c, z)| c * z).sum::<f64>();
        let dev = dot(&x[..p]);
        let raw = dot(&x[p..2 * p]) - dev * dev;
        (g.read(&var_def(), &z), raw, g.residual_share(&x[2 * p..]))
    }

    /// On `N` evenly spaced phases at equal weights `G = w diag(N, N/2, …)`
    /// and `G₂ = w² diag(N, N/2, …)`, so `zᵀ G⁻¹ G₂ G⁻¹ z = p / N` at every
    /// phase and `c(φ) = 1 − p / N`: 0 with as many rows as terms, where the
    /// fit passes through every row and the variance is withheld, and `1 /
    /// (p + 1)` with one row more, where it is read.
    #[test]
    fn the_residual_share_is_one_less_terms_over_rows_on_an_even_grid() {
        for n in [3usize, 4, 6, 12] {
            let rows: Vec<_> = (0..n)
                .map(|i| (i as f64 / n as f64, 1.0 + (i % 3) as f64, 0.5))
                .collect();
            let g = gram_of(&rows);
            for phi in [0.0, 1.0 / n as f64, 0.37] {
                let (v, raw, c) = var_and_share(&g, phi);
                let want = 1.0 - 3.0 / n as f64;
                assert!(
                    (c - want).abs() < 1e-12,
                    "N={n} φ={phi}: c {c} against {want}"
                );
                // Withheld for want of freedom, or where the fit of the
                // squares is below the square of the fit.
                assert_eq!(v.is_nan(), n == 3 || raw < 0.0, "N={n} φ={phi}: v {v}");
            }
        }
    }

    /// The review's four cases (one harmonic, three terms; trade-off review
    /// of 2026-11-29, item 4). A row count misses two of them: with four rows
    /// a phase held by one row, or a fourth row whose weight has decayed
    /// away, leaves the fit through that phase's row, and `c(φ)` is 0.
    #[test]
    fn a_variance_with_no_residual_freedom_is_withheld() {
        let third = 1.0 / 3.0;
        // Three rows, three phases: no freedom anywhere.
        let g = gram_of(&[
            (0.0, 100.3, 1.0),
            (third, 99.1, 1.0),
            (2.0 * third, 100.8, 1.0),
        ]);
        for phi in [0.0, third, 0.5] {
            let (v, _, c) = var_and_share(&g, phi);
            assert!(c.abs() <= PIVOT && v.is_nan(), "φ={phi}: v {v}, c {c}");
        }
        // Rows bunched in a tenth of the period, read across from them: the
        // fit's weights there swing either side of 0, `Σ aᵢ² > 1` and `c(φ)`
        // is well below 0. Not 0 by construction, so the variance is read
        // (null only where the fit of the squares is below the square of the
        // fit, as before).
        let bunched = gram_of(&[
            (0.0, 100.3, 1.0),
            (0.03, 99.1, 1.0),
            (0.06, 100.8, 1.0),
            (0.09, 98.6, 1.0),
            (0.1, 101.2, 1.0),
        ]);
        let (v, raw, c) = var_and_share(&bunched, 0.55);
        assert!(c < -1.0, "across from the rows: c {c}");
        assert_eq!(
            v.is_nan(),
            raw < 0.0,
            "across from the rows: v {v}, raw {raw}"
        );
        // A fourth row at phase 0: phase 0 has two rows, a third none spare.
        let four = [
            (0.0, 100.3, 1.0),
            (third, 99.1, 1.0),
            (2.0 * third, 100.8, 1.0),
            (0.0, 98.6, 1.0),
        ];
        let g = gram_of(&four);
        let (v, _, c) = var_and_share(&g, third);
        assert!(
            c.abs() <= PIVOT && v.is_nan(),
            "one row's phase: v {v}, c {c}"
        );
        let (v, _, c) = var_and_share(&g, 0.0);
        assert!((c - 0.5).abs() < 1e-12, "two rows' phase: c {c}");
        // The two rows at phase 0 differ by 1.7: the fit there is their mean,
        // and the variance their mean square about it.
        assert!((v - 0.85f64.powi(2)).abs() < 1e-9, "two rows' phase: v {v}");
        // A fourth row at another phase, its weight decayed from 1 to 1e-30:
        // the variance is read while the row has weight that counts, and
        // withheld once `c(φ)` is rounding.
        for (w4, read) in [(1.0, true), (1e-2, true), (1e-8, true), (1e-30, false)] {
            let mut rows = four;
            rows[3] = (0.1, 103.0, w4);
            let (v, raw, c) = var_and_share(&gram_of(&rows), third);
            assert_eq!(c.abs() > PIVOT, read, "fourth weight {w4}: c {c}");
            assert_eq!(v.is_nan(), !read, "fourth weight {w4}: v {v}, c {c}");
            // At 1e-30 the variance before it is withheld is rounding (5.6e-16
            // on arm64 macOS, of either sign by platform), which was read.
            if !read {
                assert!(raw.abs() < 1e-12, "fourth weight {w4}: {raw}");
            }
        }
    }

    /// `c(φ)` is the share of the rows' noise variance the variance keeps:
    /// under rows of equal noise `σ²` about a fixed curve, `E v(φ) = c(φ)
    /// σ²`. Seven rows at fixed random phases and weights, read at 0.2,
    /// over 20,000 draws of unit noise (`v` has a standard deviation near
    /// its mean, so the mean is within 0.01 at five standard errors).
    #[test]
    fn the_mean_variance_is_the_residual_share_of_the_noise() {
        let mut s = 7u64;
        let mut u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let phases: Vec<f64> = (0..7).map(|_| u()).collect();
        let weights: Vec<f64> = (0..7).map(|_| u() + 0.2).collect();
        let (mut total, draws) = (0.0, 20_000);
        let mut c = f64::NAN;
        for _ in 0..draws {
            let rows: Vec<_> = (0..7)
                .map(|i| {
                    // Box-Muller: unit normal noise about a level of 10.
                    let e = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                    (phases[i], 10.0 + e, weights[i])
                })
                .collect();
            let (_, v, share) = var_and_share(&gram_of(&rows), 0.2);
            total += v;
            c = share;
        }
        let mean = total / f64::from(draws);
        assert!((mean - c).abs() < 0.01, "mean v {mean} against c {c}");
    }
}
