//! The arithmetic of a cumulative-link row, and the penalized batch fit of
//! a refit's buffer (`ordinal`'s module docs state both).
//!
//! Coordinates: the thresholds `θ_0 < … < θ_{q−1}` (`q = C − 1`), then the
//! slopes `β_0 … β_{k−1}`; a Gram is packed lower, row by row, in these
//! coordinates. The parameters are stored as statsmodels stores them, `a_0
//! = θ_0` and `a_j = ln(θ_j − θ_{j−1})`, then `β`, so a threshold can never
//! pass the next: a step solved in `θ` moves each increment by a factor
//! `exp(Δ(θ_j − θ_{j−1}) / (θ_j − θ_{j−1}))` ([`apply_step`]), the first
//! order of the additive move, which a gap that would close shrinks rather
//! than crosses.

use super::link::OrdinalLink;

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
pub(crate) fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// The thresholds `θ` from the stored `a` (the module docs), into `out`.
#[inline]
pub(crate) fn thresholds_into(a: &[f64], out: &mut Vec<f64>) {
    out.clear();
    let mut t = 0.0;
    for (j, &aj) in a.iter().enumerate() {
        t = if j == 0 { aj } else { t + aj.exp() };
        out.push(t);
    }
}

/// One row's categories at a linear predictor `η`: each category's
/// probability `p_c` and the two ratios its scores are made of, `A_c =
/// f(θ_{c−1} − η)/p_c` (0 for the lowest) and `B_c = f(θ_c − η)/p_c` (0 for
/// the highest), all formed in logarithms (`link`'s module docs).
#[derive(Debug, Clone, Default)]
pub(crate) struct Cats {
    pub logp: Vec<f64>,
    pub p: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    lf: Vec<f64>,
    ls: Vec<f64>,
    ld: Vec<f64>,
}

impl Cats {
    /// Fill the categories at thresholds `theta` and `eta`. A category
    /// whose probability is 0 in the doubles (thresholds met, or a tail past
    /// the underflow) reads `p = A = B = 0`: it carries no information, and
    /// a row observed in it is one the model cannot score ([`Self::scored`]).
    pub(crate) fn eval(&mut self, link: OrdinalLink, theta: &[f64], eta: f64) {
        let q = theta.len();
        let nc = q + 1;
        self.lf.clear();
        self.ls.clear();
        self.ld.clear();
        for &t in theta {
            let (lf, ls, ld) = link.logs(t - eta);
            self.lf.push(lf);
            self.ls.push(ls);
            self.ld.push(ld);
        }
        self.logp.clear();
        self.p.clear();
        self.a.clear();
        self.b.clear();
        for c in 0..nc {
            let lp = if c == 0 {
                self.lf[0]
            } else if c == q {
                self.ls[q - 1]
            } else {
                let (lo, hi) = (c - 1, c);
                if theta[lo] - eta >= 0.0 {
                    // Both in the upper tail: `S(a) − S(b)`.
                    self.ls[lo] + (-(self.ls[hi] - self.ls[lo]).exp_m1()).ln()
                } else if theta[hi] - eta <= 0.0 {
                    // Both in the lower tail: `F(b) − F(a)`.
                    self.lf[hi] + (-(self.lf[lo] - self.lf[hi]).exp_m1()).ln()
                } else {
                    // Astride: `1 − F(a) − S(b)`, each under a half.
                    (1.0 - self.lf[lo].exp() - self.ls[hi].exp()).ln()
                }
            };
            if lp.is_finite() {
                let a = if c == 0 {
                    0.0
                } else {
                    (self.ld[c - 1] - lp).exp()
                };
                let b = if c == q { 0.0 } else { (self.ld[c] - lp).exp() };
                self.logp.push(lp);
                self.p.push(lp.exp());
                self.a.push(a);
                self.b.push(b);
            } else {
                self.logp.push(f64::NEG_INFINITY);
                self.p.push(0.0);
                self.a.push(0.0);
                self.b.push(0.0);
            }
        }
    }

    /// Whether a row observed in category `c` can be scored: its
    /// probability a positive double and its ratios finite.
    #[inline]
    pub(crate) fn scored(&self, c: usize) -> bool {
        self.logp[c].is_finite() && self.a[c].is_finite() && self.b[c].is_finite()
    }

    /// The score of category `c` on `(θ, η)`, added at `scale` into `g`'s
    /// thresholds and returned for `η`: `∂ ln p_c/∂θ_c = B_c`, `∂ ln
    /// p_c/∂θ_{c−1} = −A_c`, `∂ ln p_c/∂η = A_c − B_c`.
    #[inline]
    pub(crate) fn score_theta(&self, c: usize, scale: f64, g: &mut [f64]) -> f64 {
        let q = self.p.len() - 1;
        if c < q {
            g[c] += scale * self.b[c];
        }
        if c > 0 {
            g[c - 1] -= scale * self.a[c];
        }
        self.a[c] - self.b[c]
    }
}

/// The expected information of one row on `(θ, η)` from its categories
/// ([`Cats`]), added at weight `w` into the packed Gram `gram` of `q + k`
/// coordinates, `η = x'β + o` mapping `η` onto the slopes:
///
/// ```text
/// E_θθ[j, j]   = p_j B_j² + p_{j+1} A_{j+1}²
/// E_θθ[j, j+1] = −p_{j+1} A_{j+1} B_{j+1}
/// E_θη[j]      = p_j B_j (A_j − B_j) − p_{j+1} A_{j+1} (A_{j+1} − B_{j+1})
/// E_ηη         = Σ_c p_c (A_c − B_c)²
/// I            = [E_θθ, E_θη x'; x E_ηθ, E_ηη x x']
/// ```
pub(crate) fn add_info(cats: &Cats, x: &[f64], w: f64, gram: &mut [f64]) {
    let q = cats.p.len() - 1;
    let (p, a, b) = (&cats.p, &cats.a, &cats.b);
    let mut e_hh = 0.0;
    for c in 0..=q {
        let d = a[c] - b[c];
        e_hh += p[c] * d * d;
    }
    for j in 0..q {
        gram[at(j, j)] += w * (p[j] * b[j] * b[j] + p[j + 1] * a[j + 1] * a[j + 1]);
        if j + 1 < q {
            gram[at(j + 1, j)] -= w * (p[j + 1] * a[j + 1] * b[j + 1]);
        }
        let e_th = p[j] * b[j] * (a[j] - b[j]) - p[j + 1] * a[j + 1] * (a[j + 1] - b[j + 1]);
        let we = w * e_th;
        for (i, &xi) in x.iter().enumerate() {
            gram[at(q + i, j)] += we * xi;
        }
    }
    let we = w * e_hh;
    for (i, &xi) in x.iter().enumerate() {
        let wx = we * xi;
        let row = at(q + i, q);
        for (l, &xl) in x[..=i].iter().enumerate() {
            gram[row + l] += wx * xl;
        }
    }
}

/// Expected information `I_0` of one row at uniform `1/C` class shares
/// (`p_j = (j + 1) / C`, `f_j = f(F⁻¹(p_j))`, `f_{-1} = f_q = 0`), added at
/// weight `w` into the packed lower triangle `gram` of `q + k` coordinates
/// without heap allocations:
///
/// ```text
/// E_θθ[j, j]   = 2 C f_j²
/// E_θθ[j+1, j] = −C f_j f_{j+1}
/// E_θη[j]      = C f_j (f_{j−1} − 2 f_j + f_{j+1})
/// E_ηη         = C Σ_{c=0}^{C−1} (f_{c−1} − f_c)²
/// ```
pub(super) fn add_uniform_info(link: OrdinalLink, q: usize, x: &[f64], w: f64, gram: &mut [f64]) {
    let c_f = (q + 1) as f64;
    let wc = w * c_f;
    let f_at = |j: usize| link.uniform_density((j + 1) as f64 / c_f);
    let mut f_prev = 0.0;
    let mut f_cur = if q > 0 { f_at(0) } else { 0.0 };
    let mut e_hh = f_cur * f_cur;
    for j in 0..q {
        let f_next = if j + 1 < q { f_at(j + 1) } else { 0.0 };
        gram[at(j, j)] += 2.0 * wc * f_cur * f_cur;
        if j + 1 < q {
            gram[at(j + 1, j)] -= wc * f_cur * f_next;
        }
        let we = wc * f_cur * (f_prev - 2.0 * f_cur + f_next);
        for (i, &xi) in x.iter().enumerate() {
            gram[at(q + i, j)] += we * xi;
        }
        let df = f_cur - f_next;
        e_hh += df * df;
        f_prev = f_cur;
        f_cur = f_next;
    }
    let we = wc * e_hh;
    for (i, &xi) in x.iter().enumerate() {
        let wx = we * xi;
        let row = at(q + i, q);
        for (l, &xl) in x[..=i].iter().enumerate() {
            gram[row + l] += wx * xl;
        }
    }
}

/// `b' I_0 b` for the uniform-share expected information [`add_uniform_info`]:
/// `C Σ_{c=0}^{C−1} (f_c (b[c] − deta) − f_{c−1} (b[c−1] − deta))²` with
/// `f_{-1} = f_q = 0`, streamed in stack locals with zero allocations.
pub(super) fn uniform_quad(link: OrdinalLink, q: usize, deta: f64, b: &[f64]) -> f64 {
    let c_f = (q + 1) as f64;
    let mut prev = 0.0;
    let mut sum = 0.0;
    for (j, &bj) in b[..q].iter().enumerate() {
        let f_j = link.uniform_density((j + 1) as f64 / c_f);
        let cur = f_j * (bj - deta);
        let d = cur - prev;
        sum += d * d;
        prev = cur;
    }
    sum += prev * prev;
    c_f * sum
}

/// Category `c`'s full score on `(θ, β)` at its row's features `x`, into
/// `out` (`q + k`).
pub(crate) fn full_score(cats: &Cats, c: usize, x: &[f64], out: &mut Vec<f64>) {
    let q = cats.p.len() - 1;
    out.clear();
    out.resize(q + x.len(), 0.0);
    let se = cats.score_theta(c, 1.0, out);
    for (o, &xi) in out[q..].iter_mut().zip(x) {
        *o = se * xi;
    }
}

/// The prior every fit carries (`ordinal`'s module docs, *The prior*): in
/// the objective, `kappa[c]` pseudo-rows of class `c` at the features' mean
/// `mean` and the offsets' mean `offset` (the top-up, a floor on each
/// class's own weight) and the slopes' ridge `age · ridge_i β_i²/2`; in the
/// solve's matrix `P`, `rows` pseudo-rows in all at the mean row, the
/// top-up's by their own curvature `O_c` and the rest, `rows − Σ κ_c`, by
/// their expected information `I_0` at uniform `1/C` class shares, and the
/// ridge whole.
pub(crate) struct Prior<'a> {
    pub kappa: &'a [f64],
    pub rows: f64,
    pub mean: &'a [f64],
    pub offset: f64,
    pub ridge: &'a [f64],
    pub age: f64,
}

impl Prior<'_> {
    pub(crate) fn eta(&self, beta: &[f64]) -> f64 {
        self.mean
            .iter()
            .zip(beta)
            .fold(self.offset, |s, (m, b)| s + m * b)
    }

    /// The top-up's pseudo-rows, `K = Σ κ_c`.
    pub(crate) fn top_up(&self) -> f64 {
        self.kappa.iter().sum()
    }

    /// Whether every class the top-up holds has a probability at the mean
    /// row under `(θ, β)`: where one has none [`Self::log`] is `−∞`, and
    /// [`Self::grad_into`] passes the class over.
    pub(crate) fn scored(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
    ) -> bool {
        if self.top_up() <= 0.0 {
            return true;
        }
        cats.eval(link, theta, self.eta(beta));
        self.kappa
            .iter()
            .enumerate()
            .all(|(c, &k)| k <= 0.0 || cats.scored(c))
    }

    /// The prior's log density, up to a constant: `−∞` where a class the
    /// top-up holds has no probability at the mean row.
    pub(crate) fn log(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
    ) -> f64 {
        let mut s = 0.0;
        if self.top_up() > 0.0 {
            cats.eval(link, theta, self.eta(beta));
            for (lp, &k) in cats.logp.iter().zip(self.kappa) {
                if k > 0.0 {
                    s += k * lp;
                }
            }
        }
        let mut r = 0.0;
        for (p, b) in self.ridge.iter().zip(beta) {
            r += p * b * b;
        }
        s - 0.5 * self.age * r
    }

    /// The prior's gradient on `(θ, β)`, added at `scale` into `g`.
    pub(crate) fn grad_into(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
        scale: f64,
        g: &mut [f64],
    ) {
        if scale == 0.0 {
            return;
        }
        let q = theta.len();
        let mut se = 0.0;
        if self.top_up() > 0.0 {
            cats.eval(link, theta, self.eta(beta));
            for (c, &k) in self.kappa.iter().enumerate() {
                if k > 0.0 {
                    se += scale * k * cats.score_theta(c, scale * k, g);
                }
            }
        }
        let a = scale * self.age;
        for ((gi, &mi), (&ri, &bi)) in g[q..]
            .iter_mut()
            .zip(self.mean)
            .zip(self.ridge.iter().zip(beta))
        {
            *gi += se * mi - a * ri * bi;
        }
    }

    /// The solve's matrix `P`, added into the packed `h`: the top-up's
    /// pseudo-rows by their own curvature `O_c` at the mean row, the rest
    /// of the `rows` by their expected information `I_0` at uniform `1/C`
    /// class shares (so the damping never vanishes when the fit is extreme at
    /// `x̄`), and the ridge's diagonal whole.
    pub(crate) fn info_into(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
        h: &mut [f64],
    ) {
        let q = theta.len();
        let top = self.top_up();
        let rest = self.rows - top;
        if rest > 0.0 {
            add_uniform_info(link, q, self.mean, rest, h);
        }
        if top > 0.0 {
            let eta = self.eta(beta);
            cats.eval(link, theta, eta);
            self.add_observed(link, theta, eta, cats, h);
        }
        for (i, &r) in self.ridge.iter().enumerate() {
            h[at(q + i, q + i)] += r;
        }
    }

    /// The objective's own curvature, added into the packed `h`: the
    /// top-up's `Σ κ_c O_c` and the ridge at its age. The commit rules read
    /// the prior's share of a batch fit by it (`ordinal`'s module docs, *The
    /// start*).
    pub(crate) fn objective_info_into(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
        h: &mut [f64],
    ) {
        let q = theta.len();
        if self.top_up() > 0.0 {
            let eta = self.eta(beta);
            cats.eval(link, theta, eta);
            self.add_observed(link, theta, eta, cats, h);
        }
        for (i, &r) in self.ridge.iter().enumerate() {
            h[at(q + i, q + i)] += self.age * r;
        }
    }

    /// `b'Pb` for the solve's matrix `P` ([`Self::info_into`]), the
    /// thresholds' part of `b` in `b[..q]` and the slopes' in `b[q..]`.
    pub(crate) fn quad(
        &self,
        link: OrdinalLink,
        theta: &[f64],
        beta: &[f64],
        cats: &mut Cats,
        b: &[f64],
    ) -> f64 {
        let q = theta.len();
        let deta: f64 = self.mean.iter().zip(&b[q..]).map(|(m, v)| m * v).sum();
        let top = self.top_up();
        let rest = self.rows - top;
        let mut s = if rest > 0.0 {
            rest * uniform_quad(link, q, deta, b)
        } else {
            0.0
        };
        if top > 0.0 {
            let eta = self.eta(beta);
            cats.eval(link, theta, eta);
            for (c, &k) in self.kappa.iter().enumerate() {
                if k > 0.0 {
                    s += k * observed_along(link, theta, eta, cats, c, deta, b);
                }
            }
        }
        for (i, &r) in self.ridge.iter().enumerate() {
            s += r * b[q + i] * b[q + i];
        }
        s
    }

    /// `Σ κ_c O_c` at the mean row (`cats` evaluated there, at `eta`),
    /// added into the packed `h`.
    fn add_observed(&self, link: OrdinalLink, theta: &[f64], eta: f64, cats: &Cats, h: &mut [f64]) {
        for (c, &k) in self.kappa.iter().enumerate() {
            if k > 0.0 {
                add_observed_row(link, theta, eta, cats, c, self.mean, k, h);
            }
        }
    }
}

/// For the probit's lower tail `u <= -8.0` (`z = -u >= 8.0`): returns
/// `(b0, cf, b0 * cf)` where `b0 = φ(u)/Φ(u) = z + cf` and
/// `b0 * (b0 + u) = b0 * cf` (strictly positive, zero cancellation),
/// using Laplace's continued fraction for the Mills ratio
/// `Φ(-z)/φ(z) = 1 / (z + 1/(z + 2/(z + ...)))`.
#[inline]
fn inv_mills_neg(u: f64) -> (f64, f64, f64) {
    let z = -u;
    if z > 1e8 {
        return (z, 1.0 / z, 1.0);
    }
    let mut cf = 0.0;
    for k in (1..=20).rev() {
        cf = k as f64 / (z + cf);
    }
    let b0 = z + cf;
    (b0, cf, b0 * cf)
}

/// Probit middle-class `(alpha, beta, ab)` in the lower tail `u_a < u_b < -8.0`
/// with `d * |mid| >= 1.0` (`delta = 0.5 * d * (u_a + u_b) <= -1.0`), free of
/// `z²` cancellation.
#[inline]
fn probit_observed_lower_tail(u_a: f64, u_b: f64) -> (f64, f64, f64) {
    let d = u_b - u_a;
    let (a0, cf_a, _) = inv_mills_neg(u_a);
    let (b0, _, b0_d) = inv_mills_neg(u_b);
    let delta = 0.5 * d * (u_a + u_b);
    let ed = delta.exp();
    if ed == 0.0 {
        return (0.0, b0_d, 0.0);
    }
    // `q = Φ(u_a)/Φ(u_b) = (φ(u_a)/φ(u_b)) * (b0 / a0) = e^delta * (b0 / a0)`.
    let dlf = delta + (b0 / a0).ln();
    let q = dlf.exp();
    let omq = -dlf.exp_m1();
    let inv_omq2 = 1.0 / (omq * omq);
    let alpha = ed * (b0 * d - b0_d + q * (b0 * cf_a)) * inv_omq2;
    let beta = (b0_d - q * (b0 * d + b0 * cf_a)) * inv_omq2;
    let b = b0 / omq;
    let a = ed * b;
    (alpha, beta, a * b)
}

/// Probit middle-class `(alpha, beta, ab)` for `0 < c < q` across narrow
/// intervals, both tails, and the middle.
fn probit_observed_mid(u_a: f64, u_b: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let d = u_b - u_a;
    if d <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mid = 0.5 * (u_a + u_b);
    if d * mid.abs().max(1.0) < 1.0 {
        // 8-point Gauss-Legendre on `[-1, 1]` (4 symmetric positive pairs):
        // `I_0 = ∫ g(s) ds`, `I_± = ∫ (1 ± s) g(s) ds` with
        // `g(s) = exp(-mid * h * s - h² s² / 2)`, `h = d / 2`.
        // Strictly positive integrands, zero cancellation for arbitrarily small `d`.
        const GL8: [(f64, f64); 4] = [
            (0.183_434_642_495_649_8, 0.362_683_783_378_362),
            (0.525_532_409_916_329, 0.313_706_645_877_887_3),
            (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
            (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
        ];
        let h = 0.5 * d;
        let (mut i0, mut ip, mut im) = (0.0, 0.0, 0.0);
        for &(s, wt) in &GL8 {
            let hs = h * s;
            let q2 = -0.5 * hs * hs;
            let mh = mid * hs;
            let gp = wt * (-mh + q2).exp();
            let gm = wt * (mh + q2).exp();
            i0 += gp + gm;
            ip += gp * (1.0 + s) + gm * (1.0 - s);
            im += gp * (1.0 - s) + gm * (1.0 + s);
        }
        let mh = mid * h;
        let h2 = -0.5 * h * h;
        let ea = (mh + h2).exp();
        let eb = (-mh + h2).exp();
        let inv = 1.0 / (i0 * i0);
        let hi0 = h * i0;
        return (ea * ip * inv, eb * im * inv, (-h * h).exp() / (hi0 * hi0));
    }
    if u_b < -8.0 {
        return probit_observed_lower_tail(u_a, u_b);
    }
    if u_a > 8.0 {
        let (beta, alpha, ab) = probit_observed_lower_tail(-u_b, -u_a);
        return (alpha, beta, ab);
    }
    let ab = a * b;
    let alpha = if a > 0.0 { a * (a - u_a) - ab } else { 0.0 };
    let beta = if b > 0.0 { b * (b + u_b) - ab } else { 0.0 };
    (alpha, beta, ab)
}

/// Class `c`'s own curvature at a row, `O_c = −∇² ln p_c` on `(θ, β)`
/// (`cats` at the row's `eta`), as the strictly positive cancellation-free
/// decomposition `(alpha, beta, ab)` of
///
/// ```text
/// O_c = alpha j_a j_a' + beta j_b j_b' + ab (j_b − j_a)(j_b − j_a)'
/// ```
///
/// where `j_a = e_{c−1} − x`, `j_b = e_c − x` (`j_b − j_a = e_c − e_{c−1}`),
/// `alpha = A (A − B + r(u_a)) > 0` (`c > 0`), `beta = B (B − A − r(u_b)) > 0`
/// (`c < q`), and `ab = A B` (`0 < c < q`), with `A = f(u_a)/p_c`,
/// `B = f(u_b)/p_c` ([`Cats`]) and `r = f'/f`; a side the class does not have,
/// or an unscored class (`!logp.is_finite()`), reads 0. Positive semi-definite
/// for a log-concave `f` (Pratt 1981), and free of catastrophic cancellation
/// in every tail and narrow interval.
pub(super) fn observed(
    link: OrdinalLink,
    theta: &[f64],
    eta: f64,
    cats: &Cats,
    c: usize,
) -> (f64, f64, f64) {
    if !cats.logp[c].is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let q = theta.len();
    let (a, b) = (cats.a[c], cats.b[c]);
    match link {
        OrdinalLink::Logit => {
            let alpha = if c > 0 {
                link.logs(theta[c - 1] - eta).2.exp()
            } else {
                0.0
            };
            let beta = if c < q {
                link.logs(theta[c] - eta).2.exp()
            } else {
                0.0
            };
            let ab = if c > 0 && c < q { a * b } else { 0.0 };
            (alpha, beta, ab)
        }
        OrdinalLink::Cloglog => {
            if c == q {
                ((theta[q - 1] - eta).exp(), 0.0, 0.0)
            } else if c == 0 {
                let x = (theta[0] - eta).exp();
                if x == 0.0 || !x.is_finite() {
                    return (0.0, 0.0, 0.0);
                }
                let beta = if x >= 1.0 {
                    b * (b + (x - 1.0))
                } else {
                    let b_dir = x / x.exp_m1();
                    let (mut s, mut term) = (0.0, 1.0);
                    for n in 0..25 {
                        let d = (n + 2) as f64;
                        let add = (n + 1) as f64 * term / d;
                        s += add;
                        if add <= 1e-17 * s {
                            break;
                        }
                        term *= x / d;
                    }
                    b_dir * ((x * b_dir) * s)
                };
                (0.0, beta, 0.0)
            } else {
                let u_a = theta[c - 1] - eta;
                let u_b = theta[c] - eta;
                let ex = u_a.exp();
                let delta = if u_b - u_a < 1.0 {
                    ex * (u_b - u_a).exp_m1()
                } else {
                    u_b.exp() - ex
                };
                if delta == 0.0 {
                    return (0.0, 0.0, 0.0);
                }
                if !delta.is_finite() || delta >= 40.0 {
                    let beta = if delta.is_finite() {
                        b * (delta - 1.0)
                    } else {
                        0.0
                    };
                    (a, beta, a * b)
                } else if delta >= 1.0 {
                    let qm = 1.0 / delta.exp_m1();
                    let phi1 = 1.0 - delta * qm;
                    let phi2 = delta * (1.0 + qm) - 1.0;
                    (a * phi1, b * phi2, a * b)
                } else {
                    let em = delta.exp_m1();
                    let a_dir = ex / (-(-delta).exp_m1());
                    let b_dir = u_b.exp() / em;
                    let scale = delta * (delta / em);
                    let (mut s1, mut s2, mut term) = (0.0, 0.0, 1.0);
                    for n in 0..25 {
                        let d = (n + 2) as f64;
                        let c1 = term / d;
                        let c2 = (n + 1) as f64 * c1;
                        s1 += c1;
                        s2 += c2;
                        if c2 <= 1e-17 * s2 {
                            break;
                        }
                        term *= delta / d;
                    }
                    (a_dir * scale * s1, b_dir * scale * s2, a_dir * b_dir)
                }
            }
        }
        OrdinalLink::Probit => {
            if c == 0 {
                let u_b = theta[0] - eta;
                let beta = if u_b < -8.0 {
                    inv_mills_neg(u_b).2
                } else {
                    b * (b + u_b)
                };
                (0.0, beta, 0.0)
            } else if c == q {
                let u_a = theta[q - 1] - eta;
                let alpha = if u_a > 8.0 {
                    inv_mills_neg(-u_a).2
                } else {
                    a * (a - u_a)
                };
                (alpha, 0.0, 0.0)
            } else {
                probit_observed_mid(theta[c - 1] - eta, theta[c] - eta, a, b)
            }
        }
    }
}

/// Add `w O_c` ([`observed`]) for class `c` at features `x` into the packed
/// lower triangle `h` in `O(k²)` operations.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_observed_row(
    link: OrdinalLink,
    theta: &[f64],
    eta: f64,
    cats: &Cats,
    c: usize,
    x: &[f64],
    w: f64,
    h: &mut [f64],
) {
    let q = theta.len();
    let (alpha, beta, ab) = observed(link, theta, eta, cats, c);
    if c > 0 {
        h[at(c - 1, c - 1)] += w * (alpha + ab);
        let wa = w * alpha;
        for (i, &xi) in x.iter().enumerate() {
            h[at(q + i, c - 1)] -= wa * xi;
        }
    }
    if c < q {
        h[at(c, c)] += w * (beta + ab);
        let wb = w * beta;
        for (i, &xi) in x.iter().enumerate() {
            h[at(q + i, c)] -= wb * xi;
        }
    }
    if c > 0 && c < q {
        h[at(c, c - 1)] -= w * ab;
    }
    let we = w * (alpha + beta);
    for (i, &xi) in x.iter().enumerate() {
        let wx = we * xi;
        let row = at(q + i, q);
        for (l, &xl) in x[..=i].iter().enumerate() {
            h[row + l] += wx * xl;
        }
    }
}

/// `d'O_c d` ([`observed`]), the slopes' part of `d` moving the row's index
/// by `deta`: `alpha da² + beta db² + ab (d_c − d_{c−1})²`, a sum of three
/// non-negative squares.
pub(super) fn observed_along(
    link: OrdinalLink,
    theta: &[f64],
    eta: f64,
    cats: &Cats,
    c: usize,
    deta: f64,
    d: &[f64],
) -> f64 {
    let q = theta.len();
    let (alpha, beta, ab) = observed(link, theta, eta, cats, c);
    let da = if c > 0 { d[c - 1] - deta } else { 0.0 };
    let db = if c < q { d[c] - deta } else { 0.0 };
    let dg = if c > 0 && c < q { d[c] - d[c - 1] } else { 0.0 };
    alpha * da * da + beta * db * db + ab * dg * dg
}

/// A step `t Δ` solved in `θ`, mapped to the stored parameters (the module
/// docs): the first threshold moved by `t Δθ_0`, the slopes by `t Δβ`, and
/// each increment `g = e^{a_j}` asked to move by `δ = t (Δθ_j − Δθ_{j−1})`
///
/// ```text
/// g' = g + δ             δ ≥ 0     (the move itself)
/// g' = g exp(δ / g)      δ < 0     (a barrier: it shrinks, never crosses)
/// ```
///
/// which is C¹ at `δ = 0`. The barrier on the opening side would grow a gap
/// by `e^(δ/g)`: a gap of 0.01 asked to open by 0.5 became `0.01 e^50`, and
/// a fit whose information had faded under a short half-life, or over a
/// long clock gap, sent its thresholds to `inf`.
pub(crate) fn apply_step(params: &[f64], d: &[f64], q: usize, t: f64, out: &mut Vec<f64>) {
    out.clear();
    out.extend_from_slice(params);
    if q > 0 {
        out[0] += t * d[0];
    }
    for j in 1..q {
        let delta = t * (d[j] - d[j - 1]);
        let ratio = delta / params[j].exp();
        out[j] += if ratio >= 0.0 { ratio.ln_1p() } else { ratio };
    }
    for (o, di) in out[q..].iter_mut().zip(&d[q..]) {
        *o += t * di;
    }
}

/// Cholesky factor of the packed `h` (`m` coordinates) into `l`, each
/// pivot against its own diagonal (`expectile`'s floor): `false` where it
/// has none.
#[inline]
pub(crate) fn factor(h: &[f64], m: usize, l: &mut Vec<f64>) -> bool {
    crate::expectile::chol_factor_floor::<true>(h, m, l)
}

/// `L⁻¹ v` in place, `l` a packed lower factor.
pub(crate) fn forward(l: &[f64], v: &mut [f64]) {
    let m = v.len();
    for i in 0..m {
        let mut s = v[i];
        for j in 0..i {
            s -= l[at(i, j)] * v[j];
        }
        v[i] = s / l[at(i, i)];
    }
}

/// `(L Lᵀ)⁻¹ v` in place.
pub(crate) fn solve(l: &[f64], v: &mut [f64]) {
    forward(l, v);
    backward(l, v);
}

/// `L⁻ᵀ v` in place, `l` a packed lower factor.
pub(crate) fn backward(l: &[f64], v: &mut [f64]) {
    let m = v.len();
    for i in (0..m).rev() {
        let mut s = v[i];
        for j in i + 1..m {
            s -= l[at(j, i)] * v[j];
        }
        v[i] = s / l[at(i, i)];
    }
}

/// The most passes a batch fit takes; one that takes them all is not
/// converged, and is counted in the model's `solve_failures`.
pub(crate) const FIT_PASSES: u32 = 100;

/// The halvings a pass tries before its step is at the rounding.
const HALVINGS: u32 = 40;

/// The Newton decrement `g'H⁻¹g`, per unit of the fit's weight, at which a
/// fit stops: above the rounding of a gradient summed over its rows
/// (`1e-32` of their weight). The stop is itself a comparison of a
/// rounded value: the decrement there carries about `1e-5` of relative
/// noise between platforms, so a fit within that of the line (about `4e-6`
/// of fits, the decrement falling some 25 a pass) can stop a pass apart,
/// about `1e-10` relative in the fit.
pub(crate) const DECREMENT_STOP: f64 = 1e-20;

/// The decrement per unit of weight below which a fit whose step no longer
/// moves it, or whose every halving lets its objective fall, is converged:
/// a standard error's `1e-5` in every direction. Below it a step is judged
/// by the objective's slope, not its value ([`Problem::fit`]); the
/// objective's own rounding bites from about `1e-15`, five decades below.
const DECREMENT_CONVERGED: f64 = 1e-10;

/// A buffer's rows, each `[x (k), o (where offset), y, w, D]`, read at the
/// decayed weights `v`, with the prior.
pub(crate) struct Problem<'a> {
    pub link: OrdinalLink,
    pub q: usize,
    pub k: usize,
    pub offset: bool,
    pub rows: &'a [f64],
    pub width: usize,
    pub v: &'a [f64],
    pub prior: Prior<'a>,
    /// A sliding buffer's frozen rows ([`Frozen`]), where it slides.
    pub frozen: Option<Frozen<'a>>,
}

/// A sliding buffer's frozen rows (`ordinal`'s module docs, *The slide*):
/// their information `G_f`, packed lower in `φ = (θ, β)`, and `h_f`, which
/// stand for their log-likelihood as the quadratic `h_f'φ − ½ φ'G_f φ`
/// beside the rows held, its gradient `h_f − G_f φ`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frozen<'a> {
    pub gram: &'a [f64],
    pub score: &'a [f64],
}

impl Frozen<'_> {
    /// `h_f'φ − ½ φ'G_f φ`.
    pub(crate) fn value(&self, phi: &[f64]) -> f64 {
        let lin: f64 = self.score.iter().zip(phi).map(|(h, p)| h * p).sum();
        lin - 0.5 * quad(self.gram, phi)
    }

    /// `h_f − G_f φ`, added into `g`.
    pub(crate) fn grad_into(&self, phi: &[f64], g: &mut [f64]) {
        for (i, gi) in g.iter_mut().enumerate() {
            *gi += self.score[i] - sym_row(self.gram, i, phi);
        }
    }
}

/// `(S v)_i` for the packed symmetric `s`.
pub(crate) fn sym_row(s: &[f64], i: usize, v: &[f64]) -> f64 {
    v.iter()
        .enumerate()
        .map(|(j, vj)| s[if j <= i { at(i, j) } else { at(j, i) }] * vj)
        .sum()
}

/// `v'Sv` for the packed symmetric `s`.
pub(crate) fn quad(s: &[f64], v: &[f64]) -> f64 {
    let mut q = 0.0;
    for i in 0..v.len() {
        let mut off = 0.0;
        for j in 0..i {
            off += s[at(i, j)] * v[j];
        }
        q += v[i] * (s[at(i, i)] * v[i] + 2.0 * off);
    }
    q
}

/// The thresholds of `params` beside its slopes: `φ = (θ, β)`.
pub(crate) fn phi_of(params: &[f64], q: usize) -> Vec<f64> {
    let mut phi = Vec::with_capacity(params.len());
    thresholds_into(&params[..q], &mut phi);
    phi.extend_from_slice(&params[q..]);
    phi
}

/// What a batch fit found.
#[derive(Debug, Clone)]
pub(crate) struct Fitted {
    pub params: Vec<f64>,
    /// The rows' information at `params`, packed, the frozen rows' `G_f`
    /// with it where the buffer slides (the prior's not in it).
    pub gram: Vec<f64>,
    pub passes: u32,
    pub converged: bool,
}

impl Problem<'_> {
    pub(crate) fn m(&self) -> usize {
        self.q + self.k
    }

    /// Row `i`'s features, linear predictor at `beta` and class.
    #[inline]
    pub(crate) fn row(&self, i: usize, beta: &[f64]) -> (&[f64], f64, usize) {
        let r = &self.rows[i * self.width..(i + 1) * self.width];
        let x = &r[..self.k];
        let o = if self.offset { r[self.k] } else { 0.0 };
        let y = r[self.k + usize::from(self.offset)] as usize;
        let eta = x.iter().zip(beta).fold(o, |s, (a, b)| s + a * b);
        (x, eta, y)
    }

    pub(crate) fn n(&self) -> usize {
        self.v.len()
    }

    /// The penalized log-likelihood at `params`: `−∞` where a row's class
    /// has probability 0 in the doubles, so no step is taken to such a
    /// point. Passing the row over instead rewarded a step that emptied
    /// its class: the thresholds closed on each other until every row of
    /// the middle classes was passed over (a cloglog stream of 100,000
    /// rows, its start ended at its room on thresholds 0 apart).
    pub(crate) fn objective(&self, params: &[f64], theta: &mut Vec<f64>, cats: &mut Cats) -> f64 {
        thresholds_into(&params[..self.q], theta);
        let beta = &params[self.q..];
        let mut s = 0.0;
        for i in 0..self.n() {
            if self.v[i] == 0.0 {
                continue;
            }
            let (_, eta, y) = self.row(i, beta);
            cats.eval(self.link, theta, eta);
            if !cats.scored(y) {
                return f64::NEG_INFINITY;
            }
            s += self.v[i] * cats.logp[y];
        }
        if let Some(f) = &self.frozen {
            let mut phi = theta.clone();
            phi.extend_from_slice(beta);
            s += f.value(&phi);
        }
        s + self.prior.log(self.link, theta, beta, cats)
    }

    /// The gradient (rows and prior) into `g` and the rows' expected
    /// information into `gram`, at `params`. A row observed in a class of
    /// probability 0 in the doubles cannot be scored there and is passed over
    /// here ([`Cats::scored`]); the objective is `−∞` there, so a step is
    /// taken only to a point where every row scores.
    pub(crate) fn grad_info(
        &self,
        params: &[f64],
        theta: &mut Vec<f64>,
        cats: &mut Cats,
        g: &mut Vec<f64>,
        gram: &mut Vec<f64>,
    ) {
        self.gradient(params, theta, cats, g, Some((gram, false)));
    }

    /// The gradient (rows and prior) into `g` and the rows' observed
    /// curvature `Σ v O_y + G_f` into `h`, at `params`.
    pub(super) fn grad_observed(
        &self,
        params: &[f64],
        theta: &mut Vec<f64>,
        cats: &mut Cats,
        g: &mut Vec<f64>,
        h: &mut Vec<f64>,
    ) {
        self.gradient(params, theta, cats, g, Some((h, true)));
    }

    /// [`Self::grad_info`]'s gradient into `g`, and the rows' expected
    /// information (`observed == false`) or observed curvature
    /// (`observed == true`) into `gram` where given; `false` where a row
    /// passed over could not be scored (the objective is `−∞` at `params`).
    fn gradient(
        &self,
        params: &[f64],
        theta: &mut Vec<f64>,
        cats: &mut Cats,
        g: &mut Vec<f64>,
        mut gram: Option<(&mut Vec<f64>, bool)>,
    ) -> bool {
        let m = self.m();
        g.clear();
        g.resize(m, 0.0);
        if let Some((gram, _)) = gram.as_mut() {
            gram.clear();
            gram.resize(m * (m + 1) / 2, 0.0);
        }
        thresholds_into(&params[..self.q], theta);
        let beta = &params[self.q..];
        let mut scored = true;
        for i in 0..self.n() {
            let v = self.v[i];
            if v == 0.0 {
                continue;
            }
            let (x, eta, y) = self.row(i, beta);
            cats.eval(self.link, theta, eta);
            if !cats.scored(y) {
                scored = false;
                continue;
            }
            let se = v * cats.score_theta(y, v, g);
            for (gi, &xi) in g[self.q..].iter_mut().zip(x) {
                *gi += se * xi;
            }
            if let Some((gram, obs)) = gram.as_mut() {
                if *obs {
                    add_observed_row(self.link, theta, eta, cats, y, x, v, gram);
                } else {
                    add_info(cats, x, v, gram);
                }
            }
        }
        if let Some(f) = &self.frozen {
            let mut phi = theta.clone();
            phi.extend_from_slice(beta);
            f.grad_into(&phi, g);
            if let Some((gram, _)) = gram {
                for (a, b) in gram.iter_mut().zip(f.gram) {
                    *a += b;
                }
            }
        }
        self.prior.grad_into(self.link, theta, beta, cats, 1.0, g);
        scored
    }

    /// The objective's slope `ℓ'(t)` along a step at `cand`, the step `t
    /// Δ` from `params` mapped as [`apply_step`] maps it: the gradient at
    /// `cand` against the step's velocity in `θ`, `Δθ_0` and `Δβ` and each
    /// increment's `δ` (opening) or `δ e^(tδ/g)` (closing), so `ℓ'(0) =
    /// g'Δ`. `−∞` where a row, or a class the top-up holds at the mean
    /// row, has no probability at `cand` (the objective is `−∞` there).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn slope_at(
        &self,
        params: &[f64],
        cand: &[f64],
        d: &[f64],
        theta: &mut Vec<f64>,
        cats: &mut Cats,
        g: &mut Vec<f64>,
        vel: &mut Vec<f64>,
    ) -> f64 {
        if !self.gradient(cand, theta, cats, g, None)
            || !self.prior.scored(self.link, theta, &cand[self.q..], cats)
        {
            return f64::NEG_INFINITY;
        }
        let q = self.q;
        vel.clear();
        vel.extend_from_slice(d);
        for j in 1..q {
            let delta = d[j] - d[j - 1];
            // `e^(tδ/g)` on the closing side, the gap's own ratio.
            let gap = if delta < 0.0 {
                delta * (cand[j] - params[j]).exp()
            } else {
                delta
            };
            vel[j] = vel[j - 1] + gap;
        }
        g.iter().zip(vel.iter()).map(|(a, b)| a * b).sum()
    }

    /// Whether the objective does not fall along a step near the optimum,
    /// `params` to `cand` along `Δ = d` ([`Self::fit`]): `ℓ'(0) + ℓ'(t) > 0`,
    /// `ℓ'(0) = g'Δ = dec`, the trapezoid of its slope, exact for the
    /// quadratic the objective is there.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn near_step_holds(
        &self,
        params: &[f64],
        cand: &[f64],
        d: &[f64],
        dec: f64,
        theta: &mut Vec<f64>,
        cats: &mut Cats,
        g: &mut Vec<f64>,
        vel: &mut Vec<f64>,
    ) -> bool {
        dec + self.slope_at(params, cand, d, theta, cats, g, vel) > 0.0
    }

    /// The Newton decrement `g'H⁻¹g` at `params` per unit of the fit's
    /// weight, as [`Self::fit`] reads it (observed curvature, falling back to
    /// expected Fisher information if Cholesky refuses a narrow gap).
    #[cfg(test)]
    pub(crate) fn decrement(&self, params: &[f64]) -> f64 {
        let m = self.m();
        let scale = self.v.iter().sum::<f64>() + self.prior.rows;
        let (mut theta, mut cats, mut g, mut h, mut l) = (
            Vec::new(),
            Cats::default(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        self.grad_observed(params, &mut theta, &mut cats, &mut g, &mut h);
        self.prior
            .objective_info_into(self.link, &theta, &params[self.q..], &mut cats, &mut h);
        if !factor(&h, m, &mut l) {
            self.grad_info(params, &mut theta, &mut cats, &mut g, &mut h);
            self.prior
                .objective_info_into(self.link, &theta, &params[self.q..], &mut cats, &mut h);
            assert!(
                factor(&h, m, &mut l),
                "the objective's matrix has no factor"
            );
        }
        let mut d = g.clone();
        solve(&l, &mut d);
        g.iter().zip(&d).map(|(a, b)| a * b).sum::<f64>() / scale
    }

    /// The penalized maximum likelihood fit from `start` by Newton's method
    /// in `θ` on the objective's observed curvature `H_obs = Σ v O_y + G_f +
    /// P_o` (falling back for a pass to expected Fisher information `H_F` if
    /// Cholesky refuses a narrow threshold gap), each step mapped to the
    /// stored parameters ([`apply_step`]) and halved until the objective does
    /// not fall, judged below a decrement of [`DECREMENT_CONVERGED`] of the
    /// fit's weight by the objective's slope along the step
    /// ([`Self::slope_at`]); it stops at a Newton decrement below
    /// [`DECREMENT_STOP`] of the weight, and is converged there, or where its
    /// step no longer moves it at a decrement below [`DECREMENT_CONVERGED`]
    /// of it.
    pub(crate) fn fit(&self, start: &[f64]) -> Fitted {
        let m = self.m();
        let scale = self.v.iter().sum::<f64>() + self.prior.rows;
        let (mut theta, mut cats) = (Vec::new(), Cats::default());
        let (mut g, mut gram, mut h, mut l, mut d, mut cand) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let (mut gs, mut vel) = (Vec::new(), Vec::new());
        let mut params = start.to_vec();
        let mut converged = false;
        let mut passes = 0;
        while passes < FIT_PASSES {
            passes += 1;
            // The objective's own curvature: the rows' observed curvature
            // `Σ v O_y + G_f` and the prior's part of the objective (its
            // pseudo-rows by their own curvature, the ridge at its age).
            // Each `ln p_c` is concave in `(θ, η)`, so `H_obs` is PSD and
            // Newton converges quadratically instead of stalling at
            // Fisher scoring's linear contraction on hard cloglog fits.
            // If a narrow threshold gap makes `H_obs` fail Cholesky's pivot
            // floor (`ab ~ 1/d²`), fall back for this pass to expected
            // Fisher `H_F`.
            self.grad_observed(&params, &mut theta, &mut cats, &mut g, &mut h);
            self.prior
                .objective_info_into(self.link, &theta, &params[self.q..], &mut cats, &mut h);
            if !factor(&h, m, &mut l) {
                self.grad_info(&params, &mut theta, &mut cats, &mut g, &mut h);
                self.prior.objective_info_into(
                    self.link,
                    &theta,
                    &params[self.q..],
                    &mut cats,
                    &mut h,
                );
                if !factor(&h, m, &mut l) {
                    break;
                }
            }
            d.clone_from(&g);
            solve(&l, &mut d);
            let dec: f64 = g.iter().zip(&d).map(|(a, b)| a * b).sum();
            if !dec.is_finite() {
                break;
            }
            if dec <= DECREMENT_STOP * scale {
                converged = true;
                break;
            }
            // Near the optimum the objective's own rounding (that of a sum
            // over the rows, a few `1e-16` of it) passes what a step can
            // raise it by, `dec/2`, from a decrement of about `1e-15` of the
            // weight, so a comparison of the two sums decided at its last
            // bits where the fit stopped, `1e-9` from its optimum, and the
            // platform's `exp` or the features' order moved it. From
            // `DECREMENT_CONVERGED`, five decades above, the step is judged
            // by its slopes instead,
            // which the gradient resolves to `1e-32` of the weight: the
            // objective `ℓ` does not fall along it where `ℓ'(0) + ℓ'(t) >
            // 0`, `ℓ'(0) = dec`, the trapezoid of its slope, exact for the
            // quadratic it is so near the optimum.
            let near = dec <= DECREMENT_CONVERGED * scale;
            let l0 = if near {
                0.0
            } else {
                self.objective(&params, &mut theta, &mut cats)
            };
            let mut t = 1.0;
            let mut taken = false;
            for _ in 0..HALVINGS {
                apply_step(&params, &d, self.q, t, &mut cand);
                if cand.iter().all(|v| v.is_finite()) {
                    let up = if near {
                        self.near_step_holds(
                            &params, &cand, &d, dec, &mut theta, &mut cats, &mut gs, &mut vel,
                        )
                    } else {
                        self.objective(&cand, &mut theta, &mut cats) >= l0
                    };
                    if up {
                        taken = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !taken {
                converged = near;
                break;
            }
            if cand == params {
                converged = near;
                break;
            }
            std::mem::swap(&mut params, &mut cand);
        }
        // The rows' expected information at the fit it stopped at.
        self.grad_info(&params, &mut theta, &mut cats, &mut g, &mut gram);
        Fitted {
            params,
            gram,
            passes,
            converged,
        }
    }
}

/// `s_k'Δ` for category `k` of `c`: the move of `ln p_k` along `Δ`, whose
/// thresholds are `d[..q]` and whose linear index moves by `deta`.
#[inline]
pub(crate) fn along(c: &Cats, k: usize, q: usize, deta: f64, d: &[f64]) -> f64 {
    let mut v = (c.a[k] - c.b[k]) * deta;
    if k < q {
        v += c.b[k] * d[k];
    }
    if k > 0 {
        v -= c.a[k] * d[k - 1];
    }
    v
}

impl Prior<'_> {
    /// The top-up's slope along `Δ` at `(θ, β) + t Δ`, `θ_t` in `th`:
    /// `Σ_c κ_c s_c(x̄)'Δ`, `−∞` where a class it holds has no probability at
    /// the mean row there (`ln p_c` is `−∞`: the root lies before). `eta0`
    /// and `deta` the mean row's index at `t = 0` and its move along `Δ`.
    #[allow(clippy::too_many_arguments)]
    fn top_up_slope(
        &self,
        link: OrdinalLink,
        th: &[f64],
        t: f64,
        eta0: f64,
        deta: f64,
        d: &[f64],
        c: &mut Cats,
    ) -> f64 {
        let q = th.len();
        c.eval(link, th, eta0 + t * deta);
        let mut s = 0.0;
        for (k, &w) in self.kappa.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            if !c.scored(k) {
                return f64::NEG_INFINITY;
            }
            s += w * along(c, k, q, deta, d);
        }
        s
    }
}

/// The exact step's scale along the Fisher direction `Δ` (`ordinal`'s
/// module docs, *The exact row step*): the `t` in `(0, 1]` that maximizes
/// the row's own log-likelihood and the top-up's pseudo-rows, each read
/// exactly, beside the quadratic that stands for the rest of `H` (the past
/// rows `λG`, the rest of the prior's pseudo-rows and its ridge),
///
/// ```text
/// ψ(t) = w ln p_y(φ + tΔ) + Σ_c κ_c ln p_c(x̄; φ + tΔ)
///        + t (g − w s_y − Σ_c κ_c s_c(x̄))'Δ − ½ t² Δ'(H − w I − Σ_c κ_c O_c)Δ
/// ```
///
/// `cats` the row's categories at `φ` (`θ`, `η`, `β`), `g` the step's whole
/// gradient, `row_info` the row's own `Δ'IΔ` at weight 1, `w` the row's
/// weight and `y` its class; `Δ'HΔ = g'Δ`, `Δ = H⁻¹g`. `ψ` is concave (each
/// `ln p_c` is in `(θ, η)` for a log-concave `F`, Pratt 1981), and `ψ'(0) =
/// g'Δ > 0`, so `t` is 1 where `ψ'(1) ≥ 0`, which is the Fisher step to the
/// bit, and otherwise the root of `ψ'` in `(0, 1)`, found by regula falsi
/// (the Illinois form) within its bracket.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_scale(
    link: OrdinalLink,
    cats: &Cats,
    theta: &[f64],
    beta: &[f64],
    eta: f64,
    x: &[f64],
    d: &[f64],
    g: &[f64],
    row_info: f64,
    w: f64,
    y: usize,
    prior: &Prior<'_>,
    scratch: &mut (Vec<f64>, Cats, Cats),
) -> f64 {
    let q = theta.len();
    let deta: f64 = x.iter().zip(&d[q..]).map(|(a, b)| a * b).sum();
    let gd: f64 = g.iter().zip(d).map(|(a, b)| a * b).sum();
    if !(gd > 0.0 && gd.is_finite()) {
        return 1.0;
    }
    let (th, c, cp) = scratch;
    let eta_p = prior.eta(beta);
    let deta_p: f64 = prior.mean.iter().zip(&d[q..]).map(|(a, b)| a * b).sum();
    let held = prior.top_up() > 0.0;
    let (k0, ko) = if held {
        cp.eval(link, theta, eta_p);
        let ko: f64 = prior
            .kappa
            .iter()
            .enumerate()
            .filter(|&(_, &k)| k > 0.0)
            .map(|(cl, &k)| k * observed_along(link, theta, eta_p, cp, cl, deta_p, d))
            .sum();
        (
            prior.top_up_slope(link, theta, 0.0, eta_p, deta_p, d, cp),
            ko,
        )
    } else {
        (0.0, 0.0)
    };
    if !k0.is_finite() {
        return 1.0;
    }
    // The rest of `H`'s curvature, never below 0: `ψ` stays concave.
    let h0 = (gd - w * row_info - ko).max(0.0);
    let rest = gd - w * along(cats, y, q, deta, d) - k0;
    // `ψ'(t)`, `−∞` where the thresholds are not strictly increasing (a
    // gap closed past 0), or where the row's class, or a class the top-up
    // holds at the mean row, has no probability: the root lies before, so
    // a gap shrinks by at most `e⁻¹` a row ([`apply_step`]'s barrier). A
    // class present but rare holds no pseudo-row, its past rows only a
    // quadratic in `G`, and a step taken whole past its gap's 0 closed it
    // in the doubles, after which no step was finite.
    let mut slope = |t: f64| {
        th.clear();
        th.extend(theta.iter().zip(d).map(|(a, b)| a + t * b));
        if th.windows(2).any(|p| p[0] >= p[1]) {
            return f64::NEG_INFINITY;
        }
        c.eval(link, th, eta + t * deta);
        if !c.scored(y) {
            return f64::NEG_INFINITY;
        }
        let k = if held {
            prior.top_up_slope(link, th, t, eta_p, deta_p, d, cp)
        } else {
            0.0
        };
        w * along(c, y, q, deta, d) + k - t * h0 + rest
    };
    let f1 = slope(1.0);
    if f1 >= 0.0 || f1.is_nan() {
        return 1.0;
    }
    let (mut lo, mut hi, mut f_lo) = (0.0_f64, 1.0_f64, gd);
    // Bisect while the right end reads no slope: regula falsi needs two
    // finite ends.
    let mut f_hi = f1;
    while !f_hi.is_finite() && hi - lo > 1e-12 {
        let mid = 0.5 * (lo + hi);
        let f = slope(mid);
        if f >= 0.0 {
            lo = mid;
            f_lo = f;
        } else {
            hi = mid;
            f_hi = f;
        }
    }
    let mut side = 0i8;
    for _ in 0..EXACT_PASSES {
        if hi - lo <= 1e-12 || !f_hi.is_finite() {
            break;
        }
        let t = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        let t = if t > lo && t < hi { t } else { 0.5 * (lo + hi) };
        let f = slope(t);
        if f.abs() <= 1e-14 * gd {
            return t;
        }
        if f > 0.0 {
            lo = t;
            f_lo = f;
            if side == 1 {
                f_hi *= 0.5;
            }
            side = 1;
        } else {
            hi = t;
            f_hi = f;
            if side == -1 {
                f_lo *= 0.5;
            }
            side = -1;
        }
    }
    lo
}

/// The most passes [`exact_scale`]'s root takes.
const EXACT_PASSES: u32 = 100;
