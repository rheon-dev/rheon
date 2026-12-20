//! The arithmetic of a softmax row, the prior, the curvature the recursion
//! keeps, and the penalized batch fit of the start's buffer (`multinomial`'s
//! module docs state each).
//!
//! Coordinates: class `c`'s coefficients `β_c` are `kt` numbers, the
//! intercept first where there is one, then the slopes; the parameters are
//! the `C` classes' in order, `C · kt` numbers. Each class's curvature is a
//! `kt × kt` Gram packed lower, row by row.

/// Index of `(i, j)`, `j ≤ i`, in a lower triangle packed row by row.
#[inline]
pub(crate) fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// The numbers a packed lower triangle of `kt` coordinates holds.
#[inline]
pub(crate) fn packed(kt: usize) -> usize {
    kt * (kt + 1) / 2
}

/// `x̃`, the row's features behind its intercept where it has one.
#[inline]
pub(crate) fn augment(icpt: bool, x: &[f64], out: &mut Vec<f64>) {
    out.clear();
    if icpt {
        out.push(1.0);
    }
    out.extend_from_slice(x);
}

/// The classes' probabilities at `x̃` into `p`, and the log normalizer
/// `ln Z = z_max + ln Σ_c e^{z_c − z_max}` returned: `z_c = β_c'x̃`, each
/// `p_c = e^{z_c − ln Z}` (the largest `z` taken off first, so no class
/// overflows).
pub(crate) fn softmax(
    params: &[f64],
    kt: usize,
    xt: &[f64],
    z: &mut Vec<f64>,
    p: &mut Vec<f64>,
) -> f64 {
    z.clear();
    for b in params.chunks_exact(kt) {
        z.push(b.iter().zip(xt).map(|(a, x)| a * x).sum::<f64>());
    }
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    p.clear();
    let mut s = 0.0;
    for &zc in z.iter() {
        let e = (zc - top).exp();
        p.push(e);
        s += e;
    }
    for v in p.iter_mut() {
        *v /= s;
    }
    top + s.ln()
}

/// Add `w p_c (1 − p_c) x̃x̃'` to each class's packed Gram in `grams`: the
/// diagonal block of the row's Fisher information `(diag p − pp') ⊗ x̃x̃'`.
pub(crate) fn add_info(p: &[f64], xt: &[f64], w: f64, grams: &mut [f64]) {
    let kt = xt.len();
    let np = packed(kt);
    for (g, &pc) in grams.chunks_exact_mut(np).zip(p) {
        let c = w * pc * (1.0 - pc);
        if c == 0.0 {
            continue;
        }
        for i in 0..kt {
            let ci = c * xt[i];
            let row = &mut g[at(i, 0)..=at(i, i)];
            for (gij, &xj) in row.iter_mut().zip(&xt[..=i]) {
                *gij += ci * xj;
            }
        }
    }
}

/// Add the row's Fisher information `w (diag p₋ − p₋p₋') ⊗ x̃x̃'` in the
/// first class's frame (`θ_c = β_c − β_0` for the classes after the first,
/// `p₋` their probabilities) to `info`, packed lower over its `(C − 1) k̃`
/// coordinates: block `(a, b)` holds `w p_a (1[a = b] − p_b) x̃x̃'`.
pub(crate) fn add_full_info(p: &[f64], xt: &[f64], w: f64, info: &mut [f64]) {
    let kt = xt.len();
    for a in 1..p.len() {
        for b in 1..=a {
            let c = w * p[a] * (f64::from(u8::from(a == b)) - p[b]);
            if c == 0.0 {
                continue;
            }
            for i in 0..kt {
                let gi = (a - 1) * kt + i;
                let ci = c * xt[i];
                let last = if a == b { i } else { kt - 1 };
                let base = at(gi, (b - 1) * kt);
                for (o, &xj) in info[base..=base + last].iter_mut().zip(xt) {
                    *o += ci * xj;
                }
            }
        }
    }
}

/// Subtract each coordinate's mean over the classes: the softmax reads the
/// classes' differences alone, so this moves no probability, and keeps the
/// parameters on the sum-to-zero plane where the ridge's own optimum lies.
pub(crate) fn center(v: &mut [f64], kt: usize, nc: usize) {
    for e in 0..kt {
        let m = (0..nc).map(|c| v[c * kt + e]).sum::<f64>() / nc as f64;
        for c in 0..nc {
            v[c * kt + e] -= m;
        }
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
    let m = v.len();
    for i in (0..m).rev() {
        let mut s = v[i];
        for j in i + 1..m {
            s -= l[at(j, i)] * v[j];
        }
        v[i] = s / l[at(i, i)];
    }
}

/// The prior (the module docs, *The prior*): `weight` pseudo-rows at the
/// learned rows' mean features `mean`, spread evenly over the classes, and
/// the ridge `ridge[i] β_ci²/2` on each class's slope `i`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Prior<'a> {
    pub weight: f64,
    pub mean: &'a [f64],
    pub ridge: &'a [f64],
}

/// Scratch the prior's and a row's arithmetic reuse.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scratch {
    pub xt: Vec<f64>,
    pub z: Vec<f64>,
    pub p: Vec<f64>,
    pub u: Vec<f64>,
}

impl Prior<'_> {
    /// `π(β)`, the prior's log density up to a constant.
    pub(crate) fn log(&self, icpt: bool, params: &[f64], kt: usize, s: &mut Scratch) -> f64 {
        augment(icpt, self.mean, &mut s.xt);
        let lz = softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        let nc = s.z.len();
        let rows = self.weight / nc as f64 * s.z.iter().map(|z| z - lz).sum::<f64>();
        let off = usize::from(icpt);
        let mut pen = 0.0;
        for b in params.chunks_exact(kt) {
            for (bi, r) in b[off..].iter().zip(self.ridge) {
                pen += r * bi * bi;
            }
        }
        rows - 0.5 * pen
    }

    /// Add `scale · ∇π(β)` into `g`.
    pub(crate) fn grad_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        scale: f64,
        s: &mut Scratch,
        g: &mut [f64],
    ) {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        let nc = s.p.len();
        let off = usize::from(icpt);
        for c in 0..nc {
            let r = scale * self.weight * (1.0 / nc as f64 - s.p[c]);
            let gc = &mut g[c * kt..(c + 1) * kt];
            for (gi, &xi) in gc.iter_mut().zip(&s.xt) {
                *gi += r * xi;
            }
            for ((gi, &bi), &ri) in gc[off..]
                .iter_mut()
                .zip(&params[c * kt + off..(c + 1) * kt])
                .zip(self.ridge)
            {
                *gi -= scale * ri * bi;
            }
        }
    }

    /// Add the prior's information to each class's packed block in
    /// `blocks`: the pseudo-rows' `weight p_c(1 − p_c) x̄̃x̄̃'` over `s_cut`
    /// (the recursion's scale, the module docs) and the ridge's diagonal
    /// whole.
    pub(crate) fn info_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        s_cut: f64,
        s: &mut Scratch,
        blocks: &mut [f64],
    ) {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        let np = packed(kt);
        let off = usize::from(icpt);
        for (c, b) in blocks.chunks_exact_mut(np).enumerate() {
            let w = self.weight * s.p[c] * (1.0 - s.p[c]) / s_cut;
            for i in 0..kt {
                for j in 0..=i {
                    b[at(i, j)] += w * s.xt[i] * s.xt[j];
                }
            }
            for (i, r) in self.ridge.iter().enumerate() {
                b[at(i + off, i + off)] += r;
            }
        }
    }

    /// Add the prior's exact information in the first class's frame to the
    /// packed `info` (`add_full_info`'s coordinates): the pseudo-rows'
    /// `weight (diag p₋ − p₋p₋') ⊗ x̄̃x̄̃'`, and the ridge's `(I − 11'/C) ⊗
    /// diag(ridge)` on the slopes, the ridge on the centred coefficients
    /// read in that frame.
    pub(crate) fn full_info_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        s: &mut Scratch,
        info: &mut [f64],
    ) {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        add_full_info(&s.p, &s.xt, self.weight, info);
        let nc = s.p.len();
        let off = usize::from(icpt);
        let share = 1.0 / nc as f64;
        for a in 1..nc {
            for b in 1..=a {
                let c = f64::from(u8::from(a == b)) - share;
                for (i, r) in self.ridge.iter().enumerate() {
                    info[at((a - 1) * kt + off + i, (b - 1) * kt + off + i)] += c * r;
                }
            }
        }
    }

    /// `d'(∇²(−π)) d`, the prior's exact curvature along `d`.
    pub(crate) fn quad(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        d: &[f64],
        s: &mut Scratch,
    ) -> f64 {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        let q = fisher_quad(&s.p, &s.xt, d, kt, &mut s.u);
        let off = usize::from(icpt);
        let mut pen = 0.0;
        for dc in d.chunks_exact(kt) {
            for (di, r) in dc[off..].iter().zip(self.ridge) {
                pen += r * di * di;
            }
        }
        self.weight * q + pen
    }

    /// Add `H_π d`, the prior's exact curvature times `d`, into `out`.
    pub(crate) fn hv_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        d: &[f64],
        s: &mut Scratch,
        out: &mut [f64],
    ) {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        fisher_hv(&s.p, &s.xt, self.weight, d, kt, &mut s.u, out);
        let off = usize::from(icpt);
        for c in 0..s.p.len() {
            for (i, r) in self.ridge.iter().enumerate() {
                out[c * kt + off + i] += r * d[c * kt + off + i];
            }
        }
    }
}

/// `d'((diag p − pp') ⊗ x̃x̃') d = Σ p_c u_c² − (Σ p_c u_c)²`, `u_c = x̃'d_c`.
#[inline]
pub(crate) fn fisher_quad(p: &[f64], xt: &[f64], d: &[f64], kt: usize, u: &mut Vec<f64>) -> f64 {
    u.clear();
    for dc in d.chunks_exact(kt) {
        u.push(dc.iter().zip(xt).map(|(a, b)| a * b).sum::<f64>());
    }
    let m: f64 = p.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
    let s: f64 = p.iter().zip(u.iter()).map(|(a, b)| a * b * b).sum();
    (s - m * m).max(0.0)
}

/// Add `w ((diag p − pp') ⊗ x̃x̃') d` into `out`.
#[inline]
pub(crate) fn fisher_hv(
    p: &[f64],
    xt: &[f64],
    w: f64,
    d: &[f64],
    kt: usize,
    u: &mut Vec<f64>,
    out: &mut [f64],
) {
    u.clear();
    for dc in d.chunks_exact(kt) {
        u.push(dc.iter().zip(xt).map(|(a, b)| a * b).sum::<f64>());
    }
    let m: f64 = p.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
    for (c, oc) in out.chunks_exact_mut(kt).enumerate() {
        let r = w * p[c] * (u[c] - m);
        if r != 0.0 {
            for (o, &x) in oc.iter_mut().zip(xt) {
                *o += r * x;
            }
        }
    }
}

/// The most passes a batch fit takes; one that takes them all is not
/// converged, and is counted in the model's `solve_failures`.
pub(crate) const FIT_PASSES: u32 = 100;

/// A decrement at or below this share of the fit's weight: converged.
const DECREMENT_STOP: f64 = 1e-20;

/// A decrement at or below this share of the fit's weight: a step that
/// no longer raises the objective is at its rounding, and converged.
const DECREMENT_CONVERGED: f64 = 1e-10;

/// Halvings of a step before a pass gives up.
const HALVINGS: u32 = 40;

/// A batch fit's answer.
#[derive(Debug, Clone)]
pub(crate) struct Fitted {
    pub params: Vec<f64>,
    /// Each class's data block `Σ v p_c(1 − p_c) x̃x̃'` at `params`, packed.
    pub grams: Vec<f64>,
    /// The rows' information at `params` in the first class's frame
    /// (`add_full_info`).
    pub info: Vec<f64>,
    pub passes: u32,
    pub converged: bool,
}

/// The penalized fit of the buffered rows.
pub(crate) struct Problem<'a> {
    pub icpt: bool,
    pub k: usize,
    pub nc: usize,
    pub rows: &'a [f64],
    pub width: usize,
    pub v: &'a [f64],
    pub prior: Prior<'a>,
    /// The recursion's scale `s = (C − 1)/C` (the module docs).
    pub s_cut: f64,
}

impl Problem<'_> {
    pub(crate) fn kt(&self) -> usize {
        self.k + usize::from(self.icpt)
    }

    pub(crate) fn m(&self) -> usize {
        self.nc * self.kt()
    }

    pub(crate) fn n(&self) -> usize {
        self.v.len()
    }

    /// Row `i`'s features and class.
    pub(crate) fn row(&self, i: usize) -> (&[f64], usize) {
        let r = &self.rows[i * self.width..(i + 1) * self.width];
        (&r[..self.k], r[self.k] as usize)
    }

    /// The penalized log-likelihood `Σ v_i ln p_{y_i} + π`.
    pub(crate) fn objective(&self, params: &[f64], s: &mut Scratch) -> f64 {
        let kt = self.kt();
        let mut total = 0.0;
        for i in 0..self.n() {
            let (x, y) = self.row(i);
            augment(self.icpt, x, &mut s.xt);
            let lz = softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
            total += self.v[i] * (s.z[y] - lz);
        }
        total + self.prior.log(self.icpt, params, kt, s)
    }

    /// The gradient of the objective into `g`, and each class's data block
    /// into `grams`.
    pub(crate) fn grad_info(
        &self,
        params: &[f64],
        s: &mut Scratch,
        g: &mut Vec<f64>,
        grams: &mut Vec<f64>,
    ) {
        let kt = self.kt();
        g.clear();
        g.resize(self.m(), 0.0);
        grams.clear();
        grams.resize(self.nc * packed(kt), 0.0);
        for i in 0..self.n() {
            let (x, y) = self.row(i);
            let v = self.v[i];
            augment(self.icpt, x, &mut s.xt);
            softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
            for c in 0..self.nc {
                let r = v * (f64::from(u8::from(c == y)) - s.p[c]);
                for (gi, &xi) in g[c * kt..(c + 1) * kt].iter_mut().zip(&s.xt) {
                    *gi += r * xi;
                }
            }
            add_info(&s.p, &s.xt, v, grams);
        }
        self.prior.grad_into(self.icpt, params, kt, 1.0, s, g);
    }

    /// The rows' information at `params` in the first class's frame,
    /// packed (`add_full_info`).
    pub(crate) fn full_info(&self, params: &[f64], s: &mut Scratch) -> Vec<f64> {
        let kt = self.kt();
        let mut info = vec![0.0; packed((self.nc - 1) * kt)];
        for i in 0..self.n() {
            let (x, _) = self.row(i);
            augment(self.icpt, x, &mut s.xt);
            softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
            add_full_info(&s.p, &s.xt, self.v[i], &mut info);
        }
        info
    }

    /// The exact information times `d` into `out` (`out` cleared first).
    pub(crate) fn hv(&self, params: &[f64], d: &[f64], s: &mut Scratch, out: &mut Vec<f64>) {
        let kt = self.kt();
        out.clear();
        out.resize(self.m(), 0.0);
        let mut xt = std::mem::take(&mut s.xt);
        for i in 0..self.n() {
            let (x, _) = self.row(i);
            augment(self.icpt, x, &mut xt);
            softmax(params, kt, &xt, &mut s.z, &mut s.p);
            fisher_hv(&s.p, &xt, self.v[i], d, kt, &mut s.u, out);
        }
        s.xt = xt;
        self.prior.hv_into(self.icpt, params, kt, d, s, out);
    }

    /// `d'Hd`, the exact information along `d`.
    pub(crate) fn quad(&self, params: &[f64], d: &[f64], s: &mut Scratch) -> f64 {
        let kt = self.kt();
        let mut q = 0.0;
        let mut xt = std::mem::take(&mut s.xt);
        for i in 0..self.n() {
            let (x, _) = self.row(i);
            augment(self.icpt, x, &mut xt);
            softmax(params, kt, &xt, &mut s.z, &mut s.p);
            q += self.v[i] * fisher_quad(&s.p, &xt, d, kt, &mut s.u);
        }
        s.xt = xt;
        q + self.prior.quad(self.icpt, params, kt, d, s)
    }

    /// The block preconditioner's factors at `params` from the data blocks
    /// `grams` (the module docs' `Ĥ_c`), each into `l`: `false` where a
    /// block has no factor.
    pub(crate) fn factors(
        &self,
        params: &[f64],
        grams: &[f64],
        s: &mut Scratch,
        l: &mut Vec<Vec<f64>>,
    ) -> bool {
        let kt = self.kt();
        let mut h: Vec<f64> = grams.iter().map(|g| g / self.s_cut).collect();
        self.prior
            .info_into(self.icpt, params, kt, self.s_cut, s, &mut h);
        l.resize(self.nc, Vec::new());
        h.chunks_exact(packed(kt))
            .zip(l.iter_mut())
            .all(|(b, lc)| factor(b, kt, lc))
    }

    /// The Newton direction `H⁻¹ g` on the sum-to-zero plane by conjugate
    /// gradients preconditioned with the blocks' factors `l`, into `d`.
    fn direction(
        &self,
        params: &[f64],
        g: &[f64],
        l: &[Vec<f64>],
        s: &mut Scratch,
        d: &mut Vec<f64>,
    ) -> bool {
        let (kt, nc, m) = (self.kt(), self.nc, self.m());
        let precondition = |r: &[f64], z: &mut Vec<f64>| {
            z.clear();
            z.extend_from_slice(r);
            for (zc, lc) in z.chunks_exact_mut(kt).zip(l) {
                solve(lc, zc);
            }
            center(z, kt, nc);
        };
        let mut r = g.to_vec();
        center(&mut r, kt, nc);
        let (mut z, mut q) = (Vec::new(), Vec::new());
        precondition(&r, &mut z);
        let mut p = z.clone();
        d.clear();
        d.resize(m, 0.0);
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let rz0 = rz;
        if !(rz0.is_finite()) {
            return false;
        }
        if rz0 == 0.0 {
            return true;
        }
        for _ in 0..m.max(1) {
            self.hv(params, &p, s, &mut q);
            center(&mut q, kt, nc);
            let pq: f64 = p.iter().zip(&q).map(|(a, b)| a * b).sum();
            if !(pq > 0.0 && pq.is_finite()) {
                break;
            }
            let a = rz / pq;
            for ((di, ri), (pi, qi)) in d.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(&q)) {
                *di += a * pi;
                *ri -= a * qi;
            }
            precondition(&r, &mut z);
            let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            if !rz_new.is_finite() {
                return false;
            }
            if rz_new <= 1e-28 * rz0 {
                break;
            }
            let b = rz_new / rz;
            rz = rz_new;
            for (pi, zi) in p.iter_mut().zip(&z) {
                *pi = zi + b * *pi;
            }
        }
        d.iter().all(|v| v.is_finite())
    }

    /// The penalized maximum likelihood fit from `start` by Newton's method,
    /// each direction by conjugate gradients on the exact information,
    /// halved until the objective does not fall; it stops at a Newton
    /// decrement below `DECREMENT_STOP` of the fit's weight, and is
    /// converged there, or where its step no longer moves it at a decrement
    /// below `DECREMENT_CONVERGED` of it.
    pub(crate) fn fit(&self, start: &[f64]) -> Fitted {
        let (kt, nc) = (self.kt(), self.nc);
        let scale = self.v.iter().sum::<f64>() + self.prior.weight;
        let mut s = Scratch::default();
        let (mut g, mut grams, mut d, mut cand) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut l = Vec::new();
        let mut params = start.to_vec();
        center(&mut params, kt, nc);
        let mut converged = false;
        let mut passes = 0;
        while passes < FIT_PASSES {
            passes += 1;
            self.grad_info(&params, &mut s, &mut g, &mut grams);
            if !self.factors(&params, &grams, &mut s, &mut l)
                || !self.direction(&params, &g, &l, &mut s, &mut d)
            {
                break;
            }
            let dec: f64 = g.iter().zip(&d).map(|(a, b)| a * b).sum();
            if !dec.is_finite() {
                break;
            }
            if dec <= DECREMENT_STOP * scale {
                converged = true;
                break;
            }
            let near = dec <= DECREMENT_CONVERGED * scale;
            if near {
                // Within the decrement's rounding of the objective, the
                // objective no longer tells a step that gains: the full
                // Newton step is taken, its size `√dec` in the information's
                // own norm far inside the region where it converges
                // quadratically, and the decrement read again.
                cand.clear();
                cand.extend(params.iter().zip(&d).map(|(p, di)| p + di));
                if !cand.iter().all(|v| v.is_finite()) || cand == params {
                    converged = true;
                    break;
                }
                std::mem::swap(&mut params, &mut cand);
                continue;
            }
            let l0 = self.objective(&params, &mut s);
            let mut t = 1.0;
            let mut taken = false;
            for _ in 0..HALVINGS {
                cand.clear();
                cand.extend(params.iter().zip(&d).map(|(p, di)| p + t * di));
                if cand.iter().all(|v| v.is_finite()) {
                    let l1 = self.objective(&cand, &mut s);
                    if l1 > l0 {
                        taken = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !taken || cand == params {
                break;
            }
            std::mem::swap(&mut params, &mut cand);
        }
        self.grad_info(&params, &mut s, &mut g, &mut grams);
        let info = self.full_info(&params, &mut s);
        Fitted {
            params,
            grams,
            info,
            passes,
            converged,
        }
    }
}
