//! The arithmetic of a softmax row, the prior, the curvature the recursion
//! keeps, the exact length of a row's step, and the penalized batch fit of
//! the start's buffer (`multinomial`'s module docs state each).
//!
//! Coordinates: class `c`'s coefficients `β_c` are `kt` numbers, the
//! intercept first where there is one, then the slopes; the parameters are
//! the `C` classes' in order, `C · kt` numbers. Each class's curvature is a
//! `kt × kt` Gram packed lower, row by row. The first class's frame holds
//! `θ_c = β_c − β_0` for the classes after the first, `(C − 1) kt` numbers.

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

/// Each class's linear predictor `z_c = β_c'x̃ + o_c` into `z` (`off` empty
/// where the rows carry no offset).
#[inline]
pub(crate) fn scores(params: &[f64], kt: usize, xt: &[f64], off: &[f64], z: &mut Vec<f64>) {
    z.clear();
    for b in params.chunks_exact(kt) {
        z.push(b.iter().zip(xt).map(|(a, x)| a * x).sum::<f64>());
    }
    if !off.is_empty() {
        for (zc, o) in z.iter_mut().zip(off) {
            *zc += o;
        }
    }
}

/// The probabilities of the scores `z` into `p`, and the log normalizer
/// `ln Z = z_max + ln Σ_c e^{z_c − z_max}` returned (the largest `z` taken
/// off first, so no class overflows).
#[inline]
pub(crate) fn probs(z: &[f64], p: &mut Vec<f64>) -> f64 {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    p.clear();
    let mut s = 0.0;
    for &zc in z {
        let e = (zc - top).exp();
        p.push(e);
        s += e;
    }
    for v in p.iter_mut() {
        *v /= s;
    }
    top + s.ln()
}

/// The classes' probabilities at `x̃` (and the row's offsets `off`) into
/// `p`, and the log normalizer returned ([`scores`], [`probs`]).
pub(crate) fn softmax(
    params: &[f64],
    kt: usize,
    xt: &[f64],
    off: &[f64],
    z: &mut Vec<f64>,
    p: &mut Vec<f64>,
) -> f64 {
    scores(params, kt, xt, off, z);
    probs(z, p)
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

/// Second-order curvature expectation `μ''_c[V]` of the softmax mean vector
/// under a symmetric `(C − 1) × (C − 1)` covariance `v_packed` (packed lower in
/// the first class's contrast frame, so row and column 0 are zero):
///
/// ```text
/// v_c = (V_{cc} − 2 (V p)_c + p' V p).max(0)     (c = 0..C)
/// μ''_c[V] = p_c (v_c − Σ_k p_k v_k)
/// ```
///
/// When `v_cap` is `Some(cap)` and `max_c v_c > cap`, scales all `v_c` by the
/// shared factor `cap / max_c v_c`, preserving class-0 symmetry and `Σ_c μ''_c
/// = 0`.
pub(crate) fn mu2_from_v(
    p: &[f64],
    v_packed: &[f64],
    v_cap: Option<f64>,
    vp: &mut Vec<f64>,
    vc: &mut Vec<f64>,
    mu2: &mut Vec<f64>,
) {
    let nc = p.len();
    let q = nc - 1;
    vp.clear();
    vp.resize(nc, 0.0);
    for a in 0..q {
        let row = &v_packed[at(a, 0)..=at(a, a)];
        let pa = p[a + 1];
        let mut acc = 0.0;
        for (b, &vab) in row.iter().enumerate() {
            acc += vab * p[b + 1];
            if b < a {
                vp[b + 1] += vab * pa;
            }
        }
        vp[a + 1] += acc;
    }
    let mut pvp = 0.0;
    for c in 1..nc {
        pvp += p[c] * vp[c];
    }
    vc.clear();
    let mut v_max = 0.0_f64;
    for c in 0..nc {
        let diag = if c == 0 {
            0.0
        } else {
            v_packed[at(c - 1, c - 1)]
        };
        let v = (diag - 2.0 * vp[c] + pvp).max(0.0);
        v_max = v_max.max(v);
        vc.push(v);
    }
    if let Some(cap) = v_cap
        && v_max > cap
    {
        let alpha = cap / v_max;
        for v in vc.iter_mut() {
            *v *= alpha;
        }
    }
    let mean_v: f64 = p.iter().zip(vc.iter()).map(|(pc, v)| pc * v).sum();
    mu2.clear();
    for (&pc, &v) in p.iter().zip(vc.iter()) {
        mu2.push(pc * (v - mean_v));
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

/// `θ = (β_c − β_0)_{c ≥ 1}`, the first class's frame, into `out`.
pub(crate) fn to_frame(beta: &[f64], kt: usize, out: &mut Vec<f64>) {
    out.clear();
    let (b0, rest) = beta.split_at(kt);
    for bc in rest.chunks_exact(kt) {
        out.extend(bc.iter().zip(b0).map(|(a, b)| a - b));
    }
}

/// Add `r`, a gradient in the first class's frame, to `g` in the classes'
/// own coordinates: `θ_c = β_c − β_0`, so class `c ≥ 1` takes `r_c` and
/// the first class `−Σ_c r_c`.
pub(crate) fn add_from_frame(r: &[f64], kt: usize, g: &mut [f64]) {
    for (c, rc) in r.chunks_exact(kt).enumerate() {
        for (e, &v) in rc.iter().enumerate() {
            g[(c + 1) * kt + e] += v;
            g[e] -= v;
        }
    }
}

/// `A v` for a packed symmetric `A`, into `out`.
pub(crate) fn sym_mul(a: &[f64], v: &[f64], out: &mut Vec<f64>) {
    let m = v.len();
    out.clear();
    out.resize(m, 0.0);
    for i in 0..m {
        let row = &a[at(i, 0)..=at(i, i)];
        let mut s = 0.0;
        for (j, &aij) in row.iter().enumerate() {
            s += aij * v[j];
            if j < i {
                out[j] += aij * v[i];
            }
        }
        out[i] += s;
    }
}

/// `v'Av` for a packed symmetric `A`.
pub(crate) fn sym_quad(a: &[f64], v: &[f64]) -> f64 {
    let mut q = 0.0;
    for i in 0..v.len() {
        let row = &a[at(i, 0)..=at(i, i)];
        let mut off = 0.0;
        for (j, &aij) in row[..i].iter().enumerate() {
            off += aij * v[j];
        }
        q += v[i] * (row[i] * v[i] + 2.0 * off);
    }
    q
}

/// The smallest pivot a factor takes, as a share of its own diagonal
/// (`expectile`'s floor).
const PIVOT_FLOOR: f64 = 1e-12;

/// Cholesky factor of the packed `h` (`m` coordinates) in place, each
/// pivot against its own diagonal: `false` where it has none, `h` then
/// holding no factor. The arithmetic of `expectile`'s floored factor into a
/// second buffer, so the factor needs no copy of `H` beside it.
pub(crate) fn factor_in_place(h: &mut [f64], m: usize) -> bool {
    let top = (0..m).fold(0.0_f64, |t, i| t.max(h[at(i, i)]));
    if !(top > 0.0 && top.is_finite()) {
        return false;
    }
    for i in 0..m {
        for j in 0..=i {
            let mut s = h[at(i, j)];
            for k in 0..j {
                s -= h[at(i, k)] * h[at(j, k)];
            }
            if i == j {
                let floor = h[at(i, i)];
                if !(s > 0.0 && s >= PIVOT_FLOOR * floor && s.is_finite()) {
                    return false;
                }
                h[at(i, i)] = s.sqrt();
            } else {
                h[at(i, j)] = s / h[at(j, j)];
            }
        }
    }
    true
}

/// Cholesky factor of the packed `h` (`m` coordinates) into `l`: `false`
/// where it has none ([`factor_in_place`]).
pub(crate) fn factor(h: &[f64], m: usize, l: &mut Vec<f64>) -> bool {
    l.clear();
    l.extend_from_slice(h);
    factor_in_place(l, m)
}

/// `L⁻¹ v` in place, `l` a packed lower factor, skipping the leading
/// coordinates `v` holds as 0 (`from` of them).
pub(crate) fn forward_from(l: &[f64], v: &mut [f64], from: usize) {
    let m = v.len();
    for i in from..m {
        let mut s = v[i];
        for j in from..i {
            s -= l[at(i, j)] * v[j];
        }
        v[i] = s / l[at(i, i)];
    }
}

/// `L⁻¹ v` in place.
pub(crate) fn forward(l: &[f64], v: &mut [f64]) {
    forward_from(l, v, 0);
}

/// `L⁻ᵀ v` in place.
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

/// `(L Lᵀ)⁻¹ v` in place.
pub(crate) fn solve(l: &[f64], v: &mut [f64]) {
    forward(l, v);
    backward(l, v);
}

/// Unpack the packed lower triangle `info` (`f` coordinates), add the prior's
/// frame information directly into the lower triangle of the lazily-sized
/// dense `ld`, and factor in place by [`crate::solve::cholesky_multinomial`]
/// with [`PIVOT_FLOOR`] enforced on every pivot against its own diagonal.
/// Leaves `s.xt`, `s.z`, `s.p` holding the prior's mean-row evaluation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_dense(
    info: &[f64],
    prior: &Prior<'_>,
    icpt: bool,
    params: &[f64],
    kt: usize,
    f: usize,
    s: &mut Scratch,
    ld: &mut faer::Mat<f64>,
    diag: &mut Vec<f64>,
    chol_work: &mut crate::solve::CholWork,
) -> bool {
    if ld.nrows() != f || ld.ncols() != f {
        *ld = faer::Mat::zeros(f, f);
    }
    for j in 0..f {
        let col = ld.col_as_slice_mut(j);
        let mut idx = at(j, j);
        for (i, dst) in (j..f).zip(&mut col[j..]) {
            *dst = info[idx];
            idx += i + 1;
        }
    }
    prior.full_info_dense_into(icpt, params, kt, s, ld);
    factor_dense_in_place(ld, diag, chol_work)
}

/// Factor an assembled dense lower triangle `ld` in place via
/// [`crate::solve::cholesky_multinomial`], holding every pivot to `PIVOT_FLOOR`
/// of its own diagonal (matching [`factor_in_place`]'s conditioning guard).
pub(crate) fn factor_dense_in_place(
    ld: &mut faer::Mat<f64>,
    diag: &mut Vec<f64>,
    chol_work: &mut crate::solve::CholWork,
) -> bool {
    let f = ld.nrows();
    diag.clear();
    let mut top = 0.0_f64;
    for i in 0..f {
        let d = ld[(i, i)];
        if !(d > 0.0 && d.is_finite()) {
            return false;
        }
        diag.push(d);
        top = top.max(d);
    }
    if !(top > 0.0 && top.is_finite()) {
        return false;
    }
    if crate::solve::cholesky_multinomial(ld.as_mut(), Some(chol_work)).is_err() {
        return false;
    }
    for (i, &d) in diag.iter().enumerate() {
        let li = ld[(i, i)];
        let s = li * li;
        if !(li > 0.0 && li.is_finite() && s > 0.0 && s >= PIVOT_FLOOR * d) {
            return false;
        }
    }
    true
}

/// Column strip width for `faer`'s sequential triangular solves on order `f`:
/// up to `f = 128`, keeps every recursive matrix product `(f/2)·strip·(f/2) ≤ 4096`
/// inside `nano_gemm` (SIMD, zero heap allocations on arm64); above `128`,
/// solves all `ncols` columns together via blocked GEMM.
#[inline]
pub(crate) fn tri_strip(f: usize, ncols: usize) -> usize {
    let half = f.div_ceil(2);
    let sq = half * half;
    if sq <= 4096 {
        (4096 / sq.max(1)).clamp(1, ncols)
    } else {
        ncols
    }
}

/// `(L Lᵀ)⁻¹ v` in place from a dense lower Cholesky factor `l`, sequential.
pub(crate) fn solve_dense(l: faer::MatRef<'_, f64>, v: &mut [f64]) {
    let f = v.len();
    let mut rhs = faer::MatMut::from_column_major_slice_mut(v, f, 1);
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l,
        rhs.as_mut(),
        faer::Par::Seq,
    );
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        l.transpose(),
        rhs.as_mut(),
        faer::Par::Seq,
    );
}

/// The prior (the module docs, *The prior*): its pseudo-rows at the
/// learned rows' mean row `(mean, off)`, `kappa[c]` of class `c` in the
/// objective and its gradient (the top-up), and the ridge `age ·
/// ridge[i] β_ci²/2` on each class's slope `i`. Its information, the
/// matrix a step solves with, holds `weight` pseudo-rows and the ridge
/// whole.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Prior<'a> {
    /// The pseudo-rows in the matrix: `R m` in the recursion, the top-up's
    /// `K = Σ κ_c` in a batch fit's exact curvature.
    pub weight: f64,
    /// `κ_c`, each class's top-up.
    pub kappa: &'a [f64],
    /// The ridge's age `a` in the objective and its gradient.
    pub age: f64,
    pub mean: &'a [f64],
    /// The mean row's offsets, one a class; empty where the rows carry none.
    pub off: &'a [f64],
    /// `R m s_i`, one a slope, whole.
    pub ridge: &'a [f64],
}

/// Scratch the prior's and a row's arithmetic reuse.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scratch {
    pub xt: Vec<f64>,
    pub z: Vec<f64>,
    pub p: Vec<f64>,
    pub u: Vec<f64>,
    pub f: Vec<f64>,
    pub fo: Vec<f64>,
}

impl Prior<'_> {
    /// The top-up's total `K = Σ_c κ_c`.
    pub(crate) fn k_total(&self) -> f64 {
        self.kappa.iter().sum()
    }

    /// The mean row's probabilities `q` into `s.p` (and `x̄̃` into `s.xt`),
    /// its log normalizer returned.
    pub(crate) fn at_mean(&self, icpt: bool, params: &[f64], kt: usize, s: &mut Scratch) -> f64 {
        augment(icpt, self.mean, &mut s.xt);
        softmax(params, kt, &s.xt, self.off, &mut s.z, &mut s.p)
    }

    /// `π(β)`, the prior's log density up to a constant: `Σ_c κ_c ln q_c −
    /// ½ a Σ ridge β²`.
    pub(crate) fn log(&self, icpt: bool, params: &[f64], kt: usize, s: &mut Scratch) -> f64 {
        let lz = self.at_mean(icpt, params, kt, s);
        let rows: f64 = s.z.iter().zip(self.kappa).map(|(z, k)| k * (z - lz)).sum();
        let off = usize::from(icpt);
        let mut pen = 0.0;
        for b in params.chunks_exact(kt) {
            for (bi, r) in b[off..].iter().zip(self.ridge) {
                pen += r * bi * bi;
            }
        }
        rows - 0.5 * self.age * pen
    }

    /// Add `scale · ∇π(β)` into `g`: `(κ_c − K q_c) x̄̃` and `−a ridge β_c`.
    pub(crate) fn grad_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        scale: f64,
        s: &mut Scratch,
        g: &mut [f64],
    ) {
        self.at_mean(icpt, params, kt, s);
        let nc = s.p.len();
        let total = self.k_total();
        let off = usize::from(icpt);
        for c in 0..nc {
            let r = scale * (self.kappa[c] - total * s.p[c]);
            let gc = &mut g[c * kt..(c + 1) * kt];
            if r != 0.0 {
                for (gi, &xi) in gc.iter_mut().zip(&s.xt) {
                    *gi += r * xi;
                }
            }
            for ((gi, &bi), &ri) in gc[off..]
                .iter_mut()
                .zip(&params[c * kt + off..(c + 1) * kt])
                .zip(self.ridge)
            {
                *gi -= scale * self.age * ri * bi;
            }
        }
    }

    /// Add the prior's information to each class's packed block in
    /// `blocks`: the pseudo-rows' `weight q_c(1 − q_c) x̄̃x̄̃'` over `s_cut`
    /// (the batch fit's preconditioner's scale, the module docs) and the
    /// ridge's diagonal whole.
    pub(crate) fn info_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        s_cut: f64,
        s: &mut Scratch,
        blocks: &mut [f64],
    ) {
        self.at_mean(icpt, params, kt, s);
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

    /// Add the prior's information in the first class's frame to the packed
    /// `info` (`add_full_info`'s coordinates): the pseudo-rows' `weight
    /// (diag q₋ − q₋q₋') ⊗ x̄̃x̄̃'`, and the ridge's `(I − 11'/C) ⊗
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
        self.at_mean(icpt, params, kt, s);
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

    /// Add the prior's information in the first class's frame directly into
    /// the lower triangle of the column-major dense `ld`: [`Self::full_info_into`]
    /// without an intermediate packed buffer. Leaves `s.xt`, `s.z`, `s.p`
    /// holding the mean row's evaluation.
    pub(crate) fn full_info_dense_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        s: &mut Scratch,
        ld: &mut faer::Mat<f64>,
    ) {
        self.at_mean(icpt, params, kt, s);
        let nc = s.p.len();
        let p = &s.p;
        let xt = &s.xt;
        let w = self.weight;
        for b in 1..nc {
            let col_base = (b - 1) * kt;
            let pb = p[b];
            for (j, &xj) in xt.iter().enumerate() {
                let col = ld.col_as_slice_mut(col_base + j);
                // Diagonal block `(b, b)`, rows `j..kt`.
                let c_diag = w * pb * (1.0 - pb) * xj;
                if c_diag != 0.0 {
                    for (dst, &xi) in col[col_base + j..col_base + kt].iter_mut().zip(&xt[j..]) {
                        *dst += c_diag * xi;
                    }
                }
                // Strictly lower blocks `(a, b)` for `a > b`, all `0..kt`.
                for (a, &pa) in p.iter().enumerate().skip(b + 1) {
                    let c_off = -w * pa * pb * xj;
                    if c_off == 0.0 {
                        continue;
                    }
                    let row_base = (a - 1) * kt;
                    for (dst, &xi) in col[row_base..row_base + kt].iter_mut().zip(xt) {
                        *dst += c_off * xi;
                    }
                }
            }
        }
        let off = usize::from(icpt);
        let share = 1.0 / nc as f64;
        for b in 1..nc {
            for (i, &r) in self.ridge.iter().enumerate() {
                let gj = (b - 1) * kt + off + i;
                let col = ld.col_as_slice_mut(gj);
                col[gj] += (1.0 - share) * r;
                let neg = -share * r;
                for a in (b + 1)..nc {
                    col[(a - 1) * kt + off + i] += neg;
                }
            }
        }
    }

    /// The prior's information times `b` (first class's frame) into `out`
    /// (length `b.len()`), reading `s.xt` and `s.p` already filled by
    /// [`Self::at_mean`].
    pub(crate) fn frame_mul_at(
        &self,
        icpt: bool,
        kt: usize,
        b: &[f64],
        s: &mut Scratch,
        out: &mut [f64],
    ) {
        let nc = s.p.len();
        // `u_c = x̄̃'b_c` with `b_0 = 0`, then `w q_a (u_a − q·u) x̄̃`.
        s.u.clear();
        s.u.push(0.0);
        for bc in b.chunks_exact(kt) {
            s.u.push(bc.iter().zip(&s.xt).map(|(a, x)| a * x).sum::<f64>());
        }
        let m: f64 = s.p.iter().zip(&s.u).map(|(a, b)| a * b).sum();
        out.fill(0.0);
        for a in 1..nc {
            let r = self.weight * s.p[a] * (s.u[a] - m);
            for (o, &x) in out[(a - 1) * kt..a * kt].iter_mut().zip(&s.xt) {
                *o += r * x;
            }
        }
        // The ridge's `(I − 11'/C) ⊗ diag(ridge)`, each slope's mean over the
        // classes first, a class at a time so that both loops vectorize.
        let slopes = usize::from(icpt)..usize::from(icpt) + self.ridge.len();
        let mean = &mut s.u;
        mean.clear();
        mean.resize(self.ridge.len(), 0.0);
        for bc in b.chunks_exact(kt) {
            for (t, v) in mean.iter_mut().zip(&bc[slopes.clone()]) {
                *t += v;
            }
        }
        for t in mean.iter_mut() {
            *t /= nc as f64;
        }
        for (oc, bc) in out.chunks_exact_mut(kt).zip(b.chunks_exact(kt)) {
            let row = oc[slopes.clone()].iter_mut().zip(&bc[slopes.clone()]);
            for ((o, v), (r, t)) in row.zip(self.ridge.iter().zip(mean.iter())) {
                *o += r * (v - t);
            }
        }
    }

    /// `d'(∇²(−π)) d` at the age 1, the matrix's curvature along `d`.
    pub(crate) fn quad(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        d: &[f64],
        s: &mut Scratch,
    ) -> f64 {
        self.at_mean(icpt, params, kt, s);
        let q = fisher_quad(&s.p, &s.xt, d, kt, &mut s.u);
        self.weight * q + ridge_quad(self.ridge, icpt, kt, d)
    }

    /// Add `H_π d`, the matrix's curvature times `d`, into `out`.
    pub(crate) fn hv_into(
        &self,
        icpt: bool,
        params: &[f64],
        kt: usize,
        d: &[f64],
        s: &mut Scratch,
        out: &mut [f64],
    ) {
        self.at_mean(icpt, params, kt, s);
        fisher_hv(&s.p, &s.xt, self.weight, d, kt, &mut s.u, out);
        let off = usize::from(icpt);
        for c in 0..s.p.len() {
            for (i, r) in self.ridge.iter().enumerate() {
                out[c * kt + off + i] += r * d[c * kt + off + i];
            }
        }
    }
}

/// `Σ_c Σ_i ridge_i d_ci²` over the slopes.
pub(crate) fn ridge_quad(ridge: &[f64], icpt: bool, kt: usize, d: &[f64]) -> f64 {
    let off = usize::from(icpt);
    let mut pen = 0.0;
    for dc in d.chunks_exact(kt) {
        for (di, r) in dc[off..].iter().zip(ridge) {
            pen += r * di * di;
        }
    }
    pen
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

/// The most root-finding passes of the exact step's length.
const EXACT_PASSES: u32 = 100;

#[cfg(test)]
thread_local! {
    /// The values of `ψ'` this thread's [`exact_scale`] searches read.
    pub(super) static EXACT_PASSES_TAKEN: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// The Hessian products this thread's conjugate gradients took
    /// ([`Problem::direction`]).
    pub(super) static CG_PRODUCTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The exact length `t ∈ (0, 1]` of a row's step `Δ` (the module docs,
/// *The exact step*): the root of
///
/// ```text
/// ψ'(t) = w (dz_y − p(t)·dz) + (κ·dzb − K q(t)·dzb) − t h0 + rest
/// ```
///
/// `p(t)` the row's probabilities at `z + t dz`, `q(t)` the mean row's at
/// `zb + t dzb`, `h0 ≥ 0` the past rows' and the rest of the matrix's
/// curvature along `Δ`, and `rest` what makes `ψ'(0) = gd = g'Δ`. `ψ` is
/// concave, so `ψ'` falls: `t = 1` where `ψ'(1) ≥ 0`, the full Newton step,
/// and the root otherwise, by the Illinois form of regula falsi between 0
/// and 1. 1 where `gd` is not a positive finite number.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_scale(
    z: &[f64],
    dz: &[f64],
    y: usize,
    w: f64,
    zb: &[f64],
    dzb: &[f64],
    kappa: &[f64],
    gd: f64,
    h0: f64,
    s: &mut Scratch,
) -> f64 {
    if !(gd > 0.0 && gd.is_finite()) {
        return 1.0;
    }
    let total: f64 = kappa.iter().sum();
    let kd: f64 = kappa.iter().zip(dzb).map(|(a, b)| a * b).sum();
    let h0 = if h0 > 0.0 { h0 } else { 0.0 };
    // The row's and the top-up's own slope at `t`, without `rest`.
    let mut own = |t: f64| {
        s.f.clear();
        s.f.extend(z.iter().zip(dz).map(|(a, b)| a + t * b));
        probs(&s.f, &mut s.p);
        let row = w * (dz[y] - s.p.iter().zip(dz).map(|(a, b)| a * b).sum::<f64>());
        let top = if total > 0.0 {
            s.fo.clear();
            s.fo.extend(zb.iter().zip(dzb).map(|(a, b)| a + t * b));
            probs(&s.fo, &mut s.u);
            kd - total * s.u.iter().zip(dzb).map(|(a, b)| a * b).sum::<f64>()
        } else {
            0.0
        };
        row + top
    };
    let rest = gd - own(0.0);
    let mut slope = |t: f64| own(t) - t * h0 + rest;
    let f1 = slope(1.0);
    if f1 >= 0.0 || !f1.is_finite() {
        return 1.0;
    }
    let (mut lo, mut hi, mut f_lo, mut f_hi) = (0.0_f64, 1.0_f64, gd, f1);
    let mut side = 0i8;
    for _ in 0..EXACT_PASSES {
        if hi - lo <= 1e-12 {
            break;
        }
        let t = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        let t = if t > lo && t < hi { t } else { 0.5 * (lo + hi) };
        let f = slope(t);
        #[cfg(test)]
        EXACT_PASSES_TAKEN.with(|c| c.set(c.get() + 1));
        if !f.is_finite() {
            hi = t;
            break;
        }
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
    if lo > 0.0 { lo } else { hi }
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
    /// (`add_full_info`), the frozen rows' `G_f` in it where the buffer
    /// slides.
    pub info: Vec<f64>,
    pub passes: u32,
    pub converged: bool,
}

/// A sliding buffer's frozen rows (the module docs, *The slide*): their
/// information `G_f` and `h_f` in the first class's frame, which stand for
/// their log-likelihood as `h_f'θ − ½ θ'G_f θ`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frozen<'a> {
    pub info: &'a [f64],
    pub score: &'a [f64],
}

/// The penalized fit of the buffered rows.
pub(crate) struct Problem<'a> {
    pub icpt: bool,
    pub k: usize,
    pub nc: usize,
    /// The offsets a row carries after its features: `C`, or 0.
    pub n_off: usize,
    pub rows: &'a [f64],
    pub width: usize,
    pub v: &'a [f64],
    pub prior: Prior<'a>,
    /// The batch fit's block preconditioner's scale `s = (C − 1)/C` (the
    /// module docs).
    pub s_cut: f64,
    pub frozen: Option<Frozen<'a>>,
}

impl Problem<'_> {
    pub(crate) fn kt(&self) -> usize {
        self.k + usize::from(self.icpt)
    }

    pub(crate) fn m(&self) -> usize {
        self.nc * self.kt()
    }

    pub(crate) fn f(&self) -> usize {
        (self.nc - 1) * self.kt()
    }

    pub(crate) fn n(&self) -> usize {
        self.v.len()
    }

    /// Row `i`'s features, offsets and class.
    pub(crate) fn row(&self, i: usize) -> (&[f64], &[f64], usize) {
        let r = &self.rows[i * self.width..(i + 1) * self.width];
        let (k, o) = (self.k, self.n_off);
        (&r[..k], &r[k..k + o], r[k + o] as usize)
    }

    /// The penalized log-likelihood `Σ_i v_i ln p_{y_i} + π`, and the
    /// frozen rows' quadratic where the buffer slides.
    pub(crate) fn objective(&self, params: &[f64], s: &mut Scratch) -> f64 {
        let kt = self.kt();
        let mut total = 0.0;
        for i in 0..self.n() {
            let (x, o, y) = self.row(i);
            augment(self.icpt, x, &mut s.xt);
            let lz = softmax(params, kt, &s.xt, o, &mut s.z, &mut s.p);
            total += self.v[i] * (s.z[y] - lz);
        }
        if let Some(fr) = self.frozen {
            to_frame(params, kt, &mut s.f);
            let lin: f64 = fr.score.iter().zip(&s.f).map(|(a, b)| a * b).sum();
            total += lin - 0.5 * sym_quad(fr.info, &s.f);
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
            let (x, o, y) = self.row(i);
            let v = self.v[i];
            augment(self.icpt, x, &mut s.xt);
            softmax(params, kt, &s.xt, o, &mut s.z, &mut s.p);
            for c in 0..self.nc {
                let r = v * (f64::from(u8::from(c == y)) - s.p[c]);
                for (gi, &xi) in g[c * kt..(c + 1) * kt].iter_mut().zip(&s.xt) {
                    *gi += r * xi;
                }
            }
            add_info(&s.p, &s.xt, v, grams);
        }
        if let Some(fr) = self.frozen {
            to_frame(params, kt, &mut s.f);
            sym_mul(fr.info, &s.f, &mut s.fo);
            for (r, h) in s.fo.iter_mut().zip(fr.score) {
                *r = h - *r;
            }
            add_from_frame(&s.fo, kt, g);
        }
        self.prior.grad_into(self.icpt, params, kt, 1.0, s, g);
    }

    /// The rows' information at `params` in the first class's frame,
    /// packed (`add_full_info`), the frozen rows' with it.
    pub(crate) fn full_info(&self, params: &[f64], s: &mut Scratch) -> Vec<f64> {
        let kt = self.kt();
        let mut info = match self.frozen {
            Some(fr) => fr.info.to_vec(),
            None => vec![0.0; packed(self.f())],
        };
        for i in 0..self.n() {
            let (x, o, _) = self.row(i);
            augment(self.icpt, x, &mut s.xt);
            softmax(params, kt, &s.xt, o, &mut s.z, &mut s.p);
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
            let (x, o, _) = self.row(i);
            augment(self.icpt, x, &mut xt);
            softmax(params, kt, &xt, o, &mut s.z, &mut s.p);
            fisher_hv(&s.p, &xt, self.v[i], d, kt, &mut s.u, out);
        }
        s.xt = xt;
        if let Some(fr) = self.frozen {
            to_frame(d, kt, &mut s.f);
            sym_mul(fr.info, &s.f, &mut s.fo);
            add_from_frame(&s.fo, kt, out);
        }
        self.prior.hv_into(self.icpt, params, kt, d, s, out);
    }

    /// `d'Hd`, the exact information along `d`.
    pub(crate) fn quad(&self, params: &[f64], d: &[f64], s: &mut Scratch) -> f64 {
        let kt = self.kt();
        let mut q = 0.0;
        let mut xt = std::mem::take(&mut s.xt);
        for i in 0..self.n() {
            let (x, o, _) = self.row(i);
            augment(self.icpt, x, &mut xt);
            softmax(params, kt, &xt, o, &mut s.z, &mut s.p);
            q += self.v[i] * fisher_quad(&s.p, &xt, d, kt, &mut s.u);
        }
        s.xt = xt;
        if let Some(fr) = self.frozen {
            to_frame(d, kt, &mut s.f);
            q += sym_quad(fr.info, &s.f);
        }
        q + self.prior.quad(self.icpt, params, kt, d, s)
    }

    /// The block preconditioner's factors at `params` from the data blocks
    /// `grams` (the module docs' `Ĥ_c`), each into `l`: `false` where a
    /// block has no factor. A sliding buffer's frozen information joins
    /// each class's block as `D'G_f D` does, `D` the map to the frame.
    pub(crate) fn factors(
        &self,
        params: &[f64],
        grams: &[f64],
        s: &mut Scratch,
        l: &mut Vec<Vec<f64>>,
    ) -> bool {
        let kt = self.kt();
        let np = packed(kt);
        let mut h: Vec<f64> = grams.iter().map(|g| g / self.s_cut).collect();
        self.prior
            .info_into(self.icpt, params, kt, self.s_cut, s, &mut h);
        if let Some(fr) = self.frozen {
            for a in 0..self.nc - 1 {
                for b in 0..self.nc - 1 {
                    for i in 0..kt {
                        for j in 0..=i {
                            let (r, c) = (a * kt + i, b * kt + j);
                            let v = if r >= c {
                                fr.info[at(r, c)]
                            } else {
                                fr.info[at(c, r)]
                            };
                            h[at(i, j)] += v;
                            if a == b {
                                h[(a + 1) * np + at(i, j)] += v;
                            }
                        }
                    }
                }
            }
        }
        l.resize(self.nc, Vec::new());
        h.chunks_exact(np)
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
            #[cfg(test)]
            CG_PRODUCTS.with(|c| c.set(c.get() + 1));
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
        let frozen_weight = self.frozen.map_or(0.0, |fr| {
            (0..self.f()).map(|e| fr.info[at(e, e)]).sum::<f64>()
        });
        let scale = self.v.iter().sum::<f64>() + self.prior.weight + frozen_weight.max(0.0);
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

#[cfg(test)]
#[path = "fit_edge_tests.rs"]
mod edge_tests;
#[cfg(test)]
mod arithmetic_tests;
