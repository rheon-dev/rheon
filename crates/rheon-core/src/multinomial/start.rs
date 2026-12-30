//! `multinomial`'s start: the buffer of first rows, its tries, the commit's
//! rules and the slide (the module docs, *The start* and *The slide*).

use super::fit::{Fitted, Frozen, Problem, at};
use super::*;

impl Multinomial {
    /// Hold a learned row in the start's buffer, and try the start at each
    /// doubling of the learned rows and where the buffer fills its room,
    /// which slides it while its replay refuses (the module docs).
    pub(super) fn buffer_row(&mut self, xf: &[f64], o: &[f64], c: usize, weight: f64) {
        let m = self.cfg.n_frame();
        let s = &mut self.start;
        s.rows.extend_from_slice(xf);
        s.rows.extend_from_slice(o);
        s.rows.extend_from_slice(&[c as f64, weight, s.decay]);
        if s.tried > 0 && s.learned == refit_rule::midway(s.tried) {
            s.decay_mid = s.decay;
        }
        s.learned = s.learned.saturating_add(1);
        let next = if s.tried == 0 {
            refit_rule::first_check(m, u32::MAX)
        } else {
            refit_rule::next_check(s.tried, u32::MAX)
        };
        let doubling = s.learned >= next;
        let room = self.buffered() + self.frozen_room() >= self.cfg.room_rows();
        if doubling || room {
            self.try_start(doubling, room);
        }
    }

    /// The room's rows the frozen sums take ([`refit_rule::frozen_rows`]).
    pub(super) fn frozen_room(&self) -> u32 {
        refit_rule::frozen_rows(
            self.start.frozen,
            self.cfg.frozen_numbers(),
            self.cfg.buffer_width(),
        )
    }

    /// Whether the room holds a slide's frozen sums beside a first try's
    /// rows (the module docs, *The slide*).
    fn can_slide(&self) -> bool {
        let frozen = refit_rule::frozen_rows(1, self.cfg.frozen_numbers(), self.cfg.buffer_width());
        let first = refit_rule::first_check(self.cfg.n_frame(), u32::MAX);
        frozen.saturating_add(first) <= self.cfg.room_rows()
    }

    /// The first try's start: no slopes, and the intercepts at the
    /// classes' log shares, each at least its floor `R m/C` (the module
    /// docs, *The batch fit*).
    fn cold_start(&self, v: &[f64], unit: f64) -> Vec<f64> {
        let (kt, nc) = (self.cfg.kt(), self.cfg.n_classes);
        let mut params = vec![0.0; nc * kt];
        if !self.cfg.fit_intercept {
            return params;
        }
        let wd = self.cfg.buffer_width();
        let mut by_class = vec![0.0; nc];
        for (r, &vi) in self.start.rows.chunks_exact(wd).zip(v) {
            by_class[r[wd - 3] as usize] += vi;
        }
        let floor = Self::prior_rows(&self.cfg, unit) / nc as f64;
        for (c, n) in by_class.iter().enumerate() {
            params[c * kt] = n.max(floor).ln();
        }
        fit::center(&mut params, kt, nc);
        params
    }

    /// A try of the start at the buffer's rows (the module docs, *The
    /// start* and *The slide*): at a doubling of the learned rows, where the
    /// buffer fills its room, or both. It reads the rows about the
    /// references, which it first moves where a feature has gone from its own.
    pub(super) fn try_start(&mut self, doubling: bool, room: bool) {
        self.settle_levels();
        if self.about.is_empty() {
            self.try_rows(doubling, room);
            return;
        }
        let near = self.about.rows(&self.start.rows, self.cfg.buffer_width());
        let mut given = std::mem::replace(&mut self.start.rows, near);
        self.try_rows(doubling, room);
        // A try frees the oldest rows, or all of them: those left are kept
        // as they were given.
        let left = self.start.rows.len();
        if left > 0 {
            given.drain(..given.len() - left);
            self.start.rows = given;
        }
    }

    /// [`Self::try_start`] on a buffer that holds its rows about the
    /// references.
    fn try_rows(&mut self, doubling: bool, room: bool) {
        let k = self.cfg.n_features;
        let v = self.buffer_weights();
        let unit = self.unit();
        let (mut ridge, mut kappa) = (Vec::new(), Vec::new());
        Self::ridge_into(&self.cfg, unit, &self.mean[..k], &self.spread, &mut ridge);
        Self::kappa_into(&self.cfg, unit, 1.0, &self.class_w, &mut kappa);
        let cold = self.cold_start(&v, unit);
        let sliding = self.start.frozen > 0;
        // The plateau is read before the try starts its count again.
        let plateau = doubling && self.start.tried > 0 && self.plateaued();
        let had_try = self.start.tried > 0;
        let (mean, off) = self.mean_parts();
        let prob = Problem {
            icpt: self.cfg.fit_intercept,
            k,
            nc: self.cfg.n_classes,
            n_off: self.cfg.n_offsets(),
            rows: &self.start.rows,
            width: self.cfg.buffer_width(),
            v: &v,
            // The batch objective's own prior: the top-up and the ridge at
            // its age 1, its curvature the top-up's `K` pseudo-rows'.
            prior: Prior {
                weight: kappa.iter().sum(),
                kappa: &kappa,
                age: 1.0,
                mean,
                off,
                ridge: &ridge,
            },
            s_cut: self.cfg.s_cut(),
            frozen: sliding.then(|| Frozen {
                info: &self.start.frozen_info,
                score: &self.start.frozen_score,
            }),
        };
        // From the recursion's fit where it is the better start on these
        // rows (always, where the buffer slides: the frozen rows hold most
        // of the fit), else from the cold start, and from the other where
        // the first does not converge.
        let mut s = Scratch::default();
        let warm = self
            .start
            .installed
            .then(|| self.params.clone())
            .filter(|p| sliding || prob.objective(p, &mut s) > prob.objective(&cold, &mut s));
        let mut fitted = prob.fit(warm.as_deref().unwrap_or(&cold));
        if !fitted.converged && warm.is_some() {
            let again = prob.fit(&cold);
            if again.converged {
                fitted = again;
            }
        }
        #[cfg(test)]
        {
            let hook = &self.work.hook;
            fitted.converged &= !hook.unconverged;
            if hook.nonfinite {
                fitted.params[0] = f64::NAN;
            }
        }
        let finite = fitted.params.iter().all(|p| p.is_finite())
            && fitted.grams.iter().all(|g| g.is_finite())
            && fitted.info.iter().all(|g| g.is_finite());
        let ok = finite && fitted.converged;
        // What a try at a doubling reads of its converged fit: the replay
        // (not at the first try), and whether the rows determine the fit.
        let read = (doubling && ok).then(|| {
            let replay = if had_try {
                replay(&prob, &self.params, &fitted)
            } else {
                f64::INFINITY
            };
            (replay, settled_rules(&prob, &fitted))
        });
        self.start.passes = fitted.passes;
        if !fitted.converged {
            self.solve_failures += 1;
        }
        let mut commit = false;
        if doubling {
            self.start.tried = self.start.learned;
            self.start.decay_tried = self.start.decay;
            self.start.replayed = false;
        }
        if let Some((replay, rules)) = read {
            #[cfg(test)]
            self.work.hook.tries.push((replay, plateau));
            #[cfg(test)]
            let replay = if self.work.hook.replay_refused {
                f64::INFINITY
            } else {
                replay
            };
            let passed = replay <= refit_rule::REPLAY_CUT;
            // At the plateau more rows add nothing: it stands in for every
            // other rule. While the buffer slides, only the replay reads
            // (the leverages were read before the room filled), as `glm`'s.
            commit = plateau
                || (passed
                    && (sliding
                        || (rules && levels_placed(&self.class_w, self.class_w2, LEVEL_SE_CUT))));
            self.start.replayed = passed || plateau;
            self.install(&fitted);
        }
        let mut keep_recursion = false;
        if !commit && room {
            if self.start.replayed && ok {
                // The replay passed and this fit converged: the recursion
                // follows the rows, and the room commits whatever the other
                // rules read.
                commit = true;
            } else {
                self.reach_room();
                if ok && self.can_slide() {
                    let freeze_at = self.firth_freeze(&fitted, &v, &ridge, &kappa, unit);
                    self.slide(&freeze_at, &v);
                    return;
                } else if ok {
                    // Converged, with no room for the frozen sums beside a
                    // first try's rows: commit the converged batch fit.
                    commit = true;
                } else if self.start.installed {
                    // This try did not converge (or was not finite): commit
                    // the last converged recursion fit rather than installing
                    // an unconverged one.
                    commit = true;
                    keep_recursion = true;
                } else {
                    // Nothing converged to commit or freeze at: the oldest
                    // rows go, as the decay forgets them, so the buffer keeps
                    // its room while the model withholds.
                    let n = (refit_rule::slide_block(self.cfg.room_rows()) as usize)
                        .min(self.buffered() as usize);
                    self.start.rows.drain(..n * self.cfg.buffer_width());
                    return;
                }
            }
        }
        if commit {
            if !keep_recursion {
                self.install(&fitted);
            }
            self.start.done = true;
            self.start.free();
        }
    }

    /// Hand the recursion a batch fit: its parameters and its rows'
    /// information at it, the ridge whole again.
    fn install(&mut self, fitted: &Fitted) {
        self.params.clone_from(&fitted.params);
        self.info.clone_from(&fitted.info);
        self.step_at.clone_from(&fitted.params);
        self.work.read_ok = false;
        self.pull = 0.0;
        self.ridge_age = 1.0;
        self.start.installed = true;
    }

    /// The buffer reached its room with its replay not passed: latched, and
    /// said once by the bank ([`Multinomial::take_room_notice`]).
    fn reach_room(&mut self) {
        if !self.start.at_room {
            self.start.at_room = true;
            self.room_notice = true;
        }
    }

    /// The rows a slide frees: enough so that a full quarter of the usable
    /// post-freeze room ([`refit_rule::slide_block`]) stays free for new rows,
    /// at most every row held.
    fn slide_rows(&self) -> usize {
        let wd = self.cfg.buffer_width();
        let room = self.cfg.room_rows() as usize;
        let held = self.buffered() as usize;
        let frozen = refit_rule::frozen_rows(1, self.cfg.frozen_numbers(), wd) as usize;
        let usable = room.saturating_sub(frozen);
        if usable == 0 {
            return held;
        }
        let block = refit_rule::slide_block(usable as u32) as usize;
        held.saturating_sub(usable.saturating_sub(block)).min(held)
    }

    /// Firth (1993) bias-reduced expansion center for freezing a slide block:
    /// three damped Newton steps from the converged batch MLE `fitted.params`
    /// solving `∇ℓ(θ) + ∇π(θ) + g_J(θ) = 0`, where
    ///
    /// ```text
    /// g_J(θ) = ½ mult Σ_{i ∈ live} v_i μ''_i[V_i] ⊗ x̃_i,   V_i = unit · E_i' H⁻¹ E_i
    /// ```
    ///
    /// with `H = G_live + G_f + P` and `mult = (W_total / W_live).max(1)` once
    /// frozen sums exist, scaling live `g_J` to the total decayed weight.
    /// Falls back cleanly to `fitted.params` if `H` has no factor or any
    /// intermediate value is not finite.
    pub(super) fn firth_freeze(
        &self,
        fitted: &Fitted,
        v: &[f64],
        ridge: &[f64],
        kappa: &[f64],
        unit: f64,
    ) -> Vec<f64> {
        let (k, kt, nc, f) = (
            self.cfg.n_features,
            self.cfg.kt(),
            self.cfg.n_classes,
            self.cfg.n_frame(),
        );
        let q = nc - 1;
        let live_w: f64 = v.iter().sum();
        if !(live_w > 0.0 && live_w.is_finite() && unit > 0.0 && unit.is_finite()) || f == 0 {
            return fitted.params.clone();
        }
        let total_w: f64 = self.class_w.iter().sum();
        let mult = if self.start.frozen > 0 && total_w > live_w && total_w.is_finite() {
            total_w / live_w
        } else {
            1.0
        };
        let icpt = self.cfg.fit_intercept;
        let (mean, off) = self.mean_parts();
        let g_prior = Prior {
            weight: kappa.iter().sum(),
            kappa,
            age: 1.0,
            mean,
            off,
            ridge,
        };
        // Full prior curvature (`weight = prior_rows`) keeps `H` strictly SPD
        // on sparse slide windows while staying homogeneous in `unit`.
        let h_prior = Prior {
            weight: Self::prior_rows(&self.cfg, unit),
            ..g_prior
        };
        let sliding = self.start.frozen > 0;
        let frozen = sliding.then(|| Frozen {
            info: &self.start.frozen_info,
            score: &self.start.frozen_score,
        });
        let wd = self.cfg.buffer_width();
        let no = self.cfg.n_offsets();
        let mut params = fitted.params.clone();
        let mut info = vec![0.0; packed(f)];
        let mut ld = faer::Mat::<f64>::zeros(f, f);
        let mut rhs = faer::Mat::<f64>::zeros(f, q);
        let mut diag = Vec::with_capacity(f);
        let mut chol_work = crate::solve::CholWork::default();
        let mut s = Scratch::default();
        let mut s_row = Scratch::default();
        let mut g = vec![0.0; nc * kt];
        let mut step = vec![0.0; f];
        let mut v_i = vec![0.0; packed(q)];
        let mut vp = Vec::with_capacity(nc);
        let mut vc = Vec::with_capacity(nc);
        let mut mu2 = Vec::with_capacity(nc);
        let strip = fit::tri_strip(f, q);

        for _ in 0..3 {
            if let Some(fr) = frozen {
                info.copy_from_slice(fr.info);
            } else {
                info.fill(0.0);
            }
            g.fill(0.0);
            for (r, &vi) in self.start.rows.chunks_exact(wd).zip(v) {
                if vi <= 0.0 {
                    continue;
                }
                let (x, o, y) = (&r[..k], &r[k..k + no], r[k + no] as usize);
                augment(icpt, x, &mut s_row.xt);
                fit::softmax(&params, kt, &s_row.xt, o, &mut s_row.z, &mut s_row.p);
                fit::add_full_info(&s_row.p, &s_row.xt, vi, &mut info);
                for c in 0..nc {
                    let rc = vi * (f64::from(u8::from(c == y)) - s_row.p[c]);
                    for (dst, &xi) in g[c * kt..(c + 1) * kt].iter_mut().zip(&s_row.xt) {
                        *dst += rc * xi;
                    }
                }
            }
            if let Some(fr) = frozen {
                fit::to_frame(&params, kt, &mut s.f);
                fit::sym_mul(fr.info, &s.f, &mut s.fo);
                for (r, h) in s.fo.iter_mut().zip(fr.score) {
                    *r = h - *r;
                }
                fit::add_from_frame(&s.fo, kt, &mut g);
            }
            g_prior.grad_into(icpt, &params, kt, 1.0, &mut s, &mut g);

            if !fit::factor_dense(
                &info,
                &h_prior,
                icpt,
                &params,
                kt,
                f,
                &mut s,
                &mut ld,
                &mut diag,
                &mut chol_work,
            ) {
                return fitted.params.clone();
            }

            for (r, &vi) in self.start.rows.chunks_exact(wd).zip(v) {
                if vi <= 0.0 {
                    continue;
                }
                let (x, o) = (&r[..k], &r[k..k + no]);
                augment(icpt, x, &mut s_row.xt);
                if s_row.xt.iter().all(|&val| val == 0.0) {
                    continue;
                }
                fit::softmax(&params, kt, &s_row.xt, o, &mut s_row.z, &mut s_row.p);
                rhs.fill(0.0);
                for a in 0..q {
                    rhs.col_as_slice_mut(a)[a * kt..(a + 1) * kt].copy_from_slice(&s_row.xt);
                }
                let mut c0 = 0;
                while c0 < q {
                    let width = strip.min(q - c0);
                    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                        ld.as_ref(),
                        rhs.as_mut().subcols_mut(c0, width),
                        faer::Par::Seq,
                    );
                    c0 += width;
                }
                for a in 0..q {
                    let ua = rhs.col_as_slice(a);
                    for b in 0..=a {
                        let ub = rhs.col_as_slice(b);
                        let dot: f64 = ua.iter().zip(ub).map(|(p, r)| p * r).sum();
                        v_i[at(a, b)] = unit * dot;
                    }
                }
                if !v_i.iter().all(|val| val.is_finite()) {
                    return fitted.params.clone();
                }
                fit::mu2_from_v(&s_row.p, &v_i, None, &mut vp, &mut vc, &mut mu2);
                if !mu2.iter().all(|val| val.is_finite()) {
                    return fitted.params.clone();
                }
                let scale = 0.5 * mult * vi;
                for c in 0..nc {
                    let sc = scale * mu2[c];
                    for (dst, &xi) in g[c * kt..(c + 1) * kt].iter_mut().zip(&s_row.xt) {
                        *dst += sc * xi;
                    }
                }
            }

            step.copy_from_slice(&g[kt..]);
            fit::solve_dense(ld.as_ref(), &mut step);
            if !step.iter().all(|val| val.is_finite()) {
                return fitted.params.clone();
            }
            let sn = step.iter().map(|val| val * val).sum::<f64>().sqrt();
            if !sn.is_finite() {
                return fitted.params.clone();
            }
            let damp = 0.7 * (2.0 / sn.max(1e-12)).min(1.0);
            for c in 1..nc {
                for e in 0..kt {
                    params[c * kt + e] += damp * step[(c - 1) * kt + e];
                }
            }
            fit::center(&mut params, kt, nc);
            if !params.iter().all(|val| val.is_finite()) {
                return fitted.params.clone();
            }
        }
        params
    }

    /// The slide (the module docs): the buffer's oldest rows frozen at the
    /// try's fit `params`, each row's information `v I` and score `v s`
    /// there summed, in the first class's frame, into `G_f` and `h_f = Σ
    /// (v I θ_z + v s)`, and freed. The recursion is not moved.
    fn slide(&mut self, params: &[f64], v: &[f64]) {
        let (k, kt, nc, f) = (
            self.cfg.n_features,
            self.cfg.kt(),
            self.cfg.n_classes,
            self.cfg.n_frame(),
        );
        let (wd, no) = (self.cfg.buffer_width(), self.cfg.n_offsets());
        let n = self.slide_rows();
        let mut info = vec![0.0; packed(f)];
        let mut score = vec![0.0; f];
        let mut s = Scratch::default();
        let mut xt = Vec::new();
        for (r, &vi) in self.start.rows[..n * wd].chunks_exact(wd).zip(v) {
            if vi <= 0.0 {
                continue;
            }
            let y = r[k + no] as usize;
            augment(self.cfg.fit_intercept, &r[..k], &mut xt);
            fit::softmax(params, kt, &xt, &r[k..k + no], &mut s.z, &mut s.p);
            fit::add_full_info(&s.p, &xt, vi, &mut info);
            for c in 1..nc {
                let rc = vi * (f64::from(u8::from(c == y)) - s.p[c]);
                for (o, &x) in score[(c - 1) * kt..c * kt].iter_mut().zip(&xt) {
                    *o += rc * x;
                }
            }
        }
        let mut theta = Vec::new();
        fit::to_frame(params, kt, &mut theta);
        let mut lin = Vec::new();
        fit::sym_mul(&info, &theta, &mut lin);
        let st = &mut self.start;
        if st.frozen == 0 {
            st.frozen_info = vec![0.0; packed(f)];
            st.frozen_score = vec![0.0; f];
        }
        for ((h, a), b) in st.frozen_score.iter_mut().zip(&score).zip(&lin) {
            *h += a + b;
        }
        for (g, a) in st.frozen_info.iter_mut().zip(&info) {
            *g += a;
        }
        st.rows.drain(..n * wd);
        st.frozen = st.frozen.saturating_add(n as u32);
    }

    /// The decay's plateau since the last try (`refit_rule::plateaued`).
    fn plateaued(&self) -> bool {
        let now = self.start.decay;
        refit_rule::plateaued(now / self.start.decay_tried, now / self.start.decay_mid)
    }

    /// Hold the buffer's decay product clear of the underflow: rescaled,
    /// with every row's product at arrival, once it falls below `1e-150`.
    /// A row whose weight has fallen below `1e-300` of a new row's, which
    /// the rescaled product cannot hold, is forgotten, as the decay forgets
    /// it; the oldest go first. A buffer the decay empties (a gap past the
    /// underflow) starts again from no fit.
    pub(super) fn renormalize(&mut self) {
        let now = self.start.decay;
        if now >= 1e-150 {
            return;
        }
        let wd = self.cfg.buffer_width();
        let gone = self
            .start
            .rows
            .chunks_exact(wd)
            .take_while(|r| {
                let v = r[wd - 1] / now;
                v.is_nan() || v > 1e300
            })
            .count();
        self.start.rows.drain(..gone * wd);
        for r in self.start.rows.chunks_exact_mut(wd) {
            r[wd - 1] /= now;
        }
        self.start.decay_tried = (self.start.decay_tried / now).min(f64::MAX);
        self.start.decay_mid = (self.start.decay_mid / now).min(f64::MAX);
        self.start.decay = 1.0;
        if self.start.rows.is_empty() {
            // Every row forgotten, the frozen ones with them: the start
            // begins again from no fit. The room's latch stays.
            let at_room = self.start.at_room;
            self.start = Start::new();
            self.start.at_room = at_room;
        }
    }
}

/// The replay statistic (the module docs): the recursion's fit `b_rec`
/// against the try's batch fit, `√(Δ'HΔ/u)` on the exact information at the
/// batch fit (the frozen rows' and the prior's with it), `u = Σv²/Σv` the
/// weights' own size. Infinite where it cannot be read.
fn replay(prob: &Problem<'_>, rec: &[f64], fitted: &Fitted) -> f64 {
    let (s1, s2) = prob
        .v
        .iter()
        .fold((0.0, 0.0), |(a, b), &v| (a + v, b + v * v));
    let phi = s2 / s1;
    if !(phi > 0.0 && phi.is_finite()) || rec.len() != fitted.params.len() {
        return f64::INFINITY;
    }
    let mut d: Vec<f64> = rec.iter().zip(&fitted.params).map(|(r, b)| r - b).collect();
    fit::center(&mut d, prob.kt(), prob.nc);
    let q = prob.quad(&fitted.params, &d, &mut Scratch::default());
    let l = (q.max(0.0) / phi).sqrt();
    if l.is_finite() { l } else { f64::INFINITY }
}

/// The leverage rules and the prior's share (the module docs): whether the
/// try's rows determine its fit, read from `H = G + P`, `P` the batch
/// objective's own curvature (the top-up's pseudo-rows and the ridge).
fn settled_rules(prob: &Problem<'_>, fitted: &Fitted) -> bool {
    let f = prob.f();
    let mut s = Scratch::default();
    let mut p = vec![0.0; packed(f)];
    prob.prior
        .full_info_into(prob.icpt, &fitted.params, prob.kt(), &mut s, &mut p);
    let h: Vec<f64> = fitted.info.iter().zip(&p).map(|(g, q)| g + q).collect();
    let mut l = Vec::new();
    if !fit::factor(&h, f, &mut l) {
        return false;
    }
    let Some(lev) = leverage(prob, &fitted.params, &l) else {
        return false;
    };
    if !lev.settled(prob.n()) {
        return false;
    }
    // The prior's share of each coordinate the rows touch, `[H⁻¹P]_ee`.
    let mut col = vec![0.0; f];
    for e in (0..f).filter(|&e| fitted.info[at(e, e)] > 0.0) {
        for (i, v) in col.iter_mut().enumerate() {
            *v = if i >= e { p[at(i, e)] } else { p[at(e, i)] };
        }
        fit::solve(&l, &mut col);
        if col[e].is_nan() || col[e] > refit_rule::H_CUT {
            return false;
        }
    }
    true
}

/// Each buffered row's leverage `v_i tr((M_i ⊗ x̃x̃') H⁻¹)` at the fit, in
/// the first class's frame (`M_i = diag p₋ − p₋p₋'`), `l` the factor of
/// `H` (the module docs), read as `refit_rule`'s rules read a fit's.
fn leverage(prob: &Problem<'_>, params: &[f64], l: &[f64]) -> Option<refit_rule::Leverage> {
    let (kt, nc) = (prob.kt(), prob.nc);
    let f = prob.f();
    let mut s = Scratch::default();
    let mut u = vec![vec![0.0; f]; nc - 1];
    let (mut h_max, mut edf, mut hi, mut s1, mut s2) = (0.0_f64, 0.0, 0usize, 0.0, 0.0);
    for i in 0..prob.n() {
        let v = prob.v[i];
        s1 += v;
        s2 += v * v;
        if v <= 0.0 {
            continue;
        }
        let (x, o, _) = prob.row(i);
        augment(prob.icpt, x, &mut s.xt);
        fit::softmax(params, kt, &s.xt, o, &mut s.z, &mut s.p);
        // `u_a = L⁻¹(e_a ⊗ x̃)`, and `h = Σ_ab M_ab u_a'u_b`.
        for (a, ua) in u.iter_mut().enumerate() {
            ua.fill(0.0);
            ua[a * kt..(a + 1) * kt].copy_from_slice(&s.xt);
            fit::forward_from(l, ua, a * kt);
        }
        let mut h = 0.0;
        for a in 1..nc {
            for b in 1..nc {
                let m = s.p[a] * (f64::from(u8::from(a == b)) - s.p[b]);
                if m != 0.0 {
                    h += m * u[a - 1]
                        .iter()
                        .zip(&u[b - 1])
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
                }
            }
        }
        let h = (v * h).min(1.0);
        h_max = h_max.max(h);
        edf += h;
        if h > 0.5 * refit_rule::H_CUT {
            hi += 1;
        }
    }
    (s1 > 0.0 && s1.is_finite() && h_max.is_finite()).then_some(refit_rule::Leverage {
        h_max,
        edf,
        hi_count: hi,
        n_kish: s1 * s1 / s2,
    })
}

#[cfg(test)]
mod survivor_di_tests;
