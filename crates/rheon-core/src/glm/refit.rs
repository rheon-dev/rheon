//! Initial-row level identification and IRLS refit for [`Glm`].

use super::*;

impl Glm {
    /// Target `j`'s row while its level waits: its sums age and take the
    /// row (a target in the family's support at a weight above 0; one whose
    /// sums would not stay finite teaches nothing), and where they then
    /// identify the level, the fit starts from it ([`Self::identify`]).
    pub(super) fn wait_row(
        &mut self,
        j: usize,
        lam: f64,
        weight: f64,
        teaching: Option<f64>,
        o: f64,
    ) {
        let k = self.cfg.k_total();
        let pending_refit = self.refit.get(j).is_some_and(|r| !r.done);
        let (se_cut, confidence) = if pending_refit {
            (self.cfg.max_se, self.cfg.dispersion_confidence)
        } else {
            (level::LEVEL_SE_CUT, level::LEVEL_CONFIDENCE)
        };
        let Self {
            gram, level, work, ..
        } = self;
        let Some(lv) = level[j].as_mut() else {
            return;
        };
        if lam != 1.0 {
            lv.decay(lam);
        }
        let Some(t) = teaching else {
            return;
        };
        // Under an offset the row joins at its rate, `y e^(−o)`, at the
        // weight `w e^((2−p) o)`: under the log link a row of mean `e^o μ`
        // is, to the family's likelihood, a row of mean `μ` at that weight
        // (the module docs, *The offset*).
        let (wt, t) = if lv.raw.is_some() {
            let p = variance_power(&self.cfg.family());
            (weight * ((2.0 - p) * o).exp(), t * (-o).exp())
        } else {
            (weight, t)
        };
        work.g.clear();
        work.g.extend_from_slice(&gram[j]);
        work.s.clear();
        work.s.extend_from_slice(&lv.xy);
        let x = &work.x;
        for i in 0..k {
            let cx = wt * x[i];
            for (m, xm) in x.iter().enumerate().take(i + 1) {
                work.g[at(i, m)] += cx * xm;
            }
            work.s[i] += cx * t;
        }
        let wy2 = lv.wy2 + wt * t * t;
        let w2 = lv.w2 + weight * wt;
        let raw = lv.raw.map(|r| r + weight);
        if !(work.g.iter().chain(&work.s).all(|v| v.is_finite())
            && wy2.is_finite()
            && w2.is_finite())
        {
            return;
        }
        std::mem::swap(&mut gram[j], &mut work.g);
        std::mem::swap(&mut lv.xy, &mut work.s);
        lv.wy2 = wy2;
        lv.w2 = w2;
        lv.raw = raw;
        if lv.identified(&self.cfg.family(), gram[j][0], se_cut, confidence) {
            self.identify(j);
        }
    }

    /// Fit target `j`'s pending refit buffer by penalized IRLS and install
    /// `(G, β)` when it converges without clipped rows and is not dominated by
    /// extreme-leverage rows (requires at least `k_total` buffered rows).
    /// Returns `true` when installed, clearing `fallback` and `cut_step`.
    pub(super) fn try_install_start_irls(&mut self, j: usize) -> bool {
        let k = self.cfg.k_total();
        let nf = self.cfg.n_features;
        let row_w = self.cfg.buffer_width();
        let n_rows = self.refit[j].rows.len() / row_w;
        if n_rows < k {
            return false;
        }
        // The buffer holds the row being learned: its fit is at the ridge
        // that row leaves.
        let cfg = self.cfg_at(self.ridge_row(j));
        let decay = self.refit[j].decay;
        let Some((b, _, true)) = refit_fit_with(&cfg, &self.refit[j].rows, nf, decay, None, None)
        else {
            return false;
        };
        let fam = self.cfg.family();
        let off = usize::from(self.cfg.fit_intercept);
        let mut g = vec![0.0; k * (k + 1) / 2];
        let mut x = vec![1.0; k];
        let mut clipped = false;
        for row in self.refit[j].rows.chunks_exact(row_w) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = self.cfg.eta_buffered(&b, row);
            let Some(wk) = fam.working(eta, row[nf]) else {
                clipped = true;
                break;
            };
            if wk.eta != eta || at_clip(&fam, wk.eta) {
                clipped = true;
                break;
            }
            let c = (row[nf + 1] * decay) * wk.w;
            for i in 0..k {
                for m in 0..=i {
                    g[at(i, m)] += c * x[i] * x[m];
                }
            }
        }
        let ok = !clipped && {
            let mut pen = buffer_penalties_at(&cfg, &self.refit[j].rows, nf, decay);
            let held = if cfg.fit_intercept { cfg.ridge } else { 0.0 };
            let w = &mut self.work;
            if factor_held(&g, &mut pen, held, k, &mut w.l).is_some() {
                w.d.resize(k, 0.0);
                let h_cut = (2.0 * k as f64 / n_rows as f64).clamp(0.5 * ADAPTIVE_H_CUT, 0.5);
                let mut g_bulk = vec![0.0; k * (k + 1) / 2];
                let mut edf = 0.0_f64;
                for row in self.refit[j].rows.chunks_exact(row_w) {
                    x[off..].copy_from_slice(&row[..nf]);
                    let eta = self.cfg.eta_buffered(&b, row);
                    let Some(wk) = fam.working(eta, row[nf]) else {
                        continue;
                    };
                    let c = (row[nf + 1] * decay) * wk.w;
                    if c <= 0.0 {
                        continue;
                    }
                    for (i, &xi) in x.iter().enumerate() {
                        let mut s = xi;
                        for m in 0..i {
                            s -= w.l[at(i, m)] * w.d[m];
                        }
                        w.d[i] = s / w.l[at(i, i)];
                    }
                    let quad: f64 = w.d.iter().map(|t| t * t).sum();
                    let h = (c * quad).min(1.0);
                    edf += h;
                    if h <= h_cut {
                        for i in 0..k {
                            for m in 0..=i {
                                g_bulk[at(i, m)] += c * x[i] * x[m];
                            }
                        }
                    }
                }
                if edf <= 0.0 {
                    false
                } else if n_rows <= 2 * k {
                    true
                } else {
                    let mut l_bulk = Vec::new();
                    let edf_alone = edf_of(&g_bulk, &pen, k, &mut l_bulk, &mut w.d).unwrap_or(0.0);
                    2.0 * edf_alone >= edf
                }
            } else {
                false
            }
        };
        if ok {
            self.gram[j] = g;
            self.beta[j] = b;
            self.reset_rows_share(j);
            self.refit[j].fallback = false;
            self.refit[j].cut_step = false;
            if let Some(valid) = self.work.l_valid.get_mut(j) {
                *valid = false;
            }
        }
        ok
    }

    /// Target `j`'s fit from its identified level: the first Fisher-scoring
    /// pass of the rows so far from `β₀ = (g(ȳ), 0, …)`, read from their
    /// sums, at one weight `W = W(ȳ)` for every row (the module docs, *The
    /// level*): `G = W Σ w x̃x̃'`, `β = β₀ + (G + P)⁻¹ a (Σ w y x̃ − ȳ Σ w x̃)`,
    /// `a = W g'(ȳ)` the score of a unit of `y − μ`. A solve that fails is
    /// counted and leaves `β₀`.
    pub(super) fn identify(&mut self, j: usize) {
        let k = self.cfg.k_total();
        let fam = self.cfg.family();
        let Some(lv) = self.level[j].take() else {
            return;
        };
        if self.level.iter().all(Option::is_none) {
            self.level = Vec::new();
        }
        let pending_refit = self.refit.get(j).is_some_and(|r| !r.done);
        if pending_refit {
            if self.try_install_start_irls(j) {
                return;
            }
            // Fallback to the bounded one-pass start from `g(ȳ)`: withhold
            // under a finite SE gate until exact penalized IRLS installs at
            // full algebraic rank (`k_total` rows), an adaptive check installs
            // a clean fit, or the refit commits (GATE-01).
            self.refit[j].fallback = true;
        }
        let ridge = self.ridge_row(j);
        let Self {
            cfg,
            gram,
            beta,
            work,
            solve_failures,
            dispersion,
            x_square,
            ..
        } = self;
        let g = &mut gram[j];
        let ybar = lv.xy[0] / g[0];
        // On a no-refit path (`LEVEL_SE_CUT = 1/4`, after many waiting rows),
        // the dispersion's sums start from the level's own Pearson statistic,
        // `Σ w (y − ȳ)²/V(ȳ)` on `Σw − Σw²/Σw` degrees of freedom, as `G` and
        // `β` start from its rows. While a refit is pending, the level opens
        // at `max_se` (often only a handful of rows, selected for low sample
        // spread), so seeding Pearson as deviance biases the heavy-tailed
        // dispersion bound low; leave `dispersion` at zero so the recursive
        // unit deviances after identification (and the refit's commit) supply
        // it directly.
        if !pending_refit
            && let Some(d) = dispersion.get_mut(DISPERSION_SUMS * j..DISPERSION_SUMS * (j + 1))
        {
            let (sw, swy) = (g[0], lv.xy[0]);
            let pearson = (lv.wy2 - swy * ybar).max(0.0) / fam.variance(ybar);
            let df = lv.raw_or(sw) - lv.w2 / sw;
            if pearson.is_finite() && df.is_finite() && df > 0.0 {
                let dev = df * deviance_at(fam.family, pearson / df);
                d.copy_from_slice(&[dev, df, pearson, df]);
            }
        }
        let eta0 = fam.start_eta(ybar);
        beta[j].iter_mut().for_each(|b| *b = 0.0);
        beta[j][0] = eta0;
        let Some(wk) = fam.working(eta0, ybar) else {
            g.iter_mut().for_each(|v| *v = 0.0);
            return;
        };
        let nf = cfg.n_features;
        if cfg.keeps_means() {
            penalties_into(cfg, ridge, &x_square[j * nf..(j + 1) * nf], &mut work.pen);
        }
        let a = wk.w * fam.link_deriv(wk.mu);
        work.s.clear();
        work.s
            .extend((0..k).map(|i| a * (lv.xy[i] - wk.mu * g[at(i, 0)])));
        work.s[0] = 0.0;
        g.iter_mut().for_each(|v| *v *= wk.w);
        if solve_ridged(g, &work.pen, &work.s, k, &mut work.l, &mut work.d) {
            for (b, d) in beta[j].iter_mut().zip(&work.d) {
                *b += d;
            }
        } else {
            *solve_failures += 1;
        }
        self.reset_rows_share(j);
    }

    /// Target `j`'s refit, on the row that filled its buffer (fixed count or
    /// span), or at an adaptive doubling check (committing once leverage and
    /// Kish criteria hold and its replay passes, or a decay/outlier plateau
    /// is reached; at the room it slides or commits, `glm/adaptive.rs`; under
    /// the inverse and power links every commit but the room's only while no
    /// row owns the fit, [`deletion_move`]).
    pub(super) fn run_refit(&mut self, j: usize, due: Option<RefitDue>) {
        // The buffer holds the row being learned: the refit's objective is
        // at the ridge that row leaves, `R` at the weights' own size.
        let cfg_r = self.cfg_at(self.ridge_row(j));
        let nf = self.cfg.n_features;
        // Read before the check starts the count again.
        let plateau_kept = crate::refit_rule::plateaued(self.refit[j].kept, self.refit[j].kept_mid);
        // A sliding buffer's fit starts from the recursion's: the frozen
        // rows hold most of the fit, and the rows held are its newest.
        let start = (self.refit[j].frozen > 0).then(|| self.beta[j].clone());
        let fit = refit_fit_with(
            &cfg_r,
            &self.refit[j].rows,
            nf,
            self.refit[j].decay,
            self.refit[j].frozen(),
            start.as_deref(),
        );
        if let Some(due) = due {
            let mut replay = f64::INFINITY;
            if due.doubling {
                let (committed, read) = self.adaptive_check(j, &cfg_r, fit.as_ref(), plateau_kept);
                if committed {
                    return;
                }
                replay = read;
            }
            if !due.room {
                return;
            }
            // At the room a try between doublings reads the last doubling's
            // replay: one read over a few rows would pass for want of rows
            // to lag on.
            if !due.doubling && self.refit[j].replayed {
                replay = 0.0;
            }
            // The room is full and the replay has not passed: the buffer
            // slides, its oldest rows frozen at the try's fit (the module
            // docs, *The replay and the slide*). Where the replay passed,
            // the recursion follows the rows, and the room commits whatever
            // the other rules said, as does a try with no converged fit to
            // freeze at.
            // Under the inverse and power links no row is frozen: a row's
            // deviance is no quadratic away from the fit it would be frozen
            // at, its curvature growing without bound as `η` falls (the
            // module docs, *The exact row step*), and the room commits,
            // said as the slide is.
            if replay > crate::refit_rule::REPLAY_CUT {
                self.reached_room(j);
                if let Some((b, _, true)) = &fit
                    && self.cfg.family().link.defined_at_zero()
                {
                    self.slide(j, &cfg_r, b);
                    return;
                }
            }
        }
        let k = self.cfg.k_total();
        let was_waiting = self.waits(j);
        self.clear_level(j);
        let decay = self.refit[j].decay;
        let rows = std::mem::take(&mut self.refit[j].rows);
        let frozen = std::mem::take(&mut self.refit[j].frozen_gram);
        let r = &mut self.refit[j];
        r.free();
        r.done = true;
        r.cut_step = false;
        r.fallback = false;
        match fit {
            Some((b, passes, converged)) => {
                r.passes = passes;
                if !converged {
                    self.solve_failures += 1;
                }
                let fam = self.cfg.family();
                let off = usize::from(self.cfg.fit_intercept);
                let tracked = self.tracks_dispersion();
                let g = &mut self.gram[j];
                g.fill(0.0);
                if frozen.len() == g.len() {
                    g.copy_from_slice(&frozen);
                }
                let x = &mut self.work.x;
                let (mut pearson, mut w_sum) = (0.0_f64, 0.0_f64);
                let mut deviance = 0.0_f64;
                for row in rows.chunks_exact(self.cfg.buffer_width()) {
                    x[off..].copy_from_slice(&row[..nf]);
                    let eta = self.cfg.eta_buffered(&b, row);
                    let v = row[nf + 1] * decay;
                    w_sum += v;
                    let Some(wk) = fam.working(eta, row[nf]) else {
                        continue;
                    };
                    // A row the link clips has no curvature in the fit's
                    // objective, flat in its `η` there ([`refit_fit`]): it
                    // gives `G` none, where its weight at the clip (`e³⁰`
                    // under the Poisson's log link) froze `G` for
                    // thousands of rows after the refit.
                    if wk.eta != eta {
                        continue;
                    }
                    let r = row[nf] - wk.mu;
                    pearson += v * r * r / fam.variance(wk.mu);
                    if tracked {
                        deviance += v * fam.unit_deviance(row[nf], wk.mu);
                    }
                    let c = v * wk.w;
                    for i in 0..k {
                        for m in 0..=i {
                            g[at(i, m)] += c * x[i] * x[m];
                        }
                    }
                }
                self.beta[j] = b;
                self.reset_rows_share(j);
                if tracked {
                    let pen = buffer_penalties_at(&cfg_r, &rows, nf, decay);
                    let w = &mut self.work;
                    if let Some(edf) = edf_of(&self.gram[j], &pen, k, &mut w.l, &mut w.d) {
                        let positive = holds_positive(&self.cfg, &rows, nf, decay);
                        self.seed_dispersion(j, deviance, pearson, w_sum, edf, positive);
                    }
                }
                if let Some(valid) = self.work.l_valid.get_mut(j) {
                    *valid = false;
                }
            }
            None => {
                r.failed = true;
                self.solve_failures += 1;
                if was_waiting {
                    self.gram[j].fill(0.0);
                    self.reset_rows_share(j);
                }
            }
        }
    }
}

/// The penalized objective over a buffer's rows at the penalty of their own
/// mean squares ([`buffer_penalties`]): [`objective_with`].
#[cfg(test)]
pub(super) fn objective(cfg: &GlmCfg, fam: &Family, rows: &[f64], nf: usize, b: &[f64]) -> f64 {
    objective_with(
        cfg,
        fam,
        rows,
        nf,
        1.0,
        &buffer_penalties_at(cfg, rows, nf, 1.0),
        b,
        None,
    )
}

/// The penalized objective `Σ v d(y, μ)/2 + Σ_i P_i b_i²/2` over a
/// buffer's rows, `P` the penalty's diagonal in `pen`, `inf` where a row's
/// `η` gives no mean.
#[allow(clippy::too_many_arguments)]
fn objective_with(
    cfg: &GlmCfg,
    fam: &Family,
    rows: &[f64],
    nf: usize,
    decay: f64,
    pen: &[f64],
    b: &[f64],
    frozen: Option<Frozen<'_>>,
) -> f64 {
    let mut f = frozen.map_or(0.0, |z| z.value(b));
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let eta = cfg.eta_buffered(b, row);
        let Some((_, mu)) = fam.mean(eta) else {
            return f64::INFINITY;
        };
        f += 0.5 * (row[nf + 1] * decay) * fam.unit_deviance(row[nf], mu);
    }
    f + 0.5 * pen.iter().zip(b).map(|(p, v)| p * v * v).sum::<f64>()
}

/// `score(b)·d`, the score `Σ v W (z − η) x̃ − P b` at `b` read along
/// `d`: the objective's slope along `−d`. `None` where a row's `η` gives
/// no mean. A row whose `η` the link clips ([`crate::family::ETA_CLIP`])
/// has no score: the objective reads its clipped mean, flat in `η` there.
#[allow(clippy::too_many_arguments)]
fn score_along(
    cfg: &GlmCfg,
    fam: &Family,
    rows: &[f64],
    nf: usize,
    decay: f64,
    pen: &[f64],
    b: &[f64],
    d: &[f64],
) -> Option<f64> {
    let mut s = -b
        .iter()
        .zip(d)
        .zip(pen)
        .map(|((u, v), p)| p * u * v)
        .sum::<f64>();
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let eta = cfg.eta_buffered(b, row);
        let wk = fam.working(eta, row[nf])?;
        if wk.eta != eta {
            continue;
        }
        s += (row[nf + 1] * decay) * wk.score * dot_aug(d, &row[..nf], cfg.fit_intercept);
    }
    Some(s)
}

/// Each step the line search weighs: where it stood, how far along the
/// step it looked, and whether it read the change from the slopes.
#[cfg(test)]
pub(super) type Look = (Vec<f64>, f64, bool);

#[cfg(test)]
thread_local! {
    pub(super) static LOOKS: std::cell::RefCell<Vec<Look>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The halvings of a step the line search tries: from 1 to below `1e-12`,
/// `2⁻⁴⁰`. A count rather than a test of the step's size, so that a line
/// search that stopped halving would end, wrongly, rather than never.
const HALVINGS: u32 = 40;

/// How small a change of the objective, relative to `1 + |F|`, the line
/// search reads from the slopes rather than from `F` itself (the
/// [`refit_fit`] docs).
const UNSEEN: f64 = 1e-10;

/// A buffer's rows fitted by penalized IRLS with step halving, from the
/// intercept at the link of the targets' weighted mean: the fit, the
/// passes it took, and whether it converged. `None` where the start or a
/// pass is not finite.
///
/// Each pass solves `(G + R I) d = s` for the Fisher step `d` (`s` the
/// score) and halves `t` from 1 until `b + t d` does not raise the
/// objective `F`. Two things keep the answer the same on every platform,
/// whose `exp`, `ln` and `powf` differ in their last bits:
///
/// - **a change too small for `F` to show is read from the slopes.** Where
///   the step's predicted fall `t s'd (1 − t/2)` is under `1e-10 (1 + |F|)`,
///   `F`'s own rounding (its terms are far larger than their sum near the
///   fit) can hide or invert it, and a comparison of `F` would decide the
///   step by its last bits. There the step stands when the trapezoid rule
///   on the slopes at its two ends, exact for a quadratic, says `F` did not
///   rise: `s(b)'d + s(b + t d)'d ≥ 0`.
/// - **the fit runs to its rounding.** Fisher scoring converges only
///   linearly where the link is not the family's canonical one (the Gamma's
///   log link, 0.6 a pass in a fixture here), so a stop at a fixed step size
///   leaves the fit that step's multiple from its fixed point, and which
///   pass first passes the test is a last-bit matter: on 2026-11-21 such a
///   stop moved a Gamma fit's prediction by 2e-8 between macOS and x86-64.
///   It converges once the full step is at the fit's rounding, `4ε (1 +
///   max|b|)`; or under `1e-11 (1 + max|b|)` and no smaller than the pass
///   before's, which a contracting iteration reaches only at its rounding;
///   or once no step does not raise `F` where the full step's predicted
///   fall is below what `F` shows. No step lowering `F` where the full
///   step should is no convergence: the fit stands, reported unconverged.
///
/// The log and logit links clip `η` ([`crate::family::ETA_CLIP`]), so `F`
/// is flat in a row's `η` past the clip: there the row has no score, and
/// the start is held inside the clip. A target whose mean is past the clip
/// is then fitted at the clip's edge, the nearest mean the link gives.
#[cfg(test)]
pub(super) fn refit_fit(cfg: &GlmCfg, rows: &[f64], nf: usize) -> Option<(Vec<f64>, u32, bool)> {
    refit_fit_with(cfg, rows, nf, 1.0, None, None)
}

/// [`refit_fit`] beside a sliding buffer's frozen rows (`frozen`, their
/// quadratic added to the objective, its curvature to each pass), from
/// `start` where it is given and the objective is finite there, else from
/// the rows' level.
pub(super) fn refit_fit_with(
    cfg: &GlmCfg,
    rows: &[f64],
    nf: usize,
    decay: f64,
    frozen: Option<Frozen<'_>>,
    start: Option<&[f64]>,
) -> Option<(Vec<f64>, u32, bool)> {
    let fam = cfg.family();
    let k = cfg.k_total();
    let off = usize::from(cfg.fit_intercept);
    let (mut sv, mut svy) = (0.0, 0.0);
    // Under an offset, `Σ v e^o` and `Σ v o` beside them: the start's level
    // is the rows' at no offset (the module docs, *The offset*).
    let (mut sve, mut svo) = (0.0, 0.0);
    for row in rows.chunks_exact(cfg.buffer_width()) {
        let v = row[nf + 1] * decay;
        sv += v;
        svy += v * row[nf];
        if cfg.has_offset() {
            let o = cfg.offset_of(&row[nf + 2..]);
            sve += v * o.exp();
            svo += v * o;
        }
    }
    let mut b = vec![0.0; k];
    if off == 1 && sv > 0.0 {
        // Held inside the clip of the log and logit links, where the
        // objective has a slope: past it the mean is flat in `η`.
        b[0] = match cfg.link {
            // Under an offset the log link's start is the intercept-only
            // Poisson fit's, `ln(Σ v y / Σ v e^o)`, the level of the rows'
            // rates.
            GlmLink::Log if cfg.has_offset() && sve > 0.0 && sve.is_finite() => fam
                .start_eta(svy / sve)
                .clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP),
            GlmLink::Log | GlmLink::Logit | GlmLink::Probit | GlmLink::CLogLog => fam
                .start_eta(svy / sv)
                .clamp(-crate::family::ETA_CLIP, crate::family::ETA_CLIP),
            GlmLink::Inverse | GlmLink::Power | GlmLink::Identity | GlmLink::Sqrt => {
                fam.start_eta(svy / sv) - svo / sv
            }
        };
    }
    let mut pen = buffer_penalties_at(cfg, rows, nf, decay);
    let held = if cfg.fit_intercept { cfg.ridge } else { 0.0 };
    if let Some(s0) = start.filter(|s0| s0.len() == k && s0.iter().all(|v| v.is_finite()))
        && objective_with(cfg, &fam, rows, nf, decay, &pen, s0, frozen).is_finite()
    {
        b.copy_from_slice(s0);
    }
    let mut f = objective_with(cfg, &fam, rows, nf, decay, &pen, &b, frozen);
    if !f.is_finite() && off == 1 && sv > 0.0 && cfg.has_offset() && !cfg.link.defined_at_zero() {
        // Under a domain-restricted link, every row needs `η` inside the
        // link's open range: `(0, 1)` for `(Binomial, Identity)` (centered at
        // the offset midpoint `0.5 - 0.5 * (lowest + highest)`), and `(0, ∞)`
        // for the rest (shifted past the lowest offset).
        if cfg.family == GlmFamily::Binomial && cfg.link == GlmLink::Identity {
            let (lowest, highest) = rows
                .chunks_exact(cfg.buffer_width())
                .map(|row| cfg.offset_of(&row[nf + 2..]))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| {
                    (lo.min(o), hi.max(o))
                });
            b[0] = 0.5 - 0.5 * (lowest + highest);
        } else {
            let lowest = rows
                .chunks_exact(cfg.buffer_width())
                .map(|row| cfg.offset_of(&row[nf + 2..]))
                .fold(f64::INFINITY, f64::min);
            b[0] = fam.start_eta(svy / sv) - lowest;
        }
        f = objective_with(cfg, &fam, rows, nf, decay, &pen, &b, frozen);
    }
    if !f.is_finite() {
        return None;
    }
    let (mut hess, mut grad, mut l, mut d) = (
        vec![0.0; k * (k + 1) / 2],
        vec![0.0; k],
        Vec::new(),
        Vec::new(),
    );
    let mut x = vec![1.0; k];
    let mut trial = vec![0.0; k];
    let mut last = f64::INFINITY;
    for pass in 1..=GLM_REFIT_PASSES {
        hess.fill(0.0);
        for ((g, bi), p) in grad.iter_mut().zip(&b).zip(&pen) {
            *g = -p * bi;
        }
        if let Some(z) = frozen {
            hess.copy_from_slice(z.gram);
            for (i, (g, h)) in grad.iter_mut().zip(z.score).enumerate() {
                *g += h - z.gram_row(i, &b);
            }
        }
        for row in rows.chunks_exact(cfg.buffer_width()) {
            x[off..].copy_from_slice(&row[..nf]);
            let eta = cfg.eta_buffered(&b, row);
            let wk = fam.working(eta, row[nf])?;
            // A row the link clips has no slope or curvature in `F`, flat
            // in its `η` there: no score (`score_along`) and no weight, so
            // the step past the clip is the penalty's, back to its edge.
            let (c, s) = if wk.eta == eta {
                let v = row[nf + 1] * decay;
                (v * wk.w, v * wk.score)
            } else {
                (0.0, 0.0)
            };
            for i in 0..k {
                for m in 0..=i {
                    hess[at(i, m)] += c * x[i] * x[m];
                }
                grad[i] += s * x[i];
            }
        }
        // Where no row gives the intercept curvature (every row past the
        // clip), the step holds it by `R` toward the fit as it stands: a
        // damping of the solve that leaves the objective, and so its
        // minimiser, as it was.
        solve_held(&hess, &mut pen, held, &grad, k, &mut l, &mut d)?;
        let size = b.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let full = d.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let floor = full <= 4.0 * f64::EPSILON * (1.0 + size);
        if floor || (full <= 1e-11 * (1.0 + size) && full >= last) {
            return Some((b, pass, true));
        }
        last = full;
        // `s'd = d'(G + R I)d`: the objective's fall along `d` at `t = 0`.
        let slope: f64 = grad.iter().zip(&d).map(|(g, v)| g * v).sum();
        let unseen = UNSEEN * (1.0 + f.abs());
        let mut t = 1.0;
        let mut fresh = f;
        let mut fell = false;
        for _ in 0..HALVINGS {
            for i in 0..k {
                trial[i] = b[i] + t * d[i];
            }
            fresh = objective_with(cfg, &fam, rows, nf, decay, &pen, &trial, frozen);
            fell = if t * slope * (1.0 - 0.5 * t) > unseen {
                #[cfg(test)]
                crate::scratch::with_borrow_mut(&LOOKS, |l| l.push((b.clone(), t, false)));
                // A fall `F` should show and does not show at all: the step
                // crossed the link's clip, past which `F` is flat in every
                // row it moves (the intercept, unpenalized, has nothing to
                // hold it there). The fit stands, a minimiser: no step along
                // `d` lowers `F`.
                if fresh == f {
                    return Some((b, pass, true));
                }
                fresh < f
            } else {
                #[cfg(test)]
                crate::scratch::with_borrow_mut(&LOOKS, |l| l.push((b.clone(), t, true)));
                fresh.is_finite()
                    && score_along(cfg, &fam, rows, nf, decay, &pen, &trial, &d)
                        .map(|at_t| at_t + frozen.map_or(0.0, |z| z.score_along(&trial, &d)))
                        .is_some_and(|at_t| slope + at_t >= 0.0)
            };
            if fell {
                break;
            }
            t *= 0.5;
        }
        // No step along `d` lowers `F`: the fit is a minimiser only where
        // the full step's predicted fall is itself too small for `F` to
        // show. Otherwise the step left the link's domain or crossed a
        // clip, and the fit stands unconverged, counted.
        if !fell {
            return Some((b, pass, 0.5 * slope <= unseen));
        }
        b.copy_from_slice(&trial);
        f = fresh;
    }
    Some((b, GLM_REFIT_PASSES, false))
}
