//! The last row a stream learned from, kept with its state ([`LastRow`]),
//! moved out of `stream.rs`, which had passed the size a source file is
//! held to (task 278, batch 17).

use super::*;

/// One row of a [`ChunkOut`], as a value: the output-struct fields of the
/// last row a stream learned from, kept with its state so that a bank loaded
/// from a file reports the diagnostics as they stood -- `pred`, `resid`,
/// `sigma`, the metrics, the residual quantiles, `n_eff`, `coef`, ... --
/// without the output frame (docs/PLAN.md task 34). Every field is the
/// chunk's buffer with `n_rows = 1`, so the row goes out through
/// [`LastRow::take`] and back in through [`LastRow::to_chunk`] by the one
/// layout `assemble` reads, and a value it holds is the value the output
/// row had, to the bit.
///
/// Every float vector here is annotated for the JSON export
/// ([`rheon_core::humanfloat`]): these are *diagnostics*, and `NaN` is an
/// ordinary value among them -- an unsupervised model has no `pred` or
/// `resid`, and `sigma` is `NaN` until the warm-up ends -- so this is the
/// struct that loses the most to a naive encoding. The msgpack the state
/// file uses is unchanged.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LastRow {
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub pred: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub resid: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub sigma: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub zscore: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub autocorr: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub metrics: Vec<f64>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub scores: Vec<f64>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub interval_scores: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub conformal: Vec<f64>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub conformal_p: Vec<f64>,
    /// Task 221's values; empty, and not written, without them.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub checks: Vec<f64>,
    /// Task 221 (g)'s feature health; empty, and not written, without it.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub health: Vec<f64>,
    /// Windowed two-sample KS feature health; empty, and not written, without it.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub health_ks: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub resid_q: Vec<f64>,
    pub drift: Vec<bool>,
    /// One each under `emit_clocks`, else empty (task 152).
    #[serde(default)]
    pub scored_clock: Vec<Option<ClockValue>>,
    #[serde(default)]
    pub learned_clock: Vec<Option<ClockValue>>,
    /// When the row's target is known, under `emit_clocks` (task 672,
    /// schema 73): not written while empty, so no state without
    /// `emit_clocks` moves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_clock: Vec<Option<ClockValue>>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub n_eff: Vec<f64>,
    #[serde(with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub lam_selected: Vec<f64>,
    /// Each target's own weight under `emit_target_weight` (docs/PLAN.md
    /// task 568); empty, and not written, without it.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_f64_or_tag"
    )]
    pub target_weight: Vec<f64>,
    /// A slot no solve has fit is NaN (review round 4, CC1), as is the mean
    /// of an `ew_class` class no row has carried, so the export tags them.
    #[serde(with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag")]
    pub coef: Vec<Option<Vec<f64>>>,
    #[serde(default, with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub settled: Vec<f64>,
    #[serde(default)]
    pub reason: Vec<u8>,
    #[serde(default, with = "rheon_core::humanfloat::vec_f64_or_tag")]
    pub inflation: Vec<f64>,
    /// The intercept's share is NaN by definition, so the export tags it.
    #[serde(default, with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag")]
    pub support_coef: Vec<Option<Vec<f64>>>,
    /// Under `emit_se_coef` (task 116): NaN where nothing is estimated.
    #[serde(default, with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag")]
    pub se_coef: Vec<Option<Vec<f64>>>,
    /// Under `emit_robust_se` (task 221 (c)), each instance's, `None` on a
    /// row that was not a `coef` row and where none is switched on.
    #[serde(default, with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag")]
    pub se_coef_hc0: Vec<Option<Vec<f64>>>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub se_coef_hc2: Vec<Option<Vec<f64>>>,
    #[serde(default, with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag")]
    pub se_coef_hac: Vec<Option<Vec<f64>>>,
    /// Each coefficient's DFBETAS under `emit_dfbetas`, laid out like
    /// `coef`; empty, and not written, without it (review 584, P4a-4).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub dfbetas: Vec<Option<Vec<f64>>>,
    /// The cluster-robust standard errors under `robust_se_types`'
    /// `"cluster"`; empty, and not written, without it.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub se_coef_cluster: Vec<Option<Vec<f64>>>,
    /// `kalman`'s fixed-lag smoother under `smooth_lag`; empty, and not
    /// written, without one.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub smoothed_coef: Vec<Option<Vec<f64>>>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub smoothed_se: Vec<Option<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smoothed_for: Vec<Option<ClockValue>>,
    /// Fixed-lag smoother outputs under delayed learning (`embargo`,
    /// `label_clock`, or a formula target); empty, and not written, otherwise.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_vec_f64_or_tag"
    )]
    pub smoothed_coef_list: Vec<NestedListRow>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_vec_f64_or_tag"
    )]
    pub smoothed_se_list: Vec<NestedListRow>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "rheon_core::humanfloat::vec_opt_vec_f64_or_tag"
    )]
    pub smoothed_state_list: Vec<Option<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smoothed_for_list: Vec<ClockListRow>,
}

/// Row `ri` of a buffer of `n_rows` rows: in every `ChunkOut` buffer the row
/// is the innermost index, whatever the outer product (`ChunkOut::at`, and
/// the model-major blocks of `metrics`, `conformal` and `resid_q`), so the
/// row's values are the elements `g * n_rows + ri`.
///
/// The empty field's test inlined, the copy not, as [`take_opt_row`]'s.
#[inline(always)]
fn take_row<T: Copy>(dst: &mut Vec<T>, src: &[T], n_rows: usize, ri: usize) {
    if src.is_empty() && dst.is_empty() {
        return;
    }
    copy_row(dst, src, n_rows, ri);
}

/// [`take_row`]'s copy, for a field the spec writes.
#[inline(never)]
fn copy_row<T: Copy>(dst: &mut Vec<T>, src: &[T], n_rows: usize, ri: usize) {
    dst.clear();
    dst.extend(src.iter().skip(ri).step_by(n_rows.max(1)));
}

/// Row `ri` of a `coef`-like buffer, one optional entry per outer slot, cloned
/// into the slots `dst` already holds, so a list of the same length as the last
/// is copied into its memory rather than allocated (task 270, G-1).
///
/// The test for a field the spec does not write is inlined at each call and
/// the copy is not: a grouped bank takes a group's last row on every chunk
/// the group is in, and most specs leave most of these fields empty
/// (task 583).
#[inline(always)]
fn take_opt_row<T: Clone>(dst: &mut Vec<Option<T>>, src: &[Vec<Option<T>>], ri: usize) {
    if src.is_empty() && dst.is_empty() {
        return;
    }
    copy_opt_row(dst, src, ri);
}

/// [`take_opt_row`]'s copy, for a field the spec writes.
#[inline(never)]
fn copy_opt_row<T: Clone>(dst: &mut Vec<Option<T>>, src: &[Vec<Option<T>>], ri: usize) {
    dst.truncate(src.len());
    for (d, s) in dst.iter_mut().zip(src) {
        d.clone_from(&s[ri]);
    }
    let have = dst.len();
    dst.extend(src[have..].iter().map(|s| s[ri].clone()));
}

/// Row `ri` of a flat CSR list buffer into `dst`, reusing existing vectors.
#[inline(always)]
fn take_flat_list_row<T: Copy>(dst: &mut Vec<Option<Vec<T>>>, src: &[FlatListBuf<T>], ri: usize) {
    if src.is_empty() && dst.is_empty() {
        return;
    }
    copy_flat_list_row(dst, src, ri);
}

#[inline(never)]
fn copy_flat_list_row<T: Copy>(dst: &mut Vec<Option<Vec<T>>>, src: &[FlatListBuf<T>], ri: usize) {
    dst.truncate(src.len());
    for (d, s) in dst.iter_mut().zip(src) {
        match s.row_slice(ri) {
            Some(vals) => {
                let v = d.get_or_insert_with(Vec::new);
                v.clear();
                v.extend_from_slice(vals);
            }
            None => *d = None,
        }
    }
    let have = dst.len();
    dst.extend(
        src[have..]
            .iter()
            .map(|s| s.row_slice(ri).map(|vals| vals.to_vec())),
    );
}

/// Row `ri` of a flat CSR nested float list buffer into `dst`.
#[inline(always)]
fn take_flat_nested_row(dst: &mut Vec<NestedListRow>, src: &[FlatNestedF64Buf], ri: usize) {
    if src.is_empty() && dst.is_empty() {
        return;
    }
    copy_flat_nested_row(dst, src, ri);
}

#[inline(never)]
fn copy_flat_nested_row(dst: &mut Vec<NestedListRow>, src: &[FlatNestedF64Buf], ri: usize) {
    dst.truncate(src.len());
    for (d, s) in dst.iter_mut().zip(src) {
        match s.row_elems(ri) {
            Some(elems) => {
                let outer = d.get_or_insert_with(Vec::new);
                outer.truncate(elems.len());
                for (i, e) in elems.enumerate() {
                    let vals = s.elem_slice(e);
                    if i < outer.len() {
                        outer[i].clear();
                        outer[i].extend_from_slice(vals);
                    } else {
                        outer.push(vals.to_vec());
                    }
                }
            }
            None => *d = None,
        }
    }
    let have = dst.len();
    dst.extend(src[have..].iter().map(|s| {
        s.row_elems(ri)
            .map(|elems| elems.map(|e| s.elem_slice(e).to_vec()).collect())
    }));
}

impl LastRow {
    /// Overwrite with row `ri` of `out`, reusing the vectors.
    pub fn take(&mut self, out: &ChunkOut, ri: usize) {
        let n = out.processed.len();
        debug_assert!(ri < n && out.processed[ri]);
        take_row(&mut self.pred, &out.pred, n, ri);
        take_row(&mut self.resid, &out.resid, n, ri);
        take_row(&mut self.sigma, &out.sigma, n, ri);
        take_row(&mut self.zscore, &out.zscore, n, ri);
        take_row(&mut self.autocorr, &out.autocorr, n, ri);
        take_row(&mut self.metrics, &out.metrics, n, ri);
        take_row(&mut self.scores, &out.scores, n, ri);
        take_row(&mut self.interval_scores, &out.interval_scores, n, ri);
        take_row(&mut self.conformal, &out.conformal, n, ri);
        take_row(&mut self.conformal_p, &out.conformal_p, n, ri);
        take_row(&mut self.checks, &out.checks, n, ri);
        take_row(&mut self.health, &out.health, n, ri);
        take_row(&mut self.health_ks, &out.health_ks, n, ri);
        take_row(&mut self.resid_q, &out.resid_q, n, ri);
        take_row(&mut self.drift, &out.drift, n, ri);
        take_row(&mut self.n_eff, &out.n_eff, n, ri);
        take_row(&mut self.scored_clock, &out.scored_clock, n, ri);
        take_row(&mut self.learned_clock, &out.learned_clock, n, ri);
        take_row(&mut self.known_clock, &out.known_clock, n, ri);
        take_row(&mut self.lam_selected, &out.lam_selected, n, ri);
        take_row(&mut self.target_weight, &out.target_weight, n, ri);
        take_opt_row(&mut self.coef, &out.coef, ri);
        take_row(&mut self.settled, &out.settled, n, ri);
        take_row(&mut self.reason, &out.reason, n, ri);
        take_row(&mut self.inflation, &out.inflation, n, ri);
        take_opt_row(&mut self.support_coef, &out.support_coef, ri);
        take_opt_row(&mut self.se_coef, &out.se_coef, ri);
        take_opt_row(&mut self.se_coef_hc0, &out.se_coef_hc0, ri);
        take_opt_row(&mut self.se_coef_hc2, &out.se_coef_hc2, ri);
        take_opt_row(&mut self.se_coef_hac, &out.se_coef_hac, ri);
        take_opt_row(&mut self.dfbetas, &out.dfbetas, ri);
        take_opt_row(&mut self.se_coef_cluster, &out.se_coef_cluster, ri);
        take_opt_row(&mut self.smoothed_coef, &out.smoothed_coef, ri);
        take_opt_row(&mut self.smoothed_se, &out.smoothed_se, ri);
        take_row(&mut self.smoothed_for, &out.smoothed_for, n, ri);
        take_flat_nested_row(&mut self.smoothed_coef_list, &out.smoothed_coef_list, ri);
        take_flat_nested_row(&mut self.smoothed_se_list, &out.smoothed_se_list, ri);
        take_flat_list_row(&mut self.smoothed_state_list, &out.smoothed_state_list, ri);
        take_flat_list_row(&mut self.smoothed_for_list, &out.smoothed_for_list, ri);
    }

    /// A one-row chunk at absolute row `row`, marked processed, for
    /// `assemble`. `Err` when the row is not the shape `spec` writes with
    /// `n_models` instances of `n_slots` slots -- a state file that does not
    /// belong to its spec.
    pub fn to_chunk(
        &self,
        spec: &Spec,
        n_models: usize,
        n_slots: usize,
        row: usize,
    ) -> Result<ChunkOut, String> {
        let mut out = ChunkOut::new(spec, n_models, n_slots, 1);
        let same = [
            out.pred.len() == self.pred.len(),
            out.resid.len() == self.resid.len(),
            out.sigma.len() == self.sigma.len(),
            out.zscore.len() == self.zscore.len(),
            out.autocorr.len() == self.autocorr.len(),
            out.metrics.len() == self.metrics.len(),
            out.scores.len() == self.scores.len(),
            out.interval_scores.len() == self.interval_scores.len(),
            out.conformal.len() == self.conformal.len(),
            out.conformal_p.len() == self.conformal_p.len(),
            out.checks.len() == self.checks.len(),
            out.health.len() == self.health.len(),
            out.health_ks.len() == self.health_ks.len(),
            out.resid_q.len() == self.resid_q.len(),
            out.drift.len() == self.drift.len(),
            out.n_eff.len() == self.n_eff.len(),
            out.lam_selected.len() == self.lam_selected.len(),
            out.target_weight.len() == self.target_weight.len(),
            out.coef.len() == self.coef.len(),
            out.settled.len() == self.settled.len(),
            out.reason.len() == self.reason.len(),
            out.inflation.len() == self.inflation.len(),
            out.support_coef.len() == self.support_coef.len(),
            out.se_coef.len() == self.se_coef.len(),
            out.se_coef_hc0.len() == self.se_coef_hc0.len(),
            out.se_coef_hc2.len() == self.se_coef_hc2.len(),
            out.se_coef_hac.len() == self.se_coef_hac.len(),
            // A last row saved before `dfbetas` was carried has none, and
            // shows it null.
            out.dfbetas.len() == self.dfbetas.len() || self.dfbetas.is_empty(),
            out.se_coef_cluster.len() == self.se_coef_cluster.len(),
            out.scored_clock.len() == self.scored_clock.len(),
            out.learned_clock.len() == self.learned_clock.len(),
            // A last row saved before `known_clock` was carried has none,
            // and shows it null.
            out.known_clock.len() == self.known_clock.len() || self.known_clock.is_empty(),
            out.smoothed_coef.len() == self.smoothed_coef.len(),
            out.smoothed_se.len() == self.smoothed_se.len(),
            out.smoothed_for.len() == self.smoothed_for.len(),
            out.smoothed_coef_list.len() == self.smoothed_coef_list.len(),
            out.smoothed_se_list.len() == self.smoothed_se_list.len(),
            out.smoothed_state_list.len() == self.smoothed_state_list.len(),
            out.smoothed_for_list.len() == self.smoothed_for_list.len(),
        ];
        if same.contains(&false) {
            return Err(format!(
                "it is damaged, since the last row it saved does not match spec {:?}. Load an \
                 undamaged copy of the state file, or rebuild it from its input.",
                spec.name
            ));
        }
        out.rows.push(row);
        out.processed[0] = true;
        out.pred.clone_from(&self.pred);
        out.resid.clone_from(&self.resid);
        out.sigma.clone_from(&self.sigma);
        out.zscore.clone_from(&self.zscore);
        out.autocorr.clone_from(&self.autocorr);
        out.metrics.clone_from(&self.metrics);
        out.scores.clone_from(&self.scores);
        out.interval_scores.clone_from(&self.interval_scores);
        out.conformal.clone_from(&self.conformal);
        out.conformal_p.clone_from(&self.conformal_p);
        out.checks.clone_from(&self.checks);
        out.health.clone_from(&self.health);
        out.health_ks.clone_from(&self.health_ks);
        out.resid_q.clone_from(&self.resid_q);
        out.drift.clone_from(&self.drift);
        out.n_eff.clone_from(&self.n_eff);
        out.lam_selected.clone_from(&self.lam_selected);
        out.target_weight.clone_from(&self.target_weight);
        out.scored_clock.clone_from(&self.scored_clock);
        out.learned_clock.clone_from(&self.learned_clock);
        if !self.known_clock.is_empty() {
            out.known_clock.clone_from(&self.known_clock);
        }
        for (dst, src) in out.coef.iter_mut().zip(&self.coef) {
            dst[0].clone_from(src);
        }
        out.settled.clone_from(&self.settled);
        out.reason.clone_from(&self.reason);
        out.inflation.clone_from(&self.inflation);
        for (dst, src) in out.support_coef.iter_mut().zip(&self.support_coef) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.se_coef.iter_mut().zip(&self.se_coef) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.se_coef_hc0.iter_mut().zip(&self.se_coef_hc0) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.se_coef_hc2.iter_mut().zip(&self.se_coef_hc2) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.se_coef_hac.iter_mut().zip(&self.se_coef_hac) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.dfbetas.iter_mut().zip(&self.dfbetas) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.se_coef_cluster.iter_mut().zip(&self.se_coef_cluster) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.smoothed_coef.iter_mut().zip(&self.smoothed_coef) {
            dst[0].clone_from(src);
        }
        for (dst, src) in out.smoothed_se.iter_mut().zip(&self.smoothed_se) {
            dst[0].clone_from(src);
        }
        out.smoothed_for.clone_from(&self.smoothed_for);
        for (dst, src) in out
            .smoothed_coef_list
            .iter_mut()
            .zip(&self.smoothed_coef_list)
        {
            if let Some(emissions) = src {
                if emissions.is_empty() {
                    dst.push_empty_row(0);
                } else {
                    for e in emissions {
                        dst.push_slice(0, e);
                    }
                }
            }
        }
        for (dst, src) in out.smoothed_se_list.iter_mut().zip(&self.smoothed_se_list) {
            if let Some(emissions) = src {
                if emissions.is_empty() {
                    dst.push_empty_row(0);
                } else {
                    for e in emissions {
                        dst.push_slice(0, e);
                    }
                }
            }
        }
        for (dst, src) in out
            .smoothed_state_list
            .iter_mut()
            .zip(&self.smoothed_state_list)
        {
            if let Some(vals) = src {
                if vals.is_empty() {
                    dst.push_empty_row(0);
                } else {
                    for &v in vals {
                        dst.push(0, v);
                    }
                }
            }
        }
        for (dst, src) in out
            .smoothed_for_list
            .iter_mut()
            .zip(&self.smoothed_for_list)
        {
            if let Some(vals) = src {
                if vals.is_empty() {
                    dst.push_empty_row(0);
                } else {
                    for &v in vals {
                        dst.push(0, v);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Convert a schema-73 `kalman` `smooth_span` `LastRow` (one padded
    /// `m * k` slot per instance, with `None` padding in other targets'
    /// `smoothed_for_list` slots) to schema 74's per-target layout (`m`
    /// unpadded `k`-wide slots per instance).
    pub(crate) fn unpad_v73_smooth_span(&mut self, spec: &Spec) {
        if !(spec.is_kalman_smoother() && spec.smooth_span().is_some()) {
            return;
        }
        let m = spec.m();
        let k = spec.k() + usize::from(spec.fit_intercept);
        let n_models = self.smoothed_coef_list.len();
        if n_models == 0 || self.smoothed_for_list.len() != n_models * m {
            return;
        }
        let has_se = !self.smoothed_se_list.is_empty();
        if has_se && self.smoothed_se_list.len() != n_models {
            return;
        }
        let mut new_coef: Vec<NestedListRow> = vec![None; n_models * m];
        let mut new_se: Vec<NestedListRow> = if has_se {
            vec![None; n_models * m]
        } else {
            Vec::new()
        };
        let mut new_for: Vec<ClockListRow> = vec![None; n_models * m];
        for mi in 0..n_models {
            let old_c = self.smoothed_coef_list[mi].as_deref().unwrap_or(&[]);
            let old_s = if has_se {
                self.smoothed_se_list[mi].as_deref().unwrap_or(&[])
            } else {
                &[]
            };
            for t in 0..m {
                let slot = mi * m + t;
                let Some(labels) = self.smoothed_for_list[slot].as_deref() else {
                    continue;
                };
                for (e, lbl) in labels.iter().enumerate() {
                    if let Some(clock) = *lbl {
                        new_for[slot].get_or_insert_with(Vec::new).push(Some(clock));
                        if let Some(row) = old_c.get(e)
                            && row.len() >= (t + 1) * k
                        {
                            new_coef[slot]
                                .get_or_insert_with(Vec::new)
                                .push(row[t * k..(t + 1) * k].to_vec());
                        }
                        if has_se
                            && let Some(row) = old_s.get(e)
                            && row.len() >= (t + 1) * k
                        {
                            new_se[slot]
                                .get_or_insert_with(Vec::new)
                                .push(row[t * k..(t + 1) * k].to_vec());
                        }
                    }
                }
            }
        }
        self.smoothed_coef_list = new_coef;
        self.smoothed_se_list = new_se;
        self.smoothed_for_list = new_for;
    }
}
