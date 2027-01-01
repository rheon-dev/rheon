//! Optional extensions to [`super::BocpdCfg`] and [`super::Bocpd`]:
//!
//! - Negative-binomial run-length hazard (`nb_hazard: Option<(usize, f64)>`).
//! - Known-variance normal emission (`obs_var: Option<Vec<f64>>`).
//! - Runtime per-group state byte cap (`max_state_bytes: Option<u64>`, default
//!   256 KiB, at most the run's max_total_bytes).
//! - Known-variance predictive log-density and posterior mean helpers.
//! - Suffix-trimmed `Serialize` for [`super::BocpdCfg`] and [`super::Bocpd`]
//!   preserving pre-existing fixture bytes. Its no-holes rule once kept the
//!   positional encoding readable; a state is read by name now (review 584,
//!   CC3), and the rule stays because it sets the bytes saved states hold.

use serde::{Deserialize, Serialize};

use super::birth::BocpdPriorLevel;
use super::hazard::NbHazardTable;
use super::start::BocpdStart;
use super::{Bocpd, BocpdCfg, BocpdEmission, Run};
use crate::clock_span::{DEFAULT_STATE_BYTES, check_max_state_bytes};

/// Optional configuration extensions held in one trailing field on
/// [`BocpdCfg`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BocpdCfgExtras {
    /// Negative-binomial run-length hazard `(k, p)` with `k >= 1` and
    /// `0 < p <= 1`. Per learned row only; refused beside `hazard`,
    /// `hazard_rows`, and `hazard_col`.
    pub nb_hazard: Option<(usize, f64)>,
    /// Known observation variance per feature (`len == 1` or `len == d`),
    /// positive and finite; active under `BocpdEmission::KnownVariance`.
    pub obs_var: Option<Vec<f64>>,
    /// Per-group byte cap for live runs (default 256 KiB, at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// How each newborn run chooses its prior mean (`Fixed` vs. `Birth`).
    /// Skipped when `Fixed` so pre-existing fixtures keep their bytes.
    #[serde(default, skip_serializing_if = "BocpdPriorLevel::is_fixed")]
    pub prior_level: BocpdPriorLevel,
    /// How far from a break, as a share of its age, the nearest run kept may
    /// have begun ([`super::spaced`]); `None` or `inf` for `prune_below`
    /// alone. Skipped when `None` so pre-existing fixtures keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_break_date_error: Option<f64>,
    /// The scales from the rest at which a value of the first rows is left
    /// out of the prior they set ([`super::start`]); `None` or `inf` for
    /// none. Skipped when `None`, as the fields above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_outlier_threshold: Option<f64>,
    /// How the full covariance's prior is made. Skipped when it is every
    /// release's to 2.4.0, which a configuration without it means.
    #[serde(default, skip_serializing_if = "BocpdStart::is_sample")]
    pub start: BocpdStart,
}

impl BocpdCfgExtras {
    pub fn is_empty(&self) -> bool {
        self.nb_hazard.is_none()
            && self.obs_var.is_none()
            && self.max_state_bytes.is_none()
            && self.prior_level.is_fixed()
            && self.max_break_date_error.is_none()
            && self.warm_outlier_threshold.is_none()
            && self.start.is_sample()
    }
}

impl BocpdCfg {
    /// Negative-binomial hazard parameters `(k, p)`, if configured.
    pub fn nb_hazard(&self) -> Option<(usize, f64)> {
        self.extras.as_deref().and_then(|e| e.nb_hazard)
    }

    /// Known observation variance vector (`len == 1` or `len == d`), if
    /// configured.
    pub fn obs_var(&self) -> Option<&[f64]> {
        self.extras.as_deref().and_then(|e| e.obs_var.as_deref())
    }

    /// Known observation variance of feature `i` (caller guarantees
    /// `KnownVariance`).
    #[inline]
    pub(super) fn obs_var_at(&self, i: usize) -> f64 {
        let v = self
            .obs_var()
            .expect("KnownVariance emission always carries obs_var");
        if v.len() == 1 { v[0] } else { v[i] }
    }

    /// Configured per-group state byte cap, if any.
    pub fn max_state_bytes(&self) -> Option<u64> {
        self.extras.as_deref().and_then(|e| e.max_state_bytes)
    }

    /// Validate all fields in `self.extras` and known-variance interactions.
    pub(super) fn validate_extras(&self, no: &mut crate::Refusals) {
        let d = self.n_features;
        let ex = self.extras.as_deref();

        if let Some((k, p)) = ex.and_then(|e| e.nb_hazard) {
            if k == 0 {
                no.refuse(
                    "bocpd: hazard_k must be at least 1, but it is 0. Set hazard_k to a positive \
                     integer shape for the negative-binomial run-length distribution.",
                );
            }
            if !(p.is_finite() && p > 0.0 && p <= 1.0) {
                no.refuse(format!(
                    "bocpd: hazard_p must be finite, above 0, and at most 1, but it is {p}. Set \
                     hazard_p to a probability in (0, 1]."
                ));
            }
            if self.hazard_on_clock {
                no.refuse(
                    "bocpd: hazard_kind=\"neg_binomial\" cannot be used with clock hazard: the \
                     negative-binomial hazard counts learned rows. Leave hazard out, or use \
                     hazard_kind=\"constant\".",
                );
            }
            if self.hazard_from_row {
                no.refuse(
                    "bocpd: hazard_kind=\"neg_binomial\" cannot be used with hazard_col. Leave \
                     hazard_col out, or use hazard_kind=\"constant\".",
                );
            }
        }

        self.check_max_break_date_error(no);
        self.check_warm_outlier_threshold(no);

        if self.is_birth() && self.prior_mean.is_some() {
            no.refuse(
                "bocpd: prior_level=\"birth\" cannot be used with mean_prior: mean_prior fixes \
                 one prior mean for every run, while prior_level=\"birth\" centers each new run \
                 on the level at its birth. Leave out mean_prior, or set prior_level=\"fixed\".",
            );
        }

        no.take(check_max_state_bytes(
            "bocpd",
            ex.and_then(|e| e.max_state_bytes),
        ));
        // The live runs are held to the cap as a count, known here: one too
        // small for two runs (the empty one a change arrives on, and one
        // with data) could hold no changepoint.
        let per = run_words(self.emission, self.is_birth(), d).saturating_mul(8);
        let cap = ex
            .and_then(|e| e.max_state_bytes)
            .unwrap_or(DEFAULT_STATE_BYTES);
        if per > 0 && cap / per < 2 {
            no.refuse(format!(
                "bocpd: {cap_w0} holds {} live runs of {per} bytes each at \
                 {d} features, and the model needs two at least: the empty run a change \
                 arrives on and one with data. {raise_w}.",
                cap / per,
                raise_w = crate::cap_words::raise_or_more(2 * per),
                cap_w0 = crate::cap_words::cap_of(cap)
            ));
        }

        match (self.emission, ex.and_then(|e| e.obs_var.as_deref())) {
            (BocpdEmission::KnownVariance, None) => {
                no.refuse(
                    "bocpd: known-variance emission needs obs_var, the known observation variance \
                     per feature. Give one positive value or one per feature.",
                );
            }
            (BocpdEmission::KnownVariance, Some(v)) => {
                if v.len() != 1 && v.len() != d {
                    no.refuse(format!(
                        "bocpd: obs_var must hold 1 value or {d} values (one per feature), but it \
                         has {}. Give one positive variance or one per feature.",
                        v.len()
                    ));
                } else if let Some(&bad) = v.iter().find(|x| !(x.is_finite() && **x > 0.0)) {
                    no.refuse(format!(
                        "bocpd: obs_var must be finite and above 0, but it holds {bad}. Give \
                         positive observation variances."
                    ));
                }
                if self.prior_nu.is_some() {
                    no.refuse(
                        "bocpd: degrees_of_freedom_prior does not apply when obs_var is set, \
                         since the observation variance is known. Leave degrees_of_freedom_prior \
                         out, or leave obs_var out.",
                    );
                }
                if self.robust_beta > 0.0 {
                    no.refuse(
                        "bocpd: robust_beta cannot be used with obs_var. Leave robust_beta out, \
                         or leave obs_var out.",
                    );
                }
            }
            (_, Some(_)) => {
                no.refuse(
                    "bocpd: obs_var applies only under known-variance emission (not \
                     covariance_type=\"full\" or robust_beta). Leave obs_var out, or use \
                     covariance_type=\"diag\" without robust_beta.",
                );
            }
            _ => {}
        }
    }
}

impl BocpdCfg {
    /// Refuses settings no stream can use. Neither `validate` nor
    /// [`super::Bocpd::new`] calls it: a load of a bank runs both, and a
    /// state saved with such settings loads and reports what it did. The
    /// caller asks where a model is new.
    ///
    /// Under `obs_var` every row's predictive variance is `v + s²` with `v =
    /// τ² s² / (s² + n τ²)`, `τ²` the prior variance of a regime's mean
    /// (`covariance_prior`, or `obs_var / mean_precision_prior` without
    /// it). Where `τ² s²` is not a normal double it is infinite, so every
    /// row is withheld for a reason that is not the cause, or it has lost
    /// its digits, so `v` is wrong from the first row.
    pub fn refuse_unusable(&self) -> Result<(), String> {
        if self.emission != BocpdEmission::KnownVariance || self.obs_var().is_none() {
            return Ok(());
        }
        let d = self.n_features;
        let psi = self.prior_scale.as_ref().map(|_| self.psi0());
        let mut no = crate::Refusals::new();
        for i in 0..d {
            let s2 = self.obs_var_at(i);
            let (tau2, from) = match &psi {
                Some(m) => (m[i * d + i], "covariance_prior"),
                None => (s2 / self.prior_kappa, "obs_var / mean_precision_prior"),
            };
            let product = tau2 * s2;
            if !product.is_normal() {
                no.refuse(format!(
                    "bocpd: obs_var ({s2:.2e}) times the prior variance of a regime's mean \
                     ({tau2:.2e}, from {from}) is {product:.2e} for feature {i} (counting from \
                     0), which is not a normal double, and the predictive variance is formed \
                     from it. Scale the feature, or set covariance_prior nearer obs_var."
                ));
                break;
            }
        }
        no.finish()
    }
}

/// The words one live run holds under `emission` at `d` features:
/// `KnownVariance` `3 + 2d` (`logjoint`, `len`, `n`, `mean`, `mean_lo`; no
/// `m2`), `Diag` and `Robust` `3 + 3d`, `Gaussian` `3 + 2d + d²`, plus `d`
/// for `prior_mean` under `prior_level="birth"`.
fn run_words(emission: BocpdEmission, birth: bool, d: usize) -> u64 {
    let d = d as u64;
    let base = match emission {
        BocpdEmission::KnownVariance => 3u64.saturating_add(2 * d),
        BocpdEmission::Diag | BocpdEmission::Robust => 3u64.saturating_add(3 * d),
        BocpdEmission::Gaussian => 3u64
            .saturating_add(2 * d)
            .saturating_add(d.saturating_mul(d)),
    };
    if birth { base.saturating_add(d) } else { base }
}

impl Bocpd {
    /// Rebuild the derived negative-binomial hazard table from `cfg`.
    pub(super) fn build_nb_table(cfg: &BocpdCfg, init_len: usize) -> NbHazardTable {
        match cfg.nb_hazard() {
            Some((k, p)) => NbHazardTable::build(k, p, cfg.max_run, init_len),
            None => NbHazardTable::default(),
        }
    }

    /// Whether this model uses the known-variance normal emission.
    #[inline]
    pub(super) fn known_var(&self) -> bool {
        self.cfg.emission == BocpdEmission::KnownVariance
    }

    /// Bytes held by `runs` live runs under this model's emission:
    /// - `KnownVariance`: `8 * (3 + 2d)` per run (`logjoint`, `len`, `n`,
    ///   `mean`, `mean_lo`; no `m2`).
    /// - `Diag` / `Robust`: `8 * (3 + 3d)` per run.
    /// - `Gaussian`: `8 * (3 + 2d + d^2)` per run.
    pub(super) fn run_bytes(&self, runs: usize) -> u64 {
        let words = run_words(self.cfg.emission, self.cfg.is_birth(), self.cfg.n_features);
        (runs as u64).saturating_mul(words).saturating_mul(8)
    }

    /// The most live runs the cap holds, `⌊max_state_bytes / run_bytes(1)⌋`:
    /// past it after a row's prune and fold, the runs of least mass go
    /// ([`Bocpd::cap_runs`]).
    pub(super) fn max_runs(&self) -> usize {
        let per = self.run_bytes(1).max(1);
        usize::try_from(self.run_cap() / per).unwrap_or(usize::MAX)
    }

    /// Runtime cap in bytes for live runs: `max_state_bytes` (default 256 KiB).
    pub(super) fn run_cap(&self) -> u64 {
        self.cap_for_test
            .or_else(|| self.cfg.max_state_bytes())
            .unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// Posterior mean of feature `i` under `KnownVariance`:
    /// `μ₀ + (n τ₀² / (s² + n τ₀²)) · (x̄ − μ₀)`.
    #[inline]
    pub(super) fn known_var_mean_at(&self, run: &Run, mu0: &[f64], psi0: &[f64], i: usize) -> f64 {
        if run.n == 0.0 {
            return mu0[i];
        }
        let d = self.cfg.n_features;
        let tau2 = psi0[i * d + i];
        let s2 = self.cfg.obs_var_at(i);
        let n_tau2 = run.n * tau2;
        let frac = n_tau2 / (s2 + n_tau2);
        mu0[i] + frac * (run.mean[i] - mu0[i])
    }

    /// `(ln π(x), ln π(mode))` for one run under `KnownVariance`:
    /// `x_i | run ~ N(m_i, v_i + s_i^2)` where `v_i = 1 / (1/τ₀² + n/s²)`.
    pub(super) fn log_predictive_known_var(
        &self,
        run: &Run,
        x: &[f64],
        mu0: &[f64],
        psi0: &[f64],
    ) -> Option<(f64, f64)> {
        let d = self.cfg.n_features;
        let ln_tau = std::f64::consts::TAU.ln();
        let mut mode = 0.0;
        let mut quad = 0.0;
        for i in 0..d {
            let tau2 = psi0[i * d + i];
            let s2 = self.cfg.obs_var_at(i);
            let denom = s2 + run.n * tau2;
            let v = (tau2 * s2) / denom;
            let pv = v + s2;
            if !(pv > 0.0 && pv.is_finite()) {
                return None;
            }
            let m = if run.n == 0.0 {
                mu0[i]
            } else {
                mu0[i] + (run.n * tau2 / denom) * (run.mean[i] - mu0[i])
            };
            let diff = x[i] - m;
            if !diff.is_finite() {
                return None;
            }
            mode += -0.5 * (ln_tau + pv.ln());
            quad += (diff * diff) / pv;
        }
        let lp = mode - 0.5 * quad;
        (lp.is_finite() && mode.is_finite()).then_some((lp, mode))
    }

    /// The live runs held to [`Self::max_runs`] after a row's prune and
    /// fold: past it, the runs of least mass go, never `r = 0` (the branch a
    /// change arrives on) and never the heaviest, the rest kept in their
    /// order. This is the approximation `prune_below` already is, with the
    /// same bound: the share of the mass dropped. A stream with no break
    /// keeps a run's share of the mass near `H` times its Bayes factor
    /// against the run in progress, above `prune_below` for thousands of
    /// lengths, so the default `max_run` let a quiet one-feature stream
    /// pass the default cap at 5,461 runs, where a refusal stopped the run
    /// at a row the data chose.
    #[cold]
    #[inline(never)]
    pub(super) fn cap_runs(&mut self) {
        let n = self.max_runs().max(2);
        if self.runs.len() <= n {
            return;
        }
        if let Some(tol) = self.cfg.max_break_date_error() {
            self.cap_spaced(n, tol);
            return;
        }
        let len = self.runs.len();
        // The runs past the first, heaviest first, the older first among
        // equals: a total order, so the same runs go on every platform.
        let mut order: Vec<usize> = (1..len).collect();
        let joint = &self.logjoint;
        let by = |a: &usize, b: &usize| joint[*b].total_cmp(&joint[*a]).then(a.cmp(b));
        order.select_nth_unstable_by(n - 2, by);
        let mut keep = vec![false; len];
        keep[0] = true;
        for &i in &order[..n - 1] {
            keep[i] = true;
        }
        self.keep_runs(&keep);
    }

    /// The runs `keep` marks moved to the front in their order, the rest to
    /// the working space.
    pub(super) fn keep_runs(&mut self, keep: &[bool]) {
        let mut at = 0;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                if at != i {
                    self.runs.swap(at, i);
                    self.logjoint[at] = self.logjoint[i];
                }
                at += 1;
            }
        }
        self.work.spare.extend(self.runs.drain(at..));
        self.logjoint.truncate(at);
        self.joint_z.0 = None;
    }

    /// Outlined `grow_into` loop for negative-binomial run-length hazards so
    /// the constant-hazard loop stays branch-free.
    #[cold]
    #[inline(never)]
    pub(super) fn grow_nb_into(
        joint: &[f64],
        runs: &[Run],
        logpi: &[f64],
        weights: &[f64],
        nb_table: &NbHazardTable,
        new: &mut [f64],
        cp: &mut Vec<f64>,
    ) {
        let r = logpi.len();
        for i in 0..r {
            let t = weights[i] * logpi[i];
            let base = joint[i] + if weights[i] == 0.0 { 0.0 } else { t };
            let b = nb_table.at(runs[i].len as usize);
            new[i + 1] = base + b.ln_grow;
            cp.push(base + b.ln_break);
        }
    }

    /// Outlined `read_into` path for `BocpdEmission::KnownVariance`, keeping
    /// the `Diag`/`Gaussian`/`Robust` path free of `known_var()` branches.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_known_var_into(
        &self,
        x: &[f64],
        joint: &[f64],
        joint_z: Option<f64>,
        next: super::NextHazard,
        rel: f64,
        work: &mut super::Work,
        out: &mut Vec<f64>,
    ) -> Option<Option<f64>> {
        let d = self.cfg.n_features;
        let nan = |out: &mut Vec<f64>| {
            out.clear();
            out.resize(Self::n_outputs_for(d), f64::NAN);
        };
        let r = self.runs.len();
        let super::Work {
            mu0,
            psi0,
            logpi,
            weights,
            pre,
            anchor,
            mixed,
            mix,
            new,
            cp,
            ..
        } = work;
        logpi.clear();
        weights.clear();
        self.mu0_into(mu0);
        self.psi0_into(psi0);
        for run in &self.runs {
            let run_mu0 = self.run_mu0(run, mu0);
            let Some((lp, mode)) = self.log_predictive_known_var(run, x, run_mu0, psi0) else {
                nan(out);
                return None;
            };
            debug_assert!(mode.is_finite(), "a predictive's mode is a number");
            logpi.push(lp);
            weights.push(1.0);
        }
        match joint_z {
            Some(z) => super::posterior_given(joint, z, pre),
            None => super::posterior_into(joint, pre),
        }
        let mut mode_at = 0;
        for i in 1..r {
            if pre[i] > pre[mode_at] {
                mode_at = i;
            }
        }
        let run_mean: f64 = pre.iter().zip(&self.runs).map(|(p, run)| p * run.len).sum();
        let mode_run = &self.runs[mode_at];
        let mode_mu0 = self.run_mu0(mode_run, mu0);
        anchor.clear();
        anchor.extend((0..d).map(|i| self.known_var_mean_at(mode_run, mode_mu0, psi0, i)));
        mixed.clear();
        mixed.resize(d, 0.0);
        for (i, run) in self.runs.iter().enumerate() {
            let run_mu0 = self.run_mu0(run, mu0);
            for (f, (o, a)) in mixed.iter_mut().zip(anchor.iter()).enumerate() {
                *o += pre[i] * (self.known_var_mean_at(run, run_mu0, psi0, f) - a);
            }
        }
        mix.clear();
        mix.extend((0..r).map(|i| {
            if pre[i] > 0.0 {
                pre[i].ln() + logpi[i]
            } else {
                f64::NEG_INFINITY
            }
        }));
        let logscore = super::log_sum_exp(mix);
        super::grow_into(
            joint,
            &self.runs,
            logpi,
            weights,
            next,
            &self.nb_table,
            new,
            cp,
        );
        let z = super::log_sum_exp(new);
        if !z.is_finite() {
            nan(out);
            return None;
        }
        out.clear();
        let short = if new.len() > 1 {
            super::log_sum_exp(&new[..2])
        } else {
            new[0]
        };
        out.push((short - z).exp());
        out.push(self.runs[mode_at].len);
        out.push(run_mean);
        out.extend(anchor.iter().zip(mixed.iter()).map(|(a, o)| a + o));
        out.push(logscore);
        let update = if rel == 1.0 {
            Some(z)
        } else {
            for w in weights.iter_mut() {
                *w *= rel;
            }
            super::grow_into(
                joint,
                &self.runs,
                logpi,
                weights,
                next,
                &self.nb_table,
                new,
                cp,
            );
            let z = super::log_sum_exp(new);
            if !z.is_finite() {
                nan(out);
                return None;
            }
            Some(z)
        };
        if !self.floor_met() {
            nan(out);
        }
        Some(update)
    }

    /// Outlined run-update loop for `KnownVariance` (no `m2` vector).
    #[cold]
    #[inline(never)]
    pub(super) fn add_known_var_runs(&mut self, x: &[f64], weights: &[f64]) {
        for (run, &w) in self.runs[1..].iter_mut().zip(weights) {
            run.add_known_var(x, w);
        }
    }
}

/// Custom `Serialize` for [`BocpdCfg`]:
///
/// - When `extras` is `None` (or empty), writes the exact pre-existing fields
///   with the exact pre-existing skip behavior (`hazard_on_clock`, `warm_clock`),
///   so every `v61..v71` and current `v72` fixture (`bocpd_warm_span` included)
///   is byte-identical.
/// - When `extras` is `Some` (and non-empty), emits `hazard_on_clock`,
///   `warm_clock`, and `extras` without holes, as every state saved since
///   holds them.
impl Serialize for BocpdCfg {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let has_extras = self.extras.as_deref().is_some_and(|e| !e.is_empty());
        let write_clock = has_extras || self.hazard_on_clock;
        let write_warm = has_extras || self.warm_clock.is_some();
        let len = 13 + usize::from(write_clock) + usize::from(write_warm) + usize::from(has_extras);
        let mut st = serializer.serialize_struct("BocpdCfg", len)?;
        st.serialize_field("n_features", &self.n_features)?;
        st.serialize_field("hazard", &self.hazard)?;
        st.serialize_field("hazard_from_row", &self.hazard_from_row)?;
        st.serialize_field("emission", &self.emission)?;
        st.serialize_field("prior_mean", &self.prior_mean)?;
        st.serialize_field("prior_kappa", &self.prior_kappa)?;
        st.serialize_field("prior_nu", &self.prior_nu)?;
        st.serialize_field("prior_scale", &self.prior_scale)?;
        st.serialize_field("robust_beta", &self.robust_beta)?;
        st.serialize_field("prune_below", &self.prune_below)?;
        st.serialize_field("max_run", &self.max_run)?;
        st.serialize_field("min_weight", &self.min_weight)?;
        st.serialize_field("warm_rows", &self.warm_rows)?;
        if write_clock {
            st.serialize_field("hazard_on_clock", &self.hazard_on_clock)?;
        }
        if write_warm {
            st.serialize_field("warm_clock", &self.warm_clock)?;
        }
        if has_extras {
            st.serialize_field("extras", &self.extras)?;
        }
        st.end()
    }
}
