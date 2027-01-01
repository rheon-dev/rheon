//! Building a spec's models: one instance per half-life grid entry, each
//! model kind from its spec, and the defaults the Python layer leaves to us
//! (moved out of `stream.rs` under the 250 KB cap a source file is held to).

#[allow(unused_imports)]
use super::*;

/// The default `bins` the Python layer leaves to us: enough resolution to see
/// a threshold or a V, and small enough that the histogram stays a rounding
/// error next to the pair moments it rides along with. With `bin_edges` the
/// count is the edges' and this is not read.
const DEFAULT_BINS: usize = 16;

/// The cut of `bin_stat = "huber"` in units of the target's robust scale
/// when the spec names none: `huber`'s default, the cut at which Huber's
/// estimator keeps 95% of the mean's efficiency on normal errors.
pub(crate) const DEFAULT_BIN_HUBER_DELTA: f64 = 1.345;

/// A `marginal`'s default `bin_warm_rows` and what cut it: the rows that put
/// every bin edge's rank standard error within a quarter of a bin
/// ([`rheon_core::default_bin_warm_rows`]), and the rows its warm-up hold
/// fits in under the tighter of `bin_budget` and `max_state_bytes`.
pub(crate) struct DefaultBinWarm {
    pub(crate) wanted: usize,
    pub(crate) capped: usize,
    /// The bytes the hold had to fit in, where a budget was finite.
    pub(crate) cap: Option<u64>,
}

/// [`DefaultBinWarm`] for `spec`, a `marginal` learning `n_bins` edges.
pub(crate) fn default_bin_warm(
    spec: &Spec,
    n_bins: usize,
    bin_budget: Option<crate::spec::Num>,
) -> DefaultBinWarm {
    let mib = bin_budget
        .map(|n| n.0)
        .unwrap_or(rheon_core::DEFAULT_BUDGET_MIB);
    let mut cap = if mib.is_finite() && mib > 0.0 {
        Some((mib * (1u64 << 20) as f64).floor() as u64)
    } else {
        None
    };
    if let Some(sb) = spec.state_cap_given() {
        cap = Some(cap.map_or(sb, |c| c.min(sb)));
    }
    DefaultBinWarm {
        wanted: rheon_core::default_bin_warm_rows(n_bins),
        capped: rheon_core::default_bin_warm_rows_capped(n_bins, spec.k(), spec.m(), cap),
        cap,
    }
}

/// Deterministic 64-bit Philox slot coordinate for `spec` (`FixedState::default().hash_one(spec.name)`).
pub fn draw_slot(spec: &Spec) -> u64 {
    use std::hash::BuildHasher;
    rheon_core::FixedState::default().hash_one(spec.name.as_str())
}

/// Deterministic 64-bit Philox group coordinate for `(spec, key)`:
/// `FixedState::default().hash_one(key)` for a grouped spec whose model
/// draws from a Philox stream (`bandit`, `random_cut_forest`,
/// `half_space_trees`, `amf_classifier`, `amf_regressor`, `hat_classifier`,
/// `hat_regressor`, `arf_*` and `fm`, the ones that do), and `0` for any
/// other spec.
///
/// A draw stream's identity is this hash, not the key: two groups whose
/// keys hash alike draw alike. [`rheon_core::FixedHasher`] is a table's
/// hasher and no fingerprint: it packs a short tail of `r` bytes with `r`
/// in its top byte, so two byte strings that differ by a trailing byte
/// equal to the shorter one's tail length (`b"group-1"` and
/// `b"group-1\x07"`) hash alike. A text key meets it only by ending in a
/// control character from `\x01` to `\x07`; two groups that do share their
/// exploration draws.
pub fn draw_group_hash(spec: &Spec, key: &crate::bank::GroupKey) -> u64 {
    if spec.group.is_none()
        || !matches!(
            spec.model,
            ModelKind::Bandit(_)
                | ModelKind::RandomCutForest(_)
                | ModelKind::HalfSpaceTrees(_)
                | ModelKind::AmfClassifier(_)
                | ModelKind::AmfRegressor(_)
                | ModelKind::HatClassifier(_)
                | ModelKind::HatRegressor(_)
                | ModelKind::ArfClassifier(_)
                | ModelKind::ArfRegressor(_)
                | ModelKind::OnlineBaggingClassifier(_)
                | ModelKind::OnlineBaggingRegressor(_)
                | ModelKind::OnlineBoostingClassifier(_)
                | ModelKind::Fm(_)
        )
    {
        return 0;
    }
    use std::hash::BuildHasher;
    rheon_core::FixedState::default().hash_one(key)
}

/// Checked state bytes for `HalfSpaceTreesCfg`, returning `None` on 64-bit
/// overflow so a saturated count (`u64::MAX`) can never pass a cap of
/// `u64::MAX`.
fn checked_hst_state_bytes(cfg: &rheon_core::HalfSpaceTreesCfg) -> Option<u64> {
    if cfg.height > rheon_core::HST_MAX_HEIGHT {
        return None;
    }
    let n_nodes = (1u64 << (cfg.height + 1)) - 1;
    let learned = if cfg.has_learned_limits() {
        (cfg.n_features as u64).checked_mul(16)?
    } else {
        0
    };
    (cfg.n_trees as u64)
        .checked_mul(n_nodes)?
        .checked_mul(16)?
        .checked_add(25)?
        .checked_add(if cfg.window_clock.is_some() { 64 } else { 0 })?
        .checked_add(learned)
}

/// Validate a `HalfSpaceTreesCfg` including 64-bit byte-count overflow checks
/// without allocating the mass arrays.
fn validate_hst_cfg(cfg: &rheon_core::HalfSpaceTreesCfg) -> Result<(), String> {
    cfg.validate()?;
    if checked_hst_state_bytes(cfg).is_none() {
        return Err(format!(
            "half_space_trees: forest of {} trees at height {} overflows a 64-bit byte count. \
             Lower n_trees or height.",
            cfg.n_trees, cfg.height
        ));
    }
    Ok(())
}

/// Validate every model instance of `spec` without allocating large
/// count-sized arrays for models whose constructors only validate their
/// configuration (`half_space_trees`, `hmm` without explicit `means`/`covs`,
/// `ar`, `vector_ar`).
pub fn check_models(spec: &Spec) -> Result<(), String> {
    let decays = spec.decays()?;
    let share = spec.cap_share();
    let wrap = |e: String| {
        let e = crate::spec::diagnostics::finish_cap_refusal(&share, e);
        let mut no = rheon_core::Refusals::new();
        no.take(Err(e));
        crate::spec::render_refusal(&spec.name, spec.model.kind_name(), &no).unwrap_err()
    };
    for (_, decay) in decays {
        let res: Result<(), String> = match &spec.model {
            ModelKind::HalfSpaceTrees(_) => {
                crate::spec::half_space_trees_cfg(spec, 0, draw_slot(spec))
                    .and_then(|c| validate_hst_cfg(&c))
            }
            _ => build_one_for(spec, decay, 0).map(|_| ()),
        };
        res.map_err(wrap)?;
    }
    Ok(())
}

/// Build the model instances for a spec: one per half-life grid entry. A
/// model's own refusal names the spec, as `Spec::validate` names it for
/// `bocpd`'s and the other cfg builders': in a bank of several specs
/// `sgd: clip_gradient must be > 0` did not say which (review 2026-10-06,
/// YA4). `decays` names it already.
pub fn build_models(spec: &Spec) -> Result<Vec<(String, AnyModel)>, String> {
    build_models_for(spec, 0)
}

/// [`build_models`] for a specific group's Philox coordinate `group_hash`.
pub fn build_models_for(spec: &Spec, group_hash: u64) -> Result<Vec<(String, AnyModel)>, String> {
    let decays = spec.decays()?;
    decays
        .into_iter()
        .map(|(suffix, decay)| {
            // A model reports every problem with its settings, one to a
            // line; the spec names them once.
            let share = spec.cap_share();
            let m = build_one_for(spec, decay, group_hash).map_err(|e| {
                // The cap a model was refused under may be its share of
                // the group's (review 584, X3-2): translate the share and
                // floor to the group's total `max_state_bytes`.
                let e = crate::spec::diagnostics::finish_cap_refusal(&share, e);
                let mut no = rheon_core::Refusals::new();
                no.take(Err(e));
                crate::spec::render_refusal(&spec.name, spec.model.kind_name(), &no).unwrap_err()
            })?;
            Ok((suffix, m))
        })
        .collect()
}

/// `kmeans`' and `hmm`'s `init` as the core's [`SeedRule`]: scikit-learn's
/// words, `"k-means++"` among them (task 244), `"lloyd"` when absent.
pub(crate) fn init_rule(init: Option<&str>) -> Result<SeedRule, String> {
    match init {
        None | Some("lloyd") => Ok(SeedRule::Lloyd),
        Some("k-means++") => Ok(SeedRule::Kmeanspp),
        Some("farthest") => Ok(SeedRule::Farthest),
        Some("first") => Ok(SeedRule::First),
        Some(other) => Err(crate::words_refusal(
            "init",
            &crate::spec::INIT_WORDS,
            other,
        )),
    }
}

/// The slope constraint of `sgd` / `pa` from the spec's `coef_min`,
/// `coef_max` and `coef_sum`: a scalar bound is broadcast to every feature,
/// a list is taken as given (its length is checked by the model's config,
/// which names the offence). `None` when nothing is constrained.
/// A spec's `huber_scale` word as the model takes it: `"mad"` where none
/// is given, the default since task 271 (the word was validated with the
/// spec).
pub(super) fn huber_scale_of(word: Option<&str>) -> HuberScale {
    match word {
        Some("rms") => HuberScale::Rms,
        _ => HuberScale::Mad,
    }
}

pub(super) fn constraint(
    k: usize,
    coef_min: &Option<FloatOrList>,
    coef_max: &Option<FloatOrList>,
    coef_sum: Option<f64>,
) -> Option<Constraint> {
    crate::spec::slope_constraint(k, coef_min, coef_max, coef_sum)
}

/// One model instance, its window bounded as its spec says
/// (`ModelKind::window_budget`). The budget is configuration, which a state
/// does not carry, so every model built -- a stream's, a reset's -- gets it
/// here, and every model restored gets it in [`Stream::restore`].
#[allow(dead_code)]
pub(super) fn build_one(spec: &Spec, decay: Decay) -> Result<AnyModel, String> {
    build_one_for(spec, decay, 0)
}

/// The cap a probe model is built under: the most a group may hold where
/// the caller sets no total (1 GiB), or the spec's own cap where it is
/// larger -- no cap the spec may be run under is above both but one a
/// larger total allows, which the spec's own cap then names.
pub(crate) fn probe_cap(spec: &Spec) -> u64 {
    spec.state_cap_given()
        .unwrap_or(0)
        .max(rheon_core::DEFAULT_TOTAL_BYTES)
}

/// The width of one model instance's prediction, read from a model built
/// for `spec` with no held-row bound and the model given [`probe_cap`], so the probe needs no bound of its own and no model built under
/// the spec's own cap refuses where it is built (review 584, task H). It was
/// given the group's share of the ceiling, half of it or less beside the
/// held rows, and a model whose settings-sized state was past that refused,
/// the width falling back to one slot and the held rows' bound with it
/// (review 2026-12-05, IMP-03). An error where the spec builds no model at
/// that cap, which the spec's check then refuses with the model's words.
pub(crate) fn outputs_per_instance(spec: &Spec) -> Result<usize, String> {
    match &spec.model {
        ModelKind::HalfSpaceTrees(_) => return Ok(1),
        ModelKind::Hmm {
            k,
            smooth_lag,
            smooth_span,
            targets,
            ..
        } => {
            return Ok(Hmm::n_outputs_full(
                *k,
                smooth_lag.is_some() || smooth_span.is_some(),
                targets.is_some(),
            ));
        }
        ModelKind::Ar { .. } | ModelKind::VectorAr(_) => return Ok(spec.m()),
        _ => {}
    }
    let mut probe = spec.clone();
    probe.max_held_rows = None;
    let most = probe_cap(spec);
    probe.max_state_bytes = Some(most);
    probe.probe_model_cap = Some(most);
    if let Some(cap) = probe.model.model_max_state_bytes_mut() {
        *cap = None;
    }
    let (_, decay) = probe.decays()?.into_iter().next().ok_or_else(|| {
        format!(
            "spec {:?}: no model instance to read a prediction's width from. Give a \
                 half_life.",
            spec.name
        )
    })?;
    build_one_for(&probe, decay, 0).map(|m| m.n_outputs())
}

/// Whether a model built for `spec` holds a state the data sizes, which
/// its run-time check holds to a cap ([`rheon_core::OnlineModel::held_state`]):
/// read from one model built as [`outputs_per_instance`] builds it, at
/// [`probe_cap`], so the probe reads the spec's settings and no cap of its own.
pub(crate) fn model_holds_data_part(spec: &Spec) -> Result<bool, String> {
    match &spec.model {
        ModelKind::HalfSpaceTrees(_) | ModelKind::Ar { .. } | ModelKind::VectorAr(_) => {
            return Ok(false);
        }
        ModelKind::Hmm {
            warm_span,
            smooth_span,
            means,
            coefs,
            ..
        } => {
            return Ok((warm_span.is_some() && means.is_none() && coefs.is_none())
                || smooth_span.is_some());
        }
        _ => {}
    }
    let mut probe = spec.clone();
    probe.max_held_rows = None;
    let most = probe_cap(spec);
    probe.max_state_bytes = Some(most);
    probe.probe_model_cap = Some(most);
    if let Some(cap) = probe.model.model_max_state_bytes_mut() {
        *cap = None;
    }
    let Some((_, decay)) = probe.decays()?.into_iter().next() else {
        return Ok(false);
    };
    build_one_for(&probe, decay, 0).map(|m| m.held_state().is_some())
}

/// Whether the spec's first model instance builds under the spec's own
/// cap: where it does not, the spec's check names the model's refusal.
pub(crate) fn first_model_builds(spec: &Spec) -> bool {
    spec.decays()
        .ok()
        .and_then(|d| d.into_iter().next())
        .is_some_and(|(_, decay)| build_one_for(spec, decay, 0).is_ok())
}

/// [`build_one`] for a specific group's Philox coordinate `group_hash`.
pub(super) fn build_one_for(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
) -> Result<AnyModel, String> {
    let mut m = build_bare(spec, decay, group_hash)?;
    m.set_window_budget(spec.model.window_budget());
    // Threads are configuration too (docs/PLAN.md task 225).
    m.set_gram_threads(spec.model.gram_threads());
    // The window's edge travels with the state, so it is set once, here,
    // before the first row (docs/PLAN.md task 196, N17).
    m.set_window_closed(spec.model.window_edge());
    // An explicit solve cadence's first period runs on the default
    // weight-share schedule (task 278, "Default cadence first"); a model
    // with no explicit cadence leaves the mark off. It travels with the
    // state, so a state written before it goes on as it was fitted.
    m.set_first_period_by_share(true);
    // The noise gate's statistic and the warm-up with it, which travel
    // with the state: a state written before them goes on in-sample (on
    // `kalman`, per row).
    if spec.takes_inflation_form() {
        m.set_inflation_form(spec.inflation_form());
        m.set_inflation_limit(spec.max_error_inflation_or_default());
    }
    // The default `min_weight` floor, a count of the fit's unknowns, reads
    // Kish's effective size of the rows, which a count of rows meets
    // whatever the weights' scale; a floor the spec gives reads the weight
    // (hard rule 8). A model with no such floor ignores it, and a default
    // of 0 (fixed `kmeans` centres) keeps no sums for it.
    if spec.min_weight.is_none() && spec.min_periods_or_default() > 0.0 {
        m.set_min_weight_kish(true);
    }
    Ok(m)
}

/// [`build_one_for`] under a stream's own warm-up rule
/// ([`Persisted::bound_warmup`]): a model a reset rebuilds in a stream
/// restored from a file written before the bound keeps the in-sample rule
/// its stream's spread folds by, whatever the spec now says.
pub(super) fn rebuild_one_for(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
    bound_warmup: bool,
) -> Result<AnyModel, String> {
    if !spec.reads_inflation_form() || bound_warmup == spec.inflation_form().is_bound() {
        return build_one_for(spec, decay, group_hash);
    }
    let mut kept = spec.clone();
    kept.error_inflation_form = Some(if bound_warmup { "bound" } else { "in_sample" }.to_owned());
    build_one_for(&kept, decay, group_hash)
}

/// Each model instance's spread ring ([`resid_window`]), or no list at all
/// where the spec keeps none: a list of `None` held 528 bytes an instance,
/// in room for four, in every group of a spec without a window (PLAN 665).
/// The runs read a missing entry as `None`.
pub(super) fn resid_windows(spec: &Spec, n: usize) -> Result<Vec<Option<ResidWindow>>, String> {
    if resid_window(spec)?.is_none() {
        return Ok(Vec::new());
    }
    let mut rings = Vec::with_capacity(n);
    for _ in 0..n {
        rings.push(resid_window(spec)?);
    }
    Ok(rings)
}

/// The ring a windowed spread is cut from (review 2026-09-12, S1), for a
/// windowed model that predicts a target, when anything reads the spread:
/// the output fields, the ranking of `emit_selected` and `emit_averaged`,
/// the drift detector or the conformal band. Without a reader it would be
/// memory, and a budget to fail, for nothing.
pub(super) fn resid_window(spec: &Spec) -> Result<Option<ResidWindow>, String> {
    let Some((window, cadence)) = spec.model.window_and_cadence() else {
        return Ok(None);
    };
    let read = Buffers::of(spec).extras
        || spec.emit_drift
        || spec.conformal.is_some()
        || spec.emit_conformal_p;
    if spec.model.predicts_no_target() || !read {
        return Ok(None);
    }
    ResidWindow::new(
        window,
        cadence,
        spec.model.window_edge(),
        spec.model.window_budget(),
    )
    .map(Some)
}

/// A wrapper's base: the spec's own model with `model` replaced by the
/// base ([`Spec::base_spec`]), built as any spec's is, under the spec's
/// decay, and taken as the closed set's kind its saved form names.
///
/// A base that refits its first rows from a buffer is built twice: once to
/// count its sums, and again with the buffer's room set to what the
/// member's share of `cap` leaves beside them
/// ([`rheon_core::EnsembleBase::refit_room`]), where the base alone would
/// take a whole group's cap for it. So is a `krls` base with no `max_atoms`,
/// whose dictionary is then the most atoms the share holds, up to the
/// model's default ([`rheon_core::EnsembleBase::default_atoms`]). `share` is
/// a member's part of the wrapper's cap, given the bytes its template holds.
fn ensemble_base(
    spec: &Spec,
    decay: Decay,
    group_hash: u64,
    share: impl Fn(u64) -> u64,
) -> Result<rheon_core::EnsembleBase, String> {
    let base = spec.base_spec().ok_or_else(|| {
        format!(
            "spec {:?}: it wraps no base, which is a defect in rheon. Open an issue at \
                 https://github.com/rheon-dev/rheon/issues with this message.",
            spec.name
        )
    })??;
    let build = |base: &Spec| {
        let m = build_one_for(base, decay, group_hash)?;
        rheon_core::EnsembleBase::from_model_state(m.state().model).map_err(|other| {
            format!(
                "spec {:?}: its base, a {} model, is not one a wrapper holds.",
                spec.name,
                other.kind()
            )
        })
    };
    // `krls` counts its atoms at its build, so the first of the two is over
    // a dictionary of one: the default's may be past a cap the cut one fits.
    let mut base = base;
    let cut_atoms = match &mut base.model {
        ModelKind::Krls(k) if k.max_atoms.is_none() && k.window_rows.is_none() => {
            k.max_atoms = Some(1);
            true
        }
        _ => false,
    };
    let first = build(&base)?;
    let share = share(rheon_core::EnsembleMember::member_state_bytes(&first));
    if cut_atoms && let ModelKind::Krls(k) = &mut base.model {
        k.max_atoms = first.default_atoms(share);
        return build(&base);
    }
    let Some(room) = first.refit_room(share) else {
        return Ok(first);
    };
    build(&with_refit_room(base, room))
}

/// `base` with `room` bytes for the buffers of its refit of the first rows.
/// An adaptive refit reads the room as its cap. `quantile`'s default is a
/// fixed count, taken here as far as the room holds it, and off where the
/// room holds fewer rows than the model takes (three a coefficient). A
/// count the table gives stands: where it does not fit, the wrapper refuses
/// it by the bytes its members need.
fn with_refit_room(mut base: Spec, room: u64) -> Spec {
    let (k, m) = (base.k(), base.m());
    let least = 3 * (k + usize::from(base.fit_intercept)) as u64;
    let fixed = match &mut base.model {
        ModelKind::Glm { refit_rows, .. } | ModelKind::Expectile { refit_rows, .. } => {
            refit_rows.is_some()
        }
        ModelKind::Huber {
            huber_refit_rows, ..
        }
        | ModelKind::Sgd {
            huber_refit_rows, ..
        } => huber_refit_rows.is_some(),
        ModelKind::Quantile {
            quantile_refit_rows,
            ..
        } => {
            if quantile_refit_rows.is_none() {
                let holds = u64::from(rheon_core::adaptive_refit_cap_rows(k, m, true, room));
                let rows = holds.min(u64::from(rheon_core::released_refit_rows(k)));
                *quantile_refit_rows = Some(if rows < least { 0 } else { rows as u32 });
            }
            true
        }
        _ => true,
    };
    if !fixed {
        base.probe_model_cap = Some(room);
    }
    base
}

fn build_bare(spec: &Spec, decay: Decay, group_hash: u64) -> Result<AnyModel, String> {
    match &spec.model {
        ModelKind::EwRidge {
            ridge: _,
            ridge_factor: _,
            feature_sets,
            standardize,
            ridge_scale,
            coef_prior,
            session_shrink,
            long_half_life,
            solve_every,
            max_rows_between_solves,
            gram_block_rows,
            gram_threads: _,
            target_gaps,
            window_size: window,
            snapshot_every,
            max_rows_between_snapshots,
            window_budget: _,
            closed: _,
            constraints,
            evidence,
            evidence_prior,
            coef_min,
            coef_max,
            coef_sum,
            prior_from: _,
            prior_weight,
            prior_include_intercept,
        } => {
            let fs = feature_sets
                .as_ref()
                .map(|sets| {
                    sets.iter()
                        .map(|(name, cols)| {
                            let idx = cols
                                .iter()
                                .map(|c| spec.features.iter().position(|f| f == c).unwrap())
                                .collect();
                            (name.clone(), idx)
                        })
                        .collect()
                })
                .unwrap_or_default();
            let evidence_cfg = if *evidence {
                Some(match evidence_prior {
                    None => rheon_core::EvidenceCfg::default(),
                    Some(ep) => {
                        let vals = ep.to_vec();
                        if vals.len() == 1 {
                            rheon_core::EvidenceCfg::uniform(vals[0])
                        } else {
                            rheon_core::EvidenceCfg {
                                alpha_1: vals[0],
                                alpha_2: vals[1],
                                lambda_1: vals[2],
                                lambda_2: vals[3],
                            }
                        }
                    }
                })
            } else {
                None
            };
            let con = crate::spec::ewridge_bounds(spec.k(), coef_min, coef_max, *coef_sum);
            let has_bounds = con.is_some();
            // The identification rule (PLAN 538 Q6): each row judged by its
            // own leverage, at the noise gate's limit and never below its
            // default, in place of a floor of a weight per coefficient. Not
            // under bounds, whose fit keeps no unconstrained inverse, nor
            // under a hierarchical prior, which identifies every direction
            // from the parent. On under `window_size` alone, where rank can
            // be lost at any row; on every `ewridge` it cost 31% to 115% a
            // row (k = 5 to 50, measured 2026-12-11), and whether to pay it
            // there is the user's.
            let identify = (!has_bounds && prior_weight.is_none() && window.is_some()).then(|| {
                spec.max_error_inflation_or_default()
                    .max(std::f64::consts::SQRT_2)
            });
            let (ridges, ridge_relative) = if *evidence {
                (vec![0.0], false)
            } else {
                spec.resolved_ridge()
            };
            let cfg = EwRidgeCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                ridge: ridges,
                feature_sets: fs,
                standardize: *standardize,
                ridge_scale: *ridge_scale == crate::spec::RidgeScale::Sum,
                session_shrink: *session_shrink,
                long_half_life: long_half_life.as_ref().map(Span::value),
                coef_prior: coef_prior
                    .as_ref()
                    .and_then(crate::spec::CoefPrior::as_static)
                    .map(<[Vec<f64>]>::to_vec),
                // The spec's default is 0, the noise gate being this model's
                // (docs/WARMUP-AND-CONVERGENCE.md §2.1); the model's own
                // floor -- its first solve, and its own gate -- is then a
                // row per unknown, as the old default was (or 0 under a
                // hierarchical prior, where cold-start borrowing is valid from
                // row 0). An explicit value is the user's, above or below that.
                min_weight: match spec.min_weight {
                    Some(_) => spec.min_periods_or_default(),
                    // Under the bound statistic the first solve's floor is
                    // Kish's size, a row per coefficient, the model's own
                    // (`rheon_core`'s `ewridge/warmup.rs`), and serving is
                    // the noise gate's: no weight floor of its own.
                    None if spec.inflation_form().is_bound() => 0.0,
                    None if identify.is_some() => 0.0,
                    None if prior_weight.is_some() => 0.0,
                    None => (spec.k() + usize::from(spec.fit_intercept)) as f64,
                },
                solve_every: solve_every.as_ref().map_or_else(
                    || spec.solve_every_default(decay),
                    model_cfgs::solve_every_of,
                ),
                max_rows_between_solves: max_rows_between_solves.unwrap_or(u32::MAX),
                solve_share: spec.solve_share_default(solve_every.as_ref(), decay),
                gram_block_rows: gram_block_rows.unwrap_or(0),
                target_gaps: *target_gaps,
                window: window.as_ref().map(Span::value),
                window_every: snapshot_every.as_ref().map(Span::value),
                max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
                constraints: crate::spec::ewridge_equalities(
                    spec.k(),
                    constraints,
                    coef_min,
                    coef_max,
                    *coef_sum,
                ),
                evidence: evidence_cfg,
                constraint: con,
                prior_weight: *prior_weight,
                prior_include_intercept: *prior_include_intercept,
            };
            let mut m = EwRidge::new(cfg)?;
            if ridge_relative {
                m.set_ridge_relative(true)?;
            }
            // The per-row leverage needs the factors kept (§2.1), and so do
            // the coefficients' standard errors (task 116, F).
            // So does the breaks' studentized residual (task 221 (b)).
            // Bounded fits keep no unconstrained Gram inverse.
            m.set_keep_factor(!has_bounds && (spec.emit_se_coef || spec.reads_row_inflation()));
            m.set_identify_limit(identify);
            // Each target's own threshold, for its own first solve (task
            // 195, S9b); left out, every target's is the model's.
            // And `min_weight` withholds the output alone: the model's own
            // noise and its first solve read its own floor (task 278).
            if spec.min_weight.is_some() {
                m.set_target_min_weight(spec.min_periods_per_target())?;
                m.set_min_weight_output_only(true);
            }
            Ok(AnyModel::EwRidge(Box::new(m)))
        }
        ModelKind::Rls {
            delta: _,
            coef_prior,
            constraints,
        } => {
            let cfg = RlsCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                delta: spec.rls_delta_or_default(),
                coef_prior: coef_prior.clone(),
                min_weight: spec.min_periods_or_default(),
                constraints: constraints.clone(),
            };
            Ok(AnyModel::Rls(Box::new(Rls::new(cfg)?)))
        }
        ModelKind::Lasso {
            penalties,
            l1_ratio,
            select_half_life,
            solve_every,
            max_rows_between_solves,
            max_iter,
            tol,
            target_gaps,
            window_size: window,
            snapshot_every,
            max_rows_between_snapshots,
            window_budget: _,
            closed: _,
            positive,
        } => {
            let cfg = LassoCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                lasso_path: penalties.clone(),
                l1_ratio: l1_ratio.unwrap_or(1.0),
                select_half_life: select_half_life.as_ref().map(Span::value),
                min_weight: spec.min_periods_or_default(),
                // Each target's own, which a state written before schema 64
                // counted its selection's errors from (CA3); this layer
                // gates the output on it either way.
                target_min_weight: spec.min_periods_per_target(),
                // `min_weight` withholds the output alone: the selection
                // scores every row from the model's floor, a row per
                // coefficient (task 278, D10); a state saved before keeps
                // its own.
                min_weight_holds_learning: false,
                solve_every: solve_every.as_ref().map_or_else(
                    || spec.solve_every_default(decay),
                    model_cfgs::solve_every_of,
                ),
                max_rows_between_solves: max_rows_between_solves.unwrap_or(u32::MAX),
                solve_share: spec.solve_share_default(solve_every.as_ref(), decay),
                window: window.as_ref().map(Span::value),
                window_every: snapshot_every.as_ref().map(Span::value),
                max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
                max_iter: max_iter.unwrap_or(100),
                tol: tol.unwrap_or(1e-10),
                target_gaps: *target_gaps,
                positive: *positive,
            };
            Ok(AnyModel::Lasso(Box::new(Lasso::new(cfg)?)))
        }
        ModelKind::Kalman {
            coef_half_life,
            q,
            obs_var,
            p0,
            share_p,
            revert_half_life,
            standardize,
            covariance_form,
            horizons,
            coef_prior,
            emit_loglik,
            emit_mahal,
            ..
        } => {
            let obs = crate::spec::kalman_obs(spec)?;
            let cfg = KalmanCfg {
                horizons: horizons
                    .iter()
                    .flatten()
                    .map(|h| h.span().value())
                    .collect(),
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                // None beside a `q`, which the model reads instead (review
                // 2026-10-06, PC6).
                half_life: coef_half_life
                    .as_ref()
                    .map_or_else(Vec::new, SpanList::to_vec),
                q: q.as_ref().map(|v| v.iter().map(|n| n.0).collect()),
                obs_var: *obs_var,
                p0: p0.unwrap_or(1.0),
                share_p: *share_p,
                min_weight: spec.min_periods_or_default(),
                // `min_weight` withholds the output alone: the residual
                // variance learns from every row the filter predicts (task
                // 278, D10); a state saved before keeps its own.
                min_weight_holds_learning: false,
                revert_half_life: revert_half_life
                    .as_ref()
                    .map_or_else(|| vec![f64::INFINITY], SpanList::to_vec),
                standardize: *standardize,
                // `P` in units of the noise, the intercept's prior diffuse
                // (docs/PLAN.md task 278); a state saved before keeps its own.
                noise_units: true,
                obs,
                coef_prior: coef_prior.clone(),
                emit_loglik: *emit_loglik,
                emit_mahal: *emit_mahal,
                // The noise is the model's, a weight a precision (review 584,
                // M1-2, M1-4); a state saved before keeps its own.
                calibrated_noise: true,
            };
            let mut model = Kalman::new(cfg)?.with_covariance_form(*covariance_form)?;
            if let Some(span) = spec.smooth_span() {
                model = model.with_span_smoother(span, spec.emit_smoothed_se())?;
                model.span_set_ns(spec.smooth_span_ns());
                // The span's ring is the data's size, so held to the cap
                // as it runs.
                rheon_core::OnlineModel::set_state_cap(&mut model, spec.model_state_cap());
            } else if let Some(lag) = spec.smooth_lag() {
                model = model.with_smoother(lag, spec.emit_smoothed_se())?;
            }
            Ok(AnyModel::Kalman(Box::new(model)))
        }
        ModelKind::Huber { .. } => huber_model(spec, decay),
        ModelKind::Quantile { .. } => quantile_model(spec, decay),
        ModelKind::Ftrl {
            alpha,
            beta,
            l1,
            l2,
            strict_binary,
            loss,
            standardize,
            max_step,
        } => {
            let loss = match loss.as_deref() {
                None | Some("logistic") => FtrlLoss::Logistic,
                Some("squared") => FtrlLoss::Squared,
                Some(other) => {
                    return Err(crate::words_refusal(
                        "loss",
                        &["logistic", "squared"],
                        other,
                    ));
                }
            };
            let cfg = FtrlCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                alpha: alpha.unwrap_or(0.1),
                beta: beta.unwrap_or(1.0),
                l1: l1.unwrap_or(0.0),
                l2: l2
                    .or_else(|| spec.pinned_num(|p| p.l2))
                    .unwrap_or_else(|| crate::spec::pinned::code("l2", 0.0)),
                min_weight: spec.min_periods_or_default(),
                strict_binary: *strict_binary,
                loss,
                standardize: standardize
                    .or_else(|| spec.pins().and_then(|p| p.standardize))
                    .unwrap_or(true),
                max_step: max_step.map(|c| c.0),
            };
            Ok(AnyModel::Ftrl(Box::new(Ftrl::new(cfg)?)))
        }
        ModelKind::EwCov {
            stats,
            bias,
            precision_prior,
            mahal_quantiles,
            pca,
            pca_every,
            max_rows_between_pcas,
            lags,
            gram_threads: _,
            window_size: window,
            snapshot_every,
            max_rows_between_snapshots,
            window_budget: _,
            closed: _,
            shrinkage,
            shrinkage_target,
        } => {
            let names = stats
                .clone()
                .unwrap_or_else(|| vec!["mean".into(), "std".into(), "corr".into()]);
            let stats = names
                .iter()
                .map(|s| match s.as_str() {
                    "mean" => Ok(EwCovStat::Mean),
                    "var" => Ok(EwCovStat::Var),
                    "std" => Ok(EwCovStat::Std),
                    "cov" => Ok(EwCovStat::Cov),
                    "raw_cov" => Ok(EwCovStat::RawCov),
                    "corr" => Ok(EwCovStat::Corr),
                    "partial_corr" => Ok(EwCovStat::PartialCorr),
                    "mahal" => Ok(EwCovStat::Mahal),
                    "loglik" => Ok(EwCovStat::Loglik),
                    "lag_corr" => Ok(EwCovStat::LagCorr),
                    "shrinkage" => Ok(EwCovStat::Shrinkage),
                    other => Err(format!(
                        "stats lists {other:?}, which is not an ew_cov statistic. Use \
                         \"mean\", \"var\", \"std\", \"cov\", \"raw_cov\", \"corr\", \
                         \"partial_corr\", \"mahal\", \"loglik\", \"lag_corr\" or \"shrinkage\"."
                    )),
                })
                .collect::<Result<Vec<_>, String>>()?;
            let cfg = EwCovCfg {
                n_features: spec.k(),
                decay,
                stats,
                // Floored at 2 (`gate_floors`): a covariance below two rows
                // has nothing to report (review 2026-09-18, minor).
                min_weight: gate_floors(spec)[0],
                bias: *bias,
                precision_prior: *precision_prior,
                mahal_quantiles: mahal_quantiles.clone().unwrap_or_default(),
                pca: pca.unwrap_or(0),
                // The regressions' schedule (task 161): the clock, the rows,
                // or every row when neither is given.
                pca_every: match (pca_every, max_rows_between_pcas) {
                    (Some(e), _) => e.value(),
                    (None, Some(_)) => f64::INFINITY,
                    (None, None) => 0.0,
                },
                max_rows_between_pca: max_rows_between_pcas.unwrap_or(u32::MAX),
                lags: lags.clone().unwrap_or_default(),
                window: window.as_ref().map(Span::value),
                window_every: snapshot_every.as_ref().map(Span::value),
                max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
                shrinkage: crate::spec::shrinkage_of(
                    spec,
                    shrinkage.as_ref(),
                    shrinkage_target.as_ref(),
                    spec.k(),
                )?,
            };
            Ok(AnyModel::EwCov(Box::new(EwCovModel::new(cfg)?)))
        }
        ModelKind::Sgd { .. } => sgd_model(spec, decay),
        ModelKind::Pa {
            mode,
            c,
            eps,
            coef_min,
            coef_max,
            coef_sum,
            standardize,
            average,
            eps_outlier_threshold: _,
        } => {
            let mode = match mode.as_deref().unwrap_or("pa1") {
                "pa" => PaMode::Pa,
                "pa1" => PaMode::Pa1,
                "pa2" => PaMode::Pa2,
                other => {
                    return Err(format!(
                        "mode must be \"pa\", \"pa1\" or \"pa2\", but it is {other:?}. Set mode \
                         to one of those words."
                    ));
                }
            };
            let cfg = PaCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                fit_intercept: spec.fit_intercept,
                decay,
                mode,
                // PA-I's cap, in the target's units over `‖z‖²`'s.
                c: c.map_or(1.0, |n| n.0),
                // As `sgd`'s tube: 1% of the target's own spread (task 203),
                // kept by task 207's sweep.
                eps: eps.unwrap_or(0.01),
                min_weight: spec.min_periods_or_default(),
                constraint: constraint(spec.k(), coef_min, coef_max, *coef_sum),
                standardize: *standardize,
                average: *average,
                eps_outlier_threshold: spec.eps_outlier_threshold_or_default(),
            };
            Ok(AnyModel::Pa(Box::new(Pa::new(cfg)?)))
        }
        ModelKind::Holt {
            trend_half_life,
            trend,
            horizons,
            seasonal,
            seasonal_periods,
            period,
            seasonal_half_life,
            damping_half_life,
            start,
            initial_level,
            initial_trend,
            initial_seasonal,
            max_state_bytes: _,
        } => {
            // The level's half-life is the spec's own, so `half_life` means
            // the same thing here as it does for every other model; it had a
            // second name, `level_half_life`, until task 196.
            let level = match decay {
                Decay::Halflife(h) => h,
                // `lam = 1` forgets nothing, as for every other model; its
                // log is 0, and the division made it `-inf` (review
                // 2026-09-12, S30).
                Decay::Lam(1.0) => f64::INFINITY,
                Decay::Lam(l) => -std::f64::consts::LN_2 / l.ln(),
            };
            let cfg = HoltCfg {
                horizons: horizons
                    .iter()
                    .flatten()
                    .map(|h| h.span().value())
                    .collect(),
                n_targets: spec.m(),
                level_half_life: level,
                trend_half_life: trend_half_life.as_ref().map_or(level * 4.0, Span::value),
                min_weight: spec.min_periods_or_default(),
                trend: trend.unwrap_or(true),
                season: holt_season(seasonal.as_deref())?,
                season_periods: seasonal_periods.unwrap_or(0),
                period: period.as_ref().map_or(0.0, Span::value),
                seasonal_half_life: seasonal_half_life
                    .as_ref()
                    .map_or(f64::INFINITY, Span::value),
                damping_half_life: damping_half_life
                    .as_ref()
                    .map_or(f64::INFINITY, Span::value),
                start: holt_start(start.as_deref())?,
                initial_level: initial_level
                    .as_ref()
                    .map_or_else(Vec::new, FloatOrList::to_vec),
                initial_trend: initial_trend
                    .as_ref()
                    .map_or_else(Vec::new, FloatOrList::to_vec),
                initial_seasonal: holt_seasonal(initial_seasonal.as_deref()),
                max_state_bytes: spec.model_state_cap(),
            };
            Ok(AnyModel::Holt(Box::new(Holt::new(cfg)?)))
        }
        ModelKind::KMeans {
            k,
            warm_rows,
            init,
            seed,
            update_every_rows,
            split_merge,
            split_merge_every_rows,
            dead_frac,
            standardize,
            scale_floor,
            warm_span,
            update_every,
            split_merge_every,
            centers,
            learn,
            emit_distances,
            emit_inertia,
            emit_radius,
        } => {
            let seed_rule = crate::stream::init_rule(init.as_deref())?;
            let learn_on = learn.unwrap_or(centers.is_none());
            let std_on = standardize.unwrap_or(centers.is_none());
            let cfg = KMeansCfg {
                n_features: spec.k(),
                k: *k,
                decay,
                // One `min_weight` for the whole model: the spec's first
                // (and only) entry, defaulting like the regressions do.
                min_weight: spec.min_periods_per_target()[0],
                // At least `k`: a smaller one given is refused, and left out
                // it is the buffer `max(warm_rows, k)` always was (review
                // 2026-10-06, PC8).
                // Under a span the buffer holds the span's rows, at least
                // `k`; a count beside it is the spec's to refuse.
                warm_rows: warm_rows.unwrap_or_else(|| {
                    if warm_span.is_some() {
                        *k
                    } else {
                        (*k).max(500)
                    }
                }),
                seed_rule,
                seed: seed.unwrap_or(0),
                // A clock cadence alone has no row cap.
                update_every_rows: update_every_rows.unwrap_or(if update_every.is_some() {
                    u32::MAX
                } else {
                    1
                }),
                split_merge: split_merge.unwrap_or(0.5),
                split_merge_every_rows: split_merge_every_rows.unwrap_or(
                    if split_merge_every.is_some() {
                        u32::MAX
                    } else {
                        100
                    },
                ),
                // The dead rule runs at a split-merge check, so with none it
                // is 0, where a value above 0 is refused (CF6).
                dead_frac: dead_frac.unwrap_or(if *split_merge == Some(0.0) { 0.0 } else { 0.05 }),
                standardize: std_on,
                scale_floor: scale_floor.unwrap_or(0.1),
                warm_clock: warm_span.as_ref().map(Span::value),
                max_state_bytes: spec.model_state_cap(),
                update_every: update_every.as_ref().map(Span::value),
                split_merge_every: split_merge_every.as_ref().map(Span::value),
                centers: centers.clone(),
                learn: learn_on,
                emit_distances: *emit_distances,
                emit_inertia: *emit_inertia,
                emit_radius: *emit_radius,
            };
            Ok(AnyModel::KMeans(Box::new(KMeans::new(cfg)?)))
        }
        ModelKind::Micro {
            eps,
            beta_mu,
            max_clusters,
            prune_every,
            max_rows_between_prunes,
            macro_link,
            standardize,
            scale_floor,
        } => {
            let cfg = MicroCfg {
                n_features: spec.k(),
                decay,
                min_weight: spec.min_periods_per_target()[0],
                eps: *eps,
                beta_mu: beta_mu.unwrap_or(3.0),
                max_clusters: max_clusters.unwrap_or(200),
                // The regressions' schedule (task 163): the clock, the
                // learned rows, or, with neither, every 100 learned rows.
                prune_every: prune_every.as_ref().map_or(f64::INFINITY, Span::value),
                max_rows_between_prunes: match (prune_every, max_rows_between_prunes) {
                    (_, Some(r)) => *r,
                    (None, None) => 100,
                    (Some(_), None) => u32::MAX,
                },
                macro_link: *macro_link,
                standardize: standardize.unwrap_or(true),
                scale_floor: scale_floor.unwrap_or(0.1),
            };
            Ok(AnyModel::Micro(Box::new(Micro::new(cfg)?)))
        }
        ModelKind::EwClass {
            classes,
            covariance_type,
            precision_prior,
            window_size: window,
            snapshot_every,
            max_rows_between_snapshots,
            window_budget: _,
            closed: _,
            priors,
            reg_param,
            var_smoothing,
            shrinkage,
            shrinkage_target,
            likelihood,
            alpha,
            binarize,
            norm,
            n_categories,
        } => {
            // A discrete likelihood ([`rheon_core::NaiveBayes`]), its
            // settings' defaults scikit-learn's.
            let naive_bayes = match likelihood.as_deref() {
                Some(word) => rheon_core::Likelihood::parse(word)?,
                None => None,
            }
            .map(|lk| rheon_core::NaiveBayes {
                likelihood: lk,
                alpha: alpha.unwrap_or(1.0),
                binarize: match lk {
                    rheon_core::Likelihood::Bernoulli => Some(binarize.unwrap_or(0.0)),
                    _ => *binarize,
                },
                norm: norm.unwrap_or(false),
                n_categories: n_categories.clone().unwrap_or_default(),
                max_state_bytes: spec.model_state_cap(),
            });
            let cfg = EwClassCfg {
                n_features: spec.k(),
                n_classes: classes.len(),
                decay,
                min_weight: spec.min_periods_per_target()[0],
                covariance: match covariance_type {
                    Some(c) => Covariance::parse(c)?,
                    // A discrete likelihood reads each feature alone.
                    None if naive_bayes.is_some() => Covariance::Diagonal,
                    None => Covariance::Full,
                },
                precision_prior: *precision_prior,
                window: window.as_ref().map(Span::value),
                window_every: snapshot_every.as_ref().map(Span::value),
                max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
                shrinkage: crate::spec::shrinkage_of(
                    spec,
                    shrinkage.as_ref(),
                    shrinkage_target.as_ref(),
                    spec.k(),
                )?,
            };
            let opts = rheon_core::EwClassOpts {
                priors: priors.clone(),
                reg_param: *reg_param,
                var_smoothing: *var_smoothing,
                naive_bayes,
            };
            Ok(AnyModel::EwClass(Box::new(EwClass::with_opts(cfg, opts)?)))
        }
        // No decay to build with: `decays()` gives one undecayed instance.
        ModelKind::SeqTest { .. } => {
            let cfg = SeqTestCfg {
                n_targets: spec.m(),
                min_weight: spec.min_periods_or_default(),
            };
            Ok(AnyModel::SeqTest(Box::new(SeqTest::new(cfg)?)))
        }
        ModelKind::Marginal {
            window_size: window,
            snapshot_every,
            max_rows_between_snapshots,
            window_budget: _,
            closed: _,
            // A spec-level acceptance of the price, checked in `validate`.
            window_lags: _,
            feature_moments,
            lags,
            serial_rule,
            cross_lags,
            bins,
            bin_rule,
            bin_warm_rows,
            bin_edges,
            bin_budget,
            bin_stat,
            bin_huber_delta,
            bin_refit_rows,
            bin_warm_span,
            bin_refit_span,
            // The bank's, against every group's reservation (`reserve_refits`).
            refit_budget: _,
            // How the pairs are run, not what they are (`marginal_shards`).
            shards: _,
        } => {
            // The per-target thresholds go to the model whole: it is the
            // reader of its own state, so it gates each target's pairs
            // itself where a regression's stream layer would.
            let cfg = MarginalCfg {
                n_features: spec.k(),
                n_targets: spec.m(),
                decay,
                min_weight: spec.min_periods_per_target(),
                lags: lags.clone().unwrap_or_default(),
                cross_lags: cross_lags.clone(),
                serial_rule: match serial_rule.as_deref() {
                    None => None,
                    Some("truncated") => Some(rheon_core::SerialRule::Truncated),
                    Some("geometric") => Some(rheon_core::SerialRule::Geometric),
                    Some("bartlett") => Some(rheon_core::SerialRule::Bartlett),
                    Some(other) => {
                        return Err(crate::words_refusal(
                            "serial_rule",
                            &["truncated", "bartlett", "geometric"],
                            other,
                        ));
                    }
                },
                bins: match (bins, bin_edges) {
                    (None, None) => None,
                    (_, edges) => {
                        let n_bins = bins.unwrap_or(DEFAULT_BINS);
                        // Under a span of the clock no count is held to.
                        let warm_rows = if bin_warm_span.is_some() {
                            0
                        } else {
                            bin_warm_rows.unwrap_or_else(|| {
                                if edges.is_some() {
                                    rheon_core::default_bin_warm_rows(n_bins)
                                } else {
                                    default_bin_warm(spec, n_bins, *bin_budget).capped
                                }
                            })
                        };
                        Some(Box::new(rheon_core::BinCfg {
                            n_bins,
                            edges: edges.clone(),
                            rule: match bin_rule.as_deref() {
                                None | Some("quantile") => rheon_core::BinRule::Quantile,
                                Some("fixed") => rheon_core::BinRule::Fixed,
                                Some(other) => {
                                    return Err(crate::words_refusal(
                                        "bin_rule",
                                        &["quantile", "fixed"],
                                        other,
                                    ));
                                }
                            },
                            warm_rows,
                            stat: match bin_stat.as_deref() {
                                None | Some("mean") => rheon_core::BinStat::Mean,
                                Some("huber") => rheon_core::BinStat::Huber {
                                    delta: bin_huber_delta.map_or(DEFAULT_BIN_HUBER_DELTA, |n| n.0),
                                },
                                Some(other) => {
                                    return Err(crate::words_refusal(
                                        "bin_stat",
                                        &["mean", "huber"],
                                        other,
                                    ));
                                }
                            },
                            // On by default under a finite Huber cut, off
                            // otherwise (`validate` refuses a count given there).
                            refit_rows: match (bin_stat.as_deref(), bin_huber_delta) {
                                // `max(500, 30 · bins)`, the widest feature's
                                // bins (docs/PLAN.md task 278): 500 at the
                                // default 16, which the learned edges' warm-up of
                                // 1,000 rows covers, so by default the refit runs
                                // when the edges are fixed and holds no row of
                                // its own.
                                // A span in its place holds no count.
                                _ if bin_refit_span.is_some() => 0,
                                (Some("huber"), d) if d.is_none_or(|d| d.0.is_finite()) => {
                                    bin_refit_rows.unwrap_or_else(|| {
                                        rheon_core::default_bin_refit_rows(match edges {
                                            Some(e) => {
                                                e.iter().map(|f| f.len() + 1).max().unwrap_or(1)
                                            }
                                            None => n_bins,
                                        })
                                    })
                                }
                                _ => 0,
                            },
                            // Under `bin_stat = "huber"`, the target's MAD
                            // sketch in units of its first deviation.
                            mad_anchor: true,
                            budget_mib: bin_budget.map(|n| n.0),
                            warm_clock: bin_warm_span.as_ref().map(crate::span::Span::value),
                            refit_clock: bin_refit_span.as_ref().map(crate::span::Span::value),
                        }))
                    }
                },
                feature_moments: match feature_moments.as_deref() {
                    None | Some("per_target") => rheon_core::FeatureMomentLayout::PerTarget,
                    Some("shared") => rheon_core::FeatureMomentLayout::Shared,
                    Some(other) => {
                        return Err(format!(
                            "feature_moments must be \"per_target\" or \"shared\", but it is \
                             {other:?}. Set feature_moments to one of those words."
                        ));
                    }
                },
                window: window.as_ref().map(Span::value),
                window_every: snapshot_every.as_ref().map(Span::value),
                max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
            };
            let mut m = Marginal::new(cfg)?;
            // The rows a bin span holds are checked against the group's cap
            // (a setting of the run, set again on a load).
            m.set_state_cap(spec.model_state_cap());
            Ok(AnyModel::Marginal(Box::new(m)))
        }
        ModelKind::Deco { .. } => {
            let mut cfg = deco_cfg(spec)?;
            cfg.decay = decay;
            Ok(AnyModel::Deco(Box::new(Deco::new(cfg)?)))
        }
        // No decay to build with, so the one undecayed instance `decays()`
        // gives is the only one.
        ModelKind::Rcov { .. } => Ok(AnyModel::Rcov(Box::new(Rcov::new_within(
            rcov_cfg(spec)?,
            spec.state_cap_given(),
        )?))),
        ModelKind::Hmm { .. } => {
            let mut cfg = hmm_cfg(spec)?;
            cfg.decay = decay;
            let mut m = Hmm::new(cfg)?;
            m.span_set_ns(spec.smooth_span_ns());
            Ok(AnyModel::Hmm(Box::new(m)))
        }
        ModelKind::CorrChange { .. } => {
            let mut cfg = corrchange_cfg(spec)?;
            cfg.decay = decay;
            Ok(AnyModel::CorrChange(Box::new(CorrChange::new(cfg)?)))
        }
        // No decay: the run-length posterior is what forgets.
        ModelKind::Bocpd { .. } => Ok(AnyModel::Bocpd(Box::new(Bocpd::new(bocpd_cfg(spec)?)?))),
        // No decay: an audit counts every row.
        ModelKind::Audit { .. } => Ok(AnyModel::Audit(Box::new(rheon_core::Audit::new(
            audit_cfg(spec)?,
        )?))),
        ModelKind::Glm { .. } => {
            let mut cfg = glm_cfg(spec)?;
            cfg.decay = decay;
            Ok(AnyModel::Glm(Box::new(rheon_core::Glm::new(cfg)?)))
        }
        ModelKind::Hawkes { .. } => Ok(AnyModel::Hawkes(Box::new(rheon_core::Hawkes::new(
            hawkes_cfg(spec, decay)?,
        )?))),
        ModelKind::Expectile { .. } => Ok(AnyModel::Expectile(Box::new(
            rheon_core::Expectile::new(expectile_cfg(spec, decay)?)?,
        ))),
        // A decay of the evidence the parameters are fitted from; no
        // window, which would take a row out of a likelihood every later
        // variance read.
        ModelKind::Garch { .. } => Ok(AnyModel::Garch(Box::new(rheon_core::Garch::new(
            garch_cfg(spec, decay)?,
        )?))),
        ModelKind::DistFit { .. } => Ok(AnyModel::DistFit(Box::new(DistFitRows::new(
            rheon_core::DistFit::new(dist_fit_cfg(spec, decay)?)?,
        )))),
        ModelKind::Dcc { .. } => Ok(AnyModel::Dcc(Box::new(rheon_core::Dcc::new(dcc_cfg(
            spec, decay,
        )?)?))),
        ModelKind::Realized { .. } => Ok(AnyModel::Realized(Box::new(rheon_core::Realized::new(
            realized_cfg(spec, decay)?,
        )?))),

        ModelKind::Gmm(_) => Ok(AnyModel::Gmm(Box::new(rheon_core::Gmm::new(gmm_cfg(
            spec, decay,
        )?)?))),
        ModelKind::Pca { .. } => Ok(AnyModel::Pca(Box::new(rheon_core::StreamPca::new(
            pca_cfg(spec, decay)?,
        )?))),
        ModelKind::PowerVariation { .. } => Ok(AnyModel::PowerVariation(Box::new(
            rheon_core::PowerVariation::new(power_variation_cfg(spec, decay)?)?,
        ))),
        // A decay scales every centroid's weight alike; no window, which
        // would take a row out of a centroid.
        ModelKind::TDigest { .. } => Ok(AnyModel::TDigest(Box::new(
            rheon_core::TDigestModel::new(tdigest_cfg(spec, decay)?)?,
        ))),
        // A decay (rounded) or a window (exact), not both.
        ModelKind::Isotonic { .. } => Ok(AnyModel::Isotonic(Box::new(rheon_core::Isotonic::new(
            isotonic_cfg(spec, decay)?,
        )?))),
        ModelKind::Krls(_) => Ok(AnyModel::Krls(Box::new(rheon_core::Krls::new(
            crate::spec::krls_cfg(spec, decay)?,
        )?))),
        // A window of rows or of the clock, under any decay.
        ModelKind::KnnRegressor(_) => Ok(AnyModel::KnnRegressor(Box::new(
            rheon_core::KnnRegressor::new(crate::spec::knn_regressor_cfg(spec, decay)?)?,
        ))),
        ModelKind::KnnClassifier(_) => Ok(AnyModel::KnnClassifier(Box::new(
            rheon_core::KnnClassifier::new(crate::spec::knn_classifier_cfg(spec, decay)?)?,
        ))),
        ModelKind::Dependence(_) => Ok(AnyModel::Dependence(Box::new(
            rheon_core::Dependence::new(crate::spec::dependence_cfg(spec, decay)?)?,
        ))),
        ModelKind::DdSketch { .. } => Ok(AnyModel::DdSketch(Box::new(
            rheon_core::DdSketchModel::new(ddsketch_cfg(spec, decay)?)?,
        ))),
        ModelKind::EwmMoments { .. } => Ok(AnyModel::EwmMoments(Box::new(
            rheon_core::EwmMoments::new(crate::spec::ewm_moments_cfg(spec, decay)?)?,
        ))),
        ModelKind::Spectral(_) => Ok(AnyModel::Spectral(Box::new(rheon_core::Spectral::new(
            spectral_cfg(spec, decay)?,
        )?))),
        ModelKind::Sarima { .. } => Ok(AnyModel::Sarima(Box::new(rheon_core::Sarima::new(
            sarima_cfg(spec, decay)?,
        )?))),
        ModelKind::Tobit(_) => Ok(AnyModel::Tobit(Box::new(rheon_core::Tobit::new(
            crate::spec::tobit_cfg(spec, decay)?,
        )?))),
        ModelKind::DynamicFactor(_) => Ok(AnyModel::DynamicFactor(Box::new(
            rheon_core::DynamicFactor::new(crate::spec::dynamic_factor_cfg(spec, decay)?)?,
        ))),
        ModelKind::Ar { .. } => {
            let mut m = rheon_core::Ar::new(ar_cfg(spec, decay)?)?;
            // Each fit's factor, which its standard errors are read from.
            m.set_keep_factor(spec.emit_se_coef);
            Ok(AnyModel::Ar(Box::new(m)))
        }
        ModelKind::VectorAr(_) => {
            let mut m = rheon_core::VectorAr::new(crate::spec::vector_ar_cfg(spec, decay)?)?;
            // The coefficients' variances, which `se_coef` reports.
            m.set_keep_factor(spec.emit_se_coef);
            Ok(AnyModel::VectorAr(Box::new(m)))
        }
        ModelKind::HoeffdingTreeClassifier(_) => Ok(AnyModel::HoeffdingTreeClassifier(Box::new(
            rheon_core::HoeffdingTreeClassifier::new(crate::spec::hoeffding_tree_classifier_cfg(
                spec,
            )?)?,
        ))),
        ModelKind::HoeffdingTreeRegressor(_) => Ok(AnyModel::HoeffdingTreeRegressor(Box::new(
            rheon_core::HoeffdingTreeRegressor::new(crate::spec::hoeffding_tree_regressor_cfg(
                spec,
            )?)?,
        ))),
        ModelKind::AmfClassifier(_) => Ok(AnyModel::AmfClassifier(Box::new(
            rheon_core::AmfClassifier::new(crate::spec::amf_classifier_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::OnlineBaggingClassifier(_) => {
            let cfg = crate::spec::online_bagging_classifier_cfg(
                spec,
                decay,
                group_hash,
                draw_slot(spec),
            )?;
            let base = ensemble_base(spec, decay, group_hash, |held| {
                cfg.member_share(cfg.cap(), held)
            })?;
            Ok(AnyModel::OnlineBaggingClassifier(Box::new(
                rheon_core::BaggingClassifierModel::over(cfg, base)?,
            )))
        }
        ModelKind::OnlineBaggingRegressor(_) => {
            let cfg = crate::spec::online_bagging_regressor_cfg(
                spec,
                decay,
                group_hash,
                draw_slot(spec),
            )?;
            let base = ensemble_base(spec, decay, group_hash, |held| {
                cfg.member_share(cfg.cap(), held)
            })?;
            Ok(AnyModel::OnlineBaggingRegressor(Box::new(
                rheon_core::BaggingRegressorModel::over(cfg, base)?,
            )))
        }
        ModelKind::OnlineBoostingClassifier(_) => {
            let cfg = crate::spec::online_boosting_classifier_cfg(
                spec,
                decay,
                group_hash,
                draw_slot(spec),
            )?;
            let base = ensemble_base(spec, decay, group_hash, |held| {
                cfg.member_share(cfg.cap(), held)
            })?;
            Ok(AnyModel::OnlineBoostingClassifier(Box::new(
                rheon_core::BoostingClassifierModel::over(cfg, base)?,
            )))
        }
        ModelKind::AmfRegressor(_) => Ok(AnyModel::AmfRegressor(Box::new(
            rheon_core::AmfRegressor::new(crate::spec::amf_regressor_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::HatClassifier(_) => Ok(AnyModel::HatClassifier(Box::new(
            rheon_core::HatClassifier::new(crate::spec::hat_classifier_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::HatRegressor(_) => Ok(AnyModel::HatRegressor(Box::new(
            rheon_core::HatRegressor::new(crate::spec::hat_regressor_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::ArfClassifier(_) => Ok(AnyModel::ArfClassifier(Box::new(
            rheon_core::ArfClassifier::new(crate::spec::arf_classifier_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::ArfRegressor(_) => Ok(AnyModel::ArfRegressor(Box::new(
            rheon_core::ArfRegressor::new(crate::spec::arf_regressor_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
        ModelKind::SgtClassifier(_) => Ok(AnyModel::SgtClassifier(Box::new(
            rheon_core::SgtClassifier::new(crate::spec::sgt_classifier_cfg(spec)?)?,
        ))),
        ModelKind::SgtRegressor(_) => Ok(AnyModel::SgtRegressor(Box::new(
            rheon_core::SgtRegressor::new(crate::spec::sgt_regressor_cfg(spec)?)?,
        ))),
        ModelKind::AmRules(_) => Ok(AnyModel::AmRules(Box::new(rheon_core::AmRules::new(
            crate::spec::amrules_cfg(spec)?,
        )?))),
        ModelKind::Multinomial(_) => Ok(AnyModel::Multinomial(Box::new(
            rheon_core::Multinomial::new(crate::spec::multinomial_cfg(spec, decay)?)?,
        ))),
        ModelKind::Ordinal(_) => Ok(AnyModel::Ordinal(Box::new(rheon_core::Ordinal::new(
            crate::spec::ordinal_cfg(spec, decay)?,
        )?))),
        ModelKind::Fm(_) => Ok(AnyModel::Fm(Box::new(rheon_core::Fm::new(
            crate::spec::fm_cfg(spec, decay, group_hash, draw_slot(spec))?,
        )?))),
        ModelKind::Bandit(_) => Ok(AnyModel::Bandit(Box::new(rheon_core::Bandit::new(
            crate::spec::bandit_cfg(spec, decay, group_hash, draw_slot(spec))?,
        )?))),
        ModelKind::HalfSpaceTrees(_) => {
            let cfg = crate::spec::half_space_trees_cfg(spec, group_hash, draw_slot(spec))?;
            validate_hst_cfg(&cfg)?;
            Ok(AnyModel::HalfSpaceTrees(Box::new(
                rheon_core::HalfSpaceTrees::new(cfg)?,
            )))
        }
        ModelKind::RandomCutForest(_) => Ok(AnyModel::RandomCutForest(Box::new(
            rheon_core::RandomCutForest::new(crate::spec::random_cut_forest_cfg(
                spec,
                group_hash,
                draw_slot(spec),
            )?)?,
        ))),
    }
}

/// `holt`'s `seasonal`: absent, `"add"` or `"mul"`.
fn holt_season(word: Option<&str>) -> Result<rheon_core::HoltSeason, String> {
    match word {
        None => Ok(rheon_core::HoltSeason::None),
        Some("add") => Ok(rheon_core::HoltSeason::Add),
        Some("mul") => Ok(rheon_core::HoltSeason::Mul),
        Some(other) => Err(format!(
            "holt: seasonal must be \"add\" or \"mul\", but it is {other:?}. Use one of those \
             words."
        )),
    }
}

/// `holt`'s `start`: absent (the warm start), `"warm"`, `"known"` or
/// `"heuristic"`.
fn holt_start(word: Option<&str>) -> Result<rheon_core::HoltStart, String> {
    match word {
        None | Some("warm") => Ok(rheon_core::HoltStart::Warm),
        Some("known") => Ok(rheon_core::HoltStart::Known),
        Some("heuristic") => Ok(rheon_core::HoltStart::Heuristic),
        Some(other) => Err(format!(
            "holt: start must be \"warm\", \"known\" or \"heuristic\", but it is {other:?}. \
             Use one of those words."
        )),
    }
}

/// `holt`'s `initial_seasonal`: one list of numbers, for a single target,
/// or a list per target.
fn holt_seasonal(given: Option<&[FloatOrList]>) -> Vec<Vec<f64>> {
    match given {
        None => Vec::new(),
        Some(v) if v.iter().all(|e| matches!(e, FloatOrList::Float(_))) => {
            vec![v.iter().flat_map(FloatOrList::to_vec).collect()]
        }
        Some(v) => v.iter().map(FloatOrList::to_vec).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(model: &str, extra: &str) -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "targets": ["y"], "features": [],
                "half_life": 20.0, "model": {model}{extra}}}"#
        ))
        .unwrap()
    }

    /// Whether the first instance builds under the spec's own cap: a model
    /// builds with room, and is refused where its settings-sized state is
    /// past a cap of 64 bytes.
    #[test]
    fn the_first_model_builds_where_its_cap_holds_it() {
        let ar = r#"{"type": "ar", "lags": 50}"#;
        assert!(first_model_builds(&spec(ar, "")));
        assert!(first_model_builds(&spec(
            ar,
            r#", "max_state_bytes": 4000000"#
        )));
        assert!(!first_model_builds(&spec(ar, r#", "max_state_bytes": 64"#)));
    }

    /// An `hmm`'s width, taken from its settings, is the built model's, with no
    /// smoother and with either of the two.
    #[test]
    fn an_hmms_width_is_that_of_the_model_it_builds() {
        let hmm = |more: &str| -> Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "m", "features": ["a", "b"], "half_life": 20.0,
                    "clock": "t", "gap_cap": 100.0,
                    "model": {{"type": "hmm", "n_components": 3,
                        "precision_prior": 0.1{more}}}}}"#
            ))
            .unwrap()
        };
        for (more, width) in [
            ("", 0),
            (r#", "smooth_lag": 4"#, 3),
            (r#", "smooth_span": 10.0"#, 3),
        ] {
            let s = hmm(more);
            let (_, decay) = s.decays().unwrap().into_iter().next().unwrap();
            let built = build_one(&s, decay).unwrap().n_outputs();
            assert_eq!(outputs_per_instance(&s), Ok(built), "{more}");
            let plain = outputs_per_instance(&hmm("")).unwrap();
            assert_eq!(built, plain + width, "{more}");
        }
    }
}
