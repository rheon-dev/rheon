//! The configurations of the models a spec does not build field by field:
//! `audit`, `bocpd`, `corrchange`, `hmm`, `rcov` and `deco`, each read from
//! its spec, and `deco`'s block names; and the models `huber`, `quantile`
//! and `sgd` build from their specs; and the floor a model is read at below
//! its `min_weight` (moved out of `stream.rs` under the 250 KB cap a source
//! file is held to).

#[allow(unused_imports)]
use super::*;

/// A given `solve_every` as a model's configuration takes it: its value in
/// clock units, and `inf` for any value that never comes due
/// ([`rheon_core::SOLVE_NEVER`]; task 278), so a spec written with `1e18`
/// builds the model one written with `inf` does, to the bit.
pub(crate) fn solve_every_of(span: &Span) -> f64 {
    let v = span.value();
    if rheon_core::solve_never(v) {
        f64::INFINITY
    } else {
        v
    }
}

/// The refusal of a spec of another kind, passed to one kind's builder: a
/// caller's mistake in Rust, which a spec built by the bank never makes.
fn not_a(spec: &Spec, call: &str, kind: &str) -> String {
    format!(
        "{call}: spec {:?} is a {} spec, not a {kind} spec. Pass {call} a {kind} spec.",
        spec.name,
        spec.model.kind_name()
    )
}

/// The refusal a check stops at, with those found before it: the checks
/// after it read the word it refuses.
fn stop_at(mut no: rheon_core::Refusals, problem: String) -> String {
    no.refuse(problem);
    no.stop_here().err().unwrap_or_default()
}

/// An `audit` spec's [`rheon_core::AuditCfg`]: its columns are the spec's
/// features, and the clock's `gap_cap` is the stream's.
pub fn audit_cfg(spec: &Spec) -> Result<rheon_core::AuditCfg, String> {
    let ModelKind::Audit {
        pairs,
        distinct_cap,
        distinct_precision,
        distinct_window_rows,
        distinct_window_size,
        closed,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "audit_cfg", "audit"));
    };
    let precision = match *distinct_precision {
        None => None,
        Some(p) => {
            if !(rheon_core::MIN_DISTINCT_PRECISION as usize
                ..=rheon_core::MAX_DISTINCT_PRECISION as usize)
                .contains(&p)
            {
                return Err(format!(
                    "audit: distinct_precision must be from {} to {}, but it is {p}. Set \
                     distinct_precision to an integer from {} to {} (such as 12), or leave it out.",
                    rheon_core::MIN_DISTINCT_PRECISION,
                    rheon_core::MAX_DISTINCT_PRECISION,
                    rheon_core::MIN_DISTINCT_PRECISION,
                    rheon_core::MAX_DISTINCT_PRECISION,
                ));
            }
            Some(p as u8)
        }
    };
    let eff_cap = spec.model_state_cap();
    let has_distinct = precision.is_some()
        || distinct_window_rows.is_some()
        || distinct_window_size.is_some()
        || *closed != crate::spec::ModelClosed::Right
        || eff_cap.is_some();
    let distinct = has_distinct.then(|| {
        Box::new(rheon_core::AuditDistinctCfg {
            precision,
            window_rows: *distinct_window_rows,
            window_clock: distinct_window_size.as_ref().map(Span::value),
            closed: closed.edge(),
            max_state_bytes: eff_cap,
        })
    });
    let cfg = rheon_core::AuditCfg {
        n_columns: spec.features.len(),
        pairs: pairs.unwrap_or(false),
        distinct_cap: distinct_cap.unwrap_or(rheon_core::DISTINCT_CAP),
        gap_cap: spec.gap_cap.as_ref().map(Span::value),
        has_clock: spec.clock.is_some(),
        distinct,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `hawkes` spec's [`rheon_core::HawkesCfg`]: its nodes are the spec's
/// targets, and every parameter check is the model's.
pub fn hawkes_cfg(spec: &Spec, decay: rheon_core::Decay) -> Result<rheon_core::HawkesCfg, String> {
    let ModelKind::Hawkes {
        window_events,
        window_size,
        closed,
        ..
    } = &spec.model
    else {
        return Err(not_a(spec, "hawkes_cfg", "hawkes"));
    };
    let cfg = rheon_core::HawkesCfg {
        n_targets: spec.m(),
        kernel_decays: spec
            .model
            .hawkes_kernels()
            .into_iter()
            .map(|(b, _)| b)
            .collect(),
        decay,
        min_weight: spec.min_periods_or_default(),
        window_events: *window_events,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// An `expectile` spec's [`rheon_core::ExpectileCfg`] at `decay`: with no
/// refit given, the adaptive refit where the state's cap holds room for it
/// and the level is not 1/2 ([`rheon_core::default_expectile_adaptive_refit`]);
/// every parameter check is the model's, the state's bytes against
/// `max_state_bytes` among them.
pub fn expectile_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::ExpectileCfg, String> {
    let ModelKind::Expectile {
        expectile,
        ridge,
        refit_rows,
        refit_span,
        window_rows,
        window_size,
        closed,
        max_state_bytes: _,
        refit_budget,
        solve_every,
        max_rows_between_solves,
        standardize,
    } = &spec.model
    else {
        return Err(not_a(spec, "expectile_cfg", "expectile"));
    };
    one_refit(
        spec,
        "refit_rows",
        *refit_rows,
        "refit_span",
        refit_span.as_ref(),
    )?;
    let windowed = window_rows.is_some() || window_size.is_some();
    let eff_cap = spec.model_state_cap();
    let cap = eff_cap.unwrap_or(rheon_core::EXPECTILE_MAX_STATE_BYTES);
    let adaptive_refit = refit_rows.is_none()
        && refit_span.is_none()
        && rheon_core::default_expectile_adaptive_refit(
            spec.k(),
            spec.m(),
            spec.fit_intercept,
            windowed,
            cap,
            *expectile,
            // The ridge the features' moments are kept for: none in raw units.
            if standardize.unwrap_or(true) {
                spec.one_ridge_or_default(*ridge)
            } else {
                0.0
            },
        );
    let cfg = rheon_core::ExpectileCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        expectile: *expectile,
        ridge: spec.one_ridge_or_default(*ridge),
        min_weight: spec.min_periods_or_default(),
        refit_rows: refit_rows.unwrap_or(0),
        refit_clock: refit_span.as_ref().map(Span::value),
        window_rows: *window_rows,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        max_state_bytes: eff_cap,
        adaptive_refit,
        solve_every: solve_every.as_ref().map(solve_every_of),
        max_rows_between_solves: *max_rows_between_solves,
        standardize: standardize.unwrap_or(true),
    };
    budget_of_a_refit(
        spec,
        *refit_budget,
        cfg.refit_rows,
        cfg.refit_clock,
        cfg.adaptive_refit,
    )?;
    Ok(cfg)
}

/// A refit of a target's first rows is set by its count or its span, never
/// both, whatever the count: a count of 0, which says "no refit", given
/// beside a span was read as absent and the span ran (review 2026-11-23,
/// SPEC-5). The model refuses a count above 0 beside a span itself.
fn one_refit(
    spec: &Spec,
    rows_key: &str,
    rows: Option<u32>,
    span_key: &str,
    span: Option<&Span>,
) -> Result<(), String> {
    match (rows, span) {
        (Some(n), Some(s)) => Err(format!(
            "spec {:?}: {span_key} = {s} and {rows_key} = {n} are two refits of the first rows, \
             one by the clock and one by the rows, and a target is refit once. Leave one of \
             them out.",
            spec.name
        )),
        _ => Ok(()),
    }
}

/// A `refit_budget` bounds the memory a group's refit buffers hold, so a
/// spec that runs no refit has nothing for it to bound: refused, as
/// `marginal`'s is under the mean (review 2026-11-23, SPEC-10).
fn budget_of_a_refit(
    spec: &Spec,
    budget: Option<crate::spec::Num>,
    refit_rows: u32,
    refit_clock: Option<f64>,
    adaptive_refit: bool,
) -> Result<(), String> {
    if budget.is_some() && refit_rows == 0 && refit_clock.is_none() && !adaptive_refit {
        return Err(format!(
            "spec {:?}: refit_budget bounds the memory of the refit of each group's first rows, \
             but with these settings the spec runs no refit, so it bounds nothing. Leave \
             refit_budget out, or turn the refit on.",
            spec.name
        ));
    }
    Ok(())
}

/// A `realized` spec's [`rheon_core::RealizedCfg`] at `decay`: one series a
/// target. Every value is the model's own to check, the state's bytes
/// against `max_state_bytes` among them.
pub fn realized_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::RealizedCfg, String> {
    let ModelKind::Realized {
        window_rows,
        window_size,
        closed,
        lm_window_rows,
        lm_alpha,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "realized_cfg", "realized"));
    };
    Ok(rheon_core::RealizedCfg {
        n_targets: spec.m(),
        decay,
        min_weight: spec.min_periods_or_default(),
        window_rows: *window_rows,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        lm_window_rows: *lm_window_rows,
        lm_alpha: lm_alpha.unwrap_or(rheon_core::REALIZED_LM_ALPHA),
        max_state_bytes: spec.model_state_cap(),
    })
}

/// A `power_variation` spec's [`rheon_core::PowerVariationCfg`] at
/// `decay`: one series a target, each named term as the core's. A term's
/// shape (powers or a kernel, the options each takes) and its name are
/// checked here; every other value is the model's own to check.
pub fn power_variation_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::PowerVariationCfg, String> {
    use rheon_core::{PvTerm, PvTermKind};
    let ModelKind::PowerVariation {
        terms,
        window_rows,
        window_size,
        closed,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "power_variation_cfg", "power_variation"));
    };
    let mut no = rheon_core::Refusals::new();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(terms.len());
    for t in terms {
        let name = &t.name;
        if name.is_empty() {
            no.refuse(
                "power_variation: a term's name is empty. Give each term a name: its fields are \
                 <name>_<target>.",
            );
        } else if name == "n_kish" || name == "weight_sum" {
            no.refuse(format!(
                "power_variation: a term is named {name:?}, which names a field every \
                 power_variation reports. Give the term another name."
            ));
        } else if !seen.insert(name.as_str()) {
            no.refuse(format!(
                "power_variation: two terms are named {name:?}, and a name names a term's \
                 fields. Give each term its own name."
            ));
        }
        let scale = t.scale.unwrap_or(1);
        match (&t.powers, t.kernel) {
            (Some(powers), None) => {
                if t.bandwidth.is_some() || t.flat_top || t.center {
                    no.refuse(format!(
                        "power_variation: term {name:?} has powers, and bandwidth, flat_top \
                         and center belong to a kernel term. Leave them out, or give the term \
                         a kernel in place of its powers."
                    ));
                }
                out.push(PvTerm {
                    kind: PvTermKind::Multipower {
                        powers: powers.clone(),
                        normalize: t.normalize,
                    },
                    scale,
                });
            }
            (None, Some(kernel)) => {
                if t.normalize {
                    no.refuse(format!(
                        "power_variation: term {name:?} is a kernel term, and normalize \
                         belongs to a multipower term. Leave normalize out."
                    ));
                }
                match t.bandwidth {
                    Some(bandwidth) => out.push(PvTerm {
                        kind: PvTermKind::Kernel {
                            kernel,
                            bandwidth,
                            flat_top: t.flat_top,
                            center: t.center,
                        },
                        scale,
                    }),
                    None => no.refuse(format!(
                        "power_variation: term {name:?} has a kernel and no bandwidth. Give \
                         its bandwidth H, the last lag with weight."
                    )),
                }
            }
            (Some(_), Some(_)) => no.refuse(format!(
                "power_variation: term {name:?} has both powers and a kernel, and a term is \
                 one of the two. Split it into two terms."
            )),
            (None, None) => no.refuse(format!(
                "power_variation: term {name:?} has neither powers nor a kernel. Give its \
                 powers, such as [1, 1], or a kernel and a bandwidth."
            )),
        }
    }
    no.finish()?;
    Ok(rheon_core::PowerVariationCfg {
        n_targets: spec.m(),
        terms: out,
        decay,
        min_weight: spec.min_periods_or_default(),
        window_rows: *window_rows,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        max_state_bytes: spec.model_state_cap(),
    })
}

/// A `garch` spec's [`rheon_core::GarchCfg`]: one series a target, the
/// start 2,000 rows unless the spec gives rows or a span. Every value is
/// the model's own to check.
/// An `ar` spec's [`rheon_core::ArCfg`] under `decay`: its series are the
/// spec's targets and its exogenous regressors the features; every
/// parameter check is the model's.
pub fn ar_cfg(spec: &Spec, decay: rheon_core::Decay) -> Result<rheon_core::ArCfg, String> {
    let ModelKind::Ar {
        lags,
        ridge,
        max_state_bytes: _,
        select,
        window_size,
        snapshot_every,
        max_rows_between_snapshots,
        spacing,
        ..
    } = &spec.model
    else {
        return Err(not_a(spec, "ar_cfg", "ar"));
    };
    let cfg = rheon_core::ArCfg {
        n_targets: spec.m(),
        n_features: spec.k(),
        lags: lags.lags(),
        fit_intercept: spec.fit_intercept,
        decay,
        ridge: ridge.unwrap_or(0.0),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        select: match select.as_deref() {
            None => None,
            Some("aic") => Some(rheon_core::ArSelect::Aic),
            Some("aicc") => Some(rheon_core::ArSelect::Aicc),
            Some("bic") => Some(rheon_core::ArSelect::Bic),
            Some("hqic") => Some(rheon_core::ArSelect::Hqic),
            Some(other) => {
                return Err(format!(
                    "ar: select must be \"aic\", \"aicc\", \"bic\" or \"hqic\", but it is \
                     {other:?}. Use one of those words."
                ));
            }
        },
        window: window_size.as_ref().map(Span::value),
        window_every: snapshot_every.as_ref().map(Span::value),
        max_rows_between_snapshots: max_rows_between_snapshots.map(|r| r as usize),
        spacing: spacing.as_ref().map(Span::value),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `sarima` spec's [`rheon_core::SarimaCfg`] under `decay`: one series a
/// target, the features its exogenous regressors, every target's parameters
/// given (`params`) or estimated, an estimate decayed by `decay`. Every
/// value is the model's own to check.
pub fn sarima_cfg(spec: &Spec, decay: rheon_core::Decay) -> Result<rheon_core::SarimaCfg, String> {
    let ModelKind::Sarima {
        order,
        seasonal_order,
        enforce_stationarity,
        enforce_invertibility,
        max_se,
        spacing,
        max_state_bytes: _,
        params,
    } = &spec.model
    else {
        return Err(not_a(spec, "sarima_cfg", "sarima"));
    };
    let seasonal = seasonal_order.unwrap_or([0; 4]);
    // Given parameters: the exact filter at them, nothing estimated. The
    // estimator's settings do not apply.
    let (est, given) = match params {
        Some(sets) => {
            // The builders write the estimator's defaults whatever is
            // asked: only a setting other than its default is refused.
            let set = *enforce_stationarity == Some(false)
                || *enforce_invertibility == Some(false)
                || max_se.is_some_and(|v| v != rheon_core::SarimaEstimate::MAX_SE);
            if set {
                return Err(format!(
                    "spec {:?}: enforce_stationarity, enforce_invertibility and max_se set how \
                     the parameters are estimated, but params gives them, so nothing is \
                     estimated. Leave those at their defaults, or leave out params.",
                    spec.name
                ));
            }
            let mut given = Vec::with_capacity(sets.len());
            for (j, flat) in sets.iter().enumerate() {
                let p = rheon_core::SarimaParams::from_flat(flat, spec.k(), *order, seasonal)
                    .ok_or_else(|| {
                        let [p, _, q] = *order;
                        let [sp, _, sq, _] = seasonal;
                        format!(
                            "spec {:?}: params[{j}] must hold {} values, statsmodels' \
                             SARIMAX(...).param_names for these orders and {} features (the \
                             features' coefficients, ar, ma, seasonal ar, seasonal ma, then \
                             sigma2), but it holds {}. Give the fitted model's .params.",
                            spec.name,
                            spec.k() + p + q + sp + sq + 1,
                            spec.k(),
                            flat.len()
                        )
                    })?;
                given.push(p);
            }
            (None, given)
        }
        None => (
            Some(rheon_core::SarimaEstimate {
                enforce_stationarity: enforce_stationarity.unwrap_or(true),
                enforce_invertibility: enforce_invertibility.unwrap_or(true),
                max_se: max_se.unwrap_or(rheon_core::SarimaEstimate::MAX_SE),
            }),
            Vec::new(),
        ),
    };
    let cfg = rheon_core::SarimaCfg {
        n_targets: spec.m(),
        n_features: spec.k(),
        order: *order,
        seasonal_order: seasonal,
        params: given,
        spacing: spacing.as_ref().map_or(1.0, Span::value),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        estimate: est,
        decay,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `spectral` spec's [`rheon_core::SpectralCfg`] under `decay`: its
/// series are the spec's targets, its frequencies the periods' inverses.
pub fn spectral_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::SpectralCfg, String> {
    let ModelKind::Spectral(s) = &spec.model else {
        return Err(not_a(spec, "spectral_cfg", "spectral"));
    };
    let method = match s.method.as_deref().unwrap_or("dft") {
        "dft" => rheon_core::SpectralMethod::Dft,
        "lomb_scargle" => rheon_core::SpectralMethod::LombScargle,
        other => {
            return Err(format!(
                "spectral: method must be \"dft\" or \"lomb_scargle\", but it is {other:?}. Use \
                 one of those words."
            ));
        }
    };
    let scaling = match s.scaling.as_deref() {
        None => rheon_core::SpectralScaling::Density,
        Some("density") => rheon_core::SpectralScaling::Density,
        Some("spectrum") => rheon_core::SpectralScaling::Spectrum,
        Some(other) => {
            return Err(format!(
                "spectral: scaling must be \"density\" or \"spectrum\", but it is {other:?}. Use \
                 one of those words."
            ));
        }
    };
    if method == rheon_core::SpectralMethod::LombScargle
        && let Some(word) = s.scaling.as_deref()
    {
        return Err(format!(
            "spectral: scaling={word:?} applies only under method=\"dft\", not \
             method=\"lomb_scargle\": Lomb-Scargle always reports the normalized explained \
             variance share in [0, 1]. Leave scaling out, or set method=\"dft\"."
        ));
    }
    let mut no = rheon_core::Refusals::new();
    let frequencies = s
        .periods
        .spans()
        .iter()
        .map(|p| {
            let v = p.value();
            if !(v.is_finite() && v > 0.0) {
                no.refuse(format!(
                    "spectral: each period must be finite and above 0, but one is {v}. Give \
                     the periods to transform at, in clock units."
                ));
            }
            1.0 / v
        })
        .collect();
    no.stop_here()?;
    let cfg = rheon_core::SpectralCfg {
        n_targets: spec.m(),
        frequencies,
        spacing: s.spacing.as_ref().map_or(1.0, Span::value),
        decay,
        method,
        scaling,
        detrend: s.detrend.unwrap_or(true),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        window: s.window_size.as_ref().map(Span::value),
        window_every: s.snapshot_every.as_ref().map(Span::value),
        max_rows_between_snapshots: s.max_rows_between_snapshots.map(|r| r as usize),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `garch` spec's [`rheon_core::GarchCfg`] under `decay`, the evidence's
/// (none: `Halflife(inf)`).
pub fn garch_cfg(spec: &Spec, decay: rheon_core::Decay) -> Result<rheon_core::GarchCfg, String> {
    use rheon_core::{GarchDist, GarchVol};
    let ModelKind::Garch {
        vol,
        dist,
        truncation,
        variance_targeting,
        warm_rows,
        warm_span,
        horizons,
        max_forecast_work,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "garch_cfg", "garch"));
    };
    let vol = match vol.as_deref().unwrap_or("garch") {
        "garch" => GarchVol::Garch,
        "gjr" => GarchVol::Gjr,
        "egarch" => GarchVol::Egarch,
        "figarch" => GarchVol::Figarch,
        other => {
            return Err(format!(
                "garch: vol must be \"garch\", \"gjr\", \"egarch\" or \"figarch\", but it \
                 is {other:?}. Use one of those words."
            ));
        }
    };
    let dist = match dist.as_deref().unwrap_or("normal") {
        "normal" => GarchDist::Normal,
        "t" => GarchDist::T,
        "skewt" => GarchDist::Skewt,
        other => {
            return Err(format!(
                "garch: dist must be \"normal\", \"t\" or \"skewt\", but it is {other:?}. Use \
                 one of those words."
            ));
        }
    };
    let vt = variance_targeting.unwrap_or(false);
    let cfg = rheon_core::GarchCfg {
        n_targets: spec.m(),
        vol,
        dist,
        truncation: *truncation,
        variance_targeting: vt,
        warm_rows: warm_rows.unwrap_or_else(|| {
            rheon_core::default_garch_warm_rows(vol, dist, vt, spec.features.len())
        }),
        warm_span: warm_span.as_ref().map(Span::value),
        horizons: horizons
            .iter()
            .flatten()
            .map(crate::Horizon::rows)
            .collect(),
        max_forecast_work: *max_forecast_work,
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        n_inputs: spec.features.len(),
        adaptive_start: warm_rows.is_none() && warm_span.is_none(),
        decay,
    };
    cfg.validate()?;
    let labels: Vec<String> = horizons
        .iter()
        .flatten()
        .map(crate::Horizon::label)
        .collect();
    crate::spec::check_horizon_labels("garch", &labels)?;
    Ok(cfg)
}

/// A `tdigest` spec's [`rheon_core::TDigestModelCfg`] under `decay`: one
/// digest a target, at compression 100 unless the spec gives one. Every
/// value is the model's own to check.
pub fn tdigest_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::TDigestModelCfg, String> {
    let ModelKind::TDigest {
        compression,
        quantiles,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "tdigest_cfg", "tdigest"));
    };
    let cfg = rheon_core::TDigestModelCfg {
        n_targets: spec.m(),
        compression: compression.unwrap_or(rheon_core::TDIGEST_COMPRESSION),
        levels: quantiles.clone(),
        max_state_bytes: spec.model_state_cap(),
        decay,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `ddsketch` spec's [`rheon_core::DdSketchModelCfg`] under `decay`: one
/// sketch a target, at `relative_accuracy = tanh(1/128)` unless the spec gives one, its
/// window in rows or in clock units. Every value is the model's own to check.
pub fn ddsketch_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::DdSketchModelCfg, String> {
    let ModelKind::DdSketch {
        relative_accuracy,
        quantiles,
        window_rows,
        window_size,
        closed,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "ddsketch_cfg", "ddsketch"));
    };
    let cfg = rheon_core::DdSketchModelCfg {
        n_targets: spec.m(),
        relative_accuracy: relative_accuracy.unwrap_or(rheon_core::EW_QUANTILE_ALPHA),
        levels: quantiles.clone(),
        window_rows: *window_rows,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        decay,
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// An `isotonic` spec's [`rheon_core::IsotonicCfg`] under `decay`: one fit
/// a target on the spec's one feature, scikit-learn's defaults where the
/// spec gives none (increasing, no clip, `out_of_bounds = "nan"`). Every
/// value is the model's own to check.
pub fn isotonic_cfg(
    spec: &Spec,
    decay: rheon_core::Decay,
) -> Result<rheon_core::IsotonicCfg, String> {
    let ModelKind::Isotonic {
        increasing,
        y_min,
        y_max,
        out_of_bounds,
        window_rows,
        window_size,
        closed,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "isotonic_cfg", "isotonic"));
    };
    let out_of_bounds = match out_of_bounds.as_deref() {
        None | Some("nan") => rheon_core::IsotonicOutOfBounds::Nan,
        Some("clip") => rheon_core::IsotonicOutOfBounds::Clip,
        Some(other) => {
            return Err(format!(
                "isotonic: out_of_bounds must be \"nan\" or \"clip\", but it is {other:?}. \
                 Use one of those words."
            ));
        }
    };
    let cfg = rheon_core::IsotonicCfg {
        n_targets: spec.m(),
        increasing: increasing.unwrap_or(true),
        y_min: *y_min,
        y_max: *y_max,
        out_of_bounds,
        min_weight: spec.min_periods_or_default(),
        window_rows: *window_rows,
        window_clock: window_size.as_ref().map(Span::value),
        closed: closed.edge(),
        decay,
        max_state_bytes: spec.model_state_cap(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// A `dcc` spec's [`rheon_core::DccCfg`] under `decay`: the targets the
/// series, a GARCH margin each unless `margins` is `"none"` (adaptive
/// doubling from [`rheon_core::default_garch_warm_rows`] unless the spec
/// gives rows or a span), the correlation's start adaptive doubling from
/// [`rheon_core::default_dcc_warm_rows`] unless the spec gives rows or a
/// span, and `(alpha, beta[, gamma])` held where the spec gives them. Every value is
/// the model's own to check.
pub fn dcc_cfg(spec: &Spec, decay: Decay) -> Result<rheon_core::DccCfg, String> {
    use rheon_core::{GarchDist, GarchVol};
    let ModelKind::Dcc {
        asymmetric,
        margins,
        vol,
        dist,
        truncation,
        variance_targeting,
        margin_warm_rows,
        margin_warm_span,
        alpha,
        beta,
        gamma,
        warm_rows,
        warm_span,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "dcc_cfg", "dcc"));
    };
    let asymmetric = asymmetric.unwrap_or(false);
    let with_margins = match margins.as_deref().unwrap_or("garch") {
        "garch" => true,
        "none" => false,
        other => {
            return Err(format!(
                "dcc: margins must be \"garch\" or \"none\", but it is {other:?}. Use one of \
                 those words."
            ));
        }
    };
    let margin_keys_given = vol.is_some()
        || dist.is_some()
        || truncation.is_some()
        || variance_targeting.is_some()
        || margin_warm_rows.is_some()
        || margin_warm_span.is_some();
    if !with_margins && margin_keys_given {
        return Err(
            "dcc: margins = \"none\" runs no GARCH margin, but the spec sets one of vol, dist, \
             truncation, variance_targeting, margin_warm_rows or margin_warm_span. Leave them \
             out, or set margins to \"garch\"."
                .into(),
        );
    }
    let vol = match vol.as_deref().unwrap_or("garch") {
        "garch" => GarchVol::Garch,
        "gjr" => GarchVol::Gjr,
        "egarch" => GarchVol::Egarch,
        "figarch" => GarchVol::Figarch,
        other => {
            return Err(format!(
                "dcc: vol must be \"garch\", \"gjr\", \"egarch\" or \"figarch\", but it is \
                 {other:?}. Use one of those words."
            ));
        }
    };
    let dist = match dist.as_deref().unwrap_or("normal") {
        "normal" => GarchDist::Normal,
        "t" => GarchDist::T,
        "skewt" => GarchDist::Skewt,
        other => {
            return Err(format!(
                "dcc: dist must be \"normal\", \"t\" or \"skewt\", but it is {other:?}. Use \
                 one of those words."
            ));
        }
    };
    let params = match (alpha, beta, gamma) {
        (None, None, None) => None,
        (Some(a), Some(b), None) if !asymmetric => Some(vec![*a, *b]),
        (Some(a), Some(b), Some(g)) if asymmetric => Some(vec![*a, *b, *g]),
        _ => {
            return Err(format!(
                "dcc: the spec gives {} of the parameters, but they are held only all together. \
                 Give {}, or leave every one out to estimate them.",
                [("alpha", alpha), ("beta", beta), ("gamma", gamma)]
                    .iter()
                    .filter(|(_, v)| v.is_some())
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
                    + if !asymmetric && gamma.is_some() {
                        " (gamma is the asymmetric model's: set asymmetric to true)"
                    } else {
                        ""
                    },
                if asymmetric {
                    "alpha, beta and gamma"
                } else {
                    "alpha and beta"
                },
            ));
        }
    };
    let vt = variance_targeting.unwrap_or(false);
    let cfg = rheon_core::DccCfg {
        n_targets: spec.m(),
        asymmetric,
        margins: with_margins.then(|| rheon_core::GarchCfg {
            n_targets: spec.m(),
            vol,
            dist,
            truncation: *truncation,
            variance_targeting: vt,
            warm_rows: margin_warm_rows
                .unwrap_or_else(|| rheon_core::default_garch_warm_rows(vol, dist, vt, 0)),
            warm_span: margin_warm_span.as_ref().map(Span::value),
            horizons: Vec::new(),
            max_forecast_work: None,
            min_weight: 0.0,
            max_state_bytes: None,
            n_inputs: 0,
            adaptive_start: margin_warm_rows.is_none() && margin_warm_span.is_none(),
            // the margins' fit forgets nothing: the decay is the
            // correlation stage's
            decay: rheon_core::Decay::Halflife(f64::INFINITY),
        }),
        params,
        decay,
        warm_rows: warm_rows
            .unwrap_or_else(|| rheon_core::default_dcc_warm_rows(spec.m(), asymmetric)),
        warm_span: warm_span.as_ref().map(Span::value),
        min_weight: spec.min_periods_or_default(),
        max_state_bytes: spec.model_state_cap(),
        adaptive_start: warm_rows.is_none() && warm_span.is_none(),
    };
    // A margin's refusal names the margins' parameters as the spec spells
    // them.
    cfg.validate()
        .map_err(|e| match e.strip_prefix("dcc: garch: ") {
            Some(rest) => format!(
                "dcc: {}",
                rest.replace("warm_rows", "margin_warm_rows")
                    .replace("warm_span", "margin_warm_span")
            ),
            None => e,
        })?;
    Ok(cfg)
}

/// A `bocpd` spec's expected rows between changepoints, where it gives
/// neither `hazard_rows` nor `hazard`.
pub const BOCPD_HAZARD_ROWS: f64 = 250.0;

/// How far from a break, as a share of the rows since it, `bocpd` lets the
/// nearest run it keeps have begun, where a spec leaves `max_break_date_error`
/// out. It is a cost setting: the runs kept grow as its inverse.
pub const BOCPD_MAX_BREAK_DATE_ERROR: f64 = 0.5;

/// How many standard deviations from the rest a value of `bocpd`'s first rows
/// may lie and still set the prior's spread, where a spec leaves
/// `warm_outlier_threshold` out: `scipy.stats.sigmaclip`'s default.
pub const BOCPD_WARM_OUTLIER_THRESHOLD: f64 = 4.0;

/// A `bocpd` spec's [`BocpdCfg`]; every parameter check is the model's.
pub fn bocpd_cfg(spec: &Spec) -> Result<BocpdCfg, String> {
    let ModelKind::Bocpd {
        hazard,
        hazard_col,
        covariance_type,
        mean_prior,
        mean_precision_prior,
        prior_level,
        degrees_of_freedom_prior,
        covariance_prior,
        robust_beta,
        prune_below,
        max_run,
        warm_rows,
        warm_span,
        hazard_rows,
        hazard_kind,
        hazard_k,
        hazard_p,
        obs_var,
        max_state_bytes: _,
        max_break_date_error,
        warm_outlier_threshold,
    } = &spec.model
    else {
        return Err(not_a(spec, "bocpd_cfg", "bocpd"));
    };
    let mut no = rheon_core::Refusals::new();
    let nb_hazard = match hazard_kind.as_deref() {
        None | Some("constant") => {
            if hazard_k.is_some() || hazard_p.is_some() {
                no.refuse(
                    "bocpd: hazard_k and hazard_p apply only under hazard_kind=\"neg_binomial\". \
                     Set hazard_kind=\"neg_binomial\", or leave hazard_k and hazard_p out.",
                );
            }
            None
        }
        Some("neg_binomial") => {
            if hazard.is_some() {
                no.refuse(
                    "bocpd: hazard_kind=\"neg_binomial\" cannot be used with hazard: the \
                     negative-binomial hazard counts learned rows. Leave hazard out, or use \
                     hazard_kind=\"constant\".",
                );
            }
            if hazard_rows.is_some() {
                no.refuse(
                    "bocpd: hazard_kind=\"neg_binomial\" cannot be used with hazard_rows: \
                     hazard_rows sets a constant per-row hazard. Leave hazard_rows out, or use \
                     hazard_kind=\"constant\".",
                );
            }
            if hazard_col.is_some() {
                no.refuse(
                    "bocpd: hazard_kind=\"neg_binomial\" cannot be used with hazard_col. Leave \
                     hazard_col out, or use hazard_kind=\"constant\".",
                );
            }
            match (*hazard_k, *hazard_p) {
                (Some(k), Some(p)) => Some((k, p)),
                (None, Some(_)) => {
                    no.refuse(
                        "bocpd: hazard_kind=\"neg_binomial\" needs hazard_k and hazard_p, but \
                         hazard_k is not set. Set hazard_k to an integer of at least 1.",
                    );
                    None
                }
                (Some(_), None) => {
                    no.refuse(
                        "bocpd: hazard_kind=\"neg_binomial\" needs hazard_k and hazard_p, but \
                         hazard_p is not set. Set hazard_p to a probability in (0, 1].",
                    );
                    None
                }
                (None, None) => {
                    no.refuse(
                        "bocpd: hazard_kind=\"neg_binomial\" needs hazard_k and hazard_p, but \
                         neither is set. Set both hazard_k and hazard_p.",
                    );
                    None
                }
            }
        }
        Some(other) => {
            no.refuse(format!(
                "bocpd: {}",
                crate::words_refusal("hazard_kind", &["constant", "neg_binomial"], other)
            ));
            None
        }
    };
    let emission = if obs_var.is_some() {
        match covariance_type.as_deref() {
            None | Some("diag") => {}
            Some("full") => {
                no.refuse(
                    "bocpd: obs_var applies only under covariance_type=\"diag\", but \
                     covariance_type is \"full\". Set covariance_type=\"diag\", or leave obs_var \
                     out.",
                );
            }
            Some(other) => {
                no.refuse(format!(
                    "bocpd: {}",
                    crate::words_refusal("covariance_type", &["full", "diag"], other)
                ));
            }
        }
        if robust_beta.is_some() {
            no.refuse(
                "bocpd: robust_beta cannot be used with obs_var. Leave robust_beta out, or leave \
                 obs_var out.",
            );
        }
        if degrees_of_freedom_prior.is_some() {
            no.refuse(
                "bocpd: degrees_of_freedom_prior does not apply when obs_var is set, since the \
                 observation variance is known. Leave degrees_of_freedom_prior out, or leave \
                 obs_var out.",
            );
        }
        // With the variance known, the prior on a regime's mean is the
        // conjugate one, `μ ~ N(μ₀, s²/κ₀)`: `mean_precision_prior` is its
        // weight in rows, and `covariance_prior` an explicit `τ₀²` for a user
        // who knows the spread of the regimes' means. Two answers to one
        // question are refused.
        if mean_precision_prior.is_some() && covariance_prior.is_some() {
            no.refuse(
                "bocpd: under obs_var the prior variance of a regime's mean is obs_var / \
                 mean_precision_prior, or covariance_prior where it is given, and both are set. \
                 Give one of them.",
            );
        }
        BocpdEmission::KnownVariance
    } else {
        match (covariance_type.as_deref(), robust_beta) {
            (None | Some("diag"), None) => BocpdEmission::Diag,
            (None | Some("diag"), Some(b)) => {
                if !(b.is_finite() && *b > 0.0) {
                    no.refuse(format!(
                        "bocpd: robust_beta must be finite and above 0, but it is {b}. Set \
                         robust_beta to a small positive value such as 0.1, which ignores a row 20 \
                         standard deviations out and still finds a shift of 4 standard deviations, or leave it out to \
                         weigh every row in full."
                    ));
                }
                BocpdEmission::Robust
            }
            (Some("full"), None) => BocpdEmission::Gaussian,
            (Some("full"), Some(_)) => {
                no.refuse(
                    "bocpd: robust_beta applies only under covariance_type=\"diag\", but \
                     covariance_type is \"full\", which fits one distribution over all the \
                     features. Set covariance_type=\"diag\", or leave robust_beta out.",
                );
                BocpdEmission::Gaussian
            }
            (Some(other), _) => {
                no.refuse(format!(
                    "bocpd: {}",
                    crate::words_refusal("covariance_type", &["full", "diag"], other)
                ));
                BocpdEmission::Diag
            }
        }
    };
    let resolved_prior_level = match prior_level
        .as_deref()
        .or_else(|| spec.pins().and_then(|p| p.prior_level.as_deref()))
    {
        None => {
            if mean_prior.is_some() {
                rheon_core::BocpdPriorLevel::Fixed
            } else {
                rheon_core::BocpdPriorLevel::Birth
            }
        }
        Some("birth") => rheon_core::BocpdPriorLevel::Birth,
        Some("fixed") => rheon_core::BocpdPriorLevel::Fixed,
        Some(other) => {
            no.refuse(format!(
                "bocpd: {}",
                crate::words_refusal("prior_level", &["birth", "fixed"], other)
            ));
            rheon_core::BocpdPriorLevel::Fixed
        }
    };
    no.finish()?;
    let extras = rheon_core::BocpdCfgExtras {
        nb_hazard,
        obs_var: obs_var.as_ref().map(FloatOrList::to_vec),
        max_state_bytes: spec.model_state_cap(),
        prior_level: resolved_prior_level,
        // `inf` is off, and a configuration says nothing of it, so one from
        // before the setting keeps its bytes.
        max_break_date_error: max_break_date_error
            .map(|n| n.0)
            .or_else(|| spec.pinned_num(|p| p.max_break_date_error))
            .or(Some(BOCPD_MAX_BREAK_DATE_ERROR))
            .filter(|t| *t != f64::INFINITY),
        // Given beside a spread, for the model to refuse.
        warm_outlier_threshold: if covariance_prior.is_some() || obs_var.is_some() {
            warm_outlier_threshold.map(|n| n.0)
        } else {
            warm_outlier_threshold
                .map(|n| n.0)
                .or_else(|| spec.pinned_num(|p| p.warm_outlier_threshold))
                .or(Some(BOCPD_WARM_OUTLIER_THRESHOLD))
                .filter(|c| *c != f64::INFINITY)
        },
        start: if spec.bocpd_start_applies()
            && spec.pins().and_then(|p| p.bocpd_start.as_deref()) != Some("sample")
        {
            rheon_core::BocpdStart::Shrunk
        } else {
            rheon_core::BocpdStart::Sample
        },
    };
    let extras = (!extras.is_empty()).then(|| Box::new(extras));
    Ok(BocpdCfg {
        n_features: spec.k(),
        hazard: hazard
            .as_ref()
            .map(Span::value)
            .or(*hazard_rows)
            .unwrap_or(BOCPD_HAZARD_ROWS),
        hazard_from_row: hazard_col.is_some(),
        emission,
        prior_mean: mean_prior.clone(),
        prior_kappa: mean_precision_prior
            .or_else(|| spec.pinned_num(|p| p.mean_precision_prior))
            .unwrap_or(0.01),
        prior_nu: *degrees_of_freedom_prior,
        prior_scale: covariance_prior.clone(),
        robust_beta: robust_beta.unwrap_or(0.0),
        prune_below: prune_below.unwrap_or(1e-6),
        max_run: max_run.unwrap_or(10_000),
        min_weight: spec.min_periods_or_default(),
        warm_rows: *warm_rows,
        hazard_on_clock: hazard.is_some(),
        warm_clock: warm_span.as_ref().map(Span::value),
        extras,
    })
}

/// A `corrchange` spec's [`CorrChangeCfg`]; every parameter check is the
/// model's.
pub fn corrchange_cfg(spec: &Spec) -> Result<CorrChangeCfg, String> {
    let ModelKind::CorrChange {
        kind,
        window_rows: span_rows,
        alpha,
        alpha_adjust,
        bandwidth,
        scalar,
        crit,
        n_perm,
        permute_every_rows,
        perm_block,
        norm,
        seed,
        change_action,
        monitor_rows,
        boundary_gamma,
        permute_every,
        window_size,
        monitor_span,
        max_state_bytes,
        emit_n_flagged,
    } = &spec.model
    else {
        return Err(not_a(spec, "corrchange_cfg", "corrchange"));
    };
    // Every problem at once, but a kind outside the three stops the
    // checks: each after it asks what the kind reads.
    let mut no = rheon_core::Refusals::new();
    // Unset, the kind is the default, which a refusal of window_rows does
    // not name: the reader wrote no kind.
    let kind_given = kind.is_some();
    let (kind, name) = match kind.as_deref() {
        None | Some("monitor") => (CorrChangeKind::Monitor, "monitor"),
        Some("window") => (CorrChangeKind::Window, "window"),
        Some("sequential") => (CorrChangeKind::Sequential, "sequential"),
        Some(other) => {
            return Err(stop_at(
                no,
                format!(
                    "corrchange: {}",
                    crate::words_refusal("kind", &["monitor", "sequential", "window"], other)
                ),
            ));
        }
    };
    let span_rows = match (*span_rows, window_size) {
        (Some(rows), _) => rows,
        // On the clock: the model refuses the two together, and reads the
        // span from `span_clock`.
        (None, Some(_)) => 0,
        (None, None) => {
            // A subject either way: the spec's render drops "corrchange: ".
            let kind_said = if kind_given {
                format!("kind={name:?} ")
            } else {
                "the model ".to_string()
            };
            no.refuse(format!(
                "corrchange: {kind_said}needs window_rows, {}, but it is not set. Set window_rows \
                 to a number of rows, {} or more, or window_size to a span of the clock.",
                match kind {
                    CorrChangeKind::Sequential =>
                        "the rows of history each monitored period is tested against",
                    CorrChangeKind::Window => "the rows in each of the two windows compared",
                    CorrChangeKind::Monitor => "the rows of each span tested",
                },
                if kind == CorrChangeKind::Window { 3 } else { 8 }
            ));
            0
        }
    };
    let reset = match change_action.as_deref() {
        None | Some("flag") => false,
        Some("reset") => true,
        Some(other) => {
            no.refuse(format!(
                "corrchange: {}",
                crate::words_refusal("change_action", &["flag", "reset"], other)
            ));
            false
        }
    };
    let norm = match norm.as_deref() {
        None | Some("l1") => ChangeNorm::L1,
        Some("linf") => ChangeNorm::LInf,
        Some(other) => {
            no.refuse(format!(
                "corrchange: {}",
                crate::words_refusal("norm", &["l1", "linf"], other)
            ));
            ChangeNorm::L1
        }
    };
    // A parameter that belongs to another kind is refused, not ignored: a
    // `crit` given to `"monitor"` changed nothing, in silence. A value equal
    // to the builders' default (`norm = "l1"`, `change_action = "flag"`) is
    // taken as unset, since the Python builder writes those whether or not
    // asked.
    let mut refuse = |set: bool, param: &str, kinds: &str, why: &str| {
        if set {
            no.refuse(format!(
                "corrchange: {param} applies only under kind={kinds}, but kind is \
                 {name:?}{why}. Leave {param} out, or set kind={kinds}."
            ));
        }
    };
    let (monitor, window, sequential) = (
        kind == CorrChangeKind::Monitor,
        kind == CorrChangeKind::Window,
        kind == CorrChangeKind::Sequential,
    );
    if !window {
        refuse(n_perm.is_some(), "n_perm", "\"window\"", "");
        refuse(
            permute_every_rows.is_some(),
            "permute_every_rows",
            "\"window\"",
            "",
        );
        refuse(perm_block.is_some(), "perm_block", "\"window\"", "");
        refuse(permute_every.is_some(), "permute_every", "\"window\"", "");
        refuse(seed.is_some(), "seed", "\"window\"", "");
        refuse(norm != ChangeNorm::L1, "norm", "\"window\"", "");
        refuse(
            reset,
            "change_action=\"reset\"",
            "\"window\"",
            if monitor {
                ", whose span already ends at its flag"
            } else {
                ", whose monitored period already ends at its flag"
            },
        );
    }
    refuse(
        monitor && crit.is_some(),
        "crit",
        "\"window\" or \"sequential\"",
        ", whose critical value is the Kolmogorov quantile",
    );
    refuse(
        window && bandwidth.is_some(),
        "bandwidth",
        "\"monitor\" or \"sequential\"",
        "",
    );
    // `"window"` takes its permutation quantile at `alpha` itself, so a
    // spread over the pairs changed nothing there (task 160, CD4). The
    // builders' default, "bonferroni", is taken as unset.
    refuse(
        window && alpha_adjust.as_deref().is_some_and(|a| a != "bonferroni"),
        "alpha_adjust",
        "\"monitor\" or \"sequential\"",
        ", which takes its permutation quantile at alpha itself",
    );
    if !sequential {
        refuse(monitor_rows.is_some(), "monitor_rows", "\"sequential\"", "");
        refuse(monitor_span.is_some(), "monitor_span", "\"sequential\"", "");
        refuse(
            boundary_gamma.is_some(),
            "boundary_gamma",
            "\"sequential\"",
            "",
        );
    }
    // Under `window_rows`, the row window has a 64 MiB default budget
    // (`ROW_FORM_BYTES`); a written `max_state_bytes` above 64 MiB raises it
    // (as `corrchange`'s validation message instructs), while a cap at or
    // below 64 MiB only applies under `window_size` (or diagnostics).
    const CORRCHANGE_ROW_FORM_BYTES: u64 = 64 << 20;
    let eff_cap = spec.model_state_cap();
    let given_cap = max_state_bytes.or(spec.max_state_bytes);
    if (max_state_bytes.is_some()
        || (spec.max_state_bytes.is_some() && !spec.has_diagnostic_state_cap()))
        && window_size.is_none()
        && given_cap.is_some_and(|c| c <= CORRCHANGE_ROW_FORM_BYTES)
    {
        no.refuse(
            "corrchange: max_state_bytes applies only under window_size, where the rows a span \
             of the clock holds are the data's to number; window_rows bounds them already. \
             Leave max_state_bytes out, or give window_size in place of window_rows.",
        );
    }
    no.finish()?;
    Ok(CorrChangeCfg {
        n_features: spec.k(),
        kind,
        span_rows,
        alpha: alpha.unwrap_or(0.05),
        alpha_adjust: alpha_adjust.clone().unwrap_or_else(|| "bonferroni".into()),
        bandwidth: *bandwidth,
        scalar: scalar.unwrap_or(false),
        decay: rheon_core::Decay::Lam(1.0),
        crit: *crit,
        n_perm: n_perm.unwrap_or(200),
        // One critical value in force for one shift of the windows: the
        // draws then cost `n_perm · k²` a row whatever `window_rows` is.
        // A clock cadence alone has no count of reports, and under
        // `window_size` the shift is a span of the clock (below).
        permute_every_rows: permute_every_rows.unwrap_or(
            if permute_every.is_some() || window_size.is_some() {
                usize::MAX
            } else {
                span_rows
            },
        ),
        perm_block: perm_block.unwrap_or(1),
        norm,
        seed: seed.unwrap_or(0),
        reset,
        // W&G's `T = 1`: as many rows monitored as the history has, or
        // under `window_size` a period as long as the history's span.
        monitor_rows: match (sequential, window_size) {
            (false, _) => 0,
            (true, None) => monitor_rows.unwrap_or(span_rows),
            (true, Some(_)) => monitor_rows.unwrap_or(0),
        },
        boundary_gamma: boundary_gamma.unwrap_or(0.0),
        // Under `window_size` the value is redrawn once the windows have
        // moved on by a window, as `window_rows`' default redraws once
        // they have moved on by its rows.
        permute_every: permute_every.as_ref().map(Span::value).or_else(|| {
            window_size
                .as_ref()
                .filter(|_| window && permute_every_rows.is_none())
                .map(Span::value)
        }),
        span_clock: window_size.as_ref().map(Span::value),
        monitor_clock: match (sequential, window_size, monitor_span) {
            (true, _, Some(s)) => Some(s.value()),
            (true, Some(w), None) if monitor_rows.is_none() => Some(w.value()),
            (_, _, s) => s.as_ref().map(Span::value),
        },
        max_state_bytes: eff_cap,
        emit_n_flagged: *emit_n_flagged,
    })
}

/// An `hmm` spec's [`HmmCfg`]. The decay is the caller's; every other check
/// is the model's, so `Spec::validate` gets the same messages.
pub fn hmm_cfg(spec: &Spec) -> Result<HmmCfg, String> {
    let ModelKind::Hmm {
        k,
        covariance_type,
        precision_prior,
        learn,
        transition_prior,
        transition,
        means,
        covs,
        warm_rows,
        init,
        seed,
        exog_tvtp,
        tvtp_coef,
        prior_rows,
        warm_span,
        smooth_lag,
        smooth_span,
        max_state_bytes: _,
        params,
        means_weight,
        covariance_prior,
        covariance_weight,
        init_metric,
        targets,
        order,
        switching_trend,
        switching_exog,
        switching_ar,
        switching_variance,
        coefs,
        variances,
    } = &spec.model
    else {
        return Err(not_a(spec, "hmm_cfg", "hmm"));
    };
    // Every problem at once; none of these reads what another refuses.
    let mut no = rheon_core::Refusals::new();
    let tvtp = match (exog_tvtp, tvtp_coef) {
        (Some(_), Some(ab)) if ab.len() == 2 => Some((ab[0].clone(), ab[1].clone())),
        (Some(_), got) => {
            no.refuse(format!(
                "hmm: exog_tvtp needs tvtp_coef, two n_components by n_components matrices, \
                 each flattened by rows, but {}. Give tvtp_coef as a list of the two matrices, \
                 or leave exog_tvtp out.",
                got.as_ref().map_or_else(
                    || "tvtp_coef is not set".to_string(),
                    |ab| format!(
                        "tvtp_coef holds {} matri{}",
                        ab.len(),
                        if ab.len() == 1 { "x" } else { "ces" }
                    )
                )
            ));
            None
        }
        (None, Some(_)) => {
            no.refuse(
                "hmm: tvtp_coef needs exog_tvtp, the column its transitions read, but \
                 exog_tvtp is not set. Set exog_tvtp, or leave tvtp_coef out.",
            );
            None
        }
        (None, None) => None,
    };
    // A parameter its mode does not read is refused, not ignored (review
    // 2026-10-06, CE4): under `tvtp_coef` no transition count is learned,
    // and with the states given nothing is seeded. A value given is told
    // from the default here, where both are `None` until filled.
    for (param, given) in [
        ("transition", transition.is_some()),
        ("transition_prior", transition_prior.is_some()),
    ] {
        if given && tvtp.is_some() {
            no.refuse(format!(
                "hmm: {param} does not apply under tvtp_coef, which reads each row's \
                 transitions from exog_tvtp and learns no transition counts. Leave {param} out, \
                 or leave out tvtp_coef."
            ));
        }
    }
    if warm_rows.is_some() && warm_span.is_some() {
        no.refuse(
            "hmm: warm_span and warm_rows are two warm-ups, and the states are seeded once. \
             Leave one of them out.",
        );
    }
    for (param, given) in [
        ("warm_rows", warm_rows.is_some()),
        ("warm_span", warm_span.is_some()),
        ("init", init.is_some()),
        ("init_metric", init_metric.is_some()),
        ("seed", seed.is_some()),
    ] {
        if given && means.is_some() && covs.is_some() {
            no.refuse(format!(
                "hmm: {param} does not apply when means and covs are given, since the states \
                 are then not seeded from the first rows. Leave {param} out, or leave out means \
                 and covs."
            ));
        }
    }
    // A target makes the regimes a regression's: the Gaussian state's
    // settings are refused beside it, and the regression's without it.
    if targets.is_some() {
        for (param, given) in [
            ("covariance_type", covariance_type.is_some()),
            ("means", means.is_some()),
            ("covs", covs.is_some()),
            ("init", init.is_some()),
            ("seed", seed.is_some()),
        ] {
            if given {
                no.refuse(format!(
                    "hmm: {param} is a Gaussian state's setting, and a model with a target has \
                     regimes of a regression instead. Leave {param} out, or leave targets out."
                ));
            }
        }
        if init_metric.is_some() {
            no.refuse(
                "hmm: init_metric does not apply with a target: the regimes of a regression \
                 start from fits of the target, not from distances between rows of features. \
                 Leave init_metric out, or leave targets out.",
            );
        }
        if (warm_rows.is_some() || warm_span.is_some()) && coefs.is_some() {
            no.refuse(
                "hmm: warm_rows and warm_span do not apply when coefs and variances are given, \
                 since the regimes are then not fitted from the first rows. Leave them out, or \
                 leave out coefs and variances.",
            );
        }
    } else {
        for (param, given) in [
            ("order", order.is_some()),
            ("switching_trend", switching_trend.is_some()),
            ("switching_exog", switching_exog.is_some()),
            ("switching_ar", switching_ar.is_some()),
            ("switching_variance", switching_variance.is_some()),
            ("coefs", coefs.is_some()),
            ("variances", variances.is_some()),
        ] {
            if given {
                no.refuse(format!(
                    "hmm: {param} is a regression's setting, and applies only with a target. \
                     Give targets, or leave {param} out."
                ));
            }
        }
    }
    let switching = targets.as_ref().map(|_| {
        let order = order.unwrap_or(0);
        let mut flags = Vec::new();
        if spec.fit_intercept {
            flags.push(switching_trend.unwrap_or(true));
        }
        flags.extend(std::iter::repeat_n(
            switching_exog.unwrap_or(true),
            spec.k(),
        ));
        flags.extend(std::iter::repeat_n(switching_ar.unwrap_or(true), order));
        Box::new(rheon_core::SwitchingCfg {
            intercept: spec.fit_intercept,
            order,
            switching: flags,
            switching_variance: switching_variance.unwrap_or(false),
            coefs: coefs.clone(),
            variances: variances.clone(),
        })
    });
    let covariance = covariance_type
        .as_deref()
        .map_or(Ok(rheon_core::HmmCovariance::Full), |w| {
            rheon_core::HmmCovariance::parse(w).map_err(|_| {
                format!(
                    "hmm: {}",
                    crate::words_refusal(
                        "covariance_type",
                        &["full", "tied", "diag", "spherical"],
                        w
                    )
                )
            })
        });
    let seed_rule = crate::stream::init_rule(init.as_deref());
    let seed_spread = match init_metric.as_deref() {
        None | Some("raw") => false,
        Some("spread") => true,
        Some(other) => {
            no.refuse(format!(
                "hmm: {}",
                crate::words_refusal("init_metric", &crate::spec::INIT_METRIC_WORDS, other)
            ));
            false
        }
    };
    no.take(covariance.as_ref().map(|_| ()).map_err(Clone::clone));
    no.take(seed_rule.as_ref().map(|_| ()).map_err(Clone::clone));
    no.finish()?;
    let extras = rheon_core::HmmCfgExtras {
        smooth_lag: smooth_lag.map(|l| usize::try_from(l).unwrap_or(usize::MAX)),
        smooth_span: smooth_span.as_ref().map(Span::value),
        // The group's cap, the smoother's and a warm span's alike (review
        // 584, CC4: without a smoother the spec's cap never reached the
        // warm-up).
        max_state_bytes: spec.model_state_cap(),
        params: params.clone(),
        means_weight: *means_weight,
        covariance_prior: covariance_prior.as_ref().map(FloatOrList::to_vec),
        covariance_weight: *covariance_weight,
        switching,
        seed_spread,
    };
    let extras = (!extras.is_empty()).then(|| Box::new(extras));
    let learn_flag = match (*learn, params.as_deref()) {
        (Some(b), _) => b,
        (None, Some("")) => false,
        (None, _) => true,
    };
    Ok(HmmCfg {
        n_features: spec.k(),
        k: *k,
        decay: rheon_core::Decay::Lam(1.0),
        covariance: covariance?,
        precision_prior: *precision_prior,
        min_weight: spec.min_periods_or_default(),
        learn: learn_flag,
        transition_prior: transition_prior.unwrap_or(1.0),
        transition: transition.clone(),
        means: means.clone(),
        covs: covs.clone(),
        warm_rows: warm_rows.unwrap_or_else(|| {
            if warm_span.is_some() {
                *k
            } else {
                (*k).max(1000)
            }
        }),
        seed_rule: seed_rule?,
        seed: seed.unwrap_or(0),
        tvtp,
        prior_rows: *prior_rows,
        warm_clock: warm_span.as_ref().map(Span::value),
        extras,
    })
}

impl Spec {
    /// Whether an `rcov` estimates its groups' blocks: always, but where a
    /// `spot_bandwidth` asks for the covariance at each row and no
    /// `group_close` for a block.
    pub(crate) fn rcov_has_block(&self) -> bool {
        let spot = matches!(
            self.model,
            ModelKind::Rcov {
                spot_bandwidth: Some(_),
                ..
            }
        );
        !spot || self.group_close.is_some()
    }
}

/// An `rcov` spec's [`RcovCfg`]. Every parameter check is the model's, so
/// `Spec::validate` and the CLI get one set of messages.
pub fn rcov_cfg(spec: &Spec) -> Result<RcovCfg, String> {
    let ModelKind::Rcov {
        kind,
        kernel,
        bandwidth,
        jitter,
        theta,
        psd,
        block_rows,
        max_bandwidth,
        preavg_rows,
        noise_stride,
        iv_stride,
        iv_floor,
        spot_bandwidth,
        spot_kind,
    } = &spec.model
    else {
        return Err(not_a(spec, "rcov_cfg", "rcov"));
    };
    let kind = match kind.as_deref() {
        None | Some("kernel") => RcovKind::Kernel,
        Some("preavg") => RcovKind::Preavg,
        Some("plain") => RcovKind::Plain,
        Some(other) => {
            return Err(stop_at(
                rheon_core::Refusals::new(),
                format!(
                    "rcov: {}",
                    crate::words_refusal("kind", &["kernel", "preavg", "plain"], other)
                ),
            ));
        }
    };
    let mut no = rheon_core::Refusals::new();
    let spot = match (spot_bandwidth, spot_kind.as_deref()) {
        (_, Some(other)) if RcovSpotKind::of(other).is_none() => {
            no.refuse(format!(
                "rcov: {}",
                crate::words_refusal("spot_kind", &["plain", "lag1"], other)
            ));
            None
        }
        (None, Some(_)) => {
            no.refuse(
                "rcov: spot_kind applies only with spot_bandwidth, which turns on the covariance \
                 at every row, but spot_bandwidth is not set. Leave spot_kind out, or set \
                 spot_bandwidth.",
            );
            None
        }
        (None, None) => None,
        (Some(h), word) => Some(RcovSpotCfg {
            bandwidth: h.value(),
            kind: word
                .and_then(RcovSpotKind::of)
                .unwrap_or(if kind == RcovKind::Plain {
                    RcovSpotKind::Plain
                } else {
                    RcovSpotKind::Lag1
                }),
            block: spec.rcov_has_block(),
        }),
    };
    // What only a block reads, given where no block runs.
    if !spec.rcov_has_block() {
        for (param, given) in [
            ("bandwidth", bandwidth.is_some()),
            ("jitter", jitter.is_some()),
            ("theta", theta.is_some()),
            ("block_rows", block_rows.is_some()),
            ("max_bandwidth", max_bandwidth.is_some()),
            ("preavg_rows", preavg_rows.is_some()),
            ("noise_stride", noise_stride.is_some()),
            ("iv_stride", iv_stride.is_some()),
            ("iv_floor", iv_floor.is_some()),
        ] {
            if given {
                no.refuse(format!(
                    "rcov: {param} is a setting of the block's estimate, and without \
                     group_close no block is estimated. Leave {param} out, or set group and \
                     group_close."
                ));
            }
        }
        no.stop_here()?;
    }
    // A parameter its kind does not read is refused, not ignored, as
    // `bandwidth` and `preavg_rows` are (review 2026-10-06, CE4): the jitter
    // and the ring are the kernel's, `theta` sets the pre-averaging window.
    // The builders leave both `None` unless given.
    for (param, given, owner) in [
        ("jitter", jitter.is_some(), RcovKind::Kernel),
        ("max_bandwidth", max_bandwidth.is_some(), RcovKind::Kernel),
        ("theta", theta.is_some(), RcovKind::Preavg),
    ] {
        if given && kind != owner {
            no.refuse(format!(
                "rcov: {param} applies only under kind={:?}, but kind is {:?}. Leave {param} \
                 out, or set kind={:?}.",
                owner.as_str(),
                kind.as_str(),
                owner.as_str()
            ));
        }
    }
    // `preavg_rows` fixes the window, which is all `theta` sets: a `theta`
    // beside it is read by nothing, and is refused, as the Python builder
    // refuses it.
    if let (Some(theta), Some(_)) = (theta, preavg_rows) {
        no.refuse(format!(
            "rcov: theta={theta:?} has no effect beside preavg_rows, which fixes the \
             pre-averaging span theta would set. Leave theta out."
        ));
    }
    no.finish()?;
    let resolved_iv_floor = if iv_floor.is_some() {
        *iv_floor
    } else if kind == RcovKind::Kernel && bandwidth.is_none() {
        spec.rcov_iv_floor_or_default()
    } else {
        None
    };
    Ok(RcovCfg {
        n_features: spec.k(),
        kind,
        kernel: kernel.clone().unwrap_or_else(|| "parzen".into()),
        bandwidth: *bandwidth,
        jitter: jitter.unwrap_or(2),
        theta: theta.unwrap_or(1.0),
        psd: psd.unwrap_or(true),
        block_rows: *block_rows,
        max_bandwidth: *max_bandwidth,
        preavg_rows: *preavg_rows,
        noise_stride: noise_stride.unwrap_or(1),
        iv_stride: iv_stride.unwrap_or(20),
        iv_floor: resolved_iv_floor,
        spot,
    })
}

/// The named blocks of a `deco` spec, if it has any.
fn blocks_named(model: &ModelKind) -> Option<&Vec<(String, Vec<String>)>> {
    match model {
        ModelKind::Deco { blocks, .. } => blocks.as_ref(),
        _ => None,
    }
}

/// A `deco` spec's [`DecoCfg`], with the block *names* resolved to feature
/// positions. The decay is the caller's (one instance per half-life); every
/// other check is `DecoCfg::validate`'s, so `Spec::validate` gets the same
/// messages the model would give.
pub fn deco_cfg(spec: &Spec) -> Result<DecoCfg, String> {
    let ModelKind::Deco {
        dynamics,
        alpha,
        beta,
        blocks,
        level,
    } = &spec.model
    else {
        return Err(not_a(spec, "deco_cfg", "deco"));
    };
    // Every problem at once; none of these reads what another refuses.
    let mut no = rheon_core::Refusals::new();
    let dynamics = match dynamics.as_deref() {
        None | Some("ew") => DecoDynamics::Ew,
        Some("linear") => DecoDynamics::Linear,
        Some(other) => {
            no.refuse(format!(
                "deco: {}",
                crate::words_refusal("dynamics", &["ew", "linear"], other)
            ));
            DecoDynamics::Ew
        }
    };
    let level = match level.as_deref() {
        None | Some("ratio") => rheon_core::DecoLevel::Ratio,
        Some("bounded") => rheon_core::DecoLevel::Bounded,
        Some(other) => {
            no.refuse(format!(
                "deco: {}",
                crate::words_refusal("level", &["ratio", "bounded"], other)
            ));
            rheon_core::DecoLevel::Ratio
        }
    };
    let blocks = match blocks {
        None => Vec::new(),
        Some(named) if named.is_empty() => {
            // An empty list is not "one block of everything" and not the
            // unblocked form either; whichever was meant, say which.
            no.refuse(
                "deco: blocks must name at least one block, but it names none. Leave blocks \
                 out for one correlation shared by every pair of features, or name at least one \
                 block.",
            );
            Vec::new()
        }
        Some(named) => named
            .iter()
            .map(|(name, cols)| {
                cols.iter()
                    .filter_map(|c| {
                        let at = spec.features.iter().position(|f| f == c);
                        if at.is_none() {
                            no.refuse(format!(
                                "deco: block {name:?} lists {c:?}, which is not one of \
                                 features. Add {c:?} to features, or remove it from the block."
                            ));
                        }
                        at
                    })
                    .collect::<Vec<usize>>()
            })
            .collect::<Vec<_>>(),
    };
    // The blocks' rules said by name, where the reader wrote names: the
    // core's own check (`DecoCfg::validate`) knows only positions, and
    // stays as the Rust API's. Once every name is a feature.
    if let Some(named) = blocks_named(&spec.model)
        && !named.is_empty()
        && named
            .iter()
            .all(|(_, cols)| cols.iter().all(|c| spec.features.contains(c)))
    {
        no.take(deco_blocks_by_name(&spec.features, named));
    } else if blocks_named(&spec.model).is_some_and(|named| !named.is_empty()) {
        // A block naming another column leaves the by-name rules (a
        // feature in no block among them) unchecked: say so.
        if !no.is_empty() {
            let _ = no.stop_here();
        }
    }
    // A JSON or TOML spec writes `blocks` as an array of pairs, so two of
    // them can carry the same name; the collision then surfaces as two
    // output fields called `u_u` rather than as the block list's problem.
    if let Some(named) = blocks_named(&spec.model) {
        let mut seen = std::collections::HashSet::new();
        for (dup, _) in named.iter().filter(|(n, _)| !seen.insert(n.as_str())) {
            no.refuse(format!(
                "deco: blocks names {dup:?} more than once, but a block's name labels its \
                 output fields. Rename all but one of them."
            ));
        }
    }
    no.finish()?;
    Ok(DecoCfg {
        n_features: spec.k(),
        decay: rheon_core::Decay::Lam(1.0),
        dynamics,
        alpha: *alpha,
        beta: *beta,
        blocks,
        min_weight: spec.min_periods_or_default(),
        level,
    })
}

/// `deco`'s blocks, each of whose columns is a feature, held to the
/// model's rules by name: each block lists each feature once and holds at
/// least two, and each feature is in exactly one block. Every problem at
/// once.
fn deco_blocks_by_name(features: &[String], named: &[(String, Vec<String>)]) -> Result<(), String> {
    let quoted = |v: &[&String]| {
        let q: Vec<String> = v.iter().map(|c| format!("{c:?}")).collect();
        match q.split_last() {
            Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
            _ => q.join(""),
        }
    };
    let mut no = rheon_core::Refusals::new();
    let mut owner: Vec<(&String, Vec<&String>)> = Vec::new();
    for (name, cols) in named {
        let mut distinct: Vec<&String> = Vec::new();
        let mut twice: Vec<&String> = Vec::new();
        for c in cols {
            if distinct.contains(&c) {
                if !twice.contains(&c) {
                    twice.push(c);
                }
            } else {
                distinct.push(c);
            }
        }
        if !twice.is_empty() {
            no.refuse(format!(
                "deco: block {name:?} lists {} more than once. List each feature once in a block.",
                quoted(&twice)
            ));
        }
        if distinct.len() < 2 {
            no.refuse(format!(
                "deco: block {name:?} must hold at least two features, since its correlation is \
                 between them, but it holds {}. Add a feature to it, or merge it with another \
                 block.",
                if distinct.is_empty() {
                    "none".to_string()
                } else {
                    format!("one, {}", quoted(&distinct))
                }
            ));
        }
        for c in distinct {
            match owner.iter_mut().find(|(f, _)| *f == c) {
                Some((_, blocks)) => blocks.push(name),
                None => owner.push((c, vec![name])),
            }
        }
    }
    for (c, blocks) in &owner {
        if blocks.len() > 1 {
            no.refuse(format!(
                "deco: feature {c:?} is in blocks {}, but each feature belongs to one block. \
                 Remove it from all but one.",
                quoted(blocks)
            ));
        }
    }
    let missing: Vec<&String> = features
        .iter()
        .filter(|f| !owner.iter().any(|(c, _)| c == f))
        .collect();
    if !missing.is_empty() {
        no.refuse(format!(
            "deco: every feature must be in exactly one block, but {} {} in none. Add {} to a \
             block, or remove {} from features.",
            quoted(&missing),
            if missing.len() == 1 { "is" } else { "are" },
            if missing.len() == 1 { "it" } else { "each" },
            if missing.len() == 1 { "it" } else { "them" },
        ));
    }
    no.finish()
}

/// The block names of a `deco` spec, in emission order; empty when it has
/// none, which is the unblocked model.
pub fn deco_block_names(spec: &Spec) -> Vec<String> {
    match &spec.model {
        ModelKind::Deco {
            blocks: Some(named),
            ..
        } => named.iter().map(|(n, _)| n.clone()).collect(),
        _ => Vec::new(),
    }
}

/// A `huber` spec's model: `ewridge`'s sums per target, each row at its Huber weight.
pub fn huber_model(spec: &Spec, decay: Decay) -> Result<AnyModel, String> {
    let ModelKind::Huber {
        huber_delta,
        huber_scale,
        huber_scale_half_life,
        ridge: _,
        ridge_factor: _,
        standardize,
        solve_every,
        max_rows_between_solves,
        feature_sets: _,
        ridge_scale: _,
        emit_huber_scale,
        huber_refit_rows,
        huber_refit_span,
        max_state_bytes: _,
        refit_budget: _,
        norm,
    } = &spec.model
    else {
        return Err(not_a(spec, "huber_model", "huber"));
    };
    let norm = match norm.as_deref() {
        None => rheon_core::HuberNorm::Huber,
        Some(w) => rheon_core::HuberNorm::from_word(w).ok_or_else(|| {
            format!(
                "huber: {}",
                crate::words_refusal(
                    "norm",
                    &["huber", "tukey", "andrews", "hampel", "ramsay"],
                    w
                )
            )
        })?,
    };
    one_refit(
        spec,
        "huber_refit_rows",
        *huber_refit_rows,
        "huber_refit_span",
        huber_refit_span.as_ref(),
    )?;
    let (ridges, ridge_relative) = spec.resolved_ridge();
    let cfg = RobustCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        // Each norm's standard 95%-efficiency default constant (Huber 1.345,
        // Tukey 4.685, Andrews 1.339, Hampel 2.0, Ramsay 0.3).
        loss: RobustLoss::Huber {
            delta: huber_delta.map_or(norm.default_delta(), |n| n.0),
        },
        ridge: ridges[0],
        standardize: *standardize,
        min_weight: spec.min_periods_or_default(),
        solve_every: solve_every
            .as_ref()
            .map_or_else(|| spec.solve_every_default(decay), solve_every_of),
        max_rows_between_solves: max_rows_between_solves.unwrap_or(u32::MAX),
        solve_share: spec.solve_share_default(solve_every.as_ref(), decay),
        quantile_eps: 1e-3,
        huber_scale: huber_scale_of(huber_scale.as_deref()),
        huber_scale_decay: huber_scale_half_life
            .as_ref()
            .map(|h| Decay::Halflife(h.value())),
        feature_sets: huber_feature_sets(spec),
        ridge_scale: huber_ridge_scale_sum(spec),
        emit_scale: *emit_huber_scale,
        // On by default, but under the sum-scale prior, which the refit
        // does not hold, and an infinite cut, least squares, with no
        // outliers to refit for (`RobustCfg::refit_rows`): there it is off
        // unless asked for, and asked for it is refused.
        refit_rows: huber_refit_rows.unwrap_or(
            if huber_refit_span.is_some()
                || huber_ridge_scale_sum(spec)
                || huber_delta.is_some_and(|d| d.0.is_infinite())
            {
                0
            } else {
                default_refit_rows(
                    spec,
                    huber_scale_of(huber_scale.as_deref()) == HuberScale::Mad,
                )
            },
        ),
        // Each MAD sketch in units of its first residual, so the scale
        // moves with a rescaled target to rounding; a state written
        // without it loads with it off.
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: huber_refit_span.as_ref().map(Span::value),
        max_state_bytes: spec.model_state_cap(),
        norm,
    };
    let mut m = Robust::new(cfg)?;
    if ridge_relative {
        m.set_ridge_relative(true)?;
    }
    if spec.min_weight.is_none() {
        m.set_min_weight_kish(true);
    }
    // No count given: the refit is tried at each doubling, its count the
    // room (`adaptive_refit_rows`).
    if huber_refit_rows.is_none() && !spec.refit_fixed() {
        m.adapt_refit();
    }
    // Each target's own threshold, for its own first solve (S9b).
    m.set_target_min_weight(spec.min_periods_per_target())?;
    Ok(AnyModel::Robust(Box::new(m)))
}

/// Whether a `huber`, `quantile` or `sgd(loss = "huber")` spec's default
/// refit has room to run ([`adaptive_refit_rows`] above 0): what the
/// bank's notice of a refit off by its default reads.
pub(crate) fn default_refit_has_room(spec: &Spec) -> bool {
    let mad = match &spec.model {
        ModelKind::Huber { huber_scale, .. } | ModelKind::Sgd { huber_scale, .. } => {
            huber_scale_of(huber_scale.as_deref()) == HuberScale::Mad
        }
        _ => true,
    };
    default_refit_rows(spec, mad) > 0
}

/// The count a refit of the first rows that names none runs to: the room
/// ([`adaptive_refit_rows`]), or the fixed count
/// ([`rheon_core::released_refit_rows`]) for a spec that keeps a saved
/// bank's (its `refit_rule` pin) and for `quantile` ([`refit_fixed_by_kind`]).
fn default_refit_rows(spec: &Spec, mad: bool) -> u32 {
    if spec.refit_fixed() || refit_fixed_by_kind(spec) {
        rheon_core::released_refit_rows(spec.k())
    } else {
        adaptive_refit_rows(spec, mad)
    }
}

/// Whether a spec's kind keeps the fixed count of the first rows' refit
/// whatever its pin: `quantile`. An adaptive try is handed to the stream
/// and may be the one that commits, so where the passes stop inside their
/// tolerance stays in the stream for good. On the few rows of an early
/// try the smoothed check loss's fit stops at a different pass at another
/// level of the target, and one try stops on its line search's floor at one
/// level and by its convergence rule at another: a level added to the
/// target moved the fit by hundreds to thousands of units in the last place
/// of the level, where the fixed count's single refit of its rows moves it
/// by a few (PLAN 751 (d)).
fn refit_fixed_by_kind(spec: &Spec) -> bool {
    matches!(spec.model, ModelKind::Quantile { .. })
}

/// The count a refit of the first rows that names none runs to: the rows
/// `max_state_bytes` (256 KiB a group by default) holds a target, where they
/// are at least two a coefficient, else 0, off
/// ([`rheon_core::default_adaptive_refit`]). It is tried before, at each
/// doubling from `max(2k, 16)` rows, and handed over at the first try its
/// rows settle (`adapt_refit`). `mad`: the buffer keeps each row's `|e|`.
fn adaptive_refit_rows(spec: &Spec, mad: bool) -> u32 {
    let cap = spec
        .model_state_cap()
        .unwrap_or(rheon_core::DEFAULT_STATE_BYTES);
    if rheon_core::default_adaptive_refit(spec.k(), spec.m(), spec.fit_intercept, mad, cap) {
        rheon_core::adaptive_refit_cap_rows(spec.k(), spec.m(), mad, cap)
    } else {
        0
    }
}

/// A `huber` spec's feature sets as the model takes them: each set's
/// columns as positions in the spec's features, which `Spec::validate` has
/// held to name them; none without sets.
fn huber_feature_sets(spec: &Spec) -> Vec<(String, Vec<usize>)> {
    let ModelKind::Huber {
        feature_sets: Some(sets),
        ..
    } = &spec.model
    else {
        return Vec::new();
    };
    sets.iter()
        .map(|(name, cols)| {
            let idx = cols
                .iter()
                .filter_map(|c| spec.features.iter().position(|f| f == c))
                .collect();
            (name.clone(), idx)
        })
        .collect()
}

/// Whether a `huber` spec asks for RLS's sum-scale prior.
pub(crate) fn huber_ridge_scale_sum(spec: &Spec) -> bool {
    matches!(
        spec.model,
        ModelKind::Huber {
            ridge_scale: crate::spec::RidgeScale::Sum,
            ..
        }
    )
}

/// A `quantile` spec's model.
pub fn quantile_model(spec: &Spec, decay: Decay) -> Result<AnyModel, String> {
    let ModelKind::Quantile {
        quantile,
        ridge: _,
        ridge_factor: _,
        standardize,
        solve_every,
        max_rows_between_solves,
        quantile_eps,
        quantile_refit_rows,
        quantile_refit_span,
        max_state_bytes: _,
        refit_budget: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "quantile_model", "quantile"));
    };
    one_refit(
        spec,
        "quantile_refit_rows",
        *quantile_refit_rows,
        "quantile_refit_span",
        quantile_refit_span.as_ref(),
    )?;
    let (ridges, ridge_relative) = spec.resolved_ridge();
    let cfg = RobustCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        loss: RobustLoss::Quantile { tau: *quantile },
        ridge: ridges[0],
        standardize: *standardize,
        min_weight: spec.min_periods_or_default(),
        solve_every: solve_every
            .as_ref()
            .map_or_else(|| spec.solve_every_default(decay), solve_every_of),
        max_rows_between_solves: max_rows_between_solves.unwrap_or(u32::MAX),
        solve_share: spec.solve_share_default(solve_every.as_ref(), decay),
        quantile_eps: quantile_eps.unwrap_or(rheon_core::QUANTILE_EPS_FLOOR),
        // The band is drawn in the residuals' MAD, on the model's clock:
        // the RMS let the wild rows widen the band drawn to bound their
        // pull (task 278, D-Q).
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        // On by default, at `huber`'s count: the rows the warm-up took as
        // least squares and the first bands held refit to the converged
        // fit, once (task 278, D-Q2).
        refit_rows: quantile_refit_rows.unwrap_or_else(|| {
            if quantile_refit_span.is_some() {
                0
            } else {
                default_refit_rows(spec, true)
            }
        }),
        // No sketch under the RMS band; anchored once a sketch is kept.
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: quantile_refit_span.as_ref().map(Span::value),
        max_state_bytes: spec.model_state_cap(),
        norm: rheon_core::HuberNorm::Huber,
    };
    let mut m = Robust::new(cfg)?;
    if ridge_relative {
        m.set_ridge_relative(true)?;
    }
    if spec.min_weight.is_none() {
        m.set_min_weight_kish(true);
    }
    // Each target's own threshold, for its own first solve (S9b).
    m.set_target_min_weight(spec.min_periods_per_target())?;
    Ok(AnyModel::Robust(Box::new(m)))
}

/// An `sgd` spec's model, its loss and schedule read from their words.
pub fn sgd_model(spec: &Spec, decay: Decay) -> Result<AnyModel, String> {
    let ModelKind::Sgd {
        loss,
        huber_delta,
        huber_scale,
        huber_scale_half_life,
        huber_refit_rows,
        huber_refit_span,
        max_state_bytes: _,
        refit_budget: _,
        quantile,
        eps,
        learning_rate: _,
        schedule: _,
        power: _,
        l2,
        clip_gradient,
        standardize,
        coef_min,
        coef_max,
        strict_binary,
        coef_sum,
        l1,
        average,
        invariant,
        start_outlier_threshold: _,
        eps_outlier_threshold: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "sgd_model", "sgd"));
    };
    one_refit(
        spec,
        "huber_refit_rows",
        *huber_refit_rows,
        "huber_refit_span",
        huber_refit_span.as_ref(),
    )?;
    // Both words at once: neither check reads the other.
    let mut no = rheon_core::Refusals::new();
    let loss: Result<SgdLoss, String> = (|| {
        Ok(match loss.as_deref().unwrap_or("squared") {
            "squared" => SgdLoss::Squared,
            // In units of the target's residual std, `huber`'s constant
            // under `huber`'s name (task 195, U1 and U3).
            "huber" => SgdLoss::Huber {
                delta: huber_delta.map_or(1.345, |n| n.0),
            },
            "quantile" => SgdLoss::Quantile {
                tau: quantile.ok_or(
                    "sgd: loss=\"quantile\" needs quantile, the level to fit, but it is not set. \
                 Set quantile to a level above 0 and below 1, such as 0.5 for the median.",
                )?,
            },
            // 1% of the target's own spread (task 203), kept by task
            // 207's sweep, which measured it against the residual's
            // spread capped by the target's.
            "epsilon_insensitive" => SgdLoss::EpsilonInsensitive {
                eps: eps.unwrap_or(0.01),
            },
            "poisson" => SgdLoss::Poisson,
            "logistic" => SgdLoss::Logistic,
            other => {
                return Err(format!(
                    "sgd: {}",
                    crate::words_refusal(
                        "loss",
                        &[
                            "squared",
                            "huber",
                            "quantile",
                            "epsilon_insensitive",
                            "poisson",
                            "logistic"
                        ],
                        other
                    )
                ));
            }
        })
    })();
    let sched = match spec.sgd_schedule_or_default().unwrap_or("constant") {
        "constant" => Ok(LearningRate::Constant),
        "inv_scaling" => Ok(LearningRate::InvScaling {
            power: spec.sgd_power_or_default(),
        }),
        "adagrad" => Ok(LearningRate::AdaGrad),
        "optimal" => Ok(LearningRate::Optimal),
        other => Err(format!(
            "sgd: {}",
            crate::words_refusal(
                "schedule",
                &["constant", "inv_scaling", "adagrad", "optimal"],
                other
            )
        )),
    };
    let loss = no.value(loss);
    let sched = no.value(sched);
    no.finish()?;
    let (Some(loss), Some(sched)) = (loss, sched) else {
        unreachable!("a refused word is in the refusal just returned");
    };
    let cfg = SgdCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay,
        loss,
        learning_rate: spec.sgd_learning_rate_or_default(),
        schedule: sched,
        l2: l2.unwrap_or(0.0),
        min_weight: spec.min_periods_or_default(),
        // Finite by default: see SgdCfg::clip_gradient.
        clip_gradient: clip_gradient.map_or(1e3, |n| n.0),
        standardize: *standardize,
        constraint: constraint(spec.k(), coef_min, coef_max, *coef_sum),
        strict_binary: *strict_binary,
        // `huber`'s scale under the Huber loss; every other loss
        // reads none, and the spec refuses one beside it.
        huber_scale: if matches!(loss, SgdLoss::Huber { .. }) {
            huber_scale_of(huber_scale.as_deref())
        } else {
            HuberScale::Rms
        },
        huber_scale_decay: huber_scale_half_life
            .as_ref()
            .filter(|_| matches!(loss, SgdLoss::Huber { .. }))
            .map(|h| Decay::Halflife(h.value())),
        // `huber`'s refit under the Huber loss, on by default; every other
        // loss has none, and the spec refuses one beside it.
        // Off under an infinite cut, the squared loss, with no outliers to
        // refit for.
        refit_rows: match loss {
            SgdLoss::Huber { delta } if delta.is_finite() => {
                huber_refit_rows.unwrap_or_else(|| {
                    if huber_refit_span.is_some() {
                        0
                    } else {
                        default_refit_rows(
                            spec,
                            huber_scale_of(huber_scale.as_deref()) == HuberScale::Mad,
                        )
                    }
                })
            }
            SgdLoss::Huber { .. } => huber_refit_rows.unwrap_or(0),
            _ => 0,
        },
        min_weight_holds_learning: false,
        // The target's own units and the rate's cap (task 278: D1, D2, D-S;
        // review 584, M6-1), always on from a spec; a state written before
        // them loads with them off.
        target_spread: true,
        // `huber`'s anchored MAD sketch under the Huber loss.
        mad_anchor: true,
        refit_clock: huber_refit_span.as_ref().map(Span::value),
        // The resolver's: the Huber refit's alone, never a cap given for a
        // diagnostic (review 584, P3-4).
        max_state_bytes: spec.model_state_cap(),
        l1: l1.unwrap_or(0.0),
        average: *average,
        invariant: *invariant,
        start_outlier_threshold: spec.start_outlier_threshold_or_default(),
        eps_outlier_threshold: spec.eps_outlier_threshold_or_default(),
    };
    let mut m = Sgd::new(cfg)?;
    if huber_refit_rows.is_none() && !spec.refit_fixed() {
        m.adapt_refit();
    }
    Ok(AnyModel::Sgd(Box::new(m)))
}

/// The floor a model is read at on a row its `min_weight` may withhold
/// ([`Persisted::ungated_spread`]): the floor the model keeps with no
/// `min_weight` given. That is 0 for every model but `ewridge`, whose own
/// floor is then a row per unknown (`build_bare`): below it its system has
/// fewer rows than unknowns, and the spec with no `min_weight` reports
/// nothing there, the noise gate being its readiness gate. An explicit
/// `min_weight` below that lowers the model's own floor, so the read is at
/// the lower of the two, and a `min_weight` above a row per unknown
/// withholds what the spec without one reports and nothing else. The floor
/// counts weight, as the model's does. `ewridge` runs no solve its weight
/// share `s` brings due -- `solve_share`, or `ln 2 / 50` in the default
/// schedule and an explicit cadence's first period -- while its weight is
/// below `(1 - s)(1 - 2⁻¹⁶)` of the least of this floor and its targets'
/// own, and runs every one for `s > 1/2` (`rheon_core`'s
/// `ewridge/unread.rs`; tasks 311 and 313): this read is one reason a row
/// per unknown -- `k + 1`, `k` without an intercept -- is in it.
///
/// Under the bound warm-up ([`Persisted::bound_warmup`]) the model's own
/// floor is its first solve's, Kish's size, and no weight: 0. So it is under
/// a hierarchical prior, and under a window, where the identification rule
/// judges each row in place of a weight; neither runs under bounds.
pub(crate) fn read_floor(spec: &Spec, min_weight: &[f64], bound_warmup: bool) -> f64 {
    match &spec.model {
        ModelKind::EwRidge { .. } if bound_warmup => 0.0,
        ModelKind::EwRidge {
            prior_weight,
            window_size,
            ..
        } => {
            let no_floor = prior_weight.is_some() || window_size.is_some();
            let own = if no_floor && !spec.ewridge_has_bounds() {
                0.0
            } else {
                (spec.k() + usize::from(spec.fit_intercept)) as f64
            };
            min_weight.iter().copied().fold(own, f64::min)
        }
        _ => 0.0,
    }
}

/// The words a `glm`'s `family` takes, the default first.
pub const GLM_FAMILIES: [&str; 6] = [
    "poisson",
    "gamma",
    "binomial",
    "tweedie",
    "negative_binomial",
    "inverse_gaussian",
];

/// The words a `glm`'s `link` takes.
pub const GLM_LINKS: [&str; 8] = [
    "log", "logit", "probit", "cloglog", "inverse", "power", "identity", "sqrt",
];

/// The words a `glm`'s `se_gate` takes, the default first.
pub const GLM_SE_GATES: [&str; 2] = ["link", "probability"];

/// A `glm` spec's configuration, its decay `Lam(1)` for the caller to set:
/// the family and link read from their words, with no refit given the
/// adaptive refit where the cap holds room for it
/// ([`rheon_core::default_glm_adaptive_refit`]), and the step cap's default
/// from the refit ([`rheon_core::default_glm_max_step`]).
/// A `glm` spec's family as written, the Poisson where none is.
fn family_word(spec: &Spec) -> &str {
    match &spec.model {
        ModelKind::Glm { family, .. } => family.as_deref().unwrap_or("poisson"),
        _ => "",
    }
}

pub fn glm_cfg(spec: &Spec) -> Result<rheon_core::GlmCfg, String> {
    use rheon_core::{GlmFamily, GlmLink, GlmSeGate};
    let ModelKind::Glm {
        family,
        link,
        var_power,
        alpha,
        ridge,
        refit_rows,
        refit_span,
        max_state_bytes: _,
        max_step,
        refit_budget,
        standardize,
        solve_every,
        max_rows_between_solves,
        dispersion_confidence,
        max_se,
        emit_se_eta,
        se_gate,
        offset,
        exposure,
        ..
    } = &spec.model
    else {
        return Err(not_a(spec, "glm_cfg", "glm"));
    };
    let words = |param: &str, words: &[&str], got: &str| {
        crate::spec::spec_words_refusal(&spec.name, param, words, got)
    };
    let family = match family.as_deref().unwrap_or("poisson") {
        "poisson" => GlmFamily::Poisson,
        "gamma" => GlmFamily::Gamma,
        "binomial" => GlmFamily::Binomial,
        // The inverse Gaussian is the Tweedie family at power 3: `V(μ) =
        // μ³`, and the same unit deviance, `(y − μ)²/(y μ²)`.
        "tweedie" | "inverse_gaussian" => GlmFamily::Tweedie,
        "negative_binomial" => GlmFamily::NegativeBinomial,
        other => return Err(words("family", &GLM_FAMILIES, other)),
    };
    let inverse_gaussian = family_word(spec) == "inverse_gaussian";
    let link = match link.as_deref() {
        None => family.default_link(),
        Some("log") => GlmLink::Log,
        Some("logit") => GlmLink::Logit,
        Some("probit") => GlmLink::Probit,
        Some("cloglog") => GlmLink::CLogLog,
        Some("inverse") => GlmLink::Inverse,
        Some("power") => GlmLink::Power,
        Some("identity") => GlmLink::Identity,
        Some("sqrt") => GlmLink::Sqrt,
        Some(other) => return Err(words("link", &GLM_LINKS, other)),
    };
    let se_gate = match se_gate.as_deref() {
        None | Some("link") => GlmSeGate::Link,
        Some("probability") => GlmSeGate::Probability,
        Some(other) => return Err(words("se_gate", &GLM_SE_GATES, other)),
    };
    one_refit(
        spec,
        "refit_rows",
        *refit_rows,
        "refit_span",
        refit_span.as_ref(),
    )?;
    let eff_cap = spec.model_state_cap();
    let cap = eff_cap.unwrap_or(rheon_core::GLM_GROUP_REFIT_CAP as u64);
    let adaptive_refit = refit_rows.is_none()
        && refit_span.is_none()
        && rheon_core::default_glm_adaptive_refit_with(
            spec.k(),
            spec.row_width() - spec.k(),
            spec.m(),
            spec.fit_intercept,
            cap,
        );
    let refit_rows = refit_rows.unwrap_or(0);
    budget_of_a_refit(
        spec,
        *refit_budget,
        refit_rows,
        refit_span.as_ref().map(Span::value),
        adaptive_refit,
    )?;
    let has_refit = refit_rows > 0 || refit_span.is_some() || adaptive_refit;
    Ok(rheon_core::GlmCfg {
        n_features: spec.k(),
        n_targets: spec.m(),
        fit_intercept: spec.fit_intercept,
        decay: Decay::Lam(1.0),
        family,
        link,
        // The negative binomial's `α` in the family's one parameter's slot.
        var_power: match family {
            GlmFamily::NegativeBinomial => alpha.unwrap_or(f64::NAN),
            _ if inverse_gaussian => 3.0,
            _ => var_power.unwrap_or(1.5),
        },
        ridge: ridge.unwrap_or(1.0),
        min_weight: spec.min_periods_or_default(),
        refit_rows,
        refit_clock: refit_span.as_ref().map(Span::value),
        max_state_bytes: eff_cap,
        max_step: max_step.map_or_else(
            || rheon_core::default_glm_max_step(u32::from(has_refit)),
            |n| n.0,
        ),
        adaptive_refit,
        standardize: *standardize,
        solve_every: solve_every.as_ref().map(solve_every_of),
        max_rows_between_solves: *max_rows_between_solves,
        dispersion_confidence: dispersion_confidence
            .unwrap_or(rheon_core::DEFAULT_GLM_DISPERSION_CONFIDENCE),
        max_se: max_se.map_or(rheon_core::DEFAULT_GLM_MAX_SE, |n| n.0),
        emit_se_eta: *emit_se_eta,
        se_gate,
        offset: offset.is_some(),
        exposure: exposure.is_some(),
    })
}

/// A `pca` spec's [`rheon_core::StreamPcaCfg`]: the features its columns,
/// two components unless the spec gives a count (one for one feature),
/// the incremental SVD unless it names a method. Every value is the model's
/// own to check.
pub fn pca_cfg(spec: &Spec, decay: Decay) -> Result<rheon_core::StreamPcaCfg, String> {
    use rheon_core::PcaMethod;
    let ModelKind::Pca {
        n_components,
        method,
        learning_rate,
        max_state_bytes: _,
    } = &spec.model
    else {
        return Err(not_a(spec, "pca_cfg", "pca"));
    };
    let method = match method.as_deref().unwrap_or("svd") {
        "svd" => PcaMethod::Svd,
        "ccipca" => PcaMethod::Ccipca,
        "oja" => PcaMethod::Oja,
        other => {
            return Err(format!(
                "pca: method must be \"svd\", \"ccipca\" or \"oja\", but it is {other:?}. \
                 Use one of those words."
            ));
        }
    };
    Ok(rheon_core::StreamPcaCfg {
        n_features: spec.k(),
        n_components: n_components.unwrap_or(spec.k().min(2)),
        method,
        decay,
        min_weight: spec.min_periods_or_default(),
        learning_rate: *learning_rate,
        max_state_bytes: spec.model_state_cap(),
    })
}

/// A `gmm` spec's [`rheon_core::GmmCfg`]: the features its columns, each
/// setting scikit-learn's default where the spec leaves it out. Every value
/// is the model's own to check.
pub fn gmm_cfg(spec: &Spec, decay: Decay) -> Result<rheon_core::GmmCfg, String> {
    use rheon_core::GmmCovariance;
    let ModelKind::Gmm(g) = &spec.model else {
        return Err(not_a(spec, "gmm_cfg", "gmm"));
    };
    let covariance = match g.covariance_type.as_deref().unwrap_or("full") {
        "full" => GmmCovariance::Full,
        "diag" => GmmCovariance::Diag,
        "spherical" => GmmCovariance::Spherical,
        "tied" => GmmCovariance::Tied,
        other => {
            return Err(format!(
                "gmm: covariance_type must be \"full\", \"diag\", \"spherical\" or \"tied\", \
                 but it is {other:?}. Use one of those words."
            ));
        }
    };
    let mut cfg = rheon_core::GmmCfg::new(spec.k(), g.n_components, covariance);
    cfg.reg_covar = match g
        .reg_covar
        .or_else(|| spec.pins().and_then(|p| p.reg_covar))
    {
        None | Some(crate::spec::RegCovar::Scale) => rheon_core::GmmRegCovar::Scale,
        Some(crate::spec::RegCovar::Absolute(n)) => rheon_core::GmmRegCovar::Absolute(n.0),
    };
    cfg.delta_bic = g.delta_bic.unwrap_or(cfg.delta_bic);
    cfg.n_init = g.n_init.unwrap_or(cfg.n_init);
    cfg.seed = g.seed.unwrap_or(cfg.seed);
    cfg.max_iter = g.max_iter.map_or(cfg.max_iter, |v| v as usize);
    cfg.tol = g.tol.unwrap_or(cfg.tol);
    cfg.max_state_bytes = spec.model_state_cap().unwrap_or(cfg.max_state_bytes);
    cfg.decay = decay;
    cfg.min_weight = spec.min_periods_or_default();
    Ok(cfg)
}

/// A `dist_fit` spec's [`rheon_core::DistFitCfg`] at one decay: one fit a
/// target, the normal family unless the spec names another (Student's t,
/// Hansen's skewed t, the GED, Johnson's SU, the normal inverse Gaussian,
/// lognormal, gamma or Weibull). The levels, `floc`, `resolution` and
/// `min_weight` are the model's own to check.
pub fn dist_fit_cfg(spec: &Spec, decay: Decay) -> Result<rheon_core::DistFitCfg, String> {
    let ModelKind::DistFit {
        family,
        quantiles,
        es_levels,
        floc,
        resolution,
    } = &spec.model
    else {
        return Err(not_a(spec, "dist_fit_cfg", "dist_fit"));
    };
    let name = family.as_deref().unwrap_or("normal");
    let Some(family) = rheon_core::DistFamily::from_name(name) else {
        return Err(format!(
            "dist_fit: family must be \"normal\", \"t\", \"skewt\", \"ged\", \"johnsonsu\", \
             \"nig\", \"lognormal\", \"gamma\" or \"weibull\", but it is {name:?}. Use one of \
             those words."
        ));
    };
    let cfg = rheon_core::DistFitCfg {
        n_targets: spec.m(),
        family,
        decay,
        min_weight: spec.min_periods_or_default(),
        quantiles: quantiles.clone().unwrap_or_default(),
        es_levels: es_levels.clone().unwrap_or_default(),
        floc: *floc,
        // The model's share of the group's cap, as every model reads it
        // (review 2026-12-05, IMP-06: each half-life of a grid read the
        // whole cap beside the held rows).
        max_state_bytes: spec.model_state_cap(),
        resolution: *resolution,
    };
    cfg.validate()?;
    Ok(cfg)
}

#[cfg(test)]
mod refit_tests {
    //! The refit's default (docs/PLAN.md tasks 277 and 751): adaptive, its
    //! room the rows `max_state_bytes` holds, for `huber`, `quantile` and
    //! `sgd(loss = "huber")`, off where the refit does not apply -- the
    //! sum-scale prior, an infinite cut, another loss -- and as given where
    //! given, refused there.
    use super::*;

    fn spec(model: &str) -> Spec {
        let text = format!(
            "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x\"]\nhalf_life = 10.0\n[model]\n{model}\n"
        );
        toml::from_str(&text).unwrap_or_else(|e| panic!("did not parse: {e}\n{text}"))
    }

    fn huber(model: &str) -> Result<u32, String> {
        match huber_model(
            &spec(&format!("type = \"huber\"\n{model}")),
            Decay::Halflife(10.0),
        )? {
            AnyModel::Robust(m) => Ok(m.cfg().refit_rows),
            _ => unreachable!(),
        }
    }

    fn sgd(model: &str) -> Result<u32, String> {
        match sgd_model(
            &spec(&format!("type = \"sgd\"\n{model}")),
            Decay::Halflife(10.0),
        )? {
            AnyModel::Sgd(m) => Ok(m.cfg().refit_rows),
            _ => unreachable!(),
        }
    }

    #[test]
    fn the_refit_is_on_by_default_where_it_applies() {
        // The room at one feature, one target and the MAD's bytes a row:
        // 256 KiB over `(1 + 4 + 6 + 16) · 8` bytes (`(1 + 4 + 16) · 8` without).
        let on = rheon_core::adaptive_refit_cap_rows(1, 1, true, rheon_core::DEFAULT_STATE_BYTES);
        assert_eq!(on, 1213);
        assert_eq!(huber(""), Ok(on));
        assert_eq!(huber("huber_scale = \"rms\""), Ok(1560));
        assert_eq!(huber("max_state_bytes = 4096"), Ok(18));
        // Under two rows a coefficient of room, the default is off.
        assert_eq!(huber("max_state_bytes = 512"), Ok(0));
        assert_eq!(huber("huber_refit_rows = 7"), Ok(7));
        assert_eq!(huber("huber_refit_rows = 0"), Ok(0));
        assert_eq!(huber("ridge_scale = \"sum\""), Ok(0));
        assert_eq!(huber("huber_delta = inf"), Ok(0));
        assert!(huber("ridge_scale = \"sum\"\nhuber_refit_rows = 7").is_err());
        assert!(huber("huber_delta = inf\nhuber_refit_rows = 7").is_err());
        assert_eq!(sgd("loss = \"huber\""), Ok(on));
        assert_eq!(sgd("loss = \"huber\"\nhuber_refit_rows = 7"), Ok(7));
        assert_eq!(sgd("loss = \"huber\"\nhuber_delta = inf"), Ok(0));
        assert!(sgd("loss = \"huber\"\nhuber_delta = inf\nhuber_refit_rows = 7").is_err());
        assert_eq!(sgd(""), Ok(0));
        assert_eq!(sgd("loss = \"quantile\"\nquantile = 0.5"), Ok(0));
        // `quantile`'s (task 278, D-Q2): its fixed count, `max(500, 10k)`
        // (task 751 (d)), as given where given, and refused inside the
        // warm-up's three rows a coefficient (6 here, with the intercept).
        assert_eq!(quantile(""), Ok(500));
        assert_eq!(quantile(""), Ok(rheon_core::released_refit_rows(1)));
        assert_eq!(quantile("quantile_refit_rows = 0"), Ok(0));
        assert_eq!(quantile("quantile_refit_rows = 6"), Ok(6));
        assert!(quantile("quantile_refit_rows = 5").is_err());
    }

    fn quantile(model: &str) -> Result<u32, String> {
        match quantile_model(
            &spec(&format!("type = \"quantile\"\nquantile = 0.5\n{model}")),
            Decay::Halflife(10.0),
        )? {
            AnyModel::Robust(m) => Ok(m.cfg().refit_rows),
            _ => unreachable!(),
        }
    }
}
