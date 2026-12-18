//! The noise gate a spec's own settings keep shut on every row: said once
//! per bank, at its first learning call, with the bank's other notices
//! about a spec's settings, before any row has been read. Split from
//! `stream.rs` to keep it under the repository's file-size cap.
//!
//! # The derivation
//!
//! Under the bound statistic (`error_inflation_form = "bound"`) the gate
//! reads `r = sqrt(1 + edf / (n - edf - 1))`, `n` Kish's size `(Σw)²/Σw²`
//! of the rows behind the fit, and withholds a row where `r >= max`
//! (`stream.rs`). So a row is predicted only where `edf / (n - edf - 1) <
//! max² - 1`, that is where
//!
//! ```text
//! n > edf + 1 + edf / (max² - 1)  =  1 + edf · max² / (max² - 1)
//! ```
//!
//! (`unmet::kish_needed`; at the default `max = √2`, `n > 2·edf + 1`). The
//! need rises with `edf`, which is at most `p`, the model's coefficients
//! (the intercept counted, each linear equality on the slopes taken away):
//! a ridge, or features that nearly copy one another, take it below `p`,
//! and nothing takes it above. So with `p` the need is the most the gate
//! can ask, and the warning says how far below `p` the edf would have to
//! fall: `edf < (n̄ - 1)(max² - 1)/max²` for a ceiling `n̄`.
//!
//! **Kish's ceiling on a row clock.** Without a clock column each learned
//! row is a clock unit (or more) after the last, so the rows' ages are
//! distinct whole numbers and, with no weight column, row `i`'s weight is
//! `λ^(age_i)`, `λ` the decay a row. Sort the rows youngest first: `w_j <=
//! λ^(j-i) w_i` for `j > i`, so `Σ_{j>i} w_j <= w_i λ/(1 - λ)` and
//!
//! ```text
//! (Σw)² = Σw² + 2 Σ_i w_i Σ_{j>i} w_j  <=  Σw² (1 + 2λ/(1 - λ))
//! ```
//!
//! that is `n <= (1 + λ)/(1 - λ)`, approached by an unbroken stream of rows
//! and never reached by a finite one. Under a hard window of `W` rows'
//! clock units the fit holds at most `ceil(W)` rows (`closed = "right"`, a
//! row exactly `W` old has left) or `floor(W) + 1` (`"both"`), and `n` is at
//! most the count of rows. So the ceiling is the smaller of the two, and a
//! spec whose ceiling is at or below the need can open the gate on no row
//! and no data. A weight column can undo the decay -- weights growing as
//! `λ^(-age)` make every row's weight equal -- so with one only the
//! window's count bounds `n`.
//!
//! **Where no ceiling is certain, nothing is said.** With a clock column
//! any number of rows can share a clock value, each at the same weight,
//! and `n` has no bound before the rows are read; the stream's own notice
//! says so at the rate it has seen once the decay has filled
//! (`unmet_floor`). Nor for `hawkes`, whose size weighs each event by its
//! mark; a dynamic prior (`prior_weight`), whose gate reads the in-sample
//! form; `session_shrink`, which mixes in a slower twin's moments; or
//! `evidence`, whose ridge is chosen from the data, so that taking the edf
//! below `p` is not a setting the reader made.
//!
//! **`rls` and `kalman` count their coefficients, not an edf.** Their bound
//! reads `p`, the intercept counted and `rls`'s equalities taken away,
//! whatever their prior, so the need is exact and no ridge lowers it.
//! `kalman`'s size ages by its filter's own retention, `tr(P)` before a
//! row's ageing over `tr(P)` after it, which under a scalar
//! `coef_half_life = h` and no reversion is `2^(-1/h)` a row: its ceiling
//! is `(1 + λ)/(1 − λ)` at that `λ`, whatever the spec's own decay, and
//! nothing is said under an explicit `q`, per-slot half-lives or a
//! reversion, whose retention moves with the data. Where the prior's cap
//! binds the retention is nearer 1 than the discount, so this ceiling is
//! the one the sums reach while the filter has learned enough to leave
//! the prior; a filter the cap holds at its prior learns nothing the bound
//! would serve.
//!
//! **The remedies' figures are those an unbroken stream of rows of weight
//! 1 reaches**: `n = (1 + λ)/(1 - λ) · (1 - λ^R)/(1 + λ^R)` over a window
//! of `R` rows (`tanh(aR/2)/tanh(a/2)` with `λ = e^(-a)`, which rises with
//! `λ` and with `R`), so each figure, passed, opens the gate for a fit of
//! `p` coefficients. Under a window the per-row rule
//! (`EwRidge::set_identify_limit`) can still withhold a row whose own
//! leverage is large; a remedy lifts only the shared ceiling.

use rheon_core::Decay;

use super::unmet::{kish_needed, solve_floor};
use super::unmet_floor::{decay_above, instance_name, max_label};
use crate::figures::{Round, three_figures};
use crate::spec::{ModelClosed, ModelKind, Spec, num_label};

/// The relative margin a size is read past the need by, far wider than the
/// few roundings in a Kish size or in `kish_needed` and far narrower than
/// any setting a reader would give.
const SLACK: f64 = 1e-9;

/// Where the warning sends its reader: the reference section on the gates.
const READY_LINK: &str =
    "https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready";

/// The noise gate's notices for a spec whose settings keep it shut on every
/// row, one per half-life of its grid that does, each without the `spec
/// "m": ` its caller puts in front. Empty where the gate is off, reads the
/// in-sample form, or has no ceiling that is certain before the rows
/// arrive (the module docs).
pub(crate) fn unreachable_gate_notices(spec: &Spec) -> Vec<String> {
    let max = spec.max_error_inflation_or_default();
    if !(spec.takes_inflation_form() && spec.inflation_form().is_bound() && max.is_finite())
        || spec.clock.is_some()
    {
        return Vec::new();
    }
    let memory = kalman_memory(spec);
    if matches!(spec.model, ModelKind::Kalman { .. }) && memory.is_none() {
        return Vec::new();
    }
    let Some(fewest) = fewest_coefficients(spec) else {
        return Vec::new();
    };
    let rows = window_rows(spec);
    // A weight column can make every row's weight equal (the module docs).
    if spec.weight.is_some() && rows.is_none() {
        return Vec::new();
    }
    let need = kish_needed(fewest.p, max);
    spec.decays()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(_, decay)| {
            let lam = if spec.weight.is_some() {
                1.0
            } else {
                decay_of(decay, memory).factor(1.0)
            };
            let ceiling = rows.unwrap_or(f64::INFINITY).min(geometric_kish(lam));
            // At the ceiling itself the gate's ratio is the limit and the
            // row withheld, but the sums behind `n` carry roundings that
            // could put it a hair over: a spec there is not said to be shut.
            (ceiling.is_finite() && ceiling < need * (1.0 - SLACK)).then(|| {
                let at = Shut {
                    spec,
                    decay,
                    memory,
                    lam,
                    rows,
                    max,
                    need,
                    ceiling,
                    fewest: &fewest,
                };
                at.notice()
            })
        })
        .collect()
}

/// `kalman`'s memory where its retention is certain before any row: a
/// scalar finite `coef_half_life` (or one shared by every slot), no `q` and
/// no reversion (the module docs).
fn kalman_memory(spec: &Spec) -> Option<f64> {
    let ModelKind::Kalman {
        coef_half_life: Some(h),
        q: None,
        revert_half_life,
        ..
    } = &spec.model
    else {
        return None;
    };
    let hs = h.to_vec();
    let first = *hs.first()?;
    let reverts = revert_half_life
        .as_ref()
        .is_some_and(|r| r.to_vec().iter().any(|v| v.is_finite()));
    (first.is_finite() && first > 0.0 && hs.iter().all(|&v| v == first) && !reverts)
        .then_some(first)
}

/// The decay the ceiling is read at: `kalman`'s memory where it has one,
/// the instance's otherwise.
fn decay_of(decay: Decay, memory: Option<f64>) -> Decay {
    memory.map_or(decay, Decay::Halflife)
}

/// The fewest coefficients a fit of the spec can carry -- the model's,
/// its smallest feature set's, or its lowest order's under `select` -- and
/// how to say what they are and how to have fewer.
struct Fewest {
    p: f64,
    what: String,
    cut: &'static str,
    /// Whether a larger `ridge` can take the fit's edf below `p`.
    ridge: bool,
    /// Whether the gate reads an edf, which a ridge or near copies take
    /// below `p`, rather than the count `p` itself (`rls`, `kalman`).
    edf: bool,
}

fn fewest_coefficients(spec: &Spec) -> Option<Fewest> {
    let intercept = usize::from(spec.fit_intercept);
    match &spec.model {
        ModelKind::EwRidge {
            feature_sets,
            constraints,
            coef_min,
            coef_max,
            coef_sum,
            prior_weight,
            session_shrink,
            evidence,
            ..
        } => {
            if prior_weight.is_some() || session_shrink.is_some() || *evidence {
                return None;
            }
            // A bounded fit's gate reads the unbounded fit's statistic,
            // which counts only the equalities (`readiness::ewridge_equalities`).
            let q = crate::spec::ewridge_equalities(
                spec.k(),
                constraints,
                coef_min,
                coef_max,
                *coef_sum,
            )
            .map_or(0, |c| c.matrix.len());
            let smallest = feature_sets
                .as_ref()
                .and_then(|sets| sets.iter().map(|(_, f)| f.len()).min());
            let p = intercept + smallest.unwrap_or(spec.k()).saturating_sub(q);
            let what = match smallest {
                Some(_) => format!("the {} of its smallest feature set", coefficients(p)),
                None => format!("the model's {}", coefficients(p)),
            };
            Some(Fewest {
                p: p as f64,
                what,
                cut: "fewer features",
                ridge: true,
                edf: true,
            })
        }
        ModelKind::Ar { select, .. } => Some(lagged(spec, select.is_some())),
        ModelKind::VectorAr(v) => Some(lagged(spec, v.select.is_some())),
        ModelKind::Rls { constraints, .. } => {
            let q = constraints.as_ref().map_or(0, |c| c.n_constraints());
            let p = (spec.k() + intercept).saturating_sub(q);
            Some(Fewest {
                p: p as f64,
                what: format!("the model's {}", coefficients(p)),
                cut: "fewer features",
                ridge: false,
                edf: false,
            })
        }
        ModelKind::Kalman { .. } => {
            let p = spec.k() + intercept;
            Some(Fewest {
                p: p as f64,
                what: format!("the model's {}", coefficients(p)),
                cut: "fewer features",
                ridge: false,
                edf: false,
            })
        }
        _ => None,
    }
}

/// `ar`'s and `vector_ar`'s: under `select` the lowest order is 0, no lag,
/// and its fit carries the features and the intercept alone. A ridge is
/// refused beside `select`.
fn lagged(spec: &Spec, select: bool) -> Fewest {
    let p = if select {
        spec.k() + usize::from(spec.fit_intercept)
    } else {
        spec.gate_params()
    };
    let what = if select {
        format!("the {} of its lowest order", coefficients(p))
    } else {
        format!("the model's {}", coefficients(p))
    };
    Fewest {
        p: p as f64,
        what,
        cut: "fewer lags or features",
        ridge: !select,
        edf: true,
    }
}

/// The most rows a hard window holds, on a row clock: every row less than
/// `window_size` old, or no older, under `closed = "both"`.
fn window_rows(spec: &Spec) -> Option<f64> {
    let w = spec.model.fit_window_size()?.value();
    Some(match spec.model.window_closed() {
        Some(ModelClosed::Both) => w.floor() + 1.0,
        _ => w.ceil(),
    })
}

/// `(1 + λ)/(1 - λ)`: Kish's size of an unbroken stream of rows a decay
/// `λ` apart, the most any rows on a row clock reach; infinite at `λ = 1`.
pub(super) fn geometric_kish(lam: f64) -> f64 {
    if lam < 1.0 {
        (1.0 + lam) / (1.0 - lam)
    } else {
        f64::INFINITY
    }
}

/// Kish's size of the newest `rows` of an unbroken stream at a decay `λ`
/// a row, each of weight 1: `tanh(a·rows/2)/tanh(a/2)` with `λ = e^(-a)`,
/// the whole stream's `(1 + λ)/(1 - λ)` without a window, `rows` at `λ =
/// 1`.
pub(super) fn stream_kish(lam: f64, rows: Option<f64>) -> f64 {
    match rows {
        None => geometric_kish(lam),
        Some(r) if lam >= 1.0 => r,
        Some(r) => {
            let a = -lam.ln();
            (a * r / 2.0).tanh() / (a / 2.0).tanh()
        }
    }
}

/// One instance whose ceiling is at or below what the gate needs.
struct Shut<'a> {
    spec: &'a Spec,
    decay: Decay,
    /// `kalman`'s `coef_half_life`, which sets its ceiling in place of
    /// `decay`.
    memory: Option<f64>,
    /// The decay a row the ceiling is read at: 1 under a weight column.
    lam: f64,
    rows: Option<f64>,
    max: f64,
    need: f64,
    ceiling: f64,
    fewest: &'a Fewest,
}

impl Shut<'_> {
    fn notice(&self) -> String {
        let (spec, max) = (self.spec, self.max);
        // What holds the ceiling: the window where its rows are fewer than
        // the decay's size, the decay otherwise.
        let by_window = self.rows.is_some_and(|r| r <= geometric_kish(self.lam));
        let held = if by_window {
            format!(
                "window_size {} keeps the rows' effective number (Kish's size) at or below {}",
                window_label(spec),
                num_label(self.ceiling)
            )
        } else {
            let label = match self.memory {
                Some(h) => format!("coef_half_life {}", num_label(h)),
                None => decay_label(self.decay),
            };
            format!(
                "{label} keeps the rows' effective number (Kish's size) below {}",
                three_figures(self.ceiling, Round::Up)
            )
        };
        let edf = (self.ceiling - 1.0) * (max * max - 1.0) / (max * max);
        let below = if self.fewest.edf {
            format!(
                " A ridge, or features that nearly copy one another, would meet it only by \
                 taking the fit's effective degrees of freedom below {}.",
                three_figures(edf, Round::Down)
            )
        } else {
            String::new()
        };
        let remedies = self.remedies().join_or();
        format!(
            "{}max_error_inflation = {} can never be met, so every prediction stays withheld: {held}, \
             and {} need more than {}.{below} {remedies}, as {READY_LINK} explains.",
            instance_name(spec, self.decay),
            max_label(spec, max),
            self.fewest.what,
            three_figures(self.need, Round::Up),
        )
    }

    /// Each setting that would open the gate for a fit of `p` coefficients,
    /// with the value that does where one does (the module docs).
    fn remedies(&self) -> Vec<String> {
        let (p, max) = (self.fewest.p, self.max);
        let reach = stream_kish(self.lam, self.rows);
        let mut out = Vec::new();
        let decay = decay_of(self.decay, self.memory);
        if let Some(h) = self.half_life_needed()
            && let Some(v) = decay_above(self.spec, decay, h)
        {
            let name = match (self.memory, decay) {
                (Some(_), _) => "coef_half_life",
                (None, Decay::Lam(_)) => "lam",
                (None, Decay::Halflife(_)) => "half_life",
            };
            out.push(format!("increase {name} above {v}"));
        }
        if let Some(r) = self.rows_needed() {
            out.push(format!("increase window_size to at least {}", num_label(r)));
        }
        // The largest whole count below `(n - 1)(max² - 1)/max²`, read
        // past the roundings that put a count exactly there a hair over.
        let most = ((reach - 1.0) * (max * max - 1.0) / (max * max) * (1.0 - SLACK)).ceil() - 1.0;
        if most >= 1.0 && most < p {
            out.push(format!(
                "use {} so the fit has at most {}",
                self.fewest.cut,
                coefficients(most as usize)
            ));
        }
        if self.fewest.ridge {
            out.push("increase ridge".into());
        }
        if reach > p + 1.0 {
            let ratio = (1.0 + p / (reach - p - 1.0)).sqrt();
            out.push(format!(
                "set max_error_inflation above {}",
                three_figures(ratio, Round::Up)
            ));
        }
        // The in-sample statistic, `sqrt(1 + edf/n)`, opens above `n =
        // edf/(max² - 1)`, once the weight has reached the floor of the
        // model's first fit.
        let weight = match (self.spec.weight.is_some(), self.rows) {
            (true, _) => f64::INFINITY,
            (false, rows) if self.lam < 1.0 => {
                (1.0 - self.lam.powf(rows.unwrap_or(f64::INFINITY))) / (1.0 - self.lam)
            }
            (false, rows) => rows.unwrap_or(f64::INFINITY),
        };
        // `kalman`'s per-row form reads each row's own variance.
        if self.memory.is_some()
            || (reach > p / (max * max - 1.0) && weight > solve_floor(self.spec))
        {
            let word = self.spec.inflation_form_words()[1];
            out.push(format!("set error_inflation_form to \"{word}\""));
        }
        out
    }

    /// The half-life a row above which a stream of rows reaches the need
    /// within the window: none where the window's rows alone fall short, or
    /// a weight column sets the ceiling.
    fn half_life_needed(&self) -> Option<f64> {
        if self.lam >= 1.0 {
            return None;
        }
        let need = self.need;
        match self.rows {
            None => Some(1.0 / -((need - 1.0) / (need + 1.0)).log2()),
            Some(r) if r <= need => None,
            Some(r) => {
                // `stream_kish` rises from 1 to `r` as `a` falls to 0: bisect
                // on `a` between the decay's own and 0.
                let (mut lo, mut hi) = (0.0, -self.lam.ln());
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if stream_kish((-mid).exp(), Some(r)) > need {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (lo > 0.0).then(|| std::f64::consts::LN_2 / lo)
            }
        }
    }

    /// The fewest rows a window holding them reaches the need with at the
    /// spec's decay: none without a window, or where the decay alone falls
    /// short.
    fn rows_needed(&self) -> Option<f64> {
        self.rows?;
        // Past the need by more than its roundings: 23 rows of weight 1
        // read 22.999999999999996 needed at √2, and meet the limit exactly.
        let need = self.need * (1.0 + SLACK);
        let mut r = if self.lam >= 1.0 {
            need.floor() + 1.0
        } else {
            let whole = geometric_kish(self.lam);
            if whole <= need {
                return None;
            }
            let s = need / whole;
            (((1.0 - s) / (1.0 + s)).ln() / self.lam.ln()).floor() + 1.0
        };
        // The closed form's rounding, checked on the figure it gives.
        while stream_kish(self.lam, Some(r)) <= need {
            r += 1.0;
        }
        Some(r)
    }
}

/// A count of coefficients, in words: `1 coefficient`, `11 coefficients`.
fn coefficients(n: usize) -> String {
    if n == 1 {
        "1 coefficient".into()
    } else {
        format!("{n} coefficients")
    }
}

/// `window_size` as the spec wrote it.
fn window_label(spec: &Spec) -> String {
    spec.model
        .fit_window_size()
        .map_or_else(String::new, |w| num_label(w.value()))
}

/// The decay as the spec wrote it: `half_life 20`, or `lam 0.95`.
fn decay_label(decay: Decay) -> String {
    match decay {
        Decay::Halflife(h) => format!("half_life {}", num_label(h)),
        Decay::Lam(l) => format!("lam {}", num_label(l)),
    }
}

/// A list of remedies as one sentence's opening: the first capitalized,
/// the last after "or".
trait JoinOr {
    fn join_or(self) -> String;
}

impl JoinOr for Vec<String> {
    fn join_or(mut self) -> String {
        if let Some(first) = self.first_mut() {
            let mut c = first.chars();
            if let Some(h) = c.next() {
                *first = h.to_uppercase().chain(c).collect();
            }
        }
        match self.len() {
            0 => String::new(),
            1 => self.pop().unwrap_or_default(),
            2 => self.join(" or "),
            _ => {
                let last = self.pop().unwrap_or_default();
                format!("{}, or {last}", self.join(", "))
            }
        }
    }
}
