//! The readiness warnings that a floor on the weight has not been met
//! (WRITING §11): `min_weight`'s, and the noise gate's where the model has
//! not fit at all, its weight below the floor its first fit needs. Split
//! from `stream.rs` to keep it under the repository's file-size cap.

use rheon_core::Decay;

use super::{
    Notified, Unmet, half_life_need, half_life_of, projected_figure, settled_weight, solve_floor,
};
use crate::spec::{ModelKind, Spec};

/// Where a readiness warning sends its reader: the reference section on
/// the gates, which a message keeps linking once it has shipped.
const READY_LINK: &str =
    "https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready";

/// What a "min_weight has not been met" notice projects from: the weight
/// the target's rows top out at, at their spacing and weight so far
/// ([`settled_weight`]), the weight the gate read on the row, and the row's
/// own weight; and, for a model that keeps a weight per target, where the
/// shared weight tops out and whether the target's is short of it.
///
/// The projection reads one weight at one time and takes it for its steady
/// level, which it is on a stream whose rows each carry the target. A
/// target the rows stopped carrying is not at a steady level: its weight
/// only decays, toward 0, and the projection read that falling weight as a
/// ceiling (task 350). One decay's running sums at one time cannot tell a
/// target that stopped from one that comes on a share of the rows; that
/// takes the weight at a second time, which the state does not keep. But
/// the shared weight -- every row the model learned, the target's or not,
/// at the same decay -- tells either from a target every row carries: the
/// target's weight is below it. Where it is, the most the target's weight
/// can reach at the rows' spacing and weight so far is the shared weight's
/// ceiling, and the notice says the target is short of the rows rather than
/// where its own weight tops out.
pub(super) struct Projection {
    pub(super) ceiling: f64,
    pub(super) weight: f64,
    pub(super) row_weight: f64,
    /// Where the shared weight tops out ([`settled_weight`]): what a target
    /// every row carried would read. The target's own `ceiling` where the
    /// model keeps only the shared weight.
    pub(super) shared: f64,
    /// Whether the target's weight is below the shared weight by more than
    /// the two carry in rounding: the rows the model learned did not all
    /// carry the target.
    pub(super) short: bool,
}

impl Projection {
    /// The projection for a target whose weight is `weight` and whose own
    /// ceiling is `ceiling`, beside the shared weight `shared` where the
    /// model keeps a weight per target, on a row of weight `row_weight` at
    /// the settled fraction `settled`, each weight carried through at most
    /// `steps` decay steps.
    ///
    /// Two weights the same rows built are equal but for rounding: each is
    /// within `4u·n` of itself after `n` steps ([`settled_weight`]), so they
    /// differ by at most `4u·n·(S + T)`, and their difference rounds by `u`
    /// of `S`. A target is short where `S − T` passes `8u·n·(S + T)`, which
    /// one row it missed passes until that row's weight has decayed below
    /// it.
    pub(super) fn read(
        ceiling: f64,
        weight: f64,
        shared: Option<f64>,
        row_weight: f64,
        settled: f64,
        steps: f64,
    ) -> Self {
        let (shared, short) = match shared {
            Some(s) => {
                let noise = 8.0 * (f64::EPSILON / 2.0) * steps.max(1.0) * (s.abs() + weight.abs());
                (
                    settled_weight(s, row_weight, settled, steps),
                    s - weight > noise,
                )
            }
            None => (ceiling, false),
        };
        Self {
            ceiling,
            weight,
            row_weight,
            shared,
            short,
        }
    }
}

/// The warning that `min_weight` has not been met for a half-life, with the
/// model within 5% of its steady state, in the shape every message takes
/// (WRITING §11): what has not been met, what that does to the output, and
/// what to change, with the reference that explains the gates. Its forms:
///
/// - a target the model has learned no weighted value of;
/// - a hard window, whose weight does not settle as the decay does: no
///   figure;
/// - a row of weight 0, which adds nothing, so no regular stream of rows
///   like it reads the weight there is: no figure;
/// - a target the model has not learned from every row
///   ([`Projection::short`]): where rows that each carried it would reach
///   the floor, no figure, as its weight falls on each row without it;
///   where they would not, the shared weight's ceiling and the half-life (or
///   `lam`) at which it would reach the floor;
/// - a target every row carries: its projection at the rows' spacing and
///   weight so far, with that half-life (or `lam`);
/// - and, with no figure, rows too uneven to project.
///
/// A model that predicts no target names none. A floor the bank raised
/// above the spec's (`ew_cov`'s two rows) is named as raised, and lowering
/// `min_weight` is not offered for it. A spec with several half-lives names
/// the instance.
pub(super) fn unmet_floor_notice(
    spec: &Spec,
    decay: Decay,
    tj: usize,
    floor: f64,
    at: Projection,
) -> String {
    use crate::figures::{Round, three_figures};
    let named = (!spec.model.predicts_no_target())
        .then(|| spec.targets.get(tj))
        .flatten();
    let instance = instance_name(spec, decay);
    let given = spec
        .min_periods_per_target()
        .get(tj)
        .copied()
        .unwrap_or(floor);
    let raised = floor > given;
    let setting = if raised {
        format!("min_weight = {given}, lifted to {floor}, the least weight a covariance needs,")
    } else {
        format!("min_weight = {floor}")
    };
    let target = named.map_or_else(String::new, |t| format!(" for target {t:?}"));
    let unmet = format!(
        "{instance}{setting} has not been met{target} on any row for the last half-life, with the \
         model within 5% of its steady state"
    );
    let withheld = named.map_or_else(
        || "the model's output stays withheld".to_string(),
        |t| format!("predictions for target {t:?} stay withheld"),
    );
    let decay_name = match decay {
        Decay::Lam(_) => "lam",
        Decay::Halflife(_) => "half_life",
    };
    if at.weight == 0.0 {
        let lacks = named.map_or_else(
            || "no row with a positive weight".to_string(),
            |t| format!("no row with a value of target {t:?} and a positive weight"),
        );
        return format!(
            "{unmet}. The model has learned {lacks}, so {withheld} until such rows bring its weight \
             to {floor}. Check that rows reach the model with {}a positive weight, as {READY_LINK} \
             explains.",
            named.map_or("", |_| "a value of the target and ")
        );
    }
    let windowed = spec
        .model
        .window_parts()
        .is_some_and(|(window, _)| window.is_some());
    if windowed {
        let remedy = if raised {
            format!("Increase {decay_name} or window_size")
        } else {
            format!("Lower min_weight, or increase {decay_name} or window_size")
        };
        return format!(
            "{unmet}, so {withheld} until the weight the gate reads reaches {floor}. The hard window \
             limits the weight, in addition to the decay, so the warning cannot say where the \
             weight tops out. {remedy}, as {READY_LINK} explains."
        );
    }
    if at.row_weight <= 0.0 {
        let remedy = if raised {
            format!(
                "Check that rows reach the model with a positive weight, or increase {decay_name}"
            )
        } else {
            format!(
                "Check that rows reach the model with a positive weight, lower min_weight, or \
                 increase {decay_name}"
            )
        };
        return format!(
            "{unmet}, so {withheld} until the weight the gate reads reaches {floor}. This warning \
             comes on a row of weight 0, which adds nothing to the weight, so it cannot say where \
             the weight tops out. {remedy}, as {READY_LINK} explains."
        );
    }
    // A target the model has not learned from every row: the rows' own
    // ceiling is the shared weight's, and the target's weight falls on each
    // row it misses.
    let short = named.filter(|_| at.short);
    if let Some(t) = short
        && projected_figure(at.shared).is_some()
        && at.shared >= floor
    {
        return format!(
            "{unmet}. The model has not learned target {t:?} from every row, and its weight falls \
             on each row without it, so {withheld} until rows with a value of the target bring \
             that weight to {floor}. Check that rows reach the model with a value of target \
             {t:?}, as {READY_LINK} explains."
        );
    }
    let ceiling = if short.is_some() {
        at.shared
    } else {
        at.ceiling
    };
    let Some(figure) = projected_figure(ceiling).map(|_| three_figures(ceiling, Round::Down))
    else {
        let remedy = if raised {
            format!("Increase {decay_name}")
        } else {
            format!("Lower min_weight, or increase {decay_name}")
        };
        return format!(
            "{unmet}, so {withheld} until the weight the gate reads reaches {floor}. The rows so far \
             are too uneven (such as one row far heavier than the rest) to project where the \
             weight the gate reads tops out. {remedy}, as {READY_LINK} explains."
        );
    };
    let (rate, faster) = rate_words(spec);
    let to = floor_reaching(spec, decay, ceiling, at.row_weight, floor)
        .map_or_else(String::new, |v| format!(" above {v}"));
    let remedy = if raised {
        format!("Increase {decay_name}{to}")
    } else {
        format!("Lower min_weight below {figure}, or increase {decay_name}{to}")
    };
    if let Some(t) = short {
        return format!(
            "{unmet}. The model has not learned target {t:?} from every row. If every row carried \
             it, the weight the gate reads would top out near {figure} at the {rate} seen so far, \
             so {withheld} unless {faster}. {remedy}, as {READY_LINK} explains."
        );
    }
    format!(
        "{unmet}. At the {rate} seen so far, the weight the gate reads tops out near {figure}, so \
         {withheld} unless {faster}. {remedy}, as {READY_LINK} explains."
    )
}

/// The half-life (or `lam`) above which the projected weight reaches
/// `floor`, at the rows' spacing and weight so far, in the spec's own terms,
/// rounded up so the remedy holds; `None` where none does. The ceiling
/// `C = w/(1 − 2^(−d/h))` gives the spacing in half-lives,
/// `d/h = −log2(1 − w/C)`, and the floor `N` is reached where
/// `h > d/−log2(1 − w/N)`, for rows of weight `w` whose weight tops out at
/// `ceiling`.
fn floor_reaching(spec: &Spec, decay: Decay, ceiling: f64, w: f64, floor: f64) -> Option<String> {
    let h = half_life_of(decay);
    let d = h * -(1.0 - w / ceiling).log2();
    let need = d / -(1.0 - w / floor).log2();
    if w >= floor {
        return None;
    }
    decay_above(spec, decay, need)
}

/// A half-life of `need` clock units as a remedy names the decay to pass,
/// in the spec's own terms, rounded so the remedy holds: up for a
/// half-life, and for `lam` its distance from 1 down, so `lam` rounds up
/// and stays below 1. `None` where `need` is not a positive, finite
/// half-life.
pub(super) fn decay_above(spec: &Spec, decay: Decay, need: f64) -> Option<String> {
    use crate::figures::{Round, three_figures};
    if !(need.is_finite() && need > 0.0) {
        return None;
    }
    Some(match decay {
        // A factor near 1 keeps the decimals that tell it from 1 (WRITING
        // §11).
        Decay::Lam(_) => {
            let gap: f64 = three_figures(1.0 - (-1.0 / need).exp2(), Round::Down)
                .parse()
                .ok()?;
            let decimals = usize::try_from(2 - gap.log10().floor() as i32).unwrap_or(0);
            crate::figures::trim(&format!("{:.decimals$}", 1.0 - gap)).to_string()
        }
        Decay::Halflife(_) => {
            let up: f64 = three_figures(need, Round::Up).parse().ok()?;
            crate::bank::clock_amount(spec, up)
        }
    })
}

/// How a warning names the instance it is about, where the spec has several
/// half-lives; empty where it has one.
pub(super) fn instance_name(spec: &Spec, decay: Decay) -> String {
    match spec.decays() {
        Ok(d) if d.len() > 1 => format!(
            "the instance for half_life {} (the part of the model that fits that half-life): ",
            crate::bank::clock_amount(spec, half_life_of(decay))
        ),
        _ => String::new(),
    }
}

/// What a projection is read at, and what lifts it: with a clock column,
/// the rows' rate and weight; without one, a row a clock unit, their
/// weight alone.
fn rate_words(spec: &Spec) -> (&'static str, &'static str) {
    if spec.clock.is_some() {
        ("row rate", "the rows come faster or carry more weight")
    } else {
        ("row weights", "the rows carry more weight")
    }
}

/// The noise gate's warning where its ratio is infinite: the model has not
/// fit at all, its weight short of the floor its first fit needs
/// ([`solve_floor`]), so no `max_error_inflation` can open the gate. In the
/// shape every message takes (WRITING §11). The first fit reads the shared
/// weight, `weight_sum`, which a target's nulls do not move, so where
/// `min_weight`'s warning tells a target the rows stopped carrying, this
/// one has none to tell (task 350). Its forms:
///
/// - where `weight_sum` tops out, projected at the rows' spacing and weight
///   so far ([`settled_weight`]), rounded down, and the half-life (or
///   `lam`) above which the model fits and its Kish size carries its
///   coefficients ([`half_life_need`]), rounded up;
/// - a row of weight 0, which adds nothing, so no regular stream of rows
///   like it reads the weight there is: no figure. A stream whose rows
///   weigh 0 from some row on has a `weight_sum` that falls toward 0, and
///   the projection read that falling weight as a ceiling (task 350);
/// - rows too uneven to project: no figure.
pub(super) fn unsolved_notice(spec: &Spec, decay: Decay, at: &Unmet) -> String {
    use crate::figures::{Round, three_figures};
    let floor = solve_floor(spec);
    let k = spec.gate_params();
    let needs = if spec.min_weight.is_some() {
        format!("{floor}, which min_weight sets for the model's first fit")
    } else {
        format!("{floor}, one for each of the model's {k} coefficients")
    };
    let unmet = format!(
        "{}max_error_inflation = {} has not been met on any row for the last half-life, with \
         the model within 5% of its steady state",
        instance_name(spec, decay),
        max_label(spec, at.max)
    );
    let withheld = "error_inflation stays infinite and predictions stay withheld";
    // The opening ends its own sentence (WRITING §5: no sentence of 45
    // words or more), and what the rows bring follows in the next.
    let until = format!(
        "Predictions stay withheld, and error_inflation infinite, until weight_sum reaches {needs}"
    );
    let decay_name = match decay {
        Decay::Lam(_) => "lam",
        Decay::Halflife(_) => "half_life",
    };
    if let Some(p) = at.bound {
        return unsolved_bound_notice(spec, decay, at, p, &unmet);
    }
    if at.row_weight <= 0.0 {
        return format!(
            "{unmet}. {until}, but this warning comes on a row of weight 0, which adds nothing to \
             the weight, so it cannot say where weight_sum tops out. Check that rows reach the \
             model with a positive weight, or increase {decay_name}, as {READY_LINK} explains."
        );
    }
    let ceiling = settled_weight(at.weight, at.row_weight, at.settled, at.steps);
    let Some(figure) = projected_figure(ceiling).map(|_| three_figures(ceiling, Round::Down))
    else {
        return format!(
            "{unmet}. {until}, but the rows so far are too uneven (such as one row far heavier \
             than the rest) to project where weight_sum tops out. Increase {decay_name}, as \
             {READY_LINK} explains."
        );
    };
    let (rate, faster) = rate_words(spec);
    let to = decay_above(spec, decay, half_life_need(spec, decay, at))
        .map_or_else(String::new, |v| format!(" above {v}"));
    format!(
        "{unmet}. At the {rate} seen so far, weight_sum tops out near {figure}, below {needs}, so \
         {withheld} unless {faster}. Increase {decay_name}{to}, as {READY_LINK} explains."
    )
}

/// [`unsolved_notice`] under the bound statistic, where what the gate
/// waits on is Kish's size, the rows' effective number `(Σw)²/Σw²`, and
/// not a weight: it opens past `p + 1 + p/(max² − 1)` for `p` coefficients
/// (`unmet::kish_needed`), which no scale of the weights moves. Its forms
/// are [`unsolved_notice`]'s, the ceiling Kish's on a regular stream
/// ([`Unmet::kish_ceiling`]), rounded down, and the size needed rounded up.
fn unsolved_bound_notice(spec: &Spec, decay: Decay, at: &Unmet, p: f64, unmet: &str) -> String {
    use crate::figures::{Round, three_figures};
    let needs = three_figures(super::unmet::kish_needed(p, at.max), Round::Up);
    let until = format!(
        "Predictions stay withheld until the rows' effective number (Kish's size) passes \
         {needs} for the model's {p} coefficients"
    );
    let decay_name = match decay {
        Decay::Lam(_) => "lam",
        Decay::Halflife(_) => "half_life",
    };
    if at.row_weight <= 0.0 {
        return format!(
            "{unmet}. {until}, but this warning comes on a row of weight 0, which adds nothing, so \
             it cannot say where that number tops out. Check that rows reach the model with a \
             positive weight, or increase {decay_name}, as {READY_LINK} explains."
        );
    }
    let Some(ceiling) = at.kish_ceiling().filter(|&c| projected_figure(c).is_some()) else {
        return format!(
            "{unmet}. {until}, but the rows so far are too uneven (such as one row far heavier \
             than the rest) to project where that number tops out. Increase {decay_name}, as \
             {READY_LINK} explains."
        );
    };
    let figure = three_figures(ceiling, Round::Down);
    let faster = if spec.clock.is_some() {
        " unless the rows come faster"
    } else {
        ""
    };
    let to = decay_above(spec, decay, half_life_need(spec, decay, at))
        .map_or_else(String::new, |v| format!(" above {v}"));
    let at_rate = if spec.clock.is_some() {
        "At the row rate seen so far"
    } else {
        "At this decay"
    };
    // Infinite at or under `p + 1`, finite and above the gate between.
    let stays = if ceiling > p + 1.0 {
        "above max_error_inflation"
    } else {
        "infinite"
    };
    format!(
        "{unmet}. {at_rate}, the rows' effective number (Kish's size) tops out near {figure}, below the {needs} the gate needs for the model's {p} coefficients, so \
         error_inflation stays {stays} and predictions stay withheld{faster}. Increase \
         {decay_name}{to}, as {READY_LINK} explains."
    )
}

/// Say once that the Kish size `kish` a `quantile` instance's rows tend to is
/// under the `need` its coefficients take.
pub(super) fn unidentified(said: &mut Notified, spec: &Spec, decay: Decay, kish: f64, need: f64) {
    if kish > 1.0 && kish < need {
        said.unreachable = true;
        said.restart_waits();
        said.raise(unidentified_notice(spec, decay, kish, need));
    }
}

/// The warning that a `quantile` spec's predictions have been withheld as
/// `not_identified` for a half-life past 95% settled, and stay so: the rows'
/// Kish size, projected at their spacing and weight so far to `kish`, tops
/// out under the `need` its coefficients take. Kish's size of an unbroken
/// stream a decay `λ` apart is `(1 + λ)/(1 − λ)`, so it reaches `need` at
/// `λ = (need − 1)/(need + 1)`.
fn unidentified_notice(spec: &Spec, decay: Decay, kish: f64, need: f64) -> String {
    use crate::figures::{Round, three_figures};
    // The rows' spacing in half-lives, from the `λ` that gives `kish`.
    let lives = |n: f64| -((n - 1.0) / (n + 1.0)).log2();
    let half_life = half_life_of(decay) * lives(kish) / lives(need);
    let to =
        decay_above(spec, decay, half_life).map_or_else(String::new, |v| format!(" above {v}"));
    let decay_name = match decay {
        Decay::Lam(_) => "lam",
        Decay::Halflife(_) => "half_life",
    };
    let (faster, at_rate) = if spec.clock.is_some() {
        (
            " unless the rows come faster",
            "At the row rate seen so far",
        )
    } else {
        ("", "At this decay")
    };
    let k = spec.k() + usize::from(spec.fit_intercept);
    let s = if k == 1 { "" } else { "s" };
    format!(
        "{}every prediction has been withheld (withheld_reason \"not_identified\") for the last \
         half-life, with the model within 5% of its steady state. {at_rate}, the rows' effective \
         number (Kish's size) tops out near {}, below the {} that the model's {k} coefficient{s} \
         need, so predictions stay withheld{faster}. Increase {decay_name}{to}, or use fewer \
         features, as {READY_LINK} explains.",
        instance_name(spec, decay),
        three_figures(kish, Round::Down),
        three_figures(need, Round::Up),
    )
}

/// `max_error_inflation` as a warning names it: as the spec wrote it, or,
/// where the spec left it out, its default (√2 for `ewridge`) to three
/// figures, said to be the default.
pub(super) fn max_label(spec: &Spec, max: f64) -> String {
    match spec.max_error_inflation {
        Some(_) => crate::spec::num_label(max),
        None => format!(
            "{} (its default)",
            crate::figures::three_figures(max, crate::figures::Round::Down)
        ),
    }
}

/// The noise gate's warning where its ratio is finite: the model fits, but
/// at the rows' spacing so far `error_inflation` stays above
/// `max_error_inflation` at steady state ([`Unmet::stays_shut`]). In the
/// shape every message takes (WRITING §11): the ratio as it stands,
/// rounded up, since the remedy sets the limit to it or more; and the
/// half-life (or `lam`) above which Kish's size carries the coefficients
/// ([`half_life_need`]), rounded up, so the remedy holds. The derivation --
/// Kish's size topping out near 2.9 half-lives of rows -- is the guide's,
/// which the link reaches.
pub(super) fn inflation_notice(spec: &Spec, decay: Decay, at: &Unmet) -> String {
    use crate::figures::{Round, three_figures};
    let k = spec.gate_params();
    let worst = three_figures(at.worst, Round::Up);
    let (rate, faster) = rate_words(spec);
    let decay_name = match decay {
        Decay::Lam(_) => "lam",
        Decay::Halflife(_) => "half_life",
    };
    let to = decay_above(spec, decay, half_life_need(spec, decay, at))
        .map_or_else(String::new, |v| format!(" above {v}"));
    format!(
        "{}max_error_inflation = {} has not been met on any row for the last half-life, with the \
         model within 5% of its steady state. Its error_inflation is still {worst}, and at the \
         {rate} seen so far it stays above that limit, so predictions stay withheld unless \
         {faster}. \
         Increase {decay_name}{to} so the fit can carry its {k} coefficients, or set \
         max_error_inflation to {worst} or more to accept this much estimation noise, as \
         {READY_LINK} explains.",
        instance_name(spec, decay),
        max_label(spec, at.max)
    )
}

/// The notice of an `sgd` target withheld because its learning rate is past
/// its stability bound (task 278, D8): what the gate reads, and the ways
/// out.
pub(super) fn unstable_rate_notice(spec: &Spec, target: &str) -> String {
    // The one-row mean-square contraction `E[(1 − q)²] < 1`, that is
    // `E[q²] < 2·E[q]`, at unit weight, no `l2` and the squared loss, on
    // `p` standardized normal columns: `|z̃|²` is `χ²_p`, or `1 + χ²_p` with
    // the intercept's 1, whose first two moments give the bound.
    let p = spec.k() as f64;
    let bound = if spec.fit_intercept {
        2.0 * (p + 1.0) / (p * p + 4.0 * p + 1.0)
    } else {
        2.0 / (p + 2.0)
    };
    // Rounded down: a rate to stay below (WRITING §11).
    let bound = crate::figures::three_figures(bound, crate::figures::Round::Down);
    // Only the schedules not in force are offered.
    let schedule = match &spec.model {
        ModelKind::Sgd { .. } => spec.sgd_schedule_or_default().unwrap_or("constant"),
        _ => "constant",
    };
    let others = match schedule {
        "inv_scaling" => ", or set schedule to \"adagrad\"",
        "adagrad" => ", or set schedule to \"inv_scaling\", which lowers it row by row",
        "optimal" => {
            ", or raise l2 (or l1) to lower the optimal schedule's rate, or set schedule to \"adagrad\""
        }
        _ => ", or set schedule to \"inv_scaling\", which lowers it row by row, or to \"adagrad\"",
    };
    format!(
        "the learning rate is past its stability bound for target {target:?}: over the recent \
         rows its steps have grown each row's own residual on average rather than shrunk it, \
         so the fit diverges. Its predictions are withheld (withheld_reason \"unstable_rate\") \
         while that holds. Lower learning_rate (under the squared loss with no l2, on \
         standardized features, {} independent normal ones put a constant rate's bound at \
         {bound}){others}.",
        spec.k()
    )
}

#[cfg(test)]
#[path = "unmet_floor_tests.rs"]
mod tests;
