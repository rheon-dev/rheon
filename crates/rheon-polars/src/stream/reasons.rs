//! The reasons a row's predictions are withheld: the codes the row
//! buffer carries, the names `withheld_reason` shows, and the categories of
//! each spec's `Enum`. Moved from `stream.rs` to keep every source file
//! under the repository size cap.

use crate::spec::{ModelKind, Spec};

/// The reasons a row's predictions are withheld, as `withheld_reason`
/// spells them: the code the row buffer carries (0 for none) and the name
/// the output shows. The order is the precedence when several apply. A
/// state's last row keeps the code, so a new reason takes the next one:
/// the model's own warm-up (`warm_rows`) came after the gates, and no model
/// that has it has the noise gate before it; `ill_conditioned` came last
/// (task 278, D4), and the noise gate reads a fit withheld for its
/// condition as not a number, so it never names that fit in its place;
/// `unstable_rate` after it (task 278, D8), `sgd`'s gate, which no model
/// with an earlier reason of its own has, and which only an `sgd` state saved
/// before its step's cap keeps (review 584, M6-1); `not_identified` after that (PLAN
/// 548), `garch`'s wait for a start whose rows tell its variance process
/// from a constant one, which comes after its own warm-up, and (HAWKES-7's
/// finding beside it) a `hawkes` fit its events do not identify, read from
/// the row's own report;
/// `scale_ratio_moved` last (PLAN 553), `corrchange`'s flag withheld where
/// the correlation's CUSUM is off its null law because the two columns'
/// scale ratio moved, which no model with an earlier reason has;
/// `not_separated` last (PLAN 505), `pca`'s wait for components whose eigenvalues
/// the rows have not yet told apart; `level_beyond_sample` after it (task
/// 544), a `tdigest` or `ddsketch` level its rows do not identify yet;
/// `feature_negative` after that (PLAN 559), a GARCH-X row under GARCH or GJR
/// whose input is below 0, which its variance equation cannot read.
/// An `isotonic` fit read at a feature outside the range of the rows
/// learned, or before any, is `not_identified` (PLAN 573): the rows do not
/// identify the fit there.
/// `target_not_positive` after that (task 488), a multiplicative `holt` row predicted
/// and not learned. A spec's `Enum` holds the reasons it can name
/// ([`withheld_reasons`]).
pub const WITHHELD_REASONS: [&str; 12] = [
    "below_min_settled_frac",
    "below_min_weight",
    "above_max_error_inflation",
    "below_warm_rows",
    "ill_conditioned",
    "unstable_rate",
    "not_identified",
    "scale_ratio_moved",
    "not_separated",
    "level_beyond_sample",
    "feature_negative",
    "target_not_positive",
];

/// `gmm`'s own reasons, after the shared ones every other spec's `Enum`
/// holds (PLAN 506; the Mac, 2026-11-24): a start whose fit still moves
/// between tries of its buffer, and a buffer at its `max_state_bytes` with
/// no start. Only a `gmm` spec's `Enum` holds them, so every other spec's
/// output keeps the dtype it had: a dtype is part of what a reader's code
/// checks.
pub const GMM_WITHHELD_REASONS: [&str; 2] = ["not_converged", "above_max_state_bytes"];

/// `glm`'s own reason, after the shared ones (review 584, M10-15): a fit
/// whose link gives no mean at the row -- the inverse and power links at
/// `η ≤ 0`, the log link past its clip of `±30`, where its mean would be
/// read at the clip whatever the fit says. Only a `glm` spec's `Enum`
/// holds it.
pub const GLM_WITHHELD_REASONS: [&str; 1] = ["outside_link_range"];

/// `sarima`'s own reasons beyond `gmm`'s two, which it names as well (a
/// start that did not converge; a buffer at its share of `max_state_bytes`
/// below the structural minimum): a start whose fit sits on a stationarity
/// or invertibility bound, whose remedy (difference the series, or add its
/// mean as a feature) is neither of theirs. Only a `sarima` spec's `Enum`
/// holds it.
pub const SARIMA_WITHHELD_REASONS: [&str; 1] = ["on_bound"];

/// The shared reasons a spec that is not a multiplicative `holt` names:
/// every one but the last (`target_not_positive`).
pub(super) const SHARED_REASONS: usize = WITHHELD_REASONS.len() - 1;

/// A `gmm` spec's categories: the shared reasons, then its own two, so a
/// code is the same index into either list. (`target_not_positive` is a
/// multiplicative `holt`'s alone, so a `gmm` does not hold it.)
static GMM_REASON_ENUM: [&str; SHARED_REASONS + GMM_WITHHELD_REASONS.len()] = {
    let mut out = [""; SHARED_REASONS + GMM_WITHHELD_REASONS.len()];
    let mut i = 0;
    while i < SHARED_REASONS {
        out[i] = WITHHELD_REASONS[i];
        i += 1;
    }
    let mut j = 0;
    while j < GMM_WITHHELD_REASONS.len() {
        out[i + j] = GMM_WITHHELD_REASONS[j];
        j += 1;
    }
    out
};

/// A `glm` spec's categories: the shared reasons, then its own.
static GLM_REASON_ENUM: [&str; SHARED_REASONS + GLM_WITHHELD_REASONS.len()] = {
    let mut out = [""; SHARED_REASONS + GLM_WITHHELD_REASONS.len()];
    let mut i = 0;
    while i < SHARED_REASONS {
        out[i] = WITHHELD_REASONS[i];
        i += 1;
    }
    out[i] = GLM_WITHHELD_REASONS[0];
    out
};

/// A `sarima` spec's categories: `gmm`'s, then its own, so a code is the
/// same index into either list.
static SARIMA_REASON_ENUM: [&str;
    SHARED_REASONS + GMM_WITHHELD_REASONS.len() + SARIMA_WITHHELD_REASONS.len()] = {
    let mut out = [""; SHARED_REASONS + GMM_WITHHELD_REASONS.len() + SARIMA_WITHHELD_REASONS.len()];
    let mut i = 0;
    while i < GMM_REASON_ENUM.len() {
        out[i] = GMM_REASON_ENUM[i];
        i += 1;
    }
    let mut j = 0;
    while j < SARIMA_WITHHELD_REASONS.len() {
        out[i + j] = SARIMA_WITHHELD_REASONS[j];
        j += 1;
    }
    out
};

/// The categories of `spec`'s `withheld_reason` `Enum`: every reason but
/// `target_not_positive`, and that one too on a `holt` with a multiplicative
/// season, the one form that can name it; on a `gmm`, every shared reason and
/// then its own two, the one kind that can name them; on a `garch` or a
/// `dcc`, the shared reasons and `not_converged`; on a `glm`, the shared
/// reasons and `outside_link_range`; on a `sarima`, `gmm`'s and then
/// `on_bound`. So the output of every
/// other spec, a `holt` without a season included, keeps the `Enum` it had
/// before the reasons were added (task 488, the coordinator's answer 3): a
/// dtype is part of what a reader's code checks. The codes are the same
/// either way, since the reasons are last.
pub fn withheld_reasons(spec: &Spec) -> &'static [&'static str] {
    match &spec.model {
        ModelKind::Gmm(_) => &GMM_REASON_ENUM,
        // `garch`'s start, and a `dcc` margin's, waiting on a fit not at its
        // optimum name `not_converged`, `gmm`'s first own reason at the same
        // code (review 584, M3-10); neither names `above_max_state_bytes`
        ModelKind::Garch { .. } | ModelKind::Dcc { .. } => &GMM_REASON_ENUM[..SHARED_REASONS + 1],
        ModelKind::Glm { .. } => &GLM_REASON_ENUM,
        ModelKind::Sarima { .. } => &SARIMA_REASON_ENUM,
        ModelKind::Holt {
            seasonal: Some(season),
            ..
        } if season == "mul" => &WITHHELD_REASONS,
        _ => &WITHHELD_REASONS[..WITHHELD_REASONS.len() - 1],
    }
}
pub(super) const REASON_SETTLED: u8 = 1;
pub(super) const REASON_MIN_PERIODS: u8 = 2;
pub(super) const REASON_INFLATION: u8 = 3;
pub(super) const REASON_WARM_ROWS: u8 = 4;
pub(super) const REASON_ILL_CONDITIONED: u8 = 5;
pub(super) const REASON_UNSTABLE_RATE: u8 = 6;
pub(super) const REASON_NOT_IDENTIFIED: u8 = 7;
pub(super) const REASON_SCALE_RATIO: u8 = 8;
pub(super) const REASON_NOT_SEPARATED: u8 = 9;
pub(super) const REASON_BEYOND_SAMPLE: u8 = 10;
pub(super) const REASON_NEGATIVE_INPUT: u8 = 11;
/// A row a multiplicative `holt` form predicted and did not learn from,
/// since its target, or the level or seasonal factor its update would make,
/// was 0 or below (task 488). The one reason that names a row whose
/// prediction stands: what it withholds is the row's update.
pub(super) const REASON_NOT_POSITIVE: u8 = 12;
// `gmm`'s two follow the shared list, whatever its length: a code is the
// index plus one into its own `Enum`, so they share the numbers of
// `target_not_positive`, which no `gmm` names, and no spec holds both.
pub(super) const REASON_NOT_CONVERGED: u8 = SHARED_REASONS as u8 + 1;
pub(super) const REASON_ABOVE_MAX_STATE_BYTES: u8 = SHARED_REASONS as u8 + 2;
/// `glm`'s, the same first code past the shared list: no spec holds it and
/// another's.
pub(super) const REASON_OUTSIDE_LINK: u8 = SHARED_REASONS as u8 + 1;
// `sarima`'s own, after `gmm`'s two, which it names as well.
pub(super) const REASON_ON_BOUND: u8 = SHARED_REASONS as u8 + 3;
