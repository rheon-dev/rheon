//! The reasons a row's predictions are withheld: the codes the row
//! buffer carries, and the names `withheld_reason` shows. Moved from
//! `stream.rs` to keep every source file under the repository size cap.

use rheon_core::Reason;

/// The reasons a row's predictions are withheld, as `withheld_reason`
/// spells them, each at its code less one: one list for every spec, and
/// append-only, each code fixed for good, since a state's last row keeps
/// the code (review 584, P4a-6). A new reason takes the next code, whatever
/// model names it. The column is a `Categorical`, not an `Enum` of this
/// list: the reasons are an open set that grows with the models, and an
/// `Enum` of a longer list is another dtype, so the outputs of two releases
/// would not stack, join or compare (review 584, X1-5).
///
/// The first three are the stream's own gates, in their precedence when
/// several apply; the rest are the models' own reasons ([`Reason`]), which
/// the stream names where no gate of its own withheld the row.
pub const WITHHELD_REASONS: [&str; 20] = [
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
    "not_converged",
    "above_max_state_bytes",
    "outside_link_range",
    "on_bound",
    "level_collapsed",
    // The stream's own, after the models' (append-only): a window a file
    // of an earlier version keyed by label time, still inside it.
    "inherited_label_window",
    // A model's own again, at the next code: a categorical feature's code
    // outside the categories its spec declares (PLAN 808).
    "feature_not_a_category",
    // A panel with a series its factors fit exactly (PLAN 905).
    "series_fitted_exactly",
];

/// Every reason any spec can name ([`WITHHELD_REASONS`]): the same for
/// every spec, since the column's dtype does not list them.
pub fn withheld_reasons() -> &'static [&'static str] {
    &WITHHELD_REASONS
}

pub(super) const REASON_SETTLED: u8 = 1;
pub(super) const REASON_MIN_PERIODS: u8 = 2;
pub(super) const REASON_INFLATION: u8 = 3;
/// A window under `label_clock` that still holds entries a state of an
/// earlier version keyed by label time (PLAN 670, the transition the user
/// decided 2026-12-10: withhold until they have left).
pub(super) const REASON_INHERITED: u8 = 18;

/// A model's own reason ([`Reason`]) as its code in [`WITHHELD_REASONS`],
/// 0 for none.
pub(super) const fn code_of(r: Reason) -> u8 {
    match r {
        Reason::None => 0,
        Reason::WarmRows => 4,
        Reason::IllConditioned => 5,
        Reason::UnstableRate => 6,
        Reason::NotIdentified => 7,
        Reason::ScaleRatioMoved => 8,
        Reason::NotSeparated => 9,
        Reason::LevelBeyondSample => 10,
        Reason::FeatureNegative => 11,
        Reason::TargetNotPositive => 12,
        Reason::NotConverged => 13,
        Reason::AboveMaxStateBytes => 14,
        Reason::OutsideLinkRange => 15,
        Reason::OnBound => 16,
        Reason::LevelCollapsed => 17,
        Reason::FeatureNotACategory => 19,
        Reason::SeriesFittedExactly => 20,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each of the models' reasons has its own code, and the name at that
    /// code is the reason's own: the list and the map do not drift apart.
    #[test]
    fn each_model_reason_has_its_own_name() {
        let named = [
            (Reason::WarmRows, "below_warm_rows"),
            (Reason::IllConditioned, "ill_conditioned"),
            (Reason::UnstableRate, "unstable_rate"),
            (Reason::NotIdentified, "not_identified"),
            (Reason::ScaleRatioMoved, "scale_ratio_moved"),
            (Reason::NotSeparated, "not_separated"),
            (Reason::LevelBeyondSample, "level_beyond_sample"),
            (Reason::FeatureNegative, "feature_negative"),
            (Reason::TargetNotPositive, "target_not_positive"),
            (Reason::NotConverged, "not_converged"),
            (Reason::AboveMaxStateBytes, "above_max_state_bytes"),
            (Reason::OutsideLinkRange, "outside_link_range"),
            (Reason::OnBound, "on_bound"),
            (Reason::LevelCollapsed, "level_collapsed"),
            (Reason::FeatureNotACategory, "feature_not_a_category"),
            (Reason::SeriesFittedExactly, "series_fitted_exactly"),
        ];
        for (r, name) in named {
            let code = code_of(r);
            assert_eq!(WITHHELD_REASONS[usize::from(code) - 1], name, "{r:?}");
        }
        assert_eq!(code_of(Reason::None), 0);
        let mut codes: Vec<u8> = named.iter().map(|(r, _)| code_of(*r)).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), named.len(), "two reasons share a code");
        // The codes a 2.0.0 state's last row holds keep their names.
        assert_eq!(
            WITHHELD_REASONS[..6],
            [
                "below_min_settled_frac",
                "below_min_weight",
                "above_max_error_inflation",
                "below_warm_rows",
                "ill_conditioned",
                "unstable_rate",
            ]
        );
    }
}
