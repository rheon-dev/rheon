//! Kept bank fixtures of schema 73 and earlier moved by GLM-01 (`ftrl` aged
//! prior, unpenalized intercept, `standardize=true`, `l2=0`) and GLM-03
//! (`sgd` decay-matched `inv_scaling, learning_rate=1, power=1` default).
//!
//! - `bank_refit` and `bank_refit_64` hold `stepped` (`sgd`, `half_life=60`,
//!   unset `schedule` and `learning_rate`). `pin_released` pins them to 2.1.0's
//!   `schedule="constant", learning_rate=0.01`, so every frame continues **to
//!   the bit** (no output exception); only the re-saved bytes differ from
//!   schema 74's new default (tier (a)).
//! - `bank_diagnostics_ext` and `bank_conformal_scores` hold `ext_clf` and
//!   `binary_ll` (`ftrl`, finite `half_life`, unset `l2` and `standardize`).
//!   `pin_released` pins them to 2.1.0's `l2=1.0, standardize=false`; every
//!   other spec in those banks and `weight_sum` of the `ftrl` specs continue
//!   to the bit, while the `ftrl` specs' predictions and fields derived from
//!   them move under GLM-01's aged prior and unpenalized intercept (rule 5's
//!   seventieth exception, tier (c)).

use super::super::*;

/// Kept bank fixtures of schema 73 and earlier whose re-saved bytes carry
/// 2.1.0 pinned defaults (or pre-GLM-01 `ftrl` sums) rather than schema 74's
/// freshly-fitted defaults.
pub(crate) fn kept_bytes(schema: u32, name: &str) -> bool {
    schema <= 73
        && matches!(
            name,
            "bank_refit" | "bank_diagnostics_ext" | "bank_conformal_scores"
        )
}

/// Kept bank fixtures holding a decayed `ftrl` spec whose outputs move under
/// GLM-01 (rule 5's seventieth exception).
pub(crate) fn kept_ftrl(schema: u32, name: &str) -> bool {
    schema <= 73 && matches!(name, "bank_diagnostics_ext" | "bank_conformal_scores")
}

/// Fields of the decayed `ftrl` specs in `bank_diagnostics_ext` (`ext_clf`)
/// and `bank_conformal_scores` (`binary_ll`) that move under GLM-01 with no
/// bound, while `weight_sum` and every other spec in both banks continue to
/// the bit.
pub(crate) const WITHIN: &[Within] = &[
    (
        "ext_clf",
        &["pred_", "resid_", "coef", "spiegelhalter_"],
        f64::INFINITY,
    ),
    (
        "binary_ll",
        &["pred_", "resid_", "coef", "r2_", "hit_rate_", "log_loss_"],
        f64::INFINITY,
    ),
];

/// Tier (a): the loaded bank re-saves bytes that load back the same and
/// differ from the current fixture's freshly-built bytes.
pub(crate) fn tier_a(kind: &Kind, again: &[u8], current: &Fixture, f: &Fixture, what: &str) {
    assert!(
        again != unhex(current.state),
        "{what}: the state converts to the current bytes exactly: take it out of ftrl_sgd_defaults"
    );
    let (resaved, _) =
        (kind.run)(again, &from_ipc(f.input)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
}

/// The groups a kind's continuation first sees, after the load: each is a
/// stream this build makes from its spec, under its own rules, in the
/// kept fixture's continuation and the current one's alike, so where a
/// rule moved since the kept schema (`kept_scale_rule`) its rows are held
/// to the current fixture's numbers (`bank_refit`'s group `e`, from row
/// 72 of the 96, whose MAD before its refit is read exactly from its
/// buffer, where the 64 build read the sketch; and its summary row in
/// `bank_refit` and `bank_refit_64` of schema < 72). For `stepped` in a
/// `schema <= 73` bank, `pin_released` pins 2.1.0's `schedule="constant",
/// learning_rate=0.01`, so group `e` runs today's exact-`|e|` scale rule
/// under 2.1.0's pinned SGD defaults rather than schema 74's new default.
const NEW_AFTER_LOAD: &[(&str, &str, &[&str])] =
    &[("bank_refit", "g", &["e"]), ("bank_refit_64", "g", &["e"])];

pub(crate) fn new_after_load(
    schema: u32,
    kind: &str,
    frame: &str,
    input: &DataFrame,
    want: &DataFrame,
    now: &DataFrame,
) -> DataFrame {
    let Some((_, col, groups)) = NEW_AFTER_LOAD.iter().find(|(k, _, _)| *k == kind) else {
        return want.clone();
    };
    let keys = match frame {
        "fit_predict" => input.column(col).unwrap().str().unwrap(),
        "summary" => want.column("group").unwrap().str().unwrap(),
        _ => return want.clone(),
    };
    let new: BooleanChunked = keys
        .iter()
        .map(|g| Some(g.is_some_and(|g| groups.contains(&g))))
        .collect();
    assert!(new.any(), "{kind}: a group new after the load");
    // For schema <= 73 `bank_refit` / `bank_refit_64`, `stepped` pins 2.1.0's
    // `schedule="constant", learning_rate=0.01`; build group `e`'s reference
    // under today's scale rule + 2.1.0's pinned SGD defaults.
    let stepped_210 = (schema <= 73 && frame == "fit_predict").then(|| {
        let s: Spec = serde_json::from_str(
            r#"{"name": "stepped", "model": {"type": "sgd", "loss": "huber", "huber_refit_rows": 20, "schedule": "constant", "learning_rate": 0.01}, "targets": ["y"], "features": ["x0", "x1"], "clock": "t", "gap_cap": 10.0, "half_life": 60.0, "group": "g"}"#,
        )
        .unwrap();
        let mut bank = Bank::new(vec![s]).unwrap();
        let cols = bank.fit_predict(input).unwrap();
        cols.into_iter().next().unwrap()
    });
    let columns: Vec<Column> = want
        .columns()
        .iter()
        .map(|k| {
            let n = if k.name() == "stepped" {
                stepped_210
                    .as_ref()
                    .unwrap_or_else(|| now.column(k.name()).unwrap())
            } else {
                now.column(k.name()).unwrap()
            };
            let k = k.as_materialized_series().cast(n.dtype()).unwrap();
            n.as_materialized_series()
                .zip_with(&new, &k)
                .unwrap()
                .into_column()
        })
        .collect();
    DataFrame::new(want.height(), columns).unwrap()
}
