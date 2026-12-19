//! What the specs of the trees, rules and ensembles wired at schema 76
//! share: the refusal of a decay, the check of a classifier's classes and
//! the prefix of a refusal's lines.

use std::collections::HashSet;

use rheon_core::Refusals;

use super::{Spec, columns_counted};

/// Each line of `err` as the spec's, `prefix` taken off.
pub(super) fn prefix_lines(name: &str, prefix: &str, err: String) -> String {
    err.lines()
        .map(|l| format!("spec {name:?}: {}", l.trim_start_matches(prefix)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The decay keys a model that weighs every row alike refuses: its trees
/// or rules accumulate every row, and its drift detectors, not a decay,
/// forget a past concept.
pub(super) fn refuse_decay(spec: &Spec, kind: &str, decay_key: &str, no: &mut Refusals) {
    if spec.half_life.is_some() || spec.lam.is_some() {
        no.refuse(format!(
            "spec {:?}: {decay_key} does not apply to {kind}, which accumulates every row \
             alike, without exponential decay, and forgets a past concept by its drift \
             detectors. Leave {decay_key} out.",
            spec.name
        ));
    }
}

/// A classifier's one target and its classes: at least two, each named
/// once. Whether they are, so the configuration is checked only then.
pub(super) fn check_classes(
    spec: &Spec,
    kind: &str,
    classes: &[String],
    no: &mut Refusals,
) -> bool {
    if spec.targets.len() != 1 {
        no.refuse(format!(
            "spec {:?}: {kind} reads one target, the column of classes, but targets names {}. \
             Set targets to that column alone.",
            spec.name,
            columns_counted(spec.targets.len())
        ));
    }
    let bad = classes.len() < 2;
    if bad {
        no.refuse(format!(
            "spec {:?}: classes must list at least 2 classes, but it lists {}. List every class \
             the column of classes holds in classes.",
            spec.name,
            classes.len()
        ));
    }
    let mut seen = HashSet::new();
    if let Some(dup) = classes.iter().find(|c| !seen.insert(c.as_str())) {
        no.refuse(format!(
            "spec {:?}: classes must name each class once, but it lists {dup:?} more than once. \
             Remove the repeats from classes.",
            spec.name
        ));
    }
    if classes.iter().any(|c| c.is_empty()) {
        no.refuse(format!(
            "spec {:?}: classes must name each class, but one of its names is empty. Give that \
             class a name.",
            spec.name
        ));
    }
    !bad
}
