//! Hierarchical `prior_from` DAG resolution, causality validation, topological
//! execution layers, dynamic `coef_prior` column extraction, and parent/child
//! coefficient scatter/gather for [`Bank`](super::Bank).

use polars::prelude::*;
use polars_arrow::array::Float64Array;

use rheon_core::ClockValue;

use crate::arrow::{ArrowChunk, LabelTimes};
use crate::span::Span;
use crate::spec::Spec;
use crate::stream::{ParentCapture, PriorRows, write_ready_coefs};

use super::{Groups, Layout, SpecDerived, Streams, place_of};

#[cfg(test)]
mod compare_causality_tests;
#[cfg(test)]
mod prior_causality_tests;

/// Resolve all `prior_from` edges, enforce parent/child compatibility and
/// embargo / `label_clock` causality, refuse cycles, and return topological
/// execution layers covering both `prior_from` and `compare` (`seqtest`) edges.
pub(super) fn resolve_dag(
    specs: &[Spec],
    derived: &mut [SpecDerived],
) -> Result<Vec<Vec<usize>>, String> {
    let n = specs.len();
    for si in 0..n {
        let Some(parent_name) = specs[si].model.prior_from() else {
            continue;
        };
        let child = &specs[si];
        let Some(pi) = specs.iter().position(|s| s.name == parent_name) else {
            let have: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} names no spec of this bank, whose specs \
                 are {have:?}. Set prior_from to the name of one of those specs.",
                child.name
            ));
        };
        if pi == si {
            return Err(format!(
                "spec {:?}: prior_from cannot name the spec itself ({parent_name:?}). Name a \
                 different parent spec in the same ModelBank.",
                child.name
            ));
        }
        let parent = &specs[pi];
        if !parent.model.has_linear_feature_coef() {
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} names a {} model, which does not fit \
                 linear feature coefficients. Point prior_from at a linear regression spec such \
                 as ewridge, rls, kalman, lasso, or huber.",
                child.name,
                parent.model.kind_name()
            ));
        }
        if derived[pi].n_models != 1 || derived[pi].nc != 1 {
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} has a grid of {} instances and {} combos, \
                 so its parent coefficient vector is ambiguous. Give {parent_name:?} a single \
                 half_life/lam and a single ridge/feature set.",
                child.name, derived[pi].n_models, derived[pi].nc
            ));
        }
        if parent.fit_intercept != child.fit_intercept {
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} has fit_intercept={}, but {:?} has \
                 fit_intercept={}. Set the same fit_intercept on both parent and child.",
                child.name, parent.fit_intercept, child.name, child.fit_intercept
            ));
        }
        if parent.features != child.features {
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} has features {:?}, which does not match \
                 {:?}'s features {:?}. Give parent and child the exact same features in the same \
                 order.",
                child.name, parent.features, child.name, child.features
            ));
        }
        if parent.targets != child.targets {
            return Err(format!(
                "spec {:?}: prior_from={parent_name:?} has targets {:?}, which does not match \
                 {:?}'s targets {:?}. Give parent and child the exact same targets in the same \
                 order.",
                child.name,
                parent.targets.as_slice(),
                child.name,
                child.targets.as_slice()
            ));
        }
        // Strict causality under embargo / label_clock: parent must never
        // release or learn a target earlier than the child does.
        check_delay_causality(child, parent)?;

        derived[si].prior_parent = Some(pi);
        derived[pi].is_prior_parent = true;
    }

    // A comparison reads its sides' same-row residuals, so it must not count a
    // trial before either side's label is released.
    for si in 0..n {
        if let (Some((a, b)), Some(cmp)) = (derived[si].compare, specs[si].model.compares()) {
            check_compare_causality(&specs[si], "a", cmp.a, &specs[a])?;
            check_compare_causality(&specs[si], "b", cmp.b, &specs[b])?;
        }
    }

    // Kahn's topological sort over both `prior_from` and `compare` edges.
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for si in 0..n {
        if let Some(pi) = derived[si].prior_parent {
            adj[pi].push(si);
            indeg[si] += 1;
        }
        if let Some((a, b)) = derived[si].compare {
            adj[a].push(si);
            indeg[si] += 1;
            if b != a {
                adj[b].push(si);
                indeg[si] += 1;
            }
        }
    }
    let mut layers: Vec<Vec<usize>> = Vec::new();
    let mut frontier: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while !frontier.is_empty() {
        visited += frontier.len();
        let mut next = Vec::new();
        for &u in &frontier {
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    next.push(v);
                }
            }
        }
        next.sort_unstable();
        layers.push(frontier);
        frontier = next;
    }
    if visited < n {
        let stuck: Vec<&str> = (0..n)
            .filter(|&i| indeg[i] > 0)
            .map(|i| specs[i].name.as_str())
            .collect();
        return Err(format!(
            "specs: prior_from dependencies form a cycle involving {stuck:?}. Remove or redirect \
             one prior_from edge so the dependency graph is acyclic."
        ));
    }
    Ok(layers)
}

/// Where one spec's known time could fall before another's, the first
/// thing found ([`known_no_earlier`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Earlier {
    /// `earlier` reads a `label_clock` that `later` does not share, on the
    /// same clock.
    LabelClock,
    /// `earlier` has an `embargo` and `later` none.
    NoEmbargo,
    /// Both have an `embargo`, on different clocks.
    Clock,
    /// One `embargo` is a duration and the other a number.
    Units,
    /// `later`'s `embargo` is the shorter.
    Shorter,
    /// Both count an `embargo` in rows, and `later`'s rows pass sooner
    /// ([`row_embargo_passes_sooner`]).
    RowsPassSooner,
}

/// The one rule for a spec that reads another (task 672; TIME-RULES rules 1
/// and 8): a number built from a target reaches its reader no earlier than
/// every spec involved says the target is known. Each reading takes it at
/// one spec's known time, so that spec, `later`, must know every row's
/// target at or after `earlier` does: a `prior_from` parent hands its
/// coefficients over as it learns, so it is `later` and the child
/// `earlier`; a `seqtest` counts a side's residual when it learns it
/// itself, so the test is `later` and the side `earlier`.
///
/// Known times are compared through their delays, as differences of clock
/// values, never as sums: an `embargo` against an `embargo` on the same
/// clock, a duration's integer nanoseconds against the other's, and a
/// `label_clock` only against the same column, since two columns of label
/// times cannot be compared before the rows arrive.
fn known_no_earlier(later: &Spec, earlier: &Spec) -> Result<(), Earlier> {
    if let Some(el) = &earlier.label_clock {
        let same = later
            .label_clock
            .as_ref()
            .is_some_and(|ll| ll.column() == el.column());
        if !same || later.clock != earlier.clock {
            return Err(Earlier::LabelClock);
        }
    }
    let Some(ee) = &earlier.embargo else {
        return Ok(());
    };
    let Some(le) = &later.embargo else {
        return Err(Earlier::NoEmbargo);
    };
    if later.clock != earlier.clock {
        return Err(Earlier::Clock);
    }
    if le.is_duration() != ee.is_duration() {
        return Err(Earlier::Units);
    }
    if shorter_delay(le, ee) {
        return Err(Earlier::Shorter);
    }
    if row_embargo_passes_sooner(earlier, later) {
        return Err(Earlier::RowsPassSooner);
    }
    Ok(())
}

/// Where two specs with an `embargo` on one clock count it on delay
/// clocks that run differently (review 2026-12-11, GAP-03), each
/// difference as `"{key} is {later's} on {later} and {earlier's} on
/// {earlier}"`. Comparing the two delays says nothing unless they are
/// counted on the same clock, the same function of the rows. On a clock
/// column the delay is counted on the elapsed clock: a session change
/// where the clock restarts steps it by `session_gap`, and a step back
/// that `restart_after_step_back` or `on_step_back` resets on starts it
/// over. Without one it counts the group's rows, and a row of weight 0
/// counts in no clock, so the weight column is part of it too. On a clock
/// a row of weight 0 only waits for the next row to release a label known
/// by then, so there the weight does not move the time a label is known.
fn delay_clocks_differ(later: &Spec, earlier: &Spec) -> Vec<String> {
    use super::new_bank::{shown, shown_gap, shown_span};
    let mut keys = vec![
        ("session", shown(&later.session), shown(&earlier.session)),
        (
            "session_gap",
            shown_gap(&later.session_gap),
            shown_gap(&earlier.session_gap),
        ),
        (
            "restart_after_step_back",
            shown_span(later.restart_after_step_back.as_ref()),
            shown_span(earlier.restart_after_step_back.as_ref()),
        ),
        (
            "on_step_back",
            shown(&later.on_step_back),
            shown(&earlier.on_step_back),
        ),
    ];
    if later.clock.is_none() {
        keys.push(("weight", shown(&later.weight), shown(&earlier.weight)));
    }
    keys.into_iter()
        .filter(|(_, l, e)| l != e)
        .map(|(key, l, e)| {
            format!(
                "{key} is {l} on {:?} and {e} on {:?}",
                later.name, earlier.name
            )
        })
        .collect()
}

/// A `prior_from` child whose `embargo` its parent counts on a delay clock
/// that runs another way (review 2026-12-11, GAP-03): the parent learns a
/// label at another time than the child may use it, sooner on some rows,
/// and passes it on in its coefficients. 2.1.0 took it, so a new bank
/// refuses it and a load is spared (`new_bank::refusals`).
pub(super) fn parent_counts_another_delay_clock(child: &Spec, parent: &Spec) -> Option<String> {
    let differ = delays_on_other_clocks(parent, child)?;
    let (c, p) = (&child.name, &parent.name);
    Some(format!(
        "spec {c:?}: child sets embargo={}, but prior_from={p:?} counts its embargo on a delay \
         clock that runs another way: {differ}. The two delays then pass at different times, \
         and the parent would learn a target before the child may and pass it on in its \
         coefficients. Give {p:?} the same {} as {c:?}.",
        shown_span(&child.embargo),
        delay_clock_keys(child)
    ))
}

/// A `seqtest` that counts its `embargo` on a delay clock that runs
/// another way than side `name`'s (review 2026-12-11, GAP-03): it would
/// count a trial before the side's label is released. Refused for a new
/// bank, spared by a load, as [`parent_counts_another_delay_clock`].
pub(super) fn test_counts_another_delay_clock(
    test: &Spec,
    role: &str,
    name: &str,
    side: &Spec,
) -> Option<String> {
    let differ = delays_on_other_clocks(test, side)?;
    let t = &test.name;
    Some(format!(
        "spec {t:?}: seqtest {role} = {name:?} sets embargo={}, but {t:?} counts its embargo \
         on a delay clock that runs another way: {differ}. The two delays then pass at \
         different times, and {t:?} would count a trial before its label is released. Give \
         {t:?} the same {} as {name:?}.",
        shown_span(&side.embargo),
        delay_clock_keys(side)
    ))
}

/// The differences [`delay_clocks_differ`] finds, joined, where `earlier`
/// has an `embargo` that `later` counts on one clock beside its own (every
/// other mismatch [`known_no_earlier`] refuses first). `None` where
/// `earlier` has no `embargo`: it learns no later than at the known time
/// its `label_clock` or its row gives, on the raw clock.
fn delays_on_other_clocks(later: &Spec, earlier: &Spec) -> Option<String> {
    if earlier.embargo.is_none()
        || later.embargo.is_none()
        || known_no_earlier(later, earlier).is_err()
    {
        return None;
    }
    let differ = delay_clocks_differ(later, earlier);
    (!differ.is_empty()).then(|| differ.join("; "))
}

/// The settings [`delay_clocks_differ`] compares, for a message's remedy.
fn delay_clock_keys(spec: &Spec) -> &'static str {
    if spec.clock.is_none() {
        "session, session_gap, restart_after_step_back, on_step_back and weight"
    } else {
        "session, session_gap, restart_after_step_back and on_step_back"
    }
}

/// Whether delay `a` is shorter than delay `b`, two of one kind: two
/// durations by their integer nanoseconds, two numbers as numbers.
fn shorter_delay(a: &Span, b: &Span) -> bool {
    match (a, b) {
        (Span::Duration(a), Span::Duration(b)) => a.nanos < b.nanos,
        _ => a.value() < b.value(),
    }
}

/// [`known_no_earlier`] for a `prior_from` edge: the parent learns each
/// target no earlier than the child may use it.
fn check_delay_causality(child: &Spec, parent: &Spec) -> Result<(), String> {
    let Err(why) = known_no_earlier(parent, child) else {
        return Ok(());
    };
    let (c, p) = (&child.name, &parent.name);
    Err(match why {
        Earlier::LabelClock => format!(
            "spec {c:?}: child uses label_clock={:?} (clock={:?}), but prior_from={p:?} uses \
             label_clock={:?} (clock={:?}), which would leak future targets into the child. \
             Give both specs the same clock and label_clock.",
            child.label_clock.as_ref().map_or("", |l| l.column()),
            child.clock,
            parent.label_clock.as_ref().map(|l| l.column()),
            parent.clock
        ),
        Earlier::NoEmbargo => format!(
            "spec {c:?}: child sets embargo={}, but prior_from={p:?} has no embargo, which \
             would leak future targets into the child. Give {p:?} embargo >= {} on the same \
             clock.",
            shown_span(&child.embargo),
            shown_span(&child.embargo)
        ),
        Earlier::Clock => format!(
            "spec {c:?}: child sets embargo={} on clock={:?}, but prior_from={p:?} uses \
             clock={:?}. Give parent and child the same clock column so their embargoes can \
             be compared.",
            shown_span(&child.embargo),
            child.clock,
            parent.clock
        ),
        Earlier::Units => format!(
            "spec {c:?}: child embargo={} and prior_from={p:?} embargo={} use \
             incompatible units. Give both embargoes in the same units.",
            shown_span(&child.embargo),
            shown_span(&parent.embargo)
        ),
        Earlier::Shorter => format!(
            "spec {c:?}: child sets embargo={}, but prior_from={p:?} has shorter \
             embargo={}, which would leak future targets into the child. Increase {p:?}'s \
             embargo to at least {}.",
            shown_span(&child.embargo),
            shown_span(&parent.embargo),
            shown_span(&child.embargo)
        ),
        Earlier::RowsPassSooner => format!(
            "spec {c:?}: child sets embargo={} in rows of its group {:?}, but \
             prior_from={p:?} counts its embargo in rows of {}, which pass sooner, so the \
             parent would learn a target before the child may and pass it on in its \
             coefficients. Give {p:?} group={:?}, or give both specs a clock and the \
             embargo in its units.",
            shown_span(&child.embargo),
            child.group.as_deref().unwrap_or_default(),
            rows_counted_by(parent),
            child.group.as_deref().unwrap_or_default()
        ),
    })
}

/// A spec's `embargo` as a message shows it.
fn shown_span(span: &Option<Span>) -> String {
    span.as_ref().map(Span::to_string).unwrap_or_default()
}

/// Whether `counting`'s row embargo can pass before `waiting`'s does when
/// both are set to the same value. Without a clock an embargo counts the
/// rows of its spec's group, so one counted over the whole bank, or over
/// another grouping, passes sooner than one counted in the rows of a single
/// group of `waiting`'s, which is a subset of them; on a clock the embargo
/// is time, the same for every group. A grouped `counting` under a pooled
/// `waiting` passes no sooner: its group's rows are a subset of the bank's.
fn row_embargo_passes_sooner(waiting: &Spec, counting: &Spec) -> bool {
    counting.clock.is_none() && waiting.group.is_some() && counting.group != waiting.group
}

/// The rows a spec's row embargo counts, for an error message.
fn rows_counted_by(spec: &Spec) -> String {
    spec.group
        .as_deref()
        .map_or_else(|| "the whole bank".to_string(), |g| format!("group {g:?}"))
}

/// Enforce that a `seqtest` comparing `side` (its `role`, `a` or `b`, naming
/// `name`) counts no trial before the side's label is released. The side
/// writes its residual on the row it scores, but under an `embargo` or a
/// `label_clock` that residual needs a label nobody running live has yet:
/// counting it at the row lets the test cross earlier than a live run could
/// act on. The test's own `embargo` / `label_clock` holds each trial until
/// its release, so it must delay at least as long as the side does:
/// [`known_no_earlier`] with the test as the later spec.
fn check_compare_causality(test: &Spec, role: &str, name: &str, side: &Spec) -> Result<(), String> {
    let Err(why) = known_no_earlier(test, side) else {
        return Ok(());
    };
    let t = &test.name;
    let se = shown_span(&side.embargo);
    let te = shown_span(&test.embargo);
    Err(match why {
        Earlier::LabelClock => {
            let sl = side.label_clock.as_ref().map_or("", |l| l.column());
            format!(
                "spec {t:?}: seqtest {role} = {name:?} uses label_clock={sl:?} (clock={:?}), so \
                 its residual on a row needs a label that arrives only at that label time, but \
                 {t:?} uses label_clock={:?} (clock={:?}) and would count the trial before \
                 then, earlier than a live run could act on it. Give {t:?} label_clock={sl:?} \
                 and clock={:?}, as {name:?} has.",
                side.clock,
                test.label_clock.as_ref().map(|l| l.column()),
                test.clock,
                side.clock
            )
        }
        Earlier::NoEmbargo => format!(
            "spec {t:?}: seqtest {role} = {name:?} sets embargo={se}, so its residual on a \
             row needs a label released only {se} later, but {t:?} has no embargo and would \
             count the trial at the row, earlier than a live run could act on it. Set \
             {t:?}'s embargo to at least {se}, on the same clock as {name:?}."
        ),
        Earlier::Clock => format!(
            "spec {t:?}: seqtest {role} = {name:?} sets embargo={se} on clock={:?}, but \
             {t:?} uses clock={:?}, so the two delays cannot be compared. Give {t:?} the \
             clock of {name:?} and an embargo of at least {se}.",
            side.clock, test.clock
        ),
        Earlier::Units => format!(
            "spec {t:?}: embargo={te} and seqtest {role} = {name:?}'s embargo={se} use \
             incompatible units. Give {t:?} an embargo of at least {se}, in the same units."
        ),
        Earlier::Shorter => format!(
            "spec {t:?}: seqtest {role} = {name:?} sets embargo={se}, but {t:?} has the \
             shorter embargo={te} and would count each trial before its label is released, \
             earlier than a live run could act on it. Set {t:?}'s embargo to at least {se}."
        ),
        // Without a clock an embargo counts the group's rows: a test pooled
        // over a side's groups would count bank rows and release early.
        Earlier::RowsPassSooner => format!(
            "spec {t:?}: seqtest {role} = {name:?} sets embargo={se} in rows of its group \
             {:?}, but {t:?} counts its embargo in rows of {}, which pass sooner, so it \
             would count a trial before its label is released. Give {t:?} group={:?}, or \
             give both specs a clock and the embargo in its units.",
            side.group.as_deref().unwrap_or_default(),
            rows_counted_by(test),
            side.group.as_deref().unwrap_or_default()
        ),
    })
}

/// Extract a dynamic `coef_prior` `List(Float64)` column into `PriorRows` in
/// the chunk's row order (`pre` empty for strict zero lookahead, `post`
/// populated), which each stream reads through its runs' rows.
pub(super) fn extract_prior_column(
    chunk: &ArrowChunk,
    spec: &Spec,
    scoring: bool,
) -> PolarsResult<Option<PriorRows>> {
    let Some(col_name) = spec.model.coef_prior_column() else {
        return Ok(None);
    };
    let n = chunk.height();
    let m = spec.m();
    let k_total = spec.k() + usize::from(spec.fit_intercept);
    let width = m * k_total;
    if scoring && !chunk.has(col_name) {
        return Ok(None);
    }
    let arr = chunk.list_f64(spec, "coef_prior", col_name)?;
    let offsets = arr.offsets().as_slice();
    let values_any = arr.values().as_any();
    let values = values_any.downcast_ref::<Float64Array>().ok_or_else(|| {
        polars_err!(InvalidOperation:
            "spec {:?}: coef_prior column {:?} does not hold Float64 list elements. Cast the \
             column to List(Float64).",
            spec.name, col_name
        )
    })?;
    let val_slice = values.values().as_slice();
    let val_valid = values.validity();
    let list_valid = arr.validity();

    let mut post_chunk = vec![f64::NAN; n * width];
    for r in 0..n {
        if list_valid.is_some_and(|v| !v.get_bit(r)) {
            continue;
        }
        let start = offsets[r] as usize;
        let end = offsets[r + 1] as usize;
        let len = end - start;
        let dst = &mut post_chunk[r * width..(r + 1) * width];
        if len == width {
            for (i, slot) in dst.iter_mut().enumerate() {
                let idx = start + i;
                if val_valid.is_none_or(|v| v.get_bit(idx)) {
                    *slot = val_slice[idx];
                }
            }
        } else if len == k_total && m > 1 {
            // Broadcast a single k_total vector across all targets.
            for j in 0..m {
                for i in 0..k_total {
                    let idx = start + i;
                    if val_valid.is_none_or(|v| v.get_bit(idx)) {
                        dst[j * k_total + i] = val_slice[idx];
                    }
                }
            }
        } else {
            let expected = if m == 1 {
                format!("{k_total}")
            } else {
                format!("{k_total} or {width}")
            };
            polars_bail!(ShapeMismatch:
                "spec {:?}: coef_prior column {:?} has {} entries at row {} (counting from 0), \
                 but expected {} ({}). Provide one vector of length {} per row.",
                spec.name,
                col_name,
                len,
                chunk.rows().at(r),
                expected,
                if spec.fit_intercept {
                    "intercept first, then features"
                } else {
                    "one per feature"
                },
                expected
            );
        }
    }
    Ok(Some(PriorRows {
        width,
        pre: Vec::new(),
        post: post_chunk,
        stale: Vec::new(),
    }))
}

/// Mark the rows of a chunk whose column `coef_prior` is applied nowhere,
/// under `label_clock` (review 2026-12-11, GAP-01), and return the newest
/// label time through the chunk. `labels` are in `layout` order, `prior`'s
/// rows in the chunk's; `latest` is the newest label time of the rows
/// before the chunk.
///
/// A row's value is the prior after that row. Fed from a fit that learns
/// with no delay, it holds the target of that row and of every row before
/// it in the bank, of any group, and so is known only once all of their
/// labels are: at the latest of their label times. The row is learned at
/// its own label time or after, so its value is known then exactly when
/// no row before it has a later label time; a tie is known at once, as
/// two labels of one time are learned together. Any other row is learned
/// with the prior already in place, which a row learned before it applied
/// when all it held was known. A row whose label never arrives is never
/// learned, and moves nothing.
///
/// Under one delay for every row on a clock that does not step back, each
/// row's label time is the latest yet, so every value is applied as
/// before; the rows marked are only those a label time per row lets a
/// later row's label overtake.
pub(super) fn mark_stale_priors(
    prior: &mut PriorRows,
    labels: &LabelTimes,
    layout: Layout<'_>,
    mut latest: Option<ClockValue>,
) -> Option<ClockValue> {
    let n = prior.post.len() / prior.width.max(1);
    let place: Option<Vec<usize>> = layout.map(|perm| {
        let mut inv = vec![0; perm.len()];
        for (j, &r) in perm.iter().enumerate() {
            inv[r] = j;
        }
        inv
    });
    let mut stale = Vec::new();
    for r in 0..n {
        let Some(l) = labels.at(place.as_ref().map_or(r, |p| p[r])) else {
            continue;
        };
        if latest.is_some_and(|m| l.is_before(m)) {
            if stale.is_empty() {
                stale.resize(n, false);
            }
            stale[r] = true;
        } else {
            latest = Some(l);
        }
    }
    prior.stale = stale;
    latest
}

impl super::Bank {
    /// [`super::Bank::latest_label`] from a file: its own figure, or, from a
    /// file written before it (schema 73 and earlier), the newest label
    /// time its spec's held rows keep (review 2026-12-11, F6). A row
    /// already learned had its label by the clock of the row that released
    /// it, so a later row whose label time is before that row's is learned
    /// in place, after it, and its value then holds no label that is not
    /// known: only the rows still held can make a later value early.
    pub(super) fn restore_latest_label(
        &mut self,
        saved: &[(usize, ClockValue)],
    ) -> Result<(), String> {
        for &(si, l) in saved {
            let Some(slot) = self.latest_label.get_mut(si) else {
                return Err(format!(
                    "state file: it is damaged, since the newest label time it keeps names spec \
                     {si} (counting from 0), and it has {} specs. Load an undamaged copy of the \
                     state file, or rebuild it from its input.",
                    self.specs.len()
                ));
            };
            *slot = Some(l);
        }
        for (si, spec) in self.specs.iter().enumerate() {
            if self.latest_label[si].is_some()
                || spec.label_clock.is_none()
                || spec.model.coef_prior_column().is_none()
            {
                continue;
            }
            self.latest_label[si] = self.states[si]
                .values()
                .flat_map(|s| s.persisted.pending.iter())
                .filter_map(|r| r.label)
                .reduce(|a, b| if a.is_before(b) { b } else { a });
        }
        Ok(())
    }
}

/// Scatter a parent spec's per-task [`ParentCapture`] buffers into its
/// priors in the chunk's row order (`n * width` each), which every child
/// reads as they are.
pub(super) fn scatter_parent_captures(
    captures: &[ParentCapture],
    n: usize,
    width: usize,
) -> PriorRows {
    let mut pre = vec![f64::NAN; n * width];
    let mut post = vec![f64::NAN; n * width];
    for cap in captures {
        debug_assert_eq!(cap.width, width);
        for (ri, &row) in cap.rows.iter().enumerate() {
            let src_off = ri * width;
            let dst_off = row * width;
            pre[dst_off..dst_off + width].copy_from_slice(&cap.pre[src_off..src_off + width]);
            post[dst_off..dst_off + width].copy_from_slice(&cap.post[src_off..src_off + width]);
        }
    }
    PriorRows {
        width,
        pre,
        post,
        stale: Vec::new(),
    }
}

/// For `&self` scoring (`Bank::predict`), collect a parent spec's live ready
/// coefficients for every row `0..n` in chunk order without mutating state.
pub(super) fn collect_live_parent_prior(
    parent_spec: &Spec,
    parent_states: &Streams,
    parent_groups: &Groups<'_>,
    upstream_pre: Option<&PriorRows>,
    n: usize,
) -> PriorRows {
    let m = parent_spec.m();
    let k_total = parent_spec.k() + usize::from(parent_spec.fit_intercept);
    let width = m * k_total;
    let mut pre = vec![f64::NAN; n * width];
    let min_settled = parent_spec.min_settled_frac_or_default();
    let max_infl = parent_spec.max_error_inflation_or_default();
    let mut tn = Vec::new();
    let mut coef_buf = vec![f64::NAN; width];
    for (key, rows) in parent_groups.iter() {
        if let Some(at) = place_of(parent_states, key) {
            let stream = &parent_states[at];
            if let Some((_, model)) = stream.first_model() {
                let settled = stream.first_settled();
                let upstream = upstream_pre.filter(|u| !u.pre.is_empty());
                // The upstream prior a parent that has learned nothing
                // forwards is the row's own, as the learning path's capture
                // takes it: a grandparent grouped by a key that splits this
                // parent's group gives its rows different priors (review
                // 584, P5-12). Without one, every row reads the same.
                if let Some(u) = upstream {
                    for &r in rows {
                        let up = u.pre.get(r * width..(r + 1) * width);
                        write_ready_coefs(
                            model,
                            m,
                            k_total,
                            stream.min_weight_floors(),
                            min_settled,
                            settled,
                            max_infl,
                            up,
                            &mut tn,
                            &mut coef_buf,
                        );
                        pre[r * width..(r + 1) * width].copy_from_slice(&coef_buf);
                    }
                } else {
                    write_ready_coefs(
                        model,
                        m,
                        k_total,
                        stream.min_weight_floors(),
                        min_settled,
                        settled,
                        max_infl,
                        None,
                        &mut tn,
                        &mut coef_buf,
                    );
                    for &r in rows {
                        pre[r * width..(r + 1) * width].copy_from_slice(&coef_buf);
                    }
                }
            }
        } else if let Some(up_rows) = upstream_pre
            && !up_rows.pre.is_empty()
            && parent_spec.model.has_dynamic_prior()
            && parent_spec.min_periods_or_default() == 0.0
        {
            // Unseen intermediate parent in a 3-level hierarchy forwards its
            // own upstream parent's live coefficients.
            for &r in rows {
                let s = r * width;
                pre[r * width..(r + 1) * width].copy_from_slice(&up_rows.pre[s..s + width]);
            }
        }
    }
    PriorRows {
        width,
        pre,
        post: Vec::new(),
        stale: Vec::new(),
    }
}
