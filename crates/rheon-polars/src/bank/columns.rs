//! The columns a bank's specs read alike, gathered once a chunk.
//!
//! Specs that group by one column share its partition
//! ([`super::groups::shared_group_indices`]), and the clock, the session's
//! hashes and the weight they read from it are the same numbers in the same
//! order for each, so each is gathered once and shared (review 2026-12-05,
//! PERF-08 (2)).

use super::*;

/// The columns read alike by every spec of a partition that names them --
/// the clock, the session's hashes and the weight -- gathered into the
/// partition's layout once, where two specs or more read one, and shared
/// (review 2026-12-05, PERF-08 (2): a bank of `S` specs on one group column
/// gathered each `S` times). Keyed by the partition and the column.
#[derive(Default)]
pub(super) struct SharedCols {
    pub(super) clock: HashMap<(usize, Option<String>), Arc<ClockCol>>,
    pub(super) session: HashMap<(usize, String), Arc<[u64]>>,
    pub(super) weight: HashMap<(usize, String), Arc<[f64]>>,
}

impl SharedCols {
    /// The columns two specs or more of one partition read, each gathered
    /// once, by the first spec that reads it, which a refusal names.
    pub(super) fn of(
        chunk: &ArrowChunk,
        specs: &[Spec],
        part_of: &[usize],
        layouts: &[Layout<'_>],
        scoring: bool,
    ) -> PolarsResult<Self> {
        enum Job {
            Clock(usize),
            Session(usize, String),
            Weight(usize, String),
        }
        let mut seen: HashMap<(u8, usize, Option<String>), (usize, usize)> = HashMap::new();
        for (si, spec) in specs.iter().enumerate() {
            let u = part_of[si];
            let mut note = |role: u8, name: Option<String>| {
                seen.entry((role, u, name)).or_insert((si, 0)).1 += 1;
            };
            if spec.clock.is_some() {
                note(0, spec.clock.clone());
            }
            if let Some(c) = &spec.session
                && !(scoring && !chunk.has(c))
            {
                note(1, Some(c.clone()));
            }
            if let Some(c) = &spec.weight
                && !scoring
            {
                note(2, Some(c.clone()));
            }
        }
        let mut jobs: Vec<Job> = seen
            .into_iter()
            .filter(|(_, (_, count))| *count > 1)
            .map(|((role, _, name), (si, _))| match role {
                0 => Job::Clock(si),
                1 => Job::Session(si, name.expect("a session column")),
                _ => Job::Weight(si, name.expect("a weight column")),
            })
            .collect();
        // Made in spec order, the clock first, so a refusal names the same
        // spec and column every call.
        jobs.sort_by_key(|j| match j {
            Job::Clock(si) => (*si, 0),
            Job::Session(si, _) => (*si, 1),
            Job::Weight(si, _) => (*si, 2),
        });
        enum Made {
            Clock(usize, Option<ClockCol>),
            Session(usize, String, Vec<u64>),
            Weight(usize, String, Vec<f64>),
        }
        // Every job runs, and the first refused in that order is named.
        let made = map_maybe_par::<_, _, Vec<PolarsResult<Made>>>(&jobs, par(), |j| match j {
            Job::Clock(si) => Ok(Made::Clock(
                *si,
                clock_column(chunk, &specs[*si], layouts[*si])?,
            )),
            Job::Session(si, c) => {
                let a = chunk.str(&specs[*si], "session", c)?;
                Ok(Made::Session(
                    *si,
                    c.clone(),
                    session_hashes(a, layouts[*si]),
                ))
            }
            Job::Weight(si, c) => Ok(Made::Weight(
                *si,
                c.clone(),
                weight_column(chunk, &specs[*si], c, layouts[*si])?,
            )),
        });
        let mut shared = Self::default();
        for m in made {
            match m? {
                Made::Clock(si, Some(c)) => {
                    shared
                        .clock
                        .insert((part_of[si], specs[si].clock.clone()), Arc::new(c));
                }
                Made::Clock(_, None) => {}
                Made::Session(si, c, h) => {
                    shared.session.insert((part_of[si], c), h.into());
                }
                Made::Weight(si, c, v) => {
                    shared.weight.insert((part_of[si], c), v.into());
                }
            }
        }
        Ok(shared)
    }
}

/// A spec's clock column in `layout` order, a value no clock can hold
/// refused by row; `None` for a spec without a clock.
pub(super) fn clock_column(
    chunk: &ArrowChunk,
    spec: &Spec,
    layout: Layout<'_>,
) -> PolarsResult<Option<ClockCol>> {
    let Some(c) = &spec.clock else {
        return Ok(None);
    };
    // A temporal clock arrives as nanoseconds and a numeric one as
    // numbers: which, is a question about the source column, settled
    // where the chunk is built (`crate::arrow`, docs/records/TESTING-LOG.md T-E10).
    // A clock with no value has no defined delta either way, so a null
    // -- a NaN in the numeric form, with inf -- is refused by row. So is
    // a float past `1e100` in magnitude (`usable_clock`, task 657): the
    // span between two such values can pass the largest double.
    let bad = |j: usize| {
        polars_err!(ComputeError:
            "spec {:?}: clock column {:?} has a null, NaN or infinite value at row {} \
             (counting from 0), and a clock needs a value on every row. Drop the rows with \
             no clock value, or fill them, before the bank reads them.",
            spec.name, c, chunk.rows().at(source_row(layout, j))
        )
    };
    // An integer column's values in the stream's row order, a null
    // refused by row.
    let gather_i64 = |a: &polars_arrow::array::Int64Array| -> PolarsResult<Vec<i64>> {
        let values = a.values().as_slice();
        if let Some(validity) = a.validity().filter(|v| v.unset_bits() > 0) {
            let n = layout.map_or(values.len(), <[usize]>::len);
            let source = |j: usize| layout.map_or(j, |perm| perm[j]);
            if let Some(j) = (0..n).find(|&j| !validity.get_bit(source(j))) {
                return Err(bad(j));
            }
        }
        Ok(match layout {
            Some(perm) => perm.iter().map(|&i| values[i]).collect(),
            None => values.to_vec(),
        })
    };
    Ok(Some(match chunk.clock(spec, c)? {
        ClockArray::F64(a) => {
            let values = f64_values(a);
            let v: Vec<f64> = match layout {
                Some(perm) => perm.iter().map(|&i| values[i]).collect(),
                None => values.into_owned(),
            };
            // One compare a row, as the finiteness check alone was.
            if let Some(j) = v.iter().position(|&f| !usable_clock(f)) {
                if !v[j].is_finite() {
                    return Err(bad(j));
                }
                polars_bail!(ComputeError:
                    "spec {:?}: clock column {:?} has the value {} at row {} (counting from \
                     0), past 1e100 in magnitude, the largest a float clock may have: the \
                     span between two values past it can be too large for a float. Shift \
                     the clock by subtracting an origin, or rescale it, before the bank \
                     reads it.",
                    spec.name, c, crate::spec::num_label(v[j]),
                    chunk.rows().at(source_row(layout, j))
                );
            }
            ClockCol::F64(v)
        }
        ClockArray::Nanos(a) => ClockCol::Ns(gather_i64(a)?),
        // An integer clock, as its integers (task 200).
        ClockArray::I64(a) => ClockCol::I64(gather_i64(a)?),
        // An unsigned clock past what an `i64` holds is refused by
        // row: an integer clock is held as one (task 200), and a cast
        // to a double, which took it before, resolved 2048 there.
        ClockArray::U64(a) => {
            let n = layout.map_or(a.len(), <[usize]>::len);
            let source = |j: usize| layout.map_or(j, |perm| perm[j]);
            let mut v = Vec::with_capacity(n);
            for j in 0..n {
                let Some(x) = a.get(source(j)) else {
                    return Err(bad(j));
                };
                let Ok(x) = i64::try_from(x) else {
                    polars_bail!(ComputeError:
                        "spec {:?}: clock column {:?} has the value {} at row {} \
                         (counting from 0), above {}, the largest value an integer clock \
                         holds (an Int64's). Shift the clock by subtracting an origin, then \
                         cast it to Int64.",
                        spec.name, c, x, chunk.rows().at(source_row(layout, j)), i64::MAX
                    );
                };
                v.push(x);
            }
            ClockCol::I64(v)
        }
    }))
}

/// A spec's weight column `c` in `layout` order, a usable negative weight
/// refused by row: the reading every spec of the column makes alike.
pub(super) fn weight_column(
    chunk: &ArrowChunk,
    spec: &Spec,
    c: &str,
    layout: Layout<'_>,
) -> PolarsResult<Vec<f64>> {
    let v = f64_column(chunk, spec, "weight", c, layout)?;
    // A negative weight is never meaningful for a weighted mean, and
    // silently letting one through corrupts the accumulators (the EW
    // count and the per-target cross moments disagree about whether the
    // row happened). Non-finite weights are a different case, handled
    // uniformly with unusable features: NaN, ±inf and a magnitude past
    // `INPUT_BOUND` mean "no information for this row" and skip it
    // (docs/PLAN.md §3), so only a *usable* negative weight is an
    // error. A finite one past the bound is missing too, as the
    // README says: `-1e101` was refused here (task 278, D-WB).
    // So is one below `1e-100` in magnitude and not 0, which
    // `usable_weight` reads as one past the bound (task 657).
    if let Some(j) = v.iter().position(|&f| usable_weight(f) && f < 0.0) {
        polars_bail!(ComputeError:
            "spec {:?}: weight column {:?} has the value {} at row {} (counting \
             from 0), but a weight must be at least 0. Set the weight to 0 for a \
             row the model should predict without learning, or to null to skip \
             the row.",
            spec.name, c, v[j], chunk.rows().at(source_row(layout, j))
        );
    }
    Ok(v)
}

/// The weights a spec's own model refuses: `rcov` and `random_cut_forest`
/// take a weight of 0 or 1 only.
pub(super) fn check_kind_weights(
    chunk: &ArrowChunk,
    spec: &Spec,
    c: &str,
    v: &[f64],
    layout: Layout<'_>,
) -> PolarsResult<()> {
    // `rcov` sums returns over a block; a fractional weight has
    // no meaning there, so it takes a weight only as "this row
    // is a return" or "this row is not" (E57). A weight that is
    // not usable is missing, as everywhere else (task 278, D-WB).
    if matches!(spec.model, ModelKind::Rcov { .. })
        && let Some(j) = v
            .iter()
            .position(|&f| usable_weight(f) && f != 0.0 && f != 1.0)
    {
        polars_bail!(ComputeError:
            "spec {:?}: weight column {:?} has the value {} at row {} (counting \
             from 0), but rcov takes a weight of 0 or 1 only, since a realized \
             covariance sums returns rather than weighing them. Set the weight to 1 \
             on a row that is a return and to 0 on one that is not.",
            spec.name, c, v[j], chunk.rows().at(source_row(layout, j))
        );
    }
    if matches!(spec.model, ModelKind::RandomCutForest(_))
        && let Some(j) = v
            .iter()
            .position(|&f| usable_weight(f) && f != 0.0 && f != 1.0)
    {
        polars_bail!(ComputeError:
            "spec {:?}: weight column {:?} has the value {} at row {} (counting \
             from 0), but random_cut_forest takes a weight of 0 or 1 only, since each \
             tree inserts whole points into a bounded sample. Set the weight to 1 on \
             a row to insert and to 0 on a score-only row.",
            spec.name, c, v[j], chunk.rows().at(source_row(layout, j))
        );
    }
    Ok(())
}

/// Each row's session hash in `layout` order.
pub(super) fn session_hashes(a: &Utf8ViewArray, layout: Layout<'_>) -> Vec<u64> {
    gathered(a.iter().map(session_hash).collect(), layout)
}
