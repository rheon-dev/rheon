//! `drop_groups(before=)`: forget every group a clock has left behind, in
//! one call, for a chunk loop's sweep of groups that have gone quiet.

use super::drain::check_clock_dtype;
use super::*;

impl Bank {
    /// Forget every group whose last row's clock is before `before` -- in
    /// every spec that reads a clock, or in spec `spec` -- and return how
    /// many streams were dropped. A group is dropped exactly as
    /// [`Self::drop_groups`] drops it with `spec` given, spec by spec.
    ///
    /// The comparison is strict: a group whose last row is at `before` is
    /// kept. A drain ([`Self::drain_to`]) moves the clock the next row is
    /// measured from, but it is no row of the group, so it keeps no group
    /// alive: a loop that drains each cycle and then sweeps drops the groups
    /// silent for longer than its cut-off. A row of weight 0 moves the clock
    /// nowhere, so such a row does not keep a group alive either; a row the
    /// null policy skipped does move it. A group that has
    /// no last clock yet, every row it was routed having weighed 0, has
    /// nothing to be before `before` and is kept; [`Self::drop_groups`] by
    /// key removes it. A temporal clock is compared in the integer
    /// nanoseconds the stream keeps it in, exactly, and an integer clock as
    /// integers.
    ///
    /// With no `spec`, a spec with no clock column has no clock to compare
    /// and is left as it is (as [`Self::drain_to`] leaves it); a bank with
    /// none that reads a clock refuses the call.
    ///
    /// Every refusal is made before any group is dropped.
    ///
    /// # Errors
    ///
    /// `ComputeError`: a broken bank (see [`Self::is_broken`]), a `spec`
    /// out of range or without a clock column, no spec with a clock column,
    /// or a `before` that is not finite. A wrong-type error: `before` is not
    /// of the type of a selected spec's clock column.
    pub fn drop_groups_before(
        &mut self,
        before: ClockValue,
        spec: Option<usize>,
    ) -> PolarsResult<usize> {
        const WHO: &str = "drop_groups(before=)";
        self.refuse_if_broken()?;
        if let Some(si) = spec {
            if si >= self.specs.len() {
                polars_bail!(ComputeError: "{}", spec_index_out_of_range(si, self.specs.len()));
            }
            if self.specs[si].clock.is_none() {
                polars_bail!(ComputeError:
                    "spec {:?}: {WHO} compares a clock, and this spec has no clock column \
                     (its clock counts rows). Drop its groups by key with drop_groups(keys).",
                    self.specs[si].name
                );
            }
        }
        if let ClockValue::F64(x) = before
            && !x.is_finite()
        {
            polars_bail!(ComputeError:
                "{WHO}: before is {x}, which is not a finite clock value. Pass a finite number."
            );
        }
        let selected: Vec<usize> = (0..self.specs.len())
            .filter(|&si| spec.map_or(self.specs[si].clock.is_some(), |s| s == si))
            .collect();
        if selected.is_empty() {
            polars_bail!(ComputeError:
                "{WHO}: no spec in this bank reads a clock column, so there is no clock to \
                 compare. Drop groups by key with drop_groups(keys)."
            );
        }
        for &si in &selected {
            check_clock_dtype(
                WHO,
                &self.specs[si],
                self.clock_dtypes[si].as_ref(),
                before,
                false,
            )?;
        }
        let mut dropped = 0;
        for si in selected {
            let keys: Vec<GroupKey> = self.states[si]
                .iter()
                .filter(|(_, stream)| {
                    stream
                        .persisted
                        .clock
                        .last_row_clock()
                        .is_some_and(|last| last.is_before(before))
                })
                .map(|(key, _)| key.clone())
                .collect();
            dropped += self
                .drop_groups(&keys, Some(si))
                .map_err(|e| polars_err!(ComputeError: "{e}"))?;
        }
        Ok(dropped)
    }
}
