//! The bank's total (review 584, P5-4; the bounded-state policy's rule 2):
//! what one bank may hold in all, `max_total_bytes`, over every group of
//! every spec, the closed rows waiting and the notices not yet taken. A
//! group's own cap bounds nothing while the count of groups is the data's --
//! a key of order ids, or of days, makes a group a row or a day -- so the
//! total is the one cap that bounds memory.
//!
//! One accountant: a spec's groups are counted at the bytes a fresh group's
//! state takes (its settings' part, counted once a spec: the numbers as the
//! compact encoding writes them, and the settings-sized diagnostics at the
//! most they hold), and each group's parts the data sizes at the bytes
//! their own checks count ([`Stream::held_bytes`]: a hard window's
//! snapshots, a formula target's core, and a model whose rows grow its
//! state within its settings at its own figure), read after each chunk for
//! the groups it touched and kept as a running sum per spec, so a chunk
//! pays for its own groups and no other. These are the numbers' bytes, not
//! the heap's nor the file's (task 624: the file ran 0.7-2.5 times them on
//! the kinds whose rows grow their state, the heap 1.1-2.2 times). The fixed
//! part of a group the numbers do not hold, its stream's own inline struct,
//! its map slot and the allocations of its parts with their rounding, is
//! about 6-8 KB whatever the model, and is not counted: where the state is
//! small and the groups many, the heap ran 5.5 times the count for a grouped
//! `ewridge` on five features (1,326 counted bytes a group) and 27 times for
//! a `seqtest` (249), at 20 rows a group.
//!
//! A new group is admitted against the total before any row is learned, so
//! a chunk that would pass it is refused whole and the bank is left as it
//! was. A group's data-sized parts grow as its rows go in, each held to its
//! own cap; a chunk that takes the total past it is learned, and the next
//! chunk is refused, the bank still whole: the cap is a setting of the run,
//! not of the fit, so the bank saved then loads under a larger one.
//!
//! `max_total_bytes` is not set: 1 GiB, said in a notice at half of it and
//! at it, and refused only where the caller sets it. The bank's groups had
//! no total in rheon 2.0.0, and a minor release refuses no call the last one
//! ran (`docs/VERSIONS.md`); the next major refuses at the default.

use super::*;

/// Initialize `rheon_core`'s physical-memory ceiling once per process so
/// fallible reservations refuse impossible counts before overcommitting
/// virtual memory (e.g., jemalloc `mmap` on macOS).
pub fn init_host_memory() {
    static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const std::ffi::c_char,
                    oldp: *mut std::ffi::c_void,
                    oldlenp: *mut usize,
                    newp: *mut std::ffi::c_void,
                    newlen: usize,
                ) -> std::ffi::c_int;
            }
            let mut mem: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            // SAFETY: `hw.memsize` is a standard macOS sysctl returning a
            // single `u64` physical memory byte count into `mem`.
            let rc = unsafe {
                sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    std::ptr::from_mut(&mut mem).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && len == std::mem::size_of::<u64>() && mem > 0 {
                rheon_core::cap_words::set_host_memory_bytes(mem);
            }
        }
    });
}

/// What a bank may hold in all, and what it holds. Not state: the cap is the
/// caller's, given again on a load, and the sums are read again from the
/// groups a load restores.
#[derive(Debug, Clone, Default)]
pub(crate) struct Total {
    /// `max_total_bytes` as the caller set it; `None` for the default,
    /// which only notices.
    pub cap: Option<f64>,
    /// Per spec, the bytes a fresh group's state takes.
    pub fixed: Vec<u64>,
    /// Per spec, the bytes its groups' data-sized parts held after their
    /// last chunk: what the refusal weighs a spec by beside its groups'
    /// fixed bytes.
    pub held: Vec<u64>,
    /// The bytes of the closed rows waiting to be read.
    pub closed: u64,
    /// Whether the notice at half of the cap was said; once a bank.
    pub half_said: bool,
    /// Whether the notice at the default cap was said; once a bank.
    pub default_said: bool,
    /// Per spec, whether a group's held rows were said past the default cap
    /// a group's state is held to; once a spec.
    pub held_said: Vec<bool>,
}

/// Counting `io::Write` sink so `fresh_group_bytes` measures the compact
/// encoded size without allocating a serialized `Vec<u8>` buffer.
struct ByteCount(u64);

impl std::io::Write for ByteCount {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len() as u64);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Fixed pre-allocated bytes for model kinds whose `new()` allocates large
/// count-sized arrays up front (`half_space_trees`, `hmm`, `ar`, `vector_ar`),
/// computed analytically from settings without building or cloning a model.
fn analytic_large_model_bytes(spec: &Spec) -> Option<u64> {
    let instances = spec.decays().map_or(1, |d| d.len()) as u64;
    let one = match &spec.model {
        ModelKind::HalfSpaceTrees(_) => crate::spec::half_space_trees_cfg(spec, 0, 0)
            .ok()
            .map(|c| c.state_bytes())?,
        ModelKind::Hmm {
            k,
            smooth_lag,
            exog_tvtp,
            targets,
            order,
            learn,
            ..
        } => {
            let chain = if targets.is_some() {
                let order = order.unwrap_or(0);
                let m = usize::from(spec.fit_intercept) + spec.k() + order;
                let learn = learn.unwrap_or(true);
                rheon_core::Hmm::regression_bytes(*k, m, order, learn, learn && exog_tvtp.is_none())
            } else {
                rheon_core::Hmm::chain_bytes(*k, spec.k())
            };
            let smooth = smooth_lag.map_or(0, |l| {
                usize::try_from(l).map_or(u64::MAX, |lag| {
                    rheon_core::Hmm::smoother_bytes(*k, lag, exog_tvtp.is_some())
                })
            });
            chain.saturating_add(smooth)
        }
        ModelKind::Ar { .. } => {
            let decay = spec
                .decays()
                .ok()
                .and_then(|d| d.into_iter().next())
                .map_or(rheon_core::Decay::Lam(1.0), |(_, d)| d);
            crate::stream::ar_cfg(spec, decay)
                .ok()
                .map(|c| rheon_core::Ar::state_bytes(&c))?
        }
        ModelKind::VectorAr(_) => {
            let decay = spec
                .decays()
                .ok()
                .and_then(|d| d.into_iter().next())
                .map_or(rheon_core::Decay::Lam(1.0), |(_, d)| d);
            crate::spec::vector_ar_cfg(spec, decay)
                .ok()
                .map(|c| rheon_core::VectorAr::state_bytes(&c))?
        }
        _ => return None,
    };
    Some(one.saturating_mul(instances))
}

/// The bytes a fresh group of `spec` takes: its state's numbers as the
/// compact encoding writes them (the file adds each field's name), and the
/// parts its settings size at the most they hold -- the robust standard
/// errors' sketches, the feature KS rings, ARCH LM's and White's sums, the
/// lags and systems a count sizes -- which a fresh state holds before they
/// fill (task 624). The rows `max_held_rows` holds are counted as they are
/// held, with the parts the data sizes.
pub(super) fn fresh_group_bytes(spec: &Spec) -> u64 {
    // Skip allocating and cloning a multi-megabyte fresh model when its fixed
    // size is already known analytically from settings (`CAP-01`).
    const ANALYTIC_FROM: u64 = 1 << 20;
    let fresh = match analytic_large_model_bytes(spec) {
        Some(bytes) if bytes >= ANALYTIC_FROM => bytes,
        _ => Stream::new_for(spec, 0)
            .ok()
            .and_then(|s| {
                let mut count = ByteCount(0);
                rmp_serde::encode::write(&mut count, &s.save()).ok()?;
                Some(count.0)
            })
            .unwrap_or(0),
    };
    spec.settings_parts()
        .iter()
        .filter(|&&(what, _)| what != "max_held_rows")
        .map(|&(_, b)| b)
        .fold(fresh, u64::saturating_add)
        // The fresh state holds a windowed `marginal`'s origin already.
        .saturating_sub(spec.window_origin_counted())
}

/// Validate `max_total_bytes` before constructing or loading a bank.
pub(crate) fn check_total_cap(cap: Option<f64>) -> Result<(), String> {
    if let Some(c) = cap
        && (c.is_nan() || c <= 0.0)
    {
        return Err(format!(
            "bank: max_total_bytes must be a number of bytes above 0, or inf for no bound, \
             but it is {c}. Give the bytes the bank may hold in all, or leave it out for 1 \
             GiB."
        ));
    }
    Ok(())
}

/// Check every byte cap in `specs` against `total` (1 GiB where `None`, no
/// bound under `inf`) before any model is allocated.
pub(crate) fn check_specs_caps_within(specs: &[Spec], total: Option<f64>) -> Result<(), String> {
    for spec in specs {
        let caps = [
            spec.max_state_bytes,
            spec.model.model_max_state_bytes(),
            spec.drift_options.as_ref().and_then(|d| d.max_state_bytes),
        ];
        let words = [
            "max_state_bytes",
            "max_state_bytes",
            "drift_options' max_state_bytes",
        ];
        for (cap, what) in caps.into_iter().zip(words) {
            if let Some(c) = cap {
                rheon_core::check_cap_within_total(
                    &format!("bank: spec {:?}", spec.name),
                    what,
                    c,
                    total,
                )?;
            }
        }
    }
    Ok(())
}

/// The bytes a closed row waiting takes, as the file writes it: counted
/// as written, as [`fresh_group_bytes`] counts, so the two share one
/// encoder's code and no buffer is made.
pub(super) fn closed_row_bytes(row: &ClosedRow) -> u64 {
    let mut count = ByteCount(0);
    rmp_serde::encode::write(&mut count, row).map_or(0, |()| count.0)
}

/// A stream's data-sized parts and its hard window's snapshots.
pub(super) fn stream_held(stream: &Stream) -> u64 {
    stream.held_bytes().saturating_add(
        stream
            .models
            .iter()
            .map(|(_, m)| m.window_bytes())
            .fold(0, u64::saturating_add),
    )
}

impl Bank {
    /// The `max_total_bytes` given ([`Self::set_max_total_bytes`]).
    #[must_use]
    pub fn max_total_bytes(&self) -> Option<f64> {
        self.total.cap
    }

    /// `max_total_bytes`: what the bank may hold in all, in bytes, `inf`
    /// for no bound; `None` for the default of 1 GiB, which only notices. A
    /// setting of the run, not of the fit: a state file does not carry it,
    /// and a loaded bank takes the caller's.
    ///
    /// # Errors
    ///
    /// A cap that is not a number above 0, or one below a group's cap a
    /// spec gives ([`Self::check_caps_within`]).
    pub fn set_max_total_bytes(&mut self, cap: Option<f64>) -> Result<(), String> {
        check_total_cap(cap)?;
        self.check_caps_within(cap)?;
        self.total.cap = cap;
        Ok(())
    }

    /// Every byte cap a spec gives a group -- `max_state_bytes`, at the spec
    /// or in its model block, and `drift_options`' -- held to the bank's
    /// `max_total_bytes` (`total`, 1 GiB where none is set, no bound under
    /// `inf`): no group may hold more than every group together, so the
    /// total is what bounds a group's cap, and raising it raises the most a
    /// group's cap may be (the user, 2026-12-12; PLAN 700).
    ///
    /// # Errors
    ///
    /// The first spec whose cap is above the total, in the total's words.
    pub(crate) fn check_caps_within(&self, total: Option<f64>) -> Result<(), String> {
        check_specs_caps_within(&self.specs, total)
    }

    /// The bytes the bank holds in all: every group of every spec, the
    /// closed rows waiting and the notices not yet taken.
    pub fn total_bytes(&self) -> u64 {
        let groups = self
            .states
            .iter()
            .zip(&self.total.fixed)
            .map(|(hm, &f)| f.saturating_mul(hm.len() as u64))
            .fold(0, u64::saturating_add);
        let notices = self
            .notices
            .iter()
            .map(|n| n.len() as u64)
            .fold(0, u64::saturating_add);
        let held = self
            .total
            .held
            .iter()
            .fold(0u64, |a, &b| a.saturating_add(b));
        groups
            .saturating_add(held)
            .saturating_add(self.total.closed)
            .saturating_add(notices)
    }

    /// For each group of the `si`-th spec, the rows it holds for their
    /// labels and the bytes they take, as the cap counts them: what the
    /// tests hold [`Spec::held_row_bytes_bound`] against.
    #[doc(hidden)]
    pub fn held_rows_by_group(&self, si: usize) -> Vec<(usize, u64)> {
        self.states.get(si).map_or_else(Vec::new, |hm| {
            hm.values()
                .map(|s| (s.persisted.pending.len(), s.held_row_bytes()))
                .collect()
        })
    }

    /// For each group of the `si`-th spec, the bytes its parts on the
    /// group's counter hold together ([`Stream::counter_bytes`]), 0 where
    /// it has none: what the tests read a stream's peak by.
    #[doc(hidden)]
    pub fn counter_bytes_by_group(&self, si: usize) -> Vec<u64> {
        self.states.get(si).map_or_else(Vec::new, |hm| {
            hm.values().map(Stream::counter_bytes).collect()
        })
    }

    /// [`Self::held_rows_by_group`]'s bytes by a walk of every held row and
    /// record, which the running count is held to (task 600).
    #[doc(hidden)]
    pub fn held_rows_walked_by_group(&self, si: usize) -> Vec<u64> {
        self.states.get(si).map_or_else(Vec::new, |hm| {
            hm.values().map(|s| s.held_row_bytes_walked()).collect()
        })
    }

    /// The refusal of a chunk that would take the bank past a
    /// `max_total_bytes` the caller set, its `new` groups admitted: before
    /// any row is learned, so the bank is left as it was.
    pub(super) fn total_refusal(&self, new: usize) -> Option<PolarsError> {
        let cap = self.total.cap.filter(|c| c.is_finite())?;
        let total = self.total_bytes();
        if (total as f64) <= cap {
            return None;
        }
        // The spec that holds the most, its groups' fixed bytes and the
        // parts the data sizes together (review 2026-12-05, IMP-18 (3): a
        // few groups holding long embargoes lost to many small fresh ones).
        let (si, groups) = self
            .states
            .iter()
            .enumerate()
            .map(|(si, hm)| (si, hm.len()))
            .max_by_key(|&(si, n)| {
                self.total.fixed[si]
                    .saturating_mul(n as u64)
                    .saturating_add(self.total.held.get(si).copied().unwrap_or(0))
            })
            .unwrap_or((0, 0));
        let with = if new > 0 {
            format!(" with the {new} new groups this chunk opens")
        } else {
            String::new()
        };
        Some(polars_err!(ComputeError:
            "bank: its groups' states would hold {total} bytes in all{with}, above \
             max_total_bytes of {}, so the bank refused the chunk and learned none of it. The \
             spec with the most is {:?}, with {groups} groups. Drop the groups the stream has \
             finished with (drop_groups, or a group_close), or raise max_total_bytes (inf for \
             no bound): it is a setting of the run, not of the fit, so the bank saved now \
             loads under a larger one.",
            crate::spec::num_label(cap),
            self.specs[si].name
        ))
    }

    /// Read the data-sized parts of the groups a chunk touched (`places`, a
    /// spec's groups by their place), and say the total's notices.
    pub(super) fn note_total(&mut self, places: &[Vec<usize>]) {
        for (si, at) in places.iter().enumerate() {
            for &i in at {
                if let Some((key, stream)) = self.states[si].get_index_mut(i) {
                    let now =
                        stream_held(stream).saturating_add(self.resolvers[si].held_bytes(key));
                    self.total.held[si] = self.total.held[si]
                        .saturating_sub(stream.held_noted)
                        .saturating_add(now);
                    stream.held_noted = now;
                    // The rows held for their labels had no cap in 2.0.0, so
                    // with none given they are said past a group's default
                    // and not refused (review 584, P4a-8).
                    let spec = &self.specs[si];
                    let held = stream.held_row_bytes();
                    if spec.holds_rows()
                        && spec.state_cap_given().is_none()
                        && held > rheon_core::DEFAULT_STATE_BYTES
                        && !self.total.held_said.get(si).copied().unwrap_or(true)
                    {
                        self.total.held_said[si] = true;
                        // What holds the rows names the remedy (the
                        // refusal's, `refusals::over_state_cap_message`).
                        let shorten = match (&spec.embargo, &spec.label_clock) {
                            (Some(_), _) if spec.targets.any_formula() => {
                                "with max_held_rows to size the held rows' part of it, or \
                                 shorten the embargo or the look-ahead"
                            }
                            (Some(_), _) => {
                                "with max_held_rows to size the held rows' part of it, or \
                                 shorten the embargo"
                            }
                            (None, Some(_)) => "or give label times nearer their rows",
                            (None, None) => "or shorten the look-ahead",
                        };
                        self.notices.push(format!(
                            "spec {:?}: a group holds {held} bytes of rows until their labels \
                             are known, past the {} a group's state is held to where \
                             max_state_bytes is not given, which a future major release refuses. \
                             Give max_state_bytes to choose the cap, {shorten}.",
                            spec.name,
                            rheon_core::DEFAULT_STATE_BYTES
                        ));
                    }
                }
            }
        }
        self.say_total();
    }

    /// The notices of the total: past half of the cap, set or default, and
    /// past the default where none is set; each once a bank.
    pub(super) fn say_total(&mut self) {
        let cap = self
            .total
            .cap
            .unwrap_or(rheon_core::DEFAULT_TOTAL_BYTES as f64);
        if !cap.is_finite() {
            return;
        }
        let total = self.total_bytes();
        let what = match self.total.cap {
            Some(_) => format!(
                "max_total_bytes of {}, at which the bank refuses the next chunk",
                crate::spec::num_label(cap)
            ),
            None => format!(
                "the default max_total_bytes of {}, which a bank gets when it sets none and \
                 which a future major release refuses past",
                crate::spec::num_label(cap)
            ),
        };
        if !self.total.half_said && 2.0 * total as f64 > cap {
            self.total.half_said = true;
            self.notices.push(format!(
                "bank: its groups' states hold {total} bytes in all, past half of {what}. Drop \
                 the groups the stream has finished with (drop_groups, or a group_close), or \
                 raise max_total_bytes (inf for no bound)."
            ));
        }
        if self.total.cap.is_none() && !self.total.default_said && total as f64 > cap {
            self.total.default_said = true;
            self.notices.push(format!(
                "bank: its groups' states hold {total} bytes in all, past {what}. Set \
                 max_total_bytes to choose, inf for no bound."
            ));
        }
    }

    /// The running sums from every group and closed row a load restored.
    pub(super) fn count_total(&mut self) {
        self.total.held = vec![0; self.states.len()];
        for (si, hm) in self.states.iter_mut().enumerate() {
            for (key, stream) in hm.iter_mut() {
                stream.held_noted =
                    stream_held(stream).saturating_add(self.resolvers[si].held_bytes(key));
                self.total.held[si] = self.total.held[si].saturating_add(stream.held_noted);
            }
        }
        self.total.closed = self
            .closed
            .iter()
            .map(closed_row_bytes)
            .fold(0, u64::saturating_add);
    }
}

#[cfg(test)]
#[path = "total_tests.rs"]
mod tests;
