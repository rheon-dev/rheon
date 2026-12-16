//! A core's own invariants, held as a state is read back
//! ([`Windows::check`]), and the damages its loader's tests make: apart
//! from `windows.rs`, under the source cap.

use super::*;

impl Windows {
    /// Whether a core read back from a state file holds what every method
    /// here indexes by (review 2026-10-06, PD1): the loader compared the
    /// kernels, the operators and the clock with its own call's and the
    /// held rows' count with the frame's, and took the rest on trust, so a
    /// damaged file that still decoded panicked at the next call. The rest:
    /// each kernel's operators and the output count are the operators',
    /// the held values `n_outputs` a held row, the rows ready among those
    /// held, each group at its kernels' widths with its waiting rows held
    /// and still open by exactly the windows left to close over them, the
    /// silent list a list of the groups, and the keys the groups one to
    /// one. `Err` names the first that fails.
    ///
    /// # Errors
    ///
    /// A core that is none this module could have built and fed.
    pub fn check(&self) -> Result<(), String> {
        for k in self.kernels.iter() {
            k.check()?;
        }
        let (nk, no) = (self.kernels.len(), self.ops.len());
        let mut members = vec![Vec::new(); nk];
        for (o, op) in self.ops.iter().enumerate() {
            match members.get_mut(op.kernel) {
                Some(m) => m.push(o),
                None => return Err(format!("operator {o} names kernel {}", op.kernel)),
            }
            check_op(o, op, &self.kernels[op.kernel])?;
        }
        let nc = self.cross.as_ref().map_or(0, |c| c.defs().len());
        let np = self.profiles.len();
        let ns = self.seasonals.len();
        if members != *self.members || members.iter().any(Vec::is_empty) {
            return Err("its kernels' operators are not its operators".into());
        }
        if let Some(c) = &self.cross
            && (nc == 0 || c.first_out != no || !c.has_shape())
        {
            return Err("its cross-group operators do not follow its operators".into());
        }
        for p in self.profiles.iter() {
            p.check()?;
        }
        for s in self.seasonals.iter() {
            s.check()?;
        }
        // The outputs are the window operators', then the cross-group
        // operators', then the profiles'.
        let nout = no + nc + np + ns;
        if self.n_outputs != nout {
            return Err(format!("{} outputs for {nout} operators", self.n_outputs));
        }
        check_moments(&self.ops, &self.moments)?;
        let is_forward = |k: &KernelDef| k.direction == Direction::Forward;
        let forward = self.kernels.iter().filter(|k| is_forward(k)).count();
        if self.n_forward as usize != forward {
            return Err(format!("{} forward kernels of {forward}", self.n_forward));
        }
        let held = self.held_meta.len();
        if held.checked_mul(nout) != Some(self.held_values.len()) {
            return Err(format!(
                "{} values held for {held} rows of {nout} outputs",
                self.held_values.len()
            ));
        }
        let kept = self.held_meta.iter().take(self.ready).filter(|m| !m.drop);
        if self.ready > held || self.ready_kept != kept.count() {
            return Err(format!("{} rows ready of {held} held", self.ready));
        }
        if self.held_first.checked_add(held as u64) != Some(self.next_seq) {
            return Err(format!(
                "{held} rows held from row {} before row {}",
                self.held_first, self.next_seq
            ));
        }
        // Each group at its kernels' widths, and the windows still open over
        // each held row, which `close` and `flush_group` count down.
        let n_wait = u32::from(
            self.kernels.iter().any(KernelDef::waits)
                || self.profiles.iter().any(ProfileDef::waits),
        );
        let is_held = |seq: u64| seq >= self.held_first && seq < self.next_seq;
        let widths = |v: &[Vec<f64>]| {
            v.len() == nk
                && v.iter()
                    .zip(self.members.iter())
                    .all(|(x, m)| x.len() == m.len())
        };
        let mut open = vec![0u32; held];
        let var: Vec<Vec<bool>> = (0..nk).map(|ki| self.var_of(ki)).collect();
        let point: Vec<Vec<bool>> = (0..nk).map(|ki| self.point_of(ki)).collect();
        let quant: Vec<Vec<Option<QuantileCenter>>> = (0..nk).map(|ki| self.quant_of(ki)).collect();
        let ext: Vec<_> = (0..nk).map(|ki| self.ext_of(ki)).collect();
        let ord: Vec<Vec<bool>> = (0..nk).map(|ki| self.ord_of(ki)).collect();
        for (gi, g) in self.groups.iter().enumerate() {
            let fits = g.queues.len() == nk
                && (0..nk).all(|ki| {
                    g.queues[ki].has_width(
                        &var[ki],
                        &point[ki],
                        &quant[ki],
                        &ext[ki].0,
                        ext[ki].1,
                        &ord[ki],
                    )
                })
                && g.open.len() == nk
                && widths(&g.open_x)
                && widths(&g.open_held)
                && widths(&g.stamp_values)
                && g.closed.len() == nk
                && g.closed.iter().all(|&c| c <= g.waiting.len())
                && g.last_valued.len() == no
                && g.held.len() == no
                && g.moments.len() == self.moments.len()
                && g.moments
                    .iter()
                    .zip(self.moments.iter())
                    .all(|(r, d)| *r.model.cfg() == d.cfg)
                && (forward > 0 || g.waiting.is_empty())
                && (n_wait > 0 || g.pending.is_empty())
                && g.waiting.iter().all(|w| is_held(w.seq))
                && g.pending.iter().all(|&s| is_held(s))
                && (!g.linked || g.last_raw.is_some())
                // The policy time is a finite distance from the stretch's
                // origin (review 2026-11-23, WIN-11 and WIN-9).
                && g.tau.is_finite()
                && profile::fits(&self.profiles, &g.profile)
                && seasonal::fits(&self.seasonals, &g.seasonal);
            if !fits {
                return Err(format!("group {gi} does not fit its kernels and held rows"));
            }
            for (i, w) in g.waiting.iter().enumerate() {
                let r = (w.seq - self.held_first) as usize;
                let still = self.kernels.iter().zip(&g.closed);
                open[r] += still.filter(|&(k, &c)| is_forward(k) && i >= c).count() as u32;
            }
            for &s in &g.pending {
                open[(s - self.held_first) as usize] += n_wait;
            }
        }
        let bad_open =
            || Err("a held row's open windows are not the ones still open over it".into());
        if !self.stale_seqs_valid() || !self.zero_weight_seqs_valid() {
            return bad_open();
        }
        if let Some(first) = self.cross.as_ref().and_then(|c| c.waiting_from()) {
            if first < self.held_first || first > self.next_seq {
                return Err("its cross-group stamp opened before its held rows".into());
            }
            for seq in first..self.next_seq {
                let is_stale =
                    !self.stale_seqs.is_empty() && self.stale_seqs.binary_search(&seq).is_ok();
                let is_zw = !self.zero_weight_seqs.is_empty()
                    && self.zero_weight_seqs.binary_search(&seq).is_ok();
                if !is_stale && !is_zw {
                    open[(seq - self.held_first) as usize] += 1;
                }
            }
        }
        if self.held_meta.iter().zip(&open).any(|(m, &o)| m.open != o) {
            return bad_open();
        }
        if let Some(c) = &self.cross {
            c.check_rows(
                self.next_seq,
                self.held_first,
                &self.stale_seqs,
                &self.zero_weight_seqs,
                self.clock_cfg.gap_cap,
                self.groups.len(),
            )?;
        }
        self.check_links()?;
        // The keys name the groups one to one: `group` makes each group
        // under its key, and `push` reads a group by the index a key gives.
        let mut named = vec![false; self.groups.len()];
        for &gi in self.index.values().chain(&self.null_group) {
            match named.get_mut(gi) {
                Some(seen) if !*seen => *seen = true,
                _ => return Err("its keys do not name its groups one to one".into()),
            }
        }
        // A slot no key names is a group a close freed (`closing.rs`, PLAN
        // 718), kept as a fresh group for the next group made: nothing waits
        // on it, and the silent list does not hold it.
        if named
            .iter()
            .zip(&self.groups)
            .any(|(&seen, g)| !seen && (g.linked || !g.waiting.is_empty() || !g.pending.is_empty()))
        {
            return Err("its keys do not name its groups one to one".into());
        }
        Ok(())
    }

    /// The silent list: links inside the groups, from the head through each
    /// linked group once, back links that agree, the tail last, and no
    /// unlinked group holding a link ([`Self::check`]).
    fn check_links(&self) -> Result<(), String> {
        let n = self.groups.len();
        let bad = || Err("its silent list is not a list of its groups".to_string());
        let inside = |l: Option<usize>| l.is_none_or(|i| i < n);
        let mut links = self.groups.iter().flat_map(|g| [g.prev_link, g.next_link]);
        if !inside(self.head) || !inside(self.tail) || !links.all(inside) {
            return bad();
        }
        let (mut at, mut prev, mut walked) = (self.head, None, 0);
        while let Some(i) = at {
            let g = &self.groups[i];
            if walked == n || !g.linked || g.prev_link != prev {
                return bad();
            }
            (prev, at, walked) = (Some(i), g.next_link, walked + 1);
        }
        let linked = self.groups.iter().filter(|g| g.linked).count();
        let stray = self
            .groups
            .iter()
            .any(|g| !g.linked && (g.prev_link.is_some() || g.next_link.is_some()));
        if prev != self.tail || walked != linked || stray {
            return bad();
        }
        Ok(())
    }

    /// Whether this core carries no window, cross-group, profile or seasonal
    /// operator: it tracks only the stream's and each group's clock, sessions,
    /// gaps and row order (for a `with_windows` call of row operators alone).
    pub(crate) fn is_clock_only(&self) -> bool {
        self.kernels.is_empty()
            && self.ops.is_empty()
            && self.cross.is_none()
            && self.moments.is_empty()
            && self.profiles.is_empty()
            && self.seasonals.is_empty()
    }

    /// Whether this core carries the one-kernel, one-sum stand-in that
    /// windows state versions 9 to 14 wrote for a call of row operators alone
    /// (task 78, removed in version 15).
    pub(crate) fn is_legacy_placeholder(&self) -> bool {
        self.kernels.as_slice()
            == [KernelDef {
                ties: crate::windows::Ties::Instant,
                direction: Direction::Backward,
                half_life: f64::INFINITY,
                window_size: Some(1.0),
                window_ns: Some(1_000_000_000),
                closed: Closed::Left,
                since: None,
            }]
            && self.ops.as_slice()
                == [OpDef {
                    kernel: 0,
                    stat: Stat::Sum,
                    input: 0,
                    min_samples: 1,
                    partial: Partial::Keep,
                    bias: false,
                    quantile: None,
                    max_state_bytes: None,
                    interpolation: None,
                    rank_method: None,
                    quantile_center: QuantileCenter::default(),
                }]
            && self.cross.is_none()
            && self.moments.is_empty()
            && self.profiles.is_empty()
            && self.seasonals.is_empty()
    }

    /// Strip the legacy placeholder kernel and sum operator (versions 9 to 14)
    /// into a version-15 clock-only core, leaving every clock, group, silent
    /// list and held-row counter untouched. Caller must have checked
    /// [`Self::is_legacy_placeholder`] and [`Self::check`] first.
    pub(crate) fn strip_legacy_placeholder(&mut self) {
        debug_assert!(self.is_legacy_placeholder());
        self.kernels = Arc::new(Vec::new());
        self.ops = Arc::new(Vec::new());
        self.members = Arc::new(Vec::new());
        self.n_outputs = 0;
        self.n_forward = 0;
        self.held_values.clear();
        for g in &mut self.groups {
            g.queues.clear();
            g.open.clear();
            g.open_x.clear();
            g.open_held.clear();
            g.closed.clear();
            g.last_valued.clear();
            g.held.clear();
            g.stamp_values.clear();
        }
        self.scratch_row.clear();
        self.scratch_sum.clear();
        self.derived = Derived::default();
    }

    /// One named damage, as a bit flip or a truncated array in a state file
    /// would leave the core: for the loader's test in `windows_frame.rs`,
    /// the fields being this module's.
    #[cfg(test)]
    pub(crate) fn damage(&mut self, what: &str) {
        match what {
            "held_values" => {
                self.held_values.pop_back();
            }
            "n_outputs" => self.n_outputs = 0,
            "queue" => self.groups[0].queues[0].n += 1,
            "link" => self.head = Some(self.groups.len()),
            "ready" => self.ready = self.held_meta.len() + 1,
            "waiting" => {
                let past = self.held_first + self.held_meta.len() as u64;
                self.groups[0].waiting[0].seq = past;
            }
            "stale_oob" => {
                let past = self.held_first + self.held_meta.len() as u64;
                self.stale_seqs.push_back(past);
            }
            "stale_dup" => {
                if let Some(&s) = self.stale_seqs.front() {
                    self.stale_seqs.push_back(s);
                }
            }
            "stale_open" => {
                if let Some(&s) = self.stale_seqs.front() {
                    self.held_meta[(s - self.held_first) as usize].open = 1;
                }
            }
            "stale_under_error" => {
                self.groups[0].skipped_step_back = 1;
            }
            "zero_weight_oob" => {
                let past = self.held_first + self.held_meta.len() as u64;
                self.zero_weight_seqs.push_back(past);
            }
            "zero_weight_open" => {
                if let Some(&s) = self.zero_weight_seqs.front() {
                    self.held_meta[(s - self.held_first) as usize].open = 1;
                }
            }
            other => unreachable!("no damage {other:?}"),
        }
    }

    /// Verify persisted `zero_weight_seqs` on load: strictly ascending held
    /// sequence numbers, disjoint from `stale_seqs`, each resolved (`open == 0`).
    fn zero_weight_seqs_valid(&self) -> bool {
        let mut prev: Option<u64> = None;
        for &seq in &self.zero_weight_seqs {
            if seq < self.held_first || seq >= self.next_seq {
                return false;
            }
            if prev.is_some_and(|p| seq <= p) {
                return false;
            }
            if !self.stale_seqs.is_empty() && self.stale_seqs.binary_search(&seq).is_ok() {
                return false;
            }
            let meta = &self.held_meta[(seq - self.held_first) as usize];
            if meta.open != 0 {
                return false;
            }
            prev = Some(seq);
        }
        true
    }
}
