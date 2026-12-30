//! `tobit`'s start: the buffer of each target's first learned rows, the
//! tries that fit it, and the commit, the slide and the drop at the room
//! (the module docs of [`super`], *The start* and *The refit*).

use super::fit::{self, Design, Fit, Frozen};
use super::{Start, Tobit, Wait, held};
use crate::reference::Move;

/// What a try came to, for the tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Tried {
    pub rows: u32,
    pub taken: bool,
    pub commit: bool,
    pub replay: f64,
}

#[inline]
fn kind_bit(kind: f64) -> u8 {
    if kind == fit::EXACT {
        1
    } else if kind == fit::LEFT {
        2
    } else if kind == fit::RIGHT {
        4
    } else {
        8
    }
}

impl Tobit {
    /// Learn a row of target `j` of weight `w > 0`, `t` and its censoring:
    /// buffered until the commit, stepped by the recursion once a fit is
    /// taken, and a try where one is due.
    pub(super) fn learn(&mut self, j: usize, f: &[f64], t: f64, t2: f64, kind: f64, w: f64) {
        let d = self.cfg.design();
        if !self.start[j].done {
            let started = self.started(j);
            let mut dropped_on_renorm = false;
            let stored_w = {
                let decay = self.start[j].decay;
                if decay == 1.0 {
                    w
                } else {
                    let v = w / decay;
                    if v.is_finite() && v <= 1e300 {
                        v
                    } else {
                        dropped_on_renorm = self.renormalize_buffer(j, 1.0);
                        w
                    }
                }
            };
            let s = &mut self.start[j];
            let bit = kind_bit(kind);
            let was_one_sided = s.held_kinds == 2 || s.held_kinds == 4;
            if !started && s.tried > 0 && was_one_sided && bit != s.held_kinds {
                s.retry_from = s.learned;
            }
            s.held_kinds |= bit;
            s.rows.extend_from_slice(&f[..d.nf]);
            if d.two {
                s.rows.extend_from_slice(&[t, t2, kind, stored_w]);
            } else {
                s.rows.extend_from_slice(&[t, kind, stored_w]);
            }
            s.learned = s.learned.saturating_add(1);
            if dropped_on_renorm && !started {
                self.recompute_exact_weights(j);
            }
        }
        if self.started(j) {
            self.recurse(j, f, (t, t2), kind, w);
        }
        if !self.start[j].done {
            if self.cfg.decay.decays() && self.start[j].held(d.width()) >= self.room_of(j) {
                self.prune_negligible(j);
            }
            if self.due(j) {
                self.try_fit(j);
            }
        }
    }

    /// Rescale every buffered row's stored weight by `s.decay * lam` and reset
    /// `s.decay = 1.0`, dropping rows whose rescaled weight underflows to zero
    /// or is not finite. Returns whether any row was dropped.
    pub(super) fn renormalize_buffer(&mut self, j: usize, lam: f64) -> bool {
        let d = self.cfg.design();
        let width = d.width();
        let s = &mut self.start[j];
        let old_decay = s.decay;
        let n = s.rows.len() / width;
        let mut dst = 0usize;
        let mut kept_kinds = 0u8;
        let mut dropped_any = false;
        for src in 0..n {
            let off = src * width;
            let rw = (s.rows[off + width - 1] * old_decay) * lam;
            if rw > 0.0 && rw.is_finite() {
                kept_kinds |= kind_bit(s.rows[off + width - 2]);
                if dst != src {
                    s.rows.copy_within(off..off + width, dst * width);
                }
                s.rows[dst * width + width - 1] = rw;
                dst += 1;
            } else {
                dropped_any = true;
            }
        }
        s.rows.truncate(dst * width);
        s.held_kinds = kept_kinds;
        s.decay = 1.0;
        dropped_any
    }

    /// Recompute `exact_w[j]` and `exact_w2[j]` from surviving buffered exact
    /// rows (used before a target has taken its first fit after rows are
    /// evicted or underflow).
    pub(super) fn recompute_exact_weights(&mut self, j: usize) {
        #[cfg(test)]
        RECOUNTS.with(|c| c.set(c.get() + 1));
        let width = self.cfg.design().width();
        let s = &self.start[j];
        let decay = s.decay;
        let (mut ex_w, mut ex_w2) = (0.0, 0.0);
        for r in s.rows.chunks_exact(width) {
            if r[width - 2] == fit::EXACT {
                let rw = r[width - 1] * decay;
                ex_w += rw;
                ex_w2 += rw * rw;
            }
        }
        self.exact_w[j] = ex_w;
        self.exact_w2[j] = ex_w2;
    }

    /// Under decay, free buffered rows whose decayed weight has fallen below
    /// the rounding of the buffer's total (`w < ε Σw`), which no refit can
    /// read. While no fit has been taken, keep `exact_w`/`exact_w2` aligned
    /// with the exact rows still held.
    pub(super) fn prune_negligible(&mut self, j: usize) {
        let d = self.cfg.design();
        let width = d.width();
        let started = self.started(j);
        let s = &mut self.start[j];
        if s.done || s.rows.is_empty() {
            return;
        }
        let decay = s.decay;
        let held_w: f64 = s
            .rows
            .chunks_exact(width)
            .map(|r| r[width - 1] * decay)
            .sum();
        let total = (held_w + s.frozen_w).max(self.w_target[j]);
        let cut = f64::EPSILON * total;
        let n = s.rows.len() / width;
        let mut dst = 0usize;
        let mut kept_kinds = 0u8;
        let mut dropped_any = false;
        for src in 0..n {
            let off = src * width;
            let rw = s.rows[off + width - 1] * decay;
            if rw > 0.0 && rw >= cut {
                kept_kinds |= kind_bit(s.rows[off + width - 2]);
                if dst != src {
                    s.rows.copy_within(off..off + width, dst * width);
                }
                dst += 1;
            } else {
                dropped_any = true;
            }
        }
        if !dropped_any {
            return;
        }
        s.rows.truncate(dst * width);
        s.held_kinds = kept_kinds;
        if dst == 0 {
            s.decay = 1.0;
        }
        if !started {
            self.recompute_exact_weights(j);
        }
    }

    /// The rows target `j`'s start may hold: the room the cap leaves each
    /// target ([`TobitCfg::room_rows`]) less the rows its references' numbers
    /// take, rounded up, so rows and references together stay within
    /// `max_state_bytes`. At most `2k + 1` numbers against rows of `k + 3`:
    /// two rows.
    pub(super) fn room_of(&self, j: usize) -> u32 {
        let numbers = held(&self.about, j).map_or(0, |r| r.numbers());
        let rows = numbers.div_ceil(self.cfg.design().width());
        self.cfg.room_rows().saturating_sub(rows as u32)
    }

    /// Whether target `j`'s buffer is due a try: at its room; before any fit
    /// is taken, at every learned row from `k + 2` to the first doubling's
    /// `max(2(k + 2), 16)` (and again for `first_check` rows after leaving a
    /// one-sided limit); and at each doubling from there.
    pub(super) fn due(&self, j: usize) -> bool {
        let d = self.cfg.design();
        let s = &self.start[j];
        let held = s.held(d.width());
        if held >= self.room_of(j) {
            return true;
        }
        let first = self.cfg.first_check();
        if !self.started(j) {
            if held < d.np() as u32 {
                return false;
            }
            let n = s.learned.saturating_sub(s.retry_from);
            if n == 0 {
                return false;
            }
            if n <= first {
                return true;
            }
            let mut at = first;
            while at < n {
                at = at.saturating_mul(2);
            }
            return at == n;
        }
        let n = s.learned;
        if n < first {
            return false;
        }
        // The doublings from the first check: `first · 2^i`.
        let mut at = first;
        while at < n {
            at = at.saturating_mul(2);
        }
        at == n
    }

    /// Move target `j`'s references to the levels of the rows its buffer
    /// holds ([`fit::levels`]), its fit and sums carried across.
    fn level_on_rows(&mut self, j: usize, d: &Design<'_>) {
        let s = &self.start[j];
        let to = fit::levels(d, &s.rows, s.decay);
        let from = held(&self.about, j).cloned().unwrap_or_default();
        if to == from {
            return;
        }
        let x: Vec<f64> = (0..d.nf).map(|i| to.level(i) - from.level(i)).collect();
        let by = Move {
            t: to.t - from.t - from.rise(&x),
            line: (0..d.nf).map(|i| -from.slope(i)).collect(),
            x,
        };
        self.carry(j, by);
    }

    /// A try of target `j`'s buffer (the module docs, *The refit*).
    pub(super) fn try_fit(&mut self, j: usize) {
        if self.cfg.decay.decays() {
            self.prune_negligible(j);
        }
        let d = self.cfg.design();
        let had = self.start[j].tried > 0 && self.started(j);
        let plateau = had && {
            let s = &self.start[j];
            crate::refit_rule::plateaued(s.kept, s.kept_mid)
        };
        {
            let s = &mut self.start[j];
            s.tried = s.learned;
            s.kept = 1.0;
            s.kept_mid = 1.0;
        }
        // While every row is held the sums are formed again from them here, and
        // so are the references: a few rows close together, 16 of their own
        // spreads from 0 by chance, leave none behind.
        if self.started(j) && self.start[j].frozen == 0 {
            self.level_on_rows(j, &d);
        }
        let unit = self.unit(j);
        let s = &self.start[j];
        let decay = s.decay;
        let held_w: f64 = s
            .rows
            .chunks_exact(d.width())
            .map(|r| d.parts(r).4 * decay)
            .sum();
        let scale = (held_w + s.frozen_w).max(unit);
        let frozen = (s.frozen > 0).then(|| Frozen {
            gram: &s.frozen_gram,
            score: &s.frozen_score,
            exact: s.frozen_exact,
        });
        // A target with a fit is read about the references its sums are; one
        // without takes them from the rows it holds, and keeps them only
        // with a fit.
        let about = if self.started(j) {
            held(&self.about, j).cloned().unwrap_or_default()
        } else {
            fit::levels(&d, &s.rows, decay)
        };
        let near = d.about(&about);
        let result = fit::fit(&near, &s.rows, decay, frozen, scale, &mut self.work.fit);
        let at_room = self.start[j].held(d.width()) >= self.room_of(j);
        match result {
            Fit::Converged { psi, info, passes } => {
                let s = &self.start[j];
                let settled = if s.frozen > 0 {
                    // Sliding: the leverages were read before the room
                    // filled; only the replay and the plateau decide.
                    true
                } else {
                    let n = s.held(d.width()) as usize;
                    fit::leverage(&near, &s.rows, s.decay, &psi, &info, &mut self.work.fit)
                        .is_some_and(|lev| lev.settled(n))
                };
                let replay = if had {
                    crate::refit_rule::replay(&info, &[], &self.psi[j], &psi, unit)
                } else {
                    f64::INFINITY
                };
                // The plateau stands in for the leverages too, as `glm`'s
                // does: under a half-life the rows' Kish count stops near
                // `2.9` half-lives, so a short one never meets the
                // leverage rule and only the room would end the start.
                let commit =
                    had && (plateau || (settled && replay <= crate::refit_rule::REPLAY_CUT));
                #[cfg(test)]
                self.tried.push(Tried {
                    rows: self.start[j].held(d.width()),
                    taken: true,
                    commit,
                    replay,
                });
                if !self.started(j) {
                    self.hold(j, about);
                }
                self.install(j, &d, psi);
                // Rows are about to leave the buffer: where the target's line
                // moves, the sums are formed again from them about it.
                if (commit || at_room) && self.settle_line(j) {
                    let b = self.psi[j].clone();
                    self.install(j, &d, b);
                }
                let s = &mut self.start[j];
                s.wait = Wait::Warm;
                if commit {
                    *s = Start {
                        learned: s.learned,
                        done: true,
                        passes,
                        at_room: s.at_room,
                        ..Start::new()
                    };
                } else if at_room {
                    self.reached_room(j);
                    let b = self.psi[j].clone();
                    self.slide(j, &d, &b);
                }
            }
            failed => {
                #[cfg(test)]
                self.tried.push(Tried {
                    rows: self.start[j].held(d.width()),
                    taken: false,
                    commit: false,
                    replay: f64::INFINITY,
                });
                let s = &mut self.start[j];
                if !self.psi[j].is_empty() {
                    // A fit taken before stands; at the room its rows are
                    // frozen at it.
                    if at_room {
                        self.reached_room(j);
                        self.settle_line(j);
                        let b = self.psi[j].clone();
                        self.slide(j, &d, &b);
                    }
                    return;
                }
                // Keep the true failure reason (`not_identified` or
                // `not_converged`) even after the buffer reaches its room and
                // drops rows: the cap is not why the rows have no fit.
                s.wait = if failed == Fit::NotIdentified {
                    Wait::NotIdentified
                } else {
                    Wait::NotConverged
                };
                if at_room {
                    let block = crate::refit_rule::slide_block(self.room_of(j)) as usize;
                    self.drop_oldest(j, &d, block);
                }
            }
        }
        // A state loaded under a smaller room sheds blocks until it fits.
        while self.start[j].held(d.width()) > self.room_of(j) && !self.start[j].done {
            if self.psi[j].is_empty() {
                let block = crate::refit_rule::slide_block(self.room_of(j)) as usize;
                self.drop_oldest(j, &d, block);
            } else {
                let b = self.psi[j].clone();
                self.slide(j, &d, &b);
            }
        }
    }

    /// With no fit, the buffer's oldest `block` rows dropped at the room,
    /// and the target's weight sums (`w_target`, `w2`, `kish`, `exact_w`,
    /// `exact_w2`) rebuilt from the surviving rows (the only rows a future fit
    /// can be read from), leaving `wait` on the true failure reason.
    fn drop_oldest(&mut self, j: usize, d: &Design<'_>, block: usize) {
        let width = d.width();
        let s = &mut self.start[j];
        let decay = s.decay;
        let n = block.min(s.rows.len() / width);
        s.rows.drain(..n * width);
        if s.rows.is_empty() {
            s.decay = 1.0;
        }
        s.dropped = s.dropped.saturating_add(n as u32);
        let (mut ex_w, mut ex_w2, mut all_w, mut all_w2) = (0.0, 0.0, 0.0, 0.0);
        let mut kept_kinds = 0u8;
        if self.kish.is_on() {
            self.kish.clear(j);
        }
        for r in s.rows.chunks_exact(width) {
            let rw = r[width - 1] * decay;
            all_w += rw;
            all_w2 += rw * rw;
            kept_kinds |= kind_bit(r[width - 2]);
            if r[width - 2] == fit::EXACT {
                ex_w += rw;
                ex_w2 += rw * rw;
            }
            if self.kish.is_on() {
                self.kish.add_to(j, 1.0, rw);
            }
        }
        s.held_kinds = kept_kinds;
        self.exact_w[j] = ex_w;
        self.exact_w2[j] = ex_w2;
        self.w_target[j] = all_w;
        self.w2[j] = all_w2;
    }

    /// The buffer at the room with no commit: latched once, and said once.
    fn reached_room(&mut self, j: usize) {
        let s = &mut self.start[j];
        if !s.at_room {
            s.at_room = true;
            if self.room_notice.is_none() {
                self.room_notice = Some(j);
            }
        }
    }

    /// Target `j`'s fit set to the try's `b`, and its sums to the rows'
    /// at `b`: the rows held and the frozen rows' ([`fit::sums`]), whose
    /// maximum is `b` itself (the gradient of the sums' quadratic at `b`
    /// is the rows' score there, 0 at the try's maximum).
    fn install(&mut self, j: usize, d: &Design<'_>, b: Vec<f64>) {
        let np = d.np();
        let d = &Design {
            about: held(&self.about, j),
            ..*d
        };
        let s = &self.start[j];
        let mut gram = s.frozen_gram.clone();
        let mut score = s.frozen_score.clone();
        gram.resize(np * (np + 1) / 2, 0.0);
        score.resize(np, 0.0);
        let (exact, _) = fit::sums(
            d,
            &s.rows,
            s.decay,
            &b,
            &mut gram,
            &mut score,
            &mut self.work.w,
        );
        self.exact[j] = exact + s.frozen_exact;
        self.gram[j] = gram;
        self.score[j] = score;
        self.psi[j] = b;
        self.start[j].retry_from = 0;
        self.work.fac_ok[j] = false;
    }

    /// The slide: a quarter of the room frozen at `b` into the frozen sums
    /// ([`fit::sums`]) and freed, freezing exact rows (oldest first) ahead of
    /// censored/bracket rows. An exact row's log-likelihood is represented
    /// exactly by `(G̃_f, h_f, n_f)` at every `ψ`, so freezing exact rows
    /// first loses no accuracy and keeps censored rows live roughly twice as
    /// long before any censored expansion is frozen.
    ///
    /// `b` may be a fit taken before these rows, where a try at the room
    /// fails, so a row may lie any distance from it: one whose terms would
    /// take a sum past the largest double is left out and counted a solve
    /// failure, as the recursion leaves it out ([`Tobit::recurse`]). The
    /// sums stay finite, which every later try and the saved state need.
    pub(super) fn slide(&mut self, j: usize, d: &Design<'_>, b: &[f64]) {
        let np = d.np();
        let d = &Design {
            about: held(&self.about, j),
            ..*d
        };
        let width = d.width();
        let block = crate::refit_rule::slide_block(self.room_of(j)) as usize;
        let s = &mut self.start[j];
        let total = s.rows.len() / width;
        let n = block.min(total);
        if n == 0 {
            return;
        }
        if s.frozen == 0 {
            s.frozen_gram = vec![0.0; np * (np + 1) / 2];
            s.frozen_score = vec![0.0; np];
        }
        let decay = s.decay;
        let exact_avail = s
            .rows
            .chunks_exact(width)
            .filter(|r| r[width - 2] == fit::EXACT)
            .count();
        let mut exact_left = n.min(exact_avail);
        let mut other_left = n - exact_left;
        // The frozen sums before each row, to go back to.
        let mut gram = vec![0.0; np * (np + 1) / 2];
        let mut score = vec![0.0; np];
        let mut dst = 0usize;
        let mut kept_kinds = 0u8;
        for src in 0..total {
            let off = src * width;
            let kind = s.rows[off + width - 2];
            let freeze = if kind == fit::EXACT {
                if exact_left > 0 {
                    exact_left -= 1;
                    true
                } else {
                    false
                }
            } else if other_left > 0 {
                other_left -= 1;
                true
            } else {
                false
            };
            if freeze {
                gram.copy_from_slice(&s.frozen_gram);
                score.copy_from_slice(&s.frozen_score);
                let (exact, all) = fit::sums(
                    d,
                    &s.rows[off..off + width],
                    decay,
                    b,
                    &mut s.frozen_gram,
                    &mut s.frozen_score,
                    &mut self.work.w,
                );
                if s.frozen_gram
                    .iter()
                    .chain(&s.frozen_score)
                    .all(|v| v.is_finite())
                {
                    s.frozen_exact += exact;
                    s.frozen_w += all;
                } else {
                    s.frozen_gram.copy_from_slice(&gram);
                    s.frozen_score.copy_from_slice(&score);
                    self.solve_failures += 1;
                }
            } else {
                kept_kinds |= kind_bit(kind);
                if dst != src {
                    s.rows.copy_within(off..off + width, dst * width);
                }
                dst += 1;
            }
        }
        s.rows.truncate(dst * width);
        s.held_kinds = kept_kinds;
        if dst == 0 {
            s.decay = 1.0;
        }
        s.frozen = s.frozen.saturating_add(n as u32);
    }
}

#[cfg(test)]
thread_local! {
    /// The passes [`Tobit::recompute_exact_weights`] has made on this thread,
    /// for the cost test: a pass nothing calls for gives the same numbers.
    static RECOUNTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn recounts() -> usize {
    RECOUNTS.with(std::cell::Cell::get)
}

#[cfg(test)]
#[path = "refit_books_tests.rs"]
mod books_tests;
