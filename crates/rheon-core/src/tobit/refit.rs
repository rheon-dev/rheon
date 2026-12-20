//! `tobit`'s start: the buffer of each target's first learned rows, the
//! tries that fit it, and the commit, the slide and the drop at the room
//! (the module docs of [`super`], *The start* and *The refit*).

use super::fit::{self, Design, Fit, Frozen};
use super::{Start, Tobit, Wait};

/// What a try came to, for the tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Tried {
    pub rows: u32,
    pub taken: bool,
    pub commit: bool,
    pub replay: f64,
}

impl Tobit {
    /// Learn a row of target `j` of weight `w > 0`, `t` and its censoring:
    /// buffered until the commit, stepped by the recursion once a fit is
    /// taken, and a try where one is due.
    pub(super) fn learn(&mut self, j: usize, f: &[f64], t: f64, kind: f64, w: f64) {
        let d = self.cfg.design();
        if !self.start[j].done {
            let s = &mut self.start[j];
            s.rows.extend_from_slice(&f[..d.nf]);
            s.rows.extend_from_slice(&[t, kind, w]);
            s.learned = s.learned.saturating_add(1);
        }
        if self.started(j) {
            let capped = !self.start[j].done;
            self.recurse(j, f, t, kind, w, capped);
        }
        if !self.start[j].done && self.due(j) {
            self.try_fit(j);
        }
    }

    /// Whether target `j`'s buffer is due a try: at its room; before any fit
    /// is taken, at every learned row from `k + 2` to the first doubling's
    /// `max(2(k + 2), 16)`; and at each doubling from there.
    fn due(&self, j: usize) -> bool {
        let d = self.cfg.design();
        let s = &self.start[j];
        if s.held(d.width()) >= self.cfg.room_rows() {
            return true;
        }
        let first = self.cfg.first_check();
        let n = s.learned;
        if n < d.np() as u32 {
            return false;
        }
        if !self.started(j) && n <= first {
            return true;
        }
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

    /// A try of target `j`'s buffer (the module docs, *The refit*).
    pub(super) fn try_fit(&mut self, j: usize) {
        let d = self.cfg.design();
        let room = self.cfg.room_rows();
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
        let unit = self.unit(j);
        let s = &self.start[j];
        let held_w: f64 = s.rows.chunks_exact(d.width()).map(|r| r[d.nf + 2]).sum();
        let scale = (held_w + s.frozen_w).max(unit);
        let frozen = (s.frozen > 0).then(|| Frozen {
            gram: &s.frozen_gram,
            score: &s.frozen_score,
        });
        let result = fit::fit(&d, &s.rows, frozen, scale, &mut self.work.fit);
        let at_room = self.start[j].held(d.width()) >= room;
        match result {
            Fit::Converged { psi, info, passes } => {
                let s = &self.start[j];
                let settled = if s.frozen > 0 {
                    // Sliding: the leverages were read before the room
                    // filled; only the replay and the plateau decide.
                    true
                } else {
                    let n = s.held(d.width()) as usize;
                    fit::leverage(&d, &s.rows, &psi, &info, &mut self.work.fit)
                        .is_some_and(|lev| lev.settled(n))
                };
                let replay = if had {
                    crate::refit_rule::replay(&info, &[], &self.psi[j], &psi, unit)
                } else {
                    f64::INFINITY
                };
                let commit = had && settled && (replay <= crate::refit_rule::REPLAY_CUT || plateau);
                #[cfg(test)]
                self.tried.push(Tried {
                    rows: self.start[j].held(d.width()),
                    taken: true,
                    commit,
                    replay,
                });
                self.psi[j] = psi;
                self.gram[j] = info;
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
                        let b = self.psi[j].clone();
                        self.slide(j, &d, &b);
                    }
                    return;
                }
                // Once the room has dropped rows, the buffer is at its room
                // with no fit, whatever the last try found.
                s.wait = if s.dropped > 0 {
                    Wait::AboveRoom
                } else if failed == Fit::NotIdentified {
                    Wait::NotIdentified
                } else {
                    Wait::NotConverged
                };
                if at_room {
                    let block = crate::refit_rule::slide_block(room) as usize;
                    let n = block.min(s.rows.len() / d.width());
                    s.rows.drain(..n * d.width());
                    s.dropped = s.dropped.saturating_add(n as u32);
                    s.wait = Wait::AboveRoom;
                }
            }
        }
        // A state loaded under a smaller room sheds blocks until it fits.
        while self.start[j].held(d.width()) > room && !self.start[j].done {
            if self.psi[j].is_empty() {
                let s = &mut self.start[j];
                let n =
                    (crate::refit_rule::slide_block(room) as usize).min(s.rows.len() / d.width());
                s.rows.drain(..n * d.width());
                s.dropped = s.dropped.saturating_add(n as u32);
                s.wait = Wait::AboveRoom;
            } else {
                let b = self.psi[j].clone();
                self.slide(j, &d, &b);
            }
        }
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

    /// The slide: the buffer's oldest quarter of the room frozen at `b`,
    /// each row's information `I_i(b)` and `s_i(b) + I_i(b) b` at its
    /// weight added to the frozen sums, and freed.
    fn slide(&mut self, j: usize, d: &Design, b: &[f64]) {
        let (np, p) = (d.np(), d.p());
        let width = d.width();
        let block = crate::refit_rule::slide_block(self.cfg.room_rows()) as usize;
        let s = &mut self.start[j];
        let n = block.min(s.rows.len() / width);
        if s.frozen == 0 {
            s.frozen_gram = vec![0.0; np * (np + 1) / 2];
            s.frozen_score = vec![0.0; np];
        }
        let theta = b[p];
        let w = &mut self.work.w;
        let mut ib = vec![0.0; np];
        for row in s.rows[..n * width].chunks_exact(width) {
            let (x, t, kind, v) = (&row[..d.nf], row[d.nf], row[d.nf + 1], row[d.nf + 2]);
            let Some(r) = fit::read_row(d.zg(x, b), theta, t, kind) else {
                continue;
            };
            d.tilde(x, t, w);
            // `I_i b = c w̃ (w̃'b)` (and `b_θ/θ²` on `θ` for an exact row).
            let wb: f64 = w.iter().zip(b).map(|(a, c)| a * c).sum();
            for (i, ibi) in ib.iter_mut().enumerate() {
                *ibi = r.c * w[i] * wb;
            }
            if r.exact {
                ib[p] += b[p] / (theta * theta);
            }
            for i in 0..np {
                let ci = v * r.c * w[i];
                for (m, wm) in w.iter().enumerate().take(i + 1) {
                    s.frozen_gram[fit::at(i, m)] += ci * wm;
                }
                s.frozen_score[i] += v * (r.g * w[i] + ib[i]);
            }
            if r.exact {
                s.frozen_gram[fit::at(p, p)] += v / (theta * theta);
                s.frozen_score[p] += v / theta;
            }
            s.frozen_w += v;
        }
        s.rows.drain(..n * width);
        s.frozen = s.frozen.saturating_add(n as u32);
    }
}
