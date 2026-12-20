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
    pub(super) fn learn(&mut self, j: usize, f: &[f64], t: f64, t2: f64, kind: f64, w: f64) {
        let d = self.cfg.design();
        if !self.start[j].done {
            let s = &mut self.start[j];
            s.rows.extend_from_slice(&f[..d.nf]);
            if d.two {
                s.rows.extend_from_slice(&[t, t2, kind, w]);
            } else {
                s.rows.extend_from_slice(&[t, kind, w]);
            }
            s.learned = s.learned.saturating_add(1);
        }
        if self.started(j) {
            self.recurse(j, f, (t, t2), kind, w);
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
        let held_w: f64 = s.rows.chunks_exact(d.width()).map(|r| d.parts(r).4).sum();
        let scale = (held_w + s.frozen_w).max(unit);
        let frozen = (s.frozen > 0).then(|| Frozen {
            gram: &s.frozen_gram,
            score: &s.frozen_score,
            exact: s.frozen_exact,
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
                self.install(j, &d, psi);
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
                    self.drop_oldest(j, &d, block);
                }
            }
        }
        // A state loaded under a smaller room sheds blocks until it fits.
        while self.start[j].held(d.width()) > room && !self.start[j].done {
            if self.psi[j].is_empty() {
                self.drop_oldest(j, &d, crate::refit_rule::slide_block(room) as usize);
            } else {
                let b = self.psi[j].clone();
                self.slide(j, &d, &b);
            }
        }
    }

    /// With no fit, the buffer's oldest `block` rows dropped at the room,
    /// and their exact weight taken out of the gate's count `n_e`, which
    /// counts the exact rows the fit can be read from (each buffered row's
    /// weight is decayed to now, as the count is).
    fn drop_oldest(&mut self, j: usize, d: &Design, block: usize) {
        let width = d.width();
        let s = &mut self.start[j];
        let n = block.min(s.rows.len() / width);
        let (mut w, mut w2) = (0.0, 0.0);
        for r in s.rows[..n * width].chunks_exact(width) {
            if r[width - 2] == fit::EXACT {
                w += r[width - 1];
                w2 += r[width - 1] * r[width - 1];
            }
        }
        s.rows.drain(..n * width);
        s.dropped = s.dropped.saturating_add(n as u32);
        s.wait = Wait::AboveRoom;
        self.exact_w[j] = (self.exact_w[j] - w).max(0.0);
        self.exact_w2[j] = (self.exact_w2[j] - w2).max(0.0);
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
    fn install(&mut self, j: usize, d: &Design, b: Vec<f64>) {
        let np = d.np();
        let s = &self.start[j];
        let mut gram = s.frozen_gram.clone();
        let mut score = s.frozen_score.clone();
        gram.resize(np * (np + 1) / 2, 0.0);
        score.resize(np, 0.0);
        let (exact, _) = fit::sums(d, &s.rows, &b, &mut gram, &mut score, &mut self.work.w);
        self.exact[j] = exact + s.frozen_exact;
        self.gram[j] = gram;
        self.score[j] = score;
        self.psi[j] = b;
        self.work.fac_ok[j] = false;
    }

    /// The slide: the buffer's oldest quarter of the room frozen at `b`,
    /// its rows' sums at their weights ([`fit::sums`]) added to the frozen
    /// ones, and freed.
    fn slide(&mut self, j: usize, d: &Design, b: &[f64]) {
        let np = d.np();
        let width = d.width();
        let block = crate::refit_rule::slide_block(self.cfg.room_rows()) as usize;
        let s = &mut self.start[j];
        let n = block.min(s.rows.len() / width);
        if s.frozen == 0 {
            s.frozen_gram = vec![0.0; np * (np + 1) / 2];
            s.frozen_score = vec![0.0; np];
        }
        let (exact, all) = fit::sums(
            d,
            &s.rows[..n * width],
            b,
            &mut s.frozen_gram,
            &mut s.frozen_score,
            &mut self.work.w,
        );
        s.frozen_exact += exact;
        s.frozen_w += all;
        s.rows.drain(..n * width);
        s.frozen = s.frozen.saturating_add(n as u32);
    }
}
