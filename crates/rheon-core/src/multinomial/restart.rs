//! `multinomial`'s restart after a history of less than one row (the
//! module docs, *A history of less than one row*): `glm`'s line, read the
//! same way.

use super::*;

/// Whether rows that weigh `held` together, aged by the row's decay, weigh
/// less than one of their own and less than the row about to teach the
/// model: `held < m` and `held < w`, `m` the rows' own mean weight and `w`
/// the row's. The first clause counts in rows, so a heavy row among unit
/// weights does not meet it; the second in the weights' own units, so no
/// reading of `m` (a state written before it was kept reads it at 1) makes
/// a fit of many light rows read as none. Where the second fails the row
/// moves the moments by at most half (`w/(held + w) ≤ ½`), as every
/// stream's second row does, and is learned. It counts no rows and no gap.
/// `false` where `held` is NaN.
#[inline]
fn forgotten(held: f64, mean_weight: f64, weight: f64) -> bool {
    held < mean_weight && held < weight
}

impl Multinomial {
    /// Whether the model, on a row of weight `weight` that teaches it with
    /// decay `lam`, starts again (the module docs): the rows it learned,
    /// aged by the row's decay, weigh less than one of their own and less
    /// than the row ([`forgotten`]), and it has a fit that could be served
    /// or has been: its start committed, or a try has run (a fit that may
    /// be installed and served while the start waits). Before the first
    /// try the start's buffer is what its guards are for and nothing is
    /// served; a mark of one try, not of two buffered rows, keeps a dense
    /// stream at a half-life of under 1.44 rows from starting again on
    /// every other row.
    pub(super) fn forgets(&self, lam: f64, weight: f64) -> bool {
        #[cfg(test)]
        if self.work.hook.no_restart {
            return false;
        }
        (self.started() || self.start.tried > 0)
            && forgotten(lam * self.w_label, self.unit(), weight)
            && !self.fresh()
    }

    /// Whether the model is as [`Multinomial::new`] left it, as far as a
    /// row can tell: no weight, no information, every coefficient 0 and no
    /// row buffered. It has no history to forget.
    fn fresh(&self) -> bool {
        self.w_label == 0.0
            && self.params.iter().all(|&b| b == 0.0)
            && self.info.iter().all(|&g| g == 0.0)
            && self.start.rows.is_empty()
    }

    /// Start again as [`Multinomial::new`] starts (the module docs): the
    /// information, the coefficients, the labeled weight and its squares,
    /// the class weights, the weights' own size, the features' moments and
    /// references, the prior's pull and age, and the start, its buffer armed
    /// again. The shared weight (`n_eff`), the failures' count and the room's
    /// latch go on.
    pub(super) fn restart(&mut self) {
        let at_room = self.start.at_room;
        self.params.fill(0.0);
        self.info.fill(0.0);
        self.w_label = 0.0;
        self.class_w.fill(0.0);
        self.class_w2 = 0.0;
        self.w_d2 = 0.0;
        if self.kish.is_on() {
            self.kish = crate::sqsum::Squares::as_counts(&[0.0]);
        }
        self.own_size = Vec::new();
        self.about = Reference::default();
        self.mean.fill(0.0);
        self.spread.fill(0.0);
        self.pull = 0.0;
        self.ridge_age = 1.0;
        self.step_at = Vec::new();
        self.start = Start::new();
        self.start.at_room = at_room;
        self.work.read_ok = false;
        self.work.restarts += 1;
    }

    /// The restarts since the model was made or restored (the module docs,
    /// *A history of less than one row*): not state, a count for the tests
    /// and for a caller who asks how often it happens.
    pub fn restarts(&self) -> u64 {
        self.work.restarts
    }
}

#[cfg(test)]
#[path = "restart_tests.rs"]
mod restart_tests;
