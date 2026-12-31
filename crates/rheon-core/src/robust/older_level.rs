//! The level of a `quantile` saved under an older schema
//! ([`super::quantile_level`]).

use super::*;

impl Robust {
    /// The stores of a state of schema `from` as this build goes on with them.
    /// One of 75 or earlier has none, and starts one from what it holds. One of
    /// 76 goes on as it is with its bet begun again, since that was on two
    /// cells and no row's place was kept.
    pub(super) fn level_from_schema(&mut self, from: u32) {
        if from < 76 && self.level.is_empty() {
            self.level_of_an_older_state();
        }
        if from < 77 {
            self.level.iter_mut().for_each(LevelStore::bet_again);
        }
    }

    /// The stores of a state saved before them ([`LevelStore`]).
    ///
    /// One whose refit waits holds its rows, and is read as a new fit is; the
    /// sizes `|e|` it holds of their one-pass residuals, which its scale is
    /// read from, get the sign of the row's residual at the fit that stands
    /// ([`RefitBuf::sign_sizes`]), so that the scale is about their centre. Of
    /// the rest only the sizes of the residuals are left, some of them against
    /// a fit that did not stand yet, and no level is read of those: its store
    /// is empty, and what it was served at counts for the rows it learned
    /// before, beside those it scores from here on.
    fn level_of_an_older_state(&mut self) {
        if !matches!(self.cfg.loss, RobustLoss::Quantile { .. })
            || self.cfg.huber_scale != HuberScale::Mad
        {
            return;
        }
        self.level = vec![LevelStore::new(self.cfg.n_features); self.cfg.n_targets];
        let off = usize::from(self.cfg.fit_intercept);
        for j in 0..self.cfg.n_targets {
            // The features' means over every row where it has them, and else
            // its band's.
            let (band, every) = (&self.cov[j], self.spread.get(j));
            let of = |i: usize| every.map_or_else(|| band.mean(i + off), |d| d.mean(i));
            self.level[j].centre_mut().start(self.wobs[j], of);
            if let Some(b) = self.beta.as_ref().map(|b| &b[j])
                && let Some(held) = self.refit.get_mut(j)
            {
                let at = |x: &[f64], y: f64| y - fitted(b, x, off == 1);
                held.sign_sizes(at, self.cfg.n_features);
            }
            if self.level_reads_rows(j) {
                continue;
            }
            if let Some(held) = self.refit.get(j).filter(|b| b.open()).cloned() {
                self.level_from(j, &held.rows(self.cfg.n_features));
            } else {
                self.level[j].lacks(self.wobs[j]);
            }
        }
    }
}
