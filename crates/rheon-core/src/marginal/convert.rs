//! The window of a state saved before its sums were its own (schema 77 and
//! earlier): each snapshot holds the model's sums over every row before it,
//! and becomes the sums of the rows since, by the subtraction the state was
//! read by.

use super::window::MarginalMoments;
use super::*;

/// One truncated `(weight, mean, mean, centred second moment)`: `A(t) −
/// f·A(u)` by the centred pooling identity `window::truncated` uses. Last,
/// whether the second moment is above the subtraction's rounding, by
/// `crate::truncated`'s bound: `64 ε` of the terms subtracted and of the
/// means' rounding at their level. A variance no larger carries no digit of
/// the window's spread (docs/PLAN.md task 217). `None` where no weight is
/// left.
pub(super) fn cut(
    (w, w_old, f): (f64, f64, f64),
    (ma, mb): (f64, f64),
    (ma_old, mb_old): (f64, f64),
    s: f64,
    s_old: f64,
) -> Option<(f64, f64, f64, f64, bool)> {
    let wo = f * w_old;
    let wn = w - wo;
    // A remainder at rounding size is an empty window, not a tiny one
    // (`window::EMPTY_FRACTION`, review C2).
    if wn <= crate::window::EMPTY_FRACTION * w || !wn.is_finite() {
        return None;
    }
    let (ratio, g) = (wo / wn, w / wn);
    let (da, db) = (ma_old - ma, mb_old - mb);
    let a = ma - ratio * da;
    let b = mb - ratio * db;
    let cut = g * s - ratio * s_old - ratio * g * da * db;
    let terms = g * s.abs() + ratio * s_old.abs();
    let level = 0.5
        * ratio
        * g
        * (da.abs() * (mb.abs() + mb_old.abs()) + db.abs() * (ma.abs() + ma_old.abs()));
    let resolved = cut.abs() > 64.0 * f64::EPSILON * (terms + level);
    Some((wn, a, b, cut, resolved))
}

impl Marginal {
    /// Whether a snapshot of such a state has this model's shape.
    pub(super) fn has_prefix(&self, s: &MarginalMoments) -> bool {
        let (p, t) = (self.cfg.n_features, self.cfg.n_targets);
        [&s.wt, &s.qt, &s.my, &s.syy].iter().all(|v| v.len() == t)
            && (s.qt_lo.is_empty() || s.qt_lo.len() == t)
            && s.qt_lo.iter().all(|v| v.is_finite())
            // A low part only beside a live one (PLAN 778).
            && (s.qt_lo.is_empty() || !self.qt_lo.is_empty())
            && s.rows.as_ref().is_none_or(|r| r.len() == t)
            && [&s.mx, &s.sxx, &s.sxy].iter().all(|v| v.len() == p * t)
            && match (&s.lag, &self.lag) {
                (Some(sl), Some(l)) => sl.matches(l),
                (Some(_), None) => false,
                (None, _) => true,
            }
    }

    /// Make each snapshot of such a state the sums of the rows since it, and
    /// the model's own sums those of no row.
    pub(super) fn convert_window(&mut self) {
        if !self.win.as_ref().is_some_and(|w| w.snaps.is_of_prefixes()) {
            return;
        }
        let Some(mut win) = self.win.take() else {
            return;
        };
        let about = self.lag.as_ref().is_some_and(|l| l.origin().is_some());
        if let Some(lag) = self.lag.as_mut() {
            lag.take_origin(&self.wt, &self.mx, &self.my);
        }
        let (decay, clock) = (self.cfg.decay, win.clock);
        win.snaps.convert(1, |at, f, old| {
            let f = f.map_or_else(|| decay.factor(clock - at.clock), |f| f[0]);
            self.since(&old, f, about)
        });
        self.win = Some(win);
        self.x_runs = crate::Runs::off();
        self.y_runs = crate::Runs::off();
        self.qt_lo = Vec::new();
        self.clear_rows();
    }

    /// The sums of the rows learned since the snapshot `old`, `f` the factor
    /// that brings its weights to now. `about` says whether the lag moments
    /// were about the origin.
    fn since(&self, old: &MarginalMoments, f: f64, about: bool) -> MarginalMoments {
        let (p, n) = (self.cfg.n_features, self.cfg.n_targets);
        let mut out = MarginalMoments {
            w_sum: self.w_sum,
            wt: self.wt.clone(),
            qt: self.qt.clone(),
            my: self.my.clone(),
            syy: self.syy.clone(),
            mx: self.mx.clone(),
            sxx: self.sxx.clone(),
            sxy: self.sxy.clone(),
            rows: Some(self.rows_t.clone()),
            lag: self.lag.as_ref().map(|l| l.moments()),
            qt_lo: Vec::new(),
            my_lo: self.my_lo.clone(),
            mx_lo: self.mx_lo.clone(),
        };
        let whole = old.w_sum == 0.0;
        let mut held = vec![true; n];
        if !whole {
            let left = self.w_sum - f * old.w_sum;
            let none = left <= crate::window::EMPTY_FRACTION * self.w_sum || !left.is_finite();
            out.w_sum = if none { 0.0 } else { left };
            for (t, held) in held.iter_mut().enumerate() {
                *held = self.target_since(old, f, t, &mut out);
            }
        }
        if let (Some(lag), Some(now)) = (self.lag.as_deref(), out.lag.take()) {
            let sums = match (&old.lag, whole) {
                // The model's own sums over the matched rows, where they are
                // of every row.
                (_, true) => Some(lag.whole_moments(now)),
                (Some(then), false) => Some(crate::LagMoments::since(
                    &now, then, f, &self.wt, &old.wt, &held,
                )),
                // Never written: a snapshot beside lags holds theirs.
                (None, false) => None,
            };
            let sums = sums.unwrap_or_else(|| lag.moments().emptied());
            out.lag = Some(lag.complete(sums, about, &out.mx, &out.my));
        }
        debug_assert!(out.mx.len() == p * n);
        out
    }

    /// Target `t`'s part of [`Self::since`]; whether the window holds a row
    /// of it.
    fn target_since(
        &self,
        old: &MarginalMoments,
        f: f64,
        t: usize,
        out: &mut MarginalMoments,
    ) -> bool {
        let (p, n) = (self.cfg.n_features, self.cfg.n_targets);
        let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
        let rows = self.rows_t[t].saturating_sub(then.unwrap_or(0));
        let ws = (self.wt[t], old.wt[t], f);
        let y = cut(
            ws,
            (self.my[t], self.my[t]),
            (old.my[t], old.my[t]),
            self.syy[t],
            old.syy[t],
        );
        let r = t * p..(t + 1) * p;
        // The subtraction reads and leaves each mean as one double.
        out.my_lo[t] = 0.0;
        out.mx_lo[r.clone()].fill(0.0);
        // Its learned rows now less the snapshot's, an exact count where the
        // weights' difference is a remainder rounding leaves above 0
        // (docs/PLAN.md task 217); a snapshot with no count reads as holding
        // rows.
        let Some((w, my, _, syy, y_spread)) = y.filter(|_| then.is_none() || rows > 0) else {
            for v in [&mut out.wt, &mut out.qt, &mut out.my, &mut out.syy] {
                v[t] = 0.0;
            }
            for v in [&mut out.mx, &mut out.sxx, &mut out.sxy] {
                v[r.clone()].fill(0.0);
            }
            if let Some(n) = out.rows.as_mut() {
                n[t] = 0;
            }
            return false;
        };
        let q = crate::sqsum::window_q(
            self.qt[t],
            self.qt_lo.get(t).copied(),
            old.qt[t],
            old.qt_lo.get(t).copied(),
            f,
            then.map(|_| rows),
        );
        out.wt[t] = w;
        out.qt[t] = crate::sqsum::window_sum(w, q, self.rows_t[t], then);
        if let Some(n) = out.rows.as_mut() {
            n[t] = rows;
        }
        // A slot that held one value over every row inside the window has no
        // spread there, which its run says and the subtraction cannot
        // (docs/PLAN.md task 94).
        let first = then.map(|r| r + 1);
        let y_held = first.and_then(|first| self.y_runs.started_by(n, t, first));
        let y_left = if y_spread { syy.max(0.0) } else { 0.0 };
        let mut y_moved = false;
        for i in r {
            let x = cut(
                ws,
                (self.mx[i], self.mx[i]),
                (old.mx[i], old.mx[i]),
                self.sxx[i],
                old.sxx[i],
            );
            let c = cut(
                ws,
                (self.mx[i], self.my[t]),
                (old.mx[i], old.my[t]),
                self.sxy[i],
                old.sxy[i],
            );
            let (Some((_, mx, _, sxx, x_spread)), Some((_, _, _, sxy, _))) = (x, c) else {
                continue;
            };
            let x_held = first.and_then(|first| self.x_runs.started_by(n * p, i, first));
            (out.mx[i], out.sxx[i], out.sxy[i]) = match x_held {
                Some(value) => (value, 0.0, 0.0),
                None => (mx, if x_spread { sxx.max(0.0) } else { 0.0 }, sxy),
            };
            if y_held.is_some() || x_held.is_some() {
                out.sxy[i] = 0.0;
            } else if !(x_spread && y_spread) {
                // A side with no spread left has no covariance
                // (Cauchy-Schwarz), unless the covariance is above every
                // rounding it can hold (docs/PLAN.md task 981).
                if self.moved_together(old, (t, i), w, (out.sxx[i], y_left), sxy) {
                    y_moved = true;
                } else {
                    out.sxy[i] = 0.0;
                }
            }
        }
        (out.my[t], out.syy[t]) = match y_held {
            Some(value) => (value, 0.0),
            // Lost, not 0, where the target moved with some feature.
            None if !y_spread && y_moved => (my, f64::NAN),
            None => (my, y_left),
        };
        true
    }

    /// Whether pair `i` of target `t`, a side of which has a variance the
    /// window cannot resolve, still has a covariance `sxy` above every
    /// rounding it can hold ([`crate::window::covariance_resolved`];
    /// docs/PLAN.md task 981). `w` is the target's weight in the window and
    /// `left` the two variances there. A snapshot with no count of rows
    /// bounds the rounding by every row.
    fn moved_together(
        &self,
        old: &MarginalMoments,
        (t, i): (usize, usize),
        w: f64,
        left: (f64, f64),
        sxy: f64,
    ) -> bool {
        use crate::window::{Side, covariance_resolved};
        let x = Side {
            mean: self.mx[i],
            then: old.mx[i],
            live: self.sxx[i],
            left: left.0,
        };
        let y = Side {
            mean: self.my[t],
            then: old.my[t],
            live: self.syy[t],
            left: left.1,
        };
        let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
        let rows = self.rows_t[t].saturating_sub(then.unwrap_or(0));
        covariance_resolved(sxy, self.wt[t] / w, x, y, rows)
    }
}
