//! The window of a state saved before its sums were its own (schema 77 and
//! earlier): each snapshot holds the model's sums over every row before it,
//! and becomes the sums of the rows since, by the subtraction the state was
//! read by.

use super::window::{MarginalMoments, PairSums};
use super::*;
use crate::gaps::Bounds;
use crate::window::{Side, covariance_floor, raise};

/// One truncated `(weight, mean, mean, centred second moment)`: `A(t) −
/// f·A(u)` by the centred pooling identity `window::truncated` uses. Last,
/// the rounding the subtraction can leave in the second moment,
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
) -> Option<(f64, f64, f64, f64, f64)> {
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
    Some((wn, a, b, cut, 64.0 * f64::EPSILON * (terms + level)))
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
        let all = self.bounds_len();
        win.snaps.convert(1, all, |at, f, old, bounds| {
            let f = f.map_or_else(|| decay.factor(clock - at.clock), |f| f[0]);
            self.since(&old, f, about, bounds)
        });
        self.win = Some(win);
        self.x_runs = crate::Runs::off();
        self.y_runs = crate::Runs::off();
        self.qt_lo = Vec::new();
        self.clear_rows();
    }

    /// The numbers [`Self::convert_window`]'s bounds are: the pairs', then one
    /// above 0 where the lag moments were filled in by the means
    /// ([`crate::MarginalLags::complete`]), for [`Self::lags_filled`].
    pub(super) fn bounds_len(&self) -> usize {
        Bounds::len(self.cfg.n_targets, self.cfg.n_features) + 1
    }

    /// Whether the window holds lag moments of a state that kept less than
    /// they are read from, filled in as if each lagged value were one of the
    /// window's rows: off by about the lag over the window's rows, and by any
    /// amount past a far value, where a lag correlation outside `[-1, 1]` is
    /// that error and not the rows'.
    pub(super) fn lags_filled(&self) -> bool {
        (self.win.as_ref())
            .and_then(|win| win.snaps.rounding())
            .is_some_and(|(_, bounds)| bounds.last().is_some_and(|&b| b > 0.0))
    }

    /// The sums of the rows learned since the snapshot `old`, `f` the factor
    /// that brings its weights to now. `about` says whether the lag moments
    /// were about the origin. `bounds` ([`Bounds`]) are raised to the rounding
    /// in the moments of each pair.
    fn since(
        &self,
        old: &MarginalMoments,
        f: f64,
        about: bool,
        bounds: &mut [f64],
    ) -> MarginalMoments {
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
                let own = &mut bounds[t * Bounds::len(1, p)..][..Bounds::len(1, p)];
                *held = self.target_since(old, f, t, &mut out, own);
            }
        }
        if let (Some(lag), Some(now)) = (self.lag.as_deref(), out.lag.take()) {
            // The model's own sums over the matched rows, where they are of
            // every row. Each side is brought to the origin by its own means
            // before the two are subtracted: the rows' moments about the
            // means of all rows so far, which a state older than the origin
            // kept, subtract as a covariance does, less `r g d d'`.
            // Sides over the matched rows that a load partway began are of a
            // window whose every row came after it, and not of every row.
            let now = if whole { lag.whole_moments(now) } else { now };
            let then = old.lag.clone().filter(|_| !whole);
            let kept =
                about && now.matching() && then.as_ref().is_none_or(crate::LagMoments::matching);
            let now = lag.complete(now, (about, kept), &self.mx, &self.my);
            out.lag = Some(match then {
                Some(then) => {
                    let then = lag.complete(then, (about, kept), &old.mx, &old.my);
                    crate::LagMoments::since(&now, &then, f, &self.wt, &old.wt, &held)
                }
                None if whole => now,
                // Never written: a snapshot beside lags holds theirs.
                None => now.emptied(),
            });
            if !kept && let Some(filled) = bounds.last_mut() {
                *filled = 1.0;
            }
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
        bounds: &mut [f64],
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
        let Some((w, my, _, syy, y_floor)) = y.filter(|_| then.is_none() || rows > 0) else {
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
        raise(&mut bounds[0], w, y_floor);
        let (of_x, of_xy) = bounds[1..].split_at_mut(p);
        for (i, (of_x, of_xy)) in r.zip(of_x.iter_mut().zip(of_xy)) {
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
            let (Some((_, mx, _, sxx, x_floor)), Some((_, _, _, sxy, _))) = (x, c) else {
                continue;
            };
            let x_held = first.and_then(|first| self.x_runs.started_by(n * p, i, first));
            (out.mx[i], out.sxx[i], out.sxy[i]) = match x_held {
                Some(value) => (value, 0.0, 0.0),
                None => (mx, sxx, sxy),
            };
            if y_held.is_some() || x_held.is_some() {
                out.sxy[i] = 0.0;
            }
            raise(of_x, w, x_floor);
            raise(of_xy, w, self.covariance_floor(old, (t, i), w, (sxx, syy)));
        }
        (out.my[t], out.syy[t]) = match y_held {
            Some(value) => (value, 0.0),
            None => (my, syy),
        };
        true
    }

    /// The rounding that the covariance of pair `i` of target `t` over the
    /// window can hold ([`crate::window::covariance_floor`]; docs/PLAN.md
    /// task 981). `w` is the target's weight in the window and `left` the two
    /// variances there. A snapshot with no count of rows bounds the rounding
    /// by every row.
    fn covariance_floor(
        &self,
        old: &MarginalMoments,
        (t, i): (usize, usize),
        w: f64,
        left: (f64, f64),
    ) -> f64 {
        let x = Side {
            mean: self.mx[i],
            then: old.mx[i],
            live: self.sxx[i],
            left: left.0.max(0.0),
        };
        let y = Side {
            mean: self.my[t],
            then: old.my[t],
            live: self.syy[t],
            left: left.1.max(0.0),
        };
        let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
        let rows = self.rows_t[t].saturating_sub(then.unwrap_or(0));
        let floor = covariance_floor(self.wt[t] / w, x, y, rows);
        if floor.is_nan() { f64::INFINITY } else { floor }
    }

    /// The moments of pair `j` of target `t` as `sums` has them, judged by
    /// the rounding that a state's sums brought, `bounds` by `f` of it: a
    /// variance inside it is read as none, and the covariance with it
    /// (Cauchy-Schwarz) unless that is above every rounding it can hold. The
    /// target's is lost and not 0, NaN, where its covariance with some
    /// feature is: the target did move (docs/PLAN.md task 981).
    #[cold]
    pub(super) fn judged(
        &self,
        (t, j): (usize, usize),
        mut sums: PairSums,
        (f, bounds): (f64, &[f64]),
    ) -> PairSums {
        use crate::window::inside;
        let of = Bounds::of(bounds, self.cfg.n_features, t);
        let w = sums.w;
        if crate::ewcov::pool::no_weight(w) {
            return sums;
        }
        let moved = |i: usize, sxy: f64| sxy != 0.0 && !inside(sxy.abs(), w, f * of.c[i]);
        let gone = |v: f64, bound: f64| inside(v, w, f * bound);
        let (x_gone, y_gone) = (gone(sums.sxx, of.z[j]), gone(sums.syy, of.y));
        let own = moved(j, sums.sxy);
        if y_gone {
            let any = own || (0..self.cfg.n_features).any(|i| moved(i, self.pooled_sums(t, i).sxy));
            sums.syy = if any { f64::NAN } else { 0.0 };
        }
        if x_gone {
            sums.sxx = 0.0;
        }
        if (x_gone || y_gone) && !own {
            sums.sxy = 0.0;
        }
        sums
    }
}
