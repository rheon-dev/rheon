//! The window both k-nearest-neighbor models search: its rows, its weights
//! and its clock, the scale read at a row, and the search ([`super`]'s
//! equations).

use std::cell::Cell;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::{KnnCfg, KnnMetric, KnnWeights};
use crate::Stamp;
use crate::clock_span::{HeldCap, Place};
use crate::model::Step;

/// The kept weight's scale past which the decay's origin moves: `2^128`.
const REBASE_AT: f64 = 3.402_823_669_209_385e38;

/// The window's rows in stamp order, oldest first: each row's features
/// (`p` a row), a value a target (NaN where absent; the classifier's one
/// is the class index), its kept weight, and under a clock window its
/// stamp.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct Ring {
    x: VecDeque<f64>,
    y: VecDeque<f64>,
    w: VecDeque<f64>,
    stamp: VecDeque<Stamp>,
}

/// Equal rows to the bit, so an absent target (NaN) equals itself.
impl PartialEq for Ring {
    fn eq(&self, o: &Self) -> bool {
        let bits = |a: &VecDeque<f64>, b: &VecDeque<f64>| {
            a.len() == b.len() && a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits())
        };
        bits(&self.x, &o.x) && bits(&self.y, &o.y) && bits(&self.w, &o.w) && self.stamp == o.stamp
    }
}

/// Where the clock stands: the one span clock ([`Place`]), whose summed
/// clock is the decay's, and the decay's origin on it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Clock {
    place: Place,
    /// A row is kept at its weight over `decay.factor(own - origin)`.
    origin: f64,
}

/// The window's rows, their weights and the clock (the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct KnnWindow {
    ring: Ring,
    /// Each target's weight over the window's rows it is present on.
    target_w: Vec<f64>,
    /// The window's weight: `n_eff`.
    w_sum: f64,
    clock: Clock,
    /// The bytes a row would have taken the state to, past the cap: from
    /// then on no row is learned.
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    warned: bool,
    /// A warning raised and not yet taken. Never state.
    #[serde(skip)]
    warning: Option<u64>,
    /// Each target's count of rows present in the window. Never state:
    /// formed from the ring on a restore.
    #[serde(skip)]
    present: Vec<usize>,
}

/// What a read works in, kept per thread so a row allocates nothing.
pub(crate) struct Scratch {
    /// Each feature's scale.
    pub s: Vec<f64>,
    /// Its inverse, where finite.
    pub inv: Vec<f64>,
    /// Each row's weight over the largest, for the scales.
    pub wn: Vec<f64>,
    /// Each window row's distance key from `from` on (the squared
    /// distance under the Euclidean metric), NaN where it is no neighbor.
    pub dist: Vec<f64>,
    /// The candidates of a target, then its `k` neighbors first: the
    /// distance key and the ring index.
    pub cand: Vec<(f64, u32)>,
    /// The neighbors' weights `a_i`.
    pub a: Vec<f64>,
    /// A copy of the targets' present counts, for a cut.
    pub present: Vec<usize>,
    /// The RBF's system.
    pub rbf: super::rbf::Work,
}

thread_local! {
    static SCRATCH: Cell<Scratch> = const {
        Cell::new(Scratch {
            s: Vec::new(),
            inv: Vec::new(),
            wn: Vec::new(),
            dist: Vec::new(),
            cand: Vec::new(),
            a: Vec::new(),
            present: Vec::new(),
            rbf: super::rbf::Work::new(),
        })
    };
}

/// Run `f` on this thread's scratch.
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    let mut s = SCRATCH.replace(Scratch {
        s: Vec::new(),
        inv: Vec::new(),
        wn: Vec::new(),
        dist: Vec::new(),
        cand: Vec::new(),
        a: Vec::new(),
        present: Vec::new(),
        rbf: super::rbf::Work::new(),
    });
    let r = f(&mut s);
    SCRATCH.set(s);
    r
}

/// The window as a read sees it: its rows from `from` on, of weight
/// `w_sum`, each target's weight written into the `Step`'s
/// `target_n_eff`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View {
    pub from: usize,
    pub w_sum: f64,
}

impl KnnWindow {
    pub fn new(n_targets: usize) -> Self {
        Self {
            ring: Ring::default(),
            target_w: vec![0.0; n_targets],
            w_sum: 0.0,
            clock: Clock::default(),
            over: None,
            warned: false,
            warning: None,
            present: vec![0; n_targets],
        }
    }

    fn t(&self) -> usize {
        self.target_w.len()
    }

    /// Target `j`'s weight over the window's rows it is present on.
    pub fn target_weight(&self, j: usize) -> f64 {
        self.target_w[j]
    }

    /// The rows the window holds now.
    pub fn len(&self) -> usize {
        self.ring.w.len()
    }

    /// Row `i`'s features.
    pub fn row(&self, cfg: &KnnCfg, i: usize) -> impl Iterator<Item = f64> + '_ {
        let p = cfg.n_features;
        self.ring.x.range(i * p..(i + 1) * p).copied()
    }

    /// Row `i`'s value of target `j`, NaN where absent.
    pub fn y(&self, i: usize, j: usize) -> f64 {
        self.ring.y[i * self.t() + j]
    }

    pub fn over(&self) -> Option<u64> {
        self.over
    }

    pub fn warned(&self) -> bool {
        self.warned
    }

    pub fn mark_warned(&mut self) {
        self.warned = true;
    }

    pub fn take_warning(&mut self) -> Option<u64> {
        self.warning.take()
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// The bytes the state holds now.
    pub fn bytes(&self, cfg: &KnnCfg) -> u64 {
        cfg.fixed_bytes(self.t()) + self.held_bytes(cfg)
    }

    /// The bytes the data sizes: a clock window's rows. A row window's are
    /// fixed.
    pub fn held_bytes(&self, cfg: &KnnCfg) -> u64 {
        if cfg.window_rows.is_some() {
            return 0;
        }
        self.len() as u64 * cfg.row_bytes(self.t())
    }

    /// Key the next learned row by `stamp`, under both clock windows and
    /// row-counted windows (so late-maturing `label_clock` rows sit and leave
    /// by their own feature-time stamp).
    pub fn stamp_next(&mut self, _cfg: &KnnCfg, stamp: Stamp) {
        self.clock.place.hand(stamp);
    }

    /// The stamp of the last row a clock window was handed; `None` for a
    /// row window, or before the first stamp.
    pub fn last_stamp(&self) -> Option<Stamp> {
        self.clock.place.last()
    }

    /// The row's own step of `d_clock`: the weights decay by its factor
    /// and the clock moves on. Nothing but the clock without a decay.
    fn advance(&mut self, cfg: &KnnCfg, d_clock: f64) {
        self.clock.place.step(d_clock);
        if !cfg.decays() {
            return;
        }
        let f = cfg.decay.factor(d_clock);
        self.w_sum *= f;
        for w in &mut self.target_w {
            *w *= f;
        }
    }

    /// The scale a row learned now is kept at: `1 / decay.factor(own -
    /// origin)`, after moving the origin to now where it would pass
    /// [`REBASE_AT`]; 1 without a decay.
    fn scale_now(&mut self, cfg: &KnnCfg) -> f64 {
        if !cfg.decays() {
            return 1.0;
        }
        let own = self.clock.place.own();
        let scale = cfg.decay.factor(self.clock.origin - own);
        if scale <= REBASE_AT {
            return scale;
        }
        let down = cfg.decay.factor(own - self.clock.origin);
        self.clock.origin = own;
        for w in &mut self.ring.w {
            *w *= down;
        }
        1.0
    }

    /// Whether the oldest row of a clock window has left at `now`.
    fn oldest_has_left(&self, cfg: &KnnCfg, now: Stamp) -> bool {
        self.left_at(cfg, now) > 0
    }

    /// How many of the oldest rows of a clock window have left at `now`.
    fn left_at(&self, cfg: &KnnCfg, now: Stamp) -> usize {
        let Some(span) = cfg.window_clock else {
            return 0;
        };
        self.ring
            .stamp
            .iter()
            .take_while(|&&s| cfg.closed.has_left(now, s, span))
            .count()
    }

    /// A row's weight at the clock as it stands, from its kept weight.
    fn weight_now(&self, cfg: &KnnCfg, kept: f64) -> f64 {
        if cfg.decays() {
            kept * cfg.decay.factor(self.clock.place.own() - self.clock.origin)
        } else {
            kept
        }
    }

    /// The weights left once row `i` of weight `w` leaves, `left` rows
    /// after it: each target's it was present on, and the window's. A
    /// weight whose rows have all left is 0, not what the subtractions
    /// leave.
    fn subtract(
        y: &VecDeque<f64>,
        i: usize,
        w: f64,
        left: usize,
        present: &mut [usize],
        tw: &mut [f64],
        w_sum: &mut f64,
    ) {
        let t = tw.len();
        for j in 0..t {
            if y[i * t + j].is_nan() {
                continue;
            }
            present[j] -= 1;
            tw[j] = if present[j] == 0 {
                0.0
            } else {
                (tw[j] - w).max(0.0)
            };
        }
        *w_sum = if left == 0 {
            0.0
        } else {
            (*w_sum - w).max(0.0)
        };
    }

    /// Take the oldest row out of the window.
    fn pop_oldest(&mut self, cfg: &KnnCfg) {
        if self.len() == 0 {
            return;
        }
        let (p, t) = (cfg.n_features, self.t());
        let w = self.weight_now(cfg, self.ring.w[0]);
        let left = self.len() - 1;
        Self::subtract(
            &self.ring.y,
            0,
            w,
            left,
            &mut self.present,
            &mut self.target_w,
            &mut self.w_sum,
        );
        self.ring.x.drain(..p);
        self.ring.y.drain(..t);
        self.ring.w.pop_front();
        self.ring.stamp.pop_front();
    }

    /// Drop a clock window's rows that have left at `now`.
    fn trim(&mut self, cfg: &KnnCfg, now: Stamp) {
        while self.oldest_has_left(cfg, now) {
            self.pop_oldest(cfg);
        }
    }

    /// The window as it stands at `key`, without the rows that have left
    /// by then, read without trimming: the first row in, the window's
    /// weight, and each target's into `tw`, each to the bit what a trim
    /// would leave.
    pub fn cut_at(&self, cfg: &KnnCfg, key: Stamp, tw: &mut Vec<f64>, s: &mut Scratch) -> View {
        tw.clear();
        tw.extend_from_slice(&self.target_w);
        let gone = self.left_at(cfg, key);
        let mut w_sum = self.w_sum;
        if gone > 0 {
            s.present.clear();
            s.present.extend_from_slice(&self.present);
            for i in 0..gone {
                let w = self.weight_now(cfg, self.ring.w[i]);
                Self::subtract(
                    &self.ring.y,
                    i,
                    w,
                    self.len() - 1 - i,
                    &mut s.present,
                    tw,
                    &mut w_sum,
                );
            }
        }
        View { from: gone, w_sum }
    }

    /// The window at the stamp handed for the next row, where an accessor
    /// read between the hand and the step reads it (hard rule 8).
    pub fn weights_handed(&self, cfg: &KnnCfg, tw: &mut Vec<f64>) -> f64 {
        with_scratch(|s| match self.clock.place.handed() {
            Some(key) => self.cut_at(cfg, key, tw, s).w_sum,
            None => {
                tw.clear();
                tw.extend_from_slice(&self.target_w);
                self.w_sum
            }
        })
    }

    /// The place on the clock of a row `d_clock` after the last.
    pub fn peek(&self, d_clock: f64) -> Stamp {
        self.clock.place.peek(d_clock)
    }

    /// One row of weight `weight` and targets `y` (NaN where absent):
    /// `read` writes the row's estimate from the window as it stands at the
    /// row, then the row is learned. A row of weight 0 is read and learns
    /// nothing; past the cap a row is read and not learned.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        cfg: &KnnCfg,
        x: &[f64],
        y: &[f64],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
        read: impl Fn(&Self, View, &mut Scratch, &mut Step),
    ) {
        let key = self.clock.place.peek(d_clock);
        let stamped = cfg.window_clock.is_some()
            || !self.ring.stamp.is_empty()
            || (self.len() == 0 && self.clock.place.handed().is_some());
        let ahead = |me: &Self, out: &mut Step| {
            with_scratch(|s| {
                let mut tw = std::mem::take(&mut out.target_n_eff);
                let v = me.cut_at(cfg, key, &mut tw, s);
                out.target_n_eff = tw;
                read(me, v, s, out);
            });
        };
        if self.over.is_some() {
            self.clock.place.discard_next();
            ahead(self, out);
            return;
        }
        if weight < f64::MIN_POSITIVE {
            // Subnormal weights (`0 < w < f64::MIN_POSITIVE ≈ 2.2e-308`, far
            // below `WEIGHT_FLOOR = 1e-100`) lose precision, overflow `1.0 / w`
            // to `+inf`, and would leave ghost entries rejected by `scale()` /
            // `search()`. Treat them as weight 0: counts in no clock (hard rule
            // 9), read from the window as it stands, nothing kept, and advance
            // any decay.
            ahead(self, out);
            self.advance(cfg, d_clock);
            return;
        }
        let cap = cfg.cap();
        if cfg.window_rows.is_none() {
            let row = cfg.row_bytes(self.t());
            let gone = self.left_at(cfg, key) as u64;
            let bytes = self.bytes(cfg) + row - gone * row;
            if !self.held_cap().admit(bytes, cap) {
                self.clock.place.discard_next();
                ahead(self, out);
                return;
            }
        }
        // The rows out of a clock window by now leave before the row is
        // read, and `n_eff` is the weight of the rows it reads (hard rule 8).
        self.trim(cfg, key);
        ahead(self, out);
        // The row's own decay, after its read, then the row.
        self.advance(cfg, d_clock);
        let at = if stamped {
            crate::window::stamp_slot(&self.ring.stamp, key)
        } else {
            self.len()
        };
        if cfg.window_rows.is_some_and(|n| at == 0 && self.len() >= n) {
            // Arrived older than every row already filling `window_rows`:
            // keep the `n` newest-stamped rows without evicting any of them.
            return;
        }
        let kept = weight * self.scale_now(cfg);
        let t = self.t();
        for (j, &v) in y.iter().enumerate().take(t) {
            if !v.is_nan() {
                self.target_w[j] += weight;
                self.present[j] += 1;
            }
        }
        self.w_sum += weight;
        let p = cfg.n_features;
        crate::window::insert_run(&mut self.ring.x, at * p, x.iter().copied());
        // A read scans the rows as one slice.
        self.ring.x.make_contiguous();
        crate::window::insert_run(&mut self.ring.y, at * t, y.iter().copied().take(t));
        crate::window::insert_run(&mut self.ring.w, at, [kept]);
        self.ring.w.make_contiguous();
        if stamped {
            crate::window::insert_run(&mut self.ring.stamp, at, [key]);
        }
        if cfg.window_rows.is_some_and(|n| self.len() > n) {
            self.pop_oldest(cfg);
        }
        if cfg.window_rows.is_none() {
            let bytes = self.bytes(cfg);
            self.held_cap().note(bytes, cap);
        }
    }

    /// The scale each feature's distance is divided by, into `s.s` and
    /// `s.inv`: the one given, or the window's own standard deviation over
    /// its rows from `from` on at their weights, 1 for a feature every row
    /// holds at one value.
    fn scale(&self, cfg: &KnnCfg, from: usize, s: &mut Scratch) {
        let p = cfg.n_features;
        s.s.clear();
        match &cfg.scale {
            Some(given) => s.s.extend_from_slice(given),
            None => {
                let n = self.len();
                let xs = self.ring.x.as_slices().0;
                let ws = self.ring.w.as_slices().0;
                let (xs, ws) = (&xs[from * p..n * p], &ws[from..n]);
                let ok = |w: f64| w >= f64::MIN_POSITIVE;
                let top = ws.iter().copied().filter(|&w| ok(w)).fold(0.0, f64::max);
                // Each row's weight over the largest, once: NaN for a row
                // that is no neighbor.
                s.wn.clear();
                s.wn.extend(ws.iter().map(|&w| if ok(w) { w / top } else { f64::NAN }));
                let mut sw = 0.0;
                let mut first = None;
                for (i, &w) in s.wn.iter().enumerate() {
                    if !w.is_nan() {
                        sw += w;
                        first.get_or_insert(i);
                    }
                }
                let Some(first) = first else {
                    s.s.resize(p, 1.0);
                    s.inv.clear();
                    s.inv.resize(p, 1.0);
                    return;
                };
                // Each feature's sums in the rows' order, `B` features at a
                // time so that their sums run side by side: the means', then
                // the squares'.
                const B: usize = 8;
                let f0 = &xs[first * p..(first + 1) * p];
                for j0 in (0..p).step_by(B) {
                    let wd = B.min(p - j0);
                    let (mut m, mut ss, mut held) = ([0.0; B], [0.0; B], [true; B]);
                    for (row, &w) in xs.chunks_exact(p).zip(&s.wn) {
                        if w.is_nan() {
                            continue;
                        }
                        for q in 0..wd {
                            let v = row[j0 + q];
                            m[q] += w * v;
                            held[q] &= f0[j0 + q] == v;
                        }
                    }
                    for mq in &mut m[..wd] {
                        *mq /= sw;
                    }
                    for (row, &w) in xs.chunks_exact(p).zip(&s.wn) {
                        if w.is_nan() {
                            continue;
                        }
                        for q in 0..wd {
                            let d = row[j0 + q] - m[q];
                            ss[q] += w * d * d;
                        }
                    }
                    for q in 0..wd {
                        let var = ss[q] / sw;
                        s.s.push(if held[q] || var.is_nan() || var <= 0.0 {
                            1.0
                        } else {
                            var.sqrt()
                        });
                    }
                }
            }
        }
        s.inv.clear();
        s.inv.extend(s.s.iter().map(|v| 1.0 / v));
    }

    /// The scaled difference of a feature: `Δ / s` as `Δ` times the
    /// inverse, or by the division where the inverse is not finite.
    #[inline]
    fn scaled(d: f64, j: usize, s: &Scratch) -> f64 {
        let inv = s.inv[j];
        if inv.is_finite() { d * inv } else { d / s.s[j] }
    }

    /// Every window row's distance key from `from` on to `x`, into
    /// `s.dist` (indexed from `from`), NaN for a row whose kept weight has
    /// fallen to 0, which is no neighbor.
    pub fn search(&self, cfg: &KnnCfg, x: &[f64], from: usize, s: &mut Scratch) {
        self.scale(cfg, from, s);
        let p = cfg.n_features;
        let n = self.len();
        s.dist.clear();
        let x = &x[..p];
        let xs = &self.ring.x.as_slices().0[from * p..n * p];
        let euclid = cfg.metric == KnnMetric::Euclidean;
        if s.inv.iter().all(|v| v.is_finite()) {
            // Four rows side by side, each row's key a sum over its features
            // in their order.
            let inv = &s.inv[..p];
            let mut quads = xs.chunks_exact(4 * p);
            for c in &mut quads {
                let mut acc = [0.0; 4];
                for j in 0..p {
                    for (r, a) in acc.iter_mut().enumerate() {
                        let d = (x[j] - c[r * p + j]) * inv[j];
                        *a += if euclid { d * d } else { d.abs() };
                    }
                }
                s.dist.extend_from_slice(&acc);
            }
            for row in quads.remainder().chunks_exact(p) {
                let mut acc = 0.0;
                for j in 0..p {
                    let d = (x[j] - row[j]) * inv[j];
                    acc += if euclid { d * d } else { d.abs() };
                }
                s.dist.push(acc);
            }
        } else {
            for row in xs.chunks_exact(p) {
                let mut acc = 0.0;
                for (j, (&xj, &v)) in x.iter().zip(row).enumerate() {
                    let d = Self::scaled(xj - v, j, s);
                    acc += if euclid { d * d } else { d.abs() };
                }
                s.dist.push(acc);
            }
        }
        // A row whose kept weight has fallen to 0 is no neighbor.
        for (d, &w) in s.dist.iter_mut().zip(self.ring.w.range(from..n)) {
            if w < f64::MIN_POSITIVE {
                *d = f64::NAN;
            }
        }
    }

    /// Target `j`'s `k` nearest neighbors among the rows [`Self::search`]
    /// keyed, into `s.cand[..k]`, nearest first and the earlier in the
    /// window first among equals: `false` where fewer than `k` rows hold
    /// the target.
    pub fn select(&self, cfg: &KnnCfg, j: usize, from: usize, s: &mut Scratch) -> bool {
        let k = cfg.n_neighbors;
        let t = self.t();
        s.cand.clear();
        for (off, &d) in s.dist.iter().enumerate() {
            let i = from + off;
            if !d.is_nan() && !self.ring.y[i * t + j].is_nan() {
                s.cand.push((d, i as u32));
            }
        }
        if s.cand.len() < k {
            return false;
        }
        let order = |a: &(f64, u32), b: &(f64, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if s.cand.len() > k {
            s.cand.select_nth_unstable_by(k - 1, order);
        }
        s.cand[..k].sort_unstable_by(order);
        true
    }

    /// The neighbor's distance from its key.
    pub fn distance(cfg: &KnnCfg, key: f64) -> f64 {
        match cfg.metric {
            KnnMetric::Euclidean => key.sqrt(),
            KnnMetric::Manhattan => key,
        }
    }

    /// Each of the `k` neighbors' weight `a_i` into `s.a`, relative to the
    /// largest (the module docs): `false` where they sum to nothing a
    /// division can read.
    pub fn neighbor_weights(&self, cfg: &KnnCfg, s: &mut Scratch) -> bool {
        let k = cfg.n_neighbors;
        let pick = &s.cand[..k];
        let top = pick
            .iter()
            .map(|&(_, i)| self.ring.w[i as usize])
            .fold(0.0, f64::max);
        s.a.clear();
        s.a.extend(pick.iter().map(|&(_, i)| self.ring.w[i as usize] / top));
        if cfg.weights == KnnWeights::Distance {
            // scikit-learn's rule: a neighbor at distance 0 (one whose
            // inverse distance is infinite) alone, else each by `1 / d_i`,
            // here `d_min / d_i`, the same ratios kept from overflow.
            let (mut zero, mut near) = (false, f64::INFINITY);
            for &(key, _) in pick {
                let d = Self::distance(cfg, key);
                zero |= (1.0 / d).is_infinite();
                near = near.min(d);
            }
            for (a, &(key, _)) in s.a.iter_mut().zip(pick) {
                let d = Self::distance(cfg, key);
                if zero {
                    if !(1.0 / d).is_infinite() {
                        *a = 0.0;
                    }
                } else {
                    *a *= near / d;
                }
            }
        }
        let sum: f64 = s.a.iter().sum();
        sum > 0.0 && sum.is_finite()
    }

    /// Whether a restored window has the shape the settings give it, and
    /// its present counts formed from its rows.
    pub fn restore_shape(&mut self, cfg: &KnnCfg, n_targets: usize) -> bool {
        let (p, t) = (cfg.n_features, n_targets);
        let r = &self.ring;
        let n = r.w.len();
        let finite_pos = |w: &f64| w.is_finite() && *w >= 0.0;
        let ok = self.target_w.len() == t
            && r.x.len() == n * p
            && r.y.len() == n * t
            && (r.stamp.len() == n || (cfg.window_clock.is_none() && r.stamp.is_empty()))
            && cfg.window_rows.is_none_or(|cap| n <= cap)
            && r.x.iter().all(|v| v.is_finite())
            && r.w.iter().all(finite_pos)
            && r.y.iter().all(|v| v.is_nan() || v.is_finite())
            && self.target_w.iter().all(finite_pos)
            && finite_pos(&self.w_sum)
            && self.clock.place.own().is_finite()
            && self.clock.origin.is_finite();
        if !ok {
            return false;
        }
        self.present = (0..t)
            .map(|j| (0..n).filter(|&i| !r.y[i * t + j].is_nan()).count())
            .collect();
        true
    }

    /// Every target value a row holds, for a check of their range.
    pub fn ys(&self) -> impl Iterator<Item = f64> + '_ {
        self.ring.y.iter().copied()
    }
}

#[cfg(test)]
#[path = "window_mutant_tests.rs"]
mod mutant_tests;
