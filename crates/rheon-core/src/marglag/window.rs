//! The lag moments of some of a window's rows ([`super::LagMoments`]),
//! pooled with those of others ([`crate::Stacks`]). Each is a mean over a
//! target's rows about the fixed origin ([`super::LagOrigin`]), so two sets
//! pool as `a C1 + b C2`, `a` and `b` their shares of the target's weight.

use super::*;

/// The families of the lag moments in the order they are written, each as
/// how many runs of targets it holds and its numbers a target: `l` lags,
/// `c` of them cross, `p` features.
fn families(p: usize, l: usize, c: usize) -> [(usize, usize); 9] {
    [
        (l, 1),     // cyy
        (l, p),     // cxx
        (c, p),     // cxy
        (c, p),     // cyx
        (l, p),     // bx
        (l, 1),     // by
        (l, p),     // matched: ax
        (4 * l, 1), // ayx, wx, ay, wy
        (c, p),     // axy
    ]
}

#[inline]
fn blend(out: &mut [f64], newer: &[f64], older: &[f64], (a, b): (f64, f64)) {
    for ((o, &n), &e) in out.iter_mut().zip(newer).zip(older) {
        *o = a * n + b * e;
    }
}

impl LagMoments {
    fn all(&self) -> impl Iterator<Item = (&[f64], usize)> + '_ {
        let t = self.cyy.first().map_or(0, Vec::len);
        [
            &self.cyy, &self.cxx, &self.cxy, &self.cyx, &self.bx, &self.by,
        ]
        .into_iter()
        .flatten()
        .map(move |v| (&v[..], v.len() / t.max(1)))
    }

    /// `self` with the older rows of `other`, `mix` each target's shares.
    pub(crate) fn pool_in(&mut self, other: &Self, mix: &[(f64, f64)]) {
        let was = self.clone();
        let d = was.matched().d;
        let to = [
            &mut self.cyy,
            &mut self.cxx,
            &mut self.cxy,
            &mut self.cyx,
            &mut self.bx,
            &mut self.by,
        ];
        let each = to.into_iter().flatten().zip(was.all()).zip(other.all());
        for ((out, (newer, width)), (older, _)) in each {
            for (t, &mix) in mix.iter().enumerate() {
                let r = t * width..(t + 1) * width;
                blend(&mut out[r.clone()], &newer[r.clone()], &older[r], mix);
            }
        }
        let c = self.cxy.len();
        let mut at = 0;
        for (runs, width) in [(d.l, d.p), (4 * d.l, 1), (c, d.p)] {
            for _ in 0..runs {
                for &mix in mix {
                    let r = at..at + width;
                    let (n, o) = (&was.matched[r.clone()], &other.matched[r.clone()]);
                    blend(&mut self.matched[r], n, o, mix);
                    at += width;
                }
            }
        }
    }

    /// Moments of these lags over no row.
    pub(crate) fn emptied(&self) -> Self {
        let none = |m: &[Vec<f64>]| m.iter().map(|v| vec![0.0; v.len()]).collect();
        Self {
            p: self.p,
            cyy: none(&self.cyy),
            cxx: none(&self.cxx),
            cxy: none(&self.cxy),
            cyx: none(&self.cyx),
            bx: none(&self.bx),
            by: none(&self.by),
            matched: vec![0.0; self.matched.len()],
        }
    }

    /// [`Self::pool_in`] over the words of the two, `dims` the dimensions of
    /// both, written where `out` begins; `false` where they are of no window.
    pub(crate) fn pool_words(
        out: &mut [f64],
        newer: &[f64],
        older: &[f64],
        (p, t): (usize, usize),
        dims: &[usize],
        mix: impl Fn(usize) -> (f64, f64),
    ) -> bool {
        let l = dims.first().copied().unwrap_or(0);
        let c = dims.get((1 + l) * 2).copied().unwrap_or(0);
        let all: usize = families(p, l, c).iter().map(|&(n, w)| n * t * w).sum();
        let matched = Matched::len(p, t, l, c);
        // Six families' counts and lengths, then the sides'.
        if dims.len() != 6 + 4 * l + 2 * c + 1
            || dims.last() != Some(&matched)
            || newer.len() != 1 + all
            || older.len() != 1 + all
            || out.len() != 1 + all
        {
            return false;
        }
        out[0] = newer[0];
        let mut at = 1;
        for (runs, width) in families(p, l, c) {
            for _ in 0..runs {
                for i in 0..t {
                    let r = at..at + width;
                    let (n, o) = (&newer[r.clone()], &older[r.clone()]);
                    blend(&mut out[r], n, o, mix(i));
                    at += width;
                }
            }
        }
        true
    }

    /// The moments of a window's rows, from `now`, the model's over every
    /// row, and `then`, those before the window's first: `f` the factor that
    /// brings `then`'s weights to now, `wt` and `wt_then` the targets'
    /// weights of the two, and `held` whether the window holds rows of a
    /// target. What a state saved before the window's sums were its own was
    /// read by.
    pub(crate) fn since(
        now: &Self,
        then: &Self,
        f: f64,
        wt: &[f64],
        wt_then: &[f64],
        held: &[bool],
    ) -> Self {
        let mix: Vec<(f64, f64)> = (0..wt.len())
            .map(|t| {
                let gone = f * wt_then[t];
                let left = wt[t] - gone;
                if held[t] {
                    (wt[t] / left, -gone / left)
                } else {
                    (0.0, 0.0)
                }
            })
            .collect();
        let mut out = now.clone();
        let sides = now.matching() && then.matching();
        if sides {
            out.pool_in(then, &mix);
        } else {
            out.matched = Vec::new();
            let bare = Self {
                matched: Vec::new(),
                ..then.clone()
            };
            out.pool_bare(&bare, &mix);
        }
        out
    }

    /// [`Self::pool_in`] where the sides over the matched rows are not kept.
    fn pool_bare(&mut self, other: &Self, mix: &[(f64, f64)]) {
        let was = self.clone();
        let to = [
            &mut self.cyy,
            &mut self.cxx,
            &mut self.cxy,
            &mut self.cyx,
            &mut self.bx,
            &mut self.by,
        ];
        let each = to.into_iter().flatten().zip(was.all()).zip(other.all());
        for ((out, (newer, width)), (older, _)) in each {
            for (t, &mix) in mix.iter().enumerate() {
                let r = t * width..(t + 1) * width;
                blend(&mut out[r.clone()], &newer[r.clone()], &older[r], mix);
            }
        }
    }

    /// The moments of a state saved before a part of them was kept, made
    /// whole so that they read as they did: `mx` and `my` are the pairs' and
    /// the targets' means over the same rows, `origin` the point the model
    /// takes them about. Moments about the running means are brought to the
    /// origin as if both sides had the rows' own means there; the sides over
    /// the matched rows are those of rows which all have their partner.
    pub(crate) fn completed(
        mut self,
        about: bool,
        mx: &[f64],
        my: &[f64],
        origin: &LagOrigin,
    ) -> Self {
        let (p, t, l, c) = (self.p, my.len(), self.cyy.len(), self.cxy.len());
        let (ox, oy) = (&origin.x, &origin.y);
        let dx: Vec<f64> = mx
            .iter()
            .enumerate()
            .map(|(i, m)| m - ox[i % p.max(1)])
            .collect();
        let dy: Vec<f64> = my.iter().zip(oy).map(|(m, o)| m - o).collect();
        if !about {
            self.bx = vec![dx.clone(); l];
            self.by = vec![dy.clone(); l];
            for li in 0..l {
                for i in 0..p * t {
                    self.cxx[li][i] += dx[i] * dx[i];
                }
                for i in 0..t {
                    self.cyy[li][i] += dy[i] * dy[i];
                }
            }
            for ci in 0..c {
                for i in 0..p * t {
                    self.cxy[ci][i] += dx[i] * dy[i / p];
                    self.cyx[ci][i] += dx[i] * dy[i / p];
                }
            }
        }
        if self.matched.is_empty() {
            let d = Matched { p, t, l };
            let mut m = vec![0.0; Matched::len(p, t, l, c)];
            for li in 0..l {
                for i in 0..t {
                    m[d.ax(li, i)].copy_from_slice(&dx[i * p..(i + 1) * p]);
                    m[d.scalar(0, li, i)] = dy[i];
                    m[d.scalar(1, li, i)] = 1.0;
                    m[d.scalar(2, li, i)] = dy[i];
                    m[d.scalar(3, li, i)] = 1.0;
                }
            }
            for ci in 0..c {
                for i in 0..t {
                    m[d.axy(ci, i)].copy_from_slice(&dx[i * p..(i + 1) * p]);
                }
            }
            self.matched = m;
        }
        self
    }
}

impl MarginalLags {
    /// `now`, the model's own moments, without the sides over the matched rows
    /// where those began after the others did.
    pub(crate) fn whole_moments(&self, mut now: LagMoments) -> LagMoments {
        if !self.origin.as_ref().is_some_and(LagOrigin::whole) {
            now.matched = Vec::new();
        }
        now
    }

    /// [`LagMoments::completed`] about this model's origin.
    pub(crate) fn complete(
        &self,
        sums: LagMoments,
        about: bool,
        mx: &[f64],
        my: &[f64],
    ) -> LagMoments {
        match self.origin.as_ref() {
            Some(o) => sums.completed(about, mx, my, o),
            None => sums,
        }
    }

    /// The moments of one learned row alone, about the origin, from the ring
    /// as it stands before the row.
    pub(crate) fn row_moments(&self, x: &[f64], y: &[Option<f64>]) -> LagMoments {
        let mut out = self.moments().emptied();
        let Some(o) = self.origin.as_ref() else {
            return out;
        };
        let (p, d, depth) = (self.p, o.dims(), self.ring_x.len());
        let cross_of = self.cross_of();
        for (li, &lag) in self.lags.iter().enumerate() {
            if lag > depth {
                continue;
            }
            let back = depth - lag;
            let x_back = &self.ring_x[back];
            for (t, yt) in y.iter().enumerate() {
                let Some(yt) = *yt else { continue };
                let dy = yt - o.y[t];
                let dy_back = self.ring_y[back][t].map(|v| v - o.y[t]);
                let r = t * p..(t + 1) * p;
                let m = &mut out.matched;
                (m[d.scalar(0, li, t)], m[d.scalar(1, li, t)]) = (dy, 1.0);
                if let Some(v) = dy_back {
                    out.cyy[li][t] = dy * v;
                    out.by[li][t] = v;
                    (m[d.scalar(2, li, t)], m[d.scalar(3, li, t)]) = (dy, 1.0);
                }
                let sides = out.cxx[li][r.clone()]
                    .iter_mut()
                    .zip(&mut out.bx[li][r.clone()]);
                let ax = &mut m[d.ax(li, t)];
                for ((((xx, bx), ax), (&x, &xb)), &ox) in
                    sides.zip(ax).zip(x.iter().zip(x_back)).zip(&o.x)
                {
                    let (now, then) = (x - ox, xb - ox);
                    (*xx, *bx, *ax) = (now * then, then, now);
                }
                let Some(ci) = cross_of[li] else { continue };
                for ((yx, &xb), &ox) in out.cyx[ci][r.clone()].iter_mut().zip(x_back).zip(&o.x) {
                    *yx = dy * (xb - ox);
                }
                if let Some(v) = dy_back {
                    let axy = &mut m[d.axy(ci, t)];
                    let cxy = &mut out.cxy[ci][r];
                    for (((xy, axy), &x), &ox) in cxy.iter_mut().zip(axy).zip(x).zip(&o.x) {
                        (*xy, *axy) = ((x - ox) * v, x - ox);
                    }
                }
            }
        }
        out
    }

    /// Every moment back to that of no row; the ring, the lags and the
    /// origin stay.
    pub(crate) fn clear_sums(&mut self) {
        for m in [&mut self.cyy, &mut self.cxx, &mut self.cxy, &mut self.cyx] {
            for v in m {
                v.fill(0.0);
            }
        }
        if let Some(o) = self.origin.as_mut() {
            for v in o.bx.iter_mut().chain(&mut o.by) {
                v.fill(0.0);
            }
            let d = o.dims();
            o.matched = vec![0.0; Matched::len(d.p, d.t, d.l, self.cxy.len())];
            o.whole = true;
        }
    }

    /// The origin of a state saved before there was one: each feature's mean
    /// in `mx`, a target after another's, and each target's in `my`, of the
    /// targets with weight in `wt`; a value not known so is the first learned
    /// one.
    pub(crate) fn take_origin(&mut self, wt: &[f64], mx: &[f64], my: &[f64]) {
        if self.origin.is_some() {
            return;
        }
        let mut o = LagOrigin::new(self.p, self.t, self.lags.len(), self.cross_lags().len());
        if let Some(t) = wt.iter().position(|&w| w > 0.0) {
            o.x.copy_from_slice(&mx[t * self.p..(t + 1) * self.p]);
            o.x_set.fill(true);
        }
        for (t, &w) in wt.iter().enumerate() {
            if w > 0.0 {
                (o.y[t], o.y_set[t]) = (my[t], true);
            }
        }
        self.origin = Some(o);
    }
}

/// What a state saved before the sides over the matched rows were kept
/// lacked of them.
#[cfg(test)]
mod before {
    use super::*;

    impl LagMoments {
        pub(crate) fn forget_sides(&mut self) {
            self.matched.clear();
        }
    }

    impl MarginalLags {
        /// The sides as such a state loads: none.
        pub(crate) fn forget_sides(&mut self) {
            if let Some(o) = self.origin.as_mut() {
                (o.matched, o.whole) = (Vec::new(), false);
            }
        }

        /// The sides started at 0 at a load partway.
        pub(crate) fn start_sides(&mut self) {
            if let Some(o) = self.origin.as_mut() {
                o.matched.fill(0.0);
                o.whole = false;
            }
        }
    }
}
