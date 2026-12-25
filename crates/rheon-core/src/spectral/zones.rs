//! A window's target under the guard (PLAN 798; the module docs, "A
//! level"): whether the rows it holds are of one value or of a spread its
//! sums of squares lost, read from what is linear in the rows. A block of
//! one row holds that row to an ulp (`b = fl(w x)`), so a window of such
//! blocks is rebuilt about its mean exactly; blocks of several rows are
//! read by their means and by the window's `X_k − m U_k`, summed afresh.
//! Without a window, a loaded state's counts of its sums' roundings
//! (PLAN 800).

use super::*;

/// Whether every block of the window holds at most one row of target `j`:
/// `a == 0`, or `q == a·a`, exact for a single row (`a = w`, `q = w·w`). A
/// block a row is the default cadence, and a shift, a flatten or a rebuild
/// keeps it.
pub(super) fn one_row_blocks(win: &SpectralWindow, j: usize) -> bool {
    win.blocks.iter().all(|b| {
        let t = &b.sums[j];
        t.a == 0.0 || t.q == t.a * t.a
    })
}

/// Whether sums `[a, b, s, q]` are under the guard at a level: weight, a
/// spread at or under `SPREAD · S`, and a mean off the anchor.
pub(super) fn under_the_guard([a, b, s, _]: [f64; 4]) -> bool {
    if a.is_nan() || a <= 0.0 {
        return false;
    }
    let m = b / a;
    let yy = s - m * b;
    let seen = yy > Spectral::SPREAD * s;
    !seen && m != 0.0
}

impl Spectral {
    /// Target `j`'s weight and weighted sum over every block, each decayed
    /// from its last row to the clock: the window's mean as the total
    /// written afresh holds it.
    fn from_blocks(win: &SpectralWindow, cfg: &SpectralCfg, j: usize) -> (f64, f64) {
        let (mut a, mut b) = (0.0, 0.0);
        for blk in &win.blocks {
            let g = cfg.decay.factor(win.clock - blk.last);
            a += g * blk.sums[j].a;
            b += g * blk.sums[j].b;
        }
        (a, b)
    }

    /// Under one row a block: where the blocks' values `b/a` are apart
    /// ([`values_apart`]), a spread is certified, and the window's mean
    /// about the anchor is what it is rebuilt about.
    pub(super) fn blocks_apart(win: &SpectralWindow, cfg: &SpectralCfg, j: usize) -> Option<f64> {
        let values = win
            .blocks
            .iter()
            .map(|blk| &blk.sums[j])
            .filter(|t| t.a > 0.0)
            .map(|t| t.b / t.a);
        if !values_apart(values) {
            return None;
        }
        // The decay is read only once the values are apart: a window of
        // one value at a level, read under the guard at every cut, pays a
        // division a block.
        let (a, b) = Self::from_blocks(win, cfg, j);
        (a > 0.0).then_some(b / a)
    }

    /// Under blocks of several rows: whether their sums certify a spread
    /// that `N` rows' roundings cannot leave (`N` the rows the blocks with
    /// weight hold): a block's mean off the window's by more than `8 ε N
    /// |m|`, or the window's `X_k − m U_k`, summed afresh from the blocks,
    /// past [`LINEAR`]` ε N |m| A`.
    pub(super) fn several_apart(win: &SpectralWindow, cfg: &SpectralCfg, j: usize) -> bool {
        let (a, b) = Self::from_blocks(win, cfg, j);
        let weighted = a > 0.0;
        if !weighted {
            return false;
        }
        let m = b / a;
        let rows = win
            .blocks
            .iter()
            .filter(|blk| blk.sums[j].a > 0.0)
            .map(|blk| blk.rows)
            .sum::<usize>() as f64;
        let rounding = 8.0 * f64::EPSILON * rows * m.abs();
        let off = win
            .blocks
            .iter()
            .map(|blk| &blk.sums[j])
            .filter(|t| t.a > 0.0)
            .any(|t| (t.b / t.a - m).abs() > rounding);
        if off {
            return true;
        }
        let (nf, ls) = (cfg.frequencies.len(), cfg.lomb_scargle());
        let mut fresh = Sums::new(nf, ls);
        for blk in &win.blocks {
            let g = cfg.decay.factor(win.clock - blk.last);
            add_turned_one(
                &mut fresh,
                &blk.sums[j],
                cfg,
                blk.origin - win.reference,
                g,
                1.0,
            );
        }
        fresh.a > 0.0 && certifies_spread(&fresh, fresh.b / fresh.a, rows, fresh.a)
    }

    /// Target `j`'s window rebuilt about `m` further from its anchor: each
    /// block of one row moved exactly ([`Sums::shift_one_row`]), the anchor
    /// with it, and the closed blocks' total written afresh for the target.
    pub(super) fn rebuild(
        win: &mut SpectralWindow,
        cfg: &SpectralCfg,
        anchors: &mut Vec<f64>,
        j: usize,
        m: f64,
    ) {
        for blk in &mut win.blocks {
            blk.sums[j].shift_one_row(m);
        }
        let r = anchor_of(anchors, j) + m;
        set_anchor(anchors, cfg.n_targets, j, r);
        let Some(total) = win.total.get_mut(j) else {
            return;
        };
        total.zero();
        let closed = win.blocks.len().saturating_sub(1);
        for blk in win.blocks.iter().take(closed) {
            let g = cfg.decay.factor(win.clock - blk.last);
            add_turned_one(total, &blk.sums[j], cfg, blk.origin - win.reference, g, 1.0);
        }
    }
}

/// [`add_turned`] for one target's sums: `src` turned by `e^{−iω d}` (`V`
/// by `e^{−2iω d}`), times `g`, added to `dst` with `sign`, in the same
/// arithmetic.
fn add_turned_one(dst: &mut Sums, src: &Sums, cfg: &SpectralCfg, d: f64, g: f64, sign: f64) {
    let ls = cfg.lomb_scargle();
    let m = sign * g;
    for (k, f) in cfg.frequencies.iter().enumerate() {
        let [c, sn] = rotation(std::f64::consts::TAU * f * d);
        let [c2, s2] = if ls {
            rotation(2.0 * std::f64::consts::TAU * f * d)
        } else {
            [1.0, 0.0]
        };
        let t =
            |z: [f64; 2], c: f64, sn: f64| [m * (c * z[0] + sn * z[1]), m * (c * z[1] - sn * z[0])];
        let (x, u) = (t(src.x[k], c, sn), t(src.u[k], c, sn));
        dst.x[k] = [dst.x[k][0] + x[0], dst.x[k][1] + x[1]];
        dst.u[k] = [dst.u[k][0] + u[0], dst.u[k][1] + u[1]];
        if let (Some(o), Some(&v)) = (dst.v.get_mut(k), src.v.get(k)) {
            let v = t(v, c2, s2);
            *o = [o[0] + v[0], o[1] + v[1]];
        }
    }
    dst.a += m * src.a;
    dst.b += m * src.b;
    dst.q += m * g * src.q;
    dst.s += m * src.s;
}

/// The count `G` a state saved without one starts from, for sums of
/// weight `a` and squared weights `q`: `a (n + 1)/2`, `n = a²/q` Kish's
/// rows (1 where that is not a number or under 1), so that `2G/A` is
/// `n + 1`. That is the count at weights of one size, without a decay
/// (`n + 1` rows) and at a decay's steady state (`2/(1 − λ)`), which is
/// all `A` and `Q` say of the roundings the sums took: at weights of very
/// unequal size the true count is bounded by neither, and no start is
/// exact. It is never under 2, and is formed so that neither end of the
/// legal weights overflows or vanishes (`A³` overflows past `A` near
/// `5.6e102`). 0 where the sums have no weight.
pub(super) fn loaded_count(a: f64, q: f64) -> f64 {
    if a > 0.0 {
        let n = a * a / q;
        let n = if n.is_finite() && n >= 1.0 { n } else { 1.0 };
        0.5 * a * (n + 1.0)
    } else {
        0.0
    }
}

impl Spectral {
    /// A loaded state's clock owed to each target's sums without a window:
    /// none where it has no record, which a state saved before it was kept
    /// holds exactly, since it turned the sums on every row.
    pub(super) fn load_owed(&mut self) -> Result<(), StateError> {
        let live = self.cfg.window.is_none();
        if !live {
            return if self.owed.is_empty() {
                Ok(())
            } else {
                Err(crate::model::damaged(
                    "spectral",
                    "it owes a turn to sums under a window",
                ))
            };
        }
        if self.owed.is_empty() {
            self.owed = vec![0.0; self.cfg.n_targets];
        }
        let owed = self.owed.len() == self.cfg.n_targets && self.owed.iter().all(|o| o.is_finite());
        if owed {
            Ok(())
        } else {
            Err(crate::model::damaged(
                "spectral",
                "its clock owed is not one finite number a target",
            ))
        }
    }

    /// A loaded state's counts of its sums' roundings ([`SpectralCfg::counts_roundings`]):
    /// one finite count of at least 0 a target where the model keeps them,
    /// none elsewhere. A state saved before they were kept has none, and
    /// takes [`loaded_count`] a target: from the next row on each is
    /// counted.
    pub(super) fn load_counts(&mut self) -> Result<(), StateError> {
        if !self.cfg.counts_roundings() {
            return if self.counts.is_empty() {
                Ok(())
            } else {
                Err(crate::model::damaged(
                    "spectral",
                    "it keeps counts of roundings outside lomb_scargle with detrend and no window",
                ))
            };
        }
        if self.counts.is_empty() {
            self.counts = self.sums.iter().map(|s| loaded_count(s.a, s.q)).collect();
        }
        let counted = self.counts.len() == self.cfg.n_targets
            && self.counts.iter().all(|g| g.is_finite() && *g >= 0.0);
        if counted {
            Ok(())
        } else {
            Err(crate::model::damaged(
                "spectral",
                "its counts of roundings are not one finite number of at least 0 a target",
            ))
        }
    }
}

#[cfg(test)]
mod tests;
