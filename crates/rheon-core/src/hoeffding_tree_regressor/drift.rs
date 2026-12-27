//! The regression tree's alternate subtrees under `alternates` (PLAN 784): the
//! walk that watches each node of the main tree on a row's path, grows, races,
//! swaps in and drops the alternates, and their byte accounting. The tests and
//! bounds are [`crate::tree_drift`]'s.

use std::cell::Cell;

use super::{
    HoeffdingTreeRegressorCfg, Link, NodeRef, REG_BRANCH_BYTES, REG_LEAF_BYTES, RegAlt, RegLeaf,
    RegTree, RegWatch, reg_struct_bytes_with,
};
use crate::ddsketch::Mapping as DdSketchMapping;
use crate::leaf_linear::{LeafLinear, LeafQuantiles};
use crate::tree_drift::{
    ALT_BYTES, AltRace, COUNTER_BYTES, ErrorRise, Verdict, WATCH_BYTES, read_slack,
};

use super::qo::TargetVar;

thread_local! {
    /// The branches above the node a walk is at, on the main tree's path.
    static ABOVE: Cell<Option<Box<Above>>> = const { Cell::new(None) };
    /// One target tree's read along the main path, taken before the row.
    pub(super) static PATH: Cell<Option<Box<RegPathRead>>> = const { Cell::new(None) };
}

/// The branches above the node a walk is at, by index.
#[derive(Debug, Default)]
struct Above(Vec<usize>);

/// A leaf's read of a row under `alternates`, taken before the row.
#[derive(Debug, Clone, Copy)]
struct LeafRead {
    /// The leaf's prediction (`NAN` where it has none).
    pred: f64,
    /// The spread the watch holds the residual to ([`RegTree::watch_scale_at`]).
    scale: Option<f64>,
    /// What rounding can move the residual against the spread by
    /// ([`read_slack`]).
    slack: f64,
}

impl LeafRead {
    const NONE: Self = Self {
        pred: f64::NAN,
        scale: None,
        slack: 0.0,
    };

    /// The watch's error at target `y`: whether the residual is past the
    /// spread, by more than their rounding. `None` where the leaf reads
    /// nothing.
    #[inline]
    fn exceeds(&self, y: f64) -> Option<bool> {
        let scale = self.scale.filter(|_| self.pred.is_finite())?;
        Some((y - self.pred).abs() - scale > self.slack)
    }

    /// Whether this read is the closer to `y` than `other`, `None` for a tie
    /// within the two predictions' rounding or where either reads nothing.
    #[inline]
    fn closer(&self, other: &Self, y: f64) -> Option<bool> {
        let d = (y - self.pred).abs() - (y - other.pred).abs();
        // Each prediction's own rounding is within half its slack.
        (d.abs() > 0.5 * (self.slack + other.slack)).then_some(d < 0.0)
    }
}

/// A row's read along one target tree's main path under `alternates`, taken
/// before the row: per node on the path, top-down, its alternate's leaf and
/// pre-row `(pred, watch_scale)`, and the `(pred_below, scale_below)` from
/// below the node (the main leaf's, or the read of the lowest alternate under
/// the node that leads its race).
#[derive(Debug, Default)]
pub(super) struct RegPathRead {
    /// Per node: its alternate's leaf, where one lives, and whether the
    /// alternate leads its race.
    alt_leaf: Vec<Option<(usize, bool)>>,
    /// Per node: its alternate's pre-row read (`NAN` where none or empty).
    alt_read: Vec<LeafRead>,
    /// Per node: the read from below it.
    below: Vec<LeafRead>,
}

impl RegPathRead {
    pub(super) fn clear(&mut self) {
        self.alt_leaf.clear();
        self.alt_read.clear();
        self.below.clear();
    }
}

/// A watched node: a branch or a leaf, by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Branch(usize),
    Leaf(usize),
}

impl RegTree {
    /// Packed structural bytes with `dl` more leaves, `db` more branches and
    /// `da` more alternates: [`reg_struct_bytes_with`] plus `tree_extra_bytes`,
    /// and under `alternates` each node's watch, each live alternate's fields
    /// and the counters.
    pub(super) fn struct_bytes_with(
        &self,
        cfg: &HoeffdingTreeRegressorCfg,
        dl: usize,
        db: usize,
        da: usize,
    ) -> u64 {
        let base = reg_struct_bytes_with(
            self.leaves.len() + dl,
            self.branches.len() + db,
            cfg.leaf_extra_bytes(),
        )
        .saturating_add(cfg.tree_extra_bytes());
        if cfg.alternates.is_none() {
            return base;
        }
        let alts = self.n_live_alternates() + da;
        base.saturating_add(COUNTER_BYTES)
            .saturating_add(
                WATCH_BYTES
                    .saturating_mul((self.branches.len() + db + self.leaves.len() + dl) as u64),
            )
            .saturating_add(ALT_BYTES.saturating_mul(alts as u64))
    }

    /// The alternates' packed bytes, all told (their nodes, leaf extras,
    /// watches, fields, and their active leaves' observers), and the part of
    /// it that is those active leaves' observer reserves.
    pub(super) fn alt_bytes(&self, cfg: &HoeffdingTreeRegressorCfg) -> (u64, u64) {
        let reserve = cfg.obs_reserve();
        let leaf_b = REG_LEAF_BYTES
            .saturating_add(cfg.leaf_extra_bytes())
            .saturating_add(WATCH_BYTES);
        let (mut total, mut obs) = (0u64, 0u64);
        let mut stack = Vec::new();
        for w in self.all_watches() {
            let Some(alt) = w.alt else { continue };
            total = total.saturating_add(ALT_BYTES);
            stack.push(alt.root);
            while let Some(node) = stack.pop() {
                match node {
                    NodeRef::Branch(b) => {
                        let br = self.branches[b as usize];
                        total = total.saturating_add(REG_BRANCH_BYTES + WATCH_BYTES);
                        stack.push(br.left);
                        stack.push(br.right);
                    }
                    NodeRef::Leaf(l) => {
                        let lf = &self.leaves[l as usize];
                        total = total.saturating_add(leaf_b);
                        if lf.active {
                            total = total.saturating_add(reserve);
                            obs = obs.saturating_add(reserve);
                        }
                    }
                }
            }
        }
        (total, obs)
    }

    /// Which leaves belong to an alternate subtree.
    pub(super) fn alt_leaf_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.leaves.len()];
        let mut stack = Vec::new();
        for w in self.all_watches() {
            let Some(alt) = w.alt else { continue };
            stack.push(alt.root);
            while let Some(node) = stack.pop() {
                match node {
                    NodeRef::Branch(b) => {
                        let br = self.branches[b as usize];
                        stack.push(br.left);
                        stack.push(br.right);
                    }
                    NodeRef::Leaf(l) => mask[l as usize] = true,
                }
            }
        }
        mask
    }

    /// Whether an alternate's leaf may split: the alternates stay within their
    /// share of `tree_cap`, and the tree stays within `tree_cap`.
    pub(super) fn may_grow_alt(&self, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) -> bool {
        let Some(alt) = cfg.alternates else {
            return false;
        };
        let reserve = cfg.obs_reserve();
        let (total, obs) = self.alt_bytes(cfg);
        let add = REG_BRANCH_BYTES
            .saturating_add(2 * WATCH_BYTES)
            .saturating_add(REG_LEAF_BYTES)
            .saturating_add(cfg.leaf_extra_bytes())
            .saturating_add(reserve);
        total.saturating_add(add) <= alt.budget(tree_cap)
            && self
                .struct_bytes_with(cfg, 1, 1, 0)
                .saturating_add(obs)
                .saturating_add(reserve)
                <= tree_cap
    }

    /// Each branch's watch, then each leaf's.
    pub(super) fn all_watches(&self) -> impl Iterator<Item = &RegWatch> {
        self.watches.iter().chain(&self.leaf_watches)
    }

    /// Alternates currently growing on this target's tree.
    pub(super) fn n_live_alternates(&self) -> usize {
        self.all_watches().filter(|w| w.alt.is_some()).count()
    }

    /// The watch at `at`.
    fn watch_mut(&mut self, at: At) -> &mut RegWatch {
        match at {
            At::Branch(b) => &mut self.watches[b],
            At::Leaf(l) => &mut self.leaf_watches[l],
        }
    }

    /// Grow an alternate at `at` (of depth `depth`): one empty leaf, where the
    /// alternates' share and `tree_cap` hold it.
    fn spawn_alt(&mut self, at: At, depth: u16, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) {
        let Some(alt) = cfg.alternates else {
            return;
        };
        let reserve = cfg.obs_reserve();
        let (total, obs) = self.alt_bytes(cfg);
        if total.saturating_add(cfg.alt_leaf_bytes()) > alt.budget(tree_cap)
            || self
                .struct_bytes_with(cfg, 1, 0, 1)
                .saturating_add(obs)
                .saturating_add(reserve)
                > tree_cap
        {
            return;
        }
        let li = self.leaves.len() as u32;
        self.leaves.push(RegLeaf::new(
            depth,
            TargetVar::default(),
            0.0,
            cfg.effective_max_depth(),
            cfg.merit_preprune,
            Vec::new(),
        ));
        self.leaf_watches.push(RegWatch::default());
        if !self.leaf_models.is_empty() {
            self.leaf_models
                .push(LeafLinear::new(cfg.n_features, &cfg.leaf_model));
        }
        if !self.leaf_quantiles.is_empty() {
            self.leaf_quantiles.push(LeafQuantiles::default());
        }
        self.watch_mut(at).alt = Some(RegAlt {
            root: NodeRef::Leaf(li),
            race: AltRace::default(),
        });
        self.drift_counts.grown += 1;
        // Main-tree leaves give up what the alternate's share takes.
        self.enforce_cap(cfg, tree_cap);
    }

    /// Under a cap that no longer holds the alternates, drop them all.
    pub(super) fn fit_alternates_to_cap(&mut self, cfg: &HoeffdingTreeRegressorCfg, tree_cap: u64) {
        let Some(alt) = cfg.alternates else {
            return;
        };
        if self.alt_bytes(cfg).0 <= alt.budget(tree_cap) {
            return;
        }
        for w in self.watches.iter_mut().chain(&mut self.leaf_watches) {
            if w.alt.take().is_some() {
                self.drift_counts.pruned += 1;
            }
        }
        self.compact(cfg);
    }

    /// Hang `target` at `link`.
    pub(super) fn set_link(&mut self, link: Link, target: NodeRef) {
        match link {
            Link::Root => self.root = target,
            Link::Left(p) => self.branches[p].left = target,
            Link::Right(p) => self.branches[p].right = target,
            Link::Alt(p) => {
                if let Some(a) = self.watches[p].alt.as_mut() {
                    a.root = target;
                }
            }
            Link::LeafAlt(l) => {
                if let Some(a) = self.leaf_watches[l].alt.as_mut() {
                    a.root = target;
                }
            }
        }
    }

    /// Scale used for the binary drift indicator `|y - pred_below| > scale`
    /// at leaf `li`: the leaf model's out-of-sample residual spread (or `0.0`
    /// on a noiseless linear leaf with `> 1` effective row), falling back to
    /// the leaf's target spread (or `0.0` on a noiseless leaf with `> 1`
    /// effective row). `None` until the leaf has `> 1` effective row.
    #[inline]
    pub(super) fn watch_scale_at(&self, li: usize) -> Option<f64> {
        let leaf_scale = || {
            let lf = &self.leaves[li];
            let n = lf.stats.n;
            if n <= 0.0 {
                return None;
            }
            let denom = n - lf.stats_w2 / n;
            if denom > 8.0 * f64::EPSILON * n && denom.is_finite() {
                let v = (lf.stats.s / denom).max(0.0);
                v.is_finite().then(|| v.sqrt())
            } else {
                None
            }
        };
        if !self.leaf_models.is_empty() {
            self.leaf_models[li]
                .residual_scale_or_zero()
                .or_else(leaf_scale)
        } else {
            leaf_scale()
        }
    }

    /// Leaf `li`'s read of `x`.
    fn leaf_read(&self, li: usize, x: &[f64], cfg: &HoeffdingTreeRegressorCfg) -> LeafRead {
        let pred = self.predict_leaf(li, x, cfg);
        let st = &self.leaves[li].stats;
        // NaN at an empty leaf, whose margin is then 0.
        let sd = (st.s / st.n).sqrt();
        LeafRead {
            pred,
            scale: self.watch_scale_at(li),
            slack: read_slack(self.rows_learned, pred, sd),
        }
    }

    /// Read `x` along the main path under `alternates`, filling `pr` with each
    /// node's alternate and below reads (`(pred_below, scale_below)` from the
    /// actual leader leaf). Returns `(emitted_leaf_index, emitted_pred)`.
    pub(super) fn path_read(
        &self,
        x: &[f64],
        cfg: &HoeffdingTreeRegressorCfg,
        pr: &mut RegPathRead,
    ) -> (usize, f64) {
        pr.clear();
        let mut node = self.root;
        let mut lead_any = false;
        let main_li = loop {
            let (watch, hung) = match node {
                NodeRef::Branch(b) => (&self.watches[b as usize], Link::Alt(b as usize)),
                NodeRef::Leaf(l) => (&self.leaf_watches[l as usize], Link::LeafAlt(l as usize)),
            };
            match watch.alt {
                Some(alt) => {
                    let (ali, _) = self.alt_leaf_of(alt.root, hung, x);
                    let read = self.leaf_read(ali, x, cfg);
                    let leads = read.pred.is_finite() && alt.race.leads();
                    lead_any |= leads;
                    pr.alt_leaf.push(Some((ali, leads)));
                    pr.alt_read.push(read);
                }
                None => {
                    pr.alt_leaf.push(None);
                    pr.alt_read.push(LeafRead::NONE);
                }
            }
            match node {
                NodeRef::Branch(b) => {
                    let br = self.branches[b as usize];
                    node = if x[br.feature as usize] <= br.threshold {
                        br.left
                    } else {
                        br.right
                    };
                }
                NodeRef::Leaf(l) => break l as usize,
            }
        };
        let n = pr.alt_leaf.len();
        let main = self.leaf_read(main_li, x, cfg);
        pr.below.resize(n, main);
        if !lead_any {
            return (main_li, main.pred);
        }
        let mut comp = (main_li, main);
        for j in (0..n).rev() {
            pr.below[j] = comp.1;
            if let Some((ali, true)) = pr.alt_leaf[j] {
                comp = (ali, pr.alt_read[j]);
            }
        }
        (comp.0, comp.1.pred)
    }

    /// Emitted leaf index and prediction for `x` (following any leading
    /// alternate when `alternates` is active).
    pub(super) fn emitted_leaf_and_pred(
        &self,
        x: &[f64],
        cfg: &HoeffdingTreeRegressorCfg,
    ) -> (usize, f64) {
        if cfg.alternates.is_some() {
            crate::scratch::lend(&PATH, |pr| self.path_read(x, cfg, pr))
        } else {
            let li = self.leaf_of(x);
            (li, self.predict_leaf(li, x, cfg))
        }
    }

    /// The leaf an alternate rooted at `root` (hung at `link`) reaches for
    /// `x`, and where it hangs.
    fn alt_leaf_of(&self, root: NodeRef, mut link: Link, x: &[f64]) -> (usize, Link) {
        let mut node = root;
        while let NodeRef::Branch(b) = node {
            let br = self.branches[b as usize];
            if x[br.feature as usize] <= br.threshold {
                node = br.left;
                link = Link::Left(b as usize);
            } else {
                node = br.right;
                link = Link::Right(b as usize);
            }
        }
        match node {
            NodeRef::Leaf(l) => (l as usize, link),
            NodeRef::Branch(_) => unreachable!(),
        }
    }

    /// Learn `(x, y)` at `(w, w2_row)` under `alternates`: updates tree-level
    /// counters (`target_weight`, `rows_learned`) and normalized conformal
    /// calibration once from the emitted pre-row read, walks the main path to
    /// update watches and race/grow/swap/prune alternates, and teaches the
    /// reached main leaf.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn learn_with_drift(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        w2_row: f64,
        emitted_li: usize,
        emitted_pred: f64,
        pr: &RegPathRead,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) {
        self.target_weight += w;
        self.rows_learned += 1;
        if self.leaf_conformal.is_some()
            && emitted_pred.is_finite()
            && let Some(scale_pre) = self.leaf_scale_at(emitted_li)
        {
            let norm = (y - emitted_pred).abs() / scale_pre;
            if norm.is_finite()
                && let Some(conf) = self.leaf_conformal.as_mut()
            {
                conf.push(norm, w);
            }
        }
        if self.rows_learned.is_multiple_of(Self::recheck_grace(cfg))
            && self.leaves.iter().any(|l| l.capped)
            && self.rows_learned.is_multiple_of(self.recheck_interval(cfg))
        {
            self.enforce_cap(cfg, tree_cap);
        }
        let (li, link) = self.drift_walk(x, y, w, w2_row, pr, cfg, q_map, tree_cap);
        self.learn_leaf(
            li, link, false, false, x, y, w, w2_row, cfg, q_map, tree_cap,
        );
    }

    /// Walk the main tree for `(x, y)` at `(w, w2)`, its reads before the row
    /// in `pr`: each node on the path updates its `ErrorRise` watch on the
    /// binary indicator `1{|y - pred_below| > scale_below}`, grows/drops
    /// alternates, races live alternates by McNemar's sign test on
    /// `|r_alt| < |r_main|` (skipping ties), and returns the reached main leaf
    /// and its link. Both comparisons are read within their sides' rounding
    /// ([`read_slack`]): on a target of few values, such as -1, 0 and 1, a
    /// residual equal to the spread and two leaves of equal mean are common.
    #[allow(clippy::too_many_arguments)]
    fn drift_walk(
        &mut self,
        x: &[f64],
        y: f64,
        w: f64,
        w2: f64,
        pr: &RegPathRead,
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) -> (usize, Link) {
        let ln_inv_delta = cfg.alternates.expect("alternates are on").ln_inv_delta();
        crate::scratch::lend(&ABOVE, |Above(above)| {
            above.clear();
            let mut node = self.root;
            let mut link = Link::Root;
            let mut depth = 0u16;
            // Below a swap, the nodes are the alternate's, read by its own
            // pre-row read.
            let mut swapped: Option<LeafRead> = None;
            let mut j = 0usize;
            loop {
                let at = match node {
                    NodeRef::Branch(b) => At::Branch(b as usize),
                    NodeRef::Leaf(l) => At::Leaf(l as usize),
                };
                let (below, alt_read) = match swapped {
                    Some(prev) => (prev, LeafRead::NONE),
                    None => (
                        pr.below.get(j).copied().unwrap_or(LeafRead::NONE),
                        pr.alt_read.get(j).copied().unwrap_or(LeafRead::NONE),
                    ),
                };
                let row = NodeRow {
                    x,
                    y,
                    w,
                    w2,
                    below,
                    alt_read,
                    ln_inv_delta,
                };
                let at = match self.watch_step(at, link, depth, &row, above, cfg, q_map, tree_cap) {
                    Watched::Swapped(n, l) => {
                        node = n;
                        link = l;
                        swapped = Some(alt_read);
                        continue;
                    }
                    Watched::Renumbered(at, l) => {
                        link = l;
                        at
                    }
                    Watched::Kept => at,
                };
                match at {
                    At::Branch(bi) => {
                        above.push(bi);
                        let br = self.branches[bi];
                        if x[br.feature as usize] <= br.threshold {
                            node = br.left;
                            link = Link::Left(bi);
                        } else {
                            node = br.right;
                            link = Link::Right(bi);
                        }
                        depth = depth.saturating_add(1);
                        j += 1;
                    }
                    At::Leaf(li) => return (li, link),
                }
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn watch_step(
        &mut self,
        at: At,
        link: Link,
        depth: u16,
        row: &NodeRow<'_>,
        above: &mut [usize],
        cfg: &HoeffdingTreeRegressorCfg,
        q_map: Option<&DdSketchMapping>,
        tree_cap: u64,
    ) -> Watched {
        let alt_cfg = cfg.alternates.expect("alternates are on");
        let NodeRow {
            x,
            y,
            w,
            w2,
            below,
            alt_read,
            ln_inv_delta,
        } = *row;
        if let Some(past) = below.exceeds(y) {
            let e = if past { 1.0 } else { 0.0 };
            let rows = self.rows_learned;
            let watch = self.watch_mut(at);
            let flag = watch.rise.add(e, w, w2, ln_inv_delta, rows);
            if flag && watch.alt.is_none() {
                self.spawn_alt(at, depth, cfg, tree_cap);
            } else if !flag && watch.alt.is_some() {
                watch.alt = None;
                self.drift_counts.pruned += 1;
                return self.renumbered(at, link, above, cfg, tree_cap);
            }
        }
        let Some(alt) = self.watch_mut(at).alt else {
            return Watched::Kept;
        };
        let hung = match at {
            At::Branch(b) => Link::Alt(b),
            At::Leaf(l) => Link::LeafAlt(l),
        };
        let (ali, alink) = self.alt_leaf_of(alt.root, hung, x);
        let mut verdict = Verdict::Wait;
        if let Some(alt_right) = alt_read.closer(&below, y) {
            let race = &mut self.watch_mut(at).alt.as_mut().expect("live").race;
            verdict = race.add(alt_right, w, w2, alt_cfg.switch_significance);
        }
        match verdict {
            Verdict::Swap => {
                self.watch_mut(at).alt = None;
                for &b in above.iter() {
                    if let Some(a) = self.watches[b].alt.as_mut() {
                        a.race = AltRace::default();
                    }
                }
                self.set_link(link, alt.root);
                self.drift_counts.swapped += 1;
                self.free_alt_leaves(alt.root, cfg);
                let (bmap, lmap) = self.compact(cfg);
                self.enforce_cap(cfg, tree_cap);
                remap_above(above, &bmap);
                Watched::Swapped(
                    remap_node(alt.root, &bmap, &lmap),
                    remap_link(link, &bmap, &lmap),
                )
            }
            Verdict::Prune => {
                let watch = self.watch_mut(at);
                watch.alt = None;
                watch.rise = ErrorRise::default();
                self.drift_counts.pruned += 1;
                self.renumbered(at, link, above, cfg, tree_cap)
            }
            Verdict::Wait => {
                self.learn_leaf(ali, alink, true, false, x, y, w, w2, cfg, q_map, tree_cap);
                Watched::Kept
            }
        }
    }

    fn renumbered(
        &mut self,
        at: At,
        link: Link,
        above: &mut [usize],
        cfg: &HoeffdingTreeRegressorCfg,
        tree_cap: u64,
    ) -> Watched {
        let (bmap, lmap) = self.compact(cfg);
        self.enforce_cap(cfg, tree_cap);
        remap_above(above, &bmap);
        let at = match at {
            At::Branch(b) => At::Branch(bmap[b] as usize),
            At::Leaf(l) => At::Leaf(lmap[l] as usize),
        };
        Watched::Renumbered(at, remap_link(link, &bmap, &lmap))
    }

    /// Leaves of a subtree that has joined the main tree: any inactive leaf
    /// below `max_depth` is marked `capped` so the main tree's cap can
    /// reactivate it.
    fn free_alt_leaves(&mut self, root: NodeRef, cfg: &HoeffdingTreeRegressorCfg) {
        let max_d = cfg.effective_max_depth();
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            match node {
                NodeRef::Branch(b) => {
                    let br = self.branches[b as usize];
                    stack.push(br.left);
                    stack.push(br.right);
                }
                NodeRef::Leaf(l) => {
                    let lf = &mut self.leaves[l as usize];
                    if !lf.active && (lf.depth as usize) < max_d {
                        lf.capped = true;
                    }
                }
            }
        }
    }

    /// Drop nodes no longer reachable from the root, renumbering branches,
    /// leaves, watches, `leaf_models` and `leaf_quantiles` in DFS order.
    pub(super) fn compact(&mut self, cfg: &HoeffdingTreeRegressorCfg) -> (Vec<u32>, Vec<u32>) {
        let mut bmap = vec![u32::MAX; self.branches.len()];
        let mut lmap = vec![u32::MAX; self.leaves.len()];
        let (mut order_b, mut order_l) = (Vec::new(), Vec::new());
        let mut stack = vec![self.root];
        while let Some(node) = stack.pop() {
            match node {
                NodeRef::Branch(b) => {
                    bmap[b as usize] = order_b.len() as u32;
                    order_b.push(b as usize);
                    let br = self.branches[b as usize];
                    if let Some(alt) = self.watches.get(b as usize).and_then(|w| w.alt) {
                        stack.push(alt.root);
                    }
                    stack.push(br.right);
                    stack.push(br.left);
                }
                NodeRef::Leaf(l) => {
                    lmap[l as usize] = order_l.len() as u32;
                    order_l.push(l as usize);
                    if let Some(alt) = self.leaf_watches.get(l as usize).and_then(|w| w.alt) {
                        stack.push(alt.root);
                    }
                }
            }
        }
        let old_leaf_watches = std::mem::take(&mut self.leaf_watches);
        if cfg.alternates.is_some() {
            self.leaf_watches = order_l
                .iter()
                .map(|&l| {
                    let mut w: RegWatch = old_leaf_watches.get(l).copied().unwrap_or_default();
                    if let Some(a) = w.alt.as_mut() {
                        a.root = remap_node(a.root, &bmap, &lmap);
                    }
                    w
                })
                .collect();
        }
        let mut old_leaves: Vec<Option<RegLeaf>> = std::mem::take(&mut self.leaves)
            .into_iter()
            .map(Some)
            .collect();
        self.leaves = order_l
            .iter()
            .map(|&l| old_leaves[l].take().expect("each leaf once"))
            .collect();
        if !self.leaf_models.is_empty() {
            let mut old_models: Vec<Option<LeafLinear>> = std::mem::take(&mut self.leaf_models)
                .into_iter()
                .map(Some)
                .collect();
            self.leaf_models = order_l
                .iter()
                .map(|&l| old_models[l].take().expect("each leaf model once"))
                .collect();
        }
        if !self.leaf_quantiles.is_empty() {
            let mut old_quantiles: Vec<Option<LeafQuantiles>> =
                std::mem::take(&mut self.leaf_quantiles)
                    .into_iter()
                    .map(Some)
                    .collect();
            self.leaf_quantiles = order_l
                .iter()
                .map(|&l| old_quantiles[l].take().expect("each leaf quantile once"))
                .collect();
        }
        let old_branches = std::mem::take(&mut self.branches);
        let old_watches = std::mem::take(&mut self.watches);
        for &b in &order_b {
            let mut br = old_branches[b];
            br.left = remap_node(br.left, &bmap, &lmap);
            br.right = remap_node(br.right, &bmap, &lmap);
            self.branches.push(br);
            if cfg.alternates.is_some() {
                let mut w: RegWatch = old_watches.get(b).copied().unwrap_or_default();
                if let Some(a) = w.alt.as_mut() {
                    a.root = remap_node(a.root, &bmap, &lmap);
                }
                self.watches.push(w);
            }
        }
        self.root = remap_node(self.root, &bmap, &lmap);
        (bmap, lmap)
    }
}

#[derive(Clone, Copy)]
struct NodeRow<'a> {
    x: &'a [f64],
    y: f64,
    w: f64,
    w2: f64,
    below: LeafRead,
    alt_read: LeafRead,
    ln_inv_delta: f64,
}

enum Watched {
    Kept,
    Renumbered(At, Link),
    Swapped(NodeRef, Link),
}

#[inline]
fn remap_above(above: &mut [usize], bmap: &[u32]) {
    for b in above.iter_mut() {
        *b = bmap[*b] as usize;
    }
}

#[inline]
fn remap_node(n: NodeRef, bmap: &[u32], lmap: &[u32]) -> NodeRef {
    match n {
        NodeRef::Branch(b) => NodeRef::Branch(bmap[b as usize]),
        NodeRef::Leaf(l) => NodeRef::Leaf(lmap[l as usize]),
    }
}

#[inline]
fn remap_link(link: Link, bmap: &[u32], lmap: &[u32]) -> Link {
    match link {
        Link::Root => Link::Root,
        Link::Left(p) => Link::Left(bmap[p] as usize),
        Link::Right(p) => Link::Right(bmap[p] as usize),
        Link::Alt(p) => Link::Alt(bmap[p] as usize),
        Link::LeafAlt(l) => Link::LeafAlt(lmap[l] as usize),
    }
}

#[cfg(test)]
#[path = "drift_node_tests.rs"]
mod node_tests;
