//! The classifier's alternate subtrees under `alternates` (PLAN 735): the
//! walk that watches each branch of the main tree, grows, races, swaps in
//! and prunes the alternates, and their byte accounting. The tests and
//! bounds are [`crate::tree_drift`]'s.

use std::cell::Cell;

use super::{
    CLF_BRANCH_BYTES, ClfAlt, ClfLeaf, ClfWatch, HoeffdingTreeClassifier, LeafPrediction, Link,
    NodeRef, clf_leaf_bytes, clf_obs_reserve, clf_struct_bytes,
};
use crate::model::Step;
use crate::tree_drift::{ALT_BYTES, COUNTER_BYTES, Verdict, WATCH_BYTES};

thread_local! {
    /// The alternates' reads: a step's own `out` holds the main tree's.
    static ALT_READ: Cell<Option<Box<Step>>> = const { Cell::new(None) };
}

impl HoeffdingTreeClassifier {
    /// Packed structural bytes with `dl` more leaves, `db` more branches and
    /// `da` more alternates: [`clf_struct_bytes`], and under `alternates`
    /// each branch's watch, each live alternate's fields and the counters.
    pub(super) fn struct_bytes_with(&self, dl: usize, db: usize, da: usize) -> u64 {
        let base = clf_struct_bytes(
            self.cfg.n_classes,
            self.leaves.len() + dl,
            self.branches.len() + db,
        );
        if self.cfg.alternates.is_none() {
            return base;
        }
        let alts = self.n_live_alternates() + da;
        base.saturating_add(COUNTER_BYTES)
            .saturating_add(WATCH_BYTES.saturating_mul((self.branches.len() + db + 1) as u64))
            .saturating_add(ALT_BYTES.saturating_mul(alts as u64))
    }

    /// The alternates' packed bytes, all told (their nodes, watches, fields,
    /// and their active leaves' observers), and the part of it that is
    /// those observers and their nonzero statistics.
    pub(super) fn alt_bytes(&self) -> (u64, u64) {
        let nc = self.cfg.n_classes;
        let reserve = clf_obs_reserve(self.cfg.n_features, nc);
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
                        total = total.saturating_add(CLF_BRANCH_BYTES + WATCH_BYTES);
                        stack.push(br.left);
                        stack.push(br.right);
                    }
                    NodeRef::Leaf(l) => {
                        let lf = &self.leaves[l as usize];
                        total = total.saturating_add(clf_leaf_bytes(nc));
                        if lf.active {
                            let o = reserve.saturating_add(lf.hurdle_bytes(nc));
                            total = total.saturating_add(o);
                            obs = obs.saturating_add(o);
                        }
                    }
                }
            }
        }
        (total, obs)
    }

    /// Which leaves are an alternate's.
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

    /// Whether an alternate's leaf may split: the alternates within their
    /// share after it, and the tree within its cap.
    pub(super) fn may_grow_alt(&self) -> bool {
        let Some(alt) = self.cfg.alternates else {
            return false;
        };
        let nc = self.cfg.n_classes;
        let reserve = clf_obs_reserve(self.cfg.n_features, nc);
        let (total, obs) = self.alt_bytes();
        let add = CLF_BRANCH_BYTES + WATCH_BYTES + clf_leaf_bytes(nc) + reserve;
        total.saturating_add(add) <= alt.budget(self.cfg.cap())
            && self
                .struct_bytes_with(1, 1, 0)
                .saturating_add(obs)
                .saturating_add(reserve)
                <= self.cfg.cap()
    }

    /// The root's watch, then each branch's.
    pub(super) fn all_watches(&self) -> impl Iterator<Item = &ClfWatch> {
        std::iter::once(&self.root_watch).chain(&self.watches)
    }

    /// The watch at `at`: a branch's, or the root's (`None`).
    fn watch_mut(&mut self, at: Option<usize>) -> &mut ClfWatch {
        match at {
            Some(b) => &mut self.watches[b],
            None => &mut self.root_watch,
        }
    }

    /// Grow an alternate at `at` (of depth `depth`): one empty leaf, where
    /// the alternates' share and the cap hold it.
    fn spawn_alt(&mut self, at: Option<usize>, depth: u16) {
        let Some(alt) = self.cfg.alternates else {
            return;
        };
        let reserve = clf_obs_reserve(self.cfg.n_features, self.cfg.n_classes);
        let (total, obs) = self.alt_bytes();
        if total.saturating_add(self.cfg.alt_leaf_bytes()) > alt.budget(self.cfg.cap())
            || self
                .struct_bytes_with(1, 0, 1)
                .saturating_add(obs)
                .saturating_add(reserve)
                > self.cfg.cap()
        {
            return;
        }
        let li = self.leaves.len() as u32;
        self.leaves.push(ClfLeaf::new(
            depth,
            vec![0.0; self.cfg.n_classes],
            self.cfg.merit_preprune,
        ));
        self.watch_mut(at).alt = Some(ClfAlt {
            root: NodeRef::Leaf(li),
            race: Default::default(),
        });
        self.drift_counts.grown += 1;
        // The main tree's leaves give up what the alternate's share takes.
        self.enforce_cap();
    }

    /// An alternate's leaf whose nonzero statistics carried the alternates
    /// past their share stops observing; it keeps its class weights.
    pub(super) fn hold_alt_leaf(&mut self, li: usize) {
        let Some(alt) = self.cfg.alternates else {
            return;
        };
        if self.alt_bytes().0 > alt.budget(self.cfg.cap()) {
            let lf = &mut self.leaves[li];
            lf.active = false;
            lf.capped = false;
            lf.drop_obs();
        }
    }

    /// Under a cap that no longer holds the alternates, drop them all.
    pub(super) fn fit_alternates_to_cap(&mut self) {
        let Some(alt) = self.cfg.alternates else {
            return;
        };
        if self.alt_bytes().0 <= alt.budget(self.cfg.cap()) {
            return;
        }
        for w in std::iter::once(&mut self.root_watch).chain(&mut self.watches) {
            if w.alt.take().is_some() {
                self.drift_counts.pruned += 1;
            }
        }
        self.compact();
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
            Link::RootAlt => {
                if let Some(a) = self.root_watch.alt.as_mut() {
                    a.root = target;
                }
            }
        }
    }

    /// Whether the leaves read with the adaptive mixture's lean.
    #[inline]
    fn leans(&self) -> bool {
        self.cfg.leaf_prediction == LeafPrediction::NaiveBayesAdaptive && self.cfg.merit_preprune
    }

    /// Leaf `li`'s terms of its lean sums for a row of class `c`, read
    /// before the row (`None` where it does not lean or has no weight).
    pub(super) fn terms_of(&self, li: usize, x: &[f64], c: usize) -> Option<(f64, f64)> {
        let leaf = &self.leaves[li];
        let tot = leaf.total();
        if !self.leans() || !leaf.active || tot <= 0.0 {
            return None;
        }
        let nc = self.cfg.n_classes;
        crate::scratch::lend(&ALT_READ, |st| {
            st.pred.clear();
            st.pred.resize(1 + nc, 0.0);
            let _ = self.write_nb_into(leaf, x, tot, st);
            Some(Self::lean_terms(leaf, tot, &st.pred[1..1 + nc], c))
        })
    }

    /// An alternate leaf's read of `x` (its class, `None` where it has no
    /// weight) and its lean terms for class `c`.
    fn alt_read(&self, li: usize, x: &[f64], c: usize) -> (Option<usize>, Option<(f64, f64)>) {
        let leaf = &self.leaves[li];
        let y = self.leans().then_some(c);
        let (class, terms) = crate::scratch::lend(&ALT_READ, |st| {
            st.pred.clear();
            let (_, terms) = self.read_leaf_into(leaf, x, st, y);
            let p = st.pred[0];
            ((!p.is_nan()).then_some(p as usize), terms)
        });
        (class, terms.or_else(|| self.terms_of(li, x, c)))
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

    /// Walk the main tree for a row of class `c` (weight `w`, squared-weight
    /// sum `w2`), the read right where `main_right` says so: the root's
    /// watch while the root is a leaf, and each branch on the path, adds the
    /// read's error and grows an alternate where the error has risen; each
    /// alternate on the path reads the row, races the subtree it shadows on
    /// it, and is swapped in, pruned or taught the row. Returns the main
    /// leaf the row reaches, where it hangs, and whether an alternate took
    /// the place of the path the read scored.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn drift_walk(
        &mut self,
        x: &[f64],
        c: usize,
        w: f64,
        w2: f64,
        main_right: Option<bool>,
        out: &mut Step,
    ) -> (usize, Link, bool) {
        let mut node = self.root;
        let mut link = Link::Root;
        let mut depth = 0u16;
        let mut moved = false;
        // One logarithm a row, not one a watch.
        let ln_inv_delta = self
            .cfg
            .alternates
            .expect("alternates are on")
            .ln_inv_delta();
        if let NodeRef::Leaf(_) = node {
            match self.watch_step(
                None,
                link,
                depth,
                x,
                c,
                w,
                w2,
                main_right,
                ln_inv_delta,
                out,
            ) {
                Watched::Swapped(n, l) => {
                    node = n;
                    link = l;
                    moved = true;
                }
                // A prune renumbers the leaves.
                _ => node = self.root,
            }
        }
        while let NodeRef::Branch(b) = node {
            let mut bi = b as usize;
            match self.watch_step(
                Some(bi),
                link,
                depth,
                x,
                c,
                w,
                w2,
                main_right,
                ln_inv_delta,
                out,
            ) {
                Watched::Swapped(n, l) => {
                    node = n;
                    link = l;
                    moved = true;
                    continue;
                }
                Watched::Pruned(b) => bi = b,
                Watched::Kept => {}
            }
            let br = self.branches[bi];
            if x[br.feature as usize] <= br.threshold {
                node = br.left;
                link = Link::Left(bi);
            } else {
                node = br.right;
                link = Link::Right(bi);
            }
            depth = depth.saturating_add(1);
        }
        match node {
            NodeRef::Leaf(l) => (l as usize, link, moved),
            NodeRef::Branch(_) => unreachable!(),
        }
    }

    /// One watch on the path: the root's (`at = None`, the root a leaf) or
    /// branch `at`'s, its node hung at `link` at `depth`; `ln_inv_delta` is
    /// the drift flag's `ln(1 / alternate_delta)`.
    #[allow(clippy::too_many_arguments)]
    fn watch_step(
        &mut self,
        at: Option<usize>,
        link: Link,
        depth: u16,
        x: &[f64],
        c: usize,
        w: f64,
        w2: f64,
        main_right: Option<bool>,
        ln_inv_delta: f64,
        out: &mut Step,
    ) -> Watched {
        let alt_cfg = self.cfg.alternates.expect("alternates are on");
        if let Some(right) = main_right {
            let e = if right { 0.0 } else { 1.0 };
            let watch = self.watch_mut(at);
            if watch.rise.add(e, w, w2, ln_inv_delta) && watch.alt.is_none() {
                self.spawn_alt(at, depth);
            }
        }
        let Some(alt) = self.watch_mut(at).alt else {
            return Watched::Kept;
        };
        let hung = at.map_or(Link::RootAlt, Link::Alt);
        let (ali, alink) = self.alt_leaf_of(alt.root, hung, x);
        let (alt_class, terms) = self.alt_read(ali, x, c);
        let mut verdict = Verdict::Wait;
        if let (Some(mr), Some(ac)) = (main_right, alt_class) {
            let ar = ac == c;
            if mr != ar {
                let race = &mut self.watch_mut(at).alt.as_mut().expect("live").race;
                verdict = race.add(ar, w, w2, alt_cfg.switch_significance);
            }
        }
        match verdict {
            Verdict::Swap => {
                match at {
                    Some(b) => self.watches[b].alt = None,
                    // A new concept at the root: its watch starts again.
                    None => self.root_watch = Default::default(),
                }
                self.set_link(link, alt.root);
                self.drift_counts.swapped += 1;
                self.free_alt_leaves(alt.root);
                let (bmap, lmap) = self.compact();
                self.enforce_cap();
                Watched::Swapped(remap_node(alt.root, &bmap, &lmap), remap_link(link, &bmap))
            }
            Verdict::Prune => {
                self.watch_mut(at).alt = None;
                self.drift_counts.pruned += 1;
                let (bmap, _) = self.compact();
                self.enforce_cap();
                match at {
                    Some(b) => Watched::Pruned(bmap[b] as usize),
                    None => Watched::Kept,
                }
            }
            Verdict::Wait => {
                self.learn_leaf(ali, alink, true, x, c, w, w2, None, terms, out);
                Watched::Kept
            }
        }
    }

    /// The leaves of a subtree that has joined the main tree: one an
    /// alternate's share stopped is capped, so the main tree's cap can
    /// reactivate it.
    fn free_alt_leaves(&mut self, root: NodeRef) {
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
                    if !lf.active {
                        lf.capped = true;
                    }
                }
            }
        }
    }

    /// Drop the nodes no longer reachable from the root (a swapped-out
    /// subtree, a pruned alternate, and the alternates on either), renumbering
    /// the rest in the order a depth-first walk from the root meets them.
    /// Returns the old-to-new maps of branches and leaves (`u32::MAX` for a
    /// dropped node).
    pub(super) fn compact(&mut self) -> (Vec<u32>, Vec<u32>) {
        let mut bmap = vec![u32::MAX; self.branches.len()];
        let mut lmap = vec![u32::MAX; self.leaves.len()];
        let (mut order_b, mut order_l) = (Vec::new(), Vec::new());
        let mut stack = vec![self.root];
        if let Some(alt) = self.root_watch.alt {
            stack.push(alt.root);
        }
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
                }
            }
        }
        let mut old_leaves: Vec<Option<ClfLeaf>> = std::mem::take(&mut self.leaves)
            .into_iter()
            .map(Some)
            .collect();
        self.leaves = order_l
            .iter()
            .map(|&l| old_leaves[l].take().expect("each leaf once"))
            .collect();
        let old_branches = std::mem::take(&mut self.branches);
        let old_watches = std::mem::take(&mut self.watches);
        for &b in &order_b {
            let mut br = old_branches[b];
            br.left = remap_node(br.left, &bmap, &lmap);
            br.right = remap_node(br.right, &bmap, &lmap);
            self.branches.push(br);
            let mut w: ClfWatch = old_watches.get(b).copied().unwrap_or_default();
            if let Some(a) = w.alt.as_mut() {
                a.root = remap_node(a.root, &bmap, &lmap);
            }
            self.watches.push(w);
        }
        self.root = remap_node(self.root, &bmap, &lmap);
        if let Some(a) = self.root_watch.alt.as_mut() {
            a.root = remap_node(a.root, &bmap, &lmap);
        }
        (bmap, lmap)
    }

    /// Alternates grown, swapped in and pruned so far.
    pub fn alternate_counts(&self) -> (u64, u64, u64) {
        let d = self.drift_counts;
        (d.grown, d.swapped, d.pruned)
    }

    /// Alternates growing now.
    pub fn n_live_alternates(&self) -> usize {
        self.all_watches().filter(|w| w.alt.is_some()).count()
    }

    /// The alternates' packed bytes, all told.
    pub fn alternate_bytes(&self) -> u64 {
        self.alt_bytes().0
    }
}

/// What a watch on the path did.
enum Watched {
    /// Nothing that moves the walk.
    Kept,
    /// Its alternate was pruned; the branch is now at this index.
    Pruned(usize),
    /// Its alternate took the node's place: the walk goes on from it.
    Swapped(NodeRef, Link),
}

#[inline]
fn remap_node(n: NodeRef, bmap: &[u32], lmap: &[u32]) -> NodeRef {
    match n {
        NodeRef::Branch(b) => NodeRef::Branch(bmap[b as usize]),
        NodeRef::Leaf(l) => NodeRef::Leaf(lmap[l as usize]),
    }
}

#[inline]
fn remap_link(link: Link, bmap: &[u32]) -> Link {
    match link {
        Link::Root => Link::Root,
        Link::Left(p) => Link::Left(bmap[p] as usize),
        Link::Right(p) => Link::Right(bmap[p] as usize),
        Link::Alt(p) => Link::Alt(bmap[p] as usize),
        Link::RootAlt => Link::RootAlt,
    }
}
