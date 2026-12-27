//! The classifier's alternate subtrees under `alternates` (PLAN 735): the
//! walk that watches each node of the main tree on a row's path, grows,
//! races, swaps in and drops the alternates, and their byte accounting. The tests and
//! bounds are [`crate::tree_drift`]'s.

use std::cell::Cell;

use super::{
    CLF_BRANCH_BYTES, ClfAlt, ClfLeaf, ClfWatch, HoeffdingTreeClassifier, LeafPrediction, Link,
    NodeRef, clf_leaf_bytes, clf_obs_reserve, clf_struct_bytes,
};
use crate::model::Step;
use crate::tree_drift::{
    ALT_BYTES, AltRace, COUNTER_BYTES, ErrorRise, Verdict, WATCH_BYTES, first_of_top,
};

thread_local! {
    /// The alternates' reads: a step's own `out` holds the main tree's.
    static ALT_READ: Cell<Option<Box<Step>>> = const { Cell::new(None) };
    /// The branches above the node a walk is at, on the main tree's path.
    static ABOVE: Cell<Option<Box<Above>>> = const { Cell::new(None) };
    /// The row's read along the main tree's path, taken before the row.
    pub(super) static PATH: Cell<Option<Box<PathRead>>> = const { Cell::new(None) };
}

/// The branches above the node a walk is at, by index.
#[derive(Debug, Default)]
struct Above(Vec<usize>);

/// A leaf's lean terms for a row's class, where it read them.
type Terms = Option<(f64, f64)>;
/// A leaf's naive Bayes class, where it read naive Bayes at all.
type NbRead = Option<Option<usize>>;

/// A row's read along the main tree's path under `alternates`, taken before
/// the row: per node on the path, top-down, its alternate's leaf and read,
/// and the read from below the node (the main leaf's, or the read of the
/// lowest alternate under the node that leads its race).
#[derive(Debug, Default)]
pub(super) struct PathRead {
    /// Per node: its alternate's leaf, where one lives, and whether the
    /// alternate leads its race.
    alt_leaf: Vec<Option<(usize, bool)>>,
    /// Per node: its alternate's class (`None` where it reads none) and its
    /// lean terms for the row's class.
    alt_read: Vec<(Option<usize>, Terms)>,
    /// Per node: the class read from below it.
    below: Vec<Option<usize>>,
    /// The main leaf's read: its class, its naive Bayes class (where it
    /// read one) and its lean terms, where the emitted read was another's.
    pub(super) main: Option<(NbRead, Terms)>,
}

impl PathRead {
    /// No read: the model withheld it.
    pub(super) fn clear(&mut self) {
        self.alt_leaf.clear();
        self.alt_read.clear();
        self.below.clear();
        self.main = None;
    }
}

/// A watched node: a branch or a leaf, by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Branch(usize),
    Leaf(usize),
}

impl HoeffdingTreeClassifier {
    /// Packed structural bytes with `dl` more leaves, `db` more branches and
    /// `da` more alternates: [`clf_struct_bytes`], and under `alternates`
    /// each node's watch, each live alternate's fields and the counters.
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
            .saturating_add(
                WATCH_BYTES
                    .saturating_mul((self.branches.len() + db + self.leaves.len() + dl) as u64),
            )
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
                        total = total.saturating_add(clf_leaf_bytes(nc) + WATCH_BYTES);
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
        let add = CLF_BRANCH_BYTES + 2 * WATCH_BYTES + clf_leaf_bytes(nc) + reserve;
        total.saturating_add(add) <= alt.budget(self.cfg.cap())
            && self
                .struct_bytes_with(1, 1, 0)
                .saturating_add(obs)
                .saturating_add(reserve)
                <= self.cfg.cap()
    }

    /// Each branch's watch, then each leaf's.
    pub(super) fn all_watches(&self) -> impl Iterator<Item = &ClfWatch> {
        self.watches.iter().chain(&self.leaf_watches)
    }

    /// The watch at `at`.
    fn watch_mut(&mut self, at: At) -> &mut ClfWatch {
        match at {
            At::Branch(b) => &mut self.watches[b],
            At::Leaf(l) => &mut self.leaf_watches[l],
        }
    }

    /// Grow an alternate at `at` (of depth `depth`): one empty leaf, where
    /// the alternates' share and the cap hold it.
    fn spawn_alt(&mut self, at: At, depth: u16) {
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
        self.leaf_watches.push(ClfWatch::default());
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
        for w in self.watches.iter_mut().chain(&mut self.leaf_watches) {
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
            Link::LeafAlt(l) => {
                if let Some(a) = self.leaf_watches[l].alt.as_mut() {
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

    /// Leaf `li`'s read of `x`: its class (`None` where it has no weight),
    /// its naive Bayes class where it read one, and its lean terms for the
    /// row's class `y` (where given).
    fn class_read(&self, li: usize, x: &[f64], y: Option<usize>) -> (Option<usize>, NbRead, Terms) {
        let leaf = &self.leaves[li];
        let ly = y.filter(|_| self.leans());
        let (class, nb, terms) = crate::scratch::lend(&ALT_READ, |st| {
            st.pred.clear();
            let (nb, terms) = self.read_leaf_into(leaf, x, st, ly);
            (first_of_top(&st.pred[1..], self.rows_learned), nb, terms)
        });
        let terms = match y {
            Some(c) => terms.or_else(|| self.terms_of(li, x, c)),
            None => None,
        };
        (class, nb, terms)
    }

    /// The class of the probabilities in `out`, the first of a tie within
    /// their rounding ([`first_of_top`]), written over the class there. A leaf
    /// whose classes hold equal weight reads one class in every unit of the
    /// weights, and the watch and the race score the class emitted.
    #[inline]
    fn tied_class_into(&self, out: &mut Step) -> Option<usize> {
        let class = first_of_top(&out.pred[1..], self.rows_learned);
        if let Some(c) = class {
            out.pred[0] = c as f64;
        }
        class
    }

    /// The read of `x` under `alternates`, past the model's `min_weight`,
    /// into `out`: along the main tree's path, bottom-up, a node whose
    /// alternate leads its race reads the alternate in place of the read
    /// from below it. Fills `pr` with each node's reads for the row's class
    /// `y` (a step's, `None` for a prediction) and returns the emitted
    /// leaf's naive Bayes class and lean terms where it is the main leaf.
    pub(super) fn path_read_into(
        &self,
        x: &[f64],
        out: &mut Step,
        y: Option<usize>,
        pr: &mut PathRead,
    ) -> (NbRead, Terms) {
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
                    let (class, _, terms) = self.class_read(ali, x, y);
                    let leads = class.is_some() && alt.race.leads();
                    lead_any |= leads;
                    pr.alt_leaf.push(Some((ali, leads)));
                    pr.alt_read.push((class, terms));
                }
                None => {
                    pr.alt_leaf.push(None);
                    pr.alt_read.push((None, None));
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
        pr.below.resize(n, None);
        if !lead_any {
            // The main leaf is the read, and the read from below every node.
            let lean_y = y.filter(|_| self.leans());
            let read = self.read_leaf_into(&self.leaves[main_li], x, out, lean_y);
            let class = self.tied_class_into(out);
            pr.below.fill(class);
            return read;
        }
        // Where an alternate leads, the main leaf is read aside: its class
        // is the read from below the nodes under the lowest leader, and its
        // reads are the ones its own sums learn from.
        let (main_class, main_nb, main_terms) = if y.is_some() {
            self.class_read(main_li, x, y)
        } else {
            (None, None, None)
        };
        pr.main = Some((main_nb, main_terms));
        let mut comp = (main_class, main_li);
        for j in (0..n).rev() {
            pr.below[j] = comp.0;
            if let (Some((ali, true)), (Some(ac), _)) = (pr.alt_leaf[j], pr.alt_read[j]) {
                comp = (Some(ac), ali);
            }
        }
        let _ = self.read_leaf_into(&self.leaves[comp.1], x, out, None);
        self.tied_class_into(out);
        (None, None)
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
    /// sum `w2`), its reads before the row in `pr`: each node on the path,
    /// branches and the leaf, adds the error of the read from below it to
    /// its watch, grows an alternate where the error has risen and drops it
    /// where the flag has fallen; each alternate on the path races the read
    /// from below its node, and is swapped in, pruned or taught the row.
    /// Returns the main leaf the row reaches, where it hangs, and whether an
    /// alternate took the place of the path the read scored.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn drift_walk(
        &mut self,
        x: &[f64],
        c: usize,
        w: f64,
        w2: f64,
        pr: &PathRead,
        out: &mut Step,
    ) -> (usize, Link, bool) {
        // One logarithm a row, not one a watch.
        let ln_inv_delta = self
            .cfg
            .alternates
            .expect("alternates are on")
            .ln_inv_delta();
        crate::scratch::lend(&ABOVE, |Above(above)| {
            above.clear();
            let mut node = self.root;
            let mut link = Link::Root;
            let mut depth = 0u16;
            // Below a swap, the nodes are the alternate's, read by its class.
            let mut swapped: Option<Option<usize>> = None;
            let mut j = 0usize;
            loop {
                let at = match node {
                    NodeRef::Branch(b) => At::Branch(b as usize),
                    NodeRef::Leaf(l) => At::Leaf(l as usize),
                };
                let (below, alt_read) = match swapped {
                    Some(class) => (class, (None, None)),
                    None => (
                        pr.below.get(j).copied().flatten(),
                        pr.alt_read.get(j).copied().unwrap_or((None, None)),
                    ),
                };
                let node_row = NodeRow {
                    x,
                    c,
                    w,
                    w2,
                    below,
                    alt_read,
                    ln_inv_delta,
                };
                let at = match self.watch_step(at, link, depth, &node_row, above, out) {
                    Watched::Swapped(n, l) => {
                        node = n;
                        link = l;
                        swapped = Some(alt_read.0);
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
                    At::Leaf(li) => return (li, link, swapped.is_some()),
                }
            }
        })
    }

    /// One watch on the path: node `at`'s, the node hung at `link` at
    /// `depth`, under the branches `above` it on the path (renumbered here
    /// where the tree is compacted).
    fn watch_step(
        &mut self,
        at: At,
        link: Link,
        depth: u16,
        row: &NodeRow<'_>,
        above: &mut [usize],
        out: &mut Step,
    ) -> Watched {
        let alt_cfg = self.cfg.alternates.expect("alternates are on");
        let NodeRow {
            x,
            c,
            w,
            w2,
            below,
            alt_read: (alt_class, terms),
            ln_inv_delta,
        } = *row;
        if let Some(b) = below {
            let e = if b == c { 0.0 } else { 1.0 };
            let rows = self.rows_learned;
            let watch = self.watch_mut(at);
            let flag = watch.rise.add(e, w, w2, ln_inv_delta, rows);
            if flag && watch.alt.is_none() {
                self.spawn_alt(at, depth);
            } else if !flag && watch.alt.is_some() {
                // The flag has fallen: the change the alternate was grown
                // for is over, or was never there.
                watch.alt = None;
                self.drift_counts.pruned += 1;
                return self.renumbered(at, link, above);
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
        if let (Some(b), Some(ac)) = (below, alt_class) {
            let ar = ac == c;
            if (b == c) != ar {
                let race = &mut self.watch_mut(at).alt.as_mut().expect("live").race;
                verdict = race.add(ar, w, w2, alt_cfg.switch_significance);
            }
        }
        match verdict {
            Verdict::Swap => {
                self.watch_mut(at).alt = None;
                // The subtrees above raced the one swapped out: their races
                // start again against the tree as it now is.
                for &b in above.iter() {
                    if let Some(a) = self.watches[b].alt.as_mut() {
                        a.race = AltRace::default();
                    }
                }
                self.set_link(link, alt.root);
                self.drift_counts.swapped += 1;
                self.free_alt_leaves(alt.root);
                let (bmap, lmap) = self.compact();
                self.enforce_cap();
                remap_above(above, &bmap);
                Watched::Swapped(
                    remap_node(alt.root, &bmap, &lmap),
                    remap_link(link, &bmap, &lmap),
                )
            }
            Verdict::Prune => {
                // The risen level becomes the watch's reference: nothing
                // grows again here without a new rise.
                let watch = self.watch_mut(at);
                watch.alt = None;
                watch.rise = ErrorRise::default();
                self.drift_counts.pruned += 1;
                self.renumbered(at, link, above)
            }
            Verdict::Wait => {
                self.learn_leaf(ali, alink, true, x, c, w, w2, None, terms, out);
                Watched::Kept
            }
        }
    }

    /// After an alternate at `at` (hung at `link`) is dropped: the tree
    /// compacted and held to its cap, and `at`, `link` and `above`
    /// renumbered.
    fn renumbered(&mut self, at: At, link: Link, above: &mut [usize]) -> Watched {
        let (bmap, lmap) = self.compact();
        self.enforce_cap();
        remap_above(above, &bmap);
        let at = match at {
            At::Branch(b) => At::Branch(bmap[b] as usize),
            At::Leaf(l) => At::Leaf(lmap[l] as usize),
        };
        Watched::Renumbered(at, remap_link(link, &bmap, &lmap))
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
        if self.cfg.alternates.is_some() {
            self.leaf_watches = order_l
                .iter()
                .map(|&l| {
                    let mut w: ClfWatch = old_leaf_watches.get(l).copied().unwrap_or_default();
                    if let Some(a) = w.alt.as_mut() {
                        a.root = remap_node(a.root, &bmap, &lmap);
                    }
                    w
                })
                .collect();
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

/// A row as a node's watch reads it: its features, class, weight and
/// squared weight, the class read from below the node, its alternate's
/// class and lean terms as read before the row, and the flag's
/// `ln(1 / alternate_delta)`.
#[derive(Clone, Copy)]
struct NodeRow<'a> {
    x: &'a [f64],
    c: usize,
    w: f64,
    w2: f64,
    below: Option<usize>,
    alt_read: (Option<usize>, Option<(f64, f64)>),
    ln_inv_delta: f64,
}

/// What a watch on the path did.
enum Watched {
    /// Nothing that moves the walk.
    Kept,
    /// Its alternate was dropped and the tree compacted: the node is now
    /// here, hung there.
    Renumbered(At, Link),
    /// Its alternate took the node's place: the walk goes on from it.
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
#[path = "drift/mutant_tests.rs"]
mod mutant_tests;
