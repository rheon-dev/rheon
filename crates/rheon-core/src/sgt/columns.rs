//! The column form of a Stochastic Gradient Tree in a saved state
//! (`crate::tree_columns`): each field of the branches, leaves, observers
//! and slots written once, a value a node, rather than a map a node that
//! spells every field's name.

use serde::{Deserialize, Serialize};

use super::{GradHessStats, SgtBranch, SgtLeaf, SgtQoObserver, SgtQoSlot, SgtTree};
use crate::tree_columns::{Lists, VarCols, all_of_len, flatten};

/// Gradient and Hessian moments ([`GradHessStats`]), a column a field.
#[derive(Default, Serialize, Deserialize)]
struct GhCols {
    n: Vec<f64>,
    w2: Vec<f64>,
    g_mean: Vec<f64>,
    g_s: Vec<f64>,
    h_mean: Vec<f64>,
    h_s: Vec<f64>,
    gh_c: Vec<f64>,
}

impl GhCols {
    fn push(&mut self, g: &GradHessStats) {
        self.n.push(g.n);
        self.w2.push(g.w2);
        self.g_mean.push(g.g_mean);
        self.g_s.push(g.g_s);
        self.h_mean.push(g.h_mean);
        self.h_s.push(g.h_s);
        self.gh_c.push(g.gh_c);
    }

    fn len(&self, what: &str) -> Result<usize, String> {
        let n = self.n.len();
        let others = [
            self.w2.len(),
            self.g_mean.len(),
            self.g_s.len(),
            self.h_mean.len(),
            self.h_s.len(),
            self.gh_c.len(),
        ];
        if all_of_len(n, &others) {
            Ok(n)
        } else {
            Err(format!(
                "{what}: the columns differ in length. Load an undamaged copy of the file."
            ))
        }
    }

    fn get(&self, i: usize) -> GradHessStats {
        GradHessStats {
            n: self.n[i],
            w2: self.w2[i],
            g_mean: self.g_mean[i],
            g_s: self.g_s[i],
            h_mean: self.h_mean[i],
            h_s: self.h_s[i],
            gh_c: self.gh_c[i],
        }
    }
}

/// [`SgtTree`]'s saved form. Links keep the tree's own code: a branch's
/// index, or `-(i + 1)` for leaf `i`.
#[derive(Serialize, Deserialize)]
pub(super) struct SgtTreeCols {
    root: i32,
    branch_feature: Vec<u32>,
    branch_threshold: Vec<f64>,
    branch_left: Vec<i32>,
    branch_right: Vec<i32>,
    prediction: Vec<f64>,
    since_w: Vec<f64>,
    since_w2: Vec<f64>,
    stats: GhCols,
    radii_len: Vec<u32>,
    radii: Vec<f64>,
    depth: Vec<u16>,
    active: Vec<bool>,
    /// Observers a leaf.
    observers: Vec<u32>,
    obs_radius: Vec<f64>,
    obs_feat_stats: VarCols,
    obs_provisional: Vec<bool>,
    /// Slots an observer.
    obs_slots: Vec<u32>,
    slot_idx: Vec<i64>,
    slot_x_mean: Vec<f64>,
    slot_gh: GhCols,
    n_splits: u64,
    n_node_updates: u64,
}

impl From<&SgtTree> for SgtTreeCols {
    fn from(t: &SgtTree) -> Self {
        let mut c = Self {
            root: t.root,
            branch_feature: t.branches.iter().map(|b| b.feature).collect(),
            branch_threshold: t.branches.iter().map(|b| b.threshold).collect(),
            branch_left: t.branches.iter().map(|b| b.left).collect(),
            branch_right: t.branches.iter().map(|b| b.right).collect(),
            prediction: Vec::new(),
            since_w: Vec::new(),
            since_w2: Vec::new(),
            stats: GhCols::default(),
            radii_len: Vec::new(),
            radii: Vec::new(),
            depth: Vec::new(),
            active: Vec::new(),
            observers: Vec::new(),
            obs_radius: Vec::new(),
            obs_feat_stats: VarCols::default(),
            obs_provisional: Vec::new(),
            obs_slots: Vec::new(),
            slot_idx: Vec::new(),
            slot_x_mean: Vec::new(),
            slot_gh: GhCols::default(),
            n_splits: t.n_splits,
            n_node_updates: t.n_node_updates,
        };
        flatten(
            t.leaves.iter().map(|l| l.radii.as_slice()),
            &mut c.radii_len,
            &mut c.radii,
        );
        for l in &t.leaves {
            c.prediction.push(l.prediction);
            c.since_w.push(l.since_w);
            c.since_w2.push(l.since_w2);
            c.stats.push(&l.stats);
            c.depth.push(l.depth);
            c.active.push(l.active);
            c.observers
                .push(u32::try_from(l.observers.len()).unwrap_or(u32::MAX));
            for o in &l.observers {
                c.obs_radius.push(o.radius);
                c.obs_feat_stats.push(&o.feat_stats);
                c.obs_provisional.push(o.provisional);
                c.obs_slots
                    .push(u32::try_from(o.slots.len()).unwrap_or(u32::MAX));
                for s in &o.slots {
                    c.slot_idx.push(s.idx);
                    c.slot_x_mean.push(s.x_mean);
                    c.slot_gh.push(&s.gh);
                }
            }
        }
        c
    }
}

impl TryFrom<SgtTreeCols> for SgtTree {
    type Error = String;

    fn try_from(c: SgtTreeCols) -> Result<Self, String> {
        let nb = c.branch_feature.len();
        if !all_of_len(
            nb,
            &[
                c.branch_threshold.len(),
                c.branch_left.len(),
                c.branch_right.len(),
            ],
        ) {
            return Err(
                "branches: the columns differ in length. Load an undamaged copy of the file."
                    .into(),
            );
        }
        let branches = (0..nb)
            .map(|i| SgtBranch {
                feature: c.branch_feature[i],
                threshold: c.branch_threshold[i],
                left: c.branch_left[i],
                right: c.branch_right[i],
            })
            .collect();
        let n = c.prediction.len();
        if !all_of_len(
            n,
            &[
                c.since_w.len(),
                c.since_w2.len(),
                c.stats.len("leaf statistics")?,
                c.radii_len.len(),
                c.depth.len(),
                c.active.len(),
                c.observers.len(),
            ],
        ) {
            return Err(
                "leaves: the columns differ in length. Load an undamaged copy of the file.".into(),
            );
        }
        let n_obs = c.obs_radius.len();
        if !all_of_len(
            n_obs,
            &[
                c.obs_feat_stats.len("observers")?,
                c.obs_provisional.len(),
                c.obs_slots.len(),
            ],
        ) {
            return Err(
                "observers: the columns differ in length. Load an undamaged copy of the file."
                    .into(),
            );
        }
        let n_slots = c.slot_idx.len();
        if !all_of_len(n_slots, &[c.slot_x_mean.len(), c.slot_gh.len("slots")?]) {
            return Err(
                "slots: the columns differ in length. Load an undamaged copy of the file.".into(),
            );
        }
        let o_idx: Vec<u32> = (0..u32::try_from(n_obs).unwrap_or(u32::MAX)).collect();
        let s_idx: Vec<u32> = (0..u32::try_from(n_slots).unwrap_or(u32::MAX)).collect();
        let mut radii = Lists::new(&c.radii_len, &c.radii, "leaf radii")?;
        let mut obs = Lists::new(&c.observers, &o_idx, "leaf observers")?;
        let mut slots = Lists::new(&c.obs_slots, &s_idx, "observer slots")?;
        let mut leaves = Vec::with_capacity(n);
        for i in 0..n {
            let observers = obs
                .take(c.observers[i])?
                .iter()
                .map(|&o| {
                    let o = o as usize;
                    let s = slots
                        .take(c.obs_slots[o])?
                        .iter()
                        .map(|&j| {
                            let j = j as usize;
                            SgtQoSlot {
                                idx: c.slot_idx[j],
                                x_mean: c.slot_x_mean[j],
                                gh: c.slot_gh.get(j),
                            }
                        })
                        .collect();
                    Ok(SgtQoObserver {
                        radius: c.obs_radius[o],
                        feat_stats: c.obs_feat_stats.get(o),
                        slots: s,
                        provisional: c.obs_provisional[o],
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            leaves.push(SgtLeaf {
                prediction: c.prediction[i],
                since_w: c.since_w[i],
                since_w2: c.since_w2[i],
                stats: c.stats.get(i),
                radii: radii.take(c.radii_len[i])?.to_vec(),
                observers,
                depth: c.depth[i],
                active: c.active[i],
            });
        }
        Ok(SgtTree {
            root: c.root,
            branches,
            leaves,
            n_splits: c.n_splits,
            n_node_updates: c.n_node_updates,
        })
    }
}
