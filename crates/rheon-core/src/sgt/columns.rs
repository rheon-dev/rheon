//! The column form of a Stochastic Gradient Tree in a saved state
//! (`crate::tree_columns`): each field of the branches, leaves, observers
//! and slots written once, a value a node, rather than a map a node that
//! spells every field's name.

use serde::{Deserialize, Serialize};

use super::{
    BinStats, Bins, GradHessStats, GradStats, SgtBranch, SgtLeaf, SgtQoObserver, SgtQoSlot, SgtTree,
};
use crate::tree_columns::{Lists, VarCols, all_of_len, flatten};

/// Gradient and Hessian moments ([`GradHessStats`]), a column a field; the
/// Hessian's are empty for bins that hold none ([`GradStats`]).
#[derive(Default, Serialize, Deserialize)]
struct GhCols {
    n: Vec<f64>,
    w2: Vec<f64>,
    g_mean: Vec<f64>,
    h_mean: Vec<f64>,
    g_mean2: Vec<f64>,
    h_mean2: Vec<f64>,
    g_var2: Vec<f64>,
    h_var2: Vec<f64>,
    gh_cov2: Vec<f64>,
    /// What the rows ask of a step ([`super::RowHessian`]), left out where
    /// that is their mean Hessian either way.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    up: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    down: Vec<f64>,
}

impl GhCols {
    fn push(&mut self, g: &GradHessStats) {
        self.n.push(g.n);
        self.w2.push(g.w2);
        self.g_mean.push(g.g_mean);
        self.h_mean.push(g.h_mean);
        self.g_mean2.push(g.g_mean2);
        self.h_mean2.push(g.h_mean2);
        self.g_var2.push(g.g_var2);
        self.h_var2.push(g.h_var2);
        self.gh_cov2.push(g.gh_cov2);
        self.up.push(g.up);
        self.down.push(g.down);
    }

    /// Leave out `up` and `down` where they say no more than `h_mean`: always
    /// outside softmax, and under it from the `lambda_value` that no row's
    /// bound passes.
    fn leave_out_bounds(&mut self) {
        let same = |a: &[f64]| {
            a.iter()
                .zip(&self.h_mean)
                .all(|(a, h)| a.to_bits() == h.to_bits())
        };
        if same(&self.up) && same(&self.down) {
            self.up.clear();
            self.down.clear();
        }
    }

    fn len(&self, what: &str, hessians: bool) -> Result<usize, String> {
        let n = self.n.len();
        let grad = [
            self.w2.len(),
            self.g_mean.len(),
            self.g_mean2.len(),
            self.g_var2.len(),
        ];
        let hess = [
            self.h_mean.len(),
            self.h_mean2.len(),
            self.h_var2.len(),
            self.gh_cov2.len(),
        ];
        let bounds = [self.up.len(), self.down.len()];
        if all_of_len(n, &grad)
            && all_of_len(if hessians { n } else { 0 }, &hess)
            && (all_of_len(0, &bounds) || hessians && all_of_len(n, &bounds))
        {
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
            h_mean: self.h_mean[i],
            g_mean2: self.g_mean2[i],
            h_mean2: self.h_mean2[i],
            g_var2: self.g_var2[i],
            h_var2: self.h_var2[i],
            gh_cov2: self.gh_cov2[i],
            up: *self.up.get(i).unwrap_or(&self.h_mean[i]),
            down: *self.down.get(i).unwrap_or(&self.h_mean[i]),
        }
    }

    fn push_grad(&mut self, g: &GradStats) {
        self.n.push(g.n);
        self.w2.push(g.w2);
        self.g_mean.push(g.g_mean);
        self.g_mean2.push(g.g_mean2);
        self.g_var2.push(g.g_var2);
    }

    fn get_grad(&self, i: usize) -> GradStats {
        GradStats {
            n: self.n[i],
            w2: self.w2[i],
            g_mean: self.g_mean[i],
            g_mean2: self.g_mean2[i],
            g_var2: self.g_var2[i],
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
    since: GhCols,
    stats: GhCols,
    radii_len: Vec<u32>,
    radii: Vec<f64>,
    depth: Vec<u16>,
    active: Vec<bool>,
    /// Whether the bins hold Hessian moments (softmax).
    hessians: bool,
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

impl SgtTreeCols {
    fn push_observers<M: BinStats>(&mut self, all: &[SgtQoObserver<M>], push: fn(&mut GhCols, &M)) {
        self.observers
            .push(u32::try_from(all.len()).unwrap_or(u32::MAX));
        for o in all {
            self.obs_radius.push(o.radius);
            self.obs_feat_stats.push(&o.feat_stats);
            self.obs_provisional.push(o.provisional);
            self.obs_slots
                .push(u32::try_from(o.slots.len()).unwrap_or(u32::MAX));
            for s in &o.slots {
                self.slot_idx.push(s.idx);
                self.slot_x_mean.push(s.x_mean);
                push(&mut self.slot_gh, &s.gh);
            }
        }
    }

    /// The observers numbered `at`, their slots the next of `slots`.
    fn observers_at<M: BinStats>(
        &self,
        at: &[u32],
        slots: &mut Lists<'_, u32>,
        get: fn(&GhCols, usize) -> M,
    ) -> Result<Vec<SgtQoObserver<M>>, String> {
        at.iter()
            .map(|&o| {
                let o = o as usize;
                let s = slots
                    .take(self.obs_slots[o])?
                    .iter()
                    .map(|&j| {
                        let j = j as usize;
                        SgtQoSlot {
                            idx: self.slot_idx[j],
                            x_mean: self.slot_x_mean[j],
                            gh: get(&self.slot_gh, j),
                        }
                    })
                    .collect();
                Ok(SgtQoObserver {
                    radius: self.obs_radius[o],
                    feat_stats: self.obs_feat_stats.get(o),
                    slots: s,
                    provisional: self.obs_provisional[o],
                })
            })
            .collect()
    }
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
            since: GhCols::default(),
            stats: GhCols::default(),
            radii_len: Vec::new(),
            radii: Vec::new(),
            depth: Vec::new(),
            active: Vec::new(),
            hessians: false,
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
            c.since.push(&l.since);
            c.stats.push(&l.stats);
            c.depth.push(l.depth);
            c.active.push(l.active);
            match &l.observers {
                Bins::None => c.observers.push(0),
                Bins::Grad(o) => c.push_observers(o, GhCols::push_grad),
                Bins::GradHess(o) => {
                    c.hessians = true;
                    c.push_observers(o, GhCols::push);
                }
            }
        }
        for gh in [&mut c.since, &mut c.stats, &mut c.slot_gh] {
            gh.leave_out_bounds();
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
                c.since.len("leaf statistics", true)?,
                c.stats.len("leaf statistics", true)?,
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
        if !all_of_len(
            n_slots,
            &[c.slot_x_mean.len(), c.slot_gh.len("slots", c.hessians)?],
        ) {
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
            let at = obs.take(c.observers[i])?;
            let observers = if at.is_empty() && !c.active[i] {
                Bins::None
            } else if c.hessians {
                Bins::GradHess(c.observers_at(at, &mut slots, GhCols::get)?)
            } else {
                Bins::Grad(c.observers_at(at, &mut slots, GhCols::get_grad)?)
            };
            leaves.push(SgtLeaf {
                prediction: c.prediction[i],
                since: c.since.get(i),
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

#[cfg(test)]
mod columns_tests;
