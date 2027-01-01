//! The runs kept too light for `prune_below`, so that every row the regime in
//! progress may have begun on has a run begun near it
//! (`max_break_date_error`).
//!
//! A new run predicts its first rows from the prior, which is wide, so it
//! falls behind the run in progress before it pulls ahead: after a break its
//! share goes under any fixed `prune_below` once there are enough features.
//! Dropped there, a run never comes back, and no later run is as old as the
//! break. So a run under `prune_below` goes only where its neighbours cover
//! it, and the rows it stood for are then the next younger run's.
//!
//! With `y` the length of the last run kept, `a` that of the light run and
//! `o` that of the next older one of any mass, kept or not, the run goes where
//! `o − y <= a·t`, `t` the tolerance. The rows that lose their run are then
//! those of ages `y + 1` to `o − 1`, every one dropped there before included,
//! and the worst is
//! `o − 1 − y <= a·t − 1 < (o − 1)·t` rows from the run that stands for it,
//! since `a <= o − 1`. Each row that passes adds one to every age and nothing
//! to the distance. So a break `b` rows ago has a run begun on it or up to
//! `b·t` rows after it, at any `t` in `[0, 1)`, whole `1/t` or not; the 1
//! left over is more than a rounded product can take. The light runs the rule
//! keeps are at most about `2/t + 2 ln(max_run) / ln(1 + t)`: two runs beside
//! a light one that stays are more than `a·t` apart. A run is light by the
//! mass it carries, what dropped runs handed it included, so on a quiet stream
//! of one feature, where hundreds lie about `prune_below`, more stay than by
//! `prune_below` alone. At `t = 0` every run of any mass stays.

use super::{Bocpd, BocpdCfg, Run, log_sum_exp};

/// The index of the largest of `joint` at or after `from`, the first among
/// equals, as [`Bocpd::read`] takes the likeliest run.
fn likeliest(joint: &[f64], from: usize) -> usize {
    let mut top = from;
    for (i, l) in joint.iter().enumerate().skip(from + 1) {
        if *l > joint[top] {
            top = i;
        }
    }
    top
}

impl BocpdCfg {
    /// How far from a break, as a share of its age, the nearest run kept may
    /// have begun; `None` where `prune_below` alone decides.
    pub fn max_break_date_error(&self) -> Option<f64> {
        self.extras
            .as_deref()
            .and_then(|e| e.max_break_date_error)
            .filter(|t| *t < f64::INFINITY)
    }

    /// The tolerance's own refusal.
    pub(super) fn check_max_break_date_error(&self, no: &mut crate::Refusals) {
        let Some(t) = self.extras.as_deref().and_then(|e| e.max_break_date_error) else {
            return;
        };
        if !((0.0..1.0).contains(&t) || t == f64::INFINITY) {
            no.refuse(format!(
                "bocpd: max_break_date_error is a share of a break's age, at least 0 and below 1, \
                 or inf for no limit, but it is {t}"
            ));
        }
    }
}

/// Settles in `keep`, which comes in as `prune_below`'s verdict on each run,
/// the runs that stay: the light ones no neighbour covers join it, the
/// likeliest and the oldest of any mass stay, and a run of no mass goes. A
/// run that goes hands its mass to the next younger one kept. Returns whether
/// the likeliest run was one an earlier row kept so.
pub(super) fn keep_spaced(
    tol: f64,
    runs: &mut [Run],
    joint: &mut [f64],
    keep: &mut [bool],
) -> bool {
    let top = likeliest(joint, 0);
    let recovered = std::mem::take(&mut runs[top].was_light);
    let oldest = joint
        .iter()
        .rposition(|l| *l > f64::NEG_INFINITY)
        .unwrap_or(0);
    let mut younger = 0;
    for i in 1..joint.len() {
        if joint[i] == f64::NEG_INFINITY {
            keep[i] = false;
            continue;
        }
        if !keep[i] {
            // A light run beside the empty one is never covered: the gap is
            // longer than its age.
            if younger > 0 && i != top && i < oldest {
                let older = (i + 1..=oldest)
                    .find(|&j| joint[j] > f64::NEG_INFINITY)
                    .unwrap_or(oldest);
                if runs[older].len - runs[younger].len <= runs[i].len * tol {
                    joint[younger] = log_sum_exp(&[joint[younger], joint[i]]);
                    continue;
                }
            }
            keep[i] = true;
            runs[i].was_light = i != top;
        }
        younger = i;
    }
    recovered
}

impl Bocpd {
    /// The times the likeliest run became one that `prune_below` alone would
    /// have dropped; `None` without a tolerance, which keeps none.
    pub fn n_recovered(&self) -> Option<u64> {
        self.cfg.max_break_date_error().map(|_| self.n_recovered)
    }

    /// The rows on which `max_state_bytes` took a run the tolerance would have
    /// kept, so that a break may be dated by more than it; `None` without one.
    pub fn n_capped(&self) -> Option<u64> {
        self.cfg.max_break_date_error().map(|_| self.n_capped)
    }

    /// [`Bocpd::cap_runs`] with a tolerance: one run at a time until `n` are
    /// left, never the empty one and never the likeliest other. The lightest
    /// that its neighbours cover goes first, the older among equals, and
    /// where none is covered the one whose loss leaves the shortest gap for
    /// its age: the cap comes before the tolerance. Its mass goes to the next
    /// younger run kept, as in [`keep_spaced`], but never to the empty run,
    /// where it would read as a change. A row that takes a run no neighbour
    /// covers is counted.
    pub(super) fn cap_spaced(&mut self, n: usize, tol: f64) {
        let (runs, joint) = (&self.runs, &mut self.logjoint);
        let top = likeliest(joint, 1);
        let mut live: Vec<usize> = (0..runs.len()).collect();
        let mut past = false;
        while live.len() > n.max(2) {
            let mut light: Option<usize> = None;
            let mut close: Option<(f64, usize)> = None;
            for at in 1..live.len() {
                let i = live[at];
                if i == top {
                    continue;
                }
                let age = runs[i].len;
                let older = live.get(at + 1).map_or(age + 1.0, |&j| runs[j].len);
                let gap = older - runs[live[at - 1]].len;
                if gap <= age * tol || joint[i] == f64::NEG_INFINITY {
                    if light.is_none_or(|l| joint[i] <= joint[live[l]]) {
                        light = Some(at);
                    }
                } else if close.is_none_or(|c| gap / age <= c.0) {
                    close = Some((gap / age, at));
                }
            }
            let Some(at) = light.or(close.map(|c| c.1)) else {
                break;
            };
            past |= light.is_none();
            let i = live.remove(at);
            if at > 1 {
                let to = live[at - 1];
                joint[to] = log_sum_exp(&[joint[to], joint[i]]);
            }
        }
        let mut keep = vec![false; runs.len()];
        for i in live {
            keep[i] = true;
        }
        self.n_capped += u64::from(past);
        self.keep_runs(&keep);
    }
}
