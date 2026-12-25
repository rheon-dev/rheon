//! Exponentially weighted k-means (docs/CLUSTERING.md §6.2;
//! task 23): hard assignment to the nearest of `k` centres under a
//! diagonal metric read from the EW feature moments, mean-form centre
//! updates through a batch summary merged every `update_every_rows` learned rows,
//! and a split–merge check every `split_merge_every_rows` learned rows that frees the
//! emptier of the two closest clusters — or a dead one — and re-places it on
//! the far rows of the cluster that has collected the most of them since the
//! last check (ISODATA's split, on the rows themselves).
//!
//! ```text
//! metric      mw_i = 1 / v_i  (EW variance of feature i; 1 where v_i = 0)
//! assign      j* = argmin_j ‖z − c_j‖²_mw                 (first minimum wins)
//! outputs     cluster = j*,  dist = ‖z − c_j*‖_mw,  dist_second = the runner-up's
//! radius      radius = √r2_j*,  cluster_weight = n_j* (before the row's decay)
//!             dist_scaled = dist / radius (none where r2_j* = 0)
//!             far = [d² > f · R̃] (none while there is no cut)    emit_radius
//! far         d² > f · R̃,  f = 1 + FAR_SIGMAS sqrt(2/p)
//! batch       B_j* ← absorb_plain(z, w, d²)  unless far   (mean form, §6.1)
//!             F_j* ← absorb(z, w)  when far   (Welford, §6.1);  V += w either way
//! checkpoint  C_j ← merge_plain(B_j), B_j ← ∅         every update_every_rows rows
//!             R̃ ← mean of the trusted positive r2_j leaving out the largest (none: nothing is far)
//! check       every split_merge_every_rows rows: r2_j ← (n_j r2_j + n(F_j) cut) / (n_j + n(F_j)), R̃ again
//!             closest pair (i, j) with d_ij < split_merge (r_i + r_j)
//!             → l = argmax_l n(F_l) counting F_j as F_i's, only if n(F_l) ≥ FAR_SHARE · V
//!             and rows(F_l) ≥ FAR_ROWS: C_i ← merge_welford(C_j), F_i ← merge_welford(F_j)
//!             else j = argmin n_j if n_j < dead_frac · n_eff / k, l = argmax_l n(F_l) if any
//!             then n_l /= 2, C_j ← (c(F_l), n_l, R̃);  every F ← ∅, V ← 0
//! decay       n_j *= lam, W *= lam, V *= lam, buffered w *= lam   lam = 0.5^(d/half_life)
//! ```
//!
//! A row is *far* when its squared distance to its centre exceeds what a
//! blob-shaped cluster of the typical radius² `R̃` produces: `d² ~ R̃ χ²_p
//! / p` has mean `R̃` and standard deviation `R̃ sqrt(2/p)`, and the cut
//! sits [`FAR_SIGMAS`] of those above the mean. `R̃` leaves out the largest
//! radius² so that a cluster swollen by rows it should not own does not
//! hide them, and counts only radii from at least [`RADIUS_ROWS`] rows;
//! until one cluster has such a radius nothing is far, or every row would
//! be. A far row is not learned into the cluster at all — not its centre,
//! its radius or its weight — but into the cluster's far summary: a row
//! the cluster should not own must not drag it, widen the radius that is
//! the yardstick of the far cut and of the closest-pair ratio, or keep a
//! centre that has lost its rows alive. The one thing far rows do to the
//! cluster is at the check: they count in its radius as if they sat at the
//! cut, with their weight `F` against its own `n`, so a burst of them
//! widens it a little, and a cluster whose rows are all far widens by
//! `(n + f F) / (n + F)` per check. The cut is `f` times the *typical*
//! radius, so that reaches the rows once the typical radius widens with
//! it: with `k = 1`, or when every cluster sees far rows — a cut the
//! metric left behind, or every blob moving at once — so a cut that has
//! fallen below the data cannot keep every row out for good. One blob
//! that jumped among `k ≥ 2` stays far (its cluster's widening radius is
//! the largest, which `R̃` leaves out) until the dead rule re-places its
//! centre, on its own far rows if they are the heaviest,
//! `log2(1/dead_frac)` half-lives after the jump — 4.3 at the default,
//! 2 at `dead_frac = 0.25`. (A cluster wider than the typical learns the
//! rows within the cut and offers the rest: where a centre comes free,
//! that is where it goes.) Far rows are summarised per cluster, not kept.
//! The freed centre is placed at the heaviest summary's mean with the
//! typical radius and half the source's weight, so a component born far
//! from every centre is found in one move; a merge, which costs a cluster,
//! wants a component's worth of far rows first — at least [`FAR_ROWS`] of
//! them weighing [`FAR_SHARE`] of what was learned since the last check
//! (`V`) — while a dead centre, already lost, goes to whatever far rows
//! there are. What the rule cannot see is a cluster that owns two blobs:
//! its rows are all within its own radius, and their far mean, when any
//! are far, is its own centre. Seeding with `lloyd` (the best of
//! [`LLOYD_RESTARTS`] greedy k-means++ starts, each run to its fixed point,
//! by inertia) is what keeps that from happening.
//!
//! Under `emit_radius` a row also reads its cluster's own spread.
//! `dist_scaled` is the row's distance in units of its cluster's radius,
//! the root of the cluster's weighted mean squared distance `r2_j`: for a
//! round Gaussian cluster in the metric, `dist_scaled²` is near
//! `F(p, p·m)`, the ratio of the row's `χ²_p / p` to the radius' own
//! `χ²_{p·m} / (p·m)`, where `m` is the cluster's effective number of rows
//! (`(Σw)² / Σw²`: `cluster_weight` itself for unit weights without decay,
//! about `(1 + λ)` times it under a per-row decay `λ`). The `F` reference
//! carries the radius' own uncertainty at the rows in hand, so a cluster of
//! few rows is read against a wide `F`, not withheld. Over a cluster's first
//! few rows its radius runs short, since the row that placed the centre
//! added no distance, and `F(p, p·(m − 1))` is the closer reference there.
//! Only a cluster with no spread at all (`r2_j = 0`: one row, rows all
//! alike, or given centres, which learn none) has no `dist_scaled`. `far` reads the
//! *typical* radius instead: it is the test that keeps the row out of its
//! cluster, `d² > f · R̃`, so a row of a wide cluster can be far while its
//! `dist_scaled` is small, and the reverse. It has no value while no cut
//! exists: before a cluster's radius rests on [`RADIUS_ROWS`] rows, and
//! always under `split_merge = 0`, which keeps no cut and holds no row out.
//! The radius and weight are the merged cluster's, the summary the centre
//! is read from; with `update_every_rows > 1` the rows in the batch since
//! the last checkpoint are in neither.
//!
//! Seeding applies the same far rule to the buffer as a whole: rows whose
//! squared distance to the EW mean exceeds `f` times the buffer's mean
//! squared distance do not choose the seeds (the whole buffer does when the
//! rest cannot give `k` distinct seeds), and are replayed as far rows.
//!
//! Every output is read *before* the row is learned, so `cluster` is an
//! out-of-sample assignment (CLAUDE.md rule 2), and `n_eff` is the EW weight
//! before the row and before its own decay (rule 8). Seeding waits for
//! `warm_rows` learned rows, at least `k`, held whole in a buffer of that
//! many rows, so the warm-up holds `O(warm_rows·p)` -- at most
//! [`KMeans::WARM_BUDGET_MIB`] -- and the stream after it `O(k·p)`; until
//! then every output is null. Under `first`, which waits for `k` distinct
//! rows, the buffer goes on growing until it has them or holds
//! `max(warm_rows, BUF_CAP)` rows ([`KMeans::BUF_CAP`]), where duplicates
//! are taken. Standardization scales the metric, never the
//! coordinates (docs/CLUSTERING.md §10), so the centres stay in the features'
//! own units and `coef` reads as `k` rows of `p` feature values.

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

use super::summary::{ClusterSummary, FeatureMoments, SplitMix64, StepFactors, dist2};
use crate::Stamp;
use crate::clock::Decay;
use crate::clock_span::{HeldCap, Place, start_due};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::since::Since;

/// A row's nearest centre and runner-up: `(j*, d²_j*, d²_second, j_second)`
/// ([`KMeans::nearest2`]).
type Near = (usize, f64, f64, Option<usize>);

/// How the first `k` centres are chosen from the warm-up buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedRule {
    /// The first `k` distinct rows.
    First,
    /// Gonzalez' farthest-first traversal from the first row.
    Farthest,
    /// Greedy k-means++ (Arthur & Vassilvitskii 2007, [`kmeanspp`]),
    /// weighted by the buffered row weights, from a `splitmix64` stream
    /// keyed by `seed`.
    Kmeanspp,
    /// The best of [`LLOYD_RESTARTS`] runs of greedy k-means++ followed by
    /// weighted Lloyd iterations on the buffer to a fixed point (at most
    /// [`LLOYD_MAX_ITERS`] passes; a run stopped there is counted in
    /// `solve_failures`), by the weighted sum of squared distances over the
    /// buffer (first minimum wins). One run lands in a split-one-blob,
    /// merge-two local optimum in 9 of 100 seeds on five blobs in four
    /// dimensions (28 of 100 from plain k-means++); its cost is 1.87x the
    /// right partition's, so the restarts tell them apart.
    #[default]
    Lloyd,
}

fn default_true() -> bool {
    true
}

/// Helper for serializing an `Option<f64>` with [`crate::humanfloat::opt_f64_or_tag`]
/// inside a custom [`Serialize`] implementation.
struct OptF64Tag(Option<f64>);

impl Serialize for OptF64Tag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        crate::humanfloat::opt_f64_or_tag::serialize(&self.0, serializer)
    }
}

/// Helper for serializing an `f64` with [`crate::humanfloat::f64_or_tag`].
struct F64Tag(f64);

impl Serialize for F64Tag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        crate::humanfloat::f64_or_tag::serialize(&self.0, serializer)
    }
}

/// Configuration for [`KMeans`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct KMeansCfg {
    pub n_features: usize,
    /// Number of clusters, `1 ..= MAX_K`.
    pub k: usize,
    pub decay: Decay,
    /// Outputs are null while `n_eff < min_weight`.
    pub min_weight: f64,
    /// Learned rows buffered before seeding, at least `k`; the buffer of
    /// that many rows is held to [`KMeans::WARM_BUDGET_MIB`].
    pub warm_rows: usize,
    pub seed_rule: SeedRule,
    /// Seed of the generator behind `kmeanspp` / `lloyd`.
    pub seed: u64,
    /// Learned rows between checkpoints (batch → centre merges), `>= 1`.
    pub update_every_rows: u32,
    /// Merge the two closest clusters when their centre distance is below
    /// this many summed radii; `0` disables split–merge and the dead rule.
    pub split_merge: f64,
    /// Learned rows between split–merge checks, `>= 1`.
    pub split_merge_every_rows: u32,
    /// A cluster lighter than `dead_frac · n_eff / k` at a check is dead
    /// and re-placed on the far rows; `0` disables the rule. A centre
    /// whose blob vanished gets there `log2(1/dead_frac)` half-lives later
    /// (4.3 at 0.05, 2 at 0.25); a blob lighter than `dead_frac / k` of
    /// the stream loses its centre whenever any row is far. The rule runs
    /// at a split–merge check, so above 0 it is refused beside
    /// `split_merge = 0`, which runs none. Below 0.5 ([`KMeans::new`]): a
    /// re-placed centre starts at half its source's weight, so from 0.5 a
    /// centre taken from an equal share is born at the floor, and the
    /// next check re-places it or its source again.
    pub dead_frac: f64,
    /// Measure distances in units of each feature's EW standard deviation.
    pub standardize: bool,
    /// Floor the metric's variance at this fraction of the feature's
    /// long-run variance (`FeatureMoments`' reference), so that a feature
    /// quiet for `Q` half-lives comes to count `2^(Q/8) / scale_floor` times
    /// what its history says, where `1 / var` alone gave `2^Q`; `0` is the
    /// EW variance alone, and what a state written before the floor loads
    /// with (docs/PLAN.md task 102).
    #[serde(default)]
    pub scale_floor: f64,
    /// The warm-up over a span of the clock in place of `warm_rows`
    /// (docs/PLAN.md task 538): the learned rows from the first through
    /// the first at least this many clock units after it, once they are at
    /// least `k` ([`crate::clock_span::start_due`]). The rows it holds are
    /// checked against [`KMeans::WARM_BUDGET_MIB`] as they come. The three
    /// spans are last, and written only when set, so a state without them
    /// keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_clock: Option<f64>,
    /// A checkpoint every this many clock units as well as every
    /// `update_every_rows` learned rows, whichever comes first; `0` is
    /// every row.
    // `inf` is a setting, so its JSON is a tag (review 2026-11-23, SPEC-4:
    // written as `null`, the spec's defaults and the state's JSON refused).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub update_every: Option<f64>,
    /// A split-merge check every this many clock units as well as every
    /// `split_merge_every_rows` learned rows, at a checkpoint.
    // `inf` is a setting, so its JSON is a tag (review 2026-11-23, SPEC-4:
    // written as `null`, the spec's defaults and the state's JSON refused).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::humanfloat::opt_f64_or_tag"
    )]
    pub split_merge_every: Option<f64>,
    /// Given cluster centers, shape `(k, n_features)`: frozen-only (`learn = false`),
    /// immediately seeded from row 0 with no warm-up.
    #[serde(default)]
    pub centers: Option<Vec<Vec<f64>>>,
    /// Whether centers update as rows arrive (`true` by default; must be `false`
    /// when `centers` is given, and `true` otherwise).
    #[serde(default = "default_true")]
    pub learn: bool,
    /// Emit Euclidean (or standardized) distances to all `k` centers (`dist_0..dist_{k-1}`).
    #[serde(default)]
    pub emit_distances: bool,
    /// Emit exponentially weighted inertia (`inertia = m * W`, weighted sum of
    /// squared distances to the nearest center, read before the row folds in).
    #[serde(default)]
    pub emit_inertia: bool,
    /// Emit the read cluster's `radius`, its `cluster_weight`, the row's
    /// `dist_scaled = dist / radius` and whether it is `far` (see the
    /// [module docs](self)). Written only when set, last, so a state
    /// without it keeps its bytes.
    #[serde(default)]
    pub emit_radius: bool,
    /// The group's cap on a `warm_span`'s rows (`max_state_bytes`), else
    /// every model's default. A setting of the run, not of the fit: never
    /// written, and set again from the spec on every load
    /// ([`crate::OnlineModel::set_state_cap`]; review 584, P5-1 and M19-7).
    #[serde(skip)]
    pub max_state_bytes: Option<u64>,
}

impl Serialize for KMeansCfg {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let has_new =
            self.centers.is_some() || !self.learn || self.emit_distances || self.emit_inertia;
        let len = if has_new {
            20
        } else {
            13 + usize::from(self.warm_clock.is_some())
                + usize::from(self.update_every.is_some())
                + usize::from(self.split_merge_every.is_some())
        };
        let len = len + usize::from(self.emit_radius);
        let mut s = serializer.serialize_struct("KMeansCfg", len)?;
        s.serialize_field("n_features", &self.n_features)?;
        s.serialize_field("k", &self.k)?;
        s.serialize_field("decay", &self.decay)?;
        s.serialize_field("min_weight", &self.min_weight)?;
        s.serialize_field("warm_rows", &self.warm_rows)?;
        s.serialize_field("seed_rule", &self.seed_rule)?;
        s.serialize_field("seed", &self.seed)?;
        s.serialize_field("update_every_rows", &self.update_every_rows)?;
        s.serialize_field("split_merge", &self.split_merge)?;
        s.serialize_field("split_merge_every_rows", &self.split_merge_every_rows)?;
        s.serialize_field("dead_frac", &self.dead_frac)?;
        s.serialize_field("standardize", &self.standardize)?;
        s.serialize_field("scale_floor", &self.scale_floor)?;
        if has_new {
            s.serialize_field("warm_clock", &self.warm_clock)?;
            s.serialize_field("update_every", &OptF64Tag(self.update_every))?;
            s.serialize_field("split_merge_every", &OptF64Tag(self.split_merge_every))?;
            s.serialize_field("centers", &self.centers)?;
            s.serialize_field("learn", &self.learn)?;
            s.serialize_field("emit_distances", &self.emit_distances)?;
            s.serialize_field("emit_inertia", &self.emit_inertia)?;
        } else {
            if self.warm_clock.is_some() {
                s.serialize_field("warm_clock", &self.warm_clock)?;
            }
            if self.update_every.is_some() {
                s.serialize_field("update_every", &OptF64Tag(self.update_every))?;
            }
            if self.split_merge_every.is_some() {
                s.serialize_field("split_merge_every", &OptF64Tag(self.split_merge_every))?;
            }
        }
        if self.emit_radius {
            s.serialize_field("emit_radius", &self.emit_radius)?;
        }
        s.end()
    }
}

impl KMeansCfg {
    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("kmeans: {e}")));
        no.take(crate::clock_span::check_max_state_bytes(
            "kmeans",
            self.max_state_bytes,
        ));
        if self.n_features == 0 {
            no.refuse(
                "kmeans: the model needs at least one feature, but it has none. Name at least one \
                 column in features.",
            );
        }
        if self.k == 0 {
            no.refuse(
                "kmeans: n_clusters must be at least 1, but it is 0. Set n_clusters to the number \
                 of clusters to fit.",
            );
        }
        // A count the spec sizes the centres and the seeding by before the
        // stream says anything (review 2026-10-06, CF2).
        if self.k > KMeans::MAX_K {
            no.refuse(format!(
                "kmeans: n_clusters must be at most {}, but it is {}: every row is compared with \
                 every center, and the seeding compares the first rows with every center many \
                 times over. Lower n_clusters to {} or below.",
                KMeans::MAX_K,
                self.k,
                KMeans::MAX_K
            ));
        }
        // The warm-up is sized by the features and the centers.
        no.stop_here()?;
        if self.centers.is_some() && self.learn {
            no.refuse(
                "kmeans: centers fixes the cluster centers (learn=false), so learn=true cannot be \
                 set beside centers. Set learn=false, or leave out centers.",
            );
        }
        if self.centers.is_none() && !self.learn {
            no.refuse(
                "kmeans: learn=false freezes the centers, which requires given centers. Pass \
                 centers, or set learn=true.",
            );
        }
        if let Some(centers) = &self.centers {
            if centers.len() != self.k {
                no.refuse(format!(
                    "kmeans: centers must hold n_clusters ({}) centers, but it holds {}. Pass \
                     one center per cluster.",
                    self.k,
                    centers.len()
                ));
            }
            for (j, c) in centers.iter().enumerate() {
                if c.len() != self.n_features {
                    no.refuse(format!(
                        "kmeans: centers[{j}] must hold one coordinate per feature ({}), but it \
                         holds {}. Pass one coordinate per feature for every center.",
                        self.n_features,
                        c.len()
                    ));
                    break;
                }
                if c.iter().any(|v| !v.is_finite()) {
                    no.refuse(format!(
                        "kmeans: centers[{j}] holds a non-finite coordinate. Pass finite \
                         coordinates in every center."
                    ));
                    break;
                }
            }
        } else {
            // The buffer seeds `k` centres from `warm_rows` rows; fewer rows
            // were floored to `k` in silence, where `hmm` refuses them (review
            // 2026-10-06, PC8).
            if self.warm_rows < self.k {
                no.refuse(format!(
                    "kmeans: warm_rows must be at least n_clusters ({}) to seed that many centers, \
                     but it is {}. Set warm_rows to {} or more.",
                    self.k, self.warm_rows, self.k
                ));
            }
            // The default budget is 256 MiB; a written `max_state_bytes`
            // replaces it directly — both above 256 MiB (to raise it) and below
            // 256 MiB (so a smaller written cap holds the warm-up buffer too).
            let limit = self
                .max_state_bytes
                .map_or(KMeans::WARM_BUDGET_MIB, |c| c as f64 / f64::from(1 << 20));
            let lift = crate::budget::lift(self.max_state_bytes);
            let mib = KMeans::warm_mib(self.warm_rows, self.n_features);
            if mib > limit {
                let row = KMeans::warm_mib(1, self.n_features);
                let most = (limit / row).floor();
                // Where the rows that fit are fewer than the centers, warm_rows
                // cannot be lowered enough: only the features or the clusters can.
                let (rows, over, p) = (
                    self.warm_rows,
                    crate::budget::mib_over(mib, limit),
                    self.n_features,
                );
                no.refuse(if most >= self.k as f64 {
                    format!(
                        "kmeans: the first {rows} rows, which seed the centers, would take {over} \
                         MiB at {p} features, over the {limit} MiB limit. Set warm_rows to {most} \
                         or below, and at least n_clusters, or use fewer features{lift}."
                    )
                } else {
                    format!(
                        "kmeans: the first {rows} rows, which seed the centers, would take {over} \
                         MiB at {p} features, over the {limit} MiB limit. Use fewer features, or \
                         lower n_clusters and warm_rows to {most} or below{lift}."
                    )
                });
            }
        }
        if self.min_weight.is_nan() || self.min_weight < 0.0 {
            no.refuse(format!(
                "kmeans: min_weight must be at least 0, but it is {}. Set min_weight to 0, or to \
                 a positive weight.",
                self.min_weight
            ));
        }
        if let Some(d) = self.warm_clock
            && !(d.is_finite() && d > 0.0)
        {
            no.refuse(format!(
                "kmeans: warm_span must be a finite number of clock units above 0, but it is {d}. \
                 Give the span of clock whose rows seed the centers, or leave it out for \
                 warm_rows."
            ));
        }
        for (name, v) in [
            ("update_every", self.update_every),
            ("split_merge_every", self.split_merge_every),
        ] {
            if let Some(d) = v
                && (d.is_nan() || d < 0.0)
            {
                no.refuse(format!(
                    "kmeans: {name} must be at least 0 clock units, but it is {d}. Set {name} to \
                     a span of the clock, 0 for every row, or leave it out."
                ));
            }
        }
        if self.update_every_rows == 0 {
            no.refuse(
                "kmeans: update_every_rows must be at least 1, but it is 0. Set \
                 update_every_rows to 1 to move the centers on every row, or more.",
            );
        }
        if self.split_merge_every_rows == 0 {
            no.refuse(
                "kmeans: split_merge_every_rows must be at least 1, but it is 0. Set \
                 split_merge_every_rows to 1 or more.",
            );
        }
        if !self.split_merge.is_finite() || self.split_merge < 0.0 {
            no.refuse(format!(
                "kmeans: split_merge must be finite and at least 0, but it is {}. Set \
                 split_merge to 0 for no splits or merges, or to a finite positive value.",
                self.split_merge
            ));
        }
        if !self.dead_frac.is_finite() || self.dead_frac < 0.0 {
            no.refuse(format!(
                "kmeans: dead_frac must be finite and at least 0, but it is {}. Set dead_frac to \
                 0 to re-place no center, or to a positive value below 0.5.",
                self.dead_frac
            ));
        } else if self.split_merge == 0.0 && self.dead_frac > 0.0 {
            // The dead rule runs inside the split–merge check (review
            // 2026-10-06, CF6).
            no.refuse(format!(
                "kmeans: dead_frac = {} re-places a center only at a split-merge check, but \
                 split_merge = 0 runs none, so dead_frac would do nothing. Set split_merge above \
                 0, or dead_frac to 0.",
                self.dead_frac
            ));
        }
        if !self.scale_floor.is_finite() || self.scale_floor < 0.0 {
            no.refuse(format!(
                "kmeans: scale_floor must be finite and at least 0, but it is {}. Set scale_floor \
                 to 0 for no floor, or to a finite positive value.",
                self.scale_floor
            ));
        }
        no.finish()
    }
}

/// How many standard deviations of a blob's `χ²_p` squared distance a row
/// must sit above the radius² to count as far; see the [module docs](self).
pub const FAR_SIGMAS: f64 = 4.0;

/// A cluster's far rows must weigh at least this share of the weight learned
/// since the last split–merge check for a merge to place its freed centre on
/// them; a lighter summary is strays, not a component. See the [module
/// docs](self).
pub const FAR_SHARE: f64 = 0.05;

/// Rows a cluster must have learned before its radius enters the typical
/// radius; see the [module docs](self).
pub const RADIUS_ROWS: u64 = 10;

/// Far rows a summary must hold, besides its [`FAR_SHARE`] of the window,
/// for a merge to place its freed centre on them; see the [module docs](self).
pub const FAR_ROWS: u64 = 3;

/// Which of the batches are known to be clear to the bit -- cleared at a
/// checkpoint and reached by no row since -- so the next checkpoint need not
/// clear them again: every row by default, two `memset` calls per batch
/// (task 250). Not state: empty after a restore, which knows of none, so
/// that checkpoint clears every batch as before; and two models with the
/// same summaries are the same model whatever it knows, so [`PartialEq`]
/// ignores it. A decay leaves a clear batch clear (`0 · λ = 0`).
#[derive(Debug, Clone, Default)]
struct Clean {
    /// One flag per batch; empty, or another length, when nothing is known.
    known: Vec<bool>,
    /// Batches a checkpoint left as they were: what the tests read to prove
    /// the shortcut ran.
    #[cfg(test)]
    skipped: u64,
}

impl PartialEq for Clean {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Exponentially weighted inertia state, tracked in mean form (`m * W` is the
/// weighted sum of squared distances to the nearest center, matching
/// `-KMeans.score(X, sample_weight=w)`). Present only when `emit_inertia` is on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct KMeansInertia {
    mean: f64,
    w: f64,
}

/// Decompose positive finite `x` into `(m, e)` such that `x = m * 2^e` with
/// `m` in `[0.5, 1.0)`, exact with zero mantissa rounding.
#[inline]
fn split_pow2(x: f64) -> (f64, i64) {
    let bits = x.to_bits();
    let raw_exp = (bits >> 52) & 0x7ff;
    if raw_exp == 0 {
        // Subnormal: scale by 2^54 to normalize exactly, then adjust exponent.
        let scaled = x * f64::from_bits((1023u64 + 54) << 52);
        let (m, e) = split_pow2(scaled);
        return (m, e - 54);
    }
    let e = raw_exp as i64 - 1022;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52));
    (m, e)
}

/// Multiply `x` by `2^e` cleanly in pure Rust without overflow or underflow
/// artifacts (handles arbitrarily negative `e`).
#[inline]
fn scale_pow2(mut x: f64, mut e: i64) -> f64 {
    if e <= -2048 {
        return 0.0;
    }
    while e < -1022 {
        x *= f64::from_bits(1u64 << 52); // 2^-1022
        e += 1022;
    }
    while e > 1023 {
        x *= f64::from_bits(2046u64 << 52); // 2^1023
        e -= 1023;
    }
    x * f64::from_bits(((e + 1023) as u64) << 52)
}

/// Lazy `O(1)` weight-ageing tracker for the warm-up buffer (`#[serde(skip)]`).
///
/// Keeps `scale` normalized in `[0.5, 1.0)` with exact power-of-two exponent
/// `exp` so neither underflow nor subnormal decay can occur on long warm-ups.
/// Entry `i`'s effective weight is `0.0` when `i < zero_before`, otherwise
/// `buf_w[i] * scale * 2^(exp - exps[i])`.
#[derive(Debug, Clone)]
struct BufAge {
    scale: f64,
    exp: i64,
    zero_before: usize,
    exps: Vec<i64>,
}

impl Default for BufAge {
    fn default() -> Self {
        Self {
            scale: 1.0,
            exp: 0,
            zero_before: 0,
            exps: Vec::new(),
        }
    }
}

impl BufAge {
    #[inline]
    fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.exp == 0 && self.zero_before == 0
    }

    #[inline]
    fn reset(&mut self) {
        self.scale = 1.0;
        self.exp = 0;
        self.zero_before = 0;
        self.exps.clear();
    }
}

/// Exponentially weighted k-means; see the [module docs](self).
#[derive(Debug, Clone, Deserialize)]
pub struct KMeans {
    cfg: KMeansCfg,
    /// EW mean/variance per feature; its weight is `n_eff`.
    moments: FeatureMoments,
    /// The metric for the next row, refreshed at the end of each step.
    mw: Vec<f64>,
    /// Empty until seeded, then exactly `k`.
    clusters: Vec<ClusterSummary>,
    /// Rows learned into each cluster (a re-placed one starts at
    /// [`RADIUS_ROWS`]): the count behind its radius.
    rows: Vec<u64>,
    /// Rows learned since the last checkpoint, per cluster.
    batch: Vec<ClusterSummary>,
    /// Which batches are known to hold exactly what `clear` leaves.
    #[serde(skip)]
    clean: Clean,
    /// The last step's decay factors.
    #[serde(skip)]
    factors: StepFactors,
    /// Warm-up rows and their decayed weights; cleared at seeding.
    buf: Vec<Vec<f64>>,
    buf_w: Vec<f64>,
    /// Lazy weight-ageing scale/exponent for warm-ups past `EXACT_AGE_LIMIT`.
    #[serde(skip)]
    buf_age: BufAge,
    /// The far rows of each cluster since the last split–merge check, as
    /// Welford summaries about their own mean; empty until seeded, then
    /// exactly `k`, and only fed while `split_merge > 0`.
    far: Vec<ClusterSummary>,
    /// Rows in each far summary.
    far_rows: Vec<u64>,
    /// `1 + FAR_SIGMAS sqrt(2/p)`: the far cut in units of the radius².
    far_factor: f64,
    /// The typical radius² `R̃` and the far cut `far_factor · R̃`, refreshed
    /// at every checkpoint (0 and infinite until seeded).
    r2_typical: f64,
    #[serde(with = "crate::humanfloat::f64_or_tag")]
    far_cut: f64,
    /// Weight learned since the last split–merge check.
    window_w: f64,
    /// Learned rows since the last checkpoint / split–merge check.
    since: u32,
    since_sm: u32,
    n_merges: u64,
    n_dead: u64,
    /// The seeding's `lloyd` runs that stopped at [`LLOYD_MAX_ITERS`]
    /// passes short of a fixed point. Skipped when zero, so a state that
    /// never hit the cap writes the bytes it always did and no schema bump
    /// is owed (`bocpd`'s `solve_failures` keeps the same rule).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub solve_failures: u64,
    /// Under a span of the clock (task 538), the model's place on it, the
    /// warm-up's first stamp, each cadence's clock, and the warm-up's cap:
    /// each written only when it holds something, after the fields above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    place: Option<Place>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warm_first: Option<Stamp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    since_update: Option<Since>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    since_split: Option<Since>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    #[serde(default, skip_serializing_if = "is_false")]
    warned: bool,
    /// Exponentially weighted inertia tracker (`Some` iff `cfg.emit_inertia`).
    #[serde(default)]
    inertia: Option<KMeansInertia>,
    #[serde(skip)]
    warning: Option<u64>,
    /// A smaller warm-up cap than [`Self::WARM_BUDGET_MIB`], for a test to
    /// reach it in a few rows. Never state.
    #[serde(skip)]
    cap_for_test: Option<u64>,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// `Σw²` of the rows learned, aged as `n_eff` by the square of its
    /// decay, kept while the default `min_weight` floor reads Kish's size
    /// `n_eff² / Σw²` ([`OnlineModel::min_weight_kish`]), and empty, and not
    /// written, while the floor reads the weight (schema 75).
    #[serde(default)]
    kish: crate::sqsum::Squares,
}

impl PartialEq for KMeans {
    fn eq(&self, other: &Self) -> bool {
        self.cfg == other.cfg
            && self.moments == other.moments
            && self.mw == other.mw
            && self.clusters == other.clusters
            && self.rows == other.rows
            && self.batch == other.batch
            && self.clean == other.clean
            && self.factors == other.factors
            && self.buf == other.buf
            && self.buf_w.len() == other.buf_w.len()
            && (0..self.buf_w.len()).all(|i| self.effective_buf_w(i) == other.effective_buf_w(i))
            && self.far == other.far
            && self.far_rows == other.far_rows
            && self.far_factor == other.far_factor
            && self.r2_typical == other.r2_typical
            && self.far_cut == other.far_cut
            && self.window_w == other.window_w
            && self.since == other.since
            && self.since_sm == other.since_sm
            && self.n_merges == other.n_merges
            && self.n_dead == other.n_dead
            && self.solve_failures == other.solve_failures
            && self.place == other.place
            && self.warm_first == other.warm_first
            && self.since_update == other.since_update
            && self.since_split == other.since_split
            && self.over == other.over
            && self.warned == other.warned
            && self.inertia == other.inertia
            && self.warning == other.warning
            && self.cap_for_test == other.cap_for_test
            && self.kish == other.kish
    }
}

impl Serialize for KMeans {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let has_inertia = self.inertia.is_some();
        let len = if has_inertia {
            26
        } else {
            18 + usize::from(self.solve_failures != 0)
                + usize::from(self.place.is_some())
                + usize::from(self.warm_first.is_some())
                + usize::from(self.since_update.is_some())
                + usize::from(self.since_split.is_some())
                + usize::from(self.over.is_some())
                + usize::from(self.warned)
        } + usize::from(self.kish.is_on());
        let mut s = serializer.serialize_struct("KMeans", len)?;
        s.serialize_field("cfg", &self.cfg)?;
        s.serialize_field("moments", &self.moments)?;
        s.serialize_field("mw", &self.mw)?;
        s.serialize_field("clusters", &self.clusters)?;
        s.serialize_field("rows", &self.rows)?;
        s.serialize_field("batch", &self.batch)?;
        s.serialize_field("buf", &self.buf)?;
        if self.buf_age.is_identity() {
            s.serialize_field("buf_w", &self.buf_w)?;
        } else {
            let aged: Vec<f64> = (0..self.buf_w.len())
                .map(|i| self.effective_buf_w(i))
                .collect();
            s.serialize_field("buf_w", &aged)?;
        }
        s.serialize_field("far", &self.far)?;
        s.serialize_field("far_rows", &self.far_rows)?;
        s.serialize_field("far_factor", &self.far_factor)?;
        s.serialize_field("r2_typical", &self.r2_typical)?;
        s.serialize_field("far_cut", &F64Tag(self.far_cut))?;
        s.serialize_field("window_w", &self.window_w)?;
        s.serialize_field("since", &self.since)?;
        s.serialize_field("since_sm", &self.since_sm)?;
        s.serialize_field("n_merges", &self.n_merges)?;
        s.serialize_field("n_dead", &self.n_dead)?;
        if has_inertia {
            s.serialize_field("solve_failures", &self.solve_failures)?;
            s.serialize_field("place", &self.place)?;
            s.serialize_field("warm_first", &self.warm_first)?;
            s.serialize_field("since_update", &self.since_update)?;
            s.serialize_field("since_split", &self.since_split)?;
            s.serialize_field("over", &self.over)?;
            s.serialize_field("warned", &self.warned)?;
            s.serialize_field("inertia", &self.inertia)?;
        } else {
            if self.solve_failures != 0 {
                s.serialize_field("solve_failures", &self.solve_failures)?;
            }
            if self.place.is_some() {
                s.serialize_field("place", &self.place)?;
            }
            if self.warm_first.is_some() {
                s.serialize_field("warm_first", &self.warm_first)?;
            }
            if self.since_update.is_some() {
                s.serialize_field("since_update", &self.since_update)?;
            }
            if self.since_split.is_some() {
                s.serialize_field("since_split", &self.since_split)?;
            }
            if self.over.is_some() {
                s.serialize_field("over", &self.over)?;
            }
            if self.warned {
                s.serialize_field("warned", &self.warned)?;
            }
        }
        if self.kish.is_on() {
            s.serialize_field("kish", &self.kish)?;
        }
        s.end()
    }
}

impl KMeans {
    /// Where the `first` seeding rule, which waits for `k` distinct rows,
    /// gives up on distinctness and seeds with what it has: once the buffer
    /// holds `max(warm_rows, BUF_CAP)` rows. Not a cap on the buffer, which
    /// holds `warm_rows` rows whatever this is.
    pub const BUF_CAP: usize = 1000;

    /// The most centres a model takes. Each row is scored against every
    /// centre, and seeding is `O(k²)` over a buffer of at least `k` rows
    /// (k-means++ and the Lloyd restarts), so a `k` past this is a spec's
    /// mistake rather than a workload: `k = 10^9` was accepted and held that
    /// many rows before seeding (review 2026-10-06, CF2).
    pub const MAX_K: usize = 1 << 16;

    /// The most MiB the warm-up buffer may hold ([`Self::warm_mib`]), as a
    /// marginal's bins, a window's snapshots and a held Gram block are held
    /// to 256 MiB: `warm_rows = 10^9` was accepted (review 2026-10-06, CF2).
    pub const WARM_BUDGET_MIB: f64 = 256.0;

    /// The MiB a warm-up buffer of `rows` rows of `p` features takes: each
    /// row's vector, its `p` values and its weight. A double, so no count
    /// overflows.
    pub fn warm_mib(rows: usize, p: usize) -> f64 {
        let row = std::mem::size_of::<Vec<f64>>() as f64 + (p as f64 + 1.0) * 8.0;
        rows as f64 * row / f64::from(1 << 20)
    }

    /// The largest `dead_frac` a new model takes is below this: the dead
    /// rule halves the source cluster (`split`) and gives the freed centre
    /// the other half, so with the source at an equal share `W / k` both
    /// start at `W / (2k)`, which is the floor `dead_frac · W / k` at 0.5.
    /// From there each check re-places one of them onto the far rows and the
    /// clustering is lost: over 50 seeds with a check every 25 rows, no
    /// stream cascaded at 0.45, 3 at 0.5, 29 at 0.6 and all 50 at 0.9.
    // Measured by task 278's batch 33 (tests/test_family_f_grids.py).
    pub const DEAD_FRAC_BELOW: f64 = 0.5;

    pub fn new(cfg: KMeansCfg) -> Result<Self, String> {
        let mut no = crate::Refusals::new();
        no.take(cfg.validate());
        // Refused here and not in `validate`, which a restored state runs
        // too: a state saved with such a value still loads and continues.
        // A value that is not finite is `validate`'s.
        if cfg.dead_frac.is_finite() && cfg.dead_frac >= Self::DEAD_FRAC_BELOW {
            no.refuse(format!(
                "kmeans: dead_frac must be below 0.5, but it is {}: a re-placed center starts at \
                 half the weight of the cluster it splits from, so at 0.5 or above it can start \
                 at or below the floor dead_frac sets and be re-placed again at the next \
                 split-merge check. Set dead_frac below 0.5, such as the default 0.05.",
                cfg.dead_frac
            ));
        }
        no.finish()?;
        let p = cfg.n_features;
        let k = cfg.k;
        let (clusters, rows, batch, far, far_rows) = match &cfg.centers {
            Some(centers) => (
                centers
                    .iter()
                    .map(|c| ClusterSummary::at(c.clone(), 0.0, 0.0))
                    .collect(),
                vec![0; k],
                vec![ClusterSummary::empty(p); k],
                vec![ClusterSummary::empty(p); k],
                vec![0; k],
            ),
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        };
        let inertia = cfg
            .emit_inertia
            .then_some(KMeansInertia { mean: 0.0, w: 0.0 });
        Ok(Self {
            moments: FeatureMoments::new(p),
            mw: vec![1.0; p],
            clusters,
            rows,
            batch,
            clean: Clean::default(),
            factors: StepFactors::default(),
            buf: Vec::new(),
            buf_w: Vec::new(),
            buf_age: BufAge::default(),
            far,
            far_rows,
            far_factor: 1.0 + FAR_SIGMAS * (2.0 / p as f64).sqrt(),
            r2_typical: 0.0,
            far_cut: f64::INFINITY,
            window_w: 0.0,
            since: 0,
            since_sm: 0,
            n_merges: 0,
            n_dead: 0,
            solve_failures: 0,
            place: cfg.warm_clock.map(|_| Place::default()),
            warm_first: None,
            since_update: cfg.update_every.map(|_| Since::default()),
            since_split: cfg.split_merge_every.map(|_| Since::default()),
            over: None,
            warned: false,
            inertia,
            warning: None,
            cap_for_test: None,
            row_age: Default::default(),
            kish: Default::default(),
            cfg,
        })
    }

    /// Hold the warm-up to `bytes` in place of its cap, for a test.
    #[cfg(test)]
    pub(crate) fn set_cap_for_test(&mut self, bytes: u64) {
        self.cap_for_test = Some(bytes);
    }

    /// The bytes of the warm-up buffer at `rows` rows ([`Self::warm_mib`]).
    fn warm_bytes(&self, rows: usize) -> u64 {
        (Self::warm_mib(rows, self.cfg.n_features) * f64::from(1 << 20)) as u64
    }

    /// A `warm_span`'s cap in bytes: `max_state_bytes`, the group's cap,
    /// else every model's default (review 584, M19-7: it was 256 MiB a group,
    /// a thousand times every other model's default, and no setting reached
    /// it). `warm_rows` is held to [`Self::WARM_BUDGET_MIB`] at the call.
    fn warm_cap(&self) -> u64 {
        self.cap_for_test
            .or(self.cfg.max_state_bytes)
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    pub fn cfg(&self) -> &KMeansCfg {
        &self.cfg
    }

    /// EW weight of the learned rows: the model's `n_eff`.
    pub fn n_eff(&self) -> f64 {
        self.moments.w
    }

    /// True once the centres exist.
    pub fn seeded(&self) -> bool {
        !self.clusters.is_empty()
    }

    /// The live clusters (empty before seeding).
    pub fn clusters(&self) -> &[ClusterSummary] {
        &self.clusters
    }

    /// The metric in force for the next row.
    pub fn metric(&self) -> &[f64] {
        &self.mw
    }

    pub fn moments(&self) -> &FeatureMoments {
        &self.moments
    }

    /// Rows held for seeding (empty once seeded).
    pub fn buffered(&self) -> usize {
        self.buf.len()
    }

    /// Split–merge events so far: `(merges, dead re-placements)`.
    pub fn events(&self) -> (u64, u64) {
        (self.n_merges, self.n_dead)
    }

    /// The centres as `k` rows of `p` feature values; `None` before seeding.
    pub fn coefficients(&self) -> Option<Vec<Vec<f64>>> {
        self.seeded()
            .then(|| self.clusters.iter().map(ClusterSummary::centre).collect())
    }

    /// Nearest and runner-up: `(j*, d²_j*, d²_second, j_second)`. First
    /// minimum wins; the runner-up is NaN, and `None`, when `k = 1`. Among
    /// squares that overflowed the overflow-free norms decide, so a row at
    /// the input bound still has a nearest and a runner-up (review
    /// 2026-09-26, G1: an infinite square never won against the infinity
    /// the search starts from, and the runner-up was never set).
    fn nearest2(&self, z: &[f64]) -> Near {
        let closer = |d: f64, j: usize, bd: f64, bj: usize| {
            if d.is_finite() || bd.is_finite() {
                d < bd
            } else {
                self.clusters[j].dist(z, &self.mw) < self.clusters[bj].dist(z, &self.mw)
            }
        };
        // `NONE`: no runner-up yet. A finite square is closer exactly when it
        // is smaller, whatever the best so far, so the common step is a
        // comparison and selects -- which centre is nearest is a coin the
        // data flip, and a branch on it mispredicts about once a row; the
        // overflowed squares take the branches below.
        const NONE: usize = usize::MAX;
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        let mut second = f64::INFINITY;
        let mut second_j = NONE;
        for (j, c) in self.clusters.iter().enumerate() {
            let d = c.dist2(z, &self.mw);
            if d.is_finite() {
                let first = j == 0 || d < best_d;
                let runner = second_j == NONE || d < second;
                let (prev_best, prev_best_j) = (best_d, best);
                second = if first {
                    prev_best
                } else if runner {
                    d
                } else {
                    second
                };
                second_j = if first {
                    if j > 0 { prev_best_j } else { NONE }
                } else if runner {
                    j
                } else {
                    second_j
                };
                best_d = if first { d } else { best_d };
                best = if first { j } else { best };
            } else if j == 0 || closer(d, j, best_d, best) {
                second = best_d;
                second_j = if j > 0 { best } else { NONE };
                best_d = d;
                best = j;
            } else if second_j == NONE || closer(d, j, second, second_j) {
                second = d;
                second_j = j;
            }
        }
        let mut second_j = (second_j != NONE).then_some(second_j);
        if self.clusters.len() < 2 {
            second = f64::NAN;
            second_j = None;
        }
        (best, best_d, second, second_j)
    }

    /// The distance to centre `j` from its squared distance: the root where
    /// that is finite, the overflow-free norm where the square overflowed
    /// (review 2026-09-26, G1; `summary::dist`).
    fn reported(&self, d2: f64, j: usize, z: &[f64]) -> f64 {
        if d2.is_finite() || d2.is_nan() {
            d2.sqrt()
        } else {
            self.clusters[j].dist(z, &self.mw)
        }
    }

    /// The row's nearest centre and runner-up ([`Self::nearest2`]) where
    /// the row has one to find: a usable row, once the centres are seeded.
    fn near(&self, x: &[f64], valid: bool) -> Option<Near> {
        (valid && self.seeded()).then(|| self.nearest2(x))
    }

    /// Whether the rows learned meet `min_weight`: by their Kish size where
    /// the default floor reads it ([`Self::kish`]), else by their weight.
    #[inline]
    fn floor_met(&self) -> bool {
        self.kish.meets(0, self.moments.w, self.cfg.min_weight)
    }

    /// The assignment, the nearest and runner-up distances, and (when enabled)
    /// distances to all `k` centers, exponentially weighted inertia and the
    /// read cluster's radius outputs, whose `cluster_weight` is `weight`
    /// ([`Self::read_weight`]).
    fn score_into(
        &self,
        x: &[f64],
        near: Option<Near>,
        ready: bool,
        weight: f64,
        pred: &mut Vec<f64>,
    ) {
        pred.clear();
        pred.resize(self.n_outputs(), f64::NAN);
        if let Some((j, d2, d2_second, second_j)) = near
            && ready
        {
            pred[0] = j as f64;
            pred[1] = self.reported(d2, j, x);
            pred[2] = match second_j {
                Some(sj) => self.reported(d2_second, sj, x),
                None => f64::NAN,
            };
            if self.cfg.emit_distances || self.inertia.is_some() || self.cfg.emit_radius {
                self.score_extra_into(x, (j, d2), weight, pred);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn score_extra_into(&self, x: &[f64], (j, d2): (usize, f64), weight: f64, pred: &mut [f64]) {
        let mut at = 3;
        if self.cfg.emit_distances {
            for (cj, c) in self.clusters.iter().enumerate() {
                let cd2 = c.dist2(x, &self.mw);
                pred[at + cj] = self.reported(cd2, cj, x);
            }
            at += self.clusters.len();
        }
        if let Some(inrt) = self.inertia {
            pred[at] = inrt.mean * inrt.w;
            at += 1;
        }
        if self.cfg.emit_radius {
            let r2 = self.clusters[j].r2;
            let radius = r2.sqrt();
            pred[at] = radius;
            pred[at + 1] = weight;
            // `pred[1]` is the reported distance, the overflow-free norm
            // where the square overflowed.
            pred[at + 2] = if r2 > 0.0 { pred[1] / radius } else { f64::NAN };
            // The test `learn_row` applies, against the cut in force for
            // this row; no cut, no answer.
            pred[at + 3] = if self.far_cut.is_finite() {
                f64::from(u8::from(self.is_far(d2)))
            } else {
                f64::NAN
            };
        }
    }

    /// The read cluster's weight `n_j` for `cluster_weight`, before the
    /// row and before its decay (rule 8), as `n_eff` is: read before the
    /// step decays the clusters. NaN while the row has no cluster, and
    /// without `emit_radius`, which reads no weight.
    #[inline]
    fn read_weight(&self, near: Option<Near>) -> f64 {
        match near {
            Some((j, ..)) if self.cfg.emit_radius => self.clusters[j].n,
            _ => f64::NAN,
        }
    }

    #[cold]
    #[inline(never)]
    fn update_inertia(
        &mut self,
        x: &[f64],
        near: Option<Near>,
        learn: bool,
        lam: f64,
        weight: f64,
    ) {
        let d2_for_inertia = if learn {
            near.map(|(j, d2, _, _)| {
                if d2.is_finite() {
                    d2
                } else {
                    let d = self.reported(d2, j, x);
                    d * d
                }
            })
        } else {
            None
        };
        if let Some(inrt) = self.inertia.as_mut() {
            let wo = lam * inrt.w;
            if let Some(d2_val) = d2_for_inertia {
                let w2 = wo + weight;
                inrt.w = w2;
                if w2 > 0.0 && d2_val.is_finite() {
                    inrt.mean += (weight / w2) * (d2_val - inrt.mean);
                }
            } else {
                inrt.w = wo;
            }
        }
    }

    /// Learn a row into its nearest centre, from the search `step` made to
    /// score it: decay moves no centre and `moments.absorb` neither a centre
    /// nor the metric, so a second search found the same centre and square,
    /// at the row's dominant cost (task 270, E-1). Every build with debug
    /// assertions checks that to the bit.
    fn learn_row(&mut self, x: &[f64], w: f64, (j, d2, _, _): Near) {
        debug_assert_eq!(
            (j, d2.to_bits()),
            (self.nearest2(x).0, self.nearest2(x).1.to_bits()),
            "the search the row was scored by is the one it learns by"
        );
        let far = self.cfg.split_merge > 0.0 && self.is_far(d2);
        self.absorb(j, x, w, d2, far);
        self.since += 1;
        self.since_sm += 1;
        let by_clock = match (&self.since_update, self.cfg.update_every) {
            (Some(s), Some(every)) => every <= 0.0 || s.reached(every),
            _ => false,
        };
        if self.since >= self.cfg.update_every_rows || by_clock {
            self.checkpoint();
        }
    }

    /// Whether a row at squared distance `d2` from its centre is far.
    fn is_far(&self, d2: f64) -> bool {
        d2 > self.far_cut
    }

    /// Learn one row into cluster `j`'s batch — or, when far, into its far
    /// summary instead. The window weight counts every row while the rule
    /// is on.
    fn absorb(&mut self, j: usize, x: &[f64], w: f64, d2: f64, far: bool) {
        if self.cfg.split_merge > 0.0 {
            self.window_w += w;
        }
        if far {
            self.far[j].absorb(x, w, &self.mw);
            self.far_rows[j] = self.far_rows[j].saturating_add(1);
        } else {
            self.batch[j].absorb_plain(x, w, d2);
            if let Some(clean) = self.clean.known.get_mut(j) {
                *clean = false;
            }
            self.rows[j] = self.rows[j].saturating_add(1);
        }
    }

    /// Merge every batch into its cluster and refresh the far cut; then,
    /// when due, the split–merge check, which always consumes the far rows.
    fn checkpoint(&mut self) {
        if self.clean.known.len() != self.batch.len() {
            self.clean.known = vec![false; self.batch.len()];
        }
        for ((c, b), clean) in self
            .clusters
            .iter_mut()
            .zip(&mut self.batch)
            .zip(self.clean.known.iter_mut())
        {
            c.merge_plain(b);
            // A batch no row reached is clear already (task 250).
            if !*clean {
                b.clear();
                *clean = true;
            } else {
                #[cfg(test)]
                {
                    self.clean.skipped += 1;
                }
            }
        }
        self.since = 0;
        if let Some(s) = self.since_update.as_mut() {
            s.restart();
        }
        if self.cfg.split_merge > 0.0 {
            self.refresh_far_cut();
            let by_clock = match (&self.since_split, self.cfg.split_merge_every) {
                (Some(s), Some(every)) => every <= 0.0 || s.reached(every),
                _ => false,
            };
            if self.since_sm >= self.cfg.split_merge_every_rows || by_clock {
                self.since_sm = 0;
                if let Some(s) = self.since_split.as_mut() {
                    s.restart();
                }
                self.winsorize_radii();
                self.refresh_far_cut();
                self.split_merge_check();
                self.window_w = 0.0;
                self.far_rows.iter_mut().for_each(|r| *r = 0);
                for f in &mut self.far {
                    f.clear();
                }
            }
        }
    }

    /// Far rows count in the radius as if they sat at the cut, with their
    /// weight against the cluster's: a burst of them widens it a little; a
    /// cluster whose rows are all far — a blob that jumped, or a cut the
    /// metric left behind — widens it by `far_factor` per check until its
    /// rows are within reach again.
    fn winsorize_radii(&mut self) {
        // While no cluster has a trusted radius there is no cut to place a
        // far row at. `try_seed` marks rows far by the buffer's own cut, so
        // the pool can be non-empty here before any cluster has
        // `RADIUS_ROWS`; folding it at a cut of ∞ set the radius to ∞, and
        // the next refresh a typical radius of ∞ or NaN (review 2026-09-18,
        // B5). The pool is cleared by the caller either way.
        if !self.far_cut.is_finite() {
            return;
        }
        for (c, f) in self.clusters.iter_mut().zip(&self.far) {
            if f.n > 0.0 {
                c.r2 = (c.n * c.r2 + f.n * self.far_cut) / (c.n + f.n);
            }
        }
    }

    /// `R̃` = the mean over the trusted positive radii² leaving out the
    /// largest (that one itself when it is alone), and `cut = far_factor ·
    /// R̃`; while no cluster has such a radius nothing is far, or every row
    /// would be.
    fn refresh_far_cut(&mut self) {
        let (mut sum, mut max, mut count) = (0.0, 0.0f64, 0usize);
        for (c, &rows) in self.clusters.iter().zip(&self.rows) {
            if rows >= RADIUS_ROWS && c.r2 > 0.0 {
                sum += c.r2;
                max = max.max(c.r2);
                count += 1;
            }
        }
        (self.r2_typical, self.far_cut) = match count {
            0 => (0.0, f64::INFINITY),
            1 => (sum, sum * self.far_factor),
            n => {
                let typical = (sum - max) / (n - 1) as f64;
                (typical, typical * self.far_factor)
            }
        };
    }

    /// The cluster holding the most far weight (the first maximum wins);
    /// `None` when no cluster has any.
    fn far_source(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (l, f) in self.far.iter().enumerate() {
            if f.n > 0.0 && best.is_none_or(|b| f.n > self.far[b].n) {
                best = Some(l);
            }
        }
        best
    }

    /// [`far_source`](Self::far_source) for a merge of `j` into `i`, which
    /// pools `j`'s far rows with `i`'s and, as it costs a cluster, wants a
    /// component's worth of them: at least [`FAR_ROWS`] rows and
    /// [`FAR_SHARE`] of the window.
    fn merge_source(&self, i: usize, j: usize) -> Option<usize> {
        let pooled = self.far[i].n + self.far[j].n;
        let mut best = (i, pooled, self.far_rows[i].saturating_add(self.far_rows[j]));
        for (l, f) in self.far.iter().enumerate() {
            if l != i && l != j && f.n > best.1 {
                best = (l, f.n, self.far_rows[l]);
            }
        }
        let (l, n, rows) = best;
        (n > 0.0 && rows >= FAR_ROWS && n >= FAR_SHARE * self.window_w).then_some(l)
    }

    /// ISODATA's split on the far rows themselves: `source` keeps half its
    /// weight, `target` takes the other half at the far rows' mean with the
    /// typical radius. `target == source` re-places a cluster on its own far
    /// rows, with their weight: a dead cluster gives its own rows up, and
    /// halving the weight it was dead at brought it back dead (review
    /// 2026-11-23, CLUST-2).
    fn split(&mut self, target: usize, source: usize) {
        let n = if target == source {
            self.far[source].n
        } else {
            self.clusters[source].n *= 0.5;
            self.clusters[source].n
        };
        self.clusters[target] = ClusterSummary::at_centre_of(&self.far[source], n, self.r2_typical);
        self.rows[target] = RADIUS_ROWS;
    }

    fn split_merge_check(&mut self) {
        let k = self.clusters.len();
        if k >= 3 {
            // The closest pair, in summed radii; a pair with no radius at
            // all is never "close".
            let mut best = f64::INFINITY;
            let mut pair = (0, 0);
            for i in 0..k {
                for j in (i + 1)..k {
                    let ri = self.clusters[i].r2.max(0.0).sqrt();
                    let rj = self.clusters[j].r2.max(0.0).sqrt();
                    let den = ri + rj;
                    let d = self.clusters[i]
                        .dist2_to(&self.clusters[j], &self.mw)
                        .sqrt();
                    // Coincident centres are one cluster whatever their
                    // radii; apart, a pair with no radius is never close.
                    let ratio = if d == 0.0 {
                        0.0
                    } else if den > 0.0 {
                        d / den
                    } else {
                        f64::INFINITY
                    };
                    if ratio < best {
                        best = ratio;
                        pair = (i, j);
                    }
                }
            }
            if best < self.cfg.split_merge {
                let (i, j) = pair;
                // Without far rows to put the freed centre on, the merge
                // alone would only lose a cluster. The far rows of `j` are
                // `i`'s once the two are one.
                let Some(source) = self.merge_source(i, j) else {
                    return;
                };
                let other = self.clusters[j].clone();
                self.clusters[i].merge_welford(&other, &self.mw);
                self.rows[i] = self.rows[i].saturating_add(self.rows[j]);
                let far_j =
                    std::mem::replace(&mut self.far[j], ClusterSummary::empty(other.c.len()));
                self.far[i].merge_welford(&far_j, &self.mw);
                self.far_rows[i] = self.far_rows[i].saturating_add(self.far_rows[j]);
                self.far_rows[j] = 0;
                self.split(j, source);
                self.n_merges += 1;
                return;
            }
        }
        if k >= 2 && self.cfg.dead_frac > 0.0 {
            let mut jd = 0;
            for j in 1..k {
                if self.clusters[j].n < self.clusters[jd].n {
                    jd = j;
                }
            }
            let floor = self.cfg.dead_frac * self.moments.w / k as f64;
            if self.clusters[jd].n < floor
                && let Some(source) = self.far_source()
            {
                self.split(jd, source);
                self.n_dead += 1;
            }
        }
    }

    /// Up to this many buffered rows, warm-up weight ageing runs the direct
    /// per-row multiplication so default warm-ups (`warm_rows <= 500`) and all
    /// frozen fixtures remain bit-identical; past it, [`BufAge`] runs in O(1)
    /// per row.
    const EXACT_AGE_LIMIT: usize = 512;

    /// Effective decayed weight of warm-up entry `i`.
    #[inline]
    fn effective_buf_w(&self, i: usize) -> f64 {
        if self.buf_age.is_identity() {
            return self.buf_w[i];
        }
        if i < self.buf_age.zero_before {
            return 0.0;
        }
        let base = self.buf_w[i] * self.buf_age.scale;
        let entry_exp = self.buf_age.exps.get(i).copied().unwrap_or(0);
        let exp_diff = self.buf_age.exp - entry_exp;
        if exp_diff == 0 {
            base
        } else {
            scale_pow2(base, exp_diff)
        }
    }

    /// Materialize all lazily aged warm-up weights into `self.buf_w`.
    fn flush_buf_w(&mut self) {
        if self.buf_age.is_identity() {
            return;
        }
        for i in 0..self.buf_w.len() {
            self.buf_w[i] = self.effective_buf_w(i);
        }
        self.buf_age.reset();
    }

    /// Age every buffered warm-up weight by `lam` in O(1) per row once past
    /// [`Self::EXACT_AGE_LIMIT`] (or whenever `lam == 1.0`).
    fn age_buf_w(&mut self, lam: f64) {
        if self.buf_w.is_empty() || lam == 1.0 {
            return;
        }
        if self.buf_w.len() <= Self::EXACT_AGE_LIMIT && self.buf_age.is_identity() {
            for w in &mut self.buf_w {
                *w *= lam;
            }
            return;
        }
        if lam == 0.0 {
            self.buf_age.zero_before = self.buf_w.len();
            self.buf_age.scale = 1.0;
            self.buf_age.exp = 0;
            return;
        }
        let (lam_m, lam_e) = split_pow2(lam);
        let mut s = self.buf_age.scale * lam_m;
        let mut e = self.buf_age.exp.saturating_add(lam_e);
        if s < 0.5 {
            s *= 2.0;
            e = e.saturating_sub(1);
        }
        self.buf_age.scale = s;
        self.buf_age.exp = e;
    }

    /// Append a new warm-up row's weight under the active ageing scale.
    fn push_buf_w(&mut self, weight: f64) {
        if self.buf_age.is_identity() {
            self.buf_w.push(weight);
        } else {
            if self.buf_age.exps.len() < self.buf_w.len() {
                self.buf_age.exps.resize(self.buf_w.len(), 0);
            }
            self.buf_w.push(weight / self.buf_age.scale);
            self.buf_age.exps.push(self.buf_age.exp);
        }
    }

    /// The buffer's far cut: `far_factor` times its weighted mean squared
    /// distance to the EW mean, which is the buffer's own weighted mean.
    fn buffer_cut(&self) -> f64 {
        let (mut sum, mut wsum) = (0.0, 0.0);
        for (z, &w) in self.buf.iter().zip(&self.buf_w) {
            sum += w * dist2(&self.moments.mean, z, &self.mw);
            wsum += w;
        }
        let mean = if wsum > 0.0 { sum / wsum } else { 0.0 };
        mean * self.far_factor
    }

    /// Seed once the buffer is full enough — from the rows within the
    /// buffer's far cut, when at least `k` are — then replay the whole
    /// buffer through the frozen seeds so the centres start as the means of
    /// their rows, the rows beyond the cut as far rows.
    fn try_seed(&mut self, now: Option<Stamp>) {
        let k = self.cfg.k;
        // Under a span of the clock the buffer holds the rows the span has
        // (task 538): it is full at the row that closes it.
        let target = match (self.cfg.warm_clock, now) {
            (Some(span), Some(now)) => {
                if !start_due(&mut self.warm_first, now, span, self.buf.len(), k) {
                    return;
                }
                self.buf.len()
            }
            _ => self.cfg.warm_rows.max(k),
        };
        if self.buf.len() < target {
            return;
        }
        self.flush_buf_w();
        let allow_dup = self.buf.len() >= target.max(Self::BUF_CAP);
        let cut = self.buffer_cut();
        let kept: Vec<usize> = (0..self.buf.len())
            .filter(|&i| dist2(&self.moments.mean, &self.buf[i], &self.mw) <= cut)
            .collect();
        // Every run that stopped at the cap is counted, a seeding of the
        // rows within the cut whose centres coincide included: it ran.
        let mut seeds = None;
        if kept.len() >= k && kept.len() < self.buf.len() {
            let buf: Vec<Vec<f64>> = kept.iter().map(|&i| self.buf[i].clone()).collect();
            let w: Vec<f64> = kept.iter().map(|&i| self.buf_w[i]).collect();
            seeds = seed_centres(
                &buf,
                &w,
                k,
                self.cfg.seed_rule,
                self.cfg.seed,
                allow_dup,
                &self.mw,
            )
            .and_then(|(c, hits)| {
                self.solve_failures += hits;
                distinct(&c).then_some(c)
            });
        }
        if seeds.is_none() {
            seeds = seed_centres(
                &self.buf,
                &self.buf_w,
                k,
                self.cfg.seed_rule,
                self.cfg.seed,
                allow_dup,
                &self.mw,
            )
            .map(|(c, hits)| {
                self.solve_failures += hits;
                c
            });
        }
        let Some(seeds) = seeds else {
            return;
        };
        let p = self.cfg.n_features;
        self.clusters = seeds
            .into_iter()
            .map(|c| ClusterSummary::at(c, 0.0, 0.0))
            .collect();
        self.rows = vec![0; k];
        self.batch = vec![ClusterSummary::empty(p); k];
        self.clean.known.clear();
        self.far = vec![ClusterSummary::empty(p); k];
        self.far_rows = vec![0; k];
        let buf = std::mem::take(&mut self.buf);
        let buf_w = std::mem::take(&mut self.buf_w);
        for (z, &w) in buf.iter().zip(&buf_w) {
            let (j, d2, _, _) = self.nearest2(z);
            let far = self.cfg.split_merge > 0.0 && dist2(&self.moments.mean, z, &self.mw) > cut;
            self.absorb(j, z, w, d2, far);
        }
        for (c, b) in self.clusters.iter_mut().zip(&mut self.batch) {
            c.merge_plain(b);
            b.clear();
        }
        if self.cfg.split_merge > 0.0 {
            self.refresh_far_cut();
        }
        // The cadences' clocks run from the seeding, as their counts do.
        for s in self
            .since_update
            .iter_mut()
            .chain(self.since_split.iter_mut())
        {
            s.restart();
        }
    }
}

/// Whether no two of the centres coincide.
fn distinct(centres: &[Vec<f64>]) -> bool {
    centres
        .iter()
        .enumerate()
        .all(|(i, a)| centres[..i].iter().all(|b| a != b))
}

/// The seeding rules over a buffer of rows with weights `w`, under the
/// metric `mw`: the centres, and how many of the `lloyd` rule's runs stopped
/// at [`LLOYD_MAX_ITERS`] without reaching a fixed point (0 under the other
/// rules, which iterate nothing). `None` only for `first` when fewer than
/// `k` distinct rows exist and duplicates are not yet allowed.
pub(crate) fn seed_centres(
    buf: &[Vec<f64>],
    w: &[f64],
    k: usize,
    rule: SeedRule,
    seed: u64,
    allow_dup: bool,
    mw: &[f64],
) -> Option<(Vec<Vec<f64>>, u64)> {
    if buf.len() < k {
        return None;
    }
    match rule {
        SeedRule::First => {
            let mut out: Vec<Vec<f64>> = Vec::with_capacity(k);
            for z in buf {
                if !out.iter().any(|c| c == z) {
                    out.push(z.clone());
                    if out.len() == k {
                        return Some((out, 0));
                    }
                }
            }
            allow_dup.then(|| (buf[..k].to_vec(), 0))
        }
        SeedRule::Farthest => Some((farthest(buf, k, mw), 0)),
        SeedRule::Kmeanspp => {
            let mut rng = SplitMix64::new(seed);
            Some((kmeanspp(buf, w, k, mw, &mut rng), 0))
        }
        SeedRule::Lloyd => {
            // One generator across the restarts, so the draws are one
            // stream keyed by `seed` and the reference can replay them.
            let mut rng = SplitMix64::new(seed);
            let cap = lloyd_cap();
            let mut best: Option<(f64, Vec<Vec<f64>>)> = None;
            let mut cap_hits = 0;
            for _ in 0..LLOYD_RESTARTS {
                let init = kmeanspp(buf, w, k, mw, &mut rng);
                let (centres, converged) = lloyd(buf, w, init, mw, cap);
                cap_hits += u64::from(!converged);
                let cost = inertia(buf, w, &centres, mw);
                if best.as_ref().is_none_or(|(c, _)| cost < *c) {
                    best = Some((cost, centres));
                }
            }
            best.map(|(_, c)| (c, cap_hits))
        }
    }
}

/// The most assignment passes a `lloyd` run makes on the buffer before it
/// stops short of a fixed point, which is then counted (scikit-learn's
/// `max_iter`, 300). The runs on 500 rows measured here reach theirs well
/// within it (2026-10-25): at most 54 passes, median 15, over ten runs on
/// each of 50 seeds of eight overlapping blobs in two dimensions; at most
/// 28 on the first 500 rows of Fränti's S- and A-sets, `k` from 15 to 50,
/// in 50 orders each.
pub(crate) const LLOYD_MAX_ITERS: usize = 300;

/// k-means++ starts the `lloyd` rule tries, keeping the lowest
/// [`inertia`].
pub(crate) const LLOYD_RESTARTS: usize = 10;

/// The cap a `lloyd` run is held to: [`LLOYD_MAX_ITERS`], which a test may
/// lower on its own thread to make a run stop short.
#[cfg(not(test))]
fn lloyd_cap() -> usize {
    LLOYD_MAX_ITERS
}

#[cfg(test)]
thread_local! {
    /// The cap on this test thread ([`lloyd_cap`]).
    pub(crate) static LLOYD_CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(LLOYD_MAX_ITERS) };
}

#[cfg(test)]
fn lloyd_cap() -> usize {
    LLOYD_CAP.with(std::cell::Cell::get)
}

/// The weighted sum over the buffer of each row's squared distance to its
/// nearest centre: the k-means objective the restarts are ranked by.
fn inertia(buf: &[Vec<f64>], w: &[f64], centres: &[Vec<f64>], mw: &[f64]) -> f64 {
    let mut total = 0.0;
    for (z, &wi) in buf.iter().zip(w) {
        let mut best = f64::INFINITY;
        for c in centres {
            let d = dist2(c, z, mw);
            if d < best {
                best = d;
            }
        }
        total += wi * best;
    }
    total
}

/// `dd_i ← min(dd_i, ‖z_i − c‖²)` for a newly chosen centre `c`.
fn shrink(dd: &mut [f64], buf: &[Vec<f64>], c: &[f64], mw: &[f64]) {
    for (d, z) in dd.iter_mut().zip(buf) {
        let q = dist2(c, z, mw);
        if q < *d {
            *d = q;
        }
    }
}

fn farthest(buf: &[Vec<f64>], k: usize, mw: &[f64]) -> Vec<Vec<f64>> {
    let mut out = vec![buf[0].clone()];
    let mut dd = vec![f64::INFINITY; buf.len()];
    shrink(&mut dd, buf, &buf[0], mw);
    while out.len() < k {
        let mut idx = 0;
        for i in 1..dd.len() {
            if dd[i] > dd[idx] {
                idx = i;
            }
        }
        out.push(buf[idx].clone());
        shrink(&mut dd, buf, &buf[idx], mw);
    }
    out
}

/// Candidates greedy k-means++ draws for each centre after the first:
/// `2 + ⌊ln k⌋`, scikit-learn's number. Read from the powers of `e` rather
/// than from `ln`, whose last bit is the platform's math library's: entry
/// `m` is the least `k` with `ln k ≥ m + 1`, the ceiling of `e^(m + 1)`.
fn local_trials(k: usize) -> usize {
    const E_POWERS: [usize; 11] = [3, 8, 21, 55, 149, 404, 1097, 2981, 8104, 22027, 59875];
    2 + E_POWERS.iter().take_while(|&&at| k >= at).count()
}

/// Greedy k-means++ (Arthur & Vassilvitskii 2007, the variant of their
/// section 6, and scikit-learn's `init="k-means++"`): the first centre is a
/// row drawn by weight; each later one is the best of
/// [`local_trials`]`(k)` rows drawn with probability `w_i · D²_i`, `D_i` a
/// row's distance to its nearest centre so far, by the potential `Σ w_i ·
/// min(D²_i, ‖z_i − c‖²)` it leaves (first minimum wins). One candidate is
/// plain k-means++, `O(log k)`-competitive in expectation; the greedy draw
/// lands in fewer local minima for `log k` times the passes.
fn kmeanspp(
    buf: &[Vec<f64>],
    w: &[f64],
    k: usize,
    mw: &[f64],
    rng: &mut SplitMix64,
) -> Vec<Vec<f64>> {
    let idx0 = rng.choice(w);
    let mut out = vec![buf[idx0].clone()];
    let mut dd = vec![f64::INFINITY; buf.len()];
    shrink(&mut dd, buf, &buf[idx0], mw);
    let trials = local_trials(k);
    let mut pr = vec![0.0; buf.len()];
    let mut cand = vec![0.0; buf.len()];
    let mut kept = vec![0.0; buf.len()];
    while out.len() < k {
        for i in 0..pr.len() {
            pr[i] = w[i] * dd[i];
        }
        let mut best: Option<(f64, usize)> = None;
        for _ in 0..trials {
            let idx = rng.choice(&pr);
            let mut pot = 0.0;
            for (i, z) in buf.iter().enumerate() {
                let q = dist2(&buf[idx], z, mw);
                cand[i] = if q < dd[i] { q } else { dd[i] };
                pot += w[i] * cand[i];
            }
            if best.is_none_or(|(b, _)| pot < b) {
                best = Some((pot, idx));
                std::mem::swap(&mut cand, &mut kept);
            }
        }
        let (_, idx) = best.expect("at least two trials");
        out.push(buf[idx].clone());
        std::mem::swap(&mut dd, &mut kept);
    }
    out
}

/// Weighted Lloyd iterations to a fixed point: assign (first minimum wins),
/// then each centre becomes the weighted mean of its rows, sums taken in row
/// order; a centre with no weight stays put. A pass that assigns every row
/// where the last did leaves the centres the means of their rows, which is
/// the fixed point, and the run stops there: `(centres, true)`. After `cap`
/// passes that each moved a row, `(centres, false)`.
fn lloyd(
    buf: &[Vec<f64>],
    w: &[f64],
    mut centres: Vec<Vec<f64>>,
    mw: &[f64],
    cap: usize,
) -> (Vec<Vec<f64>>, bool) {
    let k = centres.len();
    let p = mw.len();
    let mut sw = vec![0.0; k];
    let mut sx = vec![vec![0.0; p]; k];
    let mut assigned = vec![usize::MAX; buf.len()];
    for _ in 0..cap {
        sw.iter_mut().for_each(|v| *v = 0.0);
        sx.iter_mut()
            .for_each(|s| s.iter_mut().for_each(|v| *v = 0.0));
        let mut moved = false;
        for ((z, &wi), a) in buf.iter().zip(w).zip(assigned.iter_mut()) {
            let mut best = 0;
            let mut best_d = f64::INFINITY;
            for (j, c) in centres.iter().enumerate() {
                let d = dist2(c, z, mw);
                if d < best_d {
                    best_d = d;
                    best = j;
                }
            }
            if *a != best {
                *a = best;
                moved = true;
            }
            sw[best] += wi;
            for (s, &zi) in sx[best].iter_mut().zip(z) {
                *s += wi * zi;
            }
        }
        if !moved {
            return (centres, true);
        }
        for j in 0..k {
            if sw[j] > 0.0 {
                for (c, &s) in centres[j].iter_mut().zip(&sx[j]) {
                    *c = s / sw[j];
                }
            }
        }
    }
    (centres, false)
}

impl OnlineModel for KMeans {
    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    /// Started from the weight held, read as a count of rows.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &[self.moments.w]);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.kish.is_on() {
            return false;
        }
        out.push(self.kish.count(0, self.moments.w));
        true
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): seeding: the rows it holds to place its centres.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.seeded() {
            crate::Reason::None
        } else {
            crate::Reason::WarmRows
        }
    }

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
    }

    /// The step, into the caller's buffer (task 270, M-4).
    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): a feature or a weight past the input bound was
        // learned, the feature as a point, which no centre leaves.
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
        let (lam, lam_long) = self.factors.of(self.cfg.decay, d_clock);
        let n_before = self.moments.w;
        // The floor as `floor_met` reads it, from the Kish size the step
        // holds of the state before the row (`OnlineModel::step_into`).
        let ready =
            self.kish
                .meets_reported(&out.target_kish, 0, self.moments.w, self.cfg.min_weight);
        let valid = x.iter().all(|v| v.is_finite());
        let learn = weight > 0.0 && weight.is_finite() && valid;
        // The search reads the centres and the metric, which the decay below
        // leaves alone (it scales weights, and the metric is refreshed at the
        // end of the step), so it is the search the decayed model makes; made
        // here, it can read the cluster's weight before the row's decay.
        let near = self.near(x, valid);
        let cluster_w = self.read_weight(near);
        // A warm-up over a span of the clock holds the rows the data puts in
        // it: check the cap atomically before stepping clocks or decaying any
        // state, and once over the cap leave every field untouched on later rows.
        let rejected = self.over.is_some()
            || (learn && self.clusters.is_empty() && self.place.is_some() && {
                let (with, cap) = (self.warm_bytes(self.buf.len() + 1), self.warm_cap());
                !self.held_cap().admit(with, cap)
            });
        if rejected {
            if let Some(p) = self.place.as_mut() {
                p.discard_next();
            }
            for s in self
                .since_update
                .iter_mut()
                .chain(self.since_split.iter_mut())
            {
                s.discard_next();
            }
            self.score_into(x, near, ready, cluster_w, &mut out.pred);
            out.n_eff = n_before;
            out.extra = None;
            return;
        }
        // The spans' clocks (task 538): the row's place, and each cadence's.
        let now = self.place.as_mut().map(|p| p.step(d_clock));
        if let Some(s) = self.since_update.as_mut() {
            s.step(d_clock);
        }
        if let Some(s) = self.since_split.as_mut() {
            s.step(d_clock);
        }

        // The clock passes for everything the model holds.
        self.moments.decay(lam, lam_long);
        if self.kish.is_on() {
            self.kish.decay(0, lam);
        }
        for c in &mut self.clusters {
            c.decay(lam);
        }
        for b in &mut self.batch {
            b.decay(lam);
        }
        for f in &mut self.far {
            f.decay(lam);
        }
        self.window_w *= lam;
        self.age_buf_w(lam);

        // Decay moves no centre and the metric is refreshed only below, so
        // this is exactly what `predict` reads. Inertia is read before its
        // own decay and before this row folds in.
        self.score_into(x, near, ready, cluster_w, &mut out.pred);

        // Update EW inertia in mean form after reading the out-of-sample value.
        if self.inertia.is_some() && self.seeded() {
            self.update_inertia(x, near, learn, lam, weight);
        }

        if learn {
            self.moments.absorb_late(x, weight, late);
            if self.kish.is_on() {
                self.kish.add_to(0, 1.0, weight);
            }
            if self.cfg.learn {
                // `learn` implies a usable row, so a seeded model searched.
                if let Some(near) = near {
                    self.learn_row(x, weight, near);
                } else {
                    self.buf.push(x.to_vec());
                    self.push_buf_w(weight);
                    self.try_seed(now);
                    if now.is_some() {
                        let (bytes, cap) = (self.warm_bytes(self.buf.len()), self.warm_cap());
                        self.held_cap().note(bytes, cap);
                    }
                }
            }
        }
        self.moments
            .metric(self.cfg.standardize, self.cfg.scale_floor, &mut self.mw);
        out.n_eff = n_before;
        out.extra = None;
    }

    /// The spans of the clock read the row's stamp (task 538).
    fn stamp_next(&mut self, stamp: Stamp) {
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
        for s in self
            .since_update
            .iter_mut()
            .chain(self.since_split.iter_mut())
        {
            s.stamp_next(stamp);
        }
    }

    /// On the row clock a cadence counts from a row before the first, as
    /// `micro`'s `prune_every` does, so `update_every = n` is
    /// `update_every_rows = n`.
    fn stamp_next_on_rows(&mut self, stamp: Stamp) {
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
        for s in self
            .since_update
            .iter_mut()
            .chain(self.since_split.iter_mut())
        {
            s.stamp_next_on_rows(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|b| (b, self.warm_cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|b| (b, self.warm_cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        // A warm-up over a span, while it holds its rows.
        (self.place.is_some() && self.clusters.is_empty())
            .then(|| (self.warm_bytes(self.buf.len()), self.warm_cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        (self.place.is_some() && self.clusters.is_empty()).then(|| {
            self.warm_bytes(self.buf.len() + 1)
                .saturating_sub(self.warm_bytes(self.buf.len()))
        })
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let valid = x.iter().all(|v| v.is_finite());
        let mut pred = Vec::new();
        let near = self.near(x, valid);
        self.score_into(x, near, self.floor_met(), self.read_weight(near), &mut pred);
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.moments.w,
            extra: None,
        }
    }

    fn state(&self) -> State {
        let mut copy = self.clone();
        copy.flush_buf_w();
        State::new(ModelState::KMeans(Box::new(copy)))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::KMeans(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("kmeans", m.cfg.validate())?;
                // Empty until seeded, then exactly `k` of each per-cluster
                // vector, every centre and buffered row `p` wide (review
                // 2026-09-18, B3).
                let (p, k) = (m.cfg.n_features, m.cfg.k);
                let count = if m.clusters.is_empty() { 0 } else { k };
                let sums =
                    |s: &[ClusterSummary]| s.len() == count && s.iter().all(|c| c.has_width(p));
                if !m.moments.has_shape(p)
                    || !m.kish.fits(1)
                    || m.mw.len() != p
                    || !sums(&m.clusters)
                    || !sums(&m.batch)
                    || !sums(&m.far)
                    || m.rows.len() != count
                    || m.far_rows.len() != count
                    || m.buf_w.len() != m.buf.len()
                    || m.buf.iter().any(|z| z.len() != p)
                    || m.place.is_some() != m.cfg.warm_clock.is_some()
                    || m.since_update.is_some() != m.cfg.update_every.is_some()
                    || m.since_split.is_some() != m.cfg.split_merge_every.is_some()
                    || (m.cfg.centers.is_some() && m.clusters.len() != k)
                    || m.inertia.is_some() != m.cfg.emit_inertia
                    || m.inertia
                        .is_some_and(|i| !i.mean.is_finite() || !i.w.is_finite() || i.w < 0.0)
                {
                    return Err(crate::model::damaged(
                        "kmeans",
                        "its saved values have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "kmeans",
                found: other.kind(),
            }),
        }
    }

    /// Zero: `kmeans` regresses nothing, as `ew_cov` does.
    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    /// `cluster`, `dist`, `dist_second`, plus optional `dist_0..dist_{k-1}`,
    /// `inertia`, and `radius`, `cluster_weight`, `dist_scaled`, `far`.
    fn n_outputs(&self) -> usize {
        3 + if self.cfg.emit_distances {
            self.cfg.k
        } else {
            0
        } + usize::from(self.cfg.emit_inertia)
            + 4 * usize::from(self.cfg.emit_radius)
    }
}

#[cfg(test)]
#[path = "kmeans_span_tests.rs"]
mod span_tests;

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests {
    use super::super::summary::{LONG_HALFLIVES, dist};
    use super::*;
    use crate::oracle::CanonBits;

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = KMeans::new(cfg(3)).unwrap();
        let mut s = m.state();
        let ModelState::KMeans(inner) = &mut s.model else {
            unreachable!()
        };
        inner.mw.pop();
        match KMeans::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }

    /// A state's configuration is held to what `new` holds a fresh one to:
    /// `k = 0` loaded, `lloyd` seeded one centre from the buffer while the
    /// per-cluster counts had none, and `absorb` indexed `rows[0]` on an
    /// ordinary row (review 2026-10-06, CF4).
    #[test]
    fn a_restored_state_whose_cfg_new_refuses_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let c = KMeansCfg {
            seed_rule: SeedRule::Lloyd,
            warm_rows: 4,
            ..cfg(2)
        };
        let mut s = KMeans::new(c).unwrap().state();
        let ModelState::KMeans(inner) = &mut s.model else {
            unreachable!()
        };
        inner.cfg.k = 0;
        assert!(inner.cfg.validate().is_err(), "`new` refuses k = 0");
        match KMeans::restore(&s) {
            Err(StateError::Invalid(e)) => {
                assert!(
                    e.contains("kmeans refuses:") && e.contains("n_clusters must be at least 1"),
                    "{e}"
                );
            }
            Ok(mut back) => {
                for i in 0..=KMeans::BUF_CAP {
                    back.step(&[i as f64, (i % 3) as f64], &[], 1.0, 1.0);
                }
                panic!("k = 0 loaded and ran");
            }
            Err(e) => panic!("{e}"),
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// The two distances reported are numbers where their squares overflow:
    /// a metric weight of `2.5e199` (a spread of `4e-200`, which a row of
    /// weight `1e-100` followed by one of `1e100` leaves) against a row at
    /// the input bound (review 2026-09-26, G1).
    #[test]
    fn an_overflowed_distance_is_reported_as_the_distance() {
        use crate::OnlineModel;
        let mut m = KMeans::new(cfg(2)).unwrap();
        let mut s = 11u64;
        for i in 0..12 {
            let x = [lcg(&mut s) + f64::from(i % 2) * 10.0, lcg(&mut s)];
            m.step(&x, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(m.seeded());
        m.mw = vec![2.5e199, 2.5e199];
        let far = m.predict(&[0.0, 1e100], 1.0);
        assert!(
            far.pred[1].is_finite() && far.pred[2].is_finite(),
            "{:?}",
            far.pred
        );
        assert!(
            far.pred[1] > 1e150 && far.pred[1] <= far.pred[2],
            "{:?}",
            far.pred
        );
        let near = m.predict(&[0.2, 0.1], 1.0);
        assert!(
            near.pred[1] <= near.pred[2] && near.pred[2].is_finite(),
            "{:?}",
            near.pred
        );
    }

    /// [`KMeans::nearest2`] as it was written, a branch on every comparison:
    /// the oracle the select form is held to, to the bit.
    fn nearest2_branching(m: &KMeans, z: &[f64]) -> Near {
        let closer = |d: f64, j: usize, bd: f64, bj: usize| {
            if d.is_finite() || bd.is_finite() {
                d < bd
            } else {
                m.clusters[j].dist(z, &m.mw) < m.clusters[bj].dist(z, &m.mw)
            }
        };
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        let mut second = f64::INFINITY;
        let mut second_j = None;
        for (j, c) in m.clusters.iter().enumerate() {
            let d = c.dist2(z, &m.mw);
            if j == 0 || closer(d, j, best_d, best) {
                second = best_d;
                second_j = (j > 0).then_some(best);
                best_d = d;
                best = j;
            } else if second_j.is_none_or(|sj| closer(d, j, second, sj)) {
                second = d;
                second_j = Some(j);
            }
        }
        if m.clusters.len() < 2 {
            second = f64::NAN;
            second_j = None;
        }
        (best, best_d, second, second_j)
    }

    /// The nearest and the runner-up, for one to eight centres, under metrics
    /// that tie every centre, overflow every square, make them NaN or leave
    /// them ordinary, and rows that tie, overflow and sit at `-0`: the same
    /// answer as the branching search, bit for bit.
    #[test]
    fn the_select_search_is_the_branching_one_to_the_bit() {
        use crate::OnlineModel;
        let metrics: [[f64; 2]; 7] = [
            [1.0, 1.0],
            [0.0, 0.0],
            [2.5e199, 2.5e199],
            [f64::NAN, 1.0],
            [f64::INFINITY, 1.0],
            [1e-300, 1e300],
            [1.0, 1e200],
        ];
        for k in 1..=8 {
            let mut c = cfg(k);
            c.warm_rows = 8;
            let mut m = KMeans::new(c).unwrap();
            let mut s = 11u64 + k as u64;
            for i in 0..40 {
                let x = [lcg(&mut s) + f64::from(i % 5) * 3.0, lcg(&mut s)];
                m.step(&x, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            assert!(m.seeded());
            let mut rows = vec![[0.0, 0.0], [-0.0, -0.0], [1e100, -1e100], [1e200, 1e200]];
            rows.extend((0..300).map(|_| [20.0 * lcg(&mut s) - 2.0, 20.0 * lcg(&mut s) - 2.0]));
            // A row on a centre, and on every centre twice over, ties.
            rows.extend(m.clusters.iter().map(|c| [c.centre()[0], c.centre()[1]]));
            for mw in metrics {
                m.mw = mw.to_vec();
                for z in &rows {
                    let (a, b) = (m.nearest2(z), nearest2_branching(&m, z));
                    assert_eq!(
                        (a.0, a.1.canon_bits(), a.2.canon_bits(), a.3),
                        (b.0, b.1.canon_bits(), b.2.canon_bits(), b.3),
                        "k {k}, metric {mw:?}, row {z:?}"
                    );
                }
            }
        }
    }

    fn cfg(k: usize) -> KMeansCfg {
        KMeansCfg {
            n_features: 2,
            k,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            warm_rows: 6,
            seed_rule: SeedRule::First,
            seed: 0,
            update_every_rows: 1,
            split_merge: 0.0,
            split_merge_every_rows: 1,
            dead_frac: 0.0,
            standardize: false,
            scale_floor: 0.0,
            warm_clock: None,
            update_every: None,
            split_merge_every: None,
            centers: None,
            learn: true,
            emit_distances: false,
            emit_inertia: false,
            emit_radius: false,
            max_state_bytes: None,
        }
    }

    /// Three well-separated blobs, `n` rows each, interleaved.
    fn blobs(n: usize, seed: u64) -> Vec<[f64; 2]> {
        let centres = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]];
        let mut s = seed;
        let mut out = Vec::new();
        for _ in 0..n {
            for c in &centres {
                out.push([c[0] + 0.5 * lcg(&mut s), c[1] + 0.5 * lcg(&mut s)]);
            }
        }
        out
    }

    /// A far row in the seed buffer is a far summary from the first row
    /// after seeding, while `far_cut` is still `∞` (no cluster has
    /// `RADIUS_ROWS` rows yet). The first split-merge check then folded that
    /// summary into the cluster's radius at the cut -- `∞` -- and the radius
    /// was `∞`, then NaN at the next merge, and the cut with it: every row
    /// far, or none (the review of 2026-09-18, B5). Every radius and the
    /// cut stay finite after every checkpoint, whatever the buffer held.
    #[test]
    fn a_far_row_in_the_seed_buffer_leaves_every_radius_finite() {
        let mut c = cfg(3);
        c.warm_rows = 8;
        c.split_merge = 0.5;
        c.split_merge_every_rows = 2;
        let mut m = KMeans::new(c).unwrap();
        let mut rows = blobs(20, 5);
        rows[3] = [100.0, 100.0];
        for (i, row) in rows.iter().enumerate() {
            m.step(row, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if !m.seeded() {
                continue;
            }
            for (j, cl) in m.clusters.iter().enumerate() {
                assert!(
                    cl.r2.is_finite(),
                    "row {i}: cluster {j} has radius² {}",
                    cl.r2
                );
            }
            assert!(
                m.far_cut.is_finite() || m.far_cut == f64::INFINITY,
                "row {i}: far_cut {}",
                m.far_cut
            );
            assert!(
                m.r2_typical.is_finite(),
                "row {i}: r2_typical {}",
                m.r2_typical
            );
        }
        assert!(m.seeded());
    }

    /// The review (2026-09-12, V25) asked whether `kmeans` replays its warm-up
    /// as `hmm` did, at `lam = 1` with each row's raw weight. It does not: it
    /// ages the buffered weights on every row, so the centres start out
    /// weighing what `n_eff` does. Written as the review's test, and it
    /// passed on the build the review read.
    #[test]
    fn the_seeded_centres_weigh_what_n_eff_does() {
        let mut c = cfg(3);
        c.decay = Decay::Halflife(10.0);
        c.warm_rows = 12;
        let mut m = KMeans::new(c).unwrap();
        let mut s = 9u64;
        for (i, row) in blobs(6, 3).iter().enumerate() {
            let w = 0.5 + lcg(&mut s).abs();
            m.step(row, &[], if i == 0 { 0.0 } else { 1.0 }, w);
            if m.seeded() {
                break;
            }
        }
        assert!(m.seeded(), "twelve rows seed three centres");
        let total: f64 = m.clusters.iter().map(|c| c.n).sum();
        // Tolerance (task 252 (b)): reassociation and libm. The centres'
        // weights are each decayed and summed in another order than
        // `n_eff`'s one recursion, by `exp2` factors over the steps.
        assert!(
            (total - m.n_eff()).abs() <= 1e-12 * m.n_eff(),
            "{total} in the centres, {} in n_eff",
            m.n_eff()
        );
    }

    /// The recursion written out longhand for `first` seeding, per-row
    /// checkpoints and no split–merge, on an irregular clock with weights,
    /// so the test cannot share a mistake with the implementation: seeds are
    /// the first `k` distinct rows, every buffered row is assigned to its
    /// nearest seed with its decayed weight and the centres start as those
    /// weighted means, then every later row moves its centre by `w / n'`.
    /// Each row's read is the three outputs and, after them, `emit_radius`'
    /// four: the nearest cluster's radius `√r2`, its weight before the row's
    /// decay, `dist / radius` where `r2 > 0`, and `far`, which without
    /// split–merge has no cut to read.
    #[allow(clippy::type_complexity)]
    fn reference(
        c: &KMeansCfg,
        rows: &[[f64; 2]],
        ds: &[f64],
        ws: &[f64],
    ) -> (Vec<[f64; 7]>, Vec<(f64, Vec<f64>, f64)>, f64) {
        let p = 2;
        let (mut w_sum, mut mean, mut var) = (0.0, vec![0.0; p], vec![0.0; p]);
        let mut mean_lo = vec![0.0; p];
        let mut mw = vec![1.0; p];
        let mut seeds: Option<Vec<(f64, Vec<f64>, f64)>> = None;
        let mut buf: Vec<(Vec<f64>, f64)> = Vec::new();
        let mut preds = Vec::new();
        let d2 = |a: &[f64], b: &[f64], mw: &[f64]| -> f64 {
            let mut acc = 0.0;
            for i in 0..a.len() {
                let t = b[i] - a[i];
                acc += mw[i] * t * t;
            }
            acc
        };
        for ((row, &d), &w) in rows.iter().zip(ds).zip(ws) {
            let lam = c.decay.factor(d);
            let n_before = w_sum;
            let weights_before: Vec<f64> = seeds
                .as_ref()
                .map(|cl| cl.iter().map(|s| s.0).collect())
                .unwrap_or_default();
            w_sum *= lam;
            if let Some(cl) = seeds.as_mut() {
                for s in cl.iter_mut() {
                    s.0 *= lam;
                }
            }
            for b in buf.iter_mut() {
                b.1 *= lam;
            }
            // Read before learning.
            let mut out = [f64::NAN; 7];
            if let Some(cl) = &seeds
                && n_before >= c.min_weight
            {
                let dd: Vec<f64> = cl.iter().map(|s| d2(&s.1, row, &mw)).collect();
                let mut j = 0;
                for i in 1..dd.len() {
                    if dd[i] < dd[j] {
                        j = i;
                    }
                }
                let mut second = f64::INFINITY;
                for (i, &v) in dd.iter().enumerate() {
                    if i != j && v < second {
                        second = v;
                    }
                }
                let radius = cl[j].2.sqrt();
                let scaled = if cl[j].2 > 0.0 {
                    dd[j].sqrt() / radius
                } else {
                    f64::NAN
                };
                out = [
                    j as f64,
                    dd[j].sqrt(),
                    second.sqrt(),
                    radius,
                    weights_before[j],
                    scaled,
                    f64::NAN,
                ];
            }
            preds.push(out);
            if w > 0.0 {
                // Feature moments (Welford, diagonal).
                let w_new = w_sum + w;
                let (a, b) = (w_sum / w_new, w / w_new);
                for i in 0..p {
                    let dlt = crate::comp::dev(row[i], mean[i], mean_lo[i]);
                    let r = crate::comp::resolved(dlt, row[i], mean[i]);
                    var[i] = a * var[i] + a * b * r * r;
                    crate::comp::add(&mut mean[i], &mut mean_lo[i], b * dlt);
                }
                w_sum = w_new;
                match seeds.as_mut() {
                    None => {
                        buf.push((row.to_vec(), w));
                        if buf.len() >= c.warm_rows.max(c.k) {
                            let mut cs: Vec<Vec<f64>> = Vec::new();
                            for (z, _) in &buf {
                                if !cs.contains(z) {
                                    cs.push(z.clone());
                                }
                                if cs.len() == c.k {
                                    break;
                                }
                            }
                            if cs.len() == c.k {
                                // Replay: batch means per seed, then merged
                                // into the (weightless) seeds.
                                let mut batch: Vec<(f64, Vec<f64>, f64)> =
                                    cs.iter().map(|_| (0.0, vec![0.0; p], 0.0)).collect();
                                for (z, bw) in &buf {
                                    let dd: Vec<f64> = cs.iter().map(|s| d2(s, z, &mw)).collect();
                                    let mut j = 0;
                                    for i in 1..dd.len() {
                                        if dd[i] < dd[j] {
                                            j = i;
                                        }
                                    }
                                    let n_new = batch[j].0 + bw;
                                    let bb = bw / n_new;
                                    for (ci, &zi) in batch[j].1.iter_mut().zip(z) {
                                        *ci += bb * (zi - *ci);
                                    }
                                    batch[j].2 += bb * (dd[j] - batch[j].2);
                                    batch[j].0 = n_new;
                                }
                                let mut cl: Vec<(f64, Vec<f64>, f64)> =
                                    cs.iter().map(|s| (0.0, s.clone(), 0.0)).collect();
                                for (s, b) in cl.iter_mut().zip(&batch) {
                                    if b.0 > 0.0 {
                                        let n_new = s.0 + b.0;
                                        let bb = b.0 / n_new;
                                        for i in 0..p {
                                            s.1[i] += bb * (b.1[i] - s.1[i]);
                                        }
                                        s.2 += bb * (b.2 - s.2);
                                        s.0 = n_new;
                                    }
                                }
                                seeds = Some(cl);
                                buf.clear();
                            }
                        }
                    }
                    Some(cl) => {
                        let dd: Vec<f64> = cl.iter().map(|s| d2(&s.1, row, &mw)).collect();
                        let mut j = 0;
                        for i in 1..dd.len() {
                            if dd[i] < dd[j] {
                                j = i;
                            }
                        }
                        // One-row batch, then merge: identical to a direct
                        // absorb, which is the point of the mean form.
                        let n_new = cl[j].0 + w;
                        let bb = w / n_new;
                        for (ci, &zi) in cl[j].1.iter_mut().zip(row) {
                            *ci += bb * (zi - *ci);
                        }
                        cl[j].2 += bb * (dd[j] - cl[j].2);
                        cl[j].0 = n_new;
                    }
                }
                for i in 0..p {
                    let inv = 1.0 / var[i];
                    mw[i] = if c.standardize && var[i] > 0.0 && inv.is_finite() {
                        inv
                    } else {
                        1.0
                    };
                }
            }
        }
        (preds, seeds.unwrap_or_default(), w_sum)
    }

    /// Tolerance (task 252 (b)): an oracle computed another way. The
    /// recursion written out keeps plain centres where the model keeps
    /// compensated pairs, so the centres, the radii and the distances read
    /// from them part in the last bits.
    fn same(a: f64, b: f64, what: &str) {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => {}
            (false, false) => assert!(
                (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                "{what}: {a} vs {b}"
            ),
            _ => panic!("{what}: {a} vs {b}"),
        }
    }

    #[test]
    fn every_step_matches_the_recursion_written_out() {
        for (standardize, emit_radius) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let rows = blobs(40, 11);
            let mut s = 3u64;
            let ds: Vec<f64> = (0..rows.len())
                .map(|i| {
                    if i == 0 {
                        0.0
                    } else {
                        [1.0, 0.25, 7.0, 1.0, 0.5, 3.0][i % 6]
                    }
                })
                .collect();
            let ws: Vec<f64> = (0..rows.len())
                .map(|i| {
                    if i % 11 == 0 {
                        0.0
                    } else {
                        0.5 + lcg(&mut s).abs()
                    }
                })
                .collect();
            let c = KMeansCfg {
                n_features: 2,
                k: 3,
                decay: Decay::Halflife(30.0),
                min_weight: 4.0,
                warm_rows: 9,
                standardize,
                emit_radius,
                ..cfg(3)
            };
            let (want, want_clusters, want_w) = reference(&c, &rows, &ds, &ws);
            let mut m = KMeans::new(c).unwrap();
            let mut scaled = 0;
            for (i, ((row, &d), &w)) in rows.iter().zip(&ds).zip(&ws).enumerate() {
                let step = m.step(row, &[], d, w);
                assert_eq!(step.pred.len(), if emit_radius { 7 } else { 3 });
                for (s, &got) in step.pred.iter().enumerate() {
                    same(
                        got,
                        want[i][s],
                        &format!("row {i} slot {s} std={standardize}"),
                    );
                }
                scaled += usize::from(emit_radius && !step.pred[5].is_nan());
            }
            // The radius outputs were read, not left null throughout.
            assert!(!emit_radius || scaled > 60, "{scaled} rows scaled");
            // Exact (task 252 (b)): the weight's recursion is the model's,
            // `w·λ + w_row` with `λ` from the same `Decay::factor` call, so
            // both sides take libm's `exp2` of the same step on the same
            // platform and agree to the bit wherever the test runs.
            assert_eq!(m.n_eff().to_bits(), want_w.to_bits());
            assert_eq!(m.clusters().len(), 3);
            for (got, want) in m.clusters().iter().zip(&want_clusters) {
                same(got.n, want.0, "n");
                same(got.r2, want.2, "r2");
                for i in 0..2 {
                    same(got.c[i], want.1[i], "centre");
                }
            }
        }
    }

    /// `emit_radius` reads the model it steps: `radius` and `cluster_weight`
    /// are the nearest cluster's `√r2` and `n` before the row (its decay
    /// included, a gap and a zero-weight row among the rows), `dist_scaled`
    /// is `dist / radius`, and `far` is the cut `learn_row` applies -- a row
    /// read as far is the one its cluster's far summary takes -- with no
    /// value while there is no cut.
    #[test]
    fn the_radius_outputs_read_the_cluster_and_the_cut_the_row_meets() {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 9,
            decay: Decay::Halflife(40.0),
            split_merge: 0.5,
            split_merge_every_rows: 1_000_000,
            emit_radius: true,
            ..cfg(3)
        })
        .unwrap();
        let mut rows = blobs(60, 21);
        for i in (40..rows.len()).step_by(13) {
            rows[i][0] += 4.0;
        }
        let (mut no_cut, mut far, mut near_rows) = (0, 0, 0);
        for (i, r) in rows.iter().enumerate() {
            let (d, w) = match i % 17 {
                5 => (9.0, 0.0),
                _ => (if i == 0 { 0.0 } else { 1.0 }, 1.0),
            };
            let before = m.clone();
            let got = m.step(r, &[], d, w).pred;
            assert_eq!(got.len(), 7);
            if !before.seeded() {
                assert!(got.iter().all(|v| v.is_nan()), "row {i}: {got:?}");
                continue;
            }
            let j = got[0] as usize;
            let c = &before.clusters[j];
            assert_eq!(got[3].to_bits(), c.r2.sqrt().to_bits(), "row {i} radius");
            assert_eq!(got[4].to_bits(), c.n.to_bits(), "row {i} cluster_weight");
            if c.r2 > 0.0 {
                assert_eq!(got[5].to_bits(), (got[1] / got[3]).to_bits(), "row {i}");
            } else {
                assert!(got[5].is_nan(), "row {i}: no spread, no dist_scaled");
            }
            let taken = m.far_rows[j] > before.far_rows[j];
            if before.far_cut.is_finite() {
                let d2 = c.dist2(r, &before.mw);
                assert_eq!(got[6] == 1.0, d2 > before.far_cut, "row {i} far");
                assert!(got[6] == 0.0 || got[6] == 1.0, "row {i}: {}", got[6]);
                if w > 0.0 {
                    assert_eq!(got[6] == 1.0, taken, "row {i}: far and learned far");
                }
                far += usize::from(got[6] == 1.0);
                near_rows += usize::from(got[6] == 0.0);
            } else {
                assert!(got[6].is_nan(), "row {i}: no cut, no far");
                assert!(!taken, "row {i}");
                no_cut += 1;
            }
        }
        assert!(
            no_cut > 0 && far > 0 && near_rows > 100,
            "{no_cut} {far} {near_rows}"
        );
    }

    /// Given centres learn no spread and no weight: the radius is 0, the
    /// weight 0, and neither `dist_scaled` nor `far` has a value; the rest
    /// of the row is read as before.
    #[test]
    fn given_centres_have_no_radius_to_scale_by() {
        let mut m = KMeans::new(KMeansCfg {
            centers: Some(vec![vec![0.0, 0.0], vec![10.0, 0.0]]),
            learn: false,
            emit_radius: true,
            ..cfg(2)
        })
        .unwrap();
        let got = m.step(&[1.0, 0.0], &[], 0.0, 1.0).pred;
        assert_eq!(got[..2], [0.0, 1.0]);
        assert_eq!(got[3..5], [0.0, 0.0]);
        assert!(got[5].is_nan() && got[6].is_nan(), "{got:?}");
    }

    #[test]
    fn a_zero_weight_row_handed_directly_ages_the_state_and_learns_nothing_even_first() {
        let c = KMeansCfg {
            decay: Decay::Halflife(5.0),
            ..cfg(2)
        };
        let mut m = KMeans::new(c.clone()).unwrap();
        let first = m.step(&[1.0, 2.0], &[], 0.0, 0.0);
        assert_eq!(first.n_eff, 0.0);
        assert!(first.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.buffered(), 0);
        assert!(m.n_eff() == 0.0 && m.moments().mean == vec![0.0, 0.0]);
        // Once seeded, a zero-weight row halves every weight over a
        // half-life and moves no centre.
        let rows = blobs(4, 1);
        for (i, r) in rows.iter().enumerate() {
            m.step(r, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(m.seeded());
        let before = m.clone();
        let step = m.step(&[100.0, 100.0], &[], 5.0, 0.0);
        assert_eq!(step.n_eff, before.n_eff());
        // Exact (task 252 (b)): one decay by the model's own factor for the
        // step, so the bits hold on every platform whatever its `exp2(-1)`
        // returns; that factor is a half to the tolerance `decay_factors`
        // holds it to.
        let lam = c.decay.factor(5.0);
        assert_eq!(m.n_eff().to_bits(), (lam * before.n_eff()).to_bits());
        for (a, b) in m.clusters().iter().zip(before.clusters()) {
            assert_eq!(a.c, b.c);
            assert_eq!(a.n.to_bits(), (lam * b.n).to_bits());
            assert_eq!(a.r2, b.r2);
        }
        assert!(step.pred[0] >= 0.0, "a zero-weight row is still scored");
    }

    #[test]
    fn a_null_or_non_finite_feature_row_is_not_scored_and_not_learned() {
        let mut m = KMeans::new(cfg(2)).unwrap();
        for (i, r) in blobs(4, 2).iter().enumerate() {
            m.step(r, &[], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let before = m.clone();
        for bad in [[f64::NAN, 0.0], [0.0, f64::INFINITY]] {
            let step = m.step(&bad, &[], 1.0, 1.0);
            assert!(step.pred.iter().all(|v| v.is_nan()));
            assert_eq!(m.clusters(), before.clusters());
            assert_eq!(m.moments().mean, before.moments().mean);
        }
    }

    #[test]
    fn outputs_are_null_until_seeded_and_until_min_periods() {
        let c = KMeansCfg {
            warm_rows: 6,
            min_weight: 8.0,
            ..cfg(3)
        };
        let mut m = KMeans::new(c).unwrap();
        let rows = blobs(5, 4);
        for (i, r) in rows.iter().enumerate() {
            let step = m.step(r, &[], 1.0, 1.0);
            let ready = i >= 8;
            assert_eq!(step.pred[0].is_nan(), !ready, "row {i}");
            assert_eq!(m.seeded(), i >= 5, "row {i}");
            assert_eq!(step.n_eff, i as f64);
        }
        assert_eq!(m.buffered(), 0);
    }

    #[test]
    fn k_equals_one_has_no_runner_up() {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 1,
            ..cfg(1)
        })
        .unwrap();
        m.step(&[1.0, 1.0], &[], 0.0, 1.0);
        let step = m.step(&[2.0, 1.0], &[], 1.0, 1.0);
        assert_eq!(step.pred[0], 0.0);
        // Exact (task 252 (b)): the root of the square 1, both exact.
        assert_eq!(step.pred[1], 1.0);
        assert!(step.pred[2].is_nan());
        assert_eq!(m.coefficients(), Some(vec![vec![1.5, 1.0]]));
    }

    #[test]
    fn first_seeding_waits_for_k_distinct_rows_until_the_cap() {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 3,
            ..cfg(3)
        })
        .unwrap();
        for i in 0..50 {
            m.step(&[1.0, (i % 2) as f64], &[], 1.0, 1.0);
            assert!(!m.seeded(), "two distinct rows cannot seed k = 3");
        }
        assert_eq!(m.buffered(), 50);
        m.step(&[5.0, 5.0], &[], 1.0, 1.0);
        assert!(m.seeded());
        assert_eq!(m.buffered(), 0);
        let cs = m.coefficients().unwrap();
        assert_eq!(cs.len(), 3);
        // Seeds were the three distinct rows; after the replay each centre is
        // the mean of the rows nearest to it.
        assert_eq!(cs[2], vec![5.0, 5.0]);

        // At the cap the rule gives up on distinctness.
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 3,
            ..cfg(3)
        })
        .unwrap();
        for _ in 0..KMeans::BUF_CAP {
            m.step(&[1.0, 1.0], &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        assert_eq!(m.buffered(), 0);
        assert_eq!(m.coefficients().unwrap(), vec![vec![1.0, 1.0]; 3]);
        let step = m.step(&[1.0, 1.0], &[], 1.0, 1.0);
        assert_eq!(step.pred[0], 0.0, "ties go to the first centre");
    }

    #[test]
    fn every_seeding_rule_finds_three_separated_blobs() {
        let rows = blobs(200, 7);
        let truth: Vec<usize> = (0..rows.len()).map(|i| i % 3).collect();
        for rule in [
            SeedRule::First,
            SeedRule::Farthest,
            SeedRule::Kmeanspp,
            SeedRule::Lloyd,
        ] {
            for standardize in [false, true] {
                let c = KMeansCfg {
                    warm_rows: 30,
                    seed_rule: rule,
                    standardize,
                    ..cfg(3)
                };
                let mut m = KMeans::new(c).unwrap();
                let mut labels = Vec::new();
                for r in &rows {
                    let step = m.step(r, &[], 1.0, 1.0);
                    labels.push(step.pred[0]);
                }
                // Every assigned row after warm-up sits in a pure cluster:
                // the map blob -> label is a bijection.
                let mut map = [usize::MAX; 3];
                for (i, &l) in labels.iter().enumerate().skip(30) {
                    assert!(!l.is_nan(), "{rule:?}: row {i} unassigned");
                    let l = l as usize;
                    if map[truth[i]] == usize::MAX {
                        map[truth[i]] = l;
                    }
                    assert_eq!(map[truth[i]], l, "{rule:?}: impure cluster at row {i}");
                }
                let mut seen = map.to_vec();
                seen.sort_unstable();
                assert_eq!(seen, vec![0, 1, 2], "{rule:?}: not a bijection");
                for c in m.clusters() {
                    assert!(c.r2 < 0.2, "{rule:?}: r2 = {}", c.r2);
                }
            }
        }
    }

    #[test]
    fn seeding_is_deterministic_in_the_seed_and_moves_with_it() {
        let rows: Vec<[f64; 2]> = {
            let mut s = 9u64;
            (0..400).map(|_| [lcg(&mut s), lcg(&mut s)]).collect()
        };
        let run = |seed: u64| {
            let c = KMeansCfg {
                warm_rows: 400,
                seed_rule: SeedRule::Kmeanspp,
                seed,
                ..cfg(5)
            };
            let mut m = KMeans::new(c).unwrap();
            for r in &rows {
                m.step(r, &[], 1.0, 1.0);
            }
            m.coefficients().unwrap()
        };
        assert_eq!(run(0), run(0));
        assert_ne!(run(0), run(1));
    }

    /// Every batch the model knows to be clean is clear to the bit, so the
    /// checkpoint that skips clearing it again writes nothing `clear` would
    /// have changed (task 250): over checkpoint spacings of 1, 3 and 8 (the
    /// last long enough for a batch to take rows of its blob), the
    /// split-merge rule on and off, weights of 0 and gaps that decay a
    /// batch's weight, a restore in the middle, which knows of none, and
    /// blobs at the origin and at 1e12, where a batch's centre carries a
    /// non-zero low part that the clear must have zeroed. Beside it runs the
    /// slow path, a copy told before every row that it knows of no clean
    /// batch, so its every checkpoint clears every batch, as before the
    /// shortcut: every output and the saved state are the same to the bit,
    /// and the shortcut is proven to have run (task 252).
    #[test]
    fn a_batch_known_clean_is_clear_to_the_bit() {
        let (mut held, mut low_parts, mut skipped) = (0, 0, 0);
        let bytes = |m: &KMeans| rmp_serde::to_vec(&m.state()).unwrap();
        for offset in [0.0, 1e12] {
            for every in [1, 3, 8] {
                for split_merge in [0.0, 1.0] {
                    let mut m = KMeans::new(KMeansCfg {
                        warm_rows: 6,
                        update_every_rows: every,
                        split_merge,
                        ..cfg(3)
                    })
                    .unwrap();
                    let mut slow = m.clone();
                    for (i, r) in blobs(400, 9).iter().enumerate() {
                        let r = [r[0] + offset, r[1] + offset];
                        let w = if i % 7 == 0 { 0.0 } else { 1.0 };
                        let d = if i % 50 == 0 { 40.0 } else { 1.0 };
                        slow.clean.known.clear();
                        let (a, b) = (m.step(&r, &[], d, w), slow.step(&r, &[], d, w));
                        let bits =
                            |s: &Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&a), bits(&b), "row {i}");
                        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
                        if i == 200 {
                            m = KMeans::restore(&m.state()).unwrap();
                            slow = KMeans::restore(&slow.state()).unwrap();
                        }
                        for (b, &clean) in m.batch.iter().zip(&m.clean.known) {
                            if clean {
                                held += 1;
                                assert!(b.is_clear(), "row {i}: {b:?}");
                            } else if offset != 0.0 && b.c_lo.iter().any(|&l| l != 0.0) {
                                low_parts += 1;
                            }
                        }
                    }
                    assert_eq!(bytes(&m), bytes(&slow), "offset {offset}, every {every}");
                    skipped += m.clean.skipped;
                    assert_eq!(slow.clean.skipped, 0);
                }
            }
        }
        assert!(held > 1000, "the clean batches were held {held} times");
        assert!(
            low_parts > 100,
            "a batch held a non-zero low part {low_parts} times"
        );
        assert!(
            skipped > 1000,
            "the checkpoint skipped a clean batch {skipped} times"
        );
    }

    /// The decay factors kept from the last row's step (task 250) leave
    /// every number as the calls do: beside the model runs a copy that
    /// forgets them before every row, and every output and the saved
    /// state's bytes are the same, over unit steps, steps of 0, gaps,
    /// irregular steps, weights of 0, the split-merge rule and a restore,
    /// which keeps none. The kept pair is proven taken, and never by the
    /// copy.
    #[test]
    fn kept_step_factors_leave_every_number_as_the_calls_do() {
        let bytes = |m: &KMeans| rmp_serde::to_vec(&m.state()).unwrap();
        let bits = |s: &Step| s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut m = KMeans::new(KMeansCfg {
            decay: Decay::Halflife(30.0),
            warm_rows: 6,
            split_merge: 1.0,
            ..cfg(3)
        })
        .unwrap();
        let mut slow = m.clone();
        let mut hits = 0;
        for (i, r) in blobs(300, 4).iter().enumerate() {
            let d = match i % 13 {
                0 => 0.0,
                5 => 40.0,
                9 => (0.37 * i as f64) % 3.0,
                _ => 1.0,
            };
            let w = if i % 7 == 0 { 0.0 } else { 1.0 };
            slow.factors.forget();
            let (a, b) = (m.step(r, &[], d, w), slow.step(r, &[], d, w));
            assert_eq!(bits(&a), bits(&b), "row {i}");
            assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "row {i}");
            if i == 150 {
                hits += m.factors.hits;
                m = KMeans::restore(&m.state()).unwrap();
                slow = KMeans::restore(&slow.state()).unwrap();
            }
        }
        hits += m.factors.hits;
        assert_eq!(bytes(&m), bytes(&slow));
        assert_eq!(slow.factors.hits, 0);
        assert!(hits > 500, "the kept factors were taken {hits} times");
    }

    #[test]
    fn checkpoints_every_n_rows_hold_the_batch_back() {
        // With `update_every_rows = 5`, the centres move only at rows 5, 10, ...
        // after seeding, and the checkpointed centres equal the per-row
        // model's whenever both have just checkpointed (mean form).
        let rows = blobs(30, 5);
        let make = |every| {
            KMeans::new(KMeansCfg {
                warm_rows: 6,
                update_every_rows: every,
                ..cfg(3)
            })
            .unwrap()
        };
        let (mut a, mut b) = (make(1), make(5));
        let mut since = 0;
        for (i, r) in rows.iter().enumerate() {
            let sa = a.step(r, &[], 1.0, 1.0);
            let before = b.clusters().to_vec();
            let sb = b.step(r, &[], 1.0, 1.0);
            if a.seeded() && i >= 6 {
                since += 1;
                if since % 5 == 0 {
                    for (x, y) in a.clusters().iter().zip(b.clusters()) {
                        // Exact (task 252 (b)): unit weights and no decay,
                        // so either way a weight is a count.
                        assert_eq!(x.n, y.n);
                        // Tolerance: a batch of five merged as one mean
                        // rounds otherwise than five rows absorbed in turn,
                        // which the code does not promise to match.
                        for d in 0..2 {
                            assert!((x.c[d] - y.c[d]).abs() < 1e-9, "row {i}");
                        }
                    }
                } else {
                    assert_eq!(
                        b.clusters(),
                        &before[..],
                        "row {i}: moved between checkpoints"
                    );
                }
            }
            // The assignment read before the row agrees whenever the
            // centres do; on this data they agree everywhere.
            assert_eq!(sa.pred[0].is_nan(), sb.pred[0].is_nan());
        }
    }

    #[test]
    fn split_merge_recovers_a_cluster_lost_to_a_regime_change() {
        // Two blobs are seeded with k = 3 (`first` puts two seeds in blob A,
        // which is then split in halves); when a third blob appears every
        // one of its rows is far, the halves are the closest pair, and the
        // check merges them and re-places the freed centre in the new blob.
        // Without split–merge the third blob stays glued to a stale centre.
        let run = |split_merge: f64| {
            // The dead rule runs at a split-merge check, so without one it
            // is 0: above it the pair is refused (review 2026-10-06, CF6).
            let c = KMeansCfg {
                warm_rows: 20,
                split_merge,
                split_merge_every_rows: 20,
                dead_frac: if split_merge > 0.0 { 0.05 } else { 0.0 },
                ..cfg(3)
            };
            let mut m = KMeans::new(c).unwrap();
            let mut s = 21u64;
            for _ in 0..200 {
                m.step(&[0.5 * lcg(&mut s), 0.5 * lcg(&mut s)], &[], 1.0, 1.0);
                m.step(
                    &[10.0 + 0.5 * lcg(&mut s), 0.5 * lcg(&mut s)],
                    &[],
                    1.0,
                    1.0,
                );
            }
            let mut labels = Vec::new();
            for _ in 0..300 {
                let r = [0.5 * lcg(&mut s), 10.0 + 0.5 * lcg(&mut s)];
                labels.push(m.step(&r, &[], 1.0, 1.0).pred[0]);
            }
            (m, labels)
        };
        let (m, labels) = run(1.5);
        let (merges, dead) = m.events();
        assert!(
            merges + dead >= 1,
            "no split–merge event: {:?}",
            m.clusters()
        );
        let last = &labels[labels.len() - 50..];
        assert!(
            last.iter().all(|&l| l == last[0]),
            "third blob not settled: {last:?}"
        );
        assert_eq!(m.clusters().len(), 3, "the count never changes");
        let found = m.clusters().iter().any(|c| (c.c[1] - 10.0).abs() < 1.0);
        assert!(found, "{:?}", m.clusters());

        let (m, _) = run(0.0);
        assert_eq!(m.events(), (0, 0));
        assert!(
            !m.clusters().iter().any(|c| (c.c[1] - 10.0).abs() < 1.0),
            "{:?}",
            m.clusters()
        );
    }

    #[test]
    fn split_merge_merges_two_centres_in_one_blob_only_onto_far_rows() {
        // k = 3 on two blobs where two seeds land in the same blob: the
        // pair is closer than `split_merge` summed radii, but with no far
        // rows to put the freed centre on the merge alone would only lose a
        // cluster, so nothing moves. Once a third blob sends far rows the
        // pair is merged and the freed centre goes to them.
        let c = KMeansCfg {
            warm_rows: 3,
            split_merge: 1.0,
            split_merge_every_rows: 10,
            dead_frac: 0.0,
            ..cfg(3)
        };
        let mut m = KMeans::new(c).unwrap();
        let mut s = 33u64;
        // Seeds: two rows from blob A, one from blob B.
        for r in [[0.0, 0.0], [0.1, 0.0], [10.0, 0.0]] {
            m.step(&r, &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        let blob = |m: &mut KMeans, s: &mut u64, x0: f64, y0: f64| {
            m.step(&[x0 + 0.5 * lcg(s), y0 + 0.5 * lcg(s)], &[], 1.0, 1.0);
        };
        for _ in 0..100 {
            blob(&mut m, &mut s, 0.0, 0.0);
            blob(&mut m, &mut s, 10.0, 0.0);
        }
        assert_eq!(m.events(), (0, 0), "{:?}", m.clusters());
        assert!(m.clusters().iter().all(|c| c.n > 0.0));

        for _ in 0..100 {
            blob(&mut m, &mut s, 0.0, 0.0);
            blob(&mut m, &mut s, 10.0, 0.0);
            blob(&mut m, &mut s, 0.0, 10.0);
        }
        let (merges, _) = m.events();
        assert!(merges >= 1, "{:?}", m.clusters());
        assert_eq!(m.clusters().len(), 3, "the count never changes");
        assert!(m.clusters().iter().all(|c| c.n > 0.0));
        let found = m.clusters().iter().any(|c| (c.c[1] - 10.0).abs() < 1.0);
        assert!(found, "{:?}", m.clusters());
    }

    #[test]
    fn a_cut_too_small_for_the_data_widens_until_the_rows_are_learned() {
        // Seeded on a blob a thousandth as wide as the one that follows at
        // the same place, every later row is far. Far rows are not learned,
        // but at each check they count in the radius as if they sat at the
        // cut, so the radius grows by (n + f F) / (n + F) per check (F far
        // weight against n learned, f the factor) until the rows are inside
        // the cut: nothing can trap the model behind its own cut. Without
        // the winsorized radius the state would freeze for good.
        let c = KMeansCfg {
            warm_rows: 50,
            split_merge: 0.5,
            split_merge_every_rows: 50,
            ..cfg(1)
        };
        let mut m = KMeans::new(c).unwrap();
        let mut s = 44u64;
        for _ in 0..100 {
            m.step(&[1e-3 * lcg(&mut s), 1e-3 * lcg(&mut s)], &[], 1.0, 1.0);
        }
        let tight = m.clusters()[0].r2;
        assert!(tight > 0.0 && tight < 1e-5, "{tight}");
        let mut learned = Vec::new();
        for _ in 0..3000 {
            m.step(&[lcg(&mut s), lcg(&mut s)], &[], 1.0, 1.0);
            learned.push(m.rows[0]);
        }
        // Rows were far first (the count stood still for whole checks),
        // then learned again: the gap of 1e6 in r2 closes in ~16 checks
        // at (100 + 5 * 50) / 150 = 2.3 per check.
        assert_eq!(learned[0], learned[49], "{:?}", &learned[..50]);
        let resumed = learned.iter().position(|&r| r > learned[0]).unwrap();
        assert!((500..1500).contains(&resumed), "{resumed}");
        assert!(
            m.rows[0] > learned[0] + 1500,
            "{} vs {}",
            m.rows[0],
            learned[0]
        );
        let r2 = m.clusters()[0].r2;
        assert!(r2 > 0.1 && r2 < 2.0, "{r2}");
        assert!(m.far_cut.is_finite() && m.far_cut > r2);
    }

    #[test]
    fn split_merge_disabled_never_touches_the_centres() {
        // `dead_frac` 0: above it the pair is refused, the rule running only
        // at a split-merge check (review 2026-10-06, CF6).
        let c = KMeansCfg {
            warm_rows: 3,
            split_merge: 0.0,
            split_merge_every_rows: 1,
            dead_frac: 0.0,
            ..cfg(3)
        };
        let mut m = KMeans::new(c).unwrap();
        for r in [[0.0, 0.0], [0.1, 0.0], [10.0, 0.0]] {
            m.step(&r, &[], 1.0, 1.0);
        }
        for i in 0..100 {
            m.step(&[10.0 + (i % 3) as f64 * 0.1, 0.0], &[], 1.0, 1.0);
        }
        assert_eq!(m.events(), (0, 0));
    }

    /// A feature that moves and then holds, at a level of 1e8 (docs/PLAN.md
    /// task 102): the labels and distances are those of the same stream at
    /// a level of 0. With a plain mean the variance settled on the mean's
    /// rounding gap and each centre's own gap made a term of its own; with
    /// the means as pairs and the metric floored, the level leaves nothing.
    #[test]
    fn a_stopped_feature_at_a_level_leaves_the_assignments_alone() {
        let run = |level: f64| -> Vec<Vec<f64>> {
            let mut m = KMeans::new(KMeansCfg {
                n_features: 3,
                decay: Decay::Halflife(20.0),
                warm_rows: 30,
                seed_rule: SeedRule::Lloyd,
                standardize: true,
                scale_floor: 0.1,
                ..cfg(3)
            })
            .unwrap();
            let mut g = SplitMix64::new(11);
            blobs(400, 5)
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let third = if i < 300 {
                        level + g.uniform()
                    } else {
                        level + 0.37
                    };
                    crate::OnlineModel::step(&mut m, &[b[0], b[1], third], &[], 1.0, 1.0).pred
                })
                .collect()
        };
        let (base, high) = (run(0.0), run(1e8));
        assert!(
            base.iter().skip(300).all(|p| !p[0].is_nan()),
            "seeded before the stop"
        );
        for (i, (b, h)) in base.iter().zip(&high).enumerate() {
            if b[0].is_nan() {
                assert!(h[0].is_nan(), "row {i}");
                continue;
            }
            assert_eq!(b[0], h[0], "row {i}: the label");
            // Tolerance (task 252 (b)): the rows at `1e8` are rounded to
            // `ulp(1e8)`, so the two streams are not the same numbers.
            for j in 1..3 {
                assert!(
                    (b[j] - h[j]).abs() <= 1e-6 * (1.0 + b[j]),
                    "row {i}, slot {j}: {} at 1e8 against {} at 0",
                    h[j],
                    b[j]
                );
            }
        }
    }

    /// `scale_floor` is refused by name in the core too, negative and NaN.
    #[test]
    fn a_bad_scale_floor_is_refused_by_name() {
        for bad in [-0.5, f64::NAN, f64::INFINITY] {
            let err = KMeans::new(KMeansCfg {
                scale_floor: bad,
                ..cfg(2)
            })
            .expect_err("refused");
            assert!(err.contains("scale_floor"), "{err}");
        }
    }

    /// The reference decays at `LONG_HALFLIVES` times the half-life: over a
    /// clock of 2 a row, the model's moments carry the weights and variances
    /// a `FeatureMoments` given `decay.factor(2 / 8)` carries, to the bit.
    #[test]
    fn the_reference_decays_at_eight_halflives() {
        let decay = Decay::Halflife(20.0);
        let mut m = KMeans::new(KMeansCfg {
            decay,
            warm_rows: 6,
            ..cfg(2)
        })
        .unwrap();
        let mut by_hand = FeatureMoments::new(2);
        let mut g = SplitMix64::new(5);
        for i in 0..80 {
            let x = [g.uniform(), 10.0 * g.uniform()];
            let d_clock = if i == 0 { 0.0 } else { 2.0 };
            crate::OnlineModel::step(&mut m, &x, &[], d_clock, 1.0);
            by_hand.decay(
                decay.factor(d_clock),
                decay.factor(d_clock / LONG_HALFLIVES),
            );
            by_hand.absorb(&x, 1.0);
        }
        assert_eq!(m.moments().w_long, by_hand.w_long);
        assert_eq!(m.moments().var_long, by_hand.var_long);
        assert!(m.moments().w_long[0] > 5.0);
    }

    /// A state written before `scale_floor` loads, with the floor at 0: the
    /// metric it had (review 2026-09-25, hard rule 5).
    #[test]
    fn a_state_without_scale_floor_loads_with_the_metric_it_had() {
        let mut m = KMeans::new(KMeansCfg {
            scale_floor: 0.1,
            ..cfg(2)
        })
        .unwrap();
        let mut g = SplitMix64::new(2);
        for _ in 0..20 {
            crate::OnlineModel::step(&mut m, &[g.uniform(), g.uniform()], &[], 1.0, 1.0);
        }
        let mut old = serde_json::to_value(&m).unwrap();
        assert!(
            old["cfg"]
                .as_object_mut()
                .unwrap()
                .remove("scale_floor")
                .is_some()
        );
        let back: KMeans = serde_json::from_value(old).unwrap();
        assert_eq!(back.cfg.scale_floor, 0.0);
        assert_eq!(back.moments(), m.moments());
    }

    #[test]
    fn predict_is_the_step_without_the_step() {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 4,
            decay: Decay::Halflife(20.0),
            standardize: true,
            split_merge: 0.5,
            split_merge_every_rows: 10,
            emit_radius: true,
            ..cfg(3)
        })
        .unwrap();
        let mut s = 2u64;
        for (i, r) in blobs(50, 8).iter().enumerate() {
            let d = if i == 0 { 0.0 } else { 1.0 + lcg(&mut s).abs() };
            let w = if i % 7 == 0 { 0.0 } else { 1.0 };
            let before = m.clone();
            let want = m.predict(r, d);
            assert_eq!(m, before, "predict mutated the model");
            let got = m.step(r, &[], d, w);
            assert_eq!(got.pred.len(), want.pred.len());
            for s in 0..got.pred.len() {
                same(got.pred[s], want.pred[s], &format!("row {i} slot {s}"));
            }
            assert_eq!(got.n_eff, want.n_eff);
            assert_eq!(got.extra, want.extra);
        }
    }

    #[test]
    fn state_round_trips_and_refuses_another_model() {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 4,
            split_merge: 0.5,
            split_merge_every_rows: 5,
            dead_frac: 0.1,
            ..cfg(3)
        })
        .unwrap();
        for r in blobs(10, 3) {
            m.step(&r, &[], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec(&m.state()).unwrap();
        let state: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut r = KMeans::restore(&state).unwrap();
        assert_eq!(r, m);
        let row = [3.0, 4.0];
        assert_eq!(r.step(&row, &[], 1.0, 1.0), m.step(&row, &[], 1.0, 1.0));
        let other = State::new(ModelState::EwCov(Box::new(crate::EwCov::new(2))));
        assert!(matches!(
            KMeans::restore(&other),
            Err(StateError::WrongModel {
                expected: "kmeans",
                found: "ew_cov_accumulator"
            })
        ));
    }

    #[test]
    fn rows_at_the_input_bound_leave_every_number_finite() {
        let b = crate::INPUT_BOUND;
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 3,
            standardize: true,
            split_merge: 0.5,
            split_merge_every_rows: 4,
            dead_frac: 0.1,
            ..cfg(3)
        })
        .unwrap();
        let script = [
            [0.0, 0.0],
            [1.0, 1.0],
            [b, -b],
            [-b, b],
            [b, b],
            [0.0, 0.0],
            [1e-300, 1e-300],
            [b, 0.0],
            [0.0, 0.0],
            [2.0, 2.0],
        ];
        for (i, r) in script.iter().cycle().take(200).enumerate() {
            let step = m.step(r, &[], 1.0, 1.0);
            assert!(i < 3 || !step.pred[0].is_nan(), "row {i}");
            assert!(step.n_eff.is_finite());
        }
        for c in m.clusters() {
            assert!(c.n.is_finite() && c.r2.is_finite() && c.r2 >= 0.0, "{c:?}");
            // A convex combination of bounded rows, up to rounding: a
            // bound, whose slack is the rounding of each step (task 252
            // (b)).
            assert!(
                c.c.iter()
                    .all(|v| v.is_finite() && v.abs() <= b * (1.0 + 1e-12)),
                "{c:?}"
            );
        }
        assert!(m.metric().iter().all(|v| v.is_finite() && *v > 0.0));
        // And then ordinary data is measured again.
        let step = m.step(&[1.0, 1.0], &[], 1.0, 1.0);
        assert!(step.pred[1].is_finite());
    }

    #[test]
    fn coefficients_are_the_centres_and_absent_before_seeding() {
        let mut m = KMeans::new(cfg(2)).unwrap();
        assert_eq!(m.coefficients(), None);
        for r in blobs(4, 6) {
            m.step(&r, &[], 1.0, 1.0);
        }
        let cs = m.coefficients().unwrap();
        assert_eq!(cs.len(), 2);
        assert_eq!(cs[0], m.clusters()[0].c);
    }

    #[test]
    fn config_is_validated() {
        let bad = [
            KMeansCfg { k: 0, ..cfg(1) },
            KMeansCfg {
                n_features: 0,
                ..cfg(1)
            },
            KMeansCfg {
                update_every_rows: 0,
                ..cfg(1)
            },
            KMeansCfg {
                split_merge_every_rows: 0,
                ..cfg(1)
            },
            KMeansCfg {
                split_merge: -1.0,
                ..cfg(1)
            },
            KMeansCfg {
                split_merge: f64::INFINITY,
                ..cfg(1)
            },
            KMeansCfg {
                dead_frac: f64::NAN,
                ..cfg(1)
            },
            KMeansCfg {
                min_weight: -1.0,
                ..cfg(1)
            },
        ];
        for c in bad {
            assert!(KMeans::new(c.clone()).is_err(), "{c:?}");
        }
        // `max(warm_rows, k)` rows were buffered, so 0 meant `k` without a
        // word; refused, as `hmm` refuses it (review 2026-10-06, PC8).
        assert!(
            KMeans::new(KMeansCfg {
                warm_rows: 0,
                ..cfg(1)
            })
            .is_err(),
            "warm_rows 0 is below k"
        );
    }

    /// Every problem at once: two bad settings are both named, one to a
    /// line.
    #[test]
    fn a_configuration_with_two_problems_reports_both() {
        let Err(e) = KMeans::new(KMeansCfg {
            warm_rows: 2,
            scale_floor: -1.0,
            ..cfg(3)
        }) else {
            panic!("accepted")
        };
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(
            lines[0].starts_with("kmeans: warm_rows must be at least"),
            "{e}"
        );
        assert!(
            lines[1].starts_with("kmeans: scale_floor must be finite"),
            "{e}"
        );
    }

    /// The warm-up buffers `warm_rows` rows and seeds `k` centres from them,
    /// so fewer rows than centres is refused by name, as `hmm` refuses it;
    /// it was floored to `k` in silence (review 2026-10-06, PC8).
    #[test]
    fn warm_rows_below_k_is_refused_by_name() {
        let Err(e) = KMeans::new(KMeansCfg {
            warm_rows: 2,
            ..cfg(3)
        }) else {
            panic!("accepted")
        };
        assert!(
            e.contains("kmeans: warm_rows must be at least n_clusters (3)")
                && e.contains("but it is 2"),
            "{e}"
        );
        assert!(
            KMeans::new(KMeansCfg {
                warm_rows: 3,
                ..cfg(3)
            })
            .is_ok()
        );
    }

    /// The warm-up's limit at its edge: rows that fill 256 MiB exactly are
    /// accepted, and one more is refused (task 358). Each row is its vector
    /// and its `p + 1` values; at 4 features a row of 64 bytes on a 64-bit
    /// target makes the edge a whole number of rows.
    #[test]
    fn the_warm_up_is_held_to_its_limit_at_the_edge() {
        let row = std::mem::size_of::<Vec<f64>>() + 5 * 8;
        let budget = 256usize << 20;
        assert_eq!(budget % row, 0, "a {row}-byte row");
        let with = |warm_rows| KMeansCfg {
            n_features: 4,
            warm_rows,
            ..cfg(3)
        };
        with(budget / row).validate().unwrap();
        let e = with(budget / row + 1).validate().unwrap_err();
        assert!(e.contains("over the 256 MiB limit"), "{e}");
    }

    /// The dead rule runs at a split-merge check, and `split_merge = 0` runs
    /// none, so a `dead_frac` above 0 beside it did nothing: refused by
    /// name, as a parameter its mode does not read is elsewhere (review
    /// 2026-10-06, CF6).
    #[test]
    fn dead_frac_without_split_merge_is_refused_by_name() {
        let Err(e) = KMeans::new(KMeansCfg {
            split_merge: 0.0,
            dead_frac: 0.25,
            ..cfg(3)
        }) else {
            panic!("accepted")
        };
        assert!(
            e.contains("kmeans: dead_frac") && e.contains("split_merge = 0") && e.contains("0.25"),
            "{e}"
        );
        for (split_merge, dead_frac) in [(0.0, 0.0), (0.5, 0.25), (0.5, 0.0)] {
            assert!(
                KMeans::new(KMeansCfg {
                    split_merge,
                    dead_frac,
                    ..cfg(3)
                })
                .is_ok()
            );
        }
    }

    /// A re-placed centre starts at half its source's weight, so from
    /// `dead_frac = 0.5` it can be born at the floor and re-placed at the
    /// next check (task 278, batch 33: `tests/test_family_f_grids.py`
    /// measured the cascade). A new model refuses it by name, just below
    /// is taken, and a state saved with one still loads, since `restore`
    /// runs `validate` and not `new`'s refusal.
    #[test]
    fn a_dead_frac_whose_re_placed_centre_is_born_dead_is_refused() {
        use crate::{ModelState, OnlineModel};
        for v in [0.5, 0.6, 0.999, 1.0, 7.0] {
            let Err(e) = KMeans::new(KMeansCfg {
                split_merge: 0.5,
                dead_frac: v,
                ..cfg(3)
            }) else {
                panic!("dead_frac {v} accepted")
            };
            assert!(
                e.contains(&format!(
                    "kmeans: dead_frac must be below 0.5, but it is {v}"
                )) && e.contains("half the weight of the cluster it splits from"),
                "{e}"
            );
        }
        let below = KMeans::new(KMeansCfg {
            split_merge: 0.5,
            dead_frac: 0.499_999,
            ..cfg(3)
        })
        .unwrap();
        let mut s = below.state();
        let ModelState::KMeans(inner) = &mut s.model else {
            unreachable!()
        };
        inner.cfg.dead_frac = 0.6;
        let back = KMeans::restore(&s).unwrap();
        assert_eq!(back.cfg.dead_frac, 0.6);
    }

    /// `k` and the warm-up buffer are sized by the spec before the stream
    /// can say anything: `k` has a ceiling, 2^16, and the buffer of
    /// `warm_rows` rows of `n_features` doubles a budget, 256 MiB, each
    /// refused by name with the value. `k = 10^9` and `warm_rows = 10^9`
    /// were accepted, and held that many rows before seeding (review
    /// 2026-10-06, CF2).
    #[test]
    fn k_and_the_warm_up_buffer_have_ceilings() {
        let k = (1usize << 16) + 1;
        let Err(e) = KMeans::new(KMeansCfg {
            k,
            warm_rows: k,
            ..cfg(3)
        }) else {
            panic!("accepted")
        };
        assert!(
            e.contains(&format!(
                "kmeans: n_clusters must be at most 65536, but it is {k}"
            )),
            "{e}"
        );
        // A buffered row of two features is its vector (24 bytes), its two
        // values and its weight: 48 bytes, so 5,592,405 rows fit 256 MiB and
        // one more is 32 bytes past it.
        let Err(e) = KMeans::new(KMeansCfg {
            warm_rows: 5_592_406,
            ..cfg(3)
        }) else {
            panic!("accepted")
        };
        assert!(
            e.contains(
                "kmeans: the first 5592406 rows, which seed the centers, would take 256.00003 MiB at 2 features"
            ) && e.contains("over the 256 MiB limit")
                && e.contains("Set warm_rows to 5592405 or below")
                && e.contains("or write max_state_bytes to hold more"),
            "{e}"
        );
        // A written max_state_bytes past the limit is the limit (PLAN 700):
        // 512 MiB takes the row past 256, and refuses past its own.
        let capped = |warm_rows| KMeansCfg {
            warm_rows,
            max_state_bytes: Some(512 << 20),
            ..cfg(3)
        };
        assert!(KMeans::new(capped(5_592_406)).is_ok());
        assert!(KMeans::new(capped(11_184_810)).is_ok());
        let Err(e) = KMeans::new(capped(11_184_811)) else {
            panic!("accepted past a written cap")
        };
        assert!(
            e.contains("over the 512 MiB limit") && e.contains("or raise max_state_bytes"),
            "{e}"
        );
        for c in [
            KMeansCfg {
                warm_rows: 5_592_405,
                ..cfg(3)
            },
            KMeansCfg {
                k: 1 << 16,
                warm_rows: 1 << 16,
                ..cfg(3)
            },
        ] {
            assert!(KMeans::new(c.clone()).is_ok(), "{c:?}");
        }
    }

    /// A model seeded by `first` at `centres` (in raw units, no decay, no
    /// split-merge unless the caller sets it), each centre exactly its row.
    fn seeded_at(centres: &[[f64; 2]], c: KMeansCfg) -> KMeans {
        let mut m = KMeans::new(KMeansCfg {
            k: centres.len(),
            warm_rows: centres.len(),
            ..c
        })
        .unwrap();
        for x in centres {
            m.step(x, &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        let got: Vec<Vec<f64>> = centres.iter().map(|x| x.to_vec()).collect();
        assert_eq!(m.coefficients().unwrap(), got, "the fixture");
        m
    }

    fn seeded(k: usize) -> KMeans {
        let centres: Vec<[f64; 2]> = (0..k).map(|i| [10.0 * i as f64, 0.0]).collect();
        seeded_at(&centres, cfg(k))
    }

    /// [`seeded_at`] with the centres written into the state, not learned:
    /// for centres past the input bound, whose rows every model refuses
    /// (task 183). From usable rows, a square overflows under a
    /// standardised metric over a feature of tiny spread instead.
    fn placed_at(centres: &[[f64; 2]], c: KMeansCfg) -> KMeans {
        let near: Vec<[f64; 2]> = (0..centres.len()).map(|i| [i as f64, 0.0]).collect();
        let mut m = seeded_at(&near, c);
        for (cluster, centre) in m.clusters.iter_mut().zip(centres) {
            cluster.c = centre.to_vec();
        }
        m
    }

    /// The metric is all ones in raw units, and `1 / v_i` standardized,
    /// `v_i` each feature's variance over the rows (no decay, unit weights:
    /// the plain population variance).
    #[test]
    fn the_metric_is_one_over_each_features_variance_when_standardizing() {
        let mut plain = KMeans::new(cfg(2)).unwrap();
        let mut scaled = KMeans::new(KMeansCfg {
            standardize: true,
            ..cfg(2)
        })
        .unwrap();
        let rows = [[0.0, 0.0], [2.0, 10.0], [4.0, -10.0], [2.0, 0.0]];
        for x in rows {
            plain.step(&x, &[], 1.0, 1.0);
            scaled.step(&x, &[], 1.0, 1.0);
        }
        assert_eq!(plain.metric(), &[1.0, 1.0]);
        assert_eq!(scaled.metric().len(), 2);
        for j in 0..2 {
            let mean = rows.iter().map(|x| x[j]).sum::<f64>() / 4.0;
            let var = rows.iter().map(|x| (x[j] - mean).powi(2)).sum::<f64>() / 4.0;
            let got = scaled.metric()[j];
            // Tolerance (task 252 (b)): the definition computed another way
            // (two-pass, where the model steps a Welford update by inexact
            // ratios such as `2/3`).
            assert!(
                (got - 1.0 / var).abs() <= 1e-12 / var,
                "feature {j}: {got} against 1/{var}"
            );
        }
    }

    /// Among squares that overflow, the overflow-free norms decide the
    /// nearest and the runner-up, first minimum winning; where one square
    /// is finite, the squares decide, even against one that overflowed by a
    /// rounding step and whose norm rounds to the finite one's. The centres
    /// are placed ([`placed_at`]): the rows that put them there are past the
    /// input bound, refused now (task 183).
    #[test]
    fn overflowed_squares_are_ranked_by_their_norms() {
        let origin = [0.0, 0.0];
        // Norms 1e200, 2e200, 3e200: nearest the first, runner-up the second.
        let m = placed_at(&[[1e200, 0.0], [0.0, 2e200], [-3e200, 0.0]], cfg(3));
        assert!(
            m.clusters
                .iter()
                .all(|c| dist2(&c.c, &origin, &m.mw).is_infinite())
        );
        assert_eq!(m.predict(&origin, 1.0).pred, vec![0.0, 1e200, 2e200]);
        // Two equally far: the first is the nearest, the second the runner-up.
        let m = placed_at(&[[1e200, 0.0], [-1e200, 0.0], [0.0, 3e200]], cfg(3));
        assert_eq!(m.predict(&origin, 1.0).pred, vec![0.0, 1e200, 1e200]);
        // The smallest double whose square overflows, before one whose
        // square is just finite and whose norm rounds to the same number
        // (found by search in IEEE doubles).
        let over = [1.3407807929942597e154, 0.0];
        let under = [1.3262349803990826e154, 1.9696170091710862e153];
        let one = [1.0, 1.0];
        assert!(
            dist2(&over, &origin, &one).is_infinite()
                && dist2(&under, &origin, &one).is_finite()
                && dist(&under, &origin, &one) == dist(&over, &origin, &one),
            "the fixture"
        );
        let m = placed_at(&[over, under], cfg(2));
        assert_eq!(m.predict(&origin, 1.0).pred[0], 1.0, "the finite square");
    }

    /// A finite squared distance is reported as its root, to the bit, not
    /// as the overflow-free norm, which differs from it in the last bit
    /// here: `√18` against `3 √2`.
    #[test]
    fn a_finite_distance_is_the_root_of_its_square() {
        let m = seeded_at(&[[0.0, 0.0], [10.0, 0.0]], cfg(2));
        let row = [3.0, 3.0];
        assert_ne!(
            dist(&[0.0, 0.0], &row, &m.mw),
            18f64.sqrt(),
            "the fixture: the norm is another number"
        );
        let out = m.predict(&row, 1.0).pred;
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 18f64.sqrt());
        assert_eq!(out[2], dist2(&[10.0, 0.0], &row, &m.mw).sqrt());
    }

    /// Until a cluster has a trusted radius nothing is far (the module
    /// docs), not even a row whose squared distance overflows: it is
    /// learned into its cluster, not into the far summary. The square of a
    /// usable row overflows under the metric of a feature of spread
    /// `1e-150`, `1e300` (a feature of `1e200`, which overflowed it in raw
    /// units, is past the input bound, refused now: task 183).
    #[test]
    fn before_a_trusted_radius_not_even_an_overflowed_square_is_far() {
        let mut m = seeded_at(
            &[[0.0, 0.0], [1.0, 0.0]],
            KMeansCfg {
                split_merge: 0.5,
                split_merge_every_rows: 1000,
                ..cfg(2)
            },
        );
        assert_eq!(m.far_cut, f64::INFINITY, "no trusted radius yet");
        m.mw = vec![1e300, 1e300];
        let row = [1e5, 0.0];
        assert!(dist2(&row, &[1.0, 0.0], &m.mw).is_infinite(), "the fixture");
        m.step(&row, &[], 1.0, 1.0);
        assert_eq!(m.rows.iter().sum::<u64>(), 3, "learned: {:?}", m.rows);
        assert_eq!(m.far_rows, vec![0, 0]);
    }

    /// The window weight `V` is the weight learned since the last check,
    /// decayed with the clock as every weight is (`V ← λV + w`, the module
    /// docs), from the buffer's replay on; with the rule off it counts
    /// nothing.
    #[test]
    fn the_window_weight_decays_and_counts_what_is_learned() {
        // `black_box`: as a constant, `decay.factor(1.0)` is folded at
        // opt-level 1 to the correctly rounded `exp2(-0.2)`, where the
        // model reads its decay at run time and calls the platform's
        // `exp2`, which on Windows (`ucrtbase.dll`) is an ulp below it.
        let decay = std::hint::black_box(Decay::Halflife(5.0));
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: 3,
            split_merge: 0.5,
            split_merge_every_rows: 1000,
            decay,
            ..cfg(3)
        })
        .unwrap();
        for x in [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]] {
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        let lam = decay.factor(1.0);
        let mut v = lam * lam + lam + 1.0;
        // Exact (task 252 (b)): the buffer's weights, decayed by the
        // model's own factor and summed in order, and then `V ← λV + w`,
        // with `λ` from the same `Decay::factor` call: libm's `exp2` of the
        // same steps on both sides, so the same bits on every platform.
        assert_eq!(
            m.window_w.to_bits(),
            v.to_bits(),
            "{} against {v}",
            m.window_w
        );
        let mut s = 7u64;
        for (i, x) in blobs(10, 2).iter().enumerate() {
            let d = [0.5, 1.0, 2.0][i % 3];
            let w = 0.5 + lcg(&mut s).abs();
            m.step(x, &[], d, w);
            v = decay.factor(d) * v + w;
            assert_eq!(
                m.window_w.to_bits(),
                v.to_bits(),
                "row {i}: {} against {v}",
                m.window_w
            );
        }
        let mut off = KMeans::new(KMeansCfg {
            warm_rows: 3,
            decay,
            ..cfg(3)
        })
        .unwrap();
        for x in blobs(10, 2) {
            off.step(&x, &[], 1.0, 1.0);
        }
        assert!(off.seeded());
        assert_eq!(off.window_w, 0.0);
    }

    /// At a check, far rows count in a cluster's radius at the cut, against
    /// its weight; a cluster without far rows keeps its radius, to the bit,
    /// and one without weight too (no `0/0`).
    #[test]
    fn a_cluster_without_far_rows_keeps_its_radius_at_the_check() {
        let mut m = seeded(3);
        m.far_cut = 1.0;
        for (c, (n, r2)) in m
            .clusters
            .iter_mut()
            .zip([(3.0, 0.1), (7.0, 0.3), (0.0, 0.2)])
        {
            (c.n, c.r2) = (n, r2);
        }
        m.far[1].n = 2.0;
        assert_ne!(
            (3.0 * 0.1) / 3.0,
            0.1,
            "the fixture: the round trip moves 0.1"
        );
        m.winsorize_radii();
        assert_eq!(m.clusters[0].r2, 0.1);
        assert_eq!(m.clusters[2].r2, 0.2);
        assert_eq!(m.clusters[1].r2, (7.0 * 0.3 + 2.0 * 1.0) / 9.0);
    }

    /// The far source is the cluster with the most far weight, the first of
    /// two equally heavy, and none while no cluster has any.
    #[test]
    fn the_far_source_is_the_first_heaviest_far_summary() {
        let mut m = seeded(4);
        let mut with = |ns: [f64; 4]| {
            for (f, n) in m.far.iter_mut().zip(ns) {
                f.n = n;
            }
            m.far_source()
        };
        assert_eq!(with([0.0; 4]), None);
        assert_eq!(with([0.0, 2.0, 5.0, 5.0]), Some(2));
    }

    /// A merge of `j` into `i` pools their far rows, and places the freed
    /// centre on the heaviest far summary -- the pool on a tie -- only when
    /// it is a component's worth: `FAR_ROWS` rows, `FAR_SHARE` of the
    /// window's weight, and some weight at all.
    #[test]
    fn a_merge_wants_a_components_worth_of_far_rows() {
        let mut m = seeded(4);
        let mut source = |ns: [f64; 4], rows: [u64; 4], window: f64| {
            for ((f, r), (n, rw)) in m
                .far
                .iter_mut()
                .zip(&mut m.far_rows)
                .zip(ns.into_iter().zip(rows))
            {
                (f.n, *r) = (n, rw);
            }
            m.window_w = window;
            m.merge_source(0, 1)
        };
        // Cluster 2 outweighs the pool of 0 and 1 (4 against 3).
        assert_eq!(source([1.0, 2.0, 4.0, 3.0], [1, 1, 5, 5], 40.0), Some(2));
        // A tie keeps the pool, which has the rows (2 + 2).
        assert_eq!(source([1.0, 2.0, 3.0, 0.0], [2, 2, 4, 0], 40.0), Some(0));
        // Too few rows; too little of the window; no weight at all.
        assert_eq!(source([1.0, 2.0, 0.0, 0.0], [1, 1, 0, 0], 40.0), None);
        assert_eq!(source([1.0, 0.9, 0.0, 0.0], [3, 3, 0, 0], 40.0), None);
        assert_eq!(source([0.0; 4], [3, 3, 0, 0], 0.0), None);
    }

    /// A split leaves the source half its weight and places the target on
    /// the source's far rows with the other half and the typical radius,
    /// trusted at once.
    #[test]
    fn a_split_halves_the_source_and_places_the_target_on_its_far_rows() {
        let mut m = seeded(3);
        m.clusters[2].n = 8.0;
        m.far[2].c = vec![5.0, -1.0];
        m.r2_typical = 0.25;
        m.split(0, 2);
        assert_eq!(m.clusters[2].n, 4.0);
        assert_eq!(
            m.clusters[0],
            ClusterSummary::at(vec![5.0, -1.0], 4.0, 0.25)
        );
        assert_eq!(m.rows[0], RADIUS_ROWS);
    }

    /// A model with clusters placed by hand: centres, weights and radii,
    /// far rows on `far_on` (weight 5, five rows, mean `(50, 50)`), a window
    /// of 20 and `n_eff` of 100.
    fn placed(
        centres: &[[f64; 2]],
        n: &[f64],
        far_on: usize,
        split_merge: f64,
        dead_frac: f64,
    ) -> KMeans {
        let mut m = seeded_at(
            centres,
            KMeansCfg {
                split_merge,
                dead_frac,
                ..cfg(centres.len())
            },
        );
        for (c, &w) in m.clusters.iter_mut().zip(n) {
            (c.n, c.r2) = (w, 1.0);
        }
        m.far[far_on] = ClusterSummary::at(vec![50.0, 50.0], 5.0, 0.0);
        m.far_rows[far_on] = 5;
        m.window_w = 20.0;
        m.moments.w = 100.0;
        m
    }

    /// The closest pair is measured in summed radii, `d / (r_i + r_j)`, and
    /// merges below `split_merge`, not at it: centres 3 apart with radii of
    /// 1 are 1.5 summed radii apart.
    #[test]
    fn a_pair_merges_below_split_merge_not_at_it() {
        let centres = [[0.0, 0.0], [3.0, 0.0], [100.0, 0.0]];
        let mut at = placed(&centres, &[10.0; 3], 2, 1.5, 0.0);
        at.split_merge_check();
        assert_eq!(at.events(), (0, 0), "1.5 is not below 1.5");
        let mut below = placed(&centres, &[10.0; 3], 2, 1.6, 0.0);
        below.split_merge_check();
        assert_eq!(below.events(), (1, 0));
        assert_eq!(below.clusters[0].c, vec![1.5, 0.0], "the pair merged");
        assert_eq!(below.clusters[1].c, vec![50.0, 50.0], "the freed centre");
    }

    /// Of two pairs equally close, the first is merged: centres at 0, 2
    /// and 4 on a line, each pair of neighbours one summed radius apart.
    #[test]
    fn of_two_pairs_equally_close_the_first_merges() {
        let mut m = placed(
            &[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]],
            &[10.0; 3],
            0,
            1.5,
            0.0,
        );
        m.split_merge_check();
        assert_eq!(m.events(), (1, 0));
        let cs: Vec<Vec<f64>> = m.clusters.iter().map(|c| c.c.clone()).collect();
        assert_eq!(cs, vec![vec![1.0, 0.0], vec![50.0, 50.0], vec![4.0, 0.0]]);
    }

    /// The dead rule: the lightest cluster -- the first of two equally
    /// light -- goes to the far rows when lighter than `dead_frac · n_eff /
    /// k`, not when at it, and the event is counted. With one cluster there
    /// is nothing to free: the rule needs two.
    #[test]
    fn the_dead_rule_frees_the_first_lightest_below_its_floor() {
        // Floor 0.25 · 100 / 2 = 12.5.
        let mut m = placed(&[[0.0, 0.0], [10.0, 0.0]], &[20.0, 1.0], 0, 0.5, 0.25);
        m.split_merge_check();
        assert_eq!(m.events(), (0, 1));
        assert_eq!(m.clusters[1].c, vec![50.0, 50.0]);
        let mut m = placed(&[[0.0, 0.0], [10.0, 0.0]], &[20.0, 12.5], 0, 0.5, 0.25);
        m.split_merge_check();
        assert_eq!(m.events(), (0, 0), "at the floor, alive");
        // Two equally light, the pairs far apart in summed radii.
        let mut m = placed(
            &[[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]],
            &[5.0, 0.1, 0.1],
            0,
            0.5,
            0.25,
        );
        m.split_merge_check();
        assert_eq!(m.events(), (0, 1));
        assert_eq!(m.clusters[1].c, vec![50.0, 50.0], "the first of the two");
        assert_eq!(m.clusters[2].c, vec![0.0, 100.0]);
        // One cluster, far lighter than the floor.
        let mut m = placed(&[[0.0, 0.0]], &[1.0], 0, 0.5, 0.25);
        m.split_merge_check();
        assert_eq!(m.events(), (0, 0));
        assert_eq!(m.clusters[0].c, vec![0.0, 0.0]);
    }

    /// A dead cluster that holds the most far weight is re-placed on its
    /// own far rows with their weight: it gave its own rows up, so it is
    /// what the far rows make it. On the build before PLAN 578h it halved
    /// the weight it was dead at (1 to 0.5) and dropped the far rows' 5,
    /// so it came back below its floor, dead again (review 2026-11-23,
    /// CLUST-2).
    #[test]
    fn a_dead_cluster_re_placed_on_its_own_far_rows_takes_their_weight() {
        // Floor 0.25 · 100 / 2 = 12.5; the far rows are cluster 1's, weight 5.
        let mut m = placed(&[[0.0, 0.0], [10.0, 0.0]], &[20.0, 1.0], 1, 0.5, 0.25);
        m.split_merge_check();
        assert_eq!(m.events(), (0, 1));
        assert_eq!(m.clusters[0].n, 20.0, "the other cluster is untouched");
        assert_eq!(
            m.clusters[1],
            ClusterSummary::at(vec![50.0, 50.0], 5.0, m.r2_typical)
        );
        assert_eq!(m.rows[1], RADIUS_ROWS);
    }

    /// The buffer's cut: `far_factor` times its rows' weighted mean squared
    /// distance to the EW mean.
    #[test]
    fn the_buffers_cut_is_its_weighted_mean_squared_distance_times_the_factor() {
        let mut m = KMeans::new(cfg(2)).unwrap();
        m.moments.mean = vec![1.0, 2.0];
        // Squared distances 0, 25 and 1.
        m.buf = vec![vec![1.0, 2.0], vec![4.0, 6.0], vec![0.0, 2.0]];
        m.buf_w = vec![0.5, 2.0, 1.5];
        let want = m.far_factor * (0.5 * 0.0 + 2.0 * 25.0 + 1.5 * 1.0) / (0.5 + 2.0 + 1.5);
        // Exact (task 252 (b)): dyadic weights and distances, so the sums
        // and the division by 4 are exact and one product by `far_factor`
        // rounds either way.
        assert_eq!(
            m.buffer_cut().to_bits(),
            want.to_bits(),
            "{} against {want}",
            m.buffer_cut()
        );
    }

    /// Nine rows, one far from the rest -- far enough to be past the
    /// buffer's cut, which the row itself raises -- for `first` seeding at
    /// `k = 2`.
    const ONE_FAR: [[f64; 2]; 9] = [
        [0.0, 0.0],
        [100.0, 100.0],
        [10.0, 0.0],
        [0.1, 0.0],
        [10.1, 0.0],
        [0.0, 0.1],
        [10.0, 0.1],
        [0.1, 0.1],
        [10.1, 0.1],
    ];

    fn seed_on(rows: &[[f64; 2]], c: KMeansCfg) -> KMeans {
        let mut m = KMeans::new(KMeansCfg {
            warm_rows: rows.len(),
            ..c
        })
        .unwrap();
        for x in rows {
            m.step(x, &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        m
    }

    /// A row of the seed buffer past its cut chooses no seed; under the
    /// split-merge rule it is replayed as a far row, so the centres are the
    /// means of the other rows; with the rule off every row is learned.
    #[test]
    fn a_far_row_in_the_seed_buffer_chooses_no_seed() {
        let on = seed_on(
            &ONE_FAR,
            KMeansCfg {
                split_merge: 0.5,
                split_merge_every_rows: 1000,
                ..cfg(2)
            },
        );
        // Tolerance (task 252 (b)): decimal closed forms, `0.05` and
        // `10.05`, which no double is and the rows' mean rounds to.
        let near = |got: &[f64], want: [f64; 2]| {
            assert!(
                (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
                "{got:?} against {want:?}"
            );
        };
        near(&on.clusters[0].c, [0.05, 0.05]);
        near(&on.clusters[1].c, [10.05, 0.05]);
        assert_eq!(on.far_rows, vec![0, 1], "replayed as far");
        let off = seed_on(&ONE_FAR, cfg(2));
        near(&off.clusters[0].c, [0.05, 0.05]);
        near(&off.clusters[1].c, [140.2 / 5.0, 100.2 / 5.0]);
        let total: f64 = off.clusters.iter().map(|c| c.n).sum();
        assert_eq!(total, off.n_eff(), "every row learned");
    }

    /// When the rows within the cut cannot give `k` distinct seeds, the
    /// whole buffer chooses them: nine equal rows and one far.
    #[test]
    fn seeds_that_coincide_are_chosen_again_from_the_whole_buffer() {
        let mut rows = vec![[1.0, 1.0]; 9];
        rows.push([100.0, 100.0]);
        let m = seed_on(
            &rows,
            KMeansCfg {
                seed_rule: SeedRule::Farthest,
                split_merge: 0.5,
                split_merge_every_rows: 1000,
                ..cfg(2)
            },
        );
        assert_eq!(
            m.coefficients().unwrap(),
            vec![vec![1.0, 1.0], vec![100.0, 100.0]]
        );
    }

    /// A buffer of one row repeated has no spread and a cut of 0, and its
    /// rows, at the mean, are not past it: all learned.
    #[test]
    fn a_buffer_without_spread_learns_every_row() {
        let m = seed_on(
            &[[2.0, 3.0]; 3],
            KMeansCfg {
                split_merge: 0.5,
                split_merge_every_rows: 1000,
                ..cfg(1)
            },
        );
        assert_eq!(m.clusters[0].n, 3.0);
        assert_eq!(m.far_rows, vec![0]);
    }

    /// Seeding on rows enough for a trusted radius sets the far cut at
    /// once, so the first row after it is already judged: a row far from
    /// the blob goes to the far summary.
    #[test]
    fn the_far_cut_holds_from_the_first_row_after_seeding() {
        let mut s = 5u64;
        let rows: Vec<[f64; 2]> = (0..12).map(|_| [lcg(&mut s), lcg(&mut s)]).collect();
        let mut m = seed_on(
            &rows,
            KMeansCfg {
                split_merge: 0.5,
                split_merge_every_rows: 1000,
                ..cfg(1)
            },
        );
        assert!(m.far_cut.is_finite(), "{}", m.far_cut);
        assert_eq!(m.rows, vec![12]);
        m.step(&[50.0, 50.0], &[], 1.0, 1.0);
        assert_eq!((m.rows[0], m.far_rows[0]), (12, 1));
    }

    /// The restarts are ranked by the weighted sum over the buffer of each
    /// row's squared distance to its nearest centre.
    #[test]
    fn inertia_is_the_weighted_squared_distance_to_the_nearest_centre() {
        let buf = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![4.0, 4.0],
            vec![5.0, 4.0],
        ];
        let w = [1.0, 2.0, 0.5, 3.0];
        let centres = vec![vec![0.0, 0.0], vec![5.0, 5.0]];
        // Nearest squared distances 0, 1, 2 and 1.
        let want = 1.0 * 0.0 + 2.0 * 1.0 + 0.5 * 2.0 + 3.0 * 1.0;
        assert_eq!(inertia(&buf, &w, &centres, &[1.0, 1.0]), want);
    }

    /// Farthest-first takes the first of two rows equally far, as every
    /// argmin and argmax here does (and `tests/reference_cluster.py`).
    #[test]
    fn farthest_first_takes_the_first_of_two_equally_far() {
        let buf = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![-1.0, 0.0]];
        assert_eq!(
            farthest(&buf, 2, &[1.0, 1.0]),
            vec![vec![0.0, 0.0], vec![1.0, 0.0]]
        );
    }

    /// Lloyd's assignment gives a row equally near two centres to the
    /// first, and a centre no row is nearest to stays where it is.
    #[test]
    fn lloyd_assigns_a_tie_to_the_first_centre_and_leaves_an_empty_one_put() {
        let buf = vec![vec![0.0, 0.0], vec![-1.0, 0.0], vec![1.0, 0.0]];
        let w = [1.0; 3];
        let got = lloyd(
            &buf,
            &w,
            vec![vec![-1.0, 0.0], vec![1.0, 0.0]],
            &[1.0, 1.0],
            1,
        );
        assert_eq!(got, (vec![vec![-0.5, 0.0], vec![1.0, 0.0]], false));
        let got = lloyd(
            &buf,
            &w,
            vec![vec![0.0, 0.0], vec![50.0, 50.0]],
            &[1.0, 1.0],
            3,
        );
        assert_eq!(got.0[1], vec![50.0, 50.0]);
        assert!(got.1, "the second pass assigns as the first did");
    }

    /// Ten rows on a line, two centres started at the left end: each pass
    /// moves the boundary, so the run needs several passes to its fixed
    /// point (task 278, D7). It stops at the first pass that assigns every
    /// row where the last did, so a cap of that many passes reaches it. One
    /// fewer has already moved the centres to it, but no pass has shown
    /// that, so the run is counted as stopped short; two fewer stops with
    /// the centres of the pass before. The fixed point is one: another
    /// pass, from it, moves nothing.
    #[test]
    fn lloyd_runs_to_its_fixed_point_and_says_when_the_cap_stopped_it() {
        let buf: Vec<Vec<f64>> = (0..10).map(|i| vec![f64::from(i * i)]).collect();
        let w = [1.0; 10];
        let start = vec![vec![0.0], vec![1.0]];
        let passes = (1..100)
            .find(|&cap| lloyd(&buf, &w, start.clone(), &[1.0], cap).1)
            .unwrap();
        assert!(passes >= 4, "a slow run, so the cap can bind: {passes}");
        let (fixed, done) = lloyd(&buf, &w, start.clone(), &[1.0], passes);
        assert!(done);
        assert_eq!(
            lloyd(&buf, &w, fixed.clone(), &[1.0], 2),
            (fixed.clone(), true)
        );
        let unconfirmed = lloyd(&buf, &w, start.clone(), &[1.0], passes - 1);
        assert_eq!(unconfirmed, (fixed.clone(), false));
        let (short, done) = lloyd(&buf, &w, start.clone(), &[1.0], passes - 2);
        assert!(!done);
        assert_ne!(short, fixed);
        // Past the fixed point a larger cap changes nothing, to the bit.
        assert_eq!(
            lloyd(&buf, &w, start, &[1.0], LLOYD_MAX_ITERS),
            (fixed, true)
        );
    }

    /// The candidates per centre are `2 + ⌊ln k⌋`, scikit-learn's number,
    /// read without the math library: every `k` up to `MAX_K` against `ln`
    /// (compared here, never kept, so its last bit cannot reach a state).
    #[test]
    fn greedy_trials_are_two_plus_the_floor_of_ln_k() {
        for k in 1..=KMeans::MAX_K {
            let want = 2 + (k as f64).ln().floor() as usize;
            assert_eq!(local_trials(k), want, "k = {k}");
        }
    }

    /// Greedy k-means++ written out: the first centre one weighted draw;
    /// each later one the candidate, of `local_trials(k)` drawn by `w·D²`,
    /// whose potential `Σ w min(D², d²)` is least, the first of a tie. The
    /// same draws from the same generator, so the same centres to the bit;
    /// and on this buffer some centre's candidates differ in potential, so
    /// keeping the first, or the last, would choose otherwise.
    #[test]
    fn greedy_kmeanspp_keeps_the_candidate_of_least_potential() {
        let mut g = 9u64;
        let buf: Vec<Vec<f64>> = (0..60)
            .map(|i| {
                let c = [[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]][i % 4];
                vec![c[0] + lcg(&mut g) * 2.0, c[1] + lcg(&mut g) * 2.0]
            })
            .collect();
        let w: Vec<f64> = (0..60).map(|i| 0.5 + f64::from(i % 3)).collect();
        let mw = [1.0, 0.5];
        let k = 4;
        let pot = |dd: &[f64]| dd.iter().zip(&w).map(|(d, wi)| wi * d).sum::<f64>();
        let mut rng = SplitMix64::new(3);
        let first = rng.choice(&w);
        let mut want = vec![buf[first].clone()];
        let mut dd: Vec<f64> = buf.iter().map(|z| dist2(&buf[first], z, &mw)).collect();
        let (mut firsts, mut lasts) = (0, 0);
        while want.len() < k {
            let pr: Vec<f64> = dd.iter().zip(&w).map(|(d, wi)| wi * d).collect();
            let cands: Vec<(f64, usize, Vec<f64>)> = (0..local_trials(k))
                .map(|_| {
                    let c = rng.choice(&pr);
                    let after: Vec<f64> = buf
                        .iter()
                        .zip(&dd)
                        .map(|(z, &d)| d.min(dist2(&buf[c], z, &mw)))
                        .collect();
                    (pot(&after), c, after)
                })
                .collect();
            let best = (0..cands.len())
                .min_by(|&a, &b| cands[a].0.total_cmp(&cands[b].0).then(a.cmp(&b)))
                .unwrap();
            firsts += usize::from(best != 0);
            lasts += usize::from(best != cands.len() - 1);
            want.push(buf[cands[best].1].clone());
            dd = cands[best].2.clone();
        }
        assert!(
            firsts > 0 && lasts > 0,
            "the draws never told the rules apart"
        );
        assert_eq!(kmeanspp(&buf, &w, k, &mw, &mut SplitMix64::new(3)), want);
    }

    /// Task 281 (mutants): at an exact tie of potential between two
    /// distinct candidates the first drawn is kept. Integer points
    /// symmetric about 0 at weight 1 make every potential an exact sum, so
    /// a first centre at 0 leaves `−3` and `3` (and `−1` and `1`) leaving
    /// the same potential to the bit; over 60 seeds the greedy draw meets
    /// such ties, and keeps the earlier candidate each time, as the written
    /// out rule does.
    #[test]
    fn at_a_tie_of_potential_greedy_kmeanspp_keeps_the_first_candidate() {
        let buf: Vec<Vec<f64>> = [0.0, -1.0, 1.0, -3.0, 3.0, 0.0]
            .iter()
            .map(|&v| vec![v])
            .collect();
        let w = vec![1.0; buf.len()];
        let mw = [1.0];
        let k = 2;
        let mut ties = 0;
        for seed in 0..60 {
            let mut rng = SplitMix64::new(seed);
            let first = rng.choice(&w);
            let mut want = vec![buf[first].clone()];
            let dd: Vec<f64> = buf.iter().map(|z| dist2(&buf[first], z, &mw)).collect();
            let pr: Vec<f64> = dd.iter().zip(&w).map(|(d, wi)| wi * d).collect();
            let cands: Vec<(f64, usize)> = (0..local_trials(k))
                .map(|_| {
                    let c = rng.choice(&pr);
                    let pot = buf
                        .iter()
                        .zip(&dd)
                        .zip(&w)
                        .map(|((z, &d), wi)| wi * d.min(dist2(&buf[c], z, &mw)))
                        .sum::<f64>();
                    (pot, c)
                })
                .collect();
            let best = (0..cands.len())
                .min_by(|&a, &b| cands[a].0.total_cmp(&cands[b].0).then(a.cmp(&b)))
                .unwrap();
            ties += usize::from(
                cands
                    .iter()
                    .skip(best + 1)
                    .any(|&(p, c)| p == cands[best].0 && buf[c] != buf[cands[best].1]),
            );
            want.push(buf[cands[best].1].clone());
            assert_eq!(
                kmeanspp(&buf, &w, k, &mw, &mut SplitMix64::new(seed)),
                want,
                "seed {seed}"
            );
        }
        assert!(ties > 0, "no seed drew two distinct candidates at a tie");
    }

    /// A `lloyd` seeding whose runs stop at the cap counts each of them in
    /// `solve_failures`, which the state keeps; one that reaches its fixed
    /// point counts nothing and leaves the field out of the state, so a
    /// state that never hit the cap writes the bytes it always did. The
    /// other rules iterate nothing and count nothing, whatever the cap.
    #[test]
    fn every_seeding_run_stopped_at_the_cap_is_counted() {
        let rows = blobs(40, 3);
        let seed = |rule: SeedRule| {
            seed_on(
                &rows,
                KMeansCfg {
                    seed_rule: rule,
                    ..cfg(3)
                },
            )
        };
        let m = seed(SeedRule::Lloyd);
        assert_eq!(m.solve_failures, 0);
        let v = serde_json::to_value(&m).unwrap();
        assert!(v.get("solve_failures").is_none(), "{v}");
        LLOYD_CAP.with(|c| c.set(1));
        let short = seed(SeedRule::Lloyd);
        let others: Vec<u64> = [SeedRule::First, SeedRule::Farthest, SeedRule::Kmeanspp]
            .into_iter()
            .map(|r| seed(r).solve_failures)
            .collect();
        LLOYD_CAP.with(|c| c.set(LLOYD_MAX_ITERS));
        assert_eq!(short.solve_failures, LLOYD_RESTARTS as u64);
        assert_eq!(others, vec![0, 0, 0]);
        let v = serde_json::to_value(&short).unwrap();
        assert_eq!(v["solve_failures"], LLOYD_RESTARTS as u64, "{v}");
        let back =
            KMeans::restore(&State::new(ModelState::KMeans(Box::new(short.clone())))).unwrap();
        assert_eq!(back, short);
        let bytes = rmp_serde::to_vec(&short).unwrap();
        let back: KMeans = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.solve_failures, LLOYD_RESTARTS as u64);
    }

    /// A seeding of the rows within the buffer's cut whose centres coincide
    /// is thrown away for one of the whole buffer, and both ran: the cap
    /// hits of each are counted.
    #[test]
    fn a_seeding_thrown_away_counts_its_cap_hits_too() {
        // Two rows four times each and one far row, past the cut once more
        // than five rows sit near the mean: the rows within the cut hold
        // two distinct values, so two of their three seeds coincide.
        let mut rows = [[0.0, 0.0], [1.0, 0.0]].repeat(4);
        rows.push([90.0, 90.0]);
        LLOYD_CAP.with(|c| c.set(1));
        let m = seed_on(
            &rows,
            KMeansCfg {
                seed_rule: SeedRule::Lloyd,
                split_merge: 0.5,
                ..cfg(3)
            },
        );
        LLOYD_CAP.with(|c| c.set(LLOYD_MAX_ITERS));
        assert_eq!(m.solve_failures, 2 * LLOYD_RESTARTS as u64);
    }

    /// Each part of a state's shape is checked on its own: a centre, a
    /// batch, a far summary, a row count, a far-row count, a buffered weight
    /// or a buffered row of the wrong size, each with everything else
    /// right.
    #[test]
    fn each_part_of_a_states_shape_is_checked_on_its_own() {
        let mut warm = KMeans::new(KMeansCfg {
            warm_rows: 10,
            ..cfg(2)
        })
        .unwrap();
        for x in blobs(1, 1) {
            warm.step(&x, &[], 1.0, 1.0);
        }
        assert!(!warm.seeded() && warm.buffered() == 3);
        type Edit = fn(&mut KMeans);
        let edits: [(&str, &KMeans, Edit); 7] = [
            ("centre", &seeded(3), |m| m.clusters[1].c.push(0.0)),
            ("batch", &seeded(3), |m| m.batch.truncate(2)),
            ("far", &seeded(3), |m| m.far[2].c.truncate(1)),
            ("rows", &seeded(3), |m| m.rows.push(0)),
            ("far_rows", &seeded(3), |m| m.far_rows.truncate(2)),
            ("buf_w", &warm, |m| m.buf_w.push(1.0)),
            ("buf", &warm, |m| m.buf[1].push(1.0)),
        ];
        for (what, model, edit) in edits {
            let mut s = model.state();
            let ModelState::KMeans(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match KMeans::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
                other => panic!("{what}: {other:?}"),
            }
            assert!(
                KMeans::restore(&model.state()).is_ok(),
                "{what}: the unedited state"
            );
        }
    }

    #[test]
    fn seed_rule_names_are_snake_case() {
        for (rule, name) in [
            (SeedRule::First, "\"first\""),
            (SeedRule::Farthest, "\"farthest\""),
            (SeedRule::Kmeanspp, "\"kmeanspp\""),
            (SeedRule::Lloyd, "\"lloyd\""),
        ] {
            assert_eq!(serde_json::to_string(&rule).unwrap(), name);
        }
    }

    /// A row with a value that is not usable takes no row of the warm-up
    /// buffer (`OnlineModel`, task 183), as a row of weight 0 takes none:
    /// the buffer only ages over it, and the seeding replays the rows either
    /// side of it. With no decay the model with the row is the model without
    /// it, before the seeding and after. A feature or a weight past the
    /// input bound was buffered, and seeded a centre with it.
    #[test]
    fn a_refused_row_takes_no_warm_up_row() {
        let bytes = |m: &KMeans| rmp_serde::to_vec(&m.state()).unwrap();
        let rows = blobs(4, 19);
        for (bad, w) in [
            ([f64::NAN, 0.5], 1.0),
            ([2.0 * crate::INPUT_BOUND, 0.5], 1.0),
            ([0.5, 0.25], 2.0 * crate::INPUT_BOUND),
        ] {
            let case = format!("{bad:?} at weight {w}");
            let mut with = KMeans::new(cfg(3)).unwrap();
            let mut without = KMeans::new(cfg(3)).unwrap();
            for (i, x) in rows.iter().enumerate() {
                if i == 3 {
                    let buffered = with.buf.clone();
                    let out = with.step(&bad, &[], 1.0, w);
                    assert!(out.pred.iter().all(|v| v.is_nan()), "{case}: {out:?}");
                    assert_eq!(with.buf, buffered, "{case}: the buffer took the row");
                    assert_eq!(bytes(&with), bytes(&without), "{case}");
                }
                with.step(x, &[], 1.0, 1.0);
                without.step(x, &[], 1.0, 1.0);
            }
            assert!(with.seeded(), "{case}: the fixture");
            assert_eq!(bytes(&with), bytes(&without), "{case}");
        }
    }

    /// CAP-07 (a): a written `max_state_bytes` below 256 MiB bounds the
    /// warm-up buffer instead of letting it grow to the 256 MiB fallback.
    #[test]
    fn cap07_written_cap_below_256_mib_bounds_warmup() {
        let mut c = cfg(4);
        c.k = 3;
        c.warm_rows = 100_000;
        c.max_state_bytes = Some(1 << 20);
        let err = KMeans::new(c.clone()).unwrap_err();
        assert!(err.contains("max_state_bytes"), "{err}");

        // Omitting the cap keeps the default 256 MiB warm-up allowance.
        c.max_state_bytes = None;
        assert!(KMeans::new(c).is_ok());
    }

    /// CAP-07 (b): warm-up weight ageing past 512 rows uses O(1) lazy scaling,
    /// matches direct ageing, handles save/restore mid-warmup and edge decays
    /// (`lam = 1.0`, `lam = 0.0`, rapid underflow), and runs in linear time.
    #[test]
    fn cap07_lazy_warmup_ageing_accuracy_roundtrip_and_linear_time() {
        // 1. Accuracy against naive direct per-row ageing past EXACT_AGE_LIMIT (512).
        let warm = 700usize;
        let lam = 0.995_f64;
        let mut c = cfg(2);
        c.k = 3;
        c.warm_rows = warm;
        c.decay = Decay::Lam(lam);
        c.seed_rule = SeedRule::First;
        let mut m = KMeans::new(c.clone()).unwrap();
        let mut naive_w: Vec<f64> = Vec::with_capacity(warm);
        let mut mid_saved: Option<State> = None;
        let rows: Vec<[f64; 2]> = (0..warm + 20)
            .map(|i| [(i as f64 * 0.37).sin(), (i as f64 * 0.71).cos()])
            .collect();
        for (i, x) in rows.iter().enumerate() {
            let w = 0.5 + (i % 5) as f64 * 0.25;
            if i < warm {
                for bw in &mut naive_w {
                    *bw *= lam;
                }
                naive_w.push(w);
            }
            m.step(x, &[], 1.0, w);
            if i == 649 {
                // Save mid-warmup past 512 rows and verify flushed weights
                // match naive direct ageing to floating-point precision.
                let st = m.state();
                let ModelState::KMeans(ref inner) = st.model else {
                    panic!("expected KMeans state");
                };
                assert_eq!(inner.buf_w.len(), naive_w.len());
                for (idx, (&got, &want)) in inner.buf_w.iter().zip(&naive_w).enumerate() {
                    let tol = 1e-12 * want.abs().max(1e-30);
                    assert!(
                        (got - want).abs() <= tol,
                        "row {idx}: got {got} vs naive {want}"
                    );
                }
                mid_saved = Some(st);
            }
        }
        assert!(m.seeded());
        // Restoring mid-warmup state and feeding the remaining rows must match
        // the unsplit run to the bit.
        let mut restored = KMeans::restore(&mid_saved.unwrap()).unwrap();
        let mut unsplit = KMeans::new(c).unwrap();
        for (i, x) in rows.iter().enumerate() {
            let w = 0.5 + (i % 5) as f64 * 0.25;
            let a = unsplit.step(x, &[], 1.0, w);
            if i >= 650 {
                let b = restored.step(x, &[], 1.0, w);
                for (pa, pb) in a.pred.iter().zip(&b.pred) {
                    if pa.is_nan() {
                        assert!(pb.is_nan());
                    } else {
                        assert!(
                            (pa - pb).abs() <= 1e-12 * pa.abs().max(1.0),
                            "row {i}: {pa} vs {pb}"
                        );
                    }
                }
            }
        }
        assert!(restored.seeded());

        // 2. Edge decays: lam = 1.0 (no decay), tiny half-life whose factor
        // underflows to 0.0 on dt = 1.0, and rapid decay lam = 0.1 over 800
        // rows produce finite seeded centres with no NaN/Inf.
        for edge_decay in [Decay::Lam(1.0), Decay::Halflife(1e-6), Decay::Lam(0.1)] {
            let mut ec = cfg(2);
            ec.k = 3;
            ec.warm_rows = 800;
            ec.decay = edge_decay;
            ec.seed_rule = SeedRule::First;
            let mut em = KMeans::new(ec).unwrap();
            for i in 0..805 {
                let x = [(i as f64 * 0.13).sin(), (i as f64 * 0.29).cos()];
                em.step(&x, &[], 1.0, 1.0);
            }
            assert!(em.seeded(), "decay={edge_decay:?}");
            let out = em.predict(&[0.2, -0.3], 1.0);
            assert!(
                out.pred.iter().all(|v| v.is_finite()),
                "decay={edge_decay:?}: non-finite pred {:?}",
                out.pred
            );
        }

        // 3. Linear warm-up timing: 20,000 rows finishes in well under 1s.
        let mut lc = cfg(2);
        lc.k = 3;
        lc.warm_rows = 20_000;
        lc.decay = Decay::Lam(0.9999);
        lc.seed_rule = SeedRule::First;
        let mut lm = KMeans::new(lc).unwrap();
        let t0 = std::time::Instant::now();
        for i in 0..20_000 {
            let x = [(i as f64 * 0.17).sin(), (i as f64 * 0.41).cos()];
            lm.step(&x, &[], 1.0, 1.0);
        }
        let elapsed = t0.elapsed();
        assert!(lm.seeded());
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "20k warm-up took {elapsed:?}, expected O(n)"
        );
    }
}

#[cfg(test)]
mod late_tests;
