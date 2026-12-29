//! What every group of a spec reads alike (PLAN 665): the decays, the
//! output gate's floors, the diagnostics' configuration, the embargo and the
//! exact caps, built once from the spec and held by each of its streams as
//! one shared pointer, where each stream once built and kept its own --
//! about 330 bytes in four allocations and 150 bytes of the stream itself, a
//! group. A spec's [`crate::Bank`] builds it once (`SpecDerived`); a stream
//! built on its own builds its own.

use super::outliers::OutlierCfg;
use super::*;
use std::sync::{Arc, OnceLock};

/// A spec's configuration every one of its streams reads, unchanged for the
/// life of the spec.
#[derive(Debug)]
pub struct StreamShared {
    /// Decay of each model instance, needed to age `resid_var` on the same
    /// clock the model itself uses.
    pub(super) decays: Vec<Decay>,
    /// Warmup threshold per target (ENHANCEMENTS E7).
    pub(super) min_weight: Vec<f64>,
    /// What each instance's diagnostics decay by, from the spec and the
    /// instance's decay alone. Built for every run, it named every combo's
    /// label a run (task 270, G-1).
    pub(super) check_cfgs: Vec<CheckCfg>,
    /// The time a row waits on the elapsed clock before the models learn
    /// from it (E47, docs/PLAN.md task 176); `None` for the ordinary "learn
    /// where it sits".
    pub(super) embargo: Option<Embargo>,
    /// The spec's `gap_cap` and `session_gap` in integer nanoseconds, where
    /// they are durations, for the rows' stamps (docs/PLAN.md task 175).
    pub(super) exact_caps: ExactCaps,
    /// The memory `emit_selected` and `emit_averaged` rank the slots on
    /// (`Spec::selection_decay`); `None` where they rank on `sigma`.
    pub(super) selection_decay: Option<Decay>,
    /// What `outlier_threshold` judges a row by; `None` with the option off.
    pub(super) outliers: Option<OutlierCfg>,
    /// Each instance's `ewridge` configuration, as the first stream built
    /// on this part holds it: a later stream's model whose own is the same
    /// to the bit holds this one in its place ([`Self::share_model_cfgs`]).
    model_cfgs: OnceLock<Vec<Option<Arc<EwRidgeCfg>>>>,
}

impl StreamShared {
    /// Built from `spec` alone.
    pub fn of(spec: &Spec) -> Result<Arc<Self>, String> {
        let decays: Vec<Decay> = spec.decays()?.into_iter().map(|(_, d)| d).collect();
        let check_cfgs = decays.iter().map(|&d| CheckCfg::of(spec, d)).collect();
        Ok(Arc::new(StreamShared {
            min_weight: gate_floors(spec),
            check_cfgs,
            embargo: spec.embargo.as_ref().map(Embargo::of),
            exact_caps: spec.exact_caps(),
            selection_decay: spec
                .ranks_on_score()
                .then(|| spec.selection_decay())
                .flatten(),
            outliers: OutlierCfg::of(spec, &decays),
            decays,
            model_cfgs: OnceLock::new(),
        }))
    }

    /// Point each `ewridge` model of `models` at the configuration every
    /// stream on this part shares, where its own is the same to the bit:
    /// equal, and written to the same bytes, so a sign of zero or a NaN that
    /// `==` cannot see keeps the model its own. The first stream's models
    /// give theirs; a model built or loaded with another (a state file of
    /// an earlier spec) keeps its own.
    pub(super) fn share_model_cfgs(&self, models: &mut [(String, AnyModel)]) {
        let kept = self.model_cfgs.get_or_init(|| {
            models
                .iter()
                .map(|(_, m)| match m {
                    AnyModel::EwRidge(r) => Some(Arc::clone(r.cfg_shared())),
                    _ => None,
                })
                .collect()
        });
        for ((_, m), kept) in models.iter_mut().zip(kept) {
            if let (AnyModel::EwRidge(r), Some(kept)) = (m, kept)
                && !Arc::ptr_eq(r.cfg_shared(), kept)
                && same_bits(r.cfg(), kept)
            {
                r.adopt_cfg(Arc::clone(kept));
            }
        }
    }
}

/// Equal, and written to the same bytes.
fn same_bits(a: &EwRidgeCfg, b: &EwRidgeCfg) -> bool {
    a == b && rmp_serde::to_vec_named(a).ok() == rmp_serde::to_vec_named(b).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> Spec {
        let mut s: Spec = serde_json::from_value(serde_json::json!({
            "name": "m",
            "model": {"type": "ewridge"},
            "targets": ["y"],
            "features": ["x0", "x1"],
            "half_life": [20.0, 200.0],
            "group": "g",
            "emit_breaks": true,
        }))
        .unwrap();
        s.check().unwrap();
        s
    }

    /// Streams built on one spec's shared part hold it, not a copy, and
    /// read what a stream built alone reads.
    #[test]
    fn streams_built_on_a_spec_share_its_configuration() {
        let spec = spec();
        let shared = StreamShared::of(&spec).unwrap();
        let a = Stream::new_shared(&spec, 1, &shared).unwrap();
        let b = Stream::new_shared(&spec, 2, &shared).unwrap();
        assert!(Arc::ptr_eq(&a.shared, &b.shared));
        assert_eq!(Arc::strong_count(&shared), 3);
        let alone = Stream::new_for(&spec, 1).unwrap();
        assert!(!Arc::ptr_eq(&a.shared, &alone.shared));
        assert_eq!(a.shared.decays, alone.shared.decays);
        assert_eq!(a.min_weight(), alone.min_weight());
        assert_eq!(a.shared.embargo, alone.shared.embargo);
        assert_eq!(a.shared.exact_caps, alone.shared.exact_caps);
        assert_eq!(
            format!("{:?}", a.shared.check_cfgs),
            format!("{:?}", alone.shared.check_cfgs)
        );
        // Each instance's `ewridge` configuration is one copy across the
        // spec's streams, a loaded one's too; one built alone keeps its own.
        let cfgs = |s: &Stream| -> Vec<Arc<EwRidgeCfg>> {
            s.models
                .iter()
                .map(|(_, m)| match m {
                    AnyModel::EwRidge(r) => Arc::clone(r.cfg_shared()),
                    _ => unreachable!(),
                })
                .collect()
        };
        let loaded = Stream::restore_owned_shared(&spec, 2, b.save(), &shared, &mut None).unwrap();
        for ((x, y), (z, w)) in cfgs(&a)
            .iter()
            .zip(cfgs(&b))
            .zip(cfgs(&loaded).iter().zip(cfgs(&alone)))
        {
            assert!(Arc::ptr_eq(x, &y) && Arc::ptr_eq(x, z) && !Arc::ptr_eq(x, &w));
        }
        assert_eq!(loaded.save(), b.save());
    }

    /// A configuration equal by `==` but not to the bit -- a ridge of
    /// `-0.0` where the shared one holds `0.0` -- is not shared.
    #[test]
    fn a_configuration_equal_but_not_to_the_bit_is_kept_apart() {
        let mut spec = spec();
        spec.model =
            serde_json::from_value(serde_json::json!({"type": "ewridge", "ridge": 0.0})).unwrap();
        spec.check().unwrap();
        let shared = StreamShared::of(&spec).unwrap();
        let a = Stream::new_shared(&spec, 1, &shared).unwrap();
        let mut b = Stream::new_for(&spec, 2).unwrap();
        for (_, m) in b.models.iter_mut() {
            if let AnyModel::EwRidge(r) = m {
                let mut cfg = (**r.cfg_shared()).clone();
                cfg.ridge = vec![-0.0];
                r.adopt_cfg(Arc::new(cfg));
            }
        }
        shared.share_model_cfgs(&mut b.models);
        for ((_, x), (_, y)) in a.models.iter().zip(&b.models) {
            let (AnyModel::EwRidge(x), AnyModel::EwRidge(y)) = (x, y) else {
                unreachable!()
            };
            assert!(!Arc::ptr_eq(x.cfg_shared(), y.cfg_shared()));
            assert_eq!(y.cfg().ridge[0].to_bits(), (-0.0f64).to_bits());
        }
    }
}
