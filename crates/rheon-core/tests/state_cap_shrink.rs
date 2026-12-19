//! A cap set below what a grown state's structure holds. The models reclaim
//! what they can (observers, splitters, rules) and must not leave a state
//! past its cap: such a state fails its own soundness check and will not
//! load again. A cap the structure cannot fit under is refused, the state
//! and its cap left as they were; a cap at the structure's bytes is taken.

use rheon_core::OnlineModel;
use rheon_core::{
    AmRules, AmRulesCfg, AmfClassifier, AmfClassifierCfg, AmfRegressor, AmfRegressorCfg,
    ArfClassifier, ArfClassifierCfg, ArfRegressor, ArfRegressorCfg, HatClassifier,
    HatClassifierCfg, HatRegressor, HatRegressorCfg, HoeffdingTreeClassifier,
    HoeffdingTreeClassifierCfg, OnlineBaggingClassifier, OnlineBaggingClassifierCfg,
    OnlineBoostingClassifier, OnlineBoostingClassifierCfg, SgtClassifier, SgtClassifierCfg,
    SgtRegressor, SgtRegressorCfg,
};

struct Lcg(u64);

impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Four features in `[-1, 1]`, a two-split concept and a little noise.
    fn row(&mut self) -> ([f64; 4], f64, f64) {
        let x = [
            self.u() * 2.0 - 1.0,
            self.u() * 2.0 - 1.0,
            self.u() * 2.0 - 1.0,
            self.u() * 2.0 - 1.0,
        ];
        let y = if x[0] > 0.0 { 2.0 + x[1] } else { -1.0 - x[2] } + 0.1 * (self.u() - 0.5);
        let c = f64::from(u8::from((x[0] > 0.0) ^ (x[1] > 0.3) ^ (self.u() < 0.05)));
        (x, y, c)
    }
}

/// Each model, grown on 3,000 rows, its structure past its fresh minimum;
/// `shrink(cap)` sets the cap and says whether it was taken; `floor` the
/// bytes its structure holds with everything reclaimable reclaimed.
trait Grown {
    fn shrink(&mut self, cap: u64) -> bool;
    fn ok(&self) -> bool;
    fn reserved(&self) -> u64;
    fn cap(&self) -> u64;
    fn floor(&self) -> u64;
}

macro_rules! grown {
    ($t:ty) => {
        grown!($t, set_state_cap);
    };
    ($t:ty, $set:ident) => {
        impl Grown for $t {
            fn shrink(&mut self, cap: u64) -> bool {
                self.$set(Some(cap)).is_ok()
            }
            fn ok(&self) -> bool {
                self.sound()
            }
            fn reserved(&self) -> u64 {
                self.reserved_bytes()
            }
            fn cap(&self) -> u64 {
                self.cfg().cap()
            }
            fn floor(&self) -> u64 {
                self.min_cap_now()
            }
        }
    };
}

grown!(OnlineBaggingClassifier<HoeffdingTreeClassifier>);
grown!(OnlineBoostingClassifier<HoeffdingTreeClassifier>);
grown!(ArfClassifier, try_set_state_cap);
grown!(ArfRegressor, try_set_state_cap);
// The wired models, whose trait's `set_state_cap` takes no refusal: the
// one that does.
grown!(AmfClassifier, try_set_state_cap);
grown!(AmfRegressor, try_set_state_cap);
grown!(HatClassifier, try_set_state_cap);
grown!(HatRegressor, try_set_state_cap);
grown!(SgtRegressor, try_set_state_cap);
grown!(SgtClassifier, try_set_state_cap);
grown!(AmRules, try_set_state_cap);

fn tree() -> HoeffdingTreeClassifier {
    HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 30.0,
        delta: 0.01,
        ..Default::default()
    })
    .unwrap()
}

fn models() -> Vec<(&'static str, Box<dyn Grown>)> {
    let mut sgt_r = SgtRegressor::new(SgtRegressorCfg {
        n_features: 4,
        delta: 0.01,
        grace_period: 50.0,
        ..Default::default()
    })
    .unwrap();
    let mut sgt_c = SgtClassifier::new(SgtClassifierCfg {
        n_features: 4,
        delta: 0.01,
        grace_period: 50.0,
        ..Default::default()
    })
    .unwrap();
    let mut amr = AmRules::new(AmRulesCfg {
        n_features: 4,
        n_min: 50.0,
        delta: 0.01,
        ..Default::default()
    })
    .unwrap();
    let mut bag = OnlineBaggingClassifier::new(
        OnlineBaggingClassifierCfg {
            n_models: 4,
            ..OnlineBaggingClassifierCfg::adwin(2)
        },
        tree(),
    )
    .unwrap();
    let mut boost = OnlineBoostingClassifier::new(
        OnlineBoostingClassifierCfg {
            n_models: 4,
            ..Default::default()
        },
        tree(),
    )
    .unwrap();
    let mut hat_c = HatClassifier::new(HatClassifierCfg {
        n_features: 4,
        grace_period: 50.0,
        delta: 0.01,
        ..Default::default()
    })
    .unwrap();
    let mut hat_r = HatRegressor::new(HatRegressorCfg {
        n_features: 4,
        grace_period: 50.0,
        delta: 0.01,
        ..Default::default()
    })
    .unwrap();
    let mut arf_c = ArfClassifier::new(ArfClassifierCfg {
        n_features: 4,
        n_models: 3,
        grace_period: 50.0,
        ..Default::default()
    })
    .unwrap();
    let mut arf_r = ArfRegressor::new(ArfRegressorCfg {
        n_features: 4,
        n_models: 3,
        grace_period: 50.0,
        ..Default::default()
    })
    .unwrap();
    let mut amf_c = AmfClassifier::new(AmfClassifierCfg {
        n_features: 4,
        n_estimators: 3,
        ..Default::default()
    })
    .unwrap();
    let mut amf_r = AmfRegressor::new(AmfRegressorCfg {
        n_features: 4,
        n_estimators: 3,
        ..Default::default()
    })
    .unwrap();
    let mut rng = Lcg(0x5eed_cafe);
    for _ in 0..3000 {
        let (x, y, c) = rng.row();
        sgt_r.step(&x, &[Some(y)], 1.0, 1.0);
        sgt_c.step(&x, &[Some(c)], 1.0, 1.0);
        amr.step(&x, &[Some(y)], 1.0, 1.0);
        bag.step(&x, &[Some(c)], 1.0, 1.0);
        boost.step(&x, &[Some(c)], 1.0, 1.0);
        hat_c.step(&x, &[Some(c)], 1.0, 1.0);
        hat_r.step(&x, &[Some(y)], 1.0, 1.0);
        arf_c.step(&x, &[Some(c)], 1.0, 1.0);
        arf_r.step(&x, &[Some(y)], 1.0, 1.0);
        amf_c.step(&x, &[Some(c)], 1.0, 1.0);
        amf_r.step(&x, &[Some(y)], 1.0, 1.0);
    }
    vec![
        ("sgt_regressor", Box::new(sgt_r)),
        ("sgt_classifier", Box::new(sgt_c)),
        ("amrules", Box::new(amr)),
        ("bagging", Box::new(bag)),
        ("boosting", Box::new(boost)),
        ("hat_classifier", Box::new(hat_c)),
        ("hat_regressor", Box::new(hat_r)),
        ("arf_classifier", Box::new(arf_c)),
        ("arf_regressor", Box::new(arf_r)),
        ("amf_classifier", Box::new(amf_c)),
        ("amf_regressor", Box::new(amf_r)),
    ]
}

/// The structure's bytes: a cap one byte below is refused with the state
/// as it was; at them it is taken, every reclaimable part reclaimed, and
/// the state is sound under it.
#[test]
fn a_cap_below_the_structure_is_refused_and_one_at_it_is_taken() {
    for (name, mut m) in models() {
        assert!(m.ok(), "{name}: unsound before any shrink");
        let floor = m.floor();
        let (cap0, reserved0) = (m.cap(), m.reserved());
        assert!(floor < reserved0, "{name}: nothing to reclaim");
        assert!(
            !m.shrink(floor - 1),
            "{name}: took a cap below its structure"
        );
        assert_eq!((m.cap(), m.reserved()), (cap0, reserved0), "{name}");
        assert!(m.ok(), "{name}: unsound after a refused shrink");
        assert!(m.shrink(floor), "{name}: refused a cap at its structure");
        assert_eq!(m.cap(), floor, "{name}");
        assert!(m.reserved() <= floor, "{name}: {} > {floor}", m.reserved());
        assert!(m.ok(), "{name}: unsound at a cap at its structure");
    }
}
