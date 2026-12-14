//! Core state fixture cases for contextual bandits (`Bandit`): the three
//! legacy (v72/v73) forms and the schema-74 scale-free `alpha_auto` form.
//! Kept apart from `cases/mod.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

fn bandit_cfg(policy: BanditPolicy, scale_free: bool, alpha_auto: bool) -> BanditCfg {
    BanditCfg {
        n_features: K,
        n_arms: 3,
        policy,
        alpha: if alpha_auto { 0.0 } else { 1.0 },
        epsilon: 0.15,
        ridge: 1.0,
        fit_intercept: true,
        decay: decay(),
        min_weight: 2.0,
        seed: 7,
        group_hash: 0x1234_5678,
        slot: 3,
        max_state_bytes: None,
        alpha_auto,
        scale_free,
        confidence: None,
    }
}

pub(super) fn linucb() -> Case {
    Case {
        name: "bandit",
        variant: "Bandit",
        build: || {
            Box::new(Model::<Bandit>(
                Bandit::new(bandit_cfg(BanditPolicy::Linucb, false, false)).unwrap(),
            ))
        },
        restore: restore::<Bandit>,
        n_features: K,
        targets: Targets::Bandit(3),
        before: 40,
    }
}

pub(super) fn lints() -> Case {
    Case {
        name: "bandit_lints",
        variant: "Bandit",
        build: || {
            Box::new(Model::<Bandit>(
                Bandit::new(bandit_cfg(BanditPolicy::Lints, false, false)).unwrap(),
            ))
        },
        restore: restore::<Bandit>,
        n_features: K,
        targets: Targets::Bandit(3),
        before: 40,
    }
}

pub(super) fn eps_greedy() -> Case {
    Case {
        name: "bandit_eps_greedy",
        variant: "Bandit",
        build: || {
            Box::new(Model::<Bandit>(
                Bandit::new(bandit_cfg(BanditPolicy::EpsilonGreedy, false, false)).unwrap(),
            ))
        },
        restore: restore::<Bandit>,
        n_features: K,
        targets: Targets::Bandit(3),
        before: 40,
    }
}

pub(super) fn scale_free() -> Case {
    Case {
        name: "bandit_scale_free",
        variant: "Bandit",
        build: || {
            Box::new(Model::<Bandit>(
                Bandit::new(bandit_cfg(BanditPolicy::Linucb, true, true)).unwrap(),
            ))
        },
        restore: restore::<Bandit>,
        n_features: K,
        targets: Targets::Bandit(3),
        before: 40,
    }
}
