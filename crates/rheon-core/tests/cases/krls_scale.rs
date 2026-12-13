//! Core state fixture cases for automatic per-feature standardized kernel
//! widths (`scale_precision = Some(0.25)`) on `Krls`: saved mid-warmup before
//! scales freeze (`ScaleState::Warming`) and after freeze (`ScaleState::Frozen`).
//! Kept apart from `cases/mod.rs` to hold that file under the source-size cap.

use super::*;

pub(super) fn warming() -> Case {
    Case {
        name: "krls_auto_warming",
        variant: "Krls",
        build: || {
            Box::new(Model::<Krls>(
                Krls::new(KrlsCfg {
                    scale_precision: Some(KRLS_DEFAULT_SCALE_PRECISION),
                    ..krls_cfg()
                })
                .unwrap(),
            ))
        },
        restore: restore::<Krls>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 15,
    }
}

pub(super) fn frozen() -> Case {
    Case {
        name: "krls_auto_frozen",
        variant: "Krls",
        build: || {
            Box::new(Model::<Krls>(
                Krls::new(KrlsCfg {
                    scale_precision: Some(KRLS_DEFAULT_SCALE_PRECISION),
                    ..krls_cfg()
                })
                .unwrap(),
            ))
        },
        restore: restore::<Krls>,
        n_features: K,
        targets: Targets::Linear(2),
        before: 80,
    }
}
