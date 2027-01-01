//! `ew_cov` and `ew_class` without shrinkage are the models they were
//! before shrinkage existed, to the bit: every output, every `n_eff` and
//! every state byte, over fixed seeded streams through each of their
//! optional parts (docs/PLAN.md task 511).
//!
//! The configurations are read from JSON, which omits every field added
//! since, so the file compiles and runs unchanged on the commit before.
//!
//! Two kinds of check. The portable digests read no libm and no faer: `Lam`
//! decay at steps of 0 and 1 (`Decay::factor` is `lam` and 1 there by
//! construction), normals as sums of twelve uniforms, and no statistic
//! that factorizes; each is a hash held on every platform, the one
//! `origin/main` gave at 13f5ffe4 before the shrinkage landed and gives at
//! a15506fc. `ew_class`'s scores read `ln` and `exp`, so its portable hash
//! is of its `n_eff` and state bytes alone.
//!
//! The whole streams add the half-life decay (`exp2`), Box-Muller normals
//! (`ln`, `cos`), the statistics read through faer's factorizations
//! (`partial_corr`, `mahal`, the components) and `ew_class`'s posteriors,
//! whose last bits follow the math library and the CPU's paths
//! (docs/TESTING.md, "The math library's last bits"), so no hash of them
//! holds on every platform. They are held instead, on every platform, to
//! the same build's model with a fixed shrinkage of intensity 0: every
//! output and every `n_eff` to the bit, so the shrinkage's path, which
//! reads the unshrunk matrix where the intensity is 0, is the path without
//! it. Against `main` they were measured when the shrinkage landed
//! (wave-16, 2026-11-29): this file's whole digests, built against
//! `main` a15506fc's own `rheon-core` and against wave-16 on macOS arm64,
//! were the same (`ew_cov` 5b59a1b5d97bccdc, `ew_class` 2dc7f86a3043d30c),
//! where 13f5ffe4 gave a54b939a9f5dc986 and 8a279a41ccbfc98f: `main`'s own
//! changes since (task 517) had moved them, which is why the Linux hashes
//! taken at 13f5ffe4 no longer held.

use rheon_core::{EwClass, EwClassCfg, EwCovCfg, EwCovModel, OnlineModel, State};

/// FNV-1a, 64 bits: a hash with no dependency and no platform in it.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn float(&mut self, v: f64) {
        self.bytes(&v.to_bits().to_le_bytes());
    }
}

/// xorshift64*, uniform on `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Box-Muller: `ln` and `cos`, libm's.
    fn normal(&mut self) -> f64 {
        let u = 1.0 - self.uniform();
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// Irwin-Hall: twelve uniforms less 6, no libm.
    fn normal12(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// The portable configurations: no libm, no factorization.
fn portable() -> Vec<(usize, String)> {
    vec![
        (
            4,
            r#"{"n_features": 4, "decay": {"Lam": 0.95}, "stats": ["mean", "var", "std",
            "cov", "corr"], "min_weight": 0.0}"#
                .to_string(),
        ),
        (
            4,
            r#"{"n_features": 4, "decay": {"Lam": 0.9}, "stats": ["var", "cov", "corr"],
            "min_weight": 2.0, "bias": true}"#
                .to_string(),
        ),
        (
            3,
            r#"{"n_features": 3, "decay": {"Lam": 0.96}, "stats": ["mean", "var", "cov",
            "corr"], "min_weight": 0.0, "window": 30.0, "window_every": 2.0}"#
                .to_string(),
        ),
        (
            5,
            r#"{"n_features": 5, "decay": {"Lam": 0.93}, "stats": ["var", "std", "corr"],
            "min_weight": 0.0, "window": 18.0, "max_rows_between_snapshots": 3}"#
                .to_string(),
        ),
        (
            3,
            r#"{"n_features": 3, "decay": {"Lam": 0.94}, "stats": ["corr", "lag_corr"],
            "min_weight": 0.0, "lags": [1, 3]}"#
                .to_string(),
        ),
        (
            20,
            r#"{"n_features": 20, "decay": {"Lam": 0.98}, "stats": ["mean", "var", "corr"],
            "min_weight": 0.0}"#
                .to_string(),
        ),
        (
            2,
            r#"{"n_features": 2, "decay": {"Lam": 0.9}, "stats": [], "min_weight": 0.0}"#
                .to_string(),
        ),
    ]
}

/// The whole configurations: each optional part of `ew_cov` at least once.
fn whole() -> Vec<(usize, String)> {
    let all = r#"["mean", "var", "std", "cov", "corr", "partial_corr", "mahal"]"#;
    vec![
        (
            4,
            format!(
                r#"{{"n_features": 4, "decay": {{"Halflife": 20.0}}, "stats": {all},
                "min_weight": 0.0, "precision_prior": 1e-6}}"#
            ),
        ),
        (
            4,
            format!(
                r#"{{"n_features": 4, "decay": {{"Halflife": 15.0}}, "stats": {all},
                "min_weight": 2.0, "bias": true, "precision_prior": 1e-3, "pca": 2,
                "pca_every": 3.0, "max_rows_between_pca": 5, "mahal_quantiles": [0.5, 0.9]}}"#
            ),
        ),
        (
            3,
            r#"{"n_features": 3, "decay": {"Halflife": 25.0}, "stats": ["mean", "var", "cov",
            "corr", "mahal"], "min_weight": 0.0, "precision_prior": 1e-4, "pca": 1,
            "window": 30.0, "window_every": 2.0}"#
                .to_string(),
        ),
        (
            5,
            r#"{"n_features": 5, "decay": {"Halflife": 10.0}, "stats": ["var", "corr",
            "partial_corr"], "min_weight": 0.0, "precision_prior": 1e-2, "window": 18.0,
            "max_rows_between_snapshots": 3}"#
                .to_string(),
        ),
        (
            3,
            r#"{"n_features": 3, "decay": {"Halflife": 12.0}, "stats": ["corr", "lag_corr"],
            "min_weight": 0.0, "lags": [1, 3]}"#
                .to_string(),
        ),
        (
            20,
            r#"{"n_features": 20, "decay": {"Halflife": 50.0}, "stats": ["mean", "var",
            "corr"], "min_weight": 0.0}"#
                .to_string(),
        ),
        (
            2,
            r#"{"n_features": 2, "decay": {"Halflife": 8.0}, "stats": [], "min_weight": 0.0}"#
                .to_string(),
        ),
    ]
}

/// A configuration's JSON with a fixed shrinkage of intensity 0 added.
fn with_zero_shrinkage(json: &str) -> String {
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
    v["shrinkage"] = serde_json::json!({"fixed": {"intensity": 0.0}});
    v.to_string()
}

/// The hash of every output and `n_eff` over the streams, and of the state
/// bytes too where `states`; each configuration with a fixed shrinkage of
/// intensity 0 where `zero_shrinkage`.
fn digest(cfgs: Vec<(usize, String)>, libm: bool) -> u64 {
    digest_of(cfgs, libm, true, false)
}

fn digest_of(cfgs: Vec<(usize, String)>, libm: bool, states: bool, zero_shrinkage: bool) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for (seed, (k, json)) in cfgs.into_iter().enumerate() {
        let json = if zero_shrinkage {
            with_zero_shrinkage(&json)
        } else {
            json
        };
        let cfg: EwCovCfg = serde_json::from_str(&json).unwrap();
        let mut m = EwCovModel::new(cfg).unwrap();
        let mut g = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed as u64 + 1));
        for r in 0..400 {
            let x: Vec<f64> = (0..k)
                .map(|i| {
                    let z = if libm { g.normal() } else { g.normal12() };
                    3.0 * i as f64 + (1.0 + 0.3 * i as f64) * z
                })
                .collect();
            // A zero-weight first row, rows of weight 0 between, unequal
            // weights, and gaps of a half, one and three clock units (of
            // none and one where no libm is read).
            let w = if r == 0 || r % 9 == 4 {
                0.0
            } else {
                0.5 + g.uniform()
            };
            let dt = if libm {
                [1.0, 0.5, 3.0][r % 3]
            } else {
                [1.0, 0.0, 1.0][r % 3]
            };
            let step = m.step(&x, &[], dt, w);
            for v in &step.pred {
                h.float(*v);
            }
            h.float(step.n_eff);
            if r % 100 == 99 {
                let state = m.state();
                if states {
                    h.bytes(&rmp_serde::to_vec_named(&state).unwrap());
                }
                // Saved and loaded halfway, as a bank would.
                if r == 199 {
                    let bytes = rmp_serde::to_vec_named(&state).unwrap();
                    let back: State = rheon_testkit::decode_state(&bytes).unwrap();
                    m = EwCovModel::restore(&back).unwrap();
                }
            }
        }
    }
    h.0
}

#[test]
fn without_shrinkage_every_output_and_state_byte_is_as_before() {
    assert_eq!(
        format!("{:016x}", digest(portable(), false)),
        // Moved by review 584's window prior (M11-1, integration): a
        // window's prior is its first row at that row's weight, and its
        // record of those rows is state; was 1a6a1da1414d7507. Then by
        // schema 73 (task 626), the version every state carries, no byte
        // of the model's own moved; was ee7adad8e8bd2074. Then by PLAN
        // 688: the window is cut at the row read, so its windowed streams
        // read and keep fewer rows; was df80d73d0cb363d8. Then by PLAN
        // 670's follow-up: a window snapshotted every second row writes the
        // newest learned row's stamp while it is past the newest snapshot's,
        // no output and no other byte moved (with it never written the old
        // hash returns); was 271759ce322c3ae1. Then by schema 74 (PLAN
        // 596, the long-run factor), the version every state carries, no byte of the model's own
        // moved; was 02d43fb11cb624c5. Then by schema 75 (PLAN 707's bank
        // closes, PLAN 753's Kish floor sums, which `ew_cov` keeps already,
        // and task 712's carried cross-sections in a window run), the
        // version alone; was b4ffa06be3e7d8c5. Then by schema 76 (PLAN 763,
        // the noise gate's bound on rls and kalman), the version alone; was
        // 63d2ff88eebed921.
        // Then by schema 77 (PLAN 976, a stream's outlier ranges), the version
        // alone; was c6df250b6f0b9c49. Then by schema 78 (PLAN 1170, tobit's
        // references), the version alone; was 1c6fdeca2c15f5ed. Then by PLAN
        // 1205: a window's sums are of its rows alone, so its two windowed
        // streams move in their last digits and write their sums; was
        // 73c86d1616e3fa2d. The streams with no window did not move
        // (`without_a_window_every_output_and_state_byte_is_as_before`).
        // Then by PLAN 1227: each pooled mean keeps what its double leaves
        // out, so the same two windowed streams move in their last digits
        // and write it; was 3e81193666e06ddc.
        "173e39527f93880b",
        "ew_cov without shrinkage moved"
    );
}

/// The portable configurations with no window: the hash the build before a
/// window's sums were its rows' alone gave (0d8d8d0cc, PLAN 1205), which
/// changed no stream without one.
#[test]
fn without_a_window_every_output_and_state_byte_is_as_before() {
    let plain = portable()
        .into_iter()
        .filter(|(_, json)| !json.contains("\"window\""))
        .collect();
    assert_eq!(
        format!("{:016x}", digest(plain, false)),
        "19e2ab7f9d02cb69",
        "ew_cov without a window moved"
    );
}

/// The whole streams, every output and `n_eff`, against the same build's
/// model with a fixed shrinkage of intensity 0 (the module docs say why
/// not a hash).
#[test]
fn without_shrinkage_every_factorized_output_is_the_zero_shrinkage_models() {
    assert_eq!(
        digest_of(whole(), true, false, false),
        digest_of(whole(), true, false, true),
        "ew_cov without shrinkage is not its model at a shrinkage of 0"
    );
}

/// `ew_class` in each shape, with and without a window: the label every
/// third row of each class, a null label now and then.
fn classifiers() -> Vec<String> {
    let mut out = Vec::new();
    for shape in ["full", "tied", "diag"] {
        for window in ["", r#", "window": 25.0, "window_every": 2.0"#] {
            out.push(format!(
                r#"{{"n_features": 3, "n_classes": 3, "decay": {{"Lam": 0.95}},
                "min_weight": 0.0, "covariance": "{shape}", "precision_prior": 0.01{window}}}"#
            ));
        }
    }
    out
}

fn classifier_digest(libm: bool) -> u64 {
    classifier_digest_of(classifiers(), libm, true, false)
}

fn classifier_digest_of(cfgs: Vec<String>, libm: bool, states: bool, zero_shrinkage: bool) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for (seed, json) in cfgs.into_iter().enumerate() {
        // A diagonal class has no matrix to shrink, and refuses one.
        let json = if zero_shrinkage && !json.contains("\"diag\"") {
            with_zero_shrinkage(&json)
        } else {
            json
        };
        let cfg: EwClassCfg = serde_json::from_str(&json).unwrap();
        let mut m = EwClass::new(cfg).unwrap();
        let mut g = Rng(0x51_7cc1_b727_220a ^ (seed as u64 + 1));
        for r in 0..300 {
            let c = r % 3;
            let x: Vec<f64> = (0..3)
                .map(|i| {
                    let z = if libm { g.normal() } else { g.normal12() };
                    c as f64 * (1.0 + i as f64) + z
                })
                .collect();
            let y = if r % 11 == 5 { None } else { Some(c as f64) };
            let w = if r == 0 || r % 9 == 4 {
                0.0
            } else {
                0.5 + g.uniform()
            };
            let dt = if libm {
                [1.0, 0.5, 3.0][r % 3]
            } else {
                [1.0, 0.0, 1.0][r % 3]
            };
            let step = m.step(&x, &[y], dt, w);
            if libm {
                for v in &step.pred {
                    h.float(*v);
                }
            }
            h.float(step.n_eff);
            if r % 100 == 99 {
                let state = m.state();
                if states {
                    h.bytes(&rmp_serde::to_vec_named(&state).unwrap());
                }
                if r == 199 {
                    let bytes = rmp_serde::to_vec_named(&state).unwrap();
                    let back: State = rheon_testkit::decode_state(&bytes).unwrap();
                    m = EwClass::restore(&back).unwrap();
                }
            }
        }
    }
    h.0
}

#[test]
fn without_shrinkage_every_classifier_state_byte_is_as_before() {
    assert_eq!(
        format!("{:016x}", classifier_digest(false)),
        // Moved by review 584's window prior (M11-1, integration), as
        // `ew_cov`'s above; was d8a441ad73bdcfa4. Then by schema 73, as
        // above; was 1d154b619d1ad091. Then by PLAN 688, as above; was
        // 3168141e76131d37. Then by PLAN 670's follow-up, as above; was
        // 336db2561b44a0ec. Then by schema 74, as above; was
        // ff4763167afc45c4. Then by schema 75, as above; was
        // e169ad8a56c430be. Then by schema 76, as above; was
        // 6feb9c5689499aac.
        // Then by schema 77 (PLAN 976, a stream's outlier ranges), the version
        // alone; was f150721a1b318882. Then by schema 78, as above; was
        // 5f9cca26399371fc. Then by PLAN 1205, as above: its windowed streams
        // alone; was 0d96fd75f6213486. Then by PLAN 1227, as above; was
        // f68857d9135a1d4d.
        "958b141e8c621831",
        "ew_class without shrinkage moved"
    );
}

/// The classifiers with no window: the hash the build before a window's sums
/// were its rows' alone gave (0d8d8d0cc, PLAN 1205), which changed no stream
/// without one.
#[test]
fn without_a_window_every_classifier_state_byte_is_as_before() {
    let mut plain = classifiers();
    plain.retain(|json| !json.contains("\"window\""));
    assert_eq!(
        format!("{:016x}", classifier_digest_of(plain, false, true, false)),
        "b014fcbbab489825",
        "ew_class without a window moved"
    );
}

/// `ew_class`'s whole streams, its posteriors and `n_eff`, against the same
/// build's model with a fixed shrinkage of intensity 0, as `ew_cov`'s: the
/// full and tied shapes, the diagonal one taking none.
#[test]
fn without_shrinkage_every_classifier_output_is_the_zero_shrinkage_models() {
    assert_eq!(
        classifier_digest_of(classifiers(), true, false, false),
        classifier_digest_of(classifiers(), true, false, true),
        "ew_class without shrinkage is not its model at a shrinkage of 0"
    );
}
