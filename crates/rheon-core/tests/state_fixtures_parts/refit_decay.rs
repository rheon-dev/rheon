//! Kept `v75/` `expectile` states whose refit buffer aged under a half-life
//! before PLAN 828 (rule 5's ninety-fourth exception, tier (b), the user's
//! grant of 2026-12-21).
//!
//! `expectile`'s and `glm`'s refit buffers now age their buffered weights in
//! O(1) by one running decay factor `decay` (`decay *= lam`; new arrivals
//! stored as `w / decay`; reads multiply by `decay`), rescaled back to `1.0`
//! when `decay * lam < 1e-150` or `w / decay > 1e300` (and omitted from
//! serialized states when `decay == 1.0`, so undecayed and post-commit states
//! carry zero extra bytes).
//!
//! A `v75/` state saved mid-buffer under decay holds already-aged weights with
//! no `decay` field (loaded as `decay = 1.0`), whereas schema 76's fixture
//! from the same rows stores `w / decay` beside `decay < 1.0`; and
//! `v75/expectile_ridge_no_intercept`, saved after its decaying refit ran,
//! holds `raw_moments` 1 ulp from schema 76's. All five load, re-save bytes
//! that load back identically (tier (a)), agree structurally with schema 76's
//! fixture to last-bit rounding (every `x`/`y` and non-refit field identical,
//! effective buffered weights within a few ulps), keep `n_eff` to the bit, and
//! continue within a few ulps of their frozen continuations (tier (b)).
//! (`v72/` `expectile` fixtures already route through `MOMENTS_SEEDED` /
//! `ridge_binding`; `v72/` and `v75/` `glm` fixtures already route through
//! `glm_own_size`, all within their existing bounds.)
//!
//! Those last bits are the fixture writer's platform's. The decay factor is the
//! platform's `exp2`, whose last bit differs between platforms, so a run
//! elsewhere holds each prediction to `ELSEWHERE_TOL` of `1 + |x|` and `n_eff`
//! to `ELSEWHERE_N_EFF_ULPS` (rule 5's ninety-sixth exception, the user's,
//! 2026-12-22). The worst over every combination of one ulp either way in the
//! factors of these cases' two clock steps is 4.8e-15 and 8 ulps.

use super::*;
use crate::cases::Run;

const MID_BUFFER: &[&str] = &[
    "expectile_adaptive",
    "expectile_adaptive_midway",
    "expectile_refit",
    "expectile_refit_clock",
];

const POST_REFIT: &[&str] = &["expectile_ridge_no_intercept"];

/// Whether `name` of `schema` is a kept `v75` `expectile` state moved by PLAN 828.
pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema == 75 && (MID_BUFFER.contains(&name) || POST_REFIT.contains(&name))
}

/// The bound on a prediction, of `1 + |x|`, off the fixture writer's platform.
const ELSEWHERE_TOL: f64 = 1e-14;
/// The bound on `n_eff`, in ulps, off the fixture writer's platform.
const ELSEWHERE_N_EFF_ULPS: u64 = 8;

fn ulps(a: f64, b: f64) -> u64 {
    let key = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

fn decode(bytes: &[u8]) -> rmpv::Value {
    rmpv::decode::read_value(&mut &bytes[..]).unwrap()
}

fn map_get<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    v.as_map()?
        .iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, val)| val)
}

/// Strip `decay` and replace `rows` with `[]` inside `model.Expectile.refit[*]`.
fn strip_refit_weights(v: &rmpv::Value) -> rmpv::Value {
    use rmpv::Value as V;
    fn edit_refit(r: &V) -> V {
        let entries = r.as_map().expect("refit map");
        V::Map(
            entries
                .iter()
                .filter(|(k, _)| k.as_str() != Some("decay"))
                .map(|(k, val)| {
                    if k.as_str() == Some("rows") {
                        (k.clone(), V::Array(Vec::new()))
                    } else {
                        (k.clone(), val.clone())
                    }
                })
                .collect(),
        )
    }
    let V::Map(top) = v else {
        panic!("top-level map")
    };
    V::Map(
        top.iter()
            .map(|(k, val)| {
                if k.as_str() != Some("model") {
                    return (k.clone(), val.clone());
                }
                let V::Map(model) = val else {
                    panic!("model map")
                };
                let new_model = model
                    .iter()
                    .map(|(mk, mv)| {
                        if mk.as_str() != Some("Expectile") {
                            return (mk.clone(), mv.clone());
                        }
                        let V::Map(fields) = mv else {
                            panic!("Expectile map")
                        };
                        let new_fields = fields
                            .iter()
                            .map(|(fk, fv)| {
                                if fk.as_str() == Some("refit") {
                                    let V::Array(arr) = fv else {
                                        panic!("refit array")
                                    };
                                    (fk.clone(), V::Array(arr.iter().map(edit_refit).collect()))
                                } else {
                                    (fk.clone(), fv.clone())
                                }
                            })
                            .collect();
                        (mk.clone(), V::Map(new_fields))
                    })
                    .collect();
                (k.clone(), V::Map(new_model))
            })
            .collect(),
    )
}

pub(super) fn check(
    case: &Case,
    m: &mut Box<dyn Run>,
    f: &Fixture,
    current: &Fixture,
    same_writer: bool,
    what: &str,
) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    assert!(saved != current.bytes(), "{what}: now converts exactly");

    let mut max_state_ulps = 0u64;
    if same_writer {
        let ours = decode(&saved);
        let theirs = decode(&current.bytes());
        if MID_BUFFER.contains(&f.name) {
            same_but_floats(
                &strip_refit_weights(&ours),
                &strip_refit_weights(&theirs),
                &|_| 1e-14,
                what,
            );
            let width = f.n_features + 2;
            let our_refits = at(&ours, &["model", "Expectile", "refit"])
                .and_then(rmpv::Value::as_array)
                .expect("our refit");
            let their_refits = at(&theirs, &["model", "Expectile", "refit"])
                .and_then(rmpv::Value::as_array)
                .expect("their refit");
            assert_eq!(our_refits.len(), their_refits.len(), "{what}: refit len");
            for (j, (or, tr)) in our_refits.iter().zip(their_refits).enumerate() {
                assert!(
                    map_get(or, "decay").is_none(),
                    "{what}: target {j} loaded v75 should omit decay == 1.0"
                );
                let their_decay = map_get(tr, "decay")
                    .and_then(rmpv::Value::as_f64)
                    .unwrap_or(1.0);
                assert!(
                    their_decay > 0.0 && their_decay < 1.0,
                    "{what}: target {j} schema-76 decay expected in (0, 1), got {their_decay}"
                );
                let orows = map_get(or, "rows")
                    .and_then(rmpv::Value::as_array)
                    .expect("our rows");
                let trows = map_get(tr, "rows")
                    .and_then(rmpv::Value::as_array)
                    .expect("their rows");
                assert_eq!(orows.len(), trows.len(), "{what}: target {j} rows len");
                for (i, (oc, tc)) in orows
                    .chunks_exact(width)
                    .zip(trows.chunks_exact(width))
                    .enumerate()
                {
                    for c in 0..width - 1 {
                        assert_eq!(
                            oc[c].as_f64().unwrap().to_bits(),
                            tc[c].as_f64().unwrap().to_bits(),
                            "{what}: target {j} row {i} col {c} x/y moved"
                        );
                    }
                    let ow = oc[width - 1].as_f64().unwrap();
                    let tw = tc[width - 1].as_f64().unwrap() * their_decay;
                    let u = ulps(ow, tw);
                    max_state_ulps = max_state_ulps.max(u);
                    assert!(
                        u <= 16,
                        "{what}: target {j} row {i} weight {ow:e} vs {tw:e} ({u} ulps)"
                    );
                }
            }
        } else {
            same_but_floats(&ours, &theirs, &|_| 1e-15, what);
        }
    }

    let writers_platform = f.writer == writer();
    let n_eff_limit = if writers_platform {
        0
    } else {
        ELSEWHERE_N_EFF_ULPS
    };
    let mut max_pred_ulps = 0u64;
    let mut max_pred_rel = 0.0f64;
    for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert!(
            ulps(got.n_eff, want.n_eff) <= n_eff_limit,
            "{what}, row {i}: n_eff {} vs {} (limit {n_eff_limit} ulps)",
            got.n_eff,
            want.n_eff
        );
        assert_eq!(got.pred.len(), want.pred.len(), "{what}, row {i}");
        for (j, (&g, &w)) in got.pred.iter().zip(&want.pred).enumerate() {
            assert_eq!(
                g.is_nan(),
                w.is_nan(),
                "{what}, row {i} slot {j}: NaN mismatch"
            );
            if g.is_nan() {
                continue;
            }
            let u = ulps(g, w);
            max_pred_ulps = max_pred_ulps.max(u);
            let rel = (g - w).abs() / (1.0 + w.abs());
            max_pred_rel = max_pred_rel.max(rel);
            if !writers_platform {
                assert!(
                    rel <= ELSEWHERE_TOL,
                    "{what}, row {i} slot {j}: {g:e} vs {w:e} ({rel:e} of 1 + |x|)"
                );
                continue;
            }
            let limit = match f.name {
                "expectile_ridge_no_intercept" => 0,
                "expectile_adaptive" | "expectile_refit" => 8,
                "expectile_adaptive_midway" => 48,
                "expectile_refit_clock" => 64,
                _ => 0,
            };
            assert!(
                u <= limit,
                "{what}, row {i} slot {j}: {g:e} vs {w:e} ({u} ulps > {limit})"
            );
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!(
            "{what}: state max {max_state_ulps} ulps, continuation max {max_pred_ulps} ulps ({max_pred_rel:e})"
        );
    }
}
