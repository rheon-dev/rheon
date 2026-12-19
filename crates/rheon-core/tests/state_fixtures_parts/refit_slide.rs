//! The adaptive refit's sliding form (docs/PLAN.md task 815), in its own
//! part to keep `state_fixtures.rs` under the repository's size limit.

use super::*;

/// `glm_slide` writes a buffer that slides at its room: each target's
/// `frozen` count above 0, its `frozen_gram` of `k(k+1)/2` numbers and its
/// `frozen_score` of `k`, all finite, its `at_room` latch, and fewer rows
/// held than the room's 12; a buffer that has not reached its room writes
/// none of them.
#[test]
fn the_sliding_refit_is_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL.iter().find(|f| f.name == name).unwrap();
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let v = decoded("glm_slide");
    let nf = at(&v, &["model", "Glm", "cfg", "n_features"])
        .and_then(rmpv::Value::as_u64)
        .unwrap() as usize;
    let k = nf + 1;
    let refit = at(&v, &["model", "Glm", "refit"])
        .and_then(rmpv::Value::as_array)
        .unwrap();
    assert_eq!(refit.len(), 2);
    for r in refit {
        let nums = |key: &str| -> Vec<f64> {
            at(r, &[key])
                .and_then(rmpv::Value::as_array)
                .unwrap_or_else(|| panic!("{key}: {r:?}"))
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let frozen = at(r, &["frozen"]).and_then(rmpv::Value::as_u64).unwrap();
        let learned = at(r, &["learned"]).and_then(rmpv::Value::as_u64).unwrap();
        assert!(frozen > 0 && frozen < learned, "{r:?}");
        let (g, h) = (nums("frozen_gram"), nums("frozen_score"));
        assert_eq!((g.len(), h.len()), (k * (k + 1) / 2, k));
        assert!(g.iter().chain(&h).all(|x| x.is_finite()) && g[0] > 0.0);
        assert_eq!(
            at(r, &["at_room"]).and_then(rmpv::Value::as_bool),
            Some(true)
        );
        let held = nums("rows").len() / (nf + 2);
        assert_eq!(held as u64, learned - frozen);
        assert!(held < 12);
    }
    for name in ["glm_adaptive", "glm_refit"] {
        let v = decoded(name);
        for r in at(&v, &["model", "Glm", "refit"])
            .and_then(rmpv::Value::as_array)
            .unwrap()
        {
            for key in ["frozen", "frozen_gram", "frozen_score", "at_room"] {
                assert!(at(r, &[key]).is_none(), "{name}: {key}");
            }
        }
    }
}
