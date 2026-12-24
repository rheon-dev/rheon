//! A step of many half-lives on the `rls` states a release wrote (PLAN 923),
//! out of `state_fixtures.rs` to keep it under the repository's size limit.

use super::*;

/// Schema 75's `rls` states (2.2.0's) one step of 20 half-lives on, at a row
/// with no target, which ages the fit and teaches it nothing. They hold no
/// mean weight, so it reads 1 and the rows held, `n = W / 1`, are the weight
/// itself. At weights near 1 the step stops at `L`, a quarter row a free
/// coefficient: 3/4 with three unknowns, 1/2 with one constraint. At weights
/// of `2^-664` `W` is under `L`, and the whole step decays it.
#[test]
fn a_releases_rls_state_takes_a_long_step_at_the_weight_it_holds() {
    if regenerating() {
        return;
    }
    let of = |v: &rmpv::Value, key: &str| -> Vec<f64> {
        let v = at(v, &["model", "Rls", key]).unwrap_or_else(|| panic!("no {key}"));
        match v {
            rmpv::Value::Array(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
            x => vec![x.as_f64().unwrap()],
        }
    };
    let (_, set) = previous_sets()
        .into_iter()
        .find(|(schema, _)| *schema == 75)
        .expect("schema 75's set");
    for (name, line) in [
        ("rls", Some(0.75)),
        ("rls_constrained", Some(0.5)),
        ("rls_tiny_weights", None),
    ] {
        let f = set.iter().find(|f| f.name == name).unwrap();
        let kept = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        assert!(
            at(&kept, &["model", "Rls", "prior_unit"]).is_none(),
            "{name}: a mean weight in a state of schema 75"
        );
        let before = of(&kept, "w_target");
        let half_life = at(&kept, &["model", "Rls", "cfg", "decay", "Halflife"])
            .and_then(rmpv::Value::as_f64)
            .unwrap();
        let mut m = load(&case_of(f), &f.bytes()).unwrap();
        m.step(&cases::Row {
            x: vec![0.3; f.n_features],
            y: vec![None; f.n_targets],
            d: 20.0 * half_life,
            w: 1.0,
        });
        let after = of(
            &rmpv::decode::read_value(&mut named(&m.state()).as_slice()).unwrap(),
            "w_target",
        );
        assert_eq!(before.len(), after.len(), "{name}");
        for (b, a) in before.iter().zip(&after) {
            let whole = b * 0.5f64.powi(20);
            let want = match line {
                Some(l) => {
                    assert!(*b > l && whole < l, "{name}: {b} does not cross {l}");
                    l
                }
                None => {
                    assert!(*b > 0.0 && *b < 1e-100, "{name}: {b}");
                    whole
                }
            };
            assert!((a / want - 1.0).abs() < 1e-14, "{name}: {a} against {want}");
        }
    }
}
