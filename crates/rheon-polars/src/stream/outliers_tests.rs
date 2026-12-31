//! What a stream's outlier ranges are held to as its state is loaded, and
//! the counts they keep.

use super::*;
use serde_json::{Value, json};

fn spec(more: Value) -> Spec {
    let mut v = json!({
        "name": "m", "model": {"type": "ewridge"}, "targets": ["y", "z"],
        "features": ["a", "b", "c"], "half_life": [20.0, 60.0], "outlier_threshold": 5.0,
    });
    v.as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    serde_json::from_value(v).unwrap()
}

/// `ranges` with the number at `path` of its JSON set to `to`.
fn with(ranges: &Ranges, path: &str, to: Value) -> Ranges {
    let mut v = serde_json::to_value(ranges).unwrap();
    *v.pointer_mut(path).unwrap_or_else(|| panic!("no {path}")) = to;
    serde_json::from_value(v).unwrap()
}

#[test]
fn a_new_stream_keeps_ranges_for_each_part_and_instance() {
    let shape = |more: Value| {
        let s = Stream::new(&spec(more)).unwrap();
        let r = s.persisted.outliers.expect("ranges");
        assert!(r.iter().all(|x| x.scores.len() == r[0].scores.len()));
        (
            r.len(),
            r[0].features.features(),
            r[0].targets.len(),
            r[0].scores.len(),
        )
    };
    assert_eq!(shape(json!({})), (2, 3, 2, 0));
    assert_eq!(shape(json!({"outlier_features": false})), (2, 0, 2, 0));
    let huber = json!({"model": {"type": "huber"}, "half_life": 20.0});
    assert_eq!(shape(huber), (1, 3, 0, 0));
    // Two targets of three penalties, and a grid of one.
    let ridges = |r: Value| json!({"model": {"type": "ewridge", "ridge": r}});
    assert_eq!(shape(ridges(json!([0.1, 1.0, 10.0]))), (2, 3, 2, 6));
    assert_eq!(shape(ridges(json!([0.1]))), (2, 3, 2, 0));
    let sets = json!({"model": {"type": "huber", "feature_sets": [["p", ["a"]], ["q", ["b"]]]},
        "half_life": 20.0});
    assert_eq!(shape(sets), (1, 3, 0, 0));
    let off = Stream::new(&spec(json!({"outlier_threshold": null}))).unwrap();
    assert!(off.persisted.outliers.is_none());
}

/// A state goes on with its own ranges, and one written under the other
/// setting of the option starts on new ones, or none.
#[test]
fn a_state_is_restored_with_its_ranges() {
    let (on, off) = (spec(json!({})), spec(json!({"outlier_threshold": null})));
    let mut state = Stream::new(&on).unwrap().save();
    let kept = state.persisted.outliers.as_mut().unwrap();
    kept[1].by_target = Reduced {
        rows: 7,
        weight: 6.5,
    };
    let again = Stream::restore(&on, &state).unwrap();
    assert_eq!(again.save(), state);
    assert_eq!(
        again.outliers_reduced(),
        (
            Some(Reduced::default()),
            Some(Reduced {
                rows: 7,
                weight: 6.5
            })
        )
    );
    let without = Stream::restore(&off, &state).unwrap();
    assert!(without.persisted.outliers.is_none());
    assert_eq!(without.outliers_reduced(), (None, None));
    let begun = Stream::restore(&on, &without.save()).unwrap();
    assert_eq!(begun.save(), Stream::new(&on).unwrap().save());
}

#[test]
fn a_state_whose_ranges_are_not_the_specs_is_damaged() {
    let on = spec(json!({"model": {"type": "ewridge", "ridge": [0.1, 1.0]}}));
    let good = Stream::new(&on).unwrap().save();
    let refused = |change: &dyn Fn(&mut Vec<Ranges>), why: &str| {
        let mut state = good.clone();
        change(state.persisted.outliers.as_mut().unwrap());
        let e = Stream::restore(&on, &state).err().expect(why);
        assert!(
            e.starts_with("it is damaged, since ") && e.contains(why),
            "{e}"
        );
    };
    let shape = "are not of this spec's features and targets";
    refused(&|r| r.truncate(1), shape);
    refused(&|r| r[1].features = FeatureRanges::new(2), shape);
    refused(&|r| r[0].targets.truncate(1), shape);
    refused(&|r| r[1].scores.truncate(2), shape);
    refused(&|r| r[0].scores.clear(), shape);
    let number = "hold a number no range can have";
    for path in [
        "/features/weight",
        "/features/weight_sq",
        "/features/columns/2/variance",
        "/features/columns/0/majority_net",
        "/targets/0/given",
        "/targets/1/weight",
        "/targets/0/weight_sq",
        "/targets/0/scale_sq",
        "/targets/1/majority_net",
        "/scores/0/mean_sq",
        "/scores/3/weight",
        "/by_feature/weight",
        "/by_target/weight",
    ] {
        refused(&|r| r[1] = with(&r[1], path, json!(-1.0)), number);
    }
    // JSON has no number that is not finite and the state's msgpack does.
    let not_finite = |ranges: &Ranges, path: &str, to: f64| -> Ranges {
        let mark = -1234.5_f64;
        let mut bytes = rmp_serde::to_vec(&with(ranges, path, json!(mark))).unwrap();
        let at = bytes.windows(8).position(|w| w == mark.to_be_bytes());
        let at = at.expect("the marked number");
        bytes[at..at + 8].copy_from_slice(&to.to_be_bytes());
        rmp_serde::from_slice(&bytes).unwrap()
    };
    for path in [
        "/features/columns/1/center",
        "/features/columns/2/majority",
        "/targets/0/scale_sq",
        "/targets/1/majority",
        "/scores/3/weight",
    ] {
        for to in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            refused(&|r| r[1] = not_finite(&r[1], path, to), number);
        }
    }
    // A centre and a candidate may be below 0.
    let mut state = good.clone();
    let ranges = state.persisted.outliers.as_mut().unwrap();
    for path in [
        "/features/columns/1/center",
        "/features/columns/1/majority",
        "/targets/0/majority",
    ] {
        ranges[0] = with(&ranges[0], path, json!(-1.0));
    }
    assert_eq!(Stream::restore(&on, &state).unwrap().save(), state);
}

/// A state of `sgd` under `epsilon_insensitive` saved while the option read
/// its features alone keeps their ranges and starts on its targets'; the
/// same state of a loss whose targets were always judged is damaged.
#[test]
fn a_state_from_before_a_tubes_targets_were_judged_starts_on_them() {
    let sgd = |loss: &str| {
        spec(json!({
            "model": {"type": "sgd", "learning_rate": 0.01, "loss": loss}, "half_life": 20.0,
        }))
    };
    let before = |on: &Spec| {
        let mut state = Stream::new(on).unwrap().save();
        for r in state.persisted.outliers.as_mut().unwrap().iter_mut() {
            r.by_feature.rows = 3;
            r.targets.clear();
        }
        state
    };
    let tube = sgd("epsilon_insensitive");
    let mut want = Stream::new(&tube).unwrap().save();
    for r in want.persisted.outliers.as_mut().unwrap().iter_mut() {
        assert_eq!(r.targets.len(), 2);
        r.by_feature.rows = 3;
    }
    assert_eq!(Stream::restore(&tube, &before(&tube)).unwrap().save(), want);
    let squared = sgd("squared");
    let e = Stream::restore(&squared, &before(&squared)).err().unwrap();
    assert!(
        e.contains("are not of this spec's features and targets"),
        "{e}"
    );
}

/// Counts at the largest number stay there.
#[test]
fn the_counts_saturate() {
    let mut most = Reduced {
        rows: u64::MAX,
        weight: f64::MAX,
    };
    most.add(1e300, 0.0);
    assert_eq!((most.rows, most.weight), (u64::MAX, f64::MAX));
    assert_eq!(most.plus(most), most);
    let mut one = Reduced::default();
    one.add(4.0, 1.0);
    assert_eq!(one, Reduced::default());
    one.add(4.0, 0.25);
    assert_eq!((one.rows, one.weight), (1, 3.0));
}
