//! The sizes each gradient-tree cell is built at: the one dimension a cell
//! grows takes `n`, the others stay put.

use super::*;

/// The case's features, targets, classes, grace, cap, warm-up and block.
fn at(id: &str, n: usize) -> (usize, usize, usize, f64, u64, usize, usize) {
    let c = model_case(id, n);
    let len = |v: &Value| v.as_array().map_or(0, Vec::len);
    let model = &c.spec["model"];
    let classes = len(&model["classes"]);
    match c.shape {
        Shape::Classes(wide) => assert_eq!(wide, classes, "{id}"),
        Shape::Linear => assert_eq!(classes, 0, "{id}"),
        _ => panic!("{id}: a shape of neither"),
    }
    assert_eq!(
        model["delta"].as_f64().is_some(),
        id.ends_with(".history"),
        "{id}"
    );
    (
        len(&c.spec["features"]),
        len(&c.spec["targets"]),
        classes,
        model["grace_period"].as_f64().expect("a grace"),
        model["max_state_bytes"].as_u64().expect("a cap"),
        c.warm,
        c.block,
    )
}

#[test]
fn a_tree_cell_grows_the_one_dimension_it_names() {
    let (no_leaf, roots) = (100_000.0, 4_194_304);
    for (id, want) in [
        ("sgt_classifier.k", (7, 1, 3, no_leaf, roots, 2_000, 200)),
        ("sgt_regressor.k", (7, 1, 0, no_leaf, roots, 2_000, 200)),
        (
            "sgt_classifier.classes",
            (4, 1, 7, no_leaf, roots, 2_000, 200),
        ),
        (
            "sgt_regressor.targets",
            (4, 7, 0, no_leaf, roots, 2_000, 200),
        ),
        ("sgt_classifier.history", (4, 1, 3, 20.0, 40_960, 7, 2_000)),
        ("sgt_regressor.history", (4, 1, 0, 20.0, 32_768, 7, 2_000)),
    ] {
        assert_eq!(at(id, 7), want, "{id}");
    }
}
