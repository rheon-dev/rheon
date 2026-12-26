//! The `stl` and `mstl` nodes as the list form reads them.

use super::*;
use serde_json::json;

/// The node holds the parameters it was read with, so written out again it
/// reads back as itself; it carries no cross-section, which is a cross
/// operator's.
#[test]
fn an_stl_node_keeps_the_parameters_it_was_read_with() {
    for (head, params, seasons) in [
        (
            "stl",
            json!({"period": 24, "seasonal": 9, "component": "resid"}),
            vec![(24, 9)],
        ),
        (
            "mstl",
            json!({"periods": [12, 24], "windows": [9, 11], "component": "trend"}),
            vec![(12, 9), (24, 11)],
        ),
    ] {
        let node = Node::from_json(&json!([head, ["col", "x"], params])).unwrap();
        let Node::Op(op) = &node else {
            panic!("an operator")
        };
        assert_eq!(op.stl.as_deref().expect("its parameters").seasons, seasons);
        assert!(!op.carry && op.max_age.is_none(), "{head}");
        let back = Node::from_json(&node.to_json()).unwrap();
        assert_eq!(back.to_json(), node.to_json(), "{head}");
    }
}
