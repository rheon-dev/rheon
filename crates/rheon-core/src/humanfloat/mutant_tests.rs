//! An optional list that is present, in a format people read and in one they
//! do not.

use serde::{Deserialize, Serialize};

use super::opt_vec_f64_or_tag;

#[derive(Serialize, Deserialize)]
struct Coef {
    #[serde(with = "opt_vec_f64_or_tag")]
    c: Option<Vec<f64>>,
}

/// JSON tags the values it has no number for; msgpack writes the bare list.
#[test]
fn a_present_list_is_tagged_in_json_alone() {
    let c = Some(vec![1.5, f64::INFINITY, f64::NAN]);
    let coef = Coef { c: c.clone() };
    let json = serde_json::to_string(&coef).unwrap();
    assert_eq!(json, r#"{"c":[1.5,"inf","nan"]}"#);
    let back: Coef = serde_json::from_str(&json).unwrap();
    assert_eq!(format!("{:?}", back.c), format!("{c:?}"));

    #[derive(Serialize)]
    struct Bare {
        c: Option<Vec<f64>>,
    }
    assert_eq!(
        rmp_serde::to_vec_named(&coef).unwrap(),
        rmp_serde::to_vec_named(&Bare { c }).unwrap()
    );
}
