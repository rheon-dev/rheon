//! The notice for a class no row has taken names the label and the class.

use super::ordinal_class_notice;
use crate::spec::Spec;

#[test]
fn the_notice_names_the_label_and_the_class_no_row_has_taken() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ordinal", "classes": ["low", "mid", "high"]},
            "features": ["x"], "targets": ["grade"]}"#,
    )
    .unwrap();
    let said = ordinal_class_notice(&s, 1);
    assert!(
        said.starts_with(r#"the label "grade" has taken no row of the class "mid""#),
        "{said}"
    );
    assert!(said.ends_with(r#"drop "mid" from classes."#), "{said}");
}
