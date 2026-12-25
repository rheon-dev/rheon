//! The list of words a refusal offers, at each length: the binary's own lists
//! hold two names or more, so one name alone is read here.

use super::quoted_words;

#[test]
fn offered_words_are_quoted_with_or_before_the_last_of_two_or_more() {
    for (names, want) in [
        (&[][..], ""),
        (&["a"][..], r#""a""#),
        (&["a", "b"][..], r#""a" or "b""#),
        (&["a", "b", "c"][..], r#""a", "b" or "c""#),
    ] {
        assert_eq!(quoted_words(names), want, "{names:?}");
    }
}
