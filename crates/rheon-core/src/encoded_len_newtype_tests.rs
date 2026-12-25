//! How [`encoded_len_bound`] counts a newtype struct: as the value it wraps,
//! which is how msgpack writes it, save a [`KishSum`], counted at the longer
//! of its two forms.

use super::*;
use crate::sqsum::KishSum;

#[test]
fn a_newtype_struct_is_counted_as_the_value_it_wraps() {
    #[derive(serde::Serialize)]
    struct One(f64);
    #[derive(serde::Serialize)]
    struct Run(Vec<f64>);
    // A number is 9 bytes, a sequence 5 and its elements.
    assert_eq!(encoded_len_bound(&One(1.5)), 9);
    assert_eq!(encoded_len_bound(&Run(vec![1.5; 3])), 5 + 3 * 9);
    assert!(rmp_serde::to_vec(&Run(vec![1.5; 3])).unwrap().len() <= 32);
}

/// A sum of squared weights is written as one number until a weight needs a
/// power of two of its own, and as two from then on. It is counted at the
/// two either way (a header of 5 and two numbers of 9), so that a count made
/// before such a weight still holds after it.
#[test]
fn a_kish_sum_is_counted_at_the_two_numbers_it_may_become() {
    let mut scaled = KishSum::of(Some(1.0));
    let (q, s) = (scaled.q.as_mut().unwrap(), &mut scaled.s);
    crate::sqsum::add(q, s, 1.0, 1e200);
    assert_ne!(scaled.s, 0, "a weight of 1e200 moves the scale");

    for sum in [KishSum::of(None), KishSum::of(Some(1.0)), scaled] {
        assert_eq!(encoded_len_bound(&sum), 5 + 2 * 9, "{sum:?}");
        let written = rmp_serde::to_vec(&sum).unwrap().len() as u64;
        assert!(written <= encoded_len_bound(&sum), "{sum:?}: {written}");
    }
}
