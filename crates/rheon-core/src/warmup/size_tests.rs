//! The bytes a warm-up's saved form has still to grow by, held to the count of
//! a warm-up that keeps everything it can.

use super::*;
use crate::encoded_len::encoded_len_bound;

/// Before the switch a state may still come to hold the squares' scale, the
/// weighted rows and a term for the weights and one a feature, each term with
/// its own scale: that count less what is held now. After the switch, none.
#[test]
fn a_warm_up_still_to_write_is_counted_up_to_its_full_form() {
    // Numbers count 9 bytes, a `bool` 1, a header 5. Still to come: the
    // scale and the rows (9 each), the list's header (5), and `n + 1` terms of
    // a header and three numbers (32 each).
    for (n, bytes) in [(1usize, 87), (3, 151)] {
        let mut w = Warmup::default();
        let fresh = w.unwritten_bytes(n);
        assert_eq!(fresh, bytes, "{n}");
        // A row writes them: what is still to write falls by what it wrote.
        let mut sc = EwDiag::new(n + 1);
        let before = encoded_len_bound(&w);
        w.learn_row(&mut sc, &vec![1.0; n + 1], 1, 1.0, (1.0, None), 0.0);
        assert_eq!(
            w.unwritten_bytes(n),
            fresh - (encoded_len_bound(&w) - before),
            "{n}"
        );
        w.switched = true;
        assert_eq!(w.unwritten_bytes(n), 0);
    }
}
