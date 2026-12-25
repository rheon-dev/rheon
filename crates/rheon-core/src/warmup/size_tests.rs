//! The bytes a warm-up's saved form has still to grow by, held to the count of
//! a warm-up that keeps everything it can.

use super::*;
use crate::encoded_len::encoded_len_bound;

/// Before the switch a state may still come to hold the squares' scale, the
/// weighted rows and a term for the weights and one a feature, each term with
/// its own scale: that count less what is held now. After the switch, none.
#[test]
fn a_warm_up_still_to_write_is_counted_up_to_its_full_form() {
    for n in [1usize, 3] {
        let full = Warmup {
            w2_scale: 1,
            rows: 1.0,
            terms: vec![
                Terms {
                    s2_scale: 1,
                    ..Terms::default()
                };
                n + 1
            ],
            ..Warmup::default()
        };
        let mut w = Warmup::default();
        let fresh = w.unwritten_bytes(n);
        assert_eq!(
            fresh,
            encoded_len_bound(&full) - encoded_len_bound(&w),
            "{n}"
        );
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
