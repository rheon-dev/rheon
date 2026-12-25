//! The buffer a thread keeps between runs.

use super::*;

fn kept(capacity: usize) -> usize {
    FeatureRows {
        data: Vec::with_capacity(capacity),
        ..Default::default()
    }
    .keep();
    FeatureRows::pooled().data.capacity()
}

/// What was kept comes back to the next rows on the thread, up to
/// `ROWS_KEPT` values; a larger buffer is let go.
#[test]
fn pooled_rows_take_up_the_buffer_the_thread_kept() {
    assert!(kept(100) >= 100);
    assert!(kept(ROWS_KEPT) >= ROWS_KEPT);
    assert_eq!(kept(ROWS_KEPT + 1), 0);
}
