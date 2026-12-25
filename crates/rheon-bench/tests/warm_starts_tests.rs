//! The cases that measure a stream's start are measured from its first row.

/// `quantile_start` counts the start itself: the first rows of a stream,
/// held for the refit and read whole for the level, so no row is stepped
/// before its measured block.
#[test]
fn the_start_case_is_measured_from_the_first_row() {
    let run = rheon_bench::model_setup("quantile_start");
    assert_eq!(run.start, 0);
}
