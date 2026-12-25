**From the coordinator.** Correct the "must" points about tests and lists; the rest is optional. The points under "Product faults" are the
library's: leave that code alone (filed as PLAN 1053 and 1054). Inputs were derived by a port in Python: where the crate differs, trust the
crate and say so. Then delete this file and commit with "Done: AM review" in the message.

# Review of batch AM on branch s (dist_fit), 57fb74c55..a4de7c4a3

57fb74c55 closed batch S; every commit after it is AM's. No REVIEW file covers any of it. Production code: three
`#[cfg(test)] mod am_tests;` lines (ged/fit.rs, start.rs, weibull.rs). No release behaviour can move.

"By a port" means a Python copy of `eval_interval` in doubles (`s2/w.py`); no Rust was run.

## Lists

- must: `mutants_equivalent.toml`, `weibull.rs` `eval_interval`, `&&` -> `||`, `columns = [41]`, on
  `if ua.is_finite() && ub.is_finite() && (ax <= 0.0 || du > ...)`. False. The reason speaks only of `u_b`'s overflow, but
  the mutant reads `(ua finite && ub finite) || (...)`, so *every* narrow cell takes the closed form. By the port:
  - `eval_interval(1, 1 + 2^-52, [0, ln 1e-3])` is -43.951 in the crate and `None` in the mutant (`du` is 0). The batch's own
    `a_cell_below_the_resolution_of_u_has_its_mass` asserts that value, so it should already fail on the mutant.
  - Over 150,000 narrow cells (relative width 3e-16 to 1e-3), 122 are given or refused by one form only, and the log
    likelihood moves by up to 1.07.
  Delete the entry; no new test is needed. Re-run that one mutant to confirm.
- optional: `mutants_tolerated.toml`, `eval_interval`, `*` -> `/`, `columns = [68]`: "at most 1.6e-6 relative" holds over the
  grid drawn only. At `a = 46628361043.43753`, `b = 46628361043.43762`, theta = (11.509896728570773, -0.09618231619640971)
  it moves by 0.67 of 141,282, 4.8e-6 relative. The crate is the further from the exact value there (0.59 off against
  0.08), so "below-error" stands: add "on cells down to an ulp wide, 4.8e-6, where the crate's own error is as large".
- optional: `start.rs` `Start::ascend`, `lo[k] < hi[k]`: "only the flag is moved" says nothing a reader can check; end the
  reason at "at most or at least 0".
- The other entries stand; I tried x = 0, negative x, NaN, `u` and `c` past the doubles, `bx == ax`, `ax = 0`, `u_b`
  underflowing to 0, a scale of 0 or infinity, and a coordinate held fixed. `interval_eval` and `phase_avg_info` do refuse
  a scale of 0 or infinity before reading anything. The `eval_interval` entries without `columns` name one operator each,
  but for `bx > ax && bx > 0.0`, whose reason covers both.

## Product fault

- to the coordinator, small: `eval_interval`'s quadrature takes its width as `ln bx - ln ax`, which cancels on a cell narrow
  against its distance from `floc`. By the port, with c = 1 and the scale at the value: a value of 1e9 with h = 1 is off by
  8e-8 in the log likelihood; 1e12 with h = 0.01 by 0.063; 1e15 with h = 1 and a scale of 1e18 gives `None`, so the row is
  not learned. Fix: `wb - wa = ln_1p((bx - ax) / ax)`, and `mid = wa + half`. No test pins the present values; the
  2e-8 allowed in `a_cells_likelihood_and_score_are_its_definition` is there for this error and could then tighten.

## Tests

- optional, weak: `weibull/am_tests.rs:96`, `a_cell_far_past_the_near_edges_products_has_no_infinite_score`: it asserts
  nothing when the result is `None`, which is what the port gives. Write
  `assert_eq!(eval_interval(1e306, 1e308, &[0.0, 0.0]), None)`.
- optional: `ged/fit/am_tests.rs:557`, `a_row_moves_the_shape_off_a_bound`: the comment says "one at the location from
  nu = 1/2 raises it", but the row is y = 2.96 from nu = 0.55. Both raise it (shape scores 0.83 at 2.96, 2.80 at the
  location): correct the comment.
- optional: `start/am_tests.rs:391`: "not at the three coordinates' 39" should be 40 (7.8147 / 0.2 = 39.07 rows).
- Fragile: none found. dist_fit and special run on the `libm` crate, so the ties searched for to the bit
  (`a_shape_exactly_at_the_wald_bound...`) are the same on every platform. The `ends` helpers fail after 30 s, for updates
  that should take milliseconds.
- Clippy: no literal with excess digits. The literal Euler gamma in `weibull/am_tests.rs` (145, 268, 303) stands without the
  `allow(approx_constant)` that `weibull.rs:50` carries; if clippy objects, use `std::f64::consts::EULER_GAMMA`.
- Names and comments that do not state the behaviour: 2 (the two comments above).
- No test pins a wrong behaviour as right.

## Values recomputed

By hand or by the port: the six edge cases and the two weighted ones of `start/am_tests.rs` (the falls 2, 9.8, 2.94, 3.76 and
4.8, 2 against 3.84), its row counts, its three negligible-weight cases and the last-row case, the coupled step; Weibull's
one-ulp cell, the information that overflows, the far cell, and the shape's score at y = 2.96. All right but for the
39 above.

## Not done

Nothing built or run in Rust. The two 17-digit rows of `a_stalled_row_is_on_its_cusp_within_the_smallest_step`, and the GED
searches for a maximum, were read and not recomputed. The batch's own closing check, `quick.sh --extended`, never
finished, for batch S as well: the gate on the merged branch has to cover both.
