**From the coordinator.** Correct the "must" points; the rest is optional. Tests and lists only: faults of the library are filed as PLAN tasks,
leave that code alone. You run on x86-64: measure the four `solve_kept` entries there, at 255, 256 and 257 right-hand sides and more, and keep them as equivalent only if every bit agrees. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so. Then delete this file and
commit with "Done: AX review" in the message.

# REVIEW-f2: batch AX (sarima, solve), `11f7ce7e2..c43c5a315`, and what REVIEW-f left unread

`core/` is `crates/rheon-core/src/`. `eq` is `scripts/mutants_equivalent.toml`, `tol` is `scripts/mutants_tolerated.toml`. Nothing was built.

## Batch F's corrections
All in: the ten strip loops and `tri_strip -> 0` have `loop` entries in `tol`, and the two comments on weights under `WEIGHT_FLOOR` are added.
The `n_rows <= 2 * k` test is left as asked (PLAN 1020). BRIEF.md, strip_tests.py and the survivors list are gone from the tip.

## 1. Production code changed
None. `sarima.rs` and `solve.rs` each gain a `#[cfg(test)] mod mutant_tests;`.

## List entries

**A. must. eq, `solve_kept`, line `if m < 2 * TILE && l.nrows() > SMALL_SOLVE {`: four of its nine entries: `&&` to `||`, and `<` to `==`, `>`, `<=`.**
- These four send a solve of 256 or more right-hand sides to one faer call, where the code cuts it into bands. The reason says "the same bits" on every machine.
  `core/pieces.rs` (module docs) says that on x86-64 a tile has not been measured to sum as the whole does, and "may differ in the last place". The reason contradicts it.
- The shape is reachable: `hawkes.rs` `solve_into` solves `p = 1 + n u` rows by `n` columns, so 256 nodes or more; a sandwich of 256 or more features solves `p x p`.
  Both have order above 128, where faer does not first split the columns itself.
- The tests in place stop short of it: `many_right_hand_sides_solve_as_each_alone` goes to order 16 and 48 columns.
- Not shown: an input whose bits differ. The entry is unproved on x86-64, not refuted.
- Change: move the four to `tol`, kind `rounding`, with this reason and a size measured on x86-64 at order 257 with 256 and 300 columns
  (one faer call against `solve_in_place`, largest difference relative to the solution). If they agree to the bit there, keep them in `eq` and give that measurement.
- The other five on that line (`*` to `+`, `*` to `/`, and `>` to `==`, `<`, `>=`) stay: they only choose between two calls of the same faer solve on one band, or between
  `small_solve` and faer's base case at order 4 or less, which I compared line by line in faer 0.24.4. Their shared reason should drop "bands past `2 * TILE` columns".

Every other added entry was read against the source, and no input was found that breaks it:
- `square_product` `+=` to `-=`: holds to the bit, signs of zero included, since a sum that starts at `+0.0` never ends at `-0.0` in either form.
- `constrain_into` `*=` to `/=`, the three `Clone`s, `inverse_trace`, `factorize_shrunk_plus_into`, `inverse_diagonal_columns`: hold.
- `tol` `state_bytes` (`sq + 1` to `sq * 1`, column 46): holds beyond the three measured specs. Counting names and headers by hand, the 96 and 64 bytes leave over 40 a target, against 9.
- `tol` `refactor_with`'s two loops: endless as said.

## 2 to 5. Tests
No `must`.
- core/solve/mutant_tests.rs:299 `a_saved_factor_loads_as_it_was` | 6 | optional | The doc says a factor no fit could have made is refused; that is tested in `a_damaged_jitter_is_refused` (:506). Cut the clause.
- core/solve/mutant_tests.rs:445 `a_norm_estimate_is_the_largest_columns` | 6 | optional | The doc says "never above it", which nothing asserts. Cut it, or assert `estimate <= norm` on the matrices of :468.
- Kind 2: none. Kind 3: none. Kind 4: none.

## Recomputed in Python or by hand
- Solve: the rank-one sum's second pivot is negative with and without fusing (-5.3e-15 and -4.8e-15), so attempt 1 on every machine; jitters 7.5e-12, 2.5e-12, 1e-12 and 3e-12 (`1e-12 * 3.0 == 3e-12`),
  the `[4, -3e-9]` ladder, the mean by parts 1e308; the pivot 1e-4; the five equilibrated inverse norms with a port of the estimator (exact to 2e-16; the closest choice of a column that matters is 2.4e-3 apart, so no tie);
  the condition numbers behind the 1e-9 and 1e-7 tolerances (at most 526, and 1.4e5 for the large step); overflow and underflow of the two one-by-one moves; the four `sum_squares` cases.
- Sarima: parameter counts 12 and 12; states and depths of the four seasonal cases; 9 and 17 bytes; `9 (2 + k)`; 9 coefficients; `sigma2 / 0.19`; the packed means; the slot's variance 2; the white noise's threshold rounding to 0 at 1e-310.

## Left unread by REVIEW-f
- `glm/adaptive.rs`: the seven tests of it (glm/survivor_tests.rs from :919) and `adaptive_check`, `sliding_check` read. Expected values come from the families' definitions and `oracle::solve`; sound.
  No list entry names the file. The branch ran `cargo mutants` on shard 0 of 11 only, so whether the rest are all caught is not known from reading. Optional: one full run of that file.
- `survivors-ax.txt` and `strip_tests.py` are deleted at the tip and were not read.

## Library
- optional, minor: `Sarima::state_bytes` (core/sarima.rs:938) adds and multiplies the orders without saturating, where the lines around it saturate. An order of 2^61 panics there in a debug build; by reading, a release build still refuses it by its lag ceiling. Use `saturating_*`.

## Not read
The bodies of `sarima/est.rs`; private-gemm-x86's kernels (hence A's "not shown"); `solve.rs` away from the functions the tests and entries name.
