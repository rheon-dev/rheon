# u, batch DE (rls.rs). `git diff b354ae42c...refs/vm/survivors-u` (36d6cfcb5). Read whole: definition_tests.rs, the list; rls.rs from line 715 to the tests; own_size.rs's `after`, `after_late`, `resize_due`; task-1039's diff of rls.rs and own_size.rs.
Kind 1: none. Kind 2: none (faer's LU on sums formed by hand). Kind 3: none.

- must: mutants_equivalent, `Rls::resize`, `root > 0.0` to `>=`: true on any stream of rows in their place, but the reason is not a proof and is false as written ("at any weight and delta a double holds"). delta 1e-280, t 1e-62, sized 1e100, m 1e-100 passes `resize_due` (1e-2 against 1e-3) and `delta * t` is 0. What excludes it is that the held weight is at least the old rows' faded: `m rows >= (t / t_s) sized`, so `sized / m <= rows / t`, and the test then needs `sqrt(delta) > 1e-3 / sqrt(rows)`. A prior never sized by a row has sized = 1 and `sized / m <= 1e100`, which leaves the product above 1e-206. Write that. A state file made by hand can still tell the two apart. Rows learned late: not derived.
- must (merge): leave out caught-de.txt and survivors-de.txt. TESTING.md's count (2375 = 2371 + 4) will need redoing.
- The other three entries are true. `downdate`: rii = 0 makes squares = -zi^2, refused by the first test. `delta_r > 0`: a root of 0 has returned. `solve_gram_in`: `i * 1` adds `r_ii * 0`, which is 0 as the factor is finite; say "finite". optional
- definition_tests.rs, the_solves_read_the_factor: "The middle and last directions have no pivot" is of a model with two directions; only the last has none. optional
- the_prior_follows_the_rows_mean_weight...: asks that the prior be re-sized on every row, where the rule re-sizes only past a share of the noise. True of this stream with 25 times to spare at the closest row; say so in the doc. optional
- Not of the batch: in rls.rs `#[inline(never)]` and the doc lines above `downdate` belong to `fold`, which has lost them (`downdate` was put in between). optional

Fragile: none.

Under task-1039-small-faults. The branch now stands at 6faf0cad4, not 99cd185b2; I read 6faf0cad4.
- Does not hold: a_downdate_to_a_zero_pivot_is_refused. `downdate` takes a sixth argument, `rows`, and returns `TakenOut`, so the file does NOT COMPILE, and with it every rheon-core unit test. Its claim changes too: a pivot of 0 is `TakenOut::Unresolved`, after which `resize` sets the factor to the prior alone. Write `assert_eq!(downdate(.., 0, 1.0), TakenOut::Unresolved)`; the factor is still untouched.
- Hold by reading: all the others. a_prior_past_the_doubles... keeps sized = 1 (the root is not finite before the new branches); the_prior_follows... has no step under half of m and no pivot near its rounding.
- List: `downdate`'s entry names a line that is gone, and `rii > 0.0` to `>=` is no longer equivalent there (rii = 0: Refused against Unresolved). Drop it and add a test: r = [0], z = [1] gives `Refused`. The other three lines are there.
- rls.rs's `mod` lines conflict.
Recomputed: the mean and size over 40 rows, the due ratio (25.7 at the least), row 12's coefficients and leverage (.0212059), the constrained variance by the null space (.00892874, .00476018), the solve (5.39), Kish 1.6, the penalty 13.9955, sizes (2, 1) and (1, .5).
Kind 6: 1.
