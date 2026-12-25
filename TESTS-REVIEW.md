**From the coordinator.** Correct the "must" points; the rest is optional. Tests and lists only: faults of the library are filed as PLAN tasks,
leave that code alone. Inputs were derived by a port in Python: where the crate differs, trust the crate and say so. Then delete this file and
commit with "Done: AC review" in the message.

# Branch n, batch AC: `git diff 63be6443d a3f5e88d4 -- crates scripts`

**Not read: batch N (amf, drift), c632533d5..63be6443d. REVIEW-h-base stops at c632533d5 and no REVIEW file covers it.**
Read: every new test file (knn, knn/rbf, regressor, classifier, window; isotonic; huber_refit), the amf, drift and calibrate edits, every
entry added or removed, and the code each entry names. Read by git; nothing was built or run but Python.

## Must

1. **scripts/mutants_tolerated.toml, `knn/rbf.rs` `solve` `replace > with >=` on `if v > best {`**: kind `tie` is false. The file defines
   it as an equality "no input can be built to reach", and this one is ordinary: the monomials' first column is all ones, and
   neighbors on a grid are at equal distances. In a Python port of `interpolate` (4 to 7 neighbors on a 5 x 5 grid, degree 1), 10 to 14%
   of the linear and unit-spaced cubic and thin-plate estimates differ. The size: at most 1.5e-13 on a plain
   grid, and where two neighbors nearly coincide (0.001 apart) up to 3e-7 on 6.3 (linear, spacing 1e5) and 2e-4 on 3.6e5
   (thin plate, spacing 1e3). No null differed in some 28,000 systems.
   **Change**: `kind = "rounding"`, and the reason: "equal pivots are ordinary (the column of ones, neighbors on a grid), and either
   order solves the same system, each to its rounding: at most 1.5e-13 apart (on 7.2) on a grid, and up to 5e-8 of the estimate where two
   neighbors nearly coincide, as far as that system's conditioning carries the last bit".

## Optional

2. isotonic/mutant_tests.rs `a_decayed_state_keeps_the_fit_of_its_decayed_rows`: the name and comment promise the fit of the decayed
   rows, but the test checks only the weights, the distinct x and that the fit rises. Compare `fy` with `min_max` over the five points'
   means at weights `0.5^age` (1e-12); the helper is in the same file. Drop the comment "A point last seen over 60 rows ago ...": every
   point is seen each 5 rows.
3. mutants_tolerated.toml, `page_hinkley_wald_exponent` `hi *= 2.0` `*= with /=`: `below-error` holds only because the original's own
   answer there is noise (roots 1.6253 and 0.7748). Keep the entry, and see library fault 1.

## The rest

- Production code changed: none, only `#[cfg(test)]` mods in huber_refit.rs, isotonic.rs, knn.rs and knn/{classifier,rbf,regressor,window}.rs.
- Tests that pin wrong behaviour: none found.
- Expected values: 29 recomputed in Python, all right. They are scipy 1.18.1's three `isotonic_regression` fits to the bit, the m_rho value,
  the refit's row counts and byte sizes, the plateau's 0.161 and its two sides, prefix weights, pass moves and terms, age runs,
  pooled means, the knn class share and relative-weight mean, the departed rows' weights 40 and 48, the kept weight of exactly 2^-1022,
  and the subnormal scale 2^-1060. The other oracles (min-max formula, spread by definition, neighbor means) share no code with the library.
- Fragile: none. The exact tests on decays use whole half-lives, where `exp2` is exact; calibrate.rs calls the pure-Rust `libm`, so the tests
  that rest on last bits of `f` read the same bits everywhere.
- The other entries hold: rbf `powers`, `mono`, `n_monomials`, `solve` `|| with &&` and both `c + 1`; `KnnRegressor::read`; window `cut_at` and
  `select`; isotonic `merge_parts`, `has_shape` (the ring's sorted rows refuse every misorder, to the bit), `pava` and both clips;
  `learn_scored`; the 8 `gram_lower` arms (same products, same order, from 0); `stops` (`R + bound >= R * bound`, so the original returns early
  there too, which is simpler than the reason given); the loop entries.
- Names and comments that do not state behaviour: 1 (item 2).

## Library faults (not to be fixed in this batch)

1. `page_hinkley_wald_exponent` returns a root where `f` is only its own rounding, in place of `None`: cap 1.778e-8, delta 2.6e-17 gives
   1.6253, and a different bracket gives 0.7748 (the entry's own figures).
2. **`knn_regressor` with `aggregation = "rbf"` withholds a well-posed estimate where the kernel's values are large.** `solve` takes a
   pivot at or below `n eps max|a|` as singular, and the largest entry is the kernel's (`r^3`), while the pivots of the monomials' block shrink as
   the kernel grows. Neighbors (0,0), (1,0), (0,1), (1,1), (2,1) times 300, y = 1, 2, 3, 5, 4, the query (0.5, 0.5) times 300,
   `kernel = "cubic"`, degree 1, `scale = [1, 1]`: null (Python port), where the exact answer, and scipy's `RBFInterpolator`, is 3.0802.
   Thin plate does the same at a spacing of 1000. It takes an explicit `scale` small beside the spacing; the default scale, the window's spread, keeps
   distances to a few units. Dividing the kernel block by its largest entry before the pivot test would mend it.
