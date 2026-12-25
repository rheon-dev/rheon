# Review of batch BT (refs/hand/a onto the wave): dist_fit/fit4, spec, bank

By git only; nothing built or run. All new tests and the five entries read, with `standardized_after` and the floor and gate rules.
The bank's drain and predict code was not read; those tests were judged against their stated rules.
Production code: `#[cfg(test)] mod` lines only.

**Must:**
1. rheon-core-dist_fit.toml, the five `standardized_after` entries (12 mutants) are not equivalent as claimed. The reason is that the
   second form is "reached only with `b` 1.0 exactly". This batch's own test `a_third_moment_near_the_largest_double_is_not_lost`
   reaches it at a = b = 0.5, with an `s3` it says a saved state can hold (`sound` asks only that it is finite).
   Eleven of the 12 are then visible. Ported to Python: SAMPLE's values times 1e-5, `s3 = 1.7e308`, `s4 = 1`, a row 1e100 from the
   mean, `lam = 1`, `w = 0.8 W`, so a = 0.556, b = 0.444. As written (S, R) = (0.2236, 1.0500). The mutants:
   R: column 22 `+` 4.309, `/` 15.62; 27 `+` 2.856, `/` 2.606; 31 `+` 3.856, `/` 2.606; 39 `/` and 43 `/` 2.494.
   S: column 62 `/` 18.11; 75 `/` -1.391; 67 `+` 1.839.
   Add that case as a test, its expected values from the definition, and delete those entries. The twelfth (`6.0 * ab * b`, column 20)
   did not move there: its term is of the size of `q`, about 1e-209. Keep it, with that reason, as tolerated.
2. Same file: the five reasons say "(see above)", but the comment they point to ("The second form of `standardized_after` ...") was
   lost in the merge onto the wave; it is in the session's branch (`refs/hand/a^2`, line 789). Any reason kept must stand alone.
   docs/TESTING.md's counts follow.

Tests, checked: the one-row and long-gap moments recomputed from the definition at 60 digits (agree to 5e-16); the fourth moment past
the largest double gives (0, 0); the drain's 0, 1, 5, 0 by hand; the held rows (26 against 12); the prediction 3.5.

Optional:
1. spec/bt_floor_tests.rs: `holt` reads no features, so its floor "at 3 features" is a case no user meets; give it none.

Names and comments that do not state the behaviour: 0.
