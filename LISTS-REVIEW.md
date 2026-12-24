# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **wrong** `streampca.rs` `orthogonalize_rows_with_norms`: `replace > with >=` on `if beta_new > start[r] {`. A tie can be built: u = SQRT_2 * 2^-52, orthogonalize_rows(&mut [u, 1, u, -1], 2, 2). The 45-degree turn gives row 1 squared length exactly 2^-102 = (k eps)^2 |r|^2. Original retires row 1 to [0, 0]; mutant keeps [2^-51, 0] (python port of both).
- **wrong** `streampca.rs` `orthogonalize_rows_with_norms`: `replace > with >=` on `if alpha_new > start[p] {`. A tie can be built: u = SQRT_2 * 2^-52, orthogonalize_rows(&mut [u, 1, -u, 1], 2, 2). The 45-degree turn gives row 0 squared length exactly 2^-102 = (k eps)^2 |r|^2. Original retires row 0 to [0, 0]; mutant keeps [2^-51, 0] (python port of both).
