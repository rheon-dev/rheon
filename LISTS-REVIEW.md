# A second reading of your entries on the two lists

A second reader read every entry you added to `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`; those not named here stand.
For each `wrong`: check the input against the crate; if it tells the two apart, take the entry off the list and write the test; if it does not, keep the
entry and write into its `why` what rules the input out. `move`: to the other list or kind. `reason`: correct the `why`. `columns` missing: add them,
and see that the twin on the same line is caught. `fault`: leave the code, it is filed. Do this before the rest of your batch, then delete this file.

- **reason** `ewcov.rs` `EwCov::flush_riding`: `replace < with <=` on `for ((i, mi), lo) in self.m.iter_mut().enumerate().zip(self.m_lo.iter_mut()) {
            if a < crate::comp::FORGOTTEN {`. The edge is easy to build: a history of weight 1 and a block of weight 2^52-1 make the share exactly 2^-52. The difference is not a last bit (as `update_by`'s: a mean of 256 against 223.04). Tolerate it because the mutant's form is the nearer one there, so a test that kills it would pin the worse answer.
- **reason** `ewcov.rs` `EwCov::update_by`: `replace < with <=` on `if b > 0.0 && a < crate::comp::FORGOTTEN {`. Weights 1 then 2^52-1 give a share of exactly 2^-52. With x 1e18 then 1 the original's mean is 256 and the mutant's 223.04, the exact value: 15%, no last bit. Tolerate it because a test that kills it would pin the worse answer, not because no input reaches it.
- **reason** `ewcov.rs` `EwCov::update_mean_only`: `replace < with <=` on `.map(|((&xi, &mi), &li)| crate::comp::dev(xi, mi, li)),
            );
            if a < crate::comp::FORGOTTEN {`. As `update_by`'s: weights 1 then 2^52-1 reach the edge exactly (x 1e18 then 1: 256 against the exact 223.04). Tolerate it because the mutant's form is the nearer one there, not because no input reaches it.
- **wrong** `ewcov.rs` `EwCovModel::read_tail_into`: `replace > with >=` on `head[1] = if p.trace > 0.0 {`. `EwCovModel` with pca 1 over two equal features that jitter, 1 + ε·(i mod 3): each variance reads 0 (`comp::resolved`) while their co-moment keeps 3e-32, so the trace is 0 and the matrix is not. The eigenvalue is about 3e-32: original `head[1]` NaN, mutant +inf.
