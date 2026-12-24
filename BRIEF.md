# Brief: tests for surviving mutants, batch C

This file is the session's instructions. Delete it in the branch's last commit; it is not for merging.

`cargo mutants` on commit `bf979427b` changed one operator at a time in `crates/rheon-core` and found
changes that no test notices. Each needs a test that fails when the change is made, or a proof that no
input can tell the two apart. A coordinator reviews this branch and merges it; it alone runs the full gate
and pushes `main`. Work on the branch as it is. Batch A is merged in; batch C is below.

**Model:** the work is done by Sonnet at high effort (a subagent), because nothing else would catch a weak
test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## One source file at a time

1. After any start or restart, fetch `vm/survivors-a` and go on from its last commit; the messages say what
   is done. Check with `ps` and the log's age that what you believe is running still is.
2. Find each mutant in the current source. The line numbers are of `bf979427b` and have moved; the function
   and the operator identify it. If the code is gone, say so.
3. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
4. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
5. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
   Where two forms agree in exact arithmetic, look at the edges the arm is for (a mean at 0 or 1, overflow,
   underflow) before calling it equivalent.
6. Commit and push after each file or each hour, whichever is sooner. The message lists the mutants settled
   and how; mark unfinished work `(wip)`.

## Rules

- Change tests only, apart from `cfg(test)` counters. If a mutant uncovers a real fault, give a failing example
  in the commit message and leave the code alone.
- Push to `vm/survivors-a` of `rheon-dev/rheon-work` only. No pull request, no change under `.github/`, no `cargo mutants`.
- Source files stay under 260,000 bytes: put new tests in a file of their own beside the model.
- Test names and comments state the behaviour.
- Ask the owner nothing: write "Question:" in the commit message and go on with the next file.
- Compile only what is needed (`cargo test -p rheon-core --lib <filter>`), in the background, with a log.
  Hand-mutation checks rebuild faster with `cargo test --profile mutants`.
- Commit messages name no AI model.
- When all files are done, run `scripts/quick.sh --extended --base <last pushed base>` (build the extension
  first with `maturin develop --profile dev-wheel` if the static checks need it), `cargo fmt --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` on the last commit. If restarts keep that from
  finishing, say so in a last commit message, with what did pass.
- Finish with a summary in the last commit message: settled, equivalent, faults found, not checked.

## Batch C: `crates/rheon-core/src/family.rs`

Lines are of `bf979427b`; "to" gives the change.

- `allowed_links`: 334 first `==` to `!=`; `&&` to `||`; second `==` to `!=`
- `mean_with`: 540, 542, 548, 549 `>` to `>=`; 548 match guard `eta > 0.0` to `true`
- `fisher_weight_with`: delete match arm at 587 (Poisson, Identity), 588 (Poisson, Sqrt), 589 (Gamma, Identity),
  590 (Binomial, Identity), 591 (NegativeBinomial, Identity); 589 `*` to `+`; 592 `/` to `%` and `*`;
  592 `*` to `+` and `/`; 592 `+` to `*` and `-`; 594 match guard `self.power == 3.0` to `false` and to `true`
- `working_with`: delete match arm at 669 (Poisson, Identity), 673 (Gamma, Identity), 677 (Binomial, Identity),
  681 (NegativeBinomial, Identity); 685 match guard `self.power == 3.0` to `false` and to `true`; 685 `==` to `!=`
- Also `mean_with` 548 match guard and `working_with` 685 `==` to `!=`, which the coordinating session
  listed here.

A deleted arm falls through to a general formula. Where the two agree in exact arithmetic, look at the edges
the arm is for (a mean at 0 or 1, overflow, underflow) before calling it equivalent; statsmodels' and the
textbook weights `1 / (V(mu) g'(mu)^2)` are the definition.
