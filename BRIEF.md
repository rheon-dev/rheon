# Brief: tests for surviving mutants, batch B

This file is the session's instructions. Delete it in the branch's last commit; it is not for merging.

`cargo mutants` on commit `bf979427b` changed one operator at a time in `crates/rheon-core` and found
changes that no test notices. Each needs a test that fails when the change is made, or a proof that no
input can tell the two apart. All must be settled before release 2.3.0. A coordinator reviews this branch,
merges it, and alone runs the full gate and pushes `main`. The branch is cut from `main` of `rheon-dev/rheon`; work on it as it is. Another session has the other batch.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## Scope changes (from the reviewing session, after the bandit tests)

1. `crates/rheon-core/src/family.rs` (both mutants) is left out: another session has that file.
2. After batch B, with the same rules (lines of `bf979427b`):
   - `crates/rheon-core/src/expectile.rs`: `Expectile::slide` 2640 `*` to `+` and to `/`;
     `Expectile::step_row` 2983 `+` to `*` and to `-`; 3000 `+` to `*`; 3005 `+` to `*`.
   - `crates/rheon-core/src/ftrl.rs`: `unsolved_fit_bytes` 1416 delete `!`. Leave the two mutants at
     1643 (`step_row_into`) alone: a coming merge rewrites that line.

## One source file at a time

1. After any start or restart, fetch `vm/survivors-b` and go on from its last commit; the messages say what
   is done. Check with `ps` and the log's age that what you believe is running still is.
2. Find each mutant in the current source. The line numbers are of `bf979427b` and have moved; the function
   and the operator identify it. If the code is gone, say so.
3. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
4. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
5. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
6. Commit and push after each file or each hour, whichever is sooner. The message lists the mutants settled
   and how; mark unfinished work `(wip)`.

## Rules

- Change tests only, apart from `cfg(test)` counters. If a mutant uncovers a real fault, give a failing example
  in the commit message and leave the code alone.
- Push to `vm/survivors-b` of `rheon-dev/rheon-work` only; working branches live in that private repository. No pull request, no change under `.github/`, no `cargo mutants`.
- Source files stay under 260,000 bytes: put new tests in a file of their own beside the model.
- Test names and comments state the behaviour.
- Ask the owner nothing: write "Question:" in the commit message and go on with the next file.
- Compile only what is needed (`cargo test -p rheon-core --lib <filter>`), in the background, with a log.
- When all files are done, run `scripts/quick.sh --extended`, `cargo fmt --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` on the last commit. If restarts keep that from
  finishing, say so in a last commit message, with what did pass; the coordinator will run it.
- Finish with a summary in the last commit message: settled, equivalent, faults found, not checked.

## The mutants (line at `bf979427b`, change)

`hold_row_age` appears in several models with the same condition: settle it with one idea, applied to each.

`crates/rheon-core/src/bandit.rs`
- `EquiState::arm_weight_at`: 807 `<` to `<=`, to `==`
- `step_row_into`: 1553 `/` to `%`, to `*`
- `hold_row_age`: 1595 `>` to `>=`; `&&` to `||`; `<` to `<=`

`crates/rheon-core/src/ewridge.rs`
- `StepPrior::clear`: 1027 body to `()`
- `EwRidge::capped`: 1635 `||` to `&&`
- `EwRidge::solve_prior_combo_into`: 2866 `==` to `!=`; 2878 `+` to `*`; 2885 `&&` to `||`; in 2886, column 25 `&&` to `||`, column 29 delete `!`, column 39 `||` to `&&`, column 42 delete `!`; 2912 `>` to `>=`
- `EwRidge::fit_has_shape`: 3648 `&&` to `||`; `>` to `>=`
- `EwRidge::absorb_late_row`: 4094 `/` to `%`
- `hold_row_age`: in 5758, column 70 `&&` to `||`, column 77 `>` to `>=`, column 83 `&&` to `||`, column 90 `<` to `<=`

`crates/rheon-core/src/ewcov.rs`
- `EwCov::scale_weight`: 2043 `>` to `>=`; `&&` to `||`

`crates/rheon-core/src/expectile.rs`
- `Refit::age_weights`: 868 `||` to `&&`; 877 `*` to `+`, to `/`
- `Refit::scaled_weight`: 891 `&&` to `||`; 896 `*=` to `+=`, to `/=`
- `Expectile::refit_give_up`: 2086 body to `()`

`crates/rheon-core/src/family.rs`
- `Family::mean_with`: 548 match guard `eta > 0.0` to `true`
- `Family::working_with`: 685 `==` to `!=`
