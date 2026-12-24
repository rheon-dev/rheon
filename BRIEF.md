# Brief: settle known surviving mutants, batch AF

This file is the session's instructions, and `survivors-af.txt` its input, with `strip_tests.py` as a tool. Delete all three, and `caught-af.txt`,
in the branch's last commit; they are not for merging.

`cargo mutants` changes one operator at a time and runs the tests; a change that no test notices is a
survivor. Each needs a test that fails when the change is made, or a proof that no input can tell the two
apart. All must be settled before release 2.3.0. `survivors-af.txt` lists 493 mutants that no test of their own
module caught in a sweep of `main` on 2026-12-24; tests of other modules, the integration tests, or tests written since may catch some. A coordinator reviews this branch, merges it, and
alone runs the full gate and pushes `main`. The earlier batches of this branch are merged or queued. The branch is cut from `main` of `rheon-dev/rheon`; work on it as
it is. Other sessions have other files.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## The files, in this order

`ewridge.rs` 275,
`ewridge/evidence.rs` 96,
`ewridge/bounded.rs` 46,
`ewridge/prior.rs` 46,
`ewridge/bread_penalty.rs` 24,
`ewridge/unread.rs` 6;
all under `crates/rheon-core/src/`. Take a file at a time. Line numbers are those of `main` at 0ab74ae5b. No other session has `ewridge`. Put new
tests in files of your own, named `sweep_af_*_tests.rs`. The earlier batches of this branch are received; keep their tests as they are.

`ewridge` is a decayed ridge regression, so strong oracles exist: the normal equations solved by `crate::oracle`'s LU, scikit-learn's and
statsmodels' weighted fits (values written into the test with the call that made them), and an optimum's own conditions for the bounded fits.
The bounded solver itself (`qp.rs`) is being rewritten elsewhere: test what `ewridge/bounded.rs` hands to it and takes from it, not its steps.
If the closing checks of the last batch are still running, let them finish and push their result; start this batch beside them.

## Which still survive

**Do not run `cargo mutants` or install it, unless the owner has said yes to it in your session.** Work by hand:

1. Leave out what this branch's earlier batches settled: move those lines to `caught-af.txt` at the root first.
2. Take the list a function at a time. Make each mutation by hand and run the module's own tests
   (`cargo test -p rheon-core --profile mutants --lib -- NAME::`). Where one fails, the mutant is caught already: move
   its line to `caught-af.txt`. Where none does, it needs a test.
3. A copy of the tree without the other modules' unit tests builds in about 10 s instead of 45 s:
   `python3 strip_tests.py /tmp/copy-NAME '^NAME(::|$)'` (its head says how it chooses). Make the mutations there.
4. Push the two lists with each group of tests, so that a restart repeats nothing.

A mutant no unit test catches may still be caught by an integration test (`crates/rheon-core/tests/`: `golden`,
`model_contract`, `state_fixtures`, `held_values` and those named for the module). Do not run those for each mutant: a test in
the module's own file is wanted anyway, since those run first.

## Settling them

1. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
2. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
3. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A tie, a difference by rounding or below the computation's own
   error, or a loop made endless goes to `scripts/mutants_tolerated.toml` with its measured size. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
4. Commit and push after each group of mutants or each hour, whichever is sooner. The message lists the
   mutants settled and how, and the minutes taken; mark unfinished work `(wip)`.

## Rules

- After any start or restart, fetch `vm/survivors-a` and go on from its last commit. Check with `ps` and the
  log's age that what you believe is running still is.
- Change tests only, apart from `cfg(test)` counters. If a mutant uncovers a real fault, give a failing example
  in the commit message and leave the code alone.
- Push to `vm/survivors-a` of `rheon-dev/rheon-work` only; working branches live in that private repository.
  No pull request, no change under `.github/`.
- Source files stay under 260,000 bytes: put new tests in a file of their own beside the model.
- Test names and comments state the behaviour.
- Ask the owner nothing: write "Question:" in the commit message and go on with the next group. The
  coordinating session, "polars-online", reads the branch every 20 minutes. It answers in this file, and may
  change the list of files here.
- When all files are done, run `scripts/quick.sh --extended`, `cargo fmt --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` on the last commit. If restarts keep that from
  finishing, say so in a last commit message, with what did pass; the coordinator will run it.
- Finish with a summary in the last commit message: settled, equivalent, timeouts, faults found, not checked.
