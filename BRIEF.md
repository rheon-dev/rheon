# Brief: find and settle surviving mutants, batch F (hunt)

This file is the session's instructions, and `survivors-f.diff` its input. Delete both in the branch's last
commit; they are not for merging.

`cargo mutants` changes one operator at a time and runs the tests; a change that no test notices is a
survivor. Each needs a test that fails when the change is made, or a proof that no input can tell the two
apart. All must be settled before release 2.3.0. CI finds survivors file by file and reaches these files
last, so this session finds them itself and settles them. A coordinator reviews this branch, merges it, and
alone runs the full gate and pushes `main`. The branch is cut from `main` of `rheon-dev/rheon`; work on it as
it is. Other sessions have other files.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## The files, in this order

Mutants to test in each: `multinomial/fit.rs` 192,
`multinomial/start.rs` 128,
`multinomial/gate.rs` 67,
`multinomial.rs` 268,
`glm/risk.rs` 291,
`glm/refit.rs` 409,
`glm/adaptive.rs` 1111;
all under `crates/rheon-core/src/`. If CI reaches a file first, the coordinating session sends its survivors.

## Finding the survivors of a file

1. Install the version CI uses, once: `cargo install --locked cargo-mutants --version 27.1.0`.
2. Run the file's mutants against its own module's tests, in parts of about 15 minutes, in the background:

   ```
   cargo mutants --in-diff survivors-f.diff --package rheon-core --file crates/rheon-core/src/multinomial/fit.rs \
     --profile mutants --baseline skip --timeout 120 --shard 0/16 \
     --output .claude/coord/survivors-f/part-0 -- --lib multinomial
   ```

   Measure the first part and choose the number of shards from it. Run the filtered tests once on the
   unmutated tree first: they must pass, and take far less than the timeout. Use one job, or two if memory and cores allow.
3. After each part add its `missed.txt` lines to `survivors-f.txt` at the root of the branch and push, with
   the parts done, so that a restart repeats nothing. A timeout is not a survivor; list it apart.
4. A mutant missed by the module's own tests may be caught by another. Before writing a test, make the
   mutation by hand and run `cargo test -p rheon-core --lib` and the integration tests that use the model
   (`-- --include-ignored`); several mutants can share one such run only if made one at a time.

## Settling them

1. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
2. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
3. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
4. Commit and push after each group of mutants or each hour, whichever is sooner. The message lists the
   mutants settled and how; mark unfinished work `(wip)`.

## Rules

- After any start or restart, fetch `vm/survivors-f` and go on from its last commit. Check with `ps` and the
  log's age that what you believe is running still is.
- Change tests only, apart from `cfg(test)` counters. If a mutant uncovers a real fault, give a failing example
  in the commit message and leave the code alone.
- Push to `vm/survivors-f` of `rheon-dev/rheon-work` only; working branches live in that private repository.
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
