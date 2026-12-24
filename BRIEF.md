# Brief: settle known surviving mutants, batch AA

This file is the session's instructions, and `survivors-aa.txt` its input, with `strip_tests.py` as a tool. Delete all three, and `caught-aa.txt`,
in the branch's last commit; they are not for merging.

`cargo mutants` changes one operator at a time and runs the tests; a change that no test notices is a
survivor. Each needs a test that fails when the change is made, or a proof that no input can tell the two
apart. All must be settled before release 2.3.0. `survivors-aa.txt` lists 805 mutants that the tests of their
own module did not catch in a sweep of `main` on 2026-12-24. Tests this branch holds since may catch some: run the list first. A coordinator reviews this branch, merges it, and
alone runs the full gate and pushes `main`. The earlier batches of this branch are received; keep their tests as they are. Twenty-five other sessions have other files.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## The files, in this order

By top module: `bocpd` 126, `ewridge` 273, `expectile` 196, `ftrl` 108, `gaps` 39, `family` 21, `exact` 4, `encoded_len` 16, `class_metrics` 7, `constraint` 6, `clock_span` 4, `comp` 3, `ewlagcov` 2;
all under `crates/rheon-core/src/`. Take a module at a time, in the list's order. Line numbers are those of `main` at 0ab74ae5b.
`bocpd` is the module you have just settled: leave out what `caught-i.txt` and the two `.toml` lists hold already.
`ewridge` has gone to another session (2026-12-24): leave its 273 lines out, and delete them from `survivors-aa.txt`.
`survivors-aa2.txt` holds 145 more, found by the sweep since, mostly in `ftrl`, `gaps` and `exact`: they are this batch's too.

## Which still survive

1. Once: `cargo install --locked cargo-mutants --version 27.1.0`.
2. For each module make a copy of the tree without the unit tests the run never selects, which cuts a build from
   about 45 s to 10 s: `python3 strip_tests.py /tmp/copy-NAME '^NAME(::|$)'` (its head says how it chooses). The copy's
   `cargo test -p rheon-core --profile mutants --lib -- NAME::` must pass; its time sets the limit below.
3. Run the listed mutants there, at most 100 a run, in the background, one `--re` for each line of the list, escaped
   and anchored (`re.escape` in a short script):

   ```
   cargo mutants --dir /tmp/copy-NAME --package rheon-core --file crates/rheon-core/src/FILE --re '^LINE$' ... \
     --profile mutants --baseline skip --timeout 120 -j 2 --cargo-arg=--lib --output /tmp/out-NAME -- NAME::
   ```

   Two jobs, no more: four run out of memory, and a build killed for memory reads as "unviable". cargo-mutants may add
   a few "delete field" mutants nobody asked for; pass over them.
4. Move the caught ones to `caught-aa.txt` at the root, keep those still missed in `survivors-aa.txt`, and push, so that a
   restart repeats nothing.
5. A mutant missed by the module's own tests may be caught by another. Before writing a test, make the
   mutation by hand and run `cargo test -p rheon-core --lib`; several mutants can share one such run only
   if made one at a time. A test in the module's own file is still worth having, since CI runs those first.

## Settling them

1. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
2. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
3. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A tie, a difference by rounding or below the computation's own
   error, or a loop made endless goes to `scripts/mutants_tolerated.toml` with its measured size. Correct the counts in
   `docs/TESTING.md` and run `tests/test_mutants_report.py`. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
4. Commit and push after each group of mutants and at least every 30 minutes, whichever is sooner. The message lists the
   mutants settled and how, and the minutes taken; mark unfinished work `(wip)`.

## Rules

- After any start or restart, fetch `vm/survivors-h` and go on from its last commit. Check with `ps` and the
  log's age that what you believe is running still is.
- Change tests only, apart from `cfg(test)` counters. If a mutant uncovers a real fault, give a failing example
  in the commit message and leave the code alone.
- Push to `vm/survivors-h` of `rheon-dev/rheon-work` only; working branches live in that private repository.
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
