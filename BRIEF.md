# Brief: find and settle surviving mutants, batch FD

This file is the session's instructions, and `survivors-fd.txt` its input, with `strip_tests.py` as a tool. Delete all three, and `caught-fd.txt`,
in the branch's last commit; they are not for merging.

`cargo mutants` changes one operator at a time and runs the tests; a change that no test notices is a
survivor. Each needs a test that fails when the change is made, or a proof that no input can tell the two
apart. All must be settled before release 2.3.0. `survivors-fd.txt` lists 76 mutants that NO run has
tested yet, so most of them will be caught by the tests in place: this session finds the survivors itself, by the steps
below, then settles them. Measure the first run and choose the size of the next from it, at about 15 minutes a run. A coordinator reviews this branch, merges it, and
alone runs the full gate and pushes `main`. The earlier batches of this branch are received; keep their tests as they are. Twenty-five other sessions have other files.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## The files, in this order

`rheon-core/src/ensemble/bagging.rs` 10, `rheon-core/src/sgt.rs` 6, `rheon-core/src/ensemble/boosting.rs` 6, `rheon-core/src/bocpd.rs` 6, `rheon-core/src/tobit/refit.rs` 4, `rheon-core/src/robust/quantile_level.rs` 4, `rheon-core/src/marglag.rs` 4, `rheon-core/src/dependence.rs` 4, `rheon-core/src/dcc.rs` 4, `rheon-core/src/warmup.rs` 3, `rheon-core/src/huber_refit.rs` 3, `rheon-core/src/rcf.rs` 2, `rheon-core/src/ordinal.rs` 2, `rheon-core/src/model.rs` 2, `rheon-core/src/glm.rs` 2, `rheon-core/src/breaks.rs` 2, `rheon-core/src/window.rs` 1, `rheon-core/src/stats/signed/level.rs` 1, `rheon-core/src/power_variation/series.rs` 1, `rheon-core/src/philox.rs` 1, `rheon-core/src/multinomial/start.rs` 1, `rheon-core/src/health_ks.rs` 1, `rheon-core/src/hat/regressor.rs` 1, `rheon-core/src/hat/classifier.rs` 1, `rheon-core/src/ewm_moments.rs` 1, `rheon-core/src/ensemble/krls_member.rs` 1, `rheon-core/src/dynamic_factor.rs` 1, `rheon-core/src/bocpd/span.rs` 1;
all under `crates/rheon-core/src/`. Take a module at a time, in the list's order. Line numbers are those of this branch, which now stands on the merged branch at c09f8d99f: fetch and reset to it before you start. Other sessions may have settled known survivors in
these modules: none is in this list. Put your tests in files of your own.
These are the 'delete field' mutants: a field of a struct literal is left out and `..Default::default()` or the like fills it. Earlier briefs told every session to pass over them, which was the coordinator's mistake, so most were never run. Many will not compile (unviable) or fall to the tests in place; say which. One whose field already holds its default at that place is equivalent only if no path reaches it with another value: prove it or write the test. A mutant whose text is already in `scripts/mutants_equivalent/` or `scripts/mutants_tolerated/` needs only a check that the reason still holds and that it is the same place. Another session has the other mutants of glm.rs, ordinal.rs, marglag.rs, ensemble/ and spec/pinned.rs, in test files of its own: keep to yours. New test files end in
`_tests.rs`.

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

   Two jobs, no more: four run out of memory, and a build killed for memory reads as "unviable". A "delete field" mutant counts like any other: settle every one
   you see, on your list or not.
   **A run is worth something only if its tests ran.** Two filters after `--`, or a misspelt one, make cargo test refuse or run
   nothing, and every mutant then reads as caught or as missed. Run the same command without a mutant first and see the number
   of tests; afterwards no log of a caught mutant may lack a failing test (`grep -L 'test result: FAILED' .../log/*`).
4. Move the caught ones to `caught-fd.txt` at the root, keep those still missed in `survivors-fd.txt`, and push, so that a
   restart repeats nothing.
5. A mutant missed by the module's own tests may be caught by another. Before writing a test, make the
   mutation by hand and run `cargo test -p rheon-core --lib`; several mutants can share one such run only
   if made one at a time. A test in the module's own file is still worth having, since CI runs those first.

Look at the list before you run it: many mutants of one function that replace its whole return value fall to one test that states the
value. Write that test first, prove it on a sample, and say how the rest follow.

## Settling them

1. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
2. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
3. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent/<crate>-<module>.toml` (one file a module on the merged branch; `rheon-core-dynamic_factor.toml` here), in its neighbours' form. A tie, a difference by rounding or below the computation's own
   error, or a loop made endless goes to the file of the same name in `scripts/mutants_tolerated/` with its measured size. Correct the counts in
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
