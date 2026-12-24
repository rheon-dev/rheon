# Brief: settle known surviving mutants, batch H

This file is the session's instructions, and `survivors-h.txt` its input, with `strip_tests.py` as a tool. Delete all three, and `caught-h.txt`,
in the branch's last commit; they are not for merging.

`cargo mutants` changes one operator at a time and runs the tests; a change that no test notices is a
survivor. Each needs a test that fails when the change is made, or a proof that no input can tell the two
apart. All must be settled before release 2.3.0. `survivors-h.txt` lists 1436 mutants that survived an earlier
run of CI and have not been caught since; tests written later may catch some. A coordinator reviews this branch, merges it, and
alone runs the full gate and pushes `main`. The branch is cut from `main` of `rheon-dev/rheon`; work on it as
it is. Other sessions have other files.
The container may restart at any time and lose what is running or not pushed: work in small parts, push each.

**Model:** the work is done by Sonnet at high effort (a subagent, if the session runs on another model),
because nothing else would catch a weak test here. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules, oracles, style); in `docs/TESTING.md` the parts on mutation runs
and mutation traps; commits `97206bfc5` and `35fe48c66` for the pattern.

## The files, in this order

By top module: `breaks` 311, `audit` 209, `hoeffding_tree_classifier` 147, `hmm` 110, `class_metrics` 95, `arf` 83, `dependence` 58, `window` 53, `ar` 50, `sgd` 46, `corrchange` 40, `margbins` 38, `gramfit` 32, `sarima` 30, `hst` 22, `influence` 22, `shrink` 19, `ewm_moments` 15, `constraint` 10, `leaf_linear` 10, `gaps` 9, `qp` 8, `encoded_len` 4, `power_variation` 4, `realized` 3, `lib` 2, `pa` 2, `clock_span` 1, `deco` 1, `exact` 1, `root` 1;
all under `crates/rheon-core/src/`. Take a module at a time, in the list's order.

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
4. Move the caught ones to `caught-h.txt` at the root, keep those still missed in `survivors-h.txt`, and push, so that a
   restart repeats nothing.
5. A mutant missed by the module's own tests may be caught by another. Before writing a test, make the
   mutation by hand and run `cargo test -p rheon-core --lib`; several mutants can share one such run only
   if made one at a time. A test in the module's own file is still worth having, since CI runs those first.

## Settling them

1. Decide what the line is for, then test that behaviour against its definition, a closed form or
   `crate::oracle`, never a copy of the code. Test both sides of every threshold. One test for mutants of one cause.
2. Prove it: make the mutation by hand, see the test fail, restore the source, see it pass. Never commit a mutated source.
3. If no input can tell the two apart, after you have tried to find one, add an entry with the reason to
   `scripts/mutants_equivalent.toml`, in its neighbours' form. A broken fast path with an exact fallback is not
   equivalent: hold it with a `cfg(test)` counter, as `crates/rheon-core/src/glm/cost_tests.rs` does.
4. Commit and push after each group of mutants or each hour, whichever is sooner. The message lists the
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

## Two sessions, two lists (added 2026-12-24)

Two sessions were given this batch, and none has batch I. So the work is split, all of it on this branch:

- **session_01MoAsiSWkj8XUK7fudesi2j** has `survivors-h.txt`, all of it but the three files below, from the front.
- **session_01MoAsiQMY36MRJGv9c7gQWu** finishes `breaks.rs`, `pit.rs` and `factor.rs`, moves their lines out of
  `survivors-h.txt`, then has `survivors-i.txt`, which is batch I's list, from the front. Its caught lines go to
  `caught-i.txt`. It takes nothing more from `survivors-h.txt`, not from its end either.

Neither list has a file of the other. Everything else in this brief holds for both. Fetch and rebase before each push,
since both push here; the counts in `docs/TESTING.md` and the two `.toml` lists are where a rebase will meet a conflict:
keep both sides' entries and count again. The last commit deletes `survivors-i.txt` and `caught-i.txt` too; whoever
finishes first leaves the brief and the lists for the other.
