# The Python bindings' mutants: shards 7, 8, 9 of 12

Model: opus medium, because the runner decides the verdicts and the tests to write are small.

Every mutant of `crates/rheon-py` has to be settled before 2.3.0. `scripts/py_mutants.py`
runs them (read its docstring first; it is committed on this branch). Tests, verdict
files and mutant lists only: change no library code.

**Before the first shard.** Do `uv sync` and build nothing by hand. Recording which test
enters which function takes 90 minutes and is the same for everyone on these sources: do
not repeat it. Rheon 14 is to push it to `vm/survivors-o` as `tests.json.gz`, in a commit
whose subject starts "Reach map". Fetch that branch every five minutes; meanwhile build
the binaries the way `ready()` does (`tests/cargo_build.py --out
target/py-mutants/binaries`, about 16 min). When it is there, unpack it to
`target/py-mutants/tests.json` before the first `run` (do not commit it), and check that the run says no
or few test files are to baseline. If it is not there after 40 minutes, run without it.

1. Run your shards one after another, `--jobs 4`, each to its own verdict file:
   `.venv/bin/python scripts/py_mutants.py run --shard I/12 --jobs 4`. Same line again
   after a stop. Never run another session's shards.
2. Push at least every 20 minutes, `(wip)`, with the verdict files and the rate.
3. Settle each `missed`, `timeout` and `error`:
   - write a Python test that fails on it and passes without it, asserting what the user
     is promised (the docstring, the guide, an independent computation), never the code's
     own arithmetic copied. Put it in a `tests/test_*.py` that fits, or a new one; do not
     edit helper modules in `tests/` (that voids the record of what each test enters).
     Rerun with `--again missed,timeout` so that the verdict file holds the catch;
   - or show that no input can tell it apart (`same_program` in the verdict is proof;
     else a reason in one or two sentences) and list it under "Equivalent" in the last
     commit's message with file, function, mutation and reason;
   - or, code no test can reach: say so and why, under "Unreached". If the code is dead,
     say that: the coordinator decides on removing it.
   A fault you find in the library: do not fix it; describe it with a repro in a commit
   whose subject starts "Fault:".
4. Checks at the end: the new tests on the unmutated build, `ruff`, `mypy`,
   `tests/test_mutants_report.py`, the static tests of `scripts/quick.sh`.
5. Last commit, subject "Done: py shards 7, 8, 9": counts by verdict, tests added, the
   Equivalent and Unreached lists. Delete this file in it.
