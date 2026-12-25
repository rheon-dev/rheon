# Mutants of the Python bindings: a runner, and a pilot (not for merging as it stands)

`crates/rheon-py` has 3,949 mutants and none was ever run: `cargo mutants` runs Rust tests only, and this crate is tested by `tests/*.py` through the built extension. All must be settled before 2.3.0,
each caught by a test or listed with a proved reason. Batch ES is received; this is a new job.

**Model:** Opus at high effort for the runner (a runner that lies reads every mutant as caught); Sonnet at high effort for the pilot's tests.

## 1. The runner, `scripts/py_mutants.py`
- The mutants come from `cargo mutants --list --json --diff -p rheon-py` (27.1.0): apply one diff to a scratch copy, never to the checkout; build the extension as cheaply as gives the same behaviour
  (one kept target directory, incremental, the lightest profile whose tests pass; place the library where a scratch copy of the package imports it, without maturin if that is faster); run the Python
  tests chosen for it; put the source back; next.
- Verdicts: caught (name the failing test and keep its message), missed, unviable (does not compile), timeout. **A build that did not take effect must not read as caught or missed**: check that the
  library changed and is the one imported. An import error or a crash of every test is caught only if the unmutated build passes the same command.
- Tests in order of likely kill: those that name the function's Python method first, stop at the first failure, then the wider files, then, for one still missed, every test that is not soak or oracle grid.
- Many mutants are other values of one return type (1,297 of `PyModelBank::__reduce__` alone, 583 of `last_clocks`, 199 of `close_floors`). Do not infer one from another: each is built and run. If the
  build is the cost, putting many into one build behind an environment variable read at the call is welcome, provided the unmutated path is the same code and a sample of 30 run one at a time gives the same verdicts.
- Resumable: one line a verdict in a file that is pushed; shards by `--shard i/n`; one or two jobs, whatever memory allows.

## 2. The pilot
`gbdt.rs` 158, `gw_metrics.rs` 53, `class_metrics.rs` 28, and 40 drawn at random from `lib.rs`. Report seconds a mutant for the build and for the tests, the shares of each verdict, and what the rest
(about 3,700) would take on one session. Then settle the pilot's missed ones: tests in Python, in files of their own, each seen to fail on its mutant, with expected values from the documentation or a library and
no arithmetic copied from the code.

Push the runner as soon as it gives its first true verdicts: "Runner ready" at the head of that commit's message, with the rate. Other sessions start from it, so say in its docstring how to run a shard. Push at
least every 30 minutes, `(wip)` until done. Delete this file in the last commit, "Done: py pilot". Questions: "Question:" in a commit message, and go on.
