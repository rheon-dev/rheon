<!-- kind: reference -->
# Release readiness

This page is the reference, for a contributor who changes the release
workflow or cuts a release, on what a release of rheon is held to
before anything reaches PyPI.

**A release is tested on every OS, and at both ends of the Polars range,
before anything is uploaded.** A release is dispatched, never tagged by
hand, and three things make it safe. A gate stands in front of the one
step nothing can undo, the upload. The tag exists only once the release
does. And a run that fails any blocking job stops before the upload, so a
broken release is fixed and dispatched again, and no version is lost.
[Cut a release](contributing/cut-a-release.md) has the steps, and
[Versions and the Polars pin](VERSIONS.md) the range of Polars a release
declares and what each kind of release may change.

**Nothing is committed after a release.** The next release reads its
baselines directly from published artifacts. It pulls state files from the
published PyPI wheels ([State files across
releases](VERSIONS.md#state-files-across-releases)) and measurements from
the GitHub release asset ([The budgets baseline](#the-budgets-baseline)).

| section | what it covers |
|---|---|
| [The release gate](#the-release-gate) | every job in `release.yml`, what blocks upload, and the single manual approval |
| [No rehearsal](#no-rehearsal) | why releases run live on `main` and which jobs execute only during a release |
| [The runs that watch the dependencies](#the-runs-that-watch-the-dependencies) | blocking and advisory Polars and NumPy legs across releases and weekly canaries |
| [The state files of earlier releases](#the-state-files-of-earlier-releases) | PyPI 1.x state compatibility tests, frozen fixtures, and format version constants |
| [What the API snapshot pins](#what-the-api-snapshot-pins) | every section of `tests/api_surface.txt` and resolved Rust defaults |
| [Two projects, one source](#two-projects-one-source) | `rheon` (AVX2/FMA) and `rheon-compat` (baseline x86-64) wheel builds and CPU checks |
| [The README's links on PyPI](#the-readmes-links-on-pypi) | relative-link rewriting |
| [The budgets baseline](#the-budgets-baseline) | how `budgets-baseline.json` is merged, published, and read on later runs |
| [The tests that hold the workflow](#the-tests-that-hold-the-workflow) | the six test files pinning workflow wiring and packaging |
| [Compare with the last release, bit for bit](#compare-with-the-last-release-bit-for-bit) | exact output diffing against PyPI via `scripts/compare_release.py` |

## The release gate

**The one human step in a release is approving the PyPI upload, the one
step that cannot be undone.** The upload is the `publish to PyPI` job,
which declares the `Pypi` environment, as the repository's settings name
it. GitHub matches an environment's name regardless of case, and
`release.yml` spells it `environment: pypi`. That environment has the owner as a required
reviewer, with self-review allowed: with a single reviewer, forbidding
self-review would deadlock every release. The click is a button on the run
page, and GitHub emails when one is waiting.

**The job asks for approval only after every job it needs is green:**

| job in `release.yml` | what it checks or makes | holds back the upload |
|---|---|---|
| `version` | the version's checks, as [Cut a release](contributing/cut-a-release.md) step 9 lists them: on every run, that the version agrees across its places, has its CHANGELOG section and is the example pin's minor; publishing, also that nothing is under `[Unreleased]`, no introduced version is newer, the tag is new and the run is on `main` | yes, and the wheels and the sdist are built only after it |
| `accepted` | whether a run of each of `ci.yml`, `suites.yml`, `budgets.yml` and `oracles.yml` already passed on this commit and may stand for the job below that calls it ([A run that already passed](#a-run-that-already-passed)) | no: where it finds none, or fails, the release runs them |
| `ci` | the whole of `ci.yml`, called: lint, and the Rust and Python suites on Linux, macOS and Windows | yes, by this run or the accepted one |
| `suites` | the whole of `suites.yml`, called: the Python suite, less its `soak`, `pins` and `oracle_grid` tests, on other versions of Polars and NumPy ([The runs that watch the dependencies](#the-runs-that-watch-the-dependencies)) | yes, by this run or the accepted one; its two advisory legs hold back nothing |
| `budgets` | the whole of `budgets.yml`, called: every instruction count against its budget | yes, by this run or the accepted one |
| `oracles` | the whole of `oracles.yml`, called: the oracle grids, each case held to the ledger ([The oracle ledger](TESTING.md#the-oracle-ledger)) | yes, by this run or the accepted one |
| `sign-off` | what those two measured, read from this run's files or the accepted run's and held to the budgets and the ledger again: each instruction count's drift since the last release, and each ledger number worse than the last release's, must be within a tenth or signed off for this version | yes |
| `baseline` | the run's instruction counts and each OS's floor-Python memory, merged into `budgets-baseline.json` for the release's assets; refused if a budgeted quantity is missing or two legs disagree ([The budgets baseline](#the-budgets-baseline)) | yes |
| `sdist` | the source distribution of `rheon`, installed and run, and the same source's distribution under the name `rheon-compat`, built | yes |
| `build` | the six wheels of each of the two projects, `rheon` and `rheon-compat`, twelve in all from ten builds, each installed and run; the x86-64 wheels of `rheon` are built for AVX2 and FMA and the rest are not ([Two projects, one source](#two-projects-one-source)) | yes |
| `write-state`, then `read-state` | the cross-OS state hand-off: a state written on macOS is loaded, and its stream continued, on Windows and Linux | yes |
| `ready` | that every job above succeeded, or, for `ci`, `suites`, `budgets` and `oracles` alone, was skipped for a run that `accepted` names | yes: `publish` waits for it and for `version` |
| `publish to PyPI` | the upload of `rheon-compat`, then of `rheon` | it is the gate |
| `tag`, then `release` | the tag `v<version>` on the tested sha, annotated with the CHANGELOG's section, then the GitHub release page with the wheels, the sdists and `budgets-baseline.json`, its notes the CHANGELOG's section and the wheels' exact sizes | no: they run after the upload |
| `verify` | `rheon[polars]==<version>` and `rheon-compat[polars]==<version>` each installed from PyPI on Linux, macOS and Windows, its versions and schema checked and one fit run ([the last step](contributing/cut-a-release.md#steps)) | no: it reports on what was uploaded |

**The legs that move a dependency leave out three pytest markers.** `soak`
marks the opt-in long runs over millions of rows. `pins` marks the tests
that assert this repository's own Polars pin, which cannot pass once
Polars has moved (`pyproject.toml`). `oracle_grid` marks the heavy grids
checked against third-party oracles, which `oracles.yml` runs on every
push to `main`.

### A run that already passed

**A release takes a run of `ci.yml`, `suites.yml`, `budgets.yml` or
`oracles.yml` that already passed on its own commit, in place of running
the same tests again.** Those four are the longest part of a release and
need nothing the release makes, so they can run before it is dispatched.
The release's `accepted` job looks for them through GitHub's API
(`scripts/accepted_run.py`), and takes a run only when all of these hold:

| condition | why |
|---|---|
| the same full commit sha, on `main` of this repository | the same code, workflow files and lock files; never a fork's or a pull request's run |
| started by a push, a dispatch or the weekly schedule; `budgets.yml`'s by a push alone | a dispatch of `budgets.yml` can be told to fail nothing, and the API does not show what a run was told |
| the run is complete and `success`, and so is every job the release would run, each there once | a run can be `success` with a job skipped, or with an advisory one failed; an ordinary push's CI has no macOS jobs, and is refused here |
| no other dispatched, scheduled or pushed run of that workflow failed on the commit | a test that passes once and fails once needs another run |
| begun after the newest release, and within a week | the suite compares this build with every release on PyPI, and the runners' images change with time |
| compiled with the Rust that is stable now; `budgets.yml` is held to the one `budgets.toml` names, on every run | the wheels are built with it |
| `suites.yml`: resolving each of its legs again gives the same lock file | a Polars or NumPy published since has not been tested |
| the measurements and build records it left have not expired | the release's `sign-off` and `baseline` jobs read the measurements |

**The push of a version that has no tag yet runs everything a release
asks for.** CI and the suites each ask first whether the version in the
pushed commit has its `v` tag (`scripts/release_version.py --push`). Where
it has none, CI adds its macOS jobs and the suites on the other versions
of Polars and NumPy run, so the release can take the push's own four
runs. `mutants.yml` and `benchmark.yml` ask the same question and start
nothing on that push, because the four need the machines. No changed line
goes untested for it: the mutation ledger keeps every file no pass has
tested, and [Cut a release](contributing/cut-a-release.md) step 14 starts
the pass by hand. A question that cannot be answered makes the push an
ordinary one, and so does a private repository.

**Anything missing or in doubt accepts nothing, and the release runs the
tests itself.** The sign-off always runs in the release, since it is on
the version about to be published. It reads the accepted run's own
measurements of this commit, and fails if it cannot.

**The `tag` and `release` jobs each try three times, with a growing pause,
and a retry after an attempt that landed succeeds.** A push or a creation
whose answer was lost may have landed, so after each failure the job asks
the remote. The tag there at the tested sha is success, and at another sha
a failure no retry can fix. A release that exists is finished rather than
made again.

**Everything before the approval can be retried, and nothing after it can
be undone.** That is why the gate sits where it does: in front of the one
step nothing can undo, and in front of nothing else.

| side of the gate | what happens there | can it be undone |
|---|---|---|
| before | dispatching a release, re-running a failed job, canceling a run, declining the approval | yes: all of it can be retried, none of it reaches a user, and none of it creates a tag |
| after | the upload, then the tag, the GitHub release and the check of what PyPI serves | no: PyPI never allows a version number to be reused, even after a yank, and a `v*` tag cannot be moved or deleted. A failed `release` job can always be re-run, and a failed `tag` job unless `main`'s workflow files changed since the tested sha. [If a job fails](contributing/cut-a-release.md#if-a-job-fails) has both cases |

**A tag that turns out to be wrong is *not* fixed by moving it.** The
`release tags are immutable` ruleset covers `refs/tags/v*` with `deletion`
and `update` rules and an empty bypass list, binding the repository owner
([Repository settings](contributing/repository-settings.md)). It allows
*creating* a tag, which is all the workflow does. The fix ships as the
next version. That agrees with PyPI's rule: version numbers are single-use
on both sides.

**A tag pushed by hand starts nothing, and it uses up its version.**
Release tags cannot be moved or deleted, and
`scripts/release_version.py --publish` refuses a version whose tag exists.
So a version tagged by hand can never be released.

**One deploy deliberately waits for no approval: the Pages deploy.** The deploy in
`ci.yml` republishes the API reference on every push to `main`, and is as
reversible as the next push. The `github-pages` environment carries no
required reviewer. The release's call of `ci.yml` grants the deploy's
scopes, since a called workflow may ask for no more than its caller
grants. The deploy runs on a push alone, so under a release it is skipped
(`tests/test_release_workflow.py`).

## No rehearsal

**A release is not rehearsed, not even after a change to `release.yml`.**
A push to `main` runs CI on Linux and Windows, the instruction budgets and
the oracle grids, and the push of a new version adds macOS and the suites on
other versions of Polars and NumPy. A publishing run tests everything before
it asks for approval, in its own jobs or in a full run on the same commit
that it accepts. It
stops before the upload, and creates no tag, when any blocking job fails.
A failed release is fixed on `main` and dispatched again, and no version
is used up.

**Some jobs run only in a release, so a release is where they first
fail:**

| job | what it makes or runs |
|---|---|
| `version` | the version's checks, as publishing asks them |
| `sdist` | the source distribution |
| `build` | every wheel of both projects |
| `write-state`, `read-state` | the state written on one OS and read on the others |
| `sign-off` | the drift since the last release, held to its sign-offs |
| `baseline` | the instruction counts and each OS's memory, merged into one file |
| `publish to PyPI` | the upload |

The macOS jobs of `ci.yml` and the whole of `suites.yml` run on the push of
a new version, or by a dispatch, before the release, which may then accept
their runs. The floor of the
Polars range can also be run locally before the dispatch
([Cut a release](contributing/cut-a-release.md), step 10). Two test files
cover the post-upload jobs: `tests/test_release_packaging.py` runs the
`tag` and `release` scripts against a local remote and a stand-in `gh`,
while `tests/test_release_workflow.py` checks `verify`'s install and
script.

## The runs that watch the dependencies

**Two kinds of run look for a break, in Polars and in NumPy, the one
optional dependency** (`rheon[numpy]`, `numpy>=1.26`). The canary
reports one, and the legs every release runs before it publishes withhold
the release:

| run | when | what it resolves to | a red run |
|---|---|---|---|
| `suites.yml`'s `next-polars`, the newest in-range leg | every release, or before it on the same commit | the newest stable inside `<3` | withholds the release until the range is capped or the code fixed |
| `suites.yml`'s `floor-polars` | every release, or before it on the same commit | exactly the floor `pyproject.toml` declares, 1.37.0, with its runtime package | withholds the release until the code is fixed or the floor moved up |
| `suites.yml`'s `next-polars`, the next-major leg | every release, or before it on the same commit | unpinned, prereleases allowed | is advisory, and withholds nothing |
| `suites.yml`'s `next-numpy`, the newest NumPy | every release, or before it on the same commit | the newest NumPy | withholds the release |
| `suites.yml`'s `next-numpy`, NumPy's next release candidate | every release, or before it on the same commit | its next release candidate | is advisory, and withholds nothing |
| `polars-canary.yml`, the canary | weekly, on Mondays, and on demand | the newest py-polars, prereleases included, with the range dropped, for the Rust tests and the Python suite | is the notification, and withholds nothing |
| the canary's `next-numpy` | weekly, on Mondays, and on demand | NumPy's next release candidate | is the notification, and withholds nothing |
| the canary's `floor-polars` | the 1st of each month, and on demand | the floor, 1.37.0, as every release runs it | is the notification, and withholds nothing |

**The canary ([`polars-canary.yml`](../.github/workflows/polars-canary.yml))
drops the range from `pyproject.toml` and installs the newest py-polars,
prereleases included.** It builds the wheel as CI does, then runs the
suite, all but its `soak`, `pins` and `oracle_grid` tests. Only Polars
moves in that run, so a red canary means Polars broke this library. Only
NumPy moves in the NumPy runs, the release's and the canary's, so a red
one names NumPy. Only the canary's monthly floor run reads the declared
range.

**The newest in-range leg blocks the publish, because `<3` admits every
1.x and 2.x.** A resolver can hand someone a Polars newer than the one the
wheel was built against, the day after that Polars ships. A pass on the
pinned version alone would not show that the range holds. The next-major
leg is early warning for [a new
major](contributing/move-the-polars-range.md#move-the-ceiling-up-to-a-new-major).

**The floor leg blocks the publish as well, because passing on the newest
Polars says nothing about the oldest supported version.** A resolver keeps
a user's Polars while it is inside the range, so a change needing a newer
Polars than the floor would break that install. The newest-Polars runs
prove the ceiling, and the floor runs prove the floor.

## The state files of earlier releases

**`tests/test_released_state.py` holds every release's state files to the
promise [State files across
releases](VERSIONS.md#state-files-across-releases) makes.** It installs
each release into the comparison's cache, and runs
`scripts/release_probe.py --states` under it: each spec of the workload is
fitted on the first half of the stream and saved. This build must refuse
each 0.x file by its version, with the message to "fit it on its input".
It loads each 1.x file with its own spec, and fits the second half beside
a fresh run that fitted both halves. Every float, closed group,
coefficient, and `marginal` table must match to the bit. The only allowed
differences are the cases listed in `VERSIONS.md` and specs with a
declared CHANGELOG move since that release. The test runs in the suite and
skips offline because it downloads published wheels.

**The 1.x releases are discovered from PyPI instead of listed by hand.**
The test explicitly names the pre-1.0 releases it checks (`0.10.0`,
`0.11.1`, `0.12.0`, and `0.13.0`), each of which wrote its own schema.
Every final, non-yanked 1.x release is fetched from PyPI's JSON API at
collection time. Each new upload therefore enters coverage immediately
without editing the test. A spec that needs a parameter newer than a
release is entered in `PARAMETER_INTRODUCED`, and a new kind in
`INTRODUCED` ([Add a spec
parameter](contributing/change-the-api.md#add-a-spec-parameter)).

**Frozen states hold the format inside the repository, and the
released-state test holds it against what PyPI shipped.** A state of every
`ModelState` variant, a bank file, a `with_windows` state and a
`refresh_time` state are frozen at each schema this build loads:
`SCHEMA_VERSION`, and every schema a release carried from
`MIN_SCHEMA_VERSION` and `MIN_BANK_SCHEMA_VERSION` on, as
`RELEASED_SCHEMA_VERSIONS` (`crates/rheon-core/src/lib.rs`) lists them
(`crates/rheon-core/tests/state_fixtures.rs`,
`crates/rheon-polars/tests/state_fixtures.rs`). For 1.0.0 all three
constants stood at 61. A schema between two releases was written only by
development builds: its state is refused by its number, and it keeps no
frozen set, since a loader only it reaches would be held by no test. So a
release whose schema is not yet in `RELEASED_SCHEMA_VERSIONS` adds it there
([Cut a release](contributing/cut-a-release.md#steps), step 5), and the
next layout change copies the current sets to `v<N>/` before it moves
the schema. [The versions a state file
carries](#the-versions-a-state-file-carries) names where each version is
kept.

### The versions a state file carries

**A state file is versioned msgpack, with a schema version and a bank
`format_version`.** `SCHEMA_VERSION` (`crates/rheon-core/src/lib.rs`, and
`rheon.schema_version()` from Python) moves with every layout change. The
bank's `format_version` is 2, or 3 when a spec carries a clock parameter
as a duration. The bank refuses a file older than
`MIN_BANK_SCHEMA_VERSION` (`crates/rheon-polars/src/bank.rs`) by its
version, and the models' own states have a floor of their own,
`MIN_SCHEMA_VERSION` (`crates/rheon-core/src/lib.rs`). A `with_windows`
state has its own version constant, `WINDOWS_VERSION`
(`crates/rheon-polars/src/windows_frame.rs`), and bumping it moves the
bank schema alongside it. Its own released list,
`RELEASED_WINDOWS_VERSIONS` beside it, names the versions a release wrote
(9, 10, 15 and 16). A window state of any other version but the current
one, which only development builds wrote, is refused by its number. A
release whose version is not yet listed adds it, as it adds its schema.
The state of `rp.stream.refresh_time` has its own version, `REFRESH_VERSION` (`crates/rheon-polars/src/refresh.rs`).

## What the API snapshot pins

**Each stable part is pinned by a section of `tests/api_surface.txt`,
except the command line's exit status, which a test holds.** The unstable
names that stand in a section, `rp.sim`, `rheon.corr`,
`ArrowStruct`, `fit_predict_arrow` and `predict_arrow`, each carry the
label `# unstable` on their line, so the snapshot says which of its lines
carry no promise:

| stable part | pinned by |
|---|---|
| `__all__`, each function with its signature | `[package]` |
| the constructors' keyword names and the defaults they set in Python | `[common parameters]`, which lists once the keywords every spec shares (`CommonKwargs` in `python/rheon/_kwargs.py`), and `[spec constructors]` |
| the defaults that resolve in Rust, `min_weight`'s per-kind rule included | `[resolved defaults]`, read off the bank's own build of each kind (`_rheon.resolved_defaults`); `tests/test_spec_defaults.py` holds MODELS.md's warm-up tables to it |
| `ModelBank`'s methods, `__init__` included | `[ModelBank]` |
| the `.rheon` namespace | `[frame namespaces]` |
| the frames the bank returns: `groups()`, `summary()`, `describe()`, `coef()`, `last_row()`, `marginal()`, `audit()`, `check()`, `solve_failures()`, `gram()`'s keys, and `rheon.spec`'s `output_index()`, `coef_index()`, `coef_fields()` | `[frame columns]`, each column with its dtype |
| the closed-groups frame's columns | `[closed_groups columns]`, each column with its dtype, in order |
| the helper modules' functions, each with its signature | `[helper modules]`, every public module of the package but `rheon.spec`, which has its own sections: today `corr`, `eval`, `gram`, `ops`, `sim` and `stream` |
| `rp.stream.embargo`'s two columns, `_online_role` and `_online_role_weight` | `[helper modules]`, as the default of `embargo`'s `role`, the first column's name, which the second's extends; `tests/test_label_delay.py` reads both |
| output field names and their dtypes | `[output field grammar]`, 29 spec shapes, one with every `emit_*` turned on |
| the words each string-valued parameter takes, and `withheld_reason`'s | `[enum values]`, read from each parameter's refusal of a word it does not take |
| the TOML config keys: the run config's, a spec's, and each model type's | `[toml keys]`, read from serde's refusal of a key a table has not got |
| the command line's flags, and whether each takes a value | `[cli flags]`, from `rheon --help` |
| the command line's exit status: 0, 1 for a refusal or a run error, 2 for a usage error | [*Exit status*](RUNNER.md#exit-status) and the command line's test `the_exit_status_is_0_for_a_run_1_for_a_refusal_and_2_for_usage` (`crates/rheon-cli/tests/run.rs`), not the snapshot |
| the environment variables, `RHEON_MAX_THREADS` and `RHEON_TIMING` among them | `[env vars]`, from every read in `crates/*/src` and the package |

**A default that resolves in Rust is pinned where the bank builds it.**
A builder passes `None` for it, so a constructor's signature shows `None`.
The snapshot's `[resolved defaults]` reads each off the bank's own build
of every kind's least spec: `Spec::check`, then the constructor of every
group's stream, through `_rheon.resolved_defaults`. It renders one
line per kind and field. The lines cover the model's configuration, what
the model derives from a field left unset (`bocpd`'s priors, `rcov`'s ring
and window, `marginal`'s bin budget), the stream's gates and diagnostics'
settings, and the clock policy. Variants add the defaults that only an
option reads, such as `sgd`'s `huber_delta` under `loss = "huber"`. Other
tests hold some of these defaults to what they are for:

| default | set in | pinned by |
|---|---|---|
| every default a builder leaves to Rust, `min_weight`'s per-kind rule included | Rust | the snapshot's `[resolved defaults]`; `tests/test_spec_defaults.py` holds MODELS.md's warm-up tables to it |
| the solve cadence of `ewridge`, `lasso`, `huber` and `quantile`: by weight, `half_life/50` of clock in steady state | Rust | `[resolved defaults]` (`solve_every`, `solve_share`); `tests/test_solve_cadence.py` measures it |
| the clock settings, the readiness gates, and `min_weight`'s count floor | Rust | `[resolved defaults]`; `crates/rheon-polars/tests/spec_defaults.rs` |
| `standardize`: true for `kalman`, `sgd`, `pa`, `ftrl`, `kmeans` (without explicit `centers`), `micro`, `expectile`, and `glm`, false for `ewridge`, `huber`, and `quantile`; `lasso` has no such keyword | Python / Rust | the snapshot; `tests/test_spec_defaults.py` |
| `average_eta = "auto"` (`R / 2` under score-ranked grids; `1.0` under `selection_half_life="own"`) | Rust | `[resolved defaults]`; `spec_defaults.rs` |
| `clip_gradient = 1e3`, for `sgd` | Rust | `[resolved defaults]`; `spec_defaults.rs`; `tests/test_sgd.py` checks that the default clip keeps a Poisson fit stable |

`docs/VALIDATION.md` justifies the defaults it measures, and
`tests/test_validation_doc.py` pins that they are still the measured
optimum.

**An output field's name is rendered in one place.** The names are
generated by `format!` over ridge values, half-life suffixes, feature-set
labels, quantile levels and target names. `num_label()` in
`crates/rheon-polars/src/spec.rs` is the only place a number in a name is
rendered. A number outside `[1e-6, 1e7)` renders compactly, as `1e-300`.
Rust's float `Display` never uses scientific notation, so a legal
`ridge = 1e-300` would otherwise make a 311-character name. A target literally named
`y__r0.5` renders like a grid field, so `Spec::check` refuses a spec
whose two outputs render to one field name, and `Bank::new` checks again. `test_names_match_the_realized_struct_for_every_model`
(`tests/test_portability.py`) checks, in 40 cases, that the fields a spec
declares are the fields its output has.

### What is deliberately not done

**Three measures look like stability, and would take more work here than
they are worth:**

| do not | why |
|---|---|
| `__getattr__`-guard the submodules | `rheon._spec` is importable, and someone will reach into it; that is what the underscore is for. Enforcing it would take more work than keeping users out of private modules is worth |
| freeze the API to prevent change | the snapshot test is for detecting change, not preventing it |
| add `cargo semver-checks` | it is the right tool for a published Rust API, and pure overhead otherwise. The Rust crates carry `publish = false` in their `Cargo.toml` and are not API; add it only if they are ever published |

## Two projects, one source

**A release uploads two PyPI projects built from one source and one
version: `rheon` and `rheon-compat`.** Both import as `rheon`. The x86-64
wheels of `rheon` (Linux glibc and musl, Windows, and macOS Intel) compile
with `-C target-feature=<the 14 features of Polars' default runtime>` from
the workflow's `X86_FEATURES`. `RUSTFLAGS` passes those flags into
`maturin-action`'s manylinux and musllinux containers. `rheon-compat`
builds without those flags for baseline x86-64, matching the original
pre-split target. The ARM wheels (macOS arm64, Linux aarch64) ship under
both names as well, as Polars' `polars-runtime-compat` does, so either
package installs anywhere the other does. [What the x86-64 wheels
need](VERSIONS.md#what-the-x86-64-wheels-need) lists the features, the
rationale, and user guidance.

**A job produces the second project by renaming the tree on the runner.**
Before building the compat wheels and sdist, it runs
`scripts/compat_package.py`. That script renames the project in
`pyproject.toml` (the sole place maturin reads the distribution name),
updates the description, and adds a notice to the top of the README. The
Python module and all other files stay unchanged.

**An ARM wheel is built once, and the job makes `rheon-compat`'s from
`rheon`'s.** Its build has no CPU flag to differ by. Two cold builds of the
macOS arm64 wheel of 2.3.0, one under each name, gave the same extension
byte for byte. `scripts/compat_package.py --wheel` renames the file and
its `.dist-info` folder, changes the name, summary and notice in
`METADATA`, and writes the lines of `RECORD` those reach. Every other
member is copied as it is. Against the second of those builds, member by
member, one file differed beside `RECORD`'s line for it: the software bill
of materials, which gives each build a serial number and a time, so the
two ARM wheels of a release carry one. The script refuses an x86-64 wheel,
one that is not `rheon`'s, and one that does not hold what its `RECORD`
lists.

**The features a wheel requires are recorded directly from the compiler
flags.** `crates/rheon-py/build.rs` reads cargo's `target-feature` flags
and writes them into `python/rheon/_build_flags.py`. Git ignores that
generated file while the wheel includes it (`pyproject.toml`'s `include`),
keeping the recorded feature list bound to the compiled binary. The record
is empty for ARM, for the compat build, and for builds from source. On
import, `__init__` runs `rheon/_cpu_check.py` before importing any other
module or the extension. That check queries `cpuid` and warns if any
recorded feature is missing.

**Each wheel is held to this in its own build job, before the upload.** The
smoke test checks which of the two distributions is installed, and confirms
the other is absent. It checks that the recorded features match the
workflow's list for a `rheon` x86-64 wheel and are empty for every other.
And it checks that the runner's CPU has all of them, running the machine
code of the check on Linux, Windows, and macOS Intel (musl in Alpine). The
failing path, a CPU lacking a feature, cannot run on a runner that has them
all, so `tests/test_cpu_check.py` tests the warning against a faked CPU.

**The Budgets run measures the baseline build instead of the AVX2 x86-64
wheel.** It counts `cargo test -p rheon-bench` cases under Valgrind with no
`target-feature` flag, matching `rheon-compat` and source builds. The
x86-64 wheel's instruction counts differ (a median 4.3% fewer in the
measurement [VERSIONS.md](VERSIONS.md#what-the-x86-64-wheels-need) gives),
and no budget holds them.

**The setup the second project needs on PyPI** is the maintainer's, and
once: a pending trusted publisher for `rheon-compat` with the
repository's own workflow and environment ([Cut a
release](contributing/cut-a-release.md#prerequisites)).

## The README's links on PyPI

**The workflow rewrites the README's relative links for PyPI.** PyPI shows
the README as the project page, where a relative link to another file
resolves against pypi.org and is a 404. So both jobs that build a package
first run `scripts/pypi_readme.py --ref <the tag the run will create>`, or
the sha in a run with `publish` off. It points each such link at the file
on GitHub as it is at the released commit. The README in the repository
keeps its relative links.

## The budgets baseline

**The drift each budget run reports is read from the last release's own
measurements, which the release publishes beside its wheels.** The
instruction counts and the memory budgets hold each push to a fixed number
([Budgets that only tighten](TESTING.md#budgets-that-only-tighten)). Every
run reports how far each case moved since the last release, and a release
fails on any case exceeding 10% drift in either direction without a
sign-off.

**Those release numbers are the release's own run's.** The `baseline` job
merges the counts its `budgets` call made and the memory each OS's `ci`
leg measured at the floor Python into one file, `budgets-baseline.json`,
with the version and the sha. It refuses a measurement that is missing
for any budgeted quantity, or that two legs disagree on, before the
upload, while the release can still be dispatched again. The release job
attaches the file to the GitHub release.

**Subsequent runs of `scripts/budgets.py` fetch it from the newest
release** via GitHub's `releases/latest/download/budgets-baseline.json`,
which names no version and needs no token because the repository is
public. CI fails when it cannot read it, so a missing asset cannot quietly
turn the drift and the sign-off off. Elsewhere, the report says it read
no baseline and the budgets are held as ever.

## The tests that hold the workflow

**Six test files hold the workflows' shape and what they build, and they run in the suite.**
So a change to a workflow that breaks the shape fails before it reaches a
release:

| test | what it holds |
|---|---|
| `tests/test_release_workflow.py` | a dispatch is the only trigger, with `publish` off unless asked; the version is checked before the wheels and the sdist are built; CI runs inside the release on every OS, and its Pages grant is inert; the upload waits for every job, and the tag for the upload, on the tested sha; the NumPy legs; the floor leg, read from `pyproject.toml`, and the canary's monthly run of it; the floor Python in every leg that moves a dependency; no command-line binary built or attached; the sign-off and the baseline each read the run that made the measurements, this one or the accepted one, and run on nothing else; which push is a release's; the budgets baseline merged and attached; the tag and the release each tried three times; the `verify` job's install from PyPI on every OS; only the release jobs write; `scripts/release_version.py`'s rules, its refusal of a version older than an `INTRODUCED` or `PARAMETER_INTRODUCED` entry among them; and the throughput table's date, no older than the previous release |
| `tests/test_release_packaging.py` | the release job's steps run for real: the files it collects for the release page, and each project's packages in its own folder for PyPI; the tag's push against a local remote, which lands once, succeeds when the tag is there on the tested sha, fails when it is on another and gives up after three tries; the release's creation against a stand-in for `gh`, finished rather than repeated when an attempt landed; and its notes |
| `tests/test_accepted_run.py` | each condition a run is taken on, met and broken, against a stand-in for GitHub's API; the jobs a run is held to, equal to the ones a dispatch and a release's push run; and what `ready` lets through |
| `tests/test_compat_package.py` | the rename to `rheon-compat` and its refusal of a tree it already changed; an ARM wheel renamed, equal to the renamed tree's own in every member, and an x86-64 one refused; every target shipped under both names, each ARM one built once; the `RUSTFLAGS` expression giving the feature list to the default x86-64 legs and to no other, the compat project renamed after the README's links and before the build, the smoke test's arguments, the compat sdist, both projects uploaded from folders of their own, compat first, and both verified from PyPI; the smoke test's refusals of the other project, another feature record and a runner without a feature; and the package running its CPU check before any other import |
| `tests/test_cpu_check.py` | `build.rs`, compiled and run for real, recording exactly the `target-feature` flags in every spelling cargo passes them, and nothing off x86; the CPU check's comparison, its warning and `RHEON_SKIP_CPU_CHECK` against a faked CPU; the real reader against `/proc/cpuinfo` on an x86-64 Linux host; and, in a fresh interpreter, the order in which the package's modules are asked for |
| `tests/test_ci_cost_policy.py` | every workflow bounded by timeouts and a concurrency group, releases queueing rather than canceling, and the rest of the CI policy ([The policy, as the test holds it](TESTING.md#the-policy-as-the-test-holds-it)) |

## Compare with the last release, bit for bit

**Before a release, every output is compared with the last release's, bit
for bit.** A test with a tolerance lets a small numeric change through,
and a change to the numbers a model returns makes a release a minor.
`uv run python scripts/compare_release.py` installs the newest release
from PyPI into a cached venv under `.cache/release-compare/`. It runs the
workload in `scripts/release_probe.py` under both builds over 400 rows
with groups, sessions, gaps, nulls, and zero weights. It then reruns on
zero-weight first rows, all-null first rows, and a mid-stream save, load,
and resume.

**The workload's specs hold every model, every output a regression can
emit, and the settings that take a path of their own.** Every output is
every field name the memory budgets' fullest workload writes.
`tests/test_release_compare.py` holds the workload to those field names,
and to each path in its `PATHS`, by the keyword that takes it:

| path | the keyword or setting |
|---|---|
| a temporal clock, with duration parameters | `clock`, and `half_life` as a duration |
| the blocked Gram on two threads | `gram_block_rows`, `gram_threads` |
| targets that go missing on different rows | `target_gaps="pairwise"` |
| a formula target | a window formula in `targets` |
| feature sets and a coefficient prior | `feature_sets`, `coef_prior` |
| `kalman`'s settings | `revert_half_life`, `share_p=True`, `q` with `obs_var`, `standardize=True`, a prior sized past `min_weight` |
| a drift reset | `drift_action="reset"` |
| the solve and coefficient cadences | `max_rows_between_solves`, `max_rows_between_coefs` |
| a reset at a step back | `restart_after_step_back` |
| decay given per row, as `lam` | `lam` |
| windows | `closed="both"`; the windows of `lasso` and `ew_class`; `marginal`'s `window_lags=True` |
| `marginal`'s bins | `bin_edges` |
| closing a group | `group_close="session"` |
| the gradient models | `ftrl`'s squared loss; `pa`'s modes `pa1` and `pa2`; `sgd`'s `adagrad` schedule and its losses `huber`, `quantile`, `epsilon_insensitive`, `poisson` and `logistic` |

**The script compares each spec's `fit_predict` output fields, and the
frame `closed_groups` drains, bit by bit.** What it does not run is outside
the comparison. That includes the six helper modules (`rheon.gram`,
`rheon.corr`, `rp.eval`, `rp.ops`, `rp.stream` with `with_windows` and
`refresh_time`, and `rp.sim`) and the internal helpers for gradient-boosted
trees. It also leaves out the `ModelBank` methods other than `fit_predict`
(`predict`, `coef`, `marginal`, `gram`, `audit`, `describe`, `summary`,
`check`, `last_row`, `smoothed_tail`, `vector_ar`, `drain_to`). Nor does it
run a bank's `threads=`, `rheon-cli`, `rheon-bank`, or setting combinations
beyond the ones listed. A move in a
helper is declared under `Helpers move:` in `CHANGELOG.md` rather than
`Moves:`. For every differing field, the script prints the first row where
outputs diverge and exits 1 unless the CHANGELOG declares the move. A declaration is an entry above the compared
release's section ending with `Moves:` and `model.field` patterns ([the
test suite's account](TESTING.md#outputs-against-the-last-release-bit-for-bit)
gives the format). Each run reports which package it imported so it cannot
compare a build against itself. A spec the old release refuses (or a field
only the new build emits) is listed as a non-comparable addition rather
than a difference. The workload tracks hit counts for each hard path,
including `bocpd`'s fold, a crossed session, a decade-old clock,
zero-weight first rows, and a resumed state. Any path counted 0 fails the
run. `--against 0.9.1` selects another release, and `--report` prints
without failing.

**CI runs the same comparison on Linux, macOS, and Windows for every push
and pull request.** It fails on any undeclared move so changes surface at
the commit that introduced them. On 2026-11-03, 1.4.0's build against
1.3.0 compared 1,283 fields of 72 specs, and each of the 637 that differed
is declared in the CHANGELOG. The specs that set a keyword 1.3.0 does not
take, such as `huber_refit_rows`, were not comparable.
