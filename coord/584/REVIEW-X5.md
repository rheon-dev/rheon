# REVIEW X5: tests, CI and scripts (cross-cutting), at 3d174eac1

Read: CLAUDE.md, docs/TESTING.md (whole), docs/records/ORACLE-COVERAGE.md (whole), every REVIEW-*.md in this folder
and TRACKER.md (their TEST findings are collected in `X5-evidence/test_findings.txt`), `scripts/{gate.sh, quick.sh,
quick.py}`, the parts of `scripts/{budgets.py, oracles.py, ci_status.py}` that hold the raise, tighten, floor and
sign-off rules, `tests/{test_tiers.py, test_repo_hygiene.py, test_cpu_paths.py, test_fourier.py}` where cited, both
`build.rs` and the regeneration and agreement code of `crates/rheon-core/tests/state_fixtures.rs` and `cases/mod.rs`,
and `.github/workflows/{ci, cpu-paths, budgets, oracles, mutants, release, vm-checks}.yml` (benchmark, canary,
leakcheck, msrv, advisories, yanks by their headers). Measurements are scripts in `X5-evidence/` with their `.out`;
two facts came from GitHub (`gh release view`, read only). Nothing was built or run beyond `uv run --no-sync python -I`.
The previous X5 reviewer's files (`all_headings.txt`, `coverage_rows.txt`, `grep_testmachinery.txt`, `budget_raises.*`,
`raises.*`, `ledger_*`, `quick_*`, `should_panic_all.txt`) are reused and cited.

## Verdict

The test machinery is unusually deliberate: two tiers with a reason for every move, a hash guard that turns a moved
output into a named oracle rerun, ratchets on instruction counts, memory and oracle error with a history check on
every raise, frozen states for eleven previous schemas, SDE legs that pose as the CPUs no runner draws, and a
bit-for-bit comparison with the last release. The weaknesses are where the machinery stops short of its own rule,
and they cluster in three places. First, **the release**: the next release's CHANGELOG section is 294,401 characters
and GitHub publishes a release body of at most 125,000 (v1.0.0's notes were cut mid-sentence at 124,999), the
CHANGELOG's 920 KB cap is a data-file detector that has been raised six times in eight days and now pressures the
very entries (`Moves:` lines, *Performance* quotes) the ratchets need, and a release is not gated on the oracle grids
or the mutation pass of its own sha. Second, **ratchets with slack the rules forbid**: 119 of the oracle ledger's 297
floors sit 10x to 110,000x above the error measured (114 of them added since 2.0.0) where TESTING.md says "about four
times", twelve kinds register no ledger group at all, six kinds have no instruction budget (and a case with no budget
is "reported, never failed"), the oracle ledger has no release sign-off for its 63 raises since 2.0.0, and the
mutation pass never mutates `rheon-polars`, the 56,000 lines several parts' TEST fixes are written for. Third, **tests
that cannot fail**: thirteen tests pin ten recorded defects as passing (`should_panic`, strict `xfail`), five of them
named by no part; the defaults most users run are decided in the plumbing, so every core golden, fixture and contract
case of `garch`, `dcc`, `glm` and `expectile` runs the non-default; and 93 of the 188 comparison constants in the two
crates are named by no test. The oracle map (below) has no row for `dist_fit`, `sarima` or `gmm` and marks COVERED
eleven rows the parts showed are not, by the record's own definition. None of this is a wrong number in a user's
output today; each is a place where one would pass the suite.

Counts: BUG 1, PRINCIPLE 7, TEST 8, DOC 2, USER 0.

## Findings

### X5-1 BUG: the next release's notes are 2.4 times what GitHub publishes, and nothing checks
`.github/workflows/release.yml:857-869` (notes = the CHANGELOG section), `:930-956` (`gh release create/edit
--notes-file`, after PyPI and the tag); `scripts/release_version.py` (checks a section exists, not its size);
`tests/test_changelog_shape.py`. Evidence: `gh release view v1.0.0 --repo hgilde/polars-online --json body` is
124,999 characters and ends mid-sentence ("One below `f64::MIN_POSITIVE` passed the"); its section at the tag was
140,669. Measured here: `[Unreleased]` is 294,401 characters (295,345 bytes); 1.4.0's 90,750 and 1.5.0's 67,818
published whole.

What is wrong. GitHub caps a release body at 125,000 characters. The release job appends the wheel-size table after
the section, so it is the first thing lost. Depending on how the API meets an oversize body under `gh` (cut, as
v1.0.0's was under softprops' action, or refused with 422), the next release either publishes 42% of its notes and
no wheel sizes, or fails its last two jobs three times each after PyPI holds the wheels and the tag is pushed: a
half-made release that `skip-existing` and the tag check then make awkward to finish.

First principles. A release note is what the release page can show and a reader can read; the binding limit is per
section, and it is known before the dispatch, so it belongs in the checks every push runs, not in the publish step.

Fix. `test_changelog_shape.py` holds every section, `[Unreleased]` included, to 120,000 characters (GitHub's limit
less the wheel table), so the problem shows while the release grows. For this release, the section's summary goes in
the notes and the release body links to `CHANGELOG.md` at the tag for the rest (or the section is cut to a summary,
X4's call on the text); `release_version.py --publish` refuses a section over the limit.

### X5-2 PRINCIPLE: the CHANGELOG's 920 KB cap is not principled; what should replace it
`tests/test_repo_hygiene.py:67-92` (the cap and its history), `:165-174` (`test_no_tracked_file_is_data_sized`);
`scripts/budgets.py:275-351` and `scripts/oracles.py:497-582` (every `[[raised]]` entry's `changelog` text must be in
the current `CHANGELOG.md`); `CHANGELOG.md` 917,002 bytes.

What is wrong. The cap exists to catch a data file renamed `.md` (hard rule 1). For the CHANGELOG it has become a
budget on prose: raised 650 → 700 → 750 → 800 → 850 → 870 → 920 KB between 2026-11-20 and 11-27, each time "its size
with some room", and 3 KB remain before the 584 fix wave's `Moves:` lines. The fixers' brief now says "keep entries
short" because of it. But the CHANGELOG is also the citation store of both ratchets: 82 `Moves:` lines that
`compare_release.py` reads, and 133 lines of instruction counts and raises that `budgets.py raises` and `oracles.py
raises` must find verbatim in the current file. A cap that squeezes those entries works against the rules they
serve, and archiving old sections (the PLAN's remedy) would break both `raises` checks, which read only
`CHANGELOG.md`.

First principles. Size is not what makes a file data; content is. The NUL-byte check (`test_no_binary_file_is_tracked`)
and the suffix list already catch binary and tabular data; what a renamed `.md` could still hide is a long hex or
base64 run or a numeric table, which a content check finds at any size. The CHANGELOG's size is its history, as
`uv.lock`'s is (exempted as `GENERATED`). The limit that is real is X5-1's, per section.

Fix. Exempt `CHANGELOG.md` from the byte cap as the lockfiles are; add a content check for every `.md` (no line of
more than about 200 characters drawn from `[0-9a-fA-F]` or base64's alphabet, no run of more than about 50 lines that
are mostly digits); keep X5-1's per-section limit. If the file must ever be split, move released majors to
`docs/changelog/<major>.md` and have both `raises` checks read `CHANGELOG.md` and that directory.

### X5-3 PRINCIPLE: a release is not gated on the oracle grids or the mutation pass of its own sha
`.github/workflows/release.yml:83-110` (`needs` only `ci.yml` and `budgets.yml`); `oracles.yml:33-37` (no
`workflow_call`); `docs/TESTING.md`, "Two tiers" (the table: "before a release: release.yml, which runs ci.yml and
budgets.yml"); `scripts/ci_status.py` (reads every workflow on a sha; used by hand before a push).

What is wrong. The gate (`gate.sh --extended`) leaves out the oracle grids by the user's 2026-10-25 decision; they
run only in `oracles.yml` after a push, and the mutation pass only in `mutants.yml`. The release workflow neither
runs nor reads either. So the claim the library rests on, agreement with a third-party oracle held to a ledger that
only tightens, is checked for a release only if a person read the Oracles run of that sha before saying "publish".

Failure scenario. A push moves a `convergence.glm` case past the ledger (Oracles red, CI and Budgets green); the
release is dispatched on that sha the same evening; `release.yml` passes every job it owns and publishes.

First principles. A release is the one point where "every check that exists passed on this exact sha" must be
mechanical, since nothing after it can undo the publish.

Fix. In `release.yml`'s `version` job, when publishing, run `scripts/ci_status.py "$GITHUB_SHA"` (it exists, and
already treats a Budgets "tighten" as passing) and require the Oracles and Mutants runs of the sha to have concluded
`success`; or give `oracles.yml` a `workflow_call` and add it to `needs`. Restate CLAUDE.md:82 accordingly (X5-16).

### X5-4 PRINCIPLE: 119 ledger floors sit 10x to 110,000x above the error measured; the "about four times" rule is enforced nowhere
`docs/TESTING.md:1184` ("Each floor is about four times the largest error measured"); `scripts/oracles.py:221-246`
(a gap under the floor is judged as the floor), `:723` (`apply` writes a new case's floor from the test, unchecked);
`oracles.toml`. Measured (`X5-evidence/ledger_floors.py`, `ledger_floors2.py`): of 297 cases with a floor the
floor/measured-gap ratio has median 4.17, but q75 212, q90 2,252, max 110,022; 119 are at 10x or more, and 114 of
those 119 are cases added since v2.0.0.

What is wrong. A floor is the bound below which a difference is called round-off, so a case cannot fail until its
error passes the floor. The new grids pass round decimal floors (1e-7, 1e-8, 1e-10, 1e-12) instead of a measured or
derived one. Worst: `spec_influence_ext.spiegelhalter_rel_err` floor 1e-10 against 9.1e-16 measured (110,022x);
`linear_constraints_oracle.rls_rel_err` 1e-8 against 2.1e-13; the four `huber_redescending.*_coef_err` 1e-7 against
2.4e-12 to 4.3e-12 (23,000x to 42,000x); `ewridge_bounds_oracle.kkt_err` 1e-10 against 4.0e-15; eleven
`second_opinion_garch.arch_grids.start_*_short_in_set` cases at 1e-8 against 1e-12.

Failure scenario. A change that multiplies `hampel`'s coefficient error by 10,000 (a lost compensation in the IRLS
weights, a single-precision accumulation) moves `hampel_coef_err` from 2.4e-12 to 2.4e-8: under the 1e-7 floor, so
the grid passes, the ledger records no change, and `raises` sees nothing.

First principles. TESTING.md's own rule for Rust ("a fixed tolerance such as 1e-9 is too tight for an ill-conditioned
case, or far too loose for a well-conditioned one, where a kernel a hundred times past its rounding still passes") is
the rule here: a floor is either measured (a small multiple of the worst over the platforms) or derived (a rounding
bound of the computation, with its derivation beside the test).

Fix. `oracles.py apply` and `check` refuse a floor above 8x the case's measured gap on the ledger platform unless the
test passes `floor_derived="..."` naming its bound; re-derive or re-measure the 119 (one rerun on CI's `measured.json`
gives the numbers). A tightened floor is a tightening, so `raises` needs nothing.

### X5-5 PRINCIPLE: the mutation pass never mutates `rheon-polars`, which several parts' TEST fixes assume it does
`.github/workflows/mutants.yml:74-77` (scope: rheon-core and `span.rs`), `:127-129` (`CHANGED_SCOPE`), `:372` (the
weekly pass: `--package rheon-core`). `git diff --shortstat v2.0.0 3d174eac1 -- crates/rheon-polars/src`: 129 files,
56,172 lines added; the crate's sources hold 549 `#[test]`s and its `tests/` 63 files.

What is wrong. The scope was set when `rheon-polars` was held mostly by pytest, which `cargo mutants` cannot run, so
mutating it would have reported pytest-covered code as surviving. Since 2.0.0 the windows engine, the formula reader,
bars, merge, the spec layer and the stream each grew their own Rust tests, and the parts' fixes add more on the
premise that the mutation pass sees them: P1a-5 (the brute-force grid "which `cargo mutants` does not see"), P2-10 (the
formula reader), P3-16 (a Rust twin of the registry lists "so `cargo mutants` sees them"), P4b-18 (`check_threshold`).
For every file but `span.rs` that premise is false: those tests are worth having, but no mutant will ever test them.

First principles. Mutation testing's question, "would a broken line fail a test?", is as live for the 56k lines of
engine code as for the models, and the crate now holds the Rust tests that can answer it for most of them.

Fix. Add `crates/rheon-polars/src/**` to `CHANGED_SCOPE` (the shard count is sized by `changed-list`, so the cost is
measured, not guessed), with survivors that only a pytest test kills entered in `mutants_tolerated.toml` naming that
test; run one weekly pass over the crate to size the backlog before turning the changed-lines report to failing for
it. Tell the P1a, P2, P3 and P4b fixers that their Rust tests count only once this lands.

### X5-6 PRINCIPLE: thirteen tests hold ten recorded defects as passing; five are named by no part
Rust (`X5-evidence/should_panic_all.txt`, read one by one): `stats/band_tests.rs:654` (DIAG-9),
`specification.rs:1871`, `:1897` (DIAG-3 (1), DIAG-7) — M22-2; `glm/review_tests.rs:500`, `:521` (GLM-4),
`expectile/review_tests.rs:483` (EXP-2) — M8-9; `bocpd/review_tests.rs:219`, `hmm/review_tests.rs:375` (the compact
encoding) — settled by CC3; **`windows/far_tests.rs:406`, `:436` (WIN-8: a mean over a long null run sinks into the
subnormals and reads 33, then null, where 46 is right), `garch/review_tests.rs:207` (GARCH-4 (1): a series at a scale
of 1e-80 never starts), `rheon-polars/tests/review_surface.rs:309` (SPEC-10 (3): `refit_budget` with no refit
accepted on `huber`, `quantile`, `sgd(loss="huber")`)**. Python: **`tests/test_rolling_extrema.py:341`, a strict
`xfail` since 2026-11-23: a row of weight 0 moves a formula target's rolling extremum and counts on its row clock, a
hard-rule-9 violation**. The bold five are cited by no REVIEW file (grep for WIN-8, GARCH-4, SPEC-10 and the test
names). The other 12 `should_panic`s are panics the code raises by design.

What is wrong. Each is a confirmed wrong answer, recorded 2026-11-23 as "the user's call" or "for a later batch",
and turned into a test that passes while the defect stands. The pattern is honest (the test fails when the fix lands)
but invisible: no count, no gate and no release check sees an open defect held this way, so the release road's "all
bugs first" has no instrument.

First principles. A known wrong output is a bug whatever its fix costs; the user directed on 2026-11-30 that review
findings be fixed. Holding it as a test is fine until the release; past the release it is a shipped defect.

Fix. Route the five uncited ones: WIN-8 to the P1a fixer (the record's option (d) in `REVIEW-2026-11-23-OUTCOMES.md`,
fix by principle), GARCH-4 (1) to the M3 fixer (a power-of-two rescale at the start is unreleased layout, free now),
SPEC-10 (3) to the P3 fixer (a refusal on 2.0.0 kinds needs a load path for 2.0.0 states: refuse on a new spec,
accept and warn on load), the rule-9 extremum to the CC1 fixer; delete the compact pair with CC3. Then mark the class:
every such test carries `DEFECT: <id>` in its doc, `tests/test_repo_hygiene.py` lists them, and
`release_version.py --publish` refuses while the list is non-empty.

### X5-7 PRINCIPLE: the defaults users run are decided in the plumbing, so the core's goldens, fixtures and contract run the non-default
`crates/rheon-polars/src/stream/model_cfgs.rs:598`, `:833`, `:842` (`adaptive_start: warm_rows.is_none() &&
warm_span.is_none()`), the same for `adaptive_refit` in `glm`/`expectile`. Counted: `adaptive_start: false` 8 times in
`crates/rheon-core/tests/` and 17 in `src` tests, `true` 0 and 0; `adaptive_refit: false` 11 and 5, `true` 0 and 7.
The parts' instances: M3-6, M3-7, M4-11, M8-8, M8-11; and M20's verdict that the river parity harness runs
`merit_preprune=False, max_share_to_split=1.0`, "the two defaults the defects sit behind".

What is wrong. Every core test builds a `GarchCfg`, `DccCfg`, `GlmCfg` or `ExpectileCfg` by struct literal, where the
field defaults to the non-adaptive form; the bank turns the adaptive form on for every spec without `warm_rows`. So
the form every default user runs has no golden, no frozen state, no contract probe (zero weight, the `n_eff`
recursion, predict-is-the-step) and, for `garch`, no arch comparison (M3-7: `start_of` always passes `warm_rows`).
The same mechanism, a test fixture written to make the comparison easy, is how M20's defects hid.

First principles. A test of a model is first a test of what a user gets from `rp.spec.<kind>(name, ...)` with nothing
else said. That should be one definition, reachable from the core.

Fix. Give each core `Cfg` a constructor that is the spec's resolved default (or make `Default` it), used by
`model_cfgs.rs`; then one registry test over `ModelKind::KINDS` in `rheon-polars` that takes each kind's minimal spec
(`tests/test_model_registry.py`'s `MINIMAL` in Rust) through a golden, a frozen bank fixture and the contract's
probes. A parity harness that must turn a default off says why in its docstring and has a twin at the defaults.

### X5-8 PRINCIPLE: the oracle ledger has no release sign-off; 63 raises since 2.0.0 were accepted one at a time
`scripts/oracles.py` (no `release-check`; `budgets.py:655-722` has one: a case past `meta.drift_signoff` = 10% since
the last release fails without a `[[signoff]]`); `oracles.toml` `[[raised]]` (`X5-evidence/oracle_raises_since_200.out`).

What is wrong. Since 2026-11-19, 63 ledger numbers were raised, each with a reason; the largest are PLAN 587's
adaptive starts and refits: `convergence.expectile.consistency_at_500` 3.67x, `convergence.glm.consistency_at_500`
1.85x, `second_opinion_garch.arch_grids.egarch_985_d.p95` 1.85x, `second_opinion_dcc.dcc_batch.dcc3_t5_gap_se` 1.38x.
Budgets bound the sum of a release's raises; the ledger, which holds accuracy rather than speed, does not, so a release
can move a model several times further from its oracle with no one seeing the total.

First principles. The user's ratchet rule ("we want to avoid slipping ... repeatedly") is about the sum, and accuracy
against an oracle is the quantity the library exists to keep.

Fix. `oracles.py release-check VERSION`: each case's gap against the last release tag's `oracles.toml`, failing past
a stated share without a `[[signoff]]` for the version; call it from `release.yml`. The 587 set then reaches the user
once, as one table, at 585.

### X5-9 TEST: twelve kinds register no oracle-ledger group, so drift inside their bounds is invisible
`X5-evidence/kind_coverage.out`, `ledger_by_testfile.out`: no group for `seqtest`, `hawkes`, `power_variation`,
`tdigest`, `ddsketch`, `ewm_moments`, `ar`, `spectral`, `vector_ar`, `random_cut_forest`, `dist_fit`, `gmm`; `sarima`
has only `sarima_filter.filter_grid` (the given-parameters filter, not the estimator). `docs/TESTING.md`, "The oracle
ledger": a single-seed second opinion "whose bound has room, and that no grid covers ... gains a twin in
`tests/test_second_opinion_grids.py`".

What is wrong. Where the oracle agrees to rounding (`ar`, `spectral`, `ewm_moments`, `hawkes`' fit) a tight fixed bound
does the ledger's job. Where it is statistical, the bound has room and the rule says register: `gmm` against
scikit-learn's `GaussianMixture` at 0.02 on weights, 0.06 on means, 0.08 on covariances (`test_second_opinion_gmm.py:89-91`);
`tdigest`'s rank error against the `tdigest` package (`test_tdigest.py:107-109`); the six `dist_fit` families against
scipy's gain (`test_second_opinion_nig.py:97-132`, bounds of 0.3 to 3 times χ²); `ddsketch`'s reads within `alpha`;
`sarima`'s estimator (M12-21); `vector_ar`'s selection. Each can drift to its bound without a failure.

Fix. A twin each in `test_second_opinion_grids.py` (50 seeds, recorded), starting with `gmm`, `dist_fit`, `tdigest`
and `sarima`'s estimator on the specs M12-21 names; the rules test gains "every kind in `ModelKind::KINDS` has a group
or a `LEDGER_EXEMPT` entry saying its oracle is exact".

### X5-10 TEST: both sides of every threshold and non-degenerate cases, as a library-wide pattern
Measured (`X5-evidence/threshold_consts.py`, `.out`): of 474 named numeric constants in `rheon-core` and `rheon-polars`
sources, 188 are used in a comparison, and **93 of those 188 are named by no Rust or Python test** (garch 11,
dist_fit 11, dcc 6, expectile 5, bank 5, ewcov 4, ...). Naming is not the only way to test a threshold, but it is how
a both-sides test is written so that it survives a retuning; the count is an upper bound on the gap and matches the
parts': one-sided or absent thresholds in M3-7, M4-11, M5-12 (d, e), M8-11, M10-12, M11-11 (d), M12-20, M15-15,
M15-16, M16-11, M17-11 (1), M18-11, M19-13, M20-14, M22-10, P1b-8, P4b-18, P5-17, X1-12 (weight 0), X2-10.
Degenerate or easy-only cases, the second half of the same pattern: M1-5 (targets of mean near 1), M2-13 (independent
noise about a centre), M3-7 (persistence ≤ 0.98, no real returns), M4-10 (interior DCC truths), M5-12 a (quantile
grids, the ideal sample), M8-11 (unit-scale designs), M9-14 (three specs), M12-21 (three simple SARIMA specs), M14-15
(Gaussian and uniform rows), M15-16 (one pair, continuous rows), M16-12 (simulated events only), M19-13 (two features),
M20-15 (nine refreshed levels), M21-14 (whole-number weights), P2-12 (`invert` on one smooth family), P4b-17 (five-row
frames), P7-17 (struct-built inputs, no bank output).

What is wrong. The rule (PLAN 550, the user's both-sides rule) is written; nothing checks it, so each new kind's
author picks the stream that makes the oracle agree and the threshold that the stream lands far from. The parts
found it in 20 of 30 parts independently.

Fix. A hygiene test over `rheon-core`'s comparison constants: each is named by some test or listed with a reason
(a cap, an iteration limit, an output's own range); the list starts as today's 93 and only shrinks. For realism, the
registry test of X5-7 runs each kind's default on one realistic stream (X5-14's datasets), held to its oracle where
one exists.

### X5-11 TEST: the state-fixture machinery regenerates everything, tolerates 4,500 ulps across platforms, and holds forms by a hand list
`crates/rheon-core/tests/state_fixtures.rs:4274-4291` (`regenerate_when_asked` deletes and rewrites every file),
`:683` (`TOL = 1e-12`), `:1031-1037` (the kept and current sets must share a writer), `cases/mod.rs:6246-6248`
(`writer()` = OS-arch), `:6268-6279` (`agree`: `|got − want| ≤ tol·(1 + |want|)`); the forms lists
(`state_fixtures.rs:2441-2472`, `:2573-2591` and siblings). Counted: 1,292 fixture files (current and v61–v71) are
`macos-aarch64`, four are `linux-x86_64` (`dist_fit`, `dist_fit_floc`, `tdigest`, `tdigest_merged`, written by cloud
sessions).

What is wrong. (a) `PRINT_STATE_FIXTURES=1` rewrites all 284 current files with this machine's writer, so a fixer
who changes one model on a Mac flips the four Linux files' writer label and continuation bits, and every fixer this
release reverted that churn by hand (FIX-BRIEF says so), where a mistaken revert can drop a legitimate move. (b) The
exact-conversion check requires a kept set and the current set to share a writer, so the current set can only ever be
regenerated on the platform that wrote v71: a cloud session cannot regenerate fixtures at all. (c) On a non-writer
platform every continuation output is compared at a relative 1e-12, about 4,500 ulps at unit scale and absolute below
1, for every field; CLAUDE.md:152-156 says a libm-touched field is compared within a stated ulps tolerance and every
other field bit-exact. Neither half holds, and the second cannot: arm64 and x86-64 take different Cholesky kernels
(`solve.rs:1103-1112`), so non-libm fields differ by platform anyway. (d) "a fixture must freeze every form a layout
can take" is enforced by hand-written lists of forms held non-empty, and twelve part findings are forms missing from
them (M1-7, M3-6, M5-12 f, M6-12, M8-8, M12-22, M14-16, M16-13, M17-11 (4), M19-14, M21-15, P1b-5/P2-11).

First principles. A regeneration should rewrite what changed and nothing else; a cross-platform tolerance should be
the derived bound of what differs (libm calls and kernel choice), stated where it is used; and "every form" is a
property of the types, so it can be read off them.

Fix. (a) `PRINT_STATE_FIXTURES=<case>[,<case>]` regenerates named cases, and in the all-cases mode a file whose bytes
are equal and whose continuation agrees within the cross-writer bound is left as written. (b) Hold the exact
conversion per case to the writer of that case's kept fixture, so a mismatch skips with a note rather than forbidding
regeneration elsewhere. (c) Restate the rule as it is true (continuations agree within a bound derived from the libm
calls and the factorization kernel, stated per kind) and derive `TOL` per kind. (d) Derive the forms: trace the state
types with `serde-reflection` (MIT/Apache, test-only, allowed by rule 12) or take the union of key paths over all
decoded fixtures, and fail when an optional field or enum variant of `ModelState` appears in none.

### X5-12 TEST: `quick.sh`, the workers' only test of a change, misses most oracle files
`scripts/quick.py:151-160` (`named_after`: a test file's stem, underscores dropped, must start with the module's
name), `:75-99` (`ALIASES`). Measured (`X5-evidence/quick_reach.out`, `quick_prefix.out`, `quick_dryrun.out`): 42 of
59 oracle-named test files are reached from no source path; 53 of 137 source modules map to no Python test file
(among them `streampca`, `health_ks`, `sandwich`, `influence`, `lincon`, `qp`, `tails`, `psquared`, `tdigest_model`,
`ddsketch_model`, `class_metrics`, `breaks`). A change to `garch.rs` runs `test_garch.py` and `test_garch_x.py` and the
`garch` hash guard, not `test_second_opinion_garch*.py`; `drift/adwin.rs` misses `test_second_opinion_drift_kinds.py`
(river's ADWIN); `streampca.rs` runs no Python test.

What is wrong. Under "agents test changes, no full gate", `quick.sh --extended` is what a worker or cloud session
runs before handing a branch over; the hash guard catches moved outputs of ledger groups, but the second-opinion tests
outside the ledger (the essentials' single-seed comparisons) are reached only at the wave's full gate, where a failure
costs a gate cycle and a re-dispatch.

Fix. In `named_after`, strip `second_opinion_`, `oracles_`, `reference_` and `convergence_` before matching, on a word
boundary (the naive form maps `pa` to `test_reference_pages.py`); add the missing `ALIASES` (`streampca` → `pca`,
`health_ks` → the feature-health tests, `class_metrics` → `classification_metrics`, `tdigest_model` → `tdigest`,
`ddsketch_model` → `ddsketch`); and map a model module to every test file that builds its kind (`rp.spec.<kind>(` or
`"type": "<kind>"`), which is the dependency the name stands in for. `quick_prefix.py` shows what the prefix rule adds.

### X5-13 TEST: Rust tests compute matrix results by hand, and integration tests cannot reach `crate::oracle`
`crates/rheon-core/src/kalman/tests/nonlinear.rs:951` (`invert_small`: Gauss-Jordan with no pivoting, the oracle for
the fixed-lag smoother's gain), `crates/rheon-core/tests/readiness.rs:889` (`invert3`); `src/lib.rs:136-137`
(`#[cfg(test)] mod oracle`). Beside the parts' instances of the same rule: M9-15 (`prior_tests.rs`' own elimination),
M14-16 (the decayed MI's reference is the code under test), P1a-5 (the exact arms built from the implementation's own
`OrdSide`), M22-10 (the Kish `64 ε` copied into the brute force), M19-13 (`gmm`'s Rust oracle is its own EM), M20-14
(the regressor's "exact parity" longhand repeats the decision rule), M3-7 (an expectation computed from the fit's own
`se_ok`), M10-10 (numpy replaying the Rust recursion).

What is wrong. CLAUDE.md: a matrix result in a Rust test comes from `crate::oracle`, which shares no arithmetic with
`solve.rs`. Two more test modules do it by hand, one without pivoting. The integration tests under
`crates/rheon-core/tests/` are a separate crate and cannot see a `#[cfg(test)]` module, so the rule cannot be followed
there at all.

Fix. Replace both with `crate::oracle::inverse`/`solve`; expose the oracle to the crate's own integration tests behind
a test-only feature (`[features] test-oracle = []`, `#[cfg(any(test, feature = "test-oracle"))]`, and a
`[dev-dependencies] rheon-core = { path = ".", features = ["test-oracle"] }`), so `readiness.rs` and its siblings use
it. One hygiene test can then grep test modules for hand-rolled elimination loops.

### X5-14 TEST: 37 of 47 kinds have no known dataset, and the dev group already ships several
`X5-evidence/kind_datasets.out` (the record's "known dataset" column): only `ewridge`, `rls`, `quantile`, `ftrl`,
`ew_cov`, `sgd`, `kmeans`, `bocpd`, `realized` and `power_variation` have one. The round's completion criterion
(memory, PLAN 546) is oracle coverage on every data set; the parts asked for real data in M3-7 (returns), M4-10 (a
return panel), M12-21 (`co2`, `sunspots`), M14-15 (returns), M16-12 (trades), M5-12 f (heavy tails).

Datasets inside packages the dev group already installs, so hard rule 1 holds and nothing is downloaded
(`X5-evidence/packaged_datasets.out`, loaded here): statsmodels' `co2` (2,284 weekly), `sunspots` (309), `nile` (100),
`macrodata` (203 × 14), `elnino`, `star98` (binomial GLM), `scotland` (Gamma GLM), `cpunish` (Poisson GLM);
scikit-learn's `diabetes` (the LARS paper's); river's `Phishing` (1,250) and `Bananas` (5,300). Already cached by
the suite: Binance's BTCUSDT minutes and ETCUSDT trades, Fränti's sets.

Fix. One known-dataset case per kind, held to the kind's oracle on that data: `sarima`, `ar`, `holt`, `spectral` and
`stl` on `co2` (season 52) and `sunspots` (statsmodels' own `ar_select_order` example); `vector_ar` on `macrodata`
(statsmodels' VAR example); `kalman` on `nile` (the local level model's textbook series); `glm` on `star98`,
`scotland`, `cpunish` against statsmodels' `GLM` (its own examples); `lasso` on `diabetes` against scikit-learn's
`lars_path`; `garch`, `dcc`, `deco`, `dist_fit`, `tdigest`, `ddsketch` and `hawkes` on the cached Binance series;
`hoeffding_tree_classifier` on `Phishing` against river; `gmm` on a Fränti set against scikit-learn.

### X5-15 DOC: the oracle map is missing three kinds and marks COVERED what the parts showed is not
`docs/records/ORACLE-COVERAGE.md` (eighth pass, `97b9444c`): no row for `dist_fit`, `sarima` or `gmm`; `:405`
(`half_space_trees`: "exact mass/score parity" — M20-13: no such test), `:406` (`random_cut_forest`, `[L]` and known
truth, though `rrcf` builds the same tree distribution — M20-12), `:318`, `:267` (the trees: the parity harness turns
two defaults off, the regressor's "exact parity" repeats the code's rule — M20-14), `:319` (`bandit`, every oracle case
at `half_life=inf` — M7-9), `:360` (`garch`'s start: the start arch is held against is never the default adaptive one
— M3-7), `:362` (`dcc`: rmgarch is installed by the R job — M4-10), `:333` (`dependence`: clock windows held to
nothing — M14-14); `:178`, `:204`, `:287`, `:316`, `:327`, `:451`, `:490`, `:509` (paths under `crates/online-core/`);
`:195` ("67 groups and 777 cases"; 115 and 1,159 now). `docs/TESTING.md:141-218`: the reference table has no row for
`sarima`, `gmm`, `dist_fit`, `vector_ar`, `krls`, `isotonic`, `dependence`, `bandit`, `half_space_trees` or
`random_cut_forest`.

What is wrong. The record defines COVERED as "an oracle or a known dataset holds the feature at the forms a user
reaches, including its default"; at least eleven rows fail that definition (the map below gives each), and it is
"kept current by hand", which is how three kinds landed without a row.

Fix. Adopt the map below as the record's ninth pass (rows for the three kinds; the eleven rows to PARTIAL with the
part finding as the reason); add the ten rows to TESTING.md's table; fix the paths and counts. To stop the drift: a
test over `ModelKind::KINDS` that each kind has a row in the record's inventory (the rows are `|`-tables, so a test can
read them) and, per X5-9, a ledger group or an exemption.

### X5-16 DOC: CLAUDE.md and TESTING.md overstate what runs before a push, and TESTING's counts are stale
CLAUDE.md:82 ("the full suite runs before every push to `main`, always"); `docs/TESTING.md`, "Two tiers" (the
extended tier is "every test but the soak tests and the oracle grids", which is right); `docs/TESTING.md:9-13`
(2,653 Rust tests and 7,211 pytest cases, counted 2026-10-24), `:1257` ("Sixty-seven groups ... 777 cases"),
`:1043-1056` ("`garch` alone calls the `libm` crate", false at this commit; X1-8 owns it).

Fix. CLAUDE.md:82: "the full tier (every test but the oracle grids, which `oracles.yml` runs on every push, and the
soak) runs before every push"; recount TESTING's figures at the fix wave's sha.

### X5-17 TEST (low): the SDE list's completeness test reads only direct mentions; M9-12's premise is partly wrong
`tests/test_cpu_paths.py:316-329` (a module is "needed" when its own text says `faer`, `crate::oracle`, `pulp` or
`is_x86_feature_detected`); `.github/workflows/cpu-paths.yml:95-102`. `lincon.rs` (`use crate::solve::SpdFactor`) and
`spec_ext.rs` (`use crate::solve::{..., solve_in}`) factor through `solve.rs`, have tests, and are not in `SDE_TESTS`.
On M9-12: the weekly Sandy Bridge leg (`-snb`, `avx2=false fma=false`) runs `solve::small_tests::
the_column_loop_is_faers_to_the_bit_on_both_sides_of_its_range`, which calls `cholesky_seq` at orders 13 to 65; there
`crate::sgd::x86_v3()` is `None`, so `cols_dispatched` takes `llt_cols::<false>` (`solve.rs:1103-1106`). So the unfused
loop runs weekly under SDE; M9-12's direct test is still right, because nothing reaches it per push.

Fix. Make "needed" transitive: a module that imports from a needed module is needed; add `lincon::` and `spec_ext::`.

### X5-18 TEST (low): `test_fourier.py` holds Polars' sine to numpy's, which numpy chooses by CPU
`tests/test_fourier.py:181` (`_bits_differ(mine, np.c_[np.sin(x), np.cos(x)]) == 0`), `:11` ("numpy's `sin` and
Rust's are the platform's libm here"). P6's pointer, confirmed by reading: numpy dispatches its float64 loops at run
time by the CPU's features and its own build, so the equality is a property of the runner and numpy's version, not of
the claim. Python's `math.sin` is the C library's `sin` on every platform, the one Rust's `f64::sin` calls. Fix: compare
to `math.sin`/`math.cos` over the column.

## Oracle coverage, kind by kind (deliverable 1)

T = third-party library, L = longhand, D = known dataset, G = oracle-ledger group. "Status" is by the record's own
definition (COVERED includes the default form). Gaps cite the part finding that shows them.

| kind | third-party oracle (T) | G | D | status | gaps |
|---|---|---|---|---|---|
| ewridge | sklearn `Ridge`, statsmodels `RollingWLS`/`WLS`, numpy | Y | NIST StRD | COVERED; evidence and parent prior PARTIAL | M9-14 (evidence: three specs), M9-15 (own elimination), M10-13 (constraints under a window) |
| rls | padasip `FilterRLS`, statsmodels | Y | NIST | COVERED | — |
| lasso | sklearn, KKT | Y | none | COVERED | M7-11 (positive sweep: no Rust KKT); D: sklearn `diabetes` |
| kalman | filterpy, statsmodels | Y | none | PARTIAL at default | M1-6 (learned-noise `loglik`/`mahal` held to nothing), M1-12 (forecasts' default form), M1-5 (targets of mean near 1); D: `nile` |
| huber | sklearn `HuberRegressor`, statsmodels `RLM` | Y | none | COVERED | M19-15 (span refit on sparse labels) |
| quantile | statsmodels `QuantReg` | Y | Rdatasets | COVERED | X2-10 (warm-up at a short half-life) |
| ftrl | river, Vowpal Wabbit | Y | LIBSVM | COVERED | M6-11 (`standardize` under uneven weights) |
| ew_cov | river, pandas, scipy, numpy | Y | NIST NumAcc | COVERED | M11-11 c (shrinkage paths) |
| sgd | sklearn `SGDRegressor`/`SGDClassifier`, river | Y | LIBSVM | PARTIAL (variants at default) | M6-12 (mapped variant step), M6-10 |
| pa | river `PARegressor` | Y | none | COVERED | M6-10 |
| holt | statsmodels `Holt`/`ExponentialSmoothing`/`WLS`, pandas | Y | none | PARTIAL (ETS forms) | M13-16 (heuristic start, damped forms vs a noise-free process); D: `co2` |
| kmeans | sklearn `KMeans` | Y | Fränti | COVERED; seeding PARTIAL | X2-6 |
| micro | scipy `connected_components` | Y | none | COVERED | — |
| ew_class | sklearn `GaussianNB`, scipy | Y | none | COVERED | M11-11 e (window with decay and a prior) |
| seqtest | none builds (confseq) | N | none | L only (record accepted) | — |
| marginal | scipy, sklearn stump, statsmodels `acf`/`ccf` | Y | none | COVERED | M7-10 (MARG-1's other three corrections) |
| deco | scipy (`loglik`); dynamics L | Y | none | PARTIAL | M14-15 (Gaussian and uniform only); D: Binance |
| rcov | hfhd `mrc`/`krvm` | Y | none | COVERED | M11-11 d |
| hmm | hmmlearn, statsmodels `MarkovRegression`, sklearn QDA | Y | none | COVERED | M2-13 |
| corrchange | statsmodels `S_hac_simple`, `breaks_cusumolsresid` | Y | none | PARTIAL at default | M15-15, M15-16 (Bonferroni over several features untested) |
| bocpd | `bayesian_changepoint_detection`, scipy | Y | TCPD | COVERED | M16-11 (defaults on a long quiet stream; NB hazard vs `scipy.stats.nbinom`) |
| audit | scipy, statsmodels, datasketch | Y | none | PARTIAL | M17-11 (HLL p = 9..16 regimes) |
| glm | statsmodels `GLM`, glum | Y | none | PARTIAL at default | M8-11 (adaptive refit vs batch; designs off unit scale), M1-5; D: `star98`, `scotland`, `cpunish` |
| hawkes | tick | N | none | COVERED (fit), PARTIAL (ties, marks) | M16-12; D: Binance trades |
| expectile | statsmodels `RLM(MQuantileNorm)`, scipy | Y | none | PARTIAL at default | M8-11 (adaptive default vs batch; τ ≥ 0.99) |
| garch | arch | Y | none | PARTIAL at default | M3-7 (default start never held to arch; no real returns), M3-6 |
| dcc | none in Python; R `rmgarch` installed by the R job | Y | none | PARTIAL; T available | M4-10, M4-11 |
| realized | hfvol, R highfrequency, yuima | Y | Binance | COVERED | M4-1's flag size |
| pca | sklearn `IncrementalPCA`/`PCA`, scipy | Y | none | COVERED | — |
| power_variation | arch, hfhd, R yuima/highfrequency/sandwich | N | ETCUSDT | COVERED | M4-3, M4-9 |
| tdigest | `tdigest` package, numpy | N | none | PARTIAL (tails) | M21-16 |
| ddsketch | `ddsketch` package, crick, numpy | N | none | PARTIAL (windows) | M21-13, M21-14, M21-18 (numpy's `inverted_cdf` written by hand) |
| ewm_moments | scipy, statsmodels, pandas, Polars | N | none | COVERED | M11-11 a, b |
| ar | statsmodels `AutoReg`, `WLS` | N | none | COVERED | M12-21 (select with `se_coef`, a break under a window); D: `sunspots` |
| spectral | scipy `periodogram`, `lombscargle` | N | none | COVERED | M13-16 |
| isotonic | sklearn `IsotonicRegression` | Y | none | COVERED | M20-15 (near-ties, decayed removal) |
| vector_ar | statsmodels `VAR` (IRF, FEVD, causality) | N | none | PARTIAL | M13-16 (`ridge > 0`, `select` before `df ≥ k`, tails vs scipy); D: `macrodata` |
| krls | sklearn `KernelRidge`, `Nystroem` | Y | none | PARTIAL | M19-15 (feature scale, a decayed dictionary that moves) |
| dependence | sklearn `mutual_info_score`, scipy | Y | none | PARTIAL | M14-14 (clock windows held to nothing), M14-16 |
| hoeffding_tree_classifier | river | Y | none | PARTIAL at default | M20 verdict (parity off two defaults), M20-14; D: river `Phishing` |
| hoeffding_tree_regressor | river (a band) | Y | none | PARTIAL | M20-14 |
| bandit | mabwiser | Y | none | PARTIAL | M7-9 (no decay, no weights) |
| half_space_trees | river (AUC and bounds) | Y | none | PARTIAL | M20-13 (bit parity claimed, untested) |
| random_cut_forest | none used; `rrcf` computes it | N | none | GAP by the rule | M20-12 |
| dist_fit | scipy (t, Johnson SU, NIG), arch `SkewStudent`, statsmodels | N | none | PARTIAL; no record row | M5-9, M5-11, M5-12 |
| sarima | statsmodels `SARIMAX` | filter only | none | PARTIAL; no record row | M12-21, M12-22; D: `co2` |
| gmm | sklearn `GaussianMixture` (Python only) | N | none | PARTIAL; no record row | M19-13 (Rust oracle is its own EM), M19-14 |

Beyond the kinds, the parts' oracle gaps in operators and diagnostics: P1a-6 (`rolling_quantile` at one level), P1b-8
(harmonic variance against a known noise), P2-12 (`invert`: bracket away from 0, decreasing, flat at the root),
M10-10 (HC0 to HC3 indistinguishable on the test's frames), M10-12 (weighted Cook's distance and DFBETAS held to a
sign), M18-10 (conformal variants: no Rust test), M18-11 (asymptotic KS held to `< 1e-3` absolute at p ≈ 1e-7), P7-17
(eval helpers on struct-built inputs), and P4b's pointer: `bar_forge` is the bars' one third-party oracle;
`ml4t-engineer`, `mlfinpy` and `finmlkit` were checked once outside the suite (`BARS-DESIGN.md:583-595`) and one of
them, licence permitting, belongs in the dev group as a second opinion.

## Tests that cannot fail, as one class (deliverable 3)

| form | instances |
|---|---|
| a confirmed defect held as a passing test | X5-6's thirteen (M22-2, M8-9, CC3; five uncited) |
| a bound wider than the effect it must see | M10-10 (5% bound, 0.44% effect), M18-11 (absolute 1e-3 at p ≈ 1e-7), X5-4 (119 ledger floors at 10x to 110,000x), M5-9 (a lenient "exact" decrement), P1a-6 (`adjust=True` "to 1 ulp" at `rtol=1e-14`), X5-11 (c) (cross-writer 1e-12) |
| the default switched off in the test | X5-7 (M3-6, M3-7, M4-11, M8-8, M8-11; M20's parity harness), M16-11 (caps set below the default), M1-6 (fixed `obs_var` where the default learns it) |
| an oracle that is the code or shares its arithmetic | X5-13 (M9-15, M14-16, P1a-5, M22-10, M19-13, M20-14, M3-7, M10-10, and two more here) |
| a test that never runs the case it names | M5-11 (`mode in 0..4` never reaches GED or NIG), P1a-5 (dead brute-force arms), M22-9 (roll calls that do not roll), P5-11 (a fifth of the fixtures skippable in silence) |
| an assertion of finiteness, sign or order only | M1-6, M10-12, M14-14, M20-12 |

The mechanisms that would close the class are X5-4 (floors checked), X5-6 (defect pins counted and refused at the
release), X5-7 (defaults from one definition, in the registry test) and X5-13 (the oracle reachable everywhere).

## Checked and sound

- `gate.sh`: both tiers, the token queue, `--locked` on every cargo step, the extension rebuilt before pytest, the
  status table before the diagnostics and the banner last; exit 5 handled only for the essentials' empty `serial` set.
- `test_tiers.py`: every module declares a tier, every `#[ignore]` is `extended:` with a reason, every hard rule's
  tests are in the essentials, every workflow runs the full tier, the oracle shards deal each test once.
- The hash guard's design (24-bit rounding with `bits=52` where the oracle agrees to rounding; enforced only where the
  hashes were written; a moved hash names its `rerun`): sound, and the right way to keep the grids out of the gate.
- `oracles.py`: `raises` over `main`'s first parents, an `ideal` moved either way counts as a raise, `[[retired]]`
  for a dropped key, the elsewhere tolerance writes nothing; `apply` never writes a higher number. Sound apart from the
  floor (X5-4) and the release check (X5-8).
- `budgets.py`: fixed budgets, the tighten-on-gain failure, the scaling ratios within a run, the release drift sign-off
  read from the last release's baseline asset, libfaketime for the hashing seed. Sound; X1-14 (starts and waits
  unbudgeted) and six kinds without an instruction case (`ewm_moments`, `bandit`, `half_space_trees`,
  `random_cut_forest`, `dist_fit`, `gmm`; `X5-evidence/budget_kinds.out`; "a case with no budget is reported, never
  failed", `budgets.yml:18`) belong with X1-14's fix: a kind's first budget is set when it lands, not on its first CI count.
- `build.rs` (both, byte-identical, held equal by a test): discovery of the current set and every `v<N>/`,
  `rerun-if-changed` on the directory, the index written only when it changes. Sound.
- `ci.yml`: the cost policy's expressions (the `== false` default to cheap, pinned by `test_ci_cost_policy.py`), two
  Windows images for two `ucrtbase.dll`s, `--include-ignored`, `--no-fail-fast`, `--test-threads=2` on Windows for
  faer's packing buffers, datasets from cache, artifact, then fetch, with a restored set's skip counted a failure; the
  `bits` job against the newest release. The 2026-11-30 removal of macOS from pushes is sound given the local gate on
  arm64; the release dispatch restores macOS to `ci.yml` and `bits`, so an arm64-only move is caught before a publish.
- `cpu-paths.yml`: each leg proves its chip before its tests (the probe under SDE, OpenBLAS and NumPy's paths), the
  kit's SHA-256 is checked, debug assertions kept in the release build (X5-17 for the list's completeness).
- `mutants.yml`: the memory scope proven per run, TMPDIR off the tmpfs, per-commit concurrency so no push's lines go
  untested, `--run-ignored=all`; sound within its scope (X5-5).
- `release.yml`: the tag on the tested sha with retries that read the remote, verbatim annotation, the version agreed
  in six places, the cross-platform state hand-off; X5-1 and X5-3 are the gaps.
- Platform determinism: the three kinds of comparison in TESTING's "last bits" section and `oracle.rs`'s derived
  bounds (`U`, `LIBM`, `gamma`, `forward_bound`, rounded up) are the right model; X1-8 and X1-9 own the libm and
  5-ulp rule texts; X5-11 (c) and X5-18 are the two places the practice departs from it.
- The pre-existing X5 evidence was re-run where it had failed (`ledger_state.py`'s floor section is replaced by
  `ledger_floors.py`).
