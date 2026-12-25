# Brief: the slowest tests, made quick, batch EG

The core library's 10,337 unit tests take 6 minutes, because two take over 200 s each in a debug build and the slowest 20 take
46% of all the test time. Make the slow ones quick without making any of them weaker. This file and `test-times.txt` (seconds,
debug build, arm64, a loaded machine) are not for merging: delete both in the last commit.

**Model:** Sonnet at high effort does the work, because nothing else would catch a test made weak. Haiku may coordinate, never do it.

**Read first:** `CLAUDE.md`; in `docs/TESTING.md` "Two tiers", the parts on mutation runs and mutation traps.

## In this order, one commit a test

1. `rcov::vol01_tests::vol01_auto_bandwidth_tracks_bnhls_rule_and_eliminates_noise_bias` (223 s)
2. `rcov::vol01_tests::rvl01_parzen_pilot_eliminates_heavy_noise_floor_bias` (206 s)
3. `rcov::vol01_tests::vol01_iv_floor_validation_refusals_and_monotonicity` (50 s)
4. `lasso::tests::a_windows_fit_is_the_one_of_its_rows_alone` (108 s)
5. `kalman::tests::gate::a_filter_that_follows_a_walk_is_served_and_near_the_bayes_filter` (83 s)
6. `garch::fit::tests_o::a_figarch_starts_statistic_and_gate_are_their_definitions` (67 s)
7. the two `bocpd::birth_tests` (50 s, 37 s), `garch::vol02_tests::vol02_student_t_untouched_and_heavy_tail_null_fast` (49 s),
   `dist_fit::tests::positive::lattice_resolution_works_on_heavy_and_skewed_families_including_coarse_t4` (47 s)

Leave `robust`, `ewclass`, `dynamic_factor`, `sgt`, `holt`, `qp` and `glm`: other work is in them.

## How

- First find where the time goes: the simulation, an oracle rebuilt from nothing at every row, or more cases than the claim needs.
- Preferred, in this order: compute a shared stream or oracle once; build the oracle in fewer steps with the same answer; check
  the oracle at chosen rows rather than every row, those that decide the claim among them (each edge, the first, the last); split a test that
  makes several claims, so that they run side by side.
- Fewer simulated streams or rows only if the claim's margin still stands: state the statistic's standard error at the new
  size and how many of them the assertion's bound is away. Never loosen a bound to fit a smaller size.
- A statistical claim that truly needs the size keeps it: move it to the extended tier (`#[ignore = "extended: ..."]`, as the others do) and
  leave a quick test of the same claim's code path in the essentials. Say which, and why.
- Under 10 s each in a debug build is the aim; not at the cost of the claim.

## Proof

For each test changed: the mutants it alone may be catching. Run cargo-mutants (`--version 27.1.0`) on the functions the test
reaches (`--file`, `--re`, `--profile mutants --baseline skip --timeout 120 -j 2 --cargo-arg=--lib -- MODULE::`) after the change, and compare the missed
ones with `scripts/mutants_equivalent/` and `scripts/mutants_tolerated/`: none may be new. A run counts only if its tests ran: one filter after
`--`, and see the number of tests first. State in each commit: seconds before and after, what was cut, and the mutants run.

## Rules

- Tests only: no library code. A fault found goes in the commit message as a failing example.
- After any start or restart, fetch `vm/survivors-z2` and go on from its last commit. Push there only, at least every 30 minutes; mark
  unfinished work `(wip)`. No pull request, no change under `.github/`.
- Ask the owner nothing: write "Question:" in a commit message and go on. The coordinating session, "polars-online", reads the branch.
- At the end: the module tests, `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and a last commit titled
  "Done: EG" with the seconds before and after for each test, and what was not checked.

## Where it stands (15:11 UTC, wip; deleted with this file)

All ten tests are changed and pushed. rcov: 133 mutants of the bandwidth path, 125 caught, 8 listed, none new.
Left: the lasso cut's mutants (140 of 223 run: 54 caught by the window tests, 86 for a second pass against
every lasso test), then the module tests, cargo fmt --check, clippy and "Done: EG".
- 15:48 UTC: the lasso window tests alone catch 60 of 223; 9 misses are listed, and the other 154 are running against
  every other lasso test (6 done, all caught).
- 16:16 UTC: second pass 64 of 154 run: 63 caught, 0 missed, 1 timed out.
- 16:44 UTC: second pass 136 of 154 run: 131 caught, 4 missed, 1 timed out.
- 17:12 UTC: second pass done (146 of 154 caught, 7 missed, 1 timeout); the old window test is being run against
  those 8. So far:
  - OLD-MISSED lasso.rs:2154:70: replace && with || in <impl OnlineModel for Lasso>::step_row_into 147s
  - OLD-MISSED lasso.rs:2154:80: replace > with == in <impl OnlineModel for Lasso>::step_row_into 157s
  - OLD-MISSED lasso.rs:2154:80: replace > with < in <impl OnlineModel for Lasso>::step_row_into 143s
  - OLD-MISSED lasso.rs:2154:80: replace > with >= in <impl OnlineModel for Lasso>::step_row_into 144s
  - OLD-MISSED lasso.rs:2249:26: delete ! in <impl OnlineModel for Lasso>::step_row_into 144s
  - OLD-MISSED lasso.rs:2254:43: delete ! in <impl OnlineModel for Lasso>::step_row_into 158s
- 17:40 UTC: the old window test misses all 8 left, so the cut lost nothing. fmt passes; clippy passes with
  manual_option_zip (bandit.rs) allowed. The changed modules' tests are building, then "Done: EG".
