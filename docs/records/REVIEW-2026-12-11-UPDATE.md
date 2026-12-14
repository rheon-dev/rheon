<!-- kind: record -->
# Update of the 2026-12-11 Review for the Commits After It (2026-12-12)

*Scope:* The 29 commits `main` gained after the commit that [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md) read and ran, from `47f0246` to `52bab89570` (2026-12-12). Two questions were put to them. What do they do to each of the review's 99 findings and 10 run items? And does the new code itself hold up when read and run the way the review read and ran the old? This record holds the answer to the second: 33 new findings in six areas. The answer to the first is a line under every finding of the review, and is summarised here. No code was changed. While this record was being written `main` gained 26 more commits, to `2e11f39`. Those were outside this record's deep look: they were first read against every finding, which is the section [Main moved during the update](#main-moved-during-the-update), and then built and run as one combined change, which is [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md). On 2026-12-13 the review was updated again, for the 159 commits after `2e11f39`, to `2e0494b`: every finding below has a line that says how it stands there, and [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md) has the entry behind each line.

*Status:* As the reviewers wrote it on 2026-12-12, with pointers to the extension added later that day. A line "At `2e0494b`" was added under each finding on 2026-12-13, with a column in the table of findings. When this record was written nothing in it had been acted on and no finding had been put to the owner. The owner's commits to `2e0494b` have since answered many of the findings, and the line "At `2e0494b`" that the update of 2026-12-13 added under each finding says how it stands there.

## What was asked and what was done

The owner asked for the review to be updated from a deep look at the commits made since it was completed. The review was completed against `47f0246`. "Since" was taken to mean every commit after that one up to the tip of `main` on 2026-12-12, `52bab89`. That is 29 commits, and it includes the nine that the review's first version listed as arrived during the review and not reviewed.

**`main` moved again while this was written.** The owner asked on the morning of 2026-12-12, when the tip of `main` was `52bab89`. By the time these records were pushed `main` was at `2e11f39`, 26 commits further on. Everything in this record that was run, was run at `52bab89` or before. The 26 commits were then read against every finding, old and new, without a build: see [Main moved during the update](#main-moved-during-the-update). They had not had the deep look that the 29 had when this was written; they have since, in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md).

**What the 29 commits are.** 64 Rust source files changed (7,098 lines added and 822 removed, tests inside those files included), nine Python files, 24 test files and 17 documents, beside about 900 files of fixtures and kept outputs. They fall into five themes:

| Theme | Plan task | What it does |
|---|---|---|
| The horizon on a clock | task 538, task 536 | `horizon_span` and `robust_se_span`: on a clocked spec the diagnostics read their long-run variances by a Bartlett triangle in time at twice the span, and the span defaults to the `embargo` |
| The breaks' normal score | task 596 | `studentized` is read through Student's t as a normal score from the first row with a spread, and `cusum_sq` runs over a shrunk kurtosis |
| The breaks' long-run factor | task 596 | under a declared horizon the three break statistics are scaled by one long-run factor with a level centring; state schema 73 becomes 74 |
| The smoother on a clock | task 538 | `smooth_span`: a fixed-lag smoother measured in clock time for `kalman` and `hmm` |
| Memory, build cycle and CI | task 665, task 592 | a group of a grouped bank holds less memory (the changelog says about 35% of resident memory at 100,000 groups); the `rheon-testkit` crate; budget raises, oracle and timing fixes |

**How they were reviewed.**

1. **A second build.** `main` at `52bab89` was built beside the build the review used, with the same `dev-wheel` profile and from the same lock files. `Cargo.lock` gained only the workspace's own `rheon-testkit` and `uv.lock` did not change, so no package was fetched. Every comparison below ran the build at `47f0246` (the old build) and the build at `52bab89` (the new build) on the same machine on the same data.
2. **Eight reviewers.** Five took one theme each and read every changed line of it at `52bab89`, with the plan, the changelog and the design records at hand, and ran the new build as they went. A sixth read no code for its own sake: it ran both builds side by side on 947 cases and held the new build to the hard rules on the new options. Two more took the review's 99 findings and 10 run items, half each, re-ran each finding's script under both builds and read the cited code at both commits.
3. **The lead's own checks.** The lead ran the four new findings that matter most with scripts of its own, written without the reviewers' scripts: [HSP-01](#hsp-01), [HSP-03](#hsp-03), [SSP-01](#ssp-01) and [FAC-02](#fac-02). All four came out as filed. The scripts and their outputs are in the runs record.

## How to read this record

- **A finding** has the same lines as in the review, and the same words for how it was checked (read, derived, reproduced, run) and for severity. One line is added, **New or older**: whether the defect arrived with these commits, or is older and was met while reading them. An older defect counts here only where the commits changed its size or its reach, or where a commit's own text makes a claim that the run does not bear out.
- **"Both builds"** in a "Checked" line means the script ran under the old build and under the new one, and the finding gives both numbers.
- **Ids.** The new ids are HSP, BRK, FAC, SSP, MEM and INV. EWR to CEN and RUN are the review's, and link to it.
- **Paths and line numbers** are those of the repository at `52bab89`. `scratch/upd-<area>/<name>` names this update's working files, which like the review's are not in the repository.
- **Where things are.** The findings are here. The lead's four checks, the old build against the new one, the two guarantees on the new options, the re-runs of the review's scripts and each change's own claims put to the test are in [REVIEW-2026-12-11-RUNS.md](REVIEW-2026-12-11-RUNS.md). What was read, what was found sound and the leads not followed are in [REVIEW-2026-12-11-COVERAGE.md](REVIEW-2026-12-11-COVERAGE.md). Both are in their sections headed "Update of 2026-12-12".

## Summary

**The review's findings.** All 99 findings and all 10 run items stand at `52bab89`. None was fixed by the 29 commits and none was refuted. One part of one finding no longer applies in one configuration: [STR-05](REVIEW-2026-12-11.md#str-05)'s `ljung_box` under a horizon on a clock, where that field is now null.

| Status at `52bab89` | Findings | Run items |
|---|---:|---:|
| stands | 98 | 10 |
| stands, changed in size | 1 | 0 |
| partly fixed, fixed, or no longer applies | 0 | 0 |

- **The numbers did not move.** 136 pairs of script outputs were compared, old build against new. Every number that a finding rests on is the same on both. The differences are wall times, memory peaks under load, the order of unordered lists and the like.
- **One finding changed in size.** [CEN-05](REVIEW-2026-12-11.md#cen-05): the commits added a fourth copy of the constant that is one unit in the last place low.
- **Nine findings and run items now also bear on new code**, because the new code was built on the part each is about. They are listed under [The review's findings at the newer commit](#the-reviews-findings-at-the-newer-commit).
- **Where the code moved, the new place is given.** Each finding in the review now has a line "At `52bab89`" with how it was checked there and where its cited code is now.

**The new code.** 33 new findings.

| Severity | New findings | Run on the built library | Not run |
|---|---:|---:|---:|
| High | 2 | 2 | 0 |
| Medium | 11 | 10 | 1 |
| Low | 20 | 18 | 2 |
| **Total** | **33** | **30** | **3** |

36 were filed. Two defects were each found by more than one reviewer working apart: the saved-state refusal three times ([HSP-01](#hsp-01), also filed as FAC-03 and INV-01) and the doubled smoothed values twice ([SSP-01](#ssp-01), also filed as INV-03). Each is counted once.

| Area | Ids | Filed | Counted | Run on the built library |
|---|---|---:|---:|---:|
| [The horizon on a clock: `horizon_span` and `robust_se_span`](#area-hsp) | HSP | 9 | 9 | 9 |
| [The breaks' normal score and the shrunk kurtosis](#area-brk) | BRK | 5 | 5 | 5 |
| [The breaks' long-run factor under a horizon](#area-fac) | FAC | 7 | 6 | 5 |
| [The smoother on a clock: `smooth_span`](#area-ssp) | SSP | 9 | 9 | 9 |
| [Bank memory, the build and test cycle, budgets and CI](#area-mem) | MEM | 3 | 3 | 1 |
| [Invariants and "nothing else moved", tested by run](#area-inv) | INV | 3 | 1 | 1 |
| **Total** | | **36** | **33** | **30** |

**What the commits got right** is under [What held when run](#what-held-when-run): no unannounced change in any output, the hard rules on every new option, and the memory saving.

**After `52bab89`.** `main` gained 26 more commits while this record was written, to `2e11f39`. By reading only: none of the 145 filed findings is fixed there. Three of the review's findings on the trees are fixed in part ([TREE-06](REVIEW-2026-12-11.md#tree-06), [TREE-07](REVIEW-2026-12-11.md#tree-07), [TREE-09](REVIEW-2026-12-11.md#tree-09)), three findings had their cited code rewritten and hold in full, and the refusal of a saved state ([HSP-01](#hsp-01)) reads the same. The code that is new in those commits was not reviewed for this record, and nothing was run. Both have since been done: [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md) holds the runs at `2e11f39`, which bear this paragraph out, and 42 new findings in the new code. See [Main moved during the update](#main-moved-during-the-update).

## The new findings that matter most

In the order a user would feel them. Every number is from a run of the built library.

1. **A state saved before the upgrade is refused as "damaged"** ([HSP-01](#hsp-01), High). A spec with a clock, an `embargo`, no `horizon_rows`, and any of `emit_breaks`, `emit_specification` or `emit_robust_se` is the ordinary clocked forecasting spec with diagnostics on. A state of such a spec saved by the build at `47f0246` does not load at `52bab89`. The message says the file is damaged and to load an undamaged copy; the file is whole. Of 947 old-build states tried, 138 are refused this way, on 18 of the 19 model variants tried, and 8 more (`emit_arch_lm`, `emit_white`) by a spec rule whose own remedy the loader also refuses. No spec given at the load takes any of them. The cause is that `horizon_span` now defaults to the `embargo`, so the loader expects a clock ring that an earlier state cannot hold. Hard rule 5 says a saved state always loads. The lead's check: three of three such states refused, four controls loaded and ran on.
2. **The clock horizon's correction is lost where `gap_cap` is under twice the horizon and such gaps recur** ([HSP-03](#hsp-03), High in that configuration). The kernel is measured on the capped clock and is emptied at every gap past `gap_cap`, while the overlap it corrects lives on the elapsed clock. On a weekday clock stamped in days, with a 21-day target and `gap_cap=1.5`, so that every weekend is capped, a stream with no break raised `cusum` past 1.96 on 29.7% of streams, `break_wald` past its 5% value on 37.6%, and the slope's t by `se_coef_hac` on 23.7% (the lead's 2,000 streams; standard error 0.5 points). With `gap_cap=3.5` the same three read 7.8, 5.3 and 7.4%. At a 10-day horizon the capped case reads 15.2, 17.5 and 12.8%; at 5 days the loss is small (8.8, 8.9 and 8.2%).
3. **`hmm` writes smoothed values twice** ([SSP-01](#ssp-01), Medium). Under `smooth_span` with a weight column, a row of weight 0 that follows a capped gap or a change of session carries every open observation's smoothed value, and the next learned row writes them again. The lead's 80-row check wrote 69 values for 65 observations, four of them twice, with values on a row of weight 0, the same in chunks of 7. `kalman` writes each once. A consumer that sums or joins on `smoothed_for` double counts.
4. **Declaring the horizon switches `break_wald` off for slopes** ([FAC-02](#fac-02), Medium). Every coefficient's variance is scaled by the intercept's long-run factor. For a slope on a feature that does not persist, the overlap does not inflate the slope's variance, so the scaled test is far too wide: on the lead's 400 streams with errors overlapping 5 rows, a slope break of 0.5 was found in 5.8% of streams with `horizon_rows=5` declared and in 100% without it. The old build found 40.5%, so these commits made it worse.
5. **`cusum_sq` is read as a normal and is a centred chi-square** ([BRK-01](#brk-01), Medium). It passes +3 on 0.7 to 1.15% of rows at short memories where a normal passes 0.135%, and 7 to 14% of clean streams raise `cusum_sq > 3` in their first 30 scored rows. The commits turned a larger false alarm on the other side into this one. A chi-square normal score, or the Wilson-Hilferty cube root, removes it.
6. **The size the CUSUMs hold under a declared overlap, 6 to 7%, has a closed form and an inverse** ([FAC-01](#fac-01) with [HSP-04](#hsp-04), both Medium). It is Bartlett's taper reading five sixths of the lag part at a bandwidth of twice the horizon. Inverting the closed form on the same sums held 4.4 to 5.0% on a numpy replica that matches the library to 2.5e-11. On the clock, a flat-top window on the same ring has no such bias.
7. **`max_total_bytes` counts a fraction of what a small group holds** ([MEM-01](#mem-01), Medium, older). 25,000 groups of a five-feature `ewridge` are counted at 31.6 MiB and hold 173 MiB on the new build (313 on the old). The docstring says the heap is 1.1 to 2.2 times the count; it is 5.5 to 27 times. The commits narrowed the gap by removing memory and supplied the measurement that contradicts the text.
8. **Costs that grow with the rows inside a span** ([SSP-02](#ssp-02), [HSP-05](#hsp-05), [HSP-06](#hsp-06)). Each row that closes a smoother's span walks every open observation: at 11 coefficients with standard errors, 2.8 microseconds a row with no smoother against 1,898 with 750 observations inside the span and 6,232 with 3,000. The default `max_state_bytes` holds 116 such observations (near 0.3 milliseconds a row), so a user meets the larger figures on raising the cap to hold a longer span. Under the default cap a chunk of more than about 4,096 rows divided by the number of clock rings is run twice. The exact ring is walked twice a row.

## The review's findings at the newer commit

Each finding in [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md) now carries a bold line "At `52bab89`", after its "Checked" line, and its row in the table of all findings has a status. This section gives what those lines add up to.

- **How a finding was checked.** A finding that the review ran had its script run again, unchanged, under both builds, and the two outputs compared. "Identical" in a finding's line means the same bytes. A finding that the review only read had its cited code read at both commits and the diff between them read. The lines give the script names so that each can be repeated.
- **Line numbers.** The body of each finding keeps the line numbers of `47f0246`, as filed. The new line gives the place at `52bab89` where it moved.
- **Timings and memory** were measured on a machine under load. They agree between builds within the scatter of two runs of one build, and none is a like-for-like timing.

### Findings that now also bear on new code

| Finding | What in the new code it bears on | See |
|---|---|---|
| [LIN-03](REVIEW-2026-12-11.md#lin-03) | The clock form of `se_coef_hac` ends its Bartlett weights at twice the horizon as the rows form does, and under-reads alike: 0.916 of the true spread at `horizon_rows=10`, 0.912 at `horizon_span=10`. The clock form is now the default under a clocked `embargo` | [HSP-04](#hsp-04), [FAC-01](#fac-01) |
| [LIN-02](REVIEW-2026-12-11.md#lin-02) | The clock-lag part added to the meat sits on the same bread, the Gram without the ridge (read, not run on the clock path) | [bears, HSP](#bears-hsp) |
| [TS-03](REVIEW-2026-12-11.md#ts-03) | The span form of the smoother walks every open observation at each close, and the data, not the user, now sets how many there are | [SSP-02](#ssp-02) |
| [TS-01](REVIEW-2026-12-11.md#ts-01) | The `q * D^2` charge cuts the new smoother's reach on an irregular clock well below the how-to's rule | [SSP-05](#ssp-05) |
| [RUN-10](REVIEW-2026-12-11.md#run-10) | A run of null targets cuts the smoother's reach in the same way | [SSP-05](#ssp-05) |
| [GAP2-05](REVIEW-2026-12-11.md#gap2-05) | `horizon_span`, `robust_se_span` and `smooth_span` take 1e-300, 1e300 and a span below the clock's resolution without a word | [HSP-07](#hsp-07) |
| [STR-05](REVIEW-2026-12-11.md#str-05) | `ljung_box` is null under a horizon on the clock, with a notice; the residual the other specification tests read is unchanged | [bears, HSP](#bears-hsp) |
| [STR-04](REVIEW-2026-12-11.md#str-04) | `Breaks::studentized`, which the finding names as the source for its fix, now returns a normal score and not `v / s`. The spread itself is still kept, and the fold that feeds `sigma` is unchanged | [bears, BRK](#bears-brk) |
| [PERF-05](REVIEW-2026-12-11.md#perf-05) | A new example of a budget that tracks the count and not the cost: `bank_ewridge_k5_groups` rose 2.37% while the CPU time of the same case fell | [MEM-02](#mem-02) |

Each area below ends with a section "Earlier findings this change bears on", which has every such link that area's reviewer found.

### Other things seen while re-running

- **A cross-build load can leave `cusum_sq` apart for good.** A state with `emit_breaks` saved by the old build loads at the new one (259 of 259 that are not in HSP-01's class), and `cusum` and `cusum_sq` differ from a from-scratch run by design. Under `breaks_half_life=inf` the difference in `cusum_sq`, up to 10.6, never fades.
- **Rings share `max_state_bytes`.** An `embargo` of 800 rows with four diagnostics on ran on the old build and is refused on the new one at the default cap.
- **Two of the review's scripts have faults of their own** and say nothing about the library: `scratch/perf/measure.py` fails on both builds, and `time02_read_infl.py` does not finish on either.

## What held when run

Run by the sixth reviewer, on both builds or on the new one. The detail is in the runs record.

- **Nothing moved that was not announced.** 947 cases under both builds on the same frames in the same chunks: 15,081 output fields over 2,272,800 rows, compared bit for bit. 1,621 pairs of case and field differ, every one in a class the changelog names (the three break statistics under `emit_breaks`; `break_wald` under a horizon; the three specification tests on a clocked `embargo`; `se_coef_hac` where it now appears). No other field of any case moved. 1,002 state files differ only in the schema number and the checksum.
- **Chunk invariance at the new build, bit for bit:** 999 cases, in chunks of 7, in one chunk, one row a chunk for 310 of them, on 3 threads, lazily, and with a save and a load every 13 rows.
- **No look-ahead on the new options:** 52 specs that use `horizon_span`, `robust_se_span` or `smooth_span`, perturbed one label at a time.
- **Rows of weight 0 learn nothing** on 52 new-option specs and 209 others, with the one exception of [SSP-01](#ssp-01), which writes values on such a row and learns nothing from it.
- **Grouped banks agree across threads:** 1,500 and 4,000 groups at 1 to 8 threads.
- **Saved state.** New to new: 999 of 999 resume bit for bit. Old to new: 542 states without breaks continue bit for bit, 259 with breaks load and differ only in the fields the changelog names, and 146 are refused ([HSP-01](#hsp-01)). New to old: 947 of 947 are refused with a clear message. About 469,000 corrupted loads: none crashed or hung.
- **The memory claim holds.** 100,000 groups of a five-feature grouped `ewridge` hold 35 to 38% less resident memory on the new build by the sixth reviewer's measure and 43% less by the memory reviewer's, where the changelog says about 35%.
- **The new statistics hold their level where the findings above do not apply.** `studentized` rejects at 4.85 to 5.02% from the first scored row. A numpy Rauch-Tung-Striebel smoother matches the `kalman` span smoother to 2e-15, and a forward-backward pass matches `hmm` to 5e-16.
- **The project's own new tests pass on the new build:** `tests/test_smooth_span.py` (28), `tests/test_scaling.py` (16) and the 16 cases of `tests/test_breaks_factor.py`.
- **Speed.** Specs whose outputs did not move show no change in rows a second that these runs can resolve. `emit_breaks` costs 0.83 of the old rows a second, and 0.57 to 0.60 under `horizon_rows=5`, where the changelog's own figure on another machine is 0.72.

## Limits

- **`main` moved again, and the last 26 commits were only read.** Everything said about `2e11f39` in [Main moved during the update](#main-moved-during-the-update) is from the text of the code. Nothing was built or run there, and the new code in those commits was not reviewed. That was done afterwards, in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md).
- **One commit range, one day.** The reviewers had one pass at the new code. Each area's "Not reached" list is in the coverage record.
- **The branch is behind `main`.** This branch is still cut from `ecf36f0`, 20 commits behind `52bab89` and 46 behind `2e11f39`, and `main` was not merged into it, by the repository's rule for branches pushed from outside. So the tree this record sits in is older than the code it describes. A merge of `main` is the owner's to make or ask for.
- **Timings are relative,** as in the review: a `dev-wheel` build on four shared cores under load.
- **Whether a released state file is refused as HSP-01 describes was not run.** The states tried were written by a build of `main` at `47f0246`. The reviewers read the same check on the release's schema and found no loader that would take it, and that is by reading.
- **Three of the 33 new findings were not run on the library** ([FAC-06](#fac-06), [MEM-02](#mem-02) and [MEM-03](#mem-03)); their "Checked" lines say read, derived or reproduced.
- **No proposed fix was implemented.** Where a better answer could be tried from outside, on a numpy replica that was first matched to the library, the finding says so and gives the numbers.
- **Severity is the reviewers' and the lead's judgment,** not the owner's.

## Main moved during the update

*Added later on 2026-12-12: this section is the reading-only pass. The same commits were then built and run, and [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md) replaces it wherever the two differ. That record has each of the 145 at `2e11f39` by run, or by reading at both commits, and 42 findings in the new code, which this section did not look for.*

The deep look in this record stops at `52bab89`, the tip of `main` when the owner asked. While the record was being written `main` gained 26 more commits, to `2e11f39` (2026-12-12). They were given a narrower look, by reading only, and this section is the whole of it. The first version of the review did the same for the nine commits that arrived while it ran.

**What was done.** The 99 findings and 10 run items of the review and the 36 findings filed for this record make 145. Four readers took a share each. For every one of the 145 a reader set the code the finding cites at `52bab89` beside the same code at `2e11f39`, and read the commits' diffs, the changelog and the plan around it. The lead then read again the code behind every verdict other than "untouched" and "moved", and ran a script over every `path:line` that the two records cite. The script, its output and its limits are in the [runs record](REVIEW-2026-12-11-RUNS.md#update-the-cited-lines-at-2e11f39).

**What was not done.** Nothing was built and nothing was run at `2e11f39`: no finding's script, no comparison of builds, no test. The code that is new in these commits was not reviewed for defects of its own. So "holds" below means that the code a finding rests on reads the same, and "fixed in part" means that the code reads as fixed in part. No number was reproduced. `Cargo.lock` and `uv.lock` are the same at both commits, so a build at `2e11f39` would need no new package.

**What the 26 commits are.** 21 commits and five merges. 122 Rust source files changed (7,444 lines added and 1,327 removed, tests inside those files included) and 39 Python files, among 268 files in all. By the plan's own entries:

| Plan entry | What it does |
|---|---|
| 693 | `glm` can gate its predictions on the standard error of the linear predictor, and gains `max_error_inflation` and `emit_error_inflation` |
| 694 | the Mondrian forests: the default `max_state_bytes` goes from 256 KiB to 64 MiB; a load under a cap below the forest's held bytes is refused; a one-time notice when a tree reaches its node budget; pruning by split time where a cap is set by hand |
| 695 | the trees: `grace_period` and `nb_threshold` count Kish rows; a reliability-weighted variance in the regression leaf's scale; squared weights kept in the adaptive tree, the adaptive forest and the rule learner; a new tree layout in state schema 74 |
| 696 | opt-in locally scaled conformal intervals on the regression tree's leaves |
| 697 | an opt-in two-part prior for the classifier tree's naive Bayes leaf |
| 700 | every memory cap is the caller's to raise: the fixed 64 MiB ceiling on a written `max_state_bytes` is removed, a group's cap is bounded by the run's `max_total_bytes` (1 GiB where none is set), and several count limits rise with a written cap |
| 666 | `dot_aug` sums eight slopes an iteration |
| 701 | a study of kriging is entered in the plan; no code |

Beside these, the owner's delegation record of 2026-12-11 gained x86-64 timings of `horizon_span` and `smooth_span`. No code for the findings on their speed ([HSP-05](#hsp-05), [HSP-06](#hsp-06), [SSP-02](#ssp-02)) came with it. Entries 693 to 701 are not in this branch's copy of the plan, which is older, so they are written "plan entry N" here.

### How the 145 stand at `2e11f39`, by reading

| Verdict | Count | What it means |
|---|---|---|
| untouched | 76 | no place on the finding's "Where" or "At `52bab89`" line changed |
| moved | 63 | a place the finding cites sits at other lines, with the same text |
| changed | 3 | the cited code was rewritten, and the finding holds in full |
| fixed in part | 3 | the commits address part of the finding |
| fixed | 0 | |
| cannot tell by reading | 0 | |

The line for each of the 145, with its places at `2e11f39`, is in the [coverage record](REVIEW-2026-12-11-COVERAGE.md#update-the-26-commits-after-52bab89-read-against-the-findings). No finding is fixed. All 33 new findings of this record are untouched, moved, or changed and holding.

### Three findings of the review are fixed in part

All three are in the trees, and all three are by reading.

**[TREE-07](REVIEW-2026-12-11.md#tree-07): `grace_period` counts raw weight while the bound counts Kish rows.** Under `merit_preprune=true`, the default, the split schedule now counts Kish rows as the bound does: `hoeffding_tree_classifier.rs:2235-2251` (`obs_kish_n`) and `hoeffding_tree_regressor.rs:875-890` (`kish_n(obs[0].total_w_w2())`), with `nb_threshold` at `hoeffding_tree_classifier.rs:1017-1023`. The adaptive tree, the adaptive forest of both kinds and the rule learner (`amrules.rs:551-561`) do the same. Under `merit_preprune=False` the schedule and the bound both read raw weight, so the two agree there as well. The builder text is rewritten to say so (`python/rheon/_spec_tree.py:106-108`, `:123-128`). What is left: `sgt.rs` has no diff, and its line `:671` still holds `grace_period` against the raw `n`.

**[TREE-06](REVIEW-2026-12-11.md#tree-06): the HAT and ARF classifiers lack three rules.** One rule of the three is addressed, and that one not in full. The bound's row count now reads `kish_n(obs_tot, sum_slice(&leaf.w2))` under `merit_preprune` (`hat/classifier.rs:1326-1330`, `:1350`; `arf/classifier.rs:912-916`, `:936`). But a bootstrap draw of `k` is still carried as a frequency: `repeated_weights(weight, k)` returns `(k w, k w^2)` (`hoeffding_tree_classifier.rs:692`), so at unit weights the count is still the sum of the draws. The owner's delegation record says the other form was tried and made the comparisons with the reference worse. The other two rules read as before. A leaf is still switched off for good past a class share of 0.99 (`hat/classifier.rs:1301-1307`, `arf/classifier.rs:887-894`), and the Hellinger range is still `log2(classes)` (`hat/classifier.rs:1344-1349`, `arf/classifier.rs:930-935`).

**[TREE-09](REVIEW-2026-12-11.md#tree-09): at the default cap the Mondrian forest's partition is fixed by roughly the first 90 rows.** The default case is addressed. The forests' default `max_state_bytes` is now 64 MiB (`amf.rs:80`, read at `amf/regressor.rs:164-166` and `amf/classifier.rs:99-101`). By the finding's own arithmetic a regression tree now fills after about 23,300 rows at 5 features, where it filled after about 91 (about 34,950 at 2 features and 14,980 at 10, against 136 and 58). The builder text now states the fill point, which the finding asked for. What is left is the mechanism. A tree at its budget still simply stops cutting (`let can_grow = self.nodes.len() + 2 <= max_nodes;`, `amf/regressor.rs:337`), so the partition is still fixed by the rows that arrive before the budget fills, and a run with a small written cap behaves as the finding describes. The splits with the smallest split times are kept only where a cap is set by hand (`prune_to`, reached through `try_set_state_cap`), not on the learning path, which is where the finding's better answer put it.

### Three are changed, and hold in full

- **[LIN-03](REVIEW-2026-12-11.md#lin-03) and [FAC-01](#fac-01)** cite the same clamp, and plan entry 700 rewrote it: `(2 * self.horizon()).min(rheon_core::MAX_LAG)` is now `self.horizon().saturating_mul(2).min(rheon_core::lag_most(self.state_cap_given()))` (`crates/rheon-polars/src/spec/diagnostics.rs:376-386`, `:393-403`). The rule of twice the horizon and the Bartlett weights are the same, so both findings hold as filed. Only the ceiling moved: it is no longer fixed at 2^20, and a written `max_state_bytes` lifts it.
- **[SSP-09](#ssp-09)**, item 1: the docstring was wrapped again and its ceiling reworded, from "at most 67108864 (64 MiB)" to "at most the bank's `max_total_bytes`" (`python/rheon/_spec_kalman.py:251-259`). The sentence the item is about, "Only with `smooth_lag`.", is still there at `:258-259`.

### The two High findings of this record at `2e11f39`

- **[HSP-01](#hsp-01)** ([FAC-03](#fac-03) and [INV-01](#inv-01) are the same matter): the refusal reads the same. The check is at `crates/rheon-polars/src/stream.rs:1995-2012`, one line lower, and `spec/diagnostics_ext.rs:189-202`, two lines lower. `checks.rs`, `spec/horizon_span.rs` and `clock_kernel.rs` have no diff. The state schema is 74 at both commits (`crates/rheon-core/src/lib.rs:1348`). So a state saved at `47f0246` by a clocked spec with `embargo` and one of the three diagnostics would still be refused as damaged. That is by reading: no state was loaded at `2e11f39`.
- **[HSP-03](#hsp-03)**: the cited code is one line lower in `stream.rs` and otherwise the same.

[SSP-01](#ssp-01), the Medium finding that `hmm` under `smooth_span` writes values twice, also reads the same: the smoother's write path is ten lines lower in `hmm.rs`, whose changes are to its checks of a configuration.

### Findings that also bear on the newest code

Read, not reviewed and not run:

- **[EWR-01](REVIEW-2026-12-11.md#ewr-01).** The new gate on `glm` reads the same in-sample form as the gate the finding is about (`crates/rheon-core/src/glm.rs:3407-3484`, `:3490-3510`). It is off unless asked for.
- **[BANK-04](REVIEW-2026-12-11.md#bank-04).** A default that a saved state does not pin changed value (the forests' `max_state_bytes`, read again at load), and four new tree options are stored as `Option` without a canonical form (`crates/rheon-polars/src/spec/tree.rs:62`, `:67`, `:141`, `:145`).
- **[MEM-01](#mem-01).** Plan entry 700 gives `max_total_bytes` a second job, the bound on one group's cap, in the same counted bytes the finding is about (`crates/rheon-polars/src/bank/total.rs:135`).
- **[HSP-09](#hsp-09), [FAC-01](#fac-01) and [LIN-03](REVIEW-2026-12-11.md#lin-03).** The lag ceiling of 2^20 is now a default that a written cap lifts (`crates/rheon-core/src/ewlagcov.rs:72-105`), so the rows form can be asked for more lags.
- **[TREE-06](REVIEW-2026-12-11.md#tree-06).** The new squared-weight sums sit beside the two rules that did not change.
- **[GLM-04](REVIEW-2026-12-11.md#glm-04) and [RUN-06](REVIEW-2026-12-11.md#run-06).** Both give a cost that grows with the cap. A written cap above 64 MiB is now taken, so the largest conformal ring a caller can ask for went from about 2.8 million entries to about 44.7 million at the 1 GiB default total, and a waiting `garch` start can hold more rows.

### Limits these commits moved

The review looked for boundaries with a better answer from first principles. Plan entry 700 moved several boundaries the findings name. None of the findings is about a boundary that is now gone.

| Limit | At `52bab89` | At `2e11f39` |
|---|---|---|
| a written `max_state_bytes` | at most 64 MiB | at most the run's `max_total_bytes`: 1 GiB where none is set, no bound under `inf` |
| the forests' default `max_state_bytes` | 256 KiB | 64 MiB (`amf.rs:80`); every other model's default is still 256 KiB |
| `hmm`'s state count | at most 2^10 | at most 2^28 (`hmm.rs:870`) |
| `half_space_trees`' `height` | at most 16 | at most 58 (`hst.rs:79`) |
| a lag in rows (`horizon_rows`, `ljung_box_lags`, `robust_se_lags`, `resid_autocorr_lag`, the AR lags) | at most 2^20 | 2^20 where no cap is written, else as many as the cap holds at eight bytes a lagged row (`ewlagcov.rs:86`) |

### New code that was not reviewed

- **`glm`'s gate and error inflation** (plan entry 693), with the new `Spec::has_linear_leverage` that now decides which models' breaks, tails, HC2 and influence outputs read a row's inflation.
- **The forests' cap** (694): the refusal of a load past the cap, the notice, pruning by split time, and the new default.
- **The trees' Kish schedule, reliability-weighted variance and squared weights** (695), with the loaders that read a tree state of schema 73.
- **The locally scaled conformal intervals** (696) and **the two-part prior** (697).
- **The cap arithmetic** (700): `group_cap_bound`, `check_cap_within_total`, `count_most`, `lag_most`, `Bank::check_caps_within`, and the removal of each model's own ceiling.
- **`dot_aug`'s eight-slope loop** (666). The changelog says its results are the same bits as before; that was not checked.

The places are listed in the coverage record.

### Seen in passing, not judged

- **Two doc comments still give the forests' default as 256 KB** (`crates/rheon-polars/src/spec/amf.rs:39`, `:68`).
- **The changelog disagrees with itself on the state schema.** Its entries for plan entries 696 and 697 say the schema stays 73. Its entry for 695 and `docs/records/STATE-CONTINUATION.md` say the new tree layout is schema 74. The code says 74.
- **A forest loaded under a cap below its held bytes is now refused, where it was pruned before.** The repository's rule 5 says a saved state always loads. The state-cap contract, in the header of `crates/rheon-polars/tests/state_cap_contract.rs`, says a state past the caller's cap is refused in the cap's own words. `docs/records/STATE-CONTINUATION.md` records no exception for this refusal, and the changelog says both forest kinds are unreleased. Whether the two texts agree is the owner's to say.
- **DFBETAS is tested two ways.** `crates/rheon-polars/src/stream/chunk_out.rs:427` still tests `has_row_error_inflation()` where `crates/rheon-polars/src/bank/fields.rs:979` now tests `has_linear_leverage()`. The two differ for `glm`, which the spec check refuses for DFBETAS (`crates/rheon-polars/src/spec/diagnostics_ext.rs:23`), so it may never matter.

### What a deep look at these 26 commits would take

A third build, each finding's script run again under it, the three findings that read as fixed in part measured, and the new code listed above reviewed and run as the 29 commits' was. None of that is in this update.

## All new findings

"Since" says whether the defect is new with these commits or older.

| ID | Finding | Severity | Checked | Since | At `2e0494b` |
|---|---|---|---|---|---|
| [HSP-01](#hsp-01) | A state saved before this change with a clocked `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused on load as "damaged"; with `emit_arch_lm` or `emit_white` it is refused by the spec check | High | [run, both builds; the lead's own run](REVIEW-2026-12-11-RUNS.md#upd-lead-hsp-01) | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-01), run |
| [HSP-02](#hsp-02) | The exact ring's cap is not always refused "whole, before any row is learned": with two clock rings under a given `max_state_bytes`, or on a `quantile` fit, the bank learns part of the chunk and then cannot go on | Medium | run | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-02), run |
| [HSP-03](#hsp-03) | The kernel is measured on the capped clock and emptied at every gap past `gap_cap`, while the overlap it corrects for lives on the elapsed clock; with `gap_cap` under `2 * horizon_span` the tests lose their level | High where `gap_cap` is under twice the horizon and such gaps recur | [run; the lead's own run](REVIEW-2026-12-11-RUNS.md#upd-lead-hsp-03) | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-03), run |
| [HSP-04](#hsp-04) | Bartlett's triangle at `2H` reads five sixths of the lag part of an `H`-span overlap whatever the memory, so the level has a floor near 7%; a flat-top window on the same ring and bucket sums has none | Medium | derived, reproduced, run | older, new reach | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-04), run |
| [HSP-05](#hsp-05) | Under the default cap a chunk of more than about 4,096 rows divided by the clock rings is run twice, because the estimate lets every row of the chunk into the ring whatever the bandwidth | Medium | run, both builds | older, new reach | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-05), run |
| [HSP-06](#hsp-06) | The exact ring is walked twice a row, so a row costs in proportion to the rows inside `B`; the triangle's lag sum has an `O(d)` sliding form | Low to Medium | run, reproduced | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-06), run |
| [HSP-07](#hsp-07) | A bandwidth below the clock's resolution makes the bucket form weigh every pair at 1, and a `horizon_span` whose double overflows is dropped without a word | Low | run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-07), run |
| [HSP-08](#hsp-08) | On a unit clock `horizon_span = H` and `horizon_rows = H` are different estimators (reach `2H` against `2H + 1`), about 1% apart in standard error | Low | derived, run | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-08), run |
| [HSP-09](#hsp-09) | The rows form of `se_coef_hac` keeps a `d x d` matrix for each lag; the new bucket form shows the same estimate needs one | Low | run | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-09), run |
| [BRK-01](#brk-01) | `cusum_sq` is still read as a normal, but it is a centred chi-square: it passes +3 five to fifteen times too often young and at short memories, and it cannot pass -3 there at all | Medium | run, both builds | older, smaller | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-01), run |
| [BRK-02](#brk-02) | Read from the first row with a spread, the normal score rests on the spread having a Gaussian density near zero; on a target on a grid the first scored rows read `\|z\| > 3` on 1.4 to 6.8% of rows where the removed 10-row wait read 1.0 to 1.6% | Low | run, both builds | new | [stands, changed in size](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-02), run |
| [BRK-03](#brk-03) | Every scored row pays an incomplete beta and a normal quantile for the score, while the closed form the same change added for the factor reads costs a logarithm and a square root | Low | read, run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-03), run |
| [BRK-04](#brk-04) | Student's t at the Kish size is exact only at equal weights; under a short memory the score is conservative, and the module says "exactly `N(0, 1)` at every `nu > 0`" | Low | run, reproduced | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-04), read |
| [BRK-05](#brk-05) | The transform's stated accuracy, 4.4e-13 relative in `z`, does not hold in two bands: just past the incomplete beta's side switch at large `nu` below 5e5 (6.8e-12, on ordinary rows) and in the far tail's log branch (1.7e-11, port) | Low | run, reproduced | part older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-05), run |
| [FAC-01](#fac-01) | The 6 to 7% the CUSUMs hold under the declared overlap is Bartlett's taper bias in closed form, and inverting that form holds 4.4 to 5.0% from the same sums | Medium | run, both builds; reproduced | older, now visible | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-01), run |
| [FAC-02](#fac-02) | `break_wald` scales every coefficient's variance by the intercept's factor; for a slope on a feature that does not persist, declaring the horizon takes the test from 5% to 0.06% and a slope break from 99.8% detected to 3.4% | Medium | [run, both builds; the lead's own run](REVIEW-2026-12-11-RUNS.md#upd-lead-fac-02) | older, worse | [stands, changed in size](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-02), run |
| [FAC-04](#fac-04) | "No row-count gate" has an implicit one: for about `2L` rows the fields are present and never pass, and `nu` is three to four times below the young ratio's real degrees of freedom | Low | run, both builds; reproduced | part older | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-04), run |
| [FAC-05](#fac-05) | The factor's sums carry the weights to the fifth power, so under a horizon the fields are null above a weight scale of about 1e50 and silently different below about 1e-50, where the old build was invariant | Low | run, both builds | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-05), run |
| [FAC-06](#fac-06) | The reads do more work than their own notes say: the Wald map takes an incomplete beta function at `k` of 1 and 2 where it has a closed form in `w`, and the factor is formed three times a row | Low | read, reproduced | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-06), read |
| [FAC-07](#fac-07) | Five statements about the factor that the code or a run does not bear out | Low | read, run, derived | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-07), read |
| [SSP-01](#ssp-01) | Under `hmm`, a row of weight 0 straight after a break carries every open observation, and the next learned row writes them again | Medium | [run; the lead's own run](REVIEW-2026-12-11-RUNS.md#upd-lead-ssp-01) | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-01), run |
| [SSP-02](#ssp-02) | Each row that closes a span walks every open observation, so the cost of a row grows with the rows inside `D`; composing the slots' maps (TS-03's answer) holds on the clock too | Medium | run, reproduced | older, new reach | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-02), read |
| [SSP-03](#ssp-03) | A reset drops the observations still open without a value, and `hmm` has no read of the tail at all | Medium | run | older, new reach | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-03), run |
| [SSP-04](#ssp-04) | Under `embargo`, whether the row released exactly `D − E` after `p(n)` is in the value hangs on how `D − E` rounds in doubles, also on a temporal clock | Low | run, derived | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-04), run |
| [SSP-05](#ssp-05) | The how-to's rule for choosing `D` holds at regular spacing only; on an irregular clock the filter's `q·g²` charge (TS-01) cuts the smoother's reach well below it | Low (the cause is TS-01) | run, reproduced | older, new reach | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-05), run |
| [SSP-06](#ssp-06) | The cap's pre-pass counts a chunk's rows as if all stayed open, so a whole-frame call runs twice under `smooth_span` however short the span | Low | run, read | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-06), run |
| [SSP-07](#ssp-07) | With `m` targets each closed observation is an inner list of `m·k` numbers, `(m−1)·k` of them null | Low | run | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-07), run |
| [SSP-08](#ssp-08) | `D` is counted on the capped clock, which the text does not say; across a capped gap `kalman` keeps an observation open long past `D` of the clock column | Low | run | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-08), run |
| [SSP-09](#ssp-09) | Small mismatches between the text and the behaviour | Low | run | new, one part older | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-09), run |
| [MEM-01](#mem-01) | The byte count that `max_total_bytes` enforces is a fifth to a twenty-seventh of what a small group holds; the docstring says the heap is 1.1 to 2.2 times the count | Medium | run, both builds | older, smaller | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-01), run |
| [MEM-02](#mem-02) | A budget raise re-bases the budget to the measured count, so drift that rode inside the tolerance is forgiven with it; seven budgets were raised to the count before a fix made in the same commit | Medium | read, derived | older, new cases | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-02), read |
| [MEM-03](#mem-03) | The scaling check's floor makes its docstring's claim false: a purely quadratic cost passes from a fixed cost of 119 units, and a quadratic term passes until it is 62% of the largest run | Low | derived, reproduced | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-03), read |
| [INV-02](#inv-02) | The new ring warning prints one ring's bytes as "past half of `max_state_bytes`", and the refusal names a default of 262143 | Low | run, both builds | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#inv-02), run |

<a id="area-hsp"></a>
## The horizon on a clock: `horizon_span` and `robust_se_span` (HSP)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-horizon-span/`.*

<a id="hsp-01"></a>
### HSP-01: A state saved before this change with a clocked `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused on load as "damaged"; with `emit_arch_lm` or `emit_white` it is refused by the spec check

- Severity: High. Confidence: high for a state saved at 47f0246 (run); by reading for a
  released file (the same check, and no loader touches it).
- Checked: run, both builds (`migrate.py save` under the old build, `migrate.py load` under
  the new).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-01).
- **Found three times, and run by the lead:** the reviewers of the breaks' long-run factor and of the invariants met the same refusal working apart and filed it as [FAC-03](#fac-03) and [INV-01](#inv-01). It is counted once, here. INV-01 has the count: of 947 states saved by the old build, 138 are refused as damaged, on 18 of the 19 model variants tried, and 8 more by the spec rule. FAC-03 rated it Medium; this entry and INV-01 rate it High, and the tables give High. The lead's own run refused three of three such states and loaded four controls: [runs record](REVIEW-2026-12-11-RUNS.md#upd-lead-hsp-01).
- Where: `crates/rheon-polars/src/spec/horizon_span.rs:38-46` (`clock_horizon`: the
  `embargo` is the horizon unless `horizon_span` says otherwise);
  `crates/rheon-polars/src/checks.rs:543-585` (`Checks::fits`: the saved diagnostics against a
  fresh set built from the spec); `crates/rheon-polars/src/stream.rs:1994-2011` (the refusal);
  `crates/rheon-polars/src/spec/diagnostics_ext.rs:187-200` (the three tests refused under a
  horizon on the clock).
- What the code does: A spec carries no `horizon_span` when saved by an earlier build, so on
  load its `embargo` becomes the horizon. The fresh diagnostics built from the spec then hold a
  clock ring (breaks, RESET) or buckets (Breusch-Pagan, `se_coef_hac`); the saved ones hold
  none; `fits` is false and the load ends with "it is damaged, since its residual diagnostics
  ... are shaped for other features, lags or levels. Load an undamaged copy of the state file,
  or rebuild it from its input." With `emit_arch_lm` or `emit_white` the saved spec itself is
  now refused ("Leave out emit_arch_lm, or give horizon_span=0 ..."), and a loaded bank offers
  no place to give `horizon_span=0`.

  | saved by the old build (clock, `gap_cap`, `embargo=5`, 400 rows) | load under the new build |
  |---|---|
  | `emit_breaks` | refused: "it is damaged ..." |
  | `emit_specification` | refused: "it is damaged ..." |
  | `emit_robust_se` | refused: "it is damaged ..." |
  | `emit_arch_lm` | refused: the spec check's message |
  | `emit_white` | refused: the spec check's message |
  | `emit_calibration`, or no diagnostics | loads and goes on |
  | `emit_breaks` with `horizon_rows=5` | loads and goes on |
  | `emit_breaks`, no `embargo` | loads and goes on |

- First principles: The file is not damaged: every byte is what the earlier build wrote.
  The project's rule 5 owes a saved state, "always, with no exception possible", that it loads,
  and says of a change of definition that the state "continues under the new definition from
  what the state holds", with the CHANGELOG saying what continues and what restarts. Here the
  definition changed (the diagnostics now read a horizon they read as 0) and the state is turned
  away, under a message that sends the user to look for corruption.
- Shows up when: Any bank saved before the change whose spec has a clock, an `embargo`, no
  `horizon_rows`, and one of the five switches. A clocked spec must set `gap_cap` and an
  `embargo` is the ordinary way to hold a look-ahead target's label, so this is the common
  clocked forecasting spec with diagnostics on. The released-state test's workload has no such
  spec (its note says so for `emit_breaks` under a horizon), which is why no test met it.
- Better answer: On a state of an earlier schema whose diagnostics hold no clock form, load
  it and start the clock forms empty at the load, as the long-run factor is restarted for
  schema 73 and earlier (`Checks::restart_factor`): the ring and the buckets fill within one
  bandwidth, and every other sum goes on. For the three refused tests there is a real
  alternative, and rule 5 makes that the owner's choice: keep an old state's horizon at 0 (write
  `horizon_span=0` into the loaded spec, with a notice), or load with the three switched to null
  under a notice, as `ljung_box` already is. Either way the load must not fail. Add one spec of
  this shape to the released-state workload and a kept fixture at the last schema before the
  change.
- Cost: A loader branch and a fixture; no cost a row. The first rows after a load read their
  long-run variance from a part-filled ring, as a fresh stream's do.
- On record: The CHANGELOG entry's "What moved" lists the fields and says "Elsewhere nothing
  moves"; it does not mention saved states. `docs/records/STATE-CONTINUATION.md` has no
  exception for it (the sixty-third covers a state that already has a horizon). Not a recorded
  decision.
- New or older: New with f904382.

<a id="hsp-02"></a>
### HSP-02: The exact ring's cap is not always refused "whole, before any row is learned": with two clock rings under a given `max_state_bytes`, or on a `quantile` fit, the bank learns part of the chunk and then cannot go on

- Severity: Medium. Confidence: high.
- Checked: run (`cap_live.py`, `cap_atomic2.py`, `cap_atomic2.py two`; the sound cases in
  `cap_atomic.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-02).
- Where: `crates/rheon-polars/src/stream/counter.rs:375-383` (the group counter's estimate
  of what a row adds counts the calibration's and coverage's slots only);
  `crates/rheon-polars/src/checks.rs:1098-1105` (`clock_could_pass`: "The widest entry: RESET's
  four scores and a stamp", 64 bytes, where a `quantile` fit's breaks ring holds five,
  72 bytes: `crates/rheon-polars/src/spec/horizon_span.rs:134-139`,
  `crates/rheon-core/src/clock_kernel.rs:161-167`); `crates/rheon-polars/src/bank/cap_prepass.rs:31`
  (the copy runs only where an estimate says the chunk could pass);
  `crates/rheon-polars/src/bank.rs:1254` (the run's own check, behind it).
- What the code does: A chunk is run first on a copy only when an estimate says it could
  pass a cap; where the estimate says it could not and it does, the run's own check stops after
  rows were learned, and the bank refuses every later call ("its state holds rows whose output
  was never returned, and it cannot go on"), `save_bytes` included. Two estimates are short for
  the new rings. Measured, with a horizon wide enough to hold every row:

  | spec | the chunk that passes the cap | outcome |
  |---|---|---|
  | `ewridge`, `emit_breaks`, cap given or default | any size | refused whole, state unchanged to the byte |
  | `ewridge`, `emit_breaks` + `emit_specification`, default cap | any size tried (2 to 1,001 rows) | refused whole |
  | `ewridge`, `emit_breaks` + `emit_specification`, `max_state_bytes=60000` | 1 row (a live feed), and 2 to 101 rows | "stopped after learning part of the chunk"; the bank cannot go on |
  | the same | 1,001 rows | refused whole |
  | `quantile`, `emit_breaks`, `max_state_bytes=60000` | 2 to 101 rows | the bank cannot go on |
  | `quantile`, `emit_breaks`, default cap | 2, 4, 7 rows | refused whole |
  | the same | 9 to 1,001 rows | the bank cannot go on |

  The last two rows are the arithmetic of 64 against 72: with room for `m` more rows the chunk
  of `m + 1` is flagged only while `64 (m + 1) > 72 m`, that is `m < 8`.
- First principles: The guide says "a chunk whose row would pass it is refused whole, before
  any row is learned", and the refusal's own message says "the cap is a setting of the run ...
  the bank saved now loads under a larger one and takes the chunk". Both hold only while the
  estimate is an upper bound on what a row can add to every part under the cap. A bound that is
  under by one part turns the mildest outcome (a refused chunk, state intact) into the worst
  one short of silent corruption (the live bank is lost and the user must reload the last save
  and replay).
- Shows up when: A burst takes the rows inside `2 * horizon_span` to the cap, which is the
  case the cap is for, on a spec with both `emit_breaks` and `emit_specification` and a
  `max_state_bytes` of its own, fed in small chunks or row by row; or on any `quantile` fit
  with `emit_breaks` under a clock horizon.
- Better answer: Take the per-row bound from the rings themselves: for each ring, its own
  `bytes_for(1, dim, full) - bytes_for(0, dim, full)`, summed over `Checks::rings()`, in both
  `clock_could_pass` and the counter's `counter_could_pass`. Then the constant cannot drift from
  the layouts again. A test should hit the cap by one row at every ring width (3, 4, 5) with and
  without a counter and hold the state to the byte.
- Cost: None a row; a few lines.
- On record: The pre-pass and its estimate are recorded (review 584, P5-1); the comment in
  `bank/cap_prepass.rs` allows that "the run's own checks stay behind it, for a case the estimate
  misses". That is a safety net for kinds with no bound, not a decision that these rings may
  miss. Not a recorded decision.
- New or older: New with f904382 (the rings are new; the estimate was written for the
  calibration's 48-byte slots).

<a id="hsp-03"></a>
### HSP-03: The kernel is measured on the capped clock and emptied at every gap past `gap_cap`, while the overlap it corrects for lives on the elapsed clock; with `gap_cap` under `2 * horizon_span` the tests lose their level

- Severity: High where `gap_cap < 2 * horizon_span` and such gaps recur (weekends on a daily
  clock with a horizon of weeks; quiet spells on a tick clock); none where
  `gap_cap >= 2 * horizon_span`. Confidence: high.
- Checked: run (`gap_clear.py weekday 300 21`, `gap_clear.py weekday 500`,
  `gap_clear.py poisson 150`); the size of the loss derived in the same script.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-03).
- **The lead's own check:** 2,000 streams a setting on a weekday clock stamped in days. With every weekend capped (`gap_cap=1.5`), a stream with no break passes `|cusum| > 1.96` on 8.8, 15.2 and 29.7% of streams at horizons of 5, 10 and 21 days, where the same streams with no gap capped give 8.0, 8.1 and 7.8%: [runs record](REVIEW-2026-12-11-RUNS.md#upd-lead-hsp-03).
- Where: `crates/rheon-polars/src/stream.rs:4137-4147` (a capped gap or a session change
  calls `Checks::clear_lags`); `crates/rheon-polars/src/checks.rs:640-661`;
  `crates/rheon-core/src/clock_kernel.rs:311-315` and `:508-513` (the ring and the buckets
  empty); `crates/rheon-core/src/clock.rs:406-413` (`Stamp::since` is the decayed, capped
  clock's difference); `crates/rheon-polars/src/stream.rs:5425` (the checks are handed
  `plan.stamp`); `crates/rheon-polars/src/stream/label_delay.rs:616-619` (the embargo "counts
  the time that passed ... not the capped delta").
- What the code does: Two rows are weighed by `1 - dt / B` with `dt` taken on the capped
  clock, and at every step longer than `gap_cap` the ring and the buckets are emptied, so no row
  before such a gap is ever paired with one after it. The emptying is the rows form's rule
  ("the row `l` back is no longer `l` rows ago ... once a weekend has passed"), applied
  unchanged to a kernel that no longer counts rows.
- First principles: A target that sums the next `H` of the clock makes two residuals `g`
  apart share `H - g` of their shocks, where `g` is real time: a weekend does not stop a
  month-ahead return from overlapping the next week's. That is also the clock the embargo is
  counted on, and the embargo is where the default `horizon_span` comes from. So a pair across
  a gap `g` should weigh `K(g / B)`: 0 once `g >= B`, positive before. Emptying is exactly
  right only when every capped gap is at least `B`, which `gap_cap >= B` guarantees and nothing
  else does. Below that, every pair across a capped gap is dropped at a weight of 0 where its
  covariance is positive, and the long-run variance is read short by the share of the overlap
  that crosses such gaps.
- **Shows up when** (clean streams, an Ornstein-Uhlenbeck feature, the target summing the next
  `H` of the clock, `embargo=H`, all three diagnostics; share rejecting at a nominal 5% at the
  stream's end):

  | stream | `gap_cap` | `cusum` | `cusum_sq` | `break_wald` | `breusch_pagan` | `ramsey_reset` | `t` of `se_coef_hac` (mean se / sd of the slope) |
  |---|---:|---:|---:|---:|---:|---:|---|
  | a row each weekday, stamped in days, `H = 21` (300 streams) | 50 | 9.0% | 7.7% | 2.7% | 8.0% | 3.7% | 7.0% (1.03) |
  | the same | 1.5 | 28.7% | 21.0% | 36.7% | 16.7% | 17.7% | 18.7% (0.69) |
  | the same weekdays, `H = 5` (500 streams) | 50 | 5.6% | 5.8% | 5.2% | 4.6% | 6.8% | 6.0% (0.98) |
  | the same | 1.5 | 6.2% | 7.4% | 4.6% | 4.6% | 7.8% | 6.6% (0.95) |
  | Poisson rows at rate 2, `H = 5` (150 streams) | 50 | 6.0% | 4.0% | 8.0% | 2.0% | 6.7% | 6.0% (0.93) |
  | the same | 2 (1.8% of steps pass it) | 6.7% | 5.3% | 8.0% | 2.0% | 6.0% | 6.7% (0.92) |
  | the same | 0.5 (37% of steps pass it) | 23.3% | 16.7% | 34.0% | 14.7% | 34.0% | 25.3% (0.60) |

  For the weekday clock at `H = 21` the script also gives the kernel's own arithmetic: the
  residual's long-run variance is 15.0 times its variance, the triangle reads 12.5, and the
  triangle emptied each Monday reads 4.5. A daily clock with `gap_cap` near one day (so a
  weekend decays the fit by one day) and a horizon of weeks is an ordinary spec.
- Better answer: Weigh by the separation on the elapsed clock, which the stream already
  keeps for the embargo (`ClockAdvance::elapsed_stamp`), and do not empty the clock forms at a
  capped gap: the kernel then reaches 0 across a gap by itself, at `g >= B`. The smallest change
  with most of the benefit is to stop emptying the clock forms on `plan.capped` alone (keep it
  for a session change if a session is meant to cut the overlap): the capped clock reads a long
  gap as `gap_cap`, which over-weighs pairs whose true covariance is already 0 past `H` and so
  adds noise, not bias. Until either is built, a spec with `gap_cap < 2 * horizon_span` should
  get a notice naming the two settings.
- Cost: None a row. The first form hands the checks one more stamp. Both move
  `cusum`, `cusum_sq`, `break_wald`, `breusch_pagan`, `ramsey_reset` and `se_coef_hac` on
  streams with capped gaps.
- On record: The clearing of row-indexed lags at a capped gap is recorded (PLAN task 47,
  task 146, task 221 (c)) and documented in `docs/DATA-QUALITY.md` for "positional lag
  buffers". Its reach to the kernel in time is not discussed in PLAN 538 part 8, the CHANGELOG
  or the guide. Not a recorded decision for the clock forms.
- New or older: New with f904382.

<a id="hsp-04"></a>
### HSP-04: Bartlett's triangle at `2H` reads five sixths of the lag part of an `H`-span overlap whatever the memory, so the level has a floor near 7%; a flat-top window on the same ring and bucket sums has none

- Severity: Medium. Confidence: high on the bias and its size; medium on the best
  replacement at short memories.
- Checked: derived; reproduced (`taper_bias.py`, `level_sim.py 4000`, its output kept as `level_sim_4000.out`); run
  (`taper_lib.py 400`, `level_lib.py new guide 400`); the earlier finding's library script run
  under both builds (`lin03_hac.py` of the earlier review, identical output).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. With the fix comes a new finding: [LRV-03](REVIEW-2026-12-11-UPDATE-2.md#lrv-03). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-04).
- Where: `crates/rheon-polars/src/spec/horizon_span.rs:48-54` (`B = 2H`);
  `crates/rheon-core/src/clock_kernel.rs:320-335` and `:359-412` (the ring's weights `1 - dt/B`),
  `:530-579` (the buckets' `1 - j/M`); `docs/DIAGNOSTICS.md` ("what remains above 5% is the
  HAC's few effective blocks of `B` inside a half-life of 50").
- What the code does: Every clocked reader weighs a pair `dt` apart by `1 - dt / (2H)`.
- First principles: A residual that sums the next `H` of the clock has autocovariance
  `sigma^2 (1 - tau / H)` up to `H` and 0 after. With rows at rate `r` its long-run variance per
  row is `sigma^2 (1 + r H)`. A triangle reaching 0 at `B = cH` reads the lag part as
  `r H (1 - 1/(3c))`: two thirds at `c = 1`, five sixths at `c = 2`, 11/12 at `c = 4`. The
  shortfall does not shrink with the memory, since it is the kernel's shape against a known
  autocovariance, not estimation noise. At `c = 2` and a dense clock the variance is read at
  0.833, the standard error at 0.913, and a nominal 5% two-sided test rejects 7.4%. On a unit
  clock the same sum gives 0.875 at `H = 2`, 0.840 at `H = 5`, 0.835 at `H = 10`. Any window
  equal to 1 up to `H` has no such bias, because the autocovariance is 0 past `H`: the
  flat-top `min(1, 2 (1 - dt / B))`, which is twice the triangle at `B` less the triangle at
  `B / 2`, uses the same reach and the same state.

  On the built library (steady Poisson rows at rate 2, `H = 5`, `half_life=400`, an
  independent feature so only the intercept's score overlaps; 400 streams):

  | `robust_se_span` | mean `se_coef_hac` / sd of the intercept | the kernel alone predicts | `\|t\| > 1.96` |
  |---|---:|---:|---:|
  | `H` | 0.831 | 0.835 | 10.8% |
  | default (`2H`) | 0.916 | 0.921 | 6.8% |
  | `4H` | 0.954 | 0.961 | 6.5% |
  | `8H` | 0.964 | 0.981 | 5.8% |

  The library sits on the derived curve to 0.005 until the bandwidth is wide enough for noise
  to show. So the guide's account of the excess is incomplete: few effective blocks add to it
  at a half-life of 50, but a longer memory leaves 7%, not 5%.

  What each remedy does, in a re-implementation of the kernel-in-time `z` test on the guide's
  own setting (rate 1 then 10, `H = 5`; scores centred on the weighted fit; share with
  `|z| > 1.96` at the two regime ends):

  | window, level score | half-life 50 (4,000 streams) | half-life 800 (1,000 streams) |
  |---|---|---|
  | Bartlett at `2H` (today) | 12.4% / 11.6% | 7.9% / 8.7% |
  | Bartlett at `4H` | 13.9% / 13.5% | 7.0% / 7.9% |
  | Bartlett at `8H` | 18.6% / 17.9% | 6.8% / 8.1% |
  | flat-top, 1 to `H`, 0 at `2H` | 11.9% / 10.7% | 6.2% / 6.8% |
  | Bartlett at `2H`, lag part times 6/5 | 10.2% / 8.8% | 6.0% / 6.7% |

  At the long memory the estimate's mean over the true variance is 0.83 to 0.86 for Bartlett at
  `2H` and 0.98 to 1.00 for the last two rows. At the short one three things stack (the taper,
  the centring's loss of about a tenth, and an estimate with 6 to 9 degrees of freedom), and
  widening the triangle makes the noise worse faster than it removes bias: read against a
  Student t at the estimate's own degrees of freedom the same five rows give 6.3%/7.3%,
  5.2%/5.9%, 5.1%/5.4%, 4.6%/5.5% and 4.6%/5.3%.
- Shows up when: Every clocked spec with a horizon; it is the default for a clocked
  `embargo` now. On the built library at the guide's setting (400 streams) the kernel in time
  gave `cusum` 9.2% / 8.2%, `cusum_sq` 7.8% / 5.0%, `ramsey_reset` 7.2% / 5.8% and the `t` of
  `se_coef_hac` 7.0% / 10.2%.
- Better answer: Read the flat-top window from the sums already kept. On the ring it is a
  different weight in `weigh`; on the buckets it is `min(1, 2 (1 - j / M))` over the same 64
  sums. No state changes. The flat-top is not positive semi-definite by construction: in the
  re-implementation the variance came out non-positive on 1 of 4,000 streams for the level
  score and on 5 to 10 of 4,000 for the slope's at a half-life of 50, and on none at 800. Fall
  back to the triangle's value when the flat-top's matrix is not positive definite (the
  triangle's sums are the same ones). The scalar correction (lag part times `6/5` at `c = 2`)
  is exact for a pure `H`-span overlap and wrong by the feature's persistence for a slope's
  score (the triangle reads 0.835 to 0.898 of the lag part as the feature's memory goes from
  long to short against `H`), so the flat-top is the better general form. Where the readers
  already go through a Student t at the kernel's Kish size (the breaks), the short-memory part
  is handled; `se_coef_hac` gives no degrees of freedom, and the guide should give the 7% floor
  beside the "few effective blocks".
- Cost: None in state; the same work a row. Every field under a clock horizon moves, by
  about `+9%` in standard error on a dense clock.
- On record: Bartlett at `B = 2 * horizon_span` is the owner's decision (PLAN 538 part 8,
  the answer to Q11). This reopens the window's shape, not the reach, on evidence the record
  does not have: the library's `se / sd` falls on `sqrt((1 + (1 - 1/(3c)) r H) / (1 + r H))`
  at four bandwidths, and the excess survives a memory of 115 bandwidths. The guide concedes
  the triangle "reads a little under" for the rows form; LIN-03 measured that form. No record
  weighs a flat-top window for the diagnostics.
- New or older: Older in kind (LIN-03, the rows form); new in reach (the clock form, and
  it is now the default for a clocked `embargo`).

<a id="hsp-05"></a>
### HSP-05: Under the default cap a chunk of more than about 4,096 rows divided by the clock rings is run twice, because the estimate lets every row of the chunk into the ring whatever the bandwidth

- Severity: Medium (cost; the default clocked forecasting spec with diagnostics).
  Confidence: high.
- Checked: run, both builds (`timing4.py old`, `timing4.py new`; `timing3.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. With the fix comes a new finding: [CLK-02](REVIEW-2026-12-11-UPDATE-2.md#clk-02). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-05).
- Where: `crates/rheon-polars/src/checks.rs:1096-1105` (`clock_could_pass`:
  `held + 64 * rows > cap`); `crates/rheon-polars/src/stream/state_cap.rs:427-446`;
  `crates/rheon-polars/src/bank/cap_prepass.rs:31` and `:163` (the copy);
  `crates/rheon-polars/src/spec/horizon_span.rs:117-124` (the cap divided among the rings).
- What the code does: A spec that sets no `max_state_bytes` gets 262,144 bytes, divided
  among its clock rings. Before a chunk runs, each ring is asked whether `rows` more entries of
  64 bytes could pass its share; if so the whole chunk is run first on a copy of the state and
  the copy dropped. With one ring that is any chunk over about 4,090 rows; with breaks and
  specification both on, over about 2,040. The ring cannot in fact hold more than the rows
  inside `B`, which at 10 rows inside `B` is under 1 KB.

  CPU microseconds a row (`ewridge`, 2 features, `embargo=5`, the three diagnostics; best of 3):

  | build, rows inside `B` | chunks of 1,000 | one chunk of 40,000 |
  |---|---:|---:|
  | old, 10 | 5.5 | 5.4 |
  | old, 100 | 4.5 | 3.9 |
  | new, 10 | 10.9 | 19.1 |
  | new, 100 | 12.9 | 25.7 |
  | new, `horizon_span=0`, 10 and 100 | | 5.2, 5.3 |

  With `max_state_bytes` given at 8 MiB the one chunk still cost 25.8 and 26.9. On the guide's
  own streams (1.76 million rows, two chunks a stream) the new build took about 31 CPU
  microseconds a row where the old build took 6 of wall time.
- First principles: An estimate that decides whether to pay for a full second pass should
  be as tight as its inputs allow. The clock column is in hand before the run, so the most rows
  any chunk can put inside one bandwidth is one two-pointer pass over the chunk's capped steps
  (count the rows within `B` of each row, take the largest, add what the ring holds): `O(rows)`
  additions against a second run of the model and every diagnostic.
- Shows up when: Any batch or replay fed in chunks of a few thousand rows or more, on a
  clocked spec with an `embargo` and `emit_breaks` or `emit_specification`. That spec ran at 4
  to 5 microseconds a row before the change.
- Better answer: Replace `rows` in `clock_could_pass` by the chunk's largest count of rows
  inside one bandwidth (zero-weight and skipped rows counted, which only over-counts), computed
  once a chunk from the clock column. The copy then runs only when a burst really approaches
  the cap.
- Cost: One pass over the clock column a chunk. Removes the second pass on nearly every
  chunk.
- On record: The copy before a chunk that could pass a cap is recorded (review 584, P5-1),
  and PLAN 538 part 8 gives a cost of about 7 to 10 microseconds a row for `horizon_span` on a
  release build, which matches the chunks-of-1,000 column, not the one-chunk column. The
  doubling is not recorded.
- New or older: Older mechanism; new reach (it now meets the default spec, with an entry
  count that ignores the bandwidth).

<a id="hsp-06"></a>
### HSP-06: The exact ring is walked twice a row, so a row costs in proportion to the rows inside `B`; the triangle's lag sum has an `O(d)` sliding form

- Severity: Low to Medium (cost under a burst or a long horizon on a fast clock).
  Confidence: high on the cost; high on the sliding form for RESET's ring; medium for the
  breaks' pass, which needs more sums.
- Checked: run (`timing3.py`, part A); reproduced (`incremental.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-06).
- Where: `crates/rheon-core/src/clock_kernel.rs:300-309` (`age`: every held score times
  `lam`), `:320-335` (`weigh`), `:359-412` (`fold`), `:75-80` (`KernelEntry`: a `Vec<f64>` an
  entry).
- What the code does: Each row multiplies every held entry by the step's decay and then
  walks the ring again for `sum K(dt/B) u_s`. Each entry owns a heap vector of 3 to 5 doubles.
  Measured, one stream at rate 10, cap raised so nothing is refused (microseconds a row, wall):

  | rows inside `B` | 0 (no horizon) | 10 | 100 | 1,000 | 10,000 |
  |---|---:|---:|---:|---:|---:|
  | `emit_breaks` | 7.0 | 7.4 | 11.9 | 58 | 385 |
  | `emit_specification` | 2.3 | 7.1 | 10.0 | 42 | 249 |

- First principles: With `K(x) = 1 - x`, `sum_s (1 - (p_t - p_s)/B) a_s = S0 (1 - p_t/B) +
  S1/B`, where `S0 = sum a_s` and `S1 = sum a_s p_s` over the rows inside `B`. A row entering
  adds to both and a row leaving subtracts. Decay is a running product: store each score divided
  by the product at its entry and multiply the sums, not the entries. Subtraction loses digits
  when large scores leave, so the sums are rebuilt from the ring once a ring turnover.
  `incremental.py` does this against the ring walk: work a row 2.0 to 3.5 where the walk does
  21, 201, 1,982 and 17,542 at 10, 100, 1,000 and 10,000 rows inside `B`; the lag sums agree to
  1e-14 relative; after scores of 1e8 leave a ring of scores near 1 the error is 1e-13 with a
  rebuild every 256 rows and 1.4e-4 with none, so the rebuild period has to follow the ring's
  length.
- Shows up when: Many rows inside `2 * horizon_span`: a tick clock with a horizon of
  minutes, or a burst. At 10,000 rows inside `B` a row costs 50 times what it does with no horizon.
- Better answer: Keep `S0` and `S1` (each `d` wide) beside the ring and the running decay
  product; RESET's outer product is then one `d`-vector times the row. The breaks' pass also
  takes sums in the held weight's square and cube and in `k^2`
  (`crates/rheon-core/src/breaks/factor.rs:201-213`), each a polynomial in `p_t` over sums of the
  same kind, about ten in all, each with its own power of the decay. Store the ring's scores in
  one flat `VecDeque<f64>` of `dim` a row beside the stamps, which removes an allocation a row.
  The flat-top window of HSP-04 is two triangles and slides the same way with a second pair of
  sums and a second eviction point.
- Cost: A dozen doubles a ring, and a rebuild every ring turnover (amortised `O(d)` a row).
  The values move in the last digits, so a fixture regenerates.
- On record: PLAN 538 part 8 records the ring as exact and gives its cost at 20 and 200
  rows inside the span. No sliding form is discussed.
- New or older: New with f904382.

<a id="hsp-07"></a>
### HSP-07: A bandwidth below the clock's resolution makes the bucket form weigh every pair at 1, and a `horizon_span` whose double overflows is dropped without a word

- Severity: Low. Confidence: high.
- Checked: run (`small_checks.py` part 3, `boundaries.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-07).
- Where: `crates/rheon-core/src/clock_kernel.rs:517-526` (`index`: a double cast to `i64`,
  which saturates), `:530-545` (the shift is the difference of two indices);
  `crates/rheon-polars/src/spec/horizon_span.rs:22-33` (`bandwidth_of`: `2H` filtered to a
  finite value).
- What the code does: The grid index is `floor((now - origin) * 64 / B)`. Once that passes
  `2^63` the cast saturates, every later row lands on the same index, the shift between rows is
  0, and each pair is weighed 1. On unit steps over 1,500 rows `robust_se_span` of 1e-9 and
  1e-14 give `se_coef_hac = se_coef_hc0`, as they should with no two rows inside `B`; 1e-16,
  1e-18 and 1e-300 give `se_coef_hac / se_coef_hc0 = 0.4026`, the same figure as
  `robust_se_span=1e300`, where every pair really is at weight 1. The exact ring is not
  affected (`cusum` under `horizon_span=1e-300` equals the no-horizon value). Separately,
  `horizon_span=1.7e308` is accepted, `2H` is infinite, the horizon is read as none, and no
  notice says so.
- First principles: A bandwidth no two rows can share should read no lag part. A
  saturating cast is not an order-preserving map, so two rows far apart on the grid become
  neighbours.
- Shows up when: `B` under about `elapsed * 64 / 9.2e18`, so only for a span that is a
  mistake of units by many orders (a horizon in seconds on a clock counted in years would not
  reach it). No sensible spec meets it; the result when met is a standard error wrong by a large
  factor with no sign.
- Better answer: Where the index does not fit (the double is at or past `2^63`, or not
  finite), treat the row as at least `M` buckets from the last: empty the sums. Refuse a
  `horizon_span` or `robust_se_span` whose doubled value is not finite, as the other bounds are
  refused.
- Cost: One comparison a row.
- On record: Nothing found.
- New or older: New with f904382.

<a id="hsp-08"></a>
### HSP-08: On a unit clock `horizon_span = H` and `horizon_rows = H` are different estimators (reach `2H` against `2H + 1`), about 1% apart in standard error

- Severity: Low. Confidence: high.
- Checked: derived (`taper_bias.py`); run (`small_checks.py` part 1).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed where the window is read; stands in the floor. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-08).
- Where: `crates/rheon-polars/src/spec/horizon_span.rs:48-54`;
  `crates/rheon-core/src/sandwich.rs:1358` (the rows form's weight `1 - (l + 1)/(lags + 1)` at
  `lags = 2h`).
- What the code does: The rows form weighs lag `l` by `1 - l / (2h + 1)` over `2h` lags; the
  clock form by `1 - l / (2H)` over `2H - 1`. On a unit clock `horizon_span=H` equals
  `robust_se_lags=2H-1` to 2e-16 at `H = 4` and `8` (the bucket width divides the step) and to
  6e-4 at `H = 5`; against `horizon_rows=H` its `se_coef_hac` differs by 1.1% to 1.3% (larger, on a white
  residual, where the lag products are pure noise). The guide states the difference.
- First principles: Only a reach proportional to the horizon, `B = cH`, means the same
  thing on every clock; `2h + 1` is that plus one row, a convention of counting lags. Against
  the taper's bias the rows form is the better of the two by a hair (it reads 0.855 of an
  `h = 5` overlap's long-run variance where the clock form reads 0.840; 0.900 against 0.875 at
  `h = 2`), and the difference vanishes as `h` grows. Neither is right in the sense of
  unbiased; a flat-top window (HSP-04) makes the question moot, since both weigh every lag
  inside the overlap at 1.
- Shows up when: A user moves a unit-clock spec from `horizon_rows` to a clock and compares
  numbers.
- Better answer: If Bartlett stays, make the two agree where they describe the same
  stream: the rows form at `1 - l / (2h)` (one fewer lag) is the one consistent with a span.
  If the flat-top is taken, define both as 1 to the horizon and 0 at twice it.
- Cost: The rows form's fields move by about 1% at small `h`.
- On record: Recorded as a known difference (PLAN 538 part 8; the guide; the CHANGELOG), with
  the reason that "the triangle in time reaches 0 at `B` itself". The record explains it and
  does not weigh aligning the rows form.
- New or older: New (the clock form); the rows form is older.

<a id="hsp-09"></a>
### HSP-09: The rows form of `se_coef_hac` keeps a `d x d` matrix for each lag; the new bucket form shows the same estimate needs one

- Severity: Low. Confidence: high on the cost; medium that nothing else reads the
  per-lag matrices.
- Checked: run (`timing.py new`, the unit-clock rows).
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hsp-09).
- Where: `crates/rheon-core/src/sandwich.rs:494-497`, `:1132-1145` (a product a lag a row),
  `:1356-1365` (the weights applied at the read); the bucket form's single sum at
  `crates/rheon-core/src/clock_kernel.rs:530-579`.
- What the code does: Under `robust_se_lags = L` (or `horizon_rows`, `L = 2h`) the sandwich
  updates `L` matrices `Gamma_l` a row and weighs them at the read: `8 L d^2` bytes and
  `O(L d^2)` a row. The bucket form sums the lagged scores at their weights first and takes one
  outer product: `8 (M d + d^2)` bytes and `O(M d + d^2)` a row. Measured on a unit clock:

  | features, horizon | rows form | bucket form | no robust SE |
  |---|---|---|---|
  | 8, 32 | 8.6 us a row, 59 KB | 4.2 us, 13 KB | 1.8 us, 5 KB |
  | 32, 5 | 18.3 us, 140 KB | 16.2 us, 68 KB | 6.2 us, 19 KB |
  | 32, 32 | 61.3 us, 686 KB | 13.0 us, 68 KB | 4.3 us, 19 KB |

- First principles: The weights are fixed by the spec, so `sum_l b_l Gamma_l` can be
  accumulated directly as `u_t (sum_l b_l u_{t-l})'`. For Bartlett weights the inner sum slides
  in `O(d)` from two running sums.
- Shows up when: Many features with a long horizon in rows.
- Better answer: Keep the ring of `L` scores and one lag matrix in the rows form, as the
  bucket form does. A layout change, so a loader: the old per-lag matrices fold into the one sum
  at their weights exactly.
- Cost: Saves `8 (L - 1) d^2` bytes less `8 L d` for the ring, and a factor near `d` in the
  lag work.
- On record: Nothing found against it. Not in the earlier review.
- New or older: Older code; the comparison is new.

<a id="bears-hsp"></a>
### Earlier findings this change bears on (HSP)

- **[LIN-02](REVIEW-2026-12-11.md#lin-02)** (the robust standard errors' bread has no ridge): stands. Run under both builds
  with the earlier review's library script (`lin02_sandwich.py`), identical output. The clock
  form adds its lag part to the meat only (`sandwich.rs:1371-1379`), so `se_coef_hac` on a
  clock has the same bread, and it now appears by default on a clocked `embargo` with
  `emit_robust_se`.
- **[LIN-03](REVIEW-2026-12-11.md#lin-03)** (Bartlett at `2h` under-reads): stands for the rows form, identical output under
  both builds (`lin03_hac.py`); extended to the clock form by [HSP-04](#hsp-04), where the library falls
  on the derived curve.
- **[PY-01](REVIEW-2026-12-11.md#py-01)**, **[PY-02](REVIEW-2026-12-11.md#py-02)** (the evaluation tests' HAC): stand by reading; nothing under
  `python/rheon/eval` changed between the two commits.
- **[PERF-04](REVIEW-2026-12-11.md#perf-04)** (`exp2` twice a row): stands by reading; its cited lines moved only.
- **[STR-05](REVIEW-2026-12-11.md#str-05)** (the specification tests fold the raw residual): stands by reading for
  `breusch_pagan` and `ramsey_reset` (`specification.rs` still folds `e`). Its `ljung_box` part
  no longer applies under a clock horizon, where the field is null.
- **[LIN-06](REVIEW-2026-12-11.md#lin-06)** (`rls` rebuilds `diag(A^-1)`): stands by reading; a rename only.
- **[GAP-02](REVIEW-2026-12-11.md#gap-02)**, **[GAP-03](REVIEW-2026-12-11.md#gap-03)**: stand. Their scripts (`prior_gap.py`, `causal_prior4.py`) give
  identical output under both builds; the change does not touch the prior's code.

<a id="area-brk"></a>
## The breaks' normal score and the shrunk kurtosis (BRK)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-breaks-pit/`.*

<a id="brk-01"></a>
### BRK-01: `cusum_sq` is still read as a normal, but it is a centred chi-square: it passes +3 five to fifteen times too often young and at short memories, and it cannot pass -3 there at all

- Severity: Medium      Confidence: high
- Checked: run (`lib_null_rates.py`, `lib_young_streams.py`, `lib_var_fall.py`; both builds for
  the first two) and reproduced (`e10_cusum_sq_skew.py`, `e10b_skew_memory.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed at its own input; fixed in part beside it. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-01).
- Where: `crates/rheon-core/src/breaks.rs:594-609` (`cusum_sq`), `:615-623` (`fourth_excess`);
  `docs/how-to/detect-a-break.md:20` and `docs/DIAGNOSTICS.md:38`, `:373` (the threshold
  `|cusum_sq| > 3`, "0.28% of rows"); `docs/DIAGNOSTICS.md:275` (reference law `N(0, 1)`).
- What the code does: `cusum_sq = (Z2 - S1) / sqrt(r (beta* - 1) S2)`, `Z2 = sum(w z^2)`,
  `S1 = sum(w)`, `S2 = sum(w^2)`. The change made the variance right (the shrunk kurtosis in
  place of a raw fourth moment). The statistic is then compared with +-3 as a standard normal.
- First principles: with `z` standard normal, `Z2` is a weighted sum of chi-square(1) terms.
  Its standardized form has skewness `sqrt(8 / K')` at `K' = 2 S1^2 / (r (beta* - 1) S2)`
  effective degrees of freedom: 2.0 at two rows, 0.53 at the 28.9 a half-life of 5 holds when
  filled, 0.17 at the default memory. Two things follow. The upper tail is heavier than the
  normal's and the lower is lighter. And the statistic is bounded below: `Z2 >= 0` gives
  `cusum_sq >= -sqrt(Kish / (r (beta* - 1)))`, which is -2.41 at a breaks half-life of 2 and
  -3.80 at 5 (filled, `beta* = 3`, `r = 1/2`), and `-sqrt(n / 2)` after `n` scored rows run
  once, so no stream can read below -3 in its first 18 scored rows. This is the same defect the
  change removed from `studentized` (a statistic with a known non-normal law read as normal),
  one line further down.
- Shows up when: every young stream, and every row at a breaks half-life below about 20. New
  build, Gaussian noise, model exactly right, 2,000 streams (model half-life 50); share of rows
  past each side, nominal 0.135% a side:

  | `breaks_half_life` | rows 1-5 after the first `z`: > +3 | rows 5-20 | rows 20-150 | rows 300 on | < -3, rows 300 on |
  |---|---:|---:|---:|---:|---:|
  | 2 | 2.06% | 1.05% | 1.17% | 1.15% | 0.000% |
  | 5 | 2.15% | 0.87% | 0.68% | 0.71% | 0.000% |
  | 20 | 2.14% | 0.91% | 0.33% | 0.36% | 0.018% |
  | default (50) | 2.14% | 0.92% | 0.28% | 0.29% | 0.037% |
  | 200 | 2.11% | 0.93% | 0.23% | 0.25% | 0.062% |

  The lower side read 0.000% in every band before row 20 at every memory. By stream (3,000
  clean Gaussian streams): `cusum_sq > 3` on at least one of the first 30 scored rows in 7.1% of
  streams at the default memory and 14.2% at a half-life of 5, where it stays 15.0% in any later
  30-row window. The documented rate ("0.28%" two-sided) holds only late at the default memory
  (0.29% + 0.04%), and there too it is lopsided seven to one.

  The lower side is not only rare, it is out of reach (`lib_var_fall.py`, 1,500 streams, the
  noise's standard deviation multiplied from row 400; share of streams past the matching 3
  within 30 rows, and the lowest `cusum_sq` over all rows):

  | `breaks_half_life` | sd x 0.25 | sd x 0.5 | sd x 2 | lowest value seen | bound |
  |---|---:|---:|---:|---:|---:|
  | 2 | 0.0% | 0.0% | 67.5% | -2.27 | -2.41 |
  | 5 | 2.3% | 0.1% | 89.7% | -3.28 | -3.80 |
  | 20 | 92.6% | 50.0% | 99.0% | -5.62 | -7.60 |
  | default (50) | 59.1% | 23.5% | 97.7% | -7.67 | -12.0 |

  At a half-life of 2 the documented test `|cusum_sq| > 3` can never report a fall in the
  noise; at 5 it reports a fall to a quarter in 2% of streams.
- Better answer: read the sum on its own law and report the normal score, as the change now
  does for `z`: `cusum_sq = Phi^-1(G_K'(K' Z2 / S1))`, `G` the chi-square distribution at
  `K' = 2 S1^2 / (r (beta* - 1) S2)` (matched in mean and variance; `beta*` enters through
  `K'`, so the heavy-tail allowance is kept). Wilson and Hilferty's cube root,
  `((Z2 / S1)^(1/3) - (1 - 2 / (9 K'))) / sqrt(2 / (9 K'))`, does nearly as well for a cube
  root. Replica, run once, 60,000 streams, rows 1-5 / 5-20 / 20-50 / 50-150 / 150-400 after the
  first `z`: the code's form passes +3 on 1.51 / 0.85 / 0.54 / 0.35 / 0.26% and -3 on 0.000 /
  0.000 / 0.002 / 0.021 / 0.060%; the chi-square score passes +3 on 0.139 to 0.148% and -3 on
  0.145 to 0.172% at every age, with 4.81 to 5.01% past 1.96. Under a filled memory the score
  is an approximation, because the spread shares the sums' memory and the ratio has an
  `F`-like right tail the matched chi-square lacks (`e10b_skew_memory.py`, 400,000 draws):

  | half-life | code: > +3 | < -3 | chi-square score: > +3 | < -3 | cube root: > +3 | < -3 |
  |---|---:|---:|---:|---:|---:|---:|
  | 2 | 1.30% | 0.000% | 0.33% | 0.057% | 0.32% | 0.044% |
  | 5 | 0.93% | 0.000% | 0.31% | 0.089% | 0.31% | 0.084% |
  | 20 | 0.43% | 0.015% | 0.20% | 0.110% | 0.19% | 0.108% |
  | 50 | 0.29% | 0.047% | 0.16% | 0.125% | 0.16% | 0.124% |

  So it removes two thirds to three quarters of the upper excess and gives the lower side back,
  but a half-life of 5 still reads +3 at about twice the nominal rate. A third-moment match
  would close that; it was not derived here. The score was not run on the library.
- Cost: no state. Per scored row and slot either one incomplete gamma and one `Phi^-1` (about
  what the `z` transform costs) or one cube root. Every `cusum_sq` value moves; the documented
  thresholds stay and become true on both sides. Under a horizon the statistic is afterwards
  read through Student's t at the factor's `nu` (`breaks.rs:606-608`), a symmetric read of the
  same skewed sum; that branch was not measured here.
- On record: PLAN 596 and the CHANGELOG entry fixed the variance and report sizes at 1.96 only
  (4.8% / 5.0%), where the heavy upper side and the empty lower side nearly cancel. Nothing
  found on the statistic's shape.
- New or older: older, and smaller than it was. At 47f0246 the raw fourth moment put the error
  on the other side: `cusum_sq < -3` on 2.8 to 3.4% of rows 5-20, and on at least one of the
  first 30 scored rows in 23 to 26% of clean streams (`lib_young_streams.py`, old build). The
  change turned a 25% false alarm on falls into a 7 to 14% false alarm on rises.

<a id="brk-02"></a>
### BRK-02: Read from the first row with a spread, the normal score rests on the spread having a Gaussian density near zero; on a target on a grid the first scored rows read `|z| > 3` on 1.4 to 6.8% of rows where the removed 10-row wait read 1.0 to 1.6%

- Severity: Low      Confidence: high for the rates, medium for the remedy
- Checked: run (`lib_null_rates.py tick1`, `tick05`; `lib_young_streams.py`; both builds) and
  reproduced (`e3_rounded_replica.py`, `e1b_pit_moments_heavy.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands; its `cusum_sq` part changed in size. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-02).
- Where: `crates/rheon-core/src/breaks.rs:390-397` (`studentized`, any `nu > 0`), `:428-491`
  (`update_studentized`); the removed `SCALE_ROWS = 10` (`breaks.rs:104` at 47f0246).
- What the code does: `z` is emitted and folded into the sums from the second ready row, when
  the spread is one squared residual (`nu = 1`). Student's t at `nu` allows for the spread's
  sampling noise.
- First principles: `F_nu` is the law of `v/s` when `s^2` is a scaled chi-square. Its far
  quantiles at small `nu` are set by how often the spread is near zero: at `nu = 1` the 99.87%
  point is 235 spreads, because a Gaussian `|v|` falls below 1/235 of its scale that often. A
  target with mass at or near zero residual (prices on a tick grid, counts, a target that is
  often unchanged) puts far more weight there, and no finite `nu` allows for it. Heavy tails
  alone do not have this problem: t(5), t(3) and Laplace rows read 5.6 to 8.5% past 1.96 from
  `nu = 1`, no worse than the old form did at `nu >= 10` (replica).
- Shows up when: the first 5 to 20 scored rows of a stream, a group or a restart, on a coarse
  target. Target rounded to integers, two weak features, 2,000 streams, default breaks memory:

  | noise sd in ticks | build | first `z` row: past 1.96 | rows 1-5: `\|z\| > 3` | rows 1-5: `cusum_sq > 3` | rows 5-20: `cusum_sq > 3` |
  |---|---|---:|---:|---:|---:|
  | 1 | new | 12.2% | 1.43% | 5.9% | 2.3% |
  | 1 | old | 7.0% | 0.96% | 0.0% (0.7% past -3) | 0.0% (3.2% past -3) |
  | 0.5 | new | 16.8% | 6.79% | 13.0% | 10.0% |
  | 0.5 | old | 11.4% | 1.50% | 0.5% either side | 3.3% either side |

  The old build's first `z` row comes nine rows later than the new one's, at `nu >= 10`.

  By stream, at 0.5 sd a tick: `|z| > 4` on one of the first 30 scored rows in 15.6% of clean
  streams (old build 5.1%), `cusum_sq > 3` in 44.5%. From row 20 both builds read alike, and
  the new one is the better late (at a half-life of 5, `|z| > 3` on 0.46% of rows against
  1.26%). The wait was not a full cure either: the old build's first row at `nu >= 10` read
  2.65% past 3 at 0.5 sd a tick.
- Better answer: keep the transform and keep a floor on the spread's Kish size before `z` is
  emitted or folded. The removed gate was not a bare row count: `nu >= 10` bounds the
  spread's own coefficient of variation, `sqrt(2 / nu)`, at 0.45, and it is the condition under
  which a few near-zero residuals cannot own the spread. The transform then does what the gate
  never did (the size at `nu` of 10 to 60). In the replica the grid at 1 sd a tick is normal by
  `nu = 10` (0.59% past 3 already at row 5); at 0.5 sd it still reads 0.8% past 3 at row 10. A
  floor that is exact for such data needs the data's resolution, which the library is not
  given.
- Cost: nine more scored rows before the first `z` and the first `cusum` (the old behaviour).
  No state.
- On record: reopens a recorded decision. PLAN 596 removed `SCALE_ROWS` on the argument that
  the wait "only kept it from the Cauchy rows", measured on continuous noise. The new evidence
  is the grid case above, which the record does not consider.
- New or older: only since these commits.

<a id="brk-03"></a>
### BRK-03: Every scored row pays an incomplete beta and a normal quantile for the score, while the closed form the same change added for the factor reads costs a logarithm and a square root

- Severity: Low      Confidence: medium (the per-call figures are the repository's own; the built
  library confirms where the time goes)
- Checked: read; run (`e14_beta_cost.py`, `lib_timing.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-03).
- Where: `crates/rheon-core/src/breaks.rs:390-397` (`studentized` calls `t_as_normal`);
  `breaks/pit.rs:71-126`; `breaks/read.rs:152-165` (`through_t`), `:194-201` (`hill`);
  `crates/rheon-polars/src/checks.rs:722-746` (once a row and slot).
- What the code does: `t_as_normal` evaluates `I_x(1/2, nu/2)` by continued fraction and then
  `Phi^-1`. Under a horizon, `through_t` reads the same map by Hill's (1970) transform where
  `nu >= 20` and `(nu - 1/2) ln(1 + x^2 / nu) <= nu / 2`, and falls back to the exact read
  elsewhere.
- First principles: the two functions compute the same quantity. The CHANGELOG gives Hill's
  form as within 1.5e-10 of `z` relative and about 5.5 ns a call against 165 to 210 ns, and the
  new per-row cost of `emit_breaks` (840 to 1,050 ns a row) as this one call. At the default
  memory `nu` is near 577, so every row with `|z|` below about 17 qualifies; at a breaks
  half-life of 7 or more the filled `nu` is 20 or more.
- Shows up when: `emit_breaks` on any model, every scored row and slot. On this machine
  (dev-wheel build, 4 cores, load 16 to 25) the library's incomplete beta at the transform's
  own arguments costs 490 to 620 ns a call at `nu` from 3 to 50,000 and `Phi^-1` 54 ns, against
  1,212 ns for a whole row of a two-feature `ewridge` without diagnostics. The continued
  fraction is not the problem: it takes 6 to 8 terms on average at every `nu` from 5 to 499,999
  and at most about 55 just past its side switch (`e7_cf_terms.py`); the cost is its fixed
  part. Whole-row timing could not resolve the difference at this load (`emit_breaks` less
  none: 4,735 ns a row new, 4,178 old, with run-to-run spread larger than the gap).
- Better answer: call the closed form from `studentized` under the same two conditions and
  keep `t_as_normal` for `nu < 20` and the far tail. That is one function moved from
  `breaks/read.rs` to where both callers reach it.
- Cost: `studentized` moves by up to 1.5e-10 relative where the closed form is taken, so the
  oracle that holds the transform to mpmath at 5e-16 needs that tolerance on those rows, and
  frozen states move in the tenth digit. No state.
- On record: the CHANGELOG records the 200 ns as the change's cost ("no budget case covers
  it") and adopts Hill's form for the factor reads only, "which it takes everywhere else"
  being the incomplete beta. Nothing found that weighs the closed form for the per-row score.
- New or older: only since these commits (the old read was one division).

<a id="brk-04"></a>
### BRK-04: Student's t at the Kish size is exact only at equal weights; under a short memory the score is conservative, and the module says "exactly `N(0, 1)` at every `nu > 0`"

- Severity: Low      Confidence: high
- Checked: run (`lib_null_rates.py gauss`, new build) and reproduced (`e1_pit_law.py`,
  `e1b_pit_moments_heavy.py`)
- **At `2e0494b` (update of 2026-12-13, read):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-04).
- Where: `crates/rheon-core/src/breaks/pit.rs:14-19` (the claim), `breaks.rs:390-397`
  (`nu = v1^2 / v2`); `CHANGELOG.md` ("keeps its size at every age").
- What the code does: the spread is `s^2 = sum(w v^2) / sum(w)` and `nu` is its Kish size.
- First principles: Satterthwaite's match. `s^2` is a weighted sum of chi-square(1) terms; the
  chi-square at `nu = (sum w)^2 / sum(w^2)` matches its mean and variance. At equal weights it
  is the exact law. Under exponential weights the third cumulant of `s^2` is 4/3 of the matched
  chi-square's, so small spreads are rarer than `F_nu` assumes and the tails of `z` are lighter
  than normal. Nothing else is off: the recursive residual is independent of the earlier rows'
  spread, the fitted coefficients cost no degree of freedom (that is what the recursive
  residual is for), and the sign symmetry of `z` keeps `cusum`'s variance at `S2`.
- Shows up when: breaks half-lives of about 5 and below. New build, Gaussian, rows 300 on:

  | `breaks_half_life` | filled `nu` | `\|z\| > 1.96` | `\|z\| > 3` | `E z^2` |
  |---|---:|---:|---:|---:|
  | 2 | 5.8 | 4.35% | 0.110% | 0.958 |
  | 5 | 14.4 | 4.86% | 0.223% | 0.990 |
  | 20 | 57.7 | 4.99% | 0.270% | 0.999 |
  | default (50) | 144 | 4.99% | 0.273% | 1.000 |

  The replica gives the same (4.39% / 0.11% at a half-life of 2; 0.0029% past 4 at a half-life
  of 5 against a nominal 0.0063%) and 3.35% / 0.023% at a half-life of 1. While the memory is
  still filling the weights are nearly equal and the size is exact from `nu = 1` (4.99 to 5.02%
  in the replica; 4.85 to 4.99% on the library in rows 1-20 at half-lives of 5 and more). The error is on the safe side
  and far smaller than the old ratio's (6.8% past 1.96 at a half-life of 5, old build).
- Better answer: say "exact at equal weights, conservative by up to 0.7 point at 5% under a
  memory of a few rows" in `pit.rs` and the reference page. A three-moment match (a shifted
  chi-square, which needs `sum(w^3)`, one more number a slot) would remove it; at these sizes
  it is not worth the state.
- Cost: documentation only.
- On record: PLAN 596 measures the size at a half-life of 200. Nothing found on short memories.
- New or older: only since these commits (the statement is new; the old form was worse).

<a id="brk-05"></a>
### BRK-05: The transform's stated accuracy, 4.4e-13 relative in `z`, does not hold in two bands: just past the incomplete beta's side switch at large `nu` below 5e5 (6.8e-12, on ordinary rows) and in the far tail's log branch (1.7e-11, port)

- Severity: Low      Confidence: high for the first band (run), medium for the second (port)
- Checked: run (`e6b_transform_accuracy.py`, `e12_side_switch.py`); reproduced
  (`e8_far_tail_port.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#brk-05).
- Where: `crates/rheon-core/src/breaks/pit.rs:106-112` (the tail below `nu = 5e5`);
  `special/beta.rs:245-258` (`1.0 - x` handed to the pair), `:206-238` (`beta_pair_at`, the
  complement side evaluated at `y`); `special.rs:166-170` (`ln_student_t_sf`'s far branch);
  `CHANGELOG.md` ("the worst relative error in `z` went from 1.6e-3 to 4.4e-13").
- What the code does: (a) below `nu = 5e5` the tail past `|x| = 1.73` is half of
  `1 - I_y(1/2, nu/2)`, which the pair reads as the continued fraction of `I_{1-y}(nu/2, 1/2)`
  at the rounded `1 - y`. (b) Where the tail is below the doubles' range, `ln_student_t_sf`
  forms `ln x = ln(df) - 2 ln(t) - log1p(df / t^2)`.
- First principles: (a) with `y = x^2 / (nu + x^2)` near `3 / nu`, `1 - y` is rounded to half
  an ulp of 1, and the fraction's first denominator is a difference of order `(x^2 - 3) / nu`,
  so the rounding is magnified by about `nu / (x^2 - 3)`: of order `nu` times 1e-16. The code's
  own comment at `pit.rs:84-85` gives this as the reason for leaving the incomplete beta at
  `nu >= 5e5`; just below that cut the loss is at its largest. (b) for `t^2 < df` the three
  logarithms cancel to a number of order `t^2 / df`; `-log1p(t^2 / df)` is the same quantity
  without the cancellation.
- Shows up when: (a) run once on 1.3 million rows, ordinary rows with `nu` in [499,700,
  500,000): worst relative error 6.8e-12 at `v/s = -1.757`, 5 of 50 rows past 1e-12; rows with
  `|v/s| > 3.1` below the cut, 4 of 40 past 1e-12. The library's `beta_inc_c(1/2, nu/2, y)`
  itself against mpmath at 60 digits (cross-checked by quadrature to 1e-55): relative error up
  to 1.1e-13 at `nu` = 5,000, 2.4e-12 at 50,000 and 2.4e-11 at 499,999, at most 1.5e-14 before
  the switch. Both builds read the same there. Rows at `nu >= 5e5` on the expansion read
  within 2.3e-16. (b) port of the far branch as built: 1.2e-13 at `nu` = 5e5, 1.1e-12 at 3e6,
  5.7e-12 at 2e7, 1.7e-11 at 6.9e7 (`t` = 38); with `-log1p(t^2 / df)`, at most 4e-15
  everywhere. On the library the one reachable point read 4.1e-13 (`nu` = 1.3e6, `v/s` =
  -44.6). No statistic is moved by either: the largest error is a ninth of what the
  project accepts from Hill's form.
- Better answer: (b) one line: `ln x = -log1p(t^2 / df)` where `t^2 < df`. (a) a continued
  fraction that takes both `y` and `1 - y` (the modified form of DiDonato and Morris), which
  forms the near-cancelling denominators from the exact small argument; or state the bound as
  about `nu` times 5e-17 below the cut. Adopting BRK-03 takes most ordinary rows off this path.
- Cost: none in state; values move in the eleventh digit and beyond.
- On record: the CHANGELOG entry's bound, "on both sides of each of the transform's cuts".
  The side switch is not one of the transform's cuts, which is probably why it was not sampled.
- New or older: (a) the incomplete beta's loss is there at 47f0246 too (same numbers on the old
  build); it reaches `studentized` only since these commits. (b) new.

<a id="bears-brk"></a>
### Earlier findings this change bears on (BRK)

- [STR-04](REVIEW-2026-12-11.md#str-04): stands; cited code moved only. The recursive residual is now formed at
  `checks.rs:722-746` and its spread at `breaks.rs:390-397` and `:428-491`. The change touches
  the breaks' own spread, not `sigma`: the diff of `stream.rs` leaves the `resid_var` fold as
  it was (read; not rerun). The change is the pattern [STR-04](REVIEW-2026-12-11.md#str-04) asks for, applied to one reader:
  the breaks now allow for the spread's own noise, `zscore` and the drift scale still do not.
- [STR-05](REVIEW-2026-12-11.md#str-05): stands; cited code moved only. `ljung_box`, ARCH-LM, `breusch_pagan`, `ramsey_reset`
  and White still fold `row.resid` (`checks.rs:1265-1311`), and `docs/DIAGNOSTICS.md:113`
  still says they consume the recursive residual (read; not rerun).
- [CEN-05](REVIEW-2026-12-11.md#cen-05): stands, changed in size: one more copy. `special/normal.rs:163` adds a local
  `LN_SQRT_2PI = 0.918_938_533_204_672_7`, the spelling one ulp low that `special.rs:38`
  (was `:36`) also carries.
- [VOL-05](REVIEW-2026-12-11.md#vol-05): stands; `special/bessel.rs` is untouched.
- [TIME-02](REVIEW-2026-12-11.md#time-02) and [REG-04](REVIEW-2026-12-11.md#reg-04): stand; `boundary.rs` is untouched (`POINTS = 400` at `:345`). The
  change adds `ln_student_t_sf` and `ndtri_ln`, which read a Student's t tail below the doubles'
  range, so the closed form through Student's t that [TIME-02](REVIEW-2026-12-11.md#time-02) proposes can now be built from
  functions already in the crate.
- Census note that `SCALE_ROWS = 10` (`breaks.rs:104`) was a sound gate: the constant is gone.
  What it guarded on continuous noise the transform now does better at every size. What it
  guarded on a target with mass near zero is open again ([BRK-02](#brk-02)).

<a id="area-fac"></a>
## The breaks' long-run factor under a horizon (FAC)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-breaks-factor/`.*

Builds compared: "old build" is 47f0246, "new build" is 52bab89, both dev-wheel builds on a
shared 4-core machine. Scripts are named relative to `scratch/upd-breaks-factor/`. "Replica"
means `replica.py`, a numpy re-implementation of the factor's recursion written from the module's
formulas; fed the new build's own `studentized` values it gives the new build's `cusum` at the
next row to between 5e-15 and 2.5e-11 (`lab_validate.py`), so it can stand in for the library
where a variant of the estimator has to be tried.

<a id="fac-01"></a>
### FAC-01: The 6 to 7% the CUSUMs hold under the declared overlap is Bartlett's taper bias in closed form, and inverting that form holds 4.4 to 5.0% from the same sums

- Severity: Medium      Confidence: high for the cause and the sizes (run, both builds); medium
  for the correction (tried on the replica, not built)
- Checked: run (`lab_size.py`, both builds); reproduced (`candidates.py`, `candidates2.py`,
  `replica_power.py`); derived (`dense.py`, the dense quadratic forms).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-01).
- Where: `crates/rheon-core/src/breaks/factor.rs:312-318` (`f = ratio / phi`), `:366` (`nu`);
  `crates/rheon-polars/src/spec/diagnostics.rs:393-400` (`L = 2 * horizon`);
  `CHANGELOG.md:59` ("The bandwidth stays twice the horizon") and the "now" row at `:68`;
  `docs/DIAGNOSTICS.md:471` and `:509` (the cause, as the owner records it).
- What the code does: `f = (1 + 2 Be / Ge) / phi` with Bartlett's weights `1 - l / (L + 1)`,
  `L = 2h`. `phi` makes the mean exactly 1 on independent terms. Nothing corrects the triangle's
  shrinkage of the lags that are not zero.
- First principles: under an `h`-row look-ahead the terms are MA(`h - 1`); with equal weights on
  the overlap their correlations are `1 - l / q` out to the overlap's width `q`, and the factor is
  `q`. Bartlett's weights at `M = L + 1` then converge to

      f_hat -> q - (q^2 - 1) / (3 M)

  which at `q = h`, `M = 2h + 1` is `1 - (h^2 - 1) / (3h (2h + 1))` of the truth: 0.90 at
  `h = 2`, 0.855 at 5, 0.843 at 10, 5/6 in the limit. The dense forms give 0.90 to 0.91, 0.866
  and 0.850 for the entry's cells (a little above the limit because the memory is finite). A
  statistic divided by `sqrt(0.85 f)` passes 1.96 on 7.1% of rows; the t read at `nu` takes a few
  tenths back, because under the overlap the ratio's real degrees of freedom are 1.4 to 2.1
  times `nu` (delta method on the dense forms: 71 against 51, 88 against 46, 188 against 88).
  That is the whole of the 6.1 to 6.9%: predicted 6.0, 6.3, 5.2, 6.5 and 6.9% for 20/4/2,
  200/4/2, 20/20/2, 50/10/5 and 200/20/10; the new build reads 6.09, 6.08, 4.61, 6.31 and 6.34%.
  The limit is a quadratic in `q`, so it can be solved for `q` given `f_hat`:

      f* = (3M - sqrt(9 M^2 - 12 M f_hat + 4)) / 2      for f_hat >= 1;   f* = f_hat below 1

  It is the identity at `f_hat = 1`, increasing, continuous, positive wherever `f_hat` is, exact
  for an equal-weight overlap of any width up to about `1.5 M` (so also for an overlap shorter
  than the one declared), and needs no new sum. For a geometric tail it removes two thirds of the
  bias (the bias is `2 rho / ((1 - rho)^2 M)`, the form assumes `(4/3)` of `rho / ((1 - rho)^2 M)`).
  It over-corrects only where far lags are negative and near lags positive, and then by a
  fraction of `1 / M`.
- Shows up when: any horizon above 1 row with the overlap the horizon declares, which is the case
  the option exists for. `|cusum| > 1.96` on quiet streams, rows 24 to 26 half-lives in, in %
  (memory / lags / true factor; library columns 1,000 to 2,000 streams, replica 800 to 2,000):

  | cell | old build | new build | replica, as coded | replica, `f*` everywhere | replica, `f*` at `f_hat >= 1` | replica, Bartlett at `2L` |
  |---|---:|---:|---:|---:|---:|---:|
  | 20/4/2 | 3.93 | 6.09 | 6.14 | 5.01 | 5.01 | 5.48 |
  | 200/4/2 | 5.94 | 6.08 | 6.35 | 4.96 | 4.96 | 5.64 |
  | 20/20/2 | 0.35 | 4.61 | 4.77 | 4.63 | 4.62 | 4.36 |
  | 50/10/5 | 4.24 | 6.31 | 6.71 | 4.88 | 4.88 | 5.58 |
  | 200/20/10 | 5.43 | 6.34 | 6.56 | 4.41 | 4.41 | 5.34 |
  | 9/4/1 | 2.71 | 4.58 | 4.93 | 5.17 | 4.86 | 4.78 |
  | 20/4/1 | 3.56 | 5.07 | 4.64 | 4.76 | 4.57 | 4.53 |
  | 20/20/1 | 1.49 | 4.50 | 4.30 | 4.40 | 4.29 | 4.01 |
  | 50/10/1 | 3.33 | 5.04 | 5.27 | 5.30 | not run | 5.08 |

  `|cusum| > 3` (0.27% nominal) under the overlap: 0.29 to 0.45% on the new build (0.10% at
  20/20/2); on the replica
  0.38 to 0.50% as coded and 0.17 to 0.28% with `f*`. `cusum_sq` carries the same bias (5.3 to
  6.6% on the new build under an overlap).
- Better answer: read `f*` in place of `f` in `factor::read`. A wider bandwidth does not do it:
  the bias falls only as `1 / (3c)` at `L = 2ch`, and doubling the lags leaves 5.3 to 5.6% in the
  four cells that read above 6%, while doubling the ring and halving `nu`. A flat-top window on
  the same lags also holds 4.2 to 4.9% under the overlap on the replica, but it gives up the property this change was made for: its factor fell to 0 or
  below on 0.03% of reads at 20 lags and a memory of 20.
- Cost: one square root a read; no state, no schema. Moves `cusum`, `cusum_sq` and `break_wald`
  under a horizon wherever `f_hat > 1`. Detection is at most one row later (`replica_power.py`:
  a 1 sd shift at 20/20 passes 3 in 99.8% of streams, median row 24, either way; the replica does
  not model the spread the residuals are studentized by, so its level of detection is above the
  library's 83%, and the comparison is between the two forms only). `break_wald`
  becomes more conservative still where its slope does not share the factor (FAC-02). Not
  tried on a clock: there `M` has to be the rows inside one bandwidth, which the ring knows.
- On record: the entry records the decision ("The bandwidth stays twice the horizon") and the
  guide records the cause ("Bartlett's ... triangle reaches 0 at `2h`"). This reopens the
  consequence, not the bandwidth: the new evidence is that the bias has a closed form that can be
  inverted at no state, and that it, not the bandwidth, is the lever.
- New or older: the bias was there at 47f0246 too, hidden under the earlier form's larger errors
  in both directions (0.35 to 5.94% above). Since these commits it is the only thing left above
  5% on steady rows.

<a id="fac-02"></a>
### FAC-02: `break_wald` scales every coefficient's variance by the intercept's factor; for a slope on a feature that does not persist, declaring the horizon takes the test from 5% to 0.06% and a slope break from 99.8% detected to 3.4%

- Severity: Medium      Confidence: high (run, both builds)
- Checked: run (`lab_wald.py 50 5 500`, both builds).
- **At `2e0494b` (update of 2026-12-13, run):** Stands, changed in size (more conservative under the new default window; now stated in the builder and the guide). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-02).
- **The lead's own check:** on a slope-only fit with errors that overlap 5 rows, a slope break of 0.5 is found in 5.8% of 400 streams with `horizon_rows=5` declared on the new build, in 40.5% on the old build, and in 100% on both with no horizon declared: [runs record](REVIEW-2026-12-11-RUNS.md#upd-lead-fac-02).
- Where: `crates/rheon-core/src/breaks.rs:1547` (`wald_in`: the distance over `s2 * long_run`);
  `crates/rheon-polars/src/checks.rs:813-818` (`f` from `long_run_residuals`, one scalar for all
  `k` coefficients); `CHANGELOG.md:74-75`; `docs/DIAGNOSTICS.md:509`.
- What the code does: the Wald distance between the twin fits is divided by `s2 * f`, `f` the
  studentized residuals' factor, and read through `F(k, nu)`.
- First principles: under an overlap the variance of the coefficient difference is a sandwich
  whose middle is the long-run variance of the scores `x_t e_t`. For the intercept the score is
  `e_t`, and the factor is `f`. For a slope the score's autocorrelation at lag `l` is
  `rho_x(l) rho_e(l)`, so its factor is `1 + 2 sum rho_x(l) rho_e(l)`: 1 for a feature with no
  memory, and `f` only for a feature that does not move inside the overlap. One scalar is right
  for one of them.
- Shows up when: `emit_breaks` under a horizon with a feature whose autocorrelation dies inside
  the horizon (returns, surprises, differenced series). Memory 50, a 5-row overlap,
  `horizon_rows=5`, 500 streams, share of steady rows past `chi2(k)`'s 5% value:

  | feature | coefficients tested | old build | new build | horizon not declared (new build) | slope's own factor |
  |---|---|---:|---:|---:|---:|
  | white | slope (k = 1) | 0.14% | 0.06% | 7.2% | 1.00 |
  | white | intercept and slope (k = 2) | 0.50% | 2.31% | 33.6% | 1.00 |
  | AR(1) 0.9 | slope (k = 1) | 3.02% | 3.44% | 31.8% | 4.26 |
  | AR(1) 0.9 | intercept and slope (k = 2) | 2.46% | 4.37% | 49.2% | 4.26 |

  A slope break of `d` on the white feature, share of streams past `chi2(k)`'s 0.1% value within
  4 half-lives (new build; old build in brackets):

  | d | k | horizon declared | not declared |
  |---|---|---:|---:|
  | 0.25 | 1 | 0.0% (0.6%) | 47.6% |
  | 0.5 | 1 | 3.4% (31.0%) | 99.8% |
  | 0.5 | 2 | 4.8% (17.8%) | 100% |
  | 1.0 | 1 | 99.6% (100%) | 100% |

  Only the `k = 1` rows compare tests of about the same size (7.2% at the 5% value and 0.39% at
  the 0.1% value without the declaration); at `k = 2` the undeclared test is far over size
  because of its intercept. So for a slope alone on such a feature the user gets a better test
  by not declaring the horizon, which is not what the option's text leads them to do.
- Better answer: give each tested coefficient the factor of its own score. The smallest step
  with the present machinery is one more channel per tested feature, the terms `x_j z` beside
  `z`, each with its own `(f_j, nu_j)`, and the distance formed over `D^(1/2) V D^(1/2)` with
  `D = diag(f_j)`; the full answer is the sandwich's middle over the twin's coefficients, which
  `emit_robust_se` already keeps for the main fit. Neither was built or tried here; the last
  column above is the slope's factor computed in numpy from the same streams, to show how far the
  scalar is from it.
- Cost: 8 sums and one ring column a tested feature for the per-coefficient form (the state grows
  from `8 (3L + 30)` by `8 (L + 8)` a feature); a schema step; `break_wald` moves under a
  horizon.
- On record: known and stated ("conservative under an overlap whose factor its slope does not
  share", "near exact for persistent features and conservative for independent ones"). This
  reopens it with the size of "conservative" (a factor of 80 in the rejection rate, and the loss
  of a slope break of half a spread) and its cause in one line of algebra.
- New or older: older (one scalar at 47f0246 too). Since these commits the slope-only test is
  more conservative (0.06% against 0.14%) and the `d = 0.5` break is found less often (3.4%
  against 31.0%): the earlier factor's noise read low often enough to let some through.

<a id="fac-03"></a>
### FAC-03: A state saved at 47f0246 on a clocked spec with an `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused at 52bab89 as "damaged"

- Severity: Medium      Confidence: high (run: saved by the old build, loaded by the new)
- Checked: run (`lab_state2.py save` under the old build, `lab_state2.py load` under the new;
  first seen in `lab_state.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part (fixed for the states it was filed on; the same refusal now meets states written by the two builds in between). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-03).
- **Counted under [HSP-01](#hsp-01):** the same defect, met by this area's reviewer working apart. It is kept here as filed and is not counted again in the tables.
- Where: `crates/rheon-polars/src/stream.rs:1997-2011` (the refusal);
  `crates/rheon-polars/src/checks.rs:603-606` (the breaks' shape under `spec.breaks_clock()`);
  `crates/rheon-polars/src/spec/horizon_span.rs:79-81`; `crates/rheon-polars/src/bank.rs:5372-5380`
  (the schema-74 restart, which clears the factor and nothing else); `CHANGELOG.md:120-125`
  (the entry's state claim) and `:213-240` (the clocked horizon's entry, which says nothing of
  saved states).
- What the code does: since the clocked horizon, a spec with a `clock`, an `embargo` and no
  `horizon_rows` has a horizon (`horizon_span` defaults to `embargo`). A state saved before that
  holds, for such a spec, diagnostics shaped for no horizon (`clock: None`, no ring). On load the
  spec from the file now asks for the clock form, `has_shape_clock` is false, and the loader
  says the file "is damaged ... Load an undamaged copy of the state file, or rebuild it from its
  input".
- First principles: the file is not damaged; the default's meaning changed under it. The
  project's rule is that every schema still loads, and where a state's sums have no reading
  under a new meaning they restart (this entry does exactly that for the rows form). The same
  rule applies one commit earlier.
- Shows up when (old build saves, new build loads, 600 rows then 300):

  | spec | result |
  |---|---|
  | clock, `embargo`, `emit_breaks` | refused as damaged |
  | clock, `embargo`, `emit_specification` | refused as damaged |
  | clock, `embargo`, `emit_robust_se` | refused as damaged |
  | clock, `embargo`, `emit_breaks`, `horizon_rows=3` | loads, factor restarted |
  | clock, `embargo`, no diagnostics | loads |
  | clock, no `embargo`, `emit_breaks` | loads |

  The cause is the spec's default and not the layout, so by reading the same test meets a state
  of any earlier schema on such a spec; only schema 73 was run. Whether a released version wrote
  such states is for the owner to say.
- Better answer: on loading a state older than the clocked horizon whose spec has a clock, an
  embargo, no `horizon_rows` and no `horizon_span`, either keep the meaning the state was saved
  under (set `horizon_span = 0` on the loaded spec and say so once), or start the affected
  diagnostics fresh in the clock form, as the loader already does where a spec's count of
  diagnostics differs (`stream.rs:1997-1998`) and as schema 74 does for the factor. The first
  keeps the user's outputs continuous; the second gives the new default. `found < 74` with
  `clock.is_none()` on the saved breaks identifies the case.
- Cost: a few lines in the loader and one frozen fixture of such a state.
- On record: nothing found in the changelog entries or the records on a saved state under this
  change of default. The factor's entry claims the load for "a saved state with `emit_breaks`
  under a horizon"; a clocked state with an embargo was not under a horizon when it was saved,
  so the claim as worded is not broken, but the user who reads it will expect the file to load.
- New or older: new since f904382 (the clocked horizon), which is outside this area's commits
  and may be reported by that change's reviewer as well. Filed here because this area's own
  state check ran into it.

<a id="fac-04"></a>
### FAC-04: "No row-count gate" has an implicit one: for about `2L` rows the fields are present and never pass, and `nu` is three to four times below the young ratio's real degrees of freedom

- Severity: Low      Confidence: high for the sizes and the early blindness (run); medium for the
  cause's remedy (two remedies tried, neither is ready)
- Checked: run (`lab_young.py`, `lab_early.py` both builds, `lab_floor.py`); reproduced
  (`replica_young.py`, `dense_young.py`, `replica_floor.py`, `replica_bound.py`).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part (stated in the guide, with the earlier window's numbers; the early blindness stands and starts a little later). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-04).
- Where: `crates/rheon-core/src/breaks/factor.rs:366` (`nu = phi N^2 / (2 Q)`);
  `CHANGELOG.md:58-59` ("there is no row-count gate"); `docs/DIAGNOSTICS.md:469-471`.
- What the code does: the fields appear from row 6 of a stream (row 14 on the old build) and are
  read through t at `nu`, the pairs' Kish size times `phi`.
- First principles: `nu` is the degrees of freedom of a Bartlett variance over unknown
  correlation at the bandwidth, about `1.5 n / (L + 1)`. While the stream is shorter than a few
  bandwidths that is 1 to 3, and t at 1 to 3 degrees of freedom maps almost nothing past 1.96.
  The centred ratio's real spread on independent terms is much smaller than that: at a memory of
  200 under 20 lags, 40 rows in, `nu` is 1.2 while the ratio's standard deviation (0.68) is that
  of 4.3 degrees of freedom; under 64 lags, 160 rows in, `nu` is 2.0.
- Shows up when: the first rows of a stream or group, the rows after a reset, and the rows after
  a schema-74 load (the factor restarts while the CUSUM's sums go on). New build, 3,000 quiet
  streams, memory 20:

  | rows | 4 lags: `\|cusum\| > 1.96` | 20 lags: `\|cusum\| > 1.96` | 20 lags: `cusum_sq` | 20 lags: `break_wald` past 5% value |
  |---|---:|---:|---:|---:|
  | 5-10 | 0.00% | 0.00% | 0.00% | 0.00% |
  | 10-20 | 0.91% | 0.00% | 0.00% | 0.00% |
  | 20-40 | 4.04% | 0.00% | 0.00% | 0.00% |
  | 40-60 | 4.92% | 0.72% | 0.80% | 0.25% |
  | 60-120 | 5.13% | 3.04% | 3.36% | 2.10% |
  | 120-240 | 4.99% | 4.21% | 4.73% | 3.89% |

  A shift `t0` rows into a stream, share of 400 streams passing 3 within 100 rows and the median
  first row (memory 200; "plain" is the same streams with no horizon declared and no overlap):

  | lags / t0 | shift | old build | new build | plain |
  |---|---|---|---|---|
  | 20 / 40 | 2 sd | 4.2%, 222 | 9.2%, 157 | 100%, 16 |
  | 20 / 40 | 5 sd | 6.8%, 203 | 1.0%, 176 | 100%, 8 |
  | 4 / 40 | 5 sd | 100%, 44 | 100%, 17 | 100%, 7 |
  | 64 / 100 | 5 sd | 3.0%, never | 0.0%, never | 100%, 9 |

  So under many lags neither build sees a shift early in a stream; the new one is no worse in
  kind, and far better once the stream is a few bandwidths long (FAC-01's table and the entry's
  shift table, which hold).
- Better answer: first, say it: the guide's "a young factor ... reads as little evidence" is in
  numbers "nothing passes for about `2L` rows, under 1% to about `4L`, 5% from about `8L`", and
  that holds again after a reset or an old state's load. Two remedies were tried and are not
  recommended as they stand. (a) Matching the degrees of freedom to the ratio's real spread
  lifts the size at 200/20, row 40, from 0.00% to 3.2% on the replica, still short of 5% because
  the young ratio is not chi-square shaped. (b) The declaration bounds the factor: an
  MA(`h - 1`) has long-run over short-run variance at most `h` (Cauchy and Schwarz), so
  `|x| / sqrt(h)` is a floor for the statistic. On the replica the floor brought a 5 sd shift's
  median first passage from row 34 to 13 (20 lags) and from 111 to 34 (64 lags) for under 0.9
  point of size; on the new build it did almost nothing (1.0% to 11.2% at 20 lags, 0.0% to 0.0%
  at 64; `lab_floor.py`), because there the shift is also in the spread the residuals are
  studentized by, which the replica does not model.
- Cost: documentation only for the first step.
- On record: the entry's "there is no row-count gate" and the guide's sentence on a young
  factor. Not a reopened decision: the reading is conservative by design; the finding is its
  length in rows and that `nu` overstates the uncertainty there.
- New or older: the early blindness is older (the old build is as blind at 20 and 64 lags). The
  fields' presence from row 6 with a size of 0 is new.

<a id="fac-05"></a>
### FAC-05: The factor's sums carry the weights to the fifth power, so under a horizon the fields are null above a weight scale of about 1e50 and silently different below about 1e-50, where the old build was invariant

- Severity: Low      Confidence: high (run, both builds)
- Checked: run (`lab_edges.py` both builds, `lab_edges2.py` new build).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-05).
- Where: `crates/rheon-core/src/breaks/factor.rs:262-278` (`w3 * ww`, `ww * ww` folded),
  `:300-302` (a fold with a sum that is not finite is refused), `:333-356` (`s1 * s3`,
  `s1 * k11` and the like: products of two such sums at the read).
- What the code does: the group sums hold `w^1` to `w^5` and the read multiplies pairs of them,
  reaching about `w^6`.
- First principles: `f`, `phi` and `nu` are homogeneous of degree 0 in the weights, so the
  fields should not depend on the weights' unit. Every other sum the breaks keep is of degree 2.
- Shows up when (1,200 rows, weights uniform on 0.5 to 1.5 times `c`, `min_weight` scaled with
  them, `horizon_rows=3`; 935 rows carry a `cusum` at `c = 1`):

  | `c` | new build | old build |
  |---|---|---|
  | 1e-50 to 1e50 | equal to `c = 1` within 2e-11 | equal within 1e-11 |
  | 1e55, 1e60, 1e70 | `cusum`, `cusum_sq`, `break_wald` null on all 935 rows | equal within 1e-11 |
  | 1e-55 to 1e-80 | all 935 rows read, every `cusum` off by more than 1% (largest relative difference 1.4), no null, no warning | equal within 1e-11 |

  With no horizon the new build is invariant from 1e-70 to 1e70 (within 4e-10). The target's scale is sound on
  both builds (`x 1e6`, `x 1e-6`, `x 1e-150` within 7e-12). Weights this far from 1 are rare;
  the low side is the one that matters, because it returns numbers.
- Better answer: keep the sums in units of a reference weight: store the group's first positive
  weight (or the running `S2 / S1`) once and fold `w / w_ref`. All fourteen sums then stay near
  1 whatever the unit, and the read needs no change. Failing that, refuse the read (null) where
  a sum is subnormal, as the fold already refuses one that is not finite.
- Cost: one `f64` a group and one division a row; a schema step if the reference is stored.
- On record: nothing found on the weights' unit for this change.
- New or older: new since 334868e (the old build's lag products were of degree 2).

<a id="fac-06"></a>
### FAC-06: The reads do more work than their own notes say: the Wald map takes an incomplete beta function at `k` of 1 and 2 where it has a closed form in `w`, and the factor is formed three times a row

- Severity: Low      Confidence: high that the code is as described (read); the saving is not
  measured
- Checked: read; reproduced for the closed form's accuracy (`halley_check.py`). Not timed: see
  "Could not test" under Coverage.
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-06).
- Where: `crates/rheon-core/src/breaks/read.rs:388-405` (`f_upper` first, then
  `ndtri(0.5 * sf)^2` at `k = 1` and `-2 ln(sf)` at `k = 2`) against the module's note at
  `:39-41`; `crates/rheon-polars/src/checks.rs:804-805, 815` and
  `crates/rheon-core/src/breaks.rs:543-570` (`cusum`, `cusum_sq` and `break_wald` each call
  `factor::read`); `crates/rheon-core/src/breaks/factor.rs:321-366` (the group's part of
  `centred`: `delta`, the 2 by 2 inverse, `W`, `EG`, `EB`, `phi`, `nu`, is the same for every
  channel of a group); `read.rs:87-102` (one cache slot keyed on `(nu, k)`).
- What the code does: at `k = 2` it evaluates `P(F(2, nu) > w / 2)` by the incomplete beta
  function and then `-2 ln` of it. At `k = 1` it evaluates the `F` tail and then a normal
  quantile, although `through_t` beside it has Hill's transform. The group's sums are reduced
  three times a row. The cache holds one `(nu, k)`: wherever t takes the exact route (`nu < 20`
  or far tails) it alternates with the Wald's key within a row, and under uneven weights `nu`
  changes every row, so the pairs are formed afresh each time.
- First principles: `P(F(2, nu) > w / 2) = (1 + w / nu)^(-nu / 2)` exactly, so the read at
  `k = 2` is `nu * ln(1 + w / nu)`, one `log1p`; at `k = 1` it is `through_t(sqrt(w), nu)^2`.
  The module's note says as much. The two agree with the present route to 2e-16 for `w >= 1`;
  for tiny `w` the closed form is the more exact (the present route is off by 9e-5 relative at
  `w = 1e-12`, harmless but real).
- Shows up when: `emit_breaks` under a horizon with one feature and an intercept, or one feature
  alone (`k` of 2 and 1), the commonest shapes. The entry prices a Wald at 260 to 400 ns at
  `k = 3` and Hill's transform at 5.5 ns.
- Better answer: `k = 2`: `nu * ln_1p(w / nu)`. `k = 1`: `through_t(sqrt(w), nu)` squared. Read
  a group's `(delta, C, W, EG, EB, phi, nu)` once a row and pass it to the channels. Give the
  cache two slots, or key the t pairs apart from the `F` pairs.
- Cost: none in state; outputs at `k <= 2` move in the last digits.
- On record: the entry says the `chi2` quantile is in closed form at `k` of 1 and 2, which is
  true of the quantile and not of the tail before it.
- New or older: new (the reads came with e996bda).

<a id="fac-07"></a>
### FAC-07: Five statements about the factor that the code or a run does not bear out

- Severity: Low      Confidence: high
- Checked: read; run (`lab_outlier.py`, `lab_bigshift.py`, `lab_size.py`); derived (`dense.py`).
- **At `2e0494b` (update of 2026-12-13, read):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#fac-07).
- Where and what:
  1. `crates/rheon-core/src/breaks.rs:67-97`: the module's account of the horizon is the earlier
     estimator's (`P1_l`, `G1` as "the fallback alone", `1 + 2 sum P1_l / S2`). None of it is in
     the code any more.
  2. `CHANGELOG.md:55`, `docs/DIAGNOSTICS.md:465`, `factor.rs:20-22`: "It lies in `(0, L + 1]`".
     That is the range of `1 + 2 Be / Ge`. The factor is that over `phi`, and `phi < 1`: 0.87 at
     a memory of 20 under 20 lags, 0.92 at 9 under 4, 0.97 at 200 under 20. The range is
     `(0, (L + 1) / phi]`, 24.1 where the text says 21.
  3. `CHANGELOG.md:82-83`: "A single row at 1,000 spreads now holds `cusum` past 1.96 for the 180
     rows after it". The test behind it (`breaks.rs:4887-4907`) is a shift that stands at 1,000
     spreads, and that holds: on the new build 99.5% of 200 streams keep `cusum > 1.96` on all
     180 rows (48% on the old build). A single row does not and cannot: on the new build every
     stream holds for the next 20 rows and none for the next 60, and its weight after 180 rows at
     a memory of 20 is `2^-9`. `docs/DIAGNOSTICS.md:289` says the opposite of the entry's
     sentence, correctly.
  4. `python/rheon/spec.py:1277-1285`: the docstring has the terms "less their projection on the
     CUSUM's weights" (the level added in e996bda is missing) and quotes 4.0-5.5% and 4.1-6.9%,
     which are the weights-alone form's sizes; the entry gives 4.6-5.5% and 4.7-6.9% for the form
     that shipped.
  5. `CHANGELOG.md:68`: 200/4/2 "now" 5.4%. The new build reads 6.08% on 1,000 streams, the
     closed form gives 6.3%, and the replica 6.35%. 5.4 looks like a low draw; the cell belongs
     with the other overlap cells at 6 to 7%.
- Better answer: correct the five texts.
- Cost: none.
- On record: these are the record.
- New or older: new.

<a id="bears-fac"></a>
### Earlier findings this change bears on (FAC)

- **[LIN-03](REVIEW-2026-12-11.md#lin-03)** (Bartlett at `2h` under-reads the standard error on a persistent feature): stands,
  cited code moved only. `crates/rheon-core/src/sandwich.rs:1358` and `:2154` are the same
  weights (`1 - (l + 1) / (lags + 1)`); the 77 lines added to the file are the clock form's
  accessors. The first review's `verify-v1-ewridge-linear/lin03_hac.py`, case c (600 rows,
  horizon 10, feature autocorrelation 0.98, 400 replications), under both builds: mean
  `se_coef_hac` over the slope's true spread 0.908 and 0.908; `robust_se_lags=h` 0.835 and
  0.835; `4h` 0.944 and 0.944; the trapezoid rebuilt on the library's residuals 0.980 and 0.980.
  The change bears on it in one way: the breaks' factor now shows the same shrinkage
  in the owner's own measurements (the 6 to 7% cells), and [FAC-01](#fac-01) gives its closed form. A
  flat-top window was tried here too; for the breaks' scalar factor it crosses 0, so [FAC-01](#fac-01)
  proposes an inversion instead. For the sandwich, [LIN-03](REVIEW-2026-12-11.md#lin-03)'s answer is unchanged.
- **[PY-02](REVIEW-2026-12-11.md#py-02)** (the HAC statistics of `rp.eval` read against `N(0,1)` and `chi2`): stands.
  `python/rheon/polars/eval.py`, `_eval_compare.py` and `crates/rheon-core/src/gw_metrics.rs`
  have no diff between the two commits (read; not re-run). What changed is elsewhere: the
  breaks now do for their own statistics what [PY-02](REVIEW-2026-12-11.md#py-02) asks of `rp.eval`. They read through t and
  `F` at the variance estimate's own degrees of freedom, with the mean correction `phi`, and
  that half works (4.5 to 5.1% with no overlap, from 1.5 to 3.8% before). The other half of
  [PY-02](REVIEW-2026-12-11.md#py-02), the truncation bias, is what [FAC-01](#fac-01) is about. The breaks' `nu` is a design `rp.eval`
  could share.
- **[PY-01](REVIEW-2026-12-11.md#py-01)** (`giacomini_white(horizon=h)` keeps `lags=0`): stands; no diff in the files it cites
  (read). The breaks keep the bandwidth rule [PY-01](REVIEW-2026-12-11.md#py-01) proposes for it (`2h`), and [FAC-01](#fac-01)'s sizes
  are the same 6 to 8% the first review's run corrected [PY-01](REVIEW-2026-12-11.md#py-01)'s proposal to, for the same reason.
- **[STR-05](REVIEW-2026-12-11.md#str-05)** (`ljung_box`, `breusch_pagan` and `ramsey_reset` fold the raw residual): stands,
  cited code moved only. `crates/rheon-polars/src/checks.rs:1294-1295` still passes `row.resid`
  to the specification tests, and `docs/DIAGNOSTICS.md:113` still says all of them consume the
  recursive residual. These commits change the breaks' terms only. (Under a horizon on a clock
  `ljung_box` is now null with a notice; that is the clocked horizon's change.) Read; not re-run.

<a id="area-ssp"></a>
## The smoother on a clock: `smooth_span` (SSP)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-smooth-span/`.*

<a id="ssp-01"></a>
### SSP-01: Under `hmm`, a row of weight 0 straight after a break carries every open observation, and the next learned row writes them again

- Severity: Medium      Confidence: high
- Checked: run (`hmm_clear2.py`; `kal_break.py` for the `kalman` side)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed (and [INV-03](#inv-03), the same defect). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-01).
- **Found twice, and run by the lead:** the invariants' reviewer met it by run and filed it as [INV-03](#inv-03). It is counted once, here. The lead's own 80-row run wrote 69 values for 65 observations under `hmm`, and each observation once under `kalman`: [runs record](REVIEW-2026-12-11-RUNS.md#upd-lead-ssp-01).
- Where: `crates/rheon-polars/src/stream.rs:4191-4206` (a weight-0 row after a session change
  or a capped gap is scored on a copy of the model, after `copy.clear_lags()`), `:4809-4819`
  (`span_smooth::write` takes the closed values from whatever model is in the instance, here the
  copy), `:5674-5678` (the instance's own model is put back, its ring untouched);
  `crates/rheon-core/src/hmm.rs:2811-2815` and `hmm/smooth.rs:411-414` (`clear_lags` under
  `smooth_span` first closes every row still open).
- What the code does: the copy's `clear_lags` closes all open rows into the copy's own list of
  closed values. `write` then puts them on the weight-0 row. The copy is dropped and the
  original model, whose ring still holds the same rows as open, is restored. The next row of
  positive weight sees the same break, clears the real ring, and writes the same values again.
  Each further weight-0 row before that one repeats the write.
- First principles: the documented contract is that a value is "written once, on the first row
  of weight above 0". A copy made to score one row must not write output on behalf of state it
  does not own. The values themselves are right (the same number both times); what is wrong is
  that they appear on a row documented to close nothing, and more than once. A user who
  explodes the lists and joins on `smoothed_for`, or sums state probabilities, counts those
  observations two or more times with no sign of it.
- Shows up when: `hmm` with `smooth_span`, a weight column that has a 0 on the first row after a
  gap past `gap_cap` or after a session change. 60 rows on a unit clock, a gap of 101 before row
  30, `gap_cap = 10`, `smooth_span = 5`: with row 30 at weight 0, 59 values are written for 54
  observations, 5 of them twice (rows 30 and 31), and row 30 carries values. With rows 30..33 at
  weight 0: 71 values for 51 observations, the same 5 written five times. The same with a
  session change in place of the gap. Chunks of 1, 7 and the whole frame agree, so it is the
  rule itself, not a chunk edge. Without the break (`gap_cap = 1e9`) or without the weight-0
  row: every observation once. `kalman` is not affected (its `clear_lags` does nothing):
  `kal_break.py` shows 0 written twice.
- Better answer: do not write span values from a model that is a scoring copy: skip
  `span_smooth::write` on a row whose `kept_model` is set (or drop the copy's closed list before
  the write). The real model then closes and writes them once, on the first learned row after
  the break, as documented. A test: one weight-0 row after a capped gap, asserting an empty list
  on it and each stamp once in the whole output.
- Cost: one condition on a cold path; no state or schema change. Output moves only on the rows
  that are wrong today.
- On record: nothing found. The builder's text says "A break that clears the smoother writes the
  rows still open with the rows learned so far", which is what the first learned row does.
- New or older: new with `2a547b7`. At `47f0246` the rows form of `clear` closes nothing, so a
  copy had nothing to write.

<a id="ssp-02"></a>
### SSP-02: Each row that closes a span walks every open observation, so the cost of a row grows with the rows inside `D`; composing the slots' maps (TS-03's answer) holds on the clock too

- Severity: Medium      Confidence: high (cost measured; the composed form reproduced in numpy,
  its gain on the crate not measured)
- Checked: run (`cost.py`), reproduced (`two_stack_clock.py`)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-02).
- Where: `crates/rheon-core/src/kalman/smooth/span.rs:284-311` (`span_values`; the loop at
  `:303-309` runs `pass_one` over all of `ring.slots`, newest first, and reads out only the
  oldest `count`), `crates/rheon-core/src/hmm/smooth.rs:222-284` (`close_first`; the backward
  loop at `:247-263` over the whole ring, with fresh vectors each call).
- What the code does: on a row that closes at least one span, one backward pass from the newest
  observation to the oldest open one: `O(n k²)` a target for the means, `O(n k³)` with the
  standard errors, `n` the observations open. On a steady stream every row closes about one
  span, so every row pays for all `n`, and a span of data costs `O(n²)`.
- First principles: each slot is an affine map on `(m, V)`: `m ← c + G m`, `V ← K + G V Gᵀ`, and
  maps compose in closed form (`c = c₁ + G₁c₂`, `G = G₁G₂`, `K = K₁ + G₁K₂G₁ᵀ`). The product
  over a sliding window is a two-stack queue: suffix composites for the older slots, one running
  composite for the newer. Slots leave from the old end in any number, so closes that come none
  or many to a row fit as well as the rows form's one a row. Amortised work is a constant number
  of `k × k` products a row, whatever `n` is. Where most of the ring closes on one row (the row
  after a long gap), the shared pass is already cheap per value, so the right form keeps it for
  that case.
- Shows up when (dev-wheel build, one thread, microseconds a row, unit clock so `D` observations
  are open):

  | coefficients, se | no smoother | `D`=10 | `D`=100 | `D`=750 | `D`=3000 |
  |---|---|---|---|---|---|
  | 3, no | 2.6 | 9.7 | 11.6 | 97 | 390 |
  | 3, yes | 2.6 | 15.4 | 31.4 | 301 | 861 |
  | 11, no | 3.6 | 14.9 | 26.8 | 122 | 783 |
  | 11, yes | 2.8 | 37.4 | 291 | 1,898 | 6,232 |
  | `hmm`, 3 states | 6.0 | 9.9 | 9.0 | 35.8 | 133 |

  At 11 coefficients with standard errors and 750 observations inside the span, a row costs
  about 680 times the filter's. The default `max_state_bytes` holds 116 such observations, so by
  default the cap is also what bounds the time (near 0.3 ms a row); a user who raises the cap to
  hold a longer span meets the table. The numpy model counts `k × k` products a row, variances
  kept, pass against two-stack: 97.2 against 9.8 with 50 open, 1,311 against 9.5 with 750 open,
  193 against 8.9 on Poisson arrivals with about 200 open, and 5.2 against 7.8 on a stream whose
  spans mostly close in bulk after long gaps (the one case where the pass wins). The two agree
  to 1.9e-15.
- Better answer: the two-stack queue for `kalman`, falling back to the shared pass when a row
  closes more than half the ring. For `hmm` the backward step is the linear map
  `Π diag(f_s)`, which composes the same way where each row keeps its own matrix (`tvtp_coef`,
  or fixed parameters). Under count learning every step reads the newest `Π`
  (`hmm/smooth.rs:254-258`), so there the composites cannot be kept; `hmm`'s constant is small
  and it can stay as it is.
- Cost: the ring's memory about doubles for `kalman` (a composite beside each slot), which the
  byte accounting and the documented bytes an observation must follow; the state gains fields.
  Values would agree with today's to rounding, not to the bit, so the row-clock identity with
  `smooth_lag` "to the bit" needs both forms moved together or stated to rounding.
- On record: the CHANGELOG states the cost: "A row costs one backward pass over the open
  observations when a span closes, `O(n k^2)` (`O(n k^3)` with the standard errors), shared by
  the observations that close together." The cost is known; what is new here is the measurement
  and that TS-03's composition carries over to irregular closes.
- New or older: TS-03 on a new path. In the rows form `n` is the `L` the user wrote; on the clock
  the data decides it.

<a id="ssp-03"></a>
### SSP-03: A reset drops the observations still open without a value, and `hmm` has no read of the tail at all

- Severity: Medium      Confidence: high
- Checked: run (`reset_cap.py`, `tail.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-03).
- Where: `crates/rheon-polars/src/stream.rs:4109-4111` (`inst.reset()` rebuilds the model with
  nothing closed first); `crates/rheon-polars/src/bank/smoothed.rs:43-49` (`smoothed_tail`
  refuses any spec that is not `kalman`).
- What the code does: at a reset (`session_gap="reset"`, a step back past its threshold, a drift
  reset) the model is replaced, and the observations inside the last `D` before it never get a
  smoothed value. At the end of a stream the open observations of a `kalman` spec can be read
  with `ModelBank.smoothed_tail`; for `hmm` that call is refused, so its last `D` is not
  readable by any route.
- First principles: at a reset every row the old model will ever see has been seen, so each open
  observation's value "given every row learned so far" is final and costs one pass that the code
  already has (`hmm`'s `clear` does exactly this at a break). Dropping them is a loss with no
  gain. On the clock the loss is `D` of every session, a number of rows the data decides, where
  under `smooth_lag` it was the `L` the user chose.
- Shows up when: 120 rows on a unit clock, a session change at row 60 with
  `session_gap="reset"`, `smooth_span = 5`: observations 55..59 have no value anywhere in the
  output, for `kalman` and for `hmm`. With daily sessions of 6.5 hours and `smooth_span="30m"`
  that is the last 30 minutes of every day, 7.7% of the rows, with nothing in the output to say
  so. `tail.py`: after 80 rows `kalman`'s `smoothed_tail` returns stamps 75..79; the `hmm`
  spec's last stamp written is 74 of 79 and `smoothed_tail` answers that only a `kalman` spec
  keeps a smoother.
- Better answer: before a reset, close every open observation and write the values on the row
  that resets (the same rule `hmm` applies at a break, and the same list fields). Give `hmm` a
  tail read beside `kalman`'s. If a reset is meant to discard them, say so in the builders' text
  and in `docs/OUTPUTS.md`.
- Cost: one pass a reset; output gains values on reset rows, none moves. The tail read for `hmm`
  is a new frame shape (state probabilities in place of coefficients).
- On record: nothing found for resets. The `hmm` text covers breaks only.
- New or older: older in kind (`smooth_lag` loses its last `L` at a reset, and `hmm` had no tail
  read at `47f0246`), new in size and in that the number lost is no longer the user's.

<a id="ssp-04"></a>
### SSP-04: Under `embargo`, whether the row released exactly `D − E` after `p(n)` is in the value hangs on how `D − E` rounds in doubles, also on a temporal clock

- Severity: Low      Confidence: high
- Checked: run (`embargo_tie.py`), derived (`tie_count.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed on temporal clocks. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-04).
- Where: `crates/rheon-core/src/kalman/smooth/span.rs:242-250` and
  `crates/rheon-core/src/hmm.rs:2791-2797` (`span - delay`, both `f64`);
  `crates/rheon-polars/src/stream.rs:4031` (the embargo read as seconds) and `:4525-4527` (the
  close before a release); `crates/rheon-core/src/clock.rs:384-395` (`cmp_span_ns` compares two
  temporal stamps as integers only when it is handed the span's nanoseconds, which this caller
  does not).
- What the code does: before a released row `r` is learned, observation `n` closes if
  `stamp(r) − p(n) >= fl(D − E)`. When `fl(D − E)` rounds above the true difference, a release
  exactly `D − E` later does not close `n`, is learned, and `n` then closes on the same arriving
  row with that release inside its value. When it rounds below or is exact, the release is left
  out.
- First principles: the documented rule is "the rows known before `p(n) + D`", that is
  `stamp(r) + E < p(n) + D`. On a temporal clock all four are whole nanoseconds and the answer
  is exact in integers. The text says "the difference checked exactly", which holds without
  an embargo (`kal_break.py`: on a millisecond `Datetime` clock, spans of 100 to 3,900 ms, 7,020
  rows, every value is the observation exactly `D` earlier) and does not hold with one.
- Shows up when: stamps on a grid, with `D` and `E` not exact in binary. On a 100 ms `Datetime`
  grid, observation at row 20: `D`=1.1 s, `E`=0.2 s takes row 29 into the value where the rule
  gives 28; `D`=0.9 s, `E`=0.3 s takes row 26 where the rule gives 25; `D`=1.2 s, `E`=0.2 s and
  four other pairs follow the rule. By the same arithmetic, 189 of the 780 pairs with `D` up to
  4 s on that grid take the tie row, and 24,068 of 79,401 on a 1 ms grid. Spans in whole seconds
  or minutes are exact and unaffected. It is not look-ahead: the extra row's label was known at
  the carrier's own clock, and the filter's prediction on that row uses it too.
- Better answer: on a temporal clock compare in nanoseconds, `cmp_span_ns` with
  `span_ns − delay_ns`, as the window operators do. Decide the tie once and write it the same in
  both places: the builders say "known before", `docs/records/SPAN-INVENTORY.md` says "known by".
- Cost: two integers carried beside the two doubles; values move only on exact ties.
- On record: the two wordings above; no note of the rounding.
- New or older: new with `2a547b7`.

<a id="ssp-05"></a>
### SSP-05: The how-to's rule for choosing `D` holds at regular spacing only; on an irregular clock the filter's `q·g²` charge (TS-01) cuts the smoother's reach well below it

- Severity: Low (as text; the cause is TS-01, High in the earlier review)      Confidence: high
- Checked: run (`gap_lib.py`), reproduced (`gap_reach.py`, `reach_poisson.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-05).
- Where: `docs/how-to/choose-a-kalman-drift-speed.md:115` ("The correction a later row still
  brings shrinks about as `2 ** (-D / coef_half_life)`, so a span of a few half-lives keeps most
  of what a smoother can give", in the paragraph that begins "On an irregular clock");
  `crates/rheon-core/src/kalman.rs:890-898` (`gap_noise`, `d * d`).
- What the code does: the smoother is exact for the filter's model (see "found sound"), and the
  filter charges a gap `g` with `q g²`. The weight a later correction carries back across one
  step is `G = P / (P + q g²)`, so one gap much longer than the usual spacing multiplies
  everything after it by a small number.
- First principles: at regular spacing `G` per step is about `1 − (ln 2 / h)·g`, and over `D` of
  clock the product is `2^(−D/h)`: the rule is right there, at any spacing. With unequal gaps the
  charge is quadratic, so the product depends on the gaps' second moment, not on `D`. A random
  walk charged `q g` would give the rule on any clock.
- Shows up when: `gap_lib.py`, on the library, scalar slope at steady state, one gap `g` straight
  after observation `n`, 350 to 400 later rows inside the span. Smoothed variance over filtered
  variance at `n`, half-life 50: no gap 0.503, `g`=5: 0.574, `g`=12.5: 0.761, `g`=25: 0.907,
  `g`=50: 0.973. These are the numpy model's numbers to three places; under a walk charged `q g`
  the same gaps give 0.517, 0.540, 0.574, 0.629. One gap of half a half-life leaves the smoother
  9% of variance to remove where 43% is there to take. Over whole streams
  (`reach_poisson.py`), the weight of a correction one half-life later, which the rule puts at
  0.50: regular spacing 0.507, Poisson arrivals 0.39, a bursty clock (gaps of 0.1 nine times in
  ten, 9.1 otherwise) 0.15; at two half-lives 0.25, 0.147 and 0.023.
- Better answer: fix TS-01 and the rule becomes true on any clock. Until then the paragraph
  should say that the rule is for even spacing and that a gap inside the span cuts the reach,
  with one of the numbers above.
- Cost: a sentence. TS-01's own cost is in the earlier review.
- On record: TS-01 is open in the earlier review; the new paragraph is this change's.
- New or older: the charge is older; the sentence, and a feature whose purpose is irregular
  clocks, are new.

<a id="ssp-06"></a>
### SSP-06: The cap's pre-pass counts a chunk's rows as if all stayed open, so a whole-frame call runs twice under `smooth_span` however short the span

- Severity: Low      Confidence: high (the timing is one machine's)
- Checked: run (`prepass.py`), read
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. With the fix comes a new finding: [CLK-02](REVIEW-2026-12-11-UPDATE-2.md#clk-02). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-06).
- Where: `crates/rheon-polars/src/stream/state_cap.rs:427-446` (`could_pass_state_cap`:
  `held + row_bytes × (rows in the chunk + pending) > cap`), `bank/cap_prepass.rs:31-35`.
- What the code does: a group whose chunk "could" pass the cap is run first on a copy of its
  state. The test multiplies the bytes of one observation by the chunk's row count. At 3
  coefficients (345 bytes) and the default cap, any chunk of about 760 rows or more of one group
  is at risk, though a span of 10 clock units on a unit clock holds 11 observations, about 4 KB.
- First principles: the ring can never hold more than the largest number of the chunk's rows
  that fall inside one window of `D`, plus what is open already. That bound is one two-pointer
  pass over the chunk's stamps, and it is exact for the purpose.
- Shows up when: 40,000 rows, one group, `smooth_span = 10` (dev-wheel build, best of three):
  one call 0.349 s; calls of 2,000 rows 0.378 s; calls of 700 rows, below the test, 0.251 s;
  one call with `max_state_bytes` at 64 MiB 0.274 s. The pre-pass adds 27% to 39%. (The same
  frame takes 0.154 s under `smooth_lag = 9` and 0.046 s with no smoother.)
- Better answer: for a span smoother, bound the chunk's contribution by the stamps as above
  (under `embargo`, the rows it holds included).
- Cost: a pass over one column a chunk; no output or state moves.
- On record: the pre-pass is review 584's rule; nothing on the span's estimate.
- New or older: new for these two kinds with `2a547b7`.

<a id="ssp-07"></a>
### SSP-07: With `m` targets each closed observation is an inner list of `m·k` numbers, `(m−1)·k` of them null

- Severity: Low      Confidence: high
- Checked: run (`multi.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-07).
- Where: `crates/rheon-polars/src/stream/span_smooth.rs:64-80` (a row of `m * k` placeholders a
  value, the target's own `k` filled in; one element in every target's `smoothed_for_<t>`).
- What the code does: a row that closes one observation of each of `m` targets writes `m` inner
  lists of `m·k` numbers and `m` label lists of `m` elements.
- First principles: a closed value belongs to one target and has `k` numbers. Its target is one
  small integer. Padding grows the field as `m² k`.
- Shows up when: 11 coefficients a target, unit clock. 4 targets: 4 lists of 44, 1,468 bytes a
  row in `smoothed_coef` against 365 under `smooth_lag`. 8 targets: 8 lists of 88 (704 numbers,
  616 null), 5,785 bytes a row against 722. A million rows of 8 targets hold about 5.8 GB in
  that one field. Time a row is unchanged (76 against 71 microseconds, dev-wheel build).
- Better answer: one field a target (`smoothed_coef_<t>`, as the labels already are), or inner
  lists of `k` beside a list naming each value's target.
- Cost: an output-shape change to a field released in this same change, so it is cheapest now.
- On record: `docs/OUTPUTS.md:271` describes the padded layout (as "NaN in the other targets'
  places"; the frame holds nulls there).
- New or older: new with `2a547b7`.

<a id="ssp-08"></a>
### SSP-08: `D` is counted on the capped clock, which the text does not say; across a capped gap `kalman` keeps an observation open long past `D` of the clock column

- Severity: Low      Confidence: high
- Checked: run (`capclock.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-08).
- Where: `crates/rheon-core/src/kalman/smooth/span.rs:227-237` and
  `crates/rheon-core/src/hmm.rs:2730-2766` (the row's place steps by the model's `d_clock`, the
  step after `gap_cap` and `session_gap`); `python/rheon/_spec_kalman.py:220-237` ("the first row
  of weight above 0 whose clock is at least `D` past `p(n)`").
- What the code does: spans are measured in the clock the model ages by, where a gap counts at
  most `gap_cap` and a session change counts `session_gap`. `embargo` is measured on the elapsed
  clock.
- First principles: both readings are defensible (a span in trading time is useful), and the
  library's glossary defines a row's age this way. But the labels are the column's stamps, and a
  reader checking "carrier minus `smoothed_for` is about `D`" will not find it. The two kinds
  also differ at the same gap: `hmm` closes everything at a capped gap, `kalman` carries on.
- Shows up when: unit clock, a gap of 1000 after clock 49, `smooth_span = 50`. With
  `gap_cap = 1e9` both kinds write clock 49's value on the first row after the gap. With
  `gap_cap = 10`, `kalman` writes it on row 90, at clock 1089, 1,040 later on the column, having
  smoothed it with 40 rows from the far side of the gap; with a session change and
  `session_gap = 5`, on row 95. `hmm` writes it on the first row after the break in both cases.
- Better answer: one sentence in each builder and in `docs/OUTPUTS.md`: `D` counts the model's
  clock, each step at most `gap_cap`; and for `kalman`, that a capped gap does not close a span.
- Cost: text.
- On record: the glossary's "age"; nothing in the span's own text.
- New or older: new text with `2a547b7`.

<a id="ssp-09"></a>
### SSP-09: Small mismatches between the text and the behaviour

- Severity: Low      Confidence: high
- Checked: run (`bounds.py`, `rowclock.py`, `tail_consistency.py`, `multi.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#ssp-09).
- Where and what:
  1. `python/rheon/_spec_kalman.py:252-259` says `max_state_bytes` is "Only with `smooth_lag`",
     and the refusal at `crates/rheon-polars/src/spec/smooth.rs:215-217` says "`max_state_bytes`
     is set, but `smooth_lag` is not ... Set `smooth_lag`". `smooth_span` takes it, and is the
     setting it matters most for.
  2. "On a row clock `smooth_span = D` gives the values of `smooth_lag = D - 1`, each one row
     later" (`_spec_kalman.py:234-235`) holds, to the bit, where every row of positive weight
     observes the target. With null targets it does not: `smooth_lag` counts observations and
     the row clock counts rows. With 10% null targets, 54 of 438 common values differ at `D`=2
     and 396 of 400 at `D`=40. The sentence needs that condition.
  3. A span below the clock's resolution is accepted: `smooth_span="1ns"` on a microsecond
     `Datetime` clock, and `5e-324` on a float clock, both act as "the next row with a later
     stamp", where `gap_cap="1ns"` on the same clock is refused with the reason. On the row clock
     a fractional span is accepted and acts as its ceiling (2.5 as 3).
  4. The `D <= E` refusal prints the span of a temporal clock as a bare number beside the
     embargo's duration: "smooth_span = 2 is no longer than embargo = 2000ms".
  5. Older, met while testing: `ModelBank.smoothed_tail` gives `smoothed_se_coef` as 0.0 for an
     observation that `min_weight` withheld, where the coefficients are null and the stream's
     own field is null (`crates/rheon-polars/src/bank/smoothed.rs:70`, `v.max(0.0).sqrt()` turns
     the placeholder into 0). The line is the same at `47f0246`.
- Better answer: correct each sentence; refuse or document item 3; in item 5 keep the null.
- Cost: text, and one line for item 5.
- On record: nothing found.
- New or older: 1 to 4 new with `2a547b7`; 5 older.

<a id="bears-ssp"></a>
### Earlier findings this change bears on (SSP)

- **[TS-01](REVIEW-2026-12-11.md#ts-01)** (`kalman`'s drift charged as `q·D²`): stands, wider in reach. `gap_noise`
  (`crates/rheon-core/src/kalman.rs:890-898`) is unchanged. The earlier script
  `ts01_gap_info.py` gives the same table under both builds, line for line (half-life 50, one
  gap of 25: information kept 0.1043 where an exponentially weighted fit keeps 0.7071, both
  builds). The smoother takes its gains from the filter's own prior, so it is consistent with
  the charge and inherits it: [SSP-05](#ssp-05) gives the size on the built library. The feature exists for
  irregular clocks, which is where [TS-01](REVIEW-2026-12-11.md#ts-01) bites.
- **[RUN-10](REVIEW-2026-12-11.md#run-10)** (a run of null targets is charged as one uncapped gap): stands. `earlier.py`, both
  builds: after 25 null rows `kalman` keeps 0.094 of its information where `rls` keeps 0.697;
  after 50, 0.029 against 0.493. Under `smooth_span` a run of null targets therefore also cuts
  the smoother's reach across it, as one gap of that length does.
- **[TS-03](REVIEW-2026-12-11.md#ts-03)** (the smoother walks all `L` slots on every observation): stands, changed in size
  (worse). The rows form's pass moved to `crates/rheon-core/src/kalman/smooth.rs:1029-1037`
  (`pass_one` at `:775`, `pass` at `:813`) and gained only the guard `s.span.is_none()`.
  `earlier.py`, microseconds a row at 11 coefficients with standard errors, lags none, 5, 20,
  100, 400: at `47f0246` 4.0, 32, 71, 171, 737; at `52bab89` 1.0, 19, 50, 188, 649 (dev-wheel
  builds, one run each; the same growth). The span form adds a second pass of the same kind
  whose length the data decides: [SSP-02](#ssp-02).
- **[TS-04](REVIEW-2026-12-11.md#ts-04)** (`kalman`'s horizon forecasts copy `P` a horizon): stands. `kalman/horizons.rs` is
  unchanged between the two commits (read; `git diff --stat` is empty for it).
- **[TS-02](REVIEW-2026-12-11.md#ts-02)** (`ar` and `vector_ar` choose the order by the large-sample AIC): stands. No file of
  either kind changed (read).
- **[TS-05](REVIEW-2026-12-11.md#ts-05)** (`holt.rs`'s header): stands. `holt.rs` is unchanged (read).
- **[GAP2-05](REVIEW-2026-12-11.md#gap2-05)**, the `kalman` case (`revert_half_life` near zero gives nulls with no word): stands.
  `earlier.py`, both builds: `revert_half_life = 0.001` gives 600 null predictions of 600, 596
  of them with a null `withheld_reason`; 0.02 and 1.0 give 4 and 0.
- **[REG-01](REVIEW-2026-12-11.md#reg-01) to [REG-06](REVIEW-2026-12-11.md#reg-06)**: cited code not touched. They cite `bocpd`, the drift detectors,
  `corrchange` and `gmm`; of the regime kinds only `hmm.rs`, `hmm/options.rs` and
  `hmm/smooth.rs` changed, and none of the six cites them (read).

No earlier finding is fixed or partly fixed by these commits.

<a id="area-mem"></a>
## Bank memory, the build and test cycle, budgets and CI (MEM)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-bank-memory/`.*

Measured on the two dev-wheel builds (old = `47f0246`, new = `52bab89`), Linux x86-64, 4 shared
cores with a load average of 15 to 24 throughout (other work on the machine). Memory figures are
the process's resident memory as the kernel reports it; the same run repeated lands within a few
per cent, and two ways of feeding the same groups differ by up to 25%. Times are CPU
time; a difference under about 5% could not be resolved here and is said so where it matters.
Scripts are named relative to this area's scratch folder.

<a id="mem-01"></a>
### MEM-01: The byte count that `max_total_bytes` enforces is a fifth to a twenty-seventh of what a small group holds; the docstring says the heap is 1.1 to 2.2 times the count

- Severity: Medium      Confidence: high
- Checked: run, both builds (`cap_vs_rss.py`, `mem_groups.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-01).
- Where: `crates/rheon-polars/src/bank/total.rs:66-76` (`fresh_group_bytes`: the compact encoding
  of a fresh group plus its settings-sized parts); `python/rheon/polars/_bank.py:485-490` ("the
  live heap ... 1.1 to 2.2 times it (measured on arm64 at each kind's fullest state)");
  `docs/how-to/bound-memory.md:141-142, 153, 219`; `CHANGELOG.md:455` (this change's own figure,
  6,477 bytes of live heap a group).
- What the code does: a group is counted at the bytes of its numbers as the compact encoding
  writes them: 1,326 bytes for a grouped `ewridge` with 5 features, 249 for a `seqtest`. What a
  group holds beyond its numbers (the stream's own 2,368 bytes inline, the map slot, some 59
  separate allocations and their rounding) is not counted.
- First principles: a cap is useful to the degree that the thing it counts tracks the thing the
  user is bounding, which is memory. The docstring gives the ratio so that a user can convert,
  and that ratio was measured on four kinds whose state grows with their rows, at their fullest.
  For those, the numbers dominate. For a small fixed-size group the fixed part dominates: it is a
  constant of about 6 to 8 KB a group in the new build (11.5 to 14 KB in the old), whatever
  the model, plus about 3 KB for each further instance of a grid. The count has no
  term for it. Many small groups is exactly the case the bank-wide bound exists for
  (`bound-memory.md:153`, "Fixed state across many groups").
- Shows up when: a grouped spec with small state and many groups. `cap_vs_rss.py`, 20 rows a
  group, groups added until the bank refuses:

  | spec, cap | build | groups taken | counted | resident gained | resident / counted |
  |---|---|---|---|---|---|
  | `ewridge` 5 features, 32 MiB | old | 25,000 | 31.6 MiB | 313 MiB | 9.9 |
  | `ewridge` 5 features, 32 MiB | new | 25,000 | 31.6 MiB | 173 MiB | 5.5 |
  | `seqtest`, 8 MiB | old | 30,000 | 7.1 MiB | 337 MiB | 47 |
  | `seqtest`, 8 MiB | new | 30,000 | 7.1 MiB | 193 MiB | 27 |

  `mem_groups.py` at 100,000 groups gives 7,913 bytes resident a group against 1,326 counted
  (6.0 times); a grid of four half-lives 19,441 against 4,446 (4.4 times). The change's own
  measurement agrees: 6,477 bytes of live heap against 1,326 counted is 4.9 times, outside the
  documented 1.1 to 2.2. At the default (a notice at 512 MiB and at 1 GiB, no refusal) the first
  notice comes at about 405,000 small `ewridge` groups holding about 3 GiB, or 2.2 million
  `seqtest` groups holding about 13 GiB.
- Better answer: add the fixed cost to a group's count. It is known per spec at construction:
  `size_of::<Stream>()` with the map's slack (the footprint test's comment gives about 1.15), plus
  a measured constant for each instance's allocations; the new `group_footprint` test already
  measures the whole (live heap a group) and can hold the count to it within a stated factor,
  for example "counted is at least half of live heap at 10,000 small groups". Short of that,
  correct the docstring and `bound-memory.md` to say the ratio is 5 to 30 for small fixed-size
  groups and give the constant.
- Cost: no state byte and no output moves. The count of every bank rises, so an explicit
  `max_total_bytes` that passes today may refuse, and the default notices come sooner; that is the
  point, and it is the same kind of change PLAN 624 made (a CHANGELOG entry under Changed).
- On record: PLAN 624 (done 2026-12-06) treated a count 40 to 730 times under the saved size as a
  correctness defect for the kinds that grow, decided that the cap counts the numbers' bytes, and
  wrote the 1.1 to 2.2 figure into the docs. This finding does not reopen that decision; it shows
  the documented ratio is wrong by a factor of 2.5 to 12 in the many-small-groups regime, with
  the project's own new measurement as evidence.
- New or older: older. The gap was 9.9 and 47 times at `47f0246`; this change narrowed it to 5.5
  and 27 by removing memory, and supplied the measurement that contradicts the docstring.

<a id="mem-02"></a>
### MEM-02: A budget raise re-bases the budget to the measured count, so drift that rode inside the tolerance is forgiven with it; seven budgets were raised to the count before a fix made in the same commit

- Severity: Medium      Confidence: medium (the ledger and the checker are read; CI's counts after
  the fix are not available here)
- Checked: read and derived (`budgets.toml` at both commits compared number by number)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-02).
- Where: `budgets.toml:4-6` (the stated purpose), `:16-19` (the tighten rule), the `[[raised]]`
  entries at `:4273-4345`; `scripts/budgets.py:343-344` (a raise is checked for `to > from`, an
  entry and a CHANGELOG quote; nothing bounds `to`).
- What the code does: ten instruction budgets rose in these commits, one resident-memory budget
  fell, none was deleted, and 114 budgets are new (a `known_clock` output column for every
  memory case, `[memory.sarima]`, Windows resident memory). Every rise has its entry and its
  CHANGELOG quote, so the rule as written is kept.

  | budget | from | to | rise | drift already inside the old budget's tolerance | traced to this change |
  |---|---|---|---|---|---|
  | `ewridge_k5` | 2,497,431 | 2,618,810 | +4.86% | +1.80% | +3.0% |
  | `ewridge_k20` | 6,214,194 | 6,342,714 | +2.07% | +0.74% | +1.3% |
  | `ewridge_gram_t10` | 14,338,105 | 14,978,025 | +4.46% | +0.15% | +4.3% |
  | `bank_ewridge_k5` | 5,851,604 | 5,977,648 | +2.15% | 0 | +2.15% |
  | `hoeffding_tree_classifier` | 7,990,358 | 8,648,672 | +8.24% | 0 | +8.2% (two changes of the leaf's prediction) |
  | `marginal` | 855,026 | 893,026 | +4.44% | +1.87% | +2.5% |
  | `marginal_bins_huber` | 3,693,873 | 3,814,873 | +3.28% | +1.62% | +1.6% |
  | `bank_ewridge_k5_groups` | 17,452,414 | 17,865,602 | +2.37% | +0.91% | +1.4% |
  | `bank_seqtest_groups` | 11,748,858 | 12,065,984 | +2.70% | +1.00% | +1.7% |
  | `bank_seqtest` | 2,366,033 | 2,373,059 | +0.30% | (+1.7%, left out of the raise) | +0.30% |

  The third column is the entries' own figures ("already +1.80% over the budget", "within its
  tolerance"). Nine entries raise "to the count at" a commit; the last, written one push later,
  raises "by this push's own move only" and says the earlier +1.7% is "not raised".
- First principles: the file's header gives the reason for a fixed budget: "small regressions add
  up against one number instead of each passing against the last". With tolerance `t`, drift
  `d < t` and a traced cost `c`, raising to the measured count sets the new budget at
  `B(1 + d + c)`: the untraced `d` has passed "against the last" after all, and the next `t` of
  drift is free again. Raising by the traced move sets it at `B(1 + c)`, and the measurement
  stays `d` over it, so the sum still presses on one number. The two conventions differ by
  exactly the drift the mechanism was built to catch.
- Shows up when: (a) six of the nine entries forgive 0.74% to 1.87% of untraced drift (third
  column). (b) The seven entries of e9551a3 say "Raised to the count at 47f024631; the fix's
  count tightens it on the next run", and the same commit contains the fix. Two CI rounds with
  the fix followed (1d2a5b2 and 2b3c8ec both edit this file) and none of the seven moved, so
  either the fix gained less on x86 than the 2% that forces a tightening or the tightening was
  not applied; both ways the budgets keep the count from before the fix. For `marginal` the entry's own arm64 figures put the fix at -2.2%
  (873,475 to 854,477): headroom of about two tolerances instead of one. (c) The sum: `ewridge_k5`
  stood at 2,223,991 on 2026-12-03, the day after the 2.1.0 release, and at 2,618,810 on
  2026-12-11, +17.8% in
  three raises of +7.4%, +4.6% and +4.9%, each defended, each under the 10% a release signs off.
- Better answer: one convention, the stricter one the newest entry already uses: a raise is the
  traced move and no more, `to <= from * (1 + traced)`, with the traced share a field of the
  entry that `budgets.py raises` reads. Where a fix ships in the same change, raise to the count
  after it. Let `raises` also print each case's product of raises since the last release beside
  `drift_signoff`, so the sum is seen before the release rather than at it.
- Cost: none at run time. Some budgets would sit nearer their limit and fail sooner, which is the
  design.
- On record: each raise is recorded with its reason and accepted by the owner; this finding
  reopens none of them. The rule that a raise needs an entry is on record; how far a raise may go
  is not. The release sign-off at 10% drift (`budgets.toml:25-29`) is the existing backstop and
  will fire for `ewridge_k5`.
- New or older: the practice is older (the 2026-12-03 and 2026-12-10 raises); the nine entries
  and the pre-fix counts are these commits'.

<a id="mem-03"></a>
### MEM-03: The scaling check's floor makes its docstring's claim false: a purely quadratic cost passes from a fixed cost of 119 units, and a quadratic term passes until it is 62% of the largest run

- Severity: Low      Confidence: high
- Checked: derived, and reproduced (`scaling_sim.py`); the project's own test run on the new
  build shows the floor binding (`tests/test_scaling.py`, 16 passed, load 17 to 24)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#mem-03).
- Where: `tests/test_scaling.py:211-246` (`_hold_linear`), `:220-221` ("`F + c n ** 2` reads 16,
  up to an `F` of several hundred `c`"), `:208` (`INCREMENT_FLOOR = 0.25`), `:343-356` (the
  self-tests, fixed cost 0, 5 and 50 only).
- What the code does: with least times `t1, t2, t3` at 1, 4 and 16 units it passes when
  `(t3 - t2) / max(t2 - t1, 0.25 t1) <= 8`.
- First principles: for a cost `F + c n + q n^2`, `t2 - t1 = 3c + 15q` and `t3 - t2 = 12c + 240q`.
  Without the floor the check passes when `q <= c/10`: the quadratic term is then `25.6c` of a
  largest run of `41.6c`, 62%. With `c = 0` the floor binds once `15q < 0.25 (F + q)`, that is
  `F > 59q`, and the ratio becomes `960q / (F + q)`, which is at most 8 from `F >= 119q`. So
  "several hundred" is 119, and from `F = 59` the reading is already under 16. The floor also
  binds for a linear cost from `F > 11c`: the project's own self-test at a fixed cost of 50 reads
  0.94, not 4 (`12 / (0.25 * 51)`), so in that regime the check compares the last increment with
  twice the smallest run, not with the first increment.
- Shows up when: a case whose fixed cost a call is large against a spec's cost. `scaling_sim.py`,
  exact: `F = 100, q = 1` reads 9.5 (fails), `F = 120` reads 7.93 (passes), `F = 300` reads 3.19
  (passes); `F = 200, c = 1, q = 0.5` reads 2.62 (passes) though the quadratic term is 37% of the
  largest run. The real cases read 2.6 to 6.9 in five runs here, near the linear 4, so they are
  in the regime where the check works; the gap is in what the docstring and the self-tests
  promise.
- Better answer: correct the docstring to the two thresholds above; add self-tests at a fixed
  cost of 120 and 300 that state the expected pass (or, better, take the fixed cost out: fit
  `F, c, q` from the three least times, three equations in three unknowns, and bound
  `q * 256 / t3`, which has no blind regime).
- Cost: test code only.
- On record: the comment at `:204-207` states correctly that a quadratic reads 16 at a fixed cost
  of 0, 5 or 50; the docstring's wider claim has no test.
- New or older: older (the floor and the docstring were at `47f0246`), in the function b304e0d
  edits.

<a id="bears-mem"></a>
### Earlier findings this change bears on (MEM)

- [BANK-01](REVIEW-2026-12-11.md#bank-01): cited code moved only. `bank.rs:1079-1081` (was `:1064-1079`), `pool.rs` and
  `spec/kind.rs` unchanged. Read; its script is a re-implementation that does not depend on the
  build.
- [BANK-02](REVIEW-2026-12-11.md#bank-02): stands. `python/rheon/gram.py`, `gramfit.rs`, `gramfit/merge.rs` have no diff. Read.
- [BANK-03](REVIEW-2026-12-11.md#bank-03): stands. `runner.rs`, the default chunk and its how-to have no diff. Read (the run is
  1.4 to 2.9 GB and was not repeated on a shared machine).
- [BANK-04](REVIEW-2026-12-11.md#bank-04): stands. `fill_defaults` moved to `spec.rs:3214`; nothing in it changed.
  `bank04_defaults.py` and `bank04b.py` under both builds: identical output, line for line (a
  written-out `average_eta=1.0`, `ridge_scale='sum'` and `rls delta=1e-06` are still refused at
  load; the others load).
- [BANK-05](REVIEW-2026-12-11.md#bank-05): cited code moved only: `bank.rs:236` (`fnv1a`), `:263` (`session_hash`) at the same
  lines; `bank/groups.rs` has no diff. Read.
- [PERF-01](REVIEW-2026-12-11.md#perf-01): stands. `DEFAULT_SOLVE_SHARE` moved to `lib.rs:1353`, its use to `ewridge.rs:6123`.
  `perf01_cpu.py` under both builds, CPU time: the solve's share of a default row at half-life
  100 is 0.43 / 0.61 / 0.75 (old) and 0.33 / 0.57 (new, the run stopped at its time limit after
  k = 20) for 5 / 20 / 50 features; same picture within this machine's noise.
- [PERF-02](REVIEW-2026-12-11.md#perf-02), [PERF-03](REVIEW-2026-12-11.md#perf-03), [PERF-04](REVIEW-2026-12-11.md#perf-04): cited code moved only. `gaps.rs`, `ewcov.rs`, `ewcov/held.rs`,
  `clock.rs` have no diff; `self.acc.learn` is at `ewridge.rs:6079`. Read.
- [PERF-05](REVIEW-2026-12-11.md#perf-05): stands, with a new example. No `[instructions.*]` case was added (nothing under
  `crates/rheon-bench/src` changed), so the paths it lists are still unbudgeted; the 114 new
  budgets are memory of one new output column, `sarima`'s memory and Windows resident memory.
  Its second half now has a case in the other direction: this change raised
  `bank_ewridge_k5_groups` by 2.37% for 230 more instructions a run, while the same workload
  (1,000 groups, one row each, one thread) takes less CPU time in the new build: least of 200
  chunks in four processes each, in turn, old 2.99, 3.01, 3.05, 3.08 and new 2.83, 2.84, 2.85,
  2.85 microseconds a row (`time_ab.sh`). The instruction count moved against the time.
- [PERF-06](REVIEW-2026-12-11.md#perf-06): stands. No code change; the CI workflow now sizes around it (two pytest processes on
  Windows "for the reason the Rust part runs two test threads there": each multiplying thread
  keeps a buffer of twice the L3 cache and Windows commits it).
- [RUN-06](REVIEW-2026-12-11.md#run-06): stands. No file under `garch` changed. `vol02_garch_start.py` with 100 series of 4,096
  rows under both builds: the same counts (2 of 100 started with `t`, 0 of 100 normal) and
  similar times (10.1 and 11.7 s CPU for `t`, 10.2 and 10.5 s normal); these two runs do not
  measure the finding's twentyfold ratio, which came from a different harness.
- [EWR-01](REVIEW-2026-12-11.md#ewr-01): stands. The gate's fold is now reached through `if read && identify_limit.is_some()`
  (`ewridge.rs:5597`) and `fold_row_gate` is `#[inline(never)]` (`ewridge/identify.rs`); the
  arithmetic is unchanged. `ewr01_gate.py` under both builds: identical output, line for line
  (with 10 features the first row is served at 13 rows learned, as before).
- [EWR-02](REVIEW-2026-12-11.md#ewr-02), [EWR-03](REVIEW-2026-12-11.md#ewr-03), [EWR-05](REVIEW-2026-12-11.md#ewr-05): cited code moved only; the `ewridge.rs` changes are the boxed ring, the
  shared configuration and the out-of-line reads. Read.
- [EWR-04](REVIEW-2026-12-11.md#ewr-04): stands. `ewr04_weights.py` under both builds: identical output (weights of 1e-3: none
  of 20,000 rows served; 1e-2: first served after 2,073).
- [CEN-04](REVIEW-2026-12-11.md#cen-04): stands. `cen04_inf.py` under both builds: every accuracy column identical; times differ
  with the load only.
- [TIME-01](REVIEW-2026-12-11.md#time-01): stands; cited code moved only. The window ring is boxed
  (`ewridge/settle.rs:138`, `win: Some(Box::new(Windowed { .. }))`), eviction by subtraction is
  unchanged. `time01_window.py` under both builds: identical numbers (relative error 4.9e-12 at a
  million rows; state 4,405 bytes at 100 window rows, one feature).
- [TREE-03](REVIEW-2026-12-11.md#tree-03): stands. `tree03_radius.py` under both builds: identical output (3 leaves and error
  0.643 at feature unit 1e-4 against 41 leaves and 0.125 at unit 1). The regression tree's change
  is the read path only (`hoeffding_tree_regressor.rs:1060-1112`).
- [TREE-05](REVIEW-2026-12-11.md#tree-05): stands. `hoeffding_tree_classifier.rs` has no diff. Read.
- [TREE-07](REVIEW-2026-12-11.md#tree-07): cited code moved only. Grace-period logic unchanged in all three files. Read.
- [GAP-01](REVIEW-2026-12-11.md#gap-01): stands. `stream/label_delay.rs` and `stream/drain.rs` change names and types only (the
  shared settings behind one pointer, the boxed clock states, the lent scratch); the prior's path
  (`bank/prior.rs`) has no diff. `gap01_check.py` under both builds: case A perturbs 102 cells
  of 8 rows in both; B, C, D perturb 0 in both. `causal_prior3b.py`: 135 leaked cells in both.
- [GAP-02](REVIEW-2026-12-11.md#gap-02): stands. `prior_gap.py` under both builds: identical (the library's prediction equals
  the undecayed-weight one at the 5,002-step gap, -0.750931).
- [GAP-03](REVIEW-2026-12-11.md#gap-03): stands. `causal_prior2.py` and `causal_prior4.py` under both builds: identical (3
  leaked cells under the child's own row clock; the leak with parent `session_gap=50`, child 1).

<a id="area-inv"></a>
## Invariants and "nothing else moved", tested by run (INV)

*Reviewed at `52bab89` with the builds of both commits at hand. Every "run" in this section is the library itself, through the public Python API, and "both builds" means the build at `47f0246` and the build at `52bab89`. Working files: `scratch/upd-invariants/`.*

This part of the update reads no code for its own sake. It runs the build at `47f0246` ("old") and
the build at `52bab89` ("new") side by side on the same data and compares every output field bit
for bit, then holds the new build to the repository's hard rules on the options the 29 commits
added. Both builds are the `dev-wheel` profile on 4 shared cores. Every script named below is in
the scratch folder `scratch/upd-invariants/`; outputs of the runs are under its `out/`.

This area's four parts (the old build against the new, the hard rules at the new build, saved state across the two builds, and memory and speed) are in the [runs record](REVIEW-2026-12-11-RUNS.md#upd-invariants). Its three findings follow; two of them are counted under another area's entry for the same defect.

<a id="inv-01"></a>
### INV-01: A state saved before the update by a clocked spec with an `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused as "damaged", and no spec given at the load takes it

- Severity: High      Confidence: high for a state written at `47f0246`; medium that a release's
  file behaves the same (same schema number, not run)
- Checked: run, both builds (`crossload.py old new`, `c_refused.py`, `c_old_clocked.py`,
  `c_old_clocked2.py`). The same defect is filed from the code as HSP-01 and FAC-03; this entry
  is the run's count of it.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed for the states it named (those of `47f0246`); the same refusal now meets the states of `52bab89` and `2e11f39`. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#inv-01).
- **Counted under [HSP-01](#hsp-01):** the same defect, met by this area's reviewer by run. It is kept here as filed, with its count of the states refused, and is not counted again in the tables.
- Where: `crates/rheon-polars/src/checks.rs:543-616` (`fits`: under `specification_clock()`,
  `breaks_clock()` and the sandwich's `clock_fits` a restored slot must already hold the clock
  form), `crates/rheon-polars/src/stream.rs:1996-2011` (the message),
  `crates/rheon-polars/src/bank.rs:5375` with `checks.rs:356` (the one restart rule, for the
  factor under a schema below 74, reached only by a state that passed `fits`).
- What the code does: the update makes `horizon_span` default to `embargo` on a clock. A spec
  dictionary saved before it has no `horizon_span`, so at the load it takes the default, and
  the loader expects each breaks, specification and sandwich slot to hold a clock ring. An
  earlier state holds none, and is told "it is damaged, since its residual diagnostics ... are
  shaped for other features, lags or levels. Load an undamaged copy of the state file, or
  rebuild it from its input."
- First principles: the file is whole and its checksum passes; what changed is the reading of
  the spec it was saved with. The repository's own policy is that a state a release wrote loads
  in every later build and goes on, with each change of definition recorded as an exception
  that says what restarts. The message sends the user to look for corruption that is not there.
- Shows up when: of 947 old-build states offered, 138 are refused this way: every one of the
  clocked specs with an `embargo`, no `horizon_rows` and one of the three diagnostics, on
  18 of the matrix's 19 model variants (`ewridge` and its grid, window and standardized forms,
  `rls`, `kalman`, `quantile`, `expectile`, `lasso`, `huber`, `sgd`, `ftrl`, `glm`, `holt`,
  `pa`, `krls`), 69 grouped and 69 not (`c_refused_models.py`). Smallest case: `ewridge`, two
  features, `half_life=100`, `clock`, `gap_cap=5`, `embargo=2.5`, `emit_specification=True`,
  300 rows, saved by the old build (`c_old_clocked.py`). Each of the three diagnostics alone is
  enough. The same spec with
  `emit_calibration` only, with `horizon_rows`, with `label_clock` and no `embargo`, or with
  `robust_se_lags` given, loads and continues. No way round it at the load: with today's spec
  the same message; with `horizon_span=0`, which is the old reading, or `horizon_span=2.5`, or
  `robust_se_span`, "its specs do not match the bank's specs ... differs at horizon_span:
  nothing in the file". Eight more states, with `emit_arch_lm` or `emit_white` under a clocked
  `embargo`, are refused by the new spec rule, whose text says to "give `horizon_span=0`"; a
  load with that spec is refused as a mismatch too.
- Better answer: on a file below schema 74 whose spec has a clocked `embargo` and no
  `horizon_span`, either keep the old reading (load as `horizon_span=0` and say so once), or
  start the clock rings empty at the load as the factor is restarted under `horizon_rows`, and
  record it as an exception with what moves. Whichever is chosen, let a load accept
  `horizon_span` from the given spec when the file has none, so the user can choose, and never
  call such a file damaged.
- Cost: a branch in the loader and one more kept-state test; no output of a fresh stream moves.
- On record: the changelog's breaks entry says "a saved state (every release's with
  `emit_breaks`, 2.1.0's included) loads"; the `horizon_span` entry says nothing about earlier
  states; the state record's sixty-third exception covers a clock-form state "at 73" that
  already holds the ring, and notes that no released file has `emit_breaks` under a
  horizon. It does not cover `emit_specification` or `emit_robust_se`, and a clocked `embargo`
  with those was not "under a horizon" when it was saved.
- New or older: new. The old build loads its own states of these specs and continues to the
  bit (905 of 905 in the same harness).

<a id="inv-02"></a>
### INV-02: The new ring warning prints one ring's bytes as "past half of `max_state_bytes`", and the refusal names a default of 262143

- Severity: Low      Confidence: high on the text; medium on the cause (not traced)
- Checked: run, both builds (`a_cap.py`, `a_cap2.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#inv-02).
- Where: `crates/rheon-polars/src/stream/state_cap.rs:329-339` (the notice),
  `crates/rheon-polars/src/bank/refusals.rs:258-266` (the refusal's words).
- What the code does: on a unit clock, `ewridge` with two features under `embargo=400` and the
  four diagnostics, the new build warns "the diagnostics' clock rings hold 43696 bytes, past
  half of max_state_bytes (262144)" (and once more with 43,744). With calibration and breaks
  under `embargo=600` it says 65,592 bytes; with breaks alone under `embargo=1600`, 131,112.
  The three figures are close to 131,072 divided by 3, 2 and 1, so the number printed reads as
  one ring's bytes against a threshold that is on the rings' sum. At `embargo=800` the refusal
  reads "would take its state to 262176 bytes, above the default max_state_bytes of 262143,
  which a spec gets when it sets none": the default is 262,144, as the warning itself prints (three shares of 87,381 sum to 262,143, which may be where the
  figure comes from).
- First principles: a warning that asks the user to raise a cap must state numbers the user can
  check against it. 43,696 is a sixth of 262,144, not past half.
- Shows up when: two or more clock rings share the cap (any two of calibration, breaks,
  specification, robust standard errors under a clocked `embargo`).
- Better answer: print the rings' summed bytes in the notice, and the cap the user set or the
  documented default in the refusal.
- Cost: two format arguments. No output or state moves.
- On record: the changelog says the rings are "held to `max_state_bytes` beside the
  calibration's (warning past half, refusing the chunk at it)". The old build's calibration
  notice, with one ring, printed 131,104 against 262,144 and was right.
- New or older: new.

<a id="inv-03"></a>
### INV-03: Under `hmm` with `smooth_span` and a weight column, a row of weight 0 that follows a gap past `gap_cap` carries the pending smoothed values, and the next row of weight above 0 carries them again

- Severity: Medium      Confidence: high
- Checked: run (`b_once5.py`, 60 rows; `b_once3.py`, `b_once4.py`, `b_once6.py` on 1,500 rows).
  The same defect is filed from the code as SSP-01, which gives the mechanism; this entry is
  the independent reproduction.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed (counted under [SSP-01](#ssp-01)). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#inv-03).
- **Counted under [SSP-01](#ssp-01):** the same defect, met by this area's reviewer by run. It is kept here as filed and is not counted again in the tables.
- Where: `crates/rheon-polars/src/stream/span_smooth.rs:41-47` (the one place closed values are
  put on a row) and `crates/rheon-core/src/hmm.rs:2799` (`take_span_smoothed`); the path that
  scores the weight-0 row is cited in SSP-01.
- What the code does: unit clock, 60 rows, `hmm` with one feature, `gap_cap=5`,
  `smooth_span=4`, `warm_rows=10`, row 40 of weight 0 arriving 6 after row 39. Row 40 reads
  `smoothed_for = [37, 38, 39, 40]` and row 41, the next of weight 1, reads the same four
  again: 49 values written for 45 rows. With the gap at 4.5, or with `gap_cap=1000`, row 40
  carries nothing and 45 values are written. `kalman` on the same frame writes each value once
  in all four settings.
- First principles: the entry's contract is "written once, on the first row of weight above 0".
  A reader who gathers the lists to rebuild the smoothed series counts those rows twice, and a
  row of weight 0 shows values, which no other field of the smoother does.
- Shows up when: a weight column with zeros and gaps past `gap_cap`. On the 1,500-row frame
  (15% rows of weight 0, 25 clock gaps past the cap): ungrouped, 4 rows of weight 0 carry 16 of
  1,225 values; with three groups, each of which sees 83 to 103 gaps past the cap on its own
  rows, 47 rows of weight 0 carry 98 of 1,184 values (8%), and 86 stamps are written more often
  than they have rows, some on two rows of weight 0 before the row that should carry them.
  The rows of weight above 0 carry exactly what they carry with the zero-weight rows removed,
  so the rule on rows of weight 0 holds on them, and chunking and save-and-load leave the
  duplicates in the same places.
- Better answer: a row of weight 0 takes no closed value, as under `kalman`.
- Cost: none in state; the output of such rows loses the duplicated lists.
- On record: changelog, `smooth_span` entry: "written once, on the first row of weight above 0
  at least `D` past `p(n)`".
- New or older: new (`smooth_span` is new in these commits).

<a id="bears-inv"></a>
### Earlier findings this change bears on (INV)

No earlier finding was assigned to this part. Three results of the first review's own runs
were repeated as the harness's baseline under the old build and again under the new one, with
the same outcome:

- Chunk invariance at `47f0246` (chunks of 257 against 7): 905 cases, 2,172,000 rows, 13,863
  fields, end states byte-identical. Stands as verified; the new build adds no exception.
- Resume from a mid-stream state within one build: old 905 of 905 bit for bit, new 999 of 999.
- Rows of weight 0: old 207 specs, new 209 plus the 52 new-option specs, no difference.
