<!-- kind: record -->
# Extension of the 2026-12-11 Review to the Newest Commit (2026-12-12)

*Scope:* The 26 commits `main` gained after the commit that the review's update read and ran, from `52bab89` to `2e11f39` (2026-12-12), taken as one combined change. The same two questions as the update were put to it. What does it do to each of the 145 items on file, which are the review's 99 findings and 10 run items in [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md) and the 36 filed by the update in [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md)? And does the new code itself hold up when read and run? This record holds both answers: 42 new findings in seven areas, and a line for each of the 145 at `2e11f39` from a run or from reading. It replaces the reading-only pass over these commits in the update's record. No code was changed. On 2026-12-13 the review was updated again, for the 159 commits after `2e11f39`, to `2e0494b`: every finding below has a line that says how it stands there, and [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md) has the entry behind each line.

*Status:* As the reviewers wrote it on 2026-12-12. A line "At `2e0494b`" was added under each finding on 2026-12-13, with a column in the table of findings. When this record was written nothing in it had been acted on and no finding had been put to the owner. The owner's commits to `2e0494b` have since answered many of the findings, and the line "At `2e0494b`" that the update of 2026-12-13 added under each finding says how it stands there.

## What was asked and what was done

The update of 2026-12-12 ran everything at `52bab89`. While it was written `main` moved to `2e11f39`, and those 26 commits were only read. The owner then asked for the deep look to be extended to them, and said to take them as one combined change and not commit by commit. So the unit here is the difference between `52bab89` and `2e11f39`: 268 files, 16,260 lines added and 3,872 removed, of which 156 are Rust source files (11,600 lines added, 3,411 removed) and 38 are files of the Python package.

**What the combined change is.** Seven plan entries, which this record names "plan entry N" as the plan does:

| Plan entry | What it does | Area here |
|---|---|---|
| 693 | `glm`: the gate that withholds a prediction is restated as a ceiling on the linear predictor's variance, and `max_error_inflation` and `emit_error_inflation` are opened on `glm` | GATE |
| 694 | the Mondrian forests: the default `max_state_bytes` goes from 256 KiB to 64 MiB a group, a forest gives one notice when a tree reaches its cap, a load past the cap is refused, and explicit pruning goes by split time | AMF |
| 695 | the trees: under `merit_preprune=True`, `grace_period` and `nb_threshold` count Kish rows (the square of the summed weights over the summed squared weights), and the leaf scales use the reliability-weighted variance | KISH |
| 696 | `hoeffding_tree_regressor`: `leaf_interval_kind="conformal"`, with `leaf_conformal_window_rows` (default 1000) | LEAF |
| 697 | `hoeffding_tree_classifier`: `nb_prior="two_part"` with `nb_prior_odds` (default 1.0) for the naive Bayes leaf | LEAF |
| 700 | every memory cap is the caller's to raise: a group's `max_state_bytes` loses its fixed ceiling of 64 MiB and is bounded by the run's `max_total_bytes`, 1 GiB where none is set | CAP, LIM |
| 666 | `dot_aug`: an inner loop over eight slopes at a time | with the earlier findings |

**How it was reviewed.**

1. **A third build.** `main` at `2e11f39` was built beside the two builds already there, with the same `dev-wheel` profile. Its lock files are the same as at `52bab89`, so the build ran offline and no package was fetched. "Three builds" below means `47f0246` (the review's), `52bab89` (the update's) and `2e11f39`.
2. **Nine areas, each read and run.** Six took the new code by plan entry: the `glm` gate (GATE), the forests' cap (AMF), the trees' weights (KISH), the leaf intervals and the leaf prior (LEAF), the caps inside the models (CAP) and the caps in the bank, the spec layer and the Python package (LIM). A seventh read no code for its own sake: it ran `52bab89` and `2e11f39` side by side on 1,406 cases, held the newest build to the hard rules, and loaded the older builds' saved states (HARD). Two more took the 145 earlier items, half each, and ran each one's script again under both builds.
3. **The lead's own checks.** The lead ran the new findings that matter most before they went in: five with scripts of its own, written without the reviewers' scripts ([GATE-01](#gate-01), [KISH-01](#kish-01), [KISH-02](#kish-02), [KISH-04](#kish-04) and the order of the checks in [CAP-01](#cap-01)), and nine more by running the reviewers' scripts again. All came out as filed. See [The lead's checks](#the-leads-checks).

## How to read this record

- **A finding** has the same lines as in the review and its update, and the same words for how it was checked (read, derived, reproduced, run) and for severity. "New or older" says whether the defect arrived with these commits. An older defect counts here only where the commits changed its size or its reach, or where a commit's own text makes a claim that the run does not bear out, or where the area's own comparison met it for the first time.
- **Ids.** The new ids are GATE, AMF, KISH, LEAF, CAP, LIM and HARD. HSP, BRK, FAC, SSP, MEM and INV are the update's, and EWR to CEN and RUN are the review's; each links to its record.
- **Paths and line numbers** are those of the repository at `2e11f39`.
- **Working files.** `scratch/ext-<area>/<name>` and bare script names such as `decay.py` are this extension's working files, which like the review's are not in the repository. The four scripts the lead wrote are printed in full at the end. In the names of output files, `lab`, `b1` or `old` is the build at `47f0246`; `lab2`, `b2` or `new` is the build at `52bab89`; `lab3`, `b3` or `ext` is the build at `2e11f39`.
- **"I"** in an area's section is that area's reviewer.
- **Everything is in this one record:** the findings, what each area read and ran, each change's own claims put to the test, what was found sound, and the leads not followed. The other four records gained pointers to it and nothing else.

## Summary

**The earlier findings.** None of the 145 is fixed at `2e11f39` and none is worse in kind.

| Status at `2e11f39` | Items | By run | By reading |
|---|---:|---:|---:|
| stands | 133 | 103 | 30 |
| stands, cited code moved and nothing else | 8 | 0 | 8 |
| fixed in part | 3 | 2 | 1 |
| stands, wider | 1 | 1 | 0 |
| fixed, refuted, or no longer applies | 0 | 0 | 0 |
| All | 145 | 106 | 39 |

- **Three are fixed in part,** all on the trees. [TREE-07](REVIEW-2026-12-11.md#tree-07), by run: a default tree's first split now comes at row 200 whether every weight is 1, 0.001 or 1,000, where it came at row 200, never, and row 50; under `merit_preprune=False` it is unchanged. [TREE-09](REVIEW-2026-12-11.md#tree-09), by run: a tree of a default forest now stops cutting at 23,302 leaves, between rows 20,000 and 25,000, where it stopped at 91 leaves by row 100, and the tail RMSE on the finding's stream goes from 0.8678 to 0.2923; with `max_state_bytes=262144` written the old numbers return, so the rule itself is unchanged. [TREE-06](REVIEW-2026-12-11.md#tree-06), by reading, since its code has no Python builder.
- **One is wider.** [BANK-04](REVIEW-2026-12-11.md#bank-04): two of the new options, `nb_prior_odds=1.0` and `leaf_conformal_window_rows=1000`, also make a saved state refuse to load when the default is written out.
- **The update's reading of these commits held where a run could test it:** the same three findings are fixed in part and none is fixed. The 33 findings of the update all stand.
- **106 of the 145 were checked by run** under both builds and 39 by reading the cited code at both commits.

**The new code.** 42 new findings.

| Severity | Findings |
|---|---:|
| Critical | 0 |
| High | 5 |
| Medium | 24 |
| Low | 13 |
| All | 42 |

43 were filed. One defect was filed twice by reviewers working apart, the tree state that the newest build refuses ([KISH-02](#kish-02), also filed as HARD-02 with the count over the whole catalogue), and is counted once. 40 of the 42 were run on the built library. 25 arrived with these commits. The other 17 are in older code: met here for the first time by an area's own comparison, or changed in size or reach by these commits, or contradicted by a commit's own text.

| Area | What it covers | Findings | High | Medium | Low | Run |
|---|---|---:|---:|---:|---:|---:|
| [The `glm` gate and its error inflation](#area-gate) (GATE) | plan entry 693, with the loop of plan entry 666 | 7 | 1 | 3 | 3 | 6 |
| [The Mondrian forests' memory cap](#area-amf) (AMF) | plan entry 694, and how the forests' cap sits under the bank's total | 6 | 1 | 3 | 2 | 6 |
| [The trees' weights](#area-kish) (KISH) | plan entry 695 | 7 | 1 | 4 | 2 | 6 |
| [Tree leaf intervals and the leaf prior](#area-leaf) (LEAF) | plan entries 696 and 697 | 8 | 1 | 5 | 2 | 8 |
| [Caps inside the models](#area-cap) (CAP) | plan entry 700 in the core | 7 | 0 | 7 | 0 | 7 |
| [Caps in the bank, the spec layer and the Python package](#area-lim) (LIM) | plan entry 700 outside the core | 6 | 1 | 2 | 3 | 6 |
| [The hard rules and the older builds](#area-hard) (HARD) | both builds side by side on a catalogue of cases | 1 | 0 | 0 | 1 | 1 |
| All | | 42 | 5 | 24 | 13 | 40 |

**What the commits got right** is under [What held when run](#what-held-when-run): the hard rules on every new option, every moved output but one explained by a plan entry, and the forests' new default doing what its changelog entry says.

## The new findings that matter most

In the order a user would feel them. Every number is from a run of the built library, and items 1 to 3 are from the lead's own scripts.

1. **Under weights that grow with time a tree stops splitting for good** ([KISH-01](#kish-01), High, new). Plan entry 695 makes the split schedule wait until a leaf's Kish row count has grown by `grace_period`. Under weights that favour recent rows, such as `exp(t/tau)`, a leaf's Kish count over its whole life tends to a limit near `2 tau` and then stops growing, so no further attempt is ever made. The lead's run: a default `hoeffding_tree_regressor`, 14,000 rows, a step of 3 that appears at row 6,000. With `tau` of 300 or 1,000 the build at `2e11f39` never splits on the step (tail RMSE 1.558; the mean prediction is 1.28 on both sides of it), where the build at `52bab89` did (0.611 and 0.591). With `tau` 5,000 or unit weights both builds read 0.583.
2. **A tree state written by `52bab89` does not continue under `2e11f39`** ([KISH-02](#kish-02), Medium, new). Both builds write schema 74, with two layouts of a tree's leaf. A `hoeffding_tree_regressor` state saved by `52bab89` is refused as "damaged, since its trees have the wrong shape": 22 of 22 in the catalogue, and the lead's one. A `hoeffding_tree_classifier` state loads and then runs on neither build's schedule: in the lead's run 573 of 4,000 later rows differ from each build's own uninterrupted run, by up to 0.41 in a probability. States of `47f0246` load and continue as the newest build's own run. Only a build of `main` between the two commits writes the affected layout, so this is Low if no such state is kept anywhere.
3. **A default `glm` serves predictions that are orders of magnitude off while it climbs to the target's level** ([GATE-01](#gate-01), High, older). The recursion starts at a linear predictor of 0 and its steps are capped, so on a target with a large mean the first served rows are far below it. The lead's run, 20 streams of 200 rows on a gamma target with mean 1,000,000: a median of 42 served rows are off by more than a factor of e and 24 by more than a factor of 20 (e cubed); on one stream the first three served predictions are 14.91, 16.07 and 81.59 against true means near 700,000 to 1,100,000. On a target of mean 1 the median is 0. Both older builds read 44 and 27 for the same two counts. Plan entry 693 restates the gate as a bound on the linear predictor's standard error, which these rows do not meet, and the new `error_inflation` output reads near 1 on them.
4. **Raising a forest's cap, which every text now advises, does not recover a forest that stood at the cap** ([AMF-01](#amf-01), High; the rule is older, the advice and the reach are new). The lead's rerun at 10 features: a forest held at 256 KiB for 5,000 rows, then loaded under the new default and run to 20,000 rows, ends at RMSE 0.71, 0.67 and 0.69 on three seeds. A forest with the new default from row 1 ends at 0.46, 0.42 and 0.44, and a new forest started at the row of the raise at 0.45, 0.49 and 0.46. Left at 256 KiB it ends at 0.73, 0.69 and 0.71. The cap notice, the refusal at a load and the how-to all say to raise the cap and go on; starting a new forest is what recovers the error. Every forest state grown under the old default is on this path.
5. **The default leaf interval stops being emitted for central levels on a long stream** ([LEAF-01](#leaf-01), High, older). On a single Gaussian leaf, level 0.5 is null on every row after row 1,000 and level 0.8 on every row after row 20,000; on a Student t target with 3 degrees of freedom every level asked for is null after row 50,000. It is the same on all three builds, and was found through the comparison of the sketch interval with the new conformal one.
6. **`max_total_bytes` does not count the conformal p-value ring, and the ring may now be as large as the cap** ([LIM-02](#lim-02), High; older, new in size). The lead's rerun: 5 groups of 12,000 rows under `max_total_bytes=20,000` with `emit_conformal_p=True` ran, counted at 4,015 bytes, and wrote a state file of 324,170 bytes. Before plan entry 700 the uncounted part was at most 64 MiB a group; now it is whatever cap is written.
7. **A written cap above the run's total is refused only after the model is built, and a state file's own counts size an allocation** ([CAP-01](#cap-01), Medium; filed High). The lead's run: a `half_space_trees` spec of height 22 with a cap of 129 MiB under a total of 64 MiB is refused, and the process is at 604 MiB resident by then where it was at 70; the same height against a cap of 1 MiB is refused at 73 MiB. The reviewer's runs show the same order on a loaded file: a state file edited to carry a large count, with a valid checksum, aborts the process on an allocation of several GiB where `52bab89` refused it. The lead lowered this to Medium because it takes a file made on purpose; it is High where state files come from outside.
8. **Calls that ran at `52bab89` are refused at `2e11f39`** ([LIM-01](#lim-01) and [AMF-03](#amf-03), both Medium, new). A spec with `max_state_bytes=262144` under `max_total_bytes=100000` built at `52bab89` and is refused at build now. Two groups of a default forest under a total of 32 MiB are accepted and then refused at 4,000 rows a group, where the same forests with a cap of the total's share written run to the end.
9. **Two guarantees that hold for powers of two or for weights, not as written** ([KISH-03](#kish-03) and [LEAF-04](#leaf-04), both Medium, new). A constant weight of 0.1 or 0.3 on every row grows a different tree from unit weights (predictions differ by up to 1.83), while 0.5 and 2 are bit for bit the same: the schedule compares a rounded quotient with `>=`. And with inverse-variance weights the conformal interval covers 55.3, 64.7, 71.5 and 92.3% of the rows at nominal 80, 90, 95 and 99%; it covers those shares of the weight.

## The earlier findings at `2e11f39`

The two status sections at the end of this record hold a line for each of the 145: [Status of the earlier findings, first half](#status-of-the-earlier-findings-first-half) (71 items: the review's EWR to TS and its 10 run items, and the update's HSP, BRK and FAC) and [Status of the earlier findings, second half](#status-of-the-earlier-findings-second-half) (74 items: the review's GLM to CEN, and the update's SSP, MEM and INV). The summary above is their sum. Four more things from them:

- **[LIN-03](REVIEW-2026-12-11.md#lin-03) and [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)** give the same numbers at `2e11f39` with no cap written and with a cap of 2^22 written, on both builds. A cap of 2^28 was refused at `52bab89` and is accepted at `2e11f39`, with the same numbers again.
- **Plan entry 666 moved nothing it should not.** Of 567 output digests compared across the two builds, 527 are the same. The 40 that differ are all `glm` beside an intercept, where plan entry 693 moved the gate: none of the 136,788 predictions served by both builds differs, and 8,830 rows are newly withheld.
- **Eight findings had their cited code moved and nothing else:** REG-06, TREE-04, TREE-05, TREE-13, PY-08, PY-09, PERF-04 and CEN-05.
- **[SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09)**: two of the refusals it cites lost the words "(at most 64 MiB)", as plan entry 700 intends.

## What held when run

- **The hard rules, at `2e11f39`.** A row of weight 0 learns nothing (336 specs, 672,552 rows). No prediction reads its own row or a later one (124 cases; the three controls that must fail do). Chunk invariance holds (1,447 cases in chunks of 7 against one chunk; 124 in chunks of 1, 13 with a save and a load between chunks, 61 on three threads, and the lazy engine on 97). Running a bank once is broken only where [INV-03](REVIEW-2026-12-11-UPDATE.md#inv-03) already says, unchanged.
- **Every moved output but one is explained by a plan entry.** Of 1,406 cases run under both builds, 98 have a field that moved: 53 by plan entry 693, 15 by 694, 29 by 695, none by 696, 697, 700 or 666. The one left is [HARD-01](#hard-01).
- **Older states.** Of 1,354 states written by `47f0246`, 146 are refused at the load, 138 as damaged and 8 by a spec rule: that is [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01), unchanged. 1,208 load, and 935 of them continue bit for bit as the newest build's own run. Of 1,406 states written by `52bab89`, 22 are refused, all `hoeffding_tree_regressor` ([KISH-02](#kish-02)); 1,384 load and 1,348 continue bit for bit.
- **Time a row.** Outside the forests at their new default, nothing moved beyond the noise of a shared machine. A forest at its new default is 8.0 times (regressor) and 5.0 times (classifier) slower a row over 20,000 rows of 5 features, and the regressor's saved state goes from 472,352 to 105,188,626 bytes; that is the recorded choice of plan entry 694, and with the old cap written the time is level.
- **The forests' new default checks out against its own numbers.** The how-to's example output holds to every digit and its rows-of-deepening figures hold exactly. The error against the unbounded reference at 10 features after 20,000 rows holds in shape: 37% above at 256 KiB, 1.6% above at 16 MiB and 5.4% below at 64 MiB on three seeds, where the entry says 60, 8 and 3. [AMF-02](#amf-02) is about the widths where the larger default buys nothing.
- **Each change's own claims** were put to the test area by area, in the sections headed "the changes' own claims, tested".

## The lead's checks

Four scripts of the lead's own, printed in full under [The lead's scripts](#the-leads-scripts), and nine reruns of the reviewers' scripts under the build at `2e11f39`. Each came out as filed.

| Finding | What the lead ran | What it showed |
|---|---|---|
| [GATE-01](#gate-01) | `lead_gate01.py`, three builds | gamma, mean 1,000,000: served rows off by more than a factor of e, median 42 of 193 (44 on both older builds); by more than e cubed, median 24 (27 on both); Poisson at the same mean, 30 and 24 (28 and 22) |
| [KISH-01](#kish-01) | `lead_kish.py decay`, two builds | `tau` 300 and 1,000: tail RMSE 0.611 and 0.591 at `52bab89`, 1.558 and 1.558 at `2e11f39`; `tau` 5,000 and unit weights: 0.583 on both |
| [KISH-02](#kish-02) | `lead_kish.py save` and `load`, three builds | a regressor state of `52bab89` is refused by `2e11f39`; those of `47f0246` and `2e11f39` continue bit for bit. A classifier state of `52bab89` continues with 573 of 4,000 rows differing from either build's own run; one of `47f0246` continues as the newest build's run |
| [KISH-04](#kish-04) | `lead_cmp.py` on the same runs | unit weights, default classifier, 6,000 rows: 0 rows differ between `47f0246` and `52bab89`, 66 between `52bab89` and `2e11f39` |
| [CAP-01](#cap-01) | `lead_cap_order.py`, two builds | height 22, cap 129 MiB, total 64 MiB: refused at 604 MiB resident at `2e11f39`; against a cap of 1 MiB, refused at 73 MiB; `52bab89` refuses the height at once |
| [KISH-03](#kish-03) | the area's `slip.py` | constant weights 0.1 and 0.3 against unit weights: up to 1.83 apart; 0.5 and 2: bit for bit; 3, 7 and 100: within 8.9e-16 |
| [GATE-02](#gate-02) | the area's `g07_isolation.py` | with `emit_error_inflation` on, `studentized_y` moves on 165 rows and `cusum_y` and `cusum_sq_y` on 164 |
| [LEAF-01](#leaf-01) | the area's `sk_collapse.py` | level 0.5 emitted on no row after row 1,000 and level 0.8 on none after row 20,000; t with 3 degrees of freedom: every level null after row 50,000 |
| [LEAF-04](#leaf-04) | the area's `nc_weights.py` | rows covered 0.553, 0.647, 0.715 and 0.923 at nominal 0.8, 0.9, 0.95 and 0.99 under inverse-variance weights; weight covered 0.800, 0.900, 0.950 and 0.991 |
| [AMF-01](#amf-01) | the area's `raise_cap.py` and `raise_fresh.py` | item 4 above |
| [AMF-03](#amf-03) | the area's `total_share.py` | two groups under a total of 32 MiB: refused at 4,000 rows a group at the default cap, complete with `max_state_bytes=16,000,000` written |
| [LIM-01](#lim-01) | the area's `caps_build.py`, two builds | `max_state_bytes=262144` under `max_total_bytes=100000`: built at `52bab89`, refused at `2e11f39` |
| [LIM-02](#lim-02) | the area's `ring_default.py` | item 6 above |
| [LIM-03](#lim-03) | the area's `total_midstream.py` | one chunk of 1,000 rows leaves the bank at 103,185 bytes, 20.44 times its total of 5,049; the same rows 50 at a time stop at 13,985 |

Not checked by the lead: [HARD-01](#hard-01), which its reviewer ran on three builds, [CAP-02](#cap-02), the aborts on an edited state file in [CAP-01](#cap-01), which rest on the reviewer's stored outputs, and every timing.

## Limits

- **One pass, one day.** Each area was read and run by one reviewer. The lead's checks cover 14 of the 42 findings.
- **Severity is a judgment,** the reviewers' and in one case the lead's: [CAP-01](#cap-01) was filed High and is counted Medium here, with the reason under it. Two findings filed "Low to Medium" are counted Low.
- **Timings are relative.** They were taken on a machine that other work shared, so each is good for a comparison between runs taken together and not as a figure of its own.
- **Not run:** the Rust tests, the comparisons against `river` that live in them, and memory a row. HAT, ARF, AMRules, SGT and the ensembles have no Python builder, so what is said of them is by reading or by a replica outside the library ([KISH-05](#kish-05)). No state written by the released 2.1.0 was at hand; "older states" are those of `47f0246` and `52bab89`.
- **Nothing was fixed.** Every "Better answer" is a proposal; none was implemented or tested as a change to the library.
- **The branch.** This branch is still cut from `ecf36f0`, 46 commits behind `2e11f39`, and `main` was not merged into it. Paths here are those of `2e11f39`, not of this branch's own tree. `main` was still at `2e11f39` when this was pushed.

## All new findings

Severity is as counted here: the reviewers', except [CAP-01](#cap-01). "The lead's own run" is a script the lead wrote; "the lead's rerun" is the reviewer's script run again by the lead.

| ID | Finding | Severity | Checked | New or older | At `2e0494b` |
|---|---|---|---|---|---|
| [GATE-01](#gate-01) | A default `glm` serves predictions while its capped recursion is still climbing to the target's level | High | run, three builds; the lead's own run | older | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-01), run |
| [GATE-02](#gate-02) | `emit_error_inflation` changes a `glm`'s `emit_breaks` outputs | Medium | run; read; the lead's rerun | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-02), run |
| [GATE-03](#gate-03) | With the dispersion fixed at 1 the gate moves with a Tweedie target's units and is off by the dispersion for the Gamma | Medium | run; derived | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-03), run |
| [GATE-04](#gate-04) | On a direction the penalty alone holds, the gate reads the feature's raw units and halves under any decay | Medium | run, both builds; derived | new | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-04), run |
| [GATE-05](#gate-05) | At `min_weight=0` the row before any data is served and the next rows are withheld | Low | run, both builds | older | [fixed](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-05), run |
| [GATE-06](#gate-06) | Two refactorizations a row that the cache does not cover | Low | run; read | new in part | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-06), run |
| [GATE-07](#gate-07) | The constant's doc states two bounds that its own formulas do not reach | Low | derived | new | [fixed in part](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-07), read |
| [AMF-01](#amf-01) | A forest long at its cap barely gains from a raise and does worse than a new forest, while every text says to raise the cap | High | run; reproduced; the lead's rerun | older rule; new advice and reach | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-01), run |
| [AMF-02](#amf-02) | One 64 MiB default for every width; at 2 features it buys nothing over 4 MiB | Medium | run; derived | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-02), run |
| [AMF-03](#amf-03) | The forests' default cap is not held to the bank's total | Medium | run; the lead's rerun | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-03), run |
| [AMF-04](#amf-04) | A forest at its 64 MiB holds 100 to 200 MB of real memory | Medium | run, both builds; derived | older; new in size | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-04), read |
| [AMF-05](#amf-05) | A forest saved at its cap by `52bab89` raises the cap notice again after a load | Low | run, states of both builds | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-05), run |
| [AMF-06](#amf-06) | Whether a forest is full cannot be read from a run | Low | run; read | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-06), run |
| [KISH-01](#kish-01) | Under weights that grow with time the split schedule stops for good | High | run, both builds; derived; the lead's own run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-01), run |
| [KISH-02](#kish-02) | A tree state written by `52bab89` is refused as damaged (regressor) or continued on another schedule (classifier) | Medium | run, states of three builds; the lead's own run | new | [stands, changed in size](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-02), run |
| [KISH-03](#kish-03) | A constant weight of 0.1 on every row grows a different tree; scale invariance holds for powers of two only | Medium | run, both builds; reproduced; the lead's rerun | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-03), run |
| [KISH-04](#kish-04) | The changelog says unit-weight outputs did not move; the default classifier's did | Low | run, both builds; the lead's own run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-04), read |
| [KISH-05](#kish-05) | A bootstrap draw of `k` counts as `k` rows of evidence in the bound of HAT and ARF | Medium | reproduced; derived; read (not run on the library) | new in this form | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-05), read |
| [KISH-06](#kish-06) | Inside the leaf models a weight is still a count | Medium | run; read | older; newly at odds with the stated reading | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-06), run |
| [KISH-07](#kish-07) | The weight's reading has no option of its own | Low | read; run | older; widened | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-07), read |
| [LEAF-01](#leaf-01) | The default leaf interval goes null for central levels once a leaf has a few thousand rows | High | run, three builds; the lead's rerun | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-01), run |
| [LEAF-02](#leaf-02) | After a split a leaf-model child's interval scale restarts from two residuals | Medium | run | older reset; new as an interval's scale | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-02), run |
| [LEAF-03](#leaf-03) | An adaptive child predicts with its parent's model for about its first 25 rows | Medium | run | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-03), run |
| [LEAF-04](#leaf-04) | With weights the conformal interval covers a share of the weight, not of the rows | Medium | run; the lead's rerun | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-04), run |
| [LEAF-05](#leaf-05) | The two-part prior's penalty still grows with the number of noise columns | Medium | derived; run; reproduced | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-05), run |
| [LEAF-06](#leaf-06) | The score window costs O(W) a learned row | Medium | run; read | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-06), read |
| [LEAF-07](#leaf-07) | The window default is not tied to the level asked for | Low | derived; run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-07), read |
| [LEAF-08](#leaf-08) | What the guarantee wording leaves out | Low | run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-08), run |
| [CAP-01](#cap-01) | A state file's own counts size an allocation before anything outside the file bounds them | Medium | run, both builds; the lead's own run of the order of the checks | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-01), run |
| [CAP-02](#cap-02) | A size the cap allows but no machine can supply is accepted, and the process aborts | Medium | run, both builds; derived | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-02), run |
| [CAP-03](#cap-03) | The bytes checked against a cap are 1.4 to 2.2 times under what the process holds | Medium | run | older; new in size | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-03), run |
| [CAP-04](#cap-04) | `vector_ar` allocates by its lag count before it checks its bytes | Medium | run; derived | older; new in reach | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-04), run |
| [CAP-05](#cap-05) | Three refusals name a raise that is then refused | Medium | run, both builds | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-05), run |
| [CAP-06](#cap-06) | Two per-row costs grow with the counts the lift frees | Medium | run; read | older; new in reach | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-06), run |
| [CAP-07](#cap-07) | A `kmeans` warm-up of n rows costs n^2, and a written cap below 256 MiB does not hold it | Medium | run, both builds; read | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-07), run |
| [LIM-01](#lim-01) | A written per-group cap above the run's total is now refused at build, so calls that ran stop | Medium | run, both builds; the lead's rerun | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-01), run |
| [LIM-02](#lim-02) | The bank's total does not count a row-counted conformal p-value ring | High | run, both builds; the lead's rerun | older; new in size | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-02), run |
| [LIM-03](#lim-03) | Under a written total the rows a bank learns depend on where the chunks fall | Medium | run, both builds; the lead's rerun | older | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-03), run |
| [LIM-04](#lim-04) | Several new refusals name a remedy or a size that is not the one needed | Low | run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-04), run |
| [LIM-05](#lim-05) | Building a bank that sizes a large state takes four to six times that state | Low | run; read | older; new in size | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-05), run |
| [LIM-06](#lim-06) | `giacomini_white`'s `max_state_bytes` is documented as a group's and enforced per target | Low | run | new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-06), run |
| [HARD-01](#hard-01) | The adaptive classifier leaf picks its predictor by rounding noise on a fresh leaf with a zero-inflated feature | Low | run, three builds | older; the unannounced move is new | [stands](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hard-01), run |

<a id="area-gate"></a>
## The `glm` gate and its error inflation (GATE)

*7 findings; plan entry 693, with the loop of plan entry 666.*

<a id="gate-01"></a>
### GATE-01: the gate serves rows while the capped recursion is still climbing from a linear predictor of 0 to the target's level

- Severity: High. Confidence: high.
- Checked: run (`g10_coldstart.py`, `g06b_early.py`, `g06c_one.py`, `g10b_warn.py`; builds
  `47f0246`, `52bab89` and `2e11f39` compared).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-01).
- Where: `crates/rheon-core/src/glm.rs:134-136` (the docs' statement), `:183-185` (why the level
  does not wait under a refit), `:541` (`WAITING_CAP`), `:2185-2197` (the cap in the learn step),
  `:2004-2012` (the gate), `:1362-1370` (the gate's stated meaning).
- What the code does: with the default adaptive refit, a target's coefficients start at 0 and
  each learned row may move that row's linear predictor by at most 1 until the refit commits
  (at `n_kish >= 16 * edf`, row 64 at three features). The rows in between are served. The gate
  asks only whether `rho * x'(G+P)^-1 x <= 1`, where `G` holds the Fisher weights of the fits
  that scored the rows. It is the sampling variance of a converged fit. It does not see that the
  estimate in hand is many units short of the fit it describes.
- First principles: "identified" must mean that the error of the linear predictor is small, and
  the error has two parts: the sampling variance and the distance of the one-pass estimate from
  the fit of the rows seen. On these rows the second part is the whole of it and is known to the
  model: the row's step was cut to 1 because the uncut step was larger, which is the model's own
  evidence that its linear predictor was off by more than the gate's limit. The distance is also
  a matter of the target's units: `log(mean)` rows are needed, so a target in units where its mean
  is near 1 has no such rows and the same target in units where its mean is a million has about
  14 capped rows at best. The Gamma family is exactly unit-free in every other respect.
- Shows up when: any log-link fit at default settings whose target's mean is far from 1, in the
  first rows of the stream and of every new group. Measured at `2e11f39`, 100 streams of 200 rows,
  three standard-normal features, no decay, default spec; "off" means `|log(pred) - eta_true| > 1`
  on a row that was served with no reason:

  | family, mean | served rows off by more than a factor e (median, max) | off by more than e^3 (median, max) | last such row (median) | worst `abs(log(pred/mu))` (median) | rows the gate withheld (median) |
  |---|---|---|---|---|---|
  | Poisson, 1 | 1, 12 | 0, 0 | 8 | 1.09 | 4 |
  | Poisson, 20 | 1, 6 | 0, 0 | 6 | 1.20 | 1 |
  | Poisson, 500 | 9, 48 | 3, 30 | 15 | 4.70 | 1 |
  | Poisson, 10,000 | 16, 48 | 10, 38 | 22 | 7.94 | 1 |
  | Poisson, 1,000,000 | 28, 49 | 22, 30 | 34 | 12.57 | 1 |
  | Gamma, 1 | 0, 3 | 0, 0 | none | 0.60 | 4 |
  | Gamma, 500 | 11, 23 | 2, 6 | 30 | 4.11 | 4 |
  | Gamma, 10,000 | 23, 33 | 10, 15 | 46 | 7.17 | 4 |
  | Gamma, 1,000,000 | 39, 49 | 24, 31 | 60 | 11.97 | 4 |
  | Gamma, 1,000,000, `refit_rows=0` | 0, 1 | 0, 0 | none | 0.46 | 18 |

  The Gamma row at 1,000,000 reads 42 and 51 with `standardize=False` (where no gate applies) and
  37 and 46 under a half-life of 50.

  One Gamma stream of mean 1,000,000 (`g06c_one.py`): rows 4 to 63 are served at 7.64, 28.9, 184,
  19.1, 1,203, 312, 63.7, 44.5, ..., 2.2 (row 23), ..., 149 (row 34) against means between 0.4 and
  2.4 million; the refit commits at row 64 and row 66 reads 970,212 against 969,009. On those rows
  `emit_error_inflation` reads 1.02 to 1.41, which says the estimate's variance is a small
  fraction to one times the row's noise. No warning is raised (`g10b_warn.py`). At a Poisson mean of 500, 97% of the rows
  served at row 4 have a squared error above four times the gate's `s^2`, and the mean squared
  error is 30 to 236 times the mean `s^2` on rows 4 to 59 (`g06b_early.py`).

  At `52bab89` the same table reads 7, 14, 25 (Poisson 500, 10,000, 1,000,000) and 14, 26, 42
  (Gamma) for the median count, so the older gate let the same rows through. For the Poisson the
  new gate lets more through in the worst stream: 48 against 25 rows at a mean of 500, and 30
  against 8 rows off by more than e^3. `47f0246` gives the same counts as `52bab89` on the stream
  tried (46 rows, 24 past e^3).
- Better answer: begin the waiting recursion from the level the model already knows how to read,
  `beta_0 = (g(y_bar), 0, ...)`, once `g(y_bar)` is identified by the rule the no-refit path uses
  (its standard error at most 1/4), and withhold as `not_identified` until then. That start is
  the refit's own start and the no-refit path's start, so three code paths would begin at one
  point. For the Gamma under the log link this is exactly the same as dividing the target by its
  mean, and the table's "Gamma, 1" row is that run: 0 rows at the median, 3 at worst, against 39
  and 49. A second, cheaper guard that holds for every family: while the refit waits, a row
  whose last learned step was cut by the cap is not identified (a condition on the estimate
  itself, not a count of rows).
- Cost: no new state for either (the buffer holds the rows `y_bar` is read from; the cut flag is
  known in the learn step, one byte a target if kept). Outputs move: the first rows of every
  default `glm` stream and group (`pred`, `resid`, `withheld_reason`), and a state saved while
  the buffer fills.
- On record: the module docs say that "the predictions before the refit are the capped
  recursion's rather than a runaway's" and that with a refit "there is nothing to wait for and the
  level does not". This finding reopens that decision. The recorded reasoning is about the fit
  the refit leaves, which is unaffected; the rows served before the commit were not measured in
  the docs, the CHANGELOG or the delegation record. The user-facing docstring
  (`python/rheon/_spec_glm.py:460-462`) says that while the buffer fills each row's step is held
  to a cap of 1, "so the predictions before the refit are sound". That claim does not reproduce
  for a target whose mean is far from 1: the table above is the evidence.
- New or older: older (at `47f0246`, `52bab89` and `2e11f39`). Found here because plan entry 693
  restates the gate as "the standard error of the linear predictor is at most 1", which these
  rows do not meet, and because the new `error_inflation` output reads near 1 on them.

<a id="gate-02"></a>
### GATE-02: `emit_error_inflation` changes a glm's `emit_breaks` outputs

- Severity: Medium. Confidence: high.
- Checked: run (`g07_isolation.py`, build `2e11f39`; the switch is refused on `glm` at `52bab89`)
  and read.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-02).
- Where: `crates/rheon-polars/src/spec/diagnostics.rs:305-314` (`reads_row_inflation`),
  `crates/rheon-polars/src/stream.rs:4414`, `:5387` (the row's inflation handed to the checks),
  `crates/rheon-polars/src/checks.rs:722-735` (`recursive`), `spec/readiness.rs:144`, `:157`.
- What the code does: `reads_row_inflation()` is true for a `glm` only when
  `emit_error_inflation` is set, because `glm` has a row inflation but no linear leverage. When it
  is true, the stream hands the row's inflation to the checks, and the recursive residual behind
  `emit_breaks` becomes `resid / inflation`. When it is false the same residual is divided by 1.
  So an output switch changes other outputs.
- First principles: asking to see a number must not change any other number. And the division
  itself has no meaning for a `glm`: its inflation is `sqrt(1 + W s^2)` on the Fisher-weighted
  scale, and the residual it divides is on the mean's scale with a variance that moves with the
  mean. `has_linear_leverage` was added to keep `glm` out of exactly these readers.
- Shows up when: a `glm` spec with `emit_breaks=True` and `emit_error_inflation=True`. On a
  600-row Poisson stream, adding `emit_error_inflation` moved `studentized_y` on 165 rows (largest
  relative change 0.059), `cusum_y` on 164 rows (last row 1.566 without, 1.539 with) and
  `cusum_sq_y` on 164 rows (1.935 against 1.928). `emit_calibration`, `emit_sigma`, `emit_zscore`,
  `emit_metrics` and `emit_autocorr` did not move.
- Better answer: hand the inflation to the checks only where `has_linear_leverage()` holds, and
  let `emit_error_inflation` on a `glm` reach only its own column.
- Cost: none in state or time. `glm`'s break statistics under both switches return to the values
  they have under `emit_breaks` alone.
- On record: the CHANGELOG entry for plan entry 693 lists `emit_influence`, `emit_cooks_distance`
  and `emit_dfbetas` as still refused and says nothing of `emit_breaks`. Not a recorded decision.
- New or older: new since `afa4760`.

<a id="gate-03"></a>
### GATE-03: with the dispersion fixed at 1, the gate moves with a Tweedie target's units and is off by the dispersion for the Gamma

- Severity: Medium. Confidence: high.
- Checked: run (`g02_units.py`, build `2e11f39`); derived.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-03).
- Where: `crates/rheon-core/src/glm.rs:1362-1370`, `:2004-2012`; `crates/rheon-core/src/family.rs:404`
  (the Fisher weight, `mu^(2-p)` for the Tweedie under the log link).
- What the code does: `s^2 = rho * x'(G+P)^-1 x` with `G = sum w W x x'` and no dispersion.
  Under the Tweedie, multiplying the target by `c` multiplies `G` by `c^(2-p)`, so `s^2` divides
  by it. Under the Gamma `W = 1`, so `s^2` is the same whatever the target's spread.
- First principles: the variance of the linear predictor is `phi * rho * q`. The record's own
  answer names `phi` as part of the statistic and lists "the target's scale" among the
  invariances to keep. For the Poisson and the binomial `phi = 1` is the model. For the Gamma and
  the Tweedie it is a number in the target's units to the power `2 - p`.
- Shows up when: measured on one design, 3,000 rows, five features.

  | Tweedie `p = 1.5`, target times | rows `not_identified`, no decay | half-life 100 | median `s^2` after row 1,000, no decay |
  |---|---|---|---|
  | 0.0001 | 408 | 1,961 | 0.252 |
  | 0.01 | 16 | 16 | 0.0263 |
  | 1 | 8 | 7 | 0.00264 |
  | 100 | 5 | 4 | 0.000264 |
  | 10,000 | 5 | 4 | 0.0000264 |

  Gamma, one design, three dispersions: the gate's mean `s^2` after row 500 is 0.00435 in all
  three; the mean squared error of the linear predictor is 0.00003, 0.00307 and 0.0371 at a
  coefficient of variation of 0.1, 1 and 3 (ratios 0.007, 0.71 and 8.5). At a coefficient of
  variation of 3, 49 served rows have `phi * s^2 > 1`; at 0.1, all 7 withheld rows have
  `phi * s^2 <= 1`.
- Better answer: the record's own: a decayed Pearson sum of out-of-sample residuals a target,
  used as `phi` in the gate. It makes the Tweedie gate free of the target's units and sizes the
  Gamma's.
- Cost: 8 bytes a target and one division a row (the record's figure); a schema change; `glm`
  outputs move for the Gamma and the Tweedie.
- On record: left to the owner as item 3 of the record's decisions, with a table of withholding
  shares by dispersion. The decision is open, not taken, so this is evidence for it and not a
  reopening: the record's table varies the dispersion but not the units, and the entry's list of
  kept invariances includes the target's scale, which the Tweedie rows above do not keep. The
  fit itself moves with the units for the same reason (the ridge is weighed against a `G` that
  scales with them): after row 1,000 the predictions of a target and of the same target times
  0.0001 differ by 1.3% at the median and 8.5% at most (`g02b_fit_units.py`). Before row 100 they
  differ by a factor of 184 at the median, which is [GATE-01](#gate-01) for a mean far below 1.
- New or older: new in this form since `afa4760` (the older statistic `W_bar * v` was free of the
  target's scale).

<a id="gate-04"></a>
### GATE-04: on a direction the penalty alone holds, the gate reads the feature's raw units and halves under any decay

- Severity: Medium. Confidence: high (the runs), medium (the size in practice).
- Checked: run (`g03_firstmove.py`, builds `52bab89` and `2e11f39`; `g04_gap.py`); derived.
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-04).
- Where: `crates/rheon-core/src/glm.rs:1453-1459` (`penalty_of`: a feature with no spread takes
  the penalty `ridge` in raw units), `:1863` (`decay_share_now`), `:1973` and `:3593-3610` (the
  gate reads the factor before the row's own decay and refactors after a row that taught nothing).
- What the code does: for a feature that has never moved, `s^2` at its first move by `d` is
  `rho * d^2 / R` plus the rest. `rho` is 1 without decay and tends to `1/(1 + lambda)`, about a
  half, under any half-life.
- First principles: three things here do not follow from the data. (a) `d^2 / R` is in the
  feature's raw units, although under `standardize=True` every other part of the fit is free of
  them. (b) `rho` turns a decayed precision into a sampling variance; on a direction with no data
  there is no sampling variance to convert, and multiplying the prior's variance by a half is
  neither the Bayesian nor the frequentist number. (c) A row that teaches nothing decays `G` but
  not `P`, so `s^2` on such a direction shrinks through a stretch of null targets, while
  weight-0 rows and a gap in the clock leave it as it was.
- Shows up when: a 0/1 indicator turning on for the first time, at the default `ridge = 1`.

  | coding of the indicator | no decay | half-life 400 | half-life 100 | `ridge = 4`, no decay |
  |---|---|---|---|---|
  | 0 / 0.5 | served | served | served | |
  | 0 / 1 | `not_identified` | served | served | served |
  | 0 / 2 | `not_identified` | `not_identified` | `not_identified` | `not_identified` |
  | 0 / 1000 | `not_identified` | `not_identified` | `not_identified` | |

  The served prediction is the same number in every coding (the slope is 0), and at `52bab89`
  every cell is served. So the default leaves the commonest case, a dummy's first sighting, on
  the edge: withheld without decay, served with any. For (c): after 300 learned rows at a
  half-life of 50, the emitted inflation at a far row falls from 1.2337 to 1.2291 across 100
  null-target rows and stays 1.2337 across 100 weight-0 rows (`g04_gap.py`); at default
  `min_weight` the row is withheld as `below_min_weight` from about five half-lives on, before
  the shrinkage is large.
- Better answer: a feature whose spread is 0 has no scale, so no finite prior variance is
  defensible for its first move: withhold that row whatever its coding (the estimability rule
  the record cites for `ewridge`), and learn it as now. For directions that do have a scale, the
  record's own item 6 form, `rho * q + (1 - rho) * sum P_i a_i^2`, keeps the prior's part out of
  `rho`.
- Cost: one comparison a feature on the row; the item 6 form needs the backward solve the entry
  removed (`O(k^2)` a row). Outputs move on first-move rows only.
- On record: item 2 (accept withholding a flat feature's first move, measured at a jump from 3 to
  100) and item 6 (the long null-target gap, 7.93 to 1.0098 after 20 half-lives) are left to the
  owner. Open decisions, not reopened. New here: the verdict depends on the coding, the default
  0/1 case sits on the cut and flips with decay, and weight-0 rows and null-target rows differ.
- New or older: new since `afa4760`.

<a id="gate-05"></a>
### GATE-05: at `min_weight=0` the row before any data is served at `g^-1(0)` and the next rows are withheld

- Severity: Low. Confidence: high.
- Checked: run (`g05_edges.py`, `g11_claims.py`; builds `52bab89` and `2e11f39`).
- **At `2e0494b` (update of 2026-12-13, run):** Fixed. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-05).
- Where: `crates/rheon-core/src/glm.rs:2005`, `:2017` (`w_target <= 0` answers "identified"),
  `:2047`, `:2077`.
- What the code does: with no weight the gate answers true, so the first row of a stream or a
  group is served at a mean of 1.0 (Poisson, Gamma) or 0.5 (binomial) with `weight_sum` 0. Rows
  2 to 5 are then `not_identified`.
- First principles: with no row the intercept has no penalty and no data, so its variance is
  unbounded. That is the gate's own case. `ewridge` at `min_weight=0` withholds its first rows
  (`above_max_error_inflation`) on the same run.
- Shows up when: `min_weight=0`, which the record proposes as a later default.
- Better answer: no weight means not identified.
- Cost: none. One row a stream and a group moves, only at `min_weight=0`.
- On record: item 4 keeps the default `min_weight` for now; the empty-state row is not mentioned.
- New or older: older (served at `52bab89` too).

<a id="gate-06"></a>
### GATE-06: two refactorizations a row that the cache does not cover

- Severity: Low. Confidence: medium (timings on a shared machine).
- Checked: run (`g09_cost.py`, two alternating rounds a build); read.
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-06).
- Where: `crates/rheon-core/src/glm.rs:1890` (`ensure_work` allocates the factor cache only under
  the gate's scope), `:1973` (`row_quad_and_rho_in` factors on each call without it), `:3603-3610`
  (a row that decays or teaches invalidates the cache).
- What the code does: (a) with `standardize=False`, `emit_error_inflation` and
  `max_error_inflation` each factor the `(k+1)` square system again on every row. (b) Under decay,
  a row that teaches nothing invalidates the cached factor, so the gate factors again on the next
  row.
- Shows up when: (a) at 40 features, 45.6 microseconds a row alone, 78.5 with
  `emit_error_inflation`, 113.1 with both; at 20 features 13.4, 21.3, 26.2. (b) A target on one
  row in ten at 40 features: 52.7 and 51.1 microseconds a row under the gate against 10.2 and
  11.8 with `standardize=False`; the same at `52bab89` (44.4 and 51.1 against 10.3 and 11.1).
- Better answer: (a) keep the cache whenever any reader of the row's quadratic form is on, and
  let the two readers share one solve. (b) On a non-teaching row the solve cadence path already
  holds the factor and rescales `rho`; the per-row path could do the same, at the price of making
  both paths' `s^2` constant through such rows (which also removes part (c) of [GATE-04](#gate-04)).
- Cost: (a) `(k+1)(k+2)/2` doubles of work memory, no state. (b) outputs move on rows after
  null targets under decay.
- On record: the entry says "one forward triangular substitution on the cached or cadence-held
  Cholesky factor". True under the gate's scope on a row after a learned row; not on these two
  paths.
- New or older: (a) new since `afa4760`; (b) older.

<a id="gate-07"></a>
### GATE-07: the constant's doc states two bounds that its own formulas do not reach, and the emitted inflation is first order where the gate's reasoning is not

- Severity: Low. Confidence: high.
- Checked: derived.
- **At `2e0494b` (update of 2026-12-13, read):** Fixed in part. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#gate-07).
- Where: `crates/rheon-core/src/glm.rs:1362-1369`; `:2034-2075`.
- What the code does: the doc says that past `s^2 = 1` the mean's expectation ratio "exceeds
  1.65" and its RMS relative error "exceeds 2.3". At `s^2 = 1`, `exp(1/2) = 1.6487` and
  `sqrt(e^2 - 2 e^0.5 + 1) = 2.2565`. Both are below the stated bounds, which are reached at
  `s^2 = 1.0015` and `1.015`.
- Also: `emit_error_inflation` reports `sqrt(1 + W s^2)`, the delta method. Under the log link
  the exact variance of `mu_hat` at `s^2 = 1` is `(e - 1) e = 4.67` times `mu^2`, not 1 times, so
  near the cut the emitted number understates the estimate's share by the same factor the gate's
  own doc uses to justify the cut.
- Better answer: write "about 1.65" and "about 2.3"; say in the docstring that the inflation is
  first order and valid well inside the cut.
- Cost: none.
- On record: the record's table gives 1.65 and 2.3 as rounded values.
- New or older: new since `afa4760`.

### GATE: what was read and run

Read at `2e11f39`: `crates/rheon-core/src/glm.rs` (module docs, the gate, the factor cache, the
row inflation, the summary inflation, the learn step's caps, the adaptive refit's check),
`crates/rheon-core/src/family.rs` (Fisher weights), `crates/rheon-core/src/solve.rs` (`dot_aug`),
`crates/rheon-polars/src/spec/readiness.rs`, `spec/diagnostics.rs`, `spec/diagnostics_ext.rs`,
`bank/fields.rs`, `stream/chunk_out.rs`, the parts of `stream.rs` and `checks.rs` that read a row's
inflation, `python/rheon/_spec_glm.py`, the CHANGELOG entries for plan entries 693 and 666, and
`docs/records/DELEGATION-2026-12-11.md` sections 3.1, 6.1, item 7 of its timing section and its
Appendix A answer on the gate.

Run: 25 scripts under three builds (`47f0246`, `52bab89`, `2e11f39`; all the dev-wheel profile,
4 cores shared with other work, 2 threads). Script names below are relative to
the scratch folder `scratch/ext-glm-gate/`; each `*.out` beside a script is its saved output.

The four commits of plan entry 693: only `afa4760` changes source. `eb661e6` changes tests and
records only (it gives `glm` `standardize=False` in the bank's sparse-target test, adds `glm` to the
label-delay test's list of models whose reason reads the row, and pins two `not_identified` rows);
`69c5313` is a test; `35ddf8e` is an oracle hash. The gate itself is older: at `52bab89` it was
`W_bar * x'AGAx <= 4`; `afa4760` replaced the statistic and the constant.

Not done, and why:

- Rust unit tests (`glm/se_gate_tests.rs`) were not run (no `cargo`). They were read.
- The arm64 timing claim for plan entry 666 (2.4 to 3 times faster than the four-slope loop)
  cannot be tested on this x86-64 machine. Only the x86-64 "level" claim was tried, and the
  machine's noise was larger than the claim (see the claims section).
- The DFBETAS difference was tried through three routes of the Python API. A fourth route, a saved
  state edited by hand, was refused as not a state file, so a hand-built state was not tested.

### GATE: earlier findings this change bears on

Scripts of the earlier passes were run unchanged under `2e11f39` (`st/run_status.sh`) and each
output was compared, byte for byte, with the output the update pass saved under `52bab89`.

| Finding | Status at `2e11f39` | `52bab89` | `2e11f39` |
|---|---|---|---|
| [EWR-01](REVIEW-2026-12-11.md#ewr-01) (ewridge's noise gate reads `edf/n_kish`) | stands, unchanged; `ewridge.rs` is byte-identical between the two commits | at 11 rows learned of 11 coefficients: served 100%, gate 4.735, realised error 26.64 times the noise | the same five outputs, byte-identical |
| [EWR-01](REVIEW-2026-12-11.md#ewr-01), as the update pass's reading note applied it to `glm` | corrected. `glm`'s per-row gate and its emitted inflation are the out-of-sample form: `error_inflation^2 - 1` equals `rho * x'(G_{t-1}+P_{t-1})^-1 x` with the state before the row to a relative 1.6e-13 (no decay), 7.6e-14 and 1.9e-14 (half-lives 50 and 5), and differs from the in-sample form by a relative 5 to 55 at worst (`g01_stat.py`). Only `summary()`'s one number, `sqrt(1 + edf/n_kish)`, is the in-sample average, and no gate reads it (`glm.rs:3412-3487`). [GATE-01](#gate-01) is the real fault of `glm`'s first rows, and it is a different one | switch refused | as stated |
| [EWR-03](REVIEW-2026-12-11.md#ewr-03) (jitter ladder; cites `solve.rs:31`, `:290-298`, `:317-319`, `:337-345`) | stands; `solve.rs` is unchanged before line 2682, so the cited lines are where they were | served 10,373 / 10,266 / 9,980 / 9,848 by scale | the same counts and residuals; the two outputs differ only in the order an unordered group-by lists the reasons |
| [LIN-01](REVIEW-2026-12-11.md#lin-01) (bounded solver's absolute floor) | stands | at a target sd of 1e-11: slopes `[0, 0.4012, 0, 0, 0, 0]`, no warning | byte-identical |
| [LIN-02](REVIEW-2026-12-11.md#lin-02) (robust SE's bread without the ridge) | stands | at ridge 3: HC0 se over sd of 12.5 to 13.3 | byte-identical (three scripts) |
| [LIN-03](REVIEW-2026-12-11.md#lin-03) (Bartlett at `2h` lags) | stands | HAC se over sd 0.889 at default, 0.963 with a flat-top window | byte-identical |
| [LIN-04](REVIEW-2026-12-11.md#lin-04), [LIN-05](REVIEW-2026-12-11.md#lin-05) (lasso `tol`, penalties in target units) | stand by reading: `gramfit/cd.rs` unchanged, `_spec.py` changed in other builders only | | |
| [LIN-06](REVIEW-2026-12-11.md#lin-06) (`rls` rebuilds `diag(A^-1)`) | stands by reading: `rls.rs` byte-identical | | |
| [LIN-07](REVIEW-2026-12-11.md#lin-07) (active set refactorises) | stands by reading: `qp.rs` unchanged | | |
| [GLM-01](REVIEW-2026-12-11.md#glm-01) (`ftrl` prior under a half-life) | stands | | byte-identical (three scripts) |
| [GLM-02](REVIEW-2026-12-11.md#glm-02) (`huber`, `quantile` raw ridge) | stands; `huber_refit.rs` and `robust.rs` changed in comments only | | byte-identical (four scripts) |
| [GLM-03](REVIEW-2026-12-11.md#glm-03) (`sgd` learning rate) | stands; `sgd.rs` changed in one comment | | byte-identical (three scripts) |
| [GLM-04](REVIEW-2026-12-11.md#glm-04), [GLM-05](REVIEW-2026-12-11.md#glm-05) | stand by reading: `conformal_variants.rs` unchanged. [GLM-01](REVIEW-2026-12-11.md#glm-01) and [GLM-02](REVIEW-2026-12-11.md#glm-02) quote `glm.rs:46-49` and `:43-46` as argument; `glm.rs` is unchanged before line 515, so the quotes are in place | | |
| Census row, `glm` defaults | the `standardize=True` default now carries the `s^2 <= 1` gate in place of `W_bar v <= 4` | | |
| Census row, `ETA_CLIP` (`family.rs:61`, `glm.rs:1427-1445`) | `family.rs:61` in place; the `glm.rs` use is now at `:1421-1432` | | |
| Census row, `ybar.max(1e-12)` (`family.rs:529-530`) | now at `family.rs:565-566`; unchanged in text. [GATE-01](#gate-01) bears on its note that for a positive target "it is a start value only": under the default refit the served rows do not start from it | | |

### GATE: the changes' own claims, tested

Plan entry 693 (CHANGELOG):

- "`s^2(x) = rho * x'(G+P)^-1 x <= 1`, `A` form, with the Kish decay share": holds. Rebuilt in
  numpy from the rows, Gamma with the log link, five settings of half-life and ridge: the
  emitted inflation matches to a relative 2e-13, and the rows named `not_identified` are exactly
  the rows past `min_weight` with `s^2 > 1` (5 of 596, 4 of 595, 19 of 594, 2 of 596, 1 of 595)
  (`g01_stat.py`). The statistic uses the state before the row: out of sample.
- "the prior gate passed `s^2 = 80` on rare-event Poisson and `s^2 = 16` on balanced binomial":
  consistent. On 10,000 rows at five features and `min_weight=0`, `52bab89` withholds 1, 0 and 0
  rows (Poisson mean 0.05, binomial 0.02, binomial 0.5) and `2e11f39` withholds 94, 629 and 26 at
  a half-life of 200 (94, 212 and 26 without decay) (`g11_claims.py`). The record's three-seed
  means for the two binomial rows are 591.0 and 33.3; this is one seed.
- "Zero state or schema changes; `standardize=False`, `standardize=None` bit-identical": holds on
  what was tried. 16 streams (four families, both settings, two half-lives): every output column
  and the saved state's length identical between the two builds (`g11_claims.py`); 160 more
  `standardize=False` Gamma streams identical (`d01_dotaug_bits.py`). The default spec's saved
  state has the same length in both builds at 2, 5, 10, 20 and 40 features (2,742 to 14,599
  bytes) (`g09_cost.py`).
- "Moves: `glm.pred_*`, `glm.resid_*`, `glm.withheld_reason`": incomplete. With
  `emit_error_inflation` the entry also moves `studentized_*`, `cusum_*` and `cusum_sq_*` under
  `emit_breaks` ([GATE-02](#gate-02)).
- "one forward triangular substitution on the cached or cadence-held factor": true after a
  learned row under the gate's scope; not after a row that taught nothing under decay, and not
  with `standardize=False` under the two inflation switches ([GATE-06](#gate-06)).
- `emit_error_inflation` "as `ewridge`'s": holds in meaning. With a negligible ridge the emitted
  `error_inflation^2 - 1` of a Gamma `glm` and of `ewridge` on the same features agree to the six
  digits printed, and both equal the out-of-sample quadratic form (`g12c.py`). At `ridge = 1`
  `glm`'s reads 1.5 times `ewridge`'s because the two models' `ridge` are different penalties,
  and it reads 1.00 times `rls`'s (`g12_meaning.py`).
- Per-row cost of the default `glm` (microseconds a row, best of five, two alternating rounds a
  build; dev-wheel build, 4 shared cores): 3.1 and 2.9 against 2.8 and 4.2 at 2 features; 7.4 and
  7.6 against 6.0 and 7.2 at 10; 21.5 and 24.1 against 22.1 and 20.9 at 20; 100.5 and 112.4
  against 94.5 and 89.7 at 40. No difference larger than the rounds' own spread. The record's
  "cost falls" is neither confirmed nor refuted at this resolution.
- Chunk invariance and no look-ahead: hold. Chunks of 1, 7 and 333 rows, 13 rows at a time and
  two halves give every column bit for bit, with two targets, a null-target stretch, weight-0 rows, decay,
  `max_error_inflation`, a group column and a solve cadence; changing targets from row 521 on
  moves no row up to 520 (`g08_chunks.py`). Under an `embargo` of 3 rows the same, and targets
  changed from row 200 on move no row through 202 (`g11_claims.py`).

Plan entry 666 (CHANGELOG):

- "the same sums to the bit": holds on everything tried. 1,600 streams (`ewridge` with and
  without `standardize`, `rls`, `lasso`, `pa`, `huber`, `quantile`, `expectile`, `sgd`, and `glm`
  with `standardize=False`; 1 to 40 features; with and without an intercept; ordinary values and
  a variant with one row times 1e150, so that products overflow inside the sum, a cell of 1e-300,
  a cell of -1e200 and a row of zeros): every output column identical between
  `52bab89` and `2e11f39`, and between `47f0246` and `52bab89`. Control: a change of one unit in
  the last place of one feature cell changes the hash of all 1,600 (`d01_dotaug_bits.py`,
  `d01_compare.py`). By reading (`solve.rs:2682-2740`): slope `i` still goes to accumulator
  `i mod 4` in rising order, the eight-wide body adds to each accumulator twice in the order the
  four-wide body did, a four-wide step takes a remainder of four to seven, the tail goes to the
  first accumulator, and the fold is unchanged; fewer than four slopes keep the serial sum. Both
  slices are cut to the shorter length first and split by `as_chunks`, so no index can pass
  the end, and nothing is written. The default `glm` was not part of this
  comparison because plan entry 693 moves it.
- "level on x86-64" (the record's item 7, 0.993 to 1.012 times): not resolvable here. Three
  alternating rounds a build through the Python API gave ratios of the minima from 0.83 to 1.19
  across six cases, with a spread of 30 to 60 percent between rounds of one build
  (`d02_timing.py`; dev-wheel build, 4 shared cores). Nothing contradicts the claim; nothing
  here confirms it.
- "2.4 to 3 times faster than the four-slope loop on arm64": not testable on this machine.

### GATE: checked and found sound

- Exactly at the cut the row is served (`<=`). A Gamma stream's second row at `min_weight=1` has
  `s^2 = 1` exactly and is served at 2.718282 with an emitted inflation of 1.414214
  (`g05_edges.py`). The bank's noise gate withholds at equality (`>=`); the two conventions
  differ but each is stated in its own doc.
- A row with a NaN, an infinite or a 1e200 feature gives a null row with a null reason and does
  not disturb the rows after it (`g05_edges.py`).
- A quadratic form that is not finite or is negative, or a factor that fails, withholds the row
  (read, `glm.rs:2008-2011`; the row inflation then reads NaN and the reason stays
  `not_identified`).
- A new group starts as a new stream does (`g05_edges.py`, test 3).
- A weight-0 row and the same row with a null target leave the same reasons; the predictions
  differ in the last place and `weight_sum` differs by design (`g05_edges.py`, `g05b_w0.py`).
- Separation (a binomial target equal to the sign of one feature, 400 rows): the ridge keeps the
  slope finite (6.19), 39 rows before row 200 are `not_identified` (none at `52bab89`), and from
  row 200 on the largest `s^2` is 0.98 (`g05_edges.py`, test 6).
- DFBETAS, the difference seen in passing (`stream/chunk_out.rs:427` tests
  `has_row_error_inflation()`, `bank/fields.rs:979` tests `has_linear_leverage()`): not reachable
  through the Python API. `emit_dfbetas` on a `glm` is refused by the builder, by a dict spec
  with and without `emit_error_inflation`, and `predicts=False` is not a `glm`'s to set
  (`g07_isolation.py`). By reading, `diagnostics_ext.rs:18-31` refuses it for every `glm` that
  predicts. The two tests should still be one: `chunk_out.rs:427` is on the wrong side of the
  new split.
- `has_linear_leverage`: by reading, only `glm` answers a row inflation without it (`kalman`
  answers none off the Gaussian identity case, `kalman.rs:2703-2715`; `ewridge` none under a
  constraint, `ewridge.rs:5313-5323`). HC2, tails, influence, Cook's distance and DFBETAS are
  refused or unread for `glm`. The one reader left on the wrong side is the breaks' recursive
  residual ([GATE-02](#gate-02)).
- `eb661e6` is complete for what it says: it changes no source, and the sparse-target and
  label-delay behaviour it pins is the gate's (`g08_chunks.py`, `g11_claims.py`).
- The steady decay share is `1/(1 + lambda)`: 0.5036, 0.5346 and 0.5087 at half-lives of 50, 5
  and 20, as the code's `d/w` gives (`g01_stat.py`).

### GATE: leads not confirmed

- With `refit_rows=0` and a Poisson mean of 1,000,000, one stream of 100 had 164 of 200 rows
  served off by more than a factor e, the worst by e^32, at `2e11f39`, against 91 rows and e^14
  at `52bab89` (`g10_coldstart.py`, last block). The median stream has none. This is the starved
  direction the module docs give as the reason for the refit; whether the new gate should have
  caught it was not pursued.
- The unmet-gate warning's projection for `glm` under `max_error_inflation` (`stream.rs:4061`,
  `:4911`; the record's item 5 proposes adding `glm` to `per_row_gate`): read, not run.
- The cut's value. On an intercept-only fit `s^2 = 1` is one Gamma row, an expected total count
  of one for the Poisson and four rows of a balanced binomial; the level's wait and the refit's
  commit use 1/16 on the same scale. The value is the owner's open decision (item 1); the
  measurements here ([GATE-01](#gate-01)'s rows pass at any of the three candidate values, since their `s^2`
  is small) say the value matters less than what the statistic leaves out.
- `emit_breaks` is accepted on a `glm` while `emit_tails` and `emit_specification` are refused
  for a variance that moves with the mean. The same ground would seem to apply to the CUSUM of
  raw residuals. Not examined.

<a id="area-amf"></a>
## The Mondrian forests' memory cap (AMF)

*6 findings; plan entry 694, and how the forests' cap sits under the bank's total.*

<a id="amf-01"></a>
### AMF-01: A forest that has stood at its cap for long barely gains from a larger cap: after the raise it is worse than a new forest started at the row of the raise, while the notice, the refusal and the how-to all say to raise the cap and go on

- Severity: High      Confidence: high
- Checked: run (`raise_cap.py`, `raise_dose.py`, `raise_fresh.py`, `raise_cap64.py`, `clf.py`
  at `2e11f39`; the mechanism is the same code at `52bab89`), reproduced (`raise_reimpl.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-01).
- Where: `crates/rheon-core/src/amf/regressor.rs:337-340` and `amf/classifier.rs:281-288` (a
  cut is drawn only when the row lies outside the node's box); `regressor.rs:275-277` (the box
  grows with every row, also at the cap); the texts that promise otherwise:
  `crates/rheon-polars/src/stream/state_cap.rs:285-288` (the notice), `bank/refusals.rs:484-492`
  (the refusal), `crates/rheon-core/src/model.rs:1559` (the trait's "continues under another"),
  `docs/how-to/choose-a-forests-memory-cap.md:145, 148`, `CHANGELOG.md` (plan entry 694's
  default entry: a `52bab89` state "loads under the new default and goes on deepening past
  256 KiB").
- What the code does: a node is cut only by a row outside its box, at a rate equal to the
  row's distance outside (`range_extension`). While a tree is at its budget no cut is drawn,
  but every row still stretches the boxes on its path. After the forest has stood at its cap
  for a while, each leaf holds many rows and its box covers nearly all of its cell. When the
  cap is then raised, a row that falls inside a leaf's box cuts nothing, at that leaf or at
  any ancestor; a row just outside it cuts off only itself. The many-row leaves are never
  divided.
- First principles: on its data a Mondrian tree cuts a block with box `[l, u]` at rate
  `sum_j (u_j - l_j)`, inside the box. With an unbounded lifetime every block of two or more
  distinct rows has already been cut, so "cut only in the extension" is the exact online law
  and the code is right. A tree stopped by a node budget is a different object: its leaves are
  blocks whose own cut was held back. When the budget returns, the Mondrian law gives such a
  block a cut inside its box at rate `sum_j (u_j - l_j)`; the code gives it rate 0. For a leaf
  of `c` rows uniform in its cell, a new row falls outside the box with probability
  `1 - ((c - 1) / (c + 1))^k`, about `2k / c`, and then removes one row's worth of volume. So
  the deepening a raise buys falls with the rows stood at the cap, and the resolution inside
  the old leaves does not come back at all.
- Shows up when: a forest is saved after standing at its cap and loaded under a larger one,
  which is what the notice, the refusal message and the how-to's table tell the user to do.
  Tail RMSE (last quarter or last 5,000 rows; three seeds unless said):

  | run at `2e11f39` | stood at the small cap, then raised | large cap from row 1 | small cap throughout | a NEW forest started at the row of the raise |
  |---|---|---|---|---|
  | 10 features, 256 KiB for 5,000 rows, then the default, 20,000 rows | 0.714, 0.675, 0.691 | 0.457, 0.421, 0.437 | 0.735, 0.693, 0.713 | 0.452, 0.490, 0.456 |
  | 2 features, the same | 0.126, 0.129, 0.125 | 0.109, 0.110, 0.110 | 0.129, 0.131, 0.128 | 0.109, 0.110, 0.110 |
  | classifier, 10 features, the same (log-loss) | 0.582, 0.601, 0.616 | 0.513, 0.519, 0.528 | 0.590, 0.613, 0.629 | not run |
  | 10 features, 4 MiB raised to 256 MiB at row 20,000 of 30,000 (2 seeds) | 0.535, 0.494 | 0.422, 0.397 | 0.552, 0.510 | 0.477, 0.454 |
  | the same, raised at row 10,000 | 0.501, 0.463 | 0.422, 0.397 | 0.552, 0.510 | 0.445, 0.435 |

  In the first row the raised forest held 12.7 to 12.9 MB at the end where the forest free
  from row 1 added 44.7 MB over the same rows; at 2 features 3.0 to 3.2 MB against 28.8 MB
  added. The saved state has negative worth after a long stand: throwing it away and starting
  again at the raise beats it in every pairing above.

  How long is "long" (`raise_dose.py`: 10 features, a 4 MiB cap that fills at about row 936,
  raised to 256 MiB at row r; tail RMSE over rows 25,000 to 30,000, two seeds; 256 MiB from row
  1 gives 0.422, 0.397 and 4 MiB throughout 0.552, 0.510): r = 1,000: 0.421, 0.398; r = 2,000:
  0.432, 0.404; r = 5,000: 0.464, 0.430; r = 10,000: 0.501, 0.463; r = 20,000: 0.535, 0.494. A
  raise within about one more "rows of deepening" after the notice loses nothing or 2%; after
  four times that, 9%; after ten times, 18%. The same holds at the default: a forest full at
  row 14,980, raised to 256 MiB at row 20,000 (`raise_cap64.py`, 45,000 rows), ended at 0.412,
  0.389, 0.410 against 0.408, 0.386, 0.407 from row 1 and 0.435, 0.409, 0.431 left at the
  default. So the notice comes at the right moment and the advice works if taken at once; it
  fails for the user who reads the notice in a log after a long run, and for every `52bab89`
  state of the old default, which filled after 58 to 136 rows.
- Better answer: one of two.
  1. Cut a many-row leaf inside its box once there is room. In the re-implementation
     (`raise_reimpl.py`: 5 features, 5 trees, 201 nodes a tree for 3,000 rows, then no budget,
     12,000 rows) a leaf with a box of positive extent draws a cut uniform over its box
     (feature in proportion to the side), keeps the old rows' statistics on the side away from
     the new row and starts the new row's side empty. Tail RMSE over three seeds: capped
     throughout 0.496, 0.465, 0.427; raised under the library's rule 0.471, 0.442, 0.409;
     raised with the cut inside 0.297, 0.282, 0.279; unbounded from row 1 0.269, 0.265, 0.254.
     This is a heuristic, not an exact Mondrian: the rows' positions are gone, so the old
     statistics cannot be divided between the two sides exactly. It needs the classifier's
     pure leaves left out (they are meant to stay whole) and a study on the owner's streams
     before it is taken.
  2. Or keep the rule and say what it means. The notice: "raise it now: rows learned at the
     cap fill the leaves, and a forest that has stood at its cap for several times the rows it
     took to fill deepens little under a larger one; refit instead". The how-to's row for "the
     cap warning early in a long stream": refit under the larger cap, do not load the saved
     state under it. The refusal's "so the state goes on under it" is true of bytes only.
- Cost: answer 1 moves outputs only for a forest that has stood at a cap and then has room
  (a run never at its cap has no leaf with a box of positive extent except the classifier's
  pure leaves, and duplicate rows give a box of zero extent); one more random draw on such a
  row; no new state. Answer 2 is wording.
- On record: the record's list of owner-owned decisions keeps "stop cutting at the cap, go on
  updating" and leaves a runtime collapse for sign-off; nothing found on what a raised cap does
  to a forest that stood at one. The changelog's "goes on deepening past 256 KiB" is the only
  claim, and it holds in bytes (263,011 to 2,278,435 in 3,000 rows, where a free forest adds
  8.64 MB) and not in error. Not a reopened decision.
- New or older: the cutting rule is at `47f0246` and `52bab89` too; the texts that tell the user
  to raise the cap, the refusal that sends a user to a larger cap, and the change of default
  that puts every old-default state on this path are new in these commits.

<a id="amf-02"></a>
### AMF-02: One byte figure is the default for every width; it was set on the 10-feature curve, and at 2 features it buys nothing over 4 MiB for 16 times the bytes and about 3 times the time

- Severity: Medium      Confidence: medium (three seeds; one stream kind for each width)
- Checked: run (`width.py`, `curve.py`, `river_ref.py`, `timing.py` at `2e11f39`; the curve's
  numbers at written caps are the same to the last digit under `52bab89`), derived (the rows
  a byte budget buys at each width)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-02).
- Where: `crates/rheon-core/src/amf.rs:62-80`; `amf/regressor.rs:184-195`
  (`budget_max_nodes`); `python/rheon/_spec_amf.py:116-128, 368-380`;
  `docs/how-to/choose-a-forests-memory-cap.md:18-39`.
- What the code does: every forest left at its defaults may hold 64 MiB a group. In nodes a
  tree that is 69,904 at 2 features, 29,959 at 10 and 7,767 at 50: the rows of deepening fall
  from 34,952 to 3,883 as the width grows.
- First principles: what the error depends on is the number of leaves against the rows seen.
  For a Lipschitz target in `k` dimensions the leaf count that balances bias and variance
  grows as `n^(k / (k + 2))`: the square root of `n` at 2 features, nearly `n` at 50. A fixed
  byte figure divided by a node of `64 + 16k` bytes gives the most leaves where the fewest are
  useful and the fewest where the most are. And past the useful count more depth is not free:
  each row pays for a longer path and a larger working set.
- Shows up when (run, `2e11f39`, three seeds):
  - 2 features, 100,000 rows (`width.py`): tail RMSE 0.1022, 0.1017, 0.1015 at 4 MiB
    (4.19 MB held, 18 to 28 microseconds a row); 0.1024, 0.1019, 0.1020 at the default
    (67.1 MB, 65 to 88); 0.1097, 0.1094, 0.1094 with a cap never reached (192 MB). The default
    is no better than 4 MiB, and a forest left to deepen is 7% worse than either. The
    changelog's own table agrees: at 2 features and 200,000 rows it reads 0.1020 at 4 MiB and
    0.1013 at 64 MiB, and at 20,000 rows 0.1030 at 4 MiB against 0.1094 for a forest that had
    not reached its cap (which it puts down to `step_scale`, not tested here).
  - 50 features of which 5 carry the target, 20,000 rows: 0.922, 0.912, 0.934 at 4 MiB; 0.898,
    0.890, 0.910 at the default; 0.898, 0.886, 0.904 at 512 MiB (345.6 MB held). 2.6% from 4
    MiB to 64, under 1% beyond.
  - 10 features, 20,000 rows (`curve.py`; river on the same rows 0.461, 0.458, 0.486): means
    over the three seeds 0.643 at 256 KiB (37% above river), 0.569 at 4 MiB (21%), 0.512 at 8
    MiB (9%), 0.476 at 16 MiB (1.6%), 0.463 at 32 MiB (1.1% below), 0.443 at 64 MiB (5.4%
    below). Seed by seed the curve is not monotone (seed 1: 0.452 at 16 MiB, 0.475 at 32;
    seed 2: 0.431 at 32, 0.459 at 64; seed 3: 0.456 at 8, 0.505 at 16), and the spread at one
    cap is as large as the steps between 16, 32 and 64 MiB. By the test the code's comment
    the changelog names (the paired mean difference from river at most twice its standard
    error) 4 MiB fails on these three seeds (0.100 against 0.047) and 8 MiB already passes
    (0.043 against 0.076), where the changelog's three seeds pass only 32 and 64 MiB. Three
    seeds cannot place the knee between 8 and 64 MiB. (At 200,000 rows the changelog's own
    10-feature row is still falling at 64 MiB, 0.441 at 32 MiB to 0.414: there the default is
    a statement about the stream's length, about 15,000 rows of deepening, not a plateau.)
  So the default earns its bytes at the width it was chosen on and not at 2 features, on the
  owner's numbers and on these. The model guide says as much in one clause ("at 2 features
  every cap from 4 MiB up was within 3.5%") and the default does not follow it.
- Better answer: make the default a function of the width. The dimensionally consistent form
  is a budget in nodes a tree, `N(k)`, with the bytes following as
  `overhead + targets x trees x N(k) x (64 + 16k)` and 64 MiB as its ceiling. `N(k)` should
  come from the same curve measured at 2, 5, 10 and 50 features with enough seeds to place
  the knee (the three here are not enough); the two points this run fixes are `N(2)` at most
  4,368 (4 MiB) for 100,000 rows and `N(10)` between 3,744 (8 MiB) and 29,959. Failing that,
  the notice and the how-to should name the width: at 2 or 3 features write 4 MiB.
- Cost: outputs move for a default forest of few features once it passes the smaller budget;
  16 times fewer bytes a group and about a third of the per-row time at 2 features; no state
  layout change (the cap is not in the state).
- On record: the default and its basis are a recorded decision of plan entry 694 (the
  changelog's table, the comment at `amf.rs:62-79`, the how-to), and the changelog's table
  already shows the 2-feature rows flat from 4 MiB. This reopens the decision on new
  evidence: the 2-feature run at 100,000 rows with its per-row time and the uncapped forest's
  7% loss, the 50-feature run, a second set of seeds on the 10-feature curve that puts the
  knee elsewhere, and the argument that a byte figure shares out leaves against need.
- New or older: new in these commits (the default was 256 KiB at `52bab89`).

<a id="amf-03"></a>
### AMF-03: The forests' default is not held to the bank's total: a written total below 64 MiB is accepted, the first long call learns past it, and the next call is refused where a cap of the total's share would have stopped cutting and gone on

- Severity: Medium      Confidence: high
- Checked: run (`groups.py`, `total_share.py`, `total_chunk.py`, and the build-time cases in
  `capabove.2e11f39.out`, at `2e11f39`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-03).
- Where: `crates/rheon-polars/src/bank/total.rs` (`check_caps_within` reads only a written
  `max_state_bytes`; the total is tested between calls, `:322` "refuses the next chunk");
  `spec/counter.rs:154` (`model_run_cap`); `crates/rheon-core/src/amf.rs:80`.
- What the code does: a written `max_state_bytes` above `max_total_bytes` is refused when the
  bank is built ("one group cannot hold more than every group together"). The forest's
  unwritten 64 MiB is not put to that test. The total is compared with what the groups hold
  at the start of a call, so a call's own growth is not bounded by it; a forest grows by
  `2 x trees x node bytes` a distinct row (4,480 bytes at the defaults and 10 features).
- First principles: two bounds act on a forest bank and they fail differently. At its own
  cap a forest degrades gracefully: it stops cutting and goes on learning. At the total the
  bank refuses the call and learns none of it. A default per-group cap that is a sixteenth of
  the default total, and is not reduced under a smaller written total, hands every bank of
  more than `total / 64 MiB` long groups to the ungraceful bound.
- Shows up when (run):
  - `max_total_bytes = 32 MiB`, two groups of default forests, 10 features
    (`total_share.py`): the bank builds; after 4,000 rows a group it holds 35,842,452 bytes
    and the next call is refused (`bank: its groups' states would hold 35842452 bytes in all,
    above max_total_bytes of 3.3554432e7, so the bank refused the chunk and learned none of
    it. ...`). With `max_state_bytes=16,000,000` written, the same bank runs all 12,000 rows a
    group, holds 31,998,620 bytes and raises the two cap notices.
  - The same bank fed 12,000 rows a group in one call (`total_chunk.py`): learned; holds
    107,522,452 bytes against the 33,554,432 written, 3.2 times it; the next call of two rows
    is refused.
  - No total written (`groups.py`): 20 groups of 16,000 rows hold 1,342,232,520 counted bytes
    and 1,731,235,840 resident, with no refusal: one notice at half of the default 1 GiB, one
    at it, and 20 cap notices. With 1,000 long groups the same defaults count about 62 GiB (derived).
- Better answer: resolve the unwritten forest cap against the total when the bank is built:
  `min(64 MiB, max_total_bytes)` at the least, so that the written and the unwritten 64 MiB
  meet the same test; and say in the total's refusal, when the spec with the most bytes is a
  forest, that lowering `max_state_bytes` to the total's share (the how-to already advises it
  for the half-way notice, line 149) turns the refusal into a forest that stops cutting. A
  share by group count cannot be known when the bank is built; the how-to's advice ("the
  memory you have divided by the number of long groups") is the right one and belongs in the
  refusal's words too.
- Cost: a default forest under a written total below 64 MiB stops cutting at the total where
  today the bank refuses; no other output moves; wording.
- On record: that `G` groups hold `G` times the cap, that 16 full groups reach the default
  total, and that the default total only notifies until a future major release, are all
  recorded (the model guide, the how-to, plan entry 700). That the total "refuses the next
  chunk" is the notice's own wording. The unwritten default escaping the build-time test, and
  the size of one call's overshoot with a forest, were not found on record. Partly reopens
  the per-group default's size with those two runs; the between-calls test belongs to plan
  entry 700's area and is reported here only for its size with forests.
- New or older: new in these commits (at 256 KiB a default forest could not reach a total).

<a id="amf-04"></a>
### AMF-04: A forest at its 64 MiB holds 100 to 200 MB of real memory; the count leaves out 56 bytes of every node and the rounding of its two box allocations

- Severity: Medium      Confidence: medium (resident size on a shared machine; the per-node
  arithmetic is exact)
- Checked: run (`fill.py` under both builds, `groups.py`, `howto.py`), derived (the node's
  layout)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-04).
- Where: `crates/rheon-core/src/amf/regressor.rs:239-253` (`AmfRegNode`: four `u32`, a `bool`,
  six `f64`, two `Vec<f64>`), `:149-159` (`amf_reg_node_bytes`: `64 + 16k`);
  `python/rheon/polars/_bank.py:491-496` ("the live heap ... 1.1 to 2.2 times it");
  `docs/how-to/choose-a-forests-memory-cap.md:18, 127`.
- What the code does: a node is counted at `64 + 16k` bytes. In memory it is a 120-byte
  struct (the two vectors' headers are 48 bytes of it and padding 7, where the count allows
  64) and two separate heap blocks of `8k` bytes each, which the allocator rounds up (16, 48 and 80 bytes at 2, 5 and 10 features):
  152, 216 and 280 bytes against the 96, 144 and 224 counted, 1.58, 1.50 and 1.25 times. On
  top comes the node vector's spare room and, while it doubles, the old and the new copy
  together.
- First principles: the cap is the user's handle on memory, and the how-to tells the user to
  divide "the memory you have" by the number of long groups. That division is right only if
  the count tracks memory.
- Shows up when (run; resident growth less the 11.5 MB every first call costs, over the
  67.1 MB counted): at 2 features 2.65 to 2.86 times at the peak (as the trees' vectors
  double near row 34,500) and 1.77 times settled (rows 40,000 to 300,000,
  `fill_k2_default_long`); at 5 features 1.92 to 2.00 at the peak and 1.66 settled; at 10
  features 1.32. Twenty full groups at 10 features: 1.29 times (1.73 GB for 1.34 GB counted).
  The how-to's own example: 141.8 MB resident for the 75,761,476 bytes it prints. The settled
  figures sit inside the docstring's "1.1 to 2.2 times"; the 2-feature peak does not.
- Better answer: keep a tree's boxes in one flat vector of `2k` numbers a node beside the node
  array (or inline for small `k`). A node then costs `72 + 16k` real bytes against the
  `64 + 16k` counted, two allocations a node and two pointer hops a visit go away, and a split
  no longer clones two vectors. Until then, give the forests' own ratio where the cap is
  explained: about 1.3 to 1.8 times settled, up to 2.9 times while deepening at 2 features.
- Cost: none in the saved state if the flat layout is written out in today's order; fewer
  bytes and less time a row; outputs do not move.
- On record: the earlier review's [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) is this class for small groups, and [TREE-09](REVIEW-2026-12-11.md#tree-09)'s last
  sentence proposed a shared box arena for another reason. The docstring's range was measured
  "on arm64 at each kind's fullest state". Not a reopened decision.
- New or older: the layout is at `47f0246` and `52bab89` too; it matters at 64 MiB a group
  where it did not at 256 KiB.

<a id="amf-05"></a>
### AMF-05: A forest saved at its cap by the `52bab89` build raises the cap notice again after a load, because the restore shim is keyed on a schema number that did not change

- Severity: Low      Confidence: high
- Checked: run (`loadnotice.py`, `loadcap.py`: a `52bab89` state against a `2e11f39` state)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-05).
- Where: `crates/rheon-core/src/amf/regressor.rs:1166-1167`
  (`if s.schema_version < 74 { m.cap_warned = m.any_tree_at_cap(); }`);
  `crates/rheon-core/src/lib.rs:1348` (`SCHEMA_VERSION = 74` at `2e11f39`, and 74 at `52bab89`
  too, line 1347 there).
- What the code does: the latch that stops a second notice is new and is written only when
  set. A state from before it has none, and the shim that would infer it from the trees runs
  only for schema numbers below 74. The `52bab89` build already writes 74.
- Shows up when: `st_52bab89_1m.bin` (a forest at a written 1 MiB cap) loaded at `2e11f39`
  under the same cap: one notice on the first learned row. `st_2e11f39_1m.bin`: none.
- Better answer: infer the latch whenever the field is absent and a tree is at its budget
  under the cap now in force (the field is skipped when false, so "absent" and "false" read
  the same and the inference is harmless for a new state not at its cap); or step the schema
  number with the field.
- Cost: none; one notice fewer on the first row after such a load.
- On record: the changelog says the latch is kept "so resumed runs do not warn twice" and
  names schema 73; both kinds are recorded as unreleased, so only development states are
  affected. Not a reopened decision.
- New or older: new in these commits.

<a id="amf-06"></a>
### AMF-06: Whether a forest is full cannot be read from a run: no output field, one warning a group with nothing to count them by, and three stale sentences around the cap

- Severity: Low      Confidence: high
- Checked: run (`notice.py`, `groups.py`), read
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#amf-06).
- Where: `crates/rheon-polars/src/stream.rs:4576-4582`, `stream/state_cap.rs:277-290`;
  `crates/rheon-core/src/model.rs:1535-1541`; `crates/rheon-polars/src/spec/amf.rs:39, 68`;
  `bank/refusals.rs:454-457`.
- What the code does and what shows:
  - No output field says a forest has stopped cutting, and `total_bytes()` is bank-wide. A
    run that drops its warnings, or a state loaded later, has no way to ask (the latch is in
    the state but not exposed).
  - The notice is one Python warning a forest. 40 groups reaching their caps give 40
    warnings, 20 in one call in `groups.py`, each differing only in the group's name. A bank
    of thousands of groups gives thousands.
  - The notice counts the bytes held, not the budget: "the forest at 18512 of the 20000 bytes
    max_state_bytes allows" for a forest that is full (a tree's node count is odd, and the
    budget is divided before it is rounded). A reader takes 18,512 of 20,000 for room left.
  - `model.rs:1535-1538` documents `take_state_warning` as raised "past half of its cap"; the
    forests raise it at the cap. `spec/amf.rs:39, 68` still say "default 256 KB". The
    refusal arm built for forests carries "Reduce n_estimators or set max_nodes", which the
    load refusal never prints (it prints "Load it with max_state_bytes of at least ...").
- Better answer: an optional output field (nodes held, or a flag) or a per-group reading of
  the latch; one notice a call naming the count of groups and the first few; "a tree holds
  its N nodes" in place of the byte pair, or both; correct the three sentences.
- Cost: wording; an optional output field is a new surface for the owner to name.
- On record: the stale "256 KB" comments were already noted by the earlier reading pass of
  `2e11f39`. The rest not found on record. Not a reopened decision.
- New or older: new in these commits.

### AMF: what was read and run

Area `forest-cap`. Plan entry 694 (commits `636748c`, `b27fd1e`) and how the forests' cap sits
under plan entry 700's bank total (`c96b831`). All script names below are relative to this
area's scratch folder, `scratch/ext-forest-cap/`; each run's output is beside its script as
`<name>.52bab89.out` or `<name>.2e11f39.out` (re-implementation scripts write `<name>.out`).

**Read closely at `2e11f39`:** `crates/rheon-core/src/amf.rs` (all), `amf/regressor.rs` (all of
the tree, the forest, the cap and the restore paths), the cap arms of
`crates/rheon-polars/src/stream.rs:4576-4582`, `stream/state_cap.rs:277-290, 505-520`,
`bank/refusals.rs:454-492`, `bank/total.rs:1-330`, `spec/counter.rs:154`, `spec/amf.rs`,
`python/rheon/_spec_amf.py`, `docs/how-to/choose-a-forests-memory-cap.md`, the two changelog
entries of plan entry 694, the model guide's paragraph "The cap", and the record of the work
(`docs/records/DELEGATION-2026-12-11.md` section 6.2 and its list of owner-owned decisions).
**Skimmed:** `amf/classifier.rs` (the growth test at `:281-288` and the cap paths, which mirror
the regressor's), `crates/rheon-core/src/model.rs:1520-1640`, `ensemble.rs:566`,
`stream/any_restore.rs:98-103`, rule 5 of the repository's rules file (its lines 110-131),
`docs/records/STATE-CONTINUATION.md`,
`crates/rheon-polars/tests/state_cap_contract.rs` (header). **Not reached:**
`amf/cap_tests.rs` and the other Rust tests (read no further than their names; they cannot be
run here, see below); the ensemble-member path of `try_set_state_cap`, which no Python builder
reaches.

**Run, through the Python API, under the `52bab89` and the `2e11f39` builds side by side:**
rows to full, held bytes, resident memory and per-row time at 2, 5 and 10 features (`fill.py`);
the notice (`notice.py`, `loadnotice.py`); save under each build and load under `2e11f39` at
the default, a smaller and a larger cap (`loadcap.py`, `load_small_old.py`); chunk invariance,
weight-0 rows and determinism at the cap (`chunkinv.py`); the error-against-cap curve at 10
features with river 0.26.1 on the same rows (`curve.py`, `river_ref.py`); the how-to's example
(`howto.py`); width 2 and 50 (`width.py`); groups under the bank total (`groups.py`,
`total_share.py`, `total_chunk.py`); a cap raised after the forest stood at it (`raise_cap.py`,
`raise_cap64.py`, `raise_dose.py`, `raise_fresh.py`); a stream whose features' range moves
(`moved_lib.py`); the classifier (`clf.py`); timing (`timing.py`). The earlier findings' own
scripts for [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) and [BANK-04](REVIEW-2026-12-11.md#bank-04) were run under both builds (outputs `earlier_*.out`).

**Re-implemented** (`mondrian.py`, a pure-Python regressor tree written from
`amf/regressor.rs`: learn, predict, prune by split time or breadth-first, a finite lifetime, a
budget that keeps the smallest split times, and a variant that cuts a leaf inside its box):
`prune_exact.py`, `budget_error.py`, `budget_error_streams.py`, `raise_reimpl.py`. The
library's own numbers on the same streams (`moved_lib.py`, `step_scale="absolute"`) agree with
the re-implementation's to within seed spread, which is the check on it.

**Could not do, and why.** The repository's own tests were not run, since they start `cargo` and no build tool was used. Only the x86-64 Linux build was available, so the changelog's arm64 timings
could be compared in direction only; the machine was shared with other work (load average 4 to 29), so every time below is "this run, shared machine". The split-time pruning of
plan entry 694 has no caller a Python user can reach (see "Checked and found sound"), so it
was tested by re-implementation, not by a run of the library.

#### The facts asked for, in one place

*What the default is and what it caps.* `AMF_DEFAULT_STATE_BYTES = 64 << 20`
(`amf.rs:80`), per group and per spec, for all targets and trees together. It caps the count
`64 + 48 a target + 16 a tree + nodes x (64 + 16k)` bytes (`56 + 16k + 8C` a classifier node),
not memory ([AMF-04](#amf-04)). The code's comment gives the basis (`amf.rs:62-79`): the smallest power of
two at which ten trees' tail error came within seed noise of river's on the record's
10-feature streams.

*What happens at the cap.* `can_grow = nodes.len() + 2 <= max_nodes`
(`amf/regressor.rs:337`, `amf/classifier.rs:281`). A tree at its budget draws no more split
times; every node on a row's path still takes the row into its mean, its box and its
aggregation weight (`regressor.rs:396-397`, `:275-300`), so the forest goes on learning in the
nodes it has. Nothing is refused and no row is withheld.

*Rows to full, held bytes, memory* (`fill.py`, run under both builds; ten trees, one target,
every row distinct):

| features | node bytes | nodes a tree at 64 MiB | row of the last cut, `2e11f39` default | `52bab89` default (256 KiB) | counted bytes when full | resident growth: peak, settled |
|---|---|---|---|---|---|---|
| 2 | 96 | 69,904 | 34,952 | 136 | 67,108,594 | 189 to 203 MB, 129 to 132 MB |
| 5 | 144 | 46,603 | 23,302 | 91 | 67,110,691 | 140 to 146 MB, 122 to 123 MB |
| 10 | 224 | 29,959 | 14,980 | 58 | 67,111,626 | 100 MB, 100 MB |

The `52bab89` build given a written 64 MiB is full on the same rows and holds the same bytes
(four more, the written cap). Each distinct row adds exactly two nodes a tree until the row of
the last cut. Resident growth includes about 11.5 MB that the first call costs whatever the
model (read off the `52bab89` default runs, whose forests hold 261 KB).

*Per-row time* (`timing.py`, `2e11f39`, best of three, shared machine, microseconds a row). At
the default and 2 features: 48 over the first 1,000 rows, 83 to 142 between rows 5,000 and
35,000, 115 to 126 once full. At 10 features: 87, then 141 to 165, then 103 to 111 once full.
Under a written 256 KiB: 10 to 16 after the first thousand rows at either width. The changelog
gives 1.9 to 4.6 against 16.8 to 22.1 at 200,000 rows on arm64: the same direction and order
(7 to 10 times here).

*The notice* (`notice.py`). One `ReadinessWarning` for each forest (each group of each spec;
one for two targets), raised by the call that learned the row of the first tree's last cut:
`spec "f": a tree of the forest reached its node budget, with the forest at 67108592 of the
67108864 bytes max_state_bytes allows, and stops cutting: it goes on learning in the nodes it
has, but grows no deeper. Raise max_state_bytes, or lower n_estimators, to let the trees deepen
on a long stream.` None under a `max_nodes` below the byte budget; none at `52bab89`.

*Whether "full" can be read.* Not from an output column: the fields are `pred_<t>`,
`resid_<t>`, `weight_sum`, `settled_frac`, `withheld_reason` (and `class`, `p_<c>` for the
classifier). Only the one-time notice and the bank-wide `total_bytes()` say it ([AMF-06](#amf-06)).

*The load, as run* (`loadcap.py`, `loadnotice.py`, `load_small_old.py`; forests of 5 features
saved after 3,000 rows):

| state written by | cap written at the save | held bytes | loaded at `2e11f39` under | result |
|---|---|---|---|---|
| either build | 64 MiB or none (`2e11f39`) | 8,638,832 | none, 64 MiB, 256 MiB, the file's own specs | loads; the next 3,000 rows equal the saving build's own continuation to the bit |
| either build | the same | 8,638,832 | 128 KiB, 1 MiB | refused |
| either build | 1 MiB (forest at its cap) | 1,047,152 | 1 MiB, the file's own specs | loads; continues to the bit; the `52bab89` file raises the cap notice on the first row ([AMF-05](#amf-05)) |
| either build | 1 MiB | 1,047,152 | none, 64 MiB, 256 MiB | loads and deepens (1.05 MB to 6.26 MB in 3,000 rows); not the saving run's continuation |
| either build | 1 MiB | 1,047,152 | 128 KiB | refused |
| `52bab89` | none (the old 256 KiB default; forest at its cap) | 260,912 | none, 64 MiB, 256 MiB, the file's own specs | loads and deepens (263,011 to 2,278,435 bytes in 3,000 rows); largest difference from the `52bab89` build's own continuation 0.525 |
| `52bab89` | none | 260,912 | 128 KiB | refused |

The refusal, exactly: `ValueError: state file: spec "f": its forest holds 8638832 bytes in the
state file, above max_state_bytes of 1048576. Load it with max_state_bytes of at least 8638832:
the cap is a setting of the run, not of the fit, so the state goes on under it.` Under the
`52bab89` build the same two loads under 128 KiB succeed with no notice and leave a forest of
130,535 bytes (pruned breadth-first). A differing `max_state_bytes` alone is not a spec
mismatch at either build.

*What the records say about that load.* Rule 5 of the repository's rules file (lines 110-131
of the file at the repository's root) puts "it loads" in the
tier it calls "always, with no exception possible"; `docs/records/STATE-CONTINUATION.md` lists
the recorded exceptions to continuation and none of them names the forests or plan entry 694
(searched for `amf`, `forest`, `694`: no entry); the header of
`crates/rheon-polars/tests/state_cap_contract.rs` states the cap contract as "a state saved
under one goes on under another, one past the caller's is refused at the load in the cap's own
words"; the package's version is 2.1.0, so the rule's allowance for states from before 1.0 is not in
play; the changelog says that the earlier behaviour "pruned every tree breadth-first and silently",
that "a load under a cap below the forest's bytes is refused" and that "no released state
holds a forest (both kinds are unreleased)". Those are the texts and the runs.
Whether a state that loaded (pruned) at `52bab89` and is refused at `2e11f39` is within rule 5
is the owner's to judge; this file takes no position.

### AMF: earlier findings this change bears on

- **[TREE-09](REVIEW-2026-12-11.md#tree-09)** (at the default cap the partition is fixed by roughly the first 90 rows):
  **partly fixed**, now measured. *The size:* the row of the last cut moved from 136, 91 and
  58 (2, 5 and 10 features, `52bab89` default) to 34,952, 23,302 and 14,980 (`2e11f39`
  default), and equals the `52bab89` build's under a written 64 MiB (`fill.py`, both builds).
  The earlier arithmetic (about 23,300 at 5 features) was right. *The mechanism:* unchanged
  (`amf/regressor.rs:337`); a full forest cannot follow features whose range moves. Run at
  `2e11f39` (`moved_lib.py`: 5 features, 5 trees, a cap of 2,001 nodes a tree, 12,000 rows,
  the first third with two features below 0.3, three seeds): tail RMSE 0.784, 0.771, 0.786
  capped against 0.260, 0.267, 0.265 with the cap never reached; on the steady stream 0.285,
  0.285, 0.300 against 0.228, 0.236, 0.228. The `52bab89` build under the same written cap
  gives the same numbers as `2e11f39` on every run compared (`curve.py`, `chunkinv.py`).
  *The remedy:* new evidence qualifies it. The earlier finding proposed a budget that keeps
  the smallest split times. Reproduced (`budget_error.py`, mean of three seeds, tail RMSE):

  | stream | nodes a tree | stop at the budget (the library) | keep the smallest split times | no budget |
  |---|---|---|---|---|
  | steady | 201 | 0.463 | 0.531 | 0.263 |
  | steady | 2,001 | 0.302 | 0.348 | 0.263 |
  | range moves after a third | 201 | 0.881 | 0.604 | 0.297 |
  | range moves after a third | 2,001 | 0.802 | 0.396 | 0.297 |

  The split-time budget cuts the error by a third to a half when the range moves and costs
  about 15% on a steady stream: it spends its nodes evenly over the whole range seen, where stopping at the
  budget happens to spend them where the first rows fell, which on a steady stream is where
  all rows fall. Neither rule is better everywhere, so [TREE-09](REVIEW-2026-12-11.md#tree-09)'s "better answer" should read
  as an option for moving streams, not as a replacement; the record leaves a runtime collapse
  for the owner's sign-off, and these numbers are the trade. (The online split-time budget
  was also checked equal, node for node, to pruning an unbounded tree by split time.)
- **[BANK-04](REVIEW-2026-12-11.md#bank-04)** (a default left out is pinned by the state for some settings and re-read from
  the code for others): **stands**, with a new instance. Its scripts give identical output
  under both builds (`earlier_bank04_defaults.*.out`, `earlier_bank04b.*.out`: the load is
  refused when `ridge=1e-6`, `min_settled_frac=0.0`, `drift_delta=0.5`, `resid_autocorr_lag=1`
  or `average_eta=1.0` is spelled out, accepted for the others). The forests' cap is a default
  re-read from the code at the load: a `52bab89` state saved with no cap written loads at
  `2e11f39` under 64 MiB with no notice and does not continue as it would have (263,011 to
  2,278,435 bytes in 3,000 rows; largest difference in a prediction 0.525; `loadcap.py`).
  `STATE-CONTINUATION.md` has an entry for the analogous re-read of a refit budget (its
  eleventh) and none for the forests; the changelog's ground is that no released state holds
  a forest. Whether that needs an entry is the owner's to judge. Under [AMF-01](#amf-01) such a state
  also does not deepen as a new forest would.
- **[MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01)** (the count the total enforces is far below what a group holds): **stands**. Its
  script under both builds (`earlier_mem01_cap_vs_rss.*.out`, 25,000 small groups, 31.6 MiB
  counted): resident gain 173.0 MiB at `52bab89`, 173.7 MiB at `2e11f39`, 5.5 times both. For
  the forests the ratio is 1.3 to 2.9 ([AMF-04](#amf-04)); nothing in these commits changes what is
  counted.
- **Other earlier findings citing the forests' code:** the earlier reading pass's note that
  `spec/amf.rs:39, 68` say "default 256 KB" stands ([AMF-06](#amf-06)). None other found that these
  commits touch.

### AMF: the changes' own claims, tested

- "Loads at or above `state_bytes()` continue to the bit" (changelog, plan entry 694):
  `loadcap.py`, twelve such loads of states not at their cap and four of states at their cap
  under the same cap: **held**.
  A state at its cap loaded under a larger cap deepens, as intended, and is then not the
  saving run's continuation.
- "Loads past the active cap ... are refused cleanly in the cap's words": `loadcap.py`,
  `clf.py`, every such load (nine and one): **held**; message quoted above.
- "A one-time state-cap notice on the exact row a tree first reaches its byte-cap node
  budget": `fill.py`, `notice.py` at one row a call: **held** (rows 34,952, 23,302, 14,980).
- "So resumed runs do not warn twice": `loadnotice.py`: **held** for a state written at
  `2e11f39`; **did not hold** for one written at `52bab89` ([AMF-05](#amf-05)).
- "Normal runtime predictions and weights are bit-identical": every run at a written cap
  compared across the two builds (`curve.py`, `chunkinv.py`, `fill.py` at 64 MiB, the saved
  state bytes): **held**.
- "Explicit `try_set_state_cap` pruning now drops cuts in reverse split-time order ... while
  recomputing exact CTW subtree weights": **could not test by a run** (no Python path reaches
  it); reproduced as exact (`prune_exact.py`, below).
- "A forest saved with no cap given ... loads under the new default and goes on deepening past
  256 KiB": `loadcap.py`: **held** in bytes; the deepening is a quarter of a free forest's and
  the error does not follow ([AMF-01](#amf-01)).
- The rows-of-deepening figures (69,904 nodes and about 35,000 rows at 2 features, 29,959 at
  10; the how-to's table): `fill.py`: **held** exactly.
- "About 1.9 KB a distinct row for ten trees of two features and 4.5 KB for ten features":
  1,920 and 4,480 bytes a row measured (`fill.py`): **held**.
- The how-to's example output (0.710, 0.531, 0.501, 0.435 and "75,761,476 bytes"): `howto.py`:
  **held** to every digit, with four notices.
- "5 trees beat 10 at 4 MiB; 10 beat 5 at 32 MiB" (how-to): `curve.py`, three seeds: 0.532
  against 0.569, and 0.463 against 0.486: **held**.
- The error against river at 10 features after 20,000 rows ("60% above at 256 KiB, 8% above at
  16 MiB and 3% below at 64 MiB"): `curve.py`, `river_ref.py`, three seeds: 37% above, 1.6%
  above, 5.4% below. **Held in shape**; the sizes are within the seed spread, which is wide
  ([AMF-02](#amf-02)).
- "At 2 features every cap from 4 MiB up was within 3.5%": `width.py`: **held** (within 0.5%
  between 4 MiB and 64 MiB; a cap never reached is 7% worse, which the sentence does not
  cover).
- "16 such groups reach the default 1 GiB": `groups.py`, 20 groups: the half-way notice and
  the notice at 1 GiB both raised on the way to 1.34 GB: **held**.
- Per-row time, 2.9 against 18 microseconds on arm64: `timing.py`: **held in direction**
  (10 to 15 against 100 to 165 here, shared machine).
- "The cap is a bound, not an allocation: a forest holds only the nodes its rows have cut":
  `fill.py`, `clf.py` (the classifier at 2 features held 6.6 MB after 60,000 rows and never
  filled): **held** for the count; resident memory is not returned after a peak ([AMF-04](#amf-04)).

### AMF: checked and found sound

- **Pruning by split time is exactly a shorter-lifetime Mondrian** (reproduced,
  `prune_exact.py`). A tree pruned by the order of `time_prune_order` (`amf.rs:154-192`) to
  50%, 10% and 1% of its nodes equals, in every number of every node (means, weights, boxes,
  aggregation weights) and in its predictions, the tree grown on the same rows and draws with
  the lifetime set at the first dropped split time: true for all four trees tried. The
  argument: both trees make the same draws in the same order as long as a row's path stays
  inside the kept nodes, and a kept node's statistics never depend on what happens below it;
  the bottom-up recomputation of `log_weight_tree` (`regressor.rs:480-490`) is the same
  recursion the online update runs. Ties: `SplitKey` orders by `f64::total_cmp` and then by
  the lower node index (`amf.rs:116-142`), so the order is total and deterministic; the loop
  `while order.len() + 2 <= target` keeps the node count odd. Two limits: the equality holds
  for a tree that was never at its cap (afterwards boxes have grown without the draws a
  longer-lived tree would have made), and no Python builder or bank setting reaches this code
  (its one caller outside tests is the ensemble member's cap, `ensemble.rs:566`; the record
  keeps the prune surface internal as an owner-owned decision), so no user's forest is pruned
  at `2e11f39`.
- **What pruning costs in error** (reproduced, `budget_error.py`; forests grown on 6,000 rows,
  scored on 2,000 new ones, seeds 1 to 3): full 0.284, 0.301, 0.304; pruned by split time to
  a half 0.292, 0.313, 0.321 and to a tenth 0.363, 0.408, 0.437; pruned breadth-first (the
  `52bab89` rule) to a half 0.298, 0.317, 0.327 and to a tenth 0.370, 0.413, 0.438; a forest
  that stopped at that budget instead 0.292, 0.311, 0.316 and 0.323, 0.358, 0.368. Split-time
  order is 1 to 2% better than breadth-first, and on a steady stream a forest that stopped at
  the budget is as good at a half and better at a tenth than either pruning.
- **Chunk invariance at the cap** (run, `chunkinv.py`, both builds, identical): outputs and
  saved state bytes equal across seven chunkings (one call, one row a call, sevens, and
  splits one row either side of the fill row) for a plain stream, a weight column with
  weight-0 rows on the rows around the fill, three groups, and groups with weights. Dropping
  the weight-0 rows leaves every other row's prediction unchanged. The classifier through its
  cap: one call equals one row a call. A repeated run is identical.
- **The refusal's wording** names the spec, the bytes held, the cap given and the least cap
  that loads; the build-time refusals for a cap above the total and for a cap below one root
  node a tree (`max_state_bytes (1000) is below the 1712 bytes one root node a tree needs`)
  are exact in their arithmetic (run, `capabove.2e11f39.out`).
- **The growth test** admits a cut only when both children fit (`nodes.len() + 2`), so a
  forest never holds more than its cap in counted bytes: the notice's own figure for a full
  forest was 67,107,152 to 67,108,592 of 67,108,864 (run; `total_bytes()` reads two to three
  thousand bytes more, for the rest of the group's state).
- **The how-to's arithmetic** (node bytes, nodes a tree, rows of deepening) matches the code's
  constants and the runs.

### AMF: leads not confirmed

- **A larger default for wide inputs.** The derivation under [AMF-02](#amf-02) says wide inputs need the
  most leaves and get the fewest. The one wide run (50 features, 5 active) showed under 1%
  from 64 MiB to 512 MiB at 20,000 rows. Not supported on that stream; a stream where all 50
  features carry the target was not run.
- **A rule between the two budgets.** For [TREE-09](REVIEW-2026-12-11.md#tree-09): fold the latest split only when a row falls
  outside the root's box (so a steady stream keeps the library's rule and a moving one gets
  the split-time rule). Not tried.
- **The transient copy at a cap change.** `try_set_state_cap` (`regressor.rs:822`) and the
  save path clone the whole forest; at 64 MiB a group that is a second copy while it lasts.
  Read only; not measured, and the first has no Python caller.
- **Memory after groups close.** Whether resident memory falls when full forests are dropped
  was not measured.
- **The classifier's memory and time at the cap** were run at 10 features only up to 46.8 MB
  (it did not fill in 20,000 rows); its rows to full on a stream with impure leaves throughout
  were not measured.
- **The repository's Rust tests for the cap** (`amf/cap_tests.rs`) were not run (they need
  `cargo`) and not read closely.

<a id="area-kish"></a>
## The trees' weights (KISH)

*7 findings; plan entry 695.*

<a id="kish-01"></a>
### KISH-01: The split schedule waits for the leaf's whole-life Kish size to grow by `grace_period`; under weights that grow with time it stops for good, and the tree never splits again

- **Severity / Confidence:** High / high on the mechanism and the numbers, medium on how often users weight this way
- **Checked:** run (`decay.py`, `decay2.py`; builds `52bab89` and `2e11f39` side by side), derived (the limit `2 tau`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-01).
- **Where:** `hoeffding_tree_regressor.rs:868-880`, `hoeffding_tree_classifier.rs:2236-2246`; the same form in `hat/classifier.rs:1478-1498`, `hat/regressor.rs:859-870`, `arf/classifier.rs:1048-1061` (core-only); AMRules' `n_min` at `amrules.rs:554`.
- **What the code does:** Under `merit_preprune` (the default) a leaf is offered for a split when `kish_n(all rows the leaf has observed) - last_split_attempt >= grace_period`; a failed attempt sets `last_split_attempt` to the current Kish size, and a Kish size that falls pulls `last_split_attempt` down with it. So an attempt needs the Kish size of everything the leaf has ever seen to rise by 200 since the last attempt.
- **First principles:** `grace_period` rations a cost (an attempt scans every observer) and should release an attempt when enough new evidence has arrived since the last one. The Kish size of the whole leaf is the right `n` for the Hoeffding bound of the leaf's weighted means (the exponent of the bound for `sum w Z / sum w` is `2 n eps^2 / R^2` at that `n`), but it is not a count of new evidence: it is not additive over rows and need not grow. With weights `w_t = exp(t / tau)`, `W ~ tau e^{t/tau}` and `sum w^2 ~ (tau/2) e^{2t/tau}`, so the Kish size tends to `2 tau` and stops. A leaf then gets at most `floor(2 tau / grace_period)` attempts in its life, all in its first few `tau` rows, and none afterwards whatever the data do. The trees have no decay or window of their own (the builders refuse `half_life` and `lam`), and the guide's own example of unequal weights is "a decayed stream", so growing weights are the one way a user can make a tree favour recent rows.
- **Shows up when:** Defaults, a weight column that grows with time. Script: 14,000 rows, 3 features, no signal until row 6,000, then a clear step on one feature; `w_t = exp(t / tau)`. Kish size of the stream: 600.0 from row 6,000 at `tau = 300`, 1,990 to 2,000 at `tau = 1000`.

  | | `52bab89` | `2e11f39` |
  |---|---|---|
  | regressor (mean leaf), `tau = 300`: first split; tail RMSE rows 10,000 to 13,999 | row 9,750; 0.590 | never (1 leaf, `last_split_attempt` 400.1); 1.573 |
  | regressor, `tau = 1000` | row 6,100; 0.582 | never (`last_split_attempt` 1,802.9); 1.572 |
  | regressor, `tau = 5000` (Kish size still rising) | 3 leaves; 0.584 | 3 leaves; 0.584 |
  | regressor, unit weights | row 6,400; 0.584 | row 6,400; 0.584 |
  | classifier, `tau = 300`: first split | row 9,750 | never |
  | classifier, `tau = 1000` | row 6,700 | never |

  (noise sd 0.5; a tree that never splits scores the step's spread, 1.57). The older build's bound already used Kish sizes, so its splits at rows 6,100 to 9,750 show that the test passes when it is run; in the newer build it is never run. The classifier's tail error is hidden by its naive Bayes leaf here (0.070 with one leaf against 0.047 to 0.076), but it too stays at one leaf. A single very heavy row has the same effect on the schedule (one row of weight 1,000 at row 150 of 12,000 unit rows: regressor first split at row 2,400 under `52bab89`, none under `2e11f39`); there the bound itself would refuse a split, so the schedule's silence costs nothing, and the case is given only to show the mechanism.
- **Better answer:** Release an attempt on the Kish size of the rows since the last attempt, `(W - W_at)^2 / (W2 - W2_at) >= grace_period`, with `W_at`, `W2_at` the leaf's observed sums at its last attempt; leave the bound's `n` as it is. Under unit weights this is the row count since the last attempt, to the bit (both differences are the same integer); under any constant scale it is unchanged; a zero-weight row adds nothing; under growing weights the newest `m` rows have Kish size near `m` while `m` is well below `tau`, so attempts come about every `grace_period` rows, the cost the option was made to ration; after a heavy row the later rows count as themselves and the bound, not the schedule, decides. It needs the tolerance of [KISH-03](#kish-03) at the comparison.
- **Cost:** One more number a leaf (8 bytes) in each tree that keeps `last_split_attempt`; a layout change, so a schema number of its own (see [KISH-02](#kish-02)). Output-moving for unequal weights only; unit-weight outputs do not move.
- **On record:** The changelog entry records the clamp ("`last_split_attempt` clamped on non-monotone Kish drops") as the answer to a Kish size that falls. No record considers a Kish size that stops rising.
- **New or older:** New at `2e11f39` (introduced by plan entry 695; under `52bab89` the schedule read raw weight, which grows without bound under such weights).

<a id="kish-02"></a>
### KISH-02: Schema 74 names two tree layouts: a tree state written by `52bab89` is refused as "damaged" (regressor) or loaded onto the wrong schedule without a word (classifier)

- **Severity / Confidence:** Medium / high (only builds that were never released wrote such states; Low if none exists outside the development tree)
- **Checked:** run (`xsave.py` under each build, `xload.py` under `2e11f39`; states of `47f0246` and of `52bab89` loaded by `2e11f39`), read
- **At `2e0494b` (update of 2026-12-13, run):** Stands, changed in size (wider). See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-02).
- **Where:** `lib.rs:1348` (`SCHEMA_VERSION = 74`); `hoeffding_tree_regressor.rs:1471-1490` (`if s.schema_version < 74 { ... lf.stats_w2 = lf.stats.n ... }`), `:1094-1098` (`has_shape` wants `stats_w2 > 0` in a leaf that has weight); `hoeffding_tree_classifier.rs:2355-2366` (`if s.schema_version < 74 && m.cfg.merit_preprune`); `CHANGELOG.md:331-360`; `docs/records/STATE-CONTINUATION.md:1715-1752`.
- **What the code does:** `47f0246` writes schema 73. `52bab89` writes schema 74 (raised for plan entry 596) with the tree layout unchanged: its tree states are byte for byte the size of `47f0246`'s. Plan entry 695 then added `stats_w2` to a regressor leaf and `resid_w2` to a linear leaf, and changed what `last_split_attempt` means in both trees, without raising the number: its commit keeps 73 on its own branch and the merge lands on 74. The loaders translate the older layout only when the file says less than 74.
- **First principles:** A schema number is the only thing a loader has to tell which layout it is reading; rule 5 says to raise it on any layout change. A file that says 74 is now one of two layouts and the loader assumes the newer.
- **Shows up when:** 26 tree states (6 regressor and 7 classifier configurations, unit and lognormal weights, saved after row 2,000 of 6,000) written by each older build and loaded by `2e11f39`:

  | written by | offered | refused | loaded | continue bit for bit as `2e11f39`'s own uninterrupted run |
  |---|---|---|---|---|
  | `47f0246` (schema 73) | 26 | 0 | 26 | 12 (10 of the 13 unit-weight cases, and the 2 river-mode cases at lognormal weights) |
  | `52bab89` (schema 74, older layout) | 26 | 12 | 14 | 2 (the river-mode classifier) |

  Every regressor state of `52bab89` is refused with "it is damaged, since its trees have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input", unit weights included: `stats_w2` deserializes to its default 0, the seeding is skipped because the file says 74, and `has_shape` rejects the leaf. The file is not damaged. Every classifier state of `52bab89` under `merit_preprune` loads, and continues as neither build does: at unit weights 3,000 of 4,000 later rows differ from `2e11f39`'s own run (default configuration, max difference in a probability 0.62; 0.94 with a naive Bayes leaf) and 2,999 from `52bab89`'s. The cause is visible in the reloaded state: `last_split_attempt` is still on the old total-weight scale, (1048.84 of total 1209.84, observed 361.0) and (751.16 of 790.16, observed 239.0); the first row clamps it to the observed Kish size, and the leaf waits a full grace period from there (next attempt at 561 observed rows, not 400).
- **Better answer:** Give the layout its own number (75), make both loaders' conditions `< 75`, and name the trees in the `SCHEMA_VERSION` comment. A state that says 74 then loads through the same seeding as a 73 state, which is right for both. If states of the builds between the two merges are to be unsupported instead, refuse them by saying so, not as damage, and do it for the classifier too.
- **Cost:** A version number; by the project's own note under rule 5 a raise regenerates no fixture. No output moves.
- **On record:** The sixty-fourth exception says the layout change is "landing in schema 74", that "Schema 73 was never released, so no user's file is of it", and that the kept `v73/` sets "were frozen when schema 74 landed for the breaks' factor ..., before 695 merged". So the record knows that 74 existed before this layout did, and treats a state of that window as not existing; it does not say what the loader does with one. The changelog's own entry disagrees with itself on the number: "seeded from `n` when upgrading `v72` states" and, eight lines on, "a state of 73 or before loads with `stats_w2` and `resid_w2` seeded"; the entry above it still calls 73 the unreleased schema of its own field; the commit of plan entry 695 says it keeps 73. What is true: the code seeds every state below 74, 73 included; no file of schema 74 written before the merge of plan entry 695 is handled.
- **New or older:** New at `2e11f39`.
- **The lead's note:** Run again with a script of the lead's own (`lead_kish.py`, under [The lead's scripts](#the-leads-scripts)). A regressor state of `52bab89` is refused by `2e11f39` with the words quoted above; states of `47f0246` and of `2e11f39` load and continue bit for bit. For the classifier, on a stream whose tree splits after the save, a state of `52bab89` loaded by `2e11f39` continues as neither build's own run: 573 of 4,000 later rows differ from each, by up to 0.41. A state of `47f0246` continues bit for bit as the newest build's own run. The catalogue's count of the refusal is filed as HARD-02.

<a id="kish-03"></a>
### KISH-03: The grace-period comparison is an exact `>=` on a rounded quotient, so a constant weight of 0.1 on every row moves split attempts and grows a different tree; the documented scale invariance holds for powers of two only

- **Severity / Confidence:** Medium / high
- **Checked:** run (`slip.py`, `slip2.py`, `sched.py`, `inv.py`; `52bab89` and `2e11f39` side by side), reproduced (the quotient in numpy)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-03).
- **Where:** `hoeffding_tree_regressor/qo.rs:115-123` (`w * (w / w2)`); `hoeffding_tree_regressor.rs:872`, `hoeffding_tree_classifier.rs:2240` (`(n_obs - last_split_attempt) >= grace_period`); the statements at `python/rheon/_spec_tree.py:125-127`, `:446-448`, `:482-484` ("multiplying every weight by a constant moves no split"), the guide's "rescaling every weight by a constant leaves every split attempt ... invariant", and the changelog's "now bit-identical under arbitrary constant weight scaling".
- **What the code does:** With every row at weight `c`, the Kish size after `k` rows is `k` in exact arithmetic. In doubles `W (W / W2)` is `k` to the bit when `c` is a power of two or a small integer, and off by about `1e-13` to `3e-11` otherwise (numpy, `k` = 200 to 1,000: `c = 0.3` gives `200 - 1.2e-12`; `c = 0.1` gives `200 + 1.4e-13`, then `1000 - 1.1e-11`). The default `grace_period` is the integer 200, so the comparison sits exactly on the value the quotient is rounding around, and the attempt comes at row 200 or row 201 by the last bits.
- **First principles:** A test for "enough evidence" should not turn on the rounding of a quantity that is equal to the threshold by construction. The change's stated purpose is that a constant factor on the weights changes nothing.
- **Shows up when:** A constant weight that is not a power of two (the plainest case: a weight column of 0.1), default `grace_period`. 6,000 rows, against the same stream at unit weights, build `2e11f39`:

  | constant weight | regressor (mean leaf): leaves, max difference in an output | classifier (defaults): leaves, max difference in a probability |
  |---|---|---|
  | 1 | 12 | 3 |
  | 0.5, 2 | 12, 0 (bit for bit) | 3, 0 (bit for bit) |
  | 3, 7, 100 | 12, 8.9e-16 | 3, 4.2e-15 |
  | 0.1 | 12, 1.83 | 4, 0.907 |
  | 0.3 | 12, 1.83 | 3, 0.629 |
  | 1/3 | 13, 1.83 | 4, 0.907 |
  | 0.001 | 12, 8.9e-16 | 4, 0.907 |

  The root's `last_split_attempt` read from the state after 200 rows is `200.0` at weight 1 and still `0.0` at weights 0.1 and 1/3 (both trees) and 0.3 (regressor): the attempt did not happen at row 200; after 201 rows it reads `200.99999999999986`. With `grace_period = 200.5`, so that no row lands on the threshold, every weight above agrees with unit weights to 1.6e-15 (regressor) and 7.3e-14 (classifier) and the trees are the same; with 50 and 50.5 the same holds. So the tie is the whole cause. Under `52bab89` the same weights changed the tree outright (0.1: 3 leaves against 12; 0.001: one leaf), so this is the remainder of [TREE-07](REVIEW-2026-12-11.md#tree-07), not a new harm: the trees that result are as good as each other, but they are not the same, and two users whose weights differ by a unit convention get different models from the same data.

  Separately, "bit-identical under arbitrary constant weight scaling" is not what was measured even away from ties: with unequal (lognormal) weights times 100, 0.01 or 3, the tree is the same and the outputs agree to 1.3e-15 (regressor) and 9.8e-15 (classifier), in 2,970 to 5,824 of 6,000 rows not to the bit; times 64 they are bit for bit. The repository's test asserts a relative `1e-8` at a factor of 100 with unequal weights, which neither statement fails nor the tie reaches.
- **Better answer:** Compare with a relative slack far above the rounding and far below one row, `n_obs - last >= grace_period * (1 - 1e-9)`, in every tree that has the comparison; say "to rounding" where the documents say "bit-identical"; add a constant weight of 0.1 to the weight-scale test.
- **Cost:** Output-moving only where an attempt now slips by a row (non-dyadic constant weights); unit-weight outputs do not move. No state change.
- **On record:** Not recorded. `tests/test_weight_scale.py` removes the classifier from its exceptions on the strength of the factor 100.
- **New or older:** New at `2e11f39` as a rounding question (before it the same weights moved the schedule by a factor, [TREE-07](REVIEW-2026-12-11.md#tree-07)).

<a id="kish-04"></a>
### KISH-04: The changelog says unit-weight outputs did not move; the default classifier's did, from the first attempt of any child leaf

- **Severity / Confidence:** Low / high
- **Checked:** run (`xsave.py` outputs compared by `xbuilds.py`; `unit_trace.py` under both builds)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-04).
- **Where:** `CHANGELOG.md:349-350` ("Unit-weight outputs and `river` oracles are bit-identical; unequal-weight outputs move where ..."); the cause at `hoeffding_tree_classifier.rs:602-609` and `:2236-2246` against the older `total() - last_split_attempt`.
- **What the code does:** At `52bab89` a child leaf started `last_split_attempt` at its inherited class weight, which is fractional (the Gaussian observers apportion it: 848.838976 and 551.161024 in the traced case), and compared `total - last_split_attempt` with 200. `(551.161024 + 600) - 951.161024` falls short of 200 in doubles, so the attempt came one of that leaf's rows late. At `2e11f39` the schedule reads the observed rows' Kish size, an exact integer at unit weights, and the attempt comes on time.
- **First principles:** A changelog line that says which outputs move is what a user reads to know whether a rerun will reproduce.
- **Shows up when:** Unit weights, default classifier, any tree with more than one leaf. Same 6,000-row stream under the three builds: `47f0246` and `52bab89` agree bit for bit in all 26 cases; `52bab89` against `2e11f39` at unit weights: default classifier 1,152 rows differ (max 0.812), naive Bayes leaf 1,336, majority leaf 1,139 (max 0.163), `grace_period = 50` 1,480; river mode (`merit_preprune=False`) bit for bit. The traced leaf splits at row 2,930 under `52bab89` and row 2,923 under `2e11f39`. The regressor's unit-weight outputs are bit for bit in 5 of 6 cases; the sixth is a tree under a binding `max_state_bytes` (2,858 rows differ, max 1.01), where a leaf 8 bytes larger changes what fits, and at the default cap a long stream reaches it too (200,000 rows, 10 features: 127 leaves under `52bab89`, 128 under `2e11f39`). The newer behaviour is the better one (it removes at unit weights the same tie [KISH-03](#kish-03) leaves at other weights); the defect is the sentence.
- **Better answer:** Say that the classifier's unit-weight outputs move after its first split, why, and that a capped regressor's move with the larger leaf.
- **Cost:** Words.
- **On record:** The entry's "Moves:" line lists the classifier's and regressor's fields, without saying at which weights.
- **New or older:** New at `2e11f39`.

<a id="kish-05"></a>
### KISH-05: A bootstrap draw of `k` is counted as `k` rows of evidence, so the Hoeffding bound in HAT and ARF runs at about `1.6e-2` where `delta` says `1e-7` (core-only)

- **Severity / Confidence:** Medium / high on the arithmetic, not run on the library (core-only)
- **Checked:** reproduced (`boot_level.py`), derived, read
- **At `2e0494b` (update of 2026-12-13, read):** Stands; now a recorded decision. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-05).
- **Where:** `hoeffding_tree_classifier.rs:692-702` (`repeated_weights(weight, k) = (k w, k w^2)`); `hat/classifier.rs:1429-1438`, `hat/regressor.rs:813-821` (`k = max(1, Poisson(1))`), `arf/classifier.rs:1734-1746`, `arf/regressor.rs:1486-1487` (`Poisson(lambda)`, default 6).
- **What the code does:** A member tree learns a row with weight `k w` and squared weight `k w^2`, so its Kish size counts the row `k` times: for unit `w`, `n = sum k`.
- **First principles:** A row drawn `k` times is one observation carrying weight `k`, not `k` independent ones; within one member the bound is about that member's weighted means, whose Kish size is `(sum k)^2 / sum k^2`. For Poisson(lambda) draws that is `N lambda / (1 + lambda)`, against the code's `N lambda`: a factor `1 + lambda`. This is the same question plan entry 695 answers for a row weight ("a row of weight 100 is one row of evidence, not a hundred"), answered the other way for the draw.
- **Shows up when:** Every HAT and ARF member, defaults. Simulated level of the two-sided bound on a bootstrap-weighted mean of bounded terms, 400 rows:

  | scheme | code's `n` / Kish `n` | level at `delta = 1e-2` | at `1e-4` | normal-tail level at `delta = 1e-7` |
  |---|---|---|---|---|
  | ARF, `lambda = 6` | 7.0 | 0.127 | 0.053 | 1.6e-2 |
  | ARF, `lambda = 1` | 2.0 | 0.016 | 1.1e-3 | 2.9e-5 |
  | HAT, `max(1, Poisson(1))` | 1.73 | 0.010 | 4.8e-4 | 7.9e-6 |
  | any, with Kish `n` | 1 | 1.3e-3 | 1.5e-5 | 6.8e-9 |

  It also brings the tie rule of [TREE-01](REVIEW-2026-12-11.md#tree-01) forward: `eps < tau` after 537 rows of the stream in an ARF member (3,761 with Kish `n`), 2,357 in a HAT member (4,080).
- **Better answer:** `repeated_weights(w, k) = (k w, k^2 w^2)`, the draw read as the importance it is; or, if river's count is wanted for parity, keep it under `merit_preprune = False` only, where every other count is river's.
- **Cost:** Output-moving for HAT and ARF under `merit_preprune`; members split later by the factor above. No public surface is affected at this commit.
- **On record:** The changelog states the choice: "resampling `k` acts as frequency while row weight `w` acts as importance". This reopens it with the level it produces; no record gives that number.
- **New or older:** New at `2e11f39` in this form (the function and its use are plan entry 695's); the frequency count of draws is older and is the unchanged part of [TREE-06](REVIEW-2026-12-11.md#tree-06).

<a id="kish-06"></a>
### KISH-06: Inside the leaf models a weight is still a count: the linear leaves' standardization, step and ridge penalty all move with a constant factor on the weights

- **Severity / Confidence:** Medium / high on the numbers; partly on record
- **Checked:** run (`leafscale.py`, `inv.py`; build `2e11f39`), read
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-06).
- **Where:** `leaf_linear.rs:372-384` (`std_of`: `s / (w_sum - 1.0)`, and only `if w_sum > 1.0`), `:500` (the step, proportional to the row's weight), `:739` (`pen = cfg.ridge / self.w_sum`); beside them `:1094-1098`, where the same struct's residual scale was moved to the reliability form by this change.
- **What the code does:** The perceptron leaf standardizes by the frequency-form spread, which does not exist until the leaf's raw weight passes 1; its step and the ridge leaf's penalty read the raw weight.
- **First principles:** Under the reading the change adopts, a constant factor on every weight is no information. The spread should be the reliability form used two functions below; the step should see the row's weight relative to the leaf's mean weight; the penalty should be `ridge` over the Kish size.
- **Shows up when:** A constant weight `c` on every row, 6,000 rows, same tree in every column (13 leaves), tail RMSE of the prediction (noise sd 0.5):

  | leaf | `c = 1` | `c = 0.001` | `c = 0.25` | `c = 4` | `c = 1024` |
  |---|---|---|---|---|---|
  | mean | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 |
  | adaptive (the Python default) | 0.606 | 0.625 | 0.606 | 0.626 | 0.623 |
  | model, perceptron | 0.600 | 0.738 | 0.601 | 0.622 | 0.835 |
  | model, ridge | 0.675 | 0.607 | 0.626 | 0.702 | 0.761 |

  Single predictions move by up to 16 (adaptive), 38 (perceptron) and 40 (ridge) on a target of spread about 1.7. The adaptive leaf is protected by its fallback to the mean; the two `model` leaves are worse than the mean leaf at a factor of 1,024, and the ridge leaf is better at a factor of 0.001 than at 1, which says its default penalty is small for unit weights.
- **Better answer:** `std_of` through `reliability_var` with the squared-weight sum the leaf already keeps for its residuals; the step on `w / (W / n_rows)` or on `w` times Kish size over weight; `pen = ridge / kish_n`. Then drop the regressor from the weight-scale test's exceptions.
- **Cost:** Output-moving for the linear leaves at any weights but unit; one more sum where a leaf lacks it.
- **On record:** In part. The guide says "`\"adaptive\"`'s perceptron step scales with `w`", and the weight-scale test lists the regressor as an exception for that reason. Neither names the standardization's gate at raw weight 1 or the ridge leaf, and the changelog's heading for this change is that the importance reading is finished.
- **New or older:** Older code; newly at odds with the reading at `2e11f39`.

<a id="kish-07"></a>
### KISH-07: The weight's reading has no option of its own: it rides on `merit_preprune` in four kinds, is fixed on in AMRules, and was not applied to SGT

- **Severity / Confidence:** Low / high
- **Checked:** read; run for the two public trees (`inv.py`, `sched.py`)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#kish-07).
- **Where:** `hoeffding_tree_regressor.rs:866-890`, `hoeffding_tree_classifier.rs:1017-1023`, `:2236-2251` (every Kish read is inside `if cfg.merit_preprune`); `amrules.rs:465`, `:554` (Kish with no switch); `sgt.rs:671`, `:693`, `:725` (raw weight, no diff in these commits).
- **What the code does:** `merit_preprune = True` means two things at once: a split must beat not splitting, and a weight is an importance. `False` means river's rule and river's counts. AMRules reads Kish always. SGT's schedule, its `total_w > 1` gate and its `F(1, W - 1)` test read raw weight.
- **First principles:** Whether weights are importances or counts is a fact about the user's data; whether a split must beat the null is a choice of test. A user with true frequency weights (pre-aggregated rows) who wants the null test, or one with importance weights who wants river's rule, cannot say so. By run the split is as documented: weight `k` against `k` copies gives 10 against 22 leaves (regressor) and 5 against 9 (classifier) under the default, and 47 against 49, 12 against 12 with `False`; under `False` a constant factor of 1,000 on unequal weights grows trees of 484 to 1,070 leaves and a factor of 0.001 leaves a single leaf.
- **Shows up when:** Frequency weights under the default (the tree is more cautious than the data warrant, by the ratio of weight to Kish size); any weights in SGT.
- **Better answer:** An option of its own (for example `weights = "importance" | "frequency"`), defaulting to importance, read by every tree kind including SGT and AMRules; `merit_preprune` keeps its first meaning.
- **Cost:** A spec option (canonical default, see [BANK-04](REVIEW-2026-12-11.md#bank-04)); no output moves at the defaults.
- **On record:** The builders document the coupling; nothing records it as a decision between alternatives. [TREE-12](REVIEW-2026-12-11.md#tree-12) already notes SGT's weight sum.
- **New or older:** Older design, widened by plan entry 695 (more reads now hang on the one switch).

### KISH: what was read and run

The trees' weights: Kish schedule, reliability variance, squared weights, and the loaders of the older tree layout (plan entry 695; commits `22a4e70`, `1347697`, `3ab5465`).

Read at `2e11f39` (paths under `crates/rheon-core/src/` unless longer): `hoeffding_tree_regressor.rs` (cfg, `RegLeaf`, the learn path and schedule, `attempt_split`, `leaf_scale_at`, `has_shape`, the loader), `hoeffding_tree_regressor/qo.rs` (`kish_n`, `reliability_var`, `total_w_w2`), `hoeffding_tree_classifier.rs` (`ClfLeaf::new`, `obs_kish_n`, `repeated_weights`, `reaches_nb_threshold`, `attempt_split`, the schedule, the loader), `hat/classifier.rs` and `hat/regressor.rs` (split attempt, bootstrap draw, schedule), `arf/classifier.rs` and `arf/regressor.rs` (the same), `amrules.rs` (the Kish counts), `leaf_linear.rs` (`std_of`, the perceptron step, the ridge penalty, `residual_scale`), `sgt.rs` (the lines [TREE-12](REVIEW-2026-12-11.md#tree-12) and [TREE-07](REVIEW-2026-12-11.md#tree-07) cite), `lib.rs` (`SCHEMA_VERSION`), `crates/rheon-polars/src/spec/tree.rs` (the four new options), `python/rheon/_spec_tree.py`, `tests/test_weight_scale.py`, `crates/rheon-core/tests/ensemble_oracle.rs` (the E1 test and its comment), `CHANGELOG.md` (the entry for plan entry 695), `docs/records/STATE-CONTINUATION.md` (the sixty-fourth exception), `docs/models/forecasting-and-trees.md` (what a weight means to a split), and the diff `52bab89..2e11f39` of every file above.

Run through the Python API, with three builds side by side (`47f0246`, `52bab89`, `2e11f39`): the two public trees (`hoeffding_tree_classifier`, `hoeffding_tree_regressor`) only. HAT, ARF, AMRules and SGT have no Python builder and no saved-state variant at this commit, so nothing on them could be run and "the loaders of the older tree layout" concern the two public trees alone; what is said of them is read, derived, or reproduced in numpy. Rust unit tests and the kept `v73/` fixture sets could not be run (no `cargo`); every statement about them is marked "could not test".

Not reached: the conformal path that reads `predict_scales` (plan entry 696) and the two-part prior (plan entry 697), left to their reviewers; river's ensembles on the E1 stream (only river's single tree was run, 50 seeds); states written by the released 2.1.0 (no such build was at hand).

Scripts are in the scratch folder `scratch/ext-tree-kish/`; outputs sit beside them as `<script>.<build>.out`.

### KISH: earlier findings this change bears on

- **[TREE-01](REVIEW-2026-12-11.md#tree-01)** (tie rule splits pure noise): stands. Rule unchanged at `hoeffding_tree_classifier.rs:1906-1912`, `hat/classifier.rs:1353-1356`, `arf/classifier.rs:939-940`. `tree01_noise.py 10` under both builds, identical tables: with 2 or 5 features 10 of 10 streams split, first at row 3,400; one feature 0 of 10; `tau = 0` 0 of 10; river mode 10 of 10. (Also seen in `decay.py`: the unit-weight classifier splits pure noise at row 3,400 under both builds.) [KISH-05](#kish-05) brings it forward in HAT and ARF members.
- **[TREE-02](REVIEW-2026-12-11.md#tree-02)** (bandit `alpha` in the reward's unit): stands; `bandit.rs` differs by one line of the byte cap. `tree02_bandit_alpha.py` (4 runs of 4,000 rounds) under both builds, identical: share of pulls on the worse arm 0.496 at reward scale 0.001, 0.003 at scale 1.
- **[TREE-03](REVIEW-2026-12-11.md#tree-03)** (observer radius 0.25 is a feature unit): stands; `hoeffding_tree_regressor.rs:168`, `amrules.rs:175`, `arf/regressor.rs:129`. `tree03_radius.py` under both builds, identical: tail RMSE 0.643 with 3 leaves at feature unit 1e-4, 0.125 with 41 at unit 1, 0.116 with 77 at 1e4; with `radius = 0.25 s` always 0.125 with 41.
- **[TREE-04](REVIEW-2026-12-11.md#tree-04)** (null test at the Hoeffding radius; Gini's range 1): stands; `hoeffding_tree_classifier.rs:1890-1899`, `:1911`. Read.
- **[TREE-05](REVIEW-2026-12-11.md#tree-05)** (equally spaced candidate thresholds): stands; `hoeffding_tree_classifier.rs:1688`. Read.
- **[TREE-06](REVIEW-2026-12-11.md#tree-06)** (HAT and ARF lack three rules; core-only): partly fixed. The bound's `n` is now a Kish size under `merit_preprune` (`hat/classifier.rs:1326-1350`), but of weights in which a bootstrap draw counts as rows, so the level is still off by the factors in [KISH-05](#kish-05). The permanent deactivation past `max_share_to_split` (`hat/classifier.rs:1302-1307`) and the Hellinger range (`:1344-1348`) are unchanged. Read and reproduced; cannot be run.
- **[TREE-07](REVIEW-2026-12-11.md#tree-07)** (`grace_period` counts raw weight while the bound counts Kish rows): partly fixed, and worse in one regime. Row of the first split at a constant weight `c` on every row (`sched.py`), `52bab89` then `2e11f39`:

  | | `c = 0.001` | 0.1 | 1 | 10 | 1000 |
  |---|---|---|---|---|---|
  | regressor, mean leaf, `52bab89` | never | 2,050 | 200 | 50 | 50 |
  | regressor, mean leaf, `2e11f39` | 200 | 250 | 200 | 200 | 200 |
  | classifier, `52bab89` | never | 2,050 | 1,600 | 1,600 | 1,600 |
  | classifier, `2e11f39` | 1,650 | 1,650 | 1,600 | 1,600 | 1,600 |

  Removed: the dependence of the schedule on the weights' scale by a factor. Remaining: the one-row slip at ties ([KISH-03](#kish-03), the 250 and 1,650 above); SGT (`sgt.rs:671`, unchanged); `merit_preprune = False`, scale-dependent by design (1 leaf to 658 across the same weights). New: a schedule that stops under growing weights ([KISH-01](#kish-01)), where the older build's did not. With lognormal weights of mean about 1 (Kish size 0.38 of the rows) the first split moves from row 150 to row 500 (regressor) and 2,600 to 3,400 (classifier), as intended.
- **[TREE-08](REVIEW-2026-12-11.md#tree-08)** (half-space trees' score scale and limits): stands; `hst.rs` changed only in its height cap. `tree08_hst.py` under both builds, identical output.
- **[TREE-10](REVIEW-2026-12-11.md#tree-10)** (discounted LinUCB width): stands; cited code not touched. Read.
- **[TREE-11](REVIEW-2026-12-11.md#tree-11)** (boosting's vote weight; core-only): stands; `ensemble.rs` changed only in its `n_models` bound. Read.
- **[TREE-12](REVIEW-2026-12-11.md#tree-12)** (SGT's test level and weight sum; core-only): stands; `sgt.rs` has no diff (`:693`, `:725`). Read. See [KISH-07](#kish-07).
- **[TREE-13](REVIEW-2026-12-11.md#tree-13)** (per-row allocations in HAT and bagging; core-only): cited code moved only (`hat/classifier.rs:1030`, `:1411`). Read.
- **[BANK-04](REVIEW-2026-12-11.md#bank-04)** (optional values not canonical): stands, changed in size. Through the Python builder two of the four new tree options are canonical and two are not (`bank04_tree.py`, build `2e11f39`): `nb_prior="laplace"` and `leaf_interval_kind="quantile"` build the same spec as leaving them out, and a state saved without them loads. `nb_prior_odds=1.0` (with the two-part prior) and `leaf_conformal_window_rows=1000` (with the conformal interval) give a different spec with identical fresh outputs, and a state saved without the option is refused under the spec that writes it: "differs at model.nb_prior_odds: nothing in the file, 1.0 in the bank". At the Rust spec all four are plain optional values (`crates/rheon-polars/src/spec/tree.rs:62`, `:67`, `:141`, `:145`).

### KISH: the changes' own claims, tested

- "Under `merit_preprune`, `grace_period` and `nb_threshold` read Kish's size of each leaf's observed rows": held (run: schedule rows above; read).
- "rescaling every weight by a constant moves no attempt" / "moves no split": did not hold at ties ([KISH-03](#kish-03)); held for powers of two and, to rounding, away from ties.
- "`hoeffding_tree_classifier` ... now bit-identical under arbitrary constant weight scaling": did not hold (to 1e-14 with the same tree; a different tree at a constant 0.1).
- "`leaf_prediction=\"mean\"` is fully weight-scale invariant": held to 2.2e-15 away from ties; not at ties.
- "Unit-weight outputs ... are bit-identical": did not hold for the classifier past its first split, nor for a regressor at its byte cap ([KISH-04](#kish-04)); held for the uncapped regressor and for river mode.
- "`river` oracles are bit-identical": held where it could be run: on the E1 stream the single tree with `merit_preprune=False` gives accuracy 0.7618 and log-loss 0.5106 over seeds 0 to 9 and 0.7630, 0.5133 over 50 seeds under both builds, and river 0.26.1 gives the same four figures (`e1.py`). The Rust oracle tests: could not test.
- "reliability variance `S / (W - W2 / W)` matching `numpy.cov(aweights=)`, bit-identical to `S / (W - 1)` at unit weights": held (reproduced, `relvar.py`: agreement with numpy to 4.4e-16).
- "returning `NaN`/`None` when `W <= W2 / W`": held as read (`reliability_var` gives 0, which both callers turn into none); see the lead on rounding below.
- "adds `stats_w2` (+8 B) on `RegLeaf` and `resid_w2` (+8 B) on `LeafLinear`": held as read (packed leaf 35 to 43 bytes); saved state of a 127-leaf mean-leaf tree 176,444 to 180,071 bytes (128 leaves).
- "zero extra bytes on `ClfLeaf`": held (run: classifier states of equal trees are the same size under both builds).
- "seeded from `n` when upgrading `v72` states" and "a state of 73 or before loads ... seeded": the code seeds every state below 74; the two phrases name different numbers ([KISH-02](#kish-02)).
- "The layout lands in schema 74": true of the number; the number was already in use for the older layout ([KISH-02](#kish-02)).
- "Released `2.1.0` states load as before": could not test.
- Sixty-fourth exception, "each loads": held for 26 of 26 states of `47f0246` written here. "the seven core cases and `bank_hoeffding_tree_leaves` continue to the bit", "by up to 0.33": could not test (kept fixtures need `cargo`). On this review's own schema-73 states at unit weights, 10 of 13 continue bit for bit as the newer build's own run; the three that do not are the capped regressor (which continues as its writer did, bit for bit) and two classifiers with `grace_period = 50` (max 0.08 and 0.49 in a probability), in keeping with the record's exception for `p_*`.
- "What restarts: nothing": held as far as run (leaves, observers, `weight_sum` carried; `stats_w2` equals the leaf's weight in every reloaded leaf).
- The E1 account: "river's rule as the base is river's to four places": held (above). River's 50-seed single tree 0.5133: held (run, s.e. 0.0031). River's ensemble figures and rheon's (0.4940, 0.4524, 0.5751, 0.6145): could not test. As read, the test is named as matching or beating river while its leveraging-bagging bound is `lev_ll <= 0.450` against river's 0.4172 on 50 seeds and rheon's own 50-seed 0.4524, which is above the bound the 10-seed run must meet; the commit leaves the bounds as an open question, so this is noted, not filed.
- Zero-weight rows change nothing (rule 9): held, 8 configurations, 0 differing values (`inv.py`).
- Chunking changes nothing: held, chunks of 1, 7 and 257 rows, 0 differing values.

### KISH: checked and found sound

- Kish's size is the right `n` for the Hoeffding bound of a weighted mean under fixed importance weights (derived), and the code forms it per side from the slots' own squared-weight sums.
- `reliability_var` is unbiased for equal-variance rows under importance weights at any scale (mean 0.993 to 1.002 of the true variance at scales 1, 1e-3 and 1e3) and for `k` identical copies (1.001 to 1.006), where `S / (W - 1)` gives 0.877, no value at all (raw weight under 1), and 0.833 (`relvar.py`). It is not the row variance when the weights are inverse variances (0.75 where the unit-weight-row variance is 1); nothing in these commits uses it that way.
- The `nb_threshold` default is 0, so its new reading moves nothing at the defaults.
- The loader's seed `w2 = W` for a schema-73 state is the frequency reading of rows that are gone, exact at unit weights, and is what the record says.
- Cost: packed bytes a leaf as stated. Time a row could not be told apart between the builds on this machine: repeats of one build spread from 596 to 1,360 ns a row (regressor, mean leaf, 200,000 rows, 10 features) and the two builds' alternating runs overlap (1,175 to 1,360 against 1,273 to 1,700); `cost.py`.

### KISH: leads not confirmed

- `reliability_var`'s guard `d > 0` is "Kish size above 1" decided by rounding: two rows of weights (1, 3e-16) return 0.6755 where the estimate is 0.5 and has no degrees of freedom; (1, 1e-16) returns 0. A gate on the Kish size (at least 2) would be a condition on the estimate. Not followed into the conformal path that consumes the scale.
- The classifier's schema-73 loader puts `last_split_attempt` on the observed rows' weight, not their Kish size, though the per-class squared sums are there to convert it; at unit weights the two agree. Its effect at other weights was not separated from the change of definition.
- HAT regressor's Welch test on its alternate tree (`hat/regressor.rs:933`) still divides a frequency-form variance by a row count; whether its inputs are unit-weight error statistics in every path was read once and not traced.
- Whether the larger leaf alone explains the capped regressor's unit-weight move ([KISH-04](#kish-04)) was inferred from the byte counts, not isolated.

<a id="area-leaf"></a>
## Tree leaf intervals and the leaf prior (LEAF)

*8 findings; plan entries 696 and 697.*

<a id="leaf-01"></a>
### LEAF-01: The default leaf interval goes null for central levels once a leaf has a few thousand rows

- Severity: High      Confidence: high
- Checked: run (`sk_collapse.py` under all three builds; `nc_coverage.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-01).
- Where: `python/rheon/_spec_tree.py:410-411` (defaults `leaf_relative_accuracy = tanh(1/128)`, `leaf_max_bins = 128`), `:572-577` (docstring); `crates/rheon-core/src/leaf_linear.rs:1213-1222` (`LeafQuantiles::update` collapses the lowest buckets past `max_bins`), `:1230-1270` (a read from a collapsed bucket is `None`); `crates/rheon-core/src/ddsketch.rs:563-569` (`collapse_once`); `docs/models/forecasting-and-trees.md:495`.
- What the code does: under the default `leaf_interval_kind="quantile"` each leaf keeps a DDSketch of its out-of-sample residuals. When the sketch would exceed `leaf_max_bins` buckets it merges the buckets nearest zero into a floor bucket, and a quantile that falls in the floor bucket is not reported: the interval for that level is null on that row. A leaf's sketch only grows, so the level stays null for the rest of the leaf's life.
- First principles: a bucket spans a ratio `gamma = (1 + a)/(1 - a)`. At `a = tanh(1/128)`, `gamma = exp(1/64)`. 128 buckets shared by the two signs is about 64 a sign, so the sketch resolves magnitudes only within a factor of about `e` of the largest residual seen (somewhat more, because the far tail's buckets are not all occupied). A central interval at coverage c needs the residual quantile at `(1 + c)/2`: for a Gaussian leaf 0.67, 1.28 and 1.64 standard deviations at c = 0.5, 0.8, 0.9, while the largest of n residuals is about 3.0, 3.9 and 4.4 standard deviations at n = 400, 10,000 and 100,000. So 0.5 is lost after a few hundred rows in a leaf and 0.8 after about ten thousand, and a heavy tail loses every level. The accuracy asked of the sketch (0.8 per cent of each value) is also far finer than the sampling error of a leaf's quantile (several per cent at a leaf of a few hundred rows): the bucket budget buys precision the data cannot support and pays for it in range. And the budget is spent in the wrong place: the buckets kept are the extreme tail's, beyond any level asked for, while the buckets merged are the ones the levels read.
- Shows up when: `sk_collapse.py`, one leaf, 200,000 rows; share of rows with a bound emitted, by row block:

  | rows | N(0,1): 0.5 | 0.8 | 0.9 | t(3): 0.8 | 0.9 | 0.95 | 0.99 |
  |---|---|---|---|---|---|---|---|
  | 0 to 1,000 | 0.392 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 |
  | 1,000 to 5,000 | 0 | 1 | 1 | 0.094 | 0.586 | 1 | 1 |
  | 5,000 to 20,000 | 0 | 0.328 | 1 | 0 | 0 | 0.176 | 1 |
  | 20,000 to 50,000 | 0 | 0 | 1 | 0 | 0 | 0 | 0.553 |
  | 50,000 to 200,000 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |

  The three builds (`47f0246`, `52bab89`, `2e11f39`) print identical tables. In a tree that splits (`nc_coverage.py`, 45,000 rows, two leaves, six seeds) level 0.8 was emitted on 35 to 37 per cent of rows; on a stream whose mean is flat, so the tree keeps one leaf, 0.8 was never emitted after warm-up and 0.9 on 34 to 39 per cent of rows. A coarser accuracy postpones the loss without removing it: at `leaf_relative_accuracy=0.02` the Gaussian leaf keeps every level to 200,000 rows, but the t(3) leaf loses 0.5 by row 5,000, 0.8 by row 50,000 and 0.9 by row 100,000; at 0.05 both keep every level to 200,000 rows, with the Gaussian leaf's coverage at 0.9 between 0.889 and 0.901 by block (the default's is 0.898 to 0.900 where it emits). `leaf_max_bins=1024` keeps every level on both, at eight times the bytes per leaf.
- Better answer: merge where the requested levels do not read. The levels are known at configuration time. Beyond the `(1 + c_max)/2` quantile on each side the tail can collapse into one bucket (a bound that would fall there is withheld, as now); the centre below the `(1 + c_min)/2` quantile can collapse as it does today. Between them a Gaussian leaf asked for 0.5 to 0.99 spans a factor of 3.8 in magnitude, which fits in 128 buckets at an accuracy of about 0.02 and does not grow with the row count or with the tail. Short of that, a default accuracy of about 0.03 to 0.05 for leaf sketches costs less coverage error than the sampling error of the quantile and keeps the levels alive far longer. Either way the docs should say that a null bound can mean "the sketch no longer resolves this level": today the guide says only that bounds are null until the sketch has a residual.
- Cost: no state bytes (same bucket count); emitted bounds move by up to the accuracy chosen; saved states keep their own accuracy, and a changed collapse rule applies from the next row.
- On record: nothing found on a level going null. The docstring says "past it the buckets nearest zero merge". The project's oracle test compares the sketch with numpy quantiles on a short stream, before any collapse. The record of plan entry 696 notes the sketch kind's lower coverage (0.885 to 0.888) and lists the choice of default between `quantile` and `conformal` as the owner's open decision; this finding bears on it.
- New or older: older (plan entry 621; identical at `47f0246`). Found through this area's comparison of the two interval kinds.

<a id="leaf-02"></a>
### LEAF-02: After a split, a leaf-model child's interval scale restarts from two residuals

- Severity: Medium      Confidence: high
- Checked: run (`nc_young.py`, `nc_young_pred.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-02).
- Where: `crates/rheon-core/src/hoeffding_tree_regressor.rs:671-683` (`leaf_scale_at`: the leaf model's `residual_scale()` when defined, else the leaf's target spread), `:993-1000` (children get `inherit()`); `crates/rheon-core/src/leaf_linear.rs:1033-1045` (`inherit` empties `resid_stats`), `:1094-1097` (`residual_scale`, defined from the second residual on).
- What the code does: under `leaf_prediction="model"` or `"adaptive"` (the Python builder's default) the scale `s(leaf)` is the standard deviation of the leaf model's own out-of-sample residuals. A split gives each child an empty residual record. For the child's first two rows the scale falls back to the split side's target spread; from the third row it is the sample standard deviation of two residuals, then three, and so on. Nothing floors it and nothing pools it with what the split just measured.
- First principles: a bound `pred ± q s`, with `s` the sample deviation of m residuals and `q` near its Gaussian value, covers with probability `P(|t_{m-1}| <= q)`: 0.65, 0.76, 0.80, 0.83 at m = 2, 3, 4, 5 for nominal 0.90 (printed by `nc_young.py`), and two residuals that happen to be close give an interval that is almost a point. The window's quantile cannot repair this, because it was calibrated on scores whose scales were mature. The split side's variance is known at the split and is a valid prior for the child's residual variance; it is used for two rows and then dropped.
- Shows up when: `nc_young.py`, 400 streams that split at row 200, nominal 0.90, by the row's index j in its new leaf (standard error about 0.011 a cell). Adaptive leaves cover 0.495, 0.487, 0.580, 0.703, 0.736 at j = 1 to 5, 0.80 at j = 8, 0.83 at j = 20. At j = 3, 12.5 per cent of intervals are under a quarter of the proper width, and the 5 per cent quantile of the width is 0.11 of the proper width. Mean leaves on the same streams cover 0.82 to 0.89 throughout. (The first two rows' 0.49 has a second cause, [LEAF-03](#leaf-03).) Later the same children over-cover: 0.98 to 0.99 at j = 35 to 60 in the low-noise child (`nc_young_pred.py 150 60`), because the scale absorbed the early large errors and a cumulative deviation forgets them slowly.
- Better answer: start the child's residual variance from the split side's variance as `nu0` pseudo-rows and let the child's own residuals take over: `s^2 = (nu0 s_side^2 + S_child)/(nu0 + n_child - 1)`, with `nu0` the constant the classifier's hurdle already uses for the same purpose (`HURDLE_NU0 = 5`). The side variance is already copied into the child's target statistics, so the pooling can be done at read time.
- Cost: no state bytes if pooled at read time; a few operations a row; conformal bounds and the `predict_scales` output of young leaves move.
- On record: `inherit`'s comment says it resets the "local residual scale for the narrower child region", without a reason for discarding the side variance. Nothing found on the coverage of young leaves.
- New or older: the reset is older (present at `52bab89`); plan entry 696 made it the scale of an interval, which is new.

<a id="leaf-03"></a>
### LEAF-03: An adaptive child predicts with its parent's model for about its first 25 rows

- Severity: Medium      Confidence: medium (one design; the mechanism is derived from the selector's decay and matches the run)
- Checked: run (`nc_young_pred.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-03).
- Where: `crates/rheon-core/src/leaf_linear.rs:1033-1045` (`inherit` copies `fmse_mean` and `fmse_model`); `python/rheon/_spec_tree.py:545-547` (`model_selector_decay`, default 0.95).
- What the code does: `"adaptive"` predicts with whichever of the leaf's mean and the leaf's model has the lower faded squared error. At a split the children copy the parent's two faded errors. The parent's mean error is large (that is why it split). The child's mean is now much better, but the copied record still says the model wins.
- First principles: the split statistics give the child's mean predictor's expected squared error exactly: it is the side variance. Copying the parent's figure leaves the selector wrong until the fade forgets it. For the step design used here the copied mean error falls below the model's record when `0.95^j < 0.24`, about 28 rows (derived from the two error rates).
- Shows up when: a step in the mean with unequal noise (`nc_young_pred.py 150 60`). In the low-noise child the root-mean-square of `(y - pred)/sigma` is 3.98, 4.05, 3.81, 4.00, 3.43, 3.69, 3.53, 4.01, 3.51, 2.58, 1.75, 1.46, 1.03 at j = 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40, 50, against 0.98 to 1.11 under mean leaves. The interval on the child's first two rows is centred on that prediction with the mean predictor's spread as its scale, so it covers 0.27 and 0.23 at nominal 0.90.
- Better answer: at the split set the child's `fmse_mean` from the side variance (times the fade's effective weight) and keep the copied `fmse_model`; the selector then starts from what the split measured.
- Cost: none in state; predictions of young adaptive leaves move.
- On record: nothing found. The trial of adaptive against mean leaves under plan entry 621 measured tail error over whole streams, where a child's first rows weigh little.
- New or older: older (plan entry 621). Not in the earlier review.

<a id="leaf-04"></a>
### LEAF-04: With weights, the interval covers a share of the weight, not of the rows

- Severity: Medium      Confidence: high
- Checked: run (`nc_weights.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-04).
- Where: `crates/rheon-core/src/normalized_conformal.rs:337-378` (`quantile`, unequal-weight branch), `:19-27` (module text); `docs/models/forecasting-and-trees.md:496`; `python/rheon/_spec_tree.py:563-567`.
- What the code does: at unequal weights the bound is the smallest score whose cumulative weight reaches `coverage (n + 1)/n` of the window's weight.
- First principles: that is the quantile of the weight-weighted score distribution, so it covers 1 - alpha of a row drawn with probability proportional to its weight. The cited weighted conformal result is for likelihood-ratio weights between a calibration and a test distribution; observation weights (precision, importance, exposure) are not that. The docs' "exact for a row of the mean weight" is not a coverage statement about any row: when scores depend on the weight, a row of the mean weight has its own score distribution, and when they do not, the unweighted quantile is already exact for every row.
- Shows up when: inverse-variance weights, the textbook use (`nc_weights.py`: weights 1 and 16, noise deviation `1/sqrt(w)`, one leaf, six seeds of 27,000 rows). Rows covered: 0.551, 0.644, 0.713, 0.923 at nominal 0.80, 0.90, 0.95, 0.99. Weight-weighted coverage: 0.799, 0.900, 0.950, 0.991. Rows of weight 1 are covered 0.269, 0.354, 0.444, 0.846. With the weight column left out of the spec the same data give 0.800, 0.900, 0.950, 0.990 of rows. With weights independent of the noise both forms are at nominal.
- Better answer: use the unweighted order statistic of the window whatever the row weights. It is the form with a finite-sample guarantee per row, it is always the O(1) lookup, and the stored weight (8 of an entry's 16 bytes) is no longer needed. Weights still enter where they belong, in the prediction and in `s(leaf)`. If the weighted form is kept, the docs should say "covers 1 - alpha of the weight".
- Cost: bounds move under unequal weights; the state halves if the weight is dropped (a new layout); [LEAF-06](#leaf-06)'s weighted path disappears.
- On record: the mean-weight form and its wording are in the follow-up commit `1347697` ("no exact finite-sample guarantee for others"). Nothing says what the weighted quantile's coverage is a coverage of.
- New or older: new.

<a id="leaf-05"></a>
### LEAF-05: The two-part prior's fixed odds leave a penalty that still grows with the number of noise columns

- Severity: Medium      Confidence: medium to high (exact enumeration; the project's own stream over five seeds; a model of the leaf that matches the library to 1.2e-14)
- Checked: derived (`nb_regret.py`), run (`nb_stream.py`), reproduced outside the library (`nb_odds_rule.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-05).
- Where: `crates/rheon-core/src/hoeffding_tree_classifier/nb_prior.rs:43` (`DEFAULT_NB_PRIOR_ODDS = 1.0`), `:102-115` (`posterior_weights`), `:167-214` (`predictive`); `python/rheon/_spec_tree.py:232-259`.
- What the code does: for each class and each mixed column the nonzero rate is a mixture of a spike at the leaf's pooled rate and a uniform slab, with prior odds `nb_prior_odds` (default 1) for the spike, the same for every column however many columns there are.
- First principles: per (class, column), the log-loss regret against knowing the rate is, for a noise column, about the posterior slab weight times the slab's cost. The summed regret over K0 noise columns is therefore proportional to K0 at fixed odds, with a constant that falls as the odds rise. Exact enumeration (`nb_regret.py`, 30 class rows, noise rate 0.01): regret per noise column 0.018 nats under Laplace, 0.0015 at odds 1, 0.00022 at odds 10, 0.00003 at odds 100. For two signal columns plus K0 noise columns the total is 0.185, 0.490, 1.560 at K0 = 100, 300, 1000 with odds 1, and 0.059, 0.065, 0.085 with odds 100. Odds of 1 say half of all columns carry class signal; with hundreds of sparse columns that prior is what is being paid for. This is the multiplicity correction of variable selection: the prior inclusion probability should fall as the candidates multiply, or be estimated.
- Shows up when: the project's own unbalanced stream (95/5, two signal columns, K0 Bernoulli(0.01) noise columns, 1,500 rows, one leaf, five seeds; `nb_stream.py`; log loss over all rows, standard errors 0.004 to 0.015 with the differences paired by seed):

  | noise columns | Laplace | odds 1 | odds 10 | odds 100 |
  |---|---|---|---|---|
  | 0 | 0.1641 | 0.1653 | 0.1673 | 0.1700 |
  | 100 | 0.2405 | 0.1707 | 0.1675 | 0.1699 |
  | 300 | 0.4142 | 0.1860 | 0.1688 | 0.1699 |
  | 1000 | 0.9071 | 0.2503 | 0.1759 | 0.1705 |

  Rare-class loss at odds 1: 2.376, 2.574, 2.938, 4.335 nats at 0, 100, 300, 1000 columns, about 0.002 nats a column and linear. With the odds tied to the leaf's number of mixed columns d (`nb_odds_rule.py`, same streams): odds d gives 0.1658, 0.1699, 0.1712, 0.1730; odds sqrt(d) gives 0.1656, 0.1675, 0.1685, 0.1710; odds estimated from the leaf's own columns (a uniform prior on the share of signal-free columns, updated from the posterior spike weights) gives 0.1657, 0.1699, 0.1713, 0.1731. Each stays flat where the fixed default loses 0.02 at 300 columns and 0.08 at 1000.
- Better answer: default the odds to a function of the number of mixed columns at the leaf (sqrt(d) is the best of the three on this stream and costs nothing), or estimate the spike share per leaf from the posterior weights already computed for each (column, class). Keep `nb_prior_odds` as an override. This reopens a recorded decision, on new evidence: the record's sweep (odds 0.1 to 10 at 100 noise columns) found the optimum flat between 0.5 and 2, and at 100 columns this run agrees (0.1707 at odds 1 against 0.1675 at odds 10). The linear growth shows only beyond the widths that sweep covered.
- Cost: none in state; the opt-in prior's probabilities move for leaves with many mixed columns; the estimated form adds a pass over values already computed.
- On record: `docs/records/DELEGATION-2026-12-11.md` section 6.5 (the sweep; the recommendation to keep odds 1.0 and `laplace` as the default); plan entry 697 ("near-flat rare-class NLL under k0 = 0..300").
- New or older: new.

<a id="leaf-06"></a>
### LEAF-06: The score window costs O(W) per learned row, and with unequal weights two more passes per level per row

- Severity: Medium (performance; opt-in output)      Confidence: high for the shape, medium for the nanoseconds
- Checked: run (`nc_cost.py`, `nc_cost2.py`, `nc_maxwindow.py`), read
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-06).
- Where: `crates/rheon-core/src/normalized_conformal.rs:257-298` (`push`: `Vec::remove` and `Vec::insert` on the sorted mirror; a full `all_weights_equal` rescan on eviction when weights are unequal), `:337-378` (`quantile`: a compensated sum of all weights and then a scan, on every call), `:144`, `:158-164` (the sorted mirror, neither serialized nor counted), `:47-50`, `:215-216` (accounting: 48 + 16 W bytes), `:306-331` (`push_decayed`, called only from tests).
- What the code does: the window is a queue plus a sorted copy of the same entries. Each learned row removes the oldest entry from the sorted copy and inserts the new one, moving on average half the copy each time. At equal weights a read is one index. At unequal weights each read sums all W weights and then scans up to W entries, once for every requested level, on every row.
- First principles: the levels are ascending, so one pass serves them all. The weight total changes by one entry a row, so it can be carried. An order-statistic structure (a balanced tree, or a two-level bucket array carrying subtree weights) gives O(log W) insert, delete and weighted rank.
- Shows up when: cost added per row to a mean-leaf tree of five features (itself about 1,000 to 2,500 ns a row on this machine):

  | window | unit weights, 4 levels | unequal weights, 1 level | unequal weights, 4 levels |
  |---|---|---|---|
  | 1,000 (default) | +1.0 to 1.5 us | +11 to 17 us | +47 to 49 us |
  | 4,000 | +2.4 us | +42 us | +180 us |
  | 15,000 | +9 to 12 us | +145 us | +522 us |
  | 100,000 | +71 us | not run | not run |

  At the default window, with unequal weights and four levels, the interval costs about 22 times the tree's own row. The default sketch kind costs +1.0 us for one level and +4.5 us for four on the same frame. Largest window the validation accepts (`nc_maxwindow.py`): 15,895 rows at the default 256 KiB cap with five features (16,279 with one, 11,569 with fifty), and 67,108,375 rows at a 1 GiB cap, where each learned row would move of the order of a gigabyte. Memory: the 16 bytes an entry that is counted is the serialized size; the live structure holds each entry twice (read), so about 32 bytes.
- Better answer: carry the weight total; serve all levels in one pass; replace the sorted `Vec` with an order-statistic structure, or drop the weights from the quantile ([LEAF-04](#leaf-04)), which makes every read O(1) and leaves only the insertion; count the mirror in the reserve, or build it from the queue only when read; remove `push_decayed` or give it a caller.
- Cost: no output moves; the state accounting rises if the mirror is counted.
- On record: the changelog and plan entry 696 state "`O(1)` equal-weight lookup and `O(W)` weighted lookup"; the per-row insertion and the repetition per level are not mentioned. Related to [GLM-04](REVIEW-2026-12-11.md#glm-04), whose ring (a different structure) also scans its whole window on every row: the same shape of cost and the same family of remedy.
- New or older: new.

<a id="leaf-07"></a>
### LEAF-07: The window default is not tied to the level asked for

- Severity: Low to Medium      Confidence: high (the arithmetic), medium (the target to aim at)
- Checked: derived (`nc_rank_fp.py`), run (`nc_drift.py`, `nc_coverage.py`)
- **At `2e0494b` (update of 2026-12-13, read):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-07).
- Where: `crates/rheon-core/src/normalized_conformal.rs:44` (`DEFAULT_LEAF_CONFORMAL_WINDOW_ROWS = 1000`), `:230-250` (`min_window_for_coverage`); `crates/rheon-core/src/hoeffding_tree_regressor.rs:226-248`.
- What the code does: the window holds 1,000 scores unless set. Validation only requires that the highest level can be emitted at all (`coverage (W + 1) <= W`).
- First principles: given the window, the realized coverage of the k-th of n order statistics is Beta(k, n + 1 - k). Its standard deviation relative to the miss rate is about `1/sqrt(n (1 - c))`: the bound is set by the `n (1 - c)` largest scores. At n = 1000 (`nc_rank_fp.py`): k = 801, 901, 951, 991, 1000 and a standard deviation of realized coverage of 0.0126, 0.0095, 0.0069, 0.0031, 0.0010 at c = 0.8, 0.9, 0.95, 0.99, 0.999, which is 6, 9, 14, 31 and 100 per cent of the miss rate. At 0.99 nine scores set the bound. At 0.999 the bound is the window's maximum, so one outlier sets every interval's width for a thousand rows. A window chosen for a relative precision r of the miss rate is `W = 1/(r^2 (1 - c_max))`: 1,000 at 0.9 for r = 10 per cent, and 10,000 at 0.99, which fits the default cap but needs [LEAF-06](#leaf-06) addressed first.
- Shows up when: levels of 0.99 and above with the default window: right on average (0.9900 marginal in `nc_coverage.py`) with widths that jump as single scores enter and leave. In the other direction a longer window adapts more slowly: after the noise doubles (`nc_drift.py`, ten seeds, standard error about 0.004) coverage at nominal 0.9 is 0.724 in the next 500 rows, 0.879 in the 500 after and 0.90 to 0.91 from then on; at nominal 0.99 it is 0.943, then 0.987 to 0.994.
- Better answer: default `leaf_conformal_window_rows` to `max(1000, ceil(100/(1 - c_max)))`, limited by what `max_state_bytes` allows, and say in the docs that the window sets both the precision of the level (about `1/sqrt(W (1 - c))` of the miss rate) and the time to adapt (about W rows).
- Cost: 16 counted bytes for each added row of window; nothing changes at levels up to 0.9.
- On record: the record of plan entry 696 lists the default 1000 as a value for the owner to confirm, so this is an open decision and not a settled one. The value follows `conformal_p_window_rows`.
- New or older: new.

<a id="leaf-08"></a>
### LEAF-08: What the guarantee wording leaves out: one window for the whole tree, a scale that never forgets, and locality only across leaves

- Severity: Low to Medium (behaviour described too generously)      Confidence: high
- Checked: run (`nc_coverage.py`, `nc_drift.py`, `nc_young.py`, `nc_weights.py`, `dbg_wscale.py`, `wscale_pred.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#leaf-08).
- Where: `docs/models/forecasting-and-trees.md:496-498`; `python/rheon/_spec_tree.py:556-570`; `crates/rheon-core/src/normalized_conformal.rs:19-27`; `crates/rheon-core/src/hoeffding_tree_regressor.rs:594-597` (one window per target tree), `:993-1000` (a split leaves the window as it is).
- What the code does and what the text says: the text states the equal-weight guarantee correctly and conditions it on exchangeability. Four things a reader would not infer from it:
  1. *Locality is the tree's partition.* "Scales each bound by its own leaf's residual spread" is true, and the guide contrasts it with the global interval on heteroscedastic streams. Where the noise changes along a feature the mean does not depend on, the tree has no reason to split and the interval is a global one. On such a stream (`nc_coverage.py flat`) the low-noise half is covered 1.000 and the high-noise half 0.601, 0.801, 0.900, 0.980 at nominal 0.8, 0.9, 0.95, 0.99, with equal widths on both sides, while the marginal figures are exact. Where the tree splits on the noise boundary the two halves are within 0.003 of nominal.
  2. *A split does nothing to the scores.* The window keeps the parent's scores. A parent about to split is a mixture, so its standardized residuals are lighter-tailed than a pure leaf's, and while they fill a good share of the window the quantile is low. Under mean leaves the children's first 40 rows are covered 0.82 to 0.89 at nominal 0.90 after a first split at row 200 (`nc_young.py`; median width 0.89 to 0.95 of the proper width). The effect shrinks as the tree grows, since one leaf then supplies a small share of the window.
  3. *The scale is cumulative.* `s(leaf)` is a standard deviation over the leaf's whole life. After a change of noise the window adapts within about W rows ([LEAF-07](#leaf-07)), and it does so by raising q for every leaf, including those whose noise did not change. For comparison the sketch kind, also cumulative, hardly adapts: after the noise doubles its coverage at nominal 0.9 is 0.61 in the next 500 rows and still 0.79 to 0.83 some 14,000 rows later (`nc_drift.py`).
  4. *"Scaling every weight by a constant moves no bound"* holds under mean leaves: bit-equal at a factor of 4, no cell moved by more than 1e-9 relative at 2^-20, 1e-3 and 1e-2, within 3e-11 at 1e6 and 3.3 (`nc_weights.py`, `dbg_wscale.py`), apart from a tie, where the cumulative weight meets the threshold exactly and the rounding of the scaled sums picks the neighbouring score (1 row of 5,000 at factors 1e-6 and 0.1, a bound 13 per cent wider on that row). Under leaf models it does not hold, because the perceptron's step and the ridge penalty depend on the weight's scale: with every weight times 4, 1,399 of 4,999 predictions move, by 0.18 root-mean-square (`wscale_pred.py`), and the bounds move with them.
- Better answer: say in the guide that the interval is local to leaves and is a global interval inside a leaf; that scores from before a split stay in the window; that `s(leaf)` does not forget and the window takes about W rows to adapt; and qualify the weight-scale sentence with "under `leaf_prediction='mean'`". For point 3, a fading `s(leaf)` tied to the window length would let both parts forget at the same rate.
- Cost: documentation only, unless the fading scale is taken up.
- On record: the weight-scale dependence of the perceptron leaf is in the record of plan entry 695 (the regressor is an exception to the weight-scale test because of it); the conformal paragraph does not repeat the exception. The guide already sends "distribution shifts and delayed labels" to the bank-level `conformal`.
- New or older: new (the text); the leaf models' weight scale is older.

### LEAF: what was read and run

Area `tree-leaf`. Findings carry the prefix `LEAF`. Scripts are named relative to the scratch folder `scratch/ext-tree-leaf/`.

Read in full at `2e11f39`: `crates/rheon-core/src/normalized_conformal.rs`, `crates/rheon-core/src/hoeffding_tree_classifier/nb_prior.rs`; the interval and scale paths of `crates/rheon-core/src/hoeffding_tree_regressor.rs` (config and validation, `leaf_scale_at`, `learn`, `attempt_split`, `read_with_intervals`, `step_row_into`); the leaf model's `inherit`, `residual_scale`, `update_w2` and `LeafQuantiles` in `crates/rheon-core/src/leaf_linear.rs`; the collapse and read paths of `crates/rheon-core/src/ddsketch.rs`; the hurdle term and the naive Bayes scoring of `crates/rheon-core/src/hoeffding_tree_classifier.rs`; `crates/rheon-core/src/special/beta.rs` (`ln_beta`); the spec resolution in `crates/rheon-polars/src/spec/tree.rs`; the builder and its docstrings in `python/rheon/_spec_tree.py`; the two project test files for these features (for intent and column names, not as evidence); `docs/models/forecasting-and-trees.md:495-498`; the changelog entries; plan entries 696 and 697; `docs/records/DELEGATION-2026-12-11.md` sections 6.3 to 6.5.

Run on the built library at `2e11f39` (and at `52bab89` and `47f0246` where a finding is older): the scripts listed with each finding. Every number below is one a script printed, unless marked derived or read.

Not covered: the trees' Kish schedule and the weights in the split rule (plan entry 695; another reviewer's). The Rust unit tests were not run (no `cargo`). The changelog's `sparse_bin+100noise` and `ImageSegments` figures could not be tested exactly: the trial's stream generators are not in the repository and no dataset was fetched, so a stand-in stream of the reviewer's own was used and is labelled as such.

Timings were taken on a shared machine (load about 28 on four cores) from a dev-profile wheel: read the ratios, not the nanoseconds.

### LEAF: earlier findings this change bears on

- **[GLM-04](REVIEW-2026-12-11.md#glm-04)** (the conformal p-value scans its whole window with one `exp2` per stored score per row): stands at `2e11f39`. Checked: read: `crates/rheon-core/src/conformal_variants.rs` is unchanged between `52bab89` and `2e11f39`. The earlier finding has no script. The leaf window of plan entry 696 is a separate structure with the same kind of cost ([LEAF-06](#leaf-06)); a remedy for one should be designed with the other in view. The update's note that a larger cap lets a ring grow applies to the leaf window too: 67.1 million entries are accepted at a 1 GiB cap (`nc_maxwindow.py`).
- **[GLM-05](REVIEW-2026-12-11.md#glm-05)** (two records state a formula or a figure the code no longer has): not touched by these commits (read). Status unchanged.
- **[TREE-01](REVIEW-2026-12-11.md#tree-01), [TREE-03](REVIEW-2026-12-11.md#tree-03), [TREE-04](REVIEW-2026-12-11.md#tree-04), [TREE-05](REVIEW-2026-12-11.md#tree-05), [TREE-07](REVIEW-2026-12-11.md#tree-07)** (split rule, observer radius, thresholds, grace period): these concern the split and its weights, which plan entry 695 changed and another reviewer covers; their scripts were not re-run here. One side observation from this area's runs: at `52bab89` a constant factor on every weight moved the mean-leaf tree's predictions (4,743 of 4,999 rows at a factor of 4) and at `2e11f39` it moves none (`wscale_pred.py` under both builds), which is the effect plan entry 695 claims.
- **[PY-04](REVIEW-2026-12-11.md#py-04)** (`interval_metrics`' `ssc`): outside this area; not checked.
- No earlier finding covered the leaf interval, the leaf sketch or the naive Bayes leaf's prior. [LEAF-01](#leaf-01) and [LEAF-03](#leaf-03) are older code the earlier review did not reach. No earlier finding's status changes.

### LEAF: the changes' own claims, tested

Plan entry 696 and its changelog entry:

- "Exact finite-sample quantile, `ceil((n + 1) coverage)` at equal weights": holds. An independent replay (own first-in-first-out window, own quantile rule, scores rebuilt from the emitted columns) reproduces every bound through splits to 1.8e-14 relative with no null mismatch over about 50,000 bounds (`nc_exact.py`). The rank computed in doubles equals the exact-decimal rule for ten common levels at every n to 100,000; at 0.683 it is one order statistic higher, the conservative side, at 47 values of n (`nc_rank_fp.py`).
- "Withholding whenever `coverage (n + 1) > n`": holds. First rows emitted at 0.5, 0.8, 0.9, 0.95, 0.99: rows 3, 6, 11, 21, 101 (`nc_exact.py`).
- "Near-nominal coverage on both sides" of a two-noise-level stream: holds where the tree splits on the boundary. Six seeds of 40,000 scored rows after 5,000 of warm-up: 0.8992 and 0.9011 (mean leaves), 0.9024 and 0.8977 (adaptive) at nominal 0.9; marginal 0.8005, 0.9002, 0.9501, 0.9900. A smooth-variance design is within 0.003 by half as well (`nc_coverage.py`). The standard error across seeds is 0.0001 to 0.0002, far below the binomial 0.0015 a seed, because a sliding window corrects itself. An oracle that uses the true noise deviation as the scale and the same rule gives 0.8004, 0.9004, 0.9502, 0.9901. [LEAF-08](#leaf-08) has the design where the claim does not hold.
- "`O(1)` equal-weight lookup and `O(W)` weighted lookup": true of the lookup; each learned row also pays an O(W) insertion, and the weighted lookup is paid once per level ([LEAF-06](#leaf-06)).
- "`48 + 16 W` bytes per target tree, zero bytes per leaf": that is what is reserved and counted; the live structure keeps a second, sorted copy that is not counted (read; [LEAF-06](#leaf-06)).
- "100% invariant to constant weight rescaling": holds under mean leaves up to one rounding tie; not under leaf models ([LEAF-08](#leaf-08), point 4).
- Zero-weight rows do not calibrate: holds. Positive-weight rows' bounds are identical with the zero-weight rows removed; a zero-weight row still reads a bound (`nc_weights.py`).
- "Chunk invariance": holds to the bit for chunks of 1, 7, 1,000 and uneven sizes, with and without weights. Changing later targets changes no earlier bound, and a row's own target does not reach its own bound (`nc_chunk.py`).
- "`push_decayed` also supports exponential decay": the function exists and is called only by tests (read).
- "Constant-target withholding": not run here (read: a zero scale gives no bound and pushes no score).

Plan entry 697 and its changelog entry:

- The formula. Model, per class c and mixed column at a leaf: k+ nonzero and k0 zero class rows; spike `theta = q`, the leaf's pooled nonzero rate `(N+ + 1)/(W + 2)`; slab `theta ~ Beta(1, 1)`; prior odds w for the spike. Then `m0 = q^k+ (1 - q)^k0`, `m1 = B(k+ + 1, k0 + 1)`, `P(spike | data) = w m0/(w m0 + m1)`, and the predictive nonzero rate is `P(spike) q + P(slab) (k+ + 1)/(k+ + k0 + 2)`. The code matches term by term (read), and in numbers: against exact rationals on hand streams the worst difference in a class probability is 1.2e-15 at odds 1/4, 1, 4 and 1000, with two and three classes (`nb_exact.py`); at 300,000 rows against a 60-digit evaluation the worst relative error is 9.7e-16 at odds 1e-6, 1 and 1e6 (`nb_large.py`).
- "`< 1e-12` agreement with `betaln`": holds, with three orders to spare.
- Symmetry: relabelling the classes permutes the probabilities to 2.2e-16; exchanging zero and nonzero in every column changes nothing; appended all-zero and all-one columns leave every probability bit-equal; odds of 1e-300 reproduce Laplace exactly (`nb_exact.py`).
- "Near-flat rare-class NLL under k0 = 0..300 (`< 0.8` nat drift vs Laplace's `> 3.0`)": holds as worded: +0.56 nats for the two-part prior against +5.47 for Laplace from 0 to 300 columns, five seeds. It is not flat: the growth is linear and reaches +1.96 nats at 1,000 columns ([LEAF-05](#leaf-05)).
- The trial's `sparse_bin+100noise` figures (log loss 0.2356 to 0.2179, balanced accuracy 58.7 to 62.1 per cent): could not be tested exactly (generator not in the repository). On a stand-in of the same description (92/8 classes, ten sparse signal columns, 100 noise columns, 4,000 rows, default tree, eight seeds; `nb_stream.py 8 23`): adaptive leaves 0.2354 to 0.2211, a paired gain of 0.0143 with standard error 0.0009; naive Bayes leaves 0.2737 to 0.2237. The log-loss direction and size reproduce. The balanced-accuracy gain does not clearly: 56.6 to 57.5 per cent under adaptive leaves and 58.7 to 57.8 under naive Bayes leaves, each with a standard error of about 0.5.
- The odds sweep ("flat between 0.5 and 2" at 100 noise columns): reproduces on the stand-in (odds 1 against 10: 0.2237 against 0.2222, and 0.2211 against 0.2226).
- Cost "2.27 to 5.41 times" on mixed columns: 4.5 to 6.2 times here on all-sparse columns at 100 and 1,000 columns, about 190 to 260 ns extra per (column, class) on a loaded machine against the record's 83 to 101 ns on a quiet one (`nb_stream.py`, part 3). Same order; the top of the record's range is the realistic figure for wide sparse inputs.
- `ImageSegments` (0.8099 to 0.8033): not tested (the dataset is not in the repository).
- "Bit-identical on dense non-zero streams": not run on the named datasets (read: the hurdle, and so the prior, applies only to columns seen both zero and nonzero; the constant-column run above is the nearest check).

### LEAF: checked and found sound

- Scores and scale are out of sample: the score uses the prediction and the scale read before the row is learned (replay to 1.8e-14; no look-ahead in `nc_chunk.py`).
- The scale carries no absolute constant: rescaling the target by powers of two (2^±20, 2^±60) gives bit-equal rescaled bounds and the same null pattern; by 1e6, 1e-6 and 1e-150 the bounds agree within 2e-11. At 1e150 nearly every bound is null because squares overflow, which is the far end of the number range and not a unit problem (`nc_units.py`).
- A zero or undefined scale withholds the bound and pushes no score (read).
- NaN and null targets push nothing; non-finite and negative scores are refused at `push` (read).
- Ties: the sorted order is total and the interval is closed, so ties resolve conservatively (read; exact in the replay).
- One window per target tree and per bank group; nothing per leaf (read).
- `ln_beta` uses cancellation-free forms, and `q` and `1 - q` are each computed directly (read; confirmed by the 300,000-row comparison).
- The two-part prior requires `merit_preprune` and a naive Bayes or adaptive leaf, and refuses odds that are not finite and positive (read).
- A class with no rows at the leaf is never scored by the prior, so the empty-count case does not arise (read).

### LEAF: leads not confirmed

- Under unequal weights the emit condition `coverage (n + 1) <= n` counts entries, not Kish's effective size, so with a few heavy rows one entry can set the weighted quantile. Not run; it disappears if the quantile is unweighted ([LEAF-04](#leaf-04)).
- The spike sits at the leaf's pooled rate, which includes the class's own rows. For a majority class the spike is close to the class's own rate; for a rare class it is the majority's. That asymmetry is the design's intent; whether a pooled rate that leaves the class out is better was not tested.
- The slab is uniform, centred at one half. For columns known to be sparse, a slab centred at the pooled rate with a few pseudo-rows would learn real differences faster: in the exact enumeration a signal column at 0.05 against a pooled 0.01 has regret 0.023 nats at 30 class rows under the two-part prior against 0.013 under Laplace (`nb_regret.py`). Not pursued.
- `step_row_into` builds a sketch mapping on every row under the sketch kind (read; older; its cost is inside the +1.0 us a level in [LEAF-06](#leaf-06)'s table and was not separated).
- Delayed labels: the score is taken with the model as it stands when the label is learned, not with the prediction emitted for that row. The guide already sends delayed labels to the bank-level `conformal`. Not run.

<a id="area-cap"></a>
## Caps inside the models (CAP)

*7 findings; plan entry 700 in the core.*

<a id="cap-01"></a>
### CAP-01: A state file's own counts and cap now size an allocation before anything outside the file bounds them; a file with a large count aborts the loading process

- Severity: High      Confidence: high for the behaviour (run, both builds); medium for the
  severity, because the file must carry a valid checksum
- Checked: run (`st_hst.py`, `st_more.py`, `c_order.py`), older and newer builds compared
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-01).
- Where: `crates/rheon-py/src/lib.rs:701-720` (load: the bank is built from the file, then
  `set_max_total_bytes`) and `:530-546` (the same order when a bank is made);
  `crates/rheon-polars/src/bank.rs:2543` and `bank/total.rs:66-76` (a whole model is built and
  encoded for each spec, to measure a fresh group); `bank/total.rs:110-122, 135-158` (the cap is
  held to the total only here); in the core `hst.rs:345-351` and `:275-297`, `ar.rs:403-405`,
  `hmm.rs:1005-1006`, `vector_ar.rs:320, 351` (the allocations reached);
  `ewlagcov.rs:68-72` (`COUNT_GUARD`, "a damaged count of `2^62` is still refused before it
  reaches an allocation").
- What the code does: before plan entry 700 a group's `max_state_bytes` could not pass 64 MiB and
  each count had its own ceiling (height 16, 1,024 states, lags 2^20), checked when the spec was
  read, so no file could ask for more than about 64 MiB a model. Now the only bound on a cap is
  the run's `max_total_bytes`, and that is checked after the bank has been built. Building the
  bank builds one model for each spec. So a count in the file is held only to the cap in the same
  file, and the model is allocated before the caller's total (or the default 1 GiB) is looked at.
  The core's own guard on a loaded count is `COUNT_GUARD = u64::MAX`, which at 8 bytes a unit
  refuses only counts of 2^61 and above.
- First principles: the library's rule is that a damaged state is refused, never a crash. The
  checksum keeps random damage out, and I confirmed it does (every edit without a new checksum was
  refused, both builds). But the checksum is a plain hash of the bytes, so any writer can make
  one: a file from another machine, an older tool, or someone hostile. For such a file the counts
  are the input, and a bound that the input states for itself is no bound.
- Shows up when: `st_hst.py` and `st_more.py` save a small bank, change a count and the cap in the
  bytes, recompute the checksum and load it with no `max_total_bytes` (so 1 GiB applies):

  | file | older build | newer build |
  |---|---|---|
  | `half_space_trees`, height 2 to 30, cap 2^36 | refused: height 1 to 16, cap at most 64 MiB | process aborted (allocation of 4 GiB failed) |
  | `half_space_trees`, height 2 to 24, cap 2^30 | refused | refused as damaged, after the process reached 1,402 MiB resident |
  | `half_space_trees`, height 58, 33 trees, cap 2^64 - 1 (loaded under `inf`) | refused | panic, `capacity overflow` |
  | `ar`, `lags` [1, 2] to [1, 2^40], cap 2^50 | refused: lag at most 2^20 | process aborted (allocation of 8 TiB failed) |
  | `ar`, `lags` to [1, 2^60], cap 2^64 - 1 | refused | panic, `capacity overflow` |
  | `vector_ar`, `lags` 2 to 2^31 - 2, cap 2^39 | refused | process aborted (allocation of 16 GiB failed) |
  | `hmm`, `n_components` and `warm_rows` to 2^20, cap 2^46 | refused: at most 1,024 | process aborted after 763 MiB resident |
  | `ewridge`, cap 2^31 only | refused | refused, by the total (nothing large was built) |
  | `ew_cov`, `lags` [3] to [2^40], cap 2^50 | refused | refused, by the total (the ring is not set aside ahead) |

  The aborts are the Rust allocator's (signal 6), which Python cannot catch. The 4 GiB and 16 GiB
  ones failed on the 3 GiB address limit set for the run; on a machine with that much free memory they
  would be taken and filled. The order also shows without any edited file (`c_order.py`, newer
  build): a `half_space_trees` spec of height 22 (128 MiB) with `max_total_bytes` of 64 MiB is
  refused for its cap being above the total, as it should be, but the process reached 541 MiB
  resident first; the same spec refused for not fitting its own cap peaks at 80 MiB.
- Better answer: three changes, each small. (1) Hold every spec's caps to the total before a
  model is built: pass the total into the load and the constructor, or check right after the
  specs are decoded. (2) Do not build a model to measure a fresh group: each configuration
  already has a `state_bytes`, and where the encoded size is wanted it can be computed from the
  counts. (3) In each `new`, set aside the count-sized arrays with a fallible reservation
  (`try_reserve_exact`) and turn a failure into the refusal the cap check would have given. With
  (3) a size no machine has is refused whatever the cap and the total say, which also answers
  [CAP-02](#cap-02).
- Cost: no output and no saved state changes. (1) makes a refusal come earlier. (3) is a few
  lines a model and one more refusal path to test.
- On record: `crates/rheon-polars/src/bank.rs:5057-5059` states the intent ("damage that decodes
  would load in silence, or panic or abort further in"), and `ewlagcov.rs:68-72` claims the guard
  refuses a damaged count before an allocation. Neither holds for a count between the cap's and
  2^61. I found no record that weighs the load path against the lifted ceilings.
- New or older: new with plan entry 700. Every file above was refused at `52bab89`.
- **The lead's note:** Counted Medium in this record's tables, not High. The aborts need a state file made on purpose, with a count edited and the checksum made valid again; a file damaged by accident is still refused by its checksum. Where state files come from outside the user's own runs it is High. The part that ordinary use meets is the order of the checks, and the lead ran that with a script of its own and no edited file (`lead_cap_order.py`, under [The lead's scripts](#the-leads-scripts)): a `half_space_trees` spec of height 22 with `max_state_bytes` of 129 MiB under `max_total_bytes` of 64 MiB is refused at `2e11f39` only after the process has gone from 70 to 604 MiB resident, while the same height against a cap of 1 MiB is refused at 73 MiB, and `52bab89` refuses the height at once at 73 MiB. The aborts on an edited file rest on the reviewer's stored outputs and were not run again by the lead.

<a id="cap-02"></a>
### CAP-02: A size that the cap allows but no machine can supply is accepted and the process aborts; the new upper limits are what fits a 64-bit integer, not what can be allocated

- Severity: Medium      Confidence: high
- Checked: run (`c_sat.py`, `c_ceil.py`), older and newer builds compared; the arithmetic derived
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-02).
- Where: `hst.rs:79` (`HST_MAX_HEIGHT = 58`), `:121-131` (saturating count), `:214` (`bytes >
  cap`), `:345-351`; `hmm.rs:870` (`MAX_K = 1 << 28`), `:786-792`, `:1006`;
  `ewlagcov.rs:72` (`COUNT_GUARD`), `:77-88`; `ar.rs:405`, `:730-734`; `gw_metrics.rs:19-34`,
  `:195-199`, `:378`; `clock_span.rs:43, 78-84`.
- What the code does: each model compares a count of bytes with the cap and, if it passes,
  allocates. Nothing asks whether the bytes exist. The limits that remain are chosen so the count
  fits its integer type: height 58 is 2^59 nodes, 2^63 bytes; 2^28 states is 2^56 cells, 1.5 x
  2^60 bytes in three matrices; the lag guard is 2^61. A saturating count that reaches `u64::MAX`
  is not above a cap of `u64::MAX`, so it passes.
- First principles: a limit should come from something that can fail. Here the first thing that
  fails is the allocation, long before the integer: a 64-bit process has about 2^47 bytes of
  address space, which one tree reaches at height 42 and `hmm` at about 2.4 million states; real
  memory is far below that. And time fails before memory for `hmm` ([CAP-06](#cap-06)). So 58 and 2^28 are
  not bounds anyone can meet, and a caller who gets between the real bound and the nominal one
  gets an abort, not a refusal.
- Shows up when: `c_sat.py`, newer build, each under `max_total_bytes = inf` and a written cap
  that holds the honest count (at the older build each is a `ValueError` for the ceiling):

  | call | result |
  |---|---|
  | `half_space_trees` height 40, cap 2^50 | abort, allocation of 4 TiB failed |
  | `half_space_trees` height 30, cap 2^36 | abort, allocation of 4 GiB failed (the run's 3 GiB limit) |
  | `half_space_trees` height 58, 33 trees, cap 2^64 - 1 (count saturates, equals the cap) | panic, `capacity overflow` |
  | `hmm` 2^20 states, cap 2^46 | abort, allocation of 8 TiB failed |
  | `hmm` 2^28 states, cap 2^64 - 1 | abort after 1,060 MiB resident and 4.5 s |
  | `ar` `lags=[1, 2^60]`, cap 2^64 - 1 | panic, `capacity overflow` |
  | `rp.eval.giacomini_white` `lags=2^40`, `max_state_bytes=2^64 - 1` | abort, allocation of 8 TiB failed |
  | `ew_cov` `lags=[2^60]`, cap 2^64 - 1 | accepted; `total_bytes()` reads 18,446,744,073,709,551,615 |
  | `audit` `distinct_cap=2^60`, cap 2^64 - 1 | accepted; `total_bytes()` reads the same |

  `giacomini_white` needs no `max_total_bytes` at all: it is one function call with two integers.
  The last two rows are harmless in memory (the ring and the table grow as rows come) but show the
  saturated count passing its comparison.
- Better answer: the fallible reservation of [CAP-01](#cap-01) (3), which makes every row above a refusal
  that names the bytes asked for. Then drop 58 and 2^28 as stated limits, or keep them only as
  what they are (the largest count the arithmetic can express) and say so in the refusal. Use
  checked arithmetic for the count and refuse on overflow, so that "saturated equals cap" cannot
  pass.
- Cost: none in output or state. The refusal text for `hmm` and `half_space_trees` changes.
- On record: the comments at `hst.rs:73-78` and `hmm.rs:866-869` say the cap is the memory bound
  and these limits "only keep the count in its integers". That is a recorded choice about where
  the limit comes from; this finding does not dispute it, it shows what happens between the cap
  and the integer. The default total of 1 GiB (`clock_span.rs:43`) keeps the default path safe:
  under it I found no accepted spec whose count wraps or saturates.
- New or older: new with plan entry 700.

<a id="cap-03"></a>
### CAP-03: The bytes a model checks against its cap are 1.4 to 2.2 times under what the process holds, and 3.5 to 4 times under what building it takes; the lifted cap turns the gap from megabytes into gigabytes

- Severity: Medium      Confidence: high for the measurements; medium for the split between
  model and allocator
- Checked: run (`c_mem.py`, `c_mem2.py`, `c_order.py`, `c_hsp.py`), newer build, with the older
  build for the cases it accepts
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-03).
- Where: `hst.rs:119-131` (16 bytes a node; "splits are rebuilt ... on restore"), `:280-281`
  (the split arrays), `:598-600` (`state` clones the model); `hmm.rs:783-792` (`chain_bytes`,
  "three `K²` matrices"); `audit.rs:328-338` and `:348-350` (16 bytes a distinct value);
  `ar.rs:730-734`; `crates/rheon-polars/src/bank/total.rs:66-76`.
- What the code does: `half_space_trees` counts its two mass arrays, 16 bytes a node. It also
  holds a feature index and a split for each internal node (4 + 8 bytes), which are not saved and
  not counted: 22 bytes a node. `hmm` counts 24 K^2. `audit` counts 16 bytes a distinct value and
  keeps them in a hash table. When a bank is made, each spec's model is built once, copied
  (`state`) and encoded, to measure it.
- First principles: a cap on memory is useful to the degree its count tracks memory. A count
  that is low by a constant factor was a small matter when the cap could not pass 64 MiB. It
  matters when the same factor applies to a cap of 1 GiB, which the default total now allows.
- Shows up when: resident growth of the process (from before the bank is made), newer build:

  | spec | checked against the cap | `total_bytes()` | grown when built | held after the rows | peak |
  |---|---|---|---|---|---|
  | `half_space_trees`, height 20 | 32 MiB | 36 MiB | 141 MiB | 161 MiB | 160 MiB |
  | `half_space_trees`, height 22 | 128 MiB | 144 MiB | 505 MiB | 279 MiB | 511 MiB |
  | `half_space_trees`, height 23 | 256 MiB | 288 MiB | 754 MiB | 374 MiB | 889 MiB |
  | `hmm`, 1,024 states | 24.1 MiB | 9.2 MiB | 46 MiB | 77 MiB | 77 MiB |
  | `hmm`, 2,048 states | 96.1 MiB | 36.3 MiB | 149 MiB | 218 MiB | 218 MiB |
  | `audit`, `distinct_cap` 2^21, 2 columns, all rows distinct | 64 MiB | 64 MiB | none | 184 MiB (44 MiB for the same rows at `distinct_cap` 256) | 254 MiB (54) |
  | `ewridge`, `robust_se_lags` 2^21 | 192 MiB (derived from the refusal at 2^20 + 1) | 356 MiB | 739 MiB | 237 MiB | 817 MiB |

  A small model in the same harness grows 24 MiB, so that much of each "held" figure is the
  floor. Net of it: height 23 holds 1.4 times its count and peaks near 3.4 times; `hmm` holds 48
  to 52 bytes a K^2 against 24 counted and 9 in the bank's total; `audit` holds 2.2 times its
  count and peaks at 3.1 times when its table grows. Derived, not run: the largest forest a 1 GiB
  cap takes (2 trees of height 24) would hold about 1.5 GiB and peak near 3.5 GiB while the bank
  is made, under a total whose default is 1 GiB. `ar` with `lags=[1, 2^22]` checks 32 MiB against
  its cap correctly, but the bank's total counts the group at 747 bytes before and after 4.2
  million rows (739 at lags `[1, 2]`), while the process holds 45 MiB more than the control.
  `ew_cov` is the other way round: it counts 80 MiB and holds about 63 MiB, which is sound.
- Better answer: count what is held. For `half_space_trees` add 12 bytes an internal node. For
  `audit` count the table at its capacity (17 bytes a slot, slots a power of two at most 7/8
  full) and allow for the doubling. For `hmm` find the second 24 K^2 (I did not trace which
  arrays) and count it. Do not build, copy and encode a model to measure a fresh group
  ([CAP-01](#cap-01) (2)); that alone removes the 3.5 to 4 times peak.
- Cost: the counts rise, so a spec that fits its cap today may be refused: a height that just
  fits at 16 bytes a node needs 37.5% more cap. That is a behaviour change and needs a changelog
  entry. No output and no state changes.
- On record: plan entry 624 decided that the bank's total counts the bytes of a group's numbers
  as the file writes them, and [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) already shows that count is low for small groups. This
  finding is about the other count, the one each model checks against `max_state_bytes`, and
  about the cost of measuring. `hst.rs:119-120` records that the splits are left out of the
  saved state; it does not say they are left out of the memory bound on purpose.
- New or older: older in kind (the same counts at height 16 and 1,024 states under both builds,
  `c_old.py`); new in size with plan entry 700, which lets the cap reach the total.

<a id="cap-04"></a>
### CAP-04: `vector_ar` allocates by its lag count before it checks its bytes, and its byte count wraps

- Severity: Medium      Confidence: high for the allocation (run); medium for the wrap (derived;
  the run cannot reach it because the allocation comes first)
- Checked: run (`c_var.py`, `c_edge.py`, newer build); derived (the arithmetic)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-04).
- Where: `vector_ar.rs:285` (lag ceiling), `:320` (`ridge_cfg().validate()`), `:343-351`
  (`feature_sets: vec![("var".into(), (0..d).collect())]`, `d = n_features + n_targets * lags`),
  `:325-326` (the byte check, after it), `:491-502` (`state_bytes`: `4 * big_k * big_k` and the
  rest in plain 64-bit arithmetic, only the final sums saturating); the same plain product at
  `ar.rs:732` and `ewm_moments.rs:651`.
- What the code does: `validate` checks the lag count against `lag_most(cap)`, which is the cap
  divided by 8, then builds the ridge configuration, which collects one index for every
  regressor, then checks the bytes. The bytes are about 32 (k p)^2, so they pass any cap long
  before the lag ceiling does. Up to `52bab89` the ceiling was 2^20 lags, so the list was at most
  8 MiB a series; now it is as long as the cap divided by 8.
- First principles: check, then allocate. And a count that can wrap must be checked: at
  `k p + k + 1 = 2^31` the term `32 K^2` is 2^67, which is 0 in 64 bits.
- Shows up when: newer build, one series, `max_total_bytes = inf`:

  | `lags` | cap | result |
  |---|---|---|
  | 2^20 | 512 GiB | refused: "would hold 35184674081776 bytes" (32 TiB) |
  | 2^31 - 2 | 8 GiB | refused: lag ceiling |
  | 2^31 - 2 | 16 GiB to 512 GiB (five caps) | abort, allocation of 17,179,869,168 bytes failed |

  17,179,869,168 is 8 (2^31 - 2), the index list. Derived: had the list been allocated,
  `state_bytes` at 2^31 - 2 lags evaluates to 343,597,384,768 (320 GiB) where the true figure is
  above 2^67, so a cap of 512 GiB would pass the byte check as well.
- Better answer: move the byte check ahead of `ridge_cfg()`, compute it with checked arithmetic
  and refuse on overflow. Hold `vector_ar`'s lag count to what its own bytes allow under the cap
  (about `sqrt(cap / 32) / k`), not to 8 bytes a lag.
- Cost: none in output or state.
- On record: nothing found.
- New or older: the order of the two checks is older; plan entry 700 made it reachable past 8 MiB.

<a id="cap-05"></a>
### CAP-05: Three refusals name a raise that is then refused: `corrchange`'s row window cannot be raised at all, and the lag refusal asks for a fifth to a four-millionth of what is needed

- Severity: Medium      Confidence: high
- Checked: run (`corr_raise.py`, `c_ceil.py`, `c_edge.py`), older and newer builds compared
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-05).
- Where: `corrchange.rs:1204, 1223-1231` ("or raise max_state_bytes to at least {bytes}");
  `crates/rheon-polars/src/stream/model_cfgs.rs:1284-1296` (the spec refuses `max_state_bytes`
  beside `window_rows`; not changed by plan entry 700); `ewlagcov.rs:86-88` (`lag_most`, 8 bytes a
  lag), `:132-139` (`need = lag * 8`), against `:170-179` (`state_bytes`, `8 k + 24` a row);
  `hst.rs:215-222` and the `hmm` refusal (no amount, no total); `CHANGELOG.md:141-144`.
- What the code does and shows up when:

  (a) `corrchange` with `window_rows = 4,194,305` over 2 features. Newer build: "holds 67108880
  bytes a group, past the 67108864 a group's row window may hold (67108864, 64 MiB, unless
  max_state_bytes is written above it) ... or raise max_state_bytes to at least 67108880". With
  `max_state_bytes = 67108880`: "max_state_bytes applies only under window_size ... Leave
  max_state_bytes out". Both builds refuse the second call; only the newer one tells the user to
  make it. The changelog says the row form "take[s] the written cap's" bound. Through a spec it
  cannot be written, so this is one memory bound that is not the caller's to raise.

  (b) Lags. `ew_cov` with `lags=[1, 2^20 + 1]` under a cap of 8,388,615: the refusal says to
  raise the cap "to at least 8388616". At 8,388,616: "lags sizes 41943144 bytes ... past
  max_state_bytes of 8388616". At `lags=[2^28]` under 1 GiB the two numbers come in one message:
  the ring "sizes 10737418272 bytes" and the remedy is "at least 2147483648". `vector_ar` with
  2^20 + 1 lags under 1 MiB is told 8,388,616; at that cap it "would hold 35184741190960 bytes",
  4.2 million times the figure it was given.

  (c) `half_space_trees` and `hmm` past 1 GiB say "raise max_state_bytes" with the bytes held but
  not the total that the raise will need (height 27 under 1 GiB holds 4,294,967,305 bytes; a cap
  above 1 GiB is then refused by the bank for the total, as `c_ceil.py` shows at 1 GiB + 1). The
  changelog says a refusal names "the total it needs where that is past 1 GiB".
- First principles: a refusal that names a remedy should name one that works, in one step. The
  model knows its own byte count at the count asked for; 8 bytes a lag is a lower bound that no
  model with a ring of rows meets.
- Better answer: (a) accept `max_state_bytes` beside `window_rows` where it is above the row
  form's bytes, or drop the raise from the refusal and the changelog. (b) have each caller of
  `check_lag_ceiling` pass its own bytes at that lag and name those. (c) use the shared
  `raise_at_least` words (`cap_words.rs:112-129`), which already add the total.
- Cost: wording only for (b) and (c). (a) is a spec-layer change with a test.
- On record: `corrchange.rs:1207-1213` records the intent that a written cap raises the row
  form. Nothing found on the lag remedy.
- New or older: new with plan entry 700 (the remedies were added by it).

<a id="cap-06"></a>
### CAP-06: Two per-row costs grow with the counts the lift frees, and nothing tells the user: `half_space_trees` copies its whole state every `window_rows`, and `hmm` does K^2 work and emits K columns a row

- Severity: Medium      Confidence: high for the growth; timings are from a shared machine
- Checked: run (`c_cost.py`), older build for the counts it accepts and newer build; read
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-06).
- Where: `hst.rs:448-449` and `:563-564` (`self.r.copy_from_slice(&self.l); self.l.fill(0.0)`);
  `hmm.rs:870` and the K x K transition update; `CHANGELOG.md:130-157` (the entry speaks of bytes
  only).
- What the code does: a tree's row walks one path, `height` steps. But at each window's end the
  model copies the whole latest-mass array over the reference array and zeroes it: 16 bytes a
  node, every `window_rows` rows. `hmm` filters and updates a K x K transition matrix every row
  and writes one output column for each state.
- First principles: the cost a user expects from a tree is its depth. A cost that is the whole
  state divided by the window is invisible at height 8 and dominant once the cap allows height 20.
- Shows up when: one tree, `window_rows = 250`, 2,000 rows after the first 500, newer build:

  | height | ms a row | bank built in |
  |---|---|---|
  | 8 | 0.0008 | 0.02 s |
  | 12 | 0.0008 | 0.003 s |
  | 16 (the old ceiling) | 0.0051 | 0.04 s |
  | 20 | 0.037 | 0.54 s |
  | 22 | 0.25 | 2.6 s |

  Height 22 costs 300 times height 8 a row. Derived: height 30 would copy 16 GiB and clear 16 GiB
  every 250 rows. `hmm`, 2 features, ms a row once seeded:

  | states | older build (quiet machine) | newer build (loaded machine) |
  |---|---|---|
  | 16 | 0.011 | 0.022 |
  | 64 | 0.042 | 0.14 |
  | 256 | 1.30 | 3.0 |
  | 1,024 (the old ceiling) | 12.3 | 39.7 |
  | 2,048 | refused | 203 |

  At 2,048 states the 2,058 warm-up rows took 35.5 s. Extrapolating at K^2, the nominal limit of
  2^28 states is about 10^10 times the work of 2,048.
- Better answer: for the trees, swap the two arrays (a pointer swap) and clear lazily: keep a
  window number beside each node's mass and treat a stale one as zero, so a window's end costs
  nothing and a row still costs `height`. That adds 4 or 8 bytes a node, or the stamp can be kept
  a subtree at a time. Short of that, say the cost in the refusal and the docs: "a window's
  end touches the whole state". For `hmm`, say in the docs what a row costs at K, and consider a
  notice when K^2 d passes a stated work bound.
- Cost: the lazy clear changes no output if masses are read through the stamp; it changes the
  saved layout (a loader, or keep the stamp out of the file by clearing on save).
- On record: `hst.rs:73-78` explains that the height's old limit of 16 was a memory bound. I
  found no record that weighs time.
- New or older: older code; new in reach with plan entry 700 (heights above 16 and more than
  1,024 states were refused before).

<a id="cap-07"></a>
### CAP-07: `kmeans` ages every buffered weight on every warm-up row, so a warm-up of n rows costs n^2; and a written cap below 256 MiB does not hold the warm-up at all

- Severity: Medium      Confidence: high
- Checked: run (`c_km.py`, both builds; `c_km_first.lab3.out`); read
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#cap-07).
- Where: `cluster/kmeans.rs:1703-1705` (`for w in &mut self.buf_w { *w *= lam; }`), `:378`
  (`mib_within`), `:693` (`WARM_BUDGET_MIB = 256`); `budget.rs:31-33` (the cap only raises);
  `ewlagcov.rs:77-82` (`count_most`, "never fewer than `default`"); the same loop in
  `cluster/gmm.rs:888`.
- What the code does: while the first `warm_rows` rows are buffered, each new row multiplies
  every buffered row's weight by the decay. The warm-up is bounded by 256 MiB of rows (5.59
  million rows at 2 features), and a written `max_state_bytes` above 256 MiB now raises that. A
  written cap below 256 MiB changes nothing.
- First principles: decay over a buffer is one running factor, applied when the buffer is read:
  a row's weight at the end is its weight times the product of the decays since it came. And a
  cap that says "this group may hold 1 MiB" should hold the largest thing the group holds.
- Shows up when: seconds to feed the rows, 2 features, 4 clusters, on a clock:

  | `warm_rows` | rows fed | newer build | older build |
  |---|---|---|---|
  | 31,250 | 30,250 (the warm-up never ends) | 0.23 | 0.26 |
  | 62,500 | 61,500 | 1.21 | 0.79 |
  | 125,000 | 124,000 | 3.38 | 3.42 |
  | 125,000 | 126,000 | 4.9 | 5.0 |
  | 250,000 | 251,000 | 21.1 | not run |
  | 500,000 | 501,000 | 87.7 | not run |

  Four times the time for twice the rows, and the same with `half_life = inf` and no clock (0.44,
  1.55, 4.6 s on the newer build). Derived: the 5.59 million rows the default budget allows would
  take about three hours on this machine, and a cap that doubles the budget four times that.
  Separately, `warm_rows = 5,500,000` (252 MiB of buffer) with `max_state_bytes = 1 MiB` is
  accepted by both builds.
- Better answer: keep one running product (or its log) and the value it had when each row came;
  divide at the read. Skip the loop when the decay is exactly 1. Hold the rows form of the
  warm-up to the written cap where one is written, as the span form already is.
- Cost: the lazy product rounds differently from n separate multiplications, so the seeded
  centres can move in the last bits: a changelog entry under Changed, or block the product to
  keep it bit-equal. Holding the warm-up to a small written cap refuses specs that run today.
- On record: `budget.rs:25-30` and `ewlagcov.rs:74-76` record that a budget is "the default's
  bound" and a written cap lifts it, never lowers it. I am not reopening that as a design; the
  evidence is that a 1 MiB cap sits beside a 252 MiB buffer with nothing said. Nothing found on
  the quadratic cost.
- New or older: older (the same times at `52bab89`). Plan entry 700 bears on it by lifting the
  budget that was the only bound on n.

### CAP: what was read and run

Plan entry 700 (commits `c96b831` and `396a2c3`): everything it changed under
`crates/rheon-core/src/`, read at `2e11f39`: `clock_span.rs`, `cap_words.rs`, `budget.rs`,
`ewlagcov.rs`, `hst.rs`, `hmm.rs` and `hmm/options.rs`, `rcov.rs`, `corrchange.rs`,
`krls/window.rs`, `gw_metrics.rs`, `ensemble.rs` and `ensemble/bagging.rs`, `audit.rs`, `rcf.rs`,
`vector_ar.rs`, `sarima.rs`, `ar.rs`, `ewm_moments.rs`, `power_variation.rs`, `stats.rs`,
`marglag.rs`, `bocpd.rs`, `cluster/kmeans.rs`, `cluster/gmm.rs`, and the per-model refusal words
in `holt/ets.rs`, `garch.rs`, `isotonic.rs`, `expectile.rs`, `hawkes.rs`, `huber_refit.rs`. Outside
the core I read only what a run led to: where the bank measures a fresh group and where it holds a
cap to the total (`crates/rheon-polars/src/bank/total.rs`, `crates/rheon-py/src/lib.rs`), and the
spec's refusal of a cap beside `corrchange`'s `window_rows`.

Runs: through the Python API, under the build of `52bab89` (called "older" below) and the build of
`2e11f39` ("newer"). Every case ran in its own child process, 2 threads, with a limit on its address
space (3 GiB; 8 GiB in the first runs) and a watch on its resident memory from the parent. Scripts,
all in this area's scratch folder: `h.py` (the harness), `c_ceil.py`, `c_sat.py`, `c_mem.py`,
`c_mem2.py`, `c_cost.py`, `c_old.py`, `c_order.py`, `c_edge.py`, `c_var.py`, `c_km.py`, `c_hsp.py`,
`corr_raise.py`, `st_hst.py`, `st_more.py` (state files edited in the bytes, with `mp.py`, a
MessagePack reader and writer, and `xxh3.py`, the file's checksum, both written for this review
and checked against files the library wrote), `earlier.sh`. Outputs are beside them as
`<script>.lab2.out` (older) and `<script>.lab3.out` (newer).

What I could not do:

- Rust unit tests were not run (no build tool), so nothing here rests on one.
- The ensembles (`n_models`, whose ceiling of 256 plan entry 700 removed) are not reachable from
  the Python API or a spec. What I say of them is read only.
- The `msgpack` and `xxhash` Python packages are not installed, so I wrote the two small modules above instead.
- Anything that needs more than about 2 GB was derived by scaling a smaller run, and is marked
  derived: `half_space_trees` at height 24 and above, `hmm` past 2,048 states.

- Timings were taken while other work shared the machine (load average 23 to 31 on 4 cores), so
  each is good to a factor of two or three, and I compare only runs taken together.

### CAP: earlier findings this change bears on

- **[MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01)** (the bank's count is a fraction of what a group holds): stands, changed in size.
  The count is still the encoded size of a fresh group. Plan entry 700 lets a group's state reach
  the total, so the uncounted part is no longer bounded by 64 MiB: `ar` with `lags=[1, 2^22]`
  counts 747 bytes (739 for the control at `lags=[1, 2]`) and holds 45 MiB more resident than the
  control, of which the ring is 32 MiB (`c_mem2.py`, newer build; the older build refuses the
  lag). At the old ceilings the counts are the same under both builds (`c_old.py`: 747 at
  `lags=[1, 2^20]`, 9,613,716 for 1,024 states).
- **[MEM-02](REVIEW-2026-12-11-UPDATE.md#mem-02)**, **[MEM-03](REVIEW-2026-12-11-UPDATE.md#mem-03)**: stand; cited code not touched. `budgets.toml`, `scripts/budgets.py` and
  `tests/test_scaling.py` have no difference between the two commits (read).
- **[HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09)** (one `d x d` matrix a lag): stands, changed in size. `sandwich.rs` is unchanged; the
  lag count is no longer held at 2^20 where a cap is written. `c_hsp.py`: at 2^20 lags, no cap,
  both builds run 23.0 ms a row and count 186,647,649 bytes; at 2^20 + 1 the older build refuses
  and the newer runs under a 128 MiB cap (19.9 ms a row); at 2^21 under 256 MiB the newer build
  runs 36.7 ms a row and counts 373,294,177 bytes.
- **[FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)**: cited code moved only. The clamp it cites is now
  `self.horizon().saturating_mul(2).min(rheon_core::lag_most(self.state_cap_given()))`
  (`crates/rheon-polars/src/spec/diagnostics.rs:393-397`). Its script `lab_size.py` gives the same
  numbers under both builds: cell 20/4/2, 5.76% and 5.67%; cell 50/10/5, 6.32% and 6.51%.
- **[LIN-03](REVIEW-2026-12-11.md#lin-03)**: cited code moved only. `lin03_hac.py c` prints the same lines under both builds
  (default `se_coef_hac / sd` 0.908; at `robust_se_lags = h` 0.835; at 4h 0.944).
- **[REG-01](REVIEW-2026-12-11.md#reg-01) to [REG-06](REVIEW-2026-12-11.md#reg-06)**: none cites a limit on the number of states, and none of the lines they
  cite carries one. `bocpd.rs`, `cluster/gmm.rs` and `corrchange.rs` changed only in their cap and
  warm-up words. [REG-06](REVIEW-2026-12-11.md#reg-06) (`gmm` allocates and refactorises every row) gains a neighbour: `gmm`
  also ages every buffered weight every row (`cluster/gmm.rs:888`), the loop of [CAP-07](#cap-07); read only.
- **[CEN-01](REVIEW-2026-12-11.md#cen-01) to [CEN-05](REVIEW-2026-12-11.md#cen-05)**: none cites a constant plan entry 700 changed (searched the census
  findings for each constant's name and value; read).
- **[GLM-04](REVIEW-2026-12-11.md#glm-04)**, **[RUN-06](REVIEW-2026-12-11.md#run-06)**: stand, changed in size, by reading only (not re-run). Both give a cost
  that grows with the cap, and a written cap above 64 MiB is now taken. This agrees with the note
  already in the update document.
- **[TREE-08](REVIEW-2026-12-11.md#tree-08)**, **[SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02)**, **[SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09)**, **[HSP-02](REVIEW-2026-12-11-UPDATE.md#hsp-02)**, **[BANK-04](REVIEW-2026-12-11.md#bank-04)** came up in a search of the two
  review documents for the changed constants. I did not re-run them. By reading, each cites the
  ceiling as a fact of the build it reviewed, and that fact is now "64 MiB unless a cap is
  written, then the total".

### CAP: the changes' own claims, tested

- "The defaults, the outputs and the saved states are as they were: each cap that ran before runs
  the same" (`CHANGELOG.md:155-157`): held, for 11 specs at the old ceilings (`c_old.py`): the
  same SHA-256 of the output frame and the same `total_bytes()` under both builds.
- "`hmm`'s `n_components` (1,024) is held only to the cap": held. 1,025 states run under a 26 MiB
  cap; without a cap the refusal names the bytes (`c_ceil.py`).
- "and to 2^28 where `k²` stops fitting in 64 bits": held as a refusal at 2^28 + 1; at 2^28 the
  process aborts ([CAP-02](#cap-02)).
- "`half_space_trees`' `height` (16) is held only to the byte cap, and to 58": held at 17, 20, 22
  and 23 under a cap, and 59 is refused; see [CAP-02](#cap-02) for 30 and above.
- "`corrchange`'s row form ... take[s] the written cap's": did not hold through a spec ([CAP-05](#cap-05) a).
- "a lag ring's 2^20 ... a written one lifts it to what it holds": held for `ew_cov`, `ar`,
  `resid_autocorr_lag`, `robust_se_lags`, each one past 2^20 under a cap that holds its bytes.
- "`audit`'s `distinct_cap` ... take[s] the written cap's": held (65,537 under 64 MiB; 2^21 under
  96 MiB).
- "the 256 MiB warm-ups of ... `kmeans`": held (5.6 million rows refused without a cap, taken
  under 300 MiB; 7 million refused there). The refusal prints "over the 300.0000009536743 MiB
  limit" for a cap of 300 MiB + 1 byte.
- "`rp.eval.giacomini_white` takes a `max_state_bytes` of its own": held. `lags=6000` needs
  288,080 bytes: refused at the default and at 288,079, taken at 288,080.
- "A cap above the total is refused ... naming both and the total that would hold it": held in
  words, for the default total, a written one and `inf`; but the refusal comes after a model has
  been built ([CAP-01](#cap-01)). `max_total_bytes = NaN` is refused by both builds.
- "a refusal that names a raise now names it past 64 MiB too, with the total it needs where that
  is past 1 GiB": held for the lag refusals; not for `half_space_trees` and `hmm` ([CAP-05](#cap-05) c).
- Claims about `bocpd`'s and `hmm`'s warm-ups, `rcov`'s rings, `krls`'s clock window, `bars` and
  the operators: could not test in the time; read only.

### CAP: checked and found sound

- A cap exactly at what the state holds is taken and one byte under is refused:
  `half_space_trees` (1 tree at height 17, 3 at height 14), `hmm` at 1,100 states,
  `giacomini_white` (`c_edge.py`).
- A cap of 0 is refused with a clear sentence by every kind tried; a cap of 1 is refused with the
  bytes held.
- A cap of 64 MiB + 1, 1 GiB, and 1 GiB + 1 under each of no total, 2 GiB and `inf` behave as the
  entry says (`c_ceil.py`). A total of 999.5 reads as 999, and a cap of 1,000 is refused under it.
- `ew_cov` counts more than it holds (80 MiB counted, about 63 MiB held at 2^21 lagged rows).
- Under the default total no accepted spec I could construct wraps or saturates a count: a wrap
  needs a count near 2^31 or more, which needs a cap of several GiB.
- The recursion that builds a tree is as deep as the height, at most 58 frames. Not a risk.
- Random damage to a state file is caught by the checksum before anything is decoded, under both
  builds (every edit without a recomputed checksum was refused).
- `ewm_moments` treats a cap of `u64::MAX` as its window operator's mark and skips one check
  (`ewm_moments.rs:633-643`). A spec can now write that value, which the comment says cannot
  happen, but the check skipped only refuses a cap of 0, so nothing follows from it.

### CAP: leads not confirmed

- `hmm` holds about twice its `chain_bytes`. I did not trace which arrays make the second 24 K^2.
- The ensembles' `n_models` now has no ceiling but the cap (`ensemble.rs`,
  `ensemble/bagging.rs`), with a saturating `min_needed`. Not reachable from Python; read only.
  The same "saturated equals cap" question as [CAP-02](#cap-02) applies if a caller in Rust writes a cap of
  `u64::MAX`.
- `rcov` (`Rcov::new_within`) reserves by `jitter` and `max_bandwidth` before rows; `krls`'s clock
  window is `isqrt(cap / 4)` rows. Read, not run.
- `giacomini_white` at `lags = 2^61` is refused with a remedy of 110,680,464,442,257,309,776
  bytes, which no `max_state_bytes` can hold. Cosmetic; the Python side is another reviewer's.
- `ewridge` with `robust_se_lags = 2^20` and no cap written runs under both builds and counts 178
  MiB a group; the cap check on robust standard errors applies only where a cap is written. Older,
  outside plan entry 700; noted for whoever holds the robust-standard-error findings.
- `corrchange`'s refusal prints the same number twice ("past the 67108864 a group's row window
  may hold (67108864, 64 MiB, ...").

<a id="area-lim"></a>
## Caps in the bank, the spec layer and the Python package (LIM)

*6 findings; plan entry 700 outside the core.*

<a id="lim-01"></a>
### LIM-01: A written per-group cap above the run's total is now refused at build, so calls that ran at `52bab89` stop; the same spec with the default left unwritten runs, and three layers draw the line in three places

- Severity: Medium      Confidence: high
- Checked: run, both builds (`caps_build.py`, `ops_caps.py`, `load_caps.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-01).
- Where: `crates/rheon-polars/src/bank/total.rs:110-159` (`set_max_total_bytes` calls
  `check_caps_within`, which reads only a cap the spec *writes*);
  `crates/rheon-core/src/clock_span.rs:94` (`check_cap_within_total`);
  `crates/rheon-polars/src/windows_frame.rs:1794`; `crates/rheon-polars/src/bars.rs:680-692`
  (held to the total "only once raised past the default: a small total beside the default cap ran
  before, and runs the same"); `crates/rheon-polars/src/bank/total.rs:28-30` ("a minor release
  refuses no call the last one ran"); `CHANGELOG.md`, the entry for plan entry 700 ("each cap
  that ran before runs the same").
- What the code does: when a bank, a query, a `with_windows` run or `bars` is built, every
  `max_state_bytes` a spec or operator writes is compared with `max_total_bytes` (1 GiB where none
  is set) and refused if larger. A cap left out is not compared, although the default it then
  takes is 262,144 bytes.
- First principles: a cap is an upper bound, not an allocation. A per-group cap above the total
  is harmless: the total is checked on its own at every chunk and binds first. Refusing the pair
  at build therefore protects nothing the total does not already protect; what it adds is a
  refusal for a call that is otherwise sound. That is defensible for a *new* range of caps (above
  64 MiB, which no call could write before), and it is what the owner asked for there. Below
  64 MiB it changes calls that ran. And a default written out should be the same spec as the
  default left out.
- Shows up when: a small explicit total beside any written cap. Same script, both builds:

  | call | `52bab89` | `2e11f39` |
  |---|---|---|
  | bank, `max_state_bytes=262144`, `max_total_bytes=100000` | built | refused: "max_state_bytes is 262144 bytes a group, above max_total_bytes of 100000" |
  | bank, cap left out (the same 262,144), `max_total_bytes=100000` | built | built |
  | bank, `max_state_bytes=1000`, `max_total_bytes=999.5` | built | refused (the message says "of 999") |
  | `with_windows`, `rolling_max(max_state_bytes=262144)`, `max_total_bytes=200000` | ran | refused |
  | `with_windows`, cap left out, `max_total_bytes=200000` | ran | ran |
  | `bars`, `max_state_bytes=262144`, `max_total_bytes=200000` | ran | ran |
  | `bars`, `max_state_bytes=300000`, `max_total_bytes=200000` | ran | refused |
  | `ModelBank.load` of a state whose spec writes 8 MiB, `max_total_bytes=4 MiB` (the state holds 0.74 MiB) | loaded, next chunk learned | refused at load |

  So the bank and `with_windows` refuse a written default, `bars` exempts caps up to the default,
  and none of them compares the unwritten default. The changelog's sentence and the module's own
  rule say no call that ran is refused; these ran.
- Better answer: keep the build-time refusal for the range that is new (a written cap above
  64 MiB, or above 1 GiB where no total is set, which is what plan entry 700 opened), and below
  it say the pair in a notice, as the unset total itself is said. One rule in one place
  (`check_cap_within_total` taking the old ceiling as the line) gives the bank, `with_windows`
  and `bars` the same answer, and makes a written default equal to an unwritten one.
- Cost: no state byte, no output. Three call sites and the tests that pin the refusals below
  64 MiB.
- On record: the refusal itself is the owner's decision under plan entry 700 ("bounded by the
  run's `max_total_bytes` alone") and is not reopened. What is new here is the run showing that
  it reaches calls below the old ceiling that the last commit ran, against the entry's own
  sentence, and that the three layers disagree on a written default. [BANK-04](REVIEW-2026-12-11.md#bank-04) is the same family
  at load.
- New or older: new at `2e11f39`.

<a id="lim-02"></a>
### LIM-02: The bank's total does not count a row-counted conformal p-value ring: 20 groups holding 1.9 MB of rings are counted at 16 KB and run under a total of 100,000 bytes; with the ceiling gone one group's ring may be 1 GiB and still count as 803 bytes

- Severity: High      Confidence: high
- Checked: run, both builds (`ring_total.py`, `ring_default.py`, `ring_cap.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-02).
- Where: `crates/rheon-polars/src/stream/state_cap.rs:469-487` (`held_bytes` sums the rings with
  `.filter(|r| r.is_clocked())`, line 476); `crates/rheon-polars/src/bank/total.rs:66-76`
  (`fresh_group_bytes`: a fresh group's encoding, in which the ring is empty, plus
  `settings_parts`, which do not list the ring); `crates/rheon-polars/src/spec/diagnostics.rs:870-889`
  (the ring is a "shared part", sized by the data); `crates/rheon-polars/src/spec/conformal.rs:408-430`
  (the ring held to the group's cap at `64 + 24 n` bytes); `docs/how-to/bound-memory.md:142`
  (`total_bytes()` "reports the exact byte count enforced by `max_total_bytes`").
- What the code does: `emit_conformal_p` keeps a ring of scores for each slot. Under
  `conformal_p_window_size` (a clock span) the ring's bytes are added to the group's held bytes
  after each chunk. Under `conformal_p_window_rows`, or the default window, they are not: the
  ring is empty when a fresh group is measured, and it is neither a settings part nor a held
  part. The group's own cap does bound the ring; the bank's total never sees it.
- First principles: the total exists because "a group's own cap bounds nothing while the count of
  groups is the data's" (the module's words). A part of a group that grows with its rows up to
  the group's cap and is absent from the sum makes the total a bound on something else. The
  project has already called this a correctness defect: plan entry 624 fixed counts that ran 40
  to 730 times under the state for the kinds whose rows grow it.
- Shows up when: `emit_conformal_p` on a grouped spec, at the defaults.
  `ring_default.py`, 5 groups, 12,000 rows each, `max_total_bytes=20000`, `2e11f39`:

  | spec | counted | state file | ran under a total of 20,000 bytes |
  |---|---|---|---|
  | `ewridge`, `half_life=100` | 3,875 | 13,512 | yes |
  | the same with `emit_conformal_p=True` | 4,015 | 324,170 | yes |

  The option adds 28 bytes a group to the count and 62 KB a group to the state: the count is 81
  times under the file. `ring_total.py`, 20 groups, `conformal_p_window_rows=4000`, the same
  numbers under both builds:

  | ring | counted total | the rings' own bytes (`64 + 24 n`) | state file | under `max_total_bytes=100000` |
  |---|---|---|---|---|
  | rows | 16,060 | 1,921,280 | 5,012,987 | ran to the end |
  | clocked, same length | 1,937,520 | 1,921,280 | 5,014,225 | refused after 250 rows a group, at 135,120 bytes counted (`ring_total_clocked.py`) |

  The size of the gap is what plan entry 700 changed. The ring is bounded by the group's cap
  alone, `(cap - 64) / 24` entries; by bisection on the build (`ring_cap.py`): 10,920 entries at
  the default cap, 2,796,200 at 64 MiB (the most `52bab89` allowed), 44,739,240 at 1 GiB under
  the default total, 178,956,968 at 4 GiB under `max_total_bytes=inf`. A group with a full ring
  is counted at 803 bytes whatever the ring's length (measured at 2,000, 20,000 and 40,000
  entries).
- Better answer: count the ring. Either drop the `is_clocked()` filter in `held_bytes` so a rows
  ring is counted as it fills (its `state_bytes()` is already there), or add its most,
  `n_rings * bytes_for(w)`, to `settings_parts` as the other row-counted rings are (the feature
  KS ring is counted that way). The first tracks what is held; the second matches how the lag
  rings are counted and admits groups against the worst case.
- Cost: no state byte, no output. `total_bytes()` rises for every bank with `emit_conformal_p`
  and a rows window, so an explicit total that passes today may refuse and the default notices
  come sooner: a changelog entry under Changed, as plan entry 624's was.
- On record: plan entry 624 (the count is the numbers' bytes, and an uncounted data-sized part is
  a defect); [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) (the count against the heap for small groups). Neither names this ring.
- New or older: older (the same numbers at `52bab89`); changed in size at `2e11f39`, from at most
  64 MiB a group uncounted to the whole of any cap.

<a id="lim-03"></a>
### LIM-03: Under a written total the rows a bank learns depend on where the chunks fall: one 1,000-row chunk leaves a bank at 20 times its total, the same rows 50 at a time stop at 2.8 times

- Severity: Medium      Confidence: high on the numbers, medium on the remedy
- Checked: run, both builds (`total_midstream.py`, identical output; `load_caps.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-03).
- Where: `crates/rheon-polars/src/bank/total.rs:20-26` (module text: "a chunk that takes the total
  past it is learned, and the next chunk is refused"), `:220-255` (`total_refusal`, called after
  a chunk's new groups are admitted and before its rows are learned);
  `crates/rheon-polars/src/bank.rs:3890`; `crates/rheon-polars/src/stream/state_cap.rs:441-460`
  (`could_pass_state_cap(rows)`, the per-group check that does look ahead by the chunk's rows);
  `docs/how-to/bound-memory.md:141, 278`.
- What the code does: new groups are admitted against the total before any row is learned, at a
  fresh group's bytes. Parts that grow with rows (held rows, windows, trees) are added after the
  chunk. A chunk that grows them past the total is learned whole; every later chunk is refused
  until groups are dropped or the bank is saved and loaded under a larger total.
- First principles: a bound on memory that is checked after the memory is taken bounds the next
  chunk, not this one, so the overshoot is as large as a chunk can make it. And `chunk_size` is
  documented as changing no output; under a written total it decides which rows are learned.
- Shows up when: a written total and state that grows with rows. One group, `embargo=400`,
  `max_total_bytes=5049`, 1,000 rows:

  | fed as | rows learned | bank holds | times the total |
  |---|---|---|---|
  | one chunk of 1,000 | 1,000 | 103,185 bytes | 20.4 |
  | chunks of 50 | 50 | 13,985 bytes | 2.8 |

  For new groups the same total gives three answers (775 bytes a group, a total that holds 25.5
  groups, 40 groups offered): all 40 in one chunk, none taken; 10 a chunk, 20 taken; 5 a chunk,
  25 taken. A refused chunk leaves the state hash unchanged and a later chunk of groups already
  held is learned (checked). After a load the total is not compared with what the file holds: a
  state holding 776,809 bytes loads under `max_total_bytes=50000` and the first chunk is refused,
  where the how-to's table says the load itself refuses (`bound-memory.md:278`).
- Better answer: the per-group caps already refuse a chunk before learning it by bounding what
  its rows can add (`could_pass_state_cap`). The total can use the same bound: sum, over the
  groups a chunk touches, the most their held parts can grow by the chunk's rows, and refuse the
  chunk whole if that passes the total. That makes the outcome independent of chunk boundaries up
  to one chunk's worst case instead of unbounded, and keeps "refused whole, bank as it was". For
  new groups, saying the dependence in the how-to is the small step; admitting the first groups
  that fit would remove it but changes "refused whole". Compare the loaded total at `load` so
  the how-to's row is true.
- Cost: no state byte. Calls that today learn the overshooting chunk would be refused one chunk
  earlier.
- On record: the behaviour is written in the module text and in the how-to ("or arrive after a
  chunk that crossed it"), so it is a recorded choice. It is raised here because the question
  put to this area was what a failed check leaves behind and whether it depends on chunk
  boundaries, and the size of the overshoot (20 times at an ordinary chunk) and the mismatch
  with the how-to's load row were not on record.
- New or older: older; identical at both builds.

<a id="lim-04"></a>
### LIM-04: Several refusals of plan entry 700 name a remedy or a size that is not the one the spec needs

- Severity: Low      Confidence: high
- Checked: run (`lifts.py`, `lifts_json.py`, `ops_caps.py`, `gw_cap.py`, `ring_cap.py`, `ar_order.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-04).
- Where: `crates/rheon-core/src/ewlagcov.rs:105-141` (`check_lag_ceiling`: "at least 8 bytes a
  lagged row", `need = lag * 8`); `crates/rheon-polars/src/spec/diagnostics_ext.rs:85-94, 228`
  ("16 bytes a lag", "at least 16 bytes a row of horizon");
  `crates/rheon-polars/src/spec/diagnostics.rs:376-397` (the lag clamp, read by the count caps);
  `crates/rheon-core/src/clock_span.rs:94-129`; `python/rheon/polars/stream.py:1261, 1607`;
  `python/rheon/polars/_eval_compare.py:42-47`; `python/rheon/_spec.py` (`_int_ceiling`, the
  builder's own wording of a count past its bound); `docs/how-to/bound-memory.md`, "Lift a cap"
  ("8 a lag, for instance").
- What the code does, case by case, all at `2e11f39`:
  1. `ew_cov(lags=[1048577], max_state_bytes=1)` over two features is refused with two problems
     in one message: "lags sizes 41943112 bytes ... past max_state_bytes of 1" and "raise
     max_state_bytes to at least 8388616". The second number is five times too small: caps of
     16 MiB and 32 MiB, both above it, are refused for the first reason. The lift's unit is 8
     bytes a lag; the ring holds 40 a lag here.
  2. `horizon_rows=524289` with no cap: "write max_state_bytes to hold more lags, at least 16
     bytes a row of horizon". With `emit_breaks` the same spec needs 50,331,744 bytes (96 a row
     of horizon); with `emit_robust_se` at two features 100,663,536 for 1,048,577 lags (192 a
     row of horizon).
  3. `horizon_rows=4194304, max_state_bytes=1` (dict spec): "horizon_rows sizes 50331648 bytes".
     That is the size at the clamped 2^20 lags, not at the 8.4 million the spec asks for (about
     403 MB at the same 48 bytes a lag): the count caps read `2 h` after the clamp to
     `lag_most(cap)`.
  4. `rp.stream.bars(max_state_bytes=300000, max_total_bytes=200000)`: "Raise max_total_bytes to
     at least 300000 (inf for no bound)". `bars` refuses `float("inf")`
     ("max_total_bytes must be a whole number of bytes, but its type is float"), and the how-to's
     "Lift a cap" section says the total takes `float("inf")` without excepting `bars`.
  5. A raise past 1 GiB always adds "with max_total_bytes at least N (1 GiB where none is set;
     inf for no bound)", also when the run's total is already `inf` (the spec check does not see
     the total). Harmless, but it reads as a second thing to do.
  6. `max_total_bytes=999.5` is reported as "of 999"; `giacomini_white(max_state_bytes=2**64)`
     is refused as "must be above 0, but it is 18446744073709551616".
  7. `ar(lags=1048577)` (an order) with no cap: "Lower lags to 1048576 or below, or write
     max_state_bytes to hold more." With `max_state_bytes=1 GiB` written the same order is
     refused whatever the cap ("lags as an order must be at most 1048576 ... or list the lags to
     keep"), as the changelog says it should be. The first message offers a remedy the second
     rules out (`ar_order.py`).
- First principles: a refusal that names a number is read as "this number is enough". The
  count caps already compute the bytes the setting needs; the lag and horizon checks should quote
  that figure, or no figure.
- Shows up when: a lag, a horizon or a ring past its default bound, which is the range plan
  entry 700 opened; and `bars` with any cap above its total.
- Better answer: in `check_lag_ceiling` and the horizon check, take the bytes from the count caps
  (`count_held_parts`) for the lag asked, unclamped, and name that; drop "8 a lag" from the
  how-to or say "at least". For `bars`, either accept `inf` or drop the words from its refusal.
  Word the `2**64` case as "at most 2^64 - 1".
- Cost: message text only.
- On record: nothing found.
- New or older: new at `2e11f39` (cases 1 to 5 and 7 are wording plan entry 700 added; in case 6
  the rounding of the total is older).

<a id="lim-05"></a>
### LIM-05: Building a bank whose settings size a large state takes about four to six times that state in resident memory before the first row, and the multiple now applies to any cap

- Severity: Low      Confidence: medium (four sizes measured; the mechanism is read, not profiled)
- Checked: run (`probe_cost.py`, `big_group_rss.py`), read
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-05).
- Where: `crates/rheon-polars/src/bank/total.rs:66-76` (`fresh_group_bytes` builds a stream and
  serialises it whole); `crates/rheon-polars/src/stream/build.rs`, `probe_cap` and the two probes
  that build a model under it.
- What the code does: constructing a bank builds a full group for each probe and serialises one
  to count it. For a spec whose settings size the state, each of those is the size of a group.
- First principles: a cap says what a group may hold; a caller who raises it to fit one group's
  state expects the bank to need about that much, not several copies of it, before any row.
- Shows up when: a setting that sizes a large state, one case a process, `2e11f39`:

  | spec | counted for one group | bank build | peak resident at build | resident after 4 rows |
  |---|---|---|---|---|
  | `half_space_trees`, 1 tree, `height=21` | 72 MiB | 1.05 s | +272 MiB | +146 MiB |
  | `hmm`, `n_components=2000` | 34.6 MiB | 0.33 s | +144 MiB | +136 MiB |
  | `ewridge`, `emit_breaks`, `horizon_rows=1048576` | 96 MiB | 1.58 s | +541 MiB | +559 MiB |
  | `ewridge`, `emit_breaks`, `horizon_rows=524288` (no cap needed; +271 MiB at `52bab89` too) | 48 MiB | 0.76 s | +272 MiB | +315 MiB |

  The first three were refused at `52bab89` (height past 16, components past 1,024, horizon past
  2^19). At the default settings nothing moves: `build_cost_kinds.py` builds each of the 49 kinds
  in under a millisecond under both builds, so raising the probes' cap from 64 MiB to 1 GiB cost
  nothing where the state is small. Extrapolated, not run: a group sized at 1 GiB by its settings
  would need 4 to 6 GiB to construct the bank.
- Better answer: count a fresh group without materialising it twice (serialise to a counting
  writer instead of a vector), and let the two probes share one built model. Until then, say the
  build-time multiple in the how-to's "Lift a cap" section.
- Cost: none to state or outputs.
- On record: nothing found.
- New or older: older in mechanism; the sizes it reaches are new.

<a id="lim-06"></a>
### LIM-06: `giacomini_white`'s `max_state_bytes` is documented as a group's and enforced per target

- Severity: Low      Confidence: high
- Checked: run (`gw_cap.py`)
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#lim-06).
- Where: `python/rheon/polars/_eval_compare.py:669-677` ("The bytes a group's state may hold"),
  `:731-740`; `crates/rheon-core/src/gw_metrics.rs:353-386`.
- What the code does: one runner is built for each target and each is held to the cap. With
  three targets and a cap equal to one target's 144,080 bytes the call runs: a group holds
  432,240 bytes under a cap of 144,080.
- First principles: a cap named for a group should bound the group; the docstring and the
  refusal ("state per group") both say group.
- Shows up when: more than one target in the two specs' output columns.
- Better answer: multiply by the number of targets in the Python check (it has the count), or
  say "a target's" in the docstring. Python's count and the Rust check agree to the byte at the
  boundary (a cap equal to the need runs, one byte less is refused, six shapes tried).
- Cost: one line.
- On record: nothing found.
- New or older: new at `2e11f39` (the parameter is new).

### LIM: what was read and run

Read at `2e11f39`: everything plan entry 700 changed under `crates/rheon-polars/src/` (the bank's
total and its refusals, the spec layer's cap checks, count caps, lag and horizon checks, the stream
build's probes, the window operators, `bars`), `crates/rheon-py/src/`, and `python/rheon/` (every
changed file of the package in the range, whatever the plan entry), with
`docs/how-to/bound-memory.md` and the changelog entry for plan entry 700. In `crates/rheon-core/`
only the helpers the spec layer calls were read (`clock_span.rs`, `ewlagcov.rs`, `budget.rs`,
`conformal_variants.rs`); the models are another area's.

Run: every script below under the `52bab89` build and the `2e11f39` build, the same file under
both, outputs kept beside the scripts as `<script>.<commit>.out`. All runs used 2 threads and
stayed under 600 MiB resident.

| script | what it does |
|---|---|
| `caps_build.py` | a written `max_state_bytes` against `max_total_bytes` at bank build, 21 cases |
| `ops_caps.py` | the same for an `rp.ops` operator in `with_windows` and for `rp.stream.bars` |
| `total_midstream.py` | the total mid-stream: new groups, refused chunks, the bank afterwards, chunk boundaries |
| `default_total.py` | no `max_total_bytes`: notices and no refusal; the same with the total written |
| `lifts.py`, `lifts_json.py` | which count limits a written cap lifts, through the builder and through an edited dict spec |
| `load_caps.py` | states saved under one cap and total, loaded under others, across builds both ways |
| `every_kind_xbuild.py` | 49 kinds of the registry: outputs and saved state hashed under both builds; each older state loaded under the newer build and continued |
| `build_cost_kinds.py` | bank build time for each of the 49 kinds (the probes' cap moved from 64 MiB to at least 1 GiB) |
| `ring_cap.py` | the largest conformal p-value ring each cap admits (by bisection on the build), and the cost of a row per stored entry |
| `ring_total.py`, `ring_total_clocked.py`, `ring_default.py` | whether the bank's total counts that ring |
| `probe_cost.py`, `big_group_rss.py` | what building a bank costs when settings size a large state; resident memory against the count |
| `gw_cap.py`, `ar_order.py` | `giacomini_white`'s own `max_state_bytes`; `ar`'s order with a cap written |
| `cap_vs_rss.py`, `mem_groups.py` | [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01)'s scripts, unchanged |
| `lin03_hac.py`, `lab_size.py`, `hsp09_timing.py` (and `_cap` variants) | [LIN-03](REVIEW-2026-12-11.md#lin-03)'s, [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)'s and [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09)'s scripts, with and without a written cap |
| `earlier/*.py` | scripts of [WIN-01](REVIEW-2026-12-11.md#win-01)..03, [PY-01](REVIEW-2026-12-11.md#py-01)..04, [PY-06](REVIEW-2026-12-11.md#py-06), [PY-07](REVIEW-2026-12-11.md#py-07), [BANK-04](REVIEW-2026-12-11.md#bank-04), [STR-01](REVIEW-2026-12-11.md#str-01), [STR-02](REVIEW-2026-12-11.md#str-02), [STR-04](REVIEW-2026-12-11.md#str-04), [STR-05](REVIEW-2026-12-11.md#str-05), copied unchanged |

Not done, and why:

- A script that would have followed each refusal's named remedy in a loop (`remedy.py`) was not run, since following "raise to at least N" for a 30-million-lag ring would have built a state of several GiB, past the memory limit set for these runs. The
  evidence for [LIM-04](#lim-04) comes from `lifts.py` and `lifts_json.py` instead, which show each refusal
  and the next cap's outcome at safe sizes.
- No state of the released 2.1.0 was available to load (there is no build of the release); the
  load checks are between `52bab89` and `2e11f39` only. For the same reason "ran before" in
  [LIM-01](#lim-01) means ran at `52bab89`.
- The Rust tests were not run (no build tool). Nothing in this file rests on them.
- Largest sizes are extrapolated where said: no run built a state above 100 MiB counted.

### LIM: earlier findings this change bears on

Numbers are `52bab89` then `2e11f39`, same script, unless said.

- **[MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01)** (the count against resident memory for small groups): stands, unchanged.
  `cap_vs_rss.py`: `ewridge` under 32 MiB took 25,000 groups, counted 31.6 MiB, resident gained
  172.3 MiB (5.4 times) | 173.3 MiB (5.5 times); `seqtest` under 8 MiB took 30,000 groups,
  counted 7.1 MiB, resident 190.7 MiB (26.8) | 193.1 MiB (27.1). `mem_groups.py 25000 20
  ewridge`: 9,295 | 9,264 bytes resident a group against 1,326 counted. The docstring's "1.1 to
  2.2 times" is still in `python/rheon/polars/_bank.py:495`. [LIM-02](#lim-02) adds a part the count misses
  entirely.
- **[MEM-02](REVIEW-2026-12-11-UPDATE.md#mem-02), [MEM-03](REVIEW-2026-12-11-UPDATE.md#mem-03)** (the test budgets): cite no file in this part; not rerun; nothing in this
  change bears on them.
- **[GLM-04](REVIEW-2026-12-11.md#glm-04)** (the conformal p-value scans its whole window): stands, changed in size. The largest
  ring is `(cap - 64) / 24` entries, by run: 2,796,200 at 64 MiB under both builds; at `2e11f39`
  also 44,739,240 at 1 GiB under the default total and 178,956,968 at 4 GiB under
  `max_total_bytes=inf`, with no bound of its own. The reading pass's 2.8 million and 44.7
  million are confirmed. A row with a full ring cost 50 to 69 ns | 47 to 58 ns a stored entry
  (windows of 2,000, 20,000 and 40,000 on a shared machine; a plain `ewridge` row 1 to 3 us).
  At the defaults `emit_conformal_p` took 6.3 s against 0.2 s for 60,000 rows (`ring_default.py`).
  Extrapolated at 50 ns an entry, not run: 0.14 s a row at the old largest ring, 2.2 s a row at
  the new one under the default total.
- **[LIN-03](REVIEW-2026-12-11.md#lin-03)** (Bartlett at `2h` lags under-reads the standard error): stands; cited code moved
  only. `lin03_hac.py c`: mean `se_coef_hac / sd` 0.908 at the default, 0.835 at `h` lags, 0.944
  at `4h`, identical to the last digit under both builds and with `max_state_bytes=8 MiB`
  written. The clamp `min(lag_most(cap))` binds only past 2^20 lags.
- **[FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)** (the CUSUMs' size under a horizon): stands; cited code moved only.
  `lab_size.py 50/10/5/1000`: `cusum` 6.23%, `cusum_sq` 6.36%, `break_wald` 2.08% under both
  builds and with `max_state_bytes=16 MiB` written.
- **[HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09)** (the rows form keeps a `d x d` matrix a lag): stands, changed in size. State bytes
  are identical under both builds and a written cap adds 21 bytes (`hsp09_timing.py`: at 32
  features and `H=32`, 685,918 bytes in the rows form against 68,452 in the bucket form). What
  changed is the reach: `horizon_rows` past 2^19 and `robust_se_lags` past 2^20 were refused and
  now build under a written cap. At `horizon_rows=262144` with two features (allowed before) the
  rows form counted 89 MiB a group and took 7.8 ms a row (`big_group_rss.py`).
- **[BANK-04](REVIEW-2026-12-11.md#bank-04)** (a default written out is a different spec at load): stands; [LIM-01](#lim-01) is a new
  instance at build.
- **[BANK-01](REVIEW-2026-12-11.md#bank-01), [BANK-02](REVIEW-2026-12-11.md#bank-02), [BANK-03](REVIEW-2026-12-11.md#bank-03), [BANK-05](REVIEW-2026-12-11.md#bank-05)**: cite no changed file; not rerun; stand as written.
- **[STR-01](REVIEW-2026-12-11.md#str-01)..[STR-05](REVIEW-2026-12-11.md#str-05)**: cited code moved only (the changes in `stream.rs`, `stream/build.rs` and
  `spec.rs` are `probe_cap`, the lag checks' cap argument and cap wording).
- **[WIN-01](REVIEW-2026-12-11.md#win-01), [WIN-02](REVIEW-2026-12-11.md#win-02), [WIN-03](REVIEW-2026-12-11.md#win-03)**: cited code moved only (`ops.py` changed in docstrings alone: "at
  most 64 MiB" became "at most the run's `max_total_bytes`"; `windows.rs` dropped two exported
  ceilings).
- **[PY-01](REVIEW-2026-12-11.md#py-01)** (`giacomini_white(horizon=h)` keeps `lags=0`): stands; the function gained
  `max_state_bytes` and nothing else moved (default `lags` unchanged, read).
- **[PY-02](REVIEW-2026-12-11.md#py-02), [PY-03](REVIEW-2026-12-11.md#py-03), [PY-04](REVIEW-2026-12-11.md#py-04), [PY-08](REVIEW-2026-12-11.md#py-08), [PY-09](REVIEW-2026-12-11.md#py-09)**: cited code moved only (`eval.py` changed one docstring
  line; `_eval_compare.py` changed in the Giacomini-White cap alone).
- **[PY-05](REVIEW-2026-12-11.md#py-05), [PY-06](REVIEW-2026-12-11.md#py-06), [PY-07](REVIEW-2026-12-11.md#py-07), [PY-10](REVIEW-2026-12-11.md#py-10)**: cite no changed file; stand as written.
- Other findings that cite a file of this part ([EWR-01](REVIEW-2026-12-11.md#ewr-01) to [EWR-05](REVIEW-2026-12-11.md#ewr-05), [LIN-04](REVIEW-2026-12-11.md#lin-04), [LIN-05](REVIEW-2026-12-11.md#lin-05), [TS-01](REVIEW-2026-12-11.md#ts-01), [TS-02](REVIEW-2026-12-11.md#ts-02),
  [GLM-01](REVIEW-2026-12-11.md#glm-01), [GLM-02](REVIEW-2026-12-11.md#glm-02), [GLM-03](REVIEW-2026-12-11.md#glm-03), [VOL-01](REVIEW-2026-12-11.md#vol-01), [REG-01](REVIEW-2026-12-11.md#reg-01), [REG-02](REVIEW-2026-12-11.md#reg-02), [REG-03](REVIEW-2026-12-11.md#reg-03), [REG-05](REVIEW-2026-12-11.md#reg-05), [CEN-01](REVIEW-2026-12-11.md#cen-01), [CEN-02](REVIEW-2026-12-11.md#cen-02), [CEN-04](REVIEW-2026-12-11.md#cen-04),
  [PERF-04](REVIEW-2026-12-11.md#perf-04), [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01), [HSP-03](REVIEW-2026-12-11-UPDATE.md#hsp-03), [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05), [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03), [SSP-01](REVIEW-2026-12-11-UPDATE.md#ssp-01), [SSP-03](REVIEW-2026-12-11-UPDATE.md#ssp-03), [SSP-04](REVIEW-2026-12-11-UPDATE.md#ssp-04), [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06), [SSP-08](REVIEW-2026-12-11-UPDATE.md#ssp-08), [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01),
  [INV-02](REVIEW-2026-12-11-UPDATE.md#inv-02)): in the files of this part the change is the cap's ceiling, its wording, `probe_cap`
  and the cap argument of the lag checks; cited code moved only as far as this part goes. Where
  they also cite a model file in the core crate, that file's status is the other areas'.

Reruns of the earlier findings' own scripts under both builds (`earlier/<script>.<commit>.out`):

| finding | script | `52bab89` | `2e11f39` |
|---|---|---|---|
| [WIN-01](REVIEW-2026-12-11.md#win-01) | `win01_quantile.py` | price 100, sd 0.05: `ewm_quantile(0.05)` off by 8.5 sd, 1 distinct value | the same, all 21 lines identical |
| [WIN-02](REVIEW-2026-12-11.md#win-02) | `win02_zscore.py` | a 10-sigma row after a 60 s pause reads 5.45 by the recipe | identical |
| [WIN-03](REVIEW-2026-12-11.md#win-03) | `win03_held.py` | 18 lines | identical |
| [PY-01](REVIEW-2026-12-11.md#py-01) | `py01_gw.py` | rejection at a nominal 5%, `n=500`: 50.9% at `h=5`, 85.8% at `h=20`, default `lags` | identical |
| [PY-02](REVIEW-2026-12-11.md#py-02) | `py02_dm.py 500` | no cell finished in 100 s | no cell finished in 100 s; not rerun |
| [PY-03](REVIEW-2026-12-11.md#py-03) | `py03_ic.py` | `h=5`, `phi=0.95`: `sd(ic) sqrt(n)` 2.10, 36.2% past 1.96 | identical |
| [PY-04](REVIEW-2026-12-11.md#py-04) | `py04_ssc.py` | 90% interval, 3 bins, `n=30`: mean `ssc` 0.8203 | identical |
| [PY-06](REVIEW-2026-12-11.md#py-06) | `py06_cholZ.py` | Cholesky succeeds on the returned matrix for 0 of 50 inputs | identical |
| [PY-07](REVIEW-2026-12-11.md#py-07) | `py07_solve.py` | `ridge=0` on the collinear system: finite coefficients 15.9, 15.4, -14.9 | identical |
| [BANK-04](REVIEW-2026-12-11.md#bank-04) | `bank04_defaults.py` | 24 lines | identical |
| [STR-01](REVIEW-2026-12-11.md#str-01) | `str01_grid.py` | 3 seeds; selected slot changes 88.2 times per 1,000 rows | identical |
| [STR-02](REVIEW-2026-12-11.md#str-02) | `str02_eta.py` | excess MSE (x1e-4): 233.1 at `average_eta=1`, 106.2 at 10 | identical numbers (one line differs in the order a dict prints) |
| [STR-04](REVIEW-2026-12-11.md#str-04) | `str04_sigma.py` | `half_life=inf`, row 30: median `sigma` 1.37 against a true 1.08 | identical |
| [STR-05](REVIEW-2026-12-11.md#str-05) | `str05_ljung.py` | `h=50`, `phi=0.95`: P(Q > 18.31) = 0.115 | identical |

So each of these stands with the numbers it had. [PY-05](REVIEW-2026-12-11.md#py-05), [PY-08](REVIEW-2026-12-11.md#py-08), [PY-09](REVIEW-2026-12-11.md#py-09), [PY-10](REVIEW-2026-12-11.md#py-10), [STR-03](REVIEW-2026-12-11.md#str-03), [BANK-01](REVIEW-2026-12-11.md#bank-01),
[BANK-02](REVIEW-2026-12-11.md#bank-02), [BANK-03](REVIEW-2026-12-11.md#bank-03) and [BANK-05](REVIEW-2026-12-11.md#bank-05) were not rerun (no script of their own in the earlier folders that
runs in the time allowed, or no changed file cited).

### LIM: the changes' own claims, tested

| claim (changelog, plan entry 700, unless said) | what ran | result |
|---|---|---|
| "The defaults, the outputs and the saved states are as they were" | `every_kind_xbuild.py`: 49 kinds, 240 rows, outputs of both halves and the saved state hashed | held for 45 kinds, byte for byte. The four that differ (`glm`, `amf_regressor`, `hoeffding_tree_classifier`, `hoeffding_tree_regressor`) are the kinds plan entries 693 to 697 changed in the same range |
| "each cap that ran before runs the same" | `caps_build.py`, `ops_caps.py`, `load_caps.py` | did not hold: [LIM-01](#lim-01) |
| a cap above the total is refused at build "naming both and the total that would hold it" | `caps_build.py`, `ops_caps.py` | held for the bank, `with_windows`, `bars` and `drift_options`' cap; a cap of exactly the total builds; `bars`' message offers `inf`, which `bars` refuses ([LIM-04](#lim-04)) |
| where no total is set the bound is 1 GiB; `inf` lifts it | `caps_build.py` | held: 1 GiB builds, 1 GiB + 1 is refused, 2 GiB, 2^63 and 2^64 - 1 build under `inf` |
| the unset total only notices | `default_total.py`: groups counted at 256 MiB each | held: six groups (1,534 MiB counted) taken with one notice past half and one past 1 GiB; with 1 GiB written the fifth group is refused |
| `hmm`'s `n_components` is held only to the cap, and to 2^28 | `lifts.py` | held: 1,025 and 2,000 build under a cap that holds them; 2^28 + 1 is refused |
| a lag ring's 2^20, `horizon_rows`' 2^19 and a refit's 2^20 rows are the bound where no cap is written, and a written cap lifts them | `lifts.py`, `lifts_json.py` | held: each is refused one past its bound with no cap and builds under a cap that holds its bytes; through an edited dict spec the Rust check answers as the builder does |
| `half_space_trees`' height is bounded by the cap, 58 only for the count | `lifts.py` | held: 17, 20 and 22 build under a cap that holds them; 59 is refused |
| "`ar`'s order stays at 2^20" | `ar_order.py` | held: an order of 2^20 + 1 is refused with a 1 GiB cap written; a listed lag of 2^20 + 1 builds under a 64 MiB cap |
| `giacomini_white` takes its own cap, 256 KiB by default | `gw_cap.py` | held; per target, not per group ([LIM-06](#lim-06)) |
| `audit`'s `distinct_cap`, `corrchange`'s row form, `krls`'s clock window, `random_cut_forest`'s derived default, `rcov`'s rings and the 256 MiB warm-ups follow a written cap | not run | could not test in the time; read only as far as the spec layer's checks |
| how-to: "`ModelBank.load` refuses immediately" when the loaded state exceeds `max_total_bytes` | `load_caps.py` | did not hold (both builds): the load succeeds and the next chunk is refused ([LIM-03](#lim-03)) |
| a refusal at load names the cap that would take the state | `load_caps.py` | held: "Load it with max_state_bytes of at least 776024"; a cap of 776,024 loads and 776,023 is refused |
| a state saved at `52bab89` loads at `2e11f39` at the defaults | `every_kind_xbuild.py load`, `load_caps.py` | held for 48 of 49 kinds. 46 continue with exactly the output the saving build gives; `amf_regressor` and `hoeffding_tree_classifier` continue as the newer build's own run does; `hoeffding_tree_regressor` is refused as "damaged" (see Leads) |
| plan entry 694 (same range): an AMF forest past the cap is refused at load | `load_caps.py` | held: a forest saved under 4 MiB and loaded under 64 KiB was cut to 65,846 bytes without a word at `52bab89` and is refused at `2e11f39`, naming 3,839,792 |

### LIM: checked and found sound

- The three layers agree on a written cap. The Python builder passes the cap through and calls
  the Rust spec check, so a builder and an edited dict spec get the same answer (`lifts_json.py`);
  the bank adds only the comparison with the total. The one case where a spec is accepted at one
  layer and refused at the next is the documented one: a spec with a 2 GiB cap builds alone and
  the bank refuses it under the default total. No case was found where a layer silently changes
  a written cap.
- A written cap on one spec and none on its neighbours: each spec is checked on its own and the
  neighbours keep their defaults (read).
- A refused chunk leaves the bank as it was: the state's hash is unchanged and a later chunk of
  groups already held is learned (`total_midstream.py`).
- Caps at load: a state saved under a large cap loads under any cap that holds what the file
  holds and is refused below it in the cap's own words, never as damage; a state saved under no
  written cap and holding more than the default loads with a notice; each build loads the
  other's embargo states, which are byte-identical (`load_caps.py`). A state saved at `2e11f39`
  under a 128 MiB cap is refused by `52bab89` in its ceiling's words, as expected of the older
  build.
- The probes' cap (`probe_cap`, the larger of the written cap and 1 GiB) costs nothing at ordinary
  sizes: 49 kinds build in under a millisecond under both builds (`build_cost_kinds.py`).
- The conformal ring's cap arithmetic: the largest window that builds is exactly
  `(cap - 64) / 24` at five caps, and the refusal past it names the bytes that take it.
- `giacomini_white`: Python's count of the state and the Rust check agree to the byte.
- The AMF builders' documented node counts against the cap agree with the Rust budget (read and
  recomputed).
- `half_space_trees`' docstring figure for the default forest (81,785 bytes for 10 trees of
  height 8) follows from the bytes the refusals name at other shapes: 16 bytes a node and 25
  fixed (20,971,385 for 10 trees of height 16; 4,194,313 for one tree of height 17).
- The remaining `_spec_*.py` changes in the range are docstring rewordings of the ceiling ("at
  most the bank's `max_total_bytes`") and of the lifted counts; none changes what a builder
  writes into the spec.
- The Python docstrings, the Rust refusals and the how-to agree on the moved limits that were
  run: 2^20 lags, 2^19 horizon rows, 2^20 refit rows, `hmm` 2^28, `half_space_trees` 1 to 58,
  256 KiB for `giacomini_white`, 1 GiB for the unset total. The changes to `polars/ops.py`,
  `polars/_formula.py`, `polars/_bank.py`, `polars/_frame.py` and `polars/stream.py` are the
  ceiling's removal (the Python-side bound becomes the width of the count, 2^64 - 1) and the
  docstrings' wording; the Rust side then holds the cap to the total, as run in `ops_caps.py`.
- The default total. 1 GiB is, in the code's own words, "the one figure of the bounded-state
  policy that no principle sets"; the default per-group cap is that over 4,096. A default tied
  to the machine's memory would make the same call notice on one machine and not on another,
  and one tied to the count of groups cannot be known before the stream is read; a fixed figure
  that only notices is a reasonable choice. What the figure means in memory is another matter:
  by [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) the notice at 1 GiB counted arrives at about 5.5 GiB resident for small `ewridge`
  groups and 27 GiB for `seqtest` groups, and by [LIM-02](#lim-02) not at all for conformal rings. In the
  other direction, a ring that settings size is counted at its most before its pages are
  touched: six groups counted at 1,534 MiB held 25 MiB resident (`default_total.py`).

### LIM: leads not confirmed

- `hoeffding_tree_regressor`: a state written by the `52bab89` build is refused by `2e11f39` as
  "damaged, since its trees have the wrong shape". Both commits write schema number 74, and the
  changelog says a state "of 73 or before" is upgraded with the new per-leaf sums, so two
  layouts share one schema number between unreleased commits. No released state was available
  to test, and a state from an unreleased commit is not a promise; left to the tree area.
- Whether other row-counted rings are missing from the total as the conformal ring is ([LIM-02](#lim-02)).
  The feature KS ring and the lag rings are counted as settings parts (read); the rest were not
  tried one by one.
- Whether any kind other than the AMF forests still shrinks at load under a smaller cap instead
  of refusing (the forests did at `52bab89`).
- The total printed in older notices as `1.073741824e9` (a float's default form); cosmetic,
  older, not pursued.
- The lag clamp's effect on a diagnostic's numbers past 2^20 lags was not measured: no run that
  large fits the time or memory allowed.

<a id="area-hard"></a>
## The hard rules and the older builds (HARD)

*1 finding; both builds side by side on a catalogue of cases. One more entry, HARD-02, is this area's count of [KISH-02](#kish-02) and is not counted.*

<a id="hard-01"></a>
### HARD-01: The adaptive leaf of `hoeffding_tree_classifier` still picks between its two predictors by rounding noise where a fresh leaf has a zero-inflated feature; the change that removed the other cases moved unit-weight outputs the changelog calls bit-identical

- Severity: Low at `2e11f39` (the same mechanism was 4 or 5 rows a run at `52bab89` and
  `47f0246`, where it was not filed). Confidence: high.
- Checked: run, three builds (`a_htc_unit.py` with `out/a_htc_unit.txt` and
  `out/a_htc_unit_b1.txt`; `a_htc_lean.py` with `out/a_htc_lean.txt`; `a_htc_count.py` with
  `out/a_htc_count.txt`; `diff3.py`). The changelog's sentence is also filed, with another
  cause, as [KISH-04](#kish-04) by the tree-weights area; count the sentence once, there.
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hard-01).
- Where: `crates/rheon-core/src/hoeffding_tree_classifier.rs:1029-1051` (`nb_lean`: the lean is
  `mix_cov / mix_var` clamped to 0..1 whenever `mix_var > 0`), `:1474-1485` (`lean_terms`),
  `:1494-1512` (the new shortcut, taken only when `leaf.mixed` is empty), `:1516-1524` and
  `:1541-1565` (the hurdle path and the softmax, taken otherwise), `:1576-1610` (`score_mix`:
  the sums `mix_cov`, `mix_var`).
- What the code does (read): under `merit_preprune` (the default) with
  `leaf_prediction="adaptive"` (the default) a leaf predicts `s + a (b - s)`, `s` its class
  shares and `b` naive Bayes. The lean `a` is `A / B` clamped to 0..1, with
  `A = sum w <b - s, e_y - s>` and `B = sum w |b - s|^2` over the rows the leaf has seen. On a
  fresh leaf no feature yet gives naive Bayes a likelihood term, so `b` equals `s` in exact
  arithmetic. Where `b` is computed through `exp(log(p))` and a softmax it comes out as `s`
  plus or minus one unit in the last place. The row then adds about `1e-17` to `A` and `1e-32`
  to `B` (run). `B > 0` passes, `A / B` is about `±1e15`, and the clamp returns 1 or 0 by the
  sign of the rounding residue. The first row on which naive Bayes really differs from the
  shares is read with that lean. At `2e11f39` a leaf with no zero-inflated ("mixed") feature
  writes the shares directly when no feature is scored, so `A` and `B` stay exactly 0 and the
  leaf reads its shares until it has evidence. A leaf that has seen both an exact zero and a
  nonzero value on a feature skips that shortcut and still collects rounding-size sums. Which
  term of the hurdle path fails to cancel was not traced.
- First principles (derived): `A / B` is the least-squares slope of `e_y - s` on `b - s`. When
  `|b - s|` is of the size of one rounding error `eps` of a probability (`1.1e-16`), the
  numerator is of size `eps` and the denominator `eps^2`: the slope carries no information, and
  its sign is the sign of a rounding residue. The project's rule for early data is to guard by
  the estimate's identifiability; the guard here is `B > 0`, which a denominator of `1e-32`
  passes. A lean that is unidentified should read as "no evidence", the shares, which is what
  the comment at `:1037-1040` says the code does ("a leaf with no evidence (`B == 0`) predicts
  its shares").
- Shows up when (run; a 3,000-row frame of `mkdata3.py`, three classes, unit weights, three
  splits in each run; "F3" is three Gaussian features, "F4" adds one zero-inflated feature):

  | setting | build | rows that fell in a leaf whose sums were of rounding size (`0 < B < 1e-20`) | of them, rows where naive Bayes differed from the shares for real, with `abs(b - s)` |
  |---|---|---:|---|
  | F4, `grace_period=50` | `52bab89` | 19 | 4 (0.0933, 0.05, 0.0583, 0.0906) |
  | F4, `grace_period=50` | `2e11f39` | 1 | 1 (row 456: 0.0933) |
  | F3, `grace_period=50` | `52bab89` | 452 | 5 (0.835, 0.654, 0.161, 0.0984, 0.197) |
  | F3, `grace_period=50` | `2e11f39` | 0 | 0 |
  | F4, default `grace_period` | `52bab89` | 24 | 4 (0.0233, 0.0647, 0.06, 0.0225) |
  | F4, default `grace_period` | `2e11f39` | 1 | 1 (row 962: 0.0225) |

  Row 456 of the F4 run, label `b`. At `52bab89` the leaf held `A = -2.73e-18`,
  `B = 1.87e-32`, read its shares and gave `(0.0672, 0.5336, 0.3992)`. At `2e11f39` the same
  leaf held `A = 3.07e-17`, `B = 1.56e-32`, read naive Bayes and gave
  `(0.0570, 0.6041, 0.3389)`. Row 511 of the F3 run, label `c`: at `52bab89` `A = 4.45e-17`,
  `B = 1.17e-31`, naive Bayes, `(0.0205, 0.0985, 0.8811)`, class `c`; at `2e11f39`
  `A = B = 0`, the shares, `(0.0662, 0.5365, 0.3973)`, class `b`.

  Between the two builds, same stream, unit weights (`out/a_htc_unit.txt`): F4 with
  `grace_period=50`, 2 rows differ by more than `1e-9` (largest 0.0704 in a probability); F3, 4
  rows (largest 0.484) and the class on one row; F4 at the default `grace_period`, 2 rows
  (0.0527). With `leaf_prediction="naive_bayes"` at most 15 rows of a field differ, by at most `2.2e-16`.
  With `leaf_prediction="majority"`, and with `merit_preprune=False`, the same bits. `47f0246`
  and `52bab89` give the same bits in all 13 settings (`out/a_htc_unit_b1.txt`). In the
  catalogue this is the one case of 1,406 with a difference no entry announces
  (`e3:tree:htc unit weights`: 114, 32 and 51 rows of `p_a`, `p_b`, `p_c`, first row 456,
  largest 0.0406, 0.0704, 0.0603).
- Better answer: add a row's terms to the sums only when its `var` is above the rounding floor
  of a difference of two probabilities, `C (8 eps)^2` with `C` classes and `eps = 2.2e-16`
  (derived: `9.5e-30` for three classes), and treat sums below it as zero when a state is
  loaded. The floor can be absolute because `b` and `s` are probabilities. In these runs the
  largest rounding-size `B` a leaf held ahead of a real row was `1.3e-30`, summed over many
  rows, and the smallest real one-row term was `0.0225^2 = 5.1e-4` (derived), more than twenty
  orders apart. Or make the hurdle path write the shares, as the other path now does, whenever
  none of its terms depends on the class. And correct the changelog's sentence (see On
  record).
- Cost: one comparison a learned row; no state bytes; the outputs of the rows named move (one
  row a run here). A state saved with rounding-size sums keeps them until the leaf's first real
  row unless the loader clears them.
- On record: the changelog entry of plan entry 695 says "Also fixes a 1-ULP `exp(log(p))`
  roundoff in `hoeffding_tree_classifier::write_nb_into` when zero features are scored" and
  "Unit-weight outputs and `river` oracles are bit-identical". The code comment at `:1494-1499`
  names the lean as what the roundoff fed. So the mechanism is known and the commits removed
  most of it. What the record does not say is that a leaf with a mixed feature keeps it, and
  that removing it moved the default classifier's unit-weight probabilities (by up to 0.484
  here, and one class). The entry's "Moves:" line names `hoeffding_tree_classifier.class` and
  `.p_*` without saying at which weights. No decision is reopened.
- New or older: the rounding-decided lean is older (the same bits at `47f0246` and `52bab89`).
  The 26 commits cut it from 4 or 5 rows a run to at most 1 here. The unannounced move of
  unit-weight outputs is new at `2e11f39`.

<a id="hard-02"></a>
### HARD-02: Every `hoeffding_tree_regressor` state written by `52bab89` is refused by `2e11f39` as "damaged" (this area's count of KISH-02)

- Severity: Medium. Confidence: high.
- Checked: run (`crossload3.py`, `c3_report.py`, `c3_detail.py`, `c3_trees.py`), states of two
  builds loaded by the third. **Counted under [KISH-02](#kish-02)** of the tree-weights area, which filed
  the same defect with its cause; this entry is the catalogue's count and is not a second
  finding.
- **At `2e0494b` (update of 2026-12-13, run):** Stands. See [its entry](REVIEW-2026-12-11-UPDATE-2-STATUS.md#hard-02).
- Where: `crates/rheon-core/src/hoeffding_tree_regressor.rs:1471-1491` (the older layout is
  translated only `if s.schema_version < 74`), `:1492-1497` (the refusal),
  `crates/rheon-core/src/lib.rs:1348` (`SCHEMA_VERSION = 74`, the number `52bab89` already
  writes), `crates/rheon-core/src/hoeffding_tree_classifier.rs:2352-2365` (the classifier's
  translation, on the same condition).
- What the code does: `47f0246` writes schema number 73; `52bab89` and `2e11f39` both write 74
  (run, `out/c3_detail.txt`, part 1). The state of case `e3:tree:htr unit weights` is 21,149
  bytes from both older builds and 21,437 from `2e11f39`: `52bab89`'s file carries the number
  74 and the older tree layout. The loader fills the new fields only for a file below 74
  (read).
- First principles: as [KISH-02](#kish-02) (a schema number is all a loader has to tell two layouts
  apart). The file is whole; "damaged" sends the user to look for corruption that is not
  there, as in [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01).
- Shows up when (run): 22 of 22 `hoeffding_tree_regressor` states written by `52bab89` are
  refused, 5 at unit weights and 17 with a weight column, with "it is damaged, since its trees
  have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its
  input" (17 ungrouped, 5 naming a group). Giving the same spec again at the load changes
  nothing (3 cases tried). The state `47f0246` wrote for the same case and rows loads in all
  22: the 5 unit-weight ones and the weighted one with `merit_preprune=False` continue bit for
  bit as `2e11f39`'s own run, the other 16 (all weighted) differ from it, as the entry of plan
  entry 695 says weighted streams do. The 17 `hoeffding_tree_classifier` states of `52bab89`
  all load. 3 continue bit for bit (the two with `merit_preprune=False`, and
  `min:hoeffding_tree_classifier` at unit weights). The other unit-weight state differs on one
  row by `1.73e-18`. The 13 weighted ones differ from `2e11f39`'s own run, 9 of them from the
  first row after the cut, which these runs cannot separate from the announced move; the
  schedule effect [KISH-02](#kish-02) reports for the classifier is not shown by these outputs.
- Better answer, Cost: as [KISH-02](#kish-02).
- On record: the entry of plan entry 695 says "a state of 73 or before loads" and "schema 73
  was never released". The entries of plan entries 696 and 697 say "`SCHEMA_VERSION` stays
  `73`"; both builds write 74.
- New or older: new at `2e11f39`.
- **The lead's note:** Counted under [KISH-02](#kish-02), which gives the cause. This entry is kept for its count over the whole catalogue, 22 of 22 states, and is not in this record's tables.

### HARD: what was read and run

The runs of Parts A to D were made by one reviewer. A second read every script and output named below, made three short runs of its own (`a_htc_lean.py`, `a_htc_count.py`, `d_time3b.py`), wrote three readers that only summarise files already on disk (`c3_writer.py`, `c3_trees.py`, `d_sum.py`), and wrote the text.

Method (run): every statement marked `run` comes from the built library, driven through the
public Python API with the same frames and the same chunks under the builds at `47f0246`,
`52bab89` and `2e11f39`, the outputs and the saved states compared bit for bit. Source at
`2e11f39` was read only to place a finding: in
`crates/rheon-core/src/hoeffding_tree_classifier.rs` the leaf's fields, `nb_lean`,
`lean_terms`, `write_nb_into`, `score_mix`, the split schedule and the loader (`:540-640`,
`:1017-1051`, `:1448-1610`, `:2232-2251`, `:2352-2365`);
`crates/rheon-core/src/hoeffding_tree_regressor.rs:1468-1498`; and the changelog entries of
plan entries 693, 694, 695, 696, 697, 700 and 666. Nothing else of the 26 commits was read
here. Scripts are in the scratch folder `scratch/ext-hard-rules/`, outputs under its `out/`.

**Part A, the two builds side by side** (run; `dump.py`, `diff3.py`, `statediff3.py`;
`out/diff3_all.txt`, `out/statediff3.txt`). 1,597 catalogue cases offered: the update's 1,148
plus 449 written for this extension (324 linear specs at 1 to 40 features, 32 tree specs, 32
forest specs, 19 `glm` specs, 42 specs on options that are new). Each case is fed in chunks of
257 rows on one thread, its state saved after row 1,285 (771 on the 1,500-row frame) and at the
end.

| | cases |
|---|---:|
| offered | 1,597 |
| ran under both builds | 1,406 |
| refused by both builds | 150 |
| refused by `52bab89`, run by `2e11f39` (new options, caps past 64 MiB) | 41 |
| refused by `2e11f39`, run by `52bab89` | 0 |

On the 1,406: 18,460 output fields and 3,247,800 rows compared; 2,800 state files compared
(1,400 cases, mid-stream and end; 6 `glm` cases are left out of the state comparison because
the builder's own output differs, `emit_error_inflation: False -> True`). 1,308 cases have no
differing bit in any field and 98 have a moved field; 2,567 state files are the same bytes and
233 differ (derived: sums of the groups in `out/statediff3.txt`). One of the cases refused by
both builds is refused by the harness's own mistake (`x:glm gamma` names a target column its
frame does not have), so that case tested nothing.

**Part B, the hard rules at `2e11f39`** (run; `runb.sh`, `cmpdumps.py`, `b3_zero.py`,
`b3_causal.py`, `b_once5.py`; `out/cmp_b3_*.txt`, `out/b3_zero_lab3.txt`,
`out/b3_causal_lab3.txt`, `out/b_once5_lab3.txt`). Counts are in the section "Part B" below.
Chunk sizes run: 1, 7, 13 (with a save and a load at every boundary), 61 (three threads), 97
(the lazy path), 257 (the reference) and the whole frame in one chunk. Every size is constant
within a run, the last chunk shorter; a run with chunk sizes that vary inside one stream was
not made.

**Part C, older states under the newest build** (run; `runc.sh`, `crossload3.py`,
`c3_report.py`, `c3_detail.py`, and the readers `c3_writer.py`, `c3_trees.py`;
`out/c3_report_b1.txt`, `out/c3_report_b2.txt`, `out/c3_detail.txt`, `out/c3_writer.txt`,
`out/c3_trees.txt`). The mid-stream state of every case an older build ran is loaded by
`2e11f39` with no spec given and the stream continued in the same chunks: 1,354 states written
by `47f0246` (1,267,120 continued rows, 14,595 fields on those that loaded) and 1,406 written
by `52bab89` (1,406,960 rows, 18,330 fields).

**Part D, time** (run; `rund.sh`, `d_time3.py`, `d_time3b.py`, `d_sum.py`; `out/d_time3.jsonl`,
`out/d_sum.txt`, `out/d_time3b.jsonl`, `out/d_sum_b.txt`). 24 specs, one thread, two repeats a
pass, passes in the order `52bab89`, `2e11f39`, `2e11f39`, `52bab89`. Six of the 24 were
refused in the first pass for a missing argument of the script's own (`pa` without
`half_life`; `quantile`, `expectile`, `lasso` without their required argument); `d_time3b.py`
is the same script with those arguments given, run in the same order.

**Not run.** Memory per row: `d_mem3.py` exists and left no output, and was not run for this
file; the only size evidence is the saved state's bytes that `d_time3.py` records. The Rust
unit tests cannot be run. The scripts of [RUN-01](REVIEW-2026-12-11.md#run-01) to [RUN-10](REVIEW-2026-12-11.md#run-10) were not rerun. `catalog.py` was used
through the other scripts and not read in full. Nothing was built, installed or fetched.

### HARD: Part A: which plan entry explains each moved case

All 98 cases with a moved field (run, `out/diff3_all.txt`, the list at its end):

| plan entry | cases that moved | which |
|---|---:|---|
| 693, `glm` gate | 53 | every one a `glm` with `standardize=True`: 18 of the diagnostics matrix, 15 of the 1-to-40-feature family, 16 of the `glm` family, and `min:glm`, `rs:glm`, `std:glm`, `x:glm binomial calibration` |
| 694, forests | 15 | every one a forest with no `max_state_bytes` given |
| 695, tree weights | 29 | 13 classifier and 16 regressor cases, every one with a weight column and `merit_preprune` left on |
| 696, 697, 700, 666 | 0 | |
| none | 1 | `e3:tree:htc unit weights` ([HARD-01](#hard-01)) |

- Plan entry 693 (run): `pred_*`, `resid_*` and `withheld_reason` moved in 53 cases each. On
  the same specs 18 further fields moved that the entry's "Moves:" line does not name (109
  case-and-field pairs): `sigma`, `zscore`, `studentized`, `lo_*`, `hi_*`, `coverage_*`,
  `conformal_p`, `abs_resid_q*`, `autocorr`, `cusum`, `cusum_sq`, `break_wald`, `ic`, `r2`.
  They follow from the rows now withheld. 94 of 96 state files of these specs differ, in the
  bank's residual statistics only and with no change of size; all 70 state files of `glm` with
  `standardize` off are the same bytes.
- Plan entry 694 (run): 30 of 34 state files of forests with no cap given differ (node counts
  203 -> 607 and 233 -> 2,569 mid-stream in the two examples printed; 0.47 MB to 13.1 MB
  larger). The 4 that do not are two cases that did not move at all. With a cap given no
  output moves, and 37 of 38 state files differ only by the new `cap_warned` field (12 to 24
  bytes).
- Plan entry 695 (run): on the weighted regressor cases 12 further fields moved that the
  "Moves:" line does not name (12 case-and-field pairs: `sigma`, `zscore`, `lo`, `hi`,
  `coverage`, `hit_rate`, `ic`, `r2`, and the four `leaf_lo_*` / `leaf_hi_*`). At unit weights
  no regressor output moved, while all 10 of its state files differ (the new `stats_w2` and
  `resid_w2`, 72 to 468 bytes, and `last_split_attempt` on its new scale, 54.0 -> 0.0 in the
  example). At unit weights 2 of 4 classifier state files differ (`last_split_attempt`
  124.46 -> 50.0, and `mix_cov` in its last digit). With `merit_preprune=False` nothing moved
  in either tree.
- Plan entry 666 (run): 309 of the 324 linear cases at 1 to 40 features are the same bits in
  every field and every state; the other 15 are the `glm` cases of plan entry 693.
- Every other kind (run): 2,484 state files are the same bytes and no field differs.
- 9 case-and-field pairs an entry names did not move (3 `glm`, 6 forest).
- Refusals (run): the 41 cases only `2e11f39` runs are 12 with `glm`'s `max_error_inflation`
  or `emit_error_inflation`, 9 with `leaf_interval_kind` or `leaf_conformal_window_rows`, 7
  with `nb_prior` or `nb_prior_odds`, and 13 with `max_state_bytes` at 128 MiB. One more case,
  a cap of 2 GiB, is refused by both with different words (`2e11f39`: "above max_total_bytes
  of ... (1 GiB) where none is set").
- Warnings (run): the only warning that appears or disappears is the forests' new notice ("a
  tree of the forest reached its node budget ..."), counted 14 times ungrouped and 10 times
  naming a group.

### HARD: Part B: the hard rules at `2e11f39`

| rule | result | counts (run) |
|---|---|---|
| A zero-weight row learns nothing and moves no clock | held | 336 weighted specs (244 linear, 30 tree, 22 forest, 7 `glm`, 33 on new options), each fed with and without its zero-weight rows: 2,235 fields on 672,552 rows of weight above 0, no differing bit; the model's part of all 336 end states the same bits. 113 specs with no weight column skipped. In the look-ahead runs, 2 zero-weight rows had their target changed in each of 93 weighted runs and nothing but the row's own fields moved |
| No look-ahead | held | 124 tree, forest, `glm` and new-option cases (32, 32, 19, 41), 7 single-target changes and 3 cut-row replacements each: no field moved before the changed row's learn row, no pre-target field moved on the row itself. 1 case skipped (its spec is refused: the 2 GiB cap). The 3 controls, judged on a wrong delay or grouping, fail as they must |
| Chunk invariance | held | chunks of 7 and one chunk, each against chunks of 257: 1,447 cases, 17,698 fields, 3,370,800 rows, 1,447 end states the same bytes. Chunks of 1; chunks of 13 with a save and load at every boundary; chunks of 61 on three threads; the lazy path at `chunk_size=97`: 124 cases (the tree, forest, `glm` and new-option families), 778 fields, 372,000 rows each, and 124 end states the same bytes where a state is written (mid-stream too for chunks of 1; none on the lazy path). No differing bit anywhere. Left out, as documented: the coefficient-carrying fields of a spec with no coefficient schedule (1,068 and 37 case-and-field pairs), which ride on a chunk's last row |
| Run-once | broken in one known place, unchanged | `hmm` with `smooth_span=4`, `gap_cap=5` and a weight column, a zero-weight row 6.0 after the row before it: 49 smoothed values written for 45 stamps, rows 40 and 41 both carrying `[37, 38, 39, 40]`. The other three `hmm` settings write 45 for 45, and `kalman` 55 for 55 in all four. The output is the same text under `52bab89` ([INV-03](REVIEW-2026-12-11-UPDATE.md#inv-03)). No other run-once test is in these runs |

The same zero-weight script under `52bab89` compares 303 specs (the 33 on new options do not
build there): 2,002 fields, 586,224 rows, no differing bit.

### HARD: Part C: older states loaded and continued by `2e11f39`

| written by | offered | refused at the load | loaded | continue bit for bit as `2e11f39`'s own uninterrupted run | of those, also the writer's own run | continue with differences |
|---|---:|---:|---:|---:|---:|---:|
| `47f0246` (schema number 73) | 1,354 | 146 | 1,208 | 935 | 909 | 273 |
| `52bab89` (schema number 74) | 1,406 | 22 | 1,384 | 1,348 | 1,346 | 36 |

"Also the writer's own run" is by `c3_writer.py` (reproduced from the dumps): the writer's
dump and `2e11f39`'s agree on every field after the cut. The other 26 and 2 are `2e11f39`'s
run and not the writer's, because the two builds' own runs differ after the cut (24 `kalman`
and 2 `glm` for `47f0246`; 2 `glm` for `52bab89`). The states that continue with differences
were compared with the writer's own stream only for the forests below.

Refusals, in the loader's words (run):

- `47f0246`, 138 states: "it is damaged, since its residual diagnostics (...) are shaped for
  other features, lags or levels. Load an undamaged copy of the state file, or rebuild it from
  its input" (69 grouped, 69 not; `ewridge` 42, `quantile` 12, `rls` 12, `sgd` 12, `kalman`
  10, `ftrl` 10, `huber` 8, `holt` 6, `krls` 6, `lasso` 6, `pa` 6, `expectile` 4, `glm` 4).
- `47f0246`, 8 states (`ewridge`, `kalman`, `quantile`, `rls`, 2 each): the spec rule on
  `emit_arch_lm` and `emit_white` under a horizon on the clock.
- `52bab89`, 22 states, all `hoeffding_tree_regressor`: "it is damaged, since its trees have
  the wrong shape. Load an undamaged copy ..." ([HARD-02](#hard-02)).

By kind (run):

- `hoeffding_tree_regressor`: from `47f0246`, 22 offered, 0 refused, 6 bit for bit, 16 differ
  (all weighted). From `52bab89`, 22 offered, 22 refused.
- `hoeffding_tree_classifier`: from either build, 17 offered, 0 refused, 3 bit for bit, 14
  differ (13 weighted; 1 at unit weights, one row by `1.73e-18`).
- `amf_regressor`, `amf_classifier`: from either build, 20 and 16 offered, 0 refused, 11 and
  10 bit for bit, 9 and 6 differ. The 15 that differ are the forests saved with no cap. Such a
  state continues as neither stream (`out/c3_detail.txt`, 4 cases, the same from either
  writer): the 523,850-byte, 2,330-node state of `amf_regressor` differs from the writer's own
  stream from row 1 after the cut (largest difference 1.2) and from `2e11f39`'s uninterrupted
  stream from row 0 (1.66), and ends at 15,428 nodes where the writer ends at 2,330 and
  `2e11f39` uninterrupted at 59,990. With the old default given as the cap (262,144) the
  continuation is the same bits as both. The entry of plan entry 694 records this ("it loads
  under the new default and goes on deepening").
- `glm`: from `47f0246`, 89 offered, 4 refused, 76 bit for bit, 9 differ. From `52bab89`, 89
  offered, 0 refused, 82 bit for bit, 7 differ. The fields that differ are residual
  diagnostics (`coverage_*`, `lo_*`, `hi_*`, `cusum*`, `studentized`, `sigma`, `ic`, `r2` and
  the like), not `pred_*` or `resid_*`.
- The linear kinds and `ar` from `47f0246` (`ewridge` 68, `quantile` 37, `rls` 36, `ftrl` 16,
  `sgd` 16, `krls` 9, `holt` 8, `huber` 8, `lasso` 8, `pa` 8, `ar` 5: 219 states) differ in
  `cusum_*`, `cusum_sq_*` and `break_wald_*`. From `52bab89` every state of these kinds
  continues bit for bit, so this is the update's change and not these 26 commits'.
- Every other kind: from `52bab89`, 44 of the 49 kinds (1,242 states) load and continue bit
  for bit in every state. From `47f0246`, 31 kinds (81 states) do; `kalman` and `expectile`
  lose only their refused states.

Of the 157 states of `52bab89` in the class [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01) names (clock, `embargo`, no `horizon_rows`,
one of `emit_breaks`, `emit_specification`, `emit_robust_se`), 155 continue bit for bit and 2
differ (`glm`, as above).

A stream can continue bit for bit and still end in a state whose bytes differ from the
uninterrupted run's: `glm` 40 states (from `47f0246`) and 46 (from `52bab89`), `ewridge` 2
from either, `hoeffding_tree_regressor` 1 (from `47f0246`). Not investigated (see Leads).

### HARD: Part D: time per row, `2e11f39` against `52bab89`

Run on a shared x86_64 machine, one thread. The one-minute load average was 6.8 to 7.4 during
the first pass and 3.2 to 3.5 during the second (the six specs `pa`, `quantile`, `expectile`,
`lasso`). Each figure is microseconds a row, the best and the worst of four timings a build
(`out/d_sum.txt`, `out/d_sum_b.txt`). A difference is called readable only where the two
builds' ranges do not overlap.

| spec | `52bab89` best .. worst | `2e11f39` best .. worst | ratio of bests | readable? |
|---|---|---|---:|---|
| `ewridge`, 5 features | 0.841 .. 2.540 | 1.062 .. 1.375 | 1.26 | no |
| `ewridge`, 5 features, clock, `embargo=5` | 1.449 .. 2.625 | 1.420 .. 2.192 | 0.98 | no |
| `ewridge`, 5 features, 1,000 groups | 2.380 .. 3.463 | 2.134 .. 4.029 | 0.90 | no |
| `ewridge`, 40 features | 1.263 .. 1.387 | 1.248 .. 1.976 | 0.99 | no |
| `rls`, 5 features | 0.462 .. 0.641 | 0.438 .. 0.668 | 0.95 | no |
| `rls`, 40 features | 2.214 .. 4.633 | 1.967 .. 2.230 | 0.89 | no |
| `huber`, 20 features | 0.831 .. 1.165 | 0.764 .. 1.537 | 0.92 | no |
| `pa`, 20 features | 0.484 .. 0.589 | 0.495 .. 0.605 | 1.02 | no |
| `pa`, 100 features | 1.157 .. 1.261 | 1.169 .. 1.594 | 1.01 | no |
| `pa`, 200 features | 2.058 .. 2.457 | 2.199 .. 2.493 | 1.07 | no |
| `quantile`, 20 features | 1.337 .. 1.465 | 1.409 .. 1.731 | 1.05 | no |
| `expectile`, 20 features | 3.048 .. 3.291 | 3.006 .. 3.385 | 0.99 | no |
| `lasso`, 40 features | 1.912 .. 2.229 | 1.851 .. 2.448 | 0.97 | no |
| `glm` Poisson, 5 features, `standardize` default | 1.157 .. 1.522 | 1.419 .. 2.045 | 1.23 | no |
| `glm` Poisson, 5 features, `standardize=False` | 0.892 .. 1.185 | 0.842 .. 1.737 | 0.94 | no |
| `glm` Poisson, 20 features, `standardize` default | 6.334 .. 8.690 | 7.461 .. 9.548 | 1.18 | no |
| `hoeffding_tree_regressor`, 5 features | 0.769 .. 1.014 | 0.780 .. 1.397 | 1.01 | no |
| `hoeffding_tree_regressor`, 5 features, weight | 0.864 .. 1.106 | 0.796 .. 1.910 | 0.92 | no |
| `hoeffding_tree_classifier`, 5 features | 0.784 .. 1.137 | 0.780 .. 1.112 | 1.00 | no |
| `hoeffding_tree_classifier`, 5 features, weight | 0.982 .. 1.138 | 1.005 .. 1.175 | 1.02 | no |
| `amf_regressor`, 5 features, default cap | 6.499 .. 7.989 | 52.083 .. 54.738 | 8.01 | yes |
| `amf_regressor`, `max_state_bytes=262144` | 6.036 .. 11.189 | 7.222 .. 10.909 | 1.20 | no |
| `amf_classifier`, 5 features, default cap | 12.927 .. 15.983 | 64.368 .. 67.656 | 4.98 | yes |
| `amf_classifier`, `max_state_bytes=262144` | 12.750 .. 17.207 | 11.174 .. 20.086 | 0.88 | no |

What can be said plainly:

- The two forests at their new default cap are 8.0 and 5.0 times slower a row over 20,000
  rows of 5 features, and the saved state goes from 472,352 to 105,188,626 bytes (regressor)
  and from 459,709 to 39,177,213 (classifier). That is the recorded choice of plan entry 694
  (deeper trees); the forest area judges it. With the old cap given the time is level within
  the noise.
- For every other spec the machine's load makes the difference unreadable: no pair of ranges
  is disjoint. The two `glm` specs with `standardize` left at its default are 23% and 18%
  slower by their best times while the one with `standardize=False` is not; with overlapping
  ranges that is a lead, not a measurement.
- Plan entry 666's loop: `pa` at 20, 100 and 200 features is within 7% either way and inside
  the spread; neither a gain nor a loss can be read on this machine.
- Saved state sizes are the same under both builds for every linear spec timed. The regressor
  tree's grows by 8,233 and 2,819 bytes (187,441 -> 195,674; 198,615 -> 201,434) and the
  classifier tree's changes by -68 and -2,350 (27,043 -> 26,975; 20,163 -> 17,813).

### HARD: earlier findings this change bears on

- [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01), [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01), [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03) (one defect): stands, same size. Evidence (run): of 1,354 states
  written by `47f0246`, `2e11f39` refuses 138 as "damaged, since its residual diagnostics ...
  are shaped for other features, lags or levels" (69 grouped, 69 not) and 8 more by the
  `emit_arch_lm` / `emit_white` spec rule. The update counted 138 and 8 under `52bab89`, of
  947 states. Of the 145 states of `47f0246` in the named class, 138 are refused and 7
  continue bit for bit. The message is now at `crates/rheon-polars/src/stream.rs:2009`; `fits`
  is at `crates/rheon-polars/src/checks.rs:543` (read). The two sides are not the same script:
  the update ran its own cross-load script, this pass `crossload3.py` on a larger catalogue.
- [INV-02](REVIEW-2026-12-11-UPDATE.md#inv-02): stands. Evidence (run, `a_cap2.py` under both builds): `out/a_cap2_lab2.txt` and
  `out/a_cap2_lab3.txt` are the same text but for the line naming the build, among it "the
  diagnostics' clock rings hold 43696 bytes, past half of max_state_bytes (262144)" and the
  refusal's "above the default max_state_bytes of 262143". The notice's text is now at
  `crates/rheon-polars/src/stream/state_cap.rs:348` and the refusal's at
  `crates/rheon-polars/src/bank/refusals.rs:211` (read).
- [INV-03](REVIEW-2026-12-11-UPDATE.md#inv-03) (counted under [SSP-01](REVIEW-2026-12-11-UPDATE.md#ssp-01)): stands. Evidence (run, `b_once5.py` under both builds): the
  two outputs are the same text; 49 values for 45 stamps in the fourth `hmm` setting.
  `take_span_smoothed` is now at `crates/rheon-core/src/hmm.rs:2809`, called from
  `crates/rheon-polars/src/stream/span_smooth.rs:46` (read).
- [RUN-01](REVIEW-2026-12-11.md#run-01), [RUN-02](REVIEW-2026-12-11.md#run-02), [RUN-03](REVIEW-2026-12-11.md#run-03) (`ewridge`): not covered by these runs (their scripts were not
  rerun). What bears: all 724 `ewridge` state files and every `ewridge` field of the catalogue
  are the same bits under both builds.
- [RUN-04](REVIEW-2026-12-11.md#run-04) (`corrchange`): not covered by these runs. What bears: its 2 state files and its
  fields are the same bits.
- [RUN-05](REVIEW-2026-12-11.md#run-05) (`glm`'s ridge-dominance notice under `half_life=inf`): not covered by these runs.
  What bears: no warning on a `glm` case appeared or disappeared between the builds.
- [RUN-06](REVIEW-2026-12-11.md#run-06) (`garch`): not covered by these runs; its 8 state files are the same bytes. Not timed
  here.
- [RUN-07](REVIEW-2026-12-11.md#run-07), [RUN-08](REVIEW-2026-12-11.md#run-08) (the Python evaluation and window operators): not covered by these runs.
- [RUN-09](REVIEW-2026-12-11.md#run-09) (`half_space_trees`): not covered by these runs; its 6 state files are the same
  bytes.
- [RUN-10](REVIEW-2026-12-11.md#run-10) (`kalman`): not covered by these runs; all 218 `kalman` state files and every
  `kalman` field are the same bits.

### HARD: the changes' own claims, tested

- Plan entry 695, "Unit-weight outputs and `river` oracles are bit-identical": did not hold
  for `hoeffding_tree_classifier` under `merit_preprune` ([HARD-01](#hard-01); [KISH-04](#kish-04)). Held for
  `hoeffding_tree_regressor` at unit weights (5 cases, no differing bit) and for both trees
  with `merit_preprune=False` (3 cases). The `river` oracles could not be run.
- Plan entry 695, "a state of 73 or before loads": held for the 39 tree states `47f0246` wrote
  (22 regressor, 17 classifier, none refused; the unit-weight regressor ones continue bit for
  bit). A state of `52bab89`, which says 74, is outside the sentence and is refused ([HARD-02](#hard-02)).
- Plan entries 696 and 697, "`SCHEMA_VERSION` stays `73`": did not hold as worded; both builds
  write 74 (`out/c3_detail.txt`, part 1).
- Plan entry 694, "Outputs move only for a forest given no cap on a stream that reached
  256 KiB": held (15 of the 17 forest cases with no cap moved; the other 2 are the same bits,
  states included; none of the 19 with a cap given moved; the counts of 17 and 19 are derived
  from the state files, 34 and 38).
- Plan entry 694, a forest saved with no cap "loads under the new default and goes on
  deepening": held (2,330 -> 15,428 nodes after 1,715 more rows).
- Plan entry 694, a load past `max_state_bytes` is refused: could not test (no such case in
  these runs).
- Plan entry 693, `standardize=False` and `standardize=None` "bit-identical", "Zero state or
  schema changes": held (70 state files the same bytes, no field differs; states under
  `standardize=True` differ in values only, by 0 bytes).
- Plan entry 693, "Moves: `glm.pred_*`, `glm.resid_*`, `glm.withheld_reason`": held for the
  three named; 18 further fields move on the same specs (Part A).
- Plan entry 666, "the same sums to the bit": held on 309 linear cases at 1 to 40 features,
  outputs and states. Its timings (arm64): could not test; on this x86_64 machine `pa` is
  level within the noise at 20, 100 and 200 features.
- Plan entry 700, the outputs and saved states of existing specs are as they were: held on
  every kind the other entries do not move (2,484 state files the same bytes); 13 specs at
  128 MiB that `52bab89` refused now run.

### HARD: checked and found sound

- Zero-weight rows, look-ahead and chunk invariance at `2e11f39`, on the new options too
  (Part B).
- The look-ahead harness itself: its three controls fail as they must.
- Save and load at every 13-row boundary inside one build gives the uninterrupted run's bits
  and end state (124 cases).
- Three threads against one, and the lazy path against the eager one, give the same bits (124
  cases each).
- Every state `52bab89` wrote for a kind other than the regressor tree loads; 1,348 of 1,384
  continue bit for bit, and the 36 that do not are the forests with no cap (recorded), `glm`
  diagnostics (they follow from plan entry 693) and the classifier tree (announced for
  weights; one rounding unit on one row at unit weights).

### HARD: leads not confirmed

- Two `ewridge` states (`ci2:formula target fwd ewm_mean window 6, embargo 7` and
  `ci2:formula target closed=both group embargo 6`) continue bit for bit from either older
  build but end in bytes that differ from the uninterrupted run's end state; so do 40 and 46
  `glm` states. Which path of the state differs was not looked at.
- After its first real row the adaptive leaf's lean is 1 or 0 on one row's evidence (row 456:
  `A / B` = 6.6, clamped to 1; one row later `A` is negative and the lean 0). Whether
  shrinking the ratio toward 0 by its own uncertainty predicts better was not measured.
- `glm` with `standardize` at its default may be about 20% slower a row since plan entry 693
  (Part D); the load was too high to say.
- `a_cap2.py` prints a saved state of 268,735 bytes under a cap of 262,144 with no refusal
  (calibration and breaks, `embargo=600`); the same under both builds. Not traced to the
  update's memory findings.
- `out/statediff3.txt` shows `last_split_attempt` on its new scale in the classifier's
  unit-weight states (124.46 -> 50.0); [KISH-02](#kish-02) reports what a `52bab89` classifier state does
  with the old value after a load. The unit-weight states here showed one row at `1.73e-18`
  and nothing else.
- Memory per row was not measured.

## Status of the earlier findings, first half

*71 of the 145 earlier items at `2e11f39`, each with how it was checked there. "Old" and "new" in these two sections are the builds at `52bab89` and at `2e11f39`.*

| ID | Status at 2e11f39 | Checked | Evidence |
|---|---|---|---|
| [EWR-01](REVIEW-2026-12-11.md#ewr-01) | stands | run (`ewr01_gate.py`, `ewr01_edge.py`, `ewr01_sigma.py`, `ewr01_sigma2.py`, `ewr01_steady.py`) | Outputs identical byte for byte (70, 8, 17, 8, 3 lines). At 10 features, no decay: error over noise 7.491, 3.435, 1.905, 1.417 at 12, 13, 16, 23 rows learned. |
| [EWR-02](REVIEW-2026-12-11.md#ewr-02) | stands | run (`ewr02_scale.py`, `ewr02_warn.py`, `lead_ridge.py`) | Identical (34, 13, 7 lines). Kept share 0.99001, 0.49791, 0.08201, 0.00989, 0.00017 at feature scale 1e-2, 1e-3, 3e-4, 1e-4, 1e-5. |
| [EWR-03](REVIEW-2026-12-11.md#ewr-03) | stands | run (`ewr03_jitter.py`, `ewr03_fix.py`) | Same numbers; only the order of the two withheld-reason counts in a printed list differs (14 lines each). Slope 1.481 where the true one is 10,000, residual rms 1.1152. |
| [EWR-04](REVIEW-2026-12-11.md#ewr-04) | stands | run (`ewr04_weights.py`, `ewr04_pattern.py`) | Identical (10, 69 lines). Weights times 1e-3: 0 of 20,000 rows served; times 1e-2: first served at row 2,073; times 0.1: 115; times 1: 12; times 10 and more: 2. |
| [EWR-05](REVIEW-2026-12-11.md#ewr-05) | stands | read | `ewridge/evidence.rs` has an empty diff; the docstring still says "1e-12 or 500 passes" (`python/rheon/_spec.py:1871-1872`, 18 lines lower, same text). |
| [LIN-01](REVIEW-2026-12-11.md#lin-01) | stands | run (`lin01_qp.py`, `lin01_warn.py`) | Identical (33, 8 lines). At sd(y) = 1e-11 with `coef_min=0` the fit is `[0, 0.4012, 0, 0, 0, 0]` with 0 warnings. |
| [LIN-02](REVIEW-2026-12-11.md#lin-02) | stands | run (`lin02_sandwich.py`, `lin02_baseline.py`, `lin02_default.py`) | Identical (6, 14, 6 lines). `se_coef_hc0` over the true spread 1.15-1.21, 1.31-1.38, 3.54-3.83, 12.49-13.25 at ridge 1e-6, 3e-2, 3e-1, 3. |
| [LIN-03](REVIEW-2026-12-11.md#lin-03) | stands | run (`lin03_hac.py`, `lin03_span.py`, `lin03_cap_given.py`, `lin03_clamp_edge.py`) | `lin03_hac.py` identical (32 lines): 0.889 and 0.887 of the true spread at horizons 10 and 30. The clamp's new form changes no number: see "[LIN-03](REVIEW-2026-12-11.md#lin-03) and [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)" below. |
| [LIN-04](REVIEW-2026-12-11.md#lin-04) | stands | read | `gramfit/cd.rs` and `lasso.rs` have empty diffs. |
| [LIN-05](REVIEW-2026-12-11.md#lin-05) | stands | read | `gramfit/cd.rs` and `lasso.rs` have empty diffs. |
| [LIN-06](REVIEW-2026-12-11.md#lin-06) | stands | read | `rls.rs` has an empty diff. |
| [LIN-07](REVIEW-2026-12-11.md#lin-07) | stands | read | `qp.rs` has an empty diff. |
| [GAP-01](REVIEW-2026-12-11.md#gap-01) | stands | run (`gap01_check.py`, `causal_prior3.py`, `causal_prior3b.py`) | Identical (4, 18, 10 lines). 102 leaked cells, 0 in the controls. |
| [GAP-02](REVIEW-2026-12-11.md#gap-02) | stands | run (`prior_gap.py`, `prior_gap_embargo.py`) | Identical (6, 4 lines). After a step of 5,002 the prediction is -0.750931 at the undecayed weight 14.9323; the decayed weight gives -0.161170. |
| [GAP-03](REVIEW-2026-12-11.md#gap-03) | stands | run (`causal_prior4.py`, `causal_prior2.py`) | Identical (3, 10 lines). The child's prediction moves 3 units of its own clock after the perturbed row under an embargo of 10. |
| [STR-01](REVIEW-2026-12-11.md#str-01) | stands | run (`str01_grid.py`) | Identical (62 lines). The library's selection 1.0434 against 1.0243 for selection on a common memory; 41.0% of rows on `@h25`. |
| [STR-02](REVIEW-2026-12-11.md#str-02) | stands | run (`str02_eta.py`) | Identical (17 lines). `average_eta=1`: 233.1 ± 34.8; `10`: 106.2 ± 1.7; selected 193.7 ± 3.5. |
| [STR-03](REVIEW-2026-12-11.md#str-03) | stands | run (third part of `str02_eta.py`) | Identical. `pred_y__selected` null on 2,768 of the 4,890 rows where the other slot predicts; `pred_y__averaged` null on 0. |
| [STR-04](REVIEW-2026-12-11.md#str-04) | stands | run (`str04_sigma.py inf`, `str04_sigma.py h200`) | Identical (14, 9 lines). Median `sigma` over the true scale 1.41, 1.16, 1.06 at rows 100, 300, 1,000 with 10 features. |
| [STR-05](REVIEW-2026-12-11.md#str-05) | stands | run (`str05_ljung.py`) | Identical (6 lines). Rejections at the 5% level 0.047, 0.093, 0.033, 0.115, 0.080. |
| [BANK-01](REVIEW-2026-12-11.md#bank-01) | stands | run (`bank01_gram.py`, two rounds a build, alternating, no thread limit) | Load-dependent shares, same profile. Busiest thread's share of the call's CPU time, `52bab89` / `2e11f39`: wide spec beside two narrow specs 0.57, 0.59 / 0.63, 0.62, as with `gram_threads=1` (0.60, 0.58 / 0.58, 0.58); beside one narrow spec 0.39, 0.37 / 0.40, 0.37. |
| [BANK-02](REVIEW-2026-12-11.md#bank-02) | stands | read | `python/rheon/gram.py`, `rheon-polars/src/gramfit.rs` and `gramfit/merge.rs` have empty diffs. |
| [BANK-03](REVIEW-2026-12-11.md#bank-03) | stands | run (`bank03_run.py`, 500 columns by 300,000 rows) | Peak memory in MiB, `52bab89` / `2e11f39`. No thread limit, default chunk: 1,683, 1,698, 1,607 / 1,349, 1,557, 1,425; `chunk_size=10000`: 669, 720, 744 / 866, 836, 634. At 2 threads, default chunk: 1,498, 1,505, 1,592, 1,498 / 1,589, 1,585, 1,705, 1,666. The builds change order between the two settings; the default chunk costs about twice the small one on both. |
| [BANK-04](REVIEW-2026-12-11.md#bank-04) | stands, changed in size | run (`bank04_defaults.py`, `bank04b.py`, `bank04_tree.py`) | The finding's two scripts are identical (24, 13 lines): the load is refused when `ridge=1e-6`, `min_settled_frac=0.0`, `drift_delta=0.5`, `resid_autocorr_lag=1` or `average_eta=1.0` is written out. Two options that exist only at `2e11f39` join that list: `nb_prior_odds=1.0` and `leaf_conformal_window_rows=1000` give identical fresh outputs and a refused load ("differs at model.nb_prior_odds: nothing in the file, 1.0 in the bank"). |
| [BANK-05](REVIEW-2026-12-11.md#bank-05) | stands | read | `bank.rs` and `bank/groups.rs` have empty diffs. |
| [GAP2-01](REVIEW-2026-12-11.md#gap2-01) | stands | run (`check_json.py`, `validate2.py`) | `check_json.py` identical (15 lines): `bank.check()` raises "a setting does not read back from its JSON" for `coef_min=0` alone, `coef_max=1` alone and `sgd` with `coef_min=0`. `validate2.py`: same results; a Polars error names another column and one list's order differs. |
| [GAP2-02](REVIEW-2026-12-11.md#gap2-02) | stands | run (`gil_test.py`, `gil2.py`, both builds one after the other) | Same behaviour, load-dependent figures, `52bab89` / `2e11f39`. One call on a DataFrame: 1.65 s / 1.75 s "with no point at which a signal is checked"; during one native call of 4.70 s / 3.56 s the other thread ran at 42% / 47% of its speed alone. |
| [GAP2-03](REVIEW-2026-12-11.md#gap2-03) | stands | run (`save_steps.py` under a trace of `fsync`, `rename` and `write`) | The trace at `2e11f39` is the same as the one stored for `52bab89` once process ids and temporary names are masked: `bank.save` syncs the temporary file and renames it, with no sync of the directory; `save_checkpoint` also syncs the directory. |
| [GAP2-04](REVIEW-2026-12-11.md#gap2-04) | stands | run (`pyargs.py`) | 81 of the 85 stored lines are in the new output unchanged, among them every row of the finding's table (`OverflowError: int too big to convert` for `chunk_size=2**64`; `check_lookahead(n=2.5)` and `n=True` accepted). Three refusals of byte caps and `horizon_rows` are worded differently after plan entry 700; all three are still refused. |
| [GAP2-05](REVIEW-2026-12-11.md#gap2-05) | stands | run (`validate.py`, `validate2.py`, `validate3.py`, `validate_lists.py`, `durations.py`, `gap205_new_fields.py`) | `validate_lists.py` and `gap205_new_fields.py` identical (83, 15 lines). `validate.py`: 3 rows differ (1,050 and 1,048 lines), the same refusals reworded. The others differ in list order and one object address. |
| [GAP2-06](REVIEW-2026-12-11.md#gap2-06) | stands | run (`merge_test.py`, `bars_test.py`) | Identical (42, 35 lines). |
| [TIME-01](REVIEW-2026-12-11.md#time-01) | stands | run (`time01_edge.py`, `time01_window.py` at both sizes, `time01_extra.py`) | `time01_edge.py` identical; the others have the same numbers and differ in seconds only. At 1,000,000 rows, window 100: relative error 1.87e-07 at window sd 1e-3 and 1.89e-03 at 1e-4. |
| [TIME-02](REVIEW-2026-12-11.md#time-02) | stands | run (`time02_fwer.py`, `time02_read_infl.py`) | `time02_fwer.py`: same numbers (0.0398, 0.0413, 0.0523, 0.1267, 0.2020, 0.0580), seconds differ. `time02_read_infl.py`: the 11 lines stored for `52bab89` are the first 11 of the full run at `2e11f39` (realised over nominal 5.11 at 1e-6, 40 rows of history); the full run's other cases reach 9.73 (60 rows, Student-t 3). |
| [TIME-03](REVIEW-2026-12-11.md#time-03) | stands | run (`time03_ks.py`) | Identical (7 lines). Share of p below 0.05 on unchanged streams 0.043, 0.123, 0.276, 0.702, 0.952 at AR(1) 0, 0.3, 0.6, 0.9, 0.98. |
| [TIME-04](REVIEW-2026-12-11.md#time-04) | stands | read | `health_ks.rs` has an empty diff. |
| [TS-01](REVIEW-2026-12-11.md#ts-01) | stands | run (`ts01_gap_info.py`, `ts01_pred.py`) | Identical (17, 23 lines). Information kept across one gap at half-life 50: 0.7444, 0.1043, 0.0283 at 5, 25, 50 units; excess error after a gap of 200: 0.07493 against 0.00255 (29.4 times). |
| [TS-02](REVIEW-2026-12-11.md#ts-02) | stands | run (`ts02_aic.py`) | Identical (14 lines). Excess error under `aic` 0.1759, 0.0777, 0.0830, 0.0289; under `bic` 0.1379, 0.0500. |
| [TS-03](REVIEW-2026-12-11.md#ts-03) | stands | read | `kalman/smooth.rs` and `kalman/smooth/span.rs` have empty diffs. |
| [TS-04](REVIEW-2026-12-11.md#ts-04) | stands | read | `kalman/horizons.rs` and `kalman.rs` have empty diffs. |
| [TS-05](REVIEW-2026-12-11.md#ts-05) | stands | read | The header line the finding quotes is still at `crates/rheon-core/src/holt.rs:109`; the update it contradicts is the same text at `holt/ets.rs:790-820` (was `:806-836`; `moved_check.out`). The two files' other changes (2 and 32 lines) are elsewhere. |
| [RUN-01](REVIEW-2026-12-11.md#run-01) | stands | run (`ewr01_edge.py`, `lead_checks.py`) | Identical (8, 3 lines). First served row with no decay: error 25.6 times the noise at the default ridge, 123.2 at `ridge=1e-12`; 25.30 in the second script. |
| [RUN-02](REVIEW-2026-12-11.md#run-02) | stands | run (`ewr01_sigma2.py`, `lin02_baseline.py`) | Identical (8, 14 lines). |
| [RUN-03](REVIEW-2026-12-11.md#run-03) | stands | run (`ewr04_weights.py`, `ewr03_jitter.py`) | Identical (10 lines), and the same numbers with one list's order differing. |
| [RUN-04](REVIEW-2026-12-11.md#run-04) | stands | run (`time02_pair_mc.py`, three cases, both builds one after the other) | Same counts; seconds differ. Flagged 53 of 40,000 (5.04 times nominal), 18 of 60,000 (1.14), 74 of 60,000 (4.69); with the exact inflation 48, 18, 71. |
| [RUN-05](REVIEW-2026-12-11.md#run-05) | stands | run (`glm02_warn.py inf`, `glm02_warn.py 1000`) | Identical (21 lines each); 0 warnings in every row. |
| [RUN-06](REVIEW-2026-12-11.md#run-06) | stands | run (`vol02_garch_start.py t5 4100 60 31`, with and without `dist=t`, both builds one after the other) | Same counts (started 0 of 60 with `dist=t`, 1 of 60 without). Seconds, `52bab89` / `2e11f39`: 114.2 against 4.5 / 100.5 against 4.7. |
| [RUN-07](REVIEW-2026-12-11.md#run-07) | stands | run (`run07_gate.py`) | Identical (2 lines). At `lags=120` the test returns null at 250, 483 and 484 rows and a value at 485, 500 and 2,000; at `lags=40`, null at 163 and 164 and a value at 165. |
| [RUN-08](REVIEW-2026-12-11.md#run-08) | stands | run (`win03_held.py`) | Identical (18 lines). |
| [RUN-09](REVIEW-2026-12-11.md#run-09) | stands | run (`tree08_hst.py`) | Identical (17 lines). On z-scored features the median score is 0.9506 for ordinary rows and 0.8802 for outliers. The `limits` text gained one sentence about `features`; no output moved. |
| [RUN-10](REVIEW-2026-12-11.md#run-10) | stands | run (part C of `ts01_pred.py`) | Identical. Across 25 null targets `kalman` keeps 0.0972 where `rls` keeps 0.6974; across 50, 0.0272 against 0.4931. |
| [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) | stands | run (`migrate.py save` under `47f0246`, `migrate.py load` under both) | 13 of 14 lines the same; the other names the build's folder. A state with a clocked `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` is refused as "damaged" on both. |
| [HSP-02](REVIEW-2026-12-11-UPDATE.md#hsp-02) | stands | run (`cap_live.py`, `cap_atomic.py`, `cap_atomic2.py`, `cap_atomic2.py two`) | Identical (9, 28, 36, 24 lines). The bank raises at row 22,099 ("stopped after learning part"), and `save_bytes` then raises too. |
| [HSP-03](REVIEW-2026-12-11-UPDATE.md#hsp-03) | stands | run (`gap_clear.py poisson 150`, `weekday 500`, `weekday 300 21`) | Same numbers; seconds differ. At `gap_cap=0.5`: cusum 23.3%, break_wald 34.0%, t(hac) 25.3%, se/sd 0.60 on both. |
| [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04) | stands | run (`taper_lib.py 400`, `level_lib.py new guide 400`) | Same numbers; seconds differ. Intercept se/sd 0.916 with 6.8% past 1.96 at a bandwidth of twice the horizon; 0.964 and 5.8% at eight times. |
| [HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05) | stands | run (`timing4.py new`, `timing3.py` part B, twice a build, alternating) | Load-dependent, same shape. Microseconds a row, chunks of 1,000 against 40,000: 9.93 against 19.69 and 11.90 against 21.03 at `52bab89`; 10.74 against 22.00 and 9.81 against 20.26 at `2e11f39`. |
| [HSP-06](REVIEW-2026-12-11-UPDATE.md#hsp-06) | stands | run (`timing3.py` part A, twice a build) | Load-dependent, same shape; state bytes the same (5,958 and 604,431). `emit_breaks` with 10 against 10,000 rows inside the bandwidth, microseconds a row: 3.50 against 190.80 and 5.39 against 194.08 at `52bab89`; 5.69 against 220.65 and 3.61 against 192.19 at `2e11f39`. |
| [HSP-07](REVIEW-2026-12-11-UPDATE.md#hsp-07) | stands | run (`small_checks.py` part 3, `boundaries.py`) | Identical (11, 40 lines). `robust_se_span` of 1e-16 and below gives `se_coef_hac / se_coef_hc0` = 0.4026, the value at 1e300. |
| [HSP-08](REVIEW-2026-12-11-UPDATE.md#hsp-08) | stands | run (`small_checks.py` part 1) | Identical. `horizon_span = H` over `horizon_rows = H`: mean ratio 1.0114, 1.0111, 1.0130 at H = 4, 5, 8. |
| [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09) | stands | run (`timing.py new`, twice a build, alternating) | State bytes the same; times load-dependent. At 32 features, H = 32 the rows form holds 685,918 bytes against 68,452 for the span form on both; 30.51 and 33.62 against 5.90 and 5.76 microseconds a row at `52bab89`, 29.59 and 28.95 against 5.99 and 6.07 at `2e11f39`. |
| [BRK-01](REVIEW-2026-12-11-UPDATE.md#brk-01) | stands | run (`lib_null_rates.py` four noises, `lib_young_streams.py`, `lib_var_fall.py`) | Same numbers; only the first line (the script's own build label) differs. Gaussian, `breaks_half_life=2`: `cusum_sq` past +3 on 2.062% of rows 1 to 5 and 1.150% of rows 300 to 760, past -3 on 0.000%. |
| [BRK-02](REVIEW-2026-12-11-UPDATE.md#brk-02) | stands | run (`lib_null_rates.py tick1`, `tick05`; `lib_young_streams.py`) | Same numbers; first line differs. On the half-tick grid the score is past 3 on 6.338% of rows 1 to 5 (Gaussian: 0.250%). |
| [BRK-03](REVIEW-2026-12-11-UPDATE.md#brk-03) | stands | run (`e14_beta_cost.py`, `lib_timing.py` twice a build, alternating) | Load-dependent, same sizes. `emit_breaks` less none: 2,187 and 2,125 ns a row at `52bab89`, 2,290 and 2,177 at `2e11f39`; the incomplete beta 231 to 373 against 237 to 370 ns a call, the normal quantile 68 against 67. |
| [BRK-04](REVIEW-2026-12-11-UPDATE.md#brk-04) | stands | run (`lib_null_rates.py gauss`) | Same numbers; first line differs. At `breaks_half_life=2` the score's second moment is 0.958 and 4.33 to 4.35% of rows pass 1.96 from row 5 on. |
| [BRK-05](REVIEW-2026-12-11-UPDATE.md#brk-05) | stands | run (`e6b_transform_accuracy.py` through `e6b_any_build.py`, `e12_side_switch.py`) | Identical (101 lines); and 41 of 42 lines the same, the other naming the build's folder. |
| [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01) | stands | run (`lab_size.py`, nine cells; `lin03_cap_given.py`; `lin03_clamp_edge.py`) | Same numbers; the seconds column and the line naming the build's folder differ. Share with cusum past 1.96 in the nine cells, on both: 6.09, 4.61, 4.58, 5.07, 4.50, 5.04, 6.31, 6.08, 6.34%. The clamp's new form changes no number: see "[LIN-03](REVIEW-2026-12-11.md#lin-03) and [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)" below. |
| [FAC-02](REVIEW-2026-12-11-UPDATE.md#fac-02) | stands | run (`lab_wald.py 50 5 500`) | 13 of 14 lines the same; the other names the build's folder. With the horizon declared `break_wald` passes its 5% value on 0.06% of rows (7.24% without); a slope break of 0.5 is detected on 3.4% against 99.8%. |
| [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03) | stands | run (`lab_state2.py save` under `47f0246`, `load` under both; `lab_state.py` likewise) | Identical (6, 5 lines). The clocked specs with an `embargo` and `emit_breaks`, `emit_specification` or `emit_robust_se` are refused as "damaged". |
| [FAC-04](REVIEW-2026-12-11-UPDATE.md#fac-04) | stands | run (`lab_young.py`, `lab_early.py`, `lab_floor.py early`) | Identical (20 lines); 7 of 8 lines the same, the other naming the build's folder; identical (5 lines). At a horizon of 200 rows and 20 lags a shift of 2 is found within 100 rows on 9.2% of streams, median 157 rows, against 100.0% and 16 with no horizon. |
| [FAC-05](REVIEW-2026-12-11-UPDATE.md#fac-05) | stands | run (`lab_edges.py`, `lab_edges2.py`) | Identical (96, 9 lines). Weights times 1e55: cusum read on 0 of 935 rows; times 1e-55: off by more than 1% on 100% of rows. |
| [FAC-06](REVIEW-2026-12-11-UPDATE.md#fac-06) | stands | read | `breaks/read.rs`, `breaks/factor.rs` and `special.rs` have empty diffs. Not timed, as in the update. |
| [FAC-07](REVIEW-2026-12-11-UPDATE.md#fac-07) | stands | run (`lab_outlier.py`, `lab_bigshift.py`, `lab_misc.py`, `lab_size.py`) | The first three identical (14, 1, 8 lines); `lab_size.py` as under [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01). |

### LIN-03 and FAC-01: the lag clamp with and without a written cap

The coverage record marks these two "changed" because the clamp they cite went from the fixed
2^20 lags to `lag_most` of the written `max_state_bytes`
(`crates/rheon-polars/src/spec/diagnostics.rs:376-403`). `lag_most` is the larger of 2^20 and
the cap divided by 8 (`crates/rheon-core/src/ewlagcov.rs:66-97`, read), so a written cap can
only raise the ceiling, and only once it passes 8 MiB. Both findings measure far below it
([LIN-03](REVIEW-2026-12-11.md#lin-03) at horizons of 10 and 30 rows).

`lin03_cap_given.py` (the overlapping target of [LIN-03](REVIEW-2026-12-11.md#lin-03): 4,000 rows, horizon 10, feature AR(1)
0.98, 60 groups, `horizon_rows=10`, `emit_robust_se` and `emit_breaks` on):

| `max_state_bytes` | `52bab89` | `2e11f39` |
|---|---|---|
| not written | `se_coef_hac` over the true spread 0.9522; cusum past 1.96 on 10.66% of scored rows, cusum_sq on 13.03%; digest `f640e54a0f295aa8` | the same three numbers and the same digest |
| 2^22 | the same three numbers and the same digest | the same three numbers and the same digest |
| 2^28 | refused: "max_state_bytes must be above 0 and at most 67108864 (64 MiB)" | accepted; the same three numbers and the same digest |

The digest is the first 16 hex digits of a SHA-256 over every float column of the output, so
the five accepted reads agree in every bit it covers. `lin03_span.py` (200 groups, `2e11f39`) is identical to the output stored for
`52bab89`: 0.916 under `horizon_rows=10`, 0.912 under `horizon_span=10`, 0.955 under
`horizon_span=20`. `lab_size.py` ([FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01), no cap written) prints the same rates under both
builds; [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01)'s script was not run with a written cap, and `lin03_cap_given.py`, which turns
`emit_breaks` on, is the read with one.

`lin03_clamp_edge.py` builds specs near the ceiling and feeds no row (five horizons by six caps
a build: not written, 2^22, 2^24, 2^26, 2^27, 2^28):

| `horizon_rows` | `52bab89` | `2e11f39` |
|---|---|---|
| 10 | accepted up to 2^26; 2^27 and 2^28 refused as above 64 MiB | accepted at all six |
| 524,288 (twice it is 2^20) | accepted with no cap written only (2^22 to 2^26 refused for the state's size, 2^27 and 2^28 as above 64 MiB) | accepted with no cap written and with 2^27 or 2^28 |
| 524,289 | refused at every cap: "must be at most 524288" | refused with no cap written ("or write max_state_bytes to hold more"); accepted with 2^27 or 2^28 |
| 1,048,576 | refused at every cap | accepted with 2^28 only |
| 4,194,304 | refused at every cap | refused at every cap, by the state's size from 2^26 up |

At `2e11f39` the clamp shows in three cells, where the refusal counts fewer lags than twice the
horizon (1,048,576 lags for a horizon of 1,048,576 or 4,194,304 under a cap of 2^22, and
2,097,152 for 4,194,304 under 2^24). All three are refused: the robust errors' state at one
feature is about 48 bytes a lag (50,331,712 bytes for 1,048,576 lags, as the refusal prints;
the division is computed) against a ceiling of one lag for 8 bytes of cap. So in the cells tried
no accepted spec has fewer than `2h` lags, and the estimator both findings describe is the one
that runs.

### First half: no finding of its own

None of this file's own (no STA item).

One status moved, and it is already filed: [BANK-04](REVIEW-2026-12-11.md#bank-04) is `stands, changed in size` because two
options added in these commits (`nb_prior_odds`, `leaf_conformal_window_rows`) are new members
of the family it describes. The tree file of this extension reports that with its script
`bank04_tree.py`; the run here repeats that script unchanged under both builds
(`bank04_tree.b2.out`, `bank04_tree.b3.out`) and adds nothing.

### First half: what was read and run

Items: areas EWR, LIN, GAP, STR, BANK, GAP2, TIME, TS and [RUN-01](REVIEW-2026-12-11.md#run-01) to [RUN-10](REVIEW-2026-12-11.md#run-10) of the review (50), and
[HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) to [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09), [BRK-01](REVIEW-2026-12-11-UPDATE.md#brk-01) to [BRK-05](REVIEW-2026-12-11-UPDATE.md#brk-05), [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01) to [FAC-07](REVIEW-2026-12-11-UPDATE.md#fac-07) of the update (21): 71 in all. Each finding's
own script was run under the build at `52bab89` and the build at `2e11f39` and the two outputs
compared. Checked on 2026-12-12.

| status at `2e11f39` | count |
|---|---|
| stands | 70 |
| stands, changed in size | 1 ([BANK-04](REVIEW-2026-12-11.md#bank-04)) |
| partly fixed | 0 |
| fixed | 0 |
| worse | 0 |
| cited code moved only | 0 |

59 items were checked by a run, 12 by reading (they have no script that calls the library).
No script that ran at `52bab89` fails at `2e11f39`, and no number a finding rests on changed.

**Builds.** `52bab89` and `2e11f39`, same profile and locked packages, on 4 shared cores. The
build at `47f0246` was used three times only, to write the saved states that [HSP-01](REVIEW-2026-12-11-UPDATE.md#hsp-01) and [FAC-03](REVIEW-2026-12-11-UPDATE.md#fac-03)
load.

**What was run.** `runs.log` holds 224 runs with a return code: 3 under `47f0246`, 83 under
`52bab89`, 138 under `2e11f39`; 140 tags (a script with its arguments). 206 of them are the
first pass of this check; 18 were added when the file was finished (`chunk_cols.py`,
`lin03_clamp_edge.py`, `bank04_tree.py` and six repeats of the [BANK-03](REVIEW-2026-12-11.md#bank-03) measurement at 2 threads,
each under both builds). Two more runs under `2e11f39` are not in the log: `time02_read_infl.py`
with a 900 s limit (see below) and `save_steps.py` under a system-call trace. Every script was
run unchanged, by its full path, from a working folder of this check; the runner is `run.sh`,
the batches `rev_batch.sh` (the review's 50), `upd_batch.sh` (the update's 21), `bank_batch.sh`
and `time_batch.sh`. Runs used 2 Polars and 2 Rayon threads, except the first pass's [BANK-01](REVIEW-2026-12-11.md#bank-01) and
[BANK-03](REVIEW-2026-12-11.md#bank-03) runs, which had no thread limit, as in the earlier records.

**How the outputs were compared.** `cmp.sh` (output `cmp_final.out`) compares, for each tag,
the `2e11f39` output with the `52bab89` output of the same script: one run again in this check
where the output holds seconds or another load-dependent figure, otherwise the one stored by the
update. 135 tags, 148 pairs: 65 are the same bytes, 83 differ. `ndiff.py` (output
`ndiff_final.out`) masks seconds, object addresses, the build's folder name and the order of
printed unordered lists: 31 of the 83 are then the same. The other 52 were read line by line:

- 23 pairs: peak memory or CPU share by thread ([BANK-01](REVIEW-2026-12-11.md#bank-01), [BANK-03](REVIEW-2026-12-11.md#bank-03));
- 16 pairs: times (seconds, microseconds or nanoseconds a row);
- 6 pairs: a first line in which the script names its build. The BRK scripts know two builds
  and print "old 47f0246" for any build that is not the `52bab89` one, so that label is wrong
  under `2e11f39`; every other line is the same;
- 2 pairs: wording of refusals about byte caps (`pyargs.py`, `validate.py`; plan entry 700);
- 2 pairs: a cap `52bab89` refuses and `2e11f39` accepts (`lin03_cap_given.py`,
  `lin03_clamp_edge.py`);
- 2 pairs: `glm`'s outputs (`bits_linear.py`, `bits_glm.py`; plan entry 693, see "The changes'
  own claims, tested");
- 1 pair: `time02_read_infl.py`, stopped by the time limit at different lines.

`bank04_tree.py` was run after that comparison and its two outputs were read side by side.
`chunk_cols.py` is one of the 65. In the table, "identical" means `cmp.sh` found the two files
to be the same bytes; "same numbers" names what else differs.

**Runs that did not end normally.**

- `v3_time02_read_infl`, `2e11f39`: return code 124 at the 240 s limit after 4 lines. Run again
  with a 900 s limit, outside `run.sh` (so no return code was recorded): it ended by itself
  after about 12.5 minutes with all six cases (46 lines). It was not run again under `52bab89`
  (far over two minutes): its first 11 lines are the same bytes as the 11 lines stored for
  `52bab89`, and its first 18 lines are the same bytes as the first review's own output at
  `47f0246`. The last four cases have no `52bab89` counterpart.
- `gap2_gil_test`: return code 1 under both builds, at the script's last step, where it feeds a
  bank the same rows a second time and the bank refuses the clock stepping back. All five
  measurement lines are printed before that, as in the earlier records.
- `bank04_tree` under `52bab89`: return code 1, because the option it tests does not exist
  there (`TypeError`, no parameter `nb_prior`). That is the comparison.

**Not run.**

- `bank03_run.py` at 1,000 columns ([BANK-03](REVIEW-2026-12-11.md#bank-03)): needs 2.4 GiB of input and about 3 GiB of memory.
  The 500-column case was run. Its input (1.2 GB, written by the first pass with the earlier
  `bank03_make.py 500 300000`) is still in this check's `data` folder.
- `bank01_par.py` ([BANK-01](REVIEW-2026-12-11.md#bank-01)): as in the update, `bank01_gram.py`'s shares already answer it.
- The first reviewers' own numpy scripts, which do not import the library and so cannot differ
  between builds.
- `e6b_transform_accuracy.py` ([BRK-05](REVIEW-2026-12-11-UPDATE.md#brk-05)) asserts that it runs under the `52bab89` build's folder.
  It was run through `e6b_any_build.py`, which replaces that one line and nothing else.
- [BANK-01](REVIEW-2026-12-11.md#bank-01)'s lost time, and the part of [BANK-04](REVIEW-2026-12-11.md#bank-04) that needs a state written under one default and
  read under another: not tested here.
- Nothing needed a package, a download, a build or a change to a checkout.

**Read only (12 items).** [EWR-05](REVIEW-2026-12-11.md#ewr-05), [LIN-04](REVIEW-2026-12-11.md#lin-04), [LIN-05](REVIEW-2026-12-11.md#lin-05), [LIN-06](REVIEW-2026-12-11.md#lin-06), [LIN-07](REVIEW-2026-12-11.md#lin-07), [BANK-02](REVIEW-2026-12-11.md#bank-02), [BANK-05](REVIEW-2026-12-11.md#bank-05), [TIME-04](REVIEW-2026-12-11.md#time-04),
[TS-03](REVIEW-2026-12-11.md#ts-03), [TS-04](REVIEW-2026-12-11.md#ts-04), [TS-05](REVIEW-2026-12-11.md#ts-05), [FAC-06](REVIEW-2026-12-11-UPDATE.md#fac-06). For each, `git diff 52bab89 2e11f39` on the cited files was read:
empty for all but [TS-05](REVIEW-2026-12-11.md#ts-05)'s two files and the docstring [EWR-05](REVIEW-2026-12-11.md#ewr-05) cites, whose text `moved_check.py`
(output `moved_check.out`) compares range by range. That script compared every range the
coverage record gives as "same text" for the 71 items: 72 ranges are the same; the only
differences are the lag clamp [LIN-03](REVIEW-2026-12-11.md#lin-03) and [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01) cite and one sentence added to the `limits` text
[RUN-09](REVIEW-2026-12-11.md#run-09) cites.

### First half: the changes' own claims, tested

- **Plan entry 666, "the same sums to the bit" (the change log's `dot_aug` entry): held.**
  `bits_linear.py` runs 12 kinds that call `dot_aug` in 14 configurations (`ewridge` alone and
  on a half-life grid, `rls`, `pa`, `huber`, `quantile`, `expectile`, `lasso`, `sgd`, `ftrl`,
  `glm` Poisson and binomial, `kalman`, `marginal`) at 21 feature counts from 1 to 64, with and
  without an intercept: 567 cells, each a SHA-256 of every float output of 600 rows fed in one
  call and again in calls of 37 rows, with the count of non-null cells. 527 cells print the same
  line under both builds (counted by `bits_count.py`): all 483 cells of the kinds other than
  `glm`, the 42 `glm` cells without an intercept, and 2 with one. The 40 that differ are `glm`
  beside an intercept (Poisson at 19 feature counts, binomial at all 21).
  `bits_glm.py` and `bits_glm_cmp.py` take those apart row by row: 252 streams (two families;
  `standardize` left out, `True` and `False`; with and without an intercept; 21 feature counts).
  `52bab89` serves 145,618 predictions and `2e11f39` 136,788. Of the 136,788 served under both,
  0 differ in any bit. The difference is 8,830 rows that `52bab89` serves and `2e11f39`
  withholds, all named `not_identified`, all under `standardize=True` or left out, beside an
  intercept; no row is served only by `2e11f39`; nothing differs under `standardize=False`.
- **Plan entry 693, "Moves: `glm.pred_*`, `glm.resid_*`, `glm.withheld_reason`" under
  `standardize=True` beside an intercept, `standardize=False` bit-identical: held on these
  streams.** The 8,830 rows above are that move and nothing else moved. Its size here
  (half-life 80, 600 rows a stream): Poisson 106 of 12,095 served rows (0.9%) in each of the two
  settings; binomial 4,309 of 12,126 (35.5%), from 3 rows at 1 feature to 545 at 40.
- **Plan entry 700, every memory cap the caller's to raise, as far as the lag ceiling: held.**
  `lin03_clamp_edge.py`: `max_state_bytes` of 2^27 and 2^28 are accepted at `2e11f39` (refused
  at `52bab89`), and with them a `horizon_rows` above 524,288. The refusal with no cap written
  now ends "or write max_state_bytes to hold more". The same change shows as reworded refusals
  in `pyargs.py` (3 entries) and `validate.py` (3 rows), and the readiness warning in
  the stderr of `lab_early.py` and `lab_floor.py` no longer says "(at most 64 MiB)".
- **Chunk invariance on the streams of `bits_linear.py`: held on what was looked at.** Its two
  digests of a cell (one call; calls of 37 rows) differ in 546 of 567 cells under each build.
  `chunk_cols.py` shows why on `ewridge`, `rls` and `huber` at 3 features: every per-row column
  is the same bits; `coef` and `support_coef` are emitted on the last row of a call, so 16 more
  rows carry them. Its output is identical under both builds.
- Timings ([HSP-05](REVIEW-2026-12-11-UPDATE.md#hsp-05), [HSP-06](REVIEW-2026-12-11-UPDATE.md#hsp-06), [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09), [BRK-03](REVIEW-2026-12-11-UPDATE.md#brk-03), run twice a build, alternating): no difference
  between the builds larger than the difference between two rounds of one build. Not resolved
  further on a shared machine.

### First half: leads not confirmed

- [BANK-03](REVIEW-2026-12-11.md#bank-03): with no thread limit the default chunk peaked lower at `2e11f39` in all three
  alternating runs (1,349 to 1,557 MiB against 1,607 to 1,698); at 2 threads it peaked higher in
  all four (1,585 to 1,705 against 1,498 to 1,592). The update recorded 1,534 to 1,697 at
  `52bab89`. No consistent direction; not shown to be a difference between builds.
- [HSP-03](REVIEW-2026-12-11-UPDATE.md#hsp-03) and [HSP-04](REVIEW-2026-12-11-UPDATE.md#hsp-04)'s loops took 1.4 to 2.2 times the seconds under `2e11f39` (for example 87.6
  against 60.8 s for 1,760,832 rows), but those runs started at a load average of 15.6 to 22.6
  against 6.9 to 8.2 (`runs.log`). The timing scripts that alternate the builds show no such
  gap. Not a timing of the builds.
- Plan entry 693's change-log text lists `standardize=None` among the cases that stay
  bit-identical. A `glm` written in Python without `standardize` gets `True`
  (`python/rheon/_spec_glm.py:30`) and does move, as the rows above show. `standardize=None`
  passed explicitly was not run, so whether the two sentences disagree for any caller is open.
- The default `glm` withholds 35.5% of the rows it used to serve on the balanced binomial
  streams of `bits_glm.py`. Whether that is the right size belongs to the file on that gate; not
  judged here.
- [GAP2-05](REVIEW-2026-12-11.md#gap2-05): whether the wider limits of plan entry 700 add rows to its table (values now accepted
  that yield nothing) was not searched beyond the 30 cells of `lin03_clamp_edge.py`.
- [HSP-09](REVIEW-2026-12-11-UPDATE.md#hsp-09): with the ceiling lifted, the rows form can be asked for more than 2^20 lags.
  `lin03_clamp_edge.py` shows such a spec accepted (2,097,152 lags under a cap of 2^28 at one
  feature); none was run on rows.
- [BANK-04](REVIEW-2026-12-11.md#bank-04): the forests' file of this extension reports a further instance (a default cap read
  again from the code at load). Not run here.

## Status of the earlier findings, second half

*74 of the 145 earlier items at `2e11f39`, each with how it was checked there. "Old" and "new" in these two sections are the builds at `52bab89` and at `2e11f39`.*

"identical" in the last column means the two output files were compared and are equal byte for
byte. Scripts are in `verify-v4-glm-cov-vol/` (GLM, VOL, COV), `verify-v3-statespace-regimes-time/`
(REG), `verify-v5-python-windows-trees/` (TREE, WIN, PY, [CEN-01](REVIEW-2026-12-11.md#cen-01) to [CEN-03](REVIEW-2026-12-11.md#cen-03)),
`verify-v1-ewridge-linear/` ([PERF-01](REVIEW-2026-12-11.md#perf-01), [CEN-04](REVIEW-2026-12-11.md#cen-04)), `python/` (the plain-numpy PY scripts),
`upd-smooth-span/` (SSP), `upd-bank-memory/` (MEM), `upd-invariants/` (INV) and this folder
(`tree07_grace.py`, `tree09_amf.py`, `tree01_state_diff.py`, `reg04_ratios.py`).

| ID | Status at 2e11f39 | Checked | Evidence |
|---|---|---|---|
| [GLM-01](REVIEW-2026-12-11.md#glm-01) | stands | run: `glm01_ftrl_rate.py`, `glm01_ftrl_slope.py`, `glm01_light.py` | Outputs identical byte for byte. A 5% event is predicted at 0.2314 / 0.1700 / 0.0699 at half-life 50 / 100 / 1000 under both builds. |
| [GLM-02](REVIEW-2026-12-11.md#glm-02) | stands | run: `glm02_ridge_scale.py` (no argument; `1000`), `glm02_warn.py` (`1000`; `inf`) | Outputs identical byte for byte, the one stderr file too. `huber` keeps 0.4617 of the slope at feature sd 1e-3 and 0.0085 at 1e-4 under both. |
| [GLM-03](REVIEW-2026-12-11.md#glm-03) | stands | run: `glm03_sgd_rate.py` (`5 20 50`; `100`), `glm03_sgd_corr.py` | Outputs identical byte for byte. Excess error 0.0297 / 0.1183 / 0.3418 at k = 5 / 20 / 50 with half-life 100 under both. |
| [GLM-04](REVIEW-2026-12-11.md#glm-04) | stands | read | `conformal_variants.rs` and `clock.rs` have no diff between the two commits. |
| [GLM-05](REVIEW-2026-12-11.md#glm-05) | stands | read | `conformal_variants.rs` and `docs/records/ISOTONIC-DESIGN.md` have no diff; `isotonic.rs:99` still reads `ISOTONIC_POINT_BYTES: u64 = 40` (the file's one change is in a refusal's wording). |
| [VOL-01](REVIEW-2026-12-11.md#vol-01) | stands | run: `vol01_rcov.py` | Output identical byte for byte. At noise 1e-2 the automatic bandwidth gives an estimate of 1.286 with H 45.1 (n = 4680) and 1.649 with H 65.4 (n = 23400) where the true integrated variance is 1, under both. |
| [VOL-02](REVIEW-2026-12-11.md#vol-02) | stands | run: `vol02_garch_start.py`, seven argument sets | Same numbers; only seconds differ. Streams given a variance: iid t5 4 of 1000, iid t3 56 of 1000, iid normal 0 of 500, true GARCH 264 of 300 (n = 4096); t5 with `warm_rows=512` 39 of 1000, `warm_rows=1024` 46 of 1000; t5 at n = 16400 5 of 500; under both. |
| [VOL-03](REVIEW-2026-12-11.md#vol-03) | stands | run: `vol03_bns.py` | Output identical byte for byte. Mean of the jump statistic +0.2815 / +0.1460 / +0.0736 at W = 20 / 78 / 390 under both. |
| [VOL-04](REVIEW-2026-12-11.md#vol-04) | stands | read | `garch/series.rs`, `garch/linalg.rs` and `garch/fit.rs` have no diff. |
| [VOL-05](REVIEW-2026-12-11.md#vol-05) | stands | read | `special/bessel.rs` and `dist_fit/nig.rs` have no diff. |
| [VOL-06](REVIEW-2026-12-11.md#vol-06) | stands | read | `dcc.rs`, `dcc/rows.rs` and `dcc/fit.rs` have no diff. |
| [COV-01](REVIEW-2026-12-11.md#cov-01) | stands | run: `cov01_shrink_units.py`, `cov01_probe.py` | Outputs identical byte for byte. OAS correlation 0.9162 / 0.7738 / 0.1414 / 0.0143 with one column in units of 1 / 10 / 100 / 1000 (true 0.9, n = 250) under both. |
| [COV-02](REVIEW-2026-12-11.md#cov-02) | stands | run: `cov02_mi_bias.py`, `cov02_probe.py` | Outputs identical byte for byte. Default `mi` for independent columns 0.0481 / 0.0605 / 0.0887 at window 100 / 300 / 1000 under both. |
| [COV-03](REVIEW-2026-12-11.md#cov-03) | stands | run: `cov03_mp_ew.py` | Output identical byte for byte. m = 400, Kish n = 1600: 2.38 noise eigenvalues above `mp_edge` on average, exact weighted edge 2.358 against 2.250, under both. |
| [COV-04](REVIEW-2026-12-11.md#cov-04) | stands | read | `ewcov.rs` has no diff; the `pca_every` text of the builder is the same text 18 lines lower (`python/rheon/_spec.py:3555-3563`). |
| [COV-05](REVIEW-2026-12-11.md#cov-05) | stands | read | `dependence.rs`, `dependence/ranks.rs` and `docs/records/DEPENDENCE-DESIGN.md` have no diff. |
| [REG-01](REVIEW-2026-12-11.md#reg-01) | stands | run: `reg01_stairs.py` | Output identical byte for byte. At the defaults the share of steps dated within 50 rows is 0.95 at step 5, 0.47 at step 6 and 0.00 from step 9 under both. |
| [REG-02](REVIEW-2026-12-11.md#reg-02) | stands | run: `reg02_ph.py`, `reg02_cap.py` | Outputs identical byte for byte. The default catches 0.000 (h 50, sd x3), 0.295 (h 100, sd x3) and 0.010 (h 200, sd x2) of the steps under both. |
| [REG-03](REVIEW-2026-12-11.md#reg-03) | stands | run: `reg03_far.py` | Output identical byte for byte. False flags per 100,000 quiet rows: `cusum` 215.80, `kswin` 124.90, `page_hinkley` and `adwin` 0.00, under both. |
| [REG-04](REVIEW-2026-12-11.md#reg-04) | stands | run: `reg04_ratios.py`, `time02_fwer.py`, `time02_pair_mc.py` (`12 20000 gauss 40`), `time02_read_infl.py` (cut at 300 s) | `reg04_ratios.py` identical byte for byte: all 36 ratios equal to 12 digits (m = 40 Gaussian 1.330025293422 at 1e-3, 1.772121980787 at 1e-6). The two Monte Carlo scripts print the same numbers and differ only in seconds (shares flagged 0.0398 to 0.2020; 9 of 20,000 flagged, 1.71 times nominal); see the note on `time02_read_infl.py`. |
| [REG-05](REVIEW-2026-12-11.md#reg-05) | stands | run: `reg05_gmm.py` | Same on both once each printed dictionary is sorted (`reg05_norm.py`: 0 of 38 lines differ; it prints in hash order). Full covariance at `reg_covar=1e-6` scores 0 of 6,000 rows at feature sd 5e-4 and 1e-4 and 5,936 at sd 2e-3 under both. |
| [REG-06](REVIEW-2026-12-11.md#reg-06) | cited code moved only | read | `cluster/gmm.rs` lost 10 lines and gained 4 in the cap's refusal; the four cited places are the same text 6 lines higher (`:747`, `:794`, `:675`, `:494`). |
| [TREE-01](REVIEW-2026-12-11.md#tree-01) | stands | run: `tree01_noise.py 40`, `tree01_probe.py`, `tree01_state_diff.py` | `tree01_noise.py` identical byte for byte: at the defaults 40 of 40 streams of pure noise split, first at row 3400, and 0 of 40 with `tau=0`, under both. `tree01_probe.py` differs in one line, the saved state's length (10,773 characters old, 10,747 new); see the note. |
| [TREE-02](REVIEW-2026-12-11.md#tree-02) | stands | run: `tree02_bandit_alpha.py` (four argument sets), `tree02_logged.py`, `tree02_probe.py` | Identical byte for byte but for one seconds-per-round line of the probe. Share of pulls on the worse arm 0.168 (reward unit 1), 0.496 (unit 0.001), 0.453 (unit 1000), 0.029 (unit 1000 with `alpha=2000`) under both. |
| [TREE-03](REVIEW-2026-12-11.md#tree-03) | stands | run: `tree03_radius.py` | Output identical byte for byte. Tail RMSE at the default radius 0.643 (3 leaves) with features in units of 1e-4 and 1e-2, 0.498 at 1e-1, 0.125 at 1, with 0 warnings, under both. |
| [TREE-04](REVIEW-2026-12-11.md#tree-04) | cited code moved only | read | Both tree files changed much (classifier +242 -43, regressor +324 -52), but the cited range, bound and comparisons are the same text at `hoeffding_tree_classifier.rs:1890-1898` and `:1910`, `hoeffding_tree_regressor.rs:497` and `:966`. |
| [TREE-05](REVIEW-2026-12-11.md#tree-05) | cited code moved only | read | The cut grid is the same text at `hoeffding_tree_classifier.rs:1687-1698` (found at `:1525-1536` at `52bab89`). |
| [TREE-06](REVIEW-2026-12-11.md#tree-06) | partly fixed | read (core-only) | Of the three rules, one changed: the bound's `n` is a Kish count under `merit_preprune` (`hat/classifier.rs:1327`, `arf/classifier.rs:913`). Deactivation for good past `max_share_to_split` (`hat/classifier.rs:1302-1304`, `arf/classifier.rs:888-890`) and the Hellinger range `log2(classes)` (`hat/classifier.rs:1346`, `arf/classifier.rs:932`) read as before. |
| [TREE-07](REVIEW-2026-12-11.md#tree-07) | partly fixed | run: `tree07_grace.py` | Under `merit_preprune=True` (the default) the first split of classifier and regressor is at row 200 with every weight 1, 1e-3 or 1e3 on the new build; on the old it was row 200, never in 20,000 rows, and row 50. Under `merit_preprune=False` the schedule follows the weights' scale as before (200, never, 50) on both; see the note. |
| [TREE-08](REVIEW-2026-12-11.md#tree-08) | stands | run: `tree08_hst.py` | Output identical byte for byte. Median score of ordinary rows 0.1845 / 0.5456 / 0.7932 at height 4 / 8 / 12 under both. |
| [TREE-09](REVIEW-2026-12-11.md#tree-09) | partly fixed | run: `tree09_amf.py` | Default cap, 5 features, 10 trees: a tree stops cutting at 91 leaves by row 100 on the old build (tail RMSE 0.8678) and at 23,302 leaves between rows 20,000 and 25,000 on the new (0.2923). With `max_state_bytes=262144` written it stops at 91 leaves by row 100 on both, so the first-come rule itself is unchanged; see the note. |
| [TREE-10](REVIEW-2026-12-11.md#tree-10) | stands | read | `bandit.rs:8-28` and `:509-524` are the same text at the same lines; the file's one changed line is the cap's condition. |
| [TREE-11](REVIEW-2026-12-11.md#tree-11) | stands | read (core-only) | `ensemble/boosting.rs` has no diff. |
| [TREE-12](REVIEW-2026-12-11.md#tree-12) | stands | read (core-only) | `sgt.rs` has no diff. |
| [TREE-13](REVIEW-2026-12-11.md#tree-13) | cited code moved only | read (core-only) | The per-row allocations are the same text at `hat/classifier.rs:1411` (was `:1306`) and `:1030-1031` (was `:948-949`); `ensemble/bagging.rs` has no diff. |
| [WIN-01](REVIEW-2026-12-11.md#win-01) | stands | run: `win01_quantile.py`, `win_lab_confirm_asleft.py` | Outputs identical byte for byte. Price 100 with sd 0.05: largest error 8.522 / 10.050 / 8.425 sd at q = 0.05 / 0.50 / 0.95 under both. |
| [WIN-02](REVIEW-2026-12-11.md#win-02) | stands | run: `win02_zscore.py` | Output identical byte for byte. A 10-sigma row reads 5.45 after a 60 s pause and 2.72 after 299 s under the documented recipe, 10.00 with `closed='left'`, under both. |
| [WIN-03](REVIEW-2026-12-11.md#win-03) | stands | run: `win03_held.py` | Output identical byte for byte. Flickering quote: `ewm_mean` gives 100.977 where the path's decayed average is 100.023, under both. |
| [PY-01](REVIEW-2026-12-11.md#py-01) | stands | run: `py01_gw.py`; `gw_size.py` (plain numpy) | Outputs identical byte for byte (the stderr differs only in the interpreter's folder). Rejections of a true null at the default `lags=0`: 50.9% (n = 500, h = 5), 85.8% (n = 500, h = 20), 49.1% and 84.8% at n = 2000, under both. |
| [PY-02](REVIEW-2026-12-11.md#py-02) | stands | run: `py02_dm.py` (`250`; `500`; `2000`); `dm_size.py`, `dm_size2.py` (plain numpy) | Outputs identical byte for byte, `dm_size2.py` in the rerun that reached its end. Library at bandwidth 2h read against the normal: 9.5 / 15.1 / 12.7% (n = 250), 11.0% (n = 500, h = 20), 7.0 / 8.5% (n = 2000), under both. |
| [PY-03](REVIEW-2026-12-11.md#py-03) | stands | run: `py03_ic.py`; `ic_se.py` (plain numpy) | Outputs identical byte for byte, `ic_se.py` in the rerun that reached its end. sd(ic) x sqrt(n) = 0.98 / 1.46 / 2.10 / 1.66 / 3.76 over the five cases and no standard-error column in `metrics`, under both. |
| [PY-04](REVIEW-2026-12-11.md#py-04) | stands | run: `py04_ssc.py` | Output identical byte for byte. An exactly calibrated 90% interval reads a mean `ssc` of 0.8203 at 3 bins and n = 30, and 0.5984 at 10 bins, under both. |
| [PY-05](REVIEW-2026-12-11.md#py-05) | stands | read | `python/rheon/corr.py` has no diff. |
| [PY-06](REVIEW-2026-12-11.md#py-06) | stands | run: `py06_cen03_nearest.py`, `py06_cholZ.py` | `py06_cholZ.py` identical byte for byte; `py06_cen03_nearest.py` has the same numbers and differs only in the seconds column (`col_cmp.py`: 0 of 25 lines differ with it blanked). Cholesky of the returned matrix succeeds on 0 of 50 inputs (k = 20) under both. |
| [PY-07](REVIEW-2026-12-11.md#py-07) | stands | run: `py07_solve.py`; `ridge_singular.py` (plain numpy) | Outputs identical byte for byte. `ridge=0` on an exactly collinear system returns slopes 15.89 / 15.40 / -14.90, and -1.51 / -2.00 / 2.51 with the rows shuffled, 0 warnings, under both. |
| [PY-08](REVIEW-2026-12-11.md#py-08) | cited code moved only | read | Same text at `python/rheon/polars/eval.py:4942-4945` (one line lower) and `_eval_compare.py:344-351` (was `:322-329`). |
| [PY-09](REVIEW-2026-12-11.md#py-09) | cited code moved only | read | Same text at `_eval_compare.py:979-997` and `:1051-1088` (40 lines lower). |
| [PY-10](REVIEW-2026-12-11.md#py-10) | stands | read | `python/rheon/polars/sim.py` has no diff. |
| [PERF-01](REVIEW-2026-12-11.md#perf-01) | stands | run: `perf01_cpu.py 3`, two pairs | Timing under load 15 to 29, so not digit for digit. Solve share of a default row at half-life 100 from CPU time, k = 5 / 20 / 50: old 0.44 / 0.59 / 0.74, new 0.44 / 0.61 / 0.74 in the first pair; old 0.46 / 0.64 / 0.76, new 0.42 / 0.60 / 0.75 in the second. |
| [PERF-02](REVIEW-2026-12-11.md#perf-02) | stands | read | `gaps.rs` and `ewcov.rs` have no diff. `measure.py targets` fails with the same error under both builds and tests nothing. |
| [PERF-03](REVIEW-2026-12-11.md#perf-03) | stands | read | `ewridge.rs` and `ewcov/held.rs` have no diff. |
| [PERF-04](REVIEW-2026-12-11.md#perf-04) | cited code moved only | read | `checks.rs`, `ewridge.rs` and `clock.rs` have no diff; the stream's own factor is the same text one line lower (`stream.rs:5051`). `measure.py clock` fails with the same error under both builds. |
| [PERF-05](REVIEW-2026-12-11.md#perf-05) | stands | read | `budgets.toml`, `crates/rheon-bench/src/lib.rs` and `docs/PERFORMANCE.md` have no diff, so no budget case was added for the paths [PERF-01](REVIEW-2026-12-11.md#perf-01) to [PERF-04](REVIEW-2026-12-11.md#perf-04) name. |
| [PERF-06](REVIEW-2026-12-11.md#perf-06) | stands | read | `Cargo.toml`, `Cargo.lock`, `crates/rheon-core/Cargo.toml` and `pool.rs` have no diff. |
| [CEN-01](REVIEW-2026-12-11.md#cen-01) | stands | run: `cen01_bandit_ridge.py` | Output identical byte for byte. Share of the true slope kept at the defaults 1.0032 / 0.9368 / 0.1230 / 0.0014 with features in units of 1 / 1e-1 / 1e-2 / 1e-3 under both. |
| [CEN-02](REVIEW-2026-12-11.md#cen-02) | stands | run: `cen02_krls.py` | Output identical byte for byte. Dictionary of 1 / 3 / 15 / 100 atoms at feature spread 1e-3 / 1e-2 / 1e-1 / 1; tail RMSE 1.304 at 1e-3 against 0.541 with the scale-free width, under both. |
| [CEN-03](REVIEW-2026-12-11.md#cen-03) | stands | run: `cen03_nearest.py` | Output identical byte for byte. At 100 columns the default stops at 100 iterations where 128 to 179 are needed, with a smallest eigenvalue of -3.74e-06 to -1.10e-04 at return and 0 warnings, under both. |
| [CEN-04](REVIEW-2026-12-11.md#cen-04) | stands | run: `cen04_inf.py`, two pairs | Every column that is not a time is the same under both (`cen04_cols.py`: 0 of 19 lines differ with the time columns blanked, in both pairs): largest prediction difference 2.21e-01 / 2.30e-01 / 3.11e-01 at k = 5 / 20 / 50. Second pair, ns a row at `half_life=inf` against `half_life=1e15`: old 5075 / 1440, 11250 / 2957, 33944 / 3424; new 2840 / 1544, 8730 / 1439, 34817 / 5214 (load 20 to 28). |
| [CEN-05](REVIEW-2026-12-11.md#cen-05) | cited code moved only | read | The same copies at both commits (`git grep` of the two literals): four low and three nearest spellings of half the log of two pi outside tests, two low and one nearest of the log of two pi. One copy moved: `cluster/gmm.rs:599` (was `:605`). |
| [SSP-01](REVIEW-2026-12-11-UPDATE.md#ssp-01) | stands | run: `hmm_clear2.py`, `kal_break.py` | Outputs identical byte for byte. With a row of weight 0 straight after the break: 59 values written for 54 observations, 5 written twice, and row 30 of weight 0 carries values, under both. |
| [SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02) | stands | run: `cost.py`, two pairs | Timing under load 15 to 20. Microseconds a row for `kalman`, k = 11 with standard errors, from no smoother to D = 3000: old 3.14 to 6849, new 3.68 to 5595 (first pair); old 2.39 to 5587, new 2.17 to 4244 (second pair). The cost of a row still grows with the rows inside `D`. |
| [SSP-03](REVIEW-2026-12-11-UPDATE.md#ssp-03) | stands | run: `reset_cap.py`, `tail.py` | Outputs identical byte for byte. After a reset observations 55 to 59 have no value, and `smoothed_tail` on an `hmm` spec is refused, under both. |
| [SSP-04](REVIEW-2026-12-11-UPDATE.md#ssp-04) | stands | run: `embargo_tie.py` | Output identical byte for byte. D = 1.1, E = 0.2 on a 0.1 grid: the newest row in the value is 29 where the exact rule gives 28, under both. |
| [SSP-05](REVIEW-2026-12-11-UPDATE.md#ssp-05) | stands | run: `gap_lib.py` | Output identical byte for byte. At h = 20 the smoother's variance ratio is 0.509 at spacing 1 and 0.938 at spacing 20, under both. |
| [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06) | stands | run: `prepass.py` | Same shape, seconds only. `smooth_span = 10` at the default cap: one call of 40,000 rows takes 0.379 s old and 0.367 s new, against 0.199 s and 0.161 s in calls of 700 rows. |
| [SSP-07](REVIEW-2026-12-11-UPDATE.md#ssp-07) | stands | run: `multi.py` | Every count is the same; only microseconds a row differ. With 4 targets the last row holds 4 lists of 44 (176 numbers) and `smoothed_coef` takes 1,468 bytes a row against 365 under `smooth_lag`, under both. |
| [SSP-08](REVIEW-2026-12-11-UPDATE.md#ssp-08) | stands | run: `capclock.py` | Output identical byte for byte. `kalman` with `gap_cap = 10`: the value for clock 49 is carried by row 90, 1040 later on the clock column, under both. |
| [SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09) | stands | run: `bounds.py`, `rowclock.py`, `tail_consistency.py`, `multi.py` | `rowclock.py` and `tail_consistency.py` identical byte for byte. `bounds.py` differs in 2 of 51 lines, the wording of two refusals that are not among the five items; see the note. |
| [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01) | stands | run: `cap_vs_rss.py` (`32`; `8 seqtest`), `mem_groups.py` (`25000 20 ewridge`; `25000 20 seqtest`) | The counted bytes are the same under both (1,326 a group for `ewridge`, 249 for `seqtest`); resident bytes a group 7,228 old and 7,280 new (5.5 times the count on both), 6,646 old and 6,749 new for `seqtest` (26.7 and 27.1 times). |
| [MEM-02](REVIEW-2026-12-11-UPDATE.md#mem-02) | stands | read | `budgets.toml` and `scripts/budgets.py` have no diff. |
| [MEM-03](REVIEW-2026-12-11-UPDATE.md#mem-03) | stands | read | `tests/test_scaling.py` has no diff. |
| [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01) | stands | run: `c_refused.py`, `c_refused_models.py`, `c_old_clocked.py load`, `c_old_clocked2.py load` | Outputs identical byte for byte. 138 states saved by the build before the update (69 with a group, 69 without) are refused as damaged under both builds. |
| [INV-02](REVIEW-2026-12-11-UPDATE.md#inv-02) | stands | run: `a_cap.py`, `a_cap2.py` | Identical but for the line that names the build. The notice still prints 65,592 bytes as "past half of max_state_bytes (262144)" and the refusal still names "the default max_state_bytes of 262143", under both. |
| [INV-03](REVIEW-2026-12-11-UPDATE.md#inv-03) | stands | run: `b_once5.py`, `b_once3.py`, `b_once4.py`, `b_once6.py` | Outputs identical byte for byte (`b_once3.py` ends with the same script error after its table under both). With a gap past `gap_cap` before a row of weight 0: 49 values written for 45 stamps, and the row of weight 0 carries four of them, under both. |

### Notes on rows

**[REG-04](REVIEW-2026-12-11.md#reg-04), `time02_read_infl.py`.** The script spends most of its time outside the library, on the
exact law. Rerun with a limit of 300 seconds, it was stopped under both builds after writing 18
lines each, and those 18 lines are identical byte for byte. They are also equal to the first 18
lines of the one complete output of this script under `2e11f39` (46 lines, made by the other
half's status pass in a run of 749.7 seconds), and the first 30 lines of that complete output are
equal to the 30 lines the update stored under `52bab89` before it stopped the script at nine
minutes. So lines 1 to 30 are the same under both builds, and lines 31 to 46 exist under
`2e11f39` only. The library's part of the script is covered to the end by `reg04_ratios.py`,
which imports the script's own cases and prints the 36 ratios.

**[TREE-01](REVIEW-2026-12-11.md#tree-01), the saved state.** `tree01_state_diff.py` writes the state of the default classifier
after 4,000 rows of the probe's stream under each build. The two states differ in three numbers
and nothing else: `last_split_attempt` of the two leaves is 1342.962201703349 and
2457.037798296651 on the old build and 200.0 and 200.0 on the new, and one leaf's `mix_cov` is
1.3712037982247591 against 1.37120379822476. So the schedule field now holds a count of the
leaf's own rows where it held the weight the leaf inherited at the split. The finding's own
scripts read the tree at 200-row boundaries and print the same under both builds.

**[TREE-06](REVIEW-2026-12-11.md#tree-06).** Read at `2e11f39`: a leaf whose majority share passes `max_share_to_split` is still
set inactive and its observers dropped, in both files; the range for Hellinger is still
`log2(classes)`; the bound's `n` is now `kish_n(obs_tot, sum of w2)` under `merit_preprune` and
the weight sum otherwise. Not run: no Python builder reaches either kind.

**[TREE-07](REVIEW-2026-12-11.md#tree-07), both builds side by side** (`tree07_grace.py`: 20,000 rows, chunks of 50, first
50-row boundary with more than one leaf, then leaves at the end; old then new):

| kind | `merit_preprune` | weights | first split, old | first split, new | leaves, old | leaves, new |
|---|---|---|---|---|---|---|
| classifier | True | all 1 | 200 | 200 | 6 | 6 |
| classifier | True | all 1e-3 | never | 200 | 1 | 6 |
| classifier | True | all 1e3 | 50 | 200 | 6 | 6 |
| classifier | True | lognormal, mean 1 | 250 | 450 | 4 | 5 |
| classifier | True | lognormal x 1e-3 | never | 450 | 1 | 5 |
| classifier | True | lognormal x 1e3 | 50 | 450 | 4 | 5 |
| classifier | False | all 1 | 200 | 200 | 10 | 10 |
| classifier | False | all 1e-3 | never | never | 1 | 1 |
| classifier | False | all 1e3 | 50 | 50 | 1638 | 1638 |
| classifier | False | lognormal, mean 1 | 250 | 250 | 10 | 10 |
| classifier | False | lognormal x 1e-3 | never | never | 1 | 1 |
| classifier | False | lognormal x 1e3 | 50 | 50 | 1442 | 1442 |
| regressor | True | all 1 | 200 | 200 | 4 | 4 |
| regressor | True | all 1e-3 | never | 200 | 1 | 4 |
| regressor | True | all 1e3 | 50 | 200 | 6 | 4 |
| regressor | True | lognormal, mean 1 | 250 | 450 | 4 | 3 |
| regressor | True | lognormal x 1e-3 | never | 450 | 1 | 3 |
| regressor | True | lognormal x 1e3 | 50 | 450 | 7 | 3 |
| regressor | False | all 1 | 200 | 200 | 62 | 62 |
| regressor | False | all 1e-3 | never | never | 1 | 1 |
| regressor | False | all 1e3 | 50 | 50 | 604 | 584 |
| regressor | False | lognormal, mean 1 | 250 | 250 | 75 | 75 |
| regressor | False | lognormal x 1e-3 | never | never | 1 | 1 |
| regressor | False | lognormal x 1e3 | 50 | 50 | 622 | 607 |

What is fixed: at the default, the schedule and the tree no longer depend on a constant factor
on the weights (three scales give the same first split and the same leaves, for equal and for
unequal weights). What is left of the finding: under `merit_preprune=False` the schedule still
reads the raw weight, which the changelog records as kept on purpose for that mode, and
`sgt.rs:671`, which the finding also cites, has no diff (core-only, read).

**[TREE-09](REVIEW-2026-12-11.md#tree-09), both builds side by side** (`tree09_amf.py`: `amf_regressor`, 5 features, 10 trees,
40,000 rows; the features move to another part of the space at row 2,000):

| case | build | leaves a tree when cutting stops | no tree grew after | `total_bytes` at the end | tail RMSE, last 5,000 rows | RMSE, rows 2,000 to 7,000 |
|---|---|---|---|---|---|---|
| default cap | old | 91 | row 100 | 263,011 | 0.8678 | 0.8732 |
| default cap | new | 23,302 | row 25,000 | 67,110,691 | 0.2923 | 0.4341 |
| `max_state_bytes=262144` written | old | 91 | row 100 | 263,015 | 0.8678 | 0.8732 |
| `max_state_bytes=262144` written | new | 91 | row 100 | 263,015 | 0.8678 | 0.8732 |
| 64 MiB written | old | 23,302 | row 25,000 | 67,110,695 | 0.2923 | 0.4341 |
| 64 MiB written | new | 23,302 | row 25,000 | 67,110,695 | 0.2923 | 0.4341 |

"Row 25,000" is the mark after which no tree grew; the last mark at which trees were still growing
is row 20,000 (20,000 leaves a tree). What is fixed: the size. The default partition is now set by
about the first 23,300 rows at 5 features, not the first 91, and the tail error of this stream
falls from 0.8678 to 0.2923 (noise sd 0.1). What is left of the finding: the rule. A tree at its
budget stops cutting for good and keeps the splits that came first, and under the old cap written
out the new build gives the old numbers digit for digit. The new build also raises a notice when a
tree first reaches its budget, in all three cases. The deeper forest costs more a row: on the old
build, in one run at load 8, 5.9 microseconds a row at the default against 46.9 with 64 MiB
written; the new build's 125.4 was measured at load 23 and is not comparable.

**[SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09), two refusals reworded.** The two lines of `bounds.py` that differ are refusals of a cap
too small to hold anything. Shortened:

- old: `... past max_state_bytes of 100, so no span could be held. Raise max_state_bytes (at most
  64 MiB), or leave out smooth_span.`
  new: `... past max_state_bytes of 100, so no span could be held. Raise max_state_bytes, or
  leave out smooth_span.`
- old: `... past max_state_bytes of 50. Lower n_components, or raise max_state_bytes (at most 64
  MiB).`
  new: `... past max_state_bytes of 50. Lower n_components, or raise max_state_bytes.`

This is plan entry 700 (the ceiling of 64 MiB is gone). It touches none of the five items. Item 1
by reading: the kalman docstring's paragraph on `max_state_bytes` now says "at most the bank's
`max_total_bytes`" and still ends "Only with `smooth_lag`." (`python/rheon/_spec_kalman.py:251-259`),
and the refusal still says "max_state_bytes is set, but smooth_lag is not ... Set smooth_lag"
(printed the same by `bounds.py` under both builds). Items 2 to 5: the lines of `bounds.py`,
`rowclock.py` and `tail_consistency.py` that show them are the same under both builds.

### Second half: no finding of its own

None. No run showed a defect that is new and is not already filed.

What the runs did show beside "the same":

- Two statuses moved, [TREE-07](REVIEW-2026-12-11.md#tree-07) and [TREE-09](REVIEW-2026-12-11.md#tree-09), both to "partly fixed". The reading pass had said so
  before the build existed; the runs confirm it and give the sizes (tables above).
- Three numbers changed that no earlier record gave: the regressor's leaves under
  `merit_preprune=False` at weights of 1,000 (604 to 584, 622 to 607), the classifier's
  `last_split_attempt` in a saved state, and the wording of two refusals. The first is under
  "Leads not confirmed". The second and the reach of the weight change are the subject of this
  extension's tree-weights area (its [KISH-04](#kish-04) and [KISH-07](#kish-07)), and the forests' new default cap is
  the subject of its forest-cap area ([AMF-01](#amf-01) to [AMF-06](#amf-06)); nothing is repeated here.
- No script that ran under `52bab89` fails or is refused under `2e11f39`. The four runs that
  ended with return code 1 fail the same way under both builds, from the scripts' own code.

### Second half: what was read and run

Scope: 74 earlier findings. From the first review: [GLM-01](REVIEW-2026-12-11.md#glm-01)..05, [VOL-01](REVIEW-2026-12-11.md#vol-01)..06, [COV-01](REVIEW-2026-12-11.md#cov-01)..05,
[REG-01](REVIEW-2026-12-11.md#reg-01)..06, [TREE-01](REVIEW-2026-12-11.md#tree-01)..13, [WIN-01](REVIEW-2026-12-11.md#win-01)..03, [PY-01](REVIEW-2026-12-11.md#py-01)..10, [PERF-01](REVIEW-2026-12-11.md#perf-01)..06, [CEN-01](REVIEW-2026-12-11.md#cen-01)..05 (59). From the update:
[SSP-01](REVIEW-2026-12-11-UPDATE.md#ssp-01)..09, [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01)..03, [INV-01](REVIEW-2026-12-11-UPDATE.md#inv-01)..03 (15). "Old" below is the build at `52bab89`, "new" the build at
`2e11f39`, 26 commits apart.

Result in one paragraph: 63 stand (45 by run, 18 by reading), 3 are partly fixed ([TREE-07](REVIEW-2026-12-11.md#tree-07) and
[TREE-09](REVIEW-2026-12-11.md#tree-09) by run, [TREE-06](REVIEW-2026-12-11.md#tree-06) by reading), 8 could only be read and show a move of the cited code with
the same text. None is fixed, none is worse. In the 47 items checked by run, every number that
carries a finding is the same under both builds except in the two tree findings the commits worked
on (plan entry 695 for [TREE-07](REVIEW-2026-12-11.md#tree-07), plan entry 694 for [TREE-09](REVIEW-2026-12-11.md#tree-09)).

The runs were made by one reviewer; a second made six more runs (below), compared every pair of outputs again, and wrote this section.

**What was run.** Each finding's own script, unchanged and started by its full path, under the two
builds, each from an empty working folder, with 2 threads, through the wrapper `run1.sh`. The list
of runs with return code, seconds and load is `runs.log`; which script belongs to which finding is
in `manifest*.txt`; outputs are `<ID>.<script>.new.out` (`52bab89`) and `<ID>.<script>.ext.out`
(`2e11f39`). All names here are relative to the scratch folder `scratch/ext-status-b/`.

- 152 runs in `runs.log`: 44 under `52bab89`, 108 under `2e11f39`; 84 different script files,
  108 run names (a script with several argument sets counts once per set). 140 ended with return
  code 0, 8 were stopped by the time limit, 4 ended with return code 1 (the same script error
  under both builds, see below).
- 108 pairs of outputs were compared (`cmp4.sh`, results in `cmp4.txt`, every difference in
  `cmp4.diffs.txt`): 71 identical byte for byte, 9 identical once the elapsed-seconds text is
  removed, 28 different. Of the 28: 15 differ only in a time, a rate or a resident-memory figure;
  2 only in the line that names the build; 1 only in the order a dictionary is printed in; 3 are
  the first-pass outputs of the three scripts that hit the time limit (replaced by the reruns
  below); 7 carry a real difference ([TREE-07](REVIEW-2026-12-11.md#tree-07), [TREE-09](REVIEW-2026-12-11.md#tree-09), the saved state's length in [TREE-01](REVIEW-2026-12-11.md#tree-01), two
  refusals' wording in [SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09), and three listings of the builders' signatures and line numbers).
- For 45 pairs both outputs were made in this pass (all of SSP, [MEM-01](REVIEW-2026-12-11-UPDATE.md#mem-01), INV, [TREE-07](REVIEW-2026-12-11.md#tree-07), [TREE-09](REVIEW-2026-12-11.md#tree-09),
  [PERF-01](REVIEW-2026-12-11.md#perf-01), [CEN-04](REVIEW-2026-12-11.md#cen-04), the plain-numpy PY scripts, the rerun of `time02_read_infl.py`, two
  listings). For the other 63 the `52bab89`
  output is the one the update's status pass stored (`../upd-status-b/<name>.new.out`: same
  script, same arguments, same wrapper), and only the `2e11f39` output is new.
- 47 of the 74 items were checked by run. 27 were checked by reading.
- Six runs were added when the file was finished: `python/dm_size2.py`, `python/ic_se.py` and
  `verify-v3-statespace-regimes-time/time02_read_infl.py`, each once under both builds with the
  same wrapper and a limit of 300 seconds (run names end in `_r2`). The first two ran to the end
  (133 to 158 seconds) and their outputs are identical byte for byte. The third was stopped by the
  limit again under both builds; see [REG-04](REVIEW-2026-12-11.md#reg-04) under the table.
- The cited places of the coverage record's table for these commits were compared again between
  the two commits (`places.py` on `places.txt`, 98 places: 97 the same text, 1 different, which is
  the re-wrapped docstring of [SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09) item 1), and the numbers the update's table quoted were
  looked up in the `2e11f39` outputs (`quoted.py` on `quoted.txt`: 32 of 33 files hold every
  string; the 33rd, [PY-07](REVIEW-2026-12-11.md#py-07), prints the same three numbers in exponent form).
- The builders' and toolkit functions' signatures were listed under both builds (`sig_all.py`,
  284 lines): 5 lines differ, all by added arguments at the end (`hoeffding_tree_classifier`
  gained `nb_prior` and `nb_prior_odds`, `hoeffding_tree_regressor` gained `leaf_interval_kind`
  and `leaf_conformal_window_rows`, `giacomini_white` gained `max_state_bytes`). No default of an
  argument that existed at `52bab89` differs in that listing.

**What was only read.** The 27 items that have no script calling the library (the first review
derived them, re-implemented them in plain Python, or read them). For each, the cited files were
compared between the two commits with read-only git commands (`git diff --numstat 52bab89 2e11f39`
on each cited file, and the cited lines through `places.py`). [TREE-06](REVIEW-2026-12-11.md#tree-06) is core-only: no Python
builder reaches the adaptive tree or the adaptive forest, so its three rules were read in
`hat/classifier.rs` and `arf/classifier.rs` at `2e11f39`.

**What could not be run, and why.**

- `time02_read_infl.py` ([REG-04](REVIEW-2026-12-11.md#reg-04)) does not end inside the five minutes a run was allowed: it was
  stopped at 170 seconds in the first pass and at 300 seconds in the rerun, under both builds.
  The log of the other half's status pass shows one run of it under `2e11f39` ending after 749.7
  seconds. What was compared instead is listed under [REG-04](REVIEW-2026-12-11.md#reg-04).
- `perf/measure.py` ([PERF-02](REVIEW-2026-12-11.md#perf-02) with `targets`, [PERF-04](REVIEW-2026-12-11.md#perf-04) with `clock`) ends at once with the same
  error under `52bab89` (stored) and `2e11f39`: `AttributeError: module 'rheon' has no attribute
  'ModelBank'`. The script calls a name neither build has, so it tests nothing; both items were
  read.
- The Rust unit tests cannot be run (nothing may compile), so nothing core-only was run.
- The timing scripts ([PERF-01](REVIEW-2026-12-11.md#perf-01), [CEN-04](REVIEW-2026-12-11.md#cen-04), [SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02), [SSP-06](REVIEW-2026-12-11-UPDATE.md#ssp-06)) ran while the machine's load average was
  15 to 29 on 4 cores. They were run as back-to-back pairs, twice for [PERF-01](REVIEW-2026-12-11.md#perf-01), [CEN-04](REVIEW-2026-12-11.md#cen-04) and [SSP-02](REVIEW-2026-12-11-UPDATE.md#ssp-02),
  but not again on the quiet machine, since finished runs were not to be redone. Their wall and
  CPU times are given as measured and are not evidence of a speed change in either direction.
- Nothing was built, installed or fetched, and no checkout was written to. 

### Second half: the changes' own claims, tested

- Plan entry 695, the changelog: `grace_period` counts Kish rows under `merit_preprune=True`, so
  the tree does not depend on a constant factor on the weights. Ran `tree07_grace.py` under both
  builds. Held: at weights of 1, 1e-3 and 1e3 the first split is at row 200 and the leaves are 6
  (classifier) and 4 (regressor) in all three; with lognormal weights at three scales, row 450
  and 5 and 3 leaves in all three.
- Plan entry 695, the changelog: "Unit-weight outputs and `river` oracles are bit-identical".
  Ran the unit-weight tree scripts of [TREE-01](REVIEW-2026-12-11.md#tree-01) and [TREE-03](REVIEW-2026-12-11.md#tree-03) and the unit-weight rows of
  `tree07_grace.py`. Held in what these scripts print (first split rows, leaf counts, tail
  errors: identical), which is not a test of every output row; the saved state of the default
  classifier does differ ([TREE-01](REVIEW-2026-12-11.md#tree-01) note). Not judged here beyond that.
- Plan entry 695, the changelog: `merit_preprune=False` keeps the earlier counts. Ran
  `tree07_grace.py`. Held for the classifier (first split and leaves the same in all six cases)
  and for the regressor's first split; the regressor's leaves at weights of 1,000 moved (see the
  lead below), so "could not test" for the regressor's outputs under that mode.
- Plan entry 694, the changelog: the forests default to 64 MiB a group, up from 256 KiB. Ran
  `tree09_amf.py`. Held: the new build's default run equals its run with 64 MiB written in every
  count (23,302 leaves a tree, tail RMSE 0.2923), and the old build's default equals 262,144
  written.
- Plan entry 694, the changelog: "about 1.9 KB a distinct row for ten trees of two features and
  4.5 KB for ten features". The run has 5 features: 2,880,931 bytes at 1,000 rows, 2.88 KB a row,
  144 bytes a node at two nodes a row and ten trees (computed). A node of 64 + 16k bytes gives
  that at k = 5 and gives the two stated figures at k = 2 and k = 10 (computed). Held, by one
  case between the two stated.
- Plan entry 694, the changelog: the notice at the cap "says what a forest does there, stops
  cutting and goes on learning in its nodes". Ran `tree09_amf.py`. Held: the warning reads "a
  tree of the forest reached its node budget ... and stops cutting: it goes on learning in the
  nodes it has, but grows no deeper". That it is raised once only could not be tested: the script
  keeps each distinct message once.
- Plan entry 694, the changelog: "A deeper forest costs more a row" (1.9 to 4.6 microseconds at
  256 KiB against 16.8 to 22.1 at 64 MiB, at 200,000 rows). Ran `tree09_amf.py` (40,000 rows, 5
  features). The direction held (5.9 against 46.9 microseconds a row on the old build in one
  run); the sizes could not be tested on a loaded machine.
- Plan entry 700: every cap is the caller's to raise. `bounds.py` under both builds. Held for the
  two refusals it prints: "(at most 64 MiB)" is gone from both.

### Second half: leads not confirmed

- Under `merit_preprune=False` the regressor's tree at constant weights of 1,000 has 584 leaves
  where it had 604, and 607 where it had 622 with lognormal weights times 1,000, while the first
  split (row 50) and every unit-scale and 1e-3 case are the same. Plan entry 695 also changed the
  regressor's variance to a reliability-weighted form, which would move non-unit weights in
  either mode; the cause was not traced, and whether the changelog's list of what moves covers
  this case was not checked.
- One leaf's `mix_cov` in the classifier's saved state differs in its last digits between the
  builds (1.3712037982247591 against 1.37120379822476) on a unit-weight stream. Not traced.
- `tree07_grace.py`, lognormal weights of mean 1 under the default: the first split moved from
  row 250 to row 450 and the leaves at the end from 4 to 5 (classifier) and 4 to 3 (regressor).
  This is the intended effect of counting Kish rows; whether 450 is the right row for these
  weights was not derived.
- No speed claim is made from the timing pairs. Across the two pairs of `perf01_cpu.py`,
  `cen04_inf.py` and `cost.py` the builds trade places from cell to cell, under load 15 to 29.
- Lines 31 to 46 of `time02_read_infl.py` exist under `2e11f39` only, so the exact-law columns of
  its last three cases were not compared between builds. The library's ratios for those cases
  were (`reg04_ratios.py`).

## The lead's scripts

The four scripts the lead wrote for this extension, each followed by what it printed. `lab`, `lab2` and `lab3` in a printed line are the builds at `47f0246`, `52bab89` and `2e11f39`; `b1`, `b2` and `b3` in a file's name are the same three.

### `lead_gate01.py`

For [GATE-01](#gate-01).

```python
"""Lead check of GATE-01, written independently of the area's script: a default glm on a target with a
large mean. For each family and level, over 20 streams of 200 rows: how many served predictions are off
from the true mean by more than a factor e, and by more than e^3; then one stream printed row by row."""
import os, sys, warnings
os.environ.setdefault("POLARS_MAX_THREADS", "2"); os.environ.setdefault("RAYON_NUM_THREADS", "2")
import numpy as np, polars as pl
import rheon
from rheon import polars as rp
warnings.simplefilter("ignore")
print("build", os.path.dirname(rheon.__file__).split("/")[3])
INF = float("inf"); BETA = np.array([0.3, -0.2, 0.25])
def one(fam, mu0, seed, n=200):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3)); eta = np.log(mu0) + X @ BETA
    y = rng.poisson(np.exp(eta)).astype(float) if fam == "poisson" else rng.gamma(4.0, np.exp(eta) / 4.0)
    df = pl.DataFrame({"t": np.arange(n, dtype=float), "x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "y": y})
    spec = rp.spec.glm("m", targets=["y"], features=["x0", "x1", "x2"], family=fam, clock="t", half_life=INF, gap_cap=10.0)
    u = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    return u, eta, y
first = True
for fam in ("gamma", "poisson"):
    for mu0 in (1.0, 500.0, 1e4, 1e6):
        n1 = []; n3 = []; served = []
        for seed in range(700, 720):
            u, eta, y = one(fam, mu0, seed)
            if first: print("columns:", u.columns); first = False
            p = u["pred_y"].fill_null(float("nan")).to_numpy(); ok = np.isfinite(p) & (p > 0)
            e = np.zeros(len(p)); e[ok] = np.abs(np.log(p[ok]) - eta[ok])
            n1.append(int((e > 1).sum())); n3.append(int((e > 3).sum())); served.append(int(ok.sum()))
        print(f"{fam:8s} mean {mu0:9.0f}: served rows (median) {np.median(served):.0f}; off by > e: median {np.median(n1):.0f}, max {max(n1)}; off by > e^3: median {np.median(n3):.0f}, max {max(n3)}")
u, eta, y = one("gamma", 1e6, 700)
p = u["pred_y"].fill_null(float("nan")).to_numpy(); wr = u["withheld_reason"].to_list() if "withheld_reason" in u.columns else [None] * len(p)
print("gamma, mean 1e6, seed 700: row, y, true mean, pred_y, withheld_reason")
for i in list(range(0, 24)) + [30, 40, 50, 60, 62, 63, 64, 65, 66, 70, 100]:
    print(f"  {i:3d} {y[i]:12.0f} {np.exp(eta[i]):12.0f} {p[i]:14.4g} {wr[i]}")
```

Under the build at `2e11f39`:

```text
build lab3
columns: ['t', 'x0', 'x1', 'x2', 'y', 'pred_y', 'resid_y', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef']
gamma    mean         1: served rows (median) 193; off by > e: median 0, max 2; off by > e^3: median 0, max 0
gamma    mean       500: served rows (median) 193; off by > e: median 12, max 18; off by > e^3: median 3, max 5
gamma    mean     10000: served rows (median) 193; off by > e: median 24, max 28; off by > e^3: median 11, max 15
gamma    mean   1000000: served rows (median) 193; off by > e: median 42, max 45; off by > e^3: median 24, max 29
poisson  mean         1: served rows (median) 193; off by > e: median 1, max 4; off by > e^3: median 0, max 0
poisson  mean       500: served rows (median) 194; off by > e: median 9, max 14; off by > e^3: median 3, max 6
poisson  mean     10000: served rows (median) 194; off by > e: median 17, max 22; off by > e^3: median 11, max 14
poisson  mean   1000000: served rows (median) 194; off by > e: median 30, max 36; off by > e^3: median 24, max 29
gamma, mean 1e6, seed 700: row, y, true mean, pred_y, withheld_reason
    0      1255392      1185881            nan below_min_weight
    1      1123655      1574770            nan below_min_weight
    2       772898       724941            nan below_min_weight
    3      1220259       532018            nan below_min_weight
    4      1174484      1053195            nan not_identified
    5       823761       791996            nan not_identified
    6       428163       698316          14.91 None
    7      1009599      1088187          16.07 None
    8      1994826      1132551          81.59 None
    9      1158695       998275          7.473 None
   10       281181       550163          38.16 None
   11       400578       898394          38.67 None
   12      1390496       973220          30.94 None
   13      1393656       931695          106.7 None
   14      2242354      1405388          169.9 None
   15       472906       595349            nan not_identified
   16       525688       923695          606.8 None
   17      1818248      2655098          641.5 None
   18       635704       642906           2093 None
   19       729497       480956            162 None
   20       992414      1307805          625.7 None
   21      1647659      1971627            187 None
   22      1553587      1942500           4048 None
   23       806059       896098           9067 None
   30       241636       378425          297.7 None
   40      1502495      1409730       3.38e+05 None
   50      1028435      1034853      4.214e+05 None
   60      2310758      1048295      5.727e+05 None
   62       688023       803739      3.759e+05 None
   63       407745       768685      5.648e+05 None
   64       711812       849064      9.517e+05 None
   65       830925       661069      7.242e+05 None
   66      2522809      1732247      1.674e+06 None
   70       125206       915581      9.503e+05 None
  100       996660      1123529      1.217e+06 None
```

Under the build at `52bab89`, the summary lines:

```text
build lab2
gamma    mean         1: served rows (median) 196; off by > e: median 0, max 4; off by > e^3: median 0, max 0
gamma    mean       500: served rows (median) 196; off by > e: median 15, max 25; off by > e^3: median 5, max 8
gamma    mean     10000: served rows (median) 196; off by > e: median 27, max 32; off by > e^3: median 14, max 21
gamma    mean   1000000: served rows (median) 196; off by > e: median 44, max 49; off by > e^3: median 27, max 36
poisson  mean         1: served rows (median) 196; off by > e: median 2, max 8; off by > e^3: median 0, max 0
poisson  mean       500: served rows (median) 194; off by > e: median 8, max 13; off by > e^3: median 2, max 5
poisson  mean     10000: served rows (median) 194; off by > e: median 16, max 20; off by > e^3: median 10, max 13
poisson  mean   1000000: served rows (median) 194; off by > e: median 28, max 34; off by > e^3: median 22, max 27
```

Under the build at `47f0246`, the summary lines:

```text
build lab
gamma    mean         1: served rows (median) 196; off by > e: median 0, max 4; off by > e^3: median 0, max 0
gamma    mean       500: served rows (median) 196; off by > e: median 15, max 25; off by > e^3: median 5, max 8
gamma    mean     10000: served rows (median) 196; off by > e: median 27, max 32; off by > e^3: median 14, max 21
gamma    mean   1000000: served rows (median) 196; off by > e: median 44, max 49; off by > e^3: median 27, max 36
poisson  mean         1: served rows (median) 196; off by > e: median 2, max 8; off by > e^3: median 0, max 0
poisson  mean       500: served rows (median) 194; off by > e: median 8, max 13; off by > e^3: median 2, max 5
poisson  mean     10000: served rows (median) 194; off by > e: median 16, max 20; off by > e^3: median 10, max 13
poisson  mean   1000000: served rows (median) 194; off by > e: median 28, max 34; off by > e^3: median 22, max 27
```

### `lead_kish.py`

For [KISH-01](#kish-01) and [KISH-02](#kish-02).

```python
"""Lead checks of KISH-01 and KISH-02, written independently of the area's scripts.
  decay            weights that grow with time: does the regressor tree ever split on a step that appears at row 6,000?
  save <file> <k>  feed 2,000 rows to a default tree, save the state, write the uninterrupted outputs beside it
                   (k = reg, clf or clf2; clf2 is a classifier stream of 6,000 rows whose tree splits after the cut)
  load <file> <k>  load that state under this build, feed the rows after the cut, compare with the uninterrupted outputs of each build"""
import os, sys, warnings
os.environ.setdefault("POLARS_MAX_THREADS", "2"); os.environ.setdefault("RAYON_NUM_THREADS", "2")
import numpy as np, polars as pl
import rheon
from rheon import polars as rp
warnings.simplefilter("ignore")
B = os.path.dirname(rheon.__file__).split("/")[3]
print("build", B)
F = ["x0", "x1", "x2"]
mode = sys.argv[1]
if mode == "decay":
    N, T0 = 14000, 6000
    for tau in (300.0, 1000.0, 5000.0, None):
        rng = np.random.default_rng(21); X = rng.uniform(-2, 2, (N, 3)); t = np.arange(N)
        w = np.ones(N) if tau is None else np.exp((t - N) / tau) * 1e6
        hi = (t >= T0) & (X[:, 0] > 0.3)
        y = np.where(hi, 3.0, 0.0) + 0.5 * rng.standard_normal(N)
        df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "y": y, "w": w})
        spec = rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=F, weight="w", leaf_prediction="mean")
        bank = rp.ModelBank([spec])
        u = pl.concat([bank.fit_predict(df.slice(s, 50)) for s in range(0, N, 50)]).unnest("m")
        p = u["pred_y"].fill_null(float("nan")).to_numpy(); tl = slice(10000, N)
        rmse = float(np.sqrt(np.nanmean((y[tl] - p[tl]) ** 2)))
        a = float(np.nanmean(p[tl][X[tl, 0] > 0.3])); b = float(np.nanmean(p[tl][X[tl, 0] <= 0.3]))
        kish = float(w[:N].sum() ** 2 / (w[:N] ** 2).sum())
        print(f"tau {tau}: Kish size of all rows {kish:.1f}; rows 10,000 on: RMSE {rmse:.3f}; mean prediction where x0 > 0.3 {a:.3f}, elsewhere {b:.3f}")
else:
    path, kind = sys.argv[2], sys.argv[3]
    N, CUT = (6000, 2000) if kind == "clf2" else (3000, 2000)
    rng = np.random.default_rng(5); X = rng.uniform(-2, 2, (N, 3))
    if kind == "clf2":
        lab = (X[:, 0] > 0.3) ^ (rng.random(N) < 0.1) ^ ((X[:, 1] > 1.0) & (X[:, 0] > 0.3))
        y = np.where(lab, "a", "b")
        spec = rp.spec.hoeffding_tree_classifier("m", features=F, label="y", classes=["a", "b"])
    elif kind == "reg":
        y = np.where(X[:, 0] > 0.3, 2.0, -1.0) + 0.5 * X[:, 1] + 0.5 * rng.standard_normal(N)
        spec = rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=F, leaf_prediction="mean")
    else:
        lab = (X[:, 0] > 0.2) ^ (X[:, 1] > 0.8); lab ^= rng.random(N) < 0.1
        y = np.where(lab, "a", "b")
        spec = rp.spec.hoeffding_tree_classifier("m", features=F, label="y", classes=["a", "b"])
    df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "y": y})
    def nums(u): return [c for c in u.columns if u[c].dtype.is_numeric()]
    if mode == "save":
        bank = rp.ModelBank([spec]); bank.fit_predict(df.slice(0, CUT))
        raw = bank.save_bytes(); open(path, "wb").write(raw)
        full = rp.ModelBank([spec]).fit_predict(df).unnest("m")
        full.select(nums(full)).write_ipc(path + ".full.ipc")
        print(f"saved {len(raw)} bytes after {CUT} rows; uninterrupted outputs written")
    else:
        raw = open(path, "rb").read()
        try:
            bank = rp.ModelBank.load_bytes(raw)
        except BaseException as e:
            print("REFUSED at load:", type(e).__name__, str(e).replace("\n", " ")[:400]); sys.exit(0)
        got = bank.fit_predict(df.slice(CUT, N - CUT)).unnest("m"); got = got.select(nums(got))
        for ref in sys.argv[4:]:
            r = pl.read_ipc(ref).slice(CUT)
            nd = 0; worst = 0.0
            for c in got.columns:
                if c not in r.columns: continue
                x = got[c].cast(pl.Float64).fill_null(float("nan")).to_numpy(); z = r[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()
                bad = ~((x == z) | (np.isnan(x) & np.isnan(z)))
                nd = max(nd, int(bad.sum()))
                if bad.any(): worst = max(worst, float(np.nanmax(np.abs(np.where(bad, x - z, 0.0)))))
            print(f"loaded; against {os.path.basename(ref)}: {nd} of {N - CUT} later rows differ, largest difference {worst:.3g}")
```

`decay`, under the builds at `52bab89` and at `2e11f39`:

```text
build lab2
tau 300.0: Kish size of all rows 600.0; rows 10,000 on: RMSE 0.611; mean prediction where x0 > 0.3 2.901, elsewhere 0.073
tau 1000.0: Kish size of all rows 2000.0; rows 10,000 on: RMSE 0.591; mean prediction where x0 > 0.3 2.918, elsewhere 0.058
tau 5000.0: Kish size of all rows 8853.5; rows 10,000 on: RMSE 0.585; mean prediction where x0 > 0.3 2.921, elsewhere 0.053
tau None: Kish size of all rows 14000.0; rows 10,000 on: RMSE 0.583; mean prediction where x0 > 0.3 2.921, elsewhere 0.053
build lab3
tau 300.0: Kish size of all rows 600.0; rows 10,000 on: RMSE 1.558; mean prediction where x0 > 0.3 1.280, elsewhere 1.279
tau 1000.0: Kish size of all rows 2000.0; rows 10,000 on: RMSE 1.558; mean prediction where x0 > 0.3 1.281, elsewhere 1.282
tau 5000.0: Kish size of all rows 8853.5; rows 10,000 on: RMSE 0.583; mean prediction where x0 > 0.3 2.921, elsewhere 0.052
tau None: Kish size of all rows 14000.0; rows 10,000 on: RMSE 0.583; mean prediction where x0 > 0.3 2.921, elsewhere 0.053
```

`load` under the build at `2e11f39`, of the regressor state (`reg`) saved by each build in turn, `47f0246`, `52bab89`, `2e11f39`:

```text
build lab3
loaded; against st_reg_b3.bin.full.ipc: 0 of 1000 later rows differ, largest difference 0
loaded; against st_reg_b1.bin.full.ipc: 0 of 1000 later rows differ, largest difference 0
build lab3
REFUSED at load: ValueError state file: spec "m": hoeffding_tree_regressor: it is damaged, since its trees have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.
build lab3
loaded; against st_reg_b3.bin.full.ipc: 0 of 1000 later rows differ, largest difference 0
loaded; against st_reg_b3.bin.full.ipc: 0 of 1000 later rows differ, largest difference 0
```

The same for the classifier state (`clf2`). The first line of each pair compares with the newest build's own uninterrupted run, the second with the saving build's:

```text
build lab3
loaded; against st_clf2_b3.bin.full.ipc: 0 of 4000 later rows differ, largest difference 0
loaded; against st_clf2_b1.bin.full.ipc: 12 of 4000 later rows differ, largest difference 0.282
build lab3
loaded; against st_clf2_b3.bin.full.ipc: 573 of 4000 later rows differ, largest difference 0.41
loaded; against st_clf2_b2.bin.full.ipc: 573 of 4000 later rows differ, largest difference 0.41
build lab3
loaded; against st_clf2_b3.bin.full.ipc: 0 of 4000 later rows differ, largest difference 0
loaded; against st_clf2_b3.bin.full.ipc: 0 of 4000 later rows differ, largest difference 0
```

### `lead_cmp.py`

For [KISH-04](#kish-04).

```python
"""Lead check of KISH-04: the uninterrupted outputs of the same default classifier on the same 6,000
unit-weight rows, as written by `lead_kish.py save <file> clf2` under each build, compared pair by pair.
Run as: python lead_cmp.py <a.full.ipc> <b.full.ipc>"""
import sys
import numpy as np, polars as pl
a, b = pl.read_ipc(sys.argv[1]), pl.read_ipc(sys.argv[2])
nd = 0; worst = 0.0
for c in a.columns:
    if c not in b.columns: continue
    x = a[c].cast(pl.Float64).fill_null(float("nan")).to_numpy(); z = b[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    bad = ~((x == z) | (np.isnan(x) & np.isnan(z)))
    nd = max(nd, int(bad.sum()))
    if bad.any(): worst = max(worst, float(np.nanmax(np.abs(np.where(bad, x - z, 0.0)))))
print(f"{sys.argv[1].split('.')[0]} against {sys.argv[2].split('.')[0]}: {nd} of {a.height} rows differ, largest difference {worst:.3g}")
```

```text
st_clf2_b1 against st_clf2_b2: 0 of 6000 rows differ, largest difference 0
st_clf2_b2 against st_clf2_b3: 66 of 6000 rows differ, largest difference 0.282
st_clf2_b1 against st_clf2_b3: 66 of 6000 rows differ, largest difference 0.282
```

### `lead_cap_order.py`

For the order of the checks in [CAP-01](#cap-01). Each message is cut at 150 characters by the script.

```python
"""Lead's check of CAP-01's order: is a cap above the run's total refused before or after the model is built?
Run as: python lead_cap_order.py small_cap   or   python lead_cap_order.py above_total
(prints what happened and the process's peak resident memory)"""
import resource, sys
import numpy as np, polars as pl
from rheon import polars as rp

F = ["x1", "x2"]
LIM = {"x1": [-5.0, 5.0], "x2": [-5.0, 5.0]}
case = sys.argv[1]
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
try:
    if case == "small_cap":      # the state does not fit its own cap: refused when the spec is read
        s = rp.spec.half_space_trees("m", features=F, n_trees=1, height=22, window_rows=250, limits=LIM, max_state_bytes=1 << 20)
        rp.ModelBank([s])
    elif case == "above_total":  # the cap is above the run's total: refused by the bank
        s = rp.spec.half_space_trees("m", features=F, n_trees=1, height=22, window_rows=250, limits=LIM, max_state_bytes=129 << 20)
        rp.ModelBank([s], max_total_bytes=float(64 << 20))
    out = "built"
except Exception as e:
    out = f"{type(e).__name__}: {str(e)[:150]}"
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"{case}: {out} | resident before {base:.0f} MiB, peak {peak:.0f} MiB")
```

Under the build at `2e11f39`:

```text
small_cap: ValueError: spec "m": state holds 134217737 bytes for 1 trees of height 22, past max_state_bytes of 1048576. Lower n_trees or height, or raise max_state_bytes. | resident before 70 MiB, peak 73 MiB
above_total: ValueError: bank: spec "m": max_state_bytes is 135266304 bytes a group, above max_total_bytes of 67108864: one group cannot hold more than every group together. R | resident before 70 MiB, peak 604 MiB
```

Under the build at `52bab89`:

```text
small_cap: ValueError: spec "m": height must be from 1 to 16, but it is 22. Set height to a positive integer in that range, such as the default 8. | resident before 70 MiB, peak 73 MiB
above_total: ValueError: spec "m": 2 problems.
- height must be from 1 to 16, but it is 22. Set height to a positive integer in that range, such as the default 8.
- max_state_ | resident before 70 MiB, peak 73 MiB
```
