# RULING: patch branch `rheon/fix/rheon-210-prerelease-blockers` (tip bfbe464c5, on rheon/main bfa5373ab)

Fable, 2026-12-04. Read-only: no build, no cargo, no test was run. Every claim below is from the code at
bfa5373ab (base) and bfbe464c5 (tip), read by `git show` / a scratch worktree (removed). Where I say a test
"passes" I mean "should, by reading"; the worker's quick run is the check.

## Summary

| commit | ruling |
|---|---|
| 951ada13d prior_from pre-pass, held-row guard, `is_broken` | **MERGE**, plus two tests and one timing |
| b7fb7918c embargo `max_held_rows`, decoupling, hints | **SPLIT**: merge the hint fixes (reworded); **REJECT** the decoupling and `max_held_rows` under `embargo` for now (one is against the state policy and needs the user's word, the other has a defect) |
| 13f12f699 part-cap floors in total terms | **MERGE WITH CHANGES** (four, listed) |
| 91d343bf8 rheon-bank pin 2.1.0 | **MERGE**, plus one line in `scripts/release_version.py` |
| bfbe464c5 `RHEON_210_FIX_REQUESTS.md` | **REJECT** from the tree; its open requests become PLAN tasks |

State (rule 5): nothing merged here changes a state layout, a saved byte, a spec's JSON form or `SCHEMA_VERSION`.
No fixture moves; schema 72's sets and the v71 loaders are untouched. (The rejected `embargo` + `drop_oldest`
half would have written a non-zero `labels_dropped` into states of specs without `label_clock`; it adds no field.)

One question for the user is at the end (the held-row row bound: before or after the release).

---

## 1. 951ada13d — MERGE

**Claims, checked.**

1. *The pre-pass skipped every `prior_from` spec.* True. Base `cap_prepass::runs` is
   `derived.prior_parent.is_none() && derived.compare.is_none()`, and TRACKER "CC-A2" names it as task 595. A
   `prior_from` child that passes a cap is refused in `process` after earlier layers learned, and `bank.rs` sets
   `self.broken`.
2. *The run path never checked the held rows.* True, and wider than the claim says. On base `held_rows_over` has one
   caller, `cap_prepass.rs:118`. So for any spec the pre-pass does not replay (a `prior_from` child, a `compare`
   spec) a `max_state_bytes` the caller set did not bound the held rows at all: no refusal anywhere. That is a state
   bound not held where the user set it.
3. *No `is_broken`.* True. `refuse_if_broken` was the only reader, and `rheon_bank::Bank` had none.

**The fix.** Correct by reading, and it is the design task 595 describes ("replay the layered run on copies").
The ancestors are replayed in `self.layers` order on copies, captured with the run's own `ParentCapture`,
scattered and gathered with the run's own `prior::scatter_parent_captures` / `gather_prior_rows` and the same
`layouts`, and the child's copy is handed `PriorRows::view(base + off)` exactly as `process` hands it. A spec that
is both child and parent is gathered before it is replayed. Session closes split the parent's copy as the run
splits it. The cost falls only on a chunk where a `prior_from` child `could_pass` (its ancestors are then replayed
once more). The replay does not reproduce the refit-reservation waves (`refit_release`), but neither does the base
pre-pass for any spec, so it is the same fidelity as what is released.

The `held_rows_over` guard in `process` is right: it is the backstop for `compare` specs and for any case the
pre-pass's `could_pass` estimate misses.

**This closes the `prior_from` half of task 595.** `compare` (seqtest) specs and `merge`'s monotone close remain.

**Changes required with the merge.**

- T1 (both sides of the threshold, self-locating). In `state_cap_contract.rs`, on the patch's three-spec chain:
  find by bisection the smallest child `max_state_bytes` at which the second chunk is taken. At that cap, run two
  banks, one with `set_window_prepass(false)`: outputs equal (`equals_missing`) and `save_bytes` equal, so the
  ancestors' replay on copies disturbs nothing and the priors the copy saw are the run's. At that cap minus 1: with
  the pre-pass, refused "learned none of it", not broken, bytes as before (the patch's test has this at a fixed
  4,096); without it, refused "after learning part of the chunk" and `is_broken()`.
- T2. One case where the parent closes on a session inside the chunk (`group_close` on session), child at risk,
  pre-pass on against off: same outputs and bytes.
- M1 (CLAUDE.md: a per-row path carries its measured cost). `held_row_bytes()` walks every held row and every
  `score_pred` record, and `process` now calls it after every run for a spec with a cap given that holds rows.
  Time one spec with `embargo`, `max_state_bytes` given and about 10^5 rows held in a group, before and after
  (ns a row, load logged). If it moves past noise, say so in the report; the cure is a running byte count
  (follow-up F1), not removing the guard. Specs with no cap given are untouched (`part_cap()` is `None` first).
- CHANGELOG `[2.1.0]`: the pre-pass now covers `prior_from`; the held rows are held to a given cap on the run
  path too; `Bank::is_broken` (both crates) under Added. PLAN 595: record the `prior_from` half done, the
  `compare` half and `merge`'s close open.
- Restyle the test comments to the repo's prose (no "Case 1:" lists) if `scripts/writing_checks.py` asks.

---

## 2. b7fb7918c — SPLIT

### 2a. The refusal hints — MERGE, reworded

Real on base (`bank/refusals.rs:87-98`, `bank/total.rs:180`):

- every held-row refusal says "Shorten the embargo, or give max_held_rows", whatever holds the rows: under
  `label_clock` alone there is no embargo; under `embargo` or a formula target the spec refuses `max_held_rows`
  (`spec/label_clock.rs:80-90`). A remedy the library then refuses.
- `label_clock = {l:?}` prints `One("avail")`.
- the default notice in `total.rs` says "or shorten the embargo" for a `label_clock` or formula spec.

Take the patch's per-mode match in `refusals.rs` and the per-mode remedy in `total.rs`, with these words, each
true on the tree as merged (where `max_held_rows` stays `label_clock`'s, see 2b):

| what holds the rows | refusal's remedy (then `, or raise max_state_bytes` as now) | notice's remedy |
|---|---|---|
| `embargo`, no formula target | Shorten the embargo | Give max_state_bytes to choose the cap, or shorten the embargo |
| `embargo` and a formula target | Shorten the embargo or the formula targets' look-ahead | ... or shorten the embargo or the look-ahead |
| `label_clock` | Give label times nearer their rows, or give max_held_rows with held_overflow="drop_oldest", which drops the row that arrived first | ... or give label times nearer their rows |
| a formula target alone | Shorten the formula targets' look-ahead | ... or shorten the look-ahead |

Under `label_clock` plain `max_held_rows` is not a remedy for a byte refusal (it refuses sooner, by rows); with
`drop_oldest` it is. Print the label column with `l.column()` for `One`, and every column for `PerTarget`
(`column()` returns only the first).

Do **not** take: `holds_rows_under_state_cap` (diagnostics.rs, state_cap.rs, total.rs's condition), the
`label_clock.rs` change, the `bank.rs` `check_labels` condition, `stream.rs`, `stream/label_delay.rs`.

Tests: from the patch's `embargo_accepts_max_held_rows_...`, keep parts 3 and the last two of part 4 (the
`label_clock` column prints clean; a formula refusal and an `embargo` + formula refusal never name
`max_held_rows`), and add: for each of the four modes, the refusal's text names no parameter the same spec
refuses (build the spec with the named parameter added and require `check()` to pass), and an `embargo` refusal
does not contain `max_held_rows`.

### 2b. `max_held_rows` under `embargo` — REJECT for this merge (defect), keep as a task

X3-9 and P4a-8 both ask for it ("`max_held_rows` stays as its row form and is accepted under `embargo`"), so the
direction is right. The implementation is not ready:

- **`held_overflow = "drop_oldest"` under `embargo` loses the dropped row's clock and its break.** Under
  `embargo` a released row replays its own `d_clock` (`label_delay.rs`, the `replay` template), and
  `Persisted::pending_clock` is `+= d_clock` when a row is buffered and `-= d_clock` when it is replayed
  (`stream.rs` near 5484). A row popped by the patch's `pending.pop_front()` is never replayed, so (i) the models
  never decay over its step, (ii) `pending_clock` keeps its step for good, and every later scored row is read
  over `score_d = (held + d_clock).min(cap)` with `held` too long by the sum of every dropped step, growing with
  each drop, (iii) its `session_changed` / `blend` / `capped` events, which "wait in the buffer with the row that
  raised them", go with it, so a lag ring is not cleared across that break. `label_clock` does not have this
  problem because its release recomputes the step from stamps (`release_labels`). The right rule is the skipped
  row's: the dropped row's step and events pass to the row that is now first. Nothing in the patch does that.
- **The patch's test cannot see it.** `embargo = 20`, `max_held_rows = 5`, one row a clock unit: the front row is
  never more than 5 old, so no row ever matures, the model learns nothing, and "bit-identical across chunking"
  compares two streams of nulls. Under a fixed delay and a steady rate above the bound, `drop_oldest` starves the
  fit for good; that has to be said in the docs or a different eviction chosen.
- **`"refuse"` under `embargo` is a second hand-written copy of the release rule** (`check_labels`' new branch
  re-derives resets, session closes, stale and weightless rows and `Embargo::passed`). If it ever under-counts,
  the run pops the front with no `places` entry (`debug_assert!` only), and `score_pred` goes out of step with
  `pending`. The copy replay in `cap_prepass` already runs the real rule on a copy row by row; a row bound should
  be checked there (`copy.persisted.pending.len() > max`), one mechanism, not two.
- No Python docstring, `docs/how-to/bound-memory.md:259` ("caps the rows `label_clock` holds"),
  `learn-targets-known-late.md` or CHANGELOG change comes with it.

### 2c. Decoupling the held rows from `max_state_bytes` — REJECT as written (policy; the user's word needed)

The problem behind it is real: `part_cap()` splits what the settings leave evenly over the shares, so beside one
model instance the held rows get half, and a held queue above 32 MiB cannot run under any legal
`max_state_bytes`; leaving the key out puts the model back at its 256 KiB default. So a model that needs more than
its default beside a queue above half the ceiling cannot be configured on bfa5373ab. (The document's "leaving the
model uncapped" is wrong: without the key each part keeps its default.)

The patch's answer undoes X3-2 for that part, and the policy forbids it:

- X3 rule 2: `max_state_bytes` is "what one group may hold in all its instances and consumers together", "and no
  third" number. This release's CHANGELOG says it in so many words ("A group's `max_state_bytes` is the group's
  in all ... shared by the model instances ... and the held rows"). With the patch a group holds
  `max_state_bytes + max_held_rows x row bytes`, nothing checks the second term at the call, and at the default
  total (which only notices in 2.1.0) nothing refuses it at all: the key the user set no longer bounds the group
  in exactly the configuration where they asked for bounds.
- CLAUDE.md, "State stays bounded": growth above the current caps "is raised with the user before it lands".
- It is a one-way door. A minor release may loosen a cap, never tighten one. Shipping "held rows outside the
  group's cap" cannot be taken back before 3.0; shipping the single account and later apportioning it better
  only loosens.
- It also changes `label_clock` + `max_held_rows` + `max_state_bytes` (both bounds apply on base) and adds a
  refusal of the pair on models with no other reader of the cap.

**The principled form** (task H below): a row bound makes the held queue settings-sized, X3 rule 1's class S ("a
buffer of n rows"). Class S parts are counted inside the group's cap, by `settings_parts()`, not split evenly and
not exempted. So with `max_held_rows = N` the queue enters `settings_parts()` at `N x` (a spec-level upper bound
of one held row's bytes), is refused at the call with its bytes when the parts do not fit, and the model keeps
`cap - that`, not `cap / 2`. `max_state_bytes` stays the group's in all, the ceiling still holds for the sum, and
the field case (a 55 MiB queue beside a tree) fits under 64 MiB with the tree at 8 to 9 MiB. P4a-8's sentence,
"`max_held_rows` stays as the row form of it", is this reading: the row form of the byte cap, not a way round it.
The cost is a row-bytes bound that must be an upper bound and near exact (the record `pack_score_pred` writes has
six optional parts), which is why it is a task with its own tests and not an edit to this merge.

**Task H (new PLAN task; design):** `max_held_rows` under `embargo`, inside the group's cap.
(1) `Spec::held_row_bytes_bound()`: an upper bound of one held row from the spec alone, held by a sweep test
against `Stream::held_row_bytes() / rows` over the diagnostics that pack the record. (2) `settings_parts()` gains
`("max_held_rows", N x bound)` for `embargo` and `label_clock` alike; `shared_parts()` drops the held-rows share
when it is given. (3) `"refuse"` is checked on the `cap_prepass` copy, not by a second simulation. (4)
`"drop_oldest"` under `embargo` passes the dropped row's step and break events to the new first row, tested
against the same stream with those rows skipped (the fitted state must match), on a burst that later matures, not
a starved queue; the starvation under a steady overload is documented. (5) Docs, docstrings, CHANGELOG. The even
split itself (formula targets, half-life grids, rings) is X3-2's "the D parts admit against what is left, through
one per-group counter", a larger change; note it under the same task as its second part.

---

## 3. 13f12f699 — MERGE WITH CHANGES

**Claim, checked.** True, and worse on one path than the document says. Every model's configuration is built with
`spec.model_state_cap()`, the share (36 call sites), and the model's own refusal calls it `max_state_bytes`. Base
adds the share's words only in `stream/build.rs` (`build_models_for`); `Spec::validate` -> `validate_model` adds
nothing, so `spec.check()` says "past max_state_bytes (13107)" to a caller who wrote 26214, and "Raise
max_state_bytes to at least 19395", which fails again when followed. A message that misstates the caller's own
setting and a remedy that does not work are defects of X3-2 as released in this candidate; fix before the release.

**The fix.** `total_cap_for_part(need) = need x shares + settings` is the exact inverse of `part_cap()`'s floor
division (at that total the share is `need`; at one less it is `need - 1`), so the scaled floor is the true least
total. The `CapFound::AtLoad` change computes it from numbers and is right for each owner (the load already
multiplies a ring's or a slot's bytes up to its share). The model-side change rewrites message text: it finds
three phrasings by string search and scales the number that follows. That is the weak part: it is correct for
what it matches and silent for what it does not.

**Changes required.**

- C1 (a gap that exists today). `holt` says "Set max_state_bytes to {bytes} or more"
  (`rheon-core/src/holt/ets.rs:273`) and reads the share (`stream/build.rs:683`); none of the three prefixes
  matches, so under a shared cap its number is still the share's. Reword it to the common phrase ("Raise
  max_state_bytes to at least {bytes}") rather than add a fourth prefix.
- C2 (hold the rewriter by a contract, so its reach cannot lapse). A sweep in `state_cap_contract.rs` over the
  file's `KINDS` table: for every kind whose `model_state_cap()` is `Some`, a spec with two shares (two
  half-lives where the kind takes a grid, else `emit_conformal_p` or an `embargo`, whichever it accepts) and a
  cap small enough to be refused. Require of the refusal: (a) outside the share's words it never names the share
  as `max_state_bytes` (no `max_state_bytes of {part}`, `max_state_bytes ({part})`, `max_state_bytes {part}`);
  (b) every number that follows `max_state_bytes to`, `max_state_bytes to at least` or `max_state_bytes of at
  least` is a total: following it clears that problem (iterate at most a few times, each number larger than the
  last, to acceptance or to a refusal that says the layout is above the ceiling); (c) one below the last number
  is refused. Fix what it finds. The patch's five hand cases stay as they are.
- C3 (digit boundary). `rewrite_part_cap_refusal` replaces `max_state_bytes of {part}` by plain `str::replace`:
  with a share of 13 it would also rewrite the head of `max_state_bytes of 131072`. Replace only where the next
  character is not a digit. Unit-test it with a share that is a prefix of another number in the line.
- C4 (never prescribe a value above the ceiling). The patch adds numbers to `isotonic`'s and `gmm`'s messages and
  to both `emit_conformal_p` messages. Unshared, nothing rewrites them, so a need above 64 MiB reads "raise
  max_state_bytes to at least 96000000", an illegal value, and conformal's reads "to at least {bytes} (at most
  64 MiB)", which contradicts itself. Give the number only when it is at most `STATE_BYTES_CEILING`; above it,
  leave the raise out of the remedy. Test both sides, unshared, for `isotonic`, `gmm` and `emit_conformal_p`.
- C5 (words). `AtLoad` above the ceiling says "Loading this shared layout would need ..." also when nothing is
  shared, and names no way on. Say "shared" only where `cap_share_words()` is `Some`, and end with the fact: no
  `max_state_bytes` within the limit holds this state. Run `scripts/writing_checks.py` over the new messages
  (the ratchet counts per file).

Expect a cherry-pick conflict in `tests/state_cap_contract.rs` only (the commit's test is appended after commit
2's tests, which are not taken): keep the added function.

CHANGELOG `[2.1.0]`: one line under the X3-2 entry's wording ("a refusal under a shared cap names the share as a
share and the total that passes").

Follow-up F2 (after the release): one writer for the cap's words in `rheon-core` (a helper every kind's refusal
calls for "past the cap" and "raise to at least"), so the spec layer scales a number it is handed, not one it
finds in text. With C2 in place the text form is safe to ship.

---

## 4. 91d343bf8 — MERGE

True: root `Cargo.toml:24` pins `rheon-bank` at `"2.0.0"` beside `"2.1.0"` for the workspace, `rheon-core` and
`rheon-polars`. Harmless to a build (`^2.0.0` admits 2.1.0; the only user is `rheon-bench`, which ships in
nothing) but wrong for a crate first released at 2.1.0. I checked every manifest: all six crates take
`version.workspace = true`, `pyproject.toml` is 2.1.0, and `Cargo.lock` already lists all six at 2.1.0. A path
dependency's requirement is not written to the lockfile, so the lock does not change and `--locked` holds.

Add the cause's fix: `scripts/release_version.py::versions()` reads the `rheon-core` and `rheon-polars` pins and
not `rheon-bank`'s, which is how this got through `test_the_repository_agrees_with_itself`. Add
`"Cargo.toml rheon-bank pin": deps.get("rheon-bank", {}).get("version")`. Then
`uv run pytest tests/test_release_workflow.py` and `uv run python scripts/release_version.py`.

---

## 5. bfbe464c5 `RHEON_210_FIX_REQUESTS.md` — REJECT from the tree

It is not a reader-facing guide, so the no-plan-reference rule is not what excludes it. It is a task list and a
field record in the repository root: PLAN is the task list (CLAUDE.md), section 1 describes this branch as merged
whole (it will not be), and it names another project's deployment and data. A copy is at
`.claude/coord/584/patch-evidence/RHEON_210_FIX_REQUESTS.md`. Its open requests go into `docs/PLAN.md` as tasks
(the coordinator writes them); if the user wants the field figures kept in the repository, the place is one file
under `docs/records/`, filed in `docs/README.md`'s records table, without section 1.

### The "open upstream requests": does any block 2.1.0?

**None is a defect the release must not ship with.** None is a wrong number, a crash, an unbounded state or a
state that fails to continue, and none is a regression from 2.0.0. Checked against the code:

| request | what it is | when |
|---|---|---|
| 2.1 `standardize` on a near-constant feature | 2.0.0's rule, kept on purpose (`ewcov.rs` `variance_is_usable`: "genuinely constant ... gives exactly zero"; the fixed threshold was removed because it dropped real features). The document's `z ~ 1e15` needs a jump after the constant run; the jitter rows themselves standardize to O(1). A principled guard exists (a spread below the resolution of the feature's own values is not a spread); a clip or a warm-up count is a row-count fix and is out by rule | task, after the release |
| 2.2 `conformal_rate` default 0.05 under a delay | 2.0.0's default, unchanged (`conformal_rate_or_default` is the same at v2.0.0). A default change needs a Moves line; a `check()` finding does not and is cheap | task; the `check()` finding first |
| 2.3 `quantile` refit cap counted in `solve_failures` | 2.0.0 behaviour and a stated contract (`quantile_refit.rs`, "A refit that took every pass is counted"). The two convergence points (stop test on the undamped step; the band recomputed each pass) are worth a review with an oracle | task, with the M9/M10 follow-ups |
| 2.4 `isotonic` distinct `x` | new kind; ruled in X3-7: its distinct values keep the refusal, resumable by P5-1. Binning is a feature. Check that `rp.spec.isotonic`'s docstring says at the top that continuous `x` needs a window or rounding | task; docstring check now if cheap |
| 2.5 Hoeffding trees under weights, and decay | design (river's trees read weights as frequencies too) | task |
| 2.6 `expectile` / `glm` `solve_every`, `standardize` | feature and speed; glm's rank-one update is already queued after the release | task (with that one) |
| 2.7 classifier's adaptive leaf on sparse, unbalanced data | model quality of a new kind; needs river's behaviour as the oracle first | task |
| 2.8 `Bank::drain_to(clock)` | a real gap in the API (a checkpoint carries rows whose wait has run out; a sentinel row is the only way to release them) | task |
| 2.9 `dist_fit` on lattice data, positive families | feature | task |
| 2.10 transforms in `rheon-bank`; caps beside formula targets and grids | feature; the cap half is task H's second part | task |

---

## Merge instructions (Opus worker)

Base: the release head the coordinator names (bfa5373ab, or `rel-garchx`, which carries one unpushed workflow
commit). One branch, commits in this order, each with its PLAN number in the message.

1. `git cherry-pick 951ada13d` (expected clean). Add T1, T2; do M1.
2. Commit 2, by hand: apply only the `bank/refusals.rs` hint hunk and `bank/total.rs`'s remedy strings from
   `git show b7fb7918c`, with the words of the table in 2a and without `holds_rows_under_state_cap`. Tests as in
   2a. Take nothing else from b7fb7918c.
3. `git cherry-pick 13f12f699`; resolve the one test-file conflict by keeping the added test. Then C1 to C5.
4. `git cherry-pick 91d343bf8`; add the `rheon-bank` pin to `release_version.py::versions()`.
5. Do not pick bfbe464c5.
6. CHANGELOG `[2.1.0]` lines as named under each commit. `docs/PLAN.md`: 595 updated (the `prior_from` half
   done); new tasks: H (above), F1 (`held_row_bytes` as a running count; and make `held_row_bound` a true upper
   bound, see below), F2 (one writer for the cap's words), and one task per row of the table in 5.
7. Run: `cargo fmt`; clippy with `--all-targets` on CI's toolchain; `scripts/writing_checks.py`;
   `cargo test -p rheon-polars --test state_cap_contract --test label_clock`; `cargo test -p rheon-bank --test
   parity`; `uv run pytest tests/test_release_workflow.py tests/test_label_clock.py`; the CHANGELOG tests; then
   `scripts/quick.sh` and `scripts/quick.sh --extended`. No full gate: that is the coordinator's, on the sha
   pushed. No budget is expected to move (no budget case gives `max_state_bytes` beside an `embargo`); if M1
   shows a cost, report it, do not raise a budget.

Report back: T1's located cap and both sides' results, M1's two timings with the load, C2's list of kinds and
anything it found beyond `holt`, and any message the writing checks made you reword.

## Findings of my own, beside the patches (not for this merge)

- F1a. `Stream::held_row_bound` reads the record length from `score_pred`'s front and, when the queue is empty,
  assumes `models x m` doubles a row. A record packed with conformal radii, p-value spreads, row inflation or
  ungated predictions is longer, and a ridge grid has more slots, so on a chunk that starts with nothing held the
  estimate can be low and `held_rows_could_pass` can skip the copy for a chunk that does pass the cap. On base
  that overrun was silent; with commit 1's guard it is refused on the run path (bank broken). Medium confidence,
  from reading; a narrow band of caps. Task H's `held_row_bytes_bound()` is the same function and fixes it.
- F1b. `held_row_bytes()` is O(rows held) and is called several times a chunk a group once a cap is given (twice
  before the pre-pass, after every row on the copy near the cap, now after every run). A running count kept with
  `pending` makes the accountant O(1).

## For the user (one question)

On 2.1.0 as merged, a group whose model needs more than its default cap and whose held queue is above half of
`max_state_bytes`' ceiling cannot be configured (the other project's bus stream at `embargo = "40m"` is that
case). The patch's way out, taking the held rows out of the group's cap when `max_held_rows` is given, is against
X3-2 and the state rule and cannot be taken back in a minor, so it is not merged. Task H gives the same relief
inside the group's cap. **Does the release wait for task H, or does H ship in 2.1.1?** Nothing else in the branch
needs the user.
