# REVIEW P5: the bank, its persistence and its public interfaces

Scope read at 3d174eac1 (`git diff v2.0.0 3d174eac1`): `rheon-polars/src/{bank.rs, bank/*, checkpoint.rs,
envelope.rs, checksum.rs, atomic.rs, arrow.rs, runner.rs}`, the whole of `crates/rheon-bank`, `crates/rheon-py/src/{lib.rs,
class_metrics.rs, gramfit.rs}` and `build.rs`, `crates/rheon-cli/src/main.rs`, with the Python doors they sit behind
(`rheon.spec.to_json`, `rp.stream.save_checkpoint` / `load_checkpoint`, `ModelBank.save`) and `docs/STATE-WORKFLOW.md`'s
checkpoint table. Evidence: `.claude/coord/584/P5-evidence/` (three scripts and their outputs). Nothing was built or run
through cargo.

## Verdict

The file format work is sound and closely tested: the checksum is checked before a byte is decoded, the envelope names
every kind, a checkpoint refuses a stage that is not a sealed state, every schema from 61 to 71 has a kept fixture set, and
the Rust crate reaches the bank through the same frame adapter as Python, so its bit-for-bit claim holds by construction.
The weak part is what happens around the format. A state cap (`max_state_bytes`, on by default at 256 KB for about
eighteen model kinds) that is passed mid-chunk breaks the bank for good, and because the cap is compared as part of the
spec at load, the saved state cannot be resumed under a larger one: the stated remedy is a refit from the start of the
input, the same failure the window ring had before its pre-pass (P5-1). The durable checkpoint returns an error after it
has already replaced the file, with every document saying the old file is left (P5-2). The raw Arrow interface, public
from this release, skips the clock checks the frame path makes, so a plain-number half-life on a nanosecond clock is
silently read in seconds (P5-3). The bank's own data-sized parts (groups, the closed queue, notices) have no cap and the
bank-wide total the user decided on is not built (P5-4). M1's pointer is settled: a loaded kalman's smoother and
covariance form are not held to the spec, and one of the mismatches panics (P5-6).

Counts: BUG 4, PRINCIPLE 9, TEST 2, DOC 2, USER 0.

## Findings

### P5-1 PRINCIPLE (high): a state cap passed mid-chunk breaks the bank for good, and the cap cannot be raised on a saved state

`bank.rs:1446-1451` (`stream.state_over_cap()` -> `over_state_cap`), `bank.rs:4168-4178` (`self.broken = Some(..)`),
`bank/refusals.rs:29-216`, the load's spec comparison `bank.rs:4910-4937`; docs `bank.rs:3388-3395`,
`rheon-bank/src/bank.rs:184-188`, `python/rheon/polars/_bank.py:905-913`.

What is wrong. Task 537's caps are checked as the rows are learned. When a row would take a state past its cap the bank
has learned part of the chunk, marks itself `broken`, and refuses every later `fit_predict`, `predict` and save. The
refusal covers hawkes, expectile, realized, power_variation, ewm_moments, corrchange, garch and dcc starts, the glm,
expectile, huber and quantile refit spans, ddsketch, isotonic, krls, audit's distinct sketch, dependence, the calibration
clock and the conformal p ring (`refusals.rs:66-205`), at "the default max_state_bytes of {cap}, which a spec gets when
it sets none". Its own text gives the remedy: "then build the bank again and fit it from the start of its input". That
is the only remedy, because `max_state_bytes` is a spec field and `Bank::load_bytes` compares the caller's specs with the
file's (`unsharded` at `bank.rs:4910` sets aside only `shards`, `gram_threads` and bocpd's default `hazard_rows`): the
last saved state is refused under a spec with a larger cap or a shorter window.

Failure scenario. A live bank, `hawkes` with `window_size = "1h"` and no `max_state_bytes`, saved after every chunk for
three months. One busy hour puts more events in the window than 256 KB holds. The chunk is refused part learned; the
bank is broken; `ModelBank.load(state, specs=[... max_state_bytes=2**20 ...])` answers "its specs do not match the
bank's specs"; loading with the old specs reaches the same row and breaks again. The input of three months ago is not
kept. The model cannot be continued at all.

First principles. (a) A memory cap is a setting of the process, not a property of the fit: a state that fits under the
smaller cap is a valid state under a larger one, exactly as a state fitted on four shards is valid on eight, which is why
`shards` and `gram_threads` are already left out of the comparison ("a setting, not state", `bank.rs:4900-4906`). (b) The
project already met this failure once and fixed it by principle: "the ring used to find the overrun with the chunk half
learned, and the bank then refused every call after it" (`stream.rs:2601-2603`), which the window pre-pass ended by
replaying the chunk's clock schedule before any row is learned. Most of the new caps bound a count that the chunk's
columns alone decide (rows or events inside a span of the clock, at a weight above 0), so the same replay sees them.

Fix. Leave `max_state_bytes` (spec and model level), `window_budget`'s size and `refit_budget` out of the load's
comparison and check each restored state against the caller's cap at load (hmm's load already refuses past its cap); add
the caps the clock decides to the pre-pass so the chunk is refused whole with the bank as it was, leaving the mid-chunk
refusal for what only the values decide (ddsketch buckets, isotonic's distinct values, a refit's timing); and say the
exception in the three docstrings, which today name only the window budget. This reverses the 2026-09-15 choice recorded
at `refusals.rs:283-285` ("the setting is the spec's, which a load compares, so the way out is a new bank fitted from the
start") and belongs with CC4 (one resolver for `max_state_bytes`) and X3.

### P5-2 BUG (medium): `save_checkpoint` returns an error after it has replaced the checkpoint

`atomic.rs:190-198` (`commit_durable`: `self.commit()?; sync_dir(&dir)`), `atomic.rs:203-205`, `checkpoint.rs:235-238`
and `:261`; docs `python/rheon/polars/stream.py:2673`, `docs/STATE-WORKFLOW.md:218`, `rheon-py/src/lib.rs:2134-2138`.

What is wrong. The directory is opened and synced after the rename. If that open or sync fails, the call returns `Err`
although the destination already holds the new checkpoint. The Rust doc says "or the filesystem's own error, the old
file left as it was", the Python docstring "OSError: The file cannot be written; the file at `path` is left as it was",
and the guide "a failed save leaves the old checkpoint as it was". The binding's own comment names a case: "a system
call's own EINVAL (a filesystem that cannot sync a directory)".

Failure scenario, run (`P5-evidence/dir_sync_after_rename.py`, the same system calls in the same order): a directory of
mode 0300 (write and search, no read). The temporary is created, written, synced and renamed; `open(dir, O_RDONLY)`
fails with EACCES; the destination reads `NEW`. A stream processor that follows the docstring ("Commit the offsets after
it returns") treats the save as failed and does not commit. After a restart it loads the new checkpoint with the old
offsets and feeds the rows between again: refused as a clock going back, or, at a tied clock, learned twice. On a
filesystem whose directories cannot be synced the call fails on every save while replacing the file every time.

First principles. Once the rename has happened the save has happened; the only open question is durability, and the
caller must be told which of the two it is. What can fail without touching the file should fail before the rename.

Fix. Open the directory before the rename and keep the handle, so a directory that cannot be opened is refused with the
old file in place; after the rename, treat "this filesystem cannot sync a directory" (EINVAL, ENOTSUP) as Windows is
treated, a success with the documented weaker guarantee, and return any other sync error with a message that says the
new checkpoint is in place and not known to be on the disk. Correct the three documents. Tests: a 0300 directory (Unix)
leaves the old file and an error; a stubbed sync failure reports the replaced file.

### P5-3 BUG (medium): the public raw-Arrow interface accepts a clock whose kind contradicts the spec's clock parameters

`rheon-bank/src/arrow.rs:61-102` and `:170-190` (`ArrowChunk::new`, `fit_predict_arrow_with`), `rheon-polars/src/arrow.rs:1344`
and `:1505-1662` (`check_clocks`, called only from `chunk_from_frame_rows`), `bank.rs:3532-3573` (`clock_forms`),
`stream/clock_dtype.rs:104-110` (`conflicts`: integer width and integer against float only).

What is wrong. The frame path refuses a temporal clock under plain-number clock parameters ("A number has no unit, so
the unit the column is stored in ... would silently become its unit"), a number clock under durations, a `label_clock`
of the other kind, and a `gap_cap` finer than the clock's step. All four live in the frame adapter. A chunk built with
`rheon_bank::arrow::ArrowChunk::new`, supported and documented from this release, never passes through it, and the
bank's own check compares only integer widths.

Failure scenario. `{"model": {"type": "ewridge"}, "clock": "t", "half_life": 20.0}` fed
`ArrowCol::Nanos` timestamps through `fit_predict_arrow`: accepted, and the half-life is 20 seconds, because a
nanosecond clock's steps are turned into seconds (`rheon-core/src/clock.rs:880-882`). The same spec and column as a
`Batch` (`Column::datetime`) or a Polars frame is refused. The other way round, `"half_life": "10m"` with an
`ArrowCol::F64` clock runs with a half-life of 600 of whatever the numbers are. A bank that kept a float clock and is
then fed `ArrowCol::Nanos` is not refused either. The module doc says of a raw chunk only that "each clock is the type
its form is"; nothing says the checks are skipped. `thresholds.rs` tests the raw path with duration parameters only.

First principles. Whether a spec's clock parameters are durations or numbers (`Spec::clock_scale`) and whether the chunk
holds the clock as nanoseconds or as a number are both known to the bank; the rule relating them is the bank's, not the
adapter's. Only what needs the Polars dtype (a time of day, a wide integer, the unit's tick against `gap_cap`) belongs
to the adapter.

Fix. Move the scale-against-form refusal (and the `label_clock` one) into `Bank::clock_forms`, so every chunk meets it,
with the frame adapter keeping the dtype-only checks and its wording; test both sides on the raw path in
`rheon-bank/tests/thresholds.rs` (number parameters with `Nanos`, durations with `F64` and `I64`, a kept float clock then
`Nanos`).

### P5-4 PRINCIPLE (medium, lens 537): the bank's own data-sized state has no cap, and the bank-wide total is not built

`bank.rs:2188-2296` (`states`, `closed`, `notices`, `pca_prev`, `resolvers`), `bank.rs:4523-4553` (`queue_closed`),
`bank.rs:4263-4287` (the step-back notice), `runner.rs:998` (`discard_closed`).

What is wrong. PLAN 537 carries the user's 2026-11-21 decision: "Bank wide cap with an option for inf", a total over all
groups, warned at half and refused at the cap naming the largest groups and specs. Nothing of the kind exists in
`rheon-polars`, `rheon-py` or the Python package (searched). Named parts and what bounds each today: the groups, one
stream of up to `max_state_bytes` a key, by the caller's `drop_groups` alone; the closed queue, one `ClosedRow` with its
Gram a closed group, by the caller's drain alone, and written into every state file meanwhile; the notices, by the
caller's `take_notices` alone; the PCA signs, one a (group, instance) under a session close, by `drop_groups`.

Failure scenarios. (1) The command line with `group_close`, `save_state` and no `closed_groups` file: `discard_closed`
is false, so every row closed in every run stays in the bank and in the state the next run loads; the state file grows
with the stream for ever (the diff fixed only the case with no `save_state`). (2) A Rust program on `rheon-bank` that
never calls `take_notices`: under `on_step_back = "skip"` each chunk with a skipped row pushes one more sentence
(`bank.rs:4263-4287`), unbounded. (3) Any key column with a growing set of values: the bank grows by a stream a key with
no warning and no refusal.

First principles. 537's own rule: every part whose size the data decides is named, bounded by a stated cap, warned at
half and refused at it. The bank is the one place that sees the total.

Fix. Build the decided total (settable, `inf` allowed) over streams, queue and held rows, checked as a group is added and
as states report growth; give the closed queue and the notices caps of their own (the queue refuses or, where no reader
is configured, says once that rows are being kept for nobody; the notices fold repeats into a count). For X3 to place.

### P5-5 PRINCIPLE (medium): the Rust crate cannot read or write a checkpoint, nor save a state to a path atomically

`rheon-bank/src/bank.rs:112-142` (`load_bytes`, `save_bytes` only), `rheon-bank/src/lib.rs:1-11`,
`rheon-polars/src/bank.rs:4789-4794`.

What is wrong. The crate "load[s] ... the state files the Python package writes", and the guide's recommended file for a
run of chained stages is the checkpoint. `rheon-bank` exposes neither `save_checkpoint` / `load_checkpoint` nor
`Bank::save(path)` / `load(path)`; both live in `rheon-polars`, which the crate docs call internal.

Failure scenario. A Rust runner takes over a Python job that checkpoints `{"windows": ..., "bank": bank}`.
`Bank::load_bytes(checkpoint_bytes, None)` returns `ErrorKind::State` with "Read its stages with
rheon.polars.stream.load_checkpoint and load the bank's stage", a Python call the Rust program does not have. Going the
other way it has only `save_bytes`, so the atomic replace, the permission handling and the durable commit that the
Python and command-line saves get are the caller's to write again with `fs::write`, which `atomic.rs:3-9` describes as
the way to lose the previous state.

First principles. A supported surface for "a live runner" must carry the two things a live runner does with a state:
write it so that a crash leaves the old or the new, and read what the other surface wrote.

Fix. Add `Bank::save(path)`, `Bank::load(path, expected)` and a `rheon_bank::checkpoint` module (`bytes`, `save`, `load`
returning name, kind and bytes), thin over the existing functions with `Error` kinds; word the checkpoint refusal for
both surfaces; one parity test that a Python checkpoint's bank stage continues in Rust.

### P5-6 BUG (low; settles M1's pointer): a loaded kalman's smoother and covariance form are not held to the spec

`stream.rs:1817-1880` (`restore_owned_for`: the restored model replaces the fresh one after a check of widths, outputs
and the emit flags), `rheon-core/src/kalman.rs:1195-1202` and `kalman/smooth.rs:570-594` (`Smoother::is_valid`: its own
shapes and `lag >= 1`), `stream.rs:5727-5764` (`write_smoothed`), `kalman/smooth.rs:612-615`.

Answer to the pointer: no. `Kalman`'s restore keeps the file's `smoother` (present or not, its `lag`, its `se`) and the
file's `form`; the stream sizes its smoothed outputs from the spec (`smooth_lag`, `emit_smoothed_se`) and never compares
the two. Presence, lag, `se` and form all pass the stream's shape check, since none changes `n_features`, `n_targets` or
`n_outputs`.

What each mismatch does. Spec `emit_smoothed_se = true`, file `se = false`: the smoother leaves `out.var` empty
(`smooth.rs:612-615`), `merge(&mut o[at], &buf.var, true)` builds a list of length 0 and indexes `list[j*k..(j+1)*k]`:
a panic on the first row that completes a lag. Spec lag 5, file lag 50: runs at 50, each `smoothed_*` value describes a
row 50 observations back under a spec that says 5, and the rings hold ten times what `Spec::smoother_bytes` counted
against the cap. Spec with a smoother, file without: `smoothed_into` is false, the fields are null for ever, no word
said. Spec `square_root`, file `covariance`: runs in the file's form.

How it is reached. Only by a file that says two things: the specs and the states of one file agree unless it was edited
and sealed again, or written by a build whose spec-to-model mapping differed. The smoother arrived at schema 72, which
is sealed, so chance damage does not reach it. That is the same class as the two guards already at this spot (a Huber
state's `emit_scale`, a kalman's `emit_loglik` and `emit_mahal`, "panicked at the first row", review P7), which is why
it is a BUG and not a note.

Fix. In the kalman arm of `scale_differs` add `a.smooth_lag() != b.smooth_lag() || a.smooth_se() != b.smooth_se() ||
a.covariance_form() != b.covariance_form()` (all three accessors exist), refused as the others are, "its saved model
does not have this spec's shape". Test: a bank file with each field changed and `reseal`ed is refused. The same rule
for hmm's lag (its presence is caught through `n_outputs`, its length is not) can ride with it.

### P5-7 DOC (medium): `save_checkpoint`'s docstring promises power-loss durability on every OS

`python/rheon/polars/stream.py:2642-2645` against `checkpoint.rs:29-34`, `atomic.rs:186-189` and
`docs/STATE-WORKFLOW.md:217`.

The API reference says "Once the call returns, the new one survives a power loss. Commit the offsets after it returns."
The module doc and the guide both say that Windows, a deployment platform, has no directory sync, so a power loss before
NTFS writes its log brings the old checkpoint back. A Windows user who follows the docstring commits offsets that the
checkpoint may not match after a power loss, and the rows between are never learned. Fix: carry the guide's sentence
into the docstring. A better answer to look at on the VM: Windows' `MoveFileExW` takes `MOVEFILE_WRITE_THROUGH`, which
Microsoft documents as not returning until the move is on the disk; if that holds for a rename within a volume it gives
the same guarantee as the directory sync, behind `cfg(windows)` with today's rename as the fallback.

### P5-8 PRINCIPLE (low-medium): a temporary left by a killed save is never reused or removed, and a fixed pid runs out of names

`atomic.rs:86` (`TEMP_TRIES = 1024`), `:131-152` (`create`, `O_EXCL`), `:44-51` (the sequence starts at 0 in each
process).

What changed. 2.0.0 made the temporary with `File::create`, so a process restarted under the same pid wrote over the
stale `.name.tmpPID-0`. The `O_EXCL` change (review IO-2) passes over a taken name instead, and nothing removes one.

Failure scenario, simulated (`P5-evidence/stale_temp.py`): a container whose process is always pid 1, killed during a
save (the save is the memory peak, so an out-of-memory kill lands there). Each such restart leaves one more temporary
the size of the state; after 1,025 of them every save fails with `AlreadyExists`, which Python raises as
`FileExistsError` from `bank.save(path)`, until someone clears the folder.

First principles. A name built from this process's pid and a sequence number that this process has not yet handed out
cannot belong to a live writer: it is a dead process's, or planted. Removing a name never follows a link, so removing it
is safe in both cases, and creating it new afterwards keeps IO-2's guarantee.

Fix. On `AlreadyExists`, `remove_file` the name and try the same name once more with `create_new`, falling to the next
sequence number only if that fails; `TEMP_TRIES` then bounds real contention only. Test: a planted link and a stale file
at the first name are both replaced, and no temporary is left.

### P5-9 PRINCIPLE (low): the command line writes zoned instants in UTC for a reason that no longer holds

`runner.rs:2020-2034` and `:2039-2060` (`temporal_text`), `runner.rs:1376-1379`, against `Cargo.toml:34-39`.

`temporal_text` writes a zoned `Datetime` as UTC with `+0000` (CSV) or `+00:00` (NDJSON) "for the columns this build's
writers cannot", because "naming the zone's rules would link a time zone database into the command line, which it does
not carry". Two days after that fix the workspace turned Polars' `timezones` feature on ("chrono-tz was already
linked"), and `arrow.rs`'s own test now asserts that Polars formats a zone. Polars itself writes the zone's wall time:
`2024-10-27T02:30:00.000000+0200` and `"2024-10-27T02:30:00+02:00"` (`P5-evidence/zoned_text.out`), where the command
line writes `2024-10-27T00:30:00.000000+0000`. Both are the same instant, so no value is wrong, but the stated reason is
false and the file differs from what `df.write_csv` gives for the same frame, against the project's rule of matching
Polars where Polars has the concept. Fix: let Polars' writers take a zoned column as they now can and drop the UTC
branch (a `Moves:` line for CSV and NDJSON output), or keep UTC and state the real reason. The group key's text
(`key_text`) is a different matter and is right to stay the instant.

### P5-10 PRINCIPLE (low): the package version inside a bank file forces every bank fixture to be regenerated at each release

`bank.rs:2130` and `:4656` (`package_version`, written, never read), `tests/state_fixtures/*.rs` (`a5 "2.0.0"` in each),
CLAUDE.md rule 5 ("The bank fixture carries the package version, so it is regenerated at every version bump").

What is wrong. Rule 5's third check, "re-save byte for byte", is what catches a layout change that forgot to move the
schema. At every version bump all current bank fixtures (38 files, part of the 199k generated lines nobody reads) are
regenerated in one commit, so in that commit the check holds trivially: a layout change that rides with a bump is seen
only if it also breaks a kept set's load or its frozen outputs. The field buys nothing in return: no loader reads it.

First principles. A frozen file should stay frozen across the release it exists to protect, and a field that is written
should be used.

Fix. In the fixture harness, set the frozen file's `package_version` to the running build's and seal it again before the
byte comparison (`rmpv` and `reseal` are already there), so no fixture moves at a bump and a file written by 2.0.0 is
held to re-saving byte for byte under the next release; then drop the sentence from rule 5. And use the field where it
helps: "written by a newer version of rheon" can name the version that wrote the file, read by the same cursor that
reads the head.

### P5-11 TEST (low): the Rust crate's fixture parity test may pass over a fifth of the fixtures in silence

`rheon-bank/tests/fixtures.rs:181-191`. A fixture whose input has a column type the plain columns lack is skipped, and
the test asserts only `skipped.len() * 5 <= all.len()` with an `eprintln!`. PLAN 591 records "none passed over". As
written, seven new fixtures with, say, a Decimal feature or a Struct could stop being compared and the test would stay
green: the exact event (a type the Python bank reads that the plain columns cannot give) the test exists to surface.
Fix: assert the skipped list equals a named allow-list, empty today.

### P5-12 BUG (low): `predict` forwards one upstream prior for a whole parent group where learning forwards one a row

`bank/prior.rs:486-512` (`collect_live_parent_prior`). For a parent group that exists but has learned no row of positive
weight, the parent forwards its own parent's coefficients (the three-level cold start). The live branch takes
`u.pre.get(base * width..(base + 1) * width)`, the upstream vector at the group's first row, and copies it to every row
of the group; the branch for an unseen parent group, a few lines below, reads `(base + ri) * width`, one a row, as the
learning path's capture does. The two agree only when the grandparent's grouping is coarser than the parent's (global,
sector, ticker). Nothing requires that (`resolve_dag` checks features, targets, intercept and delays, not nesting): with
a grandparent grouped by a key that splits the parent's group, `predict` gives the child rows of the second grandparent
group the first one's prior, and `fit_predict`'s `pred` for the same rows differs. Not run. Fix: resolve the upstream
slice per row in the live branch as the unseen branch does; test `predict` against `fit_predict`'s `pred` on a
non-nested three-level bank at cold start.

### P5-13 PRINCIPLE (low): a session change is still decided by a 64-bit FNV-1a hash alone

`bank.rs:224-286` (`session_hash`), `bank.rs:1159-1180` (`session_bounds`), against `bank/groups.rs:112-125`.

Review P6 made group keys compare by text because "a hash alone merged two keys that collide ... and FNV-1a's collisions
can be made at will", and put a published colliding pair in the tests (`groups.rs:462`). Sessions use the same hash and
were left: `session_bounds` and the stream's clock compare `prev != h` only. Two consecutive session values
`"8yn0iYCKYHlIj4-BwPqk"` then `"GReLUrM4wMqfg9yzV3KQ"` are one session: `group_close = "session"` does not close and
`session_gap = "reset"` does not reset. By chance it is 2^-64 a pair; by intent it is free. The principled answer is the
one P6 gave groups: confirm a hash match by the text, which needs the last session's text in the stream's state (kept
today only under a session close, `persisted.last_session`), a small layout addition for the next schema. Until then the
module doc should say sessions keep the exposure groups lost.

### P5-14 PRINCIPLE (low): three public types of the Rust interfaces cannot grow without breaking callers

`rheon-bank/src/input.rs:121-127` (`Column`, public fields, built by literal), `rheon-polars/src/arrow.rs:41-42` and
`:149-150` (`ArrowCol`, `NumArray`, re-exported at `rheon-bank/src/arrow.rs:54`). `Data`, `Clock`, `GroupInfo`,
`ErrorKind`, `DType`, `Values` and `Field` are `#[non_exhaustive]`; these three are not. The Arrow module promises that
its items "stay as [they are] between Polars versions but for the types [they] name", yet `ArrowCol` gained a variant
(`ListF64`) in this very release, which breaks any downstream `match`. Fix: `#[non_exhaustive]` on `ArrowCol` and
`NumArray` (callers build them, they do not need to match them), and either the same on `Column` with its constructors
as the way in, or a line in the crate doc that a field added to `Column` is a breaking change.

### P5-15 DOC (low): two reader-facing texts of the bank say the wrong word

(a) `bank/refusals.rs:208-213`: the state-cap refusal tells every model kind that the bank "learned none of the events
from the one that would have passed it". Only hawkes has events; for expectile, corrchange, a refit span and the rest
they are rows. (b) `bank/smoothed.rs:106`: `smoothed_tail`'s frame names the reason column `withheld`, with the words
`below_min_weight` and `not_observed` as plain text, where every output of the bank names it `withheld_reason` and types
it as an Enum; one concept under two names and two types. Fix: "rows" unless the model is hawkes; `withheld_reason`,
as the output's Enum where the word is one of its categories.

### P5-16 PRINCIPLE (low): three bindings still hold the GIL through a whole state

`rheon-py/src/lib.rs:2148-2160` (`load_checkpoint`: the hash of the file, the decode and each stage's hash), and
`PyMerge::save_bytes` / `PyMerge::save` in the same file. Review PYO3-3 released the GIL for `ModelBank.save`,
`save_bytes`, `save_json_string`, `load_bytes` and `save_checkpoint` "so other threads run meanwhile"; these three were
left, so a multi-gigabyte checkpoint read stops every other Python thread for its length. Fix: `py.detach` around each,
as their siblings.

### P5-17 TEST (low): two version-range refusals have no test on their side of the threshold

`checkpoint.rs:296-301` (a checkpoint whose version is below 1, "was never written") and `bank.rs:4874-4881` (an
enveloped bank file at a schema of 61 to 71, "is not one the envelope was written at"): no test asserts either text
(searched `src` and `tests`); the checkpoint test covers only the newer side (`version 2`), and `state_checksum.rs:296`
only the mirror case of a legacy head at 72. Fix: one case each, a sealed file with the version rewritten.

## Checked and found sound

- `checksum.rs`: the digest covers every byte before its own eight; the streamed and patched trailers give the same
  bytes; the tail is recognised only at the end, so a cut, a flipped byte in the key and trailing bytes all read as
  absent and an enveloped file is then refused as unsealed; block boundaries tested at `BLOCK - 1`, `BLOCK`, `BLOCK + 1`.
- `envelope.rs`: the head is read by hand at every integer width and map width; `open` checks the seal before the
  head; another kind, an unknown kind, damage and a legacy file each have their own answer; `kind_of` refuses an
  unsealed or legacy stage.
- `checkpoint.rs`: stages are checked before a byte is written and again on load; a checkpoint is no stage; a failed
  write keeps the filesystem's error kind; the refused save leaves the file and no temporary.
- `atomic.rs` apart from P5-2 and P5-8: sibling temporary, `O_EXCL`, the destination's mode on the temporary from its
  creation, permission bits only, a symlink written through, a path ending in a separator refused at once, the Windows
  retry rule tested on every platform.
- The bank's load: schema range 61 to 72 with kept sets `v61` to `v71` in both crates; legacy head against enveloped head;
  a sealed-schema legacy file without its checksum refused; per-spec entries past the spec count refused; `hazard_in_rows`
  for files before 72 with the matching allowance in the spec comparison; `refit_reserved` read off the groups for a file
  before 72.
- `refit_release.rs`: admission is decided in the order of first rows with only the rows before each group's first, new
  groups are visited in first-row order (`groups.rs:93`), and the at-once admission uses an upper bound of what is
  reserved, so it cannot admit a group the row rule would refuse (read, not run).
- `prior.rs`: `check_delay_causality` and `check_compare_causality` re-derived for a pooled, a same-key and an other-key
  parent on a shared clock and on rows; no path found by which a child's prediction at a row reads that row's target
  (rule 2); a `coef_prior` column's value is used for learning only, never for the row's own prediction.
- `bank/groups.rs`: equal Arrow string views are equal texts; a hash match is confirmed by text; the null key is apart
  from every text.
- `closed_rows.rs` is a verbatim move from `bank.rs` (checked line against line with the 2.0.0 file).
- `bank/learned.rs` and `--skip-learned`: every verdict as the command line's help states it; a non-finite or
  uncomparable clock is kept for the bank to refuse; the monotone mark covers closed groups.
- `arrow.rs`: the nanosecond clock fix (`clock_dtype` reads `Nanos` as a naive `Datetime("ns")`; a kept dtype still
  wins, so a zoned or coarser clock goes on); `holds_no_value` does not pin a clock from a chunk of no values;
  `PriorList` casts and its refusal; `InputRows` for filtered chunks.
- `rheon-bank`: plain columns built into the same frame the Python bank reads; mask against NaN; list offsets; zone
  names; `finite_words` rewrites `Infinity` only outside strings and is idempotent; every f64 a spec may set to infinity
  is a `Num` or `Span`, so `Spec::to_json` writes `"inf"`, never `null`; the output reader covers the Arrow types the
  emitters build (primitives, clocks, `Dictionary<u32>` from `code_array`, lists and lists of lists), read from the
  emitters, with the parity and fixture tests over them; the trait is sealed; the crate links nothing new (rule 12) and is an rlib (rule 11).
- `rheon-py`: `#[global_allocator] static ALLOC: PolarsAllocator` is in place (`lib.rs:33-34`); every bank entry asks
  `refuse_if_broken` before converting a frame; readers take the shared borrow; `build.rs`'s feature list follows
  rustc's order of `target-cpu` then `target-feature` items.
- `rheon-cli` and `runner.rs`: distinct-path check, writability checked before the first row, input row numbers under
  `--skip-learned`, the closing lines' map bounded by open groups, IPC output without Categorical dictionaries.
- Lens 552: no fixed row count found in the part's own logic (`PAR_MIN_ROWS` and the inline cut are performance
  thresholds with bit-identical output on either side, tested on both).

## Pointers for other parts

- X3 / CC4: P5-1 and P5-4 (the cap as a setting at load; the bank-wide total of PLAN 537 is unbuilt).
- X1: P5-1 reverses the 2026-09-15 window-budget remedy; P5-10 retires a sentence of rule 5.
- X4: the three `fit_predict` docstrings (P5-1), the checkpoint docstring and guide rows (P5-2, P5-7); the CHANGELOG's
  envelope entry lists four kinds where `Kind::ALL` has six (`merge` and `bars` came later, each in its own entry).
- M2 fixer: hmm's smoother lag is in its cfg and its presence is caught by `n_outputs`, but a lag other than the spec's
  loads (same fix as P5-6).
