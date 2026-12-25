# Review of PLAN 906 as built: `rls` without a prior, and `ewm_profile`'s `center`

Reviewed: `refs/vm/fix-holt` at bf0bd1c60 (code; the two commits after it, to 8f3118291,
change tests and the CHANGELOG only, and are read). Trial merge with `wave-2026-12-23-4`
(e9b503e04) by `git merge-tree`, tree c33f822d9. 981's half is not reviewed.

Nothing here was built or run in Rust. Every number of mine is from a Python port of the
bare path (`port.py`, the same products in the same order), numpy/statsmodels, and the
released 2.2.0 wheel. Scripts and outputs are beside this file (`e1`..`e9`).

## Verdicts

**A, `rls` with no prior by default: sound, with two faults in the code to cure before it
merges.** What is right, measured:

- It is least squares. 18,648 checks over 504 streams (k = 1..20 features; no decay and
  half-lives 40 and 6; unit, mild, wild and tiny weights; features plain, late, constant,
  copied, copied for a while, 11 decades apart; target at 0, 1e6, -3): fitted values equal
  numpy's column-scaled `lstsq` within 6.2e-13 of `|y|`, the pivots present are `lstsq`'s
  rank in every check, an absent column's coefficient is exactly 0 (`e1_ls.py`).
- No unit of features, target or weights moves it: powers of two give the same bits in 80
  of 80 streams, a target level of 2^10 deviations moves a prediction by 1.0e-12 of its
  range (`e7_units.py`).
- The docs' table is true: 0.69 / 51 / 23 / 0.30 for 2.2.0's `delta = 1`, 0.30 on all
  four for the default (`e9_table.py`).
- The wind-up is cured: a feature held for 150 half-lives keeps a slope of 0.4945 to
  0.5053 where 2.2.0 read 3e12 (`e4_quiet.py`).
- The bound on the trace decides nothing: 48,000 rows, carried or formed afresh, not one
  bit apart. A model just loaded goes on to the bit.
- The pin is right: `rls_delta` = 1 is given to every schema under 76 (all of a spec's
  pins under 74, this one alone at 74 and 75), a spec that gives `delta` holds none, a
  `coef_prior` keeps one row. No released file can reach 0: the one build site reads the
  spec, then the pin, then the code. Every current fixture with an `rls` at its default
  holds the pin (`e8_fixtures.py`); `bank_constrained` gives `delta = 0.5` and did not move.
- The eight schema-76 banks that moved are exactly those with `{"type": "rls"}` at the
  default; 76 is in no release, so regenerating them is rule 5 as written. Their v75
  copies are kept states with a pinned default, already under the eighty-second
  exception (own frames to the bit, tier (a) bytes). **No new exception, nothing for the
  owner to grant.**
- `delta > 0` is the old code operation for operation, by reading (`fold` is
  `fold_from::<DECAY, false>` with the same products; `is_normal_square` answers as the
  old two comparisons did for a sum of squares; the leverage and the bread are untouched
  off the bare path). The kept v75 banks hold it to 2.2.0's frames to the bit once the
  Rust suites run.

What is wrong is the test of rounding, on its upper side (must 1), and a slope read from
sums that have left the doubles (must 2).

**B, `center` on `ewm_profile`: accept.** No must. The option only passes the centre the
rolling quantile already had into the profile's buckets: `x - c` is bucketed, `q + c` is
read, the error is 1/128 of `|x - c|` (64 linear buckets an octave). At the default
nothing changes: `q.clear()` on an emptied bucket is a no-op at a fixed centre (front and
back are already cleared, no origin is held), the key is not written at 0, and no kept
windows fixture moved. `"first"` is held in the state per bucket, cleared only when a
window empties it, read past the window about the anchor the bucket holds (to the bit
what it reads once the rows are gone), refused on a non-quantile and for a non-finite
number on both the Python and the Rust side. The cap counts growth about the centre in
force. Tests fail on the old code, stand on both sides (first within the share of the
spread; zero off by more than 1), and the Python oracle is NumPy's.

## Musts

**1. The cut reads real signal as rounding: put it at the rounding.** `absent::ROOT_EPS`
is `2^-26` of `sqrt(h) * ||column j||`. The rounding an entry of a dependent column
actually carries is at most 117 units in the last place of that scale after 20,000
undecayed rows, at most `0.85 n` units at short memories, and grows like `0.6 sqrt(n)`
(`e3b_rounding.py`; constant, copied and combined columns, k to 20). The cut is 6.7e7
units: seven orders above. `2^-26` is the precision of the normal equations (`z^2 <=
eps h A_jj`: "the matrix `A` could not hold it"), but the state is `R`, which holds the
square root, and the docstring's own reason to choose `rls` is designs past
normal-equation precision. Consequences measured (`e3_level.py`, error in noise sds):

| stream | branch | 2.2.0 `rls` | 2.2.0 `ewridge` | lstsq |
|---|---|---|---|---|
| trend on epoch seconds, 1 s rows, half-life 10 | **3.02** (slope 0, pivot never forms) | 0.31 | 0.30 | 0.32 |
| price at 1e5, spread/level 1e-9, half-life 200 | **30.5** | - | fine | fine (to 1e-11) |

The first is a regression against 2.2.0 on a plain stream, and a feature's origin is a
unit (the fit with an intercept does not depend on it; this one does below 1.5e-8).
Replacement, in `rls/absent.rs`:

```rust
/// What `rows` folds can round an entry of column `j` by, as a share of the most a row
/// in the span of the columns before it holds there: `j + 1` rotations of the row, each
/// against entries that carry the rounding of the rows folded into them. Never above
/// `sqrt(eps)`, where the entry's square is under the last place of the column's sum.
fn rounding(j: usize, rows: f64) -> f64 {
    (FOLDS * (j + 1) as f64 * (rows + 1.0) * f64::EPSILON).min(ROOT_EPS)
}
const FOLDS: f64 = 8.0;

pub(super) fn is_rounding(r: &[f64], k: usize, j: usize, diag: f64, row: &[f64], rows: f64) -> bool {
    let (z, sines) = (row[j], &row[..j]);
    let h = sines.iter().fold(0.0, |h, s| h + (1.0 - h) * s * s);
    z.abs() <= rounding(j, rows) * h.sqrt() * column_norm(r, k, j, diag)
}
```

and the same factor in `is_rounding_at`. `rows` is the decayed count the factor holds,
`w_target[0] / m` with `m` the stream's mean weight (what the wave's `learn_unit` already
forms; a count, so no unit of the weights enters). It is the rounding's own growth, not a
start rule: nothing waits on it. The prefilter (`z^2 <= 2 eps tr A`) stays as it is: the
exact test passing still implies it. Port evidence with `FOLDS` 8 and 64 (`e6_nrule.py`):
all 18,648 least-squares checks pass with the same ranks, 0 spurious pivots in 156
streams of dependent columns, the quiet feature keeps its slope (0.4945 to 0.5053, also
held at 1e8 where today's cut freezes it at 0.478), and the level streams match lstsq
down to a spread of 1e-13 of the level. If the Rust tests find a pivot built from
rounding, raise `FOLDS`, not the form.

Tests to add or re-pin (both sides): `a_spread_is_read_down_to_the_last_place_of_the_
sum_of_squares` pins `2^-26` and must pin the new line; a feature at level 1e5 with a
spread of 1e-10 of it against `crate::oracle` on centred columns (slope 0 today); a
constant and a copied column over 20,000 rows still with no pivot; in `tests/test_rls.py`
the epoch-seconds trend at a half-life of 10 against statsmodels on a centred stamp.
Do this before the fixtures are written again (must 4).

Words to replace. Docstring (`_spec.py`, *No prior*), from "It is tested on each row" to
"subtract the level first.":

> It is tested on each row: what is left of the feature's entry, once the features before
> it are rotated out, counts as rounding where it is within the rounding of the rows the
> fit holds, about `8 (j + 1) n` units in the last place of the most such a row could
> hold, for feature `j` and `n` rows. With 100 rows held a feature is read down to a
> spread of about `1e-12` of its level.

`docs/models/regression.md`, *A direction the rows do not excite*: the inequality becomes
`|z_j| <= min(2^-26, 8 (j+1)(n+1) eps) sqrt(h A_jj)`, and "The matrix `A` itself could
not hold it. No unit enters the test, and no count of rows. It costs this: a feature
whose spread is under 1.5e-8 ..." becomes "No unit enters the test. The count of rows in
it is the rounding's growth and starts or withholds nothing." CHANGELOG, in the first
sub-bullet: "is set to 0 where it is within the rounding of the rows the fit holds" and
drop "A feature whose spread is under 1.5e-8 of its level so reads as constant."

**2. A feature held past the range of a double reads a slope of any size.** In
`fold_from`'s decay-only branch and in the non-learning decay loop, `R` and `u` are
multiplied by `sqrt(lam) > 1/2` for ever. Below `f64::MIN_POSITIVE` that product rounds
back to itself, so a pivot and its `u` stop at a few units in the last place, and their
quotient is `+-1` or so in raw units, whatever the slope was. A feature held at a
non-zero value for about 2,150 half-lives and then moved (`e4_quiet.py`, `e4c_stuck.py`,
`dbg1.py`): target in units of 1e-6, half-life 1, held 2,140 to 2,300 rows: slope read
45,454 to 1e6 times the true one, the next predictions 1.9e5 to 4.2e6 noise sds;
half-life 5, held 10,600 rows: 662 rms, 1,480 worst. In the target's own units it reads
about 2 sds, so a unit moves the prediction, which the entry says none does. (2.2.0 was
wrong from 50 half-lives on; this is not a regression, it is a runaway left in.)
Replacement: such a direction has no digit left and is absent.

```rust
// rls/absent.rs
/// Whether a decayed pivot, or what stands over it, has left the normal doubles. Below
/// them a product by `sqrt(lam) > 1/2` rounds back to itself: the two stop decaying, and
/// their quotient, the slope, is any number.
pub(super) fn ran_out(pivot: f64, mut over: impl Iterator<Item = f64>) -> bool {
    let sub = |v: f64| v != 0.0 && v.abs() < f64::MIN_POSITIVE;
    sub(pivot) || over.any(sub)
}

// fold_from, where nothing is rotated
if DECAY {
    for v in row.iter_mut() { *v *= root; }
    for u in u.iter_mut() { u[i] *= root; }
    if BARE && absent::ran_out(row[0], u.iter().map(|u| u[i])) {
        row.fill(0.0);
        for u in u.iter_mut() { u[i] = 0.0; }
    }
}
```

and the same over each `i` after the non-learning decay (`else if decays`) when
`self.bare()`. Test both sides in `absent_tests.rs`: held 2,000 half-lives the slope is
the old one to its digits; held 2,300 the coefficient is 0, `se_coef` null, the same in
a target times `2^-20`, and the row after the feature moves is predicted as for a
feature never seen. Then the CHANGELOG's line reads: "A feature that goes quiet keeps
its slope, where under a prior it wanders past 1e13 after some 50 half-lives; past some
2,100 half-lives its sums leave the doubles and it has no coefficient until it moves."

**3. The merge with `wave-2026-12-23-4`: three resolutions that no conflict marker shows,
and the two that one does.** (`merge-tree.out`, `merged/`.)

- `spec/pinned.rs`: both sides add one key, so both raised the same two lengths and git
  merged them clean: `PINNED_KEYS: [&str; 39]` must be `40`, `MOVED: [&str; 28]` must be
  `29` (its list merges to 29 names). In each of the ten hunks keep both sides, the
  wave's first: both fields, both names, both `$m!` lines, both constants and
  assertions, both `pin_*` functions and `d_*` functions, both doc lines, both tests,
  both fields of the test's literal. In `pin_released` the two blocks share their
  closing braces in the hunk; write them out as two whole `if schema < ..` blocks.
- `rls.rs`: the struct keeps `started_again` then `trace` with `TraceBound` and its
  `PartialEq`; `new` sets both. The rest merged itself and is right as merged: the bare
  branch (`sized = m`) sits ahead of the wave's `resize_due`, so a bare fit never
  reaches `Resized::StartAgain`, and the non-learning decay keeps `self.trace`'s line.
  Add `debug_assert!(!self.bare())` at the top of `start_again`: with `delta = 0`
  `prior_alone` returns before it clears anything, so a restart there would keep the
  old factor under a new count.
- `tests/test_unit_sweep.py` (the wave's; the branch never ran it): delete the four
  `("rls", ...)` lines of `UNIT_EXCEPTIONS` (`target_level`, `features_up`,
  `features_down`, `mixed_units`) and `_DELTA`, which nothing else uses. With no line and
  no `ROUNDING` entry the sweep then holds `rls` to the same bits under every power of
  two and to `LEVEL_BOUND` (1.16e-10) under the level. The port's predictions meet both
  (0 of 80 streams differ; 1.0e-12), but `se_coef`, `sigma` and the rest are not ported:
  run `rls` in the sweep after the merge before the lines are called gone.
- `CHANGELOG.md` (three hunks) and `PLAN.md` (one): both sides whole; no task number is
  taken twice (1110, 1112, 1113 against the wave's).
- Fixtures do not collide: the wave rewrote four current banks, none with an `rls` at
  its default; `envelope.rs` counts 22 windows after the merge, which is right.

**4. The nine fixtures written on Linux are written again on the Mac, after musts 1 and
2 and after the merge** (`writer: "linux-x86_64"` in the eight banks and
`with_windows_profile_center`; the builder's own closing note). The Rust suites had not
run as a whole on the reviewed sha by that note; they must before this lands.

## Shoulds

1. **Say what the first row after a feature first moves costs, and file the guard.**
   The start gate, once open, withholds nothing here. On the row after a feature first
   moves (held for 200 rows, 400 streams, `e2_late.py`): 10.3 noise sds rms, 50 at the
   99th percentile, 125 worst; 1.4 on the next, 0.83 on the third, 0.34 by the tenth.
   The row's own leverage is above 1 in 55% of streams on that row and 30% on the next;
   rows with a leverage of at most 1 read 0.49. These are the digits of 2.2.0's
   `ewridge` on the same streams, and 2.2.0's `rls` read 0.70 only because its prior was
   in the features' units (1.4 on every row with features times 1e-3, 24 with a target
   at 100). The docstring says it in words ("that row alone sets its slope"). Add to the
   CHANGELOG entry: "The row after a feature first moves is predicted from that one
   row's slope, as in `ewridge`: 10 standard deviations of the noise rms over 400
   streams, under the noise from the third row." And a PLAN task beside 1129 (`quantile`,
   the same fault): withhold or bound a row whose leverage in the fit says the fit does
   not reach it, for `rls` and `ewridge`, by the condition and not a row count.
2. **A wrapper's base holds no `rls_delta` pin.** `d_rls_delta` matches a top-level
   `ModelKind::Rls` only, so `online_bagging_regressor(base=rls)` writes none (as
   `leaf_prediction`'s gap). 2.2.0 has no such wrapper, so no released file is touched;
   the next move of the default would move those banks unsaid. Pin through the base.
3. `gate_form_kept::tier_a`: assert the re-saved v75 bank holds `pinned.rls_delta == 1.0`.
4. A merge of shards (`cholesky_lower_semidefinite`) sums information matrices, so it
   reads a feature as constant under `sqrt(eps)` of its level whatever must 1 does. That
   is the form's limit; say so in `merge_rls`'s doc and the merge guide.
5. `ops.ewm_profile`'s docstring gives 7 to 15 KB a bin as measured. The growth is one
   octave for each halving of the nearest value's distance from the centre, so it ends
   where doubles do: about 52 octaves and the spread's own, 27 KB a side. State that
   ceiling so a cap can be set once.

## Questions for the owner

None. The cut (must 1) has one answer from first principles: least squares wherever the
doubles identify it, which lstsq and 2.2.0 both give on the stream it loses.

## Not checked

- Any Rust build, test, lint, Callgrind figure or timing; the branch's own closing run.
- Outside the port: `se_coef`, robust errors (`Sandwich::free`, read only), constraints
  (`absent::metric`), late rows, the long step's floor, Kish's size at the gate under
  uneven weights, shard merges across banks with different pins, the CLI's load path,
  `prior_from` with an `rls` parent that has an absent pivot (read: the child is drawn
  to a coefficient of 0 there).
- The cut's replacement in Rust: its evidence is the port's, where `rows` was the weight
  sum, not `W / m`; the wild-weight streams passed either way.
- "a pivot of up to 1,925 units in the last place at a half-life of 1,000" (CHANGELOG).
- `center`: no numeric port; overflow of `x - c` (clamped) and of `q + c` at the far
  ends of the doubles; the rolling quantile's own centre code, which predates this.
- 981 (`window/rebase.rs`, `*/settle.rs`) and `holt`.
