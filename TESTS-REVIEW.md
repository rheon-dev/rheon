**From the coordinator.** Tests, lists and test-only counters are yours; library behaviour is not. Do every "must"; brace the counters
named (they compile only for tests, and an unbraced one makes `tests/libm_audit.rs` skip the code after it). The inputs below were
derived by hand: where the crate differs, trust the crate and say so in the commit. Then delete this file and commit with
"Done: the sgd review" in the message. Your next batch follows on this branch.

# Second reading, branch x (sgd), `git diff 0ab74ae5b c96f4ac05 -- crates scripts`

Lines are c96f4ac05's. Nothing was compiled or run in Rust: each counterexample is derived by hand from
the source, its float arithmetic checked in Python where marked (py). A new test must be seen to pass on
the code and fail on the mutant before an entry goes.

## 1. Production code
- sgd.rs: the 8 `vectorize(simd ...)` calls pass through a new `#[inline(always)] fn taken(simd) -> simd`
  (~4998), which returns its argument. The rest is `#[cfg(test)]` modules and a test-only thread_local.
  Behaviour cannot move.
- **must** sgd.rs ~4998, in `taken`: `#[cfg(test)] LANES_TAKEN.with(|t| t.set(t.get() + 1));` has no braces,
  so tests/libm_audit.rs skips the next braced block. Write `#[cfg(test)] { LANES_TAKEN.with(...); }`, the
  braces on lines of their own. (What it skips today is test-only.)

## 2. Expected values from the code under test
None that decides a test; see the optional items under 5.

## 3. Tests that pin a wrong behaviour
None found.

## 4. Fragile
None found.

## List entries that are false
Tolerated:
- **must** `step_cap`, `if lr * along > budget {`, `>` to `>=` ("rounding"). False at `along == 0` and
  `budget == 0`: the mutant returns 0/0 = NaN and the slopes become NaN. Input: `base()` of
  mutant_row_tests.rs with `target_spread: true` (l2 0, no scaler); row 1 x = [0,0], y = 1, w = 1; row 2
  x = [0,0], y = 2, w = 1e17. The level's gain 1e17/(1e17+1) is 1.0 in f64 (py), so the budget is 0.
  Remove the entry; add that test: after row 2 both slopes are exactly 0 and the intercept is 2.
- **must** `step_row_into`, the legacy level rule `lv.count() <= 22.0 || (... weight / lv.w > lr)`, `>` to `>=`
  ("the same number to rounding"). True only at weight 1: at a tie the mean's step is `(w/W) d` and the
  rate's `lr w d`, a factor `w` apart. Input: a legacy level, every weight 2, lr = 1/64: at row 64
  2/128 == 1/64 exactly (py), count 64 > 22; the code steps d*2/64, the mutant d/64. Remove the entry; add
  a weight-2, lr = 1/64 case to `a_legacy_level_takes_the_means_step_and_then_the_rates`
  (mutant_accessor_tests.rs:225), its rate step `lr*w*(y-b)`, its condition `w/W > lr`.
- **must** `refit_target`, `sc > REFIT_ROUNDING * fitted_terms(...)`, `>` to `>=` ("tie"). An input reaches the
  tie: x = 0, y alternating 1 + 2^-44 and 1 - 2^-44, HuberScale::Rms, weights 1, an even row count: the fit is 1 and the
  scale exactly 2^-44 = 256 eps * 1 (py, given a fit of exactly 1). The code waits, the mutant hands over. Remove
  the entry; add this data as ("noise at the rounding bound", waits = true), under Rms only, to
  `a_span_refit_waits_while_its_residual_scale_is_only_rounding` (mutant_refit_tests.rs:147).
- **must** `refit_target`, `(ri.clamp(-cut, cut), f64::from(u8::from(ri.abs() < cut)))`, `<` to `<=` ("tie",
  "no input puts a residual there to the bit"). An input does: Huber delta 1, Rms, every |residual| equal gives
  scale == |r| == cut; the code's rho is infinite, the mutant's finite. `huber_half` (refit_agree.rs) has the
  same `<` and refuses too, so it shows only where the try settles by its plateau. Candidate: x = 0, y = 1,
  no intercept, half-life 3 rows, refit_rows 100, adaptive: at row 32 the shares kept are 0.0248 (<= 0.075)
  and 0.198 (>= 0.0248^0.65) (py), so the mutant hands over at 32 and the code at the cap of 100. Try that
  test and remove the entry; if it does not part them, rewrite the reason, which is false as it stands.
- `legacy_gain` `c > 0.0`: holds.

Equivalent (conclusion right, reason false):
- **must** the three `Sgd::refit_target` entries on `.map(|r| if *r > 0.0 { *r } else { 1.0 })` (`>=`, `==`, `<`):
  "every ridge is above 0" is false. `REFIT_RIDGE * v` underflows to 0 for a feature of about 1e-160 (variance
  1e-320), a legal input. The outcome still agrees: `pen` is read only where the try's rows do not factor
  without it, and then a half's do not either, so the try fails whatever `pen` is. Say that instead.
- optional: `StandardizeZLanes` `a > 0.0`: the reason that carries is that the lanes run only where the caller
  has checked `a >= comp::FORGOTTEN`.
- optional: two siblings seem unlisted, `standardize_z_into`'s `+` to `-` on the `variance_is_usable` line and
  `standardize_row_learning`'s `*` to `/` at col 29 of `c[0] = ...`. Both are equivalent for the listed
  reasons; add them if they are on the survivor list.
- Every other added entry was read, and no input was found that breaks it.

## 5. Weak
- optional mutant_accessor_tests.rs:75 compares the cap with the model's own `span_cap()`; use
  `clock_span::DEFAULT_STATE_BYTES`.
- optional mutant_row_tests.rs:73 and :110 take the weight unit from `m.own_size(0)`; compute it in the test.
- optional mutant_refit_tests.rs: `huber` shares `try_settled` and `irls` with `sgd`, so these tests check
  sgd's own copy of the wiring, not the shared rule. Say so in the file's first comment.

## 6. Names and comments: 0

## Recomputed by hand, all agreeing
State row bytes 48 and 96, times 2; sentinel level size 1 + 2*9; invariant factor at infinity 0.25; averaged
ageing 8*0.5 = 4; logistic curvature at most 1/4; Poisson curvature the larger of p and y; legacy level rule at
count 22 and the lr 0.01 tie at row 100; small share 1/1024; cap 2*held > held + 200.

## Not read
sgd.rs about 567-700, 960-1230 (rest of `validate`), 1881-1930 (`check_loaded`), 3310-3440
(`StandardizeLanes`); docs/TESTING.md beyond its last-bits section and extracts.
