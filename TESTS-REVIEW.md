**From the coordinator.** Batch T was read by a second reader; the findings are below. In one commit, before going on with BA: the three
"must" items, the two `loop` entries it calls optional (`Stl::fit`, `k > self.outer`), and the optional items you agree with. The compression
refusal that names one too many is the coordinator's to fix: leave the code and the test that skips it. Delete this file in that commit;
batch T is merged after it.

---

# Review of batch t, 593ebd084..b3f634885

Production code: only the five `#[cfg(test)] mod` declarations. No new `.borrow_mut()`.

## Lists

- must: `scripts/mutants_equivalent.toml:5209` (`ess`, `nright = len + i + 1 - nsh;`, col 34 `i + 1` -> `i * 1`) is NOT
  equivalent. The window is one row short, and it is reused by the fit of row n when the jump passes half the span.
  Input: `a_long_trend_jump_is_statsmodels`'s own (30 rows, period 4, seasonal 7, trend_jump 8). Python port of stl.rs:
  matches statsmodels 0.15.0 to 2e-15; mutated, trend[29] is 3.9084 against 3.3492, and all 30 rows fail the test's
  tolerance. So the existing test kills it (the run that "missed" it evidently used a copy made before 74bd528f3).
  Delete the entry; TESTING.md's 553 becomes 552.
- must: the same entry has no `columns`, so it also excuses col 30 (`len * i`), which is caught. Goes with the deletion.
- must: `scripts/mutants_equivalent.toml:5182` (`est`, `if h > 0.0 && ideg > 0 {`) has no `columns`, so it also
  excuses col 24, `ideg > 0` -> `ideg >= 0` (a degree-0 fit becomes a line), which is caught. Add `columns = [10]`.
- The other 22 equivalents and the 17 tolerated: no ordinary input found. (`rows_to_identify`'s start mutants: 0 of about
  8,000 levels differ. The retirement-floor and large-zeta arithmetic rerun in Python.)

## Loops

- The listed loop entries cover every hang with no failing test that I could derive.
- optional: `Stl::fit` `k > self.outer` -> `==` and `<` hang non-robust fits, were reported hung, and have no `loop`
  entry. CI's nextest (`--max-fail=1:immediate`) reaches the failing robust test with at most 2 hung tests ahead of it,
  so they are caught there; under plain `cargo test` (`scripts/mutants.sh`) they time out. The same is true of
  `validate`'s `>` -> `<`. No change needed for CI.

## Fragile

- must: `tdigest/model_mutant_tests.rs:54`: 13 has no margin. An `asin` one ulp below glibc's and Apple's gives
  `ceil` = 14. 22 has one ulp. Drop 13 and 22; 12, 16, 19, 20, 21 still kill `>` -> `>=`. (The whole test passes on
  arm64 macOS libm; Windows unchecked.)

## Product fault (not pinned by the test)

- `tdigest_model.rs:214-217`: at exact edges (14, 15, 17, 18, 24, ...) the refusal names one more compression than
  needed: p = resolved_from(14) at compression 10 says "at least 15", and 14 is accepted. The walk only goes up.

## Weak / wording (optional)

- `stl_mutant_tests.rs:103`: with h = 1 the other row weighs 0; it is not a "local line of two rows".
- `stl_mutant_tests.rs:8`: says every smoother refuses 1; only `seasonal` is tried.
- `tdigest/mutant_tests.rs:104`: "as new only once both are gone" is never asserted.
- `tdigest/mutant_tests.rs:275`: the expected q(3), q(5) come from `quantile`; 10 + 20/3 and 20 + 20/3 by hand.

## Outside the diff

`dist_fit/lattice/mutant_tests.rs:79` at base 593ebd084 has `read.borrow_mut()`, which the guard test refuses;
`wave-2026-12-23-4` already has a `Mutex` there.

## Checked

Recomputed: the 60 long-jump constants (statsmodels); the `three()` plain, flat and tail values; the end lines; the
weightless median; the `split` table; the compression names 101, 223 and the exact edges; `resolved_from`; the buffer
capacities; the stl thresholds, 343/512 and the `rwts` cut; the Jacobi floor, small singular value, least-normal and
two-sweep cases. `tests/test_mutants_report.py` on an export of b3f634885: 49 passed. No Rust built. Not read:
BRIEF.md and the survivors/caught files beyond what the above needed; the pre-existing test files only by search.
