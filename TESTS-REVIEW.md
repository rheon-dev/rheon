**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: the faults of the library
are filed as PLAN 1072, leave that code alone. Inputs were derived by reading and ports: where the crate differs, trust the crate and say so.
Then delete this file, and any brief, list and `strip_tests.py` still on the branch, and commit with "Done: BP review" in the message.

# Review m, batch BP (holt): b7fbbb8fd..82ea0be7b (read by git, nothing built)

`cover` is `crates/rheon-core/src/holt/ets/cover_tests.rs`, `shape` is `crates/rheon-core/src/holt/shape_tests.rs`, `tol` is
`scripts/mutants_tolerated.toml` (on the wave: `scripts/mutants_tolerated/rheon-core-holt.toml`). "(port)" is a Python port of the code's lines.

## 1. Production code changed
Only `#[cfg(test)] mod` lines, in holt.rs and ets.rs.

## Must

**A. `tol`, `covered_by_weights`, `if hl < hb { at > ratio } else { at < ratio }`, both entries: "within 2^-60 of the clock covered" is false.** The ratio is
flat to rounding over long stretches, and there the two forms go to opposite ends of the stretch (port):
- half-lives 10 and 40 with settled weights (`ratio` exactly 0.25) on a stream of 1e6 units: 2,160 against 1,000,000. The trend's share read from
  it, `1 - 2^(-t/h_b)`, is the same to 6e-17.
- half-lives alike to their last digits, 95079.01630228758 and 95079.01630228768, the rows 6,966 units old: 20,297 against 80,013, and the share moves by
  0.30. The weights cannot tell the age there, so neither is the better.
- Change the reason to: "parts only where a midpoint reads exactly the ratio, which it does over the stretch where the ratio is flat to rounding: past some 53 of the
  longer half-life, where the share read from it is the same to 1e-16, and where the two half-lives agree to some 13 digits, where the weights do not tell the
  age and either end is as good". Kind `below-error`, not `rounding`. The second entry may go on pointing to the first.

**B. `tol`, `learn`, `let units = if s * r < f64::MIN_POSITIVE {`, `<` to `<=`: "at most 4.4e-16 apart over 200,000 damping half-lives" is false for short ones.**
With `r = ln 2 / damping_half_life` above 1 the step is subnormal, and `damped_steps` multiplies it by `phi = 2^(-1/h)` (port, `s * r` exactly the least normal):
8e-14 at a damping half-life of 0.1046, 6.2e-8 at 0.0328 (s = 1.052913790979844e-309), and at 0.0153 (s = 4.9114576225584e-310) the code's `units` is
infinite, so the trend is only carried, where the mutant's limit is 1.04e18 and moves it.
- Change: kind `below-error`, and "at most 4.4e-16 apart at a damping half-life of 1 clock unit or more; under that the code's own quotient of subnormals loses
  digits, 6e-8 at 0.033 and all of them under some 0.016, at a step of 1e-308 units, and the limit the mutant takes is the better".

## Optional

**C. `shape`, `a_damped_trend_moves_at_a_step_below_the_doubles`: asserts only that the trend rose by more than 0.1**, where the value is known: the limit is what an
ordinary short step gives.
- Change: keep the step of 1e-310, and compare with a clone of the model stepped by 1e-200 on the same row (`s * r` = 7e-221, the ordinary branch):
  `(m.trend[0] / clone.trend[0] - 1.0).abs() < 1e-12`.

**D. Before merging, delete BRIEF.md, caught-bp.txt, survivors-bp.txt and strip_tests.py**; the branch still has them.

## Other kinds
- 2: none. The sums over 20 steps, `1/(1 - lambda)`, the share left of a start and `weighed` are written out from the definitions.
- 3: none found. 4: none: values through `exp2` and `powf` are held to 1e-9 or 1e-12, and the exact ones are at `2^-1` and `log2(1/2)`.
- 6: none.

## The equivalents: all 11 hold
- `gathered_over`: `expm1(-x)` is `-x` at the least normal double. The five that lean on a trend weight never 0: `fixed_shape_ok` refuses 0 and -0,
  `read_known_slope` and `read_young_start` clamp at `MIN_POSITIVE`, and a step adds a counted clock above 0 unless its own step is 0, which keeps the weight.
- `missed > 1e-9`: below 0.5 it is a multiple of 2^-53, which the double 1e-9 is not. `hl < hb`: equal ones return above. `cut_season_weights`: writes the same bits.
- `filled`'s outer sign cancels in the one ratio that reads it.
- `tol`, `read_known_slope`, `began > held * 1e-11` (tie): stands. `began` lies on the grid of the counts' last bits, some 36 bits coarser than the limit.

## Library faults
1. **`read_young_start` loses the clock of a very long trend half-life.** `1.0 - decay(seen, h)` is 0 once `h` is past about 1e17 steps (a finite 1e18 written for
   "never", say), and the share is then `MIN_POSITIVE`: a start whose rows covered 9 steps is loaded as one that covered 3e-290, and the next row's slope replaces
   the trend whole, where it should weigh about a tenth. At 1e17 the share is 1.8 times too large. Only a state of a schema before 76 under the heuristic start.
   Take `-exp_m1(-(seen / h) ln 2)`. NOT in PLAN. By reading and arithmetic, not run. XS.
2. The quotient in B: `damped_steps` underflows at steps under some 1e-290 where the damping half-life is under some 0.02 units. No practical size; not in PLAN.

## Recomputed
The clocks 98 and 21 since the start; `filled` 0.99888; the cover 0.6473 of a settled clock with `left` 0.3; the 20-step sum 9.9188; the young starts' `left`
(1, 0.95, 1e-9 to the bit, 0.5); the ages 12, 25 and 30 in all four orders; the overflow case's weights.
Read whole: both test files, and in holt.rs and ets.rs each function an entry or a test names. Not read: the seasonal replay in `fit_start`, caught-bp.txt.
