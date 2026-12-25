# Review s, batch BW: 5509dbb95..cef9f3229 (fm/scaler.rs, 259 mutants)

Nothing built or run. Read whole: scaler.rs, scaler/mutant_tests.rs, the parts of kernels.rs, comp.rs and own_size.rs they call.
T = crates/rheon-core/src/fm/scaler/mutant_tests.rs.

## Must
- T:210-220 with T:287 (`feature_row`, `the_scale_is_the_weighted_moments_of_the_rows`) | fragile: feature 3 is the constant 3.0 until row 200.
  Without an intercept its mean square is 9 on every row, so `lost`'s `var < known` compares 9 with 9, up to the rounding of two different
  sums (the scaler's recursion, the test's list). At row 57, after the gap of 1e-3, too few rows bear on it and that comparison alone
  decides whether the scale is lost. The two agree at this machine's `0.5f64.powf(1/30)`; I replayed both sums in doubles with that decay
  moved by a few ulps: they disagree at +1, +3, +4, -2 and -3 ulps, from row 57 on (s-bw/constcol.py). Another platform's `powf` can fail it. |
  Hold the feature at 0 without an intercept, at 3 with one. `fn feature_row(s: &mut u64, t: usize, centred: bool)`, with
  `let level = if centred { 3.0 } else { 0.0 };` and the entry `level + if t < 200 { 0.0 } else { lcg(s) }`; pass `centred` at T:237.
  (`if t < 200` draws nothing then, as now, so the other features' streams stay.) No other decision is close: the nearest of the ties for
  far, known, lost and off centre is 7e-6 relative, and of `var < known` 2.5e-7, against sums that agree to 1e-9 or so (s-bw/rows.py, rows2.py).
- T:93-101 (`Rows::mad`) | slow: it takes a mean over the rows so far for each row, so one call is O(n²), and it is called twice a feature a row
  (T:127, T:275). Three centred runs of 388 rows make about 7e8 visits: by my estimate 10 s or more at opt-level 0 (the `mutants` profile) and a
  second or two at 1; not measured. | Keep the running sums in the loop:
  `let (mut all, mut sum, mut out) = (0.0, 0.0, 0.0); for r in &self.rows { all += r.w; sum += r.w * (r.x[i] - first); let m = if self.centred { first + sum / all } else { 0.0 }; out += r.w * (r.x[i] - m).abs(); } out / all`,
  with `first = self.rows[0].x[i]`. It is the same definition, O(n). `mean_to` then serves `mean` alone: fold it in.

## Optional
- T:320-336 | `gains` and `losses` count factors above and below 1, not scales known and lost: a spread above 1 that becomes known counts as a loss,
  so the guard "each rule has been met" does not show it. Both rules are met in all six runs (my replay). Count
  `if rows.known[j] > 0.0 { gains += 1 } else { losses += 1 }`.
- T:207-209 | the "rare column of two values" becomes known in only one of the six runs (centred, seed 2). Say so, or draw it at `> 0.6`.
- Kind 6: none beyond those two comments.

## Joining the wave
- BRIEF.md is still at the root; delete it. No list entry, no count to change.

## Checked and fine
- Production: only `#[cfg(test)] mod mutant_tests;`.
- No equivalent or tolerated entry is added, so there is none to break.
- The expected values are independent: sums over a list of rows against recursions. The switch rules are the module docs' rules, thresholds written as 1/0.09 and 1/0.36.
- Recomputed: Kish 12.388 of the heavy row and that the cap at one standard deviation binds (2.75 against 1.12 spreads); the variance's growth there, 1.25;
  the four ties of `a_run_ends...` (0.5 x² = 2 to the bit, one double past it above 2, runs of 4); the far row's variance, 1.93 times;
  the 1e100 row's underflow (6e-359 to 0) with factor 1; both sides of 1e-200; the first row's reading.
- Weights 1e-100 and 1e100 are legal. `powf` enters the code and the test as one value. Exact equalities are on exact arithmetic.

## Library
- No fault. A note: without an intercept, whether a constant column's scale is lost after a gap is decided by the last bit (above). The coefficients are
  rescaled by the same spread they are then read in, so I see no output that moves by more than rounding. Not in PLAN.md.
