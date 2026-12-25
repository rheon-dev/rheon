**From the coordinator.** The second reading of batch C, to be done with TESTS-REVIEW.md, in the same "Done" commit. Correct the "must" points, and the optional ones that are a line of text. Tests and lists only. Then delete this file as well.

# Batch C: `git diff 0ab74ae5b 904860c2f -- crates scripts`

Read by git, tests and entries judged as they stand at refs/vm/survivors-c. Nothing was built or run but Python.
Read: every added test (tobit fit, gate, row and refit books; rcov spot; sarima est), every entry added, and the code each names.
**Not read: nothing in the range left out.** Test running times were not measured.

## Must

None at the tip. The range did hold false entries, which later commits already corrected or removed: `read_bracket` entries with no `columns`
(now 39, 59, 36, 41, 30, 37, checked right), `start`'s `raw_v * decay` `* with /`, and the overflow guard's `+ r.g2.abs()`, `+ r.hm.abs()`
and `+ c_sum` ones. Nothing to do.

## Optional

1. **scripts/mutants_tolerated.toml, `read_bracket`, `let ln_q = if hi > -5.0 {`, all three entries (`> with ==`, `> with >=`, `delete -`):
   the verdict holds, the numbers do not.** The reason says "at most 2.6e-12, at a width of 3e-4 ... (measured ... widths 3e-4 to 10)". A
   bracket is read by its ends from `width * max(1, |m|) > 2e-4`, so widths go down to 4e-5 at `|m| = 5`. Over 20,000 brackets a band in
   Python, the two forms differ by up to 2.8e-11 there (`ll` and both ratios), while the original itself is off by up to 2.3e-11 against
   60-digit arithmetic and the mutant by 1.4e-11.
   **Change** the reason of `> with ==` and `delete -` to: "the two forms of `ln q` are one identity; `ll` and the ratios differ by at most 2.8e-11, on the narrowest
   brackets read by their ends (`width * max(1, |m|)` just above 2e-4), where the original is itself off by up to 2.3e-11 and the mutant by
   1.4e-11 (against 60-digit arithmetic, `m` from -5 to 0)". For `> with >=`: "the two part only at `hi == -5`, where the two forms are one identity, at most 2.8e-11 apart".
2. scripts/mutants_tolerated.toml, `read_bracket`, `let (d_alpha, c2, ht) = if da_raw > 0.0 {` `> with >=`: kind `tie` is for an equality no
   input can be built to reach. This one is reached by a bracket so narrow that `d²` underflows (ends 0 and 1e-170: `da_raw = 0`), as the
   reason itself says. **Change** `kind = "tie"` to `kind = "rounding"`; keep the reason.

## The rest

- Production code changed: none, only `#[cfg(test)]` counters (`SUMS_READ`, `RECOUNTS`) and `#[cfg(test)]` test modules.
- Tests that pin wrong behaviour: none found.
- Expected values: checked by hand or in Python, all right: `ln Φ(0)` = -ln 2 with ratio √(2/π) and curvature 2/π; Φ(-10) = 7.619853024160526e-24; the state
  caps 416 + 512 = 928 and 1184 + 1536 = 2720; room for 64 and 16 rows; the gate's bounds 1, 6 and 3/16; the series coefficients 7/4 and 31/24;
  the agings by 2^-500, 2^-531 and 2^-495; 1e-80 · 1e-250 = 0; the try schedule 3 to 16 then 32; the slide block's frozen counts.
- Fragile: none found. Weak: none found.
- The other entries hold: `bound_from_factor` and `row_params` guards, `kl_point`, `inner_gl12`, the prune, drop and age ones, `HALF_LAST_PLACE`, `max_abs`,
  `leverage`, the spot clone and clip, every sarima one (`levinson_whitener_into`'s input bound included), and the remaining overflow-guard ones.
- Names and comments that do not state behaviour: 0.

## Library faults

None met.
