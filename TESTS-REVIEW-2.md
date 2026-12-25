**From the coordinator.** The second reading of batch N, to be done with TESTS-REVIEW.md, in the same "Done" commit. Correct the "must" points, and the optional ones that are a line of text. Tests and lists only. Then delete this file as well.

# Batch N: `git diff c632533d5 63be6443d -- crates scripts`

Read by git, tests and entries judged as they stand at refs/vm/survivors-n. Nothing was built or run but Python (a port of
`drift/calibrate.rs` in `n3/cal.py`, checked against mpmath).
Read: every added test (amf, its classifier and regressor; adwin, calibrate, cusum, ddm, detector, eddm, kswin), every entry added for amf and
drift, and the code each names. **Not read: nothing in the range left out.** Test running times were not measured.

## Must

1. **scripts/mutants_tolerated.toml, `page_hinkley_wald_exponent`, `if steps > 100 || lo < 1e-12 {`, both `|| with &&` and `< with ==`: the
   reason is false.** It says "it differs only for a root below `1e-12`, where `f` is below its own rounding and either answer is noise". At cap
   0.7007945002069065, `delta` 2.0854975070997416e-09 the exact root is 7.74e-8, the original returns `None` and the mutant
   `Some(3.8e-15)`: not two noisy numbers for a tiny root but a refusal against a threshold about 2e7 times too large. It is `None` against
   `Some` in 38 of 40,000 random settings (cap 1e-9 to 1e3, `delta` below 1).
   Do not pin the `None` with a test: a root exists there, so the `None` is itself library fault 1 below.
   **Change** the reason of both to: "lets the halving go on past `lo < 1e-12`, which is reached only where `f` near 0 is its own rounding: there
   the original finds no root and the mutant returns a noise one (cap 0.70079, `delta` 2.0855e-9: `None` against 3.8e-15, the exact root being
   7.7e-8). Neither is an answer; the entry goes when the search is made exact at a small `delta`".

## Optional

2. scripts/mutants_tolerated.toml, same function, `lo = 0.5 * hi;` `* with +`: "the same root to 1.1e-15 at `delta >= 0.1`" is 1.9e-15 (cap 91.8, `delta` 0.12),
   and below 1e-4 the two can also be `None` against `Some` (47 of the same 40,000; cap 0.0858, `delta` 2.68e-11: 3.0e-7 against `None`).
   **Change** the 1.1e-15 to 2e-15 and end the reason with "..., and one may find no root where the other returns noise".
3. scripts/mutants_equivalent.toml, `cusum_threshold`, `|| delta < 0.0` `|| with &&`: the verdict holds, the reason does not. "a negative or NaN `ln` or `sqrt`
   gives a NaN threshold" is false for a negative `delta`: `ln_rhs` is NaN, every `< rhs` is false, and the bisection falls to about 2e-24, so
   `b = root / (2 delta)` is at most 0 and `h = b - 1.166` is below 0. **Change** the reason to: "a `delta` the clause would refuse, let through, ends at `None` anyway:
   a negative one makes `rhs` NaN, the bisection falls to its lower end and `h` is below 0, and a NaN or infinite one gives a NaN `h`".

## The rest

- Production code changed: none, only `#[cfg(test)]` test modules and the `#[cfg(test)]` counter `FOREST_MEANS` in amf/regressor.rs.
- Tests that pin wrong behaviour: none found.
- Expected values: more than 60 recomputed in Python, all right: 9 `erfcx` points (2e-16 of mpmath), the 40 log moment generating function
  points (2e-15), the 12 Wald roots (6e-14), 12 cusum run lengths, the log-weight 2.5 · 3 · ln 0.75, the overflowing means' -0.3125, and the
  probabilities 0.7 and 0.3. The oracles (Simpson quadrature, the asymptotic series, the run length's own series) share no code with the library.
- Fragile: none found. `a_cusum_threshold_near_zero_slack_is_exact_to_the_last_bits` allows 1e-14 and is met at 1.8e-15, one ulp of its `ln`.
- Weak: none found.
- The other entries hold. Tried hardest: the forest-room clause (`any_tree_at_cap` in both models, `learn_into` in the classifier): with every tree at least two under its share, `sum(n) + 2T <= T · share`, so there is
  room; the classifier's trees all learn each labeled row, which is why its entry stands where the regressor's was rightly removed. `inv_scale` at underflow of `ss / w`. `parse_label` at NaN,
  ±inf and -0.0. adwin's `cnt - 1` and pass count at one bucket a level. `sample_cut_feature`'s tie with subnormal extensions, where `u · eta` rounds
  to 0 for ordinary `u`: the split time `E / eta` is then infinite and no cut is drawn.
- Names and comments that do not state behaviour: 0.

## Library faults (not to be fixed in this batch)

1. `page_hinkley_wald_exponent` returns rounding noise as a root at a small `delta`, well beyond the case in REVIEW-n2: cap 4, `delta` 1e-10 gives 4.55e-9 where the
   exact root is 5.51e-10, a threshold 8 times too small; `delta` 1e-8 gives 6.19e-8 for 5.51e-8 (12% off); below 1e-10 the root stops moving with `delta`. And cap
   0.7007945002069065, `delta` 2.0855e-9 gives `None` where a root of 7.74e-8 exists. Near 0 the root is `2 delta / Var(min(|Z|, cap))`, which would serve there.
