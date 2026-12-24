**From the coordinator.** A second reader went through your finished tests (sha 395fa2199) and found them sound. Do the line marked must, and the optional ones that take a few minutes; leave out any you find wrong, with the reason in the commit message. One commit, then go on with your batch.

# Review a: 0ab74ae5b..395fa2199 (paths under crates/rheon-core/src)

## Kind 1: production code (all `cfg(test)`-gated, nothing removed; no non-test behaviour can move)
- amrules.rs, bandit.rs, cap_shrink.rs, cap_words.rs, conformal.rs, conformal_variants.rs, ddsketch.rs, ddsketch_model.rs, dist_fit/{fit2,gamma,ged,johnson_su}.rs, encoded_len.rs, ensemble.rs, ewdiag.rs, ewridge.rs, ewridge/evidence.rs, family.rs, held_median.rs: `#[cfg(test)] mod` lines only, plus the counters below; nothing to change; optional
- bandit.rs:140,1302: cfg(test) thread_local `FACTOR_READS` and its increment inside a production function; nothing to change; optional
- conformal.rs:159,185: same, `LATE_PATHS` in `HeldRow::take`; optional
- ddsketch_model.rs:118,705: same, `RESUMS` in `sum_again`; optional
- dist_fit/gamma.rs:97,125: same, `SHAPE_EVALS` in `solve_shape`; optional
- ewridge.rs:2108,2298,3341,4341-4348: same, `OVERSIZE_DROPPED`, `UNCENTRED_FORMED`, `RELATIVE_SOLVES`; optional

## Not in crates/, but on the branch
- repo root BRIEF.md, caught-a.txt, caught-af.txt, strip_tests.py, survivors-a.txt, survivors-af.txt, survivors-as.txt: cloud session working files; drop them before the merge; must

## Kind 2: expected value from the code under test
- dist_fit/gamma/sweep_a_special_tests.rs:101: `COUNTS` bounds are the code's own evaluation counts (a cost pin, not an oracle; portable since libm is used); say "measured from this code" beside them; optional
- ewridge/sweep_af_accessor_tests.rs:152: byte formula restates `unsolved_fit_bytes`; the next test (size of the real state) is the independent check; optional
- ewridge/sweep_af_predict_tests.rs:166: inflation expected from `EvidenceSlot::pred_std`/`quad_form` (checked against faer elsewhere, so a wiring test); optional
- conformal_recursion_tests.rs:217: expected start is `norm_ppf(0.95)`, the code's own function; use the literal 1.6448536269514722 with a tolerance; optional

## Kind 3: wrong behaviour pinned as right
- none found
- (note) amrules/model_tests.rs:337: pins an internal cut at `f64::MIN_POSITIVE`, below `WEIGHT_FLOOR = 1e-100`, so no caller can hand it that weight; not wrong per se; say so in the doc comment; optional

## Kind 4: fragile
- ewridge/sweep_af_variance_tests.rs:108: exactly equal columns at ridge 0 read `IllConditioned` only if the second Cholesky pivot is a positive rounding residue; otherwise the factor takes jitter (delta >= 1e-12 mean diag), is inside the limit, and the reason is `None`. Use x1 = x0 + 1e-11*b and loop to the first withheld solve, as sweep_af_accessor_tests.rs does; optional (run it on macOS before merge)

## Kind 5: weak
- ddsketch/model_state_tests.rs:271: claims weight and Kish size are retaken, but subtracting instead of retaking moves Kish by about 6e-15 (rows 1e12; 0.1, 1e11, 1), under `close`'s tolerance. Only the bucket assertion can fail. Use a heavy row of about 1e20 (or compare target_w/target_w2 to the bit); must
- ddsketch/model_state_tests.rs:83: per-target bytes asserted `>= sizeof(DdSketch)+24`; the code charges +32; assert equality or say why not; optional
- dist_fit/gamma/sweep_a_lattice_tests.rs:277: 35% tolerance on the six-wide-bin tail rule; the lna entry is within 35% even with no tail; also check the six-bin sum from its definition; optional
- dist_fit/gamma/sweep_a_special_tests.rs:129: `is_none_or` passes if `solve_shape` returns None always; assert Some where a root exists as a double; optional
- ewridge/sweep_af_prior_tests.rs:102: `beta.iter().take(1)` checks the bound on target 0 only; check both; optional

## Kind 6: names/comments
- 2 (bandit/choice_tests.rs:279: d^2/2 = 2^-1073 is twice the smallest subnormal; gamma lattice "two thirds" at :261 is 80/62/32% by entry)

## Recomputed (mpmath 1.4.1 / scipy 1.18.1; all agree with the test values)
- gamma: stirling tails 5, ln-digamma and derivative 20, densities 13, cdf/sf 4, quantiles 5, ES 7, lnP and d/da 12, bins 18, deep/thin 2, lattice bins 24, trigamma information, 3 coarse and tail information vectors
- ged: scale 5, scores 3, cdf/sf 8; johnson_su: cdf/sf 10, two information matrices (quad)
- by hand: conformal coverage and recursion tables, amrules cuts/scores/bytes, bandit probabilities and weights, ddsketch collapse indices and bytes, ewdiag forgotten share, held_median margins (261 g, 262 g), family closed forms, ewridge late-row and overflow means

## Not read
- scripts/mutants_equivalent.toml, scripts/mutants_tolerated.toml (so no equivalence claim is checked), the caught/survivor lists, strip_tests.py. No tests were built or run; no mutant was applied.
