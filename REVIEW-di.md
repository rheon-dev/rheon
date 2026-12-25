# Batch DI: BASE 76acacad2, SHA c72a3575e

T = crates/rheon-core/src/multinomial/start/survivor_di_tests.rs. Nothing was built or run; recomputation in check_di_ds.py and check_di2.py here.

Kind 1 (production code): none. start.rs gains only `#[cfg(test)] mod survivor_di_tests;`.
Kind 2 (expected value from the code under test): none that is wrong; one circular term, listed under kind 5.
Kind 3 (wrong behaviour pinned): none.

## Mutant entries
- must: scripts/mutants_equivalent/rheon-core-multinomial.toml:195-202 (`replay`, `&&` to `||`). The function's own input tells them apart: `v = [1e200]` gives `Σv² = inf`, `phi = inf`; the original returns inf, the mutant `sqrt(q/inf) = 0`, a pass. "Never infinite" holds for streamed rows (weight at most 1e100), but `check_restored`'s `row_ok` asks only that a buffered weight be finite and above 0, so a loaded state may hold 1e200 (read from the source, not run). Change: delete the entry, and add a test that calls `replay` directly, as this file already calls `leverage` and `settled_rules`.
- must: same file:204-210 (`replay`, `||` to `&&`). A direct call with a `rec` of another length is refused by the original; the mutant goes on, and `center` indexes past the shortened `d` and panics. Change: the same test, one more case, and delete the entry. (If the convention is "no input the model can reach", both may stay, but the first reason must then say "for streamed rows".)
- optional: scripts/mutants_tolerated/rheon-core-multinomial.toml:115-121 (`levels_placed`, column 24). The size is understated: it is a rounding of `N`, not an ulp of ½. Class weights `[2^51, 0.7]` with `w2 = 2^51` also part the two, the other class holding 0.7 rows. It also happens at any `max_se` whose square overflows (1e200), not only at inf. The example given (2 and the double after 0.5, `w2 = 2.5`) is right. Correct the text.
- optional: same tolerated file, `try_start` tie. Harmless as stated, but the objective is flat at its maximum, so two starts that differ there by about 1e-9 can tie to the bit; the consequence to state is that both starts converge to the same fit.
- true, no counterexample: `levels_placed` `&&`/`||` and `>`/`>=` (4 mutants, 52,272 inputs with 0, subnormal, 1e200, inf and NaN sums); `replay` `>`/`>=`; `leverage` `* kt` to `/ kt` (a feature of -0.0 changes only the sign of a zero).
- line and column: every entry matches only the mutants its reason covers.

## Tests
- optional (4) T:62: `assert_eq!(out, vec![1.0])` goes through `exp2(-1)`. Use `Decay::Lam(0.5)`, exact by construction at a step of 1 (clock.rs's own comment).
- optional (4) T:463: `row(4)` is compared to the bit with a row made by an earlier `sin`/`cos` call; the compiler may fold one of them. Keep the 16 rows in a Vec and compare with that.
- optional (5) T:93-96: the comment promises "the factor alone once it has committed"; no assertion reads a committed model. Add it.
- optional (5) T:109: the factor's bytes are read from `factor_bytes()` and only held above 0. By its documented parts it is 208 at f = 2, C = 2: assert that.
- optional (5) T:285: "or in all of it" is not tested; the hook makes `params[0]` alone NaN.
- (6) names or comments that do not state the behaviour: 2 (the two comments above).

## Recomputed (over 25)
The level rule's 8 boundary cases, 17/503, 2/2 at two cuts, both half-row cases; the five prior-share cases; the leverage at half the cut; Kish 16/6; `n_eff` 4 and label weight 1; three cold-start intercepts; the 12 leverages (10 above half the cut, largest 0.454, none near 1/32); the slide's 4 rows, room 20, 392 fixed bytes; the slide's score and information against mpmath derivatives of the row's log-likelihood (1e-41); `2^-500 < 1e-150` and the 1e300 edge; the first try's Newton decrements (last one 2.5e-31, so `passes == 1` has ten orders of margin under the 1.6e-19 stop).
By hand: the try schedule and midway products (rows 25 and 49), the 30 rows kept of 40.

## Not read
multinomial/gate.rs, most of the module's older tests, the body of `apply_second_order`. That each test kills the mutant it was written for rests on the session's own run.
