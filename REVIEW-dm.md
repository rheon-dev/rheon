# Review v, batch DM: 0537382eb..b8695187b (glm/prox.rs)

By git only; nothing built, no mutant run. Skipped as identical on wave-2026-12-23-4: holt.rs and holt/ct_{config,fit,floor,overflow,read}_tests.rs. fm/ct_tests.rs differs there by one comment only; read.
The 3 holt list entries are on the wave unchanged. Read whole: dm_prox_tests.rs, the functions of prox.rs it reaches, the 7 new glm entries. Formulas replayed in Python (scratch-dmdq/dm*.py).

## Must (the stated size is false; the conclusion of each entry holds)
1. scripts/mutants_tolerated/rheon-core-glm.toml, `prox_unit_deviance`, `q > 0.0` to `<` ("at most 1.3e-14 of itself (108 ulps)") | 1.1e-12 in the entry's own range: alpha 32.88082694812121, y 1.3609625695472132e277,
   mu 9.002523572102242e276 (the original is right to 3e-16). In 1e-4 to 1e8 it is 3.4e-14: alpha 1.7924944207143537e-4, y 35620151.44206944, mu 23471624.324904107. The cause: `ln y - ln mu` keeps an
   ulp of 640 where `d` is near 0.1. Change: state 1.1e-12, and 3.4e-14 for ordinary sizes.
2. same file, `poisson_sqrt_root`, column 44, `*` to `/` ("up to 12% of u") | up to 50%, and there the two can part on whether there is a root at all: eta 0, c 0.015144036067626406, y 1e-322 gives u = 1.5255e-162,
   whose square is 0, so `None`; the mutant gives 1.7044e-162 (right), a root. eta -4.037328178137272e-180, c 0.014552811125572242, y 4.4e-323: 2.22e-162 against 1.12e-162 (right), root against `None`.
   Only targets of a few least doubles. The 3 ulps on normal products holds. Change: state both.

## Optional
- same file, `prox_unit_deviance`, columns 33 and 49 | "7.3e-14 of d" was 1.5e-13 (alpha 4, y 0.25, mu 0.27578293770650014). "2.7e-10 of the two terms' size" depends on how near `y` is to `mu`, which is not said: at
  alpha 2, y 0.5, mu 0.500000000000005 it is 0.04 of `y ln(y/mu)`. State the error against `y` (a few ulps), or the nearest ratio drawn.
- dm_prox_tests.rs, `a_target_is_lost_in_scale_below_its_floor_alone` | the floor is the code's own expression; it holds the constant and the strict `<`, no behaviour of a root.
- fm/ct_tests.rs:99 | equality to the bit with a subnormal `exp`: batch DQ loosens it. DM (as the wave) and DQ each add a `type Edit` at the same place: keep one when merging.

## Entries judged true
- `poisson_sqrt_root`, columns 40 and 44, `*` to `+`: no part in 400,000 rows drawn over the doubles.
- `prox_unit_deviance`, column 18: `a * y` is 0 at `y = 0`.
- `r1 > t_lo` to `>=`, Gamma and negative binomial: 40,506 and 11,630 rows built with `r1 == y/s` and `f(t_lo)` underflowed to 0: `Phi(y)` is over 1e158 times the upper root's in every one.
- Columns and `line_has` match only the mutants named.

## Recomputed (mpmath, 2,200 bits; 61 values), all agree
The 40 finite square-root roots (worst 1.1 eps, bound 16) and the 5 with no root; the root at c = 1e-300; the 9 deviances (worst 1% of the bound); the 6 lesser roots (worst 0.6 eps, bound 8).

## Checked and fine
- Production: `#[cfg(test)] mod` lines only. No behaviour can move. No test pins a wrong behaviour. Names and comments that state no behaviour: 0. No slow or timed test.
- Counts 2425, and 891 in 853, agree with the files. No working file at the root.
