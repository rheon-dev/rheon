**From the coordinator.** Three list entries to correct ("must"), the rest optional. Tests and lists only. The inputs were derived by a
port in Python: where the crate differs, trust the crate and say so. Then delete this file and commit with "Done: w review" in the message.

# Review w2: e9fef714a..f69389573 (read by git, nothing built)

Method: `w2/port.py` is a Python port of prox.rs's gamma, NB and IG identity steps with each listed mutant. It gives every number the
new tolerated entries quote, to the digit. T = scripts/mutants_tolerated.toml.

## Must (three false tolerated entries, all of `nb_identity_root`)
- T, `nb_identity_root`, `if diff < 0.0 {`, `< with <=`, kind "tie": false twice. (1) "neither is the better minimum": at the row it
  quotes the exact Phi(u2) - Phi(0+) is +1.4e-17, so the damped step (302.1) is right and the mutant's 3.4e-4 wrong. (2) "tie" means no
  input reaches it, and inputs reach it easily: bisecting `c` for the sign change of `diff` gave `diff == 0` to the bit on 6,662 of
  9,785 random (alpha, eta). The answers differ up to a million-fold.
  Change: delete the entry and add a test: `V::NegBin(1.0)`, eta 2.6673220833819444, c 3.1486292961961824, y 0.0. As written it returns
  the damped step eta / (1 + c / (eta (1 + eta))) = 2.0178212540351956 (hold to 1e-12 relative); the mutant returns u2 =
  1.2959201893765955. The exact Phi(u2) - Phi(0+) is +5.1e-16, so the damped step is also the right side. This row is chosen to
  hold on every platform: the exact ln(1 + u2) is 0.014 ulp from a double and (1 + eta)^2 is 6e-5 ulp from one, so any libm rounds
  them alike. Do not use the entry's own row, which was not checked for that.
- T, `nb_identity_root`, `let ay = alpha * y;`, `* with +`, kind "rounding", "two ulps": false at small targets. The mutant misses the
  early return and solves the bracket at `yh = y / eta`, which is subnormal or 0. alpha 1, eta 3, c 4e20, y 5e-324: 5e-324 as written,
  root 0 and so no step (`None`) in the mutant. alpha 1, eta 1e10, c 1.5e30, y 1e-300: 1e-300 as written, 9.999999999999969e-301 in
  the mutant (3e-15).
  Change: delete the entry and add a test: `solve(&V::NegBin(1.0).family(), 3.0, 4e20, 5e-324)` has `u == 5e-324`
  (`f64::from_bits(1)`). The root is y (1 + 7.5e-21), so the expectation is by hand.
- T, `nb_identity_root`, `if in_cancel && t < 0.25 * eh {`, `< with <=`, kind "rounding", "1.0e-15 at most seen": false near a triple root
  at eta/4 (alpha near 4/eta, c near 1.75 eta, y near eta/28). alpha 0.12500306584803436, eta 32, c 56.000981071370994, y
  1.1428931815822616: 8.0 as written, 8.000184389117983 in the mutant, 2.3e-5 apart (900,000 rows aimed at it).
  Change: kind = "below-error", and the reason: "the two forms round `f` apart at `t = eh/4` alone: 2.3e-5 at most, a triple root's own
  rounding (that row), 7e-14 elsewhere".

## Optional
- T, `nb_identity_root`, `&& scaled_ratio(...) < 1e-20`, `< with <=`: "two ulps" holds only for a normal `y/eta`. alpha 1, eta 1.5, c 1.5e20,
  y 5e-324 has the ratio at 1e-20 to the bit: 1e-323 as written, 5e-324 in the mutant; alpha 1, eta 1e10, c 1e30, y 1e-300:
  9.999999999999969e-301 against 1e-300. The mutant is the right one: this is the known subnormal `y/s` fault (REVIEW-e.md, prox.rs
  "third fault"). Add to the reason: "at a subnormal `y/eta` the original is off by the known fault, the mutant is not".
- T, the two `disc > 0.0 && qa > 0.0` entries that say "1.9e-5 at most": 1.96e-5 seen (alpha 3.7649228458183757, eta 1.215487149918851,
  c 2.347809261015254, y 0.050901695443664886). Say 2.0e-5.
- scripts/mutants_equivalent.toml, `gamma_`, `nb_` and `ig_monotone_rescaled`, `> with >=`, now `columns = [12]`: the second half of each
  reason ("at eta = 1e6 b exactly the root is eta to the last bit, which the solve returns as well") is about column 25, and the new
  tolerated entries show it false (2 ulps). Keep only "`b` is at least 0, so eta > 0 follows from the second test".

## Kind 1, production code
Nothing outside `#[cfg(test)]`: sqsum.rs has the counter SCALED_ADDS and its line in `add_scaled`, window.rs has SLOT_SEARCHES and its line in
`stamp_slot`. No behaviour moves.

## Kind 3
No test pins a wrong behaviour. prox_fn_tests.rs `faulty` now skips more rows (alpha or alpha y from 1e14, was 1e16 and 1e22): it widens the
region of a known fault, so that fault's task should name 1e14.

## Kinds 2, 4, 5
- None. Kind 6: 0.

## Checked and fine
- The equivalents added for sqsum (4), flat (4), window_moments, tree_drift (3) and run_length hold on every input tried by hand: 0, -0, NaN,
  inf, subnormals, underflow of `d * d`, `eps2` and `ldexp`. In `pop_back` the newest block cannot be empty while a later snapshot
  is held: `put` writes last, `pop_front` clears only at `later == 0`, `keep_alternate` and a load go through `put` or `push_offer`.
- The other tolerated prox entries (binomial 1, gamma 4, ig 14, nb 5 with the monotone ones): quoted values reproduced. 400,000 rows near triple
  roots and over wide scales, 400,000 with y down to 5e-324 (ig), and 1.5 million (ig) at the double where the two minima swap: no entry past
  its stated size but those above, and none flips the minimum. Binomial below 2^52: 271,962 rows with f(1/2) = 0, same bits.
- Recomputed: sqsum's scales and sums (12), counts and weights (10), the pair's bound; the tails', spread's and correlations' values; the
  diagonal snapshot's halved sums; the five near-level prox rows against exact roots (within 1.3e-9, bound 1e-7, and unmoved by 3 ulps in
  `ln`), the two damped steps, the overflow row; `a_fall_keeps_the_rest...` by a port (the fall comes at row 40 with 36 of weight in the
  rise's part and 7 in the fall's; dropping the rest changes the flags of rows 47 to 51).
- Not read: docs/TESTING.md's counts of entries, and the older tests in these files beyond the helpers the new ones call.
