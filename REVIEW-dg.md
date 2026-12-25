# DG: BASE da03c563c, SHA ebc6b8836

Read by git: the whole diff, all of est.rs, `maximize` in garch/optim.rs, caught-dg.txt at 762100447. Nothing built; no Rust mutant run. The fits below come from a Python port of
`fit`, `maximize` and the objective without transforms (x-dg/port.py), so each refutation needs one hand mutation in Rust to confirm. The port gives the original the same fit at every
scale from 2^-100 to 2^100, and passes every fit test of the file that it was run on (all but the two on `ols` and `grid`).

1. Production code: est.rs gains only `#[cfg(test)] #[path] mod dg_tests;`. No behaviour can move.

2. Expected values from the code under test: no pasted number. Optional:
   - optional dg_tests.rs:244-248: `lr` is built from `fit`'s own sigma2 and `best_loglik`. The reduced model has no parameter here, so take `-W/2 ln(sum w y^2 / W)` from the buffer.
   - optional dg_tests.rs:657-680: the schedule's expected side repeats `buffer`'s condition. It is the documented rule, so acceptable; a list of the rows tried would be independent.

3. Wrong behaviour pinned: none. A fault in the crate found beside the tests (not in the diff):
   - must (a task, not this branch) est.rs:1058, 1204, 1259: a constant regressor is recognised by `sd_x == 0`, but `m2/W - (m1/W)^2` rounds above 0 for many constants: 0.1 over 100 rows gives 6.7e-9,
     0.3 over 250 gives 2.7e-8. Its standard error is then read in that spread and is about 1e-8, so the gate no longer checks the constant's coefficient, against the comment at 1254-1257.
     Port, AR(1) of 0.8 about a level (seed 5), max_se 0.1: constant 0.25 or 1.0 is NotIdentified (se 0.40 at 100 rows, 0.24 at 250); 0.1 at 100 rows and 0.3 at 250 open. The answer depends on the constant's value.
     The tests use 5.0 at weights 1, 2, 3, where the arithmetic is exact, so they cannot see it. `Run::gate` (1922-1923) has the same form; its moments start from the start's.

4. Fragile: none. Smallest margin of a verdict: 1.3e-4 in lr (seasonal pair, try 1631), against rounding near 1e-12. Exact equalities are on powers of two or on the same operations.

5. Weak:
   - optional dg_tests.rs:809-820: asserts only Ok. phi is within 2e-5 of 1 in the port; assert it.

6. Names and comments that do not state the behaviour: 0.

List entries.
Equivalent, 2: both true, one line each.
   - Work::clone: the body is the replacement.
   - Run::gate `v2 > 0`: V*(V/0) is +inf, -inf or NaN for every V, both zeros of V2 included, and each is refused as 0 is.
Tolerated, 11 mutants in 9 entries: the four below hold, the seven of the units do not.
   - hold: `lr < cut` (tie); scale_down `left > 0` as `>=`; `left -= step` as `/=`; buffer `len > cap` as `<`. Each loop is endless as said, and each entry matches one line.
   - must, `sd_x > 0 && sd_w > 0`, `==`, columns [20, 34]: column 34 is caught by this branch's own a_constant_target_beside_varying_regressors_converges. With a constant target it makes the unit 0, just as
     the caught `>=` at 34 does (port: Ok becomes NotConverged at both seeds). Take 34 out. At column 20 the reason is also wrong for a constant regressor: the unit is infinite, not 1.
   - must, the other units' entries: "every verdict the same" is false; the fits measured did not include these. Ok becomes NotConverged after 50 iterations at a decrement near 4e-3, so a test can catch each:
     - `==` and `<` at 20, `<` at 34, `%`: a regressor scaled by 2^30 (a volume, a notional). shape(1,0,1), n = 200, seed 3, v = 3 + N, y = 0.8 v + e + 0.9 e_(t-1), x = 2^30 v, bound 0.1 (t4.py; 2 seeds of 40).
       The units test takes only 2^100 and 2^-100, where all pass; add 2^30.
     - `%`, plainer: a 0/1 dummy and a 0/1 target with as many ones. The spreads are equal, the remainder is 0, the unit is 0 and the fit stops at its grid point: NotConverged in 10 of 10, Ok in the original (t2.py).
     - `*`: two regressors scaled by 2^30, shape(2,0,1,0,1), n = 40 (t2.py, cases T = 3 and 225).
     - `>=` at 20, a constant regressor of 1: shape(1,0,1), n = 60, bound 0.5: OnBound becomes Ok at seed 4, Ok becomes OnBound at seed 2, Ok becomes NotConverged at seed 44 (t4.py).
     Replace the seven with tests, or give a reason that survives these inputs. docs/TESTING.md's 864 and 826 then change.

The four timeouts: no commit or file names them, so I checked the candidates. All 23 mutants of `buffer`'s counters and retry rule that I simulated (t5.py; 21 of them are DG's) fail an
assertion in a_failed_start_is_tried_again_on_its_schedule by row 17 of a case, and a fit there costs only its grid (every point is refused). So the four are caught by a real assertion if they are among these.
scale_down `-=` as `+=` ends in an overflow panic after about 8.6 million steps, not in an assertion (dev profile, overflow checks on). optional: name the four in the merge's message.

Recomputed in Python, over 25 values: gate 0.25 and 0.375; Wald 5; Kish 3; Run::of 7.5 and 1.5; scale_down 0.375, 0.140625, 2^-600 and the underflow at 2^-1100; buffer 3, 9, 5, 13; the diagonal 1.8;
two least-squares coefficients and the log-likelihood on linear(60,4) and linear(50,9), by lstsq and by the port; six standard errors and their verdicts either side; both pair cuts and tries; the two white-noise and two weak-factor
verdicts; the scales 1e30 and 1e-30; the 120 rows of the schedule. TESTING.md's 2365, 826 and 864 match the files.

Working files at the branch's root (BRIEF.md, caught-dg.txt, strip_tests.py, survivors-dg.txt): already removed at SHA; nothing to do.
