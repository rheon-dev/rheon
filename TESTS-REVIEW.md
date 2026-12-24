**From the coordinator.** A second reader ran your batch e against a port of `prox.rs`; the findings are below. On branch vm/survivors-e, before you go on with batch W:

- Do every line marked must, and the eight near-triple-root mutants listed as optional: the owner wants every mutant killed, and rows that
  kill them are given. Take each killed one off the tolerated list.
- `nb_identity_root`'s `if diff < 0.0`: keep it tolerated, kind "below-error", with the true reason (the two objectives agree to the last
  bit there, 1.4e-17 apart exactly, and the platform's `ln_1p` decides the sign). No `libm::log1p` for it.
- The two further faults (the sqrt link's overflow from c about 5e153, and the lost minimum where `y/s` underflows) go to the plan as 1016,
  with the negative binomial one you found; do not fix them. No test may hold their wrong answers: use `if let Some(r)` where the review says so.
- The totals that pass through `cbrt` and `pow` need the margin on every platform: 1%.
- Take `survivors-e.txt` off this branch in the same commit.

Leave out anything you find wrong, with the reason in the commit message. One commit, then W.

---

# Review e: d7c1a4ad2 against 0ab74ae5b (glm/prox_fn_tests.rs and the list entries)

Method: nothing built. `e/port.py` is a line-for-line Python port of prox.rs on this Mac's libm. It reproduces the pasted counts
exactly (RISING, LOWER, shape totals and worsts, the per-row pass limits, EXTREME Gamma/NB1/NB1e-200/Binomial; all six EXTREME
with a correctly rounded cbrt; PASSES_ON_THE_GRID = floor(1.01 x port)).
T = crates/rheon-core/src/glm/prox_fn_tests.rs.

## Findings

- T:1532-1537, 1550 | FAILS on arm64 macOS: EXTREME NB(1e200) takes 11278 passes (limit 11254), InvGauss 13139 (limit 13129); 12 and 29 rows differ. Apple's cbrt differs from glibc's (with a correctly rounded cbrt the port gives 11254 and 13129); the built test binaries import `_cbrt` from libSystem. | Give the totals that pass through cbrt/pow a 1% margin, as PASSES_ON_THE_GRID has (or at least 11278 and 13139); Windows is untested. | must
- T:495-497 | pins a wrong answer: `solve(sqrt, 1.0, f64::MAX, 1.0).is_none()`; the root is 1.0 (prox.rs:445 says closed form for every y >= 0). `8*big_a*c*y` overflows, so the sqrt link has no step from c about 5e153 (y = 1), 1e150 (y = 1e10). | Drop line 497 (keep 498, y = 0, rightly none); record the fault or fix `poisson_sqrt_root`. | must
- prox.rs:848, 884, 1075 (no test line) | third fault, not among the author's two: where y/s underflows to 0, Gamma and NB identity take the worse minimum: eta 1e30, c 1e59, y 1e-300 returns 8.873e29, global minimum 1.0e-300 (same at eta 3, c 1, y 5e-324: 2.618 against 1e-323). | Record it as a task. | must
- T:1222-1243 | weak: all six rows return None although each has its one minimum at u = 1e-323; the test also accepts any u <= 1e-300. Its rows are all single-minimum, so it misses the fault above. | Say in the doc that the root is missed; do not offer it as a guard. | optional
- T:554-565 | expected value from the code under test: the y = 1 mirror calls `binomial_identity_zero`. | Use the bisection crossing at 1 - eta. | optional
- T:2045-2046 | weak: the tolerance can exceed the value by many orders: at a = 1e-12, y = 1, mu = 1.0000000001 the code gives -2.0e-10 for 1.0e-20 (negative deviance) and passes. prox.rs:549 calls it cancellation-safe. | State the range it holds, or use ln_1p in the code. | optional
- T:1523 | weak: 1 root in 3 is checked, by sign change only. I checked all non-lost roots and the two-minima rows of the grid: none wrong. | Check all, if time allows. | optional
- T:1929 | `.expect("a root")` on unconverged rows holds fault 1's behaviour (Some at the cap): a fix returning None would fail here. | `if let Some(r)`. | optional

## mutants_tolerated.toml

- `nb_identity_root`, `< with <=`, `if diff < 0.0` (kind "tie") | the reason is false. At its own row (alpha 0.002206750383722136, eta 453.15547054163795, c 453.1554705417244, y 0) the code gives 302.1036977 and the mutant 3.427e-4. 302.1 is the damped fallback, not a minimum (slope 121; Phi 13631 above the other). Exact Phi(u2) - Phi(0+) = +1.4e-17, not a tie, so the code is right and the mutant wrong. A test asserting 302.10369780648887 there kills it on macOS; one ulp less in `ln_1p` gives diff = -2.8e-17 and flips the code too (CLAUDE.md's libm case: a comparison at the rounding decides the outcome). | Rewrite the reason; kill with a test if `libm::log1p` is used. | must
- Killable without pinning a worse answer (arithmetic and sqrt only); all differences are at near-triple roots, whose own rounding is about 6e-6 | optional. Rows (eta, c, y), code's / mutant's relative error:
  - gamma `disc > 0.0` >= and ||: (0.7010249346452664, 0.16381198633146668, 0.07789165940502961), 5.2e-8 / 3.2e-6
  - nb `disc > 0.0 && qa > 0.0` >= and ||: alpha 1.9092129388159014, (21.851901043870832, 311.3451691041945, 2.2034667702708615), 2.8e-8 / 7.3e-6
  - ig `df(t_infl) < 0.0` <=: (0.5718451832638283, 0.046749332112183774, 0.14296129581595707), 2.2e-8 / 1.8e-6
  - ig `0.75 * eh` +: (71.79119174756677, 92502.50568634269, 17.94779793689169), 5.1e-8 / 2.8e-7

## mutants_equivalent.toml

No listed mutant differed from the code on 50k ordinary rows, 20k near-triple-root, 20k near-double-root and 60k lower-branch rows
(the bit-operation and unreachable ones by reading).
- The three `eta > 0.0` columns=[12] entries argue about the second `>` and say the solve "returns [eta] as well", which their tolerated siblings contradict (2 ulps). | Fix the text. | optional
- `((ce / s) / s) / alpha` `/` with `%` covers three mutants; "a coefficient of this size" does not fit the `% alpha` one (no difference in 20k rows). | optional

## Other

- survivors-e.txt is added at the repository root. | Do not merge it. | must
- survivors-e.txt bounds fault 1 to var_power 1.001-1.003; unconverged roots occur up to 1.0039 in random rows. | optional
- Poisson identity also returns None at c = f64::MAX (`2*c` overflows); no test holds it. | optional
- Production change: only prox.rs:1271-1273, the cfg(test) `mod fn_tests`. docs/TESTING.md counts (597; 146 in 141) match the files.
