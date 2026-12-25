# Review r, batch DL: 0537382eb..b4d4a1335 (glm/prox.rs, 171 mutants)

By git only; nothing built, no mutant run. The range also holds batch CU (level.rs, curvature.rs), unchanged since REVIEW-r-cu.md and not read again. Read whole: prox_bracket_tests.rs,
`prox_root`, `prox_root_bracketed`, `poisson_identity_root`, the 12 new entries. The bisection and Newton's loops were replayed in Python (last3/dl*.py) over 4.5 million rows, a third of them
for the bisection's mutants.

## Must
1. scripts/mutants_tolerated/rheon-core-glm.toml, `slack`, `1.0 + l.abs()` to `1.0 * l.abs()` ("no row loses its root") | false: near `ln u = 0` the mutant's slack is 0 and the bracket's own
   rounding refuses the row. `prox_root_bracketed(-1e17, 1e17, 1.0)`: the root is 1; the original gives 1 (to 2e-16), the mutant `None`. Also a = -3.220209436947793e16, c = 3.211415923655596e16,
   m = 2.7103650202102885: root 0.99899161794482845, mutant `None`. With roots drawn near 1, 20,305 of about 435,000 direct calls lose theirs. Through `prox_root` it was seen only at m
   under 0.003 (a power past 340). Change: a test on the first case (1e-12 is wide enough), and delete the entry.
2. same file, the two entries on `ROOT_ROUNDING * (1.0 + m) * mu` ("at most 6 (1 + m) ulps") | the size is false: 20.7 (1 + m) ulps in 616,000 rows of the entry's own range; for one, eta =
   -6.27298634439238e19, c = 9.924050549652914e-22, y = 688147.4634293946, m = 1.7294029574261074 gives 14.6. The conclusion holds in that range (no row differs). With c, eta and y to e^200
   the steps reach 64 and the mutants part, by at most 6e-14 in ln u. Change: state 21, and the e^200 figure.
3. BRIEF.md, caught-dl.txt, survivors-dl.txt and strip_tests.py are still at the root of the branch | delete before the merge.

## Optional
- the two `/` entries at column 71: "at m under 0.01" is under about 0.02 (seen at 0.017). The 1.2e-13 holds (1.14e-13).
- `hi - lo >` to `>=`: "at most 6e-16" was 3.3e-15 here (3e-14 to e^200); still rounding.
- `a_step_at_the_roots_rounding_is_a_few_ulps` holds a constant to a band of 4 to 1024 ulps; it states no behaviour of a root.

## For the coordinator: a limit of the crate, not of the batch
At m under 0.003 (Tweedie power past 340, power link) and `c` near `-a`, both past about 1e13, `prox_root_bracketed` refuses rows that have a root: the bounds' rounding is `eps ln(c) / m`, past the
1e-12 of slack. Example: eta = -2.3374457906934937e35, c = 2.3374249412196015e35, y = 0, m = 0.0029216718703932486: root 0.996951674964, `None`. The row then teaches nothing. No test pins it.

## The other entries, judged true
- Equivalent, `mid <= lo || mid >= hi` to `&&`: a midpoint rounds onto an end only between adjacent doubles, whose gap is at most `eps |lo|`, or `eps` under 1; the loop has stopped by then.
- `prox_root`'s stop in `u`, columns 58, 76 and 65: no row differs, 1 million of them aimed at m from 20 to 1e13. `lo.abs()` `*` to `/`: none differs. `f(mid) <`: 1.6e-11 at most; at 60 digits
  the two forms are off by 2.7e-12 and 2.6e-12 on the worst row of 600,000.

## Recomputed (mpmath; 28), all agree
The 21 roots at m = 1; the four near 1e150 and 1e-150; the three Poisson roots at 700 digits.

## Checked and fine
- Production: one `#[cfg(test)] mod` block for this batch. No behaviour can move. No expectation comes from the code; no test pins a wrong behaviour.
- Platform: the 4-ulp bound holds with every `exp`, `ln` and `powf` off by an ulp at random (worst 1.5 eps in 4,000 draws). The halvings' bounds (20, and 40 to 64) have room.
- Counts: 2427, and 900 in 861, agree with the files. No duplicates; columns right. Names and comments that do not state the behaviour: 0.
