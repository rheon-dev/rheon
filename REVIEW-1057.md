# Review of PLAN 1059 (`hmm`) and PLAN 1057 (`dist_fit`), refs/vm/fix-968 at a06c95faa

Reviewer: Fable, high. Read by git only; no build, no cargo. Checks of my own are
Python (mpmath 40-50 digits, scipy) in this folder; each script is named beside
the finding it supports. Line numbers are the branch's files at a06c95faa.

## Verdicts

- **1059: right. Merge.** No "must".
- **1057: the new sum is right and the walk is sound. Merge after four "must"s**,
  none of them in the walk's arithmetic: three are about what
  EXCEPTION-1057.md and the CHANGELOG say, one is a task to file.

## What I derived and checked

**hmm.** `ξ(k,l) = p_k Π_kl f_l / Σ_{k',l'} p_k' Π_k'l' f_l'`. A state with
`p̃_l = Σ_k p_k Π_kl = 0` has every term 0 in numerator and denominator, so any
positive scale of `f` gives the same `ξ`; the scale must be chosen so the
reachable terms survive, which is the largest density among `p̃ > 0`. The
cap at 1 only keeps `0 · e^{+big}` from being `0 · inf`. `z ≥ p̃` of the scaling
state, and that `p̃ > 0` is the same float products `read_into` summed
(hmm.rs:1814-1817 against 2175), `self.p` and `work.pi` untouched in between,
so the removed `z > 0` cannot fail. `hmm_check.py`: PLAN's case (means 0, 1,
1000, rows [.5, .5, 0], x = 1000) old sum 0, new within 2e-17 of the 50-digit
joint; under 745 nats old and new agree to the last bits.
`sw_forward_backward` (switching.rs:1494-1512): `f = 0` for a regime out of
reach is exact in both passes, since `Σ_i α_{t-1}(i) β_{t-1}(i) ∝ Σ_j p̃(j) f(j)
β(j)` uses the same `f`; the log-likelihood keeps its definition.

**dist_fit.** `I_h = Σ_k P_k g_k g_kᵀ`, `g_k = ∇ln P_k = E[s | bin k]`. Past
the walked bins `Σ P_k g_k g_kᵀ = ∫ s sᵀ f − Σ P_k Cov[s | k]`, so `past_edge`
over-counts by a positive semi-definite term; the matrix stays positive
definite and its determinant is not understated.
- `truth_mp.py`: ten of the table's rows (lognormal, weibull, gamma to shape
  1e6) recomputed from `Σ (∇P_k)(∇P_k)ᵀ / P_k` in 40 digits, written
  independently: all agree to 1e-9 or better (the table's θ carry 17 digits).
  **The expected values are true and are not the code's.**
- `port.py`, `run_table.py`: a Python port of `positive_lattice_info`,
  `walk_from_mode`, `past_edge` with bins evaluated independently. It
  reproduces the commit's figures on all 72 rows (walked rows ≤ 1.2e-5, most
  ≤ 1e-9; 2.2.0's sum off by factors up to 1e39).
- `sweep.py` (3,400 random laws over the three boxes, step 1e-5 to 30 of the
  scale; 1,170 of them walked), `edges.py` (box edges: s = 1e-4 and 50, c = 0.02 and 1e4, a = 0.02
  and 1e6): walked entries ≤ 1.2e-5 everywhere but the one regime of finding
  O1. A law inside one bin gives the zero matrix, which is the truth.

## 1059, findings

1. **hmm.rs:2165-2170, switching.rs:1494-1505. Optional.** A residue of the
   same fault, older than this change: the scale is the largest *density* in
   reach, the posterior's is the largest *chance times density*
   (hmm.rs:1822-1835). Where the best-fitting state in reach has a subnormal
   chance (`p̃ < 1e-316`) and another's density is over 745 nats lower, that
   other's count is 0 though the posterior gives it up to 0.32
   (`hmm_check.py`: p = [1, 5e-324], Π = I, logf = [−745.2, 0]: counts off by
   0.319; at 1e-310 by 2e-14). Needs two rows over 700 nats apart in opposite
   directions and a transition of exactly 0. Cure, exact and with no `exp`:
   `ξ(k,l) = post_l · p_k Π_kl / p̃_l` from the read's own posterior; same
   script, error ≤ 1e-14 in every case. It moves every `hmm` count by last
   bits, so it is a task of its own under rule 5 (b), not for this commit.
2. **hmm/tests_reach.rs:55-87. Optional.** Both sides of `p̃ > 0` and of 745
   nats are tested, and the expected joint is formed in logs from inputs, not
   from the code. Not reached: the stabilized call site (hmm.rs:2236; the
   function is shared, the site is not exercised with a state out of reach),
   and a state out of reach that is *behind* (means `[0, 1, x]` at row `x`
   put the third ahead in every case).
3. **hmm.rs:1711 against switching.rs:1503. Optional.** `hmm` refuses a row
   when a state out of reach has a non-finite density; the regression's start
   now passes over it. Unreachable in practice (needs a distance near 1e154);
   one sentence in `count_transitions`' doc would say which is meant.
4. Edge cases asked: weight 0 returns before the counts (hmm.rs:2065, 2213); no
   state in reach is not read, tested; a state left for ever keeps a column of
   exactly 0, asserted (hmm/tests_reach.rs:77-80). CHANGELOG 1607-1618 is true.

## 1057, findings

### Must

**M1. EXCEPTION-1057.md:16-17 and CHANGELOG.md:1632-1633: "where the first 81
bins hold the law every number after is as it was, to the bit" is false for
the gamma.** gamma.rs:308-309 changes the panels of `gamma_positive_bin_gl`,
which every row's `eval` runs, not only the information. The count changes
where shape > 64 and the bin is over 4 spreads wide, whatever the level: mean
20, sd 0.2, step 1 has the law in bin 20 and reads 2 panels where 2.2.0 read 1.
`gamma_panels.py`, score of the bin holding the law, 2.2.0 against a fine
quadrature: 1e-3 of itself at 5 spreads, 3% at 6, wrong sign and size from 8
(a = 1e4, 10 spreads, centred: exact −1.26e-4, 2.2.0 +1.18). The new count is
right to 1e-8. So a saved gamma state there continues differently, to the
right values. Cure: say so in both texts, with these figures; no code change.

**M2. EXCEPTION-1057.md:30-33 ("For the owner") and CHANGELOG.md:1638-1641
leave out the commonest fits that move.** A law that starts at `floc` and is
wider than 81 steps took 2.2.0's wrong sum too, and those fits ran.
`old_wide.py`, 2.2.0's entries over the exact ones: exponential at scale 1,
step 0.003 to 0.05: scale entry 1.31 to 1.38, 0.45 to 0.57 in the Loewner
sense; weibull c = 0.8: 1.2 / 1.8 / 1.34; lognormal s = 1.5: off-diagonal 3 to
30 times. At step 0.16 the gamma is within 1e-3. The new sum is within 8e-6 on
all of them. Waiting times recorded to a hundredth of their mean are this
case. Cure: name it in the owner's words and under "What moves".

**M3. EXCEPTION-1057.md:35, "May that record be renewed?", asks for the wrong
cure.** `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
(crates/rheon-core/tests/state_fixtures.rs:1994-2000) holds
`v75/dist_fit_gamma_resolution`, 2.2.0's own state, to the *current* file's
bytes. Renew the current file by 3e-8 and that check fails in its place (read,
not run). The cure with a precedent is the forty-eighth exception's
(`PER_NODE_INFORMATION`, state_fixtures.rs:1185, 4135, 5494): keep the file as
committed, hold what this build writes within a measured bound of it (3e-8
measured on one parameter; measure every double, the information's entries
too, and round up), and let `still_holds` leave it at a regeneration. The move
cannot be avoided for nothing: the start's search ends where the likelihood
stops rising at the rounding, which fixes θ to about √ε, and its path now
passes correct information; only keeping the wrong sum inside the start would
hold the old endpoint. It is the 102nd exception on this branch (CLAUDE.md
there counts 101).

Wording I would put to the owner:

> Fits of a lognormal, gamma or weibull to rounded numbers were wrong in 2.2.0
> wherever the distribution did not lie within the first 81 rounding steps
> above its lower bound. Far above it (prices near 100 that move by 1) two
> families gave no answer and the third kept its first; for wide data that
> starts at the bound (waiting times recorded to a hundredth of their mean) the
> fit ran on information 20 to 40% off. Both are cured, saved models included:
> they load unchanged, go on to the bit where 2.2.0 was right and move to the
> right fit elsewhere, and a gamma whose step is over four of its spreads reads
> each row more finely. One reference model trained again from nothing now
> ends 3e-8 from its record; may that one check be held to "within 1e-7 of the
> record", the record kept as it is, as for the forty-eighth exception?

**M4. The frozen checks are not reported on a06c95faa.** Its message reports
"dist_fit's unit tests" and says clippy, the Python files and the extended
suites are to follow; golden and both `state_fixtures` are reported only in
baa76c786's message, with 1057 unfinished in the tree, and
`tests/test_released_state.py` (2.2.0's own files) nowhere. "One stored
reference model" is a claim about all of them. Cure:
`quick.sh --extended` and the lints on the final sha, and the list of what
fails, before the text goes to the owner.

**M5. gamma.rs:309, the clamp at 16 panels: file a task.** Past about 64
spreads a bin the fix is undone. `gamma_panels2.py`: a = 1e5 or 1e6, the law
inside one bin 300 spreads wide, score ±12 to ±1,000 where the truth is 1e-9;
at 100 spreads up to ±0.3. In the box this is a mean within about 16 steps
of `floc` with sd under 1/64 of a step. 2.2.0 had it from 8 spreads, so this
is no regression, but it is the fault the commit names, left in part. Cure:
clip the bin to the law's bulk (±12 spreads about `ln a` in `u`, or 40 nats
below the larger edge where the bin is in a tail) before the panels are cut,
so 16 always resolve it. The left bin's `[a + 1, zb]` piece (gamma.rs:424)
needs the same.

### Optional

**O1. lattice.rs:569-572, 604: the left remainder reaches `floc`, where
`h / x` is not small.** The doc's "a side is left unfinished only where …
`h / x` is under 1/80" holds on the right alone. For a gamma or weibull of
shape 1.05 to 1.5 whose mode is 81 to 200 bins up (bin 0 holds over 1e-4, so
the bins are summed), bins 0 to mode − 81 are the continuous integral, bin 0
among them. `left_side.py`, `edges.py`: entry error 1e-4 to 3e-4, 7e-4 in the
Loewner sense, against 4e-7 with the mode exactly 80 bins up. That is 15 times
the stated 2e-5, and equal to what the continuous form serves next door at
`f0 < 1e-4`, so no jump and under the module's own 0.5%. Cure: sum the lowest
8 bins one by one and integrate the rest (error then about 1e-6), or correct
the sentence and add such a row to the table at its own bound.

**O2. The cost is the incomplete gamma, not the walk.** `pq_cost.py`: at
a = 1e6 one walk reads 16 edges, each twice, up to 7,300 series terms an
edge below the mean: 83,000 iterations a row against about 15,000 for the row's own
likelihood. At a = 1e4 it is 9,300, at 100 it is 1,200, which is why only the
shape at the box's edge is dearer. A division a term, so a release build will
not shrink it much: state a release figure. Proportionate for a corner that
served nothing, but not needed. Cheaper, same quantity: (a) in walked bins
take `ln P` from the Gauss-Legendre sum `eval` already forms (within 1e-8 at
≤ 4 spreads a panel, `gamma_panels.py`; the walk is new, so no saved value
moves) and call no `gamma_pq`; (b) or pass each inner edge's `(F, S)` to the
next bin, exact and half the calls. (c) `gamma_pq` going to Temme's expansion
first at a large shape would also cut the row's own 191 µs; it moves outputs
by last bits everywhere, so it is a task.

**O3. lattice.rs:622-641: `past_edge` has no cap, and a left edge below
`floc` ends by a NaN.** With the mode exactly 80 bins up the edge is `−h/2`,
`log` gives NaN, every node is refused and `!next.is_finite()` returns: right,
by accident, and untested. I found no input that loops long (panels ≤ about
50 on every path I could reach), but every other loop in the module is
bounded. Cure: `if edge <= 0 { return }`, a cap of some thousands of panels,
and a table row with the mode 80 bins up.

**O4. The switches.** `switches.py`.
- 81 bins (lattice.rs:538): the kept sum drops a tail of 1e-7, the walk
  1e-12. Jump at the same law ≤ 1.6e-4 (Loewner) for lognormal, gamma, and
  weibull to steps of 1 sd; weibull at 3 sd: 4.5e-4 of the shape entry, 3.5e-3
  Loewner. A stream of level about 80.5 steps less 5.2 sd (whole numbers near
  75 with sd 1) sits on it. It moves the next step's metric and `C_T` by that
  share and back; no discrete outcome reads it. Keeping the old sum there is
  right: it is what holds 2.2.0's states to the bit.
- 0.15 (lattice.rs:36-39): "under 0.5%" measures 0.37% to 0.76% (weibull
  0.65 to 0.72% at every level, lognormal 0.67% at level 3). Unchanged by
  this commit; the comment's figure should be the measured one.
  `the_information_moves_smoothly_with_the_level` (lattice/tests.rs:204) allows 0.05
  and would not see either.

**O5. Tests.** Both sides of the 81-bin switch are counted (lattice/tests.rs:148). Not
asserted: that a left and a right remainder ran, the mode exactly 80 bins up
(O3), the gamma kernel on both sides of 4 spreads on its own (the table
reaches it only through the h = 10 rows at shape ≥ 1e4), and any 2.2.0-form
state in the walked regime (the 27 states were a script's). The message says
73 cases; the table has 72.

**O6.** EXCEPTION-1057.md and NEXT-1076.md at the root are not for `main`;
1057 and 1059 are still open boxes in PLAN.md on the branch.

## Not verified

The stream figures (first served row 58 to 90, within 1% of scipy, the 27
saved states) and the dev-build timings: they need a build. The Rust kernels'
rounding is covered by the worker's own run of the 72-row table, whose values
I confirmed.

## What to do (the coordinator)

After 1076, or now if 1076 is at a stopping point:

- 1059 is accepted as it stands. Its optional 2 and 3 are worth the minutes. Optional 1 is filed as PLAN 1081, for later.
- 1057: M1 to M4 as written. M3's bound is measured over every double of the file. Do M5 too, in this change: the same exception then
  covers it, and the gamma is asked about once. Tests on both sides of the clip.
- O1 (sum the lowest 8 bins), O2 (a) (`ln P` from the Gauss-Legendre sum in walked bins, no `gamma_pq`), and O3: do them. O4: correct
  the comment's figure only.
- Rewrite EXCEPTION-1057.md with the reviewer's wording for the owner, brought up to what is then true. The exception's number is
  given at the merge. Leave the frozen file as it is.
- Then `quick.sh --extended`, clippy, golden, both `state_fixtures` and `tests/test_released_state.py` on the final sha, with the list of
  what fails. "Done: 1057 review" in the message. Delete this file in the last commit.
