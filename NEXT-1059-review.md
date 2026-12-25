# 1059 and 955: the final review

The filter's counts and the t's distribution function are right as they stand. To do, from the review below:

- **M1, code, before 2.3.0**: `sw_forward_backward` still reads a four-row case wrongly. Take the form given (forward as `read_into`, backward by Kim's identity), test first with the reproducer, seen to fail, in both classes ("zeros", "tiny"). It was not compiled, so check the derivation as well as the code. If a current-schema fixture of a switching `hmm` that waits to start moves, regenerate that one and say so: the model is in no release.
- **M2, M3, M4, M6, O1, O2, O5, text**: as given. EXCEPTION-1059.md goes, as does NEXT-1059.md: the coordinator needs no numbered exception for 1059. State in the CHANGELOG that every release from 1.0.0 has the fault, and that a saved model counts such rows from its load on.
- **M5** is filed as PLAN 1120, for after 2.3.0: name it in the CHANGELOG's 955 entry by its mechanism, not its number, as what is still wrong at enormous shapes.
- **M7**: name the three mutants of `hmm`'s step and the test that catches each in the commit message.
- O3 and O4 are yours to choose.

Do this before the closing run of the seeding, as commits of its own. Delete this file at the end; "Done: 1059 and 955" when the touched modules' tests, the fixtures, clippy and fmt pass.

---

# Review of PLAN 1059 and 955 on `refs/vm/fix-967`, d41a4891e..cf680eaa2

Fable, 2026-12-25. By reading and by Python; no Rust built or run. Scripts and outputs are in this
folder. The Python ports were held to what a build gives where one was at hand: the filter's port
(old form) gives the installed pre-cure build's `predicted_*` to the bit on nine rows
(`build_check.py`); the beta port (old form) gives its `special_betainc` to the bit on 82% of
20,000 points, within 4 ulps on 97%, the rest within 9e-13 (the `libm` crate against the
platform's). The start's pass has no build to compare with: its port passes the worker's 30 test
cases in the new form and fails 17 in the old (`fb_worker_cases.py`), as the Rust is said to.

## Verdicts

| | |
|---|---|
| 1059, the filter's counts (`learn_counts`) | **Right.** Take it. |
| 1059, the start's pass (`sw_forward_backward`) | **Better, not cured.** A four-row case is still read wrongly (M1). |
| 1059, the owner's text and the CHANGELOG | Three statements to correct (M2, M3, O1, O2). |
| 955, the t's CDF (`FAR = 40`) | **Right.** Take it. One sentence of its CHANGELOG entry is not shown (M6). |
| 955, the incomplete beta's front | **Right** for what it claims (shapes of some hundreds). Its CHANGELOG figures need work (M4), and the function at enormous shapes, the task's title, is still wrong (M5). |

## 1. PLAN 1059

### The joint, from its definition

`ξ(k, l) = P(S₋ = k, S = l | x₁..ₜ) = pₖ Πₖₗ fₗ / Σₖₗ pₖ Πₖₗ fₗ`. With `p̃ₗ = Σₖ pₖ Πₖₗ` the sum is
`Σₗ p̃ₗ fₗ` and the posterior is `P(l | x) = p̃ₗ fₗ / Σ`, so `ξ(k, l) = P(l | x) · pₖ Πₖₗ / p̃ₗ` where
`p̃ₗ > 0`, and 0 where `p̃ₗ = 0` (every `pₖ Πₖₗ` is then 0). The new form is that identity. Its sum
over `k, l` is `Σₗ P(l | x) = 1`, so a row adds its weight. The online switching step
(`sw_update`'s `r(i|k) = pᵢ Πᵢₖ / p̃ₖ`) already uses it.

### The cases asked for (`hmm_check.py`, `hmm_check.out`)

- **Rows whose joint is a normal double keep their bits.** By the code: `z >= MIN_POSITIVE` takes
  `*a += weight * j / z`, the old expression, with the same `scaled`, `joint`, `z`. In 7,117 such
  rows of 1,500 random chains (2 to 4 states, exact zeros, tiny chances, decay, weights from 1e-100
  to 1e100) the port's old and new counts are the same doubles in every one.
- **The switch is on the right side and the forms do not jump.** `z ≤ max` of the reachable scaled
  densities, so a normal `z` has every term within `2^-1075` of its value: an error of `2^-53` of
  the joint. Measured across the threshold (x at a third state's mean, the mean swept):

  | nats | z | form | old err | new err | \|new − old\| |
  |---|---|---|---|---|---|
  | 707.6 | 2.4e-308 | joint | 2.3e-16 | 2.3e-16 | 0 |
  | 708.0 | 1.6e-308 | posterior | 2.5e-16 | 6.7e-17 | 2.2e-16 |
  | 714.4 | 2.7e-311 | posterior | 7.0e-14 | 6.5e-17 | 4.9e-14 |
  | 722.0 | 1.4e-314 | posterior | 3.8e-10 | 6.3e-17 | 2.7e-10 |
  | 745.0 | 0 | posterior | 0.55 | 5.8e-17 | 0.39 |

  (errors in units of `ξ`, against the definition in mpmath at 60 digits.)
- **One reachable state; all reachable densities subnormal or 0**: the posterior form, right to
  2e-16 in 587 such rows; the old build dropped 573 of them whole.
- **Weight 0**: both steps return before `learn_counts`; counts and filter unmoved (rule 9).
- **Decay, `params`, the stabilized step, the priors**: none is touched. The counts age before the
  read as before; `eff.t` gates the call as before; the prior enters only through `Π`. There is no
  sticky prior in the model.
- **A predicted chance that is itself subnormal**: `pₖ Πₖₗ / p̃ₗ ≤ 1` (no overflow), and its sum over
  `k` is 1 because `p̃ₗ` is the exact sum of the same subnormal products. The split between the
  `k` is as coarse as the products are, which is what the old form had too (`p = [½, ½]`,
  `Π·₁ = [5e-324, 1e-323]`: both forms give `[0, 1]` for `[⅓, ⅔]`). A `pₖ Πₖₗ` under the least
  double is 0 to the filter and so to the counts: the two agree, which is the point.
- **The owner's table**: old `0.5 0.4878 0.4845 0.4852 0.4852`, new
  `0.5 0.4878 0.4845 0.5424 0.6308`; the recursion in mpmath at 60 and 120 digits
  `0.5 0.487754 0.484472 0.54238 0.630819`. True as written.

### M1 (must, before 2.3.0; it need not hold these commits). The start's pass still reads rows wrongly

`sw_forward_backward` scales each row's densities about the largest density (of all regimes, or
after the change of the regimes with `reach > 0`). A regime the chain can be in *with small mass*
still sets that scale, and a regime 745 nats under it gets a density of exactly 0, although its
filtered mass (`ln p̃ + ln f` about the largest *term*, as `read_into` forms it) is a normal double.
`ROOM` does not see it: the row's `z` is the small mass, not 0.

Reproducer (`fb_repro.py`; two regimes that alternate, intercepts 0 and 40, unit variances):

```
counts [0, 10, 10, 0], transition_prior = 0      (Π = [[0, 1], [1, 0]])
coef [0, 40], var [1, 1], ys [25.73, 39.95, 29.5, 14.0], weights 1, 1.5, 2, 2.5
```

Two paths have mass: regimes `1 0 1 0` (ln likelihood −1057.31) and `0 1 0 1` (−1108.51). By the
paths: rows' weights by regime `[[0,1],[1.5,0],[0,2],[2.5,0]]` (to 1e-22), transitions
`[0, 3, 4, 0]`, `ll = −1057.31`. The port of cf680eaa2 gives `[[1,0],[0,1.5],[2,0],[0,2.5]]`,
transitions `[0, 4, 3, 0]`, `ll = −1108.51`: every row in the other regime, the evidence 51 nats
low. (The old form gives the same and drops a row's transitions.) At row 2 the first regime has
`p̃ = 1` and a density 798 nats under the second's, whose `p̃` is `e^-229`: its filtered mass
`e^-569` is formed as `1 · exp(−798) = 0`.

Over 4,000 random sequences with exact zeros and rows up to 1e6 nats deep (`fb_check.py`, class
"zeros"; against the definition in mpmath, every path's mass exact):

| | old | cf680eaa2 | proposed |
|---|---|---|---|
| gave the fit up | 714 | 0 | 0 |
| NaN in the expectations | 42 | 0 | 0 |
| wrong by over 1e-9 with every filtered mass a normal double | 8 | 2 | 0 (worst 1.2e-14) |
| a row's transitions dropped | 13 | 2 | 0 |
| transitions' sum not the rows' weight | 23 | 9 | 0 |
| wrong by over 1e-9 in all | 24 of the 3,286 it read | 315 | 301 |

The last line's remainder are sequences where a filtered mass or a predicted chance is under the
least double: the online filter loses those too, so a pass that agrees with the filter is right
to lose them.

With tiny positive transitions as well (class "tiny", which `transition_prior=0` reaches through
the fit's own expected counts): cf680eaa2 gives NaN expectations in 4 of 4,000 (`most = 0`, then
`0/0`), drops transitions in 12; the proposed form does neither. Also: with zeros and no gap over
300 nats the backward rescale fired in 11 of 1,500 and moved bits in 3, so "every other row keeps
its bits" does not hold for the start (it need not: see M2).

**The cure, from the definition** (port: `forward_backward_kim` in `hmm_port.py`): forward as the
filter's read; backward by the same identity as `learn_counts` and `sw_update`,
`ξₜ(i, j) = γₜ(j) αₜ₋₁(i) Πᵢⱼ / p̃ₜ(j)`, `γₜ₋₁(i) = Σⱼ ξₜ(i, j)` (Kim's smoother; it follows from
`P(Sₜ₋₁ | Sₜ, y₁..ₙ) = P(Sₜ₋₁ | Sₜ, y₁..ₜ₋₁)`). No density, no `β`, no `ROOM`, no `xs`, no row that
can be dropped; it loses only what the filter loses (a chance under the least double).

```rust
// forward: each regime's `ln p̃ + ln f` about the largest, as `read_into`
let mut reach = vec![0.0; n * k]; // p̃ₜ, kept for the backward pass
let mut terms = vec![0.0; k];
for (t, r) in held.iter().enumerate() {
    self.transition_at_into(r.exog, 1.0, &mut work);
    pis.extend_from_slice(&work.pi);
    for l in 0..k {
        let mu: f64 = /* as now */;
        let p: f64 = prev.iter().enumerate().map(|(i, p)| p * work.pi[i * k + l]).sum();
        reach[t * k + l] = p;
        terms[l] = if p > 0.0 { p.ln() + log_normal(r.y, mu, var[l]) } else { f64::NEG_INFINITY };
    }
    let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return None;
    }
    let mut z = 0.0;
    for l in 0..k {
        alpha[t * k + l] = (terms[l] - top).exp();
        z += alpha[t * k + l];
    }
    // Also refuses a NaN.
    if z.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    ll += top + z.ln();
    for l in 0..k {
        alpha[t * k + l] /= z;
    }
    prev.copy_from_slice(&alpha[t * k..(t + 1) * k]);
}
// backward: γₜ₋₁(i) = Σⱼ ξₜ(i, j), ξₜ(i, j) = γₜ(j) αₜ₋₁(i) Πᵢⱼ / p̃ₜ(j)
let mut g = alpha[(n - 1) * k..].to_vec();
let mut next = vec![0.0; k];
for t in (0..n).rev() {
    let r = &held[t];
    for l in 0..k {
        add_stat(&mut stats[l * dl..(l + 1) * dl], r.z, r.y - y0, r.w * g[l]);
    }
    let before = if t == 0 { &uniform[..] } else { &alpha[(t - 1) * k..t * k] };
    let pi = &pis[t * k * k..(t + 1) * k * k];
    next.iter_mut().for_each(|v| *v = 0.0);
    for j in (0..k).filter(|&j| reach[t * k + j] > 0.0) {
        for i in 0..k {
            // The quotient first: at most 1, whatever `p̃` is.
            let xi = g[j] * (before[i] * pi[i * k + j] / reach[t * k + j]);
            trans[i * k + j] += r.w * xi;
            next[i] += xi;
        }
    }
    // Its sum is 1 but for rounding; divide by it so n rows do not carry n roundings.
    let s: f64 = next.iter().sum();
    for (o, v) in g.iter_mut().zip(&next) {
        *o = v / s;
    }
}
```

Not compiled. It passes the worker's 30 cases in the port, and the reproducer. It moves the bits
of every start; the Markov-switching `hmm` is in no release, so no released state is owed them,
but a current-schema fixture of a switching `hmm` saved before its start, if there is one, would
go on otherwise: check before it lands. The test to add is the reproducer above, in
`the_starts_pass_reads_rows_likeliest_where_the_chain_cannot_go`'s form (its path enumeration is
the oracle).

### M2 (must, text). The Markov-switching `hmm` is in no release

`v2.2.0` has no `hmm/switching.rs` and no `sw_forward_backward`; the CHANGELOG adds "`hmm` takes a
target" under `[Unreleased]` → Added (line 1367). So:

- `EXCEPTION-1059.md`, "The start of a Markov-switching `hmm` … A state saved while it waits to
  start can so start from another fit; one that has started does not move by this": no released
  state can be one. Use: *"The start of a Markov-switching `hmm` (`target`) is changed too; it is
  in no release, so no saved state of it is owed anything."*
- CHANGELOG, the sub-bullet "The start of a Markov-switching `hmm` (`target`) gave up its fit at
  such a row and counted a solve failure; it now reads the row" stands under "In 2.2.0 as well".
  Move it into the Added entry for the target, or begin it *"New in this release, the start of a
  Markov-switching `hmm` …"*. After M1's cure it should say what the pass does, not what it gave up.
- The later commit 3d0204fae (outside this review; read for these lines only) adds under "A model
  saved by 2.2.0 or earlier": "A Markov-switching model saved while it waited to start can start
  from another fit; one that had started is not moved." Delete it: 2.2.0 saved no such model.

### M3 (must, text; the owner should hear it). Every release's `hmm` has the fault, not 2.1.0 and 2.2.0 alone

`*a += if z > 0.0 { weight * j / z } else { 0.0 }` is at `hmm.rs:797` of v1.0.0 and in every release
since (one site to 2.0.0, two from 2.1.0), with `transition` and `transition_prior >= 0` there from
1.0.0. Schemas 61 to 75 all load. `EXCEPTION-1059.md`, "Which released states": use *"`hmm` states
of every release, 1.0.0 to 2.2.0, whose chain has a transition of exactly 0."* The approval on
record names 2.2.0; the mechanism and the alternative are the same for the older files.

### O1 (optional, text). "It needs a transition of exactly 0" is a little narrow

The condition is the joint's sum under the least normal double, which needs the likeliest state's
predicted chance under `2.2e-308`: an exact 0, or a count on its way there (under
`transition_prior=0` and decay a count no row renews passes through the subnormals for 52
half-lives before it is 0). Such rows move too, by the rounding of those products. Add to both
texts: *"or one under the least normal double, `2.2e-308`"*.

### O2 (optional, text). "Every other row keeps its bits"

Use the exception's own wording in the CHANGELOG: *"Every row whose joint is a normal double keeps
its bits."* It is a statement about the filter; nothing of the kind is owed or true for the start.

### Tests (1059)

- A test on each side of each condition: `z >= MIN_POSITIVE` (703 nats against 722, 745, 760,
  499,000; the bits test at 699 and under); `pred[l] > 0` (the closed third state against the
  other two); forward `z < ROOM` and backward `gs < ROOM` (rows at the third regime against rows
  at 0.2 and 0.5; `stays` against `leads_out`). Enough. No case sits just above `ROOM` with an
  unreachable top (a third of about 26, 312 nats): optional.
- Expected values: `forward` is the recursion in logarithms, written in the test; the start's are
  every path's likelihood; one by hand. `a_joint_in_the_doubles_keeps_its_bits` forms its expected
  bits from the model's own `transition()` and `log_densities`: it pins the form, which is what it
  says; the evidence against 2.2.0 itself is the saved file in 3d0204fae (not reviewed, its six
  constants not checked: its `precision_prior=1e-9` is not in my port).
- The old code at 722 nats is off by 3.8e-10 of the row's weight, over the test's 1e-11: the
  stream test does fail on it there, not only at 745.
- Not in the range: the commit message naming the three mutants of `hmm`'s step that the tests now
  catch (the brief asks for the lines).

## 2. PLAN 955

### The t's CDF: right

`cdf` under `η < 1e-5` returned NaN from `|z| ≥ 9.2e43` (`3x⁷` past the largest double, then
`∞/∞`); it is now 0 or 1 from 40. Checked (`t_check.py`): the tail at 40 is `e^-798.3` at
`η = 9.99e-6`, the heaviest, and is under half the least double from about 38.7; of 100,000 draws
of `|z|` in `[40, 1e46]` the 4,617 that moved are all from `9.3e43` up (NaN to 0 or 1), and old
and new are the same double at 38 to 39.5. The twelve `MPMATH_TAILS` are right to 8e-17 (the central mass by its series of
positive terms at 800 and 1,600 digits, and quadrature of the density to 2e-6 at 30 and 37, 5e-25
at 10). Both sides of the cut are tested (37, 40). `x⁷` "at about `1e44`" is right; the commit
message's `3e85` is not, and is not in the text.

- **M6 (must, text).** "The fit does not change": the continuous fit never calls `cdf`, but under
  `resolution` `t_fit::eval_lattice` and `info_lattice` pass `student_t::cdf_sf` to
  `lattice::interval_eval`, which calls it at the interval's ends. A row that far out with
  `resolution` set gave the fit a NaN there and now gives 0 or 1. Either show it moves nothing, or
  write: *"Without `resolution` the fit does not read the distribution function and does not
  change."* Not checked by me: `withheld_reason="infinite"`.
- O3 (optional, docs): the module's "whose error is of order `η⁴`, below `10⁻¹⁷` there" is the
  centre's. In the tail the expansion's value is off by 4.8e-9 of the tail at 30 and 3.8e-8 at 37
  (`η = 9.9e-6`), which is why the new test's bound is 1e-6. Older than this change.

### The incomplete beta's front: right for what it claims

The new condition is a subset of the old (`powers` normal implies both powers normal, each being
at most 1) and returns the same expression, so a value moves only where `xᵃ(1−x)ᵇ` is a nonzero
subnormal and `1/B` brings the product back to a normal double. There the old value had as few
digits as the subnormal, and the log form has about `(a|ln x| + b|ln y| + |ln B|) ε`.

Against mpmath (`grid_ab.py`; the series of positive terms at 50 and 100 digits, the continued
fraction in mp agreeing with it to 1e-47 by another algorithm; mp's own `betainc` is *not* a
reference here: at 60 digits it gives 0 and 1.75e-63 for the test's cases 4, 6 and 2):

| grid | points | moved | worst old | worst new |
|---|---|---|---|---|
| A: shapes 0.05 to 139 | 5,078 | 78 | 1.5e-13 | 1.5e-13 |
| B: shapes 140 to 2,000 | 5,924 | 382 | 0.35 | 1.004e-12 |

Each grid has both sides of every switch (powers normal 5,872, subnormal 919, zero 4,211; product
form 5,840, log form 5,162; lower side 6,170, upper 4,832; `x` under and from ½; `a + b` under and
over 20; the switch point and its two neighbours; both sides of the powers' underflow by
bisection). `x = 0` and `1` are exact by the code. The ten `MPMATH_BETAINC` constants are right to
9e-17.

- **Ordinary shapes' bits**: kept wherever the value is over about `2.2e-308 / (a B(a, b))`:
  `7e-308` at (2, 2), `1.5e-297` at (20, 20), `1e-249` at (100, 100), `1e-225` at (140, 140),
  `3e-9` at (500, 500). Below it they move, at any shapes with `1/B > 1`. In grid A the 78 moved
  values are all under `2.7e-226`, and there the log form is the *less* accurate of the two
  (1.3e-13 for 2.3e-14): of no account.
- **Callers that read a moved value**: `f_sf` (`vector_ar`'s tests, `sgt`'s split test),
  `breaks/read.rs`'s `f_lo`/`f_hi` and `t_mid`/`t_tail`, `breaks/pit.rs`, `student_t_sf`
  (`hoeffding_tree_regressor`, `boundary`), `dist_fit/student_t.rs`'s `cdf` and (through
  `beta_inc_inv`'s steps) `ppf`, `student_t_isf`, and the public `special` functions. For the t
  (second shape ½) only results under about `6e-306`; for an F with one small degree of freedom
  only p-values under about `1e-190`; values of ordinary size only where `ln(1/B)` is within some
  tens of 709, both shapes in the hundreds.

- **M4 (must, text).** The CHANGELOG's figures:
  - "none with a shape under 140" is the sample's, not the function's: in my samples of 3,000
    (`sample.py`, seed 1) shapes of 25 and 37 moved, and in grid A shapes down to ½.
  - "32 of 3,000 … the worst by a fifth", "335 of 87,000" have no recipe on record (how `x` was
    drawn decides them). Under four recipes I get 13 to 20 of 3,000 off by over 1e-12, the worst
    0.08 to 0.53; new worst 6e-13 to 1.34e-12 ("the worst is now `1e-12`" should be "about").
  - Text to use, every figure from this folder:

    > **The incomplete beta function keeps its digits where `x^a (1 − x)^b` is under the least
    > normal double.** `I_x(a, b)` is that product over `B(a, b)` times a continued fraction. With
    > both shapes large the product can be subnormal while `1/B(a, b)`, up to `1e308`, brings the
    > value back; the digits the product had lost were not noticed. At `a = 1500`, `b = 140`,
    > `x = 0.6762171705881522` it gave `3.19e-118` for `2.37e-118`. On a grid of 5,924 points at shapes from 140
    > to 2,000 (the mean, up to 60 standard deviations either side, and both sides of the
    > underflow) the worst error was 0.35 of the value and is now `1.0e-12`, against the function's
    > series in mpmath at 50 and 100 digits. A value can move only where it is under about
    > `2.2e-308 / (a B(a, b))`: `1e-225` with both shapes at 140, `3e-9` at 500; those over `1e-9`
    > moved in their last digits. The F test's p-values read it. Student's t, whose second shape
    > is a half, moves only under `1e-305`.

- **M5 (must: a task, not this change).** *The incomplete beta at enormous shapes*, the task's
  title, is still wrong, in 2.2.0 and here alike (`huge.py`, `grid_C.out`, `grid_D.out`; the
  first two lines below are the installed build's own answers):
  - `student_t_sf(t, df)` is **0.5** for every `t` of 10.5, 20 and 37 at `df` of 1e20, 9e45 and
    1e100 (the tails are 4.3e-26, 2.8e-89, 5.7e-300); off by 0.8% at `df = 1e16`, 8e-7 at 1e12,
    7e-11 at 1e8. `x = df/(df + t²)` rounds to 1, the test `x (a + b + 2) < a + 1` is then decided
    by rounding, and the continued fraction is read on its divergent side.
  - `betainc(a, a, ½)` is 0.50000010 at `a = 1e9`, 0.49997 at 1e12, 0.5045 at 1e14 and 0.9999999999992
    at 1e20: the log form carries `a |ln x| ε` (about `shape × 3e-16`: 3.6e-8 at 1e8, 3e-7 to 1.5e-6
    at 1e10), and from about 1e13 the fraction stops at `MAX_TERMS` and says nothing.
  - Beside the switch point with one shape huge the fraction's first denominator cancels: 4e-13
    at 1e4, 9e-9 at 1e8, 5e-7 at 1e10.
  - Who reaches it: `student_t_sf` at `|t| > 10` and `df ≥ 5e5` (`hoeffding_tree_regressor`,
    `boundary`, `breaks`), `f_sf` (`vector_ar`, `sgt`), the public `special` functions. `df` is a
    weight sum and a weight of `1e100` is legal.
  - File it (the 955 entry should not close as "the incomplete beta is not the cause" alone). A
    start: `student_t_sf` reads the normal tail with its `1/df` terms at every `t` from
    `df = 5e5`, in logs past 10; `beta_pair` decides its side from `y` where `x` is within an ulp
    of 1; the fraction reports its cap.

- O4 (optional, code): where `powers` is subnormal, `(px * inv_b) * py` (when `px * inv_b` is
  finite and the result normal) keeps the product form's two or three ulps where the log form has
  some hundreds. It would move the same values once more.
- O5 (optional, text): the doc comment on `front` reads "(each at most 1, so neither is then below
  one …)": say *"so neither power is then subnormal"*.

### Cost

By reading, not by timing. `learn_counts`: one comparison a row where there were `K²`. `front`:
one `is_normal` fewer. `cdf`: one comparison in place of one. The start's pass is a batch, not a
row's path.

## Merge hygiene (must)

`NEXT-1059.md`, `EXCEPTION-1059.md` and `NEXT-hmm-seed.md` are in the tree's root at cf680eaa2 and
must not reach `main`; the exception goes to `docs/records/STATE-CONTINUATION.md` under the
coordinator's number, corrected by M2, M3 and O1, and CLAUDE.md's count goes to one hundred and
one. The range ends on a wip commit: `quick.sh --extended`, clippy, fmt and the hand mutations are
not reported in it.

## Not checked

- Any Rust run: the tests' passing, frozen fixtures and goldens ("no frozen fixture moves"),
  `quick.sh`, clippy, mutants, the `model_contract` seed.
- The start's port against a build (there is none of cf680eaa2); M1 stands on the port, the hand
  trace above and the path enumeration.
- `withheld_reason="infinite"`; "the fit does not change" under `resolution`.
- The worker's 3,000 and 87,000 samples (no recipe).
- x86, timings, and the commits after cf680eaa2 (3d0204fae read only for its CHANGELOG lines).

## Files

| | |
|---|---|
| `beta_port.py`, `ref.py` | the port of `special/beta.rs` (new and old `front`), the mpmath references |
| `t1.py` | the ten `MPMATH_BETAINC` constants |
| `grid_ab.py`, `changed_A.json`, `changed_B.json` | grids A and B, the points that moved |
| `grid_cd.py`, `grid_C.out`, `grid_D.out`, `huge.py`, `huge.out` | one shape huge, both huge, 1e10 and past |
| `sample.py` | the CHANGELOG's sample figures under four recipes |
| `t_check.py`, `t_check.out` | the t's CDF: constants, the cut, old against new |
| `hmm_port.py` | ports of the filter's read and counts, and of `sw_forward_backward` (old, new, proposed) |
| `hmm_check.py`, `hmm_check.out` | the filter's counts against the definition |
| `fb_check.py`, `fb_check.out`, `fb_repro.py`, `fb_worker_cases.py` | the start's pass: fuzz, the four-row case, the worker's cases |
| `build_check.py` | the filter's port against the installed build |
| `gamma.rs` | cf680eaa2's copy, read by `beta_port.py` for its table |

Run each as `OMP_NUM_THREADS=1 /Users/hgilde/rheon/.claude/slots/2/.venv/bin/python <file>` from
this folder (`grid_ab.py A|B`, `grid_cd.py C|D`).
