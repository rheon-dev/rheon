# PLAN 1133, the rework: sarima's gate holds what the prediction reads

Model: opus high, because it changes what a start gate tests, from a prototype that is
measured and not yet derived.

Your build was checked by an independent review (`REVIEW-1133.md`): it is correct for
what it says, SARIMAX agrees, and the split between near-constant features is a real
find that must stay withheld. What is wrong is the standard it extends, which came from
2.2.0: the level known to 0.1 innovations. A one-step prediction reads only
`|A(1)/C(1)|` of the level. The coordinator has decided for the rework: the gate holds
what the prediction reads. 1135 is accepted as it is.

Work on this branch, on top of your commits. Push at least every 20 minutes, `(wip)`.

## To build: R1 to R6 of the review's "Musts for the rework"

`prototype-V.diff` is a sketch of R1 and R2 that was measured on the review's cases. It
is not derived and not reviewed: derive the rule yourself first, in
`docs/records/ARIMA-DESIGN.md` (final form and its reason, short), and stop with a
"Question:" commit if the derivation does not give R1 and R2.

Derive and test in particular what the review did not:
1. moving-average terms and seasonal orders, `d` and `D` above one trend, and a `C(1)`
   near 0 (`|A(1)/C(1)|` grows without bound there: is that right, and is it stable?);
2. an `A(1)` near 0, where the gate's reading of the level goes to 0: the split between
   features (R2) must still be withheld there;
3. what a prediction more than one slot ahead reads after a gap: more of the level than
   `A(1)/C(1)`. Say what the gate promises there, in the docstring;
4. several targets, each on its own;
5. a half-life from 60 to 3,000 rows: no turning on and off beyond the first rows;
6. no row count and no tuned number anywhere (CLAUDE.md, "No row counts").

## What has to hold

- The review's tables, "opening row" and "under a half_life", rerun on your build, with
  the squared error on the rows served against the innovations' (1.000 is the best),
  16 seeds a case; no kind of stream served worse than the gate before by more than its
  seeds' scatter.
- R4: two regressors `1 + 1e-4 eps` with no constant, and one beside a constant, stay
  `not_identified`.
- R5: both quantities from SARIMAX's own covariance.
- A test on each side of every condition you add; tests that fail on the build before.
- The state does not grow. Files written by the 2.2.0 wheel load; a started fit goes on
  to the bit; a waiting one keeps its rows and opens by the new rule. If
  `sarima_estimated` and `sarima_decayed_started` start again by their saves, drop the
  override in `state_fixtures_parts/sarima_level.rs`. If any committed fixture would have
  to change, stop with a "Question:".
- A decayed run made by this build's own start is held by a fixture case. A new case's
  file is written on macOS by the coordinator: say its name.
- CHANGELOG (R6): what moves for a user, plainly, with 1108's entry made to agree;
  docstring of `max_se`; the guide; `docs/OUTPUTS.md`: F4's sentence if it is still true.
- The cost in instructions a row, under a decay and without.
- Mutants of your changed lines, "delete field" ones too, each caught or shown
  equivalent.

Closing checks as for the last build, and `scripts/quick.sh --extended` in one piece if
the machine allows. Delete `BRIEF.md`, `REVIEW-1133.md` and `prototype-V.diff` in the last
commit, whose subject is "Done: 1133 rework".
