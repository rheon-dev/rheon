# Next: the sweep that holds every default to the data's units (PLAN 906). Tests only

You were right to leave 981: it goes to another session. This one stays inside what your owner allowed: tests, and no line under `crates/*/src` or `python/`. BRIEF.md is void.

**Model:** Opus at high effort, because a sweep that passes for the wrong reason is worse than none. Haiku may coordinate, never do it.

The design is below, by a reviewer. Build it in `tests/test_unit_sweep.py`, with the default rows it asks of the two older files and the line in `docs/EXTENDING.md`. Leave the
docstring test out (docstrings are library files): list in the last commit which builder's docstring lacks its reason. A kind that moves and is not on the design's list is a
finding: put it in the ledger with what you measured, and name it in the commit message. Keep the whole file under about a minute at `-n 2`, split into parts that run side by side.

Checks: the new file and the two you touch, ruff, mypy, tests/test_repo_hygiene.py, tests/test_no_plan_references.py. Delete this file and BRIEF.md in a last commit "Done: the unit sweep". Push at least every 30 minutes, to this branch only.

### 4.1 TST-01 and ARC-05: the sweeps take every kind from the registry

**Fault.** `sgd(loss="quantile")` at its defaults is 130 noise sds off on a target in units
of 1e-4 and passes the equivariance class to the bit, because the test multiplies
`learning_rate` by the target's scale. `Y_SCALE` covers ten kinds of 66.

**Design.** One new file, `tests/test_unit_sweep.py`, generated the way
`tests/test_every_kind.py` is: every kind the registry holds, at its minimal spec with every
default left alone.

- Changes, each against the same base stream: target × `2^10` and `2^-10`; target + `2^10`
  target sds (a level); all features × `2^10` and `2^-10`; one feature × `2^10` and another
  × `2^-10` (mixed units, which FRS-08, CHG-02 and CLS-03 need: a common factor finds none
  of them); weights × `2^10` and `2^-10` at the default floor, with no `min_weight` given.
- Held: predictions map exactly (a power of two is exact) or, for kinds that pass a ratio
  through the math library, within the bound its row states; the set of served rows and
  `withheld_reason` are identical. Kinds whose output is of the scaled columns themselves
  (`bocpd`, `dynamic_factor`, `pca`) are held on the mapped output.
- One ledger, `UNIT_EXCEPTIONS: dict[tuple[kind, change], reason]`. Two tests hold it: the
  set of (kind, change) that move equals the ledger's keys exactly, so a fixed kind fails
  until its line is deleted and a new mover fails until it is fixed or entered; and each
  reason's sentence is in that builder's docstring.
- The rule for the old tables: a parameter is mapped with the data only where it has no
  default. `penalties` and `obs_var` stay mapped. `sgd`'s `learning_rate` and `pa`'s `c`
  keep their mapped rows (they test the arithmetic of an explicit value) and gain default
  rows through the sweep.
- `docs/EXTENDING.md`, step 12: the sweep takes a new kind by itself; nothing to add by hand.

**The ledger on day one** is today's debt, from the review's `sweep.py` and section 1:
`rls` (features, level), `sgd` under quantile, epsilon-insensitive and AdaGrad (target),
`pa` (target), `lasso` (target; documented, stays), `fm`, `sgt_regressor`, `micro`
(features), `amf_regressor`, `amf_classifier`, `hmm`, `ew_class` (mixed units), the seven
tree and rule regressors (weights), `bocpd` and `sarima` (weights × `2^-10`), `ddsketch`
(level). The builder runs the sweep and enters what moves; a mover not in this list is
reported, not entered quietly.

**Cost.** 66 kinds × 9 changes × 600 rows: essentials tier. No product code.

