# `hmm`'s seeding (PLAN 906) as a setting, not as a new default (not for merging as it stands)

`REVIEW-906-hmm.md` beside this file is the independent review of 199479348. The metric is right and in no unit, and saved models go on to the bit. But of 82 kinds of simulated stream 27 are clearly
better by it and 21 clearly worse (four noise features in one unit, 0.96 to 0.84; a rare regime; a 0/1 feature), so it does not become the default. Decided: the review's **(b)**.
**Model:** Opus at high effort: a setting that reaches the core, the spec, the saved layout and the documentation.

1. `rp.spec.hmm(..., init_metric="raw" | "spread")`, default `"raw"`, 2.2.0's start to the bit. In the core, the TOML/spec layer, the CLI and Python alike, as `init` is. Refused with `means` (nothing is seeded)
   and with `target` (the regression's start reads no distances), each refusal naming the reason.
2. **No pin.** The default does not move, so take out `hmm_seed_metric` from `spec/pinned.rs`, its `NO_KEYWORD` entry and its tests; `pinned.rs` then stands as at 477bb48fb and merges clean. Delete `EXCEPTION-906-hmm.md`.
   No present fixture, current or kept, may move: 0 files changed under `state_fixtures/` but for the new case.
3. The flag is written in the state only where it is `"spread"`, and dropped once the group has started (S1, `should-drop-flag-once-started.patch`). A model with the default then has 2.2.0's bytes.
4. A new current fixture case `bank_hmm_spread`, with the keyword given: grouped, three groups started at the save, one still holding its first rows, one first met after the load, and the test that it freezes those forms (the
   case in `no-exception.patch`; take nothing else of that patch). Its file is written on the Mac at the merge: say so in the commit.
5. Tests: `"raw"` and `"spread"` each on a new bank; the default is `"raw"`; both refusals; each condition added on both sides; S2's two tests (`tests-to-add.patch`) where they still apply; the unit tests of the metric as they
   are, with the keyword given. The Python tests and `docs/REGIMES.md` figures that 199479348 moved go back to what they were at 477bb48fb, with the option's figures beside them where they say something.
6. Documentation: the docstring says when to choose which, with the review's figures for both sides (M3's wording, turned round); `docs/models/regimes.md`; `tests/api_surface.txt`; the CHANGELOG under *Added*, no `Moves:`
   and no entry for saved states; no row in `docs/VERSIONS.md`. In the PLAN, 906's `hmm` part reads as an option.
7. `tests/test_unit_sweep.py` lists `hmm`'s `mixed_units` as a known fault of the default: it stays listed, its reason naming the option, and the sweep also runs `hmm` with `"spread"` and holds it.

Then "Done: 906 hmm option". Push at least every 30 minutes, `(wip)` until done; delete this file, the review and the three patches in the last commit. Questions: "Question:" in a commit message, and go on.
