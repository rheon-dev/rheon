# The user's decisions on the 2026-12-13 requirements
2026-12-13: all seven recommendations in RESEARCH.md accepted ("All with the caveat that fable will review the approaches"):
1. names `group_close="idle"`/`group_idle=`, `group_close="flag"`/`group_close_on=`; 2. refuse the idle sweep without global clock order; 3. no eviction on memory pressure; 4. exact (superaccumulator) sums for cross-sections; 5. exact ordered multiset for quantiles/min/max; 6. burstiness as a written recipe; 7. `merge(carry_shared=)` only after the recipe shows the need.
Condition: Fable (high) reviews every approach in RESEARCH.md first; its principled corrections are adopted (test-first) before PLAN tasks 705-717 are written into the plan; anything Fable reverses that the user decided goes back to the user.

## After Fable's review (FABLE.md), the user, 2026-12-13
- Close spelling: **a list** — `group_close` takes a list (e.g. `["idle", "flag"]`), with `group_idle=` and `group_close_on=` as their settings (user chose this over two standalone keywords).
- Idle order: **refuse** without global clock order; a per-group rule for unordered streams only later, under its own name.
- Burstiness: **recipe first** (705); an operator only if the recipe proves awkward.
- New tasks: **718** (with_windows/merge per-key state closes idle keys) goes in the first group; 719 (shared anchor Gram) and 709b (flag close beside label_clock) go later.
- All of Fable's other corrections adopted (ready = probe gate + age; idle close at first counted row > group_idle past last, newest clock saved, 707/708 merged; ties="prefix"; burst = fast count standardized against slow rate via ewm_rate; exact last step of the variance; Hayashi-Yoshida for anchors; kmeans dist_scaled/far null until defined; reuse windows/exact_order.rs; accumulators rebuilt from entries; skip_learned marks).
