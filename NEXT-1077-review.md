# The review of 1064/1065, 1077, 1079 and 1080 (`REVIEW-1077.md`, part B; `FINDINGS-B.md`)

1079 and 1080 are sound. B1 is what `NEXT-1065-clamp.md` already asks: keep the size condition beside the
"in the set" test if `garch_figarch` moves without it. After it:

1. **B2** (must): "13 started, 11 waited of 24" was measured at `truncation=100`. Name the setting in the
   CHANGELOG and EXCEPTION-1077.md, run the ignored test once at the default 1,000, and state both counts.
2. The optional ones of part B: a test at a pivot of exactly 1e-10 and either side; the CHANGELOG's two
   figures (0.061 to 0.071 against 0.08 to 0.09; "by a part in 1e10"); `kalman/gate.rs:351-365`, a gate
   the mean held shut while the mean is no number: a test, and a guard if it opens.
3. One sentence in the docs of `ordinal` for each of the two findings you left: a ridge nine decades under the
   default beside a class no row has taken does not converge; under the cloglog most rows are withheld beside
   an untaken top class at a small ridge. The cures are tasks for after 2.3.0, which I file.

Tests on both sides of each condition. The closing checks as before. Delete this file, the review, the
findings and the clamp's two files. End with a commit titled "Done: 1077 review". Push at least every 30
minutes, to this branch only.
