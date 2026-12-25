# Batch EI: one correction, before or beside batch ER

REVIEW-ei.md has the reading. `mid <= lo || mid >= hi` made `&&` returns the same value but runs all 200 passes where the search stops at 45 to 105. Hold it with a `cfg(test)` count of the
passes (a bound, not the exact number, so that another platform's rounding passes), seen to fail by hand, and delete its equivalent entry with the count in docs/TESTING.md.
Tests and lists only. Delete this file and REVIEW-ei.md in the commit "Done: EI correction", then go on with ER.
