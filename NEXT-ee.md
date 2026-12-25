# Batch EE: the second reading's corrections

REVIEW-ee.md has the reading. Do its three "must" points: a test on `Gram.forgets` that holds both `asked` mutants (qp.rs:623), each seen to fail by hand; delete both
entries and set the counts in docs/TESTING.md; and remove the working files (BRIEF.md, caught-ee.txt, survivors-ee.txt, strip_tests.py) with this file and REVIEW-ee.md.
Correct the misleading file header too. Tests and lists only. Checks: qp's tests, tests/test_mutants_report.py, fmt, clippy. Last commit: "Done: EE corrections".
