**From the coordinator.** The arm64-only mutants are not equivalent, so take them out of `scripts/mutants_equivalent.toml` and put them in neither list.
Write the tests that hold those lines (they run on arm64 in CI and on the coordinator's Mac), and name the mutants, one a line, in
`arm64-only.txt` at the branch's root. The coordinator runs them on the Mac. Your sarima and solve files, not started, go to Rheon 5.
