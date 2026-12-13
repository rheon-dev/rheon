#!/bin/sh
# cargo-nextest's target runner while the test-impact map is built
# (scripts/test_impact.py build-rust): each test's process, and every process
# it starts, writes its coverage counters to a file named after the test, and
# what they ran is read out of them at once (`llvm-profdata show --covered`)
# and kept, a function name a line, under the test's id. nextest runs each
# test as a process of its own and names it in NEXTEST_BINARY_ID and
# NEXTEST_TEST_NAME; its listing runs pass straight through.
if [ "${NEXTEST_TEST_PHASE:-}" != run ]; then
    exec "$@"
fi
id="$NEXTEST_BINARY_ID $NEXTEST_TEST_NAME"
name=$(printf '%s' "$id" | tr -c 'A-Za-z0-9_.-' '~')
raw="$TEST_IMPACT_DIR/raw/$name"
now() { perl -MTime::HiRes=time -e 'printf "%.3f", time'; }
start=$(now)
LLVM_PROFILE_FILE="$raw.%p.profraw" "$@"
rc=$?
end=$(now)
{
    printf '# %s\n# rc %s start %s end %s\n' "$id" "$rc" "$start" "$end"
    for f in "$raw".*.profraw; do
        [ -e "$f" ] || continue
        "$TEST_IMPACT_PROFDATA" show --covered "$f" 2>/dev/null
        # One process's counters are kept for each binary: the source spans
        # of every function come from them and the binaries (`llvm-cov
        # export`). A test that starts the CLI brings that binary's too, so
        # a binary is told by its count of functions as well (a profile
        # carries no build id on macOS).
        total=$("$TEST_IMPACT_PROFDATA" show "$f" 2>/dev/null | sed -n 's/^Total functions: //p')
        bid=$(printf '%s~%s' "$NEXTEST_BINARY_ID" "$total" | tr -c 'A-Za-z0-9_.~-' '~')
        if [ -n "$total" ] && mkdir "$TEST_IMPACT_DIR/keep/$bid" 2>/dev/null; then
            mv "$f" "$TEST_IMPACT_DIR/keep/$bid/"
        else
            rm -f "$f"
        fi
    done
} >"$TEST_IMPACT_DIR/hits/$name.txt"
exit $rc
