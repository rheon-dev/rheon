#!/usr/bin/env bash
# (B) The Rust tests' profile for quick.sh: dev, test-opt, dev-wheel.
# For each profile, on a warm slot:
#   warm build of both crates' tests
#   (1) a one-line edit in rheon-core, then the rebuild of rheon-core's tests
#   (2) a one-line edit in rheon-polars, then the rebuild of rheon-polars' tests
#   (3) cargo test -p rheon-core / -p rheon-polars, essentials and --include-ignored,
#       RUST_TEST_THREADS=4; each test's result kept for (4)
# Each step waits for the 1-minute load from other work to be under 12 and logs it.
set -u
SLOT=/Users/hgilde/dev/polars-online/.claude/slots/7
D=/Users/hgilde/dev/polars-online/.claude/coord/test-impact/profiles
cd "$SLOT"
export CARGO_BUILD_JOBS=6 RUST_TEST_THREADS=4
load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
waitload() {
    while :; do
        l=$(load1)
        awk "BEGIN{exit !($l < 12)}" && return
        echo "$(date +%T) waiting, load $l" >> "$D/wait.log"
        sleep 30
    done
}
timed() { # name cmd...
    local name=$1; shift
    waitload
    local before; before=$(load1)
    local s; s=$(perl -MTime::HiRes=time -e 'printf "%.1f", time')
    "$@" > "$D/out/$name.log" 2>&1
    local rc=$?
    local e; e=$(perl -MTime::HiRes=time -e 'printf "%.1f", time')
    echo "$name rc=$rc secs=$(awk "BEGIN{printf \"%.1f\", $e-$s}") load_before=$before load_after=$(load1)" | tee -a "$D/times.log"
}
edit() { # file: a one-line edit that changes code (a new private const), and its undo
    printf '\n#[allow(dead_code)]\nconst QUICK_PROFILE_PROBE: u32 = %s;\n' "$RANDOM" >> "$1"
}
mkdir -p "$D/out"
CORE=crates/rheon-core/src/ewridge.rs
POL=crates/rheon-polars/src/lib.rs
for prof in "$@"; do
    timed "$prof-warm-core" cargo test --profile "$prof" -p rheon-core --no-run
    timed "$prof-warm-polars" cargo test --profile "$prof" -p rheon-polars --no-run
    cp "$CORE" "$D/core.bak"; edit "$CORE"
    timed "$prof-edit-core" cargo test --profile "$prof" -p rheon-core --no-run
    cp "$D/core.bak" "$CORE"
    timed "$prof-undo-core" cargo test --profile "$prof" -p rheon-core -p rheon-polars --no-run
    cp "$POL" "$D/pol.bak"; edit "$POL"
    timed "$prof-edit-polars" cargo test --profile "$prof" -p rheon-polars --no-run
    cp "$D/pol.bak" "$POL"
    timed "$prof-undo-polars" cargo test --profile "$prof" -p rheon-polars --no-run
    for crate in rheon-core rheon-polars; do
        timed "$prof-run-$crate-ess" cargo test --profile "$prof" -p "$crate"
        timed "$prof-run-$crate-all" cargo test --profile "$prof" -p "$crate" -- --include-ignored
    done
done
git -C "$SLOT" status --porcelain -- "$CORE" "$POL" >> "$D/times.log"
echo done >> "$D/times.log"
