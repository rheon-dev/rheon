#!/usr/bin/env bash
# Time gate.sh --extended in each order on the same tree: RHEON_GATE_OVERLAP=0 (old) and 1.
# Each run starts after a touch of rheon-core's lib.rs (every workspace crate rebuilds),
# and only when the 1-minute load from other work is under 10.
set -u
SLOT=/Users/hgilde/dev/polars-online/.claude/slots/7
D=/Users/hgilde/dev/polars-online/.claude/coord/test-impact/overlap
cd "$SLOT"
load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
for order in "$@"; do
    while :; do
        l=$(load1)
        if awk "BEGIN{exit !($l < 10)}"; then break; fi
        echo "$(date +%T) waiting, load $l" >> "$D/wait.log"
        sleep 30
    done
    echo "$(date +%T) start order=$order load_before=$(load1) top: $(ps -Ao pcpu,command -r | sed -n 2,4p | cut -c1-90 | tr '\n' '|')" >> "$D/runs.log"
    touch crates/rheon-core/src/lib.rs
    ( while :; do echo "$(date +%s) $(load1)" >> "$D/load-$order-$$.txt"; sleep 5; done ) &
    sampler=$!
    start=$(date +%s)
    RHEON_GATE_OVERLAP=$order GATE_WORKERS=4 CARGO_BUILD_JOBS=6 scripts/gate.sh --extended > "$D/gate-$order-$$.log" 2>&1
    rc=$?
    end=$(date +%s)
    kill $sampler
    peak=$(awk '{print $2}' "$D/load-$order-$$.txt" | sort -n | tail -1)
    echo "$(date +%T) end order=$order rc=$rc wall=$((end-start)) peak_load=$peak log=gate-$order-$$.log" >> "$D/runs.log"
done
