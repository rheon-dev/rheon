#!/bin/bash
# usage: sample.sh case out
cd /Users/hgilde/dev/polars-online/.claude/slots/2
RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 target/release/examples/budgettime 20000 $1 > /dev/null 2>&1 &
PID=$!
sleep 1
/usr/bin/sample $PID 5 -mayDie -f $2
kill $PID 2>/dev/null
