#!/bin/sh
# rd.sh <file-relative-to-crates/rheon-polars/src> <from> <to> : dense numbered read
f=/Users/hgilde/dev/polars-online/.claude/coord/584/wt-P3/crates/rheon-polars/src/$1
awk -v a="$2" -v b="$3" 'NR>=a && NR<=b {match($0,/^ */); n=RLENGTH; printf "%d%*s%s\n", NR, int(n/4)+1, "", substr($0,n+1)}' "$f"
