#!/bin/bash
cd /Users/hgilde/dev/polars-online/.claude/coord/584/wt-X4
X='docs/(PLAN|ENHANCEMENTS|IMPROVEMENTS|REVIEW|README-ITERATIONS|RELEASE-READINESS|SIMPLIFICATION|records/|_build)'
for p in "$@"; do n=$(grep -rn -E -- "$p" python/rheon docs README.md llms.txt examples 2>/dev/null | grep -v -E "$X" | wc -l); echo "$p: $n"; done
