#!/usr/bin/env bash
# one file: essentials tier, extension and cargo blocked
f="$1"; out="$2"
cd /Users/hgilde/dev/polars-online/.claude/slots/7
start=$(python3 -c 'import time;print(time.time())')
PATH="/Users/hgilde/dev/polars-online/.claude/coord/test-impact/classify/bin:$PATH" PYTHONPATH=/Users/hgilde/dev/polars-online/.claude/coord/test-impact/classify HYPOTHESIS_PROFILE=essential \
  timeout 180 .venv/bin/python -m pytest -q -p noext -p no:cacheprovider -m "not soak and not oracle_grid" "$f" > "$out/$(basename $f).log" 2>&1
rc=$?
end=$(python3 -c 'import time;print(time.time())')
echo "$f $rc $(python3 -c "print(round($end-$start,1))")"
