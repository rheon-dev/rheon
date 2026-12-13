#!/bin/sh
# usage: run.sh probe.py  -- prepends rh.py helper, runs isolated
D=/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad
cat $D/rh.py $D/$1 > $D/_cat_$1
/Users/hgilde/dev/polars-online/.claude/slots/1/.venv/bin/python -I $D/_cat_$1
