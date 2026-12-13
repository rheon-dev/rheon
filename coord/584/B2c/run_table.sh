#!/bin/zsh
cd /Users/hgilde/dev/polars-online/.claude/coord/584/B2c
: > table.jsonl
for T in 3 4 5 6 8 10 12 16 20 24 32 40 48 64 80 96 128 160 192 256 320 384 512 768 1024 1536 2048; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --project /Users/hgilde/dev/polars-online/.claude/slots/4 --no-sync python -I crit_table.py $T 2500000 >> table.jsonl
done
echo done
