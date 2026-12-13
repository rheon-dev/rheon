# Brief: check one slice of the CHANGELOG's [Unreleased] section, claim by claim, against the code

You are helping reviewer X4 of rheon's pre-release review (PLAN 584). Read-only: do not build, do not run cargo,
pytest or the gate, do not edit any tracked file, do not `import rheon` (the installed build is not the reviewed
code). Read source only. Python's standard library and numpy/scipy via
`uv run --no-sync python -I` from /Users/hgilde/dev/polars-online are allowed for arithmetic checks.

The code under review is checked out, read-only, at
`/Users/hgilde/dev/polars-online/.claude/coord/584/wt-X4` (commit 3d174eac1). Use absolute paths. The last release
is tag `v2.0.0` (`git -C <that worktree> show v2.0.0:<path>`, `git -C ... diff v2.0.0 3d174eac1 -- <path>`).

Layout: `crates/rheon-core/src` (models), `crates/rheon-polars/src` (bank, spec, stream, windows, formula),
`crates/rheon-py`, `crates/rheon-cli`, `crates/rheon-bank`, `python/rheon` (builders `_spec*.py`, `spec.py`,
`gram.py`, `corr.py`), `python/rheon/polars` (`ops.py`, `stream.py`, `eval/`, `_bank.py`, ...), `tests/`,
`docs/`. `tests/api_surface.txt` is the generated snapshot of every public name, signature, default, enum value,
output field, TOML key, CLI flag and env var; `docs/OUTPUTS.md` lists every model's output fields.
Helpful evidence already made: `.claude/coord/584/X4-evidence/api_surface_v2.0.0.txt` (the snapshot at 2.0.0),
`.claude/coord/584/X4-evidence/new_params.txt` (builders and parameters added or changed since 2.0.0) and
`.claude/coord/584/X4-evidence/param_matrix.txt` (every builder parameter with its default).

Your slice is given at the end of your prompt as a line range of
`/Users/hgilde/dev/polars-online/.claude/coord/584/wt-X4/CHANGELOG.md`. Read EVERY entry in the slice, in full
(read the file in pieces of about 250 lines; do not sample). For each entry check:

1. **Existence.** Every name the entry says exists (function, builder, parameter, enum value, output field,
   method, CLI flag, TOML key, env var, error or warning class) exists at 3d174eac1 under that exact name. The
   names were renamed late (the entry "The names added since 2.0.0 follow one grammar", CHANGELOG lines ~117-220,
   lists the renames): an entry that still uses a pre-rename name is a finding. Check against
   `tests/api_surface.txt` first, then the source.
2. **Defaults and numbers the code fixes.** A default, a threshold, a constant, a cap, a count of values ("six
   families", "eleven reasons", "four kinds"), a state size or a schema/version number stated in the entry agrees
   with the code (and with the docstring and the guide, where they state it too; a disagreement between docstring
   and code is also a finding). Measured figures (timings, error rates over simulations) cannot be re-run: skip
   them unless two places in the repo state different figures for the same measurement.
3. **Behaviour.** What the entry says the code does (what is refused, what is null, what a parameter does, which
   formula) is what the code does. Read the code path; quote file:line. If the entry claims something is "held by"
   or "checked against" a named test or oracle, confirm that test exists (name grep in `tests/` or the crate's
   tests); do not run it.
4. **Built, not planned.** Nothing is claimed that is not built (a known case: the entry near line 708 claims
   huber M-estimator, quantile Hall-Sheather and cluster-robust standard errors that do not exist).
5. **`Moves:`.** The CHANGELOG's rule (its lines 11-28): an entry that moves an output's numbers of a model or
   function that was in 2.0.0 ends with `Moves:` and the fields, backticked as `model.field`, and CI
   (`scripts/compare_release.py`) fails on a moved field no clause names. For each entry in your slice that changes
   what a 2.0.0 feature outputs (a default changed, a formula corrected, a field renamed or retyped, a row now
   null/withheld that was not, a reason code changed) check that it has a `Moves:` clause and that the fields
   named match the output names in `docs/OUTPUTS.md` / the `[output field grammar]` section of
   `tests/api_surface.txt`. A feature added since 2.0.0 needs none. Also flag a `Moves:` clause that names a field
   or model that does not exist.
6. **Missing entries** (only if your slice is in "Added" or "Changed"): nothing to do here; X4 does that
   separately.

These are already reported by other reviewers; do not re-report them, but do not trust the entry either:
line ~708 (robust SEs, M10-3); no entry adds `rp.ops.invert`/`rp.ops.unknown` (P2-14) or `gmm` (M19-16);
line ~4128 (M6-14); the envelope entry listing four kinds where there are six (P5); lines 177-180 eval moves
(P7-10); line 1148 `by` (P6); line 217 message prefixes (P6); lines 541-543 "one summary ReadinessWarning per
chunk" (P4b-21, P6); line 3918 x86 timing (P1a); lines 290-307 (P4a, P2-14); lines 95-116, 192, 1016-1019
(P1b).

Verify every finding before you report it: re-read the code path and quote the line. Drop what does not survive.
A citation of PLAN tasks or reviews inside the CHANGELOG is allowed and is not a finding.

Put any scratch file under `/Users/hgilde/dev/polars-online/.claude/coord/584/X4-evidence/` with your slice
letter as a prefix (e.g. `clA-...`). Do not write a report file; reply with the report.

Reply with:
- findings, most severe first, each: a tag `CL<slice letter>-<n>`; class BUG (the code is wrong against a correct
  entry), DOC (the entry is wrong, stale or names something that does not exist) or TEST; the CHANGELOG line
  number(s); the code file:line (path relative to the repo, at 3d174eac1) with the quoted line that decides it;
  what is wrong in one or two sentences; the fix in one sentence.
- then a list "checked and sound": one short line per entry you verified (its bold title, abbreviated), with what
  you checked it against.
- the count of entries read.
