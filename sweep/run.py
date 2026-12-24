"""One shard of the quick sweep: each listed mutant against its own module's
unit tests. (All the crate's take 9 to 17 minutes a survivor: not run here.)

    python3 sweep/run.py <list> <shard> <shards> <jobs>

A list with "second" in its name holds survivors of that pass: they meet the integration tests instead.

Results go to out/: caught.txt, missed.txt, timeout.txt, unviable.txt, and
left.txt, the mutants with no result. A survivor here is a candidate: the
other modules' tests, the extended and the integration ones have not run on it.
"""

import collections
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

START = time.monotonic()
LIMIT = 290 * 60
OUT = pathlib.Path("out")
KINDS = ("caught", "missed", "timeout", "unviable")


def left() -> float:
    return LIMIT - (time.monotonic() - START)


def clean(tree: pathlib.Path, filters: list[str], targets: list[str]) -> int:
    """The unmutated tests must pass; their time sets the limit of a mutant's."""
    cmd = ["cargo", "test", "-p", "rheon-core", "--profile", "mutants", *targets]
    subprocess.run([*cmd, "--no-run"], check=True, cwd=tree)
    began = time.monotonic()
    out = subprocess.run([*cmd, "--", *filters], check=True, capture_output=True, text=True, cwd=tree)
    took = time.monotonic() - began
    ran = sum(int(n) for n in re.findall(r"(\d+) passed", out.stdout))
    limit = int(max(60, 8 * took))
    print(f"clean {filters}: {ran} tests in {took:.0f} s, limit {limit} s", flush=True)
    return limit if ran else 0


def stripped(module: str) -> pathlib.Path:
    """A copy with the other modules' unit tests compiled out, or, where that does not build, the tree."""
    copy = pathlib.Path(os.environ["RUNNER_TEMP"]) / f"copy-{module}"
    keep = f"^{module}(::|$)"
    subprocess.run([sys.executable, "strip_tests.py", str(copy), keep], check=True)
    build = ["cargo", "test", "-p", "rheon-core", "--profile", "mutants", "--lib", "--no-run"]
    if subprocess.run(build, cwd=copy).returncode == 0:
        return copy
    print(f"::warning::the copy for {module} does not build; the whole tree is used", flush=True)
    shutil.rmtree(copy)
    return pathlib.Path.cwd()


def shared(module: str) -> list[str]:
    """The integration tests a survivor of the first pass meets: those of every model, and the module's own."""
    have = sorted(p.stem for p in pathlib.Path("crates/rheon-core/tests").glob("*.rs"))
    every = ["golden", "golden_options", "golden_structured", "model_contract", "state_fixtures", "held_values"]
    names = every + [h for h in have if h not in every and h.startswith(module.split("_")[0])]
    return [f"--test={n}" for n in names]


def mutate(tree: pathlib.Path, mutants: list[str], filters: list[str], targets: list[str], limit: int, jobs: str) -> dict:
    work = pathlib.Path("work").resolve()
    shutil.rmtree(work, ignore_errors=True)
    args = ["cargo", "mutants", "--dir", str(tree), "--package", "rheon-core"]
    for path in sorted({m.split(":")[0] for m in mutants}):
        args += ["--file", path]
    for m in mutants:
        args += ["--re", "^" + re.escape(m) + "$"]
    args += ["--profile", "mutants", "--baseline", "skip", "--timeout", str(limit)]
    args += ["-j", jobs, "--colors", "never", "--output", str(work)]
    args += [f"--cargo-arg={t}" for t in targets]
    args += ["--copy-target=true", "--", *filters]
    began = time.monotonic()
    try:
        code = subprocess.run(args, timeout=max(left(), 1)).returncode
    except subprocess.TimeoutExpired:
        code = 124
    if code not in (0, 2, 3, 124):
        sys.exit(f"cargo mutants failed with {code}")
    asked, got = set(mutants), {}
    for kind in KINDS:
        f = work / "mutants.out" / f"{kind}.txt"
        for line in f.read_text().splitlines() if f.exists() else []:
            # `--re` lets a few field deletions through that were not asked for.
            if line in asked:
                got[line] = kind
    failed = sum(k == "unviable" for k in got.values())
    if len(got) >= 10 and failed > 0.4 * len(got):
        sys.exit(f"{failed} of {len(got)} did not build: the machine, not the mutants")
    took = time.monotonic() - began
    print(f"{filters}: {len(got)} of {len(mutants)} in {took:.0f} s", flush=True)
    return got


def write(mine: list[str], result: dict[str, str]) -> None:
    for kind in KINDS:
        (OUT / f"{kind}.txt").write_text("".join(m + "\n" for m in mine if result.get(m) == kind))
    (OUT / "left.txt").write_text("".join(m + "\n" for m in mine if m not in result))


def main() -> None:
    name, shard, shards, jobs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    lines = pathlib.Path(name).read_text().splitlines()
    mine = lines[len(lines) * shard // shards : len(lines) * (shard + 1) // shards]
    OUT.mkdir(exist_ok=True)
    modules = collections.defaultdict(list)
    for m in mine:
        modules[re.split(r"[/.]", m.split("/src/")[1])[0]].append(m)
    result: dict[str, str] = {}
    for module, mutants in modules.items():
        if left() < 1200:
            break
        second = "second" in name
        tree = pathlib.Path.cwd() if second else stripped(module)
        targets = shared(module) if second else ["--lib"]
        filters = [] if second else [module + "::"]
        limit = clean(tree, filters, targets)
        if limit:
            result |= mutate(tree, mutants, filters, targets, limit, jobs)
            write(mine, result)
        if tree != pathlib.Path.cwd():
            shutil.rmtree(tree)
    print(collections.Counter(result.values()), "left", len(mine) - len(result), flush=True)


main()
