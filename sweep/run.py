"""One shard of the quick sweep: each listed mutant against its own module's
unit tests, then those still alive against all of the crate's unit tests.

    python3 sweep/run.py <list> <shard> <shards> <jobs>

Results go to out/: caught.txt, missed.txt, timeout.txt, unviable.txt, and
left.txt, the mutants with no result. A survivor here is a candidate: the
extended and integration tests have not run on it.
"""

import collections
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


def clean(filters: list[str]) -> int:
    """The unmutated tests must pass; their time sets the limit of a mutant's."""
    cmd = ["cargo", "test", "-p", "rheon-core", "--profile", "mutants", "--lib"]
    subprocess.run([*cmd, "--no-run"], check=True)
    began = time.monotonic()
    out = subprocess.run([*cmd, *filters], check=True, capture_output=True, text=True).stdout
    took = time.monotonic() - began
    ran = sum(int(n) for n in re.findall(r"(\d+) passed", out))
    limit = int(max(60, 8 * took))
    print(f"clean {filters}: {ran} tests in {took:.0f} s, limit {limit} s", flush=True)
    return limit if ran else 0


def mutate(path: str, mutants: list[str], filters: list[str], limit: int, jobs: str) -> dict:
    work = pathlib.Path("work")
    shutil.rmtree(work, ignore_errors=True)
    args = ["cargo", "mutants", "--package", "rheon-core", "--file", path]
    for m in mutants:
        args += ["--re", "^" + re.escape(m) + "$"]
    args += ["--profile", "mutants", "--baseline", "skip", "--timeout", str(limit)]
    args += ["-j", jobs, "--colors", "never", "--output", str(work), "--cargo-arg=--lib", "--", *filters]
    began = time.monotonic()
    try:
        code = subprocess.run(args, timeout=max(left(), 1)).returncode
    except subprocess.TimeoutExpired:
        code = 124
    if code not in (0, 2, 3, 124):
        sys.exit(f"cargo mutants failed with {code}")
    got = {}
    for kind in KINDS:
        f = work / "mutants.out" / f"{kind}.txt"
        for line in f.read_text().splitlines() if f.exists() else []:
            got[line] = kind
    odd = set(got) - set(mutants)
    if odd:
        sys.exit(f"results for mutants not asked for: {sorted(odd)[:3]}")
    took = time.monotonic() - began
    print(f"{path} {filters}: {len(got)} of {len(mutants)} in {took:.0f} s", flush=True)
    return got


def main() -> None:
    name, shard, shards, jobs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    lines = pathlib.Path(name).read_text().splitlines()
    mine = lines[len(lines) * shard // shards : len(lines) * (shard + 1) // shards]
    OUT.mkdir(exist_ok=True)
    files = collections.defaultdict(list)
    for m in mine:
        files[m.split(":")[0]].append(m)
    result: dict[str, str] = {}
    for path, mutants in files.items():
        module = path.split("/src/")[1].removesuffix(".rs").split("/")[0]
        if left() < 600:
            break
        limit = clean([module + "::"])
        if limit:
            result |= mutate(path, mutants, [module + "::"], limit, jobs)
    whole = 0
    for path, mutants in files.items():
        again = [m for m in mutants if result.get(m, "missed") == "missed"]
        if not again or left() < 1200:
            continue
        whole = whole or clean([])
        second = mutate(path, again, [], whole, jobs)
        result |= second
    for kind in KINDS:
        (OUT / f"{kind}.txt").write_text("".join(m + "\n" for m in mine if result.get(m) == kind))
    (OUT / "left.txt").write_text("".join(m + "\n" for m in mine if m not in result))
    print(collections.Counter(result.values()), "left", len(mine) - len(result), flush=True)


main()
