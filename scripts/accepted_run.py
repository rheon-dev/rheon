"""Whether a release may take a run that already passed on its own commit, in
place of running the same tests again; and whether everything a release needs
has passed.

    python scripts/accepted_run.py lookup --sha SHA --repo OWNER/NAME   # release.yml, `accepted`
    python scripts/accepted_run.py ready                               # release.yml, `ready`
    python scripts/accepted_run.py record NAME --out FILE   # suites.yml and oracles.yml, each build

**lookup** asks GitHub's API for the runs of ``ci.yml``, ``suites.yml``,
``budgets.yml`` and ``oracles.yml`` on the release's commit and, for each
workflow, names the newest run that may stand for the release's own, or none.
A run is accepted only when all of these hold, and each that fails is printed:

- it is of the same 40-character commit, so of the same workflow files,
  actions and lock files; on ``main`` of this repository, not a fork;
- it was started by a push, a dispatch or the weekly schedule; a pull
  request's run is not of this repository's own code. A run of ``budgets.yml``
  counts from a push alone: one dispatched by hand may have been told to
  measure and fail nothing, and the API does not show what a run was given;
- it is complete, and ``success``;
- its jobs are exactly the ones the release would run (``CI_JOBS`` and the
  others, which a test holds to the workflows): each there once, and
  ``success``. That refuses an ordinary push's CI, which has no macOS legs, and
  its Suites, which test nothing: only the push of a version with no tag yet
  runs both in full (``release_version.py --push``). CI's ``docs`` runs on a
  push and there alone, so it is ``success`` there and skipped elsewhere;
- the artifacts the release reads from it have not expired;
- it began after the newest release was published, since the suite compares
  this build with every release on PyPI; and at most ``MAX_AGE`` ago, since
  the runners' images and what they install move under a commit that does not;
- it compiled with the Rust that is ``stable`` now, which the wheels are built
  with. ``budgets.yml`` compiles with the one ``budgets.toml`` names, which is
  in the commit;
- for ``suites.yml``, resolving each leg again now gives the same lock file,
  byte for byte. The legs exist to test the newest Polars and NumPy, so a
  version published since the run makes the run stale.

And no other dispatched, scheduled or pushed run of that workflow on the
commit may have failed: a test that passes in one run and fails in another is
a reason to run it again.

Anything missing, unreadable or in doubt accepts nothing, and the release runs
the tests itself. The command exits 0 either way, says which run was accepted
or why none was in the job summary, and writes ``ci_run``, ``suites_run``,
``budgets_run`` and ``oracles_run``, a run's number or nothing, to
``$GITHUB_OUTPUT``.

**ready** reads the results of every job before the upload, as GitHub gives
them in ``needs``, and exits 1 unless each is ``success``. The four calls
(``SKIPPABLE``) may be ``skipped`` instead, and only where the lookup passed
and named the run that stands for them.

What moved since the last release needs a sign-off for the version about to be
published, which no run before the release was told. So the release's own
``sign-off`` job holds the measurements of the run accepted, or of its own, to
it.

Standard library, ``gh`` and ``uv``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parents[1]

#: The runners' images, apt's and Homebrew's packages, and the public
#: datasets are not in the commit. The weekly run is what catches their
#: drift, so a week is how far CI already lets them move unseen.
MAX_AGE = timedelta(days=7)
#: The events whose run is of this repository's own code: one that failed is
#: a reason to test again. A pull request's is not: a fork could then hold a
#: release back.
EVENTS = frozenset({"push", "workflow_dispatch", "schedule"})

FLOOR = "3.12"
MACOS, WINDOWS = ("macos-latest",), ("windows-latest", "windows-2022")
OSES = ("ubuntu-latest", *MACOS, *WINDOWS)


#: The job that says whether a push is a release's (release_version.py --push).
GATE = "whether this push is a release's"


def _ci_jobs() -> frozenset[str]:
    names = {GATE, "lint", "Python coverage (Linux, Python 3.12, its shards combined)"}
    names |= {f"extension ({o})" for o in (*MACOS, *WINDOWS)}
    names |= {f"test ({o}, Python {FLOOR}, Rust)" for o in OSES}
    shards = {"ubuntu-latest": 2, "macos-latest": 4, "windows-latest": 3, "windows-2022": 3}
    for os_, count in shards.items():
        pythons = ("3.12", "3.13", "3.14") if os_ == "ubuntu-latest" else ("3.12", "3.14")
        names |= {
            f"test ({os_}, Python {p}, pytest {i})" for p in pythons for i in range(1, count + 1)
        }
    names |= {
        f"outputs against the newest release, bit for bit ({o})"
        for o in ("ubuntu-latest", "macos-latest", "windows-latest")
    }
    return frozenset(names)


#: Every job a full run of ci.yml has but `docs`, by the name the API gives it.
CI_JOBS = _ci_jobs()

#: Each leg of suites.yml: its job's name there, whether the Polars range is
#: dropped from pyproject.toml first, and what its `uv sync` is told.
LEGS: dict[str, tuple[str, bool, tuple[str, ...]]] = {
    "polars-newest": (
        "the suite on the newest in-range polars",
        False,
        ("--upgrade-package", "polars"),
    ),
    "polars-next": (
        "the suite on the next major polars",
        True,
        ("--prerelease=allow", "--upgrade-package", "polars"),
    ),
    "polars-floor": (
        "the suite on the floor of the polars range",
        False,
        ("--upgrade-package", "polars=={floor}", "--upgrade-package", "polars-runtime-32=={floor}"),
    ),
    "numpy-newest": ("the suite on the newest NumPy", False, ("--upgrade-package", "numpy")),
    "numpy-next": (
        "the suite on NumPy's next release candidate",
        False,
        ("--prerelease=allow", "--upgrade-package", "numpy"),
    ),
}
SUITE_JOBS = frozenset(name for name, _, _ in LEGS.values()) | {GATE}
#: oracles.yml's shards, and each of its jobs that compiles, as it records
#: itself.
SHARDS = 12
BUILDS = tuple(f"oracles-{b}" for b in (*range(1, SHARDS + 1), "r"))
ORACLE_JOBS = frozenset(
    {"the oracle grids' datasets", "the R oracles", "the oracle ledger"}
    | {f"oracle grids, shard {i} of {SHARDS}" for i in range(1, SHARDS + 1)}
)


class Workflow(NamedTuple):
    """A workflow a run of which may stand for the release's own call."""

    label: str
    path: str
    output: str
    jobs: frozenset[str]
    #: The jobs of a push alone: `success` there, and skipped in any other run.
    on_push: frozenset[str]
    #: An unexpired artifact must match each of these.
    artifacts: tuple[str, ...]
    #: The artifacts that name the compiler (and a leg's lock file).
    accounts: tuple[str, ...]
    #: The events whose run may be taken.
    events: frozenset[str] = EVENTS


WORKFLOWS = (
    Workflow(
        label="CI",
        path=".github/workflows/ci.yml",
        output="ci_run",
        jobs=CI_JOBS,
        on_push=frozenset({"docs"}),
        # What the `baseline` job merges: each OS's floor-Python memory.
        artifacts=tuple(rf"budgets-memory-{o}-part-\d+-python-{re.escape(FLOOR)}" for o in OSES),
        accounts=tuple(f"built-by-{o}" for o in (*MACOS, *WINDOWS)),
    ),
    Workflow(
        label="the suites on other versions",
        path=".github/workflows/suites.yml",
        output="suites_run",
        jobs=SUITE_JOBS,
        on_push=frozenset(),
        artifacts=(),
        accounts=tuple(f"suite-{leg}" for leg in LEGS),
    ),
    Workflow(
        label="the instruction counts",
        path=".github/workflows/budgets.yml",
        output="budgets_run",
        jobs=frozenset({"instruction counts against budgets.toml"}),
        on_push=frozenset(),
        # What `sign-off` and `baseline` read.
        artifacts=("budgets-instructions-[0-9a-f]{40}",),
        accounts=(),
        # A dispatched run may be a measuring one, which fails nothing.
        events=frozenset({"push"}),
    ),
    Workflow(
        label="the oracle grids",
        path=".github/workflows/oracles.yml",
        output="oracles_run",
        jobs=ORACLE_JOBS,
        on_push=frozenset(),
        # What `sign-off` reads.
        artifacts=("oracle-ledger-measured",),
        accounts=tuple(f"built-by-{b}" for b in BUILDS),
    ),
)

Json = dict[str, Any]
#: A GET of the API, by its path: the body.
Get = Callable[[str], bytes]


class Now(NamedTuple):
    """What a run is held to besides its own record."""

    sha: str
    repo: str
    time: datetime
    #: When the newest release was published.
    released: datetime
    #: `rustc -V` of today's stable.
    rustc: str
    #: Today's lock file for a leg of suites.yml, by its SHA-256.
    lock: Callable[[str], str]


def _get(path: str) -> bytes:
    """``gh api``, tried five times: the API answers 502 often enough that
    one try would leave a good run unread."""
    for attempt in range(5):
        res = subprocess.run(["gh", "api", path], capture_output=True, check=False)
        if res.returncode == 0:
            return res.stdout
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"gh api {path}: {res.stderr.decode(errors='replace').strip()}")


def listed(get: Get, path: str, key: str) -> list[Json]:
    """Every entry of a paged list, refused unless as many came as the API
    says there are."""
    out: list[Json] = []
    page = 1
    while True:
        doc = json.loads(get(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}"))
        out += doc[key]
        if len(out) >= doc["total_count"] or not doc[key]:
            break
        page += 1
    if len(out) != doc["total_count"]:
        raise RuntimeError(f"{path}: {len(out)} of {doc['total_count']} {key} read")
    return out


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def run_problems(run: Json, flow: Workflow, now: Now) -> list[str]:
    """What keeps a run, by its own record, from standing for the release's."""
    bad = []
    if run["head_sha"] != now.sha:
        bad.append(f"it is of commit {run['head_sha']}")
    # `path` may carry the ref after an `@`.
    if run["path"].split("@")[0] != flow.path:
        bad.append(f"it is a run of {run['path']}")
    if run["event"] not in flow.events:
        bad.append(f"a {run['event']} started it, not a {' or a '.join(sorted(flow.events))}")
    if run["head_branch"] != "main":
        bad.append(f"it ran on {run['head_branch']}, not main")
    head = (run.get("head_repository") or {}).get("full_name")
    if head != now.repo or run["repository"]["full_name"] != now.repo:
        bad.append(f"it is of {head}, not {now.repo}")
    if run["status"] != "completed" or run["conclusion"] != "success":
        bad.append(f"it is {run['status']}, {run['conclusion']}")
    began = _time(run["created_at"])
    if began <= now.released:
        bad.append("it began before the newest release was published")
    if now.time - began > MAX_AGE:
        bad.append(f"it began {run['created_at']}, over {MAX_AGE.days} days ago")
    return bad


def job_problems(jobs: Iterable[Json], flow: Workflow, event: str) -> list[str]:
    """Every job the release would run, once each and successful; and no
    other, but a push's own."""
    bad = []
    seen: dict[str, str] = {}
    for job in jobs:
        name = job["name"]
        if name in seen:
            bad.append(f"two jobs are named {name!r}")
        seen[name] = job["conclusion"] if job["status"] == "completed" else job["status"]
    pushed = flow.on_push if event == "push" else frozenset()
    for name in sorted((flow.jobs | pushed) - seen.keys()):
        bad.append(f"it has no job {name!r}")
    for name, result in sorted(seen.items()):
        if name in flow.on_push - pushed:
            if result != "skipped":
                bad.append(f"{name!r} is {result}, where only a push runs it")
        elif name not in flow.jobs | pushed:
            bad.append(f"it has a job the release does not, {name!r}")
        elif result != "success":
            bad.append(f"{name!r} is {result}")
    return bad


def artifact_problems(artifacts: Iterable[Json], flow: Workflow) -> list[str]:
    kept = [a["name"] for a in artifacts if not a["expired"]]
    wanted = (*flow.artifacts, *(re.escape(a) for a in flow.accounts))
    return [
        f"no unexpired artifact {want}"
        for want in wanted
        if not any(re.fullmatch(want, name) for name in kept)
    ]


def account_problems(name: str, account: Json, now: Now) -> list[str]:
    """What a job wrote of itself: its commit, its compiler, a leg's lock."""
    bad = []
    if account.get("commit") != now.sha:
        bad.append(f"{name} is of commit {account.get('commit')}")
    if account.get("rustc") != now.rustc:
        bad.append(f"{name} compiled with {account.get('rustc')}, and stable is {now.rustc}")
    leg = name.removeprefix("suite-")
    if name.startswith("suite-") and account.get("lock") != now.lock(leg):
        bad.append(f"{name}: its packages resolve to other versions now")
    return bad


def _account(get: Get, now: Now, artifacts: list[Json], name: str) -> Json:
    """The one JSON file of the newest unexpired artifact of that name."""
    newest = max(
        (a for a in artifacts if a["name"] == name and not a["expired"]),
        key=lambda a: (a["created_at"], a["id"]),
    )
    raw = get(f"repos/{now.repo}/actions/artifacts/{newest['id']}/zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        (inside,) = z.namelist()
        doc: Json = json.loads(z.read(inside))
    return doc


def problems(get: Get, run: Json, flow: Workflow, now: Now) -> list[str]:
    """Every reason not to accept the run; none, and it is accepted. The
    later questions cost requests, so each group is asked only of a run the
    one before let through."""
    if bad := run_problems(run, flow, now):
        return bad
    at = f"repos/{now.repo}/actions/runs/{run['id']}"
    # `latest`: a job that was run again counts by its last result, as it
    # does in the release's own run.
    if bad := job_problems(listed(get, f"{at}/jobs?filter=latest", "jobs"), flow, run["event"]):
        return bad
    artifacts = listed(get, f"{at}/artifacts", "artifacts")
    if bad := artifact_problems(artifacts, flow):
        return bad
    for name in flow.accounts:
        bad += account_problems(name, _account(get, now, artifacts, name), now)
    return bad


def lookup(get: Get, flow: Workflow, now: Now) -> tuple[Json | None, list[str]]:
    """The run that stands for the release's own call of ``flow``, or none,
    and what to say about it."""
    name = flow.path.rsplit("/", 1)[1]
    runs = listed(
        get, f"repos/{now.repo}/actions/workflows/{name}/runs?head_sha={now.sha}", "workflow_runs"
    )
    failed = [
        r
        for r in runs
        if r["event"] in EVENTS
        and r["status"] == "completed"
        and r["conclusion"] not in {"success", "cancelled", "skipped"}
    ]
    if failed:
        return None, [
            f"run {r['id']} ({r['event']}) on this commit: {r['conclusion']}" for r in failed
        ]
    if not runs:
        return None, ["it has no run on this commit"]
    said = []
    for run in sorted(runs, key=lambda r: (r["created_at"], r["id"]), reverse=True):
        bad = problems(get, run, flow, now)
        if not bad:
            return run, []
        said += [f"run {run['id']}: {b}" for b in bad[:5]]
        if len(bad) > 5:
            said.append(f"run {run['id']}: and {len(bad) - 5} more")
    return None, said


# --- the suites' lock files -----------------------------------------------------


def unpinned(text: str) -> str:
    """pyproject.toml without the Polars range, as the next-major leg's
    `unpin py-polars` step leaves it."""
    out, n = re.subn(r'"polars[<>=~!][^"]*"', '"polars"', text, count=1)
    if n != 1:
        raise RuntimeError("the polars dependency line moved")
    return out


def lock_sha(root: Path) -> str:
    return hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()


def _uv(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["uv", *args], cwd=cwd, check=True, env={**os.environ, "UV_PYTHON": FLOOR}, timeout=600
    )


def resolve(leg: str, root: Path = REPO, uv: Callable[..., None] = _uv) -> str:
    """The lock file a leg would test now. As the leg does: its edit of
    pyproject.toml, then one resolution with its `uv sync`'s flags. No
    `uv run` after that sync resolves again (each has `--no-sync`)."""
    import leg_version
    import polars_floor

    _, unpin, flags = LEGS[leg]
    floor = polars_floor.version(root)
    with tempfile.TemporaryDirectory() as tmp:
        there = Path(tmp)
        for name in ("pyproject.toml", "uv.lock"):
            shutil.copy2(root / name, there / name)
        project = there / "pyproject.toml"
        text = project.read_text(encoding="utf-8")
        if unpin:
            text = unpinned(text)
        if leg.startswith("numpy-"):
            text = leg_version.uncapped(text)
        project.write_text(text, encoding="utf-8")
        uv(there, "lock", *(f.format(floor=floor) for f in flags))
        return lock_sha(there)


# --- the release's own jobs ----------------------------------------------------


#: Each job a release may skip, and the lookup's output that must name the
#: run standing for it.
SKIPPABLE = {
    "ci": "ci_run",
    "suites": "suites_run",
    "budgets": "budgets_run",
    "oracles": "oracles_run",
}


def not_ready(needs: dict[str, Json]) -> list[str]:
    """Every job that keeps the release from its upload."""
    lookup_ = needs.get("accepted", {})
    bad = []
    for job, need in sorted(needs.items()):
        result = need["result"]
        if result == "success":
            continue
        if job == "accepted":
            # A lookup that failed accepted nothing: the calls ran, or are
            # named here as skipped.
            continue
        named = (lookup_.get("outputs") or {}).get(SKIPPABLE.get(job, ""), "")
        if (
            job in SKIPPABLE
            and result == "skipped"
            and lookup_.get("result") == "success"
            and re.fullmatch(r"[1-9]\d*", named or "")
        ):
            continue
        bad.append(f"{job} is {result}")
    for job in ("version", "build", "sign-off", *SKIPPABLE):
        if job not in needs:
            bad.append(f"{job} is not among the jobs read")
    return bad


# --- the command line -------------------------------------------------------------


def _said(*command: str) -> str:
    return subprocess.run(
        command, cwd=REPO, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


def _append(variable: str, text: str) -> None:
    if path := os.environ.get(variable):
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def _lookup(sha: str, repo: str, get: Get = _get) -> int:
    summary = ["### Runs accepted in place of this release's own", ""]
    for flow in WORKFLOWS:
        accepted = ""
        try:
            if not re.fullmatch(r"[0-9a-f]{40}", sha):
                raise RuntimeError(f"{sha!r} is not a full commit")
            released = json.loads(get(f"repos/{repo}/releases/latest"))["published_at"]
            now = Now(
                sha=sha,
                repo=repo,
                time=datetime.now(UTC),
                released=_time(released),
                rustc=_said("rustc", "-V"),
                lock=resolve,
            )
            run, why = lookup(get, flow, now)
            if run is not None:
                accepted = str(int(run["id"]))
                summary.append(
                    f"- **{flow.label}: [run {accepted}]({run['html_url']}) is accepted.** "
                    f"{run['event']} on `{sha}`, begun {run['created_at']}, attempt "
                    f"{run['run_attempt']}, its jobs all successful."
                )
        except (
            Exception,
            SystemExit,
        ) as error:  # whatever went wrong, the release tests for itself
            accepted, why = "", [f"the lookup failed: {type(error).__name__}: {error}"]
        if not accepted:
            summary.append(f"- **{flow.label}: no run is accepted, so this release runs it.**")
            summary += [f"  - {w}" for w in why]
        _append("GITHUB_OUTPUT", f"{flow.output}={accepted}\n")
    text = "\n".join(summary) + "\n"
    print(text)
    _append("GITHUB_STEP_SUMMARY", text)
    return 0


def _ready() -> int:
    needs = json.loads(os.environ["NEEDS"])
    bad = not_ready(needs)
    for line in bad:
        print(f"::error::{line}")
    if not bad:
        runs = needs.get("accepted", {}).get("outputs") or {}
        for job, output in SKIPPABLE.items():
            how = f"run {runs[output]}" if needs[job]["result"] == "skipped" else "this run"
            _append("GITHUB_STEP_SUMMARY", f"- `{job}`: passed in {how}\n")
        print(f"all {len(needs)} jobs before the upload passed")
    return 1 if bad else 0


def _record(leg: str, out: Path) -> int:
    account = {
        "commit": _said("git", "rev-parse", "HEAD"),
        "rustc": _said("rustc", "-V"),
        "lock": lock_sha(REPO),
    }
    out.write_text(json.dumps(account, indent=1) + "\n", encoding="utf-8")
    print(leg, account)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A run that stands for a release's own.")
    do = ap.add_subparsers(dest="do", required=True)
    look = do.add_parser("lookup")
    look.add_argument("--sha", required=True)
    look.add_argument("--repo", required=True)
    do.add_parser("ready")
    rec = do.add_parser("record")
    rec.add_argument("leg", choices=sorted((*LEGS, *BUILDS)))
    rec.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.do == "lookup":
        return _lookup(args.sha, args.repo)
    if args.do == "ready":
        return _ready()
    return _record(args.leg, args.out)


if __name__ == "__main__":
    sys.exit(main())
