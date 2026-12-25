"""`scripts/accepted_run.py`: a release may take a run that already passed on
its own commit, and only such a run. Every condition is held on both sides
against answers of GitHub's API in the shape it gives them (the fields of a
run, a job and an artifact as the API returned them for this repository), so
the tests run offline."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import re
import sys
import tomllib
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import workflow_model

TIER = "essential"
REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"

_spec = importlib.util.spec_from_file_location("accepted_run", REPO / "scripts" / "accepted_run.py")
assert _spec and _spec.loader
ar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ar)

SHA = "0ab74ae5b1c2d3e4f5061728394a5b6c7d8e9f00"
SLUG = "rheon-dev/rheon"
RUSTC = "rustc 1.98.0 (0123456789 2026-12-01)"
NOW = ar.Now(
    sha=SHA,
    repo=SLUG,
    time=datetime(2026, 12, 25, 12, 0, tzinfo=UTC),
    released=datetime(2026, 12, 17, 21, 35, 27, tzinfo=UTC),
    rustc=RUSTC,
    lock=lambda leg: f"lock of {leg}",
)
CI, SUITES = ar.WORKFLOWS
BOTH = pytest.mark.parametrize("flow", ar.WORKFLOWS, ids=["ci", "suites"])


def _zipped(doc: dict) -> bytes:
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("manifest.json", json.dumps(doc))
    return raw.getvalue()


class Api:
    """GitHub's answers for one workflow with one good run, to be spoiled."""

    def __init__(self, flow):
        self.flow = flow
        self.asked: list[str] = []
        self.runs = [self.run(501)]
        self.jobs = {
            501: [
                {"id": 9000 + i, "name": n, "status": "completed", "conclusion": "success"}
                for i, n in enumerate(sorted(flow.jobs))
            ]
            + [
                {"id": 9900, "name": n, "status": "completed", "conclusion": "skipped"}
                for n in sorted(flow.skipped)
            ]
        }
        names = [f"budgets-memory-{o}-part-2-python-3.12" for o in ar.OSES if flow is CI]
        names += flow.accounts
        self.artifacts = {
            501: [
                {"id": 700 + i, "name": n, "expired": False, "created_at": "2026-12-24T03:00:00Z"}
                for i, n in enumerate(names)
            ]
        }
        self.accounts = {
            a["id"]: {"commit": SHA, "rustc": RUSTC}
            | ({"lock": f"lock of {a['name'][6:]}"} if a["name"].startswith("suite-") else {})
            for a in self.artifacts[501]
        }

    def run(self, number, **change):
        return {
            "id": number,
            "path": self.flow.path,
            "event": "workflow_dispatch",
            "status": "completed",
            "conclusion": "success",
            "head_sha": SHA,
            "head_branch": "main",
            "created_at": "2026-12-24T01:00:00Z",
            "run_attempt": 1,
            "html_url": f"https://github.com/{SLUG}/actions/runs/{number}",
            "head_repository": {"full_name": SLUG},
            "repository": {"full_name": SLUG},
            **change,
        }

    def job(self, name):
        return next(j for j in self.jobs[501] if j["name"] == name)

    def artifact(self, name):
        return next(a for a in self.artifacts[501] if a["name"] == name)

    def __call__(self, path: str) -> bytes:
        self.asked.append(path)
        root = f"repos/{SLUG}/actions/"
        assert path.startswith(root), path
        rest = path.removeprefix(root)
        if m := re.fullmatch(r"artifacts/(\d+)/zip", rest):
            return _zipped(self.accounts[int(m[1])])
        rest, query = rest.split("?")
        q = dict(p.split("=") for p in query.split("&"))
        if rest == f"workflows/{self.flow.path.rsplit('/', 1)[1]}/runs":
            assert q["head_sha"] == SHA
            key, found = "workflow_runs", self.runs
        elif m := re.fullmatch(r"runs/(\d+)/jobs", rest):
            assert q["filter"] == "latest"
            key, found = "jobs", self.jobs[int(m[1])]
        else:
            m = re.fullmatch(r"runs/(\d+)/artifacts", rest)
            assert m, rest
            key, found = "artifacts", self.artifacts[int(m[1])]
        size, page = int(q["per_page"]), int(q["page"])
        shown = found[(page - 1) * size : page * size]
        return json.dumps({"total_count": len(found), key: shown}).encode()

    def lookup(self, now=NOW):
        run, why = ar.lookup(self, self.flow, now)
        assert (run is None) == bool(why), why
        return (run and run["id"]), "\n".join(why)


# --- the run itself -------------------------------------------------------------------


@BOTH
def test_a_full_run_that_passed_on_this_commit_is_accepted(flow):
    assert Api(flow).lookup() == (501, "")


@BOTH
def test_the_weekly_run_counts_as_a_dispatched_one_does(flow):
    api = Api(flow)
    api.runs = [api.run(501, event="schedule")]
    assert api.lookup() == (501, "")


@BOTH
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"head_sha": "1" + SHA[1:]}, "it is of commit 1ab74"),
        ({"head_sha": SHA[:12]}, "it is of commit"),
        ({"event": "push"}, "a push started it"),
        ({"event": "pull_request"}, "a pull_request started it"),
        ({"event": "pull_request_target"}, "a pull_request_target started it"),
        ({"event": "workflow_run"}, "a workflow_run started it"),
        ({"head_branch": "vm/something"}, "not main"),
        ({"head_repository": {"full_name": "someone/rheon"}}, "it is of someone/rheon"),
        ({"head_repository": None}, "it is of None"),
        ({"repository": {"full_name": "someone/rheon"}}, "not rheon-dev/rheon"),
        ({"path": ".github/workflows/other.yml"}, "other.yml"),
        ({"path": ".github/workflows/release.yml"}, "release.yml"),
        ({"status": "in_progress", "conclusion": None}, "it is in_progress"),
        ({"status": "queued", "conclusion": None}, "it is queued"),
        ({"conclusion": "cancelled"}, "completed, cancelled"),
    ],
)
def test_a_run_of_anything_else_is_not(flow, change, why):
    api = Api(flow)
    api.runs = [api.run(501, **change)]
    got, said = api.lookup()
    assert got is None and why in said, said
    # Refused by its own record: none of its jobs was even read.
    assert len(api.asked) == 1


@BOTH
def test_no_run_on_the_commit_accepts_nothing(flow):
    api = Api(flow)
    api.runs = []
    assert api.lookup() == (None, "it has no run on this commit")


@BOTH
def test_a_run_from_before_the_newest_release_is_stale(flow):
    """The suite reads every release on PyPI, so a release changes it."""
    for created, accepted in (
        ("2026-12-19T00:00:00Z", True),
        ("2026-12-18T13:00:00Z", True),
    ):
        api = Api(flow)
        api.runs = [api.run(501, created_at=created)]
        assert (api.lookup()[0] == 501) is accepted
        released = datetime.fromisoformat(created.replace("Z", "+00:00"))
        got, said = api.lookup(NOW._replace(released=released))
        assert got is None and "before the newest release" in said
        just_before = NOW._replace(released=released - timedelta(seconds=1))
        assert api.lookup(just_before)[0] == 501


@BOTH
def test_a_run_is_good_for_a_week(flow):
    api = Api(flow)
    began = datetime(2026, 12, 24, 1, 0, tzinfo=UTC)
    assert api.lookup(NOW._replace(time=began + ar.MAX_AGE))[0] == 501
    got, said = api.lookup(NOW._replace(time=began + ar.MAX_AGE + timedelta(seconds=1)))
    assert got is None and "over 7 days ago" in said


# --- its jobs --------------------------------------------------------------------------


@BOTH
@pytest.mark.parametrize("result", ["failure", "skipped", "cancelled", "timed_out", None])
def test_one_job_that_did_not_succeed_refuses_the_run(flow, result):
    """Whatever the run's own conclusion says: it is `success` too where a
    `continue-on-error` job failed and where jobs were skipped."""
    for name in sorted(flow.jobs):
        api = Api(flow)
        api.job(name)["conclusion"] = result
        got, said = api.lookup()
        assert got is None and f"{name!r} is {result}" in said, (name, said)


def test_a_run_without_macos_is_refused():
    """A push's CI, were its event ever to pass for another's."""
    api = Api(CI)
    api.jobs[501] = [j for j in api.jobs[501] if "macos" not in j["name"]]
    got, said = api.lookup()
    assert got is None and "it has no job 'extension (macos-latest)'" in said


@BOTH
def test_one_missing_extra_unfinished_or_doubled_job_refuses_the_run(flow):
    name = sorted(flow.jobs)[-1]
    api = Api(flow)
    api.jobs[501].remove(api.job(name))
    assert f"it has no job {name!r}" in api.lookup()[1]
    api = Api(flow)
    api.jobs[501].append({**api.job(name), "name": "another"})
    assert "it has a job the release does not, 'another'" in api.lookup()[1]
    api = Api(flow)
    api.job(name).update(status="in_progress", conclusion=None)
    assert f"{name!r} is in_progress" in api.lookup()[1]
    api = Api(flow)
    api.jobs[501].append(dict(api.job(name)))
    assert "two jobs are named" in api.lookup()[1]


def test_only_the_reference_may_be_skipped_and_it_must_be():
    api = Api(CI)
    api.job("docs")["conclusion"] = "success"
    assert "'docs' is success, where the release skips it" in api.lookup()[1]


# --- what else ran on the commit ---------------------------------------------------------


@BOTH
@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "schedule"])
@pytest.mark.parametrize("created", ["2026-12-23T01:00:00Z", "2026-12-24T09:00:00Z"])
def test_another_run_that_failed_on_the_commit_refuses_every_run(flow, event, created):
    api = Api(flow)
    other = api.run(502, event=event, conclusion="failure", created_at=created)
    api.runs.append(other)
    got, said = api.lookup()
    assert got is None and f"run 502 ({event}) on this commit: failure" in said
    other["conclusion"] = "timed_out"
    assert api.lookup()[0] is None
    # A cancelled run says nothing of the code, and one in flight nothing yet.
    other["conclusion"] = "cancelled"
    assert api.lookup()[0] == 501
    other.update(status="in_progress", conclusion=None)
    assert api.lookup()[0] == 501


@BOTH
def test_a_pull_requests_failure_cannot_hold_a_release_back(flow):
    api = Api(flow)
    api.runs.append(api.run(502, event="pull_request", conclusion="failure"))
    assert api.lookup()[0] == 501


@BOTH
def test_the_newest_run_that_holds_is_the_one_accepted(flow):
    api = Api(flow)
    api.runs.append(api.run(503, created_at="2026-12-24T05:00:00Z"))
    for table in (api.jobs, api.artifacts):
        table[503] = copy.deepcopy(table[501])
    assert api.lookup()[0] == 503
    next(j for j in api.jobs[503] if j["conclusion"] == "success")["conclusion"] = "skipped"
    assert api.lookup()[0] == 501


# --- what it left behind -------------------------------------------------------------------


@BOTH
def test_every_artifact_the_release_reads_must_still_be_there(flow):
    for name in [a["name"] for a in Api(flow).artifacts[501]]:
        api = Api(flow)
        api.artifact(name)["expired"] = True
        got, said = api.lookup()
        assert got is None and "no unexpired artifact" in said, name
        api = Api(flow)
        api.artifacts[501].remove(api.artifact(name))
        assert api.lookup()[0] is None, name


def test_the_memory_of_another_python_is_not_the_baselines():
    api = Api(CI)
    api.artifact("budgets-memory-macos-latest-part-2-python-3.12")["name"] = (
        "budgets-memory-macos-latest-part-2-python-3.14"
    )
    assert api.lookup()[0] is None


@BOTH
@pytest.mark.parametrize(
    ("field", "value"),
    [("commit", "1" + SHA[1:]), ("commit", None), ("rustc", "rustc 1.97.0"), ("rustc", None)],
)
def test_each_build_is_of_this_commit_by_todays_compiler(flow, field, value):
    for name in flow.accounts:
        api = Api(flow)
        api.accounts[api.artifact(name)["id"]][field] = value
        got, said = api.lookup()
        assert got is None and name in said and str(value) in said, said


def test_a_newer_polars_or_numpy_makes_a_suites_run_stale():
    for leg in ar.LEGS:
        lock = {name: f"lock of {name}" for name in ar.LEGS}
        api = Api(SUITES)
        assert api.lookup(NOW._replace(lock=lock.__getitem__))[0] == 501
        lock[leg] = "a newer version"
        got, said = api.lookup(NOW._replace(lock=lock.__getitem__))
        assert got is None and f"suite-{leg}: its packages resolve to other versions now" in said


# --- the API ---------------------------------------------------------------------------------


def test_a_long_list_is_read_to_its_end():
    """36 failures on page two would read as a pass from page one alone."""
    rows = [{"n": i} for i in range(230)]

    def get(path):
        page = int(path.rsplit("page=", 1)[1])
        return json.dumps(
            {"total_count": 230, "jobs": rows[(page - 1) * 100 : page * 100]}
        ).encode()

    assert ar.listed(get, "x?filter=latest", "jobs") == rows

    def short(path):
        return json.dumps(
            {"total_count": 230, "jobs": rows[:100] if path.endswith("&page=1") else []}
        ).encode()

    with pytest.raises(RuntimeError, match="100 of 230 jobs read"):
        ar.listed(short, "x", "jobs")


@pytest.fixture
def run_lookup(tmp_path, monkeypatch, capsys):
    """The command, as release.yml runs it: its exit status, its outputs and
    its summary, against both workflows' answers."""
    out, summary = tmp_path / "out", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(ar, "_said", lambda *a: RUSTC)
    monkeypatch.setattr(ar, "resolve", lambda leg: f"lock of {leg}")

    def run(ci, suites, sha=SHA):
        for path in (out, summary):
            path.write_text("", encoding="utf-8")
        published = (datetime.now(UTC) - timedelta(days=2)).isoformat().replace("+00:00", "Z")
        began = (datetime.now(UTC) - timedelta(days=1)).isoformat().replace("+00:00", "Z")
        for api in (ci, suites):
            for r in api.runs:
                r["created_at"] = began

        def get(path):
            if path == f"repos/{SLUG}/releases/latest":
                return json.dumps({"published_at": published}).encode()
            number = re.search(r"/(?:runs|artifacts)/(\d+)", path)
            suite = "suites.yml" in path or (number and int(number[1]) >= 1000)
            return (suites if suite else ci)(path)

        status = ar._lookup(sha, SLUG, get)
        said = dict(line.split("=") for line in out.read_text(encoding="utf-8").splitlines())
        return status, said, summary.read_text(encoding="utf-8")

    return run


def _suites_api():
    """The suites' answers under numbers of their own, beside CI's."""
    api = Api(SUITES)
    api.runs = [api.run(1501)]
    api.jobs[1501] = api.jobs[501]
    api.artifacts[1501] = [{**a, "id": a["id"] + 1000} for a in api.artifacts[501]]
    api.accounts = {k + 1000: v for k, v in api.accounts.items()}
    return api


def test_the_summary_names_the_run_accepted_or_each_reason(run_lookup):
    status, said, summary = run_lookup(Api(CI), _suites_api())
    assert (status, said) == (0, {"ci_run": "501", "suites_run": "1501"})
    assert f"[run 501](https://github.com/{SLUG}/actions/runs/501) is accepted" in summary
    ci = Api(CI)
    ci.job("lint")["conclusion"] = "failure"
    status, said, summary = run_lookup(ci, _suites_api())
    assert (status, said) == (0, {"ci_run": "", "suites_run": "1501"})
    assert "CI: no run is accepted, so this release runs it" in summary
    assert "run 501: 'lint' is failure" in summary


def test_whatever_goes_wrong_the_release_runs_the_tests_itself(run_lookup, monkeypatch):
    class Down(Api):
        def __call__(self, path):
            raise RuntimeError("HTTP 502")

    status, said, summary = run_lookup(Down(CI), _suites_api())
    assert (status, said) == (0, {"ci_run": "", "suites_run": "1501"})
    assert "the lookup failed: RuntimeError: HTTP 502" in summary
    # A field the API no longer gives, and a script that exits.
    bare = Api(CI)
    del bare.runs[0]["event"]
    assert run_lookup(bare, _suites_api())[1]["ci_run"] == ""
    monkeypatch.setattr(ar, "resolve", lambda leg: sys.exit("no polars line"))
    status, said, _ = run_lookup(Api(CI), _suites_api())
    assert (status, said) == (0, {"ci_run": "501", "suites_run": ""})
    # A short sha could be another commit's.
    assert run_lookup(Api(CI), _suites_api(), sha=SHA[:9])[1] == {"ci_run": "", "suites_run": ""}


# --- the verdict before the upload -----------------------------------------------------------


def _needs(**change):
    jobs = workflow_model.load(WORKFLOWS / "release.yml")["jobs"]["ready"]["needs"]
    needs = {j: {"result": "success", "outputs": {}} for j in jobs}
    needs["accepted"]["outputs"] = {"ci_run": "", "suites_run": ""}
    for job, value in change.items():
        needs[job.replace("_", "-")].update(value)
    return needs


SKIPPED = {"result": "skipped"}
FOUND = {"outputs": {"ci_run": "501", "suites_run": "1501"}}


def test_a_release_that_ran_everything_is_ready():
    assert ar.not_ready(_needs()) == []
    # The lookup is no test: a release whose lookup failed ran both itself.
    for result in ("failure", "cancelled"):
        assert ar.not_ready(_needs(accepted={"result": result, "outputs": {}})) == []


def test_a_skipped_ci_is_ready_only_beside_the_run_that_stands_for_it():
    assert ar.not_ready(_needs(accepted=FOUND, ci=SKIPPED, suites=SKIPPED)) == []
    assert ar.not_ready(_needs(ci=SKIPPED)) == ["ci is skipped"]
    one = {"outputs": {"ci_run": "501", "suites_run": ""}}
    assert ar.not_ready(_needs(accepted=one, ci=SKIPPED, suites=SKIPPED)) == ["suites is skipped"]
    for result in ("failure", "cancelled", "skipped"):
        lookup = {**FOUND, "result": result}
        assert ar.not_ready(_needs(accepted=lookup, ci=SKIPPED)) == ["ci is skipped"]
    for number in ("0", "none", "50 1", None):
        lookup = {"outputs": {"ci_run": number, "suites_run": ""}}
        assert ar.not_ready(_needs(accepted=lookup, ci=SKIPPED)) == ["ci is skipped"], number


@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped"])
def test_every_other_job_must_have_succeeded(result):
    """And a CI that ran and failed is never excused by a run found."""
    for job in _needs():
        if job == "accepted":
            continue
        needs = _needs(accepted=FOUND)
        needs[job]["result"] = result
        excused = job in ar.SKIPPABLE and result == "skipped"
        assert ar.not_ready(needs) == ([] if excused else [f"{job} is {result}"])


def test_a_verdict_on_fewer_jobs_is_refused():
    needs = _needs()
    del needs["ci"]
    assert ar.not_ready(needs) == ["ci is not among the jobs read"]


def test_the_verdict_is_the_commands_exit_status(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "s"))
    monkeypatch.setenv("NEEDS", json.dumps(_needs(accepted=FOUND, ci=SKIPPED)))
    assert ar.main(["ready"]) == 0
    assert "`ci`: passed in run 501" in (tmp_path / "s").read_text(encoding="utf-8")
    monkeypatch.setenv("NEEDS", json.dumps(_needs(build={"result": "failure"})))
    assert ar.main(["ready"]) == 1
    assert "::error::build is failure" in capsys.readouterr().out


# --- held to the workflows -------------------------------------------------------------------


@BOTH
def test_the_jobs_asked_for_are_the_ones_a_dispatch_runs(flow):
    """The list is written out in the script, so that a run is held to what
    this commit's workflow does; a leg added to the matrix and not to the
    list, or dropped from either, fails here."""
    workflow = workflow_model.load(REPO / flow.path)
    ran = workflow_model.jobs(workflow, "workflow_dispatch")
    names = [j.name for j in ran]
    assert len(names) == len(set(names))
    assert set(names) == flow.jobs
    assert set(workflow["jobs"]) - {j.key for j in ran} == flow.skipped
    # Neither a push nor a pull request runs them all.
    for event in ("push", "pull_request"):
        if event in workflow["on"]:
            other = {j.name for j in workflow_model.jobs(workflow, event)}
            assert flow.jobs - other, event


@BOTH
def test_a_run_of_these_workflows_has_no_input(flow):
    """The API does not show a run's inputs, so one that could be told to do
    less could not be told from one that did everything."""
    on = workflow_model.load(REPO / flow.path)["on"]
    assert not (on["workflow_dispatch"] or {}).get("inputs")
    assert not (on["workflow_call"] or {}).get("inputs")


def test_the_two_calls_with_an_input_are_never_accepted():
    release = workflow_model.load(WORKFLOWS / "release.yml")["jobs"]
    called = {j: s["uses"].removeprefix("./") for j, s in release.items() if "uses" in s}
    assert {j for j, s in release.items() if s.get("with")} == {"budgets", "oracles"}
    assert {called[j] for j in ar.SKIPPABLE} == {f.path for f in ar.WORKFLOWS}
    assert {f.output for f in ar.WORKFLOWS} == set(ar.SKIPPABLE.values())


def _names(workflow, wanted):
    """The artifact names a dispatched run uploads, filled in."""
    found = set()
    for job in workflow_model.jobs(workflow, "workflow_dispatch"):
        own = {f"matrix.{k}": v for k, v in job.matrix.items()}
        for step in workflow["jobs"][job.key]["steps"]:
            name = str(step.get("with", {}).get("name", ""))
            if "upload-artifact" in str(step.get("uses", "")) and name.startswith(wanted):
                found.add(workflow_model.render(name, own))
    return found


def test_the_artifacts_asked_for_are_the_ones_the_jobs_leave():
    ci = workflow_model.load(REPO / CI.path)
    assert _names(ci, "built-by-") == set(CI.accounts)
    memory = _names(ci, "budgets-memory-")
    for pattern in CI.artifacts:
        assert any(re.fullmatch(pattern, name) for name in memory), pattern
    assert _names(workflow_model.load(REPO / SUITES.path), "suite-") == set(SUITES.accounts)


def test_the_floor_python_is_the_declared_one():
    meta = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["requires-python"] == f">={ar.FLOOR}"


# --- the lock file of each leg ---------------------------------------------------------------


def _leg_steps():
    """Each leg's own `run` steps, its matrix filled in."""
    workflow = workflow_model.load(REPO / SUITES.path)
    for job in workflow_model.jobs(workflow, "workflow_dispatch"):
        own = {f"matrix.{k}": v for k, v in job.matrix.items()}
        own["steps.floor.outputs.version"] = own["steps.want.outputs.version"] = "1.2.3"
        steps = [
            workflow_model.render(str(s["run"]), own)
            for s in workflow["jobs"][job.key]["steps"]
            if "run" in s and workflow_model.evaluate(s.get("if", "true"), own)
        ]
        yield job, steps


def test_each_leg_is_resolved_again_as_it_was_resolved():
    """The lookup resolves with the flags the leg's `uv sync` has, after the
    unpin or the uncapping the leg makes, and the leg records its lock last."""
    legs = {}
    for job, steps in _leg_steps():
        (record,) = [s for s in steps if "accepted_run.py record" in s]
        leg = record.split("record ")[1].split()[0].strip('"')
        assert record == steps[-1] and "pytest" in steps[-3], leg
        (sync,) = [s for s in steps if s.startswith("uv sync")]
        # `--no-install-project` chooses what is installed, not what is locked.
        assert sync.split()[2] == "--no-install-project", leg
        flags = tuple(w.strip('"') for w in sync.split()[3:])
        uncaps = any("leg_version.py uncap numpy" in s for s in steps)
        assert uncaps == leg.startswith("numpy-"), leg
        unpins = any("the polars dependency line moved" in s for s in steps)
        legs[leg] = (job.name, unpins, flags)
    want = {
        leg: (name, unpin, tuple(f.format(floor="1.2.3") for f in flags))
        for leg, (name, unpin, flags) in ar.LEGS.items()
    }
    assert legs == want


@pytest.mark.pins
def test_the_unpin_is_the_legs_own(tmp_path, monkeypatch):
    """Marked `pins`: on the leg itself the range is dropped already."""
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    (script,) = [
        s for _, steps in _leg_steps() for s in steps if "the polars dependency line moved" in s
    ]
    monkeypatch.chdir(tmp_path)
    body = script.split("<<'PY'\n")[1].split("\nPY")[0]
    # The leg runs on Linux; this test runs on Windows too, whose default
    # encoding is another.
    body = body.replace("read_text()", "read_text(encoding='utf-8')")
    body = body.replace("write_text(s)", "write_text(s, encoding='utf-8')")
    exec(body, {})  # noqa: S102
    left = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert left == ar.unpinned(text) != text
    with pytest.raises(RuntimeError, match="moved"):
        ar.unpinned(left)


@pytest.mark.pins
def test_a_resolution_is_of_a_copy_and_reads_the_lock_it_ends_with(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    for name in ("pyproject.toml", "uv.lock"):
        (tmp_path / name).write_bytes((REPO / name).read_bytes())
    before = ar.lock_sha(tmp_path)
    calls = []

    def uv(there, *args):
        assert there != tmp_path
        calls.append(args)
        with (there / "uv.lock").open("ab") as f:
            f.write(b"# moved\n")

    assert ar.resolve("polars-floor", tmp_path, uv) != before
    floor = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (polars,) = floor["optional-dependencies"]["polars"]
    version = re.fullmatch(r"polars>=([\d.]+),<\d+", polars)[1]
    assert calls == [
        ("lock", "--upgrade-package", f"polars=={version}",
         "--upgrade-package", f"polars-runtime-32=={version}"),
    ]  # fmt: skip
    assert ar.lock_sha(tmp_path) == before


@pytest.mark.pins
@pytest.mark.parametrize("leg", sorted(ar.LEGS))
def test_a_leg_is_resolved_from_the_project_file_the_leg_leaves(leg, monkeypatch):
    """The next-major leg drops the Polars range and the NumPy legs lift the
    caps on NumPy; the other legs edit nothing."""
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    seen = []
    ar.resolve(
        leg, REPO, lambda there, *_: seen.append((there / "pyproject.toml").read_text("utf-8"))
    )
    lifted = text.replace("[tool.uv]\n", '[tool.uv]\noverride-dependencies = ["numpy"]\n')
    want = {"polars-next": ar.unpinned(text), "numpy-newest": lifted, "numpy-next": lifted}
    assert seen == [want.get(leg, text)]


def test_a_leg_records_what_it_tested(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "_said", lambda *a: SHA if a[0] == "git" else RUSTC)
    out = tmp_path / "leg.json"
    assert ar.main(["record", "numpy-newest", "--out", str(out)]) == 0
    account = json.loads(out.read_text(encoding="utf-8"))
    assert account == {"commit": SHA, "rustc": RUSTC, "lock": ar.lock_sha(REPO)}
