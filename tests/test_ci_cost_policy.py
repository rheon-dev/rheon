"""The CI cost policy, pinned.

Actions minutes are metered while this repository is private, unevenly: macOS
bills at 10x and Windows at 2x Linux. A single day of pushes spent 2,270
billed minutes. The largest single line item was not a slow build -- it was a
matrix expression that read

    github.event_name == 'push' && [ubuntu, windows] || [ubuntu, macos, windows]

whose *fallback* branch, taken by every pull request, was the expensive one.
One dependabot PR then spent 830 minutes, 37% of the month, on four macOS jobs,
while the comment above it said macOS ran "weekly, on demand, and on release
tags".

Since 2026-11-30 macOS is off every push and pull request as well, public
repository or not: its runners are scarce (jobs sat queued for hours) and bill
at ten times the list price, and every push to main has passed the full gate on
macOS arm64 on the exact sha first. It stays in the weekly run and in a manual
dispatch.

A comment cannot enforce that. These tests can: they read the workflows and
assert the properties that keep the bill bounded. They are cheap, they run on
every commit, and they fail loudly when someone widens the matrix or removes a
timeout without meaning to.
"""

import json
import pathlib
import re
import subprocess
import tomllib
from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml

import workflow_model

TIER = "essential"

REPO = pathlib.Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO / ".github/workflows").glob("*.yml"))
assert WORKFLOWS, "no workflows found"


def load(path):
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML parses the `on:` key as the boolean True.
    d["on"] = d.pop(True, d.get("on"))
    return d


ALL = {p.name: load(p) for p in WORKFLOWS}
CI = ALL["ci.yml"]
#: The jobs of ci.yml whose OS matrix follows the cost policy: the test
#: matrix, and the bit-for-bit comparison with the newest release.
MATRIX_JOBS = ["test", "bits"]
#: The jobs beside them that take their image's build from another job, by
#: that job (``TestOneBuildIsTestedByEveryShard``).
BUILT_ELSEWHERE = {
    "test-macos": "extension-macos",
    "test-windows": "extension-windows",
    "bits-macos": "extension-macos",
}
BUILDERS = sorted(set(BUILT_ELSEWHERE.values()))


class TestEveryJobIsBounded:
    """A job with no timeout runs for GitHub's default six hours. On Windows
    that is 720 billed minutes for one hung step; on macOS, 3,600."""

    #: Jobs allowed past two hours, with their cap. The weekly mutation
    #: shards run on Linux, only while the repository is public or by hand,
    #: and stop cargo-mutants well inside the limit (task 155); 350 minutes
    #: since 2026-10-11, inside GitHub's 360, as room for a slow week.
    LONGER = {("mutants.yml", "weekly"): 350}

    #: Jobs allowed past two hours on every push, on Linux: the changed
    #: lines' mutation shards, whose stop is 300 minutes since 2026-10-11
    #: (the user: "Ensure that the GitHub mutants run has plenty of headroom
    #: not to fail its next run"; the slowest shard of the push of 5cb8f7e
    #: took 98). The repository is public, so a longer job costs nothing; a
    #: shard stopped short leaves mutants untested and fails its report. Then
    #: 20 minutes for the tests that caught its mutants, on the unmutated
    #: tree. And the one baseline of those shards, estimated at 60 to 90
    #: minutes, where a slow runner took 1.9 times a fast one.
    #: The second round of those shards has their steps and their limit.
    LONGER_ON_PUSH = {
        ("mutants.yml", "changed"): 350,
        ("mutants.yml", "rest"): 350,
        ("mutants.yml", "baseline"): 180,
    }

    #: Jobs allowed past two hours on any OS while the repository is public,
    #: and held to two hours if it is private again: CI's test matrix, whose
    #: Windows legs' Rust build took 33 to 78 minutes from a warm cache on
    #: 2026-10-13, and one was cancelled at 120 after its tests had passed;
    #: `windows-2022`'s two-thread legs took 2.4 to 2.9 hours by 2026-10-28,
    #: and one was cancelled at 180 two minutes short of passing; 2.1.0's
    #: release run (47204514299) cancelled the macOS, Python 3.14 leg at
    #: 300, so it has 355, GitHub's 360 less five minutes. Since task 585
    #: each leg is split into parts sized for about two hours on the
    #: slowest runner seen (`TestTheSuiteIsSplitIntoParts`), and 355 is the
    #: headroom a release, which waits for every part, keeps.
    #: The release's wheel builds and its suites on the newest, floor and next
    #: Polars and NumPy: in 2.1.0's release run (47128644124) the Intel macOS
    #: wheel alone took 1h43m and the suites were cut at 60 minutes, 75-85%
    #: done, and in run 47336142302 the newest NumPy and Polars suites ran past
    #: 2 hours on slow runners; a release is dispatched by hand, a few times a year.
    #: The cpu-paths legs: the SDE legs crept from 24-46 minutes on 2026-11-21
    #: to 80-120, and five were cancelled at 120 mid-test in run 50532743740.
    #: The canary's three legs, the same suites weekly and monthly: cut at 60
    #: and 120 minutes in every run from 2026-11-23 to 2026-12-21, so a new
    #: Polars or NumPy that broke rheon would have gone unseen.
    LONGER_WHILE_PUBLIC = {
        ("ci.yml", "test"): 355,
        ("ci.yml", "test-macos"): 355,
        ("ci.yml", "test-macos-rust"): 355,
        ("ci.yml", "test-windows"): 355,
        ("ci.yml", "extension-macos"): 240,
        ("ci.yml", "extension-windows"): 240,
        ("release.yml", "build"): 240,
        ("suites.yml", "next-polars"): 240,
        ("suites.yml", "floor-polars"): 240,
        ("suites.yml", "next-numpy"): 240,
        ("cpu-paths.yml", "sde"): 240,
        ("cpu-paths.yml", "oracles"): 240,
        ("polars-canary.yml", "latest-polars"): 240,
        ("polars-canary.yml", "next-numpy"): 240,
        ("polars-canary.yml", "floor-polars"): 240,
    }

    @pytest.mark.parametrize("name", sorted(ALL))
    def test_every_job_has_a_timeout(self, name):
        for job, spec in ALL[name].get("jobs", {}).items():
            # A job that calls a reusable workflow takes no timeout; the
            # called workflow's jobs carry theirs, and are checked here too.
            if "uses" in spec:
                continue
            assert "timeout-minutes" in spec, f"{name}:{job} has no timeout-minutes"
            timeout = spec["timeout-minutes"]
            if (name, job) in self.LONGER_WHILE_PUBLIC:
                # Longer only while public: the expression gives 120 or less
                # to a private repository.
                m = re.fullmatch(
                    r"\$\{\{ github\.event\.repository\.private && (\d+) \|\| (\d+) \}\}",
                    str(timeout),
                )
                assert m, f"{name}:{job} timeout {timeout!r} is not the public/private form"
                private, public = int(m.group(1)), int(m.group(2))
                assert 0 < private <= 120, (name, job, private)
                assert 0 < public <= self.LONGER_WHILE_PUBLIC[(name, job)], (name, job, public)
                continue
            cap = {**self.LONGER, **self.LONGER_ON_PUSH}.get((name, job), 120)
            assert 0 < timeout <= cap, f"{name}:{job} timeout is not sane"

    def test_a_longer_job_on_every_push_runs_on_linux(self):
        for name, job in self.LONGER_ON_PUSH:
            assert ALL[name]["jobs"][job]["runs-on"] == "ubuntu-latest", (name, job)

    def test_a_longer_job_runs_only_on_linux_while_public_or_by_hand(self):
        for (name, job), _ in self.LONGER.items():
            spec = ALL[name]["jobs"][job]
            assert spec["runs-on"] == "ubuntu-latest", (name, job)
            cond = " ".join(spec["if"].split())
            assert "github.event.repository.private == false" in cond, (name, job)
            assert cond.replace("(", "").replace(")", "").count("||") == 1, (name, job)
            assert "github.event_name == 'workflow_dispatch'" in cond, (name, job)

    @pytest.mark.parametrize("name", sorted(ALL))
    def test_every_workflow_has_a_concurrency_group(self, name):
        """Without one, pushing twice in a minute pays for both runs."""
        assert "concurrency" in ALL[name], f"{name} has no concurrency group"

    @pytest.mark.parametrize("name", sorted(set(ALL) - {"release.yml", "mutants.yml"}))
    def test_superseded_runs_are_cancelled(self, name):
        assert ALL[name]["concurrency"].get("cancel-in-progress") is True

    def test_a_scheduled_run_cannot_cancel_a_push(self):
        """ci.yml runs on a schedule as well as on push; with the event out of
        its group, the Monday run and a push to main shared one group under
        `cancel-in-progress`, so one cancelled the other, and a cancelled push
        run publishes no reference (task 160, CI8). mutants.yml carries the
        event for the same reason."""
        group = ALL["ci.yml"]["concurrency"]["group"]
        assert "github.event_name" in group, group

    def test_releases_queue_rather_than_cancel(self):
        """The one place where cancelling costs more than it saves: a
        superseded release run may be midway through publishing to PyPI."""
        assert ALL["release.yml"]["concurrency"].get("cancel-in-progress") is False

    def test_test_impact_shards_are_bounded_in_parallel(self):
        """The coverage-map builders run sharded after CI on main and nightly,
        and cap their concurrent jobs so half the twenty-runner pool stays free."""
        jobs = ALL["test-impact.yml"]["jobs"]
        rust = jobs["rust"]["strategy"]["max-parallel"]
        python = jobs["python"]["strategy"]["max-parallel"]
        assert 1 <= rust <= 4 and 1 <= python <= 6 and rust + python <= 10, (rust, python)


class TestTheMatrixDefaultsToCheap:
    def test_lint_never_leaves_linux(self):
        """fmt/clippy/ruff read source, not platform behaviour. Windows lint
        cost 35 minutes a run (70 billed) to re-derive an identical answer."""
        lint = CI["jobs"]["lint"]
        assert lint["runs-on"] == "ubuntu-latest"
        assert "strategy" not in lint, "lint must not be a matrix job"

    def test_lint_does_not_build_the_extension(self):
        """The maturin build is the most expensive step in the job and lint
        never imports the package."""
        steps = CI["jobs"]["lint"]["steps"]
        syncs = [s for s in steps if "uv sync" in str(s.get("run", ""))]
        assert syncs, "lint no longer syncs at all -- check this test"
        for s in syncs:
            assert "--no-install-project" in s["run"], "lint is building the extension again"
        # ...and `uv run` must not silently put it back.
        for s in steps:
            run = str(s.get("run", ""))
            if run.startswith("uv run"):
                assert s.get("env", {}).get("UV_NO_SYNC") == "1", f"{run!r} may re-sync"

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_the_expensive_runners_are_opt_in_not_opt_out(self, job):
        """The regression that cost 830 minutes: the *fallback* branch of the
        expression must be the cheap one, since fallback is what unforeseen
        event types get."""
        expr = " ".join(str(CI["jobs"][job]["strategy"]["matrix"]["os"]).split())
        fallback = expr.rsplit("||", 1)[-1]
        assert "macos" not in fallback, f"macOS is the fallback branch: {fallback}"
        assert "windows" not in fallback, f"Windows is the fallback branch: {fallback}"
        assert "ubuntu" in fallback

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_visibility_test_fails_safe_on_a_missing_field(self, job):
        """`private == false` is deliberate: an event payload with no
        repository yields null, and null == false is false, so the cheap
        branch is taken. `private` alone, or `!private`, would invert that."""
        expr = " ".join(str(CI["jobs"][job]["strategy"]["matrix"]["os"]).split())
        assert "github.event.repository.private == false" in expr

    @pytest.mark.parametrize("job", ["extension-macos", "test-macos-rust"])
    def test_macos_runs_by_dispatch_a_public_schedule_or_a_releases_public_push(self, job):
        """macOS runners are scarce and bill at 10x: no push or pull request
        reaches one, but the push a release will be dispatched on, whose run
        the release takes in place of its own. The two jobs that start macOS
        ask it in the same words, and no matrix names macOS beside another
        OS; what `release-push` did not say, on any event, is not a yes."""
        spec = CI["jobs"][job]
        assert spec["needs"] == "release-push"
        assert spec["strategy"]["matrix"]["os"] == ["macos-latest"]
        assert spec["if"] == CI["jobs"]["extension-macos"]["if"]
        for other in MATRIX_JOBS:
            assert "macos" not in str(CI["jobs"][other]["strategy"]["matrix"]["os"]), other
        for private in (False, True, None):
            for release in ("true", "false", ""):
                for event in ("push", "pull_request", "schedule", "workflow_dispatch", "release"):
                    context = {
                        "cancelled": False,
                        "github.event_name": event,
                        "github.event.repository.private": private,
                        "needs.release-push.outputs.release": release,
                    }
                    want = event == "workflow_dispatch" or (
                        private is False and (event == "schedule" or release == "true")
                    )
                    got = bool(workflow_model.evaluate(spec["if"], context))
                    assert got is want, context

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_a_public_push_or_pull_request_gets_linux_and_windows_only(self, job):
        (clause,) = [c for c in _clauses(job) if "'pull_request'" in c]
        assert "github.event_name == 'push'" in clause
        assert "github.event_name == 'pull_request'" in clause
        assert "private == false" in clause
        assert "macos" not in clause
        assert _os_list(clause) == _os_list(self._windows_clause(job)), clause
        assert "ubuntu-latest" in clause and "windows-latest" in clause

    @staticmethod
    def _windows_clause(job):
        """The dispatch's and the schedule's clause."""
        (clause,) = [c for c in _clauses(job) if "'schedule'" in c]
        return clause

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_the_other_clauses(self, job):
        """A dispatch and a schedule take Linux and Windows, as a public push
        does; the fallback is Linux alone. Their macOS legs are jobs of
        their own (`test_the_matrix_each_event_gets` holds them together)."""
        by_hand, push, fallback = _clauses(job)
        assert "'workflow_dispatch'" in by_hand and "'schedule'" in by_hand
        windows = ["windows-latest", "windows-2022"] if job == "test" else ["windows-latest"]
        assert _os_list(by_hand) == _os_list(push) == ["ubuntu-latest", *windows]
        assert "&&" not in fallback and _os_list(fallback) == ["ubuntu-latest"]

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    @pytest.mark.parametrize(
        ("event", "private", "macos", "windows"),
        [
            ("push", False, False, True),
            ("pull_request", False, False, True),
            ("push", None, False, False),
            ("pull_request", True, False, False),
            ("push", True, False, False),
            ("schedule", False, True, True),
            ("schedule", True, False, True),
            ("schedule", None, False, True),
            ("workflow_dispatch", False, True, True),
            ("workflow_dispatch", True, True, True),
            ("workflow_call", False, False, False),
            ("release", False, False, False),
        ],
    )
    def test_the_matrix_each_event_gets(self, job, event, private, macos, windows):
        """The expressions, evaluated as GitHub does for one event: macOS only
        on a dispatch or a public weekly run; Windows on every public push
        and pull request and every schedule; a missing `private` field takes
        the cheap side."""
        prefix = {"test": "test (", "bits": "outputs against"}[job]
        ran = workflow_model.jobs(CI, event, private)
        got = {j.runs_on for j in ran if j.name.startswith(prefix)}
        # And no other job of the file reaches a runner these do not.
        assert {j.runs_on for j in ran} <= {"ubuntu-latest"} | {
            j.runs_on for j in ran if j.name.startswith("test (")
        }
        assert "ubuntu-latest" in got
        assert ("macos-latest" in got) is macos, got
        assert ("windows-latest" in got) is windows, got
        assert ("windows-2022" in got) is (windows and job == "test"), got

    @pytest.mark.parametrize("private", [False, True, None])
    def test_a_releases_push_runs_what_a_dispatch_does_and_publishes_the_reference(self, private):
        """The same jobs by name, so the release can take the run; `docs`
        besides, which every push to main runs. Not in a private repository,
        whose push is Linux's alone whatever is released."""
        push = {j.name for j in workflow_model.jobs(CI, "push", private, release="true")}
        full = {j.name for j in workflow_model.jobs(CI, "workflow_dispatch", private)}
        plain = {j.name for j in workflow_model.jobs(CI, "push", private)}
        assert push == (full | {"docs"} if private is False else plain)

    def test_an_ordinary_push_runs_what_it_did_and_waits_for_nothing_more(self):
        """`release-push` is one short job more; only the macOS jobs wait for
        it, and it cannot fail the run."""
        ran = workflow_model.jobs(CI, "push")
        assert not [j for j in ran if "macos" in j.runs_on]
        waits = {
            job for job, spec in CI["jobs"].items() if "release-push" in str(spec.get("needs", ""))
        }
        assert waits == {"extension-macos", "test-macos-rust"}


class TestAReleasesPush:
    """The push of a version with no tag yet is the one a release is
    dispatched on. Four workflows ask that question of one script
    (scripts/release_version.py, `--push`): CI and the suites then run in
    full, for the release to take, and Mutants and Benchmark start nothing,
    so that those have the machines."""

    ASKS = ("benchmark.yml", "ci.yml", "mutants.yml", "suites.yml")

    def test_the_four_ask_the_same_question_the_same_way(self):
        found = {
            n: w["jobs"]["release-push"] for n, w in ALL.items() if "release-push" in w["jobs"]
        }
        assert sorted(found) == list(self.ASKS)
        gate = found["ci.yml"]
        assert all(g == gate for g in found.values())
        # Always, so that nothing after it is skipped for its sake; and one
        # that could not run is an ordinary push's.
        assert "if" not in gate and "needs" not in gate
        assert gate["continue-on-error"] is True
        assert gate["permissions"] == {"contents": "read"}
        assert gate["outputs"] == {"release": "${{ steps.push.outputs.release }}"}
        _, step = gate["steps"]
        assert step["id"] == "push"
        assert step["run"] == "python3 scripts/release_version.py --push"

    @pytest.mark.parametrize("name", ["mutants.yml", "benchmark.yml"])
    @pytest.mark.parametrize("event", ["push", "pull_request"])
    def test_mutants_and_the_benchmark_start_nothing_on_it_alone(self, name, event):
        """And whatever `release-push` failed to say starts them, as before."""
        if event not in ALL[name]["on"]:
            return
        jobs = ALL[name]["jobs"]
        first = [j for j, s in jobs.items() if s.get("needs") == "release-push"]
        assert first
        for job in first:
            for said, want in (("true", False), ("false", True), ("", True)):
                context = {
                    "cancelled": False,
                    "github.event_name": event,
                    "needs.release-push.outputs.release": said,
                }
                if event == "pull_request" and said == "true":
                    continue  # a pull request is never told so
                assert bool(workflow_model.evaluate(jobs[job]["if"], context)) is want, (job, said)

    def test_what_a_dispatch_of_the_mutants_runs_does_not_ask(self):
        """The pass a maintainer starts after such a push is a dispatch, which
        `release-push` never holds back."""
        condition = ALL["mutants.yml"]["jobs"]["changed-list"]["if"]
        for proceed in (True, False):
            context = {
                "cancelled": False,
                "github.event_name": "workflow_dispatch",
                "needs.release-push.outputs.release": "false",
                "inputs.base": "",
                "inputs.continue": proceed,
            }
            assert bool(workflow_model.evaluate(condition, context)) is proceed

    @pytest.mark.parametrize("private", [False, True, None])
    def test_the_suites_run_on_it_and_on_no_other_push(self, private):
        suites = ALL["suites.yml"]
        full = {j.name for j in workflow_model.jobs(suites, "workflow_dispatch", private)}
        gate = {"whether this push is a release's"}
        assert len(full) == 6
        for said, want in (("true", full if private is False else gate), ("false", gate)):
            ran = {j.name for j in workflow_model.jobs(suites, "push", private, release=said)}
            assert ran == want, said
        assert {j.name for j in workflow_model.jobs(suites, "push", private, release="")} == gate

    #: What the mutation jobs read of an input and of the listing.
    LISTED: ClassVar = {
        "inputs.base": "",
        "inputs.continue": True,
        "needs.changed-list.outputs.matrix": "[1, 2]",
        "needs.changed-list.outputs.shards": "2",
        "needs.rest-list.outputs.left": "1",
        "needs.rest-list.outputs.matrix": "[7]",
        "needs.weekly-list.outputs.matrix": "[1]",
        "needs.weekly-list.outputs.shards": "1",
        "needs.weekly-list.outputs.tests": "full",
        "needs.record.outputs.again": "false",
    }

    @pytest.mark.parametrize("result", ["failure", "cancelled"])
    @pytest.mark.parametrize("name", ASKS)
    def test_a_question_that_got_no_answer_skips_nothing(self, name, result):
        """`release-push` timed out, was cancelled or lost its runner. By
        GitHub's own rule every job after it, at any distance, is skipped,
        and the run is green: a release that called the suites would read them
        as passed. So on every event a run then has the jobs it has when the
        answer is no. A release's call has its dispatch's event."""
        workflow = ALL[name]
        events = [e for e in workflow["on"] if e != "workflow_call"]
        assert {"push", "workflow_dispatch"} <= set(events)
        for event in events:
            for private in (False, True, None):
                answered, silent = (
                    workflow_model.jobs(workflow, event, private, ended=ended, given=self.LISTED)
                    for ended in ({}, {"release-push": result})
                )
                assert silent == answered, (event, private)
                assert len(silent) > 1 or (name, event) == ("suites.yml", "push")

    @pytest.mark.parametrize("result", ["failure", "cancelled"])
    def test_the_suites_and_macos_run_when_the_question_got_no_answer(self, result):
        """By name: on a dispatch, on the schedule, and in a release, whose
        call has the event of the release's dispatch."""
        ended = {"release-push": result}
        suites = workflow_model.jobs(ALL["suites.yml"], "workflow_dispatch", ended=ended)
        assert {j.key for j in suites} == {
            "release-push", "next-polars", "floor-polars", "next-numpy",
        }  # fmt: skip
        assert ALL["release.yml"]["on"].keys() == {"workflow_dispatch"}
        for event in ("workflow_dispatch", "schedule"):
            ran = workflow_model.jobs(CI, event, ended=ended)
            assert {j.key for j in ran if "macos" in j.runs_on} == {
                "extension-macos", "test-macos", "test-macos-rust", "bits-macos",
            }  # fmt: skip

    @pytest.mark.parametrize("result", ["failure", "cancelled"])
    def test_a_build_that_did_not_succeed_still_stops_what_needs_it(self, result):
        """The status functions let a job run past `release-push` and past
        nothing else."""
        macos = workflow_model.jobs(CI, "schedule", ended={"extension-macos": result})
        assert not {"test-macos", "bits-macos"} & {j.key for j in macos}
        for stopped, after in (
            ("changed-list", {"baseline", "changed", "rest-list", "rest", "changed-report"}),
            ("baseline", {"changed", "rest-list", "rest"}),
            ("rest-list", {"rest"}),
        ):
            ran = workflow_model.jobs(
                ALL["mutants.yml"], "push", ended={stopped: result}, given=self.LISTED
            )
            assert not after & {j.key for j in ran}, stopped


def _clauses(job):
    """The `||`-separated clauses of a job's `os` expression, split at the
    top level only: the push / pull_request clause has an `||` of its own
    inside parentheses."""
    expr = " ".join(str(CI["jobs"][job]["strategy"]["matrix"]["os"]).split())
    expr = expr.removeprefix("${{").removesuffix("}}")
    clauses, depth, start = [], 0, 0
    for i, ch in enumerate(expr):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and expr[i : i + 2] == "||":
            clauses.append(expr[start:i].strip())
            start = i + 2
    clauses.append(expr[start:].strip())
    return clauses


def _os_list(clause):
    """The runner labels a clause's `fromJSON` list names."""
    (listing,) = re.findall(r"fromJSON\('(\[.*?\])'\)", clause)
    return json.loads(listing)


class TestWindowsIsTwoImagesAndEveryJobNamesItsMachine:
    """On Windows `exp`, `log` and `pow` come from `ucrtbase.dll`, part of the
    OS, so each Windows build has its own last bits; and a runner label is a
    pool of CPUs, AVX-512 or not and any L3. Task 273 (a): the test matrix
    runs Server 2022 beside the newest wherever it runs Windows, and every
    job that can land on Windows prints its machine first, so a failure
    names it (docs/TESTING.md, "The machines and the CPU paths")."""

    REPORT = "./.github/actions/machine-report"

    def test_windows_2022_runs_wherever_windows_latest_does(self):
        clauses = [c for c in _clauses("test") if "windows" in c]
        assert len(clauses) == 2, clauses
        for clause in clauses:
            assert '"windows-latest", "windows-2022"' in clause, clause

    def test_windows_peak_memory_is_held_on_one_image(self):
        """Both Windows images at the floor Python wrote the one
        `rss.*.windows` budget and read the streaming case 143.9 and 148.7
        MiB on one build, so each failed it as one to tighten (task 273
        (a2)). `windows-2022` reports its peak and `windows-latest` holds
        it (tests/test_budgets_memory.py, `_rss_held_here`)."""
        steps = [
            s for s in CI["jobs"]["test"]["steps"] if s.get("name") in {"pytest", "pytest serial"}
        ]
        assert len(steps) == 2, steps
        for step in steps:
            assert step["env"]["RHEON_RSS_HELD"] == "${{ matrix.os != 'windows-2022' }}"

    @staticmethod
    def _can_run_on_windows(spec: dict) -> bool:
        return "windows" in json.dumps({k: spec.get(k) for k in ("runs-on", "strategy")})

    def test_every_job_that_can_run_on_windows_reports_its_machine_first(self):
        found = []
        for name, job, spec, steps in _every_step():
            if not self._can_run_on_windows(spec):
                continue
            found.append(f"{name}:{job}")
            uses = [str(s.get("uses", "")) for s in steps]
            assert uses[0].startswith("actions/checkout@"), (name, job, uses[:2])
            assert uses[1] == self.REPORT, (name, job, uses[:2])
            assert "if" not in steps[1], (name, job)
        assert sorted(found) == [
            "ci.yml:bits",
            "ci.yml:extension-windows",
            "ci.yml:test",
            "ci.yml:test-windows",
            "cli-memory.yml:measure",
            "cpu-paths.yml:oracles",
            "cpu-paths.yml:sde",
            "release.yml:build",
            "release.yml:read-state",
            "release.yml:verify",
        ], found

    def test_the_report_covers_every_os_and_never_fails_a_job(self):
        action = yaml.safe_load(REPORT_ACTION.read_text(encoding="utf-8"))
        assert action["runs"]["using"] == "composite"
        steps = action["runs"]["steps"]
        assert [s["if"] for s in steps] == ["runner.os == 'Windows'", "runner.os != 'Windows'"]
        assert all(s.get("continue-on-error") is True for s in steps)
        windows = steps[0]["run"]
        for needed in (
            "Win32_Processor",
            "L2CacheSize",
            "L3CacheSize",
            "Avx2]::IsSupported",
            "Avx512F]::IsSupported",
            "Fma]::IsSupported",
            "ProcessorCount",
            "Win32_OperatingSystem",
            "ucrtbase.dll",
            "GITHUB_STEP_SUMMARY",
        ):
            assert needed in windows, needed
        assert "GITHUB_STEP_SUMMARY" in steps[1]["run"]


class TestStepOrderingThatHasAlreadyBrokenCI:
    """Two ordering bugs cost real runs; both are invisible to YAML linting."""

    @staticmethod
    def _index(job, predicate):
        for i, step in enumerate(CI["jobs"][job]["steps"]):
            if predicate(f"{step.get('name', '')} {step.get('uses', '')}"):
                return i
        return None

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_disk_is_freed_before_the_cache_is_restored(self, job):
        """The Ubuntu image starts with 9.3 GB free and the restored target/
        does not fit: the job died with "No space left on device" inside
        rust-cache, too hard to even write its own log."""
        free = self._index(job, lambda t: "free disk" in t)
        cache = self._index(job, lambda t: "rust-cache" in t)
        assert free is not None and cache is not None
        assert free < cache, "disk must be freed before the cache is restored"

    @pytest.mark.parametrize("job", MATRIX_JOBS)
    def test_rustflags_are_set_before_anything_compiles(self, job):
        """Rustflags are part of cargo's fingerprint. Written after `uv sync`
        they invalidated its build and made `maturin develop --release`
        recompile the workspace: 18 minutes, every Linux run."""
        free = self._index(job, lambda t: "free disk" in t)
        sync = self._index(job, lambda t: False)
        for i, step in enumerate(CI["jobs"][job]["steps"]):
            if "uv sync" in str(step.get("run", "")):
                sync = i
                break
        assert free is not None and sync is not None
        assert free < sync, "the linker config must be written before any build"

    def test_the_cache_survives_a_failing_job(self):
        """rust-cache skips its save step on failure by default. The Windows
        job never passed, so ~70 minutes of compilation was discarded on every
        run and the next one started cold -- a cycle that could not break
        itself."""
        for job in ("lint", *MATRIX_JOBS, *BUILDERS):
            for step in CI["jobs"][job]["steps"]:
                if "rust-cache" in str(step.get("uses", "")):
                    assert step.get("with", {}).get("cache-on-failure") is True, job

    def test_the_rust_part_and_the_shards_keep_caches_apart(self):
        """The Rust part builds its dependencies under `test-opt` and the
        shards under `release`. With one key between them the first job to
        save kept its own profile's, and on 2026-12-11 the Windows Rust part
        restored the shards' 1.4 GB and compiled every dependency again,
        16 of its 89 minutes (PLAN 592)."""
        (cache,) = [
            s for s in CI["jobs"]["test"]["steps"] if "rust-cache" in str(s.get("uses", ""))
        ]
        key = cache["with"]["key"]
        assert "matrix.part == 'rust'" in key, key
        rust, shards = re.findall(r"'([\w-]+)'", key.split("&&", 1)[1])
        assert rust != shards, key


class TestDocOnlyPushesAreFree:
    @pytest.mark.parametrize("trigger", ["push", "pull_request"])
    def test_ci_has_no_paths_filter(self, trigger):
        """It saved metered minutes while the repo was private and it cost the
        first CI run on the public one: the push ended in two doc commits and
        the filter swallowed all 163. A required status check fails the same
        way -- a doc-only PR never runs it, so it can never merge. Minutes are
        free on a public repo; CI runs on everything."""
        assert CI["on"][trigger] is None or "paths-ignore" not in CI["on"][trigger]

    def test_benchmark_skips_doc_only_pushes(self):
        """Reported, never gating (E11). It runs on main now that minutes are
        free, but a prose commit cannot change a throughput number, and a
        summary nobody reads is still noise in the run list."""
        on = ALL["benchmark.yml"]["on"]
        assert "pull_request" not in on, "a fork's runner is not a comparable number"
        assert "paths-ignore" in on["push"]


class TestPythonVersions:
    """Every Python the package declares is one CI runs (2026-09-24). Until
    then CI never asked for a version: each runner's `uv sync` took whatever
    interpreter it had, so macOS ran 3.14 while the classifiers stopped at
    3.13, and a change 3.13 made to docstrings surfaced on that leg alone."""

    @staticmethod
    def _declared() -> tuple[str, list[str]]:
        root = pathlib.Path(__file__).resolve().parents[1]
        meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        floor = meta["requires-python"]
        assert floor.startswith(">=") and "," not in floor, floor
        prefix = "Programming Language :: Python :: 3."
        minors = sorted(
            int(c[len(prefix) :])
            for c in meta["classifiers"]
            if c.startswith(prefix) and c[len(prefix) :].isdigit()
        )
        return floor[2:], [f"3.{m}" for m in minors]

    @staticmethod
    def _matrix() -> dict:
        return CI["jobs"]["test"]["strategy"]["matrix"]

    def test_the_classifiers_run_from_the_floor_without_a_gap(self):
        floor, declared = self._declared()
        assert declared[0] == floor, (floor, declared)
        minors = [int(v.split(".")[1]) for v in declared]
        assert minors == list(range(minors[0], minors[-1] + 1)), declared

    def test_linux_runs_every_version_and_the_others_run_both_ends(self):
        floor, declared = self._declared()
        matrix = self._matrix()
        # Strings: a bare 3.10 in YAML is the float 3.1.
        assert all(isinstance(v, str) for v in matrix["python"]), matrix["python"]
        assert matrix["python"] == [floor, declared[-1]], matrix["python"]
        extra = sorted({e["python"] for e in matrix.get("include", [])})
        assert all(e.get("os") == "ubuntu-latest" for e in matrix.get("include", []))
        assert sorted(matrix["python"] + extra, key=lambda v: int(v.split(".")[1])) == declared

    @pytest.mark.parametrize("key", ["test", "test-macos", "test-windows"])
    def test_each_leg_runs_the_python_it_is_named_for(self, key):
        job = CI["jobs"][key]
        assert job.get("env", {}).get("UV_PYTHON") == "${{ matrix.python }}"
        assert "matrix.python" in job["name"]

    def test_the_release_comparison_gates_every_os_in_a_job_of_its_own(self):
        """scripts/compare_release.py compares every output with the newest
        release's, bit for bit, and fails on a move the CHANGELOG does not
        declare: on Linux, macOS and Windows on a dispatch or a public weekly run, in the `bits`
        and `bits-macos` jobs, on a release build of the extension, at the floor Python, and
        gating -- no `--report`, no `continue-on-error`. It ran on one leg
        of the test job, report only, before 2026-11-20."""
        steps = [
            (job, s)
            for job, spec in CI["jobs"].items()
            for s in spec.get("steps", [])
            if "compare_release.py" in str(s.get("run", ""))
        ]
        assert [job for job, _ in steps] == ["bits", "bits-macos"], steps
        (_, step), (_, mac) = steps
        assert mac == step
        assert "--report" not in step["run"] and "continue-on-error" not in step
        assert "if" not in step
        job = CI["jobs"]["bits"]
        ran = [
            j
            for j in workflow_model.jobs(CI, "workflow_dispatch")
            if j.key in ("bits", "bits-macos")
        ]
        assert sorted(j.runs_on for j in ran) == [
            "macos-latest",
            "ubuntu-latest",
            "windows-latest",
        ], ran
        floor, _ = self._declared()
        assert job["env"]["UV_PYTHON"] == CI["jobs"]["bits-macos"]["env"]["UV_PYTHON"] == floor
        runs = [str(s.get("run", "")) for s in job["steps"]]
        build = [r for r in runs if "maturin develop" in r]
        assert build == [
            "uv run --no-sync maturin develop --release -m crates/rheon-py/Cargo.toml"
        ], runs
        assert runs.index(build[0]) < runs.index(step["run"])
        # The sync leaves the project out, so the extension compiles once.
        assert "uv sync --locked --no-install-project" in runs, runs
        assert "pull_request" in CI["on"] and "push" in CI["on"]

    def test_coverage_rides_on_one_legs_own_run(self):
        """`coverage (python)` ran the whole suite a second time on every OS,
        `continue-on-error`, for a report nobody read (review 2026-10-06,
        CI17). The figure now comes from one leg's own pytest run, Linux at
        the floor Python, so it costs that run's instrumentation and no
        second run, and that run gates as every leg's does. The leg runs in
        shards, so each writes its data and the `coverage` job reports them
        combined, never failing the run."""
        floor, _ = self._declared()
        steps = CI["jobs"]["test"]["steps"]
        suites = [s for s in steps if str(s.get("run", "")).startswith("uv run --no-sync pytest")]
        # The shard's tests in processes, then its `serial` ones alone: two
        # runs, each writing a data file of its own into the one directory.
        assert [s.get("name") for s in suites] == ["pytest", "pytest serial"], suites
        files = []
        for suite in suites:
            assert "continue-on-error" not in suite and suite["if"] == "matrix.part != 'rust'"
            run = " ".join(suite["run"].split())
            assert "--cov=rheon --cov-report=" in run, run
            assert "runner.os == 'Linux'" in run and f"matrix.python == '{floor}'" in run, run
            files.append(suite["env"]["COVERAGE_FILE"])
        assert files == [
            "${{ runner.temp }}/coverage/.coverage.${{ matrix.part }}",
            "${{ runner.temp }}/coverage/.coverage.${{ matrix.part }}.serial",
        ], files
        (keep,) = [s for s in steps if s.get("name") == "keep the coverage data"]
        assert keep["with"]["path"] == "${{ runner.temp }}/coverage"
        # The data file's name starts with a dot.
        assert keep["with"]["include-hidden-files"] is True
        assert keep["with"]["name"] == "coverage-data-${{ matrix.part }}"
        assert f"matrix.python == '{floor}'" in keep["if"] and "always()" in keep["if"]
        job = CI["jobs"]["coverage"]
        assert job["needs"] == "test" and job["runs-on"] == "ubuntu-latest"
        assert job["env"]["UV_PYTHON"] == floor
        (fetch,) = [s for s in job["steps"] if "download-artifact" in str(s.get("uses", ""))]
        assert fetch["with"]["pattern"] == "coverage-data-*"
        (report,) = [s for s in job["steps"] if "coverage combine" in str(s.get("run", ""))]
        assert "coverage report" in report["run"]
        # A report: no step of it can fail the run.
        for step in (fetch, report):
            assert step["continue-on-error"] is True

    def test_the_canary_varies_polars_alone(self):
        """The canary holds that only one thing may vary in it, yet its Python
        followed the runner image, as `uv sync` takes whatever interpreter it
        finds (review 2026-10-06, CI19). It runs the floor Python, as
        leakcheck.yml pins one."""
        floor, _ = self._declared()
        canary = ALL["polars-canary.yml"]
        for job, spec in canary["jobs"].items():
            python = spec.get("env", {}).get("UV_PYTHON", canary.get("env", {}).get("UV_PYTHON"))
            assert python == floor, (job, python)

    def test_the_reference_is_built_and_published_once(self):
        """The Pages artifact can be uploaded only once a run; one Linux leg
        builds it, the one at the floor."""
        floor, _ = self._declared()
        for step in CI["jobs"]["test"]["steps"]:
            label = f"{step.get('name', '')} {step.get('uses', '')}"
            if "sphinx" in label or "upload-pages-artifact" in label:
                cond = step.get("if", "")
                assert "runner.os == 'Linux'" in cond, (label, cond)
                assert f"matrix.python == '{floor}'" in cond, (label, cond)
                # One shard of that leg, the first.
                assert "matrix.part == 1" in cond, (label, cond)


class TestTheSuiteIsSplitIntoParts:
    """Each OS and Python's work runs in parts (task 585): the Rust tests
    once per OS, at the floor Python, and pytest in `SHARDS` shards, so no
    job nears its limit on a slow runner. In 2.1.0's release runs a macOS
    leg ran `uv sync`, `cargo test` and the whole suite in one job on a
    3-core M1 runner and was cancelled at 300 minutes. The split must not
    lose a test: every OS and Python the matrix runs gets every shard."""

    JOB = CI["jobs"]["test"]
    #: The jobs that hold the parts: Linux's shards and its and Windows' Rust
    #: tests in the first, macOS's Rust tests in the second, and the shards of
    #: the OS each other is named for.
    JOBS = ("test", "test-macos-rust", "test-macos", "test-windows")

    @classmethod
    def _shards(cls, os_label: str) -> int:
        """The job's `SHARDS` expression, evaluated for one runner label."""
        expr = cls.JOB["env"]["SHARDS"].removeprefix("${{").removesuffix("}}")
        expr = re.sub(r"startsWith\(matrix\.os, '([^']+)'\)", r"os.startswith('\1')", expr)
        expr = expr.replace("&&", " and ").replace("||", " or ")
        return eval(expr, {"os": os_label})  # noqa: S307

    @classmethod
    def _expand(cls, event: str) -> list[tuple[str, str, object]]:
        """Every (OS, Python, part) GitHub makes of the four jobs for a
        public repository's event."""
        event, _, release = event.partition(" ")
        ran = [
            j
            for j in workflow_model.jobs(CI, event, release="true" if release else "false")
            if j.key in cls.JOBS
        ]
        assert all(j.runs_on == j.matrix["os"] for j in ran), ran
        return [(j.matrix["os"], j.matrix["python"], j.matrix["part"]) for j in ran]

    @pytest.mark.parametrize("event", ["workflow_dispatch", "push", "schedule", "push release"])
    def test_every_os_and_python_gets_every_shard_and_the_rust_tests_once(self, event):
        floor, declared = TestPythonVersions._declared()
        jobs = self._expand(event)
        assert len(jobs) == len(set(jobs)), jobs
        legs = {(o, p) for o, p, _ in jobs}
        oses = {"ubuntu-latest", "windows-latest", "windows-2022"}
        assert {o for o, _ in legs} == oses | ({"macos-latest"} if event != "push" else set())
        for o, p in legs:
            shards = sorted(part for oo, pp, part in jobs if (oo, pp) == (o, p) and part != "rust")
            assert shards == list(range(1, self._shards(o) + 1)), (o, p, shards)
        rust = sorted((o, p) for o, p, part in jobs if part == "rust")
        assert rust == sorted((o, floor) for o in {o for o, _ in legs}), rust
        # The legs the matrix had before its split: every OS at the floor and
        # the newest, and every Python between on Linux.
        assert {p for o, p in legs if o == "ubuntu-latest"} == set(declared)
        assert all({(o, floor), (o, declared[-1])} <= legs for o, _ in legs)

    def test_the_slow_runners_get_more_shards(self):
        """By 2.1.0's release runs: pytest took over 160 minutes a macOS leg
        on the M1 runner, 105 a Windows leg, 137 the Linux floor leg under
        coverage."""
        assert self._shards("macos-latest") == 4
        assert self._shards("windows-latest") == self._shards("windows-2022") == 3
        assert self._shards("ubuntu-latest") == 2

    def test_each_step_runs_in_its_parts_alone(self):
        """`cargo test` in the Rust part alone; the extension, the datasets
        and pytest in the shards alone; pytest takes its shard of `SHARDS`;
        and no `uv run` syncs, since the sync leaves the project out and a
        sync inside `uv run` would build it again."""
        steps = self.JOB["steps"]
        runs = [s for s in steps if str(s.get("run", "")).strip()]
        for step in runs:
            for line in step["run"].splitlines():
                if "uv run" in line and not line.lstrip().startswith("#"):
                    assert "uv run --no-sync" in line, line
        syncs = [s["run"] for s in runs if s["run"].startswith("uv sync")]
        assert syncs[0] == "uv sync --locked --no-install-project", syncs
        (cargo,) = [s for s in runs if "cargo test" in s["run"]]
        assert cargo["if"] == "matrix.part == 'rust'"
        rust_only = {"cargo test"}
        shard_only = {
            "build the extension",
            "build the test binaries",
            "pytest",
            "pytest serial",
            "the datasets' key",
            "the cached datasets",
            "the datasets the newest oracle run kept",
            "fetch every dataset the suite reads",
            "OpenMP for XGBoost and LightGBM (macOS)",
            "keep the memory measurements",
            "keep the coverage data",
        }
        named = {s.get("name"): s for s in steps}
        assert rust_only | shard_only <= set(named), sorted(set(named) - {None})
        for name in shard_only:
            assert "matrix.part != 'rust'" in named[name]["if"], (name, named[name].get("if"))
        suites = [s for s in runs if s["run"].startswith("uv run --no-sync pytest")]
        assert len(suites) == 2, suites
        for pytest_step in suites:
            assert "--shard ${{ matrix.part }}/${{ env.SHARDS }}" in pytest_step["run"]
        # Between them, every test of the shard: the `serial` ones in the
        # second run, alone, and the rest in processes in the first.
        parallel, serial = (s["run"] for s in suites)
        assert '-m "not soak and not oracle_grid and not serial"' in parallel, parallel
        assert "--dist worksteal" in parallel and " -n " in parallel, parallel
        assert '-m "not soak and not oracle_grid and serial"' in serial, serial
        assert " -n " not in serial, serial
        # A shard that holds no `serial` test exits 5, and only that passes.
        assert serial.rstrip().endswith("|| [ $? -eq 5 ]"), serial
        assert "matrix.part" in self.JOB["name"] and "matrix.python" in self.JOB["name"]

    def test_the_test_binaries_are_built_before_the_parallel_run(self):
        """Every binary a fixture builds with cargo is built in a step of its
        own before pytest's workers start: on Windows rustc ran out of memory
        building `root_black76` inside the two-worker run ("memory
        allocation of 5308432 bytes failed", CI on ecf36f0a4). And every
        fixture's build is one of `tests/cargo_build.py`'s `BINARIES`, so the
        step builds all of them and no fixture builds anything new."""
        import ast

        import cargo_build

        names = [s.get("name") for s in self.JOB["steps"]]
        at = names.index("build the test binaries")
        assert names.index("build the extension") < at < names.index("pytest"), names
        step = self.JOB["steps"][at]
        assert step["run"] == "uv run --no-sync python tests/cargo_build.py", step
        # On macOS and Windows, in the job that builds for every shard.
        for builder in BUILDERS:
            (built,) = [
                s
                for s in CI["jobs"][builder]["steps"]
                if s.get("name") == "build the test binaries"
            ]
            assert built["run"] == f"{step['run']} --out built/binaries", builder
        calls = []
        for path in sorted((REPO / "tests").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "built_executable"
                ):
                    package, name = (ast.literal_eval(a) for a in node.args[1:3])
                    (example,) = (ast.literal_eval(k.value) for k in node.keywords)
                    calls.append((package, name, example))
        assert sorted(calls) == sorted(cargo_build.BINARIES), calls
        # And no test builds with cargo by hand, outside the lock.
        for path in sorted((REPO / "tests").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            if path.name != "cargo_build.py":
                assert not re.search(r'"cargo",\s*"build"', text), path.name

    def test_each_shards_memory_measurements_reach_the_release(self):
        """Each shard uploads its own artifact (one name per job), and
        release.yml's `baseline` reads `budgets-memory-*-python-<floor>`,
        which every shard's name matches."""
        import fnmatch

        (keep,) = [s for s in self.JOB["steps"] if s.get("name") == "keep the memory measurements"]
        name = keep["with"]["name"]
        assert "${{ matrix.part }}" in name and "${{ matrix.os }}" in name, name
        release = ALL["release.yml"]["jobs"]["baseline"]
        (merge,) = [s for s in release["steps"] if "budgets.py baseline" in str(s.get("run", ""))]
        assert 'artifacts/budgets-memory-*-python-"$floor"/*.json' in merge["run"]
        floor, _ = TestPythonVersions._declared()
        for o, p, part in self._expand("workflow_dispatch"):
            if part == "rust":
                continue
            got = name.replace("${{ matrix.os }}", o).replace("${{ matrix.python }}", p)
            got = got.replace("${{ matrix.part }}", str(part))
            assert fnmatch.fnmatch(got, f"budgets-memory-*-python-{floor}") == (p == floor), got


class TestMutationTesting:
    """mutants.yml: the changed lines on every push
    and pull request, gating; all of rheon-core weekly, reporting."""

    MUT = ALL["mutants.yml"]

    #: Each sharded job, the report job that reads its shards, and the prefix
    #: of the artifact each shard uploads.
    SHARDED = {
        "changed": ("changed-report", "mutants-changed-"),
        "weekly": ("weekly-report", "mutants-shard-"),
    }

    #: A GitHub runner's memory (16 GiB) and what its own agent and system
    #: keep outside the mutants' scope: a mutant that allocates without end
    #: is killed alone instead of shutting the runner down. The push of
    #: 5cb8f7e lost 8 of 111 shards that way.
    RUNNER_MEMORY = 16 * 2**30
    RUNNER_KEEPS = 3 * 2**30
    #: The step that runs the mutants, and the scope around it.
    SCOPE = 'bash scripts/memory_scope.sh "$MUTANTS_MEMORY_MAX" -- \\'

    @staticmethod
    def _bytes(text: str) -> int:
        units = {"K": 2**10, "M": 2**20, "G": 2**30}
        return int(float(text[:-1]) * units[text[-1]]) if text[-1] in units else int(text)

    def _mutants_step(self, job: str) -> str:
        return next(
            s["run"]
            for s in self.MUT["jobs"][job]["steps"]
            if "cargo mutants" in s.get("run", "") and "timeout" in s["run"]
        )

    @pytest.mark.parametrize("job", ["changed", "weekly"])
    def test_every_mutants_run_is_capped_in_one_memory_scope(self, job):
        """The whole `cargo mutants` run is inside one cgroup scope whose
        `MemoryMax` leaves the runner its share (scripts/memory_scope.sh).
        The cap it replaced, `prlimit --data` on each test binary, counted
        virtual writable memory, which glibc keeps after a free: a 6 GiB cap
        sized from a resident peak of 497 MiB failed the baseline of 4 of
        the 32 shards of run 38205650365. No job keeps that runner."""
        script = self._mutants_step(job)
        lines = [line.strip() for line in script.splitlines()]
        at = lines.index(self.SCOPE)
        assert lines[at + 1].startswith("timeout --signal=INT"), lines[at + 1]
        assert "prlimit" not in json.dumps(self.MUT["jobs"][job])
        cap = self._bytes(self.MUT["env"]["MUTANTS_MEMORY_MAX"])
        assert 8 * 2**30 <= cap <= self.RUNNER_MEMORY - self.RUNNER_KEEPS, cap

    def test_the_scope_caps_resident_memory_and_outlives_a_kill(self):
        """`MemoryMax` is resident memory, page cache included, which the
        kernel reclaims before it kills; no swap, so a runaway is killed
        rather than paged; `OOMPolicy=continue`, so the kernel's kill of a
        test leaves cargo-mutants running (systemd's default stops the whole
        unit); and the command runs as the calling user again."""
        root = pathlib.Path(__file__).resolve().parents[1]
        text = (root / "scripts" / "memory_scope.sh").read_text(encoding="utf-8")
        for needed in (
            "systemd-run --scope",
            '-p MemoryMax="$max"',
            "-p MemorySwapMax=0",
            "-p OOMPolicy=continue",
            'setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups',
            'env PATH="$PATH" HOME="$HOME"',
        ):
            assert needed in text, needed

    @pytest.mark.parametrize("job", ["changed", "weekly"])
    def test_every_mutants_run_builds_its_copies_on_the_runners_disk(self, job):
        """cargo-mutants copies the tree into `TMPDIR` (else `/tmp`) and
        builds each copy there, a cold target per build directory. On
        ubuntu-26.04 `/tmp` is a RAM-backed tmpfs with a per-user quota,
        charged to the scope's memory: the push of 85da91e lost 23 of its 24
        shards to `Disk quota exceeded (os error 122)` after one to six
        mutants each (run 40076792577), where the root disk had 109 GB free.
        So `TMPDIR` is a directory under the job's `RUNNER_TEMP`, on that
        disk, made before the run and set before the scope is entered (the
        scope carries the caller's environment through), and the step
        prints the most of that disk the run used, so a shard that fills it
        says how near it came (task 270 (m))."""
        script = self._mutants_step(job)
        lines = [line.strip() for line in script.splitlines()]
        assert 'export TMPDIR="$RUNNER_TEMP/mutants-tmp"' in lines, script
        assert 'mkdir -p "$TMPDIR"' in lines, script
        at = lines.index('export TMPDIR="$RUNNER_TEMP/mutants-tmp"')
        assert at < lines.index(self.SCOPE), script
        assert "disk_peak" in script, script

    #: The listing's scope: what `cargo mutants --list` of rheon-core takes
    #: (about 0.2 GB on 2026-12-11), with room, and far inside the runner.
    LIST_SCOPE = 'bash scripts/memory_scope.sh "$MUTANTS_LIST_MEMORY_MAX" -- \\'

    @pytest.mark.parametrize("job", ["changed-list", "changed", "weekly"])
    def test_every_listing_is_capped_in_a_memory_scope(self, job):
        """Every `cargo mutants --list` runs in a memory scope under a
        timeout. cargo-mutants replaces a function's return value with every
        combination of its element types' stand-ins, and a function that
        returned a tuple of twelve made millions of mutants: the uncapped
        listing took the runner's 16 GiB within a minute, its agent with it,
        and seven pushes in a row lost the changed lines' pass to "The runner
        has received a shutdown signal" (13dacf055 to 889d81209). In the scope
        the kernel kills the listing alone and the step fails saying so."""
        run = self._runs(self.MUT["jobs"][job])
        lines = [line.strip() for line in run.splitlines()]
        at = lines.index(self.LIST_SCOPE)
        assert re.match(r"timeout \d+m cargo mutants --list ", lines[at + 1]), lines[at + 1]
        assert run.count("cargo mutants --list") == 1, job
        cap = self._bytes(self.MUT["env"]["MUTANTS_LIST_MEMORY_MAX"])
        assert 2**30 <= cap <= self.RUNNER_MEMORY - self.RUNNER_KEEPS, cap

    def test_the_memory_scope_is_proven_on_every_run(self):
        """A job that runs wherever a pass does (a release's push has none)
        plants a runaway in a scope of the shards' own cap and holds it killed
        near the cap with its parent going on; a step after it shows the job goes on too."""
        job = self.MUT["jobs"]["memory-cap"]
        assert job["needs"] == "release-push"
        assert job["if"] == "${{ !cancelled() && needs.release-push.outputs.release != 'true' }}"
        runs = [str(s.get("run", "")) for s in job["steps"]]
        at = runs.index('python3 scripts/memory_scope_check.py "$MUTANTS_MEMORY_MAX"')
        assert runs[at + 1 :], "a step after the check, which runs only if the runner lived"

    @pytest.mark.parametrize("job", ["changed", "weekly"])
    def test_every_mutants_run_tests_under_nextest_with_the_extended_tier(self, job):
        """Each mutant's tests run under nextest, a process per test (84 s
        for the full Rust suite against `cargo test`'s 182 s). cargo-mutants
        hands each `--cargo-test-arg` to `cargo nextest run` in the test
        phase: `--run-ignored=all` keeps the extended tier's
        `#[ignore = "extended: ..."]` tests in every mutant's run, as
        `-- --include-ignored` did under `cargo test`, and `--tests` the test
        targets; nextest runs no doctests in any case."""
        script = self._mutants_step(job)
        for flag in (
            "--test-tool nextest",
            "--cargo-test-arg=--tests",
            "--cargo-test-arg=--run-ignored=all",
        ):
            assert flag in script, (job, flag)
        assert "--include-ignored" not in script, job

    def test_nextest_is_one_pinned_version_where_mutants_are_tested(self):
        """The jobs that test mutants, and the one that tests the unmutated
        tree for them and builds the archives they read, install the same
        cargo-nextest, by exact version; the listing installs none."""
        installs = {
            job: [
                line.strip()
                for step in spec["steps"]
                for line in str(step.get("run", "")).splitlines()
                if "cargo-nextest" in line
            ]
            for job, spec in self.MUT["jobs"].items()
        }
        assert installs["changed"] == installs["weekly"] == installs["baseline"], installs
        assert {j for j, found in installs.items() if found} == {
            "changed", "rest", "weekly", "baseline",
        }  # fmt: skip
        (install,) = installs["changed"]
        assert re.fullmatch(
            r"cargo install --locked cargo-nextest --version \d+\.\d+\.\d+", install
        )

    @pytest.mark.parametrize("job", ["changed", "weekly"])
    def test_every_shard_stops_with_room_before_its_job_is_killed(self, job):
        """cargo-mutants is stopped (SIGINT, then the kill two minutes on)
        at least 25 minutes before the job's own limit, which leaves the
        setup and the upload the room they need, and on the changed lines
        another 20 for the tests run on the unmutated tree after the mutants;
        and the job's limit stays inside GitHub's six hours."""
        spec = self.MUT["jobs"][job]
        script = next(
            s["run"]
            for s in spec["steps"]
            if "cargo mutants" in s.get("run", "") and "timeout" in s["run"]
        )
        stop = int(re.search(r"--kill-after=2m (\d+)m cargo mutants", script).group(1))
        assert stop + 2 + 23 <= spec["timeout-minutes"] <= 360, (job, stop, spec["timeout-minutes"])
        # The push of 5cb8f7e's slowest changed-lines shard took 98 minutes.
        if job == "changed":
            after = int(re.search(r"timeout (\d+)m python3 scripts/mutants_clean", script).group(1))
            assert stop + 2 + after + 23 <= spec["timeout-minutes"], (stop, after)
            assert stop >= 3 * 98, stop

    #: The job that lists the changed lines' mutants and sizes their pass
    #: (task 219), and the shard count and indices it hands the shards.
    LISTING = "changed-list"
    COUNT = "${{ needs.changed-list.outputs.shards }}"
    MATRIX = "${{ fromJSON(needs.changed-list.outputs.matrix) }}"
    #: The same, for the weekly pass: its own listing job, which also says
    #: which tests the pass runs.
    WEEKLY_LISTING = "weekly-list"
    WEEKLY_COUNT = "${{ needs.weekly-list.outputs.shards }}"
    WEEKLY_MATRIX = "${{ fromJSON(needs.weekly-list.outputs.matrix) }}"

    #: The slowest shard of run 37834489097, the push of 103d721: 51 mutants
    #: tested in its 100-minute stop, 114 s each at `-j 2` after a 208 s
    #: baseline (the fastest tested 99, the mean 65).
    SLOWEST_SHARD = 51

    @staticmethod
    def _runs(job: dict) -> str:
        return " ".join(str(step.get("run", "")) for step in job["steps"])

    def _count(self, job: str) -> str:
        """The shard count a sharded job deals over, as the workflow writes it."""
        return self.COUNT if job == "changed" else self.WEEKLY_COUNT

    def _shard_flag(self, job: str) -> str:
        """The shard a job's step runs, as the workflow writes it. The changed
        lines' two rounds share their steps, so the count is in `env`."""
        if job == "changed":
            assert self.MUT["jobs"][job]["env"]["SHARDS"] == self.COUNT
            return '--shard "${{ matrix.shard }}/$SHARDS"'
        return f"--shard ${{{{ matrix.shard }}}}/{self._count(job)}"

    def test_the_changed_lines_run_on_every_push_and_pull_request_and_gate(self):
        """But on a release's push, whose lines the ledger still owes: the
        maintainer starts that pass (`TestAReleasesPush`)."""
        assert {"push", "pull_request"} <= set(self.MUT["on"])
        cond = " ".join(self.MUT["jobs"][self.LISTING]["if"].split())
        assert cond == (
            "!cancelled() && (github.event_name == 'push'"
            " && needs.release-push.outputs.release != 'true'"
            " || github.event_name == 'pull_request'"
            " || (github.event_name == 'workflow_dispatch'"
            " && (inputs.base != '' || inputs.continue)))"
        )
        assert self.MUT["jobs"]["changed"]["needs"] == [self.LISTING, "baseline"]
        assert "--in-diff changed.diff" in self.MUT["env"]["CHANGED_SCOPE"]
        report = self._runs(self.MUT["jobs"]["changed-report"])
        assert "mutants_report.py" in report and "--fail-on-missed" in report

    def test_a_dispatch_with_a_base_reruns_the_changed_lines_not_the_week(self):
        """A dispatch given `base` runs the changed-lines pass over
        base..HEAD, and one given `continue` the next pass over the ledger;
        the weekly pass runs only when it is given neither."""
        inputs = self.MUT["on"]["workflow_dispatch"]["inputs"]
        assert inputs["base"]["required"] is False and inputs["base"]["default"] == ""
        assert inputs["continue"]["type"] == "boolean" and inputs["continue"]["default"] is False
        for job in ("weekly", self.WEEKLY_LISTING):
            cond = " ".join(self.MUT["jobs"][job]["if"].split())
            assert (
                "(github.event_name == 'workflow_dispatch' && inputs.base == ''"
                " && !inputs.continue)" in cond
            ), job
        plan = self._step(self.LISTING, "mutants_ledger.py plan")
        assert plan["env"]["BASE"] == "${{ github.event.pull_request.base.sha || inputs.base }}"
        assert 'one=(--base "$BASE")' in plan["run"]
        # Only main has a ledger.
        assert '"$GITHUB_REF" != refs/heads/main' in plan["run"]

    def _step(self, job: str, command: str) -> dict:
        (step,) = [s for s in self.MUT["jobs"][job]["steps"] if command in str(s.get("run", ""))]
        return step

    def test_the_changed_lines_are_sharded_as_the_weekly_pass_is(self):
        """The weekly pass deals round-robin, so no shard takes one slow file
        whole. The changed lines' deals slices, so a shard's mutants are in
        few modules, whose tests `scripts/mutants_order.py` starts first. One
        job reports each pass's shards."""
        for job, (report_job, prefix) in self.SHARDED.items():
            spec = self.MUT["jobs"][job]
            assert spec["strategy"]["fail-fast"] is False, job
            run = self._runs(spec)
            deal = "slice" if job == "changed" else "round-robin"
            assert f"{self._shard_flag(job)} --sharding {deal}" in run, job
            upload = next(s for s in spec["steps"] if "upload-artifact" in str(s.get("uses", "")))
            name = upload["with"]["name"].replace("${{ env.ARTIFACT }}", "mutants-changed")
            assert name == f"{prefix}${{{{ matrix.shard }}}}", job
            report = self.MUT["jobs"][report_job]
            cond = " ".join(report["if"].split())
            if job == "changed":
                assert spec["env"] == {"SHARDS": self.COUNT, "ARTIFACT": "mutants-changed"}
                assert report["needs"] == [self.LISTING, "baseline", job, "rest"]
                assert cond == f"always() && needs.{self.LISTING}.result == 'success'", cond
            else:
                assert report["needs"] == [self.WEEKLY_LISTING, job], report_job
                assert cond == f"always() && needs.{job}.result != 'skipped'", cond
            patterns = [
                s["with"]["pattern"] for s in report["steps"] if "pattern" in s.get("with", {})
            ]
            assert patterns == [f"{prefix}*"], report_job

    def test_the_changed_lines_take_as_many_shards_as_their_mutants_need(self):
        """The user, 2026-10-08: "We don't pay for minutes being open
        source." So the pass tests every mutant it takes (task 219). Ten
        fixed shards could not: the push of 103d721 listed 1,346, each
        shard stopped at its 100 minutes having tested 51 to 99 of its 135,
        and 698 went untested (run 37834489097). A first
        job lists the pass's mutants, which builds nothing, and sizes the
        pass from the count of those it takes, at most 40 a shard:
        four-fifths of the slowest shard's 51, and 48 shards in all. The
        shards take their indices and the count from it, and the report
        expects that many runs, so a shard that sent nothing counts as untested."""
        listing = self.MUT["jobs"][self.LISTING]
        run = self._runs(listing)
        assert 'timeout 10m cargo mutants --list --json "${scope[@]}" > listed.json' in run
        assert "--shard" not in run, "the listing lists the whole pass"
        assert "mutants_ledger.py select --out pass --listing listed.json --most 1440" in run
        size = re.search(
            r"python3 scripts/mutants_shards\.py pass/to_run\.txt --per-shard (\d+)"
            r' >> "\$GITHUB_OUTPUT"',
            run,
        )
        assert size, run
        assert 0 < int(size.group(1)) <= 0.8 * self.SLOWEST_SHARD, size.group(1)
        assert 1440 / int(size.group(1)) == 48
        step = next(s for s in listing["steps"] if "mutants_shards.py" in str(s.get("run", "")))
        assert listing["outputs"] == {
            "mutants": f"${{{{ steps.{step['id']}.outputs.mutants }}}}",
            "shards": f"${{{{ steps.{step['id']}.outputs.shards }}}}",
            "matrix": f"${{{{ steps.{step['id']}.outputs.matrix }}}}",
        }
        changed = self.MUT["jobs"]["changed"]
        assert changed["strategy"]["matrix"] == {"shard": self.MATRIX}
        assert changed["name"].endswith(f"shard ${{{{ matrix.shard }}}} of {self.COUNT}")
        report = self._runs(self.MUT["jobs"]["changed-report"])
        assert f"--expect-runs {self.COUNT} " in report

    def test_the_listing_and_its_shards_list_the_same_mutants(self):
        """The listing's count sizes the pass and the shards deal it, so the
        two must list the same mutants: the same diff, which the listing
        uploads and the shards download, and one scope, the workflow's
        `CHANGED_SCOPE`, which each job reads with `read -ra` (it splits on
        spaces and expands no glob, so `**` reaches cargo-mutants as
        written). The report holds an outcome to each mutant of that listing
        by name, whatever the shards were dealt."""
        listing, changed = self.MUT["jobs"][self.LISTING], self.MUT["jobs"]["changed"]
        checkouts = [
            next(s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@"))
            for job in (listing, changed)
        ]
        assert checkouts[0] == checkouts[1] and checkouts[0]["with"]["fetch-depth"] == 0
        (up,) = [s for s in listing["steps"] if "upload-artifact" in str(s.get("uses", ""))]
        assert up["with"]["name"] == "mutants-pass"
        assert up["with"]["path"].split() == [
            "pass/plan.json",
            "pass/changed.diff",
            "pass/expected.txt",
            "pass/not_run.json",
            "pass/to_run.txt",
            "pass/mutants.toml",
        ]
        for job in ("changed", "changed-report", "record"):
            downs = [s.get("with", {}) for s in self.MUT["jobs"][job]["steps"]]
            assert {"name": "mutants-pass", "path": "pass"} in downs, job
        assert "cp pass/changed.diff changed.diff" in self._mutants_step("changed")
        assert "git diff" not in self._runs(listing) + self._runs(changed)
        assert "--expected pass/expected.txt" in self._runs(self.MUT["jobs"]["changed-report"])
        scope = self.MUT["env"]["CHANGED_SCOPE"]
        assert "--shard" not in scope and "--list" not in scope, scope
        for job in (listing, changed):
            run = self._runs(job)
            assert 'read -ra scope <<< "$CHANGED_SCOPE"' in run
            for flag in ("--in-diff", "--package", "--file"):
                assert flag not in run, f"{flag} is spelled in a job, not in CHANGED_SCOPE"

    def test_a_listed_mutant_is_left_out_but_where_the_backlog_continues(self):
        """The mutants the equivalents or the tolerated list names are not
        run on the changed lines (`scripts/mutants_listed.py`): the count
        that sizes the pass, the shards' listing and their run leave out the
        same ones, by one configuration, and the report is told which. A pass
        given `continue` runs them all, as the whole-crate pass does."""
        step = self._step(self.LISTING, "mutants_listed.py")
        assert step["env"]["RUN_LISTED"] == "${{ inputs.continue && '--run-listed' || '' }}"
        select, leave, size = (
            step["run"].index(part)
            for part in (
                "mutants_ledger.py select",
                "mutants_listed.py listed.json --expected pass/expected.txt --out pass $RUN_LISTED",
                "mutants_shards.py pass/to_run.txt",
            )
        )
        assert select < leave < size
        shard = self._mutants_step("changed")
        assert 'args=("${scope[@]}" --config pass/mutants.toml --shard ' in shard
        assert shard.count('"${args[@]}"') == 2 and shard.count("cargo mutants ") == 2
        report = self._runs(self.MUT["jobs"]["changed-report"])
        assert "--expected pass/expected.txt --not-run pass/not_run.json " in report
        for job in ("weekly", "weekly-report"):
            run = self._runs(self.MUT["jobs"][job])
            assert "--config" not in run and "--not-run" not in run, job

    def test_cargo_mutants_is_one_pinned_version(self):
        """Every job installs the same cargo-mutants, by exact version, so
        the listing that sizes the pass lists what the shards deal."""
        installs = re.findall(r"cargo install .*cargo-mutants.*", self._all_runs())
        assert len(installs) == 4, installs
        assert len(set(installs)) == 1, installs
        assert re.fullmatch(
            r"cargo install --locked cargo-mutants --version \d+\.\d+\.\d+", installs[0]
        )

    def _all_runs(self) -> str:
        return "\n".join(
            str(step.get("run", "")) for job in self.MUT["jobs"].values() for step in job["steps"]
        )

    def test_the_weekly_pass_runs_while_public_or_by_hand(self):
        """COST POLICY: ninety-six shards of up to four hours is not for a
        private repo's metered minutes."""
        cond = " ".join(self.MUT["jobs"]["weekly"]["if"].split())
        assert "github.event_name == 'schedule' && github.event.repository.private == false" in cond
        assert "workflow_dispatch" in cond

    def test_the_weekly_pass_reports_and_never_gates(self):
        run = self._runs(self.MUT["jobs"]["weekly-report"])
        assert "mutants_report.py" in run and "--fail-on-missed" not in run

    def test_every_shard_runs(self):
        """Both matrices are their listing job's, 0 to the count less one
        (the changed lines' from the diff's mutants, which
        `tests/test_mutants_report.py` holds `scripts/mutants_shards.py` to),
        and the weekly's from `weekly-list`."""
        assert self.MUT["jobs"]["weekly"]["strategy"]["matrix"]["shard"] == self.WEEKLY_MATRIX
        assert self.MUT["jobs"]["changed"]["strategy"]["matrix"]["shard"] == self.MATRIX
        for job in self.SHARDED:
            run = self._runs(self.MUT["jobs"][job])
            assert self._shard_flag(job) in run, job

    def test_every_run_skips_the_doctests_and_leaves_a_survivor_room(self):
        """Task 155: a test run of rheon-core took 67 seconds, 39 of them its
        three doctests, and a mutant's time limit is a multiple of that run.
        Every run skips the doctests, which CI and the gate still run. The
        weekly multiplier is 10, not the 3 first tried: a survivor runs the
        whole suite while the other jobs share the runner's cores, and at 3
        the first full pass counted 1,588 timeouts, and 19 of 25 sampled were
        survivors. The changed lines' limit is 5 times the one baseline: two
        jobs can double a run's time, and the slowest runner's baseline took
        1.9 times the fastest's."""
        for job in ("changed", "weekly"):
            run = self._runs(self.MUT["jobs"][job])
            assert "--cargo-test-arg=--tests" in run, job
        assert "--timeout-multiplier 10" in self._runs(self.MUT["jobs"]["weekly"])
        baseline = self._runs(self.MUT["jobs"]["baseline"])
        assert "limit=$(( slowest * 5 > 60 ? slowest * 5 : 60 ))" in baseline
        # A mutant that hangs ends as a timeout inside the shard's own stop,
        # with room for the cold build before it.
        cap = re.search(r"timeout=\$\(\( limit < (\d+) \? limit : (\d+) \)\)", baseline)
        stop = re.search(r"--kill-after=2m (\d+)m ", self._mutants_step("changed"))
        assert cap and stop and cap.group(1) == cap.group(2)
        assert int(cap.group(1)) + 45 * 60 <= int(stop.group(1)) * 60

    def test_one_baseline_stands_for_every_shard(self):
        """The shards run with `--baseline=skip`, so what a baseline shows is
        held elsewhere: one job runs the unmutated tree's tests, as a mutant
        runs them (its crate's alone, the same profiles, ignored tests,
        cases and seed), and a shard asks that it succeeded, so
        no shard starts without it; the report runs all the same and fails.
        A shard without a time limit stops, since cargo-mutants would fall
        back on 300 seconds. And each shard runs the tests that caught its
        mutants on the unmutated tree on its own runner."""
        jobs = self.MUT["jobs"]
        baseline, changed = jobs["baseline"], jobs["changed"]
        assert baseline["needs"] == self.LISTING
        listed = "!cancelled() && needs.changed-list.result == 'success'"
        assert baseline["if"] == f"${{{{ {listed} }}}}" and "strategy" not in baseline
        assert changed["if"] == f"${{{{ {listed} && needs.baseline.result == 'success' }}}}"
        assert "continue-on-error" not in str(baseline)
        tests = self._step("baseline", "cargo nextest run")
        shard = self._step("changed", "cargo mutants")
        for name in ("NEXTEST_PROFILE", "PROPTEST_CASES", "CARGO_INCREMENTAL"):
            assert tests["env"][name] == shard["env"][name], name
        assert "PROPTEST_RNG_SEED" in self.MUT["env"]
        assert "for crate in rheon-core rheon-polars; do" in tests["run"]
        assert re.findall(r"--package (\S+)", self.MUT["env"]["CHANGED_SCOPE"]) == [
            "rheon-core",
            "rheon-polars",
        ]
        assert '--cargo-profile=mutants --package="$crate" --tests' in tests["run"]
        assert "--run-ignored=all" in tests["run"] and "set +e" not in tests["run"]
        assert tests["run"].count(self.SCOPE) == 2
        assert baseline["outputs"] == {"timeout": "${{ steps.tests.outputs.timeout }}"}
        # Skipped steps only where there is no mutant to test.
        conds = {s["if"] for s in baseline["steps"] if "if" in s}
        assert conds == {"needs.changed-list.outputs.mutants != '0'"}
        assert shard["env"]["MUTANT_TIMEOUT"] == "${{ needs.baseline.outputs.timeout }}"
        run = shard["run"]
        assert '--baseline=skip --timeout "$MUTANT_TIMEOUT" -j 1 ' in run
        assert re.search(r'if \[ -z "\$MUTANT_TIMEOUT" \]; then .*exit 1; fi', run)
        order, mutants, clean = (
            run.index("mutants_order.py listed.txt || exit 1"),
            run.index("--baseline=skip"),
            run.index("mutants_clean_check.py mutants-out/mutants.out --archives baseline"),
        )
        assert order < mutants < clean
        first = jobs["changed-report"]["steps"][1]
        assert 'test "${{ needs.baseline.result }}" = success' in first["run"]
        for job in ("changed", "baseline"):
            assert "terminate-after" not in self._runs(jobs[job])

    def test_a_run_stops_before_its_job_limit_and_counts_what_it_missed(self):
        """A job killed at its limit uploads and reports nothing. So each run
        stops cargo-mutants first, with SIGINT, which keeps the outcomes it
        finished; it writes the list of the mutants it was given; and the
        report fails on a run that tested fewer, or a shard that sent
        nothing (task 155)."""
        for job, (report_job, _) in self.SHARDED.items():
            j = self.MUT["jobs"][job]
            run = self._runs(j)
            m = re.search(r"timeout --signal=INT (?:--kill-after=\S+ )?(\d+)m cargo mutants", run)
            assert m, job
            assert int(m.group(1)) + 15 <= j["timeout-minutes"], job
            assert "cargo mutants --list" in run and "listed.txt" in run, job
            report = self._runs(self.MUT["jobs"][report_job])
            assert f"--expect-runs {self._count(job)}" in report, report_job
            assert "--fail-on-incomplete" in report, report_job

    #: The monthly schedule (the full set). The weekly one (the selection)
    #: was dropped on 2026-12-21: every push mutates its changed lines, and
    #: the weekly pass beside several pushes' passes held all twenty runners
    #: of the free plan for a day.
    CRONS = ("41 5 1 * *",)

    def test_the_only_schedule_is_the_months_full_set(self):
        """Decision of 2026-12-07, changed 2026-12-21: the full set monthly
        and on a dispatch that asks for it; the selection over all of
        rheon-core only on a dispatch. The full set is about 5.5 hours of
        runner at ninety-six shards, at the 325-minute stop, so it takes
        twice the shards."""
        crons = tuple(entry["cron"] for entry in self.MUT["on"]["schedule"])
        assert crons == self.CRONS, crons
        tests = self.MUT["on"]["workflow_dispatch"]["inputs"]["tests"]
        assert tests["options"] == ["selection", "full"] and tests["default"] == "selection"
        listing = self.MUT["jobs"][self.WEEKLY_LISTING]
        (size,) = [s for s in listing["steps"] if s.get("id") == "size"]
        assert f"github.event.schedule == '{self.CRONS[0]}'" in size["env"]["FULL"]
        assert "inputs.tests == 'full'" in size["env"]["FULL"]
        assert "tests=full; shards=192; else tests=selection; shards=96" in size["run"]
        assert " ".join(listing["if"].split()) == " ".join(self.MUT["jobs"]["weekly"]["if"].split())
        assert self.MUT["jobs"]["weekly"]["needs"] == self.WEEKLY_LISTING

    @pytest.mark.parametrize("job", ["changed", "weekly"])
    def test_every_mutants_run_is_cheap_the_way_the_selection_says(self, job):
        """The `mutants` cargo profile (opt-level 0, incremental) with
        `CARGO_INCREMENTAL=1` set where the cache action's 0 would override
        it; a nextest profile that stops a mutant's run at its first
        failure, `mutants` (the selection) or, for the weekly pass's full
        set, `mutants-full`; and proptest at 32 cases, which a mutant needs
        one failing case of, not the input space."""
        spec = self.MUT["jobs"][job]
        (step,) = [
            s
            for s in spec["steps"]
            if "cargo mutants" in s.get("run", "") and "timeout" in s["run"]
        ]
        assert "--profile mutants " in step["run"], job
        profile_cfg = tomllib.loads(
            (pathlib.Path(__file__).resolve().parents[1] / "Cargo.toml").read_text(encoding="utf-8")
        )["profile"]["mutants"]
        # Dev at opt-level 0 without debuginfo: opt-level 1 cost the same per
        # mutant on CI and ran the 12G scope to its edge (PLAN 684 M6).
        assert profile_cfg["inherits"] == "dev" and "opt-level" not in profile_cfg, job
        assert profile_cfg["debug"] == 0 and profile_cfg["incremental"] is True, job
        assert step["env"]["CARGO_INCREMENTAL"] == "1", job
        assert step["env"]["PROPTEST_CASES"] == "32", job
        profile = step["env"]["NEXTEST_PROFILE"]
        if job == "changed":
            assert profile == "mutants"
        else:
            assert (
                profile
                == "${{ needs.weekly-list.outputs.tests == 'full' && 'mutants-full' || 'mutants' }}"
            )
        nextest = tomllib.loads(
            (pathlib.Path(__file__).resolve().parents[1] / ".config/nextest.toml").read_text(
                encoding="utf-8"
            )
        )["profile"]
        assert {"mutants", "mutants-full"} <= set(nextest)

    def test_a_push_cannot_cancel_the_weekly_pass(self):
        assert "github.event_name" in self.MUT["concurrency"]["group"]

    def _group(
        self, event: str, ref: str, sha: str, schedule: str = "", tests: str = "", again=False
    ) -> str:
        """The concurrency group mutants.yml gives a run, its expressions
        evaluated. They use only contexts, quoted strings, `format`, `==`, `!=`,
        `&&` and `||`, which mean what Python's `==`, `!=`, `and` and `or` mean,
        values and precedence alike."""
        github = SimpleNamespace(
            event_name=event, ref=ref, sha=sha, event=SimpleNamespace(schedule=schedule)
        )
        inputs = SimpleNamespace(tests=tests, again=again)

        def value(m: re.Match[str]) -> str:
            expr = m.group(1).replace("&&", " and ").replace("||", " or ")
            expr = expr.replace("inputs.continue", "inputs.again")  # Python's keyword
            assert re.fullmatch(r"[\w.' =!(),{}-]+", expr), expr
            names = {"github": github, "inputs": inputs, "format": lambda f, *a: f.format(*a)}
            return str(eval(expr, {"__builtins__": {}}, names))

        return re.sub(r"\$\{\{(.*?)\}\}", value, self.MUT["concurrency"]["group"])

    def test_push_passes_queue_one_at_a_time_and_lose_no_diff(self):
        """Every push to main shares one group, and nothing cancels a running
        pass: at most one push pass runs, in at most fourteen runners, leaving
        six of the account's twenty jobs free for CI on a normal push (the
        whole-crate pass runs only monthly or by hand, and takes at most
        fourteen too; on 2026-12-21 several passes at once held every runner
        for a day). GitHub keeps one pending run a group and cancels an older
        pending one; that loses nothing, because a push's pass tests what the
        ledger says no pass has, not its own push's. A pass that continues one
        is in the same group. A pull request's runs share one group and the
        newer commit cancels the older, since it lists the whole pull request's
        diff again (task 219); the schedule and a dispatch keep one group each."""
        main = "refs/heads/main"
        shas = ("a1" * 20, "b2" * 20, "c3" * 20)
        pushes = {self._group("push", main, sha) for sha in shas}
        assert pushes == {f"mutants-push-{main}"}, pushes
        pr = "refs/pull/7/merge"
        prs = {self._group("pull_request", pr, sha) for sha in ("d4" * 20, "e5" * 20)}
        assert len(prs) == 1, prs
        cancel = self.MUT["concurrency"]["cancel-in-progress"]
        assert cancel == "${{ github.event_name != 'push' && !inputs.continue }}", cancel
        assert {self._group("workflow_dispatch", main, "a1" * 20, again=True)} == pushes
        others = {
            self._group(event, main, "f6" * 20)
            for event in ("schedule", "workflow_dispatch", "pull_request")
        }
        assert not others & pushes, (others, pushes)
        (monthly,) = (self._group("schedule", main, "f6" * 20, cron) for cron in self.CRONS)
        assert monthly == f"mutants-schedule-{main}-{self.CRONS[0]}"
        dispatch = self._group("workflow_dispatch", main, "f6" * 20, tests="selection")
        assert dispatch == f"mutants-workflow_dispatch-{main}-selection"
        assert dispatch != self._group("workflow_dispatch", main, "f6" * 20, tests="full")

    def test_mutants_never_holds_more_than_fourteen_runners_per_pass(self):
        push = self.MUT["jobs"]["changed"]["strategy"]["max-parallel"]
        whole = self.MUT["jobs"]["weekly"]["strategy"]["max-parallel"]
        assert push <= 14 and whole <= 14 and push + whole <= 28, (push, whole)
        # The second round starts after the first has ended.
        rest = self.MUT["jobs"]["rest"]
        assert rest["strategy"]["max-parallel"] <= 14 and "rest-list" in rest["needs"]
        assert "changed" in self.MUT["jobs"]["rest-list"]["needs"]

    def test_what_a_shard_did_not_reach_runs_again_alone(self):
        """Four shards of run 52723717388 were stopped at their 300 minutes
        by survivors of 34 to 64 minutes each, and 64 mutants had no outcome.
        A second round, the shards' own steps, gives each such mutant a
        runner: the listing in as many slices as it has mutants, so that
        shard `i` is dealt mutant `i` alone. Its results come under the
        prefix the report downloads."""
        jobs = self.MUT["jobs"]
        assert jobs["rest"]["steps"] == jobs["changed"]["steps"]
        assert jobs["rest"]["env"] == {
            "SHARDS": "${{ needs.changed-list.outputs.mutants }}",
            "ARTIFACT": "mutants-changed-rest",
        }
        assert jobs["rest"]["needs"] == [self.LISTING, "baseline", "rest-list"]
        assert jobs["rest"]["strategy"]["matrix"] == {
            "shard": "${{ fromJSON(needs.rest-list.outputs.matrix) }}"
        }
        assert "needs.rest-list.outputs.left != '0'" in jobs["rest"]["if"]
        assert not jobs["rest"]["strategy"]["fail-fast"]
        # A shard that failed or was lost leaves its mutants to it too.
        assert "needs.changed.result" not in jobs["rest-list"]["if"]
        assert "!cancelled()" in jobs["rest-list"]["if"]
        listing = self._step("rest-list", "mutants_rest.py")
        assert "shards/* --to-run pass/to_run.txt" in listing["run"]
        patterns = [s.get("with", {}).get("pattern") for s in jobs["rest-list"]["steps"]]
        assert "mutants-changed-*" in patterns

    def test_one_job_writes_the_ledger_from_the_reports_verdict(self):
        """`scripts/mutants_ledger.py record` alone writes the two refs, in
        the one job that can, on a pass over main: after a report that failed
        too, since the verdict names the files that were tested, but never
        without a verdict."""
        jobs = self.MUT["jobs"]
        record = jobs["record"]
        assert record["needs"] == "changed-report"
        assert " ".join(record["if"].split()) == (
            "always() && needs.changed-report.result != 'skipped'"
            " && github.ref == 'refs/heads/main'"
            " && (github.event_name == 'push' || inputs.continue)"
        )
        assert record["permissions"] == {"contents": "write"}
        assert "mutants_ledger.py record --out pass" in self._runs(record)
        report = self._step("changed-report", "mutants_report.py")
        assert "--verdict verdict.json" in report["run"]
        assert "||" not in report["run"], "its exit is the report's"
        (verdict,) = [
            s for s in record["steps"] if s.get("with", {}).get("name") == "mutants-verdict"
        ]
        assert "continue-on-error" not in verdict, "no verdict, no ledger"
        writers = [n for n, j in jobs.items() if "write" in j.get("permissions", {}).values()]
        assert writers == ["record", "continue"], writers

    def test_the_next_pass_is_dispatched_by_a_job_that_can_do_nothing_else(self):
        """GitHub starts no run for what a workflow's own token does, but for
        a dispatch, which takes `actions: write`. The job that has it checks
        out nothing and runs one call. It starts nothing on a cancelled pass,
        nor where the ledger says no file is left that was not tried at this
        commit, nor where main has moved on, whose push has its own pass."""
        job = self.MUT["jobs"]["continue"]
        assert job["permissions"] == {"actions": "write"}
        assert job["needs"] == "record"
        assert job["if"] == (
            "!cancelled() && needs.record.result == 'success'"
            " && needs.record.outputs.again == 'true'"
        )
        (step,) = job["steps"]
        assert "uses" not in step and step["env"] == {"GH_TOKEN": "${{ github.token }}"}
        assert step["run"].split() == [
            *("gh", "api", "--method", "POST"),
            '"repos/$GITHUB_REPOSITORY/actions/workflows/mutants.yml/dispatches"',
            *("-f", "ref=main", "-f", "'inputs[continue]=true'"),
        ]
        ahead = self._step("record", "git ls-remote origin refs/heads/main")["run"]
        assert ahead.index("exit 0") < ahead.index('echo "again=$AGAIN"')
        assert "exit 1" in ahead, "files left with no pass to take them fail the run"


class TestTheRustTestsLinkNoPython:
    """`cargo test --workspace` leaves rheon-py out, in every workflow and in
    the gate (2026-09-24). With it in the build, pyo3-polars turns on
    polars-error's `python` feature, and every test binary that links polars
    links libpython too. uv's own interpreters keep libpython off the Linux
    loader's path, so on the 3.13 and 3.14 legs the CLI's tests could not
    start. rheon-py has no Rust tests to lose; pytest covers it."""

    EXCLUDE = "--exclude rheon-py"
    #: A `cargo test` over the workspace, whatever flags (the profile) come
    #: between the two.
    WORKSPACE_TEST = re.compile(r"cargo test\b[^\n]*--workspace")
    ROOT = pathlib.Path(__file__).resolve().parents[1]

    def test_every_workflow_leaves_the_extension_out(self):
        found = [
            (f"{name}:{job_name}", str(step.get("run", "")))
            for name, wf in ALL.items()
            for job_name, job in wf.get("jobs", {}).items()
            for step in job.get("steps", [])
            if self.WORKSPACE_TEST.search(str(step.get("run", "")))
        ]
        assert {where.split(":")[0] for where, _ in found} >= {"ci.yml", "polars-canary.yml"}
        for where, run in found:
            assert self.EXCLUDE in run, where

    def test_the_gate_leaves_it_out_too(self):
        gate = (self.ROOT / "scripts/gate.sh").read_text(encoding="utf-8")
        runs = [
            line
            for line in gate.splitlines()
            if self.WORKSPACE_TEST.search(line) and not line.lstrip().startswith("#")
        ]
        assert runs and all(self.EXCLUDE in line for line in runs), runs

    def test_the_coverage_script_leaves_it_out_too(self):
        """`scripts/coverage.sh` runs the Rust tests under llvm-cov; without
        the exclusion every test binary links libpython, as above, and on
        Linux with a uv-managed Python the step cannot start (task 160, SC5)."""
        script = (self.ROOT / "scripts/coverage.sh").read_text(encoding="utf-8")
        runs = [
            line
            for line in script.splitlines()
            if "cargo llvm-cov" in line and not line.lstrip().startswith("#")
        ]
        assert runs and all(self.EXCLUDE in line for line in runs), runs

    def _packages(self, *selection: str) -> set[str]:
        """Every package cargo would build for `selection`, dev and build
        dependencies included, from this checkout's lock. `--locked`, not
        `--frozen`: release.yml runs pytest where only the extension has
        been built, so cargo may have crates to fetch, as the CLI fixture does."""
        cmd = ["cargo", "tree", *selection, "--locked", "--prefix", "none", "--format", "{p}"]
        try:
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", cwd=self.ROOT, check=False
            )
        except FileNotFoundError:
            pytest.fail("cargo is not on PATH; `source scripts/env.sh` first")
        assert res.returncode == 0, res.stderr
        return {line.split()[0] for line in res.stdout.splitlines() if line.strip()}

    def test_without_it_nothing_in_the_build_links_python(self):
        """The mechanism, asked of cargo: pyo3-ffi is the package whose build
        script links libpython. The control shows the check can fail: with
        rheon-py in, it is there."""
        assert "pyo3-ffi" in self._packages("--workspace")
        left = self._packages("--workspace", *self.EXCLUDE.split())
        assert "rheon-cli" in left and "rheon-polars" in left
        assert not {"pyo3", "pyo3-ffi"} & left, sorted({"pyo3", "pyo3-ffi"} & left)


PREP = "./.github/actions/linux-build-prep"
PREP_ACTION = WORKFLOWS[0].parents[1] / "actions/linux-build-prep/action.yml"
REPORT_ACTION = WORKFLOWS[0].parents[1] / "actions/machine-report/action.yml"


class TestOneBuildIsTestedByEveryShard:
    """On macOS and Windows one job builds the extension and the test
    binaries, and the shards take them (PLAN 1119). What this must not cost
    is certainty: a shard tests this commit's build or fails. It has no step
    that builds, none that may be skipped or fail quietly, and it runs only
    after its builder passed."""

    BUILDS = "maturin develop"

    def test_a_shard_waits_for_its_own_images_build(self):
        for job, builder in BUILT_ELSEWHERE.items():
            assert CI["jobs"][job]["needs"] == builder
            # Only if the builder passed, and skipped where the event has no
            # such runner: GitHub's own rule where there is no condition, and
            # named where a `release-push` that failed would skip it too.
            condition = CI["jobs"][job].get("if")
            if CI["jobs"][builder].get("needs") == "release-push":
                assert (
                    condition == f"${{{{ !cancelled() && needs.{builder}.result == 'success' }}}}"
                )
            else:
                assert condition is None and "needs" not in CI["jobs"][builder]
            here = CI["jobs"][job]["strategy"]["matrix"]["os"]
            assert set(here) <= set(CI["jobs"][builder]["strategy"]["matrix"]["os"]), job
        shards = CI["jobs"]["test-windows"]["strategy"]["matrix"]["os"]
        assert shards == CI["jobs"]["extension-windows"]["strategy"]["matrix"]["os"]

    @pytest.mark.parametrize("private", [False, True, None])
    @pytest.mark.parametrize(
        "event", ["push", "pull_request", "schedule", "workflow_dispatch", "release"]
    )
    def test_each_event_builds_for_the_images_it_tests_and_no_other(self, event, private):
        ran = workflow_model.jobs(CI, event, private)
        built = {j.runs_on for j in ran if j.key in BUILDERS}
        shards = {j.runs_on for j in ran if j.key in ("test-macos", "test-windows")}
        rust = {j.runs_on for j in ran if j.key in ("test", "test-macos-rust")}
        rust -= {"ubuntu-latest"}
        assert built == shards == rust

    @pytest.mark.parametrize("job", sorted(BUILT_ELSEWHERE))
    def test_a_shard_has_no_way_to_build_or_to_go_on_without_the_build(self, job):
        """Its steps are those of the job that builds for itself, each `if`
        on the OS: evaluated for this job's runner, no build runs, and the
        download and the check do."""
        spec = CI["jobs"][job]
        part = 1 if job.startswith("test-") else None
        mac = "macos" in job
        context = {
            "runner.os": "macOS" if mac else "Windows",
            "matrix.part": part,
            "matrix.python": "3.12",
            "matrix.os": "macos-latest" if mac else "windows-latest",
            "steps.data-cache.outputs.cache-hit": "",
            "steps.data-fetch.outcome": "success",
            "cancelled": False,
        }

        def runs(step):
            return bool(workflow_model.evaluate(step.get("if", "true"), context))

        steps = spec["steps"]
        assert not [
            s
            for s in steps
            if runs(s)
            and re.search(rf"{self.BUILDS}|cargo_build\.py|cargo build", str(s.get("run", "")))
        ]
        names = [s.get("name") for s in steps]
        got, held = (
            names.index("the build of this commit"),
            names.index("hold it to this commit and install it"),
        )
        test = next(
            i
            for i, s in enumerate(steps)
            if re.search(r"--no-sync pytest|compare_release\.py", str(s.get("run", "")))
        )
        assert got < held < test
        for step in (steps[got], steps[held]):
            assert runs(step) and "continue-on-error" not in step, step
        assert steps[got]["with"]["name"] == "extension-${{ matrix.os }}"
        # From this run alone: no other run, no token to reach one.
        assert set(steps[got]["with"]) == {"name", "path"}
        assert steps[held]["run"] == (
            'uv run --no-sync python scripts/ci_build.py restore "${{ runner.temp }}/built"'
        )

    def test_linux_builds_for_itself_and_restores_nothing(self):
        for job in MATRIX_JOBS:
            context = {"runner.os": "Linux", "matrix.part": 1, "matrix.python": "3.12"}
            runs = {
                s.get("name"): workflow_model.evaluate(s.get("if", "true"), context)
                for s in CI["jobs"][job]["steps"]
                if s.get("name") in ("build the extension", "the build of this commit")
                or "hold it to this commit" in s.get("name", "")
            }
            assert runs == {
                "build the extension": True,
                "the build of this commit": False,
                "hold it to this commit and install it": False,
            }, job

    def test_both_kinds_of_shard_make_the_same_build(self):
        """The command a Linux shard builds with is the builders', and so are
        the sync before it and the variables that reach cargo."""
        (own,) = [s for s in CI["jobs"]["test"]["steps"] if s.get("name") == "build the extension"]
        assert "env" not in own
        for builder in BUILDERS:
            spec = CI["jobs"][builder]
            runs = [str(s.get("run", "")) for s in spec["steps"]]
            assert runs.count(own["run"]) == 1, builder
            assert runs.index("uv sync --locked --no-install-project") < runs.index(own["run"])
            assert set(spec["env"]) == {"UV_PYTHON"}
            assert not any("env" in s for s in spec["steps"])

    def test_a_test_binary_comes_from_the_build_or_the_test_fails(self):
        for step in CI["jobs"]["test"]["steps"]:
            if step.get("name") not in ("pytest", "pytest serial"):
                continue
            value = step["env"]["RHEON_TEST_BINARIES"]
            where = {"runner.temp": "/t"}
            for os_ in ("macOS", "Windows"):
                got = workflow_model.evaluate(value, {"runner.os": os_, **where})
                assert got == "/t/built/binaries"
            assert workflow_model.evaluate(value, {"runner.os": "Linux", **where}) == ""

    def test_the_builds_artifact_is_whole_and_holds_nothing_pypi_would_take(self):
        """The release's upload collects every wheel and source archive of
        its run's artifacts, so none may be in this one; and the release
        reads each artifact for as long as it may accept the run."""
        for builder in BUILDERS:
            steps = CI["jobs"][builder]["steps"]
            names = [s.get("name") for s in steps]
            assert names.index("build the extension") < names.index("build the test binaries")
            assert names.index("build the test binaries") < names.index(
                "what was built, from which commit"
            )
            uploads = [s for s in steps if "upload-artifact" in str(s.get("uses", ""))]
            assert {s["with"]["name"]: s["with"]["path"] for s in uploads} == {
                "extension-${{ matrix.os }}": "built",
                "built-by-${{ matrix.os }}": "built/manifest.json",
            }
            for step in uploads:
                assert step["with"]["if-no-files-found"] == "error"
                assert step["with"]["retention-days"] == 14
                assert "if" not in step

    @pytest.mark.parametrize(
        ("windows", "want"), [("success", True), ("failure", False), ("cancelled", False)]
    )
    def test_the_reference_waits_for_every_shard_of_its_push(self, windows, want):
        spec = CI["jobs"]["docs"]
        assert set(spec["needs"]) == {"test", "extension-windows", "test-windows"}
        context = {
            "cancelled": False,
            "github.event_name": "push",
            "github.ref": "refs/heads/main",
            "needs.test.result": "success",
            "needs.extension-windows.result": "success",
            "needs.test-windows.result": windows,
        }

        def runs(**change):
            return bool(workflow_model.evaluate(spec["if"], {**context, **change}))

        assert runs() is want
        # A builder that failed skips its shards: no page either.
        for result in ("failure", "cancelled"):
            broken = {
                "needs.extension-windows.result": result,
                "needs.test-windows.result": "skipped",
            }
            assert not runs(**broken)
        # A private repository's push has no Windows at all.
        private = {
            "needs.extension-windows.result": "skipped",
            "needs.test-windows.result": "skipped",
        }
        assert runs(**private)
        assert not runs(**{**private, "needs.test.result": "failure"})
        assert not runs(**{"github.event_name": "workflow_dispatch"})
        assert not runs(**{"github.ref": "refs/heads/other"})


def _every_step():
    for name, workflow in sorted(ALL.items()):
        for job, spec in workflow.get("jobs", {}).items():
            yield name, job, spec, spec.get("steps", [])


class TestTheLinuxPrepIsOneAction:
    """The step that frees the runner's disk and swaps in lld was five copies
    of the same ten lines (docs/SIMPLIFICATION.md, S7). One composite action
    now, so a sixth workflow calls it rather than copying whichever version
    it finds first."""

    def test_every_prep_step_calls_the_action_and_none_copies_it(self):
        callers = []
        for name, job, _, steps in _every_step():
            for step in steps:
                if "free disk" in step.get("name", ""):
                    assert step.get("uses") == PREP, f"{name}:{job} does not call {PREP}"
                    callers.append(f"{name}:{job}")
                run = str(step.get("run", ""))
                assert "fuse-ld=lld" not in run and "/usr/share/dotnet" not in run, (
                    f"{name}:{job} copies the prep again"
                )
        # Every caller by name, so a new one is a decision: the two NumPy
        # jobs were added on 2026-09-30, the two floor legs on 2026-10-07,
        # the instruction counts (Valgrind) on 2026-10-12, the oracle grids'
        # shards on 2026-10-25, the VM checks' wheel builds on 2026-11-18,
        # the R oracles on 2026-11-22, the mutants' one baseline on 2026-12-23
        # and their second round on 2026-12-30.
        assert sorted(callers) == [
            "budgets.yml:instructions",
            "ci.yml:bits",
            "ci.yml:bits-macos",
            "ci.yml:test",
            "ci.yml:test-macos",
            "ci.yml:test-macos-rust",
            "ci.yml:test-windows",
            "cli-memory.yml:measure",
            "leakcheck.yml:native",
            "mutants.yml:baseline",
            "mutants.yml:changed",
            "mutants.yml:rest",
            "oracles.yml:grid",
            "oracles.yml:r-oracles",
            "polars-canary.yml:floor-polars",
            "polars-canary.yml:latest-polars",
            "polars-canary.yml:next-numpy",
            "suites.yml:floor-polars",
            "suites.yml:next-numpy",
            "suites.yml:next-polars",
            "test-impact.yml:python",
            "test-impact.yml:rust",
            "vm-checks.yml:checks",
        ], callers

    def test_a_local_action_follows_the_checkout(self):
        """A local action is read from the checked-out tree."""
        for name, job, _, steps in _every_step():
            uses = [str(s.get("uses", "")) for s in steps]
            for i, u in enumerate(uses):
                if u.startswith("./"):
                    assert any(x.startswith("actions/checkout@") for x in uses[:i]), (
                        f"{name}:{job} calls {u} before the checkout"
                    )

    def test_it_runs_on_linux_alone(self):
        """The action refuses another OS, so a matrix job guards the call."""
        for name, job, spec, steps in _every_step():
            for step in steps:
                if step.get("uses") != PREP:
                    continue
                if str(spec.get("runs-on", "")).startswith("ubuntu-"):
                    continue
                assert step.get("if") == "runner.os == 'Linux'", f"{name}:{job} is unguarded"

    def test_the_action_frees_the_disk_then_installs_then_writes_the_linker(self):
        action = yaml.safe_load(PREP_ACTION.read_text(encoding="utf-8"))
        assert action["runs"]["using"] == "composite"
        (step,) = action["runs"]["steps"]
        run = step["run"]
        at = [run.index(x) for x in ("RUNNER_OS", "rm -rf", "apt-get install", "fuse-ld=lld")]
        assert at == sorted(at), "out of order"
        # Inputs reach the script through its environment, never pasted in.
        assert "${{" not in run
        assert set(action["inputs"]) == {"packages", "update-lists"}


class TestActionsArePinnedToCommits:
    """`.github/dependabot.yml` says actions are pinned to commit SHAs, since a
    tag or a branch can be repointed by whoever owns the action; Dependabot
    then proposes the bumps. `dtolnay/rust-toolchain@stable` was a branch, at
    13 sites, release.yml's wheel build among them (task 160, CI1). Read from
    the text, since YAML drops the comment that names the version."""

    FILES = [*WORKFLOWS, *sorted(PREP_ACTION.parents[1].glob("*/action.yml"))]
    USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+?)@(\S+)(.*)$")

    def _external(self):
        for path in self.FILES:
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                m = self.USES.match(line)
                if m and not m.group(1).startswith("./"):
                    yield f"{path.name}:{n}", m.group(1), m.group(2), m.group(3)

    def test_every_external_action_is_a_commit_with_its_version_named(self):
        found = list(self._external())
        assert len(found) > 40, len(found)
        for where, action, ref, rest in found:
            assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{where}: {action}@{ref} is not a commit"
            assert re.match(r"\s+#\s+\S", rest), f"{where}: {action} names no version"


class TestTheToolsATestRunInstallsArePinned:
    """A test tool that a workflow installs at its newest version can break a
    release on a day when nothing here changed. Those that follow the newest on
    purpose are the release's own installs of the wheels, which get what a user
    gets, and `suites.yml` and the canary, whose subject the newest versions
    are; none of them is one of these commands."""

    PINNED = re.compile(r"[=]{2}\d+(\.\d+)+$")

    @staticmethod
    def _runs():
        for name, workflow in ALL.items():
            for job, spec in workflow["jobs"].items():
                for step in spec.get("steps", []):
                    if "run" in step:
                        yield f"{name}:{job}", str(step["run"]).replace("\\\n", " ")

    def test_every_cargo_tool_names_its_version_and_uses_its_lock(self):
        found = [
            (where, line)
            for where, run in self._runs()
            for line in re.findall(r"cargo install [^\n]*", run)
        ]
        assert len(found) > 5, found
        for where, line in found:
            assert re.search(r"--version (\d+\.\d+\.\d+|\"\$\{\{ steps\.pins\.)", line), where
            assert "--locked" in line, where

    def test_every_package_added_to_a_run_is_pinned_or_ranged(self):
        """`uv run --with` builds an environment outside the lock. Polars'
        range is the package's own; NumPy is one version."""
        found = [
            (where, requirement.strip("\"'"))
            for where, run in self._runs()
            for requirement in re.findall(r"--with[ =](\"[^\"]+\"|\S+)", run)
        ]
        assert "numpy" in {re.split(r"[=<>]", r)[0] for _, r in found}
        for where, requirement in found:
            ranged = requirement == "polars>=1.37.0,<3"
            assert ranged or self.PINNED.search(requirement), f"{where}: {requirement}"

    @pytest.mark.pins
    def test_the_memory_runs_numpy_is_the_locks(self):
        """One NumPy in both, so the pin moves when `uv.lock` does. Marked
        `pins`: the legs on another NumPy write their own into `uv.lock`."""
        lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
        (locked,) = (p["version"] for p in lock["package"] if p["name"] == "numpy")
        added = [r for w, run in self._runs() for r in re.findall(r"numpy==[\w.]+", run)]
        assert added == [f"numpy=={locked}"]

    def test_the_r_packages_are_one_days_and_the_versions_the_oracles_were_read_on(self):
        """The mirror as it stood on one date, and each package's version
        held after the install, which is the version its tests name."""
        runs = [r for w, r in self._runs() if "install.packages" in r]
        (run,) = runs
        mirror = r"https://packagemanager\.posit\.co/cran/__linux__/noble/(\S+?)\""
        (day,) = re.findall(mirror, run)
        assert re.fullmatch(r"20\d\d-\d\d-\d\d", day), day
        wanted = dict(re.findall(r"(\w+) = \"([\d.-]+)\"", run.split("want <- c(")[1]))
        assert set(wanted) == {"highfrequency", "yuima", "sandwich"}
        assert "packageVersion(p) == want[[p]]" in run
        said = (REPO / "tests/r_oracle/test_power_variation_r.py").read_text(encoding="utf-8")
        for package in ("yuima", "highfrequency"):
            assert wanted[package] in said, package


class TestTheDeclaredRustVersionBuildsTheLock:
    """`rust-version` in the workspace's Cargo.toml is the oldest Rust a
    source build supports. It said 1.85 while the locked tree held `sysinfo`
    0.39.6 (1.95) and `simd-json` 0.17.3 (1.88), so an sdist install on Rust
    1.85-1.94 failed in cargo (task 160, CI4). The declaration must cover
    every resolved package's own."""

    ROOT = pathlib.Path(__file__).resolve().parents[1]

    @staticmethod
    def _version(text: str) -> tuple[int, ...]:
        return tuple(int(part) for part in text.split("."))

    def test_the_workspace_declares_at_least_what_its_dependencies_need(self):
        cmd = ["cargo", "metadata", "--locked", "--format-version", "1"]
        try:
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", cwd=self.ROOT, check=False
            )
        except FileNotFoundError:
            pytest.fail("cargo is not on PATH; `source scripts/env.sh` first")
        assert res.returncode == 0, res.stderr
        import json

        meta = json.loads(res.stdout)
        members = set(meta["workspace_members"])
        declared = {p["name"]: p["rust_version"] for p in meta["packages"] if p["id"] in members}
        needed = max(
            (
                (p["rust_version"], p["name"])
                for p in meta["packages"]
                if p.get("rust_version") and p["id"] not in members
            ),
            key=lambda t: self._version(t[0]),
        )
        assert len(set(declared.values())) == 1, declared
        floor = next(iter(declared.values()))
        assert self._version(floor) >= self._version(needed[0]), (floor, needed)


class TestTheDeclaredRustVersionCompiles:
    """The check above reads what the dependencies declare, and no job
    compiled the workspace on the Rust it declares: every build used the
    newest stable, so a source build on an older Rust the declaration admits
    was never tried (review 2026-10-06, CI11). A weekly job checks the whole
    workspace on exactly that Rust, from the lock as committed. The version
    is read from Cargo.toml, so a change to `rust-version` moves the job
    with it or fails here."""

    ROOT = pathlib.Path(__file__).resolve().parents[1]

    def _declared(self) -> str:
        cargo = tomllib.loads((self.ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        return cargo["workspace"]["package"]["rust-version"]

    def test_a_weekly_linux_job_checks_the_workspace_on_the_declared_rust(self):
        declared = self._declared()
        workflow = ALL["msrv.yml"]
        assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}, workflow["on"]
        (cron,) = (entry["cron"] for entry in workflow["on"]["schedule"])
        minute, hour, day, month, weekday = cron.split()
        assert (day, month) == ("*", "*") and weekday.isdigit(), f"not weekly: {cron}"
        (job,) = workflow["jobs"].values()
        assert job["runs-on"] == "ubuntu-latest"
        toolchains = [
            s.get("with", {}).get("toolchain")
            for s in job["steps"]
            if "dtolnay/rust-toolchain@" in str(s.get("uses", ""))
        ]
        assert toolchains == [declared], toolchains
        runs = [str(s.get("run", "")) for s in job["steps"]]
        # `+<version>`: the repository's rust-toolchain.toml names `stable`,
        # which a bare `cargo` inside the checkout would take instead.
        assert any(f"cargo +{declared} check --workspace --locked" in r for r in runs), runs


class TestEveryDeselectedMarkerRunsSomewhere:
    """pyproject's addopts leaves the soak out of every run that does not ask
    for it, and no workflow asked: its resume test failed unseen from task 120
    to task 160 (TC11). Each marker the default run deselects must be the
    `-m` of some workflow's pytest step."""

    ROOT = pathlib.Path(__file__).resolve().parents[1]

    def test_each_marker_the_default_run_leaves_out_runs_in_a_workflow(self):
        pyproject = tomllib.loads((self.ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
        deselected = re.findall(r"\bnot (\w+)", addopts)
        assert deselected, addopts
        runs = [
            str(step.get("run", ""))
            for wf in ALL.values()
            for job in wf["jobs"].values()
            for step in job.get("steps", [])
        ]
        for marker in deselected:
            asks = re.compile(rf"pytest\b.*\s-m\s+(['\"]?){marker}\1(\s|$)")
            assert any(asks.search(run) for run in runs), f"no workflow runs `-m {marker}`"
