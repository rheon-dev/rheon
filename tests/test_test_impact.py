"""The test-impact selection (`scripts/test_impact.py`, read by
`scripts/quick.py`): a change's lines carried to the map's commit, the
functions that hold them, the tests that ran those, and the fallbacks that
run everything. The failure this guards against is silent: a test that
should have run and did not. So each rule is held here on a repository
small enough to read, and quick.py's union with the name map is held to
choose never fewer tests than the name map alone."""

import gzip
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import quick  # noqa: E402
import test_impact as ti  # noqa: E402
import test_impact_misses as misses  # noqa: E402

TIER = "essential"


class TestCarryingLines:
    """A line of the base, moved to the map's commit through `git diff -U0
    <map> <base>`."""

    def test_a_line_after_an_insertion_moves_back(self):
        hs = ti.hunks("@@ -5,0 +6,2 @@\n")
        assert ti._carry_line(3, hs) == (3, 3)
        assert ti._carry_line(8, hs) == (6, 6)

    def test_an_inserted_line_goes_to_the_two_it_sits_between(self):
        assert ti._carry_line(6, ti.hunks("@@ -5,0 +6,2 @@\n")) == (5, 6)

    def test_a_line_after_a_deletion_moves_on(self):
        hs = ti.hunks("@@ -5,2 +4,0 @@\n")
        assert ti._carry_line(4, hs) == (4, 4)
        assert ti._carry_line(5, hs) == (7, 7)

    def test_a_changed_line_goes_to_the_whole_old_hunk(self):
        hs = ti.hunks("@@ -5,2 +5,3 @@\n@@ -20 +21 @@\n")
        assert ti._carry_line(6, hs) == (5, 6)
        assert ti._carry_line(8, hs) == (7, 7)
        assert ti._carry_line(21, hs) == (20, 20)
        assert ti._carry_line(30, hs) == (29, 29)

    def test_the_changed_lines_of_a_diff(self):
        diff = "@@ -5,0 +6,2 @@\n@@ -9 +11 @@\n@@ -12,3 +14,0 @@\n"
        assert ti.changed_ranges(diff) == [(5, 6), (9, 9), (12, 14)]


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


SOURCE = textwrap.dedent(
    """\
    pub const K: f64 = 1.0;

    pub fn first(x: f64) -> f64 {
        x + 1.0
    }

    pub fn second(x: f64) -> f64 {
        x * 2.0
    }

    pub fn everywhere() {}
    """
)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository of one Rust file and its map: `t0` ran `first`, `t1`
    ran `second`, `t0`..`t2` ran `everywhere` (three of four tests)."""
    root = tmp_path / "r"
    (root / "crates/c/src").mkdir(parents=True)
    (root / "crates/c/src/m.rs").write_text(SOURCE, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "x", "--allow-empty")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "m")
    monkeypatch.setattr(ti, "REPO", root)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    tests = [{"id": f"rust:c t{i}", "secs": 1.0} for i in range(4)]
    path = "crates/c/src/m.rs"
    hits = {
        "rust:c t0": {(path, 3, 5), (path, 11, 11)},
        "rust:c t1": {(path, 7, 9), (path, 11, 11)},
        "rust:c t2": {(path, 11, 11)},
        "rust:c t3": set(),
    }
    m = ti.map_from(hits, tests, head, {})
    return root, head, m


def _edit(root, old, new):
    p = root / "crates/c/src/m.rs"
    p.write_text(p.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


class TestSelecting:
    def test_a_change_in_a_function_selects_the_tests_that_ran_it(self, repo):
        root, head, m = repo
        _edit(root, "x + 1.0", "x - 1.0")
        got = ti.select(m, head, ["crates/c/src/m.rs"])
        assert set(got.tests) == {"rust:c t0"}
        assert not got.everything and not got.state

    def test_a_change_outside_every_function_selects_every_test_of_the_file(self, repo):
        root, head, m = repo
        _edit(root, "K: f64 = 1.0", "K: f64 = 2.0")
        got = ti.select(m, head, ["crates/c/src/m.rs"])
        assert set(got.tests) == {"rust:c t0", "rust:c t1", "rust:c t2"}
        # A struct's or a constant's change in a crate's source can move
        # what serde writes.
        assert got.state

    def test_a_function_most_tests_run_selects_everything(self, repo):
        root, head, m = repo
        _edit(root, "pub fn everywhere() {}", "pub fn everywhere() { () }")
        got = ti.select(m, head, ["crates/c/src/m.rs"])
        assert got.everything and "EVERYTHING_SHARE" in got.everything[0]

    def test_a_serde_change_selects_the_state_tests(self, repo):
        root, head, m = repo
        _edit(root, "x * 2.0", "x * 2.0 // Serialize")
        assert ti.select(m, head, ["crates/c/src/m.rs"]).state

    def test_a_central_path_selects_everything(self, repo):
        _root, head, m = repo
        for path in ["Cargo.lock", "crates/c/build.rs", "crates/c/Cargo.toml", "tests/conftest.py"]:
            assert ti.select(m, head, [path]).everything, path

    def test_lines_move_with_the_commits_since_the_map(self, repo):
        root, head, m = repo
        # Ten lines above `second` after the map was built, committed; then
        # a change in `second`, now ten lines lower.
        _edit(root, "pub const K", "// a\n" * 10 + "pub const K")
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "lines")
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
        _edit(root, "x * 2.0", "x * 3.0")
        got = ti.select(m, base, ["crates/c/src/m.rs"])
        assert set(got.tests) == {"rust:c t1"}, got.tests

    def test_a_stale_map_selects_everything(self, repo, monkeypatch):
        root, head, m = repo
        monkeypatch.setattr(ti, "STALE_COMMITS", 2)
        for i in range(3):
            _edit(root, "pub const K", f"// {i}\npub const K")
            _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", str(i))
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
        _edit(root, "x * 2.0", "x * 3.0")
        got = ti.select(m, base, ["crates/c/src/m.rs"])
        assert got.everything and "STALE_COMMITS" in got.everything[0]

    def test_a_new_file_is_noted_not_selected(self, repo):
        root, head, m = repo
        (root / "crates/c/src/n.rs").write_text("pub fn n() {}\n", encoding="utf-8")
        got = ti.select(m, head, ["crates/c/src/n.rs"])
        assert not got.tests and any("new since the base" in n for n in got.notes)

    def test_the_map_round_trips(self, repo, tmp_path):
        _root, _head, m = repo
        path = tmp_path / "m.json.gz"
        m.save(path)
        back = ti.Map.load(path)
        assert (back.commit, back.tests, back.files, back.sets) == (
            m.commit,
            m.tests,
            m.files,
            m.sets,
        )
        # Three functions run by three different sets of tests.
        assert len(m.sets) == 3 and sum(len(f) for f in m.files.values()) == 3

    def test_a_map_of_another_format_is_refused(self, tmp_path):
        path = tmp_path / "m.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"format": ti.FORMAT + 1}, f)
        with pytest.raises(ValueError, match="format"):
            ti.Map.load(path)


class TestTheUnionWithTheNameMap:
    """quick.py runs what the name map chose and what the map adds."""

    def _impact(self, **kw):
        out = ti.Impact()
        for k, v in kw.items():
            setattr(out, k, v)
        return out

    def test_everything_runs_every_crate_and_file(self):
        p = quick.with_impact(quick.Plan(), self._impact(everything=["why"]))
        assert p.crates == quick.RUST_TESTED and p.tests == set(quick._test_files())
        assert p.rebuild

    def test_the_name_maps_choice_stays(self):
        floor = quick.plan(["crates/rheon-core/src/ewridge.rs"])
        before = (set(floor.crates), set(floor.targets), set(floor.tests))
        tests = {
            "rust:rheon-polars::bank chunk_invariance": ["runs x"],
            "py:tests/test_bank.py::test_a": ["runs y"],
        }
        p = quick.with_impact(floor, self._impact(tests=tests))
        assert before[0] <= p.crates and before[1] <= p.targets and before[2] <= p.tests

    def test_a_test_of_a_crate_not_run_whole_runs_alone(self):
        tests = {"rust:rheon-polars::bank chunk_invariance": ["runs x"]}
        p = quick.with_impact(quick.Plan(), self._impact(tests=tests))
        assert p.rust_tests == {"rheon-polars::bank": {"chunk_invariance"}}
        (step,) = quick.rust_steps(p, extended=True)
        assert step == [
            "cargo", "test", "--profile", "test-opt", "-p", "rheon-polars", "--test", "bank", "--",
            "--include-ignored", "--exact", "chunk_invariance",
        ]  # fmt: skip

    def test_a_crates_own_tests_run_as_its_lib(self):
        p = quick.with_impact(quick.Plan(), self._impact(tests={"rust:rheon-core a::b": ["r"]}))
        (step,) = quick.rust_steps(p, extended=False)
        assert step[:6] == ["cargo", "test", "-p", "rheon-core", "--lib", "--"]

    def test_the_extended_rust_run_builds_with_the_gates_profile(self):
        # The gate's profile (scripts/gate.sh); dev's opt-level 0 left a Monte Carlo
        # of the ignored tier running past 36 minutes.
        gate = (pathlib.Path(quick.__file__).parent / "gate.sh").read_text(encoding="utf-8")
        assert f"test_profile={quick.TEST_PROFILE}\n" in gate
        assert quick.cargo_test(extended=True) == ["cargo", "test", "--profile", "test-opt"]
        assert quick.cargo_test(extended=False) == ["cargo", "test"]

    def test_a_python_test_runs_alone_unless_its_file_runs(self):
        node = "tests/test_bank.py::test_x_y_z_not_a_real_name"
        p = quick.with_impact(quick.Plan(), self._impact(tests={f"py:{node}": ["r"]}))
        # Gone from its file since the map: the file runs whole.
        assert p.tests == {"tests/test_bank.py"} and not p.nodes

    def test_the_state_tests_run_on_a_layout_change(self):
        p = quick.with_impact(quick.Plan(), self._impact(state=True))
        assert ("rheon-polars", "state_fixtures") in p.targets
        assert ("rheon-core", "state_fixtures") in p.targets


class TestTheMisses:
    def test_failures_are_read_from_a_ci_log(self):
        log = textwrap.dedent(
            """\
            FAILED tests/test_bank.py::TestX::test_y[1-2] - assert
               ERROR tests/test_holt.py
                    FAIL [   0.123s] (12/6000) rheon-polars::bank chunk_invariance
                    FAIL [   2.0s] rheon-core ewridge::tests::foo
            """
        )
        assert misses.from_log(log) == {
            "py:tests/test_bank.py::TestX::test_y[1-2]",
            "py:tests/test_holt.py",
            "rust:rheon-polars::bank chunk_invariance",
            "rust:rheon-core ewridge::tests::foo",
        }

    def test_a_failure_is_chosen_by_its_crate_target_file_or_name(self):
        sel = {
            "crates": ["rheon-core"],
            "targets": ["rheon-polars::bank"],
            "rust_tests": {"rheon-cli::cli": ["runs"]},
            "py_files": ["tests/test_a.py"],
            "py_nodes": ["tests/test_b.py::T::test_c"],
            "static": ["tests/test_tiers.py"],
        }
        for t in [
            "rust:rheon-core x::y",
            "rust:rheon-polars::bank z",
            "rust:rheon-cli::cli runs",
            "py:tests/test_a.py::test_q",
            "py:tests/test_b.py::T::test_c[3]",
            "py:tests/test_tiers.py::test_t",
        ]:
            assert misses.chosen(t, sel), t
        for t in ["rust:rheon-cli::cli other", "py:tests/test_b.py::T::test_d"]:
            assert not misses.chosen(t, sel), t
        assert misses.chosen("rust:rheon-bench x", {**sel, "everything": ["why"]})

    def test_a_junit_report_is_read(self, tmp_path):
        path = tmp_path / "r.xml"
        path.write_text(
            '<testsuites><testsuite name="pytest">'
            '<testcase classname="tests.test_a.TestB" name="test_c[1]"><failure/></testcase>'
            '<testcase classname="tests.test_a" name="test_ok"/>'
            '</testsuite><testsuite name="rheon-core">'
            '<testcase classname="rheon-core" name="a::b"><failure/></testcase>'
            "</testsuite></testsuites>",
            encoding="utf-8",
        )
        assert misses.from_junit(path) == {
            "py:tests/test_a.py::TestB::test_c[1]",
            "rust:rheon-core a::b",
        }


class TestTheWorkflow:
    WF = yaml.safe_load((REPO / ".github/workflows/test-impact.yml").read_text(encoding="utf-8"))

    def test_it_runs_after_ci_on_main_and_nightly_never_beside_it(self):
        on = self.WF[True] if True in self.WF else self.WF["on"]
        assert on["workflow_run"] == {
            "workflows": ["CI"],
            "types": ["completed"],
            "branches": ["main"],
        }
        assert "schedule" in on and "push" not in on and "pull_request" not in on

    def test_a_newer_run_cancels_an_older_one(self):
        assert self.WF["concurrency"]["cancel-in-progress"] is True

    def test_the_map_is_an_artifact_named_after_its_commit(self):
        steps = self.WF["jobs"]["map"]["steps"]
        names = [s["with"]["name"] for s in steps if "upload-artifact" in s.get("uses", "")]
        assert names == [ti.ARTIFACT + "${{ steps.merge.outputs.sha }}"]

    def test_two_jobs_at_most_build_at_once(self):
        jobs = self.WF["jobs"]
        assert set(jobs) == {"rust", "python", "map"}
        assert not any("strategy" in j for j in jobs.values())


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="test_impact_runner.sh is a POSIX shell runner for Linux CI; Windows has no POSIX sh",
)
def test_the_runner_passes_through_outside_a_test_run(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEXTEST")}
    out = subprocess.run(
        ["bash", str(REPO / "scripts/test_impact_runner.sh"), "echo", "through"],
        env=env, capture_output=True, text=True, encoding="utf-8", check=True,
    )  # fmt: skip
    assert out.stdout.strip() == "through"
