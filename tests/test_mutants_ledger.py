"""The passes over `main`'s changed lines (mutants.yml): what each takes and
what it leaves outstanding (`scripts/mutants_ledger.py`), the order a shard's
tests start in (`scripts/mutants_order.py`), and the tests that caught its
mutants, run again on the unmutated tree (`scripts/mutants_clean_check.py`).

The ledger's tests run git on repositories they make, a bare one as the
remote; cargo-mutants' listing is stood in for by one mutant for each added
line of the diff the plan writes, which is what it lists by."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import yaml

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ledger = _load("mutants_ledger")
order = _load("mutants_order")
clean_check = _load("mutants_clean_check")

A = "crates/rheon-core/src/a.rs"
B = "crates/rheon-core/src/b.rs"
C = "crates/rheon-polars/src/c.rs"


class Origin:
    """A clone and its bare remote, with `refs/mutants/tested` at the first
    commit, and a pass's steps over them."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.work = tmp / "work"
        self.out = tmp / "pass"
        subprocess.run(["git", "init", "-q", "--bare", str(tmp / "origin.git")], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.work)], check=True)
        monkeypatch.chdir(self.work)
        for key, value in (("user.name", "t"), ("user.email", "t@t"), ("commit.gpgsign", "false")):
            self.git("config", key, value)
        self.git("remote", "add", "origin", str(tmp / "origin.git"))
        self.runs = 0
        self.first = self.push({A: self.body("a"), B: self.body("b"), C: self.body("c")})
        self.git("push", "-q", "origin", f"{self.first}:{ledger.TESTED}")

    @staticmethod
    def body(tag: str, n: int = 12) -> str:
        return "".join(f"fn {tag}_{i}() {{}}\n" for i in range(n))

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, encoding="utf-8", check=True
        )
        return done.stdout.strip()

    def push(self, files: dict[str, str | None]) -> str:
        for name, text in files.items():
            path = self.work / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        self.git("push", "-q", "--force", "origin", "HEAD:refs/heads/main")
        return self.git("rev-parse", "HEAD")

    def add(self, *names: str, lines: int = 3, tag: str = "new") -> str:
        """A commit that adds `lines` lines at each file's end."""
        return self.push(
            {n: (self.work / n).read_text(encoding="utf-8") + self.body(tag, lines) for n in names}
        )

    def ref(self, name: str) -> str:
        return (self.git("ls-remote", "origin", name).split() or [""])[0]

    def ledger(self) -> dict:
        return ledger.read_ledger(ledger.remote_ref("origin", ledger.LEDGER))

    def plan(self, most: int | None = 1440, base: str | None = None) -> tuple[dict, list[str]]:
        planned, diffs = ledger.plan("origin", base)
        listed = [name for path in diffs for name in listing(path, diffs[path])]
        taken = ledger.select(planned, listed, most)
        return planned, [n for n in listed if n.split(":")[0] in taken]

    def record(self, planned: dict, expected: list[str], **bad: dict[str, int]):
        """The pass's result, every mutant caught but as `failed` and
        `untested` count them by file."""
        files: dict[str, dict] = {}
        for name in expected:
            files.setdefault(name.split(":")[0], {"mutants": 0})["mutants"] += 1
        for path, f in files.items():
            f["failed"] = bad.get("failed", {}).get(path, 0)
            f["untested"] = bad.get("untested", {}).get(path, 0)
            f["done"] = not f["failed"] and not f["untested"]
        self.runs += 1
        return ledger.record(planned, {"files": files}, self.runs, "origin")


def listing(path: str, diff: str) -> list[str]:
    """A mutant for each line the diff adds, by its line in the new file."""
    found, at = [], 0
    for line in diff.splitlines():
        if m := re.match(r"@@ -\S+ \+(\d+)", line):
            at = int(m.group(1))
        elif at and line.startswith("+"):
            found.append(f"{path}:{at}:1: replace {line[1:]} with ()")
            at += 1
        elif at and line.startswith(" "):
            at += 1
    return found


@pytest.fixture
def origin(tmp_path, monkeypatch) -> Origin:
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return Origin(tmp_path, monkeypatch)


def lines(expected: list[str], path: str) -> list[int]:
    return [int(n.split(":")[1]) for n in expected if n.startswith(path + ":")]


def test_the_ledger_covers_the_sources_the_workflow_mutates():
    """A crate in the workflow's scope and not in the ledger's would have no
    diff, so none of its mutants would ever be listed."""
    workflow = yaml.safe_load((REPO / ".github/workflows/mutants.yml").read_text(encoding="utf-8"))
    files = re.findall(r"--file (\S+)", workflow["env"]["CHANGED_SCOPE"])
    assert files == [f"{path}/**" for path in ledger.SCOPE]


def test_a_clean_pass_moves_tested_to_the_head_and_empties_the_ledger(origin):
    head = origin.add(A, C)
    planned, expected = origin.plan()
    assert lines(expected, A) == lines(expected, C) == [13, 14, 15] and not lines(expected, B)
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head
    assert origin.ledger() == ledger.EMPTY


@pytest.mark.parametrize("bad", ["failed", "untested"])
def test_a_file_with_one_mutant_failed_or_untested_stays_and_the_rest_advance(origin, bad):
    """A survivor or a timeout is `failed`, a mutant with no outcome
    `untested`: one of either keeps its file, and `refs/mutants/tested`."""
    head = origin.add(A, B)
    planned, expected = origin.plan()
    assert origin.record(planned, expected, **{bad: {A: 1}}) == ([A], False)
    assert origin.ref(ledger.TESTED) == origin.first
    held = origin.ledger()
    assert held["files"] == {B: head} and held["attempted"][A][bad] == 1
    # The next push: A whole again from the first commit, B from its own.
    origin.add(A, B, lines=1, tag="fix")
    planned, expected = origin.plan()
    assert lines(expected, A) == [13, 14, 15, 16] and lines(expected, B) == [16]
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == origin.git("rev-parse", "HEAD")


def test_a_file_the_verdict_leaves_out_or_counts_short_stays(origin):
    origin.add(A, B)
    planned, _ = origin.plan()
    short = {"files": {A: {"mutants": 2, "failed": 0, "untested": 0, "done": True}}}
    after, outstanding = ledger.advance(planned, short, 1)
    assert outstanding == [A, B] and after["files"] == {}


def test_a_fix_in_the_tests_alone_takes_the_file_again(origin):
    origin.add(A)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={A: 1})
    head = origin.push({"crates/rheon-core/tests/t.rs": "fn t() {}\n"})
    planned, expected = origin.plan()
    assert lines(expected, A) == [13, 14, 15]
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head


def test_a_change_with_nothing_to_mutate_advances(origin):
    head = origin.push({"docs/x.md": "x\n"})
    planned, expected = origin.plan()
    assert expected == [] and planned["files"] == {}
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head


def test_a_pass_is_capped_at_whole_files_and_the_passes_over_a_commit_end(origin):
    """Seven mutants under a cap of five: A's three, then B's and C's. The
    survivor in A starts no pass of its own, and holds nobody up."""
    head = origin.add(A, B, C)
    planned, expected = origin.plan(most=5)
    assert {n.split(":")[0] for n in expected} == {A}
    outstanding, again = origin.record(planned, expected, failed={A: 1})
    assert (outstanding, again) == ([A, B, C], True)
    planned, expected = origin.plan(most=5)
    assert {n.split(":")[0] for n in expected} == {B}
    assert origin.record(planned, expected) == ([A, C], True)
    planned, expected = origin.plan(most=5)
    assert {n.split(":")[0] for n in expected} == {C}
    assert origin.record(planned, expected) == ([A], False), "only the survivor's file is left"
    assert origin.ledger()["files"] == {B: head, C: head}
    assert origin.ref(ledger.TESTED) == origin.first


def test_a_file_past_the_cap_is_taken_whole_and_smaller_ones_fill_a_pass(origin):
    origin.add(A, lines=9)
    planned, expected = origin.plan(most=5)
    assert len(expected) == 9, "a file is never split, so it is never left for ever"
    origin.add(B, C, lines=2)
    planned, expected = origin.plan(most=5)
    assert {n.split(":")[0] for n in expected} == {A}
    origin.record(planned, expected, failed={A: 1})
    planned, expected = origin.plan(most=5)
    assert {n.split(":")[0] for n in expected} == {B, C}, "A, tried here, comes last"


def test_a_pass_that_tested_no_file_through_starts_no_other(origin):
    origin.add(A, B)
    planned, expected = origin.plan(most=3)
    assert origin.record(planned, expected, untested={A: 3}) == ([A, B], False)


def test_a_file_longest_without_a_pass_goes_before_one_just_tried(origin):
    origin.add(A, B, C)
    planned, expected = origin.plan(most=6)
    origin.record(planned, expected, failed={A: 1, B: 1})
    origin.add(A, lines=1)  # a new head: none is tried at it
    planned, expected = origin.plan(most=4)
    assert {n.split(":")[0] for n in expected} == {C}
    origin.record(planned, expected, failed={C: 1})
    planned, expected = origin.plan(most=4)
    assert {n.split(":")[0] for n in expected} == {A}


def test_a_push_mid_pass_leaves_its_own_lines_for_the_next(origin):
    head = origin.add(A)
    planned, expected = origin.plan()
    origin.add(A, B, lines=2, tag="later")  # main moves while the pass runs
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head
    planned, expected = origin.plan()
    assert lines(expected, A) == [16, 17] and lines(expected, B) == [13, 14]


def test_a_renamed_file_is_compared_with_what_it_was(origin):
    text = (origin.work / A).read_text(encoding="utf-8")
    origin.push({A: None, "crates/rheon-core/src/a/mod.rs": text + "fn z() {}\n"})
    _, expected = origin.plan()
    assert lines(expected, "crates/rheon-core/src/a/mod.rs") == [13] and len(expected) == 1


def test_a_renamed_file_unlike_what_it_was_is_all_new(origin):
    origin.push({A: None, "crates/rheon-core/src/z.rs": origin.body("other", 5)})
    _, expected = origin.plan()
    assert lines(expected, "crates/rheon-core/src/z.rs") == [1, 2, 3, 4, 5]


def test_a_renamed_file_that_was_ahead_starts_again_from_tested(origin):
    """Its advance is under its old path: more is tested, never less."""
    origin.add(A, B)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={B: 1})
    text = (origin.work / A).read_text(encoding="utf-8")
    origin.push({A: None, "crates/rheon-core/src/moved.rs": text})
    planned, expected = origin.plan()
    assert A not in planned["files"]
    assert lines(expected, "crates/rheon-core/src/moved.rs") == [13, 14, 15]


def test_two_files_from_one_that_is_gone_are_both_planned(origin):
    """git calls the second a copy (`C`), with two paths as a rename has."""
    text = (origin.work / A).read_text(encoding="utf-8")
    origin.push({A: None, "crates/rheon-core/src/p.rs": text, "crates/rheon-core/src/q.rs": text})
    origin.add("crates/rheon-core/src/p.rs", "crates/rheon-core/src/q.rs", lines=1)
    planned, expected = origin.plan()
    assert set(planned["files"]) == {"crates/rheon-core/src/p.rs", "crates/rheon-core/src/q.rs"}
    assert 13 in lines(expected, "crates/rheon-core/src/p.rs")
    assert 13 in lines(expected, "crates/rheon-core/src/q.rs")


def test_a_deleted_file_holds_nothing_back(origin):
    origin.add(A, B)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={A: 1})
    head = origin.push({A: None, B: None})
    planned, expected = origin.plan()
    assert planned["files"] == {} and expected == []
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head and origin.ledger() == ledger.EMPTY


def test_lines_put_back_after_a_file_advanced_are_tested(origin):
    """The file is at the head what it was at `refs/mutants/tested`, but its
    own commit is later: the lines put back differ from that one."""
    was = (origin.work / A).read_text(encoding="utf-8")
    origin.push({A: was.replace("a_3()", "a_three()")})
    origin.add(B)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={B: 1})
    origin.push({A: was})
    _, expected = origin.plan()
    assert lines(expected, A) == [4]


def test_a_files_commit_the_head_does_not_descend_from_is_passed_over(origin):
    origin.add(A, B)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={B: 1})
    origin.git("reset", "-q", "--hard", origin.first)
    head = origin.add(A, lines=5, tag="again")  # a force-push drops the commit
    planned, expected = origin.plan()
    assert planned["files"][A]["base"] == origin.first
    assert lines(expected, A) == [13, 14, 15, 16, 17]
    assert origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head


def test_a_files_commit_that_is_gone_is_passed_over(origin):
    origin.add(A)
    held = {"files": {A: "0" * 40}, "attempted": {}}
    assert ledger.base_of(A, held, origin.first, "HEAD") == origin.first


def test_a_files_commit_behind_tested_is_passed_over(origin):
    origin.add(A)
    tested = origin.add(A, lines=1)
    origin.git("push", "-q", "origin", f"{tested}:{ledger.TESTED}")
    held = {"files": {A: origin.first}, "attempted": {}}
    assert ledger.base_of(A, held, tested, "HEAD") == tested


def test_a_missing_or_unreadable_ref_is_an_error_not_a_guess(origin):
    origin.add(A)
    origin.git("push", "-q", "origin", f":{ledger.TESTED}")
    with pytest.raises(ledger.LedgerError, match="has no refs/mutants/tested"):
        ledger.plan("origin", None)
    with pytest.raises(ledger.LedgerError):
        ledger.plan("no-such-remote", None)


def test_two_passes_racing_each_keep_their_own_advances(origin):
    """Both read the refs before either wrote. The second finds them moved,
    adds its files to what the first wrote, and leaves `tested`."""
    head = origin.add(A, B)
    planned, expected = origin.plan()
    origin.record(planned, expected, failed={A: 1})
    assert origin.record(planned, expected, failed={B: 1}) == ([B], False)
    held = origin.ledger()
    assert held["files"] == {A: head, B: head} and held["attempted"] == {}
    assert origin.ref(ledger.TESTED) == origin.first
    planned, expected = origin.plan()
    assert expected == [] and origin.record(planned, expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head


def test_a_race_lost_at_the_push_itself_is_read_again(origin, monkeypatch):
    """The refs move between the read and the push: the lease refuses it."""
    head = origin.add(A, B)
    planned, expected = origin.plan()
    real, moved = ledger._commit, []

    def commit(data: dict, parent: str) -> str:
        new = real(data, parent)
        if not moved:
            moved.append(real({"files": {B: head}, "attempted": {}}, parent))
            origin.git("push", "-q", "origin", f"{moved[0]}:{ledger.LEDGER}")
        return new

    monkeypatch.setattr(ledger, "_commit", commit)
    origin.record(planned, expected)
    assert origin.ref(ledger.TESTED) == origin.first, "nothing of the refused push was written"
    assert origin.ledger()["files"] == {A: head, B: head}


def test_an_older_pass_never_moves_a_ref_back(origin):
    origin.add(A)
    old, old_expected = origin.plan()
    head = origin.add(B)
    planned, expected = origin.plan()
    origin.record(planned, expected)
    assert origin.record(old, old_expected) == ([], False)
    assert origin.ref(ledger.TESTED) == head and origin.ledger() == ledger.EMPTY
    # A file ahead of the older pass's commit keeps its own.
    assert ledger.merged(
        {"files": {A: old["head"]}, "attempted": {}}, {"files": {A: head}, "attempted": {}}, head
    )["files"] == {A: head}


def test_one_named_base_takes_everything_and_records_nothing(origin):
    origin.add(A, B, C)
    planned, expected = origin.plan(most=None, base=origin.first)
    assert len(expected) == 9
    with pytest.raises(ledger.LedgerError, match="records nothing"):
        origin.record(planned, expected)
    with pytest.raises(ledger.LedgerError, match="not a commit"):
        ledger.plan("origin", "0" * 40)


def test_a_listing_outside_the_plan_is_refused(origin):
    origin.add(A)
    planned, _ = ledger.plan("origin", None)
    with pytest.raises(ledger.LedgerError, match="outside the plan"):
        ledger.select(planned, [f"{B}:1:1: replace x with ()"], 10)


def test_the_commands_run_a_pass_from_end_to_end(origin, tmp_path, monkeypatch, capsys):
    """As mutants.yml calls them: the plan's diff, the listing over it in
    colour, the pass's own diff and listing, and the outputs of the record."""
    origin.add(A, B)

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["mutants_ledger.py", *args, "--out", str(origin.out)])
        return ledger.main()

    assert run("plan") == 0
    every = (origin.out / "changed.diff").read_text(encoding="utf-8")
    names = [n for f in (A, B) for n in listing(f, every.split(f"diff --git a/{f}")[1])[:3]]
    listed = tmp_path / "listed.txt"
    listed.write_text("".join(n.replace("fn", "\x1b[33mfn\x1b[0m") + "\n" for n in names), "utf-8")
    assert run("select", "--listing", str(listed), "--most", "3") == 0
    taken = (origin.out / "changed.diff").read_text(encoding="utf-8")
    assert taken == every[: len(taken)] and f"b/{A}" in taken and f"b/{B}" not in taken
    assert (origin.out / "expected.txt").read_text(encoding="utf-8").splitlines() == names[:3]
    verdict = tmp_path / "verdict.json"
    f = {"mutants": 3, "failed": 0, "untested": 0, "done": True}
    verdict.write_text(json.dumps({"files": {A: f}}), encoding="utf-8")
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert run("record", "--verdict", str(verdict), "--run", "7") == 0
    assert outputs.read_text(encoding="utf-8") == "again=true\noutstanding=1\n"
    assert "3 mutants in 1 files" in capsys.readouterr().out
    monkeypatch.setattr(ledger, "TESTED", "refs/mutants/none")
    assert run("plan") == 1


# --- the order a shard's tests start in --------------------------------------

LISTED = (
    "crates/rheon-core/src/glm/cfg.rs:188:25: replace \x1b[33m+\x1b[0m with - in GlmCfg::w\n"
    "crates/rheon-core/src/ordinal.rs:1189:9: replace Ordinal::step_fit with ()\n"
    "crates/rheon-core/src/lib.rs:9:5: replace f -> bool with true\n"
    "\n"
    "crates/rheon-polars/src/bank/run.rs:12:5: replace g with ()\n"
)


def test_git_is_handed_bytes_and_not_a_platforms_line_ends(monkeypatch):
    """On Windows a text pipe wrote the ledger's name as `ledger.json` and a
    CR, and no pass could read it back."""
    handed = []
    run = subprocess.run

    def spy(cmd: list[str], **how: object) -> subprocess.CompletedProcess[bytes]:
        handed.append(how)
        return run(cmd, **how)

    monkeypatch.setattr(ledger.subprocess, "run", spy)
    blob = ledger.git("hash-object", "--stdin", stdin="a\n")
    assert blob == "78981922613b2afb6025042ff6bd878ac1994e85\n"
    assert handed[0]["input"] == b"a\n"
    assert not {"text", "encoding", "universal_newlines"} & handed[0].keys()


def test_a_shards_modules_are_read_from_its_coloured_listing():
    assert order.modules(LISTED) == {"rheon-core": {"glm", "ordinal"}, "rheon-polars": {"bank"}}
    with pytest.raises(ValueError, match="not a mutant"):
        order.modules("error: something else\n")


def test_the_order_is_appended_once_after_the_slow_tests(tmp_path, monkeypatch):
    """nextest takes the first override that matches, so the shard's come
    after the file's own, and `all()` last of all."""
    config = tmp_path / "nextest.toml"
    config.write_text((REPO / ".config/nextest.toml").read_text(encoding="utf-8"), "utf-8")
    before = tomllib.loads(config.read_text(encoding="utf-8"))["profile"]
    listed = tmp_path / "listed.txt"
    listed.write_text(LISTED, encoding="utf-8")
    argv = ["mutants_order.py", str(listed), "--config", str(config)]
    monkeypatch.setattr(sys, "argv", argv)
    assert order.main() == 0
    after = tomllib.loads(config.read_text(encoding="utf-8"))["profile"]
    slow, own, rest = (
        after["mutants"]["overrides"][:2],
        after["mutants"]["overrides"][2],
        after["mutants"]["overrides"][3:],
    )
    assert slow == before["mutants"]["overrides"]
    assert own == {
        "filter": "(binary_id(=rheon-core) & test(/^(glm|ordinal)::/))"
        " | (binary_id(=rheon-polars) & test(/^(bank)::/))",
        "priority": 100,
    }
    assert rest == [{"filter": "all()", "priority": 0}]
    after["mutants"]["overrides"] = slow
    assert after == before, "nothing else of the configuration moves"
    assert order.main() == 1, "a second time would put a module after `all()`"


# --- the tests that caught a shard's mutants, on the unmutated tree ----------


def _shard(tmp_path: Path) -> Path:
    run = tmp_path / "mutants.out"
    (run / "log").mkdir(parents=True)
    found = []
    for i, (summary, status, binary, test) in enumerate(
        [
            ("CaughtMutant", "FAIL", "rheon-core", "glm::tests::x"),
            ("CaughtMutant", "SIGABRT", "rheon-core::golden", "g"),
            ("CaughtMutant", "FAIL", "rheon-polars", "bank::y"),
            ("MissedMutant", "PASS", "rheon-core", "never"),
        ]
    ):
        log = f"\x1b[31m  {status}\x1b[0m [   0.016s] ( 5/60) {binary} {test}\n"
        log += "     SIGTERM [ 173.730s] ( 6/60) rheon-core stopped::by_it\n"
        (run / f"log/{i}.log").write_text(log, encoding="utf-8")
        found.append(
            {"scenario": {"Mutant": {}}, "summary": summary, "log_path": f"log/{i}.log"},
        )
    (run / "outcomes.json").write_text(json.dumps({"outcomes": found}), encoding="utf-8")
    return run


def test_the_clean_check_runs_what_caught_a_mutant_and_keeps_what_passed(tmp_path, monkeypatch):
    run = _shard(tmp_path)
    archives = tmp_path / "baseline"
    archives.mkdir()
    for crate in ("rheon-core", "rheon-polars"):
        (archives / f"{crate}.tar.zst").touch()
    asked = []

    def nextest(cmd: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        asked.append(cmd)
        text = (
            "  PASS [   0.013s] (1/2) rheon-core glm::tests::x\n"
            "  FAIL [   0.013s] (2/2) rheon-core::golden g\n"
            if "rheon-core.tar" in " ".join(cmd)
            else "error: the archive did not open\n"
        )
        return subprocess.CompletedProcess(cmd, 100, text.encode())

    monkeypatch.setattr(clean_check.subprocess, "run", nextest)
    argv = ["mutants_clean_check.py", str(run), "--archives", str(archives)]
    monkeypatch.setattr(sys, "argv", argv)
    assert clean_check.main() == 0
    found = json.loads((run / "clean.json").read_text(encoding="utf-8"))
    assert found["passed"] == [["rheon-core", "glm::tests::x"]]
    assert found["not_shown"] == [["rheon-core::golden", "g"], ["rheon-polars", "bank::y"]]
    assert [c[-1] for c in asked] == [
        "(binary_id(=rheon-core) & test(=glm::tests::x))"
        " | (binary_id(=rheon-core::golden) & test(=g))",
        "(binary_id(=rheon-polars) & test(=bank::y))",
    ]
    assert all("--no-fail-fast" in c and "--run-ignored=all" in c for c in asked)
    (archives / "rheon-polars.tar.zst").unlink()
    assert clean_check.main() == 1
