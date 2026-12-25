"""`scripts/ci_build.py`: one CI job builds the extension and the test
binaries, and each shard restores them. A shard must test the build of its
own commit or fail, so each way the build can be wrong is refused here. The
builds are small stand-ins: a package whose native module is a Python file
cannot be told from the real one by a digest or an import."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

import cargo_build

TIER = "essential"
REPO = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("ci_build", REPO / "scripts" / "ci_build.py")
assert _spec and _spec.loader
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

SHA = "0ab74ae5b1c2d3e4f5061728394a5b6c7d8e9f00"
INFO = "rheon-9.9.9.dist-info"


def _checkout(root: Path) -> Path:
    """A checkout with nothing built, and an environment with nothing in it."""
    (root / "python" / "rheon").mkdir(parents=True)
    (root / "python" / "rheon" / "__init__.py").write_text("", encoding="utf-8")
    (root / "site").mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "rheon"\nrequires-python = ">=3.12"\n', encoding="utf-8"
    )
    return root


def _develop(root: Path, tag: str = "cp312-abi3-macosx_11_0_arm64") -> None:
    """What `maturin develop` leaves."""
    package, info = root / "python" / "rheon", root / "site" / INFO
    (package / "_rheon.abi3.so").write_bytes(b"the extension")
    (package / "_build_flags.py").write_text('BUILD_FEATURE_FLAGS = ""\n', encoding="utf-8")
    info.mkdir()
    (info / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: {tag}\n", encoding="utf-8")
    (info / "METADATA").write_text("Name: rheon\nVersion: 9.9.9\n", encoding="utf-8")
    (info / "direct_url.json").write_text('{"url": "file:///builder"}', encoding="utf-8")
    (info / "RECORD").write_text(
        f"{INFO}/METADATA,sha256=x,1\n{INFO}/RECORD,,\n{INFO}/direct_url.json,sha256=old,9\n"
        "rheon.pth,sha256=old,9\n",
        encoding="utf-8",
    )
    (root / "site" / "rheon.pth").write_text("/builder/python", encoding="utf-8")


@pytest.fixture
def built(tmp_path) -> Path:
    """The folder a builder uploads."""
    root = _checkout(tmp_path / "builder")
    _develop(root)
    out = root / "built"
    (out / "binaries").mkdir(parents=True)
    (out / "binaries" / "rheon").write_bytes(b"the command line")
    cb.pack(root, root / "site", out, commit=SHA, rustc="rustc 1.98.0")
    return out


@pytest.fixture
def shard(tmp_path) -> Path:
    return _checkout(tmp_path / "shard")


def _restore(built: Path, shard: Path, commit: str = SHA) -> dict:
    return cb.restore(built, shard, shard / "site", commit=commit)


def test_a_shard_gets_what_was_built_byte_for_byte(built, shard):
    (built / "binaries" / "rheon").chmod(0o644)  # as an artifact leaves it
    manifest = _restore(built, shard)
    assert manifest["commit"] == SHA
    package = shard / "python" / "rheon"
    assert (package / "_rheon.abi3.so").read_bytes() == b"the extension"
    assert (package / "_build_flags.py").is_file()
    assert (shard / "site" / INFO / "METADATA").is_file()
    if sys.platform != "win32":
        assert (built / "binaries" / "rheon").stat().st_mode & 0o111


def test_the_installed_project_names_the_shards_checkout(built, shard):
    _restore(built, shard)
    pth = shard / "site" / "rheon.pth"
    url = shard / "site" / INFO / "direct_url.json"
    assert pth.read_text(encoding="utf-8") == str(shard / "python")
    assert json.loads(url.read_text(encoding="utf-8")) == {
        "dir_info": {"editable": True},
        "url": shard.as_uri(),
    }
    record = (shard / "site" / INFO / "RECORD").read_text(encoding="utf-8").splitlines()
    assert len(record) == 4 and f"{INFO}/RECORD,," in record
    for name, path in (("rheon.pth", pth), (f"{INFO}/direct_url.json", url)):
        digest = hashlib.sha256(path.read_bytes()).digest()
        said = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        assert f"{name},sha256={said},{path.stat().st_size}" in record


def _missing(built):
    shutil.rmtree(built)


def _no_manifest(built):
    (built / "manifest.json").unlink()


def _changed(built):
    (built / "extension" / "_rheon.abi3.so").write_bytes(b"another build")


def _dropped(built):
    (built / "binaries" / "rheon").unlink()


def _added(built):
    (built / "binaries" / "extra").write_bytes(b"")


def _other_platform(built):
    path = built / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**manifest, "platform": "Plan9 mips"}), encoding="utf-8")


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        (_missing, "the build did not arrive"),
        (_no_manifest, "the build did not arrive"),
        (_changed, r"not the files that were built.*_rheon\.abi3\.so"),
        (_dropped, "not the files that were built.*binaries/rheon"),
        (_added, "not the files that were built.*binaries/extra"),
        (_other_platform, "the build is for Plan9 mips"),
    ],
)
def test_a_build_that_is_not_the_one_made_is_refused(built, shard, spoil, why):
    spoil(built)
    with pytest.raises(cb.Refused, match=why):
        _restore(built, shard)
    # And nothing of it was installed.
    assert not cb.native_modules(shard) and not any((shard / "site").iterdir())


def test_a_build_of_another_commit_is_refused(built, shard):
    with pytest.raises(cb.Refused, match=f"of commit {SHA}, and this is 1{SHA[1:]}"):
        _restore(built, shard, commit="1" + SHA[1:])
    assert not cb.native_modules(shard)


def test_a_checkout_that_holds_a_build_already_is_refused(built, shard):
    """It could be what gets tested."""
    _restore(built, shard)
    with pytest.raises(cb.Refused, match="installed here already"):
        _restore(built, shard)


@pytest.mark.parametrize("tag", ["cp312-cp312-macosx_11_0_arm64", "cp314-abi3-macosx_11_0_arm64"])
def test_only_a_build_for_every_python_is_packed(tmp_path, tag):
    root = _checkout(tmp_path)
    _develop(root, tag)
    (root / "built" / "binaries").mkdir(parents=True)
    (root / "built" / "binaries" / "rheon").write_bytes(b"x")
    with pytest.raises(cb.Refused, match="it serves one Python alone"):
        cb.pack(root, root / "site", root / "built", commit=SHA, rustc="r")


def test_the_real_projects_tag_is_its_floors():
    assert cb.abi3_tag(REPO) == "cp312-abi3-"
    cargo = (REPO / "crates" / "rheon-py" / "Cargo.toml").read_text(encoding="utf-8")
    assert "abi3-py312" in cargo


def test_a_pack_without_a_build_or_a_binary_is_refused(tmp_path):
    root = _checkout(tmp_path)
    out = root / "built"
    (out / "binaries").mkdir(parents=True)

    def pack():
        cb.pack(root, root / "site", out, commit=SHA, rustc="r")

    with pytest.raises(cb.Refused, match="expected one extension module"):
        pack()
    _develop(root)
    with pytest.raises(cb.Refused, match="no test binary"):
        pack()
    (root / "site" / "rheon.pth").unlink()
    with pytest.raises(cb.Refused, match=r"no rheon\.pth"):
        pack()


def test_nothing_pypi_would_take_is_packed(built):
    """The release's upload collects every `.whl` and `.tar.gz` among its
    run's artifacts."""
    names = [p.name for p in built.rglob("*")]
    assert names and not [n for n in names if re.search(r"\.(whl|gz|zip)$", n)]


def test_the_module_an_interpreter_loads_is_the_one_that_is_checked(tmp_path):
    """A stand-in package whose native module is Python: the digest is of the
    file the new interpreter loaded, whatever put it first on its path."""
    package = tmp_path / "rheon"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    native = package / "_rheon.py"
    native.write_text("", encoding="utf-8")
    manifest = {"native": "extension/n", "files": {"extension/n": cb.sha256(native)}}
    env = {"PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    if sys.platform == "win32":
        import os

        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    assert cb.prove(manifest, sys.executable, env).samefile(native)
    native.write_text("another = 1\n", encoding="utf-8")
    with pytest.raises(cb.Refused, match="which is not the build of this commit"):
        cb.prove(manifest, sys.executable, env)
    native.write_text("raise ImportError('broken')\n", encoding="utf-8")
    with pytest.raises(cb.Refused, match="broken"):
        cb.prove(manifest, sys.executable, env)


# --- the test binaries -----------------------------------------------------------------


def test_a_prebuilt_binary_is_taken_and_never_built(tmp_path, tmp_path_factory, monkeypatch):
    def build(*args, **kwargs):
        raise AssertionError("built")

    monkeypatch.setattr(cargo_build, "_build", build)
    monkeypatch.setenv(cargo_build.PREBUILT, str(tmp_path))
    suffix = ".exe" if sys.platform == "win32" else ""
    (tmp_path / f"rheon{suffix}").write_bytes(b"the command line")
    own = cargo_build.built_executable(tmp_path_factory, "rheon-cli", "rheon", example=False)
    assert own.read_bytes() == b"the command line" and own.parent != tmp_path
    # One that did not arrive fails the test: no skip, and no build.
    with pytest.raises(pytest.fail.Exception, match="nothing is built in its place"):
        cargo_build.built_executable(tmp_path_factory, "rheon-cli", "absent", example=False)
    # Unset, or empty as Linux has it, a test builds as before.
    monkeypatch.setenv(cargo_build.PREBUILT, "")
    with pytest.raises(AssertionError, match="built"):
        cargo_build.built_executable(tmp_path_factory, "rheon-cli", "rheon", example=False)


def test_every_test_binary_is_copied_out(tmp_path, monkeypatch, capsys):
    made = tmp_path / "target"
    made.mkdir()

    class Done:
        returncode = 0
        stderr = ""

        def __init__(self, stdout):
            self.stdout = stdout

    def build(package, name, *, example):
        exe = made / name
        exe.write_text(name, encoding="utf-8")
        target = {"kind": ["example" if example else "bin"], "name": name}
        message = {"reason": "compiler-artifact", "executable": str(exe), "target": target}
        return Done(json.dumps(message) + "\n")

    monkeypatch.setattr(cargo_build, "_build", build)
    out = tmp_path / "out" / "binaries"
    assert cargo_build.main(["--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(n for _, n, _ in cargo_build.BINARIES)
    assert cargo_build.main([]) == 0
    Done.returncode = 7
    assert cargo_build.main(["--out", str(out)]) == 7
