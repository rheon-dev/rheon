"""One CI job's build, handed to the jobs that test it.

    python tests/cargo_build.py --out built/binaries
    python scripts/ci_build.py pack built       # in the job that built
    python scripts/ci_build.py restore built    # in each job that tests

ci.yml builds the extension and the binaries the tests run once for each
macOS and Windows image (its ``extension-macos`` and ``extension-windows``
jobs), and the pytest shards of that image take them as an artifact.

``pack`` runs after ``maturin develop --release`` and puts beside
``built/binaries``: the extension module and ``_build_flags.py`` from
``python/rheon``, the installed project's metadata from the environment, and
``manifest.json``, with the commit, the platform, the compiler and the
SHA-256 of every file. It refuses an extension whose wheel tag is not
``abi3`` at the floor of ``requires-python``: that tag is what lets one build
serve every Python.

``restore`` leaves the checkout as ``maturin develop`` leaves it, and builds
nothing. It fails where the manifest is missing, where it names another
commit than the checkout's or another platform, where a file is missing,
added or differs by a byte, and where the checkout already holds an
extension. Then it imports ``rheon`` in a new interpreter, from outside the
checkout, and fails unless the native module that interpreter loaded is the
manifest's, by its SHA-256. An artifact keeps no executable bit, so it is set
again on the binaries.

Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MANIFEST = "manifest.json"
NATIVE = ("_rheon.abi3.so", "_rheon.pyd")
FLAGS = "_build_flags.py"
#: The files of an editable install that name the checkout, which
#: ``restore`` writes for its own.
PTH, URL = "rheon.pth", "direct_url.json"


class Refused(Exception):
    """The build is not what the caller may use; the text says why."""


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def this_platform() -> str:
    return f"{platform.system()} {platform.machine()}"


def files(folder: Path) -> dict[str, str]:
    """Every file under ``folder`` but the manifest, with its SHA-256."""
    return {
        p.relative_to(folder).as_posix(): sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / MANIFEST
    }


def one(found: list[Path], what: str) -> Path:
    if len(found) != 1:
        raise Refused(f"expected one {what}, found {[str(p) for p in found]}")
    return found[0]


def native_modules(root: Path) -> list[Path]:
    package = root / "python" / "rheon"
    return sorted([*package.glob("_rheon*.so"), *package.glob("_rheon*.pyd")])


def abi3_tag(root: Path) -> str:
    """The start of the wheel tag one build for every Python carries."""
    meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return f"cp{meta['requires-python'].removeprefix('>=').replace('.', '')}-abi3-"


def pack(root: Path, site: Path, out: Path, *, commit: str, rustc: str) -> dict[str, Any]:
    """Copy the build into ``out``, which holds ``binaries`` already."""
    native = one(native_modules(root), "extension module in python/rheon")
    if native.name not in NATIVE:
        raise Refused(f"{native.name} is not an abi3 module")
    info = one(sorted(site.glob("rheon-*.dist-info")), "rheon-*.dist-info in the environment")
    tags = [
        line.removeprefix("Tag: ").strip()
        for line in (info / "WHEEL").read_text(encoding="utf-8").splitlines()
        if line.startswith("Tag: ")
    ]
    want = abi3_tag(root)
    if not tags or not all(t.startswith(want) for t in tags):
        raise Refused(f"the build is tagged {tags}, not {want}*: it serves one Python alone")
    if not (site / PTH).is_file():
        raise Refused(f"no {PTH} in {site}: `maturin develop` did not install the build")
    if not any((out / "binaries").glob("*")):
        raise Refused(f"no test binary in {out / 'binaries'}")
    (out / "extension").mkdir()
    shutil.copy2(native, out / "extension" / native.name)
    shutil.copy2(root / "python" / "rheon" / FLAGS, out / "extension" / FLAGS)
    shutil.copytree(info, out / "site" / info.name)
    manifest = {
        "commit": commit,
        "platform": this_platform(),
        "rustc": rustc,
        "native": f"extension/{native.name}",
        "files": files(out),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def check(built: Path, *, commit: str) -> dict[str, Any]:
    """The manifest, if the folder is this commit's build for this platform,
    byte for byte."""
    if not (built / MANIFEST).is_file():
        raise Refused(f"no {MANIFEST} in {built}: the build did not arrive")
    manifest: dict[str, Any] = json.loads((built / MANIFEST).read_text(encoding="utf-8"))
    if manifest["commit"] != commit:
        raise Refused(f"the build is of commit {manifest['commit']}, and this is {commit}")
    if manifest["platform"] != this_platform():
        raise Refused(f"the build is for {manifest['platform']}, and this is {this_platform()}")
    found = files(built)
    if found != manifest["files"]:
        differ = sorted(
            name
            for name in found.keys() | manifest["files"].keys()
            if found.get(name) != manifest["files"].get(name)
        )
        raise Refused(f"these are not the files that were built: {differ}")
    return manifest


def restore(built: Path, root: Path, site: Path, *, commit: str) -> dict[str, Any]:
    """Install the checked build in the checkout and the environment."""
    manifest = check(built, commit=commit)
    there = [*native_modules(root), *site.glob("rheon-*.dist-info"), *site.glob(PTH)]
    if there:
        raise Refused(f"a build is installed here already: {[str(p) for p in there]}")
    package = root / "python" / "rheon"
    for path in sorted((built / "extension").iterdir()):
        shutil.copy2(path, package / path.name)
    source = one(sorted((built / "site").iterdir()), "metadata folder in the build")
    info = site / source.name
    shutil.copytree(source, info)
    # The three files that name the checkout, as `maturin develop` writes
    # them here: the path entry, the origin, and the record of both.
    (site / PTH).write_text(str(root / "python"), encoding="utf-8")
    (info / URL).write_text(
        json.dumps({"dir_info": {"editable": True}, "url": root.as_uri()}), encoding="utf-8"
    )
    record = info / "RECORD"
    ours = {PTH: site / PTH, f"{info.name}/{URL}": info / URL}
    lines = [
        line
        for line in record.read_text(encoding="utf-8").splitlines()
        if line.split(",")[0] not in ours
    ]
    for name, path in ours.items():
        digest = base64.urlsafe_b64encode(bytes.fromhex(sha256(path))).rstrip(b"=").decode()
        lines.append(f"{name},sha256={digest},{path.stat().st_size}")
    record.write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
    for path in (built / "binaries").iterdir():
        path.chmod(0o755)
    return manifest


#: What the new interpreter runs: the file its native module came from.
LOADED = "import sys, rheon._rheon; print(sys.modules['rheon._rheon'].__file__)"


def prove(manifest: dict[str, Any], python: str, env: dict[str, str] | None = None) -> Path:
    """Import the package in a new interpreter, away from the checkout, and
    hold the native module it loaded to the manifest's."""
    with tempfile.TemporaryDirectory() as away:
        res = subprocess.run(
            [python, "-c", LOADED],
            cwd=away,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    if res.returncode != 0:
        raise Refused(f"`import rheon` failed on the restored build:\n{res.stderr}")
    loaded = Path(res.stdout.strip())
    if sha256(loaded) != manifest["files"][manifest["native"]]:
        raise Refused(f"`import rheon` loaded {loaded}, which is not the build of this commit")
    return loaded


def _said(*command: str) -> str:
    return subprocess.run(
        command, cwd=REPO, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hand one job's build to the jobs that test it.")
    ap.add_argument("do", choices=["pack", "restore"])
    ap.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    site = Path(sysconfig.get_path("purelib"))
    commit = _said("git", "rev-parse", "HEAD")
    try:
        if args.do == "pack":
            manifest = pack(REPO, site, args.folder, commit=commit, rustc=_said("rustc", "-V"))
        else:
            manifest = restore(args.folder, REPO, site, commit=commit)
        loaded = prove(manifest, sys.executable, dict(os.environ))
    except Refused as why:
        print(f"::error::{why}")
        return 1
    print(f"{args.do}: commit {commit}, {manifest['rustc']}, {len(manifest['files'])} files")
    print(f"python {platform.python_version()} loads {loaded}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
