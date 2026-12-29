"""Turn this checkout into the source of ``rheon-compat``, in place, or an ARM
wheel of ``rheon`` into ``rheon-compat``'s.

Usage: python3 scripts/compat_package.py [--root DIR]
       python3 scripts/compat_package.py --wheel WHEEL --out DIR

``rheon`` and ``rheon-compat`` are two PyPI projects built
from one source tree and one version. They are imported as ``rheon``
alike; they differ in the CPU they need. The x86-64 wheels of
``rheon`` are built for CPUs with AVX2 and FMA, and
``rheon-compat`` is built for every x86-64 CPU, with the same
instructions the package had before the split. It ships for the ARM
platforms too, where it is the same build, so that
``pip install rheon-compat`` works wherever ``pip install
rheon`` does, as Polars' own ``polars-runtime-compat`` does.

The release workflow runs this on a runner's checkout before it builds the
compat wheels and sdist: it renames the project in ``pyproject.toml`` (the
one place maturin reads the distribution's name from), says in the
description what the package is, and puts a notice at the head of the README
that PyPI shows as the project page. Nothing is committed. The module name,
the crate and everything else stay: only the distribution is renamed.
The script refuses a tree it already changed, so a job cannot run it twice.

An ARM wheel is the same build under both names, so the release compiles it
once and makes the second from the first (``--wheel``). What differs between
the two is what the rename changes and nothing else: the file's name, the name
of its ``.dist-info`` folder, ``Name``, ``Summary`` and the notice in
``METADATA``, and the lines of ``RECORD`` those reach. Every other member,
the compiled extension among them, is copied as it is. An x86-64 wheel is
refused: ``rheon``'s needs AVX2 and FMA, and the compat package is for the
CPUs without them.

Standard library only, so it runs before any environment is built.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

NAME = "rheon"
COMPAT_NAME = "rheon-compat"

#: What PyPI shows beside the project's name.
COMPAT_DESCRIPTION = (
    "Streaming online models with a Rust core, the build for x86-64 CPUs "
    "without AVX2, with the same import name as rheon. Highly optimized, bounded "
    "memory over unlimited data, deep integration with Polars, rolling/decaying "
    "models over real data with complexities like breaks between days."
)

#: The notice at the head of the compat package's PyPI page. After the README's title.
NOTICE = f"""> **This is `{COMPAT_NAME}`, the compatibility build of
> [`{NAME}`](https://pypi.org/project/{NAME}/).** It is the same source and the
> same version, built for every x86-64 CPU, including those from before about
> 2013 without AVX2 and FMA, and some virtual machines. It is imported as
> `rheon`, like `{NAME}`, so install one or the other: run
> `pip uninstall {NAME}` before `pip install {COMPAT_NAME}`. The Polars
> integration is its extra, `pip install {COMPAT_NAME}[polars]`, as it is
> `{NAME}`'s. Where your CPU has AVX2 and FMA, `{NAME}` is the better choice:
> several models run faster on it.

"""

_NAME_LINE = re.compile(r'^name = "rheon"$', re.M)
_DESCRIPTION_LINE = re.compile(r'^description = "[^"\n]*"$', re.M)


def rename_pyproject(text: str) -> str:
    """``pyproject.toml`` with its project named ``rheon-compat``."""
    if len(_NAME_LINE.findall(text)) != 1:
        raise ValueError(
            'pyproject.toml has no single `name = "rheon"` line: '
            "it is already renamed, or its project table moved"
        )
    if len(_DESCRIPTION_LINE.findall(text)) != 1:
        raise ValueError("pyproject.toml has no single one-line `description = ...`")
    text = _NAME_LINE.sub(f'name = "{COMPAT_NAME}"', text)
    return _DESCRIPTION_LINE.sub(f'description = "{COMPAT_DESCRIPTION}"', text)


def prepend_notice(readme: str) -> str:
    """The README with the notice after its title, the first ``# `` line."""
    lines = readme.split("\n")
    at = next((i for i, line in enumerate(lines) if line.startswith("# ")), None)
    if at is None:
        raise ValueError("README.md has no `# ` title")
    after = "\n".join(lines[at + 1 :]).lstrip("\n")
    return "\n".join(lines[: at + 1]) + f"\n\n{NOTICE}{after}"


#: The platforms whose wheel is one build under both names.
_ARM = re.compile(r"(macosx_\d+_\d+_arm64|(many|musl)linux[0-9a-z_.]*_aarch64)")


def rename_metadata(text: str) -> str:
    """A wheel's ``METADATA`` as the renamed tree's build writes it."""
    head, blank, body = text.partition("\n\n")
    for field, old, new in (
        ("Name", re.escape(NAME), COMPAT_NAME),
        ("Summary", ".+", COMPAT_DESCRIPTION),
    ):
        head, n = re.subn(
            rf"^{field}: {old}$", lambda _, f=field, v=new: f"{f}: {v}", head, flags=re.M
        )
        if n != 1:
            raise ValueError(f"METADATA has no single `{field}:` line of {NAME}'s")
    return head + blank + prepend_notice(body)


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def rename_wheel(wheel: Path, out: Path) -> Path:
    """``rheon``'s ARM ``wheel`` as ``rheon-compat``'s, written to ``out``."""
    name, version, *tags = wheel.name.removesuffix(".whl").split("-")
    if name != NAME or len(tags) != 3:
        raise ValueError(f"{wheel.name} is no wheel of {NAME}")
    if not _ARM.fullmatch(tags[2]):
        raise ValueError(f"{wheel.name} is not an ARM wheel, so {COMPAT_NAME}'s is another build")
    new_name = COMPAT_NAME.replace("-", "_")
    old, new = (f"{n}-{version}.dist-info/" for n in (NAME, new_name))
    with zipfile.ZipFile(wheel) as z:
        members = [(info, z.read(info)) for info in z.infolist()]
    held = {info.filename: data for info, data in members}
    # A folder of bundled libraries would carry the project's name, and the
    # extension the path to it; neither is this script's to change.
    if strange := [p for p in held if not p.startswith((f"{NAME}/", old))]:
        raise ValueError(f"{wheel.name} holds more than the package: {strange[0]}")
    if members[-1][0].filename != f"{old}RECORD":
        raise ValueError(f"{wheel.name} does not end with its RECORD")
    listed = {
        path: digest
        for path, digest, _ in csv.reader(io.StringIO(held[f"{old}RECORD"].decode("utf-8")))
    }
    if len(held) != len(members) or listed != {
        path: "" if path == f"{old}RECORD" else _digest(data) for path, data in held.items()
    }:
        raise ValueError(f"{wheel.name} does not hold what its RECORD lists")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "-".join((new_name, version, *tags))
    path = path.with_name(path.name + ".whl")
    record = []
    with zipfile.ZipFile(path, "x") as z:
        for info, data in members:
            to = copy.copy(info)
            if info.filename.startswith(old):
                to.filename = new + info.filename.removeprefix(old)
            if info.filename == f"{old}METADATA":
                data = rename_metadata(data.decode("utf-8")).encode("utf-8")
            if info.filename == f"{old}RECORD":
                data = "".join((*record, f"{to.filename},,\n")).encode("utf-8")
            record.append(f"{to.filename},{_digest(data)},{len(data)}\n")
            z.writestr(to, data, compresslevel=9)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO, help="the checkout (default: this one)")
    ap.add_argument("--wheel", type=Path, help="an ARM wheel to rename instead of a checkout")
    ap.add_argument("--out", type=Path, help="the folder the renamed wheel is written to")
    args = ap.parse_args(argv)
    if (args.wheel is None) != (args.out is None):
        ap.error("--wheel and --out go together")
    if args.wheel is not None:
        try:
            print(rename_wheel(args.wheel, args.out))
        except ValueError as e:
            print(f"::error::{e}")
            return 1
        return 0
    pyproject = args.root / "pyproject.toml"
    readme = args.root / "README.md"
    try:
        new_pyproject = rename_pyproject(pyproject.read_text(encoding="utf-8"))
        new_readme = prepend_notice(readme.read_text(encoding="utf-8"))
    except ValueError as e:
        print(f"::error::{e}")
        return 1
    pyproject.write_text(new_pyproject, encoding="utf-8")
    readme.write_text(new_readme, encoding="utf-8")
    print(f"{args.root}: the project is now {COMPAT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
