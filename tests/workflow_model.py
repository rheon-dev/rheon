"""A workflow file as GitHub runs it for one event: which jobs run, on which
runner and under which name. For the tests that hold the workflows' shape.

It reads the expressions the workflows use and no more: ``==``, ``!=``,
``!``, ``&&``, ``||``, parentheses, contexts, ``fromJSON``, ``format``,
``startsWith``, ``cancelled()`` and ``always()``. A context nobody gave
raises, so a new one is a decision here and never a quiet false.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from typing import Any, NamedTuple

import yaml

TOKEN = re.compile(
    r"""\s*(?:(?P<text>'(?:[^']|'')*')
          |(?P<op>==|!=|&&|\|\||!|\(|\)|,)
          |(?P<number>\d+(?:\.\d+)?)
          |(?P<name>[A-Za-z_][\w-]*(?:\.[\w-]+)*))""",
    re.X,
)
OPERATORS = {"&&": " and ", "||": " or ", "!": " not "}
WORDS = {"true": "True", "false": "False", "null": "None"}
FUNCTIONS = ("fromJSON", "format", "startsWith", "cancelled", "always", "toJSON")


def evaluate(expression: Any, context: Mapping[str, Any]) -> Any:
    """The value of an expression, with or without its ``${{ }}``."""
    text = str(expression).strip()
    text = text.removeprefix("${{").removesuffix("}}").strip()
    out, at = [], 0
    while at < len(text):
        m = TOKEN.match(text, at)
        assert m, f"cannot read {text[at:]!r}"
        at = m.end()
        if m["text"]:
            out.append(repr(m["text"][1:-1].replace("''", "'")))
        elif m["op"]:
            out.append(OPERATORS.get(m["op"], m["op"]))
        elif m["number"]:
            out.append(m["number"])
        elif m["name"] in FUNCTIONS or m["name"] in WORDS:
            out.append(WORDS.get(m["name"], m["name"]))
        else:
            out.append(f"context[{m['name']!r}]")
    names = {
        "context": context,
        "fromJSON": json.loads,
        "toJSON": json.dumps,
        "format": lambda form, *args: form.format(*args),
        "startsWith": lambda a, b: str(a).lower().startswith(b.lower()),
        "cancelled": lambda: context["cancelled"],
        "always": lambda: True,
    }
    # `!` binds tighter than `==` there and looser here; the workflows only
    # negate a call or a bare context, where the two agree.
    return eval("".join(out).strip(), {"__builtins__": {}}, names)  # noqa: S307


def render(text: str, context: Mapping[str, Any]) -> str:
    """A name with each ``${{ }}`` in it filled in."""
    return re.sub(r"\$\{\{(.*?)\}\}", lambda m: str(evaluate(m[1], context)), text)


class Job(NamedTuple):
    key: str
    name: str
    runs_on: str
    matrix: dict[str, Any]


def combinations(matrix: Mapping[str, Any], context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The product of the axes less ``exclude``, then each ``include`` entry:
    added to the combinations it contradicts on no axis, or a job of its own."""
    axes = {
        k: evaluate(v, context) if isinstance(v, str) else v
        for k, v in matrix.items()
        if k not in ("include", "exclude")
    }
    jobs = [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]
    if not axes:
        jobs = []
    jobs = [
        j
        for j in jobs
        if not any(all(j[k] == v for k, v in e.items()) for e in matrix.get("exclude", []))
    ]
    own = []
    for entry in matrix.get("include", []):
        fits = [j for j in jobs if all(j[k] == v for k, v in entry.items() if k in axes)]
        for job in fits:
            job.update(entry)
        if not fits:
            own.append(dict(entry))
    return jobs + own


def jobs(
    workflow: Mapping[str, Any],
    event: str,
    private: bool | None = False,
    release: str = "false",
    ended: Mapping[str, str] | None = None,
    given: Mapping[str, Any] | None = None,
) -> list[Job]:
    """Every job an event runs on `main`, as if each one that ran passed, but
    for those ``ended`` names, by key, as ``failure`` or ``cancelled``.
    ``release`` is what the `release-push` job says of the push, which is
    nothing where it did not pass. ``given`` adds contexts: inputs, outputs."""
    ended = ended or {}
    base = {
        "cancelled": False,
        "github.event_name": event,
        "github.event.repository.private": private,
        "github.ref": "refs/heads/main",
        "needs.release-push.outputs.release": "" if "release-push" in ended else release,
        **(given or {}),
    }
    specs = workflow["jobs"]
    result: dict[str, str] = {}
    out: list[Job] = []

    def ancestors(key: str) -> set[str]:
        needs = specs[key].get("needs", [])
        needs = {needs} if isinstance(needs, str) else set(needs)
        return needs.union(*(ancestors(n) for n in needs))

    def settle(key: str) -> str:
        if key in result:
            return result[key]
        spec = specs[key]
        needs = spec.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        context = {**base, **{f"needs.{n}.result": settle(n) for n in needs}}
        condition = str(spec.get("if", "true"))
        runs = bool(evaluate(condition, context))
        # With no status function GitHub adds `success()`, which asks it of
        # every job before this one and not only of those it names.
        if not re.search(r"\b(cancelled|always|failure)\(\)", condition):
            runs = runs and all(result[n] == "success" for n in ancestors(key))
        result[key] = ended.get(key, "success") if runs else "skipped"
        if runs:
            matrix = spec.get("strategy", {}).get("matrix")
            for combo in combinations(matrix, base) if matrix else [{}]:
                own = {**base, **{f"matrix.{k}": v for k, v in combo.items()}}
                name = render(spec.get("name", key), own)
                out.append(Job(key, name, render(spec["runs-on"], own), combo))
        return result[key]

    for key in specs:
        settle(key)
    return out


def load(path: Any) -> dict[str, Any]:
    """A workflow file, its ``on`` key as written: YAML reads it as true."""
    doc: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))
    return doc
