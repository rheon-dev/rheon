"""Settings a spec writes only when given."""

from __future__ import annotations

from typing import Any


def put_given(spec: dict[str, Any], **given: Any) -> None:
    """Write each setting that is not ``None`` into ``spec``, in order: the
    Rust spec writes these only when given, so a spec without them is the
    dict it always was."""
    for key, value in given.items():
        if value is not None:
            spec[key] = value
