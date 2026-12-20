"""Streaming and online statistical models in Rust.

This top-level package exposes the interfaces that require no Polars
installation: model spec builders (:mod:`rheon.spec`), offline Gram solvers
(:mod:`rheon.gram`), correlation-matrix tools (:mod:`rheon.corr`), the
library's exceptions and warnings, and build/schema version queries. For the
Polars interface — :class:`~rheon.polars.ModelBank`, the ``lf.rheon`` and
``df.rheon`` frame namespaces, streaming transforms, window operators, and
evaluation tools — import :mod:`rheon.polars`, which re-exports every name
defined here.
"""

# ruff: noqa: E402  (the imports below follow the CPU check on purpose)
# First, before anything loads the compiled module: a CPU that lacks a feature
# the wheel was built for gets a warning here, where the alternative is an
# illegal instruction with no Python frame to say why (rheon._cpu_check).
from rheon import _cpu_check

_cpu_check.run()

# An environment variable set by its name from before the rename is read, and
# warns once here (rheon._env).
from rheon import _env

_env.warn_old_names()

from rheon import corr, gram, spec
from rheon._errors import (
    ColumnNotFoundError,
    OutputColumnNotFoundError,
    RefusedValueError,
    WrongTypeError,
)
from rheon._rheon import (
    ArrowStruct,
    native_version,
    schema_version,
)
from rheon._spec import BracketTarget, FormulaTarget, Target, target
from rheon._threads import thread_pool_size
from rheon._warnings import (
    ReadinessWarning,
    RheonDeprecationWarning,
    RheonWarning,
    UnstableWarning,
)

__version__ = "2.2.0"

__all__ = [
    "ArrowStruct",
    "BracketTarget",
    "ColumnNotFoundError",
    "FormulaTarget",
    "OutputColumnNotFoundError",
    "RheonDeprecationWarning",
    "RheonWarning",
    "ReadinessWarning",
    "RefusedValueError",
    "Target",
    "UnstableWarning",
    "WrongTypeError",
    "__version__",
    "corr",
    "gram",
    "native_version",
    "schema_version",
    "spec",
    "target",
    "thread_pool_size",
]
