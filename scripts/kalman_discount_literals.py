"""Print the reference covariances that
`crates/rheon-core/src/kalman/discount/eigen_tests/reference.rs` holds `kalman`'s
discount step to, under unequal half-lives.

Each is one step from its definition (`tests/reference_kalman_discount.py`) in
mpmath. The covariances before the gap are those a filter holds after 600 rows
of correlated features at these half-lives, to four digits, and a few made to
stand at an edge.

    uv run --no-sync python scripts/kalman_discount_literals.py \
        > crates/rheon-core/src/kalman/discount/eigen_tests/reference.rs
"""

from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))

import reference_kalman_discount as reference  # noqa: E402

INF = math.inf

#: What the case is, half-lives, the covariance's upper triangle, each slot's
#: `phi` (read where its half-life is infinite), the cap, the gaps.
CASES: list[tuple[str, list[float], list[float], list[float], float, list[float]]] = [
    (
        "an hour and a day on a minute clock: a night, 2 days, 56 hours, a weekend, 12 weeks",
        [60.0, 1440.0],
        [0.0158, -0.0029, 0.0025],
        [1.0, 1.0],
        1.0,
        [1050.0, 2880.0, 3360.0, 3930.0, 120960.0],
    ),
    (
        "five minutes and a day: 4 hours, a night, a weekend",
        [5.0, 1440.0],
        [0.1552, -0.0019, 0.002],
        [1.0, 1.0],
        1.0,
        [250.0, 1050.0, 3930.0],
    ),
    (
        "half an hour and a session",
        [30.0, 390.0],
        [0.0295, -0.0037, 0.0033],
        [1.0, 1.0],
        1.0,
        [1050.0, 1800.0, 3930.0],
    ),
    (
        "one twice the other",
        [100.0, 200.0],
        [0.0115, -0.005, 0.0064],
        [1.0, 1.0],
        1.0,
        [9000.0, 11000.0, 60000.0, 100000.0],
    ),
    (
        "two fast and one slow",
        [100.0, 130.0, 4000.0],
        [0.01308, -0.00587, -0.002321, 0.00912, -5.36e-5, 0.002322],
        [1.0, 1.0, 1.0],
        1.0,
        [9000.0, 12000.0, 15000.0, 30000.0],
    ),
    (
        "the same with the slow one first",
        [4000.0, 130.0, 100.0],
        [0.0031, -0.0025, -0.002, 0.0085, -0.0005, 0.0084],
        [1.0, 1.0, 1.0],
        1.0,
        [5000.0, 10500.0, 30000.0, 100000.0],
    ),
    (
        "four slots, two of one half-life: a night, a weekend",
        [5.0, 1440.0, 1440.0, 390.0],
        [0.1426, -0.0025, 0.0004, -0.0038, 0.0027, -0.0008, -0.0007, 0.0023, -0.0006, 0.0031],
        [1.0, 1.0, 1.0, 1.0],
        1.0,
        [500.0, 1050.0, 3930.0],
    ),
    (
        "a slot that never forgets beside an hour and a day",
        [60.0, INF, 1440.0],
        [0.0158, -0.0029, -0.001, 0.0045, -0.0008, 0.0025],
        [1.0, 0.75, 1.0],
        1.0,
        [30.0, 1050.0, 3930.0, 120960.0],
    ),
    (
        "two that never forget, the first and the last",
        [INF, 5.0, 1440.0, INF],
        [0.0031, -0.0025, 0.0004, -0.0008, 0.1426, -0.0025, -0.0038, 0.0027, -0.0007, 0.0023],
        [0.5, 1.0, 1.0, 1.0],
        1.0,
        [1050.0, 3930.0],
    ),
    (
        "a variance past the cap before the gap",
        [60.0, 1440.0],
        [3.0, 1.5, 2.0],
        [1.0, 1.0],
        1.0,
        [10.0, 1050.0, 3930.0],
    ),
    (
        "features correlated to 1 - 1e-6",
        [60.0, 1440.0],
        [1e-2, 9.99999e-3, 1e-2],
        [1.0, 1.0],
        1.0,
        [1050.0, 3930.0],
    ),
    (
        "variances of 1e-150, the gap past every factor's range",
        [1.0, 2.0],
        [1e-150, 0.0, 1e-150],
        [1.0, 1.0],
        4.0,
        [900.0, 1000.0, 3000.0],
    ),
    (
        "variances of 1e-150 with a covariance between them",
        [1.0, 7.0],
        [1e-150, 5e-151, 1e-150],
        [1.0, 1.0],
        4.0,
        [600.0, 1100.0, 3000.0, 4000.0],
    ),
]


def full(upper: list[float], k: int) -> list[list[float]]:
    p = [[0.0] * k for _ in range(k)]
    at = iter(upper)
    for i in range(k):
        for j in range(i, k):
            p[i][j] = p[j][i] = next(at)
    return p


def number(x: float) -> str:
    if math.isinf(x):
        return "f64::INFINITY"
    s = repr(x)
    return s if "." in s or "e" in s else s + ".0"


def listed(xs: list[float]) -> str:
    return "&[" + ", ".join(number(x) for x in xs) + "]"


def main() -> None:
    print("//! One discount step under unequal half-lives, from its definition in mpmath.")
    print("//! Written by `scripts/kalman_discount_literals.py`: do not edit.")
    print()
    print("use super::rates::Reference;")
    print()
    print("#[rustfmt::skip]")
    print("#[allow(clippy::excessive_precision, clippy::unreadable_literal)]")
    print("pub(super) const REFERENCE: &[Reference] = &[")
    for what, h, upper, phi, cap, gaps in CASES:
        k = len(h)
        p = full(upper, k)
        for d in gaps:
            t = reference.step(p, h, phi, d, cap)
            print("    Reference {")
            print(f'        what: "{what}",')
            print(f"        half: {listed(h)},")
            print(f"        phi: {listed(phi)},")
            print(f"        upper: {listed(upper)},")
            print(f"        gap: {number(d)},")
            print(f"        cap: {number(cap)},")
            print(f"        want: {listed([t[i][j] for i in range(k) for j in range(i, k)])},")
            print("    },")
    print("];")


if __name__ == "__main__":
    main()
