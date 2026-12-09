"""The Rust program's bank (the ``rheon-bank`` crate) against this package's.

A Rust program reads the specs this package's builders write as JSON, and
the state files ``ModelBank.save`` writes, and writes state files
``ModelBank.load`` reads. The honest test of that is the two programs
themselves: the crate's example ``rheon_bank_driver`` is a Rust program
that runs a bank through the crate's plain columns, from a request this
test writes, and reports each call's output and the state it ended with.
Nothing of the Python extension is in it, and nothing of the crate is in
the extension, so each side reads only the other's bytes.

- The specs, written by ``json.dumps`` of the builders' dicts (a
  ``half_life`` of infinity as the bare ``Infinity`` Python writes), make a
  bank in Rust whose fresh state is this package's byte for byte, with the
  same output fields.
- A state saved here loads in Rust; the Rust program scores, learns,
  learns without predicting and learns again; every output is this
  package's to the bit, its state is this package's byte for byte, and,
  loaded back here, it goes on exactly as the bank that never left.
- The transforms (``with_windows``, ``fourier``, ``calendar_fourier``) run
  in Rust give this package's columns to the bit, a bank fed them this
  package's state, and a window run saved to go on this package's state.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import shutil
import struct
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from data import synthetic
from rheon import polars as rp

TIER = "essential"

REPO = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def _build_lock(path: Path) -> Iterator[None]:
    """An exclusive lock across pytest's worker processes, where the
    platform has ``flock``: one worker's build must not replace the file
    another is copying."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@pytest.fixture(scope="session")
def driver(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example ``rheon_bank_driver``, built once a session, its path read
    from cargo's own artifact message and the file copied for this process."""
    cmd = [
        "cargo",
        "build",
        "-q",
        "-p",
        "rheon-bank",
        "--example",
        "rheon_bank_driver",
        "--message-format=json-render-diagnostics",
    ]
    with _build_lock(REPO / "target" / ".rheon-bank-driver-build.lock"):
        try:
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), check=False
            )
        except FileNotFoundError:
            pytest.fail("cargo is not on PATH; `source scripts/env.sh` first")
        assert res.returncode == 0, res.stderr
        exes = [
            msg["executable"]
            for line in res.stdout.splitlines()
            if line.startswith("{")
            and (msg := json.loads(line)).get("reason") == "compiler-artifact"
            and msg.get("executable")
            and msg["target"]["name"] == "rheon_bank_driver"
        ]
        assert len(exes) == 1, f"expected one example artifact, got {exes}:\n{res.stdout}"
        own = tmp_path_factory.mktemp("rheon-bank-driver") / Path(exes[0]).name
        shutil.copy2(exes[0], own)
    return own


def _bits(v: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", v))[0])


def _encode(s: pl.Series) -> list[Any]:
    """A series as the driver writes a field: a number as its 64 bits, an
    integer or an instant as its integer, a word as its text, a list as a
    list, a missing value as ``None``."""
    d = s.dtype
    if d in (pl.Float64, pl.Float32):
        return [None if v is None else _bits(v) for v in s.cast(pl.Float64).to_list()]
    if isinstance(d, pl.List):
        return [None if v is None else _encode(v) for v in s]
    if isinstance(d, (pl.Enum, pl.Categorical)) or d == pl.String:
        return s.cast(pl.String).to_list()
    if d == pl.Boolean:
        return s.to_list()
    return s.to_physical().to_list()


def _column(s: pl.Series) -> dict[str, Any]:
    """A column of the request."""
    d = s.dtype
    out: dict[str, Any] = {"name": s.name}
    if d == pl.Float64:
        out |= {"type": "f64", "values": _encode(s)}
    elif d == pl.Int64:
        out |= {"type": "i64", "values": s.to_list()}
    elif d == pl.Int32:
        out |= {"type": "i32", "values": s.to_list()}
    elif d == pl.Boolean:
        out |= {"type": "bool", "values": s.to_list()}
    elif d == pl.String:
        out |= {"type": "str", "values": s.to_list()}
    elif isinstance(d, pl.Datetime):
        out |= {
            "type": "datetime",
            "values": s.to_physical().to_list(),
            "unit": d.time_unit,
            "tz": d.time_zone,
        }
    else:
        raise TypeError(f"no request type for {d}")
    return out


def _outputs(frame: pl.DataFrame, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """This package's output, as the driver reports it."""
    out = []
    for s in specs:
        st = frame.get_column(s["name"])
        fields = [{"name": f.name, "values": _encode(f)} for f in st.struct.unnest().iter_columns()]
        out.append({"spec": s["name"], "fields": fields})
    return out


def _run(driver: Path, tmp_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    req = tmp_path / "request.json"
    request = {"out": str(tmp_path / "out.json"), **request}
    req.write_text(json.dumps(request), encoding="utf-8")
    res = subprocess.run(
        [str(driver), str(req)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert res.returncode == 0, res.stderr
    return json.loads(Path(request["out"]).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _specs() -> list[dict[str, Any]]:
    """Specs of several kinds, settings and clocks, from the builders."""
    return [
        rp.spec.ewridge(
            "ridge",
            targets=["y0"],
            features=["x0", "x1", "x2"],
            clock="ts",
            half_life="5m",
            gap_cap="1h",
            group="group",
            embargo="30s",
            weight="w",
            min_weight=3.0,
            emit_sigma=True,
            conformal=0.9,
            emit_clocks=True,
        ),
        rp.spec.rls("rls", targets=["y0"], features=["x0", "x1"], group="group", half_life=100.0),
        rp.spec.ew_class(
            "cls",
            label="lab",
            features=["x0"],
            classes=["up", "down"],
            half_life=80.0,
            precision_prior=1.0,
        ),
        rp.spec.kalman(
            "kal",
            targets=["y0"],
            features=["x0"],
            clock="k",
            gap_cap=500,
            coef_half_life=100.0,
            half_life=200.0,
            emit_clocks=True,
        ),
        rp.spec.ewridge("pinned", targets=["y0"], features=["x1"], half_life=float("inf")),
    ]


def _stream(seed: int) -> pl.DataFrame:
    """A seeded stream of four groups interleaved in clock order, with a
    zoned ``Datetime`` clock, an ``Int32`` clock, a class label, nulls, and
    a ``NaN`` in every 37th ``x2``."""
    df, _ = synthetic(seed=seed, n_groups=4, n_rows=300)
    df = df.sort("t", maintain_order=True).with_row_index("i")
    return df.select(
        "group",
        pl.from_epoch((pl.col("t") * 1e6).cast(pl.Int64), time_unit="us")
        .dt.replace_time_zone("UTC")
        .alias("ts"),
        (pl.col("t") * 10).cast(pl.Int32).alias("k"),
        "w",
        "x0",
        "x1",
        pl.when(pl.col("i") % 37 == 5).then(float("nan")).otherwise(pl.col("x2")).alias("x2"),
        "y0",
        pl.when(pl.col("y0") > 0).then(pl.lit("up")).otherwise(pl.lit("down")).alias("lab"),
    )


def test_the_builders_json_makes_the_same_bank_in_rust(driver: Path, tmp_path: Path) -> None:
    specs = _specs()
    text = json.dumps(specs)
    assert "Infinity" in text, "Python writes an infinite half_life as the bare word"
    report = _run(driver, tmp_path, {"specs": text, "out_state": str(tmp_path / "fresh.bin")})
    bank = rp.ModelBank(specs)
    assert (tmp_path / "fresh.bin").read_bytes() == bank.save_bytes()
    assert report["output_fields"] == bank.output_fields


@pytest.mark.parametrize("form", ["list", "tuple", "one"])
def test_to_json_is_what_rust_reads(driver: Path, tmp_path: Path, form: str) -> None:
    """``rheon.spec.to_json`` writes one spec as an object and a list or a
    tuple as an array, an infinity as ``"inf"``: valid JSON, read by the
    Rust program to the same bank and output fields as this package's."""
    specs = _specs()
    given: Any = {"list": specs, "tuple": tuple(specs), "one": specs[-1]}[form]
    text = rp.spec.to_json(given)
    parsed = json.loads(text)  # strict JSON: no bare Infinity
    assert isinstance(parsed, dict if form == "one" else list)
    assert "Infinity" not in text and '"half_life": "inf"' in text
    bank = rp.ModelBank(specs if form != "one" else [specs[-1]])
    report = _run(driver, tmp_path, {"specs": text, "out_state": str(tmp_path / "fresh.bin")})
    assert (tmp_path / "fresh.bin").read_bytes() == bank.save_bytes()
    assert report["output_fields"] == bank.output_fields


def test_to_json_refuses_what_has_no_json_form() -> None:
    spec = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=10.0)
    with pytest.raises(ValueError, match="half_life"):
        rp.spec.to_json({**spec, "half_life": float("nan")})
    with pytest.raises(TypeError, match="set"):
        rp.spec.to_json({**spec, "features": {"x"}})


@pytest.mark.parametrize("threads", [None, 1])
def test_a_saved_state_goes_on_in_rust_and_comes_back(
    driver: Path, tmp_path: Path, threads: int | None
) -> None:
    specs = _specs()
    df = _stream(seed=11)
    n = df.height
    first, a, b, c, rest = (
        df.slice(0, n // 3),
        df.slice(n // 3, 7),
        df.slice(n // 3 + 7, 150),
        df.slice(n // 3 + 157, 200),
        df.slice(n // 3 + 357),
    )
    here = rp.ModelBank(specs)
    here.fit_predict(first)
    saved = tmp_path / "saved.bin"
    here.save(saved)

    def cols(frame: pl.DataFrame) -> list[dict[str, Any]]:
        return [_column(s) for s in frame.iter_columns()]

    scored = a.drop("y0", "lab")
    steps = [
        {"call": "predict", "columns": cols(scored)},
        {"call": "fit_predict", "columns": cols(a)},
        {"call": "fit", "columns": cols(b)},
        {"call": "fit_predict", "columns": cols(c)},
    ]
    went_on = tmp_path / "went_on.bin"
    request: dict[str, Any] = {"state": str(saved), "steps": steps, "out_state": str(went_on)}
    if threads is not None:
        request["threads"] = threads
    report = _run(driver, tmp_path, request)

    want = [
        _outputs(here.predict(scored), specs),
        _outputs(here.fit_predict(a), specs),
        [],
    ]
    here.fit(b)
    want.append(_outputs(here.fit_predict(c), specs))
    pred = report["steps"][3][0]["fields"][0]
    assert pred["name"] == "pred_y0"
    assert sum(v is not None for v in pred["values"]) > 100, "a call's predictions are compared"
    for i, (got, w) in enumerate(zip(report["steps"], want, strict=True)):
        assert got == w, f"call {i} ({steps[i]['call']})"
    assert report["rows_fed"] == here.rows_fed
    assert went_on.read_bytes() == here.save_bytes(), "the state Rust saved is this package's"

    back = rp.ModelBank.load(went_on)
    got = back.fit_predict(rest)
    want_rest = here.fit_predict(rest)
    assert _outputs(got, specs) == _outputs(want_rest, specs)
    assert back.save_bytes() == here.save_bytes()
    # The stream is not degenerate: most rows past the start are predicted.
    pred = want_rest.get_column("ridge").struct.field("pred_y0")
    assert pred.is_not_null().sum() > rest.height // 2


#: The window formulas of the transforms' test: a mean looking back, one
#: looking ahead, a daily profile, and the deviation from the mean across
#: the groups at each stamp.
def _window_formulas() -> dict[str, pl.Expr]:
    return {
        "m": rp.ops.ewm_mean("x", half_life="10m"),
        "fwd": rp.ops.ewm_mean("x", half_life="5m", window_size="20m", reverse=True),
        "prof": rp.ops.ewm_profile("x", period="1d", half_life="7d", harmonics=2),
        "dev": pl.col("x") - rp.ops.cross_mean("x"),
    }


#: The Fourier terms, as the driver's request names them and as this
#: package writes them.
_OPS: list[dict[str, Any]] = [
    {"op": "fourier", "clock": "t", "duration": "1d", "harmonics": 2},
    {"op": "fourier", "clock": "k", "units": 24, "harmonics": 1, "origin": 5, "prefix": "kk"},
    {"op": "calendar_fourier", "clock": "t", "every": "1w", "harmonics": 1},
    {"op": "calendar_fourier", "clock": "t", "every": "1mo", "harmonics": 2},
]


def _py_ops() -> list[pl.Expr]:
    return [
        *rp.ops.fourier("t", period="1d", harmonics=2),
        *rp.ops.fourier("k", period=24, harmonics=1, origin=5, prefix="kk"),
        *rp.ops.calendar_fourier("t", every="1w", harmonics=1),
        *rp.ops.calendar_fourier("t", every="1mo", harmonics=2),
    ]


def _window_stream(n: int, seed: int) -> pl.DataFrame:
    """Four groups on a New York clock in microseconds across the night the
    clocks went forward and the end of a month, one to four groups a stamp,
    an hourly integer clock, a daily season in ``x`` and nulls in it."""
    rng = random.Random(seed)
    t = 1_709_150_400_000_000  # 2024-02-28 20:00 UTC
    ts: list[int] = []
    g: list[str] = []
    x: list[float | None] = []
    while len(ts) < n:
        t += rng.choice([60, 300, 900, 1800]) * 1_000_000
        for s in ["a", "b", "c", "d"][: rng.randint(1, 4)]:
            hour = t // 3_600_000_000
            ts.append(t)
            g.append(s)
            v = math.sin(hour * math.tau / 24) + 0.3 * (rng.random() - 0.5)
            x.append(None if len(x) % 41 == 17 else v)
    ts, g, x = ts[:n], g[:n], x[:n]
    return pl.DataFrame(
        {
            "t": pl.Series(ts, dtype=pl.Int64)
            .cast(pl.Datetime("us"))
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York"),
            "k": [v // 3_600_000_000 for v in ts],
            "g": g,
            "x": pl.Series(x, dtype=pl.Float64),
        }
    )


@pytest.mark.parametrize("end", ["finish", "settle"])
def test_the_transforms_in_rust_give_this_package_s_columns_bank_and_state(
    driver: Path, tmp_path: Path, end: str
) -> None:
    """``with_windows`` and the Fourier terms run by the Rust program on a
    stream fed in batches give this package's columns to the bit, and a
    bank fed them holds this package's state byte for byte; at the end of
    a run saved to go on, the window run's state too."""
    df = _window_stream(1500, seed=4)
    formulas = _window_formulas()
    clock = {"clock": "t", "group": "g", "gap_cap": "1h"}
    config = {"formulas": rp.stream._formulas("with_windows", (), formulas), **clock}
    spec = rp.spec.ewridge(
        "ridge",
        targets=["fwd"],
        features=["m", "prof", "dev", "t_sin1_1d", "t_cos1_1d", "kk_cos1_24"],
        clock="t",
        group="g",
        half_life="1d",
        gap_cap="2h",
        min_weight=3.0,
    )

    py_state = tmp_path / "py_windows.bin"
    if end == "settle":
        out = rp.stream.with_windows(df.lazy(), save_state=py_state, **clock, **formulas).collect()
    else:
        out = rp.stream.with_windows(df, **clock, **formulas)
    fed = out.with_columns(_py_ops())

    sizes = [1, 37, 200, 5, 400, 64]
    steps: list[dict[str, Any]] = []
    lo = 0
    while lo < df.height:
        part = df.slice(lo, sizes[len(steps) % len(sizes)])
        steps.append({"call": "fit_predict", "columns": [_column(s) for s in part.iter_columns()]})
        lo += part.height
    steps.append({"call": "fit_predict", "windows_end": end})
    rust_state = tmp_path / "rust_windows.bin"
    report = _run(
        driver,
        tmp_path,
        {
            "specs": json.dumps([spec]),
            "windows": json.dumps(config),
            "ops": _OPS,
            "steps": steps,
            "windows_state": str(rust_state),
            "out_state": str(tmp_path / "rust_bank.bin"),
        },
    )

    bank = rp.ModelBank([spec])
    at = 0
    for got_fed, got_out in zip(report["fed"], report["steps"], strict=True):
        h = len(got_fed[0]["values"])
        want_fed = fed.slice(at, h)
        assert got_fed == [{"name": s.name, "values": _encode(s)} for s in want_fed.iter_columns()]
        want = [] if h == 0 else _outputs(bank.fit_predict(want_fed), [spec])
        assert got_out == want, f"rows {at}..{at + h}"
        at += h
    assert at == fed.height
    assert (tmp_path / "rust_bank.bin").read_bytes() == bank.save_bytes()
    if end == "settle":
        assert rust_state.read_bytes() == py_state.read_bytes()
    # Not degenerate: every term and window computed, most rows predicted.
    for name in ["m", "fwd", "prof", "dev", "t_sin1_1d", "kk_cos1_24", "t_cal_sin2_1mo"]:
        assert fed.get_column(name).is_not_null().sum() > fed.height // 2, name
    predicted = sum(
        v is not None
        for step in report["steps"]
        for out in step
        for f in out["fields"]
        if f["name"] == "pred_fwd"
        for v in f["values"]
    )
    assert predicted > fed.height // 2, predicted
