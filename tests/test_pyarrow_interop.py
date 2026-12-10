"""pyarrow, the reference Arrow implementation, reading a bank and feeding one.

The README, ``ModelBank.fit_predict_arrow``'s docstring and docs/ARROW-SOURCES.md
say pyarrow reads a bank's Arrow output, and that a pyarrow reader streams into
a bank. Until 2026-09-24 nothing checked either, because pyarrow was not
installed. It is now, with the dev group, for these tests alone. The package
still depends on polars alone, and tests/conftest.py makes pyarrow unimportable
everywhere else in the suite, so each test here runs its pyarrow half in a
fresh interpreter, which that block does not reach. Each such run starts by
reporting the pyarrow it imported, so none of these can pass without it.

The inputs are tests/test_arrow_capsule.py's: two groups, nulls in a feature
and in the target, and the Enum and nested-list fields a spec emits.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import polars as pl
import pytest

from polars_version import needs_polars

TIER = "essential"

TESTS = Path(__file__).resolve().parent

#: A pyarrow reader reaches a query through `pl.scan_arrow_c_stream`.
NEEDS_SCAN_ARROW = needs_polars("1.43.0", "pl.scan_arrow_c_stream, which py-polars added in 1.43.0")

#: What every child imports. `same` compares every field that is not reported
#: on a chunk's cadence: `coef` and `support_coef` appear on each group's last
#: row in each chunk, by design, so a chunked run matches them only there.
PRELUDE = f"""
import json, sys, warnings
sys.path.insert(0, {str(TESTS)!r})
import polars as pl
import pyarrow as pa
from rheon import polars as po
from test_arrow_capsule import SPEC, frame

df = frame(200)
want = po.ModelBank([SPEC]).fit_predict(df)["m"].struct.unnest()
result = {{"pyarrow": pa.__version__}}

def fresh():
    return po.ModelBank([SPEC]).fit_predict_arrow(df)[0]

def same(got, cadence_too=True):
    cols = [c for c in want.columns if cadence_too or c not in ("coef", "support_coef")]
    return list(got.columns) == list(want.columns) and all(
        got[c].equals(want[c], null_equal=True) for c in cols
    )
"""


def _child(body: str) -> dict:
    """Run `body` after PRELUDE in a fresh interpreter; it fills `result`."""
    code = PRELUDE + textwrap.dedent(body) + "\nprint(json.dumps(result))\n"
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=TESTS.parent,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["pyarrow"], "the child ran without pyarrow"
    return out


def test_this_session_runs_without_pyarrow() -> None:
    """The block in tests/conftest.py is in force here, while the children
    of the tests below find pyarrow installed. Both halves are what make
    the rest of the suite a test of the package as its users install it."""
    with pytest.raises(ModuleNotFoundError):
        import pyarrow  # noqa: F401
    with pytest.raises(ModuleNotFoundError):
        importlib.util.find_spec("pyarrow")
    assert "pyarrow" not in sys.modules
    # And polars read it as absent when it probed, which is the fact the
    # rest of the suite rests on.
    with pytest.raises((ModuleNotFoundError, ImportError)):
        pl.DataFrame({"a": [1]}).to_arrow()


def test_pyarrow_takes_the_output_through_each_entry_point() -> None:
    """Measured on pyarrow 25.0.1: each of these takes an ``ArrowStruct`` as
    it is, and the values are ``fit_predict``'s, the ``withheld_reason`` Enum
    and the nested ``coef`` list included. Read back into polars, the dtypes
    are the same too."""
    got = _child(
        """
        entry = {
            "pa.array": pa.array,
            "pa.chunked_array": pa.chunked_array,
            "pa.record_batch": pa.record_batch,
            "pa.table": pa.table,
        }
        for label, read in entry.items():
            obj = read(fresh())
            back = (
                pl.Series(obj).struct.unnest()
                if isinstance(obj, (pa.Array, pa.ChunkedArray))
                else pl.DataFrame(obj)
            )
            result[label] = [same(back), back.dtypes == want.dtypes]
        """
    )
    for label in ("pa.array", "pa.chunked_array", "pa.record_batch", "pa.table"):
        values, dtypes = got[label]
        assert values, f"{label}: the values pyarrow read are not the bank's"
        assert dtypes, f"{label}: the dtypes changed on the way through pyarrow"


def test_a_struct_pyarrow_has_read_is_spent() -> None:
    """Exporting hands the buffers to pyarrow, so a second read refuses
    rather than give them out twice."""
    got = _child(
        """
        out = fresh()
        pa.array(out)
        try:
            pa.array(out)
            result["second"] = "read twice"
        except ValueError as e:
            result["second"] = str(e)
        result["names"] = [f.name for f in pa.array(fresh()).type]
        """
    )
    assert "already been exported" in got["second"], got["second"]
    assert got["names"][:2] == ["pred_y", "resid_y"] and "coef" in got["names"], got["names"]


@NEEDS_SCAN_ARROW
def test_a_pyarrow_reader_streams_into_a_bank() -> None:
    """A ``RecordBatchReader`` through ``pl.scan_arrow_c_stream``, batches of
    37 rows, into both streaming paths: the numbers are the whole frame's."""
    got = _child(
        """
        table = df.to_arrow()

        def reader():
            return pa.RecordBatchReader.from_batches(
                table.schema, table.to_batches(max_chunksize=37)
            )

        lazy = pl.scan_arrow_c_stream(reader()).rheon.fit_predict([SPEC]).collect()
        result["lf.rheon.fit_predict"] = same(lazy["m"].struct.unnest(), cadence_too=False)
        chunks = po.ModelBank([SPEC]).fit_predict_batches(
            pl.scan_arrow_c_stream(reader()), chunk_size=23
        )
        batched = pl.concat(list(chunks))
        result["fit_predict_batches"] = same(batched["m"].struct.unnest(), cadence_too=False)
        """
    )
    assert got["lf.rheon.fit_predict"], "the query path over a pyarrow reader moved a number"
    assert got["fit_predict_batches"], "the batch path over a pyarrow reader moved a number"


@NEEDS_SCAN_ARROW
def test_a_reused_pyarrow_reader_plan_warns() -> None:
    """A reader is single-use, like any Arrow C stream: a second fit over the
    same plan sees no rows, and ``ConsumedSourceWarning`` says so, as its
    message promises for a pyarrow reader."""
    got = _child(
        """
        table = df.to_arrow()
        reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())
        lf = pl.scan_arrow_c_stream(reader)
        bank = po.ModelBank([SPEC])
        with warnings.catch_warnings(record=True) as first:
            warnings.simplefilter("always")
            bank.fit(lf)
        with warnings.catch_warnings(record=True) as second:
            warnings.simplefilter("always")
            bank.fit(lf)
        result["first"] = [w.category.__name__ for w in first]
        result["second"] = [w.category.__name__ for w in second]
        """
    )
    assert "ConsumedSourceWarning" not in got["first"], got["first"]
    assert "ConsumedSourceWarning" in got["second"], got["second"]


def test_coef_crosses_as_a_list() -> None:
    """``coef`` is a ``List(Float64)``, which Arrow carries as a list of
    doubles with 64-bit offsets: pyarrow reads it so, with the same numbers
    and the same nulls, a null row and a null inside one apart, and polars
    reads the pyarrow array back as the ``List`` it was. The matrix recipe
    the docs show, ``.list.to_array(k)`` on the rows that carry it, gives
    ``(n, k)``."""
    out = _child(
        """
        arr = pa.array(fresh())
        coef = arr.type.field("coef").type
        result["list"] = pa.types.is_large_list(coef)
        result["inner"] = str(coef.value_type)
        back = pl.Series(arr).struct.unnest()
        result["dtype"] = str(back["coef"].dtype)
        result["same"] = back["coef"].equals(want["coef"], null_equal=True)
        result["numpy"] = list(back["coef"].drop_nulls().list.to_array(3).to_numpy().shape)
        """
    )
    assert out["list"] and out["inner"] == "double", out
    assert out["dtype"] == "List(Float64)" and out["same"], out
    assert out["numpy"][1] == 3, out


def test_withheld_reason_crosses_as_polars_exports_a_categorical() -> None:
    """``withheld_reason`` is a dictionary of names, and it leaves as polars'
    own export of a categorical column does (``Series.to_arrow()``):
    ``large_string`` names over ``uint32`` keys, which pyarrow casts to plain
    strings with the reasons ``fit_predict`` gives. Over ``string_view``
    names, the bank's working form, pyarrow 25.0.1 had no kernel for the
    cast (no ``array_take`` of a view array by ``uint32`` keys), and
    ClickHouse 24.8 refused the type. No field of the output is a view."""
    out = _child(
        """
        arr = pa.array(fresh())
        reason = arr.type.field("withheld_reason").type
        own = pl.Series(["a"], dtype=pl.Categorical).to_arrow().type
        result["types"] = [str(reason.value_type), str(reason.index_type)]
        result["polars"] = [str(own.value_type), str(own.index_type)]
        result["cast"] = arr.field("withheld_reason").cast(pa.string()).to_pylist()
        result["want"] = want["withheld_reason"].cast(pl.String).to_list()
        result["views"] = [f.name for f in arr.type if "view" in str(f.type)]
        """
    )
    assert out["types"] == out["polars"] == ["large_string", "uint32"], out
    assert out["cast"] == out["want"], out
    assert any(r is not None for r in out["want"]), "no row is withheld with a reason"
    assert out["views"] == [], out


def test_pyarrow_validates_the_output_in_full() -> None:
    """`pa.array` imports a capsule without validating it; `validate(full=True)`
    walks every offset, dictionary index and null count (review 2026-09-25)."""
    out = _child(
        """
        arr = pa.array(fresh())
        arr.validate(full=True)
        result["rows"] = len(arr)
        """
    )
    assert out["rows"] == 200


def test_an_empty_frame_and_a_frame_below_min_periods_cross() -> None:
    """Zero rows, and a frame whose every prediction is withheld: both cross
    and validate in full, the second as an all-null field."""
    out = _child(
        """
        empty = pa.array(po.ModelBank([SPEC]).fit_predict_arrow(df.clear())[0])
        empty.validate(full=True)
        small = pa.array(po.ModelBank([SPEC]).fit_predict_arrow(frame(4))[0])
        small.validate(full=True)
        pred = small.field(0)
        result["empty"] = len(empty)
        result["small"] = [len(small), pred.null_count, small.type[0].name]
        """
    )
    assert out["empty"] == 0
    rows, nulls, name = out["small"]
    assert rows == 4 and nulls == 4, (rows, nulls, name)


def test_two_specs_are_two_outputs_read_in_either_order() -> None:
    """Each spec's struct is its own export: reading one spends nothing of
    the other, in either order."""
    out = _child(
        """
        second = dict(SPEC, name="m2")
        outs = po.ModelBank([SPEC, second]).fit_predict_arrow(df)
        t1 = pa.table(outs[1])
        t0 = pa.table(outs[0])
        result["rows"] = [t0.num_rows, t1.num_rows]
        result["equal"] = t0.equals(t1)
        """
    )
    assert out["rows"] == [200, 200]
    assert out["equal"], "the same spec under two names gives the same output"


@pytest.mark.pins
def test_a_requested_schema_is_taken_when_it_fits_and_never_silently_cast() -> None:
    """`pa.array(obj, type=)` passes a requested schema, which the export
    ignores, as the protocol allows; pyarrow is then to cast what it got.
    The struct's own type fits. Any other type raises on pyarrow 25.0.1 --
    inside pyarrow, at `array.pxi:321`, where its cast path reads `arr.cast`
    off a cython function; a two-line producer over a plain `pa.array` fails
    the same way, so the bug is pyarrow's, and this pins that a differing
    request never comes back as a silently wrong array (review 2026-09-25)."""
    out = _child(
        """
        own = pa.array(fresh()).type
        result["own"] = len(pa.array(fresh(), type=own))
        narrow = pa.struct(
            [pa.field(f.name, pa.float32() if f.type == pa.float64() else f.type) for f in own]
        )
        for key, want in (("narrow", narrow), ("int", pa.int64())):
            try:
                got = pa.array(fresh(), type=want)
                result[key] = ["taken", str(got.type)]
            except Exception as e:  # noqa: BLE001 -- the kind is what is measured
                result[key] = ["raised", type(e).__name__]
        """
    )
    assert out["own"] == 200
    assert out["narrow"][0] == "raised", out
    assert out["int"][0] == "raised", out


def test_rheon_cli_stdio_ipc_stream_interop_with_pyarrow(rheon_cli: Path, tmp_path: Path) -> None:
    """pyarrow writing a multi-batch Arrow IPC stream to `rheon --input -` and
    reading `rheon --output -`: bit-identical to `ModelBank`, identical saved
    state bytes, and zero `string_view`/`binary_view` columns in the schema."""
    cfg = tmp_path / "job.toml"
    state = tmp_path / "cli.state"
    cfg.write_text(
        "input = '-'\n"
        "output = '-'\n"
        "input_format = 'ipc_stream'\n"
        "output_format = 'ipc_stream'\n"
        "output_layout = 'flat'\n\n"
        "[[specs]]\n"
        "name = 'm'\n"
        "targets = ['y']\n"
        "features = ['x0', 'x1']\n"
        "group = 'g'\n"
        "clock = 't'\n"
        "half_life = 40.0\n"
        "gap_cap = 10.0\n"
        "min_weight = 5.0\n"
        "max_rows_between_coefs = 10\n"
        "[specs.model]\n"
        "type = 'ewridge'\n",
        encoding="utf-8",
    )
    out = _child(
        f"""
        import io, subprocess
        import pyarrow.ipc as pa_ipc

        spec = po.spec.ewridge(
            "m", targets=["y"], features=["x0", "x1"], group="g", clock="t",
            half_life=40.0, gap_cap=10.0, min_weight=5.0, max_rows_between_coefs=10,
        )
        bank = po.ModelBank([spec])
        expected = bank.fit_predict(df)["m"].struct.unnest()
        expected_state = bank.save_bytes()

        tbl = df.to_arrow()
        buf = io.BytesIO()
        with pa_ipc.new_stream(buf, tbl.schema) as writer:
            for start in range(0, tbl.num_rows, 53):
                writer.write_table(tbl.slice(start, 53))

        proc = subprocess.run(
            [
                {str(rheon_cli)!r},
                "--config", {str(cfg)!r},
                "--save-state", {str(state)!r},
                "--quiet",
            ],
            input=buf.getvalue(),
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        assert proc.stderr == b"", proc.stderr

        reader = pa_ipc.open_stream(io.BytesIO(proc.stdout))
        def has_view(dt):
            if pa.types.is_string_view(dt) or pa.types.is_binary_view(dt):
                return True
            if pa.types.is_dictionary(dt):
                return has_view(dt.value_type)
            if (
                pa.types.is_list(dt)
                or pa.types.is_large_list(dt)
                or pa.types.is_fixed_size_list(dt)
            ):
                return has_view(dt.value_type)
            if pa.types.is_struct(dt):
                return any(has_view(dt.field(i).type) for i in range(dt.num_fields))
            return False

        view_fields = [f.name for f in reader.schema if has_view(f.type)]
        out_tbl = reader.read_all()
        out_tbl.validate(full=True)
        got = pl.from_arrow(out_tbl)
        assert isinstance(got, pl.DataFrame)

        wr_type = str(reader.schema.field("m.withheld_reason").type)
        wr_cast = out_tbl["m.withheld_reason"].cast(pa.string())
        wr_ok = pl.Series(wr_cast).equals(
            expected["withheld_reason"].cast(pl.String), null_equal=True
        )
        floats_ok = all(
            got[f"m.{{c}}"].equals(expected[c], null_equal=True)
            for c in ("pred_y", "resid_y", "weight_sum", "settled_frac", "coef", "support_coef")
        )
        state_ok = open({str(state)!r}, "rb").read() == expected_state

        result["rows"] = out_tbl.num_rows
        result["view_fields"] = view_fields
        result["wr_type"] = wr_type
        result["wr_ok"] = wr_ok
        result["floats_ok"] = floats_ok
        result["state_ok"] = state_ok
        """
    )
    assert out["rows"] == 200
    assert out["view_fields"] == []
    assert out["wr_type"] == "large_string"
    assert out["wr_ok"] and out["floats_ok"] and out["state_ok"], out
