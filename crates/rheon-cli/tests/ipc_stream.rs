//! Arrow IPC streaming over standard input and standard output (`--input -`,
//! `--output -`, `--input-format ipc_stream`, `--output-format ipc_stream`).
//!
//! Holds the piped `rheon` binary to bit-for-bit identity against the Parquet
//! oracle across grouped banks, `withheld_reason` enums, `coef` lists,
//! temporal clocks, save/load/predict, empty and multi-batch streams,
//! ClickHouse-compatible non-`Utf8View` schemas, stderr diversion, and
//! cross-platform error refusals.

use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use polars::prelude::*;
use rheon_polars::polars_arrow::datatypes::{ArrowDataType, ArrowSchema, IntegerType};
use rheon_polars::polars_arrow::io::ipc::read::{StreamReader, StreamState, read_stream_metadata};
use rheon_polars::polars_arrow::io::ipc::write::{Compression, StreamWriter, WriteOptions};

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rheon-cli-ipc-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn cli() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rheon"));
    for var in ["RHEON_TIMING", "RHEON_WARN_UNSTABLE"] {
        cmd.env_remove(var);
    }
    cmd
}

fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Deterministic grouped stream with nulls in `x0` and `y` (triggering
/// `withheld_reason` and skipped rows) and a `Datetime(ns, UTC)` clock.
fn make_stream(n: usize, start_ns: i64) -> DataFrame {
    let mut s = 20261209u64 ^ (start_ns as u64);
    let mut lcg = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut sym = Vec::with_capacity(n);
    let mut t = Vec::with_capacity(n);
    let mut ts_ns = Vec::with_capacity(n);
    let mut x0 = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut t_cur = 0.0f64;
    let mut ns_cur = start_ns;
    for i in 0..n {
        let g = i % 4;
        sym.push(format!("G{g:02}"));
        let dt = 0.5 + lcg().abs();
        t_cur += dt;
        ns_cur += (dt * 1_000_000_000.0) as i64;
        t.push(t_cur);
        ts_ns.push(ns_cur);
        let a = lcg();
        let b = lcg();
        x0.push(if i % 47 == 13 { None } else { Some(a) });
        x1.push(b);
        let target = if g % 2 == 0 {
            1.7 * a - 0.8 * b
        } else {
            -0.9 * a + 1.2 * b
        } + 0.02 * lcg();
        y.push(if i % 31 == 7 { None } else { Some(target) });
    }
    let ts_col = Series::new("ts".into(), ts_ns)
        .cast(&DataType::Datetime(
            TimeUnit::Nanoseconds,
            Some(TimeZone::UTC),
        ))
        .unwrap();
    df!(
        "sym" => sym,
        "t" => t,
        "ts" => ts_col,
        "x0" => x0,
        "x1" => x1,
        "y" => y,
    )
    .unwrap()
}

/// Encode `batches` as an Arrow IPC stream with the given options. When
/// `emit_eos` is false, omits the trailing `0xFFFFFFFF 0x00000000` marker
/// (permitted by the Arrow IPC streaming format).
fn encode_ipc_stream(
    schema_df: &DataFrame,
    batches: &[DataFrame],
    compression: Option<Compression>,
    emit_eos: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    let arrow_schema = schema_df.schema().to_arrow(CompatLevel::oldest());
    let mut writer = StreamWriter::new(&mut out, WriteOptions { compression });
    writer.start(&arrow_schema, None).unwrap();
    for b in batches {
        let mut b = b.clone();
        b.align_chunks_par();
        for chunk in b.iter_chunks(CompatLevel::oldest(), true) {
            writer.write(&chunk, None).unwrap();
        }
    }
    if emit_eos {
        writer.finish().unwrap();
    }
    out
}

/// Decode an Arrow IPC stream byte buffer into `(raw_arrow_schema, df, n_batches)`.
fn decode_ipc_stream(bytes: &[u8]) -> (ArrowSchema, DataFrame, usize) {
    let mut cursor = Cursor::new(bytes);
    let meta = read_stream_metadata(&mut cursor).expect("valid Arrow IPC stream metadata");
    let raw_schema = meta.schema.clone();
    let pl_schema = Schema::from_arrow_schema(&meta.schema);
    let reader = StreamReader::new(cursor, meta, None);
    let mut acc: Option<DataFrame> = None;
    let mut n_batches = 0usize;
    for state in reader {
        match state.expect("valid Arrow IPC record batch") {
            StreamState::Some(rb) => {
                n_batches += 1;
                let df = DataFrame::from(rb);
                acc = Some(match acc {
                    Some(mut prev) => {
                        prev.vstack_mut(&df).unwrap();
                        prev
                    }
                    None => df,
                });
            }
            StreamState::Waiting => break,
        }
    }
    let df = acc.unwrap_or_else(|| DataFrame::empty_with_schema(&pl_schema));
    (raw_schema, df, n_batches)
}

/// Spawn `rheon`, feed `stdin_bytes` on a writer thread (so large streams
/// never deadlock on OS pipe capacity), and return `(exit_code, stdout, stderr)`.
fn run_piped(args: &[&str], stdin_bytes: &[u8]) -> (Option<i32>, Vec<u8>, String) {
    let mut child = cli()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let payload = stdin_bytes.to_vec();
    let feeder = std::thread::spawn(move || {
        let _ = stdin.write_all(&payload);
        drop(stdin);
    });
    let output = child.wait_with_output().unwrap();
    feeder.join().unwrap();
    (
        output.status.code(),
        output.stdout,
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Assert exact IEEE-754 bit identity on every column of `got` vs `want`
/// (including NaN bits, nulls, lists of floats, structs, strings, enums, and
/// datetimes).
fn assert_frames_bit_identical(got: &DataFrame, want: &DataFrame, label: &str) {
    assert_eq!(got.height(), want.height(), "{label}: row count");
    assert_eq!(
        got.get_column_names(),
        want.get_column_names(),
        "{label}: column names"
    );
    for (g, w) in got.columns().iter().zip(want.columns().iter()) {
        assert_series_bit_identical(
            g.as_materialized_series(),
            w.as_materialized_series(),
            &format!("{label}.{}", g.name()),
        );
    }
}

fn assert_series_bit_identical(got: &Series, want: &Series, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    // IPC and IPC stream normalize dynamic `Categorical` columns (such as
    // `withheld_reason`) to `String` (`LargeUtf8`) so multi-batch streams do
    // not depend on when a category first appears. Compare their string values
    // and nulls exactly.
    if matches!(got.dtype(), DataType::String)
        && matches!(want.dtype(), DataType::Categorical(..) | DataType::Enum(..))
    {
        let want_str = want.cast(&DataType::String).unwrap();
        assert!(
            got.equals_missing(&want_str),
            "{label}: string values differ ({got:?} vs {want_str:?})"
        );
        return;
    }
    match (got.dtype(), want.dtype()) {
        (DataType::Struct(_), DataType::Struct(_)) => {
            let gs = got.struct_().unwrap().fields_as_series();
            let ws = want.struct_().unwrap().fields_as_series();
            assert_eq!(gs.len(), ws.len(), "{label}: struct field count");
            for (gf, wf) in gs.iter().zip(ws.iter()) {
                assert_eq!(gf.name(), wf.name(), "{label}: struct field name");
                assert_series_bit_identical(gf, wf, &format!("{label}.{}", gf.name()));
            }
            return;
        }
        _ => assert_eq!(got.dtype(), want.dtype(), "{label}: dtype"),
    }
    match got.dtype() {
        DataType::Float64 => {
            let g: Vec<Option<u64>> = got
                .f64()
                .unwrap()
                .iter()
                .map(|v| v.map(f64::to_bits))
                .collect();
            let w: Vec<Option<u64>> = want
                .f64()
                .unwrap()
                .iter()
                .map(|v| v.map(f64::to_bits))
                .collect();
            assert_eq!(g, w, "{label}: f64 bits differ");
        }
        DataType::List(inner) if matches!(inner.as_ref(), DataType::Float64) => {
            let g_ca = got.list().unwrap();
            let w_ca = want.list().unwrap();
            for i in 0..got.len() {
                let gv = g_ca.get_as_series(i);
                let wv = w_ca.get_as_series(i);
                match (gv, wv) {
                    (None, None) => {}
                    (Some(ga), Some(wa)) => {
                        assert_series_bit_identical(&ga, &wa, &format!("{label}[{i}]"));
                    }
                    (ga, wa) => panic!("{label}[{i}]: null mismatch: {ga:?} vs {wa:?}"),
                }
            }
        }
        _ => {
            assert!(
                got.equals_missing(want),
                "{label}: values differ ({got:?} vs {want:?})"
            );
        }
    }
}

/// Recursively verify that an Arrow schema contains ZERO `Utf8View` and ZERO
/// `BinaryView` types anywhere (top-level, structs, dictionaries, lists, maps).
fn assert_no_view_types(dtype: &ArrowDataType, path: &str) {
    match dtype {
        ArrowDataType::Utf8View => panic!("{path} uses Utf8View (unsupported by ClickHouse 24.8)"),
        ArrowDataType::BinaryView => {
            panic!("{path} uses BinaryView (unsupported by ClickHouse 24.8)")
        }
        ArrowDataType::Dictionary(_, values, _) => {
            assert_no_view_types(values, &format!("{path}.<dict_values>"));
        }
        ArrowDataType::List(inner)
        | ArrowDataType::LargeList(inner)
        | ArrowDataType::FixedSizeList(inner, _)
        | ArrowDataType::Map(inner, _) => {
            assert_no_view_types(inner.dtype(), &format!("{path}.<item>"));
        }
        ArrowDataType::Struct(fields) => {
            for f in fields {
                assert_no_view_types(f.dtype(), &format!("{path}.{}", f.name));
            }
        }
        ArrowDataType::Extension(ext) => {
            assert_no_view_types(&ext.inner, &format!("{path}.<ext>"));
        }
        _ => {}
    }
}

fn write_parquet(path: &Path, df: &DataFrame) {
    let mut df = df.clone();
    ParquetWriter::new(std::fs::File::create(path).unwrap())
        .finish(&mut df)
        .unwrap();
}

fn read_parquet(path: &Path) -> DataFrame {
    ParquetReader::new(std::fs::File::open(path).unwrap())
        .finish()
        .unwrap()
}

/// Oracle parity across plain ungrouped, grouped + `withheld_reason` + `coef`
/// lists + temporal `Datetime(ns, UTC)` clock, both `struct` and `flat`
/// output layouts, multi-batch uneven input, LZ4/ZSTD compressed input, and
/// streams without a trailing EOS marker.
#[test]
fn stdio_ipc_stream_is_bit_identical_to_parquet_oracle() {
    let dir = fresh_dir("oracle");
    let df = make_stream(480, 1_704_153_600_000_000_000);
    let pq_in = dir.join("in.parquet");
    write_parquet(&pq_in, &df);

    let cfg_path = dir.join("job.toml");
    std::fs::write(
        &cfg_path,
        format!(
            "input = '{}'\noutput = '{}'\n\
             [[specs]]\nname = 'plain'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
             clock = 't'\nhalf_life = 40.0\ngap_cap = 10.0\nmin_weight = 5.0\n\
             coef_every = 20.0\n[specs.model]\ntype = 'ewridge'\nstandardize = true\n\
             [[specs]]\nname = 'grouped'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
             group = 'sym'\nclock = 'ts'\nhalf_life = '30s'\ngap_cap = '10s'\n\
             min_weight = 6.0\nmax_rows_between_coefs = 15\n\
             [specs.model]\ntype = 'ewridge'\nstandardize = true\n",
            text(&pq_in),
            text(&dir.join("oracle-struct.parquet")),
        ),
    )
    .unwrap();

    // Parquet oracles: struct and flat layouts, plus saved state.
    let oracle_state = dir.join("oracle.state");
    let oracle_struct_path = dir.join("oracle-struct.parquet");
    let oracle_flat_path = dir.join("oracle-flat.parquet");
    let out = cli()
        .args([
            "--config",
            text(&cfg_path),
            "--save-state",
            text(&oracle_state),
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let out = cli()
        .args([
            "--config",
            text(&cfg_path),
            "--output",
            text(&oracle_flat_path),
            "--output-layout",
            "flat",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let oracle_struct = read_parquet(&oracle_struct_path);
    let oracle_flat = read_parquet(&oracle_flat_path);
    let oracle_state_bytes = std::fs::read(&oracle_state).unwrap();

    // Split into uneven batches: 17, 1, 83, 120, 49, 210 = 480 rows.
    let slices = [
        df.slice(0, 17),
        df.slice(17, 1),
        df.slice(18, 83),
        df.slice(101, 120),
        df.slice(221, 49),
        df.slice(270, 210),
    ];

    for (case, bytes, layout, oracle) in [
        (
            "multi-batch struct",
            encode_ipc_stream(&df, &slices, None, true),
            "struct",
            &oracle_struct,
        ),
        (
            "multi-batch flat",
            encode_ipc_stream(&df, &slices, None, true),
            "flat",
            &oracle_flat,
        ),
        (
            "no-eos stream",
            encode_ipc_stream(&df, &slices, None, false),
            "struct",
            &oracle_struct,
        ),
        (
            "lz4 compressed",
            encode_ipc_stream(&df, &slices, Some(Compression::LZ4), true),
            "flat",
            &oracle_flat,
        ),
        (
            "zstd compressed",
            encode_ipc_stream(
                &df,
                &slices,
                Some(Compression::ZSTD(Default::default())),
                true,
            ),
            "struct",
            &oracle_struct,
        ),
    ] {
        let state_path = dir.join(format!("{}.state", case.replace(' ', "_")));
        let (code, stdout, stderr) = run_piped(
            &[
                "--config",
                text(&cfg_path),
                "--input",
                "-",
                "--input-format",
                "ipc_stream",
                "--output",
                "-",
                "--output-format",
                "ipc_stream",
                "--output-layout",
                layout,
                "--save-state",
                text(&state_path),
                "--quiet",
            ],
            &bytes,
        );
        assert_eq!(code, Some(0), "{case}: stderr={stderr}");
        assert!(
            stderr.is_empty(),
            "{case}: --quiet with --output - must not print summary to stderr: {stderr:?}"
        );
        let (raw_schema, got, n_batches) = decode_ipc_stream(&stdout);
        assert!(
            n_batches >= 6,
            "{case}: expected streamed batches, got {n_batches}"
        );
        for (name, field) in raw_schema.iter() {
            assert_no_view_types(field.dtype(), &format!("{case}.{name}"));
        }
        assert_frames_bit_identical(&got, oracle, case);
        assert_eq!(
            std::fs::read(&state_path).unwrap(),
            oracle_state_bytes,
            "{case}: saved state bytes differ from Parquet oracle"
        );
    }

    // Verify `withheld_reason` is non-trivial (some withheld, some ready) and
    // exported as Dictionary(UInt32, LargeUtf8, true), NOT Utf8View.
    let flat_bytes = encode_ipc_stream(&df, &slices, None, true);
    let (code, stdout, stderr) = run_piped(
        &[
            "--config",
            text(&cfg_path),
            "--input",
            "-",
            "--input-format",
            "ipc_stream",
            "--output",
            "-",
            "--output-format",
            "ipc_stream",
            "--output-layout",
            "flat",
            "--quiet",
        ],
        &flat_bytes,
    );
    assert_eq!(code, Some(0), "{stderr}");
    let (raw_schema, got_flat, _) = decode_ipc_stream(&stdout);
    let sym_field = raw_schema.get("sym").unwrap();
    assert_eq!(sym_field.dtype(), &ArrowDataType::LargeUtf8);
    let wr_field = raw_schema.get("grouped.withheld_reason").unwrap();
    assert_eq!(wr_field.dtype(), &ArrowDataType::LargeUtf8);
    let wr_col = got_flat.column("grouped.withheld_reason").unwrap();
    assert!(wr_col.null_count() > 0 && wr_col.null_count() < got_flat.height());

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Categorical and Binary input columns leave `ipc_stream` without `Utf8View`
/// or `BinaryView`, and without failing when new categories appear in later
/// batches.
#[test]
fn ipc_stream_emits_no_view_types_with_categorical_enum_and_binary_inputs() {
    let dir = fresh_dir("no-views");
    let cat_dtype = DataType::from_categories(Categories::global());
    let enum_cats = FrozenCategories::new(["low", "high"]).unwrap();
    let enum_dtype = DataType::from_frozen_categories(enum_cats);
    let b1 = df!(
        "t" => [1.0, 2.0, 3.0],
        "cat" => Series::new("cat".into(), ["a", "b", "a"]).cast(&cat_dtype).unwrap(),
        "tier" => Series::new("tier".into(), ["low", "high", "low"]).cast(&enum_dtype).unwrap(),
        "raw" => Series::new("raw".into(), [b"hi".as_slice(), b"ok".as_slice(), b"no".as_slice()]),
        "x0" => [0.5, -0.5, 1.0],
        "y" => [1.0, -1.0, 2.0],
    )
    .unwrap();
    let b2 = df!(
        "t" => [4.0, 5.0, 6.0],
        "cat" => Series::new("cat".into(), ["c", "d", "a"]).cast(&cat_dtype).unwrap(),
        "tier" => Series::new("tier".into(), ["high", "low", "high"]).cast(&enum_dtype).unwrap(),
        "raw" => Series::new("raw".into(), [b"xy".as_slice(), b"zw".as_slice(), b"pq".as_slice()]),
        "x0" => [-1.0, 0.25, 0.75],
        "y" => [-2.0, 0.5, 1.5],
    )
    .unwrap();
    let cfg = dir.join("job.toml");
    std::fs::write(
        &cfg,
        "input = '-'\noutput = '-'\ninput_format = 'ipc_stream'\noutput_format = 'ipc_stream'\n\
         [[specs]]\nname = 'ridge'\ntargets = ['y']\nfeatures = ['x0']\nclock = 't'\n\
         half_life = 10.0\ngap_cap = 5.0\nmin_weight = 2.0\n\
         [specs.model]\ntype = 'ewridge'\n",
    )
    .unwrap();

    let stdin_bytes = encode_ipc_stream(&b1, &[b1.clone(), b2], None, true);
    let (code, stdout, stderr) = run_piped(&["--config", text(&cfg), "--quiet"], &stdin_bytes);
    assert_eq!(code, Some(0), "{stderr}");
    let (raw_schema, df, _) = decode_ipc_stream(&stdout);
    for (name, field) in raw_schema.iter() {
        assert_no_view_types(field.dtype(), name);
    }
    assert_eq!(
        raw_schema.get("cat").unwrap().dtype(),
        &ArrowDataType::LargeUtf8
    );
    assert_eq!(
        raw_schema.get("tier").unwrap().dtype(),
        &ArrowDataType::Dictionary(IntegerType::UInt8, Box::new(ArrowDataType::LargeUtf8), true)
    );
    assert_eq!(
        raw_schema.get("raw").unwrap().dtype(),
        &ArrowDataType::LargeBinary
    );
    assert_eq!(df.height(), 6);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--save-state`, `--load-state`, and `--predict` over piped Arrow IPC
/// streams reproduce the Parquet path bit for bit.
#[test]
fn stdio_ipc_stream_save_load_and_predict_match_parquet() {
    let dir = fresh_dir("state-predict");
    let df = make_stream(300, 1_704_153_600_000_000_000);
    let first = df.slice(0, 150);
    let second = df.slice(150, 150);

    let pq_all = dir.join("all.parquet");
    let pq_first = dir.join("first.parquet");
    let pq_second = dir.join("second.parquet");
    write_parquet(&pq_all, &df);
    write_parquet(&pq_first, &first);
    write_parquet(&pq_second, &second);

    let cfg = dir.join("job.toml");
    std::fs::write(
        &cfg,
        format!(
            "input = '{}'\noutput = '{}'\n\
             [[specs]]\nname = 'ridge'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
             group = 'sym'\nclock = 't'\nhalf_life = 30.0\ngap_cap = 10.0\nmin_weight = 4.0\n\
             max_rows_between_coefs = 10\n\
             [specs.model]\ntype = 'ewridge'\n",
            text(&pq_all),
            text(&dir.join("all-out.parquet")),
        ),
    )
    .unwrap();

    // Oracle full fit and oracle predict-on-second-from-first.
    let pq_state_first = dir.join("pq-first.state");
    let pq_pred_second = dir.join("pq-pred-second.parquet");
    assert!(
        cli()
            .args(["--config", text(&cfg), "--quiet"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        cli()
            .args([
                "--config",
                text(&cfg),
                "--input",
                text(&pq_first),
                "--no-output",
                "--save-state",
                text(&pq_state_first),
                "--quiet",
            ])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        cli()
            .args([
                "--config",
                text(&cfg),
                "--input",
                text(&pq_second),
                "--output",
                text(&pq_pred_second),
                "--load-state",
                text(&pq_state_first),
                "--predict",
                "--chunk-size",
                "60",
                "--quiet",
            ])
            .output()
            .unwrap()
            .status
            .success()
    );

    // Pipe first half -> save state; pipe second half -> load state (resume).
    let ipc_state_first = dir.join("ipc-first.state");
    let b1 = encode_ipc_stream(
        &first,
        &[first.slice(0, 70), first.slice(70, 80)],
        None,
        true,
    );
    let b2 = encode_ipc_stream(
        &second,
        &[
            second.slice(0, 60),
            second.slice(60, 60),
            second.slice(120, 30),
        ],
        None,
        true,
    );
    let (code, out1, err1) = run_piped(
        &[
            "--config",
            text(&cfg),
            "--input",
            "-",
            "--input-format",
            "ipc_stream",
            "--output",
            "-",
            "--output-format",
            "ipc_stream",
            "--save-state",
            text(&ipc_state_first),
            "--quiet",
        ],
        &b1,
    );
    assert_eq!(code, Some(0), "{err1}");
    assert_eq!(
        std::fs::read(&ipc_state_first).unwrap(),
        std::fs::read(&pq_state_first).unwrap()
    );
    let (code, out2, err2) = run_piped(
        &[
            "--config",
            text(&cfg),
            "--input",
            "-",
            "--input-format",
            "ipc_stream",
            "--output",
            "-",
            "--output-format",
            "ipc_stream",
            "--load-state",
            text(&ipc_state_first),
            "--quiet",
        ],
        &b2,
    );
    assert_eq!(code, Some(0), "{err2}");
    let (_, mut resumed, _) = decode_ipc_stream(&out1);
    let (_, part2, _) = decode_ipc_stream(&out2);
    resumed.vstack_mut(&part2).unwrap();
    assert_frames_bit_identical(
        &resumed,
        &read_parquet(&dir.join("all-out.parquet")),
        "resumed",
    );

    // Pipe second half with --predict --load-state.
    let (code, pred_out, pred_err) = run_piped(
        &[
            "--config",
            text(&cfg),
            "--input",
            "-",
            "--input-format",
            "ipc_stream",
            "--output",
            "-",
            "--output-format",
            "ipc_stream",
            "--load-state",
            text(&ipc_state_first),
            "--predict",
            "--quiet",
        ],
        &b2,
    );
    assert_eq!(code, Some(0), "{pred_err}");
    let (_, got_pred, _) = decode_ipc_stream(&pred_out);
    assert_frames_bit_identical(&got_pred, &read_parquet(&pq_pred_second), "predict");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Empty Arrow IPC streams (both 0 batches and a single 0-row batch) emit a
/// valid 0-row Arrow IPC stream with the exact output schema.
#[test]
fn stdio_ipc_stream_handles_empty_streams() {
    let dir = fresh_dir("empty");
    let empty = make_stream(0, 0);
    let cfg = dir.join("job.toml");
    std::fs::write(
        &cfg,
        "input = '-'\noutput = '-'\ninput_format = 'ipc_stream'\noutput_format = 'ipc_stream'\n\
         [[specs]]\nname = 'ridge'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
         group = 'sym'\nclock = 't'\nhalf_life = 20.0\ngap_cap = 5.0\n\
         [specs.model]\ntype = 'ewridge'\n",
    )
    .unwrap();

    for (label, bytes) in [
        ("zero batches", encode_ipc_stream(&empty, &[], None, true)),
        (
            "one zero-row batch",
            encode_ipc_stream(&empty, std::slice::from_ref(&empty), None, true),
        ),
    ] {
        let (code, stdout, stderr) = run_piped(&["--config", text(&cfg), "--quiet"], &bytes);
        assert_eq!(code, Some(0), "{label}: {stderr}");
        let (raw_schema, df, _) = decode_ipc_stream(&stdout);
        for (name, field) in raw_schema.iter() {
            assert_no_view_types(field.dtype(), &format!("{label}.{name}"));
        }
        assert_eq!(df.height(), 0, "{label}");
        assert!(df.column("ridge").is_ok(), "{label}: missing spec output");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// When `--output -` is set, stdout carries pure data stream bytes and
/// summary/readiness lines are diverted to stderr (or omitted under `--quiet`).
#[test]
fn stdout_output_diverts_summary_and_readiness_to_stderr() {
    let dir = fresh_dir("stderr-divert");
    let df = make_stream(20, 0);
    let bytes = encode_ipc_stream(&df, std::slice::from_ref(&df), None, true);
    let state = dir.join("s.state");
    let cfg = dir.join("job.toml");
    // High min_weight guarantees a readiness summary line on every group.
    std::fs::write(
        &cfg,
        "input = '-'\noutput = '-'\ninput_format = 'ipc_stream'\noutput_format = 'ipc_stream'\n\
         [[specs]]\nname = 'ridge'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
         group = 'sym'\nclock = 't'\nhalf_life = 20.0\ngap_cap = 5.0\nmin_weight = 500.0\n\
         [specs.model]\ntype = 'ewridge'\n",
    )
    .unwrap();

    // Without --quiet: summary, readiness, and save_state go to stderr; stdout
    // is pure valid Arrow IPC stream bytes.
    let (code, stdout, stderr) = run_piped(
        &["--config", text(&cfg), "--save-state", text(&state)],
        &bytes,
    );
    assert_eq!(code, Some(0), "{stderr}");
    let (_, got, _) = decode_ipc_stream(&stdout);
    assert_eq!(got.height(), 20);
    assert!(stderr.contains("wrote 20 rows (1 chunk) to -"), "{stderr}");
    assert!(
        stderr.contains("spec \"ridge\": 4 groups whose last row was withheld"),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!("saved state to {}", state.display())),
        "{stderr}"
    );

    // With --quiet: stderr carries none of the summary/readiness lines.
    let (code, stdout_q, stderr_q) = run_piped(
        &[
            "--config",
            text(&cfg),
            "--save-state",
            text(&state),
            "--quiet",
        ],
        &bytes,
    );
    assert_eq!(code, Some(0), "{stderr_q}");
    let (_, got_q, _) = decode_ipc_stream(&stdout_q);
    assert_frames_bit_identical(&got_q, &got, "quiet vs verbose stdout");
    assert!(
        stderr_q.is_empty(),
        "expected empty stderr under --quiet, got {stderr_q:?}"
    );

    // CSV and NDJSON also stream cleanly to `--output -`.
    for fmt in ["csv", "ndjson"] {
        let (code, out, err) = run_piped(
            &["--config", text(&cfg), "--output-format", fmt, "--quiet"],
            &bytes,
        );
        assert_eq!(code, Some(0), "{fmt}: {err}");
        let s = String::from_utf8(out).unwrap();
        assert!(
            !s.contains("wrote 20 rows"),
            "{fmt}: summary leaked onto stdout"
        );
        let lines: Vec<&str> = s.lines().collect();
        let expected_lines = if fmt == "csv" { 21 } else { 20 };
        assert_eq!(lines.len(), expected_lines, "{fmt}: {s}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Refusals on `-`: missing format, seek-required formats, stdio state paths,
/// malformed IPC bytes, and non-blocking `--dry-run` with `-`.
#[test]
fn stdio_refusals_and_dry_run_behave_cleanly() {
    let dir = fresh_dir("refusals");
    let df = make_stream(12, 0);
    let pq = dir.join("in.parquet");
    let ipc_file = dir.join("in.arrow");
    write_parquet(&pq, &df);
    {
        let mut d = df.clone();
        IpcWriter::new(std::fs::File::create(&ipc_file).unwrap())
            .finish(&mut d)
            .unwrap();
    }
    let cfg = dir.join("job.toml");
    std::fs::write(
        &cfg,
        format!(
            "input = '{}'\noutput = '{}'\n\
             [[specs]]\nname = 'ridge'\ntargets = ['y']\nfeatures = ['x0', 'x1']\n\
             clock = 't'\nhalf_life = 20.0\ngap_cap = 5.0\n\
             [specs.model]\ntype = 'ewridge'\n",
            text(&pq),
            text(&dir.join("out.parquet")),
        ),
    )
    .unwrap();

    // Missing input format on `--input -`.
    let (code, _, err) = run_piped(&["--config", text(&cfg), "--input", "-"], &[]);
    assert_eq!(code, Some(1));
    assert!(
        err.contains("input_format") && err.contains("ipc_stream"),
        "{err}"
    );

    // Missing output format on `--output -`.
    let (code, _, err) = run_piped(&["--config", text(&cfg), "--output", "-"], &[]);
    assert_eq!(code, Some(1));
    assert!(
        err.contains("output_format") && err.contains("ipc_stream"),
        "{err}"
    );

    // Seek-required formats on `--input -`.
    for bad in ["parquet", "ipc"] {
        let (code, _, err) = run_piped(
            &[
                "--config",
                text(&cfg),
                "--input",
                "-",
                "--input-format",
                bad,
            ],
            &[],
        );
        assert_eq!(code, Some(1), "input - with {bad}");
        assert!(
            err.contains("seekable file") && err.contains("ipc_stream"),
            "{bad}: {err}"
        );
    }

    // Non-streaming text formats on `--input -`.
    for bad in ["csv", "ndjson"] {
        let (code, _, err) = run_piped(
            &[
                "--config",
                text(&cfg),
                "--input",
                "-",
                "--input-format",
                bad,
            ],
            &[],
        );
        assert_eq!(code, Some(1), "input - with {bad}");
        assert!(err.contains("ipc_stream"), "{bad}: {err}");
    }

    // Seek-required formats on `--output -`.
    for bad in ["parquet", "ipc"] {
        let (code, _, err) = run_piped(
            &[
                "--config",
                text(&cfg),
                "--output",
                "-",
                "--output-format",
                bad,
            ],
            &[],
        );
        assert_eq!(code, Some(1), "output - with {bad}");
        assert!(
            err.contains("seekable file") && err.contains("ipc_stream"),
            "{bad}: {err}"
        );
    }

    // State/sidecar paths cannot be `-`.
    for flag in ["--save-state", "--load-state", "--closed-groups"] {
        let (code, _, err) = run_piped(&["--config", text(&cfg), flag, "-"], &[]);
        assert_eq!(code, Some(1), "{flag} -");
        assert!(err.contains("cannot be \"-\""), "{flag}: {err}");
    }

    // Malformed IPC streams on stdin.
    let valid = encode_ipc_stream(&df, std::slice::from_ref(&df), None, true);
    let truncated = &valid[..valid.len() / 2];
    for (label, payload, expect) in [
        ("empty stdin", &b""[..], "empty and holds no schema"),
        (
            "text garbage",
            b"hello world not an ipc stream\n",
            "ended early",
        ),
        (
            "parquet bytes",
            &std::fs::read(&pq).unwrap()[..],
            "Parquet magic bytes",
        ),
        (
            "ipc file bytes",
            &std::fs::read(&ipc_file).unwrap()[..],
            "Arrow IPC file magic bytes",
        ),
        ("truncated mid-batch", truncated, "ended early"),
    ] {
        let (code, _, err) = run_piped(
            &[
                "--config",
                text(&cfg),
                "--input",
                "-",
                "--input-format",
                "ipc_stream",
                "--output",
                "-",
                "--output-format",
                "ipc_stream",
            ],
            payload,
        );
        assert_eq!(code, Some(1), "{label}: {err}");
        assert!(
            err.contains(expect),
            "{label}: expected {expect:?} in {err}"
        );
    }

    // `--dry-run` with `--input - --output -` succeeds without blocking on stdin.
    let (code, out, err) = run_piped(
        &[
            "--config",
            text(&cfg),
            "--input",
            "-",
            "--input-format",
            "ipc_stream",
            "--output",
            "-",
            "--output-format",
            "ipc_stream",
            "--dry-run",
        ],
        &[],
    );
    assert_eq!(code, Some(0), "{err}");
    let out_str = String::from_utf8(out).unwrap();
    assert!(
        out_str.contains("config OK: 1 spec(s)")
            && out_str.contains("input:  - (ipc_stream)")
            && out_str.contains("output: - (ipc_stream)"),
        "{out_str}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}
