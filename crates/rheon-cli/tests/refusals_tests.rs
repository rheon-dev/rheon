//! What the command line says of a value it does not take, and how its dry run
//! names the output it would write.

use std::path::{Path, PathBuf};
use std::process::Command;

use polars::prelude::*;

/// A directory of its own for one test, emptied first.
fn fresh_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rheon-cli-refusals-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Three rows of a feature and a target as parquet, and `job.toml` over them
/// writing `output`: the config's path.
fn job(dir: &Path, output: &str) -> PathBuf {
    let mut df = df!("x0" => [1.0, 2.0, 3.0], "y" => [2.0, 4.0, 6.0]).unwrap();
    ParquetWriter::new(std::fs::File::create(dir.join("in.parquet")).unwrap())
        .finish(&mut df)
        .unwrap();
    let cfg = dir.join("job.toml");
    std::fs::write(
        &cfg,
        format!(
            "input = 'in.parquet'\noutput = '{output}'\n[[specs]]\nname = \"ridge\"\n\
             targets = [\"y\"]\nfeatures = [\"x0\"]\nhalf_life = 20.0\n\
             [specs.model]\ntype = \"ewridge\"\n"
        ),
    )
    .unwrap();
    cfg
}

fn run(cfg: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rheon"))
        .arg("--config")
        .arg(cfg)
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// A format or layout the binary does not have is refused as usage (exit 2),
/// offering each it does have, quoted as it is typed, the last after "or".
#[test]
fn a_format_or_layout_not_offered_is_refused_naming_those_that_are() {
    let dir = fresh_dir("values");
    let cfg = job(&dir, "out.parquet");
    let formats = r#""parquet", "ipc", "ipc_stream", "csv" or "ndjson""#;
    for (flag, what, offered) in [
        ("--input-format", "a format", formats),
        ("--output-format", "a format", formats),
        (
            "--output-layout",
            "an output layout",
            r#""struct" or "flat""#,
        ),
    ] {
        let (code, stdout, stderr) = run(&cfg, &[flag, "xlsx"]);
        assert_eq!(code, Some(2), "{flag}: {stderr}");
        assert!(stdout.is_empty(), "{flag}: {stdout}");
        let want = format!("\"xlsx\" is not {what}. Use one of {offered}.");
        assert!(stderr.contains(&want), "{flag}: {want:?} not in {stderr}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The dry run names a flat layout beside the format, and not for a CSV,
/// which is flat whatever the layout says.
#[test]
fn a_dry_run_names_a_flat_layout_except_for_a_csv() {
    let dir = fresh_dir("layout");
    for (output, format) in [
        ("out.csv", "csv"),
        ("out.ndjson", "ndjson, flat"),
        ("out.parquet", "parquet, flat"),
    ] {
        let cfg = job(&dir, output);
        let (code, stdout, stderr) = run(&cfg, &["--dry-run", "--output-layout", "flat"]);
        assert_eq!(code, Some(0), "{output}: {stderr}");
        let line = stdout.lines().find(|l| l.starts_with("output: ")).unwrap();
        assert!(line.ends_with(&format!("{output} ({format})")), "{line}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
