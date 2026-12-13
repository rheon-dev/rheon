import sys, pathlib
root = pathlib.Path(sys.argv[1])
lib = root / "crates/rheon-bench/src/lib.rs"
s = lib.read_text()
anchor = '        "ewridge_k5" | "bank_ewridge_k5" => (fit(json!({"type": "ewridge"}), 5), Shape::Linear),\n'
assert anchor in s
if "bank_ewridge_k5_grid" not in s:
    s = s.replace(anchor, anchor + '''        "bank_ewridge_k5_grid" => {
            let mut s = fit(json!({"type": "ewridge"}), 5);
            s["half_life"] = json!([250.0, 1000.0, 4000.0]);
            s["emit_selected"] = json!(true);
            s["emit_averaged"] = json!(true);
            (s, Shape::Linear)
        }
''')
    lib.write_text(s)
ex = root / "crates/rheon-bench/examples/time_cases.rs"
t = (pathlib.Path(__file__).parent / "time_cases.rs").read_text()
t = t.replace('let banks = ["bank_ewridge_k5"];', 'let banks = ["bank_ewridge_k5", "bank_ewridge_k5_grid"];')
ex.write_text(t)
