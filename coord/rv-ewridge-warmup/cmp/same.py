import sys, json, pathlib, polars as pl
d = pathlib.Path(sys.argv[1]); a, b = pl.read_parquet(d/"A.parquet"), pl.read_parquet(d/"B.parquet")
assert a.columns == b.columns, set(a.columns) ^ set(b.columns)
bad = [c for c in a.columns if not a[c].equals(b[c], check_dtypes=True, null_equal=True) and not (a[c].dtype.is_float() and (a[c].to_numpy().view("u8") == b[c].to_numpy().view("u8")).all())]
print("columns", len(a.columns), "differ", len(bad), bad[:10])
sa, sb = d/"A-states", d/"B-states"
diff = [f.name for f in sa.iterdir() if f.read_bytes() != (sb/f.name).read_bytes()]
print("states", len(list(sa.iterdir())), "differ", diff[:10])
ma, mb = json.load(open(d/"A.json")), json.load(open(d/"B.json"))
print("manifest paths equal", ma.get("paths") == mb.get("paths"), ma.get("refused") == mb.get("refused"))
