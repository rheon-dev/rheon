"""Run B's gaps with run A's (the current tests') floor and floor_derived."""
import json, sys
a = json.load(open(sys.argv[1]))["cases"]
b = json.load(open(sys.argv[2]))
for case, line in b["cases"].items():
    if case in a:
        line["floor"] = a[case].get("floor", 0.0)
        line.pop("floor_derived", None)
        if a[case].get("floor_derived"):
            line["floor_derived"] = a[case]["floor_derived"]
json.dump(b, open(sys.argv[3], "w"))
