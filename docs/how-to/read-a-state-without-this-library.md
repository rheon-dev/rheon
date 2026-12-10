<!-- kind: how-to -->
# Read a state without this library

Export a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s [state](../GLOSSARY.md#saving-and-serving) as standard JSON with `bank.write_json` so programs written in any language can inspect what the bank learned without depending on rheon.

While `bank.save` writes a compact binary file readable only by rheon, `bank.write_json` writes the exact same state in plain JSON.

## Prerequisites

Prepare rheon to export the state and a JSON parser in your consumer program:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `df` (400 rows with features `x0`, `x1` and target `y`).
- A fitted `ModelBank` (or one loaded from a binary file via `rp.ModelBank.load`; see [Save a state](save-a-state.md)).
- Any JSON reader in the consuming language (Python's standard `json` module is used here).

## Export the state and read it

Export from Python, keep the binary state if you need to resume later, and parse special floating-point strings on read.

1. **Export with `bank.write_json()`** to get a JSON string, or `bank.write_json(path)` to write directly to disk. rheon verifies every JSON export against the live state before returning and raises `ValueError` on any mismatch.
2. **Retain the binary `.state` file if you need to resume learning later,** because `rp.ModelBank.load` reads binary state files only.
3. **Parse the JSON file** with any standard JSON library.
4. **Convert non-finite float strings (`"nan"`, `"inf"`, `"-inf"`) back to floating-point numbers.** Because JSON lacks literals for `NaN` and `±inf`, rheon encodes them as strings — for example `half_life=inf` becomes `"inf"`. Signed NaNs keep their bits as `"-nan"`, and non-canonical payloads use `"nan:0x"` followed by 16 hex digits. Any reader needing only the numeric value can parse every string starting with `nan` or `-nan` as `NaN`.

This example exports a bank with `half_life=float("inf")` and parses `half_life` back into a float (using `df` from [Example data](../EXAMPLE-DATA.md)):

```python
import json

bank = rp.ModelBank([rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=float("inf"))])
bank.fit_predict(df)
text = bank.write_json()                  # export full state as a JSON string
bank.write_json("bank.json")              # write the same JSON directly to disk
state = json.loads(text)                  # parse with any standard JSON library
half_life = state["specs"][0]["half_life"]
print(f"{state['magic']}: half_life {half_life!r}, as a number {float(half_life)}")   # convert "inf" back to float
```

```text
rheon-state: half_life 'inf', as a number inf
```

## Key parameters

Control JSON output formatting and recognize the top-level envelope fields produced by `bank.write_json` using these options and keys:

| option or field | default | effect |
|---|---|---|
| `file` (argument) | `None` | Returns a UTF-8 JSON string when omitted, or writes directly to a file path or open file object. |
| `pretty` (argument) | `True` | Indents the JSON across multiple lines; pass `False` for compact single-line output. |
| `magic` (envelope key) | `"rheon-state"` | Identifies a current unified state envelope (pre-2.0 states report `"polars-online-bank"`). |
| `kind` / `version` (envelope keys) | `"bank"` / `rheon.schema_version()` | Identifies the exported object kind and binary layout version for consumer checks. |

## Check that it worked

**Confirm the envelope metadata and spot-check model parameters against Python.** A current export sets `magic` to `rheon-state`, `kind` to `bank`, and `version` to `rheon.schema_version()`. Legacy states saved before the unified envelope use `polars-online-bank` (the package name before 2.0) in `magic` and store the layout number under `schema_version`, with all remaining fields unchanged. Compare extracted coefficients directly against `bank.coef()` ([Read the coefficients](read-the-coefficients.md)).

| what you see | what it means | what to do |
|---|---|---|
| string `"inf"`, `"-inf"`, `"nan"`, or `"nan:0x..."` in a numeric field | JSON has no native literals for non-finite floats, so rheon encodes them as strings | parse those string sentinels back into IEEE-754 floats in your consumer |
| `rp.ModelBank.load` refuses the `.json` file | `ModelBank.load` reads compact binary `.state` files only | keep a binary copy saved with `bank.save()` whenever you need to resume or serve in rheon |
| `magic` reads `"polars-online-bank"` and `version` is missing | the export came from a pre-2.0 legacy envelope | check `schema_version` instead of `version`; all inner model fields match |
| `ValueError` during `bank.write_json` | internal round-trip verification detected a mismatch or the bank is broken | inspect `bank.is_broken` and reload from your last valid binary `.state` file |

When the downstream consumer runs in Python or Rust with rheon available and needs to resume learning or serve directly, save and load the compact binary state in [Save a state](save-a-state.md) or [Run a bank from Rust](run-a-bank-from-rust.md).

## Next steps

Extend this workflow with related guides and references:

- [Save a state](save-a-state.md) — write compact binary `.state` files for resuming and serving inside rheon.
- [Inspect a bank](inspect-a-bank.md) — read `coef()`, `summary()`, `describe()`, and `total_bytes()` directly in Python.
- [Read the coefficients](read-the-coefficients.md) — verify exported weights against `bank.coef()`.
- [Run a bank from Rust](run-a-bank-from-rust.md) — load binary bank states natively in Rust via `rheon-bank`.
