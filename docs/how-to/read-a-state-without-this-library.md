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

## Check that it worked

**Confirm the envelope metadata and spot-check model parameters against Python.** A current export sets `magic` to `rheon-state`, `kind` to `bank`, and `version` to `rheon.schema_version()`. Legacy states saved before the unified envelope use `polars-online-bank` (the package name before 2.0) in `magic` and store the layout number under `schema_version`, with all remaining fields unchanged. Compare extracted coefficients directly against `bank.coef()` ([Read the coefficients](read-the-coefficients.md)).
