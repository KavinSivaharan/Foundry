#!/usr/bin/env python3
"""Recheck public classification tables without fitting models or creating splits."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml

REGISTRY = Path(__file__).with_name("datasets.yaml")
ID_PATTERN = re.compile(r"(^|[^a-z0-9])(id|uuid|index|key|serial|identifier)([^a-z0-9]|$)", re.I)


def fetch(source: dict, cache: Path, offline: bool) -> bytes:
    """Only cache downloads that match the reviewed artifact."""
    path = cache / source["filename"]
    if path.is_file():
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Offline cache miss: {path}")
    else:
        resp = requests.get(source["url"], timeout=(10, 60))
        resp.raise_for_status()
        data = resp.content
    digest = hashlib.sha256(data).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"{path} SHA-256 mismatch ({digest}). Review before replacing.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def read_tables(source: dict, data: bytes) -> dict[str, pd.DataFrame]:
    """Read plain CSV or named CSV members, including nested ZIPs, in memory."""
    tables = {}
    for part, members in source.get("members", {"all": []}).items():
        payload = data
        for member in members:
            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                payload = z.read(member)
        tables[part] = pd.read_csv(
            io.BytesIO(payload), sep=source.get("delimiter", ","),
            names=source.get("columns"), encoding="utf-8-sig", na_values=["?"],
            float_precision="round_trip", on_bad_lines="error",
        )
    return tables


def counts(y: pd.Series) -> dict:
    return {str(k): int(v) for k, v in y.value_counts().sort_index().items()}


def duplicates(x: pd.DataFrame, y: pd.Series) -> dict:
    """Separate duplicate records, duplicate inputs and conflicting labels."""
    data = x.assign(**{y.name: y})
    groups = data.groupby(list(x), dropna=False, observed=True)[y.name]
    sizes = groups.size()
    conflicts = groups.nunique() > 1
    return {
        "extra_complete_rows": int(data.duplicated().sum()),
        "distinct_inputs": len(sizes),
        "extra_input_rows": len(x) - len(sizes),
        "conflicting_groups": int(conflicts.sum()),
        "conflicting_rows": int(sizes[conflicts].sum()),
        "largest_group": int(sizes.max()),
    }


def scan_features(x: pd.DataFrame, y: pd.Series, categories: set[str]) -> dict:
    """Flag potential shortcuts. A unique continuous measure is not necessarily an ID."""
    flags = {key: [] for key in (
        "constant", "id_name", "near_unique", "unique_monotone", "target_copy",
        "exact_lookup_below_98pct_unique", "disjoint_numeric_class_ranges",
    )}
    cardinality = {}
    for name, col in x.items():
        k = cardinality[name] = int(col.nunique(dropna=False))
        if ID_PATTERN.search(name):
            flags["id_name"].append(name)
        if k == 1:
            flags["constant"].append(name)
        if k >= 0.98 * len(x):
            flags["near_unique"].append(name)
        if k == len(x) and (col.is_monotonic_increasing or col.is_monotonic_decreasing):
            flags["unique_monotone"].append(name)
        if col.astype(str).equals(y.astype(str)):
            flags["target_copy"].append(name)
        if k < 0.98 * len(x) and y.groupby(col, dropna=False).nunique().max() == 1:
            flags["exact_lookup_below_98pct_unique"].append(name)
        if name not in categories:
            if not pd.api.types.is_numeric_dtype(col):
                raise ValueError(f"Undeclared non-numeric column {name}")
            bounds = col.groupby(y).agg(["min", "max"]).sort_values("min")
            if (bounds["min"].iloc[1:].to_numpy() > bounds["max"].iloc[:-1].to_numpy()).all():
                flags["disjoint_numeric_class_ranges"].append(name)
    return {"distinct_values": cardinality, "flags": flags}


def inspect(tables: dict, spec: dict, limits: dict) -> dict:
    data = pd.concat(tables.values(), ignore_index=True)
    y = data[spec["target"]]
    if y.isna().any() or y.astype(str).str.strip().eq("").any() or y.nunique() < 2:
        raise ValueError("Incomplete or invalid classification target")
    raw = data.drop(columns=y.name)
    categories = set(spec["categorical"])
    if not categories.issubset(raw):
        raise ValueError(f"Unknown categorical columns: {categories.difference(raw)}")
    x = raw.drop(columns=spec["exclude"])
    labels = counts(y)
    missing = raw.isna().sum()
    codes = spec.get("special_values", {})
    coded = pd.DataFrame({col: raw[col].eq(value) for col, value in codes.items()})
    retained_categories = categories.intersection(x)
    dimensions = {"rows": len(x), "features": x.shape[1], "classes": len(labels)}
    summary = {
        **dimensions,
        "label_counts": labels, "imbalance_ratio": round(max(labels.values()) / min(labels.values()), 4),
        "raw_features": raw.shape[1], "raw_numeric": raw.shape[1] - len(categories),
        "raw_categorical": len(categories), "numeric": x.shape[1] - len(retained_categories),
        "categorical": len(retained_categories), "target_nulls": int(y.isna().sum()),
        "input_nulls": int(missing.sum()), "special_counts": {c: int(coded[c].sum()) for c in coded},
        "rows_with_special_values": int(coded.any(axis=1).sum()),
        "raw_duplicates": duplicates(raw, y), "retained_duplicates": duplicates(x, y),
        "class_runs_in_file_order": int(y.ne(y.shift()).sum()),
        "within_documented_dimensions": all(v <= limits[k] for k, v in dimensions.items()),
    }
    if len(tables) > 1:
        summary["published_parts"] = {k: counts(t[y.name]) for k, t in tables.items()}
        # Sum of within-part distinct counts minus pooled distinct count.
        summary["cross_part_extra_groups"] = sum(
            len(t[list(x)].drop_duplicates()) for t in tables.values()
        ) - summary["retained_duplicates"]["distinct_inputs"]
    return {
        "summary": summary, "kept_columns": list(x),
        "nulls_by_column": {k: int(v) for k, v in missing.items() if v},
        "class_percent": {k: round(100 * n / len(y), 3) for k, n in labels.items()},
        **scan_features(raw, y, categories),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--cache", type=Path, default=Path("work/cache"))
    parser.add_argument("--offline", action="store_true", help="Require cached source files.")
    parser.add_argument("--output", type=Path, default=Path("work/inspection.json"))
    parser.add_argument("datasets", nargs="*", help="Registry keys. Default: all.")
    args = parser.parse_args()
    registry = yaml.safe_load(args.registry.read_text(encoding="utf-8"))
    available = registry["datasets"]
    unknown = set(args.datasets).difference(available)
    if unknown:
        parser.error(f"Unknown keys: {sorted(unknown)}. Choose from {list(available)}")
    report = {}
    failed = False
    for key in args.datasets or available:
        spec = available[key]
        source = spec["source"]
        try:
            raw = fetch(source, args.cache, args.offline)
            tables = read_tables(source, raw)
            result = inspect(tables, spec, registry["tabpfn"]["limits"])
            actual = result["summary"]
            expected = spec["verified"]
            mismatches = [k for k in set(actual) | set(expected) if expected.get(k) != actual.get(k)]
            if mismatches:
                raise ValueError(f"Changed measurements: {sorted(mismatches)}")
            report[key] = {"uci_id": spec["uci_id"], "sha256": source["sha256"], **result}
            print(f"{key}: verified {actual['rows']} rows, {actual['features']} retained inputs, "
                  f"{actual['classes']} classes")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            print(f"{key}: {exc}", file=sys.stderr)
            failed = True
    if failed:
        print("Incomplete audit. No report written.", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
