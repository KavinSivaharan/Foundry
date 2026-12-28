#!/usr/bin/env python3
"""Prepare reproducible, stratified classification splits from datasets.yaml."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from inspect_datasets import REGISTRY, counts, fetch, read_tables

SEED = 42
WEIGHTS = {"train": 60, "development": 15, "validation": 15, "test": 10}


def split_sizes(n: int, weights: dict[str, int]) -> dict[str, int]:
    """Round down, then distribute leftover rows by largest fractional remainder."""
    total = sum(weights.values())
    sizes = {name: n * w // total for name, w in weights.items()}
    order = sorted(weights, key=lambda name: n * weights[name] % total, reverse=True)
    for name in order[: n - sum(sizes.values())]:
        sizes[name] += 1
    return sizes


def stratify(x: pd.DataFrame, y: pd.Series, weights: dict[str, int]) -> dict[str, list]:
    """Assign intact input groups using each group's full class distribution."""
    rng = random.Random(SEED)
    group_ids = x.groupby(list(x), sort=False, dropna=False).ngroup()
    groups = list(y.groupby(group_ids, sort=False).indices.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)  # Place big groups while every split has room.

    sizes = split_sizes(len(y), weights)
    rows = {name: [] for name in weights}
    deficit = {name: Counter() for name in weights}
    labels = y.tolist()
    total = sum(weights.values())
    for group in groups:
        mix = Counter(labels[i] for i in group)
        # Track expected minus assigned counts so far, scaled by total for exact ties.
        for name, weight in weights.items():
            for label, n in mix.items():
                deficit[name][label] += weight * n
        room = [name for name in weights if len(rows[name]) + len(group) <= sizes[name]]
        if not room:
            raise ValueError("Cannot meet split sizes without breaking an input group")
        # Favor the split most short of the labels in this group.
        chosen = max(room, key=lambda name: sum(deficit[name][c] * n for c, n in mix.items()))
        rows[chosen].extend(group)
        for label, n in mix.items():
            deficit[chosen][label] -= total * n

    for indices in rows.values():
        rng.shuffle(indices)
    return rows


def prepare(tables: dict, spec: dict) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return retained inputs, original labels and disjoint source row positions."""
    weights = WEIGHTS.copy()
    if spec["group_key"] == "published_file_then_retained_inputs":
        if set(tables) != {"train", "test"}:
            raise ValueError("Expected published train and test files")
        data = pd.concat([tables["train"], tables["test"]], ignore_index=True)
        pool_size = len(tables["train"])
        del weights["test"]
    elif spec["group_key"] == "all_retained_inputs":
        data = pd.concat(tables.values(), ignore_index=True)
        pool_size = len(data)
    else:
        raise ValueError(f"Unknown grouping rule: {spec['group_key']}")

    y = data.pop(spec["target"])
    x = data.drop(columns=spec["exclude"])
    expected = spec["verified"]
    shape = expected["rows"], expected["features"]
    if x.shape != shape or counts(y) != expected["label_counts"]:
        raise ValueError("Dimensions or label distribution differ from the registry")

    splits = stratify(x.iloc[:pool_size], y.iloc[:pool_size], weights)
    if "test" not in weights:
        splits["test"] = list(range(pool_size, len(data)))
    verify(x, y, splits)
    return x, y, splits


def verify(x: pd.DataFrame, y: pd.Series, splits: dict) -> None:
    """Check coverage, class presence and exact retained-input isolation."""
    positions = [i for rows in splits.values() for i in rows]
    if sorted(positions) != list(range(len(y))):
        raise ValueError("Each source row must occur exactly once")
    seen = set()
    for name, rows in splits.items():
        if set(y.iloc[rows]) != set(y):
            raise ValueError(f"Missing class in {name}")
        profiles = set(x.iloc[rows].itertuples(index=False, name=None))
        if seen.intersection(profiles):
            raise ValueError(f"Identical inputs cross the {name} boundary")
        seen.update(profiles)


def save_dataset(key: str, spec: dict, tables: dict, output: Path) -> None:
    x, y, splits = prepare(tables, spec)
    categorical = [c for c in x if c in spec["categorical"]]
    numerical = [c for c in x if c not in categorical]
    if len(categorical) != spec["verified"]["categorical"]:
        raise ValueError(f"{key}: retained categorical count differs from the registry")
    metadata = {
        "dataset": key,
        "source_sha256": spec["source"]["sha256"],
        "seed": SEED,
        "target": y.name,
        "categorical": categorical,
        "numerical": numerical,
        "group_key": spec["group_key"],
        "splits": {},
    }
    print(f"\n{key}  X={x.shape}  y={y.shape}  target={y.name}")
    print(f"  {len(numerical)} numerical, {len(categorical)} categorical  {counts(y)}")
    if spec["group_key"] == "published_file_then_retained_inputs":
        print("  Keeping the published test file. Training file split in ratio 60:15:15.")
    for name, rows in splits.items():
        folder = output / key / name
        folder.mkdir(parents=True, exist_ok=True)
        features, labels = x.iloc[rows], y.iloc[rows]
        features.to_csv(folder / "X.csv", index=False)
        labels.to_csv(folder / "y.csv", index=False)
        distribution = counts(labels)
        metadata["splits"][name] = {"rows": len(rows), "label_counts": distribution}
        print(
            f"  {name:12} X={features.shape}  y={labels.shape}  "
            f"{len(rows) / len(y):6.2%}  {distribution}"
        )
    path = output / key / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--cache", type=Path, default=Path("work/cache"))
    parser.add_argument("--offline", action="store_true", help="Use only cached downloads.")
    parser.add_argument("--output", type=Path, default=Path("work/prepared"))
    parser.add_argument("datasets", nargs="*", help="Registry keys. Default: all.")
    args = parser.parse_args()
    available = yaml.safe_load(args.registry.read_text(encoding="utf-8"))["datasets"]
    unknown = set(args.datasets).difference(available)
    if unknown:
        parser.error(f"Unknown keys: {sorted(unknown)}. Choose from {list(available)}")
    for key in args.datasets or available:
        spec = available[key]
        source = spec["source"]
        raw = fetch(source, args.cache, args.offline)
        save_dataset(key, spec, read_tables(source, raw), args.output)
    print(f"\nPrepared data saved to {args.output}")


if __name__ == "__main__":
    main()
