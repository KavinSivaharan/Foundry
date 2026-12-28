#!/usr/bin/env python3
"""Freeze the validation winners, then evaluate the fixed models on held-out test data."""
import argparse
import gc
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import CHECKPOINT, SEED
from benchmark import DATASETS, ROOT, SEEDS, check_protocol, summarize_seed
from finetune import BASE, STRATEGIES, digest, read_xy, save_json, score_frozen, weights_digest
from inspect_datasets import fetch
from iterate import check_evaluation, read

FINAL = Path("work/final")
METRICS = ("macro_f1", "accuracy", "macro_precision", "macro_recall")


def freeze(device):
    """Verify every winner against Step 8 before opening any test split."""
    from tabpfn.model_loading import load_model

    fetch(CHECKPOINT, BASE.parent, offline=True)
    base_weights = weights_digest(load_model(path=BASE, estimator_type="classifier")[0])
    summary = read(ROOT / "summary.json")["datasets"]
    plan, curves = [], []
    for key in DATASETS:
        folder = ROOT / key
        if not (folder / "protocol.json").exists():
            raise FileNotFoundError(f"Missing Step 8 protocol for {key}")
        check_protocol(key, device)
        baseline = read(folder / "baseline/validation.json")
        if baseline["weights_sha256"] != base_weights:
            raise ValueError(f"Wrong baseline for {key}")
        common = dict(dataset=key, context_sha256=baseline["context_sha256"])
        plan.append(dict(**common, strategy="baseline", seed=None, round=0,
                         checkpoint=str(BASE), weights_sha256=base_weights,
                         validation=baseline["macro_f1"]))
        for seed in SEEDS:
            # summarize_seed checks the complete 5 x 3 grid and the earliest maximum.
            trial = summarize_seed(key, seed, baseline)
            if trial not in summary[key]["trials"]:
                raise ValueError(f"Step 8 summary mismatch for {key}, seed {seed}")
            run = folder / f"seed_{seed}"
            for row in read(run / "comparison.json")["rows"]:
                strategy, number = row["strategy"], row["round"]
                location = run / f"round_{number}" / strategy
                fit = read(location / "training.json")
                val = read(location / "validation.json")
                check_evaluation(val, baseline, fit["weights_sha256"], "validation")
                if val["macro_f1"] != row["validation"]:
                    raise ValueError(f"Inconsistent validation score in {location}")
                curves.append(dict(dataset=key, seed=seed, strategy=strategy, round=number,
                                   development_f1=row["development"], validation_f1=row["validation"],
                                   training_seconds=fit["seconds"],
                                   selection_seconds=read(location / "decisions.json")["seconds"]))
                if number != trial["strategies"][strategy]["best_round"]:
                    continue
                path = location / "tabpfn-v2.ckpt"
                if Path(row["checkpoint"]) != path:
                    raise ValueError(f"Wrong checkpoint path for {location}")
                model = load_model(path=path, estimator_type="classifier")[0]
                if weights_digest(model) != val["weights_sha256"]:
                    raise ValueError(f"Checkpoint differs from validation at {path}")
                plan.append(dict(**common, strategy=strategy, seed=seed, round=number,
                                 checkpoint=str(path), weights_sha256=val["weights_sha256"],
                                 validation=val["macro_f1"]))
    manifest = FINAL / "selection.json"
    FINAL.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("Frozen selection changed. Use a separate work directory for another study.")
    if not manifest.exists():
        save_json(manifest, plan)
    return plan, curves


def held_out_inputs(key):
    prepared = Path("work/prepared") / key
    meta = read(prepared / "metadata.json")
    train, labels = read_xy(prepared / "train", meta["target"])
    x, y = read_xy(prepared / "test", meta["target"])
    expected = meta["splits"]["test"]
    if len(x) != expected["rows"] or y.value_counts().to_dict() != expected["label_counts"]:
        raise ValueError(f"Test counts changed for {key}")
    for split in ("train", "development", "validation"):
        other = train if split == "train" else read_xy(prepared / split, meta["target"])[0]
        if not x.columns.equals(other.columns) or set(x.itertuples(index=False, name=None)).intersection(
                other.itertuples(index=False, name=None)):
            raise ValueError(f"Test overlap or schema mismatch with {split} for {key}")
    return train, labels, [train.columns.get_loc(c) for c in meta["categorical"]], x, y


def score_dataset(key, entries, device):
    import torch

    train, labels, categories, x, y = held_out_inputs(key)
    fingerprint = digest(x, y)
    for item in entries:
        folder = FINAL / key / (f"seed_{item['seed']}" if item["seed"] is not None else "pretrained")
        folder = folder / item["strategy"]
        folder.mkdir(parents=True, exist_ok=True)
        marker, predictions = folder / "test.json", folder / "test_predictions.csv"
        if marker.exists():
            result = read(marker)
        else:
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            result = score_frozen(train, labels, categories, Path(item["checkpoint"]), device,
                                  folder, x, y, "test")
            result["predictions_sha256"] = hashlib.sha256(predictions.read_bytes()).hexdigest()
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
        check_evaluation(result, dict(context_sha256=item["context_sha256"], test_sha256=fingerprint),
                         item["weights_sha256"], "test")
        if result["predictions_sha256"] != hashlib.sha256(predictions.read_bytes()).hexdigest():
            raise ValueError(f"Changed predictions in {folder}")
        if not marker.exists():
            save_json(marker, result)
        print(f"{key} {item['strategy']} seed={item['seed']} round={item['round']} "
              f"test macro F1 {result['macro_f1']:.5f}", flush=True)
        yield dict(dataset=key, strategy=item["strategy"], seed=item["seed"], round=item["round"],
                   test_rows=len(y), validation_f1=item["validation"], weights_sha256=item["weights_sha256"],
                   **{m: result[m] for m in METRICS})


def aggregate(scores):
    """For overall SD, average the four datasets within each seed first."""
    expected = {(d, s, seed) for d in DATASETS for s in STRATEGIES for seed in SEEDS}
    expected.update((d, "baseline", None) for d in DATASETS)
    if len(scores) != len(expected) or {(r["dataset"], r["strategy"], r["seed"]) for r in scores} != expected:
        raise ValueError("Expected one baseline and one winner per strategy and seed for each dataset")
    frame = pd.DataFrame(scores)
    frame["seed"] = frame["seed"].astype("Int64")
    overall = frame.groupby(["strategy", "seed"], dropna=False)[list(METRICS)].mean().reset_index()
    combined = pd.concat([frame, overall.assign(dataset="overall")], ignore_index=True)
    grouped = combined.groupby(["dataset", "strategy"], sort=False)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary["n"] = grouped.size()
    summary = summary.reset_index()
    baseline = summary[summary.strategy == "baseline"].set_index("dataset").macro_f1_mean
    summary["macro_f1_change"] = summary.macro_f1_mean - summary.dataset.map(baseline)
    return frame, summary


def run(device, output):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
    os.environ.setdefault("MPLCONFIGDIR", str(Path("work/matplotlib").resolve()))
    import torch

    torch.set_num_threads(4)
    plan, curves = freeze(device)
    print(f"Verified and frozen {len(plan)} evaluations in {FINAL / 'selection.json'}", flush=True)
    scores = []
    for key in DATASETS:
        scores.extend(score_dataset(key, [r for r in plan if r["dataset"] == key], device))
    frame, summary = aggregate(scores)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("test", frame), ("summary", summary), ("rounds", pd.DataFrame(curves))]:
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, default=FINAL / "results")
    args = parser.parse_args()
    run(args.device, args.output)
