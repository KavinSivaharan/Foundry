#!/usr/bin/env python3
"""Run pretrained TabPFN on a prepared development split using labeled training context."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from inspect_datasets import REGISTRY, fetch

SEED = 42
ESTIMATORS = 4
SMOKE_TRAIN = 256
SMOKE_DEV = 32
CHECKPOINT = {
    "filename": "tabpfn-v2-classifier-v2_default.ckpt",
    "url": (
        "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/"
        "275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier-v2_default.ckpt"
    ),
    "sha256": "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
}


def load_inputs(folder: Path, smoke: bool):
    """Read only the context and development features. Keep row order for predictions."""
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    train = pd.read_csv(folder / "train/X.csv", float_precision="round_trip")
    labels = pd.read_csv(folder / "train/y.csv", dtype=str)[meta["target"]]
    dev = pd.read_csv(
        folder / "development/X.csv", nrows=SMOKE_DEV if smoke else None, float_precision="round_trip"
    )
    dev_rows = meta["splits"]["development"]["rows"]
    if len(train) != meta["splits"]["train"]["rows"] or len(dev) != (
        min(SMOKE_DEV, dev_rows) if smoke else dev_rows
    ):
        raise ValueError("Prepared row counts differ from metadata")
    schema = set(meta["categorical"] + meta["numerical"])
    if not train.columns.equals(dev.columns) or set(train) != schema or meta["target"] in train:
        raise ValueError("Prepared feature names or order do not match")
    if len(train) != len(labels) or labels.isna().any():
        raise ValueError("Training inputs and labels must be complete and aligned")
    if smoke and len(train) > SMOKE_TRAIN:
        train, _, labels, _ = train_test_split(
            train, labels, train_size=SMOKE_TRAIN, stratify=labels, random_state=SEED
        )
    categories = [train.columns.get_loc(c) for c in meta["categorical"]]
    return train, labels, dev, categories, meta["target"]


def predict(train, labels, dev, categories, device):
    import torch
    from tabpfn import TabPFNClassifier

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    models = Path("work/models")
    fetch(CHECKPOINT, models, offline=False)
    print(f"TabPFN v2 on {device} | {train.shape} context | {dev.shape} development", flush=True)
    if len(train) > 10_000:
        print("Warning: using full context beyond TabPFN v2's recommended 10,000 rows.")
    model = TabPFNClassifier(
        model_path=models / CHECKPOINT["filename"],
        device=device,
        n_estimators=ESTIMATORS,
        random_state=SEED,
        categorical_features_indices=categories,
        memory_saving_mode=True,
        n_preprocessing_jobs=1,
        ignore_pretraining_limits=(device == "cpu" and len(train) > 1_000) or len(train) > 10_000,
    )
    # TabPFN fit establishes context and preprocessing. The checkpoint stays frozen.
    model.fit(train, labels)
    probabilities = model.predict_proba(dev)
    return model.classes_, probabilities, device


def evaluate(actual, classes, probabilities):
    """Use the classifier's class order for both the argmax and probability columns."""
    classes = np.asarray(classes, dtype=str)
    probs = np.asarray(probabilities, dtype=float)
    if probs.shape != (len(actual), len(classes)) or not set(actual).issubset(classes):
        raise ValueError("Unexpected development labels or probability dimensions")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Invalid class probabilities")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Class probabilities must sum to one")
    predicted = classes[probs.argmax(axis=1)]
    records = pd.DataFrame({
        "development_index": range(len(actual)),
        "actual": list(actual),
        "predicted": predicted,
        "confidence": probs.max(axis=1),
    })
    for label, column in zip(classes, probs.T):
        records[f"probability_{label}"] = column

    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=classes, average=None, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(classes, precision, recall, f1, support)
        },
    }
    return records, metrics


def run(key: str, smoke: bool, device: str):
    folder = Path("work/prepared") / key
    train, labels, dev, categories, target = load_inputs(folder, smoke)
    classes, probabilities, device = predict(train, labels, dev, categories, device)
    actual = pd.read_csv(
        folder / "development/y.csv", dtype=str, nrows=SMOKE_DEV if smoke else None
    )[target]
    records, metrics = evaluate(actual, classes, probabilities)
    mode = "smoke" if smoke else "development"
    output = Path("work/baseline") / key / mode
    output.mkdir(parents=True, exist_ok=True)
    records.to_csv(output / "predictions.csv", index=False)
    report = {
        "dataset": key,
        "mode": mode,
        "model": CHECKPOINT["filename"],
        "checkpoint_sha256": CHECKPOINT["sha256"],
        "versions": {name: version(name) for name in ("tabpfn", "torch", "scikit-learn")},
        "device": device,
        "seed": SEED,
        "n_estimators": ESTIMATORS,
        "features": train.shape[1],
        "context_rows": len(train),
        "development_rows": len(dev),
        **metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{key} ({mode}) | accuracy {metrics['accuracy']:.2%} | "
        f"macro precision {metrics['macro_precision']:.2%} | "
        f"macro recall {metrics['macro_recall']:.2%} | macro F1 {metrics['macro_f1']:.4f}"
    )
    print(pd.DataFrame.from_dict(metrics["per_class"], orient="index").round(4).to_string())
    print(f"Saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    keys = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["datasets"]
    parser.add_argument("dataset", choices=list(keys))
    parser.add_argument("--smoke", action="store_true", help="Use 256 context and 32 development rows.")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    run(args.dataset, args.smoke, args.device)
