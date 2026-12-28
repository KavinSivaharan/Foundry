#!/usr/bin/env python3
"""Train three TabPFN v2 checkpoints, then compare them with a shared validation protocol."""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import random
import resource
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from baseline import CHECKPOINT, ESTIMATORS, SEED, evaluate
from inspect_datasets import REGISTRY, fetch

STRATEGIES = ("random", "rule_based", "agent_driven")
BUDGET = 256
CONTEXT_LIMIT = 3000
BASE = Path("work/models") / CHECKPOINT["filename"]
SETTINGS = dict(
    epochs=10, learning_rate=1e-5, weight_decay=0.01, grad_clip_value=1.0,
    n_finetune_ctx_plus_query_samples=BUDGET, finetune_ctx_query_split_ratio=0.25,
    n_estimators_finetune=1, n_estimators_validation=1, n_estimators_final_inference=1,
    validation_split_ratio=0, early_stopping=False, use_lr_scheduler=False,
    use_fixed_preprocessing_seed=True, use_activation_checkpointing=True, random_state=SEED,
)


def save_json(path, data):
    # A completed JSON file doubles as a resume marker.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_xy(folder, target):
    x = pd.read_csv(folder / "X.csv", float_precision="round_trip")
    y = pd.read_csv(folder / "y.csv", dtype=str)[target]
    if len(x) != len(y) or y.isna().any() or target in x:
        raise ValueError(f"Invalid features or labels in {folder}")
    return x, y


def curated(folder, train, labels):
    """Check every saved row, label and position against the original training split."""
    x, y = read_xy(folder, labels.name)
    ids = pd.read_csv(folder / "provenance.csv")["train_index"]
    if (len(ids) != BUDGET or not pd.api.types.is_integer_dtype(ids)
            or not ids.is_unique or not ids.isin(train.index).all()):
        raise ValueError(f"Expected {BUDGET} distinct training positions in {folder}")
    if (not x.equals(train.loc[ids].reset_index(drop=True))
            or not y.equals(labels.loc[ids].reset_index(drop=True))):
        raise ValueError(f"Curated rows differ from training data in {folder}")
    if set(y) != set(labels):
        raise ValueError(f"Missing training classes in {folder}")
    return x, y, ids.tolist()


def digest(x, y):
    data = pd.util.hash_pandas_object(x.assign(**{y.name: y}), index=True)
    return hashlib.sha256(data.to_numpy().tobytes()).hexdigest()


def weights_digest(model):
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def memory_mib():
    # macOS reports maximum resident set size in bytes, Linux in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def train_one(x, y, categories, device, folder, smoke, *, initial_checkpoint=BASE, seed=SEED):
    import torch
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNClassifier, NullLogger
    from tabpfn.model_loading import load_model

    class TrainingLog(NullLogger):
        def __init__(self):
            self.losses = []
            self.mps_mib = []

        def log_step(self, metrics, step):
            self.losses.append(metrics["train/loss"])
            if device == "mps":
                self.mps_mib.append(torch.mps.driver_allocated_memory() / 2**20)

    options = dict(SETTINGS, random_state=seed)
    if smoke:
        options.update(epochs=1, n_finetune_ctx_plus_query_samples=len(x))
    log = TrainingLog()
    trainer = FinetunedTabPFNClassifier(
        **options, device=device, model_version=ModelVersion.V2, experiment_logger=log,
        extra_classifier_kwargs=dict(model_path=initial_checkpoint, categorical_features_indices=categories,
                                     memory_saving_mode=False, n_preprocessing_jobs=1),
    )
    start = time.perf_counter()
    with warnings.catch_warnings():
        # We explicitly save the final weights and never auto-resume interval checkpoints.
        warnings.filterwarnings("ignore", message="`output_dir` is not set.*")
        trainer.fit(x, y)
    if device == "mps":
        torch.mps.synchronize()
    seconds, peak = time.perf_counter() - start, memory_mib()
    if len(log.losses) != options["epochs"] or not all(map(math.isfinite, log.losses)):
        raise RuntimeError("An optimizer step was skipped or returned a non-finite loss")

    # V2 translates legacy names at load time. Compare parameters in the same representation.
    original = load_model(path=initial_checkpoint, estimator_type="classifier")[0]
    model = trainer.finetuned_estimator_.model_
    initial = dict(original.named_parameters())
    changed = 0
    grad_sq = delta_sq = 0.0
    for name, param in model.named_parameters():
        delta = param.detach().cpu() - initial[name].detach()
        changed += int(bool(delta.count_nonzero()))
        delta_sq += float(delta.square().sum())
        if param.grad is not None:
            grad_sq += float(param.grad.detach().cpu().square().sum())
    if not (0 < grad_sq < math.inf and 0 < delta_sq < math.inf):
        raise RuntimeError("Missing or non-finite gradients or weight changes")

    # Retain the original v2 config so inference settings cannot vary by training run.
    config = torch.load(BASE, map_location="cpu", weights_only=True)["config"]
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    checkpoint = folder / "tabpfn-v2.ckpt"
    torch.save({"state_dict": state, "config": config}, checkpoint)
    restored = load_model(path=checkpoint, estimator_type="classifier")[0]
    if weights_digest(restored) != weights_digest(model):
        raise RuntimeError("Saved weights failed the reload check")
    return dict(rows=len(x), settings=options, optimizer="AdamW", loss="cross_entropy",
                steps=len(log.losses), losses=log.losses, seconds=seconds, peak_rss_mib=peak,
                max_step_mps_driver_mib=max(log.mps_mib, default=None),
                final_gradient_l2=math.sqrt(grad_sq), weight_change_l2=math.sqrt(delta_sq),
                changed_tensors=changed, parameter_tensors=len(initial),
                initial_weights_sha256=weights_digest(original), weights_sha256=weights_digest(restored))


def validate(prepared, train, labels, categories, checkpoint, device, folder, *, split="validation"):
    if split not in ("development", "validation"):
        raise ValueError("Unsupported evaluation split")
    x, y = read_xy(prepared / split, labels.name)
    return score_frozen(train, labels, categories, checkpoint, device, folder, x, y, split)


def score_frozen(train, labels, categories, checkpoint, device, folder, x, y, split):
    """Run the same frozen-weight inference protocol on an explicitly supplied table."""
    from tabpfn import TabPFNClassifier

    if not x.columns.equals(train.columns) or set(y) != set(labels):
        raise ValueError(f"{split} schema or classes differ from training")
    if set(train.itertuples(index=False, name=None)).intersection(x.itertuples(index=False, name=None)):
        raise ValueError(f"{split} overlaps training")
    if len(train) > CONTEXT_LIMIT:
        train, _, labels, _ = train_test_split(
            train, labels, train_size=CONTEXT_LIMIT, stratify=labels, random_state=SEED
        )
    classifier = TabPFNClassifier(
        model_path=checkpoint, device=device, n_estimators=ESTIMATORS, random_state=SEED,
        categorical_features_indices=categories, memory_saving_mode=True,
        n_preprocessing_jobs=1, ignore_pretraining_limits=device == "cpu" and len(train) > 1000,
    )
    start = time.perf_counter()
    classifier.fit(train, labels)
    probabilities = classifier.predict_proba(x)
    seconds = time.perf_counter() - start
    records, metrics = evaluate(y, classifier.classes_, probabilities)
    records.rename(columns={"development_index": f"{split}_index"}).to_csv(
        folder / f"{split}_predictions.csv", index=False
    )
    return dict(**metrics, seconds=seconds, peak_rss_mib=memory_mib(),
                weights_sha256=weights_digest(classifier.model_),
                context_rows=len(train), context_sha256=digest(train, labels),
                **{f"{split}_rows": len(x), f"{split}_sha256": digest(x, y)})


def worker(key, stage, strategy, root, device, *, source=None, initial_checkpoint=BASE, seed=SEED):
    """Run one fit or evaluation with the same seed and prepared training context."""
    import torch

    torch.set_num_threads(4)
    # Only the training RNGs vary. All evaluation seeds and context sampling stay fixed.
    if stage in ("development", "validation"):
        seed = SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    fetch(CHECKPOINT, BASE.parent, offline=True)
    prepared = Path("work/prepared") / key
    meta = json.loads((prepared / "metadata.json").read_text())
    train, labels = read_xy(prepared / "train", meta["target"])
    if (len(train) != meta["splits"]["train"]["rows"]
            or set(train) != set(meta["numerical"] + meta["categorical"])):
        raise ValueError("Training data does not match metadata")
    categories = [train.columns.get_loc(c) for c in meta["categorical"]]
    folder = root / strategy
    folder.mkdir(parents=True, exist_ok=True)
    if stage in ("development", "validation"):
        path = BASE if strategy == "baseline" else folder / "tabpfn-v2.ckpt"
        result = validate(prepared, train, labels, categories, path, device, folder, split=stage)
        if result[f"{stage}_rows"] != meta["splits"][stage]["rows"]:
            raise ValueError(f"Incomplete {stage} data")
    else:
        source = source or Path("work/curated") / key / strategy
        x, y, ids = curated(source, train, labels)
        if stage == "smoke":
            x, _, y, _ = train_test_split(x, y, train_size=64, stratify=y, random_state=SEED)
            ids = [ids[i] for i in x.index]
        result = train_one(x, y, categories, device, folder, stage == "smoke",
                           initial_checkpoint=initial_checkpoint, seed=seed)
        result["curated_indices"] = ids
    save_json(folder / f"{stage}.json", result)
    print(f"{strategy} {stage} | {result['seconds']:.2f} s | {result['peak_rss_mib']:.0f} MiB peak RSS",
          flush=True)


def check_training(training, previous=None, *, seed=SEED):
    if previous is None and len({r["initial_weights_sha256"] for r in training.values()}) != 1:
        raise RuntimeError("Initial weights differ")
    for strategy, result in training.items():
        if previous is not None and result["initial_weights_sha256"] != previous[strategy]["weights_sha256"]:
            raise RuntimeError(f"Wrong starting checkpoint for {strategy}")
        if (result["settings"] != dict(SETTINGS, random_state=seed)
                or result["steps"] != SETTINGS["epochs"]
                or result["rows"] != BUDGET or len(set(result["curated_indices"])) != BUDGET):
            raise RuntimeError("Mismatched training budgets")
        if result["weights_sha256"] == result["initial_weights_sha256"]:
            raise RuntimeError("Weights did not change")


def check_validation(training, validation):
    for field in ("context_sha256", "validation_sha256"):
        if len({r[field] for r in validation.values()}) != 1:
            raise RuntimeError(f"Mismatched {field}")
    for s in STRATEGIES:
        if (validation[s]["weights_sha256"] != training[s]["weights_sha256"]
                or validation["baseline"]["weights_sha256"] != training[s]["initial_weights_sha256"]):
            raise RuntimeError("Validation loaded unexpected weights")


def run(key, smoke, device):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
    os.environ.setdefault("MPLCONFIGDIR", str(Path("work/matplotlib").resolve()))
    root = Path("work/finetuning") / key / ("smoke" if smoke else "full")

    def launch(stage, strategy):
        job = multiprocessing.get_context("spawn").Process(
            target=worker, args=(key, stage, strategy, root, device)
        )
        job.start()
        job.join()
        if job.exitcode:
            raise RuntimeError(f"{stage} failed for {strategy}, stopping experiment")
        return json.loads((root / strategy / f"{stage}.json").read_text())

    if smoke:
        result = launch("smoke", "random")
        print(f"Smoke passed | {result['changed_tensors']} tensors changed | checkpoint reloaded")
        return

    training = {s: launch("training", s) for s in STRATEGIES}
    check_training(training)
    validation = {s: launch("validation", s) for s in ("baseline", *STRATEGIES)}
    check_validation(training, validation)
    report = dict(dataset=key, device=device, seed=SEED, base_sha256=CHECKPOINT["sha256"],
                  versions={name: version(name) for name in ("tabpfn", "torch", "scikit-learn")},
                  inference_estimators=ESTIMATORS, training=training, validation=validation)
    save_json(root / "comparison.json", report)
    print(pd.DataFrame({s: {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                           "macro_precision": r["macro_precision"],
                           **{f"{k} recall": v["recall"] for k, v in r["per_class"].items()}}
                        for s, r in validation.items()}).T.round(5).to_string())
    print(f"Saved to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(yaml.safe_load(REGISTRY.read_text())["datasets"]))
    parser.add_argument("--smoke", action="store_true", help="One update on 64 rows without validation")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    args = parser.parse_args()
    run(args.dataset, args.smoke, args.device)
