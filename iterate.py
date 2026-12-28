#!/usr/bin/env python3
"""Run five equal-budget rounds per strategy, then rank the frozen checkpoints."""
import argparse
import gc
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

from baseline import CHECKPOINT, ESTIMATORS, SEED
from failure_analysis import analyze, load_development
from finetune import BASE, BUDGET, STRATEGIES, check_training, save_json, worker
from inspect_datasets import REGISTRY
from select_data import agent_selection, load_inputs, save_subset
from selection_tools import rule_based_calls, select, tool_menu

ROUNDS = 5


def read(path):
    return json.loads(path.read_text())


def feedback(history):
    """Project only the agent's prior allocations and development scores into the prompt."""
    rounds = []
    for number, (calls, dev) in enumerate(history):
        rounds.append(dict(
            round=number, allocation={c["action"]: c["count"] for c in calls},
            macro_f1=round(dev["macro_f1"], 5),
            f1={k: round(v["f1"], 5) for k, v in dev["per_class"].items()},
        ))
    result = {"rounds": rounds}
    if len(rounds) > 1:
        before, now = rounds[-2:]
        result["macro_f1_change"] = round(now["macro_f1"] - before["macro_f1"], 5)
        result["persistent_below_macro"] = [
            k for k in now["f1"] if now["f1"][k] < now["macro_f1"]
            and before["f1"][k] < before["macro_f1"]
        ]
        result["class_f1_drops"] = {
            k: round(v - before["f1"][k], 5) for k, v in now["f1"].items() if v < before["f1"][k]
        }
    return result


def draw_subset(calls, menu, train, labels, errors, cats, seed):
    """Reject singleton classes before TabPFN can skip a context/query update."""
    classes = labels.unique()
    for attempt in range(32):
        draw_seed = seed if attempt == 0 else f"{seed}:retry:{attempt}"
        selected = select(calls, menu, train, labels, errors, cats, draw_seed)
        counts = labels.loc[selected["train_index"]].value_counts()
        if len(counts) == len(classes) and counts.min() >= 2:
            return selected, draw_seed
    raise ValueError("Include more random_sample rows so each class has at least two examples")


def choose(key, strategy, source, folder, seed, history):
    train, labels, errors, cats, report = load_inputs(key, source)
    menu = tool_menu(report)
    start = perf_counter()

    def execute(calls):
        return draw_subset(calls, menu, train, labels, errors, cats, seed)

    if strategy == "agent_driven":
        sample, decision = agent_selection(report, menu, BUDGET, execute, history=feedback(history))
    else:
        calls = ([dict(action="random_sample", count=BUDGET)] if strategy == "random"
                 else rule_based_calls(report, labels, BUDGET))
        sample, decision = execute(calls), dict(calls=calls)
    selected, draw_seed = sample
    if draw_seed != seed:
        decision["draw_seed"] = draw_seed
    decision.update(seed=seed, seconds=perf_counter() - start,
                    counts=labels.loc[selected["train_index"]].value_counts().to_dict())
    save_subset(folder, train, labels, selected)
    save_json(folder / "decisions.json", decision)
    print(strategy, [(c["action"], c["count"]) for c in decision["calls"]], flush=True)
    return decision["calls"]


def measure(key, device, folder, stage, initial=BASE, seed=SEED):
    """Execute sequentially inside one temporary process per round."""
    import torch

    worker(key, stage, folder.name, folder.parent, device, source=folder, initial_checkpoint=initial,
           seed=seed)
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    if stage == "development":
        data = load_development(Path("work/prepared") / key, folder / "development_predictions.csv")
        report = dict(dataset=key, split=stage, **analyze(*data))
        save_json(folder / "failure_report.json", report)
    return read(folder / f"{stage}.json")


def check_evaluation(scores, reference, weights, split):
    if (scores["weights_sha256"] != weights or scores["context_sha256"] != reference["context_sha256"]
            or scores[f"{split}_sha256"] != reference[f"{split}_sha256"]):
        raise RuntimeError(f"Inconsistent weights, context or {split} rows")


def best_checkpoints(rows):
    """Select by validation macro F1, preferring earlier rounds for exact ties."""
    return {s: max((r for r in rows if r["strategy"] == s),
                   key=lambda r: (r["validation"], -r["round"])) for s in STRATEGIES}


def run(key, device, *, seed=SEED, benchmark_root=None, order=STRATEGIES):
    """An isolated seed directory enables resume. The standalone Step 7 CLI still reruns."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
    os.environ.setdefault("MPLCONFIGDIR", str(Path("work/matplotlib").resolve()))
    resume = benchmark_root is not None
    dataset = (benchmark_root or Path("work/iterative")) / key
    root = dataset / f"seed_{seed}" if resume else dataset
    baseline = dataset / "baseline"
    ctx = multiprocessing.get_context("spawn")

    def stage(pool, folder, name, initial=BASE):
        path = folder / f"{name}.json"
        # Each stage writes its marker last, after its predictions or checkpoint.
        marker = folder / "failure_report.json" if name == "development" else path
        if resume and marker.is_file():
            return read(path)
        return pool.apply(measure, (key, device, folder, name, initial, seed))

    with ctx.Pool(1) as pool:
        base = stage(pool, baseline, "development")
    history = [([], base)]
    previous = {s: base for s in STRATEGIES}
    rows = []
    for number in range(1, ROUNDS + 1):
        print(f"Round {number}/{ROUNDS}", flush=True)
        dest = root / f"round_{number}"
        prior = root / f"round_{number - 1}"
        actions = {}
        for s in STRATEGIES:
            source = baseline if number == 1 else prior / s
            decisions = dest / s / "decisions.json"
            sampling_seed = seed + number - 1
            if resume and decisions.is_file():
                saved = read(decisions)
                if saved["seed"] != sampling_seed:
                    raise RuntimeError("Wrong sampling seed in cached plan")
                actions[s] = saved["calls"]
            else:
                actions[s] = choose(key, s, source, dest / s, sampling_seed, history)

        training = {}
        with ctx.Pool(1) as pool:
            for s in order:
                folder = dest / s
                initial = BASE if number == 1 else prior / s / "tabpfn-v2.ckpt"
                training[s] = stage(pool, folder, "training", initial)
                dev = stage(pool, folder, "development")
                check_evaluation(dev, base, training[s]["weights_sha256"], "development")
                rows.append(dict(round=number, strategy=s, checkpoint=str(folder / "tabpfn-v2.ckpt"),
                                 development=dev["macro_f1"], seconds=training[s]["seconds"]))
                if s == "agent_driven":
                    history.append((actions[s], dev))
        check_training(training, previous, seed=seed)
        previous = training
        save_json(root / "development_history.json", rows)
        print("Development macro F1", {r["strategy"]: round(r["development"], 5)
                                       for r in rows[-len(STRATEGIES):]}, flush=True)

    # All decisions and checkpoints exist before any validation data is opened.
    print("Selection finished. Scoring frozen checkpoints on validation.", flush=True)
    with ctx.Pool(1) as pool:
        reference = stage(pool, baseline, "validation")
        for field in ("weights_sha256", "context_sha256"):
            if reference[field] != base[field]:
                raise RuntimeError(f"Baseline {field} changed")
        for row in rows:
            folder = Path(row["checkpoint"]).parent
            val = stage(pool, folder, "validation")
            check_evaluation(val, reference, read(folder / "training.json")["weights_sha256"], "validation")
            row["validation"] = val["macro_f1"]

    best = best_checkpoints(rows)
    save_json(root / "comparison.json", dict(
        dataset=key, device=device, seed=seed, base_sha256=CHECKPOINT["sha256"],
        inference_estimators=ESTIMATORS, baseline=dict(development=base["macro_f1"],
                                                      validation=reference["macro_f1"]),
        rows=rows, best=best,
    ))
    print(pd.DataFrame(rows).pivot(index="round", columns="strategy",
                                   values=["development", "validation"]).round(5).to_string())
    for s, row in best.items():
        print(f"{s} best validation macro F1 {row['validation']:.5f} in round {row['round']}")
    print(f"Saved to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(yaml.safe_load(REGISTRY.read_text())["datasets"]))
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    args = parser.parse_args()
    run(args.dataset, args.device)
