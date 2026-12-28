#!/usr/bin/env python3
"""Run and resume the four-dataset, three-seed Step 8 benchmark."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

from baseline import CHECKPOINT, ESTIMATORS, SEED
from finetune import BASE, BUDGET, CONTEXT_LIMIT, SETTINGS, STRATEGIES, save_json
from inspect_datasets import fetch
from iterate import ROUNDS, best_checkpoints, check_evaluation, read, run
from select_data import INSTRUCTIONS, ITERATIVE, MODEL, OPTIONS

DATASETS = ("bank", "beans", "htru2", "students")
SEEDS = (42, 123, 456)
ROOT = Path("work/benchmark")


def check_protocol(key, device):
    """Refuse to mix results after input, device or protocol changes."""
    prepared = Path("work/prepared") / key
    files = ["metadata.json"] + [
        f"{split}/{name}.csv" for split in ("train", "development", "validation") for name in ("X", "y")
    ]
    protocol = dict(
        dataset=key, device=device, version=1, model_sha256=CHECKPOINT["sha256"],
        packages={name: version(name) for name in ("torch", "tabpfn", "scikit-learn", "pandas", "numpy")},
        inputs={name: hashlib.sha256((prepared / name).read_bytes()).hexdigest() for name in files},
        seeds=list(SEEDS), rounds=ROUNDS, budget=BUDGET, training=SETTINGS,
        inference_seed=SEED, estimators=ESTIMATORS, context_limit=CONTEXT_LIMIT,
        agent=MODEL, options=OPTIONS, instructions=INSTRUCTIONS + ITERATIVE,
    )
    path = ROOT / key / "protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != protocol:
            raise RuntimeError(f"{key} protocol changed. Move {path.parent} aside before a new run.")
    else:
        save_json(path, protocol)


def execute(device):
    fetch(CHECKPOINT, BASE.parent, offline=True)
    for key in DATASETS:
        for position, seed in enumerate(SEEDS):
            check_protocol(key, device)
            folder = ROOT / key / f"seed_{seed}"
            print(f"Experiment {key} seed {seed}", flush=True)
            if (folder / "comparison.json").exists():
                print("Already complete", flush=True)
                continue
            # Give each strategy the first (cold start) training slot for one seed.
            order = STRATEGIES[position:] + STRATEGIES[:position]
            run(key, device, seed=seed, benchmark_root=ROOT, order=order)


def scores(result):
    return dict(macro_f1=result["macro_f1"], accuracy=result["accuracy"],
                recall={label: v["recall"] for label, v in result["per_class"].items()})


def summarize_seed(key, seed, baseline):
    root = ROOT / key / f"seed_{seed}"
    report = read(root / "comparison.json")
    expected = {(s, n) for s in STRATEGIES for n in range(1, ROUNDS + 1)}
    rows = report["rows"]
    if (report["seed"] != seed or report["dataset"] != key or len(rows) != len(expected)
            or {(r["strategy"], r["round"]) for r in rows} != expected
            or report["best"] != best_checkpoints(rows)
            or report["baseline"]["validation"] != baseline["macro_f1"]):
        raise ValueError(f"Incomplete or inconsistent experiment in {root}")

    result = {"seed": seed, "strategies": {}, "agent_history": []}
    for strategy in STRATEGIES:
        best = report["best"][strategy]
        fits, selection_seconds = [], 0
        for n in range(1, ROUNDS + 1):
            folder = root / f"round_{n}" / strategy
            fit = read(folder / "training.json")
            plan = read(folder / "decisions.json")
            fits.append(fit)
            selection_seconds += plan["seconds"]
            if strategy == "agent_driven":
                evidence = plan["evidence"]
                result["agent_history"].append(dict(
                    round=n, priority=plan["priority"], target=evidence["priority_options"][plan["priority"]],
                    rationale=plan["rationale"], counts=plan["counts"],
                    allocation={c["action"]: c["count"] for c in plan["calls"]},
                    before=evidence["development_history"]["rounds"][-1]["macro_f1"],
                    after=read(folder / "development.json")["macro_f1"],
                ))
        validation = read(root / f"round_{best['round']}" / strategy / "validation.json")
        check_evaluation(validation, baseline, fits[best["round"] - 1]["weights_sha256"], "validation")
        if validation["macro_f1"] != best["validation"]:
            raise ValueError("Best checkpoint score disagrees with validation results")
        result["strategies"][strategy] = dict(
            best_round=best["round"], checkpoint=best["checkpoint"], **scores(validation),
            gain=best["validation"] - baseline["macro_f1"],
            training_seconds=sum(f["seconds"] for f in fits), selection_seconds=selection_seconds,
            peak_rss_mib=max(f["peak_rss_mib"] for f in fits),
            max_step_mps_driver_mib=max((f["max_step_mps_driver_mib"] for f in fits
                                         if f["max_step_mps_driver_mib"] is not None), default=None),
        )
    return result


def aggregate(trials):
    """Each seed contributes one checkpoint per strategy. SD uses n - 1."""
    if sorted(t["seed"] for t in trials) != sorted(SEEDS):
        raise ValueError("Expected exactly one result for each seed")

    def stats(values):
        return dict(mean=mean(values), sd=stdev(values))

    summary = {}
    for strategy in STRATEGIES:
        data = [t["strategies"][strategy] for t in trials]
        metrics = ("macro_f1", "accuracy", "gain", "training_seconds", "selection_seconds",
                   "peak_rss_mib", "max_step_mps_driver_mib")
        summary[strategy] = {k: stats([r[k] for r in data]) for k in metrics if data[0][k] is not None}
        summary[strategy]["recall"] = {
            label: stats([r["recall"][label] for r in data]) for label in data[0]["recall"]
        }
    return summary


def summarize():
    datasets = {}
    for key in DATASETS:
        baseline = read(ROOT / key / "baseline/validation.json")
        trials = [summarize_seed(key, seed, baseline) for seed in SEEDS]
        summary = aggregate(trials)
        datasets[key] = dict(baseline=scores(baseline), trials=trials, summary=summary)
        print(f"{key} | baseline {baseline['macro_f1']:.5f}")
        for strategy, values in summary.items():
            f1 = values["macro_f1"]
            print(f"  {strategy:13} F1 {f1['mean']:.5f} ± {f1['sd']:.5f}  "
                  f"gain {values['gain']['mean']:+.5f}  accuracy {values['accuracy']['mean']:.5f}  "
                  f"fit {values['training_seconds']['mean']:.2f} s  "
                  f"peak RSS {values['peak_rss_mib']['mean']:.0f} MiB")
    overall = {s: mean(d["summary"][s]["macro_f1"]["mean"] for d in datasets.values())
               for s in STRATEGIES}
    overall["baseline"] = mean(d["baseline"]["macro_f1"] for d in datasets.values())
    save_json(ROOT / "summary.json", dict(datasets=datasets, mean_macro_f1=overall))
    print("Equal-weight mean macro F1", overall)
    print(f"Saved to {ROOT / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    args = parser.parse_args()
    execute(args.device)
    summarize()
