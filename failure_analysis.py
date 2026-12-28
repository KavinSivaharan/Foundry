#!/usr/bin/env python3
"""Describe development errors from saved predictions, without loading a model."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import pandas as pd
import yaml

HIGH_CONFIDENCE = 0.80
MIN_GROUP = 10
MIN_PAIR_SHARE = 0.10
MIN_PAIR_COUNT = 5


def load_development(prepared: Path, predictions: Path):
    """Align by the zero-based development index before attaching any features."""
    meta = json.loads((prepared / "metadata.json").read_text(encoding="utf-8"))
    dev = prepared / "development"
    x = pd.read_csv(
        dev / "X.csv", dtype={c: str for c in meta["categorical"]}, float_precision="round_trip"
    )
    y = pd.read_csv(dev / "y.csv", dtype=str)[meta["target"]]
    pred = pd.read_csv(
        predictions, dtype={"actual": str, "predicted": str}, float_precision="round_trip",
        index_col="development_index",
    ).sort_index()
    if not pred.index.equals(x.index) or len(x) != meta["splits"]["development"]["rows"]:
        raise ValueError("Expected one prediction per development index")
    if not pred["actual"].equals(y) or y.isna().any():
        raise ValueError("Prediction labels differ from development labels")
    if set(x) != set(meta["categorical"] + meta["numerical"]) or meta["target"] in x:
        raise ValueError("Development features do not match the prepared schema")
    if x.isna().any().any():
        raise ValueError("Expected complete development features")

    scores = pred.filter(regex="^probability_").rename(columns=lambda c: c.removeprefix("probability_"))
    if set(scores) != set(y) or not pred["predicted"].isin(scores.columns).all():
        raise ValueError("Unknown class or missing probability column")
    if not ((scores >= 0) & (scores <= 1)).all().all() or (scores.sum(axis=1) - 1).abs().max() > 1e-5:
        raise ValueError("Invalid class probabilities")
    valid_confidence = pred["confidence"].eq(scores.max(axis=1))
    valid_label = pred["predicted"].eq(scores.idxmax(axis=1))
    if not (valid_confidence & valid_label).all():
        raise ValueError("Predicted label or confidence disagrees with the class scores")
    return x, pred, meta["categorical"]


def numeric_stats(values: pd.Series) -> dict:
    if values.empty:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None}
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return {"n": len(values), "mean": float(values.mean()), "median": median, "q1": q1, "q3": q3}


def compare_features(correct, incorrect, categorical):
    """Compare P(feature | true class, correct) with P(feature | true class, error)."""
    result = {"numerical": {}, "categorical": {}}
    for column in correct:
        if column not in categorical:
            left = numeric_stats(correct[column])
            right = numeric_stats(incorrect[column])
            spread = pd.concat([correct[column], incorrect[column]]).std(ddof=0)
            gap = None
            if left["n"] and right["n"] and spread > 0:
                gap = float((right["mean"] - left["mean"]) / spread)
            result["numerical"][column] = {
                "correct": left, "incorrect": right, "mean_gap_sd": gap,
            }
            continue
        a, b = Counter(correct[column]), Counter(incorrect[column])
        levels = {}
        for value in sorted(a.keys() | b.keys()):
            left = a[value] / len(correct) if len(correct) else None
            right = b[value] / len(incorrect) if len(incorrect) else None
            levels[str(value)] = {
                "correct_n": a[value], "incorrect_n": b[value],
                "correct_share": left, "incorrect_share": right,
                "share_gap": right - left if left is not None and right is not None else None,
                "small_level": a[value] + b[value] < MIN_GROUP,
            }
        result["categorical"][column] = levels
    return result


def analyze(x, pred, categorical):
    wrong = pred["actual"] != pred["predicted"]
    high = pred["confidence"] >= HIGH_CONFIDENCE
    errors = pred.loc[wrong, ["actual", "predicted", "confidence"]].copy()
    errors["high_confidence"] = high[wrong]
    errors = errors.sort_values("confidence", ascending=False, kind="stable")

    classes = {}
    for label in sorted(pred["actual"].unique()):
        actual = pred["actual"] == label
        correct = x[actual & ~wrong]
        missed = x[actual & wrong]
        hits = len(correct)
        support = hits + len(missed)
        predicted = int((pred["predicted"] == label).sum())
        classes[label] = {
            "support": support, "predicted": predicted, "correct": hits, "incorrect": len(missed),
            "precision": hits / predicted if predicted else 0.0,
            "recall": hits / support,
            "f1": 2 * hits / (support + predicted),
            "high_confidence_errors": int((actual & wrong & high).sum()),
            "small_comparison": min(hits, len(missed)) < MIN_GROUP,
            "features": compare_features(correct, missed, categorical),
        }
    macro_f1 = mean(c["f1"] for c in classes.values())
    weak = [label for label, c in classes.items() if c["f1"] < macro_f1]

    counts = Counter(zip(errors["actual"], errors["predicted"]))
    pairs = [
        {"actual": a, "predicted": b, "count": n, "share_of_errors": n / len(errors),
         "share_of_actual_class": n / classes[a]["support"],
         "frequent": n >= MIN_PAIR_COUNT and n / len(errors) >= MIN_PAIR_SHARE}
        for (a, b), n in counts.most_common()
    ]
    return {
        "rows": len(pred), "correct": len(pred) - len(errors), "incorrect": len(errors),
        "macro_f1": macro_f1, "underperforming_classes": weak,
        "high_confidence_predictions": int(high.sum()),
        "high_confidence_errors": int((wrong & high).sum()),
        "rules": {
            "underperforming": "class F1 below macro F1",
            "high_confidence_min": HIGH_CONFIDENCE,
            "frequent_pair_min_count": MIN_PAIR_COUNT,
            "frequent_pair_min_share": MIN_PAIR_SHARE,
            "min_group_size": MIN_GROUP,
            "share_gap": "incorrect share minus correct share within true class",
            "mean_gap_sd": "incorrect minus correct mean divided by true class population SD",
        },
        "classes": classes,
        "confusions": pairs,
        "errors": errors.reset_index().to_dict(orient="records"),
    }


def print_summary(report):
    print(f"{report['dataset']} development | {report['incorrect']}/{report['rows']} errors "
          f"| macro F1 {report['macro_f1']:.4f}")
    for label, c in report["classes"].items():
        flag = "  below macro F1" if label in report["underperforming_classes"] else ""
        print(f"  {label}: {c['correct']}/{c['support']} correct, {c['incorrect']} missed, "
              f"recall {c['recall']:.1%}, F1 {c['f1']:.4f}{flag}")
        if c["small_comparison"]:
            print(f"    Caution: fewer than {MIN_GROUP} correct or incorrect examples.")
            continue
        shifts = [
            (abs(v["mean_gap_sd"]), column, v)
            for column, v in c["features"]["numerical"].items() if v["mean_gap_sd"] is not None
        ]
        if shifts:
            _, column, v = max(shifts)
            print(f"    Largest standardized mean gap: {column} averages "
                  f"{v['correct']['mean']:.3g} for correct vs {v['incorrect']['mean']:.3g} "
                  f"for missed cases ({v['mean_gap_sd']:+.2f} SD)")
        gaps = [
            (abs(v["share_gap"]), column, value, v)
            for column, levels in c["features"]["categorical"].items()
            for value, v in levels.items() if not v["small_level"]
        ]
        if gaps:
            _, column, value, v = max(gaps)
            print(f"    Largest category gap: {column}={value} in {v['correct_share']:.1%} "
                  f"of correct vs {v['incorrect_share']:.1%} of missed cases")
    print("Confusions by true -> predicted label (* frequent)")
    for pair in report["confusions"][:10]:
        print(f"  {pair['actual']} -> {pair['predicted']}: {pair['count']} "
              f"({pair['share_of_errors']:.1%} of errors){' *' if pair['frequent'] else ''}")
    print(f"Confidence >= {HIGH_CONFIDENCE:.0%}: {report['high_confidence_errors']} errors "
          f"among {report['high_confidence_predictions']} predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    registry = Path(__file__).with_name("datasets.yaml")
    keys = yaml.safe_load(registry.read_text(encoding="utf-8"))["datasets"]
    parser.add_argument("dataset", choices=list(keys))
    key = parser.parse_args().dataset
    folder = Path("work/baseline") / key / "development"
    x, pred, categories = load_development(Path("work/prepared") / key, folder / "predictions.csv")
    report = {"dataset": key, "split": "development", **analyze(x, pred, categories)}
    path = folder / "failure_report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(report)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
