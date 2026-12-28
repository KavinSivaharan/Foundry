"""Four selection tools. Only training row positions can enter the returned sample."""
import operator
import random

import numpy as np
import pandas as pd


def nearest_neighbour(train, candidates, anchors, categorical, count):
    """Rank training rows by minimum mixed-feature distance to any supplied error."""
    numeric = [col for col in train if col not in categorical]
    ranges = train[numeric].max() - train[numeric].min()
    ranges = ranges[ranges > 0]
    rows = train.loc[candidates]
    numbers = rows[ranges.index].to_numpy(dtype=float)
    codes = rows[categorical].to_numpy()
    best = np.full(len(rows), np.inf)
    # One query at a time avoids allocating a train x errors x features array.
    for _, anchor in anchors.iterrows():
        delta = (numbers - anchor[ranges.index].to_numpy(dtype=float)) / ranges.to_numpy()
        distance = np.minimum(np.abs(delta), 1).sum(axis=1)
        distance += (codes != anchor[categorical].to_numpy()).sum(axis=1)
        np.minimum(best, distance, out=best)
    # Treat floating-point noise as a tie, resolved in training order.
    return rows.index[best.round(12).argsort(kind="stable")[:count]].tolist()


def random_sample(candidates, count, rng):
    return rng.sample(list(candidates), count)


def class_balance(labels, label, count, rng):
    """Fill a class-specific quota from the remaining training rows."""
    return random_sample(labels.index[labels == label], count, rng)


def feature_filter(train, candidates, column, op, value):
    compare = {"==": operator.eq, "<=": operator.le, ">=": operator.ge}[op]
    values = train.loc[candidates, column]
    return values.index[compare(values, value)]


def patterns(features):
    """Offer the strongest supported numeric and categorical contrasts per class."""
    numeric = [
        (abs(v["mean_gap_sd"]), col, v["correct"]["median"], v["incorrect"]["median"])
        for col, v in features["numerical"].items()
        if v["mean_gap_sd"] and v["correct"]["median"] != v["incorrect"]["median"]
    ]
    if numeric:
        _, col, correct, missed = max(numeric)
        yield col, "<=" if missed < correct else ">=", missed, f"correct median {correct:g}"
    categories = [
        (v["share_gap"], col, level, v)
        for col, levels in features["categorical"].items() for level, v in levels.items()
        if not v["small_level"] and v["share_gap"] > 0
    ]
    if categories:
        _, col, level, v = max(categories)
        yield col, "==", level, f"{v['incorrect_share']:.1%} of misses vs {v['correct_share']:.1%} of hits"


def tool_menu(report):
    """Derive allowed calls exclusively from aggregate failure statistics."""
    menu = {"random_sample": {"tool": "random_sample"}}
    for label, stats in report["classes"].items():
        if stats["incorrect"]:
            menu[f"nearest_neighbour({label})"] = {"tool": "nearest_neighbour", "label": label}
        # A class with perfect recall can still have low F1 due to false positives.
        menu[f"class_balance({label})"] = {"tool": "class_balance", "label": label}
        if stats["small_comparison"]:
            continue
        for col, op, value, evidence in patterns(stats["features"]):
            name = f"feature_filter({label}, {col} {op} {value})"
            menu[name] = dict(tool="feature_filter", label=label, column=col,
                              op=op, value=value, evidence=evidence)
    return menu


def rule_based_calls(report, labels, size):
    """Reserve half for below-macro-F1 classes, then draw from all unused rows."""
    weak = report["underperforming_classes"]
    calls = []
    if weak:
        quota, extra = divmod(size // 2, len(weak))
        for i, label in enumerate(weak):
            count = min(quota + (i < extra), int((labels == label).sum()))
            if count:
                calls.append({"action": f"class_balance({label})", "count": count})
    calls.append({"action": "random_sample", "count": size - sum(c["count"] for c in calls)})
    return calls


def select(calls, menu, train, labels, errors, categorical, seed):
    """Run ordered calls without replacement. Reject infeasible quotas instead of truncating."""
    rng = random.Random(seed)
    chosen = {}
    for call in calls:
        name, count = call["action"], call["count"]
        spec = menu[name]
        tool, label = spec["tool"], spec.get("label")
        remaining = labels.drop(index=list(chosen))
        rows = remaining.index if label is None else remaining.index[remaining == label]
        if tool == "feature_filter":
            rows = feature_filter(train, rows, spec["column"], spec["op"], spec["value"])
        if count > len(rows):
            raise ValueError(f"{name} requested {count} but only {len(rows)} remain after prior calls")
        if tool == "nearest_neighbour":
            ids = nearest_neighbour(train, rows, errors[label], categorical, count)
        elif tool == "class_balance":
            ids = class_balance(remaining, label, count, rng)
        elif tool in ("random_sample", "feature_filter"):
            ids = random_sample(rows, count, rng)
        else:
            raise ValueError("Unknown tool")
        chosen.update(dict.fromkeys(ids, name))
    indices = list(chosen)
    rng.shuffle(indices)
    return pd.DataFrame({"train_index": indices, "action": [chosen[i] for i in indices]})
