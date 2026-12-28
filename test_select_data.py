"""Offline tests for the request boundary and the local selection tools."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from failure_analysis import analyze, load_development
from select_data import allocate, load_inputs, run, summarize
from selection_tools import nearest_neighbour, rule_based_calls, select, tool_menu


def plan(*actions):
    return {"priority": "a missed 12 of 22", "rationale": "Improve coverage of a", "calls": [
        {"action": name, "weight": n, "reason": "Cover a failure pattern"} for name, n in actions
    ]}


def reply(proposal):
    response = Mock()
    response.json.return_value = {"done": True, "message": {"content": json.dumps(proposal)}}
    return response


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.post = self.enterContext(patch("select_data.requests.Session.post"))
        prepared = Path("work/prepared/demo")
        baseline = Path("work/baseline/demo/development")
        self.output = Path("work/curated/demo")
        for folder in (prepared / "train", prepared / "development", baseline):
            folder.mkdir(parents=True)
        meta = {
            "dataset": "demo", "target": "label", "numerical": ["score"], "categorical": ["code"],
            "splits": {"train": {"rows": 20, "label_counts": {"a": 10, "b": 10}},
                       "development": {"rows": 24}},
        }
        (prepared / "metadata.json").write_text(json.dumps(meta))
        self.x = pd.DataFrame({"score": range(0, 60, 3), "code": ["01", "train-private"] * 10})
        self.y = pd.Series(list("ab") * 10, name="label")
        self.x.to_csv(prepared / "train/X.csv", index=False)
        self.y.to_csv(prepared / "train/y.csv", index=False)
        dev = pd.DataFrame({"score": [i + 0.25 for i in range(30, 54)],
                            "code": ["02"] * 12 + ["01"] * 12})
        dev.to_csv(prepared / "development/X.csv", index=False)
        pred = pd.DataFrame({
            "development_index": range(24), "actual": ["b"] * 2 + ["a"] * 22,
            "predicted": ["a"] * 12 + ["b"] * 12, "confidence": 0.91234,
            "probability_a": [0.91234] * 12 + [0.08766] * 12,
            "probability_b": [0.08766] * 12 + [0.91234] * 12,
        })
        pred["actual"].rename("label").to_csv(prepared / "development/y.csv", index=False)
        path = baseline / "predictions.csv"
        pred.to_csv(path, index=False)
        stats = analyze(*load_development(prepared, path))
        self.report = baseline / "failure_report.json"
        self.report.write_text(json.dumps(dict(dataset="demo", split="development", **stats)))

    def test_three_strategies_and_local_retry(self):
        proposal = plan(("nearest_neighbour(a)", 2), ("feature_filter(a, code == 01)", 2),
                        ("class_balance(b)", 3), ("random_sample", 4))
        self.post.side_effect = [reply(plan(("class_balance(a)", 1))), reply(proposal)]
        with contextlib.redirect_stdout(None):
            run("demo", 11)
        self.assertEqual(self.post.call_count, 2)
        for request in self.post.call_args_list:
            self.assertEqual(request.args[0], "http://127.0.0.1:11434/api/chat")
            payload = request.kwargs["json"]
            self.assertEqual(payload["model"], "qwen3:1.7b")
            self.assertFalse(payload["think"])
            self.assertEqual(payload["keep_alive"], 0)
            self.assertLessEqual(payload["options"]["num_ctx"], 3072)
            self.assertEqual(payload["format"]["type"], "object")
            for private in ("train-private", "development_index", "0.91234", "train_counts"):
                self.assertNotIn(private, json.dumps(payload))

        data = json.loads((self.output / "agent_driven/agent_decisions.json").read_text())
        self.assertEqual(data["priority"], proposal["priority"])
        self.assertEqual(len(data["rejected_plans"]), 1)
        self.assertFalse(any(a.startswith("feature_filter(b,") for a in data["evidence"]["menu"]))
        comparison = json.loads((self.output / "comparison.json").read_text())
        x, y, errors, cats, report = load_inputs("demo")
        for strategy in ("random", "rule_based", "agent_driven"):
            folder = self.output / strategy
            result = comparison["strategies"][strategy]
            source = pd.read_csv(folder / "provenance.csv")
            ids = source["train_index"]
            self.assertEqual(len(ids), 11)
            self.assertTrue(ids.is_unique)
            self.assertGreater(result["seconds"], 0)
            actual = pd.read_csv(folder / "X.csv", dtype={"code": str})
            pd.testing.assert_frame_equal(actual, self.x.loc[ids].reset_index(drop=True))
            labels = pd.read_csv(folder / "y.csv")["label"]
            pd.testing.assert_series_equal(labels, self.y.loc[ids].reset_index(drop=True))
            self.assertEqual(labels.value_counts().to_dict(), result["counts"])
            replay = select(result["calls"], tool_menu(report), x, y, errors, cats, comparison["seed"])
            pd.testing.assert_frame_equal(replay, source)
        self.assertEqual(set(ids[source.action == "nearest_neighbour(a)"]), {14, 16})
        self.assertTrue((labels[source.action == "class_balance(b)"] == "b").all())

    def test_rule_reserve_and_fallback(self):
        report = {"underperforming_classes": ["a", "b"]}
        labels = pd.Series(list("abbbbbccccc"))
        calls = rule_based_calls(report, labels, 10)
        self.assertEqual(calls, [{"action": "class_balance(a)", "count": 1},
                                 {"action": "class_balance(b)", "count": 2},
                                 {"action": "random_sample", "count": 7}])
        self.assertEqual(rule_based_calls({"underperforming_classes": []}, labels, 9),
                         [{"action": "random_sample", "count": 9}])

    def test_weights_priority_and_invalid_actions(self):
        *_, report = load_inputs("demo")
        menu = tool_menu(report)
        priorities = summarize(report, menu)["priority_options"]
        proposal = plan(("class_balance(a)", 1), ("random_sample", 2))
        self.assertEqual([c["count"] for c in allocate(proposal, menu, priorities, 11)], [4, 7])
        for bad in [plan(("unknown", 2)), plan(("class_balance(a)", -1)),
                    plan(("random_sample", 2)), plan(("class_balance(b)", 2)),
                    plan(("class_balance(a)", 2), ("class_balance(a)", 1)),
                    dict(proposal, priority="a has lowest recall (99%)"), dict(proposal, rationale="")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                allocate(bad, menu, priorities, 11)

    def test_infeasible_plan_writes_nothing(self):
        self.post.return_value = reply(plan(("class_balance(a)", 10), ("nearest_neighbour(a)", 1)))
        with self.assertRaisesRegex(ValueError, "No feasible"):
            run("demo", 11)
        self.assertEqual(self.post.call_count, 3)
        self.assertFalse(self.output.exists())

    def test_neighbours_for_numeric_and_categorical_data(self):
        frame = pd.DataFrame({"a": [0, 300, 1000], "b": [1, 1, 1], "c": ["x", "y", "y"]})
        for columns, cats, query, result in [
            (["a", "b"], [], [270, 1], [1, 0]), (["c"], ["c"], ["y"], [1, 2]),
            (["a", "c"], ["c"], [10, "y"], [1, 2]),
        ]:
            anchors = pd.DataFrame([query], columns=columns)
            self.assertEqual(nearest_neighbour(frame[columns], frame.index, anchors, cats, 2), result)

    def test_neighbour_ties_follow_training_order(self):
        frame = pd.DataFrame({"x": [0.1, 0.3, 0.9]})
        anchor = pd.DataFrame({"x": [0.2]})
        self.assertEqual(nearest_neighbour(frame, frame.index, anchor, [], 2), [0, 1])

    def test_stale_report_fails_before_api_call(self):
        report = json.loads(self.report.read_text())
        report["errors"][0]["development_index"] = 99
        self.report.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            run("demo")
        self.post.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_development_overlap_is_rejected_before_api_call(self):
        self.x["score"] = self.x["score"].astype(float)
        self.x.loc[0] = [42.25, "01"]
        self.x.to_csv("work/prepared/demo/train/X.csv", index=False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            run("demo")
        self.post.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_invalid_budget_or_truncated_response(self):
        for size in (0, 21):
            with self.assertRaises(ValueError):
                run("demo", size)
        self.post.assert_not_called()
        self.post.return_value.json.return_value = {"done": True, "done_reason": "length"}
        with self.assertRaises(RuntimeError):
            run("demo", 9)
        self.assertFalse(self.output.exists())
