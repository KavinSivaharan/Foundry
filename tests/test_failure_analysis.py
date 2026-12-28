"""Synthetic development data only. No model or downloaded datasets needed."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from failure_analysis import analyze, load_development


class FailureAnalysisTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        dev = self.root / "development"
        dev.mkdir()
        (self.root / "metadata.json").write_text(json.dumps({
            "target": "label", "numerical": ["age"], "categorical": ["code"],
            "splits": {"development": {"rows": 6}},
        }))
        (dev / "X.csv").write_text("age,code\n20,01\n30,02\n40,02\n70,01\n80,01\n90,01\n")
        (dev / "y.csv").write_text("label\n-1\n-1\n-1\n1\n1\n1\n")
        self.path = dev / "predictions.csv"
        self.path.write_text(
            "development_index,actual,predicted,confidence,probability_-1,probability_1\n"
            "3,1,-1,0.9,0.9,0.1\n"
            "0,-1,-1,0.7,0.7,0.3\n"
            "1,-1,1,0.8,0.2,0.8\n"
            "2,-1,1,0.6,0.4,0.6\n"
            "4,1,1,0.6,0.4,0.6\n"
            "5,1,1,1,0,1\n"
        )

    def test_shuffled_predictions_and_within_class_comparisons(self):
        report = analyze(*load_development(self.root, self.path))
        self.assertEqual([e["development_index"] for e in report["errors"]], [3, 1, 2])
        self.assertEqual([e["high_confidence"] for e in report["errors"]], [True, True, False])
        self.assertEqual(report["high_confidence_predictions"], 3)
        self.assertEqual(report["high_confidence_errors"], 2)
        self.assertEqual(report["underperforming_classes"], ["-1"])
        c = report["classes"]["-1"]
        self.assertTrue(c["small_comparison"])
        self.assertEqual(c["f1"], 0.4)
        age = c["features"]["numerical"]["age"]
        self.assertEqual(age["correct"]["n"], 1)
        self.assertEqual(age["incorrect"]["n"], 2)
        self.assertEqual(age["incorrect"]["median"], 35)
        code = c["features"]["categorical"]["code"]["02"]
        self.assertEqual((code["correct_n"], code["incorrect_n"], code["share_gap"]), (0, 2, 1))
        self.assertTrue(code["small_level"])

    def test_invalid_saved_predictions_are_rejected(self):
        original = self.path.read_text()
        for bad in ["1,1,-1,0.9", "3,-1,-1,0.9", "3,1,1,0.9", "3,1,-1,0.8"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.path.write_text(original.replace("3,1,-1,0.9", bad))
                load_development(self.root, self.path)
        self.path.write_text(original.split("5,1,1,1,0,1")[0])
        with self.assertRaises(ValueError):
            load_development(self.root, self.path)

    def test_perfect_predictions_and_constant_features(self):
        x, pred, _ = load_development(self.root, self.path)
        pred["predicted"] = pred["actual"]
        report = analyze(x[["age"]], pred, [])
        self.assertEqual(report["incorrect"], 0)
        self.assertEqual(report["confusions"], [])
        self.assertEqual(report["underperforming_classes"], [])
        age = report["classes"]["1"]["features"]["numerical"]["age"]
        self.assertIsNone(age["incorrect"]["mean"])
        json.dumps(report, allow_nan=False)
        pred.loc[0, "predicted"] = "1"
        report = analyze(x[["age"]].assign(age=5), pred, [])
        age = report["classes"]["-1"]["features"]["numerical"]["age"]
        self.assertIsNone(age["mean_gap_sd"])

    def test_multiclass_directed_counts_and_no_correct_examples(self):
        pred = pd.DataFrame({
            "actual": list("aaaaabbbbc"), "predicted": list("bbbbbaaaac"), "confidence": 0.9,
        }).rename_axis("development_index")
        report = analyze(pd.DataFrame({"color": ["red"] * 10}), pred, ["color"])
        pairs = [(p["actual"], p["predicted"], p["count"], p["frequent"]) for p in report["confusions"]]
        self.assertEqual(pairs, [("a", "b", 5, True), ("b", "a", 4, False)])
        red = report["classes"]["a"]["features"]["categorical"]["color"]["red"]
        self.assertIsNone(red["correct_share"])
        self.assertIsNone(red["share_gap"])
        json.dumps(report, allow_nan=False)
