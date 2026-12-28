"""Baseline checks without model downloads or access to project data."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from baseline import evaluate, load_inputs


class BaselineTests(unittest.TestCase):
    def test_class_order_and_unpredicted_class(self):
        rows, metrics = evaluate(
            ["b", "a", "a", "c"],
            ["b", "a", "c"],
            [[.7, .2, .1], [.1, .8, .1], [.6, .2, .2], [.1, .5, .4]],
        )
        self.assertEqual(rows.predicted.tolist(), ["b", "a", "b", "a"])
        self.assertEqual(rows.confidence.tolist(), [.7, .8, .6, .5])
        self.assertEqual(rows["probability_a"].tolist(), [.2, .8, .2, .5])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertAlmostEqual(metrics["macro_precision"], 1 / 3)
        self.assertAlmostEqual(metrics["macro_recall"], .5)
        self.assertAlmostEqual(metrics["macro_f1"], 7 / 18)
        self.assertEqual(metrics["per_class"]["c"]["precision"], 0)
        self.assertEqual(metrics["per_class"]["a"]["support"], 2)

    def test_binary_codes(self):
        rows, metrics = evaluate(["-1", "1"], ["-1", "1"], [[.9, .1], [.4, .6]])
        self.assertEqual(rows.predicted.tolist(), ["-1", "1"])
        self.assertEqual(metrics["macro_f1"], 1)

    def test_invalid_predictions(self):
        for probs in ([], [[.1, .1]], [[float("nan"), 0]], [[1.1, -.1]]):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                evaluate(["a"], ["a", "b"], probs)
        with self.assertRaises(ValueError):
            evaluate(["unknown"], ["a", "b"], [[.3, .7]])

    def test_context_and_smoke_sample(self):
        # Only train labels and the two input matrices exist at prediction time.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            meta = {
                "target": "outcome", "categorical": ["code"], "numerical": ["value"],
                "splits": {"train": {"rows": 300}, "development": {"rows": 40}},
            }
            (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            for name, n in [("train", 300), ("development", 40)]:
                (path / name).mkdir()
                x = pd.DataFrame({"value": range(n), "code": ["x", "y"] * (n // 2)})
                x.to_csv(path / name / "X.csv", index=False)
            y = pd.Series(["a", "b"] * 150, name="outcome")
            y.to_csv(path / "train/y.csv", index=False)
            train, labels, dev, categories, _ = load_inputs(path, smoke=True)
            self.assertEqual((len(train), len(dev)), (256, 32))
            self.assertEqual(categories, [1])
            self.assertEqual(labels.value_counts().to_dict(), {"a": 128, "b": 128})
            self.assertTrue(train.index.equals(labels.index))
            self.assertTrue(train.equals(load_inputs(path, smoke=True)[0]))
            train, _, dev, _, _ = load_inputs(path, smoke=False)
            self.assertEqual((len(train), len(dev)), (300, 40))


if __name__ == "__main__":
    unittest.main()
