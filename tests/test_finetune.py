"""Synthetic controls for Step 6. No checkpoint downloads or real dataset access."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from finetune import (
    BUDGET, SETTINGS, STRATEGIES, check_training, check_validation, curated, digest, validate,
)


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.x = pd.DataFrame({"value": range(300), "category": ["aa", "bb", "cc"] * 100})
        self.y = pd.Series(["-1", "1"] * 150, name="outcome")
        self.ids = list(reversed(range(BUDGET)))
        self.x.iloc[self.ids].to_csv(self.root / "X.csv", index=False)
        self.y.iloc[self.ids].to_csv(self.root / "y.csv", index=False)
        self.write_indices(self.ids)

    def write_indices(self, ids):
        pd.DataFrame({"train_index": ids}).to_csv(self.root / "provenance.csv", index=False)

    def test_curated_membership_and_order(self):
        x, y, ids = curated(self.root, self.x, self.y)
        self.assertEqual(ids, self.ids)
        self.assertEqual(len(y), 256)
        self.assertEqual(x.value.tolist(), self.ids)
        for bad in [ids[:-1], [ids[-1]] + ids[1:], [300] + ids[1:], ids[::-1]]:
            self.write_indices(bad)
            with self.assertRaises(ValueError):
                curated(self.root, self.x, self.y)

    def test_mislabeled_training_row(self):
        self.y.iloc[self.ids[0]] = "other"
        with self.assertRaisesRegex(ValueError, "differ"):
            curated(self.root, self.x, self.y)

    def test_controls_detect_mismatches(self):
        training = {
            s: dict(settings=SETTINGS.copy(), steps=SETTINGS["epochs"], rows=BUDGET,
                    curated_indices=self.ids, initial_weights_sha256="base", weights_sha256=s)
            for s in STRATEGIES
        }
        validation = {
            s: dict(context_sha256="context", validation_sha256="validation",
                    weights_sha256="base" if s == "baseline" else s)
            for s in ["baseline", *STRATEGIES]
        }
        check_training(training)
        check_validation(training, validation)
        for field, value in [("steps", 0), ("rows", 255), ("weights_sha256", "base"),
                             ("initial_weights_sha256", "different"),
                             ("settings", dict(SETTINGS, learning_rate=0.1))]:
            bad = copy.deepcopy(training)
            bad["random"][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                check_training(bad)
        for field in ("context_sha256", "validation_sha256", "weights_sha256"):
            bad = copy.deepcopy(validation)
            bad["rule_based"][field] = "different"
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                check_validation(training, bad)

    def test_evaluation_uses_only_shared_context_and_preserves_label_order(self):
        folder = self.root / "validation"
        folder.mkdir()
        val = self.x.iloc[:2].copy()
        val["value"] += 1000
        val.to_csv(folder / "X.csv", index=False)
        self.y.iloc[:2].to_csv(folder / "y.csv", index=False)
        with patch("tabpfn.TabPFNClassifier") as classifier:
            model = classifier.return_value
            model.classes_ = ["1", "-1"]
            model.predict_proba.return_value = np.array([[0.1, 0.9], [0.8, 0.2]])
            result = validate(self.root, self.x, self.y, [1], "local.ckpt", "cpu", self.root)
            model.fit.assert_called_once_with(self.x, self.y)
            pd.testing.assert_frame_equal(model.predict_proba.call_args.args[0], val)
            self.assertEqual(result["macro_f1"], 1.0)
            self.assertEqual(result["context_sha256"], digest(self.x, self.y))
            self.assertNotEqual(result["context_sha256"], digest(self.x[::-1], self.y[::-1]))
            rows = pd.read_csv(self.root / "validation_predictions.csv", dtype=str)
            self.assertEqual(rows["validation_index"].tolist(), ["0", "1"])
            self.assertEqual(rows["predicted"].tolist(), ["-1", "1"])
            self.x.iloc[:2].to_csv(folder / "X.csv", index=False)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                validate(self.root, self.x, self.y, [1], "local.ckpt", "cpu", self.root)
            model.fit.assert_called_once()
