"""Final evaluation controls with synthetic rows and mocked inference."""
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from evaluate import DATASETS, METRICS, SEEDS, STRATEGIES, aggregate, freeze, held_out_inputs, score_dataset
from finetune import digest, save_json


class FinalTests(unittest.TestCase):
    def test_seed_uncertainty_and_equal_dataset_weight(self):
        scores = []
        for i, key in enumerate(DATASETS):
            base = 0.2 + 0.1 * i
            scores.append(dict(dataset=key, strategy="baseline", seed=None, **dict.fromkeys(METRICS, base)))
            for strategy in STRATEGIES:
                for seed, delta in zip(SEEDS, (-0.1, 0, 0.1)):
                    # Opposite seed effects cancel after averaging datasets within each seed.
                    score = base + 0.05 + (-1) ** i * delta
                    scores.append(dict(dataset=key, strategy=strategy, seed=seed, test_rows=10 ** i,
                                       **dict.fromkeys(METRICS, score)))
        frame, summary = aggregate(scores)
        self.assertEqual(len(frame), 40)
        self.assertEqual(len(summary), 20)
        for metric in METRICS:
            self.assertTrue(summary[summary.strategy == "baseline"][metric + "_std"].isna().all())
            rows = summary[summary.strategy == "agent_driven"].set_index("dataset")
            self.assertAlmostEqual(rows.loc[DATASETS[0], metric + "_std"], 0.1)
            self.assertAlmostEqual(rows.loc["overall", metric + "_mean"], 0.4)
            self.assertAlmostEqual(rows.loc["overall", metric + "_std"], 0)
        self.assertAlmostEqual(rows.loc["overall", "macro_f1_change"], 0.05)
        for bad in (scores[:-1], scores[:-1] + [scores[1]]):
            with self.assertRaises(ValueError):
                aggregate(bad)

    def setUp(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.folder = Path("work/prepared/demo")
        for i, part in enumerate(("train", "development", "validation", "test")):
            path = self.folder / part
            path.mkdir(parents=True)
            (path / "X.csv").write_text(f"x\n{2*i}\n{2*i+1}\n")
            (path / "y.csv").write_text("label\na\nb\n")
        save_json(self.folder / "metadata.json", dict(
            target="label", categorical=[], splits={"test": dict(rows=2, label_counts={"a": 1, "b": 1})}))

    def test_changed_winner_or_weights_fail_before_inference(self):
        root = Path("work/benchmark/demo")
        run = root / "seed_42"
        location = run / "round_2/random"
        location.mkdir(parents=True)
        (root / "baseline").mkdir()
        baseline = dict(weights_sha256="base", macro_f1=0.4, context_sha256="context",
                        validation_sha256="split")
        trial = dict(strategies={"random": {"best_round": 2}})
        save_json(root / "protocol.json", {})
        save_json(root.parent / "summary.json", {"datasets": {"demo": {"trials": [trial]}}})
        save_json(root / "baseline/validation.json", baseline)
        save_json(location / "validation.json", dict(baseline, weights_sha256="chosen", macro_f1=0.5))
        save_json(location / "training.json", dict(weights_sha256="chosen", seconds=1))
        save_json(location / "decisions.json", dict(seconds=0.1))
        row = dict(strategy="random", round=2, validation=0.5, development=0.6,
                   checkpoint=str(location / "tabpfn-v2.ckpt"))
        save_json(run / "comparison.json", {"rows": [row]})
        self.enterContext(patch.multiple("evaluate", DATASETS=("demo",), SEEDS=(42,)))
        self.enterContext(patch("evaluate.fetch"))
        self.enterContext(patch("evaluate.check_protocol"))
        self.enterContext(patch("evaluate.summarize_seed", return_value=trial))
        self.enterContext(patch("tabpfn.model_loading.load_model"))
        hashes = self.enterContext(patch("evaluate.weights_digest"))
        hashes.side_effect = ["base", "chosen", "base", "changed", "base", "chosen"]
        plan, _ = freeze("cpu")
        self.assertEqual([e["round"] for e in plan], [0, 2])
        with self.assertRaisesRegex(ValueError, "differs from validation"):
            freeze("cpu")
        save_json(Path("work/final/selection.json"), plan[:1])
        with self.assertRaisesRegex(ValueError, "Frozen selection changed"):
            freeze("cpu")

    def test_reject_overlap_with_any_earlier_split(self):
        for split in ("train", "development", "validation"):
            (self.folder / "test/X.csv").write_bytes((self.folder / split / "X.csv").read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap"):
                held_out_inputs("demo")

    def test_reuse_only_matching_frozen_scores(self):
        train, labels, _, x, y = held_out_inputs("demo")
        entry = dict(strategy="random", seed=42, checkpoint="selected.ckpt", round=2,
                     weights_sha256="selected", context_sha256=digest(train, labels), validation=0.5)

        def fake_score(context, target, categories, checkpoint, device, folder, inputs, actual, split):
            self.assertEqual(split, "test")
            self.assertEqual(checkpoint, Path(entry["checkpoint"]))
            pd.testing.assert_frame_equal(context, train)
            pd.testing.assert_frame_equal(inputs, x)
            (folder / "test_predictions.csv").write_text("predicted\na\nb\n")
            return dict(context_sha256=digest(context, target), test_sha256=digest(inputs, actual),
                        weights_sha256="selected", **dict.fromkeys(METRICS, 1.0))

        with patch("evaluate.score_frozen", side_effect=fake_score) as score, contextlib.redirect_stdout(None):
            rows = list(score_dataset("demo", [entry], "cpu"))
            self.assertEqual(rows, list(score_dataset("demo", [entry], "cpu")))
            for field in ("weights_sha256", "context_sha256"):
                with self.assertRaises(RuntimeError):
                    list(score_dataset("demo", [dict(entry, **{field: "changed"})], "cpu"))
            (self.folder / "test/X.csv").write_text("x\n8\n9\n")
            with self.assertRaises(RuntimeError):
                list(score_dataset("demo", [entry], "cpu"))
            self.assertEqual(score.call_count, 1)
